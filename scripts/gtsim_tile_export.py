#!/usr/bin/env python3
"""Export a same-compilation tile/device bundle from TileLang's PPU pipeline.

This module is imported in the compiler environment, not the simulator. Origin
attributes are compiler-carried identities; names and source locations are never
used to join operations. No SDK code generation or device execution is requested.
"""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import threading
from time import perf_counter
from unittest.mock import patch

SCHEMA = "gtsim.tile.bundle.v1"
COMPILER_COMMIT = "cd65f13dbffffef1d72fed6620c74886cb1ab877"
PIPELINE_SHA256 = "8da2be0e73c3814da77363b5b24a1db878ca8ade6394a789e2f7f30dc773b17d"
ORIGIN = "gtsim.origin"
_LOCK = threading.Lock()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def export(prim_func, output, *, pass_configs=None, bindings=None, target="ppu_15"):
    """Lower one statically bound PrimFunc and write one self-contained bundle.

    `bindings` records the factory arguments, not a late substitution in IR.
    Unbound dimensions are rejected by the semantic adaptor. The compiler must
    be the reviewed revision; upgrading it requires revalidating pass semantics.
    """
    import tilelang
    from tilelang import tvm
    from tvm import tirx
    from tilelang.backend.module import create_backend_context
    from tilelang.engine.lower import lower_to_host_device_ir

    root = Path(tilelang.__file__).resolve().parent.parent
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMPILER_COMMIT:
        raise ValueError(f"unreviewed TileLang compiler revision {commit}; expected {COMPILER_COMMIT}")
    if target != "ppu_15":
        raise ValueError("this exporter contract is validated for ppu_15 only")
    if hashlib.sha256((root / "tilelang/ppu/pipeline.py").read_bytes()).hexdigest() != PIPELINE_SHA256:
        raise ValueError("PPU pass pipeline differs from reviewed compiler; revalidate the stage contract")
    configs = dict(pass_configs or {})
    snapshots, passes = {}, []
    origins = []
    buffers, buffer_roles, buffer_lineage = {}, {}, []
    start = perf_counter()

    def save(stage, mod):
        if stage in snapshots:
            raise ValueError(f"ambiguous compiler stage {stage}")
        roles = access_roles(mod)
        previous_roles = dict(buffer_roles)
        for identity, pointer in list(buffers.items()):
            previous = buffer_roles.get(identity, set())
            if pointer not in roles and previous:
                candidates = [ptr for ptr, signature in roles.items() if signature == previous]
                # An exact compiler-origin/access-role signature can identify a
                # replaced pointer. Ambiguity is NOT resolved by name/order.
                if len(candidates) == 1:
                    buffers[identity] = candidates[0]
                    buffer_lineage.append(
                        dict(
                            stage=stage,
                            buffer=identity,
                            rule="unique exact origin/read-write-role signature",
                            roles=sorted(previous),
                        )
                    )
            buffer_roles[identity] = roles.get(buffers[identity], previous)
        # Serialize module and the live origin objects in ONE object graph.
        # Reused Var objects receive the same serialized reference. No name or
        # cross-file reference-number matching is involved.
        layouts = {}
        if stage == "semantic":

            def visit(node):
                if not isinstance(node, tirx.SBlock) or "layout_map" not in node.annotations:
                    return
                for buffer, layout in node.annotations["layout_map"].items():
                    if buffer.scope() not in ("shared", "shared.dyn"):
                        continue
                    ids = [key for key, value in buffers.items() if value.same_as(buffer.data)]
                    if len(ids) != 1:
                        raise ValueError("shared layout has no unique buffer origin")
                    spec = dict(
                        variables=layout.get_forward_vars(),
                        offset=layout.get_linearized_forward_index(),
                        input_shape=layout.get_input_shape(),
                        output_shape=layout.get_output_shape(),
                    )
                    if ids[0] in layouts and not tvm.ir.structural_equal(layouts[ids[0]], spec):
                        raise ValueError("one logical buffer has multiple incompatible shared layouts")
                    layouts[ids[0]] = spec

            for fn in mod.functions.values():
                if isinstance(fn, tirx.PrimFunc):
                    tirx.stmt_functor.post_order_visit(fn.body, visit)
        kernel_buffers = {}
        if stage == "device" and len(mod.functions) > 1:
            for gv, fn in mod.functions.items():
                local = access_roles(tvm.IRModule({gv: fn}))
                domain = {origin for signature in local.values() for origin, _ in signature}
                mapped = {}
                for identity, pointer in buffers.items():
                    if pointer in local:
                        mapped[identity] = pointer
                        continue
                    signature = {role for role in previous_roles.get(identity, ()) if role[0] in domain}
                    matches = [ptr for ptr, actual in local.items() if actual == signature]
                    if signature and len(matches) == 1:
                        mapped[identity] = matches[0]
                kernel_buffers[gv.name_hint] = mapped
        envelope = json.loads(tvm.ir.save_json([mod, buffers, layouts, kernel_buffers]))
        module_ref, map_ref, layout_ref, kernels_ref = envelope["nodes"][envelope["root_index"]]["data"]
        pairs = envelope["nodes"][map_ref]["data"]
        origins_map = {envelope["nodes"][k]["data"]: v for k, v in zip(pairs[::2], pairs[1::2])}
        envelope["root_index"] = module_ref
        envelope["buffer_origins"] = origins_map
        envelope["layout_maps"] = layout_ref
        envelope["kernel_buffer_origins"] = kernels_ref
        snapshots[stage] = envelope

    def access_roles(mod):
        roles = {}

        def record(ptr, mode, origin):
            if origin is not None:
                for flag, name in ((1, "read"), (2, "write")):
                    if mode & flag:
                        roles.setdefault(ptr, set()).add((origin, name))

        def expression(node, origin):
            if isinstance(node, tirx.BufferLoad):
                record(node.buffer.data, 1, origin)
                for index in node.indices:
                    expression(index, origin)
            elif isinstance(node, tirx.Call):
                name = getattr(node.op, "name", "")
                if name == "tl.region":
                    record(node.args[0].buffer.data, int(node.args[1]), origin)
                    return
                if name == "tirx.tvm_access_ptr":
                    record(node.args[1], int(node.args[4]), origin)
                if name == "tl.ppu_aiu_load":
                    record(node.args[1], 1, origin)
                for arg in node.args:
                    expression(arg, origin)
            else:
                for field in ("a", "b", "value", "condition", "true_value", "false_value"):
                    child = getattr(node, field, None)
                    if isinstance(child, tirx.PrimExpr):
                        expression(child, origin)

        def statement(node, origin=None):
            if isinstance(node, tirx.AttrStmt) and node.attr_key == ORIGIN:
                origin = str(node.node)
            if isinstance(node, tirx.BufferStore):
                record(node.buffer.data, 2, origin)
                expression(node.value, origin)
            elif isinstance(node, tirx.Evaluate):
                expression(node.value, origin)
            elif isinstance(node, tirx.SeqStmt):
                for child in node.seq:
                    statement(child, origin)
            elif isinstance(node, tirx.SBlockRealize):
                statement(node.block, origin)
            else:
                for field in ("init", "body", "then_case", "else_case"):
                    child = getattr(node, field, None)
                    if isinstance(child, tirx.Stmt):
                        statement(child, origin)

        for fn in mod.functions.values():
            if isinstance(fn, tirx.PrimFunc):
                statement(fn.body)
        return roles

    @tirx.transform.prim_func_pass(opt_level=0)
    def attach_origins(fn, mod, ctx):
        def visit(node):
            candidates = list(node.alloc_buffers) if isinstance(node, tirx.SBlock) else []
            if isinstance(node, tirx.AllocBuffer):
                candidates.append(node.buffer)
            for buffer in candidates:
                if not any(buffer.data.same_as(value) for value in buffers.values()):
                    buffers[f"buf{len(buffers)}"] = buffer.data

        for buffer in fn.buffer_map.values():
            buffers[f"buf{len(buffers)}"] = buffer.data
        tirx.stmt_functor.post_order_visit(fn.body, visit)

        def post(node):
            if isinstance(node, (tirx.Evaluate, tirx.BufferStore)):
                identity = f"op{len(origins)}"
                origins.append(identity)
                return tirx.AttrStmt(tirx.StringImm(identity), ORIGIN, 0, node)
            return None

        return fn.with_body(tirx.stmt_functor.ir_transform(fn.body, None, post))

    original = tilelang.ppu.transform.LayoutInference

    def layout_factory(*args, **kwargs):
        return tvm.transform.Sequential([original(*args, **kwargs), attach_origins])

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_before_pass(self, mod, info):
            if info.name == "tl.ReducerPlanAndMaterialize":
                if not origins:
                    raise ValueError("semantic snapshot reached before origin attachment")
                save("semantic", mod)

        def run_after_pass(self, mod, info):
            passes.append(info.name)
            if info.name == "tl.ReducerPlanAndMaterialize":
                save("materialized", mod)
            elif info.name == "tl.ppu.LowerTileOp":
                save("tile_lowered", mod)

    # Factory patching is scoped and restored even if compilation fails. This
    # export API serializes its own calls; don't compile concurrently elsewhere
    # in this process while exporting. Separate worker processes are supported.
    with _LOCK, patch.object(tilelang.ppu.transform, "LayoutInference", layout_factory):
        tvm_target = tvm.target.Target({"kind": "ppu", "arch": target})
        with tvm_target, tvm.transform.PassContext(opt_level=3, config=configs, instruments=[Capture()]):
            _, device, _, _, _ = lower_to_host_device_ir(
                prim_func, create_backend_context(tvm_target, "c", "tvm_ffi")
            )
        save("device", device)
    if set(snapshots) != {"semantic", "materialized", "tile_lowered", "device"}:
        raise ValueError(f"compiler pipeline contract changed: captured {sorted(snapshots)}")
    compiler_files = ["tilelang/ppu/pipeline.py", "tilelang/engine/lower.py"]
    provenance = dict(
        compiler_commit=commit,
        compiler_files={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in compiler_files},
        target=target,
        pass_configs=configs,
        bindings=dict(bindings or {}),
        kernel=str(prim_func.attrs["global_symbol"]),
        passes=passes,
        origin_protocol="compiler-carried-attr-v1",
    )
    bundle = dict(
        schema=SCHEMA,
        provenance=provenance,
        origins=origins,
        buffer_lineage=buffer_lineage,
        artifacts={k: dict(sha256=digest(v), ir=v) for k, v in snapshots.items()},
    )
    # Include the identity/configuration and all artifact hashes in the seal;
    # it detects accidental mixing, not malicious edits or authenticity.
    bundle["bundle_sha256"] = digest(bundle)
    bundle["export_seconds"] = perf_counter() - start
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factory", type=Path, help="Python file defining make_prim_func(**bindings)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--bindings", type=Path, help="JSON static factory arguments")
    parser.add_argument("--pass-configs", type=Path, help="JSON compiler pass options")
    args = parser.parse_args()
    bindings = json.loads(args.bindings.read_text()) if args.bindings else {}
    configs = json.loads(args.pass_configs.read_text()) if args.pass_configs else {}
    factory = runpy.run_path(str(args.factory))["make_prim_func"]
    from tilelang import tvm

    with tvm.target.Target({"kind": "ppu", "arch": "ppu_15"}):
        prim = factory(**bindings)
    bundle = export(prim, args.output, bindings=bindings, pass_configs=configs)
    print(
        json.dumps(
            dict(
                output=str(args.output),
                sha256=bundle["bundle_sha256"],
                export_seconds=bundle["export_seconds"],
            )
        )
    )


if __name__ == "__main__":
    main()
