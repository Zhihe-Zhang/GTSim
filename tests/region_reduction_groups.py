"""Communication execution domains, rounding boundaries, and logical outputs."""

import gzip
from copy import deepcopy
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_region_model import Profile, Program, default_profile, operation
from gtsim_region_tile import BundleCompiler, TileExtractor, compile_bundle
from gtsim_region_runtime import Simulator
from gtsim_tile_bundle import IR
from gtsim_tile_export import digest
from gtsim_reduction_groups import fragment_slots
from revalidate_issue16 import packing_review, prepared_signature, seeded_tree

DATA = ROOT / "tests/data/tile_bundles/issue16"


def load(name):
    return json.loads(gzip.decompress((DATA / (name + ".json.gz")).read_bytes()))


def seal(bundle):
    for artifact in bundle["artifacts"].values():
        artifact["sha256"] = digest(artifact["ir"])
    bundle["bundle_sha256"] = digest(
        {k: v for k, v in bundle.items() if k not in ("bundle_sha256", "export_seconds")}
    )
    return bundle


def mask_origin(bundle, participants):
    """Synthetic IR mutation for mask validation, not a compiler-generated fixture."""
    ir = IR(bundle["artifacts"]["device"]["ir"])
    origin = next(
        r
        for refs in ir.occurrences().values()
        for r in refs
        if any(
            ir.kind(x) == "tirx.Call" and ir.call(x)[0] == "tirx.call_extern"
            for stmt in ir.statements(ir.data(r)["body"])
            for x in ir.expressions(stmt)
        )
    )
    axis = next(
        ir.data(n["data"]["node"])["var"]
        for n in ir.nodes
        if n["type"] == "tirx.AttrStmt"
        and ir.data(n["data"]["attr_key"]) == "thread_extent"
        and ir.data(ir.data(n["data"]["node"])["thread_tag"]) == "threadIdx.x"
    )
    bound = len(ir.nodes)
    ir.nodes.extend(
        [
            dict(type="ir.IntImm", data=dict(dtype="int32", value=participants, span=0)),
            dict(type="tirx.LT", data=dict(dtype="bool", a=axis, b=bound, span=0)),
            dict(
                type="tirx.IfThenElse",
                data=dict(
                    condition=bound + 1,
                    then_case=ir.data(origin)["body"],
                    else_case=0,
                    span=0,
                ),
            ),
        ]
    )
    ir.data(origin)["body"] = bound + 2
    return seal(bundle)


class ReductionGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = Profile(default_profile())
        cls.documents = {
            p.name.removesuffix(".json.gz"): compile_bundle(
                json.loads(gzip.decompress(p.read_bytes())), cls.profile
            )
            for p in DATA.glob("*.json.gz")
        }

    def test_sinkhorn_replicas_and_iteration_work(self):
        doc = self.documents["sinkhorn_t256"]
        groups = doc["analysis"]["reduction_execution_groups"]
        self.assertEqual(len(groups), 5)
        for group in groups:
            self.assertEqual(group["outputs"], [0, 1, 2, 3])
            self.assertEqual([len(c["threads"]) for c in group["calls"]], [32, 32])
            self.assertEqual(sum(len(c["output_threads"]["0"]) for c in group["calls"]), 16)
        self.assertEqual({g["calls"][0]["stride"] for g in groups}, {1, 4})
        summary = Program(doc, self.profile).summary()
        self.assertEqual(summary["physical_service_cycles"]["cu:SHFL"] / 256, 164)
        self.assertEqual(summary["work"]["requested_bytes:read"], 52224)
        self.assertEqual(summary["work"]["useful_flops"], 475136)

    def test_independent_warps_do_not_share_rounding(self):
        doc = self.documents["full_warp"]
        groups = doc["analysis"]["reduction_execution_groups"]
        self.assertEqual([g["outputs"] for g in groups], [[0], [1], [2], [3]])
        self.assertEqual([g["calls"][0]["threads"][0] // 32 for g in groups], [0, 1, 2, 3])
        self.assertEqual(
            Program(doc, self.profile).summary()["physical_service_cycles"]["cu:SHFL"],
            20,
        )

    def test_shared_stages_retain_bytes_barriers_and_workspace(self):
        doc = self.documents["cross_warp"]
        group = doc["analysis"]["reduction_execution_groups"][0]
        self.assertEqual(group["outputs"], [0, 1])
        self.assertEqual(len(group["calls"][0]["threads"]), 128)
        template = next(t for t in doc["templates"] if t["id"] == group["region"])
        self.assertEqual(
            sum(o.get("bytes", 0) for o in template["operations"] if o.get("port") == "TSM"),
            1024,
        )
        self.assertEqual(sum(o["kind"] == "delay" for o in template["operations"]), 2)
        region = next(r for p in doc["phases"] for r in p["regions"] if r["id"] == group["region"])
        self.assertTrue(any(v.startswith(group["calls"][0]["allocation"] + ":") for v in region["writes"]))

    def test_masks_keep_replica_cost_and_reject_incomplete_exchange(self):
        for participants, cycles in [(16, 2), (32, 2), (48, 4), (64, 4)]:
            doc = compile_bundle(mask_origin(load("rows_sum"), participants), self.profile)
            groups = doc["analysis"]["reduction_execution_groups"]
            self.assertEqual(sum(len(c["threads"]) for c in groups[0]["calls"]), participants)
            self.assertEqual(
                Program(doc, self.profile).summary()["physical_service_cycles"]["cu:SHFL"],
                cycles,
            )
        with self.assertRaisesRegex(ValueError, "XOR participation"):
            compile_bundle(mask_origin(load("rows_sum"), 15), self.profile)

    def test_tail_load_mask_does_not_remove_neutral_reduction_participants(self):
        doc = self.documents["tail"]
        summary = Program(doc, self.profile).summary()
        self.assertEqual(summary["work"]["requested_bytes:read"], 4 * 29 * 4)
        self.assertEqual(summary["physical_service_cycles"]["cu:SHFL"], 20)
        self.assertEqual(
            sum(len(c["threads"]) for g in doc["analysis"]["reduction_execution_groups"] for c in g["calls"]),
            128,
        )

    def test_rounding_invariant_under_syntax_packing(self):
        def op(elements, groups):
            return operation(
                dict(
                    id="s",
                    kind="vector",
                    op="shuffle_xor",
                    dtype="float32",
                    elements=elements,
                    rounding_groups=groups,
                ),
                self.profile,
            )

        split = [op(4, [4]), op(12, [12])]
        merged = op(16, [4, 12])
        self.assertEqual(sum(x.service["cu:SHFL"] for x in split), merged.service["cu:SHFL"])
        self.assertEqual(merged.service["cu:SHFL"], 2)
        self.assertEqual(op(16, [16]).service["cu:SHFL"], 1)  # Different execution mapping.
        for groups in [[], [0, 16], [True, 15], [4], "16"]:
            with self.assertRaises(ValueError):
                op(16, groups)

    def test_search_does_not_accept_unproved_vector_or_reduction_packing(self):
        for mode in ("pack4", "pack16", "pack64", "async+pack16", "both+pack16"):
            self.assertFalse(packing_review(mode)["eligible"])
            self.assertEqual(packing_review(mode)["status"], "unverified_execution_mapping")
        self.assertTrue(packing_review("async")["eligible"])

    def test_prepared_replay_signature_keeps_execution_mapping(self):
        doc = deepcopy(self.documents["rows_sum"])
        program = Program(doc, self.profile)
        before = prepared_signature(program, None)
        Simulator(program).run()
        self.assertEqual(before, prepared_signature(program, None))
        shuffle = next(o for t in doc["templates"] for o in t["operations"] if o.get("op") == "shuffle_xor")
        shuffle["rounding_groups"] = [16, 48]
        self.assertNotEqual(before, prepared_signature(Program(doc, self.profile), None))

    def test_seeded_domains_require_total_partition_and_identical_inputs(self):
        doc = dict(source={"bundle": "sealed"}, inputs={"index": [0, 1]}, grid=[2, 1, 1], kernel=None)
        seed = dict(
            document=doc, tree=dict(axis=0, middle=1, children={"0": {"leaf": True}, "1": {"leaf": True}})
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps(seed))
            tree = seeded_tree(path, doc)
            self.assertEqual(set(tree["children"]), {0, 1})
            self.assertIsNone(seeded_tree(path, dict(doc, inputs={"index": [1, 0]})))
            del seed["tree"]["children"]["1"]
            path.write_text(json.dumps(seed))
            with self.assertRaisesRegex(ValueError, "partition split"):
                seeded_tree(path, doc)

    def test_syntax_packing_with_same_ready_boundary_keeps_timing(self):
        results = []
        for groups in ([[4], [12]], [[4, 12]]):
            doc = json.loads((ROOT / "workloads/regions/elementwise.json").read_text())
            operations = [dict(id="ready", kind="delay", cycles=7, source="same input availability")]
            for index, domain in enumerate(groups):
                operations.append(
                    dict(
                        id=f"s{index}",
                        kind="vector",
                        op="shuffle_xor",
                        dtype="float32",
                        elements=sum(domain),
                        rounding_groups=domain,
                        depends=["ready"],
                    )
                )
            operations.append(
                dict(
                    id="consumer",
                    kind="vector",
                    op="add",
                    dtype="float32",
                    elements=1,
                    depends=[f"s{i}" for i in range(len(groups))],
                )
            )
            doc["templates"][0].update(execution="dag", chunks=1, operations=operations)
            results.append(Simulator(Program(doc, self.profile)).run())
        self.assertEqual(results[0]["physical_service_cycles"], results[1]["physical_service_cycles"])
        self.assertEqual(results[0]["cycles"], results[1]["cycles"])

    def test_shared_expression_node_does_not_merge_distinct_call_sites_or_iterations(
        self,
    ):
        extractor = TileExtractor.__new__(TileExtractor)
        call = self.documents["rows_sum"]["analysis"]["reduction_execution_groups"][0]["calls"][0]
        for other in (
            dict(call, call=call["call"] + 1),
            dict(call, instance=[[123, 1]]),
        ):
            operations = []
            extractor.group_communication(operations, [call, other], [])
            self.assertEqual(
                sum(operation(o, self.profile).service.get("cu:SHFL", 0) for o in operations),
                4,
            )

    def test_sinkhorn_replicated_inputs_and_final_writeback_mask(self):
        compiler = BundleCompiler(load("sinkhorn_t256"), self.profile)
        ir = compiler.device
        # The final global store is the frozen fixture's matrix result. Inspect
        # its enclosing IR predicate, not a hand-written estimate of valid lanes.
        stores = [
            r
            for r in ir.statements(ir.body)
            if ir.kind(r) == "tirx.BufferStore"
            and ir.scope(ir.data(ir.data(r)["buffer"])["data"]) == "global"
        ]
        store = stores[-1]
        path = (*compiler.reduction_groups.paths[store], store)
        axes = compiler.reduction_groups.axes
        participants, addresses = [], []
        for tid in range(64):
            env = {var: tid if tag == "threadIdx.x" else 0 for tag, var in axes.items()}
            active = True
            for ref in path:
                if ir.kind(ref) == "tirx.IfThenElse":
                    branch = ir.data(ref)
                    active &= bool(ir.scalar(branch["condition"], env)) == (branch["then_case"] in path)
            if active:
                participants.append(tid)
                addresses.append(ir.scalar(ir.data(ir.data(store)["indices"])[0], env))
        self.assertEqual(participants, list(range(16)))
        self.assertEqual(len(set(addresses)), 16)
        semantic = compiler.semantic
        layout = next(
            layout
            for layout in compiler.reduction_groups.layouts.values()
            if semantic.kind(layout) == "tl.Fragment"
            and [semantic.scalar(r, {}) for r in semantic.data(semantic.data(layout)["input_size"])] == [4, 4]
        )
        inputs = fragment_slots(semantic, layout)
        self.assertEqual(len(inputs), 64)
        self.assertEqual([inputs[t, 0] for t in range(64)], list(range(16)) * 4)

    def test_fragment_output_and_typed_butterfly_values(self):
        # Each logical output is checked independently against its exact XOR
        # tree. Replicated copies must agree; no reassociation to a flat sum.
        for name in (
            "rows_sum",
            "cols_min",
            "rows_max_fp16",
            "cols_sum_bf16",
            "full_warp",
            "stride8",
        ):
            compiler = BundleCompiler(load(name), self.profile)
            semantic = compiler.semantic
            origin = next(g["origin"] for g in self.documents[name]["analysis"]["reduction_execution_groups"])
            call = next(
                x
                for root in semantic.occurrences()[origin]
                for stmt in semantic.statements(semantic.data(root)["body"])
                for x in semantic.expressions(stmt)
                if semantic.kind(x) == "tirx.Call" and semantic.call(x)[0] == "tl.tileop.reduce"
            )
            args = semantic.call(call)[1]
            buffer = semantic.data(semantic.call(args[0])[1][0])["buffer"]
            source = fragment_slots(semantic, compiler.reduction_groups.layouts[buffer])
            shape = [semantic.scalar(x, {}) for x in semantic.data(semantic.data(buffer)["shape"])]
            axis = semantic.scalar(args[3], {})
            mode = semantic.scalar(args[2], {})
            dtype = semantic.data(buffer)["dtype"]

            def cast(x):
                if dtype == "float16":
                    return struct.unpack("e", struct.pack("e", x))[0]
                value = struct.unpack("f", struct.pack("f", x))[0]
                if dtype == "bfloat16":
                    bits = struct.unpack("I", struct.pack("f", value))[0]
                    value = struct.unpack(
                        "f",
                        struct.pack("I", (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000),
                    )[0]
                return value

            combine = {"sum": lambda a, b: cast(a + b), "max": max, "min": min}[mode]
            # Cancellation and small nonrepresentable terms exercise dtype
            # rounding at every tree level, rather than only exact integers.
            magnitudes = (1000.0, 0.0003, -1000.0, 1 / 3, -0.2)
            values = [cast(magnitudes[i % 5] + (i % 7) * 0.00007) for i in range(shape[0] * shape[1])]
            for group in self.documents[name]["analysis"]["reduction_execution_groups"]:
                for physical in group["calls"]:
                    lanes = physical["threads"]
                    self.assertTrue(all((t, 0) in source for t in lanes))
                    state = {t: values[source[t, 0]] for t in lanes}
                    distance = physical["span"] // 2
                    while distance >= physical["stride"]:
                        before = state.copy()
                        state = {t: combine(before[t], before[t ^ distance]) for t in lanes}
                        distance //= 2
                    for output, participants in physical["output_threads"].items():
                        output = int(output)
                        for t in participants:
                            self.assertEqual(
                                source[t, 0] // shape[1] if axis == 1 else source[t, 0] % shape[1],
                                output,
                            )
                        self.assertTrue(all(state[t] == state[participants[0]] for t in participants))
                        original = [
                            values[output * shape[1] + k] if axis == 1 else values[k * shape[1] + output]
                            for k in range(shape[axis])
                        ]
                        distance = len(original) // 2
                        while distance:
                            original = [combine(x, original[i ^ distance]) for i, x in enumerate(original)]
                            distance //= 2
                        self.assertEqual(state[participants[0]], original[0])

    def test_cross_warp_and_tail_output_values(self):
        for name, shape, valid, combine, neutral in (
            ("cross_warp", (2, 128), 128, min, float("inf")),
            ("tail", (4, 32), 29, lambda a, b: a + b, 0.0),
        ):
            compiler = BundleCompiler(load(name), self.profile)
            ir = compiler.semantic
            layout = next(
                layout
                for layout in compiler.reduction_groups.layouts.values()
                if ir.kind(layout) == "tl.Fragment"
                and tuple(ir.scalar(r, {}) for r in ir.data(ir.data(layout)["input_size"])) == shape
            )
            slots = fragment_slots(ir, layout)
            values = [
                float((i % 19) - 9) if i % shape[1] < valid else neutral for i in range(shape[0] * shape[1])
            ]
            for group in self.documents[name]["analysis"]["reduction_execution_groups"]:
                for call in group["calls"]:
                    state = {}
                    for tid in call["threads"]:
                        value = neutral
                        for (thread, slot), logical in sorted(slots.items()):
                            if thread == tid:
                                value = combine(value, values[logical])
                        state[tid] = value
                    distance = call["span"] // 2
                    while distance >= call["stride"]:
                        previous = state.copy()
                        state = {t: combine(previous[t], previous[t ^ distance]) for t in state}
                        distance //= 2
                    for row, threads in call["output_threads"].items():
                        expected = neutral
                        for value in values[int(row) * shape[1] : (int(row) + 1) * shape[1]]:
                            expected = combine(expected, value)
                        self.assertTrue(all(state[t] == expected for t in threads))


if __name__ == "__main__":
    unittest.main()
