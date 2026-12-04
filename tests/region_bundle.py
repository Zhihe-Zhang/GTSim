"""Dual-stage frontend: semantic work, physical reuse, and fail-closed joins."""

import gzip
import json
from math import prod
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_tile import BundleCompiler, compile_bundle, compile_bundle_specialized
from gtsim_tile_bundle import IR
from gtsim_tile_export import digest

DATA = ROOT / "tests/data/tile_bundles"


def load(name):
    return json.loads(gzip.decompress((DATA / (name + ".json.gz")).read_bytes()))


def seal(bundle):
    for artifact in bundle["artifacts"].values():
        artifact["sha256"] = digest(artifact["ir"])
    bundle["bundle_sha256"] = digest(
        {k: v for k, v in bundle.items() if k not in ("bundle_sha256", "export_seconds")}
    )
    return bundle


class BundleTests(unittest.TestCase):
    def test_compiled_layout_coordinates_match_affine_interpreter(self):
        class InterpretedLayout:
            def __init__(self, *args):
                self.variables = {}

            def tree(self, ref):
                self.variables[ref] = {None}  # Select the dependency-aware fallback.

        source = load("gemm_aiu_on")
        compiled = compile_bundle(source, self.profile)
        with patch("gtsim_region_tile.ScalarEvaluator", InterpretedLayout):
            interpreted = compile_bundle(source, self.profile)
        self.assertEqual(compiled, interpreted)

    def test_prepared_compiler_reuses_structure_without_leaking_state(self):
        source = load("gemm_aiu_on")
        sealed = digest(source)
        compiler = BundleCompiler(source, self.profile)
        first = compiler.compile()
        layouts = {k: id(v) for k, v in compiler.shared_layouts.items()}
        self.assertTrue(layouts)
        second = compiler.compile(concrete_loops=True)
        self.assertEqual(second, compile_bundle_specialized(source, self.profile, concrete_loops=True))
        self.assertEqual(first, compiler.compile())
        self.assertEqual(layouts, {k: id(v) for k, v in compiler.shared_layouts.items()})
        self.assertEqual(sealed, digest(source))
        self.assertNotIn("semantic_register_bytes", compiler.implementation)

    @classmethod
    def setUpClass(cls):
        cls.profile = Profile(default_profile())
        cls.documents = {}
        for name in (
            "gemm_aiu_on",
            "gemm_aiu_off",
            "softmax8x1024",
            "deferred_reduce",
            "fp4_expert_up_m256",
            "pointwise",
            "recurrence",
            "fill_value",
            "seeded_reduce",
            "fill_shared",
            "fill_fragment",
            "fill_loop",
        ):
            # The semantic path may reuse expression/range utilities, but must
            # never call either complete device-graph extraction entry point.
            with (
                patch("gtsim_region_tir.compile_tir", side_effect=AssertionError("device graph")),
                patch("gtsim_tilelang.build_block", side_effect=AssertionError("warp graph")),
            ):
                doc = compile_bundle(load(name), cls.profile)
            cls.documents[name] = doc
            Program(doc, cls.profile).summary()

    def test_scalar_initializers_keep_real_semantic_and_device_loads(self):
        for name, opcode, expected in (
            ("fill_value", "tl.tileop.fill", 4),
            ("seeded_reduce", "tl.tileop.reducer_init", 65540),
        ):
            bundle = load(name)
            semantic = IR(bundle["artifacts"]["semantic"]["ir"])
            device = IR(bundle["artifacts"]["device"]["ir"])
            call = next(
                n
                for n in semantic.nodes
                if n["type"] == "tirx.Call" and semantic.data(n["data"]["op"]) == opcode
            )
            value = semantic.data(call["data"]["args"])[1]
            source = next(r for r in semantic.expressions(value) if semantic.kind(r) == "tirx.BufferLoad")
            ptr = semantic.data(semantic.data(source)["buffer"])["data"]
            identity = next(k for k, v in semantic.document["buffer_origins"].items() if v == ptr)
            lower_ptr = device.document["buffer_origins"][identity]
            self.assertTrue(
                any(
                    n["type"] == "tirx.BufferLoad" and device.data(n["data"]["buffer"])["data"] == lower_ptr
                    for n in device.nodes
                )
            )
            doc = self.documents[name]
            init = doc["phases"][0]["regions"][0]
            self.assertTrue(init["reads"])
            ops = next(t for t in doc["templates"] if t["id"] == init["template"])["operations"]
            memory = next(o for o in ops if o["kind"] == "memory")
            self.assertEqual(sum(b - a for a, b in memory["ranges"]), 4)
            self.assertEqual(memory.get("repeat", 1), 1)
            self.assertEqual(Program(doc, self.profile).summary()["work"]["requested_bytes:read"], expected)
            # Follow every internal edge through arithmetic to the target fill.
            ancestors = {}
            for op in ops:
                parents = set(op["depends"])
                ancestors[op["id"]] = parents | set().union(*(ancestors[p] for p in parents))
            fill = next(o for o in ops if o.get("op") == "fill")
            self.assertIn(memory["id"], ancestors[fill["id"]])

    def test_initializer_scalar_work_and_reducer_seed_once_per_output(self):
        doc = self.documents["fill_value"]
        arithmetic = [o for t in doc["templates"] for o in t["operations"] if o.get("op") == "add"]
        self.assertEqual([o["elements"] for o in arithmetic], [1])
        seeded = Program(self.documents["seeded_reduce"], self.profile).summary()["work"]
        unseeded = Program(self.documents["deferred_reduce"], self.profile).summary()["work"]
        self.assertEqual(seeded["useful_flops"] - unseeded["useful_flops"], 32)
        self.assertEqual(seeded["requested_bytes:read"] - unseeded["requested_bytes:read"], 4)
        for name in ("fill_value", "seeded_reduce"):
            events = []
            result = Simulator(Program(self.documents[name], self.profile), events.append).run()
            ready = {
                (e["region"], e.get("operation")): e["cycle"]
                for e in events
                if e["event"] == "operation_ready"
            }
            done = {
                (e["region"], e.get("operation")): e["cycle"]
                for e in events
                if e["event"] == "operation_complete"
            }
            for phase in self.documents[name]["phases"]:
                for region in phase["regions"]:
                    ops = next(t for t in self.documents[name]["templates"] if t["id"] == region["template"])[
                        "operations"
                    ]
                    for op in ops:
                        for parent in op["depends"]:
                            self.assertGreaterEqual(ready[region["id"], op["id"]], done[region["id"], parent])
            self.assertEqual(
                result["memory_stats"]["submitted_bytes"], result["memory_stats"]["completed_bytes"]
            )

    def test_initializers_preserve_local_producer_and_overwrite_order(self):
        for name, read_bytes, tsm_bytes in (("fill_shared", 512, 1028), ("fill_fragment", 4, 0)):
            doc = self.documents[name]
            regions = doc["phases"][0]["regions"]
            producer, fill, overwrite, output = regions
            self.assertTrue(fill["reads"])
            self.assertIn(producer["id"], {d["region"] for d in fill["depends"]})
            self.assertIn(fill["id"], {d["region"] for d in overwrite["depends"]})
            self.assertIn(fill["id"], {d["region"] for d in output["depends"]})
            work = Program(doc, self.profile).summary()["work"]
            self.assertEqual(work["requested_bytes:read"], read_bytes)
            self.assertEqual(work.get("bytes:TSM", 0), tsm_bytes)
            self.assertEqual(work["useful_flops"], 2)
            self.assertFalse(overwrite["reads"])  # Constant fill has no fabricated source.
            events = []
            Simulator(Program(doc, self.profile), events.append).run()
            starts = {e["region"]: e["cycle"] for e in events if e["event"] == "ready"}
            ends = {e["region"]: e["cycle"] for e in events if e["event"] == "complete"}
            for parent, child in ((producer, fill), (fill, overwrite), (fill, output)):
                self.assertGreaterEqual(starts[child["id"]], ends[parent["id"]])

    def test_unknown_value_and_extra_operands_fail_with_origin(self):
        bundle = load("fill_value")
        ir = IR(bundle["artifacts"]["semantic"]["ir"])
        call = next(
            n for n in ir.nodes if n["type"] == "tirx.Call" and ir.data(n["data"]["op"]) == "tl.tileop.fill"
        )
        value = ir.data(call["data"]["args"])[1]
        original = dict(ir.data(value))
        opref = len(ir.nodes)
        ir.nodes.extend(
            [
                dict(type="ir.Op", data="test.unmapped_value"),
                dict(type="ffi.Array", data=[original["a"], original["b"]]),
            ]
        )
        ir.nodes[value] = dict(
            type="tirx.Call", data=dict(dtype="float32", op=opref, args=opref + 1, annotations=0, span=0)
        )
        with self.assertRaisesRegex(ValueError, "semantic origin.*value parameter"):
            compile_bundle(seal(bundle), self.profile)
        bundle = load("fill_value")
        ir = IR(bundle["artifacts"]["semantic"]["ir"])
        call = next(
            n for n in ir.nodes if n["type"] == "tirx.Call" and ir.data(n["data"]["op"]) == "tl.tileop.copy"
        )
        args = ir.data(call["data"]["args"])
        args.append(args[0])
        with self.assertRaisesRegex(ValueError, "semantic origin.*copy parameters"):
            compile_bundle(seal(bundle), self.profile)

    def test_initializer_repeats_in_parameterized_loop(self):
        doc = self.documents["fill_loop"]
        phase = next(p for p in doc["phases"] if p["iterations"] > 1)
        self.assertEqual(phase["iterations"], 16)
        self.assertEqual(phase["window_kind"], "software")
        work = Program(doc, self.profile).summary()["work"]
        self.assertEqual(work["requested_bytes:read"], 16 * 4)
        self.assertEqual(work["requested_bytes:write"], 16 * 128 * 4)
        self.assertEqual(work["useful_flops"], 16)
        self.assertTrue(any(d["distance"] for r in phase["regions"] for d in r["depends"]))
        results = []
        for batch in (1, 3, 16):
            phase["window"] = batch
            results.append(Simulator(Program(doc, self.profile)).run())
        self.assertTrue(all(r["cycles"] == results[0]["cycles"] for r in results))
        self.assertTrue(all(r["memory_stats"] == results[0]["memory_stats"] for r in results))

    def test_gemm_work_routes_and_double_buffer(self):
        results = []
        for name, path in (("gemm_aiu_on", "l2"), ("gemm_aiu_off", "kvd")):
            doc = self.documents[name]
            summary = Program(doc, self.profile).summary()
            self.assertEqual(doc["grid"], [1, 2, 1])
            self.assertEqual(summary["work"]["useful_flops"], 2 * 128 * 64 * 96)
            self.assertEqual(summary["work"]["requested_bytes:read"], 2 * (64 * 96 + 96 * 64) * 2)
            self.assertEqual(summary["work"]["requested_bytes:write"], 128 * 64 * 2)
            self.assertEqual(doc["cta"]["tsm_bytes"], 16384)
            reads = [
                op
                for t in doc["templates"]
                for op in t["operations"]
                if op["kind"] == "memory" and op["access"] == "read"
            ]
            self.assertEqual({op["path"] for op in reads}, {path})
            self.assertEqual(doc["analysis"]["warp_nodes_created"], 0)
            results.append(Simulator(Program(doc, self.profile)).run())
        self.assertNotEqual(results[0]["cycles"], results[1]["cycles"])

    def test_same_index_chain_is_one_stream(self):
        doc = self.documents["pointwise"]
        streams = [t for t in doc["templates"] if t["execution"] == "stream"]
        self.assertEqual(len(streams), 1)
        self.assertEqual(streams[0]["chunks"], 4)
        self.assertEqual([op["op"] for op in streams[0]["operations"]], ["add", "exp2", "mul"])
        self.assertEqual([op["elements"] for op in streams[0]["operations"]], [128] * 3)
        self.assertEqual(len(doc["analysis"]["streaming_regions"][0]["members"]), 3)

    def test_cross_index_recurrence_retains_backedge(self):
        doc = self.documents["recurrence"]
        self.assertFalse(doc["analysis"]["streaming_regions"])
        phase = next(p for p in doc["phases"] if p["iterations"] > 1)
        self.assertEqual(phase["iterations"], 15)
        self.assertTrue(any(d["distance"] == 1 for r in phase["regions"] for d in r["depends"]))
        self.assertTrue(
            any(
                b["category"] == "algorithm" and "cross-index" in b["reason"]
                for b in doc["analysis"]["boundaries"]
            )
        )
        self.assertEqual(Program(doc, self.profile).summary()["work"]["useful_flops"], 15)
        Simulator(Program(doc, self.profile)).run()

    def test_softmax_reduction_rows_and_workspace(self):
        doc = self.documents["softmax8x1024"]
        self.assertEqual(doc["cta"]["tsm_bytes"], 512)
        reductions = [
            t for t in doc["templates"] if any(op.get("op") == "shuffle_xor" for op in t["operations"])
        ]
        self.assertEqual(len(reductions), 16)
        self.assertEqual([t["operations"][0]["elements"] for t in reductions], [1023] * 16)
        regions = {r["id"]: r for p in doc["phases"] for r in p["regions"]}
        previous = None
        for t in reductions:
            r = regions[t["id"]]
            if previous:
                self.assertIn(previous, {d["region"] for d in r["depends"]})
            previous = r["id"]
        # Row 0's pointwise stage must not gain a whole-eight-row dependency
        # simply because another row has a different reduction producer.
        exps = [t for t in doc["templates"] if any(op.get("op") == "exp2" for op in t["operations"])]
        self.assertEqual(len(exps), 8)
        first = regions[exps[0]["id"]]
        self.assertIn(reductions[0]["id"], {d["region"] for d in first["depends"]})
        self.assertNotIn(reductions[7]["id"], {d["region"] for d in first["depends"]})
        summary = Program(doc, self.profile).summary()
        self.assertEqual(summary["work"]["bytes:TSM"], 16 * 2 * 2 * 128 * 4)
        Simulator(Program(doc, self.profile)).run()

    def test_reducer_finalize_consumes_all_updates(self):
        doc = self.documents["deferred_reduce"]
        regions = [r for p in doc["phases"] for r in p["regions"]]
        templates = {t["id"]: t for t in doc["templates"]}
        updates = [
            r for r in regions if any(op.get("op") == "add" for op in templates[r["template"]]["operations"])
        ]
        self.assertEqual(len(updates), 4)
        final = next(
            r
            for r in regions
            if any(op.get("op") == "shuffle_xor" for op in templates[r["template"]]["operations"])
        )
        ancestors = {}
        for r in regions:
            parents = {d["region"] for d in r["depends"]}
            ancestors[r["id"]] = parents | set().union(*(ancestors[p] for p in parents))
        self.assertTrue({r["id"] for r in updates} <= ancestors[final["id"]])
        self.assertEqual(Program(doc, self.profile).summary()["work"]["requested_bytes:read"], 32 * 512 * 4)
        Simulator(Program(doc, self.profile)).run()

    def test_fp4_physical_reuse_bytes_and_compact_period(self):
        doc = self.documents["fp4_expert_up_m256"]
        self.assertEqual(doc["grid"], [18, 8, 1])
        self.assertEqual(doc["cta"]["tsm_bytes"], 10240)
        self.assertEqual(sum(a["bytes"] for a in doc["allocations"].values() if a["storage"] == "tsm"), 10240)
        summary = Program(doc, self.profile).summary()
        # Each iteration: A(FP8) and B(FP4) global -> TSM; B unpack
        # reads 2048 B and writes 4096 B; MMA reads 5120 B. Final
        # BF16 output crosses TSM twice. Sub-byte reads are not doubled.
        self.assertEqual(summary["work"]["bytes:TSM"], 144 * (160 * (3072 + 2048 + 4096 + 5120) + 2 * 8192))
        self.assertEqual(summary["work"]["requested_bytes:read"], 144 * 160 * (3072 + 128 + 32))
        self.assertEqual(summary["work"]["requested_bytes:write"], 256 * 2304 * 2)
        cube = 0
        ts = {t["id"]: t for t in doc["templates"]}
        for phase in doc["phases"]:
            for r in phase["regions"]:
                t = ts[r["template"]]
                cube += phase["iterations"] * sum(
                    2 * prod(op["mnk"]) for op in t["operations"] if op["kind"] == "cube"
                )
        self.assertEqual(cube * 144, 2 * 256 * 2304 * 5120)
        steady = next(p for p in doc["phases"] if p["iterations"] > 1)
        self.assertEqual(steady["iterations"], 79)
        self.assertGreater(steady["window"], 1)
        self.assertLess(len(doc["templates"]), 40)

    def test_corrupt_and_mixed_artifacts_rejected(self):
        b = load("gemm_aiu_on")
        b["artifacts"]["device"] = load("gemm_aiu_off")["artifacts"]["device"]
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            compile_bundle(b, self.profile)
        b = load("pointwise")
        b["artifacts"]["semantic"]["ir"]["nodes"][0]["type"] = "wrong"
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            compile_bundle(b, self.profile)

    def test_lost_origins_and_layout_rejected(self):
        b = load("softmax8x1024")
        ir = IR(b["artifacts"]["device"]["ir"])
        ref = next(iter(ir.occurrences().values()))[0]
        ir.nodes[ir.data(ref)["node"]]["data"]["value"] = 0
        with self.assertRaises((ValueError, TypeError, KeyError)):
            compile_bundle(seal(b), self.profile)
        b = load("softmax8x1024")
        for n in b["artifacts"]["semantic"]["ir"]["nodes"]:
            if n["type"] == "tl.Fragment":
                n["type"] = "missing.Fragment"
        with self.assertRaisesRegex(ValueError, "layout metadata"):
            compile_bundle(seal(b), self.profile)
        b = load("gemm_aiu_on")
        b["artifacts"]["device"]["ir"]["buffer_origins"].pop("buf0")
        with self.assertRaisesRegex(ValueError, "buffer origin"):
            compile_bundle(seal(b), self.profile)
        b = load("gemm_aiu_on")
        ir = b["artifacts"]["semantic"]["ir"]
        ir["nodes"][ir["layout_maps"]]["data"] = []
        with self.assertRaisesRegex(ValueError, "shared layout coordinate metadata"):
            compile_bundle(seal(b), self.profile)

    def test_compiler_identity_and_pass_order_rejected(self):
        for field, value, pattern in (
            ("compiler_commit", "unknown", "compiler revision"),
            ("target", "ppu_17", "target mismatch"),
            ("kernel", "different", "kernel identity"),
        ):
            b = load("pointwise")
            b["provenance"][field] = value
            with self.assertRaisesRegex(ValueError, pattern):
                compile_bundle(seal(b), self.profile)
        b = load("pointwise")
        b["provenance"]["passes"].reverse()
        with self.assertRaisesRegex(ValueError, "pass order"):
            compile_bundle(seal(b), self.profile)
        b = load("pointwise")
        b["provenance"]["compiler_files"]["tilelang/ppu/pipeline.py"] = "changed"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            compile_bundle(seal(b), self.profile)

    def test_lower_matrix_type_cannot_silently_change_work(self):
        b = load("gemm_aiu_on")
        ir = IR(b["artifacts"]["device"]["ir"])
        for index, node in enumerate(ir.nodes):
            if node["type"] == "tirx.Call" and ir.call(index)[0] == "tirx.ptx_mma":
                args = ir.call(index)[1]
                for ref in args[3:5]:
                    ir.nodes[ir.data(ref)["value"]]["data"] = "fp16"
        with self.assertRaisesRegex(ValueError, "GEMM dtype mismatch"):
            compile_bundle(seal(b), self.profile)

    def test_cli_single_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            run = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/gtsim_region.py"),
                    str(DATA / "pointwise.json.gz"),
                    "--report",
                    str(report),
                    "--python-cache",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            result = json.loads(report.read_text())
            self.assertEqual(result["frontend"], "tile-bundle")
            self.assertEqual(result["status"], "simulated")
            self.assertEqual(result["analysis"]["warp_nodes_created"], 0)


if __name__ == "__main__":
    unittest.main()
