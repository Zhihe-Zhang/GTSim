"""Compiler-exported control dependencies and logical/physical domain checks."""

import gzip
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_memory import union
from gtsim_region_tile import compile_bundle
from gtsim_tile_bundle import validate


def load(name):
    path = ROOT / "tests/data/tile_bundles/issue15" / (name + ".json.gz")
    return json.loads(gzip.decompress(path.read_bytes()))


class DomainTests(unittest.TestCase):
    def test_real_compiler_preserves_bind_and_thread_domain_cases(self):
        for bound, inline in (
            ("thread_bound", "thread_inline"),
            ("mixed_bind", "mixed_inline"),
            ("explicit_bind", "explicit_inline"),
        ):
            counts = []
            for name in (bound, inline):
                ir = validate(load(name))[0]["semantic"]
                counts.append(sum(n["type"] == "tirx.Bind" for n in ir.nodes))
            self.assertGreater(counts[0], counts[1])

    def check_producers(self, doc, result, trace, nested=False, output_allocation="global3"):
        regions = {r["id"]: r for p in doc["phases"] for r in p["regions"]}
        ancestors = {}

        def parents(name):
            if name not in ancestors:
                direct = {d["region"] for d in regions[name]["depends"]}
                ancestors[name] = direct | set().union(*(parents(p) for p in direct))
            return ancestors[name]

        def touches(region, direction, allocation):
            return any(doc["views"][v]["allocation"] == allocation for v in region[direction])

        ready = {e["region"]: e["cycle"] for e in trace if e["event"] == "ready"}
        done = {e["region"]: e["cycle"] for e in trace if e["event"] == "complete"}
        outputs = [r for r in regions.values() if touches(r, "writes", output_allocation)]
        self.assertTrue(outputs)
        for output in outputs:
            lineage = parents(output["id"])
            for allocation in ("global0", "global1") if nested else ("global0",):
                producers = [
                    r for r in regions.values() if touches(r, "reads", allocation) and r["id"] in lineage
                ]
                self.assertTrue(producers, (output["id"], allocation))
                for producer in producers:
                    self.assertGreaterEqual(ready[output["id"]], done[producer["id"]])
        self.assertEqual(result["completed_regions"], len(regions))

    def test_thread_conditions_gate_store_compute_and_atomic(self):
        for name in ("thread_bound", "thread_inline", "thread_compute", "thread_atomic"):
            for gates in ([1, 0], [0, 1], [1, 1]):
                for latency in (30, 900):
                    with self.subTest(name=name, gates=gates, latency=latency):
                        profile = Profile(default_profile())
                        profile.values["dram_latency_cycles"] = str(latency)
                        # Nested masks overlap only half of each outer subset.
                        second = [int(t % 4 < 2) for t in range(128)]
                        doc = compile_bundle(load(name), profile, {"I": gates, "J": second})
                        program = Program(doc, profile)
                        trace = []
                        result = Simulator(program, trace=trace.append).run()
                        nested = name in ("thread_compute", "thread_atomic")
                        self.check_producers(doc, result, trace, nested)
                        active = sum(gates[t % 2] > 0 and (not nested or second[t] > 0) for t in range(128))
                        op = "atomic_add" if name == "thread_atomic" else "write"
                        self.assertEqual(result["accounting"]["work"]["requested_bytes:" + op], active * 4)

    def test_static_conditions_have_no_condition_work_or_memory(self):
        profile = Profile(default_profile())
        doc = compile_bundle(load("thread_static"), profile)
        work = Program(doc, profile).summary()["work"]
        self.assertEqual(work.get("requested_bytes:read", 0), 0)
        self.assertEqual(work["requested_bytes:write"], 64 * 4)
        ops = [o for t in doc["templates"] for o in t["operations"]]
        self.assertFalse(any(o.get("op") == "compare" or o["kind"] == "delay" for o in ops))

    def test_mixed_bind_and_inline_are_rejected_consistently(self):
        for name in (
            "mixed_bind",
            "mixed_inline",
            "mixed_condition_bind",
            "mixed_condition_inline",
            "mixed_atomic",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "mixed logical/thread domain"):
                compile_bundle(load(name), Profile(default_profile()))

    def test_logical_conditions_keep_predicate_producers_without_thread_expansion(self):
        for name in ("logical_condition_bind", "logical_condition_inline"):
            profile = Profile(default_profile())
            doc = compile_bundle(load(name), profile, {"I": [1, 0]})
            trace = []
            result = Simulator(Program(doc, profile), trace=trace.append).run()
            self.check_producers(doc, result, trace, output_allocation="global1")
            self.assertEqual(result["accounting"]["work"]["requested_bytes:write"], 2 * 64 * 4)

    def test_inactive_branches_read_predicate_without_executing_the_body(self):
        for name in ("thread_bound", "thread_inline", "logical_condition_bind", "logical_condition_inline"):
            profile = Profile(default_profile())
            doc = compile_bundle(
                load(name),
                profile,
                {"I": [0, 0], "J": [1] * 128} if name.startswith("thread") else {"I": [0, 0]},
            )
            result = Simulator(Program(doc, profile)).run()
            work = result["accounting"]["work"]
            self.assertEqual(work.get("requested_bytes:write", 0), 0)
            self.assertEqual(work["requested_bytes:read"], 8)

    def test_explicit_mapping_preserves_work_and_all_producer_dependencies(self):
        profile = Profile(default_profile())
        programs = [
            Program(compile_bundle(load(name), profile), profile)
            for name in ("explicit_bind", "explicit_inline")
        ]
        self.assertEqual(programs[0].summary()["work"], programs[1].summary()["work"])
        self.assertEqual(programs[0].summary()["work"]["requested_bytes:read"], 1028)
        traces = ([], [])
        results = [Simulator(program, trace=trace.append).run() for program, trace in zip(programs, traces)]
        self.assertEqual(results[0]["accounting"]["work"], results[1]["accounting"]["work"])
        for program, trace in zip(programs, traces):
            doc = program.document
            regions = {r["id"]: r for p in doc["phases"] for r in p["regions"]}
            ready = {e["region"]: e["cycle"] for e in trace if e["event"] == "ready"}
            done = {e["region"]: e["cycle"] for e in trace if e["event"] == "complete"}
            for region in regions.values():
                output = [
                    doc["views"][v] for v in region["writes"] if doc["views"][v]["allocation"] == "global1"
                ]
                if not output:
                    continue
                ancestors, todo = set(), [region["id"]]
                while todo:
                    name = todo.pop()
                    if name not in ancestors:
                        ancestors.add(name)
                        todo.extend(d["region"] for d in regions[name]["depends"])
                reads = union(
                    span
                    for name in ancestors
                    for v in regions[name]["reads"]
                    if doc["views"][v]["allocation"] == "global0"
                    for span in doc["views"][v]["ranges"]
                )
                for lo, hi in [(0, 4), *(span for view in output for span in view["ranges"])]:
                    self.assertTrue(any(a <= lo and hi <= b for a, b in reads))
                for dep in region["depends"]:
                    self.assertGreaterEqual(ready[region["id"]], done[dep["region"]])


if __name__ == "__main__":
    unittest.main()
