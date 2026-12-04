"""ISSUE 13: software iteration batches must not act as hardware admission."""

import copy
import gzip
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
from gtsim_region_frontier import Frontier, Intervals, difference, intersection
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_pipeline import infer_window
from gtsim_region_runtime import CTA, Simulator
from gtsim_region_tir import compile_tir
from gtsim_region_tile import compile_bundle
from region_memory import memory_program
from region_tir_cases import buffered_loop


def independent(count=8, mixed=False, ctas=1):
    doc = memory_program(count * 128, repeat=count, ctas=ctas)
    doc["views"]["data"].update(shape=[128], ranges=[[0, 128]], shift=[0, 0, 0, 128, 0])
    template = doc["templates"][0]
    template["operations"][0].update(ranges=[[0, 128]], shift=[0, 0, 0, 128, 0])
    phase = doc["phases"][0]
    if mixed:
        source = phase["regions"][0]
        doc["templates"].append(
            dict(
                id="vector",
                view="data",
                chunks=1,
                execution="dag",
                evidence="test compute after read",
                operations=[dict(id="v", kind="vector", op="exp2", dtype="float32", elements=32)],
            )
        )
        phase["regions"].append(
            dict(
                id="vector",
                template="vector",
                reads=["data"],
                writes=[],
                depends=[
                    dict(
                        region=source["id"],
                        distance=0,
                        lanes="same",
                        view="data",
                        event="complete",
                        reason="read result",
                    )
                ],
            )
        )
    reasons = []
    infer_window(doc, phase, set(), reasons)
    assert not reasons
    return doc


def run(doc, profile=None, strategy="components", warm=False):
    events = []
    simulator = Simulator(
        Program(copy.deepcopy(doc), profile or Profile(default_profile())),
        events.append,
        event_strategy=strategy,
    )
    if warm:
        simulator.memory.cache("KVD", 0).fill("data", [(128, 256)])
    return simulator.run(), events


def times(events):
    return {
        (
            e["event"],
            e["cta"],
            e.get("phase"),
            e.get("lane"),
            e.get("iteration"),
            e.get("region"),
            e.get("operation"),
        ): e["cycle"]
        for e in events
        if e["event"] in ("ready", "complete", "operation_ready", "operation_complete")
    }


class FrontierTests(unittest.TestCase):
    def test_successor_wakeups_match_full_frontier_scan(self):
        progress = Simulator.progress_region

        def scan_operations(simulator, cta, state):
            state.operations_dirty = True
            return progress(simulator, cta, state)

        class ScanFrontier(Frontier):
            def ready_instances(self):
                self.dirty = {
                    (lane, index) for lane in range(self.lanes) for index in range(len(self.phase["regions"]))
                }
                yield from super().ready_instances()

        documents = [independent(17, True, 3)]
        for name in ("gemm_aiu_on", "gemm_aiu_off", "recurrence"):
            bundle = json.loads(
                gzip.decompress((ROOT / "tests/data/tile_bundles" / (name + ".json.gz")).read_bytes())
            )
            documents.append(compile_bundle(bundle, Profile(default_profile())))
        for doc in documents:
            indexed = run(doc, warm=True)
            with (
                patch("gtsim_region_frontier.Frontier", ScanFrontier),
                patch.object(Simulator, "progress_region", scan_operations),
            ):
                scanned = run(doc, warm=True)
            self.assertEqual(indexed, scanned)  # Full ordered trace, including bandwidth service.

    def test_only_direct_successors_are_rechecked(self):
        regions = [
            dict(id=str(i), depends=[] if i == 0 else [dict(region=str(i - 1), distance=0, lanes="same")])
            for i in range(1000)
        ]
        frontier = Frontier(dict(iterations=1, window=1, regions=regions), 1)
        self.assertEqual(list(frontier.ready_instances()), [(0, 0, 0)])
        for i in range(20):
            frontier.finish(SimpleNamespace(lane=0, iteration=0, spec=regions[i]))
            with patch.object(frontier, "available", wraps=frontier.available) as checks:
                self.assertEqual(list(frontier.ready_instances()), [(0, 0, i + 1)])
                self.assertEqual(checks.call_count, 1)

    def assert_execution_equal(self, first, second):
        a, at = first
        b, bt = second
        self.assertAlmostEqual(a["cycles"], b["cycles"], places=8)
        self.assertEqual(a["accounting"]["work"], b["accounting"]["work"])
        self.assertEqual(a.get("memory_stats"), b.get("memory_stats"))
        self.assertEqual(a["physical_service_cycles"], b["physical_service_cycles"])
        self.assertEqual(times(at), times(bt))

    def test_issue_reproducer_and_true_semantic_windows(self):
        doc = independent()
        phase = doc["phases"][0]
        self.assertEqual(phase["window_kind"], "software")
        self.assertFalse(phase["regions"][0]["depends"])
        reference = run(doc)
        self.assertAlmostEqual(reference[0]["cycles"], 447.041)
        for batch in (1, 2, 4, 8, 10000):
            phase["window"] = batch
            self.assert_execution_equal(reference, run(doc))
        values = []
        phase["window_kind"] = "semantic"
        for window in (2, 4, 8):
            phase["window"] = window
            values.append(run(doc)[0]["cycles"])
        self.assertAlmostEqual(values[0], 1761.26)
        self.assertAlmostEqual(values[1], 883.8433333333)
        self.assertAlmostEqual(values[2], 447.041)

    def test_batch_invariance_latency_mixed_regions_cache_and_cus(self):
        for count in (3, 8, 17):
            for latency in (0, 300, 3000):
                for mixed in (False, True):
                    with self.subTest(count=count, latency=latency, mixed=mixed):
                        doc = independent(count, mixed, ctas=2)
                        hw = Profile(default_profile())
                        hw.values.update(dram_latency_cycles=str(latency), cu_count="2")
                        reference = run(doc, hw, warm=True)
                        for batch in (1, 3, count + 3):
                            doc["phases"][0]["window"] = batch
                            self.assert_execution_equal(reference, run(doc, hw, warm=True))
                        eager = copy.deepcopy(doc)
                        eager["phases"][0].update(window_kind="semantic", window=count)
                        self.assert_execution_equal(reference, run(eager, hw, warm=True))

    def test_compute_only_and_latency_ports(self):
        doc = independent(9, True)
        doc["memory_model"] = "explicit-service"
        doc["templates"][0]["operations"] = [dict(id="port", kind="port", port="TSM", bytes=128)]
        reference = run(doc)
        for batch in (1, 2, 9):
            doc["phases"][0]["window"] = batch
            self.assert_execution_equal(reference, run(doc))
        doc["templates"][0]["operations"] = [
            dict(id="v", kind="vector", op="add", dtype="float32", elements=32)
        ]
        reference = run(doc)
        doc["phases"][0]["window"] = 1
        self.assert_execution_equal(reference, run(doc))

    def test_mixed_write_atomic_routes_and_event_strategies(self):
        for model in ("basic", "legacy"):
            for path in ("l2", "kvd"):
                doc = independent(8, ctas=2)
                doc["allocations"]["data"]["bytes"] = 2048
                doc["views"]["data"]["shift"][0] = 1024
                spec = doc["phases"][0]["regions"][0]
                spec["writes"] = ["data"]
                ops = doc["templates"][0]["operations"]
                ops[0]["shift"][0] = 1024
                ops[0]["path"] = path
                ops.extend(
                    [
                        dict(ops[0], id="write", access="write", depends=["access"]),
                        dict(ops[0], id="atomic", access="atomic_add", path="l2", depends=["write"]),
                    ]
                )
                hw = Profile(default_profile(), model=model)
                hw.values["cu_count"] = "2"
                reference = run(doc, hw)
                for batch in (1, 3, 20):
                    doc["phases"][0]["window"] = batch
                    self.assert_execution_equal(reference, run(doc, hw))
                scanned, events = run(doc, hw, strategy="scan")
                self.assertAlmostEqual(reference[0]["cycles"], scanned["cycles"], places=8)
                self.assertEqual(reference[0]["memory_stats"], scanned["memory_stats"])
                for key, value in reference[0]["physical_service_cycles"].items():
                    self.assertAlmostEqual(value, scanned["physical_service_cycles"][key], places=8)
                expected, actual = times(reference[1]), times(events)
                self.assertEqual(expected.keys(), actual.keys())
                for key in expected:
                    self.assertAlmostEqual(expected[key], actual[key], places=8)

    def test_real_slot_reuse_and_feedback_are_not_relaxed(self):
        doc = independent(8, True)
        phase = doc["phases"][0]
        read, consumer = phase["regions"]
        read["writes"] = ["x"]
        consumer["reads"].append("x")
        read["depends"] = [
            dict(
                region=consumer["id"],
                distance=1,
                initial="ready",
                lanes="same",
                view="x",
                event="complete",
                reason="one physical slot overwritten after consumption",
            )
        ]
        reference = run(doc)
        starts = times(reference[1])
        for i in range(1, 8):
            self.assertGreaterEqual(
                starts["ready", 0, 0, 0, i, read["id"], None],
                starts["complete", 0, 0, 0, i - 1, consumer["id"], None],
            )
        for batch in (1, 2, 8):
            phase["window"] = batch
            self.assert_execution_equal(reference, run(doc))
        read["depends"] = []
        phase["window"] = 1
        with self.assertRaisesRegex(ValueError, "reuse|feedback"):
            Program(doc, Profile(default_profile()))

    def test_out_of_order_completion_and_cross_lane_join(self):
        root = dict(id="a", depends=[])
        child = dict(id="b", depends=[dict(region="a", distance=2, lanes="all")])
        frontier = Frontier(dict(iterations=12, window=1, regions=[root, child]), 2)
        initial = list(frontier.ready_instances())
        self.assertIn((0, 1, 1), initial)  # explicit negative predecessor seed
        self.assertNotIn((0, 4, 1), initial)
        frontier.finish(SimpleNamespace(lane=0, iteration=2, spec=root))
        self.assertFalse(list(frontier.ready_instances()))
        frontier.finish(SimpleNamespace(lane=1, iteration=2, spec=root))
        self.assertEqual(list(frontier.ready_instances()), [(0, 4, 1), (1, 4, 1)])

    def test_blocked_million_iteration_chain_stays_parameterized(self):
        region = dict(id="r", depends=[dict(region="r", distance=1, lanes="same", initial="ready")])
        phase = dict(iterations=1000000, window=7, window_kind="software", regions=[region])
        cta = CTA(0, 0, SimpleNamespace(lanes=1, phases=[phase]))
        for iteration in range(20):
            cta.refresh()
            self.assertEqual(list(cta.states), [(0, iteration, "r")])
            cta.states[0, iteration, "r"].done = True
        self.assertEqual(cta.frontier.launched[0, "r"].ranges, [(0, 20)])

    def test_interval_algebra_against_sets(self):
        rng = random.Random(1313)
        for _ in range(50):
            sets = []
            for side in range(2):
                actual = Intervals()
                expected = set()
                for _ in range(40):
                    a = rng.randrange(100)
                    b = a + rng.randrange(1, 10)
                    actual.add(a, b)
                    expected.update(range(a, b))
                sets.append((actual.ranges, expected))
            expand = lambda ranges: {n for a, b in ranges for n in range(a, b)}
            self.assertEqual(expand(intersection(sets[0][0], sets[1][0])), sets[0][1] & sets[1][1])
            self.assertEqual(expand(difference(sets[0][0], sets[1][0])), sets[0][1] - sets[1][1])

    def test_device_and_bundle_frontends_use_dependency_domains(self):
        profile = Profile(default_profile())
        device = compile_tir(buffered_loop(2), profile)
        source = json.loads(
            gzip.decompress((ROOT / "tests/data/tile_bundles/recurrence.json.gz").read_bytes())
        )
        bundle = compile_bundle(source, profile)
        for doc in (device, bundle):
            phases = [p for p in doc["phases"] if p["iterations"] > 1]
            self.assertTrue(phases)
            self.assertTrue(all(p["window_kind"] == "software" for p in phases))
            reference = run(doc)
            for p in phases:
                p["window"] = 1
            self.assert_execution_equal(reference, run(doc))

    def test_conservative_unproved_domain_is_explicit(self):
        doc = independent()
        phase = doc["phases"][0]
        phase.update(iterations=65, window=9)
        doc["allocations"]["data"]["bytes"] = 65 * 128
        warnings = []
        infer_window(doc, phase, set(), warnings)
        self.assertEqual((phase["window_kind"], phase["window"]), ("conservative", 1))
        self.assertTrue(warnings)


if __name__ == "__main__":
    unittest.main()
