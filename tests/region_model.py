"""Analytical and invariant tests for the explicit region prototype, not warp equivalence."""

import copy
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_region_model import Program, Profile, default_profile
from gtsim_region_runtime import CTA, Simulator, fair_rates


def example(name="elementwise"):
    return json.loads((ROOT / "workloads" / "regions" / (name + ".json")).read_text())


def profile(**overrides):
    result = Profile(default_profile(), model="legacy")
    result.values.update({key: str(value) for key, value in overrides.items()})
    return result


def simulate(doc, hw=None, events=None):
    return Simulator(Program(doc, hw or profile()), events.append if events is not None else None).run()


class RegionTests(unittest.TestCase):
    def test_semantic_retirement_handles_holes_windows_lanes_and_phase_reset(self):
        phases = [
            dict(iterations=3, window=2, regions=[dict(id="a"), dict(id="b")]),
            dict(iterations=1, window=1, regions=[dict(id="c")]),
        ]
        cta = CTA(0, 0, SimpleNamespace(lanes=2, phases=phases))
        cta.refresh()
        # Later iterations and lanes may complete before the head iteration.
        for key in ((0, 0, "b"), (0, 1, "a"), (0, 1, "b"), (1, 0, "a")):
            cta.states[key].done = True
        cta.refresh()
        self.assertEqual(cta.base, [0, 0])
        self.assertEqual(cta.completed_prefix, [0, 1])
        cta.states[0, 0, "a"].done = True
        cta.refresh()
        self.assertEqual(cta.base, [2, 0])
        self.assertEqual(cta.completed_prefix, [0, 1])
        while cta.phase == 0:
            for state in cta.states.values():
                state.done = True
            cta.refresh()
        self.assertEqual(cta.phase, 1)
        self.assertEqual(cta.completed_prefix, [0, 0])
        self.assertEqual(set(cta.states), {(0, 0, "c"), (1, 0, "c")})
        for state in cta.states.values():
            state.done = True
        cta.refresh()
        self.assertTrue(cta.done)

    def test_range_frontier_matches_pairwise_alias_oracle(self):
        rng = random.Random(83)
        outcomes = set()
        for trial in range(40):
            doc = example()
            intervals = {f"v{i}": (i * 4, i * 4 + 8) for i in range(8)}
            doc["views"].update(
                {
                    name: dict(allocation="r", offset=lo, shape=[hi - lo], dtype="uint8")
                    for name, (lo, hi) in intervals.items()
                }
            )
            regions, reach = [], []
            for i in range(20):
                parents = [j for j in range(i) if rng.random() < 0.12]
                if trial % 2 == 0 and i:
                    parents = sorted(set(parents + [i - 1]))
                reach.append(set(parents).union(*(reach[p] for p in parents)))
                reads = rng.sample(list(intervals), rng.randrange(3))
                writes = rng.sample(list(intervals), rng.randrange(2))
                deps = [
                    dict(
                        region=f"r{p}",
                        distance=0,
                        lanes="same",
                        view="y",
                        event="complete",
                        reason="test precedence",
                    )
                    for p in parents
                ]
                regions.append(
                    dict(id=f"r{i}", template="pipeline", reads=reads, writes=writes, depends=deps)
                )
            valid = True
            for i, a in enumerate(regions):
                for j, b in enumerate(regions[i + 1 :], i + 1):
                    for av in set(a["reads"] + a["writes"]):
                        for bv in set(b["reads"] + b["writes"]):
                            lo, hi = intervals[av]
                            start, end = intervals[bv]
                            if lo < end and start < hi and (av in a["writes"] or bv in b["writes"]):
                                valid &= i in reach[j]
            rng.shuffle(regions)
            doc["phases"][0]["regions"] = regions
            outcomes.add(valid)
            if valid:
                Program(doc, profile())
            else:
                with self.assertRaisesRegex(ValueError, "unordered alias"):
                    Program(doc, profile())
        self.assertEqual(outcomes, {True, False})

    def test_large_control_chain_checks_transitive_alias_order(self):
        doc = example()
        base = doc["phases"][0]["regions"][0]
        regions = []
        for index in range(128):
            deps = (
                []
                if index == 0
                else [
                    dict(
                        region=f"r{index - 1}",
                        distance=0,
                        lanes="same",
                        view="y",
                        event="complete",
                        reason="ordered overwrite",
                    )
                ]
            )
            regions.append(dict(base, id=f"r{index}", depends=deps))
        doc["phases"][0]["regions"] = list(reversed(regions))
        self.assertEqual(Program(doc, profile()).summary()["regions"], 128)
        regions[64]["depends"] = []
        with self.assertRaisesRegex(ValueError, "unordered alias"):
            Program(doc, profile())

    def test_effective_dependency_calibration_and_independent_throughput(self):
        for raw, interval, service in (
            (dict(kind="vector", op="shuffle_xor", dtype="float32", elements=32), 6, 1),
            (dict(kind="vector", op="fma", dtype="float32", elements=32), 4, 0.25),
            (dict(kind="cube", dtype="bfloat16", mnk=[16, 16, 16]), 10, 1),
        ):
            doc = example()
            t = doc["templates"][0]
            ops = [dict(raw, id=str(i), depends=[] if i == 0 else [str(i - 1)]) for i in range(64)]
            t.update(chunks=1, execution="dag", operations=ops)
            self.assertAlmostEqual(simulate(doc)["cycles"], 64 * interval)
            for op in ops:
                op["depends"] = []
            self.assertAlmostEqual(simulate(doc)["cycles"], 64 * service + interval - service)

    def test_estimated_register_cap_preserves_logical_allocations_and_other_limits(self):
        doc = example()
        doc["grid"] = [5, 1, 1]
        doc["cta"].update(register_budget_kind="tir_estimate", register_bytes=65536)
        for capacity, residency in ((32768, 1), (65536, 1), (131072, 2)):
            events = []
            result = simulate(doc, profile(cu_count=2, register_bytes_per_cu=capacity), events)
            budget = result["accounting"]["register_budget"]
            self.assertEqual(budget["charged_bytes"], min(capacity, 65536))
            self.assertEqual(budget["requested_bytes"], 65536)
            self.assertEqual(budget["capped"], capacity < 65536)
            self.assertEqual(result["accounting"]["resident_ctas_per_cu"], residency)
            active, retired = {}, {}
            for e in events:
                if e["event"] == "cta_admit":
                    active[e["cu"]] = active.get(e["cu"], 0) + 1
                    self.assertLessEqual(active[e["cu"]], residency)
                if e["event"] == "cta_complete":
                    active[e["cu"]] -= 1
                    retired[e["cta"]] = e["cycle"]
            self.assertEqual(len(retired), 5)
        for kind in ("explicit", "backend"):
            doc["cta"]["register_budget_kind"] = kind
            with self.assertRaisesRegex(ValueError, "residency"):
                simulate(doc, profile(register_bytes_per_cu=32768))
        doc["cta"]["register_budget_kind"] = "tir_estimate"
        for field, value in (("warps", 1000), ("tsm_bytes", 9999999)):
            invalid = copy.deepcopy(doc)
            invalid["cta"][field] = value
            with self.assertRaisesRegex(ValueError, "residency"):
                simulate(invalid, profile(register_bytes_per_cu=32768))

    def test_offline_html_embeds_data_and_escapes_script_terminators(self):
        from gtsim_region_report import render

        text = render([dict(label="</script><img src=x>", report={"status": "simulated"}, events=[])])
        self.assertNotIn("</script><img", text)
        self.assertNotIn("<script src=", text)
        payload = text.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload)["runs"][0]["label"], "</script><img src=x>")

    def test_stream_pipeline_and_shared_fu(self):
        # 128 elements/chunk: add=1, exp=8, mul=1 cycles, each tail=4.
        # Fill=22; 31 more chunks at max(1+1,8)=8 => 270.
        result = simulate(example())
        self.assertAlmostEqual(result["cycles"], 270)
        self.assertEqual(result["accounting"]["physical_service_cycles"], {"cu:SIMD": 64, "cu:SFU": 256})
        self.assertEqual(result["accounting"]["work"]["useful_flops"], 8192)
        hw = profile()
        hw.values["cost.exp.float32.*.0"] = "SFU 1024 1 1 4 element_op 0 synthetic_test"
        # Same-FU add+mul must sum, NOT max individually (which would undercount).
        self.assertAlmostEqual(simulate(example(), hw)["cycles"], 14.125 + 31 * 2)

    def test_cube_vector_cube_chain_keeps_intermediate_result_dependencies(self):
        doc = example()
        template = doc["templates"][0]
        template.update(
            chunks=1,
            execution="dag",
            operations=[
                dict(id="first", kind="cube", dtype="float16", mnk=[16, 16, 16]),
                dict(id="post", kind="vector", op="add", dtype="float32", elements=256, depends=["first"]),
                dict(id="second", kind="cube", dtype="float16", mnk=[16, 16, 16], depends=["post"]),
            ],
        )
        events = []
        result = simulate(doc, events=events)
        latency = float(profile().values["cube.float16.float32"].split()[4])
        self.assertAlmostEqual(result["cycles"], 2 * latency + 6)
        ready = {e["stage"]: e["cycle"] for e in events if e["event"] == "service_ready"}
        self.assertAlmostEqual(ready["first:post"], latency)
        self.assertAlmostEqual(ready["first:second"], latency + 6)

    def test_first_chunk_dependency_and_branch_join(self):
        doc = example()
        ops = doc["templates"][0]["operations"]
        ops[1]["depends"] = []
        ops[2]["depends"] = ["add", "exp"]
        events = []
        result = simulate(doc, events=events)
        starts = {e["stage"]: e["cycle"] for e in events if e["event"] == "service_ready"}
        self.assertEqual(starts["first:exp"], 0)
        self.assertEqual(starts["first:mul"], 12)
        self.assertEqual(result["cycles"], 17 + 31 * 8)
        serial = []
        simulate(example(), events=serial)
        self.assertEqual(
            next(
                e["cycle"] for e in serial if e.get("stage") == "first:exp" and e["event"] == "service_ready"
            ),
            5,
        )

    def test_fused_producer_reduction_boundary(self):
        doc = example()
        producer = doc["templates"][0]
        producer["operations"].append(
            dict(id="local_sum", kind="vector", op="add", dtype="float32", elements=128, depends=["mul"])
        )
        producer.update(drain_cycles=20, drain_source="synthetic final reduction tree")
        normalize = copy.deepcopy(producer)
        normalize.update(id="normalize", chunks=1, execution="dag", drain_cycles=0)
        normalize["operations"] = [dict(id="divide", kind="vector", op="div", dtype="float32", elements=4096)]
        doc["templates"].append(normalize)
        doc["phases"][0]["regions"].append(
            dict(
                id="normalize",
                template="normalize",
                reads=["y"],
                writes=["y"],
                depends=[
                    dict(
                        region="compute",
                        distance=0,
                        lanes="same",
                        view="y",
                        event="complete",
                        reason="final sum",
                    )
                ],
            )
        )
        events = []
        simulate(doc, events=events)
        end = next(e["cycle"] for e in events if e["event"] == "complete" and e["region"] == "compute")
        start = next(e["cycle"] for e in events if e["event"] == "ready" and e["region"] == "normalize")
        self.assertEqual(end, 27 + 31 * 8 + 20)
        self.assertEqual(start, end)

    def test_recurrence_is_not_peak(self):
        doc = example()
        doc["templates"][0].update(recurrence="first_result")
        self.assertEqual(simulate(doc)["cycles"], 32 * 22)

    def test_trace_selection_preserves_events_and_results(self):
        doc = example()
        doc["grid"] = [2, 1, 1]
        full, selected = [], []
        program = Program(doc, profile())
        a = Simulator(program, full.append).run()
        b = Simulator(program, selected.append, {1}).run()
        self.assertEqual(a, b)
        self.assertEqual(selected, [event for event in full if event["cta"] == 1])

    def test_mixed_dtype_and_per_row_padding(self):
        doc = example()
        doc["lanes"] = 8
        doc["allocations"]["r"].update(bytes=128, lane_stride=128)
        doc["views"]["x"].update(shape=[1], offset=0)
        doc["views"]["y"].update(shape=[1], offset=4)
        t = doc["templates"][0]
        t.update(chunks=1, execution="dag")
        t["operations"] = [
            dict(id="half", kind="vector", op="add", dtype="float16", elements=1),
            dict(id="single", kind="vector", op="add", dtype="float32", elements=128),
        ]
        report = simulate(doc)
        # Each short FP16 row pays one logical 256-element grain, not one across rows.
        self.assertEqual(report["accounting"]["work"]["executed_elements"], 8 * (256 + 128))
        self.assertEqual(report["accounting"]["physical_service_cycles"], {"cu:SIMD": 16})
        self.assertEqual(report["cycles"], 16 + 4)

    def test_cube_padding_and_accumulator_feedback(self):
        doc = example()
        t = doc["templates"][0]
        t.update(chunks=1, execution="dag")
        t["operations"] = [dict(id="cube", kind="cube", dtype="float16", mnk=[17, 17, 17])]
        report = simulate(doc)
        self.assertEqual(report["accounting"]["work"]["fragments"], 8)
        self.assertEqual(report["accounting"]["work"]["executed_flops"], 8 * 8192)
        self.assertEqual(report["accounting"]["work"]["useful_flops"], 2 * 17**3)
        self.assertEqual(report["cycles"], 35)
        t["operations"][0]["mnk"] = [128, 128, 32]
        self.assertEqual(simulate(doc)["cycles"], 128 + 15)

    def test_row_readiness_and_barrier_scope(self):
        doc = example("softmax")
        program = Program(doc, profile())
        cta = CTA(0, 0, program)
        cta.refresh()
        cta.states[0, 0, "a"].done = True
        self.assertTrue(cta.ready(cta.states[0, 0, "b"]))
        self.assertFalse(cta.ready(cta.states[1, 0, "b"]))
        cta.states[0, 0, "b"].spec["depends"][0]["lanes"] = "all"
        self.assertFalse(cta.ready(cta.states[0, 0, "b"]))
        report = simulate(example("softmax"))
        self.assertEqual(report["completed_regions"], 48)
        self.assertFalse(any(k.startswith("bytes:") for k in report["accounting"]["work"]))

    def test_cta_occupancy_and_physical_sharing(self):
        doc = example()
        doc["grid"] = [2, 1, 1]
        concurrent = simulate(doc, profile(cu_count=1))
        self.assertEqual(concurrent["peak_active"]["ctas"], 2)
        self.assertEqual(concurrent["cycles"], 32 + 31 * 16)
        serial = simulate(doc, profile(cu_count=1, max_blocks_per_cu=1))
        self.assertEqual(serial["cycles"], 540)
        separate = simulate(doc, profile(cu_count=2))
        self.assertEqual(separate["cycles"], 270)

    def test_multi_cu_hbm_shared_budget_and_read_write_port(self):
        doc = example()
        doc["grid"] = [2, 1, 1]
        t = doc["templates"][0]
        t.update(chunks=1, execution="dag")
        t["operations"] = [
            dict(id="read", kind="port", port="HBM", bytes=32000),
            dict(id="write", kind="port", port="HBM", bytes=32000),
        ]
        # Four transfers across two CUs still share ONE HBM service budget.
        result = simulate(doc, profile(cu_count=2))
        self.assertAlmostEqual(result["cycles"], 128000 / (3200 * 1000 / 1300) + 300)
        self.assertEqual(result["accounting"]["work"]["bytes:HBM"], 128000)
        slower = simulate(doc, profile(cu_count=2, dram_bandwidth_gbps=1600))
        self.assertGreater(slower["cycles"], result["cycles"])

    def test_max_min_arbitration_and_service_budget(self):
        self.assertEqual(fair_rates({0: {"a": 1}, 1: {"a": 1}, 2: {"b": 1}}), {0: 0.5, 1: 0.5, 2: 1})
        rng = random.Random(25)
        for _ in range(100):
            demands = {}
            for key in range(10):
                work = {r: rng.random() for r in range(4) if rng.random() > 0.4}
                if not work:
                    work = {0: 1}
                peak = max(work.values())
                demands[key] = {r: x / peak for r, x in work.items()}
            rates = fair_rates(demands)
            used = {r: sum(rates[k] * d.get(r, 0) for k, d in demands.items()) for r in range(4)}
            self.assertTrue(all(0 < x <= 1 + 1e-10 for x in rates.values()))
            self.assertTrue(all(x <= 1 + 1e-10 for x in used.values()))
            self.assertTrue(all(any(abs(used[r] - 1) < 1e-9 for r in d) for d in demands.values()))

    def test_double_buffer_feedback_and_bounded_state(self):
        doc = example("gemm4096")
        doc["grid"] = [2, 1, 1]
        doc["phases"][1]["iterations"] = 8
        events = []
        fast = simulate(doc, profile(cu_count=1), events)
        ready, done = {}, {}
        for e in events:
            if e.get("phase") == 1 and e["event"] in ("ready", "complete"):
                key = e["cta"], e["iteration"], e["region"]
                (ready if e["event"] == "ready" else done)[key] = e["cycle"]
        for cta in (0, 1):
            for i in range(8):
                self.assertGreaterEqual(ready[cta, i, "mma"], done[cta, i, "load"])
                if i:
                    self.assertGreaterEqual(ready[cta, i, "mma"], done[cta, i - 1, "mma"])
                if i >= 2:
                    self.assertGreaterEqual(ready[cta, i, "load"], done[cta, i - 2, "mma"])
        self.assertEqual(fast["peak_active"]["regions"], 8)
        doc["phases"][1]["iterations"] = 100
        long = simulate(doc, profile(cu_count=1))
        self.assertEqual(long["peak_active"]["regions"], fast["peak_active"]["regions"])
        # One final C write per CTA, not once per K iteration.
        self.assertEqual(long["accounting"]["work"]["bytes:KVD"], 2 * 65536)
        doc["phases"][1].update(iterations=8, window=1)
        self.assertGreater(simulate(doc, profile(cu_count=1))["cycles"], fast["cycles"])

    def test_invalid_semantics_fail_instead_of_guessing(self):
        cases = []
        doc = example()
        doc["templates"][0]["operations"][0]["depends"] = ["mul"]
        cases.append(doc)
        doc = example()
        doc["templates"][0]["execution"] = "serial"
        cases.append(doc)
        doc = example()
        doc["templates"][0]["operations"][0]["kind"] = "atomic"
        cases.append(doc)
        doc = example()
        doc["templates"][0]["unknown"] = 5
        cases.append(doc)
        doc = example()
        doc["cta"]["register_bytes"] = 1
        cases.append(doc)
        doc = example()
        doc["cta"]["warps"] = 1000
        cases.append(doc)
        doc = example()
        doc["views"]["x"]["offset"] = 999999
        cases.append(doc)
        doc = example("gemm4096")
        doc["phases"][1]["regions"][0]["depends"] = []
        cases.append(doc)
        doc = example("softmax")
        doc["phases"][0]["regions"][2]["depends"] = []
        cases.append(doc)
        doc = example("gemm4096")
        doc["allocations"]["out"]["cta_stride"] = 0
        cases.append(doc)
        for i, doc in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                Program(doc, profile())

    def test_cli_trace_report_and_no_output_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            report, trace = Path(temp) / "report.json", Path(temp) / "trace.jsonl"
            source = ROOT / "workloads" / "regions" / "elementwise.json"
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "gtsim_region.py"),
                "--model",
                "legacy",
                str(source),
                "--report",
                str(report),
                "--trace",
                str(trace),
                "--trace-cta",
                "0",
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            data = json.loads(report.read_text())
            self.assertEqual(data["cycles"], 270)
            self.assertEqual(data["memory_model"], "explicit-service")
            self.assertEqual(len(data["profile_sha256"]), 64)
            self.assertTrue(all(json.loads(line)["cta"] == 0 for line in trace.read_text().splitlines()))
            cmd[cmd.index("--report") + 1] = str(source)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
