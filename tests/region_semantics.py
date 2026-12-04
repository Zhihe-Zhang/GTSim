"""Equivalent loop expressions must retain hazards and stateful control events."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gtsim_tilelang as fine
from gtsim_region_model import Program, Profile, default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_tir import compile_tir
from region_tir_cases import DeviceTIR, masked_async_copy


def recurrence(unroll, count=16, distance=1, mode="raw"):
    ir = DeviceTIR(32)
    a = ir.buffer("a", count + distance)
    i = ir.variable("i")
    one = ir.node("ir.FloatImm", dtype="float32", value=1.0)
    init = ir.loop(i, count + distance, ir.store(a, i, one))

    def step(index):
        later = ir.node("tirx.Add", a=index, b=ir.integer(distance), dtype="int32")
        source, dest = (later, index) if mode == "war" else (index, later)
        if mode == "same":
            source = dest = ir.integer(0)
        if mode == "independent":
            source = dest = index
        value = ir.binary("Add", ir.load(a, source), one)
        if mode == "multi":
            middle = ir.node("tirx.Add", a=index, b=ir.integer(1), dtype="int32")
            value = ir.binary("Add", value, ir.load(a, middle))
        return ir.store(a, dest, value)

    body = [step(ir.integer(k)) for k in range(count)] if unroll else [ir.loop(i, count, step(i))]
    return ir.finish([init, *body])


def repeated_reads(unroll, count=1024):
    ir = DeviceTIR(32)
    a = ir.buffer("a", count)
    source = ir.node(
        "tirx.Buffer",
        data=ir.ir.params[1],
        dtype="float32",
        shape=ir.array([ir.integer(32)]),
        strides=ir.array([]),
        elem_offset=ir.integer(0),
    )
    i = ir.variable("i")

    def step(index):
        return ir.store(a, index, ir.load(source, ir.integer(0)))

    return ir.finish([step(ir.integer(k)) for k in range(count)] if unroll else [ir.loop(i, count, step(i))])


def barriers(unroll, count, nested=1, partial=False, ctas=1):
    ir = DeviceTIR(64 if partial else 32, ctas)
    barrier = ir.barrier()
    if partial:
        call = ir.ir.data(ir.ir.data(barrier)["value"])
        args = ir.ir.data(call["args"])
        args.extend([ir.integer(7), ir.integer(32)])
    body = ir.sequence([barrier] * (count * nested)) if unroll else ir.loop(ir.variable("i"), count, barrier)
    if not unroll and nested != 1:
        body = ir.loop(ir.variable("j"), nested, body)
    if partial:
        predicate = ir.node("tirx.LT", a=ir.thread, b=ir.integer(32), dtype="bool")
        body = ir.node("tirx.IfThenElse", condition=predicate, then_case=body, else_case=0)
    return ir.finish([body])


class SemanticTests(unittest.TestCase):
    def run_model(self, source, warm=False):
        hw = Profile(default_profile(), model="legacy")
        with patch.object(fine, "Node", side_effect=AssertionError("warp DAG")), patch.object(
            fine, "build_block", side_effect=AssertionError("fine fallback")
        ):
            document = compile_tir(source, hw)
            program = Program(document, hw)
            events = []
            sim = Simulator(program, events.append)
            if warm:
                for name, allocation in document["allocations"].items():
                    if allocation["storage"] == "global":
                        sim.memory.cache("KVD", 0).fill(name, [(0, allocation["bytes"])])
            report = sim.run()
        return document, report, events

    def equal_work(self, first, second):
        self.assertEqual(first["accounting"]["work"], second["accounting"]["work"])
        for resource, cycles in first["physical_service_cycles"].items():
            self.assertAlmostEqual(second["physical_service_cycles"][resource], cycles, places=6)

    def test_cross_element_and_same_element_dependencies_match_expansion(self):
        for mode, distance in (("same", 1), ("raw", 1), ("raw", 2), ("raw", 5), ("multi", 3), ("war", 1)):
            with self.subTest(mode=mode, distance=distance):
                count = 32 if mode == "raw" and distance == 1 else 16
                doc, rolled, events = self.run_model(
                    recurrence(False, count=count, distance=distance, mode=mode)
                )
                _, explicit, _ = self.run_model(recurrence(True, count=count, distance=distance, mode=mode))
                self.equal_work(rolled, explicit)
                self.assertAlmostEqual(rolled["cycles"], explicit["cycles"], places=6)
                if mode == "raw":
                    regions = [r["id"] for p in doc["phases"] for r in p["regions"]][-count:]
                    ready = {e["region"]: e["cycle"] for e in events if e["event"] == "ready"}
                    done = {e["region"]: e["cycle"] for e in events if e["event"] == "complete"}
                    # Independent source-index oracle, not generated edge traversal.
                    for i in range(distance, count):
                        self.assertGreaterEqual(ready[regions[i]], done[regions[i - distance]])

    def test_independent_in_place_loop_remains_aggregated(self):
        doc, rolled, _ = self.run_model(recurrence(False, mode="independent"))
        expanded, explicit, _ = self.run_model(recurrence(True, mode="independent"))
        self.equal_work(rolled, explicit)
        self.assertLess(len(doc["templates"]), len(expanded["templates"]))
        self.assertAlmostEqual(rolled["cycles"], explicit["cycles"], places=6)

    def test_hot_repeated_reads_do_not_serialize_by_host_chunk_count(self):
        for count in (31, 32, 33, 1024):
            with self.subTest(count=count):
                _, rolled, _ = self.run_model(repeated_reads(False, count), warm=True)
                _, explicit, _ = self.run_model(repeated_reads(True, count), warm=True)
                self.equal_work(rolled, explicit)
                self.assertAlmostEqual(rolled["cycles"], explicit["cycles"], places=6)
                for report in (rolled, explicit):
                    self.assertEqual(report["memory_stats"]["source_requests"], count)
                    self.assertEqual(report["memory_stats"]["submitted_bytes"], count * 4)
                    self.assertEqual(report["accounting"]["work"]["logical_bytes:read"], count * 32 * 4)

    def test_barrier_iterations_and_participants_match_expansion(self):
        for count, nested, partial, ctas in (
            (0, 1, False, 1),
            (3, 1, False, 1),
            (16, 1, False, 1),
            (9, 2, False, 3),
            (37, 1, True, 1),
        ):
            with self.subTest(count=count, nested=nested, partial=partial, ctas=ctas):
                results = []
                for unroll in (False, True):
                    doc, report, events = self.run_model(barriers(unroll, count, nested, partial, ctas))
                    names = {
                        t["id"]
                        for t in doc["templates"]
                        if any(
                            op.get("source", "").startswith("cta_barrier_result_latency")
                            for op in t["operations"]
                        )
                    }
                    completions = [e for e in events if e["event"] == "complete" and e["template"] in names]
                    self.assertEqual(len(completions), count * nested * ctas)
                    for cta in range(ctas):
                        times = [e["cycle"] for e in completions if e["cta"] == cta]
                        self.assertTrue(all(b - a >= 1 for a, b in zip(times, times[1:])))
                    results.append(report)
                self.equal_work(*results)
                self.assertEqual(results[0]["cycles"], results[1]["cycles"])

    def test_commit_loops_preserve_empty_group_state_transitions(self):
        for count in (3, 16):
            rolled = masked_async_copy(empty_commits=count)
            explicit = masked_async_copy(empty_commits=count, unroll_commits=True)
            # Fine semantics must accept both: the old aggregate left the
            # transfer outstanding because it counted several commits as one.
            fine.build(rolled)
            fine.build(explicit)
            _, a, _ = self.run_model(rolled)
            _, b, _ = self.run_model(explicit)
            self.equal_work(a, b)
            self.assertEqual(a["cycles"], b["cycles"])

    def test_repeated_cross_warp_reductions_retain_workspace_barriers(self):
        def build(unroll):
            ir = DeviceTIR(64)
            workspace = ir.buffer("workspace", 64, "shared.dyn")
            attrs = ir.ir.data(ir.ir.data(ir.fn["attrs"])["__dict__"])
            attrs.extend([ir.value("ffi.String", "dyn_shared_memory_buf"), ir.integer(256)])
            a, b = ir.buffer("a", 8), ir.buffer("b", 8)
            i = ir.variable("i")
            one = ir.node("ir.FloatImm", dtype="float32", value=1.0)
            pointer = ir.call(
                "tirx.tvm_access_ptr",
                [
                    ir.call("tirx.type_annotation", [], "float32"),
                    ir.ir.data(workspace)["data"],
                    ir.integer(0),
                    ir.integer(64),
                    ir.integer(3),
                ],
                "handle",
            )
            reducer = ir.node(
                "tirx.StringImm", value=ir.value("ffi.String", "tl::AllReduce<tl::SumOp, 64, 1, 0>::run")
            )

            def reduce(index):
                return ir.store(b, index, ir.call("tirx.call_extern", [reducer, ir.load(a, index), pointer]))

            body = [reduce(ir.integer(k)) for k in range(8)] if unroll else [ir.loop(i, 8, reduce(i))]
            return ir.finish([ir.loop(i, 8, ir.store(a, i, one)), *body])

        results = []
        for unroll in (False, True):
            doc, report, events = self.run_model(build(unroll))
            barriers = {
                t["id"]: {
                    op["id"]
                    for op in t["operations"]
                    if op.get("source", "").startswith("cta_barrier_result_latency")
                }
                for t in doc["templates"]
            }
            count = sum(
                e["event"] == "operation_complete" and e.get("operation") in barriers[e["template"]]
                for e in events
                if "template" in e
            )
            self.assertEqual(count, 2 * 8)
            results.append(report)
        self.equal_work(*results)
        self.assertEqual(results[0]["cycles"], results[1]["cycles"])


if __name__ == "__main__":
    unittest.main()
