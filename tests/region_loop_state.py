"""Parameterization must prove carried control state and ordered initialization."""

import sys
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_region_tir import Extractor
from gtsim_tilelang import typed_integer
import region_state_effects
from region_tir_cases import DeviceTIR


def state_loop(unroll, count, mode="branch", nested=False, tail=False):
    ir = DeviceTIR(32)
    state = ir.buffer("state", 2, dtype="int32")
    array = ir.buffer("array", count * 2 + 2, dtype="int32")
    zero, one, two, four = [ir.integer(n) for n in (0, 1, 2, 4)]
    x, y = ir.load(state, zero), ir.load(state, one)

    def binary(kind, a, b, dtype="int32"):
        return ir.node("tirx." + kind, a=a, b=b, dtype=dtype)

    condition = binary("LT", x, four, "bool")
    add = binary("Add", y, one)
    value = ir.call("tirx.if_then_else", [condition, add, binary("Mul", add, two)], "int32")
    if mode == "address":
        effect = ir.store(array, x, x)
    else:
        effect = ir.store(state, one, value if mode == "branch" else add)
    step = ir.sequence([ir.store(state, zero, binary("Add", x, one)), effect])
    if nested:
        step = ir.loop(ir.variable("j"), 2, step)
    body = [step] * count if unroll else [ir.loop(ir.variable("i"), count, step)]
    if tail:
        # Both the exit branch and its destination address require the true
        # final counter, not the single candidate iteration's value.
        condition = binary("EQ", x, ir.integer(count * (2 if nested else 1)), "bool")
        body += [
            ir.node("tirx.IfThenElse", condition=condition, then_case=ir.store(array, x, y), else_case=0)
        ]
    return (
        ir.finish([ir.store(state, zero, zero), ir.store(state, one, one), *body]),
        ir.ir.data(state)["data"],
    )


def initialized_loop(unroll, count=16, distance=1, slots=None, invalid=None, tail=True):
    ir = DeviceTIR(32)
    a = ir.buffer("a", slots or count + distance + 1)
    b = ir.buffer("b", count + 1)
    i = ir.variable("i")
    one = ir.node("ir.FloatImm", dtype="float32", value=1.0)

    def index(value, delta=0):
        value = ir.node("tirx.Add", a=value, b=ir.integer(delta), dtype="int32")
        return ir.node("tirx.FloorMod", a=value, b=ir.integer(slots), dtype="int32") if slots else value

    def step(value):
        source = index(value, distance + 1 if invalid == "future" else 0)
        dest = index(value, distance)
        return ir.sequence(
            [
                ir.store(a, dest, ir.binary("Add", ir.load(a, source), one)),
                ir.store(b, value, ir.load(a, dest)),
            ]
        )

    initial = [] if invalid == "entry" else [ir.store(a, ir.integer(j), one) for j in range(distance)]
    body = [step(ir.integer(k)) for k in range(count)] if unroll else [ir.loop(i, count, step(i))]
    if tail:
        body += [ir.store(b, ir.integer(count), ir.load(a, index(ir.integer(count - 1), distance)))]
    return ir.finish(initial + body)


class LoopStateTests(unittest.TestCase):
    run_model = region_state_effects.StateEffectTests.run_model
    equal_work = region_state_effects.StateEffectTests.equal_work

    def compare(self, sources, equal_time=True):
        def footprint(document):
            result = defaultdict(set)
            for phase in document["phases"]:
                for region in phase["regions"]:
                    for name in region["reads"] + region["writes"]:
                        view = document["views"][name]
                        for iteration in range(phase["iterations"]):
                            offset = iteration * view.get("shift", [0] * 5)[3]
                            for lo, hi in view["ranges"]:
                                result[view["allocation"]].update(range(lo + offset, hi + offset))
            return result

        first, second = [self.run_model(source) for source in sources]
        self.equal_work(first[1], second[1])
        self.assertEqual(
            region_state_effects.operation_work(first[0]), region_state_effects.operation_work(second[0])
        )
        self.assertEqual(footprint(first[0]), footprint(second[0]))
        if equal_time:
            self.assertAlmostEqual(first[1]["cycles"], second[1]["cycles"], places=6)
        return first, second

    def states(self, source, pointer):
        extractor = Extractor(source)
        extractor.compile()
        return tuple(extractor.integer_values[pointer, 0, j].base for j in range(2))

    def test_stateful_branch_across_parameterization_boundary(self):
        for count in (7, 8, 9, 16, 65):
            with self.subTest(count=count):
                cases = [state_loop(unroll, count) for unroll in (False, True)]
                first, _ = self.compare([source for source, _ in cases])
                self.assertEqual(
                    region_state_effects.operation_work(first[0])["mul", "int32", "int32"], (count - 3) * 32
                )
                y = 1
                for x in range(1, count + 1):
                    y = int(typed_integer((y + 1) * (1 if x < 4 else 2), "int32"))
                for source, ptr in cases:
                    self.assertEqual(self.states(source, ptr), (count, y))

    def test_addresses_and_exit_control_follow_final_state(self):
        for count in (7, 8, 9, 16, 65):
            for mode in ("branch", "address"):
                with self.subTest(count=count, mode=mode):
                    self.compare([state_loop(u, count, mode, tail=True)[0] for u in (False, True)])

    def test_nested_stateful_loop_preserves_order(self):
        cases = [state_loop(u, 9, "address", nested=True, tail=True) for u in (False, True)]
        self.compare([source for source, _ in cases])
        for source, ptr in cases:
            self.assertEqual(self.states(source, ptr), (18, 1))

    def test_unproved_large_state_domain_is_explicitly_bounded(self):
        with self.assertRaisesRegex(ValueError, "stateful loop expansion exceeds analysis limit"):
            self.run_model(state_loop(False, 65537)[0])

    def test_stable_state_still_uses_parameterized_phases(self):
        def build(unroll):
            ir = DeviceTIR(32)
            state = ir.buffer("state", 1, dtype="int32")
            zero = ir.integer(0)
            step = ir.sequence([ir.store(state, zero, zero), ir.store(state, zero, ir.load(state, zero))])
            body = [step] * 65 if unroll else [ir.loop(ir.variable("i"), 65, step)]
            return ir.finish([ir.store(state, zero, zero), *body])

        first, second = self.compare([build(u) for u in (False, True)])
        self.assertIn(65, [p["iterations"] for p in first[0]["phases"]])
        self.assertLess(len(first[0]["templates"]), len(second[0]["templates"]))

    def test_periodic_integer_state_and_remainder_stay_compact(self):
        def build(unroll, count):
            ir = DeviceTIR(32)
            state = ir.buffer("state", 1, dtype="int32")
            output = ir.buffer("output", 2, dtype="int32")
            zero, one = ir.integer(0), ir.integer(1)
            i = ir.variable("i")

            def step(index):
                value = ir.node("tirx.Sub", a=one, b=ir.load(state, zero), dtype="int32")
                slot = ir.node("tirx.FloorMod", a=index, b=ir.integer(2), dtype="int32")
                return ir.sequence(
                    [ir.store(state, zero, value), ir.store(output, slot, ir.load(state, zero))]
                )

            body = [step(ir.integer(k)) for k in range(count)] if unroll else [ir.loop(i, count, step(i))]
            source = ir.finish(
                [ir.store(state, zero, zero), ir.store(output, zero, one), ir.store(output, one, zero), *body]
            )
            return source, ir.ir.data(state)["data"]

        for count in (9, 16, 17, 65):
            with self.subTest(count=count):
                cases = [build(u, count) for u in (False, True)]
                first, second = self.compare([s for s, _ in cases], False)
                self.assertIn(count // 2, [p["iterations"] for p in first[0]["phases"]])
                self.assertLess(len(first[0]["templates"]), len(second[0]["templates"]))
                for source, ptr in cases:
                    extractor = Extractor(source)
                    extractor.compile()
                    self.assertEqual(extractor.integer_values[ptr, 0, 0].base, count % 2)

    def test_prefix_initialization_and_exit_reads(self):
        for count in (7, 8, 9, 16, 65):
            for tail in (False, True):
                with self.subTest(count=count, tail=tail):
                    # Existing phase barriers join the tail; >64 iterations
                    # retain window=1. Both are explicit conservative timing
                    # policies, independent of the initialization proof.
                    self.compare(
                        [initialized_loop(u, count, tail=tail) for u in (False, True)],
                        count <= 8 or (count <= 64 and not tail),
                    )

    def test_strided_and_ring_initialization_with_period_tail(self):
        for distance, slots in ((2, None), (3, None), (1, 2), (1, 3)):
            with self.subTest(distance=distance, slots=slots):
                # Different independent lanes of a recurrence may receive
                # different conservative overlap; acceptance/work must match.
                first, second = self.compare(
                    [initialized_loop(u, 17, distance, slots) for u in (False, True)], False
                )
                self.assertTrue(any(p["iterations"] > 1 for p in first[0]["phases"]))
                self.assertLess(len(first[0]["templates"]), len(second[0]["templates"]))
                if slots:
                    self.assertEqual(first[0]["phases"][-1]["iterations"], 1)

    def test_missing_entry_and_future_producers_stay_rejected(self):
        for count in (7, 8, 9, 16, 65):
            for invalid in ("entry", "future"):
                for unroll in (False, True):
                    with self.subTest(count=count, invalid=invalid, unroll=unroll):
                        with self.assertRaisesRegex(ValueError, "uninitialized local operand"):
                            self.run_model(initialized_loop(unroll, count, invalid=invalid))

    def test_carried_edges_follow_source_indices(self):
        for distance in (1, 2, 3):
            doc, _, events = self.run_model(initialized_loop(False, 16, distance, tail=False))
            phase = next(p for p in doc["phases"] if p["iterations"] == 16)
            phase_index = doc["phases"].index(phase)
            producer, consumer = [r["id"] for r in phase["regions"]]
            ready = {
                (e["iteration"], e["region"]): e["cycle"]
                for e in events
                if e["event"] == "ready" and e["phase"] == phase_index
            }
            done = {
                (e["iteration"], e["region"]): e["cycle"]
                for e in events
                if e["event"] == "complete" and e["phase"] == phase_index
            }
            for i in range(16):
                self.assertGreaterEqual(ready[i, consumer], done[i, producer])
                if i >= distance:
                    self.assertGreaterEqual(ready[i, producer], done[i - distance, producer])


if __name__ == "__main__":
    unittest.main()
