"""Loop aggregation must preserve known values and cross-iteration effects."""

import collections
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gtsim_tilelang as fine
from gtsim_region_tir import Extractor
import region_semantics
from region_tir_cases import DeviceTIR


def integer_state(unroll, mode="branch", count=8):
    ir = DeviceTIR(32)
    state = ir.buffer("state", 2, dtype="int32")
    zero, one, two, four = [ir.integer(i) for i in (0, 1, 2, 4)]

    def binary(kind, a, b, dtype="int32"):
        return ir.node("tirx." + kind, a=a, b=b, dtype=dtype)

    old = ir.load(state, zero)
    add = binary("Add", old, one)
    if mode == "branch":
        condition = binary("LT", old, four, "bool")
        value = ir.call("tirx.if_then_else", [condition, add, binary("Mul", add, two)], "int32")
        step = ir.store(state, zero, value)
    elif mode == "address":
        step = ir.store(state, old, binary("Sub", one, ir.load(state, old)))
    elif mode == "multiple":
        step = ir.sequence(
            [
                ir.store(state, zero, binary("Add", old, ir.load(state, one))),
                ir.store(state, one, binary("Add", ir.load(state, zero), one)),
            ]
        )
    else:
        step = ir.store(state, zero, add)
    init = [ir.store(state, zero, zero), ir.store(state, one, one)]
    body = [step] * count if unroll else [ir.loop(ir.variable("i"), count, step)]
    return ir.finish(init + body), ir.ir.data(state)["data"]


def atomic_iterations(unroll, mode="same", count=8):
    ir = DeviceTIR(32)
    ptr = ir.ir.params[0]
    data = ir.node(
        "tirx.Buffer",
        data=ptr,
        dtype="float32",
        shape=ir.array([ir.integer(count * 32 + 32)]),
        strides=ir.array([]),
        elem_offset=ir.integer(0),
    )
    local = ir.buffer("value", 1)
    i = ir.variable("i")

    def step(index):
        offset = (
            ir.node("tirx.Mul", a=index, b=ir.integer(32), dtype="int32") if mode == "disjoint" else index
        )
        address = (
            ir.node("tirx.Add", a=ir.thread, b=offset, dtype="int32")
            if mode in ("disjoint", "overlap")
            else ir.thread
        )
        pointer = ir.call(
            "tirx.tvm_access_ptr",
            [ir.call("tirx.type_annotation", [], "float32"), ptr, address, ir.integer(1), ir.integer(3)],
            "handle",
        )
        value = ir.load(data, address)
        if mode == "constant":
            value = ir.node("ir.FloatImm", dtype="float32", value=1.0)
        if mode == "mixed":
            value = ir.load(local, ir.integer(0))
        atomic = ir.node("tirx.Evaluate", value=ir.call("tl.atomic_add_elem_op", [pointer, value]))
        if mode == "mixed":
            return ir.sequence([ir.store(local, ir.integer(0), ir.load(data, address)), atomic])
        return atomic

    return ir.finish([step(ir.integer(k)) for k in range(count)] if unroll else [ir.loop(i, count, step(i))])


def operation_work(document):
    """Count operations by dtype, including integer work that is not FLOPs."""
    result = collections.Counter()
    templates = {t["id"]: t for t in document["templates"]}
    for phase in document["phases"]:
        for region in phase["regions"]:
            template = templates[region["template"]]
            repeats = 1 if template["execution"] == "chunk_stream" else template["chunks"]
            factor = phase["iterations"] * document["lanes"] * repeats
            for op in template["operations"]:
                if op["kind"] == "vector":
                    result[op["op"], op["dtype"], op.get("output_dtype", op["dtype"])] += (
                        factor * op["elements"]
                    )
    return result


def footprints(document):
    """Physical ranges touched, independent of view interning/template splitting."""
    result = collections.defaultdict(set)
    for view in document["views"].values():
        result[view["allocation"]].update(i for lo, hi in view.get("ranges", []) for i in range(lo, hi))
    return result


class StateEffectTests(unittest.TestCase):
    run_model = region_semantics.SemanticTests.run_model
    equal_work = region_semantics.SemanticTests.equal_work

    def compare(self, sources, equal_time=True):
        first, second = [self.run_model(source) for source in sources]
        self.equal_work(first[1], second[1])
        self.assertEqual(operation_work(first[0]), operation_work(second[0]))
        self.assertEqual(footprints(first[0]), footprints(second[0]))
        if equal_time:
            self.assertAlmostEqual(first[1]["cycles"], second[1]["cycles"], places=6)
        return first, second

    def test_integer_state_changes_branch_and_operation_count(self):
        sources = [integer_state(unroll)[0] for unroll in (False, True)]
        (document, report, _), _ = self.compare(sources)
        self.assertEqual(operation_work(document)["mul", "int32", "int32"], 4 * 32)
        # Fine extraction is a separate oracle for the executed branch count.
        for source in sources:
            _, nodes = fine.build(source)
            self.assertEqual(sum(n.op == "mul" for n in nodes), 4)

    def test_integer_address_switch_preserves_accesses(self):
        self.compare([integer_state(unroll, "address")[0] for unroll in (False, True)])

    def test_multiple_integer_values_advance_in_statement_order(self):
        self.compare([integer_state(unroll, "multiple")[0] for unroll in (False, True)])

    def test_analysis_isolation_and_stable_recurrence_compaction(self):
        for mode, expected in (
            ("branch", (94, 1)),
            ("address", (1, 0)),
            ("multiple", (255, 256)),
            ("stable", (8, 1)),
        ):
            with self.subTest(mode=mode):
                for unroll in (False, True):
                    source, pointer = integer_state(unroll, mode)
                    extractor = Extractor(source)
                    extractor.compile()
                    for tid in range(32):
                        actual = tuple(extractor.integer_values[pointer, tid, j].base for j in range(2))
                        self.assertEqual(actual, expected)
        first, second = self.compare([integer_state(u, "stable")[0] for u in (False, True)])
        self.assertLess(len(first[0]["templates"]), len(second[0]["templates"]))

    def test_atomic_read_update_dependency_matches_source_order(self):
        (doc, _, events), _ = self.compare([atomic_iterations(u) for u in (False, True)])
        regions = [r["id"] for p in doc["phases"] for r in p["regions"]]
        self.assertEqual(len(regions), 8)
        ready = {e["region"]: e["cycle"] for e in events if e["event"] == "ready"}
        done = {e["region"]: e["cycle"] for e in events if e["event"] == "complete"}
        for previous, current in zip(regions, regions[1:]):
            self.assertGreaterEqual(ready[current], done[previous])

    def test_atomic_constant_overlap_and_mixed_effects(self):
        for mode in ("constant", "overlap", "mixed"):
            with self.subTest(mode=mode):
                (doc, _, events), _ = self.compare([atomic_iterations(u, mode) for u in (False, True)])
                # These source ranges overlap between every pair of adjacent
                # iterations. Each next iteration must follow the previous RMW.
                regions = [r["id"] for p in doc["phases"] for r in p["regions"]]
                stride = 2 if mode == "mixed" else 1
                self.assertEqual(len(regions), 8 * stride)
                ready = {e["region"]: e["cycle"] for e in events if e["event"] == "ready"}
                done = {e["region"]: e["cycle"] for e in events if e["event"] == "complete"}
                for i in range(stride, len(regions), stride):
                    self.assertGreaterEqual(ready[regions[i]], done[regions[i - 1]])

    def test_disjoint_intrinsic_iterations_remain_compact(self):
        # Independent requests may overlap under the aggregate fluid model;
        # compare work/ranges and compactness, not an unproved cycle equality.
        first, second = self.compare([atomic_iterations(u, "disjoint") for u in (False, True)], False)
        self.assertLess(len(first[0]["templates"]), len(second[0]["templates"]))

    def test_vector_integer_store_reads_one_pre_state(self):
        ir = DeviceTIR(32)
        state = ir.buffer("state", 3, dtype="int32")
        init = [ir.store(state, ir.integer(i), ir.integer(v)) for i, v in enumerate((1, 4, 9))]
        src, dst = [
            ir.node(
                "tirx.Ramp", base=ir.integer(i), stride=ir.integer(1), lanes=ir.integer(2), dtype="int32x2"
            )
            for i in (0, 1)
        ]
        value = ir.load(state, src)
        ir.ir.data(value)["dtype"] = "int32x2"
        one = ir.node("tirx.Broadcast", value=ir.integer(1), lanes=ir.integer(2), dtype="int32x2")
        value = ir.node("tirx.Add", a=value, b=one, dtype="int32x2")
        extractor = Extractor(ir.finish(init + [ir.store(state, dst, value)]))
        extractor.compile()
        pointer = ir.ir.data(state)["data"]
        for tid in range(32):
            self.assertEqual(
                tuple(extractor.integer_values[pointer, tid, j].base for j in range(3)), (1, 2, 5)
            )

    def test_fragment_load_uses_the_same_effect_proof(self):
        def build(unroll, disjoint):
            ir = DeviceTIR(32)
            shared = ir.buffer("shared", 256, "shared.dyn", "float16")
            attrs = ir.ir.data(ir.ir.data(ir.fn["attrs"])["__dict__"])
            attrs.extend([ir.value("ffi.String", "dyn_shared_memory_buf"), ir.integer(512)])
            fragment = ir.buffer("fragment", 64, dtype="float16")
            i = ir.variable("i")

            def pointer(buffer, offset, mask):
                return ir.call(
                    "tirx.tvm_access_ptr",
                    [
                        ir.call("tirx.type_annotation", [], "float16"),
                        ir.ir.data(buffer)["data"],
                        offset,
                        ir.integer(8),
                        ir.integer(mask),
                    ],
                    "handle",
                )

            def step(index):
                offset = (
                    ir.node("tirx.Mul", a=index, b=ir.integer(8), dtype="int32")
                    if disjoint
                    else ir.integer(0)
                )
                source = pointer(shared, ir.node("tirx.Mul", a=ir.thread, b=ir.integer(8), dtype="int32"), 1)
                call = ir.call(
                    "tl.ptx_ldmatrix", [ir.integer(0), ir.integer(4), source, pointer(fragment, offset, 2)]
                )
                return ir.node("tirx.Evaluate", value=call)

            return ir.finish([step(ir.integer(k)) for k in range(8)] if unroll else [ir.loop(i, 8, step(i))])

        for disjoint in (False, True):
            first, second = self.compare([build(u, disjoint) for u in (False, True)], not disjoint)
            if disjoint:
                self.assertLess(len(first[0]["templates"]), len(second[0]["templates"]))

    def test_runtime_integer_control_still_requires_input(self):
        ir = DeviceTIR(32)
        ptr = ir.ir.params[1]
        ir.ir.data(ptr)["type_annotation"] = ir.node(
            "ir.PointerType",
            element_type=ir.node("ir.PrimType", dtype="int32"),
            storage_scope=ir.value("ffi.String", "global"),
        )
        data = ir.node(
            "tirx.Buffer",
            data=ptr,
            dtype="int32",
            shape=ir.array([ir.integer(32)]),
            strides=ir.array([]),
            elem_offset=ir.integer(0),
        )
        result = ir.buffer("result", 1, dtype="int32")
        branch = ir.node(
            "tirx.IfThenElse",
            condition=ir.load(data, ir.thread),
            then_case=ir.store(result, ir.integer(0), ir.integer(1)),
            else_case=0,
        )
        source = ir.finish([ir.loop(ir.variable("i"), 8, branch)])
        with self.assertRaisesRegex(ValueError, "missing integer tensor data"):
            self.run_model(source)


if __name__ == "__main__":
    unittest.main()
