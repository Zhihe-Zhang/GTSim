"""Structured extraction versus the existing small-case semantic oracle."""

import copy
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gtsim_tilelang as fine
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_tir import compile_tir, Unsupported
from gtsim_region_runtime import Simulator
from region_tir_cases import work

SIM = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
NATIVE = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None


def fixture(name):
    return json.loads(gzip.decompress((ROOT / "tests/data/tilelang" / (name + ".json.gz")).read_bytes()))


class TIRTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile(default_profile(), model="legacy")

    def test_cached_chunks_use_actual_readiness_and_conserve_work(self):
        from region_tir_cases import cached_elementwise
        from gtsim_region_tir import Extractor

        source = cached_elementwise()
        baseline = Program(Extractor(source).compile(), self.profile)
        doc = compile_tir(source, self.profile)
        self.assertTrue(any(t["execution"] == "chunk_stream" for t in doc["templates"]))
        program = Program(doc, self.profile)
        self.assertEqual(program.summary()["work"], baseline.summary()["work"])
        self.assertEqual(
            program.summary()["physical_service_cycles"], baseline.summary()["physical_service_cycles"]
        )
        for warm in (0, 8192, 16384):
            events = []
            sim = Simulator(program, events.append)
            sim.memory.cache("KVD", 0).fill("global1", [(0, warm)] if warm else [])
            report = sim.run()
            self.assertEqual(report["memory_stats"]["submitted_bytes"], 32768)
            self.assertEqual(report["memory_stats"]["completed_bytes"], 32768)
            self.assertEqual(report["memory_stats"].get("bytes:HBM:read", 0), 16384 - warm)
            start = {e["operation"]: e["cycle"] for e in events if e["event"] == "operation_ready"}
            end = {e["operation"]: e["cycle"] for e in events if e["event"] == "operation_complete"}
            ops = doc["templates"][0]["operations"]
            for op in ops:
                for dependency in op["depends"]:
                    self.assertGreaterEqual(start[op["id"]], end[dependency])
            if warm == 8192:
                compute = [o["id"] for o in ops if o.get("op") == "exp"]
                loads = [o["id"] for o in ops if o["kind"] == "memory" and o["access"] == "read"]
                self.assertLess(min(start[o] for o in compute), max(end[o] for o in loads))

    def test_specialized_tail_preserves_full_grid_and_work(self):
        source = fixture("tail_add_fp32")
        with patch.object(fine, "build_block", side_effect=AssertionError("fine fallback")), patch.object(
            fine, "Node", side_effect=AssertionError("warp node")
        ):
            program = Program(compile_tir(source, self.profile), self.profile)
            report = Simulator(program).run()
        _, nodes = fine.build(source)
        expected = work(nodes)
        self.assertEqual(report["accounting"]["ctas"], 3)
        self.assertEqual(report["accounting"]["work"]["requested_bytes:read"], expected["read"])
        self.assertEqual(report["accounting"]["work"]["requested_bytes:write"], expected["write"])

    def test_cached_chunks_share_small_queues_and_evict_across_cus(self):
        from region_tir_cases import cached_elementwise

        profile = Profile(default_profile(), model="legacy")
        profile.values.update(
            cu_count="2", device_cache_bytes="2048", local_cache_bytes="1024", kvd_bytes="1024"
        )
        for level in ("kvd", "l2", "llc"):
            for suffix in ("_queue_depth", "_inflight_requests"):
                profile.values[level + suffix] = "1"
        program = Program(compile_tir(cached_elementwise(ctas=2), profile), profile)
        fast = Simulator(program).run()
        scan = Simulator(program, event_strategy="scan", admission_strategy="scan").run()
        self.assertAlmostEqual(fast["cycles"], scan["cycles"], places=6)
        self.assertEqual(fast["memory_stats"], scan["memory_stats"])
        self.assertEqual(fast["memory_stats"]["submitted_bytes"], 65536)
        self.assertEqual(fast["memory_stats"]["completed_bytes"], 65536)
        self.assertEqual(fast["memory_stats"]["bytes:HBM:read"], 32768)
        self.assertEqual(
            fast["memory_stats"]["bytes:HBM:write"] + fast["memory_stats"]["final_writeback_bytes"], 32768
        )
        self.assertGreater(fast["memory_stats"]["eviction_writeback_bytes"], 0)

    def test_branch_mask_is_a_snapshot_and_control_read_is_costed(self):
        from region_tir_cases import DeviceTIR
        from gtsim_region_tir import Extractor

        ir = DeviceTIR(32)
        predicate = ir.buffer("predicate", 1, dtype="int32")
        output = ir.buffer("result", 1, dtype="int32")
        zero, one = ir.integer(0), ir.integer(1)
        condition = ir.node("tirx.GT", a=ir.load(predicate, zero), b=zero, dtype="bool")
        body = ir.sequence([ir.store(predicate, zero, zero), ir.store(output, zero, one)])
        branch = ir.node("tirx.IfThenElse", condition=condition, then_case=body, else_case=0)
        doc = ir.finish([ir.store(predicate, zero, one), branch])
        raw = Extractor(doc).compile()
        # Both writes execute under the entry mask although the first clears it.
        self.assertEqual(len(raw["templates"]), 4)
        self.assertEqual(raw["templates"][1]["operations"][0]["op"], "compare")
        self.assertEqual(raw["templates"][-1]["operations"][0]["elements"], 32)
        Simulator(Program(compile_tir(doc, self.profile), self.profile)).run()

    def test_masked_copy_zero_fill_and_per_warp_wait_ownership(self):
        from region_tir_cases import masked_async_copy

        source = masked_async_copy()
        report = Simulator(Program(compile_tir(source, self.profile), self.profile)).run()
        _, nodes = fine.build(source)
        expected = work(nodes)
        self.assertEqual(report["accounting"]["work"]["requested_bytes:read"], expected["read"])
        self.assertEqual(report["accounting"]["work"]["bytes:TSM"], expected["tsm"])
        self.assertEqual(report["accounting"]["work"]["copy_commands"], 2)
        with self.assertRaisesRegex(ValueError, "unwaited"):
            compile_tir(masked_async_copy(partial_wait=True), self.profile)

    def test_integer_vector_components_keep_distinct_control_values(self):
        from region_tir_cases import DeviceTIR

        ir = DeviceTIR(32)
        ptr = ir.ir.params[1]
        ir.ir.data(ptr)["type_annotation"] = ir.node(
            "ir.PointerType",
            element_type=ir.node("ir.PrimType", dtype="int32"),
            storage_scope=ir.value("ffi.String", "global"),
        )
        source = ir.node(
            "tirx.Buffer",
            data=ptr,
            dtype="int32",
            shape=ir.array([ir.integer(64)]),
            strides=ir.array([]),
            elem_offset=ir.integer(0),
        )
        values = ir.buffer("control", 2, dtype="int32")
        result = ir.buffer("result", 1)
        base = ir.node("tirx.Mul", a=ir.thread, b=ir.integer(2), dtype="int32")
        src = ir.node("tirx.Ramp", base=base, stride=ir.integer(1), lanes=ir.integer(2), dtype="int32x2")
        dst = ir.node(
            "tirx.Ramp", base=ir.integer(0), stride=ir.integer(1), lanes=ir.integer(2), dtype="int32x2"
        )
        load = ir.node(
            "tirx.BufferLoad", buffer=source, indices=ir.array([src]), dtype="int32x2", predicate=0
        )
        condition = ir.node("tirx.GT", a=ir.load(values, ir.integer(1)), b=ir.integer(0), dtype="bool")
        branch = ir.node(
            "tirx.IfThenElse",
            condition=condition,
            else_case=0,
            then_case=ir.store(result, ir.integer(0), ir.node("ir.FloatImm", dtype="float32", value=1.0)),
        )
        document = ir.finish([ir.store(values, dst, load), branch])
        name = ir.ir.data(ir.ir.data(ptr)["name"])
        raw = compile_tir(document, self.profile, {name: [0, 1] * 32})
        program = Program(raw, self.profile)
        self.assertTrue(
            any(
                op.get("op") == "fill" and op["elements"] == 32
                for t in raw["templates"]
                for op in t["operations"]
            )
        )
        Simulator(program).run()

    def test_global_coalescing_scope_keeps_repeated_instructions(self):
        from region_tir_cases import DeviceTIR

        for width in (1, 4):
            ir = DeviceTIR(64)
            local = ir.buffer("value", 2 * width)
            source = ir.node(
                "tirx.Buffer",
                data=ir.ir.params[1],
                dtype="float32",
                shape=ir.array([ir.integer(256)]),
                strides=ir.array([]),
                elem_offset=ir.integer(0),
            )
            i = ir.variable("i")
            dst = ir.node("tirx.Mul", a=i, b=ir.integer(width), dtype="int32")
            src = ir.integer(0) if width == 1 else ir.thread
            if width > 1:
                src = ir.node(
                    "tirx.Ramp", base=src, stride=ir.integer(1), lanes=ir.integer(width), dtype="int32x4"
                )
                dst = ir.node(
                    "tirx.Ramp", base=dst, stride=ir.integer(1), lanes=ir.integer(width), dtype="int32x4"
                )
            value = ir.node(
                "tirx.BufferLoad",
                buffer=source,
                indices=ir.array([src]),
                dtype="float32" if width == 1 else "float32x4",
                predicate=0,
            )
            document = ir.finish([ir.loop(i, 2, ir.store(local, dst, value))])
            program = Program(compile_tir(document, self.profile), self.profile)
            actual = program.summary()["work"]
            _, nodes = fine.build(document)
            self.assertEqual(actual["logical_bytes:read"], work(nodes)["read"])
            self.assertEqual(actual["requested_bytes:read"], 16 if width == 1 else 2048)
            report = Simulator(program).run()
            self.assertEqual(report["memory_stats"]["submitted_bytes"], actual["requested_bytes:read"])

    def test_cached_load_to_cube_has_chunk_readiness(self):
        from region_tir_cases import cached_cube

        source = cached_cube()
        doc = compile_tir(source, self.profile)
        program = Program(doc, self.profile)
        events = []
        result = Simulator(program, events.append).run()
        _, nodes = fine.build(source)
        self.assertEqual(result["accounting"]["work"]["fragments"], work(nodes)["fragments"])
        self.assertEqual(result["accounting"]["work"]["logical_bytes:read"], work(nodes)["read"])
        fused = next(
            t
            for t in doc["templates"]
            if t["execution"] == "chunk_stream" and any(op["kind"] == "cube" for op in t["operations"])
        )
        begin = {e["operation"]: e["cycle"] for e in events if e["event"] == "operation_ready"}
        end = {e["operation"]: e["cycle"] for e in events if e["event"] == "operation_complete"}
        cubes = [o for o in fused["operations"] if o["kind"] == "cube"]
        loads = [o for o in fused["operations"] if o["kind"] == "memory"]
        for cube in cubes:
            self.assertGreaterEqual(begin[cube["id"]], max(end[d] for d in cube["depends"]))
        self.assertLess(min(begin[o["id"]] for o in cubes), max(end[o["id"]] for o in loads))

    def test_partitioned_launch_origin_is_applied_once(self):
        from region_tir_cases import DeviceTIR

        ir = DeviceTIR(32, ctas=8)
        buffers = [
            ir.node(
                "tirx.Buffer",
                data=ptr,
                dtype="float32",
                shape=ir.array([ir.integer(256)]),
                strides=ir.array([]),
                elem_offset=ir.integer(0),
            )
            for ptr in ir.ir.params[:2]
        ]
        base = ir.node("tirx.Mul", a=ir.block, b=ir.integer(32), dtype="int32")
        index = ir.node("tirx.Add", a=base, b=ir.thread, dtype="int32")
        condition = ir.node("tirx.LT", a=ir.block, b=ir.integer(4), dtype="bool")
        load = ir.load(buffers[1], index)
        branch = ir.node(
            "tirx.IfThenElse",
            condition=condition,
            then_case=ir.store(buffers[0], index, load),
            else_case=ir.store(buffers[0], index, ir.call("tirx.exp", [load])),
        )
        source = ir.finish([branch])
        program = Program(compile_tir(source, self.profile), self.profile)
        sim = Simulator(program)
        report = sim.run()
        self.assertEqual(report["accounting"]["ctas"], 8)
        self.assertTrue(
            any(low > 0 and high - low > 1 for _, bounds in program.leaves() for low, high in bounds)
        )
        for allocation in ("global0", "global1"):
            self.assertEqual(sim.memory.cache("LLC", 0).probe(allocation, [(0, 1024)]), [])
        # The two control domains have different temporary register charges.
        # Admission must use each CTA's own template, not one family-wide cap.
        constrained = Profile(default_profile(), model="legacy")
        constrained.values.update(cu_count="1", register_bytes_per_cu="256")
        family = Program(compile_tir(source, constrained), constrained)
        events = []
        Simulator(family, events.append).run()
        used, active, peak = 0, set(), 0
        for event in events:
            if event["event"] not in ("cta_admit", "cta_complete"):
                continue
            number = event["cta"]
            charge = family.program_for(number).register_budget["charged_bytes"]
            if event["event"] == "cta_admit":
                used += charge
                active.add(number)
                peak = max(peak, len(active))
            else:
                used -= charge
                active.remove(number)
            self.assertLessEqual(used, 256)
        self.assertEqual(used, 0)
        self.assertEqual(peak, 2)

    def test_barrier_joins_disjoint_tail_across_iterations(self):
        from region_tir_cases import disjoint_barrier_loop

        for positions in ((0,), (1,), (2,), (0, 1), (0, 2), (0, 1, 2)):
            for ctas in (1, 3):
                with self.subTest(positions=positions, ctas=ctas):
                    doc = compile_tir(disjoint_barrier_loop(positions, ctas), self.profile)
                    phase = next(p for p in doc["phases"] if p["iterations"] == 16)
                    self.assertGreater(phase["window"], 1)
                    templates = {t["id"]: t for t in doc["templates"]}
                    ordered = [r["id"] for r in phase["regions"]]
                    barriers = [
                        r["id"]
                        for r in phase["regions"]
                        if any(o["kind"] == "delay" for o in templates[r["template"]]["operations"])
                    ]
                    tail = ordered[ordered.index(barriers[-1]) + 1 :]
                    events = []
                    Simulator(Program(doc, self.profile), events.append).run()
                    ends = {
                        (e["cta"], e["iteration"], e["region"]): e["cycle"]
                        for e in events
                        if e["event"] == "complete"
                    }
                    # Semantic oracle: a CTA barrier joins preceding synchronous
                    # statements across the loop edge, regardless of generated edges.
                    for e in events:
                        if e["event"] == "ready" and e["region"] == barriers[0] and e["iteration"]:
                            for predecessor in tail + [barriers[-1]]:
                                self.assertGreaterEqual(
                                    e["cycle"], ends[e["cta"], e["iteration"] - 1, predecessor]
                                )

    def test_geometry_limit_does_not_reject_parameterizable_long_loop(self):
        from region_tir_cases import DeviceTIR

        ir = DeviceTIR(32)
        buf = ir.buffer("a", 1)
        i = ir.variable("i")
        one = ir.node("ir.FloatImm", dtype="float32", value=1.0)
        source = ir.finish([ir.loop(i, 5000, ir.store(buf, ir.integer(0), one))])
        with patch.object(fine, "Node", side_effect=AssertionError("warp DAG")):
            document = compile_tir(source, self.profile)
            program = Program(document, self.profile)
        self.assertEqual([p["iterations"] for p in program.phases], [5000])
        self.assertEqual(len(program.templates), 1)
        self.assertEqual(document["analysis"]["warp_nodes_created"], 0)

    def test_nested_statement_loop_preserves_work_beyond_one_warp(self):
        from region_tir_cases import DeviceTIR

        ir = DeviceTIR(32)
        buf = ir.buffer("s", 128, scope="shared.dyn")
        attrs = ir.ir.data(ir.ir.data(ir.fn["attrs"])["__dict__"])
        attrs.extend([ir.value("ffi.String", "dyn_shared_memory_buf"), ir.integer(512)])
        i, j = ir.variable("i"), ir.variable("j")
        one = ir.node("ir.FloatImm", dtype="float32", value=1.0)
        body = ir.sequence([ir.store(buf, ir.thread, one), ir.barrier()])
        source = ir.finish([ir.loop(i, 2, ir.loop(j, 64, body))])
        with patch.object(fine, "Node", side_effect=AssertionError("warp DAG")):
            program = Program(compile_tir(source, self.profile), self.profile)
            report = Simulator(program).run()
        _, nodes = fine.build(source)
        self.assertEqual(report["accounting"]["work"]["bytes:TSM"], work(nodes)["tsm"])
        self.assertEqual(report["accounting"]["work"]["bytes:TSM"], 2 * 64 * 32 * 4)
        regions = [region for phase in program.phases for region in phase["regions"]]
        self.assertLessEqual(sum(len(region["depends"]) for region in regions), 2 * len(regions))

    def test_automatic_stream_partition_chain_branch_and_barrier(self):
        from region_tir_cases import elementwise
        from gtsim_region_tir import Extractor

        for threads in (32, 128):
            for branch in (False, True):
                for barrier in (False, True):
                    source = elementwise(branch, barrier, threads)
                    raw = Extractor(source).compile()
                    # Resolve control delay exactly as the public entry does.
                    for t in raw["templates"]:
                        for op in t["operations"]:
                            if op["kind"] == "delay":
                                op["cycles"] = self.profile.latency("cta_barrier_result_latency_cycles")
                    region = compile_tir(source, self.profile)
                    old = Simulator(Program(raw, self.profile)).run()
                    events = []
                    new = Simulator(Program(region, self.profile), events.append).run()
                    self.assertEqual(old["accounting"]["work"], new["accounting"]["work"])
                    self.assertEqual(
                        old["accounting"]["physical_service_cycles"],
                        new["accounting"]["physical_service_cycles"],
                    )
                    self.assertLess(new["cycles"], old["cycles"])
                    self.assertTrue(region["analysis"]["streaming_regions"])
                    self.assertEqual(len(region["templates"]), 3 if barrier else 1)
                    if barrier:
                        ends = {e["region"]: e["cycle"] for e in events if e["event"] == "complete"}
                        for e in events:
                            if e["event"] == "ready":
                                for dep in e["depends"]:
                                    self.assertGreaterEqual(e["cycle"], ends[dep["region"]])

    def test_real_fragment_stream_keeps_work_and_effective_register_budget(self):
        for name in ("aiu_on", "aiu_off"):
            region = compile_tir(fixture(name), self.profile)
            fused = [
                t
                for t in region["templates"]
                if t["execution"] == "stream" and any(op["kind"] == "cube" for op in t["operations"])
            ]
            self.assertTrue(fused)
            self.assertTrue(all(any(op.get("port") == "TSM" for op in t["operations"]) for t in fused))
        hw = Profile(default_profile(), model="legacy")
        hw.values["register_bytes_per_cu"] = "32768"
        p = Program(compile_tir(fixture("aiu_off"), hw), hw)
        self.assertEqual(p.register_budget["requested_bytes"], 45568)
        self.assertEqual(p.register_budget["charged_bytes"], 32768)
        self.assertTrue(p.register_budget["capped"])
        self.assertEqual(Simulator(p).run()["accounting"]["resident_ctas_per_cu"], 1)

    def test_automatic_multiline_softmax_preserves_final_reductions(self):
        from region_tir_cases import softmax_rows

        doc = compile_tir(softmax_rows(), self.profile)
        self.assertEqual(doc["lanes"], 4)
        reductions = [
            t for t in doc["templates"] if any(op.get("op") == "shuffle_xor" for op in t["operations"])
        ]
        self.assertEqual(len(reductions), 2)
        self.assertTrue(all(t["execution"] == "dag" and t["chunks"] == 1 for t in reductions))
        events = []
        Simulator(Program(doc, self.profile), events.append).run()
        ends = {(e["lane"], e["region"]): e["cycle"] for e in events if e["event"] == "complete"}
        for e in events:
            if e["event"] == "ready":
                for d in e["depends"]:
                    self.assertGreaterEqual(e["cycle"], ends[e["lane"], d["region"]])

    def test_subwarp_reductions_keep_full_warp_participation(self):
        from region_tir_cases import softmax_rows

        for span in (1, 2, 4, 8, 16):
            with self.subTest(span=span):
                source = softmax_rows()
                for node in source["nodes"]:
                    if node["type"] == "ffi.String" and "tl::AllReduce<" in node["data"]:
                        node["data"] = node["data"].replace("Op, 32,", f"Op, {span},")
                doc = compile_tir(source, self.profile)
                self.assertEqual(doc["lanes"], 1)
                program = Program(doc, self.profile)
                Simulator(program).run()
                _, nodes = fine.build(source)
                expected = sum(n.tile[3] for n in nodes if n.op == "shuffle_xor")
                actual = sum(
                    op["elements"] * program.templates[t["id"]].repetitions
                    for t in doc["templates"]
                    for op in t["operations"]
                    if op.get("op") == "shuffle_xor"
                )
                self.assertEqual(actual, expected)

    def test_cached_rows_wait_for_their_final_reduction(self):
        from region_tir_cases import softmax_rows

        for barrier in (False, True):
            source = softmax_rows(cached=True, barrier=barrier)
            doc = compile_tir(source, self.profile)
            self.assertEqual(doc["lanes"], 1 if barrier else 4)
            program = Program(doc, self.profile)
            events = []
            sim = Simulator(program, events.append)
            sim.memory.cache("KVD", 0).fill("global1", [(0, 128)])
            report = sim.run()
            _, nodes = fine.build(source)
            self.assertEqual(report["accounting"]["work"]["logical_bytes:read"], work(nodes)["read"])
            self.assertEqual(report["accounting"]["work"]["logical_bytes:write"], work(nodes)["write"])
            self.assertEqual(report["memory_stats"]["bytes:HBM:read"], 384)
            templates = {t["id"]: t for t in doc["templates"]}
            complete = {(e["lane"], e["region"]): e["cycle"] for e in events if e["event"] == "complete"}
            loads = [
                t["id"]
                for t in doc["templates"]
                if any(o["kind"] == "memory" and o["access"] == "read" for o in t["operations"])
            ]
            reduces = [
                t["id"]
                for t in doc["templates"]
                if any(o.get("op") == "shuffle_xor" for o in t["operations"])
            ]
            self.assertEqual(len(reduces), 2)
            for event in events:
                if event["event"] != "ready":
                    continue
                operations = templates[event["template"]]["operations"]
                if event["region"] in reduces:
                    self.assertGreaterEqual(
                        event["cycle"], max(complete[event["lane"], load] for load in loads)
                    )
                if any(op.get("op") == "div" for op in operations):
                    self.assertGreaterEqual(event["cycle"], complete[event["lane"], reduces[-1]])
            if not barrier:
                first_reduce = next(
                    e["cycle"]
                    for e in events
                    if e["event"] == "ready" and e["region"] == reduces[0] and e["lane"] == 0
                )
                self.assertLess(first_reduce, max(complete[lane, loads[0]] for lane in range(1, 4)))
                invalid = copy.deepcopy(doc)
                for view in invalid["views"].values():
                    if view["allocation"] == "global0":
                        view["shift"][4] = 0
                for template in invalid["templates"]:
                    for op in template["operations"]:
                        if op.get("allocation") == "global0":
                            op["shift"][4] = 0
                with self.assertRaisesRegex(ValueError, "cross-lane"):
                    Program(invalid, self.profile)

    def test_partial_cross_warp_reduction_matches_fine_rejection(self):
        from region_tir_cases import DeviceTIR

        ir = DeviceTIR(128)
        workspace = ir.buffer("workspace", 64, "shared.dyn")
        attrs = ir.ir.data(ir.ir.data(ir.fn["attrs"])["__dict__"])
        attrs.extend([ir.value("ffi.String", "dyn_shared_memory_buf"), ir.integer(256)])
        source, output = ir.buffer("source", 1), ir.buffer("output", 1)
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
            "tirx.StringImm", value=ir.value("ffi.String", "tl::AllReduce<tl::SumOp, 64, 1, 32>::run")
        )
        value = ir.call("tirx.call_extern", [reducer, ir.load(source, ir.integer(0)), pointer])
        condition = ir.node(
            "tirx.And",
            dtype="bool",
            a=ir.node("tirx.GE", a=ir.thread, b=ir.integer(32), dtype="bool"),
            b=ir.node("tirx.LT", a=ir.thread, b=ir.integer(96), dtype="bool"),
        )
        branch = ir.node(
            "tirx.IfThenElse",
            condition=condition,
            else_case=0,
            then_case=ir.store(output, ir.integer(0), value),
        )
        document = ir.finish(
            [ir.store(source, ir.integer(0), ir.node("ir.FloatImm", dtype="float32", value=1.0)), branch]
        )
        with self.assertRaisesRegex(ValueError, "cross-warp AllReduce"):
            compile_tir(document, self.profile)
        with self.assertRaisesRegex(ValueError, "cross-warp AllReduce"):
            fine.build(document)

    def test_periodic_buffer_window_and_recurrence_are_inferred(self):
        from region_tir_cases import buffered_loop

        results = []
        for slots in (1, 2):
            doc = compile_tir(buffered_loop(slots), self.profile)
            phase = next(p for p in doc["phases"] if p["iterations"] > 1)
            self.assertGreater(phase["window"], 1)
            self.assertTrue(any(d["distance"] for r in phase["regions"] for d in r["depends"]))
            events = []
            results.append(Simulator(Program(doc, self.profile), events.append).run())
            ends = {
                (e["phase"], e["iteration"], e["region"]): e["cycle"]
                for e in events
                if e["event"] == "complete"
            }
            for e in events:
                if e["event"] == "ready":
                    for d in e["depends"]:
                        iteration = e["iteration"] - d["distance"]
                        if iteration >= 0:
                            self.assertGreaterEqual(e["cycle"], ends[e["phase"], iteration, d["region"]])
        self.assertEqual(results[0]["accounting"]["work"], results[1]["accounting"]["work"])
        self.assertLess(results[1]["cycles"], results[0]["cycles"])
        fenced = compile_tir(buffered_loop(2, barrier=True), self.profile)
        phase = next(p for p in fenced["phases"] if p["iterations"] > 1)
        self.assertTrue(
            any(d["distance"] == 1 and d["lanes"] == "all" for r in phase["regions"] for d in r["depends"])
        )
        self.assertGreater(Simulator(Program(fenced, self.profile)).run()["cycles"], results[1]["cycles"])

    def test_automatic_cube_vector_cube_keeps_first_chunk_dependencies(self):
        from region_tir_cases import cube_vector_cube

        source = cube_vector_cube()
        doc = compile_tir(source, self.profile)
        found = False
        for t in doc["templates"]:
            kinds = [op["kind"] for op in t["operations"]]
            if "cube" in kinds and "vector" in kinds:
                vector = kinds.index("vector")
                found |= "cube" in kinds[:vector] and "cube" in kinds[vector + 1 :]
        self.assertTrue(found)
        events = []
        result = Simulator(Program(doc, self.profile), events.append).run()
        _, nodes = fine.build(source)
        self.assertEqual(result["accounting"]["work"]["fragments"], work(nodes)["fragments"])
        completed = {}
        templates = {t["id"]: t for t in doc["templates"]}
        for e in events:
            stage = e.get("stage", "")
            if not stage.startswith("first:") or templates[e["template"]]["execution"] != "stream":
                continue
            key = (e["cta"], e["phase"], e["iteration"], e["lane"], e["region"])
            op = stage[len("first:") :]
            if e["event"] == "service_complete":
                completed[key + (op,)] = e["cycle"] + e["result_delay"]
            elif e["event"] == "service_ready":
                spec = next(o for o in templates[e["template"]]["operations"] if o["id"] == op)
                for parent in spec.get("depends", []):
                    self.assertGreaterEqual(e["cycle"] + 1e-9, completed[key + (parent,)])

    def test_automatic_extraction_without_warp_builder(self):
        for name in ("add_fp32", "copy_fp16", "copy_bf16", "softmax32", "softmax128", "aiu_off", "aiu_on"):
            with self.subTest(name=name):
                source = fixture(name)
                with patch.object(
                    fine, "build_block", side_effect=AssertionError("warp builder invoked")
                ), patch.object(fine, "Node", side_effect=AssertionError("warp node created")):
                    region = compile_tir(source, self.profile)
                program = Program(region, self.profile)
                report = Simulator(program).run()
                if NATIVE:
                    from gtsim_region_native import cache_factory

                    self.assertEqual(report, Simulator(program, cache_factory=cache_factory(NATIVE)).run())
                scan_events, fast_events = [], []
                scan = Simulator(
                    program, scan_events.append, event_strategy="scan", admission_strategy="scan"
                ).run()
                fast = Simulator(program, fast_events.append).run()
                self.assertAlmostEqual(scan["cycles"], fast["cycles"], places=7)
                self.assertEqual(scan["memory_stats"], fast["memory_stats"])
                for resource, amount in scan["physical_service_cycles"].items():
                    self.assertAlmostEqual(amount, fast["physical_service_cycles"][resource], places=7)

                def boundaries(events):
                    return {
                        (e["event"], e["cta"], e["phase"], e["iteration"], e["lane"], e["region"]): e["cycle"]
                        for e in events
                        if e["event"] in ("ready", "complete")
                    }

                reference, optimized = boundaries(scan_events), boundaries(fast_events)
                self.assertEqual(reference.keys(), optimized.keys())
                for key, cycle in reference.items():
                    self.assertAlmostEqual(cycle, optimized[key], places=7)
                _, nodes = fine.build(source)
                expected = work(nodes)
                actual = report["accounting"]["work"]
                self.assertEqual(actual.get("requested_bytes:read", 0), expected["read"])
                self.assertEqual(actual.get("requested_bytes:write", 0), expected["write"])
                self.assertEqual(actual.get("bytes:TSM", 0), expected["tsm"])
                self.assertEqual(actual.get("fragments", 0), expected["fragments"])
                self.assertEqual(region["analysis"]["warp_nodes_created"], 0)
                self.assertEqual(
                    report["memory_stats"]["submitted_bytes"], report["memory_stats"]["completed_bytes"]
                )
                self.assertEqual(
                    report["memory_stats"]["source_requests"],
                    sum(
                        n.op in ("vector_load", "aiu_load", "cp_async", "store", "atomic_add") for n in nodes
                    ),
                )

    def test_changed_loop_step_is_rejected(self):
        source = fixture("aiu_off")
        ir = fine.TIR(source)
        step = len(ir.nodes)
        ir.nodes.append(dict(type="ir.IntImm", data=dict(dtype="int32", value=2, span=0)))
        for node in ir.nodes:
            if node["type"] == "tirx.For":
                node["data"]["step"] = step
                break
        with self.assertRaisesRegex(ValueError, "loop step"):
            compile_tir(source, self.profile)

    def test_tail_uses_tile_even_when_fine_fallback_is_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "fallback.json"
            command = [
                sys.executable,
                str(ROOT / "scripts/gtsim_region.py"),
                str(ROOT / "tests/data/tilelang/tail_add_fp32.json.gz"),
                "--report",
                str(report),
                "--fallback",
                "fine",
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads(report.read_text())
            self.assertEqual(summary["status"], "simulated")
            self.assertEqual(summary["mode"], "region")
            self.assertNotIn("fine_report", summary)

    def test_real_splitk_keeps_outer_loop_and_full_work(self):
        source = json.loads(
            gzip.decompress(
                (ROOT / "tests/cases/alibaba_tilelang/gemm_splitk_4096/ir/gemm_splitk.json.gz").read_bytes()
            )
        )
        region = compile_tir(source, self.profile)
        program = Program(region, self.profile)
        summary = program.summary()
        self.assertEqual(summary["ctas"], 4096)
        self.assertIn(32, [p["iterations"] for p in region["phases"]])
        self.assertLess(summary["templates"], 32)
        self.assertEqual(summary["work"]["useful_flops"], 2 * 4096**3)
        ir = fine.TIR(source)
        grid, threads = fine.launch_geometry(ir)
        nodes, _ = fine.build_block(ir, grid, (threads + 31) // 32, 0)
        reference = work(nodes)
        self.assertEqual(summary["work"]["fragments"], reference["fragments"] * 4096)
        self.assertEqual(summary["work"]["requested_bytes:atomic_add"], reference["atomic"] * 4096)
        self.assertEqual(summary["work"]["bytes:TSM"], reference["tsm"] * 4096)
        self.assertEqual(summary["work"]["requested_bytes:read"], reference["read"] * 4096)
        # Exercise independent CU clocks, shared NoC and atomic completion using
        # a bounded extracted launch, separately from the full-shape work proof.
        region["grid"] = [2, 2, 4]
        small = Program(region, self.profile)
        scan = Simulator(small, event_strategy="scan", admission_strategy="scan").run()
        fast = Simulator(small).run()
        if NATIVE:
            from gtsim_region_native import cache_factory

            self.assertEqual(fast, Simulator(small, cache_factory=cache_factory(NATIVE)).run())
        self.assertAlmostEqual(scan["cycles"], fast["cycles"], places=6)
        self.assertEqual(scan["accounting"], fast["accounting"])
        for key, value in scan["memory_stats"].items():
            self.assertAlmostEqual(value, fast["memory_stats"][key], places=6, msg=key)

    def test_async_wait_preserves_lifetime_and_rejects_unwaited_exit(self):
        source = fixture("aiu_on")
        document = compile_tir(source, self.profile)
        events = []
        Simulator(Program(document, self.profile), events.append).run()
        ends = {
            (e["cta"], e["phase"], e["lane"], e["iteration"], e["region"]): e["cycle"]
            for e in events
            if e["event"] == "complete"
        }
        for e in events:
            if e["event"] == "ready":
                for dep in e["depends"]:
                    iteration = e["iteration"] - dep["distance"]
                    if iteration < 0:
                        continue
                    self.assertGreaterEqual(
                        e["cycle"], ends[e["cta"], e["phase"], e["lane"], iteration, dep["region"]]
                    )
        # Remove every wait semantically (keep all groups), rather than keying a
        # particular fixture statement or encoded node number.
        ir = fine.TIR(source)
        for node in ir.nodes:
            if node["type"] == "tirx.Call":
                op = ir.data(node["data"]["op"])
                if op == "tirx.ptx_wait_group":
                    args = ir.data(node["data"]["args"])
                    args[0] = len(ir.nodes)
                    ir.nodes.append(dict(type="ir.IntImm", data=dict(dtype="int32", value=1000, span=0)))
        with self.assertRaisesRegex(ValueError, "async"):
            compile_tir(source, self.profile)

    def test_ordinary_write_overlap_is_not_assumed_atomic(self):
        doc = compile_tir(fixture("add_fp32"), self.profile)
        for t in doc["templates"]:
            for op in t["operations"]:
                if op["kind"] == "memory" and op["access"] == "write":
                    op["shift"] = [0] * 5
                    for view in doc["views"].values():
                        if view["allocation"] == op["allocation"]:
                            view["shift"] = [0] * 5
        with self.assertRaisesRegex(ValueError, "cross-CTA"):
            Program(doc, self.profile)

    def test_unsupported_reports_reason_without_fake_timing(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "unsupported.json"
            source = fixture("add_fp32")
            ir = fine.TIR(source)
            ir.nodes[ir.body]["type"] = "tirx.UnsupportedStatement"
            input_path = Path(temp) / "unsupported.tir.json"
            input_path.write_text(json.dumps(source))
            command = [
                sys.executable,
                str(ROOT / "scripts/gtsim_region.py"),
                str(input_path),
                "--report",
                str(report),
                "--fallback",
                "report",
                "--validate-only",
            ]
            subprocess.run(command, check=True, capture_output=True)
            result = json.loads(report.read_text())
            self.assertEqual(result["status"], "unsupported")
            self.assertNotIn("cycles", result)
            self.assertIn("IR#", result["fallback_reason"])


if __name__ == "__main__":
    unittest.main()
