"""ISSUE 13 analytical tests. The historical tile model is not a timing oracle."""

import copy
import gzip
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
NATIVE = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
from gtsim_region_model import Profile, Program, default_profile, operation
from gtsim_region_runtime import Simulator, Job, CTA
from gtsim_region_events import ServiceEvents
from gtsim_region_tir import compile_tir
from gtsim_region_native import cache_factory
from region_model import example
from region_memory import memory_program


def hardware(**changes):
    result = Profile(default_profile())
    result.values.update({key: str(value) for key, value in changes.items()})
    return result


def compute(operations, grid=1):
    doc = example()
    doc["grid"] = [grid, 1, 1]
    doc["templates"][0].update(chunks=1, execution="dag", operations=operations)
    return doc


def run(doc, hw=None, trace=None, native=False, strategy="components"):
    return Simulator(Program(doc, hw or hardware()), trace.append if trace is not None else None,
                     cache_factory=cache_factory(NATIVE) if native else None,
                     event_strategy=strategy).run()


class BasicTests(unittest.TestCase):
    def test_cube_peak_padding_and_independent_legacy_ii(self):
        hw = hardware()
        for dtype, k, peak in (("float16",16,8192), ("float8_e4m3",32,16384), ("float4_e2m1fn",64,32768)):
            raw = dict(id="mma", kind="cube", dtype=dtype, mnk=[17,31,k+1])
            op = operation(raw, hw)
            expected = 2 * 32 * 32 * (2*k)
            self.assertEqual(op.work["executed_flops"], expected)
            self.assertEqual(op.service, {"cu:CUBE": expected/peak})
            self.assertEqual(op.tail, 0)
            hw.values[f"cube.{dtype}.float32"] = f"16 16 {k} 999 9999 999 changed_legacy"
            self.assertEqual(operation(raw,hw).service, op.service)
            hw.values[f"tile_peak.cube.{dtype}.float32"] = f"{2*peak} test_peak"
            self.assertEqual(operation(raw,hw).service["cu:CUBE"], expected/(2*peak))

    def test_vector_units_grain_and_shared_fu(self):
        hw = hardware()
        for name, flops in (("add",1), ("fma",2)):
            op = operation(dict(id="v",kind="vector",op=name,dtype="float16",elements=200), hw)
            self.assertEqual(op.work["executed_elements"], 256)
            self.assertEqual(op.work["executed_flops"], 256*flops)
            self.assertEqual(op.service, {"cu:SIMD":1})
            self.assertEqual(op.tail,0)
        a = dict(id="a",kind="vector",op="add",dtype="float32",elements=128)
        b = dict(a,id="b",op="mul")
        self.assertEqual(run(compute([a,b]))["cycles"],2)
        b.update(op="exp",elements=16)
        self.assertEqual(run(compute([a,b]))["cycles"],1)
        b["depends"]=["a"]
        self.assertEqual(run(compute([a,b]))["cycles"],2)

    def test_transport_formula_latency_does_not_hold_bandwidth(self):
        for port, rate, key in (("TSM",128,"shared_latency_cycles"), ("L2",1024,"local_cache_latency_cycles")):
            for latency in (0,7,500):
                hw = hardware(**{key:latency})
                whole = dict(id="copy",kind="port",port=port,bytes=2048)
                self.assertEqual(run(compute([whole]),hw)["cycles"],2048/rate+latency)
                parts = [dict(whole,id=str(i),bytes=256) for i in range(8)]
                self.assertEqual(run(compute(parts),hw)["cycles"],2048/rate+latency)
                self.assertEqual(run(compute(parts),hw,strategy="scan")["cycles"],2048/rate+latency)

    def test_dynamic_ce_arbitration_remaining_work(self):
        hw = hardware(cus_per_local_cache=1)
        done = []
        sim = SimpleNamespace(jobs={},time=0.,service=defaultdict(float),trace=None,
                              program=SimpleNamespace(profile=hw))
        events = ServiceEvents(sim)
        for i in range(10):
            size = 10240 if i < 4 else 4096
            sim.jobs[i] = Job(size, {"device:LLC":1/2048},
                             lambda i=i: done.append((i,sim.time)), dict(cu=i,cta=i), ("read",1))
            events.add(i)
        while sim.jobs:
            sim.time = events.next_time()
            events.finish()
        self.assertEqual(sorted(done),[(i,44. if i<4 else 20.) for i in range(10)])
        self.assertAlmostEqual(sim.service["device:LLC"], (4*10240+6*4096)/2048)

    def test_deprecated_parameters_do_not_change_results(self):
        base = hardware()
        changed = hardware()
        for key in base.effective_parameters()["inactive_fields"]:
            changed.values[key] = "0"  # Not a large limit, and not even a valid legacy profile.
        for key,value in list(changed.values.items()):
            if key.startswith("cost."):
                parts=value.split(); parts[4]="99999"; changed.values[key]=" ".join(parts)
            if key.startswith("cube."):
                parts=value.split(); parts[3:6]=["999", "99999", "999"]; changed.values[key]=" ".join(parts)
        for name in ("aiu_on", "aiu_off", "softmax128", "deepseek_v41/gemm_fp8"):
            path=ROOT / "tests/data/tilelang" / (name+".json.gz")
            source=json.loads(gzip.decompress(path.read_bytes()))
            results=[]
            for hw in (base,changed):
                doc=compile_tir(source,hw)
                results.append(run(doc,hw))
            for key in ("cycles","compute_cycles","drain_cycles","physical_service_cycles","memory_stats"):
                self.assertEqual(results[0][key],results[1][key],(name,key))

    def test_register_tsm_capacity_is_the_only_residency_budget(self):
        doc=compute([dict(id="a",kind="vector",op="add",dtype="float32",elements=128)], grid=100)
        hw=hardware(cu_count=1, max_blocks_per_cu=0, warp_slots_per_cu=0)
        doc["cta"]["warps"]=10000
        expected=hw.count("register_bytes_per_cu")//doc["cta"]["register_bytes"]
        self.assertEqual(Program(doc,hw).residency,min(100,expected))
        doc["cta"]["register_bytes"]=hw.count("register_bytes_per_cu")*2
        program=Program(doc,hw)
        self.assertEqual(program.residency,1)
        self.assertTrue(program.register_budget["capped"])
        self.assertFalse(program.register_budget["spill_modeled"])
        doc["cta"]["tsm_bytes"]=hw.count("shared_bytes_per_cu")+1
        with self.assertRaisesRegex(ValueError,"capacity"):
            Program(doc,hw)
        with self.assertRaisesRegex(ValueError,"HBM"):
            Program(memory_program(1024),hardware(dram_size_bytes=512))

    def test_cache_quantum_queue_invariance_and_dirty_flow(self):
        hw=hardware(device_cache_bytes=128,local_cache_bytes=128,kvd_bytes=128,
                    cache_writeback_bytes=0,cache_inflight_requests=0,cache_queue_depth=0)
        for access in ("read","write","atomic_add"):
            doc=memory_program(1024,access=access,repeat=2)
            reference=run(doc,hw)
            for quantum in (1,16,8192):
                modified=copy.deepcopy(doc)
                modified["request_quantum_bytes"]=quantum
                result=run(modified,hw)
                self.assertEqual(result["cycles"],reference["cycles"])
                self.assertEqual(result["memory_stats"]["submitted_bytes"],2048)
                self.assertEqual(result["memory_stats"]["completed_bytes"],2048)
            if access != "read":
                stats=reference["memory_stats"]
                self.assertEqual(stats["eviction_writeback_bytes"]+stats["final_writeback_bytes"],2048)
                self.assertEqual(stats["bytes:HBM:write"]+stats["final_writeback_bytes"],2048)
            if NATIVE:
                native=run(doc,hw,native=True)
                for key in ("cycles","memory_stats","physical_service_cycles"):
                    self.assertEqual(native[key],reference[key])

    def test_cache_arrival_and_hits(self):
        doc=memory_program(128,repeat=1)
        op=doc["templates"][0]["operations"][0]
        doc["templates"][0]["operations"]=[dict(op,id="a"),dict(op,id="b"),dict(op,id="c",depends=["a","b"])]
        result=run(doc)
        self.assertEqual(result["memory_stats"]["bytes:HBM:read"],256)
        self.assertEqual(result["memory_stats"]["KVD:hit_bytes"],128)

    def test_capacity_and_peak_sensitivity(self):
        doc=memory_program(128,repeat=2)
        small=run(doc,hardware(device_cache_bytes=64,local_cache_bytes=64,kvd_bytes=64))
        large=run(doc,hardware(device_cache_bytes=256,local_cache_bytes=256,kvd_bytes=256))
        # The 64-byte cache retains half of the first 128-byte access.
        self.assertEqual(small["memory_stats"]["bytes:HBM:read"],192)
        self.assertEqual(small["memory_stats"]["KVD:hit_bytes"],64)
        self.assertEqual(large["memory_stats"]["bytes:HBM:read"],128)
        self.assertGreater(small["cycles"],large["cycles"])
        doc=compute([dict(id="v",kind="vector",op="exp",dtype="float32",elements=128)])
        fast=hardware()
        key="cost.exp.float32.*.0"
        fields=fast.values[key].split(); fields[1]="32"; fast.values[key]=" ".join(fields)
        self.assertEqual(run(doc)["cycles"],2*run(doc,fast)["cycles"])

    def test_control_cost_removed_but_dependency_retained(self):
        ops=[dict(id="a",kind="vector",op="add",dtype="float32",elements=128),
             dict(id="barrier",kind="delay",cycles=10000,source="legacy sync",depends=["a"]),
             dict(id="cmd",kind="copy_command",commands=10000,depends=["barrier"]),
             dict(id="b",kind="vector",op="exp",dtype="float32",elements=16,depends=["cmd"])]
        self.assertEqual(run(compute(ops))["cycles"],2)
        self.assertEqual(run(compute(ops),strategy="scan")["cycles"],2)

    def test_background_identity_survives_cta_retirement(self):
        program=Program(compute([dict(id="a",kind="vector",op="add",dtype="float32",elements=128)]),hardware())
        cta=CTA(0,0,program)
        cta.refresh()
        state=next(iter(cta.states.values()))
        sim=Simulator(program)
        original=sim.identity(cta,state)
        state.done=True
        cta.refresh()
        self.assertTrue(cta.done)
        self.assertEqual(sim.identity(cta,state),original)

    def test_cli_default_and_parameter_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            report=Path(tmp)/"report.json"
            trace=Path(tmp)/"trace.jsonl"
            result=subprocess.run([sys.executable,str(ROOT/"scripts/gtsim_region.py"),
                str(ROOT/"workloads/regions/elementwise.json"),"--report",str(report),"--trace",str(trace)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            data=json.loads(report.read_text())
            self.assertEqual(data["model"],"tile-microarchitecture-basic-v1")
            self.assertTrue(all(json.loads(line)["model"]==data["model"] for line in trace.read_text().splitlines()))
            self.assertEqual(data["cycles"],258)
            self.assertFalse(any("Admission charges" in line for line in data["limitations"]))
            params=data["effective_parameters"]
            self.assertEqual(params["cache_initial_state"],"cold")
            self.assertTrue(all(p["latency"]["kind"]=="incremental" for p in params["paths"].values()))
            self.assertIsNone(data["memory_configuration"]["limits"]["LLC"]["effective"])


if __name__ == "__main__":
    unittest.main()
