"""Full fixture-grid parameter sweeps for the basic microarchitecture model.

Run after correctness tests, separately from long-kernel timing:
python3 tests/region_basic_explore.py OUTPUT_JSON [NATIVE_CACHE_LIBRARY]
"""

import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_tir import compile_tir
from gtsim_region_runtime import Simulator
from gtsim_region_native import cache_factory
from gtsim_perf import peak_rss


def scenario(name):
    p=Profile(default_profile())
    if name=="capacity_x2":
        for key in ("device_cache_bytes","local_cache_bytes","kvd_bytes","shared_bytes_per_cu","register_bytes_per_cu"):
            p.values[key]=str(int(p.values[key])*2)
    elif name=="bandwidth_x2":
        for key in ("dram_bandwidth_gbps","device_cache_bytes_per_cycle","device_cache_write_bytes_per_cycle",
                    "local_cache_bytes_per_cycle","local_cache_write_bytes_per_cycle",
                    "local_cache_fabric_read_bytes_per_cycle","kvd_bytes_per_cycle","kvd_write_bytes_per_cycle",
                    "shared_bytes_per_cycle","fabric_ce_write_bytes_per_cycle"):
            p.values[key]=str(float(p.values[key])*2)
    elif name=="latency_x2":
        for key in ("dram_latency_cycles","device_cache_latency_cycles","local_cache_latency_cycles",
                    "kvd_latency_cycles","shared_latency_cycles","fabric_latency_cycles"):
            p.values[key]=str(float(p.values[key])*2)
    elif name=="compute_x2":
        for key,value in list(p.values.items()):
            fields=value.split()
            if key.startswith("tile_peak.cube."):
                fields[0]=str(float(fields[0])*2)
                p.values[key]=" ".join(fields)
            elif key.startswith("cost."):
                fields[1]=str(int(fields[1])*2)
                p.values[key]=" ".join(fields)
        p.values["atomic_elements_per_cycle"]=str(float(p.values["atomic_elements_per_cycle"])*2)
    return p


def main():
    output=Path(sys.argv[1])
    factory=cache_factory(sys.argv[2]) if len(sys.argv)>2 else None
    base_values=Profile(default_profile()).values
    records=[]
    cases=[ROOT/"workloads/regions"/(name+".json") for name in ("elementwise","softmax")]
    cases += [ROOT/"tests/data/tilelang"/(name+".json.gz")
              for name in ("aiu_on","aiu_off","deepseek_v41/gemm_fp8","deepseek_v41/mhc_sinkhorn")]
    start=perf_counter()
    for path in cases:
        raw=path.read_bytes()
        source=json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)
        for name in ("base","capacity_x2","bandwidth_x2","latency_x2","compute_x2"):
            begin=perf_counter()
            p=scenario(name)
            document=compile_tir(source,p) if "nodes" in source else source
            program=Program(document,p)
            program.summary()
            built=perf_counter()
            result=Simulator(program,cache_factory=factory).run()
            finished=perf_counter()
            records.append(dict(case=str(path.relative_to(ROOT)),scenario=name,input_sha256=hashlib.sha256(raw).hexdigest(),
                profile_sha256=p.sha256, effective_overrides={k:v for k,v in p.values.items() if v!=base_values.get(k)},
                cycles=result["cycles"],microseconds=result["microseconds"],accounting=result["accounting"],
                memory_stats=result["memory_stats"],physical_service_cycles=result["physical_service_cycles"],
                events=result["events"],peak_active=result["peak_active"],
                host=dict(build_validate_seconds=built-begin,simulate_seconds=finished-built)))
            print(path.stem,name,result["cycles"],flush=True)
    result=dict(model="tile-microarchitecture-basic-v1",records=records,
                scope="Entire fixture grids; these are not full-size DeepSeek model deployments.",
                host=dict(wall_seconds=perf_counter()-start,process_peak_rss_bytes=peak_rss()),
                caveat="One process; RSS is its cumulative high-water mark, not per-case memory.")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
