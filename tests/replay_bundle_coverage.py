"""Replay archived dual-stage operator bundles without a compiler or PPU.

DeepSeek fixtures execute the full grid. Official large workloads validate the
whole launch and simulate one complete CTA by default; --full-grid executes all.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_region_tile import compile_bundle, compile_bundle_specialized
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_native import cache_factory

DATA = ROOT / "tests/data/tile_bundles/coverage"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-lib", type=Path)
    parser.add_argument("--full-grid", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    profile = Profile(default_profile())
    factory = cache_factory(args.cache_lib) if args.cache_lib else None
    inputs = json.loads((DATA / "inputs.json").read_text())
    specs = json.loads((DATA / "cases.json").read_text())
    names = args.case or sorted(specs)
    tasks = [(name, kernel) for name in names for kernel in specs[name].get("kernels", [None])]
    results = {}
    report = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        cache_backend="native" if factory else "python",
        source_sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "scripts").glob("gtsim_*.py"))
        },
        profile_sha256=hashlib.sha256(default_profile().read_bytes()).hexdigest(),
        cases=results,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, kernel in tasks:
        key = name + "::" + kernel if kernel else name
        start = perf_counter()
        try:
            bundle = json.loads(gzip.decompress((DATA / (name + ".json.gz")).read_bytes()))
            data = inputs.get(name)
            doc = compile_bundle(bundle, profile, data, kernel)
            program = Program(doc, profile)
            full_summary = program.summary()
            result = dict(status="validated", bundle_sha256=bundle["bundle_sha256"], full_launch=full_summary)
            if not args.validate_only:
                limited = specs[name]["simulation"] != "full launch" and not args.full_grid
                if limited:
                    doc = compile_bundle_specialized(
                        bundle, profile, data, kernel, {a: (0, 1) for a in range(3)}, True
                    )
                    program = Program(doc, profile)
                result["simulation_scope"] = "one CTA, complete loops" if limited else "full launch"
                result["simulated_summary"] = program.summary()
                built = perf_counter()
                simulator = Simulator(program, cache_factory=factory)
                result["simulation"] = simulator.run()
                assert simulator.completed_ctas == program.ctas
                assert result["simulation"]["completed_regions"] == program.summary()["regions"]
                result.update(
                    status="simulated",
                    build_validate_seconds=built - start,
                    simulation_seconds=perf_counter() - built,
                )
            result["total_seconds"] = perf_counter() - start
            results[key] = result
        except Exception as error:
            results[key] = dict(status="failed", error=str(error), traceback=traceback.format_exc())
        print(
            key,
            results[key]["status"],
            round(perf_counter() - start, 2),
            results[key].get("error", ""),
            flush=True,
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(any(v["status"] == "failed" for v in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
