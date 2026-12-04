"""Measure one archived tile bundle with explicit simulation scope and fidelity hashes.

Run each revision in a separate process, sequentially on the same host. Timing
excludes optional cProfile overhead only when --profile is omitted. The normal
full launch path does not rebuild a forced-concrete single CTA.
"""

import argparse
import cProfile
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--case", required=True)
    parser.add_argument("--kernel")
    parser.add_argument("--scope", choices=("full", "cta"), default="full")
    parser.add_argument("--cache-library", type=Path)
    parser.add_argument("--trace-hash", action="store_true")
    parser.add_argument("--no-register-sample-cache", action="store_true")
    parser.add_argument(
        "--unaggregated", action="store_true", help="reference: disable register-chain folding"
    )
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--emit-region", type=Path, help="retain executable region input for diagnostic replay"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path.insert(0, str(root / "scripts"))
    from gtsim_region_tile import compile_bundle, compile_bundle_specialized

    if args.no_register_sample_cache:
        from gtsim_region_samples import RegisterSamples

        RegisterSamples.key = lambda *args: None

    if args.unaggregated:
        import gtsim_region_tile

        gtsim_region_tile.aggregate_register_chains = lambda *args: None
    from gtsim_region_model import Profile, Program, default_profile
    from gtsim_region_runtime import Simulator
    from gtsim_region_native import cache_factory
    from gtsim_perf import peak_rss

    path = root / "tests/data/tile_bundles/coverage" / (args.case + ".json.gz")
    inputs = json.loads((path.parent / "inputs.json").read_text()).get(args.case)
    bundle = json.loads(gzip.decompress(path.read_bytes()))
    profile = Profile(default_profile())
    factory = cache_factory(args.cache_library) if args.cache_library else None
    trace_hash, trace_count = hashlib.sha256(), 0

    def trace(event):
        nonlocal trace_count
        trace_count += 1
        trace_hash.update(json.dumps(event, sort_keys=True, separators=(",", ":")).encode())
        trace_hash.update(b"\n")

    profiler = cProfile.Profile() if args.profile else None
    if profiler:
        profiler.enable()
    start = perf_counter()
    cpu_start = process_time()
    if args.scope == "full":
        doc = compile_bundle(bundle, profile, inputs, args.kernel)
    else:
        doc = compile_bundle_specialized(
            bundle, profile, inputs, args.kernel, {a: (0, 1) for a in range(3)}, True
        )
    extracted = perf_counter()
    cpu_extracted = process_time()
    program = Program(doc, profile)
    summary = program.summary()
    validated = perf_counter()
    cpu_validated = process_time()
    print(args.case, args.scope, "regions", summary["regions"], "extracted", extracted - start, flush=True)
    sim = Simulator(
        program,
        cache_factory=factory,
        trace=trace if args.trace_hash else None,
    )
    result = sim.run()
    finished = perf_counter()
    cpu_finished = process_time()
    if profiler:
        profiler.disable()
        profiler.dump_stats(str(args.profile))
    if args.emit_region:
        args.emit_region.parent.mkdir(parents=True, exist_ok=True)
        args.emit_region.write_text(json.dumps(doc) + "\n")
    assert sim.completed_ctas == program.ctas
    assert result["completed_regions"] == summary["regions"]
    # Analysis includes host export timing and diagnostics, outside executable semantics.
    executable = {k: v for k, v in doc.items() if k not in ("analysis", "provenance", "assumptions")}
    report = dict(
        case=args.case,
        register_chain_aggregation=not args.unaggregated,
        register_sample_cache=not args.no_register_sample_cache,
        scope=args.scope,
        kernel=args.kernel,
        python=platform.python_version(),
        platform=platform.platform(),
        bundle_sha256=bundle["bundle_sha256"],
        profile_sha256=hashlib.sha256(default_profile().read_bytes()).hexdigest(),
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "scripts").glob("gtsim_*.py"))
        },
        cache_backend="native" if factory else "python",
        profiled=bool(profiler),
        extract_seconds=extracted - start,
        validate_seconds=validated - extracted,
        simulate_seconds=finished - validated,
        total_seconds=finished - start,
        cpu_extract_seconds=cpu_extracted - cpu_start,
        cpu_validate_seconds=cpu_validated - cpu_extracted,
        cpu_simulate_seconds=cpu_finished - cpu_validated,
        peak_rss_bytes=peak_rss(),
        summary=summary,
        aggregation=doc.get("analysis", {}).get("register_chain_aggregation"),
        sample_cache=doc.get("analysis", {}).get("register_sample_cache"),
        result=result,
        executable_sha256=digest(executable),
        trace_events=trace_count,
        trace_sha256=trace_hash.hexdigest() if args.trace_hash else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.case, args.scope, "CTA", sim.completed_ctas, "seconds", report["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
