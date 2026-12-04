#!/usr/bin/env python3
"""Run regions from a dual-stage tile bundle, PPU device TIR, or explicit program."""

import argparse
import hashlib
import json
import gzip
from pathlib import Path
import sys
import subprocess
import tempfile
import shutil
from time import perf_counter

from gtsim_perf import peak_rss
from gtsim_region_model import Program, Profile, default_profile
from gtsim_region_runtime import Simulator

LIMITATIONS = [
    "Pure-compute streams pool steady service after the first chunk; cache streams retain bounded chunk DAGs.",
    "FU sharing uses max-min isolated-speed fairness; cached traffic uses equal CE/direction NoC service.",
    "Admission charges effective-byte credits at visited cache levels only, not decoded hardware request counts.",
    "No cache-line rounding or MSHR merging; concurrent misses may fetch the same bytes independently.",
    "Automatic extraction retains conservative boundaries when streaming or periodic layouts cannot be proved.",
    "Static allocation budgets are conservative; compiler spills and exact physical register liveness are not inferred.",
    "Phase boundaries are CTA-wide completion barriers; only semantic/conservative windows limit iteration admission.",
    "Software batches drain all dependency-ready work at the same time; live state scales with actual concurrency.",
    "No hardware accuracy claim; stream fill/drain, recurrence and reduction assumptions require calibration.",
]


def parse_unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key}")
        obj[key] = value
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--arch", choices=["ppu15"], default="ppu15")
    parser.add_argument(
        "--model",
        choices=["basic", "legacy"],
        default="basic",
        help="basic: ISSUE 13 four-parameter exploration; legacy: historical region model",
    )
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--cache-library",
        type=Path,
        help="native interval-cache library (installed sibling is auto-discovered)",
    )
    parser.add_argument(
        "--python-cache", action="store_true", help="force the independent Python reference cache"
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="stream region events/service intervals as JSONL")
    parser.add_argument(
        "--trace-cta", type=int, action="append", help="restrict trace to these CTA IDs; repeatable"
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--emit-region", type=Path, help="save the analyzed region artifact")
    parser.add_argument("--inputs", type=Path, help="integer bindings for device TIR")
    parser.add_argument("--kernel", help="device PrimFunc selection")
    parser.add_argument("--fallback", choices=("error", "report", "fine"), default="error")
    parser.add_argument(
        "--sim", type=Path, help="native gtsim_ir executable for explicit whole-case fine fallback"
    )
    parser.add_argument("--progress", type=Path, help="periodic host progress for a full-grid run")
    args = parser.parse_args()
    if args.cache_library and args.python_cache:
        parser.error("choose --cache-library or --python-cache")
    start = perf_counter()
    report = None
    profile_path = args.profile or default_profile()
    from gtsim_region_native import cache_factory, installed_library

    library = None if args.python_cache else args.cache_library or installed_library()
    paths = [args.input.resolve(), profile_path.resolve(), args.report.resolve()]
    if args.trace:
        paths.append(args.trace.resolve())
    if args.emit_region:
        paths.append(args.emit_region.resolve())
    if args.inputs:
        paths.append(args.inputs.resolve())
    if args.progress:
        paths.append(args.progress.resolve())
    if library:
        paths.append(library.resolve())
    if len(set(paths)) != len(paths):
        parser.error("input, profile, report and trace must be distinct paths")
    try:
        raw = args.input.read_bytes()
        inputs_raw = args.inputs.read_bytes() if args.inputs else None
        provenance = dict(
            input_sha256=hashlib.sha256(raw).hexdigest(),
            kernel=args.kernel,
            inputs_sha256=hashlib.sha256(inputs_raw).hexdigest() if inputs_raw is not None else None,
        )
        document = json.loads(
            gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw, object_pairs_hook=parse_unique
        )
        profile = Profile(profile_path, model=args.model)
        factory = cache_factory(library) if library else None
        bundled = document.get("schema") == "gtsim.tile.bundle.v1"
        automatic = "nodes" in document or bundled
        try:
            if bundled:
                from gtsim_region_tile import compile_bundle

                inputs = json.loads(inputs_raw) if inputs_raw is not None else None
                document = compile_bundle(document, profile, inputs, args.kernel)
            elif automatic:
                from gtsim_region_tir import compile_tir

                inputs = json.loads(inputs_raw) if inputs_raw is not None else None
                document = compile_tir(document, profile, inputs, args.kernel)
            program = Program(document, profile)
            program.summary()
        except (ValueError, KeyError, TypeError) as error:
            if not automatic:
                raise
            report = dict(
                schema="gtsim.region.report.v2",
                status="unsupported",
                mode="none",
                fallback_reason=str(error),
                **provenance,
                profile_sha256=profile.sha256,
                host=dict(analyze_seconds=perf_counter() - start, peak_rss_bytes=peak_rss()),
            )
            if args.fallback == "fine" and not args.validate_only:
                if bundled:
                    raise ValueError(
                        "tile bundle cannot silently fall back to a device/warp model; inspect the reported mapping/semantic error"
                    )
                if not args.sim:
                    raise ValueError("--fallback fine requires --sim; no implicit expensive native run")
                fine_report = args.report.with_name(args.report.stem + ".fine.json")
                command = [
                    sys.executable,
                    str(Path(__file__).with_name("gtsim_tilelang.py")),
                    str(args.input),
                    "--sim",
                    str(args.sim),
                    "--report",
                    str(fine_report),
                ]
                generated_paths = [fine_report.resolve()]
                if args.inputs:
                    command.extend(["--inputs", str(args.inputs)])
                if args.kernel:
                    command.extend(["--kernel", args.kernel])
                if args.trace:
                    fine_trace = args.trace.with_suffix(".fine.tsv")
                    generated_paths.append(fine_trace.resolve())
                    command.extend(["--timeline", str(fine_trace)])
                    if args.trace_cta is not None:
                        command.extend(["--timeline-blocks", ",".join(map(str, args.trace_cta))])
                    report["fine_trace"] = str(fine_trace)
                if len(set(paths + generated_paths)) != len(paths + generated_paths):
                    raise ValueError("fine fallback outputs must be distinct from all other paths")
                # The native adaptor accepts a configuration root, not a single
                # profile. Copy exactly the selected profile into an isolated root.
                with tempfile.TemporaryDirectory(prefix="gtsim-region-profile-") as temp:
                    config = Path(temp) / "ppu15"
                    config.mkdir()
                    shutil.copyfile(profile_path, config / "device.cfg")
                    completed = subprocess.run(command + ["--config-dir", temp])
                report.update(
                    status="fine_completed" if completed.returncode == 0 else "fine_failed",
                    mode="fine",
                    fine_report=str(fine_report),
                )
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 0 if args.fallback == "report" or report["status"] == "fine_completed" else 2
        if args.emit_region:
            args.emit_region.parent.mkdir(parents=True, exist_ok=True)
            args.emit_region.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        if args.trace_cta and (not args.trace or any(c < 0 or c >= program.ctas for c in args.trace_cta)):
            raise ValueError("--trace-cta requires --trace and valid CTA IDs")
        loaded = perf_counter()
        report = dict(
            schema="gtsim.region.report.v2",
            **provenance,
            profile_sha256=profile.sha256,
            mode="region",
            memory_model=document["memory_model"],
            frontend="tile-bundle" if bundled else "device-tir" if automatic else "explicit",
            analysis=document.get("analysis"),
            provenance=document["provenance"],
            input_assumptions=document["assumptions"],
            assumptions=(
                [a for a in document["assumptions"] if not a.startswith("Request credits")]
                + ["ISSUE 13: no request credits; fixed compute/synchronization costs disabled."]
                if profile.basic
                else document["assumptions"]
            ),
            limitations=(
                [item for item in LIMITATIONS if not item.startswith("Admission charges")]
                + ["ISSUE 13: unlimited request/command slots; no compute or synchronization tails."]
                if profile.basic
                else LIMITATIONS
            ),
            effective_parameters=profile.effective_parameters() if profile.basic else None,
            accounting=program.summary(),
            trace_ctas=args.trace_cta if args.trace_cta is not None else "all" if args.trace else [],
            cache_backend="native" if factory else "python",
            cache_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest() if library else None,
        )
        report["implementation_sha256"] = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                "gtsim_region.py",
                "gtsim_region_aggregate.py",
                "gtsim_region_samples.py",
                "gtsim_region_model.py",
                "gtsim_region_parameters.py",
                "gtsim_region_runtime.py",
                "gtsim_region_frontier.py",
                "gtsim_region_memory.py",
                "gtsim_region_tir.py",
                "gtsim_region_tile.py",
                "gtsim_reduction_groups.py",
                "gtsim_tile_bundle.py",
                "gtsim_tile_export.py",
                "gtsim_region_pipeline.py",
                "gtsim_region_family.py",
                "gtsim_region_events.py",
                "gtsim_region_native.py",
                "gtsim_region_admission.py",
                "gtsim_tilelang.py",
                "gtsim_scalar.py",
                "gtsim_ranges.py",
                "gtsim_templates.py",
                "gtsim_perf.py",
            )
        }
        if bundled:
            report["limitations"] = [
                item for item in report["limitations"] if not item.startswith("Static allocation budgets")
            ] + [
                document["analysis"]
                .get("implementation", {})
                .get(
                    "register_source",
                    "Each specialized tile bundle variant uses compiler local-array register estimates; scalar liveness/spills are not inferred.",
                )
            ]
        if document["memory_model"] == "explicit-service":
            report["limitations"] = [
                *report["limitations"],
                "This explicit-service input does not exercise the cache/NoC/atomic backend.",
            ]
        trace_file = None
        try:
            if args.trace and not args.validate_only:
                args.trace.parent.mkdir(parents=True, exist_ok=True)
                trace_file = args.trace.open("w", encoding="utf-8")

            def trace(event):
                trace_file.write(json.dumps(event, separators=(",", ":")) + "\n")

            last_progress = [0.0]

            def progress(completed, cycles, events):
                now = perf_counter()
                if args.progress and (now - last_progress[0] >= 2 or completed == program.ctas):
                    args.progress.parent.mkdir(parents=True, exist_ok=True)
                    args.progress.write_text(
                        json.dumps(
                            dict(
                                completed_ctas=completed,
                                total_ctas=program.ctas,
                                cycles=cycles,
                                events=events,
                                host_seconds=now - loaded,
                                peak_rss_bytes=peak_rss(),
                            )
                        ),
                        encoding="utf-8",
                    )
                    last_progress[0] = now

            if not args.validate_only:
                report.update(
                    Simulator(
                        program,
                        trace if trace_file else None,
                        args.trace_cta,
                        progress,
                        cache_factory=factory,
                    ).run()
                )
        finally:
            if trace_file:
                trace_file.close()
        report["host"] = dict(
            load_validate_seconds=loaded - start,
            simulate_output_seconds=perf_counter() - loaded,
            peak_rss_bytes=peak_rss(),
            input_bytes=len(raw),
        )
        report["status"] = "validated" if args.validate_only else "simulated"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: report[k] for k in ("status", "accounting", "host")}, indent=2))
        if not args.validate_only:
            print(
                f"Region model: {report['cycles']:.6f} cycles ({report['microseconds']:.6f} us); uncalibrated"
            )
        return 0
    except (ValueError, KeyError, TypeError, OSError) as error:
        failure = dict(report or {}, status="failed", diagnostic=str(error))
        for key in ("cycles", "microseconds", "compute_cycles", "drain_cycles"):
            failure.pop(key, None)
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass  # Preserve the original diagnostic when the output itself fails.
        print(f"region input/model error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
