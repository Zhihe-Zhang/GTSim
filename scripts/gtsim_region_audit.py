#!/usr/bin/env python3
"""Audit whole-case region coverage and optionally compare bounded native runs.

Every subprocess uses the selected profile and original full launch. The native
comparison uses the same explicit CTA register budget; it is not hardware truth.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil

from gtsim_region_model import default_profile


def run_bounded(command, timeout):
    try:
        return subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(command, 124, "", "whole-launch audit exceeded wall time limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--case-root", type=Path, help="directory containing archived case.json manifests")
    parser.add_argument(
        "--passed-only", action="store_true", help="audit kernels with archived successful fine runs"
    )
    parser.add_argument(
        "--timeout", type=float, default=None, help="per-kernel validation/run wall time limit in seconds"
    )
    parser.add_argument("--profile", type=Path, default=default_profile())
    parser.add_argument("--cache-library", type=Path, help="native interval-cache library for region runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-ctas",
        type=int,
        default=0,
        help="simulate supported cases up to this full-grid size; 0 validates only",
    )
    parser.add_argument(
        "--fine-sim", type=Path, help="also run the native oracle for the bounded simulated cases"
    )
    args = parser.parse_args()
    if args.max_ctas < 0 or (args.fine_sim and not args.max_ctas):
        parser.error("native comparisons require a positive --max-ctas")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")
    entries = [dict(id=p.stem, tir=p, kernel=None, inputs=None) for p in args.inputs]
    if args.case_root:
        for manifest in sorted(args.case_root.rglob("case.json")):
            case = json.loads(manifest.read_text(encoding="utf-8"))
            for index, kernel in enumerate(case.get("kernels", [])):
                if args.passed_only and kernel.get("status") != "passed":
                    continue
                if kernel.get("tir"):
                    entries.append(
                        dict(
                            id=case.get("id", manifest.parent.name) + ":" + str(index),
                            tir=manifest.parent / kernel["tir"],
                            kernel=kernel.get("kernel"),
                            inputs=(
                                manifest.parent / kernel["inputs_file"] if kernel.get("inputs_file") else None
                            ),
                        )
                    )
    if not entries:
        parser.error("no TIR inputs found")
    protected = {args.profile.resolve()}
    if args.cache_library:
        protected.add(args.cache_library.resolve())
    protected.update(p.resolve() for e in entries for p in (e["tir"], e["inputs"]) if p)
    if args.output.resolve() in protected:
        parser.error("output must not overwrite an input/profile")
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gtsim-region-audit-") as temp:
        temp = Path(temp)
        config = temp / "config" / "ppu15"
        config.mkdir(parents=True)
        shutil.copyfile(args.profile, config / "device.cfg")
        for index, entry in enumerate(entries):
            report = temp / f"region-{index}.json"
            artifact = temp / f"region-{index}.input.json"
            command = [
                sys.executable,
                str(Path(__file__).with_name("gtsim_region.py")),
                str(entry["tir"]),
                "--profile",
                str(args.profile),
                "--report",
                str(report),
                "--emit-region",
                str(artifact),
                "--fallback",
                "report",
            ]
            if args.cache_library:
                command.extend(["--cache-library", str(args.cache_library)])
            for flag, value in (("--inputs", entry["inputs"]), ("--kernel", entry["kernel"])):
                if value is not None:
                    command.extend([flag, str(value)])
            completed = run_bounded(command + ["--validate-only"], args.timeout)
            if completed.returncode == 124:
                results.append(
                    dict(
                        id=entry["id"],
                        returncode=124,
                        region=dict(
                            status="timeout", diagnostic="whole-launch validation exceeded audit time limit"
                        ),
                    )
                )
                print(entry["id"], "timeout", flush=True)
                continue
            record = dict(id=entry["id"], tir=str(entry["tir"].resolve()), returncode=completed.returncode)
            summary = (
                json.loads(report.read_text())
                if report.exists()
                else dict(status="failed", diagnostic=completed.stderr)
            )
            if summary.get("status") == "validated" and 0 < summary["accounting"]["ctas"] <= args.max_ctas:
                completed = run_bounded(command, args.timeout)
                summary = (
                    json.loads(report.read_text())
                    if completed.returncode == 0
                    else dict(
                        status="timeout" if completed.returncode == 124 else "failed",
                        diagnostic=completed.stderr,
                    )
                )
                record["returncode"] = completed.returncode
                if summary.get("status") == "simulated" and args.fine_sim:
                    native_report = temp / f"fine-{index}.json"
                    # Match the residency charge, including the agreed cap for
                    # a static TIR estimate; explicit native budgets must fit.
                    budget = summary["accounting"]["register_budget"]["charged_bytes"]
                    native = [
                        sys.executable,
                        str(Path(__file__).with_name("gtsim_tilelang.py")),
                        str(entry["tir"]),
                        "--sim",
                        str(args.fine_sim),
                        "--config-dir",
                        str(config.parent),
                        "--register-bytes-per-block",
                        str(budget),
                        "--report",
                        str(native_report),
                        "--stats",
                    ]
                    for flag, value in (("--inputs", entry["inputs"]), ("--kernel", entry["kernel"])):
                        if value is not None:
                            native.extend([flag, str(value)])
                    run = run_bounded(native, args.timeout)
                    fine = (
                        json.loads(native_report.read_text())
                        if native_report.exists()
                        else dict(diagnostic=run.stderr)
                    )
                    record["fine"] = fine
                    record["fine_returncode"] = run.returncode
                    record["comparison_register_bytes_per_cta"] = budget
                    if run.returncode == 0 and fine.get("total_cycles"):
                        record["region_vs_fine_percent"] = (
                            summary["cycles"] / fine["total_cycles"] - 1
                        ) * 100
            record["region"] = summary
            results.append(record)
            print(entry["id"], summary.get("status"), summary.get("fallback_reason", ""), flush=True)
    supported = sum(r["region"].get("status") in ("validated", "simulated") for r in results)
    output = dict(
        schema="gtsim.region.audit.v1",
        total=len(results),
        passed_only=args.passed_only,
        supported=supported,
        unsupported=sum(r["region"].get("status") == "unsupported" for r in results),
        supported_fraction=supported / len(results),
        max_simulated_ctas=args.max_ctas,
        profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        results=results,
        hardware_accuracy=None,
        notes=[
            "Same selected profile for every case; archived sensitivity profiles are not silently reused.",
            "Native timing is a model comparison, not hardware ground truth.",
            "Every simulation uses the complete original grid; large cases are validation-only.",
            "No DAG artifact cache is used; each case is an isolated subprocess.",
        ],
    )
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return int(any(r["returncode"] != 0 or r.get("fine_returncode", 0) != 0 for r in results))


if __name__ == "__main__":
    sys.exit(main())
