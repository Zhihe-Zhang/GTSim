"""Collect compact replay evidence and independently verify reused cost rules."""

import argparse
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
import shutil
import sys


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, indent=2).encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scripts", type=Path, required=True)
    parser.add_argument("--postcheck", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.scripts))
    sys.path.insert(0, str(args.postcheck))
    from revalidate_issue16 import Profile, cost_equivalence, fingerprint, execution_document

    profile = Profile(args.archive / "profile/device.cfg", model="basic")
    summary = read(args.source / "summary.json")
    assert len(summary["results"]) == summary["expected"] == 49
    assert all(r["status"] == "complete" for r in summary["results"])
    domains = read(args.source / "domain-preparation.json")
    assert len(domains["records"]) == domains["expected"]
    assert not any(r["status"] == "failed" for r in domains["records"])
    coverage, costs, evidence, comparisons = [], [], [], []
    for result in summary["results"]:
        name = result["name"]
        final = args.source / "runs" / name
        source = Path(result.get("reused_from", final))
        output = args.output / "runs" / name
        for filename in ("result.json", "recheck.json"):
            copy(final / filename, output / filename)
        assert isclose(read(final / "recheck.json")["microseconds"], result["best_us"], rel_tol=1e-10)
        entries = []
        for variant in result["variants"]:
            if variant["status"] != "simulated":
                continue
            mode = variant["mode"]
            report_path = source / mode / "report.json"
            receipt = read(report_path)
            copy(report_path, output / mode / "report.json")
            raw_path = source / mode / "program.region.json.gz"
            # CTA-order candidates use the already compiled baseline graph.
            if not raw_path.exists() and variant["origin"] == "cta_order":
                raw_path = source / "baseline/program.region.json.gz"
            if raw_path.exists():
                program_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
                leaf_folder = raw_path.parent / "leaves"
                leaves = {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in leaf_folder.glob("*.json.gz")
                }
                evidence.append(
                    dict(
                        case=name,
                        mode=mode,
                        program_sha256=program_hash,
                        leaf_sha256=leaves,
                        program_path=str(raw_path),
                    )
                )
            if mode == "baseline" or variant["origin"] == "source":
                entry = dict(
                    mode=mode,
                    status="passed",
                    accounting=receipt["accounting"],
                    basis="full-grid domain compilation and Program validation before replay",
                )
                if variant["origin"] == "source":
                    original = args.archive / "source-runs" / name / mode
                    assert read(original / "numeric.json")["numeric_status"] == "passed"
                    for filename in ("numeric.json", "source-proof.json", "schedule.json"):
                        if (original / filename).exists():
                            copy(original / filename, output / mode / filename)
                    bundle = read(original / "bundle.json")
                else:
                    bundle = read(args.archive / "inputs" / name / "bundle.json.gz")
                entry["bundle_sha256"] = bundle["bundle_sha256"]
                graph = read(raw_path)
                if graph["schema"].endswith("family.v1"):
                    first_leaf = sorted(raw_path.parent.glob("leaves/*.json.gz"))[0]
                    graph = read(first_leaf)
                    domain = first_leaf.name
                else:
                    domain = "whole parameterized grid"
                groups = graph.get("analysis", {}).get("reduction_execution_groups", [])
                mapping_path = output / mode / "reduction-mapping.json.gz"
                save(mapping_path, dict(scope="All extracted groups in one representative domain; timing/accounting covers every domain",
                                        domain=domain, groups=groups))
                entry["reduction_mapping"] = str(mapping_path.relative_to(args.output))
                entry["shfl_service_cycles"] = receipt["accounting"]["physical_service_cycles"].get("cu:SHFL", 0)
                entries.append(entry)
            if "historical_receipt" in receipt:
                frozen = Path(receipt["historical_receipt"]).parent
                raw = (
                    args.archive / "runs" / name / "base.region.json.gz"
                    if mode in ("baseline", "prior_best")
                    else frozen / "program.region.json.gz"
                )
                document = read(raw)
                assert (
                    fingerprint(execution_document(document))
                    == receipt["execution_equivalence"]["execution_sha256"]
                )
                proof = cost_equivalence(args.archive, document, profile)
                assert proof is not None, f"{name}/{mode}: per-operation cost/tail/dependency mismatch"
                costs.append(dict(case=name, mode=mode, **proof))
        coverage.append(dict(name=name, status="complete", variants=entries))
        baseline = next(e for e in entries if e["mode"] == "baseline")
        comparisons.extend(dict(case=name, mode=e["mode"], baseline=baseline, candidate=e)
                           for e in entries if e["mode"] != "baseline")
    for filename in (
        "summary.json",
        "provenance.json",
        "historical-replay.json",
        "domain-preparation.json",
        "domain-preparation-plan.json",
    ):
        copy(args.source / filename, args.output / filename)
    for filename in (
        "source-domain-preparation.json",
        "source-domain-preparation-plan.json",
        "parallel-replays.json",
        "parallel-replay-plan.json",
    ):
        if (args.source / filename).exists():
            copy(args.source / filename, args.output / filename)
    copy(args.archive / "profile/device.cfg", args.output / "profile/device.cfg")
    for path in (args.source / "provenance-history").glob("*.json"):
        copy(path, args.output / "provenance-history" / path.name)
    copy(args.postcheck / "revalidate_issue16.py", args.output / "postcheck-overrides/revalidate_issue16.py")
    for filename in (
        "gtsim_region_tile.py",
        "gtsim_region_model.py",
        "gtsim_reduction_groups.py",
        "revalidate_issue16.py",
    ):
        copy(args.scripts / filename, args.output / "executed-overrides" / filename)
    save(args.output / "compile-audit.json", dict(expected=49, results=coverage))
    save(args.output / "execution-artifacts.json", evidence)
    save(args.output / "source-grouping-comparisons.json", comparisons)
    save(
        args.output / "cost-equivalence.json",
        dict(
            status="passed",
            checked=len(costs),
            records=costs,
            postcheck_sha256=hashlib.sha256(
                (args.postcheck / "revalidate_issue16.py").read_bytes()
            ).hexdigest(),
            scope="Outside operation cost rule: identical model AST. Each operation: identical service, tail, dependencies, memory and work.",
        ),
    )
    print(
        "Collected", len(coverage), "cases;", len(costs), "frozen receipts checked at operation granularity"
    )


if __name__ == "__main__":
    main()
