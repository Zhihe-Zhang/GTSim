"""Recompile archived domain partitions in parallel; never reuse old leaf code.

Writes complete gzip files atomically so an ongoing replay can consume them.
Each seed is the exact same bundle/inputs/grid; every leaf is revalidated.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True).encode()
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    temporary.replace(path)


def initialize(scripts):
    sys.path.insert(0, scripts)


@lru_cache(maxsize=1)
def compiler(manifest_path, profile_path):
    from gtsim_region_model import Profile
    from gtsim_region_tile import BundleCompiler

    doc = read(manifest_path)["document"]
    profile = Profile(profile_path, model="basic")
    return BundleCompiler(doc["source"], profile, doc["inputs"], doc["kernel"]), profile


def work(job):
    from gtsim_region_model import Program
    from gtsim_region_tir import SpecializationRequired

    manifest, profile, bounds, destination = job
    destination = Path(destination)
    if destination.exists():
        read(destination)  # Reject truncated/partial files, never silently reuse them.
        return dict(path=str(destination), status="already_prepared")
    compiled, hardware = compiler(manifest, profile)
    domain = {a: (lo, hi - lo) for a, (lo, hi) in enumerate(bounds)}
    try:
        raw = compiled.compile(domain)
    except SpecializationRequired as error:
        if any(a < 3 and bounds[a][1] - bounds[a][0] > 1 for a in error.axes):
            raise
        raw = compiled.compile(domain, True)
    Program(raw, hardware).summary()
    save(destination, raw)
    return dict(
        path=str(destination),
        status="recompiled",
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    )


def domains(tree, bounds):
    if "axis" not in tree:
        assert tree.get("leaf") is True
        yield bounds
        return
    axis, middle = tree["axis"], tree["middle"]
    assert type(axis) is int and 0 <= axis < 3
    lo, hi = bounds[axis]
    assert lo < middle < hi and set(tree["children"]) == {"0", "1"}
    for side, interval in enumerate(((lo, middle), (middle, hi))):
        child = list(bounds)
        child[axis] = interval
        yield from domains(tree["children"][str(side)], tuple(child))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scripts", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--only-mode")
    parser.add_argument("--report-prefix", default="domain-preparation")
    args = parser.parse_args()
    # Existing files were produced by this same core; helper-only changes do
    # not authorize reusing leaves from a different adaptor/model revision.
    provenance = read(args.output / "provenance.json")
    for name in ("gtsim_region_tile.py", "gtsim_region_model.py", "gtsim_reduction_groups.py"):
        assert hashlib.sha256((args.scripts / name).read_bytes()).hexdigest() == provenance["scripts"][name]
    manifests = list((args.archive / "runs").glob("*/prepared-family/manifest.json"))
    manifests += list((args.archive / "source-runs").glob("*/*/prepared-family/manifest.json"))
    jobs, seeds = [], []
    for path in manifests:
        seed = read(path)
        relative = path.relative_to(args.archive).parts
        name, mode = relative[1], "baseline" if relative[0] == "runs" else relative[2]
        if args.only_mode and mode != args.only_mode:
            continue
        doc = seed["document"]
        source = args.archive / ("inputs" if mode == "baseline" else "source-runs") / name
        if mode != "baseline":
            source /= mode
        bundle = read(source / ("bundle.json.gz" if mode == "baseline" else "bundle.json"))
        assert doc["source"] == bundle and doc["inputs"] == read(source / "tile_inputs.json")
        leaves = list(domains(seed["tree"], tuple((0, n) for n in doc["grid"])))
        seeds.append(
            dict(
                case=name,
                mode=mode,
                leaves=len(leaves),
                seed_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        for bounds in leaves:
            filename = "-".join(f"{lo}_{hi}" for lo, hi in bounds) + ".json.gz"
            target = args.output / "runs" / name / mode / "leaves" / filename
            if not target.exists():
                jobs.append((str(path), str(args.archive / "profile/device.cfg"), bounds, str(target)))
    save(args.output / (args.report_prefix + "-plan.json"), dict(tasks=len(jobs), seeds=seeds))
    records = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize, initargs=(str(args.scripts),)
    ) as pool:
        futures = {pool.submit(work, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                records.append(future.result())
            except Exception as error:
                records.append(dict(path=job[-1], status="failed", error=repr(error)))
            if len(records) % 32 == 0:
                save(args.output / (args.report_prefix + ".json"), dict(expected=len(jobs), records=records))
                print(len(records), "/", len(jobs), flush=True)
    save(args.output / (args.report_prefix + ".json"), dict(expected=len(jobs), records=records))
    if any(r["status"] == "failed" for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
