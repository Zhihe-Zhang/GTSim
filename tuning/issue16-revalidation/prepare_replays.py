"""Run independent prepared candidates concurrently, with exact input signatures.

The coordinator rechecks each signature before consuming the receipt, then
performs a separate cold-cache winner replay. No old timing is relabeled.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import sys
import time


def initialize(scripts):
    sys.path.insert(0, scripts)


def replay(job):
    archive, output, name, mode, origin = Path(job[0]), Path(job[1]), *job[2:]
    from revalidate_issue16 import (
        read,
        save,
        Profile,
        Program,
        PreparedFamily,
        OrderedLaunch,
        compile_bundle,
        seeded_tree,
        module,
        prepared_signature,
        Simulator,
        cache_factory,
    )

    profile = Profile(archive / "profile/device.cfg", model="basic")
    folder = output / "runs" / name
    target = folder / mode
    if origin == "source":
        source = archive / "source-runs" / name / mode
        assert read(source / "numeric.json")["numeric_status"] == "passed"
        raw_path = target / "program.region.json.gz"
        if raw_path.exists():
            raw = read(raw_path)
        else:
            raw = compile_bundle(read(source / "bundle.json"), profile, read(source / "tile_inputs.json"))
            save(raw_path, raw)
        leaves = target / "leaves"
        order = read(source / "schedule.json")["order"] if (source / "schedule.json").exists() else None
        seed = source / "prepared-family/manifest.json"
    else:
        raw = read(folder / "baseline/program.region.json.gz")
        leaves = folder / "baseline/leaves"
        seed = archive / "runs" / name / "prepared-family/manifest.json"
        order = (
            read(archive / "runs" / name / "candidates/prior_best/schedule.json")["order"]
            if mode == "prior_best"
            else None
        )
    transform = None
    if origin != "source" and mode not in ("baseline", "prior_best"):
        transforms = module(archive / "transforms.py")
        action = "both" if mode == "both-r2" else mode
        transform = lambda doc: transforms.transform(doc, action)[0]
    if raw["schema"].endswith("family.v1"):
        program = PreparedFamily(raw, profile, leaves, transform, seeded_tree(seed, raw))
    else:
        program = Program(transform(raw) if transform else raw, profile)
    signature = prepared_signature(program, order)
    destination = target / "prepared-replay.json"
    if destination.exists() and read(destination).get("prepared_execution_sha256") == signature:
        return dict(case=name, mode=mode, status="already_replayed")
    selected = OrderedLaunch(program, order) if order else program
    library = archive / "engine/scripts/gtsim_region_cache.so"
    started = time.monotonic()
    receipt = Simulator(selected, cache_factory=cache_factory(library)).run()
    receipt.update(
        prepared_execution_sha256=signature,
        profile_sha256=profile.sha256,
        cold_cache=True,
        cache_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        wall_seconds=time.monotonic() - started,
        launch_overhead=False,
        candidate_origin=origin,
        prepared_replay=True,
    )
    save(destination, receipt)
    return dict(case=name, mode=mode, status="replayed", microseconds=receipt["microseconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scripts", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    initialize(str(args.scripts))
    from revalidate_issue16 import read, save, packing_review

    old_provenance = read(args.output / "provenance.json")
    for name in ("gtsim_region_tile.py", "gtsim_region_model.py", "gtsim_reduction_groups.py"):
        assert (
            hashlib.sha256((args.scripts / name).read_bytes()).hexdigest() == old_provenance["scripts"][name]
        )
    jobs = []
    for case in read(args.archive / "report.json")["rows"]:
        name = case["name"]
        if (args.output / "runs" / name / "result.json").exists():
            continue
        seen = set()
        for variant in case["variants"]:
            mode, origin = variant["mode"], variant["origin"]
            if (mode, origin) in seen:
                continue
            seen.add((mode, origin))
            if variant["status"] not in ("simulated", "identical_schedule"):
                continue
            if origin == "DSL" and not packing_review(mode)["eligible"]:
                continue
            jobs.append((str(args.archive), str(args.output), name, mode, origin))
    save(args.output / "parallel-replay-plan.json", dict(jobs=jobs))
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize, initargs=(str(args.scripts),)
    ) as pool:
        futures = {pool.submit(replay, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = dict(case=job[2], mode=job[3], status="failed", error=repr(error))
            results.append(result)
            save(args.output / "parallel-replays.json", dict(expected=len(jobs), results=results))
            print(result, flush=True)
    if any(r["status"] == "failed" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
