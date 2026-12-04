"""Replay the four frozen Sinkhorn graphs using only the archived engine."""

import argparse
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
import sys


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive / "engine/scripts"))
    from gtsim_region_model import Profile, Program
    from gtsim_region_native import cache_factory
    from gtsim_region_runtime import Simulator

    profile = Profile(args.archive / "profile/device.cfg", model="basic")
    folder = args.archive / "runs/sinkhorn_t256"
    library = args.archive / "engine/scripts/gtsim_region_cache.so"
    records = []
    for mode in ("baseline", "async", "pack16", "async+pack16"):
        directory = folder / "candidates" / mode
        path = folder / "base.region.json.gz" if mode == "baseline" else directory / "program.region.json.gz"
        # pack16 is identical to pack4 in this frozen campaign.
        if mode == "pack16":
            directory = folder / "candidates/pack4"
            path = directory / "program.region.json.gz"
        program = Program(read(path), profile)
        old = read(directory / "report.json")
        fresh = Simulator(program, cache_factory=cache_factory(library)).run()
        assert isclose(fresh["microseconds"], old["microseconds"], rel_tol=1e-10)
        assert fresh["memory_stats"] == old["memory_stats"]
        records.append(
            dict(
                mode=mode,
                historical_microseconds=old["microseconds"],
                replay_microseconds=fresh["microseconds"],
                shfl_cycles_per_cta=program.summary()["physical_service_cycles"]["cu:SHFL"] / program.ctas,
                input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                historical_receipt=str(directory / "report.json"),
                report=fresh,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                status="passed",
                profile_sha256=profile.sha256,
                engine="frozen ee1e9be archive",
                results=records,
            ),
            indent=2,
        )
    )
    print([(r["mode"], r["replay_microseconds"], r["shfl_cycles_per_cta"]) for r in records])


if __name__ == "__main__":
    main()
