"""Replay a frozen campaign with current execution grouping; keep old receipts intact.

pack candidates without newly compiled execution mapping are explicitly excluded.
Source variants use their own bundle, integer inputs and existing numeric proof.
"""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import gzip
import hashlib
import importlib.util
import json
from math import isclose
from pathlib import Path
import os
import sys
import time
import traceback

from gtsim_region_model import Profile, Program, operation
from gtsim_region_tile import BundleCompiler, compile_bundle
from gtsim_region_tir import SpecializationRequired
from gtsim_region_family import ProgramFamily
from gtsim_region_runtime import Simulator
from gtsim_region_native import cache_factory


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, indent=2).encode()
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def module(path):
    spec = importlib.util.spec_from_file_location("issue16_historical_transforms", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def packing_review(mode):
    if any(step.startswith("pack") for step in mode.split("+")):
        return dict(
            status="unverified_execution_mapping",
            eligible=False,
            reason="Independence does not prove common instruction/rounding domains; requires a new compiled layout, not elements multiplication.",
        )
    return dict(status="eligible_for_replay", eligible=True)


def execution_document(raw):
    return {k: v for k, v in raw.items() if k not in ("analysis", "provenance", "assumptions")}


def prepared_signature(program, order):
    """Full graph, domain, launch order and cost identity for a prepared replay."""
    leaves = (
        [(None, fingerprint(execution_document(program.document)))]
        if not isinstance(program, ProgramFamily)
        else [(bounds, fingerprint(execution_document(p.document))) for p, bounds in program.leaves()]
    )
    names = (
        "gtsim_region_model",
        "gtsim_region_runtime",
        "gtsim_region_native",
        "gtsim_region_memory",
        "gtsim_region_events",
        "gtsim_region_frontier",
        "gtsim_region_pipeline",
        "gtsim_region_family",
        "gtsim_region_admission",
        "gtsim_region_parameters",
        "gtsim_region_tile",
        "gtsim_region_tir",
        "gtsim_region_aggregate",
        "gtsim_region_samples",
        "gtsim_reduction_groups",
        "gtsim_tile_bundle",
        "gtsim_tilelang",
        "gtsim_scalar",
        "gtsim_templates",
        "gtsim_ranges",
        "gtsim_perf",
        "gtsim_cache",
    )
    modules = {
        name: hashlib.sha256(Path(importlib.import_module(name).__file__).read_bytes()).hexdigest()
        for name in names
    }
    return fingerprint(
        dict(
            leaves=leaves,
            order=order or list(range(program.ctas)),
            profile=program.profile.sha256,
            accounting=program.summary(),
            modules=modules,
        )
    )


@lru_cache(maxsize=4)
def frozen_cost_model(path):
    """Permit a cost-rule update only; other model semantics must be identical."""
    current = Path(sys.modules["gtsim_region_model"].__file__)
    trees = []
    for source in (current, Path(path)):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if not isinstance(n, ast.FunctionDef) or n.name != "operation"]
        trees.append(ast.dump(tree))
    if trees[0] != trees[1]:
        return None
    spec = importlib.util.spec_from_file_location("issue16_frozen_cost_model", path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = result
    spec.loader.exec_module(result)
    return result


def cost_equivalence(archive, document, profile):
    frozen = frozen_cost_model(str(archive / "engine/scripts/gtsim_region_model.py"))
    if frozen is None:
        return None
    records = []
    for template in document["templates"]:
        for raw in template["operations"]:
            old = asdict(frozen.operation(raw, profile))
            current = asdict(operation(raw, profile))
            if current != old:
                return None
            records.append(current)
    return dict(
        operations=len(records),
        normalized_operations_sha256=fingerprint(records),
        outside_cost_rule_identical=True,
    )


def identical_frozen_receipt(archive, name, mode, origin, program, order, library):
    """Exact graph/config/runtime equivalence only; never infer from equal totals."""
    if isinstance(program, ProgramFamily):
        return None
    directory = (
        archive / "source-runs" / name / mode
        if origin == "source"
        else archive / "runs" / name / "candidates" / mode
    )
    path = (
        archive / "runs" / name / "base.region.json.gz"
        if mode in ("baseline", "prior_best")
        else directory / "program.region.json.gz"
    )
    if not path.exists() or not (directory / "report.json").exists():
        return None
    old_raw = read(path)
    if execution_document(program.document) != execution_document(old_raw):
        return None
    frozen_order = (
        read(directory / "schedule.json").get("order") if (directory / "schedule.json").exists() else None
    )
    natural = list(range(program.ctas))
    if (order or natural) != (frozen_order or natural):
        return None
    receipt = read(directory / "report.json")
    cache_hash = hashlib.sha256(library.read_bytes()).hexdigest()
    if (
        receipt.get("profile_sha256") != program.profile.sha256
        or receipt.get("cache_library_sha256") != cache_hash
        or receipt.get("cold_cache") is not True
        or receipt.get("accounting") != program.summary()
    ):
        return None
    # The only changed runtime cost rule is vector rounding_groups. Identical
    # historical graphs have no such field, hence use the unchanged [elements]
    # default. Everything else executed by the simulator must be frozen code.
    if any("rounding_groups" in op for t in old_raw["templates"] for op in t["operations"]):
        return None
    costs = cost_equivalence(archive, old_raw, program.profile)
    if costs is None:
        return None
    hashes = {}
    allowed = {"gtsim_region_model", "gtsim_region_tile", "gtsim_reduction_groups"}
    for module_name, loaded in tuple(sys.modules.items()):
        if not module_name.startswith("gtsim_") or module_name in allowed:
            continue
        source = getattr(loaded, "__file__", None)
        if not source:
            continue
        source = Path(source)
        frozen = archive / "engine/scripts" / source.name
        if not frozen.exists() or source.read_bytes() != frozen.read_bytes():
            return None
        hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    return dict(
        receipt,
        wall_seconds=0.0,
        historical_receipt=str(directory / "report.json"),
        execution_equivalence=dict(
            execution_sha256=fingerprint(execution_document(old_raw)),
            runtime_sha256=hashes,
            accounting_sha256=fingerprint(program.summary()),
            cost_equivalence=costs,
        ),
    )


def verify_existing(job, previous):
    """Reuse a receipt only after final code reconstructs identical execution DSL.

    This supports a validation-only fix to IR occurrence handling while long
    independent replays finish. Different execution data requires a fresh run.
    """
    archive, out, name = Path(job[0]), Path(job[1]), job[2]
    previous = Path(previous) / "runs" / name
    if not (previous / "result.json").exists():
        return case_run(job)
    old = read(previous / "result.json")
    profile = Profile(archive / "profile/device.cfg", model="basic")
    proofs = []
    specs = [("baseline", archive / "inputs" / name, "bundle.json.gz")]
    specs += [
        (v["mode"], archive / "source-runs" / name / v["mode"], "bundle.json")
        for v in old["variants"]
        if v["status"] == "simulated" and v["origin"] == "source"
    ]
    try:
        for mode, source, bundle_name in specs:
            bundle, inputs = (
                read(source / bundle_name),
                read(source / "tile_inputs.json"),
            )
            compiler = BundleCompiler(bundle, profile, inputs)
            old_raw = read(previous / mode / "program.region.json.gz")
            if old_raw["schema"].endswith("family.v1"):
                paths = sorted((previous / mode / "leaves").glob("*.json.gz"))
                if not paths:
                    raise ValueError("missing materialized family leaves")
                for path in paths:
                    bounds = [
                        tuple(map(int, x.split("_"))) for x in path.name.removesuffix(".json.gz").split("-")
                    ]
                    domain = {a: (lo, hi - lo) for a, (lo, hi) in enumerate(bounds)}
                    try:
                        raw = compiler.compile(domain)
                    except SpecializationRequired:
                        raw = compiler.compile(domain, True)
                    frozen = read(path)
                    if execution_document(raw) != execution_document(frozen):
                        raise ValueError(f"{mode}/{path.name}: execution changed")
                    proofs.append(
                        dict(
                            mode=mode,
                            leaf=path.name,
                            execution_sha256=fingerprint(execution_document(raw)),
                        )
                    )
            else:
                raw = compile_bundle(bundle, profile, inputs)
                if execution_document(raw) != execution_document(old_raw):
                    raise ValueError(f"{mode}: execution changed")
                # In addition to structure, check rounding under the final model.
                summary = Program(raw, profile).summary()
                receipt = read(previous / mode / "report.json")
                if summary != receipt["accounting"]:
                    raise ValueError(f"{mode}: service accounting changed")
                proofs.append(
                    dict(
                        mode=mode,
                        execution_sha256=fingerprint(execution_document(raw)),
                        accounting_sha256=fingerprint(summary),
                    )
                )
        result = dict(
            old,
            reused_from=str(previous),
            execution_equivalence=proofs,
            verification="Recompiled final adaptor; identical execution graph and rounded resource demands.",
        )
        folder = out / "runs" / name
        # Preserve every prior receipt at its original path. Copy only the
        # baseline, winner and independent replay needed by the summary.
        for mode in dict.fromkeys(("baseline", old["mode"])):
            save(folder / mode / "report.json", read(previous / mode / "report.json"))
        save(folder / "recheck.json", read(previous / "recheck.json"))
        save(folder / "result.json", result)
        return result
    except Exception as error:
        save(
            out / "runs" / name / "equivalence-rejected.json",
            dict(reason=repr(error), previous=str(previous)),
        )
        return case_run(job)


class PreparedFamily(ProgramFamily):
    """Persist each freshly compiled leaf; transformed variants reuse exact leaves."""

    def __init__(self, document, profile, directory, transform=None, tree=None):
        super().__init__(document, profile)
        self.directory, self.transform = directory, transform
        if tree is not None:
            self.tree = deepcopy(tree)

    def compile_leaf(self, bounds):
        key = tuple(bounds)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        path = self.directory / ("-".join(f"{lo}_{hi}" for lo, hi in bounds) + ".json.gz")
        if path.exists():
            raw = read(path)
        else:
            raw = super().compile_leaf(bounds).document
            save(path, raw)
        if self.transform:
            raw = self.transform(raw)
        result = Program(raw, self.profile)
        self.cache[key] = result
        if len(self.cache) > self.CACHE_SIZE:
            self.cache.popitem(last=False)
        return result


class OrderedLaunch:
    def __init__(self, program, order):
        self.program, self.order = program, order
        if sorted(order) != list(range(program.ctas)):
            raise ValueError("CTA order is not a complete permutation")

    def __getattr__(self, name):
        return getattr(self.program, name)

    def program_for(self, cta):
        return self.program.program_for(self.order[cta])

    def address_coordinates(self, cta, program):
        return self.program.address_coordinates(self.order[cta], program)


def seeded_tree(manifest_path, document):
    """Reuse only a total input-domain partition, validating every new leaf."""
    if not manifest_path.exists():
        return None
    seed = read(manifest_path)
    if any(seed["document"][k] != document[k] for k in ("source", "inputs", "grid", "kernel")):
        return None

    def convert(node, bounds):
        if "axis" not in node:
            if node.get("leaf") is not True:
                raise ValueError("incomplete archived specialization partition")
            return {}  # resolve/summary still validates the freshly compiled leaf.
        axis, middle = node["axis"], node["middle"]
        if type(axis) is not int or not 0 <= axis < 3:
            raise ValueError("invalid partition axis")
        low, high = bounds[axis]
        if not low < middle < high or set(node["children"]) != {"0", "1"}:
            raise ValueError("invalid partition split")
        children = {}
        for side, interval in enumerate(((low, middle), (middle, high))):
            child = list(bounds)
            child[axis] = interval
            children[side] = convert(node["children"][str(side)], child)
        return dict(axis=axis, middle=middle, children=children)

    return convert(seed["tree"], tuple((0, n) for n in document["grid"]))


def compile_audit(job):
    """Validate all domains of baseline/source bundles before expensive replay."""
    archive, out, name = Path(job[0]), Path(job[1]), job[2]
    profile = Profile(archive / "profile/device.cfg", model="basic")
    sources = [("baseline", archive / "inputs" / name, "bundle.json.gz")]
    source_root = archive / "source-runs" / name
    sources += [(p.parent.name, p.parent, p.name) for p in source_root.glob("*/bundle.json")]
    records = []
    for mode, directory, bundle_name in sources:
        try:
            bundle = read(directory / bundle_name)
            raw = compile_bundle(bundle, profile, read(directory / "tile_inputs.json"))
            program = (
                ProgramFamily(raw, profile) if raw["schema"].endswith("family.v1") else Program(raw, profile)
            )
            records.append(
                dict(
                    mode=mode,
                    status="passed",
                    accounting=program.summary(),
                    bundle_sha256=bundle["bundle_sha256"],
                )
            )
        except Exception as error:
            records.append(
                dict(mode=mode, status="failed", error=repr(error), traceback=traceback.format_exc())
            )
    result = dict(
        name=name,
        status="complete" if all(r["status"] == "passed" for r in records) else "failed",
        variants=records,
    )
    save(out / "compile-audit" / (name + ".json"), result)
    return result


def case_run(job):
    archive, out, name = Path(job[0]), Path(job[1]), job[2]
    folder = out / "runs" / name
    result_path = folder / "result.json"
    profile = Profile(archive / "profile/device.cfg", model="basic")
    if result_path.exists():
        receipt = read(folder / "baseline/report.json")
        if receipt.get("profile_sha256") != profile.sha256:
            raise ValueError("existing case uses a different hardware profile; use a new output directory")
        return read(result_path)
    original = read(archive / "report.json")
    history = next(row for row in original["rows"] if row["name"] == name)
    transforms = module(archive / "transforms.py")
    library = archive / "engine/scripts/gtsim_region_cache.so"
    variants, programs, receipts, identities = [], {}, {}, {}
    started = time.monotonic()

    def construct(bundle_path, inputs_path, target):
        bundle, inputs = read(bundle_path), read(inputs_path)
        raw_path = target / "program.region.json.gz"
        if raw_path.exists():
            raw = read(raw_path)
        else:
            raw = compile_bundle(bundle, profile, inputs)
            save(raw_path, raw)
        if raw["schema"] == "gtsim.region.family.v1":
            seed = archive / "runs" / name if target.name == "baseline" else bundle_path.parent
            tree = seeded_tree(seed / "prepared-family/manifest.json", raw)
            program = PreparedFamily(raw, profile, target / "leaves", tree=tree)
        else:
            program = Program(raw, profile)
        return program, raw

    def simulate(label, program, origin, *, order=None):
        target = folder / label
        summary = program.summary()
        baseline_summary = programs["baseline"].summary()
        for key in ("useful_flops", "requested_bytes:write"):
            if summary["work"].get(key, 0) != baseline_summary["work"].get(key, 0):
                raise ValueError(f"{label}: semantic workload changed: {key}")
        selected = OrderedLaunch(program, order) if order else program
        save(folder / "status.json", dict(stage="simulate", candidate=label))
        stamp = time.monotonic()
        prepared = target / "prepared-replay.json"
        receipt = None
        if prepared.exists():
            cached = read(prepared)
            if (
                cached.get("prepared_execution_sha256") == prepared_signature(program, order)
                and cached.get("cache_library_sha256") == hashlib.sha256(library.read_bytes()).hexdigest()
                and cached.get("cold_cache") is True
            ):
                receipt = dict(
                    cached,
                    prepared_replay_wall_seconds=cached["wall_seconds"],
                    receipt_basis="verified_prepared_replay",
                )
        receipt = receipt or (
            identical_frozen_receipt(archive, name, label, origin, program, order, library)
            if len(job) > 3 and job[3]
            else None
        )
        if receipt is None:
            receipt = Simulator(selected, cache_factory=cache_factory(library)).run()
        receipt.update(
            wall_seconds=time.monotonic() - stamp,
            profile_sha256=profile.sha256,
            cold_cache=True,
            launch_overhead=False,
            candidate_origin=origin,
            cache_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        )
        save(target / "report.json", receipt)
        entry = dict(
            mode=label,
            origin=origin,
            status="simulated",
            eligible=True,
            microseconds=receipt["microseconds"],
            wall_seconds=receipt["wall_seconds"],
            receipt_basis=receipt.get(
                "receipt_basis",
                "identical_frozen_execution" if "historical_receipt" in receipt else "fresh_simulation",
            ),
        )
        variants.append(entry)
        programs[label], receipts[label] = selected, receipt
        return receipt

    try:
        inputs = archive / "inputs" / name
        save(folder / "status.json", dict(stage="compile_baseline"))
        base, raw = construct(inputs / "bundle.json.gz", inputs / "tile_inputs.json", folder / "baseline")
        programs["baseline"] = base
        simulate("baseline", base, "corrected_adaptor")
        # Reproduce historical Sinkhorn-like communication differences for every
        # non-family base. This checks service independently of elapsed time.
        old_raw = read(archive / "runs" / name / "base.region.json.gz")
        old_accounting = (
            None if old_raw["schema"].endswith("family.v1") else Program(old_raw, profile).summary()
        )
        old_pack = None
        if old_accounting:
            packed, _ = transforms.transform(old_raw, "pack16")
            old_pack = Program(packed, profile).summary()
        seen_modes = set()
        for entry in history["variants"]:
            mode, origin = entry["mode"], entry["origin"]
            if (mode, origin) in seen_modes:
                continue
            seen_modes.add((mode, origin))
            if origin == "DSL" and mode == "baseline":
                continue
            review = packing_review(mode) if origin == "DSL" else dict(eligible=True)
            if not review["eligible"]:
                variants.append(dict(mode=mode, origin=origin, historical=entry, **review))
                continue
            if entry["status"] not in ("simulated", "identical_schedule"):
                variants.append(dict(entry, eligible=False))
                continue
            if origin == "source":
                source = archive / "source-runs" / name / mode
                if not (source / "bundle.json").exists():
                    variants.append(
                        dict(
                            mode=mode,
                            origin=origin,
                            status="unverified_source_bundle",
                            eligible=False,
                        )
                    )
                    continue
                numeric = read(source / "numeric.json")
                if numeric.get("numeric_status") != "passed":
                    raise ValueError(f"{mode}: source numeric proof is not passed")
                candidate, candidate_raw = construct(
                    source / "bundle.json", source / "tile_inputs.json", folder / mode
                )
                schedule = (
                    read(source / "schedule.json")["order"] if (source / "schedule.json").exists() else None
                )
                simulate(mode, candidate, "source", order=schedule)
            elif mode == "prior_best":
                schedule = read(archive / "runs" / name / "candidates" / mode / "schedule.json")["order"]
                simulate(mode, base, "cta_order", order=schedule)
            else:
                action = "both" if mode == "both-r2" else mode

                def transform(doc, action=action):
                    return transforms.transform(doc, action)[0]

                if raw["schema"].endswith("family.v1"):
                    candidate = PreparedFamily(raw, profile, folder / "baseline/leaves", transform, base.tree)
                else:
                    candidate_raw = transform(raw)
                    save(folder / mode / "program.region.json.gz", candidate_raw)
                    # Repeated/no-op forms reuse only identical execution JSON.
                    key = fingerprint({k: v for k, v in candidate_raw.items() if k != "analysis"})
                    if key in identities:
                        previous = identities[key]
                        variants.append(
                            dict(
                                mode=mode,
                                origin=origin,
                                status="identical_schedule",
                                eligible=True,
                                equivalent_to=previous,
                                microseconds=receipts[previous]["microseconds"],
                            )
                        )
                        continue
                    identities[key] = mode
                    candidate = Program(candidate_raw, profile)
                simulate(mode, candidate, "DSL_path_model")
        winners = [v for v in variants if v["status"] == "simulated" and v["eligible"]]
        best = min(winners, key=lambda v: v["microseconds"])
        save(folder / "status.json", dict(stage="recheck", candidate=best["mode"]))
        repeated = Simulator(programs[best["mode"]], cache_factory=cache_factory(library)).run()
        assert isclose(repeated["microseconds"], best["microseconds"], rel_tol=1e-10)
        save(folder / "recheck.json", repeated)
        result = dict(
            name=name,
            status="complete",
            baseline_us=receipts["baseline"]["microseconds"],
            best_us=best["microseconds"],
            mode=best["mode"],
            origin=best["origin"],
            variants=variants,
            saving_percent=100 * (1 - best["microseconds"] / receipts["baseline"]["microseconds"]),
            recheck_equal=True,
            historical_baseline_us=history["baseline_us"],
            historical_best_us=history["best_us"],
            original_accounting=old_accounting,
            original_pack_accounting=old_pack,
            corrected_accounting=receipts["baseline"]["accounting"],
            wall_seconds=time.monotonic() - started,
        )
        save(result_path, result)
        save(folder / "status.json", dict(stage="complete"))
        return result
    except Exception as error:
        failure = dict(
            name=name,
            status="failed",
            error=repr(error),
            traceback=traceback.format_exc(),
        )
        save(folder / "failure.json", failure)
        return failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case")
    selection.add_argument("--cases", nargs="+")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--verify-existing", type=Path)
    parser.add_argument("--reuse-identical-frozen", action="store_true")
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    history = read(args.archive / "report.json")
    names = args.cases or ([args.case] if args.case else [r["name"] for r in history["rows"]])
    if len(set(names)) != len(names) or set(names) - {r["name"] for r in history["rows"]}:
        parser.error("case selection must contain unique names from the frozen campaign")
    provenance_path = args.output / "provenance.json"
    if provenance_path.exists():
        previous = read(provenance_path)
        for name in ("gtsim_region_tile.py", "gtsim_region_model.py", "gtsim_reduction_groups.py"):
            if previous["scripts"][name] != hashlib.sha256((scripts / name).read_bytes()).hexdigest():
                raise ValueError("existing outputs use different core code; use a new output directory")
        frozen = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.archive / "engine/scripts").glob("*.py")
        }
        if previous["frozen_dependencies"] != frozen:
            raise ValueError("existing outputs use different runtime code; use a new output directory")
        save(args.output / "provenance-history" / (fingerprint(previous) + ".json"), previous)
    save(
        args.output / "provenance.json",
        dict(
            historical_commit="ee1e9be",
            archive=str(args.archive),
            scripts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts.glob("*.py")},
            frozen_dependencies={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (args.archive / "engine/scripts").glob("*.py")
            },
            scope="All historical pack candidates require new execution-layout evidence; old receipts unchanged.",
        ),
    )
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(compile_audit, (str(args.archive), str(args.output), name))
            if args.audit_only
            else pool.submit(
                verify_existing,
                (str(args.archive), str(args.output), name, args.reuse_identical_frozen),
                str(args.verify_existing),
            )
            if args.verify_existing
            else pool.submit(
                case_run, (str(args.archive), str(args.output), name, args.reuse_identical_frozen)
            )
            for name in names
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            save(
                args.output / ("compile-audit.json" if args.audit_only else "summary.json"),
                dict(expected=len(names), results=results),
            )
            print(
                result["name"],
                result["status"],
                result.get("baseline_us"),
                result.get("best_us"),
                result.get("error", ""),
                flush=True,
            )
    if any(r["status"] != "complete" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
