"""Fold isolated, uniform register recurrence chains into repeated service.

Per-step geometry and rounding are retained, all input producers precede the
first step, and only the last step may have external consumers. Each step is a
serial DAG on one physical resource, so folding keeps one active service job
per chain instead of changing its share of that resource.
"""

from collections import defaultdict
from copy import deepcopy

from gtsim_region_model import operation


def dependency_key(edge):
    return edge["region"], edge["distance"], edge["lanes"], edge["event"]


def aggregate_register_chains(document, profile, controls=()):
    if not profile.basic:
        return
    templates = {t["id"]: t for t in document["templates"]}
    views = document["views"]
    allocations = document["allocations"]
    successors = defaultdict(set)
    regions_by_id = {}
    for phase in document["phases"]:
        for region in phase["regions"]:
            regions_by_id[region["id"]] = region
            for edge in region["depends"]:
                successors[edge["region"]].add(region["id"])

    eligibility = {}

    def eligible(region):
        if region["id"] in controls or not region["writes"]:
            return False
        if any(d["distance"] or d["event"] != "complete" for d in region["depends"]):
            return False
        for view in region["reads"] + region["writes"]:
            if allocations[views[view]["allocation"]]["storage"] != "register":
                return False
        name = region["template"]
        if name not in eligibility:
            t = templates[name]
            valid = t["execution"] == "dag" and t["chunks"] == 1
            valid &= not any(k in t for k in ("recurrence", "recurrence_cycles", "drain_cycles"))
            valid &= bool(t["operations"]) and all(o["kind"] == "vector" for o in t["operations"])
            if valid:
                operations = [operation(o, profile) for o in t["operations"]]
                resources = {r for op in operations for r in op.service}
                valid = len(resources) == 1 and all(not op.tail and len(op.service) == 1 for op in operations)
                valid &= all(operations[i - 1].name in op.depends for i, op in enumerate(operations) if i)
            eligibility[name] = valid
        return eligibility[name]

    replacements, additions, records = {}, [], []
    for phase in document["phases"]:
        # Repeated phases carry cross-iteration/window semantics; leave those
        # to the loop-domain pass instead of changing their admission boundary.
        if phase["iterations"] != 1:
            continue
        output, group = [], []

        def emit_group(members):
            first = members[0]
            if len(members) == 1:
                output.append(first)
                return
            name = "register_chain:" + first["id"]
            assert name not in templates
            template = deepcopy(templates[first["template"]])
            template.update(
                id=name,
                chunks=len(members),
                execution="stream",
                recurrence="first_result",
                evidence="uniform single-resource register chain; fixed destination, common incoming "
                "producers, no external intermediate consumers; per-step work retained",
            )
            additions.append(template)
            output.append(dict(first, template=name, reads=sorted({v for r in members for v in r["reads"]})))
            names = [r["id"] for r in members]
            replacements.update((r, first["id"]) for r in names)
            records.append(dict(phase=phase["id"], region=first["id"], members=names, steps=len(members)))

        def flush():
            if not group:
                return
            positions = {r["id"]: i for i, r in enumerate(group)}
            external = {child for r in positions for child in successors[r] if child not in positions}
            cuts = {len(group) - 1}
            for child in external:
                edges = [d for d in regions_by_id[child]["depends"] if d["region"] in positions]
                indices = [positions[d["region"]] for d in edges]
                if all(
                    d["distance"] == 0 and d["lanes"] == "same" and d["event"] == "complete" for d in edges
                ):
                    # A reuse/write fence may list every reader in the chain.
                    # The latest reader dominates those earlier completion edges.
                    cuts.add(max(indices))
                else:
                    cuts.update(indices)
            start = 0
            for end in sorted(cuts):
                emit_group(group[start : end + 1])
                start = end + 1
            group.clear()

        for region in phase["regions"]:
            if not eligible(region):
                flush()
                output.append(region)
                continue
            if group:
                first, previous = group[0], group[-1]
                incoming = {dependency_key(d) for d in first["depends"]}
                later = {dependency_key(d) for d in region["depends"] if d["region"] != previous["id"]}
                carried = [d for d in region["depends"] if d["region"] == previous["id"]]
                linked = bool(carried) and all(d["lanes"] == "same" for d in carried)
                if not (
                    linked
                    and later <= incoming
                    and set(region["writes"]) == set(first["writes"])
                    and templates[region["template"]]["operations"]
                    == templates[first["template"]]["operations"]
                ):
                    flush()
            group.append(region)
        flush()
        phase["regions"] = output

    if not records:
        return
    for phase in document["phases"]:
        for region in phase["regions"]:
            edges = {}
            for edge in region["depends"]:
                updated = dict(edge, region=replacements.get(edge["region"], edge["region"]))
                key = (*dependency_key(updated), updated["view"])
                edges.setdefault(key, updated)
            region["depends"] = list(edges.values())
    used = {r["template"] for p in document["phases"] for r in p["regions"]}
    document["templates"] = [t for t in document["templates"] + additions if t["id"] in used]
    analysis = document.setdefault("analysis", {})
    analysis["region_templates"] = len(document["templates"])
    analysis["register_chain_aggregation"] = dict(
        removed_regions=sum(r["steps"] - 1 for r in records),
        chains=records,
        timing="continuous serial service on one physical resource; per-step work and incoming/outgoing boundaries retained",
    )
    origins = analysis.get("region_origins", {})
    for record in records:
        record["origins"] = {r: origins[r] for r in record["members"] if r in origins}
    analysis["region_origins"] = {r: origin for r, origin in origins.items() if replacements.get(r, r) == r}
    if "conservative_boundaries" in analysis:
        analysis["conservative_boundaries"] = [
            reason
            for reason in analysis["conservative_boundaries"]
            if reason.split(":", 1)[0] not in replacements
        ] + [f"{r['region']}: sequential register-chain completion boundary" for r in records]
    document["assumptions"].append(
        "Uniform isolated register chains retain per-step rounded work, serial single-resource service "
        "and all externally observed boundaries; internal completion events are pooled."
    )
