"""Geometry-proved streaming and loop dependencies, before runtime expansion.

Candidates are sampled by the TIR address interpreter on disjoint participation
domains. The pass knows no operator names or kernel shapes. A data partition is
legal only if no writer in one chunk aliases an access in another chunk.
"""

from copy import deepcopy
from math import isclose
from math import prod

from gtsim_region_memory import overlaps
from gtsim_region_model import operation, BITS


def operation_shape(operations):
    """Compare chunk work while allowing each memory chunk its own addresses."""
    result = []
    for raw in operations:
        item = dict(raw)
        if item["kind"] == "memory":
            item["range_bytes"] = sum(b - a for a, b in item.pop("ranges"))
            item.pop("shift", None)
        result.append(item)
    return result


def ranges(view, iteration=0):
    step = view.get("shift", [0] * 5)[3] * iteration
    raw = view.get(
        "ranges", [(view["offset"], view["offset"] + prod(view["shape"]) * BITS[view["dtype"]] // 8)]
    )
    if not step:
        return raw
    return [(lo + step, hi + step) for lo, hi in raw]


def conflicts(document, left, right, distance=0, iterations=1):
    """Check every actually translated pair in the bounded periodic domain."""
    views = document["views"]
    for a in left["reads"] + left["writes"]:
        for b in right["reads"] + right["writes"]:
            av, bv = views[a], views[b]
            if av["allocation"] != bv["allocation"]:
                continue
            if a not in left["writes"] and b not in right["writes"]:
                continue
            if av.get("shift", [0] * 5)[:3] != bv.get("shift", [0] * 5)[:3]:
                return True  # Different grid translations are not a partition proof.
            steps = 1 if av.get("shift", [0] * 5)[3] == bv.get("shift", [0] * 5)[3] else iterations - distance
            for i in range(steps):
                if overlaps(ranges(av, i), ranges(bv, i + distance)):
                    return True
    return False


def infer_pipeline(
    document,
    candidates,
    controls,
    profile,
    cta_barriers=(),
    asynchronous=(),
    fusion_domains=None,
    periodic=False,
):
    templates = {t["id"]: t for t in document["templates"]}
    proofs, conservative = [], []
    accepted = {}
    for name, chunks in candidates.items():
        whole = templates[name]
        # Equal operation structure is necessary for a repeated service summary.
        if any(
            operation_shape(c["operations"]) != operation_shape(chunks[0]["operations"]) for c in chunks[1:]
        ):
            conservative.append(f"{name}: nonuniform chunk operation costs")
            continue
        total = [operation(op, profile) for op in whole["operations"]]
        first = [operation(op, profile) for op in chunks[0]["operations"]]
        if len(total) != len(first) or any(
            a.work.keys() != b.work.keys()
            or any(not isclose(a.work[k], len(chunks) * b.work[k]) for k in a.work)
            or any(
                not isclose(value, len(chunks) * b.service.get(k, 0))
                for k, value in a.service.items()
                if not k.startswith("private:")
            )
            for a, b in zip(total, first)
        ):
            conservative.append(f"{name}: partition changes rounded work/service")
            continue
        accepted[name] = chunks

    replacements = {}
    new_templates = []
    for phase in document["phases"]:
        output, group = [], []

        def flush():
            if not group:
                return
            names = {r["id"] for r in group}
            first_name = group[0]["id"]
            count = len(accepted[first_name])
            cached = any(op["kind"] == "memory" for r in group for op in accepted[r["id"]][0]["operations"])
            operations, terminals = [], {}
            # Cache outcomes are dynamic. Keep bounded chunk DAGs and actual
            # cache events, instead of multiplying a sampled cache latency or
            # pooling memory into a blind steady-state bandwidth budget.
            for chunk in range(count if cached else 1):
                prefix = f"chunk{chunk}:" if cached else ""
                for region in group:
                    name = region["id"]
                    sample = deepcopy(accepted[name][chunk]["operations"])
                    roots = [d for d in region["depends"] if d["region"] in names]
                    for op in sample:
                        dependencies = [prefix + name + ":" + d for d in op.get("depends", [])]
                        if not dependencies:
                            dependencies.extend(t for d in roots for t in terminals[prefix + d["region"]])
                        op["depends"] = list(dict.fromkeys(dependencies))
                        op["id"] = prefix + name + ":" + op["id"]
                    used = {d for op in sample for d in op["depends"]}
                    terminals[prefix + name] = [op["id"] for op in sample if op["id"] not in used]
                    operations.extend(sample)
                    replacements[name] = first_name
            fused = dict(
                id=first_name,
                template=first_name,
                reads=sorted({v for r in group for v in r["reads"]}),
                writes=sorted({v for r in group for v in r["writes"]}),
                depends=[d for r in group for d in r["depends"] if d["region"] not in names],
            )
            proof = dict(
                region=first_name,
                members=[r["id"] for r in group],
                chunks=count,
                cached_stream=cached,
                basis="equal operation domains; disjoint cross-chunk writes/reads; preserved first-chunk DAG",
            )
            proofs.append(proof)
            new_templates.append(
                dict(
                    id=first_name,
                    view=templates[first_name]["view"],
                    chunks=count,
                    execution="chunk_stream" if cached else "stream",
                    operations=operations,
                    evidence=str(proof),
                )
            )
            output.append(fused)
            group.clear()

        for region in phase["regions"]:
            name = region["id"]
            if name not in accepted or name in controls:
                flush()
                output.append(region)
                new_templates.append(templates[region["template"]])
                conservative.append(
                    f"{name}: complete boundary (memory, synchronization, reduction or unproved partition)"
                )
                continue
            chunks = accepted[name]
            # Check internal independence as well as every previously fused access.
            independent = not any(
                conflicts(document, a, b, iterations=phase["iterations"])
                for i, a in enumerate(chunks)
                for j, b in enumerate(chunks)
                if i != j
            )
            compatible = independent and all(
                (fusion_domains is None or fusion_domains.get(r["id"]) == fusion_domains.get(name))
                and len(accepted[r["id"]]) == len(chunks)
                and not any(
                    conflicts(document, a, b, iterations=phase["iterations"])
                    for i, a in enumerate(accepted[r["id"]])
                    for j, b in enumerate(chunks)
                    if i != j
                )
                for r in group
            )
            if not compatible:
                flush()
            if independent:
                group.append(region)
            else:
                output.append(region)
                new_templates.append(templates[region["template"]])
                conservative.append(f"{name}: cross-chunk data dependence")
        flush()
        phase["regions"] = output
        for r in output:
            unique = {}
            for d in r["depends"]:
                d = dict(d, region=replacements.get(d["region"], d["region"]))
                key = (d["region"], d["distance"], d["lanes"], d["view"], d["event"])
                if d["region"] != r["id"]:
                    unique[key] = d
            r["depends"] = list(unique.values())
        infer_window(document, phase, controls, conservative, cta_barriers, asynchronous, periodic)
    document["templates"] = new_templates
    document["analysis"].update(
        streaming_regions=proofs,
        conservative_boundaries=conservative,
        pipeline_status="proved partitions with explicitly reported conservative boundaries",
        region_templates=len(new_templates),
    )


def infer_window(document, phase, controls, conservative, cta_barriers=(), asynchronous=(), periodic=False):
    count, regions = phase["iterations"], phase["regions"]
    if count == 1:
        return
    full_count = count
    if periodic:
        # After a semantic loop's residue period has been factored out, every
        # writable allocation may have fixed geometry. Read-only affine global
        # inputs don't introduce carried hazards. In that case distance-one
        # edges repeat transitively for ANY trip count; no trip-count scan is
        # necessary. Check all aliases, not just each region's own write view.
        writes = {document["views"][v]["allocation"] for r in regions for v in r["writes"]}
        fixed = all(
            not document["views"][v].get("shift", [0] * 5)[3]
            for r in regions
            for v in r["reads"] + r["writes"]
            if document["views"][v]["allocation"] in writes
        )
        if fixed:
            count = min(count, 2)
    # Bounded proof, independent of the grid. Larger/complex domains keep their
    # documented sequential boundary instead of guessing a double buffer.
    geometry = sum(len(document["views"][v]["ranges"]) for r in regions for v in r["reads"] + r["writes"])
    if count > 64 or len(regions) > 128 or geometry > 65536:
        conservative.append(f"{phase['id']}: loop carry proof exceeds analysis bound; window=1")
        phase.update(window=1, window_kind="conservative")
        return

    def edge(before, after, distance, reason):
        view = (after["writes"] + after["reads"] or before["writes"] + before["reads"])[0]
        after["depends"].append(
            dict(
                region=before["id"],
                distance=distance,
                lanes="same",
                event="complete",
                view=view,
                reason=reason,
                initial="ready",
            )
        )

    for a in regions:
        for b in regions:
            for distance in range(1, count):
                if conflicts(document, a, b, distance, count):
                    edge(a, b, distance, "translated loop RAW/WAR/WAW; release before physical buffer reuse")
                    # Fixed views repeat at every iteration; distance one gives
                    # their transitive order and avoids a quadratic edge list.
                    if all(
                        not document["views"][v].get("shift", [0] * 5)[3]
                        for r in (a, b)
                        for v in r["reads"] + r["writes"]
                    ):
                        break
    fences = [i for i, r in enumerate(regions) if r["id"] in controls]
    if fences:
        last = regions[fences[-1]]
        for r in regions[: fences[0] + 1]:
            # A barrier with no accesses uses its template's metadata view.
            view = next(t["view"] for t in document["templates"] if t["id"] == r["template"])
            r["depends"].append(
                dict(
                    region=last["id"],
                    distance=1,
                    lanes="all",
                    event="complete",
                    view=view,
                    reason="preceding iteration's explicit synchronization",
                    initial="ready",
                )
            )
    barriers = [i for i, r in enumerate(regions) if r["id"] in cta_barriers]
    if barriers:
        # The loop backedge traverses the statements after the last barrier.
        # The first barrier of the next iteration must join that synchronous
        # tail, even when its accesses use entirely disjoint addresses. A wait
        # is not a CTA barrier and asynchronous producers are excluded below.
        first = regions[barriers[0]]
        template_by_id = {t["id"]: t for t in document["templates"]}
        for tail in regions[barriers[-1] + 1 :]:
            if tail["id"] in asynchronous:
                continue
            first["depends"].append(
                dict(
                    region=tail["id"],
                    distance=1,
                    lanes="all",
                    event="complete",
                    view=template_by_id[first["template"]]["view"],
                    reason="synchronous loop tail arrives at next iteration barrier",
                    initial="ready",
                )
            )
    # This field controls host iteration chunking only. The runtime drains all
    # ready domains at the same timestamp, regardless of this chunk size.
    phase["window_kind"] = "software"
    phase["window"] = min(full_count, max(2, len(regions)))
    phase["boundary_reason"] = "dependency-ready iteration domains; host batches impose no admission limit"
