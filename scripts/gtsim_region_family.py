"""Bounded template cache for nonuniform launch domains.

Each leaf is still a direct tile-region extraction. Only axes that fail the
affine proof are specialized. All remaining CTA axes and regular loops remain
parameterized; no fine/warp DAG is constructed. Whole-launch validation walks
every leaf before reporting coverage.
"""

from collections import OrderedDict, defaultdict
from itertools import product
from math import prod

from gtsim_region_model import Program, require, fields, integer
from gtsim_region_memory import union
from gtsim_templates import coordinates


def family_document(source, inputs, kernel, profile, reason):
    from gtsim_tilelang import TIR

    bundled = source.get("schema") == "gtsim.tile.bundle.v1"
    if bundled:
        from gtsim_tile_bundle import validate, select_kernel, prepare_semantic

        stages, associations = validate(source)
        upper, lower, _ = select_kernel(stages, associations, kernel)
        envelope = prepare_semantic(upper, lower)
    else:
        envelope = source
    ir = TIR(envelope, inputs, None if bundled else kernel)
    return dict(
        schema="gtsim.region.family.v1",
        arch="ppu15",
        memory_model="effective-byte-hierarchy",
        request_quantum_bytes=1 if profile.basic else profile.count("load_store_batch_bytes"),
        grid=[ir.launch.get("blockIdx." + a, 1) for a in "xyz"],
        swizzle=ir.swizzle or 0,
        source=source,
        inputs=inputs,
        kernel=kernel,
        provenance="direct semantic tile bundle family; no device graph fallback"
        if bundled
        else "direct device-TIR region family; no warp DAG or fine fallback",
        assumptions=[
            "Nonuniform control domains are specialized with actual integer inputs",
            "Only a bounded cache of compiled tile templates is retained",
        ],
        analysis=dict(
            frontend="dual-stage-tile-family-v1" if bundled else "structured-device-tir-family-v1",
            warp_nodes_created=0,
            specialization_reason=str(reason),
        ),
    )


class ProgramFamily:
    CACHE_SIZE = 16

    def __init__(self, document, profile):
        fields(
            document,
            (
                "schema",
                "arch",
                "memory_model",
                "request_quantum_bytes",
                "grid",
                "swizzle",
                "source",
                "inputs",
                "kernel",
                "provenance",
                "assumptions",
                "analysis",
            ),
            ("schema", "arch", "memory_model", "request_quantum_bytes", "grid", "source", "inputs", "kernel"),
        )
        self.document, self.profile = document, profile
        require(document["arch"] == "ppu15", "unsupported family architecture")
        require(document["memory_model"] == "effective-byte-hierarchy", "unsupported family memory model")
        require(isinstance(document["grid"], list) and len(document["grid"]) == 3, "invalid family grid")
        for extent in document["grid"]:
            integer(extent, "grid extent", 1)
        integer(document["request_quantum_bytes"], "request quantum", 1)
        integer(document.get("swizzle", 0), "swizzle")
        self.ctas = prod(document["grid"])
        self.tree, self.cache = {}, OrderedDict()
        self.accounting = None
        self.compilations = 0
        self.bundle_compiler = None

    def compile_leaf(self, bounds):
        from gtsim_region_tir import compile_specialized, SpecializationRequired

        key = tuple(bounds)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        source = self.document
        if source["source"].get("schema") == "gtsim.tile.bundle.v1":
            from gtsim_region_tile import BundleCompiler

            if self.bundle_compiler is None:
                self.bundle_compiler = BundleCompiler(
                    source["source"], self.profile, source["inputs"], source["kernel"]
                )
            compile_domain = self.bundle_compiler.compile
        else:

            def compile_domain(domain, concrete=False):
                return compile_specialized(
                    source["source"], self.profile, source["inputs"], source["kernel"], domain, concrete
                )

        domain = {axis: (low, high - low) for axis, (low, high) in enumerate(bounds)}
        try:
            raw = compile_domain(domain)
        except SpecializationRequired as error:
            if any(a < 3 and bounds[a][1] - bounds[a][0] > 1 for a in error.axes):
                raise
            raw = compile_domain(domain, True)
        result = Program(raw, self.profile)
        self.compilations += 1
        self.cache[key] = result
        if len(self.cache) > self.CACHE_SIZE:
            self.cache.popitem(last=False)
        return result

    def resolve(self, point, node=None, bounds=None):
        from gtsim_region_tir import SpecializationRequired

        node = self.tree if node is None else node
        bounds = tuple((0, n) for n in self.document["grid"]) if bounds is None else bounds
        while "axis" not in node:
            try:
                program = self.compile_leaf(bounds)
                node["leaf"] = True
                return program, bounds
            except SpecializationRequired as error:
                axes = sorted(a for a in error.axes if a < 3 and bounds[a][1] - bounds[a][0] > 1)
                require(axes, f"unresolved specialized domain: {error}")
                axis = axes[0]
                node.update(axis=axis, middle=sum(bounds[axis]) // 2, children={})
        axis = node["axis"]
        side = int(point[axis] >= node["middle"])
        child_bounds = list(bounds)
        low, high = bounds[axis]
        child_bounds[axis] = (node["middle"], high) if side else (low, node["middle"])
        return self.resolve(point, node["children"].setdefault(side, {}), tuple(child_bounds))

    def leaves(self, node=None, bounds=None):
        node = self.tree if node is None else node
        bounds = tuple((0, n) for n in self.document["grid"]) if bounds is None else bounds
        if "axis" not in node:
            self.resolve([low for low, high in bounds], node, bounds)
        if "axis" not in node:
            yield self.compile_leaf(bounds), bounds
            return
        axis = node["axis"]
        low, high = bounds[axis]
        for side, interval in enumerate(((low, node["middle"]), (node["middle"], high))):
            child_bounds = list(bounds)
            child_bounds[axis] = interval
            yield from self.leaves(node["children"].setdefault(side, {}), tuple(child_bounds))

    def program_for(self, number):
        point = coordinates(number, self.document["grid"], self.document.get("swizzle", 0))
        return self.resolve(point)[0]

    def address_coordinates(self, number, program):
        point = coordinates(number, self.document["grid"], self.document.get("swizzle", 0))
        return tuple(value - origin for value, origin in zip(point, program.document["launch_origin"]))

    def summary(self):
        if self.accounting is not None:
            return self.accounting
        totals = defaultdict(int)
        work, service, sources, writers = defaultdict(float), defaultdict(float), set(), defaultdict(list)
        residency, requested, charged, variants = (
            self.ctas if self.profile.basic else self.profile.count("max_blocks_per_cu"),
            0,
            0,
            0,
        )
        for program, bounds in self.leaves():
            item = program.summary()
            variants += 1
            for key in ("ctas", "regions", "templates", "operation_templates"):
                totals[key] += item[key]
            for key, value in item["work"].items():
                work[key] += value
            for key, value in item["physical_service_cycles"].items():
                service[key] += value
            sources.update(item["cost_sources"])
            residency = min(residency, program.residency)
            requested = max(requested, program.register_budget["requested_bytes"])
            charged = max(charged, program.register_budget["charged_bytes"])
            self.collect_writers(program, bounds, writers)
        require(totals["ctas"] == self.ctas, "specialized launch domains must cover the whole grid exactly")
        for allocation, spans in writers.items():
            previous_end, previous_owner = -1, None
            for start, end, owner in sorted(spans):
                require(
                    start >= previous_end or owner == previous_owner,
                    f"unproved cross-CTA ordinary writes to {allocation}",
                )
                if end > previous_end:
                    previous_end, previous_owner = end, owner
        self.residency = residency
        self.register_budget = dict(
            source="per-domain TIR estimate",
            requested_bytes=requested,
            charged_bytes=charged,
            capacity_bytes=self.profile.count("register_bytes_per_cu"),
            capped=charged < requested,
            spill_modeled=False,
        )
        self.accounting = dict(
            totals,
            work=dict(work),
            physical_service_cycles=dict(service),
            resident_ctas_per_cu=residency,
            register_budget=self.register_budget,
            cost_sources=sorted(sources),
            template_variants=variants,
            dependency_calibrations={
                k: v
                for k, v in self.profile.values.items()
                if not self.profile.basic and k.startswith("dependency.")
            },
        )
        self.document["analysis"].update(
            validated_variants=variants, validated_ctas=self.ctas, template_cache_limit=self.CACHE_SIZE
        )
        return self.accounting

    def collect_writers(self, program, bounds, writers):
        patterns = defaultdict(list)
        for phase in program.phases:
            for region in phase["regions"]:
                for op in program.templates[region["template"]].operations:
                    if op.memory and op.memory["access"] == "write":
                        patterns[op.memory["allocation"]].append((op.memory, phase["iterations"]))
        if not patterns:
            return
        # Retain only merged output byte intervals, never CTA operation DAGs.
        for point in product(*(range(n) for n in program.document["grid"])):
            owner = tuple(bounds[a][0] + point[a] for a in range(3))
            for allocation, accesses in patterns.items():
                spans = []
                for op, count in accesses:
                    for iteration in range(count):
                        for lane in range(program.lanes):
                            shift = sum(
                                a * b for a, b in zip((*point, iteration, lane), op.get("shift", [0] * 5))
                            )
                            spans.extend((a + shift, b + shift) for a, b in op["ranges"])
                writers[allocation].extend((a, b, owner) for a, b in union(spans))
