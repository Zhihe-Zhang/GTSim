"""Validated, explicit region protocol. No TileLang/warp DAG expansion occurs here.

The v1 prototype intentionally accepts only dense views and regular loop domains.
Unsupported semantics are errors, not optimistic estimates or silent fallbacks.
"""

from dataclasses import dataclass
from math import isfinite, prod
from pathlib import Path
from gtsim_tilelang import ELEMENT_BITS
import hashlib
import os

SCHEMA = "gtsim.region.v1"
MODEL = "region-fluid-first-chunk-v1"
BASIC_MODEL = "tile-microarchitecture-basic-v1"
BITS = {
    "float16": 16,
    "bfloat16": 16,
    "float32": 32,
    "float64": 64,
    "custom[tfloat32]": 32,
    "float8_e4m3": 8,
    "float4_e2m1fn": 4,
    "int32": 32,
    "int8": 8,
    "uint8": 8,
}
BITS.update(ELEMENT_BITS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, allowed, required=()):
    require(isinstance(obj, dict), "expected an object")
    require(not obj.keys() - set(allowed), f"unknown fields: {obj.keys() - set(allowed)}")
    require(set(required) <= obj.keys(), f"missing fields: {set(required) - obj.keys()}")


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"{name}: expected integer >= {minimum}")
    return value


def number(value, name, minimum=0):
    require(
        type(value) in (int, float) and isfinite(value) and value >= minimum,
        f"{name}: expected finite number >= {minimum}",
    )
    return value


def label(value):
    require(isinstance(value, str) and bool(value.strip()), "expected a nonempty name/source")
    return value


def ordered_graph(items, dependencies):
    """Topological order with stable input order; reject duplicate/unknown edges."""
    positions = {name: i for i, name in enumerate(items)}
    indegree, children = {}, {name: [] for name in items}
    for name in items:
        deps = dependencies[name]
        require(len(deps) == len(set(deps)), f"duplicate dependency on {name}")
        require(all(dep in positions for dep in deps), f"unknown predecessor of {name}")
        indegree[name] = len(deps)
        for parent in deps:
            children[parent].append(name)
    ready = [name for name in items if not indegree[name]]
    done = []
    while ready:
        done.extend(ready)
        following = []
        for parent in ready:
            for child in children[parent]:
                indegree[child] -= 1
                if not indegree[child]:
                    following.append(child)
        ready = sorted(following, key=positions.__getitem__)
    require(len(done) == len(items), "dependency cycle")
    return done


class Profile:
    """Read the existing PPU cost table, including its named wildcard assumptions."""

    def __init__(self, path, model="basic"):
        require(model in ("basic", "legacy"), "unknown tile parameter model")
        self.basic = model == "basic"
        self.model = BASIC_MODEL if self.basic else MODEL
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.values = {}
        for line in raw.decode().splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            require(key not in self.values, f"duplicate profile key {key}")
            self.values[key] = value
        require(self.values.get("arch") == "ppu15", "region v1 requires a PPU 1.5 profile")
        if self.basic:
            require(self.values.get("tile_latency_mode") == "incremental",
                    "basic tile model requires declared incremental path latencies")
            require(self.values.get("shared_port_mode") == "shared", "tile model requires shared TSM ports")
            require(self.values.get("block_placement") == "dynamic", "tile model requires dynamic CTA placement")
            return
        require(
            self.values.get("memory_concurrency_policy", "finite") in ("finite", "relaxed"),
            "unknown memory concurrency policy",
        )
        require(
            self.count("matrix_instances_per_cu") == 1,
            "region v1 uses the aggregate, single CU matrix resource",
        )
        require(self.values.get("shared_port_mode") == "shared", "region v1 requires shared TSM ports")
        require(self.values.get("block_placement") == "dynamic", "region v1 requires dynamic CTA placement")
        require(
            self.latency("startup_delay_cycles") == 0 and self.latency("block_schedule_latency_cycles") == 0,
            "region v1 does not model nonzero kernel/CTA dispatch delays",
        )

    def rate(self, key):
        value = float(self.values[key])
        require(isfinite(value) and value > 0, f"invalid profile rate {key}")
        return value

    def count(self, key):
        return integer(int(self.values[key]), key, 1)

    def latency(self, key):
        return number(float(self.values[key]), key)

    def dependency(self, key, service, tail):
        """Translate measured chain intervals, independently of scheduler wakeups.

        The calibration describes one nominal group. Only its result tail is
        translated; aggregate service and independent-task throughput stay intact.
        Older/unmeasured entries retain their explicitly provisional tails.
        """
        if self.basic:
            return 0
        spec = self.values.get("dependency." + key)
        if spec is None:
            return tail
        units, interval, _ = spec.split()
        return max(0, number(float(interval), key) - number(float(units), key, 1) * service)

    def memory_limits(self):
        prefixes = dict(LLC="cache", L2="local_cache", KVD="kvd")
        if self.basic:
            return {level: dict(inflight=None, queue=None, effective=None) for level in prefixes}
        return {
            level: dict(
                inflight=self.count(prefix + "_inflight_requests"),
                queue=self.count(prefix + "_queue_depth"),
                effective=min(self.count(prefix + "_inflight_requests"), self.count(prefix + "_queue_depth")),
            )
            for level, prefix in prefixes.items()
        }

    def effective_parameters(self):
        from gtsim_region_parameters import describe
        return describe(self)

    def vector(self, op, dtype, output, pack=0):
        if op == "cast_bf16":
            op = "cast"
        for src in (dtype, "*"):
            for dst in (output, "*"):
                for packing in dict.fromkeys((pack, 0)):
                    key = f"cost.{op}.{src}.{dst}.{packing}"
                    if key not in self.values:
                        continue
                    fu, rate, grain, lowered, tail, unit, flops, source = self.values[key].split()
                    require(fu in ("SIMD", "SFU", "SHFL"), f"unsupported FU {fu}")
                    return (
                        fu,
                        integer(int(rate), key, 1),
                        integer(int(grain), key, 1),
                        0 if self.basic else number(float(tail), key),
                        unit,
                        integer(int(flops), key),
                        key,
                        source,
                        integer(int(lowered), key, 1),
                    )
        raise ValueError(f"no profile cost for {op} {dtype} -> {output}")

    def port(self, port):
        # Every tuple is a simultaneous constraint, not an extra serial charge.
        # In particular L2_WRITE consumes both the aggregate L2 and write ceiling.
        table = {
            "HBM": (
                [("device:HBM", self.rate("dram_bandwidth_gbps") * 1000 / self.rate("core_frequency_mhz"))],
                "dram_latency_cycles",
            ),
            "LLC": (
                [("device:LLC", self.rate("device_cache_bytes_per_cycle"))],
                "device_cache_latency_cycles",
            ),
            "CE_RETURN": (
                [("ce:RETURN", self.rate("local_cache_fabric_read_bytes_per_cycle"))],
                "fabric_latency_cycles",
            ),
            "L2": ([("ce:L2", self.rate("local_cache_bytes_per_cycle"))], "local_cache_latency_cycles"),
            "L2_WRITE": (
                [
                    ("ce:L2", self.rate("local_cache_bytes_per_cycle")),
                    ("ce:L2_WRITE", self.rate("local_cache_write_bytes_per_cycle")),
                ],
                "local_cache_latency_cycles",
            ),
            "KVD": ([("cu:KVD", self.rate("kvd_bytes_per_cycle"))], "kvd_latency_cycles"),
            "TSM": ([("cu:TSM", self.rate("shared_bytes_per_cycle"))], "shared_latency_cycles"),
        }
        require(port in table, f"unsupported explicit service port {port}")
        if port == "KVD":
            require(self.count("cus_per_kvd") == 1, "region v1 requires one KVD per CU")
            require(
                self.rate("kvd_write_bytes_per_cycle") == self.rate("kvd_bytes_per_cycle"),
                "region v1 requires symmetric KVD port rates",
            )
        if port == "LLC":
            require(
                self.rate("device_cache_write_bytes_per_cycle") == self.rate("device_cache_bytes_per_cycle"),
                "region v1 requires symmetric LLC port rates",
            )
        rates, latency = table[port]
        return rates, self.latency(latency)


def default_profile():
    here = Path(__file__).resolve().parent
    roots = (
        [Path(os.environ["GTSIM_CONFIG_DIR"])]
        if os.environ.get("GTSIM_CONFIG_DIR")
        else [here.parent / "configs", here.parent / "share" / "gtsim" / "configs"]
    )
    for root in roots:
        candidate = root / "ppu15" / "device.cfg"
        if candidate.is_file():
            return candidate
    raise ValueError("cannot locate configs/ppu15/device.cfg; pass --profile")


@dataclass(frozen=True)
class Operation:
    name: str
    depends: tuple
    service: dict
    tail: float
    work: dict
    source: str
    memory: object = None


def operation(raw, profile):
    fields(
        raw,
        (
            "id",
            "kind",
            "depends",
            "op",
            "dtype",
            "output_dtype",
            "elements",
            "mnk",
            "port",
            "bytes",
            "cycles",
            "source",
            "access",
            "allocation",
            "ranges",
            "shift",
            "path",
            "grain_mode",
            "fragments",
            "accumulators",
            "commands",
            "request_bytes",
            "repeat",
            "logical_bytes",
            "conversion_pack",
            "rounding_groups",
        ),
        ("id", "kind"),
    )
    name = label(raw["id"])
    deps = tuple(raw.get("depends", []))
    for dep in deps:
        label(dep)
    kind = raw["kind"]
    common = {"id", "kind", "depends"}
    if kind == "copy_command":
        fields(raw, common | {"commands"}, ("commands",))
        count = integer(raw["commands"], "copy commands", 1)
        if profile.basic:
            return Operation(name, deps, {}, 0, {"copy_commands": count}, "ordering only; no command cost")
        return Operation(
            name,
            deps,
            {
                "cu:COPY_COMMAND": count
                * profile.rate("copy_command_interval_cycles")
                / profile.count("copy_command_instances_per_cu")
            },
            profile.latency("copy_setup_cycles"),
            {"copy_commands": count},
            "device.cfg copy command/setup approximation",
        )
    if kind == "memory":
        fields(
            raw,
            common
            | {"access", "allocation", "ranges", "shift", "path", "request_bytes", "repeat", "logical_bytes"},
            ("access", "allocation", "ranges", "path"),
        )
        require(
            raw["access"] in ("read", "write", "atomic_add") and raw["path"] in ("kvd", "l2"),
            "unsupported memory access/path",
        )
        label(raw["allocation"])
        if "request_bytes" in raw:
            integer(raw["request_bytes"], "source request bytes", 1)
        require(isinstance(raw["ranges"], list) and raw["ranges"], "memory access requires ranges")
        last = -1
        for lo, hi in raw["ranges"]:
            integer(lo, "range begin")
            integer(hi, "range end", 1)
            require(
                last <= lo < hi,
                "memory ranges must be sorted and disjoint; repeated atomics must remain separate",
            )
            if raw["access"] == "atomic_add":
                require(lo % 4 == hi % 4 == 0, "atomic_add requires aligned FP32 ranges")
            last = hi
        shift = raw.get("shift", [0] * 5)
        require(
            len(shift) == 5 and all(type(x) is int for x in shift),
            "memory shift must contain x/y/z/iteration/lane byte coefficients",
        )
        size = sum(hi - lo for lo, hi in raw["ranges"]) * integer(
            raw.get("repeat", 1), "access multiplicity", 1
        )
        return Operation(
            name,
            deps,
            {},
            0,
            {
                "requested_bytes:" + raw["access"]: size,
                "logical_bytes:"
                + raw["access"]: integer(raw.get("logical_bytes", size), "logical lane bytes"),
            },
            "effective-byte cache hierarchy",
            raw,
        )
    if kind == "vector":
        fields(
            raw,
            common
            | {"op", "dtype", "output_dtype", "elements", "grain_mode", "conversion_pack", "rounding_groups"},
            ("op", "dtype", "elements"),
        )
        dtype = raw["dtype"]
        output = raw.get("output_dtype", dtype)
        require(dtype in BITS and output in BITS, "unsupported vector dtype")
        elements = integer(raw["elements"], "elements per chunk", 1)
        pack = integer(raw.get("conversion_pack", 0), "conversion packing")
        fu, rate, grain, tail, unit, flops, key, source, lowered = profile.vector(
            raw["op"], dtype, output, pack
        )
        require(raw.get("grain_mode", "logical") in ("logical", "lowered"), "invalid vector granularity mode")
        if raw.get("grain_mode") == "lowered":
            grain = lowered
        groups = raw.get("rounding_groups", [elements])
        require(isinstance(groups, list) and groups, "rounding_groups must be nonempty")
        require(
            sum(integer(n, "rounding group", 1) for n in groups) == elements,
            "rounding_groups must partition the operation elements",
        )
        executed = sum(((n + grain - 1) // grain) * grain for n in groups)
        tail = profile.dependency(key, 1 / rate, tail)
        return Operation(
            name,
            deps,
            {f"cu:{fu}": executed / rate},
            tail,
            {
                "useful_elements": elements,
                "executed_elements": executed,
                "useful_flops": elements * flops,
                "executed_flops": executed * flops,
            },
            f"{key}: {source}",
        )
    if kind == "cube":
        fields(raw, common | {"dtype", "output_dtype", "mnk", "fragments", "accumulators"}, ("dtype", "mnk"))
        mnk = raw["mnk"]
        require(isinstance(mnk, list) and len(mnk) == 3, "cube mnk must have three extents")
        for n in mnk:
            integer(n, "matrix extent", 1)
        key = f"cube.{raw['dtype']}.{raw.get('output_dtype', 'float32')}"
        require(key in profile.values, f"missing {key}")
        m, n, k, ii, latency, read, source = profile.values[key].split()
        shape = [integer(int(x), key, 1) for x in (m, n, k)]
        if profile.basic:
            peak_key = key.replace("cube.", "tile_peak.cube.", 1)
            peak, source = profile.values[peak_key].split()
            peak = number(float(peak), peak_key)
            require(peak > 0, "Cube peak must be positive")
            ii = 2 * prod(shape) / peak
            latency = ii
        else:
            ii, latency = number(float(ii), key, 1), number(float(latency), key, 1)
            latency = ii + profile.dependency(key, ii, max(0, latency - ii))
        fragments = prod((a + b - 1) // b for a, b in zip(mnk, shape))
        independent = ((mnk[0] + shape[0] - 1) // shape[0]) * ((mnk[1] + shape[1] - 1) // shape[1])
        depth = (mnk[2] + shape[2] - 1) // shape[2]
        useful = 2 * prod(mnk)
        if "fragments" in raw:
            require(mnk == shape, "fragment aggregate must match the configured minimum shape")
            fragments = integer(raw["fragments"], "fragment count", 1)
            independent = integer(raw.get("accumulators"), "independent accumulators", 1)
            require(fragments % independent == 0, "irregular accumulator reuse requires separate regions")
            depth = fragments // independent
            useful *= fragments
        service = {"cu:CUBE": fragments * ii}
        # For small MN, accumulator recurrence limits depth even without contention.
        # A private pacing constraint consumes no additional physical CU budget.
        recurrence = (depth - 1) * max(independent * ii, latency) + independent * ii
        if not profile.basic and recurrence > service["cu:CUBE"]:
            service["private:cube_recurrence"] = recurrence
        return Operation(
            name,
            deps,
            service,
            max(0, latency - ii),
            {"fragments": fragments, "useful_flops": useful, "executed_flops": 2 * prod(shape) * fragments},
            f"{peak_key if profile.basic else key}: {source}",
        )
    if kind == "port":
        fields(raw, common | {"port", "bytes"}, ("port", "bytes"))
        size = integer(raw["bytes"], "bytes per chunk", 1)
        rates, tail = profile.port(raw["port"])
        return Operation(
            name,
            deps,
            {resource: size / rate for resource, rate in rates},
            tail,
            {f"bytes:{raw['port']}": size},
            "device.cfg explicit service; no cache lookup",
        )
    if kind == "delay":
        fields(raw, common | {"cycles", "source"}, ("cycles", "source"))
        cycles = number(raw["cycles"], "delay cycles")
        return Operation(name, deps, {}, 0 if profile.basic else cycles, {}, label(raw["source"]))
    raise ValueError(f"unsupported region operation {kind}; use the fine model for unsupported semantics")


@dataclass(frozen=True)
class Template:
    name: str
    view: str
    chunks: int
    operations: tuple
    bulk: dict
    drain: float
    work: dict
    evidence: str
    repetitions: int = 1


def template(raw, profile, views):
    fields(
        raw,
        (
            "id",
            "view",
            "chunks",
            "operations",
            "execution",
            "evidence",
            "drain_cycles",
            "drain_source",
            "recurrence_cycles",
            "recurrence_source",
            "recurrence",
        ),
        ("id", "view", "chunks", "operations", "execution", "evidence"),
    )
    name = label(raw["id"])
    require(raw["view"] in views, f"unknown template view {raw['view']}")
    chunks = integer(raw["chunks"], "chunks", 1)
    require(
        raw["execution"] in ("stream", "chunk_stream") or (raw["execution"] == "dag" and chunks == 1),
        "multiple chunks require an explicit stream assertion; use loop regions for sequential work",
    )
    operations = tuple(operation(op, profile) for op in raw["operations"])
    require(
        chunks == 1 or raw["execution"] == "chunk_stream" or not any(op.memory for op in operations),
        "cached memory must be explicit region events, not pooled steady work",
    )
    names = [op.name for op in operations]
    require(names and len(set(names)) == len(names), "empty/duplicate operation IDs")
    order = ordered_graph(names, {op.name: op.depends for op in operations})
    bulk, work = {}, {}
    repetitions = 1 if raw["execution"] == "chunk_stream" else chunks
    require(
        raw["execution"] != "chunk_stream"
        or not any(k in raw for k in ("recurrence", "recurrence_cycles", "drain_cycles")),
        "explicit chunk DAGs carry their own recurrence and drain dependencies",
    )
    for op in operations:
        for resource, value in op.service.items():
            if not resource.startswith("private:"):
                bulk[resource] = bulk.get(resource, 0) + (repetitions - 1) * value
        for unit, value in op.work.items():
            work[unit] = work.get(unit, 0) + repetitions * value
    recurrence = number(raw.get("recurrence_cycles", 0), "recurrence_cycles")
    if recurrence:
        label(raw.get("recurrence_source"))
    # Explicit legacy cycle overrides cannot introduce a fifth performance
    # parameter. Preserve the declared feedback, deriving its interval from
    # the actual service/arrival path instead.
    derive_recurrence = "recurrence" in raw or (profile.basic and recurrence > 0)
    if "recurrence" in raw:
        require(
            raw["recurrence"] == "first_result" and "recurrence_cycles" not in raw,
            "recurrence must be first_result, without a separate cycle override",
        )
    if derive_recurrence:
        finish = {}
        by_name = {op.name: op for op in operations}
        for op_name in order:
            op = by_name[op_name]
            finish[op_name] = (
                max((finish[d] for d in op.depends), default=0)
                + max(op.service.values(), default=0)
                + op.tail
            )
        recurrence = max(finish.values())
    if recurrence:
        bulk["private:stream_recurrence"] = (chunks - 1) * recurrence
    drain = number(raw.get("drain_cycles", 0), "drain_cycles")
    if drain:
        label(raw.get("drain_source"))
    if profile.basic:
        drain = 0
    return Template(
        name,
        raw["view"],
        chunks,
        operations,
        {r: w for r, w in bulk.items() if w},
        drain,
        work,
        label(raw["evidence"]),
        repetitions,
    )


class Program:
    def __new__(cls, document, profile):
        if document.get("schema") == "gtsim.region.family.v1":
            from gtsim_region_family import ProgramFamily

            return ProgramFamily(document, profile)
        return super().__new__(cls)

    def program_for(self, number):
        return self

    def address_coordinates(self, number, program):
        from gtsim_templates import coordinates

        return coordinates(number, self.document["grid"], self.document.get("swizzle", 0))

    def __init__(self, document, profile):
        fields(
            document,
            (
                "schema",
                "arch",
                "memory_model",
                "provenance",
                "assumptions",
                "grid",
                "launch_origin",
                "lanes",
                "cta",
                "allocations",
                "views",
                "templates",
                "phases",
                "request_quantum_bytes",
                "swizzle",
                "analysis",
            ),
            (
                "schema",
                "arch",
                "memory_model",
                "provenance",
                "assumptions",
                "grid",
                "lanes",
                "cta",
                "allocations",
                "views",
                "templates",
                "phases",
            ),
        )
        require(
            document["schema"] in (SCHEMA, "gtsim.region.v2") and document["arch"] == "ppu15",
            "unsupported region schema/arch",
        )
        require(
            document["memory_model"] in ("explicit-service", "effective-byte-hierarchy"),
            "unsupported region memory model",
        )
        if document["memory_model"] == "effective-byte-hierarchy":
            require(document["schema"] == "gtsim.region.v2", "cache hierarchy requires v2 schema")
            integer(document.get("request_quantum_bytes"), "request_quantum_bytes", 1)
        integer(document.get("swizzle", 0), "swizzle")
        label(document["provenance"])
        require(
            isinstance(document["assumptions"], list) and document["assumptions"], "state model assumptions"
        )
        for assumption in document["assumptions"]:
            label(assumption)
        grid = document["grid"]
        origin = document.get("launch_origin", [0, 0, 0])
        require(isinstance(origin, list) and len(origin) == 3, "launch origin must have three coordinates")
        for coordinate in origin:
            integer(coordinate, "launch origin")
        require(isinstance(grid, list) and len(grid) == 3, "grid must have three extents")
        for n in grid:
            integer(n, "grid", 1)
        self.document, self.profile = document, profile
        self.ctas = prod(grid)
        self.lanes = integer(document["lanes"], "independent lanes/views", 1)
        self.cta = document["cta"]
        fields(
            self.cta,
            ("warps", "register_bytes", "tsm_bytes", "source", "register_budget_kind"),
            ("warps", "register_bytes", "tsm_bytes", "source"),
        )
        label(self.cta["source"])
        integer(self.cta["warps"], "CTA warps", 1)
        for key in ("register_bytes", "tsm_bytes"):
            integer(self.cta[key], key)
        origin = self.cta.get("register_budget_kind", "explicit")
        require(origin in ("tir_estimate", "explicit", "backend"), "invalid register budget kind")
        capacity = profile.count("register_bytes_per_cu")
        estimate = self.cta["register_bytes"]
        charged = min(estimate, capacity) if profile.basic or origin == "tir_estimate" else estimate
        self.register_budget = dict(
            source=origin,
            requested_bytes=estimate,
            charged_bytes=charged,
            capacity_bytes=capacity,
            capped=charged != estimate,
            spill_modeled=False,
        )
        limits = [self.ctas] if profile.basic else [profile.count("max_blocks_per_cu"), profile.count("warp_slots_per_cu") // self.cta["warps"]]
        for key, config in (
            ("register_bytes", "register_bytes_per_cu"),
            ("tsm_bytes", "shared_bytes_per_cu"),
        ):
            amount = charged if key == "register_bytes" else self.cta[key]
            if amount:
                limits.append(profile.count(config) // amount)
        self.residency = min(limits)
        require(self.residency > 0, "CTA exceeds CU residency capacity; no implicit spill")
        self.allocations = document["allocations"]
        for name, alloc in self.allocations.items():
            label(name)
            fields(
                alloc,
                ("storage", "bytes", "slots", "lane_stride", "cta_stride"),
                ("storage", "bytes", "slots", "lane_stride"),
            )
            require(alloc["storage"] in ("register", "tsm", "global"), "unsupported allocation storage")
            integer(alloc["bytes"], "allocation bytes", 1)
            integer(alloc["slots"], "slots", 1)
            integer(alloc["lane_stride"], "lane stride")
            integer(alloc.get("cta_stride", 0), "CTA stride")
        for storage, budget in (("register", "register_bytes"), ("tsm", "tsm_bytes")):
            used = sum(self.footprint(a) for a in self.allocations.values() if a["storage"] == storage)
            require(used <= self.cta[budget], f"{storage} allocation footprint exceeds CTA budget")
        if profile.basic:
            footprint = sum(self.footprint(a) + (self.ctas - 1) * a.get("cta_stride", 0)
                            for a in self.allocations.values() if a["storage"] == "global")
            require(footprint <= profile.count("dram_size_bytes"), "global allocation footprint exceeds HBM capacity")
        self.views = document["views"]
        for name, view in self.views.items():
            label(name)
            fields(
                view,
                ("allocation", "offset", "shape", "dtype", "ranges", "shift"),
                ("allocation", "offset", "shape", "dtype"),
            )
            require(view["allocation"] in self.allocations, f"unknown allocation for {name}")
            integer(view["offset"], "view offset")
            require(
                view["dtype"] in BITS and isinstance(view["shape"], list) and view["shape"],
                "invalid view type/shape",
            )
            for n in view["shape"]:
                integer(n, "view shape", 1)
            shift = view.get("shift", [0] * 5)
            require(
                isinstance(shift, list) and len(shift) == 5 and all(type(c) is int for c in shift),
                "view shift must have five integer coefficients",
            )
            if "ranges" in view:
                require(document["schema"] == "gtsim.region.v2", "sparse views require v2")
                require(view["ranges"], "empty sparse view")
                last = -1
                for lo, hi in view["ranges"]:
                    require(
                        type(lo) is int and type(hi) is int and 0 <= lo < hi and lo >= last,
                        "invalid sparse view ranges",
                    )
                    last = hi
                require(
                    last <= self.allocations[view["allocation"]]["bytes"], "sparse view outside allocation"
                )
            require(
                view["offset"] + self.view_bytes(view) <= self.allocations[view["allocation"]]["bytes"],
                f"view {name} exceeds allocation",
            )
        templates = [template(raw, profile, self.views) for raw in document["templates"]]
        self.templates = {t.name: t for t in templates}
        require(len(templates) == len(self.templates), "duplicate region template IDs")
        for t in templates:
            for op in t.operations:
                if op.memory:
                    require(
                        document["memory_model"] == "effective-byte-hierarchy",
                        "memory operation requires cache hierarchy",
                    )
                    alloc = self.allocations.get(op.memory["allocation"])
                    require(
                        alloc and alloc["storage"] == "global",
                        "memory operation must name a global allocation",
                    )
                elif document["memory_model"] == "effective-byte-hierarchy":
                    require(
                        not any(r.startswith(("device:", "ce:")) or r == "cu:KVD" for r in op.service),
                        "explicit memory ports cannot bypass the cache/NoC hierarchy",
                    )
        self.phases = document["phases"]
        require(isinstance(self.phases, list) and self.phases, "empty program")
        for phase in self.phases:
            self.validate_phase(phase)
            for region in phase["regions"]:
                for op in self.templates[region["template"]].operations:
                    if op.memory:
                        size = self.allocations[op.memory["allocation"]]["bytes"]
                        extents = [*grid, phase["iterations"], self.lanes]
                        # Swizzle permutes the grid and does not change its bounds.
                        shift = op.memory.get("shift", [0] * 5)
                        low = sum(min(0, c * (n - 1)) for c, n in zip(shift, extents))
                        high = sum(max(0, c * (n - 1)) for c, n in zip(shift, extents))
                        require(
                            op.memory["ranges"][0][0] + low >= 0
                            and op.memory["ranges"][-1][1] + high <= size,
                            "memory address outside allocation over launch/loop domain",
                        )
        require(len({p["id"] for p in self.phases}) == len(self.phases), "duplicate phase IDs")
        if document["schema"] == "gtsim.region.v2":
            self.validate_global_writers()

    def validate_global_writers(self):
        """Prove ordinary writes from different CTAs are disjoint, without a grid DAG.

        Geometry is merged using one cursor per CTA. Atomic updates deliberately
        share addresses and are instead serialized by the memory backend.
        """
        import heapq
        from gtsim_templates import coordinates
        from gtsim_region_memory import union

        patterns = {}
        for phase in self.phases:
            for region in phase["regions"]:
                for op in self.templates[region["template"]].operations:
                    if op.memory and op.memory["access"] == "write":
                        patterns.setdefault(op.memory["allocation"], []).append(
                            (op.memory, phase["iterations"])
                        )
        if not patterns or self.ctas == 1:
            return
        require(
            self.ctas <= 65536,
            "ordinary-write disjointness exceeds bounded grid-geometry proof; use a symbolic partition",
        )
        for allocation, accesses in patterns.items():
            require(
                sum(len(op["ranges"]) * n * self.lanes for op, n in accesses) <= 65536,
                "ordinary-write domain exceeds bounded range proof",
            )
            translations = {tuple(op.get("shift", [0] * 5)[:3]) for op, _ in accesses}
            require(
                len(translations) == 1,
                "different translations for ordinary writes require a stronger alias proof",
            )
            coefficients = next(iter(translations))
            intervals = []
            for op, count in accesses:
                shift = op.get("shift", [0] * 5)
                for iteration in range(count):
                    for lane in range(self.lanes):
                        offset = iteration * shift[3] + lane * shift[4]
                        intervals.extend((a + offset, b + offset) for a, b in op["ranges"])
            base_ranges = union(intervals)

            def translated(cta):
                xyz = coordinates(cta, self.document["grid"], self.document.get("swizzle", 0))
                offset = sum(a * b for a, b in zip(xyz, coefficients))
                for a, b in base_ranges:
                    yield a + offset, b + offset, cta

            streams = [translated(cta) for cta in range(self.ctas)]
            previous_end = -1
            previous_owner = None
            for start, end, owner in heapq.merge(*streams):
                require(
                    start >= previous_end or owner == previous_owner,
                    f"unproved cross-CTA ordinary writes to {allocation}; preserve atomic semantics or partition views",
                )
                if end > previous_end:
                    previous_end, previous_owner = end, owner

    def footprint(self, alloc):
        return (alloc["bytes"] + (self.lanes - 1) * alloc["lane_stride"]) * alloc["slots"]

    @staticmethod
    def view_bytes(view):
        return (prod(view["shape"]) * BITS[view["dtype"]] + 7) // 8

    def overlaps(self, first, second):
        a, b = self.views[first], self.views[second]
        if "ranges" in a or "ranges" in b:
            from gtsim_region_memory import overlaps

            return a["allocation"] == b["allocation"] and overlaps(
                a.get("ranges", [(a["offset"], a["offset"] + self.view_bytes(a))]),
                b.get("ranges", [(b["offset"], b["offset"] + self.view_bytes(b))]),
            )
        return (
            a["allocation"] == b["allocation"]
            and a["offset"] < b["offset"] + self.view_bytes(b)
            and b["offset"] < a["offset"] + self.view_bytes(a)
        )

    def validate_phase(self, phase):
        fields(
            phase,
            ("id", "iterations", "window", "regions", "boundary_reason", "window_kind"),
            ("id", "iterations", "window", "regions", "boundary_reason"),
        )
        label(phase["id"])
        label(phase["boundary_reason"])
        count = integer(phase["iterations"], "iterations", 1)
        integer(phase["window"], "iteration window", 1)
        window_kind = phase.get("window_kind", "semantic")
        require(window_kind in ("semantic", "software", "conservative"), "unknown iteration window kind")
        require(
            window_kind != "conservative" or phase["window"] == 1,
            "conservative unproved loop schedule must remain serial",
        )
        concurrent = window_kind == "software" or phase["window"] > 1
        regions = phase["regions"]
        # Alias proofs must cover the entire loop domain, not just iteration 0.
        # A common grid translation cancels; differing translations require a
        # stronger symbolic proof, so do not silently accept them here.
        from gtsim_region_memory import union, overlaps

        domains = {}
        translations = {}
        written = {self.views[v]["allocation"] for r in regions for v in r["writes"]}
        for r in regions:
            for v in r["reads"] + r["writes"]:
                require(v in self.views, f"unknown access view {v}")
            for op in self.templates[r["template"]].operations:
                if not op.memory:
                    continue
                access = op.memory
                names = r["reads"] if access["access"] == "read" else r["writes"]
                declared = union(
                    pair
                    for v in names
                    if self.views[v]["allocation"] == access["allocation"]
                    and self.views[v].get("shift", [0] * 5) == access.get("shift", [0] * 5)
                    for pair in self.views[v].get(
                        "ranges",
                        [(self.views[v]["offset"], self.views[v]["offset"] + self.view_bytes(self.views[v]))],
                    )
                )
                require(
                    union([*declared, *access["ranges"]]) == declared,
                    "memory operation footprint must be declared by matching read/write views",
                )
            for v in r["reads"] + r["writes"]:
                view = self.views[v]
                allocation = view["allocation"]
                shift = view.get("shift", [0] * 5)
                ranges = view.get("ranges", [(view["offset"], view["offset"] + self.view_bytes(view))])
                extents = [*self.document["grid"], count, self.lanes]
                low = sum(min(0, c * (n - 1)) for c, n in zip(shift, extents))
                high = sum(max(0, c * (n - 1)) for c, n in zip(shift, extents))
                require(
                    ranges[0][0] + low >= 0 and ranges[-1][1] + high <= self.allocations[allocation]["bytes"],
                    "view outside allocation over launch/loop domain",
                )
                if allocation in written:
                    translation = tuple(c if n > 1 else 0 for c, n in zip(shift[:3], extents[:3]))
                    require(
                        translation == translations.setdefault(allocation, translation),
                        "different CTA translations require a stronger alias proof",
                    )
                iterations = count if shift[3] else 1
                require(iterations * len(ranges) <= 65536, "view loop-alias proof exceeds bounded domain")
                domains[v] = union(
                    (a + i * shift[3], b + i * shift[3]) for i in range(iterations) for a, b in ranges
                )
        names = [r["id"] for r in regions]
        require(names and len(names) == len(set(names)), "empty/duplicate region instance IDs")
        for r in regions:
            fields(
                r,
                ("id", "template", "depends", "reads", "writes"),
                ("id", "template", "depends", "reads", "writes"),
            )
            label(r["id"])
            require(r["template"] in self.templates, "unknown region template")
            for v in r["reads"] + r["writes"]:
                require(v in self.views, f"unknown access view {v}")
            for v in r["writes"]:
                alloc = self.allocations[self.views[v]["allocation"]]
                require(
                    self.document["schema"] == "gtsim.region.v2"
                    or self.lanes == 1
                    or alloc["lane_stride"] >= alloc["bytes"],
                    "cross-lane writes may alias; separate/disjoint views required in v1",
                )
                require(
                    self.document["schema"] == "gtsim.region.v2"
                    or alloc["storage"] != "global"
                    or self.ctas == 1
                    or alloc.get("cta_stride", 0) >= self.footprint(alloc),
                    "cross-CTA writes may alias; atomics are not supported by region v1",
                )
            seen = set()
            for dep in r["depends"]:
                fields(
                    dep,
                    ("region", "distance", "lanes", "view", "event", "reason", "initial"),
                    ("region", "distance", "lanes", "view", "event", "reason"),
                )
                require(
                    dep["region"] in names and dep["view"] in self.views, "unknown dependency region/view"
                )
                distance = integer(dep["distance"], "iteration distance")
                require(distance < count or count == 1, "dependency distance outside iteration domain")
                require(
                    dep["lanes"] in ("same", "all") and dep["event"] == "complete",
                    "unsupported dependency event/scope",
                )
                label(dep["reason"])
                require(
                    distance == 0 or dep.get("initial") == "ready",
                    "loop-carried edge needs initial=ready assertion",
                )
                key = (dep["region"], distance, dep["lanes"], dep["view"], dep["event"])
                require(key not in seen, "duplicate dependency event")
                seen.add(key)
        # Different views can legitimately carry separate edges from the same source.
        order = ordered_graph(
            names,
            {
                r["id"]: list(dict.fromkeys(d["region"] for d in r["depends"] if not d["distance"]))
                for r in regions
            },
        )
        predecessors = {r["id"]: r["depends"] for r in regions}
        if self.document["schema"] == "gtsim.region.v2" and self.lanes > 1:
            # Private row allocations are disjoint by construction. Shared
            # allocations (notably global outputs) instead need a proof using
            # their actual lane translations, not a fabricated lane_stride.
            accesses = {}
            for region in regions:
                for write, views in ((False, region["reads"]), (True, region["writes"])):
                    for view in views:
                        allocation = self.views[view]["allocation"]
                        spec = self.allocations[allocation]
                        if allocation in written and spec["lane_stride"] < spec["bytes"]:
                            accesses[view] = accesses.get(view, False) or write
            for a, aw in accesses.items():
                av = self.views[a]
                for b, bw in accesses.items():
                    bv = self.views[b]
                    if av["allocation"] != bv["allocation"] or not (aw or bw):
                        continue
                    for left in range(self.lanes):
                        aa = left * av.get("shift", [0] * 5)[4]
                        for right in range(self.lanes):
                            if left == right:
                                continue
                            bb = right * bv.get("shift", [0] * 5)[4]
                            require(
                                not overlaps(
                                    [(lo + aa, hi + aa) for lo, hi in domains[a]],
                                    [(lo + bb, hi + bb) for lo, hi in domains[b]],
                                ),
                                "cross-lane shared accesses may alias; independent rows unproved",
                            )
        positions = {name: i for i, name in enumerate(names)}
        ancestors = {}
        for name in order:
            mask = 0
            for dep in predecessors[name]:
                if not dep["distance"]:
                    parent = dep["region"]
                    mask |= ancestors[parent] | (1 << positions[parent])
            ancestors[name] = mask

        from functools import lru_cache

        def precedes(source, target, distance):
            # Same-iteration order is a DAG transitive closure. Bitsets avoid
            # repeating a graph walk (and caching a pair) for every alias pair
            # in a large directly extracted control domain.
            if distance == 0:
                return bool(ancestors[target] & (1 << positions[source]))
            return carried_precedes(source, target, distance)

        @lru_cache(maxsize=None)
        def carried_precedes(source, target, distance):
            pending, visited = [(target, distance)], set()
            while pending:
                node, left = pending.pop()
                if (node, left) in visited:
                    continue
                visited.add((node, left))
                for d in predecessors[node]:
                    remain = left - d["distance"]
                    if remain < 0:
                        continue
                    if d["region"] == source and remain == 0:
                        return True
                    pending.append((d["region"], remain))
            return False

        # Prove same-iteration hazards through the byte-range access frontier.
        # Once each required predecessor is ordered, earlier hazards follow by
        # transitivity. This is equivalent to checking every alias pair, without
        # comparing thousands of sparse views against all earlier statements.
        from gtsim_ranges import Dependencies, Span

        frontier = Dependencies()
        region_by_id = {region["id"]: region for region in regions}
        for name in order:
            region = region_by_id[name]
            node = positions[name]
            for write, views in ((False, region["reads"]), (True, region["writes"])):
                for view in dict.fromkeys(views):
                    allocation = self.views[view]["allocation"]
                    if allocation not in written:
                        continue
                    spans = [Span((allocation,), lo, hi) for lo, hi in domains[view]]
                    for _, parent in frontier.access(spans, node, write=write, release="D", normalized=True):
                        if parent != node:
                            require(
                                precedes(names[parent], name, 0),
                                f"unordered alias access: {names[parent]} / {name} ({view})",
                            )
        if not concurrent:
            return

        # Require explicit RAW/WAR/WAW order, including overwrite after the last
        # consumer in the previous physical buffer slot. Registers are storage too.
        for a in regions:
            for b in regions:
                for av in a["reads"] + a["writes"]:
                    for bv in b["reads"] + b["writes"]:
                        if (
                            self.views[av]["allocation"] != self.views[bv]["allocation"]
                            or not overlaps(domains[av], domains[bv])
                            or (av not in a["writes"] and bv not in b["writes"])
                        ):
                            continue
                        # A translated view can name a different physical slot
                        # in each iteration. Validate real overlap, not the
                        # allocation's nominal slot count or domain-union alias.
                        if concurrent:
                            if self.document["schema"] == "gtsim.region.v1":
                                slots = self.allocations[self.views[av]["allocation"]]["slots"]
                                if count > slots:
                                    require(
                                        precedes(a["id"], b["id"], slots),
                                        f"missing buffer reuse/feedback edge: {a['id']} -> {b['id']} distance {slots}",
                                    )
                                continue
                            from gtsim_region_pipeline import conflicts

                            left = dict(
                                reads=[av] if av in a["reads"] else [],
                                writes=[av] if av in a["writes"] else [],
                            )
                            right = dict(
                                reads=[bv] if bv in b["reads"] else [],
                                writes=[bv] if bv in b["writes"] else [],
                            )
                            for distance in range(1, count):
                                if conflicts(self.document, left, right, distance, count):
                                    require(
                                        precedes(a["id"], b["id"], distance),
                                        f"missing buffer reuse/feedback edge: {a['id']} -> {b['id']} distance {distance}",
                                    )

    def summary(self):
        work, service, regions = {}, {}, 0
        for phase in self.phases:
            factor = self.ctas * self.lanes * phase["iterations"]
            regions += factor * len(phase["regions"])
            for region in phase["regions"]:
                t = self.templates[region["template"]]
                for unit, amount in t.work.items():
                    work[unit] = work.get(unit, 0) + factor * amount
                for op in t.operations:
                    for resource, amount in op.service.items():
                        if not resource.startswith("private:"):
                            service[resource] = service.get(resource, 0) + factor * t.repetitions * amount
        return {
            "ctas": self.ctas,
            "regions": regions,
            "work": work,
            "physical_service_cycles": service,
            "resident_ctas_per_cu": self.residency,
            "register_budget": self.register_budget,
            "dependency_calibrations": {
                k: v for k, v in self.profile.values.items() if not self.profile.basic and k.startswith("dependency.")
            },
            "templates": len(self.templates),
            "operation_templates": sum(len(t.operations) for t in self.templates.values()),
            "cost_sources": sorted({op.source for t in self.templates.values() for op in t.operations}),
        }
