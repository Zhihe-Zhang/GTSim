"""Extract aggregate operations/ranges directly from structured PPU device TIR.

This frontend never calls Block.walk/build_block and never creates a warp Node.
Address geometry is evaluated over bounded static inner domains, while outer
loops and the grid remain parameterized. Unsupported proofs fail the whole case.
"""

from collections import Counter, defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass
from itertools import product
from math import prod, lcm, gcd
import operator

from gtsim_tilelang import TIR, dtype_shape, ELEMENT_BITS, MMA, ALLREDUCE, BINARY_VALUES, fragment_offsets
from gtsim_ranges import Dependencies, Span
from gtsim_region_memory import union, byte_count
from gtsim_region_model import require
from gtsim_tilelang import COMPARE, FLOAT_CALLS, BIT_OPERATORS, INTEGER_TYPES, typed_integer


class Unsupported(ValueError):
    pass


class SequentialLoopRequired(Unsupported):
    """A repeated phase lacks a proof for its carried known state."""


class SpecializationRequired(Unsupported):
    """A supported expression is nonuniform over named launch/loop axes."""

    def __init__(self, reason, values=(), axes=()):
        super().__init__(reason)
        self.axes = set(axes) | {i for value in values for i, step in enumerate(value.shift) if step}


ZERO = (0, 0, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class Address:
    base: int
    shift: tuple = ZERO

    def plus(self, other, sign=1):
        if other.shift == ZERO:
            return Address(self.base + sign * other.base, self.shift)
        if self.shift == ZERO and sign == 1:
            return Address(self.base + other.base, other.shift)
        return Address(
            self.base + sign * other.base, tuple(a + sign * b for a, b in zip(self.shift, other.shift))
        )

    def scale(self, amount):
        if amount == 1:
            return self
        if amount == 0:
            return Address(0)
        if self.shift == ZERO:
            return Address(self.base * amount)
        return Address(self.base * amount, tuple(c * amount for c in self.shift))


@dataclass
class BoundValue:
    allocation: str
    bytes_per_thread: int
    values: dict
    offset: int = 0  # Logical elements may share one tile allocation.
    thread_offsets: dict | None = None  # Explicit thread domain, including sparse masks.

    def index(self, context):
        return context["__thread_id"] if self.thread_offsets is not None else context.get("tid", 0)


class Extractor:
    def __init__(self, document, inputs=None, kernel=None, coordinates=None, concrete_loops=False):
        self.ir = TIR(document, inputs, kernel)
        self.integer_constants = {
            i: Address(int(typed_integer(node["data"]["value"], node["data"]["dtype"])))
            for i, node in enumerate(self.ir.nodes)
            if node["type"] == "ir.IntImm"
        }
        self.grid = [self.ir.launch.get("blockIdx." + a, 1) for a in "xyz"]
        self.coordinates = {a: ((v, 1) if isinstance(v, int) else v) for a, v in (coordinates or {}).items()}
        self.concrete_loops = concrete_loops
        for axis in self.coordinates:
            self.grid[axis] = self.coordinates[axis][1]
        self.thread_shape = [self.ir.launch.get("threadIdx." + a, 1) for a in "xyz"]
        self.threads = prod(self.thread_shape)
        self.width = self.threads
        # Explicit AllReduce span is a participation domain, unlike a guessed row
        # shape. Shared-memory/barrier programs conservatively retain full CTA scope.
        spans = []
        has_cta_barrier = False
        for node in self.ir.nodes:
            if node["type"] == "tirx.Call":
                data = node["data"]
                if self.ir.data(data["op"]) == "tirx.tvm_storage_sync":
                    args = self.ir.data(data["args"])
                    has_cta_barrier |= bool(args) and self.ir.scalar(args[0], {}) != "warp"
            if node["type"] == "tirx.StringImm":
                match = ALLREDUCE.fullmatch(self.ir.data(node["data"]["value"]))
                if match:
                    spans.append(int(match[2]))
        if (
            not concrete_loops
            and spans
            and len(set(spans)) == 1
            and not self.ir.shared
            and not has_cta_barrier
            and spans[0] >= 32
            and self.threads % spans[0] == 0
        ):
            self.width = spans[0]
        self.lanes = self.threads // self.width
        self.extents = [*self.grid, 1, self.lanes]
        self.extent_offsets = {}
        self.axes, self.aliases, self.allocations = {}, {}, {}
        self.global_sizes = {}
        self.local_sizes = {}
        self.views, self.view_keys = {}, {}
        self.view_layers = {}
        self.view_logical_bytes = {}
        self.access_widths = {}
        self.templates, self.phases = [], []
        self.dependencies = Dependencies()
        self.known_regions = {}
        self.current = None
        self.fence = None
        self.barrier_tail_start = 0
        self.proofs = []
        self.pending_async = defaultdict(list)
        self.async_groups = defaultdict(list)
        self.async_owners = {}
        self.waited_async = set()
        self.async_regions = set()
        self.unwaited_async = set()
        self.in_parameter_loop = False
        self.temporary_bytes = {}
        self.integer_values = {}
        self.address_reads = set()
        self.active_controls = set()
        self.stream_candidates = {}
        self.control_regions = set()
        self.cta_barriers = set()
        self.capture = None
        self.capture_warp = None
        self.env = {k: Address(v) for k, v in self.ir.bindings.items()}
        for node in self.ir.nodes:
            if node["type"] == "tirx.Buffer":
                d = node["data"]
                if d["data"] in self.ir.tensors:
                    try:
                        bits = (
                            prod(self.constant(r, self.env) for r in self.ir.data(d["shape"]))
                            * ELEMENT_BITS[dtype_shape(d["dtype"])[0]]
                            * dtype_shape(d["dtype"])[1]
                        )
                        size = (bits + 7) // 8
                        self.global_sizes[d["data"]] = max(self.global_sizes.get(d["data"], 0), size)
                    except (ValueError, KeyError):
                        pass

    def fail(self, ref, reason):
        raise Unsupported(f"IR#{ref} ({self.ir.kind(ref)}): {reason}")

    def bounds(self, value):
        if value.shift == ZERO:
            return value.base, value.base
        key = value.shift, tuple(self.extents)
        if key not in self.extent_offsets:
            steps = [c * (n - 1) for c, n in zip(value.shift, self.extents)]
            self.extent_offsets[key] = (
                sum(min(0, step) for step in steps),
                sum(max(0, step) for step in steps),
            )
        low, high = self.extent_offsets[key]
        return value.base + low, value.base + high

    def scalar(self, ref, env):
        if ref in self.integer_constants:
            return self.integer_constants[ref]
        memo = env.get("__scalar_memo")
        key = (ref, env.get("vector_index", 0))
        if memo is not None and key in memo:
            return memo[key]
        result = self.scalar_value(ref, env)
        if memo is not None:
            memo[key] = result
        return result

    def scalar_value(self, ref, env):
        ir = self.ir
        k, d = ir.kind(ref), ir.data(ref)
        if k == "ir.IntImm":
            result = Address(ir.scalar(ref, {}))
        elif k == "tirx.Var" and ref in env:
            result = env[ref]
            if isinstance(result, tuple) and result[0] == "expression":
                result = self.scalar(result[1], self.binding_context(result[2], env))
            elif isinstance(result, BoundValue):
                if "tid" in env:
                    self.address_reads.add(self.bound_view(result, [env]))
                value = result.values.get((result.index(env), env.get("vector_index", 0)))
                if isinstance(value, SpecializationRequired):
                    raise value
                require(isinstance(value, Address), "bound value is not known integer control")
                result = value
        elif k == "tirx.Cast":
            result = self.scalar(d["value"], env)
        elif k == "tirx.Broadcast":
            result = self.scalar(d["value"], env)
        elif k == "tirx.BufferLoad":
            source_ptr = ir.data(d["buffer"])["data"]
            # A missing runtime value cannot become known by specializing its
            # address. Preserve the unknown value so local-only select paths
            # use the same arithmetic model as the fine interpreter.
            if source_ptr in ir.tensors:
                require(
                    source_ptr in ir.input_values,
                    "missing integer tensor data for control/address evaluation",
                )
            ptr, index = self.integer_location(d, env)
            if ptr in ir.tensors:
                require(0 <= index < len(ir.input_values[ptr]), "integer tensor index outside supplied data")
                result = Address(ir.input_values[ptr][index])
            else:
                result = self.integer_values.get((ptr, env["tid"], index))
                if isinstance(result, SpecializationRequired):
                    raise result
                require(isinstance(result, Address), "undefined local integer control value")
                view, _, _ = self.buffer_access(d, [env])
                self.address_reads.add(view)
        elif k in COMPARE or k in ("tirx.And", "tirx.Or", "tirx.Not", "tirx.Min", "tirx.Max"):
            a = self.scalar(d["a"], env)
            if a.shift == ZERO and ((k == "tirx.And" and not a.base) or (k == "tirx.Or" and a.base)):
                return Address(int(bool(a.base)))
            b = self.scalar(d["b"], env) if "b" in d else None
            if a.shift == ZERO and (b is None or b.shift == ZERO):
                if k == "tirx.Min":
                    result = Address(min(a.base, b.base))
                elif k == "tirx.Max":
                    result = Address(max(a.base, b.base))
                else:
                    op = {
                        "tirx.LT": operator.lt,
                        "tirx.LE": operator.le,
                        "tirx.GT": operator.gt,
                        "tirx.GE": operator.ge,
                        "tirx.EQ": operator.eq,
                        "tirx.NE": operator.ne,
                        "tirx.And": lambda x, y: bool(x) and bool(y),
                        "tirx.Or": lambda x, y: bool(x) or bool(y),
                        "tirx.Not": lambda x, y: not x,
                    }[k]
                    result = Address(int(op(a.base, b.base if b else None)))
            elif k in COMPARE:
                lo, hi = self.bounds(a.plus(b, -1))
                checks = {
                    "tirx.LT": (hi < 0, lo >= 0),
                    "tirx.LE": (hi <= 0, lo > 0),
                    "tirx.GT": (lo > 0, hi <= 0),
                    "tirx.GE": (lo >= 0, hi < 0),
                    "tirx.EQ": (lo == hi == 0, hi < 0 or lo > 0),
                    "tirx.NE": (hi < 0 or lo > 0, lo == hi == 0),
                }
                yes, no = checks[k]
                if not (yes or no):
                    raise SpecializationRequired(
                        f"IR#{ref}: predicate needs a partitioned launch/loop domain", (a, b)
                    )
                result = Address(int(yes))
            elif k in ("tirx.Min", "tirx.Max"):
                lo, hi = self.bounds(a.plus(b, -1))
                if hi <= 0:
                    result = a if k == "tirx.Min" else b
                elif lo >= 0:
                    result = b if k == "tirx.Min" else a
                else:
                    raise SpecializationRequired(f"IR#{ref}: min/max changes branch over domain", (a, b))
            else:
                raise SpecializationRequired(
                    f"IR#{ref}: non-affine boolean/min/max", (a,) if b is None else (a, b)
                )
        elif k == "tirx.Call" and ir.call(ref)[0] == "tl.ppu_to_uniform_b32":
            result = self.scalar(ir.call(ref)[1][0], env.get("uniform", env))
        elif k == "tirx.Call" and ir.call(ref)[0] in BIT_OPERATORS:
            name, args = ir.call(ref)
            result = Address(BIT_OPERATORS[name](*(self.constant(a, env) for a in args)))
        elif k in ("tirx.Select", "tirx.Call"):
            if k == "tirx.Select":
                args = [d["condition"], d["true_value"], d["false_value"]]
            else:
                name, args = ir.call(ref)
                require(name == "tirx.if_then_else" and len(args) == 3, "unsupported scalar call")
            result = self.scalar(args[1] if self.constant(args[0], env) else args[2], env)
        elif k in ("tirx.Add", "tirx.Sub", "tirx.Mul", "tirx.FloorDiv", "tirx.FloorMod"):
            a, b = self.scalar(d["a"], env), self.scalar(d["b"], env)
            if k in ("tirx.Add", "tirx.Sub"):
                result = a.plus(b, 1 if k == "tirx.Add" else -1)
            elif k == "tirx.Mul":
                if b.shift == ZERO:
                    result = a.scale(b.base)
                elif a.shift == ZERO:
                    result = b.scale(a.base)
                else:
                    raise SpecializationRequired(f"IR#{ref}: non-affine address product", (a, b))
            else:
                if a.shift == b.shift == ZERO:
                    require(b.base != 0, "integer division by zero")
                    result = Address(a.base // b.base if k.endswith("FloorDiv") else a.base % b.base)
                    dtype = d.get("dtype", "int64")
                    return Address(int(typed_integer(result.base, dtype)))
                low, high = self.bounds(a)
                if b.shift == ZERO and b.base > 0 and low // b.base == high // b.base:
                    quotient = low // b.base
                    result = (
                        Address(quotient)
                        if k.endswith("FloorDiv")
                        else a.plus(Address(quotient * b.base), -1)
                    )
                    return result
                if b.shift != ZERO or b.base <= 0 or any(c % b.base for c in a.shift):
                    raise SpecializationRequired(f"IR#{ref}: divided outer-loop or CTA address", (a, b))
                result = (
                    Address(a.base // b.base, tuple(c // b.base for c in a.shift))
                    if k.endswith("FloorDiv")
                    else Address(a.base % b.base)
                )
        else:
            self.fail(ref, "unsupported/dynamic scalar address or predicate")
        dtype = d.get("dtype", "int64")
        if result.shift == ZERO and (dtype in INTEGER_TYPES or dtype == "bool"):
            wrapped = int(typed_integer(result.base, dtype))
            return result if wrapped == result.base else Address(wrapped)
        if dtype.startswith(("int", "uint")) and "x" not in dtype:
            bits = int(dtype[4:] if dtype.startswith("uint") else dtype[3:])
            lo, hi = self.bounds(result)
            limit = (
                (0, 2**bits - 1) if dtype.startswith("uint") else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
            )
            if not limit[0] <= lo <= hi <= limit[1]:
                raise SpecializationRequired(f"IR#{ref}: integer arithmetic wraps {dtype}", (result,))
        return result

    def constant(self, ref, env):
        result = self.scalar(ref, env)
        if result.shift != ZERO:
            raise SpecializationRequired(f"IR#{ref}: nonconstant extent or encoding", (result,))
        return result.base

    def binding_context(self, lexical, context):
        return {
            **lexical,
            **{
                k: v
                for k, v in context.items()
                if k in ("tid", "uniform", "vector_index") or k in self.axes.values()
            },
        }

    def integer_location(self, access, env):
        buffer = self.ir.data(access["buffer"])
        dtype, pack = dtype_shape(buffer["dtype"])
        require(dtype in INTEGER_TYPES or dtype == "bool", "noninteger control value")
        shape = [self.constant(r, env) for r in self.ir.data(buffer["shape"])]
        strides = [self.constant(r, env) for r in self.ir.data(buffer["strides"])] or [
            prod(shape[i + 1 :]) for i in range(len(shape))
        ]
        offset = self.constant(buffer["elem_offset"], env)
        for ref, extent, stride in zip(self.ir.data(access["indices"]), shape, strides):
            if self.ir.kind(ref) == "tirx.Ramp":
                ref = self.ir.data(ref)["base"]
            value = self.constant(ref, env)
            require(0 <= value < extent, "integer address outside buffer")
            offset += value * stride
        return buffer["data"], offset * pack + env.get("vector_index", 0)

    def bound_view(self, bound, contexts):
        return self.bound_views((bound, context) for context in contexts)[0]

    def bound_views(self, bindings):
        ranges = defaultdict(list)
        for bound, context in bindings:
            index = bound.index(context)
            if bound.thread_offsets is not None:
                require(index in bound.thread_offsets, "bound value read outside its producing thread domain")
                start = bound.thread_offsets[index]
            else:
                start = bound.offset + index * bound.bytes_per_thread
            ranges[bound.allocation].append((start, start + bound.bytes_per_thread))
        return [self.binding_view(allocation, union(spans)) for allocation, spans in ranges.items()]

    def binding_view(self, allocation, spans):
        key = (allocation, tuple(spans))
        if key not in self.view_keys:
            name = "v" + str(len(self.views))
            self.view_keys[key] = name
            self.views[name] = dict(
                allocation=allocation,
                offset=0,
                shape=[byte_count(spans)],
                dtype="uint8",
                ranges=[list(s) for s in spans],
                shift=list(ZERO),
            )
            self.view_layers[name] = [(1, list(spans))]
        return self.view_keys[key]

    def has_value_storage(self, ref, env):
        k, d = self.ir.kind(ref), self.ir.data(ref)
        if k in ("ir.IntImm", "ir.FloatImm", "tirx.StringImm"):
            return False
        if k == "tirx.BufferLoad":
            return True
        if k == "tirx.Var":
            value = env.get(ref)
            return isinstance(value, BoundValue) or (
                isinstance(value, tuple) and self.has_value_storage(value[1], value[2])
            )
        if k == "tirx.Call":
            children = self.ir.call(ref)[1]
        elif k == "tirx.Shuffle":
            children = self.ir.data(d["vectors"])
        else:
            children = [
                d[key]
                for key in ("a", "b", "value", "condition", "true_value", "false_value")
                if key in d and type(d[key]) == int and k not in ("ir.IntImm", "ir.FloatImm")
            ]
        return any(self.has_value_storage(child, env) for child in children)

    def has_external_memory(self, ref, env):
        kind, data = self.ir.kind(ref), self.ir.data(ref)
        if kind in ("ir.IntImm", "ir.FloatImm", "tirx.StringImm"):
            return False
        if kind == "tirx.BufferLoad":
            return self.scope(self.ir.data(data["buffer"])["data"]) != "local"
        if kind == "tirx.Var":
            binding = env.get(ref)
            return isinstance(binding, tuple) and self.has_external_memory(binding[1], binding[2])
        if kind == "tirx.Call":
            children = self.ir.call(ref)[1]
        elif kind == "tirx.Shuffle":
            children = self.ir.data(data["vectors"])
        else:
            children = [
                data[key]
                for key in ("a", "b", "value", "condition", "true_value", "false_value")
                if key in data
            ]
        return any(self.has_external_memory(child, env) for child in children)

    def bind_value(self, ref, var, value, env):
        self.address_reads = set()
        self.select_controls([env])
        if self.ir.kind(value) == "tirx.Var" and isinstance(env.get(value), BoundValue):
            env[var] = env[value]
            return
        if not self.has_value_storage(value, env):
            env[var] = ("expression", value, dict(env))
            return
        contexts = self.contexts([env])
        if not contexts:
            return
        dtype, width = dtype_shape(self.ir.data(var)["dtype"])
        name = "binding" + str(len(self.allocations))
        size = (ELEMENT_BITS[dtype] * width + 7) // 8
        self.allocations[name] = dict(
            storage="register", bytes=size * self.width, slots=1, lane_stride=size * self.width
        )
        bound = BoundValue(name, size, {})
        operations, reads = [], set()
        self.expression_writes, self.expression_barrier = set(), False
        deps = self.expression(value, contexts, operations, reads)
        if not deps:
            self.add_operation(
                operations,
                "vector",
                op="move",
                dtype=dtype,
                elements=len(contexts) * width,
                grain_mode="lowered",
            )
        if dtype in INTEGER_TYPES or dtype == "bool":
            for context in contexts:
                for lane in range(width):
                    try:
                        bound.values[context["tid"], lane] = self.scalar(
                            value, {**context, "vector_index": lane}
                        )
                    except SpecializationRequired as error:
                        bound.values[context["tid"], lane] = error
                    except (ValueError, KeyError):
                        pass
        self.emit(
            ref,
            operations,
            reads | self.address_reads,
            {self.bound_view(bound, contexts)} | self.expression_writes,
            barrier=self.expression_barrier,
        )
        env[var] = bound

    def scope(self, ptr):
        if ptr in self.ir.tensors:
            return "global"
        return self.ir.data(self.ir.data(self.ir.data(ptr)["type_annotation"])["storage_scope"])

    def pointer(self, ptr, env):
        if ptr in self.aliases:
            return self.aliases[ptr]
        if self.ir.kind(ptr) == "tirx.Call":
            name, args = self.ir.call(ptr)
            require(
                name == "tirx.handle_add_byte_offset" and len(args) == 2, "unsupported pointer expression"
            )
            base, offset = self.pointer(args[0], env)
            return base, offset + self.constant(args[1], env)
        return ptr, 0

    def thread_env(self, env, tid, uniform=None):
        def coordinates(thread):
            x = thread % self.thread_shape[0]
            y = thread // self.thread_shape[0] % self.thread_shape[1]
            z = thread // prod(self.thread_shape[:2])
            return x, y, z

        result = dict(env)
        # A context belongs to one statement evaluation. Never copy cached
        # addresses when changing its thread or re-entering a loop statement.
        result["__scalar_memo"] = {}
        require(
            self.lanes == 1 or self.thread_shape[1:] == [1, 1],
            "independent reduction groups require linear thread layout",
        )
        for axis, value in zip("xyz", coordinates(tid)):
            if "threadIdx." + axis in self.axes:
                shift = (0, 0, 0, 0, self.width) if self.lanes > 1 and axis == "x" else ZERO
                result[self.axes["threadIdx." + axis]] = Address(value, shift)
        result["tid"] = tid
        if tid % 32:
            result["uniform"] = uniform if uniform is not None else self.thread_env(env, tid // 32 * 32)
        return result

    def contexts(self, environments, collective=False):
        result = []
        for domain, env in enumerate(environments):
            uniform = {}
            for thread in self.participants(env):
                if collective and thread % 32:
                    continue
                warp_start = thread // 32 * 32
                if warp_start not in uniform:
                    uniform[warp_start] = self.thread_env(env, warp_start)
                context = (
                    self.thread_env(env, thread, uniform[warp_start])
                    if thread != warp_start
                    else dict(uniform[warp_start])
                )
                context["__domain"] = domain
                result.append(context)
        return result

    def participants(self, env):
        return [
            thread
            for thread in range(self.width)
            if (self.capture_warp is None or thread // 32 == self.capture_warp)
            and ("__active" not in env or thread in env["__active"])
        ]

    def select_controls(self, environments):
        self.active_controls = {r for env in environments for r in env.get("__controls", ())}

    def record_async(self, region, contexts):
        if self.capture is not None:
            return  # An analysis sample must not commit asynchronous group state.
        owners = {ctx["tid"] // 32 for ctx in contexts}
        self.async_owners[region] = owners
        for warp in owners:
            self.pending_async[warp].append(region)
        self.async_regions.add(region)
        self.unwaited_async.add(region)

    def prove_chunks(self, name, ref, environments, emitter, initial_values=None):
        """Re-evaluate bounded address geometry, never create per-warp DAG nodes.

        Warp groups here only define an independent data partition; they do not
        introduce issue scheduling or persistent runtime state per warp.
        """
        if self.capture is not None or self.width % 32:
            return
        template = next(t for t in self.templates if t["id"] == name)
        if template["chunks"] != 1:
            return
        if any(
            op["kind"] not in ("vector", "port", "cube", "memory") or op.get("op", "").startswith("shuffle")
            for op in template["operations"]
        ):
            return
        strategies = []
        if self.width > 32:
            strategies.append([(warp, environments) for warp in range(self.width // 32)])
        count = next((n for n in range(min(32, len(environments)), 1, -1) if len(environments) % n == 0), 1)
        if count > 1:
            size = len(environments) // count
            strategies.append([(None, environments[i : i + size]) for i in range(0, len(environments), size)])
        from gtsim_region_pipeline import conflicts, operation_shape

        for strategy in strategies:
            chunks = []
            previous_values = self.integer_values
            try:
                for warp, domain in strategy:
                    self.integer_values = dict(previous_values if initial_values is None else initial_values)
                    self.capture, self.capture_warp = [], warp
                    emitter(ref, domain)
                    if len(self.capture) != 1:
                        return
                    chunks.append(self.capture[0])
            finally:
                self.capture = self.capture_warp = None
                self.integer_values = previous_values
            if all(
                operation_shape(c["operations"]) == operation_shape(chunks[0]["operations"])
                for c in chunks[1:]
            ) and not any(
                conflicts(dict(views=self.views), a, b, iterations=self.extents[3])
                for i, a in enumerate(chunks)
                for j, b in enumerate(chunks)
                if i != j
            ):
                self.stream_candidates[name] = chunks
                return

    def geometry(self, ptr, starts, width, groups=None, access_bytes=None):
        """One proven translation for a sparse union of byte ranges."""
        require(starts, "empty access")
        shifts = {a.shift for a in starts}
        if len(shifts) != 1:
            raise SpecializationRequired("access has nonuniform outer-domain translation", starts)
        shift = next(iter(shifts))
        ranges = union((a.base, a.base + width) for a in starts)
        alloc = "global" + str(self.ir.tensors[ptr]) if ptr in self.ir.tensors else "buffer" + str(ptr)
        lo, hi = self.bounds(Address(ranges[0][0], shift))[0], self.bounds(Address(ranges[-1][1], shift))[1]
        require(lo >= 0, "negative accessed address")
        if ptr in self.ir.tensors:
            if ptr in self.global_sizes:
                require(hi <= self.global_sizes[ptr], "global access outside declared buffer extent")
            else:
                self.proofs.append(
                    f"{alloc}: pointer-only allocation bound inferred from accessed domain, not a declared tensor shape"
                )
            self.allocations.setdefault(alloc, dict(storage="global", bytes=0, slots=1, lane_stride=0))
            self.allocations[alloc]["bytes"] = max(
                self.allocations[alloc]["bytes"], self.global_sizes.get(ptr, hi), hi
            )
        else:
            if not all(c == 0 or n == 1 or axis == 3 for axis, (c, n) in enumerate(zip(shift, self.extents))):
                raise SpecializationRequired(
                    f"local/shared address needs a specialized domain: {alloc}", starts
                )
            require(hi <= self.allocations[alloc]["bytes"], "local/shared access outside allocation")
        # A native vector request coalesces duplicate lane bytes within one
        # warp/sub-operation, but not across instructions or warps. Keep that
        # distinction while storing only interval multiplicities, not nodes.
        events = Counter()
        if groups is None:
            for start in starts:
                events[start.base] += 1
                events[start.base + width] -= 1
        else:
            requests = defaultdict(list)
            grain = access_bytes or width
            for group, start in zip(groups, starts):
                for part in range(0, width, grain):
                    requests[group, part // grain].append(
                        (start.base + part, start.base + min(width, part + grain))
                    )
            for request in requests.values():
                for begin, end in union(request):
                    events[begin] += 1
                    events[end] -= 1
        layers, depth = {}, 0
        coordinates = sorted(events)
        for begin, end in zip(coordinates, coordinates[1:]):
            depth += events[begin]
            if begin < end and depth:
                layers.setdefault(depth, []).append((begin, end))
        layers = [(count, union(spans)) for count, spans in sorted(layers.items())]
        logical_bytes = len(starts) * width
        key = (
            alloc,
            tuple(ranges),
            shift,
            tuple((count, tuple(spans)) for count, spans in layers),
            logical_bytes,
        )
        if key not in self.view_keys:
            name = "v" + str(len(self.views))
            self.view_keys[key] = name
            self.views[name] = dict(
                allocation=alloc,
                offset=0,
                shape=[byte_count(ranges)],
                dtype="uint8",
                ranges=[list(r) for r in ranges],
                shift=list(shift),
            )
            self.view_layers[name] = layers
            self.view_logical_bytes[name] = logical_bytes
        return self.view_keys[key]

    def buffer_access(self, stmt, environments):
        ir = self.ir
        buffer = ir.data(stmt["buffer"])
        dtype, width = dtype_shape(
            stmt.get(
                "dtype",
                (
                    ir.data(stmt.get("value", 0)).get("dtype", buffer["dtype"])
                    if stmt.get("value")
                    else buffer["dtype"]
                ),
            )
        )
        require(dtype in ELEMENT_BITS, "unsupported buffer dtype")
        buffer_dtype, pack = dtype_shape(buffer["dtype"])
        require(dtype == buffer_dtype, "buffer access dtype disagrees with its storage view")
        bits = ELEMENT_BITS[dtype]
        ptr, base = self.pointer(buffer["data"], environments[0])
        if ptr in ir.tensors:
            require(ir.types[ptr] == dtype, "unsupported reinterpreted global buffer")
        shape = [self.constant(x, environments[0]) for x in ir.data(buffer["shape"])]
        strides = [self.constant(x, environments[0]) for x in ir.data(buffer["strides"])] or [
            prod(shape[i + 1 :]) for i in range(len(shape))
        ]
        indices = ir.data(stmt["indices"])
        require(
            shape
            and len(indices) == len(shape) == len(strides)
            and min(shape) > 0
            and min(strides) > 0
            and not stmt.get("predicate"),
            "masked/rank-changing access needs a partition proof",
        )
        starts, sizes = [], set()
        for env in environments:
            offset = Address(self.constant(buffer["elem_offset"], env))
            lanes = 1
            for ref, extent, stride in zip(indices, shape, strides):
                if ir.kind(ref) == "tirx.Ramp":
                    ramp = ir.data(ref)
                    lanes = self.constant(ramp["lanes"], env)
                    require(self.constant(ramp["stride"], env) * stride == 1, "non-contiguous vector ramp")
                    ref = ramp["base"]
                value = self.scalar(ref, env)
                lo, hi = self.bounds(value)
                require(0 <= lo and hi + lanes <= extent, "buffer index outside declared shape")
                offset = offset.plus(value.scale(stride))
            require(lanes * pack == width, "buffer value/ramp widths disagree")
            bit_offset = offset.scale(bits * pack)
            if any(step % 8 for step in bit_offset.shift):
                raise SpecializationRequired(
                    "packed buffer translation changes byte alignment", (bit_offset,)
                )
            physical_width = (bit_offset.base % 8 + width * bits + 7) // 8
            if "value" in stmt and self.scope(ptr) != "local":
                require(
                    bit_offset.base % 8 == 0 and width * bits % 8 == 0,
                    "partial-byte packed store requires read-modify-write",
                )
            start = Address(bit_offset.base // 8, tuple(step // 8 for step in bit_offset.shift)).plus(
                Address(base)
            )
            if self.scope(ptr) == "local":
                start = start.plus(Address(env["tid"] * self.local_sizes[ptr]))
            starts.append(start)
            sizes.add(physical_width)
        require(len(sizes) == 1, "packed transfer requires uniform byte footprints")
        physical_width = sizes.pop()
        groups = (
            [(env.get("__domain", 0), env["tid"] // 32) for env in environments]
            if ptr in ir.tensors
            else None
        )
        view = self.geometry(ptr, starts, physical_width, groups, max(4, (bits + 7) // 8) if groups else None)
        self.access_widths[view] = physical_width
        return view, dtype, width

    def access_ptr(self, ref, env, mode):
        name, args = self.ir.call(ref)
        require(
            name == "tirx.tvm_access_ptr" and len(args) == 5 and self.constant(args[4], env) == mode,
            "unsupported intrinsic access pointer",
        )
        dtype = self.ir.data(args[0])["dtype"]
        annotation, annotation_args = self.ir.call(args[0])
        require(
            annotation == "tirx.type_annotation"
            and not annotation_args
            and dtype in ELEMENT_BITS
            and ELEMENT_BITS[dtype] >= 8,
            "intrinsic pointer requires a byte-addressable type annotation",
        )
        ptr, base = self.pointer(args[1], env)
        return (
            ptr,
            self.scalar(args[2], env).scale(ELEMENT_BITS[dtype] // 8).plus(Address(base)),
            self.constant(args[3], env),
            dtype,
        )

    def add_operation(self, operations, kind, depends=(), **work):
        name = "o" + str(len(operations))
        operations.append(dict(id=name, kind=kind, depends=list(dict.fromkeys(depends)), **work))
        return name

    def memory_operation(
        self,
        operations,
        view,
        write=False,
        depends=(),
        atomic=False,
        request_bytes=None,
        executed_bytes=None,
        path=None,
    ):
        v = self.views[view]
        a = self.allocations[v["allocation"]]
        if a["storage"] == "register":
            return None
        if a["storage"] == "tsm":
            return self.add_operation(
                operations, "port", depends, port="TSM", bytes=executed_bytes or byte_count(v["ranges"])
            )
        layers = [(1, v["ranges"])] if executed_bytes is None else self.view_layers[view]
        require(
            executed_bytes is None or executed_bytes == self.view_logical_bytes[view],
            "global access geometry does not conserve logical lane bytes",
        )
        require(
            not write
            or v["allocation"] not in {"global" + str(self.ir.tensors[p]) for p in self.ir.readonly},
            "write to read-only parameter",
        )
        require(request_bytes is not None, "global request geometry is required")
        terminals = []
        for index, (repeat, ranges) in enumerate(layers):
            result = self.add_operation(
                operations,
                "memory",
                depends,
                access="atomic_add" if atomic else "write" if write else "read",
                allocation=v["allocation"],
                ranges=ranges,
                shift=v["shift"],
                path=path or ("l2" if atomic else "kvd"),
                request_bytes=request_bytes,
                repeat=repeat,
                logical_bytes=(
                    (executed_bytes if executed_bytes is not None else byte_count(v["ranges"]))
                    if index == 0
                    else 0
                ),
            )
            terminals.append(result)
            if write:
                depends = [result]
        if not write and len(terminals) > 1:
            return self.add_operation(
                operations, "delay", terminals, cycles=0, source="independent read ranges complete"
            )
        return result

    def expression(self, ref, contexts, operations, reads):
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        dtype, width = dtype_shape(d["dtype"])
        if kind == "tirx.BufferLoad":
            view, _, _ = self.buffer_access(d, contexts)
            reads.add(view)
            size = self.access_widths[view]
            op = self.memory_operation(
                operations,
                view,
                request_bytes=size * min(32, self.width),
                executed_bytes=size * len(contexts),
            )
            return [op] if op else []
        if kind in ("ir.IntImm", "ir.FloatImm"):
            return []
        if kind == "tirx.Var":
            # A logical domain can contain distinct lexical bindings of the
            # same IR variable. Resolve every element before batching its work.
            expressions, bound_values = defaultdict(list), []
            for context in contexts:
                binding = context.get(ref)
                if isinstance(binding, tuple) and binding[0] == "expression":
                    expressions[binding[1]].append(self.binding_context(binding[2], context))
                elif isinstance(binding, BoundValue):
                    bound_values.append((binding, context))
                else:
                    self.scalar(ref, context)
            reads.update(self.bound_views(bound_values))
            return [
                dep
                for value, domain in expressions.items()
                for dep in self.expression(value, domain, operations, reads)
            ]
        if kind == "tirx.Broadcast":
            return self.expression(d["value"], contexts, operations, reads)
        if kind == "tirx.Cast":
            deps = self.expression(d["value"], contexts, operations, reads)
            src = dtype_shape(ir.data(d["value"])["dtype"])[0]
            return [
                self.add_operation(
                    operations,
                    "vector",
                    deps,
                    op="cast_bf16" if (src, dtype) == ("float32", "bfloat16") else "cast",
                    dtype=src,
                    output_dtype=dtype,
                    conversion_pack=width,
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
            ]
        if kind in BINARY_VALUES:
            deps = self.expression(d["a"], contexts, operations, reads) + self.expression(
                d["b"], contexts, operations, reads
            )
            return [
                self.add_operation(
                    operations,
                    "vector",
                    deps,
                    op=BINARY_VALUES[kind],
                    dtype=dtype,
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
            ]
        if kind in COMPARE or kind in ("tirx.And", "tirx.Or", "tirx.Not"):
            args = [d[k] for k in (("a",) if kind == "tirx.Not" else ("a", "b"))]
            deps = [p for a in args for p in self.expression(a, contexts, operations, reads)]
            work_type = dtype_shape(ir.data(args[0])["dtype"])[0] if kind in COMPARE else "bool"
            return [
                self.add_operation(
                    operations,
                    "vector",
                    deps,
                    op="compare" if kind in COMPARE else "bitwise",
                    dtype=work_type,
                    output_dtype="bool",
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
            ]
        if kind == "tirx.Select":
            return self.select_expression(
                d["condition"],
                d["true_value"],
                d["false_value"],
                dtype,
                width,
                contexts,
                operations,
                reads,
                False,
            )
        if kind == "tirx.Shuffle":
            vectors = ir.data(d["vectors"])
            lengths = [dtype_shape(ir.data(v)["dtype"])[1] for v in vectors]
            indices = [self.constant(i, contexts[0]) for i in ir.data(d["indices"])]
            require(
                len(indices) == width and all(0 <= i < sum(lengths) for i in indices),
                "invalid shuffle indices",
            )
            deps, offset = [], 0
            for v, length in zip(vectors, lengths):
                if any(offset <= i < offset + length for i in indices):
                    deps.extend(self.expression(v, contexts, operations, reads))
                offset += length
            return [
                self.add_operation(
                    operations,
                    "vector",
                    deps,
                    op="move",
                    dtype=dtype,
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
            ]
        if kind == "tirx.Call":
            name, args = ir.call(ref)
            if name == "tl.infinity":
                require(len(args) == 1 and ir.scalar(args[0], {}) == dtype, "invalid infinity constant")
                return []
            if name == "tirx.reinterpret":
                src, lanes = dtype_shape(ir.data(args[0])["dtype"])
                require(
                    len(args) == 1 and ELEMENT_BITS[src] * lanes == ELEMENT_BITS[dtype] * width,
                    "reinterpret changes storage width",
                )
                return self.expression(args[0], contexts, operations, reads)
            if name == "tirx.if_then_else":
                require(len(args) == 3, "invalid conditional expression")
                return self.select_expression(*args, dtype, width, contexts, operations, reads, True)
            if name == "tl.clamp":
                require(len(args) == 3, "invalid clamp arguments")
                values = [self.expression(a, contexts, operations, reads) for a in args]
                lower = self.add_operation(
                    operations,
                    "vector",
                    values[0] + values[1],
                    op="max",
                    dtype=dtype,
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
                return [
                    self.add_operation(
                        operations,
                        "vector",
                        [lower] + values[2],
                        op="min",
                        dtype=dtype,
                        elements=len(contexts) * width,
                        grain_mode="lowered",
                    )
                ]
            if name == "tirx.sigmoid":
                require(len(args) == 1 and dtype == "float32", "unsupported sigmoid type/arguments")
                deps = self.expression(args[0], contexts, operations, reads)
                for opcode in ("sub", "exp", "add", "div"):
                    deps = [
                        self.add_operation(
                            operations,
                            "vector",
                            deps,
                            op=opcode,
                            dtype=dtype,
                            elements=len(contexts) * width,
                            grain_mode="lowered",
                        )
                    ]
                return deps
            if name in BIT_OPERATORS:
                require(len(args) == 2 and dtype in INTEGER_TYPES, "invalid bit operation")
                deps = [p for a in args for p in self.expression(a, contexts, operations, reads)]
                return [
                    self.add_operation(
                        operations,
                        "vector",
                        deps,
                        op="shift" if name.startswith("tirx.shift_") else "bitwise",
                        dtype=dtype,
                        elements=len(contexts) * width,
                        grain_mode="lowered",
                    )
                ]
            math = {name: op for name, (op, _) in FLOAT_CALLS.items()}
            if name in math:
                require(len(args) == FLOAT_CALLS[name][1], "invalid math argument count")
                deps = [p for a in args for p in self.expression(a, contexts, operations, reads)]
                return [
                    self.add_operation(
                        operations,
                        "vector",
                        deps,
                        op=math[name],
                        dtype=dtype,
                        elements=len(contexts) * width,
                        grain_mode="lowered",
                    )
                ]
            if name == "tirx.call_extern" and ir.kind(args[0]) == "tirx.StringImm":
                match = ALLREDUCE.fullmatch(ir.data(ir.data(args[0])["value"]))
                if match:
                    reducer, span, stride, offset = match.groups()
                    span, stride, offset = int(span), int(stride), int(offset)
                    require(
                        dtype == "float32"
                        and width == 1
                        and span <= 1024
                        and 0 < stride <= span
                        and span & (span - 1) == 0
                        and stride & (stride - 1) == 0,
                        "unsupported reduction participation map",
                    )
                    require(
                        len(args) == (3 if span // 2 >= 32 and span // 2 >= stride else 2),
                        "invalid AllReduce operand count",
                    )
                    for ctx in contexts:
                        active = ctx.get("__active", frozenset(range(self.width)))
                        start = ctx["tid"] // 32 * 32
                        require(
                            all(t in active for t in range(start, start + 32)),
                            "AllReduce requires full participating warps",
                        )
                    deps = self.expression(args[1], contexts, operations, reads)
                    distance = span // 2
                    while distance >= stride:
                        if distance >= 32:
                            require(
                                len(args) == 3 and self.lanes == 1 and self.thread_shape[1:] == [1, 1],
                                "cross-warp reduction requires a uniform CTA workspace",
                            )
                            require(
                                offset == 0
                                and all(
                                    len(ctx.get("__active", range(self.threads))) == self.threads
                                    for ctx in contexts
                                ),
                                "cross-warp AllReduce requires a uniform full CTA",
                            )
                            workspaces = {}
                            rows = defaultdict(set)
                            addresses = []
                            for ctx in contexts:
                                ptr, workspace_offset, extent, typ = self.access_ptr(args[2], ctx, 3)
                                require(
                                    typ == "float32"
                                    and 0 <= ctx["tid"] - offset < extent
                                    and self.scope(ptr) in ("shared", "shared.dyn"),
                                    "invalid reduction workspace",
                                )
                                domain = ctx["__domain"]
                                value = (ptr, workspace_offset)
                                require(
                                    workspaces.setdefault(domain, value) == value,
                                    "nonuniform reduction workspace within a CTA",
                                )
                                row = ctx["tid"] - offset
                                rows[domain].add(row)
                                addresses.append(workspace_offset.plus(Address(row * 4)))
                            require(
                                len({ptr for ptr, _ in workspaces.values()}) == 1,
                                "inconsistent reduction workspace allocation",
                            )
                            require(
                                all(all(row ^ distance in group for row in group) for group in rows.values()),
                                "cross-warp AllReduce has an absent partner",
                            )
                            workspace = self.geometry(ptr, addresses, 4)
                            self.expression_writes.add(workspace)
                            self.expression_barrier = True
                            before = self.add_operation(
                                operations,
                                "delay",
                                deps,
                                cycles=1,
                                source="cta_barrier_result_latency_cycles; resolved by CLI profile",
                            )
                            store = self.add_operation(
                                operations, "port", [before], port="TSM", bytes=len(contexts) * 4
                            )
                            sync = self.add_operation(
                                operations,
                                "delay",
                                [store],
                                cycles=1,
                                source="cta_barrier_result_latency_cycles; resolved by CLI profile",
                            )
                            shuffle = self.add_operation(
                                operations, "port", [sync], port="TSM", bytes=len(contexts) * 4
                            )
                        else:
                            shuffle = self.add_operation(
                                operations,
                                "vector",
                                deps,
                                op="shuffle_xor",
                                dtype="float32",
                                elements=len(contexts),
                                grain_mode="lowered",
                            )
                        deps = [
                            self.add_operation(
                                operations,
                                "vector",
                                [shuffle],
                                op={"Sum": "add", "Max": "max", "Min": "min"}[reducer],
                                dtype="float32",
                                elements=len(contexts),
                                grain_mode="lowered",
                            )
                        ]
                        distance //= 2
                    return deps
        self.fail(ref, "unsupported value operation; whole-case fallback required")

    def select_expression(self, condition, then, otherwise, dtype, width, contexts, operations, reads, short):
        deps = self.expression(condition, contexts, operations, reads)
        groups = [contexts, contexts]
        if short:
            # Predicate evaluation is needed only to suppress real memory work.
            # Unresolved floating predicates with local-only values execute both
            # arithmetic branches, matching the fine semantic interpreter.
            try:
                flags = [bool(self.constant(condition, env)) for env in contexts]
                groups = [
                    [env for env, flag in zip(contexts, flags) if flag == truth] for truth in (True, False)
                ]
            except SpecializationRequired:
                raise
            except (ValueError, KeyError):
                require(
                    not self.has_external_memory(then, contexts[0])
                    and not self.has_external_memory(otherwise, contexts[0]),
                    "conditional memory requires a resolved predicate",
                )
        for ref, active in zip((then, otherwise), groups):
            if active:
                deps.extend(self.expression(ref, active, operations, reads))
        return [
            self.add_operation(
                operations,
                "vector",
                deps,
                op="select",
                dtype=dtype,
                elements=len(contexts) * width,
                grain_mode="lowered",
            )
        ]

    def emit_store(self, ref, environments):
        d = self.ir.data(ref)
        dtype = dtype_shape(self.ir.data(d["buffer"])["dtype"])[0]
        integer = dtype in INTEGER_TYPES or dtype == "bool"
        initial_values = dict(self.integer_values) if integer else None
        samples = final_values = None
        if integer and len(environments) > 1:
            # First derive each iteration using its actual incoming state.
            # Compare with the initial-state interpretation before allowing the
            # existing aggregate expression/address builder to be used at all.
            samples, final_values = self.capture_iterations(ref, environments, self.emit_store)
            stationary, _ = self.capture_iterations(ref, environments, self.emit_store, advance=False)
            if samples != stationary:
                for env in environments:
                    self.emit_store(ref, [env])
                return
        self.address_reads = set()
        self.select_controls(environments)
        contexts = self.contexts(environments)
        if not contexts:
            return
        operations = []
        reads = set()
        self.expression_writes = set()
        self.expression_barrier = False
        dest, dtype, width = self.buffer_access(d, contexts)
        deps = self.expression(d["value"], contexts, operations, reads)
        destination_storage = self.allocations[self.views[dest]["allocation"]]["storage"]
        if not deps and (destination_storage == "register" or not reads):
            deps = [
                self.add_operation(
                    operations,
                    "vector",
                    op="move" if reads else "fill",
                    dtype=dtype,
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
            ]
        self.memory_operation(
            operations,
            dest,
            True,
            deps,
            request_bytes=self.access_widths[dest] * min(32, self.width),
            executed_bytes=len(contexts) * self.access_widths[dest],
        )
        # Unique destinations rule out WAW, but not cross-element RAW/WAR.
        # Prove per-iteration footprints before folding a statement domain.
        recurrence = False
        if len(environments) > 1:
            written = {dest} | self.expression_writes
            read_allocations = {self.views[v]["allocation"] for v in reads | self.address_reads}
            possible_alias = (
                self.expression_barrier
                or byte_count(self.views[dest]["ranges"]) != len(contexts) * self.access_widths[dest]
                or bool(self.expression_writes)
                or any(self.views[v]["allocation"] in read_allocations for v in written)
            )
            if possible_alias:
                if samples is None:
                    samples, _ = self.capture_iterations(ref, environments, self.emit_store)
                recurrence = not self.independent_iterations(samples)
        if recurrence and (
            self.capture is not None
            or any(op["kind"] != "vector" for op in operations)
            or any(op["elements"] % len(environments) for op in operations)
            or not self.uniform_recurrence(samples, operations)
        ):
            # A nonuniform or memory-carrying recurrence remains a sequence of
            # aggregate statements. It is never labelled independent streaming.
            for env in environments:
                self.emit_store(ref, [env])
            return
        emitted = self.emit(
            ref,
            operations,
            reads | self.address_reads,
            {dest} | self.expression_writes,
            barrier=self.expression_barrier,
        )
        if integer:
            if final_values is not None:
                self.integer_values = final_values
            else:
                self.update_integer_values(d, environments, width)
        if self.capture is not None:
            return
        if recurrence:
            template = self.templates[-1]
            template.update(
                chunks=len(environments),
                execution="stream",
                recurrence="first_result",
                evidence=f"IR#{ref}: sequential register recurrence across the bounded inner domain",
                operations=[dict(op, elements=op["elements"] // len(environments)) for op in operations],
            )
        temporaries = []
        for op in operations:
            if op["kind"] == "vector":
                temporaries.append(op["elements"] * ELEMENT_BITS[op.get("output_dtype", op["dtype"])] // 8)
            elif op["kind"] == "memory" and op["access"] == "read":
                temporaries.append(byte_count(op["ranges"]))
        # The final local destination is already in the declared register array.
        if destination_storage == "register" and temporaries:
            temporaries.pop()
        self.temporary_bytes[emitted] = (sum(temporaries) + len(environments) - 1) // len(environments)
        self.prove_chunks(emitted, ref, environments, self.emit_store, initial_values)

    def update_integer_values(self, store, environments, width):
        """Advance known values in order; one vector store reads its pre-state."""
        for env in environments:
            updates = {}
            # Fresh scalar caches are essential after an earlier iteration
            # changed a value used by a predicate, source index or destination.
            for context in self.contexts([env]):
                for index in range(width):
                    local_env = {**context, "vector_index": index}
                    ptr, slot = self.integer_location(store, local_env)
                    if self.scope(ptr) != "local":
                        continue
                    try:
                        value = self.scalar(store["value"], local_env)
                    except SpecializationRequired as error:
                        value = error
                    except (ValueError, KeyError):
                        value = None
                    updates[ptr, context["tid"], slot] = value
            self.integer_values.update(updates)

    def capture_iterations(self, ref, environments, emitter, advance=True):
        """Interpret a domain in isolated value state, without emitting DAG nodes.

        Geometry metadata can be interned, but values, async groups and the
        dependency frontier are not committed by analysis. `advance=False`
        checks whether using the initial state would alter any operation/effect.
        """
        previous_capture = self.capture
        previous_controls = self.active_controls
        previous_reads = self.address_reads
        previous_values = self.integer_values
        previous_writes = getattr(self, "expression_writes", set())
        previous_barrier = getattr(self, "expression_barrier", False)
        samples = []
        self.integer_values = dict(previous_values)
        try:
            for env in environments:
                if not advance:
                    self.integer_values = dict(previous_values)
                self.capture = []
                emitter(ref, [env])
                samples.append(self.capture)
            return samples, self.integer_values
        finally:
            self.capture = previous_capture
            self.active_controls = previous_controls
            self.address_reads = previous_reads
            self.integer_values = previous_values
            self.expression_writes, self.expression_barrier = previous_writes, previous_barrier

    def independent_iterations(self, samples):
        frontier = Dependencies()
        translations = defaultdict(set)
        written = {self.views[v]["allocation"] for group in samples for r in group for v in r["writes"]}
        for index, group in enumerate(samples):
            for region in group:
                if region["barrier"]:
                    return False
                for write, names in ((False, region["reads"]), (True, region["writes"])):
                    for name in names:
                        view = self.views[name]
                        allocation = view["allocation"]
                        if allocation not in written:
                            continue
                        translations[allocation].add(tuple(view.get("shift", ZERO)))
                        if len(translations[allocation]) > 1:
                            # Different symbolic translations need a stronger
                            # proof; retain the explicit statement boundaries.
                            return False
                        spans = [Span((allocation,), lo, hi) for lo, hi in view["ranges"]]
                        if any(
                            parent != index
                            for _, parent in frontier.access(
                                spans, index, write=write, release="D", normalized=True
                            )
                        ):
                            return False
        return True

    def uniform_recurrence(self, samples, aggregate):
        """Only a fixed destination and equal pure-vector DAG form one chain."""
        if any(len(group) != 1 for group in samples):
            return False
        expected = [dict(op, elements=op["elements"] // len(samples)) for op in aggregate]
        destination = None
        for (region,) in samples:
            if region["barrier"] or region["operations"] != expected:
                return False
            writes = sorted(region["writes"])
            if destination is None:
                destination = writes
            elif writes != destination:
                return False
        return True

    def intrinsic(self, ref, environments):
        ir = self.ir
        name, args = ir.call(ir.data(ref)["value"])
        self.address_reads = set()
        self.select_controls(environments)
        if not any(self.participants(env) for env in environments):
            return
        if name not in ("tl.ptx_cp_async", "tirx.ptx_cp_async", "tl.atomic_add_elem_op"):
            for env in environments:
                threads = self.participants(env)
                counts = Counter(t // 32 for t in threads)
                require(all(n == 32 for n in counts.values()), f"unsupported partial-warp collective {name}")
        contexts = self.contexts(environments, True)
        operations = []
        reads = set()
        writes = set()
        self.expression_writes, self.expression_barrier = set(), False
        if name in ("tl.ptx_cp_async", "tirx.ptx_cp_async"):
            require(len(args) in (3, 4), "invalid cp_async argument count")
            if self.in_parameter_loop:
                raise SpecializationRequired("async groups require concrete loop specialization", axes=(3,))
            contexts = self.contexts(environments)
            sources, destinations, zeros = [], [], []
            srcptr = dstptr = None
            shape = None
            commands = set()
            source_groups = []
            for ctx in contexts:
                dst, dst_offset, _, dtype = self.access_ptr(args[0], ctx, 2)
                src, src_offset, _, source_type = self.access_ptr(args[1], ctx, 1)
                size = self.constant(args[2], ctx) * (
                    ELEMENT_BITS[dtype] // 8 if name.startswith("tl.") else 1
                )
                require(
                    size in (4, 8, 16)
                    and source_type == dtype
                    and ir.types.get(src) == dtype
                    and self.scope(dst) in ("shared", "shared.dyn"),
                    "invalid cp_async width/source",
                )
                require(dst_offset.base % size == 0, "unaligned cp_async destination")
                require(shape in (None, (src, dst, size)), "nonuniform cp_async storage/width")
                shape = (src, dst, size)
                active = len(args) == 3 or self.constant(args[3], ctx)
                (destinations if active else zeros).append(dst_offset)
                if active:
                    sources.append(src_offset)
                    commands.add((ctx["__domain"], ctx["tid"] // 32))
                    source_groups.append((ctx["__domain"], ctx["tid"] // 32))
                srcptr, dstptr = src, dst
            if sources:
                source = self.geometry(srcptr, sources, size, source_groups)
                dest = self.geometry(dstptr, destinations, size)
                command = self.add_operation(operations, "copy_command", commands=len(commands))
                memory = self.memory_operation(
                    operations,
                    source,
                    depends=[command],
                    request_bytes=size * 32,
                    executed_bytes=len(sources) * size,
                    path="l2",
                )
                self.memory_operation(
                    operations, dest, True, [memory], executed_bytes=len(destinations) * size
                )
                reads.add(source)
                writes.add(dest)
            if zeros:
                dest = self.geometry(dstptr, zeros, size)
                self.memory_operation(operations, dest, True, executed_bytes=len(zeros) * size)
                writes.add(dest)
            self.emit_intrinsic(ref, environments, operations, reads, writes, contexts, asynchronous=True)
            return
        if name == "tl.ppu_aiu_load":
            if self.in_parameter_loop:
                raise SpecializationRequired("async groups require concrete loop specialization", axes=(3,))
            flags = ir.mapping(ir.data(ir.data(ref)["value"])["annotations"])
            require(
                "no_implicit_async_commit_wait" in flags
                and self.constant(flags["no_implicit_async_commit_wait"], environments[0]) == 1,
                "AIU requires explicit commit/wait annotation",
            )
            require(len(args) == 12, "invalid AIU argument count")
            sources = []
            destinations = []
            dstptr = None
            source_width = None
            target_width = None
            for env in contexts:
                dst, offset, extent, dtype = self.access_ptr(args[0], env, 2)
                dimx, dimy, width, height, pitch = (self.constant(args[i], env) for i in range(2, 7))
                x, y = self.scalar(args[7], env), self.scalar(args[8], env)
                require(
                    x.base % 2 == 0
                    and all(step % 2 == 0 for step in x.shift)
                    and offset.base % 2 == 0
                    and all(step % 2 == 0 for step in offset.shift),
                    "unaligned AIU rectangle",
                )
                require(
                    dtype in ("float16", "bfloat16")
                    and ir.types.get(args[1]) == dtype
                    and width * height == extent * 2
                    and min(width, height) > 0
                    and pitch >= dimx
                    and width % 2 == pitch % 2 == 0
                    and self.constant(args[10], env) == 1
                    and self.constant(args[9], env) in (0, 1)
                    and self.constant(args[11], env) in (0, 64, 128, 256),
                    "unsupported AIU rectangle/flags",
                )
                require(
                    self.bounds(x)[0] >= 0
                    and self.bounds(x)[1] + width <= dimx
                    and self.bounds(y)[0] >= 0
                    and self.bounds(y)[1] + height <= dimy,
                    "AIU rectangle outside source",
                )
                require(
                    source_width in (None, width) and target_width in (None, extent * 2),
                    "different AIU warp tile shapes",
                )
                source_width, target_width = width, extent * 2
                sources.extend(x.plus(y.plus(Address(row)).scale(pitch)) for row in range(height))
                destinations.append(offset)
                dstptr = dst
            source = self.geometry(args[1], sources, source_width)
            dest = self.geometry(dstptr, destinations, target_width)
            command = self.add_operation(operations, "copy_command", commands=len(contexts))
            memory = self.memory_operation(
                operations,
                source,
                depends=[command],
                request_bytes=target_width,
                executed_bytes=target_width * len(contexts),
                path="l2",
            )
            self.memory_operation(
                operations, dest, True, [memory], executed_bytes=target_width * len(contexts)
            )
            reads.add(source)
            writes.add(dest)
            self.emit_intrinsic(ref, environments, operations, reads, writes, contexts, asynchronous=True)
            return
        elif name == "tirx.ptx_mma":
            require(
                len(args) == 13 and self.constant(args[12], environments[0]) == 0,
                "unsupported matrix argument count/saturation",
            )
            enc = [ir.scalar(a, {}) for a in args[:6]]
            shape, la, lb, ta, tb, acc = enc
            require(
                (la, lb, acc) == ("row", "col", "fp32") and ta == tb and (shape, ta) in MMA,
                "unsupported matrix encoding",
            )
            _, dtype, mnk = MMA[shape, ta]
            accumulators = []
            for pointer, offset, count, typ, write in (
                (args[6], args[7], mnk[0] * mnk[2] // 32, dtype, False),
                (args[8], args[9], mnk[1] * mnk[2] // 32, dtype, False),
                (args[10], args[11], 8, "float32", True),
            ):
                size = ELEMENT_BITS[typ] // 8
                starts = []
                for env in contexts:
                    slot = self.scalar(offset, env)
                    if write:
                        accumulators.append((env["tid"], slot))
                    for lane in range(32):
                        starts.append(
                            Address((env["tid"] + lane) * self.local_sizes[pointer]).plus(slot.scale(size))
                        )
                view = self.geometry(pointer, starts, count * size)
                reads.add(view)
                if write:
                    writes.add(view)
            self.add_operation(
                operations,
                "cube",
                dtype=dtype,
                mnk=list(mnk),
                fragments=len(contexts),
                accumulators=len(set(accumulators)),
            )
        elif name == "tl.ptx_ldmatrix":
            require(len(args) == 4, "invalid ldmatrix arguments")
            sources, destinations = [], []
            for ctx in contexts:
                require(
                    self.constant(args[0], ctx) == 0 and self.constant(args[1], ctx) == 4,
                    "expected nontransposed x4 ldmatrix",
                )
                dst, slot, count, dtype = self.access_ptr(args[3], ctx, 2)
                size = ELEMENT_BITS[dtype] // 8
                require(
                    dtype in ("bfloat16", "float16", "custom[tfloat32]", "float8_e4m3")
                    and count * size >= 16,
                    "unsupported x4 ldmatrix destination",
                )
                for lane in range(32):
                    thread = self.thread_env(ctx, ctx["tid"] + lane)
                    src, offset, extent, source_dtype = self.access_ptr(args[2], thread, 1)
                    require(
                        source_dtype == dtype and extent * size >= 16 and offset.base % 16 == 0,
                        "unaligned or short ldmatrix row",
                    )
                    sources.append(offset)
                    destinations.append(Address((ctx["tid"] + lane) * self.local_sizes[dst]).plus(slot))
            reads.add(self.geometry(src, sources, 16))
            writes.add(self.geometry(dst, destinations, 16))
            self.add_operation(operations, "port", port="TSM", bytes=len(contexts) * 512)
        elif name == "tl.tix_ldmatrix_swzl":
            require(len(args) == 6, "unsupported swizzled fragment argument count")
            starts = []
            destinations = []
            srcptr = dstptr = None
            for env in contexts:
                src, offset, extent, dtype = self.access_ptr(args[2], env, 1)
                dst, slot, count, dsttype = self.access_ptr(args[3], env, 2)
                require(
                    dtype in ("float16", "bfloat16") and dtype == dsttype and extent == count == 8,
                    "unsupported swizzled fragment layout",
                )
                mode = self.constant(args[4], env)
                transpose, trans_block = self.constant(args[0], env), self.constant(args[5], env)
                require(
                    mode in (0, 1) and transpose in (0, 1) and trans_block in (0, 1),
                    "unsupported swizzled fragment encoding",
                )
                # The XOR phase is relative to this packet. Moving by complete
                # rows changes row_start only and translates all 256 elements.
                pitch_bytes = 128 if mode == 0 else 64
                if any(step % pitch_bytes for step in offset.shift):
                    raise SpecializationRequired("swizzled fragment needs concrete offset", (offset, slot))
                require(self.constant(args[1], env) == 4, "unsupported fragment width")
                geometry = fragment_offsets(
                    0,
                    offset.base // 2,
                    (0, self.ir.shared),
                    mode,
                    transpose,
                    f"region IR#{ref}",
                    trans_block=trans_block,
                )
                starts.extend(Address(p * 2, offset.shift) for p in geometry)
                destinations.extend(
                    Address((env["tid"] + lane) * self.local_sizes[dst]).plus(slot) for lane in range(32)
                )
                srcptr, dstptr = src, dst
            view = self.geometry(srcptr, starts, 2)
            reads.add(view)
            writes.add(self.geometry(dstptr, destinations, 16))
            # Preserve executed port bytes even when multiple warps read the same TSM range.
            self.add_operation(operations, "port", port="TSM", bytes=len(contexts) * 512)
        elif name == "tl.atomic_add_elem_op":
            require(
                len(args) in (2, 3) and (len(args) == 2 or self.constant(args[2], environments[0]) == 0),
                "unsupported atomic arguments/flags",
            )
            contexts = self.contexts(environments)
            starts = []
            ptr = None
            for env in contexts:
                ptr, offset, extent, dtype = self.access_ptr(args[0], env, 3)
                require(ptr in ir.tensors, "atomic requires a global pointer")
                require(dtype == "float32" and extent == 1, "unsupported atomic type/extent")
                starts.append(offset)
            view = self.geometry(ptr, starts, 4)
            deps = self.expression(args[1], contexts, operations, reads)
            self.memory_operation(
                operations,
                view,
                True,
                deps,
                atomic=True,
                request_bytes=4 * min(32, self.width),
                executed_bytes=len(starts) * 4,
            )
            writes.add(view)
        elif name == "tirx.tvm_storage_sync":
            scope = ir.scalar(args[0], {})
            if scope == "warp":
                return
            require(
                len(args) in (1, 3) and scope in ("shared", "shared.dyn"),
                "partial barrier requires explicit participant extraction",
            )
            for env in environments:
                participants = self.contexts([env])
                if not participants:
                    continue
                expected = self.threads if len(args) == 1 else self.constant(args[2], participants[0])
                require(
                    expected == len(participants), "divergent CTA barrier or unmatched partial participants"
                )
                if len(args) == 3:
                    barrier_ids = {self.constant(args[1], ctx) for ctx in participants}
                    counts = {self.constant(args[2], ctx) for ctx in participants}
                    require(
                        len(barrier_ids) == 1 and min(barrier_ids) >= 0 and counts == {expected},
                        "inconsistent named barrier identity/count",
                    )
                    self.proofs.append(
                        f"IR#{ref}: named barrier conservatively joins CTA synchronous frontier"
                    )
            self.add_operation(
                operations,
                "delay",
                cycles=1,
                source="cta_barrier_result_latency_cycles; resolved by CLI profile",
            )
            self.emit(ref, operations, reads, writes, barrier=True)
            return
        elif name in ("tirx.ptx_commit_group", "tirx.ptx_wait_group"):
            if self.in_parameter_loop:
                raise SpecializationRequired("async control requires concrete loop state", axes=(3,))
            participants = {ctx["tid"] // 32 for ctx in contexts}
            if name == "tirx.ptx_commit_group":
                require(not args, "invalid commit arguments")
                for warp in participants:
                    self.async_groups[warp].append(self.pending_async.pop(warp, []))
            else:
                require(len(args) == 1, "invalid wait group")
                keep = self.constant(args[0], environments[0])
                require(keep >= 0, "negative async keep count")
                require(all(self.constant(args[0], ctx) == keep for ctx in contexts), "nonuniform wait depth")
                done = set()
                for warp in participants:
                    groups = self.async_groups[warp]
                    while len(groups) > keep:
                        group = groups.pop(0)
                        done.update(group)
                        for region in group:
                            self.async_owners[region].discard(warp)
                if done:
                    self.add_operation(
                        operations, "delay", cycles=0, source="explicit async-group completion event"
                    )
                    emitted = self.emit(ref, operations, reads, writes, extra=done)
                    self.fence = emitted
                    self.waited_async.update(done)
                    self.unwaited_async.difference_update(r for r in done if not self.async_owners[r])
                    if any(self.async_owners[r] for r in done):
                        self.proofs.append(
                            f"IR#{ref}: partial wait conservatively joins full transfer region"
                        )
                else:
                    self.proofs.append(f"IR#{ref}: empty async wait; no transfer completion dependency")
            return
        else:
            self.fail(ref, "unsupported intrinsic " + name)
        self.emit_intrinsic(ref, environments, operations, reads, writes, contexts)

    def emit_intrinsic(self, ref, environments, operations, reads, writes, contexts, asynchronous=False):
        if len(environments) > 1:
            samples, _ = self.capture_iterations(ref, environments, self.intrinsic)
            if not self.independent_iterations(samples):
                for env in environments:
                    self.intrinsic(ref, [env])
                return
        emitted = self.emit(
            ref,
            operations,
            reads | self.address_reads,
            writes | self.expression_writes,
            barrier=self.expression_barrier,
            asynchronous=asynchronous,
        )
        if asynchronous:
            self.record_async(emitted, contexts)
        else:
            self.prove_chunks(emitted, ref, environments, self.intrinsic)

    def emit(self, ref, operations, reads, writes, barrier=False, asynchronous=False, extra=()):
        if self.capture is not None:
            self.capture.append(
                dict(operations=operations, reads=sorted(reads), writes=sorted(writes), barrier=barrier)
            )
            return "capture"
        if self.current is None:
            self.new_phase(1)
        phase = self.current
        name = "r" + str(len(self.templates))
        # A view is metadata even for a control-only region; choose a known
        # footprint, not a fabricated memory transfer.
        if not self.views:
            self.allocations["control"] = dict(storage="register", bytes=1, slots=1, lane_stride=1)
            self.views["control"] = dict(allocation="control", offset=0, shape=[1], dtype="uint8")
        view = next(iter(sorted(writes or reads)), next(iter(self.views)))
        self.templates.append(
            dict(
                id=name,
                view=view,
                chunks=1,
                execution="dag",
                evidence=f"structured TIR IR#{ref}; aggregate instruction/data domain, conservative region completion edges",
                operations=operations,
            )
        )
        deps = {("D", r) for r in self.active_controls}
        for write, names in ((False, reads), (True, writes)):
            for v in sorted(names):
                data = self.views[v]
                ranges = data.get("ranges", [(data["offset"], data["offset"] + prod(data["shape"]))])
                local = self.allocations[data["allocation"]]["storage"] == "register"
                if data.get("shift", ZERO)[3]:
                    step = data["shift"][3]
                    require(
                        len(ranges) * phase["iterations"] <= 65536,
                        "loop-domain dependency proof exceeds bound",
                    )
                    ranges = union(
                        (a + i * step, b + i * step) for i in range(phase["iterations"]) for a, b in ranges
                    )
                spans = [Span((data["allocation"],), a, b) for a, b in ranges]
                edges = self.dependencies.access(
                    spans,
                    len(self.templates) - 1,
                    write=write,
                    release="D",
                    # A translated union is alias geometry, not an execution
                    # order. Repeated phases validate initialization separately.
                    local=local and not self.in_parameter_loop,
                )
                deps.update((event, "r" + str(parent)) for event, parent in edges)
        if self.fence:
            deps.add(("D", self.fence))
        if not asynchronous:
            require(
                not any(
                    parent in self.unwaited_async and parent not in self.waited_async for _, parent in deps
                ),
                "shared consumer/overwrite before explicit async wait",
            )
        deps.update(("D", parent) for parent in extra)
        if barrier:
            # The preceding CTA barrier already joins earlier synchronous
            # operations, and self.fence retains that order transitively.
            # Only the tail since that barrier needs new direct join edges.
            deps.update(
                ("D", r["id"])
                for r in phase["regions"][self.barrier_tail_start :]
                if r["id"] not in self.async_regions
            )
        edges = [
            dict(
                region=parent,
                distance=0,
                lanes="all" if barrier else "same",
                view=view,
                event="complete",
                reason="explicit synchronization" if barrier else "range RAW/WAR/WAW or preceding barrier",
            )
            for _, parent in sorted(deps)
            if parent != name and parent in self.known_regions and self.known_regions[parent] is phase
        ]
        phase["regions"].append(
            dict(id=name, template=name, reads=sorted(reads), writes=sorted(writes), depends=edges)
        )
        self.known_regions[name] = phase
        if barrier:
            self.fence = name
            self.barrier_tail_start = len(phase["regions"])
            self.control_regions.add(name)
            self.cta_barriers.add(name)
        if extra:
            self.control_regions.add(name)
        return name

    def new_phase(self, count):
        self.current = dict(
            id="p" + str(len(self.phases)),
            iterations=count,
            window=1,
            regions=[],
            boundary_reason="conservative structured sequential loop/statement boundary; no inferred software pipeline",
        )
        self.phases.append(self.current)
        self.fence = None
        self.barrier_tail_start = 0

    def leaf_domain(self, ref, env):
        """Collapse only a pure nested-loop nest, not an arbitrary sequence."""
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind in ("tirx.BufferStore", "tirx.Evaluate"):
            if kind == "tirx.Evaluate" and ir.call(d["value"])[0] in (
                "tirx.tvm_storage_sync",
                "tirx.ptx_commit_group",
                "tirx.ptx_wait_group",
            ):
                return None  # Control events are ordered iterations, not payload geometry.
            return ref, [env]
        if kind == "tirx.For":
            require(not d.get("step") or self.constant(d["step"], env) == 1, "unsupported loop step")
            count = self.constant(d["extent"], env)
            lo = self.constant(d["min"], env)
            if count <= 0:
                return None
            require(d["kind"] in (0, 3) and not d["thread_binding"], "unsupported loop schedule")
            if count > 4096:
                # This bounds one aggregate geometry, not the legal trip count.
                # The structured walker can parameterize the outer loop or
                # visit bounded statements without materializing a warp DAG.
                return None
            leaf = None
            environments = []
            for i in range(lo, lo + count):
                part = self.leaf_domain(d["body"], {**env, d["loop_var"]: Address(i)})
                if part is None:
                    return None
                leaf, group = part
                environments.extend(group)
                if len(environments) > 4096:
                    return None
            return leaf, environments
        return None

    def period(self, variable, env, count):
        """A sufficient residue period for floor/mod uses of this loop variable.

        Expanding one residue period keeps all remaining domain translations
        affine. It does not expand the full loop or recognize an operator name.
        """
        memo = {}

        def uses(ref):
            if ref in memo:
                return memo[ref]
            kind, d = self.ir.kind(ref), self.ir.data(ref)
            if kind == "tirx.Var":
                return ref == variable
            if kind == "tirx.Call":
                children = self.ir.call(ref)[1]
            elif kind in (
                "tirx.Add",
                "tirx.Sub",
                "tirx.Mul",
                "tirx.FloorDiv",
                "tirx.FloorMod",
                "tirx.Min",
                "tirx.Max",
            ):
                children = [d["a"], d["b"]]
            elif kind in ("tirx.Cast", "tirx.Broadcast"):
                children = [d["value"]]
            else:
                children = []
            memo[ref] = any(uses(child) for child in children)
            return memo[ref]

        period = 1

        def coefficient(ref):
            # The loop coefficient can be known even when the constant term
            # contains an unbound inner-loop/thread variable. Evaluating the
            # whole numerator would unnecessarily expand large address strides.
            if not uses(ref):
                return 0
            kind, data = self.ir.kind(ref), self.ir.data(ref)
            if kind == "tirx.Var":
                return 1
            if kind in ("tirx.Cast", "tirx.Broadcast"):
                return coefficient(data["value"])
            a, b = coefficient(data["a"]), coefficient(data["b"])
            if kind in ("tirx.Add", "tirx.Sub"):
                return a + (b if kind == "tirx.Add" else -b)
            if kind == "tirx.Mul" and (a == 0 or b == 0):
                return b * self.constant(data["a"], env) if a == 0 else a * self.constant(data["b"], env)
            if kind in ("tirx.FloorDiv", "tirx.FloorMod") and b == 0:
                divisor = self.constant(data["b"], env)
                if divisor and a % divisor == 0:
                    return a // divisor if kind == "tirx.FloorDiv" else 0
            raise ValueError("unknown loop coefficient")

        for node in self.ir.nodes:
            if node["type"] in ("tirx.FloorDiv", "tirx.FloorMod") and uses(node["data"]["a"]):
                divisor = self.constant(node["data"]["b"], env)
                require(divisor != 0, "invalid periodic divisor")
                divisor = abs(divisor)
                try:
                    divisor //= gcd(abs(coefficient(node["data"]["a"])), divisor)
                except (ValueError, KeyError):
                    pass  # The full divisor is a sufficient conservative period.
                period = lcm(period, divisor)
                if period > 64:
                    if count <= 64:
                        return count  # One bounded residue group, not a whole-kernel fallback.
                    # First try the untranslated loop. Actual scalar/address
                    # checks still reject a non-affine use and request a
                    # concrete specialization; a large syntactic divisor alone
                    # is not evidence that expansion is necessary.
                    return 1
        return min(period, count)

    def validate_phase_initialization(self, phase, entry):
        """Prove each register read after entry/same/prior-iteration writes.

        Only the byte-range frontier is replayed, never operations or warp
        nodes. Aliasing still uses the whole-domain geometry in emit().
        """
        accesses = []
        for index, region in enumerate(phase["regions"]):
            for write, names in ((False, region["reads"]), (True, region["writes"])):
                for name in names:
                    view = self.views[name]
                    if self.allocations[view["allocation"]]["storage"] == "register":
                        accesses.append((index, write, view))
        # Fixed footprints reach a fixed initialization frontier after one pass.
        count = phase["iterations"] if any(v.get("shift", ZERO)[3] for _, _, v in accesses) else 1
        require(
            count * sum(len(v["ranges"]) for _, _, v in accesses) <= 1048576,
            "ordered loop initialization proof exceeds analysis limit",
        )
        for iteration in range(count):
            for region, write, view in accesses:
                offset = iteration * view.get("shift", ZERO)[3]
                spans = [Span((view["allocation"],), a + offset, b + offset) for a, b in view["ranges"]]
                entry.access(spans, region, write=write, release="D", local=True)

    def parameterized_loop(self, ref, env, count, lo):
        """Commit a repeated phase only after its state/initialization proofs.

        Trial metadata is isolated so an unsuccessful proof cannot leak values,
        producers, asynchronous groups or templates into the sequential path.
        The immutable source TIR is shared, rather than copied with each trial.
        """
        trial = copy(self)
        trial.__dict__ = deepcopy(
            self.__dict__, {id(self.ir): self.ir, id(self.integer_constants): self.integer_constants}
        )
        try:
            trial.emit_parameterized_loop(ref, env, count, lo)
        except SequentialLoopRequired as error:
            require(count <= 65536, "stateful loop expansion exceeds analysis limit")
            self.proofs.append(f"IR#{ref}: bounded sequential state interpretation: {error}")
            data = self.ir.data(ref)
            for i in range(lo, lo + count):
                self.walk(data["body"], {**env, data["loop_var"]: Address(i)}, True)
        else:
            self.__dict__ = trial.__dict__

    def emit_parameterized_loop(self, ref, env, count, lo):
        data = self.ir.data(ref)
        period = self.period(data["loop_var"], env, count)
        blocks, remainder = divmod(count, period)
        if blocks:
            entry_values = dict(self.integer_values)
            entry_dependencies = deepcopy(self.dependencies)
            self.new_phase(blocks)
            self.extents[3] = blocks
            self.in_parameter_loop = blocks > 1
            for residue in range(period):
                self.walk(
                    data["body"],
                    {
                        **env,
                        data["loop_var"]: Address(lo + residue, (0, 0, 0, period, 0) if blocks > 1 else ZERO),
                    },
                    True,
                )
            if blocks > 1:
                if self.integer_values != entry_values:
                    raise SequentialLoopRequired(
                        "integer exit state is not invariant over the repeated phase"
                    )
                self.validate_phase_initialization(self.current, entry_dependencies)
        if remainder:
            self.new_phase(1)
            self.extents[3] = 1
            self.in_parameter_loop = False
            for i in range(lo + blocks * period, lo + count):
                self.walk(data["body"], {**env, data["loop_var"]: Address(i)}, True)
        if period > 1:
            self.proofs.append(
                f"IR#{ref}: residue period {period}, {blocks} parameterized groups and {remainder} tail iterations"
            )
        self.in_parameter_loop = False
        self.extents[3] = 1
        self.current = None

    def walk(self, ref, env, in_loop=False):
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind == "tirx.SeqStmt":
            for child in ir.data(d["seq"]):
                self.walk(child, env, in_loop)
        elif kind == "tirx.IfThenElse":
            self.address_reads = set()
            contexts = self.contexts([env])
            flags = [bool(self.constant(d["condition"], ctx)) for ctx in contexts]
            controls = tuple(env.get("__controls", ()))
            if contexts and self.has_value_storage(d["condition"], env):
                self.select_controls([env])
                operations, reads = [], set()
                self.expression_writes, self.expression_barrier = set(), False
                self.expression(d["condition"], contexts, operations, reads)
                if not operations:
                    self.add_operation(
                        operations,
                        "vector",
                        op="move",
                        dtype="bool",
                        elements=len(contexts),
                        grain_mode="lowered",
                    )
                controls += (
                    self.emit(
                        ref,
                        operations,
                        reads | self.address_reads,
                        self.expression_writes,
                        barrier=self.expression_barrier,
                    ),
                )
            for target, truth in ((d["then_case"], True), (d["else_case"], False)):
                participants = frozenset(ctx["tid"] for ctx, flag in zip(contexts, flags) if flag == truth)
                if target and participants:
                    self.walk(target, {**env, "__active": participants, "__controls": controls}, in_loop)
        elif kind == "tirx.AttrStmt":
            attr = ir.data(d["attr_key"])
            nested = dict(env)
            if attr == "thread_extent":
                axis = ir.data(d["node"])
                tag = ir.data(axis["thread_tag"])
                self.axes[tag] = axis["var"]
                if tag.startswith("blockIdx."):
                    index = "xyz".index(tag[-1])
                    origin, extent = self.coordinates.get(index, (0, self.grid[index]))
                    shift = tuple(int(i == index and extent > 1) for i in range(3)) + (0, 0)
                    nested[axis["var"]] = Address(origin, shift)
            elif attr == "tl.assume":
                require(
                    all(self.constant(d["node"], ctx) for ctx in self.contexts([env])),
                    "violated TIR assumption",
                )
            elif attr not in ("lexical_alloc_scope", "threadblock_swizzle_pattern"):
                self.fail(ref, "unhandled attribute " + attr)
            self.walk(d["body"], nested, in_loop)
        elif kind in ("tirx.DeclBuffer", "tirx.AllocBuffer"):
            buffer = ir.data(d["buffer"])
            ptr = buffer["data"]
            if kind == "tirx.AllocBuffer":
                bits = (
                    prod(self.constant(r, env) for r in ir.data(buffer["shape"]))
                    * ELEMENT_BITS[dtype_shape(buffer["dtype"])[0]]
                    * dtype_shape(buffer["dtype"])[1]
                )
                size = (bits + 7) // 8
                scope = self.scope(ptr)
                require(scope in ("local", "shared.dyn"), "unsupported allocation scope")
                self.local_sizes[ptr] = size
                self.allocations["buffer" + str(ptr)] = dict(
                    storage="register" if scope == "local" else "tsm",
                    bytes=size * self.width if scope == "local" else size,
                    slots=1,
                    lane_stride=size * self.width if scope == "local" else 0,
                )
        elif kind == "tirx.Bind":
            if ir.data(d["var"])["dtype"] == "handle":
                self.aliases[d["var"]] = self.pointer(d["value"], env)
            else:
                self.bind_value(ref, d["var"], d["value"], env)
        elif kind == "tirx.For":
            require(not d.get("step") or self.constant(d["step"], env) == 1, "unsupported loop step")
            require(d["kind"] in (0, 3) and not d["thread_binding"], "unsupported loop schedule")
            if self.constant(d["extent"], env) <= 0:
                return
            leaf = self.leaf_domain(ref, env)
            if leaf:
                target, environments = leaf
                (self.emit_store if ir.kind(target) == "tirx.BufferStore" else self.intrinsic)(
                    target, environments
                )
            elif self.concrete_loops:
                count, lo = self.constant(d["extent"], env), self.constant(d["min"], env)
                require(0 <= count <= 65536, "concrete loop extent outside analysis limit")
                for i in range(lo, lo + count):
                    self.walk(d["body"], {**env, d["loop_var"]: Address(i)}, True)
            elif not in_loop:
                count = self.constant(d["extent"], env)
                lo = self.constant(d["min"], env)
                require(
                    count > 0 and d["kind"] in (0, 3) and not d["thread_binding"], "unsupported outer loop"
                )
                if count <= 8:
                    self.proofs.append(
                        f"IR#{ref}: bounded static control expansion ({count} iterations), no warp instances"
                    )
                    for i in range(lo, lo + count):
                        self.walk(d["body"], {**env, d["loop_var"]: Address(i)}, True)
                    return
                self.parameterized_loop(ref, env, count, lo)
            else:
                count = self.constant(d["extent"], env)
                lo = self.constant(d["min"], env)
                require(0 < count <= 65536, "nested statement expansion exceeds analysis limit")
                for i in range(lo, lo + count):
                    self.walk(d["body"], {**env, d["loop_var"]: Address(i)}, True)
        elif kind in ("tirx.BufferStore", "tirx.Evaluate"):
            (self.emit_store if kind == "tirx.BufferStore" else self.intrinsic)(ref, [env])
        else:
            self.fail(ref, "unproved control flow or statement")

    def compile(self):
        self.walk(self.ir.body, dict(self.env))
        require(
            not any(self.pending_async.values()) and not self.unwaited_async,
            "unwaited async transfers at kernel exit",
        )
        phases = [p for p in self.phases if p["regions"]]
        if not phases:
            self.emit(
                self.ir.body,
                [dict(id="empty", kind="delay", cycles=0, source="empty specialized control domain")],
                set(),
                set(),
            )
            phases = self.phases
        registers = sum(
            a["bytes"] + (self.lanes - 1) * a["lane_stride"]
            for a in self.allocations.values()
            if a["storage"] == "register"
        )
        temporary_peak = (
            max((sum(self.temporary_bytes.get(r["id"], 0) for r in p["regions"]) for p in phases), default=0)
            * self.lanes
        )
        registers += temporary_peak
        return dict(
            schema="gtsim.region.v2",
            arch="ppu15",
            memory_model="effective-byte-hierarchy",
            request_quantum_bytes=128,
            provenance=f"automatically extracted from PPU device TIR kernel {self.ir.kernel}; no warp DAG",
            assumptions=[
                "Static allocation sum is a conservative register budget, not liveness/spill inference",
                "Completed-region boundaries retained when chunk/row streaming is unproved",
                "Request credits use the TIR vector width per participating warp or AIU rectangle; no cache-line rounding",
            ],
            grid=self.grid,
            launch_origin=[self.coordinates.get(a, (0, 1))[0] for a in range(3)],
            swizzle=0 if self.coordinates else self.ir.swizzle or 0,
            lanes=self.lanes,
            cta=dict(
                warps=(self.threads + 31) // 32,
                register_bytes=registers,
                register_budget_kind="tir_estimate",
                tsm_bytes=self.ir.shared,
                source="TIR static allocations plus conservative simultaneous per-statement temporary bounds",
            ),
            allocations=self.allocations,
            views=self.views,
            templates=self.templates,
            phases=phases,
            analysis=dict(
                frontend="structured-device-tir-v1",
                source_objects=len(self.ir.nodes),
                warp_nodes_created=0,
                reasons=list(dict.fromkeys(self.proofs)),
                region_templates=len(self.templates),
                temporary_register_bound_bytes=temporary_peak,
            ),
        )


def compile_specialized(document, profile, inputs=None, kernel=None, coordinates=None, concrete_loops=False):
    extractor = Extractor(document, inputs, kernel, coordinates, concrete_loops)
    result = extractor.compile()
    result["request_quantum_bytes"] = 1 if profile.basic else profile.count("load_store_batch_bytes")
    for template in result["templates"]:
        for op in template["operations"]:
            if op["kind"] == "delay" and op["source"].startswith("cta_barrier_result_latency_cycles"):
                op["cycles"] = 0 if profile.basic else profile.latency("cta_barrier_result_latency_cycles")
    from gtsim_region_pipeline import infer_pipeline

    infer_pipeline(
        result,
        extractor.stream_candidates,
        extractor.control_regions,
        profile,
        extractor.cta_barriers,
        extractor.async_regions,
    )
    return result


def compile_tir(document, profile, inputs=None, kernel=None):
    try:
        return compile_specialized(document, profile, inputs, kernel)
    except SpecializationRequired as error:
        if not any(axis < 3 for axis in error.axes):
            try:
                return compile_specialized(document, profile, inputs, kernel, concrete_loops=True)
            except SpecializationRequired as nested:
                error = nested
        from gtsim_region_family import family_document

        return family_document(document, inputs, kernel, profile, error)
