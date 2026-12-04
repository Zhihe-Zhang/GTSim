"""Bounded reuse of pure register expression geometry inside one extraction.

Only address-valued variables and static buffer metadata may affect a cached
sample. Value bindings, data-derived addresses, predicates and external memory
stay on the ordinary interpreter. Dependencies and controls are never cached.
"""

from collections import OrderedDict
from copy import deepcopy

from gtsim_region_tir import Address
from gtsim_tilelang import BINARY_VALUES, FLOAT_CALLS, INTEGER_TYPES, dtype_shape


class RegisterSamples:
    MAX_VALUES = 65536  # Host-cache bound, not simulated hardware capacity.

    def __init__(self, extractor):
        self.extractor = extractor
        self.specs = {}
        self.entries = OrderedDict()
        self.weight = 0
        self.hits = self.misses = 0

    def dependencies(self, ref):
        ir = self.extractor.ir
        variables, pointers, visited = set(), set(), set()

        def geometry(node):
            kind, data = ir.kind(node), ir.data(node)
            if kind == "ir.IntImm":
                return True
            if kind == "tirx.Var":
                variables.add(node)
                return True
            if kind == "tirx.Cast":
                return geometry(data["value"])
            if kind in ("tirx.Add", "tirx.Sub", "tirx.Mul", "tirx.FloorDiv", "tirx.FloorMod"):
                return geometry(data["a"]) and geometry(data["b"])
            if kind == "tirx.Ramp":
                return all(geometry(data[k]) for k in ("base", "stride", "lanes"))
            return False

        def access(data):
            buffer = ir.data(data["buffer"])
            pointer = buffer["data"]
            dtype, _ = dtype_shape(buffer["dtype"])
            if (
                dtype in INTEGER_TYPES
                or dtype == "bool"
                or data.get("predicate")
                or ir.kind(pointer) != "tirx.Var"
                or self.extractor.scope(pointer) != "local"
            ):
                return False
            pointers.add(pointer)
            refs = [
                buffer["elem_offset"],
                *ir.data(buffer["shape"]),
                *ir.data(buffer["strides"]),
                *ir.data(data["indices"]),
            ]
            return all(geometry(node) for node in refs)

        def value(node):
            if node in visited:
                return True
            visited.add(node)
            kind, data = ir.kind(node), ir.data(node)
            if kind in ("ir.IntImm", "ir.FloatImm"):
                return True
            if kind == "tirx.Var":
                variables.add(node)
                return True
            if kind == "tirx.BufferLoad":
                return access(data)
            if kind in BINARY_VALUES:
                return value(data["a"]) and value(data["b"])
            if kind in ("tirx.Cast", "tirx.Broadcast"):
                return value(data["value"])
            if kind == "tirx.Call":
                name, args = ir.call(node)
                return name in FLOAT_CALLS and all(value(arg) for arg in args)
            return False

        store = ir.data(ref)
        if access(store) and value(store["value"]):
            return tuple(sorted(variables)), tuple(sorted(pointers))
        return None

    def key(self, ref, contexts):
        if ref not in self.specs:
            self.specs[ref] = self.dependencies(ref)
        spec = self.specs[ref]
        if spec is None:
            return None
        variables, pointers = spec
        weight = len(contexts) * (len(variables) + 1)
        if weight > self.MAX_VALUES or any(p in self.extractor.aliases for p in pointers):
            return None
        domain = []
        for context in contexts:
            values = tuple(context.get(v) for v in variables)
            if any(not isinstance(v, Address) for v in values):
                return None
            domain.append((context["tid"], context.get("vector_index", 0), values))
        layout = tuple(self.extractor.local_sizes[p] for p in pointers)
        return (ref, tuple(self.extractor.extents), layout, tuple(domain)), weight

    def get(self, key):
        if key is None:
            return None
        item = self.entries.get(key[0])
        if item is None:
            self.misses += 1
            return None
        self.hits += 1
        self.entries.move_to_end(key[0])
        # Emission and later passes own their mutable operation dictionaries.
        return deepcopy(item[0])

    def put(self, key, sample):
        if key is None:
            return
        signature, weight = key
        while self.entries and (self.weight + weight > self.MAX_VALUES or len(self.entries) >= 128):
            _, (_, old_weight) = self.entries.popitem(last=False)
            self.weight -= old_weight
        self.entries[signature] = (deepcopy(sample), weight)
        self.weight += weight
