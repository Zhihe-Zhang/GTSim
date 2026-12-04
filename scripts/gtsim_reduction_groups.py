"""Bounded device execution evidence for tile reductions (no lane DAG).

The reviewed compiler's Fragment placeholders are a serialization protocol:
layout.cc InputPlaceholder(i) = '_' + chr('i'+i), ReplicationPlaceholder = '_rep'.
They are used only inside Fragment expressions, never to match user buffers.
Operation association uses compiler-carried origins, not names or source lines.
"""

from itertools import product
from math import prod

from gtsim_region_model import require
from gtsim_tilelang import ALLREDUCE, ELEMENT_BITS, UnknownScalar, dtype_shape


def fragment_slots(ir, layout):
    """Invert a Fragment into (thread, flattened register slot) -> logical index."""
    data = ir.data(layout, "tl.Fragment")
    shape = [ir.scalar(r, {}) for r in ir.data(data["input_size"])]
    copies = ir.scalar(data["replicate_size"], {})
    require(
        0 < prod(shape) * copies <= 262144,
        "reduction Fragment exceeds bounded layout proof",
    )
    expressions = [*ir.data(data["forward_index"]), data["forward_thread"]]
    variables = {r for expr in expressions for r in ir.expressions(expr) if ir.kind(r) == "tirx.Var"}
    allowed = {"_" + chr(ord("i") + i): i for i in range(len(shape))}
    placeholders = {}
    for var in variables:
        label = ir.data(ir.data(var)["name"])
        require(
            label == "_rep" or label in allowed,
            "unreviewed Fragment placeholder protocol",
        )
        require(label not in placeholders, "ambiguous Fragment placeholder identity")
        placeholders[label] = var
    values = []
    for flat, coordinates in enumerate(product(*(range(n) for n in shape))):
        for replica in range(copies):
            env = {v: replica if k == "_rep" else coordinates[allowed[k]] for k, v in placeholders.items()}
            indices = tuple(ir.scalar(r, env) for r in expressions[:-1])
            thread = ir.scalar(expressions[-1], env)
            require(
                thread >= 0 and all(i >= 0 for i in indices),
                "negative Fragment location",
            )
            values.append((thread, indices, flat))
    extents = [1 + max(indices[i] for _, indices, _ in values) for i in range(len(expressions) - 1)]
    slots = {}
    for thread, indices, flat in values:
        slot = sum(v * prod(extents[i + 1 :]) for i, v in enumerate(indices))
        require(
            (thread, slot) not in slots or slots[thread, slot] == flat,
            "aliased Fragment values",
        )
        slots[thread, slot] = flat
    return slots


class ReductionGroups:
    """Extract call/loop/mask identities once, and partition logical outputs by them."""

    def __init__(self, semantic, device, associations, implementation):
        self.semantic, self.device = semantic, device
        self.associations, self.implementation = associations, implementation
        self.layouts, self.paths, self.cache = {}, {}, {}
        self.occurrence_paths = {}
        for node in semantic.statements(semantic.body):
            if semantic.kind(node) == "tirx.SBlock":
                attrs = semantic.mapping(semantic.data(node)["annotations"])
                if "layout_map" in attrs:
                    pairs = semantic.data(attrs["layout_map"])
                    self.layouts.update(zip(pairs[::2], pairs[1::2]))

        def visit(ref, parents):
            self.paths[ref] = parents
            self.occurrence_paths.setdefault(ref, []).append(parents)
            for child in device.children(ref):
                visit(child, (*parents, ref))

        visit(device.body, ())
        self.axes = {}
        for node in device.statements(device.body):
            if device.kind(node) == "tirx.AttrStmt":
                d = device.data(node)
                if device.data(d["attr_key"]) == "thread_extent":
                    binding = device.data(d["node"])
                    self.axes[device.data(binding["thread_tag"])] = binding["var"]
        self.launch = {
            k: device.scalar(v, {}) for k, v in device.mapping(device.attrs["thread_extent"]).items()
        }

    def groups(self, origin, output_buffer):
        key = origin, output_buffer
        if key not in self.cache:
            self.cache[key] = self.extract(origin, output_buffer)
        return self.cache[key]

    def extract(self, origin, output_buffer):
        ir = self.device
        layout = self.layouts.get(output_buffer)
        require(layout is not None, f"{origin}: reduction output missing Fragment layout")
        slots = fragment_slots(self.semantic, layout)
        physical = self.implementation["operations"][origin]["reduction"]
        if physical is None:
            return []
        specs = physical.get("stages", [physical])
        # Origin clones must carry identical execution domains, not merely the
        # same AllReduce template parameters. Never count all compiler clones.
        alternatives = []
        roots = dict.fromkeys(
            (root, parents) for root in self.associations[origin] for parents in self.occurrence_paths[root]
        )
        for root, parents in roots:
            records = []
            call_specs = []
            root_path = (*parents, root)

            def statements(ref, ancestors):
                yield ref, (*ancestors, ref)
                for child in ir.children(ref):
                    yield from statements(child, (*ancestors, ref))

            for stmt, path in statements(ir.data(root)["body"], root_path):
                if ir.kind(stmt) != "tirx.BufferStore":
                    continue
                for expr in ir.expressions(ir.data(stmt)["value"]):
                    if ir.kind(expr) == "tirx.Call":
                        name, args = ir.call(expr)
                        if name == "tirx.call_extern" and ALLREDUCE.fullmatch(ir.scalar(args[0], {})):
                            call_specs.append((stmt, expr, path))
            require(call_specs, f"{origin}: reduction call has no traceable result store")
            require(
                len(call_specs) == len(specs),
                f"{origin}: ambiguous reduction stage association",
            )
            for call_index, (store, call, path) in enumerate(call_specs):
                for expr in ir.expressions(ir.data(store)["value"]):
                    conditional = ir.kind(expr) == "tirx.Select" or (
                        ir.kind(expr) == "tirx.Call" and ir.call(expr)[0] == "tirx.if_then_else"
                    )
                    require(
                        not conditional or call not in set(ir.expressions(expr)),
                        f"{origin}: expression-predicated collective needs explicit execution mapping",
                    )
                name, args = ir.call(call)
                reducer, span, stride, offset = ALLREDUCE.fullmatch(ir.scalar(args[0], {})).groups()
                span, stride, offset = int(span), int(stride), int(offset)
                require(
                    span >= stride > 0 and span & (span - 1) == stride & (stride - 1) == 0,
                    f"{origin}: invalid AllReduce geometry",
                )
                # Clones have different node IDs; workspace and dtype still
                # come from the validated corresponding implementation stage.
                stage = specs[call_index]
                dtype, width = dtype_shape(ir.data(call)["dtype"])
                require(
                    width == 1 and dtype in ELEMENT_BITS,
                    f"{origin}: packed reduction needs explicit mapping",
                )
                outer = set(root_path)
                domains = [({}, (), [])]
                thread_shape = [self.launch.get("threadIdx." + axis, 1) for axis in "xyz"]
                for ref in path:
                    kind, d = ir.kind(ref), ir.data(ref)
                    if kind == "tirx.For":
                        require(
                            not d["thread_binding"],
                            f"{origin}: unexpected bound device loop",
                        )
                        updated = []
                        for env, instance, predicates in domains:
                            lo, extent = (
                                ir.scalar(d["min"], env),
                                ir.scalar(d["extent"], env),
                            )
                            require(
                                0 <= extent <= 65536,
                                f"{origin}: unbounded device reduction loop",
                            )
                            # Outer loops are semantic invocations. Their values
                            # must not alter execution masks/slots in this proof.
                            values = [lo] if ref in outer else range(lo, lo + extent)
                            for value in values:
                                updated.append(
                                    (
                                        {**env, d["loop_var"]: value},
                                        instance if ref in outer else (*instance, (ref, value)),
                                        predicates,
                                    )
                                )
                        domains = updated
                    elif kind in ("tirx.IfThenElse", "tirx.SBlockRealize"):
                        cond = d["condition"] if kind == "tirx.IfThenElse" else d["predicate"]
                        variables = set(ir.expressions(cond))
                        if ref in outer and not variables.intersection(
                            var for tag, var in self.axes.items() if tag.startswith("threadIdx.")
                        ):
                            # A surrounding uniform guard chooses whether this
                            # semantic invocation exists; the semantic walker
                            # already enforces it. It is not a lane mask.
                            continue
                        truth = kind != "tirx.IfThenElse" or d["then_case"] in path
                        domains = [
                            (env, instance, [*predicates, (cond, truth)])
                            for env, instance, predicates in domains
                        ]
                for env, instance, predicates in domains:
                    if ir.data(store).get("predicate"):
                        predicates = [*predicates, (ir.data(store)["predicate"], True)]
                    order = []
                    inner = path[path.index(root) + 1 :]
                    parent = root
                    for child in inner:
                        order.append(ir.children(parent).index(child))
                        if ir.kind(child) == "tirx.For":
                            order.append(env[ir.data(child)["loop_var"]])
                        parent = child
                    order.append(call_index)
                    active, output = [], {}
                    index_refs = ir.data(ir.data(store)["indices"])
                    require(
                        len(index_refs) == 1,
                        f"{origin}: device reduction result must be flattened",
                    )
                    outer_vars = {ir.data(r)["loop_var"] for r in root_path if ir.kind(r) == "tirx.For"}
                    checked = [index_refs[0], *(cond for cond, _ in predicates)]
                    variables = {
                        r for expr in checked for r in ir.expressions(expr) if ir.kind(r) == "tirx.Var"
                    }
                    require(
                        not variables & outer_vars,
                        f"{origin}: iteration-varying reduction mapping needs specialization",
                    )
                    for z, y, x in product(
                        range(thread_shape[2]),
                        range(thread_shape[1]),
                        range(thread_shape[0]),
                    ):
                        tid = x + thread_shape[0] * (y + thread_shape[1] * z)
                        context = {
                            **env,
                            **{var: 0 for tag, var in self.axes.items() if tag.startswith("blockIdx.")},
                        }
                        context.update(
                            {
                                self.axes["threadIdx." + axis]: value
                                for axis, value in zip("xyz", (x, y, z))
                                if "threadIdx." + axis in self.axes
                            }
                        )
                        base = tid // 32 * 32
                        base_xyz = (
                            base % thread_shape[0],
                            base // thread_shape[0] % thread_shape[1],
                            base // (thread_shape[0] * thread_shape[1]),
                        )
                        context["warp_base"] = {
                            self.axes["threadIdx." + axis]: value
                            for axis, value in zip("xyz", base_xyz)
                            if "threadIdx." + axis in self.axes
                        }
                        try:
                            require(
                                not any(
                                    self.axes.get("blockIdx." + axis) in variables
                                    and self.launch.get("blockIdx." + axis, 1) > 1
                                    for axis in "xyz"
                                ),
                                f"{origin}: CTA-varying reduction mapping needs specialization",
                            )
                            if not all(bool(ir.scalar(cond, context)) == truth for cond, truth in predicates):
                                continue
                            slot = ir.scalar(index_refs[0], context)
                        except UnknownScalar as error:
                            raise ValueError(
                                f"{origin}: unresolved reduction execution domain: {error}"
                            ) from error
                        require(
                            (tid, slot) in slots,
                            f"{origin}: device result is absent from output Fragment",
                        )
                        active.append(tid)
                        output[tid] = slots[tid, slot]
                    if not active:
                        continue
                    distance = span // 2
                    while distance >= stride:

                        def peer(tid):
                            if distance < 32:
                                return tid ^ distance
                            x = tid % thread_shape[0]
                            return tid - x + ((x - offset) ^ distance) + offset

                        require(
                            all(peer(tid) in output and output[peer(tid)] == output[tid] for tid in active),
                            f"{origin}: incomplete/mismatched XOR participation",
                        )
                        distance //= 2
                    # A scalar call is simultaneous per warp. Cross-warp shared
                    # stages keep the participating block and barrier boundary.
                    pieces = (
                        [active]
                        if span // 2 >= 32
                        else [
                            [t for t in active if t // 32 == warp]
                            for warp in sorted({t // 32 for t in active})
                        ]
                    )
                    for participants in pieces:
                        records.append(
                            dict(
                                call=call_index,
                                node=call,
                                instance=[list(x) for x in instance],
                                order=order,
                                threads=participants,
                                outputs=sorted({output[t] for t in participants}),
                                output_threads={
                                    str(o): [t for t in participants if output[t] == o]
                                    for o in sorted({output[t] for t in participants})
                                },
                                span=span,
                                stride=stride,
                                offset=offset,
                                dtype=dtype,
                                **{k: stage[k] for k in ("allocation", "range") if k in stage},
                            )
                        )
            signature = [{k: v for k, v in r.items() if k not in ("node", "instance")} for r in records]
            alternatives.append((signature, records))
        require(
            all(a[0] == alternatives[0][0] for a in alternatives),
            f"{origin}: nonuniform cloned reduction execution groups",
        )
        records = alternatives[0][1]
        # Connected output sets: replicas of an output must join, but unrelated
        # warps/call iterations cannot acquire shared rounding by independence.
        groups = []
        for record in records:
            outputs = set(record["outputs"])
            related = [g for g in groups if outputs & g[0]]
            for group in related:
                outputs.update(group[0])
                groups.remove(group)
            groups.append((outputs, [r for _, rs in related for r in rs] + [record]))
        return [
            dict(
                outputs=sorted(outputs),
                calls=sorted(calls, key=lambda r: (r["order"], r["threads"][0])),
            )
            for outputs, calls in sorted(groups, key=lambda g: min(g[0]))
        ]
