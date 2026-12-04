"""Small serialized device-TIR programs for semantic partition tests.

Use the archived module's target/launch ABI; build statements, not region DAGs.
"""

import gzip
import json
from pathlib import Path

from gtsim_tilelang import TIR, ELEMENT_BITS


def work(nodes):
    """Logical memory payload and encoded MMA work of the fine test oracle."""
    result = dict(read=0, write=0, tsm=0, fragments=0, flops=0, atomic=0)
    for node in nodes:
        size = node.tile[2] * node.tile[3] * ELEMENT_BITS[node.dtype] // 8
        if node.op in ("vector_load", "aiu_load", "cp_async"):
            result["read"] += size
        if node.op == "store":
            result["write"] += size
        if node.op in (
            "shared_store",
            "shared_load",
            "tsm_fragment_load",
            "tsm_fragment_load_fp8",
            "aiu_load",
            "cp_async",
        ):
            result["tsm"] += size
        if node.op == "atomic_add":
            result["atomic"] += size
        if node.matrix_shape:
            result["fragments"] += 1
            m, n, k = node.matrix_shape
            result["flops"] += 2 * m * n * k
    return result


class DeviceTIR:
    def __init__(self, threads=128, ctas=1):
        path = Path(__file__).parent / "data/tilelang/add_fp32.json.gz"
        self.document = json.loads(gzip.decompress(path.read_bytes()))
        self.ir = TIR(self.document)
        self.nodes = self.ir.nodes
        root = self.ir.data(self.document["root_index"])
        self.fn = self.ir.data(self.ir.data(root["functions"])[1])
        attrs = self.ir.mapping(self.ir.data(self.fn["attrs"])["__dict__"])
        launch = self.ir.data(attrs["thread_extent"])
        for i in range(0, len(launch), 2):
            name = self.ir.data(launch[i])
            launch[i + 1] = self.integer(
                threads if name == "threadIdx.x" else ctas if name == "blockIdx.x" else 1
            )
        self.threads = threads
        self.ctas = ctas
        self.block = self.variable("blockIdx.x")
        self.thread = self.variable("threadIdx.x")
        self.axis = self.node(
            "tirx.IterVar", var=self.thread, thread_tag=self.value("ffi.String", "threadIdx.x")
        )
        self.declarations = []

    def node(self, type_name, **data):
        self.nodes.append(dict(type=type_name, data=data))
        return len(self.nodes) - 1

    def value(self, kind, data):
        self.nodes.append(dict(type=kind, data=data))
        return len(self.nodes) - 1

    def integer(self, n):
        return self.node("ir.IntImm", dtype="int32", value=n)

    def array(self, entries):
        return self.value("ffi.Array", entries)

    def variable(self, name, dtype="int32", annotation=0):
        return self.node(
            "tirx.Var", name=self.value("ffi.String", name), dtype=dtype, type_annotation=annotation
        )

    def buffer(self, name, extent, scope="local", dtype="float32"):
        typ = self.node("ir.PrimType", dtype=dtype)
        pointer = self.node("ir.PointerType", element_type=typ, storage_scope=self.value("ffi.String", scope))
        ptr = self.variable(name, "handle", pointer)
        ref = self.node(
            "tirx.Buffer",
            data=ptr,
            dtype=dtype,
            shape=self.array([self.integer(extent)]),
            strides=self.array([]),
            elem_offset=self.integer(0),
        )
        self.declarations.append(self.node("tirx.AllocBuffer", buffer=ref))
        return ref

    def load(self, buffer, index):
        return self.node(
            "tirx.BufferLoad",
            buffer=buffer,
            indices=self.array([index]),
            dtype=self.ir.data(buffer)["dtype"],
            predicate=0,
        )

    def store(self, buffer, index, value):
        return self.node(
            "tirx.BufferStore", buffer=buffer, indices=self.array([index]), value=value, predicate=0
        )

    def binary(self, kind, left, right):
        return self.node("tirx." + kind, a=left, b=right, dtype="float32")

    def call(self, name, args, dtype="float32"):
        return self.node("tirx.Call", op=self.value("ir.Op", name), args=self.array(args), dtype=dtype)

    def sequence(self, statements):
        return self.node("tirx.SeqStmt", seq=self.array(statements))

    def loop(self, var, count, body):
        return self.node(
            "tirx.For",
            loop_var=var,
            min=self.integer(0),
            extent=self.integer(count),
            kind=0,
            thread_binding=0,
            body=body,
            step=0,
        )

    def barrier(self):
        scope = self.node("tirx.StringImm", value=self.value("ffi.String", "shared"))
        return self.node("tirx.Evaluate", value=self.call("tirx.tvm_storage_sync", [scope], "int32"))

    def finish(self, statements):
        body = self.sequence(self.declarations + statements)
        self.fn["body"] = self.node(
            "tirx.AttrStmt",
            node=self.axis,
            attr_key=self.value("ffi.String", "thread_extent"),
            value=self.integer(self.threads),
            body=body,
        )
        if self.ctas > 1:
            block_axis = self.node(
                "tirx.IterVar", var=self.block, thread_tag=self.value("ffi.String", "blockIdx.x")
            )
            self.fn["body"] = self.node(
                "tirx.AttrStmt",
                node=block_axis,
                attr_key=self.value("ffi.String", "thread_extent"),
                value=self.integer(self.ctas),
                body=self.fn["body"],
            )
        return self.document


def elementwise(branch=False, barrier=False, threads=128):
    ir = DeviceTIR(threads)
    a, b, c, d = [ir.buffer(name, 32) for name in "abcd"]
    i = ir.variable("i")
    one = ir.node("ir.FloatImm", dtype="float32", value=1.0)
    statements = [
        ir.store(a, i, one),
        ir.store(b, i, ir.binary("Add", ir.load(a, i), one)),
        ir.store(c, i, ir.call("tirx.exp", [ir.load(b, i)])),
    ]
    if branch:
        statements.append(ir.store(a, i, ir.binary("Add", ir.load(b, i), one)))
    if barrier:
        statements.append(ir.barrier())
    statements.append(ir.store(d, i, ir.binary("Mul", ir.load(c, i), ir.load(a if branch else b, i))))
    return ir.finish([s if ir.ir.kind(s) == "tirx.Evaluate" else ir.loop(i, 32, s) for s in statements])


def softmax_rows(cached=False, barrier=False):
    ir = DeviceTIR(128)
    a, b, c, d = [ir.buffer(name, 1) for name in "abcd"]
    zero = ir.integer(0)

    def reduce(kind, buffer):
        name = ir.node(
            "tirx.StringImm", value=ir.value("ffi.String", f"tl::AllReduce<tl::{kind}Op, 32, 1, 0>::run")
        )
        return ir.call("tirx.call_extern", [name, ir.load(buffer, zero)])

    initial = ir.node("ir.FloatImm", dtype="float32", value=1.0)
    if cached:
        source = ir.node(
            "tirx.Buffer",
            data=ir.ir.params[1],
            dtype="float32",
            shape=ir.array([ir.integer(128)]),
            strides=ir.array([]),
            elem_offset=zero,
        )
        initial = ir.load(source, ir.thread)
        output = ir.node(
            "tirx.Buffer",
            data=ir.ir.params[0],
            dtype="float32",
            shape=ir.array([ir.integer(128)]),
            strides=ir.array([]),
            elem_offset=zero,
        )
    return ir.finish(
        [
            ir.store(a, zero, initial),
            *([ir.barrier()] if barrier else []),
            ir.store(b, zero, reduce("Max", a)),
            ir.store(c, zero, ir.call("tirx.exp", [ir.binary("Sub", ir.load(a, zero), ir.load(b, zero))])),
            ir.store(d, zero, reduce("Sum", c)),
            ir.store(a, zero, ir.binary("Div", ir.load(c, zero), ir.load(d, zero))),
            *([ir.store(output, ir.thread, ir.load(a, zero))] if cached else []),
        ]
    )


def buffered_loop(slots, barrier=False):
    ir = DeviceTIR(128)
    panel, accum = ir.buffer("panel", slots), ir.buffer("accum", 1)
    ptr = ir.ir.params[0]
    source = ir.node(
        "tirx.Buffer",
        data=ptr,
        dtype="float32",
        shape=ir.array([ir.integer(16 * 128)]),
        strides=ir.array([]),
        elem_offset=ir.integer(0),
    )
    i, zero = ir.variable("k"), ir.integer(0)
    slot = ir.node("tirx.FloorMod", a=i, b=ir.integer(slots), dtype="int32")
    row = ir.node("tirx.Mul", a=i, b=ir.integer(128), dtype="int32")
    index = ir.node("tirx.Add", a=row, b=ir.thread, dtype="int32")
    body = [
        ir.store(panel, slot, ir.load(source, index)),
        ir.store(accum, zero, ir.binary("Add", ir.load(accum, zero), ir.load(panel, slot))),
    ]
    if barrier:
        body.append(ir.barrier())
    return ir.finish(
        [
            ir.store(accum, zero, ir.node("ir.FloatImm", dtype="float32", value=0.0)),
            ir.loop(i, 16, ir.sequence(body)),
        ]
    )


def disjoint_barrier_loop(positions, ctas=1):
    """Every iteration writes different TSM bytes; only barriers order iterations."""
    ir = DeviceTIR(128)
    launch = ir.ir.data(ir.ir.mapping(ir.ir.data(ir.fn["attrs"])["__dict__"])["thread_extent"])
    for i in range(0, len(launch), 2):
        if ir.ir.data(launch[i]) == "blockIdx.x":
            launch[i + 1] = ir.integer(ctas)
    shared = ir.buffer("panel", 16 * 128 * 2, "shared.dyn")
    attrs = ir.ir.data(ir.ir.data(ir.fn["attrs"])["__dict__"])
    attrs.extend([ir.value("ffi.String", "dyn_shared_memory_buf"), ir.integer(16 * 128 * 2 * 4)])
    k = ir.variable("k")
    base = ir.node("tirx.Mul", a=k, b=ir.integer(256), dtype="int32")
    index = ir.node("tirx.Add", a=base, b=ir.thread, dtype="int32")
    second = ir.node("tirx.Add", a=index, b=ir.integer(128), dtype="int32")
    one = ir.node("ir.FloatImm", dtype="float32", value=1.0)
    body = []
    for i, stmt in enumerate([ir.store(shared, index, one), ir.store(shared, second, one)]):
        if i in positions:
            body.append(ir.barrier())
        body.append(stmt)
    if 2 in positions:
        body.append(ir.barrier())
    return ir.finish([ir.loop(k, 16, ir.sequence(body))])


def cached_elementwise(ctas=1):
    ir = DeviceTIR(128, ctas=ctas)
    local, result = ir.buffer("local", 32), ir.buffer("result", 32)
    globals = []
    for ptr in (ir.ir.params[1], ir.ir.params[0]):
        globals.append(
            ir.node(
                "tirx.Buffer",
                data=ptr,
                dtype="float32",
                shape=ir.array([ir.integer(4096 * ctas)]),
                strides=ir.array([]),
                elem_offset=ir.integer(0),
            )
        )
    i = ir.variable("i")
    row = ir.node("tirx.Mul", a=i, b=ir.integer(128), dtype="int32")
    index = ir.node("tirx.Add", a=row, b=ir.thread, dtype="int32")
    if ctas > 1:
        base = ir.node("tirx.Mul", a=ir.block, b=ir.integer(4096), dtype="int32")
        index = ir.node("tirx.Add", a=base, b=index, dtype="int32")
    return ir.finish(
        [
            ir.loop(i, 32, ir.store(local, i, ir.load(globals[0], index))),
            ir.loop(i, 32, ir.store(result, i, ir.call("tirx.exp", [ir.load(local, i)]))),
            ir.loop(i, 32, ir.store(globals[1], index, ir.load(result, i))),
        ]
    )


def masked_async_copy(partial_wait=False, empty_commits=0, unroll_commits=False):
    ir = DeviceTIR(64)
    shared = ir.buffer("shared", 64, "shared.dyn")
    attrs = ir.ir.data(ir.ir.data(ir.fn["attrs"])["__dict__"])
    attrs.extend([ir.value("ffi.String", "dyn_shared_memory_buf"), ir.integer(256)])
    marker = ir.call("tirx.type_annotation", [], "float32")

    def pointer(ptr, mode):
        return ir.call(
            "tirx.tvm_access_ptr", [marker, ptr, ir.thread, ir.integer(1), ir.integer(mode)], "handle"
        )

    destination = pointer(ir.ir.data(shared)["data"], 2)
    source = pointer(ir.ir.params[1], 1)
    remainder = ir.node("tirx.FloorMod", a=ir.thread, b=ir.integer(2), dtype="int32")
    predicate = ir.node("tirx.EQ", a=remainder, b=ir.integer(0), dtype="bool")
    copy = ir.node(
        "tirx.Evaluate",
        value=ir.call("tl.ptx_cp_async", [destination, source, ir.integer(1), predicate], "int32"),
    )
    commit = ir.node("tirx.Evaluate", value=ir.call("tirx.ptx_commit_group", [], "int32"))
    keep = max(0, empty_commits - 1)
    wait = ir.node("tirx.Evaluate", value=ir.call("tirx.ptx_wait_group", [ir.integer(keep)], "int32"))
    if partial_wait:
        guard = ir.node("tirx.LT", a=ir.thread, b=ir.integer(32), dtype="bool")
        wait = ir.node("tirx.IfThenElse", condition=guard, then_case=wait, else_case=0)
    extra = (
        [commit] * empty_commits
        if unroll_commits
        else [ir.loop(ir.variable("group"), empty_commits, commit)] if empty_commits else []
    )
    return ir.finish([copy, commit, *extra, wait, ir.barrier()])


def cached_cube():
    ir = DeviceTIR(128)
    a, b = [ir.buffer(name, 8, dtype="float16") for name in ("a", "b")]
    c = ir.buffer("c", 8)
    i = ir.variable("i")
    statements = [ir.loop(i, 8, ir.store(c, i, ir.node("ir.FloatImm", dtype="float32", value=0.0)))]
    for local, ptr in zip((a, b), ir.ir.params[1:]):
        ir.ir.data(ptr)["type_annotation"] = ir.node(
            "ir.PointerType",
            element_type=ir.node("ir.PrimType", dtype="float16"),
            storage_scope=ir.value("ffi.String", "global"),
        )
        source = ir.node(
            "tirx.Buffer",
            data=ptr,
            dtype="float16",
            shape=ir.array([ir.integer(1024)]),
            strides=ir.array([]),
            elem_offset=ir.integer(0),
        )
        base = ir.node("tirx.Mul", a=ir.thread, b=ir.integer(8), dtype="int32")
        src_index = ir.node(
            "tirx.Ramp", base=base, stride=ir.integer(1), lanes=ir.integer(8), dtype="int32x8"
        )
        dst_index = ir.node(
            "tirx.Ramp", base=ir.integer(0), stride=ir.integer(1), lanes=ir.integer(8), dtype="int32x8"
        )
        load = ir.node(
            "tirx.BufferLoad", buffer=source, indices=ir.array([src_index]), dtype="float16x8", predicate=0
        )
        statements.append(ir.store(local, dst_index, load))
    args = [
        ir.node("tirx.StringImm", value=ir.value("ffi.String", value))
        for value in ("m16n16k16", "row", "col", "fp16", "fp16", "fp32")
    ]
    for buffer in (a, b, c):
        args.extend([ir.ir.data(buffer)["data"], ir.integer(0)])
    args.append(ir.integer(0))
    statements.append(ir.node("tirx.Evaluate", value=ir.call("tirx.ptx_mma", args, "int32")))
    return ir.finish(statements)


def cube_vector_cube():
    """Insert a real vector update between two encoded MMAs in the archived TIR."""
    ir = DeviceTIR()
    path = Path(__file__).parent / "data/tilelang/aiu_off.json.gz"
    ir.document = json.loads(gzip.decompress(path.read_bytes()))
    ir.ir = TIR(ir.document)
    ir.nodes = ir.ir.nodes
    site = next(
        i
        for i, n in enumerate(ir.nodes)
        if n["type"] == "tirx.Evaluate" and ir.ir.call(n["data"]["value"])[0] == "tirx.ptx_mma"
    )
    call = ir.ir.data(site)["value"]
    args = ir.ir.call(call)[1]
    buffer = next(
        i for i, n in enumerate(ir.nodes) if n["type"] == "tirx.Buffer" and n["data"]["data"] == args[10]
    )
    variable = ir.variable("post_index")
    index = ir.node("tirx.Add", a=args[11], b=variable, dtype="int32")
    post = ir.store(
        buffer,
        index,
        ir.binary("Mul", ir.load(buffer, index), ir.node("ir.FloatImm", dtype="float32", value=2.0)),
    )
    before = ir.node("tirx.Evaluate", value=call)
    after = ir.node("tirx.Evaluate", value=call)
    ir.nodes[site] = dict(
        type="tirx.SeqStmt", data=dict(seq=ir.array([before, ir.loop(variable, 8, post), after]))
    )
    return ir.document
