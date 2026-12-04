"""Optional compiler-side probes; requires the reviewed TileLang host environment.

The regular simulator tests consume the archived .json.gz bundles and do not
import TileLang, TVM, the SDK, or a device driver.
"""

import argparse
import importlib.util
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from gtsim_tile_export import export
import tilelang
from tilelang import tvm
import tilelang.ppu.language as T

ROOT = Path(__file__).resolve().parents[3]


def softmax():
    @T.prim_func
    def kernel(X: T.Tensor((8, 1024), "float32"), Y: T.Tensor((8, 1024), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_fragment((8, 1024), "float32")
            maximum = T.alloc_fragment((8,), "float32")
            total = T.alloc_fragment((8,), "float32")
            T.copy(X, data)
            T.reduce_max(data, maximum, dim=1)
            for i, j in T.Parallel(8, 1024):
                data[i, j] = T.exp2(data[i, j] - maximum[i])
            T.reduce_sum(data, total, dim=1)
            for i, j in T.Parallel(8, 1024):
                data[i, j] = data[i, j] / total[i]
            T.copy(data, Y)

    return kernel


def deferred_reduce():
    @T.prim_func
    def kernel(A: T.Tensor((32, 512), "float32"), B: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=128):
            acc = T.alloc_reducer((32,), "float32", op="sum")
            T.reducer_init(acc)
            frag = T.alloc_fragment((32, 128), "float32")
            for k_tile in T.serial(4):
                T.copy(A[0, k_tile * 128], frag)
                for i, k in T.Parallel(32, 128):
                    T.reducer_update(acc[i], frag[i, k])
            result = T.alloc_fragment((32,), "float32")
            T.finalize_reducer(acc, result)
            T.copy(result, B)

    return kernel


def fill_value():
    @T.prim_func
    def kernel(S: T.Tensor((1,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_fragment((128,), "float32")
            T.fill(data, S[0] + 1.0)
            T.copy(data, B)

    return kernel


def seeded_reduce():
    @T.prim_func
    def kernel(
        A: T.Tensor((32, 512), "float32"), S: T.Tensor((1,), "float32"), B: T.Tensor((32,), "float32")
    ):
        with T.Kernel(1, threads=128):
            acc = T.alloc_reducer((32,), "float32", op="sum")
            T.reducer_init(acc, S[0])
            frag = T.alloc_fragment((32, 128), "float32")
            for k_tile in T.serial(4):
                T.copy(A[0, k_tile * 128], frag)
                for i, k in T.Parallel(32, 128):
                    T.reducer_update(acc[i], frag[i, k])
            result = T.alloc_fragment((32,), "float32")
            T.finalize_reducer(acc, result)
            T.copy(result, B)

    return kernel


def fill_shared_value():
    @T.prim_func
    def kernel(S: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            seed = T.alloc_shared((128,), "float32")
            data = T.alloc_fragment((128,), "float32")
            T.copy(S, seed)
            T.fill(data, seed[0] * 2.0 + 1.0)
            T.fill(seed, 0.0)
            T.copy(data, B)

    return kernel


def fill_fragment_value():
    @T.prim_func
    def kernel(S: T.Tensor((1,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            seed = T.alloc_fragment((1,), "float32")
            data = T.alloc_fragment((128,), "float32")
            T.annotate_layout({seed: T.Fragment((1,), forward_fn=lambda i, r: (r, i), replicate=128)})
            T.fill(seed, S[0])
            T.fill(data, seed[0] * 2.0 + 1.0)
            T.fill(seed, 0.0)
            T.copy(data, B)

    return kernel


def fill_loop():
    @T.prim_func
    def kernel(S: T.Tensor((16,), "float32"), B: T.Tensor((16, 128), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_fragment((128,), "float32")
            for k in T.serial(16):
                T.fill(data, S[k] + 1.0)
                T.copy(data, B[k, 0])

    return kernel


def make_case(name):
    if name == "fill_shared":
        return fill_shared_value(), {"tl.disable_aiu_lower": True}
    if name in ("gemm_aiu_on", "gemm_aiu_off"):
        source = Path(tilelang.__file__).resolve().parent.parent / "examples/ppu/gemm/ppu_example_gemm.py"
        op = runpy.run_path(str(source))["matmul"]
        prim = getattr(op, "jit_impl", op).get_tir(
            M=128, N=64, K=96, block_M=64, block_N=64, block_K=32, num_stages=2, dtype=T.bfloat16
        )
        return prim, {"tl.disable_aiu_lower": name == "gemm_aiu_off", "tl.disable_ldmat_swzl": False}
    if name == "fp4_expert_up_m256":
        source = ROOT / "tests/cases/deepseek_v41/gemm_fp4_expert/source/kernel.py"
        spec = importlib.util.spec_from_file_location("gtsim_fp4_probe", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        op = module.fp4_gemm_kernel
        with patch.object(module.T, "symbolic", side_effect={"M": 256}.__getitem__):
            prim = getattr(op, "jit_impl", op).get_tir(2304, 5120, 32, scale_dtype=module.FE8M0)
        return prim, module.pass_configs
    factory = {
        "softmax8x1024": softmax,
        "deferred_reduce": deferred_reduce,
        "pointwise": pointwise,
        "recurrence": recurrence,
        "fill_value": fill_value,
        "seeded_reduce": seeded_reduce,
        "fill_fragment": fill_fragment_value,
        "fill_loop": fill_loop,
    }[name]
    return factory(), {}


def pointwise(elements=512):
    @T.prim_func
    def kernel(A: T.Tensor((elements,), "float32"), B: T.Tensor((elements,), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_fragment((elements,), "float32")
            T.copy(A, data)
            for i in T.Parallel(elements):
                data[i] = data[i] + 1.0
            for i in T.Parallel(elements):
                data[i] = T.exp2(data[i])
            for i in T.Parallel(elements):
                data[i] = data[i] * 2.0
            T.copy(data, B)

    return kernel


def recurrence(elements=16):
    @T.prim_func
    def kernel(A: T.Tensor((elements,), "float32"), B: T.Tensor((elements,), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_shared((elements,), "float32")
            T.copy(A, data)
            for i in T.serial(1, elements):
                data[i] = data[i - 1] + data[i]
            T.copy(data, B)

    return kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "gemm_aiu_on",
            "gemm_aiu_off",
            "softmax8x1024",
            "deferred_reduce",
            "fp4_expert_up_m256",
            "pointwise",
            "recurrence",
            "fill_value",
            "seeded_reduce",
            "fill_shared",
            "fill_fragment",
            "fill_loop",
        ],
    )
    args = parser.parse_args()
    with tvm.target.Target({"kind": "ppu", "arch": "ppu_15"}):
        for name in args.cases:
            prim, configs = make_case(name)
            export(prim, args.output / (name + ".json"), pass_configs=configs)
            print(name, "exported", flush=True)


if __name__ == "__main__":
    main()
