from pathlib import Path
import gzip
import sys

import tilelang.ppu.language as T
from gtsim_tile_export import export


def factory(rows, cols, axis, mode, dtype, threads, valid_cols):
    @T.prim_func
    def kernel(A: T.Tensor((rows, valid_cols), dtype), B: T.Tensor((rows if axis == 1 else cols,), dtype)):
        with T.Kernel(1, threads=threads):
            data = T.alloc_fragment((rows, cols), dtype)
            output = T.alloc_fragment((rows if axis == 1 else cols,), dtype)
            T.copy(A[0:rows, 0:cols], data)
            if mode == "sum":
                T.reduce_sum(data, output, dim=axis)
            elif mode == "max":
                T.reduce_max(data, output, dim=axis)
            else:
                T.reduce_min(data, output, dim=axis)
            T.copy(output, B)
    return kernel


root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
cases = [
    ("rows_sum", 4, 4, 1, "sum", "float32", 64, 4),
    ("cols_min", 4, 4, 0, "min", "float32", 64, 4),
    ("rows_max_fp16", 4, 4, 1, "max", "float16", 64, 4),
    ("cols_sum_bf16", 4, 4, 0, "sum", "bfloat16", 64, 4),
    ("full_warp", 4, 32, 1, "sum", "float32", 128, 32),
    ("cross_warp", 2, 128, 1, "min", "float32", 128, 128),
    ("stride8", 8, 8, 0, "max", "float32", 64, 8),
    ("tail", 4, 32, 1, "sum", "float32", 128, 29),
]
for name, *args in cases:
    if len(sys.argv) > 2 and name != sys.argv[2]:
        continue
    target = root / (name + '.json')
    export(factory(*args), target, pass_configs={"tl.disable_warp_specialized": True, "tl.disable_tma_lower": True},
           bindings=dict(probe=name, rows=args[0], cols=args[1], axis=args[2], mode=args[3], dtype=args[4], threads=args[5], valid_cols=args[6]))
    target.with_suffix('.json.gz').write_bytes(gzip.compress(target.read_bytes(), mtime=0))
    print(name, flush=True)
