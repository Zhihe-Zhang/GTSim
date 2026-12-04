"""Small compiler-side semantic coverage probes."""

import tilelang.ppu.language as T


def masked():

    @T.prim_func
    def kernel(A: T.Tensor((300,), "float32"), B: T.Tensor((300,), "float32")):
        with T.Kernel(3, threads=128) as block:
            data = T.alloc_fragment((128,), "float32")
            T.copy(A[block * 128], data)
            for i in T.Parallel(128):
                data[i] = data[i] + 1.0
                data[i] = data[i] * 2.0
            T.copy(data, B[block * 128])

    return kernel


def accumulating():

    @T.prim_func
    def kernel(A: T.Tensor((4, 128), "float16"), B: T.Tensor((4,), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_fragment((4, 128), "float16")
            result = T.alloc_fragment((4,), "float32")
            T.copy(A, data)
            T.fill(result, 1.0)
            T.reduce_absmax(data, result, dim=1, clear=False)
            T.copy(result, B)

    return kernel


def atomic_collision():

    @T.prim_func
    def kernel(A: T.Tensor((128,), "float32"), B: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_fragment((128,), "float32")
            T.copy(A, data)
            for i in T.Parallel(128):
                T.atomic_add(B[0], data[i])

    return kernel


def indexed_loop():
    @T.prim_func
    def kernel(A: T.Tensor((4, 128), "float32"), I: T.Tensor((2,), "int32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            start = I[0]
            count = I[1]
            data = T.alloc_fragment((128,), "float32")
            T.fill(data, 0.0)
            for k in T.serial(count):
                T.copy(A[start + k, 0], data)
            T.copy(data, B)

    return kernel


def bound_parallel(inline=False):
    @T.prim_func
    def kernel(A: T.Tensor((2, 128), "float32"), B: T.Tensor((2, 128), "float32")):
        with T.Kernel(1, threads=128):
            scale = A[0, 0]
            for row in T.Parallel(2):
                for col in T.Parallel(128):
                    if inline:
                        B[row, col] = (A[row, col] + scale) * 2.0
                    else:
                        x = A[row, col]
                        y = x + scale
                        if col < 64:
                            B[row, col] = y + y
                        else:
                            B[row, col] = y * 2.0

    return kernel


def threaded_atomic(participants=128, targets=1, iterations=1, logical=False):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_shared((128,), "float32")
            T.copy(A, data)
            for k in T.serial(iterations):
                if logical:
                    for i in T.Parallel(participants):
                        T.atomic_add(B[i % targets], data[i] + T.cast(k, "float32"))
                else:
                    tx = T.get_thread_binding()
                    if tx < participants:
                        T.atomic_add(B[tx % targets], data[tx] + T.cast(k, "float32"))

    return kernel


def thread_condition(inline=False, nested=False, operation="store", static=False):
    @T.prim_func
    def kernel(
        I: T.Tensor((2,), "int32"),
        J: T.Tensor((128,), "int32"),
        A: T.Tensor((128,), "float32"),
        B: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if static:
                if tx % 2 == 0:
                    B[tx] = 1.0
            elif inline:
                if I[tx % 2] > 0:
                    B[tx] = 1.0
            else:
                gate = I[tx % 2]
                if gate > 0:
                    if nested:
                        other = J[tx]
                        if other > 0:
                            if operation == "atomic":
                                T.atomic_add(B[tx % 4], 1.0)
                            else:
                                B[tx] = A[tx] * 2.0
                        if other < 0:
                            B[tx] = -2.0
                    else:
                        B[tx] = 1.0
                if gate < 0:
                    B[tx] = -1.0

    return kernel


def mixed_binding(inline=False, explicit=False, atomic=False):
    @T.prim_func
    def kernel(A: T.Tensor((2, 128), "float32"), B: T.Tensor((2, 128), "float32")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            scale = A[0, 0]
            if explicit:
                for row in T.serial(2):
                    if inline:
                        B[row, tx] = (A[row, tx] + scale) * 2.0
                    else:
                        x = A[row, tx]
                        y = x + scale
                        B[row, tx] = y + y
            else:
                for row in T.Parallel(2):
                    for col in T.Parallel(128):
                        if atomic:
                            T.atomic_add(B[row, col], A[row, tx])
                        elif inline:
                            B[row, col] = (A[row, tx] + scale) * 2.0
                        else:
                            x = A[row, tx]
                            y = x + scale
                            B[row, col] = y + y

    return kernel


def parallel_condition(mixed=False, inline=False):
    @T.prim_func
    def kernel(I: T.Tensor((2,), "int32"), B: T.Tensor((2, 128), "float32")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            for row in T.Parallel(2):
                for col in T.Parallel(128):
                    if mixed:
                        index = tx % 2
                    else:
                        index = col % 2
                    if inline:
                        if I[index] > 0:
                            B[row, col] = 1.0
                    else:
                        gate = I[index]
                        if gate > 0:
                            B[row, col] = 1.0
                        if gate < 0:
                            B[row, col] = -1.0

    return kernel
