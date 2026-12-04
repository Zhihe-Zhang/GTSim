"""Optional C ABI cache acceleration; all scheduling remains in the region model."""

from collections import OrderedDict
import ctypes as C
from pathlib import Path
import weakref


def installed_library():
    for name in ("gtsim_region_cache.dll", "gtsim_region_cache.so", "gtsim_region_cache.dylib"):
        path = Path(__file__).with_name(name)
        if path.is_file():
            return path
    return None


def cache_factory(path):
    from gtsim_region_memory import ByteRanges

    lib = C.CDLL(str(Path(path).resolve()))
    ptr, word = C.c_void_p, C.c_uint64
    lib.gtsim_region_cache_abi.restype = C.c_int
    if lib.gtsim_region_cache_abi() != 1:
        raise ValueError("unsupported native region cache ABI")
    lib.gtsim_region_cache_error.restype = C.c_char_p
    lib.gtsim_region_cache_new.argtypes = [word]
    lib.gtsim_region_cache_new.restype = ptr
    lib.gtsim_region_cache_delete.argtypes = [ptr]
    lib.gtsim_region_cache_delete.restype = None
    for name in ("used", "dirty"):
        function = getattr(lib, "gtsim_region_cache_" + name)
        function.argtypes, function.restype = [ptr], word
    lib.gtsim_region_cache_operate.argtypes = [
        ptr,
        C.c_int,
        word,
        C.POINTER(word),
        word,
        C.c_int,
        C.POINTER(C.POINTER(word)),
        C.POINTER(word),
    ]
    lib.gtsim_region_cache_operate.restype = C.c_int

    class NativeCache:
        def __init__(self, capacity):
            self.capacity = capacity
            self.handle = lib.gtsim_region_cache_new(capacity)
            if not self.handle:
                raise ValueError(lib.gtsim_region_cache_error().decode())
            self.finalizer = weakref.finalize(self, lib.gtsim_region_cache_delete, self.handle)
            self.ids, self.names = {}, []

        @property
        def used(self):
            return lib.gtsim_region_cache_used(self.handle)

        def dirty_bytes(self):
            return lib.gtsim_region_cache_dirty(self.handle)

        def operate(self, operation, allocation=None, ranges=(), dirty=False):
            if allocation not in self.ids:
                self.ids[allocation] = len(self.names)
                self.names.append(allocation)
            array = getattr(ranges, "native_words", None)
            if array is None:
                array = (word * (2 * len(ranges)))(*(x for pair in ranges for x in pair))
                if isinstance(ranges, ByteRanges):
                    ranges.native_words = array
            output, length = C.POINTER(word)(), word()
            status = lib.gtsim_region_cache_operate(
                self.handle,
                operation,
                self.ids[allocation],
                array,
                len(ranges),
                dirty,
                C.byref(output),
                C.byref(length),
            )
            if status:
                raise ValueError(lib.gtsim_region_cache_error().decode())
            return output, length.value

        def probe(self, allocation, ranges, dirty=False):
            output, length = self.operate(0, allocation, ranges, dirty)
            return [(output[i + 1], output[i + 2]) for i in range(0, length, 3)]

        def fill(self, allocation, ranges, dirty=False):
            output, length = self.operate(1, allocation, ranges, dirty)
            return [(self.names[output[i]], output[i + 1], output[i + 2]) for i in range(0, length, 3)]

        def invalidate(self, allocation, ranges):
            self.operate(2, allocation, ranges)

        @property
        def entries(self):
            # A diagnostic snapshot for independent tests, never on the hot path.
            output, length = self.operate(3)
            return OrderedDict(
                ((self.names[output[i]], output[i + 1]), (output[i + 2], bool(output[i + 3])))
                for i in range(0, length, 4)
            )

    return NativeCache
