# SPDX-License-Identifier: Apache-2.0
"""Exercise the exact C entry without CANN or an accelerator."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "ops/moe-merge"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        stub = root / "aclrtlaunch_merge_top8.h"
        stub.write_text("""
inline int aclrtlaunch_merge_top8(unsigned blocks, void *stream, void *, void *ids,
                                 void *weights, void *, void *, void *, uint32_t n, uint32_t indexed) {
    if (blocks != 8 || stream != (void *)0x40 || !n || n > 32 || (ids != weights) != indexed)
        return 999;
    return indexed ? 75 : 74;
}
""")
        lib = root / "abi.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-I", temp,
                        str(folder / "launch.cpp"), "-o", str(lib)], check=True)
        f = ctypes.CDLL(str(lib)).moe_merge_2048_v1
        f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int64]
        f.restype = ctypes.c_int32
        args = [0x40, 0x200000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 32]
        count = 0

        def check(code, index=None, value=None):
            nonlocal count
            changed = args.copy()
            if index is not None:
                changed[index] = value
            result = f(*changed)
            if result != code:
                raise AssertionError((index, value, result, code))
            count += 1

        check(75)
        check(75, 7, 1)
        check(74, 2, None)
        for n in (0, -1, 33, 1 << 45):
            check(-1, 7, n)
        for i in range(1, 7):
            if i != 2:
                check(-2, i, None)
            check(-3, i, args[i]+2)
        for i, size in enumerate([32768, 32, 32, 4096, 2], start=1):
            check(-4, 6, args[i])
            check(-4, 6, args[i]+32*size-32)
            check(-4, 6, args[i]-32*8192+32)
            check(75, 6, args[i]+32*size)
            check(75, 6, args[i]-32*8192)
        print(f"PASS CPU merge ABI: {count} cases")


if __name__ == "__main__":
    main()
