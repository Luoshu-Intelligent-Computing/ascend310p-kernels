# SPDX-License-Identifier: Apache-2.0
"""Compile the GDN vector wrapper with a stub launcher, no CANN or device."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "ops/gdn-vector"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "aclrtlaunch_gdn_vector.h").write_text("""
inline int aclrtlaunch_gdn_vector(unsigned blocks, void *stream, void *a, void *b, void *c,
                                  void *dst, uint32_t n, uint32_t h, uint32_t stride) {
    if (blocks != 8 || stream != (void *)0x40 || !n || n > 32 || (h != 8 && h != 16))
        return 999;
    return !stride ? 70 : stride == h*256 ? 71 : stride == h*768 ? 72 : 999;
}
""")
        lib = root / "abi.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-I", temp,
                        str(folder / "launch.cpp"), "-o", str(lib)], check=True)
        so = ctypes.CDLL(str(lib))
        count = 0
        for mode in (0, 1, 3):
            f = so.gdn_finish_128_v1 if mode else so.gdn_prepare_128_v1
            f.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int64]*(3 if mode else 2)
            f.restype = ctypes.c_int32
            args = [0x40, 0x200000, 0x400000, 0x600000, 0x800000, 32, 16]
            if mode:
                args.append(4096*mode)
            ok = {0: 70, 1: 71, 3: 72}[mode]

            def check(code, *edits):
                nonlocal count
                changed = args.copy()
                for index, value in edits:
                    changed[index] = value
                result = f(*changed)
                if result != code:
                    raise AssertionError((mode, edits, result, code))
                count += 1

            check(ok)
            for n in (-1, 0, 33, 1 << 45):
                check(-1, (5, n))
            for h in (-8, 0, 12, 32, 1 << 60):
                check(-1, (6, h))
            for i in range(1, 5):
                check(-2, (i, None))
                check(-3, (i, args[i]+2))
            if mode:
                for stride in (-1, 0, 4095, 8192, 1 << 48):
                    check(-1, (7, stride))
                check(ok, (5, 1), (6, 8), (7, 2048*mode))
                sizes = (262144, (31*mode+1)*8192, 256)
            else:
                check(70, (5, 1), (6, 8))
                for n, h in ((1, 16), (2, 8), (3, 8)):
                    check(-5, (5, n), (6, h))
                check(-4, (2, args[1]))
                check(-4, (3, args[2]))
                sizes = (524288, 131072, 131072)
            for i, size in enumerate(sizes, start=1):
                check(-4, (4, args[i]+size-32))
                check(-4, (4, args[i]-262144+32))
                check(ok, (4, args[i]+size))
                check(ok, (4, args[i]-262144))
        print(f"PASS CPU GDN vector ABI: {count} cases")


if __name__ == "__main__":
    main()
