# SPDX-License-Identifier: Apache-2.0
"""Check synchronous ABI validation and launch arguments without CANN."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "ops/hc-norm"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "aclrtlaunch_hc_norm.h").write_text("""
inline int aclrtlaunch_hc_norm(unsigned blocks, void *stream, void *x, void *,
                               void *update, void *gate, void *saved, void *norm,
                               uint32_t n, uint32_t inject) {
    if (blocks != 8 || stream != (void *)0x40 || !n || n > 32 || inject > 1)
        return 999;
    if (inject) return (saved != norm && gate && update) ? 75 : 999;
    return (update == x && gate == x && saved == norm) ? 74 : 999;
}
""")
        lib = root / "abi.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-I", temp,
                        str(folder / "launch.cpp"), "-o", str(lib)], check=True)
        f = ctypes.CDLL(str(lib)).hc_norm_2048_v1
        f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int64]
        f.restype = ctypes.c_int32
        args = [0x40, 0x200000, 0x400000, 0x600000, 0x800000, 0xa00000, 0xc00000, 32]
        count = 0

        def check(code, *edits):
            nonlocal count
            changed = args.copy()
            for i, value in edits:
                changed[i] = value
            result = f(*changed)
            if result != code:
                raise AssertionError((edits, result, code))
            count += 1

        for n in (1, 32):
            check(75, (7, n))
            check(74, (7, n), (3, None), (4, None), (5, None))
        for n in (0, -1, 33, 1 << 45):
            check(-1, (7, n))
        for i in range(1, 7):
            check(-2, (i, None))
            check(-3, (i, args[i]+2))
        for out in (5, 6):
            for i, size in enumerate((524288, 16384, 131072, 256, 524288), start=1):
                if i >= out:
                    break
                check(-4, (out, args[i]))
                check(-4, (out, args[i]+size-32))
                check(-4, (out, args[i]-524288+32))
                check(75, (out, args[i]+size))
                check(75, (out, args[i]-524288))
        print(f"PASS CPU HC ABI: {count} cases")


if __name__ == "__main__":
    main()
