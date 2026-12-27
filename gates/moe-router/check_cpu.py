# SPDX-License-Identifier: Apache-2.0
"""Compile the real launcher with a CPU stub, without CANN or torch."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    src = Path(__file__).resolve().parents[2] / "ops/moe-router"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "aclrtlaunch_moe_router.h").write_text("""
inline int aclrtlaunch_moe_router(unsigned blocks, void *stream, void *x, void *w, void *y, uint32_t n) {
    return blocks == 8 && uintptr_t(stream) == 5 && uintptr_t(x) == 4096 &&
           uintptr_t(w) == 135168 && uintptr_t(y) == 1183744 ? n : 999;
}
""")
        lib = root / "lib.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-shared", "-fPIC", "-O2",
                        "-I", tmp, str(src / "launch.cpp"), "-o", str(lib)], check=True)
        launch = ctypes.CDLL(str(lib)).moe_router_256_v1
        launch.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int64]
        launch.restype = ctypes.c_int32
        base = [4096, 135168, 1183744]
        cases = [(base, n, n) for n in range(1, 33)] + [(base, n, -1) for n in (-1, 0, 33, 2**32 + 1)]
        for i in range(3):
            for ptr, error in ((0, -2), (base[i]+1, -3), (base[i-1]+32, -4)):
                args = base.copy()
                args[i] = ptr
                cases.append((args, 32, error))
        for args, n, expected in cases:
            rc = launch(5, *args, n)
            if rc != expected:
                raise AssertionError((args, n, expected, rc))
        print(f"{len(cases)} router ABI cases passed")


if __name__ == "__main__":
    main()
