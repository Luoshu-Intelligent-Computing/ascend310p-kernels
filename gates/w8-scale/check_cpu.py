# SPDX-License-Identifier: Apache-2.0
"""Compile the production launcher with a host stub; no device or CANN required."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    src = Path(__file__).resolve().parents[2] / "ops/w8-scale"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "aclrtlaunch_w8_scale.h").write_text("""
inline int aclrtlaunch_w8_scale(unsigned blocks, void *stream, void *x, void *y,
                                uint32_t rows, uint32_t width) {
    if (uintptr_t(stream) != 5 || uintptr_t(x) != 4096) return 999;
    auto b = uintptr_t(y);
    if (b != 4096 + rows*width*2 && b != 4096 - ((rows+7)/8)*32) return 998;
    return blocks*10000000 + rows*10000 + width;
}
""")
        lib = root / "lib.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-shared", "-fPIC", "-O2",
                        "-I", tmp, str(src / "launch.cpp"), "-o", str(lib)], check=True)
        launch = ctypes.CDLL(str(lib)).w8_scale_v1
        launch.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int64]*2
        launch.restype = ctypes.c_int32
        cases = []
        for w in (256, 512, 2048, 4096):
            for n in range(1, 257):
                before = 4096 - ((n+7)//8)*32
                after = 4096 + n*w*2
                expected = min(8, (n+7)//8)*10000000 + n*10000 + w
                for ptr, rc in ((before, expected), (after, expected), (before+32, -4), (after-32, -4)):
                    cases.append((4096, ptr, n, w, rc))
        for n in (-1, 0, 257, 2**32+1):
            cases.append((4096, 8192, n, 256, -1))
        for w in (-1, 0, 128, 1024, 4097, 2**32+256):
            cases.append((4096, 8192, 1, w, -1))
        for ptr, rc in ((0, -2), (65, -3), (4096, -4)):
            cases.extend([(4096, ptr, 1, 256, rc), (ptr, 4096, 1, 256, rc)])
        for a, b, n, w, expected in cases:
            rc = launch(5, a, b, n, w)
            if rc != expected:
                raise AssertionError((a, b, n, w, expected, rc))
        print(f"{len(cases)} W8 scale ABI cases passed")


if __name__ == "__main__":
    main()
