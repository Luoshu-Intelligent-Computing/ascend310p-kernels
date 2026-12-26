# SPDX-License-Identifier: Apache-2.0
"""Exercise the real launch adapter without CANN or a device."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "ops/w4-expand"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "aclrtlaunch_expand_n16.h").write_text("""
inline int aclrtlaunch_expand_n16(unsigned num, void *s, void *a, void *b,
                                  unsigned e, unsigned n, unsigned k) {
    return num == 8 && s == (void*)64 && a && b && e && n && k ? 70 : 99;
}
""")
        binary = root / "lib.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-I", temp,
                        str(folder / "launch.cpp"), "-o", str(binary)], check=True)
        fn = ctypes.CDLL(str(binary)).w4_expand_n16_v1
        fn.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int64]*3
        fn.restype = ctypes.c_int32
        count = 0
        for n, k in ((1024, 2048), (2048, 512)):
            a = 4096
            for e in (1, 7, 256):
                b = a + n*k*e//2
                c = a + n*k*e
                for src, dst, experts, width, rc in (
                    (a, b, e, k, 70), (c, a, e, k, 70), (a, b-32, e, k, -4), (c-32, a, e, k, -4),
                    (a, a, e, k, -4), (0, b, e, k, -2), (a, 0, e, k, -2),
                    (a+1, b, e, k, -3), (a, b+1, e, k, -3), (a, b, 0, k, -1),
                    (a, b, 257, k, -1), (a, b, e, k+32, -1),
                ):
                    if fn(64, src, dst, experts, n, width) != rc:
                        raise AssertionError((src, dst, experts, n, width, rc))
                    count += 1
        print(f"PASS CPU W4 expand ABI: {count} cases")


if __name__ == "__main__":
    main()
