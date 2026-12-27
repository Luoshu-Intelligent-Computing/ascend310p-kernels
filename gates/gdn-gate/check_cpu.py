# SPDX-License-Identifier: Apache-2.0
"""Exercise sizes, two view layouts and output alias rejection without CANN."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "ops/gdn-gate"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "aclrtlaunch_gdn_gate.h").write_text("""
inline int aclrtlaunch_gdn_gate(unsigned blocks, void *stream, void *, void *, void *, void *,
                                void *, void *, uint32_t n, uint32_t h, uint32_t stride) {
    if (blocks != (n < 8 ? n : 8) || stream != (void *)0x40 || !n || n > 32) return 999;
    return h == stride ? 70 : 71;
}
""")
        lib = root / "abi.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-I", temp,
                        str(folder / "launch.cpp"), "-o", str(lib)], check=True)
        f = ctypes.CDLL(str(lib)).gdn_gate_v1
        f.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int64]*3
        f.restype = ctypes.c_int32
        count = 0
        for h, stride in ((16, 16), (16, 6176), (32, 32)):
            args = [0x40, *(i << 20 for i in range(1, 7)), 32, h, stride]
            ok = 70 if stride == h else 71

            def check(code, *edits):
                nonlocal count
                changed = args.copy()
                for i, x in edits:
                    changed[i] = x
                got = f(*changed)
                if got != code:
                    raise AssertionError((h, stride, edits, got, code))
                count += 1

            for n in range(1, 33):
                check(ok, (7, n))
            if stride != h:
                check(ok, (2, args[1]+32))
            for n in (-1, 0, 33, 1 << 46):
                check(-1, (7, n))
            for bad in (-16, 0, 8, 33, 1 << 46):
                check(-1, (8, bad))
                check(-1, (9, bad))
            check(-1, (8, 32), (9, 6176))
            for i in range(1, 7):
                check(-2, (i, None))
                check(-3, (i, args[i]+2))
            span = 2*(31*stride+h)
            sizes = [0, span, span, 2*h, 4*h, 64*h, 128*h]
            for out in (5, 6):
                for j in range(1, out):
                    check(-4, (out, args[j]+sizes[j]-32))
                    check(-4, (out, args[j]-sizes[out]+32))
                    check(ok, (out, args[j]+sizes[j]))
                    check(ok, (out, args[j]-sizes[out]))
        print(f"PASS CPU GDN gate ABI: {count} cases")


if __name__ == "__main__":
    main()
