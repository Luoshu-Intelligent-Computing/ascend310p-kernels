# SPDX-License-Identifier: Apache-2.0
"""Exercise all five ABI entries using stub launchers and inert addresses."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "ops/decode-vector"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for name, body in {
            "hc_mix": "void *, void *, void *, uint32_t n) { return n > 0 && n <= 32 ? 71 : 999; }",
            "hc_low": """void *a, void *b, void *c, void *d, uint32_t, uint32_t inject) {
                return inject ? 72 : a == b && c == d ? 73 : 999; }""",
            "qsa_rotate": """void *, void *, void *, void *, void *, void *, void *, void *,
                             uint32_t, uint32_t h) { return h == 1 || h == 2 ? 74 : 999; }""",
            "decode_activate": """void *, void *, void *, uint32_t, uint32_t d, uint32_t step, uint32_t silu) {
                return silu ? 75 : d == 256 && step == 512 ? 76 : 999; }""",
        }.items():
            (root / f"aclrtlaunch_{name}.h").write_text(
                f"inline int aclrtlaunch_{name}(unsigned, void *, {body}\n")
        lib = root / "abi.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-I", temp,
                        str(folder / "launch.cpp"), "-o", str(lib)], check=True)
        so = ctypes.CDLL(str(lib))
        count = 0
        for name, dims, sizes, inputs, expected in (
                ("hc_mix_2048_v1", [32], [262144, 262144, 65536], 2, 71),
                ("hc_low_256_v1", [32], [8192, 128, 8192, 128], 2, 72),
                ("qsa_rotate_256_v1", [32, 2], [262144, 16384, 256, 256, 2048, 2048, 131072, 16384], 6, 74),
                ("silu_mul_310p_v1", [256, 512, 1024], [261632, 261632, 131072], 2, 75),
                ("qsa_gate_256_v1", [512], [262144, 131072, 131072], 2, 76)):
            f = getattr(so, name)
            f.argtypes = [ctypes.c_void_p]*(1+len(sizes)) + [ctypes.c_int64]*len(dims)
            f.restype = ctypes.c_int32
            args = [0x200000*(i+1) for i in range(len(sizes))] + dims

            def check(code, *edits):
                nonlocal count
                changed = args.copy()
                for i, value in edits:
                    changed[i] = value
                result = f(0x40, *changed)
                if result != code:
                    raise AssertionError((name, edits, code, result))
                count += 1

            check(expected)
            check(expected, (len(sizes), 1))
            for i in range(len(sizes), len(args)):
                for value in (-1, 0, args[i]+1, 1 << 60):
                    check(-1, (i, value))
            if expected == 72:
                check(73, (1, None), (3, None))
            if expected == 75:
                check(75, (1, args[0]+1024))
                check(75, (-1, 512))
            for i in range(len(sizes)):
                check(-2, (i, None))
                check(-3, (i, args[i]+2))
            for i in range(inputs, len(sizes)):
                for j in range(i):
                    check(-4, (i, args[j]+2*sizes[j]-32))
                    check(-4, (i, args[j]-2*sizes[i]+32))
                    check(expected, (i, args[j]+2*sizes[j]))
                    check(expected, (i, args[j]-2*sizes[i]))
        print(f"PASS CPU decode vector ABI: {count} cases")


if __name__ == "__main__":
    main()
