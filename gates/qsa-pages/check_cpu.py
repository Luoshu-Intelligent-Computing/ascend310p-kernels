# SPDX-License-Identifier: Apache-2.0
"""Check page kernel ABI bounds and prevent aliasing before enqueue."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "ops/qsa-pages"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "aclrtlaunch_qsa_pages.h").write_text("""
inline int aclrtlaunch_qsa_pages(unsigned blocks, void *stream, void *, void *scales, void *,
                                 void *, void *, void *, void *, uint32_t n, uint32_t h,
                                 uint32_t pages, uint32_t quant) {
    if (blocks != 8 || stream != (void *)0x40 || !n || !h || !pages || bool(scales) != quant)
        return 999;
    return 70 + quant;
}
""")
        lib = root / "abi.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-I", temp,
                        str(folder / "launch.cpp"), "-o", str(lib)], check=True)
        fn = ctypes.CDLL(str(lib)).qsa_pages_256_v1
        fn.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int64]*3
        fn.restype = ctypes.c_int32
        count = 0
        for q in (0, 1):
            args = [0x40, *(i << 26 for i in range(1, 8)), 4, 2, 257]
            if not q:
                args[2] = None

            def check(code, *edits):
                nonlocal count
                changed = args.copy()
                for i, x in edits:
                    changed[i] = x
                actual = fn(*changed)
                if actual != code:
                    raise AssertionError((q, edits, actual, code))
                count += 1

            for n in range(1, 5):
                for h in (1, 2):
                    for blocks in (129, 256, 257):
                        check(70+q, (8, n), (9, h), (10, blocks))
            for i, lo, hi in ((8, 1, 4), (9, 1, 2), (10, 129, 257)):
                for v in (-1, lo-1, hi+1, 1 << 44):
                    check(-1, (i, v))
            for i in range(1, 8):
                if i != 2:
                    check(-2, (i, None))
                check(-3, (i, 0x100002))
            lengths = [0, 257*16*1024*(2-q), 257*16*4*4, 257*4, 4*512*4, 16,
                       4*2051*1024*2, 4*2080]
            for out in (6, 7):
                for j in range(1, out):
                    if not args[j]:
                        continue
                    end = args[j] + ((lengths[j]+31)//32)*32
                    check(-4, (out, end-32))
                    check(-4, (out, args[j]-lengths[out]+32))
                    check(70+q, (out, end))
                    check(70+q, (out, args[j]-lengths[out]))
        print(f"PASS CPU QSA page ABI: {count} cases")


if __name__ == "__main__":
    main()
