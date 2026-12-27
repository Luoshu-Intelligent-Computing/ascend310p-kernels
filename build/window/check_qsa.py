# SPDX-License-Identifier: Apache-2.0
"""Check QSA prefill ABI bounds and launch argument validation."""
import ctypes
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "window/qsa-prefill"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "aclrtlaunch_qsa_prefill_device.h").write_text(
            """
inline int aclrtlaunch_qsa_prefill_device(unsigned blocks, void *stream,
                                          void *, void *, void *, void *,
                                          unsigned rows, unsigned first,
                                          unsigned pv) {
    if (blocks != 8 || stream != (void *)0x40 || !rows || rows % 32 ||
        first < 2048 || pv > 1)
        return 901;
    return 70 + (int)pv;
}
"""
        )
        lib = root / "abi.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-I", temp,
                        str(folder / "launch.cpp"), "-o", str(lib)], check=True)
        qk = ctypes.CDLL(str(lib)).qsa_prefill_qk_256_v1
        pv = ctypes.CDLL(str(lib)).qsa_prefill_pv_256_v1
        for fn in (qk, pv):
            fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3
            fn.restype = ctypes.c_int32
        count = 0
        ptrs = [0x40, 0x1000000, 0x10000000, 0x20000000, 0x40000000]

        def check(fn, expected, pointers=ptrs, rows=32, groups=520, first=2048):
            nonlocal count
            rc = fn(*pointers, rows, groups, first)
            if rc != expected:
                raise AssertionError((fn.__name__, rc, expected, pointers, rows, groups, first))
            count += 1

        for fn, success in ((qk, 70), (pv, 71)):
            check(fn, success)
            for n in (32, 64, 256, 3840, 4096):
                for groups in (16384, 20480, 24576):
                    check(fn, success, rows=n, groups=groups, first=groups*4-n)
                    check(fn, -1, rows=n, groups=groups, first=groups*4-n+1)
            for n in (-32, 0, 31, 33, 4128):
                check(fn, -1, rows=n, groups=16384)
            for groups, first in ((519, 2048), (24577, 2048), (520, 2047), (520, 2049)):
                check(fn, -1, groups=groups, first=first)
            for i in range(5):
                bad = ptrs.copy()
                bad[i] = 0
                check(fn, -2, bad)
                if i:
                    for addr in (ptrs[i] + 1, 2**64 - 32):
                        bad[i] = addr
                        check(fn, -3, bad)
            for addr in ptrs[1:4]:
                check(fn, -4, ptrs[:4] + [addr + 32])
        print(f"PASS CPU QSA prefill ABI: {count} cases")


if __name__ == "__main__":
    main()
