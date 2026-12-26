# SPDX-License-Identifier: Apache-2.0
"""Verify sign extension and actual 310P NZ storage for the two Eco bank shapes."""
import ctypes
import json
import os
from statistics import median
import sys
from time import perf_counter

import torch
import torch_npu


def check(op, experts, n, k):
    shape = (experts, n, k)
    packed = torch.randint(-128, 128, (experts, n, k//2), dtype=torch.int8)
    packed.flatten()[:256] = torch.arange(-128, 128, dtype=torch.int8)
    source = packed.view(experts, n//16, 16, k//64, 32).transpose(2, 3).contiguous().npu()
    dest = torch_npu.npu_format_cast(torch.empty(shape, dtype=torch.int8, device="npu"), 29)
    if torch_npu.get_npu_format(dest) != 29:
        raise RuntimeError("no NZ output")
    stream = torch.npu.current_stream().npu_stream

    def run():
        rc = op(stream, source.data_ptr(), dest.data_ptr(), experts, n, k)
        if rc:
            raise RuntimeError(rc)

    run()
    result = torch_npu.npu_format_cast(dest, 2).cpu()
    for j in range(0, experts, 8):
        x = packed[j:j+8]
        ref = torch.stack(((x << 4) >> 4, x >> 4), -1).flatten(-2)
        y = result[j:j+8]
        if not torch.equal(y, ref):
            raise RuntimeError(f"mismatch count={(y!=ref).sum()} got={y[0,0,:24]} ref={ref[0,0,:24]}")
    times = []
    for _ in range(5):
        torch.npu.synchronize()
        start = perf_counter()
        for _ in range(5):
            run()
        torch.npu.synchronize()
        times.append((perf_counter()-start)*200)
    print(json.dumps(dict(shape=shape, exact=True, samples_ms=times, ms=median(times))), flush=True)


if __name__ == "__main__":
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("use synchronous launch queue")
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(512)
    op = ctypes.CDLL(sys.argv[1]).w4_expand_n16_v1
    op.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int64]*3
    op.restype = ctypes.c_int32
    for experts in (1, 7, 256):
        for n, k in ((1024, 2048), (2048, 512)):
            check(op, experts, n, k)
