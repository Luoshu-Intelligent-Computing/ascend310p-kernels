# SPDX-License-Identifier: Apache-2.0
"""Numerical and replay gates for explicit per-token activation scales."""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import torch_npu


def launch(x, dst):
    rc = call(torch.npu.current_stream().npu_stream, x.data_ptr(), dst.data_ptr(), *x.shape)
    if rc:
        raise ValueError((x.shape, rc))
    return dst[:len(x)]


def reference(x):
    return x.float().abs().amax(-1)/127.


def check(dst, expected):
    n = len(expected)
    host = dst.cpu()
    if (not torch.equal(host[:n].view(torch.int32), expected.cpu().view(torch.int32))
            or host[n:-8].view(torch.int32).count_nonzero() or not (host[-8:] == -1).all()):
        raise ValueError((n, host[:8], expected.cpu()[:8]))


def capture(fn):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        fn()
        fn()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        result = fn()
    return graph, result, stream


def measure(n, width):
    x = torch.zeros((n, width), dtype=torch.float16, device="npu")
    dst = torch.full(((n+7)//8*8+8,), -1., device="npu")
    launch(x, dst)
    check(dst, reference(x))
    original = capture(lambda: reference(x))
    fused = capture(lambda: launch(x, dst))
    for i in range(5):
        rows = torch.randn(n, width).half()
        rows[torch.arange(n), (torch.arange(n)*37+i*83) % width] = -10-i
        if i == 0:
            rows.zero_()
            rows[:, -1] = -65504.
            rows[::2, -1] = 2**-24
        elif i >= 2:
            rows = torch.randn(n, width).half()
        x.copy_(rows)
        dst.fill_(-1)
        original[0].replay()
        fused[0].replay()
        check(dst, original[1])
        check(dst, reference(rows))
    times = [[], []]
    if n in (1, 2, 4, 8, 16, 32, 64, 256):
        for j in range(5):
            for k in (j%2, 1-j%2):
                g = (original, fused)[k][0]
                for _ in range(10):
                    g.replay()
                torch.npu.synchronize()
                start = perf_counter()
                for _ in range(200):
                    g.replay()
                torch.npu.synchronize()
                times[k].append(round(5000*(perf_counter()-start), 3))
        print(n, width, [median(t) for t in times], flush=True)
    return dict(n=n, width=width, replays=5, us=times)


def sweep():
    dst = torch.empty(264, device="npu")
    for values in torch.arange(0x7c00, dtype=torch.int16).view(torch.float16).split(256):
        x = torch.zeros(256, 256, dtype=torch.float16)
        x[torch.arange(256), torch.arange(255, -1, -1)] = -values
        dst.fill_(-1)
        launch(x.npu(), dst)
        check(dst, reference(x))
    return 0x7c00


if __name__ == "__main__":
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("set TASK_QUEUE_ENABLE=0")
    torch.manual_seed(310)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    call = ctypes.CDLL(sys.argv[1]).w8_scale_v1
    call.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int64]*2
    call.restype = ctypes.c_int32
    with torch.inference_mode():
        report = dict(magnitudes=sweep(), cases=[])
        for width in (256, 512, 2048, 4096):
            for n in (1, 2, 3, 4, 6, 7, 8, 9, 12, 16, 24, 32, 48, 64, 96, 128, 192, 255, 256):
                report["cases"].append(measure(n, width))
                Path("gate.json").write_text(json.dumps(report, allow_nan=False))
