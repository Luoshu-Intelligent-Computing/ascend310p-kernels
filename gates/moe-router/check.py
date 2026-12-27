# SPDX-License-Identifier: Apache-2.0
"""Exercise FP32 router logits on 310P; the baseline is FP32 F.linear."""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import torch.nn.functional as F


def pack(w):
    return w.reshape(16, 16, 128, 16).transpose(1, 2).contiguous()


def measure(call, n):
    x = torch.zeros(n, 2048, dtype=torch.float16, device="npu")
    weight = (torch.randn(256, 2048) * 0.02).bfloat16().half()
    dense, packed = weight.float().npu(), pack(weight).npu()
    dst = x.new_empty(n, 256, dtype=torch.float32)

    def project():
        rc = call(torch.npu.current_stream().npu_stream, x.data_ptr(), packed.data_ptr(), dst.data_ptr(), n)
        if rc:
            raise ValueError((n, rc))
        return dst

    def reference():
        return F.linear(x.float(), dense)

    def capture(run):
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            run()
            run()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = run()
        return graph, output, stream

    trials = []
    for i in range(8):
        if i < 2:
            host = torch.zeros(n, 2048).half()
            host[torch.arange(n), (torch.arange(n)*257 + i*2047) % 2048] = 1
        else:
            host = torch.randn(n, 2048).half()
        x.copy_(host)
        dst.fill_(float("nan"))
        if i == 0:
            ref = reference()
            project()
        else:
            first[0].replay()
            second[0].replay()
            ref = first[1]
        actual, old = dst.cpu(), ref.cpu()
        cpu = F.linear(host.float(), weight.float())
        torch.testing.assert_close(actual, cpu, rtol=0, atol=0 if i < 2 else 2e-5)
        changed = int((actual.view(torch.int32) != old.view(torch.int32)).sum())
        trials.append(dict(mismatches=changed, max_abs=float((actual-old).abs().max()),
                           cpu_abs=float((actual-cpu).abs().max())))
        if i == 0:
            first, second = capture(reference), capture(project)
    us = [[], []]
    for j in range(5):
        for k in (j % 2, 1 - j % 2):
            graph = (first, second)[k][0]
            for _ in range(10):
                graph.replay()
            torch.npu.synchronize()
            begin = perf_counter()
            for _ in range(200):
                graph.replay()
            torch.npu.synchronize()
            us[k].append(round((perf_counter()-begin)*5000, 3))
    print(n, [median(t) for t in us], sum(r["mismatches"] for r in trials),
          max(r["max_abs"] for r in trials), flush=True)
    return dict(n=n, us=us, trials=trials)


if __name__ == "__main__":
    import torch_npu

    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("set TASK_QUEUE_ENABLE=0")
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(310)
    launch = ctypes.CDLL(sys.argv[1]).moe_router_256_v1
    launch.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int64]
    launch.restype = ctypes.c_int32
    with torch.inference_mode():
        data = []
        for size in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
            data.append(measure(launch, size))
            Path("gate.json").write_text(json.dumps(data, allow_nan=False))
        if any(t["mismatches"] for r in data for t in r["trials"]):
            raise ValueError("FP32 device reference not reproduced")
