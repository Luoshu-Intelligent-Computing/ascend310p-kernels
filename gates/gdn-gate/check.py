# SPDX-License-Identifier: Apache-2.0
"""Check 310P gate fusion, including joined projection views and changed replay inputs."""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch


def reference(b, a, bias, rate):
    b, a = b.contiguous(), a.contiguous()
    return b.sigmoid(), rate * torch.nn.functional.softplus(a.float() + bias)


def sample(n, h, seed):
    torch.manual_seed(310 + n + 100*seed)
    b, a = torch.randn(2, n, h).half() * (16 if seed == 2 else 1)
    bias = torch.randn(h).half()
    rate = -torch.randn(h).exp()
    if seed == 1:
        edge = torch.tensor([-65504., -100., -88., -17., -16.5, -12., -1., -1.e-6,
                             -0., 0., 1.e-6, 1., 19.98, 20., 20.02, 65504.]).half()
        a[:] = edge.repeat(h//16)
        b[:] = -a
        bias.zero_()
    return b, a, bias, rate


def capture(run):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
        run()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        values = run()
    return graph, values, stream


def benchmark(graph):
    for _ in range(10):
        graph.replay()
    torch.npu.synchronize()
    start = perf_counter()
    for _ in range(200):
        graph.replay()
    torch.npu.synchronize()
    return round((perf_counter()-start)*5000, 3)


def compare(actual, expected, cpu=False):
    counts = []
    for x, y in zip(actual, expected, strict=True):
        x = x.cpu()
        if not x.isfinite().all() or x.dtype != y.dtype:
            raise ValueError("unwritten or invalid output")
        bits = torch.int16 if x.dtype == torch.float16 else torch.int32
        counts.append(int((x.view(bits) != y.view(bits)).sum()))
        if cpu:
            if bits == torch.int16:
                torch.testing.assert_close(x, y, rtol=.001, atol=6.e-8)
            else:
                torch.testing.assert_close(x, y, rtol=1.e-5, atol=1.e-35)
    return counts


def measure(lib, n, h, stride):
    packed = torch.full((n, stride), float("nan"), device="npu", dtype=torch.float16)
    b = packed[:, -h:] if stride == h else packed[:, -2*h:-h]
    a = torch.empty_like(b) if stride == h else packed[:, -h:]
    src = [b, a, b.new_empty(h), b.new_empty(h, dtype=torch.float32)]
    dst = [b.new_empty(n, h), b.new_empty(n, h, dtype=torch.float32)]
    call = lib.gdn_gate_v1
    call.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int64]*3
    call.restype = ctypes.c_int32

    def native():
        rc = call(torch.npu.current_stream().npu_stream, *(x.data_ptr() for x in src+dst), n, h, stride)
        if rc:
            raise ValueError((n, h, stride, rc))
        return dst

    def plain():
        return reference(*src)

    differences, cpu = [], []
    for seed in range(4):
        inputs = sample(n, h, seed)
        for x, t in zip(src, inputs, strict=True):
            x.copy_(t)
        if seed == 0:
            base = plain()
            actual = native()
        else:
            graphs[0][0].replay()
            base = graphs[0][1]
        target = [x.cpu() for x in base]
        cpu.append(compare(target, reference(*inputs), True))
        if seed == 0:
            differences.append(compare(actual, target))
            graphs = [capture(plain), capture(native)]
        else:
            for _ in range(2):
                for x in dst:
                    x.fill_(float("nan"))
                graphs[1][0].replay()
                differences.append(compare(dst, target))
    timings = [[], []]
    for i in range(5):
        for j in (i%2, 1-i%2):
            timings[j].append(benchmark(graphs[j][0]))
    print(n, h, stride, sum(map(sum, differences)), sum(map(sum, cpu)), [median(t) for t in timings])
    return dict(n=n, h=h, stride=stride, differences=differences, cpu=cpu, us=timings)


def main():
    import torch_npu

    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("need TASK_QUEUE_ENABLE=0")
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    lib = ctypes.CDLL(sys.argv[1])
    records = []
    for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        for h, stride in ((16, 16), (16, 6176), (32, 32)):
            records.append(measure(lib, n, h, stride))
            Path("gate.json").write_text(json.dumps(records, allow_nan=False))
    if any(sum(row) for r in records for row in r["differences"]):
        raise ValueError("native output differs from original")


if __name__ == "__main__":
    main()
