# SPDX-License-Identifier: Apache-2.0
"""Compare 310P split/L2 and RMS/gate against the unfused graph and ordered CPU."""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch


def reference(src, h, cpu=False):
    def normalize(x, rms):
        v = x.float()
        s = v.square()
        if cpu:
            s = s[..., :64] + s[..., 64:]
            while s.shape[-1] > 1:
                s = s[..., ::2] + s[..., 1::2]
            if rms:
                s = s / 128
        else:
            s = s.mean(-1, keepdim=True) if rms else s.sum(-1, keepdim=True)
        return (v * (s + 1e-6).rsqrt()).half()

    if len(src) == 1:
        q, k, v = (x.reshape(len(src[0]), -1, 128).contiguous()
                   for x in src[0].split((128*h, 128*h, 256*h), dim=-1))
        return normalize(q, False), normalize(k, False), v
    core, z, gamma = src
    y = normalize(core.reshape(-1, 128), True)
    return ((gamma * y * z.reshape(-1, 128).float().sigmoid()).half().reshape_as(z),)


def sample(n, h, mode, seed, npu=False):
    torch.manual_seed(310 + n + 100*seed)
    x = torch.randn(n, 512*h).half()
    if seed == 1:
        x[:, :128] = 0.
        x[:, 128*h:128*h+128] = 0.
    if seed == 2:
        x[:, ::16] *= 64
        x[:, 1::16] *= .001
    if mode == "split":
        return [x.npu() if npu else x]
    z = torch.randn(n, 256*h).half()
    if seed == 1:
        z[:, :4] = torch.tensor([0., -6., 100., -100.]).half()
    gamma = torch.randn(128).half()
    core = x[:, :256*h].contiguous()
    if npu:
        core, z, gamma = core.npu(), z.npu(), gamma.npu()
        if mode == "strided":
            z = torch.cat((x.npu(), z), dim=-1)[:, 512*h:]
    return [core, z, gamma]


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


def compare(actual, expected, mode, cpu):
    errors = []
    for x, y in zip(actual, expected, strict=True):
        x = x.cpu()
        if not x.isfinite().all():
            raise ValueError("unwritten or non-finite output")
        errors.append(int((x.view(torch.int16) != y.view(torch.int16)).sum()))
        # CPU libm and the device Exp need not agree at the last bit.
        if cpu and mode != "split":
            torch.testing.assert_close(x, y, rtol=.001, atol=6.e-8)
        elif cpu and errors[-1]:
            raise ValueError("ordered CPU split mismatch")
    return errors


def measure(lib, n, h, mode):
    src = sample(n, h, mode, 0, True)
    if mode == "split":
        call = lib.gdn_prepare_128_v1
        dst = [src[0].new_empty(n, k, 128) for k in (h, h, 2*h)]
        dims = [n, h]
    else:
        call = lib.gdn_finish_128_v1
        dst = [src[0].new_empty(n, 256*h)]
        dims = [n, h, src[1].stride(0)]
    call.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int64]*len(dims)
    call.restype = ctypes.c_int32

    def native():
        code = call(torch.npu.current_stream().npu_stream, *(v.data_ptr() for v in src+dst), *dims)
        if code:
            raise ValueError((mode, n, h, code))
        return dst

    def plain():
        return reference(src, h)

    differences, cpu = [], []
    for seed in range(4):
        inputs = sample(n, h, mode, seed)
        if seed == 0:
            base = plain()
            actual = native()
        else:
            for x, t in zip(src, inputs, strict=True):
                x.copy_(t)
            graphs[0][0].replay()
            base = graphs[0][1]
        target = [x.cpu() for x in base]
        cpu.append(compare(target, reference(inputs, h, True), mode, True))
        if seed == 0:
            differences.append(compare(actual, target, mode, False))
            graphs = [capture(plain), capture(native)]
        else:
            for _ in range(2):
                for x in dst:
                    x.fill_(float("nan"))
                graphs[1][0].replay()
                differences.append(compare(dst, target, mode, False))
    timings = [[], []]
    for i in range(5):
        for j in (i%2, 1-i%2):
            timings[j].append(benchmark(graphs[j][0]))
    print(n, h, mode, sum(map(sum, differences)), sum(map(sum, cpu)), [median(t) for t in timings], flush=True)
    return dict(n=n, h=h, mode=mode, differences=differences, cpu=cpu, us=timings)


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
        for h in (8, 16):
            for mode in ("split", "dense", "strided"):
                if mode == "split" and n*h in (16, 24):
                    continue
                records.append(measure(lib, n, h, mode))
                Path("gate.json").write_text(json.dumps(records, allow_nan=False))
    if any(sum(row) for r in records for row in r["differences"]):
        raise ValueError("native output differs from original")


if __name__ == "__main__":
    main()
