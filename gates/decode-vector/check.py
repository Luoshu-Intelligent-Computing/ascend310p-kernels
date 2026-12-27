# SPDX-License-Identifier: Apache-2.0
"""G0 for HC, experts and QSA using the original FP16 graph boundaries."""
import ctypes
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import torch.nn.functional as F


def inputs(op, n, width, seed):
    torch.manual_seed(310*n + width + seed)

    def rand(*shape):
        return torch.randn(*shape).half()

    if op == "mix":
        x, pre = rand(n, 8192), rand(n, 8192)
        if seed == 2:
            ties = torch.tensor(list(permutations((65504., .0009765625, -65504., .00048828125))))
            x.view(n, 4, 2048)[:, :, :24] = ties.T.half()
            pre.view(n, 4, 2048)[:, :, :24] = 100.
        return [x, pre]
    if op == "low":
        return [rand(n, 256)] + ([rand(n, 4)] if width else [])
    if op == "gate":
        return [rand(n, width*4096), rand(n, width*2048)]
    if op == "rotate":
        qg, k = rand(n, width*4096), rand(n, width*256)
        angle = torch.randn(n, 1, 1, 64)
        if seed == 2:
            qg[:, :256] = 0.
            k[:, ::16] *= 32.
        return [qg, k, rand(256), rand(256), angle.cos().half(), angle.sin().half()]
    if op == "separate":
        return [rand(n, width), rand(n, width)]
    return [rand(n, 2*width)]


def original(op, src):
    x = src[0]
    n = len(x)
    if op == "mix":
        return ((x * src[1].sigmoid()).view(n, 4, -1).mean(1),)
    if op == "low":
        return (F.silu(x/4),) + ((2*(src[1]/4).sigmoid(),) if len(src) == 2 else ())
    if op == "gate":
        return (src[1]*x.view(n, -1, 512)[..., 256:].reshape(n, -1).sigmoid(),)
    if op == "rotate":
        def run(t, gain):
            if t.device.type == "cpu":
                v = t.float()
                y = v.square()
                y = y[..., :128]+y[..., 128:]
                y = y[..., :64]+y[..., 64:]
                while y.shape[-1] > 1:
                    y = y[..., ::2]+y[..., 1::2]
                t = (v * (y/256+1e-6).rsqrt() * gain.float()).half()
            else:
                import torch_npu
                t = torch_npu.npu_rms_norm(t.contiguous(), gain, epsilon=1e-6)[0]
            a, b = t[..., :64].chunk(2, -1)
            prefix = t[..., :64]*src[4] + torch.cat((-b, a), -1)*src[5]
            return torch.cat((prefix, t[..., 64:]), -1)
        return run(x.view(n, -1, 1, 512)[..., :256], src[2]), run(src[1].view(n, -1, 1, 256), src[3])
    gate, up = src if len(src) == 2 else x.chunk(2, -1)
    return ((F.silu(gate) * up).contiguous(),)


def binding(lib, op, n, width, src):
    dims = [n]
    args = list(src)
    if op == "mix":
        fn, shapes = lib.hc_mix_2048_v1, [(n, 2048)]
    elif op == "low":
        fn, shapes = lib.hc_low_256_v1, [x.shape for x in src]
        if len(src) == 1:
            args.append(None)
    elif op == "gate":
        fn, shapes = lib.qsa_gate_256_v1, [src[1].shape]
        dims = [n*8*width]
    elif op == "rotate":
        fn, shapes = lib.qsa_rotate_256_v1, [(n, h, 1, 256) for h in (width*8, width)]
        dims.append(width)
    else:
        fn, shapes = lib.silu_mul_310p_v1, [(n, width)]
        if len(src) == 1:
            args = list(src[0].chunk(2, -1))
        dims += [width, src[0].stride(0)]
    dst = [src[0].new_empty(s) for s in shapes]
    args += dst
    if op == "low" and not width:
        args.append(None)
    fn.argtypes = [ctypes.c_void_p]*(1+len(args)) + [ctypes.c_int64]*len(dims)
    fn.restype = ctypes.c_int32

    def native():
        code = fn(torch.npu.current_stream().npu_stream,
                  *(t.data_ptr() if t is not None else None for t in args), *dims)
        if code:
            raise ValueError((op, n, width, code))
        return dst

    return native, dst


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


def compare(actual, expected):
    counts = []
    for a, b in zip(actual, expected, strict=True):
        v = a.cpu()
        if not v.isfinite().all():
            raise ValueError("unwritten or non-finite output")
        counts.append(int((v.view(torch.int16) != b.view(torch.int16)).sum()))
    return counts


def measure(lib, op, n, width):
    src = [v.npu() for v in inputs(op, n, width, 0)]
    native, dst = binding(lib, op, n, width, src)

    def plain():
        return original(op, src)

    differences, cpu, activations = [], [], []
    for seed in range(4):
        host = inputs(op, n, width, seed)
        if seed == 0:
            base = plain()
            actual = native()
        else:
            for x, t in zip(src, host, strict=True):
                x.copy_(t)
            graphs[0][0].replay()
            base = graphs[0][1]
        target = [x.cpu() for x in base]
        ref = original(op, host)
        cpu.append(compare(target, ref))
        if op == "mix":
            # Avoid a relative bound after cancellation. Check sigmoid within
            # one FP16 rounding step and all downstream arithmetic exactly.
            gain = src[1].sigmoid().cpu()
            host_gain = host[1].sigmoid()
            torch.testing.assert_close(gain, host_gain, rtol=.001, atol=6e-8)
            a, b, c, d = (host[0] * gain).view(n, 4, -1).float().unbind(1)
            activation_diff = compare([gain], [host_gain])[0]
            delta = float((target[0].float() - ref[0].float()).abs().max())
            activations.append([activation_diff, delta])
            ref = (((a+b+c+d)/4).half(),)
            if any(compare(target, ref)):
                raise ValueError("ordered CPU mix mismatch after device sigmoid")
        for x, y in zip(target, ref, strict=True):
            torch.testing.assert_close(x, y, rtol=.002, atol=2.e-6)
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
    print(n, width, op, sum(map(sum, differences)), sum(map(sum, cpu)), [median(t) for t in timings], flush=True)
    return dict(n=n, width=width, op=op, differences=differences, cpu=cpu,
                activations=activations, us=timings)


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
        cases = [("mix", n, 2048), ("low", n, 0), ("low", n, 4), ("separate", n, 512),
                 ("packed", n, 256), ("packed", 8*n, 256), ("packed", 8*n, 512)]
        cases += [(op, n, h) for op in ("rotate", "gate") for h in (1, 2)]
        for case in cases:
            records.append(measure(lib, *case))
        Path("gate.json").write_text(json.dumps(records, allow_nan=False))
    if any(sum(row) for r in records for row in r["differences"]):
        raise ValueError("native output differs from original")


if __name__ == "__main__":
    main()
