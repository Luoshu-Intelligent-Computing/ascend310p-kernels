# SPDX-License-Identifier: Apache-2.0
"""Compare both HC outputs against the torch and ordered CPU paths."""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch


def reference(x, gamma, update, gate, *, cpu=False):
    if update is not None:
        x = x + (gate.unsqueeze(-1) * update.unsqueeze(1)).flatten(1)
    v = x.view(len(x), 4, 2048).float()
    if cpu:
        squares = v.square().unflatten(-1, (32, 64))
        total = sum(squares.unbind(-2))
        while total.size(-1) > 1:
            total = total[..., ::2] + total[..., 1::2]
        avg = total / 2048
    else:
        avg = v.square().mean(-1, keepdim=True)
    gain = 1 + gamma.float().view(4, 2048)
    return x, (v * (avg + 1e-6).rsqrt() * gain).half().flatten(1)


def sample(n, inject, seed):
    torch.manual_seed(2048 + seed*100 + n)
    x = torch.randn(n, 8192).half()
    gamma = torch.randn(8192).half()
    update, gate = None, None
    if inject:
        update = torch.randn(n, 2048).half()
        gate = (2*torch.rand(n, 4)).half()
    if seed == 1:
        x[0, :2048] = 0.
        if inject:
            gate[0, 0] = 0.
    if seed == 2:
        x[:, ::16] *= 32
        gamma[:1024] = -1
    return x, gamma, update, gate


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


def compare(actual, target, *, name):
    result = []
    for index, (x, ref) in enumerate(zip(actual, target, strict=True)):
        y = x.cpu()
        if not y.isfinite().all():
            raise ValueError(f"non-finite {name=} {index=}")
        absolute = (y.float() - ref.float()).abs()
        diff = int((y.view(torch.int16) != ref.view(torch.int16)).sum())
        if diff:
            print(name, index, "different", diff, "max", float(absolute.max()), flush=True)
        result.append(diff)
    return result


def benchmark(graph):
    for _ in range(10):
        graph.replay()
    torch.npu.synchronize()
    start = perf_counter()
    for _ in range(200):
        graph.replay()
    torch.npu.synchronize()
    return round((perf_counter()-start)*5000, 3)


def measure(call, n, inject):
    sample0 = sample(n, inject, 0)
    args = [t.npu() if t is not None else None for t in sample0]
    residual = torch.empty_like(args[0]) if inject else None
    normalized = torch.empty_like(args[0])

    def native():
        operands = (*args, residual, normalized)
        status = call(torch.npu.current_stream().npu_stream,
                      *(t.data_ptr() if t is not None else None for t in operands), n)
        if status:
            raise ValueError(f"launch returned {status}")
        return (residual if inject else args[0]), normalized

    original = lambda: reference(*args)
    expected = reference(*sample0, cpu=True)
    differences = [compare(native(), expected, name="eager")]
    graphs = [capture(original), capture(native)]
    for seed in (1, 2, 3, 4):
        inputs = sample(n, inject, seed)
        for src, dst in zip(inputs, args, strict=True):
            if src is not None:
                dst.copy_(src)
        expected = reference(*inputs, cpu=True)
        graphs[0][0].replay()
        if any(compare(graphs[0][1], expected, name="CPU oracle")):
            raise ValueError("torch_npu baseline differs from CPU")
        for _ in range(2):
            normalized.fill_(float("nan"))
            if inject:
                residual.fill_(float("nan"))
            graphs[1][0].replay()
            differences.append(compare(graphs[1][1], expected, name="replay"))
    timings = [[], []]
    for i in range(5):
        for j in (i%2, 1-i%2):
            timings[j].append(benchmark(graphs[j][0]))
    row = dict(n=n, inject=inject, differences=differences, us=timings)
    print(n, inject, [median(t) for t in timings], flush=True)
    return row


def main():
    import torch_npu

    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("need TASK_QUEUE_ENABLE=0")
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    fn = ctypes.CDLL(sys.argv[1]).hc_norm_2048_v1
    fn.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int64]
    fn.restype = ctypes.c_int32
    records = []
    for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        for inject in (False, True):
            records.append(measure(fn, n, inject))
            Path("gate.json").write_text(json.dumps(records, allow_nan=False))
    if any(sum(pair) for r in records for pair in r["differences"]):
        raise ValueError("not bitwise equal")


if __name__ == "__main__":
    main()
