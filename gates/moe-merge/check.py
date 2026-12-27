# SPDX-License-Identifier: Apache-2.0
"""Compare eager and captured indexed Top8 against CPU and NPU references."""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import torch_npu


def sample(n, indexed, seed):
    torch.manual_seed(179 + seed + n)
    x, shared = (torch.randn(rows, 2048).half() for rows in (n * 8, n))
    weights = torch.rand(n, 8).softmax(-1)
    ids = torch.randperm(n * 8).int() if indexed else None
    if indexed and seed == 2:
        ids[1::2] = ids[::2]
    gate = torch.rand(n, 1).half()
    return x, ids, weights, shared, gate


def cpu_reference(x, ids, weights, shared, gate):
    total = torch.zeros_like(shared, dtype=torch.float32)
    if ids is None:
        ids = torch.arange(x.size(0))
    for j in range(8):
        total += x.index_select(0, ids[j::8]).float() * weights[:, j:j+1]
    return total + shared.float() * gate.float()


def npu_reference(x, ids, weights, shared, gate):
    rows = x.float()
    if ids is not None:
        rows = rows.index_select(0, ids)
    total = (rows.view(len(shared), 8, -1) * weights.unsqueeze(-1)).sum(1)
    return total + shared.float() * gate.float()


def capture(fn):
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        fn()
        fn()
    s.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=s):
        value = fn()
    return graph, value, s


def replay_us(graph):
    for _ in range(10):
        graph.replay()
    torch.npu.synchronize()
    t = perf_counter()
    for _ in range(200):
        graph.replay()
    torch.npu.synchronize()
    return round((perf_counter() - t) * 5000, 3)


def measure(call, n, indexed):
    cpu = sample(n, indexed, 0)
    args = [x.npu() if x is not None else None for x in cpu]
    out = torch.empty(n, 2048, device="npu", dtype=torch.float32)

    def launch():
        stream = torch.npu.current_stream()
        rc = call(stream.npu_stream, *(x.data_ptr() if x is not None else None for x in args), out.data_ptr(), n)
        if rc:
            raise ValueError(f"unexpected launch result {rc}")
        return out

    def verify(t, ref):
        actual = t.cpu()
        diff = int((actual.view(torch.int32) != ref.view(torch.int32)).sum())
        if diff:
            raise ValueError(f"{n=} {indexed=} {diff=} max abs {(actual-ref).abs().max().item()}")

    verify(launch(), cpu_reference(*cpu))
    graph, _, s = capture(launch)
    baseline, normal, ref_stream = capture(lambda: npu_reference(*args))
    for seed in (1, 2, 3):
        cpu = sample(n, indexed, seed)
        for old, new in zip(args, cpu, strict=True):
            if old is not None:
                old.copy_(new)
        ref = cpu_reference(*cpu)
        baseline.replay()
        verify(normal, ref)
        for _ in range(2):
            out.fill_(float("nan"))
            graph.replay()
            verify(out, ref)
    a, b = [], []
    for i in range(5):
        for g, times in ((graph, b), (baseline, a)) if i % 2 else ((baseline, a), (graph, b)):
            times.append(replay_us(g))
    if indexed:
        for invalid in (-1, 8*n):
            ids = cpu[1].clone()
            ids[1] = invalid
            args[1].copy_(ids)
            graph.replay()
            actual = out.cpu()
            if not actual[0].isnan().all() or not torch.equal(actual[1:], ref[1:]):
                raise ValueError(f"invalid row handling: {n=} {invalid=}")
    print(n, indexed, "median us", median(a), median(b), flush=True)
    return dict(n=n, indexed=indexed, reference_us=a, fused_us=b, exact_replays=6,
                invalid=2 if indexed else 0)


def main():
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("run with TASK_QUEUE_ENABLE=0")
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    op = ctypes.CDLL(sys.argv[1]).moe_merge_2048_v1
    op.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int64]
    op.restype = ctypes.c_int32
    rows = []
    for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        for indexed in (True, False):
            rows.append(measure(op, n, indexed))
    Path("gate.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
