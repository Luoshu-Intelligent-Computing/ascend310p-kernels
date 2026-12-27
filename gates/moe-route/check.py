# SPDX-License-Identifier: Apache-2.0
"""Verify stable grouping against 310P decode and an independent CPU sorter."""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch


def sample(n, seed):
    torch.manual_seed(n + 310*seed)
    ids = torch.rand(n, 256).topk(8).indices.int()
    if seed == 1:
        ids[:] = torch.tensor([255, 0, 128, 127, 32, 64, 224, 1])
    if seed == 2:
        ids = torch.arange(n*8, dtype=torch.int32).reshape(n, 8).flip(0)
    if seed == 3 and n > 1:
        ids = torch.randint(8, (n, 8), dtype=torch.int32)
    return ids


def cpu(ids):
    flat = ids.flatten()
    ends = flat.bincount(minlength=256).cumsum(0)
    order = torch.argsort(flat, stable=True)
    return ends, (order//8).int(), order.argsort().int()


def original(ids, experts):
    flat = ids.flatten()
    ends = (experts[:, None] >= flat).int().sum(-1, dtype=torch.int32)
    if len(ids) == 1:
        return ends.long(), None, ends.index_select(0, flat) - 1
    key = flat * flat.numel() + torch.arange(flat.numel(), device=ids.device, dtype=torch.int32)
    order = key.float().argsort().int()
    return ends.long(), order // 8, order.float().argsort().int()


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


def measure(call, n):
    ids = sample(n, 0).npu()
    experts = torch.arange(256, dtype=torch.int32).npu()
    dst = (ids.new_empty(256, dtype=torch.int64), ids.new_empty(n*8), ids.new_empty(n*8))

    def native():
        rc = call(torch.npu.current_stream().npu_stream, ids.data_ptr(), *(x.data_ptr() for x in dst), n)
        if rc:
            raise ValueError((n, rc))
        return dst

    def plain():
        return original(ids, experts)

    checks = []
    for seed in range(6):
        host = sample(n, seed)
        ids.copy_(host)
        if seed == 0:
            base = plain()
            native()
        else:
            for t in dst:
                t.fill_(-5)
            graphs[0][0].replay()
            graphs[1][0].replay()
            base = graphs[0][1]
        expected = cpu(host)
        for j, (x, ref, y) in enumerate(zip(dst, base, expected, strict=True)):
            if not torch.equal(x.cpu(), y) or (ref is not None and not torch.equal(ref.cpu(), y)):
                raise ValueError((n, seed, j))
        checks.append(seed)
        if seed == 0:
            graphs = [capture(plain), capture(native)]
    timings = [[], []]
    for i in range(5):
        for j in (i%2, 1-i%2):
            timings[j].append(benchmark(graphs[j][0]))
    for invalid in (-1, 256, 2**31-1):
        ids.fill_(invalid)
        graphs[1][0].replay()
        ends, rows, inverse = (x.cpu() for x in dst)
        if not ((ends == n*8).all() and (rows == torch.arange(n*8)//8).all() and (inverse == -1).all()):
            raise ValueError((n, "invalid ID not rejected"))
    print(n, [median(t) for t in timings], flush=True)
    return dict(n=n, seeds=checks, invalid=3, us=timings)


def main():
    import torch_npu

    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("need TASK_QUEUE_ENABLE=0")
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    call = ctypes.CDLL(sys.argv[1]).moe_route_256_v1
    call.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int64]
    call.restype = ctypes.c_int32
    rows = []
    for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        rows.append(measure(call, n))
        Path("gate.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
