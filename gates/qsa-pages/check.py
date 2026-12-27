# SPDX-License-Identifier: Apache-2.0
"""Check fused QSA block lookup, tail validity and per-head rescaling on 310P."""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch


def reference(cache, scale, table, groups, positions):
    complete = (positions + 1) // 4
    lanes = torch.arange(4, device=cache.device, dtype=torch.int32)
    rows = (groups[:, :, None]*4 + lanes).flatten(1)
    tail = complete[:, None]*4 + lanes[:-1]
    valid = torch.cat((rows < complete[:, None]*4, tail <= positions[:, None]), 1)
    idx = torch.cat((rows, tail), 1).masked_fill(~valid, 0)
    logical = idx.masked_fill(~valid, 0).flatten()
    page = table.index_select(0, (logical // 16).long())
    physical = (page*16 + logical%16).long()
    values = cache.flatten(0, 1).index_select(0, physical)
    if scale is not None:
        values = (values.float() * scale.flatten(0, 1).index_select(0, physical)).half()
    values = values.reshape(*valid.shape, *cache.shape[2:])
    return values.masked_fill(~valid[..., None, None, None], 0), valid


def sample(n, h, blocks, quant):
    torch.manual_seed(310 + n + h)
    shape = (blocks, 16, 2, h, 256)
    if quant:
        kv = torch.randint(-128, 128, shape, dtype=torch.int8)
        scale = torch.rand(*shape[:-1], 1) + .001
    else:
        kv = torch.randn(*shape).half()
        scale = None
    return kv, scale


def request(n, blocks, seed):
    size = 16*blocks
    start = [size-n, 0, 2045, 2047, size-11, size-n-1][seed]
    positions = torch.arange(n, dtype=torch.int32) + start
    table = torch.randperm(blocks, dtype=torch.int32)
    groups = []
    for last in positions:
        count = (int(last)+1)//4
        if count <= 512:
            pick = torch.arange(512)
        else:
            # Force the last completed group to exercise page 256.
            pick = torch.cat((torch.randperm(count-1)[:511], torch.tensor([count-1]))).sort().values
        groups.append(pick)
    return table, torch.stack(groups).int(), positions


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
    for _ in range(40):
        graph.replay()
    torch.npu.synchronize()
    return round((perf_counter()-start)*25000, 3)


def measure(call, n, h, blocks, quant):
    host = sample(n, h, blocks, quant)
    initial = [*host, *request(n, blocks, 0)]
    src = [x.npu() if x is not None else None for x in initial]
    values = torch.empty(n*2051*512*h+32, device="npu", dtype=torch.float16)
    mask = torch.empty(n*2080+64, device="npu", dtype=torch.uint8)
    out = values[16:-16].view(n, 2051, 2, h, 256)
    valid = mask[32:-32].view(n, 2080)

    def native():
        rc = call(torch.npu.current_stream().npu_stream,
                  *(x.data_ptr() if x is not None else None for x in src+[out, valid]), n, h, blocks)
        if rc:
            raise ValueError((n, h, blocks, rc))
        return out, valid

    def plain():
        return reference(*src)

    def run(eager):
        values.fill_(float("nan"))
        mask.fill_(253)
        if eager:
            native()
        else:
            graphs[1][0].replay()
        v, m = values.cpu(), mask.cpu()
        if not (v[:16].isnan().all() and v[-16:].isnan().all()
                and (m[:32] == 253).all() and (m[-32:] == 253).all()):
            raise ValueError("overwritten guards")
        flags = m[32:-32].view_as(valid)
        if flags[:, 2051:].any():
            raise ValueError("mask padding not cleared")
        return v[16:-16].view_as(out), flags[:, :2051]

    def compare(target, actual):
        a, b = target
        x, y = actual
        return [int((a.view(torch.int16) != x.view(torch.int16)).sum()), int((b.byte() != y).sum())]

    differences, cpu = [], []
    for seed in range(6):
        if seed == 0:
            meta = initial[2:]
            base = plain()
        else:
            meta = request(n, blocks, seed)
            for tensor, replacement in zip(src[2:], meta, strict=True):
                tensor.copy_(replacement)
            graphs[0][0].replay()
            base = graphs[0][1]
        target = [v.cpu() for v in base]
        cpu.append(compare(reference(*host, *meta), target))
        differences.append(compare(target, run(seed == 0)))
        if seed == 0:
            graphs = [capture(plain), capture(native)]
    if sum(map(sum, differences+cpu)):
        raise ValueError((n, h, blocks, quant, differences, cpu))

    timings = [[], []]
    for i in range(5):
        for j in (i%2, 1-i%2):
            timings[j].append(benchmark(graphs[j][0]))

    # Malformed metadata must never index outside the supplied page pool.
    for tensor, bad in zip(src[2:], (-1, 2**31-1, -1), strict=True):
        old = tensor.clone()
        tensor.fill_(bad)
        if tensor is src[3]:
            src[4].fill_(2047)  # no valid tail to rescue a rejected group
        if any(x.any() for x in run(False)):
            raise ValueError("malformed metadata was not masked")
        tensor.copy_(old)
    print(n, h, blocks, quant, [median(t) for t in timings], flush=True)
    return dict(n=n, h=h, blocks=blocks, quant=quant, differences=differences, cpu=cpu,
                invalid=3, us=timings)


def main():
    import torch_npu

    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("need TASK_QUEUE_ENABLE=0")
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    call = ctypes.CDLL(sys.argv[1]).qsa_pages_256_v1
    call.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int64]*3
    call.restype = ctypes.c_int32
    rows = []
    for blocks, n in ((257, 4), (257, 2), (256, 1), (129, 3), (129, 1)):
        for h in (1, 2):
            for quant in (False, True):
                rows.append(measure(call, n, h, blocks, quant))
                Path("gate.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
