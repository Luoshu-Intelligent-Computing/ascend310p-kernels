# QSA page lookup checks

```bash
python3 -B gates/qsa-pages/check_cpu.py
src=$PWD
cd "$(mktemp -d)"
TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0 \
  python3 -Bu "$src/gates/qsa-pages/check.py" "$src/build/qsa-pages/lib/libqsa_pages.so"
```

The host stub checks 178 calls without CANN. The device check writes
`gate.json` outside the tree. See [build and ABI](../../ops/qsa-pages/).

On 310P3 with CANN 9.2.1, 20 shapes each passed one eager and five
changed-input replays. Compare the exact FP16 bit patterns and mask bytes
against unfused NPU and CPU lookup. Permute pages, vary selected groups,
cross row 2048 and visit the last page. Check output guards and padding.
Three additional replays per shape reject out-of-bounds page IDs, group
IDs or positions without reading outside the pool.

Microseconds per replay including launch and amortized synchronization,
median of five alternating 40-replay windows. These timings cover group
expansion through lookup and dequantization, **not** selection or attention.

| Pages | T | H | KV | Original | Fused |
|---:|---:|---:|---|---:|---:|
| 257 | 4 | 1 | FP16 | 467.513 | 54.335 |
| 257 | 4 | 1 | INT8 | 904.523 | 179.691 |
| 257 | 2 | 2 | FP16 | 448.956 | 40.684 |
| 257 | 2 | 2 | INT8 | 852.620 | 146.973 |

This gate does not cover the full Python binding. Validate its five-dimensional
NCDHW allocations separately before using the operator in a model.
