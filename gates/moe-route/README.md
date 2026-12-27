# Stable Top8 plan checks

```bash
python3 -B gates/moe-route/check_cpu.py
src=$PWD
cd "$(mktemp -d)"
TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0 \
  python3 -Bu "$src/gates/moe-route/check.py" "$src/build/moe-route/lib/libmoe_route.so"
```

The CPU-only command compiles [the same grouping pass](../../ops/moe-route/group.h)
over host arrays and a stubbed launcher. It compares 2048 plans against
stable sorting and checks 224 ABI calls. The [NPU build](../../ops/moe-route/)
is needed only for the second command, which writes `gate.json` outside the tree.

On 310P3, CANN 9.2.1, all ten shapes matched stable CPU sorting and
unfused torch_npu grouping: one eager execution and five graph replays
per shape. Include repeated selections, empty experts, both ends of
the ID range and changed IDs on replay. Three invalid-ID replays per
shape check the rejection sentinel and valid grouped-matmul bounds.

Median microseconds per graph replay including launch and amortized
synchronization, five alternating windows of 200 replays. No expert
projection, Top8 selection or weighted merge is included here.

| Tokens | Original | Grouped |
|---:|---:|---:|
| 1 | 70.269 | 20.208 |
| 4 | 144.594 | 20.116 |
| 8 | 153.842 | 22.874 |
| 32 | 212.696 | 28.893 |
