# Projection checks

```bash
python3 -B gates/moe-router/check_cpu.py
src=$PWD
cd "$(mktemp -d)"
TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0 \
  python3 -Bu "$src/gates/moe-router/check.py" "$src/build/moe-router/lib/libmoe_router.so"
```

The first command compiles the real host launcher against a stub
and checks 45 ABI cases. The second needs the
[device build](../../ops/moe-router/), torch_npu and an idle device.
It writes `gate.json` in the temporary directory. Require a zero
exit and zero FP32 bit differences from device linear, including after
changing input. CPU FP32 is a separate reference with absolute tolerance
2e-5 on random data and zero on single-coordinate probes.

310P3, CANN 9.2.1: one eager and seven replay checks for each of
T=1,2,3,4,6,8,12,16,24,32 passed. Median microseconds per replay over
five alternating windows of 200 replays, including launch and amortized
synchronization, excluding weight packing, softmax and Top8:

| Rows | Cast and FP32 linear | Packed projection |
|---:|---:|---:|
| 1 | 57.594 | 21.068 |
| 2 | 57.484 | 21.055 |
| 4 | 57.973 | 21.105 |
| 32 | 59.446 | 31.276 |
