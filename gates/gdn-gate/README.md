# GDN beta and decay checks

```bash
python3 -B gates/gdn-gate/check_cpu.py
src=$PWD
cd "$(mktemp -d)"
TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0 \
  python3 -Bu "$src/gates/gdn-gate/check.py" "$src/build/gdn-gate/lib/libgdn_gate.so"
```

The [operator](../../ops/gdn-gate/) needs CANN only for the second command.
The host stub exercises 286 ABI cases. The hardware test writes `gate.json`
in the working directory. It checks T=1/2/3/4/6/8/12/16/24/32 for dense
16 and 32 heads, and for 16 heads with a 6176-element stride. Compare one
eager output and six graph replays per shape with the unfused NPU graph.
Replay changes B, A, bias and rate in place and poisons the outputs with
NaN before each run. Include half extrema and the softplus boundary.

310P3, CANN 9.2.1: all 210 output pairs were bitwise equal on device.
Against an independent CPU calculation, beta was exact and 7009 of 27,648
FP32 decay values differed within tolerance. CPU acceptance is
`rtol=.001, atol=6e-8` for beta and `rtol=1e-5, atol=1e-35` for decay.

Median microseconds over five alternating samples per graph, 200 replays
and one final synchronization per sample. Includes graph launch overhead.

| T | H | Row stride | Original | Fused |
|---:|---:|---:|---:|---:|
| 2 | 32 | 32 | 20.142 | 17.547 |
| 4 | 16 | 6176 | 22.755 | 17.538 |
| 32 | 16 | 6176 | 25.526 | 20.265 |

These isolated timings do not include the rest of the recurrent update or model.
