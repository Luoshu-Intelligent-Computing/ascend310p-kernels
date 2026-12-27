# GDN vector gates

Run at repository root, after building [the two entry points](../../ops/gdn-vector/README.md):

```bash
python3 -B gates/gdn-vector/check_cpu.py
# Free 310P3, CANN 9.2.1 and torch_npu:
src="$PWD"
out=$(mktemp -d)
cd "$out"
TASK_QUEUE_ENABLE=0 ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
  python3 -B "$src/gates/gdn-vector/check.py" "$src/build/gdn-vector/lib/libgdn_vector.so"
```

The CPU-only command exercises the host wrapper against a launch stub:
108 checks of shapes, strides, pointer validity, aliasing and dispatch.
The device command writes `gate.json` outside the checkout.

- T=1/2/3/4/6/8/12/16/24/32 and H=8/16. Test 17 split shapes (exclude
  T*H=16 and 24) and all 20 output shapes with both dense and strided Z.
- For every case compare one eager call and two replays for each of
  three changed inputs against unfused torch_npu bit patterns. Fill
  outputs with NaNs before each correctness replay. Inputs include zero
  heads, large and tiny values and saturated gates.
- Independently compare against an ordered CPU reference. Require exact
  Q/K/V and `rtol=.001, atol=6e-8` for the gated output. Different math
  libraries may round the exponential differently. On 310P3 all 57 eager
  and 342 native graph comparisons were bitwise equal to the unfused
  device path. CPU split was exact. Dense and strided output each differed
  at 12 of 2,654,208 elements, within tolerance (same data for both).
- Median of five samples of 200 graph replays with synchronization per
  sample, including replay overhead, in microseconds:

| T | H | Mode | Original | Fused |
|---:|---:|---|---:|---:|
| 2 | 16 | split | 39.220 | 17.578 |
| 2 | 16 | strided | 35.762 | 20.102 |
| 4 | 8 | split | 39.297 | 17.569 |
| 4 | 8 | dense | 34.130 | 20.146 |
| 32 | 16 | dense | 60.343 | 63.759 |
| 32 | 16 | strided | 63.211 | 63.734 |

Prefer the unfused finish at T=32, H=16. Timings do not measure full models.
