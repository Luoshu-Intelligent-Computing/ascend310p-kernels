# Four-stream HC gates

From the repository root:

```bash
python3 -B gates/hc-norm/check_cpu.py
# After building ops/hc-norm, on a free 310P3 inside the CANN environment:
src="$PWD"
out=$(mktemp -d)
cd "$out"
TASK_QUEUE_ENABLE=0 ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
  python3 -B "$src/gates/hc-norm/check.py" "$src/build/hc-norm/lib/libhc_norm.so"
```

- CPU: compile the real host wrapper against a launch stub. Check 65 argument,
  mode, alignment and overlap cases including touching, non-overlapping buffers.
- Device: compare an eager call and four changed inputs replayed twice per
  graph against the ordered CPU reference. Check the original torch_npu
  graph too. Fill output buffers with NaNs between checks. Reject any
  non-finite result or FP16 bit mismatch. One mode has no residual output.
- Exercise T=1/2/3/4/6/8/12/16/24/32 both with and without injection.
  Cases include a zero stream, zero gate, gamma=-1 and large channels.
  Keep `gate.json` in the output directory, not the repository.

On 310P3, CANN 9.2.1, all 20 eager and 160 native graph checks passed.
Medians of five interleaved samples of 200 synchronized replays (microseconds
per replay, injection plus normalization):

| T | Original | Native |
|---:|---:|---:|
| 1 | 33.253 | 17.514 |
| 2 | 34.117 | 17.505 |
| 4 | 39.281 | 20.268 |
| 32 | 58.115 | 48.205 |

These timings include replay overhead, not a full model or device-only
profile. Results cannot establish equivalence for every FP16 input.
