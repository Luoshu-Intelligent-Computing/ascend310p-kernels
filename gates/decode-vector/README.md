# HC, QSA and activation gates

```bash
python3 -B gates/decode-vector/check_cpu.py
# After building ops/decode-vector, with an idle 310P3, CANN 9.2.1, torch_npu:
src="$PWD"
out=$(mktemp -d)
cd "$out"
TASK_QUEUE_ENABLE=0 ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
  python3 -B "$src/gates/decode-vector/check.py" "$src/build/decode-vector/lib/libdecode_vector.so"
```

The CPU stub tests the real C entry points in 183 cases, including packed
views, optional injection, missing, overlapping and unaligned buffers,
invalid counts, heads and strides. The device script writes `gate.json` in
the output directory. Each of 110 trials uses one eager call and six
replays after changing the inputs and poisoning outputs with NaNs. Include
saturation, cancellation, zero heads and distinct sine halves. Rows span
1/2/3/4/6/8/12/16/24/32 tokens, both local head counts, packed expert rows
and standalone projections.

All 110 eager and 660 replayed results matched the original NPU graph
bitwise. This is a sampled result, not a general exact-math guarantee.
CPU comparisons of low, Q/K and SwiGLU were exact. QSA gate had ten FP16
differences within rtol .002 and atol 2e-6. HC mix had eight (max abs
0.00048828125). A relative bound on the mixed value alone failed under
cancellation. Check sigmoid before summation at rtol .001, atol 6e-8
(18 differing values); after substituting these device gains the CPU
product and ordered reduction must match exactly. Record both comparisons.

Microseconds per replay, median of five samples of 200 replays including
amortized synchronization:

| T | Operation | torch_npu | Native |
|---:|---|---:|---:|
| 4 | HC low + injection | 20.151 | 17.543 |
| 4 | HC mix | 25.538 | 19.524 |
| 4 | Q/K RMS + RoPE, H=1 | 47.327 | 20.191 |
| 4 | QSA gate, H=1 | 19.634 | 17.552 |
| 4 | Packed SwiGLU, D=256 | 20.233 | 17.530 |
| 4 | Separate SwiGLU, D=512 | 17.432 | 17.469 |

No clear benefit for isolated low or separate SiLU and up projections.
Do not infer a service rate from these timings.
