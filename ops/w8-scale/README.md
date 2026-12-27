# Explicit per-token scale (v1)

Ascend310P3, CANN 9.2.1. This only computes the FP32 activation scales
for an INT8 grouped matrix product. It neither quantizes weights nor
changes the expert grouping.

```bash
cmake -S ops/w8-scale -B build/w8-scale -DCMAKE_BUILD_TYPE=Release
cmake --build build/w8-scale --target w8_scale --parallel 4
```

Keep `libw8_scale.so` and `libscale_device.so` together under `lib/`.
Call [w8_scale_v1](w8_scale.h) asynchronously on the current ACL stream.

- Input: finite dense FP16 [rows, K], 1..256 rows, K in {256,512,2048,4096}.
- Output: dense FP32 **[ceil(rows / 8) * 8]**. Read only the first
  `rows` values; the remaining lanes are zero, not a separate allocation.
  Both buffers must be 32-byte aligned, disjoint, and live through completion.
- The reference is `x.float().abs().amax(-1) / 127.`. Use division,
  not a multiplication by the rounded reciprocal. The maximum of an
  all-zero row is left at zero. NaNs and infinities are outside the ABI.
- Returns -1 for an unsupported shape, -2 for a null buffer, -3 for
  misalignment, -4 for overlap, otherwise the launch status. The caller
  owns allocation sizes and stream ordering.

[Validation](../../gates/w8-scale/): host launcher, changing-input ACLGraph,
finite half-precision magnitudes, padding, and a guard beyond the output.
