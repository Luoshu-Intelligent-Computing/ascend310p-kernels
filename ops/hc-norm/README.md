# Four-stream HC residual and RMS normalization (v1)

Standalone Ascend C kernel for Ascend310P3. Build in a CANN 9.2.1 shell:

```bash
cmake -S ops/hc-norm -B build/hc-norm -DCMAKE_BUILD_TYPE=Release
cmake --build build/hc-norm --target hc_norm --parallel 4
```

Link [hc_norm_2048_v1](hc_norm.h) against `build/hc-norm/lib/libhc_norm.so`.
Keep `libhc_device.so` beside it. No global OPP installation.

All data buffers are plain, contiguous, 32-byte aligned FP16. Use 1..32
tokens T. Supply the current ACL stream and:

| Buffer | Shape | Role |
|---|---|---|
| x | T x 4 x 2048 | Four residual streams |
| gamma | 4 x 2048 | Raw weight, **without** the unit offset |
| update | T x 2048 | Optional block output, after TP reduction |
| gate | T x 4 | Optional injection factors, already activated and scaled |
| residual | T x 4 x 2048 | Optional output of the residual addition |
| normalized | T x 4 x 2048 | Output for the next HC projections |

Pass update, gate and residual together or all null. Round the product
`update * gate` to FP16 before adding to x, and round the sum to FP16.
Without injection, normalize x directly. For each stream compute the FP32
mean of squared values, add 1e-6, scale by inverse RMS then by (1 + gamma)
in FP32, and return FP16. Accumulate 32 vectors of 64 values in order,
then reduce adjacent lanes. This matches the tested reduction, not all
possible RMS implementations. Do not consume a precomputed norm across
an intervening embedding or PLE update.

Return -1 for invalid T, -2 for missing or inconsistent buffers, -3 for
unaligned data, -4 for output overlap with inputs or another output.
Otherwise return the launch status. Success is asynchronous. The caller
owns the device, buffer sizes, stream ordering, synchronization and
lifetimes, including the libraries. Captured graphs bind addresses and
arguments. With torch_npu set `TASK_QUEUE_ENABLE=0` before starting Python.

[CPU and 310P3 checks](../../gates/hc-norm/README.md).
