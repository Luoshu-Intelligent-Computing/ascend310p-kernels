# GDN input and output vectors (v1)

Ascend310P3, CANN 9.2.1. Two independent launches around an existing
gated delta rule. Neither kernel touches recurrent state or modifies WY.

```bash
cmake -S ops/gdn-vector -B build/gdn-vector -DCMAKE_BUILD_TYPE=Release
cmake --build build/gdn-vector --target gdn_vector --parallel 4
```

Use [gdn_vector.h](gdn_vector.h) and keep `libgdn_vector.so` and
`libgdn_device.so` together under `build/gdn-vector/lib`. No OPP installation.

T=1..32 tokens, H=8 or 16 local **key** heads, D=128. FP16, plain dense
layout, 32-byte aligned. The only exception to contiguous storage is Z's
explicit row stride. All sizes below are in elements.

- `gdn_prepare_128_v1`: split the last 4H heads of a [T,4H,D] convolution
  result into Q [T,H,D], K [T,H,D] and V [T,2H,D]. Copy V unchanged.
  For Q and K, compute x times inverse sqrt of (sum of squares + 1e-6)
  in FP32 and cast once. Use the original path if T*H is 16 or 24;
  these small sums use another reduction on this stack.
- `gdn_finish_128_v1`: core, Z and output have shape [T,2H,D]. Supply
  the first element of Z, not the base allocation. Row stride is either
  256H or 768H (QKV+Z projection). Normalize core using mean square and
  epsilon 1e-6 in FP32. Cast to FP16, multiply by FP16 gamma [D], round
  to FP16, gate with FP32 sigmoid(Z), return FP16. No unit offset or SiLU.

Use the current ACL stream. The caller owns devices, sizes, lifetimes
and ordering. Output ranges may not overlap other buffers, including
the stride gaps in Z. Status -1 invalid dimensions or stride, -2 missing
buffer, -3 misalignment, -4 overlap, -5 unsupported reduction. Otherwise
the function returns the launch status, not completion. Synchronize to
check asynchronous errors. With torch_npu set `TASK_QUEUE_ENABLE=0`
before starting Python. Captured graphs bind all addresses and scalars.

See the [CPU and NPU gates](../../gates/gdn-vector/README.md).
