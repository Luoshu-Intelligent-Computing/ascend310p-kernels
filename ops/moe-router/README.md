# FP32 expert logits (v1)

Ascend310P3, CANN 9.2.1. This computes a bias-free projection before
softmax and Top8. It does not select experts or replace the
[stable grouping operator](../moe-route/).

```bash
cmake -S ops/moe-router -B build/moe-router -DCMAKE_BUILD_TYPE=Release
cmake --build build/moe-router --target moe_router --parallel 4
```

Keep `libmoe_router.so` and `librouter_device.so` together under
`lib/`. Call [moe_router_256_v1](moe_router.h) on the active ACL stream.
Use dense, 32-byte aligned, pairwise disjoint device allocations. The
caller owns their sizes, stream ordering and lifetime through completion.

- Hidden: [T,2048] FP16, T=1..32.
- Expert bank: FP16 [16,128,16,16]. For FP16 CPU weights [256,2048],
  use `w.reshape(16,16,128,16).transpose(1,2).contiguous()` before H2D.
  This is not a torch_npu format ID or a change to checkpoint storage.
- Output: [T,256] FP32. Each of eight blocks computes two expert
  tiles. Four K=512 Cube products per tile are added in increasing
  order in FP32. A single K=2048 product failed exact device comparison.
- Returns -1 for row count, -2 for a null buffer, -3 for misalignment,
  -4 for overlap, otherwise the launch status, not completion.

The comparison is against FP32 linear **on this device and stack**
with both original operands representable in FP16, not arbitrary FP32
weights or a promise across CANN versions. Run the
[ABI and device gates](../../gates/moe-router/) before use.
