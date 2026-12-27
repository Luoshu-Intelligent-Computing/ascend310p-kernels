# Qwen4 decode vectors (v1)

Five independent C ABI entries for Ascend310P3, tested with CANN 9.2.1:

```bash
cmake -S ops/decode-vector -B build/decode-vector -DCMAKE_BUILD_TYPE=Release
cmake --build build/decode-vector --target decode_vector --parallel 4
```

Link [decode_vector.h](decode_vector.h) against `build/decode-vector/lib/libdecode_vector.so`.
Keep `libvector_device.so` beside it. No OPP installation.

FP16, dense 32-byte aligned data. T=1..32 tokens, H=1 or 2 local KV heads.
All sizes and strides in half elements.

| Entry | Contract |
|---|---|
| hc_low_256_v1 | Low [T,256] and injection [T,4] preactivations to separate SiLU(low/4) and 2*sigmoid(inj/4). Pass both injection pointers null to skip that branch. |
| hc_mix_2048_v1 | Multiply four streams [T,4,2048] by sigmoid of equal-sized logits in FP16, then average in FP32, left to right, to [T,2048]. |
| qsa_rotate_256_v1 | QG [T,8H,2,256], K [T,H,256], **effective** Q/K gains [256] (unit offset already applied), cos and sin [T,64]. Return Q [T,8H,256] and K [T,H,256]. Normalize in FP32, epsilon 1e-6, cast before rotating the first 64 channels. |
| qsa_gate_256_v1 | Each row is a query head. QG [R,2,256], context and result [R,256]. Multiply by FP16 sigmoid of the gate (second half). R=1..512. |
| silu_mul_310p_v1 | SiLU(gate) times up, both [R,D] with equal row stride D or 2D; output contiguous. R=1..256, D=256 or 512. For packed projection give pointers to the **two starts**. |

Use the current ACL stream. The caller owns the device, all memory, ordering
and lifetimes, including both libraries. Captured addresses and scalars are
fixed. Do not alias outputs with any other buffer, including stride gaps.
Status -1 invalid shape or stride, -2 missing or unmatched buffers, -3
alignment, -4 overlap. Otherwise the launch status is forwarded. Check
asynchronous errors at synchronization. For torch_npu set `TASK_QUEUE_ENABLE=0`
before starting Python.

[CPU and NPU gates](../../gates/decode-vector/README.md).
