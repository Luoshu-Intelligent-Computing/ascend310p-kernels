# GDN beta and decay (v1)

Ascend310P3, CANN 9.2.1. One async launch before the existing recurrent
kernel. This does not change convolution, state updates or chunked prefill.

```bash
cmake -S ops/gdn-gate -B build/gdn-gate -DCMAKE_BUILD_TYPE=Release
cmake --build build/gdn-gate --target gdn_gate --parallel 4
```

See [gdn_gate.h](gdn_gate.h). Keep `libgdn_gate.so` and `libgate_device.so`
together under `build/gdn-gate/lib`. No OPP installation. Use the current ACL
stream. The caller owns the device, storage, lifetimes and synchronization.

- T=1..32, H=16 or 32 local **value** heads. B and A are FP16 [T,H],
  unit column stride and common row stride H. For H=16, stride 6176 half
  elements is also valid: pass the address of each slice, not the base of
  the joined QKVZBA bank. Bias is contiguous FP16 [H], rate is contiguous
  FP32 [H] equal to -exp(A_log). Use finite inputs.
- Outputs are two contiguous [T,H] buffers. Beta is sigmoid(B), computed
  in FP32 then cast to FP16. G is FP32 rate times softplus(A + bias);
  use FP32 addition, account for rounding in 1+exp(x) and use a linear
  tail above 20. No FP16 intermediate in the decay path.
- Status: -1 invalid shape or stride, -2 missing buffer, -3 misalignment
  (32 bytes), -4 output overlap with another range including stride gaps,
  otherwise the launch status. Success does not mean device completion.

See the [CPU and NPU checks](../../gates/gdn-gate/).
