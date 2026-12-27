# Indexed Top8 merge (v1)

Ascend C on Ascend310P3. One FP32 output per token and hidden channel.
The caller has already selected, normalized and evaluated eight routes.
For each token, accumulate in route order (0 through 7), then add the
gated shared result. The operator does not route tokens, apply sigmoid,
quantize, reduce across ranks or cast its result back to FP16.

```bash
# In a CANN 9.2.1 shell, from the repository root
cmake -S ops/moe-merge -B build/moe-merge -DCMAKE_BUILD_TYPE=Release
cmake --build build/moe-merge --target moe_merge --parallel 4
```

Link the public [C declaration](moe_merge.h) against
`build/moe-merge/lib/libmoe_merge.so`. Keep `libmerge_device.so` beside it.
This is a direct launch, not a global OPP installation.

| Argument | Plain contiguous layout |
|---|---|
| stream | Current ACL stream of the input device |
| routed | FP16 [8T,2048] expert results |
| order | I32 [8T] row offsets in routed; null for identity |
| weights | FP32 [T,8] in token-major, route-major order |
| shared | FP16 [T,2048] shared expert results |
| gate | FP16 [T] post-sigmoid multiplier |
| result | FP32 [T,2048] distinct from all inputs |
| tokens | T in [1,32] |

All non-null data pointers must be 32-byte aligned. The caller owns
the device, dtype, allocation size, stream ordering and lifetime of
inputs, outputs and both libraries. No tensor descriptors or implicit
copies. A graph binds the original addresses and scalar arguments. Update
data in place before replay. This binding requires a synchronous launch
queue (`TASK_QUEUE_ENABLE=0` before Python import) when mixed with
torch_npu in the same stream.

Return codes: -1 invalid token count; -2 required pointer missing;
-3 misaligned address; -4 output overlaps an input. Otherwise the launch
result is forwarded. Zero means queued; check stream synchronization for
asynchronous errors. An invalid row index is **not** a host error: the
device never reads that index, writes a NaN row for the affected token
and leaves the other rows independent. Do not accept non-finite results.

[Operator gates and measured limits](../../gates/moe-merge/README.md).
No third-party implementation or build artifacts are distributed here.
