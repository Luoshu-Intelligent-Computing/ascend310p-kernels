# 310P3 Eco N16 to INT8 NZ

Experimental current-stream C ABI:
`int32_t w4_expand_n16_v1(void *stream, const void *src, void *dst, int64_t experts, int64_t n, int64_t k)`.
Use 1..256 experts and (N,K) of (1024,2048) or (2048,512).
Non-overlapping 32-byte aligned buffers, on the stream's device:

- Source: E*N*K/2 bytes, physical [E,N/16,K/64,16,32]. The low nibble is the even K column.
- Destination: E*N*K bytes, physical [E,K/32,N,32] (INT8 NZ, logical [E,N,K]).

Returns -1 for dimensions, -2 for null buffers, -3 for alignment, -4 for overlap;
otherwise returns launch status. Keep both buffers alive until completion. The
caller owns the storage descriptors and serialization of scratch reuse.
This is signed code expansion only. Replacing a G128 projection with per-channel
GMM additionally requires zero offsets and identical scales across K groups;
activation quantization may still differ. No decode or checkpoint conversion.

With CANN 9.3.0.P036 sourced, from the repository root:

```sh
python3 -B gates/w4-expand/check_cpu.py
cmake -S ops/w4-expand -B build/w4-expand -DCMAKE_BUILD_TYPE=Release
cmake --build build/w4-expand --target w4_expand --parallel 4
TASK_QUEUE_ENABLE=0 python3 -B gates/w4-expand/check.py build/w4-expand/lib/libw4_expand.so
```

Keep libexpand_device.so beside the launcher. The device test converts NZ
back to ND, checks every byte against CPU sign extension (including all 256
input patterns), and reports the median of five synchronized five-call batches.
