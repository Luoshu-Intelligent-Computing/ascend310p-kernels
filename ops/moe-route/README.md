# Stable grouping for 256 experts (v1)

Ascend310P3, CANN 9.2.1. One async launch for a small Top8 plan. No
changes to score calculation, expert selection or token values.

```bash
cmake -S ops/moe-route -B build/moe-route -DCMAKE_BUILD_TYPE=Release
cmake --build build/moe-route --target moe_route --parallel 4
```

Keep `libmoe_route.so` and `libroute_device.so` together in the build's
`lib/` directory. See [moe_route.h](moe_route.h). Pass device buffers
on the current ACL stream, all contiguous, 32-byte aligned and disjoint.
The caller owns buffer sizes, lifetime and stream synchronization.

- Input IDs [T,8], T=1..32, INT32, valid range 0..255.
- `ends[e]` is the number of slots assigned to IDs **at most** e. The
  result is the exclusive end of expert e's rows for grouped matmul.
  Store as 256 little-endian INT64 entries; the largest value is 256.
- `tokens[j]` is the input token index for grouped row j. For original
  flat slot i, `inverse[i]` is its grouped position. Both are INT32
  [8T]. Ties retain token-major, then Top8-slot order. For T=1 all
  token indices are zero and a caller can keep its existing repeat.
- No host readback: out-of-range IDs map to expert 0 for a bounded
  matrix schedule and invalidate **all** inverse entries (-1). Do not
  consume these as valid indices. The paired indexed merge rejects them.
- Return -1 invalid T, -2 missing address, -3 misaligned address,
  -4 overlap, otherwise launch status. A successful launch does not
  validate device ID values or imply completion.

See the [host and hardware gates](../../gates/moe-route/).
