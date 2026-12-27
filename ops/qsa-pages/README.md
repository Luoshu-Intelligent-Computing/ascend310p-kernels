# QSA page lookup (v1)

Ascend310P3, CANN 9.2.1. One asynchronous launch after sparse selection
and before grouped attention. No updates to the page pool, no sorting.

```bash
cmake -S ops/qsa-pages -B build/qsa-pages -DCMAKE_BUILD_TYPE=Release
cmake --build build/qsa-pages --target qsa_pages --parallel 4
```

Keep `libqsa_pages.so` and `libpages_device.so` together in
`build/qsa-pages/lib`. See [qsa_pages.h](qsa_pages.h). The caller owns
the current device, stream, allocations, lifetimes and synchronization.
All tensors are contiguous, 32-byte aligned, without physical padding
except for the explicit per-token mask stride. No OPP installation.

- One sequence, T=1..4 verification rows, P=129..257 physical pages,
  H=1 or 2 local KV heads. Cache [P,16,2,H,256] in row-major order, K
  before V. FP16 uses a null scale pointer. INT8 requires FP32 scales
  [P,16,2,H,1]; multiply in FP32 and cast once to FP16.
- INT32 page permutation [P], selected logical group IDs [T,512] and
  last visible zero-based positions [T]. The caller selects complete
  four-row groups; for short prefixes use IDs 0..511. Preserve this
  order. Copy the remaining 0..3 causal rows after the fixed budget.
  No incomplete group participates in the selected set.
- Output FP16 [T,2051,2,H,256] and **byte** mask [T,2080], 1 means
  valid. Only [:,:2051] belongs to attention. Unused rows, out-of-range
  groups, invalid page mappings and the 29 mask padding bytes are zero.
  An invalid position invalidates the whole query. The caller is still
  responsible for a valid page permutation and stable selection.
- Status -1 unsupported shape, -2 missing buffer, -3 misaligned address,
  -4 overlapping output, otherwise launch status. Metadata values are
  device inputs and do not produce synchronous status codes.

See [host and hardware checks](../../gates/qsa-pages/).
