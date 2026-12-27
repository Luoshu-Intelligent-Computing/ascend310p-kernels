// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Row-major: routed half[t*8,2048], order int32[t,8] or NULL for identity,
// weights float[t,8], shared half[t,2048], gate half[t], result float[t,2048].
int32_t moe_merge_2048_v1(void *stream, const void *routed, const void *order, const void *weights,
                          const void *shared, const void *gate, void *result, int64_t tokens);

// Same layouts, but 1..16384 tokens. Order indexes the entire routed buffer.
int32_t moe_merge_prefill_2048_v1(void *stream, const void *routed, const void *order, const void *weights,
                                  const void *shared, const void *gate, void *result, int64_t tokens);

#ifdef __cplusplus
}
#endif
