// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// KV [pages,16,2,heads,256]: FP16 if scales is NULL, otherwise INT8 with
// FP32 scales [pages,16,2,heads]. Table [pages], groups [n,512] and last
// visible positions [n] are INT32. Output KV [n,2051,2,heads,256] FP16,
// validity bytes [n,2080] (use the first 2051 per token).
int32_t qsa_pages_256_v1(void *stream, const void *kv, const void *scales, const void *table,
                         const void *groups, const void *positions, void *out, void *valid,
                         int64_t n, int64_t heads, int64_t pages);

#ifdef __cplusplus
}
#endif
