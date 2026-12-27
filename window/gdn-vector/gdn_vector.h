// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// All values FP16; T tokens, H local key heads (8 or 16), D=128.
// Input [T,4H,D], outputs [T,H,D], [T,H,D], [T,2H,D].
int32_t gdn_prepare_128_v1(void *stream, const void *packed, void *q, void *k, void *v,
                           int64_t tokens, int64_t heads);

// Core, z and result [T,2H,D]. Gamma [D]. z_stride in half elements.
int32_t gdn_finish_128_v1(void *stream, const void *core, const void *z, const void *gamma,
                          void *result, int64_t tokens, int64_t heads, int64_t z_stride);

// Separate libgdn_prefill.so. T=128..16384; dense Z only.
// finish=0: packed -> q, k, v. finish=1: core, z, gamma -> result.
int32_t gdn_prefill_128_v1(void *stream, void *a, void *b, void *c, void *dst,
                           int64_t tokens, int64_t heads, int64_t finish);

#ifdef __cplusplus
}
#endif
