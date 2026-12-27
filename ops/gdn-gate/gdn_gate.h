// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// B, A: FP16 [tokens, heads] with row stride in elements. Bias: FP16 [heads].
// Rate: -exp(A_log), FP32 [heads]. Contiguous outputs: FP16 beta and FP32 g.
int32_t gdn_gate_v1(void *stream, const void *b, const void *a, const void *bias, const void *rate,
                    void *beta, void *g, int64_t tokens, int64_t heads, int64_t stride);

#ifdef __cplusplus
}
#endif
