// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// FP16: x, normalized and residual [T,4,2048], gamma [4,2048],
// update [T,2048], gate [T,4]. Pass null update, gate and residual for norm only.
int32_t hc_norm_2048_v1(void *stream, const void *x, const void *gamma,
                        const void *update, const void *gate, void *residual,
                        void *normalized, int64_t tokens);

#ifdef __cplusplus
}
#endif
