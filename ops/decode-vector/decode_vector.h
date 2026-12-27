// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t hc_mix_2048_v1(void *stream, const void *x, const void *pre, void *out, int64_t tokens);
int32_t hc_low_256_v1(void *stream, const void *low, const void *inj, void *act, void *gate, int64_t tokens);
int32_t qsa_rotate_256_v1(void *stream, const void *qg, const void *k, const void *q_gain,
                          const void *k_gain, const void *cos, const void *sin, void *q_out,
                          void *k_out, int64_t tokens, int64_t kv_heads);
int32_t qsa_gate_256_v1(void *stream, const void *qg, const void *ctx, void *out, int64_t rows);
int32_t silu_mul_310p_v1(void *stream, const void *gate, const void *up, void *out,
                         int64_t rows, int64_t width, int64_t stride);

#ifdef __cplusplus
}
#endif
