// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// FP16 rows, 8..4096. Pass update, gate and saved together or all null.
int32_t prefill_hc_norm_v1(void *stream, const void *x, const void *gamma, const void *update,
                           const void *gate, void *saved, void *normalized, int64_t rows);
int32_t prefill_hc_mix_v1(void *stream, const void *normalized, const void *logits, void *mixed, int64_t rows);

#ifdef __cplusplus
}
#endif
