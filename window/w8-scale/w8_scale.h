// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// FP16 [rows, width] -> FP32 [round_up(rows,8)]. Extra lanes are zero.
int32_t w8_scale_v1(void *stream, const void *x, void *scales, int64_t rows, int64_t width);

// Separate libprefill_scale.so. Same padded output, 4096..16384 rows.
int32_t prefill_scale_v1(void *stream, const void *input, void *scale, int64_t rows, int64_t d);

// Separate libswiglu_scale.so. Dense FP16 [rows, 2*d] -> FP16 [rows,d], FP32 [rows].
int32_t swiglu_scale_v1(void *stream, const void *input, void *hidden,
                        void *scale, int64_t rows, int64_t d);

#ifdef __cplusplus
}
#endif
