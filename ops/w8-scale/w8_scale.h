// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// FP16 [rows, width] -> FP32 [round_up(rows,8)]. Extra lanes are zero.
int32_t w8_scale_v1(void *stream, const void *x, void *scales, int64_t rows, int64_t width);

#ifdef __cplusplus
}
#endif
