// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// [n,2048] FP16 times [16,128,16,16] packed FP16 -> [n,256] FP32.
int32_t moe_router_256_v1(void *stream, const void *hidden, const void *weight,
                          void *logits, int64_t n);

#ifdef __cplusplus
}
#endif
