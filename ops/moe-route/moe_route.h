// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Stable grouping of T x 8 INT32 IDs over 256 experts. Returns 256 INT64
// inclusive ends, 8T INT32 token rows and 8T INT32 original -> grouped slots.
int32_t moe_route_256_v1(void *stream, const void *ids, void *ends, void *tokens,
                         void *inverse, int64_t n);

#ifdef __cplusplus
}
#endif
