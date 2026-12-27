// SPDX-License-Identifier: Apache-2.0
#include "moe_router.h"
#include "aclrtlaunch_moe_router.h"

extern "C" int32_t moe_router_256_v1(void *stream, const void *hidden, const void *weight,
                                     void *logits, int64_t n)
{
    if (n < 1 || n > 32) return -1;
    const void *buffers[] = {hidden, weight, logits};
    const uintptr_t rows = n;
    const uintptr_t lengths[] = {rows * 2048 * 2, 256 * 2048 * 2, rows * 256 * 4};
    for (int i = 0; i < 3; ++i) {
        if (!buffers[i]) return -2;
        auto a = reinterpret_cast<uintptr_t>(buffers[i]);
        if (a % 32) return -3;
        for (int j = 0; j < i; ++j) {
            auto b = reinterpret_cast<uintptr_t>(buffers[j]);
            if (a < b ? b-a < lengths[i] : a-b < lengths[j]) return -4;
        }
    }
    return aclrtlaunch_moe_router(8, stream, const_cast<void *>(hidden), const_cast<void *>(weight),
                                  logits, uint32_t(n));
}
