// SPDX-License-Identifier: Apache-2.0
#include "moe_merge.h"
#include "aclrtlaunch_merge_top8.h"

static int32_t launch(void *stream, const void *routed, const void *order, const void *weights,
                      const void *shared, const void *gate, void *result, int64_t tokens, int64_t limit)
{
    if (tokens < 1 || tokens > limit) return -1;
    if (!routed || !weights || !shared || !gate || !result) return -2;
    const uintptr_t count = static_cast<uintptr_t>(tokens);
    const void *src[] = {routed, order, weights, shared, gate};
    const uintptr_t sizes[] = {32768 * count, 32 * count, 32 * count, 4096 * count, 2 * count};
    const uintptr_t dst = reinterpret_cast<uintptr_t>(result);
    if (dst % 32) return -3;
    for (int i = 0; i < 5; ++i) {
        if (!src[i]) continue;
        const uintptr_t start = reinterpret_cast<uintptr_t>(src[i]);
        if (start % 32) return -3;
        if (dst < start ? start - dst < 8192 * count : dst - start < sizes[i]) return -4;
    }
    return aclrtlaunch_merge_top8(8, stream, const_cast<void *>(routed),
        const_cast<void *>(order ? order : weights), const_cast<void *>(weights),
        const_cast<void *>(shared), const_cast<void *>(gate), result, uint32_t(count), uint32_t(order != nullptr));
}

extern "C" int32_t moe_merge_2048_v1(void *stream, const void *routed, const void *order,
                                     const void *weights, const void *shared, const void *gate,
                                     void *result, int64_t tokens)
{
    return launch(stream, routed, order, weights, shared, gate, result, tokens, 32);
}

extern "C" int32_t moe_merge_prefill_2048_v1(void *stream, const void *routed, const void *order,
                                             const void *weights, const void *shared, const void *gate,
                                             void *result, int64_t tokens)
{
    return launch(stream, routed, order, weights, shared, gate, result, tokens, 16384);
}
