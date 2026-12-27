// SPDX-License-Identifier: Apache-2.0
#include "moe_route.h"
#include "aclrtlaunch_moe_route.h"

extern "C" int32_t moe_route_256_v1(void *stream, const void *ids, void *ends, void *tokens,
                                     void *inverse, int64_t n)
{
    if (n < 1 || n > 32) return -1;
    const void *data[] = {ids, ends, tokens, inverse};
    const uintptr_t bytes = n*8*sizeof(int32_t);
    const uintptr_t size[] = {bytes, 256*sizeof(int64_t), bytes, bytes};
    for (int i = 0; i < 4; ++i) {
        if (!data[i]) return -2;
        auto x = reinterpret_cast<uintptr_t>(data[i]);
        if (x % 32) return -3;
        for (int j = 0; j < i; ++j) {
            auto y = reinterpret_cast<uintptr_t>(data[j]);
            if (x < y ? y-x < size[i] : x-y < size[j]) return -4;
        }
    }
    return aclrtlaunch_moe_route(1, stream, const_cast<void *>(ids), ends, tokens, inverse, uint32_t(n*8));
}
