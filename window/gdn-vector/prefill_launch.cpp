// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>
#include "aclrtlaunch_gdn_prefill.h"

extern "C" int32_t gdn_prefill_128_v1(void *stream, void *a, void *b, void *c, void *dst,
                                      int64_t n, int64_t h, int64_t finish)
{
    if (n < 128 || n > 16384 || (h != 8 && h != 16) || (finish != 0 && finish != 1)) return -1;
    if (!stream || !a || !b || !c || !dst) return -2;
    const uintptr_t bytes = n*h*256;
    const uintptr_t address[] = {uintptr_t(a), uintptr_t(b), uintptr_t(c), uintptr_t(dst)};
    const uintptr_t size[] = {finish ? 2*bytes : 4*bytes, finish ? 2*bytes : bytes,
                              finish ? 256 : bytes, 2*bytes};
    for (int i = 0; i < 4; ++i) {
        if (address[i] % 32 || address[i] > UINTPTR_MAX - size[i]) return -3;
        if (finish && i < 3) continue;
        for (int j = 0; j < i; ++j)
            if (address[i] < address[j]+size[j] && address[j] < address[i]+size[i]) return -4;
    }
    return aclrtlaunch_gdn_prefill(8, stream, a, b, c, dst, uint32_t(n), uint32_t(h), uint32_t(finish));
}
