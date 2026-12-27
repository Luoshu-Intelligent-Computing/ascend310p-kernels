// SPDX-License-Identifier: Apache-2.0
#include "qsa_pages.h"
#include "aclrtlaunch_qsa_pages.h"

extern "C" int32_t qsa_pages_256_v1(void *stream, const void *kv, const void *scales, const void *table,
                                     const void *groups, const void *positions, void *out, void *valid,
                                     int64_t n, int64_t heads, int64_t pages)
{
    if (n < 1 || n > 4 || (heads != 1 && heads != 2) || pages < 129 || pages > 257) return -1;
    const void *data[] = {kv, scales, table, groups, positions, out, valid};
    const uintptr_t row = 512*heads, count = n, blocks = pages;
    const uintptr_t sizes[] = {blocks*16*row*(scales ? 1 : 2), blocks*16*row/64, blocks*4, count*2048,
                               count*4, count*2051*row*2, count*2080};
    for (int i = 0; i < 7; ++i) {
        if (i == 1 && !scales) continue;
        if (!data[i]) return -2;
        auto x = reinterpret_cast<uintptr_t>(data[i]);
        if (x % 32) return -3;
        if (i < 5) continue;
        for (int j = 0; j < i; ++j) {
            if (!data[j]) continue;
            auto y = reinterpret_cast<uintptr_t>(data[j]);
            if (x < y ? y-x < sizes[i] : x-y < sizes[j]) return -4;
        }
    }
    return aclrtlaunch_qsa_pages(8, stream, const_cast<void *>(kv), const_cast<void *>(scales),
        const_cast<void *>(table), const_cast<void *>(groups), const_cast<void *>(positions), out, valid,
        uint32_t(n), uint32_t(heads), uint32_t(pages), uint32_t(scales != nullptr));
}
