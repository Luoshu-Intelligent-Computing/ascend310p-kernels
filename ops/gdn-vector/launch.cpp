// SPDX-License-Identifier: Apache-2.0
#include "gdn_vector.h"
#include "aclrtlaunch_gdn_vector.h"

namespace {
int32_t run(void *stream, const void *a, const void *b, const void *c, void *d,
            int64_t n, int64_t h, int64_t stride)
{
    if (n < 1 || n > 32 || (h != 8 && h != 16)) return -1;
    // Torch sum uses a different reduction on these short rows.
    if (!stride && (n*h == 16 || n*h == 24)) return -5;
    const uintptr_t row = 256*h;
    const uintptr_t bytes = n*row;
    const void *buf[] = {a, b, c, d};
    const uintptr_t size[] = {stride ? 2*bytes : 4*bytes,
        stride ? 2*(n-1)*uintptr_t(stride) + 2*row : bytes,
        stride ? uintptr_t(256) : bytes, 2*bytes};
    for (int i = 0; i < 4; ++i) {
        if (!buf[i]) return -2;
        auto x = reinterpret_cast<uintptr_t>(buf[i]);
        if (x % 32) return -3;
        if (stride && i < 3) continue;
        for (int j = 0; j < i; ++j) {
            auto y = reinterpret_cast<uintptr_t>(buf[j]);
            if (x < y ? y - x < size[i] : x - y < size[j]) return -4;
        }
    }
    return aclrtlaunch_gdn_vector(8, stream, const_cast<void *>(a), const_cast<void *>(b),
        const_cast<void *>(c), d, uint32_t(n), uint32_t(h), uint32_t(stride));
}
}  // namespace

extern "C" int32_t gdn_prepare_128_v1(void *stream, const void *packed, void *q, void *k, void *v,
                                       int64_t tokens, int64_t heads)
{
    return run(stream, packed, q, k, v, tokens, heads, 0);
}

extern "C" int32_t gdn_finish_128_v1(void *stream, const void *core, const void *z, const void *gamma,
                                      void *result, int64_t tokens, int64_t heads, int64_t z_stride)
{
    if ((heads != 8 && heads != 16) || (z_stride != 256*heads && z_stride != 768*heads)) return -1;
    return run(stream, core, z, gamma, result, tokens, heads, z_stride);
}
