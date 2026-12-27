// SPDX-License-Identifier: Apache-2.0
#include "gdn_gate.h"
#include "aclrtlaunch_gdn_gate.h"

extern "C" int32_t gdn_gate_v1(void *stream, const void *b, const void *a, const void *bias,
                                const void *rate, void *beta, void *g,
                                int64_t tokens, int64_t heads, int64_t stride)
{
    if (tokens < 1 || tokens > 32 || (heads != 16 && heads != 32) ||
        (stride != heads && !(heads == 16 && stride == 6176))) return -1;
    const void *data[] = {b, a, bias, rate, beta, g};
    const uintptr_t row = 2*heads, bytes = tokens*row, input = 2*(tokens-1)*stride + row;
    const uintptr_t sizes[] = {input, input, row, 2*row, bytes, 2*bytes};
    for (int i = 0; i < 6; ++i) {
        if (!data[i]) return -2;
        auto x = reinterpret_cast<uintptr_t>(data[i]);
        if (x % 32) return -3;
        if (i < 4) continue;  // B and A can be views of the same projection.
        for (int j = 0; j < i; ++j) {
            auto y = reinterpret_cast<uintptr_t>(data[j]);
            if (x < y ? y-x < sizes[i] : x-y < sizes[j]) return -4;
        }
    }
    return aclrtlaunch_gdn_gate(tokens < 8 ? tokens : 8, stream, const_cast<void *>(b),
        const_cast<void *>(a), const_cast<void *>(bias), const_cast<void *>(rate), beta, g,
        uint32_t(tokens), uint32_t(heads), uint32_t(stride));
}
