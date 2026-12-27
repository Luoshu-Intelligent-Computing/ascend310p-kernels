// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>
#include "aclrtlaunch_swiglu_scale.h"

extern "C" int32_t swiglu_scale_v1(void *stream, const void *input, void *hidden,
                                    void *scale, int64_t rows, int64_t d)
{
    if (rows < 8 || rows > 131072 || rows % 8 || (d != 256 && d != 512)) return -1;
    if (!stream || !input || !hidden || !scale) return -2;
    const uintptr_t ptr[] = {uintptr_t(input), uintptr_t(hidden), uintptr_t(scale)};
    const uintptr_t n = rows;
    const uintptr_t size[] = {n*d*4, n*d*2, n*4};
    for (int i = 0; i < 3; ++i) {
        if (ptr[i] % 32 || ptr[i] > UINTPTR_MAX-size[i]) return -3;
        for (int j = 0; j < i; ++j)
            if (ptr[i] < ptr[j]+size[j] && ptr[j] < ptr[i]+size[i]) return -4;
    }
    return aclrtlaunch_swiglu_scale(8, stream, const_cast<void *>(input), hidden, scale,
                                   uint32_t(rows), uint32_t(d));
}
