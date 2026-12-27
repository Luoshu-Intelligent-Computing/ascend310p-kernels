// SPDX-License-Identifier: Apache-2.0
#include "w8_scale.h"
#include "aclrtlaunch_prefill_scale.h"

extern "C" int32_t prefill_scale_v1(void *stream, const void *input, void *scale,
                                    int64_t rows, int64_t d)
{
    if (rows < 4096 || rows > 16384 || (d != 256 && d != 2048 && d != 4096)) return -1;
    if (!stream || !input || !scale) return -2;
    const uintptr_t a = uintptr_t(input), b = uintptr_t(scale);
    const uintptr_t in = rows*d*2, out = (rows+7)/8*32;
    if ((a | b) % 32 || a > UINTPTR_MAX-in || b > UINTPTR_MAX-out) return -3;
    if (a < b+out && b < a+in) return -4;
    return aclrtlaunch_prefill_scale(8, stream, const_cast<void *>(input), scale,
                                    uint32_t(rows), uint32_t(d));
}
