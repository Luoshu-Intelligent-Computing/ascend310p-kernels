// SPDX-License-Identifier: Apache-2.0
#include "w8_scale.h"
#include "aclrtlaunch_w8_scale.h"

extern "C" int32_t w8_scale_v1(void *stream, const void *x, void *scales,
                                int64_t rows, int64_t width)
{
    if (rows < 1 || rows > 256 ||
        (width != 256 && width != 512 && width != 2048 && width != 4096)) return -1;
    if (!x || !scales) return -2;
    auto a = reinterpret_cast<uintptr_t>(x);
    auto b = reinterpret_cast<uintptr_t>(scales);
    if ((a | b) % 32) return -3;
    const uintptr_t groups = (rows + 7) / 8;
    if (a < b ? b-a < uintptr_t(rows*width*2) : a-b < groups*32) return -4;
    return aclrtlaunch_w8_scale(groups < 8 ? groups : 8, stream, const_cast<void *>(x), scales,
                                uint32_t(rows), uint32_t(width));
}
