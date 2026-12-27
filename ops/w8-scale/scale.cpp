// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void w8_scale(
    GM_ADDR x, GM_ADDR scales, uint32_t rows, uint32_t width)
{
    using namespace AscendC;
    constexpr uint32_t Height = 8, MaxK = 4096;
    GlobalTensor<half> src;
    GlobalTensor<float> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), rows*width);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scales), (rows+7)/8*8);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hbuf, fbuf;
    pipe.InitBuffer(hbuf, Height*MaxK*sizeof(half));
    pipe.InitBuffer(fbuf, (Height*MaxK + MaxK + 80)*sizeof(float));
    auto h = hbuf.Get<half>();
    auto f = fbuf.Get<float>();
    auto tmp = f[Height*MaxK];
    auto peaks = tmp[MaxK];
    auto packed = peaks[64];
    auto divisor = packed[8];
    Duplicate(divisor, 127.f, Height);
    for (uint32_t row = Height*GetBlockIdx(); row < rows; row += Height*GetBlockNum()) {
        uint32_t count = rows-row < Height ? rows-row : Height;
        uint32_t size = count*width;
        DataCopy(h, src[row*width], size);
        Duplicate(packed, 0.f, Height);
        pipe_barrier(PIPE_ALL);
        Cast(f, h, RoundMode::CAST_NONE, size);
        pipe_barrier(PIPE_V);
        Abs(f, f, size);
        pipe_barrier(PIPE_V);
        // Aligned per-row reductions, then one 32-byte DMA per eight scales.
        for (uint32_t r = 0; r < count; ++r) {
            ReduceMax(peaks[Height*r], f[r*width], tmp, width, false);
            pipe_barrier(PIPE_V);
        }
        pipe_barrier(PIPE_ALL);
        for (uint32_t r = 0; r < count; ++r)
            packed.SetValue(r, peaks.GetValue(Height*r));
        pipe_barrier(PIPE_ALL);
        Div(packed, packed, divisor, Height);
        pipe_barrier(PIPE_ALL);
        DataCopy(dst[row], packed, Height);
        pipe_barrier(PIPE_ALL);
    }
}
