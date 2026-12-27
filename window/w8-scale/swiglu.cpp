// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void swiglu_scale(
    GM_ADDR input, GM_ADDR hidden, GM_ADDR scale, uint32_t rows, uint32_t d)
{
    constexpr uint32_t tile = 4096;
    GlobalTensor<half> src, dst;
    GlobalTensor<float> scales;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(input), rows*2*d);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hidden), rows*d);
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale), rows);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hbuf, fbuf;
    pipe.InitBuffer(hbuf, 6*tile*sizeof(half));
    pipe.InitBuffer(fbuf, (2*tile+128)*sizeof(float));
    auto ring = hbuf.Get<half>();
    auto a = fbuf.Get<float>();
    auto b = a[tile];
    auto pairs = a[2*tile];
    auto offsets = pairs[32].ReinterpretCast<uint32_t>();
    auto divisor = pairs[48];
    auto packed = pairs[64];
    for (uint32_t j = 0; j < 16; ++j) offsets.SetValue(j, 8*j);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(divisor, 127.f, 16);
    const uint32_t batch = tile/d;
    const uint32_t stride = GetBlockNum()*batch;
    for (uint32_t i = 0; ; ++i) {
        const uint32_t next = GetBlockIdx()*batch + i*stride;
        if (next < rows) {
            const uint16_t blocks = d/16;
            const uint32_t count = rows-next < batch ? rows-next : batch;
            DataCopyParams copy{static_cast<uint16_t>(count), blocks, blocks, 0};
            auto load = ring[(i%3)*2*tile];
            DataCopy(load, src[next*2*d], copy);
            DataCopy(load[tile], src[next*2*d+d], copy);
        }
        if (i >= 2) {
            const uint32_t prev = next-2*stride;
            if (prev >= rows) break;
            const uint32_t count = rows-prev < batch ? rows-prev : batch;
            DataCopy(dst[prev*d], ring[((i-2)%3)*2*tile], count*d);
            DataCopy(scales[prev], packed[((i-2)%3)*16], count);
        }
        if (i && next-stride < rows) {
            const uint32_t remaining = rows-(next-stride);
            const uint32_t count = remaining < batch ? remaining : batch, size = count*d;
            auto x = ring[((i-1)%3)*2*tile];
            auto sx = packed[((i-1)%3)*16];
            Cast(a, x, RoundMode::CAST_NONE, size);
            pipe_barrier(PIPE_V);
            Muls(b, a, -1.f, size);
            pipe_barrier(PIPE_V);
            Exp(b, b, size);
            pipe_barrier(PIPE_V);
            Adds(b, b, 1.f, size);
            pipe_barrier(PIPE_V);
            Div(a, a, b, size);
            pipe_barrier(PIPE_V);
            Cast(x, a, RoundMode::CAST_NONE, size);
            pipe_barrier(PIPE_V);
            Mul(x, x, x[tile], size);
            pipe_barrier(PIPE_V);
            // Reduce the rounded FP16 product, never the unrounded activation.
            Cast(a, x, RoundMode::CAST_NONE, size);
            pipe_barrier(PIPE_V);
            Abs(a, a, size);
            pipe_barrier(PIPE_V);
            BinaryRepeatParams fold{1,1,1,8,16,16};
            Max(b, a, a[64], 64, size/128, fold);
            pipe_barrier(PIPE_V);
            Max(a, b, b[64], 64, size/256, fold);
            pipe_barrier(PIPE_V);
            if (d == 512) {
                Max(b, a, a[64], 64, size/512, fold);
                pipe_barrier(PIPE_V);
                WholeReduceMax(pairs, b, 64, count, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
            } else {
                WholeReduceMax(pairs, a, 64, count, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
            }
            pipe_barrier(PIPE_V);
            Gather(sx, pairs, offsets, uint32_t(0), count);
            pipe_barrier(PIPE_V);
            Div(sx, sx, divisor, count);
        }
        pipe_barrier(PIPE_ALL);
    }
}
