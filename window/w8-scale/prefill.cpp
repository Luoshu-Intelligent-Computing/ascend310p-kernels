// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
template<uint32_t width>
__aicore__ inline void reduce_rows(GM_ADDR input, GM_ADDR output, uint32_t n)
{
    constexpr uint32_t batch = width == 256 ? 64 : 32768 / width;
    constexpr uint32_t tile = batch * width;
    GlobalTensor<half> src;
    GlobalTensor<float> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(input), n*width);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), (n+7)/8*8);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, (2*tile + tile/2 + 128)*sizeof(half));
    pipe.InitBuffer(fb, 384*sizeof(float));
    auto ring = hb.Get<half>();
    auto scratch = ring[2*tile];
    auto pairs = scratch[tile/2];
    auto peaks = fb.Get<float>();
    auto indices = peaks[128].ReinterpretCast<uint32_t>();
    auto divisor = peaks[192];
    auto result = peaks[256];
    for (uint32_t j = 0; j < batch; ++j) indices.SetValue(j, 8*j);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(divisor, 127.f, batch);
    const uint32_t stride = GetBlockNum()*batch;
    for (uint32_t i = 0; ; ++i) {
        const uint32_t next = GetBlockIdx()*batch + i*stride;
        if (next < n) {
            const uint32_t count = n-next < batch ? n-next : batch;
            DataCopy(ring[(i%2)*tile], src[next*width], count*width);
        }
        if (i >= 2) {
            const uint32_t prev = next-2*stride;
            if (prev >= n) break;
            const uint32_t count = n-prev < batch ? n-prev : batch;
            DataCopy(dst[prev], result[(i%2)*64], (count+7)/8*8);
        }
        if (i && next-stride < n) {
            const uint32_t remaining = n-(next-stride);
            const uint32_t count = remaining < batch ? remaining : batch;
            auto x = ring[((i-1)%2)*tile];
            auto sx = result[((i-1)%2)*64];
            Abs(x, x, count*width);
            if (count % 8) Duplicate(sx, 0.f, batch);
            pipe_barrier(PIPE_V);
            // Fold adjacent 128-element vectors within each row. Max selects
            // an input lane; only the selected magnitude needs promotion.
            BinaryRepeatParams fold{1,1,1,8,16,16};
            for (uint32_t w = width; w > 128; w /= 2) {
                if (width/w == 1 || width/w == 4 || width/w == 16)
                    Max(scratch, x, x[128], 128, count*w/256, fold);
                else
                    Max(x, scratch, scratch[128], 128, count*w/256, fold);
                pipe_barrier(PIPE_V);
            }
            if constexpr (width == 2048)
                WholeReduceMax(pairs, x, 128, count, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
            else
                WholeReduceMax(pairs, scratch, 128, count, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
            pipe_barrier(PIPE_V);
            Cast(peaks, pairs, RoundMode::CAST_NONE, 2*count);
            pipe_barrier(PIPE_V);
            Gather(sx, peaks, indices, uint32_t(0), count);
            pipe_barrier(PIPE_V);
            Div(sx, sx, divisor, count);
        }
        pipe_barrier(PIPE_ALL);
    }
}
}

extern "C" __global__ __aicore__ void prefill_scale(GM_ADDR input, GM_ADDR output, uint32_t n, uint32_t d)
{
    if (d == 256) reduce_rows<256>(input, output, n);
    else if (d == 2048) reduce_rows<2048>(input, output, n);
    else reduce_rows<4096>(input, output, n);
}
