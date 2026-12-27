// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void hcrow_mix(GM_ADDR x, GM_ADDR logits, GM_ADDR out, uint32_t n)
{
    using namespace AscendC;
    constexpr uint32_t D = 2048, Width = 4*D;
    GlobalTensor<half> streams, gates, dest;
    streams.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    gates.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(logits));
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out));
    TPipe pipe;
    TQue<TPosition::VECIN, 2> input;
    TQue<TPosition::VECOUT, 2> output;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(input, 2, 2*Width*sizeof(half));
    pipe.InitBuffer(output, 2, D*sizeof(half));
    pipe.InitBuffer(buf, 2*Width*sizeof(float));
    auto v = buf.Get<float>();
    auto ones = v[Width];
    Duplicate(ones, 1.f, Width);
    // One incoming token overlaps vector work on the preceding token.
    const uint32_t count = (n+7-GetBlockIdx())/8;
    for (uint32_t i = 0; i <= count; ++i) {
        uint32_t row = i*8+GetBlockIdx();
        if (row < n) {
            auto next = input.AllocTensor<half>();
            DataCopy(next, streams[row*Width], Width);
            DataCopy(next[Width], gates[row*Width], Width);
            input.EnQue(next);
        }
        if (!i) continue;
        auto data = input.DeQue<half>();
        auto activation = data[Width];
        Cast(v, activation, RoundMode::CAST_NONE, Width);
        pipe_barrier(PIPE_V);
        Muls(v, v, -1.f, Width);
        pipe_barrier(PIPE_V);
        Exp(v, v, Width);
        pipe_barrier(PIPE_V);
        Adds(v, v, 1.f, Width);
        pipe_barrier(PIPE_V);
        Div(v, ones, v, Width);
        pipe_barrier(PIPE_V);
        Cast(activation, v, RoundMode::CAST_NONE, Width);
        pipe_barrier(PIPE_V);
        Mul(data, data, activation, Width);
        pipe_barrier(PIPE_V);
        Cast(v, data, RoundMode::CAST_NONE, Width);
        input.FreeTensor(data);
        for (uint32_t j = 1; j < 4; ++j) {
            pipe_barrier(PIPE_V);
            Add(v, v, v[j*D], D);
        }
        pipe_barrier(PIPE_V);
        Muls(v, v, .25f, D);
        pipe_barrier(PIPE_V);
        auto mixed = output.AllocTensor<half>();
        Cast(mixed, v, RoundMode::CAST_NONE, D);
        output.EnQue(mixed);
        auto ready = output.DeQue<half>();
        DataCopy(dest[(row-8)*D], ready, D);
        output.FreeTensor(ready);
    }
}
