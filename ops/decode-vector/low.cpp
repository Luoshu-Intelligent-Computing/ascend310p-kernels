// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void hc_low(
    GM_ADDR low, GM_ADDR inj, GM_ADDR act, GM_ADDR gate, uint32_t n, uint32_t inject)
{
    using namespace AscendC;
    GlobalTensor<half> a, b, y, g;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(low), n*256);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(inj), n*4);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(act), n*256);
    g.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate), n*4);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, 1152*sizeof(half));
    pipe.InitBuffer(fb, 2304*sizeof(float));
    auto x = hb.Get<half>();
    auto num = fb.Get<float>();
    auto den = num[1152];
    uint32_t lowCount = 0;
    for (uint32_t i = GetBlockIdx(); i < n; i += GetBlockNum()) {
        DataCopy(x[lowCount], a[256*i], 256);
        lowCount += 256;
    }
    uint32_t gates = inject && GetBlockIdx() == 0 ? n*4 : 0;
    uint32_t tail = (gates+15)/16*16;
    if (gates && gates == tail) DataCopy(x[lowCount], b, gates);
    else if (gates) {
        // A single-token gate has only eight bytes; never DMA past its end.
        for (uint32_t i = 0; i < tail; ++i)
            x.SetValue(lowCount+i, i < gates ? b.GetValue(i) : half(0));
    }
    uint32_t size = lowCount+tail;
    if (!size) return;
    pipe_barrier(PIPE_ALL);
    Muls(x, x, half(.25f), size);
    pipe_barrier(PIPE_V);
    Cast(num, x, RoundMode::CAST_NONE, size);
    pipe_barrier(PIPE_V);
    Muls(den, num, -1.f, size);
    pipe_barrier(PIPE_V);
    Exp(den, den, size);
    if (gates) Duplicate(num[lowCount], 1.f, tail);
    pipe_barrier(PIPE_V);
    Adds(den, den, 1.f, size);
    pipe_barrier(PIPE_V);
    Div(num, num, den, size);
    pipe_barrier(PIPE_V);
    Cast(x, num, RoundMode::CAST_NONE, size);
    if (gates) {
        pipe_barrier(PIPE_V);
        Muls(x[lowCount], x[lowCount], half(2.f), tail);
    }
    pipe_barrier(PIPE_ALL);
    for (uint32_t i = 0; i < lowCount/256; ++i)
        DataCopy(y[256*(GetBlockIdx()+i*GetBlockNum())], x[256*i], 256);
    if (gates && gates == tail) DataCopy(g, x[lowCount], gates);
    else if (gates)
        for (uint32_t i = 0; i < gates; ++i) g.SetValue(i, x.GetValue(lowCount+i));
}
