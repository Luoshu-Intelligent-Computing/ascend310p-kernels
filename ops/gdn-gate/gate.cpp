// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void gdn_gate(
    GM_ADDR b, GM_ADDR a, GM_ADDR bias, GM_ADDR rate, GM_ADDR beta, GM_ADDR g,
    uint32_t tokens, uint32_t h, uint32_t stride)
{
    using namespace AscendC;
    GlobalTensor<half> bin, ain, delta, bout;
    GlobalTensor<float> scale, gout;
    const uint32_t span = (tokens-1)*stride + h;
    bin.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(b), span);
    ain.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(a), span);
    delta.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(bias), h);
    scale.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rate), h);
    bout.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(beta), tokens*h);
    gout.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g), tokens*h);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    constexpr uint32_t w = 32;
    pipe.InitBuffer(hb, 4*w*sizeof(half));
    pipe.InitBuffer(fb, 10*w*sizeof(float));
    auto b16 = hb.Get<half>();
    auto a16 = b16[w];
    auto d16 = b16[2*w];
    auto result = b16[3*w];
    auto x = fb.Get<float>();
    auto y = x[w];
    auto d = x[2*w];
    auto r = x[3*w];
    auto one = x[4*w];
    auto z = x[5*w];
    auto u = x[6*w];
    auto diff = x[7*w];
    auto ln = x[8*w];
    auto tail = x[9*w];
    DataCopy(d16, delta, h);
    DataCopy(r, scale, h);
    Duplicate(one, 1.f, h);
    pipe_barrier(PIPE_ALL);
    Cast(d, d16, RoundMode::CAST_NONE, h);
    for (uint32_t i = GetBlockIdx(); i < tokens; i += GetBlockNum()) {
        DataCopy(b16, bin[i*stride], h);
        DataCopy(a16, ain[i*stride], h);
        pipe_barrier(PIPE_ALL);
        Cast(x, a16, RoundMode::CAST_NONE, h);
        Cast(y, b16, RoundMode::CAST_NONE, h);
        pipe_barrier(PIPE_V);
        Add(x, x, d, h);
        Muls(y, y, -1.f, h);
        pipe_barrier(PIPE_V);
        Mins(z, x, 20.f, h);
        Adds(tail, x, -20.f, h);
        Exp(y, y, h);
        pipe_barrier(PIPE_V);
        Exp(z, z, h);
        Maxs(tail, tail, 0.f, h);
        Adds(y, y, 1.f, h);
        pipe_barrier(PIPE_V);
        Adds(u, z, 1.f, h);
        Div(y, one, y, h);
        pipe_barrier(PIPE_V);
        Adds(diff, u, -1.f, h);
        Ln(ln, u, h);
        Cast(result, y, RoundMode::CAST_NONE, h);
        pipe_barrier(PIPE_V);
        // Compensate rounding in 1+z. If u == 1 both factors use the same
        // power of two, so the product recovers z instead of dropping to 0.
        constexpr float floor = 1.f/16777216.f;
        Maxs(diff, diff, floor, h);
        Maxs(ln, ln, floor, h);
        pipe_barrier(PIPE_V);
        Div(diff, z, diff, h);
        pipe_barrier(PIPE_V);
        Mul(ln, ln, diff, h);
        pipe_barrier(PIPE_V);
        Add(ln, ln, tail, h);
        pipe_barrier(PIPE_V);
        Mul(ln, ln, r, h);
        pipe_barrier(PIPE_ALL);
        DataCopy(bout[i*h], result, h);
        DataCopy(gout[i*h], ln, h);
        pipe_barrier(PIPE_ALL);
    }
}
