// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

// QSA reads the odd half of each [query, gate] pair; expert inputs may
// point into different halves of a packed [gate, up] projection.
extern "C" __global__ __aicore__ void decode_activate(
    GM_ADDR a, GM_ADDR b, GM_ADDR out, uint32_t rows, uint32_t d, uint32_t step, uint32_t silu)
{
    using namespace AscendC;
    GlobalTensor<half> gate, up, result;
    uint32_t span = (rows-1)*step+d;
    gate.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(a), silu ? span : rows*step);
    up.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(b), silu ? span : rows*d);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), rows*d);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, 4096*sizeof(half));
    pipe.InitBuffer(fb, 4096*sizeof(float));
    auto x = hb.Get<half>();
    auto y = x[2048];
    auto den = fb.Get<float>();
    auto num = den[2048];
    uint32_t count = rows >= 64 && d == 256 ? 8 : (rows >= 32 ? 4 : (rows >= 16 ? 2 : 1));
    for (uint32_t row = GetBlockIdx()*count; row < rows; row += GetBlockNum()*count) {
        uint32_t actual = rows-row < count ? rows-row : count;
        uint32_t size = d*actual;
        for (uint32_t i = 0; i < actual; ++i) {
            DataCopy(x[i*d], gate[(row+i)*step+(silu ? 0 : d)], d);
            DataCopy(y[i*d], up[(row+i)*(silu ? step : d)], d);
        }
        pipe_barrier(PIPE_ALL);
        Cast(num, x, RoundMode::CAST_NONE, size);
        pipe_barrier(PIPE_V);
        Muls(den, num, -1.f, size);
        pipe_barrier(PIPE_V);
        if (!silu) Duplicate(num, 1.f, size);
        Exp(den, den, size);
        pipe_barrier(PIPE_V);
        Adds(den, den, 1.f, size);
        pipe_barrier(PIPE_V);
        Div(num, num, den, size);
        pipe_barrier(PIPE_V);
        Cast(x, num, RoundMode::CAST_NONE, size);
        pipe_barrier(PIPE_V);
        Mul(x, x, y, size);
        pipe_barrier(PIPE_ALL);
        DataCopy(result[row*d], x, size);
        pipe_barrier(PIPE_ALL);
    }
}
