// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void hc_mix(GM_ADDR x, GM_ADDR pre, GM_ADDR out, uint32_t n)
{
    using namespace AscendC;
    GlobalTensor<half> streams, logits, result;
    streams.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), n*8192);
    logits.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(pre), n*8192);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), n*2048);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, 16384*sizeof(half));
    pipe.InitBuffer(fb, 16384*sizeof(float));
    auto a = hb.Get<half>();
    auto b = a[8192];
    auto v = fb.Get<float>();
    auto ones = v[8192];
    uint32_t width = n >= 8 ? 2048 : (n >= 4 ? 1024 : (n >= 2 ? 512 : 256));
    uint32_t size = 4*width;
    Duplicate(ones, 1.f, size);
    for (uint32_t offset = GetBlockIdx()*width; offset < n*2048; offset += GetBlockNum()*width) {
        uint32_t base = offset / 2048 * 8192 + offset % 2048;
        for (uint32_t i = 0; i < 4; ++i) {
            DataCopy(a[i*width], streams[base+i*2048], width);
            DataCopy(b[i*width], logits[base+i*2048], width);
        }
        pipe_barrier(PIPE_ALL);
        Cast(v, b, RoundMode::CAST_NONE, size);
        pipe_barrier(PIPE_V);
        Muls(v, v, -1.f, size);
        pipe_barrier(PIPE_V);
        Exp(v, v, size);
        pipe_barrier(PIPE_V);
        Adds(v, v, 1.f, size);
        pipe_barrier(PIPE_V);
        Div(v, ones, v, size);
        pipe_barrier(PIPE_V);
        Cast(b, v, RoundMode::CAST_NONE, size);
        pipe_barrier(PIPE_V);
        Mul(a, a, b, size);
        pipe_barrier(PIPE_V);
        Cast(v, a, RoundMode::CAST_NONE, size);
        // Preserve the left-to-right FP32 sum even when the streams cancel.
        for (uint32_t i = 1; i < 4; ++i) {
            pipe_barrier(PIPE_V);
            Add(v, v, v[i*width], width);
        }
        pipe_barrier(PIPE_V);
        Muls(v, v, .25f, width);
        pipe_barrier(PIPE_V);
        Cast(a, v, RoundMode::CAST_NONE, width);
        pipe_barrier(PIPE_ALL);
        DataCopy(result[offset], a, width);
        pipe_barrier(PIPE_ALL);
    }
}
