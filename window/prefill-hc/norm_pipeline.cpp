// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void hcrow_pipeline(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR update, GM_ADDR gate, GM_ADDR residual,
    GM_ADDR normalized, uint32_t n, uint32_t inject)
{
    using namespace AscendC;
    constexpr uint32_t D = 2048, W = 4*D;
    GlobalTensor<half> src, gain, values, gates, out, saved;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), n*W);
    gain.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gamma), W);
    values.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(update), n*D);
    gates.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate), n*4);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(normalized), n*W);
    saved.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(residual), n*W);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, (6*W+256)*sizeof(half));
    pipe.InitBuffer(fb, (3*W+192)*sizeof(float));
    auto ring = hb.Get<half>();
    auto gates16 = ring[6*W];
    auto v = fb.Get<float>();
    auto work = v[W];
    auto weight = v[2*W];
    auto sums = v[3*W];
    auto ones = sums[64];
    auto broadcast = sums[128];
    DataCopy(ring, gain, W);
    Duplicate(ones, 1.f, 64);
    pipe_barrier(PIPE_ALL);
    Cast(weight, ring, RoundMode::CAST_NONE, W);
    pipe_barrier(PIPE_V);
    Adds(weight, weight, 1.f, W);
    pipe_barrier(PIPE_ALL);
    uint32_t stride = GetBlockNum();
    for (uint32_t i = 0; ; ++i) {
        uint32_t next = GetBlockIdx()+i*stride;
        if (next < n) {
            auto load = ring[(i%3)*2*W];
            DataCopy(load, src[next*W], W);
            if (inject) {
                DataCopy(load[W], values[next*D], D);
                if (next < n/4*4) DataCopy(load[W+D], gates[next/4*16], 16);
            }
        }
        if (i >= 2) {
            uint32_t prev = next-2*stride;
            if (prev >= n) break;
            auto store = ring[((i-2)%3)*2*W];
            if (inject) DataCopy(saved[prev*W], store, W);
            DataCopy(out[prev*W], store[W], W);
        }
        if (i && next-stride < n) {
            auto raw = ring[((i-1)%3)*2*W];
            auto delta = raw[W];
            if (inject) {
                uint32_t t = next-stride;
                auto scaled = work.ReinterpretCast<half>();
                if (t < n/4*4) {
                    Brcb(gates16, delta[D], 2, BrcbRepeatParams{1,8});
                    pipe_barrier(PIPE_V);
                    for (uint32_t j = 0; j < 4; ++j)
                        Mul(scaled[j*D], delta, gates16[(t%4*4+j)*16], 128, 16,
                            BinaryRepeatParams{1,1,0,8,8,0});
                } else {
                    for (uint32_t j = 0; j < 4; ++j)
                        Muls(scaled[j*D], delta, gates.GetValue(t*4+j), D);
                }
                pipe_barrier(PIPE_V);
                Add(raw, raw, scaled, W);
                pipe_barrier(PIPE_V);
            }
            // Advance all four streams together with the original 32x64 order.
            for (uint32_t j = 0; j < 4; ++j)
                Cast(v[j*64], raw[j*D], RoundMode::CAST_NONE, uint64_t(64), uint8_t(32), {1,1,32,4});
            pipe_barrier(PIPE_V);
            Mul(work, v, v, W);
            Duplicate(sums, 1.f, 8);
            for (uint32_t j = 1; j < 32; ++j) {
                pipe_barrier(PIPE_V);
                Add(work, work, work[j*256], 256);
            }
            pipe_barrier(PIPE_V);
            WholeReduceSum(sums, work, 64, 4, 1, 1, 8);
            pipe_barrier(PIPE_V);
            Muls(sums, sums, 1.f/2048.f, 8);
            pipe_barrier(PIPE_V);
            Adds(sums, sums, 1.e-6f, 8);
            pipe_barrier(PIPE_V);
            Sqrt(sums, sums, 8);
            pipe_barrier(PIPE_V);
            Div(sums, ones, sums, 8);
            pipe_barrier(PIPE_V);
            Brcb(broadcast, sums, 1, BrcbRepeatParams{1,8});
            pipe_barrier(PIPE_V);
            for (uint32_t j = 0; j < 4; ++j)
                Mul(work[j*D], v[j*64], broadcast[j*8], 64, 32, BinaryRepeatParams{1,1,0,8,32,0});
            pipe_barrier(PIPE_V);
            Mul(work, work, weight, W);
            pipe_barrier(PIPE_V);
            Cast(delta, work, RoundMode::CAST_NONE, W);
        }
        pipe_barrier(PIPE_ALL);
    }
}
