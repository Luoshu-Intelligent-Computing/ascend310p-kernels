// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void hcrow_norm(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR update, GM_ADDR gate, GM_ADDR residual,
    GM_ADDR normalized, uint32_t n, uint32_t inject)
{
    using namespace AscendC;
    // Process four tokens of one stream together. Reuse its gain for the whole prefix.
    constexpr uint32_t D = 2048, B = 4, Tile = B*D;
    const uint32_t lane = GetBlockIdx() % 4;
    GlobalTensor<half> src, gain, values, gates, out, saved;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    gain.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gamma));
    values.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(update));
    gates.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(normalized));
    saved.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(residual));
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, (3*Tile+4*4096)*sizeof(half));
    pipe.InitBuffer(fb, (2*Tile+D+256)*sizeof(float));
    auto raw = hb.Get<half>();
    auto delta = raw[Tile];
    auto result = raw[2*Tile];
    auto factors = raw[3*Tile];
    auto rows = fb.Get<float>();
    auto work = rows[Tile];
    auto weight = work[Tile];
    auto sums = weight[D];
    auto ones = sums[64];
    auto tmp = sums[128];
    DataCopy(raw, gain[lane*D], D);
    if (inject) DataCopy(factors, gates, n/4*16);
    pipe_barrier(PIPE_ALL);
    Cast(weight, raw, RoundMode::CAST_NONE, D);
    Duplicate(ones, 1.f, 64);
    pipe_barrier(PIPE_V);
    Adds(weight, weight, 1.f, D);
    pipe_barrier(PIPE_ALL);
    for (uint32_t t = (GetBlockIdx()/4)*B; t < n; t += 2*B) {
        const uint16_t m = n-t < B ? n-t : B;
        const DataCopyParams gather{m, D/16, 3*D/16, 0}, scatter{m, D/16, 0, 3*D/16};
        uint32_t first = (t*4+lane)*D;
        if (m < B) {
            Duplicate(raw, half(0), Tile);
            if (inject) Duplicate(delta, half(0), Tile);
            pipe_barrier(PIPE_ALL);
        }
        DataCopy(raw, src[first], gather);
        if (inject) DataCopy(delta, values[t*D], m*D);
        pipe_barrier(PIPE_ALL);
        if (inject) {
            // Fewer than four gates do not fill a 32-byte DMA unit.
            for (uint32_t i = 0; i < m; ++i) {
                uint32_t idx = (t+i)*4+lane;
                half factor = m == B ? factors.GetValue(idx) : gates.GetValue(idx);
                Muls(delta[i*D], delta[i*D], factor, D);
            }
            pipe_barrier(PIPE_V);
            Add(raw, raw, delta, Tile);
            pipe_barrier(PIPE_ALL);
            DataCopy(saved[first], raw, scatter);
        }
        // Interleave the four rows at 64-float boundaries. This makes one
        // vector add advance all four independent left-to-right reductions.
        for (uint32_t i = 0; i < B; ++i)
            Cast(rows[i*64], raw[i*D], RoundMode::CAST_NONE, uint64_t(64), uint8_t(32), {1,1,B*8,4});
        pipe_barrier(PIPE_V);
        Mul(work, rows, rows, Tile);
        Duplicate(sums, 0.f, 64);
        for (uint32_t j = 1; j < 32; ++j) {
            pipe_barrier(PIPE_V);
            Add(work, work, work[j*B*64], B*64);
        }
        for (uint32_t i = 0; i < B; ++i) {
            pipe_barrier(PIPE_V);
            ReduceSum(sums[i*8], work[i*64], tmp, 64);
        }
        pipe_barrier(PIPE_V);
        Muls(sums, sums, 1.f/2048.f, B*8);
        pipe_barrier(PIPE_V);
        Adds(sums, sums, 1.e-6f, B*8);
        pipe_barrier(PIPE_V);
        Sqrt(sums, sums, B*8);
        pipe_barrier(PIPE_V);
        Div(sums, ones, sums, B*8);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < B; ++i)
            Muls(work[i*D], rows[i*64], sums.GetValue(i*8), uint64_t(64), uint8_t(32), {1,1,8,B*8});
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < B; ++i)
            Mul(work[i*D], work[i*D], weight, D);
        pipe_barrier(PIPE_V);
        Cast(result, work, RoundMode::CAST_NONE, Tile);
        pipe_barrier(PIPE_ALL);
        DataCopy(out[first], result, scatter);
        pipe_barrier(PIPE_ALL);
    }
}
