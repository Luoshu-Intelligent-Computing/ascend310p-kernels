// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
template<bool finish>
__aicore__ inline void run(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR dst, uint32_t n, uint32_t heads)
{
    constexpr uint32_t tile = 32*128;
    const uint8_t rows = 2*heads;
    const uint32_t length = rows*128;
    GlobalTensor<half> input, second, third, out;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(a), (finish ? n : 2*n)*length);
    second.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(b), finish ? n*length : n*length/2);
    third.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(c), finish ? 128 : n*length/2);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(dst), n*length);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, (6*tile+128)*sizeof(half));
    pipe.InitBuffer(fb, (4*tile+512)*sizeof(float));
    auto ring = hb.Get<half>();
    auto gamma = ring[6*tile];
    auto value = fb.Get<float>();
    auto work = value[tile];
    auto folded = value[2*tile];
    auto ones = value[3*tile];
    auto totals = value[4*tile];
    auto factors = totals[64];
    Duplicate(ones, 1.f, finish ? length : 64);
    if constexpr (finish) DataCopy(gamma, third, 128);
    const uint32_t stride = GetBlockNum();
    for (uint32_t i = 0; ; ++i) {
        // Rotate three token buffers. No read, write or vector op shares a slot.
        const uint32_t next = GetBlockIdx() + i*stride;
        if (next < n) {
            auto load = ring[(i%3)*2*tile];
            if constexpr (finish) {
                DataCopy(load, input[next*length], length);
                DataCopy(load[tile], second[next*length], length);
            } else {
                DataCopy(load, input[next*2*length], length);
                DataCopy(load[tile], input[next*2*length+length], length);
            }
        }
        if (i >= 2) {
            const uint32_t prev = next-2*stride;
            if (prev >= n) break;
            auto store = ring[((i-2)%3)*2*tile];
            if constexpr (finish) {
                DataCopy(out[prev*length], store, length);
            } else {
                DataCopy(second[prev*length/2], store, length/2);
                DataCopy(third[prev*length/2], store[length/2], length/2);
                DataCopy(out[prev*length], store[tile], length);
            }
        }
        if (i && next-stride < n) {
            auto x = ring[((i-1)%3)*2*tile];
            Cast(value, x, RoundMode::CAST_NONE, length);
            pipe_barrier(PIPE_V);
            Mul(work, value, value, length);
            pipe_barrier(PIPE_V);
            // Fold halves before the tree reduction, preserving the FP32 sum order.
            Add(folded, work, work[64], 64, rows, BinaryRepeatParams{1,1,1,8,16,16});
            pipe_barrier(PIPE_V);
            WholeReduceSum(totals, folded, 64, rows, 1, 1, 8);
            pipe_barrier(PIPE_V);
            if constexpr (finish) {
                Muls(totals, totals, 1.f/128.f, rows);
                Cast(work, x[tile], RoundMode::CAST_NONE, length);
                pipe_barrier(PIPE_V);
                Muls(work, work, -1.f, length);
                pipe_barrier(PIPE_V);
                Exp(work, work, length);
                pipe_barrier(PIPE_V);
                Adds(work, work, 1.f, length);
                pipe_barrier(PIPE_V);
                Div(work, ones, work, length);
            }
            Adds(totals, totals, 1.e-6f, rows);
            pipe_barrier(PIPE_V);
            Sqrt(totals, totals, rows);
            pipe_barrier(PIPE_V);
            Div(totals, ones, totals, rows);
            pipe_barrier(PIPE_V);
            Brcb(factors, totals, rows/8, BrcbRepeatParams{1,8});
            pipe_barrier(PIPE_V);
            for (uint32_t j = 0; j < 128; j += 64)
                Mul(value[j], value[j], factors, 64, rows, BinaryRepeatParams{1,1,0,16,16,1});
            pipe_barrier(PIPE_V);
            Cast(x, value, RoundMode::CAST_NONE, length);
            if constexpr (finish) {
                pipe_barrier(PIPE_V);
                Mul(x, x, gamma, 128, rows, BinaryRepeatParams{1,1,1,8,8,0});
                pipe_barrier(PIPE_V);
                Cast(value, x, RoundMode::CAST_NONE, length);
                pipe_barrier(PIPE_V);
                Mul(value, value, work, length);
                pipe_barrier(PIPE_V);
                Cast(x, value, RoundMode::CAST_NONE, length);
            }
        }
        pipe_barrier(PIPE_ALL);
    }
}
}

extern "C" __global__ __aicore__ void gdn_prefill(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR dst,
                                                 uint32_t n, uint32_t heads, uint32_t finish)
{
    if (finish) run<true>(a, b, c, dst, n, heads);
    else run<false>(a, b, c, dst, n, heads);
}
