// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

// stride=0: packed QKV -> Q, K, V. Otherwise: core, Z, gamma -> residual projection input.
extern "C" __global__ __aicore__ void gdn_vector(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR dst, uint32_t tokens, uint32_t heads, uint32_t stride)
{
    using namespace AscendC;
    constexpr uint32_t d = 128, tile = 8*d;
    GlobalTensor<half> input, second, third, out;
    uint32_t rows = 2 * heads * tokens;
    uint32_t local = rows / GetBlockNum();
    uint32_t count = local % 8 == 0 ? 8 : (local % 4 == 0 ? 4 : 2);
    uint32_t length = count * d;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(a), (stride ? rows : 2*rows) * d);
    second.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(b),
                           stride ? (tokens-1)*stride + 2*heads*d : rows*d/2);
    third.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(c), stride ? d : rows*d/2);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(dst), rows*d);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, (3*tile+d)*sizeof(half));
    pipe.InitBuffer(fb, (5*tile+128)*sizeof(float));
    auto x = hb.Get<half>();
    auto other = x[tile];
    auto result = x[2*tile];
    auto gamma = x[3*tile];
    auto value = fb.Get<float>();
    auto squares = value[tile];
    auto folded = value[2*tile];
    auto scratch = value[3*tile];
    auto ones = value[4*tile];
    auto totals = value[5*tile];
    Duplicate(ones, 1.f, tile);
    if (stride) DataCopy(gamma, third, d);
    for (uint32_t start = count*GetBlockIdx(); start < rows; start += count*GetBlockNum()) {
        uint32_t token = start / (2*heads), pos = start % (2*heads);
        if (stride) {
            DataCopy(x, input[start*d], length);
            DataCopy(other, second[token*stride+pos*d], length);
        } else {
            uint32_t base = 4*token*heads+pos;
            DataCopy(x, input[base*d], length);
            DataCopy(other, input[(base+2*heads)*d], length);
        }
        pipe_barrier(PIPE_ALL);
        Cast(value, x, RoundMode::CAST_NONE, length);
        if (!stride) DataCopy(out[start*d], other, length);
        Duplicate(totals, 0.f, 64);
        pipe_barrier(PIPE_V);
        Mul(squares, value, value, length);
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < count; ++i)
            Add(folded[64*i], squares[d*i], squares[d*i+64], 64);
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < count; ++i)
            ReduceSum(totals[8*i], folded[64*i], scratch[d*i], 64);
        pipe_barrier(PIPE_V);
        if (stride) {
            Muls(totals, totals, 1.f/128.f, 64);
            Cast(squares, other, RoundMode::CAST_NONE, length);
            pipe_barrier(PIPE_V);
            Muls(squares, squares, -1.f, length);
            pipe_barrier(PIPE_V);
            Exp(squares, squares, length);
            pipe_barrier(PIPE_V);
            Adds(squares, squares, 1.f, length);
            pipe_barrier(PIPE_V);
            Div(squares, ones, squares, length);
        }
        Adds(totals, totals, 1.e-6f, 64);
        pipe_barrier(PIPE_V);
        Sqrt(totals, totals, 64);
        pipe_barrier(PIPE_V);
        Div(totals, ones, totals, 64);
        pipe_barrier(PIPE_ALL);
        for (uint32_t i = 0; i < count; ++i)
            Muls(value[d*i], value[d*i], totals.GetValue(8*i), d);
        pipe_barrier(PIPE_V);
        Cast(result, value, RoundMode::CAST_NONE, length);
        if (stride) {
            // The existing graph rounds RMS and learned gain separately to FP16.
            pipe_barrier(PIPE_V);
            for (uint32_t i = 0; i < count; ++i)
                Mul(result[d*i], result[d*i], gamma, d);
            pipe_barrier(PIPE_V);
            Cast(value, result, RoundMode::CAST_NONE, length);
            pipe_barrier(PIPE_V);
            Mul(value, value, squares, length);
            pipe_barrier(PIPE_V);
            Cast(result, value, RoundMode::CAST_NONE, length);
        }
        pipe_barrier(PIPE_ALL);
        if (stride) DataCopy(out[start*d], result, length);
        else if (pos < heads) DataCopy(second[(token*heads+pos)*d], result, length);
        else DataCopy(third[(token*heads+pos-heads)*d], result, length);
        pipe_barrier(PIPE_ALL);
    }
}
