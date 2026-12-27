// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void hc_norm(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR update, GM_ADDR gate, GM_ADDR residual,
    GM_ADDR normalized, uint32_t tokens, uint32_t inject)
{
    using namespace AscendC;
    constexpr uint32_t d = 2048;
    GlobalTensor<half> source, gain, values, factors, saved, out;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), tokens * 4 * d);
    gain.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gamma), 4 * d);
    values.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(update), tokens * d);
    factors.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate), tokens * 4);
    saved.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(residual), tokens * 4 * d);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(normalized), tokens * 4 * d);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hbuf, fbuf;
    pipe.InitBuffer(hbuf, 4 * d * sizeof(half));
    pipe.InitBuffer(fbuf, (3 * d + 256) * sizeof(float));
    auto h = hbuf.Get<half>();
    auto data = fbuf.Get<float>();
    auto weights = data[d];
    auto squares = data[2 * d];
    auto total = data[3 * d];
    auto ones = data[3 * d + 64];
    auto tmp = data[3 * d + 128];
    Duplicate(ones, 1.0f, 64);

    for (uint32_t row = GetBlockIdx(); row < tokens * 4; row += GetBlockNum()) {
        DataCopy(h, source[row * d], d);
        DataCopy(h[d], gain[(row % 4) * d], d);
        if (inject) DataCopy(h[2 * d], values[(row / 4) * d], d);
        pipe_barrier(PIPE_ALL);
        if (inject) {
            Muls(h[2 * d], h[2 * d], factors.GetValue(row), d);
            pipe_barrier(PIPE_V);
            Add(h, h, h[2 * d], d);
            pipe_barrier(PIPE_ALL);
            DataCopy(saved[row * d], h, d);
        }
        Cast(data, h, RoundMode::CAST_NONE, 2 * d);
        pipe_barrier(PIPE_V);
        Mul(squares, data, data, d);
        Adds(weights, weights, 1.0f, d);
        // ReduceMean on 310P accumulates 32 successive groups of 64 before
        // reducing adjacent lanes. A fully balanced tree changes the FP32 mean.
        for (uint32_t offset = 64; offset < d; offset += 64) {
            pipe_barrier(PIPE_V);
            Add(squares, squares, squares[offset], 64);
        }
        Duplicate(total, 0.0f, 64);
        pipe_barrier(PIPE_V);
        ReduceSum(total, squares, tmp, 64);
        pipe_barrier(PIPE_V);
        Muls(total, total, 1.0f / 2048.0f, 8);
        pipe_barrier(PIPE_V);
        Adds(total, total, 1.e-6f, 8);
        pipe_barrier(PIPE_V);
        Sqrt(total, total, 8);
        pipe_barrier(PIPE_V);
        Div(total, ones, total, 8);
        pipe_barrier(PIPE_ALL);
        Muls(data, data, total.GetValue(0), d);
        pipe_barrier(PIPE_V);
        Mul(data, data, weights, d);
        pipe_barrier(PIPE_V);
        Cast(h[3 * d], data, RoundMode::CAST_NONE, d);
        pipe_barrier(PIPE_ALL);
        DataCopy(out[row * d], h[3 * d], d);
        pipe_barrier(PIPE_ALL);
    }
}
