// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void qsa_rotate(
    GM_ADDR qg, GM_ADDR k, GM_ADDR q_gain, GM_ADDR k_gain, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR q_out, GM_ADDR k_out, uint32_t n, uint32_t heads)
{
    using namespace AscendC;
    GlobalTensor<half> queries, keys, gq, gk, c, s, qo, ko;
    queries.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(qg), n*heads*4096);
    keys.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(k), n*heads*256);
    gq.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(q_gain), 256);
    gk.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(k_gain), 256);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(cos), n*64);
    s.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(sin), n*64);
    qo.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(q_out), n*heads*2048);
    ko.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(k_out), n*heads*256);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, fb;
    pipe.InitBuffer(hb, 1024*sizeof(half));
    pipe.InitBuffer(fb, 1536*sizeof(float));
    auto x = hb.Get<half>();
    auto angles = x[256];
    auto other = x[384];
    auto gains = x[512];
    auto v = fb.Get<float>();
    auto y = v[256];
    auto scales = v[512];
    auto total = v[1024];
    auto ones = v[1088];
    auto scratch = v[1152];
    DataCopy(gains, gq, 256);
    DataCopy(gains[256], gk, 256);
    Duplicate(ones, 1.f, 64);
    pipe_barrier(PIPE_ALL);
    Cast(scales, gains, RoundMode::CAST_NONE, 512);
    for (uint32_t row = GetBlockIdx(); row < 9*n*heads; row += GetBlockNum()) {
        bool key = row >= 8*n*heads;
        uint32_t index = key ? row-8*n*heads : row;
        uint32_t token = index/(key ? heads : 8*heads);
        if (key) DataCopy(x, keys[index*256], 256);
        else DataCopy(x, queries[index*512], 256);
        DataCopy(angles, c[token*64], 64);
        DataCopy(angles[64], s[token*64], 64);
        pipe_barrier(PIPE_ALL);
        Cast(v, x, RoundMode::CAST_NONE, 256);
        Duplicate(total, 0.f, 64);
        pipe_barrier(PIPE_V);
        Mul(y, v, v, 256);
        pipe_barrier(PIPE_V);
        Add(y, y, y[128], 128);
        pipe_barrier(PIPE_V);
        Add(y, y, y[64], 64);
        pipe_barrier(PIPE_V);
        ReduceSum(total, y, scratch, 64);
        pipe_barrier(PIPE_V);
        Muls(total, total, 1.f/256.f, 8);
        pipe_barrier(PIPE_V);
        Adds(total, total, 1.e-6f, 8);
        pipe_barrier(PIPE_V);
        Sqrt(total, total, 8);
        pipe_barrier(PIPE_V);
        Div(total, ones, total, 8);
        pipe_barrier(PIPE_ALL);
        Muls(v, v, total.GetValue(0), 256);
        pipe_barrier(PIPE_V);
        Mul(v, v, scales[key ? 256 : 0], 256);
        pipe_barrier(PIPE_V);
        Cast(x, v, RoundMode::CAST_NONE, 256);
        pipe_barrier(PIPE_V);
        // Only the first quarter rotates. Preserve both FP16 products.
        Muls(other, x[32], half(-1.f), 32);
        Mul(other[32], x, angles[96], 32);
        pipe_barrier(PIPE_V);
        Mul(other, other, angles[64], 32);
        Mul(x, x, angles, 64);
        pipe_barrier(PIPE_V);
        Add(x, x, other, 64);
        pipe_barrier(PIPE_ALL);
        if (key) DataCopy(ko[index*256], x, 256);
        else DataCopy(qo[index*256], x, 256);
        pipe_barrier(PIPE_ALL);
    }
}
