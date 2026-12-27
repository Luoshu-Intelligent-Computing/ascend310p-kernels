// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void moe_router(
    GM_ADDR hidden, GM_ADDR weight, GM_ADDR logits, uint32_t rows)
{
    using namespace AscendC;
    constexpr uint32_t K = 2048, E = 256, T = 16;
    constexpr uint32_t S = 512, Parts = K/S, Tile = T*T;
    GlobalTensor<half> x, w;
    GlobalTensor<float> out;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hidden), rows * K);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weight), E * K);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(logits), rows * E);
    TPipe pipe;
    TBuf<TPosition::A1> left;
    TBuf<TPosition::B1> right;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(left, T*K*sizeof(half));
    pipe.InitBuffer(right, T*K*sizeof(half));
    pipe.InitBuffer(a, T*K*sizeof(half));
    pipe.InitBuffer(b, T*K*sizeof(half));
    pipe.InitBuffer(c, Parts*Tile*sizeof(float));
    pipe.InitBuffer(scratch, T*K*sizeof(half));
    auto a1 = left.Get<half>();
    auto b1 = right.Get<half>();
    auto a2 = a.Get<half>();
    auto b2 = b.Get<half>();
    auto acc = c.Get<float>();
    auto values = scratch.Get<float>();
    LoadData2DParams load;
    load.repeatTimes = K/T;
    load.srcStride = 1;
    load.ifTranspose = false;
    MmadParams mm;
    mm.m = T;
    mm.n = T;
    mm.k = S;
    mm.cmatrixInitVal = true;
    DataCopyEnhancedParams fromCube;
    fromCube.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    for (uint32_t start = 0; start < rows; start += T) {
        uint16_t count = rows - start < T ? rows - start : T;
        if (count < T) {
            auto zeros = scratch.Get<half>();
            Duplicate(zeros, static_cast<half>(0), T*K);
            pipe_barrier(PIPE_ALL);
            DataCopy(a1, zeros, T*K);
            pipe_barrier(PIPE_ALL);
        }
        // Each DMA writes one row into all 128 consecutive 16 x 16 tiles.
        for (uint32_t r = 0; r < count; ++r) {
            DataCopy(a1[r*T], x[(start+r)*K], DataCopyParams{K/T, 1, 0, T-1});
        }
        pipe_barrier(PIPE_ALL);
        LoadData(a2, a1, load);
        for (uint32_t tile = GetBlockIdx(); tile < E/T; tile += GetBlockNum()) {
            DataCopy(b1, w[tile*T*K], T*K);
            pipe_barrier(PIPE_ALL);
            LoadData(b2, b1, load);
            pipe_barrier(PIPE_ALL);
            // FP32 linear on the target reduces four independent K=512 tiles.
            for (uint32_t part = 0; part < Parts; ++part) {
                Mmad(acc[part*Tile], a2[part*S*T], b2[part*S*T], mm);
            }
            pipe_barrier(PIPE_ALL);
            DataCopy(values, acc, DataCopyParams{1, Parts, 0, 0}, fromCube);
            pipe_barrier(PIPE_ALL);
            for (uint32_t part = 1; part < Parts; ++part) {
                Add(values, values, values[part*Tile], Tile);
                pipe_barrier(PIPE_V);
            }
            pipe_barrier(PIPE_ALL);
            DataCopy(out[start*E + tile*T], values, DataCopyParams{count, 2, 0, (E-T)/8});
            pipe_barrier(PIPE_ALL);
        }
    }
}
