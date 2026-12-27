// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void merge_top8(
    GM_ADDR routed, GM_ADDR order, GM_ADDR weights, GM_ADDR shared, GM_ADDR gate, GM_ADDR result,
    uint32_t tokens, uint32_t indexed)
{
    using namespace AscendC;
    constexpr uint32_t width = 2048;
    GlobalTensor<half> rows, common, factors;
    GlobalTensor<float> scores, out;
    GlobalTensor<int32_t> source;
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(routed), tokens * 8 * width);
    common.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(shared), tokens * width);
    factors.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate), tokens);
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights), tokens * 8);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(result), tokens * width);
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(order), tokens * 8);

    // Use all eight cores even for one token. Each tile includes all nine contributions.
    const uint32_t parts = tokens == 1 ? 8 : (tokens < 4 ? 4 : (tokens < 8 ? 2 : 1));
    const uint32_t tile = width / parts;
    TPipe pipe;
    TBuf<TPosition::VECCALC> input, work;
    pipe.InitBuffer(input, 9 * tile * sizeof(half));
    pipe.InitBuffer(work, 9 * tile * sizeof(float));
    auto h = input.Get<half>();
    auto f = work.Get<float>();

    for (uint32_t task = GetBlockIdx(); task < tokens * parts; task += GetBlockNum()) {
        const uint32_t token = task / parts;
        const uint32_t start = (task % parts) * tile;
        bool valid = true;
        for (uint32_t j = 0; j < 8; ++j) {
            uint32_t index = token * 8 + j;
            if (indexed) index = static_cast<uint32_t>(source.GetValue(index));
            if (index >= tokens * 8) {
                valid = false;
                index = 0;
            }
            DataCopy(h[j * tile], rows[index * width + start], tile);
        }
        DataCopy(h[8 * tile], common[token * width + start], tile);
        pipe_barrier(PIPE_ALL);
        if (!valid) {
            Duplicate(f.ReinterpretCast<int32_t>(), int32_t(0x7fc00000), tile);
        } else {
            Cast(f, h, RoundMode::CAST_NONE, 9 * tile);
            pipe_barrier(PIPE_V);
            for (uint32_t j = 0; j < 8; ++j) {
                Muls(f[j * tile], f[j * tile], scores.GetValue(token * 8 + j), tile);
            }
            Muls(f[8 * tile], f[8 * tile], static_cast<float>(factors.GetValue(token)), tile);
            // Match the order of torch.sum(dim=1), including the final shared add.
            for (uint32_t j = 1; j <= 8; ++j) {
                pipe_barrier(PIPE_V);
                Add(f, f, f[j * tile], tile);
            }
        }
        pipe_barrier(PIPE_ALL);
        DataCopy(out[token * width + start], f, tile);
        pipe_barrier(PIPE_ALL);
    }
}
