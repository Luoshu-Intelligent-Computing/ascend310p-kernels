// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void qsa_pages(
    GM_ADDR kv, GM_ADDR scales, GM_ADDR table, GM_ADDR groups, GM_ADDR positions,
    GM_ADDR out, GM_ADDR valid, uint32_t n, uint32_t heads, uint32_t blocks, uint32_t quant)
{
    using namespace AscendC;
    constexpr uint32_t lanes = 8, tile = lanes*4*1024;
    const uint32_t row = 512*heads, group = 4*row, factors = 8*heads;
    GlobalTensor<int32_t> mapping, ids, slot, mask;
    GlobalTensor<half> bank, output;
    GlobalTensor<int8_t> bytes;
    GlobalTensor<float> gains;
    if (quant) {
        bytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(kv), blocks*16*row);
        gains.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scales), blocks*4*factors);
    } else {
        bank.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(kv), blocks*16*row);
    }
    mapping.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table), blocks);
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(groups), n*512);
    slot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(positions), n);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), n*2051*row);
    mask.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(valid), n*520);

    TPipe pipe;
    TBuf<TPosition::VECCALC> hb, ib, fb, meta;
    pipe.InitBuffer(hb, tile*sizeof(half));
    pipe.InitBuffer(ib, tile);
    pipe.InitBuffer(fb, (4096+lanes*16)*sizeof(float));
    pipe.InitBuffer(meta, (264+512+lanes)*sizeof(int32_t));
    auto data = hb.Get<half>();
    auto raw = ib.Get<int8_t>();
    auto scratch = fb.Get<float>();
    auto scale = scratch[4096];
    auto pages = meta.Get<int32_t>();
    auto picks = pages[264];
    auto bits = picks[512];
    uint32_t aligned = blocks/8*8;
    DataCopy(pages, mapping, aligned);
    pipe_barrier(PIPE_ALL);
    for (uint32_t i = aligned; i < blocks; ++i) pages.SetValue(i, mapping.GetValue(i));

    for (uint32_t t = 0; t < n; ++t) {
        uint32_t pos = uint32_t(slot.GetValue(t));
        uint32_t visible = pos < blocks*16 ? pos+1 : 0;
        uint32_t complete = visible/4;
        DataCopy(picks, ids[t*512], 512);
        pipe_barrier(PIPE_ALL);
        // Each tile owns 32 mask bytes. The final tile has just three KV
        // rows but keeps a full aligned mask write, including zero padding.
        for (uint32_t start = GetBlockIdx()*lanes; start <= 512; start += GetBlockNum()*lanes) {
            bool tail = start == 512;
            uint32_t width = tail ? 1 : lanes;
            for (uint32_t j = 0; j < lanes; ++j) bits.SetValue(j, 0);
            if (tail) Duplicate(data, half(0), 3*row);
            for (uint32_t j = 0; j < width; ++j) {
                uint32_t logical = tail ? complete : uint32_t(picks.GetValue(start+j));
                uint32_t live = tail ? visible%4 : (logical < complete ? 4 : 0);
                if (live) {
                    uint32_t page = uint32_t(pages.GetValue(logical/4));
                    if (page >= blocks) {
                        live = 0;
                    } else {
                        uint32_t physical = page*4 + logical%4;
                        if (quant) {
                            DataCopy(raw[j*group], bytes[physical*group], live*row);
                            DataCopy(scale[j*factors], gains[physical*factors], factors);
                        } else {
                            if (tail) pipe_barrier(PIPE_ALL);
                            DataCopy(data[j*group], bank[physical*group], live*row);
                        }
                    }
                }
                if (!live && !tail) Duplicate(data[j*group], half(0), group);
                int32_t flag = live == 4 ? 0x01010101 : (live == 3 ? 0x010101 : (live == 2 ? 0x0101 : live));
                bits.SetValue(j, flag);
            }
            pipe_barrier(PIPE_ALL);
            DataCopy(mask[t*520+start], bits, lanes);
            if (quant) {
                for (uint32_t j = 0; j < width; ++j) {
                    if (!bits.GetValue(j)) continue;
                    uint32_t count = tail ? visible%4*row : group;
                    auto dst = data[j*group];
                    Cast(dst, raw[j*group], RoundMode::CAST_NONE, count);
                    pipe_barrier(PIPE_V);
                    Cast(scratch, dst, RoundMode::CAST_NONE, count);
                    pipe_barrier(PIPE_V);
                    for (uint32_t k = 0; k < count/256; ++k)
                        Muls(scratch[k*256], scratch[k*256], scale.GetValue(j*factors+k), 256);
                    pipe_barrier(PIPE_V);
                    Cast(dst, scratch, RoundMode::CAST_NONE, count);
                    pipe_barrier(PIPE_V);
                }
                pipe_barrier(PIPE_ALL);
            }
            DataCopy(output[(t*2051+4*start)*row], data, (tail ? 3 : 32)*row);
            pipe_barrier(PIPE_ALL);
        }
    }
}
