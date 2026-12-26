// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void expand_n16(
    GM_ADDR src, GM_ADDR dst, uint32_t experts, uint32_t n, uint32_t k)
{
    using namespace AscendC;
    constexpr uint32_t rows = 256, count = rows * 64;
    GlobalTensor<int8_t> in, out;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(src), experts*n*k/2);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(dst), experts*n*k);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 8*count);
    auto ring = buf.Get<int8_t>();
    auto values = buf.Get<half>()[3*count/2];
    auto offsets = buf.Get<int32_t>()[count];
    auto table = buf.Get<uint16_t>()[3*count];
    auto paired = buf.Get<uint16_t>()[7*count/2];
    constexpr uint32_t pairs = count/2;
    // The m200 vector API lacks int4->half and vector shifts. Use one
    // table lookup per byte, returning two adjacent signed int8 codes.
    for (uint32_t i = 0; i < 256; ++i) {
        const uint32_t lo = (i & 15) | ((i & 8) ? 240 : 0);
        const uint32_t hi = (i >> 4) | ((i & 128) ? 240 : 0);
        table.SetValue(i, static_cast<uint16_t>(lo | (hi << 8)));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    const uint32_t groups = k/64, slabs = n/rows;
    DataCopyParams load{16, 16, static_cast<uint16_t>((groups-1)*16), 0};
    const uint32_t stride = GetBlockNum(), total = experts*slabs*groups;
    // MTE2 reads the next tile, V expands the current tile in place, and
    // MTE3 drains the previous one. A single barrier rotates all three slots.
    for (uint32_t i = 0; ; ++i) {
        const uint32_t next = GetBlockIdx() + i*stride;
        if (next < total)
            DataCopy(ring[(i%3)*count], in[next/groups*rows*k/2 + next%groups*512], load);
        if (i >= 2) {
            const uint32_t prev = next - 2*stride;
            if (prev >= total) break;
            const uint32_t slab = prev/groups;
            const uint32_t base = (slab/slabs*n*k) + prev%groups*64*n + (slab%slabs)*rows*32;
            auto done = ring[((i-2)%3)*count];
            DataCopy(out[base], done, pairs);
            DataCopy(out[base + 32*n], done[pairs], pairs);
        }
        if (i == 0 || next - stride >= total) {
            pipe_barrier(PIPE_ALL);
            continue;
        }
        auto packed = ring[((i-1)%3)*count];
        auto contiguous = packed.ReinterpretCast<int16_t>();
        Cast(values, packed.ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, pairs);
        pipe_barrier(PIPE_V);
        Muls(values, values, static_cast<half>(2), pairs);
        pipe_barrier(PIPE_V);
        Cast(offsets, values, RoundMode::CAST_RINT, pairs);
        pipe_barrier(PIPE_V);
        Gather(paired, table, offsets.ReinterpretCast<uint32_t>(), uint32_t(0), pairs);
        pipe_barrier(PIPE_V);
        // Deinterleave the two K32 blocks in UB before issuing long GM stores.
        for (uint32_t j = 0; j < 2; ++j) {
            Adds(contiguous[j*pairs/2], paired.ReinterpretCast<int16_t>()[j*16],
                 int16_t(0), 128, pairs/256, UnaryRepeatParams{1, 2, 8, 16});
        }
        pipe_barrier(PIPE_ALL);
    }
}
