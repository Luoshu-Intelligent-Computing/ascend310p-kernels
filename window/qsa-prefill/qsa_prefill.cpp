// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr IsResetLoad3dConfig reset = {true, true};
constexpr uint32_t headDim = 256, scoreDim = 2064, stripe = 128;
constexpr uint32_t selected = 512;
#ifdef QSA_STRIPE_PIPELINE
constexpr bool pipeline = true;
#else
constexpr bool pipeline = false;
#endif

template<bool transpose>
__aicore__ inline void fromNZ(LocalTensor<half> dst, LocalTensor<half> src, int m, int k) {
    LoadData3DParamsV2<half> cfg{};
    cfg.l1H = m / 16;
    cfg.l1W = 16;
    cfg.channelSize = k;
    cfg.mExtension = m;
    cfg.kExtension = k;
    cfg.filterH = cfg.filterW = 1;
    cfg.strideH = cfg.strideW = 1;
    cfg.dilationFilterH = cfg.dilationFilterW = 1;
    cfg.enTranspose = transpose;
    LoadData<half, reset>(dst, src, cfg);
}

// The cube operates on sixteen rows. Only the first eight are query heads.
__aicore__ inline void storeFragment(LocalTensor<float> result, LocalTensor<half> dst, uint16_t cols) {
    LocalTensor<float> tmp(TPosition::VECCALC, 69632, 4096);
    DataCopyEnhancedParams copy;
    copy.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(tmp, result, DataCopyParams{uint16_t(cols / 16), 1, 0, 0}, copy);
    PipeBarrier<PIPE_V>();
    Cast(dst, tmp, RoundMode::CAST_NONE, 16 * cols);
    PipeBarrier<PIPE_V>();
}

template<bool pv>
__aicore__ inline void run(GlobalTensor<half> input, GlobalTensor<half> bank,
                           GlobalTensor<int32_t> picks, GlobalTensor<half> output,
                           uint32_t n, uint32_t first) {
    constexpr uint16_t inWidth = pv ? scoreDim : headDim;
    constexpr uint16_t outWidth = pv ? headDim : scoreDim;
    LocalTensor<int32_t> ids(TPosition::VECCALC, 0, selected);
    LocalTensor<half> packed(TPosition::VECCALC, 86016, 16 * outWidth);
    LocalTensor<half> x(TPosition::A1, 0, 16 * inWidth);
    LocalTensor<half> history(TPosition::B1, 98304, stripe * headDim);
    LocalTensor<half> a(TPosition::A2, 0, 4096);
    LocalTensor<half> b(TPosition::B2, 0, stripe * headDim);
    LocalTensor<float> acc(TPosition::CO1, 0, 4096);

    for (uint32_t row = GetBlockIdx(); row < n; row += GetBlockNum()) {
        const uint32_t pos = first + row;
        DataCopy(ids, picks[row * selected], selected);
        for (uint32_t h = 0; h < 8; ++h)
            DataCopy(x[h * 16], input[(row * 8 + h) * inWidth], DataCopyParams{inWidth / 16, 1, 0, 15});
        PipeBarrier<PIPE_ALL>();
        if constexpr (!pv) fromNZ<false>(a, x, 16, headDim);

        for (uint32_t col = 0; col < scoreDim; col += stripe) {
            const bool tail = col == 4 * selected;
            const uint16_t width = tail ? 16 : stripe;
            // L1 can be filled again as soon as L0 has consumed the stripe.
            if constexpr (pipeline) {
                if (col) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            }
            // The extra three groups in the last cube never address future storage.
            for (uint32_t j = 0; j < width / 4; ++j) {
                uint32_t group = tail ? pos / 4 : uint32_t(ids.GetValue(col / 4 + j));
                if (!tail && group >= (pos + 1) / 4) group = 0;
                DataCopy(history[j * 64], bank[group * 1024], DataCopyParams{16, 4, 0, uint16_t(width - 4)});
            }
            if constexpr (pipeline) {
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                if (col) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            } else {
                PipeBarrier<PIPE_ALL>();
            }
            if constexpr (pv) {
                fromNZ<false>(a, x[col * 16], 16, width);
                fromNZ<true>(b, history, width, headDim);
            } else {
                LoadData2DParams load{};
                load.repeatTimes = width;
                load.srcStride = 1;
                LoadData(b, history, load);
            }
            if constexpr (pipeline) {
                if (!tail) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                if (!pv && col) WaitFlag<HardEvent::V_M>(EVENT_ID0);
            } else {
                PipeBarrier<PIPE_ALL>();
            }
            MmadParams mul;
            mul.m = 16;
            mul.n = pv ? headDim : width;
            mul.k = pv ? width : headDim;
            mul.cmatrixInitVal = !pv || col == 0;
            Mmad(acc, a, b, mul);
            if constexpr (pipeline) {
                if (!tail) SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                if (!pv || tail) {
                    SetFlag<HardEvent::M_V>(EVENT_ID0);
                    WaitFlag<HardEvent::M_V>(EVENT_ID0);
                }
            } else {
                PipeBarrier<PIPE_ALL>();
            }
            if constexpr (!pv) storeFragment(acc, packed[col * 16], width);
            if constexpr (pipeline && !pv) {
                if (!tail) SetFlag<HardEvent::V_M>(EVENT_ID0);
            }
        }
        if constexpr (pv) storeFragment(acc, packed, headDim);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t h = 0; h < 8; ++h)
            DataCopy(output[(row * 8 + h) * outWidth], packed[h * 16], DataCopyParams{outWidth / 16, 1, 15, 0});
        PipeBarrier<PIPE_ALL>();
    }
}
}

extern "C" __global__ __aicore__ void qsa_prefill_device(
    GM_ADDR x, GM_ADDR kv, GM_ADDR groups, GM_ADDR y, uint32_t rows, uint32_t first, uint32_t pv) {
    GlobalTensor<half> input, bank, output;
    GlobalTensor<int32_t> picks;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    bank.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(kv));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));
    picks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(groups));
    if (pv) run<true>(input, bank, picks, output, rows, first);
    else run<false>(input, bank, picks, output, rows, first);
}
