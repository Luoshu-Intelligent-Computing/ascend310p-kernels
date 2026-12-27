// SPDX-License-Identifier: Apache-2.0
#include "hc_norm.h"
#include "aclrtlaunch_hc_norm.h"

extern "C" int32_t hc_norm_2048_v1(void *stream, const void *x, const void *gamma,
                                   const void *update, const void *gate, void *residual,
                                   void *normalized, int64_t tokens)
{
    if (tokens < 1 || tokens > 32) return -1;
    if (!x || !gamma || !normalized || bool(update) != bool(gate) || bool(update) != bool(residual))
        return -2;
    const uintptr_t n = static_cast<uintptr_t>(tokens);
    const void *p[] = {x, gamma, update, gate, residual, normalized};
    const uintptr_t sizes[] = {16384 * n, 16384, 4096 * n, 8 * n, 16384 * n, 16384 * n};
    for (int i = 0; i < 6; ++i) {
        auto a = reinterpret_cast<uintptr_t>(p[i]);
        if (a % 32) return -3;
        if (i < 4 || !a) continue;
        for (int j = 0; j < i; ++j) {
            if (!p[j]) continue;
            auto b = reinterpret_cast<uintptr_t>(p[j]);
            if (a < b ? b - a < sizes[i] : a - b < sizes[j]) return -4;
        }
    }
    return aclrtlaunch_hc_norm(8, stream, const_cast<void *>(x), const_cast<void *>(gamma),
        const_cast<void *>(update ? update : x), const_cast<void *>(gate ? gate : x),
        residual ? residual : normalized, normalized, uint32_t(n), uint32_t(update != nullptr));
}
