// SPDX-License-Identifier: Apache-2.0
#include "prefill_hc.h"
#include "aclrtlaunch_hcrow_norm.h"
#include "aclrtlaunch_hcrow_mix.h"
#ifdef HC_ROW_PIPELINE
#include "aclrtlaunch_hcrow_pipeline.h"
#endif

namespace {
struct Buffer {
    const void *data;
    int64_t elements;
};

template<int N>
int32_t check(const Buffer (&buffers)[N], int inputCount)
{
    for (int i = 0; i < N; ++i) {
        if (!buffers[i].elements) continue;
        auto a = uintptr_t(buffers[i].data);
        if (!a) return -2;
        if (a % 32) return -3;
        if (i < inputCount) continue;
        for (int j = 0; j < i; ++j) {
            if (!buffers[j].elements) continue;
            auto b = uintptr_t(buffers[j].data);
            if ((a < b ? b-a : a-b) < uintptr_t(2*buffers[a < b ? i : j].elements)) return -4;
        }
    }
    return 0;
}

void *addr(const void *p) { return const_cast<void *>(p); }
}

static int32_t norm(void *stream, const void *x, const void *gamma, const void *update,
                    const void *gate, void *saved, void *normalized, int64_t n, bool pipeline)
{
    if (n < 8 || n > 4096) return -1;
    if (bool(update) != bool(gate) || bool(update) != bool(saved)) return -2;
    int64_t k = update ? n : 0;
    int32_t rc = check<6>({{x,8192*n}, {gamma,8192}, {update,2048*k}, {gate,4*k},
                           {saved,8192*k}, {normalized,8192*n}}, 4);
    if (rc) return rc;
#ifdef HC_ROW_PIPELINE
    if (pipeline && n >= 128)
        return aclrtlaunch_hcrow_pipeline(8, stream, addr(x), addr(gamma), addr(update ? update : x),
                                           addr(gate ? gate : x), saved ? saved : normalized, normalized,
                                           uint32_t(n), uint32_t(update != nullptr));
#endif
    return aclrtlaunch_hcrow_norm(8, stream, addr(x), addr(gamma), addr(update ? update : x),
                                   addr(gate ? gate : x), saved ? saved : normalized, normalized,
                                   uint32_t(n), uint32_t(update != nullptr));
}

extern "C" int32_t prefill_hc_norm_v1(void *stream, const void *x, const void *gamma, const void *update,
                                      const void *gate, void *saved, void *normalized, int64_t n)
{
    return norm(stream, x, gamma, update, gate, saved, normalized, n, true);
}

#ifdef HC_ROW_PIPELINE
// Allow same-process paired measurements without loading conflicting device libraries.
extern "C" int32_t prefill_hc_norm_reference(void *stream, const void *x, const void *gamma, const void *update,
                                             const void *gate, void *saved, void *normalized, int64_t n)
{
    return norm(stream, x, gamma, update, gate, saved, normalized, n, false);
}
#endif

extern "C" int32_t prefill_hc_mix_v1(void *stream, const void *normalized, const void *logits,
                                     void *mixed, int64_t n)
{
    if (n < 8 || n > 4096) return -1;
    int32_t rc = check<3>({{normalized,8192*n}, {logits,8192*n}, {mixed,2048*n}}, 2);
    if (rc) return rc;
    return aclrtlaunch_hcrow_mix(8, stream, addr(normalized), addr(logits), mixed, uint32_t(n));
}
