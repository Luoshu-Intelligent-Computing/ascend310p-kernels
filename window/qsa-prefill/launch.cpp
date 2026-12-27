// SPDX-License-Identifier: Apache-2.0
#include "qsa_prefill.h"
#include "aclrtlaunch_qsa_prefill_device.h"

namespace {
int32_t launch(void *stream, const void *x, const void *kv, const void *ids, void *out,
               int64_t rows, int64_t groups, int64_t first, bool pv) {
    if (rows < 32 || rows > 4096 || rows % 32 || groups < 520 || groups > 24576 ||
        first < 2048 || first > groups * 4 - rows) return -1;
    if (!stream || !x || !kv || !ids || !out) return -2;
    const uintptr_t addr[] = {uintptr_t(x), uintptr_t(kv), uintptr_t(ids), uintptr_t(out)};
    const uintptr_t n = rows;
    const uintptr_t size[] = {n*16*(pv ? 2064 : 256), uintptr_t(groups)*2048,
                              n*2048, n*16*(pv ? 256 : 2064)};
    for (int i = 0; i < 4; ++i) {
        if (addr[i] % 32 || addr[i] > UINTPTR_MAX - size[i]) return -3;
        for (int j = 0; j < i; ++j)
            if (addr[i] < addr[j] + size[j] && addr[j] < addr[i] + size[i]) return -4;
    }
    return aclrtlaunch_qsa_prefill_device(8, stream, const_cast<void *>(x), const_cast<void *>(kv),
                                          const_cast<void *>(ids), out, uint32_t(rows), uint32_t(first), uint32_t(pv));
}
}

extern "C" int32_t qsa_prefill_qk_256_v1(void *s, const void *q, const void *k, const void *ids,
                                         void *out, int64_t n, int64_t groups, int64_t first) {
    return launch(s, q, k, ids, out, n, groups, first, false);
}

extern "C" int32_t qsa_prefill_pv_256_v1(void *s, const void *p, const void *v, const void *ids,
                                         void *out, int64_t n, int64_t groups, int64_t first) {
    return launch(s, p, v, ids, out, n, groups, first, true);
}
