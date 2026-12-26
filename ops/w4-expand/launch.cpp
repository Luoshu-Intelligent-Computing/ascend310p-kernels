// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>
#include "aclrtlaunch_expand_n16.h"

// Signed pairs [E,N/16,K/64,16,32] -> signed bytes NZ [E,K/32,N,32].
extern "C" int32_t w4_expand_n16_v1(void *stream, const void *src, void *dst,
                                    int64_t experts, int64_t n, int64_t k)
{
    if (experts < 1 || experts > 256 || !((n == 1024 && k == 2048) || (n == 2048 && k == 512))) return -1;
    if (!src || !dst) return -2;
    uintptr_t a = reinterpret_cast<uintptr_t>(src), b = reinterpret_cast<uintptr_t>(dst);
    if (a % 32 || b % 32) return -3;
    const uintptr_t bytes = experts * n * k;
    if (a < b ? b - a < bytes / 2 : a - b < bytes) return -4;
    return aclrtlaunch_expand_n16(8, stream, const_cast<void *>(src), dst,
                                  uint32_t(experts), uint32_t(n), uint32_t(k));
}
