// SPDX-License-Identifier: Apache-2.0
#include "decode_vector.h"
#include "aclrtlaunch_hc_mix.h"
#include "aclrtlaunch_hc_low.h"
#include "aclrtlaunch_qsa_rotate.h"
#include "aclrtlaunch_decode_activate.h"

namespace {
struct Span {
    const void *ptr;
    int64_t elements;
};

template <int N>
int32_t check(const Span (&args)[N], int firstOutput)
{
    for (int i = 0; i < N; ++i) {
        if (!args[i].elements) continue;
        if (!args[i].ptr) return -2;
        auto a = reinterpret_cast<uintptr_t>(args[i].ptr);
        if (a % 32) return -3;
        if (i < firstOutput) continue;
        for (int j = 0; j < i; ++j) {
            if (!args[j].elements) continue;
            auto b = reinterpret_cast<uintptr_t>(args[j].ptr);
            if (a < b ? b-a < 2*uintptr_t(args[i].elements) : a-b < 2*uintptr_t(args[j].elements))
                return -4;
        }
    }
    return 0;
}

void *addr(const void *x) { return const_cast<void *>(x); }
}  // namespace

extern "C" int32_t hc_mix_2048_v1(void *stream, const void *x, const void *pre, void *out, int64_t n)
{
    if (n < 1 || n > 32) return -1;
    int rc = check<3>({{x, n*8192}, {pre, n*8192}, {out, n*2048}}, 2);
    if (rc) return rc;
    return aclrtlaunch_hc_mix(8, stream, addr(x), addr(pre), out, uint32_t(n));
}

extern "C" int32_t hc_low_256_v1(void *stream, const void *low, const void *inj,
                                  void *act, void *gate, int64_t n)
{
    if (n < 1 || n > 32) return -1;
    if (bool(inj) != bool(gate)) return -2;
    int rc = check<4>({{low, n*256}, {inj, inj ? 4*n : 0}, {act, n*256}, {gate, gate ? 4*n : 0}}, 2);
    if (rc) return rc;
    return aclrtlaunch_hc_low(8, stream, addr(low), addr(inj ? inj : low), act, gate ? gate : act,
                              uint32_t(n), uint32_t(inj != nullptr));
}

extern "C" int32_t qsa_rotate_256_v1(void *stream, const void *qg, const void *k, const void *q_gain,
                                      const void *k_gain, const void *cos, const void *sin, void *q_out,
                                      void *k_out, int64_t n, int64_t h)
{
    if (n < 1 || n > 32 || (h != 1 && h != 2)) return -1;
    int rc = check<8>({{qg, n*h*4096}, {k, n*h*256}, {q_gain, 256}, {k_gain, 256},
                        {cos, n*64}, {sin, n*64}, {q_out, n*h*2048}, {k_out, n*h*256}}, 6);
    if (rc) return rc;
    return aclrtlaunch_qsa_rotate(8, stream, addr(qg), addr(k), addr(q_gain), addr(k_gain), addr(cos),
                                  addr(sin), q_out, k_out, uint32_t(n), uint32_t(h));
}

extern "C" int32_t qsa_gate_256_v1(void *stream, const void *qg, const void *ctx, void *out, int64_t rows)
{
    if (rows < 1 || rows > 512) return -1;
    int rc = check<3>({{qg, rows*512}, {ctx, rows*256}, {out, rows*256}}, 2);
    if (rc) return rc;
    return aclrtlaunch_decode_activate(8, stream, addr(qg), addr(ctx), out, uint32_t(rows), 256, 512, 0);
}

extern "C" int32_t silu_mul_310p_v1(void *stream, const void *gate, const void *up, void *out,
                                     int64_t rows, int64_t width, int64_t stride)
{
    if (rows < 1 || rows > 256 || (width != 256 && width != 512) ||
        (stride != width && stride != width*2)) return -1;
    int64_t span = (rows-1)*stride + width;
    int rc = check<3>({{gate, span}, {up, span}, {out, rows*width}}, 2);
    if (rc) return rc;
    return aclrtlaunch_decode_activate(8, stream, addr(gate), addr(up), out, uint32_t(rows),
                                        uint32_t(width), uint32_t(stride), 1);
}
