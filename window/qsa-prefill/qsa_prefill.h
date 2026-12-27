// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Dense FP16 [rows,8,256] <-> [rows,8,2064], packed K or V [groups,16,4,16].
// INT32 ids [rows,512]. first is the logical zero-based position of row 0.
// Caller masks scores and supplies zero probabilities outside the live prefix.
int32_t qsa_prefill_qk_256_v1(void *stream, const void *query, const void *keys,
                              const void *ids, void *scores, int64_t rows, int64_t groups, int64_t first);
int32_t qsa_prefill_pv_256_v1(void *stream, const void *prob, const void *values,
                              const void *ids, void *out, int64_t rows, int64_t groups, int64_t first);

#ifdef __cplusplus
}
#endif
