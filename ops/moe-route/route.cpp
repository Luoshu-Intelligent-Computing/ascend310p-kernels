// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "group.h"

extern "C" __global__ __aicore__ void moe_route(
    GM_ADDR ids, GM_ADDR ends, GM_ADDR tokens, GM_ADDR inverse, uint32_t count)
{
    using namespace AscendC;
    GlobalTensor<int32_t> input, list, gather, restore;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ids), count);
    list.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ends), 512);
    gather.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tokens), count);
    restore.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(inverse), count);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 1536*sizeof(int32_t));
    auto local = buf.Get<int32_t>();
    auto cursor = local[256];
    auto prefix = local[512];
    auto rows = local[1024];
    auto order = local[1280];
    DataCopy(local, input, count);
    Duplicate(cursor, int32_t(0), 768);
    pipe_barrier(PIPE_ALL);
    GroupRoutes(local, cursor, prefix, rows, order, count);
    pipe_barrier(PIPE_ALL);
    DataCopy(list, prefix, 512);
    DataCopy(gather, rows, count);
    DataCopy(restore, order, count);
}
