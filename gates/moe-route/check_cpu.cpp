// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#define __aicore__
#include "group.h"
#include "moe_route.h"

struct Buffer {
    int32_t *buf;
    int32_t GetValue(uint32_t i) { return buf[i]; }
    void SetValue(uint32_t i, int32_t x) { buf[i] = x; }
};

int main()
{
    std::mt19937 rng(310);
    alignas(32) std::array<int32_t, 256> experts{}, cursor{}, rows{}, inverse{};
    alignas(32) std::array<int32_t, 512> ends{};
    for (int n = 1; n <= 32; ++n) {
        const int count = n*8;
        for (int seed = 0; seed < 64; ++seed) {
            cursor.fill(0);
            ends.fill(0);
            rows.fill(-1);
            inverse.fill(-2);
            for (int j = 0; j < count; ++j)
                experts[j] = seed < 2 ? seed*255 : int(rng() % (seed < 32 ? 8 : 256));
            std::vector<int> order(count);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return experts[i] < experts[j]; });
            GroupRoutes<Buffer>({experts.data()}, {cursor.data()}, {ends.data()},
                                {rows.data()}, {inverse.data()}, count);
            int pos = 0;
            for (int e = 0; e < 256; ++e) {
                while (pos < count && experts[order[pos]] == e) {
                    assert(rows[pos] == order[pos]/8);
                    assert(inverse[order[pos]] == pos);
                    ++pos;
                }
                assert(ends[2*e] == pos && !ends[2*e+1]);
            }
            assert(pos == count);
        }
        auto launch = [&](int size, void *p) {
            return moe_route_256_v1(nullptr, experts.data(), ends.data(), rows.data(), p, size);
        };
        assert(launch(n, inverse.data()) == count);
        assert(launch(n, nullptr) == -2);
        assert(launch(n, inverse.data()+1) == -3);
        assert(launch(n, rows.data()) == -4);
        assert(launch(n, ends.data()+504) == -4);
        assert(launch(0, inverse.data()) == -1);
        assert(launch(33, inverse.data()) == -1);
    }
    std::puts("PASS 2048 stable route plans and 224 ABI calls");
}
