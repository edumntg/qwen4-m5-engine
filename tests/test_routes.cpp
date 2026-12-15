#include "../src/expert_stats.h"
#include <cassert>
#include <cstdio>

int main() {
    uint32_t ids[Q4_NUM_LAYERS * q4_route_stride] = {};
    q4_spec_stats_t stats = {};
    // Alternate between eight shared choices and disjoint sets of eight.
    // Start near the last expert so that the IDs wrap at the layer boundary.
    for (int layer = 0; layer < Q4_NUM_LAYERS; ++layer) {
        for (size_t i = 0; i < q4_route_stride; ++i)
            ids[layer*q4_route_stride + i] = (252 + (layer % 2 ? i : i % 8)) % Q4_NUM_EXPERTS;
    }
    q4_count_routes(stats, ids, 4, 2);
    assert(stats.verify_rows == 4 && stats.retained_rows == 2);
    assert(stats.unique_experts == 20*(8+32));
    assert(stats.discarded_experts == 20*16);
    q4_count_routes(stats, ids, Q4_SPEC_FAST_B, Q4_SPEC_FAST_B);
    assert(stats.verify_rows == 16 && stats.retained_rows == 14);
    assert(stats.unique_experts == 20*(8+32+8+96));
    assert(stats.discarded_experts == 20*16);
    // An expert shared only among discarded rows is counted once per layer.
    for (int layer = 0; layer < Q4_NUM_LAYERS; ++layer)
        for (int i = 0; i < 24; ++i)
            ids[layer*q4_route_stride+i] = i % 8 + (i >= 8 ? 4 : 0);
    stats = {};
    q4_count_routes(stats, ids, 3, 1);
    assert(stats.unique_experts == 40*12 && stats.discarded_experts == 40*4);
    puts("PASS expert reuse and discarded rows");
}
