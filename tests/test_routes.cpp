#include "../src/expert_stats.h"
#include "../src/expert_cache.h"
#include <cassert>
#include <cstdio>


static void test_cache() {
    // Model the three projection matrices by a single integer tag per
    // slot. A hit must still hold the original expert after every remap.
    for (int cap : {8, 64, 112, 256}) {
        ExpertCache cache;
        ExpertPlan plan;
        int weights[Q4_NUM_EXPERTS];
        std::fill_n(weights, Q4_NUM_EXPERTS, -1);
        uint32_t seed = 239;
        for (int step = 0; step < 128; ++step) {
            uint32_t ids[2048], original[2048];
            int count = step % 7 == 0 ? 2048 : (1 + step % 12) * 8;
            bool seen[Q4_NUM_EXPERTS] = {};
            int distinct = 0, expected = 0;
            for (int j = 0; j < count; ++j) {
                seed = seed * 1664525u + 1013904223u;
                int id = (seed >> 24) % (step % 5 ? 256 : 8);
                original[j] = ids[j] = id;
                if (!seen[id]) {
                    ++distinct;
                    expected += std::find(weights, weights + cap, id) == weights + cap;
                    seen[id] = true;
                }
            }
            assert(cache.prepare(ids, count, cap, plan));
            assert(plan.loads == expected && plan.unique == distinct);
            for (int j = 0; j < plan.loads; ++j) {
                int id = plan.load[j], slot = plan.slot[id];
                assert(slot >= 0 && slot < std::max(cap, distinct));
                weights[slot] = id;
            }
            for (int j = 0; j < count; ++j) {
                assert(ids[j] < Q4_NUM_EXPERTS && weights[ids[j]] == (int)original[j]);
            }
            std::fill(weights + cap, weights + Q4_NUM_EXPERTS, -1);
        }
        uint32_t bad = Q4_NUM_EXPERTS;
        assert(!cache.prepare(&bad, 1, cap, plan));
    }
    puts("PASS expert cache hits, eviction, remapping and overflow");
}

int main() {
    test_cache();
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
