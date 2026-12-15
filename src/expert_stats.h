#pragma once

#include "engine.h"
#include "m5_format.h"

// Each layer writes its top-k IDs into a distinct, fixed-size slice. A
// repeated expert is counted once within a layer and once per verify pass.
constexpr size_t q4_route_stride = Q4_SPEC_FAST_B * Q4_NUM_EXPERTS_PER_TOK;

static inline void q4_count_routes(q4_spec_stats_t &s, const uint32_t *ids,
                                   int rows, int kept) {
    s.verify_rows += rows;
    s.retained_rows += kept;
    for (int layer = 0; layer < Q4_NUM_LAYERS; ++layer, ids += q4_route_stride) {
        uint64_t seen[(Q4_NUM_EXPERTS + 63) / 64] = {};
        for (int i = 0; i < rows * Q4_NUM_EXPERTS_PER_TOK; ++i) {
            uint32_t id = ids[i];
            if (id >= Q4_NUM_EXPERTS) continue;
            uint64_t bit = uint64_t(1) << (id % 64);
            auto &word = seen[id / 64];
            if (!(word & bit)) {
                ++s.unique_experts;
                if (i >= kept * Q4_NUM_EXPERTS_PER_TOK) ++s.discarded_experts;
                word |= bit;
            }
        }
    }
}
