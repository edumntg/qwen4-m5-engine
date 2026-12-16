#pragma once
#include "m5_format.h"
#include <algorithm>
#include <cstdint>

// One map per layer. During a batch all requested experts are pinned.
// Large prefills can span more slots than the persistent layer cache.
// Additional slots live only in the shared overflow buffer for this batch.
struct ExpertPlan {
    int slot[Q4_NUM_EXPERTS];
    int load[Q4_NUM_EXPERTS];
    int loads = 0, unique = 0;
};

struct ExpertCache {
    int owner[Q4_NUM_EXPERTS];
    uint64_t touched[Q4_NUM_EXPERTS] = {};
    uint32_t frequency[Q4_NUM_EXPERTS] = {};
    uint64_t clock = 0;

    ExpertCache() { std::fill_n(owner, Q4_NUM_EXPERTS, -1); }

    bool prepare(uint32_t *ids, int count, int capacity, ExpertPlan &plan) {
        if (capacity <= 0 || capacity > Q4_NUM_EXPERTS) return false;
        int recent[Q4_NUM_EXPERTS];
        int uses[Q4_NUM_EXPERTS] = {};
        std::fill_n(plan.slot, Q4_NUM_EXPERTS, -1);
        plan.loads = plan.unique = 0;
        // Prioritize the end of the prompt when a batch exceeds capacity.
        for (int i = count - 1; i >= 0; --i) {
            uint32_t id = ids[i];
            if (id >= Q4_NUM_EXPERTS) return false;
            ++uses[id];
            if (plan.slot[id] == -1) {
                recent[plan.unique++] = id;
                plan.slot[id] = -2;
            }
        }
        // Prefer frequent prompt experts when the entire batch cannot fit.
        // Periodically decay counts to adapt as a conversation changes topic.
        ++clock;
        if (clock % 32 == 0) for (auto &f : frequency) f /= 2;
        for (int i = 0; i < plan.unique; ++i) frequency[recent[i]] += uses[recent[i]];
        if (plan.unique > capacity)
            std::stable_sort(recent, recent + plan.unique,
                [&](int a, int b) { return uses[a] > uses[b]; });
        int available[Q4_NUM_EXPERTS], free_count = 0;
        for (int s = 0; s < capacity; ++s) {
            int id = owner[s];
            if (id >= 0 && plan.slot[id] == -2) plan.slot[id] = s;
            else available[free_count++] = s;
        }
        int overflow = capacity;
        for (int i = 0; i < plan.unique; ++i) {
            int id = recent[i];
            if (plan.slot[id] >= 0) continue;
            int s;
            if (free_count) {
                int *victim = std::min_element(available, available + free_count,
                    [&](int a, int b) {
                        if (owner[a] < 0 || owner[b] < 0) return owner[a] < owner[b];
                        // Evict the lowest frequency / age ratio first.
                        return (frequency[owner[a]] + 1) * (clock - touched[b]) <
                               (frequency[owner[b]] + 1) * (clock - touched[a]);
                    });
                s = *victim;
                *victim = available[--free_count];
                owner[s] = id;
            } else {
                s = overflow++;
            }
            plan.slot[id] = s;
            plan.load[plan.loads++] = id;
        }
        for (int i = 0; i < count; ++i) {
            int s = plan.slot[ids[i]];
            ids[i] = s;
            if (s < capacity) touched[s] = clock;
        }
        return true;
    }
};
