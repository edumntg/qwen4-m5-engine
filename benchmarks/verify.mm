// Time the production decode kernels without making the full model resident.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/m5_format.h"
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstring>

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;

static void require(bool ok, const char *message) {
    if (!ok) { fprintf(stderr, "%s\n", message); exit(1); }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        require(queue != nil, "No Metal device");
        auto alloc = [&](size_t size) {
            Buffer b = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
            require(b != nil, "Metal allocation failed");
            return b;
        };
        FILE *f = fopen("models/qwen4_core.m5bin", "rb");
        require(f, "Missing core weights");
        m5_core_header_t header;
        require(fread(&header, sizeof(header), 1, f) == 1 && header.magic == M5_CORE_MAGIC &&
                header.version == M5_CORE_VERSION && header.n_tensors <= M5_MAX_TENSORS, "Invalid model");
        std::vector<m5_tensor_entry_t> entries(header.n_tensors);
        require(fread(entries.data(), sizeof(entries[0]), entries.size(), f) == entries.size(), "Missing tensor index");
        auto weights = [&](const char *name, size_t bytes) -> Buffer {
            for (auto &entry : entries) {
                if (strncmp(entry.name, name, sizeof(entry.name))) continue;
                Buffer b = alloc(bytes);
                require(bytes <= entry.nbytes && fseeko(f, entry.offset, SEEK_SET) == 0 &&
                        fread(b.contents, bytes, 1, f) == 1, name);
                return b;
            }
            require(false, name);
            return nil;
        };
        // Four disjoint sets of experts and projection rows to cycle through cache.
        constexpr uint32_t K = 2048, N = 12288, groups = 4, maxB = 8;
        constexpr size_t matrix = K * N / 32 * 18, expert = K * 512 / 128 * 36;
        Buffer proj = weights("output.weight", groups * matrix);
        Buffer gate = weights("blk.0.ffn_gate_exps.weight", groups * maxB * 8 * expert);
        Buffer up = weights("blk.0.ffn_up_exps.weight", gate.length);
        Buffer down = weights("blk.0.ffn_down_exps.weight", gate.length);
        fclose(f);
        Buffer x = alloc(maxB*K*2), y = alloc(maxB*N*4), inter = alloc(maxB*8*512*2), slots = alloc(maxB*8*K*2);
        Buffer counts = alloc(256*4), tokens = alloc(256*256*4), indices = alloc(tokens.length), active = alloc(256*4);
        auto fill = [&](bool stress) {
            uint32_t seed = 1234;
            for (uint32_t i = 0; i < maxB*K; ++i) {
                seed = seed * 1664525u + 1013904223u;
                float scale = float(1u << (6 + (seed >> 16) % 10));
                float v = stress ? (int(seed % 4001) - 2000) / scale
                                 : (int(i*7919 % 101) - 50) / 50.f;
                ((__fp16 *)x.contents)[i] = (__fp16)v;
            }
        };
        fill(false);
        for (uint32_t i = 0; i < maxB*8; ++i) {
            ((uint32_t *)counts.contents)[i] = 1;
            ((uint32_t *)tokens.contents)[256*i] = i / 8;
            ((uint32_t *)indices.contents)[256*i] = i % 8;
            ((uint32_t *)active.contents)[i] = i;
        }
        auto library = [&](NSString *path) {
            NSError *err = nil;
            auto source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
            require(source != nil, "Missing shader file");
            auto options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion4_0;
            auto lib = [dev newLibraryWithSource:source options:options error:&err];
            require(lib != nil, err.localizedDescription.UTF8String);
            return lib;
        };
        auto reference = library(@"src/kernels.metal");
        auto candidate = argc == 2 ? library([NSString stringWithUTF8String:argv[1]]) : reference;
        bool legacy_down = ![candidate.functionNames containsObject:@"moe_verify_down_compact_x8"];
        Buffer sums = alloc(maxB * (K / 32) * sizeof(float));
        for (uint32_t b : {2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
            for (int stage = 0; stage < 3; ++stage) {
                NSString *name = stage == 0 ? [NSString stringWithFormat:@"gemv_q4_wide_h_b%u", b] :
                                 stage == 1 ? @"moe_verify_gate_up_compact" : @"moe_verify_down_compact_x8";
                bool reuse = stage == 0 && b >= 5;
                auto pipeline = [&](id<MTLLibrary> lib, NSString *entry) {
                    NSError *err = nil;
                    auto fn = [lib newFunctionWithName:entry];
                    require(fn != nil, entry.UTF8String);
                    auto p = [dev newComputePipelineStateWithFunction:fn error:&err];
                    require(p != nil, err.localizedDescription.UTF8String);
                    return p;
                };
                NSString *alternate = reuse ? [NSString stringWithFormat:@"gemv_q4_sum_h_b%u", b] : name;
                if (stage == 2 && legacy_down) alternate = @"moe_verify_down_compact";
                Pipeline pipes[2] = {pipeline(reference, name), pipeline(candidate, alternate)};
                Pipeline sum = reuse ? pipeline(candidate, @"q4_block_sums") : nil;
                bool compare = reuse || argc == 2;
                Buffer result = stage == 0 ? y : stage == 1 ? inter : slots;
                size_t bytes = stage == 0 ? b*N*4 : stage == 1 ? b*8*512*2 : b*8*K*2;
                std::vector<uint8_t> gold(bytes);
                std::vector<double> samples[2];
                float max_error = 0;
                for (int i = 0; i < (reuse ? 9 : 8); ++i) {
                    bool stress = i == 8;
                    if (stress) fill(true);
                    if (NSProcessInfo.processInfo.thermalState >= NSProcessInfoThermalStateSerious)
                        return 2;
                    for (int j = 0; j < (compare ? 2 : 1); ++j) {
                        int which = compare ? (j ^ (i & 1)) : 0;
                        if (which) memset(result.contents, 0xff, bytes);
                        auto cb = [queue commandBuffer];
                        auto enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pipes[which]];
                        constexpr int reps = 16;
                        for (int r = 0; r < reps; ++r) {
                            int g = r % groups;
                            uint32_t nx = stage == 0 ? N/8 : stage == 1 ? 128 : K / (which && legacy_down ? 8 : 32);
                            if (stage == 0) {
                                if (which && reuse) {
                                    [enc setComputePipelineState:sum];
                                    [enc setBuffer:x offset:0 atIndex:0];
                                    [enc setBuffer:sums offset:0 atIndex:1];
                                    [enc dispatchThreadgroups:MTLSizeMake(b,1,1) threadsPerThreadgroup:MTLSizeMake(K/32,1,1)];
                                    [enc setComputePipelineState:pipes[which]];
                                    [enc setBuffer:sums offset:0 atIndex:8];
                                }
                                float scale = 1;
                                [enc setBuffer:proj offset:g*matrix atIndex:0];
                                [enc setBuffer:x offset:0 atIndex:1];
                                [enc setBuffer:y offset:0 atIndex:2];
                                [enc setBytes:&K length:4 atIndex:3];
                                [enc setBytes:&N length:4 atIndex:4];
                                [enc setBytes:&scale length:4 atIndex:5];
                                [enc setBytes:&K length:4 atIndex:6];
                                [enc setBytes:&N length:4 atIndex:7];
                            } else {
                                size_t off = g*maxB*8*expert;
                                [enc setBuffer:(stage == 1 ? x : inter) offset:0 atIndex:0];
                                [enc setBuffer:(stage == 1 ? gate : down) offset:off atIndex:1];
                                if (stage == 1) [enc setBuffer:up offset:off atIndex:2];
                                int base = stage == 1 ? 3 : 2;
                                [enc setBuffer:counts offset:0 atIndex:base];
                                [enc setBuffer:tokens offset:0 atIndex:base+1];
                                [enc setBuffer:indices offset:0 atIndex:base+2];
                                [enc setBuffer:active offset:0 atIndex:base+3];
                                [enc setBuffer:result offset:0 atIndex:base+4];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(nx, stage == 0 ? 1 : b*8, 1)
                                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        require(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription.UTF8String);
                        if ((i == 0 || stress) && which == 0) memcpy(gold.data(), result.contents, bytes);
                        if (stress) {
                            for (size_t k = 0; k < bytes / sizeof(float); ++k) {
                                float ref;
                                memcpy(&ref, gold.data() + k * sizeof(float), sizeof(float));
                                float diff = std::fabs(ref - ((float *)result.contents)[k]);
                                require(diff <= 1e-5f, "Q4 mixed-exponent error");
                                max_error = std::max(max_error, diff);
                            }
                        } else {
                            require(!memcmp(gold.data(), result.contents, bytes), name.UTF8String);
                        }
                        if (i && !stress) samples[which].push_back((cb.GPUEndTime - cb.GPUStartTime)*1e6/reps);
                    }
                }
                printf("B=%u %-28s", b, name.UTF8String);
                for (auto &v : samples) if (!v.empty()) {
                    std::sort(v.begin(), v.end());
                    printf(" %7.2f us", v[v.size()/2]);
                }
                if (reuse) {
                    fill(false);
                    printf(" mixed-input max diff %.3g", max_error);
                }
                puts("");
            }
        }
    }
}
