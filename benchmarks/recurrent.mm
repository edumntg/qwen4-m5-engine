// Real recurrent state sizes, synthetic identical rows for both schedules.
// Excludes projections, attention, MoE and sampling. No model weights needed.
#include "../src/engine.mm"
#include <algorithm>

int main() {
    @autoreleasepool {
        auto e = new q4_engine{};
        e->dev = MTLCreateSystemDefaultDevice();
        e->queue = [e->dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"src/kernels.metal"
                                                  encoding:NSUTF8StringEncoding error:&err];
        auto opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        e->lib = [e->dev newLibraryWithSource:src options:opts error:&err];
        if (!e->lib || !e->queue) { NSLog(@"Metal failed %@", err); return 1; }
        e->pso_gdn_delta_verify = make_pso(e->dev, e->lib, @"gdn_delta_rule_verify");
        e->pso_gdn_conv_commit = make_pso(e->dev, e->lib, @"gdn_conv1d_commit");
        e->pso_ple_conv_commit = make_pso(e->dev, e->lib, @"ple_conv_commit");
        auto data = [&](size_t rows, size_t cols) {
            auto b = alloc_shared(e->dev, rows * cols * sizeof(float));
            for (size_t i = 0; i < rows * cols; ++i)
                ((float *)b.contents)[i] = (int((i % cols) % 29) - 16) * 0.01f;
            return b;
        };
        constexpr int B = 4;
        e->buf_ple_conv_st = data(9, Q4_HC_DIM);
        e->b_ple_normed = data(B, Q4_HC_DIM);
        e->b_gdn_out = data(B, Q4_GDN_VAL_DIM);
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> params = data(1, Q4_GDN_V_HEADS);
        std::vector<int> layers;
        for (int i = 0; i < Q4_NUM_LAYERS; ++i) {
            if (!q4_is_gdn_layer(i)) continue;
            layers.push_back(i);
            e->layers[i].ssm_dt.buf = e->layers[i].ssm_a.buf = params;
            e->gdn_conv_states[i] = data(3, Q4_GDN_CONV_DIM);
            e->v_gdn_raw_qkv[i] = data(B, Q4_GDN_CONV_DIM);
            e->v_gdn_qkv_conv[i] = data(B+4, Q4_GDN_CONV_DIM);
            e->v_gdn_ba[i] = data(B+4, 2*Q4_GDN_V_HEADS);
            e->gdn_ssm_states[i] = data(1, 32*128*128);
            e->gdn_ssm_alt[i] = data(1, 32*128*128);
        }
        for (int keep : {1, 2, 3, 4}) {
            std::vector<double> times[2];
            std::vector<float> ref(32*128*128);
            for (int r = -3; r < 16; ++r) for (int j : {0, 1}) @autoreleasepool {
                int defer = j ^ (r & 1);
                auto st = e->gdn_ssm_states[layers.back()];
                memset(st.contents, 0, st.length);
                double t = eng_now_ms();
                commit_verified_states(e, keep, keep+1, defer);
                auto cb = [e->queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                encode_pending_recurrent(e, enc, B);
                for (int il : layers) encode_delta_verify(e, enc, il, B);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return 1;
                if (r >= 0) times[defer].push_back(eng_now_ms() - t);
                auto result = e->gdn_ssm_alt[layers.back()];
                if (!j) memcpy(ref.data(), result.contents, result.length);
                else if (memcmp(ref.data(), result.contents, result.length)) return 1;
                commit_verified_states(e, B, B);
            }
            for (auto &v : times) std::sort(v.begin(), v.end());
            printf("%zu layers, keep=%d then B=%d, median eager %.3f ms deferred %.3f ms (%.2fx)\n",
                   layers.size(), keep, B, times[0][8], times[1][8], times[0][8]/times[1][8]);
        }
        delete e;
    }
}
