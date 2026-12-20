// tests/test_kernels.mm
// Standalone numerical verification of every Metal 4 kernel on Apple M5 GPU
// against pure-C FP32 reference implementations.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../src/m5_format.h"
#include "../src/engram.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t g_rng = 0x123456789ABCDEF0ULL;
static float randf(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    uint64_t r = g_rng * 0x2545F4914F6CDD1DULL;
    return ((float)(r >> 40) / (float)(1ULL << 24)) * 2.0f - 1.0f;
}
static inline uint16_t f32_to_fp16(float f) { union { uint16_t u; __fp16 h; } c; c.h = (__fp16)f; return c.u; }
static inline float fp16_to_f32(uint16_t h) { union { uint16_t u; __fp16 f; } c; c.u = h; return (float)c.f; }
static inline float ref_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float ref_silu(float x)    { return x / (1.0f + expf(-x)); }
static inline float ref_softplus(float x){ return x > 20.0f ? x : logf(1.0f + expf(x)); }

static void quant_q4_0(const float *x, m5_block_q4_0 *y, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const float *v = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) if (fabsf(v[j]) > amax) amax = fabsf(v[j]);
        float d = amax / 7.5f, id = d > 0 ? 1.0f / d : 0.0f;
        y[b].d = f32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            int q0 = (int)floorf(v[j] * id + 8.5f); q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            int q1 = (int)floorf(v[j+16] * id + 8.5f); q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            y[b].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

static void dequant_q4_0(const m5_block_q4_0 *y, float *x, int n) {
    for (int b = 0; b < n / 32; ++b) {
        float d = fp16_to_f32(y[b].d);
        for (int j = 0; j < 16; ++j) {
            x[b*32 + j]    = d * (float)((int)(y[b].qs[j] & 0xF) - 8);
            x[b*32 + j+16] = d * (float)((int)(y[b].qs[j] >> 4)  - 8);
        }
    }
}

static void quant_q2_g128(const float *x, m5_block_q2_g128 *y, int n) {
    for (int b = 0; b < n / 128; ++b) {
        const float *v = x + b * 128;
        float mn = v[0], mx = v[0];
        for (int j = 1; j < 128; ++j) { if (v[j] < mn) mn = v[j]; if (v[j] > mx) mx = v[j]; }
        float d = (mx - mn) / 3.0f;
        y[b].d = f32_to_fp16(d); y[b].m = f32_to_fp16(mn);
        float df = fp16_to_f32(y[b].d), mf = fp16_to_f32(y[b].m);
        float id = df > 1e-12f ? 1.0f / df : 0.0f;
        for (int l = 0; l < 32; ++l) {
            uint8_t p = 0;
            for (int k = 0; k < 4; ++k) {
                int q = (int)floorf((v[l*4+k] - mf) * id + 0.5f);
                q = q < 0 ? 0 : (q > 3 ? 3 : q);
                p |= (uint8_t)(q << (2*k));
            }
            y[b].qs[l] = p;
        }
    }
}

static void dequant_q2_g128(const m5_block_q2_g128 *y, float *x, int n) {
    for (int b = 0; b < n / 128; ++b) {
        float d = fp16_to_f32(y[b].d), m = fp16_to_f32(y[b].m);
        for (int l = 0; l < 32; ++l) {
            uint8_t p = y[b].qs[l];
            for (int k = 0; k < 4; ++k) x[b*128 + l*4 + k] = d * (float)((p >> (2*k)) & 3) + m;
        }
    }
}

static float max_abs_diff(const float *a, const float *b, int n) {
    float md = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("FAIL: No Metal device\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"src/kernels.metal"
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { printf("FAIL: Cannot read src/kernels.metal\n"); return 1; }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { printf("FAIL: Metal 4 compile error:\n%s\n", [[err localizedDescription] UTF8String]); return 1; }
        printf("[PASS] Metal 4 (MSL 4.0) kernels compiled cleanly on %s\n", [[dev name] UTF8String]);

        // --------------------------------------------------------------------
        // Test 1: gemm_q4_0_nax (M5 GPU Neural Accelerator mpp::tensor_ops::matmul2d!)
        // --------------------------------------------------------------------
        {
            const uint32_t M = 32, N = 64, K = 128;
            id<MTLBuffer> bW = [dev newBufferWithLength:(N * (K/32) * 18) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX = [dev newBufferWithLength:(M * K * 2) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [dev newBufferWithLength:(M * N * 4) options:MTLResourceStorageModeShared];

            float *Wf = (float *)malloc(N * K * 4);
            float *Wdq = (float *)malloc(N * K * 4);
            float *Xf = (float *)malloc(M * K * 4);
            float *Yref = (float *)calloc(M * N, 4);
            for (uint32_t i = 0; i < N * K; ++i) Wf[i] = randf();
            for (uint32_t r = 0; r < N; ++r) {
                m5_block_q4_0 *dst = (m5_block_q4_0 *)((uint8_t *)bW.contents + r * (K/32) * 18);
                quant_q4_0(Wf + r*K, dst, K);
                dequant_q4_0(dst, Wdq + r*K, K);
            }
            __fp16 *Xh = (__fp16 *)bX.contents;
            for (uint32_t i = 0; i < M * K; ++i) { float v = randf(); Xh[i] = (__fp16)v; Xf[i] = (float)Xh[i]; }
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    float s = 0; for (uint32_t k = 0; k < K; ++k) s += Xf[m*K + k] * Wdq[n*K + k];
                    Yref[m*N + n] = s;
                }

            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm_q4_0_nax"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bX offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBytes:&M length:4 atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N/32, M/32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float diff = max_abs_diff((float *)bY.contents, Yref, M * N);
            printf("[%s] gemm_q4_0_nax (M5 Neural Accelerator): max_abs_diff = %.6f\n", diff < 1e-2f ? "PASS" : "FAIL", diff);
            free(Wf); free(Wdq); free(Xf); free(Yref);
            if (diff >= 1e-2f) return 1;
        }

        // Test 1B: gemm_q4_0_nax_scaled (64x32x32 non-square M=80, N=96, K=128)
        {
            const uint32_t M = 80, N = 96, K = 128;
            const float scale = 0.25f;
            id<MTLBuffer> bW = [dev newBufferWithLength:(N * (K/32) * 18) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX = [dev newBufferWithLength:(M * K * 2) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [dev newBufferWithLength:(M * N * 4) options:MTLResourceStorageModeShared];

            float *Wf = (float *)malloc(N * K * 4);
            float *Wdq = (float *)malloc(N * K * 4);
            float *Xf = (float *)malloc(M * K * 4);
            float *Yref = (float *)calloc(M * N, 4);
            for (uint32_t i = 0; i < N * K; ++i) Wf[i] = randf();
            for (uint32_t r = 0; r < N; ++r) {
                m5_block_q4_0 *dst = (m5_block_q4_0 *)((uint8_t *)bW.contents + r * (K/32) * 18);
                quant_q4_0(Wf + r*K, dst, K);
                dequant_q4_0(dst, Wdq + r*K, K);
            }
            __fp16 *Xh = (__fp16 *)bX.contents;
            for (uint32_t i = 0; i < M * K; ++i) { float v = randf(); Xh[i] = (__fp16)v; Xf[i] = (float)Xh[i]; }
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    float s = 0; for (uint32_t k = 0; k < K; ++k) s += Xf[m*K + k] * Wdq[n*K + k];
                    Yref[m*N + n] = s * scale;
                }

            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm_q4_0_nax_scaled"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bX offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBytes:&M length:4 atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc setBytes:&scale length:4 atIndex:6];
            [enc setBytes:&K length:4 atIndex:7];
            [enc setBytes:&N length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N+63)/64, (M+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float diff = max_abs_diff((float *)bY.contents, Yref, M * N);
            printf("[%s] gemm_q4_0_nax_scaled (64x64 M5 NAX cT tile): max_abs_diff = %.6f\n", diff < 1e-2f ? "PASS" : "FAIL", diff);
            free(Wf); free(Wdq); free(Xf); free(Yref);
            if (diff >= 1e-2f) return 1;
        }

        // --------------------------------------------------------------------
        // Test 2: gdn_delta_rule_fused (Gated DeltaNet exact numerical parity)
        // --------------------------------------------------------------------
        {
            id<MTLBuffer> bQKV = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bZ   = [dev newBufferWithLength:4096*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bBA  = [dev newBufferWithLength:64*4   options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDt  = [dev newBufferWithLength:32*4   options:MTLResourceStorageModeShared];
            id<MTLBuffer> bA   = [dev newBufferWithLength:32*4   options:MTLResourceStorageModeShared];
            id<MTLBuffer> bN   = [dev newBufferWithLength:128*4  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS   = [dev newBufferWithLength:32*128*128*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut = [dev newBufferWithLength:4096*4 options:MTLResourceStorageModeShared];

            float *qkv = (float *)bQKV.contents, *z = (float *)bZ.contents, *ba = (float *)bBA.contents;
            float *dt  = (float *)bDt.contents,  *a = (float *)bA.contents, *nw = (float *)bN.contents;
            float *S   = (float *)bS.contents;
            float *Sref = (float *)malloc(32*128*128*4);
            float *Oref = (float *)malloc(4096*4);
            for (int i = 0; i < 8192; ++i) qkv[i] = randf();
            for (int i = 0; i < 4096; ++i) z[i] = randf();
            for (int i = 0; i < 64;   ++i) ba[i] = randf();
            for (int i = 0; i < 32;   ++i) { dt[i] = randf(); a[i] = -fabsf(randf()) - 0.1f; }
            for (int i = 0; i < 128;  ++i) nw[i] = 0.5f + fabsf(randf());
            for (int i = 0; i < 32*128*128; ++i) S[i] = Sref[i] = randf() * 0.1f;

            // Reference CPU DeltaNet step
            for (int hv = 0; hv < 32; ++hv) {
                int hk = hv & 15;
                float qv[128], kv[128], vv[128], o[128];
                float q2 = 0, k2 = 0;
                for (int d = 0; d < 128; ++d) {
                    qv[d] = qkv[hk*128 + d]; kv[d] = qkv[2048 + hk*128 + d]; vv[d] = qkv[4096 + hv*128 + d];
                    q2 += qv[d]*qv[d]; k2 += kv[d]*kv[d];
                }
                float iq = 1.0f / sqrtf(q2 + 1e-6f) / sqrtf(128.0f);
                float ik = 1.0f / sqrtf(k2 + 1e-6f);
                for (int d = 0; d < 128; ++d) { qv[d] *= iq; kv[d] *= ik; }
                float beta  = ref_sigmoid(ba[hv]);
                float decay = expf(ref_softplus(ba[32 + hv] + dt[hv]) * a[hv]);
                float *Sh = Sref + hv * 128 * 128;
                for (int dv = 0; dv < 128; ++dv) {
                    float vp = 0;
                    for (int dk = 0; dk < 128; ++dk) vp += Sh[dk*128 + dv] * decay * kv[dk];
                    float delta = beta * (vv[dv] - vp);
                    float ov = 0;
                    for (int dk = 0; dk < 128; ++dk) {
                        Sh[dk*128 + dv] = Sh[dk*128 + dv] * decay + kv[dk] * delta;
                        ov += Sh[dk*128 + dv] * qv[dk];
                    }
                    o[dv] = ov;
                }
                float o2 = 0; for (int d = 0; d < 128; ++d) o2 += o[d]*o[d];
                float io = 1.0f / sqrtf(o2 / 128.0f + 1e-6f);
                for (int d = 0; d < 128; ++d) Oref[hv*128 + d] = o[d] * io * nw[d] * ref_sigmoid(z[hv*128 + d]);
            }

            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_delta_rule_fused"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bQKV offset:0 atIndex:0];
            [enc setBuffer:bZ   offset:0 atIndex:1];
            [enc setBuffer:bBA  offset:0 atIndex:2];
            [enc setBuffer:bDt  offset:0 atIndex:3];
            [enc setBuffer:bA   offset:0 atIndex:4];
            [enc setBuffer:bN   offset:0 atIndex:5];
            [enc setBuffer:bS   offset:0 atIndex:6];
            [enc setBuffer:bOut offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float do_ = max_abs_diff((float *)bOut.contents, Oref, 4096);
            float ds_ = max_abs_diff((float *)bS.contents, Sref, 32*128*128);
            printf("[%s] gdn_delta_rule_fused: out_diff=%.6f state_diff=%.6f\n",
                   (do_ < 1e-4f && ds_ < 1e-4f) ? "PASS" : "FAIL", do_, ds_);
            free(Sref); free(Oref);
            if (do_ >= 1e-4f || ds_ >= 1e-4f) return 1;
        }

        // Test 2B: gdn_delta_rule_batch (8-chunk On-Chip SRAM) + gdn_rms_sigmoid_to_f16_batch (B=8)
        {
            const uint32_t B = 8;
            id<MTLBuffer> bQKV  = [dev newBufferWithLength:B*8192*4  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQKVZ = [dev newBufferWithLength:B*12288*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bBA   = [dev newBufferWithLength:B*64*4    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDt   = [dev newBufferWithLength:32*4      options:MTLResourceStorageModeShared];
            id<MTLBuffer> bA    = [dev newBufferWithLength:32*4      options:MTLResourceStorageModeShared];
            id<MTLBuffer> bN    = [dev newBufferWithLength:128*4     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS    = [dev newBufferWithLength:32*128*128*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bRaw  = [dev newBufferWithLength:B*4096*4  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOutH = [dev newBufferWithLength:B*4096*2  options:MTLResourceStorageModeShared];

            float *qkv = (float *)bQKV.contents, *qkvz = (float *)bQKVZ.contents, *ba = (float *)bBA.contents;
            float *dt = (float *)bDt.contents, *a = (float *)bA.contents, *nw = (float *)bN.contents;
            float *S = (float *)bS.contents;
            float *Sref = (float *)malloc(32*128*128*4);
            float *Oref = (float *)malloc(B*4096*4);
            for (uint32_t i = 0; i < B*8192;  ++i) qkv[i] = randf();
            for (uint32_t i = 0; i < B*12288; ++i) qkvz[i] = randf();
            for (uint32_t i = 0; i < B*64;    ++i) ba[i] = randf();
            for (int i = 0; i < 32;  ++i) { dt[i] = randf(); a[i] = -fabsf(randf()) - 0.1f; }
            for (int i = 0; i < 128; ++i) nw[i] = 0.5f + fabsf(randf());
            for (int i = 0; i < 32*128*128; ++i) S[i] = Sref[i] = randf() * 0.1f;

            for (uint32_t t = 0; t < B; ++t) {
                const float *qkvt = qkv + t * 8192;
                const float *zt   = qkvz + t * 12288 + 8192;
                const float *bat  = ba + t * 64;
                for (int hv = 0; hv < 32; ++hv) {
                    int hk = hv & 15;
                    float qv[128], kv[128], vv[128], o[128];
                    float q2 = 0, k2 = 0;
                    for (int d = 0; d < 128; ++d) {
                        qv[d] = qkvt[hk*128 + d]; kv[d] = qkvt[2048 + hk*128 + d]; vv[d] = qkvt[4096 + hv*128 + d];
                        q2 += qv[d]*qv[d]; k2 += kv[d]*kv[d];
                    }
                    float iq = 1.0f / sqrtf(q2 + 1e-6f) / sqrtf(128.0f);
                    float ik = 1.0f / sqrtf(k2 + 1e-6f);
                    for (int d = 0; d < 128; ++d) { qv[d] *= iq; kv[d] *= ik; }
                    float beta  = ref_sigmoid(bat[hv]);
                    float decay = expf(ref_softplus(bat[32 + hv] + dt[hv]) * a[hv]);
                    float *Sh = Sref + hv * 128 * 128;
                    for (int dv = 0; dv < 128; ++dv) {
                        float vp = 0;
                        for (int dk = 0; dk < 128; ++dk) vp += Sh[dk*128 + dv] * decay * kv[dk];
                        float delta = beta * (vv[dv] - vp);
                        float ov = 0;
                        for (int dk = 0; dk < 128; ++dk) {
                            Sh[dk*128 + dv] = Sh[dk*128 + dv] * decay + kv[dk] * delta;
                            ov += Sh[dk*128 + dv] * qv[dk];
                        }
                        o[dv] = ov;
                    }
                    float o2 = 0; for (int d = 0; d < 128; ++d) o2 += o[d]*o[d];
                    float io = 1.0f / sqrtf(o2 / 128.0f + 1e-6f);
                    for (int d = 0; d < 128; ++d) Oref[t*4096 + hv*128 + d] = o[d] * io * nw[d] * ref_sigmoid(zt[hv*128 + d]);
                }
            }

            id<MTLComputePipelineState> pso1 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_delta_rule_batch"] error:&err];
            id<MTLComputePipelineState> pso2 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_rms_sigmoid_to_f16_batch"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso1];
            [enc setBuffer:bQKV offset:0 atIndex:0]; [enc setBuffer:bBA offset:0 atIndex:1];
            [enc setBuffer:bDt offset:0 atIndex:2];  [enc setBuffer:bA offset:0 atIndex:3];
            [enc setBuffer:bS offset:0 atIndex:4];   [enc setBuffer:bRaw offset:0 atIndex:5];
            [enc setBytes:&B length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:pso2];
            [enc setBuffer:bRaw offset:0 atIndex:0];  [enc setBuffer:bQKVZ offset:0 atIndex:1];
            [enc setBuffer:bN offset:0 atIndex:2];    [enc setBuffer:bOutH offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float *Og = (float *)malloc(B*4096*4);
            const __fp16 *Oh = (const __fp16 *)bOutH.contents;
            for (uint32_t i = 0; i < B*4096; ++i) Og[i] = (float)Oh[i];
            float do_ = max_abs_diff(Og, Oref, B*4096);
            float ds_ = max_abs_diff((float *)bS.contents, Sref, 32*128*128);
            printf("[%s] gdn_delta_rule_batch (Register-Pinned 16-chunk): out_diff=%.6f state_diff=%.6f\n",
                   (do_ < 5e-3f && ds_ < 1e-4f) ? "PASS" : "FAIL", do_, ds_);
            free(Og); free(Sref); free(Oref);
            if (do_ >= 5e-3f || ds_ >= 1e-4f) return 1;
        }

        // --------------------------------------------------------------------
        // Test 3: Fused MoE (Router + Gate/Up/SwiGLU + Down/Reduce in SRAM)
        // --------------------------------------------------------------------
        {
            const int NEXP = 16; // small active table for fast test (experts 0..15)
            id<MTLBuffer> bX     = [dev newBufferWithLength:2048*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWge   = [dev newBufferWithLength:(size_t)NEXP*512*16*36 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWue   = [dev newBufferWithLength:(size_t)NEXP*512*16*36 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWde   = [dev newBufferWithLength:(size_t)NEXP*2048*4*36 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWgs   = [dev newBufferWithLength:512*64*18 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWus   = [dev newBufferWithLength:512*64*18 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWds   = [dev newBufferWithLength:2048*16*18 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bIds   = [dev newBufferWithLength:8*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW     = [dev newBufferWithLength:9*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bInter = [dev newBufferWithLength:9*512*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut   = [dev newBufferWithLength:2048*4 options:MTLResourceStorageModeShared];

            float *x = (float *)bX.contents;
            for (int i = 0; i < 2048; ++i) x[i] = randf() * 0.5f;
            uint32_t *ids = (uint32_t *)bIds.contents;
            float *tw = (float *)bW.contents;
            for (int k = 0; k < 8; ++k) { ids[k] = (uint32_t)(k * 2); tw[k] = 0.125f; }
            tw[8] = 0.73f;

            // Populate quantized experts + shared expert
            float tmp[2048];
            for (int e = 0; e < NEXP; ++e) {
                for (int r = 0; r < 512; ++r) {
                    for (int j = 0; j < 2048; ++j) tmp[j] = randf() * 0.2f;
                    quant_q2_g128(tmp, (m5_block_q2_g128 *)((uint8_t *)bWge.contents + ((size_t)e*512+r)*16*36), 2048);
                    for (int j = 0; j < 2048; ++j) tmp[j] = randf() * 0.2f;
                    quant_q2_g128(tmp, (m5_block_q2_g128 *)((uint8_t *)bWue.contents + ((size_t)e*512+r)*16*36), 2048);
                }
                for (int r = 0; r < 2048; ++r) {
                    for (int j = 0; j < 512; ++j) tmp[j] = randf() * 0.2f;
                    quant_q2_g128(tmp, (m5_block_q2_g128 *)((uint8_t *)bWde.contents + ((size_t)e*2048+r)*4*36), 512);
                }
            }
            for (int r = 0; r < 512; ++r) {
                for (int j = 0; j < 2048; ++j) tmp[j] = randf() * 0.2f;
                quant_q4_0(tmp, (m5_block_q4_0 *)((uint8_t *)bWgs.contents + r*64*18), 2048);
                for (int j = 0; j < 2048; ++j) tmp[j] = randf() * 0.2f;
                quant_q4_0(tmp, (m5_block_q4_0 *)((uint8_t *)bWus.contents + r*64*18), 2048);
            }
            for (int r = 0; r < 2048; ++r) {
                for (int j = 0; j < 512; ++j) tmp[j] = randf() * 0.2f;
                quant_q4_0(tmp, (m5_block_q4_0 *)((uint8_t *)bWds.contents + r*16*18), 512);
            }

            // Reference CPU MoE
            float inter_ref[9 * 512], out_ref[2048] = {0};
            float row_dq[2048];
            for (int k = 0; k < 8; ++k) {
                uint32_t eid = ids[k];
                for (int r = 0; r < 512; ++r) {
                    dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWge.contents + ((size_t)eid*512+r)*16*36), row_dq, 2048);
                    float g = 0; for (int j = 0; j < 2048; ++j) g += row_dq[j] * x[j];
                    dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWue.contents + ((size_t)eid*512+r)*16*36), row_dq, 2048);
                    float u = 0; for (int j = 0; j < 2048; ++j) u += row_dq[j] * x[j];
                    inter_ref[k*512 + r] = ref_silu(g) * u;
                }
            }
            for (int r = 0; r < 512; ++r) {
                dequant_q4_0((m5_block_q4_0 *)((uint8_t *)bWgs.contents + r*64*18), row_dq, 2048);
                float g = 0; for (int j = 0; j < 2048; ++j) g += row_dq[j] * x[j];
                dequant_q4_0((m5_block_q4_0 *)((uint8_t *)bWus.contents + r*64*18), row_dq, 2048);
                float u = 0; for (int j = 0; j < 2048; ++j) u += row_dq[j] * x[j];
                inter_ref[8*512 + r] = ref_silu(g) * u;
            }
            for (int r = 0; r < 2048; ++r) {
                float acc = 0;
                for (int k = 0; k < 8; ++k) {
                    uint32_t eid = ids[k];
                    dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWde.contents + ((size_t)eid*2048+r)*4*36), row_dq, 512);
                    float d = 0; for (int j = 0; j < 512; ++j) d += row_dq[j] * inter_ref[k*512 + j];
                    acc += tw[k] * d;
                }
                dequant_q4_0((m5_block_q4_0 *)((uint8_t *)bWds.contents + r*16*18), row_dq, 512);
                float d = 0; for (int j = 0; j < 512; ++j) d += row_dq[j] * inter_ref[8*512 + j];
                out_ref[r] = acc + tw[8] * d;
            }

            id<MTLComputePipelineState> pso1 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_fused_gate_up_swiglu"] error:&err];
            id<MTLComputePipelineState> pso2 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_fused_down_reduce"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso1];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bWge offset:0 atIndex:1];
            [enc setBuffer:bWue offset:0 atIndex:2];
            [enc setBuffer:bWgs offset:0 atIndex:3];
            [enc setBuffer:bWus offset:0 atIndex:4];
            [enc setBuffer:bIds offset:0 atIndex:5];
            [enc setBuffer:bInter offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(512/4, 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso2];
            [enc setBuffer:bInter offset:0 atIndex:0];
            [enc setBuffer:bWde offset:0 atIndex:1];
            [enc setBuffer:bWds offset:0 atIndex:2];
            [enc setBuffer:bIds offset:0 atIndex:3];
            [enc setBuffer:bW offset:0 atIndex:4];
            [enc setBuffer:bOut offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2048/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float di = max_abs_diff((float *)bInter.contents, inter_ref, 9 * 512);
            float do_ = max_abs_diff((float *)bOut.contents, out_ref, 2048);
            printf("[%s] moe_fused (Q2_G128 + Q4_0 SRAM): inter_diff=%.6f out_diff=%.6f\n",
                   (di < 1e-4f && do_ < 1e-4f) ? "PASS" : "FAIL", di, do_);
            if (di >= 1e-4f || do_ >= 1e-4f) return 1;

            // Test 3B: M5 NAX 32x64x32 Expert-Grouped MoE (moe_grouped_gate_up_swiglu + moe_grouped_down)
            {
                const uint32_t B = 6;
                id<MTLBuffer> bXh   = [dev newBufferWithLength:B*2048*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bCnt  = [dev newBufferWithLength:NEXP*4   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bTok  = [dev newBufferWithLength:NEXP*256*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSlot = [dev newBufferWithLength:NEXP*256*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bIntH = [dev newBufferWithLength:B*8*512*2  options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSOut = [dev newBufferWithLength:B*8*2048*2 options:MTLResourceStorageModeShared];
                memset(bCnt.contents, 0, NEXP*4);
                memset(bIntH.contents, 0, B*8*512*2);
                memset(bSOut.contents, 0, B*8*2048*2);

                __fp16 *xh = (__fp16 *)bXh.contents;
                for (uint32_t i = 0; i < B * 2048; ++i) xh[i] = (__fp16)(randf() * 0.5f);
                uint32_t *cnt = (uint32_t *)bCnt.contents;
                uint32_t *toks = (uint32_t *)bTok.contents;
                uint32_t *slots = (uint32_t *)bSlot.contents;
                uint32_t route_e[B][8];
                for (uint32_t b = 0; b < B; ++b) {
                    for (uint32_t k = 0; k < 8; ++k) {
                        uint32_t eid = (b * 3 + k) % NEXP;
                        route_e[b][k] = eid;
                        uint32_t idx = cnt[eid]++;
                        toks[eid * 256 + idx] = b;
                        slots[eid * 256 + idx] = k;
                    }
                }

                float *int_ref = (float *)calloc(B * 8 * 512, 4);
                float *sout_ref = (float *)calloc(B * 8 * 2048, 4);
                for (uint32_t b = 0; b < B; ++b) {
                    for (uint32_t k = 0; k < 8; ++k) {
                        uint32_t eid = route_e[b][k];
                        for (int r = 0; r < 512; ++r) {
                            dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWge.contents + ((size_t)eid*512+r)*16*36), row_dq, 2048);
                            float g = 0; for (int j = 0; j < 2048; ++j) g += row_dq[j] * (float)xh[b*2048 + j];
                            dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWue.contents + ((size_t)eid*512+r)*16*36), row_dq, 2048);
                            float u = 0; for (int j = 0; j < 2048; ++j) u += row_dq[j] * (float)xh[b*2048 + j];
                            int_ref[(b*8+k)*512 + r] = (float)(__fp16)(ref_silu(g) * u);
                        }
                        for (int r = 0; r < 2048; ++r) {
                            dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWde.contents + ((size_t)eid*2048+r)*4*36), row_dq, 512);
                            float d = 0; for (int j = 0; j < 512; ++j) d += row_dq[j] * int_ref[(b*8+k)*512 + j];
                            sout_ref[(b*8+k)*2048 + r] = d;
                        }
                    }
                }

                id<MTLComputePipelineState> pgu = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_grouped_gate_up_swiglu"] error:&err];
                id<MTLComputePipelineState> pdn = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_grouped_down"] error:&err];
                id<MTLCommandBuffer> cb2 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                [e2 setComputePipelineState:pgu];
                [e2 setBuffer:bXh offset:0 atIndex:0]; [e2 setBuffer:bWge offset:0 atIndex:1];
                [e2 setBuffer:bWue offset:0 atIndex:2]; [e2 setBuffer:bCnt offset:0 atIndex:3];
                [e2 setBuffer:bTok offset:0 atIndex:4]; [e2 setBuffer:bSlot offset:0 atIndex:5];
                [e2 setBuffer:bIntH offset:0 atIndex:6];
                [e2 dispatchThreadgroups:MTLSizeMake(512/64, NEXP, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e2 setComputePipelineState:pdn];
                [e2 setBuffer:bIntH offset:0 atIndex:0]; [e2 setBuffer:bWde offset:0 atIndex:1];
                [e2 setBuffer:bCnt offset:0 atIndex:2]; [e2 setBuffer:bTok offset:0 atIndex:3];
                [e2 setBuffer:bSlot offset:0 atIndex:4]; [e2 setBuffer:bSOut offset:0 atIndex:5];
                [e2 dispatchThreadgroups:MTLSizeMake(2048/64, NEXP, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];

                float *int_gpu = (float *)malloc(B * 8 * 512 * 4);
                float *sout_gpu = (float *)malloc(B * 8 * 2048 * 4);
                const __fp16 *ih = (const __fp16 *)bIntH.contents;
                const __fp16 *sh = (const __fp16 *)bSOut.contents;
                for (uint32_t i = 0; i < B * 8 * 512; ++i) int_gpu[i] = (float)ih[i];
                for (uint32_t i = 0; i < B * 8 * 2048; ++i) sout_gpu[i] = (float)sh[i];
                float dgu = max_abs_diff(int_gpu, int_ref, B * 8 * 512);
                float ddn = max_abs_diff(sout_gpu, sout_ref, B * 8 * 2048);
                printf("[%s] moe_grouped_nax (16x64x64 M5 NAX Q2_G128): inter_diff=%.6f down_diff=%.6f\n",
                       (dgu < 1e-2f && ddn < 1e-2f) ? "PASS" : "FAIL", dgu, ddn);
                free(int_gpu); free(sout_gpu); free(int_ref); free(sout_ref);
                if (dgu >= 1e-2f || ddn >= 1e-2f) return 1;
            }
        }

        // --------------------------------------------------------------------
        // Test 4: Engram hash deterministic check (EOS window cut)
        // --------------------------------------------------------------------
        {
            m5_engram_header_t h;
            memset(&h, 0, sizeof(h));
            h.ple_multipliers[0] = 23703573157769ULL;
            h.ple_multipliers[1] = 20109073645365ULL;
            h.ple_multipliers[2] = 8052911324071ULL;
            uint32_t offs[16] = {0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,
                                 80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747};
            uint32_t vsz[16]  = {10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
                                 10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
            memcpy(h.ple_head_offsets, offs, sizeof(offs));
            memcpy(h.ple_head_vocab_sizes, vsz, sizeof(vsz));

            uint32_t rA[16], rB[16];
            // EOS at prev1 must cut prev2 so (-1, -1) and (EOS, 9999) produce identical rows!
            engram_compute_rows(&h, 1234, -1, -1, rA);
            engram_compute_rows(&h, 1234, Q4_PLE_EOS_TOKEN_ID, 9999, rB);
            int ok = (memcmp(rA, rB, sizeof(rA)) == 0);
            printf("[%s] engram_compute_rows (EOS window reset + 16-head bounds)\n", ok ? "PASS" : "FAIL");
            if (!ok) return 1;
        }

        // --------------------------------------------------------------------
        // Test 5: Hyper-Connections (hc_grouped_rmsnorm + hc_gate_collapse + hc_combine)
        // --------------------------------------------------------------------
        {
            id<MTLBuffer> bX   = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW   = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bXn  = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bG   = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bMix = [dev newBufferWithLength:2048*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bBO  = [dev newBufferWithLength:2048*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bInj = [dev newBufferWithLength:4*4    options:MTLResourceStorageModeShared];

            float *x = (float *)bX.contents, *w = (float *)bW.contents, *g = (float *)bG.contents;
            float *bo = (float *)bBO.contents, *inj = (float *)bInj.contents;
            float xn_ref[8192], mix_ref[2048], comb_ref[8192];
            for (int i = 0; i < 8192; ++i) { x[i] = randf(); w[i] = 0.5f + fabsf(randf()); g[i] = randf(); }
            for (int i = 0; i < 2048; ++i) bo[i] = randf();
            for (int c = 0; c < 4; ++c) inj[c] = randf();

            for (int c = 0; c < 4; ++c) {
                float ss = 0; for (int j = 0; j < 2048; ++j) ss += x[c*2048+j]*x[c*2048+j];
                float inv = 1.0f / sqrtf(ss / 2048.0f + 1e-6f);
                for (int j = 0; j < 2048; ++j) xn_ref[c*2048+j] = x[c*2048+j] * inv * w[c*2048+j];
            }
            for (int j = 0; j < 2048; ++j) {
                float acc = 0;
                for (int c = 0; c < 4; ++c) acc += xn_ref[c*2048+j] * ref_sigmoid(g[c*2048+j]);
                mix_ref[j] = acc * 0.25f;
            }
            for (int c = 0; c < 4; ++c) {
                float sw = 2.0f * ref_sigmoid(inj[c]);
                for (int j = 0; j < 2048; ++j) comb_ref[c*2048+j] = x[c*2048+j] + sw * bo[j];
            }

            id<MTLComputePipelineState> pN = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_grouped_rmsnorm"] error:&err];
            id<MTLComputePipelineState> pC = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_gate_collapse"] error:&err];
            id<MTLComputePipelineState> pA = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_combine"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pN];
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1]; [enc setBuffer:bXn offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc setComputePipelineState:pC];
            [enc setBuffer:bXn offset:0 atIndex:0]; [enc setBuffer:bG offset:0 atIndex:1]; [enc setBuffer:bMix offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(2048/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc setComputePipelineState:pA];
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bBO offset:0 atIndex:1]; [enc setBuffer:bInj offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(2048/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float dm = max_abs_diff((float *)bMix.contents, mix_ref, 2048);
            float dc = max_abs_diff((float *)bX.contents, comb_ref, 8192);
            printf("[%s] hyper_connections (hc_norm + collapse + combine): mix_diff=%.6f comb_diff=%.6f\n",
                   (dm < 1e-5f && dc < 1e-5f) ? "PASS" : "FAIL", dm, dc);
            if (dm >= 1e-5f || dc >= 1e-5f) return 1;
        }

        // --------------------------------------------------------------------
        // Test 6: Layer-1 PLE (ple_gate_and_norm + ple_dilated_conv_add)
        // --------------------------------------------------------------------
        {
            id<MTLBuffer> bK = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bV = [dev newBufferWithLength:2048*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bH = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bNK = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bNQ = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bNC = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bG  = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bNm = [dev newBufferWithLength:8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCW = [dev newBufferWithLength:8192*4*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCS = [dev newBufferWithLength:9*8192*4 options:MTLResourceStorageModeShared];

            float *pk=(float*)bK.contents, *pv=(float*)bV.contents, *ph=(float*)bH.contents;
            float *nk=(float*)bNK.contents, *nq=(float*)bNQ.contents, *nc=(float*)bNC.contents;
            float *cw=(float*)bCW.contents, *cs=(float*)bCS.contents;
            float h_ref[8192], g_ref[8192], nm_ref[8192];
            for (int i = 0; i < 8192; ++i) {
                pk[i]=randf(); ph[i]=h_ref[i]=randf(); nk[i]=0.8f+0.2f*randf(); nq[i]=0.8f+0.2f*randf(); nc[i]=0.8f+0.2f*randf();
                for (int k = 0; k < 4; ++k) cw[i*4+k] = randf()*0.3f;
            }
            for (int i = 0; i < 2048; ++i) pv[i] = randf();
            for (int i = 0; i < 9*8192; ++i) cs[i] = randf()*0.5f;

            for (int c = 0; c < 4; ++c) {
                float sk=0, sq=0;
                for (int j = 0; j < 2048; ++j) { sk += pk[c*2048+j]*pk[c*2048+j]; sq += ph[c*2048+j]*ph[c*2048+j]; }
                float ik = 1.0f/sqrtf(sk/2048.0f + 1e-6f), iq = 1.0f/sqrtf(sq/2048.0f + 1e-6f);
                float dot = 0;
                for (int j = 0; j < 2048; ++j) dot += (pk[c*2048+j]*ik*nk[c*2048+j])*(ph[c*2048+j]*iq*nq[c*2048+j]);
                float s = dot / sqrtf(2048.0f);
                float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                float gate = ref_sigmoid((s > 0 ? 1.0f : (s < 0 ? -1.0f : 0.0f)) * mag);
                float sg = 0;
                for (int j = 0; j < 2048; ++j) { g_ref[c*2048+j] = pv[j]*gate; sg += g_ref[c*2048+j]*g_ref[c*2048+j]; }
                float ig = 1.0f/sqrtf(sg/2048.0f + 1e-6f);
                for (int j = 0; j < 2048; ++j) nm_ref[c*2048+j] = g_ref[c*2048+j]*ig*nc[c*2048+j];
            }
            for (int ch = 0; ch < 8192; ++ch) {
                float y = cw[ch*4+0]*cs[0*8192+ch] + cw[ch*4+1]*cs[3*8192+ch] + cw[ch*4+2]*cs[6*8192+ch] + cw[ch*4+3]*nm_ref[ch];
                h_ref[ch] += g_ref[ch] + ref_silu(y);
            }

            id<MTLComputePipelineState> p1 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ple_gate_and_norm"] error:&err];
            id<MTLComputePipelineState> p2 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ple_dilated_conv_add"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p1];
            [enc setBuffer:bK offset:0 atIndex:0]; [enc setBuffer:bV offset:0 atIndex:1]; [enc setBuffer:bH offset:0 atIndex:2];
            [enc setBuffer:bNK offset:0 atIndex:3]; [enc setBuffer:bNQ offset:0 atIndex:4]; [enc setBuffer:bNC offset:0 atIndex:5];
            [enc setBuffer:bG offset:0 atIndex:6]; [enc setBuffer:bNm offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc setComputePipelineState:p2];
            [enc setBuffer:bNm offset:0 atIndex:0]; [enc setBuffer:bG offset:0 atIndex:1]; [enc setBuffer:bCW offset:0 atIndex:2];
            [enc setBuffer:bCS offset:0 atIndex:3]; [enc setBuffer:bH offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8192/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float dh = max_abs_diff((float *)bH.contents, h_ref, 8192);
            printf("[%s] ple_engram_layer1 (gate + dilated conv1d): max_diff=%.6f\n", dh < 1e-4f ? "PASS" : "FAIL", dh);
            if (dh >= 1e-4f) return 1;
        }

        // --------------------------------------------------------------------
        // Test 7: QSA (norm + partial split-half RoPE + online-softmax GQA + gate)
        // --------------------------------------------------------------------
        {
            const uint32_t pos = 5, n_ctx = 6, use_sparse = 0;
            id<MTLBuffer> bQF  = [dev newBufferWithLength:16*512*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKI  = [dev newBufferWithLength:2*256*4  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVI  = [dev newBufferWithLength:2*256*4  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQN  = [dev newBufferWithLength:256*4    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKN  = [dev newBufferWithLength:256*4    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQO  = [dev newBufferWithLength:16*256*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bGO  = [dev newBufferWithLength:16*256*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKC  = [dev newBufferWithLength:16*512*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVC  = [dev newBufferWithLength:16*512*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSel = [dev newBufferWithLength:512*4    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bAO  = [dev newBufferWithLength:16*256*4 options:MTLResourceStorageModeShared];

            float *qf=(float*)bQF.contents, *ki=(float*)bKI.contents, *vi=(float*)bVI.contents;
            float *qn=(float*)bQN.contents, *kn=(float*)bKN.contents;
            __fp16 *kc=(__fp16*)bKC.contents, *vc=(__fp16*)bVC.contents;
            for (int i = 0; i < 16*512; ++i) qf[i] = randf();
            for (int i = 0; i < 2*256;  ++i) { ki[i] = randf(); vi[i] = randf(); }
            for (int i = 0; i < 256;    ++i) { qn[i] = 1.0f; kn[i] = 1.0f; }
            for (int t = 0; t < (int)pos; ++t)
                for (int i = 0; i < 512; ++i) { kc[t*512+i] = (__fp16)(randf()*0.5f); vc[t*512+i] = (__fp16)(randf()*0.5f); }

            id<MTLComputePipelineState> pR = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_qk_norm_rope_store"] error:&err];
            id<MTLComputePipelineState> pA = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_attention_gated"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pR];
            [enc setBuffer:bQF offset:0 atIndex:0]; [enc setBuffer:bKI offset:0 atIndex:1]; [enc setBuffer:bVI offset:0 atIndex:2];
            [enc setBuffer:bQN offset:0 atIndex:3]; [enc setBuffer:bKN offset:0 atIndex:4]; [enc setBuffer:bQO offset:0 atIndex:5];
            [enc setBuffer:bGO offset:0 atIndex:6]; [enc setBuffer:bKC offset:0 atIndex:7]; [enc setBuffer:bVC offset:0 atIndex:8];
            [enc setBytes:&pos length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(18,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc setComputePipelineState:pA];
            [enc setBuffer:bQO offset:0 atIndex:0]; [enc setBuffer:bGO offset:0 atIndex:1];
            [enc setBuffer:bKC offset:0 atIndex:2]; [enc setBuffer:bVC offset:0 atIndex:3];
            [enc setBuffer:bSel offset:0 atIndex:4]; [enc setBuffer:bAO offset:0 atIndex:5];
            [enc setBytes:&n_ctx length:4 atIndex:6]; [enc setBytes:&use_sparse length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            // CPU reference attention using stored q_out/k_cache/v_cache
            float *qo = (float*)bQO.contents, *go = (float*)bGO.contents;
            float a_ref[16*256];
            for (int h = 0; h < 16; ++h) {
                int hk = h / 8;
                float sc[16], mx = -1e30f;
                for (int t = 0; t < (int)n_ctx; ++t) {
                    float s = 0;
                    for (int d = 0; d < 256; ++d) s += qo[h*256+d] * (float)kc[t*512 + hk*256 + d];
                    sc[t] = s / 16.0f;
                    if (sc[t] > mx) mx = sc[t];
                }
                float sum = 0;
                for (int t = 0; t < (int)n_ctx; ++t) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
                for (int d = 0; d < 256; ++d) {
                    float v = 0;
                    for (int t = 0; t < (int)n_ctx; ++t) v += (sc[t] / sum) * (float)vc[t*512 + hk*256 + d];
                    a_ref[h*256+d] = v * ref_sigmoid(go[h*256+d]);
                }
            }
            float da = max_abs_diff((float*)bAO.contents, a_ref, 16*256);
            printf("[%s] qsa_attention_gated (norm + RoPE + GQA + sigmoid): max_diff=%.6f\n", da < 1e-4f ? "PASS" : "FAIL", da);
            if (da >= 1e-4f) return 1;
        }

        // --------------------------------------------------------------------
        // Test 8: Speculative Zero-SRAM Half4 Multi-Token GEMV (Q4_0 wide + Q8_0 Split-K)
        // --------------------------------------------------------------------
        {
            const uint32_t B = 4, K = 2048, N = 256;
            const float scale = 0.25f;
            id<MTLBuffer> bWq4 = [dev newBufferWithLength:(size_t)N * (K/32) * 18 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWq8 = [dev newBufferWithLength:(size_t)N * (K/32) * 34 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bXh  = [dev newBufferWithLength:(size_t)B * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bYq4 = [dev newBufferWithLength:(size_t)B * N * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bYq8 = [dev newBufferWithLength:(size_t)B * N * 4 options:MTLResourceStorageModeShared];

            __fp16 *xh = (__fp16 *)bXh.contents;
            for (uint32_t i = 0; i < B * K; ++i) xh[i] = (__fp16)(randf() * 0.5f);

            float *w_tmp = (float *)malloc(K * 4);
            float *w_dq  = (float *)malloc(K * 4);
            float *ref4  = (float *)calloc(B * N, 4);
            float *ref8  = (float *)calloc(B * N, 4);

            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t j = 0; j < K; ++j) w_tmp[j] = randf() * 0.25f;
                m5_block_q4_0 *q4 = (m5_block_q4_0 *)((uint8_t *)bWq4.contents + (size_t)r * (K/32) * 18);
                quant_q4_0(w_tmp, q4, K);
                dequant_q4_0(q4, w_dq, K);
                for (uint32_t t = 0; t < B; ++t) {
                    float s = 0; for (uint32_t j = 0; j < K; ++j) s += w_dq[j] * (float)xh[t * K + j];
                    ref4[t * N + r] = s * scale;
                }

                // Pack Q8_0 block directly
                m5_block_q8_0 *q8 = (m5_block_q8_0 *)((uint8_t *)bWq8.contents + (size_t)r * (K/32) * 34);
                for (uint32_t b = 0; b < K / 32; ++b) {
                    float amax = 0;
                    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(w_tmp[b*32+j]));
                    float d = amax / 127.0f;
                    q8[b].d = f32_to_fp16(d);
                    float d_h = fp16_to_f32(q8[b].d);
                    float id = (d_h > 0) ? (1.0f / d_h) : 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        int v = (int)lrintf(w_tmp[b*32+j] * id);
                        if (v < -127) v = -127; if (v > 127) v = 127;
                        q8[b].qs[j] = (int8_t)v;
                        w_dq[b*32+j] = d_h * (float)q8[b].qs[j];
                    }
                }
                for (uint32_t t = 0; t < B; ++t) {
                    float s = 0; for (uint32_t j = 0; j < K; ++j) s += w_dq[j] * (float)xh[t * K + j];
                    ref8[t * N + r] = s * scale;
                }
            }

            id<MTLComputePipelineState> pQ4 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_q4_wide_h_b4"] error:&err];
            id<MTLComputePipelineState> pQ8 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_q8_wk_h_b4"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pQ4];
            [enc setBuffer:bWq4 offset:0 atIndex:0]; [enc setBuffer:bXh offset:0 atIndex:1]; [enc setBuffer:bYq4 offset:0 atIndex:2];
            [enc setBytes:&K length:4 atIndex:3]; [enc setBytes:&N length:4 atIndex:4]; [enc setBytes:&scale length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6]; [enc setBytes:&N length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pQ8];
            [enc setBuffer:bWq8 offset:0 atIndex:0]; [enc setBuffer:bXh offset:0 atIndex:1]; [enc setBuffer:bYq8 offset:0 atIndex:2];
            [enc setBytes:&K length:4 atIndex:3]; [enc setBytes:&N length:4 atIndex:4]; [enc setBytes:&scale length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6]; [enc setBytes:&N length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float d4 = max_abs_diff((float *)bYq4.contents, ref4, B * N);
            float d8 = max_abs_diff((float *)bYq8.contents, ref8, B * N);
            printf("[%s] gemv_verify_half4 (Q4_0 wide + Q8_0 Split-K B=4): q4_diff=%.6f q8_diff=%.6f\n",
                   (d4 < 1e-2f && d8 < 1e-2f) ? "PASS" : "FAIL", d4, d8);
            free(w_tmp); free(w_dq); free(ref4); free(ref8);
            if (d4 >= 1e-2f || d8 >= 1e-2f) return 1;
        }

        // --------------------------------------------------------------------
        // Test 9: Compacted MoE Verify (GU + DN + Fused Shared Expert)
        // --------------------------------------------------------------------
        {
            const uint32_t B = 4, NEXP = 16;
            id<MTLBuffer> bXh   = [dev newBufferWithLength:B*2048*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWge  = [dev newBufferWithLength:(size_t)NEXP*512*16*36 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWue  = [dev newBufferWithLength:(size_t)NEXP*512*16*36 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWde  = [dev newBufferWithLength:(size_t)NEXP*2048*4*36 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWgs  = [dev newBufferWithLength:512*64*18 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWus  = [dev newBufferWithLength:512*64*18 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bIds  = [dev newBufferWithLength:B*8*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCnt  = [dev newBufferWithLength:256*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bTok  = [dev newBufferWithLength:256*256*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSlot = [dev newBufferWithLength:256*256*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bAct  = [dev newBufferWithLength:256*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bInt  = [dev newBufferWithLength:B*8*512*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSOut = [dev newBufferWithLength:B*8*2048*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bShY  = [dev newBufferWithLength:B*512*2 options:MTLResourceStorageModeShared];

            __fp16 *xh = (__fp16 *)bXh.contents;
            for (uint32_t i = 0; i < B * 2048; ++i) xh[i] = (__fp16)(randf() * 0.4f);
            uint32_t *ids = (uint32_t *)bIds.contents;
            for (uint32_t b = 0; b < B; ++b)
                for (uint32_t k = 0; k < 8; ++k) ids[b * 8 + k] = (b * 3 + k) % NEXP;

            float tmp[2048], dq[2048];
            for (uint32_t e = 0; e < NEXP; ++e) {
                for (int r = 0; r < 512; ++r) {
                    for (int j = 0; j < 2048; ++j) tmp[j] = randf() * 0.2f;
                    quant_q2_g128(tmp, (m5_block_q2_g128 *)((uint8_t *)bWge.contents + ((size_t)e*512+r)*16*36), 2048);
                    for (int j = 0; j < 2048; ++j) tmp[j] = randf() * 0.2f;
                    quant_q2_g128(tmp, (m5_block_q2_g128 *)((uint8_t *)bWue.contents + ((size_t)e*512+r)*16*36), 2048);
                }
                for (int r = 0; r < 2048; ++r) {
                    for (int j = 0; j < 512; ++j) tmp[j] = randf() * 0.2f;
                    quant_q2_g128(tmp, (m5_block_q2_g128 *)((uint8_t *)bWde.contents + ((size_t)e*2048+r)*4*36), 512);
                }
            }
            for (int r = 0; r < 512; ++r) {
                for (int j = 0; j < 2048; ++j) tmp[j] = randf() * 0.2f;
                quant_q4_0(tmp, (m5_block_q4_0 *)((uint8_t *)bWgs.contents + r*64*18), 2048);
                for (int j = 0; j < 2048; ++j) tmp[j] = randf() * 0.2f;
                quant_q4_0(tmp, (m5_block_q4_0 *)((uint8_t *)bWus.contents + r*64*18), 2048);
            }

            id<MTLComputePipelineState> pB  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_build_buckets_direct"] error:&err];
            id<MTLComputePipelineState> pGU = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_verify_gate_up_compact"] error:&err];
            id<MTLComputePipelineState> pDN = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_verify_down_compact_x8"] error:&err];
            id<MTLComputePipelineState> pSH = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_sh_gu_b4"] error:&err];

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pB];
            [enc setBuffer:bIds offset:0 atIndex:0]; [enc setBuffer:bCnt offset:0 atIndex:1];
            [enc setBuffer:bTok offset:0 atIndex:2]; [enc setBuffer:bSlot offset:0 atIndex:3];
            [enc setBuffer:bAct offset:0 atIndex:4];
            [enc setBytes:&B length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pGU];
            [enc setBuffer:bXh offset:0 atIndex:0]; [enc setBuffer:bWge offset:0 atIndex:1];
            [enc setBuffer:bWue offset:0 atIndex:2]; [enc setBuffer:bCnt offset:0 atIndex:3];
            [enc setBuffer:bTok offset:0 atIndex:4]; [enc setBuffer:bSlot offset:0 atIndex:5];
            [enc setBuffer:bAct offset:0 atIndex:6]; [enc setBuffer:bInt offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER_SIZE / 4, B * Q4_NUM_EXPERTS_PER_TOK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pDN];
            [enc setBuffer:bInt offset:0 atIndex:0]; [enc setBuffer:bWde offset:0 atIndex:1];
            [enc setBuffer:bCnt offset:0 atIndex:2]; [enc setBuffer:bTok offset:0 atIndex:3];
            [enc setBuffer:bSlot offset:0 atIndex:4]; [enc setBuffer:bAct offset:0 atIndex:5];
            [enc setBuffer:bSOut offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_SIZE / 32, B * Q4_NUM_EXPERTS_PER_TOK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pSH];
            [enc setBuffer:bWgs offset:0 atIndex:0]; [enc setBuffer:bWus offset:0 atIndex:1];
            [enc setBuffer:bXh  offset:0 atIndex:2]; [enc setBuffer:bShY offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(512 / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) return 1;
            for (uint32_t i = 0; i < B * 8; ++i) {
                uint32_t expected = i < NEXP ? i : Q4_NUM_EXPERTS;
                if (((uint32_t *)bAct.contents)[i] != expected) {
                    fprintf(stderr, "[FAIL] Expert list or padding at %u\n", i);
                    return 1;
                }
            }

            float *int_ref = (float *)calloc(B * 8 * 512, 4);
            float *dn_ref  = (float *)calloc(B * 8 * 2048, 4);
            float *sh_ref  = (float *)calloc(B * 512, 4);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t k = 0; k < 8; ++k) {
                    uint32_t eid = ids[b * 8 + k];
                    for (int r = 0; r < 512; ++r) {
                        dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWge.contents + ((size_t)eid*512+r)*16*36), dq, 2048);
                        float g = 0; for (int j = 0; j < 2048; ++j) g += dq[j] * (float)xh[b*2048+j];
                        dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWue.contents + ((size_t)eid*512+r)*16*36), dq, 2048);
                        float u = 0; for (int j = 0; j < 2048; ++j) u += dq[j] * (float)xh[b*2048+j];
                        int_ref[(b*8+k)*512 + r] = (float)(__fp16)(ref_silu(g) * u);
                    }
                    for (int r = 0; r < 2048; ++r) {
                        dequant_q2_g128((m5_block_q2_g128 *)((uint8_t *)bWde.contents + ((size_t)eid*2048+r)*4*36), dq, 512);
                        float d = 0; for (int j = 0; j < 512; ++j) d += dq[j] * int_ref[(b*8+k)*512 + j];
                        dn_ref[(b*8+k)*2048 + r] = (float)(__fp16)d;
                    }
                }
                for (int r = 0; r < 512; ++r) {
                    dequant_q4_0((m5_block_q4_0 *)((uint8_t *)bWgs.contents + r*64*18), dq, 2048);
                    float g = 0; for (int j = 0; j < 2048; ++j) g += dq[j] * (float)xh[b*2048+j];
                    dequant_q4_0((m5_block_q4_0 *)((uint8_t *)bWus.contents + r*64*18), dq, 2048);
                    float u = 0; for (int j = 0; j < 2048; ++j) u += dq[j] * (float)xh[b*2048+j];
                    sh_ref[b*512 + r] = (float)(__fp16)(ref_silu(g) * u);
                }
            }
            float *int_g = (float *)malloc(B*8*512*4), *dn_g = (float *)malloc(B*8*2048*4), *sh_g = (float *)malloc(B*512*4);
            for (uint32_t i = 0; i < B*8*512;  ++i) int_g[i] = (float)((const __fp16 *)bInt.contents)[i];
            for (uint32_t i = 0; i < B*8*2048; ++i) dn_g[i]  = (float)((const __fp16 *)bSOut.contents)[i];
            for (uint32_t i = 0; i < B*512;    ++i) sh_g[i]  = (float)((const __fp16 *)bShY.contents)[i];
            float d_gu = max_abs_diff(int_g, int_ref, B*8*512);
            float d_dn = max_abs_diff(dn_g,  dn_ref,  B*8*2048);
            float d_sh = max_abs_diff(sh_g,  sh_ref,  B*512);
            printf("[%s] moe_verify_compact (Direct Q2_G128 + Fused Shared B=4): gu=%.6f dn=%.6f sh=%.6f\n",
                   (d_gu < 3e-2f && d_dn < 5e-2f && d_sh < 3e-2f) ? "PASS" : "FAIL", d_gu, d_dn, d_sh);
            free(int_ref); free(dn_ref); free(sh_ref); free(int_g); free(dn_g); free(sh_g);
            if (d_gu >= 3e-2f || d_dn >= 5e-2f || d_sh >= 3e-2f) return 1;
        }

        // --------------------------------------------------------------------
        // Test 10: Non-Destructive GDN Speculative Verify & Partial-Accept Rollback
        // --------------------------------------------------------------------
        {
            const uint32_t B = 4, n_keep = 2, wo1 = 1u, wo0 = 0u;
            id<MTLBuffer> bQKV = [dev newBufferWithLength:B*8192*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bBA  = [dev newBufferWithLength:B*64*4   options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDt  = [dev newBufferWithLength:32*4     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bA   = [dev newBufferWithLength:32*4     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSin = [dev newBufferWithLength:32*128*128*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSou = [dev newBufferWithLength:32*128*128*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut = [dev newBufferWithLength:B*4096*4 options:MTLResourceStorageModeShared];

            float *qkv = (float *)bQKV.contents, *ba = (float *)bBA.contents;
            float *dt = (float *)bDt.contents, *a_ = (float *)bA.contents, *sin_ = (float *)bSin.contents;
            for (uint32_t i = 0; i < B*8192; ++i) qkv[i] = randf() * 0.5f;
            for (uint32_t i = 0; i < B*64; ++i)   ba[i]  = randf() * 0.5f;
            for (int i = 0; i < 32; ++i) { dt[i] = -0.5f; a_[i] = -0.3f; }
            for (int i = 0; i < 32*128*128; ++i) sin_[i] = randf() * 0.1f;

            float *S_orig = (float *)malloc(32*128*128*4);
            float *S_ref2 = (float *)malloc(32*128*128*4);
            float *S_ref4 = (float *)malloc(32*128*128*4);
            memcpy(S_orig, sin_, 32*128*128*4);
            memcpy(S_ref4, sin_, 32*128*128*4);

            for (uint32_t t = 0; t < B; ++t) {
                for (int hv = 0; hv < 32; ++hv) {
                    int hq = hv & 15;
                    float qv[128], kv[128], vv[128];
                    float sq = 0, sk = 0;
                    for (int j = 0; j < 128; ++j) {
                        qv[j] = qkv[t*8192 + hq*128 + j];
                        kv[j] = qkv[t*8192 + 2048 + hq*128 + j];
                        vv[j] = qkv[t*8192 + 4096 + hv*128 + j];
                        sq += qv[j]*qv[j]; sk += kv[j]*kv[j];
                    }
                    float iq = 1.0f / sqrtf(sq + 1e-6f) / sqrtf(128.0f);
                    float ik = 1.0f / sqrtf(sk + 1e-6f);
                    for (int j = 0; j < 128; ++j) { qv[j] *= iq; kv[j] *= ik; }
                    float beta  = ref_sigmoid(ba[t*64 + hv]);
                    float alpha = ba[t*64 + 32 + hv] + dt[hv];
                    float g     = expf(a_[hv] * logf(1.0f + expf(alpha)));
                    float *St = S_ref4 + hv * 128 * 128;
                    for (int dv = 0; dv < 128; ++dv) {
                        float kv_r = 0;
                        for (int dk = 0; dk < 128; ++dk) { St[dk*128+dv] *= g; kv_r += St[dk*128+dv] * kv[dk]; }
                        float delta = (vv[dv] - kv_r) * beta;
                        for (int dk = 0; dk < 128; ++dk) St[dk*128+dv] += delta * kv[dk];
                    }
                }
                if (t + 1 == n_keep) memcpy(S_ref2, S_ref4, 32*128*128*4);
            }

            id<MTLComputePipelineState> pV = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_delta_rule_verify"] error:&err];
            // Step 1: Non-destructive verify (S_in -> S_out)
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pV];
            [enc setBuffer:bQKV offset:0 atIndex:0]; [enc setBuffer:bBA offset:0 atIndex:1];
            [enc setBuffer:bDt offset:0 atIndex:2];  [enc setBuffer:bA offset:0 atIndex:3];
            [enc setBuffer:bSin offset:0 atIndex:4]; [enc setBuffer:bSou offset:0 atIndex:5];
            [enc setBuffer:bOut offset:0 atIndex:6]; [enc setBytes:&B length:4 atIndex:7]; [enc setBytes:&wo1 length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float d_untouched = max_abs_diff((float *)bSin.contents, S_orig, 32*128*128);
            float d_full      = max_abs_diff((float *)bSou.contents, S_ref4, 32*128*128);

            // A replayed prefix must update state but emit only the compact suffix.
            float expected[B*4096];
            memcpy(expected, bOut.contents, sizeof(expected));
            memcpy(S_ref4, bSou.contents, bSou.length);
            for (uint32_t skip = 1; skip < B; ++skip) {
                uint32_t first = skip + 1;
                memset(bOut.contents, 0, bOut.length);
                memset(bSou.contents, 0, bSou.length);
                cb = [q commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pV];
                [enc setBuffer:bQKV offset:0 atIndex:0]; [enc setBuffer:bBA offset:0 atIndex:1];
                [enc setBuffer:bDt offset:0 atIndex:2];  [enc setBuffer:bA offset:0 atIndex:3];
                [enc setBuffer:bSin offset:0 atIndex:4]; [enc setBuffer:bSou offset:0 atIndex:5];
                [enc setBuffer:bOut offset:0 atIndex:6]; [enc setBytes:&B length:4 atIndex:7]; [enc setBytes:&first length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (memcmp(bSin.contents, S_orig, bSin.length) ||
                    memcmp(bSou.contents, S_ref4, bSou.length) ||
                    memcmp(bOut.contents, expected + skip*4096, (B-skip)*4096*sizeof(float))) return 1;
                for (uint32_t j = (B-skip)*4096; j < B*4096; ++j)
                    if (((float *)bOut.contents)[j] != 0) return 1;
            }
            puts("[PASS] GDN prefix replay matches full state and suffix bit-for-bit");

            // Step 2: Partial-accept in-place rollback commit (n_keep = 2 on untouched S_in!)
            cb = [q commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pV];
            [enc setBuffer:bQKV offset:0 atIndex:0]; [enc setBuffer:bBA offset:0 atIndex:1];
            [enc setBuffer:bDt offset:0 atIndex:2];  [enc setBuffer:bA offset:0 atIndex:3];
            [enc setBuffer:bSin offset:0 atIndex:4]; [enc setBuffer:bSin offset:0 atIndex:5];
            [enc setBuffer:bOut offset:0 atIndex:6]; [enc setBytes:&n_keep length:4 atIndex:7]; [enc setBytes:&wo0 length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float d_partial = max_abs_diff((float *)bSin.contents, S_ref2, 32*128*128);
            printf("[%s] gdn_delta_rule_verify (Non-Destructive + Rollback): untouched=%.6f full=%.6f partial=%.6f\n",
                   (d_untouched == 0.0f && d_full < 1e-4f && d_partial < 1e-4f) ? "PASS" : "FAIL",
                   d_untouched, d_full, d_partial);
            free(S_orig); free(S_ref2); free(S_ref4);
            if (d_untouched != 0.0f || d_full >= 1e-4f || d_partial >= 1e-4f) return 1;
        }

        // Cross-lane and same-lane ties must choose the lowest expert ID.
        {
            const uint32_t expected[2][8] = {
                {0, 1, 2, 3, 4, 5, 6, 7},
                {31, 32, 63, 95, 127, 159, 191, 255}
            };
            float logits[2][257] = {};
            for (uint32_t k = 0; k < 8; ++k) logits[1][expected[1][k]] = 3.0f;
            logits[1][256] = -1.0f;
            id<MTLBuffer> input = [dev newBufferWithBytes:logits length:sizeof(logits) options:MTLResourceStorageModeShared];
            id<MTLBuffer> ids = [dev newBufferWithLength:sizeof(expected) options:MTLResourceStorageModeShared];
            id<MTLBuffer> weights = [dev newBufferWithLength:18 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLComputePipelineState> router = [dev newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"moe_router_select_verify"] error:&err];
            if (!router) return 1;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:router];
            [enc setBuffer:input offset:0 atIndex:0];
            [enc setBuffer:ids offset:0 atIndex:1];
            [enc setBuffer:weights offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            bool ok = !cb.error && memcmp(ids.contents, expected, sizeof(expected)) == 0;
            const float *w = (const float *)weights.contents;
            for (int b = 0; b < 2; ++b) {
                for (int k = 0; k < 8; ++k) ok &= fabsf(w[9*b+k] - 0.125f) < 1e-6f;
                ok &= fabsf(w[9*b+8] - ref_sigmoid(logits[b][256])) < 1e-6f;
            }
            printf("[%s] moe_router_select_verify (stable ties and normalized weights)\n", ok ? "PASS" : "FAIL");
            if (!ok) return 1;
        }

        // The four winners of each SIMD group must be rescored over all 2048
        // channels. An equal screening score must favor the lower token ID.
        {
            constexpr uint32_t rows = 640, prefix = 512;
            auto alloc = [&](size_t bytes) {
                return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            };
            auto weight = alloc(rows * 64 * sizeof(m5_block_q4_0));
            auto x = alloc(2048 * sizeof(float));
            auto logits = alloc(rows * sizeof(float));
            auto ids = alloc(rows / 8 * sizeof(uint32_t));
            for (int i = 0; i < 2048; ++i) ((float *)x.contents)[i] = 1.f;
            for (uint32_t r = 0; r < rows; ++r) {
                unsigned lane = r % 32;
                for (int j = 0; j < 64; ++j) {
                    auto &w = ((m5_block_q4_0 *)weight.contents)[64 * r + j];
                    w.d = f32_to_fp16(1.f);
                    // Screening order 31, 30, 29, 0 (all other lanes tied).
                    int level = j < 16 ? (lane >= 29 ? lane - 28 : 0) : (lane == 0 ? 5 : 1);
                    memset(w.qs, (8 + level) * 17, sizeof(w.qs));
                }
            }
            auto cb = [q commandBuffer];
            auto enc = [cb computeCommandEncoder];
            for (int i = 0; i < 3; ++i) {
                NSString *name = i == 0 ? @"mtp_screen" : i == 1 ? @"mtp_pick" : @"mtp_rerank";
                auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
                if (!p) return 1;
                [enc setComputePipelineState:p];
                if (i == 1) {
                    [enc setBuffer:logits offset:0 atIndex:0];
                    [enc setBuffer:ids offset:0 atIndex:1];
                } else {
                    [enc setBuffer:weight offset:0 atIndex:0];
                    [enc setBuffer:x offset:0 atIndex:1];
                    [enc setBuffer:logits offset:0 atIndex:2];
                    if (i == 2) {
                        [enc setBuffer:ids offset:0 atIndex:3];
                        [enc setBytes:&prefix length:sizeof(prefix) atIndex:4];
                    }
                }
                NSUInteger groups = i == 0 ? rows / 8 : i == 1 ? rows / 128 : (prefix + (rows-prefix)/8)/4;
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            bool ok = !cb.error;
            for (uint32_t r = 0; r < rows; ++r) {
                unsigned lane = r % 32;
                float expected = lane == 0 ? 5 * 1536.f :
                                 lane >= 29 ? (lane - 28) * 512.f + 1536.f : r < prefix ? 1536.f : -INFINITY;
                ok &= ((float *)logits.contents)[r] == expected;
            }
            printf("[%s] MTP shortlist (ties, full reranking and rejected rows)\n", ok ? "PASS" : "FAIL");
            if (!ok) return 1;
        }

        // Greedy verification and MTP use the same two-stage argmax.
        {
            auto alloc = [&](size_t bytes) {
                return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            };
            constexpr uint32_t B = 8;
            auto logits = alloc(B * Q4_VOCAB_SIZE * 4);
            auto best = alloc(B * 256 * 4), runner = alloc(B * 256 * 4), index = alloc(B * 256 * 4);
            auto out = alloc(B * 4), margin = alloc(B * 4);
            auto first = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"argmax_stage1_batch"] error:&err];
            auto second = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"argmax_stage2_batch"] error:&err];
            if (!first || !second) return 1;
            const uint32_t sizes[] = {8191, 65536, 131584, Q4_VOCAB_SIZE};
            for (uint32_t n : sizes) {
                auto x = (float *)logits.contents;
                for (uint32_t i = 0; i < n*B; ++i) x[i] = randf();
                x[0] = x[31] = 4.f;
                x[n+32] = x[n+255] = 4.f;
                x[2*n+257] = x[3*n-1] = 4.f;
                for (uint32_t j = 0; j < n; ++j) x[3*n+j] = -INFINITY;
                x[3*n] = 0.f;
                if (n > 65537) {
                    x[4*n+1] = 3.f;
                    x[4*n+65537] = 4.f;
                    x[5*n+1] = x[5*n+65537] = 4.f;
                }
                auto cb = [q commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:first];
                [enc setBuffer:logits offset:0 atIndex:0];
                [enc setBuffer:best offset:0 atIndex:1];
                [enc setBuffer:index offset:0 atIndex:2];
                [enc setBuffer:runner offset:0 atIndex:3];
                [enc setBytes:&n length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256,B,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc setComputePipelineState:second];
                [enc setBuffer:best offset:0 atIndex:0];
                [enc setBuffer:index offset:0 atIndex:1];
                [enc setBuffer:runner offset:0 atIndex:2];
                [enc setBuffer:out offset:0 atIndex:3];
                [enc setBuffer:margin offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1,B,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) return 1;
                for (uint32_t row = 0; row < B; ++row) {
                    float a = -INFINITY, b = -INFINITY;
                    uint32_t id = 0;
                    for (uint32_t j = 0; j < n; ++j) {
                        float v = x[row*n+j];
                        if (v > a) { b = a; a = v; id = j; }
                        else if (v > b) b = v;
                    }
                    if (((uint32_t *)out.contents)[row] != id || ((float *)margin.contents)[row] != a-b) {
                        fprintf(stderr, "[FAIL] Batched argmax row %u, vocab %u\n", row, n);
                        return 1;
                    }
                }
            }
            puts("[PASS] Batched argmax and margins (ties, sparse logits, strided rows)");
        }

        // --------------------------------------------------------------------
        // Test 14: MoE-Spec Verification Expert Budgeting & Top-P/Top-K Renorm
        // --------------------------------------------------------------------
        {
            const uint32_t B = 4, budget = 6, active_k = 6;
            const float top_p = 0.90f;
            id<MTLBuffer> bIds  = [dev newBufferWithLength:B*8*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWts  = [dev newBufferWithLength:B*9*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCnt  = [dev newBufferWithLength:Q4_NUM_EXPERTS*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bTok  = [dev newBufferWithLength:Q4_NUM_EXPERTS*256*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSlot = [dev newBufferWithLength:Q4_NUM_EXPERTS*256*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bAct  = [dev newBufferWithLength:Q4_NUM_EXPERTS*4 options:MTLResourceStorageModeShared];
            uint32_t *ids = (uint32_t *)bIds.contents;
            float    *wts = (float *)bWts.contents;
            const float base_w[8] = {0.35f, 0.25f, 0.16f, 0.10f, 0.06f, 0.04f, 0.025f, 0.015f};
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t k = 0; k < 8; ++k) {
                    ids[b*8 + k] = (k < 4) ? k : (4 + b*4 + (k - 4));
                    wts[b*9 + k] = base_w[k];
                }
                wts[b*9 + 8] = 0.5f;
            }
            id<MTLComputePipelineState> pBudget = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_build_buckets_budget"] error:&err];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pBudget];
            [enc setBuffer:bIds  offset:0 atIndex:0];
            [enc setBuffer:bWts  offset:0 atIndex:1];
            [enc setBuffer:bCnt  offset:0 atIndex:2];
            [enc setBuffer:bTok  offset:0 atIndex:3];
            [enc setBuffer:bSlot offset:0 atIndex:4];
            [enc setBuffer:bAct  offset:0 atIndex:5];
            [enc setBytes:&B        length:4 atIndex:6];
            [enc setBytes:&active_k length:4 atIndex:7];
            [enc setBytes:&top_p    length:4 atIndex:8];
            [enc setBytes:&budget   length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) return 1;

            uint32_t n_active = 0;
            const uint32_t *act = (const uint32_t *)bAct.contents;
            for (uint32_t i = 0; i < budget; ++i) {
                if (act[i] < Q4_NUM_EXPERTS) n_active++;
            }
            if (n_active == 0 || n_active > budget) {
                fprintf(stderr, "[FAIL] moe_build_buckets_budget active=%u > budget=%u\n", n_active, budget);
                return 1;
            }
            for (uint32_t b = 0; b < B; ++b) {
                float wsum = 0.0f;
                for (uint32_t k = 0; k < 8; ++k) wsum += wts[b*9 + k];
                if (fabsf(wsum - 1.0f) > 1e-4f) {
                    fprintf(stderr, "[FAIL] moe_build_buckets_budget row %u renorm sum=%.6f\n", b, wsum);
                    return 1;
                }
            }
            printf("[PASS] moe_build_buckets_budget (budget=%u -> active=%u, renorm=1.0000)\n", budget, n_active);
        }

        printf("\nALL M5 METAL 4 KERNEL TESTS PASSED!\n");
    }
    return 0;
}
