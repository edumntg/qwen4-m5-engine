// src/engine.mm
// Bare-metal Objective-C++ Metal 4 host runtime for Qwen4-35B-A3B (+ 20B Engram) on Apple M5.
// Zero llama.cpp, zero MLX, zero Core ML.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.h"
#include "m5_format.h"
#include "engram.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <mach/mach.h>

#define Q4_HIDDEN    Q4_HIDDEN_SIZE
#define Q4_MOE_INTER Q4_MOE_INTER_SIZE

// Tensor binding into one of our zero-copy page-aligned MTLBuffer chunks
struct TensorRef {
    __unsafe_unretained id<MTLBuffer> buf = nil;
    NSUInteger offset = 0;
    uint32_t   dtype  = 0;
    uint64_t   dims[4] = {0, 0, 0, 0};
};

struct LayerWeights {
    // Hyper-connections (attention + FFN)
    TensorRef hc_attn_norm;
    TensorRef hc_attn_down_inject;
    TensorRef hc_attn_up;
    TensorRef hc_ffn_norm;
    TensorRef hc_ffn_down_inject;
    TensorRef hc_ffn_up;

    // Layer 1 PLE (Engram injection)
    TensorRef ple_key;
    TensorRef ple_value;
    TensorRef ple_norm_key;
    TensorRef ple_norm_query;
    TensorRef ple_norm_conv;
    TensorRef ple_conv1d;

    // Gated DeltaNet (30 layers)
    TensorRef attn_qkv_gate;
    TensorRef ssm_beta_alpha;
    TensorRef ssm_conv1d;
    TensorRef ssm_dt;
    TensorRef ssm_a;
    TensorRef ssm_norm;
    TensorRef ssm_out;

    // QSA Sparse Attention (10 layers)
    TensorRef attn_q;
    TensorRef attn_k;
    TensorRef attn_v;
    TensorRef attn_output;
    TensorRef attn_q_norm;
    TensorRef attn_k_norm;
    TensorRef idx_q_proj;
    TensorRef idx_k_proj;
    TensorRef idx_q_norm;
    TensorRef idx_k_norm;

    // MoE FFN (all 40 layers)
    TensorRef ffn_gate_inp;
    TensorRef ffn_gate_exps;
    TensorRef ffn_up_exps;
    TensorRef ffn_down_exps;
    TensorRef ffn_gate_inp_shexp;
    TensorRef ffn_gate_shexp;
    TensorRef ffn_up_shexp;
    TensorRef ffn_down_shexp;
};

struct q4_engine {
    id<MTLDevice>       dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary>      lib;

    // Compiled Metal 4 compute pipelines (decode + M5 NAX batched prefill)
    id<MTLComputePipelineState> pso_gemv_q8;
    id<MTLComputePipelineState> pso_gemv_q8_widek;
    id<MTLComputePipelineState> pso_gemv_q4;
    id<MTLComputePipelineState> pso_gemv_q4_wide;
    id<MTLComputePipelineState> pso_f32_to_f16;
    id<MTLComputePipelineState> pso_gemm_q8_nax;
    id<MTLComputePipelineState> pso_gemm_q4_nax;
    id<MTLComputePipelineState> pso_gemm_q8_nax_32;
    id<MTLComputePipelineState> pso_gemm_q4_nax_32;
    id<MTLComputePipelineState> pso_gemm_f16_nax;
    id<MTLComputePipelineState> pso_hc_init;
    id<MTLComputePipelineState> pso_hc_norm;
    id<MTLComputePipelineState> pso_hc_silu;
    id<MTLComputePipelineState> pso_hc_collapse;
    id<MTLComputePipelineState> pso_hc_up_col_q4;
    id<MTLComputePipelineState> pso_hc_up_col_q8;
    id<MTLComputePipelineState> pso_hc_combine;
    id<MTLComputePipelineState> pso_hc_comb_norm;
    id<MTLComputePipelineState> pso_argmax1;
    id<MTLComputePipelineState> pso_argmax2;
    id<MTLComputePipelineState> pso_ple_gate_norm;
    id<MTLComputePipelineState> pso_ple_conv_add;
    id<MTLComputePipelineState> pso_gdn_conv;
    id<MTLComputePipelineState> pso_gdn_delta;
    id<MTLComputePipelineState> pso_qsa_norm_rope;
    id<MTLComputePipelineState> pso_qsa_idx_upd;
    id<MTLComputePipelineState> pso_qsa_idx_score;
    id<MTLComputePipelineState> pso_qsa_sel_top512;
    id<MTLComputePipelineState> pso_qsa_attn;
    id<MTLComputePipelineState> pso_moe_router_mm;
    id<MTLComputePipelineState> pso_moe_router_sel;
    id<MTLComputePipelineState> pso_moe_gate_up;
    id<MTLComputePipelineState> pso_moe_down;

    // Batched prefill pipelines
    id<MTLComputePipelineState> pso_hc_init_b;
    id<MTLComputePipelineState> pso_hc_norm_b;
    id<MTLComputePipelineState> pso_hc_silu_b;
    id<MTLComputePipelineState> pso_hc_collapse_b;
    id<MTLComputePipelineState> pso_hc_combine_b;
    id<MTLComputePipelineState> pso_hc_comb_norm_b;
    id<MTLComputePipelineState> pso_ple_gate_norm_b;
    id<MTLComputePipelineState> pso_ple_conv_add_b;
    id<MTLComputePipelineState> pso_gdn_conv_b;
    id<MTLComputePipelineState> pso_gdn_delta_b;
    id<MTLComputePipelineState> pso_gdn_rms_f16_b;
    id<MTLComputePipelineState> pso_qsa_norm_rope_b;
    id<MTLComputePipelineState> pso_qsa_idx_k_b;
    id<MTLComputePipelineState> pso_qsa_attn_b;
    id<MTLComputePipelineState> pso_moe_router_b;
    id<MTLComputePipelineState> pso_moe_buckets;
    id<MTLComputePipelineState> pso_moe_grp_gu;
    id<MTLComputePipelineState> pso_moe_grp_dn;
    id<MTLComputePipelineState> pso_moe_red_sh;
    id<MTLComputePipelineState> pso_swiglu_f16;

    // Zero-copy mmap of qwen4_core.m5bin + page-aligned MTLBuffer chunks (<= 2 GB each)
    int      core_fd;
    void    *core_mmap;
    size_t   core_size;
    NSMutableArray<id<MTLBuffer>> *weight_chunks;

    // Weights
    TensorRef    output_w;
    TensorRef    output_hc_norm;
    TensorRef    output_hc_down;
    TensorRef    output_hc_up;
    LayerWeights layers[Q4_NUM_LAYERS];

    // Zero-RAM NVMe Engram + Embedding streamer
    engram_streamer_t engram;

    // Static shared activation buffers (zero allocations during generation!)
    id<MTLBuffer> buf_emb;           // [2048] f32
    id<MTLBuffer> buf_res_hc;        // [8192] f32
    id<MTLBuffer> buf_xn;            // [8192] f32
    id<MTLBuffer> buf_hc_lo_inj;     // [260]  f32 (0..255 lo, 256..259 inject)
    id<MTLBuffer> buf_hc_gate;       // [8192] f32
    id<MTLBuffer> buf_cur;           // [2048] f32
    id<MTLBuffer> buf_block_out;     // [2048] f32

    // Layer 1 PLE scratch & dilated conv history
    id<MTLBuffer> buf_ple_emb;       // [2048] f32 (written by background NVMe prefetch thread!)
    id<MTLBuffer> buf_ple_key;       // [8192] f32
    id<MTLBuffer> buf_ple_val;       // [2048] f32
    id<MTLBuffer> buf_ple_gated;     // [8192] f32
    id<MTLBuffer> buf_ple_normed;    // [8192] f32
    id<MTLBuffer> buf_ple_conv_st;   // [9 * 8192] f32

    // Gated DeltaNet scratch & recurrent states (30 layers)
    id<MTLBuffer> buf_qkvz;          // [12288] f32
    id<MTLBuffer> buf_ba;            // [64]    f32
    id<MTLBuffer> buf_qkv_conv;      // [8192]  f32
    id<MTLBuffer> buf_gdn_out;       // [4096]  f32
    id<MTLBuffer> gdn_conv_states[Q4_NUM_LAYERS]; // [3 * 8192] f32
    id<MTLBuffer> gdn_ssm_states[Q4_NUM_LAYERS];  // [32 * 128 * 128] f32 (2 MB/layer)

    // QSA scratch & KV/indexer caches (10 layers)
    int           max_ctx;
    id<MTLBuffer> buf_q_full;        // [8192] f32
    id<MTLBuffer> buf_k_in;          // [512]  f32
    id<MTLBuffer> buf_v_in;          // [512]  f32
    id<MTLBuffer> buf_q_cur;         // [4096] f32
    id<MTLBuffer> buf_q_gate;        // [4096] f32
    id<MTLBuffer> buf_attn_out;      // [4096] f32
    id<MTLBuffer> buf_idx_q_raw;     // [512]  f32
    id<MTLBuffer> buf_idx_k_raw;     // [128]  f32
    id<MTLBuffer> buf_idx_q_cur;     // [512]  f32
    id<MTLBuffer> buf_idx_scores;    // [max_ctx/4] f32
    id<MTLBuffer> buf_sel_blocks;    // [512]  int32
    id<MTLBuffer> qsa_k_cache[Q4_NUM_LAYERS];     // [max_ctx, 2, 256] fp16
    id<MTLBuffer> qsa_v_cache[Q4_NUM_LAYERS];     // [max_ctx, 2, 256] fp16
    id<MTLBuffer> qsa_idx_k_raw[Q4_NUM_LAYERS];   // [max_ctx, 128]    fp16
    id<MTLBuffer> qsa_idx_k_pool[Q4_NUM_LAYERS];  // [max_ctx/4, 128]  fp16

    // MoE scratch
    id<MTLBuffer> buf_router_logits; // [257] f32
    id<MTLBuffer> buf_top_ids;       // [8] uint32
    id<MTLBuffer> buf_top_w;         // [9] f32
    id<MTLBuffer> buf_moe_inter;     // [9 * 512] f32

    // Output logits + GPU argmax + FP16 MoE router table (40 MiB -> halves router BW!)
    id<MTLBuffer> buf_logits;        // [Q4_VOCAB_SIZE] f32
    id<MTLBuffer> buf_argmax_vals;   // [256] f32
    id<MTLBuffer> buf_argmax_ids;    // [256] i32
    id<MTLBuffer> buf_argmax_out;    // [1]   i32
    id<MTLBuffer> buf_router_f16;    // [40, 256, 2048] fp16 (40 MiB)

    // Batched prefill arena (max B = 64 tokens; ~22 MB total)
    id<MTLBuffer> b_emb;             // [64, 2048] f32
    id<MTLBuffer> b_res_hc;          // [64, 8192] f32
    id<MTLBuffer> b_xn;              // [64, 8192] f32
    id<MTLBuffer> b_f16_tmp;         // [64, 8192] f16 (input scratch for NAX GEMM)
    id<MTLBuffer> b_hc_lo_inj;       // [64, 260]  f32
    id<MTLBuffer> b_hc_gate;         // [64, 8192] f32
    id<MTLBuffer> b_cur;             // [64, 2048] f32
    id<MTLBuffer> b_block_out;       // [64, 2048] f32
    id<MTLBuffer> b_ple_emb;         // [64, 2048] f32
    id<MTLBuffer> b_ple_key;         // [64, 8192] f32
    id<MTLBuffer> b_ple_val;         // [64, 2048] f32
    id<MTLBuffer> b_ple_gated;       // [64, 8192] f32
    id<MTLBuffer> b_ple_normed;      // [64, 8192] f32
    id<MTLBuffer> b_qkvz;            // [64, 12288] f32
    id<MTLBuffer> b_ba;              // [64, 64]    f32
    id<MTLBuffer> b_qkv_conv;        // [64, 8192]  f32
    id<MTLBuffer> b_gdn_out;         // [64, 4096]  f32
    id<MTLBuffer> b_q_full;          // [64, 8192]  f32
    id<MTLBuffer> b_k_in;            // [64, 512]   f32
    id<MTLBuffer> b_v_in;            // [64, 512]   f32
    id<MTLBuffer> b_q_cur;           // [64, 4096]  f32
    id<MTLBuffer> b_q_gate;          // [64, 4096]  f32
    id<MTLBuffer> b_attn_out;        // [64, 4096]  f32
    id<MTLBuffer> b_idx_k_raw;       // [64, 128]   f32
    id<MTLBuffer> b_router_logits;   // [128, 256] f32
    id<MTLBuffer> b_top_ids;         // [128, 8]     u32
    id<MTLBuffer> b_top_w;           // [128, 9]     f32
    id<MTLBuffer> b_moe_inter;       // [128, 8, 512] f16
    id<MTLBuffer> b_moe_slot_out;    // [128, 8, 2048] f32
    id<MTLBuffer> b_exp_counts;      // [256] u32
    id<MTLBuffer> b_exp_toks;        // [256, 128] u32
    id<MTLBuffer> b_exp_slots;       // [256, 128] u32
    id<MTLBuffer> b_sh_gate;         // [128, 512]   f32
    id<MTLBuffer> b_sh_up;           // [128, 512]   f32
    id<MTLBuffer> b_sh_out;          // [128, 2048]  f32
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[engine] Missing Metal function: %s\n", [name UTF8String]);
        exit(1);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[engine] Pipeline error for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        exit(1);
    }
    return pso;
}

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) {
        fprintf(stderr, "[engine] Failed to allocate %zu bytes shared Metal buffer\n", bytes);
        exit(1);
    }
    memset(b.contents, 0, bytes);
    return b;
}

// Encode quantized GEMV: y[N] = scale * W[N, K] * x[K]
// Automatically uses gemv_q4_0_wide (2 rows/simd) for huge N >= 8192 and gemv_q8_0_widek (2 simds/row) for wide-K Q8_0!
static inline void encode_gemv(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                               const TensorRef &W, id<MTLBuffer> x, NSUInteger x_off,
                               id<MTLBuffer> y, NSUInteger y_off,
                               uint32_t K, uint32_t N, float scale) {
    bool use_q4_wide  = (W.dtype == M5_DTYPE_Q4_0 && N >= 8192);
    bool use_q8_widek = (W.dtype == M5_DTYPE_Q8_0 && K >= 4096 && N <= 512);
    id<MTLComputePipelineState> pso;
    uint32_t n_tg;
    if (W.dtype == M5_DTYPE_Q8_0) {
        pso  = use_q8_widek ? e->pso_gemv_q8_widek : e->pso_gemv_q8;
        n_tg = use_q8_widek ? ((N + 1) / 2) : ((N + 3) / 4);
    } else {
        pso  = use_q4_wide ? e->pso_gemv_q4_wide : e->pso_gemv_q4;
        n_tg = use_q4_wide ? ((N + 7) / 8) : ((N + 3) / 4);
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:W.buf offset:W.offset atIndex:0];
    [enc setBuffer:x     offset:x_off    atIndex:1];
    [enc setBuffer:y     offset:y_off    atIndex:2];
    [enc setBytes:&K     length:4        atIndex:3];
    [enc setBytes:&N     length:4        atIndex:4];
    [enc setBytes:&scale length:4        atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void encode_gpu_argmax(q4_engine_t *e, id<MTLComputeCommandEncoder> enc) {
    uint32_t vocab = Q4_VOCAB_SIZE;
    [enc setComputePipelineState:e->pso_argmax1];
    [enc setBuffer:e->buf_logits      offset:0 atIndex:0];
    [enc setBuffer:e->buf_argmax_vals offset:0 atIndex:1];
    [enc setBuffer:e->buf_argmax_ids  offset:0 atIndex:2];
    [enc setBytes:&vocab length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:e->pso_argmax2];
    [enc setBuffer:e->buf_argmax_vals offset:0 atIndex:0];
    [enc setBuffer:e->buf_argmax_ids  offset:0 atIndex:1];
    [enc setBuffer:e->buf_argmax_out  offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Encode batched quantized GEMM on M5 GPU Neural Accelerators (NAX-register cT, 4-8 KB SRAM)
// Automatically selects 32x32x32 tiles for small N (<=512 -> 4x occupancy) and 64x64x32 for large N.
static inline void encode_gemm_nax_f16(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                       const TensorRef &W, id<MTLBuffer> x_f16, uint32_t in_stride,
                                       id<MTLBuffer> y_f32, uint32_t out_stride,
                                       uint32_t M, uint32_t K, uint32_t N, float scale) {
    bool use_32 = (N <= 512);
    id<MTLComputePipelineState> pso;
    if (use_32) {
        pso = (W.dtype == M5_DTYPE_Q8_0) ? e->pso_gemm_q8_nax_32 : e->pso_gemm_q4_nax_32;
    } else {
        pso = (W.dtype == M5_DTYPE_Q8_0) ? e->pso_gemm_q8_nax : e->pso_gemm_q4_nax;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:W.buf  offset:W.offset atIndex:0];
    [enc setBuffer:x_f16  offset:0        atIndex:1];
    [enc setBuffer:y_f32  offset:0        atIndex:2];
    [enc setBytes:&M          length:4 atIndex:3];
    [enc setBytes:&N          length:4 atIndex:4];
    [enc setBytes:&K          length:4 atIndex:5];
    [enc setBytes:&scale      length:4 atIndex:6];
    [enc setBytes:&in_stride  length:4 atIndex:7];
    [enc setBytes:&out_stride length:4 atIndex:8];
    uint32_t tile = use_32 ? 32u : 64u;
    [enc dispatchThreadgroups:MTLSizeMake((N + tile - 1) / tile, (M + tile - 1) / tile, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Encode batched quantized GEMM from FP32 X (casts X -> b_f16_tmp unless skip_cast == true)
static inline void encode_gemm_nax(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                   const TensorRef &W, id<MTLBuffer> x_f32, uint32_t in_stride,
                                   id<MTLBuffer> y_f32, uint32_t out_stride,
                                   uint32_t M, uint32_t K, uint32_t N, float scale, bool skip_cast = false) {
    if (!skip_cast) {
        uint32_t total_x = M * in_stride;
        [enc setComputePipelineState:e->pso_f32_to_f16];
        [enc setBuffer:x_f32        offset:0 atIndex:0];
        [enc setBuffer:e->b_f16_tmp offset:0 atIndex:1];
        [enc setBytes:&total_x length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((total_x + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    encode_gemm_nax_f16(e, enc, W, e->b_f16_tmp, in_stride, y_f32, out_stride, M, K, N, scale);
}

// Bind a tensor name into the right struct slot
static void bind_tensor(q4_engine_t *e, const char *name, const TensorRef &ref) {
    if (strcmp(name, "output.weight") == 0)         { e->output_w       = ref; return; }
    if (strcmp(name, "output_hc_norm.weight") == 0) { e->output_hc_norm = ref; return; }
    if (strcmp(name, "output_hc_down.weight") == 0) { e->output_hc_down = ref; return; }
    if (strcmp(name, "output_hc_up.weight") == 0)   { e->output_hc_up   = ref; return; }

    int il = -1;
    char suffix[64] = {0};
    if (sscanf(name, "blk.%d.%63s", &il, suffix) != 2 || il < 0 || il >= Q4_NUM_LAYERS) return;
    LayerWeights &L = e->layers[il];

    if      (strcmp(suffix, "hc_attn_norm.weight") == 0)        L.hc_attn_norm        = ref;
    else if (strcmp(suffix, "hc_attn_down_inject.weight") == 0) L.hc_attn_down_inject = ref;
    else if (strcmp(suffix, "hc_attn_up.weight") == 0)          L.hc_attn_up          = ref;
    else if (strcmp(suffix, "hc_ffn_norm.weight") == 0)         L.hc_ffn_norm         = ref;
    else if (strcmp(suffix, "hc_ffn_down_inject.weight") == 0)  L.hc_ffn_down_inject  = ref;
    else if (strcmp(suffix, "hc_ffn_up.weight") == 0)           L.hc_ffn_up           = ref;
    else if (strcmp(suffix, "ple_key.weight") == 0)             L.ple_key             = ref;
    else if (strcmp(suffix, "ple_value.weight") == 0)           L.ple_value           = ref;
    else if (strcmp(suffix, "ple_norm_key.weight") == 0)        L.ple_norm_key        = ref;
    else if (strcmp(suffix, "ple_norm_query.weight") == 0)      L.ple_norm_query      = ref;
    else if (strcmp(suffix, "ple_norm_conv.weight") == 0)       L.ple_norm_conv       = ref;
    else if (strcmp(suffix, "ple_conv1d.weight") == 0)          L.ple_conv1d          = ref;
    else if (strcmp(suffix, "attn_qkv_gate.weight") == 0)       L.attn_qkv_gate       = ref;
    else if (strcmp(suffix, "ssm_beta_alpha.weight") == 0)      L.ssm_beta_alpha      = ref;
    else if (strcmp(suffix, "ssm_conv1d.weight") == 0)          L.ssm_conv1d          = ref;
    else if (strcmp(suffix, "ssm_dt.bias") == 0)                L.ssm_dt              = ref;
    else if (strcmp(suffix, "ssm_a") == 0)                      L.ssm_a               = ref;
    else if (strcmp(suffix, "ssm_norm.weight") == 0)            L.ssm_norm            = ref;
    else if (strcmp(suffix, "ssm_out.weight") == 0)             L.ssm_out             = ref;
    else if (strcmp(suffix, "attn_q.weight") == 0)              L.attn_q              = ref;
    else if (strcmp(suffix, "attn_k.weight") == 0)              L.attn_k              = ref;
    else if (strcmp(suffix, "attn_v.weight") == 0)              L.attn_v              = ref;
    else if (strcmp(suffix, "attn_output.weight") == 0)         L.attn_output         = ref;
    else if (strcmp(suffix, "attn_q_norm.weight") == 0)         L.attn_q_norm         = ref;
    else if (strcmp(suffix, "attn_k_norm.weight") == 0)         L.attn_k_norm         = ref;
    else if (strcmp(suffix, "indexer.q_proj.weight") == 0)      L.idx_q_proj          = ref;
    else if (strcmp(suffix, "indexer.k_proj.weight") == 0)      L.idx_k_proj          = ref;
    else if (strcmp(suffix, "indexer.q_norm.weight") == 0)      L.idx_q_norm          = ref;
    else if (strcmp(suffix, "indexer.k_norm.weight") == 0)      L.idx_k_norm          = ref;
    else if (strcmp(suffix, "ffn_gate_inp.weight") == 0)        L.ffn_gate_inp        = ref;
    else if (strcmp(suffix, "ffn_gate_exps.weight") == 0)       L.ffn_gate_exps       = ref;
    else if (strcmp(suffix, "ffn_up_exps.weight") == 0)         L.ffn_up_exps         = ref;
    else if (strcmp(suffix, "ffn_down_exps.weight") == 0)       L.ffn_down_exps       = ref;
    else if (strcmp(suffix, "ffn_gate_inp_shexp.weight") == 0)  L.ffn_gate_inp_shexp  = ref;
    else if (strcmp(suffix, "ffn_gate_shexp.weight") == 0)      L.ffn_gate_shexp      = ref;
    else if (strcmp(suffix, "ffn_up_shexp.weight") == 0)        L.ffn_up_shexp        = ref;
    else if (strcmp(suffix, "ffn_down_shexp.weight") == 0)      L.ffn_down_shexp      = ref;
}

q4_engine_t *q4_engine_create(const char *model_dir, const char *metal_src_path, int max_ctx) {
    @autoreleasepool {
        q4_engine_t *e = new q4_engine{};
        e->core_fd = -1;
        e->max_ctx = (max_ctx > 0) ? max_ctx : 4096;

        e->dev = MTLCreateSystemDefaultDevice();
        if (!e->dev) {
            fprintf(stderr, "[engine] No Metal GPU device available.\n");
            delete e;
            return NULL;
        }
        e->queue = [e->dev newCommandQueue];
        e->weight_chunks = [NSMutableArray array];

        printf("[engine] GPU: %s | WorkingSet: %.2f GB | Metal4: %s | Apple10: %s\n",
               [[e->dev name] UTF8String],
               (double)[e->dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0),
               [e->dev supportsFamily:MTLGPUFamilyMetal4] ? "YES" : "NO",
               [e->dev supportsFamily:MTLGPUFamilyApple10] ? "YES" : "NO");

        // Compile Metal 4 shaders at runtime (no Xcode required!)
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_src_path]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "[engine] Cannot read %s: %s\n", metal_src_path, [[err localizedDescription] UTF8String]);
            delete e;
            return NULL;
        }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        e->lib = [e->dev newLibraryWithSource:src options:opts error:&err];
        if (!e->lib) {
            fprintf(stderr, "[engine] Metal 4 shader compile error:\n%s\n", [[err localizedDescription] UTF8String]);
            delete e;
            return NULL;
        }

        e->pso_gemv_q8       = make_pso(e->dev, e->lib, @"gemv_q8_0");
        e->pso_gemv_q8_widek = make_pso(e->dev, e->lib, @"gemv_q8_0_widek");
        e->pso_gemv_q4       = make_pso(e->dev, e->lib, @"gemv_q4_0");
        e->pso_gemv_q4_wide  = make_pso(e->dev, e->lib, @"gemv_q4_0_wide");
        e->pso_f32_to_f16    = make_pso(e->dev, e->lib, @"f32_to_f16_buf");
        e->pso_gemm_q8_nax   = make_pso(e->dev, e->lib, @"gemm_q8_0_nax");
        e->pso_gemm_q4_nax   = make_pso(e->dev, e->lib, @"gemm_q4_0_nax_scaled");
        e->pso_gemm_q8_nax_32 = make_pso(e->dev, e->lib, @"gemm_q8_0_nax_32");
        e->pso_gemm_q4_nax_32 = make_pso(e->dev, e->lib, @"gemm_q4_0_nax_32");
        e->pso_gemm_f16_nax  = make_pso(e->dev, e->lib, @"gemm_f16_nax");
        e->pso_hc_init       = make_pso(e->dev, e->lib, @"hc_init_broadcast");
        e->pso_hc_norm       = make_pso(e->dev, e->lib, @"hc_grouped_rmsnorm");
        e->pso_hc_silu       = make_pso(e->dev, e->lib, @"hc_silu_256");
        e->pso_hc_collapse   = make_pso(e->dev, e->lib, @"hc_gate_collapse");
        e->pso_hc_up_col_q4  = make_pso(e->dev, e->lib, @"hc_up_gate_collapse_q4");
        e->pso_hc_up_col_q8  = make_pso(e->dev, e->lib, @"hc_up_gate_collapse_q8");
        e->pso_hc_combine    = make_pso(e->dev, e->lib, @"hc_combine");
        e->pso_hc_comb_norm  = make_pso(e->dev, e->lib, @"hc_combine_and_norm");
        e->pso_argmax1       = make_pso(e->dev, e->lib, @"argmax_stage1");
        e->pso_argmax2       = make_pso(e->dev, e->lib, @"argmax_stage2");
        e->pso_ple_gate_norm = make_pso(e->dev, e->lib, @"ple_gate_and_norm");
        e->pso_ple_conv_add  = make_pso(e->dev, e->lib, @"ple_dilated_conv_add");
        e->pso_gdn_conv      = make_pso(e->dev, e->lib, @"gdn_conv1d_silu");
        e->pso_gdn_delta     = make_pso(e->dev, e->lib, @"gdn_delta_rule_fused");
        e->pso_qsa_norm_rope = make_pso(e->dev, e->lib, @"qsa_qk_norm_rope_store");
        e->pso_qsa_idx_upd   = make_pso(e->dev, e->lib, @"qsa_indexer_update");
        e->pso_qsa_idx_score = make_pso(e->dev, e->lib, @"qsa_indexer_score");
        e->pso_qsa_sel_top512 = make_pso(e->dev, e->lib, @"qsa_select_top512");
        e->pso_qsa_attn      = make_pso(e->dev, e->lib, @"qsa_attention_gated");
        e->pso_moe_router_mm  = make_pso(e->dev, e->lib, @"moe_router_gemv");
        e->pso_moe_router_sel = make_pso(e->dev, e->lib, @"moe_router_select");
        e->pso_moe_gate_up   = make_pso(e->dev, e->lib, @"moe_fused_gate_up_swiglu");
        e->pso_moe_down      = make_pso(e->dev, e->lib, @"moe_fused_down_reduce");

        e->pso_hc_init_b       = make_pso(e->dev, e->lib, @"hc_init_broadcast_batch");
        e->pso_hc_norm_b       = make_pso(e->dev, e->lib, @"hc_grouped_rmsnorm_batch");
        e->pso_hc_silu_b       = make_pso(e->dev, e->lib, @"hc_silu_256_batch");
        e->pso_hc_collapse_b   = make_pso(e->dev, e->lib, @"hc_gate_collapse_batch");
        e->pso_hc_combine_b    = make_pso(e->dev, e->lib, @"hc_combine_batch");
        e->pso_hc_comb_norm_b  = make_pso(e->dev, e->lib, @"hc_combine_and_norm_batch");
        e->pso_ple_gate_norm_b = make_pso(e->dev, e->lib, @"ple_gate_and_norm_batch");
        e->pso_ple_conv_add_b  = make_pso(e->dev, e->lib, @"ple_dilated_conv_add_batch");
        e->pso_gdn_conv_b      = make_pso(e->dev, e->lib, @"gdn_conv1d_silu_batch");
        e->pso_gdn_delta_b     = make_pso(e->dev, e->lib, @"gdn_delta_rule_batch");
        e->pso_gdn_rms_f16_b   = make_pso(e->dev, e->lib, @"gdn_rms_sigmoid_to_f16_batch");
        e->pso_qsa_norm_rope_b = make_pso(e->dev, e->lib, @"qsa_qk_norm_rope_store_batch");
        e->pso_qsa_idx_k_b     = make_pso(e->dev, e->lib, @"qsa_indexer_k_batch");
        e->pso_qsa_attn_b      = make_pso(e->dev, e->lib, @"qsa_attention_gated_batch");
        e->pso_moe_router_b    = make_pso(e->dev, e->lib, @"moe_router_select_batch");
        e->pso_moe_buckets     = make_pso(e->dev, e->lib, @"moe_build_buckets");
        e->pso_moe_grp_gu      = make_pso(e->dev, e->lib, @"moe_grouped_gate_up_swiglu");
        e->pso_moe_grp_dn      = make_pso(e->dev, e->lib, @"moe_grouped_down");
        e->pso_moe_red_sh      = make_pso(e->dev, e->lib, @"moe_reduce_add_shared_batch");
        e->pso_swiglu_f16      = make_pso(e->dev, e->lib, @"swiglu_mul_f32_to_f16");

        // Open zero-RAM NVMe Engram + Embedding streamer
        char p_engram[1024], p_embed[1024], p_core[1024];
        snprintf(p_engram, sizeof(p_engram), "%s/qwen4_engram.bin", model_dir);
        snprintf(p_embed,  sizeof(p_embed),  "%s/qwen4_embed.bin",  model_dir);
        snprintf(p_core,   sizeof(p_core),   "%s/qwen4_core.m5bin", model_dir);

        if (engram_open(&e->engram, p_engram, p_embed) != 0) {
            delete e;
            return NULL;
        }

        // Zero-copy mmap qwen4_core.m5bin and wrap in page-aligned <= 2 GB MTLBuffer chunks
        e->core_fd = open(p_core, O_RDONLY);
        if (e->core_fd < 0) { perror("open qwen4_core.m5bin"); q4_engine_destroy(e); return NULL; }
        struct stat st; fstat(e->core_fd, &st);
        e->core_size = (size_t)st.st_size;
        e->core_mmap = mmap(NULL, e->core_size, PROT_READ, MAP_PRIVATE, e->core_fd, 0);
        if (e->core_mmap == MAP_FAILED) { perror("mmap core"); q4_engine_destroy(e); return NULL; }

        const m5_core_header_t *hdr = (const m5_core_header_t *)e->core_mmap;
        if (hdr->magic != M5_CORE_MAGIC || hdr->version != M5_CORE_VERSION) {
            fprintf(stderr, "[engine] Invalid qwen4_core.m5bin header\n");
            q4_engine_destroy(e);
            return NULL;
        }
        const m5_tensor_entry_t *entries = (const m5_tensor_entry_t *)((const uint8_t *)e->core_mmap + sizeof(*hdr));

        // Create zero-copy MTLBuffer chunks (each <= 1.5 GB, aligned to 16 KB Apple Silicon page)
        const uint64_t MAX_CHUNK = 1536ULL * 1024ULL * 1024ULL;
        uint32_t i = 0;
        while (i < hdr->n_tensors) {
            uint64_t chunk_start = entries[i].offset;
            uint32_t j = i;
            uint64_t chunk_end = chunk_start;
            while (j < hdr->n_tensors) {
                uint64_t t_end = (entries[j].offset + entries[j].nbytes + 16383ULL) & ~16383ULL;
                if (j > i && (t_end - chunk_start) > MAX_CHUNK) break;
                chunk_end = t_end;
                j++;
            }
            if (chunk_end > e->core_size) chunk_end = e->core_size;
            uint64_t chunk_len = ((chunk_end - chunk_start) + 16383ULL) & ~16383ULL;
            if (chunk_start + chunk_len > e->core_size) chunk_len = e->core_size - chunk_start;

            id<MTLBuffer> cbuf = [e->dev newBufferWithBytesNoCopy:(uint8_t *)e->core_mmap + chunk_start
                                                          length:(NSUInteger)chunk_len
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
            if (!cbuf) {
                fprintf(stderr, "[engine] newBufferWithBytesNoCopy failed at off=%llu len=%llu\n",
                        (unsigned long long)chunk_start, (unsigned long long)chunk_len);
                q4_engine_destroy(e);
                return NULL;
            }
            [e->weight_chunks addObject:cbuf];

            for (uint32_t k = i; k < j; ++k) {
                TensorRef ref;
                ref.buf    = cbuf;
                ref.offset = (NSUInteger)(entries[k].offset - chunk_start);
                ref.dtype  = entries[k].dtype;
                for (int d = 0; d < 4; ++d) ref.dims[d] = entries[k].dims[d];
                bind_tensor(e, entries[k].name, ref);
            }
            i = j;
        }

        // Allocate static shared activation + state buffers
        e->buf_emb         = alloc_shared(e->dev, Q4_HIDDEN * 4);
        e->buf_res_hc      = alloc_shared(e->dev, Q4_HC_DIM * 4);
        e->buf_xn          = alloc_shared(e->dev, Q4_HC_DIM * 4);
        e->buf_hc_lo_inj   = alloc_shared(e->dev, (Q4_HC_LOWRANK + Q4_HC_COUNT) * 4);
        e->buf_hc_gate     = alloc_shared(e->dev, Q4_HC_DIM * 4);
        e->buf_cur         = alloc_shared(e->dev, Q4_HIDDEN * 4);
        e->buf_block_out   = alloc_shared(e->dev, Q4_HIDDEN * 4);

        e->buf_ple_emb     = alloc_shared(e->dev, Q4_HIDDEN * 4);
        e->buf_ple_key     = alloc_shared(e->dev, Q4_HC_DIM * 4);
        e->buf_ple_val     = alloc_shared(e->dev, Q4_HIDDEN * 4);
        e->buf_ple_gated   = alloc_shared(e->dev, Q4_HC_DIM * 4);
        e->buf_ple_normed  = alloc_shared(e->dev, Q4_HC_DIM * 4);
        e->buf_ple_conv_st = alloc_shared(e->dev, Q4_PLE_CONV_HIST * Q4_HC_DIM * 4);

        e->buf_qkvz        = alloc_shared(e->dev, (Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM) * 4);
        e->buf_ba          = alloc_shared(e->dev, (Q4_GDN_V_HEADS * 2) * 4);
        e->buf_qkv_conv    = alloc_shared(e->dev, Q4_GDN_CONV_DIM * 4);
        e->buf_gdn_out     = alloc_shared(e->dev, Q4_GDN_VAL_DIM * 4);

        e->buf_q_full      = alloc_shared(e->dev, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2 * 4);
        e->buf_k_in        = alloc_shared(e->dev, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->buf_v_in        = alloc_shared(e->dev, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->buf_q_cur       = alloc_shared(e->dev, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->buf_q_gate      = alloc_shared(e->dev, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->buf_attn_out    = alloc_shared(e->dev, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->buf_idx_q_raw   = alloc_shared(e->dev, Q4_QSA_IDX_HEADS * Q4_QSA_IDX_HEAD_DIM * 4);
        e->buf_idx_k_raw   = alloc_shared(e->dev, Q4_QSA_IDX_HEAD_DIM * 4);
        e->buf_idx_q_cur   = alloc_shared(e->dev, Q4_QSA_IDX_HEADS * Q4_QSA_IDX_HEAD_DIM * 4);
        e->buf_idx_scores  = alloc_shared(e->dev, (size_t)((e->max_ctx / 4) + 16) * 4);
        e->buf_sel_blocks  = alloc_shared(e->dev, 512 * 4);

        e->buf_router_logits = alloc_shared(e->dev, (Q4_NUM_EXPERTS + 1) * 4);
        e->buf_top_ids     = alloc_shared(e->dev, Q4_NUM_EXPERTS_PER_TOK * 4);
        e->buf_top_w       = alloc_shared(e->dev, (Q4_NUM_EXPERTS_PER_TOK + 1) * 4);
        e->buf_moe_inter   = alloc_shared(e->dev, (Q4_NUM_EXPERTS_PER_TOK + 1) * Q4_MOE_INTER * 4);
        e->buf_logits      = alloc_shared(e->dev, Q4_VOCAB_SIZE * 4);
        e->buf_argmax_vals = alloc_shared(e->dev, 256 * 4);
        e->buf_argmax_ids  = alloc_shared(e->dev, 256 * 4);
        e->buf_argmax_out  = alloc_shared(e->dev, 4);

        // Convert all 40 layers' F32 MoE router matrices (84 MB) to FP16 (42 MB) once at load time!
        // Cuts MoE router DRAM bandwidth in HALF on every decode token and prefill chunk (zero repacking!).
        const size_t router_elems = (size_t)Q4_NUM_EXPERTS * (size_t)Q4_HIDDEN;
        e->buf_router_f16 = alloc_shared(e->dev, (size_t)Q4_NUM_LAYERS * router_elems * sizeof(__fp16));
        __fp16 *r_dst = (__fp16 *)e->buf_router_f16.contents;
        for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
            TensorRef &R = e->layers[il].ffn_gate_inp;
            const float *src_f32 = (const float *)((const uint8_t *)R.buf.contents + R.offset);
            __fp16 *dst_l = r_dst + (size_t)il * router_elems;
            for (size_t k = 0; k < router_elems; ++k) dst_l[k] = (__fp16)src_f32[k];
            R.buf    = e->buf_router_f16;
            R.offset = (NSUInteger)((size_t)il * router_elems * sizeof(__fp16));
        }

        // Batched prefill arena (max B = 256 tokens -> 2x weight reuse, single-pass up to 256-tok prompts!)
        const size_t MAX_B = 256;
        e->b_emb        = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_res_hc     = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 4);
        e->b_xn         = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 2);
        e->b_f16_tmp    = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 2);
        e->b_hc_lo_inj  = alloc_shared(e->dev, MAX_B * (Q4_HC_LOWRANK + Q4_HC_COUNT) * 4);
        e->b_hc_gate    = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 4);
        e->b_cur        = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_block_out  = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_ple_emb    = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_ple_key    = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 4);
        e->b_ple_val    = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_ple_gated  = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 4);
        e->b_ple_normed = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 4);
        e->b_qkvz       = alloc_shared(e->dev, MAX_B * (Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM) * 4);
        e->b_ba         = alloc_shared(e->dev, MAX_B * (Q4_GDN_V_HEADS * 2) * 4);
        e->b_qkv_conv   = alloc_shared(e->dev, MAX_B * Q4_GDN_CONV_DIM * 4);
        e->b_gdn_out    = alloc_shared(e->dev, MAX_B * Q4_GDN_VAL_DIM * 4);
        e->b_q_full     = alloc_shared(e->dev, MAX_B * Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2 * 4);
        e->b_k_in       = alloc_shared(e->dev, MAX_B * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->b_v_in       = alloc_shared(e->dev, MAX_B * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->b_q_cur      = alloc_shared(e->dev, MAX_B * Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->b_q_gate     = alloc_shared(e->dev, MAX_B * Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->b_attn_out   = alloc_shared(e->dev, MAX_B * Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->b_idx_k_raw  = alloc_shared(e->dev, MAX_B * Q4_QSA_IDX_HEAD_DIM * 4);
        e->b_router_logits = alloc_shared(e->dev, MAX_B * Q4_NUM_EXPERTS * 4);
        e->b_top_ids    = alloc_shared(e->dev, MAX_B * Q4_NUM_EXPERTS_PER_TOK * 4);
        e->b_top_w      = alloc_shared(e->dev, MAX_B * (Q4_NUM_EXPERTS_PER_TOK + 1) * 4);
        e->b_moe_inter    = alloc_shared(e->dev, MAX_B * Q4_NUM_EXPERTS_PER_TOK * Q4_MOE_INTER * 2);
        e->b_moe_slot_out = alloc_shared(e->dev, MAX_B * Q4_NUM_EXPERTS_PER_TOK * Q4_HIDDEN * 2);
        e->b_exp_counts   = alloc_shared(e->dev, Q4_NUM_EXPERTS * 4);
        e->b_exp_toks     = alloc_shared(e->dev, Q4_NUM_EXPERTS * MAX_B * 4);
        e->b_exp_slots    = alloc_shared(e->dev, Q4_NUM_EXPERTS * MAX_B * 4);
        e->b_sh_gate      = alloc_shared(e->dev, MAX_B * Q4_SHARED_INTER_SIZE * 4);
        e->b_sh_up        = alloc_shared(e->dev, MAX_B * Q4_SHARED_INTER_SIZE * 4);
        e->b_sh_out       = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);

        for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
            if (q4_is_gdn_layer(il)) {
                e->gdn_conv_states[il] = alloc_shared(e->dev, (Q4_GDN_CONV_KERNEL - 1) * Q4_GDN_CONV_DIM * 4);
                e->gdn_ssm_states[il]  = alloc_shared(e->dev, Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 4);
            } else {
                e->qsa_k_cache[il]    = alloc_shared(e->dev, (size_t)e->max_ctx * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 2);
                e->qsa_v_cache[il]    = alloc_shared(e->dev, (size_t)e->max_ctx * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 2);
                e->qsa_idx_k_raw[il]  = alloc_shared(e->dev, (size_t)e->max_ctx * Q4_QSA_IDX_HEAD_DIM * 2);
                e->qsa_idx_k_pool[il] = alloc_shared(e->dev, (size_t)(e->max_ctx / 4 + 1) * Q4_QSA_IDX_HEAD_DIM * 2);
            }
        }

        printf("[engine] Loaded %u GPU tensors across %lu zero-copy chunks (%.2f GB) | Engram: %.2f GB NVMe F_NOCACHE\n",
               hdr->n_tensors, (unsigned long)[e->weight_chunks count],
               (double)e->core_size / 1e9,
               (double)(e->engram.engram_hdr.n_rows * e->engram.engram_hdr.row_bytes) / 1e9);
        return e;
    }
}

void q4_engine_destroy(q4_engine_t *e) {
    if (!e) return;
    @autoreleasepool {
        engram_close(&e->engram);
        e->weight_chunks = nil;
        if (e->core_mmap && e->core_mmap != MAP_FAILED) {
            munmap(e->core_mmap, e->core_size);
        }
        if (e->core_fd >= 0) close(e->core_fd);
        delete e;
    }
}

void q4_engine_reset(q4_engine_t *e) {
    memset(e->buf_ple_conv_st.contents, 0, e->buf_ple_conv_st.length);
    for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
        if (q4_is_gdn_layer(il)) {
            memset(e->gdn_conv_states[il].contents, 0, e->gdn_conv_states[il].length);
            memset(e->gdn_ssm_states[il].contents,  0, e->gdn_ssm_states[il].length);
        }
    }
}

// Helper: encode Hyper-Connection mix (res_hc -> cur[2048] + inject[4] in buf_hc_lo_inj[256..259])
// When skip_norm == true, buf_xn was already computed by the preceding fused hc_combine_and_norm!
static void encode_hc_mix(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                          const TensorRef &w_norm, const TensorRef &w_down_inj, const TensorRef &w_up,
                          bool has_inject, bool skip_norm = false) {
    if (!skip_norm) {
        [enc setComputePipelineState:e->pso_hc_norm];
        [enc setBuffer:e->buf_res_hc offset:0 atIndex:0];
        [enc setBuffer:w_norm.buf    offset:w_norm.offset atIndex:1];
        [enc setBuffer:e->buf_xn     offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2. [lo(256) | inject(4)] = (1/4) * W_down_inject @ xn
    uint32_t out_dim = has_inject ? (Q4_HC_LOWRANK + Q4_HC_COUNT) : Q4_HC_LOWRANK;
    encode_gemv(e, enc, w_down_inj, e->buf_xn, 0, e->buf_hc_lo_inj, 0, Q4_HC_DIM, out_dim, 0.25f);

    // 3-5 FUSED COALESCED: SiLU(lo[256]) + W_up(256->8192) + Sigmoid Gate + 4-stream mean collapse!
    [enc setComputePipelineState:(w_up.dtype == M5_DTYPE_Q8_0) ? e->pso_hc_up_col_q8 : e->pso_hc_up_col_q4];
    [enc setBuffer:e->buf_hc_lo_inj offset:0           atIndex:0];
    [enc setBuffer:w_up.buf         offset:w_up.offset atIndex:1];
    [enc setBuffer:e->buf_xn        offset:0           atIndex:2];
    [enc setBuffer:e->buf_cur       offset:0           atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_hc_combine(q4_engine_t *e, id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:e->pso_hc_combine];
    [enc setBuffer:e->buf_res_hc    offset:0 atIndex:0];
    [enc setBuffer:e->buf_block_out offset:0 atIndex:1];
    [enc setBuffer:e->buf_hc_lo_inj offset:(Q4_HC_LOWRANK * 4) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_hc_combine_and_norm(q4_engine_t *e, id<MTLComputeCommandEncoder> enc, const TensorRef &next_w) {
    [enc setComputePipelineState:e->pso_hc_comb_norm];
    [enc setBuffer:e->buf_res_hc    offset:0 atIndex:0];
    [enc setBuffer:e->buf_block_out offset:0 atIndex:1];
    [enc setBuffer:e->buf_hc_lo_inj offset:(Q4_HC_LOWRANK * 4) atIndex:2];
    [enc setBuffer:next_w.buf       offset:next_w.offset atIndex:3];
    [enc setBuffer:e->buf_xn        offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_layer_body(q4_engine_t *e, id<MTLComputeCommandEncoder> enc, int il, int pos,
                              bool attn_xn_ready = false, const TensorRef *next_norm_after_ffn = NULL) {
    const LayerWeights &L = e->layers[il];

    // 0. Layer 1 PLE (Engram injection from NVMe-streamed buf_ple_emb!)
    if (il == Q4_PLE_LAYER_ID) {
        encode_gemv(e, enc, L.ple_key,   e->buf_ple_emb, 0, e->buf_ple_key, 0, Q4_HIDDEN, Q4_HC_DIM, 1.0f);
        encode_gemv(e, enc, L.ple_value, e->buf_ple_emb, 0, e->buf_ple_val, 0, Q4_HIDDEN, Q4_HIDDEN, 1.0f);

        [enc setComputePipelineState:e->pso_ple_gate_norm];
        [enc setBuffer:e->buf_ple_key         offset:0 atIndex:0];
        [enc setBuffer:e->buf_ple_val         offset:0 atIndex:1];
        [enc setBuffer:e->buf_res_hc          offset:0 atIndex:2];
        [enc setBuffer:L.ple_norm_key.buf     offset:L.ple_norm_key.offset   atIndex:3];
        [enc setBuffer:L.ple_norm_query.buf   offset:L.ple_norm_query.offset atIndex:4];
        [enc setBuffer:L.ple_norm_conv.buf    offset:L.ple_norm_conv.offset  atIndex:5];
        [enc setBuffer:e->buf_ple_gated       offset:0 atIndex:6];
        [enc setBuffer:e->buf_ple_normed      offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:e->pso_ple_conv_add];
        [enc setBuffer:e->buf_ple_normed      offset:0 atIndex:0];
        [enc setBuffer:e->buf_ple_gated       offset:0 atIndex:1];
        [enc setBuffer:L.ple_conv1d.buf       offset:L.ple_conv1d.offset atIndex:2];
        [enc setBuffer:e->buf_ple_conv_st     offset:0 atIndex:3];
        [enc setBuffer:e->buf_res_hc          offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 1. Attention Hyper-Connection mix (skips hc_norm if fused with previous layer's FFN combine!)
    encode_hc_mix(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true, attn_xn_ready);

    // 2. Token Mixer: Gated DeltaNet (30 layers) or QSA (10 layers)
    if (q4_is_gdn_layer(il)) {
        encode_gemv(e, enc, L.attn_qkv_gate,  e->buf_cur, 0, e->buf_qkvz, 0, Q4_HIDDEN, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, 1.0f);
        encode_gemv(e, enc, L.ssm_beta_alpha, e->buf_cur, 0, e->buf_ba,   0, Q4_HIDDEN, Q4_GDN_V_HEADS * 2, 1.0f);

        [enc setComputePipelineState:e->pso_gdn_conv];
        [enc setBuffer:e->buf_qkvz           offset:0 atIndex:0];
        [enc setBuffer:L.ssm_conv1d.buf      offset:L.ssm_conv1d.offset atIndex:1];
        [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:2];
        [enc setBuffer:e->buf_qkv_conv       offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:e->pso_gdn_delta];
        [enc setBuffer:e->buf_qkv_conv       offset:0 atIndex:0];
        [enc setBuffer:e->buf_qkvz           offset:(Q4_GDN_CONV_DIM * 4) atIndex:1];
        [enc setBuffer:e->buf_ba             offset:0 atIndex:2];
        [enc setBuffer:L.ssm_dt.buf          offset:L.ssm_dt.offset   atIndex:3];
        [enc setBuffer:L.ssm_a.buf           offset:L.ssm_a.offset    atIndex:4];
        [enc setBuffer:L.ssm_norm.buf        offset:L.ssm_norm.offset atIndex:5];
        [enc setBuffer:e->gdn_ssm_states[il] offset:0 atIndex:6];
        [enc setBuffer:e->buf_gdn_out        offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        encode_gemv(e, enc, L.ssm_out, e->buf_gdn_out, 0, e->buf_block_out, 0, Q4_GDN_VAL_DIM, Q4_HIDDEN, 1.0f);
    } else {
        uint32_t u_pos = (uint32_t)pos;
        uint32_t n_ctx = (uint32_t)(pos + 1);
        uint32_t use_sparse = (n_ctx > Q4_QSA_BUDGET) ? 1u : 0u;

        // Indexer key/query projections & 4-token block pool update
        encode_gemv(e, enc, L.idx_q_proj, e->buf_cur, 0, e->buf_idx_q_raw, 0, Q4_HIDDEN, Q4_QSA_IDX_HEADS * Q4_QSA_IDX_HEAD_DIM, 1.0f);
        encode_gemv(e, enc, L.idx_k_proj, e->buf_cur, 0, e->buf_idx_k_raw, 0, Q4_HIDDEN, Q4_QSA_IDX_HEAD_DIM, 1.0f);

        [enc setComputePipelineState:e->pso_qsa_idx_upd];
        [enc setBuffer:e->buf_idx_q_raw     offset:0 atIndex:0];
        [enc setBuffer:e->buf_idx_k_raw     offset:0 atIndex:1];
        [enc setBuffer:L.idx_q_norm.buf     offset:L.idx_q_norm.offset atIndex:2];
        [enc setBuffer:L.idx_k_norm.buf     offset:L.idx_k_norm.offset atIndex:3];
        [enc setBuffer:e->buf_idx_q_cur     offset:0 atIndex:4];
        [enc setBuffer:e->qsa_idx_k_raw[il] offset:0 atIndex:5];
        [enc setBuffer:e->qsa_idx_k_pool[il] offset:0 atIndex:6];
        [enc setBytes:&u_pos length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_IDX_HEADS + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Q/K/V projections
        encode_gemv(e, enc, L.attn_q, e->buf_cur, 0, e->buf_q_full, 0, Q4_HIDDEN, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, 1.0f);
        encode_gemv(e, enc, L.attn_k, e->buf_cur, 0, e->buf_k_in,   0, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
        encode_gemv(e, enc, L.attn_v, e->buf_cur, 0, e->buf_v_in,   0, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);

        [enc setComputePipelineState:e->pso_qsa_norm_rope];
        [enc setBuffer:e->buf_q_full       offset:0 atIndex:0];
        [enc setBuffer:e->buf_k_in         offset:0 atIndex:1];
        [enc setBuffer:e->buf_v_in         offset:0 atIndex:2];
        [enc setBuffer:L.attn_q_norm.buf   offset:L.attn_q_norm.offset atIndex:3];
        [enc setBuffer:L.attn_k_norm.buf   offset:L.attn_k_norm.offset atIndex:4];
        [enc setBuffer:e->buf_q_cur        offset:0 atIndex:5];
        [enc setBuffer:e->buf_q_gate       offset:0 atIndex:6];
        [enc setBuffer:e->qsa_k_cache[il]  offset:0 atIndex:7];
        [enc setBuffer:e->qsa_v_cache[il]  offset:0 atIndex:8];
        [enc setBytes:&u_pos length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS + Q4_QSA_KV_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (use_sparse) {
            uint32_t n_blocks = n_ctx >> 2;
            [enc setComputePipelineState:e->pso_qsa_idx_score];
            [enc setBuffer:e->buf_idx_q_cur      offset:0 atIndex:0];
            [enc setBuffer:e->qsa_idx_k_pool[il] offset:0 atIndex:1];
            [enc setBuffer:e->buf_idx_scores     offset:0 atIndex:2];
            [enc setBytes:&n_blocks length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:e->pso_qsa_sel_top512];
            [enc setBuffer:e->buf_idx_scores offset:0 atIndex:0];
            [enc setBuffer:e->buf_sel_blocks offset:0 atIndex:1];
            [enc setBytes:&n_blocks length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }

        [enc setComputePipelineState:e->pso_qsa_attn];
        [enc setBuffer:e->buf_q_cur       offset:0 atIndex:0];
        [enc setBuffer:e->buf_q_gate      offset:0 atIndex:1];
        [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:2];
        [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:3];
        [enc setBuffer:e->buf_sel_blocks  offset:0 atIndex:4];
        [enc setBuffer:e->buf_attn_out    offset:0 atIndex:5];
        [enc setBytes:&n_ctx      length:4 atIndex:6];
        [enc setBytes:&use_sparse length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_gemv(e, enc, L.attn_output, e->buf_attn_out, 0, e->buf_block_out, 0, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, Q4_HIDDEN, 1.0f);
    }

    // 3+4 FUSED: Attention HC combine + FFN Grouped RMSNorm in ONE pass!
    encode_hc_combine_and_norm(e, enc, L.hc_ffn_norm);
    encode_hc_mix(e, enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true, true);

    // 5. Fused MoE Layer (Multi-Core Router -> Fused L1 Gate/Up/SwiGLU -> Fused L1 Down/Reduce)
    [enc setComputePipelineState:e->pso_moe_router_mm];
    [enc setBuffer:e->buf_cur                 offset:0 atIndex:0];
    [enc setBuffer:L.ffn_gate_inp.buf         offset:L.ffn_gate_inp.offset       atIndex:1];
    [enc setBuffer:L.ffn_gate_inp_shexp.buf   offset:L.ffn_gate_inp_shexp.offset atIndex:2];
    [enc setBuffer:e->buf_router_logits       offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->pso_moe_router_sel];
    [enc setBuffer:e->buf_router_logits offset:0 atIndex:0];
    [enc setBuffer:e->buf_top_ids       offset:0 atIndex:1];
    [enc setBuffer:e->buf_top_w         offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:e->pso_moe_gate_up];
    [enc setBuffer:e->buf_cur             offset:0 atIndex:0];
    [enc setBuffer:L.ffn_gate_exps.buf    offset:L.ffn_gate_exps.offset  atIndex:1];
    [enc setBuffer:L.ffn_up_exps.buf      offset:L.ffn_up_exps.offset    atIndex:2];
    [enc setBuffer:L.ffn_gate_shexp.buf   offset:L.ffn_gate_shexp.offset atIndex:3];
    [enc setBuffer:L.ffn_up_shexp.buf     offset:L.ffn_up_shexp.offset   atIndex:4];
    [enc setBuffer:e->buf_top_ids         offset:0 atIndex:5];
    [enc setBuffer:e->buf_moe_inter       offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 4, Q4_NUM_EXPERTS_PER_TOK + 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->pso_moe_down];
    [enc setBuffer:e->buf_moe_inter       offset:0 atIndex:0];
    [enc setBuffer:L.ffn_down_exps.buf    offset:L.ffn_down_exps.offset  atIndex:1];
    [enc setBuffer:L.ffn_down_shexp.buf   offset:L.ffn_down_shexp.offset atIndex:2];
    [enc setBuffer:e->buf_top_ids         offset:0 atIndex:3];
    [enc setBuffer:e->buf_top_w           offset:0 atIndex:4];
    [enc setBuffer:e->buf_block_out       offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 6. FFN Hyper-Connection combine (fused with next layer's Attn RMSNorm whenever possible!)
    if (next_norm_after_ffn != NULL) {
        encode_hc_combine_and_norm(e, enc, *next_norm_after_ffn);
    } else {
        encode_hc_combine(e, enc);
    }
}

const float *q4_engine_forward_token(q4_engine_t *e,
                                     int32_t tok, int32_t prev1, int32_t prev2,
                                     int pos, int compute_logits) {
    @autoreleasepool {
        if (pos >= e->max_ctx) {
            fprintf(stderr, "[engine] Position %d exceeds max_ctx %d\n", pos, e->max_ctx);
            return NULL;
        }

        // 1. Launch Layer-1 Engram NVMe prefetch asynchronously BEFORE Layer 0 starts!
        engram_prefetch_start(&e->engram, tok, prev1, prev2, (float *)e->buf_ple_emb.contents);

        // 2. Read single token embedding row (1152 bytes via F_NOCACHE pread)
        embed_lookup_row(&e->engram, tok, (float *)e->buf_emb.contents);

        // 3. Command Buffer #1: Broadcast embedding + Layer 0 (overlaps with Engram NVMe I/O!)
        id<MTLCommandBuffer> cb0 = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];

        [enc0 setComputePipelineState:e->pso_hc_init];
        [enc0 setBuffer:e->buf_emb    offset:0 atIndex:0];
        [enc0 setBuffer:e->buf_res_hc offset:0 atIndex:1];
        [enc0 dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Layer 0 cannot fuse FFN combine with Layer 1 Attn norm because Layer 1 PLE modifies res_hc first
        encode_layer_body(e, enc0, 0, pos, false, NULL);
        [enc0 endEncoding];
        [cb0 commit];

        // 4. Wait for background Engram NVMe rows (usually already finished while GPU runs Layer 0!)
        engram_prefetch_wait(&e->engram);

        // 5. Command Buffer #2: Layers 1..39 + Final HC Head + optional LM Head + GPU Argmax in ONE GPU pass
        id<MTLCommandBuffer> cb1 = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];

        for (int il = 1; il < Q4_NUM_LAYERS; ++il) {
            bool attn_ready = (il > 1);
            const TensorRef *next_norm = NULL;
            if (il + 1 < Q4_NUM_LAYERS) {
                next_norm = &e->layers[il + 1].hc_attn_norm;
            } else if (compute_logits) {
                next_norm = &e->output_hc_norm;
            }
            encode_layer_body(e, enc1, il, pos, attn_ready, next_norm);
        }

        if (compute_logits) {
            encode_hc_mix(e, enc1, e->output_hc_norm, e->output_hc_down, e->output_hc_up, false, true);
            encode_gemv(e, enc1, e->output_w, e->buf_cur, 0, e->buf_logits, 0, Q4_HIDDEN, Q4_VOCAB_SIZE, 1.0f);
            encode_gpu_argmax(e, enc1);
        }

        [enc1 endEncoding];
        [cb1 commit];
        [cb1 waitUntilCompleted];

        return compute_logits ? (const float *)e->buf_logits.contents : NULL;
    }
}

void q4_engine_warmup_pages(q4_engine_t *e) {
    if (e && e->core_mmap && e->core_size > 0) {
        madvise(e->core_mmap, e->core_size, MADV_WILLNEED);
    }
}

static void encode_hc_mix_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                const TensorRef &w_norm, const TensorRef &w_down_inj, const TensorRef &w_up,
                                uint32_t B, bool skip_norm = false) {
    const uint32_t stride_lo = Q4_HC_LOWRANK + Q4_HC_COUNT; // 260
    if (!skip_norm) {
        // 1. Fused float4 Grouped RMSNorm -> FP16 b_xn[B, 8192]
        [enc setComputePipelineState:e->pso_hc_norm_b];
        [enc setBuffer:e->b_res_hc offset:0 atIndex:0];
        [enc setBuffer:w_norm.buf  offset:w_norm.offset atIndex:1];
        [enc setBuffer:e->b_xn     offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2. W_down_inject directly on FP16 b_xn (zero cast pass!)
    encode_gemm_nax_f16(e, enc, w_down_inj, e->b_xn, Q4_HC_DIM, e->b_hc_lo_inj, stride_lo,
                        B, Q4_HC_DIM, stride_lo, 0.25f);

    // 3. Fused SiLU(lo[0..255]) -> packed FP16 b_f16_tmp[B, 256] (zero cast pass!)
    [enc setComputePipelineState:e->pso_hc_silu_b];
    [enc setBuffer:e->b_hc_lo_inj offset:0 atIndex:0];
    [enc setBuffer:e->b_f16_tmp   offset:0 atIndex:1];
    [enc setBytes:&stride_lo length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 4. W_up directly on packed FP16 b_f16_tmp[B, 256]
    encode_gemm_nax_f16(e, enc, w_up, e->b_f16_tmp, Q4_HC_LOWRANK, e->b_hc_gate, Q4_HC_DIM,
                        B, Q4_HC_LOWRANK, Q4_HC_DIM, 1.0f);

    // 5. Fused FP16-xn + Gate Sigmoid + 4-Stream Collapse -> direct FP16 b_f16_tmp[B, 2048]!
    [enc setComputePipelineState:e->pso_hc_collapse_b];
    [enc setBuffer:e->b_xn      offset:0 atIndex:0];
    [enc setBuffer:e->b_hc_gate offset:0 atIndex:1];
    [enc setBuffer:e->b_f16_tmp offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((Q4_HIDDEN / 4) / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_hc_combine_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc, uint32_t B) {
    [enc setComputePipelineState:e->pso_hc_combine_b];
    [enc setBuffer:e->b_res_hc    offset:0 atIndex:0];
    [enc setBuffer:e->b_block_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_lo_inj offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_hc_combine_and_norm_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                             const TensorRef &next_w, uint32_t B) {
    [enc setComputePipelineState:e->pso_hc_comb_norm_b];
    [enc setBuffer:e->b_res_hc    offset:0 atIndex:0];
    [enc setBuffer:e->b_block_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_lo_inj offset:0 atIndex:2];
    [enc setBuffer:next_w.buf     offset:next_w.offset atIndex:3];
    [enc setBuffer:e->b_xn        offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_layer_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                               int il, uint32_t start_pos, uint32_t B,
                               bool attn_xn_ready = false, const TensorRef *next_norm_after_ffn = NULL) {
    const LayerWeights &L = e->layers[il];

    // 0. Layer 1 PLE (Engram injection)
    if (il == Q4_PLE_LAYER_ID) {
        encode_gemm_nax(e, enc, L.ple_key,   e->b_ple_emb, Q4_HIDDEN, e->b_ple_key, Q4_HC_DIM, B, Q4_HIDDEN, Q4_HC_DIM, 1.0f);
        encode_gemm_nax(e, enc, L.ple_value, e->b_ple_emb, Q4_HIDDEN, e->b_ple_val, Q4_HIDDEN, B, Q4_HIDDEN, Q4_HIDDEN, 1.0f, true);

        [enc setComputePipelineState:e->pso_ple_gate_norm_b];
        [enc setBuffer:e->b_ple_key         offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_val         offset:0 atIndex:1];
        [enc setBuffer:e->b_res_hc          offset:0 atIndex:2];
        [enc setBuffer:L.ple_norm_key.buf   offset:L.ple_norm_key.offset   atIndex:3];
        [enc setBuffer:L.ple_norm_query.buf offset:L.ple_norm_query.offset atIndex:4];
        [enc setBuffer:L.ple_norm_conv.buf  offset:L.ple_norm_conv.offset  atIndex:5];
        [enc setBuffer:e->b_ple_gated       offset:0 atIndex:6];
        [enc setBuffer:e->b_ple_normed      offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:e->pso_ple_conv_add_b];
        [enc setBuffer:e->b_ple_normed    offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_gated     offset:0 atIndex:1];
        [enc setBuffer:L.ple_conv1d.buf   offset:L.ple_conv1d.offset atIndex:2];
        [enc setBuffer:e->buf_ple_conv_st offset:0 atIndex:3];
        [enc setBuffer:e->b_res_hc        offset:0 atIndex:4];
        [enc setBytes:&B length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 1. Attention HC mix (skips norm if fused with previous layer's FFN combine!)
    encode_hc_mix_batch(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B, attn_xn_ready);

    // 2. Token Mixer (Gated DeltaNet or QSA) — mixed hidden is already FP16 in b_f16_tmp!
    if (q4_is_gdn_layer(il)) {
        encode_gemm_nax(e, enc, L.attn_qkv_gate,  e->b_cur, Q4_HIDDEN, e->b_qkvz, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM,
                        B, Q4_HIDDEN, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, 1.0f, true);
        encode_gemm_nax(e, enc, L.ssm_beta_alpha, e->b_cur, Q4_HIDDEN, e->b_ba, Q4_GDN_V_HEADS * 2,
                        B, Q4_HIDDEN, Q4_GDN_V_HEADS * 2, 1.0f, true);

        [enc setComputePipelineState:e->pso_gdn_conv_b];
        [enc setBuffer:e->b_qkvz             offset:0 atIndex:0];
        [enc setBuffer:L.ssm_conv1d.buf      offset:L.ssm_conv1d.offset atIndex:1];
        [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:2];
        [enc setBuffer:e->b_qkv_conv         offset:0 atIndex:3];
        [enc setBytes:&B length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:e->pso_gdn_delta_b];
        [enc setBuffer:e->b_qkv_conv         offset:0 atIndex:0];
        [enc setBuffer:e->b_ba               offset:0 atIndex:1];
        [enc setBuffer:L.ssm_dt.buf          offset:L.ssm_dt.offset   atIndex:2];
        [enc setBuffer:L.ssm_a.buf           offset:L.ssm_a.offset    atIndex:3];
        [enc setBuffer:e->gdn_ssm_states[il] offset:0 atIndex:4];
        [enc setBuffer:e->b_gdn_out          offset:0 atIndex:5];
        [enc setBytes:&B length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:e->pso_gdn_rms_f16_b];
        [enc setBuffer:e->b_gdn_out    offset:0 atIndex:0];
        [enc setBuffer:e->b_qkvz       offset:0 atIndex:1];
        [enc setBuffer:L.ssm_norm.buf  offset:L.ssm_norm.offset atIndex:2];
        [enc setBuffer:e->b_f16_tmp    offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        encode_gemm_nax(e, enc, L.ssm_out, e->b_gdn_out, Q4_GDN_VAL_DIM, e->b_block_out, Q4_HIDDEN,
                        B, Q4_GDN_VAL_DIM, Q4_HIDDEN, 1.0f, true);
    } else {
        // Indexer K pooling + Q/K/V projections (all on M5 Neural Accelerators, input already FP16 in b_f16_tmp!)
        encode_gemm_nax(e, enc, L.idx_k_proj, e->b_cur, Q4_HIDDEN, e->b_idx_k_raw, Q4_QSA_IDX_HEAD_DIM,
                        B, Q4_HIDDEN, Q4_QSA_IDX_HEAD_DIM, 1.0f, true);
        encode_gemm_nax(e, enc, L.attn_q,     e->b_cur, Q4_HIDDEN, e->b_q_full, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2,
                        B, Q4_HIDDEN, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, 1.0f, true);
        encode_gemm_nax(e, enc, L.attn_k,     e->b_cur, Q4_HIDDEN, e->b_k_in,   Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,
                        B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f, true);
        encode_gemm_nax(e, enc, L.attn_v,     e->b_cur, Q4_HIDDEN, e->b_v_in,   Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,
                        B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f, true);

        [enc setComputePipelineState:e->pso_qsa_idx_k_b];
        [enc setBuffer:e->b_idx_k_raw        offset:0 atIndex:0];
        [enc setBuffer:L.idx_k_norm.buf      offset:L.idx_k_norm.offset atIndex:1];
        [enc setBuffer:e->qsa_idx_k_raw[il]  offset:0 atIndex:2];
        [enc setBuffer:e->qsa_idx_k_pool[il] offset:0 atIndex:3];
        [enc setBytes:&start_pos length:4 atIndex:4];
        [enc setBytes:&B         length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:e->pso_qsa_norm_rope_b];
        [enc setBuffer:e->b_q_full        offset:0 atIndex:0];
        [enc setBuffer:e->b_k_in          offset:0 atIndex:1];
        [enc setBuffer:e->b_v_in          offset:0 atIndex:2];
        [enc setBuffer:L.attn_q_norm.buf  offset:L.attn_q_norm.offset atIndex:3];
        [enc setBuffer:L.attn_k_norm.buf  offset:L.attn_k_norm.offset atIndex:4];
        [enc setBuffer:e->b_q_cur         offset:0 atIndex:5];
        [enc setBuffer:e->b_q_gate        offset:0 atIndex:6];
        [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:7];
        [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:8];
        [enc setBytes:&start_pos length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS + Q4_QSA_KV_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:e->pso_qsa_attn_b];
        [enc setBuffer:e->b_q_cur         offset:0 atIndex:0];
        [enc setBuffer:e->b_q_gate        offset:0 atIndex:1];
        [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:2];
        [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:3];
        [enc setBuffer:e->b_attn_out      offset:0 atIndex:4];
        [enc setBytes:&start_pos length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_gemm_nax(e, enc, L.attn_output, e->b_attn_out, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, e->b_block_out, Q4_HIDDEN,
                        B, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, Q4_HIDDEN, 1.0f);
    }

    // 3+4 FUSED: Attention HC combine + FFN Grouped RMSNorm -> FP16 b_xn in ONE pass!
    encode_hc_combine_and_norm_batch(e, enc, L.hc_ffn_norm, B);
    encode_hc_mix_batch(e, enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, B, true);

    // 5. Batched MoE: input is ALREADY FP16 in b_f16_tmp -> reuse across Shared Expert + Router NAX + Routed Q2_G128!
    encode_gemm_nax(e, enc, L.ffn_gate_shexp, e->b_cur, Q4_HIDDEN, e->b_sh_gate, Q4_SHARED_INTER_SIZE,
                    B, Q4_HIDDEN, Q4_SHARED_INTER_SIZE, 1.0f, true);
    encode_gemm_nax(e, enc, L.ffn_up_shexp,   e->b_cur, Q4_HIDDEN, e->b_sh_up,   Q4_SHARED_INTER_SIZE,
                    B, Q4_HIDDEN, Q4_SHARED_INTER_SIZE, 1.0f, true);

    // M5 NAX Router GEMM: b_router_logits[B, 256] = b_f16_tmp[B, 2048] * ffn_gate_inp^T (64x64 tiles!)
    {
        uint32_t rN = Q4_NUM_EXPERTS, rK = Q4_HIDDEN;
        [enc setComputePipelineState:e->pso_gemm_f16_nax];
        [enc setBuffer:L.ffn_gate_inp.buf offset:L.ffn_gate_inp.offset atIndex:0];
        [enc setBuffer:e->b_f16_tmp       offset:0 atIndex:1];
        [enc setBuffer:e->b_router_logits offset:0 atIndex:2];
        [enc setBytes:&B  length:4 atIndex:3];
        [enc setBytes:&rN length:4 atIndex:4];
        [enc setBytes:&rK length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((rN + 31) / 32, (B + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:e->pso_moe_router_b];
    [enc setBuffer:e->b_router_logits       offset:0 atIndex:0];
    [enc setBuffer:e->b_f16_tmp             offset:0 atIndex:1];
    [enc setBuffer:L.ffn_gate_inp_shexp.buf offset:L.ffn_gate_inp_shexp.offset atIndex:2];
    [enc setBuffer:e->b_top_ids             offset:0 atIndex:3];
    [enc setBuffer:e->b_top_w               offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Expert-grouped routed MoE (reuses b_f16_tmp BEFORE swiglu overwrites it!)
    [enc setComputePipelineState:e->pso_moe_buckets];
    [enc setBuffer:e->b_top_ids    offset:0 atIndex:0];
    [enc setBuffer:e->b_exp_counts offset:0 atIndex:1];
    [enc setBuffer:e->b_exp_toks   offset:0 atIndex:2];
    [enc setBuffer:e->b_exp_slots  offset:0 atIndex:3];
    [enc setBytes:&B length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(Q4_NUM_EXPERTS, 1, 1)];

    [enc setComputePipelineState:e->pso_moe_grp_gu];
    [enc setBuffer:e->b_f16_tmp        offset:0 atIndex:0];
    [enc setBuffer:L.ffn_gate_exps.buf offset:L.ffn_gate_exps.offset atIndex:1];
    [enc setBuffer:L.ffn_up_exps.buf   offset:L.ffn_up_exps.offset   atIndex:2];
    [enc setBuffer:e->b_exp_counts     offset:0 atIndex:3];
    [enc setBuffer:e->b_exp_toks       offset:0 atIndex:4];
    [enc setBuffer:e->b_exp_slots      offset:0 atIndex:5];
    [enc setBuffer:e->b_moe_inter      offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 64, Q4_NUM_EXPERTS, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // Shared expert SwiGLU -> b_f16_tmp -> Down NAX GEMM
    uint32_t sh_n = B * Q4_SHARED_INTER_SIZE;
    [enc setComputePipelineState:e->pso_swiglu_f16];
    [enc setBuffer:e->b_sh_gate offset:0 atIndex:0];
    [enc setBuffer:e->b_sh_up   offset:0 atIndex:1];
    [enc setBuffer:e->b_f16_tmp offset:0 atIndex:2];
    [enc setBytes:&sh_n length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((sh_n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_gemm_nax(e, enc, L.ffn_down_shexp, e->b_sh_gate, Q4_SHARED_INTER_SIZE, e->b_sh_out, Q4_HIDDEN,
                    B, Q4_SHARED_INTER_SIZE, Q4_HIDDEN, 1.0f, true);

    [enc setComputePipelineState:e->pso_moe_grp_dn];
    [enc setBuffer:e->b_moe_inter      offset:0 atIndex:0];
    [enc setBuffer:L.ffn_down_exps.buf offset:L.ffn_down_exps.offset atIndex:1];
    [enc setBuffer:e->b_exp_counts     offset:0 atIndex:2];
    [enc setBuffer:e->b_exp_toks       offset:0 atIndex:3];
    [enc setBuffer:e->b_exp_slots      offset:0 atIndex:4];
    [enc setBuffer:e->b_moe_slot_out   offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 64, Q4_NUM_EXPERTS, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->pso_moe_red_sh];
    [enc setBuffer:e->b_moe_slot_out offset:0 atIndex:0];
    [enc setBuffer:e->b_sh_out       offset:0 atIndex:1];
    [enc setBuffer:e->b_top_w        offset:0 atIndex:2];
    [enc setBuffer:e->b_block_out    offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 6. FFN HC combine (fused with next layer's Attn RMSNorm -> FP16 b_xn whenever possible!)
    if (next_norm_after_ffn != NULL) {
        encode_hc_combine_and_norm_batch(e, enc, *next_norm_after_ffn, B);
    } else {
        encode_hc_combine_batch(e, enc, B);
    }
}

const float *q4_engine_prefill(q4_engine_t *e,
                               const int32_t *tokens, int n_tokens,
                               int start_pos, int32_t prev1, int32_t prev2) {
    if (n_tokens <= 0) return NULL;
    if (n_tokens == 1) {
        return q4_engine_forward_token(e, tokens[0], prev1, prev2, start_pos, 1);
    }

    @autoreleasepool {
        int done = 0;
        while (done < n_tokens) {
            int B = n_tokens - done;
            if (B > 256) B = 256;
            uint32_t cur_pos = (uint32_t)(start_pos + done);
            int32_t c_prev1 = (done >= 1) ? tokens[done - 1] : prev1;
            int32_t c_prev2 = (done >= 2) ? tokens[done - 2] : ((done == 1) ? prev1 : prev2);
            bool is_last_chunk = (done + B == n_tokens);

            // 1. Parallel GCD token embeddings for chunk [B, 2048] from F_NOCACHE qwen4_embed.bin
            embed_lookup_batch(&e->engram, tokens + done, B, (float *)e->b_emb.contents);

            // 2. Submit Layer 0 on GPU while CPU streams all B x 16 Engram rows from NVMe in parallel!
            id<MTLCommandBuffer> cb0 = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];

            [enc0 setComputePipelineState:e->pso_hc_init_b];
            [enc0 setBuffer:e->b_emb    offset:0 atIndex:0];
            [enc0 setBuffer:e->b_res_hc offset:0 atIndex:1];
            [enc0 dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, (NSUInteger)B, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_layer_batch(e, enc0, 0, cur_pos, (uint32_t)B, false, NULL);
            [enc0 endEncoding];
            [cb0 commit];

            // Overlap parallel GCD NVMe Engram lookups with Layer 0 GPU execution!
            engram_lookup_batch(&e->engram, tokens + done, B, c_prev1, c_prev2, (float *)e->b_ple_emb.contents);

            // 3. Layers 1..39 + final logits on last token in ONE GPU command buffer
            id<MTLCommandBuffer> cb1 = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];

            for (int il = 1; il < Q4_NUM_LAYERS; ++il) {
                bool attn_ready = (il > 1);
                const TensorRef *next_norm = (il + 1 < Q4_NUM_LAYERS) ? &e->layers[il + 1].hc_attn_norm : NULL;
                encode_layer_batch(e, enc1, il, cur_pos, (uint32_t)B, attn_ready, next_norm);
            }

            if (is_last_chunk) {
                // Copy last token's res_hc[B-1] into buf_res_hc and compute final HC head + logits once!
                [enc1 endEncoding];
                id<MTLBlitCommandEncoder> blit = [cb1 blitCommandEncoder];
                [blit copyFromBuffer:e->b_res_hc
                        sourceOffset:(NSUInteger)(B - 1) * Q4_HC_DIM * 4
                            toBuffer:e->buf_res_hc
                   destinationOffset:0
                                size:Q4_HC_DIM * 4];
                [blit endEncoding];

                id<MTLComputeCommandEncoder> enc2 = [cb1 computeCommandEncoder];
                encode_hc_mix(e, enc2, e->output_hc_norm, e->output_hc_down, e->output_hc_up, false);
                encode_gemv(e, enc2, e->output_w, e->buf_cur, 0, e->buf_logits, 0, Q4_HIDDEN, Q4_VOCAB_SIZE, 1.0f);
                encode_gpu_argmax(e, enc2);
                [enc2 endEncoding];
            } else {
                [enc1 endEncoding];
            }

            [cb1 commit];
            [cb1 waitUntilCompleted];
            done += B;
        }
        return (const float *)e->buf_logits.contents;
    }
}

// ============================================================================
// Sampling (Greedy / Top-K / Top-P with xorshift64* RNG)
// ============================================================================
static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

typedef struct { int32_t id; float prob; } cand_t;

int32_t q4_engine_greedy_token(q4_engine_t *e) {
    return *(const int32_t *)e->buf_argmax_out.contents;
}

int32_t q4_sample_token(const float *logits, const q4_gen_params_t *p, uint64_t *rng) {
    if (p->temperature <= 1e-5f || p->top_k == 1) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < Q4_VOCAB_SIZE; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    int k = (p->top_k > 0 && p->top_k <= 256) ? p->top_k : 40;
    cand_t top[256];
    int n = 0;
    float min_v = -1e30f;
    int min_idx = 0;

    for (int32_t i = 0; i < Q4_VOCAB_SIZE; ++i) {
        float v = logits[i];
        if (n < k) {
            top[n++] = (cand_t){ i, v };
            if (n == k) {
                min_v = top[0].prob; min_idx = 0;
                for (int j = 1; j < k; ++j) if (top[j].prob < min_v) { min_v = top[j].prob; min_idx = j; }
            }
        } else if (v > min_v) {
            top[min_idx] = (cand_t){ i, v };
            min_v = top[0].prob; min_idx = 0;
            for (int j = 1; j < k; ++j) if (top[j].prob < min_v) { min_v = top[j].prob; min_idx = j; }
        }
    }

    // Sort descending
    for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (top[j].prob > top[i].prob) { cand_t tmp = top[i]; top[i] = top[j]; top[j] = tmp; }
        }
    }

    float max_v = top[0].prob;
    float inv_t = 1.0f / p->temperature;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        top[i].prob = expf((top[i].prob - max_v) * inv_t);
        sum += top[i].prob;
    }
    for (int i = 0; i < n; ++i) top[i].prob /= sum;

    // Top-p nucleus truncation
    float cum = 0.0f;
    int cut = n;
    for (int i = 0; i < n; ++i) {
        cum += top[i].prob;
        if (cum >= p->top_p) { cut = i + 1; break; }
    }
    float r = (float)(xorshift64(rng) >> 11) * (1.0f / 9007199254740992.0f) * cum;
    float acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        acc += top[i].prob;
        if (r <= acc) return top[i].id;
    }
    return top[cut - 1].id;
}

void q4_engine_memory_stats(q4_engine_t *e, double *out_rss_gb, double *out_gpu_gb) {
    struct mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    double rss = 0.0;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        rss = (double)info.resident_size / (1024.0 * 1024.0 * 1024.0);
    }
    double gpu = (double)[e->dev currentAllocatedSize] / (1024.0 * 1024.0 * 1024.0);
    if (out_rss_gb) *out_rss_gb = rss;
    if (out_gpu_gb) *out_gpu_gb = gpu;
}

void q4_engine_engram_stats(q4_engine_t *e, uint64_t *out_reads, double *out_io_ms) {
    if (out_reads) *out_reads = e->engram.total_reads;
    if (out_io_ms) *out_io_ms = e->engram.total_io_ms;
}

static double gpu_ms(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

void q4_engine_profile(q4_engine_t *e) {
    @autoreleasepool {
        // Warmup with 128 tokens so all weights are resident
        int32_t toks[128];
        for (int i = 0; i < 128; ++i) toks[i] = 760 + (i % 64);
        q4_engine_prefill(e, toks, 128, 0, -1, -1);

        // --- 1. Decode 1-token per-stage GPU breakdown ---
        double t_hc = 0, t_gdn_mm = 0, t_gdn_rec = 0, t_qsa_mm = 0, t_qsa_att = 0;
        double t_router = 0, t_moe_gu = 0, t_moe_dn = 0, t_ple = 0, t_lm = 0;
        int pos = 128;

        for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
            const LayerWeights &L = e->layers[il];
            if (il == Q4_PLE_LAYER_ID) {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_gemv(e, enc, L.ple_key,   e->buf_ple_emb, 0, e->buf_ple_key, 0, Q4_HIDDEN, Q4_HC_DIM, 1.0f);
                encode_gemv(e, enc, L.ple_value, e->buf_ple_emb, 0, e->buf_ple_val, 0, Q4_HIDDEN, Q4_HIDDEN, 1.0f);
                [enc setComputePipelineState:e->pso_ple_gate_norm];
                [enc setBuffer:e->buf_ple_key offset:0 atIndex:0]; [enc setBuffer:e->buf_ple_val offset:0 atIndex:1];
                [enc setBuffer:e->buf_res_hc offset:0 atIndex:2]; [enc setBuffer:L.ple_norm_key.buf offset:L.ple_norm_key.offset atIndex:3];
                [enc setBuffer:L.ple_norm_query.buf offset:L.ple_norm_query.offset atIndex:4]; [enc setBuffer:L.ple_norm_conv.buf offset:L.ple_norm_conv.offset atIndex:5];
                [enc setBuffer:e->buf_ple_gated offset:0 atIndex:6]; [enc setBuffer:e->buf_ple_normed offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:e->pso_ple_conv_add];
                [enc setBuffer:e->buf_ple_normed offset:0 atIndex:0]; [enc setBuffer:e->buf_ple_gated offset:0 atIndex:1];
                [enc setBuffer:L.ple_conv1d.buf offset:L.ple_conv1d.offset atIndex:2]; [enc setBuffer:e->buf_ple_conv_st offset:0 atIndex:3];
                [enc setBuffer:e->buf_res_hc offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                t_ple += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_hc_mix(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
                [enc endEncoding];
                t_hc += gpu_ms(cb);
            }
            if (q4_is_gdn_layer(il)) {
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemv(e, enc, L.attn_qkv_gate, e->buf_cur, 0, e->buf_qkvz, 0, Q4_HIDDEN, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, 1.0f);
                    encode_gemv(e, enc, L.ssm_beta_alpha, e->buf_cur, 0, e->buf_ba, 0, Q4_HIDDEN, Q4_GDN_V_HEADS * 2, 1.0f);
                    [enc endEncoding];
                    t_gdn_mm += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:e->pso_gdn_conv];
                    [enc setBuffer:e->buf_qkvz offset:0 atIndex:0]; [enc setBuffer:L.ssm_conv1d.buf offset:L.ssm_conv1d.offset atIndex:1];
                    [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:2]; [enc setBuffer:e->buf_qkv_conv offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:e->pso_gdn_delta];
                    [enc setBuffer:e->buf_qkv_conv offset:0 atIndex:0]; [enc setBuffer:e->buf_qkvz offset:(Q4_GDN_CONV_DIM * 4) atIndex:1];
                    [enc setBuffer:e->buf_ba offset:0 atIndex:2]; [enc setBuffer:L.ssm_dt.buf offset:L.ssm_dt.offset atIndex:3];
                    [enc setBuffer:L.ssm_a.buf offset:L.ssm_a.offset atIndex:4]; [enc setBuffer:L.ssm_norm.buf offset:L.ssm_norm.offset atIndex:5];
                    [enc setBuffer:e->gdn_ssm_states[il] offset:0 atIndex:6]; [enc setBuffer:e->buf_gdn_out offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    t_gdn_rec += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemv(e, enc, L.ssm_out, e->buf_gdn_out, 0, e->buf_block_out, 0, Q4_GDN_VAL_DIM, Q4_HIDDEN, 1.0f);
                    [enc endEncoding];
                    t_gdn_mm += gpu_ms(cb);
                }
            } else {
                uint32_t u_pos = (uint32_t)pos, n_ctx = (uint32_t)(pos + 1), use_sp = 0;
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemv(e, enc, L.idx_q_proj, e->buf_cur, 0, e->buf_idx_q_raw, 0, Q4_HIDDEN, Q4_QSA_IDX_HEADS * Q4_QSA_IDX_HEAD_DIM, 1.0f);
                    encode_gemv(e, enc, L.idx_k_proj, e->buf_cur, 0, e->buf_idx_k_raw, 0, Q4_HIDDEN, Q4_QSA_IDX_HEAD_DIM, 1.0f);
                    encode_gemv(e, enc, L.attn_q, e->buf_cur, 0, e->buf_q_full, 0, Q4_HIDDEN, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, 1.0f);
                    encode_gemv(e, enc, L.attn_k, e->buf_cur, 0, e->buf_k_in, 0, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
                    encode_gemv(e, enc, L.attn_v, e->buf_cur, 0, e->buf_v_in, 0, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
                    [enc endEncoding];
                    t_qsa_mm += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:e->pso_qsa_norm_rope];
                    [enc setBuffer:e->buf_q_full offset:0 atIndex:0]; [enc setBuffer:e->buf_k_in offset:0 atIndex:1];
                    [enc setBuffer:e->buf_v_in offset:0 atIndex:2]; [enc setBuffer:L.attn_q_norm.buf offset:L.attn_q_norm.offset atIndex:3];
                    [enc setBuffer:L.attn_k_norm.buf offset:L.attn_k_norm.offset atIndex:4]; [enc setBuffer:e->buf_q_cur offset:0 atIndex:5];
                    [enc setBuffer:e->buf_q_gate offset:0 atIndex:6]; [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:7];
                    [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:8]; [enc setBytes:&u_pos length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS + Q4_QSA_KV_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:e->pso_qsa_attn];
                    [enc setBuffer:e->buf_q_cur offset:0 atIndex:0]; [enc setBuffer:e->buf_q_gate offset:0 atIndex:1];
                    [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:2]; [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:3];
                    [enc setBuffer:e->buf_sel_blocks offset:0 atIndex:4]; [enc setBuffer:e->buf_attn_out offset:0 atIndex:5];
                    [enc setBytes:&n_ctx length:4 atIndex:6]; [enc setBytes:&use_sp length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    t_qsa_att += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemv(e, enc, L.attn_output, e->buf_attn_out, 0, e->buf_block_out, 0, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, Q4_HIDDEN, 1.0f);
                    [enc endEncoding];
                    t_qsa_mm += gpu_ms(cb);
                }
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_hc_combine_and_norm(e, enc, L.hc_ffn_norm);
                encode_hc_mix(e, enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true, true);
                [enc endEncoding];
                t_hc += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:e->pso_moe_router_mm];
                [enc setBuffer:e->buf_cur offset:0 atIndex:0]; [enc setBuffer:L.ffn_gate_inp.buf offset:L.ffn_gate_inp.offset atIndex:1];
                [enc setBuffer:L.ffn_gate_inp_shexp.buf offset:L.ffn_gate_inp_shexp.offset atIndex:2];
                [enc setBuffer:e->buf_router_logits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:e->pso_moe_router_sel];
                [enc setBuffer:e->buf_router_logits offset:0 atIndex:0];
                [enc setBuffer:e->buf_top_ids offset:0 atIndex:1]; [enc setBuffer:e->buf_top_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                t_router += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:e->pso_moe_gate_up];
                [enc setBuffer:e->buf_cur offset:0 atIndex:0]; [enc setBuffer:L.ffn_gate_exps.buf offset:L.ffn_gate_exps.offset atIndex:1];
                [enc setBuffer:L.ffn_up_exps.buf offset:L.ffn_up_exps.offset atIndex:2]; [enc setBuffer:L.ffn_gate_shexp.buf offset:L.ffn_gate_shexp.offset atIndex:3];
                [enc setBuffer:L.ffn_up_shexp.buf offset:L.ffn_up_shexp.offset atIndex:4]; [enc setBuffer:e->buf_top_ids offset:0 atIndex:5];
                [enc setBuffer:e->buf_moe_inter offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 4, Q4_NUM_EXPERTS_PER_TOK + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                t_moe_gu += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:e->pso_moe_down];
                [enc setBuffer:e->buf_moe_inter offset:0 atIndex:0]; [enc setBuffer:L.ffn_down_exps.buf offset:L.ffn_down_exps.offset atIndex:1];
                [enc setBuffer:L.ffn_down_shexp.buf offset:L.ffn_down_shexp.offset atIndex:2]; [enc setBuffer:e->buf_top_ids offset:0 atIndex:3];
                [enc setBuffer:e->buf_top_w offset:0 atIndex:4]; [enc setBuffer:e->buf_block_out offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                t_moe_dn += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_hc_combine(e, enc);
                [enc endEncoding];
                t_hc += gpu_ms(cb);
            }
        }
        {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_hc_mix(e, enc, e->output_hc_norm, e->output_hc_down, e->output_hc_up, false);
            [enc endEncoding];
            t_hc += gpu_ms(cb);
        }
        {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gemv(e, enc, e->output_w, e->buf_cur, 0, e->buf_logits, 0, Q4_HIDDEN, Q4_VOCAB_SIZE, 1.0f);
            encode_gpu_argmax(e, enc);
            [enc endEncoding];
            t_lm += gpu_ms(cb);
        }
        double tot_dec = t_hc + t_gdn_mm + t_gdn_rec + t_qsa_mm + t_qsa_att + t_router + t_moe_gu + t_moe_dn + t_ple + t_lm;
        printf("\n=== DECODE 1-TOKEN GPU BREAKDOWN (sum=%.2f ms -> %.1f tok/s GPU) ===\n", tot_dec, 1000.0 / tot_dec);
        printf("  Hyper-Connections (81x): %6.2f ms (%4.1f%%)\n", t_hc,      100.0 * t_hc / tot_dec);
        printf("  GDN Matmuls (30x):       %6.2f ms (%4.1f%%)\n", t_gdn_mm,  100.0 * t_gdn_mm / tot_dec);
        printf("  GDN Conv+Delta (30x):    %6.2f ms (%4.1f%%)\n", t_gdn_rec, 100.0 * t_gdn_rec / tot_dec);
        printf("  QSA Matmuls (10x):       %6.2f ms (%4.1f%%)\n", t_qsa_mm,  100.0 * t_qsa_mm / tot_dec);
        printf("  QSA Attention (10x):     %6.2f ms (%4.1f%%)\n", t_qsa_att, 100.0 * t_qsa_att / tot_dec);
        printf("  MoE Router (40x):        %6.2f ms (%4.1f%%)\n", t_router,  100.0 * t_router / tot_dec);
        printf("  MoE Gate/Up (40x):       %6.2f ms (%4.1f%%)\n", t_moe_gu,  100.0 * t_moe_gu / tot_dec);
        printf("  MoE Down (40x):          %6.2f ms (%4.1f%%)\n", t_moe_dn,  100.0 * t_moe_dn / tot_dec);
        printf("  Layer-1 PLE:             %6.2f ms (%4.1f%%)\n", t_ple,     100.0 * t_ple / tot_dec);
        printf("  LM Head (248K vocab):    %6.2f ms (%4.1f%%)\n", t_lm,      100.0 * t_lm / tot_dec);

        // --- 2. Prefill 128-token per-stage GPU breakdown ---
        q4_engine_reset(e);
        double p_hc = 0, p_gdn_mm = 0, p_gdn_rec = 0, p_qsa_mm = 0, p_qsa_att = 0;
        double p_moe_sh = 0, p_moe_gu = 0, p_moe_dn = 0, p_ple = 0;
        uint32_t B = 128, sp = 0;

        for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
            const LayerWeights &L = e->layers[il];
            if (il == Q4_PLE_LAYER_ID) {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_gemm_nax(e, enc, L.ple_key, e->b_ple_emb, Q4_HIDDEN, e->b_ple_key, Q4_HC_DIM, B, Q4_HIDDEN, Q4_HC_DIM, 1.0f);
                encode_gemm_nax(e, enc, L.ple_value, e->b_ple_emb, Q4_HIDDEN, e->b_ple_val, Q4_HIDDEN, B, Q4_HIDDEN, Q4_HIDDEN, 1.0f, true);
                [enc setComputePipelineState:e->pso_ple_gate_norm_b];
                [enc setBuffer:e->b_ple_key offset:0 atIndex:0]; [enc setBuffer:e->b_ple_val offset:0 atIndex:1];
                [enc setBuffer:e->b_res_hc offset:0 atIndex:2]; [enc setBuffer:L.ple_norm_key.buf offset:L.ple_norm_key.offset atIndex:3];
                [enc setBuffer:L.ple_norm_query.buf offset:L.ple_norm_query.offset atIndex:4]; [enc setBuffer:L.ple_norm_conv.buf offset:L.ple_norm_conv.offset atIndex:5];
                [enc setBuffer:e->b_ple_gated offset:0 atIndex:6]; [enc setBuffer:e->b_ple_normed offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:e->pso_ple_conv_add_b];
                [enc setBuffer:e->b_ple_normed offset:0 atIndex:0]; [enc setBuffer:e->b_ple_gated offset:0 atIndex:1];
                [enc setBuffer:L.ple_conv1d.buf offset:L.ple_conv1d.offset atIndex:2]; [enc setBuffer:e->buf_ple_conv_st offset:0 atIndex:3];
                [enc setBuffer:e->b_res_hc offset:0 atIndex:4]; [enc setBytes:&B length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                p_ple += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_hc_mix_batch(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B);
                [enc endEncoding];
                p_hc += gpu_ms(cb);
            }
            if (q4_is_gdn_layer(il)) {
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemm_nax(e, enc, L.attn_qkv_gate, e->b_cur, Q4_HIDDEN, e->b_qkvz, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, B, Q4_HIDDEN, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, 1.0f, true);
                    encode_gemm_nax(e, enc, L.ssm_beta_alpha, e->b_cur, Q4_HIDDEN, e->b_ba, Q4_GDN_V_HEADS * 2, B, Q4_HIDDEN, Q4_GDN_V_HEADS * 2, 1.0f, true);
                    [enc endEncoding];
                    p_gdn_mm += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:e->pso_gdn_conv_b];
                    [enc setBuffer:e->b_qkvz offset:0 atIndex:0]; [enc setBuffer:L.ssm_conv1d.buf offset:L.ssm_conv1d.offset atIndex:1];
                    [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:2]; [enc setBuffer:e->b_qkv_conv offset:0 atIndex:3];
                    [enc setBytes:&B length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:e->pso_gdn_delta_b];
                    [enc setBuffer:e->b_qkv_conv offset:0 atIndex:0]; [enc setBuffer:e->b_ba offset:0 atIndex:1];
                    [enc setBuffer:L.ssm_dt.buf offset:L.ssm_dt.offset atIndex:2]; [enc setBuffer:L.ssm_a.buf offset:L.ssm_a.offset atIndex:3];
                    [enc setBuffer:e->gdn_ssm_states[il] offset:0 atIndex:4]; [enc setBuffer:e->b_gdn_out offset:0 atIndex:5];
                    [enc setBytes:&B length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setComputePipelineState:e->pso_gdn_rms_f16_b];
                    [enc setBuffer:e->b_gdn_out offset:0 atIndex:0]; [enc setBuffer:e->b_qkvz offset:0 atIndex:1];
                    [enc setBuffer:L.ssm_norm.buf offset:L.ssm_norm.offset atIndex:2]; [enc setBuffer:e->b_f16_tmp offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    p_gdn_rec += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemm_nax(e, enc, L.ssm_out, e->b_gdn_out, Q4_GDN_VAL_DIM, e->b_block_out, Q4_HIDDEN, B, Q4_GDN_VAL_DIM, Q4_HIDDEN, 1.0f, true);
                    [enc endEncoding];
                    p_gdn_mm += gpu_ms(cb);
                }
            } else {
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemm_nax(e, enc, L.idx_k_proj, e->b_cur, Q4_HIDDEN, e->b_idx_k_raw, Q4_QSA_IDX_HEAD_DIM, B, Q4_HIDDEN, Q4_QSA_IDX_HEAD_DIM, 1.0f, true);
                    encode_gemm_nax(e, enc, L.attn_q, e->b_cur, Q4_HIDDEN, e->b_q_full, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, B, Q4_HIDDEN, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, 1.0f, true);
                    encode_gemm_nax(e, enc, L.attn_k, e->b_cur, Q4_HIDDEN, e->b_k_in, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f, true);
                    encode_gemm_nax(e, enc, L.attn_v, e->b_cur, Q4_HIDDEN, e->b_v_in, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f, true);
                    [enc endEncoding];
                    p_qsa_mm += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:e->pso_qsa_idx_k_b];
                    [enc setBuffer:e->b_idx_k_raw offset:0 atIndex:0]; [enc setBuffer:L.idx_k_norm.buf offset:L.idx_k_norm.offset atIndex:1];
                    [enc setBuffer:e->qsa_idx_k_raw[il] offset:0 atIndex:2]; [enc setBuffer:e->qsa_idx_k_pool[il] offset:0 atIndex:3];
                    [enc setBytes:&sp length:4 atIndex:4]; [enc setBytes:&B length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:e->pso_qsa_norm_rope_b];
                    [enc setBuffer:e->b_q_full offset:0 atIndex:0]; [enc setBuffer:e->b_k_in offset:0 atIndex:1];
                    [enc setBuffer:e->b_v_in offset:0 atIndex:2]; [enc setBuffer:L.attn_q_norm.buf offset:L.attn_q_norm.offset atIndex:3];
                    [enc setBuffer:L.attn_k_norm.buf offset:L.attn_k_norm.offset atIndex:4]; [enc setBuffer:e->b_q_cur offset:0 atIndex:5];
                    [enc setBuffer:e->b_q_gate offset:0 atIndex:6]; [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:7];
                    [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:8]; [enc setBytes:&sp length:4 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS + Q4_QSA_KV_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:e->pso_qsa_attn_b];
                    [enc setBuffer:e->b_q_cur offset:0 atIndex:0]; [enc setBuffer:e->b_q_gate offset:0 atIndex:1];
                    [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:2]; [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:3];
                    [enc setBuffer:e->b_attn_out offset:0 atIndex:4]; [enc setBytes:&sp length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    p_qsa_att += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemm_nax(e, enc, L.attn_output, e->b_attn_out, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, e->b_block_out, Q4_HIDDEN, B, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, Q4_HIDDEN, 1.0f);
                    [enc endEncoding];
                    p_qsa_mm += gpu_ms(cb);
                }
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_hc_combine_and_norm_batch(e, enc, L.hc_ffn_norm, B);
                encode_hc_mix_batch(e, enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, B, true);
                [enc endEncoding];
                p_hc += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_gemm_nax(e, enc, L.ffn_gate_shexp, e->b_cur, Q4_HIDDEN, e->b_sh_gate, Q4_SHARED_INTER_SIZE, B, Q4_HIDDEN, Q4_SHARED_INTER_SIZE, 1.0f, true);
                encode_gemm_nax(e, enc, L.ffn_up_shexp, e->b_cur, Q4_HIDDEN, e->b_sh_up, Q4_SHARED_INTER_SIZE, B, Q4_HIDDEN, Q4_SHARED_INTER_SIZE, 1.0f, true);
                {
                    uint32_t rN = Q4_NUM_EXPERTS, rK = Q4_HIDDEN;
                    [enc setComputePipelineState:e->pso_gemm_f16_nax];
                    [enc setBuffer:L.ffn_gate_inp.buf offset:L.ffn_gate_inp.offset atIndex:0];
                    [enc setBuffer:e->b_f16_tmp offset:0 atIndex:1]; [enc setBuffer:e->b_router_logits offset:0 atIndex:2];
                    [enc setBytes:&B length:4 atIndex:3]; [enc setBytes:&rN length:4 atIndex:4]; [enc setBytes:&rK length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((rN + 31) / 32, (B + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc setComputePipelineState:e->pso_moe_router_b];
                [enc setBuffer:e->b_router_logits offset:0 atIndex:0]; [enc setBuffer:e->b_f16_tmp offset:0 atIndex:1];
                [enc setBuffer:L.ffn_gate_inp_shexp.buf offset:L.ffn_gate_inp_shexp.offset atIndex:2];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:3]; [enc setBuffer:e->b_top_w offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:e->pso_moe_buckets];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:0]; [enc setBuffer:e->b_exp_counts offset:0 atIndex:1];
                [enc setBuffer:e->b_exp_toks offset:0 atIndex:2]; [enc setBuffer:e->b_exp_slots offset:0 atIndex:3];
                [enc setBytes:&B length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(Q4_NUM_EXPERTS, 1, 1)];
                [enc endEncoding];
                p_moe_sh += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:e->pso_moe_grp_gu];
                [enc setBuffer:e->b_f16_tmp offset:0 atIndex:0]; [enc setBuffer:L.ffn_gate_exps.buf offset:L.ffn_gate_exps.offset atIndex:1];
                [enc setBuffer:L.ffn_up_exps.buf offset:L.ffn_up_exps.offset atIndex:2]; [enc setBuffer:e->b_exp_counts offset:0 atIndex:3];
                [enc setBuffer:e->b_exp_toks offset:0 atIndex:4]; [enc setBuffer:e->b_exp_slots offset:0 atIndex:5];
                [enc setBuffer:e->b_moe_inter offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 64, Q4_NUM_EXPERTS, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                uint32_t sh_n = B * Q4_SHARED_INTER_SIZE;
                [enc setComputePipelineState:e->pso_swiglu_f16];
                [enc setBuffer:e->b_sh_gate offset:0 atIndex:0]; [enc setBuffer:e->b_sh_up offset:0 atIndex:1];
                [enc setBuffer:e->b_f16_tmp offset:0 atIndex:2]; [enc setBytes:&sh_n length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((sh_n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_gemm_nax(e, enc, L.ffn_down_shexp, e->b_sh_gate, Q4_SHARED_INTER_SIZE, e->b_sh_out, Q4_HIDDEN, B, Q4_SHARED_INTER_SIZE, Q4_HIDDEN, 1.0f, true);
                [enc endEncoding];
                p_moe_gu += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:e->pso_moe_grp_dn];
                [enc setBuffer:e->b_moe_inter offset:0 atIndex:0]; [enc setBuffer:L.ffn_down_exps.buf offset:L.ffn_down_exps.offset atIndex:1];
                [enc setBuffer:e->b_exp_counts offset:0 atIndex:2]; [enc setBuffer:e->b_exp_toks offset:0 atIndex:3];
                [enc setBuffer:e->b_exp_slots offset:0 atIndex:4]; [enc setBuffer:e->b_moe_slot_out offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 64, Q4_NUM_EXPERTS, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:e->pso_moe_red_sh];
                [enc setBuffer:e->b_moe_slot_out offset:0 atIndex:0]; [enc setBuffer:e->b_sh_out offset:0 atIndex:1];
                [enc setBuffer:e->b_top_w offset:0 atIndex:2]; [enc setBuffer:e->b_block_out offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                p_moe_dn += gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_hc_combine_batch(e, enc, B);
                [enc endEncoding];
                p_hc += gpu_ms(cb);
            }
        }
        double tot_pf = p_hc + p_gdn_mm + p_gdn_rec + p_qsa_mm + p_qsa_att + p_moe_sh + p_moe_gu + p_moe_dn + p_ple;
        printf("\n=== PREFILL 128-TOKEN GPU BREAKDOWN (sum=%.1f ms -> %.1f tok/s GPU) ===\n", tot_pf, 128000.0 / tot_pf);
        printf("  Hyper-Connections (80x): %6.1f ms (%4.1f%%)\n", p_hc,      100.0 * p_hc / tot_pf);
        printf("  GDN NAX Matmuls (30x):   %6.1f ms (%4.1f%%)\n", p_gdn_mm,  100.0 * p_gdn_mm / tot_pf);
        printf("  GDN Conv+Delta (30x):    %6.1f ms (%4.1f%%)\n", p_gdn_rec, 100.0 * p_gdn_rec / tot_pf);
        printf("  QSA NAX Matmuls (10x):   %6.1f ms (%4.1f%%)\n", p_qsa_mm,  100.0 * p_qsa_mm / tot_pf);
        printf("  QSA Attention (10x):     %6.1f ms (%4.1f%%)\n", p_qsa_att, 100.0 * p_qsa_att / tot_pf);
        printf("  MoE Router+Shared (40x): %6.1f ms (%4.1f%%)\n", p_moe_sh,  100.0 * p_moe_sh / tot_pf);
        printf("  MoE Grouped GU (40x):    %6.1f ms (%4.1f%%)\n", p_moe_gu,  100.0 * p_moe_gu / tot_pf);
        printf("  MoE Grouped DN (40x):    %6.1f ms (%4.1f%%)\n", p_moe_dn,  100.0 * p_moe_dn / tot_pf);
        printf("  Layer-1 PLE:             %6.1f ms (%4.1f%%)\n", p_ple,     100.0 * p_ple / tot_pf);
    }
}
