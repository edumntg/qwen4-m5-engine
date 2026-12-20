// src/engine.mm
// Bare-metal Objective-C++ Metal 4 host runtime for Qwen4-35B-A3B (+ 20B Engram) on Apple M5.
// Zero llama.cpp, zero MLX, zero Core ML.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.h"
#include "expert_stats.h"
#include "expert_cache.h"
#include "m5_format.h"
#include "engram.h"

#include <stdio.h>
#include <algorithm>
#include <vector>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <time.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>

static inline double eng_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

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

constexpr size_t expert_bytes = (Q4_HIDDEN * Q4_MOE_INTER / 128) * sizeof(m5_block_q2_g128);

struct CachedLayer {
    ExpertCache map;
    uint64_t offset[3] = {};
    id<MTLBuffer> weights;
};

struct q4_engine {
    int cache_slots = 0;
    CachedLayer *cached = nullptr;
    id<MTLBuffer> overflow;
    uint64_t cache_loads = 0, cache_requests = 0;
    double cache_io_ms = 0;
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
    id<MTLComputePipelineState> pso_qsa_norm_rope_b_fork;
    id<MTLComputePipelineState> pso_qsa_norm_rope_b;
    id<MTLComputePipelineState> pso_qsa_idx_k_b_fork;
    id<MTLComputePipelineState> pso_qsa_idx_k_b;
    id<MTLComputePipelineState> pso_qsa_attn_b_fork;
    id<MTLComputePipelineState> pso_qsa_attn_b;
    id<MTLComputePipelineState> pso_moe_router_b;
    id<MTLComputePipelineState> pso_moe_buckets;
    id<MTLComputePipelineState> pso_moe_grp_gu;
    id<MTLComputePipelineState> pso_moe_grp_dn;
    id<MTLComputePipelineState> pso_moe_red_sh;
    id<MTLComputePipelineState> pso_swiglu_f16;

    // Small-batch (M <= 16) verify, non-destructive rollback, fast Q2 draft LM, and MTP pipelines
    id<MTLComputePipelineState> pso_gemm_q8_nax_m16;
    id<MTLComputePipelineState> pso_gemm_q4_nax_m16;
    id<MTLComputePipelineState> pso_gemm_q8_nax_m16_32;
    id<MTLComputePipelineState> pso_gemm_q4_nax_m16_32;
    id<MTLComputePipelineState> pso_gemm_f16_nax_m16;
    id<MTLComputePipelineState> pso_gemv_q2_wide;
    id<MTLComputePipelineState> pso_argmax1_b;
    id<MTLComputePipelineState> pso_argmax2_b;
    id<MTLComputePipelineState> pso_ple_conv_verify_fork;
    id<MTLComputePipelineState> pso_ple_conv_verify;
    id<MTLComputePipelineState> pso_ple_conv_commit;
    id<MTLComputePipelineState> pso_gdn_conv_verify_fork;
    id<MTLComputePipelineState> pso_gdn_conv_verify;
    id<MTLComputePipelineState> pso_gdn_conv_commit;
    id<MTLComputePipelineState> pso_gdn_delta_verify_fork;
    id<MTLComputePipelineState> pso_gdn_delta_verify;
    id<MTLComputePipelineState> pso_mtp_eh_concat;
    id<MTLComputePipelineState> pso_mtp_screen, pso_mtp_pick, pso_mtp_rerank;
    id<MTLBuffer> mtp_candidates;
    bool mtp_screen = true;
    bool verify_forked = false;
    bool fork_draft = false;
    bool fast_vocab = false;
    int  moe_budget = 0;      // 0 = unlimited (lossless), else MoE-Spec max unique experts/layer
    int  moe_topk   = Q4_NUM_EXPERTS_PER_TOK; // 1..8 per-token active experts
    float moe_topp  = 1.0f;   // <=1.0 dynamic top-p expert cumulative mass threshold
    float fsd_gap   = 0.0f;   // <=0 lossless, else Training-Free FSD max logit gap z_top1 - z_draft
    float fsd_crit  = 1.8f;   // Criticality-Gated FSD: target top1-top2 margin above which acceptance tightens
    std::vector<int> vocab_blocks;

    // Zero-SRAM, zero-spill compile-time-unrolled B = 2..12 verify pipelines
    id<MTLComputePipelineState> pso_gemv_q4_b[9];
    id<MTLComputePipelineState> pso_gemv_q8_b[9];
    id<MTLComputePipelineState> pso_gemv_q8_wk_b[9];
    id<MTLComputePipelineState> pso_gemv_q8_wk_h[13];
    id<MTLComputePipelineState> pso_hc_norm_f32_b;
    id<MTLComputePipelineState> pso_hc_cnorm_f32_b;
    id<MTLComputePipelineState> pso_hc_up_q4_b[13];
    id<MTLComputePipelineState> pso_hc_up_q8_b[13];
    id<MTLComputePipelineState> pso_gdn_rms_f32_b;
    id<MTLComputePipelineState> pso_moe_rtr_gemv_b[13];
    id<MTLComputePipelineState> pso_moe_sh_gu_b[13];
    id<MTLComputePipelineState> pso_moe_rtr_sel_v;
    id<MTLComputePipelineState> pso_swiglu_f32_ip;
    id<MTLComputePipelineState> pso_moe_v_gu;
    id<MTLComputePipelineState> pso_moe_v_dn;
    id<MTLComputePipelineState> pso_gemv_q4_wh_b[13];
    id<MTLComputePipelineState> pso_q4_sums, pso_q4_sum_b[9];
    id<MTLBuffer> q4_sums;
    id<MTLComputePipelineState> pso_moe_buckets_c;
    id<MTLComputePipelineState> pso_moe_buckets_budget;
    id<MTLComputePipelineState> pso_moe_v_gu_c;
    id<MTLComputePipelineState> pso_moe_v_dn_c;
    uint32_t moe_down_groups;
    id<MTLComputePipelineState> pso_f32_to_f16_v4;
    id<MTLComputePipelineState> pso_moe_gu_q4;
    id<MTLComputePipelineState> pso_moe_dn_q4;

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

    // Batched prefill arena (up to 256 tokens, some buffers share storage)
    id<MTLBuffer> b_emb;             // [B, 2048] f32
    id<MTLBuffer> b_res_hc;          // [B, 8192] f32
    id<MTLBuffer> b_xn;              // [B, 8192] f16
    id<MTLBuffer> b_f16_tmp;         // [B, 8192] f16 (input scratch for NAX GEMM)
    id<MTLBuffer> b_hc_lo_inj;       // [B, 260]  f32
    id<MTLBuffer> b_hc_gate;         // [B, 8192] f32
    id<MTLBuffer> b_cur;             // [B, 2048] f32
    id<MTLBuffer> b_block_out;       // [B, 2048] f32
    id<MTLBuffer> b_ple_emb;         // [B, 2048] f32
    id<MTLBuffer> b_ple_key;         // [B, 8192] f32
    id<MTLBuffer> b_ple_val;         // [B, 2048] f32
    id<MTLBuffer> b_ple_gated;       // [B, 8192] f32
    id<MTLBuffer> b_ple_normed;      // [B, 8192] f32
    id<MTLBuffer> b_qkvz;            // [B, 12288] f32
    id<MTLBuffer> b_ba;              // [B, 64]    f32
    id<MTLBuffer> b_qkv_conv;        // [B, 8192]  f32
    id<MTLBuffer> b_gdn_out;         // [B, 4096]  f32
    id<MTLBuffer> b_q_full;          // [B, 8192]  f32
    id<MTLBuffer> b_k_in;            // [B, 512]   f32
    id<MTLBuffer> b_v_in;            // [B, 512]   f32
    id<MTLBuffer> b_q_cur;           // [B, 4096]  f32
    id<MTLBuffer> b_q_gate;          // [B, 4096]  f32
    id<MTLBuffer> b_attn_out;        // [B, 4096]  f32
    id<MTLBuffer> b_idx_k_raw;       // [B, 128]   f32
    id<MTLBuffer> b_router_logits;   // [B, 256] f32
    bool count_routes = false;
    id<MTLBuffer> b_top_ids;         // [B, 8]     u32
    id<MTLBuffer> b_top_w;           // [B, 9]     f32
    id<MTLBuffer> b_moe_inter;       // [B, 8, 512] f16
    id<MTLBuffer> b_moe_slot_out;    // [B, 8, 2048] f16
    id<MTLBuffer> b_exp_counts;      // [256] u32
    id<MTLBuffer> b_exp_toks;        // [256, 256] u32
    id<MTLBuffer> b_exp_slots;       // [256, 256] u32
    id<MTLBuffer> b_sh_gate;         // [B, 512]   f32
    id<MTLBuffer> b_sh_up;           // [B, 512]   f32
    id<MTLBuffer> b_sh_out;          // [B, 2048]  f32

    // Speculative verification arena (non-destructive GDN/PLE + batched 248K logits)
    id<MTLBuffer> buf_ple_conv_alt;
    id<MTLBuffer> gdn_conv_alt[Q4_NUM_LAYERS];
    id<MTLBuffer> gdn_ssm_alt[Q4_NUM_LAYERS];
    id<MTLBuffer> v_gdn_raw_qkv[Q4_NUM_LAYERS];
    // Conv inputs cover the latest partial batch. Delta inputs can span
    // several accepted prefixes until the next full state swap or flush.
    uint32_t pending_conv = 0, pending_delta = 0;
    id<MTLBuffer> v_gdn_qkv_conv[Q4_NUM_LAYERS];
    id<MTLBuffer> v_gdn_ba[Q4_NUM_LAYERS];
    id<MTLBuffer> b_logits;          // [Q4_SPEC_MAX_B, Q4_VOCAB_SIZE] f32
    id<MTLBuffer> b_argmax_v1;       // [Q4_SPEC_MAX_B, 256] f32
    id<MTLBuffer> b_argmax_v2;       // [Q4_SPEC_MAX_B, 256] f32
    id<MTLBuffer> b_argmax_i1;       // [Q4_SPEC_MAX_B, 256] i32
    id<MTLBuffer> b_argmax_out;      // [Q4_SPEC_MAX_B] i32
    id<MTLBuffer> b_argmax_margin;   // [Q4_SPEC_MAX_B] f32
    id<MTLBuffer> v_xn_f32;          // [8, 8192] f32 for register-direct B <= 8 verify
    id<MTLBuffer> v_rtr_logits;      // [8, 257]  f32 for moe_router_gemv_batch
    id<MTLBuffer> v_active_exps;     // [256]     u32 compacted active expert IDs

    // Native Qwen4 MTP (blk.40.* from optional qwen4_mtp.m5bin)
    int           has_mtp;
    int           mtp_fd;
    void         *mtp_mmap;
    size_t        mtp_size;
    id<MTLBuffer> mtp_buf;
    LayerWeights  mtp_layer;
    TensorRef     mtp_eh_proj;
    TensorRef     mtp_enorm;
    TensorRef     mtp_hnorm;
    TensorRef     mtp_hc_head_norm;
    TensorRef     mtp_hc_head_down;
    TensorRef     mtp_hc_head_up;
    TensorRef     output_q2_w;
    id<MTLBuffer> buf_mtp_router_f16;
    id<MTLBuffer> mtp_k_cache;
    id<MTLBuffer> mtp_v_cache;
    id<MTLBuffer> buf_mtp_h_last;    // [8192] f32 latest accepted trunk res_hc
    id<MTLBuffer> buf_mtp_eh_f16;    // [64 * 4 * 4096] f16
    id<MTLBuffer> buf_mtp_h_batch;   // [64 * 8192] f32
    id<MTLBuffer> buf_mtp_emb_batch; // [64 * 2048] f32
    bool copy_enabled;
    int copy_start, copy_end;
    std::vector<float> copy_inputs; // embeddings followed by Engram vectors
    int           mtp_pos_offset;    // 0: pair (tok[i+1], h[i]) at RoPE pos i; 1: at pos i+1
    int           mtp_use_q2_lm;     // 0: exact Q4_0 output.weight; 1: fast Q2_G128 output_q2.weight
    float         mtp_min_margin;    // <=0 disables adaptive early-stop
    uint32_t      mtp_draft_vocab;   // active Q4_0 LM head rows scanned during MTP drafting (default 65536; 100% lossless!)
    int           mtp_vocab_locked;  // 1 if user explicitly configured mtp_draft_vocab
    uint32_t      mtp_pend_cnt;      // lazy deferred MTP KV pairs buffered in buf_mtp_emb_batch/h_batch
    uint32_t      mtp_pend_start;    // starting MTP RoPE position of buffered slot 0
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

static void flush_recurrent(q4_engine_t *e);

// Only long prompt copies need the larger recurrent rollback and logit buffers.
static void resize_verify_buffers(q4_engine_t *e, size_t rows, bool staged = false) {
    flush_recurrent(e);
    for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
        if (!q4_is_gdn_layer(il)) continue;
        if (staged && il) {
            e->v_gdn_raw_qkv[il] = e->v_gdn_raw_qkv[0];
            e->v_gdn_qkv_conv[il] = e->v_gdn_qkv_conv[0];
            e->v_gdn_ba[il] = e->v_gdn_ba[0];
            continue;
        }
        e->v_gdn_raw_qkv[il]   = alloc_shared(e->dev, rows * Q4_GDN_CONV_DIM * 4);
        e->v_gdn_qkv_conv[il]  = alloc_shared(e->dev, rows * Q4_GDN_CONV_DIM * 4);
        e->v_gdn_ba[il]        = alloc_shared(e->dev, rows * (Q4_GDN_V_HEADS * 2) * 4);
    }
    e->b_logits         = alloc_shared(e->dev, rows * Q4_VOCAB_SIZE * 4);
    e->b_argmax_v1      = alloc_shared(e->dev, rows * 256 * 4);
    e->b_argmax_v2      = alloc_shared(e->dev, rows * 256 * 4);
    e->b_argmax_i1      = alloc_shared(e->dev, rows * 256 * 4);
    e->b_argmax_out     = alloc_shared(e->dev, rows * 4);
    e->b_argmax_margin  = alloc_shared(e->dev, rows * 4);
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
// Automatically selects M=16 tiles when M <= 16 (speculative verify -> 5-6 KB SRAM, 0 wasted M-ops!),
// 32x32x64 for small N (<=512), and 64x64x32 for large N.
static inline void encode_gemm_nax_f16(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                       const TensorRef &W, id<MTLBuffer> x_f16, uint32_t in_stride,
                                       id<MTLBuffer> y_f32, uint32_t out_stride,
                                       uint32_t M, uint32_t K, uint32_t N, float scale) {
    bool use_m16 = (M <= 16);
    bool use_32  = (N <= 512);
    id<MTLComputePipelineState> pso;
    uint32_t tile_m, tile_n;
    if (use_m16) {
        tile_m = 16u;
        tile_n = use_32 ? 32u : 64u;
        if (use_32) pso = (W.dtype == M5_DTYPE_Q8_0) ? e->pso_gemm_q8_nax_m16_32 : e->pso_gemm_q4_nax_m16_32;
        else        pso = (W.dtype == M5_DTYPE_Q8_0) ? e->pso_gemm_q8_nax_m16    : e->pso_gemm_q4_nax_m16;
    } else if (use_32) {
        tile_m = 32u; tile_n = 32u;
        pso = (W.dtype == M5_DTYPE_Q8_0) ? e->pso_gemm_q8_nax_32 : e->pso_gemm_q4_nax_32;
    } else {
        tile_m = 64u; tile_n = 64u;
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
    [enc dispatchThreadgroups:MTLSizeMake((N + tile_n - 1) / tile_n, (M + tile_m - 1) / tile_m, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void encode_gpu_argmax_batch_n(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                             id<MTLBuffer> logits_buf, uint32_t B, uint32_t vocab) {
    [enc setComputePipelineState:e->pso_argmax1_b];
    [enc setBuffer:logits_buf     offset:0 atIndex:0];
    [enc setBuffer:e->b_argmax_v1 offset:0 atIndex:1];
    [enc setBuffer:e->b_argmax_i1 offset:0 atIndex:2];
    [enc setBuffer:e->b_argmax_v2 offset:0 atIndex:3];
    [enc setBytes:&vocab length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:e->pso_argmax2_b];
    [enc setBuffer:e->b_argmax_v1     offset:0 atIndex:0];
    [enc setBuffer:e->b_argmax_i1     offset:0 atIndex:1];
    [enc setBuffer:e->b_argmax_v2     offset:0 atIndex:2];
    [enc setBuffer:e->b_argmax_out    offset:0 atIndex:3];
    [enc setBuffer:e->b_argmax_margin offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void encode_gpu_argmax_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                           id<MTLBuffer> logits_buf, uint32_t B) {
    encode_gpu_argmax_batch_n(e, enc, logits_buf, B, Q4_VOCAB_SIZE);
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

static void bind_mtp_tensor(q4_engine_t *e, const char *name, const TensorRef &ref) {
    if (strcmp(name, "output_q2.weight") == 0) { e->output_q2_w = ref; return; }
    int il = -1;
    char suffix[64] = {0};
    if (sscanf(name, "blk.%d.%63s", &il, suffix) != 2 || il != 40) return;

    if      (strcmp(suffix, "nextn.eh_proj.weight") == 0)       e->mtp_eh_proj      = ref;
    else if (strcmp(suffix, "nextn.enorm.weight") == 0)         e->mtp_enorm        = ref;
    else if (strcmp(suffix, "nextn.hnorm.weight") == 0)         e->mtp_hnorm        = ref;
    else if (strcmp(suffix, "nextn.hc_head_norm.weight") == 0)  e->mtp_hc_head_norm = ref;
    else if (strcmp(suffix, "nextn.hc_head_down.weight") == 0)  e->mtp_hc_head_down = ref;
    else if (strcmp(suffix, "nextn.hc_head_up.weight") == 0)    e->mtp_hc_head_up   = ref;
    else {
        LayerWeights &L = e->mtp_layer;
        if      (strcmp(suffix, "hc_attn_norm.weight") == 0)        L.hc_attn_norm        = ref;
        else if (strcmp(suffix, "hc_attn_down_inject.weight") == 0) L.hc_attn_down_inject = ref;
        else if (strcmp(suffix, "hc_attn_up.weight") == 0)          L.hc_attn_up          = ref;
        else if (strcmp(suffix, "hc_ffn_norm.weight") == 0)         L.hc_ffn_norm         = ref;
        else if (strcmp(suffix, "hc_ffn_down_inject.weight") == 0)  L.hc_ffn_down_inject  = ref;
        else if (strcmp(suffix, "hc_ffn_up.weight") == 0)           L.hc_ffn_up           = ref;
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
}

// The layer profiler streams large weights from disk into a shared arena.
// Only this private loader can construct an engine with staged weights.
static q4_engine_t *load_engine(const char *model_dir, const char *metal_src_path, int max_ctx,
                                bool (*stage)(const m5_tensor_entry_t &), int cache_slots = 0) {
    @autoreleasepool {
        q4_engine_t *e = new q4_engine{};
        e->core_fd = e->mtp_fd = -1;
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
        e->pso_qsa_norm_rope_b_fork = make_pso(e->dev, e->lib, @"qsa_qk_norm_rope_store_batch_fork");
        e->pso_qsa_idx_k_b     = make_pso(e->dev, e->lib, @"qsa_indexer_k_batch");
        e->pso_qsa_idx_k_b_fork = make_pso(e->dev, e->lib, @"qsa_indexer_k_batch_fork");
        e->pso_qsa_attn_b      = make_pso(e->dev, e->lib, @"qsa_attention_gated_batch");
        e->pso_qsa_attn_b_fork = make_pso(e->dev, e->lib, @"qsa_attention_gated_batch_fork");
        e->pso_moe_router_b    = make_pso(e->dev, e->lib, @"moe_router_select_batch");
        e->pso_moe_buckets     = make_pso(e->dev, e->lib, @"moe_build_buckets");
        e->pso_moe_grp_gu      = make_pso(e->dev, e->lib, @"moe_grouped_gate_up_swiglu");
        e->pso_moe_grp_dn      = make_pso(e->dev, e->lib, @"moe_grouped_down");
        e->pso_moe_red_sh      = make_pso(e->dev, e->lib, @"moe_reduce_add_shared_batch");
        e->pso_swiglu_f16      = make_pso(e->dev, e->lib, @"swiglu_mul_f32_to_f16");

        e->pso_gemm_q8_nax_m16    = make_pso(e->dev, e->lib, @"gemm_q8_0_nax_m16");
        e->pso_gemm_q4_nax_m16    = make_pso(e->dev, e->lib, @"gemm_q4_0_nax_m16");
        e->pso_gemm_q8_nax_m16_32 = make_pso(e->dev, e->lib, @"gemm_q8_0_nax_m16_32");
        e->pso_gemm_q4_nax_m16_32 = make_pso(e->dev, e->lib, @"gemm_q4_0_nax_m16_32");
        e->pso_gemm_f16_nax_m16   = make_pso(e->dev, e->lib, @"gemm_f16_nax_m16");
        e->pso_gemv_q2_wide       = make_pso(e->dev, e->lib, @"gemv_q2_g128_wide");
        e->pso_argmax1_b          = make_pso(e->dev, e->lib, @"argmax_stage1_batch");
        e->pso_argmax2_b          = make_pso(e->dev, e->lib, @"argmax_stage2_batch");
        e->pso_ple_conv_verify    = make_pso(e->dev, e->lib, @"ple_dilated_conv_add_verify");
        e->pso_ple_conv_verify_fork = make_pso(e->dev, e->lib, @"ple_dilated_conv_add_verify_fork");
        e->pso_ple_conv_commit    = make_pso(e->dev, e->lib, @"ple_conv_commit");
        e->pso_gdn_conv_verify    = make_pso(e->dev, e->lib, @"gdn_conv1d_silu_verify");
        e->pso_gdn_conv_verify_fork = make_pso(e->dev, e->lib, @"gdn_conv1d_silu_verify_fork");
        e->pso_gdn_conv_commit    = make_pso(e->dev, e->lib, @"gdn_conv1d_commit");
        e->pso_gdn_delta_verify   = make_pso(e->dev, e->lib, @"gdn_delta_rule_verify");
        e->pso_gdn_delta_verify_fork = make_pso(e->dev, e->lib, @"gdn_delta_fork");
        e->pso_mtp_eh_concat      = make_pso(e->dev, e->lib, @"mtp_eh_norm_concat_f16");
        e->pso_mtp_screen = make_pso(e->dev, e->lib, @"mtp_screen");
        e->pso_mtp_pick = make_pso(e->dev, e->lib, @"mtp_pick");
        e->pso_mtp_rerank = make_pso(e->dev, e->lib, @"mtp_rerank");
        e->mtp_candidates = alloc_shared(e->dev, (Q4_VOCAB_SIZE / 8) * sizeof(uint32_t));

        for (int b = 2; b <= 8; ++b) {
            e->pso_gemv_q4_b[b]      = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"gemv_q4_0_b%d", b]);
            e->pso_gemv_q8_b[b]      = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"gemv_q8_0_b%d", b]);
            e->pso_gemv_q8_wk_b[b]   = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"gemv_q8_0_wk_b%d", b]);
        }
        for (int b = 2; b <= 12; ++b) {
            if (b >= 5 && b <= 8)
                e->pso_q4_sum_b[b] = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"gemv_q4_sum_h_b%d", b]);
            e->pso_gemv_q4_wh_b[b]   = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"gemv_q4_wide_h_b%d", b]);
            e->pso_gemv_q8_wk_h[b]   = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"gemv_q8_wk_h_b%d", b]);
            e->pso_hc_up_q4_b[b]     = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"hc_up_q4_b%d", b]);
            e->pso_hc_up_q8_b[b]     = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"hc_up_q8_b%d", b]);
            e->pso_moe_rtr_gemv_b[b] = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"moe_rtr_b%d", b]);
            e->pso_moe_sh_gu_b[b]    = make_pso(e->dev, e->lib, [NSString stringWithFormat:@"moe_sh_gu_b%d", b]);
        }
        e->pso_hc_norm_f32_b  = make_pso(e->dev, e->lib, @"hc_grouped_rmsnorm_f32_batch");
        e->pso_hc_cnorm_f32_b = make_pso(e->dev, e->lib, @"hc_combine_and_norm_f32_batch");
        e->pso_gdn_rms_f32_b  = make_pso(e->dev, e->lib, @"gdn_rms_sigmoid_f32_batch");
        e->pso_moe_rtr_sel_v  = make_pso(e->dev, e->lib, @"moe_router_select_verify");
        e->pso_swiglu_f32_ip  = make_pso(e->dev, e->lib, @"swiglu_mul_f32_inplace");
        e->pso_moe_v_gu       = make_pso(e->dev, e->lib, @"moe_verify_gate_up_q2");
        e->pso_moe_v_dn       = make_pso(e->dev, e->lib, @"moe_verify_down_q2");
        e->pso_moe_buckets_c  = make_pso(e->dev, e->lib, @"moe_build_buckets_direct");
        e->pso_moe_buckets_budget = make_pso(e->dev, e->lib, @"moe_build_buckets_budget");
        e->pso_moe_v_gu_c     = make_pso(e->dev, e->lib, @"moe_verify_gate_up_compact");
        // Alternate shader files may still use two rows per SIMD group.
        bool wide_down = [e->lib.functionNames containsObject:@"moe_verify_down_compact_x8"];
        e->moe_down_groups = Q4_HIDDEN_SIZE / (wide_down ? 32 : 8);
        e->pso_moe_v_dn_c = make_pso(e->dev, e->lib, wide_down ? @"moe_verify_down_compact_x8"
                                                                : @"moe_verify_down_compact");
        e->pso_f32_to_f16_v4  = make_pso(e->dev, e->lib, @"f32_to_f16_vec4");
        e->pso_moe_gu_q4      = make_pso(e->dev, e->lib, @"moe_fused_gate_up_swiglu_q4");
        e->pso_moe_dn_q4      = make_pso(e->dev, e->lib, @"moe_fused_down_reduce_q4");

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
        if (e->core_size < sizeof(*hdr) || hdr->magic != M5_CORE_MAGIC || hdr->version != M5_CORE_VERSION ||
            hdr->n_tensors > M5_MAX_TENSORS ||
            hdr->n_tensors > (e->core_size - sizeof(*hdr)) / sizeof(m5_tensor_entry_t)) {
            fprintf(stderr, "[engine] Invalid qwen4_core.m5bin header\n");
            q4_engine_destroy(e);
            return NULL;
        }
        const m5_tensor_entry_t *entries = (const m5_tensor_entry_t *)((const uint8_t *)e->core_mmap + sizeof(*hdr));

        if (cache_slots) {
            e->cache_slots = cache_slots;
            e->cached = new CachedLayer[Q4_NUM_LAYERS]{};
        }
        if ((stage || cache_slots) && fcntl(e->core_fd, F_NOCACHE, 1) != 0) {
            perror("F_NOCACHE");
            q4_engine_destroy(e);
            return nullptr;
        }

        // Only the converted router is used by the GPU. Keep its FP32
        // source pageable instead of wiring both versions into Metal.
        constexpr size_t router_elems = (size_t)Q4_NUM_EXPERTS * Q4_HIDDEN;
        e->buf_router_f16 = alloc_shared(e->dev, Q4_NUM_LAYERS * router_elems * sizeof(__fp16));
        auto is_router = [](const m5_tensor_entry_t &w) {
            return strnstr(w.name, ".ffn_gate_inp.weight", sizeof(w.name)) != nullptr;
        };
        auto expert_part = [](const m5_tensor_entry_t &w) {
            if (strnstr(w.name, ".ffn_gate_exps.weight", sizeof(w.name))) return 0;
            if (strnstr(w.name, ".ffn_up_exps.weight", sizeof(w.name))) return 1;
            if (strnstr(w.name, ".ffn_down_exps.weight", sizeof(w.name))) return 2;
            return -1;
        };
        auto skip_gpu = [&](const m5_tensor_entry_t &w) {
            return is_router(w) || (stage && stage(w)) || (cache_slots && expert_part(w) >= 0);
        };

        // Create zero-copy MTLBuffer chunks (each <= 1.5 GB, aligned to 16 KB Apple Silicon page)
        const uint64_t MAX_CHUNK = 1536ULL * 1024ULL * 1024ULL;
        uint32_t i = 0;
        while (i < hdr->n_tensors) {
            if (cache_slots && expert_part(entries[i]) >= 0) {
                const auto &w = entries[i++];
                int il = -1, part = expert_part(w);
                if (sscanf(w.name, "blk.%d.", &il) != 1 || il < 0 || il >= Q4_NUM_LAYERS ||
                    w.dtype != M5_DTYPE_Q2_G128 || w.nbytes != Q4_NUM_EXPERTS * expert_bytes ||
                    w.offset > e->core_size || w.nbytes > e->core_size - w.offset ||
                    e->cached[il].offset[part]) {
                    fprintf(stderr, "[engine] Invalid Q2 expert tensor\n");
                    q4_engine_destroy(e);
                    return nullptr;
                }
                e->cached[il].offset[part] = w.offset;
                TensorRef ref;
                ref.dtype = w.dtype;
                memcpy(ref.dims, w.dims, sizeof(ref.dims));
                bind_tensor(e, w.name, ref);
                continue;
            }
            if (is_router(entries[i])) {
                const auto &w = entries[i++];
                int il = -1;
                if (sscanf(w.name, "blk.%d.", &il) != 1 || il < 0 || il >= Q4_NUM_LAYERS ||
                    e->layers[il].ffn_gate_inp.buf || w.dtype != M5_DTYPE_F32 ||
                    w.nbytes != router_elems * sizeof(float) ||
                    w.offset > e->core_size || w.nbytes > e->core_size - w.offset) {
                    fprintf(stderr, "[engine] Invalid FP32 router\n");
                    q4_engine_destroy(e);
                    return nullptr;
                }
                const float *src = (const float *)((const uint8_t *)e->core_mmap + w.offset);
                auto dst = (__fp16 *)e->buf_router_f16.contents + il * router_elems;
                for (size_t k = 0; k < router_elems; ++k) dst[k] = (__fp16)src[k];
                TensorRef &ref = e->layers[il].ffn_gate_inp;
                ref.buf = e->buf_router_f16;
                ref.offset = il * router_elems * sizeof(__fp16);
                ref.dtype = M5_DTYPE_F16;
                memcpy(ref.dims, w.dims, sizeof(ref.dims));
                continue;
            }
            if (stage && stage(entries[i])) {
                ++i;
                continue;
            }
            uint64_t chunk_start = entries[i].offset;
            uint32_t j = i;
            uint64_t chunk_end = chunk_start;
            while (j < hdr->n_tensors) {
                if (skip_gpu(entries[j])) break;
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

        for (const auto &layer : e->layers) {
            if (!layer.ffn_gate_inp.buf) {
                fprintf(stderr, "[engine] Missing MoE router\n");
                q4_engine_destroy(e);
                return nullptr;
            }
        }

        if (cache_slots) {
            for (int il = 0; il < Q4_NUM_LAYERS; ++il)
                for (auto offset : e->cached[il].offset) if (!offset) {
                    fprintf(stderr, "[engine] Missing expert tensor\n");
                    q4_engine_destroy(e);
                    return nullptr;
                }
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

        // Batched prefill arena (max B = 256 tokens -> 2x weight reuse, single-pass up to 256-tok prompts!)
        const size_t MAX_B = stage && e->max_ctx < 256 ? e->max_ctx : 256;
        // Scratch lifetimes in the serial compute encoder. Each row finishes
        // before the next phase starts. Only one token mixer runs per layer.
        //   phase            A                 B              C
        //   PLE              key               gated          value
        //   HC               gate
        //   GDN              qkvz              qkv_conv       gdn_out
        //   QSA              q_full -> attn    q_cur          q_gate
        //   MoE              slot_out          sh_out         inter
        // Keep PLE normed, per-layer delta inputs and all CPU-prefetched
        // embeddings separate. Their lifetimes span multiple phases.
        constexpr size_t a = Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM;
        constexpr size_t b = Q4_GDN_CONV_DIM, c = Q4_GDN_VAL_DIM;
        constexpr size_t q = Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM;
        static_assert(a >= Q4_HC_DIM && a >= 2*q && 2*a >= Q4_NUM_EXPERTS_PER_TOK * Q4_HIDDEN);
        static_assert(b >= Q4_HC_DIM && b >= q && b >= Q4_HIDDEN);
        static_assert(c >= Q4_HIDDEN && c >= q && 2*c >= Q4_NUM_EXPERTS_PER_TOK * Q4_MOE_INTER_SIZE);
        e->b_qkvz = alloc_shared(e->dev, MAX_B * a * sizeof(float));
        e->b_qkv_conv = alloc_shared(e->dev, MAX_B * b * sizeof(float));
        e->b_gdn_out = alloc_shared(e->dev, MAX_B * c * sizeof(float));
        e->b_hc_gate = e->b_ple_key = e->b_q_full = e->b_attn_out = e->b_moe_slot_out = e->b_qkvz;
        e->b_ple_gated = e->b_q_cur = e->b_sh_out = e->b_qkv_conv;
        e->b_ple_val = e->b_q_gate = e->b_moe_inter = e->b_gdn_out;

        e->b_emb        = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_res_hc     = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 4);
        e->b_xn         = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 2);
        e->pso_q4_sums = make_pso(e->dev, e->lib, @"q4_block_sums");
        e->q4_sums = alloc_shared(e->dev, 8 * (Q4_HIDDEN / 32) * sizeof(float));
        e->b_f16_tmp    = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 2);
        e->b_hc_lo_inj  = alloc_shared(e->dev, MAX_B * (Q4_HC_LOWRANK + Q4_HC_COUNT) * 4);
        e->b_cur        = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_block_out  = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_ple_emb    = alloc_shared(e->dev, MAX_B * Q4_HIDDEN * 4);
        e->b_ple_normed = alloc_shared(e->dev, MAX_B * Q4_HC_DIM * 4);
        e->b_ba         = alloc_shared(e->dev, MAX_B * (Q4_GDN_V_HEADS * 2) * 4);
        e->b_k_in       = alloc_shared(e->dev, MAX_B * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->b_v_in       = alloc_shared(e->dev, MAX_B * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 4);
        e->b_idx_k_raw  = alloc_shared(e->dev, MAX_B * Q4_QSA_IDX_HEAD_DIM * 4);
        e->b_router_logits = alloc_shared(e->dev, MAX_B * Q4_NUM_EXPERTS * 4);
        e->b_top_ids    = alloc_shared(e->dev, std::max(MAX_B * Q4_NUM_EXPERTS_PER_TOK,
                                                        Q4_NUM_LAYERS * q4_route_stride) * sizeof(uint32_t));
        e->b_top_w      = alloc_shared(e->dev, MAX_B * (Q4_NUM_EXPERTS_PER_TOK + 1) * 4);
        e->b_exp_counts   = alloc_shared(e->dev, Q4_NUM_EXPERTS * 4);
        // Metal expert lists have fixed stride 256 even for a small profiler arena.
        e->b_exp_toks     = alloc_shared(e->dev, Q4_NUM_EXPERTS * 256 * 4);
        e->b_exp_slots    = alloc_shared(e->dev, Q4_NUM_EXPERTS * 256 * 4);
        e->b_sh_gate      = alloc_shared(e->dev, MAX_B * Q4_SHARED_INTER_SIZE * 4);
        e->b_sh_up        = alloc_shared(e->dev, MAX_B * Q4_SHARED_INTER_SIZE * 4);

        for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
            if (q4_is_gdn_layer(il)) {
                // The staged profiler finishes every pass for one layer
                // before resetting these buffers for the next layer.
                if (stage && il) {
                    e->gdn_conv_states[il] = e->gdn_conv_states[0];
                    e->gdn_conv_alt[il] = e->gdn_conv_alt[0];
                    e->gdn_ssm_states[il] = e->gdn_ssm_states[0];
                    e->gdn_ssm_alt[il] = e->gdn_ssm_alt[0];
                    continue;
                }
                e->gdn_conv_states[il] = alloc_shared(e->dev, (Q4_GDN_CONV_KERNEL - 1) * Q4_GDN_CONV_DIM * 4);
                e->gdn_ssm_states[il]  = alloc_shared(e->dev, Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 4);
                e->gdn_conv_alt[il]    = alloc_shared(e->dev, (Q4_GDN_CONV_KERNEL - 1) * Q4_GDN_CONV_DIM * 4);
                e->gdn_ssm_alt[il]     = alloc_shared(e->dev, Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 4);
            } else {
                e->qsa_k_cache[il]    = alloc_shared(e->dev, (size_t)e->max_ctx * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 2);
                e->qsa_v_cache[il]    = alloc_shared(e->dev, (size_t)e->max_ctx * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 2);
                e->qsa_idx_k_raw[il]  = alloc_shared(e->dev, (size_t)e->max_ctx * Q4_QSA_IDX_HEAD_DIM * 2);
                e->qsa_idx_k_pool[il] = alloc_shared(e->dev, (size_t)(e->max_ctx / 4 + 1) * Q4_QSA_IDX_HEAD_DIM * 2);
            }
        }
        e->buf_ple_conv_alt = alloc_shared(e->dev, Q4_PLE_CONV_HIST * Q4_HC_DIM * 4);
        resize_verify_buffers(e, Q4_SPEC_FAST_B, stage != nullptr);
        e->v_xn_f32         = alloc_shared(e->dev, Q4_SPEC_FAST_B * Q4_HC_DIM * 4);
        e->v_rtr_logits     = alloc_shared(e->dev, Q4_SPEC_FAST_B * (Q4_NUM_EXPERTS + 1) * 4);
        static_assert(Q4_SPEC_FAST_B * Q4_NUM_EXPERTS_PER_TOK <= Q4_NUM_EXPERTS);
        e->v_active_exps    = alloc_shared(e->dev, Q4_NUM_EXPERTS * 4);
        e->buf_mtp_h_last   = alloc_shared(e->dev, Q4_HC_DIM * 4);

        // Optional Native Qwen4 MTP (blk.40.* from models/qwen4_mtp.m5bin)
        e->mtp_fd = -1;
        e->has_mtp = 0;
        e->mtp_pos_offset  = 0;
        e->mtp_use_q2_lm   = 0;
        e->mtp_min_margin  = 0.0f;
        e->mtp_draft_vocab = 65536u;
        char p_mtp[1024];
        snprintf(p_mtp, sizeof(p_mtp), "%s/qwen4_mtp.m5bin", model_dir);
        e->mtp_fd = stage ? -1 : open(p_mtp, O_RDONLY);
        if (e->mtp_fd >= 0) {
            struct stat mst; fstat(e->mtp_fd, &mst);
            e->mtp_size = (size_t)mst.st_size;
            e->mtp_mmap = mmap(NULL, e->mtp_size, PROT_READ, MAP_PRIVATE, e->mtp_fd, 0);
            if (e->mtp_mmap != MAP_FAILED) {
                const m5_core_header_t *mhdr = (const m5_core_header_t *)e->mtp_mmap;
                if (mhdr->magic == M5_CORE_MAGIC && mhdr->version == M5_CORE_VERSION) {
                    const m5_tensor_entry_t *ment = (const m5_tensor_entry_t *)((const uint8_t *)e->mtp_mmap + sizeof(*mhdr));
                    uint64_t mstart = ment[0].offset;
                    uint64_t mlen = ((e->mtp_size - mstart) + 16383ULL) & ~16383ULL;
                    if (mstart + mlen > e->mtp_size) mlen = e->mtp_size - mstart;
                    e->mtp_buf = [e->dev newBufferWithBytesNoCopy:(uint8_t *)e->mtp_mmap + mstart
                                                          length:(NSUInteger)mlen
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
                    if (e->mtp_buf) {
                        for (uint32_t k = 0; k < mhdr->n_tensors; ++k) {
                            TensorRef ref;
                            ref.buf    = e->mtp_buf;
                            ref.offset = (NSUInteger)(ment[k].offset - mstart);
                            ref.dtype  = ment[k].dtype;
                            for (int d = 0; d < 4; ++d) ref.dims[d] = ment[k].dims[d];
                            bind_mtp_tensor(e, ment[k].name, ref);
                        }
                        // Convert blk.40 router F32 -> FP16 (1 MB)
                        e->buf_mtp_router_f16 = alloc_shared(e->dev, router_elems * sizeof(__fp16));
                        const float *mr_src = (const float *)((const uint8_t *)e->mtp_layer.ffn_gate_inp.buf.contents + e->mtp_layer.ffn_gate_inp.offset);
                        __fp16 *mr_dst = (__fp16 *)e->buf_mtp_router_f16.contents;
                        for (size_t k = 0; k < router_elems; ++k) mr_dst[k] = (__fp16)mr_src[k];
                        e->mtp_layer.ffn_gate_inp.buf    = e->buf_mtp_router_f16;
                        e->mtp_layer.ffn_gate_inp.offset = 0;

                        // MTP KV cache (1 QSA layer = ~9 MB) + scratch
                        e->mtp_k_cache       = alloc_shared(e->dev, (size_t)e->max_ctx * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 2);
                        e->mtp_v_cache       = alloc_shared(e->dev, (size_t)e->max_ctx * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 2);
                        e->buf_mtp_eh_f16    = alloc_shared(e->dev, 64 * Q4_HC_COUNT * (2 * Q4_HIDDEN) * 2);
                        e->buf_mtp_h_batch   = alloc_shared(e->dev, 64 * Q4_HC_DIM * 4);
                        e->buf_mtp_emb_batch = alloc_shared(e->dev, 64 * Q4_HIDDEN * 4);
                        e->has_mtp = 1;
                    }
                }
            }
        }

        if (!stage) printf("[engine] Loaded %u tensors (%lu zero-copy chunks + FP16 routers, %.2f GB core file) | Engram: %.2f GB NVMe F_NOCACHE | MTP: %s\n",
               hdr->n_tensors, (unsigned long)[e->weight_chunks count],
               (double)e->core_size / 1e9,
               (double)(e->engram.engram_hdr.n_rows * e->engram.engram_hdr.row_bytes) / 1e9,
               e->has_mtp ? "Qwen4 blk.40 READY" : "off");
        return e;
    }
}

q4_engine_t *q4_engine_create(const char *model_dir, const char *metal_src_path, int max_ctx) {
    return load_engine(model_dir, metal_src_path, max_ctx, nullptr);
}

q4_engine_t *q4_engine_create_cached(const char *model_dir, const char *metal_src_path,
                                      int max_ctx, int slots) {
    if (slots < 8 || slots > Q4_NUM_EXPERTS) return nullptr;
    return load_engine(model_dir, metal_src_path, max_ctx, nullptr, slots);
}

void q4_engine_cache_stats(q4_engine_t *e, uint64_t *loads, uint64_t *requests, double *ms) {
    *loads = e->cache_loads;
    *requests = e->cache_requests;
    *ms = e->cache_io_ms;
}

void q4_engine_destroy(q4_engine_t *e) {
    if (!e) return;
    @autoreleasepool {
        engram_close(&e->engram);
        delete[] e->cached;
        e->weight_chunks = nil;
        e->mtp_buf = nil;
        if (e->mtp_mmap && e->mtp_mmap != MAP_FAILED) munmap(e->mtp_mmap, e->mtp_size);
        if (e->mtp_fd >= 0) close(e->mtp_fd);
        if (e->core_mmap && e->core_mmap != MAP_FAILED) {
            munmap(e->core_mmap, e->core_size);
        }
        if (e->core_fd >= 0) close(e->core_fd);
        delete e;
    }
}

void q4_engine_reset(q4_engine_t *e) {
    e->pending_conv = e->pending_delta = 0;
    e->vocab_blocks.clear();
    e->copy_inputs.clear();
    e->copy_end = 0;
    e->mtp_pend_cnt = 0;
    e->mtp_pend_start = 0;
    memset(e->buf_ple_conv_st.contents, 0, e->buf_ple_conv_st.length);
    for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
        if (q4_is_gdn_layer(il)) {
            memset(e->gdn_conv_states[il].contents, 0, e->gdn_conv_states[il].length);
            memset(e->gdn_ssm_states[il].contents,  0, e->gdn_ssm_states[il].length);
        }
    }
}

struct q4_state_snapshot {
    int n_tokens;
    int pending_conv;
    int pending_delta;
    std::vector<int> vocab_blocks;
    std::vector<uint8_t> ple_conv_st;
    std::vector<std::vector<uint8_t>> gdn_conv;
    std::vector<std::vector<uint8_t>> gdn_ssm;
    std::vector<std::vector<uint8_t>> qsa_k;
    std::vector<std::vector<uint8_t>> qsa_v;
    std::vector<std::vector<uint8_t>> qsa_idx_raw;
    std::vector<std::vector<uint8_t>> qsa_idx_pool;
    int has_mtp;
    std::vector<uint8_t> mtp_k;
    std::vector<uint8_t> mtp_v;
    std::vector<uint8_t> mtp_h_last;
    int mtp_pend_cnt;
    uint32_t mtp_pend_start;
    std::vector<uint8_t> mtp_pend_emb;
    std::vector<uint8_t> mtp_pend_h;
};

q4_state_snapshot_t *q4_engine_save_state(q4_engine_t *e, int n_tokens) {
    if (!e || n_tokens < 0 || n_tokens > e->max_ctx) return nullptr;
    auto *s = new q4_state_snapshot_t();
    s->n_tokens      = n_tokens;
    s->pending_conv  = e->pending_conv;
    s->pending_delta = e->pending_delta;
    s->vocab_blocks  = e->vocab_blocks;

    auto copy_buf = [](id<MTLBuffer> b, size_t nbytes, std::vector<uint8_t> &dst) {
        if (!b || nbytes == 0) return;
        if (nbytes > b.length) nbytes = b.length;
        dst.resize(nbytes);
        memcpy(dst.data(), b.contents, nbytes);
    };

    copy_buf(e->buf_ple_conv_st, e->buf_ple_conv_st.length, s->ple_conv_st);
    s->gdn_conv.resize(Q4_NUM_LAYERS);
    s->gdn_ssm.resize(Q4_NUM_LAYERS);
    s->qsa_k.resize(Q4_NUM_LAYERS);
    s->qsa_v.resize(Q4_NUM_LAYERS);
    s->qsa_idx_raw.resize(Q4_NUM_LAYERS);
    s->qsa_idx_pool.resize(Q4_NUM_LAYERS);

    size_t kv_bytes   = (size_t)n_tokens * Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * 2;
    size_t idx_bytes  = (size_t)n_tokens * Q4_QSA_IDX_HEAD_DIM * 2;
    size_t pool_bytes = (size_t)((n_tokens + 3) / 4 + 1) * Q4_QSA_IDX_HEAD_DIM * 2;

    for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
        if (q4_is_gdn_layer(il)) {
            copy_buf(e->gdn_conv_states[il], e->gdn_conv_states[il].length, s->gdn_conv[il]);
            copy_buf(e->gdn_ssm_states[il],  e->gdn_ssm_states[il].length,  s->gdn_ssm[il]);
        } else {
            copy_buf(e->qsa_k_cache[il],    kv_bytes,   s->qsa_k[il]);
            copy_buf(e->qsa_v_cache[il],    kv_bytes,   s->qsa_v[il]);
            copy_buf(e->qsa_idx_k_raw[il],  idx_bytes,  s->qsa_idx_raw[il]);
            copy_buf(e->qsa_idx_k_pool[il], pool_bytes, s->qsa_idx_pool[il]);
        }
    }

    s->has_mtp        = e->has_mtp;
    s->mtp_pend_cnt   = e->mtp_pend_cnt;
    s->mtp_pend_start = e->mtp_pend_start;
    if (e->has_mtp) {
        copy_buf(e->mtp_k_cache,    kv_bytes, s->mtp_k);
        copy_buf(e->mtp_v_cache,    kv_bytes, s->mtp_v);
        copy_buf(e->buf_mtp_h_last, e->buf_mtp_h_last.length, s->mtp_h_last);
        if (e->mtp_pend_cnt > 0) {
            copy_buf(e->buf_mtp_emb_batch, (size_t)e->mtp_pend_cnt * Q4_HIDDEN * 4, s->mtp_pend_emb);
            copy_buf(e->buf_mtp_h_batch,   (size_t)e->mtp_pend_cnt * Q4_HC_DIM * 4, s->mtp_pend_h);
        }
    }
    return s;
}

int q4_engine_load_state(q4_engine_t *e, const q4_state_snapshot_t *s) {
    if (!e || !s || s->n_tokens < 0 || s->n_tokens > e->max_ctx) return -1;
    e->pending_conv  = s->pending_conv;
    e->pending_delta = s->pending_delta;
    e->vocab_blocks  = s->vocab_blocks;
    e->copy_inputs.clear();
    e->copy_end = 0;

    auto restore_buf = [](id<MTLBuffer> b, const std::vector<uint8_t> &src) {
        if (!b || src.empty()) return;
        size_t n = (src.size() <= b.length) ? src.size() : b.length;
        memcpy(b.contents, src.data(), n);
    };

    restore_buf(e->buf_ple_conv_st, s->ple_conv_st);
    for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
        if (q4_is_gdn_layer(il)) {
            restore_buf(e->gdn_conv_states[il], s->gdn_conv[il]);
            restore_buf(e->gdn_ssm_states[il],  s->gdn_ssm[il]);
        } else {
            restore_buf(e->qsa_k_cache[il],    s->qsa_k[il]);
            restore_buf(e->qsa_v_cache[il],    s->qsa_v[il]);
            restore_buf(e->qsa_idx_k_raw[il],  s->qsa_idx_raw[il]);
            restore_buf(e->qsa_idx_k_pool[il], s->qsa_idx_pool[il]);
        }
    }
    e->mtp_pend_cnt   = s->mtp_pend_cnt;
    e->mtp_pend_start = s->mtp_pend_start;
    if (e->has_mtp && s->has_mtp) {
        restore_buf(e->mtp_k_cache,      s->mtp_k);
        restore_buf(e->mtp_v_cache,      s->mtp_v);
        restore_buf(e->buf_mtp_h_last,   s->mtp_h_last);
        restore_buf(e->buf_mtp_emb_batch, s->mtp_pend_emb);
        restore_buf(e->buf_mtp_h_batch,   s->mtp_pend_h);
    }
    return 0;
}

void q4_engine_free_state(q4_state_snapshot_t *s) {
    delete s;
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

// Layer bindings also retain the shared arena. Drop every such reference
// after the last submission has completed before resizing or retiring it.
static void release_expert_overflow(q4_engine_t *e) {
    if (!e->overflow) return;
    for (auto &layer : e->layers) {
        for (auto part : {&layer.ffn_gate_exps, &layer.ffn_up_exps, &layer.ffn_down_exps})
            if (part->buf == e->overflow) part->buf = nil;
    }
    e->overflow = nil;
}

// Wait for routing before touching shared weights. On return the caller
// continues encoding the same layer in a new command buffer. The next
// routing fence also protects the temporary overflow arena from reuse.
static void bind_cached_experts(q4_engine_t *e, int il, id<MTLCommandBuffer> __strong &cb,
                                id<MTLComputeCommandEncoder> __strong &enc, id<MTLBuffer> ids,
                                size_t offset, uint32_t rows) {
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU routing failed: %s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
    auto &cache = e->cached[il];
    int capacity = e->cache_slots;
    if (!cache.weights) cache.weights = alloc_shared(e->dev, 3 * capacity * expert_bytes);
    auto selected = (uint32_t *)((uint8_t *)ids.contents + offset);
    ExpertPlan plan;
    if (!cache.map.prepare(selected, rows * Q4_NUM_EXPERTS_PER_TOK, capacity, plan)) {
        fprintf(stderr, "Invalid expert index at layer %d\n", il);
        exit(1);
    }
    bool large = plan.unique > capacity;
    int stride = capacity;
    if (large) {
        // Small verification batches select at most eight experts per row.
        // Round up to amortize allocation when draft lengths fluctuate.
        stride = 16;
        while (stride < plan.unique) stride *= 2;
        size_t bytes = 3 * stride * expert_bytes;
        if (e->overflow.length < bytes) {
            release_expert_overflow(e);
            e->overflow = alloc_shared(e->dev, bytes);
        }
    }
    auto pool = (uint8_t *)cache.weights.contents;
    auto temp = (uint8_t *)e->overflow.contents;
    e->cache_requests += plan.unique;
    e->cache_loads += plan.loads;
    if (plan.loads) {
        double start = eng_now_ms();
        auto work = &plan;
        auto offsets = cache.offset;
        dispatch_apply(3 * plan.loads, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t index) {
            int id = work->load[index / 3], part = index % 3;
            int slot = work->slot[id];
            uint8_t *dst = slot < capacity ? pool + (part * capacity + slot) * expert_bytes
                                           : temp + (part * stride + slot) * expert_bytes;
            off_t pos = offsets[part] + id * expert_bytes;
            size_t done = 0;
            while (done < expert_bytes) {
                ssize_t n = pread(e->core_fd, dst + done, expert_bytes - done, pos + done);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    fprintf(stderr, "Failed reading layer %d expert %d at offset %lld\n", il, id, pos);
                    exit(1);
                }
                done += n;
            }
        });
        e->cache_io_ms += eng_now_ms() - start;
    }
    // For an oversized batch all persistent slots are pinned. Combine
    // them with the extra rows in the same order as the remapped IDs.
    auto &layer = e->layers[il];
    TensorRef *parts[] = {&layer.ffn_gate_exps, &layer.ffn_up_exps, &layer.ffn_down_exps};
    for (int j = 0; j < 3; ++j) {
        if (large) memcpy(temp + j * stride * expert_bytes,
                          pool + j * capacity * expert_bytes, capacity * expert_bytes);
        parts[j]->buf = large ? e->overflow : cache.weights;
        parts[j]->offset = j * stride * expert_bytes;
    }
    cb = [e->queue commandBuffer];
    enc = [cb computeCommandEncoder];
}

static void encode_layer_body(q4_engine_t *e, id<MTLComputeCommandEncoder> __strong &enc, int il, int pos,
                              bool attn_xn_ready = false, const TensorRef *next_norm_after_ffn = NULL,
                               id<MTLCommandBuffer> __strong *command = nullptr) {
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

    if (e->cached) bind_cached_experts(e, il, *command, enc, e->buf_top_ids, 0, 1);
    [enc setComputePipelineState:(L.ffn_gate_exps.dtype == M5_DTYPE_Q4_0) ? e->pso_moe_gu_q4 : e->pso_moe_gate_up];
    [enc setBuffer:e->buf_cur             offset:0 atIndex:0];
    [enc setBuffer:L.ffn_gate_exps.buf    offset:L.ffn_gate_exps.offset  atIndex:1];
    [enc setBuffer:L.ffn_up_exps.buf      offset:L.ffn_up_exps.offset    atIndex:2];
    [enc setBuffer:L.ffn_gate_shexp.buf   offset:L.ffn_gate_shexp.offset atIndex:3];
    [enc setBuffer:L.ffn_up_shexp.buf     offset:L.ffn_up_shexp.offset   atIndex:4];
    [enc setBuffer:e->buf_top_ids         offset:0 atIndex:5];
    [enc setBuffer:e->buf_moe_inter       offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 4, Q4_NUM_EXPERTS_PER_TOK + 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:(L.ffn_down_exps.dtype == M5_DTYPE_Q4_0) ? e->pso_moe_dn_q4 : e->pso_moe_down];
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

        flush_recurrent(e);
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
        encode_layer_body(e, enc0, 0, pos, false, NULL, &cb0);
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
            encode_layer_body(e, enc1, il, pos, attn_ready, next_norm, &cb1);
        }

        if (compute_logits) {
            encode_hc_mix(e, enc1, e->output_hc_norm, e->output_hc_down, e->output_hc_up, false, true);
            encode_gemv(e, enc1, e->output_w, e->buf_cur, 0, e->buf_logits, 0, Q4_HIDDEN, Q4_VOCAB_SIZE, 1.0f);
            encode_gpu_argmax(e, enc1);
        }

        [enc1 endEncoding];
        // Save trunk hidden state res_hc for optional MTP drafting
        {
            id<MTLBlitCommandEncoder> blit = [cb1 blitCommandEncoder];
            [blit copyFromBuffer:e->buf_res_hc sourceOffset:0 toBuffer:e->buf_mtp_h_last destinationOffset:0 size:Q4_HC_DIM * 4];
            [blit endEncoding];
        }
        [cb1 commit];
        [cb1 waitUntilCompleted];

        return compute_logits ? (const float *)e->buf_logits.contents : NULL;
    }
}

void q4_engine_warmup_pages(q4_engine_t *e) {
    if (e && !e->cached && e->core_mmap && e->core_size > 0) {
        madvise(e->core_mmap, e->core_size, MADV_WILLNEED);
    }
    if (e && e->mtp_mmap && e->mtp_size > 0) {
        madvise(e->mtp_mmap, e->mtp_size, MADV_WILLNEED);
    }
}

static void encode_hc_mix_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                const TensorRef &w_norm, const TensorRef &w_down_inj, const TensorRef &w_up,
                                uint32_t B, bool skip_norm = false, bool has_inject = true) {
    const uint32_t stride_lo = has_inject ? (Q4_HC_LOWRANK + Q4_HC_COUNT) : Q4_HC_LOWRANK;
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

static void encode_layer_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> __strong &enc,
                               int il, uint32_t start_pos, uint32_t B,
                               bool attn_xn_ready = false, const TensorRef *next_norm_after_ffn = NULL,
                               bool verify_mode = false,
                               id<MTLCommandBuffer> __strong *command = nullptr) {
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

        if (verify_mode) {
            [enc setComputePipelineState:(e->verify_forked ? e->pso_ple_conv_verify_fork : e->pso_ple_conv_verify)];
            [enc setBuffer:e->b_ple_normed     offset:0 atIndex:0];
            [enc setBuffer:e->b_ple_gated      offset:0 atIndex:1];
            [enc setBuffer:L.ple_conv1d.buf    offset:L.ple_conv1d.offset atIndex:2];
            [enc setBuffer:e->buf_ple_conv_st  offset:0 atIndex:3];
            [enc setBuffer:e->buf_ple_conv_alt offset:0 atIndex:4];
            [enc setBuffer:e->b_res_hc         offset:0 atIndex:5];
            [enc setBytes:&B length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:e->pso_ple_conv_add_b];
            [enc setBuffer:e->b_ple_normed    offset:0 atIndex:0];
            [enc setBuffer:e->b_ple_gated     offset:0 atIndex:1];
            [enc setBuffer:L.ple_conv1d.buf   offset:L.ple_conv1d.offset atIndex:2];
            [enc setBuffer:e->buf_ple_conv_st offset:0 atIndex:3];
            [enc setBuffer:e->b_res_hc        offset:0 atIndex:4];
            [enc setBytes:&B length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // 1. Attention HC mix (skips norm if fused with previous layer's FFN combine!)
    encode_hc_mix_batch(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B, attn_xn_ready);

    // 2. Token Mixer (Gated DeltaNet or QSA) — mixed hidden is already FP16 in b_f16_tmp!
    if (q4_is_gdn_layer(il)) {
        id<MTLBuffer> ba_dst   = verify_mode ? e->v_gdn_ba[il]       : e->b_ba;
        id<MTLBuffer> qkvc_dst = verify_mode ? e->v_gdn_qkv_conv[il] : e->b_qkv_conv;

        encode_gemm_nax(e, enc, L.attn_qkv_gate,  e->b_cur, Q4_HIDDEN, e->b_qkvz, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM,
                        B, Q4_HIDDEN, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, 1.0f, true);
        encode_gemm_nax(e, enc, L.ssm_beta_alpha, e->b_cur, Q4_HIDDEN, ba_dst, Q4_GDN_V_HEADS * 2,
                        B, Q4_HIDDEN, Q4_GDN_V_HEADS * 2, 1.0f, true);

        if (verify_mode) {
            [enc setComputePipelineState:(e->verify_forked ? e->pso_gdn_conv_verify_fork : e->pso_gdn_conv_verify)];
            [enc setBuffer:e->b_qkvz             offset:0 atIndex:0];
            [enc setBuffer:L.ssm_conv1d.buf      offset:L.ssm_conv1d.offset atIndex:1];
            [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:2];
            [enc setBuffer:e->gdn_conv_alt[il]    offset:0 atIndex:3];
            [enc setBuffer:qkvc_dst              offset:0 atIndex:4];
            [enc setBuffer:e->v_gdn_raw_qkv[il]  offset:0 atIndex:5];
            [enc setBytes:&B length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t write_out = 1u;
            [enc setComputePipelineState:(e->verify_forked ? e->pso_gdn_delta_verify_fork : e->pso_gdn_delta_verify)];
            [enc setBuffer:qkvc_dst               offset:0 atIndex:0];
            [enc setBuffer:ba_dst                 offset:0 atIndex:1];
            [enc setBuffer:L.ssm_dt.buf           offset:L.ssm_dt.offset   atIndex:2];
            [enc setBuffer:L.ssm_a.buf            offset:L.ssm_a.offset    atIndex:3];
            [enc setBuffer:e->gdn_ssm_states[il]  offset:0 atIndex:4];
            [enc setBuffer:e->gdn_ssm_alt[il]     offset:0 atIndex:5];
            [enc setBuffer:e->b_gdn_out           offset:0 atIndex:6];
            [enc setBytes:&B         length:4 atIndex:7];
            [enc setBytes:&write_out length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setComputePipelineState:e->pso_gdn_conv_b];
            [enc setBuffer:e->b_qkvz             offset:0 atIndex:0];
            [enc setBuffer:L.ssm_conv1d.buf      offset:L.ssm_conv1d.offset atIndex:1];
            [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:2];
            [enc setBuffer:qkvc_dst              offset:0 atIndex:3];
            [enc setBytes:&B length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:e->pso_gdn_delta_b];
            [enc setBuffer:qkvc_dst              offset:0 atIndex:0];
            [enc setBuffer:ba_dst                offset:0 atIndex:1];
            [enc setBuffer:L.ssm_dt.buf          offset:L.ssm_dt.offset   atIndex:2];
            [enc setBuffer:L.ssm_a.buf           offset:L.ssm_a.offset    atIndex:3];
            [enc setBuffer:e->gdn_ssm_states[il] offset:0 atIndex:4];
            [enc setBuffer:e->b_gdn_out          offset:0 atIndex:5];
            [enc setBytes:&B length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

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

        [enc setComputePipelineState:(e->verify_forked ? e->pso_qsa_idx_k_b_fork : e->pso_qsa_idx_k_b)];
        [enc setBuffer:e->b_idx_k_raw        offset:0 atIndex:0];
        [enc setBuffer:L.idx_k_norm.buf      offset:L.idx_k_norm.offset atIndex:1];
        [enc setBuffer:e->qsa_idx_k_raw[il]  offset:0 atIndex:2];
        [enc setBuffer:e->qsa_idx_k_pool[il] offset:0 atIndex:3];
        [enc setBytes:&start_pos length:4 atIndex:4];
        [enc setBytes:&B         length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(e->verify_forked ? e->pso_qsa_norm_rope_b_fork : e->pso_qsa_norm_rope_b)];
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

        [enc setComputePipelineState:(e->verify_forked ? e->pso_qsa_attn_b_fork : e->pso_qsa_attn_b)];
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

    // M5 NAX Router GEMM: b_router_logits[B, 256] = b_f16_tmp[B, 2048] * ffn_gate_inp^T
    {
        uint32_t rN = Q4_NUM_EXPERTS, rK = Q4_HIDDEN;
        bool use_m16 = (B <= 16);
        uint32_t tile_m = use_m16 ? 16u : 32u;
        [enc setComputePipelineState:(use_m16 ? e->pso_gemm_f16_nax_m16 : e->pso_gemm_f16_nax)];
        [enc setBuffer:L.ffn_gate_inp.buf offset:L.ffn_gate_inp.offset atIndex:0];
        [enc setBuffer:e->b_f16_tmp       offset:0 atIndex:1];
        [enc setBuffer:e->b_router_logits offset:0 atIndex:2];
        [enc setBytes:&B  length:4 atIndex:3];
        [enc setBytes:&rN length:4 atIndex:4];
        [enc setBytes:&rK length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((rN + 31) / 32, (B + tile_m - 1) / tile_m, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:e->pso_moe_router_b];
    [enc setBuffer:e->b_router_logits       offset:0 atIndex:0];
    [enc setBuffer:e->b_f16_tmp             offset:0 atIndex:1];
    [enc setBuffer:L.ffn_gate_inp_shexp.buf offset:L.ffn_gate_inp_shexp.offset atIndex:2];
    [enc setBuffer:e->b_top_ids             offset:0 atIndex:3];
    [enc setBuffer:e->b_top_w               offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (e->cached) bind_cached_experts(e, il, *command, enc, e->b_top_ids, 0, B);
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

// ============================================================================
// Native Qwen4 MTP (blk.40) Forward Helpers (1-Token Draft & Batched KV Fill)
// ============================================================================

// Run 1-token QSA + MoE body for blk.40 (reuses exact single-token decode kernels!)
static void encode_mtp_qsa_moe_1(q4_engine_t *e, id<MTLComputeCommandEncoder> enc, int mtp_pos) {
    const LayerWeights &L = e->mtp_layer;
    uint32_t u_pos = (uint32_t)mtp_pos;
    uint32_t n_ctx = (uint32_t)(mtp_pos + 1);
    uint32_t use_sp = 0; // exact full attention (MTP KV is 1 layer)

    // 1. Attention HC mix
    encode_hc_mix(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true, false);

    // 2. QSA Attention on blk.40's dedicated KV cache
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
    [enc setBuffer:e->mtp_k_cache      offset:0 atIndex:7];
    [enc setBuffer:e->mtp_v_cache      offset:0 atIndex:8];
    [enc setBytes:&u_pos length:4 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS + Q4_QSA_KV_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:e->pso_qsa_attn];
    [enc setBuffer:e->buf_q_cur        offset:0 atIndex:0];
    [enc setBuffer:e->buf_q_gate       offset:0 atIndex:1];
    [enc setBuffer:e->mtp_k_cache      offset:0 atIndex:2];
    [enc setBuffer:e->mtp_v_cache      offset:0 atIndex:3];
    [enc setBuffer:e->buf_sel_blocks   offset:0 atIndex:4];
    [enc setBuffer:e->buf_attn_out     offset:0 atIndex:5];
    [enc setBytes:&n_ctx  length:4 atIndex:6];
    [enc setBytes:&use_sp length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    encode_gemv(e, enc, L.attn_output, e->buf_attn_out, 0, e->buf_block_out, 0,
                Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, Q4_HIDDEN, 1.0f);

    // 3+4. Fused Attention HC combine + FFN HC norm + FFN HC mix
    encode_hc_combine_and_norm(e, enc, L.hc_ffn_norm);
    encode_hc_mix(e, enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true, true);

    // 5. MoE FFN (blk.40 routed Q2_G128 + shared Q4_0)
    [enc setComputePipelineState:e->pso_moe_router_mm];
    [enc setBuffer:e->buf_cur               offset:0 atIndex:0];
    [enc setBuffer:L.ffn_gate_inp.buf       offset:L.ffn_gate_inp.offset       atIndex:1];
    [enc setBuffer:L.ffn_gate_inp_shexp.buf offset:L.ffn_gate_inp_shexp.offset atIndex:2];
    [enc setBuffer:e->buf_router_logits     offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->pso_moe_router_sel];
    [enc setBuffer:e->buf_router_logits offset:0 atIndex:0];
    [enc setBuffer:e->buf_top_ids       offset:0 atIndex:1];
    [enc setBuffer:e->buf_top_w         offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:(L.ffn_gate_exps.dtype == M5_DTYPE_Q4_0) ? e->pso_moe_gu_q4 : e->pso_moe_gate_up];
    [enc setBuffer:e->buf_cur             offset:0 atIndex:0];
    [enc setBuffer:L.ffn_gate_exps.buf    offset:L.ffn_gate_exps.offset  atIndex:1];
    [enc setBuffer:L.ffn_up_exps.buf      offset:L.ffn_up_exps.offset    atIndex:2];
    [enc setBuffer:L.ffn_gate_shexp.buf   offset:L.ffn_gate_shexp.offset atIndex:3];
    [enc setBuffer:L.ffn_up_shexp.buf     offset:L.ffn_up_shexp.offset   atIndex:4];
    [enc setBuffer:e->buf_top_ids         offset:0 atIndex:5];
    [enc setBuffer:e->buf_moe_inter       offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 4, Q4_NUM_EXPERTS_PER_TOK + 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:(L.ffn_down_exps.dtype == M5_DTYPE_Q4_0) ? e->pso_moe_dn_q4 : e->pso_moe_down];
    [enc setBuffer:e->buf_moe_inter       offset:0 atIndex:0];
    [enc setBuffer:L.ffn_down_exps.buf    offset:L.ffn_down_exps.offset  atIndex:1];
    [enc setBuffer:L.ffn_down_shexp.buf   offset:L.ffn_down_shexp.offset atIndex:2];
    [enc setBuffer:e->buf_top_ids         offset:0 atIndex:3];
    [enc setBuffer:e->buf_top_w           offset:0 atIndex:4];
    [enc setBuffer:e->buf_block_out       offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 6. Fused FFN HC combine + MTP head RMSNorm (writes updated res_hc[8192] = h_next AND buf_xn!)
    encode_hc_combine_and_norm(e, enc, e->mtp_hc_head_norm);
}

// Forward declaration for zero-SRAM small-batch helpers
static inline void encode_gemv_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                     const TensorRef &W, id<MTLBuffer> X, uint32_t in_stride,
                                     id<MTLBuffer> Y, uint32_t out_stride,
                                     uint32_t B, uint32_t K, uint32_t N, float scale);
static void encode_hc_mix_verify_fast(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                      const TensorRef &w_norm, const TensorRef &w_down_inj, const TensorRef &w_up,
                                      uint32_t B, bool skip_norm, bool has_inject);

static inline void encode_gemv_q8_wk_h(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                       const TensorRef &W, id<MTLBuffer> X_f16, uint32_t in_stride,
                                       id<MTLBuffer> Y, uint32_t out_stride,
                                       uint32_t B, uint32_t K, uint32_t N, float scale, NSUInteger y_offset = 0) {
    [enc setComputePipelineState:e->pso_gemv_q8_wk_h[B]];
    [enc setBuffer:W.buf offset:W.offset atIndex:0];
    [enc setBuffer:X_f16 offset:0        atIndex:1];
    [enc setBuffer:Y     offset:y_offset        atIndex:2];
    [enc setBytes:&K          length:4 atIndex:3];
    [enc setBytes:&N          length:4 atIndex:4];
    [enc setBytes:&scale      length:4 atIndex:5];
    [enc setBytes:&in_stride  length:4 atIndex:6];
    [enc setBytes:&out_stride length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((N + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Encode batched MTP (blk.40) KV Cache Fill into an existing compute encoder (NO attn_q, NO MoE, NO LM head!).
static void encode_mtp_kv_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc, uint32_t B, uint32_t mtp_start_pos) {
    if (!e->has_mtp || B == 0) return;
    const LayerWeights &L = e->mtp_layer;

    // 1. RMSNorm(e) & RMSNorm(h) -> buf_mtp_eh_f16[B*4, 4096] -> eh_proj -> b_res_hc[B, 8192]
    [enc setComputePipelineState:e->pso_mtp_eh_concat];
    [enc setBuffer:e->buf_mtp_emb_batch offset:0 atIndex:0];
    [enc setBuffer:e->buf_mtp_h_batch   offset:0 atIndex:1];
    [enc setBuffer:e->mtp_enorm.buf     offset:e->mtp_enorm.offset atIndex:2];
    [enc setBuffer:e->mtp_hnorm.buf     offset:e->mtp_hnorm.offset atIndex:3];
    [enc setBuffer:e->buf_mtp_eh_f16    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (B <= 3 && e->mtp_eh_proj.dtype == M5_DTYPE_Q8_0) {
        encode_gemv_q8_wk_h(e, enc, e->mtp_eh_proj, e->buf_mtp_eh_f16, 2 * Q4_HIDDEN,
                            e->b_res_hc, Q4_HIDDEN, B * Q4_HC_COUNT, 2 * Q4_HIDDEN, Q4_HIDDEN, 1.0f);
    } else {
        encode_gemm_nax_f16(e, enc, e->mtp_eh_proj, e->buf_mtp_eh_f16, 2 * Q4_HIDDEN,
                            e->b_res_hc, Q4_HIDDEN, B * Q4_HC_COUNT, 2 * Q4_HIDDEN, Q4_HIDDEN, 1.0f);
    }

    // 2. Attention HC mix -> QSA K & V ONLY (skips 9.4 MB attn_q + avoids NAX m16 for B <= 12!)
    if (B >= 2 && B <= 12) {
        encode_hc_mix_verify_fast(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B, false, true);
        encode_gemv_q8_wk_h(e, enc, L.attn_k, e->b_f16_tmp, Q4_HIDDEN, e->b_k_in, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,
                            B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
        encode_gemv_q8_wk_h(e, enc, L.attn_v, e->b_f16_tmp, Q4_HIDDEN, e->b_v_in, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,
                            B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
    } else {
        encode_hc_mix_batch(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B, false, true);
        if (B == 1) {
            encode_gemv(e, enc, L.attn_k, e->b_cur, 0, e->b_k_in, 0, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
            encode_gemv(e, enc, L.attn_v, e->b_cur, 0, e->b_v_in, 0, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
        } else {
            encode_gemm_nax(e, enc, L.attn_k, e->b_cur, Q4_HIDDEN, e->b_k_in, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,
                            B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f, true);
            encode_gemm_nax(e, enc, L.attn_v, e->b_cur, Q4_HIDDEN, e->b_v_in, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,
                            B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f, true);
        }
    }

    [enc setComputePipelineState:e->pso_qsa_norm_rope_b];
    [enc setBuffer:e->b_q_full        offset:0 atIndex:0];
    [enc setBuffer:e->b_k_in          offset:0 atIndex:1];
    [enc setBuffer:e->b_v_in          offset:0 atIndex:2];
    [enc setBuffer:L.attn_q_norm.buf  offset:L.attn_q_norm.offset atIndex:3];
    [enc setBuffer:L.attn_k_norm.buf  offset:L.attn_k_norm.offset atIndex:4];
    [enc setBuffer:e->b_q_cur         offset:0 atIndex:5];
    [enc setBuffer:e->b_q_gate        offset:0 atIndex:6];
    [enc setBuffer:e->mtp_k_cache     offset:0 atIndex:7];
    [enc setBuffer:e->mtp_v_cache     offset:0 atIndex:8];
    [enc setBytes:&mtp_start_pos length:4 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS + Q4_QSA_KV_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void run_mtp_kv_batch(q4_engine_t *e, uint32_t B, uint32_t mtp_start_pos) {
    if (!e->has_mtp || B == 0) return;
    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_mtp_kv_batch(e, enc, B, mtp_start_pos);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void queue_mtp_kv_pair(q4_engine_t *e, const float *emb_2048, const float *h_8192, uint32_t mtp_pos) {
    if (!e->has_mtp) return;
    if (e->mtp_pend_cnt > 0 && (e->mtp_pend_start + e->mtp_pend_cnt != mtp_pos || e->mtp_pend_cnt >= 64)) {
        run_mtp_kv_batch(e, e->mtp_pend_cnt, e->mtp_pend_start);
        e->mtp_pend_cnt = 0;
    }
    if (e->mtp_pend_cnt == 0) e->mtp_pend_start = mtp_pos;
    float *emb_dst = (float *)e->buf_mtp_emb_batch.contents + (size_t)e->mtp_pend_cnt * Q4_HIDDEN;
    float *h_dst   = (float *)e->buf_mtp_h_batch.contents   + (size_t)e->mtp_pend_cnt * Q4_HC_DIM;
    memcpy(emb_dst, emb_2048, Q4_HIDDEN * 4);
    memcpy(h_dst,   h_8192,   Q4_HC_DIM * 4);
    e->mtp_pend_cnt++;
}

static bool use_mtp_shortlist(const q4_engine_t *e, uint32_t rows) {
    return e->mtp_screen && e->output_w.dtype == M5_DTYPE_Q4_0 &&
           rows >= 8192 && rows % 128 == 0;
}

// Only the proposal distribution uses this two-pass projection. Each SIMD
// group selects four of 32 rows and the full target still checks every draft.
static void encode_mtp_shortlist(q4_engine_t *e, id<MTLComputeCommandEncoder> enc, uint32_t rows) {
    [enc setComputePipelineState:e->pso_mtp_screen];
    [enc setBuffer:e->output_w.buf offset:e->output_w.offset atIndex:0];
    [enc setBuffer:e->buf_cur offset:0 atIndex:1];
    [enc setBuffer:e->buf_logits offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(rows / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->pso_mtp_pick];
    [enc setBuffer:e->buf_logits offset:0 atIndex:0];
    [enc setBuffer:e->mtp_candidates offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(rows / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->pso_mtp_rerank];
    [enc setBuffer:e->output_w.buf offset:e->output_w.offset atIndex:0];
    [enc setBuffer:e->buf_cur offset:0 atIndex:1];
    [enc setBuffer:e->buf_logits offset:0 atIndex:2];
    [enc setBuffer:e->mtp_candidates offset:0 atIndex:3];
    // The first 512 rows include punctuation, whitespace and individual
    // characters. Keep them all to avoid crowding them out in code.
    constexpr uint32_t prefix = 512;
    [enc setBytes:&prefix length:sizeof(prefix) atIndex:4];
    uint32_t candidates = prefix + (rows - prefix) / 8;
    [enc dispatchThreadgroups:MTLSizeMake(candidates / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// The first draft consumes the last verified hidden state. Subsequent
// drafts read the previous projection in place. The concat dispatch finishes
// reading it before eh_proj overwrites buf_res_hc in the same serial encoder.
// Batched KV updates use a separate buffer (b_res_hc).
static int32_t run_mtp_draft_step(q4_engine_t *e, int32_t tok, int mtp_pos,
                                  id<MTLBuffer> hidden, float *out_margin,
                                  float *emb_out_2048 = NULL) {
    embed_lookup_row(&e->engram, tok, (float *)e->buf_emb.contents);
    if (emb_out_2048) memcpy(emb_out_2048, e->buf_emb.contents, Q4_HIDDEN * 4);

    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 0. Lazily flush any deferred MTP KV pairs in the EXACT SAME command buffer (zero extra GPU sync!)
    if (e->mtp_pend_cnt > 0) {
        encode_mtp_kv_batch(e, enc, e->mtp_pend_cnt, e->mtp_pend_start);
        e->mtp_pend_cnt = 0;
    }

    // 1. [e_norm ; h_norm_s] -> Zero-SRAM L1-resident Q8_0 eh_proj (M=4) -> buf_res_hc[8192]
    [enc setComputePipelineState:e->pso_mtp_eh_concat];
    [enc setBuffer:e->buf_emb        offset:0 atIndex:0];
    [enc setBuffer:hidden            offset:0 atIndex:1];
    [enc setBuffer:e->mtp_enorm.buf  offset:e->mtp_enorm.offset atIndex:2];
    [enc setBuffer:e->mtp_hnorm.buf  offset:e->mtp_hnorm.offset atIndex:3];
    [enc setBuffer:e->buf_mtp_eh_f16 offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (e->mtp_eh_proj.dtype == M5_DTYPE_Q8_0) {
        encode_gemv_q8_wk_h(e, enc, e->mtp_eh_proj, e->buf_mtp_eh_f16, 2 * Q4_HIDDEN,
                            e->buf_res_hc, Q4_HIDDEN, Q4_HC_COUNT, 2 * Q4_HIDDEN, Q4_HIDDEN, 1.0f);
    } else {
        encode_gemm_nax_f16(e, enc, e->mtp_eh_proj, e->buf_mtp_eh_f16, 2 * Q4_HIDDEN,
                            e->buf_res_hc, Q4_HIDDEN, Q4_HC_COUNT, 2 * Q4_HIDDEN, Q4_HIDDEN, 1.0f);
    }

    // 2. blk.40 QSA + MoE -> updated buf_res_hc[8192] + fused mtp_hc_head RMSNorm in buf_xn!
    encode_mtp_qsa_moe_1(e, enc, mtp_pos);

    // 3. MTP final HC mixer (skip_norm = true since fused above!) -> buf_cur[2048]
    encode_hc_mix(e, enc, e->mtp_hc_head_norm, e->mtp_hc_head_down, e->mtp_hc_head_up, false, true);

    // 4. Draft LM head. Custom sizes that do not fill a group use dense Q4.
    uint32_t dvocab = (e->mtp_draft_vocab > 0 && e->mtp_draft_vocab < Q4_VOCAB_SIZE) ? e->mtp_draft_vocab : Q4_VOCAB_SIZE;
    if (e->mtp_use_q2_lm && e->output_q2_w.buf != nil) {
        uint32_t K = Q4_HIDDEN, N = dvocab;
        float sc = 1.0f;
        [enc setComputePipelineState:e->pso_gemv_q2_wide];
        [enc setBuffer:e->output_q2_w.buf offset:e->output_q2_w.offset atIndex:0];
        [enc setBuffer:e->buf_cur         offset:0 atIndex:1];
        [enc setBuffer:e->buf_logits      offset:0 atIndex:2];
        [enc setBytes:&K  length:4 atIndex:3];
        [enc setBytes:&N  length:4 atIndex:4];
        [enc setBytes:&sc length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (use_mtp_shortlist(e, dvocab)) {
        encode_mtp_shortlist(e, enc, dvocab);
    } else {
        encode_gemv(e, enc, e->output_w, e->buf_cur, 0, e->buf_logits, 0, Q4_HIDDEN, dvocab, 1.0f);
    }

    // 5. GPU argmax + top1-top2 margin over dvocab
    encode_gpu_argmax_batch_n(e, enc, e->buf_logits, 1, dvocab);
    [enc endEncoding];

    [cb commit];
    [cb waitUntilCompleted];

    if (out_margin) *out_margin = ((const float *)e->b_argmax_margin.contents)[0];
    return ((const int32_t *)e->b_argmax_out.contents)[0];
}

// Auto-select fast top-65K Q4_0 MTP draft vocab for English/code, or full 248K when >10% of prompt
// tokens are high-ID multilingual tokens (always 100% lossless since target verifies full 248K!).
static inline void update_mtp_draft_vocab(q4_engine_t *e, const int32_t *tokens, int n) {
    if (e->mtp_vocab_locked) return;
    int hi = 0;
    for (int i = 0; i < n; ++i) {
        if (tokens[i] >= 65536 && tokens[i] < 248000) hi++;
    }
    e->mtp_draft_vocab = (hi * 10 > n) ? Q4_VOCAB_SIZE : 65536u;
}

// Optional approximation for short greedy verify batches. Preserve the
// control-token range, including both ways of terminating a response.
constexpr int fast_prefix = 131072;
constexpr int control_start = Q4_VOCAB_SIZE - 512;
constexpr int vocab_block_size = 256;
constexpr int max_vocab_blocks = 8;
static_assert(Q4_EOS_TOKEN_ID >= control_start && Q4_PAD_TOKEN_ID >= control_start);
static_assert(control_start % vocab_block_size == 0 && fast_prefix % vocab_block_size == 0);

static void include_prompt_blocks(q4_engine_t *e, const int32_t *ids, int n) {
    auto &blocks = e->vocab_blocks;
    for (int i = 0; i < n && blocks.size() <= max_vocab_blocks; ++i) {
        if (ids[i] < fast_prefix || ids[i] >= control_start) continue;
        int base = ids[i] / vocab_block_size * vocab_block_size;
        auto pos = std::lower_bound(blocks.begin(), blocks.end(), base);
        if (pos == blocks.end() || *pos != base) blocks.insert(pos, base);
    }
}

static bool can_shorten_vocab(const q4_engine_t *e, const int32_t *ids, int n) {
    const auto &blocks = e->vocab_blocks;
    if (blocks.size() > max_vocab_blocks) return false;
    for (int i = 0; i < n; ++i) {
        if (ids[i] < fast_prefix || ids[i] >= control_start) continue;
        int base = ids[i] / vocab_block_size * vocab_block_size;
        if (!std::binary_search(blocks.begin(), blocks.end(), base)) return false;
    }
    return true;
}

void q4_engine_enable_fork_draft(q4_engine_t *e) {
    e->fork_draft = true;
}

void q4_engine_enable_fast_vocab(q4_engine_t *e) {
    e->fast_vocab = true;
}

void q4_engine_set_moe_budget(q4_engine_t *e, int exp_budget, int active_k, float top_p) {
    if (!e) return;
    e->moe_budget = (exp_budget > 0) ? exp_budget : 0;
    e->moe_topk   = (active_k >= 1 && active_k <= Q4_NUM_EXPERTS_PER_TOK) ? active_k : Q4_NUM_EXPERTS_PER_TOK;
    e->moe_topp   = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
}

void q4_engine_set_fsd_gap(q4_engine_t *e, float max_logit_gap) {
    if (!e) return;
    e->fsd_gap = (max_logit_gap > 0.0f) ? max_logit_gap : 0.0f;
}

float q4_engine_get_fsd_gap(const q4_engine_t *e) {
    return e ? e->fsd_gap : 0.0f;
}

void q4_engine_set_fsd_crit(q4_engine_t *e, float crit_margin) {
    if (!e) return;
    e->fsd_crit = (crit_margin > 0.0f) ? crit_margin : 0.0f;
}

void q4_engine_enable_copy(q4_engine_t *e) {
    e->copy_enabled = true;
}

const float *q4_engine_prefill(q4_engine_t *e,
                               const int32_t *tokens, int n_tokens,
                               int start_pos, int32_t prev1, int32_t prev2) {
    flush_recurrent(e);
    if (n_tokens <= 0) return NULL;
    if (start_pos == 0) e->mtp_pend_cnt = 0;
    else if (e->mtp_pend_cnt > 0) {
        run_mtp_kv_batch(e, e->mtp_pend_cnt, e->mtp_pend_start);
        e->mtp_pend_cnt = 0;
    }
    if (e->fast_vocab) include_prompt_blocks(e, tokens, n_tokens);
    update_mtp_draft_vocab(e, tokens, n_tokens);
    // Bound the input cache to 32 MiB for the current prefill only.
    int cached = e->copy_enabled && n_tokens >= 32 ? (n_tokens < 2048 ? n_tokens : 2048) : 0;
    e->copy_inputs.resize((size_t)cached * 2 * Q4_HIDDEN);
    e->copy_start = start_pos;
    e->copy_end = start_pos + n_tokens;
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

            // If multi-chunk prefill and MTP loaded, sync the chunk-boundary pair (b_emb[0], h_prev_chunk)
            if (e->has_mtp && done > 0) {
                memcpy(e->buf_mtp_emb_batch.contents, e->b_emb.contents, Q4_HIDDEN * 4);
                memcpy(e->buf_mtp_h_batch.contents,   e->buf_mtp_h_last.contents, Q4_HC_DIM * 4);
                run_mtp_kv_batch(e, 1, (uint32_t)((int)cur_pos - 1 + e->mtp_pos_offset));
            }

            // 2. Submit Layer 0 on GPU while CPU streams all B x 16 Engram rows from NVMe in parallel!
            id<MTLCommandBuffer> cb0 = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];

            [enc0 setComputePipelineState:e->pso_hc_init_b];
            [enc0 setBuffer:e->b_emb    offset:0 atIndex:0];
            [enc0 setBuffer:e->b_res_hc offset:0 atIndex:1];
            [enc0 dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, (NSUInteger)B, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_layer_batch(e, enc0, 0, cur_pos, (uint32_t)B, false, NULL, false, &cb0);
            [enc0 endEncoding];
            [cb0 commit];

            // Overlap parallel GCD NVMe Engram lookups with Layer 0 GPU execution!
            engram_lookup_batch(&e->engram, tokens + done, B, c_prev1, c_prev2, (float *)e->b_ple_emb.contents);

            if (done < cached) {
                size_t bytes = (size_t)(B < cached - done ? B : cached - done) * Q4_HIDDEN * sizeof(float);
                float *dst = e->copy_inputs.data() + (size_t)done * Q4_HIDDEN;
                memcpy(dst, e->b_emb.contents, bytes);
                memcpy(dst + (size_t)cached * Q4_HIDDEN, e->b_ple_emb.contents, bytes);
            }

            // 3. Layers 1..39 + final logits on last token in ONE GPU command buffer
            id<MTLCommandBuffer> cb1 = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];

            for (int il = 1; il < Q4_NUM_LAYERS; ++il) {
                bool attn_ready = (il > 1);
                const TensorRef *next_norm = (il + 1 < Q4_NUM_LAYERS) ? &e->layers[il + 1].hc_attn_norm : NULL;
                encode_layer_batch(e, enc1, il, cur_pos, (uint32_t)B, attn_ready, next_norm, false, &cb1);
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
                [blit copyFromBuffer:e->b_res_hc
                        sourceOffset:(NSUInteger)(B - 1) * Q4_HC_DIM * 4
                            toBuffer:e->buf_mtp_h_last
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
                id<MTLBlitCommandEncoder> blit = [cb1 blitCommandEncoder];
                [blit copyFromBuffer:e->b_res_hc
                        sourceOffset:(NSUInteger)(B - 1) * Q4_HC_DIM * 4
                            toBuffer:e->buf_mtp_h_last
                   destinationOffset:0
                                size:Q4_HC_DIM * 4];
                [blit endEncoding];
            }

            [cb1 commit];
            [cb1 waitUntilCompleted];

            // Populate MTP blk.40 KV cache for pairs (tokens[done+1..done+B-1], h_trunk[done..done+B-2])!
            // Note: copy slices out of b_res_hc/b_emb first since run_mtp_kv_batch reuses b_res_hc!
            if (e->has_mtp && B > 1) {
                int pairs = B - 1;
                // Snapshot full chunk's h_trunk[0..pairs-1] into a small temp buffer?
                // Even simpler: copy slice [off..off+m-1] BEFORE b_res_hc is touched ONLY if pairs <= 64,
                // otherwise stash h_trunk once on host (256 * 32 KB = 8 MB, 0.2 ms!).
                float *h_copy = NULL;
                if (pairs > 64) {
                    h_copy = (float *)malloc((size_t)pairs * Q4_HC_DIM * 4);
                    memcpy(h_copy, e->b_res_hc.contents, (size_t)pairs * Q4_HC_DIM * 4);
                }
                const float *emb_src = (const float *)e->b_emb.contents + Q4_HIDDEN;
                const float *h_src   = h_copy ? h_copy : (const float *)e->b_res_hc.contents;
                for (int off = 0; off < pairs; off += 64) {
                    int m = (pairs - off > 64) ? 64 : (pairs - off);
                    memcpy(e->buf_mtp_emb_batch.contents, emb_src + (size_t)off * Q4_HIDDEN, (size_t)m * Q4_HIDDEN * 4);
                    memcpy(e->buf_mtp_h_batch.contents,   h_src   + (size_t)off * Q4_HC_DIM, (size_t)m * Q4_HC_DIM * 4);
                    run_mtp_kv_batch(e, (uint32_t)m, (uint32_t)((int)cur_pos + off + e->mtp_pos_offset));
                }
                if (h_copy) free(h_copy);
            }

            done += B;
        }
        release_expert_overflow(e);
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
    if (e->cached) { fprintf(stderr, "Stage profiling requires resident experts\n"); return; }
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

// ============================================================================
// Lossless Speculative Decoding Engine (Small-Batch M5 NAX + Rollback + MTP + N-gram)
// ============================================================================

int q4_engine_has_mtp(q4_engine_t *e) {
    return (e && e->has_mtp) ? 1 : 0;
}

void q4_engine_set_mtp_config(q4_engine_t *e, int pos_offset, int use_q2_lm, float min_margin) {
    if (!e) return;
    e->mtp_pos_offset = pos_offset;
    e->mtp_use_q2_lm = use_q2_lm && e->output_q2_w.buf != nil;
    if (use_q2_lm && !e->mtp_use_q2_lm)
        fprintf(stderr, "[engine] output_q2.weight unavailable, using Q4_0 for MTP drafts.\n");
    e->mtp_min_margin = min_margin;
}

void q4_engine_set_mtp_screen(q4_engine_t *e, int enable) {
    if (e) e->mtp_screen = enable != 0;
}

void q4_engine_set_mtp_vocab(q4_engine_t *e, uint32_t draft_vocab) {
    if (!e) return;
    e->mtp_draft_vocab  = (draft_vocab == 0 || draft_vocab > Q4_VOCAB_SIZE) ? Q4_VOCAB_SIZE : draft_vocab;
    e->mtp_vocab_locked = 1;
}

// Exact lossless rejection sampling for a deterministic draft token against top-k/top-p target logits.
// Returns 1 if draft_tok is accepted, or 0 and writes exact residual-sampled token to *out_tok.
static int verify_sample_token(const float *logits, int32_t draft_tok,
                               const q4_gen_params_t *p, uint64_t *rng, int32_t *out_tok) {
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

    float cum = 0.0f;
    int cut = n;
    for (int i = 0; i < n; ++i) {
        cum += top[i].prob;
        if (cum >= p->top_p) { cut = i + 1; break; }
    }
    float inv_cum = 1.0f / cum;
    float p_draft = 0.0f;
    int draft_idx = -1;
    for (int i = 0; i < cut; ++i) {
        top[i].prob *= inv_cum;
        if (top[i].id == draft_tok) { p_draft = top[i].prob; draft_idx = i; }
    }

    float u = (float)(xorshift64(rng) >> 11) * (1.0f / 9007199254740992.0f);
    if (u < p_draft) {
        *out_tok = draft_tok;
        return 1;
    }
    // Rejected: sample from normalized residual P(x != draft_tok)
    if (draft_idx >= 0) top[draft_idx].prob = 0.0f;
    float rem = 1.0f - p_draft;
    if (rem <= 1e-7f) { *out_tok = top[0].id; return 0; }
    float r = (float)(xorshift64(rng) >> 11) * (1.0f / 9007199254740992.0f) * rem;
    float acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        acc += top[i].prob;
        if (r <= acc && top[i].prob > 0.0f) { *out_tok = top[i].id; return 0; }
    }
    for (int i = cut - 1; i >= 0; --i) {
        if (top[i].prob > 0.0f) { *out_tok = top[i].id; return 0; }
    }
    *out_tok = top[0].id;
    return 0;
}

// Zero-cost n-gram suffix lookup over prompt + generated history[0..pos]
// Searches up to 16-gram suffixes for exact disambiguation on structured text/code/JSON,
// Hybrid uses a smaller cap for matches of four or five tokens.
static int draft_ngram_lookup(const int32_t *history, int pos, int min_n, int max_draft,
                              int32_t *drafts, int *match_end = NULL, int short_cap = 7) {
    if (pos < min_n || max_draft <= 0) return 0;
    int max_n = 16;
    if (max_n > pos) max_n = pos;
    for (int n = max_n; n >= min_n; --n) {
        // Search backwards from most recent occurrence for highest local relevance
        for (int i = pos - 1; i >= n - 1; --i) {
            int match = 1;
            for (int k = 0; k < n; ++k) {
                if (history[i - k] != history[pos - k]) { match = 0; break; }
            }
            if (match && i + 1 <= pos) {
                int avail = pos - i;
                int cap = (n >= 6) ? max_draft : ((n >= 4) ? short_cap : 4);
                if (cap > max_draft) cap = max_draft;
                int cnt = (avail > cap) ? cap : avail;
                for (int j = 0; j < cnt; ++j) drafts[j] = history[i + 1 + j];
                if (match_end) *match_end = i;
                return cnt;
            }
        }
    }
    return 0;
}

// Zero-SRAM, Zero-Spill Register-Direct Multi-Token GEMV (B = 2..6)
static inline void encode_gemv_batch(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                     const TensorRef &W, id<MTLBuffer> X, uint32_t in_stride,
                                     id<MTLBuffer> Y, uint32_t out_stride,
                                     uint32_t B, uint32_t K, uint32_t N, float scale) {
    bool use_q8_wk = (W.dtype == M5_DTYPE_Q8_0 && K >= 4096 && N <= 512);
    id<MTLComputePipelineState> pso;
    uint32_t n_tg;
    if (W.dtype == M5_DTYPE_Q8_0) {
        pso  = use_q8_wk ? e->pso_gemv_q8_wk_b[B] : e->pso_gemv_q8_b[B];
        n_tg = use_q8_wk ? ((N + 1) / 2) : ((N + 3) / 4);
    } else {
        pso  = e->pso_gemv_q4_b[B];
        n_tg = (N + 3) / 4;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:W.buf offset:W.offset atIndex:0];
    [enc setBuffer:X     offset:0        atIndex:1];
    [enc setBuffer:Y     offset:0        atIndex:2];
    [enc setBytes:&K          length:4 atIndex:3];
    [enc setBytes:&N          length:4 atIndex:4];
    [enc setBytes:&scale      length:4 atIndex:5];
    [enc setBytes:&in_stride  length:4 atIndex:6];
    [enc setBytes:&out_stride length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// The Q4 up projection retains per-row accumulators across all four HC
// streams. Split large batches to bound register and threadgroup storage.
// The down projection still reads its weights only once per batch.
static void encode_hc_up_rows(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                              const TensorRef &w_up, uint32_t stride, uint32_t first, uint32_t rows) {
    bool q8 = w_up.dtype == M5_DTYPE_Q8_0;
    [enc setComputePipelineState:(q8 ? e->pso_hc_up_q8_b[rows] : e->pso_hc_up_q4_b[rows])];
    [enc setBuffer:e->b_hc_lo_inj offset:first * stride * sizeof(float)       atIndex:0];
    [enc setBuffer:w_up.buf       offset:w_up.offset                           atIndex:1];
    [enc setBuffer:e->b_xn        offset:first * Q4_HC_DIM * sizeof(__fp16)   atIndex:2];
    [enc setBuffer:e->b_cur       offset:first * Q4_HIDDEN * sizeof(float)    atIndex:3];
    [enc setBuffer:e->b_f16_tmp   offset:first * Q4_HIDDEN * sizeof(__fp16)   atIndex:4];
    [enc setBytes:&stride length:4 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_hc_up_verify(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                const TensorRef &w_up, uint32_t stride, uint32_t B) {
    uint32_t first = 0;
    if (w_up.dtype == M5_DTYPE_Q4_0 && B >= 6) {
        while (B - first > 4) {
            // Leaving two to four rows avoids the unsupported single-row case.
            encode_hc_up_rows(e, enc, w_up, stride, first, 3);
            first += 3;
        }
    }
    encode_hc_up_rows(e, enc, w_up, stride, first, B - first);
}

// FP16 hyper-connection mix for verification batches of 2 to 12 rows.
static void encode_hc_mix_verify_fast(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                      const TensorRef &w_norm, const TensorRef &w_down_inj, const TensorRef &w_up,
                                      uint32_t B, bool skip_norm, bool has_inject) {
    const uint32_t stride_lo = has_inject ? (Q4_HC_LOWRANK + Q4_HC_COUNT) : Q4_HC_LOWRANK;
    if (!skip_norm) {
        [enc setComputePipelineState:e->pso_hc_norm_b];
        [enc setBuffer:e->b_res_hc offset:0 atIndex:0];
        [enc setBuffer:w_norm.buf  offset:w_norm.offset atIndex:1];
        [enc setBuffer:e->b_xn     offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_COUNT, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // Half4 Split-K=2 Q8_0 or Q4_0 hc_down_inject (reads 2x smaller FP16 b_xn!)
    uint32_t K = Q4_HC_DIM, N = stride_lo, in_s = Q4_HC_DIM, out_s = stride_lo;
    float sc = 0.25f;
    [enc setComputePipelineState:e->pso_gemv_q8_wk_h[B]];
    [enc setBuffer:w_down_inj.buf offset:w_down_inj.offset atIndex:0];
    [enc setBuffer:e->b_xn        offset:0                 atIndex:1];
    [enc setBuffer:e->b_hc_lo_inj offset:0                 atIndex:2];
    [enc setBytes:&K     length:4 atIndex:3];
    [enc setBytes:&N     length:4 atIndex:4];
    [enc setBytes:&sc    length:4 atIndex:5];
    [enc setBytes:&in_s  length:4 atIndex:6];
    [enc setBytes:&out_s length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((N + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    encode_hc_up_verify(e, enc, w_up, stride_lo, B);
}

static void encode_hc_combine_and_norm_verify_fast(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                                   const TensorRef &next_w, uint32_t B) {
    encode_hc_combine_and_norm_batch(e, enc, next_w, B);
}

static inline void encode_f32_to_f16_v4(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                        id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n_elems) {
    uint32_t n4 = n_elems >> 2;
    [enc setComputePipelineState:e->pso_f32_to_f16_v4];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&n4 length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// L1-Resident Half4 Q4_0 Multi-Token GEMV (B=2..8: 2 rows/simdgroup; B=9..12: 1 row/simdgroup full occupancy!)
static inline void encode_gemv_q4_wide_h(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                         const TensorRef &W, id<MTLBuffer> X_f16, uint32_t in_stride,
                                         id<MTLBuffer> Y, uint32_t out_stride,
                                         uint32_t B, uint32_t K, uint32_t N, float scale, NSUInteger y_offset = 0,
                                         bool reuse = false) {
    uint32_t n_tg = (B <= 8) ? ((N + 7) / 8) : ((N + 3) / 4);
    if (reuse) {
        [enc setComputePipelineState:e->pso_q4_sums];
        [enc setBuffer:X_f16 offset:0 atIndex:0];
        [enc setBuffer:e->q4_sums offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(K / 32, 1, 1)];
    }
    [enc setComputePipelineState:(reuse ? e->pso_q4_sum_b[B] : e->pso_gemv_q4_wh_b[B])];
    if (reuse) [enc setBuffer:e->q4_sums offset:0 atIndex:8];
    [enc setBuffer:W.buf offset:W.offset atIndex:0];
    [enc setBuffer:X_f16 offset:0        atIndex:1];
    [enc setBuffer:Y     offset:y_offset        atIndex:2];
    [enc setBytes:&K          length:4 atIndex:3];
    [enc setBytes:&N          length:4 atIndex:4];
    [enc setBytes:&scale      length:4 atIndex:5];
    [enc setBytes:&in_stride  length:4 atIndex:6];
    [enc setBytes:&out_stride length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_delta_verify(q4_engine_t *e, id<MTLComputeCommandEncoder> enc, int il, uint32_t B) {
    const LayerWeights &L = e->layers[il];
    uint32_t write_out = 1u + e->pending_delta, total = B + e->pending_delta;
    [enc setComputePipelineState:(e->verify_forked ? e->pso_gdn_delta_verify_fork : e->pso_gdn_delta_verify)];
    [enc setBuffer:e->v_gdn_qkv_conv[il]  offset:0 atIndex:0];
    [enc setBuffer:e->v_gdn_ba[il]        offset:0 atIndex:1];
    [enc setBuffer:L.ssm_dt.buf           offset:L.ssm_dt.offset   atIndex:2];
    [enc setBuffer:L.ssm_a.buf            offset:L.ssm_a.offset    atIndex:3];
    [enc setBuffer:e->gdn_ssm_states[il]  offset:0 atIndex:4];
    [enc setBuffer:e->gdn_ssm_alt[il]     offset:0 atIndex:5];
    [enc setBuffer:e->b_gdn_out           offset:0 atIndex:6];
    [enc setBytes:&total     length:4 atIndex:7];
    [enc setBytes:&write_out length:4 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// Ultra-fast Zero-SRAM Register-Direct + Compacted MoE Layer Verify for B = 2..12!
static void encode_layer_verify_fast(q4_engine_t *e, id<MTLComputeCommandEncoder> __strong &enc,
                                     int il, uint32_t start_pos, uint32_t B,
                                     bool attn_xn_ready, const TensorRef *next_norm_after_ffn,
                               id<MTLCommandBuffer> __strong *command = nullptr) {
    const LayerWeights &L = e->layers[il];

    // 0. Layer 1 PLE (Engram injection via Half4 Q8_0)
    if (il == Q4_PLE_LAYER_ID) {
        encode_f32_to_f16_v4(e, enc, e->b_ple_emb, e->b_f16_tmp, B * Q4_HIDDEN);
        encode_gemv_q8_wk_h(e, enc, L.ple_key,   e->b_f16_tmp, Q4_HIDDEN, e->b_ple_key, Q4_HC_DIM, B, Q4_HIDDEN, Q4_HC_DIM, 1.0f);
        encode_gemv_q8_wk_h(e, enc, L.ple_value, e->b_f16_tmp, Q4_HIDDEN, e->b_ple_val, Q4_HIDDEN, B, Q4_HIDDEN, Q4_HIDDEN, 1.0f);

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

        [enc setComputePipelineState:(e->verify_forked ? e->pso_ple_conv_verify_fork : e->pso_ple_conv_verify)];
        [enc setBuffer:e->b_ple_normed     offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_gated      offset:0 atIndex:1];
        [enc setBuffer:L.ple_conv1d.buf    offset:L.ple_conv1d.offset atIndex:2];
        [enc setBuffer:e->buf_ple_conv_st  offset:0 atIndex:3];
        [enc setBuffer:e->buf_ple_conv_alt offset:0 atIndex:4];
        [enc setBuffer:e->b_res_hc         offset:0 atIndex:5];
        [enc setBytes:&B length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 1. Attention HC mix -> writes BOTH FP32 b_cur AND FP16 b_f16_tmp in ONE pass!
    encode_hc_mix_verify_fast(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B, attn_xn_ready, true);

    // 2. Token Mixer (GDN or QSA)
    if (q4_is_gdn_layer(il)) {
        encode_gemv_q4_wide_h(e, enc, L.attn_qkv_gate, e->b_f16_tmp, Q4_HIDDEN, e->b_qkvz, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM,
                              B, Q4_HIDDEN, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, 1.0f);
        encode_gemv_q8_wk_h(e, enc, L.ssm_beta_alpha, e->b_f16_tmp, Q4_HIDDEN, e->v_gdn_ba[il], Q4_GDN_V_HEADS * 2,
                            B, Q4_HIDDEN, Q4_GDN_V_HEADS * 2, 1.0f,
                            e->pending_delta * Q4_GDN_V_HEADS * 2 * sizeof(float));

        [enc setComputePipelineState:(e->verify_forked ? e->pso_gdn_conv_verify_fork : e->pso_gdn_conv_verify)];
        [enc setBuffer:e->b_qkvz             offset:0 atIndex:0];
        [enc setBuffer:L.ssm_conv1d.buf      offset:L.ssm_conv1d.offset atIndex:1];
        [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:2];
        [enc setBuffer:e->gdn_conv_alt[il]    offset:0 atIndex:3];
        [enc setBuffer:e->v_gdn_qkv_conv[il] offset:e->pending_delta * Q4_GDN_CONV_DIM * sizeof(float) atIndex:4];
        [enc setBuffer:e->v_gdn_raw_qkv[il]  offset:0 atIndex:5];
        [enc setBytes:&B length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_delta_verify(e, enc, il, B);

        // Direct FP16 output in b_f16_tmp -> feeds L1-resident gemv_q4_wide_h for ssm_out!
        [enc setComputePipelineState:e->pso_gdn_rms_f16_b];
        [enc setBuffer:e->b_gdn_out    offset:0 atIndex:0];
        [enc setBuffer:e->b_qkvz       offset:0 atIndex:1];
        [enc setBuffer:L.ssm_norm.buf  offset:L.ssm_norm.offset atIndex:2];
        [enc setBuffer:e->b_f16_tmp    offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        encode_gemv_q4_wide_h(e, enc, L.ssm_out, e->b_f16_tmp, Q4_GDN_VAL_DIM, e->b_block_out, Q4_HIDDEN,
                              B, Q4_GDN_VAL_DIM, Q4_HIDDEN, 1.0f);
    } else {
        encode_gemv_q8_wk_h(e, enc, L.idx_k_proj, e->b_f16_tmp, Q4_HIDDEN, e->b_idx_k_raw, Q4_QSA_IDX_HEAD_DIM,              B, Q4_HIDDEN, Q4_QSA_IDX_HEAD_DIM,              1.0f);
        encode_gemv_q4_wide_h(e, enc, L.attn_q,   e->b_f16_tmp, Q4_HIDDEN, e->b_q_full, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, B, Q4_HIDDEN, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, 1.0f);
        encode_gemv_q8_wk_h(e, enc, L.attn_k,     e->b_f16_tmp, Q4_HIDDEN, e->b_k_in,   Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,    B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,    1.0f);
        encode_gemv_q8_wk_h(e, enc, L.attn_v,     e->b_f16_tmp, Q4_HIDDEN, e->b_v_in,   Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,    B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM,    1.0f);

        [enc setComputePipelineState:(e->verify_forked ? e->pso_qsa_idx_k_b_fork : e->pso_qsa_idx_k_b)];
        [enc setBuffer:e->b_idx_k_raw        offset:0 atIndex:0];
        [enc setBuffer:L.idx_k_norm.buf      offset:L.idx_k_norm.offset atIndex:1];
        [enc setBuffer:e->qsa_idx_k_raw[il]  offset:0 atIndex:2];
        [enc setBuffer:e->qsa_idx_k_pool[il] offset:0 atIndex:3];
        [enc setBytes:&start_pos length:4 atIndex:4];
        [enc setBytes:&B         length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(e->verify_forked ? e->pso_qsa_norm_rope_b_fork : e->pso_qsa_norm_rope_b)];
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

        [enc setComputePipelineState:(e->verify_forked ? e->pso_qsa_attn_b_fork : e->pso_qsa_attn_b)];
        [enc setBuffer:e->b_q_cur         offset:0 atIndex:0];
        [enc setBuffer:e->b_q_gate        offset:0 atIndex:1];
        [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:2];
        [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:3];
        [enc setBuffer:e->b_attn_out      offset:0 atIndex:4];
        [enc setBytes:&start_pos length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_f32_to_f16_v4(e, enc, e->b_attn_out, e->b_f16_tmp, B * Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM);
        encode_gemv_q4_wide_h(e, enc, L.attn_output, e->b_f16_tmp, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, e->b_block_out, Q4_HIDDEN,
                              B, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, Q4_HIDDEN, 1.0f);
    }

    // 3+4. Fused Attention HC combine + FFN Grouped RMSNorm -> FP16 b_xn + FFN HC mix -> b_cur + b_f16_tmp!
    encode_hc_combine_and_norm_verify_fast(e, enc, L.hc_ffn_norm, B);
    encode_hc_mix_verify_fast(e, enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, B, true, true);

    // 5. Compacted MoE + Fused Shared Expert Gate+Up+SwiGLU -> FP16 b_sh_gate!
    [enc setComputePipelineState:e->pso_moe_sh_gu_b[B]];
    [enc setBuffer:L.ffn_gate_shexp.buf offset:L.ffn_gate_shexp.offset atIndex:0];
    [enc setBuffer:L.ffn_up_shexp.buf   offset:L.ffn_up_shexp.offset   atIndex:1];
    [enc setBuffer:e->b_f16_tmp         offset:0 atIndex:2];
    [enc setBuffer:e->b_sh_gate         offset:0 atIndex:3]; // reused as FP16 [B, 512]!
    [enc dispatchThreadgroups:MTLSizeMake(Q4_SHARED_INTER_SIZE / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->pso_moe_rtr_gemv_b[B]];
    [enc setBuffer:e->b_f16_tmp             offset:0 atIndex:0];
    [enc setBuffer:L.ffn_gate_inp.buf       offset:L.ffn_gate_inp.offset       atIndex:1];
    [enc setBuffer:L.ffn_gate_inp_shexp.buf offset:L.ffn_gate_inp_shexp.offset atIndex:2];
    [enc setBuffer:e->v_rtr_logits          offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    NSUInteger route_offset = e->count_routes ? il * q4_route_stride * sizeof(uint32_t) : 0;
    [enc setComputePipelineState:e->pso_moe_rtr_sel_v];
    [enc setBuffer:e->v_rtr_logits offset:0 atIndex:0];
    [enc setBuffer:e->b_top_ids    offset:route_offset atIndex:1];
    [enc setBuffer:e->b_top_w      offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (e->cached) bind_cached_experts(e, il, *command, enc, e->b_top_ids, route_offset, B);
    // Compact buckets (with optional MoE-Spec Expert Budgeting + Dynamic Top-K/Top-P pruning!)
    bool use_budget = (e->moe_budget > 0 || e->moe_topk < Q4_NUM_EXPERTS_PER_TOK || e->moe_topp < 0.9999f);
    uint32_t grid_y = B * Q4_NUM_EXPERTS_PER_TOK;
    if (use_budget) {
        uint32_t ak = (uint32_t)e->moe_topk;
        float    tp = e->moe_topp;
        uint32_t eb = (uint32_t)e->moe_budget;
        if (eb > 0 && eb < grid_y) grid_y = eb;
        [enc setComputePipelineState:e->pso_moe_buckets_budget];
        [enc setBuffer:e->b_top_ids      offset:route_offset atIndex:0];
        [enc setBuffer:e->b_top_w        offset:0 atIndex:1];
        [enc setBuffer:e->b_exp_counts   offset:0 atIndex:2];
        [enc setBuffer:e->b_exp_toks     offset:0 atIndex:3];
        [enc setBuffer:e->b_exp_slots    offset:0 atIndex:4];
        [enc setBuffer:e->v_active_exps  offset:0 atIndex:5];
        [enc setBytes:&B  length:4 atIndex:6];
        [enc setBytes:&ak length:4 atIndex:7];
        [enc setBytes:&tp length:4 atIndex:8];
        [enc setBytes:&eb length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(Q4_NUM_EXPERTS, 1, 1)];
    } else {
        [enc setComputePipelineState:e->pso_moe_buckets_c];
        [enc setBuffer:e->b_top_ids      offset:route_offset atIndex:0];
        [enc setBuffer:e->b_exp_counts   offset:0 atIndex:1];
        [enc setBuffer:e->b_exp_toks     offset:0 atIndex:2];
        [enc setBuffer:e->b_exp_slots    offset:0 atIndex:3];
        [enc setBuffer:e->v_active_exps  offset:0 atIndex:4];
        [enc setBytes:&B length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(Q4_NUM_EXPERTS, 1, 1)];
    }

    // Routed Q2_G128 Gate+Up+SwiGLU + Shared Down (reads FP16 b_sh_gate!)
    [enc setComputePipelineState:e->pso_moe_v_gu_c];
    [enc setBuffer:e->b_f16_tmp        offset:0 atIndex:0];
    [enc setBuffer:L.ffn_gate_exps.buf offset:L.ffn_gate_exps.offset atIndex:1];
    [enc setBuffer:L.ffn_up_exps.buf   offset:L.ffn_up_exps.offset   atIndex:2];
    [enc setBuffer:e->b_exp_counts     offset:0 atIndex:3];
    [enc setBuffer:e->b_exp_toks       offset:0 atIndex:4];
    [enc setBuffer:e->b_exp_slots      offset:0 atIndex:5];
    [enc setBuffer:e->v_active_exps    offset:0 atIndex:6];
    [enc setBuffer:e->b_moe_inter      offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER_SIZE / 4, grid_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    encode_gemv_q4_wide_h(e, enc, L.ffn_down_shexp, e->b_sh_gate, Q4_SHARED_INTER_SIZE, e->b_sh_out, Q4_HIDDEN,
                          B, Q4_SHARED_INTER_SIZE, Q4_HIDDEN, 1.0f);

    // Routed Q2_G128 Down (8 rows/simdgroup)
    [enc setComputePipelineState:e->pso_moe_v_dn_c];
    [enc setBuffer:e->b_moe_inter      offset:0 atIndex:0];
    [enc setBuffer:L.ffn_down_exps.buf offset:L.ffn_down_exps.offset atIndex:1];
    [enc setBuffer:e->b_exp_counts     offset:0 atIndex:2];
    [enc setBuffer:e->b_exp_toks       offset:0 atIndex:3];
    [enc setBuffer:e->b_exp_slots      offset:0 atIndex:4];
    [enc setBuffer:e->v_active_exps    offset:0 atIndex:5];
    [enc setBuffer:e->b_moe_slot_out   offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(e->moe_down_groups, grid_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->pso_moe_red_sh];
    [enc setBuffer:e->b_moe_slot_out offset:0 atIndex:0];
    [enc setBuffer:e->b_sh_out       offset:0 atIndex:1];
    [enc setBuffer:e->b_top_w        offset:0 atIndex:2];
    [enc setBuffer:e->b_block_out    offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 6. FFN HC combine (fused with next layer's Attn RMSNorm -> v_xn_f32!)
    if (next_norm_after_ffn != NULL) {
        encode_hc_combine_and_norm_verify_fast(e, enc, *next_norm_after_ffn, B);
    } else {
        encode_hc_combine_batch(e, enc, B);
    }
}

// Consume saved inputs before verification overwrites them. For short
// prefixes, fold the delta update into verification while S is in registers.
static void encode_pending_recurrent(q4_engine_t *e, id<MTLComputeCommandEncoder> enc, int next_B) {
    if (e->pending_conv) {
        uint32_t u_keep = e->pending_conv;
        [enc setComputePipelineState:e->pso_ple_conv_commit];
        [enc setBuffer:e->buf_ple_conv_st offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_normed    offset:0 atIndex:1];
        [enc setBytes:&u_keep length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
            if (!q4_is_gdn_layer(il)) continue;

            [enc setComputePipelineState:e->pso_gdn_conv_commit];
            [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:0];
            [enc setBuffer:e->v_gdn_raw_qkv[il]   offset:0 atIndex:1];
            [enc setBytes:&u_keep length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        }
        e->pending_conv = 0;
    }
    if (e->pending_delta && (!next_B || e->pending_delta > 4 ||
                             e->pending_delta + next_B > Q4_SPEC_FAST_B)) {
        uint32_t u_keep = e->pending_delta, write_out = 0;
        e->pending_delta = 0;
        for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
            if (!q4_is_gdn_layer(il)) continue;
            const LayerWeights &L = e->layers[il];
            [enc setComputePipelineState:e->pso_gdn_delta_verify];
            [enc setBuffer:e->v_gdn_qkv_conv[il]  offset:0 atIndex:0];
            [enc setBuffer:e->v_gdn_ba[il]        offset:0 atIndex:1];
            [enc setBuffer:L.ssm_dt.buf           offset:L.ssm_dt.offset atIndex:2];
            [enc setBuffer:L.ssm_a.buf            offset:L.ssm_a.offset  atIndex:3];
            [enc setBuffer:e->gdn_ssm_states[il]  offset:0 atIndex:4];
            [enc setBuffer:e->gdn_ssm_states[il]  offset:0 atIndex:5];
            [enc setBuffer:e->b_gdn_out           offset:0 atIndex:6];
            [enc setBytes:&u_keep    length:4 atIndex:7];
            [enc setBytes:&write_out length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
}

static void flush_recurrent(q4_engine_t *e) {
    if (!e->pending_conv && !e->pending_delta) return;
    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_pending_recurrent(e, enc, 0);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void encode_verify_head(q4_engine_t *e, id<MTLComputeCommandEncoder> enc,
                               uint32_t B, bool shortened, bool reuse = false) {
    uint32_t stride = shortened ? fast_prefix + e->vocab_blocks.size() * vocab_block_size +
                                  (Q4_VOCAB_SIZE - control_start) : Q4_VOCAB_SIZE;
    encode_gemv_q4_wide_h(e, enc, e->output_w, e->b_f16_tmp, Q4_HIDDEN, e->b_logits,
                          stride, B, Q4_HIDDEN, shortened ? fast_prefix : Q4_VOCAB_SIZE, 1.f, 0, reuse);
    if (shortened) {
        uint32_t offset = fast_prefix;
        auto append = [&](int base, int rows) {
            TensorRef weights = e->output_w;
            weights.offset += (size_t)base * (Q4_HIDDEN / 32) * sizeof(m5_block_q4_0);
            encode_gemv_q4_wide_h(e, enc, weights, e->b_f16_tmp, Q4_HIDDEN, e->b_logits,
                                  stride, B, Q4_HIDDEN, rows, 1.f, offset * sizeof(float));
            offset += rows;
        };
        // Project consecutive weight rows together, keeping packed logits in token order.
        const auto &blocks = e->vocab_blocks;
        for (size_t i = 0; i < blocks.size();) {
            int base = blocks[i++];
            int stop = base + vocab_block_size;
            while (i < blocks.size() && blocks[i] == stop) {
                stop += vocab_block_size;
                ++i;
            }
            append(base, stop - base);
        }
        append(control_start, Q4_VOCAB_SIZE - control_start);
    }
    encode_gpu_argmax_batch_n(e, enc, e->b_logits, B, stride);
}

static void restore_vocab_ids(q4_engine_t *e, int n) {
    auto ids = (int32_t *)e->b_argmax_out.contents;
    int controls = fast_prefix + e->vocab_blocks.size() * vocab_block_size;
    for (int i = 0; i < n; ++i) {
        if (ids[i] < fast_prefix) continue;
        if (ids[i] >= controls) ids[i] += control_start - controls;
        else {
            int off = ids[i] - fast_prefix;
            ids[i] = e->vocab_blocks[off / vocab_block_size] + off % vocab_block_size;
        }
    }
}

// Run ONE non-destructive batched verification pass of B (2..Q4_SPEC_MAX_B) tokens!
// When engram_preloaded == true, b_ple_emb is ALREADY filled (overlapped with MTP drafting!) ->
// encodes ALL 40 layers + LM Head + Argmax into ONE SINGLE GPU command buffer (zero inter-CB stall!).
static void run_target_verify_batch(q4_engine_t *e, const int32_t *vtoks, int B,
                                    int start_pos, int32_t prev1, int32_t prev2,
                                    bool engram_preloaded = false, bool emb_preloaded = false,
                                    bool shortened = false, bool greedy = false) {
    if (!emb_preloaded) embed_lookup_batch(&e->engram, vtoks, B, (float *)e->b_emb.contents);
    bool fast_reg = (B >= 2 && B <= 12);

    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    encode_pending_recurrent(e, enc, fast_reg ? B : 0);
    [enc setComputePipelineState:e->pso_hc_init_b];
    [enc setBuffer:e->b_emb    offset:0 atIndex:0];
    [enc setBuffer:e->b_res_hc offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, (NSUInteger)B, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (fast_reg) encode_layer_verify_fast(e, enc, 0, (uint32_t)start_pos, (uint32_t)B, false, NULL, &cb);
    else          encode_layer_batch(e, enc, 0, (uint32_t)start_pos, (uint32_t)B, false, NULL, true, &cb);

    if (!engram_preloaded) {
        [enc endEncoding];
        [cb commit];
        engram_lookup_batch(&e->engram, vtoks, B, prev1, prev2, (float *)e->b_ple_emb.contents);
        cb  = [e->queue commandBuffer];
        enc = [cb computeCommandEncoder];
    }

    for (int il = 1; il < Q4_NUM_LAYERS; ++il) {
        bool attn_ready = (il > 1);
        const TensorRef *next_norm = (il + 1 < Q4_NUM_LAYERS) ? &e->layers[il + 1].hc_attn_norm : &e->output_hc_norm;
        if (fast_reg) encode_layer_verify_fast(e, enc, il, (uint32_t)start_pos, (uint32_t)B, attn_ready, next_norm, &cb);
        else          encode_layer_batch(e, enc, il, (uint32_t)start_pos, (uint32_t)B, attn_ready, next_norm, true, &cb);
    }

    // A rounding change in the recurrent path can affect all later tokens.
    // Only share the sums for the final greedy projection.
    bool reuse = greedy && B >= 5 && B <= 8;
    if (fast_reg) {
        encode_hc_mix_verify_fast(e, enc, e->output_hc_norm, e->output_hc_down, e->output_hc_up, (uint32_t)B, true, false);
        encode_verify_head(e, enc, B, shortened, reuse);
    } else {
        encode_hc_mix_batch(e, enc, e->output_hc_norm, e->output_hc_down, e->output_hc_up, (uint32_t)B, true, false);
        encode_gemm_nax_f16(e, enc, e->output_w, e->b_f16_tmp, Q4_HIDDEN,
                            e->b_logits, Q4_VOCAB_SIZE, (uint32_t)B, Q4_HIDDEN, Q4_VOCAB_SIZE, 1.0f);
        encode_gpu_argmax_batch(e, enc, e->b_logits, (uint32_t)B);
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (reuse) {
        // Re-evaluate close decisions with the original reduction order.
        const float *margin = (const float *)e->b_argmax_margin.contents;
        for (int i = 0; i < B; ++i) {
            if (margin[i] > 1e-3f) continue;
            cb = [e->queue commandBuffer];
            enc = [cb computeCommandEncoder];
            encode_verify_head(e, enc, B, shortened);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            break;
        }
    }
    if (fast_reg && shortened) restore_vocab_ids(e, B);
}

static void commit_verified_states(q4_engine_t *e, int n_keep, int B, bool defer = false) {
    if (n_keep == B) {
        e->pending_delta = 0;
        id<MTLBuffer> tmp = e->buf_ple_conv_st;
        e->buf_ple_conv_st  = e->buf_ple_conv_alt;
        e->buf_ple_conv_alt = tmp;
        for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
            if (q4_is_gdn_layer(il)) {
                tmp = e->gdn_conv_states[il]; e->gdn_conv_states[il] = e->gdn_conv_alt[il]; e->gdn_conv_alt[il] = tmp;
                tmp = e->gdn_ssm_states[il];  e->gdn_ssm_states[il]  = e->gdn_ssm_alt[il];  e->gdn_ssm_alt[il]  = tmp;
            }
        }
        return;
    }
    e->pending_conv = n_keep;
    e->pending_delta += n_keep;
    if (!defer) flush_recurrent(e);
}

int q4_engine_spec_step(q4_engine_t *e, const int32_t *history, int pos,
                        const q4_gen_params_t *params, uint64_t *rng_state,
                        int max_draft, int mode, int32_t *out_tokens, q4_spec_stats_t *stats) {
    return q4_engine_spec_step_limited(e, history, pos, params, rng_state, max_draft,
                                       mode, Q4_SPEC_FAST_B, out_tokens, stats);
}

int q4_engine_spec_step_limited(q4_engine_t *e,
                        const int32_t *history, int pos,
                        const q4_gen_params_t *params, uint64_t *rng_state,
                        int max_draft, int mode, int remaining,
                        int32_t *out_tokens, q4_spec_stats_t *stats) {
    @autoreleasepool {
        if (remaining <= 0 || pos + 1 >= e->max_ctx) return 0;
        if (max_draft >= remaining) max_draft = remaining - 1;
        if (max_draft > Q4_SPEC_MAX_DRAFT) max_draft = Q4_SPEC_MAX_DRAFT;
        if (pos + max_draft + 1 >= e->max_ctx) max_draft = e->max_ctx - pos - 2;
        int32_t drafts[Q4_SPEC_MAX_B - 1];
        int K = 0, match_end = -1;
        int used_mtp_d0 = 0;
        int32_t sibling = -1;
        bool engram_preloaded = false;
        bool emb_preloaded = false;
        int32_t p1 = (pos >= 1) ? history[pos - 1] : -1;
        int32_t p2 = (pos >= 2) ? history[pos - 2] : -1;
        float *ple_base = (float *)e->b_ple_emb.contents;
        float *emb_base = (float *)e->b_emb.contents;

        // 1. Draft Phase
        double td0 = eng_now_ms();
        if (max_draft > 0 && mode == 0) {
            // Pure zero-cost N-gram suffix lookup
            K = draft_ngram_lookup(history, pos, 2, max_draft, drafts);
            if (K > 0 && stats) stats->n_ngram_steps++;
        } else if (max_draft > 0 && mode == 2) {
            // Short repeated phrases often diverge immediately. Keep the
            // first check at B <= 4. A continued match reaches n >= 6 on
            // the next step and can then use the larger B <= 8 check.
            int ng_max = 7;
            if (ng_max > Q4_SPEC_MAX_DRAFT) ng_max = Q4_SPEC_MAX_DRAFT;
            if (pos + ng_max + 1 >= e->max_ctx) ng_max = e->max_ctx - pos - 2;
            if (ng_max >= remaining) ng_max = remaining - 1;
            if (e->copy_enabled && remaining >= 32) {
                // Restrict large batches to runs copied from the current prompt.
                // Shorter matches are common around edits and code boilerplate.
                constexpr int suffix = 24;
                int end = e->copy_end < pos ? e->copy_end : pos;
                for (int i = end - 32; i >= e->copy_start + suffix - 1; --i) {
                    if (history[i] != history[pos] ||
                        memcmp(history + i + 1 - suffix, history + pos + 1 - suffix,
                               suffix * sizeof(int32_t)) != 0) continue;
                    int limit = remaining < Q4_SPEC_MAX_B ? remaining : Q4_SPEC_MAX_B;
                    if (limit > e->max_ctx - pos - 1) limit = e->max_ctx - pos - 1;
                    if (limit > end - i) limit = end - i;
                    if (limit >= 32) {
                        K = limit - 1;
                        match_end = i;
                        memcpy(drafts, history + i + 1, K * sizeof(int32_t));
                    }
                    break;
                }
            }
            if (!K) K = draft_ngram_lookup(history, pos, 4, ng_max, drafts, &match_end, 3);
            if (K > 0 && stats) stats->n_ngram_steps++;
        }

        // Never commit a bonus token after an accepted end-of-turn marker.
        for (int j = 0; j < K; ++j) {
            if (drafts[j] == Q4_EOS_TOKEN_ID || drafts[j] == Q4_PAD_TOKEN_ID) {
                K = j;
                break;
            }
        }
        if (max_draft > 0 && K == 0 && mode >= 1 && e->has_mtp && pos >= 1) {
            // Native Qwen4 MTP (blk.40) chained drafting OVERLAPPED with async NVMe Engram lookups!
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_group_t grp = dispatch_group_create();
            engram_streamer_t *es = &e->engram;
            int32_t t0 = history[pos];
            // Prefetch Engram for vtoks[0] while MTP drafts d=0!
            dispatch_group_async(grp, q, ^{
                engram_lookup_sync(es, t0, p1, p2, ple_base);
            });

            int32_t cur_tok = t0;
            int32_t prev_t = p1;
            int mtp_base = pos - 1 + e->mtp_pos_offset;
            float cum_p = 1.0f, last_margin = 0.0f;
            for (int d = 0; d < max_draft; ++d) {
                float margin = 0.0f;
                // Copies cur_tok embedding directly into b_emb[d] -> ZERO redundant disk reads in verify!
                id<MTLBuffer> hidden = d == 0 ? e->buf_mtp_h_last : e->buf_res_hc;
                int32_t dtok = run_mtp_draft_step(e, cur_tok, mtp_base + d, hidden, &margin,
                                                  emb_base + (size_t)d * Q4_HIDDEN);
                last_margin = margin;
                drafts[K++] = dtok;
                if (d == 0) used_mtp_d0 = 1;
                if (stats) stats->n_mtp_drafts++;

                // Launch Engram NVMe lookup for this draft token immediately while MTP drafts d+1!
                int32_t et0 = dtok, et1 = cur_tok, et2 = prev_t;
                int slot = d + 1;
                dispatch_group_async(grp, q, ^{
                    engram_lookup_sync(es, et0, et1, et2, ple_base + (size_t)slot * Q4_HIDDEN);
                });

                prev_t = cur_tok;
                cur_tok = dtok;
                if (dtok == Q4_EOS_TOKEN_ID || dtok == Q4_PAD_TOKEN_ID) break;
                if (e->mtp_min_margin > 0.0f) {
                    // Depth-ramped confidence threshold: tighter at deeper MoE verify steps (d>=2)!
                    float thresh = e->mtp_min_margin + 0.45f * (float)d;
                    if (margin < thresh) break;
                } else if (e->mtp_min_margin < 0.0f) {
                    // Cumulative top-1 confidence gating: prod(sigmoid(margin)) < |mtp_min_margin|
                    float p_d = 1.0f / (1.0f + expf(-margin));
                    cum_p *= p_d;
                    if (cum_p < -e->mtp_min_margin) break;
                }
            }
            // The final two rows share their logical position and their Engram predecessors.
            // Leave pooled index boundaries linear so a rejected leaf cannot change a pool entry.
            if (e->fork_draft && (params->temperature <= 1e-5f || params->top_k == 1) &&
                K + 2 <= 8 && pos + K + 1 < e->max_ctx && ((pos + K) & 3) != 3 &&
                last_margin < 2.5f && e->mtp_draft_vocab >= 2) {
                int32_t primary = drafts[K - 1];
                auto scores = (const float *)e->buf_logits.contents;
                sibling = primary == 0 ? 1 : 0;
                for (uint32_t i = 0; i < e->mtp_draft_vocab; ++i)
                    if ((int32_t)i != primary && scores[i] > scores[sibling]) sibling = (int32_t)i;
                embed_lookup_row(es, sibling, emb_base + (size_t)(K + 1) * Q4_HIDDEN);
                int32_t previous = K == 1 ? t0 : drafts[K - 2];
                int32_t before = K == 1 ? p1 : K == 2 ? t0 : drafts[K - 3];
                engram_lookup_sync(es, sibling, previous, before, ple_base + (size_t)(K + 1) * Q4_HIDDEN);
            }
            // Fetch the final draft token's embedding into b_emb[K] (hits 4096-entry cache!) while waiting for Engram
            embed_lookup_row(es, drafts[K - 1], emb_base + (size_t)K * Q4_HIDDEN);
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            engram_preloaded = true;
            emb_preloaded = true;
        }
        double td1 = eng_now_ms();
        if (stats) stats->draft_ms += (td1 - td0);

        // If no draft was proposed (e.g. mode 0 with no n-gram match), fall back to fast 1-token decode!
        if (K == 0) {
            double tv0 = eng_now_ms();
            float old_h[Q4_HC_DIM];
            if (e->has_mtp && pos >= 1) memcpy(old_h, e->buf_mtp_h_last.contents, sizeof(old_h));

            const float *lg = q4_engine_forward_token(e, history[pos], p1, p2, pos, 1);
            out_tokens[0] = (params->temperature <= 1e-5f || params->top_k == 1)
                ? q4_engine_greedy_token(e) : q4_sample_token(lg, params, rng_state);

            if (e->has_mtp && mode >= 1 && pos >= 1) {
                queue_mtp_kv_pair(e, (const float *)e->buf_emb.contents, old_h, (uint32_t)(pos - 1 + e->mtp_pos_offset));
            }
            if (stats) {
                stats->verify_ms += (eng_now_ms() - tv0);
                stats->n_steps++;
                stats->n_emitted += 1;
            }
            return 1;
        }

        // Save pre-step buf_mtp_h_last in case n-gram drafted and we need to queue MTP KV at pos-1
        float prev_h_last[Q4_HC_DIM];
        if (e->has_mtp && mode >= 1 && !used_mtp_d0) {
            memcpy(prev_h_last, e->buf_mtp_h_last.contents, sizeof(prev_h_last));
        }

        // 2. Target Verification Phase: B = K + 1 tokens in ONE GPU pass!
        int B = K + 1 + (sibling >= 0);
        if (B > Q4_SPEC_FAST_B && e->b_argmax_out.length < (size_t)B * 4)
            resize_verify_buffers(e, Q4_SPEC_MAX_B);
        int32_t vtoks[Q4_SPEC_MAX_B];
        vtoks[0] = history[pos];
        for (int d = 0; d < K; ++d) vtoks[d + 1] = drafts[d];

        if (sibling >= 0) vtoks[K + 1] = sibling;

        // The suffix match covers both predecessors, so every (t,t-1,t-2)
        // window has identical Engram rows, including the first input token.
        int cached = (int)(e->copy_inputs.size() / (2 * Q4_HIDDEN));
        int offset = match_end - e->copy_start;
        if (!used_mtp_d0 && offset >= 2 && offset + B <= cached) {
            const float *src = e->copy_inputs.data() + (size_t)offset * Q4_HIDDEN;
            size_t bytes = (size_t)B * Q4_HIDDEN * sizeof(float);
            memcpy(emb_base, src, bytes);
            memcpy(ple_base, src + (size_t)cached * Q4_HIDDEN, bytes);
            engram_preloaded = emb_preloaded = true;
        }

        // On zero-cost N-gram steps, prefetch embeddings + NVMe Engram rows concurrently on GCD
        // so ALL 40 layers + LM Head run in ONE SINGLE Metal command buffer (zero inter-CB stall!).
        if (!engram_preloaded && !emb_preloaded) {
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_group_t grp = dispatch_group_create();
            engram_streamer_t *es = &e->engram;
            const int32_t *vt_ptr = vtoks;
            dispatch_group_async(grp, q, ^{
                embed_lookup_batch(es, vt_ptr, B, emb_base);
            });
            dispatch_group_async(grp, q, ^{
                engram_lookup_batch(es, vt_ptr, B, p1, p2, ple_base);
            });
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            engram_preloaded = true;
            emb_preloaded = true;
        }

        double tv0 = eng_now_ms();
        e->count_routes = stats && stats->count_routes && B <= Q4_SPEC_FAST_B;
        bool greedy = params->temperature <= 1e-5f || params->top_k == 1;
        bool shortened = e->fast_vocab && greedy && B <= Q4_SPEC_FAST_B &&
                         can_shorten_vocab(e, vtoks, B);
        e->verify_forked = sibling >= 0;
        run_target_verify_batch(e, vtoks, B, pos, p1, p2, engram_preloaded, emb_preloaded, shortened, greedy);
        e->verify_forked = false;
        double tv1 = eng_now_ms();
        if (stats) stats->verify_ms += (tv1 - tv0);

        // 3. Compare drafts to the selected target head (with Criticality-Gated Training-Free FSD!).
        const int32_t *gids   = (const int32_t *)e->b_argmax_out.contents;
        const float   *gmarg  = (const float   *)e->b_argmax_margin.contents;
        const float   *blog   = (const float   *)e->b_logits.contents;

        auto packed_logit_idx = [&](int32_t tok, uint32_t &stride_out) -> int32_t {
            if (!shortened) { stride_out = Q4_VOCAB_SIZE; return tok; }
            stride_out = fast_prefix + (uint32_t)e->vocab_blocks.size() * vocab_block_size + (Q4_VOCAB_SIZE - control_start);
            if (tok < fast_prefix) return tok;
            if (tok >= control_start) return fast_prefix + (int32_t)e->vocab_blocks.size() * vocab_block_size + (tok - control_start);
            for (size_t bi = 0; bi < e->vocab_blocks.size(); ++bi) {
                int base = e->vocab_blocks[bi];
                if (tok >= base && tok < base + vocab_block_size)
                    return fast_prefix + (int32_t)bi * vocab_block_size + (tok - base);
            }
            return -1;
        };

        int n_acc = 0;
        int n_emit = 0;
        for (int d = 0; d < K; ++d) {
            if (greedy) {
                int32_t t_tgt = gids[d];
                bool accept = (t_tgt == drafts[d]);
                if (!accept && used_mtp_d0 && e->fsd_gap > 0.0f &&
                    drafts[d] != Q4_EOS_TOKEN_ID && drafts[d] != Q4_PAD_TOKEN_ID &&
                    t_tgt != Q4_EOS_TOKEN_ID && t_tgt != Q4_PAD_TOKEN_ID) {
                    uint32_t lstride = Q4_VOCAB_SIZE;
                    int32_t idx_t = packed_logit_idx(t_tgt, lstride);
                    int32_t idx_d = packed_logit_idx(drafts[d], lstride);
                    if (idx_t >= 0 && idx_d >= 0) {
                        float gap = blog[(size_t)d * lstride + idx_t] - blog[(size_t)d * lstride + idx_d];
                        float m_tgt = gmarg[d];
                        // Criticality-Gated FSD (Training-Free Judge Decoding):
                        // m_tgt = top1 - top2 (target's commitment to a unique next token).
                        // High margin (>= fsd_crit) -> critical token (math/syntax/identifiers) -> strict top-1!
                        // Low margin  (<  fsd_crit) -> ambiguous phrasing/synonyms -> allow draft within fsd_gap!
                        if ((e->fsd_crit <= 0.0f || m_tgt < e->fsd_crit) && gap <= e->fsd_gap) {
                            accept = true;
                        }
                    }
                }
                if (accept) {
                    out_tokens[n_emit++] = drafts[d];
                    n_acc++;
                } else {
                    out_tokens[n_emit++] = t_tgt;
                    break;
                }
            } else {
                int32_t chosen = 0;
                int acc = verify_sample_token(blog + (size_t)d * Q4_VOCAB_SIZE, drafts[d], params, rng_state, &chosen);
                out_tokens[n_emit++] = chosen;
                if (acc) n_acc++;
                else break;
            }
        }
        bool took_sibling = sibling >= 0 && n_acc == K - 1 && out_tokens[n_emit - 1] == sibling &&
                            sibling != Q4_EOS_TOKEN_ID && sibling != Q4_PAD_TOKEN_ID;
        if (took_sibling) {
            ++n_acc;
            // Future attention and pending MTP pairs use consecutive logical positions.
            size_t leaf = pos + K;
            for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
                if (q4_is_gdn_layer(il)) continue;
                auto copy_row = [&](id<MTLBuffer> buf, size_t width) {
                    auto dst = (uint8_t *)buf.contents + leaf * width;
                    memcpy(dst, dst + width, width);
                };
                size_t kv_bytes = Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM * sizeof(__fp16);
                copy_row(e->qsa_k_cache[il], kv_bytes);
                copy_row(e->qsa_v_cache[il], kv_bytes);
                copy_row(e->qsa_idx_k_raw[il], Q4_QSA_IDX_HEAD_DIM * sizeof(__fp16));
            }
            memcpy(emb_base + (size_t)K * Q4_HIDDEN, emb_base + (size_t)(K + 1) * Q4_HIDDEN, Q4_HIDDEN * sizeof(float));
        }
        if (n_acc == K && out_tokens[n_emit - 1] != Q4_EOS_TOKEN_ID &&
            out_tokens[n_emit - 1] != Q4_PAD_TOKEN_ID) {
            // ALL K drafts accepted -> free bonus token from position K!
            int32_t bonus = greedy ? gids[K + took_sibling] : q4_sample_token(blog + (size_t)K * Q4_VOCAB_SIZE, params, rng_state);
            out_tokens[n_emit++] = bonus;
        }
        int n_keep = n_emit; // leave the last emitted token for the next step
        if (e->count_routes) {
            q4_count_routes(*stats, (const uint32_t *)e->b_top_ids.contents, B, n_keep);
            e->count_routes = false;
        }

        // 4. Commit exact GDN/PLE states + LAZY-QUEUE accepted MTP KV pairs (0.000 ms GPU on full accept, ZERO disk reads!)
        double tc0 = eng_now_ms();
        const float *res_hc_all = (const float *)e->b_res_hc.contents;
        const float *emb_all    = (const float *)e->b_emb.contents;
        memcpy(e->buf_mtp_h_last.contents, res_hc_all + (size_t)(n_keep - 1 + took_sibling) * Q4_HC_DIM, Q4_HC_DIM * 4);

        if (e->has_mtp && mode >= 1 && pos >= 1) {
            // A queue flush reuses b_res_hc for up to 64 MTP projections.
            // Preserve any verified rows that still need to be queued.
            std::vector<float> snapshot;
            if (e->mtp_pend_cnt + n_keep - used_mtp_d0 > 64 && n_keep > 1) {
                snapshot.assign(res_hc_all, res_hc_all + (size_t)(n_keep - 1) * Q4_HC_DIM);
                res_hc_all = snapshot.data();
            }
            if (!used_mtp_d0) {
                queue_mtp_kv_pair(e, emb_all, prev_h_last, (uint32_t)(pos - 1 + e->mtp_pos_offset));
            }
            for (int j = 0; j < n_keep - 1; ++j) {
                // out_tokens[j] == drafts[j] == vtoks[j + 1], whose embedding is ALREADY in emb_all[j + 1]!
                queue_mtp_kv_pair(e, emb_all + (size_t)(j + 1) * Q4_HIDDEN,
                                  res_hc_all + (size_t)j * Q4_HC_DIM,
                                  (uint32_t)(pos + j + e->mtp_pos_offset));
            }
        }
        bool defer = mode >= 1 && e->has_mtp && remaining > n_emit + 1 &&
                     out_tokens[n_emit - 1] != Q4_EOS_TOKEN_ID && out_tokens[n_emit - 1] != Q4_PAD_TOKEN_ID;
        commit_verified_states(e, took_sibling ? B : n_keep, B, defer);
        double tc1 = eng_now_ms();

        if (stats) {
            stats->commit_ms  += (tc1 - tc0);
            stats->n_steps    += 1;
            stats->n_proposed += K;
            stats->n_accepted += n_acc;
            stats->n_emitted  += n_emit;
        }
        return n_emit;
    }
}

void q4_engine_profile_spec(q4_engine_t *e) {
    if (e->cached) { fprintf(stderr, "Stage profiling requires resident experts\n"); return; }
    @autoreleasepool {
        q4_engine_warmup_pages(e);
        int32_t toks[64];
        for (int i = 0; i < 64; ++i) toks[i] = 760 + (i % 32);
        q4_engine_prefill(e, toks, 64, 0, -1, -1);
        // Warmup 1-token + verify B=4 + 1 MTP step so page tables are hot before timing!
        q4_engine_forward_token(e, toks[0], toks[63], toks[62], 64, 1);
        run_target_verify_batch(e, toks, 4, 65, toks[0], toks[63]);
        if (e->has_mtp) {
            float mw = 0; run_mtp_draft_step(e, toks[0], 64, e->buf_mtp_h_last, &mw);
        }

        printf("\n=== SPECULATIVE VERIFY & MTP LATENCY PROFILE (WARM) ===\n");
        // 1. Single-token baseline
        double t0 = eng_now_ms();
        q4_engine_forward_token(e, toks[0], toks[63], toks[62], 64, 1);
        double t1 = eng_now_ms() - t0;
        printf("  1-token decode baseline:     %6.2f ms (%.1f tok/s)\n", t1, 1000.0 / t1);

        // 2. Small-batch verify B = 2, 4, 6, 8, 12
        int bs[5] = { 2, 4, 6, 8, 12 };
        for (int bi = 0; bi < 5; ++bi) {
            int B = bs[bi];
            double tv0 = eng_now_ms();
            run_target_verify_batch(e, toks, B, 65, toks[0], toks[63]);
            double tv = eng_now_ms() - tv0;
            double tc0 = eng_now_ms();
            commit_verified_states(e, B / 2, B);
            double tc = eng_now_ms() - tc0;
            printf("  Verify B=%2d (%s):       %6.2f ms | partial-commit: %.2f ms | ceiling if all acc: %.1f tok/s\n",
                   B, (B <= 12) ? "FastReg" : "NAX m16", tv, tc, (double)B * 1000.0 / tv);
        }

        // 2b. Per-stage GPU breakdown of NEW Half4 Wide + Direct MoE Verify (B = 4)!
        {
            uint32_t B = 4, pos = 65;
            double v_hc = 0, v_gdn_mm = 0, v_gdn_rec = 0, v_qsa_mm = 0, v_qsa_att = 0;
            double v_moe_sh = 0, v_moe_gu = 0, v_moe_dn = 0, v_ple = 0, v_lm = 0, v_arg = 0;
            for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
                const LayerWeights &L = e->layers[il];
                if (il == Q4_PLE_LAYER_ID) {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_gemv_batch(e, enc, L.ple_key, e->b_ple_emb, Q4_HIDDEN, e->b_ple_key, Q4_HC_DIM, B, Q4_HIDDEN, Q4_HC_DIM, 1.0f);
                    encode_gemv_batch(e, enc, L.ple_value, e->b_ple_emb, Q4_HIDDEN, e->b_ple_val, Q4_HIDDEN, B, Q4_HIDDEN, Q4_HIDDEN, 1.0f);
                    [enc endEncoding];
                    v_ple += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_hc_mix_verify_fast(e, enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B, false, true);
                    [enc endEncoding];
                    v_hc += gpu_ms(cb);
                }
                if (q4_is_gdn_layer(il)) {
                    {
                        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_gemv_q4_wide_h(e, enc, L.attn_qkv_gate, e->b_f16_tmp, Q4_HIDDEN, e->b_qkvz, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, B, Q4_HIDDEN, Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM, 1.0f);
                        encode_gemv_batch(e, enc, L.ssm_beta_alpha, e->b_cur, Q4_HIDDEN, e->v_gdn_ba[il], Q4_GDN_V_HEADS * 2, B, Q4_HIDDEN, Q4_GDN_V_HEADS * 2, 1.0f);
                        [enc endEncoding];
                        v_gdn_mm += gpu_ms(cb);
                    }
                    {
                        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        uint32_t wo = 1u;
                        [enc setComputePipelineState:e->pso_gdn_conv_verify];
                        [enc setBuffer:e->b_qkvz offset:0 atIndex:0]; [enc setBuffer:L.ssm_conv1d.buf offset:L.ssm_conv1d.offset atIndex:1];
                        [enc setBuffer:e->gdn_conv_states[il] offset:0 atIndex:2]; [enc setBuffer:e->gdn_conv_alt[il] offset:0 atIndex:3];
                        [enc setBuffer:e->v_gdn_qkv_conv[il] offset:0 atIndex:4]; [enc setBuffer:e->v_gdn_raw_qkv[il] offset:0 atIndex:5];
                        [enc setBytes:&B length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_CONV_DIM / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:e->pso_gdn_delta_verify];
                        [enc setBuffer:e->v_gdn_qkv_conv[il] offset:0 atIndex:0]; [enc setBuffer:e->v_gdn_ba[il] offset:0 atIndex:1];
                        [enc setBuffer:L.ssm_dt.buf offset:L.ssm_dt.offset atIndex:2]; [enc setBuffer:L.ssm_a.buf offset:L.ssm_a.offset atIndex:3];
                        [enc setBuffer:e->gdn_ssm_states[il] offset:0 atIndex:4]; [enc setBuffer:e->gdn_ssm_alt[il] offset:0 atIndex:5];
                        [enc setBuffer:e->b_gdn_out offset:0 atIndex:6]; [enc setBytes:&B length:4 atIndex:7]; [enc setBytes:&wo length:4 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setComputePipelineState:e->pso_gdn_rms_f16_b];
                        [enc setBuffer:e->b_gdn_out offset:0 atIndex:0]; [enc setBuffer:e->b_qkvz offset:0 atIndex:1];
                        [enc setBuffer:L.ssm_norm.buf offset:L.ssm_norm.offset atIndex:2]; [enc setBuffer:e->b_f16_tmp offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_GDN_V_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding];
                        v_gdn_rec += gpu_ms(cb);
                    }
                    {
                        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_gemv_q4_wide_h(e, enc, L.ssm_out, e->b_f16_tmp, Q4_GDN_VAL_DIM, e->b_block_out, Q4_HIDDEN, B, Q4_GDN_VAL_DIM, Q4_HIDDEN, 1.0f);
                        [enc endEncoding];
                        v_gdn_mm += gpu_ms(cb);
                    }
                } else {
                    {
                        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_gemv_batch(e, enc, L.idx_k_proj, e->b_cur, Q4_HIDDEN, e->b_idx_k_raw, Q4_QSA_IDX_HEAD_DIM, B, Q4_HIDDEN, Q4_QSA_IDX_HEAD_DIM, 1.0f);
                        encode_gemv_q4_wide_h(e, enc, L.attn_q, e->b_f16_tmp, Q4_HIDDEN, e->b_q_full, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, B, Q4_HIDDEN, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM * 2, 1.0f);
                        encode_gemv_batch(e, enc, L.attn_k, e->b_cur, Q4_HIDDEN, e->b_k_in, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
                        encode_gemv_batch(e, enc, L.attn_v, e->b_cur, Q4_HIDDEN, e->b_v_in, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, B, Q4_HIDDEN, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_DIM, 1.0f);
                        [enc endEncoding];
                        v_qsa_mm += gpu_ms(cb);
                    }
                    {
                        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:e->pso_qsa_norm_rope_b];
                        [enc setBuffer:e->b_q_full offset:0 atIndex:0]; [enc setBuffer:e->b_k_in offset:0 atIndex:1];
                        [enc setBuffer:e->b_v_in offset:0 atIndex:2]; [enc setBuffer:L.attn_q_norm.buf offset:L.attn_q_norm.offset atIndex:3];
                        [enc setBuffer:L.attn_k_norm.buf offset:L.attn_k_norm.offset atIndex:4]; [enc setBuffer:e->b_q_cur offset:0 atIndex:5];
                        [enc setBuffer:e->b_q_gate offset:0 atIndex:6]; [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:7];
                        [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:8]; [enc setBytes:&pos length:4 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS + Q4_QSA_KV_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:e->pso_qsa_attn_b];
                        [enc setBuffer:e->b_q_cur offset:0 atIndex:0]; [enc setBuffer:e->b_q_gate offset:0 atIndex:1];
                        [enc setBuffer:e->qsa_k_cache[il] offset:0 atIndex:2]; [enc setBuffer:e->qsa_v_cache[il] offset:0 atIndex:3];
                        [enc setBuffer:e->b_attn_out offset:0 atIndex:4]; [enc setBytes:&pos length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_QSA_Q_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                        v_qsa_att += gpu_ms(cb);
                    }
                    {
                        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_f32_to_f16_v4(e, enc, e->b_attn_out, e->b_f16_tmp, B * Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM);
                        encode_gemv_q4_wide_h(e, enc, L.attn_output, e->b_f16_tmp, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, e->b_block_out, Q4_HIDDEN, B, Q4_QSA_Q_HEADS * Q4_QSA_HEAD_DIM, Q4_HIDDEN, 1.0f);
                        [enc endEncoding];
                        v_qsa_mm += gpu_ms(cb);
                    }
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_hc_combine_and_norm_verify_fast(e, enc, L.hc_ffn_norm, B);
                    encode_hc_mix_verify_fast(e, enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, B, true, true);
                    [enc endEncoding];
                    v_hc += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:e->pso_moe_sh_gu_b[B]];
                    [enc setBuffer:L.ffn_gate_shexp.buf offset:L.ffn_gate_shexp.offset atIndex:0];
                    [enc setBuffer:L.ffn_up_shexp.buf   offset:L.ffn_up_shexp.offset   atIndex:1];
                    [enc setBuffer:e->b_f16_tmp         offset:0 atIndex:2];
                    [enc setBuffer:e->b_sh_gate         offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_SHARED_INTER_SIZE / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:e->pso_moe_rtr_gemv_b[B]];
                    [enc setBuffer:e->b_f16_tmp offset:0 atIndex:0]; [enc setBuffer:L.ffn_gate_inp.buf offset:L.ffn_gate_inp.offset atIndex:1];
                    [enc setBuffer:L.ffn_gate_inp_shexp.buf offset:L.ffn_gate_inp_shexp.offset atIndex:2]; [enc setBuffer:e->v_rtr_logits offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:e->pso_moe_rtr_sel_v];
                    [enc setBuffer:e->v_rtr_logits offset:0 atIndex:0]; [enc setBuffer:e->b_top_ids offset:0 atIndex:1]; [enc setBuffer:e->b_top_w offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:e->pso_moe_buckets_c];
                    [enc setBuffer:e->b_top_ids offset:0 atIndex:0]; [enc setBuffer:e->b_exp_counts offset:0 atIndex:1];
                    [enc setBuffer:e->b_exp_toks offset:0 atIndex:2]; [enc setBuffer:e->b_exp_slots offset:0 atIndex:3];
                    [enc setBuffer:e->v_active_exps offset:0 atIndex:4];
                    [enc setBytes:&B length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(Q4_NUM_EXPERTS, 1, 1)];
                    [enc endEncoding];
                    v_moe_sh += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:e->pso_moe_v_gu_c];
                    [enc setBuffer:e->b_f16_tmp offset:0 atIndex:0]; [enc setBuffer:L.ffn_gate_exps.buf offset:L.ffn_gate_exps.offset atIndex:1];
                    [enc setBuffer:L.ffn_up_exps.buf offset:L.ffn_up_exps.offset atIndex:2]; [enc setBuffer:e->b_exp_counts offset:0 atIndex:3];
                    [enc setBuffer:e->b_exp_toks offset:0 atIndex:4]; [enc setBuffer:e->b_exp_slots offset:0 atIndex:5];
                    [enc setBuffer:e->v_active_exps offset:0 atIndex:6]; [enc setBuffer:e->b_moe_inter offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER_SIZE / 4, B * Q4_NUM_EXPERTS_PER_TOK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    encode_gemv_q4_wide_h(e, enc, L.ffn_down_shexp, e->b_sh_gate, Q4_SHARED_INTER_SIZE, e->b_sh_out, Q4_HIDDEN, B, Q4_SHARED_INTER_SIZE, Q4_HIDDEN, 1.0f);
                    [enc endEncoding];
                    v_moe_gu += gpu_ms(cb);
                }
                {
                    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:e->pso_moe_v_dn_c];
                    [enc setBuffer:e->b_moe_inter offset:0 atIndex:0]; [enc setBuffer:L.ffn_down_exps.buf offset:L.ffn_down_exps.offset atIndex:1];
                    [enc setBuffer:e->b_exp_counts offset:0 atIndex:2]; [enc setBuffer:e->b_exp_toks offset:0 atIndex:3];
                    [enc setBuffer:e->b_exp_slots offset:0 atIndex:4]; [enc setBuffer:e->v_active_exps offset:0 atIndex:5];
                    [enc setBuffer:e->b_moe_slot_out offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(e->moe_down_groups, B * Q4_NUM_EXPERTS_PER_TOK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:e->pso_moe_red_sh];
                    [enc setBuffer:e->b_moe_slot_out offset:0 atIndex:0]; [enc setBuffer:e->b_sh_out offset:0 atIndex:1];
                    [enc setBuffer:e->b_top_w offset:0 atIndex:2]; [enc setBuffer:e->b_block_out offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    v_moe_dn += gpu_ms(cb);
                }
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_hc_mix_verify_fast(e, enc, e->output_hc_norm, e->output_hc_down, e->output_hc_up, B, false, false);
                encode_gemv_q4_wide_h(e, enc, e->output_w, e->b_f16_tmp, Q4_HIDDEN, e->b_logits, Q4_VOCAB_SIZE, B, Q4_HIDDEN, Q4_VOCAB_SIZE, 1.0f);
                [enc endEncoding];
                v_lm = gpu_ms(cb);
            }
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_gpu_argmax_batch(e, enc, e->b_logits, B);
                [enc endEncoding];
                v_arg = gpu_ms(cb);
            }
            double sum = v_hc + v_gdn_mm + v_gdn_rec + v_qsa_mm + v_qsa_att + v_moe_sh + v_moe_gu + v_moe_dn + v_ple + v_lm + v_arg;
            printf("\n=== FAST VERIFY B=4 (HALF4+INDIRECT) GPU BREAKDOWN (sum=%.1f ms) ===\n", sum);
            printf("  Hyper-Connections (80x): %6.1f ms (%4.1f%%)\n", v_hc,      100.0 * v_hc / sum);
            printf("  GDN Half4Wide B=4 (30x): %6.1f ms (%4.1f%%)\n", v_gdn_mm,  100.0 * v_gdn_mm / sum);
            printf("  GDN Conv+Delta (30x):    %6.1f ms (%4.1f%%)\n", v_gdn_rec, 100.0 * v_gdn_rec / sum);
            printf("  QSA Half4Wide B=4 (10x): %6.1f ms (%4.1f%%)\n", v_qsa_mm,  100.0 * v_qsa_mm / sum);
            printf("  QSA Attention (10x):     %6.1f ms (%4.1f%%)\n", v_qsa_att, 100.0 * v_qsa_att / sum);
            printf("  MoE Router+Shared (40x): %6.1f ms (%4.1f%%)\n", v_moe_sh,  100.0 * v_moe_sh / sum);
            printf("  MoE Direct GU (40x):   %6.1f ms (%4.1f%%)\n", v_moe_gu,  100.0 * v_moe_gu / sum);
            printf("  MoE Direct DN (40x):   %6.1f ms (%4.1f%%)\n", v_moe_dn,  100.0 * v_moe_dn / sum);
            printf("  LM Head Half4Wide(248K): %6.1f ms (%4.1f%%)\n", v_lm,      100.0 * v_lm / sum);
            printf("  Argmax Batch (4x248K):   %6.1f ms (%4.1f%%)\n", v_arg,     100.0 * v_arg / sum);
            printf("  Layer-1 PLE:             %6.1f ms (%4.1f%%)\n", v_ple,     100.0 * v_ple / sum);
        }

        // 3. MTP 1-step draft (Q4_0 vs Q2_G128 LM head)
        if (e->has_mtp) {
            int saved_q2 = e->mtp_use_q2_lm;
            int32_t first = -1;
            for (int q2 = 0; q2 <= 1; ++q2) {
                if (q2 && !e->output_q2_w.buf) {
                    printf("  MTP Q2_G128 LM unavailable (missing output_q2.weight)\n");
                    break;
                }
                e->mtp_use_q2_lm = q2;
                float margin = 0;
                double samples[5];
                int32_t token = -1;
                for (int trial = 0; trial < 6; ++trial) {
                    double start = eng_now_ms();
                    token = run_mtp_draft_step(e, toks[0], 64, e->buf_mtp_h_last, &margin);
                    if (trial) samples[trial - 1] = eng_now_ms() - start;
                }
                std::sort(samples, samples + 5);
                if (!q2) first = token;
                printf("  MTP 1-step median (%s LM): %.2f ms (tok=%d, margin=%.2f%s)\n",
                       q2 ? "Q2_G128" : (use_mtp_shortlist(e, e->mtp_draft_vocab) ? "Q4_0 screened" : "Q4_0 dense"),
                       samples[2], token, margin,
                       q2 ? (token == first ? ", same=YES" : ", same=NO") : "");
            }
            e->mtp_use_q2_lm = saved_q2;
        }
    }
}
