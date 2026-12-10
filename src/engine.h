#ifndef QWEN4_M5_ENGINE_H
#define QWEN4_M5_ENGINE_H

#include "m5_format.h"
#include "engram.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_engine q4_engine_t;

typedef struct {
    float temperature;
    float top_p;
    int   top_k;
    int   max_new_tokens;
    int   max_ctx;       // KV cache capacity for the 10 QSA layers (default 4096)
    uint64_t seed;
} q4_gen_params_t;

typedef struct {
    int    n_prompt_tokens;
    int    n_gen_tokens;
    double prefill_ms;
    double decode_ms;
    double engram_io_ms;
    uint64_t engram_reads;
    double rss_gb;
    double gpu_alloc_gb;
} q4_perf_stats_t;

// Create & load the bare-metal M5 engine from a packed model directory
// containing qwen4_core.m5bin, qwen4_engram.bin, and qwen4_embed.bin.
q4_engine_t *q4_engine_create(const char *model_dir, const char *metal_src_path, int max_ctx);
void         q4_engine_destroy(q4_engine_t *eng);

// Reset recurrent DeltaNet states, PLE conv history, and QSA KV cache for a fresh conversation.
void q4_engine_reset(q4_engine_t *eng);

// Run forward pass for a single token at sequence position `pos`.
// prev1 and prev2 are the previous 2 token IDs (or -1 if before sequence start).
// If `compute_logits` is non-zero, computes the full 248,320-vocab logits vector and returns
// a pointer to it (valid until next forward call). Otherwise skips lm_head (faster prefill!).
const float *q4_engine_forward_token(q4_engine_t *eng,
                                     int32_t tok, int32_t prev1, int32_t prev2,
                                     int pos, int compute_logits);

// Batched prompt prefill powered by Apple M5 GPU Neural Accelerators (mpp::tensor_ops::matmul2d).
// Processes `n_tokens` starting at `start_pos` in chunks of up to 64 tokens, and returns
// the logits[Q4_VOCAB_SIZE] for the final prompt token.
const float *q4_engine_prefill(q4_engine_t *eng,
                               const int32_t *tokens, int n_tokens,
                               int start_pos, int32_t prev1, int32_t prev2);

// Advise macOS to warm weight pages into unified memory (eliminates first-token cold mmap faults)
void q4_engine_warmup_pages(q4_engine_t *eng);

// Detailed per-stage GPU profiler for 1-token decode and 128-token batched prefill
void q4_engine_profile(q4_engine_t *eng);

// Sample next token ID from logits[Q4_VOCAB_SIZE], or read GPU-computed greedy argmax directly
int32_t q4_sample_token(const float *logits, const q4_gen_params_t *params, uint64_t *rng_state);
int32_t q4_engine_greedy_token(q4_engine_t *eng);

// Query current process RSS (GB) and Metal GPU allocated memory (GB)
void q4_engine_memory_stats(q4_engine_t *eng, double *out_rss_gb, double *out_gpu_gb);
void q4_engine_engram_stats(q4_engine_t *eng, uint64_t *out_reads, double *out_io_ms);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_M5_ENGINE_H
