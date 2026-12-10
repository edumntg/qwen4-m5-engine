#ifndef QWEN4_ENGRAM_H
#define QWEN4_ENGRAM_H

#include "m5_format.h"
#include <stdint.h>
#include <stddef.h>
#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

// Zero-RAM NVMe streamer for the 20B Engram table (11.52 GB) and token_embd (286 MB).
// Both files are opened with F_NOCACHE so macOS unified page cache never steals GPU RAM.
typedef struct {
    int fd_engram;
    int fd_embed;
    m5_engram_header_t engram_hdr;
    m5_embed_header_t  embed_hdr;

    // Prefetch worker thread (overlaps Layer-1 Engram NVMe reads with Layer-0 GPU execution)
    pthread_t       worker;
    pthread_mutex_t mu;
    pthread_cond_t  cv_req;
    pthread_cond_t  cv_done;
    int             worker_running;
    int             req_pending;
    int             req_shutdown;

    // Active prefetch request
    int32_t         req_tok0;
    int32_t         req_tok1;
    int32_t         req_tok2;
    float          *req_dst;       // [Q4_PLE_NUM_HEADS * Q4_PLE_HEAD_DIM] = [2048]

    // Tiny 1.15 MB direct-mapped raw IQ4_NL cache for token_embd decode lookups only
    // (The 11.52 GB 20B Engram table stays 100% zero-RAM F_NOCACHE!)
    int32_t        *emb_cache_ids;  // [1024]
    uint8_t        *emb_cache_raw;  // [1024 * 1152]

    // Stats
    uint64_t        total_reads;
    double          total_io_ms;
} engram_streamer_t;

// Open qwen4_engram.bin and qwen4_embed.bin with F_NOCACHE and spawn prefetch worker.
int  engram_open(engram_streamer_t *s, const char *engram_path, const char *embed_path);
void engram_close(engram_streamer_t *s);

// Compute the 16 exact Engram row indices for token window (tok0=cur, tok1=prev, tok2=prev2).
// Pass -1 for missing predecessors (treated as EOS=248044).
void engram_compute_rows(const m5_engram_header_t *hdr,
                         int32_t tok0, int32_t tok1, int32_t tok2,
                         uint32_t out_rows[Q4_PLE_NUM_HEADS]);

// Synchronous single-token lookup into dst[2048] (float32).
int  engram_lookup_sync(engram_streamer_t *s,
                        int32_t tok0, int32_t tok1, int32_t tok2,
                        float *dst_2048);

// Asynchronous prefetch: call BEFORE Layer 0 starts on GPU, then call wait BEFORE Layer 1 PLE.
void engram_prefetch_start(engram_streamer_t *s,
                           int32_t tok0, int32_t tok1, int32_t tok2,
                           float *dst_2048);
void engram_prefetch_wait(engram_streamer_t *s);

// Batched lookup for prefill (uses parallel pread threads).
// prev1, prev2 are the two tokens immediately preceding tokens[0] (or -1 if start of sequence).
int  engram_lookup_batch(engram_streamer_t *s,
                         const int32_t *tokens, int n_tokens,
                         int32_t prev1, int32_t prev2,
                         float *dst_batch_2048);

// Read and dequantize one token embedding row (2048 float32s) from qwen4_embed.bin via F_NOCACHE pread.
int  embed_lookup_row(engram_streamer_t *s, int32_t token_id, float *dst_2048);
// Parallel GCD batched token embedding lookup for prefill.
int  embed_lookup_batch(engram_streamer_t *s, const int32_t *tokens, int n_tokens, float *dst_batch_2048);

// Helper: dequantize IQ4_NL blocks into float32
void m5_dequant_iq4_nl(const uint8_t *src, float *dst, int n_elems);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_ENGRAM_H
