#include "engram.h"

#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dispatch/dispatch.h>

static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float fp16_to_fp32(uint16_t h) {
    union { uint16_t u; __fp16 f; } conv;
    conv.u = h;
    return (float)conv.f;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

void m5_dequant_iq4_nl(const uint8_t *src, float *dst, int n_elems) {
    const int nb = n_elems / 32;
    for (int i = 0; i < nb; ++i) {
        const m5_block_iq4_nl *blk = (const m5_block_iq4_nl *)(src + (size_t)i * sizeof(m5_block_iq4_nl));
        const float d = fp16_to_fp32(blk->d);
        float *out = dst + i * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t b = blk->qs[j];
            out[j]      = d * (float)KVALUES_IQ4NL[b & 0x0F];
            out[j + 16] = d * (float)KVALUES_IQ4NL[b >> 4];
        }
    }
}

void engram_compute_rows(const m5_engram_header_t *hdr,
                         int32_t tok0, int32_t tok1, int32_t tok2,
                         uint32_t out_rows[Q4_PLE_NUM_HEADS]) {
    const int64_t eos = Q4_PLE_EOS_TOKEN_ID;
    int64_t ctx[3];
    ctx[0] = tok0;

    // Exact match with Qwen4 reference & qwen4exp.cpp:
    // An EOS (or missing token < 0) in the predecessor window cuts everything at or before it.
    int cut = (tok1 < 0 || tok1 == eos);
    ctx[1] = cut ? eos : tok1;
    cut = cut || (tok2 < 0 || tok2 == eos);
    ctx[2] = cut ? eos : tok2;

    const uint64_t m0 = hdr->ple_multipliers[0];
    const uint64_t m1 = hdr->ple_multipliers[1];
    const uint64_t m2 = hdr->ple_multipliers[2];

    // n = 2 (bigram, heads 0..7)
    uint64_t mixed2 = ((uint64_t)ctx[0] * m0) ^ ((uint64_t)ctx[1] * m1);
    for (int g = 0; g < Q4_PLE_HEADS_PER_NGRAM; ++g) {
        out_rows[g] = (uint32_t)(mixed2 % (uint64_t)hdr->ple_head_vocab_sizes[g]) + hdr->ple_head_offsets[g];
    }

    // n = 3 (trigram, heads 8..15)
    uint64_t mixed3 = mixed2 ^ ((uint64_t)ctx[2] * m2);
    for (int g = 0; g < Q4_PLE_HEADS_PER_NGRAM; ++g) {
        int h = Q4_PLE_HEADS_PER_NGRAM + g;
        out_rows[h] = (uint32_t)(mixed3 % (uint64_t)hdr->ple_head_vocab_sizes[h]) + hdr->ple_head_offsets[h];
    }
}

int engram_lookup_sync(engram_streamer_t *s,
                       int32_t tok0, int32_t tok1, int32_t tok2,
                       float *dst_2048) {
    uint32_t rows[Q4_PLE_NUM_HEADS];
    engram_compute_rows(&s->engram_hdr, tok0, tok1, tok2, rows);

    const uint64_t row_bytes = s->engram_hdr.row_bytes; // 72 bytes for IQ4_NL
    const uint64_t base_off  = s->engram_hdr.data_offset;
    const int fd = s->fd_engram;

    const uint32_t *rows_p = rows;
    double t0 = now_ms();
    // Issue all 16 NVMe preads concurrently across GCD workers so Apple NVMe queues them in parallel!
    dispatch_apply(Q4_PLE_NUM_HEADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t h) {
        uint8_t raw[128];
        off_t off = (off_t)(base_off + (uint64_t)rows_p[h] * row_bytes);
        if (pread(fd, raw, (size_t)row_bytes, off) == (ssize_t)row_bytes) {
            m5_dequant_iq4_nl(raw, dst_2048 + h * Q4_PLE_HEAD_DIM, Q4_PLE_HEAD_DIM);
        }
    });
    s->total_reads += Q4_PLE_NUM_HEADS;
    s->total_io_ms += (now_ms() - t0);
    return 0;
}

static void *engram_worker_main(void *arg) {
    engram_streamer_t *s = (engram_streamer_t *)arg;
    pthread_mutex_lock(&s->mu);
    for (;;) {
        while (!s->req_pending && !s->req_shutdown) {
            pthread_cond_wait(&s->cv_req, &s->mu);
        }
        if (s->req_shutdown) {
            pthread_mutex_unlock(&s->mu);
            break;
        }
        int32_t t0 = s->req_tok0;
        int32_t t1 = s->req_tok1;
        int32_t t2 = s->req_tok2;
        float *dst = s->req_dst;
        pthread_mutex_unlock(&s->mu);

        engram_lookup_sync(s, t0, t1, t2, dst);

        pthread_mutex_lock(&s->mu);
        s->req_pending = 0;
        pthread_cond_signal(&s->cv_done);
    }
    return NULL;
}

int engram_open(engram_streamer_t *s, const char *engram_path, const char *embed_path) {
    memset(s, 0, sizeof(*s));
    s->fd_engram = -1;
    s->fd_embed  = -1;

    s->fd_engram = open(engram_path, O_RDONLY);
    if (s->fd_engram < 0) {
        perror("engram_open: open engram");
        return -1;
    }
    // Critical on macOS 16 GB: prevent unified buffer cache from loading the 11.52 GB table into RAM!
    if (fcntl(s->fd_engram, F_NOCACHE, 1) < 0) {
        perror("engram_open: F_NOCACHE engram");
    }

    if (pread(s->fd_engram, &s->engram_hdr, sizeof(s->engram_hdr), 0) != (ssize_t)sizeof(s->engram_hdr)) {
        fprintf(stderr, "engram_open: failed to read engram header\n");
        close(s->fd_engram);
        s->fd_engram = -1;
        return -1;
    }
    if (s->engram_hdr.magic != M5_ENGRAM_MAGIC) {
        fprintf(stderr, "engram_open: bad engram magic 0x%08x\n", s->engram_hdr.magic);
        close(s->fd_engram);
        s->fd_engram = -1;
        return -1;
    }

    if (embed_path != NULL) {
        s->fd_embed = open(embed_path, O_RDONLY);
        if (s->fd_embed < 0) {
            perror("engram_open: open embed");
            close(s->fd_engram);
            s->fd_engram = -1;
            return -1;
        }
        if (fcntl(s->fd_embed, F_NOCACHE, 1) < 0) {
            perror("engram_open: F_NOCACHE embed");
        }
        if (pread(s->fd_embed, &s->embed_hdr, sizeof(s->embed_hdr), 0) != (ssize_t)sizeof(s->embed_hdr) ||
            s->embed_hdr.magic != M5_EMBED_MAGIC) {
            fprintf(stderr, "engram_open: invalid embed header\n");
            close(s->fd_embed);
            close(s->fd_engram);
            s->fd_embed = s->fd_engram = -1;
            return -1;
        }
    }

    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->cv_req, NULL);
    pthread_cond_init(&s->cv_done, NULL);
    s->worker_running = 1;
    pthread_create(&s->worker, NULL, engram_worker_main, s);
    return 0;
}

void engram_close(engram_streamer_t *s) {
    if (s->worker_running) {
        pthread_mutex_lock(&s->mu);
        s->req_shutdown = 1;
        pthread_cond_signal(&s->cv_req);
        pthread_mutex_unlock(&s->mu);
        pthread_join(s->worker, NULL);
        pthread_mutex_destroy(&s->mu);
        pthread_cond_destroy(&s->cv_req);
        pthread_cond_destroy(&s->cv_done);
        s->worker_running = 0;
    }
    if (s->fd_engram >= 0) { close(s->fd_engram); s->fd_engram = -1; }
    if (s->fd_embed >= 0)  { close(s->fd_embed);  s->fd_embed  = -1; }
}

void engram_prefetch_start(engram_streamer_t *s,
                           int32_t tok0, int32_t tok1, int32_t tok2,
                           float *dst_2048) {
    pthread_mutex_lock(&s->mu);
    while (s->req_pending) {
        pthread_cond_wait(&s->cv_done, &s->mu);
    }
    s->req_tok0 = tok0;
    s->req_tok1 = tok1;
    s->req_tok2 = tok2;
    s->req_dst  = dst_2048;
    s->req_pending = 1;
    pthread_cond_signal(&s->cv_req);
    pthread_mutex_unlock(&s->mu);
}

void engram_prefetch_wait(engram_streamer_t *s) {
    pthread_mutex_lock(&s->mu);
    while (s->req_pending) {
        pthread_cond_wait(&s->cv_done, &s->mu);
    }
    pthread_mutex_unlock(&s->mu);
}

typedef struct {
    engram_streamer_t *s;
    const int32_t *tokens;
    int n_tokens;
    int32_t prev1;
    int32_t prev2;
    float *dst;
    int start;
    int end;
} batch_job_t;

static void *batch_worker(void *arg) {
    batch_job_t *j = (batch_job_t *)arg;
    const uint64_t row_bytes = j->s->engram_hdr.row_bytes;
    const uint64_t base_off  = j->s->engram_hdr.data_offset;
    uint8_t raw[256];
    uint32_t rows[Q4_PLE_NUM_HEADS];

    for (int i = j->start; i < j->end; ++i) {
        int32_t t0 = j->tokens[i];
        int32_t t1 = (i >= 1) ? j->tokens[i - 1] : j->prev1;
        int32_t t2 = (i >= 2) ? j->tokens[i - 2] : ((i == 1) ? j->prev1 : j->prev2);
        engram_compute_rows(&j->s->engram_hdr, t0, t1, t2, rows);
        float *out = j->dst + (size_t)i * Q4_HIDDEN_SIZE;
        for (int h = 0; h < Q4_PLE_NUM_HEADS; ++h) {
            off_t off = (off_t)(base_off + (uint64_t)rows[h] * row_bytes);
            if (pread(j->s->fd_engram, raw, (size_t)row_bytes, off) == (ssize_t)row_bytes) {
                m5_dequant_iq4_nl(raw, out + h * Q4_PLE_HEAD_DIM, Q4_PLE_HEAD_DIM);
            }
        }
    }
    return NULL;
}

int engram_lookup_batch(engram_streamer_t *s,
                        const int32_t *tokens, int n_tokens,
                        int32_t prev1, int32_t prev2,
                        float *dst_batch_2048) {
    if (n_tokens <= 0) return 0;
    double t0 = now_ms();
    int n_threads = n_tokens < 8 ? n_tokens : 8;
    if (n_threads <= 1) {
        int32_t t1 = prev1, t2 = prev2;
        int rc = engram_lookup_sync(s, tokens[0], t1, t2, dst_batch_2048);
        return rc;
    }

    pthread_t th[8];
    batch_job_t jobs[8];
    int chunk = (n_tokens + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int st = t * chunk;
        int en = st + chunk;
        if (en > n_tokens) en = n_tokens;
        if (st >= en) break;
        jobs[launched] = (batch_job_t){ s, tokens, n_tokens, prev1, prev2, dst_batch_2048, st, en };
        pthread_create(&th[launched], NULL, batch_worker, &jobs[launched]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(th[t], NULL);
    }
    s->total_reads += (uint64_t)n_tokens * Q4_PLE_NUM_HEADS;
    s->total_io_ms += (now_ms() - t0);
    return 0;
}

int embed_lookup_row(engram_streamer_t *s, int32_t token_id, float *dst_2048) {
    if (s->fd_embed < 0 || token_id < 0 || (uint64_t)token_id >= s->embed_hdr.vocab_size) {
        return -1;
    }
    const uint64_t row_bytes = s->embed_hdr.row_bytes; // 1152 bytes for IQ4_NL
    uint8_t raw[2048];
    off_t off = (off_t)(s->embed_hdr.data_offset + (uint64_t)token_id * row_bytes);
    ssize_t n = pread(s->fd_embed, raw, (size_t)row_bytes, off);
    if (n != (ssize_t)row_bytes) return -1;
    m5_dequant_iq4_nl(raw, dst_2048, Q4_HIDDEN_SIZE);
    return 0;
}
