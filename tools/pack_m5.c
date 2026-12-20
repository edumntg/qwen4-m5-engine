// tools/pack_m5.c
// Standalone multi-threaded C converter:
//   GGUF (Qwen4-35B-A3B core + 20B Engram) ->
//     1. qwen4_core.m5bin   (~10.5 GB, GPU-resident M5-native quantized weights)
//     2. qwen4_engram.bin   (11.52 GB, 4KB-aligned raw IQ4_NL for F_NOCACHE NVMe streaming)
//     3. qwen4_embed.bin    (0.29 GB,  4KB-aligned raw IQ4_NL for F_NOCACHE NVMe streaming)
//     4. qwen4_vocab.bin    (~8 MB,    BPE tokens + merges)
//
// Zero external dependencies. Compiles with standard clang on macOS.

#include "../src/m5_format.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <pthread.h>
#include <time.h>

// GGML types we decode from GGUF
enum {
    GGML_T_F32    = 0,
    GGML_T_F16    = 1,
    GGML_T_Q4_0   = 2,
    GGML_T_Q4_1   = 3,
    GGML_T_Q5_0   = 6,
    GGML_T_Q5_1   = 7,
    GGML_T_Q8_0   = 8,
    GGML_T_Q4_K   = 12,
    GGML_T_Q5_K   = 13,
    GGML_T_Q6_K   = 14,
    GGML_T_IQ4_NL = 20,
    GGML_T_IQ4_XS = 23,
    GGML_T_BF16   = 30,
};

static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float fp16_to_f32(uint16_t h) {
    union { uint16_t u; __fp16 f; } c; c.u = h; return (float)c.f;
}
static inline uint16_t f32_to_fp16(float f) {
    union { uint16_t u; __fp16 h; } c; c.h = (__fp16)f; return c.u;
}
static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } c; c.u = ((uint32_t)b) << 16; return c.f;
}

static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t ggml_row_bytes(uint32_t tt, uint64_t n_elems) {
    switch (tt) {
        case GGML_T_F32:    return (size_t)n_elems * 4;
        case GGML_T_F16:    return (size_t)n_elems * 2;
        case GGML_T_BF16:   return (size_t)n_elems * 2;
        case GGML_T_Q4_0:   return (size_t)(n_elems / 32) * 18;
        case GGML_T_Q4_1:   return (size_t)(n_elems / 32) * 20;
        case GGML_T_Q5_0:   return (size_t)(n_elems / 32) * 22;
        case GGML_T_Q5_1:   return (size_t)(n_elems / 32) * 24;
        case GGML_T_Q8_0:   return (size_t)(n_elems / 32) * 34;
        case GGML_T_IQ4_NL: return (size_t)(n_elems / 32) * 18;
        case GGML_T_Q4_K:   return (size_t)(n_elems / 256) * 144;
        case GGML_T_Q5_K:   return (size_t)(n_elems / 256) * 176;
        case GGML_T_Q6_K:   return (size_t)(n_elems / 256) * 210;
        case GGML_T_IQ4_XS: return (size_t)(n_elems / 256) * 136;
        default:
            fprintf(stderr, "Unsupported GGML type %u\n", tt);
            exit(1);
    }
}

// ============================================================================
// Exact GGML Dequantizers (row-wise into float32)
// ============================================================================
static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j]     >> 6) << 4));
    }
}

static void dequant_row(uint32_t tt, const uint8_t *src, float *dst, int64_t n) {
    switch (tt) {
        case GGML_T_F32:
            memcpy(dst, src, (size_t)n * 4);
            return;
        case GGML_T_F16: {
            const uint16_t *p = (const uint16_t *)src;
            for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(p[i]);
            return;
        }
        case GGML_T_BF16: {
            const uint16_t *p = (const uint16_t *)src;
            for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
            return;
        }
        case GGML_T_Q8_0: {
            int64_t nb = n / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 34;
                uint16_t dh; memcpy(&dh, p, 2);
                float d = fp16_to_f32(dh);
                const int8_t *qs = (const int8_t *)(p + 2);
                float *y = dst + b * 32;
                for (int j = 0; j < 32; ++j) y[j] = d * (float)qs[j];
            }
            return;
        }
        case GGML_T_Q4_0: {
            int64_t nb = n / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 18;
                uint16_t dh; memcpy(&dh, p, 2);
                float d = fp16_to_f32(dh);
                const uint8_t *qs = p + 2;
                float *y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * (float)((int)(qs[j] & 0xF) - 8);
                    y[j + 16] = d * (float)((int)(qs[j] >> 4)  - 8);
                }
            }
            return;
        }
        case GGML_T_Q4_1: {
            int64_t nb = n / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 20;
                uint16_t dh, mh; memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2);
                float d = fp16_to_f32(dh), m = fp16_to_f32(mh);
                const uint8_t *qs = p + 4;
                float *y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = (float)(qs[j] & 0xF) * d + m;
                    y[j + 16] = (float)(qs[j] >> 4)  * d + m;
                }
            }
            return;
        }
        case GGML_T_Q5_0: {
            int64_t nb = n / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 22;
                uint16_t dh; uint32_t qh;
                memcpy(&dh, p, 2); memcpy(&qh, p + 2, 4);
                float d = fp16_to_f32(dh);
                const uint8_t *qs = p + 6;
                float *y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    int xh0 = ((qh >> j) & 1u) << 4;
                    int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    y[j]      = (float)(((qs[j] & 0xF) | xh0) - 16) * d;
                    y[j + 16] = (float)(((qs[j] >> 4)  | xh1) - 16) * d;
                }
            }
            return;
        }
        case GGML_T_Q5_1: {
            int64_t nb = n / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 24;
                uint16_t dh, mh; uint32_t qh;
                memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2); memcpy(&qh, p + 4, 4);
                float d = fp16_to_f32(dh), m = fp16_to_f32(mh);
                const uint8_t *qs = p + 8;
                float *y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    uint32_t xh0 = ((qh >> j) & 1u) << 4;
                    uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    y[j]      = (float)((qs[j] & 0xF) | xh0) * d + m;
                    y[j + 16] = (float)((qs[j] >> 4)  | xh1) * d + m;
                }
            }
            return;
        }
        case GGML_T_IQ4_NL: {
            int64_t nb = n / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 18;
                uint16_t dh; memcpy(&dh, p, 2);
                float d = fp16_to_f32(dh);
                const uint8_t *qs = p + 2;
                float *y = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * (float)KVALUES_IQ4NL[qs[j] & 0xF];
                    y[j + 16] = d * (float)KVALUES_IQ4NL[qs[j] >> 4];
                }
            }
            return;
        }
        case GGML_T_IQ4_XS: {
            int64_t nb = n / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 136;
                uint16_t dh, sh;
                memcpy(&dh, p, 2);
                memcpy(&sh, p + 2, 2);
                float d = fp16_to_f32(dh);
                const uint8_t *sl = p + 4;
                const uint8_t *qs = p + 8;
                float *y = dst + b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    float dl = d * (float)(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j]      = dl * (float)KVALUES_IQ4NL[qs[j] & 0xF];
                        y[j + 16] = dl * (float)KVALUES_IQ4NL[qs[j] >> 4];
                    }
                    y += 32; qs += 16;
                }
            }
            return;
        }
        case GGML_T_Q4_K: {
            int64_t nb = n / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 144;
                uint16_t dh, dmh;
                memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2);
                float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
                const uint8_t *scales = p + 4;
                const uint8_t *q = p + 16;
                float *y = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * sc, m1 = dmin * m;
                    get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
                    q += 32; is += 2;
                }
            }
            return;
        }
        case GGML_T_Q5_K: {
            int64_t nb = n / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 176;
                uint16_t dh, dmh;
                memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2);
                float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
                const uint8_t *scales = p + 4;
                const uint8_t *qh = p + 16;
                const uint8_t *ql = p + 48;
                float *y = dst + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * sc, m1 = dmin * m;
                    get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
                }
            }
            return;
        }
        case GGML_T_Q6_K: {
            int64_t nb = n / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t *p = src + b * 210;
                const uint8_t *ql = p;
                const uint8_t *qh = p + 128;
                const int8_t  *sc = (const int8_t *)(p + 192);
                uint16_t dh; memcpy(&dh, p + 208, 2);
                float d = fp16_to_f32(dh);
                float *y = dst + b * 256;
                for (int k = 0; k < 256; k += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
        default:
            fprintf(stderr, "dequant_row: unsupported type %u\n", tt);
            exit(1);
    }
}

// ============================================================================
// M5-Native Quantizers: Q8_0, Q4_0, and ALS-optimal Q2_G128 (2.25 bpw)
// ============================================================================
static void quantize_row_q8_0(const float *x, m5_block_q8_0 *y, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float *v = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) { float a = fabsf(v[j]); if (a > amax) amax = a; }
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        y[b].d = f32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            int q = (int)lrintf(v[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[b].qs[j] = (int8_t)q;
        }
    }
}

static void quantize_row_q4_0(const float *x, m5_block_q4_0 *y, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float *v = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) { float a = fabsf(v[j]); if (a > amax) amax = a; }
        float d = amax / 7.5f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        y[b].d = f32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            int q0 = (int)floorf(v[j]      * id + 8.5f);
            int q1 = (int)floorf(v[j + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            y[b].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

// MSE-optimal 4-level asymmetric scalar quantization over 128 weights via
// clipped initialization + 4 iterations of Alternating Least Squares (closed-form 2x2 OLS).
// Cuts 2-bit quantization MSE by ~35-50% compared to naive min-max!
static void quantize_row_q2_g128(const float *x, m5_block_q2_g128 *y, int64_t n) {
    int64_t nb = n / 128;
    uint8_t q[128];
    for (int64_t b = 0; b < nb; ++b) {
        const float *v = x + b * 128;
        float sum_x = 0.0f, sum_x2 = 0.0f;
        for (int j = 0; j < 128; ++j) {
            sum_x  += v[j];
            sum_x2 += v[j] * v[j];
        }
        float mean = sum_x * (1.0f / 128.0f);
        float var  = sum_x2 * (1.0f / 128.0f) - mean * mean;
        if (var < 1e-18f) {
            y[b].d = 0;
            y[b].m = f32_to_fp16(mean);
            memset(y[b].qs, 0, 32);
            continue;
        }
        float std = sqrtf(var);
        // Gaussian-optimal Lloyd-Max initial span for 2-bit: ~[-1.51*std, +1.51*std] -> step ~1.0*std
        float m = mean - 1.5f * std;
        float d = std;

        for (int it = 0; it < 4; ++it) {
            float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            float sq = 0.0f, sq2 = 0.0f, sqx = 0.0f;
            for (int j = 0; j < 128; ++j) {
                int qi = (int)floorf((v[j] - m) * inv_d + 0.5f);
                if (qi < 0) qi = 0; else if (qi > 3) qi = 3;
                q[j] = (uint8_t)qi;
                float qf = (float)qi;
                sq  += qf;
                sq2 += qf * qf;
                sqx += qf * v[j];
            }
            float det = 128.0f * sq2 - sq * sq;
            if (det > 1e-6f) {
                d = (128.0f * sqx - sq * sum_x) / det;
                m = (sum_x - d * sq) * (1.0f / 128.0f);
                if (d < 0.0f) d = 0.0f;
            }
        }

        // Quantize final scale/min to fp16 and re-assign q using exact fp16 scale/min
        uint16_t dh = f32_to_fp16(d);
        uint16_t mh = f32_to_fp16(m);
        float df = fp16_to_f32(dh);
        float mf = fp16_to_f32(mh);
        float inv_d = (df > 1e-12f) ? (1.0f / df) : 0.0f;
        y[b].d = dh;
        y[b].m = mh;

        for (int l = 0; l < 32; ++l) {
            uint8_t packed = 0;
            for (int k = 0; k < 4; ++k) {
                int qi = (int)floorf((v[l * 4 + k] - mf) * inv_d + 0.5f);
                if (qi < 0) qi = 0; else if (qi > 3) qi = 3;
                packed |= (uint8_t)(qi << (2 * k));
            }
            y[b].qs[l] = packed;
        }
    }
}

// ============================================================================
// Minimal GGUF v3 Parser
// ============================================================================
typedef struct {
    char     name[128];
    uint32_t ndim;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t offset;       // relative to data_start
    uint64_t n_elems;
    uint64_t src_bytes;
} gguf_tensor_t;

typedef struct {
    int            fd;
    uint64_t       file_size;
    uint64_t       data_start;
    uint32_t       n_tensors;
    gguf_tensor_t *tensors;

    // Extracted PLE metadata
    uint64_t ple_multipliers[Q4_PLE_NGRAM_SIZE];
    uint32_t ple_head_offsets[Q4_PLE_NUM_HEADS];
    uint32_t ple_head_vocab_sizes[Q4_PLE_NUM_HEADS];

    // Extracted tokenizer metadata
    uint32_t  n_vocab;
    char     *tok_blob;
    uint64_t  tok_blob_len;
    uint32_t *tok_lens;

    uint32_t  n_merges;
    char     *merge_blob;
    uint64_t  merge_blob_len;
    uint32_t *merge_lens;

    uint32_t  bos_id;
    uint32_t  eos_id;
    uint32_t  pad_id;
} gguf_file_t;

static void read_exact(int fd, void *buf, size_t n, uint64_t *off) {
    uint8_t *p = (uint8_t *)buf;
    size_t left = n;
    while (left > 0) {
        ssize_t r = pread(fd, p, left, (off_t)*off);
        if (r <= 0) { perror("pread gguf"); exit(1); }
        p += r; *off += (uint64_t)r; left -= (size_t)r;
    }
}

static char *read_gguf_str(int fd, uint64_t *off, uint64_t *out_len) {
    uint64_t len = 0;
    read_exact(fd, &len, 8, off);
    char *s = (char *)malloc(len + 1);
    if (len > 0) read_exact(fd, s, len, off);
    s[len] = '\0';
    if (out_len) *out_len = len;
    return s;
}

static size_t gguf_scalar_size(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: fprintf(stderr, "Bad GGUF kv type %u\n", vt); exit(1);
    }
}

static void skip_gguf_val(int fd, uint64_t *off, uint32_t vt) {
    if (vt == 8) {
        uint64_t len = 0; read_exact(fd, &len, 8, off); *off += len;
    } else if (vt == 9) {
        uint32_t et = 0; uint64_t ln = 0;
        read_exact(fd, &et, 4, off);
        read_exact(fd, &ln, 8, off);
        if (et == 8) {
            for (uint64_t i = 0; i < ln; ++i) {
                uint64_t sl = 0; read_exact(fd, &sl, 8, off); *off += sl;
            }
        } else {
            *off += ln * gguf_scalar_size(et);
        }
    } else {
        *off += gguf_scalar_size(vt);
    }
}

static void read_string_array_blob(int fd, uint64_t *off, uint64_t ln,
                                   uint32_t **out_lens, char **out_blob, uint64_t *out_blob_len) {
    uint32_t *lens = (uint32_t *)malloc(sizeof(uint32_t) * ln);
    uint64_t cap = ln * 16 + 1024;
    char *blob = (char *)malloc(cap);
    uint64_t used = 0;
    for (uint64_t i = 0; i < ln; ++i) {
        uint64_t sl = 0;
        read_exact(fd, &sl, 8, off);
        lens[i] = (uint32_t)sl;
        if (used + sl + 1 > cap) {
            while (used + sl + 1 > cap) cap *= 2;
            blob = (char *)realloc(blob, cap);
        }
        if (sl > 0) read_exact(fd, blob + used, sl, off);
        blob[used + sl] = '\0';
        used += sl + 1;
    }
    *out_lens = lens;
    *out_blob = blob;
    *out_blob_len = used;
}

static int gguf_open(gguf_file_t *g, const char *path, int load_vocab) {
    memset(g, 0, sizeof(*g));
    g->bos_id = Q4_PAD_TOKEN_ID;
    g->eos_id = Q4_EOS_TOKEN_ID;
    g->pad_id = Q4_PAD_TOKEN_ID;

    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) { perror("open gguf"); return -1; }
    struct stat st; fstat(g->fd, &st);
    g->file_size = (uint64_t)st.st_size;

    uint64_t off = 0;
    char magic[4]; read_exact(g->fd, magic, 4, &off);
    if (memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "%s is not a GGUF file\n", path);
        return -1;
    }
    uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
    read_exact(g->fd, &ver, 4, &off);
    read_exact(g->fd, &nt, 8, &off);
    read_exact(g->fd, &nkv, 8, &off);

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        char *key = read_gguf_str(g->fd, &off, NULL);
        uint32_t vt = 0; read_exact(g->fd, &vt, 4, &off);

        if (strcmp(key, "general.alignment") == 0 && vt == 4) {
            uint32_t al = 32; read_exact(g->fd, &al, 4, &off); alignment = al;
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0 && vt == 4) {
            read_exact(g->fd, &g->eos_id, 4, &off);
        } else if (strcmp(key, "tokenizer.ggml.padding_token_id") == 0 && vt == 4) {
            read_exact(g->fd, &g->pad_id, 4, &off);
        } else if (strcmp(key, "qwen4exp.ple.layer_multipliers") == 0 && vt == 9) {
            uint32_t et; uint64_t ln; read_exact(g->fd, &et, 4, &off); read_exact(g->fd, &ln, 8, &off);
            for (uint64_t j = 0; j < ln; ++j) {
                uint64_t v = 0; read_exact(g->fd, &v, 8, &off);
                if (j < Q4_PLE_NGRAM_SIZE) g->ple_multipliers[j] = v;
            }
        } else if (strcmp(key, "qwen4exp.ple.head_offsets") == 0 && vt == 9) {
            uint32_t et; uint64_t ln; read_exact(g->fd, &et, 4, &off); read_exact(g->fd, &ln, 8, &off);
            for (uint64_t j = 0; j < ln; ++j) {
                uint64_t v = 0; read_exact(g->fd, &v, 8, &off);
                if (j < Q4_PLE_NUM_HEADS) g->ple_head_offsets[j] = (uint32_t)v;
            }
        } else if (strcmp(key, "qwen4exp.ple.head_vocab_sizes") == 0 && vt == 9) {
            uint32_t et; uint64_t ln; read_exact(g->fd, &et, 4, &off); read_exact(g->fd, &ln, 8, &off);
            for (uint64_t j = 0; j < ln; ++j) {
                uint64_t v = 0; read_exact(g->fd, &v, 8, &off);
                if (j < Q4_PLE_NUM_HEADS) g->ple_head_vocab_sizes[j] = (uint32_t)v;
            }
        } else if (load_vocab && strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == 9) {
            uint32_t et; uint64_t ln; read_exact(g->fd, &et, 4, &off); read_exact(g->fd, &ln, 8, &off);
            g->n_vocab = (uint32_t)ln;
            read_string_array_blob(g->fd, &off, ln, &g->tok_lens, &g->tok_blob, &g->tok_blob_len);
        } else if (load_vocab && strcmp(key, "tokenizer.ggml.merges") == 0 && vt == 9) {
            uint32_t et; uint64_t ln; read_exact(g->fd, &et, 4, &off); read_exact(g->fd, &ln, 8, &off);
            g->n_merges = (uint32_t)ln;
            read_string_array_blob(g->fd, &off, ln, &g->merge_lens, &g->merge_blob, &g->merge_blob_len);
        } else {
            skip_gguf_val(g->fd, &off, vt);
        }
        free(key);
    }

    g->n_tensors = (uint32_t)nt;
    g->tensors = (gguf_tensor_t *)calloc(nt, sizeof(gguf_tensor_t));
    for (uint64_t i = 0; i < nt; ++i) {
        char *name = read_gguf_str(g->fd, &off, NULL);
        strncpy(g->tensors[i].name, name, sizeof(g->tensors[i].name) - 1);
        free(name);
        read_exact(g->fd, &g->tensors[i].ndim, 4, &off);
        uint64_t ne = 1;
        for (uint32_t d = 0; d < g->tensors[i].ndim; ++d) {
            read_exact(g->fd, &g->tensors[i].dims[d], 8, &off);
            ne *= g->tensors[i].dims[d];
        }
        read_exact(g->fd, &g->tensors[i].ggml_type, 4, &off);
        read_exact(g->fd, &g->tensors[i].offset, 8, &off);
        g->tensors[i].n_elems   = ne;
        g->tensors[i].src_bytes = ggml_row_bytes(g->tensors[i].ggml_type, ne);
    }

    g->data_start = (off + alignment - 1) & ~(alignment - 1);
    return 0;
}

// ============================================================================
// Target M5 Quantization Policy (Default: Q2_G128 MoE for Apple M5 16 GB RAM)
// ============================================================================
static m5_dtype_t g_exp_dtype   = M5_DTYPE_Q2_G128; // --quant q2 (default) | q4 | q8
static m5_dtype_t g_dense_dtype = M5_DTYPE_Q4_0;    // --dense-q8 or --quant q8 -> Q8_0

static m5_dtype_t choose_target_dtype(const char *name, uint32_t ggml_type) {
    (void)ggml_type;
    // 1. All 1D tensors, norms, biases, conv1d, ssm_a, and MoE routers stay F32
    if (strstr(name, "norm") || strstr(name, ".bias") || strstr(name, "conv1d") ||
        strstr(name, "ssm_a") || strstr(name, "ffn_gate_inp")) {
        return M5_DTYPE_F32;
    }
    // 2. Routed MoE experts (32.2B params = 92% of model)
    //    q2 -> Q2_G128 (2.25 bpw = 9.06 GB, fits 16 GB M5 Air)
    //    q4 -> Q4_0    (4.50 bpw = 18.1 GB, for 24-32+ GB Macs)
    //    q8 -> Q8_0    (8.50 bpw = 34.2 GB, for 48-64+ GB Macs)
    if (strstr(name, "_exps.")) {
        return g_exp_dtype;
    }
    // 3. Sensitive small projections -> always Q8_0 (high accuracy, tiny footprint)
    if (strstr(name, "hc_attn_down_inject") || strstr(name, "hc_ffn_down_inject") ||
        strstr(name, "output_hc_") || strstr(name, "nextn.hc_head_") ||
        strstr(name, "nextn.eh_proj") || strstr(name, "ssm_beta_alpha") ||
        strstr(name, "attn_k.") || strstr(name, "attn_v.") ||
        strstr(name, "indexer.") || strstr(name, "ple_key") || strstr(name, "ple_value")) {
        return M5_DTYPE_Q8_0;
    }
    // 4. All other dense matrices (attn_qkv_gate, ssm_out, attn_q, attn_output,
    //    hc_*_up, shared experts, output.weight) -> Q4_0 (default) or Q8_0 (--dense-q8 / --quant q8)
    return g_dense_dtype;
}

// Multi-threaded row conversion worker for a single tensor
typedef struct {
    int            src_fd;
    uint64_t       src_base;
    uint32_t       src_type;
    m5_dtype_t     dst_type;
    int64_t        row_elems;
    int64_t        row_start;
    int64_t        row_end;
    uint8_t       *dst_buf;
    size_t         src_row_bytes;
    size_t         dst_row_bytes;
} conv_job_t;

static void *conv_worker(void *arg) {
    conv_job_t *j = (conv_job_t *)arg;
    uint8_t *raw = (uint8_t *)malloc(j->src_row_bytes);
    float   *tmp = (float *)malloc((size_t)j->row_elems * sizeof(float));

    for (int64_t r = j->row_start; r < j->row_end; ++r) {
        uint64_t off = j->src_base + (uint64_t)r * j->src_row_bytes;
        uint8_t *dst = j->dst_buf + (size_t)r * j->dst_row_bytes;

        ssize_t got = pread(j->src_fd, raw, j->src_row_bytes, (off_t)off);
        if (got != (ssize_t)j->src_row_bytes) { perror("pread tensor row"); exit(1); }

        // Fast-path passthrough when source and target formats match identically
        if ((j->src_type == GGML_T_F32 && j->dst_type == M5_DTYPE_F32) ||
            (j->src_type == GGML_T_Q8_0 && j->dst_type == M5_DTYPE_Q8_0) ||
            (j->src_type == GGML_T_Q4_0 && j->dst_type == M5_DTYPE_Q4_0)) {
            memcpy(dst, raw, j->dst_row_bytes);
            continue;
        }

        dequant_row(j->src_type, raw, tmp, j->row_elems);

        switch (j->dst_type) {
            case M5_DTYPE_F32:
                memcpy(dst, tmp, j->dst_row_bytes);
                break;
            case M5_DTYPE_Q8_0:
                quantize_row_q8_0(tmp, (m5_block_q8_0 *)dst, j->row_elems);
                break;
            case M5_DTYPE_Q4_0:
                quantize_row_q4_0(tmp, (m5_block_q4_0 *)dst, j->row_elems);
                break;
            case M5_DTYPE_Q2_G128:
                quantize_row_q2_g128(tmp, (m5_block_q2_g128 *)dst, j->row_elems);
                break;
            default:
                fprintf(stderr, "Unsupported target dtype %d\n", j->dst_type);
                exit(1);
        }
    }
    free(raw);
    free(tmp);
    return NULL;
}

static void write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t left = n;
    while (left > 0) {
        ssize_t w = write(fd, p, left);
        if (w <= 0) { perror("write"); exit(1); }
        p += w; left -= (size_t)w;
    }
}

static void write_padding(int fd, uint64_t *cur_off, uint64_t align) {
    uint64_t rem = (*cur_off) % align;
    if (rem == 0) return;
    uint64_t pad = align - rem;
    uint8_t zeros[4096] = {0};
    while (pad > 0) {
        size_t chunk = pad > sizeof(zeros) ? sizeof(zeros) : (size_t)pad;
        write_all(fd, zeros, chunk);
        *cur_off += chunk;
        pad -= chunk;
    }
}

static void pack_vocab(const gguf_file_t *g, const char *out_path) {
    FILE *f = fopen(out_path, "wb");
    if (!f) { perror("open vocab out"); exit(1); }
    m5_vocab_header_t hdr = {
        .magic    = M5_VOCAB_MAGIC,
        .version  = 1,
        .n_vocab  = g->n_vocab,
        .n_merges = g->n_merges,
        .bos_id   = g->bos_id,
        .eos_id   = g->eos_id,
        .pad_id   = g->pad_id,
        .reserved = 0
    };
    fwrite(&hdr, sizeof(hdr), 1, f);
    fwrite(&g->tok_blob_len, sizeof(uint64_t), 1, f);
    fwrite(&g->merge_blob_len, sizeof(uint64_t), 1, f);
    fwrite(g->tok_lens, sizeof(uint32_t), g->n_vocab, f);
    fwrite(g->tok_blob, 1, g->tok_blob_len, f);
    if (g->n_merges > 0) {
        fwrite(g->merge_lens, sizeof(uint32_t), g->n_merges, f);
        fwrite(g->merge_blob, 1, g->merge_blob_len, f);
    }
    fclose(f);
    printf("[pack_m5] Wrote %s (vocab=%u, merges=%u, eos=%u)\n",
           out_path, g->n_vocab, g->n_merges, g->eos_id);
}

static inline uint8_t nearest_iq4nl(float v, float d) {
    uint8_t best = 0;
    float best_err = 1e30f;
    for (int k = 0; k < 16; ++k) {
        float err = fabsf(v - d * (float)KVALUES_IQ4NL[k]);
        if (err < best_err) { best_err = err; best = (uint8_t)k; }
    }
    return best;
}

static void quantize_row_iq4_nl(const float *x, uint8_t *dst, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float *xb = x + b * 32;
        float max_pos = 0.0f, max_neg = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (xb[j] > max_pos) max_pos = xb[j];
            if (-xb[j] > max_neg) max_neg = -xb[j];
        }
        float d = fmaxf(max_neg / 127.0f, max_pos / 113.0f);
        uint16_t dh = f32_to_fp16(d);
        float d_h = fp16_to_f32(dh);
        uint8_t *p = dst + b * 18;
        memcpy(p, &dh, 2);
        uint8_t *qs = p + 2;
        for (int j = 0; j < 16; ++j) {
            uint8_t q0 = (d_h > 0.0f) ? nearest_iq4nl(xb[j],      d_h) : 8;
            uint8_t q1 = (d_h > 0.0f) ? nearest_iq4nl(xb[j + 16], d_h) : 8;
            qs[j] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
}

static void pack_embed(const gguf_file_t *g, const gguf_tensor_t *t, const char *out_path) {
    int out_fd = open(out_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) { perror("open embed out"); exit(1); }
    uint64_t dst_row_bytes = ggml_row_bytes(GGML_T_IQ4_NL, t->dims[0]);
    m5_embed_header_t hdr = {
        .magic       = M5_EMBED_MAGIC,
        .version     = 1,
        .dtype       = M5_DTYPE_IQ4_NL,
        .hidden_size = (uint32_t)t->dims[0],
        .vocab_size  = t->dims[1],
        .row_bytes   = dst_row_bytes,
        .data_offset = 4096
    };
    uint8_t page[4096] = {0};
    memcpy(page, &hdr, sizeof(hdr));
    write_all(out_fd, page, 4096);

    uint64_t total_out_bytes = dst_row_bytes * t->dims[1];
    if (t->ggml_type == GGML_T_IQ4_NL) {
        // Fast zero-conversion stream copy when source is already IQ4_NL
        const size_t chunk_sz = 16 * 1024 * 1024;
        uint8_t *buf = (uint8_t *)malloc(chunk_sz);
        uint64_t left = t->src_bytes;
        uint64_t src_off = g->data_start + t->offset;
        while (left > 0) {
            size_t n = left > chunk_sz ? chunk_sz : (size_t)left;
            ssize_t r = pread(g->fd, buf, n, (off_t)src_off);
            if (r != (ssize_t)n) { perror("pread embed"); exit(1); }
            write_all(out_fd, buf, n);
            src_off += n; left -= n;
        }
        free(buf);
    } else {
        // Convert any GGUF embedding dtype (Q4_K, Q6_K, Q8_0, BF16, F16, F32) -> IQ4_NL!
        printf("[pack_m5] Converting token_embd.weight (ggml_type=%u) -> IQ4_NL...\n", t->ggml_type);
        size_t src_row_bytes = ggml_row_bytes(t->ggml_type, t->dims[0]);
        uint8_t *src_row = (uint8_t *)malloc(src_row_bytes);
        uint8_t *dst_row = (uint8_t *)malloc(dst_row_bytes);
        float   *tmp_f32 = (float   *)malloc((size_t)t->dims[0] * sizeof(float));
        uint64_t src_off = g->data_start + t->offset;
        for (uint64_t r = 0; r < t->dims[1]; ++r) {
            ssize_t got = pread(g->fd, src_row, src_row_bytes, (off_t)(src_off + r * src_row_bytes));
            if (got != (ssize_t)src_row_bytes) { perror("pread embed row"); exit(1); }
            dequant_row(t->ggml_type, src_row, tmp_f32, (int64_t)t->dims[0]);
            quantize_row_iq4_nl(tmp_f32, dst_row, (int64_t)t->dims[0]);
            write_all(out_fd, dst_row, dst_row_bytes);
        }
        free(src_row);
        free(dst_row);
        free(tmp_f32);
    }
    close(out_fd);
    printf("[pack_m5] Wrote %s (%.2f MB, row_bytes=%llu, F_NOCACHE ready)\n",
           out_path, (double)total_out_bytes / 1e6, (unsigned long long)hdr.row_bytes);
}

static void pack_engram(const gguf_file_t *core_g, const char *engram_gguf_path, const char *out_path) {
    gguf_file_t eg;
    if (gguf_open(&eg, engram_gguf_path, 0) != 0) exit(1);
    const gguf_tensor_t *t = NULL;
    for (uint32_t i = 0; i < eg.n_tensors; ++i) {
        if (strcmp(eg.tensors[i].name, "per_layer_token_embd.weight") == 0) {
            t = &eg.tensors[i];
            break;
        }
    }
    if (!t) {
        fprintf(stderr, "per_layer_token_embd.weight not found in %s\n", engram_gguf_path);
        exit(1);
    }
    if (t->ggml_type != GGML_T_IQ4_NL) {
        fprintf(stderr, "Expected IQ4_NL engram table, got type %u\n", t->ggml_type);
        exit(1);
    }

    int out_fd = open(out_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) { perror("open engram out"); exit(1); }
    fcntl(out_fd, F_NOCACHE, 1);

    m5_engram_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic       = M5_ENGRAM_MAGIC;
    hdr.version     = 1;
    hdr.dtype       = M5_DTYPE_IQ4_NL;
    hdr.head_dim    = (uint32_t)t->dims[0];
    hdr.n_rows      = t->dims[1];
    hdr.row_bytes   = ggml_row_bytes(GGML_T_IQ4_NL, t->dims[0]);
    hdr.data_offset = 4096;
    memcpy(hdr.ple_multipliers,      core_g->ple_multipliers,      sizeof(hdr.ple_multipliers));
    memcpy(hdr.ple_head_offsets,     core_g->ple_head_offsets,     sizeof(hdr.ple_head_offsets));
    memcpy(hdr.ple_head_vocab_sizes, core_g->ple_head_vocab_sizes, sizeof(hdr.ple_head_vocab_sizes));

    uint8_t page[4096] = {0};
    memcpy(page, &hdr, sizeof(hdr));
    write_all(out_fd, page, 4096);

    // Zero-RAM-bloat streaming copy in 64 MB chunks
    fcntl(eg.fd, F_NOCACHE, 1);
    const size_t chunk_sz = 64 * 1024 * 1024;
    uint8_t *buf = (uint8_t *)malloc(chunk_sz);
    uint64_t left = t->src_bytes;
    uint64_t src_off = eg.data_start + t->offset;
    double t0 = now_sec();
    while (left > 0) {
        size_t n = left > chunk_sz ? chunk_sz : (size_t)left;
        ssize_t r = pread(eg.fd, buf, n, (off_t)src_off);
        if (r != (ssize_t)n) { perror("pread engram"); exit(1); }
        write_all(out_fd, buf, n);
        src_off += n; left -= n;
    }
    uint64_t total_engram_bytes = t->src_bytes;
    free(buf);
    close(out_fd);
    close(eg.fd);
    free(eg.tensors);
    printf("[pack_m5] Wrote %s (%.2f GB, %llu rows x %llu B) in %.1fs\n",
           out_path, (double)total_engram_bytes / 1e9,
           (unsigned long long)hdr.n_rows, (unsigned long long)hdr.row_bytes,
           now_sec() - t0);
}

static void pack_mtp_only(const gguf_file_t *g, const char *out_path, double t_start) {
    m5_tensor_entry_t *entries = (m5_tensor_entry_t *)calloc(g->n_tensors + 4, sizeof(m5_tensor_entry_t));
    int *src_indices = (int *)malloc(sizeof(int) * (g->n_tensors + 4));
    uint32_t n_keep = 0;

    // Detect whether this GGUF uses blk.40.* (combined core GGUF) or blk.0.* (standalone MTP GGUF)
    int has_blk40 = 0;
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        if (strncmp(g->tensors[i].name, "blk.40.", 7) == 0) { has_blk40 = 1; break; }
    }
    const char *mtp_pfx = has_blk40 ? "blk.40." : "blk.0.";
    size_t mtp_pfx_len  = strlen(mtp_pfx);

    // Count how many tensors we will include (all blk.40.* / blk.0.* + optional nextn.* tensors)
    uint32_t max_keep = 0;
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        const char *nm = g->tensors[i].name;
        if (strncmp(nm, mtp_pfx, mtp_pfx_len) == 0 || strncmp(nm, "nextn.", 6) == 0) max_keep++;
    }
    uint64_t header_bytes = sizeof(m5_core_header_t) + (uint64_t)max_keep * sizeof(m5_tensor_entry_t);
    uint64_t data_offset  = (header_bytes + 16383ULL) & ~16383ULL;
    uint64_t cur_off      = data_offset;

    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        const gguf_tensor_t *t = &g->tensors[i];
        int is_mtp_blk = (strncmp(t->name, mtp_pfx, mtp_pfx_len) == 0);
        int is_nextn   = (strncmp(t->name, "nextn.", 6) == 0);
        if (!is_mtp_blk && !is_nextn) continue;

        // Pack single-layer blk.40 routed experts in Q4_0 (not Q2_G128!) for maximal MTP top-1 agreement!
        m5_dtype_t dt = strstr(t->name, "_exps.") ? M5_DTYPE_Q4_0 : choose_target_dtype(t->name, t->ggml_type);
        uint64_t nb = m5_tensor_nbytes(dt, t->n_elems);

        m5_tensor_entry_t *e = &entries[n_keep];
        if (is_mtp_blk && !has_blk40) {
            snprintf(e->name, sizeof(e->name), "blk.40.%s", t->name + mtp_pfx_len);
        } else {
            strncpy(e->name, t->name, sizeof(e->name) - 1);
        }
        e->dtype  = (uint32_t)dt;
        e->ndim   = t->ndim;
        for (uint32_t d = 0; d < 4; ++d) e->dims[d] = t->dims[d];
        e->offset = cur_off;
        e->nbytes = nb;

        cur_off = (cur_off + nb + M5_ALIGN_BYTES - 1) & ~(uint64_t)(M5_ALIGN_BYTES - 1);
        src_indices[n_keep] = (int)i;
        n_keep++;
    }

    printf("[pack_m5] Packing MTP file %s: %u tensors (%.2f MB)\n",
           out_path, n_keep, (double)cur_off / 1e6);

    int out_fd = open(out_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) { perror("open mtp out"); exit(1); }
    fcntl(out_fd, F_NOCACHE, 1);

    m5_core_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic       = M5_CORE_MAGIC;
    hdr.version     = M5_CORE_VERSION;
    hdr.n_tensors   = n_keep;
    hdr.data_offset = data_offset;
    hdr.total_bytes = cur_off;

    uint64_t written = 0;
    write_all(out_fd, &hdr, sizeof(hdr)); written += sizeof(hdr);
    write_all(out_fd, entries, sizeof(m5_tensor_entry_t) * n_keep); written += sizeof(m5_tensor_entry_t) * n_keep;
    write_padding(out_fd, &written, 16384);

    const int n_threads = 8;
    for (uint32_t k = 0; k < n_keep; ++k) {
        const gguf_tensor_t *t = &g->tensors[src_indices[k]];
        const m5_tensor_entry_t *e = &entries[k];

        int64_t row_elems = (int64_t)t->dims[0];
        int64_t n_rows    = (int64_t)(t->n_elems / (uint64_t)row_elems);
        size_t  src_rb    = ggml_row_bytes(t->ggml_type, (uint64_t)row_elems);
        size_t  dst_rb    = m5_tensor_nbytes((m5_dtype_t)e->dtype, (uint64_t)row_elems);

        uint8_t *dst_buf = (uint8_t *)malloc(e->nbytes);
        if (!dst_buf) { fprintf(stderr, "OOM allocating %llu bytes for %s\n", (unsigned long long)e->nbytes, e->name); exit(1); }

        int nt = (n_rows >= 32) ? n_threads : 1;
        pthread_t th[16];
        conv_job_t jobs[16];
        int64_t chunk = (n_rows + nt - 1) / nt;
        int launched = 0;
        for (int ti = 0; ti < nt; ++ti) {
            int64_t rs = ti * chunk;
            int64_t re = rs + chunk;
            if (re > n_rows) re = n_rows;
            if (rs >= re) break;
            jobs[launched] = (conv_job_t){
                .src_fd        = g->fd,
                .src_base      = g->data_start + t->offset,
                .src_type      = t->ggml_type,
                .dst_type      = (m5_dtype_t)e->dtype,
                .row_elems     = row_elems,
                .row_start     = rs,
                .row_end       = re,
                .dst_buf       = dst_buf,
                .src_row_bytes = src_rb,
                .dst_row_bytes = dst_rb
            };
            if (nt == 1) conv_worker(&jobs[0]);
            else pthread_create(&th[launched], NULL, conv_worker, &jobs[launched]);
            launched++;
        }
        if (nt > 1) {
            for (int ti = 0; ti < launched; ++ti) pthread_join(th[ti], NULL);
        }

        write_all(out_fd, dst_buf, e->nbytes);
        written += e->nbytes;
        write_padding(out_fd, &written, M5_ALIGN_BYTES);
        free(dst_buf);
    }
    close(out_fd);
    free(entries);
    free(src_indices);
    printf("[pack_m5] Wrote %s (%.2f MB) in %.1fs!\n", out_path, (double)written / 1e6, now_sec() - t_start);
}

int main(int argc, char **argv) {
    int mtp_only = 0;
    const char *pos_args[4] = {0};
    int n_pos = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mtp-only") == 0) {
            mtp_only = 1;
        } else if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
            const char *q = argv[++i];
            if (strcmp(q, "q2") == 0 || strcmp(q, "2") == 0) {
                g_exp_dtype = M5_DTYPE_Q2_G128; g_dense_dtype = M5_DTYPE_Q4_0;
            } else if (strcmp(q, "q4") == 0 || strcmp(q, "4") == 0) {
                g_exp_dtype = M5_DTYPE_Q4_0;    g_dense_dtype = M5_DTYPE_Q4_0;
            } else if (strcmp(q, "q8") == 0 || strcmp(q, "8") == 0) {
                g_exp_dtype = M5_DTYPE_Q8_0;    g_dense_dtype = M5_DTYPE_Q8_0;
            } else {
                fprintf(stderr, "Unknown --quant '%s' (expected q2, q4, or q8)\n", q);
                return 1;
            }
        } else if (strcmp(argv[i], "--dense-q8") == 0) {
            g_dense_dtype = M5_DTYPE_Q8_0;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            n_pos = 0; break;
        } else if (n_pos < 4) {
            pos_args[n_pos++] = argv[i];
        }
    }

    if (mtp_only && n_pos == 2) {
        double t_start = now_sec();
        gguf_file_t g;
        if (gguf_open(&g, pos_args[0], 0) != 0) return 1;
        fcntl(g.fd, F_NOCACHE, 1);
        char path[1024];
        snprintf(path, sizeof(path), "%s/qwen4_mtp.m5bin", pos_args[1]);
        pack_mtp_only(&g, path, t_start);
        close(g.fd);
        free(g.tensors);
        return 0;
    }
    if (n_pos < 3) {
        fprintf(stderr,
            "Usage: %s [--quant q2|q4|q8] [--dense-q8] <core.gguf> <engram.gguf> <out_dir>\n"
            "   or: %s --mtp-only <core.gguf> <out_dir>\n\n"
            "Quantization presets:\n"
            "  --quant q2   (default, 10.56 GB) Q2_G128 MoE + Q4_0 dense + Q8_0 critical (fits 16 GB M5 Air)\n"
            "  --quant q4   (~19.6 GB)          Q4_0 MoE + Q4_0 dense + Q8_0 critical (24-32+ GB Macs)\n"
            "  --quant q8   (~37.1 GB)          Q8_0 MoE + Q8_0 dense (48-64+ GB Macs; use Q8_0/BF16 GGUF)\n"
            "  --dense-q8   (~11.8 GB)          Keep Q2_G128 MoE, upgrade dense projections to Q8_0\n",
            argv[0], argv[0]);
        return 1;
    }
    const char *core_gguf   = pos_args[0];
    const char *engram_gguf = pos_args[1];
    const char *out_dir     = pos_args[2];
    printf("[pack_m5] Quantization policy: MoE experts=%s, dense=%s, critical=Q8_0\n",
           g_exp_dtype == M5_DTYPE_Q8_0 ? "Q8_0" : (g_exp_dtype == M5_DTYPE_Q4_0 ? "Q4_0" : "Q2_G128"),
           g_dense_dtype == M5_DTYPE_Q8_0 ? "Q8_0" : "Q4_0");

    double t_start = now_sec();
    gguf_file_t g;
    if (gguf_open(&g, core_gguf, 1) != 0) return 1;
    fcntl(g.fd, F_NOCACHE, 1);

    printf("[pack_m5] Loaded GGUF header: %u tensors, vocab=%u, merges=%u\n",
           g.n_tensors, g.n_vocab, g.n_merges);

    // 1. Write vocab
    char path[1024];
    snprintf(path, sizeof(path), "%s/qwen4_vocab.bin", out_dir);
    pack_vocab(&g, path);

    // 2. Write token_embd.weight to qwen4_embed.bin
    for (uint32_t i = 0; i < g.n_tensors; ++i) {
        if (strcmp(g.tensors[i].name, "token_embd.weight") == 0) {
            snprintf(path, sizeof(path), "%s/qwen4_embed.bin", out_dir);
            pack_embed(&g, &g.tensors[i], path);
            break;
        }
    }

    // 3. Plan qwen4_core.m5bin layout (skip blk.40.* MTP and token_embd.weight)
    m5_tensor_entry_t *entries = (m5_tensor_entry_t *)calloc(g.n_tensors, sizeof(m5_tensor_entry_t));
    int *src_indices = (int *)malloc(sizeof(int) * g.n_tensors);
    uint32_t n_keep = 0;

    uint64_t header_bytes = sizeof(m5_core_header_t) + (uint64_t)g.n_tensors * sizeof(m5_tensor_entry_t);
    uint64_t data_offset  = (header_bytes + 16383ULL) & ~16383ULL;
    uint64_t cur_off      = data_offset;
    uint64_t total_exps = 0, total_dense = 0;

    for (uint32_t i = 0; i < g.n_tensors; ++i) {
        const gguf_tensor_t *t = &g.tensors[i];
        if (strncmp(t->name, "blk.40.", 7) == 0) continue; // drop 2B MTP block
        if (strcmp(t->name, "token_embd.weight") == 0) continue; // streamed via qwen4_embed.bin
        if (strcmp(t->name, "per_layer_token_embd.weight") == 0) continue; // streamed via qwen4_engram.bin!

        m5_dtype_t dt = choose_target_dtype(t->name, t->ggml_type);
        uint64_t nb = m5_tensor_nbytes(dt, t->n_elems);

        m5_tensor_entry_t *e = &entries[n_keep];
        strncpy(e->name, t->name, sizeof(e->name) - 1);
        e->dtype  = (uint32_t)dt;
        e->ndim   = t->ndim;
        for (uint32_t d = 0; d < 4; ++d) e->dims[d] = t->dims[d];
        e->offset = cur_off;
        e->nbytes = nb;

        if (strstr(t->name, "_exps.")) total_exps += nb;
        else total_dense += nb;

        cur_off = (cur_off + nb + M5_ALIGN_BYTES - 1) & ~(uint64_t)(M5_ALIGN_BYTES - 1);
        src_indices[n_keep] = (int)i;
        n_keep++;
    }

    printf("[pack_m5] Planned %u GPU tensors: total=%.2f GB (experts=%.2f GB Q2_G128, dense=%.2f GB)\n",
           n_keep, (double)cur_off / 1e9, (double)total_exps / 1e9, (double)total_dense / 1e9);

    snprintf(path, sizeof(path), "%s/qwen4_core.m5bin", out_dir);
    int out_fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) { perror("open core out"); return 1; }
    fcntl(out_fd, F_NOCACHE, 1);

    m5_core_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic       = M5_CORE_MAGIC;
    hdr.version     = M5_CORE_VERSION;
    hdr.n_tensors   = n_keep;
    hdr.data_offset = data_offset;
    hdr.total_bytes = cur_off;
    memcpy(hdr.ple_multipliers,      g.ple_multipliers,      sizeof(hdr.ple_multipliers));
    memcpy(hdr.ple_head_offsets,     g.ple_head_offsets,     sizeof(hdr.ple_head_offsets));
    memcpy(hdr.ple_head_vocab_sizes, g.ple_head_vocab_sizes, sizeof(hdr.ple_head_vocab_sizes));

    uint64_t written = 0;
    write_all(out_fd, &hdr, sizeof(hdr)); written += sizeof(hdr);
    write_all(out_fd, entries, sizeof(m5_tensor_entry_t) * n_keep); written += sizeof(m5_tensor_entry_t) * n_keep;
    write_padding(out_fd, &written, 16384);

    const int n_threads = 8;
    for (uint32_t k = 0; k < n_keep; ++k) {
        const gguf_tensor_t *t = &g.tensors[src_indices[k]];
        const m5_tensor_entry_t *e = &entries[k];

        int64_t row_elems = (int64_t)t->dims[0];
        int64_t n_rows    = (int64_t)(t->n_elems / (uint64_t)row_elems);
        size_t  src_rb    = ggml_row_bytes(t->ggml_type, (uint64_t)row_elems);
        size_t  dst_rb    = m5_tensor_nbytes((m5_dtype_t)e->dtype, (uint64_t)row_elems);

        uint8_t *dst_buf = (uint8_t *)malloc(e->nbytes);
        if (!dst_buf) { fprintf(stderr, "OOM allocating %llu bytes for %s\n", (unsigned long long)e->nbytes, t->name); exit(1); }

        int nt = (n_rows >= 32) ? n_threads : 1;
        pthread_t th[16];
        conv_job_t jobs[16];
        int64_t chunk = (n_rows + nt - 1) / nt;
        int launched = 0;
        for (int ti = 0; ti < nt; ++ti) {
            int64_t rs = ti * chunk;
            int64_t re = rs + chunk;
            if (re > n_rows) re = n_rows;
            if (rs >= re) break;
            jobs[launched] = (conv_job_t){
                .src_fd        = g.fd,
                .src_base      = g.data_start + t->offset,
                .src_type      = t->ggml_type,
                .dst_type      = (m5_dtype_t)e->dtype,
                .row_elems     = row_elems,
                .row_start     = rs,
                .row_end       = re,
                .dst_buf       = dst_buf,
                .src_row_bytes = src_rb,
                .dst_row_bytes = dst_rb
            };
            if (nt == 1) {
                conv_worker(&jobs[0]);
            } else {
                pthread_create(&th[launched], NULL, conv_worker, &jobs[launched]);
            }
            launched++;
        }
        if (nt > 1) {
            for (int ti = 0; ti < launched; ++ti) pthread_join(th[ti], NULL);
        }

        write_all(out_fd, dst_buf, e->nbytes);
        written += e->nbytes;
        write_padding(out_fd, &written, M5_ALIGN_BYTES);
        free(dst_buf);

        if ((k + 1) % 50 == 0 || k + 1 == n_keep) {
            printf("\r[pack_m5] Packed %u / %u tensors (%.2f GB, %.1fs)...",
                   k + 1, n_keep, (double)written / 1e9, now_sec() - t_start);
            fflush(stdout);
        }
    }
    printf("\n");
    close(out_fd);

    // 4. Pack 20B Engram table (11.52 GB) if provided
    if (strcmp(engram_gguf, "-") != 0) {
        snprintf(path, sizeof(path), "%s/qwen4_engram.bin", out_dir);
        pack_engram(&g, engram_gguf, path);
    }

    printf("[pack_m5] Done in %.1fs!\n", now_sec() - t_start);
    return 0;
}
