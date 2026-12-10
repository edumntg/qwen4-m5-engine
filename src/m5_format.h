#ifndef QWEN4_M5_FORMAT_H
#define QWEN4_M5_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Qwen4-35B-A3B (+ 20B Engram) Fixed Architecture Constants
// One model, one chip (Apple M5, 16 GB Unified Memory, Metal 4)
// ============================================================================
#define Q4_NUM_LAYERS            40
#define Q4_HIDDEN_SIZE           2048
#define Q4_VOCAB_SIZE            248320
#define Q4_HC_COUNT              4
#define Q4_HC_DIM                (Q4_HC_COUNT * Q4_HIDDEN_SIZE)   // 8192
#define Q4_HC_LOWRANK            256
#define Q4_RMS_EPS               1e-6f

// MoE FFN
#define Q4_NUM_EXPERTS           256
#define Q4_NUM_EXPERTS_PER_TOK   8
#define Q4_MOE_INTER_SIZE        512
#define Q4_SHARED_INTER_SIZE     512

// Gated DeltaNet (30 layers: il % 4 != 3)
#define Q4_GDN_K_HEADS           16
#define Q4_GDN_V_HEADS           32
#define Q4_GDN_HEAD_DIM          128
#define Q4_GDN_KEY_DIM           (Q4_GDN_K_HEADS * Q4_GDN_HEAD_DIM) // 2048
#define Q4_GDN_VAL_DIM           (Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM) // 4096
#define Q4_GDN_CONV_DIM          (Q4_GDN_KEY_DIM * 2 + Q4_GDN_VAL_DIM) // 8192
#define Q4_GDN_CONV_KERNEL       4

// QSA Sparse Attention (10 layers: il % 4 == 3)
#define Q4_QSA_Q_HEADS           16
#define Q4_QSA_KV_HEADS          2
#define Q4_QSA_HEAD_DIM          256
#define Q4_QSA_ROPE_DIM          64
#define Q4_QSA_ROPE_THETA        10000000.0f
#define Q4_QSA_IDX_HEADS         4
#define Q4_QSA_IDX_HEAD_DIM      128
#define Q4_QSA_COMPRESS_RATIO    4
#define Q4_QSA_BUDGET            2048   // 512 blocks of 4 tokens

// Layer 1 (0-indexed) Engram / Per-Layer N-gram Embedding (PLE)
#define Q4_PLE_LAYER_ID          1
#define Q4_PLE_NGRAM_SIZE        3
#define Q4_PLE_HEADS_PER_NGRAM   8
#define Q4_PLE_NUM_HEADS         16     // (3 - 1) * 8
#define Q4_PLE_HEAD_DIM          128    // 16 * 128 = 2048
#define Q4_PLE_CONV_KERNEL       4
#define Q4_PLE_CONV_DILATION     3
#define Q4_PLE_CONV_HIST         ((Q4_PLE_CONV_KERNEL - 1) * Q4_PLE_CONV_DILATION) // 9
#define Q4_PLE_EOS_TOKEN_ID      248044
#define Q4_PLE_IMAGE_TOKEN_ID    248056
#define Q4_EOS_TOKEN_ID          248046 // <|im_end|>
#define Q4_PAD_TOKEN_ID          248044

// ============================================================================
// M5-Native Quantization Formats (4 simple branchless Metal-friendly formats)
// ============================================================================
typedef enum {
    M5_DTYPE_F32     = 0,  // 4 bytes / elem
    M5_DTYPE_F16     = 1,  // 2 bytes / elem
    M5_DTYPE_Q8_0    = 2,  // 34 bytes / 32 elems: half d + int8 qs[32]
    M5_DTYPE_Q4_0    = 3,  // 18 bytes / 32 elems: half d + uint8 qs[16] (nibble - 8)
    M5_DTYPE_Q2_G128 = 4,  // 36 bytes / 128 elems: half d, half m, uint8 qs[32] (2.25 bpw)
    M5_DTYPE_IQ4_NL  = 5,  // 18 bytes / 32 elems: half d + uint8 qs[16] (non-linear LUT, CPU/NVMe)
} m5_dtype_t;

// Packed block structs (little-endian, matching Metal structs byte-for-byte)
#pragma pack(push, 1)

typedef struct {
    uint16_t d;            // fp16 scale
    int8_t   qs[32];       // signed int8 quants
} m5_block_q8_0;           // 34 bytes / 32 weights

typedef struct {
    uint16_t d;            // fp16 scale
    uint8_t  qs[16];       // low nibble = [0..15], high nibble = [16..31], val = d * (q - 8)
} m5_block_q4_0;           // 18 bytes / 32 weights

typedef struct {
    uint16_t d;            // fp16 scale
    uint16_t m;            // fp16 min offset: val = d * q + m, q in {0, 1, 2, 3}
    uint8_t  qs[32];       // byte l holds 4 consecutive weights: [4*l .. 4*l+3]
} m5_block_q2_g128;        // 36 bytes / 128 weights (2.25 bits/weight)

typedef struct {
    uint16_t d;            // fp16 scale
    uint8_t  qs[16];       // low nibble = [0..15], high nibble = [16..31], IQ4_NL LUT
} m5_block_iq4_nl;         // 18 bytes / 32 weights

#pragma pack(pop)

// ============================================================================
// Core Binary File Format: qwen4_core.m5bin
// ============================================================================
#define M5_CORE_MAGIC   0x354D3451U // "Q4M5"
#define M5_CORE_VERSION 1U
#define M5_ALIGN_BYTES  16384U      // 16 KB Apple Silicon page alignment for zero-copy Metal buffers

#define M5_MAX_TENSORS  1024

typedef struct {
    char     name[64];     // canonical tensor name (e.g. "blk.0.ffn_gate_exps")
    uint32_t dtype;        // m5_dtype_t
    uint32_t ndim;         // 1..3
    uint64_t dims[4];      // ne[0] = fastest-varying (inner K for 2D matmul [K, N])
    uint64_t offset;       // byte offset from start of qwen4_core.m5bin (256-byte aligned)
    uint64_t nbytes;       // byte length
} m5_tensor_entry_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t reserved;
    uint64_t data_offset;  // byte offset where tensor payload begins (4096-aligned)
    uint64_t total_bytes;
    // Engram/PLE hash constants extracted directly from GGUF
    uint64_t ple_multipliers[Q4_PLE_NGRAM_SIZE];
    uint32_t ple_head_offsets[Q4_PLE_NUM_HEADS];
    uint32_t ple_head_vocab_sizes[Q4_PLE_NUM_HEADS];
    uint32_t ple_total_rows;
    uint32_t ple_pad;
} m5_core_header_t;

// ============================================================================
// Engram Binary File Format: qwen4_engram.bin (4096-byte page aligned, F_NOCACHE)
// ============================================================================
#define M5_ENGRAM_MAGIC 0x474E4534U // "4ENG"

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t dtype;        // M5_DTYPE_IQ4_NL
    uint32_t head_dim;     // 128
    uint64_t n_rows;       // ~160,003,584
    uint64_t row_bytes;    // 72 bytes for IQ4_NL (4 blocks * 18 bytes)
    uint64_t data_offset;  // 4096 (page aligned)
    uint64_t ple_multipliers[Q4_PLE_NGRAM_SIZE];
    uint32_t ple_head_offsets[Q4_PLE_NUM_HEADS];
    uint32_t ple_head_vocab_sizes[Q4_PLE_NUM_HEADS];
} m5_engram_header_t;

// ============================================================================
// Token Embedding File Format: qwen4_embed.bin (4096-byte aligned, F_NOCACHE)
// ============================================================================
#define M5_EMBED_MAGIC  0x424D4534U // "4EMB"

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t dtype;        // M5_DTYPE_IQ4_NL
    uint32_t hidden_size;  // 2048
    uint64_t vocab_size;   // 248320
    uint64_t row_bytes;    // 1152 bytes for IQ4_NL (64 blocks * 18 bytes)
    uint64_t data_offset;  // 4096
} m5_embed_header_t;

// ============================================================================
// Vocabulary File Format: qwen4_vocab.bin
// ============================================================================
#define M5_VOCAB_MAGIC  0x434F5634U // "4VOC"

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_vocab;      // 248320
    uint32_t n_merges;     // BPE merge rules count
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;
    uint32_t reserved;
} m5_vocab_header_t;

static inline size_t m5_tensor_nbytes(m5_dtype_t dt, uint64_t n_elems) {
    switch (dt) {
        case M5_DTYPE_F32:     return (size_t)n_elems * 4;
        case M5_DTYPE_F16:     return (size_t)n_elems * 2;
        case M5_DTYPE_Q8_0:    return (size_t)(n_elems / 32) * sizeof(m5_block_q8_0);
        case M5_DTYPE_Q4_0:    return (size_t)(n_elems / 32) * sizeof(m5_block_q4_0);
        case M5_DTYPE_Q2_G128: return (size_t)(n_elems / 128) * sizeof(m5_block_q2_g128);
        case M5_DTYPE_IQ4_NL:  return (size_t)(n_elems / 32) * sizeof(m5_block_iq4_nl);
    }
    return 0;
}

static inline int q4_is_qsa_layer(int il) {
    return ((il + 1) % 4) == 0; // layers 3, 7, 11, ..., 39
}

static inline int q4_is_gdn_layer(int il) {
    return !q4_is_qsa_layer(il);
}

#ifdef __cplusplus
}
#endif

#endif // QWEN4_M5_FORMAT_H
