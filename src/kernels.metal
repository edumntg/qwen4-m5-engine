// src/kernels.metal
// Bare-metal Metal 4 (MSL 4.0) kernels for Qwen4-35B-A3B (+ 20B Engram) on Apple M5.
// Targets Apple GPU Family 10 (M5) with Metal 4 Neural Accelerators (mpp::tensor_ops)
// and 32 KB on-chip threadgroup SRAM fusion.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Constants matching src/m5_format.h
// ============================================================================
constant uint Q4_HIDDEN       = 2048;
constant uint Q4_HC           = 4;
constant uint Q4_HC_DIM       = 8192;
constant uint Q4_HC_LR        = 256;
constant uint Q4_MOE_INTER    = 512;
constant uint Q4_NUM_EXPERTS  = 256;
constant uint Q4_TOP_K        = 8;
constant uint Q4_GDN_K_HEADS  = 16;
constant uint Q4_GDN_V_HEADS  = 32;
constant uint Q4_GDN_HDIM     = 128;
constant uint Q4_GDN_VAL_DIM  = 4096;
constant uint Q4_GDN_CONV_DIM = 8192;
constant uint Q4_QSA_Q_HEADS  = 16;
constant uint Q4_QSA_KV_HEADS = 2;
constant uint Q4_QSA_HDIM     = 256;
constant uint Q4_QSA_ROPE_DIM = 64;
constant uint Q4_QSA_IDX_H    = 4;
constant uint Q4_QSA_IDX_HDIM = 128;
constant uint Q4_QSA_BUDGET   = 2048;
constant float Q4_RMS_EPS     = 1e-6f;
constant float Q4_ROPE_THETA  = 10000000.0f;

// Packed quantization block structs (byte-identical to src/m5_format.h)
struct block_q8_0 {
    half   d;
    int8_t qs[32];
}; // 34 bytes / 32 weights

struct block_q4_0 {
    half    d;
    uint8_t qs[16];
}; // 18 bytes / 32 weights

struct block_q2_g128 {
    half    d;
    half    m;
    uint8_t qs[32];
}; // 36 bytes / 128 weights

// ============================================================================
// Fast inline math helpers
// ============================================================================
inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ============================================================================
// 1. High-Throughput Quantized GEMV Kernels (Decode: T = 1)
//    Each simdgroup (32 lanes) computes 1 output row; 4 simdgroups / threadgroup
// ============================================================================

// Q8_0 GEMV: y[N] = scale * W[N, K] * x[K] (1 row/simdgroup, clean byte loads avoid 2B-aligned trap!)
kernel void gemv_q8_0(
    device const uint8_t *W     [[buffer(0)]],
    device const float   *x     [[buffer(1)]],
    device float         *y     [[buffer(2)]],
    constant uint        &K     [[buffer(3)]],
    constant uint        &N     [[buffer(4)]],
    constant float       &scale [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row >= N) return;

    uint nb = K >> 5;
    device const block_q8_0 *wrow = (device const block_q8_0 *)(W + (ulong)row * (ulong)nb * 34UL);

    float acc = 0.0f;
    for (uint b = simd_lane; b < nb; b += 32) {
        device const block_q8_0 *blk = &wrow[b];
        device const float4 *xb = (device const float4 *)(x + (b << 5));
        float sum = 0.0f;
        for (uint g = 0; g < 8; ++g) {
            uint j = g << 2;
            sum += dot(float4(blk->qs[j+0], blk->qs[j+1], blk->qs[j+2], blk->qs[j+3]), xb[g]);
        }
        acc = fma(float(blk->d), sum, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) {
        y[row] = acc * scale;
    }
}

// Q8_0 Split-K=2 GEMV for wide-K / small-N projections (e.g. hc_down_inject K=8192, N=260):
// 2 simdgroups per row (2 rows/TG -> 130 TGs = 2x M5 GPU occupancy, optimal L1 reuse on x[8192]!)
kernel void gemv_q8_0_widek(
    device const uint8_t *W     [[buffer(0)]],
    device const float   *x     [[buffer(1)]],
    device float         *y     [[buffer(2)]],
    constant uint        &K     [[buffer(3)]],
    constant uint        &N     [[buffer(4)]],
    constant float       &scale [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint local_row = simd_id >> 1; // 0 or 1
    uint k_half    = simd_id & 1u; // 0 or 1
    uint row       = tgid * 2 + local_row;
    if (row >= N) return;

    uint nb = K >> 5;
    device const block_q8_0 *wrow = (device const block_q8_0 *)(W + (ulong)row * (ulong)nb * 34UL);

    float acc = 0.0f;
    for (uint b = k_half * 32 + simd_lane; b < nb; b += 64) {
        device const block_q8_0 *blk = &wrow[b];
        device const float4 *xb = (device const float4 *)(x + (b << 5));
        float sum = 0.0f;
        for (uint g = 0; g < 8; ++g) {
            uint j = g << 2;
            sum += dot(float4(blk->qs[j+0], blk->qs[j+1], blk->qs[j+2], blk->qs[j+3]), xb[g]);
        }
        acc = fma(float(blk->d), sum, acc);
    }
    acc = simd_sum(acc);
    threadgroup float tg_part[4];
    if (simd_lane == 0) tg_part[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane == 0 && k_half == 0) {
        y[row] = (tg_part[local_row * 2] + tg_part[local_row * 2 + 1]) * scale;
    }
}

// Q4_0 GEMV: y[N] = scale * W[N, K] * x[K] (1 row/simdgroup for small/mid N, packed_uchar4 loads)
kernel void gemv_q4_0(
    device const uint8_t *W     [[buffer(0)]],
    device const float   *x     [[buffer(1)]],
    device float         *y     [[buffer(2)]],
    constant uint        &K     [[buffer(3)]],
    constant uint        &N     [[buffer(4)]],
    constant float       &scale [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row >= N) return;

    uint nb = K >> 5;
    device const block_q4_0 *wrow = (device const block_q4_0 *)(W + (ulong)row * (ulong)nb * 18UL);

    float acc = 0.0f;
    for (uint b = simd_lane; b < nb; b += 32) {
        device const block_q4_0 *blk = &wrow[b];
        device const float4 *xb = (device const float4 *)(x + (b << 5));
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;
        float sq = 0.0f, sx = 0.0f;
        for (uint g = 0; g < 4; ++g) {
            float4 xl = xb[g];
            float4 xh = xb[g + 4];
            sx += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
            uchar4 a = uchar4(q4[g]);
            sq += dot(float4(a & uchar4(15u)), xl) + dot(float4(a >> uchar4(4u)), xh);
        }
        acc = fma(float(blk->d), sq - 8.0f * sx, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) {
        y[row] = acc * scale;
    }
}

// Draft-only shortlist. Score the leading channels of each vocabulary row,
// then re-evaluate the strongest rows with all 2048 input channels.
#define DRAFT_KEEP 4
#define DRAFT_LANES 16
inline float draft_dot(device const block_q4_0 &w, device const float4 *xb, float acc) {
    device const packed_uchar4 *q4 = (device const packed_uchar4 *)w.qs;
    float sq = 0.0f, sx = 0.0f;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 4; ++g) {
        float4 xl = xb[g], xh = xb[g + 4];
        sx += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
        uchar4 a = uchar4(q4[g]);
        sq += dot(float4(a & uchar4(15u)), xl) + dot(float4(a >> uchar4(4u)), xh);
    }
    return fma(float(w.d), sq - 8.0f * sx, acc);
}

kernel void mtp_screen(device const block_q4_0 *w [[buffer(0)]],
                       device const float4 *x [[buffer(1)]],
                       device float *scores [[buffer(2)]],
                       uint tid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / DRAFT_LANES;
    uint block = lane % DRAFT_LANES;
    float v = draft_dot(w[row * 64 + block], x + block * 8, 0.f);
    for (uint i = DRAFT_LANES / 2; i; i >>= 1) v += simd_shuffle_xor(v, i);
    if (block == 0) scores[row] = v;
}

kernel void mtp_pick(device float *scores [[buffer(0)]],
                     device uint *ids [[buffer(1)]],
                     uint tid [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float v = scores[tid];
    scores[tid] = -INFINITY;
    for (uint j = 0; j < DRAFT_KEEP; ++j) {
        float best = simd_max(v);
        uint winner = simd_min(v == best ? lane : 32u);
        if (lane == winner) {
            ids[(tid / 32) * DRAFT_KEEP + j] = tid;
            v = -INFINITY;
        }
    }
}

kernel void mtp_rerank(device const block_q4_0 *w [[buffer(0)]],
                       device const float4 *x [[buffer(1)]],
                       device float *scores [[buffer(2)]],
                       device const uint *ids [[buffer(3)]],
                       constant uint &prefix [[buffer(4)]],
                       uint tid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint slot = tid / 32;
    uint row = slot < prefix ? slot : ids[slot - prefix + (prefix / 32) * DRAFT_KEEP];
    float a = draft_dot(w[row * 64 + lane], x + lane * 8, 0.f);
    a = draft_dot(w[row * 64 + lane + 32], x + (lane + 32) * 8, a);
    a = simd_sum(a);
    if (lane == 0) scores[row] = a;
}
#undef DRAFT_KEEP
#undef DRAFT_LANES

// Wide Q4_0 GEMV for huge N >= 8192 (LM Head 248K, GDN qkv_gate 12K, QSA q 8K):
// 2 rows per simdgroup + packed_uchar4 -> loads x[K] ONCE per 2 rows!
kernel void gemv_q4_0_wide(
    device const uint8_t *W     [[buffer(0)]],
    device const float   *x     [[buffer(1)]],
    device float         *y     [[buffer(2)]],
    constant uint        &K     [[buffer(3)]],
    constant uint        &N     [[buffer(4)]],
    constant float       &scale [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tgid * 4 + simd_id) * 2;
    if (row0 >= N) return;
    uint row1 = row0 + 1;
    bool has1 = (row1 < N);

    uint nb = K >> 5;
    ulong row_bytes = (ulong)nb * 18UL;
    device const block_q4_0 *w0 = (device const block_q4_0 *)(W + (ulong)row0 * row_bytes);
    device const block_q4_0 *w1 = has1 ? (device const block_q4_0 *)(W + (ulong)row1 * row_bytes) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = simd_lane; b < nb; b += 32) {
        device const float4 *xb = (device const float4 *)(x + (b << 5));
        device const block_q4_0 *b0 = &w0[b];
        device const block_q4_0 *b1 = &w1[b];
        device const packed_uchar4 *p0 = (device const packed_uchar4 *)b0->qs;
        device const packed_uchar4 *p1 = (device const packed_uchar4 *)b1->qs;
        float sq0 = 0.0f, sq1 = 0.0f, sx = 0.0f;
        for (uint g = 0; g < 4; ++g) {
            float4 xl = xb[g];
            float4 xh = xb[g + 4];
            sx += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
            uchar4 a0 = uchar4(p0[g]);
            sq0 += dot(float4(a0 & uchar4(15u)), xl) + dot(float4(a0 >> uchar4(4u)), xh);
            uchar4 a1 = uchar4(p1[g]);
            sq1 += dot(float4(a1 & uchar4(15u)), xl) + dot(float4(a1 >> uchar4(4u)), xh);
        }
        acc0 = fma(float(b0->d), sq0 - 8.0f * sx, acc0);
        acc1 = fma(float(b1->d), sq1 - 8.0f * sx, acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0) {
        y[row0] = acc0 * scale;
        if (has1) y[row1] = acc1 * scale;
    }
}

// Convert FP32 activation matrix [M, K] -> FP16 for M5 Neural Accelerator GEMM
kernel void f32_to_f16_buf(
    device const float *src [[buffer(0)]],
    device half        *dst [[buffer(1)]],
    constant uint      &n   [[buffer(2)]],
    uint tid                [[thread_position_in_grid]])
{
    if (tid < n) dst[tid] = half(src[tid]);
}

// Batched Q8_0 GEMM using M5 GPU Neural Accelerators (64x64x32 tiles -> 8 KB SRAM = max M5 occupancy!)
// Computes Y[M, N] = scale * X[M, K] * W[N, K]^T
kernel void gemm_q8_0_nax(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &M          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant uint        &K          [[buffer(5)]],
    constant float       &scale      [[buffer(6)]],
    constant uint        &in_stride  [[buffer(7)]],
    constant uint        &out_stride [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 64;
    uint col_n = tgid.x * 64;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[64 * 32]; // 4 KB: [M=64, K=32]
    threadgroup half tg_B[64 * 32]; // 4 KB: [N=64, K=32] (transpose_right = true)

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(32, 64));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(32, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    threadgroup half4 *tg_B4 = (threadgroup half4 *)tg_B;
    for (uint kb = 0; kb < nb_k; ++kb) {
        uint k_off = kb << 5;
        for (uint idx4 = tid; idx4 < 512; idx4 += 128) {
            uint lm = idx4 >> 3, lk4 = idx4 & 7u, gm = row_m + lm;
            tg_A4[idx4] = (gm < M) ? *(device const half4 *)(X + gm * in_stride + k_off + (lk4 << 2))
                                   : half4(0.0h);
            uint gn = col_n + lm;
            if (gn < N) {
                device const block_q8_0 *blk =
                    (device const block_q8_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)kb) * 34UL);
                device const char2 *q2 = (device const char2 *)blk->qs;
                char2 c0 = q2[lk4 * 2], c1 = q2[lk4 * 2 + 1];
                tg_B4[idx4] = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y)) * blk->d;
            } else {
                tg_B4[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * out_stride + gn] = cT[i] * scale;
        }
    }
}

// Batched Q4_0 GEMM using M5 GPU Neural Accelerators (64x64x32 tiles -> 8 KB SRAM = max M5 occupancy!)
kernel void gemm_q4_0_nax_scaled(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &M          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant uint        &K          [[buffer(5)]],
    constant float       &scale      [[buffer(6)]],
    constant uint        &in_stride  [[buffer(7)]],
    constant uint        &out_stride [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 64;
    uint col_n = tgid.x * 64;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[64 * 32]; // 4 KB
    threadgroup half tg_B[64 * 32]; // 4 KB (transpose_right = true)

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(32, 64));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(32, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    for (uint kb = 0; kb < nb_k; ++kb) {
        uint k_off = kb << 5;
        for (uint idx4 = tid; idx4 < 512; idx4 += 128) {
            uint lm = idx4 >> 3, lk4 = idx4 & 7u, gm = row_m + lm;
            tg_A4[idx4] = (gm < M) ? *(device const half4 *)(X + gm * in_stride + k_off + (lk4 << 2))
                                   : half4(0.0h);
        }
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint ln = idx >> 4, j = idx & 15, gn = col_n + ln;
            uint b_base = ln << 5;
            if (gn < N) {
                device const block_q4_0 *blk =
                    (device const block_q4_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)kb) * 18UL);
                half d = blk->d;
                uint8_t q = blk->qs[j];
                tg_B[b_base + j]      = (half(q & 0x0Fu) - half(8.0h)) * d;
                tg_B[b_base + j + 16] = (half(q >> 4)    - half(8.0h)) * d;
            } else {
                tg_B[b_base + j]      = half(0.0h);
                tg_B[b_base + j + 16] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * out_stride + gn] = cT[i] * scale;
        }
    }
}

// Small-N (N <= 512) 32x32x64 M5 NAX GEMM (8 KB SRAM, 4x higher GPU occupancy + 2x fewer barriers!)
kernel void gemm_q8_0_nax_32(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &M          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant uint        &K          [[buffer(5)]],
    constant float       &scale      [[buffer(6)]],
    constant uint        &in_stride  [[buffer(7)]],
    constant uint        &out_stride [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 32;
    uint col_n = tgid.x * 32;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[32 * 64]; // 4 KB
    threadgroup half tg_B[32 * 64]; // 4 KB

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(64, 32));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(64, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    threadgroup half4 *tg_B4 = (threadgroup half4 *)tg_B;
    for (uint kb = 0; kb < nb_k; kb += 2) {
        uint k_off = kb << 5;
        for (uint idx4 = tid; idx4 < 512; idx4 += 128) {
            uint lm = idx4 >> 4, lk4 = idx4 & 15u, gm = row_m + lm;
            tg_A4[idx4] = (gm < M) ? *(device const half4 *)(X + gm * in_stride + k_off + (lk4 << 2))
                                   : half4(0.0h);
            uint gn = col_n + lm;
            if (gn < N) {
                uint sub_b = lk4 >> 3;
                uint qg    = lk4 & 7u;
                device const block_q8_0 *blk =
                    (device const block_q8_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)(kb + sub_b)) * 34UL);
                device const char2 *q2 = (device const char2 *)blk->qs;
                char2 c0 = q2[qg * 2], c1 = q2[qg * 2 + 1];
                tg_B4[idx4] = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y)) * blk->d;
            } else {
                tg_B4[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * out_stride + gn] = cT[i] * scale;
        }
    }
}

kernel void gemm_q4_0_nax_32(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &M          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant uint        &K          [[buffer(5)]],
    constant float       &scale      [[buffer(6)]],
    constant uint        &in_stride  [[buffer(7)]],
    constant uint        &out_stride [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 32;
    uint col_n = tgid.x * 32;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[32 * 64];
    threadgroup half tg_B[32 * 64];

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(64, 32));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(64, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    for (uint kb = 0; kb < nb_k; kb += 2) {
        uint k_off = kb << 5;
        for (uint idx4 = tid; idx4 < 512; idx4 += 128) {
            uint lm = idx4 >> 4, lk4 = idx4 & 15u, gm = row_m + lm;
            tg_A4[idx4] = (gm < M) ? *(device const half4 *)(X + gm * in_stride + k_off + (lk4 << 2))
                                   : half4(0.0h);
        }
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint ln = idx >> 5;
            uint sub_b = (idx >> 4) & 1u;
            uint j  = idx & 15u;
            uint gn = col_n + ln;
            uint b_base = (ln << 6) + (sub_b << 5);
            if (gn < N) {
                device const block_q4_0 *blk =
                    (device const block_q4_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)(kb + sub_b)) * 18UL);
                half d = blk->d;
                uint8_t q = blk->qs[j];
                tg_B[b_base + j]      = (half(q & 0x0Fu) - half(8.0h)) * d;
                tg_B[b_base + j + 16] = (half(q >> 4)    - half(8.0h)) * d;
            } else {
                tg_B[b_base + j]      = half(0.0h);
                tg_B[b_base + j + 16] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * out_stride + gn] = cT[i] * scale;
        }
    }
}

// Batched FP16 GEMM using M5 GPU Neural Accelerators (32x32x64 tiles for N=256 FP16 MoE Router!)
kernel void gemm_f16_nax(
    device const half  *W          [[buffer(0)]],
    device const half  *X          [[buffer(1)]],
    device float       *Y          [[buffer(2)]],
    constant uint      &M          [[buffer(3)]],
    constant uint      &N          [[buffer(4)]],
    constant uint      &K          [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 32;
    uint col_n = tgid.x * 32;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[32 * 64];
    threadgroup half tg_B[32 * 64];

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(64, 32));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(64, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    threadgroup half4 *tg_B4 = (threadgroup half4 *)tg_B;
    for (uint k0 = 0; k0 < K; k0 += 64) {
        for (uint idx4 = tid; idx4 < 512; idx4 += 128) {
            uint lm = idx4 >> 4, lk4 = idx4 & 15u, gm = row_m + lm;
            tg_A4[idx4] = (gm < M) ? *(device const half4 *)(X + gm * K + k0 + (lk4 << 2))
                                   : half4(0.0h);
            uint gn = col_n + lm;
            tg_B4[idx4] = (gn < N) ? *(device const half4 *)(W + (ulong)gn * (ulong)K + k0 + (lk4 << 2))
                                   : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * N + gn] = cT[i];
        }
    }
}

// Batched Q4_0 GEMM using M5 GPU Neural Accelerators (mpp::tensor_ops::matmul2d) for Prefill (T >= 16)
// Computes Y[M, N] = X[M, K] * W[N, K]^T by dequantizing 32x32 tiles of W into threadgroup SRAM
// and dispatching directly to M5's per-core Neural Accelerators via mpp::tensor_ops::matmul2d.
kernel void gemm_q4_0_nax(
    device const uint8_t *W [[buffer(0)]],
    device const half    *X [[buffer(1)]],
    device float         *Y [[buffer(2)]],
    constant uint        &M [[buffer(3)]],
    constant uint        &N [[buffer(4)]],
    constant uint        &K [[buffer(5)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint  tid               [[thread_index_in_threadgroup]])
{
    // Each threadgroup (128 threads = 4 simdgroups) computes a 32x32 output tile of Y[M, N]
    uint row_m = tgid.y * 32;
    uint col_n = tgid.x * 32;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[32 * 32]; // X tile: [32, 32] (rows M, cols K)
    threadgroup half tg_B[32 * 32]; // W tile transposed: [32, 32] (rows K, cols N)
    threadgroup float tg_C[32 * 32];

    for (uint idx = tid; idx < 1024; idx += 128) tg_C[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(32, 32));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(32, 32));
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(tg_C, dextents<int, 2>(32, 32));

    for (uint kb = 0; kb < nb_k; ++kb) {
        // Load X tile [32, 32]
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint lm = idx >> 5;
            uint lk = idx & 31;
            uint gm = row_m + lm;
            tg_A[idx] = (gm < M) ? X[gm * K + kb * 32 + lk] : half(0.0h);
        }
        // Dequantize W tile [32 rows of N, 32 elems of K] transposed into tg_B[lk * 32 + ln]
        for (uint idx = tid; idx < 512; idx += 128) {
            uint ln = idx >> 4; // 0..31 (N)
            uint j  = idx & 15; // 0..15 (half of 32)
            uint gn = col_n + ln;
            if (gn < N) {
                device const block_q4_0 *blk =
                    (device const block_q4_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)kb) * 18UL);
                float d = float(blk->d);
                uint8_t q = blk->qs[j];
                tg_B[j * 32 + ln]        = half(d * (float(q & 0x0Fu) - 8.0f));
                tg_B[(j + 16) * 32 + ln] = half(d * (float(q >> 4)    - 8.0f));
            } else {
                tg_B[j * 32 + ln]        = half(0.0h);
                tg_B[(j + 16) * 32 + ln] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Execute 32x32x32 GEMM on M5 GPU Neural Accelerator!
        op.run(tA, tB, tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < 1024; idx += 128) {
        uint lm = idx >> 5;
        uint ln = idx & 31;
        uint gm = row_m + lm;
        uint gn = col_n + ln;
        if (gm < M && gn < N) {
            Y[gm * N + gn] = tg_C[idx];
        }
    }
}

// ============================================================================
// 2. Hyper-Connections Kernels (hc = 4, hc_dim = 8192, hc_lr = 256)
// ============================================================================

// Grouped RMSNorm over 4 independent HC streams: xn[c, j] = rms_norm(x[c, :]) * w[c, j]
// Dispatch: 4 threadgroups x 256 threads
kernel void hc_grouped_rmsnorm(
    device const float *x  [[buffer(0)]],
    device const float *w  [[buffer(1)]],
    device float       *xn [[buffer(2)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint simd_lane         [[thread_index_in_simdgroup]],
    uint simd_id           [[simdgroup_index_in_threadgroup]])
{
    uint c = tgid; // 0..3
    uint base = c * Q4_HIDDEN;
    float ss = 0.0f;
    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        float v = x[base + j];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float tg_ss[8];
    if (simd_lane == 0) tg_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (tid == 0) {
        for (uint i = 0; i < 8; ++i) total += tg_ss[i];
        tg_ss[0] = rsqrt(total / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_ss[0];

    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        xn[base + j] = x[base + j] * inv * w[base + j];
    }
}

// SiLU in-place on lo[256] (already scaled by 1/4 during gemv)
kernel void hc_silu_256(
    device float *lo [[buffer(0)]],
    uint tid         [[thread_position_in_grid]])
{
    if (tid < Q4_HC_LR) {
        lo[tid] = fast_silu(lo[tid]);
    }
}

// Collapse gated 4 HC streams into mixed[2048]:
// mixed[j] = 0.25 * sum_{c=0..3} xn[c*2048 + j] * sigmoid(gate[c*2048 + j])
kernel void hc_gate_collapse(
    device const float *xn    [[buffer(0)]],
    device const float *gate  [[buffer(1)]],
    device float       *mixed [[buffer(2)]],
    uint j                    [[thread_position_in_grid]])
{
    if (j >= Q4_HIDDEN) return;
    float acc = 0.0f;
    for (uint c = 0; c < Q4_HC; ++c) {
        uint idx = c * Q4_HIDDEN + j;
        acc = fma(xn[idx], fast_sigmoid(gate[idx]), acc);
    }
    mixed[j] = acc * 0.25f;
}

// FUSED COALESCED HC SiLU(lo[256]) + W_up(Q4_0, 256->8192) + Sigmoid Gate + 4-Stream Mean Collapse!
// All 32 lanes of each simdgroup read 4 CONTIGUOUS rows (j0..j0+3) of stream c (100% coalesced L1/L2 lines!),
// looping c = 0..3 in registers with 100% lane utilization (8 lanes/row x 4 contiguous rows = 32 lanes).
// Dispatch: (2048 / 16 = 128) threadgroups x 128 threads (4 simdgroups x 4 contiguous j's = 16 j's / TG)
kernel void hc_up_gate_collapse_q4(
    device const float   *lo_in  [[buffer(0)]], // [256] (pre-SiLU, already scaled by 0.25)
    device const uint8_t *w_up   [[buffer(1)]], // [8192, 256] Q4_0 (8 blocks * 18B = 144B / row)
    device const float   *xn     [[buffer(2)]], // [8192]
    device float         *mixed  [[buffer(3)]], // [2048]
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_lo[256];
    s_lo[tid]       = fast_silu(lo_in[tid]);
    s_lo[tid + 128] = fast_silu(lo_in[tid + 128]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 contiguous output columns per simdgroup (8 lanes per column -> 8 Q4_0 blocks of K=256!)
    uint local_r = simd_lane >> 3; // 0..3 contiguous rows
    uint b       = simd_lane & 7u; // 0..7 block index
    uint j       = (tgid * 4 + simd_id) * 4 + local_r;
    if (j >= Q4_HIDDEN) return;

    threadgroup const float4 *xb = (threadgroup const float4 *)(s_lo + (b << 5));
    float4 xl0 = xb[0], xl1 = xb[1], xl2 = xb[2], xl3 = xb[3];
    float4 xh0 = xb[4], xh1 = xb[5], xh2 = xb[6], xh3 = xb[7];
    float sx = ((xl0.x+xl0.y+xl0.z+xl0.w) + (xl1.x+xl1.y+xl1.z+xl1.w) +
                (xl2.x+xl2.y+xl2.z+xl2.w) + (xl3.x+xl3.y+xl3.z+xl3.w)) +
               ((xh0.x+xh0.y+xh0.z+xh0.w) + (xh1.x+xh1.y+xh1.z+xh1.w) +
                (xh2.x+xh2.y+xh2.z+xh2.w) + (xh3.x+xh3.y+xh3.z+xh3.w));

    float acc4 = 0.0f;
    for (uint c = 0; c < Q4_HC; ++c) {
        uint row = c * Q4_HIDDEN + j;
        device const block_q4_0 *blk = (device const block_q4_0 *)(w_up + ((ulong)row * 8UL + (ulong)b) * 18UL);
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;
        uchar4 a0 = uchar4(q4[0]), a1 = uchar4(q4[1]), a2 = uchar4(q4[2]), a3 = uchar4(q4[3]);
        float sq = dot(float4(a0 & uchar4(15u)), xl0) + dot(float4(a0 >> uchar4(4u)), xh0)
                 + dot(float4(a1 & uchar4(15u)), xl1) + dot(float4(a1 >> uchar4(4u)), xh1)
                 + dot(float4(a2 & uchar4(15u)), xl2) + dot(float4(a2 >> uchar4(4u)), xh2)
                 + dot(float4(a3 & uchar4(15u)), xl3) + dot(float4(a3 >> uchar4(4u)), xh3);
        float part = float(blk->d) * (sq - 8.0f * sx);
        part += simd_shuffle_xor(part, 4);
        part += simd_shuffle_xor(part, 2);
        part += simd_shuffle_xor(part, 1);
        if (b == 0) {
            acc4 = fma(xn[row], fast_sigmoid(part), acc4);
        }
    }
    if (b == 0) {
        mixed[j] = acc4 * 0.25f;
    }
}

// Same coalesced fused kernel for output_hc_up (Q8_0)
kernel void hc_up_gate_collapse_q8(
    device const float   *lo_in  [[buffer(0)]], // [256]
    device const uint8_t *w_up   [[buffer(1)]], // [8192, 256] Q8_0
    device const float   *xn     [[buffer(2)]], // [8192]
    device float         *mixed  [[buffer(3)]], // [2048]
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_lo[256];
    s_lo[tid]       = fast_silu(lo_in[tid]);
    s_lo[tid + 128] = fast_silu(lo_in[tid + 128]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_r = simd_lane >> 3;
    uint b       = simd_lane & 7u;
    uint j       = (tgid * 4 + simd_id) * 4 + local_r;
    if (j >= Q4_HIDDEN) return;

    threadgroup const float4 *xb = (threadgroup const float4 *)(s_lo + (b << 5));
    float acc4 = 0.0f;
    for (uint c = 0; c < Q4_HC; ++c) {
        uint row = c * Q4_HIDDEN + j;
        device const block_q8_0 *blk = (device const block_q8_0 *)(w_up + ((ulong)row * 8UL + (ulong)b) * 34UL);
        float s = 0.0f;
        for (uint g = 0; g < 8; ++g) {
            uint k = g << 2;
            s += dot(float4(blk->qs[k+0], blk->qs[k+1], blk->qs[k+2], blk->qs[k+3]), xb[g]);
        }
        float part = float(blk->d) * s;
        part += simd_shuffle_xor(part, 4);
        part += simd_shuffle_xor(part, 2);
        part += simd_shuffle_xor(part, 1);
        if (b == 0) acc4 = fma(xn[row], fast_sigmoid(part), acc4);
    }
    if (b == 0) mixed[j] = acc4 * 0.25f;
}

// Scatter block_out[2048] back into all 4 HC residual streams:
// res_hc[c, j] += (2.0 * sigmoid(inject[c])) * block_out[j]
kernel void hc_combine(
    device float       *res_hc    [[buffer(0)]],
    device const float *block_out [[buffer(1)]],
    device const float *inject    [[buffer(2)]],
    uint j                        [[thread_position_in_grid]])
{
    if (j >= Q4_HIDDEN) return;
    float bo = block_out[j];
    for (uint c = 0; c < Q4_HC; ++c) {
        float w = 2.0f * fast_sigmoid(inject[c]);
        res_hc[c * Q4_HIDDEN + j] = fma(w, bo, res_hc[c * Q4_HIDDEN + j]);
    }
}

// FUSED Decode hc_combine + NEXT hc_grouped_rmsnorm in ONE float4 pass!
// Eliminates 79 kernel launches and 79 full read/write round-trips of res_hc[8192] per token!
// Dispatch: 4 threadgroups (one per HC stream) x 256 threads
kernel void hc_combine_and_norm(
    device float       *res_hc    [[buffer(0)]], // [8192] updated in-place
    device const float *block_out [[buffer(1)]], // [2048]
    device const float *inject    [[buffer(2)]], // [4]
    device const float *next_w    [[buffer(3)]], // [8192] next grouped RMSNorm weights
    device float       *xn_out    [[buffer(4)]], // [8192] normalized output for next HC mix
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    uint c = tgid;
    uint base4 = (c * Q4_HIDDEN) >> 2;
    device float4       *r4  = (device float4 *)res_hc + base4;
    device const float4 *b4  = (device const float4 *)block_out;
    device const float4 *w4  = (device const float4 *)next_w + base4;
    device float4       *xn4 = (device float4 *)xn_out + base4;

    float inj_w = 2.0f * fast_sigmoid(inject[c]);
    float4 v0 = fma(inj_w, b4[tid],       r4[tid]);
    float4 v1 = fma(inj_w, b4[tid + 256], r4[tid + 256]);
    r4[tid]       = v0;
    r4[tid + 256] = v1;

    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_ss[8];
    if (simd_lane == 0) tg_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]) +
                    (tg_ss[4] + tg_ss[5]) + (tg_ss[6] + tg_ss[7]);
        tg_ss[0] = rsqrt(tot / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_ss[0];
    xn4[tid]       = v0 * inv * w4[tid];
    xn4[tid + 256] = v1 * inv * w4[tid + 256];
}

// ============================================================================
// 3. Layer-1 Engram / PLE Fused Kernels
// ============================================================================

// Fuses grouped RMSNorm(key), grouped RMSNorm(hidden), per-stream dot product,
// signed-sqrt sigmoid gate, broadcast gated value, and grouped RMSNorm(gated) for conv1d.
// Dispatch: 4 threadgroups (one per HC stream) x 256 threads
kernel void ple_gate_and_norm(
    device const float *ple_key    [[buffer(0)]], // [8192]
    device const float *ple_value  [[buffer(1)]], // [2048]
    device const float *res_hc     [[buffer(2)]], // [8192]
    device const float *norm_key   [[buffer(3)]], // [8192]
    device const float *norm_query [[buffer(4)]], // [8192]
    device const float *norm_conv  [[buffer(5)]], // [8192]
    device float       *gated_out  [[buffer(6)]], // [8192]
    device float       *normed_out [[buffer(7)]], // [8192]
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    uint c = tgid;
    uint base = c * Q4_HIDDEN;

    // 1. RMS of key[c] and hidden[c]
    float ss_k = 0.0f, ss_q = 0.0f;
    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        float kv = ple_key[base + j];
        float qv = res_hc[base + j];
        ss_k = fma(kv, kv, ss_k);
        ss_q = fma(qv, qv, ss_q);
    }
    ss_k = simd_sum(ss_k);
    ss_q = simd_sum(ss_q);
    threadgroup float tg_k[8], tg_q[8], tg_s[8];
    if (simd_lane == 0) { tg_k[simd_id] = ss_k; tg_q[simd_id] = ss_q; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (uint i = 0; i < 8; ++i) { tk += tg_k[i]; tq += tg_q[i]; }
        tg_k[0] = rsqrt(tk / float(Q4_HIDDEN) + Q4_RMS_EPS);
        tg_q[0] = rsqrt(tq / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_k = tg_k[0];
    float inv_q = tg_q[0];

    // 2. Per-stream dot product s = sum(k_norm * q_norm) / sqrt(2048)
    float dot = 0.0f;
    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        float kn = ple_key[base + j] * inv_k * norm_key[base + j];
        float qn = res_hc[base + j]  * inv_q * norm_query[base + j];
        dot = fma(kn, qn, dot);
    }
    dot = simd_sum(dot);
    if (simd_lane == 0) tg_s[simd_id] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < 8; ++i) s += tg_s[i];
        s *= rsqrt(float(Q4_HIDDEN));
        float mag = sqrt(max(abs(s), 1e-6f));
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        tg_s[0] = fast_sigmoid(sgn * mag);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = tg_s[0];

    // 3. gated = value * gate, plus RMS of gated for conv norm
    float ss_g = 0.0f;
    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        float g = ple_value[j] * gate;
        gated_out[base + j] = g;
        ss_g = fma(g, g, ss_g);
    }
    ss_g = simd_sum(ss_g);
    if (simd_lane == 0) tg_k[simd_id] = ss_g;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tg = 0.0f;
        for (uint i = 0; i < 8; ++i) tg += tg_k[i];
        tg_k[0] = rsqrt(tg / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_g = tg_k[0];

    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        normed_out[base + j] = gated_out[base + j] * inv_g * norm_conv[base + j];
    }
}

// Dilated causal depthwise conv1d (kernel=4, dilation=3, hist=9) + SiLU + residual add into res_hc
// ple_conv_state layout: [9, 8192] (row 0 = oldest t-9, row 8 = t-1)
// ple_conv1d weight layout: [8192, 4] (gguf shape [4, 8192] -> channel c has taps w[c*4 + 0..3])
kernel void ple_dilated_conv_add(
    device const float *normed     [[buffer(0)]], // [8192]
    device const float *gated      [[buffer(1)]], // [8192]
    device const float *conv_w     [[buffer(2)]], // [8192 * 4]
    device float       *conv_state [[buffer(3)]], // [9 * 8192]
    device float       *res_hc     [[buffer(4)]], // [8192]
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= Q4_HC_DIM) return;

    // Taps at offsets t-9 (hist[0]), t-6 (hist[3]), t-3 (hist[6]), t (cur)
    float x0 = conv_state[0 * Q4_HC_DIM + ch];
    float x1 = conv_state[3 * Q4_HC_DIM + ch];
    float x2 = conv_state[6 * Q4_HC_DIM + ch];
    float x3 = normed[ch];

    device const float *w = conv_w + ch * 4;
    float y = fma(w[0], x0, fma(w[1], x1, fma(w[2], x2, w[3] * x3)));
    float conv_out = fast_silu(y);

    // Shift history left by 1 and append x3 at row 8
    for (uint r = 0; r < 8; ++r) {
        conv_state[r * Q4_HC_DIM + ch] = conv_state[(r + 1) * Q4_HC_DIM + ch];
    }
    conv_state[8 * Q4_HC_DIM + ch] = x3;

    res_hc[ch] += gated[ch] + conv_out;
}

// ============================================================================
// 4. Custom Fused Gated DeltaNet Kernels (30 layers — Trick #2)
// ============================================================================

// Step A: Update causal conv1d state [3, 8192], compute depthwise conv (kernel=4) + SiLU
kernel void gdn_conv1d_silu(
    device const float *qkv_in     [[buffer(0)]], // [8192] (first 8192 of qkvz)
    device const float *conv_w     [[buffer(1)]], // [8192 * 4]
    device float       *conv_state [[buffer(2)]], // [3 * 8192]
    device float       *qkv_out    [[buffer(3)]], // [8192]
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= Q4_GDN_CONV_DIM) return;
    float x0 = conv_state[0 * Q4_GDN_CONV_DIM + ch];
    float x1 = conv_state[1 * Q4_GDN_CONV_DIM + ch];
    float x2 = conv_state[2 * Q4_GDN_CONV_DIM + ch];
    float x3 = qkv_in[ch];

    device const float *w = conv_w + ch * 4;
    float y = fma(w[0], x0, fma(w[1], x1, fma(w[2], x2, w[3] * x3)));
    qkv_out[ch] = fast_silu(y);

    conv_state[0 * Q4_GDN_CONV_DIM + ch] = x1;
    conv_state[1 * Q4_GDN_CONV_DIM + ch] = x2;
    conv_state[2 * Q4_GDN_CONV_DIM + ch] = x3;
}

// Step B: ZERO-BARRIER 1-Simdgroup float4 Fused Gated DeltaNet Core Recurrence + L2-Norm + Sigmoid-Gated RMSNorm
// Dispatch: 32 threadgroups (one per V-head) x 32 threads (1 simdgroup; each lane owns 4 contiguous dv columns!)
// ZERO threadgroup SRAM, ZERO threadgroup barriers, 128-bit coalesced float4 loads/stores on S[128, 128]!
kernel void gdn_delta_rule_fused(
    device const float *qkv_conv [[buffer(0)]], // [q(2048) | k(2048) | v(4096)]
    device const float *z_in     [[buffer(1)]], // [4096] (at qkvz + 8192)
    device const float *ba_in    [[buffer(2)]], // [beta(32) | alpha(32)]
    device const float *ssm_dt   [[buffer(3)]], // [32]
    device const float *ssm_a    [[buffer(4)]], // [32] (already -exp(A_log))
    device const float *ssm_norm [[buffer(5)]], // [128]
    device float       *S_all    [[buffer(6)]], // [32, 128, 128] FP32 recurrent state
    device float       *out_4096 [[buffer(7)]], // [4096]
    uint hv                      [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint hk = hv & 15u; // GGUF tiled V-head mapping: [K0..K15, K0..K15]
    uint col4 = lane << 2;

    float4 q4 = *(device const float4 *)(qkv_conv + hk * 128 + col4);
    float4 k4 = *(device const float4 *)(qkv_conv + 2048 + hk * 128 + col4);
    float4 v4 = *(device const float4 *)(qkv_conv + 4096 + hv * 128 + col4);

    float inv_q = rsqrt(simd_sum(dot(q4, q4)) + Q4_RMS_EPS) * rsqrt(128.0f);
    float inv_k = rsqrt(simd_sum(dot(k4, k4)) + Q4_RMS_EPS);
    q4 *= inv_q;
    k4 *= inv_k;

    float beta  = fast_sigmoid(ba_in[hv]);
    float decay = exp(fast_softplus(ba_in[32 + hv] + ssm_dt[hv]) * ssm_a[hv]);

    device float4 *S4 = (device float4 *)(S_all + hv * (128 * 128));

    // Pass 1 (read-only, 128-bit coalesced): v_pred = decay * sum_dk S[dk, dv4] * k[dk]
    float4 v_pred = float4(0.0f);
    for (uint g = 0; g < 32; ++g) {
        float4 kg = simd_shuffle(k4, ushort(g));
        uint base = (g << 7) + lane; // (4*g)*32 + lane
        v_pred = fma(S4[base +  0], kg.x, v_pred);
        v_pred = fma(S4[base + 32], kg.y, v_pred);
        v_pred = fma(S4[base + 64], kg.z, v_pred);
        v_pred = fma(S4[base + 96], kg.w, v_pred);
    }
    v_pred *= decay;
    float4 delta = beta * (v4 - v_pred);

    // Pass 2 (L1/L2 hit, 128-bit coalesced): S_new = S * decay + k * delta; o = sum_dk S_new * q
    float4 o4 = float4(0.0f);
    for (uint g = 0; g < 32; ++g) {
        float4 kg = simd_shuffle(k4, ushort(g));
        float4 qg = simd_shuffle(q4, ushort(g));
        uint base = (g << 7) + lane;
        float4 s0 = fma(S4[base +  0], decay, kg.x * delta); S4[base +  0] = s0; o4 = fma(s0, qg.x, o4);
        float4 s1 = fma(S4[base + 32], decay, kg.y * delta); S4[base + 32] = s1; o4 = fma(s1, qg.y, o4);
        float4 s2 = fma(S4[base + 64], decay, kg.z * delta); S4[base + 64] = s2; o4 = fma(s2, qg.z, o4);
        float4 s3 = fma(S4[base + 96], decay, kg.w * delta); S4[base + 96] = s3; o4 = fma(s3, qg.w, o4);
    }

    float inv_o = rsqrt(simd_sum(dot(o4, o4)) / 128.0f + Q4_RMS_EPS);
    float4 z4  = *(device const float4 *)(z_in + hv * 128 + col4);
    float4 nw4 = *(device const float4 *)(ssm_norm + col4);
    float4 sig_z = 1.0f / (1.0f + exp(-z4));
    *(device float4 *)(out_4096 + hv * 128 + col4) = o4 * inv_o * nw4 * sig_z;
}

// ============================================================================
// 5. QSA Sparse Attention + MQA 4-Token Block Indexer Kernels (10 layers)
// ============================================================================

// De-interleave Q|gate, apply head RMSNorm (256) + partial split-half RoPE (first 64 dims),
// write K & V into FP16 KV cache at position `pos`.
// Dispatch: 18 threadgroups (0..15 = Q heads, 16..17 = K/V heads) x 256 threads
kernel void qsa_qk_norm_rope_store(
    device const float *q_full    [[buffer(0)]], // [16 * 512] interleaved [q(256) | gate(256)]
    device const float *k_in      [[buffer(1)]], // [2 * 256]
    device const float *v_in      [[buffer(2)]], // [2 * 256]
    device const float *q_norm_w  [[buffer(3)]], // [256]
    device const float *k_norm_w  [[buffer(4)]], // [256]
    device float       *q_out     [[buffer(5)]], // [16 * 256]
    device float       *gate_out  [[buffer(6)]], // [16 * 256]
    device half        *k_cache   [[buffer(7)]], // [max_ctx, 2, 256]
    device half        *v_cache   [[buffer(8)]], // [max_ctx, 2, 256]
    constant uint      &pos       [[buffer(9)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_buf[256];
    threadgroup float tg_red[8];

    if (tgid < Q4_QSA_Q_HEADS) {
        uint h = tgid;
        float qv = q_full[h * 512 + d];
        gate_out[h * 256 + d] = q_full[h * 512 + 256 + d];

        float s2 = simd_sum(qv * qv);
        if (simd_lane == 0) tg_red[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += tg_red[i];
        float inv = rsqrt(tot / 256.0f + Q4_RMS_EPS);

        tg_buf[d] = qv * inv * q_norm_w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float val = tg_buf[d];
        if (d < Q4_QSA_ROPE_DIM) {
            uint half_r = Q4_QSA_ROPE_DIM >> 1; // 32
            uint pair   = d & 31;
            float inv_freq = pow(Q4_ROPE_THETA, -float(2 * pair) / float(Q4_QSA_ROPE_DIM));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            float x0 = tg_buf[pair];
            float x1 = tg_buf[pair + half_r];
            val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[h * 256 + d] = val;
    } else {
        uint hk = tgid - Q4_QSA_Q_HEADS; // 0 or 1
        float kv = k_in[hk * 256 + d];
        v_cache[(ulong)pos * 512UL + hk * 256 + d] = half(v_in[hk * 256 + d]);

        float s2 = simd_sum(kv * kv);
        if (simd_lane == 0) tg_red[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += tg_red[i];
        float inv = rsqrt(tot / 256.0f + Q4_RMS_EPS);

        tg_buf[d] = kv * inv * k_norm_w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float val = tg_buf[d];
        if (d < Q4_QSA_ROPE_DIM) {
            uint half_r = Q4_QSA_ROPE_DIM >> 1;
            uint pair   = d & 31;
            float inv_freq = pow(Q4_ROPE_THETA, -float(2 * pair) / float(Q4_QSA_ROPE_DIM));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            float x0 = tg_buf[pair];
            float x1 = tg_buf[pair + half_r];
            val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[(ulong)pos * 512UL + hk * 256 + d] = half(val);
    }
}

// QSA Indexer key pooling + query norm/RoPE
// Dispatch: 5 threadgroups (0..3 = idx Q heads, 4 = raw K + block pool) x 128 threads
kernel void qsa_indexer_update(
    device const float *idx_q_raw   [[buffer(0)]], // [4 * 128]
    device const float *idx_k_raw   [[buffer(1)]], // [128]
    device const float *idx_q_norm  [[buffer(2)]], // [128]
    device const float *idx_k_norm  [[buffer(3)]], // [128]
    device float       *idx_q_out   [[buffer(4)]], // [4 * 128]
    device half        *idx_k_raw_c [[buffer(5)]], // [max_ctx, 128]
    device half        *idx_k_pool  [[buffer(6)]], // [max_ctx/4, 128]
    constant uint      &pos         [[buffer(7)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint d                          [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_buf[128];
    threadgroup float tg_red[4];

    if (tgid < Q4_QSA_IDX_H) {
        uint h = tgid;
        float qv = idx_q_raw[h * 128 + d];
        float s2 = simd_sum(qv * qv);
        if (simd_lane == 0) tg_red[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) / 128.0f + Q4_RMS_EPS);
        tg_buf[d] = qv * inv * idx_q_norm[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float val = tg_buf[d];
        if (d < Q4_QSA_ROPE_DIM) {
            uint half_r = Q4_QSA_ROPE_DIM >> 1;
            uint pair   = d & 31;
            float inv_freq = pow(Q4_ROPE_THETA, -float(2 * pair) / float(Q4_QSA_ROPE_DIM));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            float x0 = tg_buf[pair], x1 = tg_buf[pair + half_r];
            val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_q_out[h * 128 + d] = val;
    } else {
        // Store raw indexer key
        idx_k_raw_c[(ulong)pos * 128UL + d] = half(idx_k_raw[d]);
        // Complete a 4-token block every 4th token
        if (((pos + 1) & 3u) == 0u) {
            uint blk = pos >> 2;
            uint base_p = blk << 2;
            float mean = 0.25f * (float(idx_k_raw_c[(ulong)(base_p + 0) * 128UL + d]) +
                                  float(idx_k_raw_c[(ulong)(base_p + 1) * 128UL + d]) +
                                  float(idx_k_raw_c[(ulong)(base_p + 2) * 128UL + d]) +
                                  idx_k_raw[d]);
            float s2 = simd_sum(mean * mean);
            if (simd_lane == 0) tg_red[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = rsqrt((tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) / 128.0f + Q4_RMS_EPS);
            tg_buf[d] = mean * inv * idx_k_norm[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float val = tg_buf[d];
            if (d < Q4_QSA_ROPE_DIM) {
                uint half_r = Q4_QSA_ROPE_DIM >> 1;
                uint pair   = d & 31;
                float inv_freq = pow(Q4_ROPE_THETA, -float(2 * pair) / float(Q4_QSA_ROPE_DIM));
                float ang = float(base_p) * inv_freq; // rotated to block's first member!
                float c = cos(ang), s = sin(ang);
                float x0 = tg_buf[pair], x1 = tg_buf[pair + half_r];
                val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            idx_k_pool[(ulong)blk * 128UL + d] = half(val);
        }
    }
}

// QSA Indexer block scoring (only needed when n_ctx > 2048)
kernel void qsa_indexer_score(
    device const float *idx_q      [[buffer(0)]], // [4 * 128]
    device const half  *idx_k_pool [[buffer(1)]], // [n_blocks * 128]
    device float       *scores     [[buffer(2)]], // [n_blocks]
    constant uint      &n_blocks   [[buffer(3)]],
    uint b                         [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    if (b >= n_blocks) return;
    float total = 0.0f;
    device const half *kp = idx_k_pool + (ulong)b * 128UL;
    for (uint h = 0; h < Q4_QSA_IDX_H; ++h) {
        float dot = 0.0f;
        for (uint d = simd_lane; d < 128; d += 32) {
            dot = fma(idx_q[h * 128 + d], float(kp[d]), dot);
        }
        dot = simd_sum(dot);
        total += max(dot, 0.0f);
    }
    if (simd_lane == 0) {
        scores[b] = total * rsqrt(128.0f);
    }
}

// Select top-512 causal block indices from scores[n_blocks] on GPU (for n_ctx > 2048)
// Dispatch: 1 threadgroup x 1 thread (only runs when n_ctx > 2048; fast for typical n_blocks <= 4096)
kernel void qsa_select_top512(
    device float *scores     [[buffer(0)]], // [n_blocks] (modified in-place as scratch)
    device int   *sel_blocks [[buffer(1)]], // [512]
    constant uint &n_blocks  [[buffer(2)]],
    uint tid                 [[thread_index_in_threadgroup]])
{
    if (tid != 0) return;
    uint k_sel = min(n_blocks, 512u);
    for (uint k = 0; k < k_sel; ++k) {
        float best_s = -1.0f;
        int   best_b = -1;
        for (uint b = 0; b < n_blocks; ++b) {
            if (scores[b] > best_s) {
                best_s = scores[b];
                best_b = int(b);
            }
        }
        sel_blocks[k] = best_b;
        if (best_b >= 0) scores[best_b] = -2.0f;
    }
    for (uint k = k_sel; k < 512u; ++k) sel_blocks[k] = -1;
}

// Online-softmax GQA Attention + Output Sigmoid Gate (16 Q heads, 2 KV heads, head_dim=256)
// When use_sparse == 0 (n_ctx <= 2048): attends to all tokens 0..n_ctx-1.
// When use_sparse == 1 (n_ctx > 2048): attends to selected top-512 blocks in sel_blocks[512] + tail.
// Dispatch: 16 threadgroups (one per Q head) x 256 threads
kernel void qsa_attention_gated(
    device const float *q_in       [[buffer(0)]], // [16 * 256]
    device const float *gate_in    [[buffer(1)]], // [16 * 256]
    device const half  *k_cache    [[buffer(2)]], // [max_ctx, 2, 256]
    device const half  *v_cache    [[buffer(3)]], // [max_ctx, 2, 256]
    device const int   *sel_blocks [[buffer(4)]], // [512] selected block IDs when sparse
    device float       *attn_out   [[buffer(5)]], // [16 * 256]
    constant uint      &n_ctx      [[buffer(6)]], // number of valid tokens (pos + 1)
    constant uint      &use_sparse [[buffer(7)]],
    uint h                         [[threadgroup_position_in_grid]],
    uint d                         [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    uint hk = h >> 3; // 16 Q heads / 2 KV heads = 8 Q heads per KV head
    float qd = q_in[h * 256 + d];
    const float kq_scale = 1.0f / 16.0f; // 1 / sqrt(256)

    threadgroup float tg_red[8];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_v = 0.0f;

    uint n_iters = use_sparse ? (512u * 4u + (n_ctx & 3u)) : n_ctx;
    uint tail_start = n_ctx & ~3u;

    for (uint step = 0; step < n_iters; ++step) {
        uint t;
        if (!use_sparse) {
            t = step;
        } else if (step < 512u * 4u) {
            int blk = sel_blocks[step >> 2];
            if (blk < 0) continue;
            t = uint(blk) * 4u + (step & 3u);
        } else {
            t = tail_start + (step - 512u * 4u);
        }

        ulong kv_off = (ulong)t * 512UL + (ulong)hk * 256UL + (ulong)d;
        float kd = float(k_cache[kv_off]);
        float vd = float(v_cache[kv_off]);

        float prod = simd_sum(qd * kd);
        if (simd_lane == 0) tg_red[simd_id] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = (tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3] +
                       tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7]) * kq_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float new_m = max(m_max, score);
        float alpha = exp(m_max - new_m);
        float p     = exp(score - new_m);
        acc_v = fma(acc_v, alpha, p * vd);
        l_sum = fma(l_sum, alpha, p);
        m_max = new_m;
    }

    float out_val = (l_sum > 0.0f) ? (acc_v / l_sum) : 0.0f;
    attn_out[h * 256 + d] = out_val * fast_sigmoid(gate_in[h * 256 + d]);
}

// ============================================================================
// 6. Fused Single-Dispatch MoE Layer Kernels (Trick #1: On-Chip SRAM Fusion)
// ============================================================================

// Step 1A: High-Occupancy Multi-Core FP16 Router GEMV (256 experts in FP16 -> 2x LESS BW, 42 MB saved/tok!)
// Dispatch: 65 threadgroups x 128 threads (tg 0..63 = 256 experts, 4/TG; tg 64 = shared gate)
kernel void moe_router_gemv(
    device const float *x          [[buffer(0)]], // [2048]
    device const half  *w_router   [[buffer(1)]], // [256, 2048] FP16 (converted at load time -> 2x faster!)
    device const float *w_sh_gate  [[buffer(2)]], // [2048] F32
    device float       *logits_out [[buffer(3)]], // [257] (0..255 router logits, 256 shared gate logit)
    uint tgid                      [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    device const float4 *x4 = (device const float4 *)x;
    if (tgid < 64) {
        uint e = tgid * 4 + simd_id;
        device const half4 *wr4 = (device const half4 *)(w_router + (ulong)e * 2048UL);
        float acc = 0.0f;
        for (uint i = simd_lane; i < 512; i += 32) {
            acc += dot(float4(wr4[i]), x4[i]);
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) logits_out[e] = acc;
    } else if (simd_id == 0) {
        device const float4 *ws4 = (device const float4 *)w_sh_gate;
        float acc = 0.0f;
        for (uint i = simd_lane; i < 512; i += 32) {
            acc += dot(ws4[i], x4[i]);
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) logits_out[256] = acc;
    }
}

// Step 1B: Softmax + Top-8 Selection + Renorm + Shared Gate Sigmoid (1 threadgroup x 256 threads)
kernel void moe_router_select(
    device const float *logits_in [[buffer(0)]], // [257]
    device uint        *top_ids   [[buffer(1)]], // [8]
    device float       *top_w     [[buffer(2)]], // [9]
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float probs[256];
    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];

    float val = logits_in[tid];
    float mx = simd_max(val);
    if (simd_lane == 0) tg_max[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_l = max(max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3])),
                      max(max(tg_max[4], tg_max[5]), max(tg_max[6], tg_max[7])));

    float ex = exp(val - max_l);
    float sm = simd_sum(ex);
    if (simd_lane == 0) tg_sum[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = 1.0f / (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] +
                          tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]);
    probs[tid] = ex * inv_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sel_sum = 0.0f;
        for (uint k = 0; k < Q4_TOP_K; ++k) {
            float best_p = -1.0f; uint best_e = 0;
            for (uint e = 0; e < 256; ++e) {
                if (probs[e] > best_p) { best_p = probs[e]; best_e = e; }
            }
            top_ids[k] = best_e;
            top_w[k]   = best_p;
            sel_sum   += best_p;
            probs[best_e] = -2.0f;
        }
        float inv_sel = 1.0f / max(sel_sum, 1e-12f);
        for (uint k = 0; k < Q4_TOP_K; ++k) top_w[k] *= inv_sel;
        top_w[8] = fast_sigmoid(logits_in[256]);
    }
}

// Step 2: Fused Gate + Up + SwiGLU for ALL 8 Routed Experts (Q2_G128) + 1 Shared Expert (Q4_0)
// Zero threadgroup SRAM allocation -> maximum M5 GPU occupancy! x[2048] (8 KB) hits M5 L1 cache directly.
// Dispatch: (512 / 4 = 128) threadgroups in X, 9 in Y, 128 threads/TG
kernel void moe_fused_gate_up_swiglu(
    device const float   *x          [[buffer(0)]], // [2048]
    device const uint8_t *w_gate_exp [[buffer(1)]], // [256, 512, 2048] Q2_G128
    device const uint8_t *w_up_exp   [[buffer(2)]], // [256, 512, 2048] Q2_G128
    device const uint8_t *w_gate_sh  [[buffer(3)]], // [512, 2048] Q4_0
    device const uint8_t *w_up_sh    [[buffer(4)]], // [512, 2048] Q4_0
    device const uint    *top_ids    [[buffer(5)]], // [8]
    device float         *inter      [[buffer(6)]], // [9, 512]
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  simd_lane                  [[thread_index_in_simdgroup]],
    uint  simd_id                    [[simdgroup_index_in_threadgroup]])
{
    uint row  = tgid.x * 4 + simd_id;
    uint slot = tgid.y;
    if (row >= Q4_MOE_INTER) return;

    device const float4 *x4 = (device const float4 *)x;
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if (slot < Q4_TOP_K) {
        uint exp_id = top_ids[slot];
        ulong exp_off = ((ulong)exp_id * 512UL + (ulong)row) * (16UL * 36UL);
        device const block_q2_g128 *bg = (device const block_q2_g128 *)(w_gate_exp + exp_off);
        device const block_q2_g128 *bu = (device const block_q2_g128 *)(w_up_exp   + exp_off);

        #pragma unroll 4
        for (uint b = 0; b < 16; ++b) {
            float4 xv = x4[b * 32 + simd_lane];
            float xsum = (xv.x + xv.y) + (xv.z + xv.w);

            uint8_t qg = bg[b].qs[simd_lane];
            float gq = dot(float4((qg >> 0) & 3u, (qg >> 2) & 3u, (qg >> 4) & 3u, (qg >> 6) & 3u), xv);
            g_acc = fma(float(bg[b].d), gq, fma(float(bg[b].m), xsum, g_acc));

            uint8_t qu = bu[b].qs[simd_lane];
            float uq = dot(float4((qu >> 0) & 3u, (qu >> 2) & 3u, (qu >> 4) & 3u, (qu >> 6) & 3u), xv);
            u_acc = fma(float(bu[b].d), uq, fma(float(bu[b].m), xsum, u_acc));
        }
    } else {
        ulong row_off = (ulong)row * 64UL * 18UL;
        device const block_q4_0 *bg = (device const block_q4_0 *)(w_gate_sh + row_off);
        device const block_q4_0 *bu = (device const block_q4_0 *)(w_up_sh   + row_off);

        for (uint b = simd_lane; b < 64; b += 32) {
            device const float4 *xb = x4 + (b << 3);
            float gsq = 0.0f, usq = 0.0f, sx_sum = 0.0f;
            for (uint g = 0; g < 4; ++g) {
                float4 xl = xb[g], xh = xb[g + 4];
                sx_sum += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
                uint j = g << 2;
                uint8_t g0=bg[b].qs[j+0], g1=bg[b].qs[j+1], g2=bg[b].qs[j+2], g3=bg[b].qs[j+3];
                gsq += dot(float4(g0&15u, g1&15u, g2&15u, g3&15u), xl)
                     + dot(float4(g0>>4,  g1>>4,  g2>>4,  g3>>4),  xh);
                uint8_t u0=bu[b].qs[j+0], u1=bu[b].qs[j+1], u2=bu[b].qs[j+2], u3=bu[b].qs[j+3];
                usq += dot(float4(u0&15u, u1&15u, u2&15u, u3&15u), xl)
                     + dot(float4(u0>>4,  u1>>4,  u2>>4,  u3>>4),  xh);
            }
            g_acc = fma(float(bg[b].d), gsq - 8.0f * sx_sum, g_acc);
            u_acc = fma(float(bu[b].d), usq - 8.0f * sx_sum, u_acc);
        }
    }

    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (simd_lane == 0) {
        inter[slot * Q4_MOE_INTER + row] = fast_silu(g_acc) * u_acc;
    }
}

// Step 3: Fused Down-Projection + Weighted Reduction Across All 8 Routed + 1 Shared Expert
// Zero threadgroup SRAM cap -> 4x higher GPU occupancy; inter[9*512] (18 KB) stays hot in M5 L1/L2!
// Dispatch: (2048 / 4 = 512) threadgroups x 128 threads
kernel void moe_fused_down_reduce(
    device const float   *inter      [[buffer(0)]], // [9, 512]
    device const uint8_t *w_down_exp [[buffer(1)]], // [256, 2048, 512] Q2_G128
    device const uint8_t *w_down_sh  [[buffer(2)]], // [2048, 512] Q4_0
    device const uint    *top_ids    [[buffer(3)]], // [8]
    device const float   *top_w      [[buffer(4)]], // [9]
    device float         *out_2048   [[buffer(5)]], // [2048]
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row >= Q4_HIDDEN) return;

    device const float4 *i4 = (device const float4 *)inter;
    float total = 0.0f;

    // 1. Accumulate 8 routed experts (Q2_G128: 4 blocks of 128 per 512-element row)
    for (uint k = 0; k < Q4_TOP_K; ++k) {
        uint  exp_id = top_ids[k];
        float rw     = top_w[k];
        ulong row_off = ((ulong)exp_id * 2048UL + (ulong)row) * (4UL * 36UL);
        device const block_q2_g128 *bd = (device const block_q2_g128 *)(w_down_exp + row_off);

        float acc = 0.0f;
        uint i_base = k * 128 + simd_lane; // 512 floats = 128 float4s per expert
        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            float4 xv = i4[i_base + b * 32];
            float xsum = (xv.x + xv.y) + (xv.z + xv.w);
            uint8_t q = bd[b].qs[simd_lane];
            float qx = dot(float4((q >> 0) & 3u, (q >> 2) & 3u, (q >> 4) & 3u, (q >> 6) & 3u), xv);
            acc = fma(float(bd[b].d), qx, fma(float(bd[b].m), xsum, acc));
        }
        total = fma(rw, acc, total);
    }

    // 2. Accumulate 1 shared expert (Q4_0: 16 blocks of 32 per 512-element row)
    if (simd_lane < 16) {
        device const block_q4_0 *bs =
            (device const block_q4_0 *)(w_down_sh + (ulong)row * 16UL * 18UL);
        device const float4 *xb = i4 + (8 * 128) + (simd_lane << 3);
        float sq = 0.0f, sx_sum = 0.0f;
        for (uint g = 0; g < 4; ++g) {
            float4 xl = xb[g], xh = xb[g + 4];
            sx_sum += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
            uint j = g << 2;
            uint8_t a0=bs[simd_lane].qs[j+0], a1=bs[simd_lane].qs[j+1], a2=bs[simd_lane].qs[j+2], a3=bs[simd_lane].qs[j+3];
            sq += dot(float4(a0&15u, a1&15u, a2&15u, a3&15u), xl)
                + dot(float4(a0>>4,  a1>>4,  a2>>4,  a3>>4),  xh);
        }
        total = fma(top_w[8] * float(bs[simd_lane].d), sq - 8.0f * sx_sum, total);
    }

    total = simd_sum(total);
    if (simd_lane == 0) {
        out_2048[row] = total;
    }
}

// ============================================================================
// 7. Utility Kernels (broadcast embedding to 4 HC streams, 2-stage GPU argmax)
// ============================================================================
kernel void hc_init_broadcast(
    device const float *emb    [[buffer(0)]], // [2048]
    device float       *res_hc [[buffer(1)]], // [8192]
    uint j                     [[thread_position_in_grid]])
{
    if (j >= Q4_HIDDEN) return;
    float v = emb[j];
    res_hc[0 * Q4_HIDDEN + j] = v;
    res_hc[1 * Q4_HIDDEN + j] = v;
    res_hc[2 * Q4_HIDDEN + j] = v;
    res_hc[3 * Q4_HIDDEN + j] = v;
}

// 2-Stage Parallel GPU Greedy Argmax over 248,320 logits (eliminates 1 MB CPU scan per token!)
// Stage 1: 256 threadgroups x 256 threads -> 256 (val, idx) partial maxima
kernel void argmax_stage1(
    device const float *logits [[buffer(0)]],
    device float       *p_vals [[buffer(1)]], // [256]
    device int         *p_ids  [[buffer(2)]], // [256]
    constant uint      &N      [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    float best_v = -INFINITY;
    int   best_i = 0;
    for (uint i = tgid * 256 + tid; i < N; i += 256 * 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    threadgroup float sv[256];
    threadgroup int   si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        p_vals[tgid] = sv[0];
        p_ids[tgid]  = si[0];
    }
}

// Stage 2: 1 threadgroup x 256 threads -> single int32 greedy token ID
kernel void argmax_stage2(
    device const float *p_vals [[buffer(0)]], // [256]
    device const int   *p_ids  [[buffer(1)]], // [256]
    device int         *out_id [[buffer(2)]], // [1]
    uint tid                   [[thread_index_in_threadgroup]])
{
    threadgroup float sv[256];
    threadgroup int   si[256];
    sv[tid] = p_vals[tid];
    si[tid] = p_ids[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_id[0] = si[0];
}

// ============================================================================
// 8. Batched Prefill Kernels (B tokens at once, paired with M5 NAX GEMM!)
// ============================================================================

kernel void hc_init_broadcast_batch(
    device const float *emb    [[buffer(0)]], // [B, 2048]
    device float       *res_hc [[buffer(1)]], // [B, 8192]
    uint2 gid                  [[thread_position_in_grid]])
{
    uint j = gid.x, b = gid.y;
    if (j >= Q4_HIDDEN) return;
    float v = emb[b * Q4_HIDDEN + j];
    uint base = b * Q4_HC_DIM;
    res_hc[base + 0 * Q4_HIDDEN + j] = v;
    res_hc[base + 1 * Q4_HIDDEN + j] = v;
    res_hc[base + 2 * Q4_HIDDEN + j] = v;
    res_hc[base + 3 * Q4_HIDDEN + j] = v;
}

// Fused float4 Grouped RMSNorm -> FP16 (eliminates 80 full f32_to_f16 passes over [B, 8192]!)
kernel void hc_grouped_rmsnorm_batch(
    device const float *x     [[buffer(0)]], // [B, 8192]
    device const float *w     [[buffer(1)]], // [8192]
    device half        *xn_h  [[buffer(2)]], // [B, 8192] FP16 (direct NAX input!)
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint  tid                 [[thread_index_in_threadgroup]],
    uint  simd_lane           [[thread_index_in_simdgroup]],
    uint  simd_id             [[simdgroup_index_in_threadgroup]])
{
    uint c = tgid.x, b = tgid.y;
    uint wbase4 = (c * Q4_HIDDEN) >> 2;
    uint xbase4 = (b * Q4_HC_DIM + c * Q4_HIDDEN) >> 2;
    device const float4 *x4 = (device const float4 *)x + xbase4;
    device const float4 *w4 = (device const float4 *)w + wbase4;
    device half4        *h4 = (device half4 *)xn_h + xbase4;

    float4 v0 = x4[tid];
    float4 v1 = x4[tid + 256];
    float ss = dot(v0, v0) + dot(v1, v1);
    ss = simd_sum(ss);
    threadgroup float tg_ss[8];
    if (simd_lane == 0) tg_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]) +
                    (tg_ss[4] + tg_ss[5]) + (tg_ss[6] + tg_ss[7]);
        tg_ss[0] = rsqrt(tot / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_ss[0];
    h4[tid]       = half4(v0 * inv * w4[tid]);
    h4[tid + 256] = half4(v1 * inv * w4[tid + 256]);
}

// Fused SiLU(lo_inj[b, 0..255]) -> packed FP16 dst[b, 0..255] (eliminates 80 f32_to_f16 passes!)
kernel void hc_silu_256_batch(
    device const float *lo_inj  [[buffer(0)]], // [B, 260]
    device half        *lo_f16  [[buffer(1)]], // [B, 256] packed FP16
    constant uint      &stride  [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    if (gid.x < Q4_HC_LR) {
        float v = lo_inj[gid.y * stride + gid.x];
        lo_f16[gid.y * Q4_HC_LR + gid.x] = half(fast_silu(v));
    }
}

// Fused FP16-xn + Gate Sigmoid + 4-Stream Collapse -> direct FP16 b_f16_tmp[B, 2048]!
// Eliminates ALL 80 f32_to_f16(b_cur) passes + halves xn bandwidth!
kernel void hc_gate_collapse_batch(
    device const half  *xn_h      [[buffer(0)]], // [B, 8192] FP16
    device const float *gate      [[buffer(1)]], // [B, 8192] FP32
    device half        *mixed_f16 [[buffer(2)]], // [B, 2048] FP16
    uint2 gid                     [[thread_position_in_grid]])
{
    uint j4 = gid.x, b = gid.y;
    if (j4 >= (Q4_HIDDEN >> 2)) return;
    uint base4 = (b * Q4_HC_DIM) >> 2;
    device const half4  *xh4 = (device const half4 *)xn_h + base4;
    device const float4 *g4  = (device const float4 *)gate + base4;
    float4 acc = float4(0.0f);
    for (uint c = 0; c < Q4_HC; ++c) {
        uint idx4 = c * (Q4_HIDDEN >> 2) + j4;
        float4 gv = g4[idx4];
        acc = fma(float4(xh4[idx4]), 1.0f / (1.0f + exp(-gv)), acc);
    }
    ((device half4 *)mixed_f16)[b * (Q4_HIDDEN >> 2) + j4] = half4(acc * 0.25f);
}

kernel void hc_combine_batch(
    device float       *res_hc    [[buffer(0)]], // [B, 8192]
    device const float *block_out [[buffer(1)]], // [B, 2048]
    device const float *lo_inj    [[buffer(2)]], // [B, 260] (inject at +256)
    uint2 gid                     [[thread_position_in_grid]])
{
    uint j = gid.x, b = gid.y;
    if (j >= Q4_HIDDEN) return;
    float bo = block_out[b * Q4_HIDDEN + j];
    uint rbase = b * Q4_HC_DIM;
    uint ibase = b * (Q4_HC_LR + Q4_HC) + Q4_HC_LR;
    for (uint c = 0; c < Q4_HC; ++c) {
        float w = 2.0f * fast_sigmoid(lo_inj[ibase + c]);
        res_hc[rbase + c * Q4_HIDDEN + j] = fma(w, bo, res_hc[rbase + c * Q4_HIDDEN + j]);
    }
}

// FUSED Prefill hc_combine_batch + NEXT hc_grouped_rmsnorm_batch -> FP16 b_xn!
// Eliminates 79 kernel launches and 380 MB of redundant b_res_hc DRAM reads per prefill!
// Dispatch: grid = (4, B, 1), threads = (256, 1, 1)
kernel void hc_combine_and_norm_batch(
    device float       *res_hc    [[buffer(0)]], // [B, 8192] updated in-place
    device const float *block_out [[buffer(1)]], // [B, 2048]
    device const float *lo_inj    [[buffer(2)]], // [B, 260] (inject at +256)
    device const float *next_w    [[buffer(3)]], // [8192]
    device half        *xn_h      [[buffer(4)]], // [B, 8192] FP16
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  simd_lane               [[thread_index_in_simdgroup]],
    uint  simd_id                 [[simdgroup_index_in_threadgroup]])
{
    uint c = tgid.x, b = tgid.y;
    uint wbase4 = (c * Q4_HIDDEN) >> 2;
    uint xbase4 = (b * Q4_HC_DIM + c * Q4_HIDDEN) >> 2;
    device float4       *r4 = (device float4 *)res_hc + xbase4;
    device const float4 *b4 = (device const float4 *)(block_out + b * Q4_HIDDEN);
    device const float4 *w4 = (device const float4 *)next_w + wbase4;
    device half4        *h4 = (device half4 *)xn_h + xbase4;

    float inj_w = 2.0f * fast_sigmoid(lo_inj[b * (Q4_HC_LR + Q4_HC) + Q4_HC_LR + c]);
    float4 v0 = fma(inj_w, b4[tid],       r4[tid]);
    float4 v1 = fma(inj_w, b4[tid + 256], r4[tid + 256]);
    r4[tid]       = v0;
    r4[tid + 256] = v1;

    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_ss[8];
    if (simd_lane == 0) tg_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]) +
                    (tg_ss[4] + tg_ss[5]) + (tg_ss[6] + tg_ss[7]);
        tg_ss[0] = rsqrt(tot / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_ss[0];
    h4[tid]       = half4(v0 * inv * w4[tid]);
    h4[tid + 256] = half4(v1 * inv * w4[tid + 256]);
}

kernel void ple_gate_and_norm_batch(
    device const float *ple_key    [[buffer(0)]], // [B, 8192]
    device const float *ple_value  [[buffer(1)]], // [B, 2048]
    device const float *res_hc     [[buffer(2)]], // [B, 8192]
    device const float *norm_key   [[buffer(3)]], // [8192]
    device const float *norm_query [[buffer(4)]], // [8192]
    device const float *norm_conv  [[buffer(5)]], // [8192]
    device float       *gated_out  [[buffer(6)]], // [B, 8192]
    device float       *normed_out [[buffer(7)]], // [B, 8192]
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  simd_lane                [[thread_index_in_simdgroup]],
    uint  simd_id                  [[simdgroup_index_in_threadgroup]])
{
    uint c = tgid.x, b = tgid.y;
    uint wbase = c * Q4_HIDDEN;
    uint xbase = b * Q4_HC_DIM + wbase;
    uint vbase = b * Q4_HIDDEN;

    float ss_k = 0.0f, ss_q = 0.0f;
    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        float kv = ple_key[xbase + j], qv = res_hc[xbase + j];
        ss_k = fma(kv, kv, ss_k); ss_q = fma(qv, qv, ss_q);
    }
    ss_k = simd_sum(ss_k); ss_q = simd_sum(ss_q);
    threadgroup float tg_k[8], tg_q[8], tg_s[8];
    if (simd_lane == 0) { tg_k[simd_id] = ss_k; tg_q[simd_id] = ss_q; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (uint i = 0; i < 8; ++i) { tk += tg_k[i]; tq += tg_q[i]; }
        tg_k[0] = rsqrt(tk / float(Q4_HIDDEN) + Q4_RMS_EPS);
        tg_q[0] = rsqrt(tq / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_k = tg_k[0], inv_q = tg_q[0];

    float dot = 0.0f;
    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        dot = fma(ple_key[xbase + j] * inv_k * norm_key[wbase + j],
                  res_hc[xbase + j]  * inv_q * norm_query[wbase + j], dot);
    }
    dot = simd_sum(dot);
    if (simd_lane == 0) tg_s[simd_id] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < 8; ++i) s += tg_s[i];
        s *= rsqrt(float(Q4_HIDDEN));
        float mag = sqrt(max(abs(s), 1e-6f));
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        tg_s[0] = fast_sigmoid(sgn * mag);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = tg_s[0];

    float ss_g = 0.0f;
    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        float g = ple_value[vbase + j] * gate;
        gated_out[xbase + j] = g;
        ss_g = fma(g, g, ss_g);
    }
    ss_g = simd_sum(ss_g);
    if (simd_lane == 0) tg_k[simd_id] = ss_g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tg = 0.0f;
        for (uint i = 0; i < 8; ++i) tg += tg_k[i];
        tg_k[0] = rsqrt(tg / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_g = tg_k[0];
    for (uint j = tid; j < Q4_HIDDEN; j += 256) {
        normed_out[xbase + j] = gated_out[xbase + j] * inv_g * norm_conv[wbase + j];
    }
}

// Dilated causal conv1d across B tokens keeping the 9-tap history in registers!
kernel void ple_dilated_conv_add_batch(
    device const float *normed     [[buffer(0)]], // [B, 8192]
    device const float *gated      [[buffer(1)]], // [B, 8192]
    device const float *conv_w     [[buffer(2)]], // [8192, 4]
    device float       *conv_state [[buffer(3)]], // [9, 8192]
    device float       *res_hc     [[buffer(4)]], // [B, 8192]
    constant uint      &B          [[buffer(5)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= Q4_HC_DIM) return;
    float h[9];
    for (uint r = 0; r < 9; ++r) h[r] = conv_state[r * Q4_HC_DIM + ch];
    device const float *w = conv_w + ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint t = 0; t < B; ++t) {
        uint idx = t * Q4_HC_DIM + ch;
        float cur = normed[idx];
        float y = fma(w0, h[0], fma(w1, h[3], fma(w2, h[6], w3 * cur)));
        res_hc[idx] += gated[idx] + fast_silu(y);
        for (uint r = 0; r < 8; ++r) h[r] = h[r + 1];
        h[8] = cur;
    }
    for (uint r = 0; r < 9; ++r) conv_state[r * Q4_HC_DIM + ch] = h[r];
}

// Batched GDN conv1d across B tokens keeping the 3-tap history in registers!
kernel void gdn_conv1d_silu_batch(
    device const float *qkvz_in    [[buffer(0)]], // [B, 12288] (first 8192 is qkv)
    device const float *conv_w     [[buffer(1)]], // [8192, 4]
    device float       *conv_state [[buffer(2)]], // [3, 8192]
    device float       *qkv_out    [[buffer(3)]], // [B, 8192]
    constant uint      &B          [[buffer(4)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= Q4_GDN_CONV_DIM) return;
    float x0 = conv_state[0 * Q4_GDN_CONV_DIM + ch];
    float x1 = conv_state[1 * Q4_GDN_CONV_DIM + ch];
    float x2 = conv_state[2 * Q4_GDN_CONV_DIM + ch];
    device const float *w = conv_w + ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint t = 0; t < B; ++t) {
        float x3 = qkvz_in[t * (Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM) + ch];
        float y  = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
        qkv_out[t * Q4_GDN_CONV_DIM + ch] = fast_silu(y);
        x0 = x1; x1 = x2; x2 = x3;
    }
    conv_state[0 * Q4_GDN_CONV_DIM + ch] = x0;
    conv_state[1 * Q4_GDN_CONV_DIM + ch] = x1;
    conv_state[2 * Q4_GDN_CONV_DIM + ch] = x2;
}

// REGISTER-PINNED 16-Chunk Gated DeltaNet Prefill (512 TGs = 32 V-heads x 16 dv-chunks, 32 threads/TG, 1 KB SRAM!)
// Entire recurrent state S lives in 8 hardware float4 registers (s0..s7) per lane — ZERO SRAM/L2/DRAM state traffic
// during all B tokens, ZERO threadgroup barriers, straight-line float4 FMAs, 2-cycle simd_shuffle_xor(16/8)!
kernel void gdn_delta_rule_batch(
    device const float *qkv_conv [[buffer(0)]], // [B, 8192]
    device const float *ba_in    [[buffer(1)]], // [B, 64]
    device const float *ssm_dt   [[buffer(2)]], // [32]
    device const float *ssm_a    [[buffer(3)]], // [32]
    device float       *S_all    [[buffer(4)]], // [32, 128, 128]
    device float       *out_raw  [[buffer(5)]], // [B, 4096] pre-norm raw recurrence output
    constant uint      &B        [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint hv    = tgid.x;        // 0..31 V-head
    uint chunk = tgid.y;        // 0..15 (8 dv cols per chunk)
    uint hk    = hv & 15u;      // GGUF tiled K-head mapping
    uint col   = lane & 7u;     // 0..7
    uint qtr_k = lane >> 3;     // 0..3 -> 32 dk rows per lane
    uint dv    = (chunk << 3) + col;
    uint dk0   = qtr_k << 5;

    threadgroup float4 sq4[32]; // 512 B
    threadgroup float4 sk4[32]; // 512 B (1 KB total SRAM -> max occupancy!)

    device float *S = S_all + hv * (128 * 128);
    // 1. Load 32 state elements into 8 float4 hardware registers ONCE at t=0
    float4 s0 = float4(S[(dk0+ 0)*128+dv], S[(dk0+ 1)*128+dv], S[(dk0+ 2)*128+dv], S[(dk0+ 3)*128+dv]);
    float4 s1 = float4(S[(dk0+ 4)*128+dv], S[(dk0+ 5)*128+dv], S[(dk0+ 6)*128+dv], S[(dk0+ 7)*128+dv]);
    float4 s2 = float4(S[(dk0+ 8)*128+dv], S[(dk0+ 9)*128+dv], S[(dk0+10)*128+dv], S[(dk0+11)*128+dv]);
    float4 s3 = float4(S[(dk0+12)*128+dv], S[(dk0+13)*128+dv], S[(dk0+14)*128+dv], S[(dk0+15)*128+dv]);
    float4 s4 = float4(S[(dk0+16)*128+dv], S[(dk0+17)*128+dv], S[(dk0+18)*128+dv], S[(dk0+19)*128+dv]);
    float4 s5 = float4(S[(dk0+20)*128+dv], S[(dk0+21)*128+dv], S[(dk0+22)*128+dv], S[(dk0+23)*128+dv]);
    float4 s6 = float4(S[(dk0+24)*128+dv], S[(dk0+25)*128+dv], S[(dk0+26)*128+dv], S[(dk0+27)*128+dv]);
    float4 s7 = float4(S[(dk0+28)*128+dv], S[(dk0+29)*128+dv], S[(dk0+30)*128+dv], S[(dk0+31)*128+dv]);

    float dt_b = ssm_dt[hv];
    float a_v  = ssm_a[hv];
    threadgroup const float4 *kp = sk4 + (qtr_k << 3);
    threadgroup const float4 *qp = sq4 + (qtr_k << 3);

    // 2. Run ALL B tokens 100% in hardware registers (ZERO state memory traffic!)
    for (uint t = 0; t < B; ++t) {
        device const float *qkv_t = qkv_conv + t * Q4_GDN_CONV_DIM;
        float4 q4 = *(device const float4 *)(qkv_t + hk * 128 + (lane << 2));
        float4 k4 = *(device const float4 *)(qkv_t + 2048 + hk * 128 + (lane << 2));
        float inv_q = rsqrt(simd_sum(dot(q4, q4)) + Q4_RMS_EPS) * rsqrt(128.0f);
        float inv_k = rsqrt(simd_sum(dot(k4, k4)) + Q4_RMS_EPS);
        sq4[lane] = q4 * inv_q;
        sk4[lane] = k4 * inv_k;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float vv    = qkv_t[4096 + hv * 128 + dv];
        float beta  = fast_sigmoid(ba_in[t * 64 + hv]);
        float decay = exp(fast_softplus(ba_in[t * 64 + 32 + hv] + dt_b) * a_v);

        float4 k0=kp[0], k1=kp[1], k2=kp[2], k3=kp[3], k4v=kp[4], k5=kp[5], k6=kp[6], k7=kp[7];
        float vp = (dot(s0, k0)  + dot(s1, k1)) + (dot(s2, k2) + dot(s3, k3))
                 + (dot(s4, k4v) + dot(s5, k5)) + (dot(s6, k6) + dot(s7, k7));
        vp += simd_shuffle_xor(vp, 16);
        vp += simd_shuffle_xor(vp, 8);
        float delta = beta * (vv - vp * decay);

        s0 = fma(s0, decay, k0  * delta); s1 = fma(s1, decay, k1 * delta);
        s2 = fma(s2, decay, k2  * delta); s3 = fma(s3, decay, k3 * delta);
        s4 = fma(s4, decay, k4v * delta); s5 = fma(s5, decay, k5 * delta);
        s6 = fma(s6, decay, k6  * delta); s7 = fma(s7, decay, k7 * delta);

        float o = (dot(s0, qp[0]) + dot(s1, qp[1])) + (dot(s2, qp[2]) + dot(s3, qp[3]))
                + (dot(s4, qp[4]) + dot(s5, qp[5])) + (dot(s6, qp[6]) + dot(s7, qp[7]));
        o += simd_shuffle_xor(o, 16);
        o += simd_shuffle_xor(o, 8);
        if (qtr_k == 0) {
            out_raw[t * Q4_GDN_VAL_DIM + hv * 128 + dv] = o;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Write updated S back to DRAM/L2 ONCE after all B tokens
    S[(dk0+ 0)*128+dv]=s0.x; S[(dk0+ 1)*128+dv]=s0.y; S[(dk0+ 2)*128+dv]=s0.z; S[(dk0+ 3)*128+dv]=s0.w;
    S[(dk0+ 4)*128+dv]=s1.x; S[(dk0+ 5)*128+dv]=s1.y; S[(dk0+ 6)*128+dv]=s1.z; S[(dk0+ 7)*128+dv]=s1.w;
    S[(dk0+ 8)*128+dv]=s2.x; S[(dk0+ 9)*128+dv]=s2.y; S[(dk0+10)*128+dv]=s2.z; S[(dk0+11)*128+dv]=s2.w;
    S[(dk0+12)*128+dv]=s3.x; S[(dk0+13)*128+dv]=s3.y; S[(dk0+14)*128+dv]=s3.z; S[(dk0+15)*128+dv]=s3.w;
    S[(dk0+16)*128+dv]=s4.x; S[(dk0+17)*128+dv]=s4.y; S[(dk0+18)*128+dv]=s4.z; S[(dk0+19)*128+dv]=s4.w;
    S[(dk0+20)*128+dv]=s5.x; S[(dk0+21)*128+dv]=s5.y; S[(dk0+22)*128+dv]=s5.z; S[(dk0+23)*128+dv]=s5.w;
    S[(dk0+24)*128+dv]=s6.x; S[(dk0+25)*128+dv]=s6.y; S[(dk0+26)*128+dv]=s6.z; S[(dk0+27)*128+dv]=s6.w;
    S[(dk0+28)*128+dv]=s7.x; S[(dk0+29)*128+dv]=s7.y; S[(dk0+30)*128+dv]=s7.z; S[(dk0+31)*128+dv]=s7.w;
}

// Epilogue: Zero-barrier 1-simdgroup float4 RMSNorm + Sigmoid Gate -> direct FP16 b_f16_tmp for ssm_out NAX!
// Dispatch: grid = (32, B, 1), threads = (32, 1, 1)
kernel void gdn_rms_sigmoid_to_f16_batch(
    device const float *out_raw  [[buffer(0)]], // [B, 4096]
    device const float *qkvz_in  [[buffer(1)]], // [B, 12288] (z at +8192)
    device const float *ssm_norm [[buffer(2)]], // [128]
    device half        *out_f16  [[buffer(3)]], // [B, 4096] FP16 (direct NAX input for ssm_out!)
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint hv = tgid.x, t = tgid.y;
    uint col4 = lane << 2;
    uint base = t * Q4_GDN_VAL_DIM + hv * 128 + col4;
    float4 o4  = *(device const float4 *)(out_raw + base);
    float inv_o = rsqrt(simd_sum(dot(o4, o4)) / 128.0f + Q4_RMS_EPS);
    float4 z4  = *(device const float4 *)(qkvz_in + t * (Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM) + Q4_GDN_CONV_DIM + hv * 128 + col4);
    float4 nw4 = *(device const float4 *)(ssm_norm + col4);
    float4 sig_z = 1.0f / (1.0f + exp(-z4));
    *(device half4 *)(out_f16 + base) = half4(o4 * inv_o * nw4 * sig_z);
}

// Batched QSA Q/K Norm + RoPE + KV Cache Store (tgid.y = b in 0..B-1)
kernel void qsa_qk_norm_rope_store_batch(
    device const float *q_full    [[buffer(0)]], // [B, 16 * 512]
    device const float *k_in      [[buffer(1)]], // [B, 2 * 256]
    device const float *v_in      [[buffer(2)]], // [B, 2 * 256]
    device const float *q_norm_w  [[buffer(3)]], // [256]
    device const float *k_norm_w  [[buffer(4)]], // [256]
    device float       *q_out     [[buffer(5)]], // [B, 16 * 256]
    device float       *gate_out  [[buffer(6)]], // [B, 16 * 256]
    device half        *k_cache   [[buffer(7)]], // [max_ctx, 2, 256]
    device half        *v_cache   [[buffer(8)]], // [max_ctx, 2, 256]
    constant uint      &start_pos [[buffer(9)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  d                       [[thread_index_in_threadgroup]],
    uint  simd_lane               [[thread_index_in_simdgroup]],
    uint  simd_id                 [[simdgroup_index_in_threadgroup]])
{
    uint head_slot = tgid.x, b = tgid.y;
    uint pos = start_pos + b;
    threadgroup float tg_buf[256];
    threadgroup float tg_red[8];

    if (head_slot < Q4_QSA_Q_HEADS) {
        uint h = head_slot;
        float qv = q_full[b * 8192 + h * 512 + d];
        gate_out[b * 4096 + h * 256 + d] = q_full[b * 8192 + h * 512 + 256 + d];

        float s2 = simd_sum(qv * qv);
        if (simd_lane == 0) tg_red[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += tg_red[i];
        tg_buf[d] = qv * rsqrt(tot / 256.0f + Q4_RMS_EPS) * q_norm_w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float val = tg_buf[d];
        if (d < Q4_QSA_ROPE_DIM) {
            uint half_r = 32, pair = d & 31;
            float ang = float(pos) * pow(Q4_ROPE_THETA, -float(2 * pair) / 64.0f);
            float c = cos(ang), s = sin(ang);
            float x0 = tg_buf[pair], x1 = tg_buf[pair + half_r];
            val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[b * 4096 + h * 256 + d] = val;
    } else {
        uint hk = head_slot - Q4_QSA_Q_HEADS;
        float kv = k_in[b * 512 + hk * 256 + d];
        v_cache[(ulong)pos * 512UL + hk * 256 + d] = half(v_in[b * 512 + hk * 256 + d]);

        float s2 = simd_sum(kv * kv);
        if (simd_lane == 0) tg_red[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += tg_red[i];
        tg_buf[d] = kv * rsqrt(tot / 256.0f + Q4_RMS_EPS) * k_norm_w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float val = tg_buf[d];
        if (d < Q4_QSA_ROPE_DIM) {
            uint half_r = 32, pair = d & 31;
            float ang = float(pos) * pow(Q4_ROPE_THETA, -float(2 * pair) / 64.0f);
            float c = cos(ang), s = sin(ang);
            float x0 = tg_buf[pair], x1 = tg_buf[pair + half_r];
            val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[(ulong)pos * 512UL + hk * 256 + d] = half(val);
    }
}

// Batched QSA Indexer K-cache + 4-token block pool update (1 threadgroup x 128 threads)
kernel void qsa_indexer_k_batch(
    device const float *idx_k_raw   [[buffer(0)]], // [B, 128]
    device const float *idx_k_norm  [[buffer(1)]], // [128]
    device half        *idx_k_raw_c [[buffer(2)]], // [max_ctx, 128]
    device half        *idx_k_pool  [[buffer(3)]], // [max_ctx/4, 128]
    constant uint      &start_pos   [[buffer(4)]],
    constant uint      &B           [[buffer(5)]],
    uint d                          [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_buf[128];
    threadgroup float tg_red[4];
    for (uint b = 0; b < B; ++b) {
        uint pos = start_pos + b;
        float kv = idx_k_raw[b * 128 + d];
        idx_k_raw_c[(ulong)pos * 128UL + d] = half(kv);
        if (((pos + 1) & 3u) == 0u) {
            uint blk = pos >> 2;
            uint base_p = blk << 2;
            float mean = 0.25f * (float(idx_k_raw_c[(ulong)(base_p + 0) * 128UL + d]) +
                                  float(idx_k_raw_c[(ulong)(base_p + 1) * 128UL + d]) +
                                  float(idx_k_raw_c[(ulong)(base_p + 2) * 128UL + d]) + kv);
            float s2 = simd_sum(mean * mean);
            if (simd_lane == 0) tg_red[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_buf[d] = mean * rsqrt((tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) / 128.0f + Q4_RMS_EPS) * idx_k_norm[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float val = tg_buf[d];
            if (d < Q4_QSA_ROPE_DIM) {
                uint half_r = 32, pair = d & 31;
                float ang = float(base_p) * pow(Q4_ROPE_THETA, -float(2 * pair) / 64.0f);
                float c = cos(ang), s = sin(ang);
                float x0 = tg_buf[pair], x1 = tg_buf[pair + half_r];
                val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            idx_k_pool[(ulong)blk * 128UL + d] = half(val);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Batched Causal GQA Attention + Output Sigmoid Gate (tgid.x = head 0..15, tgid.y = token b in 0..B-1)
kernel void qsa_attention_gated_batch(
    device const float *q_in      [[buffer(0)]], // [B, 16 * 256]
    device const float *gate_in   [[buffer(1)]], // [B, 16 * 256]
    device const half  *k_cache   [[buffer(2)]], // [max_ctx, 2, 256]
    device const half  *v_cache   [[buffer(3)]], // [max_ctx, 2, 256]
    device float       *attn_out  [[buffer(4)]], // [B, 16 * 256]
    constant uint      &start_pos [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  d                       [[thread_index_in_threadgroup]],
    uint  simd_lane               [[thread_index_in_simdgroup]],
    uint  simd_id                 [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x, b = tgid.y;
    uint hk = h >> 3;
    uint n_ctx = start_pos + b + 1;
    float qd = q_in[b * 4096 + h * 256 + d];
    const float kq_scale = 1.0f / 16.0f;

    threadgroup float tg_red[8];
    float m_max = -INFINITY, l_sum = 0.0f, acc_v = 0.0f;

    for (uint t = 0; t < n_ctx; ++t) {
        ulong kv_off = (ulong)t * 512UL + (ulong)hk * 256UL + (ulong)d;
        float kd = float(k_cache[kv_off]);
        float vd = float(v_cache[kv_off]);

        float prod = simd_sum(qd * kd);
        if (simd_lane == 0) tg_red[simd_id] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3] +
                       tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7]) * kq_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float new_m = max(m_max, score);
        float alpha = exp(m_max - new_m);
        float p     = exp(score - new_m);
        acc_v = fma(acc_v, alpha, p * vd);
        l_sum = fma(l_sum, alpha, p);
        m_max = new_m;
    }
    attn_out[b * 4096 + h * 256 + d] = (acc_v / l_sum) * fast_sigmoid(gate_in[b * 4096 + h * 256 + d]);
}

// Batched MoE Router Select + Shared Gate (takes precomputed NAX router logits[B, 256] + FP16 x[B, 2048])
// Dispatch: B threadgroups x 256 threads
kernel void moe_router_select_batch(
    device const float *logits_in [[buffer(0)]], // [B, 256] (computed by M5 NAX gemm_f32_nax!)
    device const half  *x_f16     [[buffer(1)]], // [B, 2048] FP16
    device const float *w_sh_gate [[buffer(2)]], // [2048]
    device uint        *top_ids   [[buffer(3)]], // [B, 8]
    device float       *top_w     [[buffer(4)]], // [B, 9]
    uint b                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float probs[256];
    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_sg[8];

    float val = logits_in[b * 256 + tid];
    float mx = simd_max(val);
    if (simd_lane == 0) tg_max[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_l = max(max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3])),
                      max(max(tg_max[4], tg_max[5]), max(tg_max[6], tg_max[7])));

    float ex = exp(val - max_l);
    float sm = simd_sum(ex);
    if (simd_lane == 0) tg_sum[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = 1.0f / (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] +
                          tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]);
    probs[tid] = ex * inv_s;

    // Parallel shared_gate dot(w_sh_gate, x_f16[b]) across all 256 threads!
    device const half4  *x4 = (device const half4  *)(x_f16 + b * Q4_HIDDEN);
    device const float4 *w4 = (device const float4 *)w_sh_gate;
    float sg_part = dot(w4[tid], float4(x4[tid])) + dot(w4[tid + 256], float4(x4[tid + 256]));
    sg_part = simd_sum(sg_part);
    if (simd_lane == 0) tg_sg[simd_id] = sg_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sel_sum = 0.0f;
        for (uint k = 0; k < Q4_TOP_K; ++k) {
            float best_p = -1.0f; uint best_e = 0;
            for (uint e = 0; e < 256; ++e) { if (probs[e] > best_p) { best_p = probs[e]; best_e = e; } }
            top_ids[b * 8 + k] = best_e;
            top_w[b * 9 + k]   = best_p;
            sel_sum += best_p;
            probs[best_e] = -2.0f;
        }
        float inv_sel = 1.0f / max(sel_sum, 1e-12f);
        for (uint k = 0; k < Q4_TOP_K; ++k) top_w[b * 9 + k] *= inv_sel;
        float sg = tg_sg[0] + tg_sg[1] + tg_sg[2] + tg_sg[3] +
                   tg_sg[4] + tg_sg[5] + tg_sg[6] + tg_sg[7];
        top_w[b * 9 + 8] = fast_sigmoid(sg);
    }
}

// ============================================================================
// Expert-Grouped Batched MoE for High-Speed Prefill (half4 activations, 8 tokens/pass!)
// ============================================================================

kernel void moe_build_buckets(
    device const uint *top_ids     [[buffer(0)]], // [B, 8]
    device uint       *exp_counts  [[buffer(1)]], // [256]
    device uint       *exp_toks    [[buffer(2)]], // [256, 256]
    device uint       *exp_slots   [[buffer(3)]], // [256, 256]
    constant uint     &B           [[buffer(4)]],
    uint e                         [[thread_index_in_threadgroup]])
{
    uint cnt = 0;
    uint base = e * 256;
    for (uint b = 0; b < B; ++b) {
        uint row_off = b * 8;
        for (uint k = 0; k < Q4_TOP_K; ++k) {
            if (top_ids[row_off + k] == e) {
                exp_toks[base + cnt]  = b;
                exp_slots[base + cnt] = k;
                cnt++;
            }
        }
    }
    exp_counts[e] = cnt;
}

// Step 2: M5 NEURAL ACCELERATOR (NAX 16x64x64) Expert-Grouped Gate + Up + Fused Register SwiGLU!
// M=16 halves wasted NAX work & register pressure for typical cnt<=16 (97% of experts!), K=64 halves barriers!
// Dispatch: grid = (512 / 64 = 8, 256, 1), threads = (128, 1, 1)
kernel void moe_grouped_gate_up_swiglu(
    device const half    *x_f16      [[buffer(0)]], // [B, 2048] FP16
    device const uint8_t *w_gate_exp [[buffer(1)]], // [256, 512, 2048] Q2_G128
    device const uint8_t *w_up_exp   [[buffer(2)]], // [256, 512, 2048] Q2_G128
    device const uint    *exp_counts [[buffer(3)]], // [256]
    device const uint    *exp_toks   [[buffer(4)]], // [256, 256]
    device const uint    *exp_slots  [[buffer(5)]], // [256, 256]
    device half          *inter_f16  [[buffer(6)]], // [B, 8, 512] FP16
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint exp_id = tgid.y;
    uint cnt = exp_counts[exp_id];
    if (cnt == 0) return;

    uint col_n = tgid.x * 64;
    if (col_n >= Q4_MOE_INTER) return;

    threadgroup half tg_A[16 * 64];  // 2 KB: [M=16 tokens, K=64]
    threadgroup half tg_Bg[64 * 64]; // 8 KB: [N=64 rows,   K=64] W_gate
    threadgroup half tg_Bu[64 * 64]; // 8 KB: [N=64 rows,   K=64] W_up (18 KB total <= 32 KB)
    threadgroup uint tg_toks[16];
    threadgroup uint tg_slots[16];

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A,  dextents<int, 2>(64, 16));
    auto tBg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_Bg, dextents<int, 2>(64, 64));
    auto tBu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_Bu, dextents<int, 2>(64, 64));

    ulong exp_base = ((ulong)exp_id * 512UL + (ulong)col_n) * (16UL * 36UL);
    device const block_q2_g128 *bg_base = (device const block_q2_g128 *)(w_gate_exp + exp_base);
    device const block_q2_g128 *bu_base = (device const block_q2_g128 *)(w_up_exp   + exp_base);

    uint list_base = exp_id * 256;
    threadgroup half4 *tg_A4  = (threadgroup half4 *)tg_A;
    threadgroup half4 *tg_Bg4 = (threadgroup half4 *)tg_Bg;
    threadgroup half4 *tg_Bu4 = (threadgroup half4 *)tg_Bu;

    for (uint ti = 0; ti < cnt; ti += 16) {
        uint n_t = min(16u, cnt - ti);
        if (tid < 16) {
            tg_toks[tid]  = (tid < n_t) ? exp_toks[list_base + ti + tid]  : 0u;
            tg_slots[tid] = (tid < n_t) ? exp_slots[list_base + ti + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cGate = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
        auto cUp   = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
        }

        // 16 Q2_G128 blocks x 2 halves of 64 = ONLY 32 K-steps (2048 total)!
        for (uint blk = 0; blk < 16; ++blk) {
            for (uint hb = 0; hb < 2; ++hb) {
                uint k_off = (blk << 7) + (hb << 6);
                for (uint idx4 = tid; idx4 < 256; idx4 += 128) {
                    uint lm = idx4 >> 4, lk4 = idx4 & 15u;
                    tg_A4[idx4] = (lm < n_t)
                        ? *(device const half4 *)(x_f16 + tg_toks[lm] * Q4_HIDDEN + k_off + (lk4 << 2))
                        : half4(0.0h);
                }
                for (uint idx4 = tid; idx4 < 1024; idx4 += 128) {
                    uint ln = idx4 >> 4, qb = idx4 & 15u;
                    ulong b_idx = (ulong)ln * 16UL + blk;
                    device const block_q2_g128 *bg = bg_base + b_idx;
                    device const block_q2_g128 *bu = bu_base + b_idx;
                    uint8_t qg = bg->qs[(hb << 4) + qb];
                    uint8_t qu = bu->qs[(hb << 4) + qb];
                    tg_Bg4[idx4] = half4(half((qg >> 0) & 3u), half((qg >> 2) & 3u),
                                         half((qg >> 4) & 3u), half((qg >> 6) & 3u)) * bg->d + bg->m;
                    tg_Bu4[idx4] = half4(half((qu >> 0) & 3u), half((qu >> 2) & 3u),
                                         half((qu >> 4) & 3u), half((qu >> 6) & 3u)) * bu->d + bu->m;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tBg, cGate);
                op.run(tA, tBu, cUp);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Fused SwiGLU directly from M5 NAX registers -> inter_f16!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                auto idx = cGate.get_multidimensional_index(i);
                uint lm = uint(idx[1]);
                if (lm < n_t) {
                    uint gn = col_n + uint(idx[0]);
                    uint out_row = tg_toks[lm] * 8 + tg_slots[lm];
                    inter_f16[out_row * Q4_MOE_INTER + gn] = half(fast_silu(cGate[i]) * cUp[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Step 3: M5 NEURAL ACCELERATOR (NAX 16x64x64) Expert-Grouped Down-Projection -> FP16 slot_out!
// M=16 + K=64 -> ONLY 10 KB total SRAM, 2x higher occupancy, 2x less wasted work!
// Dispatch: grid = (2048 / 64 = 32, 256, 1), threads = (128, 1, 1)
kernel void moe_grouped_down(
    device const half    *inter_f16  [[buffer(0)]], // [B, 8, 512] FP16
    device const uint8_t *w_down_exp [[buffer(1)]], // [256, 2048, 512] Q2_G128
    device const uint    *exp_counts [[buffer(2)]], // [256]
    device const uint    *exp_toks   [[buffer(3)]], // [256, 256]
    device const uint    *exp_slots  [[buffer(4)]], // [256, 256]
    device half          *slot_out   [[buffer(5)]], // [B, 8, 2048] FP16
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint exp_id = tgid.y;
    uint cnt = exp_counts[exp_id];
    if (cnt == 0) return;

    uint col_n = tgid.x * 64;
    if (col_n >= Q4_HIDDEN) return;

    threadgroup half tg_A[16 * 64]; // 2 KB
    threadgroup half tg_B[64 * 64]; // 8 KB (10 KB total!)
    threadgroup uint tg_toks[16];
    threadgroup uint tg_slots[16];

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(64, 16));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(64, 64));

    ulong exp_base = ((ulong)exp_id * 2048UL + (ulong)col_n) * (4UL * 36UL);
    device const block_q2_g128 *bd_base = (device const block_q2_g128 *)(w_down_exp + exp_base);

    uint list_base = exp_id * 256;
    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    threadgroup half4 *tg_B4 = (threadgroup half4 *)tg_B;

    for (uint ti = 0; ti < cnt; ti += 16) {
        uint n_t = min(16u, cnt - ti);
        if (tid < 16) {
            tg_toks[tid]  = (tid < n_t) ? exp_toks[list_base + ti + tid]  : 0u;
            tg_slots[tid] = (tid < n_t) ? exp_slots[list_base + ti + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
        }

        // 4 Q2_G128 blocks x 2 halves of 64 = ONLY 8 K-steps (512 total)!
        for (uint blk = 0; blk < 4; ++blk) {
            for (uint hb = 0; hb < 2; ++hb) {
                uint k_off = (blk << 7) + (hb << 6);
                for (uint idx4 = tid; idx4 < 256; idx4 += 128) {
                    uint lm = idx4 >> 4, lk4 = idx4 & 15u;
                    if (lm < n_t) {
                        uint in_row = tg_toks[lm] * 8 + tg_slots[lm];
                        tg_A4[idx4] = *(device const half4 *)(inter_f16 + in_row * Q4_MOE_INTER + k_off + (lk4 << 2));
                    } else {
                        tg_A4[idx4] = half4(0.0h);
                    }
                }
                for (uint idx4 = tid; idx4 < 1024; idx4 += 128) {
                    uint ln = idx4 >> 4, qb = idx4 & 15u;
                    device const block_q2_g128 *b = bd_base + (ulong)ln * 4UL + blk;
                    uint8_t q = b->qs[(hb << 4) + qb];
                    tg_B4[idx4] = half4(half((q >> 0) & 3u), half((q >> 2) & 3u),
                                        half((q >> 4) & 3u), half((q >> 6) & 3u)) * b->d + b->m;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cOut);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto idx = cOut.get_multidimensional_index(i);
                uint lm = uint(idx[1]);
                if (lm < n_t) {
                    uint gn = col_n + uint(idx[0]);
                    uint out_row = tg_toks[lm] * 8 + tg_slots[lm];
                    slot_out[out_row * Q4_HIDDEN + gn] = half(cOut[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Step 4: Reduce 8 routed FP16 slots + gated shared expert into out_buf[B, 2048]
kernel void moe_reduce_add_shared_batch(
    device const half  *slot_out [[buffer(0)]], // [B, 8, 2048] FP16
    device const float *sh_out   [[buffer(1)]], // [B, 2048]
    device const float *top_w    [[buffer(2)]], // [B, 9]
    device float       *out_buf  [[buffer(3)]], // [B, 2048]
    uint2 gid                    [[thread_position_in_grid]])
{
    uint j = gid.x, b = gid.y;
    if (j >= Q4_HIDDEN) return;
    float acc = top_w[b * 9 + 8] * sh_out[b * Q4_HIDDEN + j];
    for (uint k = 0; k < Q4_TOP_K; ++k) {
        float w = top_w[b * 9 + k];
        if (w > 0.0f) acc = fma(w, float(slot_out[(b * 8 + k) * Q4_HIDDEN + j]), acc);
    }
    out_buf[b * Q4_HIDDEN + j] = acc;
}

// Batched Shared Expert SwiGLU (after NAX GEMM produces gate[B, 512] and up[B, 512])
kernel void swiglu_mul_f32_to_f16(
    device const float *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    device half        *out  [[buffer(2)]],
    constant uint      &n    [[buffer(3)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < n) out[tid] = half(fast_silu(gate[tid]) * up[tid]);
}

// ============================================================================
// 9. Small-Batch Speculative Verification (M <= 16), Non-Destructive Rollback,
//    Q2_G128 Fast Draft LM Head, and Native Qwen4 MTP (blk.40) Kernels
// ============================================================================

// Small-batch (M <= 16) Q8_0 M5 NAX GEMM: 16x64x32 tiles -> ONLY 5 KB SRAM!
kernel void gemm_q8_0_nax_m16(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &M          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant uint        &K          [[buffer(5)]],
    constant float       &scale      [[buffer(6)]],
    constant uint        &in_stride  [[buffer(7)]],
    constant uint        &out_stride [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 16;
    uint col_n = tgid.x * 64;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[16 * 32]; // 1 KB
    threadgroup half tg_B[64 * 32]; // 4 KB (5 KB total!)

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(32, 16));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(32, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    threadgroup half4 *tg_B4 = (threadgroup half4 *)tg_B;
    for (uint kb = 0; kb < nb_k; ++kb) {
        uint k_off = kb << 5;
        // 16 * 32 / 4 = 128 half4 elements -> 1 load per thread!
        {
            uint lm = tid >> 3, lk4 = tid & 7u, gm = row_m + lm;
            tg_A4[tid] = (gm < M) ? *(device const half4 *)(X + gm * in_stride + k_off + (lk4 << 2))
                                  : half4(0.0h);
        }
        for (uint idx4 = tid; idx4 < 512; idx4 += 128) {
            uint ln = idx4 >> 3, lk4 = idx4 & 7u, gn = col_n + ln;
            if (gn < N) {
                device const block_q8_0 *blk =
                    (device const block_q8_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)kb) * 34UL);
                device const char2 *q2 = (device const char2 *)blk->qs;
                char2 c0 = q2[lk4 * 2], c1 = q2[lk4 * 2 + 1];
                tg_B4[idx4] = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y)) * blk->d;
            } else {
                tg_B4[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * out_stride + gn] = cT[i] * scale;
        }
    }
}

// Small-batch (M <= 16) Q4_0 M5 NAX GEMM: 16x64x32 tiles -> ONLY 5 KB SRAM!
// Used for all large-N verify projections including batched 248K LM Head (1 weight pass for all B tokens!)
kernel void gemm_q4_0_nax_m16(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &M          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant uint        &K          [[buffer(5)]],
    constant float       &scale      [[buffer(6)]],
    constant uint        &in_stride  [[buffer(7)]],
    constant uint        &out_stride [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 16;
    uint col_n = tgid.x * 64;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[16 * 32]; // 1 KB
    threadgroup half tg_B[64 * 32]; // 4 KB

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(32, 16));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(32, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    for (uint kb = 0; kb < nb_k; ++kb) {
        uint k_off = kb << 5;
        {
            uint lm = tid >> 3, lk4 = tid & 7u, gm = row_m + lm;
            tg_A4[tid] = (gm < M) ? *(device const half4 *)(X + gm * in_stride + k_off + (lk4 << 2))
                                  : half4(0.0h);
        }
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint ln = idx >> 4, j = idx & 15, gn = col_n + ln;
            uint b_base = ln << 5;
            if (gn < N) {
                device const block_q4_0 *blk =
                    (device const block_q4_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)kb) * 18UL);
                half d = blk->d;
                uint8_t q = blk->qs[j];
                tg_B[b_base + j]      = (half(q & 0x0Fu) - half(8.0h)) * d;
                tg_B[b_base + j + 16] = (half(q >> 4)    - half(8.0h)) * d;
            } else {
                tg_B[b_base + j]      = half(0.0h);
                tg_B[b_base + j + 16] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * out_stride + gn] = cT[i] * scale;
        }
    }
}

// Small-batch (M <= 16, N <= 512) Q8_0 M5 NAX GEMM: 16x32x64 tiles -> 6 KB SRAM!
kernel void gemm_q8_0_nax_m16_32(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &M          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant uint        &K          [[buffer(5)]],
    constant float       &scale      [[buffer(6)]],
    constant uint        &in_stride  [[buffer(7)]],
    constant uint        &out_stride [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 16;
    uint col_n = tgid.x * 32;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[16 * 64]; // 2 KB
    threadgroup half tg_B[32 * 64]; // 4 KB

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(64, 16));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(64, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    threadgroup half4 *tg_B4 = (threadgroup half4 *)tg_B;
    for (uint kb = 0; kb < nb_k; kb += 2) {
        uint k_off = kb << 5;
        for (uint idx4 = tid; idx4 < 256; idx4 += 128) {
            uint lm = idx4 >> 4, lk4 = idx4 & 15u, gm = row_m + lm;
            tg_A4[idx4] = (gm < M) ? *(device const half4 *)(X + gm * in_stride + k_off + (lk4 << 2))
                                   : half4(0.0h);
        }
        for (uint idx4 = tid; idx4 < 512; idx4 += 128) {
            uint ln = idx4 >> 4, lk4 = idx4 & 15u, gn = col_n + ln;
            if (gn < N) {
                uint sub_b = lk4 >> 3;
                uint qg    = lk4 & 7u;
                device const block_q8_0 *blk =
                    (device const block_q8_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)(kb + sub_b)) * 34UL);
                device const char2 *q2 = (device const char2 *)blk->qs;
                char2 c0 = q2[qg * 2], c1 = q2[qg * 2 + 1];
                tg_B4[idx4] = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y)) * blk->d;
            } else {
                tg_B4[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * out_stride + gn] = cT[i] * scale;
        }
    }
}

// Small-batch (M <= 16, N <= 512) Q4_0 M5 NAX GEMM: 16x32x64 tiles -> 6 KB SRAM!
kernel void gemm_q4_0_nax_m16_32(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &M          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant uint        &K          [[buffer(5)]],
    constant float       &scale      [[buffer(6)]],
    constant uint        &in_stride  [[buffer(7)]],
    constant uint        &out_stride [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 16;
    uint col_n = tgid.x * 32;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[16 * 64]; // 2 KB
    threadgroup half tg_B[32 * 64]; // 4 KB

    uint nb_k = K >> 5;
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(64, 16));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(64, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    for (uint kb = 0; kb < nb_k; kb += 2) {
        uint k_off = kb << 5;
        for (uint idx4 = tid; idx4 < 256; idx4 += 128) {
            uint lm = idx4 >> 4, lk4 = idx4 & 15u, gm = row_m + lm;
            tg_A4[idx4] = (gm < M) ? *(device const half4 *)(X + gm * in_stride + k_off + (lk4 << 2))
                                   : half4(0.0h);
        }
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint ln = idx >> 5;
            uint sub_b = (idx >> 4) & 1u;
            uint j  = idx & 15u;
            uint gn = col_n + ln;
            uint b_base = (ln << 6) + (sub_b << 5);
            if (gn < N) {
                device const block_q4_0 *blk =
                    (device const block_q4_0 *)(W + ((ulong)gn * (ulong)nb_k + (ulong)(kb + sub_b)) * 18UL);
                half d = blk->d;
                uint8_t q = blk->qs[j];
                tg_B[b_base + j]      = (half(q & 0x0Fu) - half(8.0h)) * d;
                tg_B[b_base + j + 16] = (half(q >> 4)    - half(8.0h)) * d;
            } else {
                tg_B[b_base + j]      = half(0.0h);
                tg_B[b_base + j + 16] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * out_stride + gn] = cT[i] * scale;
        }
    }
}

// Small-batch (M <= 16) FP16 Router M5 NAX GEMM: 16x32x64 tiles -> 6 KB SRAM!
kernel void gemm_f16_nax_m16(
    device const half  *W          [[buffer(0)]],
    device const half  *X          [[buffer(1)]],
    device float       *Y          [[buffer(2)]],
    constant uint      &M          [[buffer(3)]],
    constant uint      &N          [[buffer(4)]],
    constant uint      &K          [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]])
{
    uint row_m = tgid.y * 16;
    uint col_n = tgid.x * 32;
    if (row_m >= M || col_n >= N) return;

    threadgroup half tg_A[16 * 64];
    threadgroup half tg_B[32 * 64];

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_A, dextents<int, 2>(64, 16));
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_B, dextents<int, 2>(64, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    threadgroup half4 *tg_A4 = (threadgroup half4 *)tg_A;
    threadgroup half4 *tg_B4 = (threadgroup half4 *)tg_B;
    for (uint k0 = 0; k0 < K; k0 += 64) {
        for (uint idx4 = tid; idx4 < 256; idx4 += 128) {
            uint lm = idx4 >> 4, lk4 = idx4 & 15u, gm = row_m + lm;
            tg_A4[idx4] = (gm < M) ? *(device const half4 *)(X + gm * K + k0 + (lk4 << 2))
                                   : half4(0.0h);
        }
        for (uint idx4 = tid; idx4 < 512; idx4 += 128) {
            uint ln = idx4 >> 4, lk4 = idx4 & 15u, gn = col_n + ln;
            tg_B4[idx4] = (gn < N) ? *(device const half4 *)(W + (ulong)gn * (ulong)K + k0 + (lk4 << 2))
                                   : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = col_n + uint(idx[0]);
            uint gm = row_m + uint(idx[1]);
            if (gm < M && gn < N) Y[gm * N + gn] = cT[i];
        }
    }
}

// Wide Q2_G128 GEMV for ultra-fast MTP draft LM Head (248K vocab in ~1.0 ms -> 2x faster drafting!)
// 2 rows/simdgroup, 4 simdgroups/TG = 8 rows/TG. K must be a multiple of 128 (2048 = 16 blocks).
kernel void gemv_q2_g128_wide(
    device const uint8_t *W     [[buffer(0)]],
    device const float   *x     [[buffer(1)]],
    device float         *y     [[buffer(2)]],
    constant uint        &K     [[buffer(3)]],
    constant uint        &N     [[buffer(4)]],
    constant float       &scale [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tgid * 4 + simd_id) * 2;
    if (row0 >= N) return;
    uint row1 = row0 + 1;
    bool has1 = (row1 < N);

    uint nb = K >> 7; // 16 blocks for K=2048
    ulong row_bytes = (ulong)nb * 36UL;
    device const block_q2_g128 *w0 = (device const block_q2_g128 *)(W + (ulong)row0 * row_bytes);
    device const block_q2_g128 *w1 = has1 ? (device const block_q2_g128 *)(W + (ulong)row1 * row_bytes) : w0;

    // 32 lanes cover 16 blocks (2 lanes per block: half_b = 0 -> bytes 0..15, half_b = 1 -> bytes 16..31)
    uint blk_idx = simd_lane >> 1;
    uint half_b  = simd_lane & 1u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = blk_idx; b < nb; b += 16) {
        uint k_base = (b << 7) + (half_b << 6); // 64 floats = 16 float4s
        device const float4 *xb = (device const float4 *)(x + k_base);
        device const block_q2_g128 *b0 = &w0[b];
        device const block_q2_g128 *b1 = &w1[b];
        uint q_off = half_b << 4;
        float sq0 = 0.0f, sq1 = 0.0f, sx = 0.0f;
        for (uint g = 0; g < 16; ++g) {
            float4 xv = xb[g];
            sx += (xv.x + xv.y) + (xv.z + xv.w);
            uint8_t q0 = b0->qs[q_off + g];
            sq0 += dot(float4(float((q0 >> 0) & 3u), float((q0 >> 2) & 3u),
                              float((q0 >> 4) & 3u), float((q0 >> 6) & 3u)), xv);
            uint8_t q1 = b1->qs[q_off + g];
            sq1 += dot(float4(float((q1 >> 0) & 3u), float((q1 >> 2) & 3u),
                              float((q1 >> 4) & 3u), float((q1 >> 6) & 3u)), xv);
        }
        acc0 = fma(float(b0->d), sq0, fma(float(b0->m), sx, acc0));
        acc1 = fma(float(b1->d), sq1, fma(float(b1->m), sx, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0) {
        y[row0] = acc0 * scale;
        if (has1) y[row1] = acc1 * scale;
    }
}

// Batched 2-Stage Parallel GPU Greedy Argmax + Top-2 Margin over [B, N] logits!

struct TopPair {
    float first, second;
    int id;
};

// Each lane owns distinct token IDs. Only the winning lane contributes
// its runner-up. Another lane with an equal maximum yields a zero margin.
inline TopPair simd_top_pair(TopPair v) {
    float best = simd_max(v.first);
    int winner = simd_min(v.first == best ? v.id : 0x7fffffff);
    float second = simd_max(v.id == winner ? v.second : v.first);
    return {best, second, winner};
}

// Eight SIMD groups of 32 lanes reduce through one shared-memory barrier.
inline TopPair group_top_pair(TopPair v, threadgroup TopPair *partial, uint lane, uint group) {
    TopPair p = simd_top_pair(v);
    if (lane == 0) partial[group] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        TopPair item = {-INFINITY, -INFINITY, 0};
        if (lane < 8) item = partial[lane];
        p = simd_top_pair(item);
    }
    return p;
}

// Stage 1: grid = (256, B, 1), threads = (256, 1, 1)
kernel void argmax_stage1_batch(
    device const float *logits [[buffer(0)]], // [B, N]
    device float       *p_val1 [[buffer(1)]], // [B, 256]
    device int         *p_id1  [[buffer(2)]], // [B, 256]
    device float       *p_val2 [[buffer(3)]], // [B, 256] (second-highest logit for confidence margin!)
    constant uint      &N      [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  group                [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgid.x, b = tgid.y;
    device const float *row = logits + (ulong)b * (ulong)N;

    float v1 = -INFINITY, v2 = -INFINITY;
    int   i1 = 0;
    for (uint i = blk * 256 + tid; i < N; i += 256 * 256) {
        float v = row[i];
        if (v > v1) { v2 = v1; v1 = v; i1 = int(i); }
        else if (v > v2) { v2 = v; }
    }
    threadgroup TopPair partial[8];
    TopPair result = group_top_pair({v1, v2, i1}, partial, lane, group);
    if (tid == 0) {
        p_val1[b * 256 + blk] = result.first;
        p_id1[b * 256 + blk]  = result.id;
        p_val2[b * 256 + blk] = result.second;
    }
}

// Stage 2: grid = (1, B, 1), threads = (256, 1, 1) -> out_id[B], out_margin[B]
kernel void argmax_stage2_batch(
    device const float *p_val1     [[buffer(0)]], // [B, 256]
    device const int   *p_id1      [[buffer(1)]], // [B, 256]
    device const float *p_val2     [[buffer(2)]], // [B, 256]
    device int         *out_ids    [[buffer(3)]], // [B]
    device float       *out_margin [[buffer(4)]], // [B] (top1 - top2 logit margin)
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  group                [[simdgroup_index_in_threadgroup]])
{
    uint b = tgid.y;
    threadgroup TopPair partial[8];
    uint i = b * 256 + tid;
    TopPair result = group_top_pair({p_val1[i], p_val2[i], p_id1[i]}, partial, lane, group);
    if (tid == 0) {
        out_ids[b] = result.id;
        out_margin[b] = result.first - result.second;
    }
}

// Non-destructive PLE dilated conv for speculative verification:
// Reads conv_in (untouched!), writes post-B state to conv_out, adds to res_hc!
kernel void ple_dilated_conv_add_verify(
    device const float *normed   [[buffer(0)]], // [B, 8192]
    device const float *gated    [[buffer(1)]], // [B, 8192]
    device const float *conv_w   [[buffer(2)]], // [8192, 4]
    device const float *conv_in  [[buffer(3)]], // [9, 8192] (untouched!)
    device float       *conv_out [[buffer(4)]], // [9, 8192] (post-B state)
    device float       *res_hc   [[buffer(5)]], // [B, 8192]
    constant uint      &B        [[buffer(6)]],
    uint ch                      [[thread_position_in_grid]])
{
    if (ch >= Q4_HC_DIM) return;
    float h[9];
    for (uint r = 0; r < 9; ++r) h[r] = conv_in[r * Q4_HC_DIM + ch];
    device const float *w = conv_w + ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint t = 0; t < B; ++t) {
        uint idx = t * Q4_HC_DIM + ch;
        float cur = normed[idx];
        float y = fma(w0, h[0], fma(w1, h[3], fma(w2, h[6], w3 * cur)));
        res_hc[idx] += gated[idx] + fast_silu(y);
        for (uint r = 0; r < 8; ++r) h[r] = h[r + 1];
        h[8] = cur;
    }
    for (uint r = 0; r < 9; ++r) conv_out[r * Q4_HC_DIM + ch] = h[r];
}

// Partial-accept commit for PLE conv state (advances conv_state by n_keep steps in-place)
kernel void ple_conv_commit(
    device float       *conv_state [[buffer(0)]], // [9, 8192]
    device const float *normed     [[buffer(1)]], // [B, 8192]
    constant uint      &n_keep     [[buffer(2)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= Q4_HC_DIM) return;
    float h[9];
    for (uint r = 0; r < 9; ++r) h[r] = conv_state[r * Q4_HC_DIM + ch];
    for (uint t = 0; t < n_keep; ++t) {
        for (uint r = 0; r < 8; ++r) h[r] = h[r + 1];
        h[8] = normed[t * Q4_HC_DIM + ch];
    }
    for (uint r = 0; r < 9; ++r) conv_state[r * Q4_HC_DIM + ch] = h[r];
}

// Non-destructive GDN conv1d for speculative verification:
// Reads conv_in (untouched!), saves raw qkv_in -> raw_save, computes qkv_out, writes post-B conv_out!
kernel void gdn_conv1d_silu_verify(
    device const float *qkvz_in  [[buffer(0)]], // [B, 12288]
    device const float *conv_w   [[buffer(1)]], // [8192, 4]
    device const float *conv_in  [[buffer(2)]], // [3, 8192] (untouched!)
    device float       *conv_out [[buffer(3)]], // [3, 8192] (post-B state)
    device float       *qkv_out  [[buffer(4)]], // [B, 8192]
    device float       *raw_save [[buffer(5)]], // [B, 8192]
    constant uint      &B        [[buffer(6)]],
    uint ch                      [[thread_position_in_grid]])
{
    if (ch >= Q4_GDN_CONV_DIM) return;
    float x0 = conv_in[0 * Q4_GDN_CONV_DIM + ch];
    float x1 = conv_in[1 * Q4_GDN_CONV_DIM + ch];
    float x2 = conv_in[2 * Q4_GDN_CONV_DIM + ch];
    device const float *w = conv_w + ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint t = 0; t < B; ++t) {
        float x3 = qkvz_in[t * (Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM) + ch];
        raw_save[t * Q4_GDN_CONV_DIM + ch] = x3;
        float y  = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
        qkv_out[t * Q4_GDN_CONV_DIM + ch] = fast_silu(y);
        x0 = x1; x1 = x2; x2 = x3;
    }
    conv_out[0 * Q4_GDN_CONV_DIM + ch] = x0;
    conv_out[1 * Q4_GDN_CONV_DIM + ch] = x1;
    conv_out[2 * Q4_GDN_CONV_DIM + ch] = x2;
}

// Partial-accept commit for GDN conv1d state (advances conv_state in-place by n_keep steps)
kernel void gdn_conv1d_commit(
    device float       *conv_state [[buffer(0)]], // [3, 8192]
    device const float *raw_save   [[buffer(1)]], // [B, 8192]
    constant uint      &n_keep     [[buffer(2)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= Q4_GDN_CONV_DIM) return;
    float x0 = conv_state[0 * Q4_GDN_CONV_DIM + ch];
    float x1 = conv_state[1 * Q4_GDN_CONV_DIM + ch];
    float x2 = conv_state[2 * Q4_GDN_CONV_DIM + ch];
    for (uint t = 0; t < n_keep; ++t) {
        x0 = x1; x1 = x2; x2 = raw_save[t * Q4_GDN_CONV_DIM + ch];
    }
    conv_state[0 * Q4_GDN_CONV_DIM + ch] = x0;
    conv_state[1 * Q4_GDN_CONV_DIM + ch] = x1;
    conv_state[2 * Q4_GDN_CONV_DIM + ch] = x2;
}

// Non-destructive Register-Pinned Gated DeltaNet Verify / Commit:
// Reads S_in (untouched during verify!), writes post-B state to S_out.
// Positive write_out is the one-based first row to emit after replaying a prefix.
// When write_out == 0 (partial-accept commit), skips writing out_raw and updates S_in -> S_out in-place!
kernel void gdn_delta_rule_verify(
    device const float *qkv_conv  [[buffer(0)]], // [B, 8192]
    device const float *ba_in     [[buffer(1)]], // [B, 64]
    device const float *ssm_dt    [[buffer(2)]], // [32]
    device const float *ssm_a     [[buffer(3)]], // [32]
    device const float *S_in_all  [[buffer(4)]], // [32, 128, 128]
    device float       *S_out_all [[buffer(5)]], // [32, 128, 128]
    device float       *out_raw   [[buffer(6)]], // [B, 4096]
    constant uint      &B         [[buffer(7)]],
    constant uint      &write_out [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]])
{
    uint hv    = tgid.x;
    uint chunk = tgid.y;
    uint hk    = hv & 15u;
    uint col   = lane & 7u;
    uint qtr_k = lane >> 3;
    uint dv    = (chunk << 3) + col;
    uint dk0   = qtr_k << 5;

    threadgroup float4 sq4[32];
    threadgroup float4 sk4[32];

    device const float *Sin  = S_in_all  + hv * (128 * 128);
    device float       *Sout = S_out_all + hv * (128 * 128);

    float4 s0 = float4(Sin[(dk0+ 0)*128+dv], Sin[(dk0+ 1)*128+dv], Sin[(dk0+ 2)*128+dv], Sin[(dk0+ 3)*128+dv]);
    float4 s1 = float4(Sin[(dk0+ 4)*128+dv], Sin[(dk0+ 5)*128+dv], Sin[(dk0+ 6)*128+dv], Sin[(dk0+ 7)*128+dv]);
    float4 s2 = float4(Sin[(dk0+ 8)*128+dv], Sin[(dk0+ 9)*128+dv], Sin[(dk0+10)*128+dv], Sin[(dk0+11)*128+dv]);
    float4 s3 = float4(Sin[(dk0+12)*128+dv], Sin[(dk0+13)*128+dv], Sin[(dk0+14)*128+dv], Sin[(dk0+15)*128+dv]);
    float4 s4 = float4(Sin[(dk0+16)*128+dv], Sin[(dk0+17)*128+dv], Sin[(dk0+18)*128+dv], Sin[(dk0+19)*128+dv]);
    float4 s5 = float4(Sin[(dk0+20)*128+dv], Sin[(dk0+21)*128+dv], Sin[(dk0+22)*128+dv], Sin[(dk0+23)*128+dv]);
    float4 s6 = float4(Sin[(dk0+24)*128+dv], Sin[(dk0+25)*128+dv], Sin[(dk0+26)*128+dv], Sin[(dk0+27)*128+dv]);
    float4 s7 = float4(Sin[(dk0+28)*128+dv], Sin[(dk0+29)*128+dv], Sin[(dk0+30)*128+dv], Sin[(dk0+31)*128+dv]);

    float dt_b = ssm_dt[hv];
    float a_v  = ssm_a[hv];
    threadgroup const float4 *kp = sk4 + (qtr_k << 3);
    threadgroup const float4 *qp = sq4 + (qtr_k << 3);

    for (uint t = 0; t < B; ++t) {
        device const float *qkv_t = qkv_conv + t * Q4_GDN_CONV_DIM;
        float4 k4 = *(device const float4 *)(qkv_t + 2048 + hk * 128 + (lane << 2));
        float inv_k = rsqrt(simd_sum(dot(k4, k4)) + Q4_RMS_EPS);
        sk4[lane] = k4 * inv_k;
        if (write_out && t + 1u >= write_out) {
            float4 q4 = *(device const float4 *)(qkv_t + hk * 128 + (lane << 2));
            float inv_q = rsqrt(simd_sum(dot(q4, q4)) + Q4_RMS_EPS) * rsqrt(128.0f);
            sq4[lane] = q4 * inv_q;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float vv    = qkv_t[4096 + hv * 128 + dv];
        float beta  = fast_sigmoid(ba_in[t * 64 + hv]);
        float decay = exp(fast_softplus(ba_in[t * 64 + 32 + hv] + dt_b) * a_v);

        float4 k0=kp[0], k1=kp[1], k2=kp[2], k3=kp[3], k4v=kp[4], k5=kp[5], k6=kp[6], k7=kp[7];
        float vp = (dot(s0, k0)  + dot(s1, k1)) + (dot(s2, k2) + dot(s3, k3))
                 + (dot(s4, k4v) + dot(s5, k5)) + (dot(s6, k6) + dot(s7, k7));
        vp += simd_shuffle_xor(vp, 16);
        vp += simd_shuffle_xor(vp, 8);
        float delta = beta * (vv - vp * decay);

        s0 = fma(s0, decay, k0  * delta); s1 = fma(s1, decay, k1 * delta);
        s2 = fma(s2, decay, k2  * delta); s3 = fma(s3, decay, k3 * delta);
        s4 = fma(s4, decay, k4v * delta); s5 = fma(s5, decay, k5 * delta);
        s6 = fma(s6, decay, k6  * delta); s7 = fma(s7, decay, k7 * delta);

        if (write_out && t + 1u >= write_out) {
            float o = (dot(s0, qp[0]) + dot(s1, qp[1])) + (dot(s2, qp[2]) + dot(s3, qp[3]))
                    + (dot(s4, qp[4]) + dot(s5, qp[5])) + (dot(s6, qp[6]) + dot(s7, qp[7]));
            o += simd_shuffle_xor(o, 16);
            o += simd_shuffle_xor(o, 8);
            if (qtr_k == 0) {
                out_raw[(t + 1u - write_out) * Q4_GDN_VAL_DIM + hv * 128 + dv] = o;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    Sout[(dk0+ 0)*128+dv]=s0.x; Sout[(dk0+ 1)*128+dv]=s0.y; Sout[(dk0+ 2)*128+dv]=s0.z; Sout[(dk0+ 3)*128+dv]=s0.w;
    Sout[(dk0+ 4)*128+dv]=s1.x; Sout[(dk0+ 5)*128+dv]=s1.y; Sout[(dk0+ 6)*128+dv]=s1.z; Sout[(dk0+ 7)*128+dv]=s1.w;
    Sout[(dk0+ 8)*128+dv]=s2.x; Sout[(dk0+ 9)*128+dv]=s2.y; Sout[(dk0+10)*128+dv]=s2.z; Sout[(dk0+11)*128+dv]=s2.w;
    Sout[(dk0+12)*128+dv]=s3.x; Sout[(dk0+13)*128+dv]=s3.y; Sout[(dk0+14)*128+dv]=s3.z; Sout[(dk0+15)*128+dv]=s3.w;
    Sout[(dk0+16)*128+dv]=s4.x; Sout[(dk0+17)*128+dv]=s4.y; Sout[(dk0+18)*128+dv]=s4.z; Sout[(dk0+19)*128+dv]=s4.w;
    Sout[(dk0+20)*128+dv]=s5.x; Sout[(dk0+21)*128+dv]=s5.y; Sout[(dk0+22)*128+dv]=s5.z; Sout[(dk0+23)*128+dv]=s5.w;
    Sout[(dk0+24)*128+dv]=s6.x; Sout[(dk0+25)*128+dv]=s6.y; Sout[(dk0+26)*128+dv]=s6.z; Sout[(dk0+27)*128+dv]=s6.w;
    Sout[(dk0+28)*128+dv]=s7.x; Sout[(dk0+29)*128+dv]=s7.y; Sout[(dk0+30)*128+dv]=s7.z; Sout[(dk0+31)*128+dv]=s7.w;
}

// Qwen4 Native MTP (blk.40) Input Fusion:
// ONE full-8192 RMSNorm on h[b, 8192] + ONE 2048 RMSNorm on e[b, 2048]
// -> writes FP16 eh_in[b * 4 + s, 4096] = [e_norm[0..2047] | h_norm[s*2048 .. s*2048+2047]]!
// Dispatch: grid = (1, B, 1), threads = (256, 1, 1)
kernel void mtp_eh_norm_concat_f16(
    device const float *tok_embd [[buffer(0)]], // [B, 2048]
    device const float *h_in     [[buffer(1)]], // [B, 8192]
    device const float *enorm_w  [[buffer(2)]], // [2048]
    device const float *hnorm_w  [[buffer(3)]], // [8192]
    device half        *eh_f16   [[buffer(4)]], // [B * 4, 4096] FP16 (direct NAX input for eh_proj!)
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  simd_lane              [[thread_index_in_simdgroup]],
    uint  simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint b = tgid.y;
    device const float4 *e4  = (device const float4 *)(tok_embd + b * Q4_HIDDEN);
    device const float4 *ew4 = (device const float4 *)enorm_w;
    device const float4 *h4  = (device const float4 *)(h_in + b * Q4_HC_DIM);
    device const float4 *hw4 = (device const float4 *)hnorm_w;

    // 1. RMS over e[2048] (512 float4s -> 2 per thread)
    float4 ev0 = e4[tid], ev1 = e4[tid + 256];
    float ss_e = simd_sum(dot(ev0, ev0) + dot(ev1, ev1));

    // 2. ONE single RMS over ALL 8192 elements of h[8192] (2048 float4s -> 8 per thread)
    float ss_h = 0.0f;
    for (uint s = 0; s < Q4_HC; ++s) {
        uint off = s * 512;
        float4 a = h4[off + tid], c = h4[off + tid + 256];
        ss_h += dot(a, a) + dot(c, c);
    }
    ss_h = simd_sum(ss_h);

    threadgroup float tg_e[8], tg_h[8];
    if (simd_lane == 0) { tg_e[simd_id] = ss_e; tg_h[simd_id] = ss_h; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float te = (tg_e[0] + tg_e[1]) + (tg_e[2] + tg_e[3]) + (tg_e[4] + tg_e[5]) + (tg_e[6] + tg_e[7]);
        float th = (tg_h[0] + tg_h[1]) + (tg_h[2] + tg_h[3]) + (tg_h[4] + tg_h[5]) + (tg_h[6] + tg_h[7]);
        tg_e[0] = rsqrt(te / float(Q4_HIDDEN) + Q4_RMS_EPS);
        tg_h[0] = rsqrt(th / float(Q4_HC_DIM) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_e = tg_e[0];
    float inv_h = tg_h[0];

    half4 en0 = half4(ev0 * inv_e * ew4[tid]);
    half4 en1 = half4(ev1 * inv_e * ew4[tid + 256]);

    // Write [e_norm(2048) | h_norm_s(2048)] for each of the 4 HC streams
    for (uint s = 0; s < Q4_HC; ++s) {
        device half4 *dst4 = (device half4 *)(eh_f16 + ((b * Q4_HC + s) * (2 * Q4_HIDDEN)));
        dst4[tid]       = en0;
        dst4[tid + 256] = en1;

        uint hoff = s * 512;
        dst4[512 + tid]       = half4(h4[hoff + tid]       * inv_h * hw4[hoff + tid]);
        dst4[512 + tid + 256] = half4(h4[hoff + tid + 256] * inv_h * hw4[hoff + tid + 256]);
    }
}

// ============================================================================
// 10. Zero-SRAM, Zero-Spill Register-Direct Multi-Token GEMV & MoE (B = 2..6)
//     Compile-time TB templates -> 100% hardware registers (ZERO stack spills!),
//     minimal register pressure (only 8+TB floats!), reads EVERY weight ONCE!
// ============================================================================

template<uint TB>
kernel void gemv_q4_0_batch_t(
    device const uint8_t *W          [[buffer(0)]],
    device const float   *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &K          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant float       &scale      [[buffer(5)]],
    constant uint        &in_stride  [[buffer(6)]],
    constant uint        &out_stride [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row >= N) return;

    uint nb = K >> 5;
    device const block_q4_0 *wrow = (device const block_q4_0 *)(W + (ulong)row * (ulong)nb * 18UL);

    float acc[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;

    for (uint b = simd_lane; b < nb; b += 32) {
        device const block_q4_0 *blk = &wrow[b];
        float d = float(blk->d);
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;
        uint k_off = b << 5;

        float sq[TB];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) sq[t] = 0.0f;

        #pragma clang loop unroll(full)
        for (uint g = 0; g < 4; ++g) {
            uchar4 a = uchar4(q4[g]);
            float4 wl = float4(a & uchar4(15u)) - 8.0f;
            float4 wh = float4(a >> uchar4(4u)) - 8.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TB; ++t) {
                device const float4 *xb = (device const float4 *)(X + t * in_stride + k_off);
                sq[t] += dot(wl, xb[g]) + dot(wh, xb[g + 4]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) acc[t] = fma(d, sq[t], acc[t]);
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        float s = simd_sum(acc[t]);
        if (simd_lane == 0) Y[(ulong)t * (ulong)out_stride + row] = s * scale;
    }
}

template [[host_name("gemv_q4_0_b2")]] kernel void gemv_q4_0_batch_t<2>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_0_b3")]] kernel void gemv_q4_0_batch_t<3>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_0_b4")]] kernel void gemv_q4_0_batch_t<4>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_0_b5")]] kernel void gemv_q4_0_batch_t<5>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_0_b6")]] kernel void gemv_q4_0_batch_t<6>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_0_b7")]] kernel void gemv_q4_0_batch_t<7>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_0_b8")]] kernel void gemv_q4_0_batch_t<8>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);

template<uint TB>
kernel void gemv_q8_0_batch_t(
    device const uint8_t *W          [[buffer(0)]],
    device const float   *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &K          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant float       &scale      [[buffer(5)]],
    constant uint        &in_stride  [[buffer(6)]],
    constant uint        &out_stride [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row >= N) return;

    uint nb = K >> 5;
    device const block_q8_0 *wrow = (device const block_q8_0 *)(W + (ulong)row * (ulong)nb * 34UL);

    float acc[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;

    for (uint b = simd_lane; b < nb; b += 32) {
        device const block_q8_0 *blk = &wrow[b];
        float d = float(blk->d);
        device const char2 *q2 = (device const char2 *)blk->qs;
        uint k_off = b << 5;

        float sq[TB];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) sq[t] = 0.0f;

        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) {
            char2 c0 = q2[g * 2], c1 = q2[g * 2 + 1];
            float4 wv = float4(c0.x, c0.y, c1.x, c1.y);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TB; ++t) {
                device const float4 *xb = (device const float4 *)(X + t * in_stride + k_off);
                sq[t] += dot(wv, xb[g]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) acc[t] = fma(d, sq[t], acc[t]);
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        float s = simd_sum(acc[t]);
        if (simd_lane == 0) Y[(ulong)t * (ulong)out_stride + row] = s * scale;
    }
}

template [[host_name("gemv_q8_0_b2")]] kernel void gemv_q8_0_batch_t<2>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_b3")]] kernel void gemv_q8_0_batch_t<3>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_b4")]] kernel void gemv_q8_0_batch_t<4>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_b5")]] kernel void gemv_q8_0_batch_t<5>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_b6")]] kernel void gemv_q8_0_batch_t<6>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_b7")]] kernel void gemv_q8_0_batch_t<7>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_b8")]] kernel void gemv_q8_0_batch_t<8>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);

template<uint TB>
kernel void gemv_q8_0_widek_batch_t(
    device const uint8_t *W          [[buffer(0)]],
    device const float   *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &K          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant float       &scale      [[buffer(5)]],
    constant uint        &in_stride  [[buffer(6)]],
    constant uint        &out_stride [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint local_row = simd_id >> 1;
    uint k_half    = simd_id & 1u;
    uint row       = tgid * 2 + local_row;
    if (row >= N) return;

    uint nb = K >> 5;
    device const block_q8_0 *wrow = (device const block_q8_0 *)(W + (ulong)row * (ulong)nb * 34UL);

    float acc[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;

    for (uint b = k_half * 32 + simd_lane; b < nb; b += 64) {
        device const block_q8_0 *blk = &wrow[b];
        float d = float(blk->d);
        device const char2 *q2 = (device const char2 *)blk->qs;
        uint k_off = b << 5;

        float sq[TB];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) sq[t] = 0.0f;

        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) {
            char2 c0 = q2[g * 2], c1 = q2[g * 2 + 1];
            float4 wv = float4(c0.x, c0.y, c1.x, c1.y);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TB; ++t) {
                device const float4 *xb = (device const float4 *)(X + t * in_stride + k_off);
                sq[t] += dot(wv, xb[g]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) acc[t] = fma(d, sq[t], acc[t]);
    }
    threadgroup float tg_part[4][TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        float s = simd_sum(acc[t]);
        if (simd_lane == 0) tg_part[simd_id][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane == 0 && k_half == 0) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            Y[(ulong)t * (ulong)out_stride + row] = (tg_part[local_row * 2][t] + tg_part[local_row * 2 + 1][t]) * scale;
        }
    }
}

template [[host_name("gemv_q8_0_wk_b2")]] kernel void gemv_q8_0_widek_batch_t<2>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_wk_b3")]] kernel void gemv_q8_0_widek_batch_t<3>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_wk_b4")]] kernel void gemv_q8_0_widek_batch_t<4>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_wk_b5")]] kernel void gemv_q8_0_widek_batch_t<5>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_wk_b6")]] kernel void gemv_q8_0_widek_batch_t<6>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_wk_b7")]] kernel void gemv_q8_0_widek_batch_t<7>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_0_wk_b8")]] kernel void gemv_q8_0_widek_batch_t<8>(device const uint8_t*, device const float*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);

// L1-Resident Half4 Split-K=2 Q8_0 GEMV (K=2048..8192: hc_down_inject, attn_k/v, ssm_ba, ple_k/v, mtp_eh_proj!)
template<uint TB>
kernel void gemv_q8_0_wk_h_t(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]], // [TB, in_stride] FP16
    device float         *Y          [[buffer(2)]],
    constant uint        &K          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant float       &scale      [[buffer(5)]],
    constant uint        &in_stride  [[buffer(6)]],
    constant uint        &out_stride [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint local_row = simd_id >> 1;
    uint k_half    = simd_id & 1u;
    uint row       = tgid * 2 + local_row;
    if (row >= N) return;

    uint nb = K >> 5;
    device const block_q8_0 *wrow = (device const block_q8_0 *)(W + (ulong)row * (ulong)nb * 34UL);

    float acc[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;

    for (uint b = k_half * 32 + simd_lane; b < nb; b += 64) {
        device const block_q8_0 *blk = &wrow[b];
        float d = float(blk->d);
        device const packed_char4 *p = (device const packed_char4 *)blk->qs;
        half4 wv[8];
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) {
            char4 c = char4(p[g]);
            wv[g] = half4(half(c.x), half(c.y), half(c.z), half(c.w));
        }
        uint k_off = b << 5;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            device const half4 *xb = (device const half4 *)(X + t * in_stride + k_off);
            float sq = 0.0f;
            #pragma clang loop unroll(full)
            for (uint g = 0; g < 8; ++g) {
                sq += float(dot(wv[g], xb[g]));
            }
            acc[t] = fma(d, sq, acc[t]);
        }
    }
    threadgroup float tg_part[4][TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        float s = simd_sum(acc[t]);
        if (simd_lane == 0) tg_part[simd_id][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane == 0 && k_half == 0) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            Y[(ulong)t * (ulong)out_stride + row] = (tg_part[local_row * 2][t] + tg_part[local_row * 2 + 1][t]) * scale;
        }
    }
}

template [[host_name("gemv_q8_wk_h_b2")]] kernel void gemv_q8_0_wk_h_t<2>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b3")]] kernel void gemv_q8_0_wk_h_t<3>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b4")]] kernel void gemv_q8_0_wk_h_t<4>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b5")]] kernel void gemv_q8_0_wk_h_t<5>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b6")]] kernel void gemv_q8_0_wk_h_t<6>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b7")]] kernel void gemv_q8_0_wk_h_t<7>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b8")]] kernel void gemv_q8_0_wk_h_t<8>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b9")]] kernel void gemv_q8_0_wk_h_t<9>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b10")]] kernel void gemv_q8_0_wk_h_t<10>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b11")]] kernel void gemv_q8_0_wk_h_t<11>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q8_wk_h_b12")]] kernel void gemv_q8_0_wk_h_t<12>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);

// L1-Resident Half4 Split-K=2 Q4_0 GEMV for Q4_0 hc_down_inject (K=8192, N=260 -> halves HC DRAM traffic!)


// Batched FP32 Grouped RMSNorm (for register-direct B <= 6 verify path)
kernel void hc_grouped_rmsnorm_f32_batch(
    device const float *res_hc [[buffer(0)]], // [B, 8192]
    device const float *w_norm [[buffer(1)]], // [8192]
    device float       *xn_out [[buffer(2)]], // [B, 8192] FP32
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  simd_lane            [[thread_index_in_simdgroup]],
    uint  simd_id              [[simdgroup_index_in_threadgroup]])
{
    uint c = tgid.x, b = tgid.y;
    uint xbase4 = (b * Q4_HC_DIM + c * Q4_HIDDEN) >> 2;
    uint wbase4 = (c * Q4_HIDDEN) >> 2;
    device const float4 *x4 = (device const float4 *)res_hc + xbase4;
    device const float4 *w4 = (device const float4 *)w_norm + wbase4;
    device float4       *o4 = (device float4 *)xn_out + xbase4;

    float4 v0 = x4[tid], v1 = x4[tid + 256];
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_ss[8];
    if (simd_lane == 0) tg_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]) + (tg_ss[4] + tg_ss[5]) + (tg_ss[6] + tg_ss[7]);
        tg_ss[0] = rsqrt(tot / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_ss[0];
    o4[tid]       = v0 * inv * w4[tid];
    o4[tid + 256] = v1 * inv * w4[tid + 256];
}

// FUSED Batched hc_combine + NEXT hc_grouped_rmsnorm_f32
kernel void hc_combine_and_norm_f32_batch(
    device float       *res_hc    [[buffer(0)]],
    device const float *block_out [[buffer(1)]],
    device const float *lo_inj    [[buffer(2)]],
    device const float *next_w    [[buffer(3)]],
    device float       *xn_out    [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  simd_lane               [[thread_index_in_simdgroup]],
    uint  simd_id                 [[simdgroup_index_in_threadgroup]])
{
    uint c = tgid.x, b = tgid.y;
    uint xbase4 = (b * Q4_HC_DIM + c * Q4_HIDDEN) >> 2;
    uint wbase4 = (c * Q4_HIDDEN) >> 2;
    device float4       *r4  = (device float4 *)res_hc + xbase4;
    device const float4 *b4  = (device const float4 *)(block_out + b * Q4_HIDDEN);
    device const float4 *w4  = (device const float4 *)next_w + wbase4;
    device float4       *xn4 = (device float4 *)xn_out + xbase4;

    float inj_w = 2.0f * fast_sigmoid(lo_inj[b * 260 + 256 + c]);
    float4 v0 = fma(inj_w, b4[tid],       r4[tid]);
    float4 v1 = fma(inj_w, b4[tid + 256], r4[tid + 256]);
    r4[tid]       = v0;
    r4[tid + 256] = v1;

    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_ss[8];
    if (simd_lane == 0) tg_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]) + (tg_ss[4] + tg_ss[5]) + (tg_ss[6] + tg_ss[7]);
        tg_ss[0] = rsqrt(tot / float(Q4_HIDDEN) + Q4_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_ss[0];
    xn4[tid]       = v0 * inv * w4[tid];
    xn4[tid + 256] = v1 * inv * w4[tid + 256];
}

// FUSED Zero-Spill Multi-Token SiLU(lo[TB,256]) + W_up(Q4_0) + Sigmoid Gate + 4-Stream Collapse!
// Reads FP16 b_xn (halves xn L1/L2 footprint!) and writes BOTH FP32 b_cur + FP16 b_f16_tmp in ONE pass!
template<uint TB>
kernel void hc_up_gate_collapse_q4_t(
    device const float   *lo_in     [[buffer(0)]],
    device const uint8_t *w_up      [[buffer(1)]],
    device const half    *xn        [[buffer(2)]], // [TB, 8192] FP16 (from hc_grouped_rmsnorm_batch!)
    device float         *mixed     [[buffer(3)]], // [TB, 2048] FP32
    device half          *mixed_f16 [[buffer(4)]], // [TB, 2048] FP16 (zero cast pass!)
    constant uint        &stride_l  [[buffer(5)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_lo[TB][256];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        uint base = t * stride_l;
        s_lo[t][tid]       = fast_silu(lo_in[base + tid]);
        s_lo[t][tid + 128] = fast_silu(lo_in[base + tid + 128]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_r = simd_lane >> 3;
    uint blk_id  = simd_lane & 7u;
    uint j       = (tgid * 4 + simd_id) * 4 + local_r;
    if (j >= Q4_HIDDEN) return;

    float acc4[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) acc4[t] = 0.0f;

    uint k_off = blk_id << 5;
    for (uint c = 0; c < Q4_HC; ++c) {
        uint row = c * Q4_HIDDEN + j;
        device const block_q4_0 *blk = (device const block_q4_0 *)(w_up + ((ulong)row * 8UL + (ulong)blk_id) * 18UL);
        float d = float(blk->d);
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;

        float sq[TB];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) sq[t] = 0.0f;

        #pragma clang loop unroll(full)
        for (uint g = 0; g < 4; ++g) {
            uchar4 a = uchar4(q4[g]);
            float4 wl = float4(a & uchar4(15u)) - 8.0f;
            float4 wh = float4(a >> uchar4(4u)) - 8.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TB; ++t) {
                threadgroup const float4 *xb = (threadgroup const float4 *)(s_lo[t] + k_off);
                sq[t] += dot(wl, xb[g]) + dot(wh, xb[g + 4]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            float part = d * sq[t];
            part += simd_shuffle_xor(part, 4);
            part += simd_shuffle_xor(part, 2);
            part += simd_shuffle_xor(part, 1);
            if (blk_id == 0) acc4[t] = fma(float(xn[t * Q4_HC_DIM + row]), fast_sigmoid(part), acc4[t]);
        }
    }
    if (blk_id == 0) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            mixed_f16[t * Q4_HIDDEN + j] = half(acc4[t] * 0.25f);
        }
    }
}

template [[host_name("hc_up_q4_b2")]] kernel void hc_up_gate_collapse_q4_t<2>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b3")]] kernel void hc_up_gate_collapse_q4_t<3>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b4")]] kernel void hc_up_gate_collapse_q4_t<4>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b5")]] kernel void hc_up_gate_collapse_q4_t<5>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b6")]] kernel void hc_up_gate_collapse_q4_t<6>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b7")]] kernel void hc_up_gate_collapse_q4_t<7>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b8")]] kernel void hc_up_gate_collapse_q4_t<8>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b9")]] kernel void hc_up_gate_collapse_q4_t<9>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b10")]] kernel void hc_up_gate_collapse_q4_t<10>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b11")]] kernel void hc_up_gate_collapse_q4_t<11>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q4_b12")]] kernel void hc_up_gate_collapse_q4_t<12>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);

template<uint TB>
kernel void hc_up_gate_collapse_q8_t(
    device const float   *lo_in     [[buffer(0)]],
    device const uint8_t *w_up      [[buffer(1)]],
    device const half    *xn        [[buffer(2)]],
    device float         *mixed     [[buffer(3)]],
    device half          *mixed_f16 [[buffer(4)]],
    constant uint        &stride_l  [[buffer(5)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_lo[TB][256];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        uint base = t * stride_l;
        s_lo[t][tid]       = fast_silu(lo_in[base + tid]);
        s_lo[t][tid + 128] = fast_silu(lo_in[base + tid + 128]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_r = simd_lane >> 3;
    uint blk_id  = simd_lane & 7u;
    uint j       = (tgid * 4 + simd_id) * 4 + local_r;
    if (j >= Q4_HIDDEN) return;

    float acc4[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) acc4[t] = 0.0f;

    uint k_off = blk_id << 5;
    for (uint c = 0; c < Q4_HC; ++c) {
        uint row = c * Q4_HIDDEN + j;
        device const block_q8_0 *blk = (device const block_q8_0 *)(w_up + ((ulong)row * 8UL + (ulong)blk_id) * 34UL);
        float d = float(blk->d);
        device const char2 *q2 = (device const char2 *)blk->qs;

        float sq[TB];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) sq[t] = 0.0f;

        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) {
            char2 c0 = q2[g * 2], c1 = q2[g * 2 + 1];
            float4 wv = float4(c0.x, c0.y, c1.x, c1.y);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TB; ++t) {
                threadgroup const float4 *xb = (threadgroup const float4 *)(s_lo[t] + k_off);
                sq[t] += dot(wv, xb[g]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            float part = d * sq[t];
            part += simd_shuffle_xor(part, 4);
            part += simd_shuffle_xor(part, 2);
            part += simd_shuffle_xor(part, 1);
            if (blk_id == 0) acc4[t] = fma(float(xn[t * Q4_HC_DIM + row]), fast_sigmoid(part), acc4[t]);
        }
    }
    if (blk_id == 0) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            mixed_f16[t * Q4_HIDDEN + j] = half(acc4[t] * 0.25f);
        }
    }
}

template [[host_name("hc_up_q8_b2")]] kernel void hc_up_gate_collapse_q8_t<2>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b3")]] kernel void hc_up_gate_collapse_q8_t<3>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b4")]] kernel void hc_up_gate_collapse_q8_t<4>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b5")]] kernel void hc_up_gate_collapse_q8_t<5>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b6")]] kernel void hc_up_gate_collapse_q8_t<6>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b7")]] kernel void hc_up_gate_collapse_q8_t<7>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b8")]] kernel void hc_up_gate_collapse_q8_t<8>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b9")]] kernel void hc_up_gate_collapse_q8_t<9>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b10")]] kernel void hc_up_gate_collapse_q8_t<10>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b11")]] kernel void hc_up_gate_collapse_q8_t<11>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("hc_up_q8_b12")]] kernel void hc_up_gate_collapse_q8_t<12>(device const float*, device const uint8_t*, device const half*, device float*, device half*, constant uint&, uint, uint, uint, uint);

// Batched FP32 GDN RMSNorm + Sigmoid Gate (in-place on out_buf[B, 4096])
kernel void gdn_rms_sigmoid_f32_batch(
    device float       *out_buf  [[buffer(0)]],
    device const float *qkvz_in  [[buffer(1)]],
    device const float *ssm_norm [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    uint hv = tgid.x, t = tgid.y;
    uint col4 = lane << 2;
    uint base = t * Q4_GDN_VAL_DIM + hv * 128 + col4;
    float4 o4  = *(device const float4 *)(out_buf + base);
    float inv_o = rsqrt(simd_sum(dot(o4, o4)) / 128.0f + Q4_RMS_EPS);
    float4 z4  = *(device const float4 *)(qkvz_in + t * (Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM) + Q4_GDN_CONV_DIM + hv * 128 + col4);
    float4 nw4 = *(device const float4 *)(ssm_norm + col4);
    float4 sig_z = 1.0f / (1.0f + exp(-z4));
    *(device float4 *)(out_buf + base) = o4 * inv_o * nw4 * sig_z;
}

// Zero-Spill Multi-Token FP16 MoE Router + Shared Gate GEMV (reads FP16 X -> 2x less L1 traffic!)
template<uint TB>
kernel void moe_router_gemv_t(
    device const half  *X          [[buffer(0)]],
    device const half  *w_router   [[buffer(1)]],
    device const float *w_sh_gate  [[buffer(2)]],
    device float       *logits_out [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row > Q4_NUM_EXPERTS) return;

    float acc[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;

    if (row < Q4_NUM_EXPERTS) {
        device const half4 *w4 = (device const half4 *)(w_router + (ulong)row * (ulong)Q4_HIDDEN);
        for (uint g = simd_lane; g < (Q4_HIDDEN >> 2); g += 32) {
            half4 wv = w4[g];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TB; ++t) {
                device const half4 *x4 = (device const half4 *)(X + t * Q4_HIDDEN);
                acc[t] += float(dot(wv, x4[g]));
            }
        }
    } else {
        device const float4 *w4 = (device const float4 *)w_sh_gate;
        for (uint g = simd_lane; g < (Q4_HIDDEN >> 2); g += 32) {
            float4 wv = w4[g];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TB; ++t) {
                device const half4 *x4 = (device const half4 *)(X + t * Q4_HIDDEN);
                acc[t] += dot(wv, float4(x4[g]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        float s = simd_sum(acc[t]);
        if (simd_lane == 0) logits_out[t * (Q4_NUM_EXPERTS + 1) + row] = s;
    }
}

template [[host_name("moe_rtr_b2")]] kernel void moe_router_gemv_t<2>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b3")]] kernel void moe_router_gemv_t<3>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b4")]] kernel void moe_router_gemv_t<4>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b5")]] kernel void moe_router_gemv_t<5>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b6")]] kernel void moe_router_gemv_t<6>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b7")]] kernel void moe_router_gemv_t<7>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b8")]] kernel void moe_router_gemv_t<8>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b9")]] kernel void moe_router_gemv_t<9>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b10")]] kernel void moe_router_gemv_t<10>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b11")]] kernel void moe_router_gemv_t<11>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);
template [[host_name("moe_rtr_b12")]] kernel void moe_router_gemv_t<12>(device const half*, device const half*, device const float*, device float*, uint, uint, uint);

// Batched MoE Router Select from moe_router_gemv_t logits[B, 257]
kernel void moe_router_select_verify(
    device const float *logits_in [[buffer(0)]],
    device uint        *top_ids   [[buffer(1)]],
    device float       *top_w     [[buffer(2)]],
    uint b                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float probs[256];
    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];

    uint base = b * (Q4_NUM_EXPERTS + 1);
    float val = logits_in[base + tid];
    float mx = simd_max(val);
    if (simd_lane == 0) tg_max[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_l = max(max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3])),
                      max(max(tg_max[4], tg_max[5]), max(tg_max[6], tg_max[7])));
    float ex = exp(val - max_l);
    float sm = simd_sum(ex);
    if (simd_lane == 0) tg_sum[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = 1.0f / (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] +
                          tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]);
    probs[tid] = ex * inv_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One SIMD group selects eight winners. Each lane owns eight experts.
    // Reduce ties by expert ID to preserve the serial scan's first match.
    if (simd_id == 0) {
        float local_p[8];
        for (uint i = 0; i < 8; ++i) local_p[i] = probs[32 * i + simd_lane];
        float sel_sum = 0.0f;
        float weight = 0.0f;
        for (uint k = 0; k < Q4_TOP_K; ++k) {
            float best = -1.0f;
            uint index = 0;
            for (uint i = 0; i < 8; ++i) {
                if (local_p[i] > best) { best = local_p[i]; index = i; }
            }
            float winner = simd_max(best);
            uint id = simd_min(best == winner ? 32 * index + simd_lane : 256u);
            if (simd_lane == k) {
                top_ids[b * 8 + k] = id;
                weight = winner;
            }
            sel_sum += winner;
            if (simd_lane == (id & 31u)) local_p[index] = -2.0f;
        }
        if (simd_lane < Q4_TOP_K)
            top_w[b * 9 + simd_lane] = weight * (1.0f / max(sel_sum, 1e-12f));
        if (simd_lane == 0)
            top_w[b * 9 + 8] = fast_sigmoid(logits_in[base + Q4_NUM_EXPERTS]);
    }
}

// Batched Shared Expert SwiGLU FP32 in-place
kernel void swiglu_mul_f32_inplace(
    device float       *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    constant uint      &n    [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < n) gate[tid] = fast_silu(gate[tid]) * up[tid];
}

// ZERO-SRAM, ZERO-SPILL Direct Bucketed Q2_G128 MoE Gate+Up+SwiGLU!
// Processes 1 token (85% of active experts!) or 2 tokens in pure scalar hardware registers!
kernel void moe_verify_gate_up_q2(
    device const float   *X          [[buffer(0)]],
    device const uint8_t *w_gate_exp [[buffer(1)]],
    device const uint8_t *w_up_exp   [[buffer(2)]],
    device const uint    *exp_counts [[buffer(3)]],
    device const uint    *exp_toks   [[buffer(4)]],
    device const uint    *exp_slots  [[buffer(5)]],
    device half          *inter_f16  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  simd_lane                  [[thread_index_in_simdgroup]],
    uint  simd_id                    [[simdgroup_index_in_threadgroup]])
{
    uint exp_id = tgid.y;
    uint cnt = exp_counts[exp_id];
    if (cnt == 0) return;

    uint row = tgid.x * 4 + simd_id;
    if (row >= Q4_MOE_INTER) return;

    ulong row_off = ((ulong)exp_id * 512UL + (ulong)row) * (16UL * 36UL);
    uint blk_id = simd_lane >> 1;
    uint half_b = simd_lane & 1u;
    device const block_q2_g128 *bg = (device const block_q2_g128 *)(w_gate_exp + row_off) + blk_id;
    device const block_q2_g128 *bu = (device const block_q2_g128 *)(w_up_exp   + row_off) + blk_id;

    float dg = float(bg->d), mg = float(bg->m);
    float du = float(bu->d), mu = float(bu->m);
    uint q_off = half_b << 4;
    uint k_off = (blk_id << 7) + (half_b << 6);
    uint list_base = exp_id * 256;

    // Pair-by-pair scalar register loop (ZERO stack arrays, 1-pass for cnt <= 2 = 97% of experts!)
    for (uint m = 0; m < cnt; m += 2) {
        uint t0 = exp_toks[list_base + m];
        uint s0 = exp_slots[list_base + m];
        device const float4 *x0 = (device const float4 *)(X + t0 * Q4_HIDDEN + k_off);
        if (m + 1 < cnt) {
            uint t1 = exp_toks[list_base + m + 1];
            uint s1 = exp_slots[list_base + m + 1];
            device const float4 *x1 = (device const float4 *)(X + t1 * Q4_HIDDEN + k_off);
            float ag0 = 0.0f, au0 = 0.0f, sx0 = 0.0f;
            float ag1 = 0.0f, au1 = 0.0f, sx1 = 0.0f;
            for (uint g = 0; g < 16; ++g) {
                uint8_t qg = bg->qs[q_off + g];
                uint8_t qu = bu->qs[q_off + g];
                float4 wg = float4(float((qg >> 0) & 3u), float((qg >> 2) & 3u), float((qg >> 4) & 3u), float((qg >> 6) & 3u));
                float4 wu = float4(float((qu >> 0) & 3u), float((qu >> 2) & 3u), float((qu >> 4) & 3u), float((qu >> 6) & 3u));
                float4 v0 = x0[g];
                sx0 += (v0.x + v0.y) + (v0.z + v0.w);
                ag0 += dot(wg, v0); au0 += dot(wu, v0);
                float4 v1 = x1[g];
                sx1 += (v1.x + v1.y) + (v1.z + v1.w);
                ag1 += dot(wg, v1); au1 += dot(wu, v1);
            }
            float vg0 = simd_sum(fma(dg, ag0, mg * sx0));
            float vu0 = simd_sum(fma(du, au0, mu * sx0));
            float vg1 = simd_sum(fma(dg, ag1, mg * sx1));
            float vu1 = simd_sum(fma(du, au1, mu * sx1));
            if (simd_lane == 0) {
                inter_f16[(t0 * 8 + s0) * Q4_MOE_INTER + row] = half(fast_silu(vg0) * vu0);
                inter_f16[(t1 * 8 + s1) * Q4_MOE_INTER + row] = half(fast_silu(vg1) * vu1);
            }
        } else {
            float ag0 = 0.0f, au0 = 0.0f, sx0 = 0.0f;
            for (uint g = 0; g < 16; ++g) {
                uint8_t qg = bg->qs[q_off + g];
                uint8_t qu = bu->qs[q_off + g];
                float4 wg = float4(float((qg >> 0) & 3u), float((qg >> 2) & 3u), float((qg >> 4) & 3u), float((qg >> 6) & 3u));
                float4 wu = float4(float((qu >> 0) & 3u), float((qu >> 2) & 3u), float((qu >> 4) & 3u), float((qu >> 6) & 3u));
                float4 v0 = x0[g];
                sx0 += (v0.x + v0.y) + (v0.z + v0.w);
                ag0 += dot(wg, v0); au0 += dot(wu, v0);
            }
            float vg0 = simd_sum(fma(dg, ag0, mg * sx0));
            float vu0 = simd_sum(fma(du, au0, mu * sx0));
            if (simd_lane == 0) {
                inter_f16[(t0 * 8 + s0) * Q4_MOE_INTER + row] = half(fast_silu(vg0) * vu0);
            }
        }
    }
}

// ZERO-SRAM, ZERO-SPILL Direct Bucketed Q2_G128 MoE Down-Projection!
kernel void moe_verify_down_q2(
    device const half    *inter_f16  [[buffer(0)]],
    device const uint8_t *w_down_exp [[buffer(1)]],
    device const uint    *exp_counts [[buffer(2)]],
    device const uint    *exp_toks   [[buffer(3)]],
    device const uint    *exp_slots  [[buffer(4)]],
    device half          *slot_out   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  simd_lane                  [[thread_index_in_simdgroup]],
    uint  simd_id                    [[simdgroup_index_in_threadgroup]])
{
    uint exp_id = tgid.y;
    uint cnt = exp_counts[exp_id];
    if (cnt == 0) return;

    uint row = tgid.x * 4 + simd_id;
    if (row >= Q4_HIDDEN) return;

    ulong row_off = ((ulong)exp_id * 2048UL + (ulong)row) * (4UL * 36UL);
    uint blk_id = simd_lane >> 3;
    uint sub_l  = simd_lane & 7u;
    device const block_q2_g128 *bd = (device const block_q2_g128 *)(w_down_exp + row_off) + blk_id;
    float dd = float(bd->d), md = float(bd->m);
    uint q_off = sub_l << 2;
    uint k_off = (blk_id << 7) + (sub_l << 4);
    uint list_base = exp_id * 256;

    for (uint m = 0; m < cnt; m += 2) {
        uint r0 = exp_toks[list_base + m] * 8 + exp_slots[list_base + m];
        device const half4 *x0 = (device const half4 *)(inter_f16 + r0 * Q4_MOE_INTER + k_off);
        if (m + 1 < cnt) {
            uint r1 = exp_toks[list_base + m + 1] * 8 + exp_slots[list_base + m + 1];
            device const half4 *x1 = (device const half4 *)(inter_f16 + r1 * Q4_MOE_INTER + k_off);
            float a0 = 0.0f, s0 = 0.0f, a1 = 0.0f, s1 = 0.0f;
            for (uint g = 0; g < 4; ++g) {
                uint8_t q = bd->qs[q_off + g];
                float4 wv = float4(float((q >> 0) & 3u), float((q >> 2) & 3u), float((q >> 4) & 3u), float((q >> 6) & 3u));
                float4 v0 = float4(x0[g]); s0 += (v0.x + v0.y) + (v0.z + v0.w); a0 += dot(wv, v0);
                float4 v1 = float4(x1[g]); s1 += (v1.x + v1.y) + (v1.z + v1.w); a1 += dot(wv, v1);
            }
            float val0 = simd_sum(fma(dd, a0, md * s0));
            float val1 = simd_sum(fma(dd, a1, md * s1));
            if (simd_lane == 0) {
                slot_out[r0 * Q4_HIDDEN + row] = half(val0);
                slot_out[r1 * Q4_HIDDEN + row] = half(val1);
            }
        } else {
            float a0 = 0.0f, s0 = 0.0f;
            for (uint g = 0; g < 4; ++g) {
                uint8_t q = bd->qs[q_off + g];
                float4 wv = float4(float((q >> 0) & 3u), float((q >> 2) & 3u), float((q >> 4) & 3u), float((q >> 6) & 3u));
                float4 v0 = float4(x0[g]); s0 += (v0.x + v0.y) + (v0.z + v0.w); a0 += dot(wv, v0);
            }
            float val0 = simd_sum(fma(dd, a0, md * s0));
            if (simd_lane == 0) slot_out[r0 * Q4_HIDDEN + row] = half(val0);
        }
    }
}

// A batch has at most B * Q4_TOP_K experts. Fill the unused tail with
// a sentinel so fixed-size grids can skip it before any weight access.
kernel void moe_build_buckets_direct(
    device const uint *top_ids     [[buffer(0)]], // [B, 8]
    device uint       *exp_counts  [[buffer(1)]], // [256]
    device uint       *exp_toks    [[buffer(2)]], // [256, 256]
    device uint       *exp_slots   [[buffer(3)]], // [256, 256]
    device uint       *active_exps [[buffer(4)]], // [256]
    constant uint     &B           [[buffer(5)]],
    uint e                         [[thread_index_in_threadgroup]])
{
    uint cnt = 0;
    uint base = e * 256;
    for (uint b = 0; b < B; ++b) {
        uint row_off = b * 8;
        for (uint k = 0; k < Q4_TOP_K; ++k) {
            if (top_ids[row_off + k] == e) {
                exp_toks[base + cnt]  = b;
                exp_slots[base + cnt] = k;
                cnt++;
            }
        }
    }
    exp_counts[e] = cnt;

    // Compact in ascending expert order with a two-level prefix sum.
    threadgroup uint counts[8];
    uint active = uint(cnt != 0);
    uint rank = simd_prefix_exclusive_sum(active);
    uint count = simd_sum(active);
    if ((e & 31u) == 0) counts[e >> 5] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_act = 0;
    for (uint i = 0; i < 8; ++i) {
        if (i < (e >> 5)) rank += counts[i];
        n_act += counts[i];
    }
    if (active) active_exps[rank] = e;
    if (e >= n_act && e < B * Q4_TOP_K) active_exps[e] = Q4_NUM_EXPERTS;
}

// MoE-Spec Expert Budgeting + Per-Token Dynamic Top-K / Top-P Routing (1 TG x 256 threads).
// Decouples speculative batch size B from sparse MoE expert union explosion:
//   1) Prunes each token's tail experts beyond active_k or cumulative mass top_p (keeping >= 3 experts).
//   2) Aggregates weighted routing importance across the batch (giving b=0 a 1.5x priority weight).
//   3) Keeps at most exp_budget highest-importance experts per layer and renormalizes token weights!
kernel void moe_build_buckets_budget(
    device uint       *top_ids     [[buffer(0)]], // [B, 8]
    device float      *top_w       [[buffer(1)]], // [B, 9] (read-write: zeros pruned slots & renormalizes!)
    device uint       *exp_counts  [[buffer(2)]], // [256]
    device uint       *exp_toks    [[buffer(3)]], // [256, 256]
    device uint       *exp_slots   [[buffer(4)]], // [256, 256]
    device uint       *active_exps [[buffer(5)]], // [256]
    constant uint     &B           [[buffer(6)]],
    constant uint     &active_k    [[buffer(7)]], // 1..8
    constant float    &top_p_exp   [[buffer(8)]], // 0.5..1.0
    constant uint     &exp_budget  [[buffer(9)]], // 0 = unlimited, else max unique experts/layer
    uint e                         [[thread_index_in_threadgroup]])
{
    // Step 1: Per-token dynamic top-k / top-p pruning (threads 0..B-1 run in parallel!)
    if (e < B) {
        uint id_off = e * 8;
        uint w_off  = e * 9;
        float cum = 0.0f;
        uint k_lim = min(active_k, (uint)Q4_TOP_K);
        if (k_lim < 1u) k_lim = 1u;
        uint k_min = min(3u, k_lim);
        bool stop = false;
        for (uint k = 0; k < Q4_TOP_K; ++k) {
            if (k >= k_lim || stop) {
                top_ids[id_off + k] = Q4_NUM_EXPERTS;
                top_w[w_off + k]    = 0.0f;
            } else {
                cum += top_w[w_off + k];
                if (k + 1 >= k_min && cum >= top_p_exp) stop = true;
            }
        }
        if (cum > 1e-12f && cum < 0.9999f) {
            float inv = 1.0f / cum;
            for (uint k = 0; k < Q4_TOP_K; ++k) top_w[w_off + k] *= inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Step 2: Each thread e (0..255) builds its token bucket & batch importance score
    uint cnt = 0;
    float score = 0.0f;
    uint base = e * 256;
    for (uint b = 0; b < B; ++b) {
        uint id_off = b * 8;
        uint w_off  = b * 9;
        float prio  = (b == 0) ? 1.5f : 1.0f;
        for (uint k = 0; k < Q4_TOP_K; ++k) {
            if (top_ids[id_off + k] == e) {
                exp_toks[base + cnt]  = b;
                exp_slots[base + cnt] = k;
                score += prio * top_w[w_off + k];
                cnt++;
            }
        }
    }

    threadgroup float tg_score[256];
    threadgroup uint  tg_keep[256];
    tg_score[e] = (cnt > 0) ? score : -1.0f;
    tg_keep[e]  = (cnt > 0) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Enforce MoE-Spec batch expert budget E_max (thread 0 selects top-E_max experts)
    uint grid_y = (exp_budget > 0 && exp_budget < B * Q4_TOP_K) ? exp_budget : (B * Q4_TOP_K);
    if (e == 0) {
        uint n_act = 0;
        for (uint i = 0; i < 256; ++i) n_act += tg_keep[i];
        if (exp_budget > 0 && n_act > exp_budget) {
            for (uint i = 0; i < 256; ++i) tg_keep[i] = 0u;
            for (uint pick = 0; pick < exp_budget; ++pick) {
                float best_s = -1.0f;
                uint  best_i = 0;
                for (uint i = 0; i < 256; ++i) {
                    if (tg_score[i] > best_s) { best_s = tg_score[i]; best_i = i; }
                }
                if (best_s <= 0.0f) break;
                tg_keep[best_i] = 1u;
                tg_score[best_i] = -2.0f;
            }
            n_act = exp_budget;
        }
        uint out_idx = 0;
        for (uint i = 0; i < 256; ++i) {
            if (tg_keep[i]) active_exps[out_idx++] = i;
        }
        while (out_idx < grid_y) active_exps[out_idx++] = Q4_NUM_EXPERTS;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    exp_counts[e] = tg_keep[e] ? cnt : 0u;

    // Step 4: Zero dropped expert weights and renormalize each token's kept expert weights
    if (e < B && exp_budget > 0) {
        uint id_off = e * 8;
        uint w_off  = e * 9;
        float kept_sum = 0.0f;
        for (uint k = 0; k < Q4_TOP_K; ++k) {
            uint eid = top_ids[id_off + k];
            if (eid < Q4_NUM_EXPERTS && tg_keep[eid]) {
                kept_sum += top_w[w_off + k];
            } else {
                top_w[w_off + k] = 0.0f;
            }
        }
        if (kept_sum > 1e-12f && kept_sum < 0.9999f) {
            float inv = 1.0f / kept_sum;
            for (uint k = 0; k < Q4_TOP_K; ++k) top_w[w_off + k] *= inv;
        }
    }
}

// Expand all four 2-bit fields with one indexed load. Keep the 2 KiB
// table in constant memory and the channel order used by Q2_G128.
#define Q2_ROW(y,z,w) half4(0,y,z,w), half4(1,y,z,w), half4(2,y,z,w), half4(3,y,z,w)
#define Q2_TILE(z,w) Q2_ROW(0,z,w), Q2_ROW(1,z,w), Q2_ROW(2,z,w), Q2_ROW(3,z,w)
#define Q2_PAGE(w) Q2_TILE(0,w), Q2_TILE(1,w), Q2_TILE(2,w), Q2_TILE(3,w)
constant half4 q2lut[256] = { Q2_PAGE(0), Q2_PAGE(1), Q2_PAGE(2), Q2_PAGE(3) };
#undef Q2_PAGE
#undef Q2_TILE
#undef Q2_ROW

kernel void moe_verify_gate_up_compact(
    device const half    *X_f16       [[buffer(0)]], // [B, 2048] FP16
    device const uint8_t *w_gate_exp  [[buffer(1)]],
    device const uint8_t *w_up_exp    [[buffer(2)]],
    device const uint    *exp_counts  [[buffer(3)]],
    device const uint    *exp_toks    [[buffer(4)]],
    device const uint    *exp_slots   [[buffer(5)]],
    device const uint    *active_exps [[buffer(6)]],
    device half          *inter_f16   [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  simd_lane                   [[thread_index_in_simdgroup]],
    uint  simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint exp_id = active_exps[tgid.y];
    if (exp_id >= Q4_NUM_EXPERTS) return;
    uint cnt = exp_counts[exp_id];
    uint row = tgid.x * 4 + simd_id;
    if (row >= Q4_MOE_INTER) return;

    uint blk_id = simd_lane >> 1;
    uint half_b = simd_lane & 1u;
    ulong off = ((ulong)exp_id * 512UL + (ulong)row) * (16UL * 36UL);
    device const block_q2_g128 *bg = (device const block_q2_g128 *)(w_gate_exp + off) + blk_id;
    device const block_q2_g128 *bu = (device const block_q2_g128 *)(w_up_exp   + off) + blk_id;

    float dg = float(bg->d), mg = float(bg->m);
    float du = float(bu->d), mu = float(bu->m);
    uint q_off = half_b << 4;
    uint4 qg_v = *(device const packed_uint4 *)(bg->qs + q_off);
    uint4 qu_v = *(device const packed_uint4 *)(bu->qs + q_off);
    uint k_off = (blk_id << 7) + (half_b << 6);
    uint list_base = exp_id * 256;

    // The expert's weights serve every token in this bucket.
    half4 gate_weights[16], up_weights[16];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) {
        uint shift = (i & 3u) * 8u;
        gate_weights[i] = q2lut[(qg_v[i >> 2] >> shift) & 255u];
        up_weights[i] = q2lut[(qu_v[i >> 2] >> shift) & 255u];
    }

    for (uint m = 0; m < cnt; ++m) {
        uint t = exp_toks[list_base + m];
        uint s = exp_slots[list_base + m];
        device const half4 *x = (device const half4 *)(X_f16 + t * Q4_HIDDEN + k_off);
        float ag = 0.0f, au = 0.0f, sx = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            half4 xv = x[i];
            sx += float(xv.x + xv.y) + float(xv.z + xv.w);
            ag += float(dot(gate_weights[i], xv));
            au += float(dot(up_weights[i], xv));
        }
        float vg = simd_sum(fma(dg, ag, mg * sx));
        float vu = simd_sum(fma(du, au, mu * sx));
        if (simd_lane == 0) {
            inter_f16[(t * 8 + s) * Q4_MOE_INTER + row] = half(fast_silu(vg) * vu);
        }
    }
}

// Share each activation vector across adjacent output rows.
kernel void moe_verify_down_compact_x8(
    device const half    *inter_f16   [[buffer(0)]],
    device const uint8_t *w_down_exp  [[buffer(1)]],
    device const uint    *exp_counts  [[buffer(2)]],
    device const uint    *exp_toks    [[buffer(3)]],
    device const uint    *exp_slots   [[buffer(4)]],
    device const uint    *active_exps [[buffer(5)]],
    device half          *slot_out    [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  simd_lane                   [[thread_index_in_simdgroup]],
    uint  simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint exp_id = active_exps[tgid.y];
    if (exp_id >= Q4_NUM_EXPERTS) return;
    uint cnt = exp_counts[exp_id];
    constexpr uint rows = 8;
    uint row = (tgid.x * 4 + simd_id) * rows;
    if (row >= Q4_HIDDEN) return;

    uint blk_id = simd_lane >> 3;
    uint sub_l = simd_lane & 7u;
    uint k_off = (blk_id << 7) + (sub_l << 4);
    ulong base = ((ulong)exp_id * Q4_HIDDEN + row) * (4UL * 36UL);
    device const block_q2_g128 *blocks =
        (device const block_q2_g128 *)(w_down_exp + base) + blk_id;
    float scale[rows], bias[rows];
    half4 weights[rows][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < rows; ++i) {
        device const block_q2_g128 *block = blocks + i * 4;
        scale[i] = float(block->d);
        bias[i] = float(block->m);
        uint packed = *(device const uint *)(block->qs + sub_l * 4);
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 4; ++g)
            weights[i][g] = q2lut[(packed >> (8 * g)) & 255u];
    }

    for (uint m = 0; m < cnt; ++m) {
        uint index = exp_id * 256 + m;
        uint r = exp_toks[index] * 8 + exp_slots[index];
        device const half4 *x = (device const half4 *)(inter_f16 + r * Q4_MOE_INTER + k_off);
        float accum[rows] = {};
        float sx = 0.0f;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 4; ++g) {
            half4 xv = x[g];
            sx += float(xv.x + xv.y) + float(xv.z + xv.w);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < rows; ++i)
                accum[i] += float(dot(weights[i][g], xv));
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < rows; ++i) {
            float v = simd_sum(fma(scale[i], accum[i], bias[i] * sx));
            if (simd_lane == 0) slot_out[r * Q4_HIDDEN + row + i] = half(v);
        }
    }
}

// Each block's zero-point correction is identical for all output rows.
// Keep half4 additions local and accumulate the four terms in FP32.
kernel void q4_block_sums(device const half4 *x [[buffer(0)]],
                          device float *sums [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    #pragma clang fp reassociate(off)
    float sx = 0.0f;
    for (uint g = 0; g < 4; ++g)
        sx += float(dot(half4(1.0h), x[i * 8 + g] + x[i * 8 + g + 4]));
    sums[i] = sx;
}

// L1-Resident Half4 2-Row-Wide Q4_0 Multi-Token GEMV (B = 2..8)!
// Preloads 16B Q4 weights into registers ONCE, then loops outer-t -> only 3 scalar block accumulators (ZERO spills up to B=8!)
template<uint TB, bool precomputed>
kernel void gemv_q4_0_wide_h_t(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]], // [TB, in_stride] FP16 (fits 100% in M5 L1!)
    device float         *Y          [[buffer(2)]], // [TB, out_stride] FP32
    constant uint        &K          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant float       &scale      [[buffer(5)]],
    constant uint        &in_stride  [[buffer(6)]],
    constant uint        &out_stride [[buffer(7)]],
    device const float *sums         [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tgid * 4 + simd_id) * 2;
    if (row0 >= N) return;
    uint row1 = row0 + 1;
    bool has1 = (row1 < N);

    uint nb = K >> 5;
    ulong row_bytes = (ulong)nb * 18UL;
    device const block_q4_0 *w0 = (device const block_q4_0 *)(W + (ulong)row0 * row_bytes);
    device const block_q4_0 *w1 = has1 ? (device const block_q4_0 *)(W + (ulong)row1 * row_bytes) : w0;

    float acc0[TB], acc1[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (uint b = simd_lane; b < nb; b += 32) {
        device const block_q4_0 *b0 = &w0[b];
        device const block_q4_0 *b1 = &w1[b];
        float d0 = float(b0->d), d1 = float(b1->d);
        device const packed_uchar4 *p0 = (device const packed_uchar4 *)b0->qs;
        device const packed_uchar4 *p1 = (device const packed_uchar4 *)b1->qs;
        packed_uchar4 q0[4] = { p0[0], p0[1], p0[2], p0[3] };
        packed_uchar4 q1[4] = { p1[0], p1[1], p1[2], p1[3] };
        uint k_off = b << 5;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            device const half4 *xb = (device const half4 *)(X + t * in_stride + k_off);
            float sq0 = 0.0f, sq1 = 0.0f, sx = precomputed ? sums[t * nb + b] : 0.0f;
            #pragma clang loop unroll(full)
            for (uint g = 0; g < 4; ++g) {
                half4 xl = xb[g], xh = xb[g + 4];
                if (!precomputed) sx += float(dot(half4(1.0h), xl + xh));
                uchar4 a0 = uchar4(q0[g]);
                sq0 += float(dot(half4(a0 & uchar4(15u)), xl)) + float(dot(half4(a0 >> uchar4(4u)), xh));
                uchar4 a1 = uchar4(q1[g]);
                sq1 += float(dot(half4(a1 & uchar4(15u)), xl)) + float(dot(half4(a1 >> uchar4(4u)), xh));
            }
            acc0[t] = fma(d0, sq0 - 8.0f * sx, acc0[t]);
            acc1[t] = fma(d1, sq1 - 8.0f * sx, acc1[t]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        float s0 = simd_sum(acc0[t]);
        float s1 = simd_sum(acc1[t]);
        if (simd_lane == 0) {
            Y[(ulong)t * (ulong)out_stride + row0] = s0 * scale;
            if (has1) Y[(ulong)t * (ulong)out_stride + row1] = s1 * scale;
        }
    }
}

template [[host_name("gemv_q4_wide_h_b2")]] kernel void gemv_q4_0_wide_h_t<2, false>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b3")]] kernel void gemv_q4_0_wide_h_t<3, false>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b4")]] kernel void gemv_q4_0_wide_h_t<4, false>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b5")]] kernel void gemv_q4_0_wide_h_t<5, false>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_sum_h_b5")]] kernel void gemv_q4_0_wide_h_t<5, true>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);

// Full-Occupancy 1-Row-Per-Simdgroup Half4 Q4_0 Multi-Token GEMV for B = 9..12!
// Halves register pressure vs 2-row kernel -> ZERO register spills & 2x occupancy at B = 6..12!
template<uint TB>
kernel void gemv_q4_0_h1_t(
    device const uint8_t *W          [[buffer(0)]],
    device const half    *X          [[buffer(1)]],
    device float         *Y          [[buffer(2)]],
    constant uint        &K          [[buffer(3)]],
    constant uint        &N          [[buffer(4)]],
    constant float       &scale      [[buffer(5)]],
    constant uint        &in_stride  [[buffer(6)]],
    constant uint        &out_stride [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row >= N) return;

    uint nb = K >> 5;
    device const block_q4_0 *w0 = (device const block_q4_0 *)(W + (ulong)row * (ulong)nb * 18UL);

    float acc[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;

    for (uint b = simd_lane; b < nb; b += 32) {
        device const block_q4_0 *b0 = &w0[b];
        float d0 = float(b0->d);
        device const packed_uchar4 *p0 = (device const packed_uchar4 *)b0->qs;
        packed_uchar4 q0[4] = { p0[0], p0[1], p0[2], p0[3] };
        uint k_off = b << 5;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            device const half4 *xb = (device const half4 *)(X + t * in_stride + k_off);
            float sq0 = 0.0f, sx = 0.0f;
            #pragma clang loop unroll(full)
            for (uint g = 0; g < 4; ++g) {
                half4 xl = xb[g], xh = xb[g + 4];
                sx += float(dot(half4(1.0h), xl + xh));
                uchar4 a0 = uchar4(q0[g]);
                sq0 += float(dot(half4(a0 & uchar4(15u)), xl)) + float(dot(half4(a0 >> uchar4(4u)), xh));
            }
            acc[t] = fma(d0, sq0 - 8.0f * sx, acc[t]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        float s0 = simd_sum(acc[t]);
        if (simd_lane == 0) Y[(ulong)t * (ulong)out_stride + row] = s0 * scale;
    }
}

template [[host_name("gemv_q4_wide_h_b6")]] kernel void gemv_q4_0_wide_h_t<6, false>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_sum_h_b6")]] kernel void gemv_q4_0_wide_h_t<6, true>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b7")]] kernel void gemv_q4_0_wide_h_t<7, false>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_sum_h_b7")]] kernel void gemv_q4_0_wide_h_t<7, true>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b8")]] kernel void gemv_q4_0_wide_h_t<8, false>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_sum_h_b8")]] kernel void gemv_q4_0_wide_h_t<8, true>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, device const float*, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b9")]] kernel void gemv_q4_0_h1_t<9>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b10")]] kernel void gemv_q4_0_h1_t<10>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b11")]] kernel void gemv_q4_0_h1_t<11>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("gemv_q4_wide_h_b12")]] kernel void gemv_q4_0_h1_t<12>(device const uint8_t*, device const half*, device float*, constant uint&, constant uint&, constant float&, constant uint&, constant uint&, uint, uint, uint);

// FUSED Shared Expert Gate + Up + SwiGLU -> FP16 [TB, 512] in ONE kernel (eliminates 80 launches + 80 buffer roundtrips!)
// 1 output row per simdgroup (128 TGs for N=512), loads half4 X ONCE for both gate & up!
template<uint TB>
kernel void moe_shared_gu_swiglu_t(
    device const uint8_t *w_gate [[buffer(0)]], // [512, 2048] Q4_0
    device const uint8_t *w_up   [[buffer(1)]], // [512, 2048] Q4_0
    device const half    *X      [[buffer(2)]], // [TB, 2048] FP16
    device half          *Y_f16  [[buffer(3)]], // [TB, 512] FP16
    uint tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row >= Q4_MOE_INTER) return;

    const uint nb = Q4_HIDDEN >> 5; // 64 blocks
    ulong row_off = (ulong)row * (ulong)nb * 18UL;
    device const block_q4_0 *wg = (device const block_q4_0 *)(w_gate + row_off);
    device const block_q4_0 *wu = (device const block_q4_0 *)(w_up   + row_off);

    float ag[TB], au[TB];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint b = simd_lane; b < nb; b += 32) {
        device const block_q4_0 *bg = &wg[b];
        device const block_q4_0 *bu = &wu[b];
        float dg = float(bg->d), du = float(bu->d);
        device const packed_uchar4 *pg = (device const packed_uchar4 *)bg->qs;
        device const packed_uchar4 *pu = (device const packed_uchar4 *)bu->qs;
        packed_uchar4 qg[4] = { pg[0], pg[1], pg[2], pg[3] };
        packed_uchar4 qu[4] = { pu[0], pu[1], pu[2], pu[3] };
        uint k_off = b << 5;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TB; ++t) {
            device const half4 *xb = (device const half4 *)(X + t * Q4_HIDDEN + k_off);
            float sqg = 0.0f, squ = 0.0f, sx = 0.0f;
            #pragma clang loop unroll(full)
            for (uint g = 0; g < 4; ++g) {
                half4 xl = xb[g], xh = xb[g + 4];
                sx += float(dot(half4(1.0h), xl + xh));
                uchar4 a0 = uchar4(qg[g]);
                sqg += float(dot(half4(a0 & uchar4(15u)), xl)) + float(dot(half4(a0 >> uchar4(4u)), xh));
                uchar4 a1 = uchar4(qu[g]);
                squ += float(dot(half4(a1 & uchar4(15u)), xl)) + float(dot(half4(a1 >> uchar4(4u)), xh));
            }
            ag[t] = fma(dg, sqg - 8.0f * sx, ag[t]);
            au[t] = fma(du, squ - 8.0f * sx, au[t]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TB; ++t) {
        float vg = simd_sum(ag[t]);
        float vu = simd_sum(au[t]);
        if (simd_lane == 0) Y_f16[t * Q4_MOE_INTER + row] = half(fast_silu(vg) * vu);
    }
}

template [[host_name("moe_sh_gu_b2")]] kernel void moe_shared_gu_swiglu_t<2>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b3")]] kernel void moe_shared_gu_swiglu_t<3>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b4")]] kernel void moe_shared_gu_swiglu_t<4>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b5")]] kernel void moe_shared_gu_swiglu_t<5>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b6")]] kernel void moe_shared_gu_swiglu_t<6>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b7")]] kernel void moe_shared_gu_swiglu_t<7>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b8")]] kernel void moe_shared_gu_swiglu_t<8>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b9")]] kernel void moe_shared_gu_swiglu_t<9>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b10")]] kernel void moe_shared_gu_swiglu_t<10>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b11")]] kernel void moe_shared_gu_swiglu_t<11>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);
template [[host_name("moe_sh_gu_b12")]] kernel void moe_shared_gu_swiglu_t<12>(device const uint8_t*, device const uint8_t*, device const half*, device half*, uint, uint, uint);

// Also write FP16 copy simultaneously in hc_up_gate_collapse_q4/q8 -> ZERO f32_to_f16 cast!
kernel void f32_to_f16_vec4(
    device const float4 *src [[buffer(0)]],
    device half4        *dst [[buffer(1)]],
    constant uint       &n4  [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < n4) dst[tid] = half4(src[tid]);
}

// High-Accuracy Q4_0 Routed MoE Gate+Up+SwiGLU for Single-Layer Qwen4 MTP (blk.40)!
// Dispatch: grid = (512 / 4 = 128, 9, 1), threads = (128, 1, 1)
kernel void moe_fused_gate_up_swiglu_q4(
    device const float   *x          [[buffer(0)]], // [2048]
    device const uint8_t *w_gate_exp [[buffer(1)]], // [256, 512, 2048] Q4_0
    device const uint8_t *w_up_exp   [[buffer(2)]], // [256, 512, 2048] Q4_0
    device const uint8_t *w_gate_sh  [[buffer(3)]], // [512, 2048] Q4_0
    device const uint8_t *w_up_sh    [[buffer(4)]], // [512, 2048] Q4_0
    device const uint    *top_ids    [[buffer(5)]], // [8]
    device float         *inter      [[buffer(6)]], // [9, 512]
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  simd_lane                  [[thread_index_in_simdgroup]],
    uint  simd_id                    [[simdgroup_index_in_threadgroup]])
{
    uint row  = tgid.x * 4 + simd_id;
    uint slot = tgid.y;
    if (row >= Q4_MOE_INTER) return;

    device const block_q4_0 *bg_row;
    device const block_q4_0 *bu_row;
    if (slot < Q4_TOP_K) {
        uint exp_id = top_ids[slot];
        ulong off = ((ulong)exp_id * 512UL + (ulong)row) * (64UL * 18UL);
        bg_row = (device const block_q4_0 *)(w_gate_exp + off);
        bu_row = (device const block_q4_0 *)(w_up_exp   + off);
    } else {
        ulong off = (ulong)row * (64UL * 18UL);
        bg_row = (device const block_q4_0 *)(w_gate_sh + off);
        bu_row = (device const block_q4_0 *)(w_up_sh   + off);
    }

    float ag = 0.0f, au = 0.0f;
    for (uint b = simd_lane; b < 64; b += 32) {
        device const float4 *xb = (device const float4 *)(x + (b << 5));
        device const block_q4_0 *bg = &bg_row[b];
        device const block_q4_0 *bu = &bu_row[b];
        device const packed_uchar4 *pg = (device const packed_uchar4 *)bg->qs;
        device const packed_uchar4 *pu = (device const packed_uchar4 *)bu->qs;
        float sqg = 0.0f, squ = 0.0f, sx = 0.0f;
        for (uint g = 0; g < 4; ++g) {
            float4 xl = xb[g], xh = xb[g + 4];
            sx += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
            uchar4 a0 = uchar4(pg[g]);
            sqg += dot(float4(a0 & uchar4(15u)), xl) + dot(float4(a0 >> uchar4(4u)), xh);
            uchar4 a1 = uchar4(pu[g]);
            squ += dot(float4(a1 & uchar4(15u)), xl) + dot(float4(a1 >> uchar4(4u)), xh);
        }
        ag = fma(float(bg->d), sqg - 8.0f * sx, ag);
        au = fma(float(bu->d), squ - 8.0f * sx, au);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (simd_lane == 0) {
        inter[slot * Q4_MOE_INTER + row] = fast_silu(ag) * au;
    }
}

// High-Accuracy Q4_0 Routed MoE Down + Weighted Reduce for Single-Layer Qwen4 MTP (blk.40)!
// Dispatch: grid = (2048 / 4 = 512, 1, 1), threads = (128, 1, 1)
kernel void moe_fused_down_reduce_q4(
    device const float   *inter      [[buffer(0)]], // [9, 512]
    device const uint8_t *w_down_exp [[buffer(1)]], // [256, 2048, 512] Q4_0 (16 blocks/row)
    device const uint8_t *w_down_sh  [[buffer(2)]], // [2048, 512] Q4_0
    device const uint    *top_ids    [[buffer(3)]], // [8]
    device const float   *top_w      [[buffer(4)]], // [9]
    device float         *out_buf    [[buffer(5)]], // [2048]
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 4 + simd_id;
    if (row >= Q4_HIDDEN) return;

    // 16 Q4_0 blocks for K=512: lanes 0..15 do half=0 (qs[0..7]), lanes 16..31 do half=1 (qs[8..15])!
    uint b = simd_lane & 15u;
    uint h = simd_lane >> 4; // 0 or 1
    uint g0 = h * 2;
    float total = 0.0f;

    for (uint slot = 0; slot <= Q4_TOP_K; ++slot) {
        device const block_q4_0 *blk;
        if (slot < Q4_TOP_K) {
            uint exp_id = top_ids[slot];
            ulong off = ((ulong)exp_id * 2048UL + (ulong)row) * (16UL * 18UL);
            blk = (device const block_q4_0 *)(w_down_exp + off) + b;
        } else {
            ulong off = (ulong)row * (16UL * 18UL);
            blk = (device const block_q4_0 *)(w_down_sh + off) + b;
        }
        device const float4 *xb = (device const float4 *)(inter + slot * Q4_MOE_INTER + (b << 5));
        device const packed_uchar4 *p = (device const packed_uchar4 *)blk->qs;
        float sq = 0.0f, sx = 0.0f;
        for (uint g = g0; g < g0 + 2; ++g) {
            float4 xl = xb[g], xh = xb[g + 4];
            sx += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
            uchar4 a = uchar4(p[g]);
            sq += dot(float4(a & uchar4(15u)), xl) + dot(float4(a >> uchar4(4u)), xh);
        }
        total = fma(top_w[slot] * float(blk->d), sq - 8.0f * sx, total);
    }
    total = simd_sum(total);
    if (simd_lane == 0) out_buf[row] = total;
}

kernel void gdn_delta_fork(
    device const float *qkv_conv  [[buffer(0)]], // [B, 8192]
    device const float *ba_in     [[buffer(1)]], // [B, 64]
    device const float *ssm_dt    [[buffer(2)]], // [32]
    device const float *ssm_a     [[buffer(3)]], // [32]
    device const float *S_in_all  [[buffer(4)]], // [32, 128, 128]
    device float       *S_out_all [[buffer(5)]], // [32, 128, 128]
    device float       *out_raw   [[buffer(6)]], // [B, 4096]
    constant uint      &B         [[buffer(7)]],
    constant uint      &write_out [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]])
{
    uint hv    = tgid.x;
    uint chunk = tgid.y;
    uint hk    = hv & 15u;
    uint col   = lane & 7u;
    uint qtr_k = lane >> 3;
    uint dv    = (chunk << 3) + col;
    uint dk0   = qtr_k << 5;

    threadgroup float4 sq4[32];
    threadgroup float4 sk4[32];

    device const float *Sin  = S_in_all  + hv * (128 * 128);
    device float       *Sout = S_out_all + hv * (128 * 128);

    float4 s0 = float4(Sin[(dk0+ 0)*128+dv], Sin[(dk0+ 1)*128+dv], Sin[(dk0+ 2)*128+dv], Sin[(dk0+ 3)*128+dv]);
    float4 s1 = float4(Sin[(dk0+ 4)*128+dv], Sin[(dk0+ 5)*128+dv], Sin[(dk0+ 6)*128+dv], Sin[(dk0+ 7)*128+dv]);
    float4 s2 = float4(Sin[(dk0+ 8)*128+dv], Sin[(dk0+ 9)*128+dv], Sin[(dk0+10)*128+dv], Sin[(dk0+11)*128+dv]);
    float4 s3 = float4(Sin[(dk0+12)*128+dv], Sin[(dk0+13)*128+dv], Sin[(dk0+14)*128+dv], Sin[(dk0+15)*128+dv]);
    float4 s4 = float4(Sin[(dk0+16)*128+dv], Sin[(dk0+17)*128+dv], Sin[(dk0+18)*128+dv], Sin[(dk0+19)*128+dv]);
    float4 s5 = float4(Sin[(dk0+20)*128+dv], Sin[(dk0+21)*128+dv], Sin[(dk0+22)*128+dv], Sin[(dk0+23)*128+dv]);
    float4 s6 = float4(Sin[(dk0+24)*128+dv], Sin[(dk0+25)*128+dv], Sin[(dk0+26)*128+dv], Sin[(dk0+27)*128+dv]);
    float4 s7 = float4(Sin[(dk0+28)*128+dv], Sin[(dk0+29)*128+dv], Sin[(dk0+30)*128+dv], Sin[(dk0+31)*128+dv]);

    float dt_b = ssm_dt[hv];
    float a_v  = ssm_a[hv];
    threadgroup const float4 *kp = sk4 + (qtr_k << 3);
    threadgroup const float4 *qp = sq4 + (qtr_k << 3);

    for (uint t = 0; t < B; ++t) {
        device const float *qkv_t = qkv_conv + t * Q4_GDN_CONV_DIM;
        float4 k4 = *(device const float4 *)(qkv_t + 2048 + hk * 128 + (lane << 2));
        float inv_k = rsqrt(simd_sum(dot(k4, k4)) + Q4_RMS_EPS);
        sk4[lane] = k4 * inv_k;
        if (write_out && t + 1u >= write_out) {
            float4 q4 = *(device const float4 *)(qkv_t + hk * 128 + (lane << 2));
            float inv_q = rsqrt(simd_sum(dot(q4, q4)) + Q4_RMS_EPS) * rsqrt(128.0f);
            sq4[lane] = q4 * inv_q;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float vv    = qkv_t[4096 + hv * 128 + dv];
        float beta  = fast_sigmoid(ba_in[t * 64 + hv]);
        float decay = exp(fast_softplus(ba_in[t * 64 + 32 + hv] + dt_b) * a_v);

        float4 k0=kp[0], k1=kp[1], k2=kp[2], k3=kp[3], k4v=kp[4], k5=kp[5], k6=kp[6], k7=kp[7];
        float vp = (dot(s0, k0)  + dot(s1, k1)) + (dot(s2, k2) + dot(s3, k3))
                 + (dot(s4, k4v) + dot(s5, k5)) + (dot(s6, k6) + dot(s7, k7));
        vp += simd_shuffle_xor(vp, 16);
        vp += simd_shuffle_xor(vp, 8);
        float delta = beta * (vv - vp * decay);

        float4 u0 = fma(s0, decay, k0  * delta); float4 u1 = fma(s1, decay, k1 * delta);
        float4 u2 = fma(s2, decay, k2  * delta); float4 u3 = fma(s3, decay, k3 * delta);
        float4 u4 = fma(s4, decay, k4v * delta); float4 u5 = fma(s5, decay, k5 * delta);
        float4 u6 = fma(s6, decay, k6  * delta); float4 u7 = fma(s7, decay, k7 * delta);

        if (write_out && t + 1u >= write_out) {
            float o = (dot(u0, qp[0]) + dot(u1, qp[1])) + (dot(u2, qp[2]) + dot(u3, qp[3]))
                    + (dot(u4, qp[4]) + dot(u5, qp[5])) + (dot(u6, qp[6]) + dot(u7, qp[7]));
            o += simd_shuffle_xor(o, 16);
            o += simd_shuffle_xor(o, 8);
            if (qtr_k == 0) {
                out_raw[(t + 1u - write_out) * Q4_GDN_VAL_DIM + hv * 128 + dv] = o;
            }
        }
        if (t + 2 != B) { s0=u0; s1=u1; s2=u2; s3=u3; s4=u4; s5=u5; s6=u6; s7=u7; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    Sout[(dk0+ 0)*128+dv]=s0.x; Sout[(dk0+ 1)*128+dv]=s0.y; Sout[(dk0+ 2)*128+dv]=s0.z; Sout[(dk0+ 3)*128+dv]=s0.w;
    Sout[(dk0+ 4)*128+dv]=s1.x; Sout[(dk0+ 5)*128+dv]=s1.y; Sout[(dk0+ 6)*128+dv]=s1.z; Sout[(dk0+ 7)*128+dv]=s1.w;
    Sout[(dk0+ 8)*128+dv]=s2.x; Sout[(dk0+ 9)*128+dv]=s2.y; Sout[(dk0+10)*128+dv]=s2.z; Sout[(dk0+11)*128+dv]=s2.w;
    Sout[(dk0+12)*128+dv]=s3.x; Sout[(dk0+13)*128+dv]=s3.y; Sout[(dk0+14)*128+dv]=s3.z; Sout[(dk0+15)*128+dv]=s3.w;
    Sout[(dk0+16)*128+dv]=s4.x; Sout[(dk0+17)*128+dv]=s4.y; Sout[(dk0+18)*128+dv]=s4.z; Sout[(dk0+19)*128+dv]=s4.w;
    Sout[(dk0+20)*128+dv]=s5.x; Sout[(dk0+21)*128+dv]=s5.y; Sout[(dk0+22)*128+dv]=s5.z; Sout[(dk0+23)*128+dv]=s5.w;
    Sout[(dk0+24)*128+dv]=s6.x; Sout[(dk0+25)*128+dv]=s6.y; Sout[(dk0+26)*128+dv]=s6.z; Sout[(dk0+27)*128+dv]=s6.w;
    Sout[(dk0+28)*128+dv]=s7.x; Sout[(dk0+29)*128+dv]=s7.y; Sout[(dk0+30)*128+dv]=s7.z; Sout[(dk0+31)*128+dv]=s7.w;
}

kernel void ple_dilated_conv_add_verify_fork(
    device const float *normed   [[buffer(0)]], // [B, 8192]
    device const float *gated    [[buffer(1)]], // [B, 8192]
    device const float *conv_w   [[buffer(2)]], // [8192, 4]
    device const float *conv_in  [[buffer(3)]], // [9, 8192] (untouched!)
    device float       *conv_out [[buffer(4)]], // [9, 8192] (post-B state)
    device float       *res_hc   [[buffer(5)]], // [B, 8192]
    constant uint      &B        [[buffer(6)]],
    uint ch                      [[thread_position_in_grid]])
{
    if (ch >= Q4_HC_DIM) return;
    float h[9];
    for (uint r = 0; r < 9; ++r) h[r] = conv_in[r * Q4_HC_DIM + ch];
    device const float *w = conv_w + ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint t = 0; t < B; ++t) {
        uint idx = t * Q4_HC_DIM + ch;
        float cur = normed[idx];
        float y = fma(w0, h[0], fma(w1, h[3], fma(w2, h[6], w3 * cur)));
        res_hc[idx] += gated[idx] + fast_silu(y);
        if (t + 2 == B) continue;
        for (uint r = 0; r < 8; ++r) h[r] = h[r + 1];
        h[8] = cur;
    }
    for (uint r = 0; r < 9; ++r) conv_out[r * Q4_HC_DIM + ch] = h[r];
}

kernel void gdn_conv1d_silu_verify_fork(
    device const float *qkvz_in  [[buffer(0)]], // [B, 12288]
    device const float *conv_w   [[buffer(1)]], // [8192, 4]
    device const float *conv_in  [[buffer(2)]], // [3, 8192] (untouched!)
    device float       *conv_out [[buffer(3)]], // [3, 8192] (post-B state)
    device float       *qkv_out  [[buffer(4)]], // [B, 8192]
    device float       *raw_save [[buffer(5)]], // [B, 8192]
    constant uint      &B        [[buffer(6)]],
    uint ch                      [[thread_position_in_grid]])
{
    if (ch >= Q4_GDN_CONV_DIM) return;
    float x0 = conv_in[0 * Q4_GDN_CONV_DIM + ch];
    float x1 = conv_in[1 * Q4_GDN_CONV_DIM + ch];
    float x2 = conv_in[2 * Q4_GDN_CONV_DIM + ch];
    device const float *w = conv_w + ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint t = 0; t < B; ++t) {
        float x3 = qkvz_in[t * (Q4_GDN_CONV_DIM + Q4_GDN_VAL_DIM) + ch];
        raw_save[t * Q4_GDN_CONV_DIM + ch] = x3;
        float y  = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
        qkv_out[t * Q4_GDN_CONV_DIM + ch] = fast_silu(y);
        if (t + 2 == B) continue;
        x0 = x1; x1 = x2; x2 = x3;
    }
    conv_out[0 * Q4_GDN_CONV_DIM + ch] = x0;
    conv_out[1 * Q4_GDN_CONV_DIM + ch] = x1;
    conv_out[2 * Q4_GDN_CONV_DIM + ch] = x2;
}

kernel void qsa_qk_norm_rope_store_batch_fork(
    device const float *q_full    [[buffer(0)]], // [B, 16 * 512]
    device const float *k_in      [[buffer(1)]], // [B, 2 * 256]
    device const float *v_in      [[buffer(2)]], // [B, 2 * 256]
    device const float *q_norm_w  [[buffer(3)]], // [256]
    device const float *k_norm_w  [[buffer(4)]], // [256]
    device float       *q_out     [[buffer(5)]], // [B, 16 * 256]
    device float       *gate_out  [[buffer(6)]], // [B, 16 * 256]
    device half        *k_cache   [[buffer(7)]], // [max_ctx, 2, 256]
    device half        *v_cache   [[buffer(8)]], // [max_ctx, 2, 256]
    constant uint      &start_pos [[buffer(9)]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  d                       [[thread_index_in_threadgroup]],
    uint  simd_lane               [[thread_index_in_simdgroup]],
    uint  simd_id                 [[simdgroup_index_in_threadgroup]])
{
    uint head_slot = tgid.x, b = tgid.y;
    uint slot = start_pos + b;
    uint pos = slot - uint(b + 1 == groups.y);
    threadgroup float tg_buf[256];
    threadgroup float tg_red[8];

    if (head_slot < Q4_QSA_Q_HEADS) {
        uint h = head_slot;
        float qv = q_full[b * 8192 + h * 512 + d];
        gate_out[b * 4096 + h * 256 + d] = q_full[b * 8192 + h * 512 + 256 + d];

        float s2 = simd_sum(qv * qv);
        if (simd_lane == 0) tg_red[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += tg_red[i];
        tg_buf[d] = qv * rsqrt(tot / 256.0f + Q4_RMS_EPS) * q_norm_w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float val = tg_buf[d];
        if (d < Q4_QSA_ROPE_DIM) {
            uint half_r = 32, pair = d & 31;
            float ang = float(pos) * pow(Q4_ROPE_THETA, -float(2 * pair) / 64.0f);
            float c = cos(ang), s = sin(ang);
            float x0 = tg_buf[pair], x1 = tg_buf[pair + half_r];
            val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[b * 4096 + h * 256 + d] = val;
    } else {
        uint hk = head_slot - Q4_QSA_Q_HEADS;
        float kv = k_in[b * 512 + hk * 256 + d];
        v_cache[(ulong)slot * 512UL + hk * 256 + d] = half(v_in[b * 512 + hk * 256 + d]);

        float s2 = simd_sum(kv * kv);
        if (simd_lane == 0) tg_red[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += tg_red[i];
        tg_buf[d] = kv * rsqrt(tot / 256.0f + Q4_RMS_EPS) * k_norm_w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float val = tg_buf[d];
        if (d < Q4_QSA_ROPE_DIM) {
            uint half_r = 32, pair = d & 31;
            float ang = float(pos) * pow(Q4_ROPE_THETA, -float(2 * pair) / 64.0f);
            float c = cos(ang), s = sin(ang);
            float x0 = tg_buf[pair], x1 = tg_buf[pair + half_r];
            val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[(ulong)slot * 512UL + hk * 256 + d] = half(val);
    }
}

kernel void qsa_attention_gated_batch_fork(
    device const float *q_in      [[buffer(0)]], // [B, 16 * 256]
    device const float *gate_in   [[buffer(1)]], // [B, 16 * 256]
    device const half  *k_cache   [[buffer(2)]], // [max_ctx, 2, 256]
    device const half  *v_cache   [[buffer(3)]], // [max_ctx, 2, 256]
    device float       *attn_out  [[buffer(4)]], // [B, 16 * 256]
    constant uint      &start_pos [[buffer(5)]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  d                       [[thread_index_in_threadgroup]],
    uint  simd_lane               [[thread_index_in_simdgroup]],
    uint  simd_id                 [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x, b = tgid.y;
    uint hk = h >> 3;
    bool sibling = b + 1 == groups.y;
    uint n_ctx = start_pos + b + 1 - uint(sibling);
    float qd = q_in[b * 4096 + h * 256 + d];
    const float kq_scale = 1.0f / 16.0f;

    threadgroup float tg_red[8];
    float m_max = -INFINITY, l_sum = 0.0f, acc_v = 0.0f;

    for (uint t = 0; t < n_ctx; ++t) {
        ulong kv_off = (ulong)(t + uint(sibling && t + 1 == n_ctx)) * 512UL + (ulong)hk * 256UL + (ulong)d;
        float kd = float(k_cache[kv_off]);
        float vd = float(v_cache[kv_off]);

        float prod = simd_sum(qd * kd);
        if (simd_lane == 0) tg_red[simd_id] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3] +
                       tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7]) * kq_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float new_m = max(m_max, score);
        float alpha = exp(m_max - new_m);
        float p     = exp(score - new_m);
        acc_v = fma(acc_v, alpha, p * vd);
        l_sum = fma(l_sum, alpha, p);
        m_max = new_m;
    }
    attn_out[b * 4096 + h * 256 + d] = (acc_v / l_sum) * fast_sigmoid(gate_in[b * 4096 + h * 256 + d]);
}

kernel void qsa_indexer_k_batch_fork(
    device const float *idx_k_raw   [[buffer(0)]], // [B, 128]
    device const float *idx_k_norm  [[buffer(1)]], // [128]
    device half        *idx_k_raw_c [[buffer(2)]], // [max_ctx, 128]
    device half        *idx_k_pool  [[buffer(3)]], // [max_ctx/4, 128]
    constant uint      &start_pos   [[buffer(4)]],
    constant uint      &B           [[buffer(5)]],
    uint d                          [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_buf[128];
    threadgroup float tg_red[4];
    for (uint b = 0; b < B; ++b) {
        uint pos = start_pos + b;
        float kv = idx_k_raw[b * 128 + d];
        idx_k_raw_c[(ulong)pos * 128UL + d] = half(kv);
        if (b + 1 < B && ((pos + 1) & 3u) == 0u) {
            uint blk = pos >> 2;
            uint base_p = blk << 2;
            float mean = 0.25f * (float(idx_k_raw_c[(ulong)(base_p + 0) * 128UL + d]) +
                                  float(idx_k_raw_c[(ulong)(base_p + 1) * 128UL + d]) +
                                  float(idx_k_raw_c[(ulong)(base_p + 2) * 128UL + d]) + kv);
            float s2 = simd_sum(mean * mean);
            if (simd_lane == 0) tg_red[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_buf[d] = mean * rsqrt((tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) / 128.0f + Q4_RMS_EPS) * idx_k_norm[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float val = tg_buf[d];
            if (d < Q4_QSA_ROPE_DIM) {
                uint half_r = 32, pair = d & 31;
                float ang = float(base_p) * pow(Q4_ROPE_THETA, -float(2 * pair) / 64.0f);
                float c = cos(ang), s = sin(ang);
                float x0 = tg_buf[pair], x1 = tg_buf[pair + half_r];
                val = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            idx_k_pool[(ulong)blk * 128UL + d] = half(val);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
