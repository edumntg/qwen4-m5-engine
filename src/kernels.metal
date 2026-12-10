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
        acc = fma(top_w[b * 9 + k], float(slot_out[(b * 8 + k) * Q4_HIDDEN + j]), acc);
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
