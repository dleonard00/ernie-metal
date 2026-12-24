#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r9.metal — ERNIE-5.5-Flash Move 37 Round 9 M5 Ultra Super-Kernels
//   1. Zero-smX 8.5 KiB Bank-Free 4-SG Q8_0 NAX Draft lm_head:
//      - gemm_q8_0_lmhead_nax_bm64_r9  (BM=64,  BN=32, BK=128, 3 TGs/core!)
//      - gemm_q8_0_lmhead_nax_bm128_r9 (BM=128, BN=32, BK=128, 3 TGs/core, 1 weight read <=128!)
//   2. Zero-smX 8.5 KiB Bank-Free 4-SG BM=128 Target BF16 MultiMax lm_head:
//      - gemm_bf16_lmhead_m128_r9 (1 weight read for B<=128, 2 for B<=192!)
//   3. 8-SG 32-Head Lockstep L1-Shared Exact Double-Half Flash MLA & HCA Prefill:
//      - mla_sdpa_exact8_bk128_r9 & mla_sdpa_exact8_bk64_r9 (exact p_hi+p_lo + attn_sink!)
//      - hca_sdpa_exact8_bk128_r9 & hca_sdpa_exact8_bk64_r9 (exact p_hi+p_lo + attn_sink + invRoPE!)
//   4. Batched Multi-Slot Ragged mHC Head Contraction (mhc_head_gather_r9) &
//      3D Ragged Prefill FlashAttention (hca_sdpa_exact4_rag_r9 / mla_sdpa_exact4_rag_r9)
//      for single-wave c64 cold burst prefill!
// ============================================================================

inline short2 r9_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    return short2(short(((qid & 2) | (lane & 1)) * 4),
                  short((qid & 4) | ((lane >> 1) & 3)));
}

template <typename CT>
inline void r9_load_b_tg(thread CT& pb, const threadgroup bfloat* Ws, int stride, int tn, int koff, short2 home) {
    const threadgroup bfloat* b0 = Ws + (tn + home.y) * stride + koff + home.x;
    const threadgroup bfloat* b1 = b0 + 8 * stride;
    const threadgroup bfloat* b2 = b0 + 16 * stride;
    const threadgroup bfloat* b3 = b0 + 24 * stride;
    const bfloat4 v0 = *(const threadgroup bfloat4*)b0;
    const bfloat4 v1 = *(const threadgroup bfloat4*)b1;
    const bfloat4 v2 = *(const threadgroup bfloat4*)b2;
    const bfloat4 v3 = *(const threadgroup bfloat4*)b3;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = v0[j];
        pb[4 + j]  = v1[j];
        pb[8 + j]  = v2[j];
        pb[12 + j] = v3[j];
    }
}

template <typename CT>
inline void r9_load_a_dev(thread CT& pa, device const bfloat* a0, device const bfloat* a1) {
    const bfloat4 v0 = *(device const bfloat4*)a0;
    const bfloat4 v1 = *(device const bfloat4*)a1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = v0[j];
        pa[4 + j] = v1[j];
    }
}

inline void r9_apply_hca_invrope_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base) {
    const float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    const float theta = -pos * inv_freq;
    const float c = metal::precise::cos(theta);
    const float s = metal::precise::sin(theta);
    const float nx0 = x0 * c - x1 * s;
    const float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

inline uint r9_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline float4 r9_fp8_lut4(uint w32) {
    const uchar4 b = as_type<uchar4>(w32);
    return float4(half4(FP8_E4M3_H[b.x], FP8_E4M3_H[b.y], FP8_E4M3_H[b.z], FP8_E4M3_H[b.w]));
}

inline void r9_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
    const uchar4 b0 = as_type<uchar4>(v.x), b1 = as_type<uchar4>(v.y);
    const uchar4 b2 = as_type<uchar4>(v.z), b3 = as_type<uchar4>(v.w);
    d[0] = bfloat4(float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc);
    d[1] = bfloat4(float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc);
    d[2] = bfloat4(float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc);
    d[3] = bfloat4(float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc);
    d[4] = bfloat4(float4(half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y])) * sc);
    d[5] = bfloat4(float4(half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w])) * sc);
    d[6] = bfloat4(float4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y])) * sc);
    d[7] = bfloat4(float4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w])) * sc);
}

// ============================================================================
// 1A. Bank-Free 8.5 KiB Zero-smX 4-SG BM=64 BN=32 BK=128 Q8_0 NAX Draft lm_head
//     Grid = (ceil(N/32), ceil(B/64), 1), TG = (128 = 4 SGs)
// ============================================================================
struct Q8LmHeadR9Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
};

// ============================================================================
// 1B. Bank-Free 8.5 KiB Zero-smX 4-SG BM=128 BN=32 BK=128 Q8_0 NAX Draft lm_head
//     Reads the 875 MB Q8_0 draft lm_head ONCE for ALL B_draft <= 128 (c16/c32/c64)!
//     Grid = (ceil(N/32), ceil(B/128), 1), TG = (128 = 4 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q8_0_lmhead_nax_bm128_r9(
    device const bfloat* A        [[buffer(0)]], // [B, K] BF16
    device const char* W          [[buffer(1)]], // [N, K] int8
    device const bfloat* S        [[buffer(2)]], // [N, K/32] BF16
    device float* Y               [[buffer(3)]], // [B, N] F32
    constant Q8LmHeadR9Params& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    const uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.B) return;
    const int mc = (int)min(128u, p.B - m0);

    constexpr uint LDS = 136u;
    threadgroup bfloat Ws[32 * LDS]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 32 * int(sg);
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r9_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * p.K + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * p.K + home.x;

    const uint rn = tid >> 2u;
    const uint ch = tid & 3u;
    const uint gn = n0 + rn;
    const bool valid_n = (gn < p.N);
    const uint gn_c = min(gn, p.N - 1u);
    device const char*   wp = W + (uint64_t)gn_c * p.K;
    device const bfloat* sp = S + (uint64_t)gn_c * (p.K >> 5u);
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rn * LDS + (ch << 5u));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        uint4 va = uint4(0u), vb = uint4(0u);
        float sc = 0.0f;
        if (valid_n) {
            const uint off = kb + (ch << 5u);
            const uint g   = (kb >> 5u) + ch;
            va = *(device const uint4*)(wp + off);
            vb = *(device const uint4*)(wp + off + 16u);
            sc = (float)sp[g];
        }
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        wdst[0] = bfloat4(float4(as_type<char4>(va.x)) * sc);
        wdst[1] = bfloat4(float4(as_type<char4>(va.y)) * sc);
        wdst[2] = bfloat4(float4(as_type<char4>(va.z)) * sc);
        wdst[3] = bfloat4(float4(as_type<char4>(va.w)) * sc);
        wdst[4] = bfloat4(float4(as_type<char4>(vb.x)) * sc);
        wdst[5] = bfloat4(float4(as_type<char4>(vb.y)) * sc);
        wdst[6] = bfloat4(float4(as_type<char4>(vb.z)) * sc);
        wdst[7] = bfloat4(float4(as_type<char4>(vb.w)) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r9_load_b_tg(pb, Ws, (int)LDS, 0, koff, home);
                    r9_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r9_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device float* rowp = Y + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                if (col0 + 3u < p.N) *(device float4*)(rowp + col0) = float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                if (col1 + 3u < p.N) *(device float4*)(rowp + col1) = float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
            }
            if (rr + 16 < live) {
                device float* rowp = Y + (uint64_t)(m0 + (uint)(tm + 16 + rr)) * p.N;
                if (col0 + 3u < p.N) *(device float4*)(rowp + col0) = float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                if (col1 + 3u < p.N) *(device float4*)(rowp + col1) = float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
            }
        }
    }
}

// ============================================================================
// 2. Bank-Free 8.5 KiB Zero-smX 4-SG BM=128 BN=32 BK=128 BF16 Target lm_head
//    with exact fused MultiMax epilogue (flags & 4u)!
//    Reads 1.65 GB lm_head ONCE for B<=128 (2x less DRAM at c32/c64!)
//    Grid = (ceil(N/32), ceil(M/128), 1), TG = (128 = 4 SGs)
// ============================================================================
struct Bf16LmHeadR9Params {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // bit2: apply_multimax
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_lmhead_m128_r9(
    device const bfloat* A        [[buffer(0)]],
    device const bfloat* W        [[buffer(1)]],
    device float* Y               [[buffer(2)]],
    device const float* mm_r      [[buffer(3)]],
    device const float* mm_t      [[buffer(4)]],
    constant Bf16LmHeadR9Params& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint uM = (uint)p.M, uN = (uint)p.N, uK = (uint)p.K;
    const uint num_n = (uN + 31u) >> 5;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= uM || n0 >= uN) return;
    const int mc = (int)min(128u, uM - m0);

    constexpr uint LDS = 136u;
    threadgroup bfloat Ws[32 * LDS]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 32 * int(sg);
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r9_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * uK + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * uK + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * uK + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * uK + home.x;

    const uint rn = tid >> 2u;
    const uint ch = tid & 3u;
    const uint gn = n0 + rn;
    const bool valid_n = (gn < uN);
    device const bfloat* w_row = W + (uint64_t)min(gn, uN - 1u) * uK + (ch << 5u);
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rn * LDS + (ch << 5u));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < uK; kb += 128u) {
        bfloat4 b0, b1, b2, b3, b4, b5, b6, b7;
        if (valid_n) {
            device const bfloat4* wp = (device const bfloat4*)(w_row + kb);
            b0 = wp[0]; b1 = wp[1]; b2 = wp[2]; b3 = wp[3];
            b4 = wp[4]; b5 = wp[5]; b6 = wp[6]; b7 = wp[7];
        } else {
            b0 = b1 = b2 = b3 = b4 = b5 = b6 = b7 = bfloat4(float4(0.0f));
        }
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        wdst[0] = b0; wdst[1] = b1; wdst[2] = b2; wdst[3] = b3;
        wdst[4] = b4; wdst[5] = b5; wdst[6] = b6; wdst[7] = b7;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r9_load_b_tg(pb, Ws, (int)LDS, 0, koff, home);
                    r9_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r9_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        const bool use_mm = (p.flags & 4u) != 0u;
        float4 mr0 = float4(0.0f), mr1 = float4(0.0f), mr2 = float4(0.0f), mr3 = float4(0.0f);
        float4 mt0 = float4(0.0f), mt1 = float4(0.0f), mt2 = float4(0.0f), mt3 = float4(0.0f);
        if (use_mm) {
            mr0 = float4(mm_r[0]); mr1 = float4(mm_r[1]); mr2 = float4(mm_r[2]); mr3 = float4(mm_r[3]);
            mt0 = float4(mm_t[0]); mt1 = float4(mm_t[1]); mt2 = float4(mm_t[2]); mt3 = float4(mm_t[3]);
        }
        auto apply_mm = [&](float4 v) -> float4 {
            if (!use_mm) return v;
            float4 d0 = max(mr0 - v, float4(0.0f));
            float4 d1 = max(v - mr1, float4(0.0f));
            float4 d2 = max(mr2 - v, float4(0.0f));
            float4 d3 = max(v - mr3, float4(0.0f));
            return v + mt0 * d0 + mt1 * d1 + mt2 * d2 * d2 + mt3 * d3 * d3;
        };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device float* rowp = Y + (uint64_t)(m0 + (uint)(tm + rr)) * uN;
                if (col0 + 3u < uN) *(device float4*)(rowp + col0) = apply_mm(float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]));
                if (col1 + 3u < uN) *(device float4*)(rowp + col1) = apply_mm(float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]));
            }
            if (rr + 16 < live) {
                device float* rowp = Y + (uint64_t)(m0 + (uint)(tm + 16 + rr)) * uN;
                if (col0 + 3u < uN) *(device float4*)(rowp + col0) = apply_mm(float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]));
                if (col1 + 3u < uN) *(device float4*)(rowp + col1) = apply_mm(float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]));
            }
        }
    }
}

// ============================================================================
// 3A. 8-SG 32-Head Lockstep L1-Shared Exact Double-Half Flash MLA (GM_BK=128)
//     Grid = (2, B, 1), TG = (256 = 8 SGs = 2 head-groups x 4 K/D splits!)
//     100% bit-exact p_hi+p_lo + attn_sink + q_pe/kpe!
// ============================================================================
struct MlaFlashR9Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    float scale;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_exact8_bk128_r9(
    device const bfloat* q_abs     [[buffer(0)]],
    device const bfloat* q_pe      [[buffer(1)]],
    device const bfloat* kv_cache  [[buffer(2)]],
    device const bfloat* kpe_cache [[buffer(3)]],
    device const float* attn_sink  [[buffer(4)]],
    device const int32_t* sel_idx  [[buffer(5)]],
    device bfloat* o_abs           [[buffer(6)]],
    constant MlaFlashR9Params& p   [[buffer(7)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr int GM_RANK = 512, GM_PE = 64, GM_HEADS = 64, GM_BK = 128;
    const uint row = group.y;
    const uint q_hg2 = group.x; // 0..1 -> 32 heads per TG!
    if (row >= p.B || q_hg2 >= 2u) return;

    threadgroup int key_at[2][GM_BK];              // 1.0 KiB
    threadgroup float red_max[2][4][16];           // 0.5 KiB
    threadgroup float red_sum[2][4][16];           // 0.5 KiB
    threadgroup half p_hi[2][GM_BK / 16][32 * 8];  // 8.0 KiB
    threadgroup half p_lo[2][GM_BK / 16][32 * 8];  // 8.0 KiB -> 18.0 KiB total

    const uint pos = p.start_pos + row;
    const bool use_sparse = (p.sparse_len > 0u);
    const int count = (int)(use_sparse ? p.sparse_len : (pos + 1u));
    const int tiles = (count + GM_BK - 1) / GM_BK;
    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * p.sparse_len) : nullptr;

    constexpr float LOG2E = 1.44269504088896341f;
    const float scale_log2 = p.scale * LOG2E;
    const uint tid = sg * 32u + lane;
    const int sg_h = (int)(sg >> 2);   // 0..1
    const int j4   = (int)(sg & 3u);   // 0..3
    const int head0 = ((int)q_hg2 * 2 + sg_h) * 16;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pm = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<half, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = { attn_sink[head0 + fm] * LOG2E, attn_sink[head0 + fm + 8] * LOG2E };
    float l_run[2] = { 1.0f, 1.0f };

    device const bfloat* qa_base = q_abs + (uint64_t)row * GM_HEADS * GM_RANK;
    device const bfloat* qr0 = qa_base + (uint64_t)(head0 + fm) * GM_RANK + fn;
    device const bfloat* qr1 = qa_base + (uint64_t)(head0 + fm + 8) * GM_RANK + fn;
    device const bfloat* qp_base = q_pe + (uint64_t)row * GM_HEADS * GM_PE;
    device const bfloat* qp0 = qp_base + (uint64_t)(head0 + fm) * GM_PE + fn;
    device const bfloat* qp1 = qp_base + (uint64_t)(head0 + fm + 8) * GM_PE + fn;

    const auto stage = [&](int t, int b) {
        if (tid < (uint)GM_BK) {
            const int at = t * GM_BK + (int)tid;
            int k = -1;
            if (at < count) {
                k = use_sparse ? (int)list[at] : at;
                if (k < 0 || k > (int)pos) k = -1;
            }
            key_at[b][tid] = k;
        }
    };

    if (tiles > 0) stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(GM_BK, count - t * GM_BK);

        auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            int64_t ks[2][2];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i)
                    ks[tn][i] = (int64_t)max(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8], 0);
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_RANK; kk += 16) {
                const bfloat4 q0v = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 q1v = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = q0v[j]; qa[4 + j] = q1v[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kv_cache + ks[tn][i] * GM_RANK + fn + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
            #pragma clang loop unroll(full)
            for (short kk = 0; kk < GM_PE; kk += 16) {
                const bfloat4 q0v = *(device const bfloat4*)(qp0 + kk);
                const bfloat4 q1v = *(device const bfloat4*)(qp1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = q0v[j]; qa[4 + j] = q1v[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kp4 = *(device const bfloat4*)(kpe_cache + ks[tn][i] * GM_PE + fn + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kp4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = key_at[buf][j4 * 32 + tn * 16 + fn + j] >= 0 && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[sg_h][j4][fm] = pmx[0];
            red_max[sg_h][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[sg_h][0][r], red_max[sg_h][1][r]), max(red_max[sg_h][2][r], red_max[sg_h][3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h, lo;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    const half hi = half(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = half(e - float(hi));
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[sg_h][step][lane * 8]) = h;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_lo[sg_h][step][lane * 8]) = lo;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[sg_h][j4][fm] = rs[0];
            red_sum[sg_h][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[sg_h][0][r] + red_sum[sg_h][1][r]) + red_sum[sg_h][2][r]) + red_sum[sg_h][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[sg_h][step][lane * 8]);
            const vec<half, 8> lo = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_lo[sg_h][step][lane * 8]);
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) { pa[e] = h[e]; pm[e] = lo[e]; }
            const int64_t k0 = (int64_t)max(key_at[buf][step * 16 + fm], 0);
            const int64_t k1 = (int64_t)max(key_at[buf][step * 16 + fm + 8], 0);
            device const bfloat* p0 = kv_cache + k0 * GM_RANK;
            device const bfloat* p1 = kv_cache + k1 * GM_RANK;

            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const int at = j4 * 128 + np * 32 + tn * 16 + fn;
                    const bfloat4 a4 = *(device const bfloat4*)(p0 + at);
                    const bfloat4 b4 = *(device const bfloat4*)(p1 + at);
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = a4[j];
                        pb[tn * 8 + 4 + j] = b4[j];
                    }
                }
                if (np == 0)      { pv_op.run(pa, pb, o0); pv_op.run(pm, pb, o0); }
                else if (np == 1) { pv_op.run(pa, pb, o1); pv_op.run(pm, pb, o1); }
                else if (np == 2) { pv_op.run(pa, pb, o2); pv_op.run(pm, pb, o2); }
                else              { pv_op.run(pa, pb, o3); pv_op.run(pm, pb, o3); }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        device bfloat* o = o_abs + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_RANK + j4 * 128 + fn;
        const float inv_l = 1.0f / l_run[i];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                o[tn * 16 + j]      = (bfloat)(o0[e] * inv_l);
                o[32 + tn * 16 + j] = (bfloat)(o1[e] * inv_l);
                o[64 + tn * 16 + j] = (bfloat)(o2[e] * inv_l);
                o[96 + tn * 16 + j] = (bfloat)(o3[e] * inv_l);
            }
    }
}
// ============================================================================
// 3C. 8-SG 32-Head Lockstep L1-Shared Exact Double-Half Flash HCA (GM_BK=128 & 64)
//     Grid = (2, B, 1), TG = (256 = 8 SGs), exact p_hi+p_lo + attn_sink + invRoPE!
// ============================================================================
struct HcaFlashR9Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t window_size;
    uint32_t compress_ratio;
    float scale;
    float rope_base;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void hca_sdpa_exact8_bk128_r9(
    device const bfloat* Q         [[buffer(0)]],
    device const bfloat* local_kv  [[buffer(1)]],
    device const bfloat* pooled_kv [[buffer(2)]],
    device const float* attn_sink  [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant HcaFlashR9Params& p   [[buffer(5)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr int GM_D = 512, GM_HEADS = 64, GM_BK = 128;
    constexpr int INVALID_KEY = 0x7FFFFFFF;
    const uint row = group.y;
    const uint q_hg2 = group.x;
    if (row >= p.B || q_hg2 >= 2u) return;

    threadgroup int key_at[2][GM_BK];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup half p_hi[2][GM_BK / 16][32 * 8];
    threadgroup half p_lo[2][GM_BK / 16][32 * 8];

    const uint pos = p.start_pos + row;
    const uint loc_start = (pos + 1u > p.window_size) ? (pos + 1u - p.window_size) : 0u;
    const uint loc_len = pos + 1u - loc_start;
    const uint pool_len = (pos + 1u) / p.compress_ratio;
    const int count = (int)(loc_len + pool_len);
    const int tiles = (count + GM_BK - 1) / GM_BK;

    constexpr float LOG2E = 1.44269504088896341f;
    const float scale_log2 = p.scale * LOG2E;
    const uint tid = sg * 32u + lane;
    const int sg_h = (int)(sg >> 2);
    const int j4   = (int)(sg & 3u);
    const int head0 = ((int)q_hg2 * 2 + sg_h) * 16;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pm = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<half, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = { attn_sink[head0 + fm] * LOG2E, attn_sink[head0 + fm + 8] * LOG2E };
    float l_run[2] = { 1.0f, 1.0f };

    device const bfloat* q_base = Q + (uint64_t)row * GM_HEADS * GM_D;
    device const bfloat* qr0 = q_base + (uint64_t)(head0 + fm) * GM_D + fn;
    device const bfloat* qr1 = q_base + (uint64_t)(head0 + fm + 8) * GM_D + fn;

    const auto stage = [&](int t, int b) {
        if (tid < (uint)GM_BK) {
            const uint at = (uint)(t * GM_BK) + tid;
            int k = INVALID_KEY;
            if (at < loc_len)          k = (int)(loc_start + at);
            else if (at < (uint)count) k = -(int)(at - loc_len) - 1;
            key_at[b][tid] = k;
        }
    };
    const auto kv_row_ptr = [&](int k) -> device const bfloat* {
        if (k == INVALID_KEY) return local_kv;
        if (k < 0) return pooled_kv + (uint64_t)(-k - 1) * GM_D;
        return local_kv + (uint64_t)k * GM_D;
    };

    if (tiles > 0) stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(GM_BK, count - t * GM_BK);

        auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            device const bfloat* kp[2][2];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i)
                    kp[tn][i] = kv_row_ptr(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8]) + fn;
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_D; kk += 16) {
                const bfloat4 q0v = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 q1v = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = q0v[j]; qa[4 + j] = q1v[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kp[tn][i] + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = (key_at[buf][j4 * 32 + tn * 16 + fn + j] != INVALID_KEY) && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[sg_h][j4][fm] = pmx[0];
            red_max[sg_h][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[sg_h][0][r], red_max[sg_h][1][r]), max(red_max[sg_h][2][r], red_max[sg_h][3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h, lo;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    const half hi = half(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = half(e - float(hi));
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[sg_h][step][lane * 8]) = h;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_lo[sg_h][step][lane * 8]) = lo;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[sg_h][j4][fm] = rs[0];
            red_sum[sg_h][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[sg_h][0][r] + red_sum[sg_h][1][r]) + red_sum[sg_h][2][r]) + red_sum[sg_h][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[sg_h][step][lane * 8]);
            const vec<half, 8> lo = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_lo[sg_h][step][lane * 8]);
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) { pa[e] = h[e]; pm[e] = lo[e]; }
            device const bfloat* p0 = kv_row_ptr(key_at[buf][step * 16 + fm]);
            device const bfloat* p1 = kv_row_ptr(key_at[buf][step * 16 + fm + 8]);

            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const int at = j4 * 128 + np * 32 + tn * 16 + fn;
                    const bfloat4 a4 = *(device const bfloat4*)(p0 + at);
                    const bfloat4 b4 = *(device const bfloat4*)(p1 + at);
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = a4[j];
                        pb[tn * 8 + 4 + j] = b4[j];
                    }
                }
                if (np == 0)      { pv_op.run(pa, pb, o0); pv_op.run(pm, pb, o0); }
                else if (np == 1) { pv_op.run(pa, pb, o1); pv_op.run(pm, pb, o1); }
                else if (np == 2) { pv_op.run(pa, pb, o2); pv_op.run(pm, pb, o2); }
                else              { pv_op.run(pa, pb, o3); pv_op.run(pm, pb, o3); }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        device bfloat* o = out + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_D + j4 * 128 + fn;
        const float inv_l = 1.0f / l_run[i];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                o[tn * 16 + j]      = (bfloat)(o0[e] * inv_l);
                o[32 + tn * 16 + j] = (bfloat)(o1[e] * inv_l);
            }
            if (j4 < 3) {
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    o[64 + tn * 16 + j] = (bfloat)(o2[e] * inv_l);
                    o[96 + tn * 16 + j] = (bfloat)(o3[e] * inv_l);
                }
            } else {
                for (short j = 0; j < 4; j += 2) {
                    const short e0 = tn * 8 + i * 4 + j;
                    const short e1 = e0 + 1;
                    uint d2 = 448u + (uint)(tn * 16 + fn + j);
                    float v2a = (float)(bfloat)(o2[e0] * inv_l);
                    float v2b = (float)(bfloat)(o2[e1] * inv_l);
                    r9_apply_hca_invrope_pair(v2a, v2b, (d2 - 448u) >> 1, (float)pos, p.rope_base);
                    o[64 + tn * 16 + j]     = (bfloat)v2a;
                    o[64 + tn * 16 + j + 1] = (bfloat)v2b;

                    uint d3 = 480u + (uint)(tn * 16 + fn + j);
                    float v3a = (float)(bfloat)(o3[e0] * inv_l);
                    float v3b = (float)(bfloat)(o3[e1] * inv_l);
                    r9_apply_hca_invrope_pair(v3a, v3b, (d3 - 448u) >> 1, (float)pos, p.rope_base);
                    o[96 + tn * 16 + j]     = (bfloat)v3a;
                    o[96 + tn * 16 + j + 1] = (bfloat)v3b;
                }
            }
        }
    }
}

// ============================================================================
// 4. Batched Multi-Slot Gather mHC Head Contraction (mhc_head_gather_r9)
//    Collapses B_slots (up to 64) serial pso_mhc_head_ dispatches in prefill_batch_cold into 1!
//    Grid = (B_slots, 1, 1), TG = (256)
// ============================================================================
struct MhcHeadGatherR9Params {
    uint32_t B_slots;
    uint32_t H;
    float eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mhc_head_gather_r9(
    device const bfloat* x_hc_all   [[buffer(0)]], // [B_tot, 4, H]
    device const uint32_t* row_idx  [[buffer(1)]], // [B_slots] last-token row index per slot
    device const float* fn          [[buffer(2)]], // [4, 4*H]
    device const float* scale       [[buffer(3)]], // [1]
    device const float* base        [[buffer(4)]], // [4]
    device const bfloat* norm_w     [[buffer(5)]], // [H]
    device float* out_f32           [[buffer(6)]], // [B_slots, H] F32 (exact bf16-rounded values)
    constant MhcHeadGatherR9Params& p [[buffer(7)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B_slots) return;
    const uint row = row_idx[tgid];
    const uint flat_dim = p.H * 4u;
    const uint flat_dim4 = flat_dim >> 2;
    device const bfloat4* xf = (device const bfloat4*)(x_hc_all + (uint64_t)row * flat_dim);
    threadgroup float sbuf[8];
    threadgroup float pre_s[4];

    float ss = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    device const float4* f0 = (device const float4*)(fn + 0ull * flat_dim);
    device const float4* f1 = (device const float4*)(fn + 1ull * flat_dim);
    device const float4* f2 = (device const float4*)(fn + 2ull * flat_dim);
    device const float4* f3 = (device const float4*)(fn + 3ull * flat_dim);
    for (uint i = tid; i < flat_dim4; i += 256u) {
        float4 v = float4(xf[i]);
        ss += dot(v, v);
        d0 += dot(v, f0[i]);
        d1 += dot(v, f1[i]);
        d2 += dot(v, f2[i]);
        d3 += dot(v, f3[i]);
    }
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv_flat = rsqrt(ss / (float)flat_dim + p.eps);
    d0 = block_sum<256>(d0, sbuf, lane, sg);
    d1 = block_sum<256>(d1, sbuf, lane, sg);
    d2 = block_sum<256>(d2, sbuf, lane, sg);
    d3 = block_sum<256>(d3, sbuf, lane, sg);

    if (tid == 0u) {
        float sc = scale[0];
        pre_s[0] = sigmoid_f32((d0 * inv_flat) * sc + base[0]) + p.eps;
        pre_s[1] = sigmoid_f32((d1 * inv_flat) * sc + base[1]) + p.eps;
        pre_s[2] = sigmoid_f32((d2 * inv_flat) * sc + base[2]) + p.eps;
        pre_s[3] = sigmoid_f32((d3 * inv_flat) * sc + base[3]) + p.eps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p0 = pre_s[0], p1 = pre_s[1], p2 = pre_s[2], p3 = pre_s[3];
    device const bfloat* xb = x_hc_all + (uint64_t)row * flat_dim;
    device const bfloat4* x0 = (device const bfloat4*)(xb + 0u * p.H);
    device const bfloat4* x1 = (device const bfloat4*)(xb + 1u * p.H);
    device const bfloat4* x2 = (device const bfloat4*)(xb + 2u * p.H);
    device const bfloat4* x3 = (device const bfloat4*)(xb + 3u * p.H);
    device float4* out4 = (device float4*)(out_f32 + (uint64_t)tgid * p.H);
    uint H4 = p.H >> 2;

    float ss_h = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 res = p0 * float4(x0[i]) + p1 * float4(x1[i]) + p2 * float4(x2[i]) + p3 * float4(x3[i]);
        float4 bf = float4(bfloat4(res));
        out4[i] = bf;
        ss_h += dot(bf, bf);
    }
    ss_h = block_sum<256>(ss_h, sbuf, lane, sg);
    float inv_h = rsqrt(ss_h / (float)p.H + p.eps);
    device const bfloat4* nw4 = (device const bfloat4*)norm_w;
    for (uint i = tid; i < H4; i += 256u) {
        float4 y = out4[i] * inv_h * float4(nw4[i]);
        out4[i] = float4(bfloat4(y));
    }
}

// ============================================================================
// 5. 3D Ragged Exact Double-Half Flash HCA & MLA for Multi-Slot Cold Burst Prefill
//    Collapses 64x43 = 2,752 serial SDPA dispatches during c64 cold burst into 43!
//    Grid = (4, max_kb, n_slots), TG = (128 = 4 SGs, 9.5 KiB -> 3 TGs/core!)
// ============================================================================
struct HcaRagDescR9 {
    device bfloat* local_kv;
    device bfloat* pooled_kv;
    device float*  comp_kv;
    device float*  comp_gate;
    uint32_t row_off;
    uint32_t row_len;
    uint32_t start_pos;
    uint32_t pad;
};

struct HcaRagParamsR9 {
    uint32_t n_slots;
    uint32_t has_comp;
    uint32_t comp_ring;
    uint32_t window_size;
    uint32_t compress_ratio;
    float    eps;
    float    rope_base;
    float    scale;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void hca_sdpa_exact4_rag_r9(
    device const bfloat* Q           [[buffer(0)]],
    device const float* attn_sink    [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    device const HcaRagDescR9* descs [[buffer(3)]],
    constant HcaRagParamsR9& p       [[buffer(4)]],
    uint3 group                      [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    constexpr int GM_D = 512, GM_HEADS = 64, GM_BK = 128;
    constexpr int INVALID_KEY = 0x7FFFFFFF;
    const uint s_idx = group.z;
    const uint local_row = group.y;
    const uint q_hg = group.x;
    if (s_idx >= p.n_slots || q_hg >= 4u) return;
    const HcaRagDescR9 d = descs[s_idx];
    if (local_row >= d.row_len) return;
    const uint row = d.row_off + local_row;

    device const bfloat* local_kv  = d.local_kv;
    device const bfloat* pooled_kv = d.pooled_kv;

    threadgroup int key_at[2][GM_BK];
    threadgroup float red_max[4][16];
    threadgroup float red_sum[4][16];
    threadgroup half p_hi[GM_BK / 16][32 * 8];
    threadgroup half p_lo[GM_BK / 16][32 * 8];

    const uint pos = d.start_pos + local_row;
    const uint loc_start = (pos + 1u > p.window_size) ? (pos + 1u - p.window_size) : 0u;
    const uint loc_len = pos + 1u - loc_start;
    const uint pool_len = (pos + 1u) / p.compress_ratio;
    const int count = (int)(loc_len + pool_len);
    const int tiles = (count + GM_BK - 1) / GM_BK;

    constexpr float LOG2E = 1.44269504088896341f;
    const float scale_log2 = p.scale * LOG2E;
    const uint tid = sg * 32u + lane;
    const int j4 = (int)sg;
    const int head0 = (int)q_hg * 16;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pm = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<half, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = { attn_sink[head0 + fm] * LOG2E, attn_sink[head0 + fm + 8] * LOG2E };
    float l_run[2] = { 1.0f, 1.0f };

    device const bfloat* q_base = Q + (uint64_t)row * GM_HEADS * GM_D;
    device const bfloat* qr0 = q_base + (uint64_t)(head0 + fm) * GM_D + fn;
    device const bfloat* qr1 = q_base + (uint64_t)(head0 + fm + 8) * GM_D + fn;

    const auto stage = [&](int t, int b) {
        const uint at = (uint)(t * GM_BK) + tid;
        int k = INVALID_KEY;
        if (at < loc_len)          k = (int)(loc_start + at);
        else if (at < (uint)count) k = -(int)(at - loc_len) - 1;
        key_at[b][tid] = k;
    };
    const auto kv_row_ptr = [&](int k) -> device const bfloat* {
        if (k == INVALID_KEY) return local_kv;
        if (k < 0) return pooled_kv + (uint64_t)(-k - 1) * GM_D;
        return local_kv + (uint64_t)k * GM_D;
    };

    if (tiles > 0) stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(GM_BK, count - t * GM_BK);

        auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            device const bfloat* kp[2][2];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i)
                    kp[tn][i] = kv_row_ptr(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8]) + fn;
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_D; kk += 16) {
                const bfloat4 q0v = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 q1v = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = q0v[j]; qa[4 + j] = q1v[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kp[tn][i] + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = (key_at[buf][j4 * 32 + tn * 16 + fn + j] != INVALID_KEY) && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) { red_max[j4][fm] = pmx[0]; red_max[j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[0][r], red_max[1][r]), max(red_max[2][r], red_max[3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h, lo;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    const half hi = half(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = half(e - float(hi));
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[step][lane * 8]) = h;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_lo[step][lane * 8]) = lo;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[j4][fm] = rs[0]; red_sum[j4][fm + 8] = rs[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[0][r] + red_sum[1][r]) + red_sum[2][r]) + red_sum[3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[step][lane * 8]);
            const vec<half, 8> lo = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_lo[step][lane * 8]);
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) { pa[e] = h[e]; pm[e] = lo[e]; }
            device const bfloat* p0 = kv_row_ptr(key_at[buf][step * 16 + fm]);
            device const bfloat* p1 = kv_row_ptr(key_at[buf][step * 16 + fm + 8]);
            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const int at = j4 * 128 + np * 32 + tn * 16 + fn;
                    const bfloat4 a4 = *(device const bfloat4*)(p0 + at);
                    const bfloat4 b4 = *(device const bfloat4*)(p1 + at);
                    for (short j = 0; j < 4; ++j) { pb[tn * 8 + j] = a4[j]; pb[tn * 8 + 4 + j] = b4[j]; }
                }
                if (np == 0)      { pv_op.run(pa, pb, o0); pv_op.run(pm, pb, o0); }
                else if (np == 1) { pv_op.run(pa, pb, o1); pv_op.run(pm, pb, o1); }
                else if (np == 2) { pv_op.run(pa, pb, o2); pv_op.run(pm, pb, o2); }
                else              { pv_op.run(pa, pb, o3); pv_op.run(pm, pb, o3); }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        device bfloat* o = out + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_D + j4 * 128 + fn;
        const float inv_l = 1.0f / l_run[i];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                o[tn * 16 + j]      = (bfloat)(o0[e] * inv_l);
                o[32 + tn * 16 + j] = (bfloat)(o1[e] * inv_l);
            }
            if (j4 < 3) {
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    o[64 + tn * 16 + j] = (bfloat)(o2[e] * inv_l);
                    o[96 + tn * 16 + j] = (bfloat)(o3[e] * inv_l);
                }
            } else {
                for (short j = 0; j < 4; j += 2) {
                    const short e0 = tn * 8 + i * 4 + j;
                    const short e1 = e0 + 1;
                    uint d2 = 448u + (uint)(tn * 16 + fn + j);
                    float v2a = (float)(bfloat)(o2[e0] * inv_l);
                    float v2b = (float)(bfloat)(o2[e1] * inv_l);
                    r9_apply_hca_invrope_pair(v2a, v2b, (d2 - 448u) >> 1, (float)pos, p.rope_base);
                    o[64 + tn * 16 + j]     = (bfloat)v2a;
                    o[64 + tn * 16 + j + 1] = (bfloat)v2b;

                    uint d3 = 480u + (uint)(tn * 16 + fn + j);
                    float v3a = (float)(bfloat)(o3[e0] * inv_l);
                    float v3b = (float)(bfloat)(o3[e1] * inv_l);
                    r9_apply_hca_invrope_pair(v3a, v3b, (d3 - 448u) >> 1, (float)pos, p.rope_base);
                    o[96 + tn * 16 + j]     = (bfloat)v3a;
                    o[96 + tn * 16 + j + 1] = (bfloat)v3b;
                }
            }
        }
    }
}

struct MlaRagDescR9 {
    device bfloat* kv_cache;
    device bfloat* kpe_cache;
    device bfloat* idx_k_cache;
    uint32_t row_off;
    uint32_t row_len;
    uint32_t start_pos;
    uint32_t sparse_len;
};

struct MlaRagParamsR9 {
    uint32_t n_slots;
    uint32_t sparse_thresh;
    float    eps;
    float    rope_base;
    float    scale;
    uint32_t pad;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void mla_sdpa_exact4_rag_r9(
    device const bfloat* q_abs       [[buffer(0)]],
    device const bfloat* q_pe        [[buffer(1)]],
    device const float* attn_sink    [[buffer(2)]],
    device const int32_t* sel_idx    [[buffer(3)]],
    device bfloat* o_abs             [[buffer(4)]],
    device const MlaRagDescR9* descs [[buffer(5)]],
    constant MlaRagParamsR9& p       [[buffer(6)]],
    uint3 group                      [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    constexpr int GM_RANK = 512, GM_PE = 64, GM_HEADS = 64, GM_BK = 128;
    const uint s_idx = group.z;
    const uint local_row = group.y;
    const uint q_hg = group.x;
    if (s_idx >= p.n_slots || q_hg >= 4u) return;
    const MlaRagDescR9 d = descs[s_idx];
    if (local_row >= d.row_len) return;
    const uint row = d.row_off + local_row;

    device const bfloat* kv_cache  = d.kv_cache;
    device const bfloat* kpe_cache = d.kpe_cache;

    threadgroup int key_at[2][GM_BK];
    threadgroup float red_max[4][16];
    threadgroup float red_sum[4][16];
    threadgroup half p_hi[GM_BK / 16][32 * 8];
    threadgroup half p_lo[GM_BK / 16][32 * 8];

    const uint pos = d.start_pos + local_row;
    const bool use_sparse = (d.sparse_len > 0u);
    const int count = (int)(use_sparse ? d.sparse_len : (pos + 1u));
    const int tiles = (count + GM_BK - 1) / GM_BK;
    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * d.sparse_len) : nullptr;

    constexpr float LOG2E = 1.44269504088896341f;
    const float scale_log2 = p.scale * LOG2E;
    const uint tid = sg * 32u + lane;
    const int j4 = (int)sg;
    const int head0 = (int)q_hg * 16;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pm = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<half, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = { attn_sink[head0 + fm] * LOG2E, attn_sink[head0 + fm + 8] * LOG2E };
    float l_run[2] = { 1.0f, 1.0f };

    device const bfloat* qa_base = q_abs + (uint64_t)row * GM_HEADS * GM_RANK;
    device const bfloat* qr0 = qa_base + (uint64_t)(head0 + fm) * GM_RANK + fn;
    device const bfloat* qr1 = qa_base + (uint64_t)(head0 + fm + 8) * GM_RANK + fn;
    device const bfloat* qp_base = q_pe + (uint64_t)row * GM_HEADS * GM_PE;
    device const bfloat* qp0 = qp_base + (uint64_t)(head0 + fm) * GM_PE + fn;
    device const bfloat* qp1 = qp_base + (uint64_t)(head0 + fm + 8) * GM_PE + fn;

    const auto stage = [&](int t, int b) {
        const int at = t * GM_BK + (int)tid;
        int k = -1;
        if (at < count) {
            k = use_sparse ? (int)list[at] : at;
            if (k < 0 || k > (int)pos) k = -1;
        }
        key_at[b][tid] = k;
    };

    if (tiles > 0) stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(GM_BK, count - t * GM_BK);

        auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            int64_t ks[2][2];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i)
                    ks[tn][i] = (int64_t)max(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8], 0);
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_RANK; kk += 16) {
                const bfloat4 q0v = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 q1v = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = q0v[j]; qa[4 + j] = q1v[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kv_cache + ks[tn][i] * GM_RANK + fn + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
            #pragma clang loop unroll(full)
            for (short kk = 0; kk < GM_PE; kk += 16) {
                const bfloat4 q0v = *(device const bfloat4*)(qp0 + kk);
                const bfloat4 q1v = *(device const bfloat4*)(qp1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = q0v[j]; qa[4 + j] = q1v[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kp4 = *(device const bfloat4*)(kpe_cache + ks[tn][i] * GM_PE + fn + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kp4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = key_at[buf][j4 * 32 + tn * 16 + fn + j] >= 0 && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) { red_max[j4][fm] = pmx[0]; red_max[j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[0][r], red_max[1][r]), max(red_max[2][r], red_max[3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h, lo;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    const half hi = half(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = half(e - float(hi));
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[step][lane * 8]) = h;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_lo[step][lane * 8]) = lo;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[j4][fm] = rs[0]; red_sum[j4][fm + 8] = rs[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[0][r] + red_sum[1][r]) + red_sum[2][r]) + red_sum[3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[step][lane * 8]);
            const vec<half, 8> lo = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_lo[step][lane * 8]);
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) { pa[e] = h[e]; pm[e] = lo[e]; }
            const int64_t k0 = (int64_t)max(key_at[buf][step * 16 + fm], 0);
            const int64_t k1 = (int64_t)max(key_at[buf][step * 16 + fm + 8], 0);
            device const bfloat* p0 = kv_cache + k0 * GM_RANK;
            device const bfloat* p1 = kv_cache + k1 * GM_RANK;
            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const int at = j4 * 128 + np * 32 + tn * 16 + fn;
                    const bfloat4 a4 = *(device const bfloat4*)(p0 + at);
                    const bfloat4 b4 = *(device const bfloat4*)(p1 + at);
                    for (short j = 0; j < 4; ++j) { pb[tn * 8 + j] = a4[j]; pb[tn * 8 + 4 + j] = b4[j]; }
                }
                if (np == 0)      { pv_op.run(pa, pb, o0); pv_op.run(pm, pb, o0); }
                else if (np == 1) { pv_op.run(pa, pb, o1); pv_op.run(pm, pb, o1); }
                else if (np == 2) { pv_op.run(pa, pb, o2); pv_op.run(pm, pb, o2); }
                else              { pv_op.run(pa, pb, o3); pv_op.run(pm, pb, o3); }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        device bfloat* o = o_abs + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_RANK + j4 * 128 + fn;
        const float inv_l = 1.0f / l_run[i];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                o[tn * 16 + j]      = (bfloat)(o0[e] * inv_l);
                o[32 + tn * 16 + j] = (bfloat)(o1[e] * inv_l);
                o[64 + tn * 16 + j] = (bfloat)(o2[e] * inv_l);
                o[96 + tn * 16 + j] = (bfloat)(o3[e] * inv_l);
            }
    }
}

// ============================================================================
// 5. Move 37 Wave 2A: 8.5 KiB 3-TG/core Prefetch-Hoisted BM=16 MXFP4 MoE NAX
//    - Replaces 17.0 KiB double-buffered Ws[2][64*68] (1 TG/core = 2 SGs/core!)
//      with 8.5 KiB prefetch-hoisted Ws[64*68] (3 TGs/core = 6 SGs/core = 3x occupancy!)
//    - Identical indirect grids: GU=(64, n_hi, 1), DN=(32, n_hi, 1), TG=(64 = 2 SGs)
// ============================================================================
struct MoeNax16R9Params {
    uint32_t top_k;
    uint32_t N;
    uint32_t K;
    uint32_t hi_tile_off;
};

[[max_total_threads_per_threadgroup(64)]]
kernel void moe_mxfp4_nax16_8k_r9_gu(
    device const bfloat* latent     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]],
    constant MoeNax16R9Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r9_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(16u, end - m0);
    const uint n0     = n_tile * 32u;

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3 TGs/core (3x occupancy on M5 Ultra!)

    const uint tid = sg * 32u + lane;
    const int tn   = int(sg) * 32;
    const short2 home = r9_frag_home(lane);

    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    const uint tok0  = (uint)(((uint64_t)slot0 * 0xCCCCCCCDull) >> 35);
    const uint tok1  = (uint)(((uint64_t)slot1 * 0xCCCCCCCDull) >> 35);
    device const bfloat* x0_base = latent + (uint64_t)tok0 * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = latent + (uint64_t)tok1 * p.K + (uint64_t)home.x;

    const uint rw    = tid;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
    const uint64_t wrow = (uint64_t)e * p.N + n0 + n_loc;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = (is_up ? w3 : w1) + wrow * kb_stride;
    device const uchar* sbase = (is_up ? s3 : s1) + wrow * kg_stride;
    threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws + rw * 68u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const uint4 v0 = *(device const uint4*)(wbase + (kb >> 1));
        const uint4 v1 = *(device const uint4*)(wbase + (kb >> 1) + 16u);
        const float sc0 = ue8m0_to_float(sbase[kb >> 5]);
        const float sc1 = ue8m0_to_float(sbase[(kb >> 5) + 1u]);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r9_dequant_mxfp4_32_bf4(v0, sc0, wd);
        r9_dequant_mxfp4_32_bf4(v1, sc1, wd + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r9_load_b_tg(pb, Ws, 68, tn, koff, home);
            r9_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }
    }

    const uint col_base = n0 + sg * 16u + (uint)home.x;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int rr = (int)home.y + i * 8;
        if (rr < mc) {
            bfloat4 o4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const float gv = (float)(bfloat)c_acc[i * 4 + j];
                const float uv = (float)(bfloat)c_acc[8 + i * 4 + j];
                o4[j] = (bfloat)situ_f32(uv, gv);
            }
            const uint dst_s = (i == 0) ? slot0 : slot1;
            *(device bfloat4*)(mid + (uint64_t)dst_s * p.N + col_base) = o4;
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void moe_mxfp4_nax16_8k_r9_dn(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* exp_out          [[buffer(6)]],
    constant MoeNax16R9Params& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r9_stripe_bijection(tgid.x, 32u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(16u, end - m0);
    const uint h0     = n_tile * 64u;

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tn   = int(sg) * 32;
    const short2 home = r9_frag_home(lane);

    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    device const bfloat* x0_base = mid + (uint64_t)slot0 * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = mid + (uint64_t)slot1 * p.K + (uint64_t)home.x;

    const uint rw = tid;
    const uint64_t wrow = (uint64_t)e * p.N + h0 + rw;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = w2 + wrow * kb_stride;
    device const uchar* sbase = s2 + wrow * kg_stride;
    threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws + rw * 68u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const uint4 v0 = *(device const uint4*)(wbase + (kb >> 1));
        const uint4 v1 = *(device const uint4*)(wbase + (kb >> 1) + 16u);
        const float sc0 = ue8m0_to_float(sbase[kb >> 5]);
        const float sc1 = ue8m0_to_float(sbase[(kb >> 5) + 1u]);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r9_dequant_mxfp4_32_bf4(v0, sc0, wd);
        r9_dequant_mxfp4_32_bf4(v1, sc1, wd + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r9_load_b_tg(pb, Ws, 68, tn, koff, home);
            r9_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }
    }

    const uint col0 = h0 + (uint)tn + (uint)home.x;
    const uint col1 = col0 + 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int rr = (int)home.y + i * 8;
        if (rr < mc) {
            const uint dst_s = (i == 0) ? slot0 : slot1;
            device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
            *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c_acc[i*4+0], (bfloat)c_acc[i*4+1], (bfloat)c_acc[i*4+2], (bfloat)c_acc[i*4+3]);
            *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c_acc[8+i*4+0], (bfloat)c_acc[8+i*4+1], (bfloat)c_acc[8+i*4+2], (bfloat)c_acc[8+i*4+3]);
        }
    }
}

// ============================================================================
// 6. Move 37 Wave 2B: 8.5 KiB 3-TG/core 4-SG BM=128 BN=32 BK=128 FP8 Dense NAX
//    - Eliminates 2x-3x redundant weight reads + Split-K reduce barriers at B=65..192!
//    - Grid = (ceil(N/32), ceil(B/128), 1), TG = (128 = 4 SGs)
// ============================================================================
struct Fp8SegR9Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;
    uint32_t groups;
    uint32_t flags;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_fp8_seg128_4sg_r9(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const float* S         [[buffer(2)]],
    device const bfloat* aux      [[buffer(3)]],
    device bfloat* Y              [[buffer(4)]],
    constant Fp8SegR9Params& p    [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = r9_stripe_bijection(tgid.x, num_n) * 32u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.B || n0 >= p.N) return;
    const int mc = (int)min(128u, p.B - m0);

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane; // 0..127
    const int tm   = 32 * int(sg);    // 0, 32, 64, 96
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r9_frag_home(lane);

    const uint x_stride = p.groups * p.K;
    const uint x_off = (p.groups > 1u) ? ((n0 / (p.N / p.groups)) * p.K) : 0u;
    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * x_stride + x_off + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * x_stride + x_off + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * x_stride + x_off + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * x_stride + x_off + home.x;

    const uint rw = tid >> 2;  // 0..31
    const uint ch = tid & 3u;  // 0..3 (32 FP8 bytes/thread)
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    const uint n_blk = n0 >> 7;
    device const uchar* w_row = W + (uint64_t)row_g * p.K + ch * 32u;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        float sc = 0.0f;
        uint4 v0 = uint4(0u), v1 = uint4(0u);
        if (valid_w) {
            sc = s_row[kb >> 7];
            v0 = *(device const uint4*)(w_row + kb);
            v1 = *(device const uint4*)(w_row + kb + 16u);
        }
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            wdst[0] = bfloat4(r9_fp8_lut4(v0.x) * sc);
            wdst[1] = bfloat4(r9_fp8_lut4(v0.y) * sc);
            wdst[2] = bfloat4(r9_fp8_lut4(v0.z) * sc);
            wdst[3] = bfloat4(r9_fp8_lut4(v0.w) * sc);
            wdst[4] = bfloat4(r9_fp8_lut4(v1.x) * sc);
            wdst[5] = bfloat4(r9_fp8_lut4(v1.y) * sc);
            wdst[6] = bfloat4(r9_fp8_lut4(v1.z) * sc);
            wdst[7] = bfloat4(r9_fp8_lut4(v1.w) * sc);
        } else {
            #pragma clang loop unroll(full)
            for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r9_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r9_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r9_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        const auto store_row = [&](int rr, decltype(c0_acc)& acc) {
            if (rr >= live) return;
            const uint gr = m0 + (uint)(tm + rr);
            device bfloat* yrow = Y + (uint64_t)gr * p.N;
            device const bfloat* arow = aux + (uint64_t)gr * p.N;
            if (col0 < p.N) {
                float4 o0 = float4(acc[0], acc[1], acc[2], acc[3]);
                if (p.flags & 1u) {
                    float4 g0 = float4(*(device const bfloat4*)(arow + col0));
                    o0 *= (1.0f / (1.0f + fast::exp(-g0)));
                } else if (p.flags & 2u) {
                    o0 += float4(*(device const bfloat4*)(arow + col0));
                }
                *(device bfloat4*)(yrow + col0) = bfloat4(o0);
            }
            if (col1 < p.N) {
                float4 o1 = float4(acc[8], acc[9], acc[10], acc[11]);
                if (p.flags & 1u) {
                    float4 g1 = float4(*(device const bfloat4*)(arow + col1));
                    o1 *= (1.0f / (1.0f + fast::exp(-g1)));
                } else if (p.flags & 2u) {
                    o1 += float4(*(device const bfloat4*)(arow + col1));
                }
                *(device bfloat4*)(yrow + col1) = bfloat4(o1);
            }
        };
        const auto store_row_hi = [&](int rr, decltype(c0_acc)& acc) {
            if (rr >= live) return;
            const uint gr = m0 + (uint)(tm + rr);
            device bfloat* yrow = Y + (uint64_t)gr * p.N;
            device const bfloat* arow = aux + (uint64_t)gr * p.N;
            if (col0 < p.N) {
                float4 o0 = float4(acc[4], acc[5], acc[6], acc[7]);
                if (p.flags & 1u) {
                    float4 g0 = float4(*(device const bfloat4*)(arow + col0));
                    o0 *= (1.0f / (1.0f + fast::exp(-g0)));
                } else if (p.flags & 2u) {
                    o0 += float4(*(device const bfloat4*)(arow + col0));
                }
                *(device bfloat4*)(yrow + col0) = bfloat4(o0);
            }
            if (col1 < p.N) {
                float4 o1 = float4(acc[12], acc[13], acc[14], acc[15]);
                if (p.flags & 1u) {
                    float4 g1 = float4(*(device const bfloat4*)(arow + col1));
                    o1 *= (1.0f / (1.0f + fast::exp(-g1)));
                } else if (p.flags & 2u) {
                    o1 += float4(*(device const bfloat4*)(arow + col1));
                }
                *(device bfloat4*)(yrow + col1) = bfloat4(o1);
            }
        };
        store_row(home.y, c0_acc);
        store_row_hi(home.y + 8, c0_acc);
        if (live > 16) {
            store_row(16 + home.y, c1_acc);
            store_row_hi(16 + home.y + 8, c1_acc);
        }
    }
}
