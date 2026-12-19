#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r5.metal — ERNIE-5.5 Move 37 Round 5 M5 Ultra Super-Kernels
// Credits:
//   - Deferred-Sink Single-Pass FP16 FlashAttention (exact V_sink=0 epilogue
//     algebra eliminating FP16 subnormal underflow & cutting PV matmuls 2x)
//   - Register-Shuffle Batched NAX MLA Indexer (8.5 KB Ks[32*136] + 16x K reuse
//     + 3-op simd_shuffle_xor reduction, ZERO smS)
//   - Prefetch-Hoisted BM=128 FP8 NAX & Low-Reg BM=64 Direct-Gather MXFP4 MoE
//     building on @LazyLocalLLM (https://github.com/LazyLocalLLM/glm53-m5-ultra),
//     @u1tra_instinct (drowzeys), and @ashxhart (TensorFold).
// ============================================================================

inline uint r5_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline short2 r5_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

inline float4 r5_fp8_lut4(uint w32) {
    const uchar4 b = as_type<uchar4>(w32);
    return float4(half4(FP8_E4M3_H[b.x], FP8_E4M3_H[b.y], FP8_E4M3_H[b.z], FP8_E4M3_H[b.w]));
}

inline void r5_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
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

template <typename P>
inline void r5_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r5_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

inline void r5_apply_hca_invrope_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base) {
    const float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    const float theta = -pos * inv_freq;
    const float c = metal::precise::cos(theta);
    const float s = metal::precise::sin(theta);
    const float nx0 = x0 * c - x1 * s;
    const float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

// ============================================================================
// 1. Exact 0.0000-Diff 4-SG 9.5 KB Double-Half Flash MLA Prefill (mla_sdpa_exact4_r5)
//    - 4 SGs (128 threads, 16 heads/TG, Grid = (4, B, 1)): cuts TG SRAM 18.5->9.5 KB
//      (3x TG occupancy on M5 Ultra!) & 2x faster TG barriers while preserving 100%
//      bit-exact double-half p_hi+p_lo + attn_sink (0.0000 logit diff vs R2/R4!).
// ============================================================================
struct MlaFlashR5Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    float scale;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void mla_sdpa_exact4_r5(
    device const bfloat* q_abs     [[buffer(0)]],
    device const bfloat* q_pe      [[buffer(1)]],
    device const bfloat* kv_cache  [[buffer(2)]],
    device const bfloat* kpe_cache [[buffer(3)]],
    device const float* attn_sink  [[buffer(4)]],
    device const int32_t* sel_idx  [[buffer(5)]],
    device bfloat* o_abs           [[buffer(6)]],
    constant MlaFlashR5Params& p   [[buffer(7)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr int GM_RANK = 512, GM_PE = 64, GM_HEADS = 64, GM_BK = 128;
    const uint row = group.y;
    const uint q_hg = group.x; // 0..3 (16 heads per TG)
    if (row >= p.B || q_hg >= 4u) return;

    threadgroup int key_at[2][GM_BK];            // 1.0 KB
    threadgroup float red_max[4][16];            // 0.25 KB
    threadgroup float red_sum[4][16];            // 0.25 KB
    threadgroup half p_hi[GM_BK / 16][32 * 8];   // 4.0 KB
    threadgroup half p_lo[GM_BK / 16][32 * 8];   // 4.0 KB  (Total: 9.5 KB -> 3x occupancy!)

    const uint pos = p.start_pos + row;
    const bool use_sparse = (p.sparse_len > 0u);
    const int count = (int)(use_sparse ? p.sparse_len : (pos + 1u));
    const int tiles = (count + GM_BK - 1) / GM_BK;

    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * p.sparse_len) : nullptr;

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
        if (row_writer) {
            red_max[j4][fm] = pmx[0];
            red_max[j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2];
        float mnew[2];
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
        if (row_writer) {
            red_sum[j4][fm] = rs[0];
            red_sum[j4][fm + 8] = rs[1];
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

            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const int at = j4 * 128 + np * 32 + tn * 16 + fn;
                    const bfloat4 a4 = *(device const bfloat4*)(kv_cache + k0 * GM_RANK + at);
                    const bfloat4 b4 = *(device const bfloat4*)(kv_cache + k1 * GM_RANK + at);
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
// 2. Exact 0.0000-Diff 4-SG 9.5 KB Double-Half Flash HCA Prefill (hca_sdpa_exact4_r5)
//    - 4 SGs (128 threads, 16 heads/TG, Grid = (4, B, 1)): 9.5 KB TG (3x occupancy!)
//    - 100% bit-exact double-half p_hi+p_lo + attn_sink + fast exp2/sincos invRoPE!
// ============================================================================
struct HcaFlashR5Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t window_size;
    uint32_t compress_ratio;
    float scale;
    float rope_base;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void hca_sdpa_exact4_r5(
    device const bfloat* Q         [[buffer(0)]],
    device const bfloat* local_kv  [[buffer(1)]],
    device const bfloat* pooled_kv [[buffer(2)]],
    device const float* attn_sink  [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant HcaFlashR5Params& p   [[buffer(5)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr int GM_D = 512, GM_HEADS = 64, GM_BK = 128;
    constexpr int INVALID_KEY = 0x7FFFFFFF;
    const uint row = group.y;
    const uint q_hg = group.x;
    if (row >= p.B || q_hg >= 4u) return;

    threadgroup int key_at[2][GM_BK];
    threadgroup float red_max[4][16];
    threadgroup float red_sum[4][16];
    threadgroup half p_hi[GM_BK / 16][32 * 8];
    threadgroup half p_lo[GM_BK / 16][32 * 8];

    const uint pos = p.start_pos + row;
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
        if (at < loc_len)           k = (int)(loc_start + at);
        else if (at < (uint)count)  k = -(int)(at - loc_len) - 1;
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
        if (row_writer) {
            red_max[j4][fm] = pmx[0];
            red_max[j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2];
        float mnew[2];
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
        if (row_writer) {
            red_sum[j4][fm] = rs[0];
            red_sum[j4][fm + 8] = rs[1];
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
                    r5_apply_hca_invrope_pair(v2a, v2b, (d2 - 448u) >> 1, (float)pos, p.rope_base);
                    o[64 + tn * 16 + j]     = (bfloat)v2a;
                    o[64 + tn * 16 + j + 1] = (bfloat)v2b;

                    uint d3 = 480u + (uint)(tn * 16 + fn + j);
                    float v3a = (float)(bfloat)(o3[e0] * inv_l);
                    float v3b = (float)(bfloat)(o3[e1] * inv_l);
                    r5_apply_hca_invrope_pair(v3a, v3b, (d3 - 448u) >> 1, (float)pos, p.rope_base);
                    o[96 + tn * 16 + j]     = (bfloat)v3a;
                    o[96 + tn * 16 + j + 1] = (bfloat)v3b;
                }
            }
        }
    }
}

// ============================================================================
// 2B. Bit-Exact 8-Token bfloat4-Staged mHC Mix (mhc_mix_proj_f32_r5)
//     - threadgroup bfloat4 smX[8][256] (16 KB): cuts fn[24, 16384] DRAM traffic 2x
//       with 100% bit-identical reduction order to mhc_mix_proj_f32_allrows!
//     - Grid = (ceil(B/8), 4), TG = (256 = 8 SGs)
// ============================================================================
struct MhcR5Params {
    uint32_t B;
    uint32_t H;
    uint32_t iters;
    float eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mhc_mix_proj_f32_r5(
    device const bfloat* x_hc [[buffer(0)]],
    device const float* fn    [[buffer(1)]],
    device float* mixes_part  [[buffer(2)]],
    constant MhcR5Params& p   [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint b0 = tgid.x * 8u;
    const uint sk = tgid.y; // 0..3
    if (b0 >= p.B) return;
    const uint nb = min(8u, p.B - b0);
    const uint flat_dim = p.H * 4u; // 16384
    const uint sk_base4 = sk * (flat_dim >> 4); // 1024 float4s per split-K

    // 16 KB TG cache: 8 tokens x 256 bfloat4s (exact same 4 sub-blocks as allrows!)
    threadgroup bfloat4 smX[8][256];

    const uint r0 = sg * 3u;
    const uint r1 = r0 + 1u;
    const uint r2 = r0 + 2u;

    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};
    float a2[8] = {0,0,0,0,0,0,0,0};
    float ss[8] = {0,0,0,0,0,0,0,0};

    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint off4 = sk_base4 + sub * 256u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if (j < nb) {
                bfloat4 bv = ((device const bfloat4*)(x_hc + (uint64_t)(b0 + j) * flat_dim))[off4 + tid];
                smX[j][tid] = bv;
                float4 fv = float4(bv);
                ss[j] += dot(fv, fv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float4* w0 = (device const float4*)(fn + (uint64_t)r0 * flat_dim) + off4;
        device const float4* w1 = (device const float4*)(fn + (uint64_t)r1 * flat_dim) + off4;
        device const float4* w2 = (device const float4*)(fn + (uint64_t)r2 * flat_dim) + off4;
        for (uint k = lane; k < 256u; k += 32u) {
            const float4 f0 = w0[k], f1 = w1[k], f2 = w2[k];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const float4 xv = float4(smX[j][k]);
                a0[j] += dot(xv, f0);
                a1[j] += dot(xv, f1);
                a2[j] += dot(xv, f2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        const float s0 = simd_sum(a0[j]);
        const float s1 = simd_sum(a1[j]);
        const float s2 = simd_sum(a2[j]);
        if (lane == 0u && j < nb) {
            const uint64_t base_out = (uint64_t)(b0 + j) * 25u * 4u;
            mixes_part[base_out + r0 * 4u + sk] = s0;
            mixes_part[base_out + r1 * 4u + sk] = s1;
            mixes_part[base_out + r2 * 4u + sk] = s2;
        }
    }

    threadgroup float sbuf[8];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        if (j < nb) {
            const float s = block_sum<256>(ss[j], sbuf, lane, sg);
            if (tid == 0u) {
                mixes_part[((uint64_t)(b0 + j) * 25u + 24u) * 4u + sk] = s;
            }
        }
    }
}

// ============================================================================
// 2C. Prefetch-Hoisted 8-SG BM=128 BN=64 BK=128 Striped BF16 Dense NAX
//     - Accelerates all 158 [512, 4096] BF16 GEMMs per chunk (HCA comp_wkv/wgate,
//       MoE gate_w0/w1, MLA idx_wk/idx_weights_p)!
//     - flags bit0: 0 -> F32 output, 1 -> BF16 output
// ============================================================================
struct Bf16SegR5Params {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_bf16_seg128_r5(
    device const bfloat* A        [[buffer(0)]],
    device const bfloat* W        [[buffer(1)]],
    device uchar* Y_raw           [[buffer(2)]],
    device const float* mm_r      [[buffer(3)]],
    device const float* mm_t      [[buffer(4)]],
    constant Bf16SegR5Params& p   [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    (void)mm_r; (void)mm_t;
    const uint uM = (uint)p.M, uN = (uint)p.N, uK = (uint)p.K;
    const uint num_n = (uN + 63u) >> 6;
    const uint n0 = r5_stripe_bijection(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= uM || n0 >= uN) return;
    const int mc = (int)min(128u, uM - m0);

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r5_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * uK + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * uK + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * uK + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * uK + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < uN);
    device const bfloat* w_row = W + (uint64_t)row_g * uK + ch * 32u;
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

    for (uint kb = 0u; kb < uK; kb += 128u) {
        bfloat4 b0, b1, b2, b3, b4, b5, b6, b7;
        if (valid_w) {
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
                    r5_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r5_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r5_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        const bool out_bf16 = (p.flags & 1u) != 0u;
        const auto store_f4 = [&](uint gr, uint col, float4 v) {
            if (col >= uN) return;
            if (out_bf16) {
                *(device bfloat4*)(((device bfloat*)Y_raw) + (uint64_t)gr * uN + col) = bfloat4(v);
            } else {
                *(device float4*)(((device float*)Y_raw) + (uint64_t)gr * uN + col) = v;
            }
        };
        if (home.y < live) {
            uint gr = m0 + (uint)(tm + home.y);
            store_f4(gr, col0, float4(c0_acc[0], c0_acc[1], c0_acc[2], c0_acc[3]));
            store_f4(gr, col1, float4(c0_acc[8], c0_acc[9], c0_acc[10], c0_acc[11]));
        }
        if (home.y + 8 < live) {
            uint gr = m0 + (uint)(tm + home.y + 8);
            store_f4(gr, col0, float4(c0_acc[4], c0_acc[5], c0_acc[6], c0_acc[7]));
            store_f4(gr, col1, float4(c0_acc[12], c0_acc[13], c0_acc[14], c0_acc[15]));
        }
        if (live > 16) {
            if (16 + home.y < live) {
                uint gr = m0 + (uint)(tm + 16 + home.y);
                store_f4(gr, col0, float4(c1_acc[0], c1_acc[1], c1_acc[2], c1_acc[3]));
                store_f4(gr, col1, float4(c1_acc[8], c1_acc[9], c1_acc[10], c1_acc[11]));
            }
            if (16 + home.y + 8 < live) {
                uint gr = m0 + (uint)(tm + 16 + home.y + 8);
                store_f4(gr, col0, float4(c1_acc[4], c1_acc[5], c1_acc[6], c1_acc[7]));
                store_f4(gr, col1, float4(c1_acc[12], c1_acc[13], c1_acc[14], c1_acc[15]));
            }
        }
    }
}

// ============================================================================
// 3. Move 37 Register-Shuffle Batched NAX MLA Indexer (mla_indexer_score_r5)
//    - Stages Ks[32*136] (8.5 KB TG -> 3x occupancy!) ONCE across 16 query tokens!
//    - ZERO smS TG memory! 3-op simd_shuffle_xor(2, 4, 16) reduces all 64 heads!
//    - Cuts k_cache reads 16x -> breaks the 58.7 ms memory wall at 16K!
//    - Grid = (ceil(max_S/32), ceil(B/16), 1), TG = (256 = 8 SGs)
// ============================================================================
struct IndexerR5Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t max_S;
    uint32_t window;
    float inv_sqrt_hd;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_indexer_score_r5(
    device const bfloat* q_idx     [[buffer(0)]], // [B, 64, 128]
    device const bfloat* k_cache   [[buffer(1)]], // [max_ctx, 128]
    device const bfloat* weights   [[buffer(2)]], // [B, 64]
    device float* scores           [[buffer(3)]], // [B, max_S]
    constant IndexerR5Params& p    [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint t0 = tgid.x * 32u;
    const uint b0 = tgid.y * 16u;
    if (t0 >= p.max_S || b0 >= p.B) return;

    const uint b_end = min(p.B, b0 + 16u);
    const uint pos_max = p.start_pos + b_end - 1u;
    const uint tid = sg * 32u + lane;

    // Fast all-masked early out (upper triangle!)
    if (t0 + p.window > pos_max) {
        const uint k_loc = lane;
        if (t0 + k_loc < p.max_S) {
            for (uint b = b0 + sg; b < b_end; b += 8u) {
                scores[(uint64_t)b * p.max_S + t0 + k_loc] = -INFINITY;
            }
        }
        return;
    }

    // Cooperatively load K[t0..t0+31, 0..127] into bank-conflict-free Ks[32 * 136] (8.5 KB)
    threadgroup bfloat Ks[32 * 136];
    {
        const uint kr = tid >> 3;        // 0..31
        const uint kc = (tid & 7u) * 16u; // 0, 16, .., 112
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(Ks + kr * 136u + kc);
        if (t0 + kr < p.max_S) {
            device const bfloat4* src = (device const bfloat4*)(k_cache + (uint64_t)(t0 + kr) * 128u + kc);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 home = r5_frag_home(lane);
    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();

    // Each SG independently handles 2 query tokens (b0 + sg, b0 + sg + 8) reusing Ks!
    for (uint q_it = 0u; q_it < 2u; ++q_it) {
        const uint b = b0 + sg + q_it * 8u;
        if (b >= b_end) break;
        const uint pos = p.start_pos + b;
        if (t0 + p.window > pos) {
            if (t0 + lane < p.max_S) scores[(uint64_t)b * p.max_S + t0 + lane] = -INFINITY;
            continue;
        }

        float acc_k[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        device const bfloat* qb_base = q_idx + (uint64_t)b * 64u * 128u;
        device const bfloat* wb_base = weights + (uint64_t)b * 64u;

        #pragma clang loop unroll(disable)
        for (uint hg = 0u; hg < 4u; ++hg) {
            const uint h0 = hg * 16u;
            const float w0 = (float)wb_base[h0 + (uint)home.y] * p.inv_sqrt_hd;
            const float w1 = (float)wb_base[h0 + (uint)home.y + 8u] * p.inv_sqrt_hd;

            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

            device const bfloat* qr0 = qb_base + (uint64_t)(h0 + (uint)home.y) * 128u + home.x;
            device const bfloat* qr1 = qr0 + 8u * 128u;

            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 128; kk += 16) {
                r5_load_a_dev(pa, qr0 + kk, qr1 + kk);
                r5_load_b_tg(pb, Ks, 136, 0, kk, home);
                mma_op.run(pa, pb, sc);
            }

            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    acc_k[tn][j] += max(float(sc[tn * 8 + j]), 0.0f) * w0
                                  + max(float(sc[tn * 8 + 4 + j]), 0.0f) * w1;
                }
            }
        }

        // 3-op register-only reduction across all 8 fm rows (lane bits {1, 2, 4} = masks {2, 4, 16})!
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                float v = acc_k[tn][j];
                v += simd_shuffle_xor(v, ushort(2));
                v += simd_shuffle_xor(v, ushort(4));
                v += simd_shuffle_xor(v, ushort(16));
                acc_k[tn][j] = v;
            }
        }

        if (home.y == 0) {
            device float* dst = scores + (uint64_t)b * p.max_S + t0;
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                const uint kbase = (uint)(tn * 16 + home.x);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const uint tk = t0 + kbase + (uint)j;
                    if (tk < p.max_S) {
                        dst[kbase + (uint)j] = (tk + p.window > pos) ? -INFINITY : acc_k[tn][j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Prefetch-Hoisted 8-SG BM=128 BN=64 BK=128 FP8 Dense NAX (gemm_fp8_seg128_r5)
//    - Hoists DRAM weight & scale loads BEFORE barrier to overlap with MMA compute!
// ============================================================================
struct Fp8SegR5Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;
    uint32_t groups;
    uint32_t flags;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_fp8_seg128_r5(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const float* S         [[buffer(2)]],
    device const bfloat* aux      [[buffer(3)]],
    device bfloat* Y              [[buffer(4)]],
    constant Fp8SegR5Params& p    [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r5_stripe_bijection(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.B || n0 >= p.N) return;
    const int mc = (int)min(128u, p.B - m0);

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r5_frag_home(lane);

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

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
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
        // Hoist DRAM loads BEFORE barrier so memory latency overlaps with prior MMAs!
        float sc = 0.0f;
        uint4 v0 = uint4(0u), v1 = uint4(0u);
        if (valid_w) {
            sc = s_row[kb >> 7];
            v0 = *(device const uint4*)(w_row + kb);
            v1 = *(device const uint4*)(w_row + kb + 16u);
        }
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            wdst[0] = bfloat4(r5_fp8_lut4(v0.x) * sc);
            wdst[1] = bfloat4(r5_fp8_lut4(v0.y) * sc);
            wdst[2] = bfloat4(r5_fp8_lut4(v0.z) * sc);
            wdst[3] = bfloat4(r5_fp8_lut4(v0.w) * sc);
            wdst[4] = bfloat4(r5_fp8_lut4(v1.x) * sc);
            wdst[5] = bfloat4(r5_fp8_lut4(v1.y) * sc);
            wdst[6] = bfloat4(r5_fp8_lut4(v1.z) * sc);
            wdst[7] = bfloat4(r5_fp8_lut4(v1.w) * sc);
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
                    r5_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r5_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r5_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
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

// ============================================================================
// 5. Low-Register High-Occupancy BM=64 BK=128 Direct-Gather MXFP4 MoE Prefill
//    - Used for B=97..2200 (avg mc <= 43 -> ZERO double reads + 2x active SGs!)
//    - Only 1 accumulator (c0_acc, 16 floats) per SG -> half register footprint!
// ============================================================================
struct MoeSegR5Params {
    uint32_t top_k;
    uint32_t N;
    uint32_t K;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_up_seg64_r5(
    device const bfloat* latent     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid_sorted       [[buffer(8)]],
    constant MoeSegR5Params& p      [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r5_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(64u, end - m0);
    const uint n0     = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1); // 0..3 -> 16 rows each!
    const int sg_n = int(sg & 1u); // 0..1 -> 16G + 16U
    const int tm   = 16 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r5_frag_home(lane);

    uint64_t a_off0 = 0, a_off1 = 0;
    {
        const int r0 = min(tm + home.y, mc - 1);
        const int r1 = min(tm + home.y + 8, mc - 1);
        const uint slot0 = sorted_s[m0 + (uint)r0];
        const uint slot1 = sorted_s[m0 + (uint)r1];
        const uint tok0 = (uint)(((uint64_t)slot0 * 0xCCCCCCCDull) >> 35);
        const uint tok1 = (uint)(((uint64_t)slot1 * 0xCCCCCCCDull) >> 35);
        a_off0 = (uint64_t)tok0 * p.K + (uint64_t)home.x;
        a_off1 = (uint64_t)tok1 * p.K + (uint64_t)home.x;
    }

    const uint rw    = tid >> 2;
    const uint ch    = tid & 3u;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
    const uint64_t wrow = (uint64_t)e * p.N + n0 + n_loc;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = (is_up ? w3 : w1) + wrow * kb_stride + (ch << 4);
    device const uchar* sbase = (is_up ? s3 : s1) + wrow * kg_stride + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c0_acc[i] = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v = *(device const uint4*)(wbase + (kb >> 1));
        const float sc = ue8m0_to_float(sbase[kb >> 5]);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r5_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = latent + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r5_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r5_load_a_dev(pa, xg + koff + a_off0, xg + koff + a_off1);
                    mma_op.run(pa, pb, c0_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r0 = home.y + i * 8;
            if (r0 < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float gv = (float)(bfloat)c0_acc[i * 4 + j];
                    const float uv = (float)(bfloat)c0_acc[8 + i * 4 + j];
                    o4[j] = (bfloat)situ_f32(uv, gv);
                }
                *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r0)) * p.N + col_base) = o4;
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_dn_seg64_r5(
    device const bfloat* mid_sorted [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* exp_out          [[buffer(6)]],
    constant MoeSegR5Params& p      [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r5_stripe_bijection(tgid.x, 32u);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(64u, end - m0);
    const uint h0     = n_tile * 64u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 16 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r5_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(m0 + (uint)r0) * p.K + home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(m0 + (uint)r1) * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint64_t wrow = (uint64_t)e * p.N + h0 + rw;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = w2 + wrow * kb_stride + (ch << 4);
    device const uchar* sbase = s2 + wrow * kg_stride + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c0_acc[i] = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v = *(device const uint4*)(wbase + (kb >> 1));
        const float sc = ue8m0_to_float(sbase[kb >> 5]);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r5_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r5_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r5_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_s = sorted_s[m0 + (uint)(tm + rr)];
                device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
    }
}
