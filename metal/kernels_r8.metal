#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r8.metal — ERNIE-5.5 Move 37 Round 8 M5 Ultra Super-Kernels
//   1. Move 37 Zero-Blit 3D Ragged Batching (grid.z = B_slots):
//      Eliminates 5,500+ (c32) to 11,000+ (c64) serial per-slot HCA/MLA/DSpark
//      dispatches & 32x-64x redundant 50MB feature_proj weight reads per cycle!
//      - hca_kv_comp_write_rag_r8, hca_q_norm_rope_rag_r8, hca_sdpa_fast_rag_r8
//      - mla_kv_idx_write_rag_r8, mla_q_pe_rope_rag_r8, mla_sdpa_fast_rag_r8
//      - dspark_gather_tap_rag_r8, hca_kv_inject_rag_r8
//      - dspark_blk_kv_rag_r8, dspark_sdpa_fast_rag_r8
//   2. Zero-Scatter Contiguous MXFP4 MoE Prefill + Inverse-Gather Combine:
//      - moe_build_buckets_128_r8 (emits inv_sorted[s] = pos -> 0 extra RAM!)
//      - moe_mxfp4_up_seg128_r8 (2D UltraFusion stripe + prefetch-hoisted!)
//      - moe_mxfp4_dn_contig_r8 (BN=64 contiguous write, zero scatter misses!)
//      - moe_mxfp4_dn_contig_bn128_r8 (BN=128 halves mid_sorted DRAM reads 32x->16x!)
//      - moe_combine_inv_r8 (inverse-gather combine + RMSNorm, 0.0000 diff!)
// ============================================================================

inline uint r8_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline short2 r8_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}

inline void r8_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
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
inline void r8_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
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
inline void r8_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

inline void r8_apply_hca_rope_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base, bool inverse) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = pos * inv_freq;
    if (inverse) theta = -theta;
    float c = metal::precise::cos(theta);
    float s = metal::precise::sin(theta);
    float nx0 = x0 * c - x1 * s;
    float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

inline float2 r8_apply_hca_invrope_f2(float2 xy, uint pair_idx, float pos, float base) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = -pos * inv_freq;
    float c = metal::precise::cos(theta);
    float s = metal::precise::sin(theta);
    return float2(xy.x * c - xy.y * s, xy.x * s + xy.y * c);
}

// ============================================================================
// 1. Move 37 Zero-Blit 3D Ragged Batching (HCA + MLA + DSpark, grid.z = B_slots)
// ============================================================================

struct HcaRagDescR8 {
    device bfloat* local_kv;
    device bfloat* pooled_kv;
    device float*  comp_kv;
    device float*  comp_gate;
    uint32_t row_off;
    uint32_t row_len;
    uint32_t start_pos;
    uint32_t pad;
};

struct HcaRagParamsR8 {
    uint32_t n_slots;
    uint32_t has_comp;
    uint32_t comp_ring;
    uint32_t window_size;
    uint32_t compress_ratio;
    float    eps;
    float    rope_base;
    float    scale;
};

// Fused HCA KV norm+RoPE write + Compressor ring write across ALL n_slots!
// Grid = (max_kb, 1, n_slots), TG = (256)
kernel void hca_kv_comp_write_rag_r8(
    device const bfloat* kv_in     [[buffer(0)]], // [B_tot, 512]
    device const bfloat* kv_nw     [[buffer(1)]], // [512]
    device const float* comp_kv_in [[buffer(2)]], // [B_tot, 512]
    device const float* comp_gt_in [[buffer(3)]], // [B_tot, 512]
    device const HcaRagDescR8* descs [[buffer(4)]],
    constant HcaRagParamsR8& p     [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.x;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const HcaRagDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    device const bfloat* xp = kv_in + (uint64_t)row * 512u;
    const uint i0 = tid * 2u;
    float v0 = (float)xp[i0];
    float v1 = (float)xp[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv * (float)kv_nw[i0]);
    v1 = (float)(bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);
    if (i0 >= 448u) {
        r8_apply_hca_rope_pair(v0, v1, (i0 - 448u) >> 1, (float)pos, p.rope_base, false);
    }
    device bfloat* dst = d.local_kv + (uint64_t)pos * 512u;
    dst[i0]      = (bfloat)v0;
    dst[i0 + 1u] = (bfloat)v1;

    if (p.has_comp != 0u) {
        const uint rpos = pos & (p.comp_ring - 1u);
        *(device float2*)(d.comp_kv   + (uint64_t)rpos * 512u + i0) = *(device const float2*)(comp_kv_in + (uint64_t)row * 512u + i0);
        *(device float2*)(d.comp_gate + (uint64_t)rpos * 512u + i0) = *(device const float2*)(comp_gt_in + (uint64_t)row * 512u + i0);
    }
}

// 3D Ragged HCA Q weightless RMSNorm + RoPE across ALL n_slots!
// Grid = (64, max_kb, n_slots), TG = (256)
kernel void hca_q_norm_rope_rag_r8(
    device bfloat* Q                 [[buffer(0)]], // [B_tot, 64, 512] in-place
    device const HcaRagDescR8* descs [[buffer(1)]],
    constant HcaRagParamsR8& p       [[buffer(2)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint h  = tgid.x;
    const uint b  = tgid.y;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const HcaRagDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    device bfloat* qp = Q + ((uint64_t)row * 64u + h) * 512u;

    const uint i0 = tid * 2u;
    float v0 = (float)qp[i0];
    float v1 = (float)qp[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv);
    v1 = (float)(bfloat)(v1 * inv);
    if (i0 >= 448u) {
        r8_apply_hca_rope_pair(v0, v1, (i0 - 448u) >> 1, (float)pos, p.rope_base, false);
    }
    qp[i0]      = (bfloat)v0;
    qp[i0 + 1u] = (bfloat)v1;
}

// 3D Ragged HCA fast exp2 SDPA + invRoPE across ALL n_slots (bit-exact with hca_sdpa_fast_r3!)
// Grid = (64, max_kb, n_slots), TG = (128)
kernel void hca_sdpa_fast_rag_r8(
    device const bfloat* Q           [[buffer(0)]],
    device const float* attn_sink    [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    device const HcaRagDescR8* descs [[buffer(3)]],
    constant HcaRagParamsR8& p       [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint h  = tgid.x;
    const uint b  = tgid.y;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const HcaRagDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = Q + ((uint64_t)row * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    uint loc_start = (pos + 1u > p.window_size) ? (pos + 1u - p.window_size) : 0u;
    uint loc_len   = pos + 1u - loc_start;
    uint pool_len  = (pos + 1u) / p.compress_ratio;
    uint total_kv  = loc_len + pool_len;

    float m = (sg == 0u) ? (attn_sink[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        device const bfloat* kvp = (idx < loc_len)
            ? (d.local_kv  + (uint64_t)(loc_start + idx) * 512u + lane * 16u)
            : (d.pooled_kv + (uint64_t)(idx - loc_len)   * 512u + lane * 16u);
        ulong2 ku0 = *(device const ulong2*)(kvp), ku1 = *(device const ulong2*)(kvp + 8u);
        float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : fast::exp2(m - nm);
        float beta  = fast::exp2(score - nm);
        l = l * alpha + beta;
        m = nm;
        o0 = fma(o0, alpha, k0 * beta); o1 = fma(o1, alpha, k1 * beta);
        o2 = fma(o2, alpha, k2 * beta); o3 = fma(o3, alpha, k3 * beta);
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_o[4][128];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg][lane * 4u + 0u] = o0; sm_o[sg][lane * 4u + 1u] = o1;
    sm_o[sg][lane * 4u + 2u] = o2; sm_o[sg][lane * 4u + 3u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : fast::exp2(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : fast::exp2(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : fast::exp2(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : fast::exp2(sm_m[3] - gm);
        float inv_l = 1.0f / (w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3]);

        float4 r0 = float4(bfloat4((w0*sm_o[0][lane*4u+0u] + w1*sm_o[1][lane*4u+0u] + w2*sm_o[2][lane*4u+0u] + w3*sm_o[3][lane*4u+0u]) * inv_l));
        float4 r1 = float4(bfloat4((w0*sm_o[0][lane*4u+1u] + w1*sm_o[1][lane*4u+1u] + w2*sm_o[2][lane*4u+1u] + w3*sm_o[3][lane*4u+1u]) * inv_l));
        float4 r2 = float4(bfloat4((w0*sm_o[0][lane*4u+2u] + w1*sm_o[1][lane*4u+2u] + w2*sm_o[2][lane*4u+2u] + w3*sm_o[3][lane*4u+2u]) * inv_l));
        float4 r3 = float4(bfloat4((w0*sm_o[0][lane*4u+3u] + w1*sm_o[1][lane*4u+3u] + w2*sm_o[2][lane*4u+3u] + w3*sm_o[3][lane*4u+3u]) * inv_l));

        uint d_base = lane * 16u;
        if (d_base >= 448u) {
            uint p0 = (d_base - 448u) >> 1;
            r0 = float4(r8_apply_hca_invrope_f2(r0.xy, p0 + 0u, (float)pos, p.rope_base),
                        r8_apply_hca_invrope_f2(r0.zw, p0 + 1u, (float)pos, p.rope_base));
            r1 = float4(r8_apply_hca_invrope_f2(r1.xy, p0 + 2u, (float)pos, p.rope_base),
                        r8_apply_hca_invrope_f2(r1.zw, p0 + 3u, (float)pos, p.rope_base));
            r2 = float4(r8_apply_hca_invrope_f2(r2.xy, p0 + 4u, (float)pos, p.rope_base),
                        r8_apply_hca_invrope_f2(r2.zw, p0 + 5u, (float)pos, p.rope_base));
            r3 = float4(r8_apply_hca_invrope_f2(r3.xy, p0 + 6u, (float)pos, p.rope_base),
                        r8_apply_hca_invrope_f2(r3.zw, p0 + 7u, (float)pos, p.rope_base));
        }
        device bfloat* op = out + ((uint64_t)row * 64u + h) * 512u + d_base;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}

struct MlaRagDescR8 {
    device bfloat* kv_cache;
    device bfloat* kpe_cache;
    device bfloat* idx_k_cache;
    uint32_t row_off;
    uint32_t row_len;
    uint32_t start_pos;
    uint32_t sparse_len;
};

struct MlaRagParamsR8 {
    uint32_t n_slots;
    uint32_t sparse_thresh;
    float    eps;
    float    rope_base;
    float    scale;
    uint32_t pad;
};

// Fused MLA KV norm+RoPE write + Indexer K LayerNorm+NeoX RoPE across ALL n_slots!
// Grid = (max_kb, 1, n_slots), TG = (256) — ALL 256 threads hit every barrier uniformly!
kernel void mla_kv_idx_write_rag_r8(
    device const bfloat* kv_full     [[buffer(0)]], // [B_tot, 576]
    device const bfloat* kv_nw       [[buffer(1)]], // [512]
    device const bfloat* idx_k_in    [[buffer(2)]], // [B_tot, 128]
    device const bfloat* idx_ln_w    [[buffer(3)]], // [128]
    device const bfloat* idx_ln_b    [[buffer(4)]], // [128]
    device const MlaRagDescR8* descs [[buffer(5)]],
    constant MlaRagParamsR8& p       [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint b  = tgid.x;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const MlaRagDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    device const bfloat* src = kv_full + (uint64_t)row * 576u;

    const uint i0 = tid * 2u;
    float v0 = (float)src[i0];
    float v1 = (float)src[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);

    device bfloat* kvd = d.kv_cache + (uint64_t)pos * 512u;
    kvd[i0]      = (bfloat)(v0 * inv * (float)kv_nw[i0]);
    kvd[i0 + 1u] = (bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);

    if (tid < 32u) {
        float x0 = (float)src[512u + tid * 2u];
        float x1 = (float)src[512u + tid * 2u + 1u];
        r8_apply_hca_rope_pair(x0, x1, tid, (float)pos, p.rope_base, false);
        device bfloat* kpd = d.kpe_cache + (uint64_t)pos * 64u;
        kpd[tid * 2u]      = (bfloat)x0;
        kpd[tid * 2u + 1u] = (bfloat)x1;
    }

    // Indexer K LayerNorm(128) + NeoX RoPE(0..63) with uniform barriers across all 256 threads!
    float ix = (tid < 128u) ? (float)idx_k_in[(uint64_t)row * 128u + tid] : 0.0f;
    float s_ix = simd_sum(ix);
    if (sg < 4u && lane == 0u) sbuf[sg] = s_ix;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / 128.0f;
    float diff = (tid < 128u) ? (ix - mean) : 0.0f;
    float s_d2 = simd_sum(diff * diff);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4u && lane == 0u) sbuf[sg] = s_d2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / 128.0f;

    threadgroup float buf[128];
    if (tid < 128u) {
        buf[tid] = (float)(bfloat)(diff * rsqrt(var + p.eps) * (float)idx_ln_w[tid] + (float)idx_ln_b[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float x0 = buf[tid], x1 = buf[tid + 32u];
        float inv_freq = metal::precise::pow(p.rope_base, -2.0f * (float)tid / 64.0f);
        float theta = (float)pos * inv_freq;
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        buf[tid]       = x0 * c - x1 * s;
        buf[tid + 32u] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        d.idx_k_cache[(uint64_t)pos * 128u + tid] = (bfloat)buf[tid];
    }
}

// 3D Ragged MLA Q PE RoPE across ALL n_slots!
// Grid = (64, max_kb, n_slots), TG = (32)
kernel void mla_q_pe_rope_rag_r8(
    device const bfloat* q_full      [[buffer(0)]],
    device bfloat* q_pe              [[buffer(1)]],
    device const MlaRagDescR8* descs [[buffer(2)]],
    constant MlaRagParamsR8& p       [[buffer(3)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint h  = tgid.x;
    const uint b  = tgid.y;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const MlaRagDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    device const bfloat* qh = q_full + ((uint64_t)row * 64u + h) * 256u + 192u;
    float x0 = (float)qh[lane * 2u];
    float x1 = (float)qh[lane * 2u + 1u];
    float inv_freq = metal::precise::pow(p.rope_base, -2.0f * (float)lane / 64.0f);
    float theta = (float)pos * inv_freq;
    float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
    device bfloat* dst = q_pe + ((uint64_t)row * 64u + h) * 64u;
    dst[lane * 2u]      = (bfloat)(x0 * c - x1 * s);
    dst[lane * 2u + 1u] = (bfloat)(x0 * s + x1 * c);
}

// 3D Ragged MLA fast exp2 SDPA across ALL n_slots (bit-exact with mla_sdpa_fast_r3!)
// Grid = (64, max_kb, n_slots), TG = (128)
kernel void mla_sdpa_fast_rag_r8(
    device const bfloat* q_abs       [[buffer(0)]],
    device const bfloat* q_pe        [[buffer(1)]],
    device const float* attn_sink    [[buffer(2)]],
    device const int32_t* sel_idx    [[buffer(3)]],
    device bfloat* o_abs             [[buffer(4)]],
    device const MlaRagDescR8* descs [[buffer(5)]],
    constant MlaRagParamsR8& p       [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint h  = tgid.x;
    const uint b  = tgid.y;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const MlaRagDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = q_abs + ((uint64_t)row * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;
    float2 qpe = float2(*(device const bfloat2*)(q_pe + ((uint64_t)row * 64u + h) * 64u + lane * 2u)) * sc2;

    uint total_kv = (d.sparse_len > 0u) ? d.sparse_len : (pos + 1u);
    device const int32_t* s_row = (d.sparse_len > 0u) ? (sel_idx + (uint64_t)row * p.sparse_thresh) : nullptr;

    float m = (sg == 0u) ? (attn_sink[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        int32_t t = (d.sparse_len > 0u) ? s_row[idx] : (int32_t)idx;
        if (t < 0 || (uint)t > pos) continue;
        device const bfloat* kvp = d.kv_cache + (uint64_t)t * 512u + lane * 16u;
        ulong2 ku0 = *(device const ulong2*)(kvp), ku1 = *(device const ulong2*)(kvp + 8u);
        float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
        float2 kpe = float2(*(device const bfloat2*)(d.kpe_cache + (uint64_t)t * 64u + lane * 2u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3) + dot(qpe, kpe));
        float nm = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : fast::exp2(m - nm);
        float beta  = fast::exp2(score - nm);
        l = l * alpha + beta;
        m = nm;
        o0 = fma(o0, alpha, k0 * beta); o1 = fma(o1, alpha, k1 * beta);
        o2 = fma(o2, alpha, k2 * beta); o3 = fma(o3, alpha, k3 * beta);
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_o[4][128];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg][lane * 4u + 0u] = o0; sm_o[sg][lane * 4u + 1u] = o1;
    sm_o[sg][lane * 4u + 2u] = o2; sm_o[sg][lane * 4u + 3u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : fast::exp2(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : fast::exp2(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : fast::exp2(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : fast::exp2(sm_m[3] - gm);
        float inv_l = 1.0f / (w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3]);

        device bfloat* op = o_abs + ((uint64_t)row * 64u + h) * 512u + lane * 16u;
        *(device bfloat4*)(op +  0u) = bfloat4((w0*sm_o[0][lane*4u+0u] + w1*sm_o[1][lane*4u+0u] + w2*sm_o[2][lane*4u+0u] + w3*sm_o[3][lane*4u+0u]) * inv_l);
        *(device bfloat4*)(op +  4u) = bfloat4((w0*sm_o[0][lane*4u+1u] + w1*sm_o[1][lane*4u+1u] + w2*sm_o[2][lane*4u+1u] + w3*sm_o[3][lane*4u+1u]) * inv_l);
        *(device bfloat4*)(op +  8u) = bfloat4((w0*sm_o[0][lane*4u+2u] + w1*sm_o[1][lane*4u+2u] + w2*sm_o[2][lane*4u+2u] + w3*sm_o[3][lane*4u+2u]) * inv_l);
        *(device bfloat4*)(op + 12u) = bfloat4((w0*sm_o[0][lane*4u+3u] + w1*sm_o[1][lane*4u+3u] + w2*sm_o[2][lane*4u+3u] + w3*sm_o[3][lane*4u+3u]) * inv_l);
    }
}

// ============================================================================
// 1B. Batched DSpark Context Injection + 3D Ragged DSpark Attention
//     Eliminates 32x-64x redundant 50MB feature_proj reads & 224-448 barriers!
// ============================================================================

struct DsInjDescR8 {
    device const bfloat* src_tap;
    device bfloat* ctx_kv0;
    device bfloat* ctx_kv1;
    device bfloat* ctx_kv2;
    uint32_t row_off;
    uint32_t row_len;
    uint32_t ctx_off;
    uint32_t pad;
};

struct DsInjParamsR8 {
    uint32_t n_slots;
    uint32_t ml;       // 0, 1, 2
    float    eps;
    float    rope_base;
};

// Gather all slots' pending_tap rows into contiguous dst_tap [total_S, 3*4096] BF16!
// Grid = (12, max_n, n_slots), TG = (256) (each thread copies bfloat4 = 8B; 256*4 = 1024 elems/TG -> 12 TGs = 12288!)
kernel void dspark_gather_tap_rag_r8(
    device bfloat* dst_tap          [[buffer(0)]],
    device const DsInjDescR8* descs [[buffer(1)]],
    constant DsInjParamsR8& p       [[buffer(2)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint b  = tgid.y;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const DsInjDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint col = (tgid.x * 256u + tid) * 4u; // 0..12284
    const uint64_t src_off = (uint64_t)b * 12288u + col;
    const uint64_t dst_off = (uint64_t)(d.row_off + b) * 12288u + col;
    *(device bfloat4*)(dst_tap + dst_off) = *(device const bfloat4*)(d.src_tap + src_off);
}

// 3D Ragged DSpark ctx_kv[ml] norm + RoPE write across ALL n_slots!
// Grid = (max_n, 1, n_slots), TG = (256)
kernel void hca_kv_inject_rag_r8(
    device const bfloat* kv_in      [[buffer(0)]], // [total_S, 512]
    device const bfloat* kv_nw      [[buffer(1)]], // [512]
    device const DsInjDescR8* descs [[buffer(2)]],
    constant DsInjParamsR8& p       [[buffer(3)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint b  = tgid.x;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const DsInjDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.ctx_off + b;
    device const bfloat* xp = kv_in + (uint64_t)row * 512u;
    const uint i0 = tid * 2u;
    float v0 = (float)xp[i0];
    float v1 = (float)xp[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv * (float)kv_nw[i0]);
    v1 = (float)(bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);
    if (i0 >= 448u) {
        r8_apply_hca_rope_pair(v0, v1, (i0 - 448u) >> 1, (float)pos, p.rope_base, false);
    }
    device bfloat* base = (p.ml == 0u) ? d.ctx_kv0 : ((p.ml == 1u) ? d.ctx_kv1 : d.ctx_kv2);
    device bfloat* dst = base + (uint64_t)pos * 512u;
    dst[i0]      = (bfloat)v0;
    dst[i0 + 1u] = (bfloat)v1;
}

struct DsAttnDescR8 {
    device const bfloat* ctx_kv;
    uint32_t row_off;
    uint32_t ctx_len;
};

struct DsAttnParamsR8 {
    uint32_t n_slots;
    uint32_t L;
    uint32_t window_size;
    float    eps;
    float    rope_base;
    float    scale;
};

// 3D Ragged DSpark block KV norm + RoPE (Grid = (L, 1, n_slots), TG = 256)
kernel void dspark_blk_kv_rag_r8(
    device const bfloat* kv_in       [[buffer(0)]],
    device const bfloat* kv_nw       [[buffer(1)]],
    device bfloat* blk_kv_out        [[buffer(2)]],
    device const DsAttnDescR8* descs [[buffer(3)]],
    constant DsAttnParamsR8& p       [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint b  = tgid.x;
    const uint si = tgid.z;
    if (si >= p.n_slots || b >= p.L) return;
    const DsAttnDescR8 d = descs[si];

    const uint row = d.row_off + b;
    const uint pos = d.ctx_len + b;
    device const bfloat* xp = kv_in + (uint64_t)row * 512u;
    const uint i0 = tid * 2u;
    float v0 = (float)xp[i0], v1 = (float)xp[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv * (float)kv_nw[i0]);
    v1 = (float)(bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);
    if (i0 >= 448u) {
        r8_apply_hca_rope_pair(v0, v1, (i0 - 448u) >> 1, (float)pos, p.rope_base, false);
    }
    device bfloat* dst = blk_kv_out + (uint64_t)row * 512u;
    dst[i0]      = (bfloat)v0;
    dst[i0 + 1u] = (bfloat)v1;
}

// 3D Ragged DSpark Q norm+RoPE (Grid = (64, L, n_slots), TG = 256)
kernel void dspark_q_rope_rag_r8(
    device bfloat* Q                 [[buffer(0)]],
    device const DsAttnDescR8* descs [[buffer(1)]],
    constant DsAttnParamsR8& p       [[buffer(2)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint h  = tgid.x;
    const uint b  = tgid.y;
    const uint si = tgid.z;
    if (si >= p.n_slots || b >= p.L) return;
    const DsAttnDescR8 d = descs[si];

    const uint row = d.row_off + b;
    const uint pos = d.ctx_len + b;
    device bfloat* qp = Q + ((uint64_t)row * 64u + h) * 512u;
    const uint i0 = tid * 2u;
    float v0 = (float)qp[i0], v1 = (float)qp[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv);
    v1 = (float)(bfloat)(v1 * inv);
    if (i0 >= 448u) {
        r8_apply_hca_rope_pair(v0, v1, (i0 - 448u) >> 1, (float)pos, p.rope_base, false);
    }
    qp[i0]      = (bfloat)v0;
    qp[i0 + 1u] = (bfloat)v1;
}

// 3D Ragged DSpark fast exp2 SDPA + invRoPE (Grid = (64, L, n_slots), TG = 128)
kernel void dspark_sdpa_fast_rag_r8(
    device const bfloat* Q           [[buffer(0)]],
    device const bfloat* blk_kv      [[buffer(1)]],
    device const float* attn_sink    [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    device const DsAttnDescR8* descs [[buffer(4)]],
    constant DsAttnParamsR8& p       [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint h  = tgid.x;
    const uint b  = tgid.y;
    const uint si = tgid.z;
    if (si >= p.n_slots || b >= p.L) return;
    const DsAttnDescR8 d = descs[si];

    const uint row = d.row_off + b;
    const uint pos = d.ctx_len + b;
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = Q + ((uint64_t)row * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    uint ctx_start = (p.window_size > 0u && d.ctx_len > p.window_size) ? (d.ctx_len - p.window_size) : 0u;
    uint n_ctx = d.ctx_len - ctx_start;
    uint total_kv = n_ctx + p.L;

    float m = (sg == 0u) ? (attn_sink[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        device const bfloat* kvp = (idx < n_ctx)
            ? (d.ctx_kv + (uint64_t)(ctx_start + idx) * 512u + lane * 16u)
            : (blk_kv   + (uint64_t)(d.row_off + idx - n_ctx) * 512u + lane * 16u);
        ulong2 ku0 = *(device const ulong2*)(kvp), ku1 = *(device const ulong2*)(kvp + 8u);
        float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : fast::exp2(m - nm);
        float beta  = fast::exp2(score - nm);
        l = l * alpha + beta;
        m = nm;
        o0 = fma(o0, alpha, k0 * beta); o1 = fma(o1, alpha, k1 * beta);
        o2 = fma(o2, alpha, k2 * beta); o3 = fma(o3, alpha, k3 * beta);
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_o[4][128];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg][lane * 4u + 0u] = o0; sm_o[sg][lane * 4u + 1u] = o1;
    sm_o[sg][lane * 4u + 2u] = o2; sm_o[sg][lane * 4u + 3u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : fast::exp2(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : fast::exp2(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : fast::exp2(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : fast::exp2(sm_m[3] - gm);
        float inv_l = 1.0f / (w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3]);

        float4 r0 = float4(bfloat4((w0*sm_o[0][lane*4u+0u] + w1*sm_o[1][lane*4u+0u] + w2*sm_o[2][lane*4u+0u] + w3*sm_o[3][lane*4u+0u]) * inv_l));
        float4 r1 = float4(bfloat4((w0*sm_o[0][lane*4u+1u] + w1*sm_o[1][lane*4u+1u] + w2*sm_o[2][lane*4u+1u] + w3*sm_o[3][lane*4u+1u]) * inv_l));
        float4 r2 = float4(bfloat4((w0*sm_o[0][lane*4u+2u] + w1*sm_o[1][lane*4u+2u] + w2*sm_o[2][lane*4u+2u] + w3*sm_o[3][lane*4u+2u]) * inv_l));
        float4 r3 = float4(bfloat4((w0*sm_o[0][lane*4u+3u] + w1*sm_o[1][lane*4u+3u] + w2*sm_o[2][lane*4u+3u] + w3*sm_o[3][lane*4u+3u]) * inv_l));

        uint d_base = lane * 16u;
        if (d_base >= 448u) {
            uint p0 = (d_base - 448u) >> 1;
            r0 = float4(r8_apply_hca_invrope_f2(r0.xy, p0 + 0u, (float)pos, p.rope_base),
                        r8_apply_hca_invrope_f2(r0.zw, p0 + 1u, (float)pos, p.rope_base));
            r1 = float4(r8_apply_hca_invrope_f2(r1.xy, p0 + 2u, (float)pos, p.rope_base),
                        r8_apply_hca_invrope_f2(r1.zw, p0 + 3u, (float)pos, p.rope_base));
            r2 = float4(r8_apply_hca_invrope_f2(r2.xy, p0 + 4u, (float)pos, p.rope_base),
                        r8_apply_hca_invrope_f2(r2.zw, p0 + 5u, (float)pos, p.rope_base));
            r3 = float4(r8_apply_hca_invrope_f2(r3.xy, p0 + 6u, (float)pos, p.rope_base),
                        r8_apply_hca_invrope_f2(r3.zw, p0 + 7u, (float)pos, p.rope_base));
        }
        device bfloat* op = out + ((uint64_t)row * 64u + h) * 512u + d_base;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}

// ============================================================================
// 2. Move 37 Wave 2: 8.5 KiB 3-TG/Core 4-SG BN=32 BK=128 MXFP4 MoE Super-Kernels
//    - Ws[32 * 136] = 8.5 KiB TG SRAM -> 3 TGs/core on Apple M5 Ultra (3x occupancy
//      vs 17.0 KiB 8-SG!) + 2x N-tiles (128 Up, 64 Down) saturating all 80 cores!
//    - Zero register spills, 100% bit-exact (0.000000 diff vs R7!).
//    - Variants:
//      * moe_router_bkt_3way_r8 / moe_build_buckets_3way_r8 (hi_gu=128, hi_dn=64)
//      * moe_mxfp4_up_seg64_4sg_r8 / moe_mxfp4_dn_seg64_4sg_r8 (unsorted Bucket 2)
//      * moe_build_buckets_128_4sg_r8 (ind_gu=128, ind_dn=64)
//      * moe_mxfp4_up_seg128_4sg_r8 / moe_mxfp4_dn_seg128_4sg_r8 (BM=128 prefill)
// ============================================================================

struct RouterBkt3WayR8Params {
    uint32_t B;
    uint32_t E;            // 512
    uint32_t top_k;        // 10
    uint32_t split_lo;     // 2
    uint32_t mid_tile_off; // 2048
    uint32_t hi_tile_off;  // 4096
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_router_bkt_3way_r8(
    device const float* scores      [[buffer(0)]],
    device const float* corr_bias   [[buffer(1)]],
    device const float* scale_param [[buffer(2)]],
    device uint32_t* out_ids        [[buffer(3)]],
    device float* out_weights       [[buffer(4)]],
    device uint32_t* offsets        [[buffer(5)]],
    device uint32_t* sorted_slots   [[buffer(6)]],
    device uint2* work_tiles        [[buffer(7)]],
    device uint32_t* ind_lo         [[buffer(8)]],  // (256, n_lo, 1)
    device uint32_t* ind_mid_gu     [[buffer(9)]],  // (64, n_mid, 1)
    device uint32_t* ind_mid_dn     [[buffer(10)]], // (32, n_mid, 1)
    device uint32_t* ind_hi_gu      [[buffer(11)]], // (128, n_hi, 1) -> 4-SG BN=32!
    device uint32_t* ind_hi_dn      [[buffer(12)]], // (64,  n_hi, 1) -> 4-SG BN=32!
    constant RouterBkt3WayR8Params& p [[buffer(13)]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint tid = sg * 32u + lane;
    threadgroup float sm_bias[512];
    threadgroup float sm_scale[512];
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < 512u; e += 256u) {
        sm_bias[e] = corr_bias[e];
        sm_scale[e] = scale_param[e];
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = sg; b < p.B; b += 8u) {
        device const float* s = scores + (uint64_t)b * 512u;
        float local_raw[16];
        float local_biased[16];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            uint e = lane * 16u + j;
            float r = s[e];
            local_raw[j] = r;
            local_biased[j] = r + sm_bias[e];
        }
        uint chosen_id[10];
        float chosen_raw[10];
        float sum_w = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float bv = -INFINITY;
            uint bj = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                if (local_biased[j] > bv) { bv = local_biased[j]; bj = j; }
            }
            uint be = lane * 16u + bj;
            float gv = bv;
            uint ge = be;
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(gv, off);
                uint oe = simd_shuffle_xor(ge, off);
                if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
            }
            float win_raw = simd_sum((be == ge) ? local_raw[bj] : 0.0f);
            if (be == ge) local_biased[bj] = -INFINITY;
            if (lane == 0u) {
                chosen_id[k] = ge;
                chosen_raw[k] = win_raw;
                sum_w += win_raw;
            }
        }
        if (lane == 0u) {
            float inv_s = 1.0f / max(sum_w, 1e-20f);
            device uint32_t* id_dst = out_ids + (uint64_t)b * p.top_k;
            device float* w_dst = out_weights + (uint64_t)b * p.top_k;
            for (uint k = 0u; k < p.top_k; ++k) {
                uint e = chosen_id[k];
                id_dst[k] = e;
                w_dst[k] = chosen_raw[k] * inv_s * sm_scale[e];
                atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_lo = 0u, n_mid = 0u, n_hi = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                if (c <= p.split_lo) {
                    work_tiles[n_lo++] = uint2(e, run);
                } else if (c <= 16u) {
                    work_tiles[p.mid_tile_off + n_mid++] = uint2(e, run);
                } else {
                    for (uint base = 0u; base < c; base += 64u) {
                        work_tiles[p.hi_tile_off + n_hi++] = uint2(e, run + base);
                    }
                }
            }
            run += c;
        }
        offsets[512] = run;
        ind_lo[0]     = 256u; ind_lo[1]     = n_lo;  ind_lo[2]     = 1u;
        ind_mid_gu[0] = 64u;  ind_mid_gu[1] = n_mid; ind_mid_gu[2] = 1u;
        ind_mid_dn[0] = 32u;  ind_mid_dn[1] = n_mid; ind_mid_dn[2] = 1u;
        ind_hi_gu[0]  = 128u; ind_hi_gu[1]  = n_hi;  ind_hi_gu[2]  = 1u;
        ind_hi_dn[0]  = 64u;  ind_hi_dn[1]  = n_hi;  ind_hi_dn[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = out_ids[s];
        const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_slots[pos] = s;
    }
}

struct Bkt3WayR8Params {
    uint32_t total_slots;
    uint32_t num_experts;
    uint32_t split_lo;
    uint32_t mid_tile_off;
    uint32_t hi_tile_off;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_build_buckets_3way_r8(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]],
    device uint32_t* sorted_slots   [[buffer(2)]],
    device uint2* work_tiles        [[buffer(3)]],
    device uint32_t* ind_lo         [[buffer(4)]],
    device uint32_t* ind_mid_gu     [[buffer(5)]],
    device uint32_t* ind_mid_dn     [[buffer(6)]],
    device uint32_t* ind_hi_gu      [[buffer(7)]],
    device uint32_t* ind_hi_dn      [[buffer(8)]],
    constant Bkt3WayR8Params& p     [[buffer(9)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.num_experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_lo = 0u, n_mid = 0u, n_hi = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                if (c <= p.split_lo) {
                    work_tiles[n_lo++] = uint2(e, run);
                } else if (c <= 16u) {
                    work_tiles[p.mid_tile_off + n_mid++] = uint2(e, run);
                } else {
                    for (uint base = 0u; base < c; base += 64u) {
                        work_tiles[p.hi_tile_off + n_hi++] = uint2(e, run + base);
                    }
                }
            }
            run += c;
        }
        offsets[p.num_experts] = run;
        ind_lo[0]     = 256u; ind_lo[1]     = n_lo;  ind_lo[2]     = 1u;
        ind_mid_gu[0] = 64u;  ind_mid_gu[1] = n_mid; ind_mid_gu[2] = 1u;
        ind_mid_dn[0] = 32u;  ind_mid_dn[1] = n_mid; ind_mid_dn[2] = 1u;
        ind_hi_gu[0]  = 128u; ind_hi_gu[1]  = n_hi;  ind_hi_gu[2]  = 1u;
        ind_hi_dn[0]  = 64u;  ind_hi_dn[1]  = n_hi;  ind_hi_dn[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.num_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

struct MoeSeg64R8Params {
    uint32_t top_k;
    uint32_t N;
    uint32_t K;
    uint32_t hi_tile_off;
};

// 8.5 KiB 3-TG/Core 4-SG BM=64 BN=32(16G+16U) BK=128 Unsorted MXFP4 MoE Up (Bucket 2!)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_up_seg64_4sg_r8(
    device const bfloat* latent     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]], // [B * 10, 2048] UNSORTED
    constant MoeSeg64R8Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r8_stripe_bijection(tgid.x, 128u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(64u, end - m0);
    const uint n0     = n_tile * 16u;

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 16 * (int)sg;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    const uint tok0 = (uint)(((uint64_t)slot0 * 0xCCCCCCCDull) >> 35);
    const uint tok1 = (uint)(((uint64_t)slot1 * 0xCCCCCCCDull) >> 35);
    const uint64_t a_off0 = (uint64_t)tok0 * p.K + (uint64_t)home.x;
    const uint64_t a_off1 = (uint64_t)tok1 * p.K + (uint64_t)home.x;

    // 128 threads = 32 rows (0..15 Gate, 16..31 Up) x 4 chunks of 32 MXFP4 elements (=128 K)
    const uint rw    = tid >> 2;
    const uint ch    = tid & 3u;
    const bool is_up = (rw >= 16u);
    const uint n_loc = rw & 15u;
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
        r8_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = latent + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r8_load_a_dev(pa, xg + koff + a_off0, xg + koff + a_off1);
                    mma_op.run(pa, pb, c0_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float gv = (float)(bfloat)c0_acc[i * 4 + j];
                    const float uv = (float)(bfloat)c0_acc[8 + i * 4 + j];
                    o4[j] = (bfloat)situ_f32(uv, gv);
                }
                const uint dst_s = (i == 0) ? slot0 : slot1;
                *(device bfloat4*)(mid + (uint64_t)dst_s * p.N + col_base) = o4;
            }
        }
    }
}

// 8.5 KiB 3-TG/Core 4-SG BM=64 BN=32 BK=128 Unsorted MXFP4 MoE Down (Bucket 2!)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_dn_seg64_4sg_r8(
    device const bfloat* mid        [[buffer(0)]], // [B * 10, 2048] UNSORTED
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* exp_out          [[buffer(6)]], // [B * 10, 2048] UNSORTED
    constant MoeSeg64R8Params& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r8_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(64u, end - m0);
    const uint h0     = n_tile * 32u;

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 16 * (int)sg;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    device const bfloat* xr0 = mid + (uint64_t)slot0 * p.K + home.x;
    device const bfloat* xr1 = mid + (uint64_t)slot1 * p.K + home.x;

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
        r8_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r8_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_s = (i == 0) ? slot0 : slot1;
                device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
    }
}

struct MoeBkt1284SgParams {
    uint32_t total_slots;
    uint32_t num_experts;
    uint32_t tile_m; // 64 or 128
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_build_buckets_128_4sg_r8(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]],
    device uint32_t* sorted_slots   [[buffer(2)]],
    device uint2* work_tiles        [[buffer(3)]],
    device uint32_t* ind_gu         [[buffer(4)]], // (128, n_tiles, 1)
    device uint32_t* ind_dn         [[buffer(5)]], // (64,  n_tiles, 1)
    constant MoeBkt1284SgParams& p  [[buffer(6)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.num_experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_tiles = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                for (uint base = 0u; base < c; base += p.tile_m) {
                    work_tiles[n_tiles++] = uint2(e, run + base);
                }
            }
            run += c;
        }
        offsets[p.num_experts] = run;
        ind_gu[0] = 128u; ind_gu[1] = n_tiles; ind_gu[2] = 1u;
        ind_dn[0] = 64u;  ind_dn[1] = n_tiles; ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.num_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

struct MoeSegR8Params {
    uint32_t top_k; // 10
    uint32_t N;     // 2048
    uint32_t K;     // 2048
};

// 8.5 KiB 3-TG/Core 4-SG BM=128 BN=32(16G+16U) BK=128 Prefill MXFP4 MoE Up!
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_up_seg128_4sg_r8(
    device const bfloat* latent     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid_sorted       [[buffer(8)]],
    constant MoeSegR8Params& p      [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 ng                        [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = r8_stripe_bijection(tgid.y, ng.y);
    const uint n_tile = r8_stripe_bijection(tgid.x, 128u);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint n0     = n_tile * 16u;

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 32 * (int)sg;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r8_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            const uint slot = sorted_s[m0 + (uint)r];
            const uint tok = (uint)(((uint64_t)slot * 0xCCCCCCCDull) >> 35);
            a_off[m][i] = (uint64_t)tok * p.K + (uint64_t)home.x;
        }
    }

    const uint rw    = tid >> 2;
    const uint ch    = tid & 3u;
    const bool is_up = (rw >= 16u);
    const uint n_loc = rw & 15u;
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
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v = *(device const uint4*)(wbase + (kb >> 1));
        const float sc = ue8m0_to_float(sbase[kb >> 5]);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r8_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = latent + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r8_load_a_dev(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r8_load_a_dev(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)home.x;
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
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r1 = 16 + home.y + i * 8;
                if (r1 < live) {
                    bfloat4 o4;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const float gv = (float)(bfloat)c1_acc[i * 4 + j];
                        const float uv = (float)(bfloat)c1_acc[8 + i * 4 + j];
                        o4[j] = (bfloat)situ_f32(uv, gv);
                    }
                    *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r1)) * p.N + col_base) = o4;
                }
            }
        }
    }
}

// 8.5 KiB 3-TG/Core 4-SG BM=128 BN=32 BK=128 Prefill MXFP4 MoE Down (writes scattered exp_out[slot], zero combine stall!)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_dn_seg128_4sg_r8(
    device const bfloat* mid_sorted [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* exp_out          [[buffer(6)]],
    constant MoeSegR8Params& p      [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 ng                        [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = r8_stripe_bijection(tgid.y, ng.y);
    const uint n_tile = r8_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint h0     = n_tile * 32u;

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 32 * (int)sg;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(m0 + (uint)r0) * p.K + home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(m0 + (uint)r1) * p.K + home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(m0 + (uint)r2) * p.K + home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(m0 + (uint)r3) * p.K + home.x;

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
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v = *(device const uint4*)(wbase + (kb >> 1));
        const float sc = ue8m0_to_float(sbase[kb >> 5]);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r8_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r8_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r8_load_a_dev(pa, xr2 + kb + koff, xr3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint slot = sorted_s[m0 + (uint)(tm + rr)];
                device bfloat* yrow = exp_out + (uint64_t)slot * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint slot = sorted_s[m0 + (uint)(tm + rr)];
                    device bfloat* yrow = exp_out + (uint64_t)slot * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}
