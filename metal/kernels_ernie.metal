#include "common.metal"

// ============================================================================
// kernels_ernie.metal — Bare-Metal Metal 4.1 Kernels for ERNIE-5.5-Flash-Preview
// Native MXFP4 routed experts + Blockwise [128,128] FP8 E4M3 + mHC + HCA + MLA-DSA
// ============================================================================

// --- 1. Utility & Embedding ---

struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t num_pages;
    uint32_t num_tgs;
};

kernel void first_touch_stripe(
    device uint64_t* buf              [[buffer(0)]],
    constant FirstTouchParams& p      [[buffer(1)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint stg = stripe_tile_id(tgid, p.num_tgs);
    uint page = stg * 256u + tid;
    if (page < p.num_pages) {
        uint64_t idx = (uint64_t)page * 2048ull; // 16384 B / 8 B = 2048 uint64s
        if (idx < p.num_u64) buf[idx] = 0ull;
    }
}

struct EmbedParams {
    uint32_t B;
    uint32_t H;
    uint32_t hc_mult;
};

kernel void embed_broadcast_hc4(
    device const int32_t* token_ids [[buffer(0)]],
    device const bfloat* embed_w    [[buffer(1)]],
    device bfloat* out_hc           [[buffer(2)]], // [B, 4, H]
    constant EmbedParams& p         [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint tok = (uint)token_ids[b];
    uint d4 = tgid.x * 256u + tid;
    uint H4 = p.H >> 2;
    if (d4 >= H4) return;
    bfloat4 v = ((device const bfloat4*)(embed_w + (uint64_t)tok * p.H))[d4];
    uint64_t base = (uint64_t)b * p.hc_mult * p.H;
    for (uint s = 0u; s < p.hc_mult; ++s) {
        ((device bfloat4*)(out_hc + base + (uint64_t)s * p.H))[d4] = v;
    }
}

struct RmsNormParams {
    uint32_t B;
    uint32_t D;
    float eps;
};

kernel void rms_norm_bf16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xp = X + (uint64_t)b * p.D;
    device bfloat* yp = Y + (uint64_t)b * p.D;
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = (float)xp[d];
        ss += v * v;
    }
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / (float)p.D + p.eps);
    for (uint d = tid; d < p.D; d += 256u) {
        yp[d] = (bfloat)((float)xp[d] * inv * (float)W[d]);
    }
}

struct ElemParams {
    uint32_t n;
};

kernel void vec_add_bf16(
    device bfloat* dst       [[buffer(0)]],
    device const bfloat* src [[buffer(1)]],
    constant ElemParams& p   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i + 3u < p.n) {
        bfloat4 a = *(device const bfloat4*)(dst + i);
        bfloat4 b = *(device const bfloat4*)(src + i);
        *(device bfloat4*)(dst + i) = bfloat4(float4(a) + float4(b));
    } else if (i < p.n) {
        for (uint k = i; k < p.n; ++k) dst[k] = (bfloat)((float)dst[k] + (float)src[k]);
    }
}

kernel void mul_sigmoid_bf16(
    device bfloat* dst        [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    constant ElemParams& p    [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i + 3u < p.n) {
        float4 a = float4(*(device const bfloat4*)(dst + i));
        float4 g = float4(*(device const bfloat4*)(gate + i));
        float4 s = float4(sigmoid_f32(g.x), sigmoid_f32(g.y), sigmoid_f32(g.z), sigmoid_f32(g.w));
        *(device bfloat4*)(dst + i) = bfloat4(a * s);
    } else if (i < p.n) {
        for (uint k = i; k < p.n; ++k) dst[k] = (bfloat)((float)dst[k] * sigmoid_f32((float)gate[k]));
    }
}

// Tap mean over the 4 mHC streams for DSpark target_layer_ids [40, 41, 42]
struct TapMeanParams {
    uint32_t B;
    uint32_t H;
    uint32_t dst_stride; // 3 * 4096 = 12288
    uint32_t dst_col_off; // 0, 4096, or 8192
};

kernel void copy_mean_hc4(
    device const bfloat* x_hc [[buffer(0)]], // [B, 4, H]
    device bfloat* dst        [[buffer(1)]], // [B, 3*H]
    constant TapMeanParams& p [[buffer(2)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint d4 = tgid.x * 256u + tid;
    if (d4 >= (p.H >> 2)) return;
    device const bfloat* xb = x_hc + (uint64_t)b * 4u * p.H;
    float4 s = float4(((device const bfloat4*)(xb + 0u * p.H))[d4])
             + float4(((device const bfloat4*)(xb + 1u * p.H))[d4])
             + float4(((device const bfloat4*)(xb + 2u * p.H))[d4])
             + float4(((device const bfloat4*)(xb + 3u * p.H))[d4]);
    ((device bfloat4*)(dst + (uint64_t)b * p.dst_stride + p.dst_col_off))[d4] = bfloat4(s * 0.25f);
}

// ============================================================================
// 2. Manifold Hyper-Connections (mHC, hc_mult=4, iters=20, eps=1e-6)
// ============================================================================

struct MhcParams {
    uint32_t B;
    uint32_t H;       // 4096
    uint32_t iters;   // 20
    float eps;        // 1e-6
};

// Stage 1 (split-K=4 -> 100 TGs across all 80 M5 Ultra GPU cores!): Grid = (25, 4 * B), TG = (256)
// tgid.y = b * 4 + sk; writes 4 partials per row into mixes_part[(b*25 + row)*4 + sk]
kernel void mhc_mix_proj_f32(
    device const bfloat* x_hc  [[buffer(0)]], // [B, 4, H]
    device const float* fn     [[buffer(1)]], // [24, 4*H]
    device float* mixes_part   [[buffer(2)]], // [B, 25, 4] (row 24 = sum_sq partials)
    constant MhcParams& p      [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y >> 2;
    uint sk = tgid.y & 3u;
    if (b >= p.B) return;
    uint flat_dim = p.H * 4u;
    uint chunk4 = (flat_dim >> 2) >> 2; // 1024 float4s per split-K
    uint i_start = sk * chunk4;
    uint i_end = i_start + chunk4;
    device const bfloat4* xf = (device const bfloat4*)(x_hc + (uint64_t)b * flat_dim);
    threadgroup float sbuf[8];

    if (tgid.x == 24u) {
        float ss = 0.0f;
        for (uint i = i_start + tid; i < i_end; i += 256u) {
            float4 v = float4(xf[i]);
            ss += dot(v, v);
        }
        ss = block_sum<256>(ss, sbuf, lane, sg);
        if (tid == 0u) {
            mixes_part[((uint64_t)b * 25u + 24u) * 4u + sk] = ss;
        }
    } else {
        uint row = tgid.x;
        device const float4* wf = (device const float4*)(fn + (uint64_t)row * flat_dim);
        float acc = 0.0f;
        for (uint i = i_start + tid; i < i_end; i += 256u) {
            acc += dot(float4(xf[i]), wf[i]);
        }
        acc = block_sum<256>(acc, sbuf, lane, sg);
        if (tid == 0u) {
            mixes_part[((uint64_t)b * 25u + row) * 4u + sk] = acc;
        }
    }
}

// Stage 2: Grid = (B), TG = (256)
// Reduces 4 split-K partials + exact 20-iter Sinkhorn-Knopp + collapse + fused RMSNorm
kernel void mhc_sinkhorn_collapse_norm(
    device const bfloat* x_hc    [[buffer(0)]], // [B, 4, H]
    device const float* mixes_p  [[buffer(1)]], // [B, 25, 4]
    device const float* scale    [[buffer(2)]], // [3] (pre, post, res)
    device const float* base     [[buffer(3)]], // [24]
    device const bfloat* norm_w  [[buffer(4)]], // [H]
    device bfloat* out_normed    [[buffer(5)]], // [B, H]
    device float* post_out       [[buffer(6)]], // [B, 4]
    device float* comb_out       [[buffer(7)]], // [B, 16]
    constant MhcParams& p        [[buffer(8)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;

    threadgroup float pre_s[4];
    threadgroup float mix_red[24];
    threadgroup float sbuf[8];

    if (sg == 0u) {
        device const float4* mp4 = (device const float4*)(mixes_p + (uint64_t)b * 25u * 4u);
        float4 p_val = (lane < 25u) ? mp4[lane] : float4(0.0f);
        float red = p_val.x + p_val.y + p_val.z + p_val.w;
        float tot_ss = simd_broadcast(red, 24u);
        float ir = 1.0f / (sqrt(tot_ss / (float)(p.H * 4u)) + p.eps);
        float m_scaled = red * ir;

        const float pre_scale  = scale[0];
        const float post_scale = scale[1];
        const float comb_scale = scale[2];
        const float eps = p.eps;

        device float* po = post_out + (uint64_t)b * 4u;
        device float* co = comb_out + (uint64_t)b * 16u;

        const float active = (lane < 4u) ? 1.0f : 0.0f;
        const uint llane = min(lane, 3u);

        float pre_z  = simd_shuffle(m_scaled, llane)      * pre_scale + base[llane];
        float post_z = simd_shuffle(m_scaled, 4u + llane) * post_scale + base[4u + llane];
        float pre_v  = 1.0f / (1.0f + metal::precise::exp(-pre_z)) + eps;
        float post_v = 2.0f / (1.0f + metal::precise::exp(-post_z));

        if (lane < 4u) {
            pre_s[lane] = pre_v;
            po[lane] = post_v;
        }

        float4 m4 = float4(simd_shuffle(m_scaled, 8u + llane*4u),
                           simd_shuffle(m_scaled, 8u + llane*4u + 1u),
                           simd_shuffle(m_scaled, 8u + llane*4u + 2u),
                           simd_shuffle(m_scaled, 8u + llane*4u + 3u));
        float4 b4 = *(device const float4*)(base + 8u + llane * 4u);
        float4 v = (m4 * comb_scale + b4) * active;

        float row_max = max(max(v.x, v.y), max(v.z, v.w));
        float4 e = float4(
            metal::precise::exp(v.x - row_max),
            metal::precise::exp(v.y - row_max),
            metal::precise::exp(v.z - row_max),
            metal::precise::exp(v.w - row_max)
        ) * active;
        float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + eps)) + eps * active;

        // Initial column normalization
        float4 col_inv = 1.0f / (float4(
            simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)
        ) + eps);
        r *= col_inv;

        for (uint iter = 1u; iter < p.iters; ++iter) {
            r *= (1.0f / (r.x + r.y + r.z + r.w + eps)) * active;
            col_inv = 1.0f / (float4(
                simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)
            ) + eps);
            r *= col_inv;
        }

        if (lane < 4u) {
            *(device float4*)(co + lane * 4u) = r;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p0 = pre_s[0], p1 = pre_s[1], p2 = pre_s[2], p3 = pre_s[3];
    device const bfloat* xb = x_hc + (uint64_t)b * 4u * p.H;
    device const bfloat4* x0 = (device const bfloat4*)(xb + 0u * p.H);
    device const bfloat4* x1 = (device const bfloat4*)(xb + 1u * p.H);
    device const bfloat4* x2 = (device const bfloat4*)(xb + 2u * p.H);
    device const bfloat4* x3 = (device const bfloat4*)(xb + 3u * p.H);

    // Collapse to bf16, store in out_normed temporarily, accumulate sum_sq for fused RMSNorm
    device bfloat4* out4 = (device bfloat4*)(out_normed + (uint64_t)b * p.H);
    uint H4 = p.H >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 res = fma(float4(p0), float4(x0[i]),
                     fma(float4(p1), float4(x1[i]),
                     fma(float4(p2), float4(x2[i]), float4(p3) * float4(x3[i]))));
        bfloat4 bf = bfloat4(res);
        out4[i] = bf;
        float4 rf = float4(bf);
        ss += dot(rf, rf);
    }

    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / (float)p.H + p.eps);
    device const bfloat4* nw4 = (device const bfloat4*)norm_w;

    for (uint i = tid; i < H4; i += 256u) {
        float4 rf = float4(out4[i]);
        out4[i] = bfloat4(rf * inv * float4(nw4[i]));
    }
}

// mHC Expand: Grid = (H/1024, B) -> (4, B), TG = (256)
// x_new[s] = bf16(post[s] * branch + sum_k comb[k, s] * x_old[k])
kernel void mhc_expand_bf16(
    device const bfloat* branch [[buffer(0)]], // [B, H]
    device const bfloat* x_old  [[buffer(1)]], // [B, 4, H]
    device const float* post    [[buffer(2)]], // [B, 4]
    device const float* comb    [[buffer(3)]], // [B, 16]
    device bfloat* x_new        [[buffer(4)]], // [B, 4, H]
    constant MhcParams& p       [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint d4 = tgid.x * 256u + tid;
    uint H4 = p.H >> 2;
    if (d4 >= H4) return;

    device const bfloat* xo = x_old + (uint64_t)b * 4u * p.H;
    device bfloat* xn = x_new + (uint64_t)b * 4u * p.H;
    float4 br = float4(((device const bfloat4*)(branch + (uint64_t)b * p.H))[d4]);
    float4 x0 = float4(((device const bfloat4*)(xo + 0u * p.H))[d4]);
    float4 x1 = float4(((device const bfloat4*)(xo + 1u * p.H))[d4]);
    float4 x2 = float4(((device const bfloat4*)(xo + 2u * p.H))[d4]);
    float4 x3 = float4(((device const bfloat4*)(xo + 3u * p.H))[d4]);

    device const float* po = post + (uint64_t)b * 4u;
    device const float* co = comb + (uint64_t)b * 16u;

    // comb.T @ residual -> for output stream s, sum_k comb[k*4 + s] * x_k
    for (uint s = 0u; s < 4u; ++s) {
        float4 y = po[s] * br
                 + co[0u * 4u + s] * x0
                 + co[1u * 4u + s] * x1
                 + co[2u * 4u + s] * x2
                 + co[3u * 4u + s] * x3;
        ((device bfloat4*)(xn + (uint64_t)s * p.H))[d4] = bfloat4(y);
    }
}

// Final HyperHead contract + model.norm -> F32 [B, H] (for FP32 lm_head!)
// Grid = (B), TG = (256)
kernel void mhc_head_contract_norm(
    device const bfloat* x_hc   [[buffer(0)]], // [B, 4, H]
    device const float* fn      [[buffer(1)]], // [4, 4*H]
    device const float* scale   [[buffer(2)]], // [1]
    device const float* base    [[buffer(3)]], // [4]
    device const bfloat* norm_w [[buffer(4)]], // [H]
    device float* out_f32       [[buffer(5)]], // [B, H]
    constant MhcParams& p       [[buffer(6)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint flat_dim = p.H * 4u;
    uint flat_dim4 = flat_dim >> 2;
    device const bfloat4* xf = (device const bfloat4*)(x_hc + (uint64_t)b * flat_dim);
    threadgroup float sbuf[8];
    threadgroup float pre_s[4];

    // HyperHead uses mx.fast.rms_norm (eps INSIDE sqrt!)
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
    device const bfloat* xb = x_hc + (uint64_t)b * flat_dim;
    device const bfloat4* x0 = (device const bfloat4*)(xb + 0u * p.H);
    device const bfloat4* x1 = (device const bfloat4*)(xb + 1u * p.H);
    device const bfloat4* x2 = (device const bfloat4*)(xb + 2u * p.H);
    device const bfloat4* x3 = (device const bfloat4*)(xb + 3u * p.H);
    device float4* out4 = (device float4*)(out_f32 + (uint64_t)b * p.H);
    uint H4 = p.H >> 2;

    float ss_h = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 res = p0 * float4(x0[i]) + p1 * float4(x1[i]) + p2 * float4(x2[i]) + p3 * float4(x3[i]);
        // Match HyperHead returning bf16 before final model.norm
        float4 bf = float4(bfloat4(res));
        out4[i] = bf;
        ss_h += dot(bf, bf);
    }
    ss_h = block_sum<256>(ss_h, sbuf, lane, sg);
    float inv_h = rsqrt(ss_h / (float)p.H + p.eps);
    device const bfloat4* nw4 = (device const bfloat4*)norm_w;
    for (uint i = tid; i < H4; i += 256u) {
        // model.norm outputs bf16, then cast to f32 for lm_head
        float4 y = out4[i] * inv_h * float4(nw4[i]);
        out4[i] = float4(bfloat4(y));
    }
}

// ============================================================================
// 3. Blockwise [128, 128] FP8 E4M3FN GEMV & Batched GEMV (UltraFusion Striped!)
// ============================================================================

struct Fp8GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;   // (K + 127) >> 7
    uint32_t groups; // 1 normally, 8 for HCA wo_a
    uint32_t flags;  // bit0: mul_sigmoid(aux), bit1: add(aux)
};

// B=1 UltraFusion-striped 16-byte vectorized FP8 GEMV: 2 simdgroups x 4 rows = 8 rows/TG
// 8 lanes per 128-element scale block -> 32 lanes cover 512 elements per iter with single uint4 loads!
// Grid = (ceil(N/8), 1), TG = (64)
kernel void gemv_fp8_b1(
    device const bfloat* X   [[buffer(0)]], // [groups*K]
    device const uchar* W    [[buffer(1)]], // [N, K]
    device const float* S    [[buffer(2)]], // [ceil(N/128), n_kb]
    device const bfloat* aux [[buffer(3)]], // optional gate (bit0) or add_src (bit1)
    device bfloat* Y         [[buffer(4)]], // [N]
    constant Fp8GemvParams& p [[buffer(5)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb;
    uint r1 = min(rb + 1u, p.N - 1u);
    uint r2 = min(rb + 2u, p.N - 1u);
    uint r3 = min(rb + 3u, p.N - 1u);

    device const float* s_row = S + (uint64_t)(r0 >> 7) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;
    device const uchar* w1 = W + (uint64_t)r1 * p.K;
    device const uchar* w2 = W + (uint64_t)r2 * p.K;
    device const uchar* w3 = W + (uint64_t)r3 * p.K;

    uint x_off = 0u;
    if (p.groups > 1u) {
        uint rows_per_g = p.N / p.groups;
        x_off = (r0 / rows_per_g) * p.K;
    }
    device const bfloat* xp = X + x_off;

    uint sub_blk = lane >> 3;         // 0..3 (which 128-elem scale block)
    uint sub_off = (lane & 7u) << 4;  // 0, 16, ..., 112
    uint l_col = (sub_blk << 7) + sub_off;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        float sc = s_row[(kb >> 7) + sub_blk];
        ulong2 xu0 = *(device const ulong2*)(xp + col);
        ulong2 xu1 = *(device const ulong2*)(xp + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xu0.x));
        float4 x1 = float4(as_type<bfloat4>(xu0.y));
        float4 x2 = float4(as_type<bfloat4>(xu1.x));
        float4 x3 = float4(as_type<bfloat4>(xu1.y));

        uint4 vw0 = *(device const uint4*)(w0 + col);
        uint4 vw1 = *(device const uint4*)(w1 + col);
        uint4 vw2 = *(device const uint4*)(w2 + col);
        uint4 vw3 = *(device const uint4*)(w3 + col);

        float d0 = dot(fp8_unpack4(vw0.x), x0) + dot(fp8_unpack4(vw0.y), x1)
                 + dot(fp8_unpack4(vw0.z), x2) + dot(fp8_unpack4(vw0.w), x3);
        float d1 = dot(fp8_unpack4(vw1.x), x0) + dot(fp8_unpack4(vw1.y), x1)
                 + dot(fp8_unpack4(vw1.z), x2) + dot(fp8_unpack4(vw1.w), x3);
        float d2 = dot(fp8_unpack4(vw2.x), x0) + dot(fp8_unpack4(vw2.y), x1)
                 + dot(fp8_unpack4(vw2.z), x2) + dot(fp8_unpack4(vw2.w), x3);
        float d3 = dot(fp8_unpack4(vw3.x), x0) + dot(fp8_unpack4(vw3.y), x1)
                 + dot(fp8_unpack4(vw3.z), x2) + dot(fp8_unpack4(vw3.w), x3);

        a0 = fma(d0, sc, a0);
        a1 = fma(d1, sc, a1);
        a2 = fma(d2, sc, a2);
        a3 = fma(d3, sc, a3);
    }

    float o0 = simd_sum(a0);
    float o1 = simd_sum(a1);
    float o2 = simd_sum(a2);
    float o3 = simd_sum(a3);
    if (lane == 0u) {
        if (p.flags & 1u) {
            o0 = (float)(bfloat)o0 * sigmoid_f32((float)aux[r0]);
            o1 = (float)(bfloat)o1 * sigmoid_f32((float)aux[r1]);
            o2 = (float)(bfloat)o2 * sigmoid_f32((float)aux[r2]);
            o3 = (float)(bfloat)o3 * sigmoid_f32((float)aux[r3]);
        } else if (p.flags & 2u) {
            o0 = (float)(bfloat)o0 + (float)aux[r0];
            o1 = (float)(bfloat)o1 + (float)aux[r1];
            o2 = (float)(bfloat)o2 + (float)aux[r2];
            o3 = (float)(bfloat)o3 + (float)aux[r3];
        }
        Y[r0] = (bfloat)o0;
        if (rb + 1u < p.N) Y[r1] = (bfloat)o1;
        if (rb + 2u < p.N) Y[r2] = (bfloat)o2;
        if (rb + 3u < p.N) Y[r3] = (bfloat)o3;
    }
}

// Dedicated B=1 16-byte vectorized Fused FP8 Gate + Up + SiTU (zero [8] reg spill!)
// Grid = (ceil(N/4), 1), TG = (64)
kernel void gemv_fp8_gate_up_situ_b1(
    device const bfloat* X   [[buffer(0)]], // [K]
    device const uchar* Wg   [[buffer(1)]], // [N, K]
    device const float* Sg   [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]], // [N, K]
    device const float* Su   [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]], // [N]
    constant Fp8GemvParams& p [[buffer(6)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint s_idx = (r0 >> 7) * p.n_kb;
    device const float* sg_row = Sg + s_idx;
    device const float* su_row = Su + s_idx;
    device const uchar* wg0 = Wg + (uint64_t)r0 * p.K;
    device const uchar* wg1 = Wg + (uint64_t)r1 * p.K;
    device const uchar* wu0 = Wu + (uint64_t)r0 * p.K;
    device const uchar* wu1 = Wu + (uint64_t)r1 * p.K;

    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint si = (kb >> 7) + sub_blk;
        float scg = sg_row[si], scu = su_row[si];
        ulong2 xu0 = *(device const ulong2*)(X + col);
        ulong2 xu1 = *(device const ulong2*)(X + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
        float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));

        uint4 vg0 = *(device const uint4*)(wg0 + col);
        uint4 vg1 = *(device const uint4*)(wg1 + col);
        uint4 vu0 = *(device const uint4*)(wu0 + col);
        uint4 vu1 = *(device const uint4*)(wu1 + col);

        float dg0 = dot(fp8_unpack4(vg0.x), x0) + dot(fp8_unpack4(vg0.y), x1)
                  + dot(fp8_unpack4(vg0.z), x2) + dot(fp8_unpack4(vg0.w), x3);
        float dg1 = dot(fp8_unpack4(vg1.x), x0) + dot(fp8_unpack4(vg1.y), x1)
                  + dot(fp8_unpack4(vg1.z), x2) + dot(fp8_unpack4(vg1.w), x3);
        float du0 = dot(fp8_unpack4(vu0.x), x0) + dot(fp8_unpack4(vu0.y), x1)
                  + dot(fp8_unpack4(vu0.z), x2) + dot(fp8_unpack4(vu0.w), x3);
        float du1 = dot(fp8_unpack4(vu1.x), x0) + dot(fp8_unpack4(vu1.y), x1)
                  + dot(fp8_unpack4(vu1.z), x2) + dot(fp8_unpack4(vu1.w), x3);

        ag0 = fma(dg0, scg, ag0); ag1 = fma(dg1, scg, ag1);
        au0 = fma(du0, scu, au0); au1 = fma(du1, scu, au1);
    }

    float og0 = (float)(bfloat)simd_sum(ag0), og1 = (float)(bfloat)simd_sum(ag1);
    float ou0 = (float)(bfloat)simd_sum(au0), ou1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        Y[r0] = (bfloat)situ_f32(ou0, og0);
        if (rb + 1u < p.N) Y[r1] = (bfloat)situ_f32(ou1, og1);
    }
}

// Compile-time unrolled ZERO-SPILL helper for gemv_fp8_mb (ALL accumulators stay in registers!)
template <uint NB>
inline void gemv_fp8_mb_unrolled(
    device const bfloat* X,
    device const uchar* w0, device const uchar* w1,
    device const float* s_row,
    device const bfloat* aux, device bfloat* Y,
    uint b0, uint r0, uint r1, uint rb, uint x_stride, uint x_off,
    constant Fp8GemvParams& p, uint lane
) {
    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float a0[NB];
    float a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        float sc = s_row[(kb >> 7) + sub_blk];
        uint4 vw0 = *(device const uint4*)(w0 + col);
        uint4 vw1 = *(device const uint4*)(w1 + col);
        float4 f0a = fp8_unpack4(vw0.x) * sc, f0b = fp8_unpack4(vw0.y) * sc;
        float4 f0c = fp8_unpack4(vw0.z) * sc, f0d = fp8_unpack4(vw0.w) * sc;
        float4 f1a = fp8_unpack4(vw1.x) * sc, f1b = fp8_unpack4(vw1.y) * sc;
        float4 f1c = fp8_unpack4(vw1.z) * sc, f1d = fp8_unpack4(vw1.w) * sc;

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * x_stride + x_off + col;
            ulong2 xu0 = *(device const ulong2*)(xp);
            ulong2 xu1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
            float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
            a0[i] += dot(f0a, x0) + dot(f0b, x1) + dot(f0c, x2) + dot(f0d, x3);
            a1[i] += dot(f1a, x0) + dot(f1b, x1) + dot(f1c, x2) + dot(f1d, x3);
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]);
        float o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t row_off = (uint64_t)(b0 + i) * p.N;
            if (p.flags & 1u) {
                o0 = (float)(bfloat)o0 * sigmoid_f32((float)aux[row_off + r0]);
                o1 = (float)(bfloat)o1 * sigmoid_f32((float)aux[row_off + r1]);
            } else if (p.flags & 2u) {
                o0 = (float)(bfloat)o0 + (float)aux[row_off + r0];
                o1 = (float)(bfloat)o1 + (float)aux[row_off + r1];
            }
            Y[row_off + r0] = (bfloat)o0;
            if (rb + 1u < p.N) Y[row_off + r1] = (bfloat)o1;
        }
    }
}

// Ultra-fast ZERO-SPILL Batched FP8 GEMV for B = 2..8 (compile-time unrolled per NB!)
// Grid = (ceil(N/4), ceil(B/8)), TG = (64)
kernel void gemv_fp8_mb(
    device const bfloat* X   [[buffer(0)]], // [B, groups*K]
    device const uchar* W    [[buffer(1)]], // [N, K]
    device const float* S    [[buffer(2)]], // [ceil(N/128), n_kb]
    device const bfloat* aux [[buffer(3)]], // optional gate (bit0) or add_src (bit1)
    device bfloat* Y         [[buffer(4)]], // [B, N]
    constant Fp8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const float* s_row = S + (uint64_t)(r0 >> 7) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;
    device const uchar* w1 = W + (uint64_t)r1 * p.K;

    uint x_stride = p.groups * p.K;
    uint x_off = 0u;
    if (p.groups > 1u) {
        uint rows_per_g = p.N / p.groups;
        x_off = (r0 / rows_per_g) * p.K;
    }

    switch (nb) {
        case 1u: gemv_fp8_mb_unrolled<1u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 2u: gemv_fp8_mb_unrolled<2u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 3u: gemv_fp8_mb_unrolled<3u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 4u: gemv_fp8_mb_unrolled<4u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 5u: gemv_fp8_mb_unrolled<5u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 6u: gemv_fp8_mb_unrolled<6u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 7u: gemv_fp8_mb_unrolled<7u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        default: gemv_fp8_mb_unrolled<8u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
    }
}

template <uint NB>
inline void gemv_fp8_gu_situ_unrolled(
    device const bfloat* X,
    device const uchar* wg0, device const uchar* wg1, device const float* sg_row,
    device const uchar* wu0, device const uchar* wu1, device const float* su_row,
    device bfloat* Y, uint b0, uint r0, uint r1, uint rb,
    constant Fp8GemvParams& p, uint lane
) {
    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float g0[NB], g1[NB], u0[NB], u1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { g0[i]=0; g1[i]=0; u0[i]=0; u1[i]=0; }

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint si = (kb >> 7) + sub_blk;
        float scg = sg_row[si], scu = su_row[si];
        uint4 vg0 = *(device const uint4*)(wg0 + col), vg1 = *(device const uint4*)(wg1 + col);
        uint4 vu0 = *(device const uint4*)(wu0 + col), vu1 = *(device const uint4*)(wu1 + col);
        float4 fg0a=fp8_unpack4(vg0.x)*scg, fg0b=fp8_unpack4(vg0.y)*scg, fg0c=fp8_unpack4(vg0.z)*scg, fg0d=fp8_unpack4(vg0.w)*scg;
        float4 fg1a=fp8_unpack4(vg1.x)*scg, fg1b=fp8_unpack4(vg1.y)*scg, fg1c=fp8_unpack4(vg1.z)*scg, fg1d=fp8_unpack4(vg1.w)*scg;
        float4 fu0a=fp8_unpack4(vu0.x)*scu, fu0b=fp8_unpack4(vu0.y)*scu, fu0c=fp8_unpack4(vu0.z)*scu, fu0d=fp8_unpack4(vu0.w)*scu;
        float4 fu1a=fp8_unpack4(vu1.x)*scu, fu1b=fp8_unpack4(vu1.y)*scu, fu1c=fp8_unpack4(vu1.z)*scu, fu1d=fp8_unpack4(vu1.w)*scu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
            ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
            float4 x0=float4(as_type<bfloat4>(xu0.x)), x1=float4(as_type<bfloat4>(xu0.y));
            float4 x2=float4(as_type<bfloat4>(xu1.x)), x3=float4(as_type<bfloat4>(xu1.y));
            g0[i] += dot(fg0a,x0)+dot(fg0b,x1)+dot(fg0c,x2)+dot(fg0d,x3);
            g1[i] += dot(fg1a,x0)+dot(fg1b,x1)+dot(fg1c,x2)+dot(fg1d,x3);
            u0[i] += dot(fu0a,x0)+dot(fu0b,x1)+dot(fu0c,x2)+dot(fu0d,x3);
            u1[i] += dot(fu1a,x0)+dot(fu1b,x1)+dot(fu1c,x2)+dot(fu1d,x3);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og0=(float)(bfloat)simd_sum(g0[i]), og1=(float)(bfloat)simd_sum(g1[i]);
        float ou0=(float)(bfloat)simd_sum(u0[i]), ou1=(float)(bfloat)simd_sum(u1[i]);
        if (lane == 0u) {
            device bfloat* yb = Y + (uint64_t)(b0 + i) * p.N;
            yb[r0] = (bfloat)situ_f32(ou0, og0);
            if (rb + 1u < p.N) yb[r1] = (bfloat)situ_f32(ou1, og1);
        }
    }
}

// Fused FP8 Gate + Up + SiTU (compile-time unrolled zero-spill for B=2..8!)
// Grid = (ceil(N/4), ceil(B/4)), TG = (64)
kernel void gemv_fp8_gate_up_situ_mb(
    device const bfloat* X   [[buffer(0)]], // [B, K]
    device const uchar* Wg   [[buffer(1)]], // [N, K] gate
    device const float* Sg   [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]], // [N, K] up
    device const float* Su   [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]], // [B, N]
    constant Fp8GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint s_idx = (r0 >> 7) * p.n_kb;
    device const float* sg_row = Sg + s_idx;
    device const float* su_row = Su + s_idx;
    device const uchar* wg0 = Wg + (uint64_t)r0 * p.K;
    device const uchar* wg1 = Wg + (uint64_t)r1 * p.K;
    device const uchar* wu0 = Wu + (uint64_t)r0 * p.K;
    device const uchar* wu1 = Wu + (uint64_t)r1 * p.K;

    switch (nb) {
        case 1u: gemv_fp8_gu_situ_unrolled<1u>(X, wg0, wg1, sg_row, wu0, wu1, su_row, Y, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_fp8_gu_situ_unrolled<2u>(X, wg0, wg1, sg_row, wu0, wu1, su_row, Y, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_fp8_gu_situ_unrolled<3u>(X, wg0, wg1, sg_row, wu0, wu1, su_row, Y, b0, r0, r1, rb, p, lane); break;
        default: gemv_fp8_gu_situ_unrolled<4u>(X, wg0, wg1, sg_row, wu0, wu1, su_row, Y, b0, r0, r1, rb, p, lane); break;
    }
}

// ============================================================================
// 4. BF16 GEMV (Compressor F32, Indexer, MultiRouter, LM Head + MultiMax)
// ============================================================================

struct Bf16GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: in_is_f32, bit2: apply_multimax
};

// Dedicated B=1 UltraFusion-striped BF16 GEMV (zero [8] reg spill; handles compressor, indexer & lm_head!)
// Grid = (ceil(N/8), 1), TG = (64)
kernel void gemv_bf16_b1(
    device const uchar* X_raw [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]], // [N, K]
    device uchar* Y_raw       [[buffer(2)]],
    device const float* mm_r  [[buffer(3)]],
    device const float* mm_t  [[buffer(4)]],
    constant Bf16GemvParams& p [[buffer(5)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    bool in_f32 = (p.flags & 2u) != 0u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        float4 xa, xb;
        if (in_f32) {
            device const float* xp = (device const float*)X_raw + k;
            xa = *(device const float4*)(xp);
            xb = *(device const float4*)(xp + 4u);
        } else {
            ulong2 vx = *(device const ulong2*)((device const bfloat*)X_raw + k);
            xa = float4(as_type<bfloat4>(vx.x));
            xb = float4(as_type<bfloat4>(vx.y));
        }
        ulong2 vw0 = *(device const ulong2*)(w0 + k);
        ulong2 vw1 = *(device const ulong2*)(w1 + k);
        ulong2 vw2 = *(device const ulong2*)(w2 + k);
        ulong2 vw3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(vw0.x)), xa) + dot(float4(as_type<bfloat4>(vw0.y)), xb);
        a1 += dot(float4(as_type<bfloat4>(vw1.x)), xa) + dot(float4(as_type<bfloat4>(vw1.y)), xb);
        a2 += dot(float4(as_type<bfloat4>(vw2.x)), xa) + dot(float4(as_type<bfloat4>(vw2.y)), xb);
        a3 += dot(float4(as_type<bfloat4>(vw3.x)), xa) + dot(float4(as_type<bfloat4>(vw3.y)), xb);
    }

    float vals[4] = { simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3) };
    if (lane == 0u) {
        if (p.flags & 4u) {
            float r_mm0 = mm_r[0], r_mm1 = mm_r[1], r_mm2 = mm_r[2], r_mm3 = mm_r[3];
            float t_mm0 = mm_t[0], t_mm1 = mm_t[1], t_mm2 = mm_t[2], t_mm3 = mm_t[3];
            for (uint j = 0u; j < 4u; ++j) {
                float x = vals[j];
                float d0 = max(r_mm0 - x, 0.0f), d1 = max(x - r_mm1, 0.0f);
                float d2 = max(r_mm2 - x, 0.0f), d3 = max(x - r_mm3, 0.0f);
                vals[j] = x + t_mm0 * d0 + t_mm1 * d1 + t_mm2 * d2 * d2 + t_mm3 * d3 * d3;
            }
        }
        if (p.flags & 1u) {
            device bfloat* yb = (device bfloat*)Y_raw;
            yb[r0] = (bfloat)vals[0];
            if (rb + 1u < p.N) yb[r1] = (bfloat)vals[1];
            if (rb + 2u < p.N) yb[r2] = (bfloat)vals[2];
            if (rb + 3u < p.N) yb[r3] = (bfloat)vals[3];
        } else {
            device float* yf = (device float*)Y_raw;
            yf[r0] = vals[0];
            if (rb + 1u < p.N) yf[r1] = vals[1];
            if (rb + 2u < p.N) yf[r2] = vals[2];
            if (rb + 3u < p.N) yf[r3] = vals[3];
        }
    }
}

template <uint NB>
inline void gemv_bf16_mb_unrolled(
    device const uchar* X_raw,
    device const bfloat* w0, device const bfloat* w1,
    device uchar* Y_raw, device const float* mm_r, device const float* mm_t,
    uint b0, uint r0, uint r1, uint rb,
    constant Bf16GemvParams& p, uint lane
) {
    bool in_f32 = (p.flags & 2u) != 0u;
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 vw0 = *(device const ulong2*)(w0 + k);
        ulong2 vw1 = *(device const ulong2*)(w1 + k);
        float4 f0a = float4(as_type<bfloat4>(vw0.x)), f0b = float4(as_type<bfloat4>(vw0.y));
        float4 f1a = float4(as_type<bfloat4>(vw1.x)), f1b = float4(as_type<bfloat4>(vw1.y));
        if (in_f32) {
            device const float* Xf = (device const float*)X_raw;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const float* xp = Xf + (uint64_t)(b0 + i) * p.K + k;
                float4 xa = *(device const float4*)(xp), xb = *(device const float4*)(xp + 4u);
                a0[i] += dot(f0a, xa) + dot(f0b, xb);
                a1[i] += dot(f1a, xa) + dot(f1b, xb);
            }
        } else {
            device const bfloat* Xb = (device const bfloat*)X_raw;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                ulong2 vx = *(device const ulong2*)(Xb + (uint64_t)(b0 + i) * p.K + k);
                float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
                a0[i] += dot(f0a, xa) + dot(f0b, xb);
                a1[i] += dot(f1a, xa) + dot(f1b, xb);
            }
        }
    }

    bool out_bf16 = (p.flags & 1u) != 0u;
    bool use_mm = (p.flags & 4u) != 0u;
    float r_mm0=0, r_mm1=0, r_mm2=0, r_mm3=0, t_mm0=0, t_mm1=0, t_mm2=0, t_mm3=0;
    if (use_mm) {
        r_mm0=mm_r[0]; r_mm1=mm_r[1]; r_mm2=mm_r[2]; r_mm3=mm_r[3];
        t_mm0=mm_t[0]; t_mm1=mm_t[1]; t_mm2=mm_t[2]; t_mm3=mm_t[3];
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float v0 = simd_sum(a0[i]), v1 = simd_sum(a1[i]);
        if (lane == 0u) {
            if (use_mm) {
                float d0=max(r_mm0-v0,0.0f), d1=max(v0-r_mm1,0.0f), d2=max(r_mm2-v0,0.0f), d3=max(v0-r_mm3,0.0f);
                v0 = v0 + t_mm0*d0 + t_mm1*d1 + t_mm2*d2*d2 + t_mm3*d3*d3;
                d0=max(r_mm0-v1,0.0f); d1=max(v1-r_mm1,0.0f); d2=max(r_mm2-v1,0.0f); d3=max(v1-r_mm3,0.0f);
                v1 = v1 + t_mm0*d0 + t_mm1*d1 + t_mm2*d2*d2 + t_mm3*d3*d3;
            }
            if (out_bf16) {
                device bfloat* yb = (device bfloat*)Y_raw + (uint64_t)(b0 + i) * p.N;
                yb[r0] = (bfloat)v0;
                if (rb + 1u < p.N) yb[r1] = (bfloat)v1;
            } else {
                device float* yf = (device float*)Y_raw + (uint64_t)(b0 + i) * p.N;
                yf[r0] = v0;
                if (rb + 1u < p.N) yf[r1] = v1;
            }
        }
    }
}

// Zero-spill compile-time unrolled BF16 GEMV for B=2..8 (2 rows/sg = 4 rows/TG -> Grid=(ceil(N/4), ceil(B/8))!)
kernel void gemv_bf16_mb(
    device const uchar* X_raw [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]], // [N, K]
    device uchar* Y_raw       [[buffer(2)]],
    device const float* mm_r  [[buffer(3)]],
    device const float* mm_t  [[buffer(4)]],
    constant Bf16GemvParams& p [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;

    switch (nb) {
        case 1u: gemv_bf16_mb_unrolled<1u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_bf16_mb_unrolled<2u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_bf16_mb_unrolled<3u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 4u: gemv_bf16_mb_unrolled<4u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 5u: gemv_bf16_mb_unrolled<5u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_bf16_mb_unrolled<6u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_bf16_mb_unrolled<7u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        default: gemv_bf16_mb_unrolled<8u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
    }
}

// Fast 2-stage Argmax over vocab [B, V] F32
struct ArgmaxParams {
    uint32_t B;
    uint32_t V;
    uint32_t n_blocks;
};

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]],
    device int32_t* blk_idx    [[buffer(2)]],
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint blk = tgid.x;
    uint stride = p.n_blocks * 256u;
    device const float* row = logits + (uint64_t)b * p.V;

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = blk * 256u + tid; i < p.V; i += stride) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }

    // SIMD reduce
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int32_t oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int32_t oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            blk_val[(uint64_t)b * p.n_blocks + blk] = best_v;
            blk_idx[(uint64_t)b * p.n_blocks + blk] = best_i;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_ids       [[buffer(2)]],
    constant ArgmaxParams& p      [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        float v = blk_val[(uint64_t)b * p.n_blocks + i];
        int32_t idx = blk_idx[(uint64_t)b * p.n_blocks + i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int32_t oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int32_t oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) out_ids[b] = best_i;
    }
}

// ============================================================================
// 5. MultiRouter (512 experts, 2 sigmoid gates, top_k=10) + MXFP4 LatentMoE
// ============================================================================

struct RouterParams {
    uint32_t B;
    uint32_t E;     // 512
    uint32_t H;     // 4096
    uint32_t top_k; // 10
};

// Dedicated B=1 MultiRouter scores (zero [8] spill, 8 rows/TG -> 64 TGs!)
// Grid = (ceil(512/8), 1), TG = (64)
kernel void multi_router_scores_b1(
    device const bfloat* X   [[buffer(0)]], // [4096]
    device const bfloat* W0  [[buffer(1)]], // [512, 4096]
    device const bfloat* W1  [[buffer(2)]], // [512, 4096]
    device float* scores_out [[buffer(3)]], // [512]
    constant RouterParams& p [[buffer(4)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 8u + sg * 4u;
    if (rb >= p.E) return;
    uint r0 = rb, r1 = min(rb+1u, p.E-1u), r2 = min(rb+2u, p.E-1u), r3 = min(rb+3u, p.E-1u);

    float s0a=0, s0b=0, s0c=0, s0d=0;
    float s1a=0, s1b=0, s1c=0, s1d=0;
    for (uint k = lane * 8u; k < p.H; k += 256u) {
        ulong2 vx = *(device const ulong2*)(X + k);
        float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
        ulong2 u0a = *(device const ulong2*)(W0 + (uint64_t)r0 * p.H + k);
        ulong2 u0b = *(device const ulong2*)(W0 + (uint64_t)r1 * p.H + k);
        ulong2 u0c = *(device const ulong2*)(W0 + (uint64_t)r2 * p.H + k);
        ulong2 u0d = *(device const ulong2*)(W0 + (uint64_t)r3 * p.H + k);
        s0a += dot(float4(as_type<bfloat4>(u0a.x)), xa) + dot(float4(as_type<bfloat4>(u0a.y)), xb);
        s0b += dot(float4(as_type<bfloat4>(u0b.x)), xa) + dot(float4(as_type<bfloat4>(u0b.y)), xb);
        s0c += dot(float4(as_type<bfloat4>(u0c.x)), xa) + dot(float4(as_type<bfloat4>(u0c.y)), xb);
        s0d += dot(float4(as_type<bfloat4>(u0d.x)), xa) + dot(float4(as_type<bfloat4>(u0d.y)), xb);

        ulong2 u1a = *(device const ulong2*)(W1 + (uint64_t)r0 * p.H + k);
        ulong2 u1b = *(device const ulong2*)(W1 + (uint64_t)r1 * p.H + k);
        ulong2 u1c = *(device const ulong2*)(W1 + (uint64_t)r2 * p.H + k);
        ulong2 u1d = *(device const ulong2*)(W1 + (uint64_t)r3 * p.H + k);
        s1a += dot(float4(as_type<bfloat4>(u1a.x)), xa) + dot(float4(as_type<bfloat4>(u1a.y)), xb);
        s1b += dot(float4(as_type<bfloat4>(u1b.x)), xa) + dot(float4(as_type<bfloat4>(u1b.y)), xb);
        s1c += dot(float4(as_type<bfloat4>(u1c.x)), xa) + dot(float4(as_type<bfloat4>(u1c.y)), xb);
        s1d += dot(float4(as_type<bfloat4>(u1d.x)), xa) + dot(float4(as_type<bfloat4>(u1d.y)), xb);
    }
    float v0 = sigmoid_f32(simd_sum(s0a)) + sigmoid_f32(simd_sum(s1a));
    float v1 = sigmoid_f32(simd_sum(s0b)) + sigmoid_f32(simd_sum(s1b));
    float v2 = sigmoid_f32(simd_sum(s0c)) + sigmoid_f32(simd_sum(s1c));
    float v3 = sigmoid_f32(simd_sum(s0d)) + sigmoid_f32(simd_sum(s1d));
    if (lane == 0u) {
        scores_out[r0] = v0;
        if (rb+1u < p.E) scores_out[r1] = v1;
        if (rb+2u < p.E) scores_out[r2] = v2;
        if (rb+3u < p.E) scores_out[r3] = v3;
    }
}

template <uint NB>
inline void multi_router_scores_unrolled(
    device const bfloat* X,
    device const bfloat* w0a, device const bfloat* w0b,
    device const bfloat* w1a, device const bfloat* w1b,
    device float* scores_out,
    uint b0, uint r0, uint r1, uint rb,
    constant RouterParams& p, uint lane
) {
    float s0a[NB], s0b[NB], s1a[NB], s1b[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { s0a[i] = 0.0f; s0b[i] = 0.0f; s1a[i] = 0.0f; s1b[i] = 0.0f; }

    for (uint k = lane * 8u; k < p.H; k += 256u) {
        ulong2 u0a = *(device const ulong2*)(w0a + k);
        ulong2 u0b = *(device const ulong2*)(w0b + k);
        ulong2 u1a = *(device const ulong2*)(w1a + k);
        ulong2 u1b = *(device const ulong2*)(w1b + k);
        float4 f0a0 = float4(as_type<bfloat4>(u0a.x)), f0a1 = float4(as_type<bfloat4>(u0a.y));
        float4 f0b0 = float4(as_type<bfloat4>(u0b.x)), f0b1 = float4(as_type<bfloat4>(u0b.y));
        float4 f1a0 = float4(as_type<bfloat4>(u1a.x)), f1a1 = float4(as_type<bfloat4>(u1a.y));
        float4 f1b0 = float4(as_type<bfloat4>(u1b.x)), f1b1 = float4(as_type<bfloat4>(u1b.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 vx = *(device const ulong2*)(X + (uint64_t)(b0 + i) * p.H + k);
            float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
            s0a[i] += dot(f0a0, xa) + dot(f0a1, xb);
            s0b[i] += dot(f0b0, xa) + dot(f0b1, xb);
            s1a[i] += dot(f1a0, xa) + dot(f1a1, xb);
            s1b[i] += dot(f1b0, xa) + dot(f1b1, xb);
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float v0 = sigmoid_f32(simd_sum(s0a[i])) + sigmoid_f32(simd_sum(s1a[i]));
        float v1 = sigmoid_f32(simd_sum(s0b[i])) + sigmoid_f32(simd_sum(s1b[i]));
        if (lane == 0u) {
            device float* dst = scores_out + (uint64_t)(b0 + i) * p.E;
            dst[r0] = v0;
            if (rb + 1u < p.E) dst[r1] = v1;
        }
    }
}

// Stage 1: scores[b, e] = sigmoid(x @ w0[e]) + sigmoid(x @ w1[e]) (compile-time unrolled zero-spill!)
// Grid = (ceil(512/4), ceil(B/8)), TG = (64)
kernel void multi_router_scores_mb(
    device const bfloat* X   [[buffer(0)]], // [B, 4096]
    device const bfloat* W0  [[buffer(1)]], // [512, 4096]
    device const bfloat* W1  [[buffer(2)]], // [512, 4096]
    device float* scores_out [[buffer(3)]], // [B, 512]
    constant RouterParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint rb = tgid.x * 4u + sg * 2u;
    if (rb >= p.E) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);

    uint r0 = rb, r1 = min(rb + 1u, p.E - 1u);
    device const bfloat* w0a = W0 + (uint64_t)r0 * p.H;
    device const bfloat* w0b = W0 + (uint64_t)r1 * p.H;
    device const bfloat* w1a = W1 + (uint64_t)r0 * p.H;
    device const bfloat* w1b = W1 + (uint64_t)r1 * p.H;

    switch (nb) {
        case 1u: multi_router_scores_unrolled<1u>(X, w0a, w0b, w1a, w1b, scores_out, b0, r0, r1, rb, p, lane); break;
        case 2u: multi_router_scores_unrolled<2u>(X, w0a, w0b, w1a, w1b, scores_out, b0, r0, r1, rb, p, lane); break;
        case 3u: multi_router_scores_unrolled<3u>(X, w0a, w0b, w1a, w1b, scores_out, b0, r0, r1, rb, p, lane); break;
        case 4u: multi_router_scores_unrolled<4u>(X, w0a, w0b, w1a, w1b, scores_out, b0, r0, r1, rb, p, lane); break;
        case 5u: multi_router_scores_unrolled<5u>(X, w0a, w0b, w1a, w1b, scores_out, b0, r0, r1, rb, p, lane); break;
        case 6u: multi_router_scores_unrolled<6u>(X, w0a, w0b, w1a, w1b, scores_out, b0, r0, r1, rb, p, lane); break;
        case 7u: multi_router_scores_unrolled<7u>(X, w0a, w0b, w1a, w1b, scores_out, b0, r0, r1, rb, p, lane); break;
        default: multi_router_scores_unrolled<8u>(X, w0a, w0b, w1a, w1b, scores_out, b0, r0, r1, rb, p, lane); break;
    }
}

// Stage 2: Exact Top-10 selection on (scores + bias), normalize, multiply by scaling_param
// Grid = (B), TG = (32)
kernel void multi_router_topk_select(
    device const float* scores       [[buffer(0)]], // [B, 512]
    device const float* bias         [[buffer(1)]], // [512]
    device const float* scale_param  [[buffer(2)]], // [512]
    device uint32_t* out_ids         [[buffer(3)]], // [B, 10]
    device float* out_weights        [[buffer(4)]], // [B, 10]
    constant RouterParams& p         [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* sc = scores + (uint64_t)b * p.E;

    // Each of 32 lanes owns 16 experts (32 * 16 = 512)
    float local_biased[16];
    float local_raw[16];
    for (uint j = 0u; j < 16u; ++j) {
        uint e = lane * 16u + j;
        float r = (e < p.E) ? sc[e] : -INFINITY;
        local_raw[j] = r;
        local_biased[j] = (e < p.E) ? (r + bias[e]) : -INFINITY;
    }

    uint32_t chosen_id[10];
    float chosen_raw[10];
    float sum_w = 0.0f;

    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = -INFINITY;
        uint be = 0xFFFFFFFFu;
        uint bj = 0u;
        for (uint j = 0u; j < 16u; ++j) {
            if (local_biased[j] > bv) {
                bv = local_biased[j];
                be = lane * 16u + j;
                bj = j;
            }
        }
        // SIMD max with smallest-id tie-break
        float gv = bv;
        uint ge = be;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(gv, off);
            uint oe = simd_shuffle_xor(ge, off);
            if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
        }
        // Broadcast winning raw score
        float win_raw = (be == ge) ? local_raw[bj] : 0.0f;
        win_raw = simd_sum(win_raw);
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
            w_dst[k] = chosen_raw[k] * inv_s * scale_param[e];
        }
    }
}

struct MoeMxfp4Params {
    uint32_t B;
    uint32_t top_k; // 10
    uint32_t N;     // 2048
    uint32_t K;     // 2048
};

// Fused MXFP4 Expert w1 (gate) + w3 (up) + SiTU for [B, top_k]
// Grid = (ceil(N/4), B * top_k), TG = (64)
kernel void moe_mxfp4_gate_up_situ_mb(
    device const bfloat* latent    [[buffer(0)]], // [B, K=2048]
    device const uint32_t* exp_ids [[buffer(1)]], // [B, top_k]
    device const uchar* w1         [[buffer(2)]], // [512, 2048, 1024]
    device const uchar* s1         [[buffer(3)]], // [512, 2048, 64]
    device const uchar* w3         [[buffer(4)]], // [512, 2048, 1024]
    device const uchar* s3         [[buffer(5)]], // [512, 2048, 64]
    device bfloat* mid             [[buffer(6)]], // [B * top_k, 2048]
    constant MoeMxfp4Params& p     [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    if (slot >= p.B * p.top_k) return;
    uint b = slot / p.top_k;
    uint e = exp_ids[slot];

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t base_r0 = ((uint64_t)e * p.N + r0);
    uint64_t base_r1 = ((uint64_t)e * p.N + r1);

    device const uchar* g_w0 = w1 + base_r0 * kb;
    device const uchar* g_w1 = w1 + base_r1 * kb;
    device const uchar* g_s0 = s1 + base_r0 * kg;
    device const uchar* g_s1 = s1 + base_r1 * kg;

    device const uchar* u_w0 = w3 + base_r0 * kb;
    device const uchar* u_w1 = w3 + base_r1 * kb;
    device const uchar* u_s0 = s3 + base_r0 * kg;
    device const uchar* u_s1 = s3 + base_r1 * kg;

    device const bfloat* X = latent + (uint64_t)b * p.K;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vgw0 = *(device const uint4*)(g_w0 + off);
        uint4 vgw1 = *(device const uint4*)(g_w1 + off);
        uint4 vuw0 = *(device const uint4*)(u_w0 + off);
        uint4 vuw1 = *(device const uint4*)(u_w1 + off);
        float sg0 = ue8m0_to_float(g_s0[g]), sg1 = ue8m0_to_float(g_s1[g]);
        float su0 = ue8m0_to_float(u_s0[g]), su1 = ue8m0_to_float(u_s1[g]);

        device const bfloat* xp = X + k;
        float tg0 = 0.0f, tg1 = 0.0f, tu0 = 0.0f, tu1 = 0.0f;
        {
            ulong2 xr = *(device const ulong2*)(xp);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            tg0 += fp4_dot8_f4(vgw0.x, x0, x1); tg1 += fp4_dot8_f4(vgw1.x, x0, x1);
            tu0 += fp4_dot8_f4(vuw0.x, x0, x1); tu1 += fp4_dot8_f4(vuw1.x, x0, x1);
        }
        {
            ulong2 xr = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            tg0 += fp4_dot8_f4(vgw0.y, x0, x1); tg1 += fp4_dot8_f4(vgw1.y, x0, x1);
            tu0 += fp4_dot8_f4(vuw0.y, x0, x1); tu1 += fp4_dot8_f4(vuw1.y, x0, x1);
        }
        {
            ulong2 xr = *(device const ulong2*)(xp + 16u);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            tg0 += fp4_dot8_f4(vgw0.z, x0, x1); tg1 += fp4_dot8_f4(vgw1.z, x0, x1);
            tu0 += fp4_dot8_f4(vuw0.z, x0, x1); tu1 += fp4_dot8_f4(vuw1.z, x0, x1);
        }
        {
            ulong2 xr = *(device const ulong2*)(xp + 24u);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            tg0 += fp4_dot8_f4(vgw0.w, x0, x1); tg1 += fp4_dot8_f4(vgw1.w, x0, x1);
            tu0 += fp4_dot8_f4(vuw0.w, x0, x1); tu1 += fp4_dot8_f4(vuw1.w, x0, x1);
        }
        ag0 = fma(tg0, sg0, ag0); ag1 = fma(tg1, sg1, ag1);
        au0 = fma(tu0, su0, au0); au1 = fma(tu1, su1, au1);
    }

    float og0 = (float)(bfloat)simd_sum(ag0), og1 = (float)(bfloat)simd_sum(ag1);
    float ou0 = (float)(bfloat)simd_sum(au0), ou1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        device bfloat* dst = mid + (uint64_t)slot * p.N;
        dst[r0] = (bfloat)situ_f32(ou0, og0);
        if (rb + 1u < p.N) dst[r1] = (bfloat)situ_f32(ou1, og1);
    }
}

// MXFP4 Expert w2 (down) for [B, top_k]
// Grid = (ceil(N/4), B * top_k), TG = (64)
kernel void moe_mxfp4_down_mb(
    device const bfloat* mid       [[buffer(0)]], // [B * top_k, 2048]
    device const uint32_t* exp_ids [[buffer(1)]], // [B, top_k]
    device const uchar* w2         [[buffer(2)]], // [512, 2048, 1024]
    device const uchar* s2         [[buffer(3)]], // [512, 2048, 64]
    device bfloat* out             [[buffer(4)]], // [B * top_k, 2048]
    constant MoeMxfp4Params& p     [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    if (slot >= p.B * p.top_k) return;
    uint e = exp_ids[slot];

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* dw0 = w2 + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* dw1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* ds0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* ds1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    device const bfloat* mp = mid + (uint64_t)slot * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vw0 = *(device const uint4*)(dw0 + off);
        uint4 vw1 = *(device const uint4*)(dw1 + off);
        float sc0 = ue8m0_to_float(ds0[g]), sc1 = ue8m0_to_float(ds1[g]);
        device const bfloat* xp = mp + k;
        float t0 = 0.0f, t1 = 0.0f;
        { ulong2 xr = *(device const ulong2*)(xp);       float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.x, x0, x1); t1 += fp4_dot8_f4(vw1.x, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.y, x0, x1); t1 += fp4_dot8_f4(vw1.y, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.z, x0, x1); t1 += fp4_dot8_f4(vw1.z, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.w, x0, x1); t1 += fp4_dot8_f4(vw1.w, x0, x1); }
        a0 = fma(t0, sc0, a0);
        a1 = fma(t1, sc1, a1);
    }

    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        device bfloat* dst = out + (uint64_t)slot * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

struct MoeCombineParams {
    uint32_t B;
    uint32_t D;     // 2048
    uint32_t top_k; // 10
    float eps;
};

// Weighted combine over top_k + bf16 round + latent_norm RMSNorm
// Grid = (B), TG = (256)
kernel void moe_combine_latent_norm_mb(
    device const bfloat* exp_out [[buffer(0)]], // [B, top_k, 2048]
    device const float* weights  [[buffer(1)]], // [B, top_k]
    device const bfloat* norm_w  [[buffer(2)]], // [2048]
    device bfloat* out           [[buffer(3)]], // [B, 2048]
    constant MoeCombineParams& p [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* wb = weights + (uint64_t)b * p.top_k;
    device bfloat4* out4 = (device bfloat4*)(out + (uint64_t)b * p.D);
    uint D4 = p.D >> 2;

    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            device const bfloat4* ep = (device const bfloat4*)(exp_out + ((uint64_t)b * p.top_k + k) * p.D);
            acc = fma(float4(wb[k]), float4(ep[i]), acc);
        }
        bfloat4 bf = bfloat4(acc);
        out4[i] = bf;
        float4 rf = float4(bf);
        ss += dot(rf, rf);
    }
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / (float)p.D + p.eps);
    device const bfloat4* nw4 = (device const bfloat4*)norm_w;
    for (uint i = tid; i < D4; i += 256u) {
        out4[i] = bfloat4(float4(out4[i]) * inv * float4(nw4[i]));
    }
}

// ============================================================================
// 6. HCA Attention (37 layers: 64Q, 1KV, head_dim=512, window=128, pool=128)
// ============================================================================

// Traditional RoPE on LAST 64 dims (448..511) with base=160000.0 (or inverse!)
inline void apply_hca_rope_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base, bool inverse) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = pos * inv_freq;
    if (inverse) theta = -theta;
    float c = metal::precise::cos(theta);
    float s = metal::precise::sin(theta);
    float nx0 = x0 * c - x1 * s;
    float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

struct HcaPrepParams {
    uint32_t B;
    uint32_t start_pos;
    float eps;
    float rope_base; // 160000.0
};

// Q weightless RMSNorm (D=512) + RoPE on last 64 dims
// Grid = (64, B), TG = (256)
kernel void hca_q_norm_rope(
    device bfloat* Q          [[buffer(0)]], // [B, 64, 512] in-place
    constant HcaPrepParams& p [[buffer(1)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    device bfloat* qp = Q + ((uint64_t)b * 64u + h) * 512u;

    // 256 threads x 2 elements = 512!
    uint i0 = tid * 2u;
    float v0 = (float)qp[i0];
    float v1 = (float)qp[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    // Match mx.fast.rms_norm returning bf16 before RoPE
    v0 = (float)(bfloat)(v0 * inv);
    v1 = (float)(bfloat)(v1 * inv);
    if (i0 >= 448u) {
        uint pair_idx = (i0 - 448u) >> 1;
        apply_hca_rope_pair(v0, v1, pair_idx, (float)(p.start_pos + b), p.rope_base, false);
    }
    qp[i0]      = (bfloat)v0;
    qp[i0 + 1u] = (bfloat)v1;
}

// KV RMSNorm (with kv_norm_w) + RoPE on last 64 dims + write into local_kv_cache[pos]
// Grid = (B), TG = (256)
kernel void hca_kv_norm_rope_write(
    device const bfloat* kv_in   [[buffer(0)]], // [B, 512]
    device const bfloat* kv_nw   [[buffer(1)]], // [512]
    device bfloat* local_kv_buf  [[buffer(2)]], // [max_ctx, 512]
    constant HcaPrepParams& p    [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xp = kv_in + (uint64_t)b * 512u;
    uint i0 = tid * 2u;
    float v0 = (float)xp[i0];
    float v1 = (float)xp[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv * (float)kv_nw[i0]);
    v1 = (float)(bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);
    if (i0 >= 448u) {
        uint pair_idx = (i0 - 448u) >> 1;
        apply_hca_rope_pair(v0, v1, pair_idx, (float)(p.start_pos + b), p.rope_base, false);
    }
    device bfloat* dst = local_kv_buf + (uint64_t)(p.start_pos + b) * 512u;
    dst[i0]      = (bfloat)v0;
    dst[i0 + 1u] = (bfloat)v1;
}

// Write compressor kv_c & gate_c (F32 [B, 512]) into full-seq scratch/ring buffer
struct CompAccumParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t buf_cap; // power-of-2 or max_ctx (we store at pos % buf_cap, or directly at pos)
};

kernel void hca_comp_write_buf(
    device const float* kv_c   [[buffer(0)]], // [B, 512]
    device const float* gate_c [[buffer(1)]], // [B, 512]
    device float* buf_kv       [[buffer(2)]], // [buf_cap, 512] (buf_cap = power of 2, e.g. 1024)
    device float* buf_gate     [[buffer(3)]], // [buf_cap, 512]
    constant CompAccumParams& p [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint pos = (p.start_pos + b) & (p.buf_cap - 1u);
    uint d = tid; // 0..255 -> 2 floats each
    uint i0 = d * 2u;
    *(device float2*)(buf_kv   + (uint64_t)pos * 512u + i0) = *(device const float2*)(kv_c   + (uint64_t)b * 512u + i0);
    *(device float2*)(buf_gate + (uint64_t)pos * 512u + i0) = *(device const float2*)(gate_c + (uint64_t)b * 512u + i0);
}

struct CompPoolParams {
    uint32_t first_win; // first completed 128-token window index
    uint32_t num_wins;  // number of newly completed windows
    uint32_t buf_cap;   // 1024
    float eps;
    float rope_base;    // 160000.0
};

// Compress completed 128-token windows -> pooled_kv[win_idx, 512] BF16
// Grid = (num_wins), TG = (256) (each thread handles 2 dims: i0 = tid*2, i1 = tid*2+1)
kernel void hca_compress_windows(
    device const float* buf_kv    [[buffer(0)]], // [buf_cap, 512]
    device const float* buf_gate  [[buffer(1)]], // [buf_cap, 512]
    device const float* ape       [[buffer(2)]], // [128, 512]
    device const bfloat* norm_w   [[buffer(3)]], // [512]
    device bfloat* pooled_kv      [[buffer(4)]], // [max_wins, 512]
    constant CompPoolParams& p    [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.num_wins) return;
    uint win = p.first_win + tgid;
    uint base_pos = win * 128u;
    uint mask = p.buf_cap - 1u;
    uint i0 = tid * 2u;

    // Pass 1: max over r=0..127 for numerical stability of softmax(gate + ape)
    float m0 = -INFINITY, m1 = -INFINITY;
    for (uint r = 0u; r < 128u; ++r) {
        uint slot = (base_pos + r) & mask;
        float2 g = *(device const float2*)(buf_gate + (uint64_t)slot * 512u + i0)
                 + *(device const float2*)(ape + (uint64_t)r * 512u + i0);
        m0 = max(m0, g.x);
        m1 = max(m1, g.y);
    }
    // Pass 2: sum exp & weighted kv
    float l0 = 0.0f, l1 = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (uint r = 0u; r < 128u; ++r) {
        uint slot = (base_pos + r) & mask;
        float2 g = *(device const float2*)(buf_gate + (uint64_t)slot * 512u + i0)
                 + *(device const float2*)(ape + (uint64_t)r * 512u + i0);
        float2 kv = *(device const float2*)(buf_kv + (uint64_t)slot * 512u + i0);
        float e0 = metal::precise::exp(g.x - m0);
        float e1 = metal::precise::exp(g.y - m1);
        l0 += e0; l1 += e1;
        a0 = fma(e0, kv.x, a0);
        a1 = fma(e1, kv.y, a1);
    }
    float v0 = a0 / l0;
    float v1 = a1 / l1;

    // RMSNorm with compressor.norm.weight (in fp32, matching language.py line 248!)
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = v0 * inv * (float)norm_w[i0];
    v1 = v1 * inv * (float)norm_w[i0 + 1u];

    // Pooled RoPE: offset = base_pos // 128, freq_scale = 128 -> effective pos = (base_pos // 128) * 128 = base_pos!
    if (i0 >= 448u) {
        uint pair_idx = (i0 - 448u) >> 1;
        apply_hca_rope_pair(v0, v1, pair_idx, (float)base_pos, p.rope_base, false);
    }

    device bfloat* dst = pooled_kv + (uint64_t)win * 512u;
    dst[i0]      = (bfloat)v0;
    dst[i0 + 1u] = (bfloat)v1;
}

struct HcaAttnParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t window_size;    // 128
    uint32_t compress_ratio; // 128
    float scale;             // 512^-0.5
    float rope_base;         // 160000.0
};

// Exact HCA SDPA (local window <= 128 + pooled tokens) + attn_sink + inverse RoPE!
// Grid = (64, B), TG = (128) = 4 simdgroups, each lane owns 16 dims (32 * 16 = 512)!
kernel void hca_sdpa_invrope(
    device const bfloat* Q        [[buffer(0)]], // [B, 64, 512]
    device const bfloat* local_kv [[buffer(1)]], // [max_ctx, 512]
    device const bfloat* pooled_kv [[buffer(2)]], // [max_wins, 512]
    device const float* attn_sink [[buffer(3)]], // [64]
    device bfloat* out            [[buffer(4)]], // [B, 64, 512]
    constant HcaAttnParams& p     [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;

    // Load Q[b, h, 512]: each lane owns 16 consecutive dims [lane*16 .. lane*16+15]
    device const bfloat* qp = Q + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    float qv[16];
    {
        ulong2 u0 = *(device const ulong2*)(qp);
        ulong2 u1 = *(device const ulong2*)(qp + 8u);
        float4 a = float4(as_type<bfloat4>(u0.x)), bb = float4(as_type<bfloat4>(u0.y));
        float4 c = float4(as_type<bfloat4>(u1.x)), d = float4(as_type<bfloat4>(u1.y));
        qv[0]=a.x; qv[1]=a.y; qv[2]=a.z; qv[3]=a.w;
        qv[4]=bb.x; qv[5]=bb.y; qv[6]=bb.z; qv[7]=bb.w;
        qv[8]=c.x; qv[9]=c.y; qv[10]=c.z; qv[11]=c.w;
        qv[12]=d.x; qv[13]=d.y; qv[14]=d.z; qv[15]=d.w;
    }

    uint loc_start = (pos + 1u > p.window_size) ? (pos + 1u - p.window_size) : 0u;
    uint loc_len = pos + 1u - loc_start;
    uint pool_len = (pos + 1u) / p.compress_ratio;
    uint total_kv = loc_len + pool_len;

    // Each of 4 simdgroups processes stride-4 entries of [local_kv, pooled_kv]
    // Initialize sg 0 with attn_sink virtual token (score = sink, value = 0); others with -INF
    float m = (sg == 0u) ? attn_sink[h] : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        device const bfloat* kvp = (idx < loc_len)
            ? (local_kv + (uint64_t)(loc_start + idx) * 512u + lane * 16u)
            : (pooled_kv + (uint64_t)(idx - loc_len) * 512u + lane * 16u);

        ulong2 u0 = *(device const ulong2*)(kvp);
        ulong2 u1 = *(device const ulong2*)(kvp + 8u);
        float4 a = float4(as_type<bfloat4>(u0.x)), bb = float4(as_type<bfloat4>(u0.y));
        float4 c = float4(as_type<bfloat4>(u1.x)), d = float4(as_type<bfloat4>(u1.y));

        float dot_p = qv[0]*a.x + qv[1]*a.y + qv[2]*a.z + qv[3]*a.w
                    + qv[4]*bb.x + qv[5]*bb.y + qv[6]*bb.z + qv[7]*bb.w
                    + qv[8]*c.x + qv[9]*c.y + qv[10]*c.z + qv[11]*c.w
                    + qv[12]*d.x + qv[13]*d.y + qv[14]*d.z + qv[15]*d.w;
        float score = simd_sum(dot_p) * p.scale;

        float new_m = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - new_m);
        float beta = metal::precise::exp(score - new_m);
        l = l * alpha + beta;
        m = new_m;

        acc[0]=fma(acc[0],alpha,beta*a.x); acc[1]=fma(acc[1],alpha,beta*a.y); acc[2]=fma(acc[2],alpha,beta*a.z); acc[3]=fma(acc[3],alpha,beta*a.w);
        acc[4]=fma(acc[4],alpha,beta*bb.x); acc[5]=fma(acc[5],alpha,beta*bb.y); acc[6]=fma(acc[6],alpha,beta*bb.z); acc[7]=fma(acc[7],alpha,beta*bb.w);
        acc[8]=fma(acc[8],alpha,beta*c.x); acc[9]=fma(acc[9],alpha,beta*c.y); acc[10]=fma(acc[10],alpha,beta*c.z); acc[11]=fma(acc[11],alpha,beta*c.w);
        acc[12]=fma(acc[12],alpha,beta*d.x); acc[13]=fma(acc[13],alpha,beta*d.y); acc[14]=fma(acc[14],alpha,beta*d.z); acc[15]=fma(acc[15],alpha,beta*d.w);
    }

    // Merge 4 simdgroups in threadgroup memory
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_acc[4][512];

    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    for (uint j = 0u; j < 16u; ++j) sm_acc[sg][lane * 16u + j] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gm);
        float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = 1.0f / gl;

        float res[16];
        for (uint j = 0u; j < 16u; ++j) {
            uint d = lane * 16u + j;
            float v = (w0 * sm_acc[0][d] + w1 * sm_acc[1][d] + w2 * sm_acc[2][d] + w3 * sm_acc[3][d]) * inv_l;
            res[j] = (float)(bfloat)v; // match SDPA output bf16 before inverse RoPE
        }

        // Apply inverse RoPE on dims 448..511 (lanes 28..31)
        uint d_base = lane * 16u;
        if (d_base >= 448u) {
            for (uint j = 0u; j < 16u; j += 2u) {
                uint pair_idx = (d_base + j - 448u) >> 1;
                apply_hca_rope_pair(res[j], res[j + 1u], pair_idx, (float)pos, p.rope_base, true);
            }
        }

        device bfloat* op = out + ((uint64_t)b * 64u + h) * 512u + d_base;
        for (uint j = 0u; j < 16u; ++j) op[j] = (bfloat)res[j];
    }
}

// VirtualHeads: out[b, h, d] = sum_{j=0..63} mix[h, j] * in[b, j, d]
// Grid = (ceil(D/64), B), TG = (64) (one thread per col d; loops over h=0..63) -> or Grid=(64, B), TG=(128)
struct VhaParams {
    uint32_t B;
    uint32_t H; // 64
    uint32_t D; // 512 (HCA) or 256 (MLA)
};

// Grid = (64, B), TG = (128): tgid.x = output head h, each thread owns D/128 (4 for HCA, 2 for MLA) cols!
kernel void vha_mix_bf16(
    device const bfloat* X   [[buffer(0)]], // [B, 64, D]
    device const bfloat* mix [[buffer(1)]], // [64, 64] precomputed bf16(I + V @ U.T)
    device bfloat* Y         [[buffer(2)]], // [B, 64, D]
    constant VhaParams& p    [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;

    // Cache row h of mix[64, 64] in threadgroup memory
    threadgroup float m_row[64];
    if (tid < 64u) m_row[tid] = (float)mix[h * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* xb = X + (uint64_t)b * 64u * p.D;
    device bfloat* yb = Y + ((uint64_t)b * 64u + h) * p.D;

    for (uint d = tid * 2u; d < p.D; d += 256u) {
        float2 acc = float2(0.0f);
        for (uint j = 0u; j < 64u; ++j) {
            float mj = m_row[j];
            bfloat2 xv = *(device const bfloat2*)(xb + (uint64_t)j * p.D + d);
            acc = fma(float2(mj), float2(xv), acc);
        }
        *(device bfloat2*)(yb + d) = bfloat2(acc);
    }
}

// ============================================================================
// 7. MLA-DSA Attention (6 layers: 7, 14, 21, 28, 35, 42)
// ============================================================================

inline void apply_rope_trad_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = pos * inv_freq;
    float c = metal::precise::cos(theta);
    float s = metal::precise::sin(theta);
    float nx0 = x0 * c - x1 * s;
    float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

struct MlaPrepParams {
    uint32_t B;
    uint32_t start_pos;
    float eps;
    float rope_base; // 8000000.0
};

// Split q_full[B, 64, 256] -> q_pe[B, 64, 64] (RoPE trad) & q_abs[B, 64, 512] = embed_q[h] @ q_nope[192]
// Grid = (64, B), TG = (128) (4 simdgroups, each computes 128 output dims of 512!)
kernel void mla_q_rope_embed(
    device const bfloat* q_full  [[buffer(0)]], // [B, 64, 256]
    device const bfloat* embed_q [[buffer(1)]], // [64, 512, 192]
    device bfloat* q_abs         [[buffer(2)]], // [B, 64, 512]
    device bfloat* q_pe          [[buffer(3)]], // [B, 64, 64]
    constant MlaPrepParams& p    [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    device const bfloat* qh = q_full + ((uint64_t)b * 64u + h) * 256u;

    // Load q_nope[192] into threadgroup memory
    threadgroup float qn[192];
    if (tid < 96u) {
        bfloat2 v = *(device const bfloat2*)(qh + tid * 2u);
        qn[tid * 2u] = (float)v.x;
        qn[tid * 2u + 1u] = (float)v.y;
    } else if (tid < 128u) {
        // Threads 96..127 (32 threads) handle q_pe[64] traditional RoPE!
        uint pair_idx = tid - 96u;
        float x0 = (float)qh[192u + pair_idx * 2u];
        float x1 = (float)qh[192u + pair_idx * 2u + 1u];
        apply_rope_trad_pair(x0, x1, pair_idx, (float)(p.start_pos + b), p.rope_base);
        device bfloat* qp = q_pe + ((uint64_t)b * 64u + h) * 64u;
        qp[pair_idx * 2u] = (bfloat)x0;
        qp[pair_idx * 2u + 1u] = (bfloat)x1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads x 4 rows = 512 output dims of q_abs[b, h, 512]
    device const bfloat* ew = embed_q + (uint64_t)h * 512u * 192u;
    device bfloat* qa = q_abs + ((uint64_t)b * 64u + h) * 512u;
    for (uint r = tid; r < 512u; r += 128u) {
        device const bfloat* wr = ew + (uint64_t)r * 192u;
        float acc = 0.0f;
        for (uint k = 0u; k < 192u; k += 4u) {
            float4 w4 = float4(*(device const bfloat4*)(wr + k));
            float4 q4 = float4(qn[k], qn[k+1u], qn[k+2u], qn[k+3u]);
            acc += dot(w4, q4);
        }
        qa[r] = (bfloat)acc;
    }
}

// Split kv_full[B, 576] -> kv[512] (RMSNorm) + k_pe[64] (RoPE trad) -> write to caches[pos]
// Grid = (B), TG = (256)
kernel void mla_kv_norm_rope_write(
    device const bfloat* kv_full  [[buffer(0)]], // [B, 576]
    device const bfloat* kv_nw    [[buffer(1)]], // [512]
    device bfloat* kv_cache       [[buffer(2)]], // [max_ctx, 512]
    device bfloat* kpe_cache      [[buffer(3)]], // [max_ctx, 64]
    constant MlaPrepParams& p     [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    device const bfloat* src = kv_full + (uint64_t)b * 576u;

    uint i0 = tid * 2u;
    float v0 = (float)src[i0];
    float v1 = (float)src[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);

    device bfloat* kvd = kv_cache + (uint64_t)pos * 512u;
    kvd[i0]      = (bfloat)(v0 * inv * (float)kv_nw[i0]);
    kvd[i0 + 1u] = (bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);

    if (tid < 32u) {
        float x0 = (float)src[512u + tid * 2u];
        float x1 = (float)src[512u + tid * 2u + 1u];
        apply_rope_trad_pair(x0, x1, tid, (float)pos, p.rope_base);
        device bfloat* kpd = kpe_cache + (uint64_t)pos * 64u;
        kpd[tid * 2u]      = (bfloat)x0;
        kpd[tid * 2u + 1u] = (bfloat)x1;
    }
}

// DSA Indexer: LayerNorm(wk @ x) + NeoX RoPE on dims 0..63 -> idx_k_cache[pos]
// Grid = (B), TG = (128)
kernel void mla_indexer_k_norm_rope_write(
    device const bfloat* k_in     [[buffer(0)]], // [B, 128]
    device const bfloat* ln_w     [[buffer(1)]], // [128]
    device const bfloat* ln_b     [[buffer(2)]], // [128]
    device bfloat* idx_k_cache    [[buffer(3)]], // [max_ctx, 128]
    constant MlaPrepParams& p     [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    float x = (float)k_in[(uint64_t)b * 128u + tid];
    threadgroup float sbuf[4];
    float mean = block_sum<128>(x, sbuf, lane, sg) / 128.0f;
    float diff = x - mean;
    float var = block_sum<128>(diff * diff, sbuf, lane, sg) / 128.0f;
    float y = (float)(bfloat)(diff * rsqrt(var + p.eps) * (float)ln_w[tid] + (float)ln_b[tid]);

    threadgroup float buf[128];
    buf[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NeoX RoPE on first 64 dims: (buf[i], buf[i+32])
    if (tid < 32u) {
        float x0 = buf[tid], x1 = buf[tid + 32u];
        float inv_freq = metal::precise::pow(p.rope_base, -2.0f * (float)tid / 64.0f);
        float theta = (float)pos * inv_freq;
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        buf[tid]       = x0 * c - x1 * s;
        buf[tid + 32u] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    idx_k_cache[(uint64_t)pos * 128u + tid] = (bfloat)buf[tid];
}

// DSA Indexer Q NeoX RoPE on dims 0..63: Grid = (64, B), TG = (32)
kernel void mla_indexer_q_rope(
    device bfloat* q_idx      [[buffer(0)]], // [B, 64, 128]
    constant MlaPrepParams& p [[buffer(1)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    device bfloat* qp = q_idx + ((uint64_t)b * 64u + h) * 128u;
    float x0 = (float)qp[lane], x1 = (float)qp[lane + 32u];
    float inv_freq = metal::precise::pow(p.rope_base, -2.0f * (float)lane / 64.0f);
    float theta = (float)(p.start_pos + b) * inv_freq;
    float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
    qp[lane]       = (bfloat)(x0 * c - x1 * s);
    qp[lane + 32u] = (bfloat)(x0 * s + x1 * c);
}

// DSA Indexer scoring over keys [0 .. pos - 128]: Grid = (ceil(max_S/64), B), TG = (64)
struct IndexerScoreParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t max_S;
    uint32_t window; // 128
    float inv_sqrt_hd; // (64 * 128)^-0.5
};

kernel void mla_indexer_score(
    device const bfloat* q_idx   [[buffer(0)]], // [B, 64, 128]
    device const bfloat* k_cache [[buffer(1)]], // [max_ctx, 128]
    device const bfloat* weights [[buffer(2)]], // [B, 64]
    device float* scores         [[buffer(3)]], // [B, max_S]
    constant IndexerScoreParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint t = tgid.x * 64u + tid;
    if (t >= p.max_S) return;
    uint pos = p.start_pos + b;
    if (t + p.window > pos) {
        scores[(uint64_t)b * p.max_S + t] = -INFINITY;
        return;
    }

    device const bfloat* kp = k_cache + (uint64_t)t * 128u;
    device const bfloat* qb = q_idx + (uint64_t)b * 64u * 128u;
    device const bfloat* wb = weights + (uint64_t)b * 64u;

    float total = 0.0f;
    for (uint h = 0u; h < 64u; ++h) {
        device const bfloat* qh = qb + (uint64_t)h * 128u;
        float d = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            d += dot(float4(*(device const bfloat4*)(qh + i)), float4(*(device const bfloat4*)(kp + i)));
        }
        float w = (float)wb[h] * p.inv_sqrt_hd;
        total += max(d, 0.0f) * w;
    }
    scores[(uint64_t)b * p.max_S + t] = total;
}

inline uint float_to_order_key(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct IndexerTopkParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t max_S;
    uint32_t topk;   // 2048
    uint32_t window; // 128
};

// Exact GPU Top-K selection via 32-bit order-preserving threshold binary search + recent window!
// Grid = (B), TG = (256)
kernel void mla_indexer_topk_select(
    device const float* scores    [[buffer(0)]], // [B, max_S]
    device int32_t* sel_idx       [[buffer(1)]], // [B, topk + window]
    constant IndexerTopkParams& p [[buffer(2)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    uint out_stride = p.topk + p.window;
    device int32_t* dst = sel_idx + (uint64_t)b * out_stride;

    // If pos + 1 <= topk + window, emit all [0..pos] and -1 pad
    if (pos + 1u <= out_stride) {
        for (uint i = tid; i < out_stride; i += 256u) {
            dst[i] = (i <= pos) ? (int32_t)i : -1;
        }
        return;
    }

    uint n_older = pos + 1u - p.window; // indices [0 .. n_older - 1]
    device const float* sc = scores + (uint64_t)b * p.max_S;

    threadgroup uint sbuf[8];
    auto tg_sum_u32 = [&](uint v) -> uint {
        v = simd_sum(v);
        if (lane == 0u) sbuf[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = simd_sum(lane < 8u ? sbuf[lane] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return tot;
    };

    // Binary search for largest 32-bit key T such that count(key >= T) >= topk
    uint lo = 0u, hi = 0xFFFFFFFFu;
    for (int bit = 31; bit >= 0; --bit) {
        uint mid = lo | (1u << bit);
        uint cnt = 0u;
        for (uint t = tid; t < n_older; t += 256u) {
            if (float_to_order_key(sc[t]) >= mid) cnt++;
        }
        uint tot = tg_sum_u32(cnt);
        if (tot >= p.topk) lo = mid;
    }
    uint thresh = lo;

    threadgroup atomic_uint out_cnt;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit strictly greater than thresh first
    for (uint t = tid; t < n_older; t += 256u) {
        if (float_to_order_key(sc[t]) > thresh) {
            uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (idx < p.topk) dst[idx] = (int32_t)t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit ties == thresh up to topk
    for (uint t = tid; t < n_older; t += 256u) {
        if (float_to_order_key(sc[t]) == thresh) {
            uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (idx < p.topk) dst[idx] = (int32_t)t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Append recent window [pos + 1 - window .. pos]
    if (tid < p.window) {
        dst[p.topk + tid] = (int32_t)(n_older + tid);
    }
}

// Absorbed MLA SDPA (supports both dense [0..pos] when use_sparse==0, and sparse top-2048+128 when use_sparse==1!)
struct MlaAttnParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len; // 0 for dense, or 2176 for sparse
    float scale;         // 256^-0.5 = 0.0625
};

// Grid = (64, B), TG = (128) = 4 simdgroups, each lane owns 16 dims of 512 + 2 dims of 64!
kernel void mla_sdpa_absorbed(
    device const bfloat* q_abs     [[buffer(0)]], // [B, 64, 512]
    device const bfloat* q_pe      [[buffer(1)]], // [B, 64, 64]
    device const bfloat* kv_cache  [[buffer(2)]], // [max_ctx, 512]
    device const bfloat* kpe_cache [[buffer(3)]], // [max_ctx, 64]
    device const float* attn_sink  [[buffer(4)]], // [64]
    device const int32_t* sel_idx  [[buffer(5)]], // [B, sparse_len] (unused if sparse_len==0)
    device bfloat* o_abs           [[buffer(6)]], // [B, 64, 512]
    constant MlaAttnParams& p      [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;

    device const bfloat* qp = q_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    float qv[16];
    {
        ulong2 u0 = *(device const ulong2*)(qp);
        ulong2 u1 = *(device const ulong2*)(qp + 8u);
        float4 a = float4(as_type<bfloat4>(u0.x)), bb = float4(as_type<bfloat4>(u0.y));
        float4 c = float4(as_type<bfloat4>(u1.x)), d = float4(as_type<bfloat4>(u1.y));
        qv[0]=a.x; qv[1]=a.y; qv[2]=a.z; qv[3]=a.w;
        qv[4]=bb.x; qv[5]=bb.y; qv[6]=bb.z; qv[7]=bb.w;
        qv[8]=c.x; qv[9]=c.y; qv[10]=c.z; qv[11]=c.w;
        qv[12]=d.x; qv[13]=d.y; qv[14]=d.z; qv[15]=d.w;
    }
    float2 qpe = float2(*(device const bfloat2*)(q_pe + ((uint64_t)b * 64u + h) * 64u + lane * 2u));

    uint total_kv = (p.sparse_len > 0u) ? p.sparse_len : (pos + 1u);
    device const int32_t* s_row = (p.sparse_len > 0u) ? (sel_idx + (uint64_t)b * p.sparse_len) : nullptr;

    float m = (sg == 0u) ? attn_sink[h] : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        int32_t t = (p.sparse_len > 0u) ? s_row[idx] : (int32_t)idx;
        if (t < 0 || (uint)t > pos) continue;

        device const bfloat* kvp = kv_cache + (uint64_t)t * 512u + lane * 16u;
        ulong2 u0 = *(device const ulong2*)(kvp);
        ulong2 u1 = *(device const ulong2*)(kvp + 8u);
        float4 a = float4(as_type<bfloat4>(u0.x)), bb = float4(as_type<bfloat4>(u0.y));
        float4 c = float4(as_type<bfloat4>(u1.x)), d = float4(as_type<bfloat4>(u1.y));
        float2 kpe = float2(*(device const bfloat2*)(kpe_cache + (uint64_t)t * 64u + lane * 2u));

        float dot_p = qv[0]*a.x + qv[1]*a.y + qv[2]*a.z + qv[3]*a.w
                    + qv[4]*bb.x + qv[5]*bb.y + qv[6]*bb.z + qv[7]*bb.w
                    + qv[8]*c.x + qv[9]*c.y + qv[10]*c.z + qv[11]*c.w
                    + qv[12]*d.x + qv[13]*d.y + qv[14]*d.z + qv[15]*d.w
                    + qpe.x * kpe.x + qpe.y * kpe.y;
        float score = simd_sum(dot_p) * p.scale;

        float new_m = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - new_m);
        float beta = metal::precise::exp(score - new_m);
        l = l * alpha + beta;
        m = new_m;

        acc[0]=fma(acc[0],alpha,beta*a.x); acc[1]=fma(acc[1],alpha,beta*a.y); acc[2]=fma(acc[2],alpha,beta*a.z); acc[3]=fma(acc[3],alpha,beta*a.w);
        acc[4]=fma(acc[4],alpha,beta*bb.x); acc[5]=fma(acc[5],alpha,beta*bb.y); acc[6]=fma(acc[6],alpha,beta*bb.z); acc[7]=fma(acc[7],alpha,beta*bb.w);
        acc[8]=fma(acc[8],alpha,beta*c.x); acc[9]=fma(acc[9],alpha,beta*c.y); acc[10]=fma(acc[10],alpha,beta*c.z); acc[11]=fma(acc[11],alpha,beta*c.w);
        acc[12]=fma(acc[12],alpha,beta*d.x); acc[13]=fma(acc[13],alpha,beta*d.y); acc[14]=fma(acc[14],alpha,beta*d.z); acc[15]=fma(acc[15],alpha,beta*d.w);
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_acc[4][512];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    for (uint j = 0u; j < 16u; ++j) sm_acc[sg][lane * 16u + j] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gm);
        float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = 1.0f / gl;

        device bfloat* op = o_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
        for (uint j = 0u; j < 16u; ++j) {
            uint d = lane * 16u + j;
            float v = (w0 * sm_acc[0][d] + w1 * sm_acc[1][d] + w2 * sm_acc[2][d] + w3 * sm_acc[3][d]) * inv_l;
            op[j] = (bfloat)v;
        }
    }
}

// Unembed o_abs[B, 64, 512] -> o[B, 64, 256] using unembed_out[64, 256, 512]
// Grid = (64, B), TG = (128) (each thread computes 2 output dims of 256!)
kernel void mla_unembed_out(
    device const bfloat* o_abs      [[buffer(0)]], // [B, 64, 512]
    device const bfloat* unembed_w  [[buffer(1)]], // [64, 256, 512]
    device bfloat* out              [[buffer(2)]], // [B, 64, 256]
    constant MlaPrepParams& p       [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;

    // Cache o_abs[b, h, 512] in threadgroup memory
    threadgroup float oa[512];
    device const bfloat* src = o_abs + ((uint64_t)b * 64u + h) * 512u;
    for (uint i = tid * 4u; i < 512u; i += 512u) {
        float4 v = float4(*(device const bfloat4*)(src + i));
        oa[i] = v.x; oa[i+1u] = v.y; oa[i+2u] = v.z; oa[i+3u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* uw = unembed_w + (uint64_t)h * 256u * 512u;
    device bfloat* dst = out + ((uint64_t)b * 64u + h) * 256u;
    for (uint r = tid; r < 256u; r += 128u) {
        device const bfloat* wr = uw + (uint64_t)r * 512u;
        float acc = 0.0f;
        for (uint k = 0u; k < 512u; k += 4u) {
            float4 w4 = float4(*(device const bfloat4*)(wr + k));
            float4 o4 = float4(oa[k], oa[k+1u], oa[k+2u], oa[k+3u]);
            acc += dot(w4, o4);
        }
        dst[r] = (bfloat)acc;
    }
}
