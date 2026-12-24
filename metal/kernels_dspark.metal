#include "common.metal"

// ============================================================================
// kernels_dspark.metal — Bundled 3-Layer DSpark Speculative Drafter for ERNIE-5.5
// Non-causal block cross-attention (HCA layout) + Fused Single-Pass VanillaMarkov!
// ============================================================================

inline void apply_dspark_rope_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base, bool inverse) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = pos * inv_freq;
    if (inverse) theta = -theta;
    float c = metal::precise::cos(theta);
    float s = metal::precise::sin(theta);
    float nx0 = x0 * c - x1 * s;
    float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

struct DSparkPrepParams {
    uint32_t B;
    uint32_t start_pos;
    float eps;
    float rope_base;
};

// Write transient block KV [L, 512] (RMSNorm + RoPE on last 64 dims at offset + S + b)
// Grid = (L), TG = (256)
kernel void dspark_blk_kv_norm_rope(
    device const bfloat* kv_in   [[buffer(0)]], // [L, 512]
    device const bfloat* kv_nw   [[buffer(1)]], // [512]
    device bfloat* blk_kv_out    [[buffer(2)]], // [L, 512]
    constant DSparkPrepParams& p [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xp = kv_in + (uint64_t)b * 512u;
    uint i0 = tid * 2u;
    float v0 = (float)xp[i0], v1 = (float)xp[i0 + 1u];
    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv * (float)kv_nw[i0]);
    v1 = (float)(bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);
    if (i0 >= 448u) {
        uint pair_idx = (i0 - 448u) >> 1;
        apply_dspark_rope_pair(v0, v1, pair_idx, (float)(p.start_pos + b), p.rope_base, false);
    }
    device bfloat* dst = blk_kv_out + (uint64_t)b * 512u;
    dst[i0]      = (bfloat)v0;
    dst[i0 + 1u] = (bfloat)v1;
}

struct DSparkAttnParams {
    uint32_t L;           // block length (6 or 7)
    uint32_t ctx_len;     // total cached ctx_kv entries (0 .. ctx_len - 1)
    uint32_t window_size; // sliding window over ctx_kv (e.g. 128 or 1024 or full)
    float scale;          // 512^-0.5
    float rope_base;      // 160000.0 or 8000000.0
};

// Non-causal DSpark HCA cross+self attention:
// Query b in [0..L-1] (at position ctx_len + b) attends to:
//   1. ctx_kv[ctx_start .. ctx_len - 1]
//   2. ALL blk_kv[0 .. L - 1] (non-causal denoising!)
//   3. attn_sink[h]
// Followed by inverse RoPE at position (ctx_len + b)!
// Grid = (64, L), TG = (128 = 4 simdgroups, 16 dims/lane)
kernel void dspark_hca_sdpa_invrope(
    device const bfloat* Q         [[buffer(0)]], // [L, 64, 512]
    device const bfloat* ctx_kv    [[buffer(1)]], // [max_ctx, 512]
    device const bfloat* blk_kv    [[buffer(2)]], // [L, 512]
    device const float* attn_sink  [[buffer(3)]], // [64]
    device bfloat* out             [[buffer(4)]], // [L, 64, 512]
    constant DSparkAttnParams& p   [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.L) return;
    uint pos = p.ctx_len + b;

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

    uint ctx_start = (p.window_size > 0u && p.ctx_len > p.window_size) ? (p.ctx_len - p.window_size) : 0u;
    uint n_ctx = p.ctx_len - ctx_start;
    uint total_kv = n_ctx + p.L;

    float m = (sg == 0u) ? attn_sink[h] : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        device const bfloat* kvp = (idx < n_ctx)
            ? (ctx_kv + (uint64_t)(ctx_start + idx) * 512u + lane * 16u)
            : (blk_kv + (uint64_t)(idx - n_ctx) * 512u + lane * 16u);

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
            res[j] = (float)(bfloat)v;
        }

        uint d_base = lane * 16u;
        if (d_base >= 448u) {
            for (uint j = 0u; j < 16u; j += 2u) {
                uint pair_idx = (d_base + j - 448u) >> 1;
                apply_dspark_rope_pair(res[j], res[j + 1u], pair_idx, (float)pos, p.rope_base, true);
            }
        }

        device bfloat* op = out + ((uint64_t)b * 64u + h) * 512u + d_base;
        for (uint j = 0u; j < 16u; ++j) op[j] = (bfloat)res[j];
    }
}

// --- Fused Single-Pass VanillaMarkov Step + Argmax Stage 1 ---
// Computes: logits[v] = base_logits[step, v] + dot(markov_w2[v, 0..255], markov_w1[prev_tok, 0..255])
// Optionally writes step_logits[v] (if write_logits==1 for T>0 sampling), and ALWAYS emits block top-1!
// Grid = (NBLK = 256), TG = (256 = 8 simdgroups, each lane owns 8 dims of 256 -> 32*8 = 256!)
struct MarkovStepParams {
    uint32_t V;            // 201216
    uint32_t step;         // 0..5 (index into base_logits)
    uint32_t prev_idx;     // index into token_chain holding prev_tok (0=anchor, 1..5=prev draft)
    uint32_t n_blocks;     // 256
    uint32_t write_logits; // 1 = write step_logits for T>0 sampling, 0 = greedy argmax only!
};

kernel void dspark_markov_step_stage1(
    device const float* base_logits  [[buffer(0)]], // [6, V] F32
    device const bfloat* markov_w1   [[buffer(1)]], // [V, 256] BF16 (transposed at load time!)
    device const bfloat* markov_w2   [[buffer(2)]], // [V, 256] BF16
    device const int32_t* tok_chain  [[buffer(3)]], // [7] (anchor, d0, d1, d2, d3, d4, d5)
    device float* step_logits_out    [[buffer(4)]], // [V] F32 (if write_logits)
    device float* blk_val            [[buffer(5)]], // [n_blocks] F32
    device int32_t* blk_idx          [[buffer(6)]], // [n_blocks] I32
    constant MarkovStepParams& p     [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint prev_tok = (uint)tok_chain[p.prev_idx];
    // Load prev_emb[256] into threadgroup memory (512 B)
    threadgroup float pe[256];
    pe[tid] = (float)markov_w1[(uint64_t)prev_tok * 256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each lane holds 8 elements of pe in registers: pe[lane*8 .. lane*8+7]!
    float4 p0 = float4(pe[lane*8u+0u], pe[lane*8u+1u], pe[lane*8u+2u], pe[lane*8u+3u]);
    float4 p1 = float4(pe[lane*8u+4u], pe[lane*8u+5u], pe[lane*8u+6u], pe[lane*8u+7u]);

    device const float* bl = base_logits + (uint64_t)p.step * p.V;
    uint blk = stripe_tile_id(tgid, p.n_blocks);
    uint rows_per_blk = (p.V + p.n_blocks - 1u) / p.n_blocks;
    uint v_start = blk * rows_per_blk;
    uint v_end = min(p.V, v_start + rows_per_blk);

    float best_v = -INFINITY;
    int32_t best_i = 0;

    // 8 simdgroups stride over vocab rows in [v_start .. v_end)
    for (uint v = v_start + sg; v < v_end; v += 8u) {
        ulong2 w = *(device const ulong2*)(markov_w2 + (uint64_t)v * 256u + lane * 8u);
        float d = dot(float4(as_type<bfloat4>(w.x)), p0) + dot(float4(as_type<bfloat4>(w.y)), p1);
        float m_bias = simd_sum(d);
        if (lane == 0u) {
            float val = bl[v] + m_bias;
            if (p.write_logits) step_logits_out[v] = val;
            if (val > best_v) { best_v = val; best_i = (int32_t)v; }
        }
    }

    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float bv = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t bi = (lane < 8u) ? si[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            int32_t oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            blk_val[tgid] = bv;
            blk_idx[tgid] = bi;
        }
    }
}

kernel void dspark_markov_step_stage2(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* tok_chain     [[buffer(2)]], // writes tok_chain[p.prev_idx + 1]
    constant MarkovStepParams& p  [[buffer(3)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        float v = blk_val[i];
        int32_t idx = blk_idx[i];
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
        if (lane == 0u) tok_chain[p.prev_idx + 1u] = best_i;
    }
}
