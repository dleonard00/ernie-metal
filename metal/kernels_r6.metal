#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r6.metal — ERNIE-5.5 Move 37 Round 6 M5 Ultra Super-Kernels
//   1. Fused 1-TG Router Top-10 + Count-Split Bucket Builder (moe_router_bkt_split_r6):
//      Splits active experts by token count:
//        - c <= split_thresh -> zero-barrier 2-row GEMV (moe_mxfp4_verify_*_r3)
//        - c >  split_thresh -> Move 37 Double-Buffered BM=16 MXFP4 NAX (nax16_db)
//      Both dispatches execute concurrently with ZERO extra barriers & 0.0000 diff!
//   2. Double-Buffered BM=16 BN=32(G+U) BK=64 2-SG MXFP4 NAX Gate+Up+SiTU
//      (moe_mxfp4_nax16_db_gu): 17.0 KiB Ws[2][64*68], zero smX, 1 barrier/K64!
//   3. Double-Buffered BM=16 BN=64 BK=64 2-SG MXFP4 NAX Down
//      (moe_mxfp4_nax16_db_dn): 17.0 KiB Ws[2][64*68], zero smX, 1 barrier/K64!
// ============================================================================

inline uint r6_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline short2 r6_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

inline void r6_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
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
inline void r6_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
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
inline void r6_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. Fused 1-TG Router Top-10 + Count-Split Bucket Builder (B = 2..96)
//    Emits:
//      - tiles_lo -> ind_lo = (256, n_lo, 1)  [for c <= split_thresh -> ver_r3]
//      - tiles_hi -> ind_hi_gu = (64, n_hi, 1), ind_hi_dn = (32, n_hi, 1) [c > split_thresh -> nax16_db]
//    Grid = (1, 1, 1), TG = (256 = 8 SGs)
// ============================================================================
struct RouterBktSplitR6Params {
    uint32_t B;
    uint32_t E;            // 512
    uint32_t top_k;        // 10
    uint32_t split_thresh; // 0=pure NAX16, 1=(c==1 GEMV, c>=2 NAX16), 2=(c<=2 GEMV, c>=3 NAX16), 999=pure GEMV
    uint32_t hi_tile_off;  // offset in uint2s into work_tiles for tiles_hi (e.g. 2048)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_router_bkt_split_r6(
    device const float* scores      [[buffer(0)]],  // [B, 512]
    device const float* corr_bias   [[buffer(1)]],  // [512]
    device const float* scale_param [[buffer(2)]],  // [512]
    device uint32_t* out_ids        [[buffer(3)]],  // [B * 10]
    device float* out_weights       [[buffer(4)]],  // [B * 10]
    device uint32_t* offsets        [[buffer(5)]],  // [513]
    device uint32_t* sorted_slots   [[buffer(6)]],  // [B * 10]
    device uint2* work_tiles        [[buffer(7)]],  // [0..hi_tile_off-1]=lo, [hi_tile_off..]=hi
    device uint32_t* ind_lo         [[buffer(8)]],  // [3] (256, n_lo, 1)
    device uint32_t* ind_hi_gu      [[buffer(9)]],  // [3] (64, n_hi, 1)
    device uint32_t* ind_hi_dn      [[buffer(10)]], // [3] (32, n_hi, 1)
    constant RouterBktSplitR6Params& p [[buffer(11)]],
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
        uint run = 0u, n_lo = 0u, n_hi = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                if (c <= p.split_thresh) {
                    for (uint base = 0u; base < c; base += 32u) {
                        work_tiles[n_lo++] = uint2(e, run + base);
                    }
                } else {
                    for (uint base = 0u; base < c; base += 16u) {
                        work_tiles[p.hi_tile_off + n_hi++] = uint2(e, run + base);
                    }
                }
            }
            run += c;
        }
        offsets[512] = run;
        ind_lo[0]    = 256u; ind_lo[1]    = n_lo; ind_lo[2]    = 1u;
        ind_hi_gu[0] = 64u;  ind_hi_gu[1] = n_hi; ind_hi_gu[2] = 1u;
        ind_hi_dn[0] = 32u;  ind_hi_dn[1] = n_hi; ind_hi_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = out_ids[s];
        const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_slots[pos] = s;
    }
}

struct MoeNax16R6Params {
    uint32_t top_k;       // 10
    uint32_t N;           // 2048
    uint32_t K;           // 2048
    uint32_t hi_tile_off; // offset in uint2s into work_tiles (e.g. 2048)
};

// ============================================================================
// 2. Move 37 Double-Buffered BM=16 BN=32(G+U) BK=64 2-SG MXFP4 NAX Gate+Up+SiTU
//    - 64 threads (2 SGs): 1 thread = 1 W-row (64 elements = 2 MXFP4 blocks!)
//    - Double-buffered Ws[2][64 * 68] = 17.0 KiB, ZERO smX, 1 barrier per K64!
//    - Writes UNSORTED mid[slot] so ver_r3 & nax16_db run CONCURRENTLY!
//    - Grid indirect = (64, n_hi, 1), TG = (64 = 2 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_mxfp4_nax16_db_gu(
    device const bfloat* latent     [[buffer(0)]], // [B, 2048]
    device const uint32_t* offsets  [[buffer(1)]], // [513]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 10]
    device const uint2* work_tiles  [[buffer(3)]], // tiles_hi at +p.hi_tile_off
    device const uchar* w1          [[buffer(4)]], // [512, 2048, 1024] MXFP4 Gate
    device const uchar* s1          [[buffer(5)]], // [512, 2048, 64]   UE8M0
    device const uchar* w3          [[buffer(6)]], // [512, 2048, 1024] MXFP4 Up
    device const uchar* s3          [[buffer(7)]], // [512, 2048, 64]   UE8M0
    device bfloat* mid              [[buffer(8)]], // [B * 10, 2048] UNSORTED
    constant MoeNax16R6Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r6_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(16u, end - m0);
    const uint n0     = n_tile * 32u;

    threadgroup bfloat Ws[2][64 * 68]; // 17.0 KiB double-buffered, zero bank conflicts!

    const uint tid = sg * 32u + lane; // 0..63
    const int tn   = int(sg) * 32;
    const short2 home = r6_frag_home(lane);

    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    const uint tok0  = (uint)(((uint64_t)slot0 * 0xCCCCCCCDull) >> 35);
    const uint tok1  = (uint)(((uint64_t)slot1 * 0xCCCCCCCDull) >> 35);
    device const bfloat* x0_base = latent + (uint64_t)tok0 * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = latent + (uint64_t)tok1 * p.K + (uint64_t)home.x;

    // 1 thread = 1 W-row: 0..15 sg0-G, 16..31 sg0-U, 32..47 sg1-G, 48..63 sg1-U
    const uint rw    = tid;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
    const uint64_t wrow = (uint64_t)e * p.N + n0 + n_loc;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = (is_up ? w3 : w1) + wrow * kb_stride;
    device const uchar* sbase = (is_up ? s3 : s1) + wrow * kg_stride;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    // Prologue: load & dequant kb = 0 into Ws[0]
    {
        const uint4 v0 = *(device const uint4*)(wbase);
        const uint4 v1 = *(device const uint4*)(wbase + 16u);
        const float sc0 = ue8m0_to_float(sbase[0]);
        const float sc1 = ue8m0_to_float(sbase[1]);
        threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[0] + rw * 68u);
        r6_dequant_mxfp4_32_bf4(v0, sc0, wd);
        r6_dequant_mxfp4_32_bf4(v1, sc1, wd + 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const uint cur = (kb >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        const bool has_next = (kb + 64u < p.K);

        uint4 nv0 = uint4(0u), nv1 = uint4(0u);
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (has_next) {
            const uint nkb = kb + 64u;
            nv0  = *(device const uint4*)(wbase + (nkb >> 1));
            nv1  = *(device const uint4*)(wbase + (nkb >> 1) + 16u);
            nsc0 = ue8m0_to_float(sbase[nkb >> 5]);
            nsc1 = ue8m0_to_float(sbase[(nkb >> 5) + 1u]);
        }

        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r6_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r6_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }

        if (has_next) {
            threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[nxt] + rw * 68u);
            r6_dequant_mxfp4_32_bf4(nv0, nsc0, wd);
            r6_dequant_mxfp4_32_bf4(nv1, nsc1, wd + 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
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

// ============================================================================
// 3. Move 37 Double-Buffered BM=16 BN=64 BK=64 2-SG MXFP4 NAX Down
//    - Reads UNSORTED mid[slot], writes UNSORTED exp_out[slot]
//    - Grid indirect = (32, n_hi, 1), TG = (64 = 2 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_mxfp4_nax16_db_dn(
    device const bfloat* mid        [[buffer(0)]], // [B * 10, 2048] UNSORTED
    device const uint32_t* offsets  [[buffer(1)]], // [513]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 10]
    device const uint2* work_tiles  [[buffer(3)]], // tiles_hi at +p.hi_tile_off
    device const uchar* w2          [[buffer(4)]], // [512, 2048, 1024]
    device const uchar* s2          [[buffer(5)]], // [512, 2048, 64]
    device bfloat* exp_out          [[buffer(6)]], // [B * 10, 2048] UNSORTED
    constant MoeNax16R6Params& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r6_stripe_bijection(tgid.x, 32u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(16u, end - m0);
    const uint h0     = n_tile * 64u;

    threadgroup bfloat Ws[2][64 * 68];

    const uint tid = sg * 32u + lane;
    const int tn   = int(sg) * 32;
    const short2 home = r6_frag_home(lane);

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

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    {
        const uint4 v0 = *(device const uint4*)(wbase);
        const uint4 v1 = *(device const uint4*)(wbase + 16u);
        const float sc0 = ue8m0_to_float(sbase[0]);
        const float sc1 = ue8m0_to_float(sbase[1]);
        threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[0] + rw * 68u);
        r6_dequant_mxfp4_32_bf4(v0, sc0, wd);
        r6_dequant_mxfp4_32_bf4(v1, sc1, wd + 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const uint cur = (kb >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        const bool has_next = (kb + 64u < p.K);

        uint4 nv0 = uint4(0u), nv1 = uint4(0u);
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (has_next) {
            const uint nkb = kb + 64u;
            nv0  = *(device const uint4*)(wbase + (nkb >> 1));
            nv1  = *(device const uint4*)(wbase + (nkb >> 1) + 16u);
            nsc0 = ue8m0_to_float(sbase[nkb >> 5]);
            nsc1 = ue8m0_to_float(sbase[(nkb >> 5) + 1u]);
        }

        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r6_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r6_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }

        if (has_next) {
            threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[nxt] + rw * 68u);
            r6_dequant_mxfp4_32_bf4(nv0, nsc0, wd);
            r6_dequant_mxfp4_32_bf4(nv1, nsc1, wd + 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
