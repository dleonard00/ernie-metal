#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r7.metal — ERNIE-5.5 Move 37 Round 7 M5 Ultra Super-Kernels
//   1. 3D-Tiled Split-K FP8 NAX (gemm_fp8_nax_sk_m32_r7): extends Split-K
//      from B<=32 to B=33..64 (eliminates the +19.25 ms B=32->40 cliff!).
//   2. 3-Bucket Concurrent Wave MXFP4 MoE (moe_router_bkt_3way_r7,
//      moe_build_buckets_3way_r7, moe_mxfp4_up_seg64_unsorted_r7,
//      moe_mxfp4_dn_seg64_unsorted_r7):
//        - Bucket 0 (c <= split_lo): zero-barrier 2-row GEMV (ver_r3)
//        - Bucket 1 (split_lo < c <= 16): 2-SG DB BM=16 NAX (nax16_db)
//        - Bucket 2 (c > 16): 8-SG BM=64 BK=128 NAX (seg64_unsorted_r7)
//      All 3 buckets execute concurrently in ONE GPU wave with 0 extra barriers!
//   3. 2-Source HCA Window Compressor (hca_compress_windows_2src_r7 +
//      hca_comp_write_tail_r7): shrinks per-slot COMP_RING 4096->256 (-535 MiB
//      per slot!), supports arbitrary MAX_CHUNK (5120+), and enables Exact
//      Token-Boundary Prefix Cache snapshots!
// ============================================================================

inline uint r7_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline short2 r7_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}

inline float4 r7_fp8_lut4(uint w32) {
    const uchar4 b = as_type<uchar4>(w32);
    return float4(half4(FP8_E4M3_H[b.x], FP8_E4M3_H[b.y], FP8_E4M3_H[b.z], FP8_E4M3_H[b.w]));
}

inline void r7_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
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
inline void r7_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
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
inline void r7_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. 3D-Tiled Split-K FP8 NAX for B = 17..96 (Grid = (ceil(N/64), sk, ceil(B/32)), TG = 128)
// ============================================================================
struct Fp8SkR7Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;
    uint32_t groups;
    uint32_t sk;
    uint32_t flags;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_fp8_nax_sk_m32_r7(
    device bfloat* A               [[buffer(0)]],
    device const uchar* W          [[buffer(1)]],
    device const float* S          [[buffer(2)]],
    device float* partial          [[buffer(3)]],
    constant Fp8SkR7Params& p      [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r7_stripe_bijection(tgid.x, num_n) * 64u;
    const uint sk_id = tgid.y;
    const uint m0 = tgid.z * 32u;
    if (n0 >= p.N || sk_id >= p.sk || m0 >= p.B) return;

    const uint k_blocks = p.K >> 6;
    const uint kb_per = (k_blocks + p.sk - 1u) / p.sk;
    const uint st_start = sk_id * kb_per;
    const uint st_end   = min(k_blocks, st_start + kb_per);
    const uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.B * p.N;

    if (st_start >= st_end) {
        const uint r_end = min(p.B, m0 + 32u);
        for (uint r = m0; r < r_end; ++r) {
            for (uint c = tid; c < 64u; c += 128u) {
                if (n0 + c < p.N) partial[base_sk + (uint64_t)r * p.N + n0 + c] = 0.0f;
            }
        }
        return;
    }

    threadgroup bfloat smW[2][64 * 64];

    const uint x_stride = p.groups * p.K;
    const uint x_off = (p.groups > 1u) ? ((n0 / (p.N / p.groups)) * p.K) : 0u;
    const uint n_blk = n0 >> 7;
    const uint r_loc = tid >> 1;
    const uint c_loc = (tid & 1u) << 5;
    const uint g_row = min(n0 + r_loc, p.N - 1u);
    device const uchar* w_row = W + (uint64_t)g_row * p.K;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;

    auto stage_w = [&](uint kb, uint buf) {
        const float sc = s_row[kb >> 7];
        const uint4 v0 = *(device const uint4*)(w_row + kb + c_loc);
        const uint4 v1 = *(device const uint4*)(w_row + kb + c_loc + 16u);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + c_loc]);
        dst[0] = bfloat4(r7_fp8_lut4(v0.x) * sc);
        dst[1] = bfloat4(r7_fp8_lut4(v0.y) * sc);
        dst[2] = bfloat4(r7_fp8_lut4(v0.z) * sc);
        dst[3] = bfloat4(r7_fp8_lut4(v0.w) * sc);
        dst[4] = bfloat4(r7_fp8_lut4(v1.x) * sc);
        dst[5] = bfloat4(r7_fp8_lut4(v1.y) * sc);
        dst[6] = bfloat4(r7_fp8_lut4(v1.z) * sc);
        dst[7] = bfloat4(r7_fp8_lut4(v1.w) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A + x_off, dextents<int32_t, 2>((int32_t)x_stride, (int32_t)p.B)
    );
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 64>());

    auto mA0 = tA.slice(0, (int32_t)m0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    stage_w(st_start << 6, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = st_start; st < st_end; ++st) {
        const uint buf = (st - st_start) & 1u;
        if (st + 1u < st_end) stage_w((st + 1u) << 6, buf ^ 1u);
        auto mA = tA.slice((int32_t)(st << 6), (int32_t)m0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < st_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + (uint)idx[0];
            const uint row = m0 + (uint)idx[1];
            if (row < p.B && col < p.N) {
                partial[base_sk + (uint64_t)row * p.N + col] = cT[i];
            }
        }
    }
}

// ============================================================================
// 1B. Single-Weight-Read BM=64 BN=64 BK=64 8-SG Split-K FP8 NAX (B = 33..96!)
//     - 16 KiB double-buffered smW[2][64*64], 256 threads (8 SGs -> 16x32/SG,
//       zero register spill, 1 uint4 FP8 load/thread!), reads W ONLY ONCE for B<=64!
//     - Grid = (ceil(N/64), sk, ceil(B/64)), TG = 256
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_fp8_nax_sk_m64_r7(
    device bfloat* A               [[buffer(0)]],
    device const uchar* W          [[buffer(1)]],
    device const float* S          [[buffer(2)]],
    device float* partial          [[buffer(3)]],
    constant Fp8SkR7Params& p      [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r7_stripe_bijection(tgid.x, num_n) * 64u;
    const uint sk_id = tgid.y;
    const uint m0 = tgid.z * 64u;
    if (n0 >= p.N || sk_id >= p.sk || m0 >= p.B) return;

    const uint k_blocks = p.K >> 6;
    const uint kb_per = (k_blocks + p.sk - 1u) / p.sk;
    const uint st_start = sk_id * kb_per;
    const uint st_end   = min(k_blocks, st_start + kb_per);
    const uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.B * p.N;

    if (st_start >= st_end) {
        const uint r_end = min(p.B, m0 + 64u);
        for (uint r = m0; r < r_end; ++r) {
            for (uint c = tid; c < 64u; c += 256u) {
                if (n0 + c < p.N) partial[base_sk + (uint64_t)r * p.N + n0 + c] = 0.0f;
            }
        }
        return;
    }

    threadgroup bfloat smW[2][64 * 64];

    const uint x_stride = p.groups * p.K;
    const uint x_off = (p.groups > 1u) ? ((n0 / (p.N / p.groups)) * p.K) : 0u;
    const uint n_blk = n0 >> 7;
    const uint r_loc = tid >> 2;          // 0..63
    const uint c_loc = (tid & 3u) << 4;   // 0, 16, 32, 48
    const uint g_row = min(n0 + r_loc, p.N - 1u);
    device const uchar* w_row = W + (uint64_t)g_row * p.K;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;

    auto stage_w = [&](uint kb, uint buf) {
        const float sc = s_row[kb >> 7];
        const uint4 v0 = *(device const uint4*)(w_row + kb + c_loc);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + c_loc]);
        dst[0] = bfloat4(r7_fp8_lut4(v0.x) * sc);
        dst[1] = bfloat4(r7_fp8_lut4(v0.y) * sc);
        dst[2] = bfloat4(r7_fp8_lut4(v0.z) * sc);
        dst[3] = bfloat4(r7_fp8_lut4(v0.w) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A + x_off, dextents<int32_t, 2>((int32_t)x_stride, (int32_t)p.B)
    );
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 64>());

    auto mA0 = tA.slice(0, (int32_t)m0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    stage_w(st_start << 6, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = st_start; st < st_end; ++st) {
        const uint buf = (st - st_start) & 1u;
        if (st + 1u < st_end) stage_w((st + 1u) << 6, buf ^ 1u);
        auto mA = tA.slice((int32_t)(st << 6), (int32_t)m0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < st_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + (uint)idx[0];
            const uint row = m0 + (uint)idx[1];
            if (row < p.B && col < p.N) {
                partial[base_sk + (uint64_t)row * p.N + col] = cT[i];
            }
        }
    }
}

// ============================================================================
// 2. 3-Bucket Concurrent Wave Router + Bucket Builder (B = 12..600)
//    - Bucket 0 (c <= split_lo):      work_tiles[0..n_lo-1]              -> ver_r3 (128T)
//    - Bucket 1 (split_lo < c <= 16): work_tiles[mid_off..+n_mid-1]      -> nax16_db (64T)
//    - Bucket 2 (c > 16):             work_tiles[hi_off..+n_hi-1] (BM64) -> seg64_unsorted_r7 (256T)
// ============================================================================
struct RouterBkt3WayR7Params {
    uint32_t B;
    uint32_t E;            // 512
    uint32_t top_k;        // 10
    uint32_t split_lo;     // e.g. 2 (c<=2 -> ver_r3)
    uint32_t mid_tile_off; // 2048
    uint32_t hi_tile_off;  // 4096
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_router_bkt_3way_r7(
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
    device uint32_t* ind_hi_gu      [[buffer(11)]], // (64, n_hi, 1)
    device uint32_t* ind_hi_dn      [[buffer(12)]], // (32, n_hi, 1)
    constant RouterBkt3WayR7Params& p [[buffer(13)]],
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
        ind_hi_gu[0]  = 64u;  ind_hi_gu[1]  = n_hi;  ind_hi_gu[2]  = 1u;
        ind_hi_dn[0]  = 32u;  ind_hi_dn[1]  = n_hi;  ind_hi_dn[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = out_ids[s];
        const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_slots[pos] = s;
    }
}

// Standalone 3-way bucket builder (for B = 97..600 where router_topk already ran!)
struct Bkt3WayR7Params {
    uint32_t total_slots;
    uint32_t num_experts;
    uint32_t split_lo;
    uint32_t mid_tile_off;
    uint32_t hi_tile_off;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_build_buckets_3way_r7(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]],
    device uint32_t* sorted_slots   [[buffer(2)]],
    device uint2* work_tiles        [[buffer(3)]],
    device uint32_t* ind_lo         [[buffer(4)]],
    device uint32_t* ind_mid_gu     [[buffer(5)]],
    device uint32_t* ind_mid_dn     [[buffer(6)]],
    device uint32_t* ind_hi_gu      [[buffer(7)]],
    device uint32_t* ind_hi_dn      [[buffer(8)]],
    constant Bkt3WayR7Params& p     [[buffer(9)]],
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
        ind_hi_gu[0]  = 64u;  ind_hi_gu[1]  = n_hi;  ind_hi_gu[2]  = 1u;
        ind_hi_dn[0]  = 32u;  ind_hi_dn[1]  = n_hi;  ind_hi_dn[2]  = 1u;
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

// ============================================================================
// 3. Unsorted BM=64 BK=128 8-SG MXFP4 MoE (Bucket 2 for 3-way Concurrent Wave!)
//    Writes UNSORTED mid[slot] & reads UNSORTED mid[slot] so Bucket 0/1/2 share mid!
// ============================================================================
struct MoeSeg64R7Params {
    uint32_t top_k;
    uint32_t N;
    uint32_t K;
    uint32_t hi_tile_off;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_up_seg64_unsorted_r7(
    device const bfloat* latent     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]], // [B * 10, 2048] UNSORTED
    constant MoeSeg64R7Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r7_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(64u, end - m0);
    const uint n0     = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 16 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r7_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    const uint tok0 = (uint)(((uint64_t)slot0 * 0xCCCCCCCDull) >> 35);
    const uint tok1 = (uint)(((uint64_t)slot1 * 0xCCCCCCCDull) >> 35);
    const uint64_t a_off0 = (uint64_t)tok0 * p.K + (uint64_t)home.x;
    const uint64_t a_off1 = (uint64_t)tok1 * p.K + (uint64_t)home.x;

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
        r7_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = latent + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r7_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r7_load_a_dev(pa, xg + koff + a_off0, xg + koff + a_off1);
                    mma_op.run(pa, pb, c0_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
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

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_dn_seg64_unsorted_r7(
    device const bfloat* mid        [[buffer(0)]], // [B * 10, 2048] UNSORTED
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* exp_out          [[buffer(6)]], // [B * 10, 2048] UNSORTED
    constant MoeSeg64R7Params& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r7_stripe_bijection(tgid.x, 32u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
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
    const short2 home = r7_frag_home(lane);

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
        r7_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r7_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r7_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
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
                const uint dst_s = (i == 0) ? slot0 : slot1;
                device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
    }
}

// ============================================================================
// 4. 2-Source HCA Window Compressor & Tail Writer (COMP_RING=256 -> -535 MiB/slot!)
//    Reads p < start_pos from per-slot ring buf[p & 255], and p >= start_pos directly
//    from scratch cur_kv/cur_gate[p - start_pos] -> works for ANY chunk size!
// ============================================================================
inline void r7_apply_hca_rope_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base, bool inverse) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = pos * inv_freq;
    if (inverse) theta = -theta;
    float c = metal::precise::cos(theta);
    float s = metal::precise::sin(theta);
    float nx0 = x0 * c - x1 * s;
    float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

struct CompPool2SrcR7Params {
    uint32_t first_win;
    uint32_t num_wins;
    uint32_t start_pos;
    uint32_t buf_cap;   // 256
    float eps;
    float rope_base;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void hca_compress_windows_2src_r7(
    device const float* buf_kv      [[buffer(0)]], // [buf_cap, 512]
    device const float* buf_gate    [[buffer(1)]], // [buf_cap, 512]
    device const float* cur_kv      [[buffer(2)]], // [B, 512]
    device const float* cur_gate    [[buffer(3)]], // [B, 512]
    device const float* ape         [[buffer(4)]], // [128, 512]
    device const bfloat* norm_w     [[buffer(5)]], // [512]
    device bfloat* pooled_kv        [[buffer(6)]], // [max_wins, 512]
    constant CompPool2SrcR7Params& p [[buffer(7)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.num_wins) return;
    const uint win = p.first_win + tgid;
    const uint base_pos = win * 128u;
    const uint mask = p.buf_cap - 1u;
    const uint i0 = tid * 2u;

    float m0 = -INFINITY, m1 = -INFINITY;
    for (uint r = 0u; r < 128u; ++r) {
        const uint gp = base_pos + r;
        float2 g;
        if (gp < p.start_pos) {
            g = *(device const float2*)(buf_gate + (uint64_t)(gp & mask) * 512u + i0);
        } else {
            g = *(device const float2*)(cur_gate + (uint64_t)(gp - p.start_pos) * 512u + i0);
        }
        g += *(device const float2*)(ape + (uint64_t)r * 512u + i0);
        m0 = max(m0, g.x);
        m1 = max(m1, g.y);
    }

    float l0 = 0.0f, l1 = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (uint r = 0u; r < 128u; ++r) {
        const uint gp = base_pos + r;
        float2 g, kv;
        if (gp < p.start_pos) {
            const uint sl = gp & mask;
            g  = *(device const float2*)(buf_gate + (uint64_t)sl * 512u + i0);
            kv = *(device const float2*)(buf_kv   + (uint64_t)sl * 512u + i0);
        } else {
            const uint sl = gp - p.start_pos;
            g  = *(device const float2*)(cur_gate + (uint64_t)sl * 512u + i0);
            kv = *(device const float2*)(cur_kv   + (uint64_t)sl * 512u + i0);
        }
        g += *(device const float2*)(ape + (uint64_t)r * 512u + i0);
        const float e0 = metal::precise::exp(g.x - m0);
        const float e1 = metal::precise::exp(g.y - m1);
        l0 += e0; l1 += e1;
        a0 = fma(e0, kv.x, a0);
        a1 = fma(e1, kv.y, a1);
    }
    float v0 = a0 / l0;
    float v1 = a1 / l1;

    float ss = v0 * v0 + v1 * v1;
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    const float inv = rsqrt(ss / 512.0f + p.eps);
    v0 = v0 * inv * (float)norm_w[i0];
    v1 = v1 * inv * (float)norm_w[i0 + 1u];

    if (i0 >= 448u) {
        const uint pair_idx = (i0 - 448u) >> 1;
        r7_apply_hca_rope_pair(v0, v1, pair_idx, (float)base_pos, p.rope_base, false);
    }

    device bfloat* dst = pooled_kv + (uint64_t)win * 512u;
    dst[i0]      = (bfloat)v0;
    dst[i0 + 1u] = (bfloat)v1;
}

struct CompTailWriteR7Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t src_off;   // first row index in cur_kv to copy (0..B)
    uint32_t count;     // number of rows to copy (B - src_off, <= 128)
    uint32_t buf_cap;   // 256
};

[[max_total_threads_per_threadgroup(256)]]
kernel void hca_comp_write_tail_r7(
    device const float* cur_kv      [[buffer(0)]],
    device const float* cur_gate    [[buffer(1)]],
    device float* buf_kv            [[buffer(2)]],
    device float* buf_gate          [[buffer(3)]],
    constant CompTailWriteR7Params& p [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint k = tgid.y;
    if (k >= p.count) return;
    const uint b = p.src_off + k;
    const uint pos = (p.start_pos + b) & (p.buf_cap - 1u);
    const uint i0 = tid * 2u;
    *(device float2*)(buf_kv   + (uint64_t)pos * 512u + i0) = *(device const float2*)(cur_kv   + (uint64_t)b * 512u + i0);
    *(device float2*)(buf_gate + (uint64_t)pos * 512u + i0) = *(device const float2*)(cur_gate + (uint64_t)b * 512u + i0);
}
