#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r4.metal — ERNIE-5.5 Move 37 Round 4 M5 Ultra Super-Kernels
// Credits:
//   - BM=128 BK=128 padded Ws[64*136] 8-SG NAX & direct-gather MoE architecture
//     adapted from @LazyLocalLLM (opt-v8b, https://github.com/LazyLocalLLM/glm53-m5-ultra)
//     building on @u1tra_instinct (drowzeys) and @ashxhart (TensorFold).
// ============================================================================

inline uint r4_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline short2 r4_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

inline float4 r4_fp8_lut4(uint w32) {
    const uchar4 b = as_type<uchar4>(w32);
    return float4(half4(FP8_E4M3_H[b.x], FP8_E4M3_H[b.y], FP8_E4M3_H[b.z], FP8_E4M3_H[b.w]));
}

inline void r4_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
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
inline void r4_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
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
inline void r4_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. 2D Indirect Bucket Builder for BM=128 MXFP4 MoE Prefill (512 experts)
//    ind_gu = (64, n_tiles, 1) [N=2048 / 32], ind_dn = (32, n_tiles, 1) [N=2048 / 64]
// ============================================================================
struct MoeBkt128R4Params {
    uint32_t total_slots; // B * 10
    uint32_t num_experts; // 512
    uint32_t tile_m;      // 128
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_build_buckets_128_r4(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]], // [513]
    device uint32_t* sorted_slots   [[buffer(2)]], // [B * 10]
    device uint2* work_tiles        [[buffer(3)]], // [512 + B*10]
    device uint32_t* ind_gu         [[buffer(4)]], // [3] (64, n_tiles, 1)
    device uint32_t* ind_dn         [[buffer(5)]], // [3] (32, n_tiles, 1)
    constant MoeBkt128R4Params& p   [[buffer(6)]],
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
        ind_gu[0] = 64u; ind_gu[1] = n_tiles; ind_gu[2] = 1u;
        ind_dn[0] = 32u; ind_dn[1] = n_tiles; ind_dn[2] = 1u;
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

struct MoeSegR4Params {
    uint32_t top_k; // 10
    uint32_t N;     // 2048
    uint32_t K;     // 2048
};

// ============================================================================
// 2. Direct-Gather BM=128 BN=64(32G+32U) BK=128 Ws[64*136] 8-SG MXFP4 MoE Gate+Up+SiTU
//    - Eliminates moe_gather_x completely!
//    - 256 threads = 256 exact 32-element MXFP4 blocks (1 uint4 + 1 ue8m0 scale / thread!)
//    - Grid indirect = (64, n_tiles, 1), TG = (256 = 8 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_up_seg128_r4(
    device const bfloat* latent     [[buffer(0)]], // [B, 2048]
    device const uint32_t* offsets  [[buffer(1)]], // [513]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 10]
    device const uint2* work_tiles  [[buffer(3)]], // (e, base)
    device const uchar* w1          [[buffer(4)]], // [512, 2048, 1024] MXFP4 Gate
    device const uchar* s1          [[buffer(5)]], // [512, 2048, 64]   UE8M0
    device const uchar* w3          [[buffer(6)]], // [512, 2048, 1024] MXFP4 Up
    device const uchar* s3          [[buffer(7)]], // [512, 2048, 64]   UE8M0
    device bfloat* mid_sorted       [[buffer(8)]], // [B * 10, 2048]
    constant MoeSegR4Params& p      [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r4_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint n0     = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, padded stride 136 = zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            const uint slot = sorted_s[m0 + (uint)r];
            // Exact magic divide by 10 for uint32 < 2^32
            const uint tok = (uint)(((uint64_t)slot * 0xCCCCCCCDull) >> 35);
            a_off[m][i] = (uint64_t)tok * p.K + (uint64_t)home.x;
        }
    }

    const uint rw    = tid >> 2;          // 0..63
    const uint ch    = tid & 3u;          // 0..3 (exact 32-elem MXFP4 block!)
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u); // 0..31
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
        r4_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = latent + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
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

// ============================================================================
// 3. BM=128 BN=64 BK=128 Ws[64*136] 8-SG MXFP4 MoE Down (direct scatter!)
//    Grid indirect = (32, n_tiles, 1), TG = (256 = 8 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_dn_seg128_r4(
    device const bfloat* mid_sorted [[buffer(0)]], // [B * 10, 2048]
    device const uint32_t* offsets  [[buffer(1)]], // [513]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 10]
    device const uint2* work_tiles  [[buffer(3)]], // (e, base)
    device const uchar* w2          [[buffer(4)]], // [512, 2048, 1024]
    device const uchar* s2          [[buffer(5)]], // [512, 2048, 64]
    device bfloat* exp_out          [[buffer(6)]], // [B * 10, 2048]
    constant MoeSegR4Params& p      [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r4_stripe_bijection(tgid.x, 32u);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint h0     = n_tile * 64u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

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
        r4_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, xr2 + kb + koff, xr3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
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
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint dst_s = sorted_s[m0 + (uint)(tm + rr)];
                    device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 4. 8-SG BM=128 BN=64 BK=128 Ws[64*136] L0-LUT FP8 Dense NAX (128x128 scale!)
//    Supports groups >= 1 (HCA wo_a=8) + flags bit0 mul_sigmoid(aux) / bit1 add(aux)
//    Grid = (ceil(N/64), ceil(B/128), 1), TG = (256 = 8 SGs)
// ============================================================================
struct Fp8SegR4Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;      // multiple of 128
    uint32_t n_kb;   // K >> 7
    uint32_t groups;
    uint32_t flags;  // bit0: mul_sigmoid(aux), bit1: add(aux)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_fp8_seg128_r4(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const float* S         [[buffer(2)]],
    device const bfloat* aux      [[buffer(3)]],
    device bfloat* Y              [[buffer(4)]],
    constant Fp8SegR4Params& p    [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r4_stripe_bijection(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.B || n0 >= p.N) return;
    const int mc = (int)min(128u, p.B - m0);

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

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
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            const float sc = s_row[kb >> 7];
            const uint4 v0 = *(device const uint4*)(w_row + kb);
            const uint4 v1 = *(device const uint4*)(w_row + kb + 16u);
            wdst[0] = bfloat4(r4_fp8_lut4(v0.x) * sc);
            wdst[1] = bfloat4(r4_fp8_lut4(v0.y) * sc);
            wdst[2] = bfloat4(r4_fp8_lut4(v0.z) * sc);
            wdst[3] = bfloat4(r4_fp8_lut4(v0.w) * sc);
            wdst[4] = bfloat4(r4_fp8_lut4(v1.x) * sc);
            wdst[5] = bfloat4(r4_fp8_lut4(v1.y) * sc);
            wdst[6] = bfloat4(r4_fp8_lut4(v1.z) * sc);
            wdst[7] = bfloat4(r4_fp8_lut4(v1.w) * sc);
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
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        auto write_vec4 = [&](uint64_t out_off, float a, float b, float c, float d) {
            if (p.flags & 1u) {
                const float4 g = float4(*(device const bfloat4*)(aux + out_off));
                *(device bfloat4*)(Y + out_off) = bfloat4(
                    (bfloat)((float)(bfloat)a * sigmoid_f32(g.x)),
                    (bfloat)((float)(bfloat)b * sigmoid_f32(g.y)),
                    (bfloat)((float)(bfloat)c * sigmoid_f32(g.z)),
                    (bfloat)((float)(bfloat)d * sigmoid_f32(g.w))
                );
            } else if (p.flags & 2u) {
                const float4 g = float4(*(device const bfloat4*)(aux + out_off));
                *(device bfloat4*)(Y + out_off) = bfloat4(
                    (bfloat)((float)(bfloat)a + g.x),
                    (bfloat)((float)(bfloat)b + g.y),
                    (bfloat)((float)(bfloat)c + g.z),
                    (bfloat)((float)(bfloat)d + g.w)
                );
            } else {
                *(device bfloat4*)(Y + out_off) = bfloat4((bfloat)a, (bfloat)b, (bfloat)c, (bfloat)d);
            }
        };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                if (col0 + 3u < p.N) write_vec4(row_off + col0, c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                if (col1 + 3u < p.N) write_vec4(row_off + col1, c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) write_vec4(row_off + col0, c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                    if (col1 + 3u < p.N) write_vec4(row_off + col1, c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 5. Fused VHA Mix NAX + mul_sigmoid(o_gate) for MLA (eliminates 6 barriers + 6 dispatches!)
// ============================================================================
struct VhaSigR4Params {
    uint32_t B;
    uint32_t D;
};

kernel void vha_mix_nax_sig_r4(
    device bfloat* X            [[buffer(0)]], // [B, 64, D]
    device bfloat* mix          [[buffer(1)]], // [64, 64]
    device const bfloat* o_gate [[buffer(2)]], // [B, 64, D]
    device bfloat* Y            [[buffer(3)]], // [B, 64, D]
    constant VhaSigR4Params& p  [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    const uint b = tgid.y;
    if (b >= p.B) return;
    const uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint64_t boff = (uint64_t)b * 64u * p.D;
    device bfloat* xb = X + boff;
    device bfloat* yb = Y + boff;
    device const bfloat* gb = o_gate + boff;

    auto tM = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mix, dextents<int32_t, 2>(64, 64));
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(xb, dextents<int32_t, 2>((int32_t)p.D, 64));
    auto mX = tX.slice((int32_t)d0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(tM), decltype(mX), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(tM, mX, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = d0 + (uint)idx[0];
            const uint row = (uint)idx[1];
            const uint64_t off = (uint64_t)row * p.D + col;
            yb[off] = (bfloat)((float)(bfloat)cT[i] * sigmoid_f32((float)gb[off]));
        }
    }
}

// ============================================================================
// 6. 8 KB Narrow BN=32 Double-Buffered Split-K FP8 NAX (B=6..32, 2x occupancy!)
//    Grid = (ceil(N/32), sk, 1), TG = (128 = 4 SGs), ONLY 8 KB TG mem!
// ============================================================================
struct Fp8SkBn32R4Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;
    uint32_t groups;
    uint32_t sk;
    uint32_t flags;
};

template <int BM>
inline void r4_fp8_sk_bn32_impl(
    device bfloat* A, device const uchar* W, device const float* S,
    device float* partial, constant Fp8SkBn32R4Params& p,
    uint2 tgid, uint tid, threadgroup bfloat (*smW)[32 * 64]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = r4_stripe_bijection(tgid.x, num_n) * 32u;
    const uint sk_id = tgid.y;
    if (n0 >= p.N || sk_id >= p.sk) return;

    const uint k_blocks = p.K >> 6;
    const uint kb_per = (k_blocks + p.sk - 1u) / p.sk;
    const uint st_start = sk_id * kb_per;
    const uint st_end   = min(k_blocks, st_start + kb_per);
    const uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.B * p.N;

    if (st_start >= st_end) {
        for (uint r = 0u; r < p.B; ++r) {
            for (uint c = tid; c < 32u; c += 128u) {
                if (n0 + c < p.N) partial[base_sk + (uint64_t)r * p.N + n0 + c] = 0.0f;
            }
        }
        return;
    }

    const uint x_stride = p.groups * p.K;
    const uint x_off = (p.groups > 1u) ? ((n0 / (p.N / p.groups)) * p.K) : 0u;
    const uint n_blk = n0 >> 7;
    const uint r_loc = tid >> 2;          // 0..31
    const uint c_loc = (tid & 3u) << 4;   // 0, 16, 32, 48
    const uint g_row = min(n0 + r_loc, p.N - 1u);
    device const uchar* w_row = W + (uint64_t)g_row * p.K;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;

    auto stage_w = [&](uint kb, uint buf) {
        const float sc = s_row[kb >> 7];
        const uint4 v0 = *(device const uint4*)(w_row + kb + c_loc);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + c_loc]);
        dst[0] = bfloat4(r4_fp8_lut4(v0.x) * sc);
        dst[1] = bfloat4(r4_fp8_lut4(v0.y) * sc);
        dst[2] = bfloat4(r4_fp8_lut4(v0.z) * sc);
        dst[3] = bfloat4(r4_fp8_lut4(v0.w) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A + x_off, dextents<int32_t, 2>((int32_t)x_stride, (int32_t)p.B));
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 32>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 32>());

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    stage_w(st_start << 6, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = st_start; st < st_end; ++st) {
        const uint buf = (st - st_start) & 1u;
        if (st + 1u < st_end) stage_w((st + 1u) << 6, buf ^ 1u);
        auto mA = tA.slice((int32_t)(st << 6), 0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < st_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < p.B && col < p.N) partial[base_sk + (uint64_t)row * p.N + col] = cT[i];
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_fp8_nax_sk_bn32_m8_r4(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkBn32R4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][32 * 64]; r4_fp8_sk_bn32_impl<8>(A, W, S, partial, p, tgid, tid, smW); }

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_fp8_nax_sk_bn32_m16_r4(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkBn32R4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][32 * 64]; r4_fp8_sk_bn32_impl<16>(A, W, S, partial, p, tgid, tid, smW); }

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_fp8_nax_sk_bn32_m32_r4(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkBn32R4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][32 * 64]; r4_fp8_sk_bn32_impl<32>(A, W, S, partial, p, tgid, tid, smW); }
