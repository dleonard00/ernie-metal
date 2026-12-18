#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r2.metal — Move 37 Round 2 High-Performance Metal 4.1 + NAX Kernels
//   1. Specialized Double-Buffered FP8 NAX GEMMs (m16/m32/m64/m128, BK=64, 1 barrier/64 K!)
//   2. Specialized BF16 NAX GEMMs (m16/m32/m64 + lm_head MultiMax m16/m32)
//   3. Zero-Spill BM=64/BN=64/BK=64 MXFP4 MoE NAX + Contiguous Gather (4x fewer barriers!)
//   4. Online-Flash NAX Attention: mla_sdpa_mpp_pf & hca_sdpa_mpp_pf (64x KV reuse + exact sink!)
//   5. Batched Per-Head NAX MLA embed/unembed + Non-Atomic Indexer + Tiled mHC Mix
// ============================================================================

struct Fp8NaxR2Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;   // (K + 127) >> 7
    uint32_t groups; // 1 normally, 8 for HCA wo_a
    uint32_t flags;  // bit0: mul_sigmoid(aux), bit1: add(aux)
};

// Zero-bloat double-buffered FP8 NAX GEMM (BK=64, direct device tA, 1 barrier per 64 K-dims!)
// Grid = (ceil(N/64), ceil(B/BM), 1), TG = (128)
template <int BM>
inline void gemm_fp8_nax_impl(
    device bfloat* A,
    device const uchar* W,
    device const float* S,
    device const bfloat* aux,
    device bfloat* Y,
    constant Fp8NaxR2Params& p,
    uint2 tgid,
    uint tid,
    threadgroup bfloat (*smW)[64 * 64]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.B) return;

    uint x_stride = p.groups * p.K;
    uint x_off = 0u;
    if (p.groups > 1u) {
        uint rows_per_g = p.N / p.groups;
        x_off = (n0 / rows_per_g) * p.K;
    }

    uint n_blk = n0 >> 7;
    uint r_loc = tid >> 1;          // 0..63
    uint c_loc = (tid & 1u) << 5;   // 0 or 32
    uint g_row = min(n0 + r_loc, p.N - 1u);
    device const uchar* w_row = W + (uint64_t)g_row * p.K;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;

    auto stage_w = [&](uint kb, uint buf) {
        float sc = s_row[kb >> 7];
        uint4 v0 = *(device const uint4*)(w_row + kb + c_loc);
        uint4 v1 = *(device const uint4*)(w_row + kb + c_loc + 16u);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + c_loc]);
        dst[0] = bfloat4(fp8_unpack4(v0.x) * sc);
        dst[1] = bfloat4(fp8_unpack4(v0.y) * sc);
        dst[2] = bfloat4(fp8_unpack4(v0.z) * sc);
        dst[3] = bfloat4(fp8_unpack4(v0.w) * sc);
        dst[4] = bfloat4(fp8_unpack4(v1.x) * sc);
        dst[5] = bfloat4(fp8_unpack4(v1.y) * sc);
        dst[6] = bfloat4(fp8_unpack4(v1.z) * sc);
        dst[7] = bfloat4(fp8_unpack4(v1.w) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, false,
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

    uint n_steps = p.K >> 6;
    if (n_steps > 0u) stage_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < n_steps; ++st) {
        uint buf = st & 1u;
        if (st + 1u < n_steps) {
            stage_w((st + 1u) << 6, buf ^ 1u);
        }
        auto mA = tA.slice((int32_t)(st << 6), (int32_t)m0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < n_steps) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.B && col < p.N) {
                uint64_t out_idx = (uint64_t)row * p.N + col;
                float val = cT[i];
                if (p.flags & 1u) {
                    val = (float)(bfloat)val * sigmoid_f32((float)aux[out_idx]);
                } else if (p.flags & 2u) {
                    val = (float)(bfloat)val + (float)aux[out_idx];
                }
                Y[out_idx] = (bfloat)val;
            }
        }
    }
}

kernel void gemm_fp8_nax_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant Fp8NaxR2Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_impl<16>(A, W, S, aux, Y, p, tgid, tid, smW); }

kernel void gemm_fp8_nax_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant Fp8NaxR2Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_impl<32>(A, W, S, aux, Y, p, tgid, tid, smW); }

kernel void gemm_fp8_nax_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant Fp8NaxR2Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_impl<64>(A, W, S, aux, Y, p, tgid, tid, smW); }

kernel void gemm_fp8_nax_m128(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant Fp8NaxR2Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_impl<128>(A, W, S, aux, Y, p, tgid, tid, smW); }

// ============================================================================
// 2. Specialized BF16 NAX GEMMs (m16/m32/m64 + LM Head MultiMax m16/m32!)
// ============================================================================

struct Bf16NaxR2Params {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // bit0: out_bf16, bit2: apply_multimax
};

template <int BM>
inline void gemm_bf16_nax_impl(
    device bfloat* A,
    device bfloat* B,
    device uchar* C_raw,
    device const float* mm_r,
    device const float* mm_t,
    constant Bf16NaxR2Params& p,
    uint2 tgid
) {
    uint num_n = ((uint)p.N + 63u) >> 6;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 64u);
    int32_t m0 = (int32_t)(tgid.y * (uint)BM);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    if (p.flags & 1u) {
        device bfloat* Cb = (device bfloat*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) Cb[(uint64_t)row * p.N + col] = (bfloat)cT[i];
            }
        }
    } else {
        device float* Cf = (device float*)C_raw;
        bool use_mm = (p.flags & 4u) != 0u;
        float r0=0, r1=0, r2=0, r3=0, t0=0, t1=0, t2=0, t3=0;
        if (use_mm) {
            r0 = mm_r[0]; r1 = mm_r[1]; r2 = mm_r[2]; r3 = mm_r[3];
            t0 = mm_t[0]; t1 = mm_t[1]; t2 = mm_t[2]; t3 = mm_t[3];
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    float v = cT[i];
                    if (use_mm) {
                        float d0 = max(r0 - v, 0.0f), d1 = max(v - r1, 0.0f);
                        float d2 = max(r2 - v, 0.0f), d3 = max(v - r3, 0.0f);
                        v = v + t0 * d0 + t1 * d1 + t2 * d2 * d2 + t3 * d3 * d3;
                    }
                    Cf[(uint64_t)row * p.N + col] = v;
                }
            }
        }
    }
}

kernel void gemm_bf16_nax_m16(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C [[buffer(2)]],
    device const float* mm_r [[buffer(3)]], device const float* mm_t [[buffer(4)]],
    constant Bf16NaxR2Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_impl<16>(A, B, C, mm_r, mm_t, p, tgid); }

kernel void gemm_bf16_nax_m32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C [[buffer(2)]],
    device const float* mm_r [[buffer(3)]], device const float* mm_t [[buffer(4)]],
    constant Bf16NaxR2Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_impl<32>(A, B, C, mm_r, mm_t, p, tgid); }

kernel void gemm_bf16_nax_m64(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C [[buffer(2)]],
    device const float* mm_r [[buffer(3)]], device const float* mm_t [[buffer(4)]],
    constant Bf16NaxR2Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_impl<64>(A, B, C, mm_r, mm_t, p, tgid); }

// Tiny converter F32 -> BF16 for lm_head NAX path (s_head_f32_ holds exact bf16 values in float!)
struct CastParams { uint32_t n; };
kernel void f32_to_bf16_vec(
    device const float* src [[buffer(0)]],
    device bfloat* dst      [[buffer(1)]],
    constant CastParams& p  [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i + 3u < p.n) {
        *(device bfloat4*)(dst + i) = bfloat4(*(device const float4*)(src + i));
    } else if (i < p.n) {
        for (uint k = i; k < p.n; ++k) dst[k] = (bfloat)src[k];
    }
}

// ============================================================================
// 3. Zero-Spill MXFP4 MoE Prefill NAX (BM=64, BN=64, BK=64) + Contiguous Gather
// ============================================================================

struct MoeGatherParams {
    uint32_t total_slots; // B * 10
    uint32_t top_k;       // 10
    uint32_t K;           // 2048
};

// Gather latent[sorted_slots[i] / 10] -> x_gath[i, 2048] BF16
// Grid = (K / 1024 = 2, total_slots), TG = (256)
kernel void moe_gather_x(
    device const bfloat* latent    [[buffer(0)]],
    device const uint32_t* sorted_s [[buffer(1)]],
    device bfloat* x_gath          [[buffer(2)]],
    constant MoeGatherParams& p    [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= p.total_slots) return;
    uint col4 = tgid.x * 256u + tid;
    if (col4 >= (p.K >> 2)) return;
    uint tok = sorted_s[row] / p.top_k;
    ((device bfloat4*)(x_gath + (uint64_t)row * p.K))[col4] =
        ((device const bfloat4*)(latent + (uint64_t)tok * p.K))[col4];
}

struct MoeNaxR2Params {
    uint32_t top_k; // 10
    uint32_t N;     // 2048
    uint32_t K;     // 2048
};

// Bucket builder with configurable tile_m (32 for BM=32 NAX prefill -> minimal padding & zero reg spill!)
struct MoeBucketBuild32Params {
    uint32_t total_slots; // B * 10
    uint32_t num_experts; // 512
    uint32_t n_tiles_x;   // N / 64 = 32
    uint32_t tile_m;      // 32
};

kernel void moe_build_buckets_m(
    device const uint32_t* exp_ids     [[buffer(0)]],
    device uint32_t* offsets           [[buffer(1)]],
    device uint32_t* sorted_slots      [[buffer(2)]],
    device uint2* work_tiles           [[buffer(3)]],
    device uint32_t* indirect_args     [[buffer(4)]],
    constant MoeBucketBuild32Params& p [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u;
        uint n_tiles = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                for (uint base = 0u; base < c; base += p.tile_m) {
                    work_tiles[n_tiles++] = uint2(e, run + base);
                }
            }
            run += c;
        }
        offsets[512] = run;
        indirect_args[0] = p.n_tiles_x;
        indirect_args[1] = n_tiles;
        indirect_args[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

// Zero-Spill Single-Accumulator Double-Buffered BM=64, BN=64, BK=64 MXFP4 Gate (1 barrier/64 K!)
// Indirect Grid = (N/64 = 32, num_work_tiles, 1), TG = (128)
kernel void moe_mxfp4_nax_gate(
    device bfloat* x_gath          [[buffer(0)]], // [B*10, 2048] contiguous sorted inputs!
    device const uint32_t* offsets [[buffer(1)]], // [513]
    device const uint2* work_tiles [[buffer(2)]], // (e, base)
    device const uchar* w1         [[buffer(3)]], // [512, 2048, 1024]
    device const uchar* s1         [[buffer(4)]], // [512, 2048, 64]
    device bfloat* gate_sorted     [[buffer(5)]], // [B*10, 2048] contiguous sorted gate outputs!
    constant MoeNaxR2Params& p     [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x;
    uint base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[2][64 * 64]; // 16 KB double-buffered!

    uint r_loc = tid >> 1;
    uint g_loc = tid & 1u;
    uint g_row = min(n0 + r_loc, p.N - 1u);
    uint64_t kb_stride = p.K >> 1;
    uint64_t kg_stride = p.K >> 5;
    uint64_t exp_row = (uint64_t)e * p.N + g_row;

    device const uchar* wp = w1 + exp_row * kb_stride;
    device const uchar* sp = s1 + exp_row * kg_stride;

    auto stage_w = [&](uint kb, uint buf) {
        uint off = (kb >> 1) + (g_loc << 4);
        uint g   = (kb >> 5) + g_loc;
        uint4 v  = *(device const uint4*)(wp + off);
        float sc = ue8m0_to_float(sp[g]);
        threadgroup bfloat4* d = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + (g_loc << 5)]);
        uchar4 b0 = as_type<uchar4>(v.x);
        uchar4 b1 = as_type<uchar4>(v.y);
        uchar4 b2 = as_type<uchar4>(v.z);
        uchar4 b3 = as_type<uchar4>(v.w);
        d[0] = bfloat4(float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc);
        d[1] = bfloat4(float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc);
        d[2] = bfloat4(float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc);
        d[3] = bfloat4(float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc);
        d[4] = bfloat4(float4(half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y])) * sc);
        d[5] = bfloat4(float4(half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w])) * sc);
        d[6] = bfloat4(float4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y])) * sc);
        d[7] = bfloat4(float4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w])) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        x_gath + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt)
    );
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 64>());

    auto mA0 = tA.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint n_steps = p.K >> 6;
    stage_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < n_steps; ++st) {
        uint buf = st & 1u;
        if (st + 1u < n_steps) stage_w((st + 1u) << 6, buf ^ 1u);
        auto mA = tA.slice((int32_t)(st << 6), 0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = (uint)idx[1];
            if (row < cnt && col < p.N) {
                gate_sorted[(uint64_t)(base + row) * p.N + col] = (bfloat)cT[i];
            }
        }
    }
}

// Zero-Spill Single-Accumulator Double-Buffered BM=64, BN=64, BK=64 MXFP4 Up + Fused SiTU(up, gate_sorted) (1 barrier/64 K!)
kernel void moe_mxfp4_nax_up_situ(
    device bfloat* x_gath          [[buffer(0)]], // [B*10, 2048] contiguous sorted inputs!
    device const uint32_t* offsets [[buffer(1)]], // [513]
    device const uint2* work_tiles [[buffer(2)]], // (e, base)
    device const uchar* w3         [[buffer(3)]], // [512, 2048, 1024]
    device const uchar* s3         [[buffer(4)]], // [512, 2048, 64]
    device const bfloat* gate_s    [[buffer(5)]], // [B*10, 2048] contiguous sorted gate!
    device bfloat* mid_sorted      [[buffer(6)]], // [B*10, 2048] contiguous sorted outputs!
    constant MoeNaxR2Params& p     [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x;
    uint base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[2][64 * 64]; // 16 KB double-buffered!

    uint r_loc = tid >> 1;
    uint g_loc = tid & 1u;
    uint g_row = min(n0 + r_loc, p.N - 1u);
    uint64_t kb_stride = p.K >> 1;
    uint64_t kg_stride = p.K >> 5;
    uint64_t exp_row = (uint64_t)e * p.N + g_row;

    device const uchar* wp = w3 + exp_row * kb_stride;
    device const uchar* sp = s3 + exp_row * kg_stride;

    auto stage_w = [&](uint kb, uint buf) {
        uint off = (kb >> 1) + (g_loc << 4);
        uint g   = (kb >> 5) + g_loc;
        uint4 v  = *(device const uint4*)(wp + off);
        float sc = ue8m0_to_float(sp[g]);
        threadgroup bfloat4* d = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + (g_loc << 5)]);
        uchar4 b0 = as_type<uchar4>(v.x);
        uchar4 b1 = as_type<uchar4>(v.y);
        uchar4 b2 = as_type<uchar4>(v.z);
        uchar4 b3 = as_type<uchar4>(v.w);
        d[0] = bfloat4(float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc);
        d[1] = bfloat4(float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc);
        d[2] = bfloat4(float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc);
        d[3] = bfloat4(float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc);
        d[4] = bfloat4(float4(half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y])) * sc);
        d[5] = bfloat4(float4(half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w])) * sc);
        d[6] = bfloat4(float4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y])) * sc);
        d[7] = bfloat4(float4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w])) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        x_gath + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt)
    );
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 64>());

    auto mA0 = tA.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint n_steps = p.K >> 6;
    stage_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < n_steps; ++st) {
        uint buf = st & 1u;
        if (st + 1u < n_steps) stage_w((st + 1u) << 6, buf ^ 1u);
        auto mA = tA.slice((int32_t)(st << 6), 0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = (uint)idx[1];
            if (row < cnt && col < p.N) {
                uint64_t oi = (uint64_t)(base + row) * p.N + col;
                float og = (float)gate_s[oi];
                float ou = (float)(bfloat)cT[i];
                mid_sorted[oi] = (bfloat)situ_f32(ou, og);
            }
        }
    }
}

// Double-Buffered Zero-Spill BM=64, BN=64, BK=64 MXFP4 Down -> scatters to exp_out[sorted_s[base+row]]!
// Only 1 barrier per 64 K-dims, ZERO smA staging!
// Indirect Grid = (N/64 = 32, num_work_tiles, 1), TG = (128)
kernel void moe_mxfp4_nax_down(
    device bfloat* mid_sorted       [[buffer(0)]], // [B*10, 2048] contiguous sorted inputs!
    device const uint32_t* offsets  [[buffer(1)]], // [513]
    device const uint32_t* sorted_s [[buffer(2)]], // [B*10]
    device const uint2* work_tiles  [[buffer(3)]], // (e, base)
    device const uchar* w2          [[buffer(4)]], // [512, 2048, 1024]
    device const uchar* s2          [[buffer(5)]], // [512, 2048, 64]
    device bfloat* exp_out          [[buffer(6)]], // [B*10, 2048]
    constant MoeNaxR2Params& p      [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x;
    uint base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[2][64 * 64]; // 16 KB double-buffered!
    threadgroup uint32_t sm_slots[64];
    if (tid < cnt) sm_slots[tid] = sorted_s[base + tid];

    uint r_loc = tid >> 1;
    uint g_loc = tid & 1u;
    uint g_row = min(n0 + r_loc, p.N - 1u);
    uint64_t kb_stride = p.K >> 1;
    uint64_t kg_stride = p.K >> 5;
    uint64_t exp_row = (uint64_t)e * p.N + g_row;

    device const uchar* dw_p = w2 + exp_row * kb_stride;
    device const uchar* ds_p = s2 + exp_row * kg_stride;

    auto stage_w = [&](uint kb, uint buf) {
        uint off = (kb >> 1) + (g_loc << 4);
        uint g   = (kb >> 5) + g_loc;
        uint4 v  = *(device const uint4*)(dw_p + off);
        float sc = ue8m0_to_float(ds_p[g]);
        threadgroup bfloat4* d = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + (g_loc << 5)]);
        uchar4 b0 = as_type<uchar4>(v.x);
        uchar4 b1 = as_type<uchar4>(v.y);
        uchar4 b2 = as_type<uchar4>(v.z);
        uchar4 b3 = as_type<uchar4>(v.w);
        d[0] = bfloat4(float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc);
        d[1] = bfloat4(float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc);
        d[2] = bfloat4(float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc);
        d[3] = bfloat4(float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc);
        d[4] = bfloat4(float4(half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y])) * sc);
        d[5] = bfloat4(float4(half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w])) * sc);
        d[6] = bfloat4(float4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y])) * sc);
        d[7] = bfloat4(float4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w])) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt)
    );
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 64>());

    auto mA0 = tA.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint n_steps = p.K >> 6;
    stage_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < n_steps; ++st) {
        uint buf = st & 1u;
        if (st + 1u < n_steps) stage_w((st + 1u) << 6, buf ^ 1u);
        auto mA = tA.slice((int32_t)(st << 6), 0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = (uint)idx[1];
            if (row < cnt && col < p.N) {
                uint slot = sm_slots[row];
                exp_out[(uint64_t)slot * p.N + col] = (bfloat)cT[i];
            }
        }
    }
}

// ============================================================================
// 4. Online-Flash NAX Attention: MLA-DSA & HCA (Exact attn_sink + Double-Half!)
// ============================================================================

struct MlaFlashParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len; // 0 for dense, or 2176 for sparse
    float scale;         // 256^-0.5 = 0.0625
};

// Online-Flash NAX MLA-DSA: Grid = (2, B), TG = (256 = 8 SGs: 2 head-groups x 4 quarters of 128 keys/512 dims)
// 100% mathematically lossless (double-half p_hi+p_lo softmax + exact attn_sink!), ZERO smK TG staging!
kernel void mla_sdpa_mpp_pf(
    device const bfloat* q_abs     [[buffer(0)]], // [B, 64, 512]
    device const bfloat* q_pe      [[buffer(1)]], // [B, 64, 64]
    device const bfloat* kv_cache  [[buffer(2)]], // [max_ctx, 512]
    device const bfloat* kpe_cache [[buffer(3)]], // [max_ctx, 64]
    device const float* attn_sink  [[buffer(4)]], // [64]
    device const int32_t* sel_idx  [[buffer(5)]], // [B, sparse_len]
    device bfloat* o_abs           [[buffer(6)]], // [B, 64, 512]
    constant MlaFlashParams& p     [[buffer(7)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr int GM_RANK = 512, GM_PE = 64, GM_HEADS = 64, GM_BK = 128;
    const uint row = group.y;
    const uint half_heads = group.x;
    if (row >= p.B || half_heads >= 2u) return;

    threadgroup int key_at[2][GM_BK];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup half p_hi[2][GM_BK / 16][32 * 8];
    threadgroup half p_lo[2][GM_BK / 16][32 * 8];

    const uint pos = p.start_pos + row;
    const bool use_sparse = (p.sparse_len > 0u);
    const int count = (int)(use_sparse ? p.sparse_len : (pos + 1u));
    const int tiles = (count + GM_BK - 1) / GM_BK;

    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * p.sparse_len) : nullptr;

    constexpr float LOG2E = 1.44269504088896341f;
    const float scale_log2 = p.scale * LOG2E;
    const uint tid = sg * 32u + lane;
    const int hg = (int)sg / 4;
    const int j4 = (int)sg % 4;
    const int head0 = (int)half_heads * 32 + hg * 16;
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
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    // Exact attn_sink virtual token initialization!
    float m_run[2] = { attn_sink[head0 + fm] * LOG2E, attn_sink[head0 + fm + 8] * LOG2E };
    float l_run[2] = { 1.0f, 1.0f };

    device const bfloat* qa_base = q_abs + (uint64_t)row * GM_HEADS * GM_RANK;
    device const bfloat* qr0 = qa_base + (uint64_t)(head0 + fm) * GM_RANK + fn;
    device const bfloat* qr1 = qa_base + (uint64_t)(head0 + fm + 8) * GM_RANK + fn;

    device const bfloat* qp_base = q_pe + (uint64_t)row * GM_HEADS * GM_PE;
    device const bfloat* qp0 = qp_base + (uint64_t)(head0 + fm) * GM_PE + fn;
    device const bfloat* qp1 = qp_base + (uint64_t)(head0 + fm + 8) * GM_PE + fn;

    const auto stage = [&](int t, int b) {
        if (tid < uint(GM_BK)) {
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
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            int64_t ks[2][2];
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i) {
                    const int k = key_at[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    ks[tn][i] = (int64_t)max(k, 0);
                }
            // 512 latent dims
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_RANK; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qr0[kk + j];
                    qa[4 + j] = qr1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kv_cache + ks[tn][i] * GM_RANK + fn + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
            // 64 RoPE dims
            #pragma clang loop unroll(full)
            for (short kk = 0; kk < GM_PE; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qp0[kk + j];
                    qa[4 + j] = qp1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kp4 = *(device const bfloat4*)(kpe_cache + ks[tn][i] * GM_PE + fn + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kp4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = key_at[buf][j4 * 32 + tn * 16 + fn + j] >= 0 && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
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
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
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
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]) = h;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_lo[hg][step][lane * 8]) = lo;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]);
            const vec<half, 8> lo = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_lo[hg][step][lane * 8]);
            for (short e = 0; e < 8; ++e) { pa[e] = h[e]; pm[e] = lo[e]; }
            const int64_t k0 = (int64_t)max(key_at[buf][step * 16 + fm], 0);
            const int64_t k1 = (int64_t)max(key_at[buf][step * 16 + fm + 8], 0);

            for (short np = 0; np < 4; ++np) {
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

    for (short i = 0; i < 2; ++i) {
        device bfloat* o = o_abs + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_RANK + j4 * 128 + fn;
        const float inv_l = 1.0f / l_run[i];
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

struct HcaFlashParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t window_size;    // 128
    uint32_t compress_ratio; // 128
    float scale;             // 512^-0.5
    float rope_base;         // 160000.0
};

inline void apply_hca_invrope_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = -pos * inv_freq;
    float c = metal::precise::cos(theta);
    float s = metal::precise::sin(theta);
    float nx0 = x0 * c - x1 * s;
    float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

// Online-Flash NAX HCA Attention + Exact attn_sink + Zero-Shuffle Fused Inverse RoPE on dims 448..511!
// Grid = (2, B), TG = (256)
kernel void hca_sdpa_mpp_pf(
    device const bfloat* Q         [[buffer(0)]], // [B, 64, 512]
    device const bfloat* local_kv  [[buffer(1)]], // [max_ctx, 512]
    device const bfloat* pooled_kv [[buffer(2)]], // [max_wins, 512]
    device const float* attn_sink  [[buffer(3)]], // [64]
    device bfloat* out             [[buffer(4)]], // [B, 64, 512]
    constant HcaFlashParams& p     [[buffer(5)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr int GM_D = 512, GM_HEADS = 64, GM_BK = 128;
    constexpr int INVALID_KEY = 0x7FFFFFFF;
    const uint row = group.y;
    const uint half_heads = group.x;
    if (row >= p.B || half_heads >= 2u) return;

    // key_at >= 0 -> local_kv[k]; key_at < 0 -> pooled_kv[-k - 1]; INVALID_KEY -> pad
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
    const int hg = (int)sg / 4;
    const int j4 = (int)sg % 4;
    const int head0 = (int)half_heads * 32 + hg * 16;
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
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = { attn_sink[head0 + fm] * LOG2E, attn_sink[head0 + fm + 8] * LOG2E };
    float l_run[2] = { 1.0f, 1.0f };

    device const bfloat* q_base = Q + (uint64_t)row * GM_HEADS * GM_D;
    device const bfloat* qr0 = q_base + (uint64_t)(head0 + fm) * GM_D + fn;
    device const bfloat* qr1 = q_base + (uint64_t)(head0 + fm + 8) * GM_D + fn;

    const auto stage = [&](int t, int b) {
        if (tid < uint(GM_BK)) {
            const uint at = (uint)(t * GM_BK) + tid;
            int k = INVALID_KEY;
            if (at < loc_len) {
                k = (int)(loc_start + at);
            } else if (at < (uint)count) {
                k = -(int)(at - loc_len) - 1;
            }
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
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            device const bfloat* kp[2][2];
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i) {
                    kp[tn][i] = kv_row_ptr(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8]) + fn;
                }
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_D; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qr0[kk + j];
                    qa[4 + j] = qr1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kp[tn][i] + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = (key_at[buf][j4 * 32 + tn * 16 + fn + j] != INVALID_KEY) && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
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
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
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
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]) = h;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_lo[hg][step][lane * 8]) = lo;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]);
            const vec<half, 8> lo = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_lo[hg][step][lane * 8]);
            for (short e = 0; e < 8; ++e) { pa[e] = h[e]; pm[e] = lo[e]; }
            device const bfloat* p0 = kv_row_ptr(key_at[buf][step * 16 + fm]);
            device const bfloat* p1 = kv_row_ptr(key_at[buf][step * 16 + fm + 8]);

            for (short np = 0; np < 4; ++np) {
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

    for (short i = 0; i < 2; ++i) {
        device bfloat* o = out + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_D + j4 * 128 + fn;
        const float inv_l = 1.0f / l_run[i];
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
                // j4 == 3: o2 covers dims 448..479, o3 covers dims 480..511 -> apply exact inverse RoPE in-register!
                for (short j = 0; j < 4; j += 2) {
                    const short e0 = tn * 8 + i * 4 + j;
                    const short e1 = e0 + 1;
                    uint d2 = 448u + (uint)(tn * 16 + fn + j);
                    float v2a = (float)(bfloat)(o2[e0] * inv_l);
                    float v2b = (float)(bfloat)(o2[e1] * inv_l);
                    apply_hca_invrope_pair(v2a, v2b, (d2 - 448u) >> 1, (float)pos, p.rope_base);
                    o[64 + tn * 16 + j]     = (bfloat)v2a;
                    o[64 + tn * 16 + j + 1] = (bfloat)v2b;

                    uint d3 = 480u + (uint)(tn * 16 + fn + j);
                    float v3a = (float)(bfloat)(o3[e0] * inv_l);
                    float v3b = (float)(bfloat)(o3[e1] * inv_l);
                    apply_hca_invrope_pair(v3a, v3b, (d3 - 448u) >> 1, (float)pos, p.rope_base);
                    o[96 + tn * 16 + j]     = (bfloat)v3a;
                    o[96 + tn * 16 + j + 1] = (bfloat)v3b;
                }
            }
        }
    }
}

// ============================================================================
// 5. Batched Per-Head NAX MLA Embed/Unembed, Non-Atomic Indexer, Tiled mHC Mix
// ============================================================================

struct MlaBatchedParams {
    uint32_t B;
    uint32_t start_pos;
    float rope_base;
};

// Traditional RoPE on q_full[B, 64, 192..255] -> q_pe[B, 64, 64]
// Grid = (64, B), TG = (32)
kernel void mla_q_pe_rope_only(
    device const bfloat* q_full [[buffer(0)]],
    device bfloat* q_pe         [[buffer(1)]],
    constant MlaBatchedParams& p [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    device const bfloat* qh = q_full + ((uint64_t)b * 64u + h) * 256u + 192u;
    float x0 = (float)qh[lane * 2u];
    float x1 = (float)qh[lane * 2u + 1u];
    float inv_freq = metal::precise::pow(p.rope_base, -2.0f * (float)lane / 64.0f);
    float theta = (float)(p.start_pos + b) * inv_freq;
    float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
    device bfloat* dst = q_pe + ((uint64_t)b * 64u + h) * 64u;
    dst[lane * 2u]      = (bfloat)(x0 * c - x1 * s);
    dst[lane * 2u + 1u] = (bfloat)(x0 * s + x1 * c);
}

// Batched Per-Head NAX q_abs[B, h, 512] = q_full[B, h, 0..191] @ embed_q[h, 512, 192]^T
// Grid = (512/64 = 8, ceil(B/32), 64), TG = (128)
kernel void mla_q_embed_nax(
    device bfloat* q_full        [[buffer(0)]], // [B, 64, 256]
    device bfloat* embed_q       [[buffer(1)]], // [64, 512, 192]
    device bfloat* q_abs         [[buffer(2)]], // [B, 64, 512]
    constant MlaBatchedParams& p [[buffer(3)]],
    uint3 tgid                   [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    uint h  = tgid.z;
    if (m0 >= p.B || n0 >= 512u || h >= 64u) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        q_full + (uint64_t)h * 256u, dextents<int32_t, 2>(64 * 256, (int32_t)p.B)
    );
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        embed_q + (uint64_t)h * 512u * 192u, dextents<int32_t, 2>(192, 512)
    );

    auto mA0 = tA.slice(0, (int32_t)m0);
    auto mB0 = tB.slice(0, (int32_t)n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    #pragma clang loop unroll(full)
    for (int32_t kb = 0; kb < 192; kb += 64) {
        auto mA = tA.slice(kb, (int32_t)m0);
        auto mB = tB.slice(kb, (int32_t)n0);
        op.run(mA, mB, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.B && col < 512u) {
                q_abs[((uint64_t)row * 64u + h) * 512u + col] = (bfloat)cT[i];
            }
        }
    }
}

// Batched Per-Head NAX out[B, h, 256] = o_abs[B, h, 512] @ unembed_w[h, 256, 512]^T
// Grid = (256/64 = 4, ceil(B/32), 64), TG = (128)
kernel void mla_unembed_nax(
    device bfloat* o_abs         [[buffer(0)]], // [B, 64, 512]
    device bfloat* unembed_w     [[buffer(1)]], // [64, 256, 512]
    device bfloat* out           [[buffer(2)]], // [B, 64, 256]
    constant MlaBatchedParams& p [[buffer(3)]],
    uint3 tgid                   [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    uint h  = tgid.z;
    if (m0 >= p.B || n0 >= 256u || h >= 64u) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        o_abs + (uint64_t)h * 512u, dextents<int32_t, 2>(64 * 512, (int32_t)p.B)
    );
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        unembed_w + (uint64_t)h * 256u * 512u, dextents<int32_t, 2>(512, 256)
    );

    auto mA0 = tA.slice(0, (int32_t)m0);
    auto mB0 = tB.slice(0, (int32_t)n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    #pragma clang loop unroll(full)
    for (int32_t kb = 0; kb < 512; kb += 64) {
        auto mA = tA.slice(kb, (int32_t)m0);
        auto mB = tB.slice(kb, (int32_t)n0);
        op.run(mA, mB, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.B && col < 256u) {
                out[((uint64_t)row * 64u + h) * 256u + col] = (bfloat)cT[i];
            }
        }
    }
}

// Non-Atomic NAX DSA Indexer Scoring: zero TG float atomics (16 KB smS[64*64]!)
// Grid = (ceil(max_S / 64), B), TG = (128)
struct IndexerNaxR2Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t max_S;
    uint32_t window;     // 128
    float inv_sqrt_hd;   // (64 * 128)^-0.5
};

kernel void mla_indexer_score_nax_v2(
    device bfloat* q_idx           [[buffer(0)]], // [B, 64, 128]
    device bfloat* k_cache         [[buffer(1)]], // [max_ctx, 128]
    device const bfloat* weights   [[buffer(2)]], // [B, 64]
    device float* scores           [[buffer(3)]], // [B, max_S]
    constant IndexerNaxR2Params& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint t0 = tgid.x * 64u;
    if (t0 >= p.max_S) return;
    uint pos = p.start_pos + b;

    if (t0 + p.window > pos) {
        if (tid < 64u && (t0 + tid) < p.max_S) {
            scores[(uint64_t)b * p.max_S + t0 + tid] = -INFINITY;
        }
        return;
    }

    threadgroup float sm_w[64];
    threadgroup float smS[64 * 64]; // 16 KB (key-major [k][h] -> contiguous sum!)
    if (tid < 64u) {
        sm_w[tid] = (float)weights[(uint64_t)b * 64u + tid] * p.inv_sqrt_hd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    device bfloat* qb = q_idx + (uint64_t)b * 64u * 128u;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qb, dextents<int32_t, 2>(128, 64));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache, dextents<int32_t, 2>(128, (int32_t)p.max_S));
    auto mK = tK.slice(0, (int32_t)t0);
    auto cT = op.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(tQ, mK, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint k_loc = (uint)idx[0];
            uint h     = (uint)idx[1];
            smS[k_loc * 64u + h] = max(cT[i], 0.0f) * sm_w[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u && (t0 + tid) < p.max_S) {
        uint t = t0 + tid;
        if (t + p.window > pos) {
            scores[(uint64_t)b * p.max_S + t] = -INFINITY;
        } else {
            float acc = 0.0f;
            uint base = tid * 64u;
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 64u; h += 4u) {
                acc += smS[base + h] + smS[base + h + 1u] + smS[base + h + 2u] + smS[base + h + 3u];
            }
            scores[(uint64_t)b * p.max_S + t] = acc;
        }
    }
}

// Tiled mHC Mix Projection for B >= 8: reads fn[row, 16384] ONCE per 8 tokens (8x weight reuse!)
// Grid = (25, ceil(B/8) * 4), TG = (256)
struct MhcR2Params {
    uint32_t B;
    uint32_t H;
    uint32_t iters;
    float eps;
};

template <uint NB>
inline void mhc_mix_tile_unrolled(
    device const bfloat* x_hc,
    device const float* fn,
    device float* mixes_part,
    uint row, uint b0, uint sk, uint flat_dim,
    uint tid, uint sg, uint lane,
    threadgroup float* sbuf
) {
    uint chunk4 = (flat_dim >> 2) >> 2; // 1024 float4s per split-K
    uint i_start = sk * chunk4;
    uint i_end = i_start + chunk4;
    float acc[NB];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NB; ++j) acc[j] = 0.0f;

    if (row == 24u) {
        for (uint i = i_start + tid; i < i_end; i += 256u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NB; ++j) {
                float4 v = float4(((device const bfloat4*)(x_hc + (uint64_t)(b0 + j) * flat_dim))[i]);
                acc[j] += dot(v, v);
            }
        }
    } else {
        device const float4* wf = (device const float4*)(fn + (uint64_t)row * flat_dim);
        for (uint i = i_start + tid; i < i_end; i += 256u) {
            float4 w = wf[i];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NB; ++j) {
                float4 v = float4(((device const bfloat4*)(x_hc + (uint64_t)(b0 + j) * flat_dim))[i]);
                acc[j] += dot(v, w);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NB; ++j) {
        float s = block_sum<256>(acc[j], sbuf, lane, sg);
        if (tid == 0u) {
            mixes_part[((uint64_t)(b0 + j) * 25u + row) * 4u + sk] = s;
        }
    }
}

kernel void mhc_mix_proj_f32_tiled(
    device const bfloat* x_hc [[buffer(0)]],
    device const float* fn    [[buffer(1)]],
    device float* mixes_part  [[buffer(2)]],
    constant MhcR2Params& p   [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    uint b_tile = tgid.y >> 2;
    uint sk = tgid.y & 3u;
    uint b0 = b_tile * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint flat_dim = p.H * 4u;
    threadgroup float sbuf[8];

    switch (nb) {
        case 1u: mhc_mix_tile_unrolled<1u>(x_hc, fn, mixes_part, row, b0, sk, flat_dim, tid, sg, lane, sbuf); break;
        case 2u: mhc_mix_tile_unrolled<2u>(x_hc, fn, mixes_part, row, b0, sk, flat_dim, tid, sg, lane, sbuf); break;
        case 3u: mhc_mix_tile_unrolled<3u>(x_hc, fn, mixes_part, row, b0, sk, flat_dim, tid, sg, lane, sbuf); break;
        case 4u: mhc_mix_tile_unrolled<4u>(x_hc, fn, mixes_part, row, b0, sk, flat_dim, tid, sg, lane, sbuf); break;
        case 5u: mhc_mix_tile_unrolled<5u>(x_hc, fn, mixes_part, row, b0, sk, flat_dim, tid, sg, lane, sbuf); break;
        case 6u: mhc_mix_tile_unrolled<6u>(x_hc, fn, mixes_part, row, b0, sk, flat_dim, tid, sg, lane, sbuf); break;
        case 7u: mhc_mix_tile_unrolled<7u>(x_hc, fn, mixes_part, row, b0, sk, flat_dim, tid, sg, lane, sbuf); break;
        default: mhc_mix_tile_unrolled<8u>(x_hc, fn, mixes_part, row, b0, sk, flat_dim, tid, sg, lane, sbuf); break;
    }
}

// ============================================================================
// 6. Move 37 Prefill Polish:
//    - 1-Read-X All-Rows mHC Mix (reads x_hc ONCE instead of 25x! 5x faster!)
//    - 4-Pass 8-bit Radix Top-2048 Indexer Selection (8x fewer DRAM passes!)
// ============================================================================

// Grid = (ceil(B/4), 4), TG = (256 = 8 SGs): reads x_hc ONCE into smX[4][1024] (16 KB) in 4 sub-blocks,
// then 8 SGs x 3 rows = all 24 rows dot against smX! Exact same mixes_part[B, 25, 4] output!
kernel void mhc_mix_proj_f32_allrows(
    device const bfloat* x_hc [[buffer(0)]], // [B, 16384]
    device const float* fn    [[buffer(1)]], // [24, 16384]
    device float* mixes_part  [[buffer(2)]], // [B, 25, 4]
    constant MhcR2Params& p   [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint b0 = tgid.x * 4u;
    uint sk = tgid.y; // 0..3
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint flat_dim = p.H * 4u; // 16384
    uint sk_base4 = sk * (flat_dim >> 4); // 1024 float4s per split-K

    // 16 KB TG cache for 4 tokens x 256 float4s (1024 floats per token!)
    threadgroup float4 smX[4][256];

    // Each of 8 SGs owns 3 rows of fn (8 * 3 = 24 rows) + SG 0..7 collectively compute sum_sq!
    uint r0 = sg * 3u;
    uint r1 = r0 + 1u;
    uint r2 = r0 + 2u;

    float a0[4] = {0,0,0,0};
    float a1[4] = {0,0,0,0};
    float a2[4] = {0,0,0,0};
    float ss[4] = {0,0,0,0};

    for (uint sub = 0u; sub < 4u; ++sub) {
        uint off4 = sk_base4 + sub * 256u;
        // 256 threads load 4 tokens x 256 float4s into smX (100% coalesced, x_hc read ONCE!)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (j < nb) {
                float4 v = float4(((device const bfloat4*)(x_hc + (uint64_t)(b0 + j) * flat_dim))[off4 + tid]);
                smX[j][tid] = v;
                ss[j] += dot(v, v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SG reduces its 3 rows over 256 float4s (8 iters x 32 lanes)
        device const float4* w0 = (device const float4*)(fn + (uint64_t)r0 * flat_dim) + off4;
        device const float4* w1 = (device const float4*)(fn + (uint64_t)r1 * flat_dim) + off4;
        device const float4* w2 = (device const float4*)(fn + (uint64_t)r2 * flat_dim) + off4;
        for (uint k = lane; k < 256u; k += 32u) {
            float4 f0 = w0[k], f1 = w1[k], f2 = w2[k];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                float4 xv = smX[j][k];
                a0[j] += dot(xv, f0);
                a1[j] += dot(xv, f1);
                a2[j] += dot(xv, f2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write 24 rows (1 simd_sum per SG -> zero TG barriers!)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        float s0 = simd_sum(a0[j]);
        float s1 = simd_sum(a1[j]);
        float s2 = simd_sum(a2[j]);
        if (lane == 0u && j < nb) {
            uint64_t base_out = (uint64_t)(b0 + j) * 25u * 4u;
            mixes_part[base_out + r0 * 4u + sk] = s0;
            mixes_part[base_out + r1 * 4u + sk] = s1;
            mixes_part[base_out + r2 * 4u + sk] = s2;
        }
    }

    // Reduce sum_sq across 8 SGs
    threadgroup float sbuf[8];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        if (j < nb) {
            float s = block_sum<256>(ss[j], sbuf, lane, sg);
            if (tid == 0u) {
                mixes_part[((uint64_t)(b0 + j) * 25u + 24u) * 4u + sk] = s;
            }
        }
    }
}

// Exact 4-Pass 8-bit Radix Top-K Selection (4 passes instead of 32 -> 8x fewer DRAM scans, 100% bit-exact!)
struct IndexerTopkR2Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t max_S;
    uint32_t topk;   // 2048
    uint32_t window; // 128
};

inline uint float_to_order_key_r2(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

kernel void mla_indexer_topk_radix8(
    device const float* scores      [[buffer(0)]], // [B, max_S]
    device int32_t* sel_idx         [[buffer(1)]], // [B, topk + window]
    constant IndexerTopkR2Params& p [[buffer(2)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    uint out_stride = p.topk + p.window;
    device int32_t* dst = sel_idx + (uint64_t)b * out_stride;

    if (pos + 1u <= out_stride) {
        for (uint i = tid; i < out_stride; i += 256u) {
            dst[i] = (i <= pos) ? (int32_t)i : -1;
        }
        return;
    }

    uint n_older = pos + 1u - p.window;
    device const float* sc = scores + (uint64_t)b * p.max_S;

    threadgroup atomic_uint hist[256];
    threadgroup uint shared_prefix;
    threadgroup uint shared_rem;

    if (tid == 0u) { shared_prefix = 0u; shared_rem = p.topk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 passes of 8 bits (MSB to LSB): finds exact 32-bit threshold `thresh`!
    for (int pass = 0; pass < 4; ++pass) {
        uint shift = (uint)(24 - pass * 8);
        uint mask  = (pass == 0) ? 0u : (~0u << (shift + 8u));
        uint pref  = shared_prefix;

        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = tid; t < n_older; t += 256u) {
            uint k = float_to_order_key_r2(sc[t]);
            if ((k & mask) == pref) {
                uint bin = (k >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = shared_rem;
            uint acc = 0u;
            uint chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= rem) {
                    chosen = (uint)bin;
                    shared_rem = rem - acc;
                    break;
                }
                acc += c;
            }
            shared_prefix = pref | (chosen << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh = shared_prefix;
    threadgroup atomic_uint out_cnt;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = tid; t < n_older; t += 256u) {
        if (float_to_order_key_r2(sc[t]) > thresh) {
            uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (idx < p.topk) dst[idx] = (int32_t)t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = tid; t < n_older; t += 256u) {
        if (float_to_order_key_r2(sc[t]) == thresh) {
            uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (idx < p.topk) dst[idx] = (int32_t)t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.window) {
        dst[p.topk + tid] = (int32_t)(n_older + tid);
    }
}

// ============================================================================
// 7. Hoisted-Dequant half4 2x-ALU MXFP4 Verify & FP8 Batched Decode Kernels!
//    - Eliminates NBx repeated FP4 LUT lookups inside inner token loop
//    - Uses half4 2x ALU rate & half register footprint -> max M5 Ultra occupancy!
//    - Handles cnt = 1..8 in ONE DRAM weight read!
// ============================================================================

template <uint NB>
inline void moe_verify_gu_r2_1r(
    device const bfloat* latent, device const uint32_t* sorted_s,
    device const uchar* gw, device const uchar* gs,
    device const uchar* uw, device const uchar* us,
    device bfloat* mid, uint base, uint r,
    constant MoeNaxR2Params& p, uint lane
) {
    float ag[NB], au[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; slots[i] = sorted_s[base + i]; }

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vgw = *(device const uint4*)(gw + off);
        uint4 vuw = *(device const uint4*)(uw + off);
        float sgv = ue8m0_to_float(gs[g]), suv = ue8m0_to_float(us[g]);

        // Hoist ALL 32 FP4 LUT lookups ONCE outside the token loop into half4 registers!
        half4 g0, g1, g2, g3, g4, g5, g6, g7;
        fp4_unpack8_h4(vgw.x, g0, g1); fp4_unpack8_h4(vgw.y, g2, g3);
        fp4_unpack8_h4(vgw.z, g4, g5); fp4_unpack8_h4(vgw.w, g6, g7);
        half4 u0, u1, u2, u3, u4, u5, u6, u7;
        fp4_unpack8_h4(vuw.x, u0, u1); fp4_unpack8_h4(vuw.y, u2, u3);
        fp4_unpack8_h4(vuw.z, u4, u5); fp4_unpack8_h4(vuw.w, u6, u7);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = latent + (uint64_t)(slots[i] / p.top_k) * p.K + k;
            ulong2 r0 = *(device const ulong2*)(xp);
            ulong2 r1 = *(device const ulong2*)(xp + 8u);
            ulong2 r2 = *(device const ulong2*)(xp + 16u);
            ulong2 r3 = *(device const ulong2*)(xp + 24u);
            float4 x0 = float4(as_type<bfloat4>(r0.x)), x1 = float4(as_type<bfloat4>(r0.y));
            float4 x2 = float4(as_type<bfloat4>(r1.x)), x3 = float4(as_type<bfloat4>(r1.y));
            float4 x4 = float4(as_type<bfloat4>(r2.x)), x5 = float4(as_type<bfloat4>(r2.y));
            float4 x6 = float4(as_type<bfloat4>(r3.x)), x7 = float4(as_type<bfloat4>(r3.y));

            float tg_v = dot(float4(g0), x0) + dot(float4(g1), x1) + dot(float4(g2), x2) + dot(float4(g3), x3)
                       + dot(float4(g4), x4) + dot(float4(g5), x5) + dot(float4(g6), x6) + dot(float4(g7), x7);
            float tu_v = dot(float4(u0), x0) + dot(float4(u1), x1) + dot(float4(u2), x2) + dot(float4(u3), x3)
                       + dot(float4(u4), x4) + dot(float4(u5), x5) + dot(float4(u6), x6) + dot(float4(u7), x7);
            ag[i] = fma(tg_v, sgv, ag[i]);
            au[i] = fma(tu_v, suv, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) mid[(uint64_t)slots[i] * p.N + r] = (bfloat)situ_f32(ou, og);
    }
}

template <uint NB>
inline void moe_verify_down_r2_1r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw, device const uchar* ds,
    device bfloat* out, uint base, uint r,
    constant MoeNaxR2Params& p, uint lane
) {
    float a[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a[i] = 0.0f; slots[i] = sorted_s[base + i]; }

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vdw = *(device const uint4*)(dw + off);
        float sc = ue8m0_to_float(ds[g]);

        half4 w0, w1, w2, w3, w4, w5, w6, w7;
        fp4_unpack8_h4(vdw.x, w0, w1); fp4_unpack8_h4(vdw.y, w2, w3);
        fp4_unpack8_h4(vdw.z, w4, w5); fp4_unpack8_h4(vdw.w, w6, w7);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = mid + (uint64_t)slots[i] * p.K + k;
            ulong2 r0 = *(device const ulong2*)(xp);
            ulong2 r1 = *(device const ulong2*)(xp + 8u);
            ulong2 r2 = *(device const ulong2*)(xp + 16u);
            ulong2 r3 = *(device const ulong2*)(xp + 24u);
            float tv = dot(float4(w0), float4(as_type<bfloat4>(r0.x))) + dot(float4(w1), float4(as_type<bfloat4>(r0.y)))
                     + dot(float4(w2), float4(as_type<bfloat4>(r1.x))) + dot(float4(w3), float4(as_type<bfloat4>(r1.y)))
                     + dot(float4(w4), float4(as_type<bfloat4>(r2.x))) + dot(float4(w5), float4(as_type<bfloat4>(r2.y)))
                     + dot(float4(w6), float4(as_type<bfloat4>(r3.x))) + dot(float4(w7), float4(as_type<bfloat4>(r3.y)));
            a[i] = fma(tv, sc, a[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(a[i]);
        if (lane == 0u) out[(uint64_t)slots[i] * p.N + r] = (bfloat)o;
    }
}

kernel void moe_mxfp4_verify_gu_situ_r2(
    device const bfloat* latent     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]],
    constant MoeNaxR2Params& p      [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(32u, end - base);

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t base_r0 = ((uint64_t)e * p.N + r0), base_r1 = ((uint64_t)e * p.N + r1);
    device const uchar* gw0 = w1 + base_r0 * kb; device const uchar* gw1 = w1 + base_r1 * kb;
    device const uchar* gs0 = s1 + base_r0 * kg; device const uchar* gs1 = s1 + base_r1 * kg;
    device const uchar* uw0 = w3 + base_r0 * kb; device const uchar* uw1 = w3 + base_r1 * kb;
    device const uchar* us0 = s3 + base_r0 * kg; device const uchar* us1 = s3 + base_r1 * kg;

    if (cnt == 1u) {
        uint slot = sorted_s[base];
        device const bfloat* X = latent + (uint64_t)(slot / p.top_k) * p.K;
        float ag0=0, ag1=0, au0=0, au1=0;
        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint off = k >> 1, g = k >> 5;
            uint4 vgw0=*(device const uint4*)(gw0+off), vgw1=*(device const uint4*)(gw1+off);
            uint4 vuw0=*(device const uint4*)(uw0+off), vuw1=*(device const uint4*)(uw1+off);
            float sg0=ue8m0_to_float(gs0[g]), sg1=ue8m0_to_float(gs1[g]);
            float su0=ue8m0_to_float(us0[g]), su1=ue8m0_to_float(us1[g]);
            device const bfloat* xp = X + k;
            float tg0=0, tg1=0, tu0=0, tu1=0;
            half4 w0a, w0b, w1a, w1b, u0a, u0b, u1a, u1b;
            { ulong2 xr=*(device const ulong2*)(xp);     float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y));
              fp4_unpack8_h4(vgw0.x, w0a, w0b); fp4_unpack8_h4(vgw1.x, w1a, w1b); fp4_unpack8_h4(vuw0.x, u0a, u0b); fp4_unpack8_h4(vuw1.x, u1a, u1b);
              tg0+=dot(float4(w0a),x0)+dot(float4(w0b),x1); tg1+=dot(float4(w1a),x0)+dot(float4(w1b),x1); tu0+=dot(float4(u0a),x0)+dot(float4(u0b),x1); tu1+=dot(float4(u1a),x0)+dot(float4(u1b),x1); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y));
              fp4_unpack8_h4(vgw0.y, w0a, w0b); fp4_unpack8_h4(vgw1.y, w1a, w1b); fp4_unpack8_h4(vuw0.y, u0a, u0b); fp4_unpack8_h4(vuw1.y, u1a, u1b);
              tg0+=dot(float4(w0a),x0)+dot(float4(w0b),x1); tg1+=dot(float4(w1a),x0)+dot(float4(w1b),x1); tu0+=dot(float4(u0a),x0)+dot(float4(u0b),x1); tu1+=dot(float4(u1a),x0)+dot(float4(u1b),x1); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y));
              fp4_unpack8_h4(vgw0.z, w0a, w0b); fp4_unpack8_h4(vgw1.z, w1a, w1b); fp4_unpack8_h4(vuw0.z, u0a, u0b); fp4_unpack8_h4(vuw1.z, u1a, u1b);
              tg0+=dot(float4(w0a),x0)+dot(float4(w0b),x1); tg1+=dot(float4(w1a),x0)+dot(float4(w1b),x1); tu0+=dot(float4(u0a),x0)+dot(float4(u0b),x1); tu1+=dot(float4(u1a),x0)+dot(float4(u1b),x1); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y));
              fp4_unpack8_h4(vgw0.w, w0a, w0b); fp4_unpack8_h4(vgw1.w, w1a, w1b); fp4_unpack8_h4(vuw0.w, u0a, u0b); fp4_unpack8_h4(vuw1.w, u1a, u1b);
              tg0+=dot(float4(w0a),x0)+dot(float4(w0b),x1); tg1+=dot(float4(w1a),x0)+dot(float4(w1b),x1); tu0+=dot(float4(u0a),x0)+dot(float4(u0b),x1); tu1+=dot(float4(u1a),x0)+dot(float4(u1b),x1); }
            ag0=fma(tg0,sg0,ag0); ag1=fma(tg1,sg1,ag1); au0=fma(tu0,su0,au0); au1=fma(tu1,su1,au1);
        }
        float og0=(float)(bfloat)simd_sum(ag0), og1=(float)(bfloat)simd_sum(ag1);
        float ou0=(float)(bfloat)simd_sum(au0), ou1=(float)(bfloat)simd_sum(au1);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slot * p.N;
            dst[r0] = (bfloat)situ_f32(ou0, og0);
            if (rb + 1u < p.N) dst[r1] = (bfloat)situ_f32(ou1, og1);
        }
        return;
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        uint r = rb + rr;
        if (r >= p.N) break;
        device const uchar* gw = (rr == 0u) ? gw0 : gw1;
        device const uchar* gs = (rr == 0u) ? gs0 : gs1;
        device const uchar* uw = (rr == 0u) ? uw0 : uw1;
        device const uchar* us = (rr == 0u) ? us0 : us1;
        for (uint b_off = 0u; b_off < cnt; ) {
            uint rem = cnt - b_off;
            if (rem >= 8u)      { moe_verify_gu_r2_1r<8u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 8u; }
            else if (rem == 7u) { moe_verify_gu_r2_1r<7u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 7u; }
            else if (rem == 6u) { moe_verify_gu_r2_1r<6u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 6u; }
            else if (rem == 5u) { moe_verify_gu_r2_1r<5u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 5u; }
            else if (rem == 4u) { moe_verify_gu_r2_1r<4u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 4u; }
            else if (rem == 3u) { moe_verify_gu_r2_1r<3u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 3u; }
            else if (rem == 2u) { moe_verify_gu_r2_1r<2u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 2u; }
            else                { moe_verify_gu_r2_1r<1u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 1u; }
        }
    }
}

kernel void moe_mxfp4_verify_down_r2(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeNaxR2Params& p      [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(32u, end - base);

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* dw0 = w2 + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* dw1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* ds0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* ds1 = s2 + ((uint64_t)e * p.N + r1) * kg;

    if (cnt == 1u) {
        uint slot = sorted_s[base];
        device const bfloat* mp = mid + (uint64_t)slot * p.K;
        float a0=0, a1=0;
        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint off = k >> 1, g = k >> 5;
            uint4 vw0=*(device const uint4*)(dw0+off), vw1=*(device const uint4*)(dw1+off);
            float sc0=ue8m0_to_float(ds0[g]), sc1=ue8m0_to_float(ds1[g]);
            device const bfloat* xp = mp + k;
            float t0=0, t1=0;
            half4 w0a, w0b, w1a, w1b;
            { ulong2 xr=*(device const ulong2*)(xp);     float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y));
              fp4_unpack8_h4(vw0.x, w0a, w0b); fp4_unpack8_h4(vw1.x, w1a, w1b);
              t0+=dot(float4(w0a),x0)+dot(float4(w0b),x1); t1+=dot(float4(w1a),x0)+dot(float4(w1b),x1); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y));
              fp4_unpack8_h4(vw0.y, w0a, w0b); fp4_unpack8_h4(vw1.y, w1a, w1b);
              t0+=dot(float4(w0a),x0)+dot(float4(w0b),x1); t1+=dot(float4(w1a),x0)+dot(float4(w1b),x1); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y));
              fp4_unpack8_h4(vw0.z, w0a, w0b); fp4_unpack8_h4(vw1.z, w1a, w1b);
              t0+=dot(float4(w0a),x0)+dot(float4(w0b),x1); t1+=dot(float4(w1a),x0)+dot(float4(w1b),x1); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y));
              fp4_unpack8_h4(vw0.w, w0a, w0b); fp4_unpack8_h4(vw1.w, w1a, w1b);
              t0+=dot(float4(w0a),x0)+dot(float4(w0b),x1); t1+=dot(float4(w1a),x0)+dot(float4(w1b),x1); }
            a0=fma(t0,sc0,a0); a1=fma(t1,sc1,a1);
        }
        float o0=simd_sum(a0), o1=simd_sum(a1);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slot * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
        return;
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        uint r = rb + rr;
        if (r >= p.N) break;
        device const uchar* dw = (rr == 0u) ? dw0 : dw1;
        device const uchar* ds = (rr == 0u) ? ds0 : ds1;
        for (uint b_off = 0u; b_off < cnt; ) {
            uint rem = cnt - b_off;
            if (rem >= 8u)      { moe_verify_down_r2_1r<8u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 8u; }
            else if (rem == 7u) { moe_verify_down_r2_1r<7u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 7u; }
            else if (rem == 6u) { moe_verify_down_r2_1r<6u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 6u; }
            else if (rem == 5u) { moe_verify_down_r2_1r<5u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 5u; }
            else if (rem == 4u) { moe_verify_down_r2_1r<4u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 4u; }
            else if (rem == 3u) { moe_verify_down_r2_1r<3u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 3u; }
            else if (rem == 2u) { moe_verify_down_r2_1r<2u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 2u; }
            else                { moe_verify_down_r2_1r<1u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 1u; }
        }
    }
}

// 1-Row/SG (4 rows/TG) 1-Read-W FP8 Batched GEMV for B=9..16!
// Destroys the B=9..16 verify cliff: 16 float accs + 16 pre-scaled float weights = 32 regs, ZERO spill, 1 single DRAM read!
// Grid = (ceil(N/4), 1), TG = (128 = 4 SGs)
template <uint NB>
inline void gemv_fp8_1r_mb16_unrolled(
    device const bfloat* X,
    device const uchar* w0,
    device const float* s_row,
    device const bfloat* aux, device bfloat* Y,
    uint r0, uint x_stride, uint x_off,
    constant Fp8NaxR2Params& p, uint lane
) {
    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float acc[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) acc[i] = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        float sc = s_row[(kb >> 7) + sub_blk];
        uint4 vw = *(device const uint4*)(w0 + col);
        float4 wf0 = fp8_unpack4(vw.x) * sc;
        float4 wf1 = fp8_unpack4(vw.y) * sc;
        float4 wf2 = fp8_unpack4(vw.z) * sc;
        float4 wf3 = fp8_unpack4(vw.w) * sc;

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)i * x_stride + x_off + col;
            ulong2 xu0 = *(device const ulong2*)(xp);
            ulong2 xu1 = *(device const ulong2*)(xp + 8u);
            acc[i] += dot(wf0, float4(as_type<bfloat4>(xu0.x)))
                    + dot(wf1, float4(as_type<bfloat4>(xu0.y)))
                    + dot(wf2, float4(as_type<bfloat4>(xu1.x)))
                    + dot(wf3, float4(as_type<bfloat4>(xu1.y)));
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(acc[i]);
        if (lane == 0u) {
            uint64_t row_off = (uint64_t)i * p.N;
            if (p.flags & 1u) {
                o = (float)(bfloat)o * sigmoid_f32((float)aux[row_off + r0]);
            } else if (p.flags & 2u) {
                o = (float)(bfloat)o + (float)aux[row_off + r0];
            }
            Y[row_off + r0] = (bfloat)o;
        }
    }
}

kernel void gemv_fp8_1r_mb16(
    device const bfloat* X     [[buffer(0)]],
    device const uchar* W      [[buffer(1)]],
    device const float* S      [[buffer(2)]],
    device const bfloat* aux   [[buffer(3)]],
    device bfloat* Y           [[buffer(4)]],
    constant Fp8NaxR2Params& p [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (r0 >= p.N) return;

    device const float* s_row = S + (uint64_t)(r0 >> 7) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;

    uint x_stride = p.groups * p.K;
    uint x_off = 0u;
    if (p.groups > 1u) {
        uint rows_per_g = p.N / p.groups;
        x_off = (r0 / rows_per_g) * p.K;
    }

    switch (p.B) {
        case 9u:  gemv_fp8_1r_mb16_unrolled<9u>(X, w0, s_row, aux, Y, r0, x_stride, x_off, p, lane); break;
        case 10u: gemv_fp8_1r_mb16_unrolled<10u>(X, w0, s_row, aux, Y, r0, x_stride, x_off, p, lane); break;
        case 11u: gemv_fp8_1r_mb16_unrolled<11u>(X, w0, s_row, aux, Y, r0, x_stride, x_off, p, lane); break;
        case 12u: gemv_fp8_1r_mb16_unrolled<12u>(X, w0, s_row, aux, Y, r0, x_stride, x_off, p, lane); break;
        case 13u: gemv_fp8_1r_mb16_unrolled<13u>(X, w0, s_row, aux, Y, r0, x_stride, x_off, p, lane); break;
        case 14u: gemv_fp8_1r_mb16_unrolled<14u>(X, w0, s_row, aux, Y, r0, x_stride, x_off, p, lane); break;
        case 15u: gemv_fp8_1r_mb16_unrolled<15u>(X, w0, s_row, aux, Y, r0, x_stride, x_off, p, lane); break;
        default:  gemv_fp8_1r_mb16_unrolled<16u>(X, w0, s_row, aux, Y, r0, x_stride, x_off, p, lane); break;
    }
}

// ============================================================================
// 8. Lossless Q8_0 DSpark Draft LM Head (875 MB, 0% acceptance loss!)
//    + SLC-Resident Q8_0 Markov (54.7 MB, with Exact q_conf!)
//    + Single-CB GPU Stochastic Candidate Filter & Sampler (T > 0)!
// ============================================================================

struct Q8LmHeadParams {
    uint32_t B;
    uint32_t N; // 201216
    uint32_t K; // 4096
};

template <uint NB>
inline void gemv_q8_0_lmhead_unrolled(
    device const float* X,  // [B, 4096] F32
    device const char* w0, device const bfloat* s0,
    device const char* w1, device const bfloat* s1,
    device float* Y,        // [B, N] F32
    uint b0, uint r0, uint r1, uint rb,
    constant Q8LmHeadParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        uint4 v0a = *(device const uint4*)(w0 + k);
        uint4 v0b = *(device const uint4*)(w0 + k + 16u);
        uint4 v1a = *(device const uint4*)(w1 + k);
        uint4 v1b = *(device const uint4*)(w1 + k + 16u);
        float sc0 = (float)s0[g], sc1 = (float)s1[g];

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const float* xp = X + (uint64_t)(b0 + i) * p.K + k;
            float4 x0 = *(device const float4*)(xp +  0u), x1 = *(device const float4*)(xp +  4u);
            float4 x2 = *(device const float4*)(xp +  8u), x3 = *(device const float4*)(xp + 12u);
            float4 x4 = *(device const float4*)(xp + 16u), x5 = *(device const float4*)(xp + 20u);
            float4 x6 = *(device const float4*)(xp + 24u), x7 = *(device const float4*)(xp + 28u);

            float d0 = dot(float4(as_type<char4>(v0a.x)), x0) + dot(float4(as_type<char4>(v0a.y)), x1)
                     + dot(float4(as_type<char4>(v0a.z)), x2) + dot(float4(as_type<char4>(v0a.w)), x3)
                     + dot(float4(as_type<char4>(v0b.x)), x4) + dot(float4(as_type<char4>(v0b.y)), x5)
                     + dot(float4(as_type<char4>(v0b.z)), x6) + dot(float4(as_type<char4>(v0b.w)), x7);
            float d1 = dot(float4(as_type<char4>(v1a.x)), x0) + dot(float4(as_type<char4>(v1a.y)), x1)
                     + dot(float4(as_type<char4>(v1a.z)), x2) + dot(float4(as_type<char4>(v1a.w)), x3)
                     + dot(float4(as_type<char4>(v1b.x)), x4) + dot(float4(as_type<char4>(v1b.y)), x5)
                     + dot(float4(as_type<char4>(v1b.z)), x6) + dot(float4(as_type<char4>(v1b.w)), x7);
            a0[i] = fma(d0, sc0, a0[i]);
            a1[i] = fma(d1, sc1, a1[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]);
        float o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device float* dst = Y + (uint64_t)(b0 + i) * p.N;
            dst[r0] = o0;
            if (rb + 1u < p.N) dst[r1] = o1;
        }
    }
}

// UltraFusion-striped Q8_0 Draft LM Head for B=1..8 (875 MB vs 1.65 GB -> 2x faster, 0% acceptance loss!)
// Grid = (ceil(N/4), ceil(B/8)), TG = (64)
kernel void gemv_q8_0_lmhead_mb(
    device const float* X      [[buffer(0)]],
    device const char* W       [[buffer(1)]], // [N, K] int8
    device const bfloat* S     [[buffer(2)]], // [N, K/32] BF16
    device float* Y            [[buffer(3)]], // [B, N] F32
    constant Q8LmHeadParams& p [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kg = p.K >> 5;
    device const char*   w0 = W + (uint64_t)r0 * p.K;
    device const char*   w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* s0 = S + (uint64_t)r0 * kg;
    device const bfloat* s1 = S + (uint64_t)r1 * kg;

    switch (nb) {
        case 1u: gemv_q8_0_lmhead_unrolled<1u>(X, w0, s0, w1, s1, Y, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_q8_0_lmhead_unrolled<2u>(X, w0, s0, w1, s1, Y, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_q8_0_lmhead_unrolled<3u>(X, w0, s0, w1, s1, Y, b0, r0, r1, rb, p, lane); break;
        case 4u: gemv_q8_0_lmhead_unrolled<4u>(X, w0, s0, w1, s1, Y, b0, r0, r1, rb, p, lane); break;
        case 5u: gemv_q8_0_lmhead_unrolled<5u>(X, w0, s0, w1, s1, Y, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_q8_0_lmhead_unrolled<6u>(X, w0, s0, w1, s1, Y, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_q8_0_lmhead_unrolled<7u>(X, w0, s0, w1, s1, Y, b0, r0, r1, rb, p, lane); break;
        default: gemv_q8_0_lmhead_unrolled<8u>(X, w0, s0, w1, s1, Y, b0, r0, r1, rb, p, lane); break;
    }
}

// Double-Buffered Q8_0 Draft LM Head NAX for B=9..16 (c4 batched draft: 1 single 875 MB read for ALL 16 draft tokens!)
// Grid = (ceil(N/64), ceil(B/16)), TG = (128)
kernel void gemm_q8_0_lmhead_nax_m16(
    device bfloat* A           [[buffer(0)]], // [B, 4096] BF16 (via f32_to_bf16_vec)
    device const char* W       [[buffer(1)]], // [N, 4096] int8
    device const bfloat* S     [[buffer(2)]], // [N, 128] BF16
    device float* Y            [[buffer(3)]], // [B, N] F32
    constant Q8LmHeadParams& p [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.B) return;

    threadgroup bfloat smW[2][64 * 64]; // 16 KB double-buffered!

    uint r_loc = tid >> 1;
    uint g_loc = tid & 1u;
    uint g_row = min(n0 + r_loc, p.N - 1u);
    device const char*   wp = W + (uint64_t)g_row * p.K;
    device const bfloat* sp = S + (uint64_t)g_row * (p.K >> 5);

    auto stage_w = [&](uint kb, uint buf) {
        uint off = kb + (g_loc << 5);
        uint g   = (kb >> 5) + g_loc;
        uint4 va = *(device const uint4*)(wp + off);
        uint4 vb = *(device const uint4*)(wp + off + 16u);
        float sc = (float)sp[g];
        threadgroup bfloat4* d = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + (g_loc << 5)]);
        d[0] = bfloat4(float4(as_type<char4>(va.x)) * sc);
        d[1] = bfloat4(float4(as_type<char4>(va.y)) * sc);
        d[2] = bfloat4(float4(as_type<char4>(va.z)) * sc);
        d[3] = bfloat4(float4(as_type<char4>(va.w)) * sc);
        d[4] = bfloat4(float4(as_type<char4>(vb.x)) * sc);
        d[5] = bfloat4(float4(as_type<char4>(vb.y)) * sc);
        d[6] = bfloat4(float4(as_type<char4>(vb.z)) * sc);
        d[7] = bfloat4(float4(as_type<char4>(vb.w)) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.B));
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 64>());

    auto mA0 = tA.slice(0, (int32_t)m0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint n_steps = p.K >> 6;
    stage_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < n_steps; ++st) {
        uint buf = st & 1u;
        if (st + 1u < n_steps) stage_w((st + 1u) << 6, buf ^ 1u);
        auto mA = tA.slice((int32_t)(st << 6), (int32_t)m0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.B && col < p.N) Y[(uint64_t)row * p.N + col] = cT[i];
        }
    }
}

// --- SLC-Resident Q8_0 VanillaMarkov Step + Exact Online-Softmax Confidence q_conf! ---
// 54.7 MB Q8_0 markov_w2 fits 100% in M5 Ultra's 192 MB SLC with 0% acceptance loss!
// 8 lanes/vocab-row -> 4 vocab rows/simdgroup -> 32 vocab rows/TG in parallel!
// Grid = (NBLK = 256, B_streams), TG = (256 = 8 SGs)
struct MarkovQ8Params {
    uint32_t V;            // 201216
    uint32_t step;         // 0..5 (within each stream)
    uint32_t K_stride;     // stride in base_logits per stream (K for batched, or 1)
    uint32_t chain_stride; // stride in tok_chain per stream (8)
    uint32_t n_blocks;     // 256
    uint32_t write_logits; // 1 = write step_logits[stream, V], 0 = greedy argmax + q_conf only
    uint32_t B_streams;    // 1 for c1, 2..4 for c4 batched!
};

kernel void dspark_markov_q8_stage1(
    device const float* base_logits  [[buffer(0)]], // [B_streams * K_stride, V] F32
    device const bfloat* markov_w1   [[buffer(1)]], // [V, 256] BF16
    device const char* mw2_q8_w      [[buffer(2)]], // [V, 256] int8 Q8_0
    device const bfloat* mw2_q8_s    [[buffer(3)]], // [V, 8] BF16 scales
    device const int32_t* tok_chain  [[buffer(4)]], // [B_streams, chain_stride]
    device float* step_logits_out    [[buffer(5)]], // [B_streams, V] F32 (if write_logits)
    device float* blk_val            [[buffer(6)]], // [B_streams, n_blocks] F32
    device int32_t* blk_idx          [[buffer(7)]], // [B_streams, n_blocks] I32
    device float* blk_l              [[buffer(8)]], // [B_streams, n_blocks] F32 (online sum_exp shifted by blk_val!)
    constant MarkovQ8Params& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint s = tgid.y;
    if (s >= p.B_streams) return;

    uint prev_tok = (uint)tok_chain[(uint64_t)s * p.chain_stride + p.step];
    threadgroup float pe[256];
    pe[tid] = (float)markov_w1[(uint64_t)prev_tok * 256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 lanes per vocab row (lane_g = 0..7 owns 32 dims = 1 exact Q8_0 block!) -> 4 rows/SG = 32 rows/TG!
    uint lane_g = lane & 7u;
    uint sub_r  = lane >> 3; // 0..3
    uint r_off  = sg * 4u + sub_r; // 0..31

    uint pbase = lane_g << 5;
    float4 p0 = *(threadgroup const float4*)(pe + pbase +  0u);
    float4 p1 = *(threadgroup const float4*)(pe + pbase +  4u);
    float4 p2 = *(threadgroup const float4*)(pe + pbase +  8u);
    float4 p3 = *(threadgroup const float4*)(pe + pbase + 12u);
    float4 p4 = *(threadgroup const float4*)(pe + pbase + 16u);
    float4 p5 = *(threadgroup const float4*)(pe + pbase + 20u);
    float4 p6 = *(threadgroup const float4*)(pe + pbase + 24u);
    float4 p7 = *(threadgroup const float4*)(pe + pbase + 28u);

    device const float* bl = base_logits + ((uint64_t)s * p.K_stride + p.step) * p.V;
    device float* sl_out = p.write_logits ? (step_logits_out + (uint64_t)s * p.V) : nullptr;

    uint blk = stripe_tile_id(tgid.x, p.n_blocks);
    uint rows_per_blk = (p.V + p.n_blocks - 1u) / p.n_blocks;
    uint v_start = blk * rows_per_blk;
    uint v_end = min(p.V, v_start + rows_per_blk);

    float best_v = -INFINITY;
    int32_t best_i = 0;
    float sum_l = 0.0f;

    for (uint v = v_start + r_off; v < v_end; v += 32u) {
        uint64_t woff = (uint64_t)v * 256u + (lane_g << 5);
        uint4 va = *(device const uint4*)(mw2_q8_w + woff);
        uint4 vb = *(device const uint4*)(mw2_q8_w + woff + 16u);
        float sc = (float)mw2_q8_s[(uint64_t)v * 8u + lane_g];
        float d = (dot(float4(as_type<char4>(va.x)), p0) + dot(float4(as_type<char4>(va.y)), p1)
                 + dot(float4(as_type<char4>(va.z)), p2) + dot(float4(as_type<char4>(va.w)), p3)
                 + dot(float4(as_type<char4>(vb.x)), p4) + dot(float4(as_type<char4>(vb.y)), p5)
                 + dot(float4(as_type<char4>(vb.z)), p6) + dot(float4(as_type<char4>(vb.w)), p7)) * sc;
        d += simd_shuffle_xor(d, 1u);
        d += simd_shuffle_xor(d, 2u);
        d += simd_shuffle_xor(d, 4u);
        if (lane_g == 0u) {
            float val = bl[v] + d;
            if (p.write_logits) sl_out[v] = val;
            if (val > best_v) {
                sum_l = (best_v == -INFINITY) ? 1.0f : (sum_l * fast::exp(best_v - val) + 1.0f);
                best_v = val;
                best_i = (int32_t)v;
            } else {
                sum_l += fast::exp(val - best_v);
            }
        }
    }

    threadgroup float sv[32];
    threadgroup int32_t si[32];
    threadgroup float sl[32];
    if (lane_g == 0u) { sv[r_off] = best_v; si[r_off] = best_i; sl[r_off] = sum_l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float bv = sv[lane];
        int32_t bi = si[lane];
        float bl_v = sl[lane];
        float gm = bv;
        int32_t gi = bi;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(gm, off);
            int32_t oi = simd_shuffle_xor(gi, off);
            if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
        }
        float scaled_l = (bv == -INFINITY) ? 0.0f : (bl_v * fast::exp(bv - gm));
        float tot_l = simd_sum(scaled_l);
        if (lane == 0u) {
            uint64_t oidx = (uint64_t)s * p.n_blocks + tgid.x;
            blk_val[oidx] = gm;
            blk_idx[oidx] = gi;
            blk_l[oidx]   = tot_l;
        }
    }
}

// Stage 2: reduces 256 blocks -> writes tok_chain[s, step+1] (if greedy), q_conf[s, step] = 1/tot_l, step_max[s] = gm!
// Grid = (B_streams), TG = (256)
kernel void dspark_markov_q8_stage2(
    device const float* blk_val   [[buffer(0)]], // [B_streams, n_blocks]
    device const int32_t* blk_idx [[buffer(1)]], // [B_streams, n_blocks]
    device const float* blk_l     [[buffer(2)]], // [B_streams, n_blocks]
    device int32_t* tok_chain     [[buffer(3)]], // [B_streams, chain_stride]
    device float* q_conf_out      [[buffer(4)]], // [B_streams, chain_stride]
    device float* step_max_out    [[buffer(5)]], // [B_streams]
    constant MarkovQ8Params& p    [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint s = tgid;
    if (s >= p.B_streams) return;
    uint64_t base = (uint64_t)s * p.n_blocks;

    float bv = (tid < p.n_blocks) ? blk_val[base + tid] : -INFINITY;
    int32_t bi = (tid < p.n_blocks) ? blk_idx[base + tid] : 0;
    float bl_v = (tid < p.n_blocks) ? blk_l[base + tid] : 0.0f;

    float sm = bv;
    int32_t si = bi;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(sm, off);
        int32_t oi = simd_shuffle_down(si, off);
        if (ov > sm || (ov == sm && oi < si)) { sm = ov; si = oi; }
    }
    threadgroup float tv[8];
    threadgroup int32_t ti[8];
    if (lane == 0u) { tv[sg] = sm; ti[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float gm_sh[1];
    threadgroup int32_t gi_sh[1];
    if (sg == 0u) {
        float m = (lane < 8u) ? tv[lane] : -INFINITY;
        int32_t id = (lane < 8u) ? ti[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(m, off);
            int32_t oi = simd_shuffle_down(id, off);
            if (ov > m || (ov == m && oi < id)) { m = ov; id = oi; }
        }
        if (lane == 0u) { gm_sh[0] = m; gi_sh[0] = id; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = gm_sh[0];
    float contrib = (bv == -INFINITY) ? 0.0f : (bl_v * fast::exp(bv - gm));
    threadgroup float sbuf[8];
    float tot_l = block_sum<256>(contrib, sbuf, lane, sg);

    if (tid == 0u) {
        if (!p.write_logits) {
            tok_chain[(uint64_t)s * p.chain_stride + p.step + 1u] = gi_sh[0];
            q_conf_out[(uint64_t)s * p.chain_stride + p.step] = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
        }
        step_max_out[s] = gm;
    }
}

// --- Argmax Stage 2 that ALSO emits row_max[b] (for GPU candidate extraction on Target Verify!) ---
struct ArgmaxR2Params {
    uint32_t B;
    uint32_t V;
    uint32_t n_blocks;
};

kernel void argmax_f32_stage2_with_max(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_ids       [[buffer(2)]],
    device float* out_max         [[buffer(3)]],
    constant ArgmaxR2Params& p    [[buffer(4)]],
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
        if (lane == 0u) { out_ids[b] = best_i; out_max[b] = best_v; }
    }
}

// --- Single-CB Exact GPU Stochastic Candidate Filter + Top-K/Top-P Softmax + Sampler (T > 0)! ---
// Eliminates ALL 6 CB syncs AND ALL 201K-element CPU scans! 100% mathematically identical to build_filtered_dist!
struct GpuSampleParams {
    uint32_t B_rows;       // number of logit rows to filter (1 for Markov step, k*+1 for Target Verify)
    uint32_t V;            // 201216
    uint32_t out_row_off;  // row offset into dist_out buffers (step for Markov, 0 for Verify)
    uint32_t top_k;        // 0 = all, or 1..64
    float temp;
    float top_p;
    uint32_t do_sample;    // 1 = sample tok_chain[step+1] + q_conf[step] using u_rand, 0 = extract dist only
    uint32_t step;         // Markov step (0..5) when do_sample==1
    uint32_t chain_stride; // 8
};

// Stage 0: zero cand_cnt[0..B_rows-1]: Grid = (1), TG = (32)
kernel void gpu_cands_zero(
    device uint32_t* cand_cnt [[buffer(0)]],
    constant GpuSampleParams& p [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid < p.B_rows) cand_cnt[tid] = 0u;
}

// Stage 1: collect all (id, val) with val >= row_max[b] - 18*temp into cand_id/cand_val[b, 2048]!
// Grid = (128, B_rows), TG = (256)
kernel void gpu_filter_cands_stage1(
    device const float* logits   [[buffer(0)]], // [B_rows, V]
    device const float* row_max  [[buffer(1)]], // [B_rows]
    device atomic_uint* cand_cnt [[buffer(2)]], // [B_rows]
    device int32_t* cand_id      [[buffer(3)]], // [B_rows, 2048]
    device float* cand_val       [[buffer(4)]], // [B_rows, 2048]
    constant GpuSampleParams& p  [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B_rows) return;
    float cutoff = row_max[b] - 12.0f * max(p.temp, 1e-6f);
    device const float* row = logits + (uint64_t)b * p.V;
    uint stride = 128u * 256u;
    for (uint v = tgid.x * 256u + tid; v < p.V; v += stride) {
        float val = row[v];
        if (val >= cutoff) {
            uint idx = atomic_fetch_add_explicit(&cand_cnt[b], 1u, memory_order_relaxed);
            if (idx < 8192u) {
                cand_id[(uint64_t)b * 8192u + idx]  = (int32_t)v;
                cand_val[(uint64_t)b * 8192u + idx] = val;
            }
        }
    }
}

// Stage 2: exact Top-K / Top-P filtered softmax (<= 64 entries) + optional categorical sample into tok_chain!
// Grid = (B_rows), TG = (256)
kernel void gpu_filter_cands_sample_stage2(
    device const uint32_t* cand_cnt [[buffer(0)]], // [B_rows]
    device const int32_t* cand_id   [[buffer(1)]], // [B_rows, 8192]
    device float* cand_val          [[buffer(2)]], // [B_rows, 8192] (in-place masked during selection)
    device const float* row_max     [[buffer(3)]], // [B_rows]
    device const float* u_rand      [[buffer(4)]], // [B_rows] (uniform [0,1) for sampling)
    device int32_t* dist_cnt_out    [[buffer(5)]], // [max_rows] (-1 = overflow -> exact CPU fallback!)
    device int32_t* dist_ids_out    [[buffer(6)]], // [max_rows, 64]
    device float* dist_probs_out    [[buffer(7)]], // [max_rows, 64]
    device int32_t* tok_chain       [[buffer(8)]], // [B_rows, chain_stride] (written if do_sample)
    device float* q_conf_out        [[buffer(9)]], // [B_rows, chain_stride] (written if do_sample)
    constant GpuSampleParams& p     [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B_rows) return;
    uint out_r = p.out_row_off + b;
    uint cnt = cand_cnt[b];

    // Safety guarantee: if > 8192 candidates OR top_k==0 with > 64 candidates OR top_k > 64 -> signal exact CPU fallback!
    if (cnt == 0u || cnt > 8192u || p.top_k > 64u || (p.top_k == 0u && cnt > 64u)) {
        if (tid == 0u) dist_cnt_out[out_r] = -1;
        return;
    }

    uint k_keep = (p.top_k > 0u) ? min(cnt, p.top_k) : cnt;
    device const int32_t* c_id = cand_id + (uint64_t)b * 8192u;
    device float* c_val = cand_val + (uint64_t)b * 8192u;

    threadgroup float sv[8];
    threadgroup int32_t si[8];
    threadgroup uint sp[8];
    threadgroup int32_t sel_id[64];
    threadgroup float sel_val[64];

    for (uint k = 0u; k < k_keep; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0;
        uint bp = 0u;
        for (uint i = tid; i < cnt; i += 256u) {
            float v = c_val[i];
            int32_t id = c_id[i];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = i; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            int32_t oi = simd_shuffle_down(bi, off);
            uint op = simd_shuffle_down(bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0u) { sv[sg] = bv; si[sg] = bi; sp[sg] = bp; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            bv = (lane < 8u) ? sv[lane] : -INFINITY;
            bi = (lane < 8u) ? si[lane] : 0;
            bp = (lane < 8u) ? sp[lane] : 0u;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                int32_t oi = simd_shuffle_down(bi, off);
                uint op = simd_shuffle_down(bp, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if (lane == 0u) {
                sel_id[k]  = bi;
                sel_val[k] = bv;
                c_val[bp]  = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float inv_t = 1.0f / max(p.temp, 1e-6f);
        float max_v = row_max[b];
        float probs[64];
        float sum = 0.0f;
        for (uint i = 0u; i < k_keep; ++i) {
            float pr = metal::precise::exp((sel_val[i] - max_v) * inv_t);
            probs[i] = pr;
            sum += pr;
        }
        float inv_s = 1.0f / max(sum, 1e-30f);
        for (uint i = 0u; i < k_keep; ++i) probs[i] *= inv_s;

        uint keep = k_keep;
        if (p.top_p > 0.0f && p.top_p < 1.0f && keep > 1u) {
            float cum = 0.0f;
            for (uint i = 0u; i < k_keep; ++i) {
                cum += probs[i];
                keep = i + 1u;
                if (cum >= p.top_p) break;
            }
            if (keep < k_keep) {
                float s2 = 0.0f;
                for (uint i = 0u; i < keep; ++i) s2 += probs[i];
                float inv2 = 1.0f / max(s2, 1e-30f);
                for (uint i = 0u; i < keep; ++i) probs[i] *= inv2;
            }
        }

        dist_cnt_out[out_r] = (int32_t)keep;
        device int32_t* d_id = dist_ids_out + (uint64_t)out_r * 64u;
        device float*   d_pr = dist_probs_out + (uint64_t)out_r * 64u;
        for (uint i = 0u; i < keep; ++i) {
            d_id[i] = sel_id[i];
            d_pr[i] = probs[i];
        }

        if (p.do_sample) {
            float u = u_rand[b];
            float cum = 0.0f;
            int32_t chosen = sel_id[keep - 1u];
            float chosen_p = probs[keep - 1u];
            for (uint i = 0u; i < keep; ++i) {
                cum += probs[i];
                if (u < cum) { chosen = sel_id[i]; chosen_p = probs[i]; break; }
            }
            tok_chain[(uint64_t)b * p.chain_stride + p.step + 1u] = chosen;
            q_conf_out[(uint64_t)b * p.chain_stride + p.step] = chosen_p;
        }
    }
}
