#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_prefill.metal — Metal 4.1 NAX FP8/BF16/MXFP4 Prefill & Verify Kernels
// ============================================================================

inline void dequant_mxfp4_16_to_bf16(uint2 w8, uchar scale_u8, threadgroup bfloat* dst) {
    float sc = ue8m0_to_float(scale_u8);
    uchar4 b0 = as_type<uchar4>(w8.x);
    uchar4 b1 = as_type<uchar4>(w8.y);
    float4 f0 = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc;
    float4 f1 = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc;
    float4 f2 = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc;
    float4 f3 = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc;
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(f0);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(f1);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(f2);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(f3);
}

inline void dequant_fp8_16_to_bf16(uint4 w16, float sc, threadgroup bfloat* dst) {
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fp8_unpack4(w16.x) * sc);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fp8_unpack4(w16.y) * sc);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fp8_unpack4(w16.z) * sc);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fp8_unpack4(w16.w) * sc);
}

// --- 1. NAX Blockwise [128,128] FP8 GEMM (64x64x32 tile, supports groups=1 or 8!) ---
// Grid = (ceil(N/64), ceil(M/64), 1), TG = (128)
struct Fp8NaxParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;   // (K + 127) >> 7
    uint32_t groups; // 1 or 8
    uint32_t flags;  // bit0: mul_sigmoid(aux), bit1: add(aux)
};

kernel void gemm_fp8_nax(
    device const bfloat* A   [[buffer(0)]], // [M, groups*K]
    device const uchar* W    [[buffer(1)]], // [N, K]
    device const float* S    [[buffer(2)]], // [ceil(N/128), n_kb]
    device const bfloat* aux [[buffer(3)]], // optional [M, N]
    device bfloat* C         [[buffer(4)]], // [M, N]
    constant Fp8NaxParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(64u, p.M - m0);

    // For grouped wo_a (groups=8, N=8192 -> 1024 rows/group, multiple of 64!), entire 64-row tile is in ONE group!
    uint x_stride = p.groups * p.K;
    uint x_off = 0u;
    if (p.groups > 1u) {
        uint rows_per_g = p.N / p.groups;
        x_off = (n0 / rows_per_g) * p.K;
    }

    threadgroup bfloat smA[64][32];
    threadgroup bfloat smW[64][32];

    uint r_idx = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) << 4;   // 0 or 16
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint s_row_off = (row_g >> 7) * p.n_kb;
    uint64_t w_row_off = (uint64_t)row_g * p.K;

    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    if (m_cnt <= 16u) {
        constexpr auto desc16 = matmul2d_descriptor(
            16, 64, 32,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc16, execution_simdgroups<4>> op16;
        auto tA16 = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
        auto cT = op16.get_destination_cooperative_tensor<decltype(tA16), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 16u) {
                if (r_idx < m_cnt) {
                    uint64_t ao = (uint64_t)(m0 + r_idx) * x_stride + x_off + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) {
                uint4 w16 = *(device const uint4*)(W + w_row_off + k + c_off);
                float sc = S[s_row_off + (k >> 7)];
                dequant_fp8_16_to_bf16(w16, sc, &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op16.run(tA16, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint rr  = (uint)idx[1];
                if (rr < m_cnt && col < p.N) {
                    uint64_t co = (uint64_t)(m0 + rr) * p.N + col;
                    float v = cT[i];
                    if (p.flags & 1u) v = (float)(bfloat)v * sigmoid_f32((float)aux[co]);
                    else if (p.flags & 2u) v = (float)(bfloat)v + (float)aux[co];
                    C[co] = (bfloat)v;
                }
            }
        }
    } else if (m_cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(
            32, 64, 32,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 32u) {
                if (r_idx < m_cnt) {
                    uint64_t ao = (uint64_t)(m0 + r_idx) * x_stride + x_off + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) {
                uint4 w16 = *(device const uint4*)(W + w_row_off + k + c_off);
                float sc = S[s_row_off + (k >> 7)];
                dequant_fp8_16_to_bf16(w16, sc, &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint rr  = (uint)idx[1];
                if (rr < m_cnt && col < p.N) {
                    uint64_t co = (uint64_t)(m0 + rr) * p.N + col;
                    float v = cT[i];
                    if (p.flags & 1u) v = (float)(bfloat)v * sigmoid_f32((float)aux[co]);
                    else if (p.flags & 2u) v = (float)(bfloat)v + (float)aux[co];
                    C[co] = (bfloat)v;
                }
            }
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(
            64, 64, 32,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < m_cnt) {
                uint64_t ao = (uint64_t)(m0 + r_idx) * x_stride + x_off + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
            if (valid_w) {
                uint4 w16 = *(device const uint4*)(W + w_row_off + k + c_off);
                float sc = S[s_row_off + (k >> 7)];
                dequant_fp8_16_to_bf16(w16, sc, &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint rr  = (uint)idx[1];
                if (rr < m_cnt && col < p.N) {
                    uint64_t co = (uint64_t)(m0 + rr) * p.N + col;
                    float v = cT[i];
                    if (p.flags & 1u) v = (float)(bfloat)v * sigmoid_f32((float)aux[co]);
                    else if (p.flags & 2u) v = (float)(bfloat)v + (float)aux[co];
                    C[co] = (bfloat)v;
                }
            }
        }
    }
}

// --- 2. NAX BF16 GEMM (64x64) -> BF16 or F32 output ---
struct Bf16NaxParams {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t out_bf16; // 1 = BF16, 0 = F32
};

kernel void gemm_bf16_nax(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device uchar* C_raw       [[buffer(2)]],
    constant Bf16NaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    if (p.out_bf16) {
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
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) Cf[(uint64_t)row * p.N + col] = cT[i];
            }
        }
    }
}

// --- 3. Elementwise SiTU(up, gate) & Router Sigmoid Add ---
struct PairElemParams {
    uint32_t n;
};

kernel void situ_pair_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i + 3u < p.n) {
        float4 g = float4(*(device const bfloat4*)(gate + i));
        float4 u = float4(*(device const bfloat4*)(up + i));
        *(device bfloat4*)(out + i) = bfloat4(float4(
            situ_f32(u.x, g.x), situ_f32(u.y, g.y), situ_f32(u.z, g.z), situ_f32(u.w, g.w)
        ));
    } else if (i < p.n) {
        for (uint k = i; k < p.n; ++k) out[k] = (bfloat)situ_f32((float)up[k], (float)gate[k]);
    }
}

kernel void router_sigmoid_add_f32(
    device const float* s0 [[buffer(0)]],
    device const float* s1 [[buffer(1)]],
    device float* out      [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint gid               [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        out[gid] = sigmoid_f32(s0[gid]) + sigmoid_f32(s1[gid]);
    }
}

// --- 4. GPU Bucketed MXFP4 MoE (for B >= 2 verify, c4 batch, and B=256 prefill!) ---
struct MoeBucketBuildParams {
    uint32_t total_slots; // B * 10
    uint32_t num_experts; // 512
    uint32_t n_tiles_x;   // N / 64 = 32 (for NAX) or N / 4 = 512 (for small-B verify)
};

// 1 TG of 256 threads builds counts, offsets[513], sorted_slots[B*10], work_tiles[<= 512 + B*10/64], indirect_args[3]
// Grid = (1), TG = (256)
kernel void moe_build_buckets(
    device const uint32_t* exp_ids [[buffer(0)]], // [B * 10]
    device uint32_t* offsets       [[buffer(1)]], // [513]
    device uint32_t* sorted_slots  [[buffer(2)]], // [B * 10]
    device uint2* work_tiles       [[buffer(3)]], // [max_tiles] (expert_id, base_offset)
    device uint32_t* indirect_args [[buffer(4)]], // [3] (gx, gy, gz)
    constant MoeBucketBuildParams& p [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup uint offs[513];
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

    // Prefix sum on thread 0 (512 ints -> < 1 us!)
    if (tid == 0u) {
        uint run = 0u;
        uint n_tiles = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offs[e] = run;
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                for (uint base = 0u; base < c; base += 64u) {
                    work_tiles[n_tiles++] = uint2(e, run + base);
                }
            }
            run += c;
        }
        offs[512] = run;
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

struct MoeBucketNaxParams {
    uint32_t top_k; // 10
    uint32_t N;     // 2048
    uint32_t K;     // 2048
};

// Bucketed MXFP4 Gate + Up + SiTU using NAX 32x64x32 / 64x64x32 (and weight-amortized path for cnt <= 8!)
// Indirect Grid = (N/64 = 32, num_work_tiles, 1), TG = (128)
kernel void moe_mxfp4_bucket_gu_situ(
    device const bfloat* latent     [[buffer(0)]], // [B, 2048]
    device const uint32_t* offsets  [[buffer(1)]], // [513]
    device const uint32_t* sorted_s [[buffer(2)]], // [B*10]
    device const uint2* work_tiles  [[buffer(3)]], // (e, base)
    device const uchar* w1          [[buffer(4)]], // [512, 2048, 1024]
    device const uchar* s1          [[buffer(5)]], // [512, 2048, 64]
    device const uchar* w3          [[buffer(6)]], // [512, 2048, 1024]
    device const uchar* s3          [[buffer(7)]], // [512, 2048, 64]
    device bfloat* mid              [[buffer(8)]], // [B*10, 2048]
    constant MoeBucketNaxParams& p  [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x;
    uint base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[64];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    // Fast weight-amortized GEMV path when cnt <= 3 (e.g. single/pair hits in B=4..7 verify!)
    if (cnt <= 3u) {
        uint row_start = n0 + sg * 16u;
        uint row_end = min(row_start + 16u, p.N);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* gw = w1 + ew_base + (uint64_t)r * kb;
            device const uchar* gs = s1 + es_base + (uint64_t)r * kg;
            device const uchar* uw = w3 + ew_base + (uint64_t)r * kb;
            device const uchar* us = s3 + es_base + (uint64_t)r * kg;

            float ag[3] = {0,0,0};
            float au[3] = {0,0,0};
            for (uint k = lane * 32u; k < p.K; k += 1024u) {
                uint off = k >> 1, g = k >> 5;
                uint4 vgw = *(device const uint4*)(gw + off);
                uint4 vuw = *(device const uint4*)(uw + off);
                float sgv = ue8m0_to_float(gs[g]);
                float suv = ue8m0_to_float(us[g]);
                for (uint i = 0u; i < cnt; ++i) {
                    uint tok = sm_slot[i] / p.top_k;
                    device const bfloat* xp = latent + (uint64_t)tok * p.K + k;
                    float tg_v = 0.0f, tu_v = 0.0f;
                    { ulong2 xr = *(device const ulong2*)(xp);       float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y)); tg_v+=fp4_dot8_f4(vgw.x,x0,x1); tu_v+=fp4_dot8_f4(vuw.x,x0,x1); }
                    { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y)); tg_v+=fp4_dot8_f4(vgw.y,x0,x1); tu_v+=fp4_dot8_f4(vuw.y,x0,x1); }
                    { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y)); tg_v+=fp4_dot8_f4(vgw.z,x0,x1); tu_v+=fp4_dot8_f4(vuw.z,x0,x1); }
                    { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0=float4(as_type<bfloat4>(xr.x)), x1=float4(as_type<bfloat4>(xr.y)); tg_v+=fp4_dot8_f4(vgw.w,x0,x1); tu_v+=fp4_dot8_f4(vuw.w,x0,x1); }
                    ag[i] = fma(tg_v, sgv, ag[i]);
                    au[i] = fma(tu_v, suv, au[i]);
                }
            }
            for (uint i = 0u; i < cnt; ++i) {
                float og = (float)(bfloat)simd_sum(ag[i]);
                float ou = (float)(bfloat)simd_sum(au[i]);
                if (lane == 0u) mid[(uint64_t)sm_slot[i] * p.N + r] = (bfloat)situ_f32(ou, og);
            }
        }
        return;
    }

    // NAX path for cnt >= 4 (16x64x32 for cnt<=16, 32x64x32 for cnt<=32, 64x64x32 for cnt>32!)
    threadgroup bfloat smA[64][32];
    threadgroup bfloat smW[64][32];
    uint r_idx = tid >> 1;
    uint c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t row_w_off = ew_base + (uint64_t)row_g * kb;
    uint64_t row_s_off = es_base + (uint64_t)row_g * kg;
    uint a_tok = (r_idx < cnt) ? (sm_slot[r_idx] / p.top_k) : 0u;

    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    if (cnt <= 16u) {
        constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc16, execution_simdgroups<4>> op16;
        auto tA16 = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
        auto cG = op16.get_destination_cooperative_tensor<decltype(tA16), decltype(tW), float>();
        auto cU = op16.get_destination_cooperative_tensor<decltype(tA16), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 16u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_tok * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(latent + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(latent + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w1 + row_w_off + ((k + c_off) >> 1)), s1[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op16.run(tA16, tW, cG);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w3 + row_w_off + ((k + c_off) >> 1)), s3[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op16.run(tA16, tW, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) {
                    mid[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)situ_f32((float)(bfloat)cU[i], (float)(bfloat)cG[i]);
                }
            }
        }
    } else if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
        auto cG = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        auto cU = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 32u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_tok * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(latent + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(latent + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            // Gate W1
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w1 + row_w_off + ((k + c_off) >> 1)), s1[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cG);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Up W3 (reuses smA!)
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w3 + row_w_off + ((k + c_off) >> 1)), s3[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) {
                    mid[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)situ_f32((float)(bfloat)cU[i], (float)(bfloat)cG[i]);
                }
            }
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
        auto cG = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        auto cU = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < cnt) {
                uint64_t ao = (uint64_t)a_tok * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(latent + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(latent + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w1 + row_w_off + ((k + c_off) >> 1)), s1[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cG);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w3 + row_w_off + ((k + c_off) >> 1)), s3[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) {
                    mid[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)situ_f32((float)(bfloat)cU[i], (float)(bfloat)cG[i]);
                }
            }
        }
    }
}

// Bucketed MXFP4 Down (w2) using NAX for cnt > 8, weight-amortized GEMV for cnt <= 8
// Indirect Grid = (N/64 = 32, num_work_tiles, 1), TG = (128)
kernel void moe_mxfp4_bucket_down(
    device const bfloat* mid        [[buffer(0)]], // [B*10, 2048]
    device const uint32_t* offsets  [[buffer(1)]], // [513]
    device const uint32_t* sorted_s [[buffer(2)]], // [B*10]
    device const uint2* work_tiles  [[buffer(3)]], // (e, base)
    device const uchar* w2          [[buffer(4)]], // [512, 2048, 1024]
    device const uchar* s2          [[buffer(5)]], // [512, 2048, 64]
    device bfloat* out              [[buffer(6)]], // [B*10, 2048]
    constant MoeBucketNaxParams& p  [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x;
    uint base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[64];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    if (cnt <= 3u) {
        uint row_start = n0 + sg * 16u;
        uint row_end = min(row_start + 16u, p.N);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* dw = w2 + ew_base + (uint64_t)r * kb;
            device const uchar* ds = s2 + es_base + (uint64_t)r * kg;
            float acc[3] = {0,0,0};
            for (uint k = lane * 32u; k < p.K; k += 1024u) {
                uint off = k >> 1, g = k >> 5;
                uint4 vdw = *(device const uint4*)(dw + off);
                float sc = ue8m0_to_float(ds[g]);
                for (uint i = 0u; i < cnt; ++i) {
                    device const bfloat* xp = mid + (uint64_t)sm_slot[i] * p.K + k;
                    float tv = 0.0f;
                    { ulong2 xr = *(device const ulong2*)(xp);       tv += fp4_dot8_f4(vdw.x, float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(xr.y))); }
                    { ulong2 xr = *(device const ulong2*)(xp + 8u);  tv += fp4_dot8_f4(vdw.y, float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(xr.y))); }
                    { ulong2 xr = *(device const ulong2*)(xp + 16u); tv += fp4_dot8_f4(vdw.z, float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(xr.y))); }
                    { ulong2 xr = *(device const ulong2*)(xp + 24u); tv += fp4_dot8_f4(vdw.w, float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(xr.y))); }
                    acc[i] = fma(tv, sc, acc[i]);
                }
            }
            for (uint i = 0u; i < cnt; ++i) {
                float o = simd_sum(acc[i]);
                if (lane == 0u) out[(uint64_t)sm_slot[i] * p.N + r] = (bfloat)o;
            }
        }
        return;
    }

    threadgroup bfloat smA[64][32];
    threadgroup bfloat smW[64][32];
    uint r_idx = tid >> 1;
    uint c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t row_w_off = ew_base + (uint64_t)row_g * kb;
    uint64_t row_s_off = es_base + (uint64_t)row_g * kg;
    uint a_slot = (r_idx < cnt) ? sm_slot[r_idx] : 0u;

    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    if (cnt <= 16u) {
        constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc16, execution_simdgroups<4>> op16;
        auto tA16 = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
        auto cT = op16.get_destination_cooperative_tensor<decltype(tA16), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 16u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_slot * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(mid + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(mid + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w2 + row_w_off + ((k + c_off) >> 1)), s2[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op16.run(tA16, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    } else if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 32u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_slot * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(mid + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(mid + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w2 + row_w_off + ((k + c_off) >> 1)), s2[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < cnt) {
                uint64_t ao = (uint64_t)a_slot * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(mid + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(mid + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
            if (valid_w) {
                dequant_mxfp4_16_to_bf16(*(device const uint2*)(w2 + row_w_off + ((k + c_off) >> 1)), s2[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    }
}

// --- 5. Fused NAX DSA Indexer Scoring (64 heads x 64 keys x 128 dim in ONE matmul2d!) ---
// Grid = (ceil(max_S / 64), B), TG = (128)
struct IndexerNaxParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t max_S;
    uint32_t window;     // 128
    float inv_sqrt_hd;   // (64 * 128)^-0.5
};

kernel void mla_indexer_score_nax(
    device bfloat* q_idx         [[buffer(0)]], // [B, 64, 128]
    device bfloat* k_cache       [[buffer(1)]], // [max_ctx, 128]
    device const bfloat* weights [[buffer(2)]], // [B, 64]
    device float* scores         [[buffer(3)]], // [B, max_S]
    constant IndexerNaxParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint t0 = tgid.x * 64u;
    if (t0 >= p.max_S) return;
    uint pos = p.start_pos + b;

    // Early out if entire 64-key tile is inside recent window or causal future!
    if (t0 + p.window > pos) {
        if (tid < 64u && (t0 + tid) < p.max_S) {
            scores[(uint64_t)b * p.max_S + t0 + tid] = -INFINITY;
        }
        return;
    }

    threadgroup float sm_w[64];
    threadgroup atomic_float sm_sum[64];
    if (tid < 64u) {
        sm_w[tid] = (float)weights[(uint64_t)b * 64u + tid] * p.inv_sqrt_hd;
        atomic_store_explicit(&sm_sum[tid], 0.0f, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NAX matmul2d: Q[64, 128] @ K[64, 128]^T -> [64 heads, 64 keys]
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

    // Sum max(cT[h, k], 0) * sm_w[h] over h=0..63 into sm_sum[k]!
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint k_loc = (uint)idx[0]; // key 0..63
            uint h     = (uint)idx[1]; // head 0..63
            float v = max(cT[i], 0.0f) * sm_w[h];
            if (v != 0.0f) atomic_fetch_add_explicit(&sm_sum[k_loc], v, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u && (t0 + tid) < p.max_S) {
        uint t = t0 + tid;
        scores[(uint64_t)b * p.max_S + t] = (t + p.window > pos)
            ? -INFINITY
            : atomic_load_explicit(&sm_sum[tid], memory_order_relaxed);
    }
}

// --- 6. NAX VHA Postmix: Y[b, 64, D] = mix[64, 64] @ X[b, 64, D] (D=512 or 256) ---
// Grid = (D / 64, B), TG = (128)
struct VhaNaxParams {
    uint32_t B;
    uint32_t D; // 512 or 256
};

kernel void vha_mix_nax(
    device bfloat* X         [[buffer(0)]], // [B, 64, D]
    device bfloat* mix       [[buffer(1)]], // [64, 64]
    device bfloat* Y         [[buffer(2)]], // [B, 64, D]
    constant VhaNaxParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    device bfloat* xb = X + (uint64_t)b * 64u * p.D;
    device bfloat* yb = Y + (uint64_t)b * 64u * p.D;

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
            uint col = d0 + (uint)idx[0];
            uint row = (uint)idx[1];
            yb[(uint64_t)row * p.D + col] = (bfloat)cT[i];
        }
    }
}

// Zero-spill 1-row-per-simdgroup helper for cnt >= 2 (ONLY 2*NB regs -> ZERO spilling up to NB=7!)
template <uint NB>
inline void moe_verify_gu_1r(
    device const bfloat* latent, device const uint32_t* sorted_s,
    device const uchar* gw, device const uchar* gs,
    device const uchar* uw, device const uchar* us,
    device bfloat* mid, uint base, uint r,
    constant MoeBucketNaxParams& p, uint lane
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
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = latent + (uint64_t)(slots[i] / p.top_k) * p.K + k;
            float tg_v = 0.0f, tu_v = 0.0f;
            { ulong2 xr=*(device const ulong2*)(xp);     float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg_v+=fp4_dot8_f4(vgw.x,x0,x1); tu_v+=fp4_dot8_f4(vuw.x,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg_v+=fp4_dot8_f4(vgw.y,x0,x1); tu_v+=fp4_dot8_f4(vuw.y,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg_v+=fp4_dot8_f4(vgw.z,x0,x1); tu_v+=fp4_dot8_f4(vuw.z,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg_v+=fp4_dot8_f4(vgw.w,x0,x1); tu_v+=fp4_dot8_f4(vuw.w,x0,x1); }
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
inline void moe_verify_down_1r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw, device const uchar* ds,
    device bfloat* out, uint base, uint r,
    constant MoeBucketNaxParams& p, uint lane
) {
    float a[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a[i] = 0.0f; slots[i] = sorted_s[base + i]; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vdw = *(device const uint4*)(dw + off);
        float sc = ue8m0_to_float(ds[g]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = mid + (uint64_t)slots[i] * p.K + k;
            float tv = 0.0f;
            { ulong2 xr=*(device const ulong2*)(xp);     tv+=fp4_dot8_f4(vdw.x, float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  tv+=fp4_dot8_f4(vdw.y, float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); tv+=fp4_dot8_f4(vdw.z, float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); tv+=fp4_dot8_f4(vdw.w, float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(xr.y))); }
            a[i] = fma(tv, sc, a[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(a[i]);
        if (lane == 0u) out[(uint64_t)slots[i] * p.N + r] = (bfloat)o;
    }
}

// --- 7. Ultra-Low-Register Bucketed MXFP4 Verify Kernels (cnt==1 2r/sg, cnt>=2 1r/sg!) ---
kernel void moe_mxfp4_verify_gu_situ(
    device const bfloat* latent     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]],
    constant MoeBucketNaxParams& p  [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);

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
            { ulong2 xr=*(device const ulong2*)(xp);     float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.x,x0,x1); tg1+=fp4_dot8_f4(vgw1.x,x0,x1); tu0+=fp4_dot8_f4(vuw0.x,x0,x1); tu1+=fp4_dot8_f4(vuw1.x,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.y,x0,x1); tg1+=fp4_dot8_f4(vgw1.y,x0,x1); tu0+=fp4_dot8_f4(vuw0.y,x0,x1); tu1+=fp4_dot8_f4(vuw1.y,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.z,x0,x1); tg1+=fp4_dot8_f4(vgw1.z,x0,x1); tu0+=fp4_dot8_f4(vuw0.z,x0,x1); tu1+=fp4_dot8_f4(vuw1.z,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.w,x0,x1); tg1+=fp4_dot8_f4(vgw1.w,x0,x1); tu0+=fp4_dot8_f4(vuw0.w,x0,x1); tu1+=fp4_dot8_f4(vuw1.w,x0,x1); }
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

    // cnt >= 2: 1 row at a time (only 2*NB regs -> ZERO spilling, full occupancy!)
    for (uint rr = 0u; rr < 2u; ++rr) {
        uint r = rb + rr;
        if (r >= p.N) break;
        device const uchar* gw = (rr == 0u) ? gw0 : gw1;
        device const uchar* gs = (rr == 0u) ? gs0 : gs1;
        device const uchar* uw = (rr == 0u) ? uw0 : uw1;
        device const uchar* us = (rr == 0u) ? us0 : us1;
        for (uint b_off = 0u; b_off < cnt; ) {
            uint rem = cnt - b_off;
            if (rem >= 7u) { moe_verify_gu_1r<7u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 7u; }
            else if (rem == 6u) { moe_verify_gu_1r<6u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 6u; }
            else if (rem == 5u) { moe_verify_gu_1r<5u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 5u; }
            else if (rem == 4u) { moe_verify_gu_1r<4u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 4u; }
            else if (rem == 3u) { moe_verify_gu_1r<3u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 3u; }
            else if (rem == 2u) { moe_verify_gu_1r<2u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 2u; }
            else { moe_verify_gu_1r<1u>(latent, sorted_s, gw, gs, uw, us, mid, base + b_off, r, p, lane); b_off += 1u; }
        }
    }
}

kernel void moe_mxfp4_verify_down(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeBucketNaxParams& p  [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);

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
            { ulong2 xr=*(device const ulong2*)(xp);     float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.x,x0,x1); t1+=fp4_dot8_f4(vw1.x,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.y,x0,x1); t1+=fp4_dot8_f4(vw1.y,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.z,x0,x1); t1+=fp4_dot8_f4(vw1.z,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.w,x0,x1); t1+=fp4_dot8_f4(vw1.w,x0,x1); }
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
            if (rem >= 7u) { moe_verify_down_1r<7u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 7u; }
            else if (rem == 6u) { moe_verify_down_1r<6u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 6u; }
            else if (rem == 5u) { moe_verify_down_1r<5u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 5u; }
            else if (rem == 4u) { moe_verify_down_1r<4u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 4u; }
            else if (rem == 3u) { moe_verify_down_1r<3u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 3u; }
            else if (rem == 2u) { moe_verify_down_1r<2u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 2u; }
            else { moe_verify_down_1r<1u>(mid, sorted_s, dw, ds, out, base + b_off, r, p, lane); b_off += 1u; }
        }
    }
}
