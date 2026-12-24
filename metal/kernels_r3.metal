#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r3.metal — Move 37 Round 3 M5 Ultra Super-Kernels for ERNIE-5.5
//   1. L0-LUT FP8 Unpack + Register-Isolated gemv_fp8/bf16_mb & mb_hi (TG=128)
//   2. Split-K FP8 NAX (B=6..32, m8/m16/m32) + L0-LUT FP8 NAX (m16/m32/m64/m128)
//   3. Fused 1-TG Router Top-K + Buckets + Zero-Spill 2-Row Unpack-Once MXFP4 Verify
//   4. Zero-smA Stacked Gate+Up BN=32 Dynamic BM=32/64 MXFP4 MoE NAX (striped!)
//      + Dynamic BM=32/64 Striped MXFP4 Down NAX
//   5. Single-Pass FP16 Flash MLA NAX & HCA NAX (1 PV matmul -> 2x PV throughput!)
//      + Batched BM=16 MLA Embed/Unembed NAX + Block-Shared 8-SG DSpark/HCA/MLA SDPA
//      + Multi-Branch Tree-Aware HCA & MLA Attention (BR=2 zero-extra-pass!)
// ============================================================================

inline half4 fp8_lut4_h(uint w32) {
    uchar4 b = as_type<uchar4>(w32);
    return half4(FP8_E4M3_H[b.x], FP8_E4M3_H[b.y], FP8_E4M3_H[b.z], FP8_E4M3_H[b.w]);
}

inline float4 fp8_lut4(uint w32) {
    return float4(fp8_lut4_h(w32));
}

// ============================================================================
// 1. Register-Isolated L0-LUT FP8 & BF16 Batched GEMVs (TG=128 = 8 rows/TG!)
// ============================================================================

struct Fp8R3Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;   // (K + 127) >> 7
    uint32_t groups; // 1 normally, 8 for HCA wo_a
    uint32_t flags;  // bit0: mul_sigmoid(aux), bit1: add(aux)
};

template <uint NB>
inline void gemv_fp8_r3_unrolled(
    device const bfloat* X,
    device const uchar* w0, device const uchar* w1,
    device const float* s_row,
    device const bfloat* aux, device bfloat* Y,
    uint b0, uint r0, uint r1, uint rb, uint x_stride, uint x_off,
    constant Fp8R3Params& p, uint lane
) {
    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        float sc = s_row[(kb >> 7) + sub_blk];
        uint4 vw0 = *(device const uint4*)(w0 + col);
        uint4 vw1 = *(device const uint4*)(w1 + col);
        float4 f0a = fp8_lut4(vw0.x), f0b = fp8_lut4(vw0.y), f0c = fp8_lut4(vw0.z), f0d = fp8_lut4(vw0.w);
        float4 f1a = fp8_lut4(vw1.x), f1b = fp8_lut4(vw1.y), f1c = fp8_lut4(vw1.z), f1d = fp8_lut4(vw1.w);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * x_stride + x_off + col;
            ulong2 xu0 = *(device const ulong2*)(xp);
            ulong2 xu1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
            float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
            float d0 = dot(f0a, x0) + dot(f0b, x1) + dot(f0c, x2) + dot(f0d, x3);
            float d1 = dot(f1a, x0) + dot(f1b, x1) + dot(f1c, x2) + dot(f1d, x3);
            a0[i] = fma(d0, sc, a0[i]);
            a1[i] = fma(d1, sc, a1[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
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

// Register-isolated B=1..4 FP8 GEMV: Grid = (ceil(N/8), ceil(B/4)), TG = (128)
kernel void gemv_fp8_mb_r3(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const float* S    [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device bfloat* Y         [[buffer(4)]],
    constant Fp8R3Params& p  [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const float* s_row = S + (uint64_t)(r0 >> 7) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;
    device const uchar* w1 = W + (uint64_t)r1 * p.K;
    uint x_stride = p.groups * p.K;
    uint x_off = (p.groups > 1u) ? ((r0 / (p.N / p.groups)) * p.K) : 0u;
    switch (nb) {
        case 1u: gemv_fp8_r3_unrolled<1u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 2u: gemv_fp8_r3_unrolled<2u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 3u: gemv_fp8_r3_unrolled<3u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        default: gemv_fp8_r3_unrolled<4u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
    }
}

// Register-isolated B=5..8 FP8 GEMV: Grid = (ceil(N/8), ceil(B/8)), TG = (128)
kernel void gemv_fp8_mb_hi_r3(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const float* S    [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device bfloat* Y         [[buffer(4)]],
    constant Fp8R3Params& p  [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const float* s_row = S + (uint64_t)(r0 >> 7) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;
    device const uchar* w1 = W + (uint64_t)r1 * p.K;
    uint x_stride = p.groups * p.K;
    uint x_off = (p.groups > 1u) ? ((r0 / (p.N / p.groups)) * p.K) : 0u;
    switch (nb) {
        case 5u: gemv_fp8_r3_unrolled<5u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 6u: gemv_fp8_r3_unrolled<6u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        case 7u: gemv_fp8_r3_unrolled<7u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
        default: gemv_fp8_r3_unrolled<8u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, x_stride, x_off, p, lane); break;
    }
}

struct Bf16R3Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: in_is_f32, bit2: apply_multimax
};

template <uint NB>
inline void gemv_bf16_r3_unrolled(
    device const uchar* X_raw,
    device const bfloat* w0, device const bfloat* w1,
    device uchar* Y_raw, device const float* mm_r, device const float* mm_t,
    uint b0, uint r0, uint r1, uint rb,
    constant Bf16R3Params& p, uint lane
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

// Register-isolated B=1..4 BF16 GEMV: Grid = (ceil(N/8), ceil(B/4)), TG = (128)
kernel void gemv_bf16_mb_r3(
    device const uchar* X_raw [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device uchar* Y_raw       [[buffer(2)]],
    device const float* mm_r  [[buffer(3)]],
    device const float* mm_t  [[buffer(4)]],
    constant Bf16R3Params& p  [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_r3_unrolled<1u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_bf16_r3_unrolled<2u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_bf16_r3_unrolled<3u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        default: gemv_bf16_r3_unrolled<4u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
    }
}

// Register-isolated B=5..8 BF16 GEMV: Grid = (ceil(N/8), ceil(B/8)), TG = (128)
kernel void gemv_bf16_mb_hi_r3(
    device const uchar* X_raw [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device uchar* Y_raw       [[buffer(2)]],
    device const float* mm_r  [[buffer(3)]],
    device const float* mm_t  [[buffer(4)]],
    constant Bf16R3Params& p  [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 5u: gemv_bf16_r3_unrolled<5u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_bf16_r3_unrolled<6u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_bf16_r3_unrolled<7u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
        default: gemv_bf16_r3_unrolled<8u>(X_raw, w0, w1, Y_raw, mm_r, mm_t, b0, r0, r1, rb, p, lane); break;
    }
}

// ============================================================================
// 2. L0-LUT FP8 NAX (m16/m32/m64/m128) + Split-K FP8 NAX (B=6..32, SK=2..6!)
// ============================================================================

template <int BM>
inline void gemm_fp8_nax_r3_impl(
    device bfloat* A, device const uchar* W, device const float* S,
    device const bfloat* aux, device bfloat* Y,
    constant Fp8R3Params& p, uint2 tgid, uint tid,
    threadgroup bfloat (*smW)[64 * 64]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.B) return;

    uint x_stride = p.groups * p.K;
    uint x_off = (p.groups > 1u) ? ((n0 / (p.N / p.groups)) * p.K) : 0u;
    uint n_blk = n0 >> 7;
    uint r_loc = tid >> 1;
    uint c_loc = (tid & 1u) << 5;
    uint g_row = min(n0 + r_loc, p.N - 1u);
    device const uchar* w_row = W + (uint64_t)g_row * p.K;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;

    auto stage_w = [&](uint kb, uint buf) {
        float sc = s_row[kb >> 7];
        uint4 v0 = *(device const uint4*)(w_row + kb + c_loc);
        uint4 v1 = *(device const uint4*)(w_row + kb + c_loc + 16u);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + c_loc]);
        dst[0] = bfloat4(fp8_lut4(v0.x) * sc);
        dst[1] = bfloat4(fp8_lut4(v0.y) * sc);
        dst[2] = bfloat4(fp8_lut4(v0.z) * sc);
        dst[3] = bfloat4(fp8_lut4(v0.w) * sc);
        dst[4] = bfloat4(fp8_lut4(v1.x) * sc);
        dst[5] = bfloat4(fp8_lut4(v1.y) * sc);
        dst[6] = bfloat4(fp8_lut4(v1.z) * sc);
        dst[7] = bfloat4(fp8_lut4(v1.w) * sc);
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
            if (row < p.B && col < p.N) {
                uint64_t out_idx = (uint64_t)row * p.N + col;
                float val = cT[i];
                if (p.flags & 1u)      val = (float)(bfloat)val * sigmoid_f32((float)aux[out_idx]);
                else if (p.flags & 2u) val = (float)(bfloat)val + (float)aux[out_idx];
                Y[out_idx] = (bfloat)val;
            }
        }
    }
}

kernel void gemm_fp8_nax_r3_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant Fp8R3Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_r3_impl<16>(A, W, S, aux, Y, p, tgid, tid, smW); }

kernel void gemm_fp8_nax_r3_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant Fp8R3Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_r3_impl<32>(A, W, S, aux, Y, p, tgid, tid, smW); }

kernel void gemm_fp8_nax_r3_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant Fp8R3Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_r3_impl<64>(A, W, S, aux, Y, p, tgid, tid, smW); }

kernel void gemm_fp8_nax_r3_m128(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant Fp8R3Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_r3_impl<128>(A, W, S, aux, Y, p, tgid, tid, smW); }

// Split-K FP8 NAX for B=6..32: Grid = (ceil(N/64), sk), TG = (128), saturates all 80 M5 Ultra cores!
struct Fp8SkParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;
    uint32_t groups;
    uint32_t sk;
    uint32_t flags; // bit0: mul_sigmoid(aux), bit1: add(aux)
};

template <int BM>
inline void gemm_fp8_nax_sk_impl(
    device bfloat* A, device const uchar* W, device const float* S,
    device float* partial, constant Fp8SkParams& p,
    uint2 tgid, uint tid, threadgroup bfloat (*smW)[64 * 64]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint sk_id = tgid.y;
    if (n0 >= p.N || sk_id >= p.sk) return;

    uint k_blocks = p.K >> 6; // number of 64-dim blocks
    uint kb_per = (k_blocks + p.sk - 1u) / p.sk;
    uint st_start = sk_id * kb_per;
    uint st_end   = min(k_blocks, st_start + kb_per);
    uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.B * p.N;

    if (st_start >= st_end) {
        // Zero this unused split slice cleanly
        for (uint r = 0u; r < p.B; ++r) {
            for (uint c = tid; c < 64u; c += 128u) {
                if (n0 + c < p.N) partial[base_sk + (uint64_t)r * p.N + n0 + c] = 0.0f;
            }
        }
        return;
    }

    uint x_stride = p.groups * p.K;
    uint x_off = (p.groups > 1u) ? ((n0 / (p.N / p.groups)) * p.K) : 0u;
    uint n_blk = n0 >> 7;
    uint r_loc = tid >> 1;
    uint c_loc = (tid & 1u) << 5;
    uint g_row = min(n0 + r_loc, p.N - 1u);
    device const uchar* w_row = W + (uint64_t)g_row * p.K;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;

    auto stage_w = [&](uint kb, uint buf) {
        float sc = s_row[kb >> 7];
        uint4 v0 = *(device const uint4*)(w_row + kb + c_loc);
        uint4 v1 = *(device const uint4*)(w_row + kb + c_loc + 16u);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + c_loc]);
        dst[0] = bfloat4(fp8_lut4(v0.x) * sc);
        dst[1] = bfloat4(fp8_lut4(v0.y) * sc);
        dst[2] = bfloat4(fp8_lut4(v0.z) * sc);
        dst[3] = bfloat4(fp8_lut4(v0.w) * sc);
        dst[4] = bfloat4(fp8_lut4(v1.x) * sc);
        dst[5] = bfloat4(fp8_lut4(v1.y) * sc);
        dst[6] = bfloat4(fp8_lut4(v1.z) * sc);
        dst[7] = bfloat4(fp8_lut4(v1.w) * sc);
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

    auto mA0 = tA.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    stage_w(st_start << 6, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = st_start; st < st_end; ++st) {
        uint buf = (st - st_start) & 1u;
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
            uint col = n0 + (uint)idx[0];
            uint row = (uint)idx[1];
            if (row < p.B && col < p.N) {
                partial[base_sk + (uint64_t)row * p.N + col] = cT[i];
            }
        }
    }
}

kernel void gemm_fp8_nax_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_sk_impl<8>(A, W, S, partial, p, tgid, tid, smW); }

kernel void gemm_fp8_nax_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_sk_impl<16>(A, W, S, partial, p, tgid, tid, smW); }

kernel void gemm_fp8_nax_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][64 * 64]; gemm_fp8_nax_sk_impl<32>(A, W, S, partial, p, tgid, tid, smW); }

struct SkReduceR3Params {
    uint32_t total; // B * N
    uint32_t sk;
    uint32_t flags; // bit0: mul_sigmoid(aux), bit1: add(aux)
};

kernel void splitk_reduce_fp8_bf16(
    device const float* partial [[buffer(0)]],
    device const bfloat* aux    [[buffer(1)]],
    device bfloat* Y            [[buffer(2)]],
    constant SkReduceR3Params& p [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i >= p.total) return;
    float4 acc = *(device const float4*)(partial + i);
    for (uint s = 1u; s < p.sk; ++s) {
        acc += *(device const float4*)(partial + (uint64_t)s * p.total + i);
    }
    if (p.flags & 1u) {
        float4 g = float4(*(device const bfloat4*)(aux + i));
        float4 b = float4(bfloat4(acc));
        acc = float4(b.x * sigmoid_f32(g.x), b.y * sigmoid_f32(g.y), b.z * sigmoid_f32(g.z), b.w * sigmoid_f32(g.w));
    } else if (p.flags & 2u) {
        acc = float4(bfloat4(acc)) + float4(*(device const bfloat4*)(aux + i));
    }
    *(device bfloat4*)(Y + i) = bfloat4(acc);
}

// ============================================================================
// 3. Fused 1-TG Router Top-10 + Buckets (B <= 32)
//    + Zero-Spill 2-Row Unpack-Once MXFP4 Verify (gu_2r<1..2>, down_2r<1..4>)
// ============================================================================

struct FusedRouterBucketParams {
    uint32_t B;
    uint32_t E;          // 512
    uint32_t top_k;      // 10
    uint32_t n_tiles_x;  // N / 8 = 256
    uint32_t tile_m;     // 32
};

// Grid = (1), TG = (256 = 8 SGs): eliminates 1 kernel dispatch + 1 device barrier on all 42 MoE layers!
kernel void ernie_router_topk_and_buckets(
    device const float* scores      [[buffer(0)]], // [B, 512]
    device const float* bias        [[buffer(1)]], // [512]
    device const float* scale_param [[buffer(2)]], // [512]
    device uint32_t* out_ids        [[buffer(3)]], // [B, 10]
    device float* out_weights       [[buffer(4)]], // [B, 10]
    device uint32_t* offsets        [[buffer(5)]], // [513]
    device uint32_t* sorted_slots   [[buffer(6)]], // [B * 10]
    device uint2* work_tiles        [[buffer(7)]], // (e, base)
    device uint32_t* indirect_args  [[buffer(8)]], // [3]
    constant FusedRouterBucketParams& p [[buffer(9)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup float sm_bias[512];
    threadgroup float sm_scale[512];

    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
        sm_bias[e]  = bias[e];
        sm_scale[e] = scale_param[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 SGs select Top-10 for tokens b = sg, sg+8, ... < B
    for (uint b = sg; b < p.B; b += 8u) {
        device const float* sc = scores + (uint64_t)b * p.E;
        float local_biased[16];
        float local_raw[16];
        for (uint j = 0u; j < 16u; ++j) {
            uint e = lane * 16u + j;
            float r = sc[e];
            local_raw[j] = r;
            local_biased[j] = r + sm_bias[e];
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
            float gv = bv;
            uint ge = be;
            for (uint off = 16u; off > 0u; off >>= 1) {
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

    uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = out_ids[s];
        uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_slots[pos] = s;
    }
}

struct MoeR3Params {
    uint32_t top_k; // 10
    uint32_t N;     // 2048
    uint32_t K;     // 2048
};

// Zero-Spill 2-Row Chunked-8 Unpack-Once MXFP4 Gate+Up+SiTU (NB = 1 or 2)
// Unpacks each FP4 nibble ONCE per 8-dim chunk AND reads latent ONCE shared across r0, r1, gate, up!
template <uint NB>
inline void moe_verify_gu_2r_r3(
    device const bfloat* latent, device const uint32_t* sorted_s,
    device const uchar* gw0, device const uchar* gs0,
    device const uchar* gw1, device const uchar* gs1,
    device const uchar* uw0, device const uchar* us0,
    device const uchar* uw1, device const uchar* us1,
    device bfloat* mid, uint base, uint rb, bool has_r1,
    constant MoeR3Params& p, uint lane
) {
    float ag0[NB], ag1[NB], au0[NB], au1[NB];
    uint slots[NB];
    uint toks[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        ag0[i] = 0.0f; ag1[i] = 0.0f; au0[i] = 0.0f; au1[i] = 0.0f;
        slots[i] = sorted_s[base + i];
        toks[i] = slots[i] / p.top_k;
    }

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vgw0 = *(device const uint4*)(gw0 + off), vgw1 = *(device const uint4*)(gw1 + off);
        uint4 vuw0 = *(device const uint4*)(uw0 + off), vuw1 = *(device const uint4*)(uw1 + off);
        float sg0 = ue8m0_to_float(gs0[g]), sg1 = ue8m0_to_float(gs1[g]);
        float su0 = ue8m0_to_float(us0[g]), su1 = ue8m0_to_float(us1[g]);

        float tg0[NB], tg1[NB], tu0[NB], tu1[NB];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) { tg0[i]=0; tg1[i]=0; tu0[i]=0; tu1[i]=0; }

        half4 g0a, g0b, g1a, g1b, u0a, u0b, u1a, u1b;

        #define GU_CHUNK(COMP, KOFF) { \
            fp4_unpack8_h4(vgw0.COMP, g0a, g0b); fp4_unpack8_h4(vgw1.COMP, g1a, g1b); \
            fp4_unpack8_h4(vuw0.COMP, u0a, u0b); fp4_unpack8_h4(vuw1.COMP, u1a, u1b); \
            float4 fg0a=float4(g0a), fg0b=float4(g0b), fg1a=float4(g1a), fg1b=float4(g1b); \
            float4 fu0a=float4(u0a), fu0b=float4(u0b), fu1a=float4(u1a), fu1b=float4(u1b); \
            for (uint i = 0u; i < NB; ++i) { \
                ulong2 xr = *(device const ulong2*)(latent + (uint64_t)toks[i] * p.K + k + (KOFF)); \
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); \
                tg0[i] += dot(fg0a, x0) + dot(fg0b, x1); \
                tg1[i] += dot(fg1a, x0) + dot(fg1b, x1); \
                tu0[i] += dot(fu0a, x0) + dot(fu0b, x1); \
                tu1[i] += dot(fu1a, x0) + dot(fu1b, x1); \
            } \
        }
        GU_CHUNK(x,  0u);
        GU_CHUNK(y,  8u);
        GU_CHUNK(z, 16u);
        GU_CHUNK(w, 24u);
        #undef GU_CHUNK

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ag0[i] = fma(tg0[i], sg0, ag0[i]);
            ag1[i] = fma(tg1[i], sg1, ag1[i]);
            au0[i] = fma(tu0[i], su0, au0[i]);
            au1[i] = fma(tu1[i], su1, au1[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og0 = (float)(bfloat)simd_sum(ag0[i]), og1 = (float)(bfloat)simd_sum(ag1[i]);
        float ou0 = (float)(bfloat)simd_sum(au0[i]), ou1 = (float)(bfloat)simd_sum(au1[i]);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slots[i] * p.N;
            dst[rb] = (bfloat)situ_f32(ou0, og0);
            if (has_r1) dst[rb + 1u] = (bfloat)situ_f32(ou1, og1);
        }
    }
}

// Zero-Spill 2-Row Chunked-8 Unpack-Once MXFP4 Down (NB = 1..4)
template <uint NB>
inline void moe_verify_down_2r_r3(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw0, device const uchar* ds0,
    device const uchar* dw1, device const uchar* ds1,
    device bfloat* out, uint base, uint rb, bool has_r1,
    constant MoeR3Params& p, uint lane
) {
    float a0[NB], a1[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f;
        slots[i] = sorted_s[base + i];
    }

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vw0 = *(device const uint4*)(dw0 + off), vw1 = *(device const uint4*)(dw1 + off);
        float sc0 = ue8m0_to_float(ds0[g]), sc1 = ue8m0_to_float(ds1[g]);

        float t0[NB], t1[NB];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) { t0[i] = 0.0f; t1[i] = 0.0f; }

        half4 w0a, w0b, w1a, w1b;
        #define DN_CHUNK(COMP, KOFF) { \
            fp4_unpack8_h4(vw0.COMP, w0a, w0b); fp4_unpack8_h4(vw1.COMP, w1a, w1b); \
            float4 fw0a=float4(w0a), fw0b=float4(w0b), fw1a=float4(w1a), fw1b=float4(w1b); \
            for (uint i = 0u; i < NB; ++i) { \
                ulong2 xr = *(device const ulong2*)(mid + (uint64_t)slots[i] * p.K + k + (KOFF)); \
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); \
                t0[i] += dot(fw0a, x0) + dot(fw0b, x1); \
                t1[i] += dot(fw1a, x0) + dot(fw1b, x1); \
            } \
        }
        DN_CHUNK(x,  0u);
        DN_CHUNK(y,  8u);
        DN_CHUNK(z, 16u);
        DN_CHUNK(w, 24u);
        #undef DN_CHUNK

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            a0[i] = fma(t0[i], sc0, a0[i]);
            a1[i] = fma(t1[i], sc1, a1[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slots[i] * p.N;
            dst[rb] = (bfloat)o0;
            if (has_r1) dst[rb + 1u] = (bfloat)o1;
        }
    }
}

kernel void moe_mxfp4_verify_gu_situ_r3(
    device const bfloat* latent     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]],
    constant MoeR3Params& p         [[buffer(9)]],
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
    bool has_r1 = (rb + 1u < p.N);
    uint r0 = rb, r1 = has_r1 ? (rb + 1u) : rb;

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t b0 = (uint64_t)e * p.N + r0, b1 = (uint64_t)e * p.N + r1;
    device const uchar* gw0 = w1 + b0 * kb, *gw1 = w1 + b1 * kb;
    device const uchar* gs0 = s1 + b0 * kg, *gs1 = s1 + b1 * kg;
    device const uchar* uw0 = w3 + b0 * kb, *uw1 = w3 + b1 * kb;
    device const uchar* us0 = s3 + b0 * kg, *us1 = s3 + b1 * kg;

    for (uint bo = 0u; bo < cnt; ) {
        if (cnt - bo >= 2u) {
            moe_verify_gu_2r_r3<2u>(latent, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base + bo, rb, has_r1, p, lane);
            bo += 2u;
        } else {
            moe_verify_gu_2r_r3<1u>(latent, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base + bo, rb, has_r1, p, lane);
            bo += 1u;
        }
    }
}

kernel void moe_mxfp4_verify_down_r3(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeR3Params& p         [[buffer(7)]],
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
    bool has_r1 = (rb + 1u < p.N);
    uint r0 = rb, r1 = has_r1 ? (rb + 1u) : rb;

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* dw0 = w2 + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* dw1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* ds0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* ds1 = s2 + ((uint64_t)e * p.N + r1) * kg;

    for (uint bo = 0u; bo < cnt; ) {
        uint rem = cnt - bo;
        if (rem >= 4u)      { moe_verify_down_2r_r3<4u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + bo, rb, has_r1, p, lane); bo += 4u; }
        else if (rem == 3u) { moe_verify_down_2r_r3<3u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + bo, rb, has_r1, p, lane); bo += 3u; }
        else if (rem == 2u) { moe_verify_down_2r_r3<2u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + bo, rb, has_r1, p, lane); bo += 2u; }
        else                { moe_verify_down_2r_r3<1u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + bo, rb, has_r1, p, lane); bo += 1u; }
    }
}

// ============================================================================
// 4. Zero-smA Stacked Gate+Up BN=32 Dynamic BM=32/64 MXFP4 MoE NAX (striped!)
//    + Dynamic BM=32/64 Striped MXFP4 Down NAX!
// ============================================================================

struct MoeBucketR3Params {
    uint32_t total_slots; // B * 10
    uint32_t num_experts; // 512
    uint32_t tile_m;      // 64
};

// Emits TWO indirect dispatch buffers: indirect_gu = (n_tiles * 64, 1, 1) and indirect_dn = (n_tiles * 32, 1, 1)
kernel void moe_build_buckets_r3(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]],
    device uint32_t* sorted_slots   [[buffer(2)]],
    device uint2* work_tiles        [[buffer(3)]],
    device uint32_t* indirect_gu    [[buffer(4)]], // [3]
    device uint32_t* indirect_dn    [[buffer(5)]], // [3]
    constant MoeBucketR3Params& p   [[buffer(6)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < 512u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_tiles = 0u;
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
        indirect_gu[0] = n_tiles * 64u; indirect_gu[1] = 1u; indirect_gu[2] = 1u;
        indirect_dn[0] = n_tiles * 32u; indirect_dn[1] = 1u; indirect_dn[2] = 1u;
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

template <int BM>
inline void moe_nax_gu_bn32_impl(
    device bfloat* x_gath,
    device const uchar* w1, device const uchar* s1,
    device const uchar* w3, device const uchar* s3,
    device bfloat* mid_sorted,
    threadgroup bfloat* smW_g, threadgroup bfloat* smW_u,
    uint e, uint base, uint cnt, uint n0, constant MoeR3Params& p, uint tid
) {
    uint r_loc = tid >> 2;         // 0..31
    uint c_off = (tid & 3u) << 4;  // 0, 16, 32, 48
    uint g_row = min(n0 + r_loc, p.N - 1u);
    uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    uint64_t exp_row = (uint64_t)e * p.N + g_row;

    device const uchar* wp1 = w1 + exp_row * kb_stride;
    device const uchar* sp1 = s1 + exp_row * kg_stride;
    device const uchar* wp3 = w3 + exp_row * kb_stride;
    device const uchar* sp3 = s3 + exp_row * kg_stride;

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        x_gath + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt)
    );
    auto tSmG = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_g, extents<int32_t, 64, 32>());
    auto tSmU = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_u, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(
        BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cG = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmU), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    threadgroup bfloat4* dg = (threadgroup bfloat4*)(smW_g + r_loc * 64u + c_off);
    threadgroup bfloat4* du = (threadgroup bfloat4*)(smW_u + r_loc * 64u + c_off);

    auto stage_g = [&](uint kb) {
        uint k_el = kb + c_off;
        uint2 vg = *(device const uint2*)(wp1 + (k_el >> 1));
        float scg = ue8m0_to_float(sp1[k_el >> 5]);
        uchar4 bg0 = as_type<uchar4>(vg.x), bg1 = as_type<uchar4>(vg.y);
        dg[0] = bfloat4(float4(half4(FP4_PAIR_H[bg0.x], FP4_PAIR_H[bg0.y])) * scg);
        dg[1] = bfloat4(float4(half4(FP4_PAIR_H[bg0.z], FP4_PAIR_H[bg0.w])) * scg);
        dg[2] = bfloat4(float4(half4(FP4_PAIR_H[bg1.x], FP4_PAIR_H[bg1.y])) * scg);
        dg[3] = bfloat4(float4(half4(FP4_PAIR_H[bg1.z], FP4_PAIR_H[bg1.w])) * scg);
    };
    auto stage_u = [&](uint kb) {
        uint k_el = kb + c_off;
        uint2 vu = *(device const uint2*)(wp3 + (k_el >> 1));
        float scu = ue8m0_to_float(sp3[k_el >> 5]);
        uchar4 bu0 = as_type<uchar4>(vu.x), bu1 = as_type<uchar4>(vu.y);
        du[0] = bfloat4(float4(half4(FP4_PAIR_H[bu0.x], FP4_PAIR_H[bu0.y])) * scu);
        du[1] = bfloat4(float4(half4(FP4_PAIR_H[bu0.z], FP4_PAIR_H[bu0.w])) * scu);
        du[2] = bfloat4(float4(half4(FP4_PAIR_H[bu1.x], FP4_PAIR_H[bu1.y])) * scu);
        du[3] = bfloat4(float4(half4(FP4_PAIR_H[bu1.z], FP4_PAIR_H[bu1.w])) * scu);
    };

    stage_g(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kb = 0u; kb < p.K; kb += 64u) {
        stage_u(kb);
        auto mA = tA.slice((int32_t)kb, 0);
        op.run(mA, tSmG, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kb + 64u < p.K) stage_g(kb + 64u);
        op.run(mA, tSmU, cU);
        if (kb + 64u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = (uint)idx[1];
            if (row < cnt && col < p.N) {
                float og = (float)(bfloat)cG[i];
                float ou = (float)(bfloat)cU[i];
                mid_sorted[(uint64_t)(base + row) * p.N + col] = (bfloat)situ_f32(ou, og);
            }
        }
    }
}

// Single-Pass Zero-smA Stacked Gate+Up+SiTU BN=32 Dynamic BM=32/64 MXFP4 NAX!
// Eliminates entire gate_sorted DRAM roundtrip (~6.7 GB/chunk!) + 8 KB TG mem -> 2x occupancy + UltraFusion striping!
kernel void moe_mxfp4_nax_gu_situ_bn32(
    device bfloat* x_gath          [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint2* work_tiles [[buffer(2)]],
    device const uchar* w1         [[buffer(3)]],
    device const uchar* s1         [[buffer(4)]],
    device const uchar* w3         [[buffer(5)]],
    device const uchar* s3         [[buffer(6)]],
    device bfloat* mid_sorted      [[buffer(7)]],
    constant MoeR3Params& p        [[buffer(8)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint num_tgs                   [[threadgroups_per_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 6;
    uint n_tile = flat & 63u; // 2048 / 32 = 64
    uint2 tile = work_tiles[m_tile];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint n0 = n_tile * 32u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW_g[32 * 64]; // 4 KB
    threadgroup bfloat smW_u[32 * 64]; // 4 KB -> total 8 KB!
    if (cnt <= 32u) {
        moe_nax_gu_bn32_impl<32>(x_gath, w1, s1, w3, s3, mid_sorted, smW_g, smW_u, e, base, cnt, n0, p, tid);
    } else {
        moe_nax_gu_bn32_impl<64>(x_gath, w1, s1, w3, s3, mid_sorted, smW_g, smW_u, e, base, cnt, n0, p, tid);
    }
}

template <int BM>
inline void moe_nax_down_r3_impl(
    device bfloat* mid_sorted, threadgroup const uint32_t* sm_slots,
    device const uchar* w2, device const uchar* s2,
    device bfloat* exp_out, threadgroup bfloat (*smW)[64 * 64],
    uint e, uint base, uint cnt, uint n0, constant MoeR3Params& p, uint tid
) {
    uint r_loc = tid >> 1;
    uint g_loc = tid & 1u;
    uint g_row = min(n0 + r_loc, p.N - 1u);
    uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    uint64_t exp_row = (uint64_t)e * p.N + g_row;
    device const uchar* dw_p = w2 + exp_row * kb_stride;
    device const uchar* ds_p = s2 + exp_row * kg_stride;

    auto stage_w = [&](uint kb, uint buf) {
        uint off = (kb >> 1) + (g_loc << 4);
        uint g   = (kb >> 5) + g_loc;
        uint4 v  = *(device const uint4*)(dw_p + off);
        float sc = ue8m0_to_float(ds_p[g]);
        threadgroup bfloat4* d = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + (g_loc << 5)]);
        uchar4 b0 = as_type<uchar4>(v.x), b1 = as_type<uchar4>(v.y), b2 = as_type<uchar4>(v.z), b3 = as_type<uchar4>(v.w);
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
        BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt)
    );
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 64>());

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB0), float>();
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
            uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < cnt && col < p.N) {
                exp_out[(uint64_t)sm_slots[row] * p.N + col] = (bfloat)cT[i];
            }
        }
    }
}

kernel void moe_mxfp4_nax_down_r3(
    device bfloat* mid_sorted       [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* exp_out          [[buffer(6)]],
    constant MoeR3Params& p         [[buffer(7)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u; // 2048 / 64 = 32
    uint2 tile = work_tiles[m_tile];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint n0 = n_tile * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[2][64 * 64];
    threadgroup uint32_t sm_slots[64];
    if (tid < cnt) sm_slots[tid] = sorted_s[base + tid];
    if (cnt <= 32u) {
        moe_nax_down_r3_impl<32>(mid_sorted, sm_slots, w2, s2, exp_out, smW, e, base, cnt, n0, p, tid);
    } else {
        moe_nax_down_r3_impl<64>(mid_sorted, sm_slots, w2, s2, exp_out, smW, e, base, cnt, n0, p, tid);
    }
}

// ============================================================================
// 5. Single-Pass FP16 Flash MLA NAX & HCA NAX (eliminates 2nd PV matmul!)
//    + Batched BM=16 MLA Embed/Unembed NAX
//    + Block-Shared 8-SG DSpark / HCA / MLA SDPA!
// ============================================================================

struct MlaFlashR3Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    float scale;
};

// Single-Pass FP16 Flash MLA NAX (eliminates redundant p_lo 2nd PV matmul -> 2x PV throughput + half TG mem!)
kernel void mla_sdpa_mpp_pf_r3(
    device const bfloat* q_abs     [[buffer(0)]],
    device const bfloat* q_pe      [[buffer(1)]],
    device const bfloat* kv_cache  [[buffer(2)]],
    device const bfloat* kpe_cache [[buffer(3)]],
    device const float* attn_sink  [[buffer(4)]],
    device const int32_t* sel_idx  [[buffer(5)]],
    device bfloat* o_abs           [[buffer(6)]],
    constant MlaFlashR3Params& p   [[buffer(7)]],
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
    auto pb = pv_op.get_right_input_cooperative_tensor<half, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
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
                for (short i = 0; i < 2; ++i)
                    ks[tn][i] = (int64_t)max(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8], 0);
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_RANK; kk += 16) {
                for (short j = 0; j < 4; ++j) { qa[j] = qr0[kk + j]; qa[4 + j] = qr1[kk + j]; }
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kv_cache + ks[tn][i] * GM_RANK + fn + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
            #pragma clang loop unroll(full)
            for (short kk = 0; kk < GM_PE; kk += 16) {
                for (short j = 0; j < 4; ++j) { qa[j] = qp0[kk + j]; qa[4 + j] = qp1[kk + j]; }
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
        if (row_writer) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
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
            vec<half, 8> h;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    h[i * 4 + j] = half(e);
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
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
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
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
                if (np == 0)      pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else              pv_op.run(pa, pb, o3);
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

struct HcaFlashR3Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t window_size;
    uint32_t compress_ratio;
    float scale;
    float rope_base;
};

inline float2 apply_hca_invrope_f2(float2 v, uint pair_idx, float pos, float base) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = -pos * inv_freq;
    float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
    return float2(v.x * c - v.y * s, v.x * s + v.y * c);
}
inline void apply_hca_invrope_pair_r3(thread float& x0, thread float& x1, uint pair_idx, float pos, float base) {
    float2 r = apply_hca_invrope_f2(float2(x0, x1), pair_idx, pos, base);
    x0 = r.x; x1 = r.y;
}

// Single-Pass FP16 Flash HCA NAX (eliminates 2nd PV matmul on ALL 37 HCA layers!)
kernel void hca_sdpa_mpp_pf_r3(
    device const bfloat* Q         [[buffer(0)]],
    device const bfloat* local_kv  [[buffer(1)]],
    device const bfloat* pooled_kv [[buffer(2)]],
    device const float* attn_sink  [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant HcaFlashR3Params& p   [[buffer(5)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr int GM_D = 512, GM_HEADS = 64, GM_BK = 128;
    constexpr int INVALID_KEY = 0x7FFFFFFF;
    const uint row = group.y;
    const uint half_heads = group.x;
    if (row >= p.B || half_heads >= 2u) return;

    threadgroup int key_at[2][GM_BK];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup half p_hi[2][GM_BK / 16][32 * 8];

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
            if (at < loc_len)           k = (int)(loc_start + at);
            else if (at < (uint)count)  k = -(int)(at - loc_len) - 1;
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
                for (short i = 0; i < 2; ++i)
                    kp[tn][i] = kv_row_ptr(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8]) + fn;
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_D; kk += 16) {
                for (short j = 0; j < 4; ++j) { qa[j] = qr0[kk + j]; qa[4 + j] = qr1[kk + j]; }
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
        if (row_writer) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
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
            vec<half, 8> h;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    h[i * 4 + j] = half(e);
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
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
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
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
                if (np == 0)      pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else              pv_op.run(pa, pb, o3);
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
                for (short j = 0; j < 4; j += 2) {
                    const short e0 = tn * 8 + i * 4 + j, e1 = e0 + 1;
                    uint d2 = 448u + (uint)(tn * 16 + fn + j);
                    float v2a = (float)(bfloat)(o2[e0] * inv_l), v2b = (float)(bfloat)(o2[e1] * inv_l);
                    apply_hca_invrope_pair_r3(v2a, v2b, (d2 - 448u) >> 1, (float)pos, p.rope_base);
                    o[64 + tn * 16 + j] = (bfloat)v2a; o[64 + tn * 16 + j + 1] = (bfloat)v2b;

                    uint d3 = 480u + (uint)(tn * 16 + fn + j);
                    float v3a = (float)(bfloat)(o3[e0] * inv_l), v3b = (float)(bfloat)(o3[e1] * inv_l);
                    apply_hca_invrope_pair_r3(v3a, v3b, (d3 - 448u) >> 1, (float)pos, p.rope_base);
                    o[96 + tn * 16 + j] = (bfloat)v3a; o[96 + tn * 16 + j + 1] = (bfloat)v3b;
                }
            }
        }
    }
}

// Batched BM=16 MLA Embed/Unembed NAX (for B=2..16 & c4 multislot -> 1 single read of embed_q & unembed_out!)
struct MlaBatchedR3Params {
    uint32_t B;
    uint32_t start_pos;
    float rope_base;
};

kernel void mla_q_embed_nax_m16(
    device bfloat* q_full          [[buffer(0)]],
    device bfloat* embed_q         [[buffer(1)]],
    device bfloat* q_abs           [[buffer(2)]],
    constant MlaBatchedR3Params& p [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid.x * 64u, m0 = tgid.y * 16u, h = tgid.z;
    if (m0 >= p.B || n0 >= 512u || h >= 64u) return;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_full + (uint64_t)h * 256u, dextents<int32_t, 2>(64 * 256, (int32_t)p.B));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(embed_q + (uint64_t)h * 512u * 192u, dextents<int32_t, 2>(192, 512));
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
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.B && col < 512u) q_abs[((uint64_t)row * 64u + h) * 512u + col] = (bfloat)cT[i];
        }
    }
}

kernel void mla_unembed_nax_m16(
    device bfloat* o_abs           [[buffer(0)]],
    device bfloat* unembed_w       [[buffer(1)]],
    device bfloat* out             [[buffer(2)]],
    constant MlaBatchedR3Params& p [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid.x * 64u, m0 = tgid.y * 16u, h = tgid.z;
    if (m0 >= p.B || n0 >= 256u || h >= 64u) return;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(o_abs + (uint64_t)h * 512u, dextents<int32_t, 2>(64 * 512, (int32_t)p.B));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(unembed_w + (uint64_t)h * 256u * 512u, dextents<int32_t, 2>(512, 256));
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
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.B && col < 256u) out[((uint64_t)row * 64u + h) * 256u + col] = (bfloat)cT[i];
        }
    }
}

// ============================================================================
// 6. Block-Shared 8-SG DSpark HCA SDPA + Block-Shared 8-SG Main HCA & MLA SDPA
//    8 SGs = 8 heads share ONE cooperative KV load in 8 KB TG memory (8x less KV DRAM!)
//    Zero cross-SG reduction + native 1-cycle fast::exp2!
// ============================================================================

struct DSparkSharedAttnParams {
    uint32_t L;
    uint32_t ctx_len;
    uint32_t window_size;
    float scale;
    float rope_base;
};

// Grid = (8, L), TG = (256 = 8 SGs -> 8 heads share ONE KV tile load!)
kernel void dspark_hca_sdpa_shared(
    device const bfloat* Q         [[buffer(0)]], // [L, 64, 512]
    device const bfloat* ctx_kv    [[buffer(1)]], // [max_ctx, 512]
    device const bfloat* blk_kv    [[buffer(2)]], // [L, 512]
    device const float* attn_sink  [[buffer(3)]], // [64]
    device bfloat* out             [[buffer(4)]], // [L, 64, 512]
    constant DSparkSharedAttnParams& p [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x * 8u + sg;
    uint b = tgid.y;
    if (h >= 64u || b >= p.L) return;
    uint pos = p.ctx_len + b;

    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = Q + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp);
    ulong2 qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2;
    float4 q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2;
    float4 q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    uint ctx_start = (p.window_size > 0u && p.ctx_len > p.window_size) ? (p.ctx_len - p.window_size) : 0u;
    uint n_ctx = p.ctx_len - ctx_start;
    uint total_kv = n_ctx + p.L;

    float m = attn_sink[h] * LOG2E;
    float l = 1.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    threadgroup bfloat smKV[8][512]; // 8 KB: 8 SGs cooperatively load 8 KV rows!

    for (uint base = 0u; base < total_kv; base += 8u) {
        uint cnt = min(8u, total_kv - base);
        if (sg < cnt) {
            uint idx = base + sg;
            device const bfloat* src = (idx < n_ctx)
                ? (ctx_kv + (uint64_t)(ctx_start + idx) * 512u + lane * 16u)
                : (blk_kv + (uint64_t)(idx - n_ctx) * 512u + lane * 16u);
            *(threadgroup ulong2*)(&smKV[sg][lane * 16u])      = *(device const ulong2*)(src);
            *(threadgroup ulong2*)(&smKV[sg][lane * 16u + 8u]) = *(device const ulong2*)(src + 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < cnt; ++j) {
            ulong2 ku0 = *(threadgroup const ulong2*)(&smKV[j][lane * 16u]);
            ulong2 ku1 = *(threadgroup const ulong2*)(&smKV[j][lane * 16u + 8u]);
            float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
            float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
            float nm = max(m, score);
            float alpha = fast::exp2(m - nm);
            float beta  = fast::exp2(score - nm);
            l = l * alpha + beta;
            m = nm;
            o0 = fma(o0, alpha, k0 * beta);
            o1 = fma(o1, alpha, k1 * beta);
            o2 = fma(o2, alpha, k2 * beta);
            o3 = fma(o3, alpha, k3 * beta);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / l;
    float4 r0 = float4(bfloat4(o0 * inv_l)), r1 = float4(bfloat4(o1 * inv_l));
    float4 r2 = float4(bfloat4(o2 * inv_l)), r3 = float4(bfloat4(o3 * inv_l));

    uint d_base = lane * 16u;
    if (d_base >= 448u) {
        uint p0 = (d_base - 448u) >> 1;
        r0 = float4(apply_hca_invrope_f2(r0.xy, p0 + 0u, (float)pos, p.rope_base),
                    apply_hca_invrope_f2(r0.zw, p0 + 1u, (float)pos, p.rope_base));
        r1 = float4(apply_hca_invrope_f2(r1.xy, p0 + 2u, (float)pos, p.rope_base),
                    apply_hca_invrope_f2(r1.zw, p0 + 3u, (float)pos, p.rope_base));
        r2 = float4(apply_hca_invrope_f2(r2.xy, p0 + 4u, (float)pos, p.rope_base),
                    apply_hca_invrope_f2(r2.zw, p0 + 5u, (float)pos, p.rope_base));
        r3 = float4(apply_hca_invrope_f2(r3.xy, p0 + 6u, (float)pos, p.rope_base),
                    apply_hca_invrope_f2(r3.zw, p0 + 7u, (float)pos, p.rope_base));
    }

    device bfloat* op = out + ((uint64_t)b * 64u + h) * 512u + d_base;
    *(device bfloat4*)(op +  0u) = bfloat4(r0);
    *(device bfloat4*)(op +  4u) = bfloat4(r1);
    *(device bfloat4*)(op +  8u) = bfloat4(r2);
    *(device bfloat4*)(op + 12u) = bfloat4(r3);
}

// Block-Shared 8-SG Main HCA SDPA for B=2..15 (8x fewer KV DRAM loads, fast::exp2, exact attn_sink + invRoPE!)
// Grid = (8, B), TG = (256)
kernel void hca_sdpa_shared(
    device const bfloat* Q         [[buffer(0)]],
    device const bfloat* local_kv  [[buffer(1)]],
    device const bfloat* pooled_kv [[buffer(2)]],
    device const float* attn_sink  [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant HcaFlashR3Params& p   [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x * 8u + sg;
    uint b = tgid.y;
    if (h >= 64u || b >= p.B) return;
    uint pos = p.start_pos + b;

    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = Q + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp);
    ulong2 qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2;
    float4 q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2;
    float4 q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    uint loc_start = (pos + 1u > p.window_size) ? (pos + 1u - p.window_size) : 0u;
    uint loc_len = pos + 1u - loc_start;
    uint pool_len = (pos + 1u) / p.compress_ratio;
    uint total_kv = loc_len + pool_len;

    float m = attn_sink[h] * LOG2E;
    float l = 1.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    threadgroup bfloat smKV[8][512];

    for (uint base = 0u; base < total_kv; base += 8u) {
        uint cnt = min(8u, total_kv - base);
        if (sg < cnt) {
            uint idx = base + sg;
            device const bfloat* src = (idx < loc_len)
                ? (local_kv + (uint64_t)(loc_start + idx) * 512u + lane * 16u)
                : (pooled_kv + (uint64_t)(idx - loc_len) * 512u + lane * 16u);
            *(threadgroup ulong2*)(&smKV[sg][lane * 16u])      = *(device const ulong2*)(src);
            *(threadgroup ulong2*)(&smKV[sg][lane * 16u + 8u]) = *(device const ulong2*)(src + 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < cnt; ++j) {
            ulong2 ku0 = *(threadgroup const ulong2*)(&smKV[j][lane * 16u]);
            ulong2 ku1 = *(threadgroup const ulong2*)(&smKV[j][lane * 16u + 8u]);
            float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
            float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
            float nm = max(m, score);
            float alpha = fast::exp2(m - nm);
            float beta  = fast::exp2(score - nm);
            l = l * alpha + beta;
            m = nm;
            o0 = fma(o0, alpha, k0 * beta);
            o1 = fma(o1, alpha, k1 * beta);
            o2 = fma(o2, alpha, k2 * beta);
            o3 = fma(o3, alpha, k3 * beta);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / l;
    float4 r0 = float4(bfloat4(o0 * inv_l)), r1 = float4(bfloat4(o1 * inv_l));
    float4 r2 = float4(bfloat4(o2 * inv_l)), r3 = float4(bfloat4(o3 * inv_l));

    uint d_base = lane * 16u;
    if (d_base >= 448u) {
        uint p0 = (d_base - 448u) >> 1;
        r0 = float4(apply_hca_invrope_f2(r0.xy, p0 + 0u, (float)pos, p.rope_base),
                    apply_hca_invrope_f2(r0.zw, p0 + 1u, (float)pos, p.rope_base));
        r1 = float4(apply_hca_invrope_f2(r1.xy, p0 + 2u, (float)pos, p.rope_base),
                    apply_hca_invrope_f2(r1.zw, p0 + 3u, (float)pos, p.rope_base));
        r2 = float4(apply_hca_invrope_f2(r2.xy, p0 + 4u, (float)pos, p.rope_base),
                    apply_hca_invrope_f2(r2.zw, p0 + 5u, (float)pos, p.rope_base));
        r3 = float4(apply_hca_invrope_f2(r3.xy, p0 + 6u, (float)pos, p.rope_base),
                    apply_hca_invrope_f2(r3.zw, p0 + 7u, (float)pos, p.rope_base));
    }

    device bfloat* op = out + ((uint64_t)b * 64u + h) * 512u + d_base;
    *(device bfloat4*)(op +  0u) = bfloat4(r0);
    *(device bfloat4*)(op +  4u) = bfloat4(r1);
    *(device bfloat4*)(op +  8u) = bfloat4(r2);
    *(device bfloat4*)(op + 12u) = bfloat4(r3);
}

// Block-Shared 8-SG MLA Direct SDPA for B=2..15 (8x fewer KV DRAM loads, fast::exp2!)
// Grid = (8, B), TG = (256)
kernel void mla_sdpa_direct_r3(
    device const bfloat* q_abs     [[buffer(0)]],
    device const bfloat* q_pe      [[buffer(1)]],
    device const bfloat* kv_cache  [[buffer(2)]],
    device const bfloat* kpe_cache [[buffer(3)]],
    device const float* attn_sink  [[buffer(4)]],
    device const int32_t* sel_idx  [[buffer(5)]],
    device bfloat* o_abs           [[buffer(6)]],
    constant MlaFlashR3Params& p   [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x * 8u + sg;
    uint b = tgid.y;
    if (h >= 64u || b >= p.B) return;
    uint pos = p.start_pos + b;

    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = q_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp);
    ulong2 qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2;
    float4 q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2;
    float4 q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;
    float2 qpe = float2(*(device const bfloat2*)(q_pe + ((uint64_t)b * 64u + h) * 64u + lane * 2u)) * sc2;

    uint total_kv = (p.sparse_len > 0u) ? p.sparse_len : (pos + 1u);
    device const int32_t* s_row = (p.sparse_len > 0u) ? (sel_idx + (uint64_t)b * p.sparse_len) : nullptr;

    float m = attn_sink[h] * LOG2E;
    float l = 1.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    threadgroup bfloat smKV[8][512];
    threadgroup bfloat smPE[8][64];
    threadgroup uchar  smOk[8];

    for (uint base = 0u; base < total_kv; base += 8u) {
        uint cnt = min(8u, total_kv - base);
        if (sg < cnt) {
            uint idx = base + sg;
            int32_t t = (p.sparse_len > 0u) ? s_row[idx] : (int32_t)idx;
            bool ok = (t >= 0 && (uint)t <= pos);
            if (lane == 0u) smOk[sg] = ok ? 1u : 0u;
            uint ut = ok ? (uint)t : 0u;
            device const bfloat* src = kv_cache + (uint64_t)ut * 512u + lane * 16u;
            *(threadgroup ulong2*)(&smKV[sg][lane * 16u])      = *(device const ulong2*)(src);
            *(threadgroup ulong2*)(&smKV[sg][lane * 16u + 8u]) = *(device const ulong2*)(src + 8u);
            *(threadgroup bfloat2*)(&smPE[sg][lane * 2u])      = *(device const bfloat2*)(kpe_cache + (uint64_t)ut * 64u + lane * 2u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < cnt; ++j) {
            if (!smOk[j]) continue;
            ulong2 ku0 = *(threadgroup const ulong2*)(&smKV[j][lane * 16u]);
            ulong2 ku1 = *(threadgroup const ulong2*)(&smKV[j][lane * 16u + 8u]);
            float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
            float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
            float2 kpe = float2(*(threadgroup const bfloat2*)(&smPE[j][lane * 2u]));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3) + dot(qpe, kpe));
            float nm = max(m, score);
            float alpha = fast::exp2(m - nm);
            float beta  = fast::exp2(score - nm);
            l = l * alpha + beta;
            m = nm;
            o0 = fma(o0, alpha, k0 * beta);
            o1 = fma(o1, alpha, k1 * beta);
            o2 = fma(o2, alpha, k2 * beta);
            o3 = fma(o3, alpha, k3 * beta);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / l;
    device bfloat* op = o_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    *(device bfloat4*)(op +  0u) = bfloat4(o0 * inv_l);
    *(device bfloat4*)(op +  4u) = bfloat4(o1 * inv_l);
    *(device bfloat4*)(op +  8u) = bfloat4(o2 * inv_l);
    *(device bfloat4*)(op + 12u) = bfloat4(o3 * inv_l);
}

// Dedicated B=1 UltraFusion-striped L0-LUT FP8 GEMV (4 rows/sg = 8 rows/TG, Grid = ceil(N/8), TG = 64)
kernel void gemv_fp8_b1_r3(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const float* S    [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device bfloat* Y         [[buffer(4)]],
    constant Fp8R3Params& p  [[buffer(5)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);

    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    device const float* s_row = S + (uint64_t)(r0 >> 7) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;
    device const uchar* w1 = W + (uint64_t)r1 * p.K;
    device const uchar* w2 = W + (uint64_t)r2 * p.K;
    device const uchar* w3 = W + (uint64_t)r3 * p.K;

    uint x_off = (p.groups > 1u) ? ((r0 / (p.N / p.groups)) * p.K) : 0u;
    device const bfloat* xb = X + x_off;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        float sc = s_row[(kb >> 7) + sub_blk];
        ulong2 xu0 = *(device const ulong2*)(xb + col);
        ulong2 xu1 = *(device const ulong2*)(xb + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
        float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));

        uint4 vw0 = *(device const uint4*)(w0 + col);
        uint4 vw1 = *(device const uint4*)(w1 + col);
        uint4 vw2 = *(device const uint4*)(w2 + col);
        uint4 vw3 = *(device const uint4*)(w3 + col);

        a0 = fma(dot(fp8_lut4(vw0.x), x0) + dot(fp8_lut4(vw0.y), x1) + dot(fp8_lut4(vw0.z), x2) + dot(fp8_lut4(vw0.w), x3), sc, a0);
        a1 = fma(dot(fp8_lut4(vw1.x), x0) + dot(fp8_lut4(vw1.y), x1) + dot(fp8_lut4(vw1.z), x2) + dot(fp8_lut4(vw1.w), x3), sc, a1);
        a2 = fma(dot(fp8_lut4(vw2.x), x0) + dot(fp8_lut4(vw2.y), x1) + dot(fp8_lut4(vw2.z), x2) + dot(fp8_lut4(vw2.w), x3), sc, a2);
        a3 = fma(dot(fp8_lut4(vw3.x), x0) + dot(fp8_lut4(vw3.y), x1) + dot(fp8_lut4(vw3.z), x2) + dot(fp8_lut4(vw3.w), x3), sc, a3);
    }

    float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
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

// Fast 1-cycle exp2 HCA SDPA (Grid = (64, B), TG = 128 = 4 SGs -> 448 TGs at B=7!)
kernel void hca_sdpa_fast_r3(
    device const bfloat* Q         [[buffer(0)]],
    device const bfloat* local_kv  [[buffer(1)]],
    device const bfloat* pooled_kv [[buffer(2)]],
    device const float* attn_sink  [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant HcaFlashR3Params& p   [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = Q + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    uint loc_start = (pos + 1u > p.window_size) ? (pos + 1u - p.window_size) : 0u;
    uint loc_len = pos + 1u - loc_start;
    uint pool_len = (pos + 1u) / p.compress_ratio;
    uint total_kv = loc_len + pool_len;

    float m = (sg == 0u) ? (attn_sink[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        device const bfloat* kvp = (idx < loc_len)
            ? (local_kv + (uint64_t)(loc_start + idx) * 512u + lane * 16u)
            : (pooled_kv + (uint64_t)(idx - loc_len) * 512u + lane * 16u);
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
            r0 = float4(apply_hca_invrope_f2(r0.xy, p0 + 0u, (float)pos, p.rope_base),
                        apply_hca_invrope_f2(r0.zw, p0 + 1u, (float)pos, p.rope_base));
            r1 = float4(apply_hca_invrope_f2(r1.xy, p0 + 2u, (float)pos, p.rope_base),
                        apply_hca_invrope_f2(r1.zw, p0 + 3u, (float)pos, p.rope_base));
            r2 = float4(apply_hca_invrope_f2(r2.xy, p0 + 4u, (float)pos, p.rope_base),
                        apply_hca_invrope_f2(r2.zw, p0 + 5u, (float)pos, p.rope_base));
            r3 = float4(apply_hca_invrope_f2(r3.xy, p0 + 6u, (float)pos, p.rope_base),
                        apply_hca_invrope_f2(r3.zw, p0 + 7u, (float)pos, p.rope_base));
        }
        device bfloat* op = out + ((uint64_t)b * 64u + h) * 512u + d_base;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}

// Fast 1-cycle exp2 DSpark HCA SDPA (Grid = (64, L), TG = 128)
kernel void dspark_hca_sdpa_fast_r3(
    device const bfloat* Q         [[buffer(0)]],
    device const bfloat* ctx_kv    [[buffer(1)]],
    device const bfloat* blk_kv    [[buffer(2)]],
    device const float* attn_sink  [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant DSparkSharedAttnParams& p [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.L) return;
    uint pos = p.ctx_len + b;
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = Q + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    uint ctx_start = (p.window_size > 0u && p.ctx_len > p.window_size) ? (p.ctx_len - p.window_size) : 0u;
    uint n_ctx = p.ctx_len - ctx_start;
    uint total_kv = n_ctx + p.L;

    float m = (sg == 0u) ? (attn_sink[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        device const bfloat* kvp = (idx < n_ctx)
            ? (ctx_kv + (uint64_t)(ctx_start + idx) * 512u + lane * 16u)
            : (blk_kv + (uint64_t)(idx - n_ctx) * 512u + lane * 16u);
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
            r0 = float4(apply_hca_invrope_f2(r0.xy, p0 + 0u, (float)pos, p.rope_base),
                        apply_hca_invrope_f2(r0.zw, p0 + 1u, (float)pos, p.rope_base));
            r1 = float4(apply_hca_invrope_f2(r1.xy, p0 + 2u, (float)pos, p.rope_base),
                        apply_hca_invrope_f2(r1.zw, p0 + 3u, (float)pos, p.rope_base));
            r2 = float4(apply_hca_invrope_f2(r2.xy, p0 + 4u, (float)pos, p.rope_base),
                        apply_hca_invrope_f2(r2.zw, p0 + 5u, (float)pos, p.rope_base));
            r3 = float4(apply_hca_invrope_f2(r3.xy, p0 + 6u, (float)pos, p.rope_base),
                        apply_hca_invrope_f2(r3.zw, p0 + 7u, (float)pos, p.rope_base));
        }
        device bfloat* op = out + ((uint64_t)b * 64u + h) * 512u + d_base;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}

// Fast 1-cycle exp2 MLA SDPA (Grid = (64, B), TG = 128)
kernel void mla_sdpa_fast_r3(
    device const bfloat* q_abs     [[buffer(0)]],
    device const bfloat* q_pe      [[buffer(1)]],
    device const bfloat* kv_cache  [[buffer(2)]],
    device const bfloat* kpe_cache [[buffer(3)]],
    device const float* attn_sink  [[buffer(4)]],
    device const int32_t* sel_idx  [[buffer(5)]],
    device bfloat* o_abs           [[buffer(6)]],
    constant MlaFlashR3Params& p   [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = q_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;
    float2 qpe = float2(*(device const bfloat2*)(q_pe + ((uint64_t)b * 64u + h) * 64u + lane * 2u)) * sc2;

    uint total_kv = (p.sparse_len > 0u) ? p.sparse_len : (pos + 1u);
    device const int32_t* s_row = (p.sparse_len > 0u) ? (sel_idx + (uint64_t)b * p.sparse_len) : nullptr;

    float m = (sg == 0u) ? (attn_sink[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        int32_t t = (p.sparse_len > 0u) ? s_row[idx] : (int32_t)idx;
        if (t < 0 || (uint)t > pos) continue;
        device const bfloat* kvp = kv_cache + (uint64_t)t * 512u + lane * 16u;
        ulong2 ku0 = *(device const ulong2*)(kvp), ku1 = *(device const ulong2*)(kvp + 8u);
        float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
        float2 kpe = float2(*(device const bfloat2*)(kpe_cache + (uint64_t)t * 64u + lane * 2u));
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

        device bfloat* op = o_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
        *(device bfloat4*)(op +  0u) = bfloat4((w0*sm_o[0][lane*4u+0u] + w1*sm_o[1][lane*4u+0u] + w2*sm_o[2][lane*4u+0u] + w3*sm_o[3][lane*4u+0u]) * inv_l);
        *(device bfloat4*)(op +  4u) = bfloat4((w0*sm_o[0][lane*4u+1u] + w1*sm_o[1][lane*4u+1u] + w2*sm_o[2][lane*4u+1u] + w3*sm_o[3][lane*4u+1u]) * inv_l);
        *(device bfloat4*)(op +  8u) = bfloat4((w0*sm_o[0][lane*4u+2u] + w1*sm_o[1][lane*4u+2u] + w2*sm_o[2][lane*4u+2u] + w3*sm_o[3][lane*4u+2u]) * inv_l);
        *(device bfloat4*)(op + 12u) = bfloat4((w0*sm_o[0][lane*4u+3u] + w1*sm_o[1][lane*4u+3u] + w2*sm_o[2][lane*4u+3u] + w3*sm_o[3][lane*4u+3u]) * inv_l);
    }
}

// ============================================================================
// 7. Batch 2a Prefill Super-Kernels:
//    - Zero-Spill Single-Pass Stacked Gate+Up BM=32, BN=64, BK=64 MXFP4 NAX (pipelined 16KB smW!)
//    - 8-Token L1-Shared NAX DSA Indexer Scoring (8x fewer k_cache DRAM reads!)
// ============================================================================

struct MoeBucket32R3Params {
    uint32_t total_slots;
    uint32_t num_experts;
    uint32_t tile_m; // 32
};

kernel void moe_build_buckets_32_r3(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]],
    device uint32_t* sorted_slots   [[buffer(2)]],
    device uint2* work_tiles        [[buffer(3)]],
    device uint32_t* indirect_args  [[buffer(4)]], // [3] -> (n_tiles * 32, 1, 1) for BN=64!
    constant MoeBucket32R3Params& p [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < 512u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_tiles = 0u;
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
        indirect_args[0] = n_tiles * 32u; indirect_args[1] = 1u; indirect_args[2] = 1u;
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

// Single-Pass Pipelined BM=32, BN=64, BK=64 Stacked Gate+Up+SiTU MXFP4 NAX!
// 16 floats/thread for cG + 16 floats/thread for cU = 32 accs (ZERO SPILL!), 16 KB pipelined smW[2][64*64],
// reads x_gath HALF as often as BN=32, eliminates entire gate_sorted DRAM roundtrip!
kernel void moe_mxfp4_nax_gu_situ_bm32_bn64(
    device bfloat* x_gath          [[buffer(0)]],
    device const uint32_t* offsets [[buffer(1)]],
    device const uint2* work_tiles [[buffer(2)]],
    device const uchar* w1         [[buffer(3)]],
    device const uchar* s1         [[buffer(4)]],
    device const uchar* w3         [[buffer(5)]],
    device const uchar* s3         [[buffer(6)]],
    device bfloat* mid_sorted      [[buffer(7)]],
    constant MoeR3Params& p        [[buffer(8)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint num_tgs                   [[threadgroups_per_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u; // 2048 / 64 = 32
    uint2 tile = work_tiles[m_tile];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(32u, end - base);
    uint n0 = n_tile * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[2][64 * 64]; // 16 KB: buf 0 = Gate, buf 1 = Up -> 100% pipelined!

    uint r_loc = tid >> 1;
    uint g_loc = tid & 1u;
    uint g_row = min(n0 + r_loc, p.N - 1u);
    uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    uint64_t exp_row = (uint64_t)e * p.N + g_row;

    device const uchar* wp1 = w1 + exp_row * kb_stride;
    device const uchar* sp1 = s1 + exp_row * kg_stride;
    device const uchar* wp3 = w3 + exp_row * kb_stride;
    device const uchar* sp3 = s3 + exp_row * kg_stride;

    auto stage_w = [&](device const uchar* wp, device const uchar* sp, uint kb, uint buf) {
        uint off = (kb >> 1) + (g_loc << 4);
        uint g   = (kb >> 5) + g_loc;
        uint4 v  = *(device const uint4*)(wp + off);
        float sc = ue8m0_to_float(sp[g]);
        threadgroup bfloat4* d = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + (g_loc << 5)]);
        uchar4 b0 = as_type<uchar4>(v.x), b1 = as_type<uchar4>(v.y), b2 = as_type<uchar4>(v.z), b3 = as_type<uchar4>(v.w);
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
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        x_gath + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt)
    );
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 64>());

    auto mA0 = tA.slice(0, 0);
    auto cG = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    auto cU = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    stage_w(wp1, sp1, 0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        stage_w(wp3, sp3, kb, 1u);
        auto mA = tA.slice((int32_t)kb, 0);
        op.run(mA, tB0, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kb + 64u < p.K) stage_w(wp1, sp1, kb + 64u, 0u);
        op.run(mA, tB1, cU);
        if (kb + 64u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < cnt && col < p.N) {
                float og = (float)(bfloat)cG[i];
                float ou = (float)(bfloat)cU[i];
                mid_sorted[(uint64_t)(base + row) * p.N + col] = (bfloat)situ_f32(ou, og);
            }
        }
    }
}

// 8-Token L1-Shared NAX DSA Indexer Scoring: reads k_cache[t0..t0+63, 128] ONCE into L1 across 8 query tokens!
// Grid = (ceil(max_S / 64), ceil(B / 8)), TG = (128)
struct IndexerNaxV3Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t max_S;
    uint32_t window;
    float inv_sqrt_hd;
};

kernel void mla_indexer_score_nax_v3(
    device bfloat* q_idx           [[buffer(0)]], // [B, 64, 128]
    device bfloat* k_cache         [[buffer(1)]], // [max_ctx, 128]
    device const bfloat* weights   [[buffer(2)]], // [B, 64]
    device float* scores           [[buffer(3)]], // [B, max_S]
    constant IndexerNaxV3Params& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint t0 = tgid.x * 64u;
    if (t0 >= p.max_S) return;

    // Fast reject if ALL 8 tokens in this tile are strictly masked out
    uint max_pos = p.start_pos + b0 + nb - 1u;
    if (t0 + p.window > max_pos) {
        if (tid < 64u && (t0 + tid) < p.max_S) {
            for (uint j = 0u; j < nb; ++j) {
                scores[(uint64_t)(b0 + j) * p.max_S + t0 + tid] = -INFINITY;
            }
        }
        return;
    }

    threadgroup float sm_w[64];
    threadgroup float smS[64 * 64]; // 16 KB (reused across all 8 tokens!)

    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache, dextents<int32_t, 2>(128, (int32_t)p.max_S));
    auto mK = tK.slice(0, (int32_t)t0);

    for (uint j = 0u; j < nb; ++j) {
        uint b = b0 + j;
        uint pos = p.start_pos + b;
        if (t0 + p.window > pos) {
            if (tid < 64u && (t0 + tid) < p.max_S) {
                scores[(uint64_t)b * p.max_S + t0 + tid] = -INFINITY;
            }
            continue;
        }
        if (tid < 64u) sm_w[tid] = (float)weights[(uint64_t)b * 64u + tid] * p.inv_sqrt_hd;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* qb = q_idx + (uint64_t)b * 64u * 128u;
        auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qb, dextents<int32_t, 2>(128, 64));
        auto cT = op.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tQ, mK, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                smS[(uint)idx[0] * 64u + (uint)idx[1]] = max(cT[i], 0.0f) * sm_w[(uint)idx[1]];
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 8. Batch 2b: Zero-Extra-Pass Multi-Branch DSpark Tree (BR=2)
//    - 1-pass step-0 Top-2 Q8_0 Markov (top1 + top2 + exact p1, p2 in ONE SLC read!)
//    - Lossless T>0 2-Branch GPU Filter/Sample (a0 ~ q_0, b0 ~ q_0_alt, out_row_stride!)
//    - Tree-Aware HCA & MLA Verify Kernels (br1_off: physical S+b, logical S+1+(b-br1_off))
// ============================================================================

struct MarkovQ8Top2Params {
    uint32_t V;
    uint32_t step;         // 0
    uint32_t K_stride;
    uint32_t chain_stride; // 8
    uint32_t n_blocks;     // 256
    uint32_t write_logits; // 0
    uint32_t B_streams;    // 1
};

// Stage 1: Single-pass Q8_0 Markov Step 0 extracting BOTH (top1, top2) + exact sum_exp per block!
// Grid = (n_blocks, 1), TG = (256)
kernel void dspark_markov_q8_step0_top2_s1(
    device const float* base_logits  [[buffer(0)]],
    device const bfloat* markov_w1   [[buffer(1)]],
    device const char* mw2_q8_w      [[buffer(2)]],
    device const bfloat* mw2_q8_s    [[buffer(3)]],
    device const int32_t* tok_chain  [[buffer(4)]],
    device float* blk_v1             [[buffer(5)]],
    device int32_t* blk_i1           [[buffer(6)]],
    device float* blk_v2             [[buffer(7)]],
    device int32_t* blk_i2           [[buffer(8)]],
    device float* blk_l              [[buffer(9)]],
    constant MarkovQ8Top2Params& p   [[buffer(10)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint prev_tok = (uint)tok_chain[0];
    threadgroup float pe[256];
    pe[tid] = (float)markov_w1[(uint64_t)prev_tok * 256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane_g = lane & 7u;
    uint sub_r  = lane >> 3;
    uint r_off  = sg * 4u + sub_r;

    uint pbase = lane_g << 5;
    float4 p0 = *(threadgroup const float4*)(pe + pbase +  0u);
    float4 p1 = *(threadgroup const float4*)(pe + pbase +  4u);
    float4 p2 = *(threadgroup const float4*)(pe + pbase +  8u);
    float4 p3 = *(threadgroup const float4*)(pe + pbase + 12u);
    float4 p4 = *(threadgroup const float4*)(pe + pbase + 16u);
    float4 p5 = *(threadgroup const float4*)(pe + pbase + 20u);
    float4 p6 = *(threadgroup const float4*)(pe + pbase + 24u);
    float4 p7 = *(threadgroup const float4*)(pe + pbase + 28u);

    uint blk = stripe_tile_id(tgid, p.n_blocks);
    uint rows_per_blk = (p.V + p.n_blocks - 1u) / p.n_blocks;
    uint v_start = blk * rows_per_blk;
    uint v_end = min(p.V, v_start + rows_per_blk);

    float b1v = -INFINITY, b2v = -INFINITY;
    int32_t b1i = 0, b2i = 0;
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
            float val = base_logits[v] + d;
            if (val > b1v || (val == b1v && (int32_t)v < b1i)) {
                sum_l = (b1v == -INFINITY) ? 1.0f : (sum_l * fast::exp(b1v - val) + 1.0f);
                b2v = b1v; b2i = b1i;
                b1v = val; b1i = (int32_t)v;
            } else {
                sum_l += fast::exp(val - b1v);
                if (val > b2v || (val == b2v && (int32_t)v < b2i)) {
                    b2v = val; b2i = (int32_t)v;
                }
            }
        }
    }

    threadgroup float sv1[32], sv2[32], sl[32];
    threadgroup int32_t si1[32], si2[32];
    if (lane_g == 0u) {
        sv1[r_off] = b1v; si1[r_off] = b1i;
        sv2[r_off] = b2v; si2[r_off] = b2i;
        sl[r_off]  = sum_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v1 = sv1[lane], v2 = sv2[lane], lv = sl[lane];
        int32_t i1 = si1[lane], i2 = si2[lane];
        // Find global top1 across 32 rows
        float g1v = v1; int32_t g1i = i1;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(g1v, off);
            int32_t oi = simd_shuffle_xor(g1i, off);
            if (ov > g1v || (ov == g1v && oi < g1i)) { g1v = ov; g1i = oi; }
        }
        // Total shifted sum_exp
        float term = (v1 > -INFINITY) ? (lv * fast::exp(v1 - g1v)) : 0.0f;
        float tot_l = simd_sum(term);
        // Find global top2 (best candidate != g1i: if this lane held g1i, offer its v2, else offer its v1)
        float c2v = (i1 == g1i) ? v2 : v1;
        int32_t c2i = (i1 == g1i) ? i2 : i1;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(c2v, off);
            int32_t oi = simd_shuffle_xor(c2i, off);
            if (ov > c2v || (ov == c2v && oi < c2i)) { c2v = ov; c2i = oi; }
        }
        if (lane == 0u) {
            blk_v1[blk] = g1v; blk_i1[blk] = g1i;
            blk_v2[blk] = c2v; blk_i2[blk] = c2i;
            blk_l[blk]  = tot_l;
        }
    }
}

// Stage 2: Merge 256 blocks -> write tok_chain[0*8+1]=top1, tok_chain[1*8+1]=top2, q_conf[0]=p1, q_conf[8]=p2!
// Grid = (1), TG = (256)
kernel void dspark_markov_q8_step0_top2_s2(
    device const float* blk_v1       [[buffer(0)]],
    device const int32_t* blk_i1     [[buffer(1)]],
    device const float* blk_v2       [[buffer(2)]],
    device const int32_t* blk_i2     [[buffer(3)]],
    device const float* blk_l        [[buffer(4)]],
    device int32_t* tok_chain        [[buffer(5)]],
    device float* q_conf_out         [[buffer(6)]],
    device float* step_max_out       [[buffer(7)]],
    constant MarkovQ8Top2Params& p   [[buffer(8)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    float v1 = (tid < p.n_blocks) ? blk_v1[tid] : -INFINITY;
    int32_t i1 = (tid < p.n_blocks) ? blk_i1[tid] : 0;
    float v2 = (tid < p.n_blocks) ? blk_v2[tid] : -INFINITY;
    int32_t i2 = (tid < p.n_blocks) ? blk_i2[tid] : 0;
    float lv = (tid < p.n_blocks) ? blk_l[tid] : 0.0f;

    threadgroup float sv1[8], sv2[8], sl[8];
    threadgroup int32_t si1[8], si2[8];
    threadgroup float sm_g1v;
    threadgroup int32_t sm_g1i;

    // 1. Global top1
    float g1v = v1; int32_t g1i = i1;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(g1v, off);
        int32_t oi = simd_shuffle_xor(g1i, off);
        if (ov > g1v || (ov == g1v && oi < g1i)) { g1v = ov; g1i = oi; }
    }
    if (lane == 0u) { sv1[sg] = g1v; si1[sg] = g1i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        g1v = (lane < 8u) ? sv1[lane] : -INFINITY;
        g1i = (lane < 8u) ? si1[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(g1v, off);
            int32_t oi = simd_shuffle_xor(g1i, off);
            if (ov > g1v || (ov == g1v && oi < g1i)) { g1v = ov; g1i = oi; }
        }
        if (lane == 0u) { sm_g1v = g1v; sm_g1i = g1i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    g1v = sm_g1v; g1i = sm_g1i;

    // 2. Global sum_exp + Global top2 (!= g1i)
    float term = (v1 > -INFINITY) ? (lv * fast::exp(v1 - g1v)) : 0.0f;
    float sg_l = simd_sum(term);
    float c2v = (i1 == g1i) ? v2 : v1;
    int32_t c2i = (i1 == g1i) ? i2 : i1;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(c2v, off);
        int32_t oi = simd_shuffle_xor(c2i, off);
        if (ov > c2v || (ov == c2v && oi < c2i)) { c2v = ov; c2i = oi; }
    }
    if (lane == 0u) { sl[sg] = sg_l; sv2[sg] = c2v; si2[sg] = c2i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float tl = simd_sum((lane < 8u) ? sl[lane] : 0.0f);
        float g2v = (lane < 8u) ? sv2[lane] : -INFINITY;
        int32_t g2i = (lane < 8u) ? si2[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(g2v, off);
            int32_t oi = simd_shuffle_xor(g2i, off);
            if (ov > g2v || (ov == g2v && oi < g2i)) { g2v = ov; g2i = oi; }
        }
        if (lane == 0u) {
            float inv_l = 1.0f / max(tl, 1e-12f);
            tok_chain[1] = g1i;
            tok_chain[p.chain_stride + 0u] = tok_chain[0];
            tok_chain[p.chain_stride + 1u] = g2i;
            q_conf_out[0] = inv_l;
            q_conf_out[p.chain_stride] = (g2v > -INFINITY) ? (fast::exp(g2v - g1v) * inv_l) : 0.0f;
            step_max_out[0] = g1v;
        }
    }
}

// Extended GPU Filter/Sample Stage 2 for 2-Branch Lossless T>0 Tree:
// - Supports out_row_stride (8 for B_rows=2 parallel branches -> br0 at 0..7, br1 at 8..15!)
// - Supports do_sample == 2 (step 0): samples a0 ~ q_0 (u_rand[0]) AND b0 ~ q_0_alt (u_rand[8])!
struct GpuFilterTreeR3Params {
    uint32_t B_rows;
    uint32_t V;
    uint32_t out_row_off;
    uint32_t top_k;
    float temp;
    float top_p;
    uint32_t do_sample;      // 0: extract only, 1: sample 1/row, 2: step0 sample a0 + b0~q_0_alt
    uint32_t step;
    uint32_t chain_stride;   // 8
    uint32_t out_row_stride; // 1 for target verify, 8 for 2-branch draft
};

kernel void gpu_filter_cands_sample_stage2_r3(
    device const uint32_t* cand_cnt   [[buffer(0)]],
    device const int32_t* cand_id     [[buffer(1)]],
    device float* cand_val            [[buffer(2)]],
    device const float* row_max       [[buffer(3)]],
    device const float* u_rand        [[buffer(4)]], // [B_rows * chain_stride] (indexed by b * chain_stride + step)
    device int32_t* dist_cnt_out      [[buffer(5)]],
    device int32_t* dist_ids_out      [[buffer(6)]],
    device float* dist_probs_out      [[buffer(7)]],
    device int32_t* tok_chain         [[buffer(8)]],
    device float* q_conf_out          [[buffer(9)]],
    constant GpuFilterTreeR3Params& p [[buffer(10)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B_rows) return;
    uint out_r = p.out_row_off + b * p.out_row_stride;
    uint cnt = cand_cnt[b];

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
        float bv = -INFINITY; int32_t bi = 0; uint bp = 0u;
        for (uint i = tid; i < cnt; i += 256u) {
            float v = c_val[i]; int32_t id = c_id[i];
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
            if (lane == 0u) { sel_id[k] = bi; sel_val[k] = bv; c_val[bp] = -INFINITY; }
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
            probs[i] = pr; sum += pr;
        }
        float inv_s = 1.0f / max(sum, 1e-30f);
        for (uint i = 0u; i < k_keep; ++i) probs[i] *= inv_s;

        uint keep = k_keep;
        if (p.top_p > 0.0f && p.top_p < 1.0f && keep > 1u) {
            float cum = 0.0f;
            for (uint i = 0u; i < k_keep; ++i) {
                cum += probs[i]; keep = i + 1u;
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
        for (uint i = 0u; i < keep; ++i) { d_id[i] = sel_id[i]; d_pr[i] = probs[i]; }

        if (p.do_sample >= 1u) {
            float u = u_rand[(uint64_t)b * p.chain_stride + p.step];
            float cum = 0.0f;
            uint chosen_idx = keep - 1u;
            for (uint i = 0u; i < keep; ++i) {
                cum += probs[i];
                if (u < cum) { chosen_idx = i; break; }
            }
            int32_t chosen = sel_id[chosen_idx];
            float chosen_p = probs[chosen_idx];
            tok_chain[(uint64_t)b * p.chain_stride + p.step + 1u] = chosen;
            q_conf_out[(uint64_t)b * p.chain_stride + p.step] = chosen_p;

            if (p.do_sample == 2u && b == 0u) {
                // Sample Branch 1 root b0 ~ q_0_alt (q_0 conditioned on != a0) using u_rand[chain_stride]!
                tok_chain[p.chain_stride + 0u] = tok_chain[0];
                float rem = 1.0f - chosen_p;
                if (keep >= 2u && rem > 1e-6f) {
                    float u1 = u_rand[p.chain_stride];
                    float inv_rem = 1.0f / rem;
                    float cum1 = 0.0f;
                    uint alt_idx = (chosen_idx == 0u) ? 1u : 0u;
                    for (uint i = 0u; i < keep; ++i) {
                        if (i == chosen_idx) continue;
                        alt_idx = i;
                        cum1 += probs[i] * inv_rem;
                        if (u1 < cum1) break;
                    }
                    tok_chain[p.chain_stride + 1u] = sel_id[alt_idx];
                    q_conf_out[p.chain_stride + 0u] = probs[alt_idx];
                } else {
                    tok_chain[p.chain_stride + 1u] = chosen;
                    q_conf_out[p.chain_stride + 0u] = 0.0f;
                }
            }
        }
    }
}

// ---- Tree-Aware HCA & MLA Verify Kernels (br1_off > 0) ----
inline float2 apply_hca_rope_fwd_f2(float2 v, uint pair_idx, float pos, float base) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
    float theta = pos * inv_freq;
    float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
    return float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

struct HcaTreePrepParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t br1_off;
    float eps;
    float rope_base;
};

kernel void hca_q_norm_rope_tree_r3(
    device bfloat* Q              [[buffer(0)]],
    constant HcaTreePrepParams& p [[buffer(1)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint lpos = (p.br1_off > 0u && b >= p.br1_off) ? (p.start_pos + 1u + b - p.br1_off) : (p.start_pos + b);
    device bfloat* qp = Q + ((uint64_t)b * 64u + h) * 512u;
    uint i0 = tid * 2u;
    float v0 = (float)qp[i0], v1 = (float)qp[i0 + 1u];
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv);
    v1 = (float)(bfloat)(v1 * inv);
    if (i0 >= 448u) {
        float2 r = apply_hca_rope_fwd_f2(float2(v0, v1), (i0 - 448u) >> 1, (float)lpos, p.rope_base);
        v0 = r.x; v1 = r.y;
    }
    qp[i0] = (bfloat)v0; qp[i0 + 1u] = (bfloat)v1;
}

kernel void hca_kv_norm_rope_write_tree_r3(
    device const bfloat* kv_in    [[buffer(0)]],
    device const bfloat* kv_nw    [[buffer(1)]],
    device bfloat* local_kv_buf   [[buffer(2)]],
    constant HcaTreePrepParams& p [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint lpos = (p.br1_off > 0u && b >= p.br1_off) ? (p.start_pos + 1u + b - p.br1_off) : (p.start_pos + b);
    device const bfloat* xp = kv_in + (uint64_t)b * 512u;
    uint i0 = tid * 2u;
    float v0 = (float)xp[i0], v1 = (float)xp[i0 + 1u];
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 512.0f + p.eps);
    v0 = (float)(bfloat)(v0 * inv * (float)kv_nw[i0]);
    v1 = (float)(bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);
    if (i0 >= 448u) {
        float2 r = apply_hca_rope_fwd_f2(float2(v0, v1), (i0 - 448u) >> 1, (float)lpos, p.rope_base);
        v0 = r.x; v1 = r.y;
    }
    device bfloat* dst = local_kv_buf + (uint64_t)(p.start_pos + b) * 512u;
    dst[i0] = (bfloat)v0; dst[i0 + 1u] = (bfloat)v1;
}

struct HcaTreeAttnParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t window_size;
    uint32_t compress_ratio;
    uint32_t br1_off;
    float scale;
    float rope_base;
};

// Tree-Aware Fast exp2 HCA SDPA (Grid = (64, B), TG = (128))
kernel void hca_sdpa_tree_r3(
    device const bfloat* Q         [[buffer(0)]],
    device const bfloat* local_kv  [[buffer(1)]],
    device const bfloat* pooled_kv [[buffer(2)]],
    device const float* attn_sink  [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant HcaTreeAttnParams& p  [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    bool is_br1 = (p.br1_off > 0u && b >= p.br1_off);
    uint lpos = is_br1 ? (p.start_pos + 1u + b - p.br1_off) : (p.start_pos + b);
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = Q + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    uint loc_start = (lpos + 1u > p.window_size) ? (lpos + 1u - p.window_size) : 0u;
    uint loc_len   = lpos + 1u - loc_start;
    uint n_shared  = (p.start_pos + 1u > loc_start) ? (p.start_pos + 1u - loc_start) : 0u;
    uint pool_len  = (lpos + 1u) / p.compress_ratio;
    uint total_kv  = loc_len + pool_len;

    float m = (sg == 0u) ? (attn_sink[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        device const bfloat* kvp;
        if (idx < loc_len) {
            uint phys = (is_br1 && idx >= n_shared)
                ? (p.start_pos + p.br1_off + (idx - n_shared))
                : (loc_start + idx);
            kvp = local_kv + (uint64_t)phys * 512u + lane * 16u;
        } else {
            kvp = pooled_kv + (uint64_t)(idx - loc_len) * 512u + lane * 16u;
        }
        ulong2 u0 = *(device const ulong2*)(kvp), u1 = *(device const ulong2*)(kvp + 8u);
        float4 a = float4(as_type<bfloat4>(u0.x)), bb = float4(as_type<bfloat4>(u0.y));
        float4 c = float4(as_type<bfloat4>(u1.x)), d  = float4(as_type<bfloat4>(u1.y));
        float s = simd_sum(dot(q0, a) + dot(q1, bb) + dot(q2, c) + dot(q3, d));
        float nm = max(m, s);
        float alpha = (m == -INFINITY) ? 0.0f : fast::exp2(m - nm);
        float w = fast::exp2(s - nm);
        o0 = fma(o0, alpha, w * a); o1 = fma(o1, alpha, w * bb);
        o2 = fma(o2, alpha, w * c); o3 = fma(o3, alpha, w * d);
        l = l * alpha + w;
        m = nm;
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_o[4][32][4];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg][lane][0] = o0; sm_o[sg][lane][1] = o1; sm_o[sg][lane][2] = o2; sm_o[sg][lane][3] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : fast::exp2(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : fast::exp2(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : fast::exp2(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : fast::exp2(sm_m[3] - gm);
        float inv_l = 1.0f / (sm_l[0]*w0 + sm_l[1]*w1 + sm_l[2]*w2 + sm_l[3]*w3);
        float4 r0 = (sm_o[0][lane][0]*w0 + sm_o[1][lane][0]*w1 + sm_o[2][lane][0]*w2 + sm_o[3][lane][0]*w3) * inv_l;
        float4 r1 = (sm_o[0][lane][1]*w0 + sm_o[1][lane][1]*w1 + sm_o[2][lane][1]*w2 + sm_o[3][lane][1]*w3) * inv_l;
        float4 r2 = (sm_o[0][lane][2]*w0 + sm_o[1][lane][2]*w1 + sm_o[2][lane][2]*w2 + sm_o[3][lane][2]*w3) * inv_l;
        float4 r3 = (sm_o[0][lane][3]*w0 + sm_o[1][lane][3]*w1 + sm_o[2][lane][3]*w2 + sm_o[3][lane][3]*w3) * inv_l;
        uint d_base = lane * 16u;
        if (d_base >= 448u) {
            r0 = float4(bfloat4(r0)); r1 = float4(bfloat4(r1)); r2 = float4(bfloat4(r2)); r3 = float4(bfloat4(r3));
            uint p0 = (d_base - 448u) >> 1;
            r0 = float4(apply_hca_invrope_f2(r0.xy, p0 + 0u, (float)lpos, p.rope_base),
                        apply_hca_invrope_f2(r0.zw, p0 + 1u, (float)lpos, p.rope_base));
            r1 = float4(apply_hca_invrope_f2(r1.xy, p0 + 2u, (float)lpos, p.rope_base),
                        apply_hca_invrope_f2(r1.zw, p0 + 3u, (float)lpos, p.rope_base));
            r2 = float4(apply_hca_invrope_f2(r2.xy, p0 + 4u, (float)lpos, p.rope_base),
                        apply_hca_invrope_f2(r2.zw, p0 + 5u, (float)lpos, p.rope_base));
            r3 = float4(apply_hca_invrope_f2(r3.xy, p0 + 6u, (float)lpos, p.rope_base),
                        apply_hca_invrope_f2(r3.zw, p0 + 7u, (float)lpos, p.rope_base));
        }
        device bfloat* op = out + ((uint64_t)b * 64u + h) * 512u + d_base;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}

struct MlaTreePrepParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t br1_off;
    float eps;
    float rope_base;
};

kernel void mla_kv_norm_rope_write_tree_r3(
    device const bfloat* kv_full  [[buffer(0)]],
    device const bfloat* kv_nw    [[buffer(1)]],
    device bfloat* kv_cache       [[buffer(2)]],
    device bfloat* kpe_cache      [[buffer(3)]],
    constant MlaTreePrepParams& p [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint phys = p.start_pos + b;
    uint lpos = (p.br1_off > 0u && b >= p.br1_off) ? (p.start_pos + 1u + b - p.br1_off) : phys;
    device const bfloat* src = kv_full + (uint64_t)b * 576u;
    uint i0 = tid * 2u;
    float v0 = (float)src[i0], v1 = (float)src[i0 + 1u];
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 512.0f + p.eps);
    device bfloat* kvd = kv_cache + (uint64_t)phys * 512u;
    kvd[i0] = (bfloat)(v0 * inv * (float)kv_nw[i0]);
    kvd[i0 + 1u] = (bfloat)(v1 * inv * (float)kv_nw[i0 + 1u]);
    if (tid < 32u) {
        float x0 = (float)src[512u + tid * 2u], x1 = (float)src[512u + tid * 2u + 1u];
        float inv_freq = metal::precise::pow(p.rope_base, -2.0f * (float)tid / 64.0f);
        float theta = (float)lpos * inv_freq;
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        device bfloat* kped = kpe_cache + (uint64_t)phys * 64u;
        kped[tid * 2u]      = (bfloat)(x0 * c - x1 * s);
        kped[tid * 2u + 1u] = (bfloat)(x0 * s + x1 * c);
    }
}

kernel void mla_idx_k_norm_rope_write_tree_r3(
    device const bfloat* k_in     [[buffer(0)]],
    device const bfloat* ln_w     [[buffer(1)]],
    device const bfloat* ln_b     [[buffer(2)]],
    device bfloat* idx_k_cache    [[buffer(3)]],
    constant MlaTreePrepParams& p [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint phys = p.start_pos + b;
    uint lpos = (p.br1_off > 0u && b >= p.br1_off) ? (p.start_pos + 1u + b - p.br1_off) : phys;
    float x = (float)k_in[(uint64_t)b * 128u + tid];
    threadgroup float sbuf[4];
    float mean = block_sum<128>(x, sbuf, lane, sg) / 128.0f;
    float diff = x - mean;
    float var = block_sum<128>(diff * diff, sbuf, lane, sg) / 128.0f;
    float y = (float)(bfloat)(diff * rsqrt(var + p.eps) * (float)ln_w[tid] + (float)ln_b[tid]);
    threadgroup float buf[128];
    buf[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float x0 = buf[tid], x1 = buf[tid + 32u];
        float inv_freq = metal::precise::pow(p.rope_base, -2.0f * (float)tid / 64.0f);
        float theta = (float)lpos * inv_freq;
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        buf[tid] = x0 * c - x1 * s;
        buf[tid + 32u] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    idx_k_cache[(uint64_t)phys * 128u + tid] = (bfloat)buf[tid];
}

kernel void mla_q_pe_rope_tree_r3(
    device const bfloat* q_full   [[buffer(0)]],
    device bfloat* q_pe           [[buffer(1)]],
    constant MlaTreePrepParams& p [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint lpos = (p.br1_off > 0u && b >= p.br1_off) ? (p.start_pos + 1u + b - p.br1_off) : (p.start_pos + b);
    device const bfloat* qh = q_full + ((uint64_t)b * 64u + h) * 256u + 192u;
    float x0 = (float)qh[lane * 2u], x1 = (float)qh[lane * 2u + 1u];
    float inv_freq = metal::precise::pow(p.rope_base, -2.0f * (float)lane / 64.0f);
    float theta = (float)lpos * inv_freq;
    float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
    device bfloat* dst = q_pe + ((uint64_t)b * 64u + h) * 64u;
    dst[lane * 2u]      = (bfloat)(x0 * c - x1 * s);
    dst[lane * 2u + 1u] = (bfloat)(x0 * s + x1 * c);
}

struct MlaTreeAttnParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    uint32_t br1_off;
    float scale;
};

// Tree-Aware Fast exp2 MLA SDPA (dense mode, Grid = (64, B), TG = (128))
kernel void mla_sdpa_tree_r3(
    device const bfloat* q_abs     [[buffer(0)]],
    device const bfloat* q_pe      [[buffer(1)]],
    device const bfloat* kv_cache  [[buffer(2)]],
    device const bfloat* kpe_cache [[buffer(3)]],
    device const float* attn_sink  [[buffer(4)]],
    device const int32_t* sel_idx  [[buffer(5)]],
    device bfloat* o_abs           [[buffer(6)]],
    constant MlaTreeAttnParams& p  [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    bool is_br1 = (p.br1_off > 0u && b >= p.br1_off);
    uint lpos = is_br1 ? (p.start_pos + 1u + b - p.br1_off) : (p.start_pos + b);
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = q_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;
    float2 qpe = float2(*(device const bfloat2*)(q_pe + ((uint64_t)b * 64u + h) * 64u + lane * 2u)) * sc2;

    uint total_kv = lpos + 1u;

    float m = (sg == 0u) ? (attn_sink[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        uint phys = (is_br1 && idx > p.start_pos) ? (idx + p.br1_off - 1u) : idx;
        device const bfloat* kvp = kv_cache + (uint64_t)phys * 512u + lane * 16u;
        ulong2 u0 = *(device const ulong2*)(kvp), u1 = *(device const ulong2*)(kvp + 8u);
        float4 a = float4(as_type<bfloat4>(u0.x)), bb = float4(as_type<bfloat4>(u0.y));
        float4 c = float4(as_type<bfloat4>(u1.x)), d  = float4(as_type<bfloat4>(u1.y));
        float2 kpe = float2(*(device const bfloat2*)(kpe_cache + (uint64_t)phys * 64u + lane * 2u));
        float s = simd_sum(dot(q0, a) + dot(q1, bb) + dot(q2, c) + dot(q3, d) + dot(qpe, kpe));
        float nm = max(m, s);
        float alpha = (m == -INFINITY) ? 0.0f : fast::exp2(m - nm);
        float w = fast::exp2(s - nm);
        o0 = fma(o0, alpha, w * a); o1 = fma(o1, alpha, w * bb);
        o2 = fma(o2, alpha, w * c); o3 = fma(o3, alpha, w * d);
        l = l * alpha + w;
        m = nm;
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_o[4][32][4];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg][lane][0] = o0; sm_o[sg][lane][1] = o1; sm_o[sg][lane][2] = o2; sm_o[sg][lane][3] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : fast::exp2(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : fast::exp2(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : fast::exp2(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : fast::exp2(sm_m[3] - gm);
        float inv_l = 1.0f / (sm_l[0]*w0 + sm_l[1]*w1 + sm_l[2]*w2 + sm_l[3]*w3);
        float4 r0 = (sm_o[0][lane][0]*w0 + sm_o[1][lane][0]*w1 + sm_o[2][lane][0]*w2 + sm_o[3][lane][0]*w3) * inv_l;
        float4 r1 = (sm_o[0][lane][1]*w0 + sm_o[1][lane][1]*w1 + sm_o[2][lane][1]*w2 + sm_o[3][lane][1]*w3) * inv_l;
        float4 r2 = (sm_o[0][lane][2]*w0 + sm_o[1][lane][2]*w1 + sm_o[2][lane][2]*w2 + sm_o[3][lane][2]*w3) * inv_l;
        float4 r3 = (sm_o[0][lane][3]*w0 + sm_o[1][lane][3]*w1 + sm_o[2][lane][3]*w2 + sm_o[3][lane][3]*w3) * inv_l;
        device bfloat* op = o_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}
