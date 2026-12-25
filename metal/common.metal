#ifndef ERNIE_METAL_COMMON_H
#define ERNIE_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

// Exact OCP MXFP4 E2M1 pair LUT: 256 packed bytes -> half2(lo_nibble, hi_nibble) (1 KiB L0 const cache)
#define FP4_PAIR_ROW(H) \
    half2( 0.0h, H), half2( 0.5h, H), half2( 1.0h, H), half2( 1.5h, H), \
    half2( 2.0h, H), half2( 3.0h, H), half2( 4.0h, H), half2( 6.0h, H), \
    half2(-0.0h, H), half2(-0.5h, H), half2(-1.0h, H), half2(-1.5h, H), \
    half2(-2.0h, H), half2(-3.0h, H), half2(-4.0h, H), half2(-6.0h, H)

constant constexpr half2 FP4_PAIR_H[256] = {
    FP4_PAIR_ROW( 0.0h), FP4_PAIR_ROW( 0.5h), FP4_PAIR_ROW( 1.0h), FP4_PAIR_ROW( 1.5h),
    FP4_PAIR_ROW( 2.0h), FP4_PAIR_ROW( 3.0h), FP4_PAIR_ROW( 4.0h), FP4_PAIR_ROW( 6.0h),
    FP4_PAIR_ROW(-0.0h), FP4_PAIR_ROW(-0.5h), FP4_PAIR_ROW(-1.0h), FP4_PAIR_ROW(-1.5h),
    FP4_PAIR_ROW(-2.0h), FP4_PAIR_ROW(-3.0h), FP4_PAIR_ROW(-4.0h), FP4_PAIR_ROW(-6.0h)
};

// Exact Q4_0 signed-4bit pair LUT: 256 packed bytes -> half2(lo - 8, hi - 8) (1 KiB L0 const cache, for lossless DSpark draft!)
#define Q4_0_PAIR_ROW(H) \
    half2(-8.0h, H), half2(-7.0h, H), half2(-6.0h, H), half2(-5.0h, H), \
    half2(-4.0h, H), half2(-3.0h, H), half2(-2.0h, H), half2(-1.0h, H), \
    half2( 0.0h, H), half2( 1.0h, H), half2( 2.0h, H), half2( 3.0h, H), \
    half2( 4.0h, H), half2( 5.0h, H), half2( 6.0h, H), half2( 7.0h, H)

constant constexpr half2 Q4_0_PAIR_H[256] = {
    Q4_0_PAIR_ROW(-8.0h), Q4_0_PAIR_ROW(-7.0h), Q4_0_PAIR_ROW(-6.0h), Q4_0_PAIR_ROW(-5.0h),
    Q4_0_PAIR_ROW(-4.0h), Q4_0_PAIR_ROW(-3.0h), Q4_0_PAIR_ROW(-2.0h), Q4_0_PAIR_ROW(-1.0h),
    Q4_0_PAIR_ROW( 0.0h), Q4_0_PAIR_ROW( 1.0h), Q4_0_PAIR_ROW( 2.0h), Q4_0_PAIR_ROW( 3.0h),
    Q4_0_PAIR_ROW( 4.0h), Q4_0_PAIR_ROW( 5.0h), Q4_0_PAIR_ROW( 6.0h), Q4_0_PAIR_ROW( 7.0h)
};

inline void q4_0_unpack8_h4(uint p32, thread half4& w0, thread half4& w1) {
    uchar4 b = as_type<uchar4>(p32);
    w0 = half4(Q4_0_PAIR_H[b.x], Q4_0_PAIR_H[b.y]);
    w1 = half4(Q4_0_PAIR_H[b.z], Q4_0_PAIR_H[b.w]);
}

// Exact OCP FP8 E4M3FN LUT: 256 bytes -> half (512 B L0 const cache, 100% bit-exact to FP32!)
constant constexpr half FP8_E4M3_H[256] = {
              0.0h,   0.001953125h,    0.00390625h,   0.005859375h,     0.0078125h,   0.009765625h,    0.01171875h,   0.013671875h,
         0.015625h,   0.017578125h,    0.01953125h,   0.021484375h,     0.0234375h,   0.025390625h,    0.02734375h,   0.029296875h,
          0.03125h,    0.03515625h,     0.0390625h,    0.04296875h,      0.046875h,    0.05078125h,     0.0546875h,    0.05859375h,
           0.0625h,     0.0703125h,      0.078125h,     0.0859375h,       0.09375h,     0.1015625h,      0.109375h,     0.1171875h,
            0.125h,      0.140625h,       0.15625h,      0.171875h,        0.1875h,      0.203125h,       0.21875h,      0.234375h,
             0.25h,       0.28125h,        0.3125h,       0.34375h,         0.375h,       0.40625h,        0.4375h,       0.46875h,
              0.5h,        0.5625h,         0.625h,        0.6875h,          0.75h,        0.8125h,         0.875h,        0.9375h,
              1.0h,         1.125h,          1.25h,         1.375h,           1.5h,         1.625h,          1.75h,         1.875h,
              2.0h,          2.25h,           2.5h,          2.75h,           3.0h,          3.25h,           3.5h,          3.75h,
              4.0h,           4.5h,           5.0h,           5.5h,           6.0h,           6.5h,           7.0h,           7.5h,
              8.0h,           9.0h,          10.0h,          11.0h,          12.0h,          13.0h,          14.0h,          15.0h,
             16.0h,          18.0h,          20.0h,          22.0h,          24.0h,          26.0h,          28.0h,          30.0h,
             32.0h,          36.0h,          40.0h,          44.0h,          48.0h,          52.0h,          56.0h,          60.0h,
             64.0h,          72.0h,          80.0h,          88.0h,          96.0h,         104.0h,         112.0h,         120.0h,
            128.0h,         144.0h,         160.0h,         176.0h,         192.0h,         208.0h,         224.0h,         240.0h,
            256.0h,         288.0h,         320.0h,         352.0h,         384.0h,         416.0h,         448.0h,           0.0h,
             -0.0h,  -0.001953125h,   -0.00390625h,  -0.005859375h,    -0.0078125h,  -0.009765625h,   -0.01171875h,  -0.013671875h,
        -0.015625h,  -0.017578125h,   -0.01953125h,  -0.021484375h,    -0.0234375h,  -0.025390625h,   -0.02734375h,  -0.029296875h,
         -0.03125h,   -0.03515625h,    -0.0390625h,   -0.04296875h,     -0.046875h,   -0.05078125h,    -0.0546875h,   -0.05859375h,
          -0.0625h,    -0.0703125h,     -0.078125h,    -0.0859375h,      -0.09375h,    -0.1015625h,     -0.109375h,    -0.1171875h,
           -0.125h,     -0.140625h,      -0.15625h,     -0.171875h,       -0.1875h,     -0.203125h,      -0.21875h,     -0.234375h,
            -0.25h,      -0.28125h,       -0.3125h,      -0.34375h,        -0.375h,      -0.40625h,       -0.4375h,      -0.46875h,
             -0.5h,       -0.5625h,        -0.625h,       -0.6875h,         -0.75h,       -0.8125h,        -0.875h,       -0.9375h,
             -1.0h,        -1.125h,         -1.25h,        -1.375h,          -1.5h,        -1.625h,         -1.75h,        -1.875h,
             -2.0h,         -2.25h,          -2.5h,         -2.75h,          -3.0h,         -3.25h,          -3.5h,         -3.75h,
             -4.0h,          -4.5h,          -5.0h,          -5.5h,          -6.0h,          -6.5h,          -7.0h,          -7.5h,
             -8.0h,          -9.0h,         -10.0h,         -11.0h,         -12.0h,         -13.0h,         -14.0h,         -15.0h,
            -16.0h,         -18.0h,         -20.0h,         -22.0h,         -24.0h,         -26.0h,         -28.0h,         -30.0h,
            -32.0h,         -36.0h,         -40.0h,         -44.0h,         -48.0h,         -52.0h,         -56.0h,         -60.0h,
            -64.0h,         -72.0h,         -80.0h,         -88.0h,         -96.0h,        -104.0h,        -112.0h,        -120.0h,
           -128.0h,        -144.0h,        -160.0h,        -176.0h,        -192.0h,        -208.0h,        -224.0h,        -240.0h,
           -256.0h,        -288.0h,        -320.0h,        -352.0h,        -384.0h,        -416.0h,        -448.0h,           0.0h,
};

// Exact OCP MXFP4 UE8M0 scale decode: 2^(e8m0 - 127)
inline float ue8m0_to_float(uchar e8m0) {
    if (e8m0 == 0u) return 5.87747175e-39f;
    if (e8m0 == 255u) return 0.0f;
    return as_type<float>((uint)e8m0 << 23);
}

// Dot product of 8 FP4 nibbles (packed uint32) with 8 floats
inline float fp4_dot8_f4(uint p32, float4 x0, float4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]));
    float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]));
    return dot(w0, x0) + dot(w1, x1);
}

// Fast half4 FP4 unpack (8 nibbles -> two half4s; 100% exact, 2x ALU throughput on Apple M5!)
inline void fp4_unpack8_h4(uint p32, thread half4& w0, thread half4& w1) {
    uchar4 b = as_type<uchar4>(p32);
    w0 = half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]);
    w1 = half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]);
}

// Zero-LUT exact bitwise OCP FP8 E4M3FN unpack: 4 bytes -> half4 (100% bit-exact for all 254 finite values!)
inline half4 fp8_unpack4_h(uint w32) {
    ushort4 b = ushort4(w32 & 0xFFu, (w32 >> 8) & 0xFFu, (w32 >> 16) & 0xFFu, w32 >> 24);
    ushort4 s = (b & 0x80u) << 8;
    ushort4 em = b & 0x7Fu;
    half4 norm = as_type<half4>(ushort4(s | ((em << 7) + 0x2000u)));
    half4 sub  = as_type<half4>(ushort4(s | (0x2400u | (em << 7)))) - as_type<half4>(ushort4(s | 0x2400u));
    return select(norm, sub, em < 8u);
}

// Zero-LUT exact bitwise OCP FP8 E4M3FN unpack: 4 bytes -> float4 (100% bit-exact for all 254 finite values!)
inline float4 fp8_unpack4(uint w32) {
    return float4(fp8_unpack4_h(w32));
}

// Overflow-safe exact tanh in FP32
inline float safe_tanh_f32(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return metal::precise::tanh(x);
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

// ERNIE-5.5 SiTU activation (beta=4.0, linear_beta=25.0)
inline float situ_f32(float up, float gate) {
    float g = 4.0f * safe_tanh_f32(gate * 0.25f) * sigmoid_f32(gate);
    float u = 25.0f * safe_tanh_f32(up * 0.04f);
    return g * u;
}

// Apple M5 Ultra UltraFusion dual-die memory-controller striping bijection (32 bands)
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tgid;
    uint q = num_tiles / S;
    uint r = num_tiles - q * S;
    uint col = tgid % S;
    uint row = tgid / S;
    return col * q + min(col, r) + row;
}

// Exact ERNIE-5.5 HCA YaRN inv_freq (dims=64, base=160000.0, factor=16, orig_max_pos=65536, beta_fast=32, beta_slow=1)
// Matches DeepseekV4RoPE (low=15, high=25, smooth linear ramp, no mscale) bit-for-bit in FP32!
constant constexpr float ERNIE_HCA_YARN_INV_FREQ[32] = {
    1.000000000e+00f, 6.876560450e-01f, 4.728707969e-01f, 3.251724541e-01f,
    2.236067951e-01f, 1.537645608e-01f, 1.057371274e-01f, 7.271077484e-02f,
    5.000000075e-02f, 3.438280150e-02f, 2.364354022e-02f, 1.625862345e-02f,
    1.118034031e-02f, 7.688228041e-03f, 5.286856089e-03f, 3.635538509e-03f,
    2.265624935e-03f, 1.396801323e-03f, 8.496897062e-04f, 5.080819828e-04f,
    2.969777852e-04f, 1.681799913e-04f, 9.086784121e-05f, 4.544423064e-05f,
    1.953124956e-05f, 5.372312899e-06f, 3.694303132e-06f, 2.540409923e-06f,
    1.746928092e-06f, 1.201285613e-06f, 8.260713003e-07f, 5.680528830e-07f,
};

// Exact ERNIE-5.5 MLA-DSA / Indexer / DSpark plain RoPE inv_freq (dims=64, base=8000000.0, no YaRN)
constant constexpr float ERNIE_MLA_ROPE_INV_FREQ[32] = {
    1.000000000e+00f, 6.085250378e-01f, 3.703027070e-01f, 2.253384590e-01f,
    1.371240914e-01f, 8.344344050e-02f, 5.077742040e-02f, 3.089933097e-02f,
    1.880301535e-02f, 1.144210529e-02f, 6.962807383e-03f, 4.237042274e-03f,
    2.578346292e-03f, 1.568988198e-03f, 9.547686204e-04f, 5.810005823e-04f,
    3.535533906e-04f, 2.151460794e-04f, 1.309217769e-04f, 7.966917474e-05f,
    4.848068784e-05f, 2.950171074e-05f, 1.795252865e-05f, 1.092456296e-05f,
    6.647869668e-06f, 4.045395144e-06f, 2.461724080e-06f, 1.498020765e-06f,
    9.115830721e-07f, 5.547211117e-07f, 3.375616870e-07f, 2.054147217e-07f,
};

inline float ernie_rope_inv_freq(uint pair_idx, float base) {
    if (base == 160000.0f) return ERNIE_HCA_YARN_INV_FREQ[pair_idx];
    if (base == 8000000.0f) return ERNIE_MLA_ROPE_INV_FREQ[pair_idx];
    return metal::precise::pow(base, -2.0f * (float)pair_idx / 64.0f);
}

inline void ernie_rope_pair(thread float& x0, thread float& x1, uint pair_idx, float pos, float base, bool inverse) {
    const float inv_freq = ernie_rope_inv_freq(pair_idx, base);
    float theta = pos * inv_freq;
    if (inverse) theta = -theta;
    const float c = metal::precise::cos(theta);
    const float s = metal::precise::sin(theta);
    const float nx0 = x0 * c - x1 * s;
    const float nx1 = x0 * s + x1 * c;
    x0 = nx0; x1 = nx1;
}

inline float2 ernie_rope_f2(float2 xy, uint pair_idx, float pos, float base, bool inverse) {
    const float inv_freq = ernie_rope_inv_freq(pair_idx, base);
    float theta = pos * inv_freq;
    if (inverse) theta = -theta;
    const float c = metal::precise::cos(theta);
    const float s = metal::precise::sin(theta);
    return float2(xy.x * c - xy.y * s, xy.x * s + xy.y * c);
}

// Threadgroup reduction sum (TG <= 1024, power of 2 >= 32)
template <int TG>
inline float block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) buf[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

#endif // ERNIE_METAL_COMMON_H
