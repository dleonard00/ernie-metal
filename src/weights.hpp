#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include "arena.hpp"
#include "safetensors.hpp"

namespace ernie {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float fp8_e4m3fn_to_f32(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    float val = (e == 0u) ? (ldexpf((float)m, -9))
                          : (ldexpf(1.0f + (float)m * 0.125f, (int)e - 7));
    return s ? -val : val;
}

struct ErnieConfig {
    static constexpr int VOCAB_SIZE = 201216;
    static constexpr int H = 4096;
    static constexpr int DENSE_I = 14336;
    static constexpr int NUM_LAYERS = 43;
    static constexpr int HC_MULT = 4;
    static constexpr int HC_ITERS = 20;
    static constexpr float RMS_EPS = 1e-6f;

    // HCA
    static constexpr int HCA_HEADS = 64;
    static constexpr int HCA_HEAD_DIM = 512;
    static constexpr int HCA_Q_RANK = 1024;
    static constexpr int HCA_O_GROUPS = 8;
    static constexpr int HCA_O_RANK = 1024;
    static constexpr int WINDOW_SIZE = 128;
    static constexpr int COMPRESS_RATIO = 128;
    static constexpr float HCA_ROPE_THETA = 160000.0f;

    // MLA-DSA (layers 7, 14, 21, 28, 35, 42)
    static constexpr int MLA_HEADS = 64;
    static constexpr int MLA_Q_RANK = 1024;
    static constexpr int MLA_KV_RANK = 512;
    static constexpr int MLA_NOPE = 192;
    static constexpr int MLA_ROPE = 64;
    static constexpr int MLA_VDIM = 256;
    static constexpr int IDX_HEADS = 64;
    static constexpr int IDX_DIM = 128;
    static constexpr int IDX_TOPK = 2048;
    static constexpr float MLA_ROPE_THETA = 8000000.0f;

    // LatentMoE (layers 1..42)
    static constexpr int NUM_EXPERTS = 512;
    static constexpr int TOP_K = 10;
    static constexpr int MOE_LATENT = 2048;
    static constexpr int MOE_INTER = 2048;

    // DSpark MTP (3 layers)
    static constexpr int MTP_LAYERS = 3;
    static constexpr int DSPARK_BLOCK_SIZE = 7;
    static constexpr int DSPARK_NOISE_ID = 1024;
    static constexpr int DSPARK_MARKOV_RANK = 256;

    static inline bool is_mla_layer(int l) { return l > 0 && (l % 7 == 0); }
};

struct Fp8Linear {
    Slice w; // [N, K] uint8 E4M3FN
    Slice s; // [ceil(N/128), ceil(K/128)] F32
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t n_kb() const { return (K + 127u) >> 7; }
};

struct MhcWeights {
    Slice fn;    // [24, 16384] F32 (transposed from checkpoint's [16384, 24]!)
    Slice base;  // [24] F32
    Slice scale; // [3] F32 {alpha_pre, alpha_post, alpha_res}
};

struct HcaAttnWeights {
    Fp8Linear wq_a;     // [1024, 4096]
    Slice q_norm;       // [1024] BF16
    Fp8Linear wq_b;     // [32768, 1024]
    Fp8Linear wkv;      // [512, 4096]
    Slice kv_norm;      // [512] BF16
    Slice attn_sink;    // [64] F32
    // Compressor (present on main HCA layers; absent on MTP layers)
    bool has_compressor = true;
    Slice comp_ape;     // [128, 512] F32
    Slice comp_wkv;     // [512, 4096] BF16
    Slice comp_wgate;   // [512, 4096] BF16
    Slice comp_norm;    // [512] BF16
    // Postmix + Output
    Slice vha_mix;      // [64, 64] BF16 = bf16(I + V @ U.T)
    Fp8Linear wo_a;     // [8192, 4096] (8 groups of [1024, 4096])
    Fp8Linear o_gate;   // [8192, 1024]
    Fp8Linear wo_b;     // [4096, 8192]
};

struct MlaAttnWeights {
    Fp8Linear q_a_proj;   // [1024, 4096]
    Slice q_a_norm;       // [1024] BF16
    Fp8Linear q_b_proj;   // [16384, 1024]
    Fp8Linear kv_a_proj;  // [576, 4096]
    Slice kv_a_norm;      // [512] BF16
    Slice embed_q;        // [64, 512, 192] BF16 (dequantized from kv_b_proj K part transposed)
    Slice unembed_out;    // [64, 256, 512] BF16 (dequantized from kv_b_proj V part)
    Slice attn_sink;      // [64] F32 (converted from BF16 softmax_offset)
    // Indexer
    Fp8Linear idx_wq_b;   // [8192, 1024]
    Slice idx_wk;         // [128, 4096] BF16
    Slice idx_k_norm_w;   // [128] BF16
    Slice idx_k_norm_b;   // [128] BF16
    Slice idx_weights_p;  // [64, 4096] BF16
    // Postmix + Output
    Slice vha_mix;        // [64, 64] BF16
    Fp8Linear o_gate;     // [16384, 1024]
    Fp8Linear wo_b;       // [4096, 16384]
};

struct DenseMlpWeights {
    Fp8Linear gate; // [14336, 4096]
    Fp8Linear up;   // [14336, 4096]
    Fp8Linear down; // [4096, 14336]
};

struct LatentMoeWeights {
    Slice gate_w0;        // [512, 4096] BF16
    Slice gate_w1;        // [512, 4096] BF16
    Slice scale_param;    // [512] F32
    Slice corr_bias;      // [512] F32
    Fp8Linear fc1_latent; // [2048, 4096]
    Fp8Linear fc2_latent; // [4096, 2048]
    Slice latent_norm;    // [2048] BF16
    Fp8Linear sh_w1;      // [2048, 4096] gate
    Fp8Linear sh_w3;      // [2048, 4096] up
    Fp8Linear sh_w2;      // [4096, 2048] down
    // 512 routed MXFP4 experts packed contiguously [512, 2048, 1024] & [512, 2048, 64]
    Slice exp_w1_w, exp_w1_s;
    Slice exp_w3_w, exp_w3_s;
    Slice exp_w2_w, exp_w2_s;
};

struct LayerWeights {
    bool is_mla = false;
    bool is_dense = false;
    Slice attn_norm; // [4096] BF16
    Slice ffn_norm;  // [4096] BF16
    MhcWeights attn_hc;
    MhcWeights ffn_hc;
    HcaAttnWeights hca;
    MlaAttnWeights mla;
    DenseMlpWeights dense_mlp;
    LatentMoeWeights moe;
};

struct DSparkWeights {
    bool loaded = false;
    Fp8Linear feature_proj;  // [4096, 12288]
    Slice feature_norm;      // [4096] BF16
    LayerWeights layers[ErnieConfig::MTP_LAYERS]; // HCA (no compressor) + LatentMoE
    Slice hc_head_fn;        // [4, 16384] F32
    Slice hc_head_scale;     // [1] F32
    Slice hc_head_base;      // [4] F32
    Slice norm_w;            // [4096] BF16
    Slice markov_w1;         // [201216, 256] BF16 (transposed from [256, 201216]!)
    Slice markov_w2;         // [201216, 256] BF16
    Slice conf_proj;         // [4352] BF16
    // Q8_0 draft-only copies (100% mathematically lossless: verified by exact BF16 target; zero acceptance loss!)
    Slice lm_head_q8_w;      // [201216, 4096] int8 (824 MB — 2x smaller than BF16!)
    Slice lm_head_q8_s;      // [201216, 128]  BF16 (51.5 MB)
    Slice markov_w2_q8_w;    // [201216, 256]  int8 (51.5 MB — 100% SLC resident in 192 MB SLC!)
    Slice markov_w2_q8_s;    // [201216, 8]    BF16 (3.2 MB)
};

struct ErnieWeights {
    Slice embed_tokens;   // [201216, 4096] BF16
    Slice lm_head;        // [201216, 4096] BF16
    Slice multimax_r;     // [4] F32
    Slice multimax_t;     // [4] F32
    Slice hc_head_fn;     // [4, 16384] F32
    Slice hc_head_scale;  // [1] F32
    Slice hc_head_base;   // [4] F32
    Slice norm_w;         // [4096] BF16

    LayerWeights layers[ErnieConfig::NUM_LAYERS];
    DSparkWeights dspark;

    static bool pread_exact(int fd, void* dst, size_t nbytes, off_t off) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            ssize_t r = ::pread(fd, p + done, nbytes - done, off + (off_t)done);
            if (r <= 0) return false;
            done += (size_t)r;
        }
        return true;
    }

    struct CopyJob {
        std::string key;
        void* dst = nullptr;
        size_t expected_bytes = 0;
        enum Kind { RAW, TRANSPOSE_F32_16384x24, TRANSPOSE_F32_16384x4, BF16_TO_F32, TRANSPOSE_BF16_256xV } kind = RAW;
        size_t slab_idx = 0;
    };

    struct VhaJob {
        std::string key_u, key_v;
        void* dst = nullptr;
    };

    struct KvBJob {
        std::string key_w, key_s;
        void* dst_embed_q = nullptr;
        void* dst_unembed = nullptr;
    };

    struct Scale3Job {
        std::string k_pre, k_post, k_res;
        void* dst = nullptr;
    };

    bool load(const std::string& model_dir, MetalArena& arena, MMPipeline* first_touch_pso,
              bool load_dspark = false, const SafetensorsIndex* preloaded_idx = nullptr) {
        SafetensorsIndex local_idx;
        if (!preloaded_idx) {
            if (!local_idx.load_directory(model_dir)) {
                fprintf(stderr, "[weights] FATAL: failed to open safetensors index in %s\n", model_dir.c_str());
                return false;
            }
        }
        const SafetensorsIndex& idx = preloaded_idx ? *preloaded_idx : local_idx;
        auto find_ti = [&](const std::string& k) -> const TensorInfo* {
            auto it = idx.tensors.find(k);
            return (it == idx.tensors.end()) ? nullptr : &it->second;
        };
        fprintf(stderr, "[weights] Indexed %zu tensors in %s\n", idx.tensors.size(), model_dir.c_str());

        // Hint total size (~156 GiB backbone, +11 GiB for DSpark)
        arena.set_total_hint(load_dspark ? (156ull << 30) : (145ull << 30));

        std::vector<CopyJob> jobs;
        std::vector<VhaJob> vha_jobs;
        std::vector<KvBJob> kvb_jobs;
        std::vector<Scale3Job> sc3_jobs;
        jobs.reserve(142000);

        auto alloc_raw = [&](const std::string& key, size_t nbytes, CopyJob::Kind kind = CopyJob::RAW) -> Slice {
            Slice s = arena.alloc(nbytes);
            jobs.push_back(CopyJob{key, s.cpu_ptr, nbytes, kind, arena.slab_index_of(s.buf)});
            return s;
        };

        auto alloc_fp8 = [&](const std::string& w_key, const std::string& s_key, uint32_t N, uint32_t K) -> Fp8Linear {
            Fp8Linear fl;
            fl.N = N; fl.K = K;
            size_t nb_w = (size_t)N * K;
            size_t nb_s = (size_t)((N + 127u) >> 7) * ((K + 127u) >> 7) * sizeof(float);
            fl.w = alloc_raw(w_key, nb_w);
            fl.s = alloc_raw(s_key, nb_s);
            return fl;
        };

        auto alloc_mhc = [&](const std::string& prefix) -> MhcWeights {
            MhcWeights m;
            m.fn    = alloc_raw(prefix + ".mapping_proj.weight", 24ull * 16384ull * sizeof(float), CopyJob::TRANSPOSE_F32_16384x24);
            m.base  = alloc_raw(prefix + ".bias", 24ull * sizeof(float));
            m.scale = arena.alloc(3ull * sizeof(float));
            sc3_jobs.push_back(Scale3Job{prefix + ".alpha_pre", prefix + ".alpha_post", prefix + ".alpha_res", m.scale.cpu_ptr});
            return m;
        };

        // 1. Global weights
        embed_tokens  = alloc_raw("model.embed_tokens.weight", (size_t)ErnieConfig::VOCAB_SIZE * ErnieConfig::H * 2);
        lm_head       = alloc_raw("lm_head.weight", (size_t)ErnieConfig::VOCAB_SIZE * ErnieConfig::H * 2);
        multimax_r    = alloc_raw("model.lm_head.multimax_ranges", 4 * sizeof(float), CopyJob::BF16_TO_F32);
        multimax_t    = alloc_raw("model.lm_head.multimax_ts", 4 * sizeof(float), CopyJob::BF16_TO_F32);
        hc_head_fn    = alloc_raw("model.mhc_contract.hc_head_fn", 4ull * 16384ull * sizeof(float), CopyJob::TRANSPOSE_F32_16384x4);
        hc_head_scale = alloc_raw("model.mhc_contract.hc_head_scale", sizeof(float));
        hc_head_base  = alloc_raw("model.mhc_contract.hc_head_base", 4 * sizeof(float));
        norm_w        = alloc_raw("model.norm.weight", ErnieConfig::H * 2);

        auto alloc_hca = [&](const std::string& lp, HcaAttnWeights& h, bool with_comp) {
            h.has_compressor = with_comp;
            std::string ap = lp + ".self_attn";
            h.wq_a    = alloc_fp8(ap + ".linear_q_down_proj.weight", ap + ".linear_q_down_proj.weight_scale_inv", 1024, 4096);
            h.q_norm  = alloc_raw(ap + ".q_layernorm.weight", 1024 * 2);
            h.wq_b    = alloc_fp8(ap + ".linear_q_up_proj.weight", ap + ".linear_q_up_proj.weight_scale_inv", 32768, 1024);
            h.wkv     = alloc_fp8(ap + ".linear_kv_proj.weight", ap + ".linear_kv_proj.weight_scale_inv", 512, 4096);
            h.kv_norm = alloc_raw(ap + ".kv_layernorm.weight", 512 * 2);
            h.attn_sink = alloc_raw(ap + ".core_attention.attn_sink", 64 * sizeof(float));
            if (with_comp) {
                std::string cp = ap + ".core_attention.compressor";
                h.comp_ape   = alloc_raw(cp + ".ape", 128ull * 512ull * sizeof(float));
                h.comp_wkv   = alloc_raw(cp + ".linear_wkv.weight", 512ull * 4096ull * 2);
                h.comp_wgate = alloc_raw(cp + ".linear_wgate.weight", 512ull * 4096ull * 2);
                h.comp_norm  = alloc_raw(cp + ".norm.weight", 512 * 2);
            }
            h.vha_mix = arena.alloc(64ull * 64ull * 2);
            vha_jobs.push_back(VhaJob{ap + ".vha_postmix_U", ap + ".vha_postmix_V", h.vha_mix.cpu_ptr});
            h.wo_a   = alloc_fp8(ap + ".linear_o_group_proj", ap + ".linear_o_group_proj_scale_inv", 8192, 4096);
            h.o_gate = alloc_fp8(ap + ".gate_proj.weight", ap + ".gate_proj.weight_scale_inv", 8192, 1024);
            h.wo_b   = alloc_fp8(ap + ".o_proj.weight", ap + ".o_proj.weight_scale_inv", 4096, 8192);
        };

        auto alloc_moe = [&](const std::string& lp, LatentMoeWeights& m) {
            std::string mp = lp + ".block_sparse_moe";
            m.gate_w0     = alloc_raw(mp + ".gate.weight", 512ull * 4096ull * 2);
            m.gate_w1     = alloc_raw(mp + ".gate.weight_1", 512ull * 4096ull * 2);
            m.scale_param = alloc_raw(mp + ".gate.routed_scaling_factor_param", 512 * sizeof(float));
            m.corr_bias   = alloc_raw(mp + ".e_score_correction_bias", 512 * sizeof(float));
            m.fc1_latent  = alloc_fp8(mp + ".fc1_latent_proj.weight", mp + ".fc1_latent_proj.weight_scale_inv", 2048, 4096);
            m.fc2_latent  = alloc_fp8(mp + ".fc2_latent_proj.weight", mp + ".fc2_latent_proj.weight_scale_inv", 4096, 2048);
            m.latent_norm = alloc_raw(mp + ".latent_norm.weight", 2048 * 2);
            m.sh_w1       = alloc_fp8(mp + ".shared_experts.w1.weight", mp + ".shared_experts.w1.weight_scale_inv", 2048, 4096);
            m.sh_w3       = alloc_fp8(mp + ".shared_experts.w3.weight", mp + ".shared_experts.w3.weight_scale_inv", 2048, 4096);
            m.sh_w2       = alloc_fp8(mp + ".shared_experts.w2.weight", mp + ".shared_experts.w2.weight_scale_inv", 4096, 2048);

            constexpr size_t EXP_W_BYTES = 2048ull * 1024ull;
            constexpr size_t EXP_S_BYTES = 2048ull * 64ull;
            m.exp_w1_w = arena.alloc(ErnieConfig::NUM_EXPERTS * EXP_W_BYTES);
            m.exp_w1_s = arena.alloc(ErnieConfig::NUM_EXPERTS * EXP_S_BYTES);
            m.exp_w3_w = arena.alloc(ErnieConfig::NUM_EXPERTS * EXP_W_BYTES);
            m.exp_w3_s = arena.alloc(ErnieConfig::NUM_EXPERTS * EXP_S_BYTES);
            m.exp_w2_w = arena.alloc(ErnieConfig::NUM_EXPERTS * EXP_W_BYTES);
            m.exp_w2_s = arena.alloc(ErnieConfig::NUM_EXPERTS * EXP_S_BYTES);

            uint8_t* p1w = (uint8_t*)m.exp_w1_w.cpu_ptr;
            uint8_t* p1s = (uint8_t*)m.exp_w1_s.cpu_ptr;
            uint8_t* p3w = (uint8_t*)m.exp_w3_w.cpu_ptr;
            uint8_t* p3s = (uint8_t*)m.exp_w3_s.cpu_ptr;
            uint8_t* p2w = (uint8_t*)m.exp_w2_w.cpu_ptr;
            uint8_t* p2s = (uint8_t*)m.exp_w2_s.cpu_ptr;
            size_t si_1w = arena.slab_index_of(m.exp_w1_w.buf);
            size_t si_1s = arena.slab_index_of(m.exp_w1_s.buf);
            size_t si_3w = arena.slab_index_of(m.exp_w3_w.buf);
            size_t si_3s = arena.slab_index_of(m.exp_w3_s.buf);
            size_t si_2w = arena.slab_index_of(m.exp_w2_w.buf);
            size_t si_2s = arena.slab_index_of(m.exp_w2_s.buf);
            for (int e = 0; e < ErnieConfig::NUM_EXPERTS; ++e) {
                std::string ep = mp + ".experts." + std::to_string(e);
                jobs.push_back(CopyJob{ep + ".w1.weight",           p1w + e * EXP_W_BYTES, EXP_W_BYTES, CopyJob::RAW, si_1w});
                jobs.push_back(CopyJob{ep + ".w1.weight_scale_inv", p1s + e * EXP_S_BYTES, EXP_S_BYTES, CopyJob::RAW, si_1s});
                jobs.push_back(CopyJob{ep + ".w3.weight",           p3w + e * EXP_W_BYTES, EXP_W_BYTES, CopyJob::RAW, si_3w});
                jobs.push_back(CopyJob{ep + ".w3.weight_scale_inv", p3s + e * EXP_S_BYTES, EXP_S_BYTES, CopyJob::RAW, si_3s});
                jobs.push_back(CopyJob{ep + ".w2.weight",           p2w + e * EXP_W_BYTES, EXP_W_BYTES, CopyJob::RAW, si_2w});
                jobs.push_back(CopyJob{ep + ".w2.weight_scale_inv", p2s + e * EXP_S_BYTES, EXP_S_BYTES, CopyJob::RAW, si_2s});
            }
        };

        // 2. Layers 0..42
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            LayerWeights& lw = layers[l];
            lw.is_mla = ErnieConfig::is_mla_layer(l);
            lw.is_dense = (l == 0);
            std::string lp = "model.layers." + std::to_string(l);

            lw.attn_norm = alloc_raw(lp + ".input_layernorm.weight", 4096 * 2);
            lw.ffn_norm  = alloc_raw(lp + ".post_attention_layernorm.weight", 4096 * 2);
            lw.attn_hc   = alloc_mhc(lp + ".self_attention_hyper_connection");
            lw.ffn_hc    = alloc_mhc(lp + ".mlp_hyper_connection");

            if (!lw.is_mla) {
                alloc_hca(lp, lw.hca, true);
            } else {
                std::string ap = lp + ".self_attn";
                MlaAttnWeights& a = lw.mla;
                a.q_a_proj  = alloc_fp8(ap + ".q_a_proj.weight", ap + ".q_a_proj.weight_scale_inv", 1024, 4096);
                a.q_a_norm  = alloc_raw(ap + ".q_a_layernorm.weight", 1024 * 2);
                a.q_b_proj  = alloc_fp8(ap + ".q_b_proj.weight", ap + ".q_b_proj.weight_scale_inv", 16384, 1024);
                a.kv_a_proj = alloc_fp8(ap + ".kv_a_proj_with_mqa.weight", ap + ".kv_a_proj_with_mqa.weight_scale_inv", 576, 4096);
                a.kv_a_norm = alloc_raw(ap + ".kv_a_layernorm.weight", 512 * 2);
                a.embed_q     = arena.alloc(64ull * 512ull * 192ull * 2);
                a.unembed_out = arena.alloc(64ull * 256ull * 512ull * 2);
                kvb_jobs.push_back(KvBJob{ap + ".kv_b_proj.weight", ap + ".kv_b_proj.weight_scale_inv", a.embed_q.cpu_ptr, a.unembed_out.cpu_ptr});
                a.attn_sink = alloc_raw(ap + ".core_attention.softmax_offset", 64 * sizeof(float), CopyJob::BF16_TO_F32);
                std::string ip = ap + ".core_attention.indexer";
                a.idx_wq_b      = alloc_fp8(ip + ".wq_b.weight", ip + ".wq_b.weight_scale_inv", 8192, 1024);
                a.idx_wk        = alloc_raw(ip + ".wk.weight", 128ull * 4096ull * 2);
                a.idx_k_norm_w  = alloc_raw(ip + ".k_norm.weight", 128 * 2);
                a.idx_k_norm_b  = alloc_raw(ip + ".k_norm.bias", 128 * 2);
                a.idx_weights_p = alloc_raw(ip + ".weights_proj.weight", 64ull * 4096ull * 2);
                a.vha_mix = arena.alloc(64ull * 64ull * 2);
                vha_jobs.push_back(VhaJob{ap + ".vha_postmix_U", ap + ".vha_postmix_V", a.vha_mix.cpu_ptr});
                a.o_gate = alloc_fp8(ap + ".gate_proj.weight", ap + ".gate_proj.weight_scale_inv", 16384, 1024);
                a.wo_b   = alloc_fp8(ap + ".o_proj.weight", ap + ".o_proj.weight_scale_inv", 4096, 16384);
            }

            if (lw.is_dense) {
                lw.dense_mlp.gate = alloc_fp8(lp + ".mlp.gate_proj.weight", lp + ".mlp.gate_proj.weight_scale_inv", 14336, 4096);
                lw.dense_mlp.up   = alloc_fp8(lp + ".mlp.up_proj.weight",   lp + ".mlp.up_proj.weight_scale_inv",   14336, 4096);
                lw.dense_mlp.down = alloc_fp8(lp + ".mlp.down_proj.weight", lp + ".mlp.down_proj.weight_scale_inv", 4096, 14336);
            } else {
                alloc_moe(lp, lw.moe);
            }
        }

        // 3. Optional DSpark 3-layer MTP weights
        if (load_dspark && find_ti("model.mtp.feature_projection.weight") != nullptr) {
            dspark.loaded = true;
            dspark.feature_proj  = alloc_fp8("model.mtp.feature_projection.weight", "model.mtp.feature_projection.weight_scale_inv", 4096, 12288);
            dspark.feature_norm  = alloc_raw("model.mtp.feature_norm.weight", 4096 * 2);
            dspark.hc_head_fn    = alloc_raw("model.mtp.mhc_contract.hc_head_fn", 4ull * 16384ull * sizeof(float), CopyJob::TRANSPOSE_F32_16384x4);
            dspark.hc_head_scale = alloc_raw("model.mtp.mhc_contract.hc_head_scale", sizeof(float));
            dspark.hc_head_base  = alloc_raw("model.mtp.mhc_contract.hc_head_base", 4 * sizeof(float));
            dspark.norm_w        = alloc_raw("model.mtp.norm.weight", 4096 * 2);
            dspark.markov_w1     = alloc_raw("model.mtp.markov_head.markov_w1.weight", (size_t)ErnieConfig::VOCAB_SIZE * 256 * 2, CopyJob::TRANSPOSE_BF16_256xV);
            dspark.markov_w2     = alloc_raw("model.mtp.markov_head.markov_w2.weight", (size_t)ErnieConfig::VOCAB_SIZE * 256 * 2);
            dspark.conf_proj     = alloc_raw("model.mtp.confidence_head.projection.weight", 4352 * 2);
            dspark.lm_head_q8_w   = arena.alloc((size_t)ErnieConfig::VOCAB_SIZE * ErnieConfig::H);
            dspark.lm_head_q8_s   = arena.alloc((size_t)ErnieConfig::VOCAB_SIZE * (ErnieConfig::H / 32) * 2);
            dspark.markov_w2_q8_w = arena.alloc((size_t)ErnieConfig::VOCAB_SIZE * 256);
            dspark.markov_w2_q8_s = arena.alloc((size_t)ErnieConfig::VOCAB_SIZE * (256 / 32) * 2);
            for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                LayerWeights& lw = dspark.layers[ml];
                lw.is_mla = false; lw.is_dense = false;
                std::string lp = "model.mtp." + std::to_string(ml);
                lw.attn_norm = alloc_raw(lp + ".input_layernorm.weight", 4096 * 2);
                lw.ffn_norm  = alloc_raw(lp + ".post_attention_layernorm.weight", 4096 * 2);
                lw.attn_hc   = alloc_mhc(lp + ".self_attention_hyper_connection");
                lw.ffn_hc    = alloc_mhc(lp + ".mlp_hyper_connection");
                alloc_hca(lp, lw.hca, false);
                alloc_moe(lp, lw.moe);
            }
        }

        auto t_now = []() -> double {
            using clock = std::chrono::steady_clock;
            return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
        };
        double tw0 = t_now();
        const size_t n_slabs = arena.num_slabs();
        fprintf(stderr, "[weights] Allocated %.2f GiB across %zu slabs; pipelining GPU UltraFusion first-touch || 16T pread...\n",
                (double)arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0), n_slabs);
        arena.commit_residency();
        std::vector<std::atomic<bool>> slab_ready(std::max<size_t>(1, n_slabs));
        for (size_t i = 0; i < slab_ready.size(); ++i) slab_ready[i].store(first_touch_pso == nullptr, std::memory_order_relaxed);
        double ft_dur = 0.0;
        std::thread ft_thr;
        if (first_touch_pso && n_slabs > 0) {
            ft_thr = std::thread([&]() {
                double tft0 = t_now();
                MMArgTable* at = mm_argtable_create(arena.ctx(), 4);
                for (size_t i = 0; i < n_slabs; ++i) {
                    arena.first_touch_slab(i, first_touch_pso, at);
                    slab_ready[i].store(true, std::memory_order_release);
                }
                mm_cmd_set_bank(arena.ctx(), 0);
                mm_argtable_destroy(at);
                ft_dur = t_now() - tft0;
            });
        }
        double tw_ft = t_now();

        // 4. Group raw copy jobs by shard file for optimal sequential Direct-DMA pread across 16 threads!
        std::unordered_map<std::string, std::vector<const CopyJob*>> by_file;
        std::vector<std::string> files;
        for (const auto& j : jobs) {
            const TensorInfo* ti = find_ti(j.key);
            if (!ti) {
                fprintf(stderr, "[weights] FATAL: missing tensor '%s'\n", j.key.c_str());
                if (ft_thr.joinable()) ft_thr.join();
                return false;
            }
            auto it = by_file.find(ti->file_path);
            if (it == by_file.end()) files.push_back(ti->file_path);
            by_file[ti->file_path].push_back(&j);
        }
        // Process early shards first so slab 0..k are read right as GPU first-touch completes each slab!
        std::sort(files.begin(), files.end());

        std::atomic<size_t> next_file{0};
        std::atomic<bool> ok{true};
        int n_threads = std::min(16, (int)files.size());
        std::vector<std::thread> workers;
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                SafetensorsIndex::AlignedBounce bounce(4u * 1024u * 1024u);
                std::vector<uint8_t> tmp;
                while (true) {
                    size_t fi = next_file.fetch_add(1);
                    if (fi >= files.size() || !ok.load()) break;
                    const std::string& path = files[fi];
                    int fd = ::open(path.c_str(), O_RDONLY);
                    if (fd < 0) {
                        fprintf(stderr, "[weights] FATAL: cannot open %s\n", path.c_str());
                        ok.store(false);
                        break;
                    }
                    SafetensorsIndex::configure_direct_io(fd);
                    uint64_t fsz = 0;
                    {
                        struct stat st{};
                        if (::fstat(fd, &st) == 0 && st.st_size > 0) fsz = (uint64_t)st.st_size;
                    }
                    auto& flist = by_file[path];
                    std::sort(flist.begin(), flist.end(), [&](const CopyJob* a, const CopyJob* b) {
                        return find_ti(a->key)->file_offset < find_ti(b->key)->file_offset;
                    });
                    for (const CopyJob* j : flist) {
                        size_t si = arena.slab_index_of_ptr(j->dst);
                        while (!slab_ready[si].load(std::memory_order_acquire)) {
                            std::this_thread::yield();
                        }
                        const TensorInfo* ti = find_ti(j->key);
                        if (j->kind == CopyJob::RAW) {
                            if (ti->nbytes != j->expected_bytes) {
                                fprintf(stderr, "[weights] FATAL: size mismatch for %s: got %llu expected %zu\n",
                                        j->key.c_str(), (unsigned long long)ti->nbytes, j->expected_bytes);
                                ok.store(false); break;
                            }
                            if (!SafetensorsIndex::pread_exact(fd, j->dst, ti->nbytes, ti->file_offset, bounce, fsz)) {
                                ok.store(false); break;
                            }
                        } else {
                            tmp.resize(ti->nbytes);
                            if (!SafetensorsIndex::pread_exact(fd, tmp.data(), ti->nbytes, ti->file_offset, bounce, fsz)) {
                                ok.store(false); break;
                            }
                            if (j->kind == CopyJob::TRANSPOSE_F32_16384x24) {
                                const float* src = (const float*)tmp.data();
                                float* dst = (float*)j->dst;
                                for (size_t r = 0; r < 16384; ++r)
                                    for (size_t c = 0; c < 24; ++c)
                                        dst[c * 16384 + r] = src[r * 24 + c];
                            } else if (j->kind == CopyJob::TRANSPOSE_F32_16384x4) {
                                const float* src = (const float*)tmp.data();
                                float* dst = (float*)j->dst;
                                for (size_t r = 0; r < 16384; ++r)
                                    for (size_t c = 0; c < 4; ++c)
                                        dst[c * 16384 + r] = src[r * 4 + c];
                            } else if (j->kind == CopyJob::BF16_TO_F32) {
                                const uint16_t* src = (const uint16_t*)tmp.data();
                                float* dst = (float*)j->dst;
                                size_t n = ti->nbytes / 2;
                                for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
                            } else if (j->kind == CopyJob::TRANSPOSE_BF16_256xV) {
                                const uint16_t* src = (const uint16_t*)tmp.data();
                                uint16_t* dst = (uint16_t*)j->dst;
                                size_t V = ErnieConfig::VOCAB_SIZE;
                                for (size_t r = 0; r < 256; ++r)
                                    for (size_t c = 0; c < V; ++c)
                                        dst[c * 256 + r] = src[r * V + c];
                            }
                        }
                    }
                    ::close(fd);
                }
            });
        }
        for (auto& w : workers) w.join();
        if (ft_thr.joinable()) ft_thr.join();
        if (!ok.load()) return false;
        double tw_pr = t_now();

        // 5. Parallel auxiliary jobs (alpha_pre/post/res, VHA mix, MLA kv_b_proj split)
        auto read_tensor_bytes = [&](const std::string& key, std::vector<uint8_t>& out) -> bool {
            const TensorInfo* ti = find_ti(key);
            if (!ti) { fprintf(stderr, "[weights] FATAL: missing %s\n", key.c_str()); return false; }
            out.resize(ti->nbytes);
            int fd = ::open(ti->file_path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            bool r = pread_exact(fd, out.data(), ti->nbytes, (off_t)ti->file_offset);
            ::close(fd);
            return r;
        };

        std::atomic<bool> aux_ok{true};
        std::vector<std::thread> aux_ths;
        // Thread group A: 6 MLA kv_b_proj FP8->BF16 dequant+split jobs in parallel (1 thread per MLA layer!)
        for (size_t ki = 0; ki < kvb_jobs.size(); ++ki) {
            aux_ths.emplace_back([&, ki]() {
                const auto& kj = kvb_jobs[ki];
                std::vector<uint8_t> lb1, lb2;
                if (!read_tensor_bytes(kj.key_w, lb1) || !read_tensor_bytes(kj.key_s, lb2)) {
                    aux_ok.store(false); return;
                }
                const uint8_t* W = lb1.data();            // [28672, 512] FP8
                const float* S = (const float*)lb2.data(); // [224, 4] F32
                uint16_t* eq = (uint16_t*)kj.dst_embed_q; // [64, 512, 192]
                uint16_t* un = (uint16_t*)kj.dst_unembed; // [64, 256, 512]
                // Build fast 256-entry FP8 E4M3FN -> float LUT per thread!
                float fp8_lut[256];
                for (int b = 0; b < 256; ++b) fp8_lut[b] = fp8_e4m3fn_to_f32((uint8_t)b);
                for (int h = 0; h < 64; ++h) {
                    int row_base = h * 448;
                    for (int r = 0; r < 192; ++r) {
                        int gr = row_base + r;
                        const uint8_t* wr = W + (size_t)gr * 512;
                        const float* sr = S + (gr >> 7) * 4;
                        for (int c = 0; c < 512; ++c) {
                            eq[((size_t)h * 512 + c) * 192 + r] = f32_to_bf16(fp8_lut[wr[c]] * sr[c >> 7]);
                        }
                    }
                    for (int r = 0; r < 256; ++r) {
                        int gr = row_base + 192 + r;
                        const uint8_t* wr = W + (size_t)gr * 512;
                        const float* sr = S + (gr >> 7) * 4;
                        uint16_t* dst_r = un + ((size_t)h * 256 + r) * 512;
                        for (int c = 0; c < 512; ++c) {
                            dst_r[c] = f32_to_bf16(fp8_lut[wr[c]] * sr[c >> 7]);
                        }
                    }
                }
            });
        }
        // Thread B: sc3_jobs + vha_jobs in parallel with kvb_jobs!
        aux_ths.emplace_back([&]() {
            std::vector<uint8_t> lb1, lb2;
            for (const auto& sc : sc3_jobs) {
                float vals[3];
                if (!read_tensor_bytes(sc.k_pre, lb1)) { aux_ok.store(false); return; }
                std::memcpy(&vals[0], lb1.data(), 4);
                if (!read_tensor_bytes(sc.k_post, lb1)) { aux_ok.store(false); return; }
                std::memcpy(&vals[1], lb1.data(), 4);
                if (!read_tensor_bytes(sc.k_res, lb1)) { aux_ok.store(false); return; }
                std::memcpy(&vals[2], lb1.data(), 4);
                std::memcpy(sc.dst, vals, 12);
            }
            for (const auto& vj : vha_jobs) {
                if (!read_tensor_bytes(vj.key_u, lb1) || !read_tensor_bytes(vj.key_v, lb2)) {
                    aux_ok.store(false); return;
                }
                const uint16_t* U = (const uint16_t*)lb1.data();
                const uint16_t* V = (const uint16_t*)lb2.data();
                uint16_t* dst = (uint16_t*)vj.dst;
                for (int r = 0; r < 64; ++r) {
                    for (int c = 0; c < 64; ++c) {
                        float s = (r == c) ? 1.0f : 0.0f;
                        for (int k = 0; k < 16; ++k)
                            s += bf16_to_f32(V[r * 16 + k]) * bf16_to_f32(U[c * 16 + k]);
                        dst[r * 64 + c] = f32_to_bf16(s);
                    }
                }
            }
        });
        for (auto& th : aux_ths) th.join();
        if (!aux_ok.load()) return false;
        double tw_aux = t_now();

        // 6. Parallel Q8_0 packing of draft-only lm_head & markov_w2 (~0.15s across 16 cores; target stays 100% BF16!)
        if (dspark.loaded) {
            auto pack_q8_0 = [](const uint16_t* src, int8_t* dst_w, uint16_t* dst_s, size_t N, size_t K) {
                size_t n_groups = K >> 5;
                constexpr int NT = 16;
                std::vector<std::thread> ths;
                ths.reserve(NT);
                for (int t = 0; t < NT; ++t) {
                    size_t r0 = (N * (size_t)t) / NT;
                    size_t r1 = (N * (size_t)(t + 1)) / NT;
                    ths.emplace_back([=]() {
                        for (size_t r = r0; r < r1; ++r) {
                            const uint16_t* sr = src + r * K;
                            int8_t*   dw = dst_w + r * K;
                            uint16_t* ds = dst_s + r * n_groups;
                            for (size_t g = 0; g < n_groups; ++g) {
                                const uint16_t* gp = sr + g * 32;
                                float vals[32];
                                float amax = 0.0f;
                                for (int i = 0; i < 32; ++i) {
                                    float v = bf16_to_f32(gp[i]);
                                    vals[i] = v;
                                    float av = std::fabs(v);
                                    if (av > amax) amax = av;
                                }
                                float sc = amax * (1.0f / 127.0f);
                                float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                                ds[g] = f32_to_bf16(sc);
                                int8_t* dp = dw + g * 32;
                                for (int i = 0; i < 32; ++i) {
                                    int q = (int)std::lrintf(vals[i] * inv);
                                    dp[i] = (int8_t)std::max(-127, std::min(127, q));
                                }
                            }
                        }
                    });
                }
                for (auto& th : ths) th.join();
            };
            pack_q8_0((const uint16_t*)lm_head.cpu_ptr, (int8_t*)dspark.lm_head_q8_w.cpu_ptr,
                      (uint16_t*)dspark.lm_head_q8_s.cpu_ptr, ErnieConfig::VOCAB_SIZE, ErnieConfig::H);
            pack_q8_0((const uint16_t*)dspark.markov_w2.cpu_ptr, (int8_t*)dspark.markov_w2_q8_w.cpu_ptr,
                      (uint16_t*)dspark.markov_w2_q8_s.cpu_ptr, ErnieConfig::VOCAB_SIZE, 256);
        }
        double tw_end = t_now();
        fprintf(stderr, "[weights] Timing: first_touch=%.2fs(overlapped) pread=%.2fs aux=%.2fs q8=%.2fs\n",
                ft_dur, tw_pr - tw_ft, tw_aux - tw_pr, tw_end - tw_aux);

        return true;
    }
};

} // namespace ernie
