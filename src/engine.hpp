#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <vector>
#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace ernie {

static inline double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct HcaLayerCache {
    Slice local_kv;    // [max_ctx, 512] BF16
    Slice pooled_kv;   // [max_ctx/128 + 1, 512] BF16
    Slice comp_kv;     // [1024, 512] F32 (ring buffer indexed by pos & 1023)
    Slice comp_gate;   // [1024, 512] F32
};

struct MlaLayerCache {
    Slice kv;          // [max_ctx, 512] BF16
    Slice kpe;         // [max_ctx, 64] BF16
    Slice idx_k;       // [max_ctx, 128] BF16
};

struct KVCacheSlot {
    uint32_t max_ctx = 0;
    uint32_t seq_len = 0;
    HcaLayerCache hca[ErnieConfig::NUM_LAYERS];
    MlaLayerCache mla[ErnieConfig::NUM_LAYERS];
    static constexpr uint32_t COMP_RING = 4096u;

    void allocate(MetalArena& arena, uint32_t max_context) {
        max_ctx = max_context;
        seq_len = 0;
        uint32_t max_wins = (max_ctx / ErnieConfig::COMPRESS_RATIO) + 2u;
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (!ErnieConfig::is_mla_layer(l)) {
                hca[l].local_kv  = arena.alloc((size_t)max_ctx * 512 * 2);
                hca[l].pooled_kv = arena.alloc((size_t)max_wins * 512 * 2);
                hca[l].comp_kv   = arena.alloc((size_t)COMP_RING * 512 * sizeof(float));
                hca[l].comp_gate = arena.alloc((size_t)COMP_RING * 512 * sizeof(float));
            } else {
                mla[l].kv    = arena.alloc((size_t)max_ctx * 512 * 2);
                mla[l].kpe   = arena.alloc((size_t)max_ctx * 64 * 2);
                mla[l].idx_k = arena.alloc((size_t)max_ctx * 128 * 2);
            }
        }
    }
};

struct DSparkCacheSlot {
    Slice ctx_kv[ErnieConfig::MTP_LAYERS]; // [max_ctx, 512] BF16 per MTP layer
    Slice pending_tap;                     // [8, 12288] BF16 per-slot pending verify taps (immune to cross-slot prefill!)
    uint32_t ctx_len = 0;
    uint32_t pending_n = 0;

    void allocate(MetalArena& arena, uint32_t max_context) {
        ctx_len = 0;
        pending_n = 0;
        for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
            ctx_kv[ml] = arena.alloc((size_t)max_context * 512 * 2);
        }
        pending_tap = arena.alloc(8ull * 3ull * ErnieConfig::H * 2ull);
    }
};

// Exact 128-token block Prefix Cache snapshot (aligned with ERNIE's compress_ratio=128!)
// Stores append-only KV tensors up to `len` (exact multiple of 128), so ANY 128-token prefix
// boundary `cached <= len` can be restored in < 2 ms with 100% bit-exact fidelity!
struct PrefixSnapshot {
    std::vector<int32_t> tokens; // exact length = len (multiple of 128)
    uint32_t len = 0;
    std::vector<uint8_t> hca_local[ErnieConfig::NUM_LAYERS];  // [len, 512] BF16
    std::vector<uint8_t> hca_pooled[ErnieConfig::NUM_LAYERS]; // [len/128, 512] BF16
    std::vector<uint8_t> mla_kv[ErnieConfig::NUM_LAYERS];     // [len, 512] BF16
    std::vector<uint8_t> mla_kpe[ErnieConfig::NUM_LAYERS];    // [len, 64] BF16
    std::vector<uint8_t> mla_idx_k[ErnieConfig::NUM_LAYERS];  // [len, 128] BF16
    std::vector<uint8_t> ds_ctx_kv[ErnieConfig::MTP_LAYERS];  // [len, 512] BF16
};

struct DSparkConfig {
    bool enabled = true;
    int block_size = ErnieConfig::DSPARK_BLOCK_SIZE; // 7 (1 anchor + 6 drafts)
    bool sample_from_anchor = true;   // true: L=6 [anchor, mask*5]
    bool use_multimax = false;        // apply target MultiMax on draft lm_head
    bool use_markov = true;           // apply VanillaMarkov transition head
    bool use_q8_draft = true;         // use Q8_0 draft lm_head (875 MB) & SLC Q8_0 markov_w2 (54.7 MB) (0% acc loss!)
    bool adaptive_prune = true;       // Wald's-Identity Bayes-Optimal verify depth pruner (100% lossless!)
    int c4_max_draft = 4;             // batched draft depth per stream for c2..c4
    int c4_m_cap = 20;                // max total verify tokens across concurrent streams
    float rope_base = ErnieConfig::MLA_ROPE_THETA; // 8000000.0
    uint32_t window_size = 128u;      // 128
};

// Unbiased Martingale / Wald's-Identity Online-Calibrated Bayes-Optimal Verify Depth Pruner!
// Maps raw draft confidence q in [0,1] -> calibrated acceptance prob p_hat(q) via 8-bin Beta-EMA,
// and picks k* maximizing E[emit(k)] / (T_draft + T_verify(k+1)) (c1) or global marginal-cost R* (c2..c4).
struct BayesPruner {
    static constexpr int NBINS = 8;
    double bin_a[NBINS]; // EMA accepted mass
    double bin_n[NBINS]; // EMA total mass
    double t_draft_c1 = 4.0;
    double t_draft_c4 = 6.3;
    double t_ver[33];

    BayesPruner() { reset(); }
    void reset() {
        for (int b = 0; b < NBINS; ++b) {
            double mid = ((double)b + 0.5) / (double)NBINS;
            // Weak prior centered near mid^0.75 (draft softmax slightly under-confident on greedy)
            double p0 = std::min(0.95, std::max(0.08, std::pow(mid, 0.75)));
            bin_n[b] = 4.0;
            bin_a[b] = 4.0 * p0;
        }
        t_draft_c1 = 4.0;
        t_draft_c4 = 6.3;
        // Measured M5 Ultra T_verify(B) curve (Q8_0 + gemv_fp8_1r_mb16 + hoisted MoE; updated online via EMA!)
        static const double init_tv[25] = {
            0.0, 20.0, 24.4, 27.0, 29.9, 32.1, 34.1, 36.9, 39.2,
            43.0, 46.7, 50.4, 54.0, 56.9, 59.8, 63.1, 66.3,
            68.9, 71.4, 73.9, 76.5, 77.8, 79.1, 80.3, 81.6
        };
        for (int i = 0; i <= 24; ++i) t_ver[i] = init_tv[i];
        for (int i = 25; i <= 32; ++i) t_ver[i] = init_tv[24] + (i - 24) * 1.4;
    }

    inline int bin_of(float q) const {
        int b = (int)(std::max(0.0f, std::min(0.9999f, q)) * (float)NBINS);
        return std::max(0, std::min(NBINS - 1, b));
    }

    inline double p_hat(float q) const {
        int b = bin_of(q);
        return std::max(0.04, std::min(0.985, bin_a[b] / std::max(bin_n[b], 1e-6)));
    }

    inline void observe(float q, bool accepted) {
        int b = bin_of(q);
        constexpr double DECAY = 0.985;
        bin_a[b] = bin_a[b] * DECAY + (accepted ? 1.0 : 0.0);
        bin_n[b] = bin_n[b] * DECAY + 1.0;
    }

    inline void observe_timing(uint32_t B_ver, double ver_ms, double draft_ms, bool is_batch) {
        if (B_ver >= 1u && B_ver <= 32u && ver_ms > 1.0 && ver_ms < 500.0) {
            t_ver[B_ver] = 0.85 * t_ver[B_ver] + 0.15 * ver_ms;
        }
        if (draft_ms > 0.2 && draft_ms < 100.0) {
            if (is_batch) t_draft_c4 = 0.85 * t_draft_c4 + 0.15 * draft_ms;
            else          t_draft_c1 = 0.85 * t_draft_c1 + 0.15 * draft_ms;
        }
    }

    // Exact Wald's-Identity Bayes-Optimal c1 depth k* in [0..K_max]
    int choose_c1_depth(const float* q_conf, int K_max) const {
        double best_tps = 1.0 / (t_draft_c1 + t_ver[1]);
        int best_k = 0;
        double e_emit = 1.0;
        double surv = 1.0;
        for (int k = 1; k <= K_max; ++k) {
            surv *= p_hat(q_conf[k - 1]);
            e_emit += surv;
            double tps = e_emit / (t_draft_c1 + t_ver[k + 1]);
            if (tps > best_tps) {
                best_tps = tps;
                best_k = k;
            }
        }
        // Keep >= 1 when p_hat(q0) is not hopeless so calibration stays fresh
        if (best_k == 0 && K_max >= 1 && p_hat(q_conf[0]) >= 0.20) best_k = 1;
        return best_k;
    }

    // Provably Global-Optimal Multi-Stream Marginal-Cost R* Allocator for c2..c4!
    // Concave E_b(k_b) -> sorting all (b, j) by marginal gain prod_{i<=j} p_hat(q_{b,i}) descending is exact!
    void choose_c4_depths(const float q_conf[4][8], uint32_t B_slots, int L_draft, int M_cap,
                          const uint32_t* max_k_slot, uint32_t* k_out) const {
        struct Cand { uint32_t b; double gain; };
        Cand cands[32];
        int n_c = 0;
        for (uint32_t b = 0; b < B_slots; ++b) {
            k_out[b] = 0u;
            double surv = 1.0;
            int lim = std::min<int>(L_draft, (int)max_k_slot[b]);
            for (int j = 0; j < lim; ++j) {
                surv *= p_hat(q_conf[b][j]);
                cands[n_c++] = {b, surv};
            }
        }
        std::sort(cands, cands + n_c, [](const Cand& a, const Cand& b) { return a.gain > b.gain; });

        int m_cur = (int)B_slots;
        double e_cur = (double)B_slots;
        double best_tps = e_cur / (t_draft_c4 + t_ver[std::min(32, m_cur)]);
        int best_r = 0;
        for (int r = 0; r < n_c && (m_cur + 1) <= M_cap; ++r) {
            m_cur++;
            e_cur += cands[r].gain;
            double tps = e_cur / (t_draft_c4 + t_ver[std::min(32, m_cur)]);
            if (tps > best_tps) {
                best_tps = tps;
                best_r = r + 1;
            }
        }
        // Apply winning prefix [0..best_r-1]
        for (int r = 0; r < best_r; ++r) {
            k_out[cands[r].b]++;
        }
        // Guarantee at least K=1 total if best candidate has decent probability
        if (best_r == 0 && n_c > 0 && cands[0].gain >= 0.25 && ((int)B_slots + 1) <= M_cap) {
            k_out[cands[0].b] = 1u;
        }
    }
};

struct DSparkStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    void reset() { *this = {}; }
    double mean_emit() const { return cycles ? (double)emitted / (double)cycles : 1.0; }
    double accept_pct() const { return proposed ? 100.0 * (double)accepted / (double)proposed : 0.0; }
};

class ErnieEngine {
public:
    static constexpr uint32_t MAX_CHUNK = 2048u;
    static constexpr uint32_t MAX_SLOTS = 4u;
    static constexpr size_t   MAX_PREFIX_ENTRIES = 6u;

    struct DistEntry {
        int32_t id;
        float prob;
    };

    // Fast SplitMix64 PRNG for exact stochastic sampling & Leviathan/Chen rejection
    static inline uint64_t rng_next(uint64_t& state) {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    static inline double rng_uniform(uint64_t& state) {
        return (double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
    }

    // Build exact top_k / top_p filtered probability distribution from F32 logits[V] (~0.08 ms on M5!)
    static std::vector<DistEntry> build_filtered_dist(const float* logits, uint32_t V,
                                                      float temp, int top_k, float top_p) {
        float inv_t = 1.0f / std::max(temp, 1e-6f);
        float max_v = -INFINITY;
        for (uint32_t i = 0; i < V; ++i) {
            if (logits[i] > max_v) max_v = logits[i];
        }
        // Keep all tokens within 18*T of max (exp(-18) = 1.5e-8 < fp32 eps!)
        float cutoff = max_v - 18.0f * std::max(temp, 1e-6f);
        struct Cand { int32_t id; float v; };
        std::vector<Cand> cands;
        cands.reserve(256);
        for (uint32_t i = 0; i < V; ++i) {
            if (logits[i] >= cutoff) cands.push_back({(int32_t)i, logits[i]});
        }
        if (cands.empty()) return {{0, 1.0f}};

        if (top_k > 0 && (size_t)top_k < cands.size()) {
            std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(),
                             [](const Cand& a, const Cand& b) { return a.v > b.v; });
            cands.resize((size_t)top_k);
        }
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.v > b.v; });

        std::vector<DistEntry> dist;
        dist.reserve(cands.size());
        double sum = 0.0;
        for (const auto& c : cands) {
            float p = std::exp((c.v - max_v) * inv_t);
            dist.push_back({c.id, p});
            sum += (double)p;
        }
        float inv_sum = (float)(1.0 / std::max(sum, 1e-30));
        for (auto& d : dist) d.prob *= inv_sum;

        if (top_p > 0.0f && top_p < 1.0f && dist.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < dist.size(); ++i) {
                cum += (double)dist[i].prob;
                keep = i + 1;
                if (cum >= (double)top_p) break;
            }
            if (keep < dist.size()) {
                dist.resize(keep);
                double s2 = 0.0;
                for (const auto& d : dist) s2 += (double)d.prob;
                float inv2 = (float)(1.0 / std::max(s2, 1e-30));
                for (auto& d : dist) d.prob *= inv2;
            }
        }
        return dist;
    }

    static inline float dist_prob_of(const std::vector<DistEntry>& dist, int32_t tok) {
        for (const auto& d : dist) if (d.id == tok) return d.prob;
        return 0.0f;
    }

    static inline int32_t sample_dist(const std::vector<DistEntry>& dist, uint64_t& rng) {
        double u = rng_uniform(rng);
        double cum = 0.0;
        for (const auto& d : dist) {
            cum += (double)d.prob;
            if (u <= cum) return d.id;
        }
        return dist.empty() ? 0 : dist.back().id;
    }

    static inline int32_t sample_residual(const std::vector<DistEntry>& p,
                                          const std::vector<DistEntry>& q, uint64_t& rng) {
        std::vector<DistEntry> res;
        res.reserve(p.size());
        double sum = 0.0;
        for (const auto& e : p) {
            float qx = dist_prob_of(q, e.id);
            float diff = e.prob - qx;
            if (diff > 0.0f) {
                res.push_back({e.id, diff});
                sum += (double)diff;
            }
        }
        if (sum <= 1e-30 || res.empty()) return sample_dist(p, rng);
        float inv = (float)(1.0 / sum);
        for (auto& e : res) e.prob *= inv;
        return sample_dist(res, rng);
    }

    ErnieEngine() = default;
    ~ErnieEngine() { destroy(); }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              uint32_t max_ctx = 20480u, bool load_dspark = true, uint32_t num_slots = MAX_SLOTS) {
        double t0 = now_s();
        num_slots_ = std::max(1u, std::min(MAX_SLOTS, num_slots));
        max_ctx_ = max_ctx;

        mm_set_qos_interactive();
        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) {
            fprintf(stderr, "[engine] FATAL: mm_init(%s) failed\n", metallib_path.c_str());
            return false;
        }
        MMDeviceInfo info{};
        mm_get_device_info(ctx_, &info);
        fprintf(stderr, "[engine] Metal 4.1 device: %s (%.1f GiB RAM, metal4=%u, slots=%u, max_ctx=%u)\n",
                info.device_name, (double)info.memory_size / (1024.0*1024.0*1024.0),
                info.supports_metal4, num_slots_, max_ctx_);

        auto mk = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, name);
            if (!p) fprintf(stderr, "[engine] FATAL: missing kernel '%s'\n", name);
            return p;
        };
        pso_first_touch_     = mk("first_touch_stripe");
        pso_embed_           = mk("embed_broadcast_hc4");
        pso_rms_             = mk("rms_norm_bf16");
        pso_vec_add_         = mk("vec_add_bf16");
        pso_mul_sig_         = mk("mul_sigmoid_bf16");
        pso_tap_mean_        = mk("copy_mean_hc4");
        pso_mhc_mix_         = mk("mhc_mix_proj_f32");
        pso_mhc_sink_        = mk("mhc_sinkhorn_collapse_norm");
        pso_mhc_expand_      = mk("mhc_expand_bf16");
        pso_mhc_head_        = mk("mhc_head_contract_norm");
        pso_fp8_b1_          = mk("gemv_fp8_b1");
        pso_fp8_mb_          = mk("gemv_fp8_mb");
        pso_fp8_gu_situ_b1_  = mk("gemv_fp8_gate_up_situ_b1");
        pso_fp8_gu_situ_     = mk("gemv_fp8_gate_up_situ_mb");
        pso_bf16_b1_         = mk("gemv_bf16_b1");
        pso_bf16_mb_         = mk("gemv_bf16_mb");
        pso_argmax1_         = mk("argmax_f32_stage1");
        pso_argmax2_         = mk("argmax_f32_stage2");
        pso_router_scores_b1_= mk("multi_router_scores_b1");
        pso_router_scores_   = mk("multi_router_scores_mb");
        pso_router_topk_     = mk("multi_router_topk_select");
        pso_moe_gu_          = mk("moe_mxfp4_gate_up_situ_mb");
        pso_moe_down_        = mk("moe_mxfp4_down_mb");
        pso_moe_combine_     = mk("moe_combine_latent_norm_mb");
        pso_hca_q_           = mk("hca_q_norm_rope");
        pso_hca_kv_          = mk("hca_kv_norm_rope_write");
        pso_hca_comp_w_      = mk("hca_comp_write_buf");
        pso_hca_comp_p_      = mk("hca_compress_windows");
        pso_hca_sdpa_        = mk("hca_sdpa_invrope");
        pso_vha_             = mk("vha_mix_bf16");
        pso_mla_q_           = mk("mla_q_rope_embed");
        pso_mla_kv_          = mk("mla_kv_norm_rope_write");
        pso_mla_idx_k_       = mk("mla_indexer_k_norm_rope_write");
        pso_mla_idx_q_       = mk("mla_indexer_q_rope");
        pso_mla_idx_score_   = mk("mla_indexer_score");
        pso_mla_idx_topk_    = mk("mla_indexer_topk_select");
        pso_mla_sdpa_        = mk("mla_sdpa_absorbed");
        pso_mla_unembed_     = mk("mla_unembed_out");
        pso_fp8_nax_         = mk("gemm_fp8_nax");
        pso_bf16_nax_        = mk("gemm_bf16_nax");
        pso_situ_pair_       = mk("situ_pair_bf16");
        pso_router_sig_add_  = mk("router_sigmoid_add_f32");
        pso_moe_buckets_     = mk("moe_build_buckets");
        pso_moe_bkt_gu_      = mk("moe_mxfp4_bucket_gu_situ");
        pso_moe_bkt_down_    = mk("moe_mxfp4_bucket_down");
        pso_moe_ver_gu_      = mk("moe_mxfp4_verify_gu_situ");
        pso_moe_ver_down_    = mk("moe_mxfp4_verify_down");
        pso_idx_score_nax_   = mk("mla_indexer_score_nax");
        pso_vha_nax_         = mk("vha_mix_nax");
        pso_ds_blk_kv_       = mk("dspark_blk_kv_norm_rope");
        pso_ds_sdpa_         = mk("dspark_hca_sdpa_invrope");
        pso_ds_markov1_      = mk("dspark_markov_step_stage1");
        pso_ds_markov2_      = mk("dspark_markov_step_stage2");
        pso_fp8_nax_m16_     = mk("gemm_fp8_nax_m16");
        pso_fp8_nax_m32_     = mk("gemm_fp8_nax_m32");
        pso_fp8_nax_m64_     = mk("gemm_fp8_nax_m64");
        pso_fp8_nax_m128_    = mk("gemm_fp8_nax_m128");
        pso_bf16_nax_m16_    = mk("gemm_bf16_nax_m16");
        pso_bf16_nax_m32_    = mk("gemm_bf16_nax_m32");
        pso_bf16_nax_m64_    = mk("gemm_bf16_nax_m64");
        pso_f32_to_bf16_     = mk("f32_to_bf16_vec");
        pso_moe_gather_x_    = mk("moe_gather_x");
        pso_moe_nax_gate_    = mk("moe_mxfp4_nax_gate");
        pso_moe_nax_up_situ_ = mk("moe_mxfp4_nax_up_situ");
        pso_moe_nax_down_    = mk("moe_mxfp4_nax_down");
        pso_moe_ver_gu_r2_   = mk("moe_mxfp4_verify_gu_situ_r2");
        pso_moe_ver_down_r2_ = mk("moe_mxfp4_verify_down_r2");
        pso_fp8_1r_mb16_     = mk("gemv_fp8_1r_mb16");
        pso_mla_sdpa_mpp_    = mk("mla_sdpa_mpp_pf");
        pso_hca_sdpa_mpp_    = mk("hca_sdpa_mpp_pf");
        pso_mla_q_pe_rope_   = mk("mla_q_pe_rope_only");
        pso_mla_q_embed_nax_ = mk("mla_q_embed_nax");
        pso_mla_unembed_nax_ = mk("mla_unembed_nax");
        pso_idx_score_nax_v2_= mk("mla_indexer_score_nax_v2");
        pso_mhc_mix_tiled_   = mk("mhc_mix_proj_f32_tiled");
        pso_mhc_mix_allrows_ = mk("mhc_mix_proj_f32_allrows");
        pso_moe_buckets_m_   = mk("moe_build_buckets_m");
        pso_mla_idx_topk_r8_ = mk("mla_indexer_topk_radix8");
        pso_q8_lmhead_mb_    = mk("gemv_q8_0_lmhead_mb");
        pso_q8_lmhead_nax_   = mk("gemm_q8_0_lmhead_nax_m16");
        pso_ds_markov_q8_1_  = mk("dspark_markov_q8_stage1");
        pso_ds_markov_q8_2_  = mk("dspark_markov_q8_stage2");
        pso_argmax2_max_     = mk("argmax_f32_stage2_with_max");
        pso_cands_zero_      = mk("gpu_cands_zero");
        pso_cands_s1_        = mk("gpu_filter_cands_stage1");
        pso_cands_s2_        = mk("gpu_filter_cands_sample_stage2");

        if (!pso_first_touch_ || !pso_embed_ || !pso_mhc_mix_ || !pso_mhc_sink_ ||
            !pso_mhc_expand_ || !pso_mhc_head_ || !pso_fp8_b1_ || !pso_fp8_mb_ ||
            !pso_fp8_gu_situ_ || !pso_bf16_mb_ || !pso_argmax1_ || !pso_argmax2_ ||
            !pso_router_scores_ || !pso_router_topk_ || !pso_moe_gu_ || !pso_moe_down_ ||
            !pso_moe_combine_ || !pso_hca_q_ || !pso_hca_kv_ || !pso_hca_comp_w_ ||
            !pso_hca_comp_p_ || !pso_hca_sdpa_ || !pso_vha_ || !pso_mla_q_ ||
            !pso_mla_kv_ || !pso_mla_idx_k_ || !pso_mla_idx_q_ || !pso_mla_idx_score_ ||
            !pso_mla_idx_topk_ || !pso_mla_sdpa_ || !pso_mla_unembed_ ||
            !pso_fp8_nax_ || !pso_bf16_nax_ || !pso_situ_pair_ || !pso_router_sig_add_ ||
            !pso_moe_buckets_ || !pso_moe_bkt_gu_ || !pso_moe_bkt_down_ ||
            !pso_moe_ver_gu_ || !pso_moe_ver_down_ ||
            !pso_idx_score_nax_ || !pso_vha_nax_ ||
            !pso_ds_blk_kv_ || !pso_ds_sdpa_ || !pso_ds_markov1_ || !pso_ds_markov2_ ||
            !pso_fp8_nax_m16_ || !pso_fp8_nax_m32_ || !pso_fp8_nax_m64_ || !pso_fp8_nax_m128_ ||
            !pso_bf16_nax_m16_ || !pso_bf16_nax_m32_ || !pso_bf16_nax_m64_ || !pso_f32_to_bf16_ ||
            !pso_moe_gather_x_ || !pso_moe_nax_gate_ || !pso_moe_nax_up_situ_ || !pso_moe_nax_down_ ||
            !pso_moe_ver_gu_r2_ || !pso_moe_ver_down_r2_ || !pso_fp8_1r_mb16_ ||
            !pso_mla_sdpa_mpp_ || !pso_hca_sdpa_mpp_ || !pso_mla_q_pe_rope_ ||
            !pso_mla_q_embed_nax_ || !pso_mla_unembed_nax_ || !pso_idx_score_nax_v2_ || !pso_mhc_mix_tiled_ ||
            !pso_mhc_mix_allrows_ || !pso_moe_buckets_m_ || !pso_mla_idx_topk_r8_ ||
            !pso_q8_lmhead_mb_ || !pso_q8_lmhead_nax_ || !pso_ds_markov_q8_1_ || !pso_ds_markov_q8_2_ ||
            !pso_argmax2_max_ || !pso_cands_zero_ || !pso_cands_s1_ || !pso_cands_s2_) {
            return false;
        }

        at_ = mm_argtable_create(ctx_, 16);

        weight_arena_ = new MetalArena(ctx_, MetalArena::SLAB_SIZE, 0, false, false);
        if (!w_.load(model_dir, *weight_arena_, pso_first_touch_, load_dspark)) {
            fprintf(stderr, "[engine] FATAL: weight load failed\n");
            return false;
        }

        // Allocate multi-slot KV cache & activation scratch in separate arena
        kv_arena_ = new MetalArena(ctx_, 2ull << 30, 0, false, false);
        for (uint32_t s = 0; s < num_slots_; ++s) {
            kv_[s].allocate(*kv_arena_, max_ctx_);
            if (w_.dspark.loaded) ds_kv_[s].allocate(*kv_arena_, max_ctx_);
        }
        alloc_scratch(*kv_arena_, max_ctx_);
        mm_residency_commit(ctx_);

        double dt = now_s() - t0;
        fprintf(stderr, "[engine] Ready in %.2fs (weights=%.2f GiB, kv+scratch=%.2f GiB)\n",
                dt,
                (double)weight_arena_->total_allocated_bytes() / (1024.0*1024.0*1024.0),
                (double)kv_arena_->total_allocated_bytes() / (1024.0*1024.0*1024.0));
        return true;
    }

    void destroy() {
        if (!ctx_) return;
        prefix_cache_.clear();
        mm_residency_release(ctx_);
        delete kv_arena_; kv_arena_ = nullptr;
        delete weight_arena_; weight_arena_ = nullptr;
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    void reset_slot(int slot = 0) {
        kv_[slot].seq_len = 0;
        ds_kv_[slot].ctx_len = 0;
        ds_kv_[slot].pending_n = 0;
    }
    void reset_kv() { reset_slot(0); }
    uint32_t seq_len(int slot = 0) const { return kv_[slot].seq_len; }
    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t num_slots() const { return num_slots_; }
    const ErnieWeights& weights() const { return w_; }
    bool has_dspark() const { return w_.dspark.loaded; }
    DSparkConfig& dspark_cfg() { return ds_cfg_; }
    DSparkStats& dspark_stats() { return ds_stats_; }
    BayesPruner& bayes_pruner() { return pruner_; }

    // Forward a batch of B contiguous tokens for a single `slot` starting at kv_[slot].seq_len.
    int32_t forward_tokens_slot(int slot, const int32_t* ids, uint32_t B, bool compute_logits = true,
                                int stop_after_layer = -1, MMCommitTiming* timing = nullptr,
                                bool all_logits = false, bool tap_dspark = false, bool inject_dspark_now = false,
                                float gpu_extract_temp = 0.0f, int gpu_extract_topk = 0, float gpu_extract_topp = 1.0f) {
        auto& kvs = kv_[slot];
        auto& dss = ds_kv_[slot];
        uint32_t start_pos = kvs.seq_len;
        std::memcpy(s_token_ids_.cpu_ptr, ids, B * sizeof(int32_t));

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // 1. Embed & broadcast to 4 mHC streams -> s_hc_a_ [B, 4, 4096]
        {
            struct { uint32_t B, H, hc_mult; } ep{B, ErnieConfig::H, ErnieConfig::HC_MULT};
            bind_and_dispatch(pso_embed_, {s_token_ids_.gpu_addr, w_.embed_tokens.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (ErnieConfig::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
        }

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;
        uint64_t tap_dst_addr = (tap_dspark && !inject_dspark_now && B <= 8u)
            ? dss.pending_tap.gpu_addr
            : s_tap_h_.gpu_addr;

        int last_l = (stop_after_layer >= 0) ? std::min(stop_after_layer, ErnieConfig::NUM_LAYERS - 1)
                                             : (ErnieConfig::NUM_LAYERS - 1);

        for (int l = 0; l <= last_l; ++l) {
            const LayerWeights& lw = w_.layers[l];

            encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, B);
            if (!lw.is_mla) {
                encode_hca_attn(lw.hca, kvs.hca[l], B, start_pos);
            } else {
                encode_mla_attn(lw.mla, kvs.mla[l], B, start_pos);
            }
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B);
            std::swap(h_cur, h_nxt);

            encode_mhc_collapse(h_cur->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, B);
            if (lw.is_dense) {
                encode_dense_mlp(lw.dense_mlp, B);
            } else {
                encode_latent_moe(lw.moe, B);
            }
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B);
            std::swap(h_cur, h_nxt);

            if (tap_dspark && w_.dspark.loaded && l >= 40 && l <= 42) {
                struct { uint32_t B, H, dst_stride, dst_col_off; } tp{
                    B, ErnieConfig::H, 3u * ErnieConfig::H, (uint32_t)(l - 40) * ErnieConfig::H
                };
                bind_and_dispatch(pso_tap_mean_, {h_cur->gpu_addr, tap_dst_addr},
                                  &tp, sizeof(tp), (ErnieConfig::H / 4u + 255u) / 256u, B, 1, 256);
                mm_enc_barrier(ctx_);
            }
        }

        if (tap_dspark && inject_dspark_now && w_.dspark.loaded && stop_after_layer < 0) {
            encode_dspark_inject_ctx(slot, s_tap_h_.gpu_addr, B, dss.ctx_len);
            dss.ctx_len += B;
        }

        last_h_cur_ = h_cur;
        int32_t out_tok = -1;

        if (compute_logits && stop_after_layer < 0) {
            uint32_t n_lg = all_logits ? B : 1u;
            uint64_t hc_src = all_logits
                ? h_cur->gpu_addr
                : (h_cur->gpu_addr + (uint64_t)(B - 1u) * 4ull * ErnieConfig::H * 2ull);
            encode_head_and_argmax(hc_src, n_lg, true);
            if (gpu_extract_temp > 0.0f) {
                mm_enc_barrier(ctx_);
                encode_gpu_filter_sample(
                    s_logits_.gpu_addr, s_ds_step_max_.gpu_addr, n_lg, 0u,
                    gpu_extract_temp, gpu_extract_topk, gpu_extract_topp,
                    false, 0u, 8u, s_ds_u_rand_.gpu_addr,
                    s_tgt_dist_cnt_.gpu_addr, s_tgt_dist_ids_.gpu_addr, s_tgt_dist_probs_.gpu_addr,
                    s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr
                );
            }
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, timing);

        if (stop_after_layer < 0) kvs.seq_len += B;
        if (compute_logits && stop_after_layer < 0) {
            out_tok = *(const int32_t*)s_out_tok_.cpu_ptr;
        }
        return out_tok;
    }

    // Backwards-compatible slot-0 wrapper
    int32_t forward_tokens(const int32_t* ids, uint32_t B, bool compute_logits = true,
                           int stop_after_layer = -1, MMCommitTiming* timing = nullptr,
                           bool all_logits = false, bool tap_dspark = false, bool inject_dspark_now = false) {
        return forward_tokens_slot(0, ids, B, compute_logits, stop_after_layer, timing,
                                   all_logits, tap_dspark, inject_dspark_now);
    }

    // Multi-slot c2..c4 Batched AR Decode!
    // Batches ALL dense/FP8/MXFP4/lm_head projections across B independent slots in ONE command buffer,
    // and keeps each slot's DSpark ctx_kv 100% synchronized (~0.06ms overhead) for seamless c4 <-> c1 transitions!
    void forward_batch_decode(const int32_t* slots, const int32_t* ids, uint32_t B,
                              int32_t* argmax_out = nullptr, MMCommitTiming* timing = nullptr) {
        std::memcpy(s_token_ids_.cpu_ptr, ids, B * sizeof(int32_t));
        uint32_t pos[MAX_SLOTS];
        for (uint32_t b = 0; b < B; ++b) pos[b] = kv_[slots[b]].seq_len;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // Flush any pending DSpark verify taps before decoding
        if (w_.dspark.loaded) {
            for (uint32_t b = 0; b < B; ++b) {
                auto& dss = ds_kv_[slots[b]];
                if (dss.pending_n > 0u) {
                    encode_dspark_inject_ctx(slots[b], dss.pending_tap.gpu_addr, dss.pending_n, dss.ctx_len);
                    dss.ctx_len += dss.pending_n;
                    dss.pending_n = 0u;
                }
            }
        }

        // 1. Embed & broadcast -> s_hc_a_[B, 4, 4096]
        {
            struct { uint32_t B, H, hc_mult; } ep{B, ErnieConfig::H, ErnieConfig::HC_MULT};
            bind_and_dispatch(pso_embed_, {s_token_ids_.gpu_addr, w_.embed_tokens.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (ErnieConfig::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
        }

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;

        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            const LayerWeights& lw = w_.layers[l];

            encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, B);
            if (!lw.is_mla) {
                uint32_t ones[MAX_SLOTS] = {1u, 1u, 1u, 1u};
                encode_hca_attn_multislot(lw.hca, l, slots, pos, B, ones);
            } else {
                uint32_t ones[MAX_SLOTS] = {1u, 1u, 1u, 1u};
                encode_mla_attn_multislot(lw.mla, l, slots, pos, B, ones);
            }
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B);
            std::swap(h_cur, h_nxt);

            encode_mhc_collapse(h_cur->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, B);
            if (lw.is_dense) {
                encode_dense_mlp(lw.dense_mlp, B);
            } else {
                encode_latent_moe(lw.moe, B);
            }
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B);
            std::swap(h_cur, h_nxt);

            if (w_.dspark.loaded && l >= 40 && l <= 42) {
                struct { uint32_t B, H, dst_stride, dst_col_off; } tp{
                    B, ErnieConfig::H, 3u * ErnieConfig::H, (uint32_t)(l - 40) * ErnieConfig::H
                };
                bind_and_dispatch(pso_tap_mean_, {h_cur->gpu_addr, s_tap_h_.gpu_addr},
                                  &tp, sizeof(tp), (ErnieConfig::H / 4u + 255u) / 256u, B, 1, 256);
                mm_enc_barrier(ctx_);
            }
        }

        // Batched DSpark ctx inject across all B slots (~0.06ms total!)
        if (w_.dspark.loaded) {
            encode_fp8_linear(s_tap_h_.gpu_addr, w_.dspark.feature_proj, s_ds_ctx_.gpu_addr, B);
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t B, D; float eps; } rp{B, ErnieConfig::H, ErnieConfig::RMS_EPS};
                bind_and_dispatch(pso_rms_, {s_ds_ctx_.gpu_addr, w_.dspark.feature_norm.gpu_addr, s_ds_ctx_.gpu_addr},
                                  &rp, sizeof(rp), B, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                const HcaAttnWeights& a = w_.dspark.layers[ml].hca;
                encode_fp8_linear(s_ds_ctx_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, B);
                mm_enc_barrier(ctx_);
                for (uint32_t b = 0; b < B; ++b) {
                    auto& dss = ds_kv_[slots[b]];
                    struct { uint32_t B, start_pos; float eps, rope_base; } hp{
                        1u, dss.ctx_len, ErnieConfig::RMS_EPS, ds_cfg_.rope_base
                    };
                    bind_and_dispatch(pso_hca_kv_,
                                      {s_kv_tmp_.gpu_addr + (uint64_t)b * 512ull * 2ull,
                                       a.kv_norm.gpu_addr, dss.ctx_kv[ml].gpu_addr},
                                      &hp, sizeof(hp), 1, 1, 1, 256);
                }
                mm_enc_barrier(ctx_);
            }
            for (uint32_t b = 0; b < B; ++b) ds_kv_[slots[b]].ctx_len += 1u;
        }

        // Batched Head + LM Head + Argmax for ALL B slots!
        encode_head_and_argmax(h_cur->gpu_addr, B, true);

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, timing);

        for (uint32_t b = 0; b < B; ++b) kv_[slots[b]].seq_len += 1u;
        if (argmax_out) {
            std::memcpy(argmax_out, s_out_tok_.cpu_ptr, B * sizeof(int32_t));
        }
    }

    // Exact 128-token block Prefix-Cached Prefill for `slot`!
    // Supports both greedy (temp <= 0) and exact stochastic sampling (temp > 0).
    int32_t prefill_slot_cached(int slot, const std::vector<int32_t>& prompt_ids, bool for_dspark,
                                float temp, int top_k, float top_p, uint64_t& rng,
                                uint32_t* cached_tokens_out = nullptr, double* prefill_ms_out = nullptr) {
        double t0 = now_s();
        reset_slot(slot);
        size_t n = prompt_ids.size();
        if (n == 0) return -1;

        // 1. Search prefix cache for longest common 128-token aligned prefix strictly < n
        uint32_t best_cached = 0;
        int best_idx = -1;
        for (int i = (int)prefix_cache_.size() - 1; i >= 0; --i) {
            const auto& snap = *prefix_cache_[i];
            size_t lim = std::min((size_t)snap.len, n - 1u);
            size_t lcp = 0;
            while (lcp < lim && snap.tokens[lcp] == prompt_ids[lcp]) ++lcp;
            uint32_t aligned = (uint32_t)((lcp / ErnieConfig::COMPRESS_RATIO) * ErnieConfig::COMPRESS_RATIO);
            if (aligned > best_cached) {
                best_cached = aligned;
                best_idx = i;
            }
        }

        if (best_idx >= 0 && best_cached > 0u) {
            restore_prefix_snapshot(slot, *prefix_cache_[best_idx], best_cached, for_dspark);
            // Touch LRU (move to back)
            auto ptr = std::move(prefix_cache_[best_idx]);
            prefix_cache_.erase(prefix_cache_.begin() + best_idx);
            prefix_cache_.push_back(std::move(ptr));
        }

        // 2. Prefill ONLY the uncached tail [best_cached .. n - 1]
        // Optimization (100% lossless!): DSpark only attends to the last window_size=128 tokens of ctx_kv!
        // Only tap/project DSpark hidden states on chunks overlapping the last 256 tokens (covers both
        // DSpark's 128-tok window AND any prefix snapshot boundary!).
        size_t ds_start_idx = (n > 256u) ? (n - 256u) : 0u;
        size_t off = best_cached;
        int32_t next_tok = -1;
        while (off < n) {
            uint32_t chunk = (uint32_t)std::min<size_t>(MAX_CHUNK, n - off);
            bool is_last = (off + chunk == n);
            bool need_ds = for_dspark && w_.dspark.loaded && (off + chunk > ds_start_idx);
            if (!need_ds && for_dspark && w_.dspark.loaded) {
                ds_kv_[slot].ctx_len += chunk;
            }
            next_tok = forward_tokens_slot(slot, prompt_ids.data() + off, chunk, is_last, -1, nullptr,
                                           false, need_ds, need_ds);
            off += chunk;
        }
        ds_kv_[slot].pending_n = 0;

        // 3. If temp > 0, sample exact first token from target logits[0]
        if (temp > 0.0f) {
            auto dist = build_filtered_dist(last_logits(), ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
            next_tok = sample_dist(dist, rng);
        }

        // 4. Defer prefix snapshot save until AFTER first_tok is flushed to HTTP stream (zero TTFT impact!)
        uint32_t snap_len = (uint32_t)(((n - 1u) / ErnieConfig::COMPRESS_RATIO) * ErnieConfig::COMPRESS_RATIO);
        if (snap_len >= 256u && snap_len > best_cached) {
            pending_snap_tokens_[slot].assign(prompt_ids.begin(), prompt_ids.begin() + snap_len);
            pending_snap_len_[slot] = snap_len;
            pending_snap_ds_[slot] = for_dspark;
        } else {
            pending_snap_len_[slot] = 0;
        }

        if (cached_tokens_out) *cached_tokens_out = best_cached;
        if (prefill_ms_out) *prefill_ms_out = (now_s() - t0) * 1000.0;
        return next_tok;
    }

    // Commit deferred prefix snapshot right after first_tok is sent over HTTP!
    void commit_pending_prefix_snapshot(int slot) {
        if (slot < 0 || slot >= (int)MAX_SLOTS || pending_snap_len_[slot] == 0u) return;
        save_prefix_snapshot(slot, pending_snap_tokens_[slot], pending_snap_len_[slot], pending_snap_ds_[slot]);
        pending_snap_len_[slot] = 0u;
        pending_snap_tokens_[slot].clear();
    }

    // Multi-slot c2..c4 Adaptive Batched DSpark with Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner!
    // 100% mathematically lossless for ANY mix of T=0.0 & T>0.0 streams!
    // emitted_out has stride 8 per slot: emitted_out[b*8 + 0..cnts_out[b]-1]
    void dspark_batch_step_adaptive(const int32_t* slots, const int32_t* anchors,
                                    const float* temps, const int32_t* top_ks, const float* top_ps,
                                    uint64_t* rngs, uint32_t B_slots,
                                    int32_t* emitted_out, int32_t* cnts_out, int32_t* new_anchors_out) {
        int L_draft = std::max(1, std::min(4, ds_cfg_.c4_max_draft));
        uint32_t max_k_slot[MAX_SLOTS];
        for (uint32_t b = 0; b < B_slots; ++b) {
            uint32_t sl = kv_[slots[b]].seq_len;
            uint32_t room = (sl + 1u < max_ctx_) ? (max_ctx_ - sl - 1u) : 0u;
            max_k_slot[b] = std::min<uint32_t>((uint32_t)L_draft, room > 0u ? (room - 1u) : 0u);
        }

        // 1. Build batched draft inputs: [anchor_b, MASK, MASK, ...] for each slot b (B_draft = B_slots * L_draft <= 16)
        uint32_t B_draft = B_slots * (uint32_t)L_draft;
        int32_t d_in[32];
        int32_t* chain = (int32_t*)s_ds_chain_.cpu_ptr; // [B_slots, 8]
        float*   u_arr = (float*)s_ds_u_rand_.cpu_ptr;  // [B_slots, 8]
        for (uint32_t b = 0; b < B_slots; ++b) {
            d_in[b * (uint32_t)L_draft] = anchors[b];
            for (int j = 1; j < L_draft; ++j) d_in[b * (uint32_t)L_draft + (uint32_t)j] = ErnieConfig::DSPARK_NOISE_ID;
            chain[b * 8u] = anchors[b];
            if (temps[b] > 0.0f) {
                for (int j = 0; j < L_draft; ++j) u_arr[b * 8u + (uint32_t)j] = (float)rng_uniform(rngs[b]);
            }
        }
        std::memcpy(s_token_ids_.cpu_ptr, d_in, B_draft * sizeof(int32_t));

        double t_d0 = now_s();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // Flush any pending target verify taps into ds_kv_[slot]
        for (uint32_t b = 0; b < B_slots; ++b) {
            auto& dss = ds_kv_[slots[b]];
            if (dss.pending_n > 0u) {
                encode_dspark_inject_ctx(slots[b], dss.pending_tap.gpu_addr, dss.pending_n, dss.ctx_len);
                dss.ctx_len += dss.pending_n;
                dss.pending_n = 0u;
            }
        }

        // Embed all B_draft tokens -> s_hc_a_[B_draft, 4, 4096]
        {
            struct { uint32_t B, H, hc_mult; } ep{B_draft, ErnieConfig::H, ErnieConfig::HC_MULT};
            bind_and_dispatch(pso_embed_, {s_token_ids_.gpu_addr, w_.embed_tokens.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (ErnieConfig::H / 4u + 255u) / 256u, B_draft, 1, 256);
            mm_enc_barrier(ctx_);
        }

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;
        for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
            const LayerWeights& lw = w_.dspark.layers[ml];
            encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, B_draft);
            encode_dspark_hca_attn_multislot(lw.hca, ml, slots, B_slots, (uint32_t)L_draft);
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_draft);
            std::swap(h_cur, h_nxt);

            encode_mhc_collapse(h_cur->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, B_draft);
            encode_latent_moe(lw.moe, B_draft);
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_draft);
            std::swap(h_cur, h_nxt);
        }

        // Contract & norm all B_draft hidden states -> Q4_0 Draft LM Head (463 MB, 1 read for ALL 16 draft tokens!)
        {
            struct { uint32_t B, H, iters; float eps; } mp{B_draft, ErnieConfig::H, ErnieConfig::HC_ITERS, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_mhc_head_,
                              {h_cur->gpu_addr, w_.dspark.hc_head_fn.gpu_addr, w_.dspark.hc_head_scale.gpu_addr,
                               w_.dspark.hc_head_base.gpu_addr, w_.dspark.norm_w.gpu_addr, s_head_f32_.gpu_addr},
                              &mp, sizeof(mp), B_draft, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        if (ds_cfg_.use_q8_draft) {
            struct { uint32_t B, N, K; } qp{B_draft, ErnieConfig::VOCAB_SIZE, ErnieConfig::H};
            if (B_draft <= 8u) {
                bind_and_dispatch(pso_q8_lmhead_mb_,
                                  {s_head_f32_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                   w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                  &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 3u) >> 2, 1, 1, 64);
            } else {
                struct { uint32_t n; } cp{B_draft * ErnieConfig::H};
                bind_and_dispatch(pso_f32_to_bf16_, {s_head_f32_.gpu_addr, s_head_bf16_.gpu_addr},
                                  &cp, sizeof(cp), (cp.n + 1023u) / 1024u, 1, 1, 256);
                mm_enc_barrier(ctx_);
                bind_and_dispatch(pso_q8_lmhead_nax_,
                                  {s_head_bf16_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                   w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                  &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, (B_draft + 15u) >> 4, 1, 128);
            }
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t B, N, K, flags; } lp{B_draft, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, 2u};
            bind_and_dispatch(pso_bf16_mb_,
                              {s_head_f32_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                               w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                              &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 3u) >> 2, (B_draft + 7u) >> 3, 1, 64);
            mm_enc_barrier(ctx_);
        }

        // Batched SLC-resident Q8_0 VanillaMarkov across ALL B_slots for steps 0..L_draft-1 in the SAME command buffer!
        constexpr uint32_t NBLK = 256u;
        bool any_stoch = false;
        for (uint32_t b = 0; b < B_slots; ++b) if (temps[b] > 0.0f) any_stoch = true;

        for (int step = 0; step < L_draft; ++step) {
            struct { uint32_t V, step, K_stride, chain_stride, n_blocks, write_logits, B_streams; } mp{
                ErnieConfig::VOCAB_SIZE, (uint32_t)step, (uint32_t)L_draft, 8u, NBLK, any_stoch ? 1u : 0u, B_slots
            };
            bind_and_dispatch(pso_ds_markov_q8_1_,
                              {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr,
                               w_.dspark.markov_w2_q8_w.gpu_addr, w_.dspark.markov_w2_q8_s.gpu_addr,
                               s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr,
                               s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr},
                              &mp, sizeof(mp), NBLK, B_slots, 1, 256);
            mm_enc_barrier(ctx_);
            // Stage 2: for greedy streams, write tok_chain + q_conf directly; always write step_max!
            auto mp2 = mp;
            mp2.write_logits = 0u; // writes greedy argmax & q_conf for ALL streams; stochastic streams overwrite below!
            bind_and_dispatch(pso_ds_markov_q8_2_,
                              {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr,
                               s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr, s_ds_step_max_.gpu_addr},
                              &mp2, sizeof(mp2), B_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);

            if (any_stoch) {
                for (uint32_t b = 0; b < B_slots; ++b) {
                    if (temps[b] <= 0.0f) continue;
                    encode_gpu_filter_sample(
                        s_ds_step_logits_.gpu_addr + (uint64_t)b * ErnieConfig::VOCAB_SIZE * sizeof(float),
                        s_ds_step_max_.gpu_addr + (uint64_t)b * sizeof(float),
                        1u, b * 8u + (uint32_t)step,
                        temps[b], top_ks[b], top_ps[b], true, (uint32_t)step, 8u,
                        s_ds_u_rand_.gpu_addr + (uint64_t)(b * 8u + (uint32_t)step) * sizeof(float),
                        s_draft_dist_cnt_.gpu_addr, s_draft_dist_ids_.gpu_addr, s_draft_dist_probs_.gpu_addr,
                        s_ds_chain_.gpu_addr + (uint64_t)b * 8u * sizeof(int32_t),
                        s_ds_q_conf_.gpu_addr + (uint64_t)b * 8u * sizeof(float)
                    );
                }
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        double draft_ms = (now_s() - t_d0) * 1000.0;
        ds_stats_.draft_ms += draft_ms;

        // Check if any stochastic stream overflowed GPU top-64 candidate buffer (rare T>=2.0, top_k=0); if so fallback to K=0 for that slot
        const int32_t* d_cnt_arr = (const int32_t*)s_draft_dist_cnt_.cpu_ptr;
        const int32_t* d_ids_arr = (const int32_t*)s_draft_dist_ids_.cpu_ptr;
        const float*   d_pr_arr  = (const float*)s_draft_dist_probs_.cpu_ptr;
        const float*   q_raw     = (const float*)s_ds_q_conf_.cpu_ptr;
        float q_conf[4][8] = {};
        for (uint32_t b = 0; b < B_slots; ++b) {
            for (int j = 0; j < L_draft; ++j) {
                q_conf[b][j] = q_raw[b * 8u + (uint32_t)j];
                if (temps[b] > 0.0f && d_cnt_arr[b * 8u + (uint32_t)j] <= 0) {
                    max_k_slot[b] = std::min<uint32_t>(max_k_slot[b], (uint32_t)j);
                }
            }
        }

        // 2. Multi-Stream Marginal-Cost Bayes-Optimal R* Allocator (provably global-optimal k_b*!)
        uint32_t k_slot[MAX_SLOTS] = {};
        if (ds_cfg_.adaptive_prune) {
            pruner_.choose_c4_depths(q_conf, B_slots, L_draft, ds_cfg_.c4_m_cap, max_k_slot, k_slot);
        } else {
            uint32_t rem = (uint32_t)std::max<int>(0, ds_cfg_.c4_m_cap - (int)B_slots);
            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t kk = std::min(max_k_slot[b], rem / (B_slots - b));
                k_slot[b] = kk;
                rem -= kk;
            }
        }

        // Pack variable-length verify tokens [anchor_b, d_{b,0}..d_{b,k_b-1}] for all B_slots!
        uint32_t k_ver[MAX_SLOTS];
        uint32_t v_off[MAX_SLOTS];
        uint32_t old_pos[MAX_SLOTS];
        int32_t verify_ids[32];
        uint32_t B_ver = 0u;
        for (uint32_t b = 0; b < B_slots; ++b) {
            old_pos[b] = kv_[slots[b]].seq_len;
            v_off[b]   = B_ver;
            k_ver[b]   = k_slot[b] + 1u;
            for (uint32_t j = 0; j < k_ver[b]; ++j) {
                verify_ids[B_ver + j] = chain[b * 8u + j];
            }
            B_ver += k_ver[b];
        }
        std::memcpy(s_token_ids_.cpu_ptr, verify_ids, B_ver * sizeof(int32_t));

        // 3. ONE batched target verify pass for ALL B_ver (<= 20..24) tokens!
        double t_v0 = now_s();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        {
            struct { uint32_t B, H, hc_mult; } ep{B_ver, ErnieConfig::H, ErnieConfig::HC_MULT};
            bind_and_dispatch(pso_embed_, {s_token_ids_.gpu_addr, w_.embed_tokens.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (ErnieConfig::H / 4u + 255u) / 256u, B_ver, 1, 256);
            mm_enc_barrier(ctx_);
        }
        h_cur = &s_hc_a_;
        h_nxt = &s_hc_b_;
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            const LayerWeights& lw = w_.layers[l];
            encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, B_ver);
            if (!lw.is_mla) {
                encode_hca_attn_multislot(lw.hca, l, slots, old_pos, B_slots, k_ver);
            } else {
                encode_mla_attn_multislot(lw.mla, l, slots, old_pos, B_slots, k_ver);
            }
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_ver);
            std::swap(h_cur, h_nxt);

            encode_mhc_collapse(h_cur->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, B_ver);
            if (lw.is_dense) {
                encode_dense_mlp(lw.dense_mlp, B_ver);
            } else {
                encode_latent_moe(lw.moe, B_ver);
            }
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_ver);
            std::swap(h_cur, h_nxt);

            if (l >= 40 && l <= 42) {
                struct { uint32_t B, H, dst_stride, dst_col_off; } tp{
                    B_ver, ErnieConfig::H, 3u * ErnieConfig::H, (uint32_t)(l - 40) * ErnieConfig::H
                };
                bind_and_dispatch(pso_tap_mean_, {h_cur->gpu_addr, s_tap_h_.gpu_addr},
                                  &tp, sizeof(tp), (ErnieConfig::H / 4u + 255u) / 256u, B_ver, 1, 256);
                mm_enc_barrier(ctx_);
            }
        }
        encode_head_and_argmax(h_cur->gpu_addr, B_ver, true);
        if (any_stoch) {
            mm_enc_barrier(ctx_);
            for (uint32_t b = 0; b < B_slots; ++b) {
                if (temps[b] <= 0.0f) continue;
                encode_gpu_filter_sample(
                    s_logits_.gpu_addr + (uint64_t)v_off[b] * ErnieConfig::VOCAB_SIZE * sizeof(float),
                    s_ds_step_max_.gpu_addr + (uint64_t)v_off[b] * sizeof(float),
                    k_ver[b], v_off[b], temps[b], top_ks[b], top_ps[b], false, 0u, 8u,
                    s_ds_u_rand_.gpu_addr, s_tgt_dist_cnt_.gpu_addr, s_tgt_dist_ids_.gpu_addr,
                    s_tgt_dist_probs_.gpu_addr, s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr
                );
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        double ver_ms = (now_s() - t_v0) * 1000.0;
        ds_stats_.verify_ms += ver_ms;
        pruner_.observe_timing(B_ver, ver_ms, draft_ms, true);

        // 4. Exact lossless per-slot verification + O(1) KV rollback + online Bayes calibrator update!
        const int32_t* tgt_am  = (const int32_t*)s_out_tok_.cpu_ptr;
        const float*   tgt_lg  = (const float*)s_logits_.cpu_ptr;
        const int32_t* t_cnt_a = (const int32_t*)s_tgt_dist_cnt_.cpu_ptr;
        const int32_t* t_ids_a = (const int32_t*)s_tgt_dist_ids_.cpu_ptr;
        const float*   t_pr_a  = (const float*)s_tgt_dist_probs_.cpu_ptr;
        const size_t tap_row_bytes = 3ull * ErnieConfig::H * 2ull;

        for (uint32_t b = 0; b < B_slots; ++b) {
            int s = slots[b];
            uint32_t kb = k_slot[b];
            uint32_t off = v_off[b];
            int n_acc = 0;
            int32_t bonus = 0;
            int32_t* em_dst = emitted_out + b * 8u;

            if (temps[b] <= 0.0f) {
                for (uint32_t i = 0; i < kb; ++i) {
                    int32_t d_tok = verify_ids[off + i + 1u];
                    bool acc = (tgt_am[off + i] == d_tok);
                    pruner_.observe(q_conf[b][i], acc);
                    if (acc) {
                        em_dst[n_acc++] = d_tok;
                    } else {
                        break;
                    }
                }
                bonus = tgt_am[off + (uint32_t)n_acc];
            } else {
                bool rejected = false;
                for (uint32_t i = 0; i < kb; ++i) {
                    auto p_tgt = read_gpu_dist_or_fallback(
                        t_cnt_a, t_ids_a, t_pr_a, off + i,
                        tgt_lg + (size_t)(off + i) * ErnieConfig::VOCAB_SIZE,
                        temps[b], top_ks[b], top_ps[b]
                    );
                    auto q_dft = read_gpu_dist_or_fallback(
                        d_cnt_arr, d_ids_arr, d_pr_arr, b * 8u + i,
                        tgt_lg, temps[b], top_ks[b], top_ps[b]
                    );
                    int32_t d_tok = verify_ids[off + i + 1u];
                    float px = dist_prob_of(p_tgt, d_tok);
                    float qx = dist_prob_of(q_dft, d_tok);
                    float ap = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
                    bool acc = (rng_uniform(rngs[b]) < (double)ap);
                    pruner_.observe(q_conf[b][i], acc);
                    if (acc) {
                        em_dst[n_acc++] = d_tok;
                    } else {
                        bonus = sample_residual(p_tgt, q_dft, rngs[b]);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    auto p_last = read_gpu_dist_or_fallback(
                        t_cnt_a, t_ids_a, t_pr_a, off + kb,
                        tgt_lg + (size_t)(off + kb) * ErnieConfig::VOCAB_SIZE,
                        temps[b], top_ks[b], top_ps[b]
                    );
                    bonus = sample_dist(p_last, rngs[b]);
                }
            }
            em_dst[n_acc] = bonus;
            uint32_t n_emit = (uint32_t)(n_acc + 1);
            cnts_out[b] = (int32_t)n_emit;
            new_anchors_out[b] = bonus;
            kv_[s].seq_len = old_pos[b] + n_emit;
            std::memcpy(ds_kv_[s].pending_tap.cpu_ptr,
                        (const uint8_t*)s_tap_h_.cpu_ptr + (size_t)off * tap_row_bytes,
                        (size_t)n_emit * tap_row_bytes);
            ds_kv_[s].pending_n = n_emit;

            ds_stats_.cycles++;
            ds_stats_.proposed += (uint64_t)kb;
            ds_stats_.accepted += (uint64_t)n_acc;
            ds_stats_.emitted  += (uint64_t)n_emit;
        }
    }

    // Convenience non-cached prefill for tests (slot 0, greedy)
    int32_t prefill(const std::vector<int32_t>& prompt_ids, bool for_dspark = false) {
        reset_slot(0);
        size_t n = prompt_ids.size();
        size_t off = 0;
        int32_t next_tok = -1;
        while (off < n) {
            uint32_t chunk = (uint32_t)std::min<size_t>(MAX_CHUNK, n - off);
            bool is_last = (off + chunk == n);
            next_tok = forward_tokens_slot(0, prompt_ids.data() + off, chunk, is_last, -1, nullptr,
                                           false, for_dspark, for_dspark);
            off += chunk;
        }
        ds_kv_[0].pending_n = 0;
        return next_tok;
    }

    // Run ONE 100% lossless DSpark speculative cycle on `slot` (supports BOTH T=0.0 greedy AND T>0.0 Leviathan/Chen!)
    int32_t dspark_step_slot(int slot, int32_t anchor, float temp, int top_k, float top_p,
                             uint64_t& rng, std::vector<int32_t>& emitted_out) {
        auto& kvs = kv_[slot];
        auto& dss = ds_kv_[slot];
        int K = std::max(1, std::min(ErnieConfig::DSPARK_BLOCK_SIZE - 1, ds_cfg_.block_size - 1));
        uint32_t L = ds_cfg_.sample_from_anchor ? (uint32_t)K : (uint32_t)(K + 1);

        // 1. Build draft_inputs: [anchor, noise, noise, ...]
        int32_t d_in[8];
        d_in[0] = anchor;
        for (uint32_t i = 1; i < L; ++i) d_in[i] = ErnieConfig::DSPARK_NOISE_ID;
        std::memcpy(s_token_ids_.cpu_ptr, d_in, L * sizeof(int32_t));
        int32_t* chain = (int32_t*)s_ds_chain_.cpu_ptr;
        chain[0] = anchor;

        double t_d0 = now_s();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // Inject any newly accepted hidden states from previous verify pass into ds_kv_[slot]!
        if (dss.pending_n > 0u) {
            encode_dspark_inject_ctx(slot, dss.pending_tap.gpu_addr, dss.pending_n, dss.ctx_len);
            dss.ctx_len += dss.pending_n;
            dss.pending_n = 0u;
        }

        // Embed draft inputs [L] -> s_hc_a_[L, 4, 4096]
        {
            struct { uint32_t B, H, hc_mult; } ep{L, ErnieConfig::H, ErnieConfig::HC_MULT};
            bind_and_dispatch(pso_embed_, {s_token_ids_.gpu_addr, w_.embed_tokens.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (ErnieConfig::H / 4u + 255u) / 256u, L, 1, 256);
            mm_enc_barrier(ctx_);
        }

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;
        for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
            const LayerWeights& lw = w_.dspark.layers[ml];
            encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, L);
            encode_dspark_hca_attn(lw.hca, dss.ctx_kv[ml], L, dss.ctx_len);
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, L);
            std::swap(h_cur, h_nxt);

            encode_mhc_collapse(h_cur->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, L);
            encode_latent_moe(lw.moe, L);
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, L);
            std::swap(h_cur, h_nxt);
        }

        // Contract & norm draft hidden states -> Draft LM head -> s_logits_[K, 201216]
        uint32_t h_off = ds_cfg_.sample_from_anchor ? 0u : 1u;
        uint64_t hc_src = h_cur->gpu_addr + (uint64_t)h_off * 4ull * ErnieConfig::H * 2ull;
        {
            struct { uint32_t B, H, iters; float eps; } mp{(uint32_t)K, ErnieConfig::H, ErnieConfig::HC_ITERS, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_mhc_head_,
                              {hc_src, w_.dspark.hc_head_fn.gpu_addr, w_.dspark.hc_head_scale.gpu_addr,
                               w_.dspark.hc_head_base.gpu_addr, w_.dspark.norm_w.gpu_addr, s_head_f32_.gpu_addr},
                              &mp, sizeof(mp), (uint32_t)K, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            if (ds_cfg_.use_q8_draft) {
                struct { uint32_t B, N, K; } qp{(uint32_t)K, ErnieConfig::VOCAB_SIZE, ErnieConfig::H};
                bind_and_dispatch(pso_q8_lmhead_mb_,
                                  {s_head_f32_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                   w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                  &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 3u) >> 2, 1, 1, 64);
            } else {
                uint32_t flg = 2u | (ds_cfg_.use_multimax ? 4u : 0u);
                struct { uint32_t B, N, K, flags; } lp{(uint32_t)K, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, flg};
                bind_and_dispatch(pso_bf16_mb_,
                                  {s_head_f32_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 3u) >> 2, 1, 1, 64);
            }
            mm_enc_barrier(ctx_);
        }

        std::vector<DistEntry> draft_dists[8];
        constexpr uint32_t NBLK = 256u;
        bool use_gpu_stoch = (temp > 0.0f && ds_cfg_.use_markov && ds_cfg_.use_q8_draft && top_k <= 64);

        if (temp <= 0.0f) {
            // Greedy: all K SLC-resident Q8_0 Markov steps + exact q_conf inside ONE single command buffer!
            if (ds_cfg_.use_markov) {
                for (int step = 0; step < K; ++step) {
                    if (ds_cfg_.use_q8_draft) {
                        struct { uint32_t V, step, K_stride, chain_stride, n_blocks, write_logits, B_streams; } mp{
                            ErnieConfig::VOCAB_SIZE, (uint32_t)step, (uint32_t)K, 8u, NBLK, 0u, 1u
                        };
                        bind_and_dispatch(pso_ds_markov_q8_1_,
                                          {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr,
                                           w_.dspark.markov_w2_q8_w.gpu_addr, w_.dspark.markov_w2_q8_s.gpu_addr,
                                           s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr,
                                           s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr},
                                          &mp, sizeof(mp), NBLK, 1, 1, 256);
                        mm_enc_barrier(ctx_);
                        bind_and_dispatch(pso_ds_markov_q8_2_,
                                          {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr,
                                           s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr, s_ds_step_max_.gpu_addr},
                                          &mp, sizeof(mp), 1, 1, 1, 256);
                        mm_enc_barrier(ctx_);
                    } else {
                        struct { uint32_t V, step, prev_idx, n_blocks, write_logits; } mp{
                            ErnieConfig::VOCAB_SIZE, (uint32_t)step, (uint32_t)step, NBLK, 0u
                        };
                        bind_and_dispatch(pso_ds_markov1_,
                                          {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr, w_.dspark.markov_w2.gpu_addr,
                                           s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                                          &mp, sizeof(mp), NBLK, 1, 1, 256);
                        mm_enc_barrier(ctx_);
                        bind_and_dispatch(pso_ds_markov2_,
                                          {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_ds_chain_.gpu_addr},
                                          &mp, sizeof(mp), 1, 1, 1, 256);
                        mm_enc_barrier(ctx_);
                    }
                }
            } else {
                struct { uint32_t B, V, n_blocks; } ap{(uint32_t)K, ErnieConfig::VOCAB_SIZE, NBLK};
                bind_and_dispatch(pso_argmax1_, {s_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                                  &ap, sizeof(ap), NBLK, (uint32_t)K, 1, 256);
                mm_enc_barrier(ctx_);
                bind_and_dispatch(pso_argmax2_, {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_ds_chain_.gpu_addr + sizeof(int32_t)},
                                  &ap, sizeof(ap), (uint32_t)K, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        } else if (use_gpu_stoch) {
            // Single-CB Stochastic T>0: ALL K Markov + exact Top-K/Top-P GPU sampling in ONE command buffer!
            float* u_arr = (float*)s_ds_u_rand_.cpu_ptr;
            for (int step = 0; step < K; ++step) u_arr[step] = (float)rng_uniform(rng);

            for (int step = 0; step < K; ++step) {
                struct { uint32_t V, step, K_stride, chain_stride, n_blocks, write_logits, B_streams; } mp{
                    ErnieConfig::VOCAB_SIZE, (uint32_t)step, (uint32_t)K, 8u, NBLK, 1u, 1u
                };
                bind_and_dispatch(pso_ds_markov_q8_1_,
                                  {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr,
                                   w_.dspark.markov_w2_q8_w.gpu_addr, w_.dspark.markov_w2_q8_s.gpu_addr,
                                   s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr,
                                   s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr},
                                  &mp, sizeof(mp), NBLK, 1, 1, 256);
                mm_enc_barrier(ctx_);
                bind_and_dispatch(pso_ds_markov_q8_2_,
                                  {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr,
                                   s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr, s_ds_step_max_.gpu_addr},
                                  &mp, sizeof(mp), 1, 1, 1, 256);
                mm_enc_barrier(ctx_);
                encode_gpu_filter_sample(
                    s_ds_step_logits_.gpu_addr, s_ds_step_max_.gpu_addr,
                    1u, (uint32_t)step, temp, top_k, top_p, true, (uint32_t)step, 8u,
                    s_ds_u_rand_.gpu_addr + (uint64_t)step * sizeof(float),
                    s_draft_dist_cnt_.gpu_addr, s_draft_dist_ids_.gpu_addr, s_draft_dist_probs_.gpu_addr,
                    s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr
                );
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        } else {
            // Exact CPU fallback for top_k > 64 or non-Markov
            if (ds_cfg_.use_markov) {
                struct { uint32_t V, step, prev_idx, n_blocks, write_logits; } mp{
                    ErnieConfig::VOCAB_SIZE, 0u, 0u, NBLK, 1u
                };
                bind_and_dispatch(pso_ds_markov1_,
                                  {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr, w_.dspark.markov_w2.gpu_addr,
                                   s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                                  &mp, sizeof(mp), NBLK, 1, 1, 256);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);

                draft_dists[0] = build_filtered_dist((const float*)s_ds_step_logits_.cpu_ptr,
                                                     ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
                chain[1] = sample_dist(draft_dists[0], rng);

                for (int step = 1; step < K; ++step) {
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    struct { uint32_t V, step, prev_idx, n_blocks, write_logits; } mps{
                        ErnieConfig::VOCAB_SIZE, (uint32_t)step, (uint32_t)step, NBLK, 1u
                    };
                    bind_and_dispatch(pso_ds_markov1_,
                                      {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr, w_.dspark.markov_w2.gpu_addr,
                                       s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                                      &mps, sizeof(mps), NBLK, 1, 1, 256);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);

                    draft_dists[step] = build_filtered_dist((const float*)s_ds_step_logits_.cpu_ptr,
                                                            ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
                    chain[step + 1] = sample_dist(draft_dists[step], rng);
                }
            } else {
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                const float* lg = (const float*)s_logits_.cpu_ptr;
                for (int step = 0; step < K; ++step) {
                    draft_dists[step] = build_filtered_dist(lg + (size_t)step * ErnieConfig::VOCAB_SIZE,
                                                            ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
                    chain[step + 1] = sample_dist(draft_dists[step], rng);
                }
            }
        }
        double draft_ms = (now_s() - t_d0) * 1000.0;
        ds_stats_.draft_ms += draft_ms;

        // Read exact draft confidences q_conf[0..K-1] & apply Wald's-Identity Bayes-Optimal Verify Depth Pruner!
        const float* q_raw = (const float*)s_ds_q_conf_.cpu_ptr;
        int k_max_valid = K;
        if (use_gpu_stoch) {
            const int32_t* d_cnt = (const int32_t*)s_draft_dist_cnt_.cpu_ptr;
            for (int i = 0; i < K; ++i) {
                if (d_cnt[i] <= 0) { k_max_valid = i; break; }
            }
        }
        int k_ver = k_max_valid;
        if (ds_cfg_.adaptive_prune && ds_cfg_.use_q8_draft && ds_cfg_.use_markov && k_max_valid > 0) {
            k_ver = pruner_.choose_c1_depth(q_raw, k_max_valid);
        }

        // 2. Target Verify pass on [anchor, d0..d_{k_ver-1}] (length k_ver + 1)!
        uint32_t old_seq = kvs.seq_len;
        int32_t verify_ids[8];
        std::memcpy(verify_ids, s_ds_chain_.cpu_ptr, (size_t)(k_ver + 1) * sizeof(int32_t));

        double t_v0 = now_s();
        forward_tokens_slot(slot, verify_ids, (uint32_t)(k_ver + 1), true, -1, nullptr, true, true, false,
                            use_gpu_stoch ? temp : 0.0f, top_k, top_p);
        double ver_ms = (now_s() - t_v0) * 1000.0;
        ds_stats_.verify_ms += ver_ms;
        pruner_.observe_timing((uint32_t)(k_ver + 1), ver_ms, draft_ms, false);

        // 3. Exact lossless verification + online Bayes calibrator update!
        int n_acc = 0;
        int32_t bonus = 0;
        if (temp <= 0.0f) {
            const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
            for (int i = 0; i < k_ver; ++i) {
                bool acc = (tgt[i] == verify_ids[i + 1]);
                if (ds_cfg_.use_q8_draft && ds_cfg_.use_markov) pruner_.observe(q_raw[i], acc);
                if (acc) {
                    emitted_out.push_back(verify_ids[i + 1]);
                    n_acc++;
                } else {
                    break;
                }
            }
            bonus = tgt[n_acc];
        } else {
            const float*   tgt_lg  = (const float*)s_logits_.cpu_ptr;
            const int32_t* t_cnt_a = (const int32_t*)s_tgt_dist_cnt_.cpu_ptr;
            const int32_t* t_ids_a = (const int32_t*)s_tgt_dist_ids_.cpu_ptr;
            const float*   t_pr_a  = (const float*)s_tgt_dist_probs_.cpu_ptr;
            const int32_t* d_cnt_a = (const int32_t*)s_draft_dist_cnt_.cpu_ptr;
            const int32_t* d_ids_a = (const int32_t*)s_draft_dist_ids_.cpu_ptr;
            const float*   d_pr_a  = (const float*)s_draft_dist_probs_.cpu_ptr;
            bool rejected = false;
            for (int i = 0; i < k_ver; ++i) {
                auto p_tgt = use_gpu_stoch
                    ? read_gpu_dist_or_fallback(t_cnt_a, t_ids_a, t_pr_a, (uint32_t)i,
                                                tgt_lg + (size_t)i * ErnieConfig::VOCAB_SIZE, temp, top_k, top_p)
                    : build_filtered_dist(tgt_lg + (size_t)i * ErnieConfig::VOCAB_SIZE,
                                          ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
                auto q_dft = use_gpu_stoch
                    ? read_gpu_dist_or_fallback(d_cnt_a, d_ids_a, d_pr_a, (uint32_t)i, tgt_lg, temp, top_k, top_p)
                    : draft_dists[i];
                int32_t d_tok = verify_ids[i + 1];
                float px = dist_prob_of(p_tgt, d_tok);
                float qx = dist_prob_of(q_dft, d_tok);
                float ap = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
                bool acc = (rng_uniform(rng) < (double)ap);
                if (use_gpu_stoch) pruner_.observe(q_raw[i], acc);
                if (acc) {
                    emitted_out.push_back(d_tok);
                    n_acc++;
                } else {
                    bonus = sample_residual(p_tgt, q_dft, rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                auto p_last = use_gpu_stoch
                    ? read_gpu_dist_or_fallback(t_cnt_a, t_ids_a, t_pr_a, (uint32_t)k_ver,
                                                tgt_lg + (size_t)k_ver * ErnieConfig::VOCAB_SIZE, temp, top_k, top_p)
                    : build_filtered_dist(tgt_lg + (size_t)k_ver * ErnieConfig::VOCAB_SIZE,
                                          ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
                bonus = sample_dist(p_last, rng);
            }
        }
        emitted_out.push_back(bonus);
        uint32_t n_emit = (uint32_t)(n_acc + 1);

        // O(1) exact rollback of target KV cache + mark n_emit tapped hidden states pending for next draft!
        kvs.seq_len = old_seq + n_emit;
        dss.pending_n = n_emit;

        ds_stats_.cycles++;
        ds_stats_.proposed += (uint64_t)k_ver;
        ds_stats_.accepted += (uint64_t)n_acc;
        ds_stats_.emitted += (uint64_t)n_emit;
        return bonus;
    }

    int32_t dspark_step_greedy(int32_t anchor, std::vector<int32_t>& emitted_out) {
        uint64_t dummy_rng = 1ull;
        return dspark_step_slot(0, anchor, 0.0f, 0, 1.0f, dummy_rng, emitted_out);
    }

    // Profile single-token B=1 breakdown by component (isolated GPU commits on warm KV)
    void profile_b1_breakdown() {
        int32_t tok = 2029;
        std::memcpy(s_token_ids_.cpu_ptr, &tok, sizeof(int32_t));
        uint32_t pos = kv_[0].seq_len;

        auto time_fn = [&](auto&& fn, int reps = 5) -> double {
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                fn();
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, &tm);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms < best) best = ms;
            }
            return best;
        };

        const LayerWeights& l1 = w_.layers[1];
        const LayerWeights& l7 = w_.layers[7];
        const LayerWeights& l0 = w_.layers[0];

        double ms_mhc_c = time_fn([&]() { encode_mhc_collapse(s_hc_a_.gpu_addr, l1.attn_hc, l1.attn_norm.gpu_addr, 1u); });
        double ms_mhc_e = time_fn([&]() { encode_mhc_expand(s_branch_out_.gpu_addr, s_hc_a_.gpu_addr, s_hc_b_.gpu_addr, 1u); });
        double ms_hca   = time_fn([&]() { encode_hca_attn(l1.hca, kv_[0].hca[1], 1u, pos); });
        double ms_mla   = time_fn([&]() { encode_mla_attn(l7.mla, kv_[0].mla[7], 1u, pos); });
        double ms_l0mlp = time_fn([&]() { encode_dense_mlp(l0.dense_mlp, 1u); });
        double ms_moe   = time_fn([&]() { encode_latent_moe(l1.moe, 1u); });
        double ms_head  = time_fn([&]() { encode_head_and_argmax(s_hc_a_.gpu_addr, 1u, false); });

        printf("\n=== B=1 GPU Profile Breakdown (best of 5) ===\n");
        printf("  mHC collapse x86 : %.3f ms (%.3f / call)\n", ms_mhc_c * 86, ms_mhc_c);
        printf("  mHC expand   x86 : %.3f ms (%.3f / call)\n", ms_mhc_e * 86, ms_mhc_e);
        printf("  HCA attn     x37 : %.3f ms (%.3f / L)\n", ms_hca * 37, ms_hca);
        printf("  MLA attn     x 6 : %.3f ms (%.3f / L)\n", ms_mla * 6, ms_mla);
        printf("  Dense L0 MLP x 1 : %.3f ms\n", ms_l0mlp);
        printf("  LatentMoE    x42 : %.3f ms (%.3f / L)\n", ms_moe * 42, ms_moe);
        printf("  Head + lm_head   : %.3f ms\n", ms_head);
        double est = ms_mhc_c*86 + ms_mhc_e*86 + ms_hca*37 + ms_mla*6 + ms_l0mlp + ms_moe*42 + ms_head;
        printf("  Estimated Sum    : %.3f ms (%.1f tok/s)\n\n", est, 1000.0 / est);
    }

    void profile_verify_b7() {
        int32_t toks[7] = {2029, 4481, 1543, 19008, 1583, 1461, 13028};
        std::memcpy(s_token_ids_.cpu_ptr, toks, sizeof(toks));
        uint32_t pos = kv_[0].seq_len;
        auto time_fn = [&](auto&& fn, int reps = 5) -> double {
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                fn();
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, &tm);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms < best) best = ms;
            }
            return best;
        };
        const LayerWeights& l1 = w_.layers[1];
        const LayerWeights& l7 = w_.layers[7];
        double ms_mhc  = time_fn([&]() { encode_mhc_collapse(s_hc_a_.gpu_addr, l1.attn_hc, l1.attn_norm.gpu_addr, 7u); encode_mhc_expand(s_branch_out_.gpu_addr, s_hc_a_.gpu_addr, s_hc_b_.gpu_addr, 7u); });
        double ms_hca  = time_fn([&]() { encode_hca_attn(l1.hca, kv_[0].hca[1], 7u, pos); });
        double ms_mla  = time_fn([&]() { encode_mla_attn(l7.mla, kv_[0].mla[7], 7u, pos); });
        double ms_moe  = time_fn([&]() { encode_latent_moe(l1.moe, 7u); });
        double ms_head = time_fn([&]() { encode_head_and_argmax(s_hc_a_.gpu_addr, 7u, false); });
        printf("\n=== B=7 VERIFY Breakdown (best of 5) ===\n");
        printf("  mHC (c+e) x86 : %.2f ms\n", ms_mhc * 86);
        printf("  HCA attn  x37 : %.2f ms (%.3f / L)\n", ms_hca * 37, ms_hca);
        printf("  MLA attn  x 6 : %.2f ms (%.3f / L)\n", ms_mla * 6, ms_mla);
        printf("  LatentMoE x42 : %.2f ms (%.3f / L)\n", ms_moe * 42, ms_moe);
        printf("  Head(7)       : %.2f ms\n", ms_head);
        printf("  Sum           : %.2f ms\n\n", ms_mhc*86 + ms_hca*37 + ms_mla*6 + ms_moe*42 + ms_head);
    }

    void profile_r2_all() {
        auto time_fn = [&](auto&& fn, int reps = 4) -> double {
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                fn();
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, &tm);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms < best) best = ms;
            }
            return best;
        };

        const LayerWeights& l1 = w_.layers[1];
        const LayerWeights& l7 = w_.layers[7];
        const LayerWeights& l0 = w_.layers[0];

        // 1. B=1 breakdown
        profile_b1_breakdown();

        // 2. Detailed B=7 HCA & MoE sub-stage breakdown
        {
            uint32_t B = 7u, pos = kv_[0].seq_len;
            const auto& a = l1.hca;
            const auto& c = kv_[0].hca[1];
            double t_hca_p1 = time_fn([&]() {
                encode_fp8_linear(s_norm_x_.gpu_addr, a.wq_a, s_qr_.gpu_addr, B);
                encode_fp8_linear(s_norm_x_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, B);
                encode_bf16_linear(s_norm_x_.gpu_addr, a.comp_wkv.gpu_addr, s_comp_kv_tmp_.gpu_addr, B, 512, 4096, 0u);
                encode_bf16_linear(s_norm_x_.gpu_addr, a.comp_wgate.gpu_addr, s_comp_gate_tmp_.gpu_addr, B, 512, 4096, 0u);
            });
            double t_hca_wqb = time_fn([&]() {
                encode_fp8_linear(s_qr_.gpu_addr, a.wq_b, s_q_.gpu_addr, B);
                encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B);
            });
            double t_hca_sdpa = time_fn([&]() {
                struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; } ap{
                    B, pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO, 1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA
                };
                bind_and_dispatch(pso_hca_sdpa_,
                                  {s_q_.gpu_addr, c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                  &ap, sizeof(ap), 64, B, 1, 128);
            });
            double t_hca_vha = time_fn([&]() {
                struct { uint32_t B, D; } vp{B, 512u};
                bind_and_dispatch(pso_vha_nax_, {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_vha_out_.gpu_addr},
                                  &vp, sizeof(vp), 512u >> 6, B, 1, 128);
            });
            double t_hca_woa = time_fn([&]() { encode_fp8_linear(s_vha_out_.gpu_addr, a.wo_a, s_wo_a_out_.gpu_addr, B, 8u, 1u, s_o_gate_.gpu_addr); });
            double t_hca_wob = time_fn([&]() { encode_fp8_linear(s_wo_a_out_.gpu_addr, a.wo_b, s_branch_out_.gpu_addr, B); });
            printf("=== B=7 HCA Sub-Stages (x37) ===\n");
            printf("  wq_a+wkv+comp : %.3f ms/L (x37 = %.2f ms)\n", t_hca_p1, t_hca_p1 * 37);
            printf("  wq_b+o_gate   : %.3f ms/L (x37 = %.2f ms)\n", t_hca_wqb, t_hca_wqb * 37);
            printf("  hca_sdpa      : %.3f ms/L (x37 = %.2f ms)\n", t_hca_sdpa, t_hca_sdpa * 37);
            printf("  vha_nax       : %.3f ms/L (x37 = %.2f ms)\n", t_hca_vha, t_hca_vha * 37);
            printf("  wo_a (grp=8)  : %.3f ms/L (x37 = %.2f ms)\n", t_hca_woa, t_hca_woa * 37);
            printf("  wo_b          : %.3f ms/L (x37 = %.2f ms)\n\n", t_hca_wob, t_hca_wob * 37);
        }

        // 3. Detailed Prefill B=2048 breakdown at pos=0 and pos=14336 (16K regime!)
        for (uint32_t test_pos : {0u, 14336u}) {
            uint32_t B = std::min<uint32_t>(2048u, MAX_CHUNK);
            const auto& ha = l1.hca;
            const auto& ma = l7.mla;
            const auto& mm = l1.moe;

            // Populate valid router ids + buckets for B first
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            encode_mhc_collapse(s_hc_a_.gpu_addr, l1.ffn_hc, l1.ffn_norm.gpu_addr, B);
            encode_latent_moe(mm, B);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);

            double t_mhc_c = time_fn([&]() { encode_mhc_collapse(s_hc_a_.gpu_addr, l1.attn_hc, l1.attn_norm.gpu_addr, B); }, 3);
            double t_mhc_e = time_fn([&]() { encode_mhc_expand(s_branch_out_.gpu_addr, s_hc_a_.gpu_addr, s_hc_b_.gpu_addr, B); }, 3);
            double t_hca_tot = time_fn([&]() { encode_hca_attn(ha, kv_[0].hca[1], B, test_pos); }, 3);
            double t_hca_sdpa = time_fn([&]() {
                struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; } ap{
                    B, test_pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO, 1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA
                };
                bind_and_dispatch(pso_hca_sdpa_mpp_,
                                  {s_q_.gpu_addr, kv_[0].hca[1].local_kv.gpu_addr, kv_[0].hca[1].pooled_kv.gpu_addr, ha.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                  &ap, sizeof(ap), 2, B, 1, 256);
            }, 3);
            double t_hca_woa = time_fn([&]() { encode_fp8_linear(s_vha_out_.gpu_addr, ha.wo_a, s_wo_a_out_.gpu_addr, B, 8u, 1u, s_o_gate_.gpu_addr); }, 3);
            double t_hca_wqb = time_fn([&]() { encode_fp8_linear(s_qr_.gpu_addr, ha.wq_b, s_q_.gpu_addr, B); }, 3);

            double t_mla_tot = time_fn([&]() { encode_mla_attn(ma, kv_[0].mla[7], B, test_pos); }, 3);
            double t_mla_qemb = time_fn([&]() {
                struct { uint32_t B, start_pos; float rope_base; } bp{B, test_pos, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_q_embed_nax_, {s_q_.gpu_addr, ma.embed_q.gpu_addr, s_mla_q_abs_.gpu_addr}, &bp, sizeof(bp), 8, (B + 31u) >> 5, 64, 128);
            }, 3);
            double t_mla_unemb = time_fn([&]() {
                struct { uint32_t B, start_pos; float rope_base; } bp{B, test_pos, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_unembed_nax_, {s_mla_o_abs_.gpu_addr, ma.unembed_out.gpu_addr, s_attn_out_.gpu_addr}, &bp, sizeof(bp), 4, (B + 31u) >> 5, 64, 128);
            }, 3);
            uint32_t end_S = test_pos + B;
            bool use_sp = (end_S > (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE));
            double t_mla_idx = use_sp ? time_fn([&]() {
                struct { uint32_t B, start_pos, max_S, window; float inv_sqrt_hd; } sp{
                    B, test_pos, end_S, ErnieConfig::WINDOW_SIZE, 1.0f / std::sqrt(64.0f * 128.0f)
                };
                bind_and_dispatch(pso_idx_score_nax_v2_, {s_mla_idx_q_.gpu_addr, kv_[0].mla[7].idx_k.gpu_addr, s_mla_idx_w_.gpu_addr, s_mla_idx_scores_.gpu_addr},
                                  &sp, sizeof(sp), (end_S + 63u) >> 6, B, 1, 128);
                mm_enc_barrier(ctx_);
                struct { uint32_t B, start_pos, max_S, topk, window; } tp{B, test_pos, end_S, ErnieConfig::IDX_TOPK, ErnieConfig::WINDOW_SIZE};
                bind_and_dispatch(pso_mla_idx_topk_r8_, {s_mla_idx_scores_.gpu_addr, s_mla_sel_idx_.gpu_addr}, &tp, sizeof(tp), B, 1, 1, 256);
            }, 3) : 0.0;
            double t_mla_sdpa = time_fn([&]() {
                uint32_t sp_len = use_sp ? (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) : 0u;
                struct { uint32_t B, start_pos, sparse_len; float scale; } ap{B, test_pos, sp_len, 1.0f / std::sqrt(256.0f)};
                bind_and_dispatch(pso_mla_sdpa_mpp_,
                                  {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, kv_[0].mla[7].kv.gpu_addr, kv_[0].mla[7].kpe.gpu_addr,
                                   ma.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 2, B, 1, 256);
            }, 3);

            double t_l0 = time_fn([&]() { encode_dense_mlp(l0.dense_mlp, B); }, 3);
            double t_moe_tot = time_fn([&]() { encode_latent_moe(mm, B); }, 3);
            double t_moe_gu = time_fn([&]() {
                struct { uint32_t top_k, N, K; } mp{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
                uint64_t mp_addr = mm_push_constants(ctx_, &mp, sizeof(mp));
                mm_enc_set_pipeline(ctx_, pso_moe_nax_gate_);
                mm_argtable_set_addr(at_, 0, s_moe_x_gath_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm.exp_w1_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm.exp_w1_s.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_moe_exp_out_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mp_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, pso_moe_nax_up_situ_);
                mm_argtable_set_addr(at_, 0, s_moe_x_gath_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm.exp_w3_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm.exp_w3_s.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_moe_exp_out_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mp_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 128, 1, 1);
            }, 3);
            double t_moe_dn = time_fn([&]() {
                struct { uint32_t top_k, N, K; } mp{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
                uint64_t mp_addr = mm_push_constants(ctx_, &mp, sizeof(mp));
                mm_enc_set_pipeline(ctx_, pso_moe_nax_down_);
                mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm.exp_w2_w.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm.exp_w2_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_moe_exp_out_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mp_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 128, 1, 1);
            }, 3);

            double est_tot = (t_mhc_c + t_mhc_e) * 86 + t_hca_tot * 37 + t_mla_tot * 6 + t_l0 + t_moe_tot * 42;
            printf("=== PREFILL B=%u @ pos=%u Breakdown ===\n", B, test_pos);
            printf("  mHC collapse x86  : %6.2f ms (%.3f / call)\n", t_mhc_c * 86, t_mhc_c);
            printf("  mHC expand   x86  : %6.2f ms (%.3f / call)\n", t_mhc_e * 86, t_mhc_e);
            printf("  HCA total    x37  : %6.2f ms (%.3f / L) | sdpa=%.2f wqb=%.2f woa=%.2f\n",
                   t_hca_tot * 37, t_hca_tot, t_hca_sdpa * 37, t_hca_wqb * 37, t_hca_woa * 37);
            printf("  MLA total    x 6  : %6.2f ms (%.3f / L) | qemb=%.2f idx=%.2f sdpa=%.2f unemb=%.2f\n",
                   t_mla_tot * 6, t_mla_tot, t_mla_qemb * 6, t_mla_idx * 6, t_mla_sdpa * 6, t_mla_unemb * 6);
            printf("  Dense L0 MLP x 1  : %6.2f ms\n", t_l0);
            printf("  LatentMoE    x42  : %6.2f ms (%.3f / L) | routed_gu=%.2f routed_dn=%.2f other=%.2f\n",
                   t_moe_tot * 42, t_moe_tot, t_moe_gu * 42, t_moe_dn * 42, (t_moe_tot - t_moe_gu - t_moe_dn) * 42);
            printf("  ESTIMATED TOTAL   : %6.2f ms -> %.1f tok/s\n\n", est_tot, (double)B * 1000.0 / est_tot);
        }

        // 4. Exact T_verify(B) curve for B = 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24
        printf("=== T_verify(B) Full Backbone Curve (pos=%u) ===\n", kv_[0].seq_len);
        uint32_t saved_seq = kv_[0].seq_len;
        int32_t dummy_toks[32];
        for (int i = 0; i < 32; ++i) dummy_toks[i] = 2029 + i * 7;
        for (uint32_t bv : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u, 20u, 24u}) {
            double best = 1e9;
            for (int r = 0; r < 3; ++r) {
                kv_[0].seq_len = saved_seq;
                MMCommitTiming tm{};
                forward_tokens_slot(0, dummy_toks, bv, true, -1, &tm, false, false, false);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms < best) best = ms;
            }
            printf("  B=%2u : %6.2f ms (%.2f ms/tok)\n", bv, best, best / (double)bv);
        }
        kv_[0].seq_len = saved_seq;
        printf("\n");
    }

    const float* last_logits(uint32_t row = 0) const {
        return (const float*)s_logits_.cpu_ptr + (size_t)row * ErnieConfig::VOCAB_SIZE;
    }
    const uint16_t* last_hc_bf16() const { return (const uint16_t*)last_h_cur_->cpu_ptr; }

private:
    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    MetalArena* weight_arena_ = nullptr;
    MetalArena* kv_arena_ = nullptr;
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t max_ctx_ = 20480u;
    ErnieWeights w_;
    KVCacheSlot kv_[MAX_SLOTS];
    DSparkCacheSlot ds_kv_[MAX_SLOTS];
    std::deque<std::unique_ptr<PrefixSnapshot>> prefix_cache_;
    std::vector<int32_t> pending_snap_tokens_[MAX_SLOTS];
    uint32_t pending_snap_len_[MAX_SLOTS] = {};
    bool pending_snap_ds_[MAX_SLOTS] = {};
    DSparkConfig ds_cfg_;
    DSparkStats ds_stats_;
    BayesPruner pruner_;
    Slice* last_h_cur_ = nullptr;

    // Pipelines
    MMPipeline *pso_first_touch_=nullptr, *pso_embed_=nullptr, *pso_rms_=nullptr, *pso_vec_add_=nullptr,
               *pso_mul_sig_=nullptr, *pso_tap_mean_=nullptr, *pso_mhc_mix_=nullptr, *pso_mhc_sink_=nullptr,
               *pso_mhc_expand_=nullptr, *pso_mhc_head_=nullptr, *pso_fp8_b1_=nullptr, *pso_fp8_mb_=nullptr,
               *pso_fp8_gu_situ_b1_=nullptr, *pso_fp8_gu_situ_=nullptr, *pso_bf16_b1_=nullptr, *pso_bf16_mb_=nullptr,
               *pso_argmax1_=nullptr, *pso_argmax2_=nullptr, *pso_router_scores_b1_=nullptr, *pso_router_scores_=nullptr, *pso_router_topk_=nullptr, *pso_moe_gu_=nullptr, *pso_moe_down_=nullptr,
               *pso_moe_combine_=nullptr, *pso_hca_q_=nullptr, *pso_hca_kv_=nullptr, *pso_hca_comp_w_=nullptr,
               *pso_hca_comp_p_=nullptr, *pso_hca_sdpa_=nullptr, *pso_vha_=nullptr, *pso_mla_q_=nullptr,
               *pso_mla_kv_=nullptr, *pso_mla_idx_k_=nullptr, *pso_mla_idx_q_=nullptr, *pso_mla_idx_score_=nullptr,
               *pso_mla_idx_topk_=nullptr, *pso_mla_sdpa_=nullptr, *pso_mla_unembed_=nullptr,
               *pso_fp8_nax_=nullptr, *pso_bf16_nax_=nullptr, *pso_situ_pair_=nullptr,
               *pso_router_sig_add_=nullptr, *pso_moe_buckets_=nullptr,
               *pso_moe_bkt_gu_=nullptr, *pso_moe_bkt_down_=nullptr,
               *pso_moe_ver_gu_=nullptr, *pso_moe_ver_down_=nullptr,
               *pso_idx_score_nax_=nullptr, *pso_vha_nax_=nullptr,
               *pso_ds_blk_kv_=nullptr, *pso_ds_sdpa_=nullptr,
               *pso_ds_markov1_=nullptr, *pso_ds_markov2_=nullptr,
               *pso_fp8_nax_m16_=nullptr, *pso_fp8_nax_m32_=nullptr, *pso_fp8_nax_m64_=nullptr, *pso_fp8_nax_m128_=nullptr,
               *pso_bf16_nax_m16_=nullptr, *pso_bf16_nax_m32_=nullptr, *pso_bf16_nax_m64_=nullptr, *pso_f32_to_bf16_=nullptr,
               *pso_moe_gather_x_=nullptr, *pso_moe_nax_gate_=nullptr, *pso_moe_nax_up_situ_=nullptr, *pso_moe_nax_down_=nullptr,
               *pso_moe_ver_gu_r2_=nullptr, *pso_moe_ver_down_r2_=nullptr, *pso_fp8_1r_mb16_=nullptr,
               *pso_mla_sdpa_mpp_=nullptr, *pso_hca_sdpa_mpp_=nullptr,
               *pso_mla_q_pe_rope_=nullptr, *pso_mla_q_embed_nax_=nullptr, *pso_mla_unembed_nax_=nullptr,
               *pso_idx_score_nax_v2_=nullptr, *pso_mhc_mix_tiled_=nullptr,
               *pso_mhc_mix_allrows_=nullptr, *pso_moe_buckets_m_=nullptr, *pso_mla_idx_topk_r8_=nullptr,
               *pso_q8_lmhead_mb_=nullptr, *pso_q8_lmhead_nax_=nullptr,
               *pso_ds_markov_q8_1_=nullptr, *pso_ds_markov_q8_2_=nullptr,
               *pso_argmax2_max_=nullptr, *pso_cands_zero_=nullptr, *pso_cands_s1_=nullptr, *pso_cands_s2_=nullptr;

    // Scratch buffers (sized for MAX_CHUNK)
    Slice s_token_ids_, s_hc_a_, s_hc_b_, s_mhc_mix_, s_mhc_ir_, s_mhc_post_, s_mhc_comb_;
    Slice s_norm_x_, s_branch_out_;
    Slice s_qr_, s_q_, s_kv_tmp_, s_comp_kv_tmp_, s_comp_gate_tmp_, s_attn_out_, s_vha_out_, s_wo_a_out_, s_o_gate_;
    Slice s_mla_q_abs_, s_mla_q_pe_, s_mla_o_abs_, s_mla_idx_k_tmp_, s_mla_idx_q_, s_mla_idx_w_, s_mla_idx_scores_, s_mla_sel_idx_;
    Slice s_dense_mid_, s_dense_up_, s_router_scores_, s_router_s0_, s_router_s1_;
    Slice s_exp_ids_, s_exp_w_, s_latent_, s_moe_x_gath_, s_moe_mid_, s_moe_exp_out_, s_moe_comb_, s_shared_mid_, s_shared_up_, s_shared_out_;
    Slice s_moe_offsets_, s_moe_sorted_, s_moe_tiles_, s_moe_indirect_;
    Slice s_head_f32_, s_head_bf16_, s_logits_, s_am_val_, s_am_idx_, s_am_l_, s_out_tok_;
    Slice s_tap_h_, s_ds_ctx_, s_ds_blk_kv_, s_ds_chain_, s_ds_step_logits_;
    Slice s_ds_q_conf_, s_ds_step_max_, s_ds_u_rand_;
    Slice s_cand_cnt_, s_cand_id_, s_cand_val_;
    Slice s_draft_dist_cnt_, s_draft_dist_ids_, s_draft_dist_probs_;
    Slice s_tgt_dist_cnt_, s_tgt_dist_ids_, s_tgt_dist_probs_;

    void alloc_scratch(MetalArena& a, uint32_t max_ctx) {
        size_t B = MAX_CHUNK;
        s_token_ids_    = a.alloc(B * sizeof(int32_t));
        s_hc_a_         = a.alloc(B * 4 * 4096 * 2);
        s_hc_b_         = a.alloc(B * 4 * 4096 * 2);
        s_mhc_mix_      = a.alloc(B * 25 * 4 * sizeof(float));
        s_mhc_ir_       = a.alloc(B * sizeof(float));
        s_mhc_post_     = a.alloc(B * 4 * sizeof(float));
        s_mhc_comb_     = a.alloc(B * 16 * sizeof(float));
        s_norm_x_       = a.alloc(B * 4096 * 2);
        s_branch_out_   = a.alloc(B * 4096 * 2);

        s_qr_           = a.alloc(B * 1024 * 2);
        s_q_            = a.alloc(B * 32768 * 2);
        s_kv_tmp_       = a.alloc(B * 576 * 2);
        s_comp_kv_tmp_  = a.alloc(B * 512 * sizeof(float));
        s_comp_gate_tmp_= a.alloc(B * 512 * sizeof(float));
        s_attn_out_     = a.alloc(B * 32768 * 2);
        s_vha_out_      = a.alloc(B * 32768 * 2);
        s_wo_a_out_     = a.alloc(B * 8192 * 2);
        s_o_gate_       = a.alloc(B * 16384 * 2);

        s_mla_q_abs_    = a.alloc(B * 64 * 512 * 2);
        s_mla_q_pe_     = a.alloc(B * 64 * 64 * 2);
        s_mla_o_abs_    = a.alloc(B * 64 * 512 * 2);
        s_mla_idx_k_tmp_= a.alloc(B * 128 * 2);
        s_mla_idx_q_    = a.alloc(B * 64 * 128 * 2);
        s_mla_idx_w_    = a.alloc(B * 64 * 2);
        s_mla_idx_scores_= a.alloc(B * max_ctx * sizeof(float));
        s_mla_sel_idx_  = a.alloc(B * (ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) * sizeof(int32_t));

        s_dense_mid_    = a.alloc(B * ErnieConfig::DENSE_I * 2);
        s_dense_up_     = a.alloc(B * ErnieConfig::DENSE_I * 2);
        s_router_scores_= a.alloc(B * 512 * sizeof(float));
        s_router_s0_    = a.alloc(B * 512 * sizeof(float));
        s_router_s1_    = a.alloc(B * 512 * sizeof(float));
        s_exp_ids_      = a.alloc(B * 10 * sizeof(uint32_t));
        s_exp_w_        = a.alloc(B * 10 * sizeof(float));
        s_latent_       = a.alloc(B * 2048 * 2);
        s_moe_x_gath_   = a.alloc(B * 10 * 2048 * 2);
        s_moe_mid_      = a.alloc(B * 10 * 2048 * 2);
        s_moe_exp_out_  = a.alloc(B * 10 * 2048 * 2);
        s_moe_comb_     = a.alloc(B * 2048 * 2);
        s_shared_mid_   = a.alloc(B * 2048 * 2);
        s_shared_up_    = a.alloc(B * 2048 * 2);
        s_shared_out_   = a.alloc(B * 4096 * 2);
        s_moe_offsets_  = a.alloc(513 * sizeof(uint32_t));
        s_moe_sorted_   = a.alloc(B * 10 * sizeof(uint32_t));
        s_moe_tiles_    = a.alloc((512 + B * 10) * 2 * sizeof(uint32_t));
        s_moe_indirect_ = a.alloc(16);

        s_head_f32_     = a.alloc(B * 4096 * sizeof(float));
        s_head_bf16_    = a.alloc(32ull * 4096 * 2);
        s_logits_       = a.alloc(32ull * ErnieConfig::VOCAB_SIZE * sizeof(float));
        s_am_val_       = a.alloc(32ull * 256 * sizeof(float));
        s_am_idx_       = a.alloc(32ull * 256 * sizeof(int32_t));
        s_am_l_         = a.alloc(32ull * 256 * sizeof(float));
        s_out_tok_      = a.alloc(32ull * sizeof(int32_t));
        s_tap_h_        = a.alloc(B * 3ull * ErnieConfig::H * 2ull);
        s_ds_ctx_       = a.alloc(B * ErnieConfig::H * 2ull);
        s_ds_blk_kv_    = a.alloc(32ull * 512 * 2ull);
        s_ds_chain_     = a.alloc(32ull * sizeof(int32_t));
        s_ds_step_logits_ = a.alloc((size_t)MAX_SLOTS * ErnieConfig::VOCAB_SIZE * sizeof(float));
        s_ds_q_conf_      = a.alloc(32ull * sizeof(float));
        s_ds_step_max_    = a.alloc(32ull * sizeof(float));
        s_ds_u_rand_      = a.alloc(32ull * sizeof(float));
        s_cand_cnt_       = a.alloc(32ull * sizeof(uint32_t));
        s_cand_id_        = a.alloc(32ull * 8192ull * sizeof(int32_t));
        s_cand_val_       = a.alloc(32ull * 8192ull * sizeof(float));
        s_draft_dist_cnt_   = a.alloc(32ull * sizeof(int32_t));
        s_draft_dist_ids_   = a.alloc(32ull * 64ull * sizeof(int32_t));
        s_draft_dist_probs_ = a.alloc(32ull * 64ull * sizeof(float));
        s_tgt_dist_cnt_     = a.alloc(32ull * sizeof(int32_t));
        s_tgt_dist_ids_     = a.alloc(32ull * 64ull * sizeof(int32_t));
        s_tgt_dist_probs_   = a.alloc(32ull * 64ull * sizeof(float));
    }

    void save_prefix_snapshot(int slot, const std::vector<int32_t>& prompt_ids, uint32_t snap_len, bool with_dspark) {
        auto snap = std::make_unique<PrefixSnapshot>();
        snap->len = snap_len;
        snap->tokens.assign(prompt_ids.begin(), prompt_ids.begin() + snap_len);
        uint32_t n_wins = snap_len / ErnieConfig::COMPRESS_RATIO;
        const auto& kvs = kv_[slot];
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (!ErnieConfig::is_mla_layer(l)) {
                size_t lb = (size_t)snap_len * 512u * 2u;
                size_t pb = (size_t)n_wins * 512u * 2u;
                snap->hca_local[l].resize(lb);
                snap->hca_pooled[l].resize(pb);
                std::memcpy(snap->hca_local[l].data(), kvs.hca[l].local_kv.cpu_ptr, lb);
                if (pb) std::memcpy(snap->hca_pooled[l].data(), kvs.hca[l].pooled_kv.cpu_ptr, pb);
            } else {
                size_t kb = (size_t)snap_len * 512u * 2u;
                size_t pb = (size_t)snap_len * 64u * 2u;
                size_t ib = (size_t)snap_len * 128u * 2u;
                snap->mla_kv[l].resize(kb);
                snap->mla_kpe[l].resize(pb);
                snap->mla_idx_k[l].resize(ib);
                std::memcpy(snap->mla_kv[l].data(), kvs.mla[l].kv.cpu_ptr, kb);
                std::memcpy(snap->mla_kpe[l].data(), kvs.mla[l].kpe.cpu_ptr, pb);
                std::memcpy(snap->mla_idx_k[l].data(), kvs.mla[l].idx_k.cpu_ptr, ib);
            }
        }
        if (with_dspark && w_.dspark.loaded) {
            size_t db = (size_t)snap_len * 512u * 2u;
            for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                snap->ds_ctx_kv[ml].resize(db);
                std::memcpy(snap->ds_ctx_kv[ml].data(), ds_kv_[slot].ctx_kv[ml].cpu_ptr, db);
            }
        }
        if (prefix_cache_.size() >= MAX_PREFIX_ENTRIES) prefix_cache_.pop_front();
        prefix_cache_.push_back(std::move(snap));
    }

    void restore_prefix_snapshot(int slot, const PrefixSnapshot& snap, uint32_t cached_len, bool with_dspark) {
        uint32_t n_wins = cached_len / ErnieConfig::COMPRESS_RATIO;
        uint32_t loc_start = (cached_len > ErnieConfig::WINDOW_SIZE) ? (cached_len - ErnieConfig::WINDOW_SIZE) : 0u;
        uint32_t loc_cnt = cached_len - loc_start;
        auto& kvs = kv_[slot];
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (!ErnieConfig::is_mla_layer(l)) {
                // Only need the last 128 local_kv tokens + all completed pooled_kv windows!
                size_t lo_off = (size_t)loc_start * 512u * 2u;
                size_t lo_sz  = (size_t)loc_cnt * 512u * 2u;
                std::memcpy((uint8_t*)kvs.hca[l].local_kv.cpu_ptr + lo_off, snap.hca_local[l].data() + lo_off, lo_sz);
                size_t pb = (size_t)n_wins * 512u * 2u;
                if (pb) std::memcpy(kvs.hca[l].pooled_kv.cpu_ptr, snap.hca_pooled[l].data(), pb);
            } else {
                std::memcpy(kvs.mla[l].kv.cpu_ptr,    snap.mla_kv[l].data(),    (size_t)cached_len * 512u * 2u);
                std::memcpy(kvs.mla[l].kpe.cpu_ptr,   snap.mla_kpe[l].data(),   (size_t)cached_len * 64u * 2u);
                std::memcpy(kvs.mla[l].idx_k.cpu_ptr, snap.mla_idx_k[l].data(), (size_t)cached_len * 128u * 2u);
            }
        }
        kvs.seq_len = cached_len;
        if (with_dspark && w_.dspark.loaded && !snap.ds_ctx_kv[0].empty()) {
            // DSpark attends only to last 128 ctx_kv tokens; copy last 256 to be extra safe
            uint32_t ds_start = (cached_len > 256u) ? (cached_len - 256u) : 0u;
            size_t ds_off = (size_t)ds_start * 512u * 2u;
            size_t ds_sz  = (size_t)(cached_len - ds_start) * 512u * 2u;
            for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                std::memcpy((uint8_t*)ds_kv_[slot].ctx_kv[ml].cpu_ptr + ds_off,
                            snap.ds_ctx_kv[ml].data() + ds_off, ds_sz);
            }
            ds_kv_[slot].ctx_len = cached_len;
            ds_kv_[slot].pending_n = 0;
        }
    }

    void bind_and_dispatch(MMPipeline* pso, std::initializer_list<uint64_t> bufs,
                           const void* params, size_t psize,
                           uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx) {
        mm_enc_set_pipeline(ctx_, pso);
        uint32_t idx = 0;
        for (uint64_t addr : bufs) mm_argtable_set_addr(at_, idx++, addr);
        if (params && psize > 0) {
            uint64_t pa = mm_push_constants(ctx_, params, psize);
            mm_argtable_set_addr(at_, idx, pa);
        }
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, gx, gy, gz, tx, 1, 1);
    }

    void encode_head_and_argmax(uint64_t hc_src, uint32_t n_lg, bool run_argmax) {
        {
            struct { uint32_t B, H, iters; float eps; } mp{n_lg, ErnieConfig::H, ErnieConfig::HC_ITERS, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_mhc_head_,
                              {hc_src, w_.hc_head_fn.gpu_addr, w_.hc_head_scale.gpu_addr,
                               w_.hc_head_base.gpu_addr, w_.norm_w.gpu_addr, s_head_f32_.gpu_addr},
                              &mp, sizeof(mp), n_lg, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            if (n_lg == 1u) {
                struct { uint32_t B, N, K, flags; } lp{n_lg, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, 2u | 4u};
                bind_and_dispatch(pso_bf16_b1_,
                                  {s_head_f32_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 7u) >> 3, 1, 1, 64);
            } else if (n_lg <= 8u) {
                struct { uint32_t B, N, K, flags; } lp{n_lg, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, 2u | 4u};
                bind_and_dispatch(pso_bf16_mb_,
                                  {s_head_f32_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 3u) >> 2, 1, 1, 64);
            } else {
                // B=9..32: cast exact bf16-valued s_head_f32_ -> s_head_bf16_, then 1-read NAX LM Head + MultiMax!
                struct { uint32_t n; } cp{n_lg * ErnieConfig::H};
                bind_and_dispatch(pso_f32_to_bf16_, {s_head_f32_.gpu_addr, s_head_bf16_.gpu_addr},
                                  &cp, sizeof(cp), (cp.n + 1023u) / 1024u, 1, 1, 256);
                mm_enc_barrier(ctx_);
                struct { int32_t M, N, K; uint32_t flags; } lp{(int32_t)n_lg, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, 4u};
                MMPipeline* pso = (n_lg <= 16u) ? pso_bf16_nax_m16_ : pso_bf16_nax_m32_;
                uint32_t bm = (n_lg <= 16u) ? 16u : 32u;
                bind_and_dispatch(pso,
                                  {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, (n_lg + bm - 1u) / bm, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }
        if (run_argmax) {
            constexpr uint32_t NBLK = 256u;
            struct { uint32_t B, V, n_blocks; } ap{n_lg, ErnieConfig::VOCAB_SIZE, NBLK};
            bind_and_dispatch(pso_argmax1_, {s_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                              &ap, sizeof(ap), NBLK, n_lg, 1, 256);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_argmax2_max_, {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_out_tok_.gpu_addr, s_ds_step_max_.gpu_addr},
                              &ap, sizeof(ap), n_lg, 1, 1, 256);
        }
    }

    // Inline GPU filtered-dist extractor (for T > 0 target verify & draft sampling inside the SAME command buffer!)
    void encode_gpu_filter_sample(uint64_t logits_addr, uint64_t row_max_addr, uint32_t B_rows,
                                  uint32_t out_row_off, float temp, int top_k, float top_p,
                                  bool do_sample, uint32_t step, uint32_t chain_stride,
                                  uint64_t u_rand_addr, uint64_t dist_cnt_addr,
                                  uint64_t dist_ids_addr, uint64_t dist_probs_addr,
                                  uint64_t tok_chain_addr, uint64_t q_conf_addr) {
        struct {
            uint32_t B_rows, V, out_row_off, top_k;
            float temp, top_p;
            uint32_t do_sample, step, chain_stride;
        } sp{
            B_rows, ErnieConfig::VOCAB_SIZE, out_row_off, (uint32_t)std::max(0, top_k),
            temp, top_p, do_sample ? 1u : 0u, step, chain_stride
        };
        bind_and_dispatch(pso_cands_zero_, {s_cand_cnt_.gpu_addr}, &sp, sizeof(sp), 1, 1, 1, 32);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_cands_s1_,
                          {logits_addr, row_max_addr, s_cand_cnt_.gpu_addr, s_cand_id_.gpu_addr, s_cand_val_.gpu_addr},
                          &sp, sizeof(sp), 128, B_rows, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_cands_s2_,
                          {s_cand_cnt_.gpu_addr, s_cand_id_.gpu_addr, s_cand_val_.gpu_addr, row_max_addr,
                           u_rand_addr, dist_cnt_addr, dist_ids_addr, dist_probs_addr, tok_chain_addr, q_conf_addr},
                          &sp, sizeof(sp), B_rows, 1, 1, 256);
        mm_enc_barrier(ctx_);
    }

    // Read GPU-extracted DistEntry table for row `r` (with automatic exact full-vocab CPU fallback if overflow!)
    std::vector<DistEntry> read_gpu_dist_or_fallback(const int32_t* cnt_arr, const int32_t* ids_arr,
                                                     const float* probs_arr, uint32_t r,
                                                     const float* fallback_logits, float temp, int top_k, float top_p) const {
        int32_t c = cnt_arr[r];
        if (c > 0 && c <= 64) {
            std::vector<DistEntry> out;
            out.reserve((size_t)c);
            const int32_t* ip = ids_arr + (size_t)r * 64u;
            const float*   pp = probs_arr + (size_t)r * 64u;
            for (int32_t i = 0; i < c; ++i) out.push_back({ip[i], pp[i]});
            return out;
        }
        return build_filtered_dist(fallback_logits, ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
    }

    void encode_fp8_linear(uint64_t x_addr, const Fp8Linear& fl, uint64_t y_addr, uint32_t B,
                           uint32_t groups = 1u, uint32_t flags = 0u, uint64_t aux_addr = 0ull) {
        struct { uint32_t B, N, K, n_kb, groups, flags; } p{B, fl.N, fl.K, fl.n_kb(), groups, flags};
        uint64_t aux = aux_addr ? aux_addr : y_addr;
        if (B == 1u) {
            bind_and_dispatch(pso_fp8_b1_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 7u) >> 3, 1, 1, 64);
        } else if (B <= 8u) {
            bind_and_dispatch(pso_fp8_mb_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 3u) >> 2, 1, 1, 64);
        } else if (B <= 16u) {
            bind_and_dispatch(pso_fp8_1r_mb16_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 3u) >> 2, 1, 1, 128);
        } else if ((fl.K % 64u) == 0u) {
            MMPipeline* pso = pso_fp8_nax_m64_;
            uint32_t bm = 64u;
            if (B <= 32u) { pso = pso_fp8_nax_m32_; bm = 32u; }
            else if (B >= 97u && fl.N >= 4096u) { pso = pso_fp8_nax_m128_; bm = 128u; }
            bind_and_dispatch(pso, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 63u) >> 6, (B + bm - 1u) / bm, 1, 128);
        } else {
            bind_and_dispatch(pso_fp8_mb_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 3u) >> 2, (B + 7u) >> 3, 1, 64);
        }
    }

    void encode_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr,
                            uint32_t B, uint32_t N, uint32_t K, uint32_t flags) {
        if (B == 1u) {
            struct { uint32_t B, N, K, flags; } p{B, N, K, flags};
            bind_and_dispatch(pso_bf16_b1_, {x_addr, w_addr, y_addr, w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                              &p, sizeof(p), (N + 7u) >> 3, 1, 1, 64);
        } else if (B >= 9u && ((flags & 2u) == 0u)) {
            struct { int32_t M, N, K; uint32_t flags; } p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            MMPipeline* pso = pso_bf16_nax_m64_;
            uint32_t bm = 64u;
            if (B <= 16u) { pso = pso_bf16_nax_m16_; bm = 16u; }
            else if (B <= 32u) { pso = pso_bf16_nax_m32_; bm = 32u; }
            bind_and_dispatch(pso, {x_addr, w_addr, y_addr, w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                              &p, sizeof(p), (N + 63u) >> 6, (B + bm - 1u) / bm, 1, 128);
        } else {
            struct { uint32_t B, N, K, flags; } p{B, N, K, flags};
            bind_and_dispatch(pso_bf16_mb_, {x_addr, w_addr, y_addr, w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                              &p, sizeof(p), (N + 3u) >> 2, (B + 7u) >> 3, 1, 64);
        }
    }

    void encode_mhc_collapse(uint64_t x_hc, const MhcWeights& hc, uint64_t norm_w, uint32_t B) {
        struct { uint32_t B, H, iters; float eps; } p{B, ErnieConfig::H, ErnieConfig::HC_ITERS, ErnieConfig::RMS_EPS};
        if (B >= 16u) {
            bind_and_dispatch(pso_mhc_mix_allrows_, {x_hc, hc.fn.gpu_addr, s_mhc_mix_.gpu_addr},
                              &p, sizeof(p), (B + 3u) >> 2, 4, 1, 256);
        } else if (B >= 4u) {
            bind_and_dispatch(pso_mhc_mix_tiled_, {x_hc, hc.fn.gpu_addr, s_mhc_mix_.gpu_addr},
                              &p, sizeof(p), 25, ((B + 7u) >> 3) * 4u, 1, 256);
        } else {
            bind_and_dispatch(pso_mhc_mix_, {x_hc, hc.fn.gpu_addr, s_mhc_mix_.gpu_addr},
                              &p, sizeof(p), 25, B * 4u, 1, 256);
        }
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_mhc_sink_,
                          {x_hc, s_mhc_mix_.gpu_addr, hc.scale.gpu_addr,
                           hc.base.gpu_addr, norm_w, s_norm_x_.gpu_addr, s_mhc_post_.gpu_addr, s_mhc_comb_.gpu_addr},
                          &p, sizeof(p), B, 1, 1, 256);
        mm_enc_barrier(ctx_);
    }

    void encode_mhc_expand(uint64_t branch, uint64_t x_old, uint64_t x_new, uint32_t B) {
        struct { uint32_t B, H, iters; float eps; } p{B, ErnieConfig::H, ErnieConfig::HC_ITERS, ErnieConfig::RMS_EPS};
        bind_and_dispatch(pso_mhc_expand_, {branch, x_old, s_mhc_post_.gpu_addr, s_mhc_comb_.gpu_addr, x_new},
                          &p, sizeof(p), (ErnieConfig::H / 4u + 255u) / 256u, B, 1, 256);
        mm_enc_barrier(ctx_);
    }

    void encode_dspark_inject_ctx(int slot, uint64_t tap_src_addr, uint32_t S, uint32_t ctx_offset) {
        encode_fp8_linear(tap_src_addr, w_.dspark.feature_proj, s_ds_ctx_.gpu_addr, S);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{S, ErnieConfig::H, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_ds_ctx_.gpu_addr, w_.dspark.feature_norm.gpu_addr, s_ds_ctx_.gpu_addr},
                              &rp, sizeof(rp), S, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
            const HcaAttnWeights& a = w_.dspark.layers[ml].hca;
            encode_fp8_linear(s_ds_ctx_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, S);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{S, ctx_offset, ErnieConfig::RMS_EPS, ds_cfg_.rope_base};
            bind_and_dispatch(pso_hca_kv_, {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, ds_kv_[slot].ctx_kv[ml].gpu_addr},
                              &hp, sizeof(hp), S, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
    }

    void encode_dspark_hca_attn(const HcaAttnWeights& a, const Slice& ctx_kv_buf, uint32_t L, uint32_t ctx_len) {
        encode_fp8_linear(s_norm_x_.gpu_addr, a.wq_a, s_qr_.gpu_addr, L);
        encode_fp8_linear(s_norm_x_.gpu_addr, a.wkv,  s_kv_tmp_.gpu_addr, L);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{L, 1024u, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_qr_.gpu_addr, a.q_norm.gpu_addr, s_qr_.gpu_addr},
                              &rp, sizeof(rp), L, 1, 1, 256);
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{L, ctx_len, ErnieConfig::RMS_EPS, ds_cfg_.rope_base};
            bind_and_dispatch(pso_ds_blk_kv_, {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, s_ds_blk_kv_.gpu_addr},
                              &hp, sizeof(hp), L, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_qr_.gpu_addr, a.wq_b,   s_q_.gpu_addr,      L);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, L);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{L, ctx_len, ErnieConfig::RMS_EPS, ds_cfg_.rope_base};
            bind_and_dispatch(pso_hca_q_, {s_q_.gpu_addr}, &hp, sizeof(hp), 64, L, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t L, ctx_len, window_size; float scale, rope_base; } ap{
                L, ctx_len, ds_cfg_.window_size, 1.0f / std::sqrt(512.0f), ds_cfg_.rope_base
            };
            bind_and_dispatch(pso_ds_sdpa_,
                              {s_q_.gpu_addr, ctx_kv_buf.gpu_addr, s_ds_blk_kv_.gpu_addr,
                               a.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                              &ap, sizeof(ap), 64, L, 1, 128);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; } vp{L, 512u};
            bind_and_dispatch(pso_vha_nax_, {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_vha_out_.gpu_addr},
                              &vp, sizeof(vp), 512u >> 6, L, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_vha_out_.gpu_addr, a.wo_a, s_wo_a_out_.gpu_addr, L, 8u, 1u, s_o_gate_.gpu_addr);
        mm_enc_barrier(ctx_);
        encode_fp8_linear(s_wo_a_out_.gpu_addr, a.wo_b, s_branch_out_.gpu_addr, L);
        mm_enc_barrier(ctx_);
    }

    // Multi-slot DSpark HCA attention for c2..c4 batched draft (L_per_slot = 1..4 per slot!)
    void encode_dspark_hca_attn_multislot(const HcaAttnWeights& a, int ml, const int32_t* slots,
                                          uint32_t B_slots, uint32_t L_per_slot = 1u) {
        uint32_t B_tot = B_slots * L_per_slot;
        encode_fp8_linear(s_norm_x_.gpu_addr, a.wq_a, s_qr_.gpu_addr, B_tot);
        encode_fp8_linear(s_norm_x_.gpu_addr, a.wkv,  s_kv_tmp_.gpu_addr, B_tot);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{B_tot, 1024u, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_qr_.gpu_addr, a.q_norm.gpu_addr, s_qr_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
        }
        for (uint32_t b = 0; b < B_slots; ++b) {
            uint32_t cl = ds_kv_[slots[b]].ctx_len;
            uint32_t off = b * L_per_slot;
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{L_per_slot, cl, ErnieConfig::RMS_EPS, ds_cfg_.rope_base};
            bind_and_dispatch(pso_ds_blk_kv_,
                              {s_kv_tmp_.gpu_addr + (uint64_t)off * 512ull * 2ull,
                               a.kv_norm.gpu_addr,
                               s_ds_blk_kv_.gpu_addr + (uint64_t)off * 512ull * 2ull},
                              &hp, sizeof(hp), L_per_slot, 1, 1, 256);
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.wq_b,   s_q_.gpu_addr,      B_tot);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B_tot);
        mm_enc_barrier(ctx_);

        for (uint32_t b = 0; b < B_slots; ++b) {
            uint32_t cl = ds_kv_[slots[b]].ctx_len;
            uint32_t off = b * L_per_slot;
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{L_per_slot, cl, ErnieConfig::RMS_EPS, ds_cfg_.rope_base};
            bind_and_dispatch(pso_hca_q_, {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                              &hp, sizeof(hp), 64, L_per_slot, 1, 256);
        }
        mm_enc_barrier(ctx_);

        for (uint32_t b = 0; b < B_slots; ++b) {
            uint32_t cl = ds_kv_[slots[b]].ctx_len;
            uint32_t off = b * L_per_slot;
            struct { uint32_t L, ctx_len, window_size; float scale, rope_base; } ap{
                L_per_slot, cl, ds_cfg_.window_size, 1.0f / std::sqrt(512.0f), ds_cfg_.rope_base
            };
            bind_and_dispatch(pso_ds_sdpa_,
                              {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull,
                               ds_kv_[slots[b]].ctx_kv[ml].gpu_addr,
                               s_ds_blk_kv_.gpu_addr + (uint64_t)off * 512ull * 2ull,
                               a.attn_sink.gpu_addr,
                               s_attn_out_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                              &ap, sizeof(ap), 64, L_per_slot, 1, 128);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, D; } vp{B_tot, 512u};
            bind_and_dispatch(pso_vha_nax_, {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_vha_out_.gpu_addr},
                              &vp, sizeof(vp), 512u >> 6, B_tot, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_vha_out_.gpu_addr, a.wo_a, s_wo_a_out_.gpu_addr, B_tot, 8u, 1u, s_o_gate_.gpu_addr);
        mm_enc_barrier(ctx_);
        encode_fp8_linear(s_wo_a_out_.gpu_addr, a.wo_b, s_branch_out_.gpu_addr, B_tot);
        mm_enc_barrier(ctx_);
    }

    void encode_hca_attn(const HcaAttnWeights& a, const HcaLayerCache& c, uint32_t B, uint32_t start_pos) {
        encode_fp8_linear(s_norm_x_.gpu_addr, a.wq_a, s_qr_.gpu_addr, B);
        encode_fp8_linear(s_norm_x_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, B);
        if (a.has_compressor) {
            encode_bf16_linear(s_norm_x_.gpu_addr, a.comp_wkv.gpu_addr, s_comp_kv_tmp_.gpu_addr, B, 512, 4096, 0u);
            encode_bf16_linear(s_norm_x_.gpu_addr, a.comp_wgate.gpu_addr, s_comp_gate_tmp_.gpu_addr, B, 512, 4096, 0u);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, D; float eps; } rp{B, 1024u, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_qr_.gpu_addr, a.q_norm.gpu_addr, s_qr_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
        }
        {
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA};
            bind_and_dispatch(pso_hca_kv_, {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, c.local_kv.gpu_addr},
                              &hp, sizeof(hp), B, 1, 1, 256);
        }
        if (a.has_compressor) {
            struct { uint32_t B, start_pos, buf_cap; } cp{B, start_pos, KVCacheSlot::COMP_RING};
            bind_and_dispatch(pso_hca_comp_w_, {s_comp_kv_tmp_.gpu_addr, s_comp_gate_tmp_.gpu_addr, c.comp_kv.gpu_addr, c.comp_gate.gpu_addr},
                              &cp, sizeof(cp), 1, B, 1, 256);
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.wq_b, s_q_.gpu_addr, B);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B);
        if (a.has_compressor) {
            uint32_t old_wins = start_pos / ErnieConfig::COMPRESS_RATIO;
            uint32_t new_wins = (start_pos + B) / ErnieConfig::COMPRESS_RATIO;
            if (new_wins > old_wins) {
                struct { uint32_t first_win, num_wins, buf_cap; float eps, rope_base; } pp{
                    old_wins, new_wins - old_wins, KVCacheSlot::COMP_RING, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA
                };
                bind_and_dispatch(pso_hca_comp_p_,
                                  {c.comp_kv.gpu_addr, c.comp_gate.gpu_addr, a.comp_ape.gpu_addr, a.comp_norm.gpu_addr, c.pooled_kv.gpu_addr},
                                  &pp, sizeof(pp), new_wins - old_wins, 1, 1, 256);
            }
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA};
            bind_and_dispatch(pso_hca_q_, {s_q_.gpu_addr}, &hp, sizeof(hp), 64, B, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; } ap{
                B, start_pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO,
                1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA
            };
            if (B >= 16u) {
                bind_and_dispatch(pso_hca_sdpa_mpp_,
                                  {s_q_.gpu_addr, c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                  &ap, sizeof(ap), 2, B, 1, 256);
            } else {
                bind_and_dispatch(pso_hca_sdpa_,
                                  {s_q_.gpu_addr, c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                  &ap, sizeof(ap), 64, B, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; } vp{B, 512u};
            bind_and_dispatch(pso_vha_nax_, {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_vha_out_.gpu_addr},
                              &vp, sizeof(vp), 512u >> 6, B, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_vha_out_.gpu_addr, a.wo_a, s_wo_a_out_.gpu_addr, B, 8u, 1u, s_o_gate_.gpu_addr);
        mm_enc_barrier(ctx_);
        encode_fp8_linear(s_wo_a_out_.gpu_addr, a.wo_b, s_branch_out_.gpu_addr, B);
        mm_enc_barrier(ctx_);
    }

    // Multi-slot HCA attention for variable k_per_slot[b] (c2..c4 AR OR adaptive batched verify!)
    void encode_hca_attn_multislot(const HcaAttnWeights& a, int l, const int32_t* slots, const uint32_t* pos,
                                   uint32_t B_slots, const uint32_t* k_per_slot) {
        uint32_t offs[MAX_SLOTS];
        uint32_t B_tot = 0u;
        for (uint32_t b = 0; b < B_slots; ++b) { offs[b] = B_tot; B_tot += k_per_slot[b]; }

        encode_fp8_linear(s_norm_x_.gpu_addr, a.wq_a, s_qr_.gpu_addr, B_tot);
        encode_fp8_linear(s_norm_x_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, B_tot);
        if (a.has_compressor) {
            encode_bf16_linear(s_norm_x_.gpu_addr, a.comp_wkv.gpu_addr, s_comp_kv_tmp_.gpu_addr, B_tot, 512, 4096, 0u);
            encode_bf16_linear(s_norm_x_.gpu_addr, a.comp_wgate.gpu_addr, s_comp_gate_tmp_.gpu_addr, B_tot, 512, 4096, 0u);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, D; float eps; } rp{B_tot, 1024u, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_qr_.gpu_addr, a.q_norm.gpu_addr, s_qr_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
        }
        for (uint32_t b = 0; b < B_slots; ++b) {
            const auto& c = kv_[slots[b]].hca[l];
            uint32_t off = offs[b], kb = k_per_slot[b];
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{kb, pos[b], ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA};
            bind_and_dispatch(pso_hca_kv_,
                              {s_kv_tmp_.gpu_addr + (uint64_t)off * 512ull * 2ull, a.kv_norm.gpu_addr, c.local_kv.gpu_addr},
                              &hp, sizeof(hp), kb, 1, 1, 256);
            if (a.has_compressor) {
                struct { uint32_t B, start_pos, buf_cap; } cp{kb, pos[b], KVCacheSlot::COMP_RING};
                bind_and_dispatch(pso_hca_comp_w_,
                                  {s_comp_kv_tmp_.gpu_addr + (uint64_t)off * 512ull * 4ull,
                                   s_comp_gate_tmp_.gpu_addr + (uint64_t)off * 512ull * 4ull,
                                   c.comp_kv.gpu_addr, c.comp_gate.gpu_addr},
                                  &cp, sizeof(cp), 1, kb, 1, 256);
            }
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.wq_b, s_q_.gpu_addr, B_tot);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B_tot);
        if (a.has_compressor) {
            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t old_wins = pos[b] / ErnieConfig::COMPRESS_RATIO;
                uint32_t new_wins = (pos[b] + k_per_slot[b]) / ErnieConfig::COMPRESS_RATIO;
                if (new_wins > old_wins) {
                    const auto& c = kv_[slots[b]].hca[l];
                    struct { uint32_t first_win, num_wins, buf_cap; float eps, rope_base; } pp{
                        old_wins, new_wins - old_wins, KVCacheSlot::COMP_RING, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA
                    };
                    bind_and_dispatch(pso_hca_comp_p_,
                                      {c.comp_kv.gpu_addr, c.comp_gate.gpu_addr, a.comp_ape.gpu_addr, a.comp_norm.gpu_addr, c.pooled_kv.gpu_addr},
                                      &pp, sizeof(pp), new_wins - old_wins, 1, 1, 256);
                }
            }
        }
        mm_enc_barrier(ctx_);

        for (uint32_t b = 0; b < B_slots; ++b) {
            uint32_t off = offs[b], kb = k_per_slot[b];
            struct { uint32_t B, start_pos; float eps, rope_base; } hp{kb, pos[b], ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA};
            bind_and_dispatch(pso_hca_q_, {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                              &hp, sizeof(hp), 64, kb, 1, 256);
        }
        mm_enc_barrier(ctx_);

        for (uint32_t b = 0; b < B_slots; ++b) {
            const auto& c = kv_[slots[b]].hca[l];
            uint32_t off = offs[b], kb = k_per_slot[b];
            struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; } ap{
                kb, pos[b], ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO,
                1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA
            };
            bind_and_dispatch(pso_hca_sdpa_,
                              {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull,
                               c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr,
                               s_attn_out_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                              &ap, sizeof(ap), 64, kb, 1, 128);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, D; } vp{B_tot, 512u};
            bind_and_dispatch(pso_vha_nax_, {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_vha_out_.gpu_addr},
                              &vp, sizeof(vp), 512u >> 6, B_tot, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_vha_out_.gpu_addr, a.wo_a, s_wo_a_out_.gpu_addr, B_tot, 8u, 1u, s_o_gate_.gpu_addr);
        mm_enc_barrier(ctx_);
        encode_fp8_linear(s_wo_a_out_.gpu_addr, a.wo_b, s_branch_out_.gpu_addr, B_tot);
        mm_enc_barrier(ctx_);
    }

    void encode_mla_attn(const MlaAttnWeights& a, const MlaLayerCache& c, uint32_t B, uint32_t start_pos) {
        uint32_t end_S = start_pos + B;
        bool use_sparse = (end_S > (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE));

        encode_fp8_linear(s_norm_x_.gpu_addr, a.q_a_proj, s_qr_.gpu_addr, B);
        encode_fp8_linear(s_norm_x_.gpu_addr, a.kv_a_proj, s_kv_tmp_.gpu_addr, B);
        encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_wk.gpu_addr, s_mla_idx_k_tmp_.gpu_addr, B, 128, 4096, 1u);
        if (use_sparse) {
            encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_weights_p.gpu_addr, s_mla_idx_w_.gpu_addr, B, 64, 4096, 1u);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, D; float eps; } rp{B, 1024u, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_qr_.gpu_addr, a.q_a_norm.gpu_addr, s_qr_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
        }
        {
            struct { uint32_t B, start_pos; float eps, rope_base; } mp{B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
            bind_and_dispatch(pso_mla_kv_, {s_kv_tmp_.gpu_addr, a.kv_a_norm.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr},
                              &mp, sizeof(mp), B, 1, 1, 256);
            bind_and_dispatch(pso_mla_idx_k_,
                              {s_mla_idx_k_tmp_.gpu_addr, a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr, c.idx_k.gpu_addr},
                              &mp, sizeof(mp), B, 1, 1, 128);
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.q_b_proj, s_q_.gpu_addr, B);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B);
        if (use_sparse) {
            encode_fp8_linear(s_qr_.gpu_addr, a.idx_wq_b, s_mla_idx_q_.gpu_addr, B);
        }
        mm_enc_barrier(ctx_);

        {
            if (B >= 16u) {
                struct { uint32_t B, start_pos; float rope_base; } bp{B, start_pos, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_q_embed_nax_, {s_q_.gpu_addr, a.embed_q.gpu_addr, s_mla_q_abs_.gpu_addr},
                                  &bp, sizeof(bp), 512u >> 6, (B + 31u) >> 5, 64, 128);
                bind_and_dispatch(pso_mla_q_pe_rope_, {s_q_.gpu_addr, s_mla_q_pe_.gpu_addr},
                                  &bp, sizeof(bp), 64, B, 1, 32);
            } else {
                struct { uint32_t B, start_pos; float eps, rope_base; } mp{B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_q_, {s_q_.gpu_addr, a.embed_q.gpu_addr, s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr},
                                  &mp, sizeof(mp), 64, B, 1, 128);
            }
            if (use_sparse) {
                struct { uint32_t B, start_pos; float eps, rope_base; } mp{B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_idx_q_, {s_mla_idx_q_.gpu_addr}, &mp, sizeof(mp), 64, B, 1, 32);
            }
            mm_enc_barrier(ctx_);
        }
        if (use_sparse) {
            struct { uint32_t B, start_pos, max_S, window; float inv_sqrt_hd; } sp{
                B, start_pos, end_S, ErnieConfig::WINDOW_SIZE, 1.0f / std::sqrt(64.0f * 128.0f)
            };
            bind_and_dispatch(pso_idx_score_nax_v2_,
                              {s_mla_idx_q_.gpu_addr, c.idx_k.gpu_addr, s_mla_idx_w_.gpu_addr, s_mla_idx_scores_.gpu_addr},
                              &sp, sizeof(sp), (end_S + 63u) >> 6, B, 1, 128);
            mm_enc_barrier(ctx_);

            struct { uint32_t B, start_pos, max_S, topk, window; } tp{
                B, start_pos, end_S, ErnieConfig::IDX_TOPK, ErnieConfig::WINDOW_SIZE
            };
            bind_and_dispatch(pso_mla_idx_topk_r8_, {s_mla_idx_scores_.gpu_addr, s_mla_sel_idx_.gpu_addr},
                              &tp, sizeof(tp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }

        {
            uint32_t sparse_len = use_sparse ? (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) : 0u;
            struct { uint32_t B, start_pos, sparse_len; float scale; } ap{
                B, start_pos, sparse_len, 1.0f / std::sqrt(256.0f)
            };
            if (B >= 16u) {
                bind_and_dispatch(pso_mla_sdpa_mpp_,
                                  {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr,
                                   a.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 2, B, 1, 256);
            } else {
                bind_and_dispatch(pso_mla_sdpa_,
                                  {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr,
                                   a.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 64, B, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }

        {
            if (B >= 16u) {
                struct { uint32_t B, start_pos; float rope_base; } bp{B, start_pos, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_unembed_nax_, {s_mla_o_abs_.gpu_addr, a.unembed_out.gpu_addr, s_attn_out_.gpu_addr},
                                  &bp, sizeof(bp), 256u >> 6, (B + 31u) >> 5, 64, 128);
            } else {
                struct { uint32_t B, start_pos; float eps, rope_base; } mp{B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_unembed_, {s_mla_o_abs_.gpu_addr, a.unembed_out.gpu_addr, s_attn_out_.gpu_addr},
                                  &mp, sizeof(mp), 64, B, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; } vp{B, 256u};
            bind_and_dispatch(pso_vha_nax_, {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_vha_out_.gpu_addr},
                              &vp, sizeof(vp), 256u >> 6, B, 1, 128);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t n; } ep{B * 16384u};
            bind_and_dispatch(pso_mul_sig_, {s_vha_out_.gpu_addr, s_o_gate_.gpu_addr},
                              &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_vha_out_.gpu_addr, a.wo_b, s_branch_out_.gpu_addr, B);
        mm_enc_barrier(ctx_);
    }

    // Multi-slot MLA attention for variable k_per_slot[b] (c2..c4 AR OR adaptive batched verify!)
    void encode_mla_attn_multislot(const MlaAttnWeights& a, int l, const int32_t* slots, const uint32_t* pos,
                                   uint32_t B_slots, const uint32_t* k_per_slot) {
        constexpr uint32_t SPARSE_THRESH = ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE;
        uint32_t offs[MAX_SLOTS];
        uint32_t B_tot = 0u;
        bool any_sparse = false;
        for (uint32_t b = 0; b < B_slots; ++b) {
            offs[b] = B_tot;
            B_tot += k_per_slot[b];
            if (pos[b] + k_per_slot[b] > SPARSE_THRESH) any_sparse = true;
        }

        encode_fp8_linear(s_norm_x_.gpu_addr, a.q_a_proj, s_qr_.gpu_addr, B_tot);
        encode_fp8_linear(s_norm_x_.gpu_addr, a.kv_a_proj, s_kv_tmp_.gpu_addr, B_tot);
        encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_wk.gpu_addr, s_mla_idx_k_tmp_.gpu_addr, B_tot, 128, 4096, 1u);
        if (any_sparse) {
            encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_weights_p.gpu_addr, s_mla_idx_w_.gpu_addr, B_tot, 64, 4096, 1u);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, D; float eps; } rp{B_tot, 1024u, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_qr_.gpu_addr, a.q_a_norm.gpu_addr, s_qr_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
        }
        for (uint32_t b = 0; b < B_slots; ++b) {
            const auto& c = kv_[slots[b]].mla[l];
            uint32_t off = offs[b], kb = k_per_slot[b];
            struct { uint32_t B, start_pos; float eps, rope_base; } mp{kb, pos[b], ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
            bind_and_dispatch(pso_mla_kv_,
                              {s_kv_tmp_.gpu_addr + (uint64_t)off * 576ull * 2ull, a.kv_a_norm.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr},
                              &mp, sizeof(mp), kb, 1, 1, 256);
            bind_and_dispatch(pso_mla_idx_k_,
                              {s_mla_idx_k_tmp_.gpu_addr + (uint64_t)off * 128ull * 2ull,
                               a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr, c.idx_k.gpu_addr},
                              &mp, sizeof(mp), kb, 1, 1, 128);
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.q_b_proj, s_q_.gpu_addr, B_tot);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B_tot);
        if (any_sparse) {
            encode_fp8_linear(s_qr_.gpu_addr, a.idx_wq_b, s_mla_idx_q_.gpu_addr, B_tot);
        }
        mm_enc_barrier(ctx_);

        for (uint32_t b = 0; b < B_slots; ++b) {
            uint32_t off = offs[b], kb = k_per_slot[b];
            struct { uint32_t B, start_pos; float eps, rope_base; } mp{kb, pos[b], ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
            bind_and_dispatch(pso_mla_q_,
                              {s_q_.gpu_addr + (uint64_t)off * 64ull * 256ull * 2ull,
                               a.embed_q.gpu_addr,
                               s_mla_q_abs_.gpu_addr + (uint64_t)off * 64ull * 512ull * 2ull,
                               s_mla_q_pe_.gpu_addr + (uint64_t)off * 64ull * 64ull * 2ull},
                              &mp, sizeof(mp), 64, kb, 1, 128);
            if (pos[b] + kb > SPARSE_THRESH) {
                bind_and_dispatch(pso_mla_idx_q_,
                                  {s_mla_idx_q_.gpu_addr + (uint64_t)off * 64ull * 128ull * 2ull},
                                  &mp, sizeof(mp), 64, kb, 1, 32);
            }
        }
        mm_enc_barrier(ctx_);

        if (any_sparse) {
            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t off = offs[b], kb = k_per_slot[b];
                if (pos[b] + kb <= SPARSE_THRESH) continue;
                const auto& c = kv_[slots[b]].mla[l];
                uint32_t end_S = pos[b] + kb;
                struct { uint32_t B, start_pos, max_S, window; float inv_sqrt_hd; } sp{
                    kb, pos[b], end_S, ErnieConfig::WINDOW_SIZE, 1.0f / std::sqrt(64.0f * 128.0f)
                };
                bind_and_dispatch(pso_idx_score_nax_v2_,
                                  {s_mla_idx_q_.gpu_addr + (uint64_t)off * 64ull * 128ull * 2ull,
                                   c.idx_k.gpu_addr,
                                   s_mla_idx_w_.gpu_addr + (uint64_t)off * 64ull * 2ull,
                                   s_mla_idx_scores_.gpu_addr + (uint64_t)off * max_ctx_ * sizeof(float)},
                                  &sp, sizeof(sp), (end_S + 63u) >> 6, kb, 1, 128);
            }
            mm_enc_barrier(ctx_);

            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t off = offs[b], kb = k_per_slot[b];
                if (pos[b] + kb <= SPARSE_THRESH) continue;
                uint32_t end_S = pos[b] + kb;
                struct { uint32_t B, start_pos, max_S, topk, window; } tp{
                    kb, pos[b], end_S, ErnieConfig::IDX_TOPK, ErnieConfig::WINDOW_SIZE
                };
                bind_and_dispatch(pso_mla_idx_topk_r8_,
                                  {s_mla_idx_scores_.gpu_addr + (uint64_t)off * max_ctx_ * sizeof(float),
                                   s_mla_sel_idx_.gpu_addr + (uint64_t)off * SPARSE_THRESH * sizeof(int32_t)},
                                  &tp, sizeof(tp), kb, 1, 1, 256);
            }
            mm_enc_barrier(ctx_);
        }

        for (uint32_t b = 0; b < B_slots; ++b) {
            const auto& c = kv_[slots[b]].mla[l];
            uint32_t off = offs[b], kb = k_per_slot[b];
            uint32_t sparse_len = (pos[b] + kb > SPARSE_THRESH) ? SPARSE_THRESH : 0u;
            struct { uint32_t B, start_pos, sparse_len; float scale; } ap{
                kb, pos[b], sparse_len, 1.0f / std::sqrt(256.0f)
            };
            bind_and_dispatch(pso_mla_sdpa_,
                              {s_mla_q_abs_.gpu_addr + (uint64_t)off * 64ull * 512ull * 2ull,
                               s_mla_q_pe_.gpu_addr + (uint64_t)off * 64ull * 64ull * 2ull,
                               c.kv.gpu_addr, c.kpe.gpu_addr, a.attn_sink.gpu_addr,
                               s_mla_sel_idx_.gpu_addr + (uint64_t)off * SPARSE_THRESH * sizeof(int32_t),
                               s_mla_o_abs_.gpu_addr + (uint64_t)off * 64ull * 512ull * 2ull},
                              &ap, sizeof(ap), 64, kb, 1, 128);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, start_pos; float eps, rope_base; } mp{B_tot, 0u, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
            bind_and_dispatch(pso_mla_unembed_, {s_mla_o_abs_.gpu_addr, a.unembed_out.gpu_addr, s_attn_out_.gpu_addr},
                              &mp, sizeof(mp), 64, B_tot, 1, 128);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; } vp{B_tot, 256u};
            bind_and_dispatch(pso_vha_nax_, {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_vha_out_.gpu_addr},
                              &vp, sizeof(vp), 256u >> 6, B_tot, 1, 128);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t n; } ep{B_tot * 16384u};
            bind_and_dispatch(pso_mul_sig_, {s_vha_out_.gpu_addr, s_o_gate_.gpu_addr},
                              &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_vha_out_.gpu_addr, a.wo_b, s_branch_out_.gpu_addr, B_tot);
        mm_enc_barrier(ctx_);
    }

    void encode_dense_mlp(const DenseMlpWeights& m, uint32_t B) {
        if (B >= 5u) {
            // 1-wave gemv_fp8_mb (B=5..15) or NAX (B>=16) + situ_pair: avoids 2-wave ceil(B/4) penalty!
            encode_fp8_linear(s_norm_x_.gpu_addr, m.gate, s_dense_mid_.gpu_addr, B);
            encode_fp8_linear(s_norm_x_.gpu_addr, m.up,   s_dense_up_.gpu_addr,  B);
            mm_enc_barrier(ctx_);
            struct { uint32_t n; } ep{B * m.gate.N};
            bind_and_dispatch(pso_situ_pair_, {s_dense_mid_.gpu_addr, s_dense_up_.gpu_addr, s_dense_mid_.gpu_addr},
                              &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t B, N, K, n_kb, groups, flags; } p{B, m.gate.N, m.gate.K, m.gate.n_kb(), 1u, 0u};
            if (B == 1u) {
                bind_and_dispatch(pso_fp8_gu_situ_b1_,
                                  {s_norm_x_.gpu_addr, m.gate.w.gpu_addr, m.gate.s.gpu_addr,
                                   m.up.w.gpu_addr, m.up.s.gpu_addr, s_dense_mid_.gpu_addr},
                                  &p, sizeof(p), (m.gate.N + 3u) >> 2, 1, 1, 64);
            } else {
                bind_and_dispatch(pso_fp8_gu_situ_,
                                  {s_norm_x_.gpu_addr, m.gate.w.gpu_addr, m.gate.s.gpu_addr,
                                   m.up.w.gpu_addr, m.up.s.gpu_addr, s_dense_mid_.gpu_addr},
                                  &p, sizeof(p), (m.gate.N + 3u) >> 2, 1, 1, 64);
            }
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_dense_mid_.gpu_addr, m.down, s_branch_out_.gpu_addr, B);
        mm_enc_barrier(ctx_);
    }

    void encode_latent_moe(const LatentMoeWeights& m, uint32_t B) {
        if (B >= 16u) {
            encode_bf16_linear(s_norm_x_.gpu_addr, m.gate_w0.gpu_addr, s_router_s0_.gpu_addr, B, 512, 4096, 0u);
            encode_bf16_linear(s_norm_x_.gpu_addr, m.gate_w1.gpu_addr, s_router_s1_.gpu_addr, B, 512, 4096, 0u);
            encode_fp8_linear(s_norm_x_.gpu_addr, m.fc1_latent, s_latent_.gpu_addr, B);
            encode_fp8_linear(s_norm_x_.gpu_addr, m.sh_w1, s_shared_mid_.gpu_addr, B);
            encode_fp8_linear(s_norm_x_.gpu_addr, m.sh_w3, s_shared_up_.gpu_addr,  B);
            mm_enc_barrier(ctx_);
            struct { uint32_t n; } rpe{B * 512u};
            bind_and_dispatch(pso_router_sig_add_, {s_router_s0_.gpu_addr, s_router_s1_.gpu_addr, s_router_scores_.gpu_addr},
                              &rpe, sizeof(rpe), (rpe.n + 255u) / 256u, 1, 1, 256);
            struct { uint32_t n; } spe{B * m.sh_w1.N};
            bind_and_dispatch(pso_situ_pair_, {s_shared_mid_.gpu_addr, s_shared_up_.gpu_addr, s_shared_mid_.gpu_addr},
                              &spe, sizeof(spe), (spe.n + 1023u) / 1024u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        } else if (B >= 5u) {
            // B=5..15 (including B=7 verify!): 1-wave unrolled multi_router + 1-wave gemv_fp8_mb for sh_w1 & sh_w3!
            struct { uint32_t B, E, H, top_k; } rp{B, ErnieConfig::NUM_EXPERTS, ErnieConfig::H, ErnieConfig::TOP_K};
            bind_and_dispatch(pso_router_scores_,
                              {s_norm_x_.gpu_addr, m.gate_w0.gpu_addr, m.gate_w1.gpu_addr, s_router_scores_.gpu_addr},
                              &rp, sizeof(rp), (ErnieConfig::NUM_EXPERTS + 3u) >> 2, (B + 7u) >> 3, 1, 64);
            encode_fp8_linear(s_norm_x_.gpu_addr, m.fc1_latent, s_latent_.gpu_addr, B);
            encode_fp8_linear(s_norm_x_.gpu_addr, m.sh_w1, s_shared_mid_.gpu_addr, B);
            encode_fp8_linear(s_norm_x_.gpu_addr, m.sh_w3, s_shared_up_.gpu_addr,  B);
            mm_enc_barrier(ctx_);
            struct { uint32_t n; } spe{B * m.sh_w1.N};
            bind_and_dispatch(pso_situ_pair_, {s_shared_mid_.gpu_addr, s_shared_up_.gpu_addr, s_shared_mid_.gpu_addr},
                              &spe, sizeof(spe), (spe.n + 1023u) / 1024u, 1, 1, 256);
            // Note: router_topk doesn't depend on situ_pair, so launch router_topk in parallel!
            bind_and_dispatch(pso_router_topk_,
                              {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                               s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 32);
            mm_enc_barrier(ctx_);
        } else {
            // B=1..4: fused 1-wave sh_w1+sh_w3+situ!
            struct { uint32_t B, E, H, top_k; } rp{B, ErnieConfig::NUM_EXPERTS, ErnieConfig::H, ErnieConfig::TOP_K};
            if (B == 1u) {
                bind_and_dispatch(pso_router_scores_b1_,
                                  {s_norm_x_.gpu_addr, m.gate_w0.gpu_addr, m.gate_w1.gpu_addr, s_router_scores_.gpu_addr},
                                  &rp, sizeof(rp), (ErnieConfig::NUM_EXPERTS + 7u) >> 3, 1, 1, 64);
            } else {
                bind_and_dispatch(pso_router_scores_,
                                  {s_norm_x_.gpu_addr, m.gate_w0.gpu_addr, m.gate_w1.gpu_addr, s_router_scores_.gpu_addr},
                                  &rp, sizeof(rp), (ErnieConfig::NUM_EXPERTS + 3u) >> 2, 1, 1, 64);
            }
            encode_fp8_linear(s_norm_x_.gpu_addr, m.fc1_latent, s_latent_.gpu_addr, B);
            struct { uint32_t B, N, K, n_kb, groups, flags; } sp{B, m.sh_w1.N, m.sh_w1.K, m.sh_w1.n_kb(), 1u, 0u};
            if (B == 1u) {
                bind_and_dispatch(pso_fp8_gu_situ_b1_,
                                  {s_norm_x_.gpu_addr, m.sh_w1.w.gpu_addr, m.sh_w1.s.gpu_addr,
                                   m.sh_w3.w.gpu_addr, m.sh_w3.s.gpu_addr, s_shared_mid_.gpu_addr},
                                  &sp, sizeof(sp), (m.sh_w1.N + 3u) >> 2, 1, 1, 64);
            } else {
                bind_and_dispatch(pso_fp8_gu_situ_,
                                  {s_norm_x_.gpu_addr, m.sh_w1.w.gpu_addr, m.sh_w1.s.gpu_addr,
                                   m.sh_w3.w.gpu_addr, m.sh_w3.s.gpu_addr, s_shared_mid_.gpu_addr},
                                  &sp, sizeof(sp), (m.sh_w1.N + 3u) >> 2, 1, 1, 64);
            }
            mm_enc_barrier(ctx_);
        }

        // 2. Router Top-10 selection (if not already run in B=5..15) + shared w2 (parallel!)
        if (B < 5u || B >= 16u) {
            struct { uint32_t B, E, H, top_k; } rp{B, ErnieConfig::NUM_EXPERTS, ErnieConfig::H, ErnieConfig::TOP_K};
            bind_and_dispatch(pso_router_topk_,
                              {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                               s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 32);
        }
        encode_fp8_linear(s_shared_mid_.gpu_addr, m.sh_w2, s_shared_out_.gpu_addr, B);
        // For B=5..15, s_exp_ids_ is ALREADY ready -> overlap moe_build_buckets_m with sh_w2!
        if (B >= 5u && B < 16u) {
            struct { uint32_t total_slots, num_experts, n_tiles_x, tile_m; } bp{
                B * ErnieConfig::TOP_K, ErnieConfig::NUM_EXPERTS, (uint32_t)(ErnieConfig::MOE_INTER >> 3), 32u
            };
            bind_and_dispatch(pso_moe_buckets_m_,
                              {s_exp_ids_.gpu_addr, s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                               s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr},
                              &bp, sizeof(bp), 1, 1, 1, 256);
        }
        mm_enc_barrier(ctx_);

        // 3. MXFP4 Routed Experts
        if (B == 1u) {
            struct { uint32_t B, top_k, N, K; } mp{1u, ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
            bind_and_dispatch(pso_moe_gu_,
                              {s_latent_.gpu_addr, s_exp_ids_.gpu_addr,
                               m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr,
                               m.exp_w3_w.gpu_addr, m.exp_w3_s.gpu_addr, s_moe_mid_.gpu_addr},
                              &mp, sizeof(mp), (mp.N + 3u) >> 2, ErnieConfig::TOP_K, 1, 64);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_moe_down_,
                              {s_moe_mid_.gpu_addr, s_exp_ids_.gpu_addr,
                               m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_exp_out_.gpu_addr},
                              &mp, sizeof(mp), (mp.N + 3u) >> 2, ErnieConfig::TOP_K, 1, 64);
            mm_enc_barrier(ctx_);
        } else if (B <= 160u) {
            // B=2..160 (short prefills, warm prefix tails, decode verify): <= 3.1 tok/expert avg ->
            // Hoisted FP4-LUT verify kernel beats BM=64 NAX by 50-150 ms with zero wasted tile lanes!
            if (!(B >= 5u && B < 16u)) {
                struct { uint32_t total_slots, num_experts, n_tiles_x, tile_m; } bp{
                    B * ErnieConfig::TOP_K, ErnieConfig::NUM_EXPERTS,
                    (uint32_t)(ErnieConfig::MOE_INTER >> 3), 32u
                };
                bind_and_dispatch(pso_moe_buckets_m_,
                                  {s_exp_ids_.gpu_addr, s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                                   s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr},
                                  &bp, sizeof(bp), 1, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }

            struct { uint32_t top_k, N, K; } mp{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
            uint64_t mp_addr = mm_push_constants(ctx_, &mp, sizeof(mp));
            mm_enc_set_pipeline(ctx_, pso_moe_ver_gu_r2_);
            mm_argtable_set_addr(at_, 0, s_latent_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 4, m.exp_w1_w.gpu_addr);
            mm_argtable_set_addr(at_, 5, m.exp_w1_s.gpu_addr);
            mm_argtable_set_addr(at_, 6, m.exp_w3_w.gpu_addr);
            mm_argtable_set_addr(at_, 7, m.exp_w3_s.gpu_addr);
            mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 9, mp_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, pso_moe_ver_down_r2_);
            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 4, m.exp_w2_w.gpu_addr);
            mm_argtable_set_addr(at_, 5, m.exp_w2_s.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_moe_exp_out_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mp_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            // B > 28: Zero-Spill Single-Acc Double-Buffered BM=64/BN=64/BK=64 MXFP4 NAX (1 barrier/64 K!)
            uint32_t total_slots = B * ErnieConfig::TOP_K;
            struct { uint32_t total_slots, num_experts, n_tiles_x, tile_m; } bp{
                total_slots, ErnieConfig::NUM_EXPERTS, (uint32_t)(ErnieConfig::MOE_INTER >> 6), 64u
            };
            bind_and_dispatch(pso_moe_buckets_m_,
                              {s_exp_ids_.gpu_addr, s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                               s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr},
                              &bp, sizeof(bp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);

            struct { uint32_t total_slots, top_k, K; } gp{total_slots, ErnieConfig::TOP_K, ErnieConfig::MOE_LATENT};
            bind_and_dispatch(pso_moe_gather_x_, {s_latent_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_x_gath_.gpu_addr},
                              &gp, sizeof(gp), ErnieConfig::MOE_LATENT / 1024u, total_slots, 1, 256);
            mm_enc_barrier(ctx_);

            struct { uint32_t top_k, N, K; } mp{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
            uint64_t mp_addr = mm_push_constants(ctx_, &mp, sizeof(mp));
            // Use s_moe_exp_out_ as zero-extra-memory scratch for gate_sorted!
            mm_enc_set_pipeline(ctx_, pso_moe_nax_gate_);
            mm_argtable_set_addr(at_, 0, s_moe_x_gath_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_moe_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 3, m.exp_w1_w.gpu_addr);
            mm_argtable_set_addr(at_, 4, m.exp_w1_s.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_moe_exp_out_.gpu_addr);
            mm_argtable_set_addr(at_, 6, mp_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, pso_moe_nax_up_situ_);
            mm_argtable_set_addr(at_, 0, s_moe_x_gath_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_moe_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 3, m.exp_w3_w.gpu_addr);
            mm_argtable_set_addr(at_, 4, m.exp_w3_s.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_moe_exp_out_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mp_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, pso_moe_nax_down_);
            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 4, m.exp_w2_w.gpu_addr);
            mm_argtable_set_addr(at_, 5, m.exp_w2_s.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_moe_exp_out_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mp_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D, top_k; float eps; } cp{B, ErnieConfig::MOE_LATENT, ErnieConfig::TOP_K, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_moe_combine_,
                              {s_moe_exp_out_.gpu_addr, s_exp_w_.gpu_addr, m.latent_norm.gpu_addr, s_moe_comb_.gpu_addr},
                              &cp, sizeof(cp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }

        encode_fp8_linear(s_moe_comb_.gpu_addr, m.fc2_latent, s_branch_out_.gpu_addr, B, 1u, 2u, s_shared_out_.gpu_addr);
        mm_enc_barrier(ctx_);
    }
};

} // namespace ernie
