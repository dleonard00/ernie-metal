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
    Slice local_kv;    // [local_ring, 512] BF16 (ring buffer indexed by pos & local_mask)
    Slice pooled_kv;   // [max_ctx/128 + 2, 512] BF16
    Slice comp_kv;     // [COMP_RING, 512] F32 (ring buffer indexed by pos & 255)
    Slice comp_gate;   // [COMP_RING, 512] F32
};

struct MlaLayerCache {
    Slice kv;          // [max_ctx, 512] BF16
    Slice kpe;         // [max_ctx, 64] BF16
    Slice idx_k;       // [max_ctx, 128] BF16
};

struct DSparkCacheSlot {
    static constexpr uint32_t DS_CTX_RING = 512u; // power-of-2 ring (>= 256 max inject + 128 window)
    static constexpr uint32_t DS_CTX_MASK = DS_CTX_RING - 1u;

    Slice ctx_kv[ErnieConfig::MTP_LAYERS]; // [DS_CTX_RING, 512] BF16 per MTP layer (1.5 MiB total/slot!)
    Slice pending_tap;                     // [tap_cap, 12288] BF16 per-slot pending verify taps (slot0=128 for 127-tok PLD!)
    uint32_t tap_cap = 0;
    uint32_t ctx_len = 0;
    uint32_t pending_n = 0;

    void allocate(MetalArena& arena, uint32_t /*max_context*/, uint32_t tap_rows = 64u) {
        ctx_len = 0;
        pending_n = 0;
        tap_cap = tap_rows;
        for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
            ctx_kv[ml] = arena.alloc((size_t)DS_CTX_RING * 512u * 2u);
        }
        pending_tap = arena.alloc((size_t)tap_rows * 3ull * ErnieConfig::H * 2ull);
    }
};

struct KVCacheSlot {
    static constexpr uint32_t COMP_RING = 256u; // 2-source compressor shrinks ring 4096->256 (-535 MiB/slot!)
    static constexpr uint32_t HCA_LOCAL_RING_SMALL = 4096u; // lazy 4K slot
    static constexpr uint32_t HCA_LOCAL_RING_LARGE = 8192u; // >= MAX_CHUNK(5120) + WINDOW_SIZE(128) = 5248

    uint32_t max_ctx = 0;
    uint32_t seq_len = 0;
    uint32_t local_ring = 0;
    uint32_t local_mask = 0;
    HcaLayerCache hca[ErnieConfig::NUM_LAYERS];
    MlaLayerCache mla[ErnieConfig::NUM_LAYERS];

    static constexpr uint32_t local_ring_for(uint32_t max_context) {
        return (max_context <= HCA_LOCAL_RING_SMALL) ? HCA_LOCAL_RING_SMALL : HCA_LOCAL_RING_LARGE;
    }

    static inline size_t align_arena(size_t bytes) {
        size_t a = (bytes + MetalArena::ALIGN - 1ull) & ~(MetalArena::ALIGN - 1ull);
        return a ? a : MetalArena::ALIGN;
    }

    static size_t estimate_bytes(uint32_t max_context, bool with_dspark, uint32_t tap_rows = 16u) {
        uint32_t ring = local_ring_for(max_context);
        uint32_t max_wins = (max_context / ErnieConfig::COMPRESS_RATIO) + 2u;
        size_t per_hca = align_arena((size_t)ring * 512u * 2u)
                       + align_arena((size_t)max_wins * 512u * 2u)
                       + 2ull * align_arena((size_t)COMP_RING * 512u * sizeof(float));
        size_t per_mla = align_arena((size_t)max_context * 512u * 2u)
                       + align_arena((size_t)max_context * 64u * 2u)
                       + align_arena((size_t)max_context * 128u * 2u);
        size_t n_hca = 0, n_mla = 0;
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (ErnieConfig::is_mla_layer(l)) ++n_mla;
            else ++n_hca;
        }
        size_t total = n_hca * per_hca + n_mla * per_mla;
        if (with_dspark) {
            total += (size_t)ErnieConfig::MTP_LAYERS * align_arena((size_t)DSparkCacheSlot::DS_CTX_RING * 512u * 2u);
            if (tap_rows > 0u) total += align_arena((size_t)tap_rows * 3ull * ErnieConfig::H * 2ull);
        }
        return total;
    }

    void allocate(MetalArena& arena, uint32_t max_context) {
        max_ctx = max_context;
        seq_len = 0;
        local_ring = local_ring_for(max_context);
        local_mask = local_ring - 1u;
        uint32_t max_wins = (max_ctx / ErnieConfig::COMPRESS_RATIO) + 2u;
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (!ErnieConfig::is_mla_layer(l)) {
                hca[l].local_kv  = arena.alloc((size_t)local_ring * 512u * 2u);
                hca[l].pooled_kv = arena.alloc((size_t)max_wins * 512u * 2u);
                hca[l].comp_kv   = arena.alloc((size_t)COMP_RING * 512u * sizeof(float));
                hca[l].comp_gate = arena.alloc((size_t)COMP_RING * 512u * sizeof(float));
            } else {
                mla[l].kv    = arena.alloc((size_t)max_ctx * 512u * 2u);
                mla[l].kpe   = arena.alloc((size_t)max_ctx * 64u * 2u);
                mla[l].idx_k = arena.alloc((size_t)max_ctx * 128u * 2u);
            }
        }
    }
};

// Exact Token-Boundary Prefix Cache snapshot!
// Owned per-snapshot MetalArena sized strictly to `snap_len` (NOT max_ctx_!), using ring-buffered
// HCA local_kv & DSpark ctx_kv and LRU eviction under MAX_PREFIX_BYTES (24 GiB).
struct PrefixSnapshot {
    std::unique_ptr<MetalArena> arena;
    std::vector<int32_t> tokens; // exact length = len
    uint32_t len = 0;
    uint32_t cap = 0;        // exact token capacity (= snap_len)
    uint32_t local_ring = 0; // 4096 or 8192
    size_t   bytes = 0;
    bool has_ds = false;
    int32_t greedy_first_tok = -1; // exact greedy argmax after tokens[0..len-1] for <2ms exact-repeat TTFT!
    Slice hca_local[ErnieConfig::NUM_LAYERS];     // [local_ring, 512] BF16
    Slice hca_pooled[ErnieConfig::NUM_LAYERS];    // [cap/128 + 2, 512] BF16
    Slice hca_comp_kv[ErnieConfig::NUM_LAYERS];   // [128, 512] F32 (partial last-window tail!)
    Slice hca_comp_gate[ErnieConfig::NUM_LAYERS]; // [128, 512] F32 (partial last-window tail!)
    Slice mla_kv[ErnieConfig::NUM_LAYERS];        // [cap, 512] BF16
    Slice mla_kpe[ErnieConfig::NUM_LAYERS];       // [cap, 64] BF16
    Slice mla_idx_k[ErnieConfig::NUM_LAYERS];     // [cap, 128] BF16
    Slice ds_ctx_kv[ErnieConfig::MTP_LAYERS];     // [DS_CTX_RING, 512] BF16
};

struct DSparkConfig {
    bool enabled = true;
    int block_size = ErnieConfig::DSPARK_BLOCK_SIZE; // 7 (1 anchor + 6 drafts)
    bool sample_from_anchor = true;   // true: L=6 [anchor, mask*5]
    bool use_multimax = false;        // apply target MultiMax on draft lm_head
    bool use_markov = true;           // apply VanillaMarkov transition head
    bool use_q8_draft = true;         // use Q8_0 draft lm_head (875 MB) & SLC Q8_0 markov_w2 (54.7 MB) (0% acc loss!)
    bool adaptive_prune = true;       // Wald's-Identity Bayes-Optimal verify depth pruner (100% lossless!)
    int c4_max_draft = 4;             // batched draft depth per stream for c2..c8
    int c4_m_cap = 24;                // max total verify tokens for c2..c4 (R5/R6 sweep winner!)
    int c8_m_cap = 32;                // max total verify tokens for c5..c8 (exact 1-M-tile sweet spot!)
    int c16_m_cap = 64;               // max total verify tokens for c9..c16 (exact 1-M-tile BM=64 Split-K!)
    int c16_max_draft = 3;            // batched draft depth per stream for c9..c16
    int c32_m_cap = 128;              // max total verify tokens for c17..c32 (R8: exact 2 full BM=64 tiles!)
    int c32_max_draft = 3;            // batched draft depth per stream for c17..c32 (32*3=96 <= 128!)
    int c64_m_cap = 192;              // max total verify tokens for c33..c64 (R8: exact 3 full BM=64 tiles!)
    int c64_max_draft = 2;            // batched draft depth per stream for c33..c64 (64*2=128 <= 128!)
    int moe_split_thresh = 2;         // c<=thresh -> zero-barrier GEMV, thresh<c<=16 -> nax16_db, c>16 -> 4-SG seg64
    bool use_sk64 = true;             // R7/R8 3D BM=64 Split-K FP8 NAX for B=33..192!
    bool sk_bm64 = true;              // R7/R8 Single-Weight-Read 3D BM=64 8-SG Split-K FP8 NAX!
    uint32_t sk_min_n = 4096u;        // min N for Split-K FP8 NAX
    bool use_moe_3way = true;         // R7/R8 3-bucket concurrent wave MoE (ver_r3 + nax16_db + 4-SG 8.5KB seg64)
    uint32_t moe_3way_max_b = 600u;   // max B using 3-way MoE (covers B=12..600 including cold bursts & 4K tail!)
    bool use_rag3d_r8 = true;         // R8 Zero-Blit 3D Ragged Batching (grid.z = B_slots for HCA + MLA + DSpark!)
    bool use_moe_4sg_r8 = true;       // R8 8.5KB 3-TG/core 4-SG BN=32 Bucket-2 MXFP4 MoE (B=12..600)!
    bool use_moe_4sg_pf_r8 = false;   // R8 A/B: 8-SG BN=64 wins B>1600 prefill (+3.5%); keep 4-SG for Bucket-2!
    bool moe_r8_force_bm128 = false;  // R8 parity test toggle: allow B<=1600 to exercise BM=128 4-SG MoE!
    int q8_lmhead_mode_r9 = 2;        // R9: 0=R8 m16, 2=R9 4-SG 8.5KB bm128
    bool bf16_lmhead_m128_r9 = true;  // R9: 4-SG 8.5KB BM=128 Target BF16 MultiMax lm_head (B>=33)
    bool moe_nax16_8k_r9 = true;      // R9 W2A: 8.5KB 3-TG/core BM=16 MXFP4 MoE NAX (B>=97, 0.000000 diff!)
    uint32_t fp8_seg128_4sg_min_b = 65u; // R9 W2B: Two-Band 8.5KB 4-SG BM=128 BN=32 FP8 NAX (B>=65 N<=4K & B=65..96,129..192 N<=8K!)
    bool fp8_seg128_4sg_pf_r9 = false;// R9 W2B: keep 8-SG seg128_r5 for prefill (B>192)
    uint32_t pf_chunk = 5120u;        // prefill chunk size (5120 -> 1-sweep 4K & 4-sweep 16K!)
    bool use_tree_br2 = true;
    double tree_pen_ms = 0.05;
    bool use_pld = true;              // Move 37 R8 Edit-Boundary >=10-Gram Escalating 15->31->63->127 PLD!
    float rope_base = ErnieConfig::MLA_ROPE_THETA; // 8000000.0
    uint32_t window_size = 128u;      // 128
};

// Unbiased Martingale / Wald's-Identity Online-Calibrated Bayes-Optimal Verify Depth Pruner!
// Maps raw draft confidence q in [0,1] -> calibrated acceptance prob p_hat(q) via 8-bin Beta-EMA,
// and picks k* maximizing E[emit(k)] / (T_draft + T_verify(k+1)) (c1) or global marginal-cost R* (c2..c64).
struct BayesPruner {
    static constexpr int NBINS = 8;
    double bin_a[2][NBINS]; // [0]=greedy (T=0), [1]=stochastic (T>0) -> zero cross-temperature poisoning!
    double bin_n[2][NBINS];
    double t_draft_c1 = 4.0;
    double t_draft_c4 = 5.0;
    double t_draft_c8 = 6.5;
    double t_draft_c16 = 6.8;
    double t_draft_c32 = 7.5;
    double t_draft_c64 = 10.0;
    double t_ver[193];

    BayesPruner() { reset(); }
    void reset() {
        for (int reg = 0; reg < 2; ++reg) {
            for (int b = 0; b < NBINS; ++b) {
                double mid = ((double)b + 0.5) / (double)NBINS;
                double p0 = std::min(0.96, std::max(0.12, std::pow(mid, reg == 0 ? 0.50 : 0.65)));
                bin_n[reg][b] = 2.0;
                bin_a[reg][b] = 2.0 * p0;
            }
        }
        t_draft_c1 = 4.0;
        t_draft_c4 = 5.0;
        t_draft_c8 = 5.8;
        t_draft_c16 = 6.2;
        t_draft_c32 = 8.6;
        t_draft_c64 = 9.5;
        // Measured M5 Ultra R9 T_verify(B) curve (Two-Band 4-SG FP8 NAX + 3-TG MoE + 4-SG BM=128 lm_head!)
        static const double init_tv[33] = {
            0.0, 19.3, 23.4, 25.9, 28.3, 30.3, 33.5, 35.4, 37.5,
            40.0, 42.5, 44.5, 46.2, 47.4, 48.5, 49.4, 50.5,
            51.4, 52.3, 53.2, 54.0, 54.9, 55.7, 56.6, 57.4,
            58.3, 59.1, 60.0, 60.8, 61.6, 62.5, 63.3, 64.1
        };
        for (int i = 0; i <= 32; ++i) t_ver[i] = init_tv[i];
        for (int i = 33; i <= 48; ++i) t_ver[i] = 64.1 + (i - 32) * 0.82;  // 77.3 @ B=48
        for (int i = 49; i <= 64; ++i) t_ver[i] = 77.3 + (i - 48) * 0.29;  // 82.0 @ B=64
        for (int i = 65; i <= 80; ++i) t_ver[i] = 82.0 + (i - 64) * 0.66;  // 92.5 @ B=80
        for (int i = 81; i <= 96; ++i) t_ver[i] = 92.5 + (i - 80) * 0.28;  // 97.0 @ B=96
        for (int i = 97; i <= 128; ++i) t_ver[i] = 97.0 + (i - 96) * 0.21; // 103.7 @ B=128 (Two-Band!)
        for (int i = 129; i <= 160; ++i) t_ver[i] = 103.7 + (i - 128) * 0.40; // 116.5 @ B=160
        for (int i = 161; i <= 192; ++i) t_ver[i] = 116.5 + (i - 160) * 0.22; // 123.5 @ B=192!
    }

    inline int bin_of(float q) const {
        int b = (int)(std::max(0.0f, std::min(0.9999f, q)) * (float)NBINS);
        return std::max(0, std::min(NBINS - 1, b));
    }

    inline double p_hat(float q, bool stoch = false) const {
        int reg = stoch ? 1 : 0;
        int b = bin_of(q);
        return std::max(0.04, std::min(0.985, bin_a[reg][b] / std::max(bin_n[reg][b], 1e-6)));
    }

    inline void observe(float q, bool accepted, bool stoch = false) {
        int reg = stoch ? 1 : 0;
        int b = bin_of(q);
        constexpr double DECAY = 0.985;
        bin_a[reg][b] = bin_a[reg][b] * DECAY + (accepted ? 1.0 : 0.0);
        bin_n[reg][b] = bin_n[reg][b] * DECAY + 1.0;
    }

    inline void observe_timing(uint32_t B_ver, double ver_ms, double draft_ms, uint32_t B_slots) {
        if (B_ver >= 1u && B_ver <= 192u && ver_ms > 1.0 && ver_ms < 600.0) {
            double old_v = t_ver[B_ver];
            double clamped = std::max(old_v * 0.70, std::min(old_v * 1.30, ver_ms));
            if (B_ver <= 16u) {
                // Exact per-B update in c1/c4 regime (steep B=1..8 curve; never blur B=1..8!)
                t_ver[B_ver] = 0.85 * old_v + 0.15 * clamped;
            } else {
                // Smooth proportional update across B=17..192 + monotonic projection -> ZERO fake B cliffs!
                double delta = 0.15 * (clamped - old_v);
                int bv = (int)B_ver;
                for (int j = std::max(17, bv - 24); j <= std::min(192, bv + 24); ++j) {
                    double w = 1.0 - std::abs(j - bv) / 25.0;
                    t_ver[j] = std::max(50.0, t_ver[j] + delta * w);
                }
                for (int j = bv + 1; j <= 192; ++j) {
                    if (t_ver[j] < t_ver[j - 1] + 0.12) t_ver[j] = t_ver[j - 1] + 0.12;
                }
                for (int j = bv - 1; j >= 17; --j) {
                    if (t_ver[j] > t_ver[j + 1] - 0.12) t_ver[j] = std::max(50.0, t_ver[j + 1] - 0.12);
                }
            }
        }
        if (draft_ms > 0.2 && draft_ms < 150.0) {
            double& td = (B_slots <= 1u) ? t_draft_c1 : ((B_slots <= 4u) ? t_draft_c4 : ((B_slots <= 8u) ? t_draft_c8 : ((B_slots <= 16u) ? t_draft_c16 : ((B_slots <= 32u) ? t_draft_c32 : t_draft_c64))));
            double clamped = std::max(td * 0.70, std::min(td * 1.30, draft_ms));
            td = 0.85 * td + 0.15 * clamped;
        }
    }

    inline void observe_timing(uint32_t B_ver, double ver_ms, double draft_ms, bool is_batch) {
        observe_timing(B_ver, ver_ms, draft_ms, is_batch ? 4u : 1u);
    }

    // Exact Wald's-Identity Bayes-Optimal c1 depth k* in [0..K_max]
    int choose_c1_depth(const float* q_conf, int K_max, bool stoch = false) const {
        double best_tps = 1.0 / (t_draft_c1 + t_ver[1]);
        int best_k = 0;
        double e_emit = 1.0;
        double surv = 1.0;
        for (int k = 1; k <= K_max; ++k) {
            surv *= p_hat(q_conf[k - 1], stoch);
            e_emit += surv;
            double tps = e_emit / (t_draft_c1 + t_ver[k + 1]);
            if (tps > best_tps) {
                best_tps = tps;
                best_k = k;
            }
        }
        // Keep >= 1 when p_hat(q0) is not hopeless so calibration stays fresh
        if (best_k == 0 && K_max >= 1 && p_hat(q_conf[0], stoch) >= 0.20) best_k = 1;
        return best_k;
    }

    // Zero-Extra-Pass Multi-Branch Tree (BR=2) Bayes-Optimal Selector:
    // Chooses (k0*, k1*) with 1 + k0 + k1 <= 8 maximizing E[emit(k0, k1)] / (T_draft + T_ver[1+k0+k1] + (k1>0 ? pen : 0))!
    void choose_c1_tree(const float* q0, int k0_max, const float* q1, int k1_max,
                        double pen_ms, int& out_k0, int& out_k1, bool stoch = false) const {
        double p0[8], e0[8];
        e0[0] = 0.0;
        double surv = 1.0;
        for (int k = 1; k <= k0_max; ++k) {
            p0[k - 1] = p_hat(q0[k - 1], stoch);
            surv *= p0[k - 1];
            e0[k] = e0[k - 1] + surv;
        }
        double e1[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (k1_max > 0 && k0_max > 0 && q1[0] > 0.02f) {
            // Conditional acceptance probability of b0 given a0 rejected!
            float q1_cond = std::min(0.95f, q1[0] / std::max(1.0f - q0[0], 0.05f));
            double p_b1_root = (1.0 - p0[0]) * p_hat(q1_cond, stoch);
            double s1 = p_b1_root;
            e1[1] = s1;
            for (int k = 2; k <= k1_max; ++k) {
                s1 *= p_hat(q1[k - 1], stoch);
                e1[k] = e1[k - 1] + s1;
            }
        }
        double best_tps = 1.0 / (t_draft_c1 + t_ver[1]);
        int bk0 = 0, bk1 = 0;
        for (int k0 = 1; k0 <= k0_max; ++k0) {
            int max_b1 = std::min(k1_max, 7 - k0);
            for (int k1 = 0; k1 <= max_b1; ++k1) {
                if (k1 > 0 && e1[k1] <= 1e-6) continue;
                int b_tot = 1 + k0 + k1;
                double e_emit = 1.0 + e0[k0] + e1[k1];
                double cost = t_draft_c1 + t_ver[b_tot] + ((k1 > 0) ? pen_ms : 0.0);
                double tps = e_emit / cost;
                if (tps > best_tps) {
                    best_tps = tps;
                    bk0 = k0;
                    bk1 = k1;
                }
            }
        }
        if (bk0 == 0 && k0_max >= 1 && p_hat(q0[0], stoch) >= 0.20) bk0 = 1;
        out_k0 = bk0;
        out_k1 = bk1;
    }

    // Move 37 Two-Regime Global-Optimal Multi-Stream Marginal-Cost R* Allocator for c2..c64!
    // Concave E_b(k_b) -> sorting all (b, j) by urgency-weighted marginal gain descending is global-optimal!
    void choose_c4_depths(const float q_conf[64][8], uint32_t B_slots, int L_draft, int M_cap,
                          const uint32_t* max_k_slot, uint32_t* k_out,
                          const int32_t* rem_tokens = nullptr, const float* temps = nullptr) const {
        struct Cand { uint32_t b; double gain; double score; };
        Cand cands[512];
        int n_c = 0;
        double avg_rem = 0.0;
        if (rem_tokens && B_slots > 1u) {
            for (uint32_t b = 0; b < B_slots; ++b) avg_rem += (double)std::max<int32_t>(1, rem_tokens[b]);
            avg_rem /= (double)B_slots;
        }
        for (uint32_t b = 0; b < B_slots; ++b) {
            k_out[b] = 0u;
            bool stoch = (temps != nullptr && temps[b] > 0.0f);
            double urg = 1.0;
            if (rem_tokens && avg_rem > 1.0) {
                double rel = ((double)std::max<int32_t>(1, rem_tokens[b]) - avg_rem) / std::max(avg_rem, 16.0);
                urg = 1.0 + 0.45 * std::max(-0.5, std::min(1.0, rel));
            }
            double surv = 1.0;
            int lim = std::min<int>(L_draft, (int)max_k_slot[b]);
            for (int j = 0; j < lim; ++j) {
                surv *= p_hat(q_conf[b][j], stoch);
                cands[n_c++] = {b, surv, surv * urg};
            }
        }
        std::sort(cands, cands + n_c, [](const Cand& a, const Cand& b) { return a.score > b.score; });

        double t_draft = (B_slots <= 4u) ? t_draft_c4 : ((B_slots <= 8u) ? t_draft_c8 : ((B_slots <= 16u) ? t_draft_c16 : ((B_slots <= 32u) ? t_draft_c32 : t_draft_c64)));
        int m_cur = (int)B_slots;
        double e_cur = (double)B_slots;
        double best_tps = e_cur / (t_draft + t_ver[std::min(192, m_cur)]);
        int best_r = 0;
        for (int r = 0; r < n_c && (m_cur + 1) <= M_cap; ++r) {
            m_cur++;
            e_cur += cands[r].gain;
            double tps = e_cur / (t_draft + t_ver[std::min(192, m_cur)]);
            if (tps > best_tps) {
                best_tps = tps;
                best_r = r + 1;
            }
        }
        for (int r = 0; r < best_r; ++r) {
            k_out[cands[r].b]++;
        }
        if (best_r == 0 && n_c > 0 && cands[0].gain >= 0.25 && ((int)B_slots + 1) <= M_cap) {
            k_out[cands[0].b] = 1u;
        }
    }
};

struct DSparkStats {
    uint64_t cycles = 0;
    uint64_t tree_cycles = 0;
    uint64_t br1_wins = 0;
    uint64_t pld_cycles = 0;
    uint64_t pld_accepted = 0;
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
    static constexpr uint32_t MAX_CHUNK = 5120u;
    static constexpr uint32_t MAX_SLOTS = 64u;
    static constexpr uint32_t MAX_VER_B = 192u;
    static constexpr uint32_t LAZY_INIT_CAP = 4096u;
    static constexpr uint32_t SLOT0_INIT_CAP = 32768u;
    static constexpr uint32_t DEFAULT_MAX_CTX = 1048576u;
    static constexpr size_t   IDX_SCORES_CAP_FLOATS = 128ull * 1024ull * 1024ull; // 512 MiB fixed scratch (>= 320 MiB o_abs alias)
    static constexpr size_t   MAX_PREFIX_ENTRIES = 4u;
    static constexpr size_t   MAX_PREFIX_BYTES = 24ull << 30; // 24 GiB prefix-cache budget

    static uint32_t next_slot_tier(uint32_t need, uint32_t max_ctx) {
        static constexpr uint32_t TIERS[] = {4096u, 32768u, 131072u, 262144u, 524288u, 1048576u};
        for (uint32_t t : TIERS) {
            if (t >= need) return std::min(t, max_ctx);
        }
        return max_ctx;
    }

    static uint32_t adaptive_pf_chunk(uint32_t base_chunk, size_t off) {
        uint32_t ch = std::max(512u, std::min(MAX_CHUNK, base_chunk));
        if (off >= 524288u) return std::min(ch, 1024u);
        if (off >= 262144u) return std::min(ch, 1536u);
        if (off >= 131072u) return std::min(ch, 2048u);
        return ch;
    }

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

    // Stack-Allocated FixedDist (<=64 entries, ZERO heap allocs!) + 4-Wide Unrolled CPU T>0 Verifier!
    struct FixedDist {
        int32_t ids[64];
        float probs[64];
        int count = 0;
    };

    static inline float fixed_prob_of(const FixedDist& d, int32_t tok) {
        int i = 0, n = d.count;
        for (; i + 4 <= n; i += 4) {
            if (d.ids[i]     == tok) return d.probs[i];
            if (d.ids[i + 1] == tok) return d.probs[i + 1];
            if (d.ids[i + 2] == tok) return d.probs[i + 2];
            if (d.ids[i + 3] == tok) return d.probs[i + 3];
        }
        for (; i < n; ++i) if (d.ids[i] == tok) return d.probs[i];
        return 0.0f;
    }

    static inline int32_t fixed_sample(const FixedDist& d, uint64_t& rng) {
        double u = rng_uniform(rng);
        double cum = 0.0;
        for (int i = 0; i < d.count; ++i) {
            cum += (double)d.probs[i];
            if (u < cum) return d.ids[i];
        }
        return d.count > 0 ? d.ids[d.count - 1] : 0;
    }

    static inline void fixed_build_residual(const FixedDist& p, const FixedDist& q, FixedDist& out) {
        out.count = 0;
        double sum = 0.0;
        for (int i = 0; i < p.count; ++i) {
            float diff = p.probs[i] - fixed_prob_of(q, p.ids[i]);
            if (diff > 0.0f) {
                out.ids[out.count] = p.ids[i];
                out.probs[out.count] = diff;
                out.count++;
                sum += (double)diff;
            }
        }
        if (sum > 1e-12) {
            float inv = (float)(1.0 / sum);
            for (int i = 0; i < out.count; ++i) out.probs[i] *= inv;
        } else {
            out = p;
        }
    }

    static inline void fixed_build_cond_alt(const FixedDist& q0, int32_t excl_tok, FixedDist& out) {
        out.count = 0;
        double sum = 0.0;
        for (int i = 0; i < q0.count; ++i) {
            if (q0.ids[i] == excl_tok) continue;
            out.ids[out.count] = q0.ids[i];
            out.probs[out.count] = q0.probs[i];
            out.count++;
            sum += (double)q0.probs[i];
        }
        if (sum > 1e-12) {
            float inv = (float)(1.0 / sum);
            for (int i = 0; i < out.count; ++i) out.probs[i] *= inv;
        }
    }

    static inline int32_t fixed_sample_residual(const FixedDist& p, const FixedDist& q, uint64_t& rng) {
        FixedDist res;
        fixed_build_residual(p, q, res);
        return fixed_sample(res, rng);
    }

    static inline bool read_fixed_gpu_dist(const int32_t* cnt_arr, const int32_t* ids_arr, const float* probs_arr,
                                           uint32_t r, FixedDist& out) {
        int32_t c = cnt_arr[r];
        if (c <= 0 || c > 64) return false;
        out.count = c;
        const int32_t* ip = ids_arr + (size_t)r * 64u;
        const float*   pp = probs_arr + (size_t)r * 64u;
        std::memcpy(out.ids, ip, (size_t)c * sizeof(int32_t));
        std::memcpy(out.probs, pp, (size_t)c * sizeof(float));
        return true;
    }

    static inline void vec_to_fixed(const std::vector<DistEntry>& v, FixedDist& out) {
        out.count = std::min<int>((int)v.size(), 64);
        for (int i = 0; i < out.count; ++i) { out.ids[i] = v[i].id; out.probs[i] = v[i].prob; }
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
              uint32_t max_ctx = DEFAULT_MAX_CTX, bool load_dspark = true, uint32_t num_slots = MAX_SLOTS) {
        double t0 = now_s();
        num_slots_ = std::max(1u, std::min(MAX_SLOTS, num_slots));
        max_ctx_ = std::max(256u, std::min(DEFAULT_MAX_CTX, max_ctx));
        if (const char* ev = std::getenv("ERNIE_KV_BUDGET_GB")) {
            long gb = std::atol(ev);
            if (gb >= 8 && gb <= 380) kv_budget_bytes_ = (size_t)gb << 30;
        }

        mm_set_qos_interactive();

        // 3-Way Parallel Cold Start: overlap Safetensors directory indexing with Metal 4.1 compilation & PSO builds!
        ergo::SafetensorsIndex pre_idx;
        bool pre_idx_ok = false;
        std::thread idx_thread([&]() {
            pre_idx_ok = pre_idx.load_directory(model_dir);
        });

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) {
            idx_thread.join();
            fprintf(stderr, "[engine] FATAL: mm_init(%s) failed\n", metallib_path.c_str());
            return false;
        }
        MMDeviceInfo info{};
        mm_get_device_info(ctx_, &info);
        fprintf(stderr, "[engine] Metal 4.1 device: %s (%.1f GiB RAM, metal4=%u, slots=%u [lazy], max_ctx=%u)\n",
                info.device_name, (double)info.memory_size / (1024.0*1024.0*1024.0),
                info.supports_metal4, num_slots_, max_ctx_);

        struct PsoSpec { const char* name; MMPipeline** dst; };
        PsoSpec specs[] = {
            {"first_touch_stripe", &pso_first_touch_},
            {"embed_broadcast_hc4", &pso_embed_},
            {"rms_norm_bf16", &pso_rms_},
            {"vec_add_bf16", &pso_vec_add_},
            {"mul_sigmoid_bf16", &pso_mul_sig_},
            {"copy_mean_hc4", &pso_tap_mean_},
            {"mhc_mix_proj_f32", &pso_mhc_mix_},
            {"mhc_sinkhorn_collapse_norm", &pso_mhc_sink_},
            {"mhc_expand_bf16", &pso_mhc_expand_},
            {"mhc_head_contract_norm", &pso_mhc_head_},
            {"gemv_fp8_b1", &pso_fp8_b1_},
            {"gemv_fp8_mb", &pso_fp8_mb_},
            {"gemv_fp8_gate_up_situ_b1", &pso_fp8_gu_situ_b1_},
            {"gemv_fp8_gate_up_situ_mb", &pso_fp8_gu_situ_},
            {"gemv_bf16_b1", &pso_bf16_b1_},
            {"gemv_bf16_mb", &pso_bf16_mb_},
            {"argmax_f32_stage1", &pso_argmax1_},
            {"argmax_f32_stage2", &pso_argmax2_},
            {"multi_router_scores_b1", &pso_router_scores_b1_},
            {"multi_router_scores_mb", &pso_router_scores_},
            {"multi_router_topk_select", &pso_router_topk_},
            {"moe_mxfp4_gate_up_situ_mb", &pso_moe_gu_},
            {"moe_mxfp4_down_mb", &pso_moe_down_},
            {"moe_combine_latent_norm_mb", &pso_moe_combine_},
            {"hca_q_norm_rope", &pso_hca_q_},
            {"hca_kv_norm_rope_write", &pso_hca_kv_},
            {"hca_comp_write_buf", &pso_hca_comp_w_},
            {"hca_compress_windows", &pso_hca_comp_p_},
            {"hca_sdpa_invrope", &pso_hca_sdpa_},
            {"vha_mix_bf16", &pso_vha_},
            {"mla_q_rope_embed", &pso_mla_q_},
            {"mla_kv_norm_rope_write", &pso_mla_kv_},
            {"mla_indexer_k_norm_rope_write", &pso_mla_idx_k_},
            {"mla_indexer_q_rope", &pso_mla_idx_q_},
            {"mla_indexer_score", &pso_mla_idx_score_},
            {"mla_indexer_topk_select", &pso_mla_idx_topk_},
            {"mla_sdpa_absorbed", &pso_mla_sdpa_},
            {"mla_unembed_out", &pso_mla_unembed_},
            {"gemm_fp8_nax", &pso_fp8_nax_},
            {"gemm_bf16_nax", &pso_bf16_nax_},
            {"situ_pair_bf16", &pso_situ_pair_},
            {"router_sigmoid_add_f32", &pso_router_sig_add_},
            {"moe_build_buckets", &pso_moe_buckets_},
            {"moe_mxfp4_bucket_gu_situ", &pso_moe_bkt_gu_},
            {"moe_mxfp4_bucket_down", &pso_moe_bkt_down_},
            {"moe_mxfp4_verify_gu_situ", &pso_moe_ver_gu_},
            {"moe_mxfp4_verify_down", &pso_moe_ver_down_},
            {"mla_indexer_score_nax", &pso_idx_score_nax_},
            {"vha_mix_nax", &pso_vha_nax_},
            {"dspark_blk_kv_norm_rope", &pso_ds_blk_kv_},
            {"dspark_hca_sdpa_invrope", &pso_ds_sdpa_},
            {"dspark_markov_step_stage1", &pso_ds_markov1_},
            {"dspark_markov_step_stage2", &pso_ds_markov2_},
            {"gemm_fp8_nax_m16", &pso_fp8_nax_m16_},
            {"gemm_fp8_nax_m32", &pso_fp8_nax_m32_},
            {"gemm_fp8_nax_m64", &pso_fp8_nax_m64_},
            {"gemm_fp8_nax_m128", &pso_fp8_nax_m128_},
            {"gemm_bf16_nax_m16", &pso_bf16_nax_m16_},
            {"gemm_bf16_nax_m32", &pso_bf16_nax_m32_},
            {"gemm_bf16_nax_m64", &pso_bf16_nax_m64_},
            {"f32_to_bf16_vec", &pso_f32_to_bf16_},
            {"moe_gather_x", &pso_moe_gather_x_},
            {"moe_mxfp4_nax_gate", &pso_moe_nax_gate_},
            {"moe_mxfp4_nax_up_situ", &pso_moe_nax_up_situ_},
            {"moe_mxfp4_nax_down", &pso_moe_nax_down_},
            {"moe_mxfp4_verify_gu_situ_r2", &pso_moe_ver_gu_r2_},
            {"moe_mxfp4_verify_down_r2", &pso_moe_ver_down_r2_},
            {"gemv_fp8_1r_mb16", &pso_fp8_1r_mb16_},
            {"mla_sdpa_mpp_pf", &pso_mla_sdpa_mpp_},
            {"hca_sdpa_mpp_pf", &pso_hca_sdpa_mpp_},
            {"mla_q_pe_rope_only", &pso_mla_q_pe_rope_},
            {"mla_q_embed_nax", &pso_mla_q_embed_nax_},
            {"mla_unembed_nax", &pso_mla_unembed_nax_},
            {"mla_indexer_score_nax_v2", &pso_idx_score_nax_v2_},
            {"mhc_mix_proj_f32_tiled", &pso_mhc_mix_tiled_},
            {"mhc_mix_proj_f32_allrows", &pso_mhc_mix_allrows_},
            {"moe_build_buckets_m", &pso_moe_buckets_m_},
            {"mla_indexer_topk_radix8", &pso_mla_idx_topk_r8_},
            {"gemv_q8_0_lmhead_mb", &pso_q8_lmhead_mb_},
            {"gemm_q8_0_lmhead_nax_m16", &pso_q8_lmhead_nax_},
            {"dspark_markov_q8_stage1", &pso_ds_markov_q8_1_},
            {"dspark_markov_q8_stage2", &pso_ds_markov_q8_2_},
            {"argmax_f32_stage2_with_max", &pso_argmax2_max_},
            {"gpu_cands_zero", &pso_cands_zero_},
            {"gpu_filter_cands_stage1", &pso_cands_s1_},
            {"gpu_filter_cands_sample_stage2", &pso_cands_s2_},
            {"gemv_fp8_b1_r3", &pso_fp8_b1_r3_},
            {"gemv_fp8_mb_r3", &pso_fp8_mb_r3_},
            {"gemv_fp8_mb_hi_r3", &pso_fp8_mb_hi_r3_},
            {"gemv_bf16_mb_r3", &pso_bf16_mb_r3_},
            {"gemv_bf16_mb_hi_r3", &pso_bf16_mb_hi_r3_},
            {"gemm_fp8_nax_r3_m16", &pso_fp8_nax_r3_m16_},
            {"gemm_fp8_nax_r3_m32", &pso_fp8_nax_r3_m32_},
            {"gemm_fp8_nax_r3_m64", &pso_fp8_nax_r3_m64_},
            {"gemm_fp8_nax_r3_m128", &pso_fp8_nax_r3_m128_},
            {"gemm_fp8_nax_sk_m8", &pso_fp8_sk_m8_},
            {"gemm_fp8_nax_sk_m16", &pso_fp8_sk_m16_},
            {"gemm_fp8_nax_sk_m32", &pso_fp8_sk_m32_},
            {"splitk_reduce_fp8_bf16", &pso_sk_reduce_bf16_},
            {"ernie_router_topk_and_buckets", &pso_router_bkt_r3_},
            {"moe_mxfp4_verify_gu_situ_r3", &pso_moe_ver_gu_r3_},
            {"moe_mxfp4_verify_down_r3", &pso_moe_ver_dn_r3_},
            {"moe_build_buckets_r3", &pso_moe_bkt_r3_},
            {"moe_mxfp4_nax_gu_situ_bn32", &pso_moe_nax_gu_bn32_},
            {"moe_mxfp4_nax_down_r3", &pso_moe_nax_dn_r3_},
            {"mla_sdpa_mpp_pf_r3", &pso_mla_sdpa_mpp_r3_},
            {"hca_sdpa_mpp_pf_r3", &pso_hca_sdpa_mpp_r3_},
            {"mla_q_embed_nax_m16", &pso_mla_q_emb_m16_},
            {"mla_unembed_nax_m16", &pso_mla_unemb_m16_},
            {"dspark_hca_sdpa_shared", &pso_ds_sdpa_sh_},
            {"hca_sdpa_shared", &pso_hca_sdpa_sh_},
            {"mla_sdpa_direct_r3", &pso_mla_sdpa_dir_r3_},
            {"hca_sdpa_fast_r3", &pso_hca_sdpa_fast_},
            {"dspark_hca_sdpa_fast_r3", &pso_ds_sdpa_fast_},
            {"mla_sdpa_fast_r3", &pso_mla_sdpa_fast_},
            {"moe_build_buckets_32_r3", &pso_moe_bkt32_r3_},
            {"moe_mxfp4_nax_gu_situ_bm32_bn64", &pso_moe_gu_bm32_64_},
            {"mla_indexer_score_nax_v3", &pso_idx_score_v3_},
            {"dspark_markov_q8_step0_top2_s1", &pso_ds_mk_top2_s1_},
            {"dspark_markov_q8_step0_top2_s2", &pso_ds_mk_top2_s2_},
            {"gpu_filter_cands_sample_stage2_r3", &pso_cands_s2_r3_},
            {"hca_q_norm_rope_tree_r3", &pso_hca_q_tree_},
            {"hca_kv_norm_rope_write_tree_r3", &pso_hca_kv_tree_},
            {"hca_sdpa_tree_r3", &pso_hca_sdpa_tree_},
            {"mla_kv_norm_rope_write_tree_r3", &pso_mla_kv_tree_},
            {"mla_idx_k_norm_rope_write_tree_r3", &pso_mla_idx_k_tree_},
            {"mla_q_pe_rope_tree_r3", &pso_mla_q_pe_tree_},
            {"mla_sdpa_tree_r3", &pso_mla_sdpa_tree_},
            {"moe_build_buckets_128_r4", &pso_moe_bkt128_r4_},
            {"moe_mxfp4_up_seg128_r4", &pso_moe_up_seg128_r4_},
            {"moe_mxfp4_dn_seg128_r4", &pso_moe_dn_seg128_r4_},
            {"gemm_fp8_seg128_r4", &pso_fp8_seg128_r4_},
            {"vha_mix_nax_sig_r4", &pso_vha_nax_sig_r4_},
            {"gemm_fp8_nax_sk_bn32_m8_r4", &pso_fp8_sk32_m8_r4_},
            {"gemm_fp8_nax_sk_bn32_m16_r4", &pso_fp8_sk32_m16_r4_},
            {"gemm_fp8_nax_sk_bn32_m32_r4", &pso_fp8_sk32_m32_r4_},
            // Move 37 Round 5 Super-Kernels
            {"mla_sdpa_exact4_r5", &pso_mla_sdpa_r5_},
            {"hca_sdpa_exact4_r5", &pso_hca_sdpa_r5_},
            {"mhc_mix_proj_f32_r5", &pso_mhc_mix_r5_},
            {"gemm_bf16_seg128_r5", &pso_bf16_seg128_r5_},
            {"mla_indexer_score_r5", &pso_idx_score_r5_},
            {"gemm_fp8_seg128_r5", &pso_fp8_seg128_r5_},
            {"moe_mxfp4_up_seg64_r5", &pso_moe_up_seg64_r5_},
            {"moe_mxfp4_dn_seg64_r5", &pso_moe_dn_seg64_r5_},
            // Move 37 Round 6 Super-Kernels (Count-Split Double-Buffered BM=16 MXFP4 NAX!)
            {"moe_router_bkt_split_r6", &pso_router_bkt_split_r6_},
            {"moe_mxfp4_nax16_db_gu", &pso_moe_nax16_db_gu_},
            {"moe_mxfp4_nax16_db_dn", &pso_moe_nax16_db_dn_},
            // Move 37 Round 7 Super-Kernels (Single-Read BM=64 Split-K, 3-Way Concurrent MoE, 2-Source HCA Comp!)
            {"gemm_fp8_nax_sk_m32_r7", &pso_fp8_sk_m32_r7_},
            {"gemm_fp8_nax_sk_m64_r7", &pso_fp8_sk_m64_r7_},
            {"moe_router_bkt_3way_r7", &pso_router_bkt_3way_r7_},
            {"moe_build_buckets_3way_r7", &pso_moe_bkt_3way_r7_},
            {"moe_mxfp4_up_seg64_unsorted_r7", &pso_moe_up_seg64_u_r7_},
            {"moe_mxfp4_dn_seg64_unsorted_r7", &pso_moe_dn_seg64_u_r7_},
            {"hca_compress_windows_2src_r7", &pso_hca_comp_p2_r7_},
            {"hca_comp_write_tail_r7", &pso_hca_comp_tail_r7_},
            // Move 37 Round 8 Super-Kernels (3D Ragged HCA/MLA/DSpark + Zero-Scatter Contiguous MoE Prefill!)
            {"hca_kv_comp_write_rag_r8", &pso_hca_kv_comp_rag_r8_},
            {"hca_q_norm_rope_rag_r8", &pso_hca_q_rag_r8_},
            {"hca_sdpa_fast_rag_r8", &pso_hca_sdpa_rag_r8_},
            {"mla_kv_idx_write_rag_r8", &pso_mla_kv_idx_rag_r8_},
            {"mla_q_pe_rope_rag_r8", &pso_mla_q_pe_rag_r8_},
            {"mla_sdpa_fast_rag_r8", &pso_mla_sdpa_rag_r8_},
            {"dspark_gather_tap_rag_r8", &pso_ds_gather_tap_rag_r8_},
            {"hca_kv_inject_rag_r8", &pso_hca_kv_inj_rag_r8_},
            {"dspark_blk_kv_rag_r8", &pso_ds_blk_kv_rag_r8_},
            {"dspark_q_rope_rag_r8", &pso_ds_q_rope_rag_r8_},
            {"dspark_sdpa_fast_rag_r8", &pso_ds_sdpa_rag_r8_},
            {"moe_router_bkt_3way_r8", &pso_router_bkt_3way_r8_},
            {"moe_build_buckets_3way_r8", &pso_moe_bkt_3way_r8_},
            {"moe_mxfp4_up_seg64_4sg_r8", &pso_moe_up_seg64_4sg_r8_},
            {"moe_mxfp4_dn_seg64_4sg_r8", &pso_moe_dn_seg64_4sg_r8_},
            {"moe_build_buckets_128_4sg_r8", &pso_moe_bkt128_4sg_r8_},
            {"moe_mxfp4_up_seg128_4sg_r8", &pso_moe_up_seg128_4sg_r8_},
            {"moe_mxfp4_dn_seg128_4sg_r8", &pso_moe_dn_seg128_4sg_r8_},
            // Move 37 Round 9 Super-Kernels (4-SG 8.5KB Q8/BF16 lm_head + 8-SG Lockstep Flash MLA/HCA + 3-TG/core MoE/FP8!)
            {"gemm_q8_0_lmhead_nax_bm128_r9", &pso_q8_lmhead_bm128_r9_},
            {"gemm_bf16_lmhead_m128_r9", &pso_bf16_lmhead_m128_r9_},
            {"mla_sdpa_exact8_bk128_r9", &pso_mla_sdpa_8sg128_r9_},
            {"hca_sdpa_exact8_bk128_r9", &pso_hca_sdpa_8sg128_r9_},
            {"mhc_head_gather_r9", &pso_mhc_head_gather_r9_},
            {"hca_sdpa_exact4_rag_r9", &pso_hca_sdpa_exact4_rag_r9_},
            {"mla_sdpa_exact4_rag_r9", &pso_mla_sdpa_exact4_rag_r9_},
            {"moe_mxfp4_nax16_8k_r9_gu", &pso_moe_nax16_8k_r9_gu_},
            {"moe_mxfp4_nax16_8k_r9_dn", &pso_moe_nax16_8k_r9_dn_},
            {"gemm_fp8_seg128_4sg_r9", &pso_fp8_seg128_4sg_r9_},
        };
        constexpr int N_PSOS = (int)(sizeof(specs) / sizeof(specs[0]));
        const char* pso_names[N_PSOS];
        MMPipeline* pso_out[N_PSOS];
        for (int i = 0; i < N_PSOS; ++i) pso_names[i] = specs[i].name;
        int pso_rc = mm_pipelines_create_batch(ctx_, pso_names, pso_out, N_PSOS);
        for (int i = 0; i < N_PSOS; ++i) *specs[i].dst = pso_out[i];

        idx_thread.join();
        if (pso_rc != 0) {
            fprintf(stderr, "[engine] FATAL: one or more Metal pipelines failed to compile\n");
            return false;
        }
        if (!pre_idx_ok) {
            fprintf(stderr, "[engine] FATAL: failed to index safetensors in %s\n", model_dir.c_str());
            return false;
        }

        double t_after_pso = now_s();
        at_ = mm_argtable_create(ctx_, 16);

        // Pre-allocate scratch + slot 0 BEFORE w_.load() so mm_residency_commit() runs ONCE (saves ~1.2s cold start!)
        kv_arena_ = new MetalArena(ctx_, 3200ull << 20, 3200ull << 20, false, false);
        alloc_scratch(*kv_arena_, max_ctx_);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            slot_arenas_[s] = nullptr;
            slot_allocated_[s] = false;
            pld_streak_[s] = 0;
        }
        // Allocate slot 0 KV + DSpark at SLOT0_INIT_CAP (32K = ~0.59 GiB cold!) and grow lazily up to max_ctx_
        {
            uint32_t cap0 = std::min(max_ctx_, SLOT0_INIT_CAP);
            size_t est = KVCacheSlot::estimate_bytes(cap0, load_dspark, 128u);
            size_t slab_bytes = std::min<size_t>(est, (size_t)(4ull << 30));
            slot_arenas_[0] = new MetalArena(ctx_, slab_bytes, est, false, false);
            kv_[0].allocate(*slot_arenas_[0], cap0);
            if (load_dspark) ds_kv_[0].allocate(*slot_arenas_[0], cap0, 128u);
            slot_allocated_[0] = true;
        }
        double t_after_kv = now_s();

        weight_arena_ = new MetalArena(ctx_, MetalArena::SLAB_SIZE, 0, false, false);
        if (!w_.load(model_dir, *weight_arena_, pso_first_touch_, load_dspark, &pre_idx)) {
            fprintf(stderr, "[engine] FATAL: weight load failed\n");
            return false;
        }
        double t_after_w = now_s();

        if (const char* ev = std::getenv("ERNIE_MOE_SPLIT_THRESH")) ds_cfg_.moe_split_thresh = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_C4_M_CAP")) ds_cfg_.c4_m_cap = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_C8_M_CAP")) ds_cfg_.c8_m_cap = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_C16_M_CAP")) ds_cfg_.c16_m_cap = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_C16_LDRAFT")) ds_cfg_.c16_max_draft = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_C32_M_CAP")) ds_cfg_.c32_m_cap = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_C32_LDRAFT")) ds_cfg_.c32_max_draft = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_C64_M_CAP")) ds_cfg_.c64_m_cap = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_C64_LDRAFT")) ds_cfg_.c64_max_draft = std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_R7_SK64")) ds_cfg_.use_sk64 = (std::atoi(ev) != 0);
        if (const char* ev = std::getenv("ERNIE_R7_SK_BM64")) ds_cfg_.sk_bm64 = (std::atoi(ev) != 0);
        if (const char* ev = std::getenv("ERNIE_R7_SK_MIN_N")) ds_cfg_.sk_min_n = (uint32_t)std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_R7_MOE_3WAY")) ds_cfg_.use_moe_3way = (std::atoi(ev) != 0);
        if (const char* ev = std::getenv("ERNIE_R7_MOE_3WAY_MAX_B")) ds_cfg_.moe_3way_max_b = (uint32_t)std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_RAG3D_R8")) ds_cfg_.use_rag3d_r8 = (std::atoi(ev) != 0);
        if (const char* ev = std::getenv("ERNIE_MOE_4SG_R8")) ds_cfg_.use_moe_4sg_r8 = (std::atoi(ev) != 0);
        if (const char* ev = std::getenv("ERNIE_MOE_4SG_PF_R8")) ds_cfg_.use_moe_4sg_pf_r8 = (std::atoi(ev) != 0);
        if (const char* ev = std::getenv("ERNIE_MOE_NAX16_8K_R9")) ds_cfg_.moe_nax16_8k_r9 = (std::atoi(ev) != 0);
        if (const char* ev = std::getenv("ERNIE_FP8_4SG_MIN_B")) ds_cfg_.fp8_seg128_4sg_min_b = (uint32_t)std::atoi(ev);
        if (const char* ev = std::getenv("ERNIE_FP8_4SG_PF_R9")) ds_cfg_.fp8_seg128_4sg_pf_r9 = (std::atoi(ev) != 0);
        if (const char* ev = std::getenv("ERNIE_PF_CHUNK")) ds_cfg_.pf_chunk = std::max(512u, std::min(MAX_CHUNK, (uint32_t)std::atoi(ev)));

        double dt = now_s() - t0;
        size_t kv0_bytes = slot_arenas_[0] ? slot_arenas_[0]->total_allocated_bytes() : 0ull;
        fprintf(stderr, "[engine] Ready in %.2fs (metal+pso+idx=%.2fs, kv=%.2fs, weights=%.2fs | w=%.2f GiB, scratch+slot0=%.2f GiB, lazy_slots=%u)\n",
                dt, t_after_pso - t0, t_after_kv - t_after_pso, t_after_w - t_after_kv,
                (double)weight_arena_->total_allocated_bytes() / (1024.0*1024.0*1024.0),
                (double)(kv_arena_->total_allocated_bytes() + kv0_bytes) / (1024.0*1024.0*1024.0),
                num_slots_);
        return true;
    }

    uint32_t slot_capacity(int slot) const {
        if (slot < 0 || slot >= (int)MAX_SLOTS || !slot_allocated_[slot]) return 0u;
        return kv_[slot].max_ctx;
    }

    size_t total_kv_bytes() const {
        size_t sum = prefix_cache_bytes_;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (slot_arenas_[s]) sum += slot_arenas_[s]->total_allocated_bytes();
        }
        return sum;
    }

    // Reclaim prefix cache entries & idle large KV slots so total KV stays safely inside kv_budget_bytes_!
    void reclaim_idle_slots_if_needed(const std::vector<uint32_t>& free_slots, size_t need_bytes) {
        if (total_kv_bytes() + need_bytes <= kv_budget_bytes_) return;
        bool freed_any = false;
        while (!prefix_cache_.empty() && total_kv_bytes() + need_bytes > kv_budget_bytes_) {
            prefix_cache_bytes_ -= prefix_cache_.front()->bytes;
            prefix_cache_.pop_front();
            freed_any = true;
        }
        if (total_kv_bytes() + need_bytes > kv_budget_bytes_) {
            std::vector<std::pair<size_t, uint32_t>> cands;
            cands.reserve(free_slots.size());
            for (uint32_t s : free_slots) {
                if (s < MAX_SLOTS && slot_allocated_[s] && slot_arenas_[s]) {
                    size_t sb = slot_arenas_[s]->total_allocated_bytes();
                    if (s == 0u && kv_[s].max_ctx <= SLOT0_INIT_CAP) continue;
                    cands.push_back({sb, s});
                }
            }
            std::sort(cands.begin(), cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& c : cands) {
                if (total_kv_bytes() + need_bytes <= kv_budget_bytes_) break;
                uint32_t s = c.second;
                delete slot_arenas_[s];
                slot_arenas_[s] = nullptr;
                slot_allocated_[s] = false;
                kv_[s] = {};
                ds_kv_[s] = {};
                pending_pf_ds_n_[s] = 0u;
                pending_snap_len_[s] = 0u;
                pending_restore_snap_[s].reset();
                pending_restore_len_[s] = 0u;
                live_exact_len_[s] = 0u;
                live_exact_first_tok_[s] = -1;
                history_[s].clear();
                freed_any = true;
            }
        }
        if (freed_any) mm_residency_commit(ctx_);
    }

    void ensure_slot_capacity(int slot, uint32_t need_ctx, bool commit = true) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        uint32_t req = std::min(max_ctx_, std::max(need_ctx, 1u));
        uint32_t tap_rows = (slot == 0) ? 128u : 16u;
        if (!slot_allocated_[slot]) {
            uint32_t min_cap = (slot == 0) ? std::min(max_ctx_, SLOT0_INIT_CAP) : LAZY_INIT_CAP;
            uint32_t cap = next_slot_tier(std::max(req, min_cap), max_ctx_);
            size_t est = KVCacheSlot::estimate_bytes(cap, w_.dspark.loaded, tap_rows);
            size_t slab_bytes = std::min<size_t>(est, (size_t)(4ull << 30));
            slot_arenas_[slot] = new MetalArena(ctx_, slab_bytes, est, false, false);
            kv_[slot].allocate(*slot_arenas_[slot], cap);
            if (w_.dspark.loaded) ds_kv_[slot].allocate(*slot_arenas_[slot], cap, tap_rows);
            slot_allocated_[slot] = true;
            if (commit) mm_residency_commit(ctx_);
            return;
        }
        if (kv_[slot].max_ctx >= req) return;

        // Grow slot to next elastic tier (4K -> 32K -> 131K -> 262K -> 524K -> 1M)!
        uint32_t new_cap = next_slot_tier(req, max_ctx_);
        uint32_t old_seq = kv_[slot].seq_len;
        uint32_t old_ds_len = ds_kv_[slot].ctx_len;
        uint32_t old_ds_pend = ds_kv_[slot].pending_n;
        bool has_live_state = (old_seq > 0u) || (w_.dspark.loaded && (old_ds_len > 0u || old_ds_pend > 0u));

        size_t est = KVCacheSlot::estimate_bytes(new_cap, w_.dspark.loaded, tap_rows);
        size_t slab_bytes = std::min<size_t>(est, (size_t)(4ull << 30));

        if (!has_live_state) {
            // Empty slot: free old arena FIRST to avoid transient peak RSS overlap!
            delete slot_arenas_[slot];
            slot_arenas_[slot] = new MetalArena(ctx_, slab_bytes, est, false, false);
            kv_[slot].allocate(*slot_arenas_[slot], new_cap);
            if (w_.dspark.loaded) ds_kv_[slot].allocate(*slot_arenas_[slot], new_cap, tap_rows);
            if (commit) mm_residency_commit(ctx_);
            return;
        }

        KVCacheSlot old_kv = kv_[slot];
        DSparkCacheSlot old_ds = ds_kv_[slot];
        MetalArena* old_arena = slot_arenas_[slot];

        MetalArena* new_arena = new MetalArena(ctx_, slab_bytes, est, false, false);
        KVCacheSlot new_kv;
        new_kv.allocate(*new_arena, new_cap);
        new_kv.seq_len = old_seq;
        DSparkCacheSlot new_ds;
        if (w_.dspark.loaded) {
            new_ds.allocate(*new_arena, new_cap, tap_rows);
            new_ds.ctx_len = old_ds_len;
            new_ds.pending_n = old_ds_pend;
        }
        mm_residency_commit(ctx_);

        {
            uint32_t n_wins = old_seq / ErnieConfig::COMPRESS_RATIO;
            uint32_t loc_cnt = std::min<uint32_t>(old_seq, old_kv.local_ring);
            uint32_t loc_first = old_seq - loc_cnt;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (old_seq > 0u) {
                for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
                    if (!ErnieConfig::is_mla_layer(l)) {
                        encode_copy_ring_rows(old_kv.hca[l].local_kv, old_kv.local_mask,
                                              new_kv.hca[l].local_kv, new_kv.local_mask,
                                              loc_first, loc_cnt, 512u * 2u);
                        if (n_wins > 0u) {
                            mm_enc_copy_buf(ctx_, old_kv.hca[l].pooled_kv.buf, old_kv.hca[l].pooled_kv.offset,
                                            new_kv.hca[l].pooled_kv.buf, new_kv.hca[l].pooled_kv.offset, (size_t)n_wins * 512u * 2u);
                        }
                        mm_enc_copy_buf(ctx_, old_kv.hca[l].comp_kv.buf, old_kv.hca[l].comp_kv.offset,
                                        new_kv.hca[l].comp_kv.buf, new_kv.hca[l].comp_kv.offset, (size_t)KVCacheSlot::COMP_RING * 512u * sizeof(float));
                        mm_enc_copy_buf(ctx_, old_kv.hca[l].comp_gate.buf, old_kv.hca[l].comp_gate.offset,
                                        new_kv.hca[l].comp_gate.buf, new_kv.hca[l].comp_gate.offset, (size_t)KVCacheSlot::COMP_RING * 512u * sizeof(float));
                    } else {
                        mm_enc_copy_buf(ctx_, old_kv.mla[l].kv.buf, old_kv.mla[l].kv.offset,
                                        new_kv.mla[l].kv.buf, new_kv.mla[l].kv.offset, (size_t)old_seq * 512u * 2u);
                        mm_enc_copy_buf(ctx_, old_kv.mla[l].kpe.buf, old_kv.mla[l].kpe.offset,
                                        new_kv.mla[l].kpe.buf, new_kv.mla[l].kpe.offset, (size_t)old_seq * 64u * 2u);
                        mm_enc_copy_buf(ctx_, old_kv.mla[l].idx_k.buf, old_kv.mla[l].idx_k.offset,
                                        new_kv.mla[l].idx_k.buf, new_kv.mla[l].idx_k.offset, (size_t)old_seq * 128u * 2u);
                    }
                }
            }
            if (w_.dspark.loaded) {
                if (old_ds_len > 0u) {
                    uint32_t ds_cnt = std::min<uint32_t>(old_ds_len, DSparkCacheSlot::DS_CTX_RING);
                    uint32_t ds_first = old_ds_len - ds_cnt;
                    for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                        encode_copy_ring_rows(old_ds.ctx_kv[ml], DSparkCacheSlot::DS_CTX_MASK,
                                              new_ds.ctx_kv[ml], DSparkCacheSlot::DS_CTX_MASK,
                                              ds_first, ds_cnt, 512u * 2u);
                    }
                }
                if (old_ds_pend > 0u) {
                    mm_enc_copy_buf(ctx_, old_ds.pending_tap.buf, old_ds.pending_tap.offset,
                                    new_ds.pending_tap.buf, new_ds.pending_tap.offset,
                                    (size_t)old_ds_pend * 3ull * ErnieConfig::H * 2ull);
                }
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }

        slot_arenas_[slot] = new_arena;
        kv_[slot] = new_kv;
        if (w_.dspark.loaded) ds_kv_[slot] = new_ds;
        delete old_arena;
        mm_residency_commit(ctx_);
    }

    void ensure_slot_allocated(int slot, bool commit = true) {
        ensure_slot_capacity(slot, (slot == 0) ? std::min(max_ctx_, SLOT0_INIT_CAP) : 1u, commit);
    }

    void ensure_slots_allocated(const int32_t* slots, uint32_t B_slots) {
        bool any = false;
        for (uint32_t b = 0; b < B_slots; ++b) {
            int s = slots[b];
            if (s >= 0 && s < (int)MAX_SLOTS && !slot_allocated_[s]) {
                ensure_slot_capacity(s, (s == 0) ? std::min(max_ctx_, SLOT0_INIT_CAP) : 1u, false);
                any = true;
            }
        }
        if (any) mm_residency_commit(ctx_);
    }

    void destroy() {
        if (!ctx_) return;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) pending_restore_snap_[s].reset();
        prefix_cache_.clear();
        prefix_cache_bytes_ = 0;
        mm_residency_release(ctx_);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            delete slot_arenas_[s];
            slot_arenas_[s] = nullptr;
            slot_allocated_[s] = false;
        }
        delete kv_arena_; kv_arena_ = nullptr;
        delete weight_arena_; weight_arena_ = nullptr;
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    void reset_slot(int slot = 0) {
        ensure_slot_allocated(slot);
        kv_[slot].seq_len = 0;
        ds_kv_[slot].ctx_len = 0;
        ds_kv_[slot].pending_n = 0;
        pending_pf_ds_n_[slot] = 0;
        pending_restore_snap_[slot].reset();
        pending_restore_len_[slot] = 0;
        live_exact_len_[slot] = 0;
        live_exact_first_tok_[slot] = -1;
        history_[slot].clear();
        pld_cooldown_[slot] = 0;
        pld_streak_[slot] = 0;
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
                                float gpu_extract_temp = 0.0f, int gpu_extract_topk = 0, float gpu_extract_topp = 1.0f,
                                uint32_t br1_off = 0u) {
        ensure_slot_allocated(slot);
        if (kv_[slot].seq_len + B > kv_[slot].max_ctx) {
            ensure_slot_capacity(slot, kv_[slot].seq_len + B, true);
        }
        for (uint32_t s = 0; s < num_slots_; ++s) { if (pending_pf_ds_n_[s] > 0u) flush_pending_prefill_dspark((int)s); }
        auto& kvs = kv_[slot];
        auto& dss = ds_kv_[slot];
        uint32_t start_pos = kvs.seq_len;
        std::memcpy(s_token_ids_.cpu_ptr, ids, B * sizeof(int32_t));

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // If tapping into per-slot pending_tap and prior verify taps are still pending (e.g. PLD skipped draft),
        // flush them into ds_kv_[slot] inside the SAME command buffer before layer 40 overwrites pending_tap!
        if (tap_dspark && !inject_dspark_now && w_.dspark.loaded && dss.pending_n > 0u) {
            encode_dspark_inject_ctx(slot, dss.pending_tap.gpu_addr, dss.pending_n, dss.ctx_len);
            dss.ctx_len += dss.pending_n;
            dss.pending_n = 0u;
        }

        // 1. Embed & broadcast to 4 mHC streams -> s_hc_a_ [B, 4, 4096]
        {
            struct { uint32_t B, H, hc_mult; } ep{B, ErnieConfig::H, ErnieConfig::HC_MULT};
            bind_and_dispatch(pso_embed_, {s_token_ids_.gpu_addr, w_.embed_tokens.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (ErnieConfig::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
        }

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;
        uint64_t tap_dst_addr = (tap_dspark && !inject_dspark_now && B <= dss.tap_cap)
            ? dss.pending_tap.gpu_addr
            : s_tap_h_.gpu_addr;

        int last_l = (stop_after_layer >= 0) ? std::min(stop_after_layer, ErnieConfig::NUM_LAYERS - 1)
                                             : (ErnieConfig::NUM_LAYERS - 1);

        for (int l = 0; l <= last_l; ++l) {
            const LayerWeights& lw = w_.layers[l];

            encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, B);
            if (!lw.is_mla) {
                encode_hca_attn(lw.hca, kvs.hca[l], kvs.local_mask, B, start_pos, br1_off);
            } else {
                encode_mla_attn(lw.mla, kvs.mla[l], B, start_pos, br1_off);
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
        ensure_slots_allocated(slots, B);
        for (uint32_t b = 0; b < B; ++b) {
            int s = slots[b];
            if (kv_[s].seq_len + 2u > kv_[s].max_ctx && kv_[s].max_ctx < max_ctx_) {
                ensure_slot_capacity(s, kv_[s].seq_len + 2u, true);
            }
        }
        std::memcpy(s_token_ids_.cpu_ptr, ids, B * sizeof(int32_t));
        uint32_t pos[MAX_SLOTS];
        for (uint32_t b = 0; b < B; ++b) pos[b] = kv_[slots[b]].seq_len;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // Flush any deferred prefill DSpark taps before overwriting s_tap_h_
        if (w_.dspark.loaded) {
            for (uint32_t s = 0; s < num_slots_; ++s) {
                if (pending_pf_ds_n_[s] > 0u) {
                    uint32_t pn = pending_pf_ds_n_[s]; pending_pf_ds_n_[s] = 0u;
                    uint32_t keep = std::min<uint32_t>(pn, 256u), skip = pn - keep;
                    uint64_t tb = (pn <= ds_kv_[s].tap_cap) ? ds_kv_[s].pending_tap.gpu_addr : s_tap_h_.gpu_addr;
                    ds_kv_[s].ctx_len += skip;
                    encode_dspark_inject_ctx((int)s, tb + (uint64_t)skip * 3ull * ErnieConfig::H * 2ull, keep, ds_kv_[s].ctx_len);
                    ds_kv_[s].ctx_len += keep;
                }
            }
        }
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
                uint32_t ones[MAX_SLOTS];
                for (uint32_t b = 0; b < B; ++b) ones[b] = 1u;
                encode_hca_attn_multislot(lw.hca, l, slots, pos, B, ones);
            } else {
                uint32_t ones[MAX_SLOTS];
                for (uint32_t b = 0; b < B; ++b) ones[b] = 1u;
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
                    struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                        1u, dss.ctx_len, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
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

    // Exact Token-Boundary Prefix-Cached Prefill for `slot`!
    // Supports both greedy (temp <= 0) and exact stochastic sampling (temp > 0).
    int32_t prefill_slot_cached(int slot, const std::vector<int32_t>& prompt_ids, bool for_dspark,
                                float temp, int top_k, float top_p, uint64_t& rng,
                                uint32_t* cached_tokens_out = nullptr, double* prefill_ms_out = nullptr) {
        double t0 = now_s();
        size_t n = prompt_ids.size();
        if (n == 0) return -1;
        ensure_slot_capacity(slot, (uint32_t)std::min<size_t>(max_ctx_, n + 64u), true);

        // 0. Move 37 R9 Zero-Cost Exact-Repeat Prefix Cache (<1-3ms warm TTFT!)
        //    When temp <= 0.0f (greedy) and prompt_ids[0..n-1] matches live slot OR a saved snapshot
        //    with its exact deterministic greedy_first_tok, emit first_tok IMMEDIATELY and defer
        //    any snapshot KV restore until AFTER first_tok is flushed over SSE!
        pending_restore_snap_[slot].reset();
        pending_restore_len_[slot] = 0u;
        pending_restore_ds_[slot] = false;
        if (temp <= 0.0f && n >= 128u) {
            // 0A. Live-slot exact repeat (0.000 ms KV restore!)
            if (live_exact_len_[slot] == (uint32_t)n && live_exact_first_tok_[slot] >= 0) {
                const auto& h_live = history_[slot];
                uint32_t live_seq = kv_[slot].seq_len;
                uint32_t live_ds  = (for_dspark && w_.dspark.loaded) ? ds_kv_[slot].ctx_len : live_seq;
                uint32_t win_base = ((uint32_t)n / ErnieConfig::COMPRESS_RATIO) * ErnieConfig::COMPRESS_RATIO;
                bool hca_ring_ok = (live_seq <= (uint32_t)n + (kv_[slot].local_ring - ErnieConfig::WINDOW_SIZE));
                bool ds_ring_ok  = (!for_dspark || !w_.dspark.loaded ||
                                    live_ds <= (uint32_t)n + (DSparkCacheSlot::DS_CTX_RING - ErnieConfig::WINDOW_SIZE));
                if (h_live.size() >= n && live_seq >= n && live_ds >= n &&
                    live_seq <= win_base + KVCacheSlot::COMP_RING &&
                    hca_ring_ok && ds_ring_ok &&
                    std::memcmp(h_live.data(), prompt_ids.data(), n * sizeof(int32_t)) == 0) {
                    int32_t ftok = live_exact_first_tok_[slot];
                    kv_[slot].seq_len = (uint32_t)n;
                    ds_kv_[slot].ctx_len = (uint32_t)n;
                    ds_kv_[slot].pending_n = 0u;
                    pending_pf_ds_n_[slot] = 0u;
                    pending_snap_len_[slot] = 0u;
                    history_[slot].resize(n);
                    prompt_len_[slot] = (uint32_t)n;
                    pld_cooldown_[slot] = 0;
                    pld_streak_[slot] = 0;
                    if (cached_tokens_out) *cached_tokens_out = (uint32_t)n;
                    if (prefill_ms_out) *prefill_ms_out = (now_s() - t0) * 1000.0;
                    return ftok;
                }
            }
            // 0B. Snapshot exact repeat -> defer KV restore until post-TTFT!
            for (int i = (int)prefix_cache_.size() - 1; i >= 0; --i) {
                auto& snap = *prefix_cache_[i];
                if (snap.len == (uint32_t)n && snap.greedy_first_tok >= 0 &&
                    (!for_dspark || !w_.dspark.loaded || snap.has_ds) &&
                    std::memcmp(snap.tokens.data(), prompt_ids.data(), n * sizeof(int32_t)) == 0) {
                    int32_t ftok = snap.greedy_first_tok;
                    // Touch LRU (move to back)
                    auto ptr = prefix_cache_[i];
                    prefix_cache_.erase(prefix_cache_.begin() + i);
                    prefix_cache_.push_back(ptr);
                    pending_restore_snap_[slot] = ptr;
                    pending_restore_len_[slot] = (uint32_t)n;
                    pending_restore_ds_[slot] = for_dspark;
                    pending_snap_len_[slot] = 0u;
                    pending_pf_ds_n_[slot] = 0u;
                    history_[slot].assign(prompt_ids.begin(), prompt_ids.end());
                    prompt_len_[slot] = (uint32_t)n;
                    live_exact_len_[slot] = (uint32_t)n;
                    live_exact_first_tok_[slot] = ftok;
                    pld_cooldown_[slot] = 0;
                    pld_streak_[slot] = 0;
                    if (cached_tokens_out) *cached_tokens_out = (uint32_t)n;
                    if (prefill_ms_out) *prefill_ms_out = (now_s() - t0) * 1000.0;
                    return ftok;
                }
            }
        }

        // 0C. Move 37 R8 Zero-Copy Live-Slot Exact Sub-Prefix Match (0.000 ms KV restore!)
        //    Guard both HCA local_kv ring AND DSpark ctx_kv ring intactness before zero-copy reuse!
        uint32_t live_usable = 0u;
        {
            const auto& h_live = history_[slot];
            uint32_t live_seq = kv_[slot].seq_len;
            uint32_t live_ds  = (for_dspark && w_.dspark.loaded) ? ds_kv_[slot].ctx_len : live_seq;
            uint32_t max_live = std::min<uint32_t>({(uint32_t)h_live.size(), live_seq, live_ds, (uint32_t)(n - 1u)});
            if (max_live >= 128u) {
                uint32_t lcp = 0u;
                while (lcp < max_live && h_live[lcp] == prompt_ids[lcp]) ++lcp;
                uint32_t win_base = (lcp / ErnieConfig::COMPRESS_RATIO) * ErnieConfig::COMPRESS_RATIO;
                // Partial HCA comp window [win_base..lcp-1] is intact in COMP_RING=256 iff live_seq - win_base <= 256!
                if (lcp >= 128u) {
                    uint32_t cand = (live_seq <= win_base + KVCacheSlot::COMP_RING) ? lcp : win_base;
                    bool hca_ring_ok = (live_seq <= cand + (kv_[slot].local_ring - ErnieConfig::WINDOW_SIZE));
                    bool ds_ring_ok  = (!for_dspark || !w_.dspark.loaded ||
                                        live_ds <= cand + (DSparkCacheSlot::DS_CTX_RING - ErnieConfig::WINDOW_SIZE) ||
                                        (n - (size_t)cand >= (size_t)ErnieConfig::WINDOW_SIZE));
                    if (cand >= 128u && hca_ring_ok && ds_ring_ok) live_usable = cand;
                }
            }
        }

        // 1. Search prefix cache for longest exact match strictly < n!
        //    Verify both HCA local_kv ring AND DSpark ctx_kv ring are intact for `usable`.
        uint32_t best_cached = 0;
        int best_idx = -1;
        for (int i = (int)prefix_cache_.size() - 1; i >= 0; --i) {
            const auto& snap = *prefix_cache_[i];
            size_t lim = std::min((size_t)snap.len, n - 1u);
            size_t lcp = 0;
            while (lcp < lim && snap.tokens[lcp] == prompt_ids[lcp]) ++lcp;
            uint32_t win_base = (snap.len / ErnieConfig::COMPRESS_RATIO) * ErnieConfig::COMPRESS_RATIO;
            uint32_t usable = (lcp >= (size_t)win_base)
                ? (uint32_t)lcp
                : (uint32_t)((lcp / ErnieConfig::COMPRESS_RATIO) * ErnieConfig::COMPRESS_RATIO);
            if (usable < 128u) continue;
            bool hca_ring_ok = (snap.len <= usable + (snap.local_ring - ErnieConfig::WINDOW_SIZE));
            bool ds_ring_ok  = (!for_dspark || !w_.dspark.loaded ||
                                (snap.has_ds && snap.len <= usable + (DSparkCacheSlot::DS_CTX_RING - ErnieConfig::WINDOW_SIZE)) ||
                                (n - (size_t)usable >= (size_t)ErnieConfig::WINDOW_SIZE));
            if (!hca_ring_ok || !ds_ring_ok) continue;
            if (usable > best_cached) {
                best_cached = usable;
                best_idx = i;
            }
        }

        if (live_usable > 0u && live_usable >= best_cached) {
            // ZERO-COPY live-slot reuse: 0 bytes copied, 0 GPU sync!
            best_cached = live_usable;
            kv_[slot].seq_len = live_usable;
            ds_kv_[slot].ctx_len = live_usable;
            ds_kv_[slot].pending_n = 0u;
            pending_pf_ds_n_[slot] = 0u;
            live_exact_len_[slot] = 0u;
            live_exact_first_tok_[slot] = -1;
            history_[slot].clear();
            pld_cooldown_[slot] = 0;
            pld_streak_[slot] = 0;
        } else {
            reset_slot(slot);
            if (best_idx >= 0 && best_cached > 0u) {
                restore_prefix_snapshot(slot, *prefix_cache_[best_idx], best_cached, for_dspark);
                // Touch LRU (move to back)
                auto ptr = prefix_cache_[best_idx];
                prefix_cache_.erase(prefix_cache_.begin() + best_idx);
                prefix_cache_.push_back(std::move(ptr));
            }
        }

        // 2. Prefill ONLY the uncached tail [best_cached .. n - 1]
        // Optimization (100% lossless!): DSpark only attends to the last window_size=128 tokens of ctx_kv!
        // Only tap/project DSpark hidden states on chunks overlapping the last 256 tokens (covers both
        // DSpark's 128-tok window AND any prefix snapshot boundary!).
        size_t ds_start_idx = (n > 256u) ? (n - 256u) : 0u;
        size_t off = best_cached;
        int32_t next_tok = -1;
        pending_pf_ds_n_[slot] = 0u;
        while (off < n) {
            uint32_t max_ch = adaptive_pf_chunk(ds_cfg_.pf_chunk, off);
            uint32_t chunk = (uint32_t)std::min<size_t>(max_ch, n - off);
            bool is_last = (off + chunk == n);
            bool need_ds = for_dspark && w_.dspark.loaded && (off + chunk > ds_start_idx);
            if (!need_ds && for_dspark && w_.dspark.loaded) {
                ds_kv_[slot].ctx_len += chunk;
            }
            // Emit-before-observe TTFT: on FINAL chunk, defer encode_dspark_inject_ctx until after first_tok is sent!
            bool inject_now = need_ds && !is_last;
            next_tok = forward_tokens_slot(slot, prompt_ids.data() + off, chunk, is_last, -1, nullptr,
                                           false, need_ds, inject_now);
            if (need_ds && is_last) {
                pending_pf_ds_n_[slot] = chunk;
            }
            off += chunk;
        }
        ds_kv_[slot].pending_n = 0;
        history_[slot].assign(prompt_ids.begin(), prompt_ids.end());
        prompt_len_[slot] = (uint32_t)n;
        pld_cooldown_[slot] = 0;
        pld_streak_[slot] = 0;

        // 3. Record exact greedy_first_tok (for <2ms exact-repeat TTFT) & sample if temp > 0!
        int32_t greedy_first_tok = next_tok;
        live_exact_len_[slot] = (uint32_t)n;
        live_exact_first_tok_[slot] = greedy_first_tok;
        if (temp > 0.0f) {
            auto dist = build_filtered_dist(last_logits(), ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
            next_tok = sample_dist(dist, rng);
        }

        // 4. Defer exact full-prompt prefix snapshot save (len=n + greedy_first_tok) until AFTER first_tok is flushed!
        uint32_t snap_len = (n >= 128u) ? (uint32_t)n : 0u;
        if (snap_len >= 128u && snap_len > best_cached) {
            pending_snap_tokens_[slot].assign(prompt_ids.begin(), prompt_ids.begin() + snap_len);
            pending_snap_len_[slot] = snap_len;
            pending_snap_ds_[slot] = for_dspark;
            pending_snap_ftok_[slot] = greedy_first_tok;
        } else {
            pending_snap_len_[slot] = 0;
            pending_snap_ftok_[slot] = -1;
        }

        if (cached_tokens_out) *cached_tokens_out = best_cached;
        if (prefill_ms_out) *prefill_ms_out = (now_s() - t0) * 1000.0;
        return next_tok;
    }

    // Commit deferred prefix snapshot right after first_tok is sent over HTTP!
    void flush_pending_prefill_dspark(int slot, bool async_chain = false) {
        uint32_t pn = pending_pf_ds_n_[slot];
        if (pn == 0u || !w_.dspark.loaded) return;
        pending_pf_ds_n_[slot] = 0u;
        // Only need last min(pn, 256) rows for DSpark's 128-token window & prefix cache!
        uint32_t keep = std::min<uint32_t>(pn, 256u);
        uint32_t skip = pn - keep;
        uint64_t tap_base = (pn <= ds_kv_[slot].tap_cap) ? ds_kv_[slot].pending_tap.gpu_addr : s_tap_h_.gpu_addr;
        uint64_t tap_src = tap_base + (uint64_t)skip * 3ull * ErnieConfig::H * 2ull;
        ds_kv_[slot].ctx_len += skip;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_dspark_inject_ctx(slot, tap_src, keep, ds_kv_[slot].ctx_len);
        mm_enc_end(ctx_);
        if (async_chain) {
            uint64_t t = mm_cmd_submit_event(ctx_);
            mm_cmd_queue_wait_event(ctx_, t);
        } else {
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        ds_kv_[slot].ctx_len += keep;
    }

    void commit_pending_prefix_snapshot(int slot, bool done_now = false) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        if (pending_restore_snap_[slot] != nullptr) {
            std::shared_ptr<PrefixSnapshot> snap = std::move(pending_restore_snap_[slot]);
            uint32_t rlen = pending_restore_len_[slot];
            bool rds = pending_restore_ds_[slot];
            pending_restore_len_[slot] = 0u;
            if (!done_now) {
                reset_slot(slot);
                restore_prefix_snapshot(slot, *snap, rlen, rds, /*async_chain=*/true);
                history_[slot].assign(snap->tokens.begin(), snap->tokens.end());
                prompt_len_[slot] = rlen;
                live_exact_len_[slot] = rlen;
                live_exact_first_tok_[slot] = snap->greedy_first_tok;
            }
            return;
        }
        if (pending_snap_len_[slot] == 0u) return;
        flush_pending_prefill_dspark(slot, /*async_chain=*/!done_now);
        save_prefix_snapshot(slot, pending_snap_tokens_[slot], pending_snap_len_[slot],
                             pending_snap_ds_[slot], pending_snap_ftok_[slot], /*async_chain=*/!done_now);
        pending_snap_len_[slot] = 0u;
        pending_snap_ftok_[slot] = -1;
        pending_snap_tokens_[slot].clear();
    }

    // Multi-Slot Cold Burst Prefill: prefills B_slots uncached prompts in ONE batched GPU command buffer!
    // Cuts c4/c8 cold burst TTFT by 3.5x-5x (1 weight sweep instead of 4-8 serial sweeps!).
    bool prefill_batch_cold(const int32_t* slots, const int32_t* const* prompts, const uint32_t* lens,
                            uint32_t B_slots, bool for_dspark,
                            const float* temps, const int32_t* top_ks, const float* top_ps,
                            uint64_t* rngs, int32_t* first_toks_out) {
        if (B_slots == 0u || B_slots > num_slots_) return false;
        uint32_t offs[MAX_SLOTS], zeros[MAX_SLOTS] = {};
        uint32_t B_tot = 0u;
        for (uint32_t b = 0; b < B_slots; ++b) {
            if (lens[b] == 0u || lens[b] >= max_ctx_) return false;
            offs[b] = B_tot;
            B_tot += lens[b];
        }
        if (B_tot == 0u || B_tot > MAX_CHUNK) return false;
        ensure_slots_allocated(slots, B_slots);
        for (uint32_t b = 0; b < B_slots; ++b) {
            if (lens[b] + 64u > kv_[slots[b]].max_ctx) {
                ensure_slot_capacity(slots[b], std::min(max_ctx_, lens[b] + 64u), true);
            }
            reset_slot(slots[b]);
        }
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_pf_ds_n_[s] > 0u) flush_pending_prefill_dspark((int)s);
        }

        int32_t* tid_dst = (int32_t*)s_token_ids_.cpu_ptr;
        for (uint32_t b = 0; b < B_slots; ++b) {
            std::memcpy(tid_dst + offs[b], prompts[b], lens[b] * sizeof(int32_t));
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        {
            struct { uint32_t B, H, hc_mult; } ep{B_tot, ErnieConfig::H, ErnieConfig::HC_MULT};
            bind_and_dispatch(pso_embed_, {s_token_ids_.gpu_addr, w_.embed_tokens.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (ErnieConfig::H / 4u + 255u) / 256u, B_tot, 1, 256);
            mm_enc_barrier(ctx_);
        }

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;
        bool tap_ds = for_dspark && w_.dspark.loaded;

        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            const LayerWeights& lw = w_.layers[l];
            encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, B_tot);
            if (!lw.is_mla) {
                encode_hca_attn_multislot(lw.hca, l, slots, zeros, B_slots, lens);
            } else {
                encode_mla_attn_multislot(lw.mla, l, slots, zeros, B_slots, lens);
            }
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_tot);
            std::swap(h_cur, h_nxt);

            encode_mhc_collapse(h_cur->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, B_tot);
            if (lw.is_dense) {
                encode_dense_mlp(lw.dense_mlp, B_tot);
            } else {
                encode_latent_moe(lw.moe, B_tot);
            }
            encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_tot);
            std::swap(h_cur, h_nxt);

            if (tap_ds && l >= 40 && l <= 42) {
                struct { uint32_t B, H, dst_stride, dst_col_off; } tp{
                    B_tot, ErnieConfig::H, 3u * ErnieConfig::H, (uint32_t)(l - 40) * ErnieConfig::H
                };
                bind_and_dispatch(pso_tap_mean_, {h_cur->gpu_addr, s_tap_h_.gpu_addr},
                                  &tp, sizeof(tp), (ErnieConfig::H / 4u + 255u) / 256u, B_tot, 1, 256);
                mm_enc_barrier(ctx_);
            }
        }

        // Batched DSpark ctx inject across all B_tot tokens (only last min(lens[b], 256) needed per slot!)
        if (tap_ds) {
            encode_fp8_linear(s_tap_h_.gpu_addr, w_.dspark.feature_proj, s_ds_ctx_.gpu_addr, B_tot);
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t B, D; float eps; } rp{B_tot, ErnieConfig::H, ErnieConfig::RMS_EPS};
                bind_and_dispatch(pso_rms_, {s_ds_ctx_.gpu_addr, w_.dspark.feature_norm.gpu_addr, s_ds_ctx_.gpu_addr},
                                  &rp, sizeof(rp), B_tot, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            uint32_t max_keep = 0u;
            if (ds_cfg_.use_rag3d_r8 && B_slots >= 2u) {
                DsInjDescHost* descs = (DsInjDescHost*)s_rag_inj_desc_.cpu_ptr;
                for (uint32_t b = 0; b < B_slots; ++b) {
                    auto& dss = ds_kv_[slots[b]];
                    uint32_t keep = std::min<uint32_t>(lens[b], 256u);
                    uint32_t skip = lens[b] - keep;
                    descs[b] = {0ull, dss.ctx_kv[0].gpu_addr, dss.ctx_kv[1].gpu_addr, dss.ctx_kv[2].gpu_addr,
                                offs[b] + skip, keep, skip, 0u};
                    if (keep > max_keep) max_keep = keep;
                }
            }
            for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                const HcaAttnWeights& a = w_.dspark.layers[ml].hca;
                encode_fp8_linear(s_ds_ctx_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, B_tot);
                mm_enc_barrier(ctx_);
                if (ds_cfg_.use_rag3d_r8 && B_slots >= 2u) {
                    struct { uint32_t n_slots, ml; float eps, rope_base; uint32_t ctx_mask; } ip{
                        B_slots, (uint32_t)ml, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
                    };
                    bind_and_dispatch(pso_hca_kv_inj_rag_r8_,
                                      {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, s_rag_inj_desc_.gpu_addr},
                                      &ip, sizeof(ip), max_keep, 1, B_slots, 256);
                } else {
                    for (uint32_t b = 0; b < B_slots; ++b) {
                        auto& dss = ds_kv_[slots[b]];
                        uint32_t keep = std::min<uint32_t>(lens[b], 256u);
                        uint32_t skip = lens[b] - keep;
                        struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                            keep, skip, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
                        };
                        bind_and_dispatch(pso_hca_kv_,
                                          {s_kv_tmp_.gpu_addr + (uint64_t)(offs[b] + skip) * 512ull * 2ull,
                                           a.kv_norm.gpu_addr, dss.ctx_kv[ml].gpu_addr},
                                          &hp, sizeof(hp), keep, 1, 1, 256);
                    }
                }
                mm_enc_barrier(ctx_);
            }
        }

        // Contract last token of each slot -> s_head_f32_[0..B_slots-1], then 1 batched LM head + argmax!
        if (B_slots >= 2u && pso_mhc_head_gather_r9_) {
            uint32_t* ridx = (uint32_t*)s_head_row_idx_.cpu_ptr;
            for (uint32_t b = 0; b < B_slots; ++b) ridx[b] = offs[b] + lens[b] - 1u;
            struct { uint32_t B_slots, H; float eps; } gp{B_slots, ErnieConfig::H, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_mhc_head_gather_r9_,
                              {h_cur->gpu_addr, s_head_row_idx_.gpu_addr,
                               w_.hc_head_fn.gpu_addr, w_.hc_head_scale.gpu_addr,
                               w_.hc_head_base.gpu_addr, w_.norm_w.gpu_addr, s_head_f32_.gpu_addr},
                              &gp, sizeof(gp), B_slots, 1, 1, 256);
        } else {
            for (uint32_t b = 0; b < B_slots; ++b) {
                uint64_t hc_src = h_cur->gpu_addr + (uint64_t)(offs[b] + lens[b] - 1u) * 4ull * ErnieConfig::H * 2ull;
                struct { uint32_t B, H, iters; float eps; } mp{1u, ErnieConfig::H, ErnieConfig::HC_ITERS, ErnieConfig::RMS_EPS};
                bind_and_dispatch(pso_mhc_head_,
                                  {hc_src, w_.hc_head_fn.gpu_addr, w_.hc_head_scale.gpu_addr,
                                   w_.hc_head_base.gpu_addr, w_.norm_w.gpu_addr,
                                   s_head_f32_.gpu_addr + (uint64_t)b * ErnieConfig::H * sizeof(float)},
                                  &mp, sizeof(mp), 1, 1, 1, 256);
            }
        }
        mm_enc_barrier(ctx_);
        if (B_slots <= 8u) {
            struct { uint32_t B, N, K, flags; } lp{B_slots, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, 2u | 4u};
            MMPipeline* pso = (B_slots == 1u) ? pso_bf16_b1_ : ((B_slots <= 4u) ? pso_bf16_mb_r3_ : pso_bf16_mb_hi_r3_);
            uint32_t tx = (B_slots == 1u) ? 64u : 128u;
            bind_and_dispatch(pso,
                              {s_head_f32_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                               w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                              &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 7u) >> 3, 1, 1, tx);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t n; } cp{B_slots * ErnieConfig::H};
            bind_and_dispatch(pso_f32_to_bf16_, {s_head_f32_.gpu_addr, s_head_bf16_.gpu_addr},
                              &cp, sizeof(cp), (cp.n + 1023u) / 1024u, 1, 1, 256);
            mm_enc_barrier(ctx_);
            struct { int32_t M, N, K; uint32_t flags; } lp{(int32_t)B_slots, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, 4u};
            if (B_slots <= 16u) {
                bind_and_dispatch(pso_bf16_nax_m16_,
                                  {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, 1, 1, 128);
            } else if (B_slots <= 32u) {
                bind_and_dispatch(pso_bf16_nax_m32_,
                                  {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, 1, 1, 128);
            } else if (ds_cfg_.bf16_lmhead_m128_r9 && pso_bf16_lmhead_m128_r9_) {
                bind_and_dispatch(pso_bf16_lmhead_m128_r9_,
                                  {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 31u) >> 5, (B_slots + 127u) >> 7, 1, 128);
            } else {
                bind_and_dispatch(pso_bf16_nax_m64_,
                                  {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, (B_slots + 63u) >> 6, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }
        {
            constexpr uint32_t NBLK = 256u;
            struct { uint32_t B, V, n_blocks; } ap{B_slots, ErnieConfig::VOCAB_SIZE, NBLK};
            bind_and_dispatch(pso_argmax1_, {s_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                              &ap, sizeof(ap), NBLK, B_slots, 1, 256);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_argmax2_max_, {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_out_tok_.gpu_addr, s_ds_step_max_.gpu_addr},
                              &ap, sizeof(ap), B_slots, 1, 1, 256);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* am = (const int32_t*)s_out_tok_.cpu_ptr;
        for (uint32_t b = 0; b < B_slots; ++b) {
            int s = slots[b];
            kv_[s].seq_len = lens[b];
            ds_kv_[s].ctx_len = tap_ds ? lens[b] : 0u;
            ds_kv_[s].pending_n = 0u;
            pending_snap_len_[s] = 0u;
            history_[s].assign(prompts[b], prompts[b] + lens[b]);
            pld_cooldown_[s] = 0;
            int32_t nxt = am[b];
            if (temps[b] > 0.0f) {
                auto dist = build_filtered_dist(last_logits(b), ErnieConfig::VOCAB_SIZE, temps[b], top_ks[b], top_ps[b]);
                nxt = sample_dist(dist, rngs[b]);
            }
            first_toks_out[b] = nxt;
        }
        return true;
    }

    // Multi-slot c2..c16 Adaptive Batched DSpark with Two-Regime Global-Max Marginal-Cost R* Pruner!
    // 100% mathematically lossless for ANY mix of T=0.0 & T>0.0 streams!
    // emitted_out has stride 8 per slot: emitted_out[b*8 + 0..cnts_out[b]-1]
    void dspark_batch_step_adaptive(const int32_t* slots, const int32_t* anchors,
                                    const float* temps, const int32_t* top_ks, const float* top_ps,
                                    uint64_t* rngs, uint32_t B_slots,
                                    int32_t* emitted_out, int32_t* cnts_out, int32_t* new_anchors_out,
                                    const int32_t* rem_tokens = nullptr) {
        ensure_slots_allocated(slots, B_slots);
        int L_draft = (B_slots <= 8u)
            ? std::max(1, std::min(4, ds_cfg_.c4_max_draft))
            : ((B_slots <= 16u) ? std::max(1, std::min(3, ds_cfg_.c16_max_draft))
                                : ((B_slots <= 32u) ? std::max(1, std::min(3, ds_cfg_.c32_max_draft))
                                                    : std::max(1, std::min(3, ds_cfg_.c64_max_draft))));
        if (B_slots * (uint32_t)L_draft > MAX_VER_B) L_draft = std::max(1, (int)(MAX_VER_B / B_slots));
        int m_cap = (B_slots <= 4u)
            ? ds_cfg_.c4_m_cap
            : ((B_slots <= 8u) ? std::min(48, ds_cfg_.c8_m_cap)
                               : ((B_slots <= 16u) ? std::min(64, ds_cfg_.c16_m_cap)
                                                   : ((B_slots <= 32u) ? std::min(128, ds_cfg_.c32_m_cap)
                                                                       : std::min((int)MAX_VER_B, ds_cfg_.c64_m_cap))));
        uint32_t max_k_slot[MAX_SLOTS];
        for (uint32_t b = 0; b < B_slots; ++b) {
            int s = slots[b];
            uint32_t sl = kv_[s].seq_len;
            if (sl + (uint32_t)L_draft + 2u > kv_[s].max_ctx && kv_[s].max_ctx < max_ctx_) {
                ensure_slot_capacity(s, sl + (uint32_t)L_draft + 2u, true);
            }
            uint32_t room = (sl + 1u < kv_[s].max_ctx) ? (kv_[s].max_ctx - sl - 1u) : 0u;
            uint32_t lim = std::min<uint32_t>((uint32_t)L_draft, room > 0u ? (room - 1u) : 0u);
            if (rem_tokens && rem_tokens[b] > 0) {
                lim = std::min<uint32_t>(lim, (uint32_t)std::max<int32_t>(0, rem_tokens[b] - 1));
            }
            max_k_slot[b] = lim;
        }

        // 1. Build batched draft inputs: [anchor_b, MASK, MASK, ...] for each slot b (B_draft = B_slots * L_draft <= 128)
        uint32_t B_draft = B_slots * (uint32_t)L_draft;
        int32_t d_in[256];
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

        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_pf_ds_n_[s] > 0u) {
                uint32_t pn = pending_pf_ds_n_[s]; pending_pf_ds_n_[s] = 0u;
                uint32_t keep = std::min<uint32_t>(pn, 256u), skip = pn - keep;
                uint64_t tb = (pn <= ds_kv_[s].tap_cap) ? ds_kv_[s].pending_tap.gpu_addr : s_tap_h_.gpu_addr;
                ds_kv_[s].ctx_len += skip;
                encode_dspark_inject_ctx((int)s, tb + (uint64_t)skip * 3ull * ErnieConfig::H * 2ull, keep, ds_kv_[s].ctx_len);
                ds_kv_[s].ctx_len += keep;
            }
        }
        // Move 37 R8: Batched DSpark context injection (1 feature_proj read + 3 wkv reads instead of 32x-64x serial!)
        if (ds_cfg_.use_rag3d_r8 && B_slots >= 2u) {
            encode_dspark_inject_ctx_batch(slots, B_slots);
        } else {
            for (uint32_t b = 0; b < B_slots; ++b) {
                auto& dss = ds_kv_[slots[b]];
                if (dss.pending_n > 0u) {
                    encode_dspark_inject_ctx(slots[b], dss.pending_tap.gpu_addr, dss.pending_n, dss.ctx_len);
                    dss.ctx_len += dss.pending_n;
                    dss.pending_n = 0u;
                }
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
                if (ds_cfg_.q8_lmhead_mode_r9 == 2 && pso_q8_lmhead_bm128_r9_) {
                    bind_and_dispatch(pso_q8_lmhead_bm128_r9_,
                                      {s_head_bf16_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                       w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                      &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 31u) >> 5, (B_draft + 127u) >> 7, 1, 128);
                } else {
                    bind_and_dispatch(pso_q8_lmhead_nax_,
                                      {s_head_bf16_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                       w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                      &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, (B_draft + 15u) >> 4, 1, 128);
                }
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
        bool uniform_stoch = (B_slots > 0u && temps[0] > 0.0f);
        for (uint32_t b = 0; b < B_slots; ++b) {
            if (temps[b] > 0.0f) any_stoch = true;
            if (temps[b] != temps[0] || top_ks[b] != top_ks[0] || top_ps[b] != top_ps[0]) uniform_stoch = false;
        }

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
                if (uniform_stoch && B_slots <= 64u) {
                    // Move 37 R8: 1 batched 201K-vocab filter+sample dispatch instead of 32-64 serial passes!
                    encode_gpu_filter_sample_r3(
                        s_ds_step_logits_.gpu_addr, s_ds_step_max_.gpu_addr,
                        B_slots, (uint32_t)step, 8u,
                        temps[0], top_ks[0], top_ps[0], 1u, (uint32_t)step, 8u,
                        s_ds_u_rand_.gpu_addr, s_draft_dist_cnt_.gpu_addr, s_draft_dist_ids_.gpu_addr,
                        s_draft_dist_probs_.gpu_addr, s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr
                    );
                } else {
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
        float q_conf[64][8] = {};
        for (uint32_t b = 0; b < B_slots; ++b) {
            for (int j = 0; j < L_draft; ++j) {
                q_conf[b][j] = q_raw[b * 8u + (uint32_t)j];
                if (temps[b] > 0.0f && d_cnt_arr[b * 8u + (uint32_t)j] <= 0) {
                    max_k_slot[b] = std::min<uint32_t>(max_k_slot[b], (uint32_t)j);
                }
            }
        }

        // 2. Two-Regime Global-Max Marginal-Cost Bayes-Optimal R* Allocator (provably global-optimal k_b*!)
        uint32_t k_slot[MAX_SLOTS] = {};
        if (ds_cfg_.adaptive_prune) {
            pruner_.choose_c4_depths(q_conf, B_slots, L_draft, m_cap, max_k_slot, k_slot, rem_tokens, temps);
        } else {
            uint32_t rem = (uint32_t)std::max<int>(0, m_cap - (int)B_slots);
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
        int32_t verify_ids[256];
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
            if (uniform_stoch) {
                for (uint32_t off = 0u; off < B_ver; off += 64u) {
                    uint32_t cnt = std::min<uint32_t>(64u, B_ver - off);
                    encode_gpu_filter_sample(
                        s_logits_.gpu_addr + (uint64_t)off * ErnieConfig::VOCAB_SIZE * sizeof(float),
                        s_ds_step_max_.gpu_addr + (uint64_t)off * sizeof(float),
                        cnt, off, temps[0], top_ks[0], top_ps[0], false, 0u, 8u,
                        s_ds_u_rand_.gpu_addr, s_tgt_dist_cnt_.gpu_addr, s_tgt_dist_ids_.gpu_addr,
                        s_tgt_dist_probs_.gpu_addr, s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr
                    );
                }
            } else {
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
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        double ver_ms = (now_s() - t_v0) * 1000.0;
        ds_stats_.verify_ms += ver_ms;
        pruner_.observe_timing(B_ver, ver_ms, draft_ms, B_slots);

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
                    pruner_.observe(q_conf[b][i], acc, false);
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
                    FixedDist p_tgt, q_dft;
                    if (!read_fixed_gpu_dist(t_cnt_a, t_ids_a, t_pr_a, off + i, p_tgt)) {
                        vec_to_fixed(build_filtered_dist(tgt_lg + (size_t)(off + i) * ErnieConfig::VOCAB_SIZE,
                                                         ErnieConfig::VOCAB_SIZE, temps[b], top_ks[b], top_ps[b]), p_tgt);
                    }
                    read_fixed_gpu_dist(d_cnt_arr, d_ids_arr, d_pr_arr, b * 8u + i, q_dft);
                    int32_t d_tok = verify_ids[off + i + 1u];
                    float px = fixed_prob_of(p_tgt, d_tok);
                    float qx = fixed_prob_of(q_dft, d_tok);
                    float ap = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
                    bool acc = (rng_uniform(rngs[b]) < (double)ap);
                    pruner_.observe(q_conf[b][i], acc, true);
                    if (acc) {
                        em_dst[n_acc++] = d_tok;
                    } else {
                        bonus = fixed_sample_residual(p_tgt, q_dft, rngs[b]);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    FixedDist p_last;
                    if (!read_fixed_gpu_dist(t_cnt_a, t_ids_a, t_pr_a, off + kb, p_last)) {
                        vec_to_fixed(build_filtered_dist(tgt_lg + (size_t)(off + kb) * ErnieConfig::VOCAB_SIZE,
                                                         ErnieConfig::VOCAB_SIZE, temps[b], top_ks[b], top_ps[b]), p_last);
                    }
                    bonus = fixed_sample(p_last, rngs[b]);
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
        size_t n = prompt_ids.size();
        ensure_slot_capacity(0, (uint32_t)std::min<size_t>(max_ctx_, n + 64u), true);
        reset_slot(0);
        size_t off = 0;
        int32_t next_tok = -1;
        while (off < n) {
            uint32_t max_ch = adaptive_pf_chunk(ds_cfg_.pf_chunk, off);
            uint32_t chunk = (uint32_t)std::min<size_t>(max_ch, n - off);
            bool is_last = (off + chunk == n);
            next_tok = forward_tokens_slot(0, prompt_ids.data() + off, chunk, is_last, -1, nullptr,
                                           false, for_dspark, for_dspark);
            off += chunk;
        }
        ds_kv_[0].pending_n = 0;
        history_[0].assign(prompt_ids.begin(), prompt_ids.end());
        prompt_len_[0] = (uint32_t)n;
        pld_cooldown_[0] = 0;
        pld_streak_[0] = 0;
        return next_tok;
    }

    // Move 37 R8 Edit-Boundary >=10-Gram Cooldown-Bypass Escalating (15->31->63->127) Prompt-Lookup Matcher!
    // Prioritizes prompt-only matches (never polluted by generated tokens!) and reports exact backward match_len.
    int find_pld_draft(int slot, int32_t anchor, int max_k, int32_t* out_draft, int* out_match_len = nullptr) const {
        if (out_match_len) *out_match_len = 0;
        const auto& h = history_[slot];
        const size_t n = h.size();
        if (n < 16u || n > 4096u || max_k < 3) return 0; // <=4096 guard keeps 16K Needle 100% zero-overhead!
        const size_t plen = std::min<size_t>(n, (size_t)prompt_len_[slot]);
        auto try_range = [&](size_t end_lim, int ng, bool prompt_only) -> int {
            if (end_lim < (size_t)(ng + 3) || n < (size_t)(ng + 1)) return 0;
            const size_t max_i = prompt_only ? (end_lim - (size_t)ng - 3u) : (n - (size_t)ng - 3u);
            for (size_t ii = max_i + 1u; ii > 0u; --ii) {
                const size_t i = ii - 1u;
                if (h[i + (size_t)(ng - 1)] != anchor) continue;
                bool match = true;
                for (int k = 0; k < ng - 1; ++k) {
                    if (h[i + (size_t)k] != h[n - (size_t)(ng - 1) + (size_t)k]) { match = false; break; }
                }
                if (match) {
                    int ml = ng;
                    while (ml < 16 && i >= (size_t)(ml - ng + 1) && n >= (size_t)ml) {
                        if (h[i - (size_t)(ml - ng + 1)] == h[n - (size_t)ml]) ++ml;
                        else break;
                    }
                    int avail = (int)(end_lim - (i + (size_t)ng));
                    int k_out = std::min(max_k, avail);
                    if (k_out < 3) continue;
                    for (int j = 0; j < k_out; ++j) out_draft[j] = h[i + (size_t)ng + (size_t)j];
                    if (out_match_len) *out_match_len = ml;
                    return k_out;
                }
            }
            return 0;
        };
        if (plen >= 16u) {
            for (int ng : {10, 8, 6}) {
                int k = try_range(plen, ng, true);
                if (k >= 3) return k;
            }
        }
        for (int ng : {8, 6}) {
            int k = try_range(n, ng, false);
            if (k >= 3) return k;
        }
        return 0;
    }

    // Run ONE 100% lossless DSpark speculative cycle on `slot` (supports BOTH T=0.0 greedy AND T>0.0 Leviathan/Chen!)
    // Includes Move 37 R8 Edit-Boundary >=10-Gram Cooldown-Bypass Escalating (15->31->63->127) PLD!
    int32_t dspark_step_slot(int slot, int32_t anchor, float temp, int top_k, float top_p,
                             uint64_t& rng, std::vector<int32_t>& emitted_out) {
        ensure_slot_allocated(slot);
        if (kv_[slot].seq_len + 130u > kv_[slot].max_ctx && kv_[slot].max_ctx < max_ctx_) {
            ensure_slot_capacity(slot, kv_[slot].seq_len + 130u, true);
        }
        auto& kvs = kv_[slot];
        auto& dss = ds_kv_[slot];

        // Move 37 R8 Edit-Boundary >=10-Gram Cooldown-Bypass Escalating (15 -> 31 -> 63 -> 127) PLD fast-path!
        if (temp <= 0.0f && ds_cfg_.use_pld && kvs.seq_len + 4u < kvs.max_ctx) {
            static constexpr int PLD_TIERS[4] = {15, 31, 63, 127};
            int tier = std::max(0, std::min(3, pld_streak_[slot]));
            int max_lim = (slot == 0) ? 127 : 15;
            int max_k_probe = std::min(max_lim, (int)(kvs.max_ctx - kvs.seq_len - 1u));
            int32_t pld_draft[128];
            int match_len = 0;
            int k_pld_raw = 0;
            if (pld_cooldown_[slot] == 0) {
                int want_k = std::min(PLD_TIERS[tier], max_k_probe);
                k_pld_raw = find_pld_draft(slot, anchor, want_k, pld_draft, &match_len);
                if (match_len >= 10 && tier == 0 && max_k_probe > want_k) {
                    int want2 = std::min(PLD_TIERS[1], max_k_probe);
                    k_pld_raw = find_pld_draft(slot, anchor, want2, pld_draft, &match_len);
                }
            } else {
                // Cooldown active: ONLY bypass if an exact >=10-gram edit-boundary re-sync hits!
                int want_k = std::min(PLD_TIERS[std::max(1, tier)], max_k_probe);
                k_pld_raw = find_pld_draft(slot, anchor, want_k, pld_draft, &match_len);
                if (match_len >= 10 && k_pld_raw >= 3) {
                    pld_cooldown_[slot] = 0;
                } else {
                    pld_cooldown_[slot]--;
                    k_pld_raw = 0;
                }
            }
            if (k_pld_raw >= 3) {
                int k_pld = k_pld_raw;
                uint32_t old_seq = kvs.seq_len;
                int32_t verify_ids[129];
                verify_ids[0] = anchor;
                for (int i = 0; i < k_pld; ++i) verify_ids[1 + i] = pld_draft[i];
                uint32_t B_ver = (uint32_t)(1 + k_pld);

                double t_v0 = now_s();
                forward_tokens_slot(slot, verify_ids, B_ver, true, -1, nullptr, true, true, false);
                double ver_ms = (now_s() - t_v0) * 1000.0;
                ds_stats_.verify_ms += ver_ms;

                const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
                int n_acc = 0;
                for (int i = 0; i < k_pld; ++i) {
                    if (tgt[i] == pld_draft[i]) {
                        emitted_out.push_back(pld_draft[i]);
                        n_acc++;
                    } else {
                        break;
                    }
                }
                int32_t bonus = tgt[n_acc];
                emitted_out.push_back(bonus);
                uint32_t n_emit = (uint32_t)(n_acc + 1);

                kvs.seq_len = old_seq + n_emit;
                if (B_ver <= dss.tap_cap) {
                    dss.pending_n = n_emit;
                } else {
                    // B_ver > tap_cap (rare): tap was written to s_tap_h_, copy last min(n_emit, tap_cap) rows!
                    uint32_t keep = std::min<uint32_t>(n_emit, dss.tap_cap);
                    uint32_t skip = n_emit - keep;
                    const size_t tap_rb = 3ull * ErnieConfig::H * 2ull;
                    std::memcpy(dss.pending_tap.cpu_ptr,
                                (const uint8_t*)s_tap_h_.cpu_ptr + (size_t)skip * tap_rb,
                                (size_t)keep * tap_rb);
                    dss.ctx_len += skip;
                    dss.pending_n = keep;
                }
                history_[slot].push_back(anchor);
                for (int i = 0; i < n_acc; ++i) history_[slot].push_back(pld_draft[i]);
                if (n_acc >= 8 || (n_acc == k_pld && k_pld >= 6)) {
                    pld_streak_[slot] = std::min(3, pld_streak_[slot] + 1);
                } else if (n_acc < 2) {
                    pld_streak_[slot] = 0;
                }
                pld_cooldown_[slot] = (n_acc >= 2) ? 0 : 4;

                ds_stats_.cycles++;
                ds_stats_.pld_cycles++;
                ds_stats_.pld_accepted += (uint64_t)n_acc;
                ds_stats_.proposed += (uint64_t)k_pld;
                ds_stats_.accepted += (uint64_t)n_acc;
                ds_stats_.emitted += (uint64_t)n_emit;
                return bonus;
            }
        }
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

        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_pf_ds_n_[s] > 0u) {
                uint32_t pn = pending_pf_ds_n_[s]; pending_pf_ds_n_[s] = 0u;
                uint32_t keep = std::min<uint32_t>(pn, 256u), skip = pn - keep;
                uint64_t tb = (pn <= ds_kv_[s].tap_cap) ? ds_kv_[s].pending_tap.gpu_addr : s_tap_h_.gpu_addr;
                ds_kv_[s].ctx_len += skip;
                encode_dspark_inject_ctx((int)s, tb + (uint64_t)skip * 3ull * ErnieConfig::H * 2ull, keep, ds_kv_[s].ctx_len);
                ds_kv_[s].ctx_len += keep;
            }
        }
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
        // Allow BR=2 tree when Q8_0 Markov is active, adaptive pruning is on, no 128-tok HCA compressor boundary
        // is crossed, and within dense MLA range (<= 2176)!
        uint32_t cur_seq = kvs.seq_len;
        bool allow_tree = ds_cfg_.use_tree_br2 && ds_cfg_.adaptive_prune && ds_cfg_.use_q8_draft && ds_cfg_.use_markov &&
                          ((cur_seq + 8u) <= max_ctx_) &&
                          ((cur_seq + 8u) <= (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE)) &&
                          (((cur_seq + 8u) / ErnieConfig::COMPRESS_RATIO) == (cur_seq / ErnieConfig::COMPRESS_RATIO)) &&
                          (temp <= 0.0f || use_gpu_stoch);
        constexpr int K_B1_MAX = 3;

        if (temp <= 0.0f) {
            if (ds_cfg_.use_markov) {
                for (int step = 0; step < K; ++step) {
                    if (ds_cfg_.use_q8_draft) {
                        if (allow_tree && step == 0) {
                            // Step 0: single SLC pass extracts BOTH top1 (br0) AND top2 (br1) + exact p1, p2!
                            struct { uint32_t V, step, K_stride, chain_stride, n_blocks, write_logits, B_streams; } mp{
                                ErnieConfig::VOCAB_SIZE, 0u, 0u, 8u, NBLK, 0u, 1u
                            };
                            bind_and_dispatch(pso_ds_mk_top2_s1_,
                                              {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr,
                                               w_.dspark.markov_w2_q8_w.gpu_addr, w_.dspark.markov_w2_q8_s.gpu_addr,
                                               s_ds_chain_.gpu_addr,
                                               s_am_val_.gpu_addr, s_am_idx_.gpu_addr,
                                               s_am_val2_.gpu_addr, s_am_idx2_.gpu_addr, s_am_l_.gpu_addr},
                                              &mp, sizeof(mp), NBLK, 1, 1, 256);
                            mm_enc_barrier(ctx_);
                            bind_and_dispatch(pso_ds_mk_top2_s2_,
                                              {s_am_val_.gpu_addr, s_am_idx_.gpu_addr,
                                               s_am_val2_.gpu_addr, s_am_idx2_.gpu_addr, s_am_l_.gpu_addr,
                                               s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr, s_ds_step_max_.gpu_addr},
                                              &mp, sizeof(mp), 1, 1, 1, 256);
                            mm_enc_barrier(ctx_);
                        } else {
                            // Steps 1..2 with allow_tree: B_streams=2, K_stride=0 shares base_logits[step] & SLC mw2_q8!
                            uint32_t n_str = (allow_tree && step < K_B1_MAX) ? 2u : 1u;
                            struct { uint32_t V, step, K_stride, chain_stride, n_blocks, write_logits, B_streams; } mp{
                                ErnieConfig::VOCAB_SIZE, (uint32_t)step, 0u, 8u, NBLK, 0u, n_str
                            };
                            bind_and_dispatch(pso_ds_markov_q8_1_,
                                              {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr,
                                               w_.dspark.markov_w2_q8_w.gpu_addr, w_.dspark.markov_w2_q8_s.gpu_addr,
                                               s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr,
                                               s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr},
                                              &mp, sizeof(mp), NBLK, n_str, 1, 256);
                            mm_enc_barrier(ctx_);
                            bind_and_dispatch(pso_ds_markov_q8_2_,
                                              {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr,
                                               s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr, s_ds_step_max_.gpu_addr},
                                              &mp, sizeof(mp), n_str, 1, 1, 256);
                            mm_enc_barrier(ctx_);
                        }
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
            // Single-CB Stochastic T>0 (with optional BR=2 lossless q_0_alt tree!):
            float* u_arr = (float*)s_ds_u_rand_.cpu_ptr;
            for (int step = 0; step < K; ++step) u_arr[step] = (float)rng_uniform(rng);
            if (allow_tree) {
                for (int step = 0; step < K_B1_MAX; ++step) u_arr[8 + step] = (float)rng_uniform(rng);
            }

            for (int step = 0; step < K; ++step) {
                uint32_t n_str = (allow_tree && step >= 1 && step < K_B1_MAX) ? 2u : 1u;
                struct { uint32_t V, step, K_stride, chain_stride, n_blocks, write_logits, B_streams; } mp{
                    ErnieConfig::VOCAB_SIZE, (uint32_t)step, 0u, 8u, NBLK, 1u, n_str
                };
                bind_and_dispatch(pso_ds_markov_q8_1_,
                                  {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr,
                                   w_.dspark.markov_w2_q8_w.gpu_addr, w_.dspark.markov_w2_q8_s.gpu_addr,
                                   s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr,
                                   s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr},
                                  &mp, sizeof(mp), NBLK, n_str, 1, 256);
                mm_enc_barrier(ctx_);
                bind_and_dispatch(pso_ds_markov_q8_2_,
                                  {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr,
                                   s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr, s_ds_step_max_.gpu_addr},
                                  &mp, sizeof(mp), n_str, 1, 1, 256);
                mm_enc_barrier(ctx_);
                uint32_t smode = (allow_tree && step == 0) ? 2u : 1u;
                encode_gpu_filter_sample_r3(
                    s_ds_step_logits_.gpu_addr, s_ds_step_max_.gpu_addr,
                    n_str, (uint32_t)step, 8u, temp, top_k, top_p, smode, (uint32_t)step, 8u,
                    s_ds_u_rand_.gpu_addr,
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

        // Read exact draft confidences & apply Bayes-Optimal Tree Selector!
        const float* q0_raw = (const float*)s_ds_q_conf_.cpu_ptr;
        const float* q1_raw = q0_raw + 8;
        int k0_max = K;
        int k1_max = allow_tree ? std::min(K, K_B1_MAX) : 0;
        if (use_gpu_stoch) {
            const int32_t* d_cnt = (const int32_t*)s_draft_dist_cnt_.cpu_ptr;
            for (int i = 0; i < K; ++i) {
                if (d_cnt[i] <= 0) { k0_max = i; break; }
            }
            if (k0_max == 0) {
                k1_max = 0;
            } else if (k1_max > 0) {
                if (q1_raw[0] <= 0.0f || chain[9] == chain[1]) {
                    k1_max = 0;
                } else {
                    for (int i = 1; i < k1_max; ++i) {
                        if (d_cnt[8 + i] <= 0) { k1_max = i; break; }
                    }
                }
            }
        } else if (k1_max > 0 && (q1_raw[0] <= 0.0f || chain[9] == chain[1])) {
            k1_max = 0;
        }

        int k0 = k0_max, k1 = 0;
        if (allow_tree && k0_max > 0) {
            pruner_.choose_c1_tree(q0_raw, k0_max, q1_raw, k1_max, ds_cfg_.tree_pen_ms, k0, k1, temp > 0.0f);
        } else if (ds_cfg_.adaptive_prune && ds_cfg_.use_q8_draft && ds_cfg_.use_markov && k0_max > 0) {
            k0 = pruner_.choose_c1_depth(q0_raw, k0_max, temp > 0.0f);
        }

        // 2. Target Verify pass on [anchor, br0[0..k0-1], br1[0..k1-1]]!
        uint32_t old_seq = kvs.seq_len;
        uint32_t br1_off = (k1 > 0) ? (uint32_t)(1 + k0) : 0u;
        uint32_t B_ver = (uint32_t)(1 + k0 + k1);
        int32_t verify_ids[8];
        verify_ids[0] = chain[0];
        for (int i = 0; i < k0; ++i) verify_ids[1 + i] = chain[1 + i];
        for (int i = 0; i < k1; ++i) verify_ids[1 + k0 + i] = chain[8 + 1 + i];

        double t_v0 = now_s();
        forward_tokens_slot(slot, verify_ids, B_ver, true, -1, nullptr, true, true, false,
                            use_gpu_stoch ? temp : 0.0f, top_k, top_p, br1_off);
        double ver_ms = (now_s() - t_v0) * 1000.0;
        ds_stats_.verify_ms += ver_ms;
        pruner_.observe_timing(B_ver, ver_ms, draft_ms, false);

        // 3. Exact 100% lossless verification (greedy OR 2-stage Leviathan-Chen T>0 with Stack FixedDist!)
        int n_acc = 0;
        int32_t bonus = 0;
        bool won_br1 = false;

        if (temp <= 0.0f) {
            const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
            // Check Branch 0 step 0
            bool acc0 = (k0 > 0 && tgt[0] == verify_ids[1]);
            if (k0 > 0 && ds_cfg_.use_q8_draft && ds_cfg_.use_markov) pruner_.observe(q0_raw[0], acc0);
            if (acc0) {
                emitted_out.push_back(verify_ids[1]);
                n_acc = 1;
                for (int i = 1; i < k0; ++i) {
                    bool acc = (tgt[i] == verify_ids[i + 1]);
                    if (ds_cfg_.use_q8_draft && ds_cfg_.use_markov) pruner_.observe(q0_raw[i], acc);
                    if (acc) { emitted_out.push_back(verify_ids[i + 1]); n_acc++; }
                    else break;
                }
                bonus = tgt[n_acc];
            } else if (k1 > 0 && tgt[0] == verify_ids[br1_off]) {
                // Branch 0 rejected at step 0, Branch 1 WON!
                won_br1 = true;
                emitted_out.push_back(verify_ids[br1_off]);
                n_acc = 1;
                for (int i = 1; i < k1; ++i) {
                    bool acc = (tgt[br1_off + (uint32_t)(i - 1)] == verify_ids[br1_off + (uint32_t)i]);
                    pruner_.observe(q1_raw[i], acc);
                    if (acc) { emitted_out.push_back(verify_ids[br1_off + (uint32_t)i]); n_acc++; }
                    else break;
                }
                bonus = tgt[br1_off + (uint32_t)(n_acc - 1)];
            } else {
                bonus = tgt[0];
            }
        } else {
            const float*   tgt_lg  = (const float*)s_logits_.cpu_ptr;
            const int32_t* t_cnt_a = (const int32_t*)s_tgt_dist_cnt_.cpu_ptr;
            const int32_t* t_ids_a = (const int32_t*)s_tgt_dist_ids_.cpu_ptr;
            const float*   t_pr_a  = (const float*)s_tgt_dist_probs_.cpu_ptr;
            const int32_t* d_cnt_a = (const int32_t*)s_draft_dist_cnt_.cpu_ptr;
            const int32_t* d_ids_a = (const int32_t*)s_draft_dist_ids_.cpu_ptr;
            const float*   d_pr_a  = (const float*)s_draft_dist_probs_.cpu_ptr;

            auto load_tgt = [&](uint32_t row, FixedDist& out) {
                if (use_gpu_stoch && read_fixed_gpu_dist(t_cnt_a, t_ids_a, t_pr_a, row, out)) return;
                auto v = build_filtered_dist(tgt_lg + (size_t)row * ErnieConfig::VOCAB_SIZE,
                                             ErnieConfig::VOCAB_SIZE, temp, top_k, top_p);
                vec_to_fixed(v, out);
            };
            auto load_dft = [&](uint32_t row, int fallback_step, FixedDist& out) {
                if (use_gpu_stoch && read_fixed_gpu_dist(d_cnt_a, d_ids_a, d_pr_a, row, out)) return;
                vec_to_fixed(draft_dists[fallback_step], out);
            };

            if (k0 == 0) {
                FixedDist p0; load_tgt(0u, p0);
                bonus = fixed_sample(p0, rng);
            } else {
                FixedDist p0, q0;
                load_tgt(0u, p0);
                load_dft(0u, 0, q0);
                int32_t a0 = verify_ids[1];
                float pa0 = fixed_prob_of(p0, a0), qa0 = fixed_prob_of(q0, a0);
                float ap0 = (qa0 > 0.0f) ? std::min(1.0f, pa0 / qa0) : 0.0f;
                bool acc0 = (rng_uniform(rng) < (double)ap0);
                if (use_gpu_stoch) pruner_.observe(q0_raw[0], acc0, true);

                if (acc0) {
                    emitted_out.push_back(a0);
                    n_acc = 1;
                    bool rejected = false;
                    for (int i = 1; i < k0; ++i) {
                        FixedDist pt, qd;
                        load_tgt((uint32_t)i, pt);
                        load_dft((uint32_t)i, i, qd);
                        int32_t dt = verify_ids[i + 1];
                        float px = fixed_prob_of(pt, dt), qx = fixed_prob_of(qd, dt);
                        float ap = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
                        bool acc = (rng_uniform(rng) < (double)ap);
                        if (use_gpu_stoch) pruner_.observe(q0_raw[i], acc, true);
                        if (acc) {
                            emitted_out.push_back(dt);
                            n_acc++;
                        } else {
                            bonus = fixed_sample_residual(pt, qd, rng);
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        FixedDist plast; load_tgt((uint32_t)k0, plast);
                        bonus = fixed_sample(plast, rng);
                    }
                } else if (k1 > 0) {
                    // Exact 2nd-stage lossless Leviathan-Chen: target = p_res, draft = q_0_alt!
                    FixedDist p_res, q_alt;
                    fixed_build_residual(p0, q0, p_res);
                    fixed_build_cond_alt(q0, a0, q_alt);
                    int32_t b0 = verify_ids[br1_off];
                    float pr_b0 = fixed_prob_of(p_res, b0), qa_b0 = fixed_prob_of(q_alt, b0);
                    float ap1 = (qa_b0 > 0.0f) ? std::min(1.0f, pr_b0 / qa_b0) : 0.0f;
                    bool acc_b0 = (rng_uniform(rng) < (double)ap1);
                    if (acc_b0) {
                        won_br1 = true;
                        emitted_out.push_back(b0);
                        n_acc = 1;
                        bool rejected = false;
                        for (int i = 1; i < k1; ++i) {
                            FixedDist pt, qd;
                            load_tgt(br1_off + (uint32_t)(i - 1), pt);
                            load_dft(8u + (uint32_t)i, i, qd);
                            int32_t dt = verify_ids[br1_off + (uint32_t)i];
                            float px = fixed_prob_of(pt, dt), qx = fixed_prob_of(qd, dt);
                            float ap = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
                            bool acc = (rng_uniform(rng) < (double)ap);
                            pruner_.observe(q1_raw[i], acc, true);
                            if (acc) {
                                emitted_out.push_back(dt);
                                n_acc++;
                            } else {
                                bonus = fixed_sample_residual(pt, qd, rng);
                                rejected = true;
                                break;
                            }
                        }
                        if (!rejected) {
                            FixedDist plast; load_tgt(br1_off + (uint32_t)(k1 - 1), plast);
                            bonus = fixed_sample(plast, rng);
                        }
                    } else {
                        bonus = fixed_sample_residual(p_res, q_alt, rng);
                    }
                } else {
                    bonus = fixed_sample_residual(p0, q0, rng);
                }
            }
        }
        emitted_out.push_back(bonus);
        uint32_t n_emit = (uint32_t)(n_acc + 1);

        if (won_br1) {
            commit_tree_branch1_state(slot, old_seq, br1_off, (uint32_t)n_acc);
        }

        // O(1) exact rollback of target KV cache + mark n_emit tapped hidden states pending for next draft!
        kvs.seq_len = old_seq + n_emit;
        dss.pending_n = n_emit;
        history_[slot].push_back(anchor);
        for (int i = 0; i < n_acc; ++i) {
            history_[slot].push_back(emitted_out[emitted_out.size() - (size_t)n_emit + (size_t)i]);
        }

        ds_stats_.cycles++;
        if (k1 > 0) ds_stats_.tree_cycles++;
        if (won_br1) ds_stats_.br1_wins++;
        ds_stats_.proposed += (uint64_t)(k0 + k1);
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
        double ms_hca   = time_fn([&]() { encode_hca_attn(l1.hca, kv_[0].hca[1], kv_[0].local_mask, 1u, pos); });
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
        double ms_hca  = time_fn([&]() { encode_hca_attn(l1.hca, kv_[0].hca[1], kv_[0].local_mask, 7u, pos); });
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
                struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; uint32_t local_mask; } ap{
                    B, pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO, 1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA, kv_[0].local_mask
                };
                bind_and_dispatch(pso_hca_sdpa_fast_,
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
            double t_hca_tot = time_fn([&]() { encode_hca_attn(ha, kv_[0].hca[1], kv_[0].local_mask, B, test_pos); }, 3);
            double t_hca_sdpa = time_fn([&]() {
                struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; uint32_t local_mask; } ap{
                    B, test_pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO, 1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA, kv_[0].local_mask
                };
                bind_and_dispatch(pso_hca_sdpa_r5_,
                                  {s_q_.gpu_addr, kv_[0].hca[1].local_kv.gpu_addr, kv_[0].hca[1].pooled_kv.gpu_addr, ha.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                  &ap, sizeof(ap), 4, B, 1, 128);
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
                bind_and_dispatch(pso_idx_score_r5_, {s_mla_idx_q_.gpu_addr, kv_[0].mla[7].idx_k.gpu_addr, s_mla_idx_w_.gpu_addr, s_mla_idx_scores_.gpu_addr},
                                  &sp, sizeof(sp), (end_S + 31u) >> 5, (B + 15u) >> 4, 1, 256);
                mm_enc_barrier(ctx_);
                struct { uint32_t B, start_pos, max_S, topk, window; } tp{B, test_pos, end_S, ErnieConfig::IDX_TOPK, ErnieConfig::WINDOW_SIZE};
                bind_and_dispatch(pso_mla_idx_topk_r8_, {s_mla_idx_scores_.gpu_addr, s_mla_sel_idx_.gpu_addr}, &tp, sizeof(tp), B, 1, 1, 256);
            }, 3) : 0.0;
            double t_mla_sdpa = time_fn([&]() {
                uint32_t sp_len = use_sp ? (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) : 0u;
                struct { uint32_t B, start_pos, sparse_len; float scale; } ap{B, test_pos, sp_len, 1.0f / std::sqrt(256.0f)};
                bind_and_dispatch(pso_mla_sdpa_r5_,
                                  {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, kv_[0].mla[7].kv.gpu_addr, kv_[0].mla[7].kpe.gpu_addr,
                                   ma.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 4, B, 1, 128);
            }, 3);

            double t_l0 = time_fn([&]() { encode_dense_mlp(l0.dense_mlp, B); }, 3);
            double t_moe_tot = time_fn([&]() { encode_latent_moe(mm, B); }, 3);
            double t_moe_gu = time_fn([&]() {
                struct { uint32_t top_k, N, K; } mp{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
                uint64_t mp_addr = mm_push_constants(ctx_, &mp, sizeof(mp));
                mm_enc_set_pipeline(ctx_, pso_moe_up_seg128_r4_);
                mm_argtable_set_addr(at_, 0, s_latent_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm.exp_w1_w.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm.exp_w1_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm.exp_w3_w.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm.exp_w3_s.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 9, mp_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, 256, 1, 1);
            }, 3);
            double t_moe_dn = time_fn([&]() {
                struct { uint32_t top_k, N, K; } mp{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
                uint64_t mp_addr = mm_push_constants(ctx_, &mp, sizeof(mp));
                mm_enc_set_pipeline(ctx_, pso_moe_dn_seg128_r4_);
                mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm.exp_w2_w.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm.exp_w2_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_moe_exp_out_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mp_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_dn_.gpu_addr, 256, 1, 1);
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

        // 4. Exact T_verify(B) curve for B = 1..64
        printf("=== T_verify(B) Full Backbone Curve (pos=%u) ===\n", kv_[0].seq_len);
        uint32_t saved_seq = kv_[0].seq_len;
        int32_t dummy_toks[64];
        for (int i = 0; i < 64; ++i) dummy_toks[i] = 2029 + i * 7;
        for (uint32_t bv : {1u, 4u, 7u, 12u, 16u, 20u, 24u, 28u, 32u, 40u, 48u, 64u}) {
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

    void profile_r9_hotspots() {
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

        printf("\n=== R9 Baseline Hotspot Profile ===\n");
        // 1. DSpark Draft LM Head & 3 MTP layers at B_draft = 6, 32, 48, 96, 128
        if (w_.dspark.loaded) {
            printf("  [DSpark Draft Components]\n");
            for (uint32_t bd : {6u, 32u, 48u, 96u, 128u}) {
                double t_mtp = time_fn([&]() {
                    Slice* h_cur = &s_hc_a_;
                    Slice* h_nxt = &s_hc_b_;
                    for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                        const LayerWeights& lw = w_.dspark.layers[ml];
                        encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, bd);
                        encode_dspark_hca_attn(lw.hca, ds_kv_[0].ctx_kv[ml], bd, std::max(1u, ds_kv_[0].ctx_len));
                        encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, bd);
                        std::swap(h_cur, h_nxt);
                        encode_mhc_collapse(h_cur->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, bd);
                        encode_latent_moe(lw.moe, bd);
                        encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, bd);
                        std::swap(h_cur, h_nxt);
                    }
                }, 3);
                double t_q8_lm = time_fn([&]() {
                    struct { uint32_t B, N, K; } qp{bd, ErnieConfig::VOCAB_SIZE, ErnieConfig::H};
                    if (bd <= 8u) {
                        bind_and_dispatch(pso_q8_lmhead_mb_,
                                          {s_head_f32_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                           w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                          &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 3u) >> 2, 1, 1, 64);
                    } else {
                        struct { uint32_t n; } cp{bd * ErnieConfig::H};
                        bind_and_dispatch(pso_f32_to_bf16_, {s_head_f32_.gpu_addr, s_head_bf16_.gpu_addr},
                                          &cp, sizeof(cp), (cp.n + 1023u) / 1024u, 1, 1, 256);
                        mm_enc_barrier(ctx_);
                        bind_and_dispatch(pso_q8_lmhead_nax_,
                                          {s_head_bf16_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                           w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                          &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, (bd + 15u) >> 4, 1, 128);
                    }
                }, 3);
                uint32_t bs = (bd == 6u) ? 1u : (bd == 128u ? 64u : (bd == 96u ? 32u : (bd == 48u ? 16u : 8u)));
                uint32_t ld = bd / bs;
                double t_mk = time_fn([&]() {
                    for (uint32_t step = 0; step < ld; ++step) {
                        struct { uint32_t V, step, K_stride, chain_stride, n_blocks, write_logits, B_streams; } mp{
                            ErnieConfig::VOCAB_SIZE, step, ld, 8u, 256u, 0u, bs
                        };
                        bind_and_dispatch(pso_ds_markov_q8_1_,
                                          {s_logits_.gpu_addr, w_.dspark.markov_w1.gpu_addr,
                                           w_.dspark.markov_w2_q8_w.gpu_addr, w_.dspark.markov_w2_q8_s.gpu_addr,
                                           s_ds_chain_.gpu_addr, s_ds_step_logits_.gpu_addr,
                                           s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr},
                                          &mp, sizeof(mp), 256u, bs, 1, 256);
                        mm_enc_barrier(ctx_);
                        bind_and_dispatch(pso_ds_markov_q8_2_,
                                          {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_l_.gpu_addr,
                                           s_ds_chain_.gpu_addr, s_ds_q_conf_.gpu_addr, s_ds_step_max_.gpu_addr},
                                          &mp, sizeof(mp), bs, 1, 1, 256);
                        mm_enc_barrier(ctx_);
                    }
                }, 3);
                printf("    B_draft=%3u (c%-2u L=%u): 3xMTP=%5.2fms | Q8_lmhead=%5.2fms | Markov=%4.2fms | sum=%5.2fms\n",
                       bd, bs, ld, t_mtp, t_q8_lm, t_mk, t_mtp + t_q8_lm + t_mk);
                fflush(stdout);
            }
        }

        // 2. Target Verify Breakdown at B=64, 128, 192
        const LayerWeights& l1 = w_.layers[1];
        const LayerWeights& l7 = w_.layers[7];
        const LayerWeights& l0 = w_.layers[0];
        printf("  [Target Verify Components (pos=%u)]\n", kv_[0].seq_len);
        for (uint32_t B : {64u, 128u, 192u}) {
            double t_mhc = time_fn([&]() {
                encode_mhc_collapse(s_hc_a_.gpu_addr, l1.attn_hc, l1.attn_norm.gpu_addr, B);
                encode_mhc_expand(s_branch_out_.gpu_addr, s_hc_a_.gpu_addr, s_hc_b_.gpu_addr, B);
            }, 3);
            double t_hca = time_fn([&]() { encode_hca_attn(l1.hca, kv_[0].hca[1], kv_[0].local_mask, B, kv_[0].seq_len); }, 3);
            double t_mla = time_fn([&]() { encode_mla_attn(l7.mla, kv_[0].mla[7], B, kv_[0].seq_len); }, 3);
            double t_moe = time_fn([&]() { encode_latent_moe(l1.moe, B); }, 3);
            double t_hd  = time_fn([&]() { encode_head_and_argmax(s_hc_a_.gpu_addr, B, true); }, 3);
            double est = t_mhc * 86 + t_hca * 37 + t_mla * 6 + t_moe * 42 + t_hd;
            printf("    B=%3u: mHC=%.2f HCA=%.2f MLA=%.2f MoE=%.2f Head+LM=%.2f | est=%.2fms\n",
                   B, t_mhc * 86, t_hca * 37, t_mla * 6, t_moe * 42, t_hd, est);
            fflush(stdout);
        }

        // 3. Prefill Breakdown at B=4636 (pos=0) and B=5120 (pos=13484)
        printf("  [Prefill Chunk Components]\n");
        for (auto pair : std::initializer_list<std::pair<uint32_t, uint32_t>>{{4636u, 0u}, {5120u, 13484u}}) {
            uint32_t B = pair.first, test_pos = pair.second;
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            encode_mhc_collapse(s_hc_a_.gpu_addr, l1.ffn_hc, l1.ffn_norm.gpu_addr, B);
            encode_latent_moe(l1.moe, B);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);

            double t_mhc = time_fn([&]() {
                encode_mhc_collapse(s_hc_a_.gpu_addr, l1.attn_hc, l1.attn_norm.gpu_addr, B);
                encode_mhc_expand(s_branch_out_.gpu_addr, s_hc_a_.gpu_addr, s_hc_b_.gpu_addr, B);
            }, 2);
            double t_hca_tot = time_fn([&]() { encode_hca_attn(l1.hca, kv_[0].hca[1], kv_[0].local_mask, B, test_pos); }, 2);
            double t_hca_sdpa = time_fn([&]() {
                struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; uint32_t local_mask; } ap{
                    B, test_pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO, 1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA, kv_[0].local_mask
                };
                bind_and_dispatch(pso_hca_sdpa_r5_,
                                  {s_q_.gpu_addr, kv_[0].hca[1].local_kv.gpu_addr, kv_[0].hca[1].pooled_kv.gpu_addr, l1.hca.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                  &ap, sizeof(ap), 4, B, 1, 128);
            }, 2);
            double t_mla_tot = time_fn([&]() { encode_mla_attn(l7.mla, kv_[0].mla[7], B, test_pos); }, 2);
            uint32_t end_S = test_pos + B;
            bool use_sp = (end_S > (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE));
            double t_mla_sdpa = time_fn([&]() {
                uint32_t sp_len = use_sp ? (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) : 0u;
                struct { uint32_t B, start_pos, sparse_len; float scale; } ap{B, test_pos, sp_len, 1.0f / std::sqrt(256.0f)};
                bind_and_dispatch(pso_mla_sdpa_r5_,
                                  {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, kv_[0].mla[7].kv.gpu_addr, kv_[0].mla[7].kpe.gpu_addr,
                                   l7.mla.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 4, B, 1, 128);
            }, 2);
            double t_moe_tot = time_fn([&]() { encode_latent_moe(l1.moe, B); }, 2);
            double t_l0 = time_fn([&]() { encode_dense_mlp(l0.dense_mlp, B); }, 2);
            double est = t_mhc * 86 + t_hca_tot * 37 + t_mla_tot * 6 + t_l0 + t_moe_tot * 42;
            printf("    B=%4u @ pos=%5u: mHC=%.1f HCA=%.1f(sdpa=%.1f) MLA=%.1f(sdpa=%.1f) L0=%.1f MoE=%.1f | est=%.1fms (%.0f tok/s)\n",
                   B, test_pos, t_mhc * 86, t_hca_tot * 37, t_hca_sdpa * 37, t_mla_tot * 6, t_mla_sdpa * 6,
                   t_l0, t_moe_tot * 42, est, (double)B * 1000.0 / est);
            fflush(stdout);
        }
    }

    void ab_r9_wave1(const std::vector<int32_t>& prompt_ids, const std::vector<int32_t>& ref_gen) {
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

        printf("\n=== R9 Wave 1 A/B: Q8_0 Draft lm_head + BF16 Target lm_head + 8-SG Lockstep MLA/HCA ===\n");
        // Populate s_head_f32_ / s_head_bf16_ with real hidden states
        {
            uint16_t* hb = (uint16_t*)s_head_bf16_.cpu_ptr;
            for (size_t i = 0; i < 192ull * ErnieConfig::H; ++i) {
                float v = std::sin((float)(i % 997) * 0.013f) * 0.5f;
                hb[i] = f32_to_bf16(v);
            }
        }

        // 1A-i. Q8_0 Draft lm_head A/B + exact parity vs R8 m16!
        if (w_.dspark.loaded) {
            printf("  [Exp 1A-i: Q8_0 Draft lm_head (m16 vs bm128)]\n");
            for (uint32_t bd : {16u, 32u, 48u, 64u, 96u, 128u, 192u}) {
                struct { uint32_t B, N, K; } qp{bd, ErnieConfig::VOCAB_SIZE, ErnieConfig::H};
                auto run_mode = [&](int mode) -> double {
                    return time_fn([&]() {
                        if (mode == 0) {
                            bind_and_dispatch(pso_q8_lmhead_nax_,
                                              {s_head_bf16_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                               w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                              &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, (bd + 15u) >> 4, 1, 128);
                        } else {
                            bind_and_dispatch(pso_q8_lmhead_bm128_r9_,
                                              {s_head_bf16_.gpu_addr, w_.dspark.lm_head_q8_w.gpu_addr,
                                               w_.dspark.lm_head_q8_s.gpu_addr, s_logits_.gpu_addr},
                                              &qp, sizeof(qp), (ErnieConfig::VOCAB_SIZE + 31u) >> 5, (bd + 127u) >> 7, 1, 128);
                        }
                    }, 4);
                };
                double t0 = run_mode(0);
                std::vector<float> ref(last_logits(0), last_logits(0) + (size_t)bd * ErnieConfig::VOCAB_SIZE);
                double t2 = run_mode(2);
                float d2 = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) d2 = std::max(d2, std::fabs(last_logits(0)[i] - ref[i]));
                printf("    B=%3u: R8_m16=%5.2fms | R9_bm128=%5.2fms(d=%.5f)\n", bd, t0, t2, d2);
                fflush(stdout);
            }
        }

        // 1A-ii. Target BF16 MultiMax lm_head A/B + exact parity vs R8 m64!
        printf("  [Exp 1A-ii: Target BF16 MultiMax lm_head (R8 m64 vs R9 m128)]\n");
        for (uint32_t bv : {64u, 96u, 128u, 160u, 192u}) {
            struct { int32_t M, N, K; uint32_t flags; } lp{(int32_t)bv, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, 4u};
            double t0 = time_fn([&]() {
                bind_and_dispatch(pso_bf16_nax_m64_,
                                  {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, (bv + 63u) >> 6, 1, 128);
            }, 4);
            std::vector<float> ref(last_logits(0), last_logits(0) + (size_t)bv * ErnieConfig::VOCAB_SIZE);
            double t1 = time_fn([&]() {
                bind_and_dispatch(pso_bf16_lmhead_m128_r9_,
                                  {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 31u) >> 5, (bv + 127u) >> 7, 1, 128);
            }, 4);
            float d1 = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) d1 = std::max(d1, std::fabs(last_logits(0)[i] - ref[i]));
            printf("    B=%3u: R8_m64=%5.2fms | R9_m128=%5.2fms(d=%.5f)\n", bv, t0, t1, d1);
            fflush(stdout);
        }

        // 1B. 8-SG Lockstep L1-Shared Double-Half Flash MLA & HCA A/B!
        printf("  [Exp 1B: 8-SG Lockstep Flash MLA & HCA (R5 4SG vs 8SG-bk128)]\n");
        const LayerWeights& l1 = w_.layers[1];
        const LayerWeights& l7 = w_.layers[7];
        {
            for (auto pair : std::initializer_list<std::pair<uint32_t, uint32_t>>{{4636u, 0u}, {5120u, 13484u}}) {
                uint32_t B = pair.first, pos = pair.second;
                uint32_t end_S = pos + B;
                bool use_sp = (end_S > (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE));
                uint32_t sp_len = use_sp ? (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) : 0u;
                if (use_sp) {
                    int32_t* si = (int32_t*)s_mla_sel_idx_.cpu_ptr;
                    for (uint32_t r = 0; r < B; ++r) {
                        for (uint32_t k = 0; k < sp_len; ++k) si[(size_t)r * sp_len + k] = (int32_t)((k * 7u) % (pos + r + 1u));
                    }
                }
                double th[2], tm[2];
                for (int mode : {0, 1}) {
                    struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; uint32_t local_mask; } hap{
                        B, pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO, 1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA, kv_[0].local_mask
                    };
                    th[mode] = time_fn([&]() {
                        MMPipeline* pso = (mode == 0) ? pso_hca_sdpa_r5_ : pso_hca_sdpa_8sg128_r9_;
                        uint32_t gx = (mode == 0) ? 4u : 2u;
                        uint32_t tx = (mode == 0) ? 128u : 256u;
                        bind_and_dispatch(pso,
                                          {s_q_.gpu_addr, kv_[0].hca[1].local_kv.gpu_addr, kv_[0].hca[1].pooled_kv.gpu_addr,
                                           l1.hca.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                          &hap, sizeof(hap), gx, B, 1, tx);
                    }, 3);
                    struct { uint32_t B, start_pos, sparse_len; float scale; } map{B, pos, sp_len, 1.0f / std::sqrt(256.0f)};
                    tm[mode] = time_fn([&]() {
                        MMPipeline* pso = (mode == 0) ? pso_mla_sdpa_r5_ : pso_mla_sdpa_8sg128_r9_;
                        uint32_t gx = (mode == 0) ? 4u : 2u;
                        uint32_t tx = (mode == 0) ? 128u : 256u;
                        bind_and_dispatch(pso,
                                          {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, kv_[0].mla[7].kv.gpu_addr, kv_[0].mla[7].kpe.gpu_addr,
                                           l7.mla.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                          &map, sizeof(map), gx, B, 1, tx);
                    }, 3);
                }
                printf("    B=%4u @ pos=%5u HCA(x37): R5_4SG=%5.1fms | 8SG_bk128=%5.1fms\n", B, pos, th[0]*37, th[1]*37);
                printf("    B=%4u @ pos=%5u MLA(x 6): R5_4SG=%5.1fms | 8SG_bk128=%5.1fms\n", B, pos, tm[0]*6, tm[1]*6);
                fflush(stdout);
            }
        }

        // 1A-iii. End-to-end CLI c8/c16/c32/c64 A/B: R8 ctrl vs R9 lm_head (q8_bm128 + bf16_m128)!
        if (w_.dspark.loaded) {
            printf("  [Exp 1A-iii: CLI c16/c32/c64 Control vs R9 lm_head]\n");
            for (int cfg = 0; cfg < 2; ++cfg) {
                ds_cfg_.q8_lmhead_mode_r9 = (cfg == 0) ? 0 : 2;
                ds_cfg_.bf16_lmhead_m128_r9 = (cfg == 1);
                const char* tag = (cfg == 0) ? "R8-ctrl" : "R9-lmhd";
                for (uint32_t NS : {16u, 32u, 64u}) {
                    bayes_pruner().reset();
                    dspark_stats().reset();
                    std::vector<int32_t> slots(NS), anchors(NS, 0), top_ks(NS, 1);
                    std::vector<const int32_t*> ptrs(NS);
                    std::vector<uint32_t> lens(NS);
                    std::vector<float> temps(NS, 0.0f), top_ps(NS, 1.0f);
                    std::vector<uint64_t> rngs(NS, 42ull);
                    for (uint32_t b = 0; b < NS; ++b) {
                        slots[b] = (int32_t)b; ptrs[b] = prompt_ids.data(); lens[b] = (uint32_t)prompt_ids.size();
                    }
                    double t_pf0 = now_s();
                    prefill_batch_cold(slots.data(), ptrs.data(), lens.data(), NS, true,
                                       temps.data(), top_ks.data(), top_ps.data(), rngs.data(), anchors.data());
                    double pf_ms = (now_s() - t_pf0) * 1000.0;
                    std::vector<std::vector<int32_t>> gens(NS);
                    for (uint32_t b = 0; b < NS; ++b) gens[b].push_back(anchors[b]);
                    dspark_stats().reset();
                    int cycs = (NS >= 32u) ? 16 : 20;
                    double t0 = now_s();
                    int total_new = 0;
                    std::vector<int32_t> em(NS * 8u), cnts(NS), new_anc(NS);
                    for (int cyc = 0; cyc < cycs; ++cyc) {
                        dspark_batch_step_adaptive(slots.data(), anchors.data(), temps.data(),
                                                   top_ks.data(), top_ps.data(), rngs.data(),
                                                   NS, em.data(), cnts.data(), new_anc.data());
                        for (uint32_t b = 0; b < NS; ++b) {
                            for (int j = 0; j < cnts[b]; ++j) gens[b].push_back(em[b * 8u + j]);
                            total_new += cnts[b];
                            anchors[b] = new_anc[b];
                        }
                    }
                    double dt = now_s() - t0;
                    int worst_diff = -1;
                    for (uint32_t b = 0; b < NS; ++b) {
                        int cn = std::min<int>((int)ref_gen.size(), (int)gens[b].size());
                        for (int i = 0; i < cn; ++i) if (ref_gen[i] != gens[b][i]) { worst_diff = i; break; }
                    }
                    const auto& st = dspark_stats();
                    printf("    [%s c%-2u] diff=%2d | pf=%6.1fms | %7.2f agg tok/s | emit=%.2f/s acc=%4.1f%% | dft=%5.2fms ver=%5.2fms\n",
                           tag, NS, worst_diff, pf_ms, (double)total_new / dt,
                           (double)total_new / ((double)NS * cycs), st.accept_pct(),
                           st.draft_ms / cycs, st.verify_ms / cycs);
                    fflush(stdout);
                }
            }
        }
    }

    void ab_r9_wave2(const std::vector<int32_t>& prompt_ids, const std::vector<int32_t>& ref_gen) {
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

        printf("\n=== R9 Move 37 Wave 2 A/B & Parity Suite ===\n");
        const LayerWeights& l1 = w_.layers[1];

        // Seed realistic activations via L1 B=192 forward
        std::vector<int32_t> p192(192);
        for (int i = 0; i < 192; ++i) p192[i] = prompt_ids[i % prompt_ids.size()];

        // 2A-i. Exact BIT-FOR-BIT Parity Check: seg128_4sg_r9 vs seg128_r5 (single-K ref) AND nax16_8k_r9 vs nax16_db!
        {
            printf("  [Exp 2A/2B-i: Exact Layer 1 Bit-Parity (B=192, single-K ref)]\n");
            bool saved_sk = ds_cfg_.use_sk64;
            ds_cfg_.use_sk64 = false;
            ds_cfg_.moe_nax16_8k_r9 = false;
            ds_cfg_.fp8_seg128_4sg_min_b = 999999u;
            ds_cfg_.fp8_seg128_4sg_pf_r9 = false;
            reset_kv();
            forward_tokens(p192.data(), 192u, false, 1);
            std::vector<uint16_t> ref_hc(last_hc_bf16(), last_hc_bf16() + 192ull * 4ull * 4096ull);

            ds_cfg_.moe_nax16_8k_r9 = true;
            ds_cfg_.fp8_seg128_4sg_min_b = 65u;
            reset_kv();
            forward_tokens(p192.data(), 192u, false, 1);
            float d_both = 0.0f;
            const uint16_t* cur = last_hc_bf16();
            for (size_t i = 0; i < ref_hc.size(); ++i) d_both = std::max(d_both, std::fabs(bf16_to_f32(cur[i]) - bf16_to_f32(ref_hc[i])));
            printf("    L1 B=192 max_abs_diff (nax16_8k_r9 + fp8_seg128_4sg_r9 vs single-K seg128_r5): %.6f\n", d_both);
            fflush(stdout);
            ds_cfg_.use_sk64 = saved_sk;
            ds_cfg_.moe_nax16_8k_r9 = false;
            ds_cfg_.fp8_seg128_4sg_min_b = 999999u;
        }

        // 2B-ii. Full-Backbone T_verify(B) Curve: W1-ctrl vs W2B(N<=8192, B>=65) + W2A(B>=97)!
        printf("  [Exp 2B-ii: Full-Backbone T_verify(B) Curve (pos=48)]\n");
        double meas_tv[193] = {};
        for (uint32_t B : {16u, 32u, 48u, 64u, 80u, 96u, 112u, 128u, 144u, 160u, 176u, 192u}) {
            auto run_tv = [&](bool w2) -> double {
                ds_cfg_.moe_nax16_8k_r9 = w2;
                ds_cfg_.fp8_seg128_4sg_min_b = w2 ? 65u : 999999u;
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    reset_kv();
                    kv_[0].seq_len = 48u;
                    MMCommitTiming tm{};
                    forward_tokens_slot(0, p192.data(), B, true, -1, &tm, false, false, false);
                    double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                    if (ms < best) best = ms;
                }
                return best;
            };
            double t_w1 = run_tv(false);
            double t_w2 = run_tv(true);
            meas_tv[B] = t_w2;
            printf("    B=%3u: W1-ctrl=%6.2fms | W2(4sg N<=8K + nax8k)=%6.2fms | delta=%+6.2fms (%+.1f%%)\n",
                   B, t_w1, t_w2, t_w2 - t_w1, 100.0 * (t_w2 - t_w1) / t_w1);
            fflush(stdout);
        }

        // 2C. End-to-End CLI c16/c32/c64 A/B Matrix (pre-warmed 64 slots + calibrated R9 priors!)
        if (w_.dspark.loaded) {
            // Pre-allocate all 64 slots so pf_ms is apples-to-apples across every config
            int32_t all64[64];
            for (int i = 0; i < 64; ++i) all64[i] = i;
            ensure_slots_allocated(all64, 64u);

            auto load_cal_priors = [&](bool cal) {
                bayes_pruner().reset();
                if (!cal) return;
                auto& pr = bayes_pruner();
                pr.t_draft_c16 = 6.2;
                pr.t_draft_c32 = 8.6;
                pr.t_draft_c64 = 9.5;
                // Linearly interpolate measured W2 curve across B=16..192!
                static const uint32_t knots[] = {16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192};
                for (int k = 0; k < 11; ++k) {
                    uint32_t b0 = knots[k], b1 = knots[k + 1];
                    double v0 = meas_tv[b0], v1 = meas_tv[b1];
                    for (uint32_t b = b0; b <= b1; ++b) {
                        pr.t_ver[b] = v0 + (v1 - v0) * (double)(b - b0) / (double)(b1 - b0);
                    }
                }
            };

            printf("  [Exp 2C: CLI c16/c32/c64 End-to-End A/B (N<=8K Fix + Calibrated R9 Priors)]\n");
            struct W2Cfg { const char* name; bool m8k; uint32_t fp8_min_b; int c64_ld; bool cal; };
            W2Cfg cfgs[] = {
                {"W1-ctrl",         false, 999999u, 2, false},
                {"W2(4sg>=65)",     true,  65u,     2, false},
                {"W2+CalPriors",    true,  65u,     2, true},
                {"W2+Cal+c64L3",    true,  65u,     3, true},
            };
            for (const auto& c : cfgs) {
                ds_cfg_.moe_nax16_8k_r9 = c.m8k;
                ds_cfg_.moe_split_thresh = 2;
                ds_cfg_.fp8_seg128_4sg_min_b = c.fp8_min_b;
                ds_cfg_.c64_max_draft = c.c64_ld;
                for (uint32_t NS : {16u, 32u, 64u}) {
                    if (c.c64_ld == 3 && NS != 64u) continue;
                    load_cal_priors(c.cal);
                    if (c.cal && c.c64_ld == 3) bayes_pruner().t_draft_c64 = 12.6;
                    dspark_stats().reset();
                    std::vector<int32_t> slots(NS), anchors(NS, 0), top_ks(NS, 1);
                    std::vector<const int32_t*> ptrs(NS);
                    std::vector<uint32_t> lens(NS);
                    std::vector<float> temps(NS, 0.0f), top_ps(NS, 1.0f);
                    std::vector<uint64_t> rngs(NS, 42ull);
                    for (uint32_t b = 0; b < NS; ++b) {
                        slots[b] = (int32_t)b; ptrs[b] = prompt_ids.data(); lens[b] = (uint32_t)prompt_ids.size();
                    }
                    double t_pf0 = now_s();
                    prefill_batch_cold(slots.data(), ptrs.data(), lens.data(), NS, true,
                                       temps.data(), top_ks.data(), top_ps.data(), rngs.data(), anchors.data());
                    double pf_ms = (now_s() - t_pf0) * 1000.0;
                    std::vector<std::vector<int32_t>> gens(NS);
                    for (uint32_t b = 0; b < NS; ++b) gens[b].push_back(anchors[b]);
                    dspark_stats().reset();
                    int cycs = (NS >= 32u) ? 16 : 20;
                    double t0 = now_s();
                    int total_new = 0;
                    std::vector<int32_t> em(NS * 8u), cnts(NS), new_anc(NS);
                    for (int cyc = 0; cyc < cycs; ++cyc) {
                        dspark_batch_step_adaptive(slots.data(), anchors.data(), temps.data(),
                                                   top_ks.data(), top_ps.data(), rngs.data(),
                                                   NS, em.data(), cnts.data(), new_anc.data());
                        for (uint32_t b = 0; b < NS; ++b) {
                            for (int j = 0; j < cnts[b]; ++j) gens[b].push_back(em[b * 8u + j]);
                            total_new += cnts[b];
                            anchors[b] = new_anc[b];
                        }
                    }
                    double dt = now_s() - t0;
                    int worst_diff = -1;
                    for (uint32_t b = 0; b < NS; ++b) {
                        int cn = std::min<int>((int)ref_gen.size(), (int)gens[b].size());
                        for (int i = 0; i < cn; ++i) if (ref_gen[i] != gens[b][i]) { worst_diff = i; break; }
                    }
                    const auto& st = dspark_stats();
                    printf("    [%-15s c%-2u] diff=%2d | pf=%6.1fms | %7.2f agg tok/s | emit=%.2f/s acc=%4.1f%% | dft=%5.2fms ver=%5.2fms\n",
                           c.name, NS, worst_diff, pf_ms, (double)total_new / dt,
                           (double)total_new / ((double)NS * cycs), st.accept_pct(),
                           st.draft_ms / cycs, st.verify_ms / cycs);
                    fflush(stdout);
                }
            }
        }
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
    MetalArena* slot_arenas_[MAX_SLOTS] = {};
    bool slot_allocated_[MAX_SLOTS] = {};
    size_t prefix_cache_bytes_ = 0;
    size_t kv_budget_bytes_ = 240ull << 30;
    uint32_t pending_pf_ds_n_[MAX_SLOTS] = {};
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t max_ctx_ = DEFAULT_MAX_CTX;
    ErnieWeights w_;
    KVCacheSlot kv_[MAX_SLOTS];
    DSparkCacheSlot ds_kv_[MAX_SLOTS];
    std::deque<std::shared_ptr<PrefixSnapshot>> prefix_cache_;
    std::vector<int32_t> pending_snap_tokens_[MAX_SLOTS];
    uint32_t pending_snap_len_[MAX_SLOTS] = {};
    bool pending_snap_ds_[MAX_SLOTS] = {};
    int32_t pending_snap_ftok_[MAX_SLOTS] = {};
    std::shared_ptr<PrefixSnapshot> pending_restore_snap_[MAX_SLOTS];
    uint32_t pending_restore_len_[MAX_SLOTS] = {};
    bool pending_restore_ds_[MAX_SLOTS] = {};
    uint32_t live_exact_len_[MAX_SLOTS] = {};
    int32_t live_exact_first_tok_[MAX_SLOTS] = {};
    std::vector<int32_t> history_[MAX_SLOTS];
    uint32_t prompt_len_[MAX_SLOTS] = {};
    int pld_cooldown_[MAX_SLOTS] = {};
    int pld_streak_[MAX_SLOTS] = {};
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
               *pso_argmax2_max_=nullptr, *pso_cands_zero_=nullptr, *pso_cands_s1_=nullptr, *pso_cands_s2_=nullptr,
               *pso_fp8_b1_r3_=nullptr, *pso_fp8_mb_r3_=nullptr, *pso_fp8_mb_hi_r3_=nullptr,
               *pso_bf16_mb_r3_=nullptr, *pso_bf16_mb_hi_r3_=nullptr,
               *pso_fp8_nax_r3_m16_=nullptr, *pso_fp8_nax_r3_m32_=nullptr,
               *pso_fp8_nax_r3_m64_=nullptr, *pso_fp8_nax_r3_m128_=nullptr,
               *pso_fp8_sk_m8_=nullptr, *pso_fp8_sk_m16_=nullptr, *pso_fp8_sk_m32_=nullptr,
               *pso_sk_reduce_bf16_=nullptr, *pso_router_bkt_r3_=nullptr,
               *pso_moe_ver_gu_r3_=nullptr, *pso_moe_ver_dn_r3_=nullptr,
               *pso_moe_bkt_r3_=nullptr, *pso_moe_nax_gu_bn32_=nullptr, *pso_moe_nax_dn_r3_=nullptr,
               *pso_mla_sdpa_mpp_r3_=nullptr, *pso_hca_sdpa_mpp_r3_=nullptr,
               *pso_mla_q_emb_m16_=nullptr, *pso_mla_unemb_m16_=nullptr,
               *pso_ds_sdpa_sh_=nullptr, *pso_hca_sdpa_sh_=nullptr, *pso_mla_sdpa_dir_r3_=nullptr,
               *pso_hca_sdpa_fast_=nullptr, *pso_ds_sdpa_fast_=nullptr, *pso_mla_sdpa_fast_=nullptr,
               *pso_moe_bkt32_r3_=nullptr, *pso_moe_gu_bm32_64_=nullptr, *pso_idx_score_v3_=nullptr,
               *pso_ds_mk_top2_s1_=nullptr, *pso_ds_mk_top2_s2_=nullptr, *pso_cands_s2_r3_=nullptr,
               *pso_hca_q_tree_=nullptr, *pso_hca_kv_tree_=nullptr, *pso_hca_sdpa_tree_=nullptr,
               *pso_mla_kv_tree_=nullptr, *pso_mla_idx_k_tree_=nullptr, *pso_mla_q_pe_tree_=nullptr, *pso_mla_sdpa_tree_=nullptr,
               *pso_moe_bkt128_r4_=nullptr, *pso_moe_up_seg128_r4_=nullptr, *pso_moe_dn_seg128_r4_=nullptr,
               *pso_fp8_seg128_r4_=nullptr, *pso_vha_nax_sig_r4_=nullptr,
               *pso_fp8_sk32_m8_r4_=nullptr, *pso_fp8_sk32_m16_r4_=nullptr, *pso_fp8_sk32_m32_r4_=nullptr,
               *pso_mla_sdpa_r5_=nullptr, *pso_hca_sdpa_r5_=nullptr, *pso_mhc_mix_r5_=nullptr, *pso_bf16_seg128_r5_=nullptr, *pso_idx_score_r5_=nullptr,
               *pso_fp8_seg128_r5_=nullptr, *pso_moe_up_seg64_r5_=nullptr, *pso_moe_dn_seg64_r5_=nullptr,
               *pso_router_bkt_split_r6_=nullptr, *pso_moe_nax16_db_gu_=nullptr, *pso_moe_nax16_db_dn_=nullptr,
               *pso_fp8_sk_m32_r7_=nullptr, *pso_fp8_sk_m64_r7_=nullptr, *pso_router_bkt_3way_r7_=nullptr, *pso_moe_bkt_3way_r7_=nullptr,
               *pso_moe_up_seg64_u_r7_=nullptr, *pso_moe_dn_seg64_u_r7_=nullptr,
               *pso_hca_comp_p2_r7_=nullptr, *pso_hca_comp_tail_r7_=nullptr,
               *pso_hca_kv_comp_rag_r8_=nullptr, *pso_hca_q_rag_r8_=nullptr, *pso_hca_sdpa_rag_r8_=nullptr,
               *pso_mla_kv_idx_rag_r8_=nullptr, *pso_mla_q_pe_rag_r8_=nullptr, *pso_mla_sdpa_rag_r8_=nullptr,
               *pso_ds_gather_tap_rag_r8_=nullptr, *pso_hca_kv_inj_rag_r8_=nullptr,
               *pso_ds_blk_kv_rag_r8_=nullptr, *pso_ds_q_rope_rag_r8_=nullptr, *pso_ds_sdpa_rag_r8_=nullptr,
               *pso_router_bkt_3way_r8_=nullptr, *pso_moe_bkt_3way_r8_=nullptr,
               *pso_moe_up_seg64_4sg_r8_=nullptr, *pso_moe_dn_seg64_4sg_r8_=nullptr,
               *pso_moe_bkt128_4sg_r8_=nullptr, *pso_moe_up_seg128_4sg_r8_=nullptr, *pso_moe_dn_seg128_4sg_r8_=nullptr,
               *pso_q8_lmhead_bm128_r9_=nullptr, *pso_bf16_lmhead_m128_r9_=nullptr,
               *pso_mla_sdpa_8sg128_r9_=nullptr, *pso_hca_sdpa_8sg128_r9_=nullptr,
               *pso_mhc_head_gather_r9_=nullptr,
               *pso_hca_sdpa_exact4_rag_r9_=nullptr, *pso_mla_sdpa_exact4_rag_r9_=nullptr,
               *pso_moe_nax16_8k_r9_gu_=nullptr, *pso_moe_nax16_8k_r9_dn_=nullptr,
               *pso_fp8_seg128_4sg_r9_=nullptr;

    // Scratch buffers (sized for MAX_CHUNK)
    Slice s_token_ids_, s_hc_a_, s_hc_b_, s_mhc_mix_, s_mhc_ir_, s_mhc_post_, s_mhc_comb_;
    Slice s_norm_x_, s_branch_out_;
    Slice s_qr_, s_q_, s_kv_tmp_, s_comp_kv_tmp_, s_comp_gate_tmp_, s_attn_out_, s_vha_out_, s_wo_a_out_, s_o_gate_;
    Slice s_mla_q_abs_, s_mla_q_pe_, s_mla_o_abs_, s_mla_idx_k_tmp_, s_mla_idx_q_, s_mla_idx_w_, s_mla_idx_scores_, s_mla_sel_idx_;
    Slice s_dense_mid_, s_dense_up_, s_router_scores_, s_router_s0_, s_router_s1_;
    Slice s_exp_ids_, s_exp_w_, s_latent_, s_moe_x_gath_, s_moe_mid_, s_moe_exp_out_, s_moe_comb_, s_shared_mid_, s_shared_up_, s_shared_out_;
    Slice s_moe_offsets_, s_moe_sorted_, s_moe_tiles_, s_moe_indirect_, s_moe_indirect_dn_, s_moe_ind_hi_gu_, s_moe_ind_hi_dn_, s_moe_ind_b2_gu_, s_moe_ind_b2_dn_;
    Slice s_splitk_part_[4];
    uint32_t sk_slot_ = 0u;
    Slice s_head_f32_, s_head_bf16_, s_head_row_idx_, s_logits_, s_am_val_, s_am_idx_, s_am_val2_, s_am_idx2_, s_am_l_, s_out_tok_;
    Slice s_tap_h_, s_ds_ctx_, s_ds_blk_kv_, s_ds_chain_, s_ds_step_logits_;
    Slice s_ds_q_conf_, s_ds_step_max_, s_ds_u_rand_;
    Slice s_moe_inv_sorted_;
    Slice s_rag_hca_desc_, s_rag_mla_desc_, s_rag_ds_desc_, s_rag_inj_desc_;

    struct HcaRagDescHost { uint64_t local_kv, pooled_kv, comp_kv, comp_gate; uint32_t row_off, row_len, start_pos, local_mask; };
    struct MlaRagDescHost { uint64_t kv_cache, kpe_cache, idx_k_cache; uint32_t row_off, row_len, start_pos, sparse_len; };
    struct DsInjDescHost  { uint64_t src_tap, ctx_kv0, ctx_kv1, ctx_kv2; uint32_t row_off, row_len, ctx_off, pad; };
    struct DsAttnDescHost { uint64_t ctx_kv; uint32_t row_off, ctx_len; };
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

        // Zero-RSS Pool A aliased scratch across disjoint HCA / MLA / Dense / LatentMoE phases!
        auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
        size_t sz_qr = align256(B * 1024 * 2);
        size_t sz_kv = align256(B * 576 * 2);
        size_t sz_og = align256(B * 16384 * 2);
        size_t sz_ao = align256(B * 32768 * 2);
        size_t sz_vo = align256(B * 32768 * 2);
        size_t sz_q  = align256(B * 32768 * 2);
        size_t sz_ck = align256(B * 512 * sizeof(float));
        size_t sz_cg = align256(B * 512 * sizeof(float));
        size_t sz_wo = align256(B * 8192 * 2);
        size_t hca_bytes = sz_qr + sz_kv + sz_og + sz_ao + sz_vo + sz_q + sz_ck + sz_cg + sz_wo;

        size_t sz_mq = align256(B * 64 * 512 * 2);
        size_t sz_mp = align256(B * 64 * 64 * 2);
        size_t sz_ik = align256(B * 128 * 2);
        size_t sz_iq = align256(B * 64 * 128 * 2);
        size_t sz_iw = align256(B * 64 * 2);
        size_t sz_is = align256(std::max<size_t>(IDX_SCORES_CAP_FLOATS * sizeof(float), B * 64 * 512 * 2));
        size_t sz_si = align256(B * (ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) * sizeof(int32_t));
        // Note: MLA s_mla_o_abs_ aliases s_mla_idx_scores_ (strictly disjoint: idx_scores dies at topk before SDPA!)
        // and MLA s_attn_out_ (B*16384*2) & s_vha_out_ (B*16384*2) live inside HCA's sz_ao+sz_vo!
        size_t mla_bytes = sz_qr + sz_kv + sz_og + sz_ao + sz_vo + sz_q + sz_mq + sz_mp + sz_ik + sz_iq + sz_iw + sz_is + sz_si;

        size_t sz_dm = align256(B * ErnieConfig::DENSE_I * 2);
        size_t dense_bytes = sz_dm * 2;

        size_t sz_rs = align256(B * 512 * sizeof(float));
        size_t sz_ei = align256(B * 10 * sizeof(uint32_t));
        size_t sz_ew = align256(B * 10 * sizeof(float));
        size_t sz_la = align256(B * 2048 * 2);
        size_t sz_mm = align256(B * 10 * 2048 * 2);
        size_t sz_sh = align256(B * 2048 * 2);
        size_t sz_so = align256(B * 4096 * 2);
        size_t sz_of = align256(513 * sizeof(uint32_t));
        size_t sz_sr = align256(B * 10 * sizeof(uint32_t));
        size_t sz_tl = align256((512 + B * 10) * 2 * sizeof(uint32_t));
        size_t moe_bytes = sz_rs * 3 + sz_ei + sz_ew + sz_la * 2 + sz_mm * 2 + sz_sh * 2 + sz_so + sz_of + sz_sr + sz_tl + 1024;

        size_t pool_sz = std::max({hca_bytes, mla_bytes, dense_bytes, moe_bytes});
        Slice pool = a.alloc(pool_sz);
        auto carve = [&](size_t& cur, size_t bytes) -> Slice {
            Slice s;
            s.buf = pool.buf;
            s.offset = pool.offset + cur;
            s.size = bytes;
            s.gpu_addr = pool.gpu_addr + cur;
            s.cpu_ptr = (uint8_t*)pool.cpu_ptr + cur;
            cur += align256(bytes);
            return s;
        };

        // Shared HCA/MLA prefix (qr, kv_tmp, o_gate, attn_out, vha_out)
        size_t off_h = 0;
        s_qr_            = carve(off_h, B * 1024 * 2);
        s_kv_tmp_        = carve(off_h, B * 576 * 2);
        s_o_gate_        = carve(off_h, B * 16384 * 2);
        s_attn_out_      = carve(off_h, B * 32768 * 2);
        s_vha_out_       = carve(off_h, B * 32768 * 2);
        s_q_             = carve(off_h, B * 32768 * 2);
        size_t off_m = off_h;
        // HCA-only tail
        s_comp_kv_tmp_   = carve(off_h, B * 512 * sizeof(float));
        s_comp_gate_tmp_ = carve(off_h, B * 512 * sizeof(float));
        s_wo_a_out_      = carve(off_h, B * 8192 * 2);
        // MLA-only tail (s_mla_o_abs_ aliases s_mla_idx_scores_ safely!)
        s_mla_q_abs_     = carve(off_m, B * 64 * 512 * 2);
        s_mla_q_pe_      = carve(off_m, B * 64 * 64 * 2);
        s_mla_idx_k_tmp_ = carve(off_m, B * 128 * 2);
        s_mla_idx_q_     = carve(off_m, B * 64 * 128 * 2);
        s_mla_idx_w_     = carve(off_m, B * 64 * 2);
        s_mla_idx_scores_= carve(off_m, sz_is);
        s_mla_o_abs_     = s_mla_idx_scores_;
        s_mla_o_abs_.size = B * 64 * 512 * 2;
        s_mla_sel_idx_   = carve(off_m, B * (ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) * sizeof(int32_t));
        // Dense MLP view
        size_t off_d = 0;
        s_dense_mid_     = carve(off_d, B * ErnieConfig::DENSE_I * 2);
        s_dense_up_      = carve(off_d, B * ErnieConfig::DENSE_I * 2);
        // LatentMoE view (ZERO s_moe_x_gath_ thanks to Direct-Gather BM=128!)
        size_t off_e = 0;
        s_router_scores_ = carve(off_e, B * 512 * sizeof(float));
        s_router_s0_     = carve(off_e, B * 512 * sizeof(float));
        s_router_s1_     = carve(off_e, B * 512 * sizeof(float));
        s_exp_ids_       = carve(off_e, B * 10 * sizeof(uint32_t));
        s_exp_w_         = carve(off_e, B * 10 * sizeof(float));
        s_latent_        = carve(off_e, B * 2048 * 2);
        s_moe_mid_       = carve(off_e, B * 10 * 2048 * 2);
        s_moe_exp_out_   = carve(off_e, B * 10 * 2048 * 2);
        s_moe_comb_      = carve(off_e, B * 2048 * 2);
        s_shared_mid_    = carve(off_e, B * 2048 * 2);
        s_shared_up_     = carve(off_e, B * 2048 * 2);
        s_shared_out_    = carve(off_e, B * 4096 * 2);
        s_moe_offsets_   = carve(off_e, 513 * sizeof(uint32_t));
        s_moe_sorted_    = carve(off_e, B * 10 * sizeof(uint32_t));
        s_moe_tiles_     = carve(off_e, (512 + B * 10) * 2 * sizeof(uint32_t));
        s_moe_indirect_  = carve(off_e, 16);
        s_moe_indirect_dn_ = carve(off_e, 16);
        s_moe_ind_hi_gu_ = carve(off_e, 16);
        s_moe_ind_hi_dn_ = carve(off_e, 16);
        s_moe_ind_b2_gu_ = carve(off_e, 16);
        s_moe_ind_b2_dn_ = carve(off_e, 16);
        s_moe_x_gath_    = s_moe_exp_out_; // unused by R4 direct-gather
        s_moe_inv_sorted_ = s_router_s0_;  // strictly disjoint: s_router_s0_ dies after router_sig_add!

        for (int i = 0; i < 4; ++i) s_splitk_part_[i] = a.alloc(4ull * 192ull * 8192ull * sizeof(float)); // 24 MiB (>= 6*64*8192*4 = 12 MiB!)
        s_head_f32_     = a.alloc((size_t)MAX_VER_B * 4096 * sizeof(float));
        s_head_bf16_    = a.alloc((size_t)((MAX_VER_B + 127u) & ~127u) * 4096 * 2);
        s_head_row_idx_ = a.alloc((size_t)MAX_SLOTS * sizeof(uint32_t));
        s_logits_       = a.alloc((size_t)MAX_VER_B * ErnieConfig::VOCAB_SIZE * sizeof(float));
        s_am_val_       = a.alloc((size_t)MAX_VER_B * 256 * sizeof(float));
        s_am_idx_       = a.alloc((size_t)MAX_VER_B * 256 * sizeof(int32_t));
        s_am_val2_      = a.alloc((size_t)MAX_VER_B * 256 * sizeof(float));
        s_am_idx2_      = a.alloc((size_t)MAX_VER_B * 256 * sizeof(int32_t));
        s_am_l_         = a.alloc((size_t)MAX_VER_B * 256 * sizeof(float));
        s_out_tok_      = a.alloc((size_t)MAX_VER_B * sizeof(int32_t));
        s_tap_h_        = a.alloc(B * 3ull * ErnieConfig::H * 2ull);
        s_ds_ctx_       = a.alloc(B * ErnieConfig::H * 2ull);
        s_ds_blk_kv_    = a.alloc((size_t)MAX_VER_B * 512 * 2ull);
        s_ds_chain_     = a.alloc((size_t)MAX_SLOTS * 8ull * sizeof(int32_t));
        s_ds_step_logits_ = a.alloc((size_t)MAX_SLOTS * ErnieConfig::VOCAB_SIZE * sizeof(float));
        s_ds_q_conf_      = a.alloc((size_t)MAX_SLOTS * 8ull * sizeof(float));
        s_ds_step_max_    = a.alloc(256ull * sizeof(float));
        s_ds_u_rand_      = a.alloc((size_t)MAX_SLOTS * 8ull * sizeof(float));
        s_cand_cnt_       = a.alloc(96ull * sizeof(uint32_t));
        s_cand_id_        = a.alloc(96ull * 8192ull * sizeof(int32_t));
        s_cand_val_       = a.alloc(96ull * 8192ull * sizeof(float));
        s_draft_dist_cnt_   = a.alloc((size_t)MAX_SLOTS * 8ull * sizeof(int32_t));
        s_draft_dist_ids_   = a.alloc((size_t)MAX_SLOTS * 8ull * 64ull * sizeof(int32_t));
        s_draft_dist_probs_ = a.alloc((size_t)MAX_SLOTS * 8ull * 64ull * sizeof(float));
        s_tgt_dist_cnt_     = a.alloc((size_t)MAX_VER_B * sizeof(int32_t));
        s_tgt_dist_ids_     = a.alloc((size_t)MAX_VER_B * 64ull * sizeof(int32_t));
        s_tgt_dist_probs_   = a.alloc((size_t)MAX_VER_B * 64ull * sizeof(float));
        s_rag_hca_desc_     = a.alloc((size_t)ErnieConfig::NUM_LAYERS * MAX_SLOTS * sizeof(HcaRagDescHost));
        s_rag_mla_desc_     = a.alloc((size_t)ErnieConfig::NUM_LAYERS * MAX_SLOTS * sizeof(MlaRagDescHost));
        s_rag_ds_desc_      = a.alloc((size_t)ErnieConfig::MTP_LAYERS * MAX_SLOTS * sizeof(DsAttnDescHost));
        s_rag_inj_desc_     = a.alloc((size_t)MAX_SLOTS * sizeof(DsInjDescHost));
    }

    void encode_copy_ring_rows(const Slice& src, uint32_t src_mask,
                               const Slice& dst, uint32_t dst_mask,
                               uint32_t first_pos, uint32_t count, size_t row_bytes) {
        uint32_t cur = first_pos;
        uint32_t rem = count;
        while (rem > 0u) {
            uint32_t si = cur & src_mask;
            uint32_t di = cur & dst_mask;
            uint32_t s_avail = (src_mask + 1u) - si;
            uint32_t d_avail = (dst_mask + 1u) - di;
            uint32_t take = std::min({rem, s_avail, d_avail});
            mm_enc_copy_buf(ctx_, src.buf, src.offset + (size_t)si * row_bytes,
                            dst.buf, dst.offset + (size_t)di * row_bytes,
                            (size_t)take * row_bytes);
            cur += take;
            rem -= take;
        }
    }

    void save_prefix_snapshot(int slot, const std::vector<int32_t>& prompt_ids, uint32_t snap_len,
                              bool with_dspark, int32_t greedy_ftok = -1, bool async_chain = false) {
        if (snap_len < 128u) return;
        const auto& kvs = kv_[slot];
        uint32_t ring = kvs.local_ring;
        uint32_t max_wins = (snap_len / ErnieConfig::COMPRESS_RATIO) + 2u;
        bool save_ds = with_dspark && w_.dspark.loaded;

        auto align_a = [](size_t b) -> size_t { return KVCacheSlot::align_arena(b); };
        size_t per_hca = align_a((size_t)ring * 512u * 2u)
                       + align_a((size_t)max_wins * 512u * 2u)
                       + 2ull * align_a(128ull * 512u * sizeof(float));
        size_t per_mla = align_a((size_t)snap_len * 512u * 2u)
                       + align_a((size_t)snap_len * 64u * 2u)
                       + align_a((size_t)snap_len * 128u * 2u);
        size_t n_hca = 0, n_mla = 0;
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (ErnieConfig::is_mla_layer(l)) ++n_mla; else ++n_hca;
        }
        size_t snap_est = n_hca * per_hca + n_mla * per_mla;
        if (save_ds) snap_est += (size_t)ErnieConfig::MTP_LAYERS * align_a((size_t)DSparkCacheSlot::DS_CTX_RING * 512u * 2u);
        if (snap_est > MAX_PREFIX_BYTES) return;

        // Evict LRU snapshots to stay inside MAX_PREFIX_ENTRIES, MAX_PREFIX_BYTES, and kv_budget_bytes_
        bool evicted = false;
        while (!prefix_cache_.empty() &&
               (prefix_cache_.size() >= MAX_PREFIX_ENTRIES ||
                prefix_cache_bytes_ + snap_est > MAX_PREFIX_BYTES ||
                total_kv_bytes() + snap_est > kv_budget_bytes_)) {
            prefix_cache_bytes_ -= prefix_cache_.front()->bytes;
            prefix_cache_.pop_front();
            evicted = true;
        }
        if (total_kv_bytes() + snap_est > kv_budget_bytes_) {
            if (evicted) mm_residency_commit(ctx_);
            return;
        }

        auto snap = std::make_shared<PrefixSnapshot>();
        size_t slab_bytes = std::min<size_t>(snap_est, (size_t)(4ull << 30));
        snap->arena = std::make_unique<MetalArena>(ctx_, slab_bytes, snap_est, false, false);
        snap->cap = snap_len;
        snap->local_ring = ring;
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (!ErnieConfig::is_mla_layer(l)) {
                snap->hca_local[l]     = snap->arena->alloc((size_t)ring * 512u * 2u);
                snap->hca_pooled[l]    = snap->arena->alloc((size_t)max_wins * 512u * 2u);
                snap->hca_comp_kv[l]   = snap->arena->alloc(128ull * 512u * sizeof(float));
                snap->hca_comp_gate[l] = snap->arena->alloc(128ull * 512u * sizeof(float));
            } else {
                snap->mla_kv[l]    = snap->arena->alloc((size_t)snap_len * 512u * 2u);
                snap->mla_kpe[l]   = snap->arena->alloc((size_t)snap_len * 64u * 2u);
                snap->mla_idx_k[l] = snap->arena->alloc((size_t)snap_len * 128u * 2u);
            }
        }
        if (save_ds) {
            for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                snap->ds_ctx_kv[ml] = snap->arena->alloc((size_t)DSparkCacheSlot::DS_CTX_RING * 512u * 2u);
            }
        }
        snap->bytes = snap->arena->total_allocated_bytes();
        mm_residency_commit(ctx_);

        snap->len = snap_len;
        snap->has_ds = save_ds;
        snap->greedy_first_tok = greedy_ftok;
        snap->tokens.assign(prompt_ids.begin(), prompt_ids.begin() + snap_len);
        uint32_t n_wins = snap_len / ErnieConfig::COMPRESS_RATIO;
        uint32_t win_base = n_wins * ErnieConfig::COMPRESS_RATIO;
        uint32_t comp_rem = snap_len - win_base; // 0..127 (single contiguous range in COMP_RING=256!)
        uint32_t comp_ring_off = win_base & (KVCacheSlot::COMP_RING - 1u); // always 0 or 128!
        uint32_t loc_cnt = std::min<uint32_t>(snap_len, ring);
        uint32_t loc_first = snap_len - loc_cnt;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (!ErnieConfig::is_mla_layer(l)) {
                encode_copy_ring_rows(kvs.hca[l].local_kv, kvs.local_mask,
                                      snap->hca_local[l], ring - 1u,
                                      loc_first, loc_cnt, 512u * 2u);
                size_t pb = (size_t)n_wins * 512u * 2u;
                if (pb) mm_enc_copy_buf(ctx_, kvs.hca[l].pooled_kv.buf, kvs.hca[l].pooled_kv.offset,
                                        snap->hca_pooled[l].buf, snap->hca_pooled[l].offset, pb);
                if (comp_rem > 0u) {
                    size_t co = (size_t)comp_ring_off * 512u * sizeof(float);
                    size_t cb = (size_t)comp_rem * 512u * sizeof(float);
                    mm_enc_copy_buf(ctx_, kvs.hca[l].comp_kv.buf, kvs.hca[l].comp_kv.offset + co,
                                    snap->hca_comp_kv[l].buf, snap->hca_comp_kv[l].offset, cb);
                    mm_enc_copy_buf(ctx_, kvs.hca[l].comp_gate.buf, kvs.hca[l].comp_gate.offset + co,
                                    snap->hca_comp_gate[l].buf, snap->hca_comp_gate[l].offset, cb);
                }
            } else {
                mm_enc_copy_buf(ctx_, kvs.mla[l].kv.buf, kvs.mla[l].kv.offset,
                                snap->mla_kv[l].buf, snap->mla_kv[l].offset, (size_t)snap_len * 512u * 2u);
                mm_enc_copy_buf(ctx_, kvs.mla[l].kpe.buf, kvs.mla[l].kpe.offset,
                                snap->mla_kpe[l].buf, snap->mla_kpe[l].offset, (size_t)snap_len * 64u * 2u);
                mm_enc_copy_buf(ctx_, kvs.mla[l].idx_k.buf, kvs.mla[l].idx_k.offset,
                                snap->mla_idx_k[l].buf, snap->mla_idx_k[l].offset, (size_t)snap_len * 128u * 2u);
            }
        }
        if (snap->has_ds) {
            uint32_t ds_cnt = std::min<uint32_t>(snap_len, DSparkCacheSlot::DS_CTX_RING);
            uint32_t ds_first = snap_len - ds_cnt;
            for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                encode_copy_ring_rows(ds_kv_[slot].ctx_kv[ml], DSparkCacheSlot::DS_CTX_MASK,
                                      snap->ds_ctx_kv[ml], DSparkCacheSlot::DS_CTX_MASK,
                                      ds_first, ds_cnt, 512u * 2u);
            }
        }
        mm_enc_end(ctx_);
        if (async_chain) {
            uint64_t t = mm_cmd_submit_event(ctx_);
            mm_cmd_queue_wait_event(ctx_, t);
        } else {
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }

        prefix_cache_bytes_ += snap->bytes;
        prefix_cache_.push_back(std::move(snap));
    }

    void restore_prefix_snapshot(int slot, const PrefixSnapshot& snap, uint32_t cached_len,
                                 bool with_dspark, bool async_chain = false) {
        uint32_t n_wins = cached_len / ErnieConfig::COMPRESS_RATIO;
        uint32_t win_base = n_wins * ErnieConfig::COMPRESS_RATIO;
        uint32_t comp_rem = cached_len - win_base; // 0 if 128-aligned, 1..127 if exact token-boundary hit!
        uint32_t comp_ring_off = win_base & (KVCacheSlot::COMP_RING - 1u);
        uint32_t loc_start = (cached_len > ErnieConfig::WINDOW_SIZE) ? (cached_len - ErnieConfig::WINDOW_SIZE) : 0u;
        uint32_t loc_cnt = cached_len - loc_start;
        auto& kvs = kv_[slot];

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (!ErnieConfig::is_mla_layer(l)) {
                encode_copy_ring_rows(snap.hca_local[l], snap.local_ring - 1u,
                                      kvs.hca[l].local_kv, kvs.local_mask,
                                      loc_start, loc_cnt, 512u * 2u);
                size_t pb = (size_t)n_wins * 512u * 2u;
                if (pb) mm_enc_copy_buf(ctx_, snap.hca_pooled[l].buf, snap.hca_pooled[l].offset,
                                        kvs.hca[l].pooled_kv.buf, kvs.hca[l].pooled_kv.offset, pb);
                if (comp_rem > 0u) {
                    size_t co = (size_t)comp_ring_off * 512u * sizeof(float);
                    size_t cb = (size_t)comp_rem * 512u * sizeof(float);
                    mm_enc_copy_buf(ctx_, snap.hca_comp_kv[l].buf, snap.hca_comp_kv[l].offset,
                                    kvs.hca[l].comp_kv.buf, kvs.hca[l].comp_kv.offset + co, cb);
                    mm_enc_copy_buf(ctx_, snap.hca_comp_gate[l].buf, snap.hca_comp_gate[l].offset,
                                    kvs.hca[l].comp_gate.buf, kvs.hca[l].comp_gate.offset + co, cb);
                }
            } else {
                mm_enc_copy_buf(ctx_, snap.mla_kv[l].buf, snap.mla_kv[l].offset,
                                kvs.mla[l].kv.buf, kvs.mla[l].kv.offset, (size_t)cached_len * 512u * 2u);
                mm_enc_copy_buf(ctx_, snap.mla_kpe[l].buf, snap.mla_kpe[l].offset,
                                kvs.mla[l].kpe.buf, kvs.mla[l].kpe.offset, (size_t)cached_len * 64u * 2u);
                mm_enc_copy_buf(ctx_, snap.mla_idx_k[l].buf, snap.mla_idx_k[l].offset,
                                kvs.mla[l].idx_k.buf, kvs.mla[l].idx_k.offset, (size_t)cached_len * 128u * 2u);
            }
        }
        if (with_dspark && w_.dspark.loaded) {
            if (snap.has_ds && snap.len <= cached_len + (DSparkCacheSlot::DS_CTX_RING - ErnieConfig::WINDOW_SIZE)) {
                uint32_t ds_start = (cached_len > ErnieConfig::WINDOW_SIZE) ? (cached_len - ErnieConfig::WINDOW_SIZE) : 0u;
                uint32_t ds_cnt = cached_len - ds_start;
                for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                    encode_copy_ring_rows(snap.ds_ctx_kv[ml], DSparkCacheSlot::DS_CTX_MASK,
                                          ds_kv_[slot].ctx_kv[ml], DSparkCacheSlot::DS_CTX_MASK,
                                          ds_start, ds_cnt, 512u * 2u);
                }
            }
            ds_kv_[slot].ctx_len = cached_len;
            ds_kv_[slot].pending_n = 0;
        }
        mm_enc_end(ctx_);
        if (async_chain) {
            uint64_t t = mm_cmd_submit_event(ctx_);
            mm_cmd_queue_wait_event(ctx_, t);
        } else {
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        kvs.seq_len = cached_len;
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
                MMPipeline* pso = (n_lg <= 4u) ? pso_bf16_mb_r3_ : pso_bf16_mb_hi_r3_;
                bind_and_dispatch(pso,
                                  {s_head_f32_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                   w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 7u) >> 3, 1, 1, 128);
            } else {
                // B=9..32: cast exact bf16-valued s_head_f32_ -> s_head_bf16_, then 1-read NAX LM Head + MultiMax!
                struct { uint32_t n; } cp{n_lg * ErnieConfig::H};
                bind_and_dispatch(pso_f32_to_bf16_, {s_head_f32_.gpu_addr, s_head_bf16_.gpu_addr},
                                  &cp, sizeof(cp), (cp.n + 1023u) / 1024u, 1, 1, 256);
                mm_enc_barrier(ctx_);
                struct { int32_t M, N, K; uint32_t flags; } lp{(int32_t)n_lg, ErnieConfig::VOCAB_SIZE, ErnieConfig::H, 4u};
                if (ds_cfg_.bf16_lmhead_m128_r9 && n_lg > 32u && pso_bf16_lmhead_m128_r9_) {
                    bind_and_dispatch(pso_bf16_lmhead_m128_r9_,
                                      {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                       w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                      &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 31u) >> 5, (n_lg + 127u) >> 7, 1, 128);
                } else {
                    MMPipeline* pso = (n_lg <= 16u) ? pso_bf16_nax_m16_ : ((n_lg <= 32u) ? pso_bf16_nax_m32_ : pso_bf16_nax_m64_);
                    uint32_t bm = (n_lg <= 16u) ? 16u : ((n_lg <= 32u) ? 32u : 64u);
                    bind_and_dispatch(pso,
                                      {s_head_bf16_.gpu_addr, w_.lm_head.gpu_addr, s_logits_.gpu_addr,
                                       w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                      &lp, sizeof(lp), (ErnieConfig::VOCAB_SIZE + 63u) >> 6, (n_lg + bm - 1u) / bm, 1, 128);
                }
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
        bind_and_dispatch(pso_cands_zero_, {s_cand_cnt_.gpu_addr}, &sp, sizeof(sp), 1, 1, 1, 64);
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

    void encode_gpu_filter_sample_r3(uint64_t logits_addr, uint64_t row_max_addr, uint32_t B_rows,
                                     uint32_t out_row_off, uint32_t out_row_stride, float temp, int top_k, float top_p,
                                     uint32_t do_sample_mode, uint32_t step, uint32_t chain_stride,
                                     uint64_t u_rand_addr, uint64_t dist_cnt_addr,
                                     uint64_t dist_ids_addr, uint64_t dist_probs_addr,
                                     uint64_t tok_chain_addr, uint64_t q_conf_addr) {
        struct {
            uint32_t B_rows, V, out_row_off, top_k;
            float temp, top_p;
            uint32_t do_sample, step, chain_stride, out_row_stride;
        } sp{
            B_rows, ErnieConfig::VOCAB_SIZE, out_row_off, (uint32_t)std::max(0, top_k),
            temp, top_p, do_sample_mode, step, chain_stride, out_row_stride
        };
        bind_and_dispatch(pso_cands_zero_, {s_cand_cnt_.gpu_addr}, &sp, sizeof(sp), 1, 1, 1, 64);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_cands_s1_,
                          {logits_addr, row_max_addr, s_cand_cnt_.gpu_addr, s_cand_id_.gpu_addr, s_cand_val_.gpu_addr},
                          &sp, sizeof(sp), 128, B_rows, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_cands_s2_r3_,
                          {s_cand_cnt_.gpu_addr, s_cand_id_.gpu_addr, s_cand_val_.gpu_addr, row_max_addr,
                           u_rand_addr, dist_cnt_addr, dist_ids_addr, dist_probs_addr, tok_chain_addr, q_conf_addr},
                          &sp, sizeof(sp), B_rows, 1, 1, 256);
        mm_enc_barrier(ctx_);
    }

    // Compact winning Branch 1 KV & pending_tap rows [old_seq + br1_off .. +n_b1-1] -> [old_seq + 1 .. +n_b1] (<0.015 ms!)
    void commit_tree_branch1_state(int slot, uint32_t old_seq, uint32_t br1_off, uint32_t n_b1) {
        auto& kvs = kv_[slot];
        auto& dss = ds_kv_[slot];
        uint32_t lm = kvs.local_mask;
        for (int l = 0; l < ErnieConfig::NUM_LAYERS; ++l) {
            if (!ErnieConfig::is_mla_layer(l)) {
                auto& hc = kvs.hca[l];
                constexpr size_t rb = 512u * 2u;
                for (uint32_t k = 0; k < n_b1; ++k) {
                    uint32_t sp = (old_seq + br1_off + k) & lm;
                    uint32_t dp = (old_seq + 1u + k) & lm;
                    std::memcpy((uint8_t*)hc.local_kv.cpu_ptr + (size_t)dp * rb,
                                (uint8_t*)hc.local_kv.cpu_ptr + (size_t)sp * rb, rb);
                }
                constexpr size_t cb = 512u * sizeof(float);
                for (uint32_t k = 0; k < n_b1; ++k) {
                    uint32_t src_p = (old_seq + br1_off + k) & (KVCacheSlot::COMP_RING - 1u);
                    uint32_t dst_p = (old_seq + 1u + k) & (KVCacheSlot::COMP_RING - 1u);
                    std::memcpy((uint8_t*)hc.comp_kv.cpu_ptr + (size_t)dst_p * cb,
                                (uint8_t*)hc.comp_kv.cpu_ptr + (size_t)src_p * cb, cb);
                    std::memcpy((uint8_t*)hc.comp_gate.cpu_ptr + (size_t)dst_p * cb,
                                (uint8_t*)hc.comp_gate.cpu_ptr + (size_t)src_p * cb, cb);
                }
            } else {
                auto& mc = kvs.mla[l];
                std::memmove((uint8_t*)mc.kv.cpu_ptr + (size_t)(old_seq + 1u) * 512u * 2u,
                             (uint8_t*)mc.kv.cpu_ptr + (size_t)(old_seq + br1_off) * 512u * 2u,
                             (size_t)n_b1 * 512u * 2u);
                std::memmove((uint8_t*)mc.kpe.cpu_ptr + (size_t)(old_seq + 1u) * 64u * 2u,
                             (uint8_t*)mc.kpe.cpu_ptr + (size_t)(old_seq + br1_off) * 64u * 2u,
                             (size_t)n_b1 * 64u * 2u);
                std::memmove((uint8_t*)mc.idx_k.cpu_ptr + (size_t)(old_seq + 1u) * 128u * 2u,
                             (uint8_t*)mc.idx_k.cpu_ptr + (size_t)(old_seq + br1_off) * 128u * 2u,
                             (size_t)n_b1 * 128u * 2u);
            }
        }
        constexpr size_t tap_rb = 3ull * ErnieConfig::H * 2ull;
        std::memmove((uint8_t*)dss.pending_tap.cpu_ptr + tap_rb,
                     (uint8_t*)dss.pending_tap.cpu_ptr + (size_t)br1_off * tap_rb,
                     (size_t)n_b1 * tap_rb);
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
            bind_and_dispatch(pso_fp8_b1_r3_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 7u) >> 3, 1, 1, 64);
        } else if (B <= 4u) {
            bind_and_dispatch(pso_fp8_mb_r3_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 7u) >> 3, 1, 1, 128);
        } else if (B <= 32u && (fl.K % 64u) == 0u) {
            uint64_t nk = (uint64_t)fl.N * fl.K;
            if (B <= 8u && (B == 5u || nk < (32ull << 20))) {
                // Keep B=5 & <=16 MB projections barrier-free; let wq_b use m16 NAX (-1.17ms) & wo_a/wo_b use Split-K!
                bind_and_dispatch(pso_fp8_mb_hi_r3_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                                  &p, sizeof(p), (fl.N + 7u) >> 3, 1, 1, 128);
            } else if (fl.N >= ds_cfg_.sk_min_n && fl.N <= 8192u && fl.K >= 2048u) {
                // Split-K FP8 NAX (saturates all 80 M5 Ultra cores!)
                uint32_t sk = (fl.K >= 4096u) ? 6u : 4u;
                uint64_t part_addr = s_splitk_part_[sk_slot_ & 3u].gpu_addr;
                sk_slot_++;
                struct { uint32_t B, N, K, n_kb, groups, sk, flags; } sp{B, fl.N, fl.K, fl.n_kb(), groups, sk, flags};
                MMPipeline* pso = (B <= 8u) ? pso_fp8_sk_m8_ : ((B <= 16u) ? pso_fp8_sk_m16_ : pso_fp8_sk_m32_);
                bind_and_dispatch(pso, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, part_addr},
                                  &sp, sizeof(sp), (fl.N + 63u) >> 6, sk, 1, 128);
                mm_enc_barrier(ctx_);
                struct { uint32_t total, sk, flags; } rp{B * fl.N, sk, flags};
                bind_and_dispatch(pso_sk_reduce_bf16_, {part_addr, aux, y_addr},
                                  &rp, sizeof(rp), ((rp.total >> 2) + 255u) >> 8, 1, 1, 256);
            } else if (B <= 8u && fl.N <= 8192u && fl.K <= 1024u) {
                bind_and_dispatch(pso_fp8_mb_hi_r3_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                                  &p, sizeof(p), (fl.N + 7u) >> 3, 1, 1, 128);
            } else {
                MMPipeline* pso = (B <= 16u) ? pso_fp8_nax_r3_m16_ : pso_fp8_nax_r3_m32_;
                uint32_t bm = (B <= 16u) ? 16u : 32u;
                bind_and_dispatch(pso, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                                  &p, sizeof(p), (fl.N + 63u) >> 6, (B + bm - 1u) / bm, 1, 128);
            }
        } else if (B <= 192u && B >= ds_cfg_.fp8_seg128_4sg_min_b && (fl.K & 127u) == 0u &&
                   fl.N >= 2048u && fl.N <= 8192u && pso_fp8_seg128_4sg_r9_ &&
                   ((fl.N <= 4096u && fl.K <= 4096u) || B <= 96u || B >= 129u)) {
            // R9 Two-Band 8.5KB 3-TG/core 4-SG BM=128 BN=32 FP8 NAX:
            //   - Always wins for MoE/dense N<=4096, K<=4096 at B=65..192 (-1.8 to -4.7ms!)
            //   - Wins for wo_a/wo_b (N=8192 or K=8192) on partial Split-K bands B=65..96 (-3.7ms) & B=129..192 (-7.2ms!)
            //   - Lets sk_m64_r7 keep its 2-full-tile sweet spot on wo_a/wo_b at B=97..128!
            bind_and_dispatch(pso_fp8_seg128_4sg_r9_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 31u) >> 5, (B + 127u) >> 7, 1, 128);
        } else if (B <= 192u && ds_cfg_.use_sk64 && (fl.K % 64u) == 0u &&
                   fl.N >= ds_cfg_.sk_min_n && fl.N <= 8192u && fl.K >= 2048u) {
            // R7/R8 Single-Weight-Read 3D BM=64 Split-K FP8 NAX for B=33..64 (and fallback if 4sg disabled)
            uint32_t sk = (B <= 64u) ? ((fl.K >= 4096u) ? 6u : 4u) : 4u;
            uint64_t part_addr = s_splitk_part_[sk_slot_ & 3u].gpu_addr;
            sk_slot_++;
            struct { uint32_t B, N, K, n_kb, groups, sk, flags; } sp{B, fl.N, fl.K, fl.n_kb(), groups, sk, flags};
            if (ds_cfg_.sk_bm64) {
                bind_and_dispatch(pso_fp8_sk_m64_r7_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, part_addr},
                                  &sp, sizeof(sp), (fl.N + 63u) >> 6, sk, (B + 63u) >> 6, 256);
            } else {
                bind_and_dispatch(pso_fp8_sk_m32_r7_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, part_addr},
                                  &sp, sizeof(sp), (fl.N + 63u) >> 6, sk, (B + 31u) >> 5, 128);
            }
            mm_enc_barrier(ctx_);
            struct { uint32_t total, sk, flags; } rp{B * fl.N, sk, flags};
            bind_and_dispatch(pso_sk_reduce_bf16_, {part_addr, aux, y_addr},
                              &rp, sizeof(rp), ((rp.total >> 2) + 255u) >> 8, 1, 1, 256);
        } else if ((fl.K % 64u) == 0u) {
            if ((B >= 97u || (B >= ds_cfg_.fp8_seg128_4sg_min_b && fl.N >= 8192u)) && (fl.K & 127u) == 0u) {
                if (ds_cfg_.fp8_seg128_4sg_pf_r9 && pso_fp8_seg128_4sg_r9_) {
                    bind_and_dispatch(pso_fp8_seg128_4sg_r9_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                                      &p, sizeof(p), (fl.N + 31u) >> 5, (B + 127u) >> 7, 1, 128);
                } else {
                    bind_and_dispatch(pso_fp8_seg128_r5_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                                      &p, sizeof(p), (fl.N + 63u) >> 6, (B + 127u) >> 7, 1, 256);
                }
            } else {
                MMPipeline* pso = pso_fp8_nax_r3_m64_;
                uint32_t bm = 64u;
                if (B >= 97u && fl.N >= 4096u) { pso = pso_fp8_nax_r3_m128_; bm = 128u; }
                bind_and_dispatch(pso, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                                  &p, sizeof(p), (fl.N + 63u) >> 6, (B + bm - 1u) / bm, 1, 128);
            }
        } else {
            bind_and_dispatch(pso_fp8_mb_hi_r3_, {x_addr, fl.w.gpu_addr, fl.s.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (fl.N + 7u) >> 3, (B + 7u) >> 3, 1, 128);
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
            if (B >= 97u && (K & 127u) == 0u) {
                bind_and_dispatch(pso_bf16_seg128_r5_, {x_addr, w_addr, y_addr, w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &p, sizeof(p), (N + 63u) >> 6, (B + 127u) >> 7, 1, 256);
            } else {
                MMPipeline* pso = pso_bf16_nax_m64_;
                uint32_t bm = 64u;
                if (B <= 16u) { pso = pso_bf16_nax_m16_; bm = 16u; }
                else if (B <= 32u) { pso = pso_bf16_nax_m32_; bm = 32u; }
                bind_and_dispatch(pso, {x_addr, w_addr, y_addr, w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                                  &p, sizeof(p), (N + 63u) >> 6, (B + bm - 1u) / bm, 1, 128);
            }
        } else if (B <= 4u) {
            struct { uint32_t B, N, K, flags; } p{B, N, K, flags};
            bind_and_dispatch(pso_bf16_mb_r3_, {x_addr, w_addr, y_addr, w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                              &p, sizeof(p), (N + 7u) >> 3, 1, 1, 128);
        } else {
            struct { uint32_t B, N, K, flags; } p{B, N, K, flags};
            bind_and_dispatch(pso_bf16_mb_hi_r3_, {x_addr, w_addr, y_addr, w_.multimax_r.gpu_addr, w_.multimax_t.gpu_addr},
                              &p, sizeof(p), (N + 7u) >> 3, (B + 7u) >> 3, 1, 128);
        }
    }

    void encode_mhc_collapse(uint64_t x_hc, const MhcWeights& hc, uint64_t norm_w, uint32_t B) {
        struct { uint32_t B, H, iters; float eps; } p{B, ErnieConfig::H, ErnieConfig::HC_ITERS, ErnieConfig::RMS_EPS};
        if (B >= 16u) {
            bind_and_dispatch(pso_mhc_mix_r5_, {x_hc, hc.fn.gpu_addr, s_mhc_mix_.gpu_addr},
                              &p, sizeof(p), (B + 7u) >> 3, 4, 1, 256);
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
        // DSpark only attends to window_size=128; cap inject to <=256 so DS_CTX_RING=512 NEVER has a GPU TG wrap race!
        uint32_t keep = std::min<uint32_t>(S, 256u);
        uint32_t skip = S - keep;
        uint64_t src_addr = tap_src_addr + (uint64_t)skip * 3ull * ErnieConfig::H * 2ull;
        uint32_t eff_off = ctx_offset + skip;
        encode_fp8_linear(src_addr, w_.dspark.feature_proj, s_ds_ctx_.gpu_addr, keep);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{keep, ErnieConfig::H, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_ds_ctx_.gpu_addr, w_.dspark.feature_norm.gpu_addr, s_ds_ctx_.gpu_addr},
                              &rp, sizeof(rp), keep, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
            const HcaAttnWeights& a = w_.dspark.layers[ml].hca;
            encode_fp8_linear(s_ds_ctx_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, keep);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                keep, eff_off, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
            };
            bind_and_dispatch(pso_hca_kv_, {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, ds_kv_[slot].ctx_kv[ml].gpu_addr},
                              &hp, sizeof(hp), keep, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
    }

    // Move 37 R8: Batched DSpark context injection across all active slots in ONE feature_proj + 3 wkv passes!
    void encode_dspark_inject_ctx_batch(const int32_t* slots, uint32_t B_slots) {
        DsInjDescHost* descs = (DsInjDescHost*)s_rag_inj_desc_.cpu_ptr;
        uint32_t n_act = 0u, total_S = 0u, max_n = 0u;
        for (uint32_t b = 0; b < B_slots; ++b) {
            auto& dss = ds_kv_[slots[b]];
            if (dss.pending_n == 0u) continue;
            uint32_t n = dss.pending_n;
            descs[n_act++] = {
                dss.pending_tap.gpu_addr,
                dss.ctx_kv[0].gpu_addr, dss.ctx_kv[1].gpu_addr, dss.ctx_kv[2].gpu_addr,
                total_S, n, dss.ctx_len, 0u
            };
            total_S += n;
            if (n > max_n) max_n = n;
            dss.ctx_len += n;
            dss.pending_n = 0u;
        }
        if (n_act == 0u) return;
        if (n_act == 1u) {
            const auto& d = descs[0];
            uint32_t S = d.row_len;
            encode_fp8_linear(d.src_tap, w_.dspark.feature_proj, s_ds_ctx_.gpu_addr, S);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, D; float eps; } rp{S, ErnieConfig::H, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_ds_ctx_.gpu_addr, w_.dspark.feature_norm.gpu_addr, s_ds_ctx_.gpu_addr},
                              &rp, sizeof(rp), S, 1, 1, 256);
            mm_enc_barrier(ctx_);
            for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
                const HcaAttnWeights& a = w_.dspark.layers[ml].hca;
                encode_fp8_linear(s_ds_ctx_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, S);
                mm_enc_barrier(ctx_);
                struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                    S, d.ctx_off, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
                };
                uint64_t dst_kv = (ml == 0) ? d.ctx_kv0 : ((ml == 1) ? d.ctx_kv1 : d.ctx_kv2);
                bind_and_dispatch(pso_hca_kv_, {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, dst_kv},
                                  &hp, sizeof(hp), S, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            return;
        }
        {
            struct { uint32_t n_slots, ml; float eps, rope_base; uint32_t ctx_mask; } ip{
                n_act, 0u, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
            };
            bind_and_dispatch(pso_ds_gather_tap_rag_r8_, {s_tap_h_.gpu_addr, s_rag_inj_desc_.gpu_addr},
                              &ip, sizeof(ip), 12u, max_n, n_act, 256);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_tap_h_.gpu_addr, w_.dspark.feature_proj, s_ds_ctx_.gpu_addr, total_S);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{total_S, ErnieConfig::H, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_ds_ctx_.gpu_addr, w_.dspark.feature_norm.gpu_addr, s_ds_ctx_.gpu_addr},
                              &rp, sizeof(rp), total_S, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        for (int ml = 0; ml < ErnieConfig::MTP_LAYERS; ++ml) {
            const HcaAttnWeights& a = w_.dspark.layers[ml].hca;
            encode_fp8_linear(s_ds_ctx_.gpu_addr, a.wkv, s_kv_tmp_.gpu_addr, total_S);
            mm_enc_barrier(ctx_);
            struct { uint32_t n_slots, ml; float eps, rope_base; uint32_t ctx_mask; } ip{
                n_act, (uint32_t)ml, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
            };
            bind_and_dispatch(pso_hca_kv_inj_rag_r8_,
                              {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, s_rag_inj_desc_.gpu_addr},
                              &ip, sizeof(ip), max_n, 1, n_act, 256);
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
            struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                L, ctx_len, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
            };
            bind_and_dispatch(pso_hca_q_, {s_q_.gpu_addr}, &hp, sizeof(hp), 64, L, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t L, ctx_len, window_size; float scale, rope_base; uint32_t ctx_mask; } ap{
                L, ctx_len, ds_cfg_.window_size, 1.0f / std::sqrt(512.0f), ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
            };
            bind_and_dispatch(pso_ds_sdpa_fast_,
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

    // Multi-slot DSpark HCA attention for c2..c64 batched draft (L_per_slot = 1..4 per slot!)
    void encode_dspark_hca_attn_multislot(const HcaAttnWeights& a, int ml, const int32_t* slots,
                                          uint32_t B_slots, uint32_t L_per_slot = 1u) {
        uint32_t B_tot = B_slots * L_per_slot;
        bool use_rag = (ds_cfg_.use_rag3d_r8 && B_slots >= 2u);
        uint64_t desc_addr = s_rag_ds_desc_.gpu_addr + (uint64_t)ml * MAX_SLOTS * sizeof(DsAttnDescHost);
        if (use_rag) {
            DsAttnDescHost* descs = (DsAttnDescHost*)s_rag_ds_desc_.cpu_ptr + (size_t)ml * MAX_SLOTS;
            for (uint32_t b = 0; b < B_slots; ++b) {
                descs[b] = {ds_kv_[slots[b]].ctx_kv[ml].gpu_addr, b * L_per_slot, ds_kv_[slots[b]].ctx_len};
            }
        }
        struct { uint32_t n_slots, L, window_size; float eps, rope_base, scale; uint32_t ctx_mask; } dp{
            B_slots, L_per_slot, ds_cfg_.window_size, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, 1.0f / std::sqrt(512.0f),
            DSparkCacheSlot::DS_CTX_MASK
        };

        encode_fp8_linear(s_norm_x_.gpu_addr, a.wq_a, s_qr_.gpu_addr, B_tot);
        encode_fp8_linear(s_norm_x_.gpu_addr, a.wkv,  s_kv_tmp_.gpu_addr, B_tot);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{B_tot, 1024u, ErnieConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_qr_.gpu_addr, a.q_norm.gpu_addr, s_qr_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
        }
        if (use_rag) {
            bind_and_dispatch(pso_ds_blk_kv_rag_r8_,
                              {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, s_ds_blk_kv_.gpu_addr, desc_addr},
                              &dp, sizeof(dp), L_per_slot, 1, B_slots, 256);
        } else {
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
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.wq_b,   s_q_.gpu_addr,      B_tot);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B_tot);
        mm_enc_barrier(ctx_);

        if (use_rag) {
            bind_and_dispatch(pso_ds_q_rope_rag_r8_, {s_q_.gpu_addr, desc_addr},
                              &dp, sizeof(dp), 64, L_per_slot, B_slots, 256);
        } else {
            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t cl = ds_kv_[slots[b]].ctx_len;
                uint32_t off = b * L_per_slot;
                struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                    L_per_slot, cl, ErnieConfig::RMS_EPS, ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
                };
                bind_and_dispatch(pso_hca_q_, {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                                  &hp, sizeof(hp), 64, L_per_slot, 1, 256);
            }
        }
        mm_enc_barrier(ctx_);

        if (use_rag) {
            bind_and_dispatch(pso_ds_sdpa_rag_r8_,
                              {s_q_.gpu_addr, s_ds_blk_kv_.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr, desc_addr},
                              &dp, sizeof(dp), 64, L_per_slot, B_slots, 128);
        } else {
            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t cl = ds_kv_[slots[b]].ctx_len;
                uint32_t off = b * L_per_slot;
                struct { uint32_t L, ctx_len, window_size; float scale, rope_base; uint32_t ctx_mask; } ap{
                    L_per_slot, cl, ds_cfg_.window_size, 1.0f / std::sqrt(512.0f), ds_cfg_.rope_base, DSparkCacheSlot::DS_CTX_MASK
                };
                bind_and_dispatch(pso_ds_sdpa_fast_,
                                  {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull,
                                   ds_kv_[slots[b]].ctx_kv[ml].gpu_addr,
                                   s_ds_blk_kv_.gpu_addr + (uint64_t)off * 512ull * 2ull,
                                   a.attn_sink.gpu_addr,
                                   s_attn_out_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                                  &ap, sizeof(ap), 64, L_per_slot, 1, 128);
            }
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

    void encode_hca_attn(const HcaAttnWeights& a, const HcaLayerCache& c, uint32_t local_mask,
                         uint32_t B, uint32_t start_pos, uint32_t br1_off = 0u) {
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
            struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA, local_mask
            };
            if (br1_off > 0u) {
                struct { uint32_t B, start_pos, br1_off; float eps, rope_base; uint32_t local_mask; } tp{
                    B, start_pos, br1_off, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA, local_mask
                };
                bind_and_dispatch(pso_hca_kv_tree_, {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, c.local_kv.gpu_addr},
                                  &tp, sizeof(tp), B, 1, 1, 256);
            } else {
                bind_and_dispatch(pso_hca_kv_, {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr, c.local_kv.gpu_addr},
                                  &hp, sizeof(hp), B, 1, 1, 256);
            }
        }
        if (a.has_compressor) {
            if (B <= 128u) {
                struct { uint32_t B, start_pos, buf_cap; } cp{B, start_pos, KVCacheSlot::COMP_RING};
                bind_and_dispatch(pso_hca_comp_w_, {s_comp_kv_tmp_.gpu_addr, s_comp_gate_tmp_.gpu_addr, c.comp_kv.gpu_addr, c.comp_gate.gpu_addr},
                                  &cp, sizeof(cp), 1, B, 1, 256);
            } else {
                // R7 2-Source Window Compressor: pools directly from ring[0..255] + scratch cur_kv/gate!
                uint32_t old_wins = start_pos / ErnieConfig::COMPRESS_RATIO;
                uint32_t new_wins = (start_pos + B) / ErnieConfig::COMPRESS_RATIO;
                if (new_wins > old_wins) {
                    struct { uint32_t first_win, num_wins, start_pos, buf_cap; float eps, rope_base; } pp{
                        old_wins, new_wins - old_wins, start_pos, KVCacheSlot::COMP_RING, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA
                    };
                    bind_and_dispatch(pso_hca_comp_p2_r7_,
                                      {c.comp_kv.gpu_addr, c.comp_gate.gpu_addr,
                                       s_comp_kv_tmp_.gpu_addr, s_comp_gate_tmp_.gpu_addr,
                                       a.comp_ape.gpu_addr, a.comp_norm.gpu_addr, c.pooled_kv.gpu_addr},
                                      &pp, sizeof(pp), new_wins - old_wins, 1, 1, 256);
                }
            }
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.wq_b, s_q_.gpu_addr, B);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B);
        if (a.has_compressor) {
            uint32_t old_wins = start_pos / ErnieConfig::COMPRESS_RATIO;
            uint32_t new_wins = (start_pos + B) / ErnieConfig::COMPRESS_RATIO;
            if (B <= 128u) {
                if (new_wins > old_wins) {
                    struct { uint32_t first_win, num_wins, buf_cap; float eps, rope_base; } pp{
                        old_wins, new_wins - old_wins, KVCacheSlot::COMP_RING, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA
                    };
                    bind_and_dispatch(pso_hca_comp_p_,
                                      {c.comp_kv.gpu_addr, c.comp_gate.gpu_addr, a.comp_ape.gpu_addr, a.comp_norm.gpu_addr, c.pooled_kv.gpu_addr},
                                      &pp, sizeof(pp), new_wins - old_wins, 1, 1, 256);
                }
            } else {
                // Save ONLY the final <128 unpooled tail rows into COMP_RING=256 (0 extra barriers!)
                uint32_t tail_start_pos = std::max(start_pos, new_wins * ErnieConfig::COMPRESS_RATIO);
                uint32_t end_pos = start_pos + B;
                if (end_pos > tail_start_pos) {
                    struct { uint32_t B, start_pos, src_off, count, buf_cap; } tp{
                        B, start_pos, tail_start_pos - start_pos, end_pos - tail_start_pos, KVCacheSlot::COMP_RING
                    };
                    bind_and_dispatch(pso_hca_comp_tail_r7_,
                                      {s_comp_kv_tmp_.gpu_addr, s_comp_gate_tmp_.gpu_addr, c.comp_kv.gpu_addr, c.comp_gate.gpu_addr},
                                      &tp, sizeof(tp), 1, tp.count, 1, 256);
                }
            }
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA, local_mask
            };
            if (br1_off > 0u) {
                struct { uint32_t B, start_pos, br1_off; float eps, rope_base; uint32_t local_mask; } tp{
                    B, start_pos, br1_off, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA, local_mask
                };
                bind_and_dispatch(pso_hca_q_tree_, {s_q_.gpu_addr}, &tp, sizeof(tp), 64, B, 1, 256);
            } else {
                bind_and_dispatch(pso_hca_q_, {s_q_.gpu_addr}, &hp, sizeof(hp), 64, B, 1, 256);
            }
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; uint32_t local_mask; } ap{
                B, start_pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO,
                1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA, local_mask
            };
            if (br1_off > 0u) {
                struct { uint32_t B, start_pos, win, ratio, br1_off; float scale, rope_base; uint32_t local_mask; } tap{
                    B, start_pos, ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO, br1_off,
                    1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA, local_mask
                };
                bind_and_dispatch(pso_hca_sdpa_tree_,
                                  {s_q_.gpu_addr, c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                  &tap, sizeof(tap), 64, B, 1, 128);
            } else if (B >= 16u) {
                if (start_pos >= 4096u && pso_hca_sdpa_8sg128_r9_) {
                    bind_and_dispatch(pso_hca_sdpa_8sg128_r9_,
                                      {s_q_.gpu_addr, c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                      &ap, sizeof(ap), 2, B, 1, 256);
                } else {
                    bind_and_dispatch(pso_hca_sdpa_r5_,
                                      {s_q_.gpu_addr, c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr},
                                      &ap, sizeof(ap), 4, B, 1, 128);
                }
            } else {
                bind_and_dispatch(pso_hca_sdpa_fast_,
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

    // Multi-slot HCA attention for variable k_per_slot[b] (c2..c64 AR OR adaptive batched verify!)
    void encode_hca_attn_multislot(const HcaAttnWeights& a, int l, const int32_t* slots, const uint32_t* pos,
                                   uint32_t B_slots, const uint32_t* k_per_slot) {
        uint32_t offs[MAX_SLOTS];
        uint32_t B_tot = 0u, max_kb = 0u;
        for (uint32_t b = 0; b < B_slots; ++b) {
            offs[b] = B_tot;
            B_tot += k_per_slot[b];
            if (k_per_slot[b] > max_kb) max_kb = k_per_slot[b];
        }
        bool use_rag = (ds_cfg_.use_rag3d_r8 && B_slots >= 2u);
        uint64_t desc_addr = s_rag_hca_desc_.gpu_addr + (uint64_t)l * MAX_SLOTS * sizeof(HcaRagDescHost);
        if (use_rag) {
            HcaRagDescHost* descs = (HcaRagDescHost*)s_rag_hca_desc_.cpu_ptr + (size_t)l * MAX_SLOTS;
            for (uint32_t b = 0; b < B_slots; ++b) {
                const auto& kvs = kv_[slots[b]];
                const auto& c = kvs.hca[l];
                descs[b] = {c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, c.comp_kv.gpu_addr, c.comp_gate.gpu_addr,
                            offs[b], k_per_slot[b], pos[b], kvs.local_mask};
            }
        }
        struct {
            uint32_t n_slots, has_comp, comp_ring, window_size, compress_ratio;
            float eps, rope_base, scale;
        } hp_rag{
            B_slots, a.has_compressor ? 1u : 0u, KVCacheSlot::COMP_RING,
            ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO,
            ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA, 1.0f / std::sqrt(512.0f)
        };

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
        if (use_rag && max_kb <= 128u) {
            bind_and_dispatch(pso_hca_kv_comp_rag_r8_,
                              {s_kv_tmp_.gpu_addr, a.kv_norm.gpu_addr,
                               s_comp_kv_tmp_.gpu_addr, s_comp_gate_tmp_.gpu_addr, desc_addr},
                              &hp_rag, sizeof(hp_rag), max_kb, 1, B_slots, 256);
        } else {
            for (uint32_t b = 0; b < B_slots; ++b) {
                const auto& kvs = kv_[slots[b]];
                const auto& c = kvs.hca[l];
                uint32_t off = offs[b], kb = k_per_slot[b];
                struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                    kb, pos[b], ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA, kvs.local_mask
                };
                bind_and_dispatch(pso_hca_kv_,
                                  {s_kv_tmp_.gpu_addr + (uint64_t)off * 512ull * 2ull, a.kv_norm.gpu_addr, c.local_kv.gpu_addr},
                                  &hp, sizeof(hp), kb, 1, 1, 256);
                if (a.has_compressor) {
                    if (kb <= 128u) {
                        struct { uint32_t B, start_pos, buf_cap; } cp{kb, pos[b], KVCacheSlot::COMP_RING};
                        bind_and_dispatch(pso_hca_comp_w_,
                                          {s_comp_kv_tmp_.gpu_addr + (uint64_t)off * 512ull * 4ull,
                                           s_comp_gate_tmp_.gpu_addr + (uint64_t)off * 512ull * 4ull,
                                           c.comp_kv.gpu_addr, c.comp_gate.gpu_addr},
                                          &cp, sizeof(cp), 1, kb, 1, 256);
                    } else {
                        uint32_t old_wins = pos[b] / ErnieConfig::COMPRESS_RATIO;
                        uint32_t new_wins = (pos[b] + kb) / ErnieConfig::COMPRESS_RATIO;
                        if (new_wins > old_wins) {
                            struct { uint32_t first_win, num_wins, start_pos, buf_cap; float eps, rope_base; } pp{
                                old_wins, new_wins - old_wins, pos[b], KVCacheSlot::COMP_RING, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA
                            };
                            bind_and_dispatch(pso_hca_comp_p2_r7_,
                                              {c.comp_kv.gpu_addr, c.comp_gate.gpu_addr,
                                               s_comp_kv_tmp_.gpu_addr + (uint64_t)off * 512ull * 4ull,
                                               s_comp_gate_tmp_.gpu_addr + (uint64_t)off * 512ull * 4ull,
                                               a.comp_ape.gpu_addr, a.comp_norm.gpu_addr, c.pooled_kv.gpu_addr},
                                              &pp, sizeof(pp), new_wins - old_wins, 1, 1, 256);
                        }
                    }
                }
            }
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.wq_b, s_q_.gpu_addr, B_tot);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B_tot);
        if (a.has_compressor) {
            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t off = offs[b], kb = k_per_slot[b];
                uint32_t old_wins = pos[b] / ErnieConfig::COMPRESS_RATIO;
                uint32_t new_wins = (pos[b] + kb) / ErnieConfig::COMPRESS_RATIO;
                const auto& c = kv_[slots[b]].hca[l];
                if (kb <= 128u) {
                    if (new_wins > old_wins) {
                        struct { uint32_t first_win, num_wins, buf_cap; float eps, rope_base; } pp{
                            old_wins, new_wins - old_wins, KVCacheSlot::COMP_RING, ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA
                        };
                        bind_and_dispatch(pso_hca_comp_p_,
                                          {c.comp_kv.gpu_addr, c.comp_gate.gpu_addr, a.comp_ape.gpu_addr, a.comp_norm.gpu_addr, c.pooled_kv.gpu_addr},
                                          &pp, sizeof(pp), new_wins - old_wins, 1, 1, 256);
                    }
                } else {
                    uint32_t tail_start_pos = std::max(pos[b], new_wins * ErnieConfig::COMPRESS_RATIO);
                    uint32_t end_pos = pos[b] + kb;
                    if (end_pos > tail_start_pos) {
                        struct { uint32_t B, start_pos, src_off, count, buf_cap; } tp{
                            kb, pos[b], tail_start_pos - pos[b], end_pos - tail_start_pos, KVCacheSlot::COMP_RING
                        };
                        bind_and_dispatch(pso_hca_comp_tail_r7_,
                                          {s_comp_kv_tmp_.gpu_addr + (uint64_t)off * 512ull * 4ull,
                                           s_comp_gate_tmp_.gpu_addr + (uint64_t)off * 512ull * 4ull,
                                           c.comp_kv.gpu_addr, c.comp_gate.gpu_addr},
                                          &tp, sizeof(tp), 1, tp.count, 1, 256);
                    }
                }
            }
        }
        mm_enc_barrier(ctx_);

        if (use_rag) {
            bind_and_dispatch(pso_hca_q_rag_r8_, {s_q_.gpu_addr, desc_addr},
                              &hp_rag, sizeof(hp_rag), 64, max_kb, B_slots, 256);
        } else {
            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t off = offs[b], kb = k_per_slot[b];
                struct { uint32_t B, start_pos; float eps, rope_base; uint32_t local_mask; } hp{
                    kb, pos[b], ErnieConfig::RMS_EPS, ErnieConfig::HCA_ROPE_THETA, kv_[slots[b]].local_mask
                };
                bind_and_dispatch(pso_hca_q_, {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                                  &hp, sizeof(hp), 64, kb, 1, 256);
            }
        }
        mm_enc_barrier(ctx_);

        if (use_rag && max_kb < 16u) {
            bind_and_dispatch(pso_hca_sdpa_rag_r8_,
                              {s_q_.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr, desc_addr},
                              &hp_rag, sizeof(hp_rag), 64, max_kb, B_slots, 128);
        } else if (use_rag && pso_hca_sdpa_exact4_rag_r9_) {
            bind_and_dispatch(pso_hca_sdpa_exact4_rag_r9_,
                              {s_q_.gpu_addr, a.attn_sink.gpu_addr, s_attn_out_.gpu_addr, desc_addr},
                              &hp_rag, sizeof(hp_rag), 4, max_kb, B_slots, 128);
        } else {
            for (uint32_t b = 0; b < B_slots; ++b) {
                const auto& kvs = kv_[slots[b]];
                const auto& c = kvs.hca[l];
                uint32_t off = offs[b], kb = k_per_slot[b];
                struct { uint32_t B, start_pos, win, ratio; float scale, rope_base; uint32_t local_mask; } ap{
                    kb, pos[b], ErnieConfig::WINDOW_SIZE, ErnieConfig::COMPRESS_RATIO,
                    1.0f / std::sqrt(512.0f), ErnieConfig::HCA_ROPE_THETA, kvs.local_mask
                };
                if (kb >= 16u) {
                    bind_and_dispatch(pso_hca_sdpa_r5_,
                                      {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull,
                                       c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr,
                                       s_attn_out_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                                      &ap, sizeof(ap), 4, kb, 1, 128);
                } else {
                    bind_and_dispatch(pso_hca_sdpa_fast_,
                                      {s_q_.gpu_addr + (uint64_t)off * 32768ull * 2ull,
                                       c.local_kv.gpu_addr, c.pooled_kv.gpu_addr, a.attn_sink.gpu_addr,
                                       s_attn_out_.gpu_addr + (uint64_t)off * 32768ull * 2ull},
                                      &ap, sizeof(ap), 64, kb, 1, 128);
                }
            }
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

    void encode_mla_attn(const MlaAttnWeights& a, const MlaLayerCache& c, uint32_t B, uint32_t start_pos, uint32_t br1_off = 0u) {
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
            if (br1_off > 0u) {
                struct { uint32_t B, start_pos, br1_off; float eps, rope_base; } tp{B, start_pos, br1_off, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_kv_tree_, {s_kv_tmp_.gpu_addr, a.kv_a_norm.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr},
                                  &tp, sizeof(tp), B, 1, 1, 256);
                bind_and_dispatch(pso_mla_idx_k_tree_,
                                  {s_mla_idx_k_tmp_.gpu_addr, a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr, c.idx_k.gpu_addr},
                                  &tp, sizeof(tp), B, 1, 1, 128);
            } else {
                struct { uint32_t B, start_pos; float eps, rope_base; } mp{B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_kv_, {s_kv_tmp_.gpu_addr, a.kv_a_norm.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr},
                                  &mp, sizeof(mp), B, 1, 1, 256);
                bind_and_dispatch(pso_mla_idx_k_,
                                  {s_mla_idx_k_tmp_.gpu_addr, a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr, c.idx_k.gpu_addr},
                                  &mp, sizeof(mp), B, 1, 1, 128);
            }
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.q_b_proj, s_q_.gpu_addr, B);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B);
        if (use_sparse) {
            encode_fp8_linear(s_qr_.gpu_addr, a.idx_wq_b, s_mla_idx_q_.gpu_addr, B);
        }
        mm_enc_barrier(ctx_);

        {
            if (B >= 2u) {
                struct { uint32_t B, start_pos; float rope_base; } bp{B, start_pos, ErnieConfig::MLA_ROPE_THETA};
                if (B <= 16u) {
                    bind_and_dispatch(pso_mla_q_emb_m16_, {s_q_.gpu_addr, a.embed_q.gpu_addr, s_mla_q_abs_.gpu_addr},
                                      &bp, sizeof(bp), 512u >> 6, (B + 15u) >> 4, 64, 128);
                } else {
                    bind_and_dispatch(pso_mla_q_embed_nax_, {s_q_.gpu_addr, a.embed_q.gpu_addr, s_mla_q_abs_.gpu_addr},
                                      &bp, sizeof(bp), 512u >> 6, (B + 31u) >> 5, 64, 128);
                }
                if (br1_off > 0u) {
                    struct { uint32_t B, start_pos, br1_off; float eps, rope_base; } tp{B, start_pos, br1_off, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                    bind_and_dispatch(pso_mla_q_pe_tree_, {s_q_.gpu_addr, s_mla_q_pe_.gpu_addr},
                                      &tp, sizeof(tp), 64, B, 1, 32);
                } else {
                    bind_and_dispatch(pso_mla_q_pe_rope_, {s_q_.gpu_addr, s_mla_q_pe_.gpu_addr},
                                      &bp, sizeof(bp), 64, B, 1, 32);
                }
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
            // Tiled MLA Indexer (score + radix8 topk) bounded strictly inside fixed 512 MiB s_mla_idx_scores_!
            // For end_S <= 26,214: sub_cap >= MAX_CHUNK -> 1 single pass (0 overhead on 4K/16K/20K!).
            uint32_t sub_cap = (uint32_t)std::max<uint64_t>(1ull, IDX_SCORES_CAP_FLOATS / (uint64_t)end_S);
            if (sub_cap >= 16u) sub_cap &= ~15u;
            constexpr uint32_t SPARSE_OUT = ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE;
            for (uint32_t row = 0u; row < B; row += sub_cap) {
                uint32_t sub_B = std::min(sub_cap, B - row);
                uint32_t sub_start = start_pos + row;
                uint32_t sub_end_S = sub_start + sub_B;
                struct { uint32_t B, start_pos, max_S, window; float inv_sqrt_hd; } sp{
                    sub_B, sub_start, sub_end_S, ErnieConfig::WINDOW_SIZE, 1.0f / std::sqrt(64.0f * 128.0f)
                };
                uint64_t q_addr = s_mla_idx_q_.gpu_addr + (uint64_t)row * 64ull * 128ull * 2ull;
                uint64_t w_addr = s_mla_idx_w_.gpu_addr + (uint64_t)row * 64ull * 2ull;
                if (sub_B >= 8u || (sub_B >= 4u && sub_end_S > 32768u)) {
                    bind_and_dispatch(pso_idx_score_r5_,
                                      {q_addr, c.idx_k.gpu_addr, w_addr, s_mla_idx_scores_.gpu_addr},
                                      &sp, sizeof(sp), (sub_end_S + 31u) >> 5, (sub_B + 15u) >> 4, 1, 256);
                } else {
                    bind_and_dispatch(pso_idx_score_nax_v2_,
                                      {q_addr, c.idx_k.gpu_addr, w_addr, s_mla_idx_scores_.gpu_addr},
                                      &sp, sizeof(sp), (sub_end_S + 63u) >> 6, sub_B, 1, 128);
                }
                mm_enc_barrier(ctx_);

                struct { uint32_t B, start_pos, max_S, topk, window; } tp{
                    sub_B, sub_start, sub_end_S, ErnieConfig::IDX_TOPK, ErnieConfig::WINDOW_SIZE
                };
                bind_and_dispatch(pso_mla_idx_topk_r8_,
                                  {s_mla_idx_scores_.gpu_addr,
                                   s_mla_sel_idx_.gpu_addr + (uint64_t)row * SPARSE_OUT * sizeof(int32_t)},
                                  &tp, sizeof(tp), sub_B, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
        }

        {
            uint32_t sparse_len = use_sparse ? (uint32_t)(ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE) : 0u;
            struct { uint32_t B, start_pos, sparse_len; float scale; } ap{
                B, start_pos, sparse_len, 1.0f / std::sqrt(256.0f)
            };
            if (br1_off > 0u) {
                struct { uint32_t B, start_pos, sparse_len, br1_off; float scale; } tap{
                    B, start_pos, sparse_len, br1_off, 1.0f / std::sqrt(256.0f)
                };
                bind_and_dispatch(pso_mla_sdpa_tree_,
                                  {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr,
                                   a.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &tap, sizeof(tap), 64, B, 1, 128);
            } else if (B >= 16u) {
                if (pso_mla_sdpa_8sg128_r9_) {
                    bind_and_dispatch(pso_mla_sdpa_8sg128_r9_,
                                      {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr,
                                       a.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                      &ap, sizeof(ap), 2, B, 1, 256);
                } else {
                    bind_and_dispatch(pso_mla_sdpa_r5_,
                                      {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr,
                                       a.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                      &ap, sizeof(ap), 4, B, 1, 128);
                }
            } else {
                bind_and_dispatch(pso_mla_sdpa_fast_,
                                  {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, c.kv.gpu_addr, c.kpe.gpu_addr,
                                   a.attn_sink.gpu_addr, s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 64, B, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }

        {
            if (B >= 2u) {
                struct { uint32_t B, start_pos; float rope_base; } bp{B, start_pos, ErnieConfig::MLA_ROPE_THETA};
                if (B <= 16u) {
                    bind_and_dispatch(pso_mla_unemb_m16_, {s_mla_o_abs_.gpu_addr, a.unembed_out.gpu_addr, s_attn_out_.gpu_addr},
                                      &bp, sizeof(bp), 256u >> 6, (B + 15u) >> 4, 64, 128);
                } else {
                    bind_and_dispatch(pso_mla_unembed_nax_, {s_mla_o_abs_.gpu_addr, a.unembed_out.gpu_addr, s_attn_out_.gpu_addr},
                                      &bp, sizeof(bp), 256u >> 6, (B + 31u) >> 5, 64, 128);
                }
            } else {
                struct { uint32_t B, start_pos; float eps, rope_base; } mp{B, start_pos, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                bind_and_dispatch(pso_mla_unembed_, {s_mla_o_abs_.gpu_addr, a.unembed_out.gpu_addr, s_attn_out_.gpu_addr},
                                  &mp, sizeof(mp), 64, B, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; } vp{B, 256u};
            bind_and_dispatch(pso_vha_nax_sig_r4_,
                              {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_o_gate_.gpu_addr, s_vha_out_.gpu_addr},
                              &vp, sizeof(vp), 256u >> 6, B, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_fp8_linear(s_vha_out_.gpu_addr, a.wo_b, s_branch_out_.gpu_addr, B);
        mm_enc_barrier(ctx_);
    }

    // Multi-slot MLA attention for variable k_per_slot[b] (c2..c64 AR OR adaptive batched verify!)
    void encode_mla_attn_multislot(const MlaAttnWeights& a, int l, const int32_t* slots, const uint32_t* pos,
                                   uint32_t B_slots, const uint32_t* k_per_slot) {
        constexpr uint32_t SPARSE_THRESH = ErnieConfig::IDX_TOPK + ErnieConfig::WINDOW_SIZE;
        uint32_t offs[MAX_SLOTS];
        uint32_t B_tot = 0u, max_kb = 0u;
        bool any_sparse = false;
        for (uint32_t b = 0; b < B_slots; ++b) {
            offs[b] = B_tot;
            B_tot += k_per_slot[b];
            if (k_per_slot[b] > max_kb) max_kb = k_per_slot[b];
            if (pos[b] + k_per_slot[b] > SPARSE_THRESH) any_sparse = true;
        }
        bool use_rag = (ds_cfg_.use_rag3d_r8 && B_slots >= 2u);
        uint64_t desc_addr = s_rag_mla_desc_.gpu_addr + (uint64_t)l * MAX_SLOTS * sizeof(MlaRagDescHost);
        if (use_rag) {
            MlaRagDescHost* descs = (MlaRagDescHost*)s_rag_mla_desc_.cpu_ptr + (size_t)l * MAX_SLOTS;
            for (uint32_t b = 0; b < B_slots; ++b) {
                const auto& c = kv_[slots[b]].mla[l];
                uint32_t slen = (pos[b] + k_per_slot[b] > SPARSE_THRESH) ? SPARSE_THRESH : 0u;
                descs[b] = {c.kv.gpu_addr, c.kpe.gpu_addr, c.idx_k.gpu_addr, offs[b], k_per_slot[b], pos[b], slen};
            }
        }
        struct { uint32_t n_slots, sparse_thresh; float eps, rope_base, scale; uint32_t pad; } mp_rag{
            B_slots, SPARSE_THRESH, ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA, 1.0f / std::sqrt(256.0f), 0u
        };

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
        if (use_rag) {
            bind_and_dispatch(pso_mla_kv_idx_rag_r8_,
                              {s_kv_tmp_.gpu_addr, a.kv_a_norm.gpu_addr, s_mla_idx_k_tmp_.gpu_addr,
                               a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr, desc_addr},
                              &mp_rag, sizeof(mp_rag), max_kb, 1, B_slots, 256);
        } else {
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
        }
        mm_enc_barrier(ctx_);

        encode_fp8_linear(s_qr_.gpu_addr, a.q_b_proj, s_q_.gpu_addr, B_tot);
        encode_fp8_linear(s_qr_.gpu_addr, a.o_gate, s_o_gate_.gpu_addr, B_tot);
        if (any_sparse) {
            encode_fp8_linear(s_qr_.gpu_addr, a.idx_wq_b, s_mla_idx_q_.gpu_addr, B_tot);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, start_pos; float rope_base; } bp{B_tot, 0u, ErnieConfig::MLA_ROPE_THETA};
            if (B_tot <= 16u) {
                bind_and_dispatch(pso_mla_q_emb_m16_, {s_q_.gpu_addr, a.embed_q.gpu_addr, s_mla_q_abs_.gpu_addr},
                                  &bp, sizeof(bp), 512u >> 6, (B_tot + 15u) >> 4, 64, 128);
            } else {
                bind_and_dispatch(pso_mla_q_embed_nax_, {s_q_.gpu_addr, a.embed_q.gpu_addr, s_mla_q_abs_.gpu_addr},
                                  &bp, sizeof(bp), 512u >> 6, (B_tot + 31u) >> 5, 64, 128);
            }
            if (use_rag) {
                bind_and_dispatch(pso_mla_q_pe_rag_r8_, {s_q_.gpu_addr, s_mla_q_pe_.gpu_addr, desc_addr},
                                  &mp_rag, sizeof(mp_rag), 64, max_kb, B_slots, 32);
                if (any_sparse) {
                    for (uint32_t b = 0; b < B_slots; ++b) {
                        uint32_t off = offs[b], kb = k_per_slot[b];
                        if (pos[b] + kb > SPARSE_THRESH) {
                            struct { uint32_t B, start_pos; float eps, rope_base; } mp{kb, pos[b], ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                            bind_and_dispatch(pso_mla_idx_q_,
                                              {s_mla_idx_q_.gpu_addr + (uint64_t)off * 64ull * 128ull * 2ull},
                                              &mp, sizeof(mp), 64, kb, 1, 32);
                        }
                    }
                }
            } else {
                for (uint32_t b = 0; b < B_slots; ++b) {
                    uint32_t off = offs[b], kb = k_per_slot[b];
                    struct { uint32_t B, start_pos; float rope_base; } rp{kb, pos[b], ErnieConfig::MLA_ROPE_THETA};
                    bind_and_dispatch(pso_mla_q_pe_rope_,
                                      {s_q_.gpu_addr + (uint64_t)off * 64ull * 256ull * 2ull,
                                       s_mla_q_pe_.gpu_addr + (uint64_t)off * 64ull * 64ull * 2ull},
                                      &rp, sizeof(rp), 64, kb, 1, 32);
                    if (pos[b] + kb > SPARSE_THRESH) {
                        struct { uint32_t B, start_pos; float eps, rope_base; } mp{kb, pos[b], ErnieConfig::RMS_EPS, ErnieConfig::MLA_ROPE_THETA};
                        bind_and_dispatch(pso_mla_idx_q_,
                                          {s_mla_idx_q_.gpu_addr + (uint64_t)off * 64ull * 128ull * 2ull},
                                          &mp, sizeof(mp), 64, kb, 1, 32);
                    }
                }
            }
        }
        mm_enc_barrier(ctx_);

        if (any_sparse) {
            // Dynamic wave-packed MLA Indexer bounded strictly inside fixed 512 MiB s_mla_idx_scores_!
            struct IdxJob {
                uint32_t slot_b, row_in_slot, sub_B, start_pos, end_S;
                uint64_t score_off_floats;
            };
            std::vector<IdxJob> wave;
            wave.reserve(B_slots);
            uint64_t used_floats = 0ull;

            auto flush_wave = [&]() {
                if (wave.empty()) return;
                for (const auto& j : wave) {
                    const auto& c = kv_[slots[j.slot_b]].mla[l];
                    uint32_t g_row = offs[j.slot_b] + j.row_in_slot;
                    struct { uint32_t B, start_pos, max_S, window; float inv_sqrt_hd; } sp{
                        j.sub_B, j.start_pos, j.end_S, ErnieConfig::WINDOW_SIZE, 1.0f / std::sqrt(64.0f * 128.0f)
                    };
                    if (j.sub_B >= 8u || (j.sub_B >= 4u && j.end_S > 32768u)) {
                        bind_and_dispatch(pso_idx_score_r5_,
                                          {s_mla_idx_q_.gpu_addr + (uint64_t)g_row * 64ull * 128ull * 2ull,
                                           c.idx_k.gpu_addr,
                                           s_mla_idx_w_.gpu_addr + (uint64_t)g_row * 64ull * 2ull,
                                           s_mla_idx_scores_.gpu_addr + j.score_off_floats * sizeof(float)},
                                          &sp, sizeof(sp), (j.end_S + 31u) >> 5, (j.sub_B + 15u) >> 4, 1, 256);
                    } else {
                        bind_and_dispatch(pso_idx_score_nax_v2_,
                                          {s_mla_idx_q_.gpu_addr + (uint64_t)g_row * 64ull * 128ull * 2ull,
                                           c.idx_k.gpu_addr,
                                           s_mla_idx_w_.gpu_addr + (uint64_t)g_row * 64ull * 2ull,
                                           s_mla_idx_scores_.gpu_addr + j.score_off_floats * sizeof(float)},
                                          &sp, sizeof(sp), (j.end_S + 63u) >> 6, j.sub_B, 1, 128);
                    }
                }
                mm_enc_barrier(ctx_);
                for (const auto& j : wave) {
                    uint32_t g_row = offs[j.slot_b] + j.row_in_slot;
                    struct { uint32_t B, start_pos, max_S, topk, window; } tp{
                        j.sub_B, j.start_pos, j.end_S, ErnieConfig::IDX_TOPK, ErnieConfig::WINDOW_SIZE
                    };
                    bind_and_dispatch(pso_mla_idx_topk_r8_,
                                      {s_mla_idx_scores_.gpu_addr + j.score_off_floats * sizeof(float),
                                       s_mla_sel_idx_.gpu_addr + (uint64_t)g_row * SPARSE_THRESH * sizeof(int32_t)},
                                      &tp, sizeof(tp), j.sub_B, 1, 1, 256);
                }
                mm_enc_barrier(ctx_);
                wave.clear();
                used_floats = 0ull;
            };

            for (uint32_t b = 0; b < B_slots; ++b) {
                uint32_t kb = k_per_slot[b];
                if (pos[b] + kb <= SPARSE_THRESH) continue;
                uint32_t end_S_slot = pos[b] + kb;
                uint32_t sub_cap = (uint32_t)std::max<uint64_t>(1ull, IDX_SCORES_CAP_FLOATS / (uint64_t)end_S_slot);
                if (sub_cap >= 16u) sub_cap &= ~15u;
                for (uint32_t r = 0u; r < kb; r += sub_cap) {
                    uint32_t sub_B = std::min(sub_cap, kb - r);
                    uint32_t sub_start = pos[b] + r;
                    uint32_t sub_end_S = sub_start + sub_B;
                    uint64_t need_aligned = ((uint64_t)sub_B * (uint64_t)sub_end_S + 63ull) & ~63ull;
                    if (used_floats + need_aligned > IDX_SCORES_CAP_FLOATS) flush_wave();
                    wave.push_back({b, r, sub_B, sub_start, sub_end_S, used_floats});
                    used_floats += need_aligned;
                }
            }
            flush_wave();
        }

        if (use_rag && max_kb < 16u) {
            bind_and_dispatch(pso_mla_sdpa_rag_r8_,
                              {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, a.attn_sink.gpu_addr,
                               s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr, desc_addr},
                              &mp_rag, sizeof(mp_rag), 64, max_kb, B_slots, 128);
        } else if (use_rag && pso_mla_sdpa_exact4_rag_r9_) {
            bind_and_dispatch(pso_mla_sdpa_exact4_rag_r9_,
                              {s_mla_q_abs_.gpu_addr, s_mla_q_pe_.gpu_addr, a.attn_sink.gpu_addr,
                               s_mla_sel_idx_.gpu_addr, s_mla_o_abs_.gpu_addr, desc_addr},
                              &mp_rag, sizeof(mp_rag), 4, max_kb, B_slots, 128);
        } else {
            for (uint32_t b = 0; b < B_slots; ++b) {
                const auto& c = kv_[slots[b]].mla[l];
                uint32_t off = offs[b], kb = k_per_slot[b];
                uint32_t sparse_len = (pos[b] + kb > SPARSE_THRESH) ? SPARSE_THRESH : 0u;
                struct { uint32_t B, start_pos, sparse_len; float scale; } ap{
                    kb, pos[b], sparse_len, 1.0f / std::sqrt(256.0f)
                };
                if (kb >= 16u) {
                    bind_and_dispatch(pso_mla_sdpa_r5_,
                                      {s_mla_q_abs_.gpu_addr + (uint64_t)off * 64ull * 512ull * 2ull,
                                       s_mla_q_pe_.gpu_addr + (uint64_t)off * 64ull * 64ull * 2ull,
                                       c.kv.gpu_addr, c.kpe.gpu_addr, a.attn_sink.gpu_addr,
                                       s_mla_sel_idx_.gpu_addr + (uint64_t)off * SPARSE_THRESH * sizeof(int32_t),
                                       s_mla_o_abs_.gpu_addr + (uint64_t)off * 64ull * 512ull * 2ull},
                                      &ap, sizeof(ap), 4, kb, 1, 128);
                } else {
                    bind_and_dispatch(pso_mla_sdpa_fast_,
                                      {s_mla_q_abs_.gpu_addr + (uint64_t)off * 64ull * 512ull * 2ull,
                                       s_mla_q_pe_.gpu_addr + (uint64_t)off * 64ull * 64ull * 2ull,
                                       c.kv.gpu_addr, c.kpe.gpu_addr, a.attn_sink.gpu_addr,
                                       s_mla_sel_idx_.gpu_addr + (uint64_t)off * SPARSE_THRESH * sizeof(int32_t),
                                       s_mla_o_abs_.gpu_addr + (uint64_t)off * 64ull * 512ull * 2ull},
                                      &ap, sizeof(ap), 64, kb, 1, 128);
                }
            }
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, start_pos; float rope_base; } bp{B_tot, 0u, ErnieConfig::MLA_ROPE_THETA};
            if (B_tot <= 16u) {
                bind_and_dispatch(pso_mla_unemb_m16_, {s_mla_o_abs_.gpu_addr, a.unembed_out.gpu_addr, s_attn_out_.gpu_addr},
                                  &bp, sizeof(bp), 256u >> 6, (B_tot + 15u) >> 4, 64, 128);
            } else {
                bind_and_dispatch(pso_mla_unembed_nax_, {s_mla_o_abs_.gpu_addr, a.unembed_out.gpu_addr, s_attn_out_.gpu_addr},
                                  &bp, sizeof(bp), 256u >> 6, (B_tot + 31u) >> 5, 64, 128);
            }
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; } vp{B_tot, 256u};
            bind_and_dispatch(pso_vha_nax_sig_r4_,
                              {s_attn_out_.gpu_addr, a.vha_mix.gpu_addr, s_o_gate_.gpu_addr, s_vha_out_.gpu_addr},
                              &vp, sizeof(vp), 256u >> 6, B_tot, 1, 128);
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
            // B=5..15 (including B=7 verify!): 1-wave multi_router + fused 1-TG router_bkt || situ_pair + sh_w2 || moe_ver_gu!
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
            bool use_split_r6 = (B >= 12u && ds_cfg_.moe_split_thresh < 999);
            if (use_split_r6 && ds_cfg_.use_moe_3way) {
                struct { uint32_t B, E, top_k, split_lo, mid_tile_off, hi_tile_off; } sbp{
                    B, ErnieConfig::NUM_EXPERTS, ErnieConfig::TOP_K,
                    (uint32_t)std::max(0, ds_cfg_.moe_split_thresh), 2048u, 4096u
                };
                bind_and_dispatch(ds_cfg_.use_moe_4sg_r8 ? pso_router_bkt_3way_r8_ : pso_router_bkt_3way_r7_,
                                  {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                                   s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                                   s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr,
                                   s_moe_ind_hi_gu_.gpu_addr, s_moe_ind_hi_dn_.gpu_addr,
                                   s_moe_ind_b2_gu_.gpu_addr, s_moe_ind_b2_dn_.gpu_addr},
                                  &sbp, sizeof(sbp), 1, 1, 1, 256);
            } else if (use_split_r6) {
                struct { uint32_t B, E, top_k, split_thresh, hi_tile_off; } sbp{
                    B, ErnieConfig::NUM_EXPERTS, ErnieConfig::TOP_K,
                    (uint32_t)std::max(0, ds_cfg_.moe_split_thresh), 2048u
                };
                bind_and_dispatch(pso_router_bkt_split_r6_,
                                  {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                                   s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                                   s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr,
                                   s_moe_ind_hi_gu_.gpu_addr, s_moe_ind_hi_dn_.gpu_addr},
                                  &sbp, sizeof(sbp), 1, 1, 1, 256);
            } else {
                struct { uint32_t B, E, top_k, n_tiles_x, tile_m; } fbp{
                    B, ErnieConfig::NUM_EXPERTS, ErnieConfig::TOP_K,
                    (uint32_t)(ErnieConfig::MOE_INTER >> 3), 32u
                };
                bind_and_dispatch(pso_router_bkt_r3_,
                                  {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                                   s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                                   s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr},
                                  &fbp, sizeof(fbp), 1, 1, 1, 256);
            }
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

        // 2. Router Top-10 (+ fused 1-TG 3-way/2-way buckets for B=12..96!) + shared w2 (parallel!)
        bool b5_15_ready = (B >= 5u && B <= 15u);
        bool use_3way_r7 = (ds_cfg_.use_moe_3way && B >= 12u && B <= ds_cfg_.moe_3way_max_b && ds_cfg_.moe_split_thresh < 999);
        bool use_split_r6 = (!use_3way_r7 && B >= 12u && B <= 96u && ds_cfg_.moe_split_thresh < 999);
        if (!b5_15_ready) {
            if (B >= 2u && B <= 96u) {
                if (use_3way_r7) {
                    struct { uint32_t B, E, top_k, split_lo, mid_tile_off, hi_tile_off; } sbp{
                        B, ErnieConfig::NUM_EXPERTS, ErnieConfig::TOP_K,
                        (uint32_t)std::max(0, ds_cfg_.moe_split_thresh), 2048u, 4096u
                    };
                    bind_and_dispatch(ds_cfg_.use_moe_4sg_r8 ? pso_router_bkt_3way_r8_ : pso_router_bkt_3way_r7_,
                                      {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                                       s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                       s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                                       s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr,
                                       s_moe_ind_hi_gu_.gpu_addr, s_moe_ind_hi_dn_.gpu_addr,
                                       s_moe_ind_b2_gu_.gpu_addr, s_moe_ind_b2_dn_.gpu_addr},
                                      &sbp, sizeof(sbp), 1, 1, 1, 256);
                } else if (use_split_r6) {
                    struct { uint32_t B, E, top_k, split_thresh, hi_tile_off; } sbp{
                        B, ErnieConfig::NUM_EXPERTS, ErnieConfig::TOP_K,
                        (uint32_t)std::max(0, ds_cfg_.moe_split_thresh), 2048u
                    };
                    bind_and_dispatch(pso_router_bkt_split_r6_,
                                      {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                                       s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                       s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                                       s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr,
                                       s_moe_ind_hi_gu_.gpu_addr, s_moe_ind_hi_dn_.gpu_addr},
                                      &sbp, sizeof(sbp), 1, 1, 1, 256);
                } else {
                    struct { uint32_t B, E, top_k, n_tiles_x, tile_m; } fbp{
                        B, ErnieConfig::NUM_EXPERTS, ErnieConfig::TOP_K,
                        (uint32_t)(ErnieConfig::MOE_INTER >> 3), 32u
                    };
                    bind_and_dispatch(pso_router_bkt_r3_,
                                      {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                                       s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                       s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                                       s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr},
                                      &fbp, sizeof(fbp), 1, 1, 1, 256);
                }
            } else {
                struct { uint32_t B, E, H, top_k; } rp{B, ErnieConfig::NUM_EXPERTS, ErnieConfig::H, ErnieConfig::TOP_K};
                bind_and_dispatch(pso_router_topk_,
                                  {s_router_scores_.gpu_addr, m.corr_bias.gpu_addr, m.scale_param.gpu_addr,
                                   s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr},
                                  &rp, sizeof(rp), B, 1, 1, 32);
            }
            encode_fp8_linear(s_shared_mid_.gpu_addr, m.sh_w2, s_shared_out_.gpu_addr, B);
            mm_enc_barrier(ctx_);
        }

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
        } else if (B <= 96u || use_3way_r7) {
            if (b5_15_ready) encode_fp8_linear(s_shared_mid_.gpu_addr, m.sh_w2, s_shared_out_.gpu_addr, B);
            if (use_3way_r7 && B > 96u) {
                struct { uint32_t total_slots, num_experts, split_lo, mid_tile_off, hi_tile_off; } bp{
                    B * ErnieConfig::TOP_K, ErnieConfig::NUM_EXPERTS,
                    (uint32_t)std::max(0, ds_cfg_.moe_split_thresh), 2048u, 4096u
                };
                bind_and_dispatch(ds_cfg_.use_moe_4sg_r8 ? pso_moe_bkt_3way_r8_ : pso_moe_bkt_3way_r7_,
                                  {s_exp_ids_.gpu_addr, s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                                   s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr,
                                   s_moe_ind_hi_gu_.gpu_addr, s_moe_ind_hi_dn_.gpu_addr,
                                   s_moe_ind_b2_gu_.gpu_addr, s_moe_ind_b2_dn_.gpu_addr},
                                  &bp, sizeof(bp), 1, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            struct { uint32_t top_k, N, K; } mp{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
            uint64_t mp_addr = mm_push_constants(ctx_, &mp, sizeof(mp));
            struct { uint32_t top_k, N, K, hi_tile_off; } np{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT, 2048u};
            uint64_t np_addr = (use_split_r6 || use_3way_r7) ? mm_push_constants(ctx_, &np, sizeof(np)) : 0ull;
            struct { uint32_t top_k, N, K, hi_tile_off; } b2p{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT, 4096u};
            uint64_t b2p_addr = use_3way_r7 ? mm_push_constants(ctx_, &b2p, sizeof(b2p)) : 0ull;

            if ((!use_split_r6 && !use_3way_r7) || ds_cfg_.moe_split_thresh > 0) {
                mm_enc_set_pipeline(ctx_, pso_moe_ver_gu_r3_);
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
            }
            if (use_split_r6 || use_3way_r7) {
                mm_enc_set_pipeline(ctx_, (ds_cfg_.moe_nax16_8k_r9 && B >= 97u && pso_moe_nax16_8k_r9_gu_) ? pso_moe_nax16_8k_r9_gu_ : pso_moe_nax16_db_gu_);
                mm_argtable_set_addr(at_, 0, s_latent_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, m.exp_w1_w.gpu_addr);
                mm_argtable_set_addr(at_, 5, m.exp_w1_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, m.exp_w3_w.gpu_addr);
                mm_argtable_set_addr(at_, 7, m.exp_w3_s.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 9, np_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_ind_hi_gu_.gpu_addr, 64, 1, 1);
            }
            if (use_3way_r7) {
                mm_enc_set_pipeline(ctx_, ds_cfg_.use_moe_4sg_r8 ? pso_moe_up_seg64_4sg_r8_ : pso_moe_up_seg64_u_r7_);
                mm_argtable_set_addr(at_, 0, s_latent_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, m.exp_w1_w.gpu_addr);
                mm_argtable_set_addr(at_, 5, m.exp_w1_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, m.exp_w3_w.gpu_addr);
                mm_argtable_set_addr(at_, 7, m.exp_w3_s.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 9, b2p_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_ind_b2_gu_.gpu_addr, ds_cfg_.use_moe_4sg_r8 ? 128u : 256u, 1, 1);
            }
            mm_enc_barrier(ctx_);

            if ((!use_split_r6 && !use_3way_r7) || ds_cfg_.moe_split_thresh > 0) {
                mm_enc_set_pipeline(ctx_, pso_moe_ver_dn_r3_);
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
            }
            if (use_split_r6 || use_3way_r7) {
                mm_enc_set_pipeline(ctx_, (ds_cfg_.moe_nax16_8k_r9 && B >= 97u && pso_moe_nax16_8k_r9_dn_) ? pso_moe_nax16_8k_r9_dn_ : pso_moe_nax16_db_dn_);
                mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, m.exp_w2_w.gpu_addr);
                mm_argtable_set_addr(at_, 5, m.exp_w2_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_moe_exp_out_.gpu_addr);
                mm_argtable_set_addr(at_, 7, np_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_ind_hi_dn_.gpu_addr, 64, 1, 1);
            }
            if (use_3way_r7) {
                mm_enc_set_pipeline(ctx_, ds_cfg_.use_moe_4sg_r8 ? pso_moe_dn_seg64_4sg_r8_ : pso_moe_dn_seg64_u_r7_);
                mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, m.exp_w2_w.gpu_addr);
                mm_argtable_set_addr(at_, 5, m.exp_w2_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_moe_exp_out_.gpu_addr);
                mm_argtable_set_addr(at_, 7, b2p_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg_indirect(ctx_, s_moe_ind_b2_dn_.gpu_addr, ds_cfg_.use_moe_4sg_r8 ? 128u : 256u, 1, 1);
            }
            mm_enc_barrier(ctx_);
        } else {
            // Direct-Gather BM=64 (B<=1600) / BM=128 (B>1600): R7 8-SG 17KB vs R8 4-SG 8.5KB (3-TG/core!)
            uint32_t total_slots = B * ErnieConfig::TOP_K;
            bool use_bm64 = (B <= 1600u) && !ds_cfg_.moe_r8_force_bm128;
            bool use_4sg_pf = (!use_bm64 && ds_cfg_.use_moe_4sg_pf_r8);
            struct { uint32_t total_slots, num_experts, tile_m; } bp{
                total_slots, ErnieConfig::NUM_EXPERTS, use_bm64 ? 64u : 128u
            };
            bind_and_dispatch(use_4sg_pf ? pso_moe_bkt128_4sg_r8_ : pso_moe_bkt128_r4_,
                              {s_exp_ids_.gpu_addr, s_moe_offsets_.gpu_addr, s_moe_sorted_.gpu_addr,
                               s_moe_tiles_.gpu_addr, s_moe_indirect_.gpu_addr, s_moe_indirect_dn_.gpu_addr},
                              &bp, sizeof(bp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);

            struct { uint32_t top_k, N, K; } mp{ErnieConfig::TOP_K, ErnieConfig::MOE_INTER, ErnieConfig::MOE_LATENT};
            uint64_t mp_addr = mm_push_constants(ctx_, &mp, sizeof(mp));

            mm_enc_set_pipeline(ctx_, use_bm64 ? pso_moe_up_seg64_r5_ : (use_4sg_pf ? pso_moe_up_seg128_4sg_r8_ : pso_moe_up_seg128_r4_));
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
            mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_.gpu_addr, use_4sg_pf ? 128u : 256u, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, use_bm64 ? pso_moe_dn_seg64_r5_ : (use_4sg_pf ? pso_moe_dn_seg128_4sg_r8_ : pso_moe_dn_seg128_r4_));
            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_moe_offsets_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_moe_sorted_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_moe_tiles_.gpu_addr);
            mm_argtable_set_addr(at_, 4, m.exp_w2_w.gpu_addr);
            mm_argtable_set_addr(at_, 5, m.exp_w2_s.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_moe_exp_out_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mp_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, s_moe_indirect_dn_.gpu_addr, use_4sg_pf ? 128u : 256u, 1, 1);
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
