#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "engine.hpp"

using namespace ernie;

static void print_layer_summary(const char* label, const uint16_t* hc_bf16, uint32_t tok_idx) {
    const uint16_t* p = hc_bf16 + (size_t)tok_idx * 4 * 4096;
    double ss = 0.0;
    for (size_t i = 0; i < 4 * 4096; ++i) {
        double v = bf16_to_f32(p[i]);
        ss += v * v;
    }
    printf("  %-18s norm=%.4f s0[:4]=[%.4f, %.4f, %.4f, %.4f]\n",
           label, std::sqrt(ss),
           bf16_to_f32(p[0]), bf16_to_f32(p[1]), bf16_to_f32(p[2]), bf16_to_f32(p[3]));
}

int main(int argc, char** argv) {
    std::string model_dir = "/Users/Shared/ai/models/baidu/ERNIE-5.5-Flash-Preview";
    std::string metallib  = "build/ernie.metallib";
    bool do_layers = false;
    bool do_dspark = false;
    bool do_prof_r2 = false;
    bool do_ab_r6 = false;
    bool do_ab_r7 = false;
    int gen_steps = 32;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) metallib = argv[++i];
        else if (std::strcmp(argv[i], "--layers") == 0) do_layers = true;
        else if (std::strcmp(argv[i], "--dspark") == 0) do_dspark = true;
        else if (std::strcmp(argv[i], "--profile-r2") == 0) do_prof_r2 = true;
        else if (std::strcmp(argv[i], "--ab-r6") == 0) do_ab_r6 = true;
        else if (std::strcmp(argv[i], "--ab-r7") == 0) do_ab_r7 = true;
        else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) gen_steps = std::atoi(argv[++i]);
    }

    ErnieEngine eng;
    if (!eng.init(model_dir, metallib, 20480u, do_dspark)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }

    // Exact 48-token "prose" prompt from /tmp/ernie55_golden_ref.npz
    // We read prompt_ids from stdin or file if provided, or use a quick helper binary file
    std::vector<int32_t> prompt_ids;
    FILE* fp = std::fopen("/tmp/ernie55_prompt_ids.bin", "rb");
    if (fp) {
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        prompt_ids.resize(sz / 4);
        std::fread(prompt_ids.data(), 4, prompt_ids.size(), fp);
        std::fclose(fp);
    } else {
        prompt_ids = {2, 7, 18492, 1401, 11};
    }

    printf("Prompt length: %zu\n", prompt_ids.size());

    if (do_layers) {
        for (int l : {0, 1, 7, 42}) {
            eng.reset_kv();
            eng.forward_tokens(prompt_ids.data(), (uint32_t)prompt_ids.size(), false, l);
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "prefill L%2d last:", l);
            print_layer_summary(lbl, eng.last_hc_bf16(), (uint32_t)prompt_ids.size() - 1u);
        }
    }

    eng.reset_kv();
    double t_pf0 = now_s();
    int32_t tok = eng.prefill(prompt_ids);
    double t_pf = now_s() - t_pf0;

    // Print top-5 logits after prefill
    const float* lg = eng.last_logits();
    std::vector<int32_t> idx(ErnieConfig::VOCAB_SIZE);
    for (int i = 0; i < ErnieConfig::VOCAB_SIZE; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    printf("Prefill %.1f ms -> top5: ", t_pf * 1000.0);
    for (int i = 0; i < 5; ++i) printf("(%d, %.4f) ", idx[i], lg[idx[i]]);
    printf("\n");

    std::vector<int32_t> gen;
    gen.push_back(tok);

    // Warmup 2 steps, then time remaining steps
    double t_dec_start = 0.0;
    double gpu_ms_sum = 0.0;
    int timed_steps = 0;
    for (int s = 0; s < gen_steps; ++s) {
        if (s == 2) t_dec_start = now_s();
        MMCommitTiming tm{};
        tok = eng.forward_tokens(&tok, 1u, true, -1, &tm);
        gen.push_back(tok);
        if (s >= 2) {
            gpu_ms_sum += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
            timed_steps++;
        }
    }
    double t_dec = now_s() - t_dec_start;

    printf("First %zu greedy tokens: [", std::min<size_t>(26, gen.size()));
    for (size_t i = 0; i < std::min<size_t>(26, gen.size()); ++i) {
        printf("%s%d", i ? ", " : "", gen[i]);
    }
    printf("]\n");
    printf("[AR DECODE] %d steps in %.3fs -> %.2f tok/s (wall %.2f ms/tok, gpu %.2f ms/tok)\n",
           timed_steps, t_dec, timed_steps / t_dec,
           (t_dec * 1000.0) / timed_steps, gpu_ms_sum / timed_steps);

    if (do_ab_r7 && eng.has_dspark()) {
        printf("\n=== R7 Move 37 Wave 1 A/B Sweep ===\n");
        // 1. Exact Token-Boundary Prefix Cache Parity Check (cold 4636 vs warm 4635 sharing 4625 tokens!)
        {
            std::vector<int32_t> p_cold(4636), p_warm(4635);
            for (int i = 0; i < 4636; ++i) p_cold[i] = prompt_ids[i % prompt_ids.size()];
            for (int i = 0; i < 4625; ++i) p_warm[i] = p_cold[i];
            for (int i = 4625; i < 4635; ++i) p_warm[i] = 1500 + (i - 4625) * 37;
            // Ground-truth cold prefill of p_warm (no cache!)
            int32_t gt_tok = eng.prefill(p_warm, true);
            float gt_top1 = eng.last_logits()[gt_tok];

            // Now cache p_cold via prefill_slot_cached, commit snapshot, then warm-prefill p_warm!
            uint64_t rng = 42;
            uint32_t c0 = 0, c1 = 0;
            double ms0 = 0.0, ms1 = 0.0;
            eng.prefill_slot_cached(0, p_cold, true, 0.0f, 1, 1.0f, rng, &c0, &ms0);
            eng.commit_pending_prefix_snapshot(0);
            int32_t wm_tok = eng.prefill_slot_cached(0, p_warm, true, 0.0f, 1, 1.0f, rng, &c1, &ms1);
            float wm_top1 = eng.last_logits()[gt_tok];
            printf("  [EXACT-PREFIX 4K] cold=%.1fms | warm=%.1fms (cached=%u/4635) | gt=(%d,%.4f) wm=(%d,%.4f) diff=%.5f -> %s\n",
                   ms0, ms1, c1, gt_tok, gt_top1, wm_tok, wm_top1, std::fabs(gt_top1 - wm_top1),
                   (gt_tok == wm_tok && std::fabs(gt_top1 - wm_top1) < 1e-3f) ? "EXACT PASS" : "MISMATCH");
            fflush(stdout);
        }

        // 2. A/B Matrix on T_verify(B) for B = 16, 24, 32, 40, 48, 64, 80, 96!
        // Also check exact L1 norm on B=540 (3way=0 vs 3way=1)!
        {
            std::vector<int32_t> p540(540);
            for (int i = 0; i < 540; ++i) p540[i] = prompt_ids[i % prompt_ids.size()];
            for (bool m3 : {false, true}) {
                eng.dspark_cfg().use_moe_3way = m3;
                eng.reset_kv();
                eng.forward_tokens(p540.data(), 540u, false, 1);
                char lbl[32];
                std::snprintf(lbl, sizeof(lbl), "L1 B=540 3w=%d:", (int)m3);
                print_layer_summary(lbl, eng.last_hc_bf16(), 539u);
            }
        }
        struct Cfg7 { const char* name; bool sk64; bool bm64; bool moe3; };
        Cfg7 cfgs[] = {
            {"R6-ctrl (sk64=0, 2way)",       false, false, false},
            {"R7-W1   (sk_m32, 3way)",       true,  false, true},
            {"R7-W2   (sk_bm64, 3way)",      true,  true,  true},
        };
        int32_t dtoks[96];
        for (int i = 0; i < 96; ++i) dtoks[i] = 2029 + i * 7;
        for (const auto& c : cfgs) {
            eng.dspark_cfg().use_sk64 = c.sk64;
            eng.dspark_cfg().sk_bm64 = c.bm64;
            eng.dspark_cfg().sk_min_n = 4096u;
            eng.dspark_cfg().use_moe_3way = c.moe3;
            eng.dspark_cfg().moe_split_thresh = 2;
            eng.reset_kv();
            int32_t ptok = eng.prefill(prompt_ids);
            float pt1 = eng.last_logits()[ptok];
            printf("  [%-28s] pf48=(%d,%.4f) | ", c.name, ptok, pt1);
            for (uint32_t bv : {16u, 24u, 32u, 40u, 48u, 64u, 80u, 96u}) {
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    eng.reset_kv();
                    eng.prefill(prompt_ids);
                    MMCommitTiming tm{};
                    eng.forward_tokens_slot(0, dtoks, bv, true, -1, &tm, false, false, false);
                    double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                    if (ms < best) best = ms;
                }
                printf("B%u=%.2f ", bv, best);
            }
            printf("\n");
            fflush(stdout);
        }

        // 3. Sweep c8/c16/c32 on R7-W2 (sk_bm64 + 3way) + exact parity check!
        eng.dspark_cfg().use_sk64 = true;
        eng.dspark_cfg().sk_bm64 = true;
        eng.dspark_cfg().sk_min_n = 4096u;
        eng.dspark_cfg().use_moe_3way = true;
        eng.dspark_cfg().moe_split_thresh = 2;
        eng.dspark_cfg().pf_chunk = 5120u;
        eng.dspark_cfg().c8_m_cap = 32;
        eng.dspark_cfg().c16_m_cap = 64;
        eng.dspark_cfg().c16_max_draft = 3;
        eng.dspark_cfg().c32_m_cap = 96;
        eng.dspark_cfg().c32_max_draft = 2;

        for (int ns : {8, 16, 32}) {
            eng.dspark_stats().reset();
            eng.bayes_pruner().reset();
            int32_t slots[32];
            const int32_t* ptrs[32];
            uint32_t lens[32];
            int32_t anchors[32] = {};
            float temps[32] = {};
            int32_t top_ks[32];
            float top_ps[32];
            uint64_t rngs[32];
            std::vector<int32_t> gens[32];
            for (int b = 0; b < ns; ++b) {
                slots[b] = b;
                ptrs[b] = prompt_ids.data();
                lens[b] = (uint32_t)prompt_ids.size();
                top_ks[b] = 1; top_ps[b] = 1.0f; rngs[b] = (uint64_t)(b + 1);
            }
            double t_pf0 = now_s();
            eng.prefill_batch_cold(slots, ptrs, lens, (uint32_t)ns, true, temps, top_ks, top_ps, rngs, anchors);
            double pf_ms = (now_s() - t_pf0) * 1000.0;
            for (int b = 0; b < ns; ++b) gens[b].push_back(anchors[b]);

            int cycs = (ns == 32) ? 15 : 20;
            double t0 = now_s();
            int total_new = 0;
            for (int cyc = 0; cyc < cycs; ++cyc) {
                int32_t em[256], cnts[32], new_anc[32];
                eng.dspark_batch_step_adaptive(slots, anchors, temps, top_ks, top_ps, rngs, (uint32_t)ns, em, cnts, new_anc);
                for (int b = 0; b < ns; ++b) {
                    for (int j = 0; j < cnts[b]; ++j) gens[b].push_back(em[b * 8 + j]);
                    total_new += cnts[b];
                    anchors[b] = new_anc[b];
                }
            }
            double dt = now_s() - t0;
            int worst_diff = -1;
            for (int b = 0; b < ns; ++b) {
                int cn = std::min<int>((int)gen.size(), (int)gens[b].size());
                for (int i = 0; i < cn; ++i) if (gen[i] != gens[b][i]) { worst_diff = i; break; }
            }
            const auto& st = eng.dspark_stats();
            printf("  [R7W2 c%2d T=0.0] diff=%2d | pf=%.1fms | %6.2f agg tok/s | emit=%.2f/slot acc=%.1f%% | dft=%.2fms ver=%.2fms\n",
                   ns, worst_diff, pf_ms, (double)total_new / dt,
                   (double)total_new / (double)(ns * cycs), st.accept_pct(),
                   st.draft_ms / cycs, st.verify_ms / cycs);
            fflush(stdout);
        }
        return 0;
    }

    if (do_ab_r6 && eng.has_dspark()) {
        printf("\n=== R6 Move 37 A/B Sweep: Count-Split nax16_db MoE + c4/c8/c16 ===\n");
        // First compare Layer-1 single-layer MoE output norm: ver_r3 (999) vs nax16_db (0)
        for (int thresh : {999, 2, 1, 0}) {
            eng.dspark_cfg().moe_split_thresh = thresh;
            eng.reset_kv();
            eng.forward_tokens(prompt_ids.data(), (uint32_t)prompt_ids.size(), false, 1);
            char lbl[40];
            std::snprintf(lbl, sizeof(lbl), "L1 thresh=%3d:", thresh);
            print_layer_summary(lbl, eng.last_hc_bf16(), (uint32_t)prompt_ids.size() - 1u);
        }
        for (int thresh : {999, 2, 1, 0}) {
            eng.dspark_cfg().moe_split_thresh = thresh;
            // 1. Exact prefill logit parity check (48-tok prompt -> B=48 goes through B<=96 path!)
            eng.reset_kv();
            int32_t ptok = eng.prefill(prompt_ids);
            const float* plg = eng.last_logits();
            printf("  [split_thresh=%3d] pf48 top1=(%d, %.4f) | ", thresh, ptok, plg[ptok]);

            // 2. Measure T_verify(B) for B = 7, 16, 20, 24, 32, 48, 64
            uint32_t saved_seq = eng.seq_len(0);
            int32_t dtoks[64];
            for (int i = 0; i < 64; ++i) dtoks[i] = 2029 + i * 7;
            for (uint32_t bv : {7u, 16u, 20u, 24u, 32u, 48u, 64u}) {
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    eng.reset_kv();
                    eng.prefill(prompt_ids);
                    MMCommitTiming tm{};
                    eng.forward_tokens_slot(0, dtoks, bv, true, -1, &tm, false, false, false);
                    double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                    if (ms < best) best = ms;
                }
                printf("B%u=%.2f ", bv, best);
            }
            (void)saved_seq;
            printf("\n");
            fflush(stdout);
        }

        // Now sweep c4, c8, c16 with best split_thresh (999 vs 2 vs 1)!
        for (int thresh : {999, 2, 1}) {
            eng.dspark_cfg().moe_split_thresh = thresh;
            eng.dspark_cfg().use_q8_draft = true;
            eng.dspark_cfg().adaptive_prune = true;
            eng.dspark_cfg().c4_max_draft = 4;
            eng.dspark_cfg().c4_m_cap = 24;
            eng.dspark_cfg().c8_m_cap = 32;
            eng.dspark_cfg().c16_m_cap = 48;
            eng.dspark_cfg().c16_max_draft = 2;

            for (int ns : {4, 8, 16}) {
                eng.dspark_stats().reset();
                eng.bayes_pruner().reset();
                int32_t slots[16];
                const int32_t* ptrs[16];
                uint32_t lens[16];
                int32_t anchors[16] = {};
                float temps[16] = {};
                int32_t top_ks[16];
                float top_ps[16];
                uint64_t rngs[16];
                std::vector<int32_t> gens[16];
                for (int b = 0; b < ns; ++b) {
                    slots[b] = b;
                    ptrs[b] = prompt_ids.data();
                    lens[b] = (uint32_t)prompt_ids.size();
                    top_ks[b] = 1; top_ps[b] = 1.0f; rngs[b] = (uint64_t)(b + 1);
                }
                double t_pf0 = now_s();
                eng.prefill_batch_cold(slots, ptrs, lens, (uint32_t)ns, true, temps, top_ks, top_ps, rngs, anchors);
                double pf_ms = (now_s() - t_pf0) * 1000.0;
                for (int b = 0; b < ns; ++b) gens[b].push_back(anchors[b]);

                int cycs = (ns == 16) ? 20 : 25;
                double t0 = now_s();
                int total_new = 0;
                for (int cyc = 0; cyc < cycs; ++cyc) {
                    int32_t em[128], cnts[16], new_anc[16];
                    eng.dspark_batch_step_adaptive(slots, anchors, temps, top_ks, top_ps, rngs, (uint32_t)ns, em, cnts, new_anc);
                    for (int b = 0; b < ns; ++b) {
                        for (int j = 0; j < cnts[b]; ++j) gens[b].push_back(em[b * 8 + j]);
                        total_new += cnts[b];
                        anchors[b] = new_anc[b];
                    }
                }
                double dt = now_s() - t0;
                int worst_diff = -1;
                for (int b = 0; b < ns; ++b) {
                    int cn = std::min<int>((int)gen.size(), (int)gens[b].size());
                    for (int i = 0; i < cn; ++i) if (gen[i] != gens[b][i]) { worst_diff = i; break; }
                }
                const auto& st = eng.dspark_stats();
                printf("  [thresh=%3d c%2d T=0.0] diff=%2d | pf=%.1fms | %6.2f agg tok/s | emit=%.2f/slot acc=%.1f%% | dft=%.2fms ver=%.2fms\n",
                       thresh, ns, worst_diff, pf_ms, (double)total_new / dt,
                       (double)total_new / (double)(ns * cycs), st.accept_pct(),
                       st.draft_ms / cycs, st.verify_ms / cycs);
                fflush(stdout);
            }
        }
        return 0;
    }

    if (do_dspark && eng.has_dspark()) {
        struct CfgTest { const char* name; bool q8; bool prune; int blk; float temp; };
        CfgTest tests[] = {
            {"BF16 fixed K=6 T=0.0",   false, false, 7, 0.0f},
            {"Q8_0 fixed K=6 T=0.0",   true,  false, 7, 0.0f},
            {"Q8_0 Bayes K<=6 T=0.0",  true,  true,  7, 0.0f},
            {"Q8_0 fixed K=6 T=0.6",   true,  false, 7, 0.6f},
            {"Q8_0 Bayes K<=6 T=0.6",  true,  true,  7, 0.6f},
        };
        for (const auto& ct : tests) {
            eng.dspark_cfg().sample_from_anchor = true;
            eng.dspark_cfg().use_multimax = false;
            eng.dspark_cfg().use_markov = true;
            eng.dspark_cfg().use_q8_draft = ct.q8;
            eng.dspark_cfg().adaptive_prune = ct.prune;
            eng.dspark_cfg().rope_base = 8000000.0f;
            eng.dspark_cfg().window_size = 128u;
            eng.dspark_cfg().block_size = ct.blk;
            eng.dspark_stats().reset();
            eng.bayes_pruner().reset();

            int32_t anc = eng.prefill(prompt_ids, true);
            std::vector<int32_t> ds_gen;
            ds_gen.push_back(anc);
            uint64_t rng = 0x123456789ABCDEF0ull;
            double t0 = now_s();
            while ((int)ds_gen.size() < 192) {
                anc = eng.dspark_step_slot(0, anc, ct.temp, ct.temp > 0.0f ? 20 : 0, 0.95f, rng, ds_gen);
            }
            double dt = now_s() - t0;
            int n_new = (int)ds_gen.size() - 1;
            int first_diff = -1;
            if (ct.temp <= 0.0f) {
                int check_n = std::min<int>((int)gen.size(), (int)ds_gen.size());
                for (int i = 0; i < check_n; ++i) {
                    if (gen[i] != ds_gen[i]) { first_diff = i; break; }
                }
            }
            const auto& st = eng.dspark_stats();
            printf("  [DSPARK %-22s] first_diff=%2d | %6.2f tok/s | emit=%.2f/cyc prop=%.2f acc=%.1f%% | draft=%.2fms ver=%.2fms (tree=%llu/%llu br1=%llu)\n",
                   ct.name, first_diff, n_new / dt, st.mean_emit(),
                   st.cycles ? (double)st.proposed / st.cycles : 0.0, st.accept_pct(),
                   st.draft_ms / st.cycles, st.verify_ms / st.cycles, (unsigned long long)st.tree_cycles, (unsigned long long)st.cycles, (unsigned long long)st.br1_wins);
        }

        // Test c4 Adaptive Batched DSpark (4 concurrent streams!) with exact parity vs AR!
        for (int m_cap : {12, 16, 20, 24}) {
            eng.dspark_cfg().use_q8_draft = true;
            eng.dspark_cfg().adaptive_prune = true;
            eng.dspark_cfg().c4_max_draft = 4;
            eng.dspark_cfg().c4_m_cap = m_cap;
            eng.dspark_stats().reset();
            eng.bayes_pruner().reset();

            int32_t slots[4] = {0, 1, 2, 3};
            int32_t anchors[4];
            float temps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int32_t top_ks[4] = {1, 1, 1, 1};
            float top_ps[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            uint64_t rngs[4] = {1, 2, 3, 4};
            std::vector<int32_t> gens[4];
            for (int b = 0; b < 4; ++b) {
                eng.reset_slot(b);
                uint32_t dummy_c = 0;
                double dummy_ms = 0.0;
                anchors[b] = eng.prefill_slot_cached(b, prompt_ids, true, 0.0f, 1, 1.0f, rngs[b], &dummy_c, &dummy_ms);
                gens[b].push_back(anchors[b]);
            }
            double t0 = now_s();
            int total_new = 0;
            for (int cyc = 0; cyc < 40; ++cyc) {
                int32_t em[32], cnts[4], new_anc[4];
                eng.dspark_batch_step_adaptive(slots, anchors, temps, top_ks, top_ps, rngs, 4u, em, cnts, new_anc);
                for (int b = 0; b < 4; ++b) {
                    for (int j = 0; j < cnts[b]; ++j) gens[b].push_back(em[b * 8 + j]);
                    total_new += cnts[b];
                    anchors[b] = new_anc[b];
                }
            }
            double dt = now_s() - t0;
            int worst_diff = -1;
            for (int b = 0; b < 4; ++b) {
                int cn = std::min<int>((int)gen.size(), (int)gens[b].size());
                for (int i = 0; i < cn; ++i) if (gen[i] != gens[b][i]) { worst_diff = i; break; }
            }
            const auto& st = eng.dspark_stats();
            printf("  [c4 ADAPTIVE m_cap=%2d T=0.0] first_diff=%2d | %6.2f agg tok/s | emit=%.2f/slot/cyc acc=%.1f%% | draft=%.2fms ver=%.2fms\n",
                   m_cap, worst_diff, (double)total_new / dt,
                   (double)total_new / 160.0, st.accept_pct(),
                   st.draft_ms / 40.0, st.verify_ms / 40.0);
        }

        // Test c8 Adaptive Batched DSpark (8 lazy slots!) + Multi-Slot Cold Burst Prefill!
        for (int m_cap : {24, 28, 32}) {
            eng.dspark_cfg().use_q8_draft = true;
            eng.dspark_cfg().adaptive_prune = true;
            eng.dspark_cfg().c4_max_draft = 4;
            eng.dspark_cfg().c8_m_cap = m_cap;
            eng.dspark_stats().reset();
            eng.bayes_pruner().reset();

            int32_t slots[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            const int32_t* ptrs[8];
            uint32_t lens[8];
            int32_t anchors[8] = {};
            float temps[8] = {};
            int32_t top_ks[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            float top_ps[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
            uint64_t rngs[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            std::vector<int32_t> gens[8];
            for (int b = 0; b < 8; ++b) {
                ptrs[b] = prompt_ids.data();
                lens[b] = (uint32_t)prompt_ids.size();
            }
            double t_pf0 = now_s();
            eng.prefill_batch_cold(slots, ptrs, lens, 8u, true, temps, top_ks, top_ps, rngs, anchors);
            double pf_ms = (now_s() - t_pf0) * 1000.0;
            for (int b = 0; b < 8; ++b) gens[b].push_back(anchors[b]);

            double t0 = now_s();
            int total_new = 0;
            for (int cyc = 0; cyc < 30; ++cyc) {
                int32_t em[64], cnts[8], new_anc[8];
                eng.dspark_batch_step_adaptive(slots, anchors, temps, top_ks, top_ps, rngs, 8u, em, cnts, new_anc);
                for (int b = 0; b < 8; ++b) {
                    for (int j = 0; j < cnts[b]; ++j) gens[b].push_back(em[b * 8 + j]);
                    total_new += cnts[b];
                    anchors[b] = new_anc[b];
                }
            }
            double dt = now_s() - t0;
            int worst_diff = -1;
            for (int b = 0; b < 8; ++b) {
                int cn = std::min<int>((int)gen.size(), (int)gens[b].size());
                for (int i = 0; i < cn; ++i) if (gen[i] != gens[b][i]) { worst_diff = i; break; }
            }
            const auto& st = eng.dspark_stats();
            printf("  [c8 ADAPTIVE m_cap=%2d T=0.0] first_diff=%2d | pf8=%.1fms | %6.2f agg tok/s | emit=%.2f/slot/cyc acc=%.1f%% | draft=%.2fms ver=%.2fms\n",
                   m_cap, worst_diff, pf_ms, (double)total_new / dt,
                   (double)total_new / 240.0, st.accept_pct(),
                   st.draft_ms / 30.0, st.verify_ms / 30.0);
        }
        eng.profile_verify_b7();
        if (do_prof_r2) {
            eng.profile_r2_all();
            // Also measure 4K (4096 & 4636) and 16K (16384 & 18604) cold prefill + exact 16K logit check!
            for (int plen : {4096, 4636, 16384}) {
                std::vector<int32_t> pf(plen);
                for (int i = 0; i < plen; ++i) pf[i] = prompt_ids[i % prompt_ids.size()];
                double t0 = now_s();
                int32_t ptok = eng.prefill(pf);
                double dt = now_s() - t0;
                printf("[%5d PREFILL] %.3fs -> %.1f tok/s (next_tok=%d)\n", plen, dt, (double)plen / dt, ptok);
            }
        }
        return 0;
    }
    if (do_prof_r2) {
        eng.profile_r2_all();
        // Also measure 4K and 16K cold prefill!
        for (int plen : {4096, 16384}) {
            std::vector<int32_t> pf(plen);
            for (int i = 0; i < plen; ++i) pf[i] = prompt_ids[i % prompt_ids.size()];
            double t0 = now_s();
            eng.prefill(pf);
            double dt = now_s() - t0;
            printf("[%dK PREFILL] %d tok in %.3fs -> %.1f tok/s\n", plen / 1024, plen, dt, (double)plen / dt);
        }
        return 0;
    }

    // Measure B=7 verify pass time (exact DSpark block_size=7 target verify!)
    {
        int32_t v_ids[7] = {2029, 4481, 1543, 19008, 1583, 1461, 13028};
        double best_v = 1e9;
        for (int r = 0; r < 5; ++r) {
            eng.reset_kv();
            eng.forward_tokens(prompt_ids.data(), (uint32_t)prompt_ids.size(), false);
            MMCommitTiming tm{};
            double t0 = now_s();
            eng.forward_tokens(v_ids, 7u, true, -1, &tm);
            double ms = (now_s() - t0) * 1000.0;
            if (ms < best_v) best_v = ms;
        }
        printf("[B=7 VERIFY] best wall = %.2f ms (if 4.5 tok/cyc -> %.1f tok/s, 5.5 tok/cyc -> %.1f tok/s)\n",
               best_v, 4500.0 / (best_v + 4.0), 5500.0 / (best_v + 4.0));
    }

    // Measure 4096-token cold prefill throughput!
    {
        std::vector<int32_t> pf4k(4096);
        for (int i = 0; i < 4096; ++i) pf4k[i] = prompt_ids[i % prompt_ids.size()];
        double t0 = now_s();
        eng.prefill(pf4k);
        double dt = now_s() - t0;
        printf("[4K PREFILL] 4096 tok in %.3fs -> %.1f tok/s\n", dt, 4096.0 / dt);
    }
    return 0;
}
