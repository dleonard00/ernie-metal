#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "engine.hpp"

namespace {

struct SlotRuntime {
    bool active = false;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
};

struct ErnieHandle {
    ernie::ErnieEngine eng;
    SlotRuntime rt[ernie::ErnieEngine::MAX_SLOTS];
};

} // namespace

extern "C" {

void* ernie_create(const char* model_dir, const char* metallib_path, uint32_t max_ctx, int32_t load_dspark) {
    auto* h = new ErnieHandle();
    if (!h->eng.init(model_dir, metallib_path, max_ctx, load_dspark != 0, ernie::ErnieEngine::MAX_SLOTS)) {
        delete h;
        return nullptr;
    }
    return h;
}

void ernie_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<ErnieHandle*>(handle);
}

int32_t ernie_slot_prefill(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_tokens_out, double* prefill_ms_out, int32_t* first_tok_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)ernie::ErnieEngine::MAX_SLOTS || prompt_len == 0) return -1;
    auto* h = static_cast<ErnieHandle*>(handle);
    if (prompt_len >= h->eng.max_ctx()) {
        fprintf(stderr, "[c_api] prompt_len=%u >= max_ctx=%u\n", prompt_len, h->eng.max_ctx());
        return -2;
    }
    auto& r = h->rt[slot];
    r.active = true;
    r.temp = temp;
    r.top_k = top_k;
    r.top_p = top_p;
    r.rng = seed ? seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)prompt_len);

    std::vector<int32_t> prompt(prompt_ids, prompt_ids + prompt_len);
    uint32_t cached = 0;
    double pms = 0.0;
    int32_t first_tok = h->eng.prefill_slot_cached(
        slot, prompt, h->eng.has_dspark(), temp, top_k, top_p, r.rng, &cached, &pms
    );
    r.cur_tok = first_tok;
    if (cached_tokens_out) *cached_tokens_out = cached;
    if (prefill_ms_out) *prefill_ms_out = pms;
    if (first_tok_out) *first_tok_out = first_tok;
    return 0;
}

int32_t ernie_prefill_batch_cold(
    void* handle, const int32_t* slots,
    const int32_t* flat_prompts, const uint32_t* lens, int32_t B_slots,
    const float* temps, const int32_t* top_ks, const float* top_ps, const uint64_t* seeds,
    int32_t* first_toks_out
) {
    if (!handle || B_slots <= 0 || B_slots > (int32_t)ernie::ErnieEngine::MAX_SLOTS) return -1;
    auto* h = static_cast<ErnieHandle*>(handle);
    const int32_t* ptrs[ernie::ErnieEngine::MAX_SLOTS];
    uint64_t rngs[ernie::ErnieEngine::MAX_SLOTS];
    uint32_t off = 0u;
    for (int i = 0; i < B_slots; ++i) {
        int s = slots[i];
        if (s < 0 || s >= (int)ernie::ErnieEngine::MAX_SLOTS || lens[i] == 0u || lens[i] >= h->eng.max_ctx()) return -2;
        ptrs[i] = flat_prompts + off;
        off += lens[i];
        auto& r = h->rt[s];
        r.active = true;
        r.temp = temps[i];
        r.top_k = top_ks[i];
        r.top_p = top_ps[i];
        r.rng = seeds[i] ? seeds[i] : (0x9E3779B97F4A7C15ull ^ (uint64_t)lens[i] ^ ((uint64_t)s << 32));
        rngs[i] = r.rng;
    }
    if (!h->eng.prefill_batch_cold(slots, ptrs, lens, (uint32_t)B_slots, h->eng.has_dspark(),
                                   temps, top_ks, top_ps, rngs, first_toks_out)) {
        return -3;
    }
    for (int i = 0; i < B_slots; ++i) {
        int s = slots[i];
        h->rt[s].cur_tok = first_toks_out[i];
        h->rt[s].rng = rngs[i];
    }
    return 0;
}

void ernie_slot_save_prefix(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)ernie::ErnieEngine::MAX_SLOTS) return;
    static_cast<ErnieHandle*>(handle)->eng.commit_pending_prefix_snapshot(slot);
}

void ernie_slot_release(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)ernie::ErnieEngine::MAX_SLOTS) return;
    auto* h = static_cast<ErnieHandle*>(handle);
    h->rt[slot].active = false;
}

// Single-slot c1 step: uses 100% lossless 3-layer DSpark (K=6) for BOTH T=0.0 and T>0.0!
int32_t ernie_step_c1(
    void* handle, int32_t slot, int32_t rem_tokens,
    int32_t* emitted_out, int32_t* emitted_cnt_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)ernie::ErnieEngine::MAX_SLOTS) return -1;
    auto* h = static_cast<ErnieHandle*>(handle);
    auto& eng = h->eng;
    auto& r = h->rt[slot];
    *emitted_cnt_out = 0;
    if (rem_tokens <= 0) return 0;

    uint32_t room = (eng.seq_len(slot) + 1u < eng.max_ctx()) ? (eng.max_ctx() - eng.seq_len(slot) - 1u) : 0u;
    if (room == 0u) return -3;

    if (eng.has_dspark() && eng.dspark_cfg().enabled && rem_tokens >= 2 && room >= 8u) {
        std::vector<int32_t> em;
        em.reserve(8);
        int32_t bonus = eng.dspark_step_slot(slot, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, em);
        int cnt = std::min<int>((int)em.size(), rem_tokens);
        for (int i = 0; i < cnt; ++i) emitted_out[i] = em[i];
        *emitted_cnt_out = cnt;
        r.cur_tok = bonus;
        return 0;
    }

    int32_t nxt = eng.forward_tokens_slot(slot, &r.cur_tok, 1u, true, -1, nullptr, false,
                                          eng.has_dspark(), eng.has_dspark());
    if (r.temp > 0.0f) {
        auto dist = ernie::ErnieEngine::build_filtered_dist(
            eng.last_logits(0), ernie::ErnieConfig::VOCAB_SIZE, r.temp, r.top_k, r.top_p
        );
        nxt = ernie::ErnieEngine::sample_dist(dist, r.rng);
    }
    r.cur_tok = nxt;
    emitted_out[0] = nxt;
    *emitted_cnt_out = 1;
    return 0;
}

// Multi-slot c2..c4 Adaptive Batched Decode with Multi-Stream Marginal-Cost Bayes-Optimal R* DSpark!
// emitted_out has stride 8 per slot: emitted_out[i*8 + 0..cnts_out[i]-1]
int32_t ernie_step_batch(
    void* handle, const int32_t* slot_ids, int32_t B,
    int32_t* emitted_out, int32_t* cnts_out
) {
    if (!handle || B <= 0 || B > (int32_t)ernie::ErnieEngine::MAX_SLOTS) return -1;
    auto* h = static_cast<ErnieHandle*>(handle);
    auto& eng = h->eng;

    int32_t anchors[ernie::ErnieEngine::MAX_SLOTS];
    float temps[ernie::ErnieEngine::MAX_SLOTS];
    int32_t top_ks[ernie::ErnieEngine::MAX_SLOTS];
    float top_ps[ernie::ErnieEngine::MAX_SLOTS];
    uint64_t rngs[ernie::ErnieEngine::MAX_SLOTS];
    bool can_dspark = eng.has_dspark() && eng.dspark_cfg().enabled;

    for (int i = 0; i < B; ++i) {
        int s = slot_ids[i];
        if (s < 0 || s >= (int)ernie::ErnieEngine::MAX_SLOTS) return -1;
        if (eng.seq_len(s) + 1u >= eng.max_ctx()) return -3;
        if (eng.seq_len(s) + 6u >= eng.max_ctx()) can_dspark = false;
        anchors[i] = h->rt[s].cur_tok;
        temps[i]   = h->rt[s].temp;
        top_ks[i]  = h->rt[s].top_k;
        top_ps[i]  = h->rt[s].top_p;
        rngs[i]    = h->rt[s].rng;
    }

    if (can_dspark) {
        int32_t new_anchors[ernie::ErnieEngine::MAX_SLOTS] = {};
        eng.dspark_batch_step_adaptive(slot_ids, anchors, temps, top_ks, top_ps, rngs, (uint32_t)B,
                                       emitted_out, cnts_out, new_anchors);
        for (int i = 0; i < B; ++i) {
            int s = slot_ids[i];
            h->rt[s].cur_tok = new_anchors[i];
            h->rt[s].rng = rngs[i];
        }
        return 0;
    }

    int32_t argmax_ids[ernie::ErnieEngine::MAX_SLOTS] = {};
    eng.forward_batch_decode(slot_ids, anchors, (uint32_t)B, argmax_ids, nullptr);
    for (int i = 0; i < B; ++i) {
        int s = slot_ids[i];
        auto& r = h->rt[s];
        int32_t nxt = argmax_ids[i];
        if (r.temp > 0.0f) {
            auto dist = ernie::ErnieEngine::build_filtered_dist(
                eng.last_logits((uint32_t)i), ernie::ErnieConfig::VOCAB_SIZE, r.temp, r.top_k, r.top_p
            );
            nxt = ernie::ErnieEngine::sample_dist(dist, r.rng);
        }
        r.cur_tok = nxt;
        emitted_out[i * 8] = nxt;
        cnts_out[i] = 1;
    }
    return 0;
}

void ernie_get_dspark_stats(void* handle, uint64_t* cycles, uint64_t* proposed, uint64_t* accepted, uint64_t* emitted) {
    if (!handle) return;
    const auto& st = static_cast<ErnieHandle*>(handle)->eng.dspark_stats();
    if (cycles) *cycles = st.cycles;
    if (proposed) *proposed = st.proposed;
    if (accepted) *accepted = st.accepted;
    if (emitted) *emitted = st.emitted;
}

} // extern "C"
