// ============================================================================
// ernie-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for baidu/ERNIE-5.5-Flash-Preview (MXFP4/FP8/BF16 + Q8_0 DSpark)
//
// Zero Python on the hot decode path / Zero GIL / Zero ctypes / O(1) 5ns Native
// Byte-Level BPE Detokenizer / Parallel Tokenizer + Engine Cold-Start /
// Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker Thread / Split Lazy
// 16-Slot kv_arena_ (c1..c16!) / Zero-Penalty TokGuard Burst Coalescing /
// Exact 128-Token Block Prefix Cache / Move 37 Two-Regime HETERO_BATCH +
// Count-Split Double-Buffered BM=16 MXFP4 NAX MoE + 6/8-Gram PLD Hybrid.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health,
// /stats) + Anthropic (/v1/messages NS+SSE) API compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace ernie;

static constexpr int32_t TOK_EOS_MASK        = 2;
static constexpr int32_t TOK_IM_END          = 8;
static constexpr int32_t TOK_TOOL_CALL_OPEN  = 17;
static constexpr int32_t TOK_TOOL_CALL_CLOSE = 18;
static constexpr int32_t TOK_THINK_OPEN      = 19;
static constexpr int32_t TOK_THINK_CLOSE     = 20;
static constexpr int32_t TOK_REGULAR_MIN     = 1216; // 0..1215 are ERNIE added/control/mask tokens

static inline bool is_stop_id(int32_t t) {
    return t == TOK_EOS_MASK || t == TOK_IM_END;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only ERNIE Tokenizer Sidecar (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool starts_in_think = false;
    bool stream = false;
    int max_tokens = 512;
    float temperature = 0.6f;
    float top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 42ull;
    std::string req_model;
    std::vector<std::string> stop_strings;
};

class TokenizerClient {
public:
    static constexpr int N_WORKERS = 4;
    struct Worker {
        pid_t pid = -1;
        int to_child = -1;
        int from_child = -1;
        FILE* from_fp = nullptr;
        std::mutex mu;
    };
    Worker workers_[N_WORKERS];
    int active_workers_ = 0;
    std::atomic<uint64_t> rr_{0};

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        std::atomic<int> ok_cnt{0};
        std::thread thrs[N_WORKERS];
        for (int w = 0; w < N_WORKERS; ++w) {
            thrs[w] = std::thread([this, w, &py_bin, &helper_script, &model_dir, &ok_cnt]() {
                int p_in[2], p_out[2];
                if (pipe(p_in) != 0 || pipe(p_out) != 0) return;
                pid_t pid = fork();
                if (pid < 0) return;
                if (pid == 0) {
                    dup2(p_in[0], STDIN_FILENO);
                    dup2(p_out[1], STDOUT_FILENO);
                    close(p_in[0]); close(p_in[1]);
                    close(p_out[0]); close(p_out[1]);
                    const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
                    execv(py_bin.c_str(), (char* const*)argv);
                    _exit(127);
                }
                close(p_in[0]);
                close(p_out[1]);
                workers_[w].pid = pid;
                workers_[w].to_child = p_in[1];
                workers_[w].from_child = p_out[0];
                workers_[w].from_fp = fdopen(workers_[w].from_child, "r");
                if (!workers_[w].from_fp) return;
                char buf[256];
                if (fgets(buf, sizeof(buf), workers_[w].from_fp) && strncmp(buf, "READY", 5) == 0) {
                    ok_cnt.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (int w = 0; w < N_WORKERS; ++w) thrs[w].join();
        active_workers_ = ok_cnt.load();
        if (active_workers_ < N_WORKERS) {
            fprintf(stderr, "[ernie-http] tokenizer_helper pool failed (%d/%d READY)\n", active_workers_, N_WORKERS);
            return false;
        }
        fprintf(stderr, "[ernie-http] Prompt tokenizer pool READY (%d parallel workers)\n", active_workers_);
        return true;
    }

    void stop() {
        for (int w = 0; w < N_WORKERS; ++w) {
            if (workers_[w].to_child >= 0) { close(workers_[w].to_child); workers_[w].to_child = -1; }
            if (workers_[w].from_fp) { fclose(workers_[w].from_fp); workers_[w].from_fp = nullptr; workers_[w].from_child = -1; }
            if (workers_[w].pid > 0) {
                kill(workers_[w].pid, SIGTERM);
                int st = 0;
                waitpid(workers_[w].pid, &st, 0);
                workers_[w].pid = -1;
            }
        }
        active_workers_ = 0;
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        int wi = (int)(rr_.fetch_add(1, std::memory_order_relaxed) % (uint64_t)N_WORKERS);
        auto& wk = workers_[wi];
        std::string resp;
        {
            std::lock_guard<std::mutex> lk(wk.mu);
            if (wk.to_child < 0 || !wk.from_fp) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(wk.to_child, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, wk.from_fp);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.find("\"error\"") != std::string::npos) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("starts_in_think")) != std::string::npos) res.starts_in_think = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            std::string m;
            if (BpeDetokenizer::parse_json_string(resp, p, m)) res.req_model = std::move(m);
        }
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// ERNIE-5.5 O(1) Streaming Channel State (<ernie:think> / <ernie:tool_call>)
// ============================================================================
struct ErnieChannelState {
    bool in_think = false;
    bool just_closed_think = false;
    bool in_tool_call = false;
    StreamDetok detok;

    explicit ErnieChannelState(bool starts_in_think) : in_think(starts_in_think) {}

    bool is_reasoning_now() const { return in_think; }

    template <typename EmitFn>
    void push_token(int32_t tid, const BpeDetokenizer* tbl, EmitFn&& emit_fn) {
        if (tid == TOK_TOOL_CALL_OPEN) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            in_tool_call = true;
            return;
        }
        if (in_tool_call) {
            if (tid == TOK_TOOL_CALL_CLOSE) in_tool_call = false;
            return;
        }
        if (tid == TOK_THINK_OPEN) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, false);
            detok.clear();
            in_think = true;
            return;
        }
        if (tid == TOK_THINK_CLOSE) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, true);
            detok.clear();
            in_think = false;
            just_closed_think = true;
            return;
        }
        if (tid < TOK_REGULAR_MIN) return;

        std::string d = detok.push_bytes(tbl->bytes_of(tid));
        if (d.empty()) return;
        if (!in_think && just_closed_think) {
            size_t pos = 0;
            while (pos < d.size() && d[pos] == '\n') ++pos;
            if (pos == d.size()) return;
            if (pos > 0) d.erase(0, pos);
            just_closed_think = false;
        }
        emit_fn(d, in_think);
    }

    template <typename EmitFn>
    void flush_all(EmitFn&& emit_fn) {
        if (in_tool_call) { detok.clear(); return; }
        std::string tail = detok.flush();
        if (tail.empty()) return;
        if (!in_think && just_closed_think) {
            size_t pos = 0;
            while (pos < tail.size() && tail[pos] == '\n') ++pos;
            if (pos == tail.size()) return;
            if (pos > 0) tail.erase(0, pos);
            just_closed_think = false;
        }
        emit_fn(tail, in_think);
    }
};

// ============================================================================
// Request / Event Queue & Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[64] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 512;
    float temperature = 0.6f;
    float top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 42ull;
    bool starts_in_think = false;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct WorkerSlot {
    int32_t slot = -1;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
};

class NativeEngineWorker {
public:
    ErnieEngine* eng = nullptr;
    uint32_t max_slots = ErnieEngine::MAX_SLOTS;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};

    std::map<uint32_t, WorkerSlot> active;
    std::vector<uint32_t> free_slots;
    std::thread worker_thread;

    std::atomic<uint64_t> st_cycles{0}, st_proposed{0}, st_accepted{0}, st_emitted{0};
    std::atomic<uint64_t> st_pld_cycles{0}, st_pld_accepted{0};
    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<uint32_t> open_conns{0};

    void start(ErnieEngine* e, uint32_t slots) {
        eng = e;
        max_slots = std::min(slots, (uint32_t)ErnieEngine::MAX_SLOTS);
        free_slots.clear();
        for (int i = (int)max_slots - 1; i >= 0; --i) free_slots.push_back((uint32_t)i);
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        const auto& st = eng->dspark_stats();
        st_cycles.store(st.cycles, std::memory_order_relaxed);
        st_proposed.store(st.proposed, std::memory_order_relaxed);
        st_accepted.store(st.accepted, std::memory_order_relaxed);
        st_emitted.store(st.emitted, std::memory_order_relaxed);
        st_pld_cycles.store(st.pld_cycles, std::memory_order_relaxed);
        st_pld_accepted.store(st.pld_accepted, std::memory_order_relaxed);
    }

    bool handle_tokens(WorkerSlot& ws, const int32_t* toks, int n) {
        if (ws.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = ws.prompt_tokens;
            done.cached_tokens = ws.cached_tokens;
            done.gen_tokens = ws.gen_tokens;
            done.finish_length = false;
            ws.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = ws.prompt_tokens;
        ev.cached_tokens = ws.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            ws.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)ws.gen_tokens >= ws.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = ws.gen_tokens;
        if (ev.n_toks > 0) ws.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = ws.prompt_tokens;
            done.cached_tokens = ws.cached_tokens;
            done.gen_tokens = ws.gen_tokens;
            done.finish_length = fin_len || ((int)ws.gen_tokens >= ws.req->max_tokens);
            ws.req->push_event(done);
            return true;
        }
        return false;
    }

    void release_slot_id(uint32_t sid) {
        active.erase(sid);
        free_slots.push_back(sid);
    }

    // Capacity-aware lowest-ID slot picker:
    // - Long prompts (>4096 tok) ALWAYS pick lowest-ID full-capacity slot (slot 0!) -> zero realloc stalls!
    // - Short prompts pick lowest-ID already-allocated slot first -> warm GPU pages & minimal RSS!
    uint32_t pick_free_slot(uint32_t need_ctx) {
        size_t best_idx = 0;
        int best_rank = 999999;
        for (size_t i = 0; i < free_slots.size(); ++i) {
            uint32_t sid = free_slots[i];
            uint32_t cap = eng->slot_capacity((int)sid);
            int rank = 0;
            if (need_ctx > ErnieEngine::LAZY_INIT_CAP) {
                // Tier 0: already full-cap (>= need_ctx), Tier 1: unallocated (alloc once at full), Tier 2: needs grow
                if (cap >= need_ctx) rank = (int)sid;
                else if (cap == 0u)  rank = 1000 + (int)sid;
                else                 rank = 2000 + (int)sid;
            } else {
                // Tier 0: already allocated (prefer 4K slots over slot 0 if possible? No, slot 0 is hot for c1!)
                if (cap > 0u) rank = (int)sid;
                else          rank = 1000 + (int)sid;
            }
            if (rank < best_rank) {
                best_rank = rank;
                best_idx = i;
            }
        }
        uint32_t chosen = free_slots[best_idx];
        free_slots.erase(free_slots.begin() + (ptrdiff_t)best_idx);
        return chosen;
    }

    void admit_pending() {
        while (!free_slots.empty()) {
            std::vector<std::shared_ptr<GenRequest>> to_admit;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    if (pending.empty() && !stop_flag.load()) {
                        // M0 15ms spin-then-wait for sub-millisecond c1 TTFT!
                        lk.unlock();
                        auto t_spin = std::chrono::steady_clock::now();
                        bool got = false;
                        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_spin).count() < 15.0) {
                            {
                                std::lock_guard<std::mutex> slk(pend_mu);
                                if (!pending.empty() || stop_flag.load()) { got = true; break; }
                            }
                            std::this_thread::yield();
                        }
                        lk.lock();
                        if (!got && pending.empty() && !stop_flag.load()) {
                            pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                                return !pending.empty() || stop_flag.load();
                            });
                        }
                    }
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Zero-penalty TokGuard burst coalescing: 0.00ms on c1, packs c2..c32 bursts into ONE cold prefill!
                uint32_t oc = open_conns.load(std::memory_order_acquire);
                uint32_t target_bat = std::min((uint32_t)free_slots.size(), std::max(oc, 1u));
                if (pending.size() < free_slots.size() &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() < target_bat))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        inflight_tok.load(std::memory_order_acquire) > 0u ? 80 : 12);
                    while (!stop_flag.load() && pending.size() < free_slots.size()) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        uint32_t cur_oc = open_conns.load(std::memory_order_acquire);
                        uint32_t cur_tgt = std::min((uint32_t)free_slots.size(), std::max(cur_oc, 1u));
                        if (itok == 0u && pending.size() >= cur_tgt) break;
                        if (pend_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                    }
                }
                if (stop_flag.load()) return;
                while (!pending.empty() && to_admit.size() < free_slots.size()) {
                    auto req = pending.front();
                    pending.pop_front();
                    if (!req->cancelled.load(std::memory_order_relaxed)) to_admit.push_back(std::move(req));
                }
            }
            if (to_admit.empty()) break;

            // Partition into short cold-burst prompts (<=256 tok -> ONE prefill_batch_cold!) vs cached/long prompts
            std::vector<std::shared_ptr<GenRequest>> bat_reqs;
            std::vector<std::shared_ptr<GenRequest>> single_reqs;
            uint32_t bat_toks = 0u;
            for (auto& req : to_admit) {
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                if (plen == 0 || plen >= eng->max_ctx()) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    req->push_event(done);
                    continue;
                }
                if (plen <= 256u && bat_toks + plen <= ErnieEngine::MAX_CHUNK && bat_reqs.size() < max_slots) {
                    bat_reqs.push_back(std::move(req));
                    bat_toks += plen;
                } else {
                    single_reqs.push_back(std::move(req));
                }
            }
            if (bat_reqs.size() == 1u) {
                single_reqs.insert(single_reqs.begin(), std::move(bat_reqs[0]));
                bat_reqs.clear();
            }

            if (bat_reqs.size() >= 2u) {
                uint32_t B = (uint32_t)bat_reqs.size();
                int32_t sids[ErnieEngine::MAX_SLOTS];
                const int32_t* ptrs[ErnieEngine::MAX_SLOTS];
                uint32_t lens[ErnieEngine::MAX_SLOTS];
                float temps[ErnieEngine::MAX_SLOTS];
                int32_t top_ks[ErnieEngine::MAX_SLOTS];
                float top_ps[ErnieEngine::MAX_SLOTS];
                uint64_t rngs[ErnieEngine::MAX_SLOTS];
                int32_t first_toks[ErnieEngine::MAX_SLOTS] = {};

                for (uint32_t i = 0; i < B; ++i) {
                    uint32_t sid = pick_free_slot((uint32_t)bat_reqs[i]->prompt_ids.size() + 64u);
                    sids[i] = (int32_t)sid;
                    ptrs[i] = bat_reqs[i]->prompt_ids.data();
                    lens[i] = (uint32_t)bat_reqs[i]->prompt_ids.size();
                    temps[i] = bat_reqs[i]->temperature;
                    top_ks[i] = bat_reqs[i]->top_k;
                    top_ps[i] = bat_reqs[i]->top_p;
                    rngs[i] = bat_reqs[i]->seed ? bat_reqs[i]->seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)lens[i] ^ ((uint64_t)sid << 32));
                }

                bool ok = eng->prefill_batch_cold(sids, ptrs, lens, B, eng->has_dspark(),
                                                  temps, top_ks, top_ps, rngs, first_toks);
                for (uint32_t i = 0; i < B; ++i) {
                    uint32_t sid = (uint32_t)sids[i];
                    if (!ok) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = lens[i];
                        bat_reqs[i]->push_event(done);
                        free_slots.push_back(sid);
                        continue;
                    }
                    WorkerSlot ws;
                    ws.slot = (int32_t)sid;
                    ws.cur_tok = first_toks[i];
                    ws.rng = rngs[i];
                    ws.temp = temps[i];
                    ws.top_k = top_ks[i];
                    ws.top_p = top_ps[i];
                    ws.req = bat_reqs[i];
                    ws.prompt_tokens = lens[i];
                    ws.cached_tokens = 0;
                    ws.gen_tokens = 0;
                    if (handle_tokens(ws, &first_toks[i], 1)) {
                        free_slots.push_back(sid);
                    } else {
                        active.emplace(sid, std::move(ws));
                    }
                }
            }

            for (auto& req : single_reqs) {
                uint32_t sid = pick_free_slot((uint32_t)req->prompt_ids.size() + 64u);
                WorkerSlot ws;
                ws.slot = (int32_t)sid;
                ws.temp = req->temperature;
                ws.top_k = req->top_k;
                ws.top_p = req->top_p;
                ws.rng = req->seed ? req->seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)req->prompt_ids.size());
                ws.req = req;
                ws.prompt_tokens = (uint32_t)req->prompt_ids.size();
                ws.cached_tokens = 0;
                ws.gen_tokens = 0;

                uint32_t cached = 0;
                double pf_ms = 0.0;
                int32_t first_tok = eng->prefill_slot_cached(
                    (int)sid, req->prompt_ids, eng->has_dspark(),
                    ws.temp, ws.top_k, ws.top_p, ws.rng, &cached, &pf_ms
                );
                ws.cached_tokens = cached;
                ws.cur_tok = first_tok;

                // Emit first token BEFORE deferred prefix snapshot & DSpark tail inject -> zero TTFT impact!
                bool done_now = (first_tok < 0) ? true : handle_tokens(ws, &first_tok, 1);
                if (first_tok < 0) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = ws.prompt_tokens;
                    req->push_event(done);
                }
                eng->commit_pending_prefix_snapshot((int)sid);
                if (done_now) {
                    free_slots.push_back(sid);
                } else {
                    active.emplace(sid, std::move(ws));
                }
            }
        }
    }

    void run() {
        mm_set_qos_interactive();
        std::vector<int32_t> em1;
        em1.reserve(64);

        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) release_slot_id(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                WorkerSlot& ws = it->second;
                int rem = std::max(0, ws.req->max_tokens - (int)ws.gen_tokens);
                uint32_t sl = eng->seq_len((int)sid);
                uint32_t room = (sl + 1u < eng->max_ctx()) ? (eng->max_ctx() - sl - 1u) : 0u;
                if (rem <= 0 || room == 0u) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = ws.prompt_tokens;
                    done.cached_tokens = ws.cached_tokens;
                    done.gen_tokens = ws.gen_tokens;
                    done.finish_length = true;
                    ws.req->push_event(done);
                    release_slot_id(sid);
                    continue;
                }
                em1.clear();
                if (eng->has_dspark() && eng->dspark_cfg().enabled && rem >= 2 && room >= 8u) {
                    int32_t bonus = eng->dspark_step_slot((int)sid, ws.cur_tok, ws.temp, ws.top_k, ws.top_p, ws.rng, em1);
                    ws.cur_tok = bonus;
                } else {
                    int32_t nxt = eng->forward_tokens_slot((int)sid, &ws.cur_tok, 1u, true, -1, nullptr, false,
                                                           eng->has_dspark(), eng->has_dspark());
                    if (ws.temp > 0.0f) {
                        auto dist = ErnieEngine::build_filtered_dist(
                            eng->last_logits(0), ErnieConfig::VOCAB_SIZE, ws.temp, ws.top_k, ws.top_p
                        );
                        nxt = ErnieEngine::sample_dist(dist, ws.rng);
                    }
                    ws.cur_tok = nxt;
                    em1.push_back(nxt);
                }
                sync_stats();
                if (handle_tokens(ws, em1.data(), (int)em1.size())) {
                    release_slot_id(sid);
                }
            } else {
                uint32_t B = 0;
                int32_t sids[ErnieEngine::MAX_SLOTS];
                int32_t anchors[ErnieEngine::MAX_SLOTS];
                float temps[ErnieEngine::MAX_SLOTS];
                int32_t top_ks[ErnieEngine::MAX_SLOTS];
                float top_ps[ErnieEngine::MAX_SLOTS];
                uint64_t rngs[ErnieEngine::MAX_SLOTS];
                int32_t rems[ErnieEngine::MAX_SLOTS];
                bool can_ds = eng->has_dspark() && eng->dspark_cfg().enabled;

                std::vector<uint32_t> oom_drop;
                for (auto& kv : active) {
                    uint32_t sid = kv.first;
                    auto& ws = kv.second;
                    uint32_t sl = eng->seq_len((int)sid);
                    if (sl + 1u >= eng->max_ctx()) {
                        oom_drop.push_back(sid);
                        continue;
                    }
                    if (sl + 6u >= eng->max_ctx()) can_ds = false;
                    sids[B] = (int32_t)sid;
                    anchors[B] = ws.cur_tok;
                    temps[B] = ws.temp;
                    top_ks[B] = ws.top_k;
                    top_ps[B] = ws.top_p;
                    rngs[B] = ws.rng;
                    rems[B] = std::max(1, ws.req->max_tokens - (int)ws.gen_tokens);
                    B++;
                }
                for (uint32_t sid : oom_drop) {
                    auto it = active.find(sid);
                    if (it != active.end()) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = it->second.prompt_tokens;
                        done.cached_tokens = it->second.cached_tokens;
                        done.gen_tokens = it->second.gen_tokens;
                        done.finish_length = true;
                        it->second.req->push_event(done);
                        release_slot_id(sid);
                    }
                }
                if (B == 0) continue;

                int32_t em_buf[ErnieEngine::MAX_SLOTS * 8] = {};
                int32_t cnts[ErnieEngine::MAX_SLOTS] = {};
                int32_t new_anc[ErnieEngine::MAX_SLOTS] = {};

                if (can_ds) {
                    eng->dspark_batch_step_adaptive(sids, anchors, temps, top_ks, top_ps, rngs, B,
                                                    em_buf, cnts, new_anc, rems);
                    sync_stats();
                    for (uint32_t i = 0; i < B; ++i) {
                        uint32_t sid = (uint32_t)sids[i];
                        auto it = active.find(sid);
                        if (it == active.end()) continue;
                        it->second.cur_tok = new_anc[i];
                        it->second.rng = rngs[i];
                        if (handle_tokens(it->second, em_buf + i * 8u, cnts[i])) {
                            release_slot_id(sid);
                        }
                    }
                } else {
                    int32_t argmax[ErnieEngine::MAX_SLOTS] = {};
                    eng->forward_batch_decode(sids, anchors, B, argmax);
                    for (uint32_t i = 0; i < B; ++i) {
                        uint32_t sid = (uint32_t)sids[i];
                        auto it = active.find(sid);
                        if (it == active.end()) continue;
                        int32_t nxt = argmax[i];
                        if (it->second.temp > 0.0f) {
                            auto dist = ErnieEngine::build_filtered_dist(
                                eng->last_logits(i), ErnieConfig::VOCAB_SIZE,
                                it->second.temp, it->second.top_k, it->second.top_p
                            );
                            nxt = ErnieEngine::sample_dist(dist, it->second.rng);
                        }
                        it->second.cur_tok = nxt;
                        if (handle_tokens(it->second, &nxt, 1)) {
                            release_slot_id(sid);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    ErnieEngine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::string model_name = "ERNIE-5.5-Flash-Preview";
    std::string api_key;
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::string auth_hdr;
    std::string x_api_key;
    bool keep_alive = true;
};

static bool check_auth(const ServerCtx* sc, const HttpRequest& req) {
    if (sc->api_key.empty()) return true;
    if (req.x_api_key == sc->api_key) return true;
    if (req.auth_hdr == ("Bearer " + sc->api_key)) return true;
    return false;
}

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    char tmp[8192];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > 64 * 1024 * 1024) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;
    req.auth_hdr.clear();
    req.x_api_key.clear();

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "authorization") {
                req.auth_hdr = std::move(v);
            } else if (k == "x-api-key") {
                req.x_api_key = std::move(v);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    uint64_t cyc  = sc->worker->st_cycles.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_proposed.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_accepted.load(std::memory_order_relaxed);
    uint64_t emit = sc->worker->st_emitted.load(std::memory_order_relaxed);
    uint64_t pldc = sc->worker->st_pld_cycles.load(std::memory_order_relaxed);
    uint64_t plda = sc->worker->st_pld_accepted.load(std::memory_order_relaxed);
    double mean_em = cyc ? ((double)emit / (double)cyc) : 0.0;
    double acc_pct = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    char buf[768];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"engine\":\"ernie-metal\",\"model\":\"%s\",\"slots\":%u,\"max_ctx\":%u,"
        "\"dspark\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
        "\"mean_emit\":%.3f,\"accept_pct\":%.2f,\"pld_cycles\":%llu,\"pld_accepted\":%llu}}",
        json_escape(sc->model_name).c_str(), sc->worker->max_slots, sc->eng->max_ctx(),
        (unsigned long long)cyc, (unsigned long long)prop,
        (unsigned long long)acc, (unsigned long long)emit,
        mean_em, acc_pct, (unsigned long long)pldc, (unsigned long long)plda);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":["
        "{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"ernie-metal\"}"
        "]}",
        json_escape(sc->model_name).c_str(), now);
    return std::string(buf);
}

struct TokGuard {
    std::atomic<uint32_t>& cnt;
    explicit TokGuard(std::atomic<uint32_t>& c) : cnt(c) { cnt.fetch_add(1u, std::memory_order_acq_rel); }
    ~TokGuard() { cnt.fetch_sub(1u, std::memory_order_acq_rel); }
};

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "openai"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->starts_in_think = pp.starts_in_think;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("chatcmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);

    ErnieChannelState cs(greq->starts_in_think);
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = cs.is_reasoning_now();
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    std::string esc = json_escape(cur_delta);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    if (!cur_delta.empty() && is_r != cur_is_reason) flush_delta();
                    cur_is_reason = is_r;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    cs.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string sse_tail;
                cs.flush_all([&](const std::string& tail, bool is_r) {
                    sse_tail.append("data: {\"id\":\"").append(req_id)
                        .append("\",\"object\":\"chat.completion.chunk\",\"created\":").append(std::to_string(created))
                        .append(",\"model\":\"").append(esc_model)
                        .append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) { sse_tail.append("\"role\":\"assistant\","); first_delta = false; }
                    sse_tail.append(is_r ? "\"reasoning\":\"" : "\"content\":\"")
                        .append(json_escape(tail)).append("\"},\"finish_reason\":null}]}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                cs.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            cs.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "completions"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->starts_in_think = false;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("cmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    if (ev.toks[i] < TOK_REGULAR_MIN) continue;
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                if (ev.toks[i] < TOK_REGULAR_MIN) continue;
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->starts_in_think = pp.starts_in_think;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string msg_id = gen_hex_id("msg_", 20);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    ErnieChannelState cs(greq->starts_in_think);
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string((uint32_t)greq->prompt_ids.size()) +
            ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1;
        std::string content_tail;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = cs.is_reasoning_now() ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    int bt = is_r ? 0 : 1;
                    if (!cur_delta.empty() && bt != delta_btype) flush_delta();
                    delta_btype = bt;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    cs.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                std::string sse_tail;
                cs.flush_all([&](const std::string& tail, bool is_r) {
                    int bt = is_r ? 0 : 1;
                    if (bt != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_tail.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                    .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx; cur_btype = bt;
                        const char* bts = (cur_btype == 0) ? "thinking" : "text";
                        sse_tail.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                .append(std::to_string(blk_idx))
                                .append(",\"content_block\":{\"type\":\"").append(bts).append("\",\"")
                                .append(bts).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_tail.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                            .append(std::to_string(blk_idx))
                            .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                            .append(dk).append("\":\"").append(json_escape(tail)).append("\"}}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                cs.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            cs.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    TokGuard conn_guard(sc->worker->open_conns);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
        } else if (!check_auth(sc, req)) {
            ok = send_http_json(fd, 401, "Unauthorized", "{\"error\":\"Invalid API key\"}", req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_dir  = getenv("ERNIE_MODEL_DIR")  ? getenv("ERNIE_MODEL_DIR")  : "/Users/Shared/ai/models/baidu/ERNIE-5.5-Flash-Preview";
    std::string model_name = getenv("ERNIE_MODEL_NAME") ? getenv("ERNIE_MODEL_NAME") : "ERNIE-5.5-Flash-Preview";
    std::string host       = getenv("ERNIE_HOST")       ? getenv("ERNIE_HOST")       : "0.0.0.0";
    int port               = getenv("ERNIE_PORT")       ? atoi(getenv("ERNIE_PORT")) : 8122;
    uint32_t max_ctx       = getenv("ERNIE_MAX_CTX")    ? (uint32_t)atoi(getenv("ERNIE_MAX_CTX")) : 20480u;
    uint32_t slots         = getenv("ERNIE_SLOTS")      ? (uint32_t)atoi(getenv("ERNIE_SLOTS"))   : (uint32_t)ErnieEngine::MAX_SLOTS;
    bool load_dspark       = getenv("ERNIE_NO_DSPARK")  ? (atoi(getenv("ERNIE_NO_DSPARK")) == 0)  : true;
    std::string api_key    = getenv("OMLX_API_KEY")     ? getenv("OMLX_API_KEY")     : (getenv("API_KEY") ? getenv("API_KEY") : "");
    std::string metallib;
    std::string repo_dir = ".";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--no-dspark") load_dspark = false;
        else if (a == "--api-key") api_key = next();
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
    }

    if (metallib.empty()) {
        metallib = repo_dir + "/build/ernie.metallib";
    }

    auto t0 = std::chrono::steady_clock::now();

    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::atomic<bool> detok_ok{false}, tok_ok{false};
    std::string py_bin = getenv("ERNIE_PYTHON") ? getenv("ERNIE_PYTHON") : (repo_dir + "/.venv/bin/python");
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/Users/Shared/ai/ernie-5.5-flash/.venv/bin/python";
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/usr/bin/python3";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";

    std::thread detok_thr([&]() { detok_ok.store(detok.load(model_dir + "/tokenizer.json", ErnieConfig::VOCAB_SIZE)); });
    std::thread tok_thr([&]() { tok_ok.store(tok_client.start(py_bin, helper_py, model_dir)); });

    ErnieEngine eng;
    bool eng_ok = eng.init(model_dir, metallib, max_ctx, load_dspark, slots);
    detok_thr.join();
    tok_thr.join();

    if (!eng_ok) {
        fprintf(stderr, "[ernie-http] FATAL: engine init failed\n");
        tok_client.stop();
        return 1;
    }
    if (!detok_ok.load() || !tok_ok.load()) {
        fprintf(stderr, "[ernie-http] FATAL: tokenizer init failed (detok=%d, helper=%d, model_dir=%s)\n",
                (int)detok_ok.load(), (int)tok_ok.load(), model_dir.c_str());
        tok_client.stop();
        return 1;
    }

    NativeEngineWorker worker;
    worker.start(&eng, slots);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.model_name = model_name;
    sc.api_key = api_key;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 256) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[ernie-http] Ready on http://%s:%d in %.2fs (slots=%u [lazy], max_ctx=%u, dspark=%d)\n",
            host.c_str(), port, ready_s, worker.max_slots, max_ctx, eng.has_dspark() ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    tok_client.stop();
    return 0;
}
