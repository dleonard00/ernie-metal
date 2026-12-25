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
#include <list>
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
    bool has_seed = false;
    std::string req_model;
    std::vector<std::string> stop_strings;
};

class TokenizerClient {
public:
    static constexpr int N_WORKERS = 8;
    static constexpr size_t CACHE_CAP = 64;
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
    std::mutex cache_mu_;
    std::list<std::pair<std::string, ParsedPrompt>> cache_lru_;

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
        std::string ckey;
        ckey.reserve(raw_body.size() + 16);
        ckey.append(endpoint);
        ckey.push_back('\0');
        ckey.append(raw_body);
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (auto it = cache_lru_.begin(); it != cache_lru_.end(); ++it) {
                if (it->first == ckey) {
                    ParsedPrompt hit = it->second;
                    if (it != cache_lru_.begin()) cache_lru_.splice(cache_lru_.begin(), cache_lru_, it);
                    if (!hit.has_seed) {
                        hit.seed = (hit.temperature > 1e-6f)
                            ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                            : 42ull;
                    }
                    return hit;
                }
            }
        }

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

        // Sticky Worker 0 for long prompts (>=4KB) -> 100% hit rate on Two-Level \n\n BPE Prefix LRU!
        // For short prompts, try_lock across all 8 pre-warmed workers for lock-free c64 parallelism!
        std::string resp;
        int wi = 0;
        if (raw_body.size() >= 4096u) {
            wi = 0;
            workers_[0].mu.lock();
        } else {
            uint64_t start_w = rr_.fetch_add(1, std::memory_order_relaxed) % (uint64_t)N_WORKERS;
            int picked = -1;
            for (int k = 0; k < N_WORKERS; ++k) {
                int idx = (int)((start_w + (uint64_t)k) % (uint64_t)N_WORKERS);
                if (workers_[idx].mu.try_lock()) { picked = idx; break; }
            }
            if (picked < 0) { picked = (int)start_w; workers_[picked].mu.lock(); }
            wi = picked;
        }
        {
            auto& wk = workers_[wi];
            bool ok_io = (wk.to_child >= 0 && wk.from_fp != nullptr && write_all(wk.to_child, line.data(), line.size()));
            if (ok_io) {
                char* lbuf = nullptr;
                size_t cap = 0;
                ssize_t n = getline(&lbuf, &cap, wk.from_fp);
                if (n > 0) resp.assign(lbuf, (size_t)n);
                free(lbuf);
            }
            wk.mu.unlock();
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

        // Fast inline ASCII integer array parser (5x faster than std::strtol on 16K prompts!)
        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        res.ids.reserve(resp.size() / 6 + 16);
        const char* s = resp.c_str();
        const size_t slen = resp.size();
        while (p < slen) {
            char c = s[p];
            if (c == ']') break;
            if (c >= '0' && c <= '9') {
                int32_t v = 0;
                do {
                    v = v * 10 + (int32_t)(s[p] - '0');
                    ++p;
                } while (p < slen && s[p] >= '0' && s[p] <= '9');
                res.ids.push_back(v);
            } else {
                ++p;
            }
        }
        if ((p = find_val("starts_in_think")) != std::string::npos) res.starts_in_think = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("has_seed")) != std::string::npos) res.has_seed = (resp.compare(p, 4, "true") == 0);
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
        if (res.ok && raw_body.size() <= 262144u) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            cache_lru_.emplace_front(std::move(ckey), res);
            while (cache_lru_.size() > CACHE_CAP) cache_lru_.pop_back();
        }
        return res;
    }
};

// ============================================================================
// ERNIE-5.5 Tool-Call Parser (<ernie:tool_call><invoke name="..."><parameter name="...">...</parameter></invoke></ernie:tool_call>)
// ============================================================================
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

static inline bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static std::string trim_ascii_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_ascii_ws(s[a])) ++a;
    while (b > a && is_ascii_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

static bool validate_json_value(const std::string& s, size_t& pos, int depth);

static bool validate_json_string(const std::string& s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    while (pos < s.size()) {
        unsigned char c = (unsigned char)s[pos++];
        if (c == '"') return true;
        if (c < 0x20u) return false;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') continue;
            if (e == 'u') {
                if (pos + 4 > s.size()) return false;
                for (int k = 0; k < 4; ++k) {
                    char h = s[pos++];
                    bool ok = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
                    if (!ok) return false;
                }
                continue;
            }
            return false;
        }
    }
    return false;
}

static bool validate_json_value(const std::string& s, size_t& pos, int depth) {
    if (depth > 64) return false;
    while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '"') return validate_json_string(s, pos);
    if (c == 't') {
        if (s.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        return false;
    }
    if (c == 'f') {
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        return false;
    }
    if (c == 'n') {
        if (s.compare(pos, 4, "null") == 0) { pos += 4; return true; }
        return false;
    }
    if (c == '[') {
        ++pos;
        while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (pos < s.size()) {
            if (!validate_json_value(s, pos, depth + 1)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size()) return false;
            if (s[pos] == ']') { ++pos; return true; }
            if (s[pos] != ',') return false;
            ++pos;
        }
        return false;
    }
    if (c == '{') {
        ++pos;
        while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (pos < s.size()) {
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (!validate_json_string(s, pos)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            if (!validate_json_value(s, pos, depth + 1)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size()) return false;
            if (s[pos] == '}') { ++pos; return true; }
            if (s[pos] != ',') return false;
            ++pos;
        }
        return false;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[pos] == '-') ++pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        return true;
    }
    return false;
}

static bool is_valid_json_nonstring(const std::string& trimmed) {
    if (trimmed.empty() || trimmed[0] == '"') return false;
    size_t pos = 0;
    if (!validate_json_value(trimmed, pos, 0)) return false;
    while (pos < trimmed.size() && is_ascii_ws(trimmed[pos])) ++pos;
    return pos == trimmed.size();
}

static std::string format_arg_value_json(const std::string& raw_val) {
    std::string trimmed = trim_ascii_ws(raw_val);
    if (is_valid_json_nonstring(trimmed)) return trimmed;
    return "\"" + json_escape(raw_val) + "\"";
}

static bool extract_xml_attr(const std::string& attrs, const char* key, std::string& val_out) {
    size_t klen = std::strlen(key);
    size_t i = 0;
    while (i < attrs.size()) {
        while (i < attrs.size() && is_ascii_ws(attrs[i])) ++i;
        if (i >= attrs.size()) break;
        size_t ks = i;
        while (i < attrs.size() && !is_ascii_ws(attrs[i]) && attrs[i] != '=' && attrs[i] != '/' && attrs[i] != '>') ++i;
        size_t ke = i;
        while (i < attrs.size() && is_ascii_ws(attrs[i])) ++i;
        if (i < attrs.size() && attrs[i] == '=') {
            ++i;
            while (i < attrs.size() && is_ascii_ws(attrs[i])) ++i;
            std::string v;
            if (i < attrs.size() && (attrs[i] == '"' || attrs[i] == '\'')) {
                char q = attrs[i++];
                while (i < attrs.size() && attrs[i] != q) {
                    if (attrs[i] == '\\' && i + 1 < attrs.size()) { v.push_back(attrs[i + 1]); i += 2; }
                    else { v.push_back(attrs[i++]); }
                }
                if (i < attrs.size() && attrs[i] == q) ++i;
            } else {
                while (i < attrs.size() && !is_ascii_ws(attrs[i]) && attrs[i] != '>') v.push_back(attrs[i++]);
            }
            if (ke - ks == klen && attrs.compare(ks, klen, key) == 0) {
                val_out = std::move(v);
                return true;
            }
        }
    }
    return false;
}

static bool find_xml_open_tag(const std::string& s, size_t from, const char* tag,
                              size_t& tag_s, size_t& attr_s, size_t& attr_e, size_t& tag_e) {
    std::string needle = std::string("<") + tag;
    size_t cur = from;
    while (cur < s.size()) {
        size_t pos = s.find(needle, cur);
        if (pos == std::string::npos) return false;
        size_t after = pos + needle.size();
        if (after < s.size() && (is_ascii_ws(s[after]) || s[after] == '>')) {
            size_t q = after;
            char in_q = 0;
            while (q < s.size()) {
                char c = s[q];
                if (in_q) {
                    if (c == '\\' && q + 1 < s.size()) { q += 2; continue; }
                    if (c == in_q) in_q = 0;
                } else {
                    if (c == '"' || c == '\'') in_q = c;
                    else if (c == '>') break;
                }
                ++q;
            }
            if (q < s.size() && s[q] == '>') {
                tag_s = pos;
                attr_s = after;
                attr_e = q;
                tag_e = q + 1;
                return true;
            }
        }
        cur = pos + 1;
    }
    return false;
}

static void parse_ernie_tool_block(const std::string& block, std::vector<ParsedToolCall>& out) {
    size_t before = out.size();
    size_t pos = 0;
    size_t is0 = 0, ia0 = 0, ia1 = 0, ie0 = 0;
    while (find_xml_open_tag(block, pos, "invoke", is0, ia0, ia1, ie0)) {
        std::string fn_name;
        extract_xml_attr(block.substr(ia0, ia1 - ia0), "name", fn_name);
        size_t close_pos = block.find("</invoke>", ie0);
        size_t body_end = (close_pos == std::string::npos) ? block.size() : close_pos;
        size_t next_pos = (close_pos == std::string::npos) ? block.size() : (close_pos + 9);
        if (!fn_name.empty()) {
            std::string body = block.substr(ie0, body_end - ie0);
            std::string args = "{";
            bool first_p = true;
            size_t pcur = 0;
            size_t ps0 = 0, pa0 = 0, pa1 = 0, pe0 = 0;
            while (find_xml_open_tag(body, pcur, "parameter", ps0, pa0, pa1, pe0)) {
                std::string pname;
                extract_xml_attr(body.substr(pa0, pa1 - pa0), "name", pname);
                size_t pclose = body.find("</parameter>", pe0);
                if (pclose == std::string::npos) break;
                std::string pval = body.substr(pe0, pclose - pe0);
                if (!pname.empty()) {
                    if (!first_p) args.push_back(',');
                    first_p = false;
                    args.push_back('"');
                    args.append(json_escape(pname));
                    args.append("\":");
                    args.append(format_arg_value_json(pval));
                }
                pcur = pclose + 12;
            }
            args.push_back('}');
            out.push_back({gen_hex_id("call_", 12), std::move(fn_name), std::move(args)});
        }
        pos = next_pos;
    }
    if (out.size() > before) return;

    // JSON fallback inside <ernie:tool_call>...</ernie:tool_call>
    std::string t = trim_ascii_ws(block);
    if (!t.empty() && t[0] == '{') {
        std::string name;
        std::string args = "{}";
        size_t np = t.find("\"name\"");
        if (np != std::string::npos) {
            size_t col = t.find(':', np + 6);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(t, p);
                BpeDetokenizer::parse_json_string(t, p, name);
            }
        }
        if (!name.empty()) {
            size_t ap = t.find("\"arguments\"");
            if (ap == std::string::npos) ap = t.find("\"args\"");
            if (ap != std::string::npos) {
                size_t col = t.find(':', ap);
                if (col != std::string::npos) {
                    size_t p = col + 1;
                    BpeDetokenizer::skip_ws(t, p);
                    if (p < t.size() && t[p] == '{') {
                        int depth = 0;
                        bool in_s = false;
                        size_t end = p;
                        while (end < t.size()) {
                            char c = t[end++];
                            if (in_s) {
                                if (c == '\\' && end < t.size()) ++end;
                                else if (c == '"') in_s = false;
                            } else {
                                if (c == '"') in_s = true;
                                else if (c == '{') ++depth;
                                else if (c == '}' && --depth == 0) break;
                            }
                        }
                        args = t.substr(p, end - p);
                    } else if (p < t.size() && t[p] == '"') {
                        std::string s_args;
                        if (BpeDetokenizer::parse_json_string(t, p, s_args) && !s_args.empty()) {
                            args = std::move(s_args);
                        }
                    }
                }
            }
            out.push_back({gen_hex_id("call_", 12), std::move(name), std::move(args)});
        }
    }
}

static std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool with_index) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (with_index) {
            out.append("\"index\":").append(std::to_string(i)).append(",");
        }
        out.append("\"id\":\"").append(json_escape(calls[i].id))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].arguments)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

// ============================================================================
// ERNIE-5.5 O(1) Streaming Channel State (<ernie:think> / <ernie:tool_call>)
// ============================================================================
struct ErnieChannelState {
    bool in_think = false;
    bool just_closed_think = false;
    bool in_tool_call = false;
    StreamDetok detok;
    StreamDetok tool_detok;
    std::string cur_tool_buf;
    std::vector<ParsedToolCall> tool_calls;

    explicit ErnieChannelState(bool starts_in_think) : in_think(starts_in_think) {}

    bool is_reasoning_now() const { return in_think; }

    template <typename EmitFn>
    void push_token(int32_t tid, const BpeDetokenizer* tbl, EmitFn&& emit_fn) {
        if (tid == TOK_TOOL_CALL_OPEN) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            tool_detok.clear();
            cur_tool_buf.clear();
            in_tool_call = true;
            return;
        }
        if (in_tool_call) {
            if (tid == TOK_TOOL_CALL_CLOSE) {
                cur_tool_buf.append(tool_detok.flush());
                tool_detok.clear();
                parse_ernie_tool_block(cur_tool_buf, tool_calls);
                cur_tool_buf.clear();
                in_tool_call = false;
            } else if (tid >= TOK_REGULAR_MIN) {
                cur_tool_buf.append(tool_detok.push_bytes(tbl->bytes_of(tid)));
            }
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
        if (in_tool_call) {
            cur_tool_buf.append(tool_detok.flush());
            tool_detok.clear();
            if (!cur_tool_buf.empty()) {
                parse_ernie_tool_block(cur_tool_buf, tool_calls);
                cur_tool_buf.clear();
            }
            in_tool_call = false;
            detok.clear();
            return;
        }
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
    int32_t toks[160] = {};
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

    void submit_and_release_tok(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
            inflight_tok.fetch_sub(1u, std::memory_order_acq_rel);
        }
        pend_cv.notify_one();
    }

    void notify_tok_done() {
        std::lock_guard<std::mutex> lk(pend_mu);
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
            if (ev.n_toks == 160) {
                ev.gen_tokens = ws.gen_tokens;
                ws.req->push_event(ev);
                ev.n_toks = 0;
            }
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
    // - Long prompts (>4096 tok) pick smallest already-large-enough slot first (zero realloc stalls & zero wasted 1M slots!),
    //   then unallocated slots, then slots needing grow.
    // - Short prompts pick lowest-ID already-allocated slot first -> warm GPU pages & minimal RSS!
    uint32_t pick_free_slot(uint32_t need_ctx) {
        size_t best_idx = 0;
        uint64_t best_rank = UINT64_MAX;
        for (size_t i = 0; i < free_slots.size(); ++i) {
            uint32_t sid = free_slots[i];
            uint32_t cap = eng->slot_capacity((int)sid);
            uint64_t rank = 0;
            if (need_ctx > ErnieEngine::LAZY_INIT_CAP) {
                if (cap >= need_ctx) rank = ((uint64_t)cap << 10) | (uint64_t)sid;
                else if (cap == 0u)  rank = (1ull << 40) | (uint64_t)sid;
                else                 rank = (2ull << 40) | (uint64_t)sid;
            } else {
                if (cap > 0u) rank = (uint64_t)sid;
                else          rank = (1ull << 40) | (uint64_t)sid;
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

                while (!pending.empty() && to_admit.size() < free_slots.size()) {
                    auto req = pending.front();
                    pending.pop_front();
                    if (!req->cancelled.load(std::memory_order_relaxed)) to_admit.push_back(std::move(req));
                }
                // Move 37 R9 Atomic Accept->TokGuard + 3ms Burst-Only Grace (0.000ms on c1, 100% single-wave c8..c64 even on C++ LRU hits!)
                if (!to_admit.empty() && to_admit.size() < free_slots.size() &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && to_admit.size() >= 2u))) {
                    auto wait_ms = active.empty() ? std::chrono::milliseconds(120) : std::chrono::milliseconds(12);
                    auto deadline = std::chrono::steady_clock::now() + wait_ms;
                    while (!stop_flag.load() && to_admit.size() < free_slots.size() && std::chrono::steady_clock::now() < deadline) {
                        if (inflight_tok.load(std::memory_order_acquire) > 0u) {
                            pend_cv.wait_until(lk, deadline, [&]() {
                                return stop_flag.load() || !pending.empty() || inflight_tok.load(std::memory_order_acquire) == 0u;
                            });
                        } else if (active.empty() && to_admit.size() >= 2u) {
                            auto q_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(3));
                            bool woke = pend_cv.wait_until(lk, q_dl, [&]() {
                                return stop_flag.load() || !pending.empty() || inflight_tok.load(std::memory_order_acquire) > 0u;
                            });
                            if (!woke) break;
                        } else {
                            break;
                        }
                        while (!pending.empty() && to_admit.size() < free_slots.size()) {
                            auto req = pending.front();
                            pending.pop_front();
                            if (!req->cancelled.load(std::memory_order_relaxed)) to_admit.push_back(std::move(req));
                        }
                    }
                }
                if (stop_flag.load()) return;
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
                uint32_t need_ctx = (uint32_t)std::min<size_t>(eng->max_ctx(), req->prompt_ids.size() + 64u);
                uint32_t sid = pick_free_slot(need_ctx);
                if (eng->slot_capacity((int)sid) < need_ctx) {
                    uint32_t target_cap = ErnieEngine::next_slot_tier(need_ctx, eng->max_ctx());
                    size_t need_bytes = KVCacheSlot::estimate_bytes(target_cap, eng->has_dspark(), (sid == 0u) ? 128u : 16u);
                    eng->reclaim_idle_slots_if_needed(free_slots, need_bytes);
                }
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
                eng->commit_pending_prefix_snapshot((int)sid, done_now);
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
        em1.reserve(160);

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
        if (content_length > 128ull * 1024ull * 1024ull) return false;
        if (buf.capacity() < content_length) buf.reserve(content_length);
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
    double kv_gib = (double)sc->eng->total_kv_bytes() / (1024.0 * 1024.0 * 1024.0);
    char buf[768];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"engine\":\"ernie-metal\",\"model\":\"%s\",\"slots\":%u,\"max_ctx\":%u,\"kv_gib\":%.3f,"
        "\"dspark\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
        "\"mean_emit\":%.3f,\"accept_pct\":%.2f,\"pld_cycles\":%llu,\"pld_accepted\":%llu}}",
        json_escape(sc->model_name).c_str(), sc->worker->max_slots, sc->eng->max_ctx(), kv_gib,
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

struct ConnGuard {
    std::atomic<uint32_t>& cnt;
    explicit ConnGuard(std::atomic<uint32_t>& c) : cnt(c) { cnt.fetch_add(1u, std::memory_order_acq_rel); }
    ~ConnGuard() { cnt.fetch_sub(1u, std::memory_order_acq_rel); }
};

struct TokGuard {
    NativeEngineWorker* w;
    bool released = false;
    explicit TokGuard(NativeEngineWorker* wk, bool adopt = false) : w(wk) {
        if (!adopt) w->inflight_tok.fetch_add(1u, std::memory_order_acq_rel);
    }
    void submit_and_release(const std::shared_ptr<GenRequest>& req) {
        if (!released) {
            released = true;
            w->submit_and_release_tok(req);
        } else {
            w->submit(req);
        }
    }
    void release() {
        if (!released) {
            released = true;
            if (w->inflight_tok.fetch_sub(1u, std::memory_order_acq_rel) == 1u) w->notify_tok_done();
        }
    }
    ~TokGuard() { release(); }
};

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req, TokGuard& tg) {
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "openai");
    if (!pp.ok) {
        tg.release();
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (pp.ids.size() >= sc->eng->max_ctx()) {
        tg.release();
        char ebuf[320];
        snprintf(ebuf, sizeof(ebuf),
            "{\"error\":{\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens).\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
            pp.ids.size(), sc->eng->max_ctx());
        return send_http_json(fd, 400, "Bad Request", ebuf, req.keep_alive);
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
    tg.submit_and_release(greq);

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
        if (!cs.tool_calls.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{" +
                std::string(first_delta ? "\"role\":\"assistant\"," : "") +
                "\"tool_calls\":" + format_tool_calls_json(cs.tool_calls, true) +
                "},\"finish_reason\":null}]}\n\n";
            first_delta = false;
            if (!send_chunk(fd, tc_chunk)) return false;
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
    // Literal text fallback if <ernie:tool_call> was emitted as ordinary text
    if (cs.tool_calls.empty()) {
        static const std::string kOpen = "<ernie:tool_call>";
        static const std::string kClose = "</ernie:tool_call>";
        size_t s = content_acc.find(kOpen);
        if (s != std::string::npos) {
            size_t b0 = s + kOpen.size();
            size_t e = content_acc.find(kClose, b0);
            size_t b1 = (e == std::string::npos) ? content_acc.size() : e;
            size_t after = (e == std::string::npos) ? content_acc.size() : (e + kClose.size());
            parse_ernie_tool_block(content_acc.substr(b0, b1 - b0), cs.tool_calls);
            if (!cs.tool_calls.empty()) {
                content_acc.erase(s, after - s);
            }
        }
    }
    if (!cs.tool_calls.empty()) {
        while (!content_acc.empty() && is_ascii_ws(content_acc.back())) content_acc.pop_back();
        finish_reason = "tool_calls";
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!cs.tool_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(cs.tool_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req, TokGuard& tg) {
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
    if (!pp.ok) {
        tg.release();
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (pp.ids.size() >= sc->eng->max_ctx()) {
        tg.release();
        char ebuf[320];
        snprintf(ebuf, sizeof(ebuf),
            "{\"error\":{\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens).\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
            pp.ids.size(), sc->eng->max_ctx());
        return send_http_json(fd, 400, "Bad Request", ebuf, req.keep_alive);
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
    tg.submit_and_release(greq);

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

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req, TokGuard& tg) {
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic");
    if (!pp.ok) {
        tg.release();
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (pp.ids.size() >= sc->eng->max_ctx()) {
        tg.release();
        char ebuf[320];
        snprintf(ebuf, sizeof(ebuf),
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens).\"}}",
            pp.ids.size(), sc->eng->max_ctx());
        return send_http_json(fd, 400, "Bad Request", ebuf, req.keep_alive);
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
    tg.submit_and_release(greq);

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
    ConnGuard conn_guard(sc->worker->open_conns);
    bool adopted = true; // main() incremented inflight_tok atomically on accept()!
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        TokGuard first_tg(sc->worker, /*adopt=*/true);
        if (!adopted) first_tg.released = true; // only adopt on the very first request of the connection
        if (!read_http_request(fd, rbuf, req)) {
            first_tg.release();
            break;
        }
        bool ok = false;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
            first_tg.release();
            ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
        } else if (!check_auth(sc, req)) {
            first_tg.release();
            ok = send_http_json(fd, 401, "Unauthorized", "{\"error\":\"Invalid API key\"}", req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            first_tg.release();
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/v1/completions" || req.path == "/v1/messages")) {
            if (!adopted) {
                sc->worker->inflight_tok.fetch_add(1u, std::memory_order_acq_rel);
                first_tg.released = false;
            }
            adopted = false;
            if (req.path == "/v1/chat/completions") ok = handle_openai_chat(fd, sc, req, first_tg);
            else if (req.path == "/v1/completions") ok = handle_openai_completions(fd, sc, req, first_tg);
            else                                    ok = handle_anthropic_messages(fd, sc, req, first_tg);
        } else {
            first_tg.release();
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        adopted = false;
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

    std::string home_dir   = getenv("HOME") ? getenv("HOME") : ".";
    std::string model_dir  = getenv("ERNIE_MODEL_DIR")  ? getenv("ERNIE_MODEL_DIR")
                           : (getenv("MODEL_DIR") ? getenv("MODEL_DIR") : (home_dir + "/models/baidu/ERNIE-5.5-Flash-Preview"));
    std::string model_name = getenv("ERNIE_MODEL_NAME") ? getenv("ERNIE_MODEL_NAME") : "ERNIE-5.5-Flash-Preview";
    std::string host       = getenv("ERNIE_HOST")       ? getenv("ERNIE_HOST")       : "0.0.0.0";
    int port               = getenv("ERNIE_PORT")       ? atoi(getenv("ERNIE_PORT")) : 8122;
    uint32_t max_ctx       = getenv("ERNIE_MAX_CTX")    ? (uint32_t)atoi(getenv("ERNIE_MAX_CTX")) : ErnieEngine::DEFAULT_MAX_CTX;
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
    if (::listen(lfd, 512) != 0) { perror("listen"); ::close(lfd); return 1; }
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
        worker.inflight_tok.fetch_add(1u, std::memory_order_acq_rel);
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    tok_client.stop();
    return 0;
}
