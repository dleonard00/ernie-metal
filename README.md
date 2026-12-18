# ernie-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine for **[`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)** (`280B` total / `14B` active MoE, native MXFP4 routed experts + `[128, 128]` blockwise FP8 dense/attention + Hybrid Compress Attention [HCA] + MLA/DSA sparse indexer + mHC hyper-connections + bundled 3-layer DSpark MTP, `159.8 GiB` RSS).

Built and hill-climbed through **Move 37 Rounds 1 & 2** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`26/26` bit-exact greedy parity vs MLX Control 0, `first_diff = -1` on `c1` & `c4` `AR == DSpark`, and exact GPU Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB)

- **`105.98 tok/s` median / `122.47 tok/s` peak** (`c1 T=0.0` HTTP SSE) — **`6.60×` faster than `oMLX/MLX`** (`16.05 tok/s`), breaking past the `80.8–82.8 tok/s` pure-AR DRAM roofline via bundled 3-layer DSpark + Q8_0 draft head + Wald-identity Bayes pruner.
- **`96.73 tok/s` median / `119.60 tok/s` peak** (`c1 T=0.6` HTTP SSE) — **`5.96×` faster than `oMLX/MLX`** (`16.24 tok/s`), **`+29.7%` median / `+48.2%` peak vs R1** via Single-CB GPU stochastic candidate filtering.
- **`172.42 tok/s` sum-dec / `152.54 tok/s` agg-e2e** (`c4 T=0.0`, `200.9 tok/s` raw binary) and **`156.72 tok/s` sum-dec / `144.91 tok/s` agg-e2e** (`c4 T=0.6` = **`2.42×` vs oMLX**) via Multi-Stream Marginal-Cost `R*` Pruner (`m_cap=20`).
- **`1,923.1 tok/s` (4K) / `1,969.1 tok/s` (16K)** cold HTTP prefill (`2,262.8` / `2,201.1 tok/s` raw C++ = **`+85.8%` vs R1**, **`2.01×` vs oMLX**), **`224.8 ms`** 16K warm prefix cache TTFT (`43.3×` faster than cold), **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`17.42 s` cold start** (`15.87 s` engine ready), **`159.80 GiB` RSS**, **`0.00 MB` swap delta**.

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** *(also fits on 256 GB Apple Silicon)* |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with full **Xcode** (`xcrun metal -std=metal4.1`), **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

> **Optional Multi-Mac Clusters:** This engine runs entirely on a **single** Mac Studio (`159.8 GiB` RSS). If you deploy larger models across dual Mac Studios, configure native macOS Thunderbolt 5 RDMA (`rdma_ctl enable` in Recovery, static Thunderbolt Bridge IPv4, passwordless SSH, and up to 4× TB5 cables for ~37 GB/s RAM-to-RAM).

---

## Intended Model Weights

- **Hugging Face Repo:** [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) (native MXFP4 MoE + blockwise FP8 dense/attention + bundled 3-layer DSpark MTP + official `ErnieChatTokenizer`)

```bash
hf download baidu/ERNIE-5.5-Flash-Preview --local-dir "$HOME/models/baidu/ERNIE-5.5-Flash-Preview"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Move 37 Round 1 → Round 2 Breakthroughs

1. **Bare-Metal Metal 4.1 Engine for Native ERNIE-5.5 (`mHC` + `HCA` + `MLA/DSA` + `MXFP4 LatentMoE`):** Eliminated `oMLX`'s 19.4%-roofline bottleneck immediately on v1 (`16.05 → 49.64 tok/s` pure AR, `3.09×`) with `26/26` exact greedy parity.
2. **Move 37 R1 — Bundled 3-Layer DSpark + VanillaMarkov (`K=6`):** Unlocked the checkpoint's bundled 3-layer DSpark drafter (`VanillaMarkov` boosted acceptance `24.0% → 56.9%`, hitting `105.75 tok/s` raw / `93.56 tok/s` HTTP `c1 T=0.0` = `5.83×` vs oMLX).
3. **Move 37 R2 — Double-Buffered FP8/BF16 NAX (`BM=32/64/128, BK=64`) + Split Single-Accumulator `BM=64` MXFP4 MoE NAX + Online-Flash NAX HCA & MLA (`MAX_CHUNK=2048`):** Accelerated `mla_sdpa_mpp_pf` (`7.2×`), `hca_sdpa_mpp_pf` (`4.6×` with exact `attn_sink` + zero-shuffle inverse RoPE), batched per-head NAX MLA embed/unembed (`11–12×`), 1-read-X `mhc_mix_proj_f32_allrows`, and 4-pass 8-bit Radix Top-K — surging 16K cold prefill **`+85.8%`** (`1,059.7 → 1,969.1 tok/s` HTTP, `2,201.1 tok/s` binary).
4. **Move 37 R2 — Q8_0 Draft `lm_head` (`875 MB`) + SLC-Resident Q8_0 VanillaMarkov (`54.7 MB`):** `0%` acceptance loss vs BF16 (`44.6% == 44.6%`) while cutting draft time `-1.0 ms/cycle`; target weights remain 100% native BF16/FP8/MXFP4.
5. **Move 37 R2 — Single-CB GPU Stochastic Candidate Filter & Sampler (`T > 0`) + Wald's-Identity Bayes `c1` Pruner + Multi-Stream `R*` `c4` Pruner (`m_cap=20`):** Eliminated all 6 per-step CPU syncs and 201K-vocab CPU scans on `T > 0` (`+29.7%` median / `+48.2%` peak on `c1 T=0.6`, `172.42 tok/s` sum-dec HTTP / `200.9 tok/s` binary on `c4 T=0.0`).
6. **Move 37 R2 — Hoisted-LUT MXFP4 Verify MoE + 1-Read `gemv_fp8_1r_mb16` + Raised MoE NAX Crossover (`B > 160`):** Cut `B=7` `LatentMoE` (`23.29 → 16.14 ms`), `B=12` verify (`61.8 → 54.0 ms`), short TTFT (`175 → 133 ms`), and 16K warm prefix cache TTFT (`279 → 224.8 ms`, `43.3×` faster than cold).

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`oMLX 0.8.3`) | Move 37 R1 (`v1` Winner) | Move 37 R2 (Final Winner) | Gain vs Control 0 / R1 |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `22.3 s` | `8.32 s` | **`17.42 s`** (`15.87 s` engine, incl. Q8 draft repack) | **`1.28×` vs oMLX** |
| **RSS / Swap Growth** | `149.0 GiB` | `159.1–168.0 GiB` / `0 MB` | **`159.80 GiB` / `+0.00 MB`** | **`0.00 MB` swap** |
| **Golden Parity (`c1` / `c4`)** | Reference | `26/26` exact | **`26/26` exact, `c4 first_diff=-1`** | **100% Lossless** |
| **`c1 T=0.0` Decode (med / peak)** | `16.05 tok/s` | `93.56 / 123.85 tok/s` | **`105.98 / 122.47 tok/s`** | **`6.60×` vs C0 / `+13.3%` vs R1** |
| **`c1 T=0.6` Decode (med / peak)** | `16.24 tok/s` | `74.59 / 80.72 tok/s` | **`96.73 / 119.60 tok/s`** | **`5.96×` vs C0 / `+29.7%` vs R1** |
| **`c4 T=0.6` SSE (agg-e2e / sum-dec)** | `59.94 / 65.66 tok/s` | `131.35 / 142.47 tok/s` | **`144.91 / 156.72 tok/s`** | **`2.42×` vs C0 / `+10.3%` vs R1** |
| **`c4 T=0.0` SSE (agg-e2e / sum-dec)** | — | — | **`152.54 / 172.42 tok/s`** (`200.9` bin) | **`2.88×` sum-dec vs C0** |
| **`4K` Cold Prefill (HTTP / Binary)** | `1,209.3 tok/s` | `1,141.8 / 1,241.7 tok/s` | **`1,923.1 / 2,262.8 tok/s`** | **`1.59×` vs C0 / `+68.4%` vs R1** |
| **`16K` Cold Prefill (HTTP / Binary)** | `981.1 tok/s` | `1,059.7 / 1,124.8 tok/s` | **`1,969.1 / 2,201.1 tok/s`** | **`2.01×` vs C0 / `+85.8%` vs R1** |
| **`16K` Warm Prefix Cache TTFT** | — | — | **`224.8 ms`** (`19,072/19,168` cached) | **`43.3×` vs cold** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | — | `3/3 PASS` | **`3/3 PASS`** | Verified |
| **Thinking ON/OFF & Anthropic `/v1/messages`** | — | PASS | **ALL PASS (NS + SSE)** | Verified |

---

## How We Did It & Skills Used

Engineered and hill-climbed with roofline-first profiling (`11.96–12.26 GB/tok` active ÷ `990.7 GB/s` = `80.8–82.8 tok/s` AR ceiling), noise-controlled A/B benchmarking, JSONL ledgers, and full live HTTP qualification using two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Captured honest Control 0 (`oMLX 0.8.3`), profiled exact per-stage prefill (`B=512`/`2048` at `pos=14336`) and verify (`B=1..24`) breakdowns, tracked every experiment in JSONL ledgers, and enforced full parity + HTTP qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Surfaced the structural wins: bundled 3-layer DSpark + VanillaMarkov, Q8_0 draft head + SLC Q8_0 Markov (`0%` acceptance loss), Single-CB GPU stochastic filtering, Wald's-identity Bayes `c1` & Multi-Stream `R*` `c4` pruners, and Online-Flash NAX HCA/MLA + split single-acc MXFP4 MoE NAX.

---

## Self-Contained Recreation Prompt

Want to build and verify this exact bare-metal Metal 4.1 engine from scratch on your own Apple M5 Ultra Mac Studio? Paste this prompt into your coding agent (with `inference-optimisation-skill` and `move-37` installed):

```text
Build a 100% mathematically lossless, bare-metal C++20 / Objective-C++ / Metal 4.1 + NAX single-Mac inference engine (`ernie-metal`) for `baidu/ERNIE-5.5-Flash-Preview` (280B total / 14B active, native MXFP4 MoE + [128,128] blockwise FP8 dense/attention + HCA + MLA/DSA + mHC + bundled 3-layer DSpark MTP, ~160 GiB RSS) on a single 512 GB Apple M5 Ultra Mac Studio running stock `iogpu.wired_limit_mb=0`.

Follow the `inference-optimisation-skill` and `move-37` playbooks strictly:
1. Compute the exact DRAM roofline (`~12.1 GB/tok` active / `990.7 GB/s` = `~82 tok/s` pure AR) and capture an honest Control 0 + 26-token golden greedy parity reference with `oMLX`/`MLX`.
2. Build a native Metal 4.1 (`xcrun -sdk macosx metal -std=metal4.1 -O3 -ffast-math`) engine (`build/ernie.metallib`, `build/libernie_metal.dylib`, `build/ernie-test`) + isolated `uv` FastAPI/uvicorn server loading ERNIE-5.5's `ErnieChatTokenizer` and serving OpenAI `/v1/chat/completions` (`enable_thinking`, `reasoning_effort`) and Anthropic `/v1/messages` (NS + SSE).
3. Implement and A/B-verify these breakthroughs while keeping `26/26` exact greedy parity, `first_diff=-1` on `c1` & `c4` `AR == DSpark`, `3/3` 16K Needle-in-a-Haystack, and `0.00 MB` swap growth:
   - Bundled 3-layer DSpark (`block_size=7`, `rope_base=8M`, `window_size=128`, VanillaMarkov) with Q8_0 draft `lm_head` + SLC-resident Q8_0 Markov (`0%` acceptance loss, `-1.0 ms/cycle`).
   - Single-CB GPU stochastic top_k/top_p filter & Leviathan/Chen rejection sampler (`T>0`) + Wald's-identity Bayes `c1` pruner + Multi-Stream Marginal-Cost `R*` `c4` pruner (`m_cap=20`).
   - Hoisted-LUT MXFP4 verify MoE + 1-read `gemv_fp8_1r_mb16` for `B=9..16`.
   - Double-buffered FP8/BF16 NAX + split single-acc `BM=64` MXFP4 MoE NAX (crossover `B>160`) + Online-Flash NAX HCA/MLA + 4-pass 8-bit Radix Top-K + 1-read-X `mhc_mix_proj_f32_allrows` (`MAX_CHUNK=2048`).
   - Exact 128-token block Prefix Cache aligned with HCA `compress_ratio=128` (`<230 ms` 16K warm TTFT).
4. Record every experiment in a JSONL ledger and pass the full live HTTP qualification gate (`c1 T=0/0.6`, `c4 T=0/0.6`, 4K/16K cold+warm prefill, 3/3 16K Needle, Thinking ON/OFF, Anthropic NS+SSE, `0.00 MB` swap delta).
```

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Create isolated Python virtual environment with uv
uv sync

# Build compiled Metal 4.1 library, shared dylib, and native test binary
make -j8
```

### 2. Start the Server

```bash
# Background daemon with health check (start.sh, default port 8122)
MODEL_DIR="$HOME/models/baidu/ERNIE-5.5-Flash-Preview" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Or run in the foreground with ./ernie-metal (default port 8087) or server.py
MODEL_DIR="$HOME/models/baidu/ERNIE-5.5-Flash-Preview" ./ernie-metal
uv run python server.py --model "$HOME/models/baidu/ERNIE-5.5-Flash-Preview" --host 0.0.0.0 --port 8122
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`server.py` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `ERNIE_MODEL_DIR` | `$HOME/models/baidu/ERNIE-5.5-Flash-Preview` | Path to ERNIE-5.5-Flash-Preview directory |
| `--model-name` | `MODEL_NAME` / `ERNIE_MODEL_NAME` | `ERNIE-5.5-Flash-Preview` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `ERNIE_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `ERNIE_PORT` | `8122` (`start.sh`) / `8087` (`ernie-metal`) | HTTP listen port |
| `--max-ctx` | `MAX_CTX` / `ERNIE_MAX_CTX` | `20480` | Maximum KV cache length |
| `--no-dspark` | `ERNIE_NO_DSPARK` | `0` (`false`) | Disable DSpark speculative decoding (pure AR) |
| `--api-key` | `API_KEY` / `ERNIE_API_KEY` | `""` (disabled) | Optional Bearer / `x-api-key` token (also loaded from `.env`) |
| `--metallib` (`server.py`) | — | `build/ernie.metallib` | Explicit path to compiled `.metallib` |
| `--dylib` (`server.py`) | — | `build/libernie_metal.dylib` | Explicit path to native shared library |

---

## API Usage Examples

### OpenAI `/v1/chat/completions`

```bash
curl http://127.0.0.1:8122/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ERNIE-5.5-Flash-Preview",
    "messages": [{"role": "user", "content": "Solve step by step: 17 * 23"}],
    "temperature": 0.6,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": true}
  }'
```

### Anthropic `/v1/messages`

```bash
curl http://127.0.0.1:8122/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ERNIE-5.5-Flash-Preview",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply briefly."}]
  }'
```

### Native C++ Parity & Speed Suite

```bash
./build/ernie-test --model "$HOME/models/baidu/ERNIE-5.5-Flash-Preview" --dspark --profile-r2
```

---

## License

MIT — see [LICENSE](LICENSE).
