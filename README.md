# ernie-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Baidu ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the 280B-parameter model (14B active per token) directly in its native 4-bit microscaling (`MXFP4`) Mixture-of-Experts and 8-bit floating-point (`FP8`) dense weight formats with its bundled 3-layer `DSpark` multi-token predictor — serving the model's **full native 1,048,576-token (1M) context window** with **6.8× faster** single-user generation and **4.0× faster** prompt reading than the stock server, with 100% mathematically identical output and zero macOS swap.

## Performance at a Glance

![ERNIE 5.5 Flash Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory) against the stock open-source `oMLX` / Apple MLX baseline server:

| Benchmark | Stock `oMLX` / MLX | `ernie-metal` | Improvement |
| :--- | ---: | ---: | :--- |
| **Single-User Speed (deterministic)** | 16.05 tokens/s | **109.9 tokens/s** (142.5 peak) | **6.8× faster** (78.1 ms time to first token) |
| **Single-User Creative (temperature 0.6)** | 16.24 tokens/s | **109.9 tokens/s** (139.1 peak) | **6.8× faster**, exact speculative sampling |
| **Thinking Mode (temperature 0.6)** | 16.3 tokens/s | **136.9 tokens/s** | **8.4× faster** (full reasoning & text blocks) |
| **Code & File Editing (prompt-lookup)** | 15.9 tokens/s *(15.0 end-to-end)* | **398.9 tokens/s** (330.3 end-to-end) | **25.0× faster** decode (**22.1×** end-to-end) |
| **4 Simultaneous Users (temperature 0.6)** | 59.9 tokens/s | **207.8 tokens/s** combined (156.6 end-to-end) | **3.5× faster** (217.3 deterministic) |
| **64 Simultaneous Users (deterministic)** | 52.7 e2e / 502.8 comb *(35/64 OK, queue cap 32)* | **1,294.9 tokens/s** combined (958.4 end-to-end) | **18.2× e2e / 2.6× comb** (64/64 OK; 1,687 CLI) |
| **64 Simultaneous Users (temperature 0.6)** | 55.5 e2e / 533.2 comb *(35/64 OK, queue cap 32)* | **1,041.3 tokens/s** combined (772.6 end-to-end) | **13.9× e2e / 2.0× comb** (64/64 OK) |
| **4K / 16K Cold Prompt Reading** | 1,206.1 / 981.1 tokens/s | **3,068 / 3,947 tokens/s** | **2.5× / 4.0× faster** (3/3 needle recall) |
| **4K / 16K Repeat Prompt Latency** | 518.0 / 1,169.5 ms exact *(1,622 / 1,939 ms tail)* | **0.35 ms / 0.44 ms** exact (**58.8 / 61.4 ms** tail-edit) | **1,480× / 2,658×** exact (**27.6× / 31.6×** tail-edit) |
| **Cold Start / Peak Memory / Swap** | 21.9 s / 144.9 GB / 0 MB swap | **14.4–16.4 s / 155.6 GB cold (200 GB peak @ 1M) / 0 MB swap** | **Full 1M context**, 64 elastic slots, 0 GPU errors |

### Full Native 1,048,576-Token (1M) Context Verification

Upgrading from the original 20K window to ERNIE-5.5's full native **1,048,576-token** context with fixed YaRN RoPE scaling (`factor = 16`, `original_max_position_embeddings = 65,536`, `beta_fast = 32`, `beta_slow = 1`), ring-buffered sliding-window KV caches, and a tiled 512 MB sparse indexer **improved** short-context generation while passing **5/5 needle-in-a-haystack** recall tests up to nearly 1 million tokens:

- **Needle-in-a-Haystack Recall (`5/5 PASS`):** Exact passkey retrieval verified across **65,207**, **130,410**, **260,760**, **521,485**, and **994,627 tokens** (`155.6 GiB` cold RSS, `200 GiB` peak physical memory footprint across the full ladder + prefix cache, **0.00 MB swap**), plus clean HTTP `400 context_length_exceeded` rejection at `1,048,577` tokens.
- **Faster Short-Context A/B vs. 20K Baseline:** Back-to-back A/B testing showed **+18.3% faster** single-user decode (**79.11** vs. 66.90 tokens/s, **+4.4 pp** higher `DSpark` speculative acceptance from fixed YaRN frequencies) and **98–103%** throughput retention across `c4`, `c8`, and `c16` concurrent streams.
- **Full API & Reasoning Parity:** Verified `enable_thinking: false`, `reasoning_effort` (`low`, `medium`, `high`), structured OpenAI `tool_calls`, OpenAI `/v1/completions`, and Anthropic `/v1/messages`.

## What This Engine Accomplishes

- **Full Native 1M Context Inside Unified Memory:** Serves ERNIE-5.5-Flash's full **1,048,576-token** window using exact YaRN RoPE scaling, ring-buffered local attention caches (5.7× smaller KV per slot at 1M — just **8.87 GB/slot** vs. 50.6 GB linear), and an elastic multi-tier KV pool (`4K → 32K → 131K → 262K → 524K → 1M`) so cold memory stays at **155.6 GB**.
- **Full Native Precision Without Requantization:** Executes ERNIE-5.5-Flash directly from its untouched native 4-bit (`MXFP4`) experts, 8-bit (`FP8`) dense layers, and 16-bit (`BF16`) output head while preserving double-precision softmax stability under ERNIE's attention sinks.
- **6.8× Faster Single-User & 1,295 tokens/s Multi-User Serving:** Sustains **110 tokens/s** median (up to **142.5 tokens/s** peak) for a single user and scales cleanly to 64 simultaneous streaming users at **1,294.9 tokens/s** combined throughput inside **155.7 GB** of unified memory.
- **Sub-Millisecond Repeated Prompts:** Reuses live conversation slots and bounded per-snapshot prefix caches so exact repeated 4K and 16K prompts respond in **0.35–0.44 ms** — even when restored from an evicted cache snapshot.
- **Drop-In OpenAI & Anthropic APIs:** Serves OpenAI `/v1/chat/completions`, `/v1/completions`, and Anthropic `/v1/messages` (streaming and non-streaming) with full thinking/reasoning controls (`enable_thinking`, `reasoning_effort: low/medium/high/none`), structured tool calling, and automatic runtime Metal 4.1 shader compilation (no full Xcode needed).

## How We Achieved These Improvements

- **Exact YaRN RoPE, Ring-Buffered Local KV & Tiled Sparse Indexer:** Replaced runtime `pow()` calls with exact precomputed FP32 YaRN inverse-frequency tables and `precise::cos`/`sin` range reduction so rotary phases remain exact past 65K up to 1M tokens. Converting the 37 local attention caches and 3 draft context caches into power-of-2 ring buffers shrinks 1M-context KV memory by **5.7×**, while tiling the sparse indexer inside a fixed 512 MB scratch buffer eliminates a 21.5 GB scratch allocation at 1M with zero overhead below 26K tokens.
- **Compact 3-Workgroup-Per-Core Apple M5 Matrix Kernels:** Designed 8.5 KB tiled Apple Metal 4.1 matrix kernels across the 8-bit dense layers, 4-bit Mixture-of-Experts layers, and both the 8-bit draft and 16-bit target output heads. By reading the large output-head weights once per batch and tripling GPU core occupancy, draft output-head latency dropped by **4.4×** and multi-user verification scaled cleanly to 64 streams.
- **3-Way Concurrent Wave Mixture-of-Experts & Ragged 3D Batching:** Dynamically partitions active experts in a single GPU wave based on how many tokens route to each expert (lightweight vector kernels for 1–2 tokens, compact matrix tiles for medium buckets, and wide direct-gather tiles for heavy buckets). Collapsed thousands of per-user attention and draft-injection dispatches into single 3D ragged GPU calls.
- **Lossless 3-Layer `DSpark` Speculative Decoding & Prompt-Lookup Editing:** Uses an 8-bit draft head and an on-chip cache-resident Markov table to predict multiple tokens ahead, verified in one target pass using exact greedy or unbiased stochastic rejection sampling. For deterministic code editing, escalating prompt-lookup matching proposes up to 127 verbatim tokens per step, reaching **398.9 tokens/s**.
- **Lockstep Attention & Elastic 64-Slot Memory Pool:** Shares key-value tiles in on-chip cache across 32 attention heads per GPU workgroup while preserving exact double-half softmax accumulation, pushing 16K cold prompt reading to **3,947 tokens/s**. Adaptive prefill chunking, lazy 4K–1M slot growth, and automatic idle-slot reclamation keep memory safely bounded with zero swap growth.
- **Native C++20 Server & Async GPU Event Chaining:** Replaced Python on the decode hot path with a native C++20 HTTP server, an 8-worker prompt tokenizer pool, and GPU-side event chaining that runs prefix snapshot saves and draft-context updates asynchronously after the first token is streamed.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **67.3%** raw overall → **67.3%** nuanced adjusted overall (**+0.0 pts**; clean output formatting).
- **Standout Suites:** `GSM8K` **100.0%**, `SEAL-Tools` **93.3%**, `AMC/AIME` **90.0%** (`MMLU-Redux` 70.0%, `Multilingual MMLU` 70.0%).
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and iteratively improved using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a rigorous engineering process:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Guides roofline analysis on Apple M5 Ultra, baseline measurement against stock servers, noise-controlled A/B experiments, and strict accuracy verification across single-user, multi-user, and 16K long-context tests.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Prompts structural reframing whenever incremental tuning stalls, inspiring the 3-way concurrent Mixture-of-Experts wave, 8.5 KB 3-workgroup-per-core matrix kernels, and deferred sub-millisecond exact-repeat prefix caching.

Every optimization in this engine was validated end-to-end over live HTTP with zero swap growth, zero GPU errors, and exact output parity across single-user, multi-user, and 1M-token long-context tests.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings.
- **Software:** macOS 26.2 or newer, Xcode Command Line Tools (`clang++` with C++20 support; full Xcode is optional because Metal 4.1 shaders compile automatically at runtime), and [`uv`](https://docs.astral.sh/uv/) for isolated Python dependencies.

### Download Weights

```bash
hf download baidu/ERNIE-5.5-Flash-Preview \
  --local-dir "$HOME/models/baidu/ERNIE-5.5-Flash-Preview"
```

### Build & Run

```bash
# 1. Install isolated Python dependencies (prompt tokenizer helper)
uv sync

# 2. Build the native C++20 HTTP server, shared library, and test binary
make all

# 3. Start the server on port 8122
./start.sh start

# Check status or stop cleanly
./start.sh status
./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API
curl -s http://127.0.0.1:8122/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "baidu/ERNIE-5.5-Flash-Preview",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic Messages API
curl -s http://127.0.0.1:8122/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "baidu/ERNIE-5.5-Flash-Preview",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **[@LazyLocalLLM](https://github.com/LazyLocalLLM)** ([`glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra)) — for 8-subgroup bank-conflict-free matrix tiling, direct-gather Mixture-of-Experts prefill, and Apple M5 Ultra dual-die memory striping insights.
- **[@u1tra_instinct](https://x.com/u1tra_instinct)** (`drowzeys`) — for foundational Metal 4.1 cooperative-tensor matrix multiplication patterns, compact 3-workgroup-per-core kernel layouts, and lockstep multi-head attention design.
- **[@ashxhart](https://x.com/ashxhart)** (`TensorFold`) — for macOS latency-critical process scheduling, GPU-side event chaining, and bare-metal Apple Silicon serving architecture.
- **Baidu ERNIE Team** — for releasing [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) with its hybrid attention, Latent Mixture-of-Experts, and bundled 3-layer `DSpark` speculative predictor.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al.** — [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) and [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) for mathematically lossless speculative sampling.
- **Apoorv Saxena** — [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding) for lossless prompt n-gram drafting.
- **Lianmin Zheng et al. (SGLang / RadixAttention)** — [SGLang](https://github.com/sgl-project/sglang) and [*Efficiently Programming Large Language Models using SGLang*](https://arxiv.org/abs/2312.07104) for exact prefix-cache reuse and zero-copy slot-affinity concepts.
- **Agentic Optimization Playbooks:** [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
