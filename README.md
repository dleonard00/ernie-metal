# ernie-metal — Bare-Metal C++20 / Metal 4.1 + NAX Inference Engine for ERNIE-5.5-Flash-Preview

Custom single-Mac Apple Silicon (M5 Ultra, Metal 4.1 + NAX) bare-metal inference engine for **Baidu ERNIE-5.5-Flash-Preview** (280B total / 14B active, native MXFP4 routed experts + `[128,128]` blockwise FP8 dense/attention + bundled 3-layer DSpark MTP).

## Move 37 Round 4 Highlights (Single Apple M5 Ultra 512 GiB, `tops-mac-studio`, 100% Mathematically Lossless)

| Benchmark (`:8122` Live HTTP & CLI) | R3 Winner | **R4 Winner** | Delta |
|---|---:|---:|---:|
| **Cold Start (Wall / Engine Ready)** | `16.12s` / `15.67s` | **`15.59s` / `14.63s`** | **`-3.3%` / `-6.6%`** |
| **`4K` Cold Prefill (`4,636` tok)** | `2,153.8 tok/s` (`2.15s`) | **`2,762.9 tok/s` (`1.68s`)** | **`+28.3%`** |
| **`16K` Cold Prefill (`18,604` tok)** | `2,824.1 tok/s` (`6.59s`) | **`3,621.7 tok/s` (`5.14s`)** | **`+28.2%`** |
| **`B=2048` Prefill GPU (`pos=0` / `pos=14K`)** | `2,465.3` / `2,200.5 tok/s` | **`3,109.3` / `2,704.0 tok/s`** | **`+26.1%` / `+22.9%`** |
| **Thinking Mode Decode** | `96.36 tok/s` | **`99.33 tok/s`** | **`+3.1%`** |
| **`c1 T=0.0` Decode (median / peak)** | `96.14` / `114.88 tok/s` | `91.93` / **`121.97 tok/s`** (`110.65` CLI exact) | **`+6.2%` peak** |
| **`c1 T=0.6` Decode (median)** | `99.32 tok/s` | **`98.53 tok/s`** (`89.55` CLI exact) | Parity |
| **`c4` Concurrent `T=0.6` (`agg` / `sum`)** | `153.50` / `187.60 tok/s` | **`155.46` / `186.35 tok/s`** | **`+1.3%` agg** |
| **`B=1` GPU Profile Sum** | `18.62 ms` (`53.7 tok/s`) | **`17.90 ms` (`55.9 tok/s`)** | **`-3.9%`** |
| **`16K` Needle & Anthropic NS+SSE** | `3/3` PASS, PASS | **`3/3` PASS, PASS** | 100% lossless (`p_hi+p_lo` preserved!) |
| **Memory & Swap (`MAX_CHUNK=4096`)** | `155.90 GiB` / `0.00 MB` | **`155.90 GiB` / `0.00 MB` swap** | **ZERO extra RSS!** |

### Move 37 Round 4 Engineering & Credits (`metal/kernels_r4.metal`, `src/engine.hpp`, `native/metal_bridge.mm`)
- **Direct-Gather `BM=128 BN=64 BK=128` Padded `Ws[64×136]` 8-SG MXFP4 MoE (`moe_mxfp4_up_seg128_r4`, `moe_mxfp4_dn_seg128_r4`, `moe_build_buckets_128_r4`)**: Eliminates `moe_gather_x` completely; 256 threads map 1:1 to 256 exact 32-element MXFP4 blocks (`LatentMoE` `-28.8%` at `B=2048`!).
- **8-SG `BM=128 BN=64 BK=128` Padded `Ws[64×136]` L0-LUT FP8 Dense NAX (`gemm_fp8_seg128_r4`)**: Exact 128×128 FP8 scale block per `BK=128` iteration, supporting `groups >= 1` (`wo_a=8`) and fused `mul_sigmoid`/`add` epilogues (`HCA` `-12.6%`, `Dense L0` `-10%`).
- **Zero-RSS `MAX_CHUNK=4096` Pool A Aliased Scratch**: Doubles prefill chunk size from `2048 -> 4096` (2× expert occupancy, 2× fewer MoE weight loads at 16K!) at **`0.00 GiB` extra Peak RSS** (`155.90 GiB`).
- **Decode & Runtime**: Fused MLA `vha_mix_nax_sig_r4`, `B=5..15` fused 1-TG `router_topk_and_buckets` + `sh_w2 || moe_ver_gu` overlap (-42 barriers/verify), `M0` 15ms `MTLSharedEvent` spin-then-wait + `QOS_CLASS_USER_INTERACTIVE`, preserving exact double-half `p_hi + p_lo` Flash SDPA under ERNIE's `attn_sink`.
- **Credits**: `BM=128 BK=128` padded `Ws[64×136]` 8-SG NAX & direct-gather MoE architecture adapted from [@LazyLocalLLM](https://github.com/LazyLocalLLM/glm53-m5-ultra) (`opt-v8b`), building on `@u1tra_instinct` (`drowzeys`) and `@ashxhart` (`TensorFold`).

## Move 37 Round 2 Highlights (Single Apple M5 Ultra 512 GiB, `tops-mac-studio`, 100% Mathematically Lossless)

| Benchmark | Control 0 (oMLX/MLX) | `ernie-metal` v1 | **`ernie-metal` R2 Winner** | Gain vs v1 | Gain vs Control 0 |
|---|---:|---:|---:|---:|---:|
| **`c1 T=0.0` Decode (median / peak)** | `16.05` tok/s | `93.56` / `123.85` tok/s | **`105.98` / `122.47` tok/s** | **`+13.3%`** | **`6.60×`** |
| **`c1 T=0.6` Decode (median / peak)** | `16.24` tok/s | `74.59` / `80.72` tok/s | **`96.73` / `119.60` tok/s** | **`+29.7%` / `+48.2%`** | **`5.96×`** |
| **`c4` Concurrent `T=0.6` (agg e2e / sum_dec)** | `59.94` tok/s | `131.35` / `142.47` tok/s | **`144.91` / `156.72` tok/s** | **`+10.3%` / `+10.0%`** | **`2.42×` / `2.61×`** |
| **`c4` Concurrent `T=0.0` (agg e2e / sum_dec)** | — | — | **`152.54` / `172.42` tok/s** (`200.9` bin) | **`+16.1%` / `+21.0%`** | **`2.54×` / `2.88×`** |
| **`4K` Cold Prefill** | — | `1,141.8` tok/s | **`1,923.1` tok/s** (`2,262.8` bin) | **`+68.4%`** | — |
| **`16K` Cold Prefill (19.2K tok)** | `981.1` tok/s | `1,059.7` tok/s | **`1,969.1` tok/s** (`2,201.1` bin) | **`+85.8%` (`1.86×`)** | **`2.01×`** |
| **`16K` Warm Prefix Cache TTFT** | — | — | **`224.8 ms`** (`19,072/19,168` cached, **`43.3×`**) | — | — |
| **`16K` Needle-in-a-Haystack** | — | `3/3` PASS | **`3/3` PASS** (`10%`, `50%`, `90%`) | Exact | Exact |
| **Memory & Swap** | — | `168.0 GiB` | **`159.80 GiB` RSS, `+0.00 MB` swap** | `-8.2 GiB` | Zero swap |

## Move 37 Round 2 Key Architecture Upgrades (`metal/kernels_r2.metal`, `src/engine.hpp`)
- **Prefill NAX & Online-Flash Attention (`MAX_CHUNK=2048`, `COMP_RING=4096`)**:
  - Specialized double-buffered FP8 NAX GEMMs (`BM=32/64/128, BN=64, BK=64`) and split single-accumulator `BM=64, BN=64, BK=64` MXFP4 MoE NAX (`moe_mxfp4_nax_gate`, `moe_mxfp4_nax_up_situ`, `moe_mxfp4_nax_down`) with crossover `B > 160` via `moe_build_buckets_m(tile_m=32)`.
  - Online-Flash NAX `mla_sdpa_mpp_pf` (`7.2×`) and `hca_sdpa_mpp_pf` (`4.6×`, exact `attn_sink` + zero-shuffle fused inverse RoPE on dims `448..511`), batched per-head NAX MLA embed/unembed (`11-12×`), non-atomic NAX DSA indexer (`mla_indexer_score_nax_v2`), 4-pass 8-bit Radix Top-K (`mla_indexer_topk_radix8`), and 1-read-X `mhc_mix_proj_f32_allrows`.
- **Lossless DSpark Speculative Decoding (`c1` & `c4`)**:
  - **Q8_0 Draft LM Head (`875 MB`) + SLC-Resident Q8_0 VanillaMarkov (`54.7 MB`)**: 0% acceptance loss vs BF16 (`44.6% == 44.6%`) while cutting draft latency `-1.0 ms/cyc`; target remains 100% native BF16/FP8/MXFP4.
  - **Single-CB GPU Stochastic Candidate Filter & Sampler (`T > 0`)**: eliminates all 6 per-step CPU syncs and 201K-element CPU scans with exact Leviathan/Chen rejection sampling.
  - **Wald's-Identity Bayes-Optimal Depth Pruner (`c1`)** + **Multi-Stream Marginal-Cost `R*` Pruner (`c4`)** calibrated online via 8-bin Beta-EMA.
  - **Hoisted-LUT MXFP4 Verify MoE** (`B=7` `LatentMoE`: `23.29 -> 16.14 ms`) + **1-Read `gemv_fp8_1r_mb16`** (`B=12`: `61.8 -> 54.0 ms`).
- **Production Serving & APIs**:
  - Isolated `uv` `.venv` (`fastapi 0.168.3`, `uvicorn 0.58.0`, `transformers 5.27.1`, `tokenizers 0.23.3`, `httpx 0.29.0`).
  - OpenAI `/v1/chat/completions` (SSE & non-stream, exact `enable_thinking` & `reasoning_effort` control) + full Anthropic `/v1/messages` (non-stream & SSE streaming).

## Build & Run
```bash
# Install isolated Python dependencies
uv sync

# Build Metal 4.1 metallib + C++20 native dylib & test binary
make all

# Launch OpenAI + Anthropic compatible HTTP server on :8087
./ernie-metal
```
