# ernie-metal — Bare-Metal C++20 / Metal 4.1 + NAX Inference Engine for ERNIE-5.5-Flash-Preview

Custom single-Mac Apple Silicon (M5 Ultra, Metal 4.1 + NAX) bare-metal inference engine for **Baidu ERNIE-5.5-Flash-Preview** (280B total / 14B active, native MXFP4 routed experts + `[128,128]` blockwise FP8 dense/attention + bundled 3-layer DSpark MTP).

## Move 37 Round 7 Highlights (Single Apple M5 Ultra 512 GiB, `tops-mac-studio`, 100% Mathematically Lossless)

| Benchmark (`:8122` Live HTTP `ernie-http` & CLI) | R6 Baseline (`8828bd4`, 16 slots) | **R7 Winner (32 lazy adaptive slots)** | Delta |
|---|---:|---:|---:|
| **Cold Start (Engine / HTTP / Wall)** | `15.56s` (`16` lazy slots) | **`14.40s` / `14.41s` / `14.59s`** (`32` lazy slots, Zero-Xcode Metal 4.1 `0.06s`!) | **`-6.2%` (`-1.0s`!) w/ `2×` slots + 4-worker pool** |
| **Idle / Peak RSS & Swap (`MAX_CHUNK=5120`)** | `155.58` / `155.65 GiB`, `0.00 MB` | **`155.59` / `155.67 GiB`**, **`0.00 MB` swap** | **`+0.02 GiB` for `2×` slots (`32` vs `16`)!** |
| **`c1 T=0.0` Decode (median / peak / TTFT)** | `91.86` / `118.43 tok/s` / `92.37 ms` | **`103.14`** / `113.74 tok/s` / **`81.17 ms`** | **`+12.3%` med, `-12.1%` TTFT (`-11.2 ms`!)** |
| **`c1` `file_edit` Escalating PLD (`T=0.0`, 436 tok)** | `175.44 dec` / `158.93 e2e tok/s` | **`207.83 dec` / `185.26 e2e tok/s`** (`valid=True`) | **`+18.5%` dec / `+16.6%` e2e (`2.0×` vs DSpark!)** |
| **`c1 T=0.6` Decode (median / peak)** | `90.28` / `121.62 tok/s` | **`97.25`** / `120.19 tok/s` (`127.57` W2 peak) | **`+7.7%` med** |
| **`c4` Concurrent `T=0.0` TTFT** | `239.32 ms` | **`162.82 ms`** | **`-32.0%` TTFT** |
| **`c8` Concurrent `T=0.0` (`agg` / `sum` / TTFT · CLI)** | `244.50` / `286.14` / `307.26 ms` (`507.8` CLI) | `242.22` / **`289.16`** / **`210.91 ms`** (**`529.41`** CLI exact) | **`+1.1%` sum, `-31.4%` TTFT · `+4.3%` CLI** |
| **`c8` Concurrent `T=0.6` (`agg` / `sum`)** | `227.21` / `261.89 tok/s` | **`244.32` / `306.05 tok/s`** | **`+7.5%` agg / `+16.9%` sum!** |
| **`c16` Concurrent `T=0.0` (`agg` / `sum` / TTFT · CLI)** | `330.32` / `394.04` / `515.46 ms` (`622.6` CLI) | **`380.76` / `439.64 tok/s`** / **`330.78 ms`** (**`832.36`** CLI exact!) | **`+15.3%` agg / `+11.6%` sum / `-35.8%` TTFT · `+33.7%` CLI!** |
| **`c16` Concurrent `T=0.6` (`agg` / `sum` / TTFT)** | `304.84` / `359.91` / `303.84 ms` | **`342.59` / `389.32 tok/s`** / **`293.23 ms`** | **`+12.4%` agg / `+8.2%` sum / `-3.5%` TTFT!** |
| **`c32` Concurrent `T=0.0` (`agg` / `sum` / TTFT · CLI)** | Unsupported (`MAX_SLOTS=16`) | **`563.54` / `637.80 tok/s`** / **`555.31 ms`** (**`951.39`** CLI exact!) | **NEW (`+70.6%` agg / `+61.9%` sum over R6 max!)** |
| **`c32` Concurrent `T=0.6` (`agg` / `sum` / TTFT)** | Unsupported (`MAX_SLOTS=16`) | **`470.46` / `523.37 tok/s`** / **`487.06 ms`** | **NEW (`+54.3%` agg / `+45.4%` sum over R6 max!)** |
| **Full Backbone `B=40 / 48 / 64 / 80 / 96`** | `80.35 / 83.65 / 90.91 / 98.68 / 105.46 ms` | **`68.34 / 71.42 / 78.33 / 91.44 / 96.63 ms`** | **`-14.9% / -14.6% / -13.8% / -7.3% / -8.4%`!** |
| **`4K` Cold Prefill (`4,636` tok)** | `2,887.4 tok/s` (`1,605.6 ms`) | **`3,045.3 tok/s` (`1,522.3 ms`)** | **`+5.5%` (single-sweep `MAX_CHUNK=5120`!)** |
| **`4K` Warm Prefix Cache TTFT** | `80.91 ms` (`4,608` cached) | **`64.11 ms` (`4,620` cached)** | **`-20.8%` (`-16.8 ms`!)** |
| **`16K` Cold Prefill (`18,604` tok)** | `3,843.9 tok/s` (`4,839.8 ms`) | **`3,917.9 tok/s` (`4,748.4 ms`)** | **`+1.9%` (4 sweeps vs 5!)** |
| **`16K` Warm Prefix Cache TTFT** | `120.18 ms` (`18,560` cached) | **`87.12 ms` (`18,588` cached)** | **`-27.5%` (`-33.1 ms`!)** |
| **Quality & API Gates** | `ALL_PASS=True` | **`ALL_PASS=True`: `3/3` 16K Needle, Anthropic NS+SSE, `/v1/completions` NS+SSE, `L1 B=540` `0.0000` diff, CLI `c8/c16/c32` `diff=-1`, Zero-Xcode Runtime Metal 4.1, `0.00 MB` swap, `0` IOGPU errors** | **100% lossless (`p_hi+p_lo` preserved!)** |

### Move 37 Round 7 Engineering (`metal/kernels_r7.metal`, `src/engine.hpp`, `src/http_server.cpp`, `tokenizer_helper.py`, `native/metal_bridge.mm`)
- **Single-Weight-Read `BM=64` 8-SG Split-K FP8 NAX (`gemm_fp8_nax_sk_m64_r7`) + 3D `BM=32` Split-K (`gemm_fp8_nax_sk_m32_r7`)**: Eliminates the `+19.25 ms` `B=32 -> 40` Split-K cliff across `wo_a`/`wo_b`/`sh_w2`/`fc2_latent`! Uses single-read `BM=64` (`16 KiB` double-buffered `smW[2][64×64]`, 8 SGs -> 16×32/SG zero-spill) for `B=33..64` and 3D `BM=32` Split-K for `B=65..96`, cutting full-backbone verify `-13.8%` to `-14.9%` at `B=40..64` and `-7.3%` to `-8.4%` at `B=80..96`.
- **3-Bucket Concurrent Wave MXFP4 MoE (`moe_router_bkt_3way_r7`, `moe_build_buckets_3way_r7`, `moe_mxfp4_up/dn_seg64_unsorted_r7`)**: Splits active experts across `B = 12..600` into three concurrent dispatches sharing unsorted `mid[slot]` in a single GPU wave (zero extra barriers, `0.0000` `L1 B=540` diff): `c <= 2` -> zero-barrier 2-row GEMV (`ver_r3`), `3 <= c <= 16` -> 2-SG double-buffered `BM=16` NAX (`nax16_db`), and `c > 16` -> 8-SG `BM=64 BK=128` NAX (`seg64_unsorted_r7`). Combined with Hybrid Split-K, drives CLI `c16` to **`832.36 tok/s` (`+33.7%`)** and NEW `c32` to **`951.39 tok/s`**!
- **2-Source HCA Window Compressor (`hca_compress_windows_2src_r7`, `hca_comp_write_tail_r7`, `COMP_RING=256`) + `MAX_CHUNK=5120` + Exact Token-Boundary Prefix Cache**: Shrinks per-slot HCA compressor ring `4096 -> 256` (**`-535 MiB` saved per slot!**), unlocking `MAX_CHUNK=5120` (single-sweep `4K` `3,045 tok/s`, 4-sweep `16K` `3,918 tok/s`) at flat RSS AND Exact Token-Boundary Prefix Snapshots (storing the `<=127`-row partial HCA compressor tail in a single contiguous DMA copy = `17.8 MiB`, slashing `4K` warm TTFT `-20.8%` to `64.1 ms` and `16K` warm TTFT `-27.5%` to `87.1 ms`!).
- **Lazy Adaptive-Capacity `MAX_SLOTS=32` (`c32`!) + Capacity-Aware `pick_free_slot()` + 4-Worker Pre-Warmed `TokenizerPool` + Dual-Regime `BayesPruner` + Escalating `15 -> 31 -> 47` PLD**: Eagerly allocates only `slot 0` at `max_ctx`, lazily materializes `slots 1..31` at `4096` tokens (`~240 MiB/slot`, auto-growing via single-CB GPU DMA if needed) -> **`563.5 agg / 637.8 sum tok/s`** live HTTP `c32` at `155.67 GiB` Peak RSS (`+0.02 GiB` for `2×` slots!). Pre-warming Jinja2 across 4 parallel tokenizer workers cuts `c1` TTFT `-12.1%` (`81.2 ms`) and `c16` TTFT `-35.8%` (`330.8 ms`); separate greedy/stochastic `BayesPruner` tables eliminate cross-temperature bias; escalating `15 -> 31 -> 47` PLD pushes `file_edit` to **`207.8 dec / 185.3 e2e tok/s` (`+18.5%`)** losslessly!

## Move 37 Round 6 Highlights (Single Apple M5 Ultra 512 GiB, `tops-mac-studio`, 100% Mathematically Lossless)

| Benchmark (`:8122` Live HTTP `ernie-http` & CLI) | R5 Winner (`338f300`, `server.py`) | **R6 Winner (`ernie-http` Native C++20)** | Delta |
|---|---:|---:|---:|
| **Cold Start (Server Ready / Slots)** | `15.59s` (`8` lazy slots) | **`14.90s–15.56s`** (`16` lazy slots, `+0.02s` HTTP overhead!) | **2× max slots (`c16`), `-0.69s` best** |
| **Idle / Peak RSS & Swap (`MAX_CHUNK=4096`)** | `155.79` / `155.91 GiB`, `0.00 MB` | **`155.58` / `155.65 GiB`, `0.00 MB` swap** | **`-0.26 GiB` RSS with `2×` slots!** |
| **`c1 T=0.0` Decode (median / peak / TTFT)** | `94.80` / `110.0 tok/s` / `108.71 ms` | `91.86` / **`118.43 tok/s`** / **`92.37 ms`** | **`+7.7%` peak, `-15.0%` TTFT (`-16.3 ms`!)** |
| **`c1` `file_edit` PLD (`T=0.0`, 436 tok)** | `162.28 dec` / `147.91 e2e tok/s` | **`175.44 dec` / `158.93 e2e tok/s`** (`valid=True`) | **`+8.1%` dec (`+92%` vs DSpark-only!)** |
| **Thinking Mode Decode (`T=0.6`)** | `102.92 tok/s` | **`118.79 tok/s`** (`has_reasoning=True, has_content=True`) | **`+15.4%`** |
| **`c4` Concurrent `T=0.0` (`agg` / `sum` HTTP · CLI)** | `155.44` / `179.56` (`266.95` CLI) | **`159.42` / `189.64 tok/s`** (**`314.50`** CLI exact, `pf4 -41%`!) | **`+2.6%` / `+5.6%` HTTP · `+17.8%` CLI** |
| **`c4` Concurrent `T=0.6` (`agg` / `sum` / TTFT)** | `165.53` / `201.17` / `157.11 ms` | **`166.45` / `198.75 tok/s` / `152.47 ms`** | **`+0.6%` agg, `-3.0%` TTFT** |
| **`c8` Concurrent `T=0.0` (`agg` / `sum` HTTP · CLI)** | `225.69` / `275.65` (`357.35` CLI) | **`244.50` / `286.14 tok/s`** (**`507.81`** CLI exact, `pf8 -42%`!) | **`+8.3%` agg HTTP · `+42.1%` CLI** |
| **`c16` Concurrent `T=0.0` (`agg` / `sum` HTTP · CLI)** | Unsupported (`MAX_SLOTS=8`) | **`330.32` / `394.04 tok/s`** (**`622.59`** CLI exact, `pf16 -45%`!) | **NEW (`+46.4%` agg vs R5 `c8`, `+77%` vs R3 MoE!)** |
| **`c16` Concurrent `T=0.6` (`agg` / `sum` / TTFT)** | Unsupported (`MAX_SLOTS=8`) | **`304.84` / `359.91 tok/s` / `303.84 ms`** | **NEW (`+31.3%` agg / `+36.6%` sum vs R5 `c8`!)** |
| **`4K` / `16K` Warm Prefix Cache TTFT** | `84.19 ms` / `133.63 ms` | **`80.91 ms` / `120.18 ms`** (`4,608` / `18,560` cached) | **`-3.9%` / `-10.1%` (`-13.5 ms`!)** |
| **`4K` / `16K` Cold Prefill (`4,636` / `18,604` tok)** | `2,894.6` / `3,864.5 tok/s` | **`2,887.4` / `3,843.9 tok/s`** | Parity (`99.5%`) |
| **Quality & API Gates** | `3/3` 16K Needle, Anthropic, `/v1/completions` | **`ALL_PASS=True`: `3/3` 16K Needle, Anthropic NS+SSE, `/v1/completions` NS+SSE, CLI `c1==c4==c8==c16` `64/64` exact (`diff=-1`), L1 `0.0000` diff, `0` IOGPU errors** | **100% lossless (`p_hi+p_lo` preserved!)** |

### Move 37 Round 6 Engineering (`metal/kernels_r6.metal`, `src/http_server.cpp`, `src/bpe_detok.hpp`, `tokenizer_helper.py`, `src/engine.hpp`, `native/metal_bridge.mm`)
- **Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server (`build/ernie-http`)**: Eliminates Python, FastAPI/uvicorn, ctypes, and the O(N²) per-token detokenizer from the hot decode loop! Pairs a 5ns O(1) native ByteLevel BPE detokenizer (`src/bpe_detok.hpp`, 201,216 tokens) with a lightweight prompt-only `tokenizer_helper.py` sidecar (LRU-cached, loaded in parallel with weight loading -> `+0.02s` cold-start overhead!), dedicated `QOS_CLASS_USER_INTERACTIVE` C++ GPU worker with `M0` 15ms spin-then-wait and zero-penalty `TokGuard` burst coalescing, cutting `c1` TTFT `-15.0%` (`108.7 -> 92.4 ms`), `16K` warm cache TTFT `-10.1%` (`133.6 -> 120.2 ms`), and Peak RSS `-0.26 GiB` (`155.65 GiB`).
- **Move 37 Count-Split Double-Buffered `BM=16` MXFP4 NAX MoE (`moe_router_bkt_split_r6`, `moe_mxfp4_nax16_db_gu`, `moe_mxfp4_nax16_db_dn`)**: For `B = 12..96`, routes active experts with `c <= 2` tokens to zero-barrier 2-row GEMV (`ver_r3`) and experts with `c >= 3` tokens to a 2-SG (`64`-thread) double-buffered `17.0 KiB` `Ws[2][64×68]` zero-`smX` NAX kernel (1 barrier per `K=64`, reading MXFP4 weights ONCE for up to 16 tokens), executing both dispatches **concurrently** in the same wave with `0.0000` Layer-1 diff (`4.0696 == 4.0696`) and `64/64` exact `diff=-1` parity across `c4`/`c8`/`c16`! Slashes `T_verify` `-12.9%` (`B=24`), `-19.2%` (`B=32`), `-24.4%` (`B=48`), `-29.7%` (`B=64`), boosting CLI `c4` **`+20.7%` (`314.5 tok/s`)**, `c8` **`+48.2%` (`507.8 tok/s`)**, `c16` **`+77.0%` (`622.6 tok/s`)**, and cold burst prefill **`-41%` to `-45%`**!
- **Split Lazy `MAX_SLOTS=16` (`c16`!) + Two-Regime Global-Max `HETERO_BATCH` + Straggler Urgency**: Widens lazy `kv_arena_` to 16 slots (`+0.03 GiB` initial scratch, `16 MiB` rotating `CONST_RING`), adds ±30% Winsorized EMA timing calibration, per-regime draft latency tracking (`c4`/`c8`/`c16`), `0.35` remaining-token straggler urgency weighting, and `c8_m_cap=36` / `c16_m_cap=60` (`L_draft=3`) — unlocking **`330.3 agg / 394.0 sum tok/s`** live HTTP on `c16`!
- **13-Token Move 37 Prompt-Lookup Hybrid (`PLD`) & Zero-Extra-Commit Short Prefill**: Widens per-slot `pending_tap` from `8 -> 16` rows to verify up to 13 exact 6/8-gram PLD tokens in one target pass (`file_edit` **`175.4 dec / 158.9 e2e tok/s`**, `+8.1%` over R5!), skips redundant `flush_pending_prefill_dspark` commits on short prompts (`n < 128`, fusing DSpark ctx inject into Draft Step 0 for free), and lowers prefix snapshot threshold to `128` tokens.

## Move 37 Round 5 Highlights (Single Apple M5 Ultra 512 GiB, `tops-mac-studio`, 100% Mathematically Lossless)

| Benchmark (`:8122` Live HTTP & CLI) | R4 Winner (`22f7f04`) | **R5 Winner** | Delta |
|---|---:|---:|---:|
| **Cold Start (Server / Engine Ready)** | `15.59s` / `14.63s` (`4` eager slots) | **`15.59s` / `15.38s`** (`8` lazy slots, `metal+pso+idx=0.08s`) | **2× max slots, `-4.58 GiB` initial KV** |
| **`4K` Cold Prefill (`4,636` tok)** | `2,762.9 tok/s` (`1,678.0 ms`) | **`2,894.6 tok/s` (`1,601.6 ms`)** | **`+4.8%`** |
| **`16K` Cold Prefill (`18,604` tok)** | `3,621.7 tok/s` (`5,136.9 ms`) | **`3,864.5 tok/s` (`4,814.1 ms`)** | **`+6.7%`** |
| **`4K` / `16K` Warm Prefix Cache TTFT** | `84.69 ms` / `140.08 ms` | **`84.19 ms` / `133.63 ms`** | **`-0.6%` / `-4.6%`** |
| **`c1 T=0.0` Decode (median / peak / TTFT)** | `91.93` / `121.97 tok/s` / `109.81 ms` | **`94.80`** / `110.0 tok/s` / **`108.71 ms`** (`111.52` CLI exact) | **`+3.1%` med, `-1.1 ms` TTFT** |
| **`c1` `file_edit` PLD (`T=0.0`, 436 tok)** | `~91 tok/s` (DSpark only) | **`162.28 dec` / `147.91 e2e tok/s`** (`valid=True`) | **`+77%` (`1.77×`)** |
| **`c1 T=0.6` Decode (median / peak)** | `98.53` / `109.41 tok/s` | `98.45` / **`121.91 tok/s`** | **`+11.4%` peak** |
| **Thinking Mode Decode (`T=0.6`)** | `99.33 tok/s` | **`102.92 tok/s`** | **`+3.6%`** |
| **`c4` Concurrent `T=0.0` (`agg` / `sum`)** | `149.48` / `178.03 tok/s` (`256.2` CLI) | **`155.44` / `179.56 tok/s`** (**`266.95`** CLI exact) | **`+4.0%` HTTP / `+4.2%` CLI** |
| **`c4` Concurrent `T=0.6` (`agg` / `sum` / TTFT)** | `155.46` / `186.35 tok/s` / `~320 ms` | **`165.53` / `201.17 tok/s` / `157.11 ms`** | **`+6.5%` agg / `+8.0%` sum / `-51%` TTFT** |
| **`c8` Concurrent `T=0.0` (`agg` / `sum`)** | Unsupported (`MAX_SLOTS=4`) | **`225.69` / `275.65 tok/s`** (**`357.35`** CLI exact) | **NEW (`+51%` vs R4 `c4`!)** |
| **`c8` Concurrent `T=0.6` (`agg` / `sum` / TTFT)** | Unsupported (`MAX_SLOTS=4`) | **`232.25` / `263.47 tok/s` / `201.22 ms`** | **NEW (`+49%` vs R4 `c4`!)** |
| **Quality & API Gates** | `3/3` 16K Needle, Anthropic NS+SSE | **`3/3` 16K Needle, Anthropic NS+SSE, `/v1/completions` NS+SSE, CLI `0.0000` diff (`6.7104`)** | **100% lossless (`p_hi+p_lo` preserved!)** |
| **Memory & Swap (`MAX_CHUNK=4096`, `8` slots)** | `155.90 GiB` Peak (`8.18 GiB` scratch+KV), `0.0 MB` swap | **`155.79 GiB` Idle / `155.91 GiB` Peak (`3.60 GiB` scratch+slot0), `0.00 MB` swap** | **`-4.58 GiB` initial KV, `0` IOGPU errors** |

### Move 37 Round 5 Engineering (`metal/kernels_r5.metal`, `src/engine.hpp`, `src/weights.hpp`, `server.py`, `native/metal_bridge.mm`)
- **Move 37 Register-Shuffle Batched NAX MLA Indexer (`mla_indexer_score_r5`)**: Stages `Ks[32×136]` (`8.5 KB` TG -> 3× occupancy) ONCE across 16 query tokens (`16×` K-cache reuse) with zero `smS` threadgroup memory and a 3-op `simd_shuffle_xor(2, 4, 16)` head reduction — slashing `MLA idx @ 14K` from **`58.87 ms -> 30.72 ms` (`-47.8%`, `1.92×` faster!)**.
- **Exact `0.0000`-Diff 4-SG `9.5 KB` Double-Half Flash HCA & MLA Prefill (`hca_sdpa_exact4_r5`, `mla_sdpa_exact4_r5`)**: Halves TG SRAM (`18.5 KB -> 9.5 KB`, 3× occupancy) while preserving exact double-half `p_hi + p_lo` softmax accumulation + `attn_sink` + exact `precise::pow/cos/sin` invRoPE (`HCA sdpa -10.9%` @ pos=0, `-6.0%` @ pos=14K; `0.0000` logit diff `6.7104`!).
- **Bit-Exact 8-Token `bfloat4`-Staged mHC Mix (`mhc_mix_proj_f32_r5`)**: `16 KB` `smX[8][256]` cuts `fn[24, 16384]` DRAM reads 2× with identical FP32 reduction order (`mHC collapse x86`: **`22.07 ms -> 16.66 ms`, `-24.5%`!**).
- **Prefetch-Hoisted `BM=128 BN=64 BK=128` FP8 & BF16 NAX (`gemm_fp8_seg128_r5`, `gemm_bf16_seg128_r5`) + Tail `BM=64` MXFP4 MoE (`moe_mxfp4_up/dn_seg64_r5`)**: Hoists DRAM weight & scale loads ahead of `threadgroup_barrier` to overlap memory latency with MMA compute, and uses 1-accumulator `BM=64` MXFP4 MoE for small tail chunks (`B <= 600`).
- **Move 37 Cooldown-Guarded 6/8-Gram Prompt-Lookup Hybrid (`PLD`)**: Zero-overhead CPU n-gram matcher skips the 4.0 ms DSpark draft pass on exact 8-gram/6-gram matches at `T=0.0` with a 4-cycle cooldown guard on low acceptance — accelerating `file_edit` to **`162.3 tok/s`** (`+77%`) with 100% lossless target verification.
- **Split Lazy 8-Slot `kv_arena_` + Multi-Slot `prefill_batch_cold` + `TokGuard` Micro-Burst Coalescing**: Eagerly allocates only scratch + slot 0 (`3.60 GiB` vs `8.18 GiB`, `-4.58 GiB`!), lazily commits slots `1..7` in one `mm_residency_commit` on burst arrival, batches simultaneous short cold bursts in ONE weight sweep (`-51%` `c4` TTFT, `6.2×` `c8` cold prefill!), and tunes `c4_m_cap=24` / `c8_m_cap=28`.
- **Runtime, Cold Start & APIs**: `NSActivityLatencyCritical` + `QOS_CLASS_USER_INTERACTIVE` + `caffeinate -dims` (eliminates SSH/App Nap throttling), Zero-Xcode runtime Metal 4.1 compilation with parallel `dispatch_apply` PSO creation + 3-way parallel Safetensors indexing (`metal+pso+idx=0.08s` cached, `aux=0.01s`, `q8=0.06s`), and OpenAI `/v1/completions` (NS + SSE).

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
  - OpenAI `/v1/chat/completions` (SSE & non-stream, exact `enable_thinking` & `reasoning_effort` control), OpenAI `/v1/completions` (NS + SSE), and full Anthropic `/v1/messages` (non-stream & SSE streaming).

## Build & Run
```bash
# Install isolated Python dependencies
uv sync

# Build C++20 native HTTP server (`build/ernie-http`), dylib & test binary (Zero-Xcode runtime Metal 4.1 compilation supported on CommandLineTools-only hosts!)
make all

# Launch native C++20 OpenAI + Anthropic compatible HTTP server on :8122 (wrapped with caffeinate -dims)
./start.sh start
```

## Acknowledgements & Credits
- **[@LazyLocalLLM](https://github.com/LazyLocalLLM)** ([`glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra), [`opt-v8b`](https://github.com/LazyLocalLLM/glm53-m5-ultra)): `BM=128 BK=128` padded `Ws[64×136]` 8-SG NAX GEMM, direct-gather MoE prefill, and UltraFusion dual-die striping insights for Apple M5 Ultra.
- **[@u1tra_instinct](https://x.com/u1tra_instinct)** (`drowzeys` / Metal 4.1 + NAX cooperative tensor research): foundational Metal 4.1 `matmul2d` cooperative-tensor patterns and FlashMLA double-half `p_hi + p_lo` precision architecture.
- **[@ashxhart](https://x.com/ashxhart)** (`TensorFold` / Apple Silicon bare-metal inference): `NSActivityLatencyCritical` + `MTLSharedEvent` low-latency scheduling and bare-metal Apple Silicon serving architecture.
- **Baidu ERNIE Team** ([`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)): ERNIE-5.5-Flash architecture (mHC Hyper-Connections, HCA + Sparse MLA, Latent MoE, and 3-layer DSpark MTP).
- **Speculative & Prompt-Lookup Decoding Literature**: Yaniv Leviathan, Matan Kalman, Yossi Matias ([*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192), ICML 2023), Charlie Chen et al. ([*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318), 2023), and Apoorv Saxena ([*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding), 2023).
