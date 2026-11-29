# NInfer Volta (`sm_70`)

Native C++/CUDA LLM inference for **NVIDIA Tesla V100 32 GB (`sm_70`)**, ported from upstream [NInfer](https://github.com/Neroued/ninfer) (synced through `5aaa6486`, Volta inference commit `5ed940b0`).

Built to push both **DFlash2 / DSpark speculative decoding (`K=7`) with CUDA graphs** and **long-context prefill** close to the V100's compute and HBM2 ceilings—supporting both **Qwen3.5/3.8 27B (GDN + NVFP4)** at 232K context and **Inkling-2-Mini (48-layer looped Block-AttnRes MoE + PE-Lang ViT Vision + DSpark K=7)** with **441K FP8 KV tokens** and 4-lane concurrency inside a single 32 GB card with no Python inference runtime.

## Highlights

All headline figures are measured on a single **Tesla V100 PCIe 32 GB** (170 W, **stock 877.5 MHz HBM2**) running **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4** at **232K max context** (`int8` KV, `bf16` linear state, `8.59 GiB` pinned host cache, `prefill-chunk 2048`, vision + prefix reuse enabled, 2 lanes):

- **1.71× faster `0 → 230K` prefill (up to 1.86× at 200K–230K)**: full `0 → 230K` prefill drops from **11m 42s (`702.4 s`)** to **6m 52s (`411.6 s`)** — **1,023 tok/s** (`0→32K`), **815 tok/s** (`32K→64K`), **501 tok/s** (`125K→150K`), and **379 tok/s** (`200K→230K`).
- **104.8 tok/s single-stream decode at 1K** (**153.4 tok/s** peak request, **34.71 ms/round**, **1.04 s** TTFT; **+19.1%** faster 24K TTFT at `23.34 s` / `1,032 tok/s`).
- **156.7 tok/s aggregate 2-stream decode** (`78.0 + 78.8 tok/s` across 2 concurrent 256-token requests, peak VRAM **31,982 MiB**).
- **232K context fit & cache stability**: ~269.5K device KV tokens + 8.59 GiB pinned host prefix cache; verified across a 61-request 150K eviction stress + 230K warm-resumption run with **0 cache losses**, **11.18 GiB** peak RSS, and **0 KiB** server swap.
- **Lossless accuracy**: `wikipedia_en.txt` (`8K/4K`, `int8` KV, `bf16` linear state) **PPL 5.8397** vs prior `68f0d17c` **5.8393** (`+0.000075` NLL, `1,067.5 tok/s`); `ninfer-ppl-1m-v1 / quick` (`261,167` scored tokens) **PPL 4.2388** (`588.1 tok/s`).
- **No DFlash2 artifact repacking**: standard `pack_volta` v3 `.ninfer` artifacts prepack all DFlash2 Q8/Q4 weights in place on GPU at load time.

## Architecture & Volta Optimization Findings

Upstream NInfer targets Blackwell / Hopper (`sm_100`/`sm_120`) and drops `sm_70`. This port implements native Volta (`mma.sync.aligned.m8n8k4`) tensor-core kernels and runtime scheduling without assuming hardware FP4, FP8, BF16 tensor cores, or TMA. Every active Volta decode and prefill kernel is audited with `cuobjdump` for **`STACK:0 LOCAL:0`**.

### Prefill path (`5ed940b0`)

- **Volta HMMA prefill attention (`volta_prefill::prefill_kernel`, `REG:255 STACK:0`)**:
  - Uses **8 warps** (`128` grouped query rows/CTA, `2×2` warp HMMA tiles), **`Bc=64` overlayed K/V** in `96 KB` shared memory, **register-shuffled `P`** (zero shared-memory `P`), bank-conflict-free XOR swizzles for `Q`/`K`/`V`, `STS.128` `V` staging, double-buffered register prefetch, constant-stride `QK^T` addressing, and an unmasked interior causal fast path.
  - Microbenchmark throughput (stock 877.5 MHz): **147.6 → 59.19 ms/layer** (**55.7 TFLOPS**, **2.50×**) at 64K and **~445 → 181.59 ms/layer** (**54.5 TFLOPS**, **2.45×**) at 192K (`max_abs_diff = 3.05e-5`, ~1 BF16 ULP).
  - *Key Volta findings*: `128 rows/CTA` (`384` CTAs) decisively beats `64 rows/CTA` Q-in-registers (`768` CTAs, `82–99 ms/layer`) because halving CTA count cuts L2 K/V read traffic in half; staging FP16 K/V once via `gather` beats inline paged-INT8 dequantization inside every CTA (`59.9` vs `62.2 ms` at 64K; `181.6` vs `189.2 ms` at 192K).
- **Volta HMMA chunked GDN recurrence & prepare (`recurrence.cu`, `prepare.cu`, `v100/plan.cpp`)**:
  - Replaces software-emulated FP32 contractions with a dedicated **`DV=32` 4-warp `HMMA.884` recurrence kernel** (`30.7 KB` smem, **3 CTAs/SM**, `REG:136–145 STACK:0`, `194 → ~44 ms/chunk`, **~4.5×**) and a **4-warp `HMMA.884` `prepare_kernel`** (`20.5 KB` smem, `REG:70–78 STACK:0`, `47 → 4.8 ms/chunk`, **~9.8×**).
  - *Key precision finding*: quantizing the tiny `16×16` `solve @ R` and `mqk @ Delta` steps to FP16 with a lazy scale skip introduced `+0.000906` NLL drift on `wikipedia_en.txt` (`5.8446` vs `5.8393`). Executing `solve @ R` and `mqk @ Delta` in **exact FP32** (matching Blackwell TF32/FP32) alongside always-on power-of-2 dynamic scaling (`pow2_norm` targeting `[256, 512)`) eliminated **12×** of that drift (`+0.000075` NLL, `5.8397`) while removing barriers and staying at 3 CTAs/SM.
- **Hybrid CUTLASS Volta prefill GEMM & vectorized epilogue (`prepared_cutlass.cuh`)**:
  - Upgrades `VoltaGemm` to `GemmIdentityThreadblockSwizzle<8>` with hybrid **`128×128×32`** (`N >= 12288` or `M < 1024`) / **`128×256×32`** dispatch (`1,160 → 1,118 ms/chunk`, **85.4 TFLOPS** across all 256 prefill GEMMs at `M=2048`, up to `+20–30%` at `M=256–512`).
  - Adds a vectorized `float4`/`bf16x4` **`volta_finish_gemm_vec4`** fast path for SwiGLU and residual-add (`REG:38–55 STACK:0`).

### Decode & runtime path

- **Host-mapped DFlash2 gather weights**: keeps the 1.42 GiB token embedding and DFlash2 selector tables in pinned CUDA host memory so full 232K context + vision + 2 lanes fits inside 32 GB VRAM (`~31.2 GiB` peak).
- **Single-graph CUDA graphs + async GDN fold**: runs DFlash2 proposal and target verification in a single fused CUDA graph (`--cuda-graph`) while overlapping GDN `replay_fold` asynchronously on a side stream via `cudaEventWaitExternal` (`commit` overhead `0.04–0.05 ms/round`).
- **Load-time `VoltaQpn` prepacking & GroupMajor FP16 kernels**: prepacks all DFlash2 Q8/Q4 proposal weights (including `feature_projection` and 32-row-aligned shared `qkv`/`context_kv` slices) into coalesced quadpair-split-N layouts at load time (`draft` `4.42 ms/round` including context-KV append).
- **Fused GroupMajor FP16 target verification**: fuses RMSNorm, sigmoid-mul, SiLU-gated RMSNorm, and GDN norm+control into GroupMajor FP16 activations feeding tuned `volta_gm_qpn` NVFP4/FP8 GEMMs (`720–813 GB/s` sustained, per-shape warp scheduling, `__ldcs` streaming loads, branchless NVFP4 scale rebias).
- **8-lane subwarp GDN decode & BF16 linear state**: parallel `smem` Q/K normalization overlapped behind `__ldcs` state reads (`3` warp shuffles), single-wave `80×128` projected conv, `Tile=4` norm/control, native `sm_70` paged INT8 attention, and `--linear-state-dtype bf16` (FP32 internal recurrence with BF16 state storage, adding ~10.5K GPU KV tokens and halving host-cache state checkpoints).

## Benchmarks

All runs on a single **Tesla V100 PCIe 32 GB** (170 W, **stock 877.5 MHz HBM2**), **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4**, greedy (`temperature=0`), thinking off, 256 output tokens (decode sweeps), 232K context limit, `int8` KV, `8.59 GiB` host cache, vision, and 2 lanes.

### Long-context prefill scaling & cache stability (`0 → 230K`)

Incremental prefill across a single growing conversation (`prefill-chunk 2048`, DFlash2 `K=7` CUDA graphs, `bf16` linear state), comparing prior `68f0d17c` vs `5ed940b0` at stock 877.5 MHz:

| Context band | Prompt tokens | New tokens | `68f0d17c` | **`5ed940b0`** | Speedup | Marginal prefill | Cumulative `0→N` | Tool-call decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0 → 32K` | 32,326 | 32,234 | 39.4 s | **31.5 s** | **1.25×** | **1,023.0 tok/s** | 0m 32s | 133.7 tok/s |
| `32K → 64K` | 64,378 | 32,028 | 58.9 s | **39.3 s** | **1.50×** | **815.3 tok/s** | 1m 11s | 123.6 tok/s |
| `64K → 100K` | 100,430 | 36,028 | 88.8 s | **53.8 s** | **1.65×** | **670.3 tok/s** | 2m 05s | 114.1 tok/s |
| `100K → 125K` | 125,482 | 25,028 | 76.1 s | **44.5 s** | **1.71×** | **562.0 tok/s** | 2m 49s | 108.2 tok/s |
| `125K → 150K` | 150,534 | 25,028 | 87.7 s | **50.0 s** | **1.75×** | **500.7 tok/s** | 3m 39s | 103.1 tok/s |
| `150K → 175K` | 176,084 | 24,029 | 96.9 s | **54.0 s** | **1.80×** | **445.4 tok/s** | 4m 33s | 98.2 tok/s |
| `175K → 200K` | 201,137 | 25,029 | 112.7 s | **62.3 s** | **1.81×** | **401.8 tok/s** | 5m 35s | 94.3 tok/s |
| `200K → 230K` | 230,053 | 28,892 | 141.8 s | **76.3 s** | **1.86×** | **378.8 tok/s** | **6m 52s** *(was 11m 42s)* | 89.2 tok/s |

- **150K warm-cache & eviction stress (61 requests total)**: 21 warm continuations at ~150K–152K interleaved with 2 forced prefix edits, 2 approval interruptions, and 12 rounds × 2 competing 4.4K requests (~105K competing tokens) completed with **0 cache losses**, **0.99 s** median TTFT (`0.61–0.63 s` clean warm continuation, **1.12 s** worst, **0.23 s** exact repeat), and max **76** recomputed tokens.
- **230K warm resumption & memory**: after two competing 4.4K requests at 230,122 tokens, warm continuation retained `230,046 / 230,122` cached tokens (**1.37 s** TTFT); peak VRAM stayed at **31,982 MiB**, peak server RSS **11.18 GiB**, and **0 KiB** swap.

### Speculative modes at 1K context (18 cold natural-text requests: 6 prompts × 3 repeats)

| Mode | Mean tok/s | Peak req | TTFT (ms) | tok/rnd | ms/rnd | target / draft / commit (ms) | Device KV |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| MTP4 (`--spec mtp -k 4 --cuda-graph`, fp32 state) | **72.47** | — | 1,151.8 | 3.018 | 42.68 | 36.05 / 5.79 / 0.64 | ~259K |
| DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype fp32`, `68f0d17c`) | **103.96** | 155.99 | 1,098.2 | 3.626 | 34.86 | 30.08 / 4.55 / 0.05 | ~259K |
| DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype bf16`, `68f0d17c`) | **105.65** | **156.81** | 1,103.1 | 3.666 | 34.70 | 30.09 / 4.42 / 0.04 | ~269.5K |
| **DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype bf16`, `5ed940b0`)** | **104.84** | **153.37** | **1,042.7** | **3.640** | **34.71** | **30.09 / 4.42 / 0.05** | **~269.5K** |

`K=7` (`width <= 8`) stays within single-tile (`Tiles=1`) Volta HMMA verification and outperforms `K=11` (`100.8 tok/s`, `42.3 ms/rnd`) and `K=15` (`96.0 tok/s`, `38.4 ms/rnd`).

### Context sweep (DFlash2 K=7, `--cuda-graph`, `bf16` linear state, 232K capacity)

| Context | Mean prompt | Mean decode tok/s | TTFT (`68f0d17c` → `5ed940b0`) | Prefill tok/s | ms/rnd | target / draft / commit (ms) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Short (6 reqs) | 40 tok | **98.83** | `132.2 →` **127.9 ms** | 313.2 | 33.7 | 29.4 / 4.1 / 0.05 |
| 1K (18 reqs) | 1,044 tok | **104.84** | `1,103.1 →` **1,042.7 ms** | 1,001.2 | 34.71 | 30.09 / 4.42 / 0.05 |
| 6K (6 reqs) | 5,915 tok | **91.01** | `5,805.2 →` **5,316.8 ms** | **1,112.5** | 35.1 | 30.5 / 4.4 / 0.05 |
| 24K (6 reqs) | 24,088 tok | **81.88** | `27,788.9 →` **23,339.9 ms** *(+19.1%)* | **1,032.2** | 37.0 | 32.3 / 4.5 / 0.05 |

- **2-stream concurrency** (`--max-concurrency 2`, 2×256 tokens): **156.67 tok/s** aggregate (`78.03 + 78.82 tok/s`, peak VRAM `31,982 MiB`).

### Inkling-2-Mini (48-layer looped MoE + PE-Lang Vision + DSpark K=7)

Native Volta (`sm_70`) port and `HMMA.884` tensor-core optimization of **Inkling-2-Mini** (`Inkling2ForCausalLM`, `NVFP4_MUL` layers 0–19 + `MXFP8` layers 20–23, 128 routed experts top-8, BF16 dense/Vision/DSpark projections, relative-position SWA + FP8 global attention, 23-layer PE-Lang ViT Vision, and 3-layer DSpark `K=7` + Markov RNN speculative decoder). Works directly with the upstream `inkling2_mini.ninfer` artifact (**18.89 GiB**, no repacking).

**Volta `sm_70` optimizations:**
- **Softcap MoE (`NVFP4_MUL` + `MXFP8`, `h=2304, i=1152, e=128, k=8`)**: branchless FP16 bit-shift decode (`T <= 2`) plus expert-grouped Volta `HMMA.884` (`T >= 3`) with per-row power-of-two dynamic scaling, FP32 UE8M0 group-32 accumulation for MXFP8, and exact FP32 dynamic-range fallback.
- **Zero-workspace BF16 Volta `HMMA.884` (`bf16_a16_volta_hmma.cuh`)**: covers all 18 Inkling-2-Mini / DSpark / Vision BF16 shapes across `linear`, `linear_split`, `linear_pair`, `linear_bias`, `linear_swiglu`, and `topk_sigmoid_route` (`128`-K SMEM-staged 4-warp split-K QPN for `T=2..16`; register-prefetched 2D `HMMA.884` GEMM for `T >= 17`).
- **Relative softmax attention (`v100/hmma_tiled.cuh`)**: native `HMMA.884` (`Q·K^T`, `R·Proj^T`, and `P·V`) for both BF16 SWA and FP8 (`E4M3FN` + `UE8M0`) global paged caches across decode (`W=2..16`) and ragged prefill.
- **DSpark `group3` attention (`group3_volta.cuh`), `loop_message`, & `markov_head`**: native `HMMA.884` for DSpark's `24Q/8KV` (`GQA=3`) cyclic SWA and paged context attention, widened `loop_message` decode route (`kDecodeRows=32`), and V100 non-PDL / register-bounded `markov_head` kernels.

**Measured serving performance on Tesla V100 PCIe 32 GB** (`inkling2_mini.ninfer`, `fp8` global KV, `bf16` SWA KV, CUDA graphs, adaptive DSpark `K=7`, 4 lanes, greedy `temperature=0`, **stock 877.5 MHz HBM2**, `31,838 MiB` peak VRAM):

| Workload / Mode | Stock 877.5 MHz HBM2 | Notes |
| --- | ---: | --- |
| Short Prose (`53` tok, 256 gen) | **64.72 tok/s** | `TTFT 132.7 ms`, adaptive DSpark (`24.7%` acc, `24.1 ms/rnd`) |
| Code Copy-Edit (`217` tok, 196 gen) | **142.92 tok/s** | `TTFT 229.1 ms`, `73.9%` DSpark acceptance (`37.5 ms/rnd`) |
| 1.6K × 3 Cold Prompts (`1,589` tok) | **98.45 tok/s** | `1,523 tok/s` prefill (`TTFT 1,043.6 ms`), `38.1 ms/rnd` (`34.4` tgt / `3.8` drf) |
| Medium Prefill (`9.1K` tok) | **1,598.1 tok/s** | `TTFT 5.69 s`, decode **100.29 tok/s** (`51.9%` acc) |
| Long Prefill (`16.6K` tok) | **1,545.4 tok/s** | `TTFT 10.75 s`, decode **83.65 tok/s** (`40.6 ms/rnd`) |
| Vision 256×256 PNG + DSpark `K=7` | **140.4 tok/s** | `TTFT 175.5 ms` (`68.8%` acc, 4/4 quadrants verified) |
| 2-Stream Concurrent (`C=2`) | **89.58 tok/s wall** | `53.3 + 51.8 tok/s` per stream (`105.2 tok/s` active decode sum) |
| 4-Stream Concurrent (`C=4`) | **138.73 tok/s wall** | `37.1–38.8 tok/s` × 4 (`151.2 tok/s` active sum, `45.2 ms/rnd`) |

*Optimization speedup vs Phase 1 scalar port (measured at 1053 MHz HBM2): MTP0 `T=1` decode `36.8 → 82.5 tok/s` (**2.24×**), DSpark `K=7` short prose `12.2 → 62.3 tok/s` fixed / `75.6 tok/s` adaptive (**5.1×**), copy-edit code `24.4 → 144.4 tok/s` (**5.92×**), multi-K prefill `58.2 → 1,618–1,700 tok/s` (**29.2×**), and `C=4` concurrent `176.8 tok/s` aggregate.*

See [examples/configs/v100-inkling2-mini.toml](examples/configs/v100-inkling2-mini.toml) for the full 4-lane serving config (`18.9 GiB` Text + Vision + DSpark weights, `10.6 GiB` FP8 KV pool ≈ **441,505 tokens / 3.4 × 128K contexts**, `0 B` host cache).

## Requirements

- **GPU**: NVIDIA Tesla V100 32 GB (`sm_70`)
- **Host RAM**: ~24–32 GiB recommended when using an 8.59 GiB host prefix cache + host-mapped DFlash2 gather weights (~11.18 GiB peak RSS in 232K testing)
- **Toolchain**: Linux x86_64, CMake 3.28+, Ninja, C++20 compiler (GCC 13 tested), **CUDA 12.8 or 12.9** (CUDA 13 drops `sm_70`)
- **System libraries**: `libcurl`, `liburing`, `hwloc`, `libjpeg`, FFmpeg (see [build-system guide](docs/maintainer/build-system.md))
- **Kernel / container notes**: upstream uses `io_uring`, which requires `kernel.io_uring_disabled=0`, unlimited `memlock`, and `io_uring` allowed in your container seccomp profile if running under Podman/Docker

## Build

```bash
git clone https://github.com/drcain1/ninfer-volta.git
cd ninfer-volta
cmake --preset v100-release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DNINFER_ENABLE_DISTRIBUTED=OFF
cmake --build --preset v100-release --parallel 2
```

Binaries (`ninfer`, `ninfer-serve`, `ninfer-perplexity`) are built in `build/v100-release/apps/` alongside shared libraries in `build/v100-release/lib/`. On 32 GiB hosts, `--parallel 2` avoids memory pressure during large CUDA template compilations. Use `v100-dev` to build unit and model tests (see [tests/README.md](tests/README.md)).

## Model Conversion & Packing

NInfer uses v3 `.ninfer` model artifacts packed for Volta's weight layout (see [weight conversion](docs/weight-conversion.md) and [v2 upgrade tool](tools/upgrade_ninfer_v2_to_v3.py)). Existing `pack_volta` v3 artifacts containing DFlash2 weights work directly without repacking:

```bash
python3 -m tools.artifact.pack_volta model-v3.ninfer model-volta-v3.ninfer
```

## Serving

OpenAI- and Anthropic-compatible server configured for **DFlash2 K=7 + CUDA graphs** at **232K context** on a 32 GB V100:

```bash
./build/v100-release/apps/ninfer-serve /path/to/model-volta-v3.ninfer \
  --host 127.0.0.1 --port 8080 --model-id qwen3.8-27b \
  --max-context 232000 --context-capacity auto --kv-dtype int8 \
  --linear-state-dtype bf16 --prefill-chunk 2048 --max-concurrency 2 \
  --host-cache-capacity 9221505024B --prefix-reuse \
  --cuda-graph --spec dflash2 --draft-tokens 7 --spec-length-policy fixed \
  --proposal-head optimized --preserve-thinking --vision \
  --pending-timeout 600s --gpu-timing
```

Options you may want to adjust:
- Replace `--linear-state-dtype bf16` with `fp32` to store GDN recurrent states in FP32 (`~104 tok/s`, ~259K KV tokens).
- Replace `--spec dflash2 --draft-tokens 7 --spec-length-policy fixed` with `--spec mtp --draft-tokens 4` for models with MTP heads instead of DFlash2.
- Adjust `--max-context` and `--host-cache-capacity` to fit smaller host RAM budgets.

For **Inkling-2-Mini** (4-lane adaptive **DSpark K=7 + Vision + CUDA graphs**, ~441.5K FP8 KV tokens, direct upstream `.ninfer` artifact with no repacking):

```bash
./build/v100-release/apps/ninfer-serve \
  --config examples/configs/v100-inkling2-mini.toml \
  /path/to/inkling2_mini.ninfer
```

See [CLI](docs/cli.md), [serving](docs/serving.md), and [startup configuration](docs/startup-configuration.md) for the full option set.

## Verification & Scope

**Verified on V100 32 GB (`5ed940b0`, stock 877.5 MHz):**
- **Zero register spills (`STACK:0 LOCAL:0`)** audited via `cuobjdump` across all active Volta decode and prefill kernels (`volta_prefill::prefill_kernel`, `volta_chunk_recurrence_kernel`, GDN `prepare_kernel`, `volta_finish_gemm_vec4`, `volta_gm_qpn`, and Q8/Q4 proposal kernels).
- **FP64-reference op & real-model test suites**: `ninfer_softmax_attention_test` (**1,326/1,326**), `ninfer_gated_delta_net_test` (**400/400**), `ninfer_linear_projection_test` (**465/465 FP8 + 513/513 NVFP4**), `ninfer_linear_add_test` (**132/132 FP8 + 63/63 NVFP4**), `ninfer_linear_swiglu_test` (**74/74 FP8 + 79/79 NVFP4**), `ninfer_qwen3_5_dflash2_real_test` (20/20 accepted, `state_d2h=0 state_h2d=0`), and `ninfer_qwen3_5_dynamic_speculation_real_test` (W1/W4/W8 graph).
- **Perplexity (`ninfer-perplexity`, `8K/4K` windows, INT8 KV, BF16 linear state)**:
  - `wikipedia_en.txt` (`2,835` scored tokens): **PPL 5.8397** (`1,067.5 tok/s`) vs `68f0d17c` **5.8393** (`965.2 tok/s`, `+0.000075` NLL).
  - `ninfer-ppl-1m-v1 / quick` (`261,167` scored tokens across 4 domains): **PPL 4.2388** (`588.1 tok/s`).
- **End-to-end API qualification**: vision PNG smoke test (**161.5 tok/s**), embedded Qwen3.8 reasoning template (`xhigh`/`medium`/`low` accepted; `high` and `none`+thinking rejected with HTTP 400), 2-concurrent `xhigh` requests, and mid-stream SSE cancellation + slot reuse.
- **Inkling-2-Mini Volta (`feat/v100-inkling2-mini`)**: `ninfer_moe_softcap_test` (**441/441**), `ninfer_relative_softmax_attention_test` (**110/110**, BF16 + FP8), `ninfer_relative_attention_prepare_test` (**186/186**), `ninfer_relative_attention_chain_test` (**4/4**), `ninfer_loop_message_test` (**72/72**), `ninfer_sigmoid_route_test` (**52/52**), `ninfer_sliding_window_attention_test` (**556/556**, incl. `group3_volta`), `ninfer_softmax_attention_test` (**278/278** BF16 + **298/298** INT8), `ninfer_markov_head_test` (**39/39**), `ninfer_linear_{projection,split,pair,bias,swiglu}_test --format bf16` (**6,549/6,549**), `ninfer_linear_projection_test --format fp8/nvfp4` (**978/978**), `ninfer_gated_delta_net_test` (**400/400**), `ninfer_inkling2_execution_test --gpu`, `ninfer_inkling2_loading_test --gpu`, plus Vision + 4-lane `ninfer-serve` qualification.

**Known limitations / out of scope:**
- Qualified on **Tesla V100 PCIe 32 GB** with Qwen3.5/3.8 27B (GDN + NVFP4 + DFlash2/MTP) and **Inkling-2-Mini** (48-layer looped MoE + PE-Lang Vision + DSpark K=7). V100 16 GB, other Volta GPUs, and contexts above 232K are not qualified.
- Upstream QSA sparse-GQA and multi-GPU / expert-parallel MoE (`GLM-5.3-Flash`, `Qwen3.6-35B-A3B`) kernels are not ported to `sm_70` and remain unsupported on V100.

## Credits & License

Built on [Neroued/NInfer](https://github.com/Neroued/ninfer), with Volta porting work building on [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), [liujun-7788/ninfer-v3-v100](https://github.com/liujun-7788/ninfer-v3-v100), `ninfer-v100-fast`, and Infernix. Exact provenance and retained third-party notices are in [third_party/volta/NOTICE](third_party/volta/NOTICE).

Licensed under [Apache 2.0](LICENSE).
