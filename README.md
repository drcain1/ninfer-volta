# NInfer Volta (`sm_70`)

Native C++/CUDA LLM inference for **NVIDIA Tesla V100 32 GB (`sm_70`)**, ported from upstream [NInfer](https://github.com/Neroued/ninfer) (synced through `5aaa6486`).

Built specifically to push **DFlash2 speculative decoding (`K=7`) with CUDA graphs** and **long-context prefill** close to the V100's hardware ceilings while keeping full **232,000-token context**, INT8 KV cache, prefix reuse, vision, and 2-lane concurrency inside a single 32 GB card—with no Python inference runtime.

## Highlights

Measured on a single **Tesla V100 PCIe 32 GB (170 W, stock 877.5 MHz HBM2)** running **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4** at **232K max context** (`int8` KV, `8.59 GiB` host cache, vision + prefix reuse enabled, 2 lanes):

- **104.8–105.7 tok/s** mean single-stream decode at 1K context (**153.4–156.8 tok/s** peak request, **34.7 ms/round**, **1.04 s** TTFT)
- **0 → 230K prefill in 6m 52s** (`411.6 s`, down from `11m 42s` / `702.4 s` — **1.71×** faster overall, **1.86×** at 200K–230K): **1,023 tok/s** (`0→32K`), **815 tok/s** (`32K→64K`), **501 tok/s** (`125K→150K`), **379 tok/s** (`200K→230K`)
- **156.7–160.7 tok/s** aggregate decode across 2 concurrent requests (`31.2 GiB` VRAM)
- **232K context fit** (~269.5K device KV tokens + 8.59 GiB pinned host prefix cache, verified through 231,892-token warm continuations with zero swap and zero prefix loss)
- **Lossless quality**: `wikipedia_en.txt` (`8K/4K`, `int8` KV, `bf16` linear state) **PPL 5.8397** vs prior **5.8393** (`+0.000075` NLL); `ninfer-ppl-1m-v1 / quick` (`261,167` scored tokens) **PPL 4.2388** at **588.1 tok/s**
- **No artifact repacking for DFlash2**: standard `pack_volta` v3 `.ninfer` artifacts prepack all DFlash2 Q8/Q4 weights in place on GPU at load time

## What's under the hood for V100

Upstream NInfer targets Blackwell / Hopper (`sm_100`/`sm_120`) and drops `sm_70`. This port implements native Volta (`mma.sync.m8n8k4`) kernels and runtime scheduling without assuming hardware FP4, FP8, BF16 tensor cores, or TMA:

- **Host-mapped DFlash2 gather weights**: keeps the 1.42 GiB token embedding and DFlash2 selector tables in pinned CUDA host memory so full 232K context + vision + 2 lanes fits cleanly in 32 GB VRAM (`~31.2 GiB` peak).
- **Single-graph CUDA graphs + async GDN fold**: runs DFlash2 proposal and target verification in a single fused CUDA graph (`--cuda-graph`) while overlapping GDN `replay_fold` asynchronously on a side stream via `cudaEventWaitExternal` (`commit` overhead `0.04–0.05 ms/round`).
- **Load-time `VoltaQpn` prepacking & GroupMajor FP16 kernels**: prepacks all DFlash2 Q8/Q4 proposal weights (including `feature_projection` and 32-row-aligned shared `qkv`/`context_kv` slices) into coalesced quadpair-split-N layouts at load time (`draft` `4.42 ms/round` including context-KV append).
- **Fused GroupMajor FP16 target verification**: fuses RMSNorm, sigmoid-mul, SiLU-gated RMSNorm, and GDN norm+control directly into GroupMajor FP16 activations, feeding tuned `volta_gm_qpn` NVFP4/FP8 GEMMs (`720–813 GB/s` sustained, per-shape warp scheduling, `__ldcs` streaming loads, branchless NVFP4 scale rebias, `STACK:0 LOCAL:0`).
- **High-throughput Volta HMMA prefill attention (`volta_prefill`)**: 8 warps (`128` grouped query rows/CTA, `2×2` warp HMMA tiles), `Bc=64` overlayed K/V in 96 KB smem, register-shuffled `P` (zero smem `P`), conflict-free XOR swizzles for Q/K/V, `STS.128` V staging, double-buffered register prefetch, constant-stride `QK^T` addressing, and an unmasked interior causal fast path (**2.5×** faster at 64K–192K, `REG:255 STACK:0`).
- **Volta HMMA chunked GDN prefill & 8-lane decode**: dedicated `DV=32` 4-warp `HMMA.884` GDN recurrence (`30.7 KB` smem, 3 CTAs/SM, `REG:136–145 STACK:0`, always-on power-of-2 dynamic scaling with exact FP32 `solve @ R` and `mqk @ Delta`, **~4.5×** faster) and 4-warp `HMMA.884` `prepare_kernel` (`REG:70–78 STACK:0`, **~9.8×** faster), paired with 8-lane subwarp decode recurrence (`3` warp shuffles), single-wave `80×128` conv, and `Tile=4` norm/control.
- **Hybrid CUTLASS Volta prefill GEMM & vectorized epilogue**: `GemmIdentityThreadblockSwizzle<8>` with hybrid `128×128×32` (`N >= 12288` or `M < 1024`) / `128×256×32` dispatch and vectorized `float4`/`bf16x4` `volta_finish_gemm_vec4` for SwiGLU and residual-add (`REG:38–55 STACK:0`).
- **Volta HMMA paged INT8 attention & BF16 linear state**: native `sm_70` `direct_i8`/`staged_i8` paged causal attention and `--linear-state-dtype bf16` (FP32 internal recurrence with BF16 state storage, adding ~10.5K GPU KV tokens and halving host-cache state checkpoint size).

## Benchmarks

All runs on a single **Tesla V100 PCIe 32 GB** (170 W, stock 877.5 MHz HBM2), **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4**, greedy (`temperature=0`), thinking off, 256 output tokens, 232K context limit, `int8` KV, `8.59 GiB` host cache, vision, and 2 lanes.

### Speculative modes at 1K context (18 cold natural-text requests: 6 prompts × 3 repeats)

| Mode | Mean tok/s | Peak req | TTFT (ms) | tok/rnd | ms/rnd | target / draft / commit (ms) | Device KV |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| MTP4 (`--spec mtp -k 4 --cuda-graph`, fp32 state) | **72.47** | — | 1,151.8 | 3.018 | 42.68 | 36.05 / 5.79 / 0.64 | ~259K |
| DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype fp32`, `68f0d17c`) | **103.96** | 155.99 | 1,098.2 | 3.626 | 34.86 | 30.08 / 4.55 / 0.05 | ~259K |
| **DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype bf16`, `5ed940b0`)** | **104.84** | **153.37** | **1,042.7** | **3.640** | **34.71** | **30.09 / 4.42 / 0.05** | **~269.5K** |

`K=7` (`width <= 8`) stays within single-tile (`Tiles=1`) Volta HMMA verification and outperforms `K=11` (`100.8 tok/s`, `42.3 ms/rnd`) and `K=15` (`96.0 tok/s`, `38.4 ms/rnd`).

### Context sweep (DFlash2 K=7, `--cuda-graph`, `bf16` linear state, 232K capacity)

| Context | Mean prompt | Mean decode tok/s | TTFT (`68f0d17c` → `5ed940b0`) | Prefill tok/s | ms/rnd | target / draft / commit (ms) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Short (6 reqs) | 40 tok | **98.83** | `132.2 →` **127.9 ms** | 313.2 | 33.7 | 29.4 / 4.1 / 0.05 |
| 1K (18 reqs) | 1,044 tok | **104.84** | `1,103.1 →` **1,042.7 ms** | 1,001.2 | 34.71 | 30.09 / 4.42 / 0.05 |
| 6K (6 reqs) | 5,915 tok | **91.01** | `5,805.2 →` **5,316.8 ms** | **1,112.5** | 35.1 | 30.5 / 4.4 / 0.05 |
| 24K (6 reqs) | 24,088 tok | **81.88** | `27,788.9 →` **23,339.9 ms** | **1,032.2** | 37.0 | 32.3 / 4.5 / 0.05 |

- **2-stream concurrency** (`--max-concurrency 2`, 2×256 tokens): **156.67 tok/s** aggregate (`78.03 + 78.82 tok/s`, peak VRAM `31,982 MiB`).

### Long-context prefill scaling & cache stability (`0 → 230K`, stock 877.5 MHz)

Incremental prefill across a single growing conversation (`232K` max context, `int8` KV, `bf16` linear state, `8.59 GiB` host cache, `prefill-chunk 2048`, DFlash2 K=7 CUDA graphs) cuts full `0 → 230K` prefill from **11m 42s (`702.4 s`)** down to **6m 52s (`411.6 s`, 1.71× faster)**—with **1.80×–1.86×** speedups across `150K → 230K` and zero prefill stalls or cache losses:

| Context band | Prompt tokens | New tokens | `68f0d17c` | **`5ed940b0`** | Speedup | Marginal prefill | Cumulative `0→N` | Decode (tool call) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0 → 32K` | 32,326 | 32,234 | 39.4 s | **31.5 s** | **1.25×** | **1,023.0 tok/s** | 0m 32s | 133.7 tok/s |
| `32K → 64K` | 64,378 | 32,028 | 58.9 s | **39.3 s** | **1.50×** | **815.3 tok/s** | 1m 11s | 123.6 tok/s |
| `64K → 100K` | 100,430 | 36,028 | 88.8 s | **53.8 s** | **1.65×** | **670.3 tok/s** | 2m 05s | 114.1 tok/s |
| `100K → 125K` | 125,482 | 25,028 | 76.1 s | **44.5 s** | **1.71×** | **562.0 tok/s** | 2m 49s | 108.2 tok/s |
| `125K → 150K` | 150,534 | 25,028 | 87.7 s | **50.0 s** | **1.75×** | **500.7 tok/s** | 3m 39s | 103.1 tok/s |
| `150K → 175K` | 176,084 | 24,029 | 96.9 s | **54.0 s** | **1.80×** | **445.4 tok/s** | 4m 33s | 98.2 tok/s |
| `175K → 200K` | 201,137 | 25,029 | 112.7 s | **62.3 s** | **1.81×** | **401.8 tok/s** | 5m 35s | 94.3 tok/s |
| `200K → 230K` | 230,053 | 28,892 | 141.8 s | **76.3 s** | **1.86×** | **378.8 tok/s** | **6m 52s** | 89.2 tok/s |

- **150K warm-cache & eviction stress test (61 requests total)**: 21 warm continuations at ~150K–152K interleaved with 2 forced prefix edits, 2 approval interruptions, and 12 rounds × 2 competing 4.4K requests (~105K competing tokens) completed with **0 cache losses**, **0.99 s** median TTFT (`0.61–0.63 s` clean warm continuation, **1.12 s** worst, **0.23 s** exact repeat), and max **76** recomputed tokens.
- **230K warm resumption & memory**: after two competing 4.4K requests at 230,122 tokens, warm continuation retained `230,046 / 230,122` cached tokens (**1.37 s** TTFT); peak VRAM stayed at **31,982 MiB**, peak server RSS **11.18 GiB**, and **0 KiB** server swap.

## Requirements

- **GPU**: NVIDIA Tesla V100 32 GB (`sm_70`)
- **Host RAM**: ~24–32 GiB recommended when using an 8.59 GiB host prefix cache + host-mapped DFlash2 gather weights (~11.1 GiB peak RSS in 232K testing)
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
cmake --build --preset v100-release --parallel 4
```

Binaries (`ninfer`, `ninfer-serve`, `ninfer-perplexity`) are built in `build/v100-release/apps/` alongside shared libraries in `build/v100-release/lib/`. Use `v100-dev` to build unit and model tests (see [tests/README.md](tests/README.md)).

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
- Replace `--linear-state-dtype bf16` with `fp32` to store GDN recurrent states in FP32 (`104.0 tok/s`, ~259K KV tokens).
- Replace `--spec dflash2 --draft-tokens 7 --spec-length-policy fixed` with `--spec mtp --draft-tokens 4` for models with MTP heads instead of DFlash2.
- Adjust `--max-context` and `--host-cache-capacity` to fit smaller host RAM budgets.

See [CLI](docs/cli.md), [serving](docs/serving.md), and [startup configuration](docs/startup-configuration.md) for the full option set.

## Verification & Scope

**Verified on V100 32 GB:**
- Zero register spills (`STACK:0 LOCAL:0`) audited via `cuobjdump` across all active Volta decode kernels
- 19 V100 unit and real-model suites passing (including 1,311 softmax-attention, 596 linear-topk, 517 sliding-window, 386 dynamic-grouped-conv, 308 GDN conv-record, 196 GDN control, 114 context-KV materialize, eager/graph+host-cache `dflash2_real`, and `dynamic_speculation_real`)
- Perplexity (`ninfer-perplexity`, `8K/4K` windows, `15,193` tokens, INT8 KV): `5.1387` (`bf16` linear state) vs `5.1391` (`fp32`)
- 100% token-exact greedy match against `--spec none`, vision PNG smoke test (`162.0 tok/s`), reasoning effort template contract (`xhigh`/`medium`/`low` accepted; `high` rejected with HTTP 400), 2-concurrent requests, and clean mid-stream SSE cancellation + slot reuse

**Known limitations / out of scope:**
- Qualified on **Tesla V100 PCIe 32 GB** with dense/GDN Qwen3.5/3.8 + DFlash2/MTP. V100 16 GB, other Volta GPUs, contexts above 232K, and two simultaneous near-232K conversations are not qualified.
- Upstream QSA sparse-GQA and block-scaled / expert-parallel MoE kernels are not ported to `sm_70` and remain unsupported on V100.

## Credits & License

Built on [Neroued/NInfer](https://github.com/Neroued/ninfer), with Volta porting work building on [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), [liujun-7788/ninfer-v3-v100](https://github.com/liujun-7788/ninfer-v3-v100), `ninfer-v100-fast`, and Infernix. Exact provenance and retained third-party notices are in [third_party/volta/NOTICE](third_party/volta/NOTICE).

Licensed under [Apache 2.0](LICENSE).
