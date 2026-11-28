# NInfer Volta (`sm_70`)

Native C++/CUDA LLM inference for **NVIDIA Tesla V100 32 GB (`sm_70`)**, ported from upstream [NInfer](https://github.com/Neroued/ninfer) (synced through `40dec5ff`).

Built specifically to push **DFlash2 speculative decoding (`K=7`) with CUDA graphs** close to the V100's HBM2 ceiling while keeping full **232,000-token context**, INT8 KV cache, prefix reuse, vision, and 2-lane concurrency inside a single 32 GB card—with no Python inference runtime.

## Highlights

Measured on a single **Tesla V100 PCIe 32 GB (170 W)** running **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4** at **232K max context** (`int8` KV, `8.59 GiB` host cache, vision + prefix reuse enabled, 2 lanes):

- **105.7 tok/s** mean single-stream decode at 1K context (**156.8 tok/s** peak request, **34.7 ms/round**, **1.10 s** TTFT)
- **85.9 tok/s** single-stream decode at 24K context (**92.2 tok/s** at 6K, **96.1 tok/s** short)
- **160.7 tok/s** aggregate decode across 2 concurrent requests (`80.9 + 80.0 tok/s`, `31.2 GiB` VRAM)
- **232K context fit** (~269.5K device KV tokens + 8.59 GiB pinned host prefix cache, verified through 231,892-token warm continuations with zero swap and zero prefix loss)
- **Lossless quality & exact verification**: 100% token-exact greedy match against `--spec none`; `bf16` linear-state perplexity **5.1387** vs `fp32` **5.1391** (`8K/4K` windows, 15,193 tokens)
- **No artifact repacking for DFlash2**: standard `pack_volta` v3 `.ninfer` artifacts prepack all DFlash2 Q8/Q4 weights in place on GPU at load time

## What's under the hood for V100

Upstream NInfer targets Blackwell / Hopper (`sm_100`/`sm_120`) and drops `sm_70`. This port implements native Volta (`mma.sync.m8n8k4`) kernels and runtime scheduling without assuming hardware FP4, FP8, BF16 tensor cores, or TMA:

- **Host-mapped DFlash2 gather weights**: keeps the 1.42 GiB token embedding and DFlash2 selector tables in pinned CUDA host memory so full 232K context + vision + 2 lanes fits cleanly in 32 GB VRAM (`~31.2 GiB` peak).
- **Single-graph CUDA graphs + async GDN fold**: runs DFlash2 proposal and target verification in a single fused CUDA graph (`--cuda-graph`) while overlapping GDN `replay_fold` asynchronously on a side stream via `cudaEventWaitExternal` (`commit` overhead `0.04 ms/round`).
- **Load-time `VoltaQpn` prepacking & GroupMajor FP16 kernels**: prepacks all DFlash2 Q8/Q4 proposal weights (including `feature_projection` and 32-row-aligned shared `qkv`/`context_kv` slices) into coalesced quadpair-split-N layouts at load time (`draft` `4.42 ms/round` including context-KV append).
- **Fused GroupMajor FP16 target verification**: fuses RMSNorm, sigmoid-mul, SiLU-gated RMSNorm, and GDN norm+control directly into GroupMajor FP16 activations, feeding tuned `volta_gm_qpn` NVFP4/FP8 GEMMs (`720–813 GB/s` sustained, per-shape warp scheduling, `__ldcs` streaming loads, branchless NVFP4 scale rebias, `STACK:0 LOCAL:0`).
- **8-lane subwarp GDN recurrence & single-wave conv/control**: parallel `smem` Q/K normalization overlapped behind `__ldcs` state-tile reads (`3` warp shuffles instead of `5`), `80×128` single-wave projected conv, and `Tile=4` GDN norm/control (`target` `30.1 ms/round` at 1K, `29.4 ms/round` short).
- **Volta HMMA paged INT8 attention & BF16 linear state**: native `sm_70` `direct_i8`/`staged_i8` paged causal attention and `--linear-state-dtype bf16` (FP32 internal recurrence with BF16 state storage, adding ~10.5K GPU KV tokens and halving host-cache state checkpoint size).

## Benchmarks

All runs on a single **Tesla V100 PCIe 32 GB** (170 W, stock dynamic clocks), **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4**, greedy (`temperature=0`), thinking off, 256 output tokens, 232K context limit, `int8` KV, `8.59 GiB` host cache, vision, and 2 lanes.

### Speculative modes at 1K context (18 cold natural-text requests: 6 prompts × 3 repeats)

| Mode | Mean tok/s | Peak req | TTFT (ms) | tok/rnd | ms/rnd | target / draft / commit (ms) | Device KV |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| MTP4 (`--spec mtp -k 4 --cuda-graph`, fp32 state) | **72.47** | — | 1,151.8 | 3.018 | 42.68 | 36.05 / 5.79 / 0.64 | ~259K |
| DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype fp32`) | **103.96** | 155.99 | **1,098.2** | 3.626 | 34.86 | 30.08 / 4.55 / 0.05 | ~259K |
| **DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype bf16`)** | **105.65** | **156.81** | **1,103.1** | 3.666 | **34.70** | **30.09 / 4.42 / 0.04** | **~269.5K** |

`K=7` (`width <= 8`) stays within single-tile (`Tiles=1`) Volta HMMA verification and outperforms `K=11` (`100.8 tok/s`, `42.3 ms/rnd`) and `K=15` (`96.0 tok/s`, `38.4 ms/rnd`).

### Context sweep (DFlash2 K=7, `--cuda-graph`, `bf16` linear state, 232K capacity)

| Context | Mean prompt | Mean decode tok/s | TTFT (ms) | tok/rnd | ms/rnd | target / draft / commit (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Short (6 reqs) | 40 tok | **96.08** | 132.2 | 3.244 | 33.75 | 29.42 / 4.14 / 0.04 |
| 1K (18 reqs) | 1,044 tok | **105.65** | 1,103.1 | 3.666 | 34.70 | 30.09 / 4.42 / 0.04 |
| 6K (6 reqs) | 5,915 tok | **92.20** | 5,805.2 | 3.240 | 35.11 | 30.45 / 4.46 / 0.04 |
| 24K (6 reqs) | 24,088 tok | **85.88** | 27,788.9 | 3.182 | 37.03 | 32.33 / 4.50 / 0.04 |

- **2-stream concurrency** (`--max-concurrency 2`, 2×256 tokens): **160.69 tok/s** aggregate (`80.91 + 80.03 tok/s`, peak VRAM `31,982 MiB`).
- **232K long-context stress replay**: 53/53 requests completed up to **231,892 tokens** (cold 230K prefill, 23 warm cached continuations at 2.2 s median TTFT, 12 rounds of competing requests, near-limit concurrent continuation, 0 full-prefix losses, 0 KiB server swap, `11.1 GiB` peak server RSS).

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
