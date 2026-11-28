# NInfer Volta — V100 DFlash2 & full upstream port

Native C++/CUDA inference for NVIDIA Tesla V100 (`sm_70`), built on the latest [NInfer](https://github.com/Neroued/ninfer) engine architecture (synced through upstream `40dec5ff`). This port focuses on high-throughput single-stream **DFlash2 speculative decoding (~105–106 tok/s mean, up to 156.8 tok/s peak, 160.7 tok/s 2-stream aggregate)** on **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4** while preserving full **232,000-token context capacity**, INT8 KV, prefix reuse, vision, and two execution lanes on a single 32 GB V100—without repacking the `.ninfer` artifact.

## Why this port exists

The older V100 fork had fallen hundreds of commits behind upstream, which replaced substantial parts of the engine and targeted RTX 5090 and DGX Spark. Merging upstream alone did not produce a working `sm_70` engine. We kept a conservative reliability build for daily use, ported the newer engine architecture onto Volta (`port/upstream-v100-20261103`, initially qualified on MTP4), brought Volta's DFlash2 speculative decode path up to full 232K context fit (`perf/v100-dflash2-swift`), and then merged upstream `40dec5ff` and pushed Volta DFlash2 K=7 with CUDA graphs close to V100's 170 W / HBM2 ceiling.

All tracks live in **[drcain1/ninfer-volta](https://github.com/drcain1/ninfer-volta)**:

| Branch | Purpose | Validation baseline |
| --- | --- | --- |
| [`perf/v100-dflash2-swift`](https://github.com/drcain1/ninfer-volta/tree/perf/v100-dflash2-swift) | Volta DFlash2 K=7 CUDA-graph decode optimization track merged with upstream `40dec5ff` | Upstream `40dec5ff` + Opt Batches 1–6 (`105.65 tok/s` bf16 / `103.96 tok/s` fp32) |
| [`port/upstream-v100-20261103`](https://github.com/drcain1/ninfer-volta/tree/port/upstream-v100-20261103) | Default branch — full upstream engine with native Volta support and DFlash2 K=7 optimizations | Synced with `perf/v100-dflash2-swift` |
| [`backport/upstream-reliability-20261103`](https://github.com/drcain1/ninfer-volta/tree/backport/upstream-reliability-20261103) | Older working V100 engine with selected upstream reliability fixes (rollback image) | Inference commit `bc3f1be2` |

These tracks identify the tested inference code; documentation-only commits do not change the binaries.

## What the port does

This port is centered on making **DFlash2 K=7 with CUDA graphs** fast and memory-safe at full 232K context on Tesla V100 (`sm_70`), while keeping MTP4 and adaptive speculative decoding intact:

- **Host-mapped DFlash2 gather weights for 232K VRAM fit**: places the 1.42 GiB token embedding and DFlash2 selector codebooks in CUDA-registered pinned host RAM so DFlash2 fits at full 232K context + 8.59 GiB host cache + vision + concurrency 2 on a 32 GB V100 (`31,982 MiB` peak VRAM, **~269,529 KV tokens** with `--linear-state-dtype bf16`, or `31,876 MiB` / ~258,976 KV tokens with `fp32`).
- **Single-graph DFlash2 CUDA graph + async GDN `replay_fold` overlap**: runs DFlash2 proposal and target verification in a single fused CUDA graph (`--cuda-graph`) while keeping `gdn_replay_fold` asynchronous on `gdn_fold_stream_` via `cudaEventWaitExternal` captured directly before target entry (`commit_stream` `0.44 → 0.04 ms/rnd` with zero extra graph launches).
- **Full load-time Q8/Q4 prepacking & coalesced GroupMajor FP16 proposal kernels**: prepacks all DFlash2 Q8/Q4 weights in place (`QuantLayout::VoltaQpn`, zero persistent VRAM overhead, no `.ninfer` repacking), including `feature_projection` and 32-row-aligned sliced `query_key_value`/`context_key`/`context_value` views. Coalesced `context_kv_volta_qpn_kernel` (`UseGm`, `REG:64`, `STACK:0`, `grid.y` prefill chunking) and GroupMajor FP16 `volta_control_projection_impl<Hidden, Tiles, UseGm>` accelerate both decode and prefill (`draft_stream` **4.42 ms/rnd** including context-KV append; 1K TTFT **-100 ms**, 24K TTFT **-1.71 s**).
- **Tuned GroupMajor FP16 target verification (`volta_gm_qpn`)**: fuses RMSNorm, sigmoid-mul, SiLU-gated RMSNorm, and GDN norm+control directly into GroupMajor FP16 activations, with constant-offset pointer increments, non-volatile `__ldcs` (`LDG.E.EF`) streaming loads, branchless NVFP4 scale rebias, and per-shape warp scheduling (`Warps=4` FP8 `qkvz`/`lm_head`, `Warps=8` FP8 `o_proj`/`attn_qkv`/`gate_up`, `Warps=16` NVFP4 `gate_up`/`down` & FP8 `down` at `REG:63`, `720–813 GB/s`, `STACK:0`).
- **V100 8-lane subwarp GDN `recurrent_record_v100_sub8_kernel` & single-wave conv/control**: uses 8-lane subwarps (`3` shuffles instead of `5`, parallel `smem` Q/K normalization overlapped behind `__ldcs` state-tile reads, `REG:70–72`, `STACK:0`), a single-wave `80×128` `gdn_projected_conv_kernel` (`REG:39`), and `Tile=4` `__ldcs` `gdn_norm_control_to_gm_kernel` (`REG:44`), cutting `target_stream` to **30.09 ms/rnd** at 1K (`29.42 ms/rnd` short).
- **BF16 GDN linear-state storage with FP32 internal recurrence**: upstream's `--linear-state-dtype bf16` keeps GDN recurrence arithmetic in FP32 while storing recurrent states in BF16—measured at **PPL 5.1387 vs 5.1391 (`-0.0004`)** across 15,193 scored tokens (`8K/4K` windows, INT8 KV), adding **+10,553 KV tokens** at 232K, halving host-cache state transfer size, and trimming round latency to **34.70 ms/rnd**.
- **No hardware assumptions beyond `sm_70`**: all packed NVFP4/FP8/Q8/Q4 paths decode to FP16 fragments for `mma.sync.m8n8k4` with FP32 accumulation and zero register spills (`STACK:0 LOCAL:0`) on all active decode kernels.

The public products remain `.ninfer` model artifacts, a CLI, an OpenAI/Anthropic-compatible server, and perplexity tooling. There is no Python model-inference runtime.

## Target and qualified configuration

The qualified machine is a **Tesla V100 PCIe 32 GB** (170 W power limit), Linux x86_64, with approximately **31 GiB host RAM**. Builds used **CUDA 12.8.1 and GCC 13**. The V100 target accepts CUDA 12.8/12.9; CUDA 13 removes `sm_70` compilation support.

The primary qualified workload is **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4** (served as `qwen3.8-27b`) using the existing losslessly packed v3 Volta artifact (`qwen3.8-27b-volta-v3.ninfer`, no repacking required for DFlash2), configured with:

- **Speculative decoding**: **DFlash2 with 7 draft tokens**, fixed policy, optimized Q4 proposal head, and CUDA graphs (`--cuda-graph --spec dflash2 --draft-tokens 7 --spec-length-policy fixed --proposal-head optimized`)
- **Context & cache**: **232,000-token** max context, INT8 KV, **BF16 linear state** (`--linear-state-dtype bf16`; `fp32` also fully qualified), **8.59 GiB** (`9221505024B`) host cache, prefix reuse, 2,048-token prefill chunks
- **Features & concurrency**: vision enabled, preserved thinking, two configured request slots (`--max-concurrency 2`), and the model's embedded Qwen3.8 chat template (accepts `xhigh`, `medium`, and `low` when thinking is enabled; rejects `high` with HTTP 400)

MTP with 4 draft tokens (`--spec mtp --draft-tokens 4 --cuda-graph`) and adaptive speculation (`--spec-length-policy adaptive`) remain supported in the same binary. Broader upstream model implementations remain in the tree, but their presence is not a claim of V100 qualification. V100 16 GB, other Volta cards, contexts beyond 232,000 tokens, and two simultaneous near-232K conversations remain unqualified.

## Build and run

Use CMake 3.28+, Ninja, a C++20 compiler, and CUDA 12.8 or 12.9. Install the development dependencies described in the [build-system guide](docs/maintainer/build-system.md), including libcurl, liburing, hwloc, JPEG, and FFmpeg. Select the V100 preset explicitly; upstream GPU recipes use different toolchains.

```bash
git clone --branch perf/v100-dflash2-swift https://github.com/drcain1/ninfer-volta.git
cd ninfer-volta
cmake --preset v100-release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DNINFER_ENABLE_DISTRIBUTED=OFF
cmake --build --preset v100-release --parallel 4
```

Adjust the CUDA path for your installation. The products are under `build/v100-release/apps/`; retain the accompanying `lib/` directory when packaging. `v100-core` builds only Core/Artifact validation and does **not** build the inference engine. Use `v100-dev` to enable tests; see the [test guide](tests/README.md) for selecting suites.

The newer engine needs a v3 `.ninfer` artifact with Volta weight packing (see [weight conversion](docs/weight-conversion.md) and the [v2 upgrade tool](tools/upgrade_ninfer_v2_to_v3.py)). Existing `pack_volta` artifacts containing DFlash2 weights work directly—all DFlash2 Q8/Q4 weights are prepacked in place on GPU at load time with zero file changes:

```bash
python3 -m tools.artifact.pack_volta model-v3.ninfer model-volta-v3.ninfer
```

Qualified **DFlash2 K=7 CUDA-graph** 232K serving command (example loopback listener, using the model's embedded Qwen3.8 template):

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

Use `--linear-state-dtype fp32` to keep FP32 recurrent state storage (`103.96 tok/s`, `34.86 ms/rnd`, ~259K KV capacity). To run the conservative MTP4 baseline instead, replace `--spec dflash2 --draft-tokens 7 --spec-length-policy fixed` with `--spec mtp --draft-tokens 4`.

The host cache is **8.59 GiB**; it is not a cap on total process or system memory (with DFlash2 host-mapped gather weights, peak RSS reached **11.13 GiB** in the 232K replay with 0 KiB swap). Upstream's `io_uring` I/O path needs kernel support (`kernel.io_uring_disabled=0` on stock AlmaLinux/RHEL `6.12.0-211.65.1.el10_2.x86_64`), container seccomp allowance for `io_uring`, and unlimited memlock.

See [CLI](docs/cli.md), [serving](docs/serving.md), and [startup configuration](docs/startup-configuration.md) for engine options. The reliability branch's `--host-kv-mib`, state-slot flags, and `--lm-head-draft` do not apply here.

## Performance and host memory

### Single-stream DFlash2 K=7 decode progression (1K × 3 cold natural-text requests)

Measured sequentially on the same V100 (170 W, normal dynamic clocks), Swift 1.5 Qwen3.8-27B OrcaRouter NVFP4, 6 cold natural-text prompts per repeat × 3 repeats (18 requests), greedy (`temperature=0`), thinking off, 256 output tokens, prompt processing excluded from the decode denominator. Every row uses 232K context + 8.59 GiB host cache + vision + concurrency 2 except `baseline-df7`, which OOM'd at 232K prior to host-mapped gather weights and ran at 32K. Note: on upstream `40dec5ff` graph mode, `draft` includes `context_kv_append` (`~0.85 ms/rnd` previously outside `draft_stream` in eager mode):

| Candidate | Mean tok/s | Repeats (0 / 1 / 2) | TTFT (ms) | tok/rnd | acc/prop | ms/rnd | target (ms) | draft (ms) | commit (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-mtp` (`288d7ba2`, MTP4, graph, 232K) | **72.47** | 74.80 / 71.29 / 71.33 | 1,151.8 | 3.018 | 2.002 / 3.979 | 42.68 | 36.05 | 5.79 | 0.64 |
| `baseline-df7` (`288d7ba2`, DFlash2 K=7, eager, 32K) | **58.37** | 61.63 / 57.16 / 56.33 | 1,216.3 | 3.486 | 2.469 / 6.922 | 62.78 | 37.84 | 23.01 | 0.47 |
| Prior live Batch 3b (`96dce17a`, eager, fp32) | **95.63** | 101.81 / 92.67 / 92.42 | 1,203.3 | 3.356 | 2.337 / 6.939 | 37.49 | 31.79 | 4.27 | 0.05 |
| Upstream `40dec5ff` merge baseline (`m1`, graph, fp32) | **98.26** | 103.26 / 96.86 / 94.65 | 1,176.2 | 3.678 | 2.678 / 6.930 | 37.45 | 31.63 | 5.26 | 0.44 |
| Upstream `40dec5ff` merge baseline (`m3`, graph, bf16) | **99.10** | 102.54 / 98.54 / 96.21 | 1,178.4 | 3.687 | 2.687 / 6.929 | 37.24 | 31.63 | 5.26 | 0.26 |
| Opt 1 (graph async `gdn_fold` + `80×128` conv + norm) | **100.37** | 103.85 / 99.81 / 97.46 | 1,176.6 | 3.687 | 2.687 / 6.929 | 36.76 | 31.03 | 5.52 | 0.06 |
| Opt 2 (+ prepacked `feat_proj`/`qkv`/`ctx_kv` `UseGm`) | **103.38** | 106.76 / 103.34 / 100.05 | 1,104.0 | 3.695 | 2.695 / 6.924 | 35.75 | 31.13 | 4.43 | 0.05 |
| Opt 4 (+ `__ldcs`, fast NVFP4 rebias, per-shape `Warps`) | **104.62** | 110.87 / 102.93 / 100.07 | 1,102.0 | 3.642 | 2.642 / 6.928 | 34.81 | 30.10 | 4.53 | 0.04 |
| **Opt 6 Final (graph, fixed K=7, fp32)** | **103.96** | 109.89 / 103.47 / 98.54 | **1,098.2** | 3.626 | 2.626 / 6.914 | **34.86** | **30.08** | 4.55 | 0.05 |
| **Opt 6 Final (graph, fixed K=7, bf16 — default)** | **105.65** | **111.29 / 104.52 / 101.13** | **1,103.1** | 3.666 | 2.666 / 6.916 | **34.70** | **30.09** | **4.42** | **0.04** |

- **vs prior live Batch 3b (`96dce17a`)**: **+10.5%** decode (`95.63 → 105.65 tok/s`; `-2.79 ms/rnd`; peak single request **156.81 tok/s**), **-100 ms** 1K TTFT, and **+10.5K** extra KV capacity at 232K.
- **vs production MTP4 (`288d7ba2`)**: **+45.8%** single-stream decode (`72.47 → 105.65 tok/s`), **-7.98 ms/rnd**.
- **vs baseline DFlash2 (`288d7ba2`)**: **+81.0%** (`58.37 → 105.65 tok/s`), **-28.08 ms/rnd**.
- **vs donor `ninfer-v100-fast` (`100.8 tok/s` at 1K)**: **+4.85 tok/s** faster at 1K (and faster at every tested context length below).
- **Draft-length & policy sweep (1K r0, fp32)**: `K=7 fixed` (**109.89 tok/s**, `34.86 ms/rnd`) and `K=7 adaptive` (**109.90 tok/s**, `34.74 ms/rnd`) substantially outperform `K=11 fixed` (`100.75 tok/s`, `42.34 ms/rnd`), `K=11 adaptive` (`100.12 tok/s`, `39.13 ms/rnd`), and `K=15 adaptive` (`96.03 tok/s`, `38.42 ms/rnd`) because `width <= 8` stays inside single-tile (`Tiles=1`) Volta HMMA verification. On 1K×3 (`bf16`), `fixed` (`105.65 tok/s`, `34.70 ms/rnd`) edges out `adaptive` (`105.45 tok/s`, `34.76 ms/rnd`).

### Context sweep (Opt 6 Final, graph, fixed K=7, bf16, 232K capacity + 8.59 GiB host cache)

| Context cell | Mean prompt | Mean decode tok/s | Prior live (`96dce17a`) | Donor ref | TTFT (ms) | tok/rnd | acc/prop | ms/rnd | target / draft / commit (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short (`0`, 6 reqs) | 40 tok | **96.08** | 92.79 | 91.6 | **132.2** | 3.244 | 2.244 / 6.912 | **33.75** | 29.42 / 4.14 / 0.04 |
| 1K (`1000`, 18 reqs) | 1,044 tok | **105.65** | 95.63 | 100.8 | **1,103.1** | 3.666 | 2.666 / 6.916 | **34.70** | 30.09 / 4.42 / 0.04 |
| 6K (`6000`, 6 reqs) | 5,915 tok | **92.20** | 84.09 | — | **5,805.2** | 3.240 | 2.240 / 6.902 | **35.11** | 30.45 / 4.46 / 0.04 |
| 24K (`24000`, 6 reqs) | 24,088 tok | **85.88** | 80.38 | 81.0 | **27,788.9** | 3.182 | 2.182 / 6.879 | **37.03** | 32.33 / 4.50 / 0.04 |

- **Two-request concurrency** (`--max-concurrency 2`, two simultaneous 256-token prompts): **160.69 tok/s** aggregate decode (`80.91 + 80.03 tok/s`, peak VRAM `31,982 MiB`), up **+11.5%** over Batch 3b (`144.09 tok/s`) and **+98.3%** over MTP4 (`81.05 tok/s`).

## 232K context test

The 53-request synthetic tool workload from the [November 5 232K test report](docs/validation/2026-11-05/context232/REPORT.txt) was replayed on **Batch 3b DFlash2 K=7 (`96dce17a`)** with the same **232,000-token context limit**, **8.59 GiB host cache**, INT8 KV, 2,048-token prefill chunks, vision, and two lanes. **All 53 requests completed**, reaching a largest prompt of **231,892 tokens** with forced prefix edits, short approvals, 12 rounds of two ~4.4K competitors, recovery turns, a near-limit continuation alongside a 16.3K request, and a final exact repeat. Zero long warm requests lost their cached prefix, and no OOM, stall, crash, or server swap occurred. On the upstream `40dec5ff` merge with `--linear-state-dtype bf16`, device KV capacity increases further from ~259K to **~269,529 tokens** (`~1.2 × 232K` contexts) while halving GDN state checkpoint size (`151 → 75.5 MiB` per checkpoint) in the 8.59 GiB host cache:

| Measurement | Nov 5 MTP4 (`f4e186aa`) | Batch 3b DFlash2 K=7 (`96dce17a`) |
| --- | ---: | ---: |
| Completed requests | 53 / 53 | **53 / 53** |
| Cold 229,922-token prompt, time to first output | 700.86 s (11m 41s) | **714.36 s (11m 54s)** |
| Sequential cached continuations (23 reqs), median / worst | 1.75 s / 8.31 s | **2.21 s / 8.57 s** |
| Near-limit 231,839-token continuation | 6.37 s | **6.91 s** |
| Concurrent 231,892-token + 16,297-token request | 24.85 s / 25.45 s | **26.01 s / 26.43 s** |
| Final exact repeat at 231,892 tokens | 7.15 s | **7.73 s** |
| Maximum observed output-stream gap | 0.237 s | **0.140 s** |
| Long warm requests with zero prefix reuse | 0 | **0** |
| Largest long-warm recomputation / checkpoint lag | 679 tokens | **748 tokens** |
| Peak GPU VRAM | — | **31,886 MiB** (`31,982 MiB` on `40dec5ff` + graph + bf16) |
| Peak device-context / host-context occupancy | 9.29 GiB / 8.45 GiB | **8.90 GiB / 8.57 GiB** (of 8.59 GiB) |
| Peak server RSS | 9.73 GiB | **11.13 GiB** (+1.40 GiB host-mapped gathers) |
| Minimum available host memory | 3.19 GiB | **2.44 GiB** |
| Server process swap | 0 KiB | **0 KiB** |

**Scope & limits:** this is one synthetic replay with thinking disabled and short appended turns, not a soak test or qualification of two simultaneous 232K conversations, long reasoning outputs at the boundary, or multimodal expansion. Host-mapped DFlash2 gather weights add ~1.40 GiB to host RSS (leaving 2.44 GiB minimum available host RAM on the 31 GiB test host). Reserve space for output and template/tool framing within the 232,000-token ceiling.

## What we tested

### November 28, 2026 Upstream `40dec5ff` + Opt 1–6 Volta qualification

| Check | Result / coverage |
| --- | --- |
| Kernel register & spill audit | `cuobjdump -res-usage`: `STACK:0 LOCAL:0` across all active Volta decode kernels (`volta_gm_qpn` `REG:63–81`, `volta_q8_qpn_kernel` `REG:62–64`, `context_kv_volta_qpn_kernel` `REG:64`, `volta_control_projection_impl` `REG:74–78`, `gdn_norm_control_to_gm_kernel` `REG:44`, `gdn_projected_conv_kernel` `REG:39`, `recurrent_record_v100_sub8_kernel` `REG:70–72`) |
| Independent-reference V100 suites (19 suites) | `volta_primitives_test`, `ninfer_artifact_reader_test`, `ninfer_speculative_controller_test`, `ninfer_decode_graph_suite_test`, `ninfer_gdn_control_test` (196), `ninfer_gdn_input_proj_conv_record_test` (308), `ninfer_gated_delta_net_test`, `ninfer_gated_delta_net_replay_record_test` (57), `ninfer_gdn_replay_fold_test` (51), `ninfer_dynamic_grouped_conv_test` (386), `ninfer_linear_topk_test` (596), `ninfer_context_kv_materialize_test` (114), `ninfer_sliding_window_attention_test` (517), `ninfer_softmax_attention_test` (1,311), `ninfer_qwen3_5_loading_test`, `ninfer_qwen3_5_packed_prefill_test` — all passed |
| Real DFlash2 & dynamic-speculation integration tests | `ninfer_qwen3_5_dflash2_real_test` passed both eager (`18/18`) and CUDA-graph + 1 GiB host cache (`accepted=20/20`, `state_d2h=1`, `state_h2d=1`, vision cache reuse, prefix restore, 2 concurrent lanes); `ninfer_qwen3_5_dynamic_speculation_real_test dflash2 graph 7` (`W1 W4 W8`) passed single-graph invariant |
| Perplexity (`bf16` vs `fp32` linear state) | `ninfer-perplexity` (`ctx=8192`, `stride=4096`, `kv=int8`, `15,193` scored tokens across 3 windows): **`bf16` PPL `5.138670` (`mean_nll 1.636794`)** vs **`fp32` PPL `5.139105` (`mean_nll 1.636879`)** (`-0.000435` PPL) |
| Greedy vs target-only (`--spec none`) | **100% token-exact (`first_diff=None`)** on all 3 fixed prompts (`eos_short` 5/5 tok `prompt=31`, `partial_kv_page` 128/128 tok `prompt=71 mod64=7`, `page_boundary_prose` 128/128 tok `prompt=93 mod64=29`) + repeat deterministic |
| Embedded Qwen3.8 reasoning template contract | Verified directly without `--chat-template` override: `xhigh`, `medium`, `low` accepted (`1161` + non-empty `reasoning_content`); `high` rejected HTTP 400; `none` accepted when `enable_thinking=False` and rejected HTTP 400 when `enable_thinking=True` |
| Vision, concurrency & cancellation | Real 128×128 PNG smoke test passed accurately (**162.0 tok/s**); 2 concurrent requests hit **160.69 tok/s** aggregate (`80.91 + 80.03 tok/s`, peak VRAM `31,982 MiB`); mid-stream SSE client abort + immediate 2-slot reuse reproduced exact greedy outputs |

### Prior baselines (`96dce17a` DFlash2 eager & `f4e186aa` MTP4)

The [November 5 qualification report](docs/validation/2026-11-05/REPORT.txt) established the initial full-port MTP4 baseline against the reliability build (CUDA Compute Sanitizer `memcheck`/`synccheck`/`racecheck` zero hazards, 150K FP64 attention oracle, 49-request paired replay through 180,210 tokens), and the November 27 Batch 3b qualification established the 53-request 232K DFlash2 replay.

**Known pre-existing failures (outside the qualified Qwen dense/GDN/DFlash2/MTP path):** earlier broad upstream GPU sweeps saw seven pre-existing failures on Volta—five QSA sparse-GQA formats, block-scaled MoE, and expert-parallel MoE (`cudaFuncSetAttribute` invalid-value errors)—plus the Blackwell zero-workspace check `fp8/248320x5120/vocabulary-workspace/a16/t0/eager` (Volta activation preparation requires workspace; all 465 FP8 numerical cases pass). This is not a claim that the entire upstream test suite passes on V100.

## Lineage and maintenance

This branch preserves upstream history through `40dec5ff`, adds the V100 platform and MTP/INT8-KV port (`port/upstream-v100-20261103`), and integrates Volta DFlash2 K=7 CUDA-graph and kernel optimizations (`perf/v100-dflash2-swift`). Future upstream updates can be merged normally, but CUDA/platform assumptions, changed Ops, artifact bindings, scheduler behavior, and serving contracts still need V100 validation.

Credit goes to [Neroued/NInfer](https://github.com/Neroued/ninfer), [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), and [liujun-7788/ninfer-v3-v100](https://github.com/liujun-7788/ninfer-v3-v100). Kernel and packing work also draws on `ninfer-v100-fast`, Infernix, and ninfer-all; exact provenance and retained third-party licensing are recorded in [the Volta notice](third_party/volta/NOTICE).

NInfer is licensed under [Apache 2.0](LICENSE), with the applicable third-party notices retained. See the [documentation index](docs/README.md) and [benchmark guide](bench/README.md) for further technical material.
