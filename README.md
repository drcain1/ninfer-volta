# NInfer Volta — V100 DFlash2 & full upstream port

Native C++/CUDA inference for NVIDIA Tesla V100 (`sm_70`), built on the newer [NInfer](https://github.com/Neroued/ninfer) engine architecture. This port focuses on high-throughput single-stream **DFlash2 speculative decoding (~95–100 tok/s)** on **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4** while preserving full **232,000-token context capacity**, INT8 KV, prefix reuse, vision, and two execution lanes on a single 32 GB V100—without repacking the `.ninfer` artifact.

## Why this port exists

The older V100 fork had fallen hundreds of commits behind upstream, which replaced substantial parts of the engine and targeted RTX 5090 and DGX Spark. Merging upstream alone did not produce a working `sm_70` engine. We kept a conservative reliability build for daily use, ported the newer engine architecture onto Volta (`port/upstream-v100-20261103`, initially qualified on MTP4), and then focused on bringing Volta's DFlash2 speculative decode path up to near-HBM2-ceiling performance while retaining the full 232K long-context budget.

All tracks live in **[drcain1/ninfer-volta](https://github.com/drcain1/ninfer-volta)**:

| Branch | Purpose | Validation baseline |
| --- | --- | --- |
| [`perf/v100-dflash2-swift`](https://github.com/drcain1/ninfer-volta/tree/perf/v100-dflash2-swift) — this branch | Volta DFlash2 K=7 decode optimization track on top of the full upstream port | Inference commit `96dce17a`, branched from `288d7ba2` |
| [`port/upstream-v100-20261103`](https://github.com/drcain1/ninfer-volta/tree/port/upstream-v100-20261103) | Full upstream engine with native Volta support (current live MTP4 production baseline) | Inference commit `f4e186aa`, based on upstream `a754fcf3` |
| [`backport/upstream-reliability-20261103`](https://github.com/drcain1/ninfer-volta/tree/backport/upstream-reliability-20261103) | Older working V100 engine with selected upstream reliability fixes (rollback image) | Inference commit `bc3f1be2` |

These tracks identify the tested inference code; documentation-only commits do not change the binaries. Production on the reference host currently stays on the November 5 MTP4 image (`f4e186aa`, [deployment snapshot](docker/podman/README.txt)) until a separate rollout decision switches to the qualified DFlash2 K=7 build (`96dce17a`).

## What the port does

This port is centered on making **DFlash2 K=7** fast and memory-safe at full 232K context on Tesla V100 (`sm_70`), while keeping MTP4 with CUDA graphs intact:

- **Host-mapped DFlash2 gather weights for 232K VRAM fit**: places the 1.42 GiB token embedding and DFlash2 selector codebooks in CUDA-registered pinned host RAM so DFlash2 fits at full 232K context + 8.59 GiB host cache + vision + concurrency 2 on a 32 GB V100 (`31,886 MiB` peak VRAM, ~264K KV token capacity).
- **Volta HMMA DFlash2 proposal with load-time in-place prepacking & GroupMajor FP16 staging**: ports `mma.sync.m8n8k4` quadpair-split-N (`QPN`) kernels for W8 (`Q8_G32_FP16`) draft projections, split QKV, fused SwiGLU, dynamic grouped convolution, sliding-window GQA, context-KV materialization, and Q4 (`Q4_G64_FP16`) bitonic Top-16 proposal head. At load time, proposal-only Q8/Q4 weights (`output`, `mlp.gate_up`, `mlp.down`, and `proposal->head`) are prepacked in place (`QuantLayout::VoltaQpn`, zero extra persistent VRAM, no `.ninfer` repacking) while `query_key_value` stays `RowSplit` whenever shared with `context_key`/`context_value` so wide-T `context_kv_materialize` prefill stays fast. Small-width activations are staged once per GEMM into GroupMajor FP16, eliminating in-loop BF16 conversions and cutting `draft_stream` **5.39×** (`23.01 → 4.27 ms/rnd`).
- **Volta HMMA paged INT8 causal attention**: ports `direct_i8` and `staged_i8` (`Tiles=2..8`, 96 KiB shared-memory carveout) for narrow speculative verify batches (`6–8` tokens) and masked tails, alongside single-pass 256-dim INT8-KV prefill.
- **Fused GroupMajor FP16 target verification & pipelined GDN kernels**: fuses RMSNorm, sigmoid-mul, SiLU-gated RMSNorm, and GDN norm+control directly into GroupMajor FP16 activations, eliminating 336 kernel launches per verify pass (`volta_gm_qpn` FP8/NVFP4 at `726–832 GB/s`, `Acc=1`, zero stack spills). Streams GDN state via `ld.global.cs`/`st.global.cs` with butterfly warp reductions and pipelined `recurrent_record_kernel`.
- **Asynchronous GDN `replay_fold` overlap**: runs GDN state folding on a low-priority non-blocking CUDA stream after fast commit work (`scatter_batch_columns`, token counts, retirement event), overlapping the ~0.40 ms fold with inter-round host transition and the next round's DFlash2 proposal (`commit_stream` `0.47 → 0.05 ms/rnd`) with explicit stream/event barriers on target entry, context migrations, cancellation, and drain.
- **No hardware assumptions beyond `sm_70`**: V100 does not gain hardware FP4, FP8, or BF16 tensor cores; all packed NVFP4/FP8/Q8/Q4 paths decode to FP16 fragments for `mma.sync.m8n8k4` with FP32 accumulation and zero register spills (`STACK:0 LOCAL:0`) on active decode kernels.

The public products remain `.ninfer` model artifacts, a CLI, an OpenAI/Anthropic-compatible server, and perplexity tooling. There is no Python model-inference runtime.

## Target and qualified configuration

The qualified machine is a **Tesla V100 PCIe 32 GB** (170 W power limit), Linux x86_64, with approximately **31 GiB host RAM**. Builds used **CUDA 12.8.1 and GCC 13**. The V100 target accepts CUDA 12.8/12.9; CUDA 13 removes `sm_70` compilation support.

The primary qualified workload is **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4** (served as `qwen3.8-27b`) using the existing losslessly packed v3 Volta artifact (`qwen3.8-27b-volta-v3.ninfer`, no repacking required for DFlash2), configured with:

- **Speculative decoding**: **DFlash2 with 7 draft tokens**, optimized Q4 proposal head, and eager execution (`--spec dflash2 --draft-tokens 7 --proposal-head optimized --no-cuda-graph`)
- **Context & cache**: **232,000-token** max context, INT8 KV, **8.59 GiB** (`9221505024B`) host cache, prefix reuse, 2,048-token prefill chunks
- **Features & concurrency**: vision enabled, preserved thinking, two configured request slots (`--max-concurrency 2`), and the model's embedded Qwen3.8 chat template (accepts `xhigh`, `medium`, and `low` when thinking is enabled; rejects `high`)

MTP with 4 draft tokens and CUDA graphs (`--spec mtp --draft-tokens 4 --cuda-graph`) remains supported in the same binary. Broader upstream model implementations remain in the tree, but their presence is not a claim of V100 qualification. V100 16 GB, other Volta cards, contexts beyond 232,000 tokens, and two simultaneous near-232K conversations remain unqualified.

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

The newer engine needs a v3 `.ninfer` artifact with Volta weight packing (see [weight conversion](docs/weight-conversion.md) and the [v2 upgrade tool](tools/upgrade_ninfer_v2_to_v3.py)). Existing `pack_volta` artifacts containing DFlash2 weights work directly—DFlash2 Q8/Q4 proposal weights are prepacked in place on GPU at load time with zero file changes:

```bash
python3 -m tools.artifact.pack_volta model-v3.ninfer model-volta-v3.ninfer
```

Qualified **DFlash2 K=7** 232K serving command (example loopback listener, using the model's embedded Qwen3.8 template):

```bash
./build/v100-release/apps/ninfer-serve /path/to/model-volta-v3.ninfer \
  --host 127.0.0.1 --port 8080 --model-id qwen3.8-27b \
  --max-context 232000 --context-capacity auto --kv-dtype int8 \
  --prefill-chunk 2048 --max-concurrency 2 \
  --host-cache-capacity 9221505024B --prefix-reuse \
  --no-cuda-graph --spec dflash2 --draft-tokens 7 --proposal-head optimized \
  --preserve-thinking --vision --pending-timeout 600s --gpu-timing
```

To run the conservative MTP4 graph-enabled baseline instead, replace `--no-cuda-graph --spec dflash2 --draft-tokens 7` with `--cuda-graph --spec mtp --draft-tokens 4`.

The host cache is **8.59 GiB**; it is not a cap on total process or system memory (with DFlash2 host-mapped gather weights, peak RSS reached **11.13 GiB** in the 232K replay with 0 KiB swap). Upstream's `io_uring` I/O path needs kernel support (`kernel.io_uring_disabled=0` on stock AlmaLinux/RHEL `6.12.0-211.65.1.el10_2.x86_64`), container seccomp allowance for `io_uring`, and unlimited memlock.

See [CLI](docs/cli.md), [serving](docs/serving.md), and [startup configuration](docs/startup-configuration.md) for engine options. The reliability branch's `--host-kv-mib`, state-slot flags, and `--lm-head-draft` do not apply here.

## Performance and host memory

### Single-stream DFlash2 K=7 decode progression (1K × 3 cold natural-text requests)

Measured sequentially on the same V100 (170 W, normal dynamic clocks), Swift 1.5 Qwen3.8-27B OrcaRouter NVFP4, 6 cold natural-text prompts per repeat × 3 repeats (18 requests), greedy (`temperature=0`), thinking off, 256 output tokens, prompt processing excluded from the decode denominator. Every row uses 232K context + 8.59 GiB host cache + vision + concurrency 2 except `baseline-df7`, which OOM'd at 232K prior to host-mapped gather weights and ran at 32K:

| Candidate | Mean tok/s | Repeats (0 / 1 / 2) | Spread | TTFT (ms) | tok/rnd | acc/prop | ms/rnd | target (ms) | draft (ms) | commit (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-mtp` (`288d7ba2`, MTP4, graph, 232K) | **72.47** | 74.80 / 71.29 / 71.33 | 3.50 | 1,151.8 | 3.018 | 2.002 / 3.979 | 42.68 | 36.05 | 5.79 | 0.64 |
| `baseline-df7` (`288d7ba2`, DFlash2 K=7, eager, 32K) | **58.37** | 61.63 / 57.16 / 56.33 | 5.30 | 1,216.3 | 3.486 | 2.469 / 6.922 | 62.78 | 37.84 | 23.01 | 0.47 |
| Batch 1b (`428d7dc9` + `133470b4`, Volta proposal + 232K fit) | **78.95** | 83.15 / 77.41 / 76.29 | 6.86 | 1,214.4 | 3.475 | 2.459 / 6.918 | 46.30 | 38.06 | 7.06 | 0.44 |
| Batch 2c (`c3c1d98f` + fused target GM) | **88.21** | 93.04 / 86.57 / 85.04 | 8.00 | 1,208.6 | 3.470 | 2.454 / 6.915 | 41.42 | 33.18 | 7.06 | 0.44 |
| Batch 2e (`5fa9e6c0`, tuned QPN + GDN pipeline) | **89.92** | 95.89 / 86.93 / 86.95 | 8.96 | 1,206.6 | 3.364 | 2.345 / 6.937 | 39.85 | 31.58 | 7.12 | 0.44 |
| Batch 3 (`e9cc3c8d` prepack pass 1) | **93.63** | 99.71 / 90.74 / 90.44 | 9.26 | 1,201.3 | 3.356 | 2.337 / 6.939 | 38.18 | 31.53 | 5.36 | 0.45 |
| **Batch 3b (`96dce17a`, + GM-FP16 stage + async GDN fold)** | **95.63** | **101.81 / 92.67 / 92.42** | 9.40 | 1,203.3 | 3.356 | 2.337 / 6.939 | **37.37** | **31.60** | **4.27** | **0.05** |

- **vs production MTP4**: **+32.0%** single-stream decode (`72.47 → 95.63 tok/s`; peak single request **145.52 tok/s**).
- **vs baseline DFlash2**: **+63.8%** (`58.37 → 95.63 tok/s`), reducing round latency by **25.41 ms/rnd** (`draft` 5.39× faster, `commit` 9.4× faster).
- **vs donor `ninfer-v100-fast` (`100.8 tok/s` at 1K)**: Batch 3b runs at `37.37 ms/rnd` and exceeds 100 tok/s on repeat 0 (`101.81 tok/s`), while Swift 1.5 OrcaRouter NVFP4 averages `3.356 tok/rnd` (`33.7%` draft acceptance) across the 18 cold requests. Leaving `query_key_value` unprepacked when shared with `context_key`/`context_value` trades ~0.3 ms/rnd in decode to avoid regressing 2,048-token `context_kv_materialize` prefill.

### Context sweep (Batch 3b `96dce17a`, 232K capacity + 8.59 GiB host cache)

| Context cell | Mean prompt | Mean decode tok/s | Donor ref | TTFT (ms) | tok/rnd | acc/prop | ms/rnd | target / draft / commit (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short (`0`, 6 reqs) | 40 tok | **92.79** | 91.6 | 165.9 | 3.241 | 2.226 / 6.890 | 36.56 | 30.93 / 4.11 / 0.05 |
| 1K (`1000`, 18 reqs) | 1,044 tok | **95.63** | 100.8 | 1,203.3 | 3.356 | 2.337 / 6.939 | 37.37 | 31.60 / 4.27 / 0.05 |
| 6K (`6000`, 6 reqs) | 5,915 tok | **84.09** | — | 6,238.3 | 3.103 | 2.087 / 6.921 | 38.00 | 32.17 / 4.32 / 0.04 |
| 24K (`24000`, 6 reqs) | 24,088 tok | **80.38** | 81.0 | 29,495.7 | 3.187 | 2.170 / 6.919 | 39.95 | 34.08 / 4.37 / 0.04 |

- **Two-request concurrency** (`--max-concurrency 2`, two simultaneous 256-token prompts): **144.09 tok/s** aggregate decode (`73.44 + 71.76 tok/s`, peak VRAM `31,886 MiB`), up from `81.05 tok/s` in the earlier MTP4 short-workload baseline.

## 232K context test

The 53-request synthetic tool workload from the [November 5 232K test report](docs/validation/2026-11-05/context232/REPORT.txt) was replayed on **Batch 3b DFlash2 K=7 (`96dce17a`)** with the same **232,000-token context limit**, **8.59 GiB host cache**, INT8 KV, 2,048-token prefill chunks, vision, and two lanes. **All 53 requests completed**, reaching a largest prompt of **231,892 tokens** with forced prefix edits, short approvals, 12 rounds of two ~4.4K competitors, recovery turns, a near-limit continuation alongside a 16.3K request, and a final exact repeat. Zero long warm requests lost their cached prefix, and no OOM, stall, crash, or server swap occurred:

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
| Peak GPU VRAM | — | **31,886 MiB** (31.14 / 32 GiB) |
| Peak device-context / host-context occupancy | 9.29 GiB / 8.45 GiB | **8.90 GiB / 8.57 GiB** (of 8.59 GiB) |
| Peak server RSS | 9.73 GiB | **11.13 GiB** (+1.40 GiB host-mapped gathers) |
| Minimum available host memory | 3.19 GiB | **2.44 GiB** |
| Server process swap | 0 KiB | **0 KiB** |

**Scope & limits:** this is one synthetic replay with thinking disabled and short appended turns, not a soak test or qualification of two simultaneous 232K conversations, long reasoning outputs at the boundary, or multimodal expansion. Host-mapped DFlash2 gather weights add ~1.40 GiB to host RSS (leaving 2.44 GiB minimum available host RAM on the 31 GiB test host). Reserve space for output and template/tool framing within the 232,000-token ceiling.

## What we tested

### November 27, 2026 DFlash2 K=7 Volta qualification (`96dce17a`)

| Check | Result / coverage |
| --- | --- |
| Kernel register & spill audit | `cuobjdump -res-usage`: `STACK:0 LOCAL:0` across all active GroupMajor target kernels (`volta_gm_qpn`, `volta_prepared_qpn`, `gdn_norm_control`, `recurrent_record_kernel`, `causal_attention_staged_i8`) and GroupMajor-FP16 prepacked Q8/Q4 proposal kernels (`REG:62–64`) |
| Independent-reference V100 op suites | INT8 attention (143 eager + 77 graph), `linear_swiglu` (48 NVFP4 + 74 FP8 + 176 Q8), `linear_add` (60 NVFP4 + 132 FP8), `linear_split` (27 NVFP4 + 385 FP8 + 278 Q8), `linear_projection` (510 NVFP4), `linear_topk` (149 Q4), `dynamic_grouped_conv` (360), `gdn_control` (186), `gated_delta_net` (332), `replay_record` (274), `gdn_input_proj_conv` (292 record + 214 snapshot), and `qwen3_5_loading_test` — all passed |
| Real DFlash2 engine integration test | `ninfer_qwen3_5_dflash2_real_test 7 0 1 2 int8 1 3 1073741824` passed (`accepted=20/20`, `state_d2h=1`, `state_h2d=1`): KV page boundary, greedy acceptance, penalties, forced thinking control, 2 concurrent requests with varied budgets, deterministic seeded sampling, prefix retain/restore, partial acceptance + StopToken continuation, and image/video vision cache reuse |
| Greedy vs target-only (`--spec none`) | **100% token-exact** on all 3 fixed prompts: natural EOS stop (5/5 tok, `prompt=31`), partially filled KV page (128/128 tok, `prompt=71`, `mod 64 = 7`), and page-boundary prose with partial acceptance (128/128 tok, `prompt=93`, `mod 64 = 29`) |
| Pre- vs post-port determinism (18 × 256 tok) | Batch 3b vs Batch 2e: 17/18 exact full-sequence matches (avg prefix `254.1/256`, single diff at token 221). vs pre-Batch-2 `baseline-df7`: 5/18 exact matches (avg prefix `115.6/256`, expected FP reassociation across attention/GEMM fusion) |
| Vision, concurrency & cancellation | Real 128×128 PNG smoke test passed accurately (`151.7 tok/s`); 2 concurrent requests hit `144.09 tok/s` aggregate; mid-stream client abort returned HTTP 499 cleanly and immediate 2-slot reuse succeeded with zero state corruption |
| Reasoning template checks | Exercised `xhigh`, `medium`, `low`, and `none` (`enable_thinking=False` passed; `enable_thinking=True` rejected HTTP 400) on the historical `qwen3_8.jinja` compatibility template (which also aliases `high → xhigh`); the repo's maintained embedded template continues to accept `xhigh`/`medium`/`low` and reject `high` |
| 232K warm-continuation & recovery replay | 53/53 requests passed through 231,892 tokens with 0 prefix losses and 0 KiB server swap (table above) |

### Prior November 5, 2026 baseline qualification (`f4e186aa`, MTP4)

The [November 5 qualification report](docs/validation/2026-11-05/REPORT.txt) established the initial full-port MTP4 baseline against the reliability build: 220 INT8 attention cases (including FP64-reference 150K history), CUDA Compute Sanitizer (`memcheck`/`synccheck`/`racecheck`, zero hazards), 42 MTP state-oracle checks, 16 API regression checks, and a 49-request paired replay through 180,210 tokens (full port 5.05% faster on median warm TTFT, `6.86 s` vs `7.22 s`, and `81.05 tok/s` vs `67.68 tok/s` 2-request aggregate).

**Known pre-existing failures (outside the qualified Qwen dense/GDN/DFlash2/MTP path):** earlier broad upstream GPU sweeps saw seven pre-existing failures on Volta—five QSA sparse-GQA formats, block-scaled MoE, and expert-parallel MoE (`cudaFuncSetAttribute` invalid-value errors)—plus the Blackwell zero-workspace check `fp8/248320x5120/vocabulary-workspace/a16/t0/eager` (Volta activation preparation requires workspace; all 465 FP8 numerical cases pass). This is not a claim that the entire upstream test suite passes on V100.

## Lineage and maintenance

This branch preserves upstream history through `a754fcf3`, adds the V100 platform and MTP/INT8-KV port (`port/upstream-v100-20261103`), and ports the Volta DFlash2 K=7 decode optimizations from donor `ninfer-v100-fast` (`d845a6d7`). Future upstream updates can be merged normally, but CUDA/platform assumptions, changed Ops, artifact bindings, scheduler behavior, and serving contracts still need V100 validation.

Credit goes to [Neroued/NInfer](https://github.com/Neroued/ninfer), [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), and [liujun-7788/ninfer-v3-v100](https://github.com/liujun-7788/ninfer-v3-v100). Kernel and packing work also draws on `ninfer-v100-fast`, Infernix, and ninfer-all; exact provenance and retained third-party licensing are recorded in [the Volta notice](third_party/volta/NOTICE).

NInfer is licensed under [Apache 2.0](LICENSE), with the applicable third-party notices retained. See the [documentation index](docs/README.md) and [benchmark guide](bench/README.md) for further technical material.
