# NInfer

NInfer is a C++ LLM inference engine built around hardware efficiency and clean system boundaries. It runs the same native runtime from a single GPU to multi-node clusters and disaggregated Prefill/Decode deployments, serving standard OpenAI and Anthropic APIs.

## Core Ideas

- **Native C++ end to end**: HTTP serving, request scheduling, context memory management, distributed coordination, and GPU execution live in one cohesive native codebase with no Python control plane in the runtime path.
- **Portable core, hardware-specific execution**: Model programs and runtime planes stay target-agnostic while each hardware target optimizes its own kernels, memory layouts, and communication backends directly against physical limits.
- **Unified single-node and cluster serving**: `ninfer-serve` handles direct inference and multi-node execution; `ninfer-router` provides a pure-CPU front door for multi-instance routing and disaggregated Prefill/Decode pools.
- **Predictable deployment**: Offline conversion packages models into self-contained `.ninfer` artifacts, and startup validates topology and physical memory budgets (`--dry-run`) before allocating GPUs.

## Supported Targets & Models

| Target (`NINFER_TARGET`) | Hardware / Architecture | Produced Binaries |
|---|---|---|
| `rtx5090` | NVIDIA RTX 5090 (`sm_120a`, `x86_64`) | `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, `ninfer-router` |
| `spark` | NVIDIA DGX Spark / GB10 (`sm_121a`, `aarch64`) | `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, `ninfer-router` |
| `v100` | NVIDIA Tesla V100 (`sm_70`, `x86_64`, CUDA 12.8.1) | `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, `ninfer-router` |
| `cpu-only` | Any Linux host (`x86_64` / `aarch64`, no GPU toolkit) | `ninfer-router`, `ninfer-worker`, CPU test suite |

Supported open-source model families: **Qwen4** (`Qwen4-35B-A3B`, including companion n-gram tables and DFlash/DFlash2), **Qwen3.5 / 3.6 / 3.8** (dense and MoE, including vision and MTP), **GLM-5.3-Flash** (`glm5next`, including vision and MTP/DFlash2), and **DeepSeek-V4.1-Flash** (`deepseek_v41`, including vision, CSA2/Engram, and DSpark). See [Adding New Models](docs/architecture/model-onboarding.md) and [Operator & Platform Extension](docs/architecture/op-and-platform-extension.md) to extend support to additional architectures or GPU targets.

## Quick Start

Requires Linux, CMake `>= 3.25`, Ninja, a C++20 compiler, and standard system development packages (see [Build & Deployment](docs/deployment.md) for prerequisites, container builds via [Dockerfile](Dockerfile), and pure-CPU builds).

### Build

```bash
# GPU target (rtx5090 or spark)
cmake --preset rtx5090-release
cmake --build --preset rtx5090-release --parallel

# Pure-CPU build and unit test suite
cmake --preset cpu-only-release
cmake --build --preset cpu-only-release --parallel
ctest --preset cpu-only-release --output-on-failure
```

### Convert a Model

Install the Python converter dependencies (`pip install -r tools/convert/requirements.txt`), inspect built-in official recipes with `--list-recipes`, and convert a checkpoint:

```bash
python3 -m tools.convert --list-recipes

python3 -m tools.convert \
  --model /path/to/checkpoint \
  --recipe <official_recipe_or_path.py> \
  --out /path/to/model.ninfer
```

### Validate and Serve

Copy a starting-point configuration from [examples/configs/](examples/configs/README.md), validate it with `--dry-run`, and start serving:

```bash
cp examples/configs/rtx5090/qwen4-35b-a3b.toml serve.local.toml
./build/rtx5090-release/apps/ninfer-serve --config serve.local.toml --dry-run
./build/rtx5090-release/apps/ninfer-serve --config serve.local.toml
```

Query the OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

## Benchmarks

Evaluation covers cold-cache operator microbenchmarks, direct engine sweeps (`ninfer-bench`), and native end-to-end serving suites (`python3 -m tools.bench.serve`). See [docs/performance/methodology.md](docs/performance/methodology.md) and [tools/bench/README.md](tools/bench/README.md) for methodology and CLI usage; target reports with documented clock and power conditions live under `docs/performance/<target>/`.

## Tesla V100 (`sm_70`)

This fork targets NVIDIA Tesla V100 (`sm_70`) on CUDA 12.8.1 while staying aligned with upstream NInfer v2.

### Build, Test, and Serve

```bash
# Configure and build all targets with -Werror
cmake --preset v100-release
cmake --build --preset v100-release --parallel

# Run full CPU, GPU, operator, synthetic, and cuobjdump spill-gate tests
ctest --preset v100-release --output-on-failure

# Validate V100 config and start serving
cp examples/configs/v100/qwen4-35b-a3b.toml serve.local.toml
./build/v100-release/apps/ninfer-serve --config serve.local.toml --dry-run
./build/v100-release/apps/ninfer-serve --config serve.local.toml
```

Container build (CUDA 12.8.1):

```bash
docker build -t ninfer:v100 \
  --build-arg NINFER_TARGET=v100 \
  --build-arg CUDA_DEVEL_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04 \
  --build-arg CUDA_RUNTIME_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04 .
```

### Measured 5-Cycle A/B vs `archive/v1-volta` (`9f9ac047`)

Measured on Tesla V100-PCIE-32GB (HBM2 1053 MHz, Qwen4-35B-A3B, FP8 KV, FP32 GDN, host n-gram table, `--prefill-chunk 8192`, vision off, CUDA graphs on, cold prefix cache, 5 alternating cycles per side, 57–66 C, 0 errors; measured on `e8efff185`):

| Workload | `archive/v1-volta` (`9f9ac047`) | V100 v2 (`volta`) | Delta |
|---|---:|---:|---:|
| Prefill `p512` (650 tok) | 3,493.3 tok/s | 3,511.0 tok/s | +0.5% |
| Prefill `p4k` (4,707 tok) | 5,619.6 tok/s | 5,696.8 tok/s | +1.4% |
| Prefill `p16k` (18,982 tok) | 5,456.9 tok/s | 5,511.8 tok/s | +1.0% |
| Prefill `p32k` (38,017 tok) | 5,344.4 tok/s | 5,434.5 tok/s | +1.7% |
| Decode `B=1` plain | 125.4 tok/s | 128.7 tok/s | +2.6% |
| Decode `C=4` plain | 300.9 tok/s | 330.8 tok/s | +9.9% |
| MTP `K=3` `B=1` (code / prose) | 222.9 / 162.2 tok/s | 202.1 / 167.7 tok/s | -9.3% / +3.4% |
| MTP `K=3` `C=4` decode | 343.6 tok/s | 451.7 tok/s | +31.5% |
| DFlash2 `K=7` `B=1` (code / prose) | 195.3 / 177.6 tok/s | 192.6 / 173.1 tok/s | -1.4% / -2.6% |
| DFlash2 `K=7` `C=4` decode | 338.2 tok/s | 454.3 tok/s | +34.3% |
| Cold startup (plain / DFlash2 / MTP) | 79.1 / 85.4 / 93.2 s | 70.1 / 70.1 / 78.1 s | -11.4% / -17.9% / -16.2% |

DFlash2 KV cache capacity on `e8efff185` (`ninfer-serve --warmup 1`, `C=4`, FP8 KV, FP32 GDN, host n-gram): `868,224` peak (`840,256` at `C=4`, `workspace=0.84 GiB`) with `vision=0, --device-headroom 1GiB`; `823,232` peak (`795,264` at `C=4`, `workspace=0.96 GiB`) with `vision=1 (1GiB), --device-headroom 1GiB`; and `871,872` peak (`843,904` at `C=4`) with `vision=1 (1GiB), --device-headroom 512MiB` (matching `v1`'s `512MiB` headroom, where `v1` reported `858,521` shared KV tokens).

Notes: v2 runs with V100 adaptive speculative defaults (`--spec-adaptive 1`, `max_adaptive_verify_tokens=16`, `min_adaptive_draft_tokens=2`, `min_accept_to_expand=0.50`, `max_accept_to_shrink=0.22`), graph-width-snapped verify budgets with 3-step low-acceptance hysteresis, overlapped speculative state folding, vectorized `MPerWarp=1` SWA HMMA, coalesced raw-FP8 shared expert HMMA, `VoltaQpn` `context_kv_materialize`, dynamic per-tile scaled `N=128` prefill32 QSA indexer, and split Prefix/Suffix PLE workspace sizing. `B=1` `MTP code` matches `v1` round latency (`13.10` vs `13.02 ms/rd`, with single-prompt acceptance draw variance across cycles), and `B=1` `DFlash2` stays within `1.4–2.6%` of `v1` while keeping proposal and verify fused in one CUDA graph (`+34.3%` at `C=4`). Full `ctest --preset v100-release` passes 86/86 tests including `v100_spill_gate` (`STACK:0 LOCAL:0` across hot-path kernels).

### Upgrading from Legacy V100 (`archive/v1-volta`)

See [docs/migration.md](docs/migration.md) for the full v1 to v2 flag table. Common V100 flag renames:

- `--ple-placement` -> `--ngram-placement`
- `--memory-headroom` -> `--device-headroom` and `--host-headroom`
- `--spec-backend dflash2` -> `--speculative dflash`
- `--proposal-head optimized` -> `--proposal-head dedicated`
- `--no-prefix-reuse` -> `--prefix-cache 0`

## Documentation

Full index: **[docs/README.md](docs/README.md)**

- [Build, Deployment & Operations](docs/deployment.md)
- [Web Dashboard](dashboard/README.md)
- [Configuration Reference](docs/configuration.md)
- [Weight Conversion](docs/weight-conversion.md) and [Artifact Format](docs/artifact-format.md)
- [Architecture Overview](docs/architecture/layered-architecture.md)
- [Upgrading from Legacy NInfer (`archive/v1`)](docs/migration.md)

## Contributing & License

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an Issue or pull request.

NInfer is licensed under the [Apache License 2.0](LICENSE).
