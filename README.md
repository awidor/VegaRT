# VegaRT

A Rust + HIP (`gfx906`) LLM inference engine for dual AMD Radeon Instinct MI50 32GB (64 GiB HBM2) GPUs. Model weights stay resident in HBM2 across a 2-stage pipeline (`PP=2`).

## Model & Quantization

Built for **[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** using the **`IQ3_S`** GSQ-RCO GGUF quantization with a `k8v4` KV cache:

- **Quantized weights & vision:** [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_S/` shard 1 + shard 2 PLE, and `mmproj-Qwen3.8-Flash-Next-BF16.gguf`).
- **Tokenizer & chat template:** `tokenizer.json` and `chat_template.jinja` from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
- **Speculative drafter (optional):** [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (packed as a `Q4_0` `DF2P` v1 `.pack` for `--dflash2-pack`, paired with `--draft-vocab`).

The `IQ3_S` split fits all model weights into 64 GiB HBM2 across 2× MI50 32GB with room for up to 262K physical L1 KV tokens and on-demand vision.

## Features

- **Wave64 `gfx906` HIP kernels:** Custom HIP C++20 kernels with `0 B` scratch spill, tuned `rocBLAS` GEMMs, and per-stage HIP graphs behind a C ABI.
- **2-stage pipeline (`PP=2`):** Splits layers across 2× MI50 over pinned host bounce buffers, with prefill/decode interleaving and batch-invariant coalesced burst prefill.
- **Speculative decoding:** DFlash2 block-diffusion drafter (solo `pw=2` and batched multi-slot drafting) with GPU-resident ReplaySSM GDN rollback and fused GPU sampling.
- **3-tier prefix cache:** 64-cell Copy-on-Write paged `k8v4` KV and paged sparse indexer in L1 VRAM (up to 262K physical tokens), idle-slot state parking, pinned host RAM in L2, and async `blake3` block-deduplicated NVMe storage in L3.
- **HTTP server:** OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) SSE APIs, HuggingFace `tokenizers`, `minijinja` chat templates, incremental `<tool_call>` streaming, `llguidance` structured JSON/CFG outputs, on-demand BF16 vision, and a built-in monitor UI at `/`.

## Workspace

- `kernels/` — Wave64 `gfx906` HIP kernels (`libvegart_kernels.a`), zero-spill auditor, CTest suites, and ROCm Dockerfile (`kernels/docker/Dockerfile.rocm-gfx906`).
- `crates/vegart-core` — Config, model geometry, VRAM budgeting, GGUF/PLE/DFlash2/vision loaders, and sampling.
- `crates/vegart-hip` — Safe Rust RAII wrappers over `vegart_ffi.h` and a deterministic CPU mock backend.
- `crates/vegart-cache` — CoW `PagedKvPool`, `UnifiedRadixTree`, idle-slot parking, checkpoint policy, and L1/L2/L3 HiCache.
- `crates/vegart-runtime` — `StageExecutor`, `LpmScheduler`, coalesced/interleaved prefill, speculative controller, and vision lifecycle.
- `crates/vegart-server` — HTTP/SSE server, tokenizers, chat templates, tool-call parser, `llguidance`, Prometheus `/metrics`, and monitor UI.
- `crates/vegart-cli` — CLI binary (`vegart serve`, `vegart inspect`, `vegart parity`, `vegart bench`).
- `data/` — Audited `gfx906` `rocBLAS` Tensile solution table.
- `scripts/` — GPU parity and benchmark harnesses (`verify_and_bench.py`, `burst_prefill_bench.py`).

## Build & Run

### 1. HIP kernels (Linux + ROCm `gfx906`)

```bash
# On Debian system ROCm, pass:
#   -DCMAKE_HIP_COMPILER=/usr/bin/clang++-17 -DCMAKE_PREFIX_PATH=/usr/lib/x86_64-linux-gnu/cmake
cmake -S kernels -B kernels/build -DCMAKE_BUILD_TYPE=Release
cmake --build kernels/build -j$(nproc)
cmake --build kernels/build --target audit_zero_spill
ctest --test-dir kernels/build --output-on-failure
```

Container image: `kernels/docker/Dockerfile.rocm-gfx906`.

### 2. Rust workspace

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p vegart-cli --features hip
```

### 3. Serve

```bash
./target/release/vegart serve \
  --bind 127.0.0.1:8080 \
  --model-id qwen3.8-flash-next \
  --gguf /path/to/model-00001-of-00002.gguf \
  --ple /path/to/model-00002-of-00002.gguf \
  --dflash2-pack /path/to/dflash2-q4.pack \
  --draft-vocab /path/to/draft_vocab.bin \
  --vision /path/to/mmproj-bf16.gguf \
  --l3-dir /var/lib/vegart/l3-cache \
  --tokenizer /path/to/tokenizer.json \
  --chat-template /path/to/chat_template.jinja \
  --ple-io ram \
  --max-slots 8 \
  --solo-pw2
```

Options can also be supplied via `--config /path/to/vegart.toml`.

### Mock mode (CPU)

```bash
cargo run -p vegart-cli -- parity
cargo run -p vegart-cli -- serve --mock --bind 127.0.0.1:8080
```

## Dual-MI50 Performance

Measured on 2× AMD MI50 32GB (`180 W`, `IQ3_S` + `k8v4`, `T = 1.0`, `top_p = 0.95`, `top_k = 20`, thinking + tools):

- **VRAM (`max_slots = 8`, 4,096 L1 blocks = 262K tokens):** `~29.2 GiB` GPU 0 (`~30.2 GiB` with vision loaded) / `~30.8 GiB` GPU 1.
- **Single-stream agentic (20–27K cached context):** `~95–105 tok/s` decode (`~10 ms` ITL), `~990–1,230 new tok/s` prefill.
- **Cold prefill:** up to `~1,430 new tok/s` at 8K tokens; `~1,235 new tok/s` at 128K tokens.
- **Concurrent decode (2 / 4 / 8 streams):** `~115 / 175 / 200` aggregate tok/s.

## Endpoints

- **Inference:** `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/models`
- **Status & UI:** `/` (monitor UI), `/health`, `/props`, `/slots`, `/v1/status`, `/v1/status/history`, `/metrics`

## Docs & License

- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture, memory layout, caching, and `gfx906` kernel notes.
- [AGENTS.md](AGENTS.md) — Quality/parity gate, Rust/FFI rules, and benchmarking guidelines.
- Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
