# Engineering Guidelines

## Git workflow

Before editing, update the current working branch from its matching branch on
`origin` with `git pull --ff-only`. After making changes, review and test them,
stage only the files or hunks belonging to the task, and commit on the working
branch. Run `git fetch origin` and account for any incoming changes before
pushing to the matching branch on `origin`. After the push, run
`git pull --ff-only` again and verify that the local and remote tips match.
Investigate failed fast-forwards and preserve unrelated work. Never force-push
or discard changes to resolve divergence.

## Output Quality & Parity Gate

Output quality outranks speed and VRAM savings. Any change that can affect prompts, tokens, logits, sampling, or cache state (kernels, runtime/scheduler, cache tiers, loaders/quantization, sampling, chat templates, tokenization, grammar constraints, API sampling defaults) must pass parity before shipping. UI, status/metrics/health, docs, tooling, and test-only changes only need lint, tests, and a smoke check.

- **Kernel & unit parity:** Bitwise exact (`0` diffs) for indexing, routing, packing, radix-tree, CoW page-table, and state-copy ops; `rel_l2 < 1e-3` and `0` NaN/Inf for FP16/BF16 math.
- **End-to-end parity** against a known-good baseline across every affected path:
  - **(a)** Short prompts (`< 256` tokens)
  - **(b)** Long prompts (`>= 2,048` tokens, chunked prefill)
  - **(c)** Cached prefix, radix hit, L2 RAM restore, L3 NVMe restore, and fork-point follow-ups
  - **(d)** Structured output (`response_format` / `llguidance`) and `max_tokens=1` + `logprobs` probes (exact choice, `> 95%` mass on unambiguous classification, zero positional bias)
  - **(e)** Concurrent multi-slot batch decode and coalesced multi-prompt prefill (zero cross-slot leakage)
  - **(f)** Multi-turn agentic workload at recommended sampling defaults (`temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, thinking + tools, cached prefix `> 16k` tokens)

## Rust & HIP FFI

- Confine `unsafe` to `vegart-hip`; keep all other crates `#![forbid(unsafe_code)]` with strong newtypes (`BlockId`, `PageId`, `SlotId`, `NodeId`, `StageId`, `SeqId`).
- Expose HIP kernels via a thin `extern "C"` C ABI in `kernels/include/vegart_ffi.h` returning `int32_t` status codes.
- Verify `0 B` scratch spill on every new or edited `gfx906` kernel (`cmake --build kernels/build --target audit_zero_spill`).
- Pass `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` before GPU verification.

## Benchmarking

- Benchmark realistic multi-turn workloads at recommended sampling defaults (`temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, thinking + tools, context `> 16k` tokens), tracking decode `tok/s`, speculative acceptance, ITL, KV/GDN D2H volume, and L3 health.
- Run latency/throughput benchmarks against an isolated `127.0.0.1` server with uncontested GPU VRAM and clocks.
