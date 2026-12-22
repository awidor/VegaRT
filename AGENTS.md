# Engineering Guidelines

## Required Git workflow

These rules apply to every VegaRT change, including benchmark, test and
documentation changes, whether working here alone or across repositories.

1. Before editing, check the working tree and current branch with
   `git status --short --branch`. Confirm that the upstream is the matching
   branch on `origin` and run `git pull --ff-only`. Investigate a failed
   fast-forward before editing. Protect any unrelated local work.
2. Review and test the change. Stage only the files or hunks for this task,
   inspect the staged diff, run `git diff --cached --check` and commit on
   the working branch. Include required optimization documentation.
3. Before pushing, run `git fetch origin`, compare the branch tips and
   account for incoming changes. Recheck the integrated result. Push the
   reviewed commits to the matching branch with `git push origin <branch>`.
4. After the push, run `git pull --ff-only` again. Check
   `git status --short --branch` and verify that
   `git rev-list --left-right --count HEAD...origin/<branch>` reports
   `0 0`. Preserve and report any unrelated local changes.

Never force-push or discard changes to resolve divergence.

## Server-side development

Use the designated separate development server or build VM by default for
general CPU compilation, builds, lint, automated tests and resource-intensive
analysis.
Use the workstation for editing and lightweight checks. Keep build artifacts,
toolchain caches and temporary files on the development server. Limit CPU,
memory, I/O usage and parallel jobs so production services retain priority.

Use a separate server-side working copy of the exact source revision under
review, including relevant uncommitted changes and new files. Transfer only
permitted sources and data. Record the revision, any relevant diff, execution
environment, command and result. If the development server is unavailable or
unsuitable, investigate the cause and choose a suitable execution environment.
Use the workstation for platform-specific requirements, direct device access
or justified technical necessity, documenting the reason and limiting load.

Run toolchain-specific gfx906/HIP builds, kernel audits and device-dependent
GPU tests on suitable infrastructure under the applicable operating, access
and resource agreements. Coordinate use of shared GPU capacity and production
services under those agreements, including power-limit checks, approved test
windows and recovery procedures. Quality, parity, package and data security
requirements apply in every execution environment.

## Required optimization documentation

Maintain [OPTIMIZATIONS.md](OPTIMIZATIONS.md) in this repository. This
obligation applies even when VegaRT is the only checkout. Every optimization
change or completed performance experiment must update the relevant section
in the same work, including regressions, inconclusive trials and rejected
variants. Commit and push the update using the [required Git workflow](#required-git-workflow).

- Identify the backend, baseline and candidate revisions or settings,
  hardware, power limit, workload, sampling, cache state, run count and
  order. Link the in-repository test or give a reproducible command.
- Report comparable measurements with units, quality and parity results,
  trade-offs and limitations. Distinguish kernel timings from end-to-end
  results. If a measurement is unavailable, state what remains unverified.
- Record the decision, the actual default, any opt-in or fallback path and
  what evidence would justify revisiting the decision. Update README and
  architecture references when controls or behavior change.
- Describe workloads with synthetic examples. Publish only portable technical details.
  Exclude private identifiers, infrastructure details, local paths, secrets,
  user content, raw traces and links to resources outside the public project
  that a reader would need to access to reproduce the experiment.

## Output Quality & Parity Gate

Output quality outranks speed and VRAM savings. Any change that can affect prompts, tokens, logits, sampling, or cache state (kernels, runtime/scheduler, cache tiers, loaders/quantization, sampling, chat templates, tokenization, grammar constraints, API sampling defaults) must pass parity before shipping. UI, status/metrics/health, tooling, and test-only changes only need lint, tests, and a smoke check. For prose-only documentation changes, review the text and run applicable documentation checks.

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
- Verify `0 B` scratch spill on every new or edited `gfx906` kernel on a suitable HIP toolchain host (`cmake --build kernels/build --target audit_zero_spill`).
- Pass `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` before GPU verification. Run the general CPU checks on the designated build server and hardware-dependent checks in a suitable environment.

## Benchmarking

- Benchmark realistic multi-turn workloads at recommended sampling defaults (`temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, thinking + tools, context `> 16k` tokens), tracking decode `tok/s`, speculative acceptance, ITL, KV/GDN D2H volume, and L3 health.
- Run latency/throughput benchmarks against an isolated `127.0.0.1` server on a suitable GPU test host with uncontested GPU VRAM and clocks, under the applicable resource and operating agreements.
