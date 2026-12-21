# VegaRT

A Rust + HIP (`gfx906`) LLM inference engine for dual AMD Radeon Instinct MI50 32GB (64 GiB HBM2) GPUs. Text weights stay resident in HBM2 across a 2-stage pipeline (`PP=2`).

## Model & Quantization

### Qwen3.8-Flash-Next

VegaRT runs **[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** with **`IQ3_S`** GSQ-RCO GGUF weights and a `k8v4` KV cache.

- **Quantized weights & vision:** [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_S/` shard 1 + shard 2 PLE, and `mmproj-Qwen3.8-Flash-Next-BF16.gguf`).
- **Tokenizer & chat template:** `tokenizer.json` and `chat_template.jinja` from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
- **Speculative drafter (optional):** [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (packed as a `Q4_0` `DF2P` v1 `.pack` for `--dflash2-pack`, paired with `--draft-vocab`).

The `IQ3_S` split fits all model weights into 64 GiB HBM2 across 2× MI50 32GB with room for up to 262K physical L1 KV tokens and on-demand vision.

### NemoChonk Nano 95B-A7B

Use the four original consolidated safetensors shards, `params.json` and `tekken.json` from [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored). Conversion needs Python 3 and NumPy; serving does not.

```bash
python3 scripts/pack_nemo.py /models/nano-source /models/nano
vegart serve --nemo-pack /models/nano/nemo.pack --bind 127.0.0.1:11435
```

Keep the generated `tokenizer.json` beside the pack. In TOML, set `model.nemo_path` instead of GGUF, PLE, DFlash2 and vision paths. The pack includes the MXFP4 experts, Q8 matrices, native three-step MTP head and on-demand Pixtral encoder. `--no-spec` disables drafting. `--no-vision` releases the vision reserve. Default sampling is temperature 1, top-p 1, min-p 0.005, no top-k filter.

Thinking is off by default. The model ID and its aliases accept the same native efforts (`low`, `high`, `max`). `minimal` maps to `low`, `medium` to `high`, and `xhigh` to `max`. Use `reasoning_effort` in Chat Completions or `reasoning.effort` in Responses. `none`/`off` disables thinking; explicit `enable_thinking: false` wins. Enabling thinking without a level selects `high`. Messages and its token counter honor `output_config.effort` when `thinking.type` is `enabled` or `adaptive`.

`/health` reports the usable token limit after both GPUs are sized, up to 1,048,576 tokens **shared across slots**, including the requested output budget. Set `cache.l1_blocks_override = 16384` to require the entire window at startup rather than permit automatic downsizing. Long-context admission does not imply constant prefill latency.

Use a separate private L3 directory for each model. L3 keeps a bounded LRU snapshot across restarts. `cache.l3_io_threads` (1–8, default 1; four recommended on six cores) sets how many workers read or write one checkpoint ([measurements](OPTIMIZATIONS.md#parallel-l3-reads-and-writes)). Set `cache.l3_shadow_budgets = true` to compare four simulated budgets in `/v1/status`. Leave `cache.l3_short_min_us_per_mib = 0` for standard checkpoint admission. For bounded deferral, set `cache.l3_short_max_tokens` (1–256) with a positive threshold. The restore policy defaults to a 64-token minimum gain over RAM. The ready-read recheck is an opt-in. Long-suffix boundary capture and persistence after reuse are independent opt-ins. The status exposes separate reader, scheduler, and state-transfer timing. See [L3 recovery and measurement](ARCHITECTURE.md#l3-recovery-and-measurement) and [synthetic results](OPTIMIZATIONS.md#l3-recency-and-admission).

See [the Nano memory layout](ARCHITECTURE.md#native-nano-backend) for the lifetime of pinned host buffers at startup and during image encoding.

## Features

- **Wave64 `gfx906` HIP kernels:** Custom HIP C++20 kernels with `0 B` scratch spill, tuned `rocBLAS` GEMMs, and per-stage HIP graphs behind a C ABI.
- **2-stage pipeline (`PP=2`):** Splits layers across 2× MI50 over pinned host bounce buffers, with prefill/decode interleaving and batch-invariant coalesced burst prefill.
- **Speculative decoding:** Native MTP for Nano. Qwen uses a DFlash2 block-diffusion drafter (solo `pw=2` and batched multi-slot drafting) with GPU-resident ReplaySSM GDN rollback and fused GPU sampling.
- **3-tier prefix cache:** 64-cell Copy-on-Write paged `k8v4` KV and paged sparse indexer in L1 VRAM (up to 262K physical tokens on Qwen), idle-slot state parking, pinned host RAM in L2, and async `blake3` block-deduplicated NVMe storage in L3.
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

[`rust-toolchain.toml`](rust-toolchain.toml) pins the compiler used for
releases. The minimum supported version remains in `Cargo.toml`. To build
the kernels and the HIP release and run all checks that need no GPU:

```bash
scripts/build_checked.sh   # arguments go to CMake, JOBS limits parallelism
```

### 3. Serve

For Nano use the [native pack command](#nemochonk-nano-95b-a7b). The following example loads Qwen.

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

### NemoChonk Nano 95B-A7B results

In a two-turn tool workload on two 32 GB MI50s at 180 W each, the
`e13e801` reference processed 713 new input tokens/s on the first turn and
decoded 89.0 tokens/s across both turns. A separate mixed-load trial
reduced mean time to first content for short requests from 449 to 292 ms
with `short_prefill_first` and three active streams.

See [optimization results and reproduction commands](OPTIMIZATIONS.md)
for the exact comparisons, trade-offs and options that did not improve
performance on these workloads.

### Qwen results

Measured on 2× AMD MI50 32GB (`180 W`, `IQ3_S` + `k8v4`, `T = 1.0`, `top_p = 0.95`, `top_k = 20`, thinking + tools):

- **VRAM (`max_slots = 8`, 4,096 L1 blocks = 262K tokens):** `~29.2 GiB` GPU 0 (`~30.2 GiB` with vision loaded) / `~30.8 GiB` GPU 1.
- **Single-stream agentic (20–27K cached context):** `~95–105 tok/s` decode (`~10 ms` ITL), `~990–1,230 new tok/s` prefill.
- **Cold prefill:** up to `~1,430 new tok/s` at 8K tokens; `~1,235 new tok/s` at 128K tokens.
- **Concurrent decode (2 / 4 / 8 streams):** `~115 / 175 / 200` aggregate tok/s.

## Endpoints

- **Inference:** `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/models`
- **Status & UI:** `/` (monitor UI), `/health`, `/props`, `/slots`, `/v1/status`, `/v1/status/activity`, `/v1/status/history`, `/metrics`
  Clock controllers can poll `GET /v1/status/activity` for `in_flight` (active plus waiting sequences),
  `encoding` (outstanding image work) and `requests` (submitted requests since startup).
  The endpoint uses the same access policy as `/v1/status`.

### Chat options

For related local Nano label reads, set
`scheduler.hinted_boundary_min_tokens = 1024` and leave the global
penultimate threshold unset. A direct loopback caller can pass
`chat_template_kwargs.shared_prefix: true` to Chat Completions when
different questions share the preceding user message. The server
checks both the aligned prefix length and new prefill work. Omit the
hint for standalone or identical reads. The feature defaults to off.
See [checkpoint selection](ARCHITECTURE.md#l3-recovery-and-measurement)
and [measurements](OPTIMIZATIONS.md#request-scoped-prefix-reuse).

Chat Completions, Responses and Messages accept an optional `sampling_profile`.
The temperature defaults for `classification`, `extraction`, `tools`, `coding`
and `prose` are 0, 0.1, 0.3, 0.5 and 1.0 respectively. An explicit temperature
wins. Omitting both retains 1.0. Profiles leave reasoning, token limits, top-p
and top-k alone. Messages defaults to thinking disabled. Historical assistant
thinking and redacted thinking blocks are accepted and omitted from the prompt.
Explicit thinking requests still work.

On NemoChonk Nano, Chat Completions can combine `"reasoning_effort": "high"`
or another enabled effort with `response_format.type = "json_schema"` and
`response_format.json_schema.strict = true`. The native thinking turn appears
in `reasoning_content`. The server applies the schema to `content` immediately
after that turn. Both share the request's completion limit. Thinking stays off
by default. Empty reasoning or truncation fails the request. For SSE, assemble
the fields separately and use the JSON only after `finish_reason: "stop"`
and `[DONE]`. Discard partial output on error or disconnect.

Reuse the same system instructions at the start of a conversation and append
variable data to the user turn. Set `stable_tools: true` to sort tools by name
and JSON object keys for repeatable prefixes. Default ordering is unchanged.
Use the same options on Messages token-count queries.

Named and required tool choices constrain the offered list or require a call.
Unknown names and incompatible structured text requests are rejected. Tool
arguments must be objects and pass strict llguidance schema validation. The
server fails closed for unsupported constraints, incomplete calls and missing
required calls. SSE fragments are provisional. Wait for successful completion
before using arguments. A stream error has no success marker.

## Decisions

Use the model ID from `GET /v1/models`. Both routes accept up to 400 questions and
return one answer per question. Each question uses one greedy token with thinking
off. For example, send this JSON to `POST /v1/decisions`.

```json
{
  "model": "qwen3.8-flash-next",
  "input": "I was charged twice for one order.",
  "questions": [
    {"type": "predicate", "name": "duplicate", "instructions": "Was there a duplicate charge?"},
    {"type": "choice", "name": "team", "instructions": "Which team should handle this?",
     "choices": [{"value": "shipping"}, {"value": "billing"}]},
    {"type": "score", "instructions": "Rate the impact.",
     "levels": [{"label": "minor"}, {"label": "major"}]}
  ]
}
```

The [OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions)
route returns an ordered `answers` array. It accepts text or message and tool
evidence, including `input_text`, `input_json` and `input_image` parts.
Choice values are unique strings or booleans. Supply 2–255 choices, subject
to the tokenizer having enough distinct single-token labels.

For [System One](https://docs.typesafe.ai/api/system-one), send a keyed
question map to `POST /v1/systemone`. The response uses the same keys.

```json
{
  "model": "qwen3.8-flash-next",
  "state": {"ticket": "I was charged twice for one order."},
  "questions": {
    "duplicate": {"type": "noul", "instructions": "Was there a duplicate charge?"},
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"shipping": null, "billing": "Charges and refunds"}},
    "impact": {"type": "score", "instructions": "Rate the impact.", "criteria": ["minor", "major"]}
  }
}
```

Predicates and `noul` return the probability of yes. Scores average the
zero-based indices of 2–10 levels weighted by their probabilities. Probabilities
sum to one over the labels. Following [vLLM](https://docs.vllm.ai/en/latest/models/structured_decisions_models/),
`confidence` is the winning label's full-vocabulary probability. It can be low
even when one option dominates. System One also reports the total probability
on the labels and whether the model's top token was a label. Usage counts
all reads, including repeated input and cache hits.

These are local model estimates. Hosted-model calibration, refusal scoring,
explicit cache breakpoints, streaming, System One boxes and multipart assets
are unsupported. Run `python3 scripts/verify_decisions.py http://127.0.0.1:8080`
against a running Qwen or NemoChonk server to check answer quality and choice order.

For a cold long-prompt comparison across two independent caches, pass a fresh
`--long-prompt-tag` to `vegart parity --record-baseline`. Replay with
`--baseline-file` uses the saved prefix. A cache hit that leaves only one
prefill sweep still fails the chunking check.

### Replaying Nano with its native sampling defaults

[The default-sampling suite](scripts/compare_nano_defaults.py) runs the
same requests on a known-good binary and a candidate. It reads the effective
defaults from `/props` and sends no sampling filters or penalties. A paired
seed lets the two builds draw the same random numbers. The JSONL records
contain timings, token counts, cache and transfer counters, and SHA-256
digests of the requests and responses. The comparison covers text, reasoning,
tool arguments, finish reasons, token counts and the requested logprobs.

Use an isolated pair of GPUs, the same source fixtures and the same config
for both runs. The full suite needs eight slots, 16,384 L1 blocks, a
1,048,576-token context, RAM and NVMe caching, vision and Python Pillow.
Pass the serving scheduler's idle budget, decoding budget and step count
in `--scheduler`. For example, with 2048, 128 and 2, respectively, run

```bash
cargo build --release -p vegart-cli --features hip --example prefill_trials
opts=(--config /path/to/nano.toml --scheduler '{"idle":2048,"decoding":128,"steps":2}')
python3 scripts/compare_nano_defaults.py "${opts[@]}" \
  --binary /path/to/baseline/prefill_trials > baseline.jsonl
python3 scripts/compare_nano_defaults.py "${opts[@]}" \
  --reference baseline.jsonl > candidate.jsonl
```

Only use a baseline from a successful run. Select cases with `--suite`
(`short`, `structured`, `cache`, `batch`, `agent`, `vision`, `decode`).
The cache trial disables slot parking to exercise RAM and NVMe restores.
The agent reads cache source files, requests a test run, receives a
simulated result and answers two follow-ups with over 16k cached tokens.
No generated tool calls are executed. Use repeated `--arm` JSON arguments
with `--rounds 2` to compare execution settings in alternating order.

### Comparing Nano scheduler settings

Use a dedicated GPU window and an unauthenticated local Nano configuration
with at least three slots and separate prefill and decode sweeps. The
[trial server](crates/vegart-cli/examples/prefill_trials.rs) loads the model
once. It binds only to an ephemeral loopback port and starts a fresh engine
for each case, with a temporary L3 directory when persistence is enabled.
Only explicit L3 restore trials carry this directory over to the next case.
The production cache directory and service are never used by the trial server.

```bash
cargo build --release -p vegart-cli --features hip --example prefill_trials
python3 scripts/compare_prefill.py --config /path/to/nano.toml \
  --profile '{"idle":2048,"decoding":512,"steps":2,"grid":2048}' \
  --profile '{"idle":1024,"decoding":384,"steps":3,"grid":1024}'
```

`idle` and `decoding` set the prefill token budgets without and with an
active decoder. `steps` sets the number of decode turns per prefill chunk.
The optional `grid` sets the periodic checkpoint interval. For each profile
the [driver](scripts/compare_prefill.py) submits a short prompt during a
cold prefill, first alone and then with a streaming answer in progress.
It also repeats the long prompt and changes its final code. Each JSON row
reports client timings, cache reuse, checkpoint count and L3 bytes. Compare
the largest stream gap and short time to first content against cold latency
and total duration. The driver checks the output digest across profiles,
including top-five logprobs for the non-streaming requests. Use the same
case order and repeat before drawing throughput conclusions.

Tool calls can be buffered until complete. The agentic verification script
reports decode speed only for turns with observable intervals. A tool-only
turn with at most a header and one arguments event per call still contributes
to usage and time to first content. Check the timed turn and token counts.
If no turn supports a rate, the console shows `n/a` and the JSON omits decode
rate and inter-token latency.

### Nano decode and MTP trials

Set `speculative.nemo_gpu_greedy = true` to opt in to device-side token
selection on Stage 1. This covers greedy Nano decode (`temperature=0` or
`top_k=1`) without output probabilities, grammar, bias, token restrictions,
penalties or an EOS override. It preserves the CPU tie break by lowest
token ID and checks non-finite logits across the whole row. In a pure
decode sweep, greedy windows can use the compact path alongside windows
that need dense logits. The latter keep their original CPU sampling and
probability calculations. A combined prefill/decode sweep keeps dense
rows. Prefill and decision sampling are unchanged. The default is off.
This setting is independent of MTP depth.

For greedy structured responses, also enable `speculative.nemo_gpu_grammar`.
The runtime supplies the same llguidance bitsets to the GPU. Each uploaded
row occupies 32 KiB. Monitor `nemo_grammar_rows` and `nemo_grammar_h2d_bytes`
in the backend counters. Dense fallback remains available for mixed sweeps.

Set `speculative.nemo_target_only_at = 4` to skip drafts during Nano sweeps
with at least four active decoders, including combined prefill/decode
sweeps. Only decoders count. Verified grammar jumps remain available.
Smaller batches immediately resume the usual draft policy. Zero disables this switch. The spec counter
`nano_target_only_steps` tracks these sweeps. Both options default to off. `speculative.nemo_target_only_pipeline` overlaps two halves of such a batch across the stages; it is faster but uses more energy ([measurements](OPTIMIZATIONS.md#target-only-halves)).
Compare alternating profiles and check identical outputs on an isolated
host with `python3 scripts/compare_nano_policy.py --config /path/to/nano.toml`
using the trial binary described above.

### Optional native Nano optimizations

The feature switches below default to off (or zero). The MTP startup
and high-acceptance parameters apply to both cost policies. The GPU path remains limited to native
Nano. The model pack, context geometry and public sampling defaults are
unchanged.

| Section | Key | Effect |
| --- | --- | --- |
| `speculative` | `nemo_adaptive_mtp` | Legacy per-request verification-time and acceptance feedback by decode group size. Select zero to three drafts and periodically probe for recovery. |
| `speculative` | `nemo_mtp_cost_feedback` | Experimental native adaptive MTP policy that measures complete group cost per actual committed token by draft depth, including rollback and publication. Requires `nemo_adaptive_mtp`. |
| `speculative` | `nemo_mtp_stable_group_time` | Use group time feedback only after eight completed eligible rounds with the same pair or triple. Requires native adaptive MTP. Mutually exclusive with unrestricted cost and energy feedback. |
| `speculative` | `nemo_mtp_energy_feedback` | Also use pooled, sampled dual-MI50 board energy to choose lower-energy depths within 5% of the fastest observed cost. Requires cost feedback. |
| `speculative` | `nemo_mtp_cost_startup_tokens` | Default 8. Keep the legacy startup policy while any member of a pure decode group below four decoders is within its initial output tokens. Learn from the completed startup windows. Zero removes the token guard. Stable groups still require eight rounds. |
| `speculative` | `nemo_mtp_high_acceptance_probe_period` | Default 64 windows. Extend the normal 16-window probe interval only when all decoders have high acceptance and measured maximum-depth cost is at least 10% below direct decode. |
| `scheduler` | `nemo_first_decode_immediate` | Optional single decode turn for a fresh one-to-three-decoder text group just after standalone prefill. Waiting requests, image work, grammar and cancellation keep the normal scheduling path. Off by default. |
| `speculative` | `nemo_gpu_sampling` | Preview the sequence's ChaCha uniforms on the host. Stage 1 selects tokens using FP64 temperature, min-p and nucleus filtering in the top-k set, walking the resulting distribution by token ID. |
| `speculative` | `nemo_batch_mode` | 0 uses serial groups, 1 combines drafting and verification, 2 combines drafting and overlaps independent verification groups across stages. Mode 3 selects the verification path automatically. The target-only cutoff takes precedence. |
| `speculative` | `nemo_cross_step_pipeline` | Overlap two disjoint MTP decode groups of two or three decoders across steps: Stage 0 of one group runs while the other verifies and drafts on Stage 1. Takes precedence over `nemo_batch_mode` and the stable group time policy; the target-only cutoff still applies. Off by default. [Measurements](OPTIMIZATIONS.md#cross-step-decode-groups). |
| `pipeline` | `nemo_prefill_quads` | Share MXFP4 weights across four assignments at 64–127 rows and eight at 128 rows. The down projection uses 16 lanes per output. Each result scatters to the original rank. |
| `pipeline` | `nemo_local_tiles` | Keep packed activations in LDS for large Q8 projections and, with `nemo_prefill_quads`, for routed experts from 96 rows. Off by default. [Measurements](OPTIMIZATIONS.md#activations-in-local-memory). |
| `pipeline` | `nemo_tiled_vision` | Use 64×64 projection tiles and a separate transfer stream for Pixtral. Two 128 MiB pinned host buffers replace the single buffer during residency. The device reservation is unchanged. |
| `pipeline` | `nemo_decode_tiles` | One-wave Q8 rows and four-row vocabulary head tiles in decode. Bit-identical. Off by default. [Measurements](OPTIMIZATIONS.md#decode-tiles). |
| `pipeline` | `nemo_decode_graphs` | Capture single-sequence target passes after three warmups per shape. The [bounded graph cache](ARCHITECTURE.md#native-nano-backend) covers dense and sparse attention up to 1,048,576 positions. Images, drafts, multiple sequences and partial logits use direct launches. |

Stochastic GPU sampling supports temperatures from 0.01 to 10 and
`top_k=2..64`, or `top_k=0` with positive `min_p`. A broader surviving
support or an ambiguous probability boundary causes the entire affected
verification window to use the original CPU sampler. Only consumed draws
advance the request RNG. Logprob requests, penalties, bias, token
allowlists, EOS overrides and stochastic grammars stay on the CPU.
The initial prefill distribution is unchanged. On `/v1/status`, inspect
`backend.nemo_sample_rows` (compact rows in stochastic batches, including
greedy neighbours), `nemo_sample_fallbacks` (windows), `nemo_pipelined_pairs`,
`nemo_graph_captures` and `nemo_graph_replays`. The latter counts cache hits,
excluding the initial launch. `nemo_graph_capture_us` sums host time spent
recording and instantiating graphs across stages, excluding launch. The separate
`vision.encoding` gauge counts queued or executing image encodes, including
work before slot admission.

On a dedicated host with Pillow and the eight-slot profile described below,
retain a baseline `prefill_trials` binary from before these changes. Run
`python3 scripts/compare_nano_engine.py --config /path/to/nano.toml --reference /path/to/baseline`.
The [driver](scripts/compare_nano_engine.py) records ordered digests with
the old binary, then reverses the order of the new binary's profiles each
round. Add `--large` for the 1280×720 probe. Compare wall time and transfer
counters against the off arm and check the independent reference digest.

### Nano inference trials

Use the isolated eight-slot trial server, a private NVMe temporary directory
and the HIP test targets. The optional probe locates both board power sensors.

```bash
python3 scripts/compare_nano_inference.py --config /path/to/nano.toml \
  --suite pipeline auto scheduler short graphs --rounds 2 --probe kernels/build/bench_nemo_hardware
python3 kernels/scripts/audit_zero_spill.py kernels/build/CMakeFiles/bench_nemo_prefill.dir/tests/bench_nemo_prefill.cu.o
kernels/build/bench_nemo_prefill
```

The [driver](scripts/compare_nano_inference.py) alternates profile order,
checks concurrent output and compares ordered digests. Pipeline trials use
greedy, seeded, mixed and predictable streams at widths two and three.
`pipeline` compares modes 2 and 1. `auto` compares modes 2 and 3. Mode 3
combines pairs and overlaps triples only when every participating sequence
has a moving acceptance rate of at least 65%. It leaves larger groups in
mode 2 if drafting is allowed. Target-only work stays combined.
Scheduler trials vary short request arrival time beside a long input and
three or four running streams. Energy includes the cold and warm prompt,
while group latency excludes the warm replay. Graph trials match 384
output tokens below and above the 2,048-position sparse threshold and
exercise a crossing during decode. Use `--suite graphs_long` separately
for cold prompts beyond 4k, 16k and 32k. These require much longer
prefills. KV caches start empty per profile. Graphs persist in the loaded
backend, so inspect capture and reuse deltas per request. Compare both
decode time and total time with direct dispatch. The first graph-enabled
request may still need to record a new shape.

With `scheduler.short_prefill_first = true` and separate SRPF sweeps, a
batch of completed prompts totaling at most one block can return while
decoders are active, before appending a long partial prompt. Skipped
prompts receive the existing age boost. Idle, FIFO, capped and combined
sweeps keep their normal budgets. The option defaults to false.

The [kernel benchmark](kernels/tests/bench_nemo_prefill.cu) verifies finite,
bit-identical outputs before timing each set of synthetic shapes. Each
`PREFILL` row reports operation, rows, active experts or context end
(zero for Q8), arm, round and microseconds per launch or sequence.
Arm zero is the reference. Q8 uses 8/4/12 tokens per tile. MXFP4 up uses
128/64/256 threads and down uses 256/64/128/512/1024. Attention compares
8/4/2 heads per reduction, fused softmax with LDS, eight heads per logits
wave and shared queries. Logits and sparse index timings include clearing
unused output positions. Each timing uses ten repetitions in four
alternating rounds. Timings cover only the measured components.

### Short arrivals and resource trials

With `scheduler.nemo_yield_prefill = true`, an arriving text prompt
of at most 64 tokens by default can interrupt a single long Nano text prefill.
Enable SRPF and `short_prefill_first` and leave mixed batches off.
A free slot must be available. The feature defaults to false. It
keeps the normal idle budget if no short request arrives. The
`backend.nemo_prefill_yields` counter in `/v1/status` counts early
returns between device batches. See the [scheduling details](ARCHITECTURE.md#native-nano-backend).

Set `scheduler.nemo_yield_tokens` (64–256) to change both the arrival
limit and the idle per-prompt completion limit. With
`scheduler.nemo_yield_cached = true`, the arrival check also estimates
remaining work for a bounded set of longer text prompts using in-memory
checkpoints. The default checks only the input length.

To admit queued text before the L3 read starts, enable
`scheduler.nemo_yield_l3_arrival` together with cached and ready
yields, SRPF, short-first and asynchronous L3 restore. The default
is off. A published index match must leave a short suffix and meet
the minimum gain over RAM. This only returns control to the normal
scheduler. Active or queued image work excludes this extra path.
See [arrival trials](OPTIMIZATIONS.md#queued-text-before-an-l3-read).

Set `scheduler.nemo_yield_l3_ready = true` to extend the existing
solo text-prefill yield to a verified background L3 result with
at most `nemo_yield_tokens` remaining input tokens. The option
defaults to false. It uses the same free-slot, SRPF and device
batch boundary conditions during text-only work. The default vision
mode (`scheduler.nemo_yield_l3_vision_mode = 0`) preserves overlap when
image work is pending or active. Mode 5 limits this extra interruption
to the measured short single-output cases: one queued image command
with one or six ready L3 restores, or one running encoder with six.
All restores must be verified, each with at most eight new tokens
and up to four KV blocks of additional gain, during the first solo
2,048-token prefill chunk. The original command-dispatch boundary is
preserved, and an active encoder uses a bounded joined sweep. Normal
admission still validates the checkpoint and available capacity.
`cache.async_l3_ready_prefill_yields` counts actual early returns;
`cache.async_l3_ready_vision_active_yields` and
`cache.async_l3_ready_vision_queued_yields` distinguish image states.
Modes 1–4 are comparison variants documented in [OPTIMIZATIONS.md](OPTIMIZATIONS.md#ready-l3-restores-alongside-vision-work).


`scheduler.nemo_compact_labels = true` enables a compact transfer for
single-prompt, one-token greedy logprob reads with 1–128 allowed IDs,
no grammar, penalties or bias. Native decision reads still need the
unmasked distribution. The default is dense. Track compact transfers
in `backend.nemo_label_h2d_bytes` (IDs) and `nemo_label_d2h_bytes`
(status and logits) separately from `nemo_logits_d2h_bytes` (dense).
The trial profile accepts `yield_tokens`, `yield_cached`,
`yield_l3_ready`, `yield_l3_arrival` and `compact_labels` for these settings.

Use the [resource driver](scripts/compare_nano_resources.py) on an
isolated Linux host with two GPUs, board power sensors and a private
NVMe temporary directory. It needs the same configuration as the
[Q8 trials](#dense-q8-trials). The trial-only profile fields
`yield_prefill`, `short_us_per_mib`, `short_max_tokens` and `link_min_rows`
override the corresponding scheduler, admission and transfer settings
for one run. See the [paired results](OPTIMIZATIONS.md#short-arrivals-during-a-solo-prefill).

```bash
cargo build --release -p vegart-cli --features hip --example prefill_trials
cmake --build kernels/build --target audit_zero_spill bench_nemo_hardware
opts=(--config "$NANO_CONFIG" --binary target/release/examples/prefill_trials --probe kernels/build/bench_nemo_hardware)
python3 scripts/compare_nano_resources.py "${opts[@]}" --suite arrival link --rounds 4
python3 scripts/compare_nano_resources.py "${opts[@]}" --suite late burst control cache dialogue --rounds 2
python3 scripts/compare_nano_resources.py "${opts[@]}" --suite tools --rounds 2
python3 scripts/compare_nano_resources.py "${opts[@]}" --suite raw warmchat --rounds 2
python3 scripts/compare_nano_resources.py "${opts[@]}" --capped --suite cache dialogue raw warmchat --rounds 2
python3 scripts/compare_nano_resources.py "${opts[@]}" --link-min-rows 64 --suite link --rounds 4
python3 scripts/compare_nano_resources.py "${opts[@]}" --link-min-rows 64 --combined --suite tools --rounds 2
```

Only `tools` enables thinking. The driver reverses order each round and
compares ordered response digests across configurations. CPU time comes
from the trial process, resident size includes mapped weights and energy
covers both boards. The cache suite separates first use, memory replay
and reopen. Its write counters are cumulative within one engine and
reset on reopen. Published bytes are logical writes. Actual flash wear
and whole-system power require separate measurements.

The `raw` suite extends paired token prefixes without message boundaries.
Both `raw` and `warmchat` prime the prefill estimator with a long cold
request, included in cumulative write counters but excluded from the
timed short batches. Use `--capped` to compare standard admission with
`cache.l3_short_min_us_per_mib = 8000` and `cache.l3_short_max_tokens = 63`.
The optional `--combined` flag adds this policy and yielding to the
buffered arm in link or tool trials.

### Nano vision trials

The tiled Pixtral path uses [shape-dependent BF16 matrix tiles and
head-major attention](OPTIMIZATIONS.md#native-nano-vision-kernels).
Use the same full-context isolated trial profile as the Q8 tests.
Build a separate reference example at `0e9f6ed` and set `DIRECT_REF`
to its absolute path. The Python comparison requires Pillow.
The largest image takes substantially longer on the reference.

```bash
cmake --build kernels/build --target audit_zero_spill bench_nemo_vision
python3 kernels/scripts/audit_zero_spill.py kernels/build/CMakeFiles/bench_nemo_vision.dir/tests/bench_nemo_vision.cu.o
HIP_VISIBLE_DEVICES=0 kernels/build/bench_nemo_vision
HIP_VISIBLE_DEVICES=1 kernels/build/bench_nemo_vision
HIP_VISIBLE_DEVICES=0 kernels/build/bench_nemo_vision --large
cargo build --release -p vegart-cli --features hip --example prefill_trials
opts=(--config "$NANO_CONFIG" --reference "$DIRECT_REF" --candidate target/release/examples/prefill_trials --probe kernels/build/bench_nemo_hardware)
python3 scripts/compare_nano_vision.py "${opts[@]}" --suite image --rounds 2
python3 scripts/compare_nano_vision.py "${opts[@]}" --suite concurrent --rounds 2
python3 scripts/compare_nano_vision.py "${opts[@]}" --suite large --rounds 1
```

The [device sweep](kernels/tests/bench_nemo_vision.cu) checks every
output against arm zero before timing. The columns following `PREFILL`
are operation, patches or rows, width, arm, round and microseconds.
Attention arms 1–5 use (keys, queries per subwave) of (1,2), (2,3),
(1,1), (2,2), (1,4). The largest sweep runs arms 0–2. Matrix arms
1–6 use vector 64 × 64, scalar 128 × 64 and 64 × 128, then vector
128 × 64, 64 × 128 and 128 × 128. Check for `VISION PASS`.
[Full-model runs](scripts/compare_nano_vision.py) compare response
digests including top-five logprobs and validate warm image reuse.

### Routed MXFP4 trials

Use the same direct Nano setup as for [dense Q8](#dense-q8-trials).
The [sweep](kernels/tests/bench_nemo_mx.cu) creates synthetic weights.
Run one process at a time with both devices visible.

```bash
cmake --build kernels/build --target audit_zero_spill bench_nemo_mx
python3 kernels/scripts/audit_zero_spill.py kernels/build/CMakeFiles/bench_nemo_mx.dir/tests/bench_nemo_mx.cu.o
kernels/build/bench_nemo_mx 0
kernels/build/bench_nemo_mx 1
```

Check exit status and read `PREFILL op rows size arm round microseconds`.
For `mx-pack`, size is the number of input values per token. Arms 0
and 1 are scalar and vector packing. For `mx-up` and `mx-down`, size
is the expert pool. The first and last arms include packing. Arm 1
isolates the original multiplication. See the [trial table](OPTIMIZATIONS.md#routed-mxfp4-projections)
for the remaining arms. The microbenchmark reuses precomputed routes.

For stage attribution, build separately with `-DVEGART_NEMO_MX_TRACE=ON`
instead of Q8 tracing. Run the fixed suite below with only the traced
reference, one round and graphs disabled. Pipe the server's standard
error into `python3 scripts/nano_mx_trace.py`. The two diagnostic modes
are mutually exclusive. Disable both for all wall-clock measurements.

For the [paired model trials](scripts/compare_nano_mx.py), compile
`prefill_trials` at each revision with the corresponding audited
library and tracing disabled. Use private caches. The optional
intermediate build keeps four ranks on full chunks while enabling
the packing, pair and quad tile changes.

```bash
python3 scripts/compare_nano_mx.py --config "$NANO_CONFIG" \
  --reference "$DIRECT_REF" --candidate "$MX_TRIAL" --rounds 4 \
  --probe kernels/build/bench_nemo_hardware
```

### Dense Q8 trials

The [Q8 sweep](kernels/tests/bench_nemo_q8.cu) is an explicit build target.
Use a dedicated host. Audit the benchmark object separately from the library.

```bash
cmake --build kernels/build --target audit_zero_spill bench_nemo_q8
python3 kernels/scripts/audit_zero_spill.py kernels/build/CMakeFiles/bench_nemo_q8.dir/tests/bench_nemo_q8.cu.o
HIP_VISIBLE_DEVICES=0 kernels/build/bench_nemo_q8
HIP_VISIBLE_DEVICES=1 kernels/build/bench_nemo_q8
HIP_VISIBLE_DEVICES=0 kernels/build/bench_nemo_q8 --selected
HIP_VISIBLE_DEVICES=1 kernels/build/bench_nemo_q8 --selected
```

Read only complete runs ending in `Q8 PASS`. Each `PREFILL` row gives
shape, token count, input columns, arm, round and microseconds. The
`pack` rows compare the original pack with four values per lane. Matrix
rows in the default sweep include the original pack in all arms. Arm 0
uses the `5a6831a` dispatch. With `--selected`, arm 1 runs the full
new dispatch including its packing threshold. Without that option,
the sweep measures tile alternatives. Arms 1–4 vary lanes, outputs,
threads and unrolling. At 3,072 columns, arms 5 and 6 use the specialized 96-block traversal. Above four
rows the last two arms use four- and six-token tiles. See the [shape
table and compiler results](OPTIMIZATIONS.md#dense-q8-after-cache-recency).

For stage attribution only, configure a separate HIP build directory
with `-DVEGART_NEMO_Q8_TRACE=ON`, audit it and set `VEGART_KERNELS_LIB_DIR`
to its absolute path when building a separate `prefill_trials` example.
To instrument the old reference with the current source, set the
`tuned` template default of `dense` to false in that separate tree.
Keep graphs off. With the fixed suite and just this binary as reference,
pipe the server's standard error to `python3 scripts/nano_q8_trace.py`.
It groups pack and projection intervals by device, mode, input rows
and shape. Mode 0 is the target, modes 1 and 2 are proposal passes.
The fixed single-request suite uses more than four rows for prefill.
The diagnostic build synchronizes after each forward. Keep it out of
service and rebuild without the option for all end-to-end comparisons.

```bash
python3 scripts/compare_nano_q8.py --config "$NANO_CONFIG" \
  --reference "$DIRECT_REF" --candidate "$Q8_TRIAL" --rounds 4 \
  --probe kernels/build/bench_nemo_hardware --suite fixed mixed tools
```

The [loopback driver](scripts/compare_nano_q8.py) requires a fresh private
cache for each profile. The default suite is `fixed`. Only `tools` enables
thinking. Use the [trial profile](OPTIMIZATIONS.md#dense-q8-after-cache-recency)
and retain the same weights and tokenizer for every build.

### Native GPU diagnostics and overlap

The following `[pipeline]` switches default to off. They are independent
of speculative batch mode and do not reserve text slots.

| Key | Behavior |
| --- | --- |
| `nemo_timings` | Collect per-device HIP event intervals under `backend.nemo_timings` in the status response. |
| `nemo_parallel_vision` | Use a single Pixtral worker with a private compute stream, staging buffers and scratch. The tiled path checks for cancellation after each group of three layers. |
| `nemo_vision_cus` | Zero leaves the encoder stream unrestricted. For an explicit mask, enable parallel vision and request 1–60 compute units on a 60-CU device. The stream must pass a mask readback check. |
| `nemo_async_link` | Use two pinned host slots and dedicated D2H and H2D streams for the stage link. |
| `nemo_async_link_min_rows` | Minimum rows per buffered transfer (1–128, default 1). Smaller batches use direct copies. |
| `nemo_async_meta` | Upload row and page tables through two pinned buffers in stream order instead of draining the stage. Off by default. |

Build the HIP test targets and the `prefill_trials` example. Run the
following on an isolated dual-GPU host, with a matching eight-slot
reference binary, a private NVMe temporary directory and Pillow available.

```bash
python3 scripts/nano_hardware.py --mask
python3 scripts/compare_nano_hardware.py --config /path/to/nano.toml --reference /path/to/baseline
kernels/build/bench_nemo_cooperative
```

The [device probe](scripts/nano_hardware.py) joins KFD nodes by PCI address.
A missing attribute is unknown. A zero peer flag means direct access in
that direction is unavailable. The optional mask test creates and destroys
a stream. It does not measure throughput. The
[comparison](scripts/compare_nano_hardware.py) alternates profiles, samples
board power when readable, compares output digests and injects three short
requests during image processing. Use `--width 1280` for the larger image.
The [cooperative benchmark](kernels/tests/bench_nemo_cooperative.cu) checks
the occupancy limit and compares the two-step MTP proposal reduction with
a grid-synchronized kernel. This experiment runs outside inference.

### Paired Nano load trials

Build `prefill_trials` as above. Use an isolated host, a native eight-slot
Nano profile with the full context, MTP enabled, elastic vision and L3.
Set `TMPDIR` to an empty, writable directory on the test NVMe device.
Each run creates a private subdirectory. A trial can reopen only the
previous trial's subdirectory. No listener or cache path is taken from
the running service.

```bash
python3 scripts/compare_nano_load.py --config /path/to/nano.toml \
  --suite load overlap cache vision --rounds 2
python3 -m unittest discover -s scripts
```

- `load` compares the four-decoder cutoff with no drafting for a single
  seeded stream, a cutoff of two for pairs and triples, and uninterrupted
  adaptive drafting for four to eight concurrent requests. Pairs and triples
  run both greedy and seeded tasks. Larger groups alternate seeded and
  greedy tasks. The order reverses on every other round. Each row measures
  wall time, median time to first content and mean decode time per token
  after the first. The concurrent interval must include output from every
  stream. Check the draft, acceptance and target-only counts alongside time.
- `predictable` checks the same cutoff on integer sequences with high
  draft acceptance. Run `--suite predictable --tokens 48 --seed 851` for a
  greedy pair and a seeded triple. A cutoff that helps prose can hurt
  predictable continuations.
- `overlap` sends a long cold prompt and a short question while three streams
  are active. It compares separate 256/4 and 128/2 prefill/decode turns
  with a mixed sweep sharing a budget of 128 rows. The latter uses the
  existing mixed draft policy and one decode turn per sweep. Check the
  actual mixed sweep count. A shared forward pass does not imply concurrent
  kernel execution. The longest gap is between stream events, which may
  carry more than one token.
- `cache` fills a private L3 at the configured budget and with an 80 MiB
  budget, then reopens it with fresh L1 and L2 to check the newest and
  oldest entries. Use a base budget large enough for all four checkpoints.
- `vision` requires Pillow and runs only when requested. Four different
  synthetic JPEGs exercise two cold loads and two resident encodes with
  a two-second idle timeout. The trial measures reload cost. Use separate
  traffic observations to select a residency timeout.

Each successful JSON line includes a digest of ordered results. Comparisons cover text,
finish reasons, token counts, and top-five logprobs on the non-streaming
prefill and cache probes. Failures produce a nonzero exit. These synthetic
trials supplement the release parity checks.

### Optional client metrics

Assign TCP peer addresses to numeric groups using a TOML table such as
`[server.client_groups]` with `"192.0.2.1" = 1`. Up to 64 peers can share
group IDs 1–32. Other peers use group 0. Forwarding headers are ignored.
With any mapping configured, a direct loopback GET without an Origin header
can read `/metrics/clients`. Keep this endpoint out of reverse proxies.
Normal API authentication still applies. Counters reset on restart.
Requests count HTTP responses, including errors. Sequence-level counters
include completions, length stops, cancellations, errors, prompt and cached
tokens, and generated tokens. First-token and generation times start at
submission and are summed in microseconds. The first-token buckets count
individual intervals with millisecond upper bounds and a final overflow bin.
No prompts, responses or peer addresses are included in the output.

### Nano transfer counters

The `backend` section of `/v1/status` counts compact target rows
(`nemo_greedy_rows`), their batches (`nemo_greedy_batches`) and dense
logit bytes (`nemo_logits_d2h_bytes`). `nemo_greedy_d2h_bytes` counts all
returned IDs and the status word, including unused IDs for dense neighbours.
Stochastic draws report the packed parameters and returned IDs in
`nemo_sample_h2d_bytes` and `nemo_sample_d2h_bytes`. These counts exclude
the draft head and other state transfers. With `pipeline.nemo_timings`
enabled, `nemo_logits_wait_us` measures the host time in the blocking
readback, including queued target work, and `nemo_logits_host_us` measures
validation and copying of the dense rows after download.

On an isolated host, build the trial server above and use a base
configuration with native MTP enabled and at least four slots.

```bash
python3 scripts/compare_nano_decode.py --config /path/to/nano.toml \
  --scheduler '{"idle":2048,"decoding":256,"steps":4,"grid":1024}'
```

The [driver](scripts/compare_nano_decode.py) checks free text, code,
concurrent top-1 and seeded stochastic outputs across a CPU reference
and GPU-enabled profiles with zero to three draft tokens. Trial profiles
accept `gpu_greedy` and either `mtp` (fixed depth, with backoff and grammar
jump-forward disabled) or `cap` (production replay with the configured
heuristics). Zero means target-only, using the same resident weights.
Each timing includes the request's prefill and HTTP round trip.

The [cost driver](scripts/compare_nano_costs.py) pairs fresh-cache profiles
at the same output lengths and seeds. It covers mixed greedy and dense
logprob windows, draft-depth and decoder-count policies, verification
modes, stage copies and long-context graph reuse. It records process CPU
and I/O, sampled peak RSS and per-board power, utilization and VRAM.
Use a private `TMPDIR` on a Linux host with two MI50s and the full
native eight-slot configuration. `--power-limit` names the required limit
per board and defaults to 140 W. The driver checks both boards before and
after each trial, never changes the limit, and records it in every row.
The [cache driver](scripts/compare_nano_cache_costs.py) has the same
option. The `tools` case explicitly requests
thinking high, and other cases leave thinking off.

```bash
python3 scripts/compare_nano_costs.py --config "$NANO_CONFIG" \
  --binary target/release/examples/prefill_trials \
  --probe kernels/build/bench_nemo_hardware \
  --suite engine --cases dense-2 dense-4 dense-8 schema-dense mixed vision warm \
  --rounds 2
```

Use `--reference` with the JSONL from a known-good build for exact output
digest comparison and `--reverse` to reverse the first profile order.

The `arrival` case sends a short question during a solo prefill, `vision-hd`
runs text beside a 1280-pixel image, and `decision` asks two questions about
one long state. `--suite stages` measures GPU time per target launch on each
stage while one to eight rows decode without drafts:

```bash
python3 scripts/compare_nano_costs.py --config "$NANO_CONFIG" \
  --binary target/release/examples/prefill_trials \
  --probe kernels/build/bench_nemo_hardware \
  --suite stages --cases stages-{1..8} --rounds 2
```

Its closing row lists an ideal throughput ratio for two half groups that
alternate between the stages. The bound excludes transfers, readback and
host work. Isolated power sensor read failures are retried and counted in
`sensor_read_errors`.

For adaptive MTP cost feedback, `--suite cost_mtp` compares legacy, time
and energy policies with the same four-decoder pause. `--suite cost_load`
compares the active pause against experimental no-pause cost feedback.
Both policies use actual committed output tokens. The cost telemetry
in `spec.nano_mtp_costs.by_width` records wall time, commit and rollback
costs, actual draft depth and pooled energy samples. It is also available
in the legacy path with Nano timings enabled. `--only-arm` selects
individual alternatives. `--suite mtp_startup` independently varies the
legacy startup reuse and high-acceptance probe interval, including the
previous cost policy with 0 startup tokens and a 16-window period.
`--suite mtp_first_decode --cases stagger-3` independently compares the
first-decode scheduling option on the legacy and refined cost paths.
The independent `--suite mtp_stable_group` compares per-request selection with
`speculative.nemo_mtp_stable_group_time = true` on sustained pairs and triples.
The [paired trials](OPTIMIZATIONS.md#stable-group-time-feedback) cover
the eight-window qualification, replacement fixture and gaps by stream.
The cost status also separates the wait after the first token from the
work until the next confirmed token.

```bash
python3 scripts/compare_nano_costs.py --config "$NANO_CONFIG" \
  --binary target/release/examples/prefill_trials \
  --probe kernels/build/bench_nemo_hardware \
  --suite cost_mtp --cases blend-long-1 blend-long-2 blend-long-3 count-long-3 mixed transition \
  --rounds 2
```

The `cost_tools` suite is a single explicit thinking-high comparison of
legacy, time, energy and target-only paths. `--tool-control LABEL BINARY CONFIG`
adds an independent prior build and profile to that comparison. Per-turn
decode, draft and finalization counters, board energy and GPU clock
samples are recorded separately for prefill and decode. The board
power meter integrates readings over approximately 50 ms intervals. It
requires two compatible MI50 sensors and discards stale readings and
encoder overlap. Time feedback continues if energy samples cannot be
attributed to one stable decode group.

Use `python3 scripts/verify_thinking_schema.py http://127.0.0.1:8080`
to check strict schema output on a separate local test server.

### Prefill timing

For idle pipelined text slices, take deltas of `spec.telemetry.prefill.idle_drain`
from `/v1/status`. The residual is wall time minus Stage 0 compute, Stage 0
gaps and the last Stage 1 forward. Six additive fields estimate where it goes:

- `setup_ms` covers host preparation up to the first Stage 0 submission.
- `earlier_wait_ms` and `penultimate_wait_ms` measure exposed host waits for
  earlier Stage 1 completions and the penultimate completion, respectively.
- `checkpoint_ms` covers exposed checkpoint waits and assembly before the last
  Stage 1 submission. `handoff_ms` covers the remaining interval before it.
- `finish_ms` includes final transfers, host work and clock skew. It can be signed.

The cutoff estimates Stage 0 completion from its first host submission and GPU
event durations. These counters introduce no extra GPU waits. Do not add
`checkpoint_total_ms` to the breakdown. It includes CPU work hidden under GPU
execution. `deferred_checkpoints` counts host assemblies queued behind the
following forward. Compare with `pipe_serial_cp=1` in the staging tuning file.
The agentic verification script checks the accounting when samples are present.

## Docs & License

- [OPTIMIZATIONS.md](OPTIMIZATIONS.md) — Measured effects, rejected variants, parity evidence and reproduction commands.
- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture, memory layout, caching, and `gfx906` kernel notes.
- [AGENTS.md](AGENTS.md) — Quality/parity gate, Rust/FFI rules, and benchmarking guidelines.
- Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
