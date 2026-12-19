# Architecture

VegaRT is split into two layers:

- **HIP C++20 kernels (`kernels/` → `libvegart_kernels.a`):** Wave64 `gfx906` kernels and `rocBLAS` wrappers exposed through a C ABI (`kernels/include/vegart_ffi.h`).
- **Safe Rust control plane (`crates/`):** Model loading, HIP RAII and graph runner, CoW paged KV and 3-tier prefix cache, continuous-batching scheduler, speculative controller, and HTTP/SSE server. Only `vegart-hip` uses `unsafe`.

## Target Hardware & Model

Targets **2× AMD Radeon Instinct MI50 32GB** (`Vega 20` / `gfx906`, 60 CUs, native wave64, 1,024 GB/s HBM2 per card, 64 GiB total HBM2) in a fixed 2-stage pipeline (`PP=2`) over pinned host bounce buffers, with the text trunk resident in HBM2.

### Native Nano backend

The [Nano pack](README.md#nemochonk-nano-95b-a7b) has a 4 KiB header and four
sections for the embedding, stage 0, stage 1 with MTP, and vision. The
loader checks the section lengths against the kernel layout. The text
pipeline runs 21 steps on GPU 0 and 19 on GPU 1. Stage 1 also loads the
embedding when drafting is enabled. The stages share one logical block
pool and store their own local KV and index data for each token.

The pack stays mapped read-only. Each stage alternates between two 1 MiB
pinned host buffers. While the GPU reads one buffer, the CPU fills the
other. A stream event protects both the source and destination until the
copy completes. The buffers are released after each section upload.
The elastic vision tower pairs GPU 0 scratch
with one 128 MiB pinned host buffer. Each layer is copied into that buffer
while the preceding kernels can run, then uploaded on the compute stream.
The upload completes before the next CPU overwrite. Both allocations are
released on vision unload. This keeps read-only file pages out of host DMA
registration and bounds pinned memory independently of the pack size.

With tiled vision the two host and device layer buffers alternate.
A ready event fences the host copy before its staging buffer can be reused.
The transfer stream waits for the previous reader's consumed event before
overwriting a device layer. Both device layers fit in the original scratch.

In Nano batch mode 2, both disjoint slot groups reserve their windows
before dispatch. Once group A's link has reached stage 1, stage 0 can launch
group B. Group A's sampling and host transfers finish before the shared
stage 1 metadata and logits are reused. The executor validates the entire
result set before committing either group.

Nano target graphs use fixed device pointers. The cache key records the
stage, verification width (1–4 rows) and one of 13 context buckets from
256 through 1,048,576 positions, doubling each time. That bounds the cache
at 52 entries per stage, created on demand after three direct warmups.
Only the launch grid and scratch pitch round up. The slot, actual row
positions and page table come from the current metadata upload. Admission
still uses the actual input and output budget and the allocated KV pool.

The buckets preserve the single-row logits switch at 512, the dense to
sparse transition at 2,048 and the sharded selector above 32,768. Sparse
index scoring skips padded positions before dereferencing a page. Selection
uses the causal end of each row and still picks at most 2,048 keys.
The score tile holds 16 rows even at the largest pitch. Mixed dense and
sparse rows are valid within a single verification window. Draft passes
with changing offsets stay on direct launches.
[Options and comparison](README.md#optional-native-nano-optimizations)

For parallel Pixtral the engine actor manages residency, then hands the
encoder job and its activity lease to a serial worker. The worker releases
the text lock before entering its own GPU stream. Tiled encoding keeps the
activation plane across slices and fences device and host buffers before
checking cancellation. Engine shutdown joins the worker. Image jobs are
visible under `vision.encoding` even before text admission.

The optional asynchronous link records stage 0 completion, downloads to
a pinned slot while the other stage uploads metadata, and waits on the
download event on the host. A device-local event orders the upload before
stage 1 consumes the link. Slot reuse waits for that upload. Both copy
streams drain on error and before buffer destruction. Peer access is not
required.

Optional timing counters record prefill, decode, individual MTP passes,
vision work and stage-link copies. Link bytes count each device's own
direction. Host waits and event intervals describe different observations
of overlapping work. Use end-to-end wall time for throughput. Pending or
skipped samples are reported separately. [Controls and tests](README.md#native-gpu-diagnostics-and-overlap)

### Qwen backend

The default geometry targets hybrid sparse-attention + recurrent MoE models (`Qwen3.8-Flash-Next IQ3_S` + `DFlash2`):

- **Trunk:** 48 layers — 36 Gated DeltaNet (GDN) recurrent layers + 12 Qwen Sparse Attention (QSA) layers (`layer % 4 == 3`, `top_k = 2048`, `idx_block = 4`, `page_size = 4`, `n_head = 24`, `n_head_kv = 2`, `head_dim = 256`, `idx_key_dim = 128`).
- **MoE:** 512 routed experts per layer (top-10 active), shared expert, and hyper-connections (`hc = 4`, `hc_lr = 320`).
- **Embeddings:** Token embedding (`IQ4_XS`) and host-RAM Per-Layer Embeddings (`PLE`, pre-faulted/`mlock`'d or demand-paged `mmap`).
- **Speculative drafter (`DFlash2`):** 5-layer `Q4_0` block-diffusion drafter with an indexed `Q6_K` target head tapping layers `{5, 15, 25, 35, 45}`.
- **Elastic vision:** Optional BF16 projector (`mmproj`) loaded on demand onto GPU 0 and unloaded after an idle timeout.

Default split is `layer_split = 25` (GPU 0: layers `0..24`, GPU 1: layers `25..47`), configurable via `--layer-split`. Both stages load weights in parallel.

## Memory Layout

- **KV + paged indexer (`k8v4`, 6 QSA layers/GPU):** `816 B` (`K` int8 + fp16 scales, `V` Q4_0) + `128 B` paged FP32 `idx_pooled` = **`5,664 B` per token per GPU** (`189,573` physical tokens per GiB/GPU).
- **Per-slot recurrent state:** `59.2 MiB` (GPU 0) + `53.0 MiB` (GPU 1) ≈ **`113.2 MiB`** exact FP32 GDN state (including PLE conv history and tails), plus `~20–25 MiB` for the DFlash2 slot KV ring on GPU 1.
- **Auto-sized L1 pool:** Startup grows the L1 pool up to `l1_auto_max_blocks = 4096` (64 tokens/block = 262,144 physical tokens) while keeping `l1_auto_min_free_vram_mib = 500` free per GPU and a `~1 GiB` vision reserve on GPU 0 (`~29.2 GiB` GPU 0 / `~30.8 GiB` GPU 1 at 8 slots).

## Subsystems

### Request preparation

The server compiles the template once. Each tokenizer factory keeps up to eight pristine grammar matchers for specs up to 32 KiB. Cache keys preserve property order and strictness. Each generation or tool validation gets its own parser state. Streaming clients receive an error instead of a terminal success if a call fails validation.

### Prefix Cache & 3-Tier HiCache (`crates/vegart-cache`)

- **L1 VRAM (`PagedKvPool`):** Manages 64-token blocks (16 pages of `page_size = 4`) holding `K`, `V`, and paged `idx_pooled` together. Radix edges share ref-counted `BlockId`s via Copy-on-Write; forks copy only a partial trailing block (`<= 63` tokens). When full, eviction refills a batched free reserve (`l1_free_reserve_blocks = 64`) in one pass.
- **Idle-slot state parking (`park_idle_slots = true`):** Finished slots stay parked at their generation tip, and idle slots receive device-to-device copies of a prompt's final `MessageBoundary` checkpoint (`113 MiB`) during prefill so the next turn resumes directly on GPU.
- **Radix tree & checkpoints:** Keys on token spans and `ImageSpanKey { offset, blake3_hash }`. Captures FP32 GDN/PLE state and DFlash2 taps asynchronously at message boundaries, automatic fork points, 2,048-token intervals, and request ends.
- **L2 Host RAM (`l2_ram.rs`):** Budget-derived pinned pools for GDN snapshots, DFlash2 tap rings, spilled KV blocks, and preempted sequences, with tiered LRU eviction (`PeriodicGrid < MessageBoundary = RequestEnd < ForkPoint < Preempted`) that preserves slot-parked checkpoints.
- **L3 NVMe (`l3_nvme.rs`):** Content-addressed (`blake3`) `VGR3` manifests referencing immutable deduplicated KV blocks with pinned async write-behind flushing and clean shutdown drain. The async queue accounts for pending bytes, checks unprivileged filesystem space on Unix and pauses writes for 30 seconds after low space or I/O errors. Failed writes discard temporary files and newly created blocks. Unused periodic checkpoints can expire in RAM. The monitor, status and metrics expose write pressure and failures. Restores run asynchronously on a background reader thread (`cache.async_l3_restore = true`) while decoders keep stepping, skipping blocks already in L1/L2.

### Runtime, Scheduling & Speculative Decoding (`crates/vegart-runtime`, `crates/vegart-hip`)

- **Split HIP graphs & `StageLink`:** Captures each stage's full decode pass as a 32-node head graph plus tail graph launched back-to-back on the same stream, with a sticky device error mailbox. Stage 0↔1 transfers use a 4-slot pinned bounce ring overlapped with compute.
- **Prefill & `PP=2` interleaving:**
  - *Pipelined lane:* Runs micro-chunks (`mb = 1024`, balanced halves for `768–1535`), queuing Stage 0 of the next chunk before launching Stage 1 of the current one.
  - *Idle text checkpoint assembly:* Each Stage 1 snapshot is still copied from the device in stream order, before the next forward. Its host copy into the assembled checkpoint can overlap the next forward. The mailbox is checked first and the pinned bank is consumed before reuse. The last checkpoint and interleaved path retain synchronous collection.
  - *`PP=2` interleave (`pp2_interleave_enabled = true`):* Steps through the same micro-chunk cuts alongside active decoders, running 2 speculative decode turns between micro-chunks while keeping prefill numerics identical to idle runs.
  - *Coalesced burst prefill (`coalesce_prefill_enabled = true`):* Sub-64-token prompts share sweeps up to 63 tokens; when idle, complete text prompts of 64–512 tokens coalesce up to 1,024 tokens grouped by kernel signature with per-segment `rocBLAS` GEMMs and QSA scoring, preserving exact solo parity per prompt.
- **`SpecController`:** Drives DFlash2 solo `pw=2` (`w = 7`, `split_a = 3`, `split_b = 4`, Stage 1(B) pre-staging, hoisted Stage 0 backup) and multi-slot ragged-width `BatchPiped` drafting (`batch_draft_tokens_per_slot = 5`), with per-sequence acceptance EMA backoff, ReplaySSM device GDN rollback before token emission, and verified `llguidance` `compute_ff_tokens()` jump-forward.

### HTTP Server (`crates/vegart-server`)

- `axum`/`tokio` OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) SSE APIs, `/health`, `/props`, `/slots`, `/v1/status`, `/v1/status/history` (1-hour 1 s ring buffer charted at `/`), and Prometheus `/metrics`.
- HuggingFace `tokenizers`, `minijinja` Jinja2 chat templates emitting message-boundary offsets, incremental Qwen XML `<tool_call>` argument streaming across all three APIs, `llguidance` grammar masking, elastic BF16 vision, and demand-driven Linux sysfs DPM hold (`auto` ↔ `high`).

## `gfx906` Kernel Notes (`kernels/`)

- Compiled with `-ffp-contract=off` for `gfx906:sramecc+:xnack-` and audited to `0 B` scratch spill (`kernels/scripts/audit_zero_spill.py`).
- **Decode:** Fused dense `mmvq` (GDN `qkv+z`, QSA `q+k+v`, shared-expert gate/up + SwiGLU→`Q8_1`, down + combine), Mode 12 routed-MoE decode up to 32 rows, 4-column-per-lane GDN recurrence, DPP router top-k, 8-lane `xsum` DFlash2, and fused GPU sampling (`sample.cu`, FP64 `ln_z`, packed grammar bitmasks, q-coupled lossless `T > 0` verification, `8 B/row` D2H commit).
- **Prefill:** Wave64 `v_dot4` dense MMQ reading live `Q4_K`/`IQ4_XS`/`Q5_K`/planar `Q6_K`/SoA `Q8_0` weights in place, audited tuned `rocBLAS` solutions (`data/gfx906-rocblas-tuned.txt`) including split-4 HC down (`N <= 640`), `i8rw`/`i8rw_lds` MoE prefill on an expert-clustered schedule, scalar-Q + K-prefetch QSA prefill (`qsa_attn_prefill12_v3`) with strictly causal `idx_pooled`, and barrier-free 8×8 LDS-tiled GDN recurrence.
