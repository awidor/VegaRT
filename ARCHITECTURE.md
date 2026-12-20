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

[Dense Q8 projections](OPTIMIZATIONS.md#dense-q8-after-cache-recency)
pack each shared input once, using a scale per 32 values. Large inputs
use four values per lane. During prefill the grid can traverse a stripe
of output blocks across successive token tiles before advancing to the
next stripe. This retains the original weight layout, block scaling and
reduction order. Short verification windows use width-specific Wave64
partitions. The single-token matvec, MXFP4 experts, BF16 projections
and vocabulary head retain separate paths. The optional
[Q8 diagnostic build](README.md#dense-q8-trials) synchronizes at stage
boundaries and requires direct launches.

[Routed MXFP4 projections](OPTIMIZATIONS.md#routed-mxfp4-projections)
process ten ranks per token. Below 16 rows they use separate jobs.
Larger batches use pairs, with optional groups of four at 64–127 rows
and eight at 128 when `nemo_prefill_quads` is enabled. Both projections
use the same groups. At three or more rows each lane packs four
activations for the down projection, exchanging bytes with its neighbor
to match low and high nibbles. A separate [trace](README.md#routed-mxfp4-trials)
attributes time to packing and multiplication in each direction.

Optional [local tiles](OPTIMIZATIONS.md#activations-in-local-memory) keep
the packed activations of a workgroup in LDS while it walks several output
rows. `nemo_local_tiles` enables them for large Q8 projections and for routed
experts from 96 rows. Arithmetic and reduction order do not change.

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

The [tiled image path](README.md#nano-vision-trials) loads four
adjacent FP32 inputs and four BF16 weights at a time into padded
LDS. Matrix width and row count select a 64 × 64, 128 × 64 or
64 × 128 output tile. The patch grid is even in both dimensions.
At 64 patches and above, a layout kernel copies K and V into two
planes in the unused FFN workspace. A Wave64 workgroup processes
16 queries, or 24 from 2,048 patches. Eight lanes cooperate on each
query. A separate accumulator per query preserves the online
softmax order. Below 64 patches the original attention runs.
The standard non-tiled path remains available. The frame dimensions,
projection outputs and three-layer cancellation checks are unchanged.

[Optional short-arrival handling](README.md#short-arrivals-and-resource-trials)
checks the first 64 pending actor commands without blocking the GPU
submission thread. A queued, uncancelled short text submission can
end a solo text slice of more than 256 tokens at a device batch
boundary with at least 128 tokens remaining. Stage 1 drains before
return. The executor releases the unconsumed L1 suffix, refreshes the
page table and commits just the computed tokens and their snapshots.
Final logits wait for the real end of the prompt. The command stays in
the queue for ordinary admission. During idle SRPF, a batch of complete
prompts up to the configured per-member limit (default 64) can return before
joining a neighbour longer than both 128 tokens and that limit. The skipped
neighbour ages as usual. The switch leaves ongoing decode budgets unchanged.
Optional cached-arrival estimation copies up to four text prompts (32,768
tokens combined), releases the queue lock and probes the radix tree without
updating recency. It excludes the last token as admission must replay it.
A miss, an over-budget prompt or an L3-only checkpoint can still wait for
the normal scheduling boundary.

The optional compact Nano path gathers a solo final row in ascending
allowed-ID order. A device scan checks every logit for NaN and infinity,
including excluded entries. A status word and the selected FP32 values
reuse the stage 1 draw buffers. The host validates the requested width and
uses the same FP64 normalizer and lowest-ID tie rule on that subset.
Coalesced prefill output rows, combined prefill/decode sweeps and unmasked
probability reads retain dense logits.

In pure decode sweeps the backend preserves the row order even when only
some sequence windows qualify for greedy GPU sampling. The reduction can
return unused IDs for dense neighbours. The backend downloads their original
logits and returns the selected IDs only for eligible windows. Grammar masks
are packed at the original row offsets. Stochastic windows keep their
existing device sampler and CPU fallback.

In Nano batch mode 2, both disjoint slot groups reserve their windows
before dispatch. Once group A's link has reached stage 1, stage 0 can launch
group B. Group A's sampling and host transfers finish before the shared
stage 1 metadata and logits are reused. The executor validates the entire
result set before committing either group.

The optional Nano MTP cost controller learns uniform draft depths for a stable
decode group. Each observation spans proposal preparation, target verification,
state commit or rollback, and publication of the actual committed tokens.
Separate estimates for the four depths use elapsed time divided by the
number of committed outputs. Changes to group membership or competing work
start a new comparison. Grammar jumps, capacity limits and the configured
decoder-count pause retain their existing handling. Short probes keep the
cost model responsive to changes in acceptance. In the first eight output
tokens, retain the established per-request policy while any member of a
small decode group is still starting. Uniform completed startup windows
seed the new estimates. When all requests retain high acceptance and the
maximum depth has a measured advantage of at least 10% over direct
decode, the usual 16-window probe interval extends to 64 and extra energy
probes are skipped. Losing that advantage interrupts the protected hold.
The first-decode counters distinguish time waiting after the initial
prefill token from actual decode and finalization work. The separate
optional first-decode scheduler can run a single decode turn immediately
after standalone prefill when no prior decoder was active and a group of
one to three text requests has just emitted its first token. It retains
normal scheduling for waiting sequences, image work, grammar and cancelled
requests. The existing L3-ready policy is unchanged.

The independent stable-group time option reuses the cost controller with
sorted sequence IDs for a whole pair or triple. It waits for eight completed
eligible windows and the configured startup period. A change of participants,
depth cap or competing-work flag requalifies the group on the per-request path.
The per-width `policy_windows` counter identifies where time selection ran.

Optional energy feedback uses a background board-power sampler on hosts
with exactly two compatible MI50 sensors. It runs only in eligible decode
work. At least three samples and 100 ms of matching-depth work are pooled
before an energy estimate is used. A vision encoding epoch and queued image
work exclude overlapping encoder power. Prefill overlap, stale measurements
and heterogeneous windows also exclude energy feedback. A lower-energy depth
can win when its time cost is within 5% of the fastest observed depth. The
runtime does not assign shared board energy to individual slots.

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
required. When buffering is enabled, `pipeline.nemo_async_link_min_rows`
selects the buffered path by the current device batch size. The default
of one buffers every transfer. Direct transfers retain the ordinary
stage streams and their fences. Compare `backend.nemo_buffered_transfers`
with `backend.stage_link_transfers`. The two additional host buffers
occupy 12 MiB even when the row threshold excludes most batches.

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

#### L3 recovery and measurement

`cache.l3_io_threads` sets the workers for reading and for writing one
checkpoint. A restore reads the manifest straight into its final buffers and
checks its digest while the blocks are read. Nothing is returned unless the
manifest and every block match their digests. Writers sync several block files
at once. The manifest is still published only after all blocks are synced.
See the [measurements](OPTIMIZATIONS.md#parallel-l3-reads-and-writes).

An accepted L1, parked-slot or L2 restore refreshes the matching L3 entry.
The hit stays in its original tier. Disk reads earn credit only after
successful restore. A completed background read may still be cancelled.
The counter `cache.l3_nvme.recency.memory_touches` counts exact indexed
memory matches. Pending RAM restores have their own subset counter
`pending_ram_hits` within L3 hits.

The [order snapshot](crates/vegart-cache/src/l3_nvme/recency.rs) is private
cache metadata. After changes, the flusher writes at most once per minute
during normal polling, with one job outstanding, plus a final flush on
shutdown. It syncs `recency.pending`, renames it to `recency.v1` and syncs
the directory on Unix. The versioned file holds a BLAKE3 checksum and the
most recent 65,536 keys with manifest modification times. Size is 40 bytes
plus 40 bytes per record, outside the payload budget. Allow space for both
files. Avoid sharing the directory between processes.

On startup the VGR3 scan determines which entries exist. Matching records
recover their relative order before budget eviction. Other entries use
modification time with a deterministic key tie-breaker. Older unknown files
go first, files as new as the latest recorded write go last. Timestamps
approximate publication order and can be coarse or affected by clock changes.
A crash can lose touches since the last durable snapshot, including queue
delay. Invalid or absent metadata never invalidates VGR3 data. Watch
`recovered`, `fallback`, `invalid_snapshots`, `failures` and `bytes_written`
under `cache.l3_nvme.recency`. Older readers ignore the sidecar.

**Short checkpoints.** The default `cache.l3_short_min_us_per_mib = 0`
keeps the normal write policy. A positive threshold applies to new request
ends and periodic points of at most 256 tokens. Set
`cache.l3_short_max_tokens` (1–256) to narrow that range. Leaving it
unset preserves the previous 256-token limit. A limit of 63 excludes
every prefix long enough to gain a full 64-token block over RAM in
asynchronous L3 restore. Fork points and message boundaries keep their
existing priority. Estimate gross prefill microseconds
from prefix length times cumulative validated standalone batch time per
token, divided by GDN and tap MiB. Before any timing sample, keep normal
admission. Below threshold the checkpoint remains in RAM until a successful
restore triggers a best-effort write. An eviction before reuse loses that
opportunity. No existing entry is purged. Sampling excludes mixed and
interleaved lanes. Short prompts may have different throughput and KV
deduplication varies. Check `cache.l3_short` for deferred state bytes,
second uses, promotion enqueues, errors and host time. Deferred bytes can
include checkpoints normally written only at eviction. Compare actual
`cache.l3_nvme.published_bytes` (manifest plus new block bytes) separately.

**Queued text before a read.** With `scheduler.nemo_yield_l3_arrival`,
the bounded short-arrival scan can also consult published L3 keys
after releasing the command lock. The actor is the only consumer.
A slice-local bitset records requests already checked in the published
index. Their RAM prefix and queue position stay fixed while the actor
executes that slice. Later device boundaries skip the token copy, prefix
construction and RAM lookup for those requests. They still consume their
place in the four-prompt and 32,768-token search budgets. For input length N and usable RAM prefix R, probe indexed
lengths from max(N minus the short limit, R plus the configured
minimum gain) through N minus one. The gain floor is one block.
An incremental hash includes the model, layout and KV format.
The probe does no I/O, mutates no recency or hit counters and
excludes pending writes. The actor must still admit the request
and validate the restored data. An eviction, cancellation or failed
validation may make the interruption unnecessary. The existing
read-ready path can yield again on completion. No command is removed
from the queue or assigned a slot in the probe.
`cache.async_l3_arrival_prefill_yields` counts actual early returns
separately from read-ready returns.

**Additional message boundary.** With the normal sparse message-boundary
policy, `cache.penultimate_message_boundary_min_tokens` optionally retains
the penultimate eligible message boundary when the new suffix meets the
specified length. The default is unset. The existing page alignment,
fork-point priority, minimum boundary spacing, redundant request-end
suppression and periodic-grid spacing still apply. The broader interior
message-boundary option retains its existing semantics. Measure actual
reuse and saved prefill against the extra checkpoint and write traffic.
The separate opt-in `cache.penultimate_boundary_persist_on_reuse` promotes
only the additional boundary after a successful RAM restore. Earlier
evictions skip its write. `cache.l3_boundary` counts these captures,
successful second uses, promotion work, errors and evictions independently
from short-prefix deferral. No VGR3 layout change is needed.

**Request-scoped prefix reuse.** When the global threshold is unset,
`scheduler.hinted_boundary_min_tokens` sets an optional minimum for a
single related read. Only a direct loopback Nano Chat Completions call
with the boolean `chat_template_kwargs.shared_prefix`, two trailing user
messages, no thinking, tools or schema, and compact-eligible one-token
label sampling can signal reuse. No forwarded address or client-supplied
offset participates. Both the page-aligned penultimate boundary and the
uncached suffix must reach the minimum. The scheduler copies the policy
for that sequence at normal admission and after asynchronous L3 restore.
The hint changes neither tokenization nor the cache key. The same
optional promotion on RAM reuse applies to this additional boundary.

**Asynchronous restore costs.** The default minimum improvement over
the RAM match is 64 tokens. `cache.async_l3_min_gain_tokens` sets a
higher minimum for experiments, with a one-block floor. The optional
`cache.async_l3_recheck_gain = true` checks the current RAM match again
before transferring a verified background result. If another request
has already supplied the entire candidate prefix in RAM, admission falls
through to the regular RAM or cold path and releases the read's holds.
A positive remaining gain retains the verified disk result. The
`cache.async_l3_redundant_reads` counter is a subset of restore fallbacks.

`cache.l3_restore_timing` under `/v1/status` contains cumulative timing
and logical byte totals for successful asynchronous restores. Compare
deltas over a measured interval and divide by the restore count where
appropriate. `restored_tokens` is the full prefix, while `gain_tokens`
counts the additional tokens over the RAM match at submission and
`gain_at_admission_tokens` measures the gain before slot admission.

- `engine_queue_us` runs from engine-command submission until sequence
  creation by the actor; it includes waiting behind a preceding GPU batch.
  `request_queue_us` runs from sequence creation to background read
  submission. `reader_queue_us` includes waiting for the reader and
  pending writes it depends on.
- `file_io_us` measures filesystem calls, including reads served by the
  operating system page cache. `reader_validate_decode_us` measures
  digest verification and payload parsing/copying. Other worker
  preparation is in `reader_other_us`.
- `ready_poll_us` measures the delay until the engine polls the reader;
  `ready_admission_us` measures the remaining delay until slot admission.
  Both can include scheduler activity and GPU synchronization. Their
  sum corresponds to `ready_wait_us` subject to rounding.
- Shape validation, capacity reservation, KV preparation and KV, GDN and
  tap transfer calls are measured separately. Backend calls can include
  synchronization; these timings are wall time, not device event times.
  The finalization time includes accepting the checkpoint into radix.
- `resumed_prefill_complete_us` measures from slot activation until
  completion of its first resumed prefill batch. The resumed count may
  lag the restore count if requests are still running or are cancelled.
- `cache.l3_nvme.reader_*` counters include all processed async read
  work, including failed, cancelled and discarded reads. Logical file bytes
  do not measure physical storage traffic. Compare OS block I/O counters
  separately.

**Ready-read admission at device boundaries.** The optional
`scheduler.nemo_yield_l3_ready` control enables a read-only readiness
signal per background restore. The reader publishes it after placing
the successfully verified result in the actor's completion queue.
Before a solo Nano text prefill, the executor snapshots the pending
short text suffixes with a free slot available and no active or
waiting image sequence. The device batch callback checks their
signals, cancellation flags and the live image-work lease. The default
vision mode preserves normal overlap. Mode 5 adds a bounded opt-in for
one queued image command with one or six verified short L3 restores,
or one running encoder with six. Each restore has a one-token output
budget, at most eight new tokens and up to four additional KV blocks,
and the long prefill is in its first 2,048-token chunk. The actor retains
the original dispatch boundary and uses normal SRPF eligibility, with
one bounded joined sweep for the running encoder. The continuation
releases the boundary on completion, cancellation, lack of progress or
at most four extra steps. An early return drains both stages using the
existing partial-prefill path. The actor polls L3 and performs normal
admission and state transfers. A collected result cannot trigger another
yield if capacity delays admission. Failed reads use the existing fallback.
The native encoder-start counter is exposed through the live status overlay.

Concurrent request timings overlap and should not be added as host or
GPU utilization. Report independent resource counters and use repeated
isolated trials for causal comparisons.

**Budget comparison.** Set `cache.l3_shadow_budgets = true` to enable
[metadata replay](crates/vegart-cache/src/l3_nvme/shadow.rs). Defaults to
false. Read `cache.l3_shadows` under `/v1/status`. Each simulated LRU
starts from the recovered live inventory and processes successful publishes,
exact memory reuse and accepted disk restores. No payloads are copied.
Each model holds at most 4,096 entries and 65,536 block references.
Discard a comparison if any model reports `truncated`. The last 4,096
evictions per model identify reuse and rewrites. Older history can expire
(`ghost_drops`). Only aggregates leave the cache. Restart resets counters.

- Compare `initial_evictions` separately from subsequent `evictions`.
  Distinguish `disk_reuse_after_eviction` from `memory_reuse_after_eviction`
  and `rewrites_after_eviction`. Only actual successful disk restores enter
  the simulated disk hit/miss counts.
- `prefill_tokens_vs_radix` sums each retained disk hit's extra tokens over
  the in-memory match. Multiply by `sampled_prefill_us / sampled_prefill_tokens`
  from `cache.l3_short` when samples exist. Subtract `observed_restore_us`
  to estimate net time. The latter includes scheduling and transfer from
  submission through restore. Overlap, shorter disk alternatives and changed
  future admissions limit interpretation. This does not predict client latency.
- `write_bytes` models new manifests and newly referenced blocks after seeding.
  `deduplicated_bytes` is current sharing. `metadata_bytes_estimate` includes
  container capacities and tree pairs, excluding shared block lists and
  allocator overhead. Compare with measured process memory. Replay omits
  live read pins, pending jobs, physical write amplification and unobserved
  demand for entries already absent from the source cache. Use a source at
  least as large as the largest budget being evaluated.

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
