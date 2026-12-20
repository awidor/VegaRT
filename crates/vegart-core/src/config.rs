use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::vram_budget::{GIB, MIB};

/// Top-level VegaRT runtime configuration (`vegart.toml` or CLI flags).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub model: ModelPathsConfig,
    pub pipeline: PipelineConfig,
    pub cache: CacheConfig,
    pub scheduler: SchedulerConfig,
    pub speculative: SpeculativeConfig,
    pub server: ServerConfig,
    pub power: PowerConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelPathsConfig {
    /// Logical model ID exposed in `/v1/models` and used in L3 NVMe cache keys.
    pub model_id: String,
    /// Optional additional model ID aliases listed in `/v1/models`.
    pub model_aliases: Vec<String>,
    /// Native NemoChonk pack, including its MTP head and vision tower.
    pub nemo_path: Option<PathBuf>,
    /// Path to main model `.gguf` file.
    pub gguf_path: Option<PathBuf>,
    /// Path to RAM-mapped PLE binary table.
    pub ple_path: Option<PathBuf>,
    /// Path to DFlash2 drafter `.pack` file.
    pub dflash2_path: Option<PathBuf>,
    /// Path to optional indexed draft vocabulary binary (`draft_vocab.bin`, packed LE `i32` IDs).
    pub draft_vocab_path: Option<PathBuf>,
    /// Path to elastic BF16 vision projector file.
    pub vision_path: Option<PathBuf>,
    /// Path to HuggingFace `tokenizer.json`.
    pub tokenizer_path: Option<PathBuf>,
    /// Path to Jinja2 chat template file (`.jinja`).
    pub chat_template_path: Option<PathBuf>,
}

/// I/O mode for the multi-GB Per-Layer Embedding (PLE) shard 2 (`per_layer_token_embd.weight`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PleIoMode {
    /// Pre-fault the entire PLE shard into host RAM at startup (`MADV_WILLNEED` + parallel touch
    /// + best-effort `mlock`) so decode suffers zero NVMe page faults (~0.05 ms/step vs 11-25 ms).
    #[default]
    Ram,
    /// Demand-paged read-only `mmap` with per-batch `MADV_WILLNEED` hints (lower RAM footprint).
    Mmap,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineConfig {
    /// Fixed PP=2 split layer (`0..layer_split` on GPU 0, `layer_split..n_layers` on GPU 1).
    pub layer_split: u16,
    /// Maximum concurrent active sequences (`4..=16`).
    pub max_active_slots: u16,
    /// Enable elastic BF16 vision loading on GPU 0 (`~1,000 MiB` headroom).
    pub elastic_vision: bool,
    /// Idle timeout (seconds) before unloading the elastic vision projector from GPU 0.
    pub vision_idle_unload_secs: u64,
    /// Minimum merged vision tokens per image (`8` default).
    pub vision_min_tokens: u32,
    /// Maximum merged vision tokens per image (`1024` default, matching production serving).
    pub vision_max_tokens: u32,
    /// Whether to allocate FP16 dense prefill weight cache (`W16`); false uses direct INT8 prefill.
    pub enable_w16_dense_cache: bool,
    /// Enable monolithic per-stage HIP graph capture (`T=1..=max_verify_window`).
    pub enable_hip_graphs: bool,
    /// Reuse expert weights for four ranks at 64–127 rows and eight at 128 rows.
    pub nemo_prefill_quads: bool,
    /// Keep packed activations in LDS for large prefill projections. Routed
    /// experts also need `nemo_prefill_quads`.
    pub nemo_local_tiles: bool,
    /// One-wave Q8 rows and four-row vocabulary head tiles in decode. Bit-identical.
    pub nemo_decode_tiles: bool,
    /// Pack the output of mixing RMS norms for the next projection up to 16 rows. Bit-identical.
    pub nemo_fused_pack: bool,
    /// Double-buffered Pixtral layers and 64x64 dense tiles.
    pub nemo_tiled_vision: bool,
    /// Keep a pinned host copy of the vision weights while the encoder is
    /// loaded. A background copy after the first image lets later images
    /// skip the per-layer CPU copy.
    pub nemo_resident_vision: bool,
    /// Capture single-sequence Nano target graphs after warmup, including sparse attention.
    pub nemo_decode_graphs: bool,
    /// Collect HIP event intervals for Nano diagnostics.
    pub nemo_timings: bool,
    /// Run Pixtral on an independent worker and compute stream.
    pub nemo_parallel_vision: bool,
    /// Number of CUs in the Pixtral stream mask. Zero uses the default stream allocation.
    pub nemo_vision_cus: u32,
    /// Use two pinned host slots with event-ordered SDMA streams.
    pub nemo_async_link: bool,
    /// Use the regular transfer below this row count, even when buffering is enabled.
    pub nemo_async_link_min_rows: usize,
    /// Upload Nano row and page tables through two pinned buffers in stream order.
    pub nemo_async_meta: bool,
    /// PLE shard 2 I/O strategy (`ram` default for zero NVMe page faults; `mmap` for low-RAM hosts).
    pub ple_io: PleIoMode,
    /// Keep the main GGUF's pages in the OS page cache after the GPU upload instead of evicting
    /// them, so a restart reads the weights from RAM instead of disk (about 75 s per stage on a
    /// slow virtual disk). These pages are cold after startup, so the kernel reclaims them before
    /// the hot PLE rows when RAM runs short; `false` evicts them eagerly as before.
    pub retain_weight_page_cache: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    /// Fixed L1 VRAM block count. `None` sizes L1 automatically at startup: `2,048` blocks, grown
    /// up to `l1_auto_max_blocks` while every GPU keeps `l1_auto_min_free_vram_mib` free after all
    /// startup allocations (plus the elastic vision reserve on GPU 0).
    pub l1_blocks_override: Option<u32>,
    /// Upper bound for automatic L1 sizing (`4,096` blocks = `262,144` tokens = the RoPE table).
    pub l1_auto_max_blocks: u32,
    /// VRAM each GPU must keep free after automatic L1 sizing (HIP graphs, lazy buffers, rocBLAS).
    pub l1_auto_min_free_vram_mib: u64,
    /// L2 pinned host-RAM HiCache budget in bytes (`48..=64 GiB` in production).
    pub l2_ram_budget_bytes: u64,
    /// L2 GDN snapshot count override (if `None`, derived from `l2_ram_budget_bytes`).
    pub l2_gdn_slots_override: Option<u32>,
    /// L2 KV spill block count override (if `None`, derived from `l2_ram_budget_bytes`).
    pub l2_kv_blocks_override: Option<u32>,
    /// Optional L3 NVMe persistence directory (`None` disables L3 NVMe persistence).
    pub l3_nvme_dir: Option<PathBuf>,
    /// L3 NVMe disk budget in bytes (`200..=500 GiB` in production).
    pub l3_nvme_budget_bytes: u64,
    /// Compare fixed L3 budgets using bounded metadata only.
    pub l3_shadow_budgets: bool,
    /// Defer low-value short checkpoints until reuse. Zero preserves eager persistence.
    pub l3_short_min_us_per_mib: u64,
    /// Optional upper bound for cost-based deferral. None preserves the 256-token limit.
    pub l3_short_max_tokens: Option<usize>,
    /// Workers for each of reading and writing one L3 checkpoint (1..=8).
    pub l3_io_threads: usize,
    /// Periodic dense GDN checkpoint grid interval in tokens (`1024` or `2048`).
    pub periodic_checkpoint_interval: usize,
    /// Minimum spacing in tokens between non-fork checkpoints to avoid redundant captures.
    pub min_checkpoint_spacing: usize,
    /// Minimum new tokens past `restored_len` required before emitting a mid-prefill
    /// `MessageBoundary` checkpoint (avoids splitting tiny prompts / cached follow-up suffixes).
    pub min_message_boundary_tokens: usize,
    /// Checkpoint every message boundary of a prompt, not just the last one (the next turn's resume
    /// point) plus a cold prompt's first one (the shared system / tool block). Off by default: each
    /// interior boundary costs a prefill micro-chunk split and a 113 MiB GDN D2H copy, and agentic
    /// turns never resume from one.
    pub interior_message_boundaries: bool,
    /// Optional minimum new suffix length for one additional eligible message
    /// boundary immediately before the final resume boundary.
    pub penultimate_message_boundary_min_tokens: Option<usize>,
    /// Persist the additional boundary only after successful RAM reuse.
    pub penultimate_boundary_persist_on_reuse: bool,
    /// Number of prefix hits before a shared prefix automatically pins a fork-point snapshot.
    pub fork_point_min_hits: u32,
    /// Zero-VRAM idle-slot GDN parking: a finished sequence whose cached generation tip was
    /// snapshotted from its slot leaves that slot parked, and a follow-up turn resuming exactly
    /// that checkpoint re-admits the slot without the `~113 MiB` GDN + tail H2D upload.
    pub park_idle_slots: bool,
    /// Free L1 blocks kept in reserve (capped at 1/16 of L1). Once the radix cache fills L1,
    /// every on-demand eviction also frees this reserve and drained points top it up, so decode
    /// block crossings and speculative reservations never spill (a spill syncs the pipeline).
    /// `0` restores the evict-exactly-on-demand behaviour.
    pub l1_free_reserve_blocks: u32,
    /// Restore L3 prefixes on a background reader thread while the request waits in a
    /// `Restoring` phase (decoders keep running). `false` restores synchronously on admission.
    pub async_l3_restore: bool,
    /// Minimum additional tokens over the in-memory match for an asynchronous L3 restore.
    /// Values below a full KV block are raised to one block.
    pub async_l3_min_gain_tokens: usize,
    /// Skip a finished L3 read when RAM now covers the entire candidate prefix.
    pub async_l3_recheck_gain: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SchedulerConfig {
    /// Total token budget per step while decode slots are active (`C = 512` default for Sarathi
    /// mixed batching: decode verify windows reserve first, fair-share prefill fills the remainder).
    /// Coalesced prefill token budget while decode slots are active (`256` = 2x128 dense micro-chunks).
    pub prefill_chunk_budget_decoding: usize,
    /// Number of consecutive decode steps executed after each prefill chunk when both prefillers
    /// and decoders are active (`>= 1`; default `2` to keep decoders responsive without hurting TTFT).
    pub decode_steps_per_prefill_chunk: usize,
    /// Coalesced prefill token budget when no decode slots are active (`C = 2048`).
    pub prefill_chunk_budget_idle: usize,
    /// Hard backend token cap per single forward sweep (`decode + prefill <= max_batch_tokens`).
    pub max_batch_tokens: usize,
    /// Enable Sarathi-style piggybacked mixed batching (packing active decode verify windows +
    /// prefill slices into ONE MoE sweep during mixed load). Defaults to `false` so the known-good
    /// baseline stays selectable until live hardware parity passes.
    pub mixed_batch_enabled: bool,
    /// Enable fair-share / shortest-remaining-prefill-first (SRPF) prefill slicing independently
    /// of `mixed_batch_enabled`. When `false`, coalesced prefill uses FIFO greedy filling.
    pub srpf_prefill_enabled: bool,
    /// During separate prefill/decode, return a short, complete SRPF batch
    /// before appending a partial long prompt. Skipped prompts age normally.
    pub short_prefill_first: bool,
    /// Let a queued short request interrupt a solo Nano text prefill between device batches.
    pub nemo_yield_prefill: bool,
    /// Maximum remaining tokens per short idle prefill (64..=256).
    pub nemo_yield_tokens: usize,
    /// Also consider bounded text prompts with a short in-memory suffix.
    pub nemo_yield_cached: bool,
    /// Yield to a verified short L3 suffix during exclusive text work.
    pub nemo_yield_l3_ready: bool,
    /// Yield to admit queued text with a matching published L3 prefix and short suffix.
    pub nemo_yield_l3_arrival: bool,
    /// Allow short L3 restores during parallel vision (0: disabled, 1: running encoder,
    /// 2: also preserve queued-image dispatch, 3: preserve the boundary and try a small joint sweep,
    /// 4: keep queued dispatch and only interrupt an active encoder at a planned checkpoint,
    /// 5: restrict to verified small one-token restores at the measured solo-chunk boundary).
    pub nemo_yield_l3_vision_mode: u8,
    /// Allow one first decode after a text-only prefill when no decoder was active before it.
    pub nemo_first_decode_immediate: bool,
    /// Transfer only allowlisted logits on eligible single-token Nano requests.
    pub nemo_compact_labels: bool,
    /// Opt in to a penultimate checkpoint only for explicitly related label reads.
    /// Both the aligned shared prefix and remaining prompt must reach this length.
    pub hinted_boundary_min_tokens: Option<usize>,
    /// Minimum prefill tokens guaranteed in a mixed sweep when `decode_tokens >= budget` (subject
    /// to `max_batch_tokens`) so prefilling requests never starve under heavy decode concurrency.
    pub min_mixed_prefill_tokens: usize,
    /// Enable zero-loss L2-RAM preemption when L1 KV capacity is exhausted under concurrency.
    pub l2_preemption_enabled: bool,
    /// Optional latency-SLO ceiling (milliseconds) for mixed steps; when exceeded, dynamically
    /// reduces the effective mixed prefill chunk budget toward `min_mixed_prefill_tokens`.
    pub slo_target_mixed_step_ms: Option<u64>,
    /// Enable verified `llguidance` `compute_ff_tokens()` jump-forward in greedy structured mode.
    pub enable_grammar_jump_forward: bool,
    /// Cache completed non-thinking generation tips in the radix tree at the settled KV cursor.
    pub cache_generation_tips: bool,
    /// Maximum number of waiting prompts coalesced into a single prefill sweep.
    pub max_coalesced_prompts: usize,
    /// Anti-starvation age boost (virtual prefix-match tokens granted per waiting step).
    pub lpm_aging_tokens_per_step: usize,
    /// Maximum queued waiting requests before returning 503 capacity error.
    pub max_waiting_requests: usize,
    /// PP=2 gap-filling interleave: while decoders are active, prefill a single long prompt with
    /// the idle chunk plan (`prefill_chunk_budget_idle`, same micro-chunk cuts) and run
    /// `interleave_decode_steps_per_chunk` split-stage decode turns between consecutive pipelined
    /// micro-chunks instead of shrinking prefill to `prefill_chunk_budget_decoding`. Needs backend
    /// support; ignored otherwise.
    pub pp2_interleave_enabled: bool,
    /// Decode turns run between two consecutive interleaved prefill micro-chunks (`>= 1`). The
    /// first turn's Stage 0 queues right behind `S0[k]` and its Stage 1 behind `S1[k - 1]`; later
    /// turns run back to back before `S0[k + 1]` is queued behind the last one.
    pub interleave_decode_steps_per_chunk: usize,
    /// M16 Lever 3B: while no decoder is active, waiting text-only prompts of
    /// `64..=coalesce_max_member_tokens` remaining tokens share coalesced prefill sweeps (up to
    /// `coalesce_max_batch_tokens` per batch). Each member keeps its solo micro-chunk cuts and
    /// every batch-size dependent kernel choice of its solo sweep, so its logits are bitwise those
    /// of prefilling it alone. Needs backend support (`StageBackend::coalesced_prefill_limits`).
    pub coalesce_prefill_enabled: bool,
    /// Longest remaining prompt (tokens) that joins a coalesced prefill batch; longer ones run solo.
    pub coalesce_max_member_tokens: usize,
    /// Token cap of one coalesced prefill batch (sum of its members' remaining tokens; also capped
    /// by `max_batch_tokens`).
    pub coalesce_max_batch_tokens: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeculativeConfig {
    /// Select unconstrained greedy Nano decode rows on Stage 1. Independent of MTP.
    pub nemo_gpu_greedy: bool,
    /// Also upload verified per-token grammar masks for greedy Nano decode.
    pub nemo_gpu_grammar: bool,
    /// Use a single target-only decode batch at or above this many simultaneous
    /// Nano decoders. Zero keeps fixed-depth MTP.
    pub nemo_target_only_at: usize,
    /// Split target-only decode batches into two halves that overlap across
    /// the two stages within one step.
    pub nemo_target_only_pipeline: bool,
    /// Overlap two disjoint Nano MTP decode groups across steps: Stage 0 of one
    /// group runs while the other group verifies and drafts on Stage 1.
    pub nemo_cross_step_pipeline: bool,
    /// Per-request MTP cost and acceptance feedback on the native Nano path.
    pub nemo_adaptive_mtp: bool,
    /// Learn the cost of each draft depth after actual group commit and rollback.
    pub nemo_mtp_cost_feedback: bool,
    /// Use commit-inclusive time only after the same two or three requests settle.
    pub nemo_mtp_stable_group_time: bool,
    /// Also compare pooled board-energy samples when the dual-MI50 meter is available.
    pub nemo_mtp_energy_feedback: bool,
    /// Keep the established per-request policy while any decoder is at its initial output tokens.
    pub nemo_mtp_cost_startup_tokens: usize,
    /// Re-probe less frequently while maximum depth has high acceptance and clearly lower cost.
    pub nemo_mtp_high_acceptance_probe_period: usize,
    /// Native Nano speculative groups: 0 serial, 1 combined, 2 PP overlap,
    /// 3 select combined or overlapping verification from width and acceptance.
    pub nemo_batch_mode: u8,
    /// Stage 1 top-k/min-p sampling using the sequence's own random stream.
    pub nemo_gpu_sampling: bool,
    /// Enable DFlash2 or native MTP speculative decoding.
    pub enabled: bool,
    /// Enable solo intra-request pipelined `pw=2` (`A/B` split-window + bonus-fork `B`).
    pub solo_pw2: bool,
    /// Reserved for a token-conditioned rank-2 fork-B in solo `pw=2`. Not implemented and ignored:
    /// half B always continues the top-1 draft path (accepted so existing configs still load).
    pub solo_rank2_fork_b: bool,
    /// Initial solo draft window length.
    pub solo_draft_tokens: usize,
    /// Minimum adaptive draft window length.
    pub min_draft_tokens: usize,
    /// Maximum adaptive draft window length (`T = 8..=12`).
    pub max_draft_tokens: usize,
    /// Batch verify window width per slot (`T = 8..=12` total tokens across carrier group).
    pub batch_draft_tokens_per_slot: usize,
    /// Enable per-sequence acceptance EMA backoff (auto-dials draft width to `0` when a sequence's
    /// acceptance falls below `backoff_ema_threshold`, probing every `backoff_probe_interval` steps).
    pub adaptive_spec_backoff: bool,
    /// Acceptance-rate EMA threshold below which speculative drafting backs off to `0`.
    pub backoff_ema_threshold: f64,
    /// Number of backed-off decode steps between speculative recovery probes.
    pub backoff_probe_interval: u8,
    /// Per-sequence adaptive solo `pw=2` window tiers (`[speculative.solo_window]`).
    pub solo_window: SoloWindowConfig,
    /// Collect speculative telemetry (`/v1/status` `spec.telemetry`): GPU stage timings from
    /// timing events and per-row Leviathan verify stats. Read-only side outputs: sampled tokens,
    /// uniforms and logprobs are bitwise identical with it on or off.
    pub telemetry: bool,
    /// DFlash2 proposal (`q`) temperature multiplier for every draft depth (`[0.25, 4.0]`). Lossless
    /// at any value: verification is exact Leviathan against the stored `q`, so only the
    /// acceptance rate changes. `VEGART_SPEC_TUNING_FILE` key `df2_temp_scale` overrides it live.
    pub df2_temp_scale: f32,
    /// Optional per-draft-depth multipliers on top of `df2_temp_scale` (entry `i` = draft depth
    /// `i`, at most 8, each `[0.25, 4.0]`; missing depths use `1.0`). Tuning-file key
    /// `df2_depth_temp_scales` (comma-separated).
    pub df2_depth_temp_scales: Vec<f32>,
    /// Draft-side `top_p` over the 16 DFlash2 candidates: `0` inherits the request `top_p`, a
    /// value in `(0, 1]` replaces it for the proposal only (`1.0` keeps all 16 candidates). The
    /// target distribution always keeps the request `top_p`. Tuning-file key `df2_draft_top_p`.
    pub df2_draft_top_p: f32,
}

impl SpeculativeConfig {
    /// Largest number of per-depth draft temperature multipliers (`VEGA_DF2_CAL_DEPTHS`).
    pub const DF2_CAL_DEPTHS: usize = 8;

    /// Either cost policy needs commit-inclusive measurements on the native backend.
    pub fn uses_nemo_mtp_costs(&self) -> bool {
        self.nemo_mtp_cost_feedback || self.nemo_mtp_stable_group_time
    }

    fn validate_draft_calibration(&self) -> Result<()> {
        let scale_ok = |x: f32| x.is_finite() && (0.25..=4.0).contains(&x);
        if !scale_ok(self.df2_temp_scale)
            || self.df2_depth_temp_scales.len() > Self::DF2_CAL_DEPTHS
            || !self.df2_depth_temp_scales.iter().all(|&x| scale_ok(x))
        {
            return Err(VegaError::InvalidConfig(format!(
                "speculative.df2_temp_scale and df2_depth_temp_scales (at most {} entries) must lie in [0.25, 4.0]",
                Self::DF2_CAL_DEPTHS
            )));
        }
        if !self.df2_draft_top_p.is_finite() || !(0.0..=1.0).contains(&self.df2_draft_top_p) {
            return Err(VegaError::InvalidConfig(
                "speculative.df2_draft_top_p must lie in [0, 1] (0 inherits the request top_p)"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Per-depth multipliers padded to [`Self::DF2_CAL_DEPTHS`] with `1.0`.
    pub fn df2_depth_temp_scales_padded(&self) -> [f32; Self::DF2_CAL_DEPTHS] {
        let mut out = [1.0f32; Self::DF2_CAL_DEPTHS];
        for (o, &s) in out.iter_mut().zip(&self.df2_depth_temp_scales) {
            *o = s;
        }
        out
    }
}

/// Per-sequence solo `pw=2` window tiers driven by the sequence's acceptance EMA.
///
/// Off by default: every sequence runs the wide tier (`w = 7`, `split_a = 3`). With
/// `adaptive = true`, greedy sequences still run wide; stochastic sequences start narrow, promote
/// to wide once the EMA reaches `promote_ema` (after `warmup_steps`) or after
/// `promote_full_accept_streak` consecutive fully accepted windows, and demote back once the EMA
/// falls below `demote_ema` (hysteresis: `demote_ema < promote_ema`).
///
/// Live Path (f) (`T = 1.0`, 20-27k context) measured fixed wide `98.2` vs adaptive `94.3` tok/s
/// (Large) and `86.4` vs `86.5` (Small): a T = 4 row costs only `~1.2 ms` more per stage than
/// T = 3, so wide wins above a per-draft acceptance of `~0.62`, while `promote_ema = 0.48` /
/// `demote_ema = 0.38` switch near `~0.76` (EMA of accepted / drafted per window).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoloWindowConfig {
    /// Enable adaptive tiers for stochastic sequences (default `false`: every sequence runs the
    /// wide tier).
    pub adaptive: bool,
    /// Narrow tier window length (stochastic start). Tier windows are clamped at runtime to
    /// `[min_draft_tokens, min(max_draft_tokens, 7)]`.
    pub narrow_window: usize,
    /// Narrow tier half-A draft count (`split_b = narrow_window - narrow_split_a`).
    pub narrow_split_a: usize,
    /// Wide tier window length (greedy, promoted stochastic).
    pub wide_window: usize,
    /// Wide tier half-A draft count (`split_b = wide_window - wide_split_a`).
    pub wide_split_a: usize,
    /// Promote narrow -> wide when the acceptance EMA reaches this value.
    pub promote_ema: f64,
    /// Demote wide -> narrow when the acceptance EMA falls below this value.
    pub demote_ema: f64,
    /// Promote after this many consecutive fully accepted narrow windows (`0` disables).
    pub promote_full_accept_streak: u32,
    /// Speculative steps a sequence records before EMA-driven tier changes (the per-sequence EMA
    /// starts from a `0.75` prior that would otherwise promote every sequence at once).
    pub warmup_steps: u32,
}

impl SoloWindowConfig {
    fn validate(&self) -> Result<()> {
        let tier_ok = |w: usize, a: usize| (2..=7).contains(&w) && a >= 1 && a < w;
        if !tier_ok(self.narrow_window, self.narrow_split_a)
            || !tier_ok(self.wide_window, self.wide_split_a)
            || self.narrow_window > self.wide_window
        {
            return Err(VegaError::InvalidConfig(
                "speculative.solo_window tiers need 2 <= window <= 7, 1 <= split_a < window, and narrow_window <= wide_window".to_string(),
            ));
        }
        let unit = |x: f64| x.is_finite() && (0.0..=1.0).contains(&x);
        if !unit(self.promote_ema) || !unit(self.demote_ema) || self.demote_ema >= self.promote_ema
        {
            return Err(VegaError::InvalidConfig(
                "speculative.solo_window needs 0 <= demote_ema < promote_ema <= 1".to_string(),
            ));
        }
        Ok(())
    }
}

impl Default for SoloWindowConfig {
    fn default() -> Self {
        Self {
            adaptive: false,
            narrow_window: 5,
            narrow_split_a: 2,
            wide_window: 7,
            wide_split_a: 3,
            promote_ema: 0.48,
            demote_ema: 0.38,
            promote_full_accept_streak: 2,
            warmup_steps: 6,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub api_key: Option<String>,
    pub enable_cors: bool,
    pub max_body_bytes: usize,
    /// Optional fixed peer-to-group mapping for loopback-only counters.
    pub client_groups: std::collections::BTreeMap<std::net::IpAddr, u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PowerConfig {
    /// Enable demand-driven ROCm DPM hold (`auto` <-> `high`).
    pub enable_dpm_hold: bool,
    /// Idle cooldown before releasing DPM `high` back to `auto` (`120 s` default).
    pub dpm_idle_cooldown_secs: u64,
}

impl Default for ModelPathsConfig {
    fn default() -> Self {
        Self {
            model_id: "qwen3.8-flash-next".to_string(),
            model_aliases: Vec::new(),
            nemo_path: None,
            gguf_path: None,
            ple_path: None,
            dflash2_path: None,
            draft_vocab_path: None,
            vision_path: None,
            tokenizer_path: None,
            chat_template_path: None,
        }
    }
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            layer_split: 25,
            max_active_slots: 8,
            elastic_vision: true,
            vision_idle_unload_secs: 300,
            vision_min_tokens: crate::vision::DEFAULT_VISION_MIN_TOKENS,
            vision_max_tokens: crate::vision::DEFAULT_VISION_MAX_TOKENS,
            enable_w16_dense_cache: false,
            enable_hip_graphs: true,
            nemo_prefill_quads: false,
            nemo_local_tiles: false,
            nemo_decode_tiles: false,
            nemo_fused_pack: false,
            nemo_tiled_vision: false,
            nemo_resident_vision: false,
            nemo_decode_graphs: false,
            nemo_timings: false,
            nemo_parallel_vision: false,
            nemo_vision_cus: 0,
            nemo_async_link: false,
            nemo_async_link_min_rows: 1,
            nemo_async_meta: false,
            ple_io: PleIoMode::Ram,
            retain_weight_page_cache: true,
        }
    }
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            l1_blocks_override: None,
            l1_auto_max_blocks: 4096,
            l1_auto_min_free_vram_mib: 500,
            l2_ram_budget_bytes: 56 * GIB,
            l2_gdn_slots_override: None,
            l2_kv_blocks_override: None,
            l3_nvme_dir: None,
            l3_nvme_budget_bytes: 300 * GIB,
            l3_shadow_budgets: false,
            l3_short_min_us_per_mib: 0,
            l3_short_max_tokens: None,
            l3_io_threads: 1,
            periodic_checkpoint_interval: 2048,
            min_checkpoint_spacing: 64,
            min_message_boundary_tokens: 24,
            interior_message_boundaries: false,
            penultimate_message_boundary_min_tokens: None,
            penultimate_boundary_persist_on_reuse: false,
            fork_point_min_hits: 2,
            park_idle_slots: true,
            l1_free_reserve_blocks: 64,
            async_l3_restore: true,
            async_l3_min_gain_tokens: 64,
            async_l3_recheck_gain: false,
        }
    }
}

impl CacheConfig {
    /// Derive `(l2_gdn_slots, l2_kv_blocks)` strictly from `l2_ram_budget_bytes` (honoring explicit
    /// overrides when configured) so host pinned RAM never exceeds the configured budget alongside
    /// `mlock`'d PLE (`42.9 GiB` on 128 GiB hosts).
    pub fn derived_l2_capacities(
        &self,
        gdn_plus_tap_bytes: usize,
        kv_block_bytes_both_stages: usize,
    ) -> (usize, usize) {
        let gdn_unit = gdn_plus_tap_bytes.max(1) as u64;
        let kv_unit = kv_block_bytes_both_stages.max(1) as u64;
        let budget = self.l2_ram_budget_bytes.max(gdn_unit.saturating_add(kv_unit));

        let gdn_slots = match self.l2_gdn_slots_override {
            Some(v) => (v as usize).max(1),
            None => {
                // Allocate ~55% of L2 pinned budget to GDN+tap snapshots, capped conservatively
                // when mock snapshots are tiny so unit tests stay fast and memory-lean.
                let gdn_budget = (budget * 55) / 100;
                ((gdn_budget / gdn_unit).clamp(1, 4096)) as usize
            }
        };
        let kv_blocks = match self.l2_kv_blocks_override {
            Some(v) => (v as usize).max(1),
            None => {
                let used_by_gdn = (gdn_slots as u64).saturating_mul(gdn_unit);
                let rem = budget.saturating_sub(used_by_gdn);
                ((rem / kv_unit).clamp(1, 65_536)) as usize
            }
        };
        (gdn_slots, kv_blocks)
    }
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            prefill_chunk_budget_decoding: 512,
            decode_steps_per_prefill_chunk: 2,
            prefill_chunk_budget_idle: 8192,
            max_batch_tokens: 2048,
            mixed_batch_enabled: false,
            srpf_prefill_enabled: true,
            short_prefill_first: false,
            nemo_yield_prefill: false,
            nemo_yield_tokens: 64,
            nemo_yield_cached: false,
            nemo_yield_l3_ready: false,
            nemo_yield_l3_arrival: false,
            nemo_yield_l3_vision_mode: 0,
            nemo_first_decode_immediate: false,
            nemo_compact_labels: false,
            hinted_boundary_min_tokens: None,
            min_mixed_prefill_tokens: 16,
            l2_preemption_enabled: true,
            slo_target_mixed_step_ms: None,
            enable_grammar_jump_forward: true,
            cache_generation_tips: true,
            max_coalesced_prompts: 8,
            lpm_aging_tokens_per_step: 64,
            max_waiting_requests: 256,
            pp2_interleave_enabled: true,
            interleave_decode_steps_per_chunk: 2,
            coalesce_prefill_enabled: true,
            coalesce_max_member_tokens: 512,
            coalesce_max_batch_tokens: 1024,
        }
    }
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            nemo_gpu_greedy: false,
            nemo_gpu_grammar: false,
            nemo_target_only_at: 0,
            nemo_target_only_pipeline: false,
            nemo_cross_step_pipeline: false,
            nemo_adaptive_mtp: false,
            nemo_mtp_cost_feedback: false,
            nemo_mtp_stable_group_time: false,
            nemo_mtp_energy_feedback: false,
            nemo_mtp_cost_startup_tokens: 8,
            nemo_mtp_high_acceptance_probe_period: 64,
            nemo_batch_mode: 0,
            nemo_gpu_sampling: false,
            solo_pw2: false,
            solo_rank2_fork_b: false,
            solo_draft_tokens: 7,
            min_draft_tokens: 2,
            max_draft_tokens: 12,
            batch_draft_tokens_per_slot: 5,
            adaptive_spec_backoff: true,
            backoff_ema_threshold: 0.03,
            backoff_probe_interval: 4,
            solo_window: SoloWindowConfig::default(),
            telemetry: true,
            df2_temp_scale: 1.0,
            df2_depth_temp_scales: Vec::new(),
            df2_draft_top_p: 0.0,
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".to_string(),
            api_key: None,
            enable_cors: true,
            max_body_bytes: (32 * MIB) as usize,
            client_groups: Default::default(),
        }
    }
}

impl Default for PowerConfig {
    fn default() -> Self {
        Self {
            enable_dpm_hold: true,
            dpm_idle_cooldown_secs: 120,
        }
    }
}

impl RuntimeConfig {
    /// Compute an artifact + geometry fingerprint bound into L3 NVMe keys so changing weights,
    /// PLE, DFlash2, vision files, or `layer_split` never reuses stale NVMe checkpoints.
    pub fn artifact_fingerprint(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(b"VEGART_ARTIFACT_FP_V1\0");
        h.update(self.model.model_id.as_bytes());
        h.update(&self.pipeline.layer_split.to_le_bytes());
        let nemo = self.model.nemo_path.as_ref().map(|_| ("nemo-v1", &self.model.nemo_path));
        for (tag, opt_path) in nemo.into_iter().chain([
            ("gguf", &self.model.gguf_path),
            ("ple", &self.model.ple_path),
            ("dflash2", &self.model.dflash2_path),
            ("draft_vocab", &self.model.draft_vocab_path),
            ("vision", &self.model.vision_path),
        ]) {
            h.update(tag.as_bytes());
            if let Some(p) = opt_path {
                let ps = p.to_string_lossy();
                h.update(ps.as_bytes());
                if let Ok(meta) = std::fs::metadata(p) {
                    h.update(&meta.len().to_le_bytes());
                    if let Ok(mtime) = meta.modified() {
                        if let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH) {
                            h.update(&dur.as_secs().to_le_bytes());
                            h.update(&dur.subsec_nanos().to_le_bytes());
                        }
                    }
                }
            } else {
                h.update(b"<none>");
            }
        }
        h.finalize().to_hex()[..32].to_string()
    }

    /// Select the fixed 21/19 Nano split and its shared three-step MTP head.
    pub fn configure_nemo(&mut self, path: PathBuf) {
        if self.model.model_id == "qwen3.8-flash-next" {
            self.model.model_id = "NemoChonk-Nano-95B-A7B-Uncensored".into();
        }
        self.model.tokenizer_path.get_or_insert_with(|| path.with_file_name("tokenizer.json"));
        self.model.nemo_path = Some(path);
        self.pipeline.layer_split = 21;
        self.pipeline.vision_min_tokens = 1;
        self.pipeline.vision_max_tokens = 3025;
        self.pipeline.enable_hip_graphs = false;
        self.cache.l1_auto_max_blocks = 16_384;
        self.speculative.max_draft_tokens = self.speculative.max_draft_tokens.min(3);
        self.speculative.min_draft_tokens = self.speculative.min_draft_tokens.min(3);
        self.speculative.solo_draft_tokens = self.speculative.solo_draft_tokens.min(3);
        self.speculative.batch_draft_tokens_per_slot = self.speculative.batch_draft_tokens_per_slot.min(3);
    }

    /// Parse a `RuntimeConfig` from TOML text.
    pub fn from_toml_str(src: &str) -> Result<Self> {
        let mut cfg: Self =
            toml::from_str(src).map_err(|e| VegaError::InvalidConfig(e.to_string()))?;
        if let Some(path) = cfg.model.nemo_path.take() {
            let raw: toml::Table = toml::from_str(src).map_err(|e| VegaError::InvalidConfig(e.to_string()))?;
            let max_blocks = cfg.cache.l1_auto_max_blocks;
            let split = cfg.pipeline.layer_split;
            let max_visual = cfg.pipeline.vision_max_tokens;
            cfg.configure_nemo(path);
            if raw.get("cache").and_then(|v| v.get("l1_auto_max_blocks")).is_some() {
                cfg.cache.l1_auto_max_blocks = max_blocks;
            }
            if raw.get("pipeline").and_then(|v| v.get("vision_max_tokens")).is_some() {
                cfg.pipeline.vision_max_tokens = max_visual;
            }
            if raw.get("pipeline").and_then(|v| v.get("layer_split")).is_some() {
                cfg.pipeline.layer_split = split;
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Load and validate a `RuntimeConfig` from a TOML file on disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_toml_str(&content)
    }

    /// Validate all invariants across pipeline, cache, scheduler, and speculative settings.
    pub fn validate(&self) -> Result<()> {
        if self.model.nemo_path.is_some() && (self.model.gguf_path.is_some() || self.model.ple_path.is_some()
                || self.model.vision_path.is_some() || self.model.dflash2_path.is_some()
                || self.model.draft_vocab_path.is_some() || self.speculative.solo_pw2
                || self.pipeline.layer_split != 21 || self.pipeline.max_active_slots > 16
                || self.speculative.max_draft_tokens > 3 || self.speculative.batch_draft_tokens_per_slot > 3
                || self.cache.l1_blocks_override.is_some_and(|n| !(1..=16_384).contains(&n))) {
            return Err(VegaError::InvalidConfig("NemoChonk uses a self-contained pack, split 21, up to 16 slots, 16384 blocks and 3 MTP drafts (no DFlash2/pw2)".into()));
        }
        if self.model.model_id.trim().is_empty() {
            return Err(VegaError::InvalidConfig(
                "model.model_id must not be empty".to_string(),
            ));
        }
        if !(1..=128).contains(&self.pipeline.nemo_async_link_min_rows) {
            return Err(VegaError::InvalidConfig("nemo_async_link_min_rows must be in 1..=128".into()));
        }
        if self.pipeline.nemo_vision_cus > 60
            || (self.pipeline.nemo_vision_cus != 0 && !self.pipeline.nemo_parallel_vision)
            || (self.pipeline.nemo_parallel_vision &&
                (!self.pipeline.elastic_vision || self.model.nemo_path.is_none()))
        {
            return Err(VegaError::InvalidConfig(
                "Nano parallel vision requires native elastic vision and a 0..=60 CU mask".into(),
            ));
        }
        if self.speculative.nemo_mtp_stable_group_time && self.speculative.nemo_mtp_cost_feedback {
            return Err(VegaError::InvalidConfig("choose either stable-group time or unrestricted MTP cost feedback".into()));
        }
        if self.speculative.uses_nemo_mtp_costs()
            && (self.model.nemo_path.is_none() || !self.speculative.enabled || !self.speculative.nemo_adaptive_mtp)
        {
            return Err(VegaError::InvalidConfig("MTP cost feedback requires native adaptive MTP".into()));
        }
        if self.speculative.nemo_mtp_energy_feedback && !self.speculative.nemo_mtp_cost_feedback {
            return Err(VegaError::InvalidConfig("MTP energy feedback requires cost feedback".into()));
        }
        if self.speculative.nemo_mtp_cost_startup_tokens > 32
            || !(16..=128).contains(&self.speculative.nemo_mtp_high_acceptance_probe_period)
        {
            return Err(VegaError::InvalidConfig("MTP startup must be in 0..=32 tokens and high-acceptance probe period in 16..=128 windows".into()));
        }
        if self.speculative.nemo_batch_mode > 3 {
            return Err(VegaError::InvalidConfig("nemo_batch_mode must be 0, 1, 2 or 3".into()));
        }
        let threshold = self.speculative.nemo_target_only_at;
        if threshold != 0 && !(2..=usize::from(self.pipeline.max_active_slots)).contains(&threshold) {
            return Err(VegaError::InvalidConfig(
                "nemo_target_only_at must be zero or 2..=max_active_slots".into(),
            ));
        }
        if self.speculative.nemo_gpu_grammar && !self.speculative.nemo_gpu_greedy {
            return Err(VegaError::InvalidConfig("nemo_gpu_grammar requires nemo_gpu_greedy".into()));
        }
        if self.pipeline.max_active_slots == 0 || self.pipeline.max_active_slots > 64 {
            return Err(VegaError::InvalidConfig(format!(
                "pipeline.max_active_slots={} must be in 1..=64",
                self.pipeline.max_active_slots
            )));
        }
        if self.cache.l3_short_max_tokens.is_some_and(|n| !(1..=256).contains(&n)) {
            return Err(VegaError::InvalidConfig("l3_short_max_tokens must be in 1..=256".into()));
        }
        if !(1..=8).contains(&self.cache.l3_io_threads) {
            return Err(VegaError::InvalidConfig("l3_io_threads must be in 1..=8".into()));
        }
        if self.cache.periodic_checkpoint_interval < 64 {
            return Err(VegaError::InvalidConfig(
                "cache.periodic_checkpoint_interval must be >= 64".to_string(),
            ));
        }
        if self.scheduler.prefill_chunk_budget_decoding == 0
            || self.scheduler.prefill_chunk_budget_idle == 0
            || self.scheduler.max_batch_tokens == 0
            || self.scheduler.decode_steps_per_prefill_chunk == 0
            || self.scheduler.interleave_decode_steps_per_chunk == 0
        {
            return Err(VegaError::InvalidConfig(
                "scheduler prefill chunk budgets, decode_steps_per_prefill_chunk, interleave_decode_steps_per_chunk, and max_batch_tokens must be > 0".to_string(),
            ));
        }
        if self.scheduler.mixed_batch_enabled && self.scheduler.min_mixed_prefill_tokens == 0 {
            return Err(VegaError::InvalidConfig(
                "scheduler.min_mixed_prefill_tokens must be >= 1 when mixed_batch_enabled is true"
                    .to_string(),
            ));
        }
        if !self.speculative.backoff_ema_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.speculative.backoff_ema_threshold)
        {
            return Err(VegaError::InvalidConfig(
                "speculative.backoff_ema_threshold must be in [0.0, 1.0]".to_string(),
            ));
        }
        if self.cache.l1_auto_max_blocks == 0 || self.cache.l1_auto_max_blocks > 16_384 {
            return Err(VegaError::InvalidConfig(
                "cache.l1_auto_max_blocks must be in 1..=16384".to_string(),
            ));
        }
        if !(64..=256).contains(&self.scheduler.nemo_yield_tokens) {
            return Err(VegaError::InvalidConfig(
                "scheduler.nemo_yield_tokens must be in 64..=256".into(),
            ));
        }
        if self.scheduler.nemo_yield_l3_vision_mode > 5 {
            return Err(VegaError::InvalidConfig(
                "scheduler.nemo_yield_l3_vision_mode must be in 0..=5".into(),
            ));
        }
        if self.scheduler.hinted_boundary_min_tokens == Some(0) {
            return Err(VegaError::InvalidConfig(
                "hinted_boundary_min_tokens must be positive".into(),
            ));
        }
        if self.scheduler.max_coalesced_prompts == 0 {
            return Err(VegaError::InvalidConfig(
                "scheduler.max_coalesced_prompts must be >= 1".to_string(),
            ));
        }
        if self.scheduler.coalesce_prefill_enabled
            && (self.scheduler.coalesce_max_member_tokens < 64
                || self.scheduler.coalesce_max_batch_tokens < self.scheduler.coalesce_max_member_tokens)
        {
            return Err(VegaError::InvalidConfig(
                "scheduler.coalesce_max_member_tokens must be in 64..=coalesce_max_batch_tokens".to_string(),
            ));
        }
        if self.speculative.min_draft_tokens == 0
            || self.speculative.min_draft_tokens > self.speculative.max_draft_tokens
        {
            return Err(VegaError::InvalidConfig(
                "invalid speculative draft window bounds".to_string(),
            ));
        }
        if self.speculative.solo_draft_tokens < self.speculative.min_draft_tokens
            || self.speculative.solo_draft_tokens > self.speculative.max_draft_tokens
        {
            return Err(VegaError::InvalidConfig(
                "speculative.solo_draft_tokens must lie within [min_draft_tokens, max_draft_tokens]"
                    .to_string(),
            ));
        }
        self.speculative.solo_window.validate()?;
        self.speculative.validate_draft_calibration()?;
        if self.server.client_groups.len() > 64
            || self.server.client_groups.values().any(|id| !(1..=32).contains(id))
        {
            return Err(VegaError::InvalidConfig(
                "client_groups permits at most 64 peers and numeric groups 1..=32".into(),
            ));
        }
        if let Some(key) = &self.server.api_key {
            if key.trim().is_empty() {
                return Err(VegaError::InvalidConfig(
                    "server.api_key must not be blank or whitespace-only".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Compact local testing profile with small memory footprints for mock GPU / unit tests.
    pub fn mock_test_profile() -> Self {
        let mut cfg = Self::default();
        cfg.pipeline.max_active_slots = 8;
        cfg.cache.l1_blocks_override = Some(256);
        cfg.cache.l2_gdn_slots_override = Some(32);
        cfg.cache.l2_kv_blocks_override = Some(512);
        cfg.cache.l2_ram_budget_bytes = 256 * MIB;
        cfg.cache.periodic_checkpoint_interval = 256;
        cfg.cache.min_checkpoint_spacing = 32;
        cfg.scheduler.prefill_chunk_budget_decoding = 256;
        cfg.scheduler.prefill_chunk_budget_idle = 512;
        cfg.power.enable_dpm_hold = false;
        cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_context_is_shared_and_rejects_mixed_artifacts() {
        let src = "[model]\nnemo_path = 'models/nemo.pack'\n";
        let cfg = RuntimeConfig::from_toml_str(src).unwrap();
        assert_eq!(cfg.cache.l1_auto_max_blocks * 64, 1_048_576);
        assert_eq!(cfg.model.tokenizer_path.as_deref(), Some(Path::new("models/tokenizer.json")));
        let capped = RuntimeConfig::from_toml_str(&format!("{src}[cache]\nl1_auto_max_blocks=3072")).unwrap();
        assert_eq!(capped.cache.l1_auto_max_blocks, 3072);
        for extra in ["gguf_path='other.gguf'", "[pipeline]\nlayer_split=25", "[cache]\nl1_blocks_override=16385"] {
            assert!(RuntimeConfig::from_toml_str(&format!("{src}{extra}")).is_err());
        }
        let mut other = cfg.clone();
        other.model.nemo_path = Some("models/other.pack".into());
        assert_ne!(other.artifact_fingerprint(), cfg.artifact_fingerprint());
    }

    #[test]
    fn native_hardware_options_are_opt_in_and_checked() {
        let mut cfg = RuntimeConfig::default();
        cfg.configure_nemo("nemo.pack".into());
        assert!(!cfg.pipeline.nemo_timings && !cfg.pipeline.nemo_async_link && !cfg.pipeline.nemo_async_meta && !cfg.pipeline.nemo_local_tiles && !cfg.pipeline.nemo_decode_tiles && !cfg.pipeline.nemo_fused_pack);
        assert!(!cfg.pipeline.nemo_parallel_vision);
        cfg.pipeline.nemo_vision_cus = 48;
        assert!(cfg.validate().is_err());
        cfg.pipeline.nemo_parallel_vision = true;
        cfg.pipeline.elastic_vision = true;
        cfg.validate().unwrap();
        cfg.pipeline.nemo_vision_cus = 61;
        assert!(cfg.validate().is_err());
        cfg.pipeline.nemo_vision_cus = 0;
        cfg.pipeline.elastic_vision = false;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn native_mtp_cost_and_energy_feedback_are_opt_in() {
        let mut cfg = RuntimeConfig::default();
        cfg.configure_nemo("nemo.pack".into());
        assert!(!cfg.speculative.nemo_mtp_cost_feedback && !cfg.speculative.nemo_mtp_energy_feedback);
        assert_eq!(cfg.speculative.nemo_mtp_cost_startup_tokens, 8);
        assert_eq!(cfg.speculative.nemo_mtp_high_acceptance_probe_period, 64);
        assert!(!cfg.scheduler.nemo_first_decode_immediate);
        cfg.speculative.nemo_mtp_cost_startup_tokens = 33;
        assert!(cfg.validate().is_err());
        cfg.speculative.nemo_mtp_cost_startup_tokens = 0;
        cfg.speculative.nemo_mtp_high_acceptance_probe_period = 15;
        assert!(cfg.validate().is_err());
        cfg.speculative.nemo_mtp_high_acceptance_probe_period = 16;
        cfg.speculative.nemo_mtp_energy_feedback = true;
        assert!(cfg.validate().is_err());
        cfg.speculative.nemo_mtp_cost_feedback = true;
        assert!(cfg.validate().is_err());
        cfg.speculative.nemo_adaptive_mtp = true;
        cfg.validate().unwrap();
        cfg.speculative.enabled = false;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn stable_group_time_is_an_independent_time_only_opt_in() {
        let base = "[model]\nnemo_path = 'nemo.pack'\n[speculative]\nnemo_adaptive_mtp = true\nnemo_target_only_at = 4\n";
        assert!(!RuntimeConfig::from_toml_str(base).unwrap().speculative.nemo_mtp_stable_group_time);
        let setting = format!("{base}nemo_mtp_stable_group_time = true\n");
        let mut cfg = RuntimeConfig::from_toml_str(&setting).unwrap();
        assert!(cfg.speculative.uses_nemo_mtp_costs());
        assert_eq!(cfg.speculative.nemo_target_only_at, 4);
        for conflict in ["nemo_mtp_cost_feedback", "nemo_mtp_energy_feedback"] {
            assert!(RuntimeConfig::from_toml_str(&format!("{setting}{conflict} = true")).is_err());
        }
        cfg.speculative.nemo_adaptive_mtp = false;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn default_config_validates_and_roundtrips_toml() {
        let cfg = RuntimeConfig::default();
        cfg.validate().unwrap();
        let text = toml::to_string_pretty(&cfg).unwrap();
        let parsed = RuntimeConfig::from_toml_str(&text).unwrap();
        assert_eq!(parsed.pipeline.layer_split, 25);
        assert_eq!(parsed.pipeline.max_active_slots, 8);
        assert_eq!(parsed.pipeline.ple_io, PleIoMode::Ram);
        assert_eq!(parsed.power.dpm_idle_cooldown_secs, 120);

        let mmap_cfg = RuntimeConfig::from_toml_str("[pipeline]\nple_io = \"mmap\"\n").unwrap();
        assert_eq!(mmap_cfg.pipeline.ple_io, PleIoMode::Mmap);
    }

    #[test]
    fn invalid_config_is_rejected() {
        let mut cfg = RuntimeConfig::default();
        cfg.pipeline.max_active_slots = 0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn coalesce_prefill_defaults_parse_and_validate() {
        let cfg = RuntimeConfig::default();
        assert!(cfg.scheduler.coalesce_prefill_enabled);
        assert_eq!(cfg.scheduler.coalesce_max_member_tokens, 512);
        assert_eq!(cfg.scheduler.coalesce_max_batch_tokens, 1024);
        let parsed = RuntimeConfig::from_toml_str(
            "[scheduler]\ncoalesce_prefill_enabled = false\ncoalesce_max_member_tokens = 256\n",
        )
        .unwrap();
        assert!(!parsed.scheduler.coalesce_prefill_enabled);
        assert_eq!(parsed.scheduler.coalesce_max_member_tokens, 256);
        let mut bad = RuntimeConfig::default();
        bad.scheduler.coalesce_max_member_tokens = 32;
        assert!(bad.validate().is_err());
        bad.scheduler.coalesce_max_member_tokens = 2000;
        assert!(bad.validate().is_err());
        bad.scheduler.coalesce_prefill_enabled = false;
        bad.validate().unwrap();
    }

    #[test]
    fn solo_window_defaults_parse_and_validate() {
        let cfg = RuntimeConfig::default();
        let sw = &cfg.speculative.solo_window;
        assert!(!sw.adaptive);
        assert_eq!((sw.narrow_window, sw.narrow_split_a), (5, 2));
        assert_eq!((sw.wide_window, sw.wide_split_a), (7, 3));
        assert!(sw.demote_ema < sw.promote_ema);
        assert!(cfg.speculative.telemetry);
        assert!(!cfg.speculative.solo_rank2_fork_b);

        let parsed = RuntimeConfig::from_toml_str(
            "[speculative]\ntelemetry = false\n[speculative.solo_window]\npromote_ema = 0.55\nnarrow_window = 4\n",
        )
        .unwrap();
        assert!(!parsed.speculative.telemetry);
        assert_eq!(parsed.speculative.solo_window.promote_ema, 0.55);
        assert_eq!(parsed.speculative.solo_window.narrow_window, 4);
        assert_eq!(parsed.speculative.solo_window.wide_window, 7);
        parsed.validate().unwrap();
    }

    #[test]
    fn draft_calibration_parses_pads_and_validates() {
        let cfg = RuntimeConfig::default();
        assert_eq!(cfg.speculative.df2_temp_scale, 1.0);
        assert!(cfg.speculative.df2_depth_temp_scales.is_empty());
        assert_eq!(cfg.speculative.df2_draft_top_p, 0.0);
        assert_eq!(cfg.speculative.df2_depth_temp_scales_padded(), [1.0; 8]);

        let parsed = RuntimeConfig::from_toml_str(
            "[speculative]\ndf2_temp_scale = 0.85\ndf2_depth_temp_scales = [1.1, 0.9]\ndf2_draft_top_p = 1.0\n",
        )
        .unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.speculative.df2_temp_scale, 0.85);
        assert_eq!(
            parsed.speculative.df2_depth_temp_scales_padded(),
            [1.1, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        );
        assert_eq!(parsed.speculative.df2_draft_top_p, 1.0);

        let bad: [fn(&mut SpeculativeConfig); 5] = [
            |s| s.df2_temp_scale = 0.1,
            |s| s.df2_temp_scale = f32::NAN,
            |s| s.df2_depth_temp_scales = vec![1.0; 9],
            |s| s.df2_depth_temp_scales = vec![1.0, 5.0],
            |s| s.df2_draft_top_p = 1.5,
        ];
        for mutate in bad {
            let mut cfg = RuntimeConfig::default();
            mutate(&mut cfg.speculative);
            assert!(cfg.validate().is_err(), "{:?}", cfg.speculative);
        }
    }

    #[test]
    fn invalid_solo_window_is_rejected() {
        let bad: [fn(&mut SoloWindowConfig); 6] = [
            |sw| sw.demote_ema = sw.promote_ema,
            |sw| sw.promote_ema = 1.5,
            |sw| sw.narrow_split_a = sw.narrow_window,
            |sw| sw.wide_split_a = 0,
            |sw| sw.wide_window = 8,
            |sw| sw.narrow_window = sw.wide_window + 1,
        ];
        for mutate in bad {
            let mut cfg = RuntimeConfig::default();
            mutate(&mut cfg.speculative.solo_window);
            assert!(cfg.validate().is_err(), "{:?}", cfg.speculative.solo_window);
        }
    }
}
