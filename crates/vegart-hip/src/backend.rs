use serde::{Deserialize, Serialize};
use vegart_core::{
    BlockId, EncodedImage, ImageSpanEmbed, ImageSpanMeta, PageId, PreparedImage, Result, SeqId,
    SlotId, StageId, TokenId, VegaError, VitGeometry,
};

/// Per-sequence slice inside a coalesced multi-prompt prefill batch.
#[derive(Clone, Debug)]
pub struct SeqExecutionSlice {
    pub seq_id: SeqId,
    pub slot_id: SlotId,
    /// Fresh tokens to prefill in this chunk (not yet written into KV/GDN).
    pub tokens: Vec<TokenId>,
    /// Starting logical token position of `tokens[0]` in the sequence.
    pub start_pos: usize,
    /// Hardware `PageId` table covering `0 .. start_pos + tokens.len()`.
    pub page_table: Vec<PageId>,
    /// Exact logical end-lengths (e.g., message boundary, fork point, periodic grid, prompt end)
    /// falling within `(start_pos + 1) ..= (start_pos + tokens.len())` at which exact FP32 GDN
    /// and DFlash2 tap snapshots must be captured during prefill.
    pub checkpoint_lengths: Vec<usize>,
    /// Whether this chunk ends the prompt and needs next-token logits returned.
    pub compute_final_logits: bool,
    /// Optional multimodal image grid metadata for the full sequence (empty for text-only).
    pub image_spans: Vec<ImageSpanMeta>,
    /// Optional multimodal image embeddings overlapping this chunk (empty for text-only).
    pub image_embeds: Vec<ImageSpanEmbed>,
    /// Also park the checkpoint at `prefix_len` (one of `checkpoint_lengths`) into an idle slot.
    pub park_checkpoint: Option<CheckpointParkTarget>,
}

/// Device-to-device parking of one prefill checkpoint: when the checkpoint at `prefix_len` is
/// captured, the slot's live GDN + PLE history + QSA indexer tails/dead masks + tap rings (exactly
/// the regions the checkpoint holds) are also copied on each stage's compute stream into the idle
/// slot `slot`, and its PLE n-gram window is set to the checkpoint's. No extra VRAM, no PCIe.
///
/// `slot` must be free (no sequence, no queued work) and differ from the slice's own slot. The
/// copies are ordered before the next micro-chunk on each stage, and any later slot-state access
/// waits for them (`flush_pending_stage*_rollbacks(sync = true)`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CheckpointParkTarget {
    pub prefix_len: usize,
    pub slot: SlotId,
}

/// Exact mid-chunk or end-of-chunk GDN + DFlash2 tap snapshot captured during prefill.
#[derive(Clone, Debug)]
pub struct PrefillCheckpointCapture {
    /// Exact prefix token length represented by this checkpoint.
    pub prefix_len: usize,
    /// Exact FP32 GDN + PLE conv state bytes (Stage 0 + Stage 1).
    pub gdn_state: Vec<u8>,
    /// Compact DFlash2 context tap ring bytes (`{5, 15, 25, 35, 45}`).
    pub tap_state: Vec<u8>,
    /// Idle slot that now holds exactly this checkpoint's state (`SeqExecutionSlice::park_checkpoint`).
    pub parked_slot: Option<SlotId>,
}

/// Output produced for one sequence inside a coalesced prefill batch.
#[derive(Clone, Debug)]
pub struct PrefillStepOutput {
    pub seq_id: SeqId,
    /// Next-token logits after the final token in this chunk (if `compute_final_logits` was true).
    pub final_logits: Option<Vec<f32>>,
    /// Snapshots captured at each requested `checkpoint_lengths` offset.
    pub checkpoints: Vec<PrefillCheckpointCapture>,
}

/// Candidate width of one DFlash2 proposal distribution (`VegaSampleDesc` q stride).
pub const DRAFT_PROPOSAL_WIDTH: usize = 16;

/// Exact DFlash2 proposal `q` for one drafted position: the 16 selector candidates and their FP32
/// weights (normalized by their FP64 sum; one-hot for greedy drafting). The draft token was sampled
/// from exactly these weights, so it is a valid `q` for Leviathan acceptance.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DraftProposal {
    pub tokens: [u32; DRAFT_PROPOSAL_WIDTH],
    pub probs: [f32; DRAFT_PROPOSAL_WIDTH],
}

/// Draft token plus the proposal it was sampled from, verified on GPU by exact Leviathan
/// acceptance (`min(1, p(d)/q(d))`, residual `max(0, p - q)` on reject).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GpuDraftVerify {
    pub draft_token: TokenId,
    pub proposal: DraftProposal,
}

/// Optional per-row GPU-resident sampling request (`vegart_gpu_sample_batch`), eliminating
/// `1 MiB/row` FP32 logits D2H + 248K-vocab CPU scans on greedy / Philox-stochastic decode rows.
#[derive(Clone, Debug)]
pub struct GpuRowSampleRequest {
    /// Nano only: (uniform drawn from a cloned request RNG, min_p).
    pub nano_draw: Option<(f64, f32)>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub philox_seed: u64,
    pub logical_pos: u32,
    /// Optional packed grammar bitmask (`ceil(vocab_size / 32)` u32 words, LSB = token 0).
    pub grammar_mask: Option<Vec<u32>>,
    /// Stochastic speculative-verify rows only: the draft for this row and its proposal. The
    /// sampled `token_id` equals `draft_token` iff the draft was accepted. `None` samples `p`.
    pub draft: Option<GpuDraftVerify>,
    /// Whether the caller needs the exact FP64 full-vocab logprob computed for this row.
    /// When `false`, the GPU sampler skips the full-vocab FP64 `exp()` normalization pass.
    pub compute_logprob: bool,
}

/// Leviathan verification telemetry for one GPU-verified speculative row (`VegaSpecVerifyStats`).
///
/// A read-only side output of the sampler: it never influences the sampled token, its uniforms,
/// or its logprob. q ranks order the 16 proposal slots by weight (desc, slot asc).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct GpuVerifyStats {
    /// `sum_x min(p(x), q(x))`: the exact acceptance probability of this row.
    pub overlap: f32,
    /// Target `p` mass on q's rank-1 token.
    pub p_mass_q_top1: f32,
    /// Target `p` mass on q's rank-1..2 tokens.
    pub p_mass_q_top2: f32,
    /// Target `p` mass on q's rank-1..3 tokens.
    pub p_mass_q_top3: f32,
    /// Proposal `q` mass on q's rank-1 token (`> p_mass_q_top1`: q over-confident).
    pub q_top1_mass: f32,
    /// Target `p` mass on every token with `q(x) > 0` (the ceiling of `overlap` over any
    /// reweighting of the same candidates).
    pub p_mass_q_support: f32,
    /// `sum min(p, q')` for the counterfactual proposals of [`crate::ffi::VERIFY_CF_REL_TEMPS`]
    /// (`[2 * i]` untruncated, `[2 * i + 1]` cut at the row's `top_p`).
    pub cf_overlap: [f32; crate::ffi::VERIFY_CF_ALTS],
    /// The draft was accepted.
    pub accepted: bool,
    /// Rejected, and the residual token is q's best candidate other than the draft.
    pub sibling_hit_rank2: bool,
    /// Rejected, and the residual token is q's second-best candidate other than the draft.
    pub sibling_hit_rank3: bool,
}

impl GpuVerifyStats {
    /// Decode a device record; `None` for rows that did not run Leviathan verification.
    pub fn from_ffi(raw: &crate::ffi::VegaSpecVerifyStats) -> Option<Self> {
        use crate::ffi::{
            VEGA_VERIFY_STAT_ACCEPTED, VEGA_VERIFY_STAT_SIBLING_RANK2,
            VEGA_VERIFY_STAT_SIBLING_RANK3, VEGA_VERIFY_STAT_VALID,
        };
        (raw.flags & VEGA_VERIFY_STAT_VALID != 0).then_some(Self {
            overlap: raw.overlap_sum,
            p_mass_q_top1: raw.p_mass_q_top1,
            p_mass_q_top2: raw.p_mass_q_top2,
            p_mass_q_top3: raw.p_mass_q_top3,
            q_top1_mass: raw.q_top1_mass,
            p_mass_q_support: raw.p_mass_q_support,
            cf_overlap: raw.cf_overlap,
            accepted: raw.flags & VEGA_VERIFY_STAT_ACCEPTED != 0,
            sibling_hit_rank2: raw.flags & VEGA_VERIFY_STAT_SIBLING_RANK2 != 0,
            sibling_hit_rank3: raw.flags & VEGA_VERIFY_STAT_SIBLING_RANK3 != 0,
        })
    }
}

/// Result of GPU-resident sampling (`vegart_gpu_sample_batch`) for one row.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GpuSampledRow {
    pub token_id: TokenId,
    pub logprob: f32,
    /// Leviathan telemetry when this row verified a draft on GPU and telemetry is enabled.
    pub verify_stats: Option<GpuVerifyStats>,
}

/// Largest verify-window width `T` tracked by [`DecodeStageTimings`] (`T = 1..=32`, the decode
/// group cap, so `BatchPiped` groups at `c = 8` are covered).
pub const STAGE_TIMING_MAX_T: usize = 32;

/// Number of samples and their summed milliseconds.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TimingBucket {
    pub count: u64,
    pub sum_ms: f64,
}

impl TimingBucket {
    pub fn record(&mut self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            self.count += 1;
            self.sum_ms += ms;
        }
    }

    pub fn mean_ms(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum_ms / self.count as f64)
    }
}

/// GPU-event timings of pipelined decode stages, read without blocking after each group completes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DecodeStageTimings {
    /// Stage 0 (GPU 0) forward time; index `T - 1` for groups of `T = 1..=32` tokens.
    pub stage0_ms_by_t: [TimingBucket; STAGE_TIMING_MAX_T],
    /// Stage 1 (GPU 1) forward + DFlash2 context update + fused GPU sampling time, same bucketing.
    pub stage1_ms_by_t: [TimingBucket; STAGE_TIMING_MAX_T],
    /// Batched DFlash2 draft pass time on GPU 1.
    pub dflash2_draft_ms_sum: f64,
    pub dflash2_draft_count: u64,
    /// GPU-event timings of idle pipelined prefill micro-chunks (`spec.telemetry.prefill`).
    #[serde(default)]
    pub prefill: PrefillStageTimings,
}

/// Upper bounds (inclusive) of the micro-chunk length buckets in [`PrefillStageTimings`]; the
/// last bucket holds longer chunks.
pub const PREFILL_TIMING_BUCKET_MAX_TOKENS: [usize; 5] = [128, 256, 512, 768, 1024];
/// Number of micro-chunk length buckets in [`PrefillStageTimings::by_chunk_len`].
pub const PREFILL_TIMING_BUCKETS: usize = PREFILL_TIMING_BUCKET_MAX_TOKENS.len() + 1;

/// GPU-event times of pipelined prefill micro-chunks of one length bucket.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PrefillChunkTimings {
    /// Micro-chunks whose Stage 0 forward was timed, and their tokens.
    pub s0_chunks: u64,
    pub s0_tokens: u64,
    /// Stage 0 forward on GPU 0.
    pub s0_ms: f64,
    /// Micro-chunks whose Stage 1 forward (+ DFlash2 context update) was timed, and their tokens.
    pub s1_chunks: u64,
    pub s1_tokens: u64,
    pub s1_ms: f64,
    /// GPU 0 time between the previous micro-chunk's Stage 0 end and this one's start (link D2H
    /// wait, Stage 1 sync, PLE / metadata H2D, host launch); first micro-chunks are not counted.
    pub s0_gap: TimingBucket,
    /// GPU 1 time between the previous micro-chunk's Stage 1 end and this one's start.
    pub s1_gap: TimingBucket,
}

/// Breakdown of the idle text lane only. All fields are sums over the same
/// completed slices. Stage 0's end is estimated on the host clock from the
/// first submission and the GPU's *own* event intervals. We never subtract
/// timestamps from different GPUs or add a device synchronization for timing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrefillDrainTimings {
    pub slices: u64,
    pub residual_ms: f64,
    pub setup_ms: f64,
    pub earlier_wait_ms: f64,
    pub penultimate_wait_ms: f64,
    pub checkpoint_ms: f64,
    pub handoff_ms: f64,
    /// Signed to preserve clock skew and submission latency in the accounting.
    pub finish_ms: f64,
    /// Host checkpoint work across the whole slice (including hidden work).
    /// Diagnostic only, *not* another component of residual_ms.
    pub checkpoint_total_ms: f64,
    pub deferred_checkpoints: u64,
}

#[cfg(any(feature = "hip", test))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum LaneWork {
    EarlierWait,
    PenultimateWait,
    Checkpoint,
}

#[cfg(any(feature = "hip", test))]
#[derive(Default, Debug)]
pub(crate) struct LaneTimeline {
    pub setup_ms: f64,
    pub final_submit_ms: f64,
    pub deferred: u64,
    // Disjoint intervals on the single submitting host thread, in time order.
    pub spans: Vec<(LaneWork, f64, f64)>,
}

#[cfg(any(feature = "hip", test))]
impl PrefillDrainTimings {
    pub(crate) fn record(&mut self, s: &PrefillSliceTiming, t: &LaneTimeline) {
        let start = t.setup_ms + s.s0_ms + s.s0_gap_ms;
        let end = t.final_submit_ms;
        let residual = s.wall_ms - s.s0_ms - s.s0_gap_ms - s.s1_tail_ms;
        if s.chunks == 0 || !residual.is_finite() || !(0.0..=s.wall_ms).contains(&end)
            || !(0.0..=end).contains(&t.setup_ms)
        {
            return;
        }
        let mut left = (end - start).max(0.0);
        for &(work, lo, hi) in &t.spans {
            // A wait can conceal most of the final Stage 0 computation. Charge
            // only the time *after* Stage 0 and *before* the last Stage 1 launch.
            let exposed = (hi.min(end) - lo.max(start)).max(0.0);
            left -= exposed;
            match work {
                LaneWork::EarlierWait => self.earlier_wait_ms += exposed,
                LaneWork::PenultimateWait => self.penultimate_wait_ms += exposed,
                LaneWork::Checkpoint => {
                    self.checkpoint_ms += exposed;
                    self.checkpoint_total_ms += hi - lo;
                }
            }
        }
        self.slices += 1;
        self.residual_ms += residual;
        self.setup_ms += t.setup_ms;
        self.handoff_ms += left;
        self.finish_ms += s.wall_ms - end.max(start) - s.s1_tail_ms;
        self.deferred_checkpoints += t.deferred;
    }
}

/// Prefill-side GPU timings: per-micro-chunk Stage 0 / Stage 1 forward times by chunk length, and
/// for whole idle pipelined slices the host wall time next to the summed GPU work, so the share
/// of wall time not covered by Stage 0 compute is attributable (gaps, Stage 1 tail, host).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrefillStageTimings {
    /// Buckets by micro-chunk length (`PREFILL_TIMING_BUCKET_MAX_TOKENS`, then longer).
    pub by_chunk_len: [PrefillChunkTimings; PREFILL_TIMING_BUCKETS],
    /// Idle pipelined slices with every micro-chunk timed: count, tokens and micro-chunks.
    pub slices: u64,
    pub slice_tokens: u64,
    pub slice_chunks: u64,
    /// Host wall time from the slice start to its final Stage 1 drain.
    pub slice_wall_ms: f64,
    /// Summed Stage 0 / Stage 1 forward times and GPU 0 / GPU 1 gaps of those slices.
    pub slice_s0_ms: f64,
    pub slice_s1_ms: f64,
    pub slice_s0_gap_ms: f64,
    pub slice_s1_gap_ms: f64,
    /// The last micro-chunk's Stage 1 time (not overlapped by any Stage 0 work).
    pub slice_s1_tail_ms: f64,
    pub idle_drain: PrefillDrainTimings,
}

impl PrefillStageTimings {
    /// Bucket index for a micro-chunk of `tokens` tokens.
    pub fn bucket(tokens: usize) -> usize {
        PREFILL_TIMING_BUCKET_MAX_TOKENS
            .iter()
            .position(|&hi| tokens <= hi)
            .unwrap_or(PREFILL_TIMING_BUCKETS - 1)
    }

    fn valid(ms: f64) -> bool {
        ms.is_finite() && ms >= 0.0
    }

    pub fn record_s0(&mut self, tokens: usize, ms: f64, gap_ms: Option<f64>) {
        let b = &mut self.by_chunk_len[Self::bucket(tokens)];
        if Self::valid(ms) {
            b.s0_chunks += 1;
            b.s0_tokens += tokens as u64;
            b.s0_ms += ms;
        }
        if let Some(g) = gap_ms {
            b.s0_gap.record(g);
        }
    }

    pub fn record_s1(&mut self, tokens: usize, ms: f64, gap_ms: Option<f64>) {
        let b = &mut self.by_chunk_len[Self::bucket(tokens)];
        if Self::valid(ms) {
            b.s1_chunks += 1;
            b.s1_tokens += tokens as u64;
            b.s1_ms += ms;
        }
        if let Some(g) = gap_ms {
            b.s1_gap.record(g);
        }
    }

    /// One fully timed idle pipelined slice.
    pub fn record_slice(&mut self, s: &PrefillSliceTiming) {
        let all = [s.wall_ms, s.s0_ms, s.s1_ms, s.s0_gap_ms, s.s1_gap_ms, s.s1_tail_ms];
        if s.chunks == 0 || !all.iter().all(|&x| Self::valid(x)) {
            return;
        }
        self.slices += 1;
        self.slice_tokens += s.tokens as u64;
        self.slice_chunks += s.chunks as u64;
        self.slice_wall_ms += s.wall_ms;
        self.slice_s0_ms += s.s0_ms;
        self.slice_s1_ms += s.s1_ms;
        self.slice_s0_gap_ms += s.s0_gap_ms;
        self.slice_s1_gap_ms += s.s1_gap_ms;
        self.slice_s1_tail_ms += s.s1_tail_ms;
    }
}

/// Per-slice accumulator of [`PrefillStageTimings::record_slice`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PrefillSliceTiming {
    pub tokens: usize,
    pub chunks: usize,
    pub wall_ms: f64,
    pub s0_ms: f64,
    pub s1_ms: f64,
    pub s0_gap_ms: f64,
    pub s1_gap_ms: f64,
    pub s1_tail_ms: f64,
}

/// Effective DFlash2 proposal calibration (`VegaDf2DraftCalibration`) as the next draft uses it:
/// `[speculative]` base plus any `VEGART_SPEC_TUNING_FILE` override.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DraftCalibrationStatus {
    pub temp_scale: f32,
    pub depth_temp_scales: Vec<f32>,
    /// `0` = inherit the request `top_p`.
    pub draft_top_p: f32,
}

impl DecodeStageTimings {
    /// Bucket index for a group of `total_tokens` tokens, or `None` outside `1..=32`.
    pub fn bucket(total_tokens: usize) -> Option<usize> {
        (1..=STAGE_TIMING_MAX_T)
            .contains(&total_tokens)
            .then(|| total_tokens - 1)
    }

    pub fn record_stage0(&mut self, total_tokens: usize, ms: f64) {
        if let Some(i) = Self::bucket(total_tokens) {
            self.stage0_ms_by_t[i].record(ms);
        }
    }

    pub fn record_stage1(&mut self, total_tokens: usize, ms: f64) {
        if let Some(i) = Self::bucket(total_tokens) {
            self.stage1_ms_by_t[i].record(ms);
        }
    }

    pub fn record_dflash2_draft(&mut self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            self.dflash2_draft_ms_sum += ms;
            self.dflash2_draft_count += 1;
        }
    }
}

/// Input for one active sequence in a decode or speculative-verify step.
#[derive(Clone, Debug)]
pub struct DecodeSeqInput {
    pub seq_id: SeqId,
    pub slot_id: SlotId,
    /// 1 token for standard decode, or `K + 1` tokens for speculative verify window.
    pub tokens: Vec<TokenId>,
    /// Logical token position of `tokens[0]`.
    pub start_pos: usize,
    /// Hardware `PageId` table covering `0 .. start_pos + tokens.len()`.
    pub page_table: Vec<PageId>,
    /// Optional per-token GPU sampling parameters (`len == tokens.len()`). When `Some` on a
    /// backend with `supports_gpu_sampling() == true`, sampling executes on Stage 1 GPU directly
    /// and populates `DecodeSeqOutput::gpu_sampled` without downloading full FP32 logits!
    pub gpu_sample_rows: Option<Vec<GpuRowSampleRequest>>,
    /// Cumulative M-RoPE rotary compression delta (`sum(nx*ny - max(nx, ny))`, `0` for text-only).
    pub mrope_delta: u32,
}

/// Output for one sequence in a decode / verify batch.
#[derive(Clone, Debug)]
pub struct DecodeSeqOutput {
    pub seq_id: SeqId,
    /// One raw FP32 logit vector (`len == vocab_size`) per input token (empty when `gpu_sampled` is `Some`).
    pub logits_per_token: Vec<Vec<f32>>,
    /// Compact GPU-sampled `(token_id, exact_fp64_logprob)` rows when GPU sampling ran on Stage 1.
    pub gpu_sampled: Option<Vec<GpuSampledRow>>,
    /// Per-token GDN state snapshots after each token in the verify window so rollback on
    /// speculative rejection restores the exact accepted-position GDN state without recomputation.
    pub post_token_gdn: Vec<Vec<u8>>,
    /// Per-token DFlash2 tap snapshots after each token in the verify window.
    pub post_token_taps: Vec<Vec<u8>>,
    /// Per-token trailing page `idx_pooled` snapshot (`[Stage0, Stage1]`) after each token so
    /// mid-page (`pos % 4 != 0`) speculative rejection never leaves rejected draft tokens pooled
    /// into the partial QSA indexer page!
    pub post_token_tail_idx: Vec<[Vec<u8>; 2]>,
}

/// Batched multi-slot DFlash2 draft request (drafts all slots in a carrier group in 1 pass,
/// with exact per-slot `draft_tokens` so each slot stays strictly within its provisioned `page_table`).
#[derive(Clone, Debug)]
pub struct DraftBatchInput {
    pub slots: Vec<DraftSlotRequest>,
}

#[derive(Clone, Debug)]
pub struct DraftSlotRequest {
    pub seq_id: SeqId,
    pub slot_id: SlotId,
    pub seed_token: TokenId,
    pub next_pos: usize,
    pub draft_tokens: usize,
    pub page_table: Vec<PageId>,
    /// Drafting temperature: `0.0` walks the selector greedily; `> 0` samples every position from
    /// the candidate proposal (temperature / `top_k` / `top_p`) keyed by `philox_seed` and returns
    /// the proposals in `DraftSlotResult::proposals`.
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub philox_seed: u64,
}

#[derive(Clone, Debug)]
pub struct DraftSlotResult {
    pub seq_id: SeqId,
    pub draft_tokens: Vec<TokenId>,
    pub used_warm_taps: bool,
    /// Per-position proposals (`len == draft_tokens.len()`) for stochastically drafted slots.
    pub proposals: Option<Vec<DraftProposal>>,
}

#[derive(Clone, Debug)]
pub struct DraftBatchOutput {
    pub results: Vec<DraftSlotResult>,
}

/// Input to a Sarathi-style piggybacked mixed batch sharing ONE combined MoE weight sweep:
/// leading `decode_slices` (`[0..num_decode_seqs)`) plus trailing fair-share `prefill_slices`.
#[derive(Clone, Debug)]
pub struct MixedBatchInput {
    pub decode_slices: Vec<DecodeSeqInput>,
    pub prefill_slices: Vec<SeqExecutionSlice>,
}

/// Outputs produced by a single `StageBackend::execute_mixed_batch` sweep.
#[derive(Clone, Debug)]
pub struct MixedBatchOutput {
    pub decode_outputs: Vec<DecodeSeqOutput>,
    pub prefill_outputs: Vec<PrefillStepOutput>,
}

/// Opaque handle representing one decode/verify group currently executing on Stage 0 (GPU 0).
#[derive(Clone, Debug)]
pub struct DecodeStage0Handle {
    pub batch_id: u64,
    pub replay_bank: u8,
    pub total_tokens: usize,
    pub num_seqs: usize,
    pub any_multi_decode: bool,
    pub all_decode_gpu: bool,
}

/// Opaque handle representing one decode/verify group currently executing on Stage 1 (GPU 1).
#[derive(Clone, Debug)]
pub struct DecodeStage1Handle {
    pub batch_id: u64,
    pub replay_bank: u8,
    pub total_tokens: usize,
    pub num_seqs: usize,
    pub any_multi_decode: bool,
    pub all_decode_gpu: bool,
}

/// In-progress step-able `PP=2` pipelined prefill of one single-sequence slice.
///
/// Created by `StageBackend::begin_pipelined_prefill`, advanced one micro-chunk at a time by
/// `launch_pipelined_prefill_stage0` / `launch_pipelined_prefill_stage1`, and consumed by
/// `finish_pipelined_prefill` or `abort_pipelined_prefill`.
///
/// Stage 0 may run up to two micro-chunks ahead of the Stage 1 launches, so `S0[k + 1]` can be
/// queued on GPU 0 while `S1[k]` is not launched yet and GPU 1 still runs `S1[k - 1]`: the two
/// GPUs then overlap `S0[k + 1] || S1[k]` exactly like the idle pipelined path. Between launches
/// the caller may run split-stage decode turns (`submit_decode_stage0` ->
/// `bounce_and_launch_decode_stage1` -> `collect_decode_stage1` -> `finalize_decode_group_verify`)
/// on other slots; the backend keeps both streams' buffers disjoint.
#[derive(Debug)]
pub struct PipelinedPrefillHandle {
    prefill_id: u64,
    seq_id: SeqId,
    slot_id: SlotId,
    /// Micro-chunk ranges `[lo, hi)` relative to the slice start (the idle-path plan).
    micro_chunks: Vec<(usize, usize)>,
    stage0_launched: usize,
    stage1_launched: usize,
}

impl PipelinedPrefillHandle {
    pub(crate) fn new(
        prefill_id: u64,
        seq_id: SeqId,
        slot_id: SlotId,
        micro_chunks: Vec<(usize, usize)>,
    ) -> Self {
        Self {
            prefill_id,
            seq_id,
            slot_id,
            micro_chunks,
            stage0_launched: 0,
            stage1_launched: 0,
        }
    }

    pub fn prefill_id(&self) -> u64 {
        self.prefill_id
    }

    pub fn seq_id(&self) -> SeqId {
        self.seq_id
    }

    pub fn slot_id(&self) -> SlotId {
        self.slot_id
    }

    pub fn micro_chunks(&self) -> &[(usize, usize)] {
        &self.micro_chunks
    }

    pub fn num_micro_chunks(&self) -> usize {
        self.micro_chunks.len()
    }

    /// Micro-chunks whose Stage 0 has been launched.
    pub fn stage0_launched(&self) -> usize {
        self.stage0_launched
    }

    /// Micro-chunks whose Stage 1 has been launched.
    pub fn stage1_launched(&self) -> usize {
        self.stage1_launched
    }

    /// A Stage 0 launch is allowed: chunks remain and at most one launched Stage 0 micro-chunk
    /// still waits for its Stage 1 (`S0[k + 1]` may be queued before `S1[k]`, never `S0[k + 2]`).
    pub fn can_launch_stage0(&self) -> bool {
        self.stage0_launched < self.micro_chunks.len()
            && self.stage0_launched <= self.stage1_launched + 1
    }

    /// A Stage 1 launch is allowed: Stage 0 of the next chunk has been launched.
    pub fn can_launch_stage1(&self) -> bool {
        self.stage1_launched < self.stage0_launched
    }

    /// Every micro-chunk's Stage 1 has been launched (`finish_pipelined_prefill` may run).
    pub fn all_launched(&self) -> bool {
        self.stage1_launched == self.micro_chunks.len()
    }

    /// Claim the next Stage 0 micro-chunk index (ordering enforced for every backend).
    pub(crate) fn claim_stage0(&mut self) -> Result<usize> {
        if !self.can_launch_stage0() {
            return Err(VegaError::Internal(format!(
                "pipelined prefill {}: Stage 0 launch out of order (s0={}, s1={}, chunks={})",
                self.prefill_id,
                self.stage0_launched,
                self.stage1_launched,
                self.micro_chunks.len()
            )));
        }
        self.stage0_launched += 1;
        Ok(self.stage0_launched - 1)
    }

    /// Claim the next Stage 1 micro-chunk index (ordering enforced for every backend).
    pub(crate) fn claim_stage1(&mut self) -> Result<usize> {
        if !self.can_launch_stage1() {
            return Err(VegaError::Internal(format!(
                "pipelined prefill {}: Stage 1 launch out of order (s0={}, s1={})",
                self.prefill_id, self.stage0_launched, self.stage1_launched
            )));
        }
        self.stage1_launched += 1;
        Ok(self.stage1_launched - 1)
    }
}

/// Per-slot verification outcome passed to `StageBackend::finalize_decode_group_verify`.
#[derive(Copy, Clone, Debug)]
pub enum SlotVerifyDecision {
    /// All `committed_tokens` (`1..=1+k`) of the verify window were accepted (zero rollback).
    Commit {
        slot_id: SlotId,
        committed_tokens: usize,
    },
    /// Rejected after `last_kept_idx`; roll back GPU state to exact state after `tokens[last_kept_idx]`.
    Rollback {
        slot_id: SlotId,
        last_kept_idx: usize,
        kept_kv_len: usize,
        last_kept_page: PageId,
    },
}

/// Batch-size class a backend coalesces exactly beyond `shared_sweep_token_cap`
/// (`StageBackend::coalesced_prefill_limits`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CoalescedPrefillLimits {
    /// Shortest member (remaining prompt tokens) of such a batch; shorter prompts only share a
    /// sweep under `shared_sweep_token_cap`.
    pub min_member_tokens: usize,
    /// Longest member (remaining prompt tokens) of such a batch.
    pub max_member_tokens: usize,
    /// Most tokens (sum over members) of one such batch.
    pub max_batch_tokens: usize,
}

/// Optional per-card Nano timings, cumulative since the profile was set.
/// Link bytes are per direction and per device. Do not sum concurrent spans.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct NanoTimings {
    pub prefill: TimingBucket,
    pub decode: TimingBucket,
    pub draft: TimingBucket,
    pub vision: TimingBucket,
    pub link_d2h: TimingBucket,
    pub link_h2d: TimingBucket,
    pub link_bytes: u64,
    pub host_wait_us: u64,
    pub pending: usize,
    pub skipped: u64,
}

/// Operational counters reported by any `StageBackend` implementation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BackendStats {
    pub prefill_sweeps: u64,
    #[serde(default)]
    pub nemo_prefill_yields: u64,
    #[serde(default)]
    pub nemo_buffered_transfers: u64,
    pub prefill_tokens_total: u64,
    pub coalesced_multi_prompt_sweeps: u64,
    /// M16: tokens prefilled inside sweeps holding more than one prompt.
    #[serde(default)]
    pub coalesced_multi_prompt_tokens: u64,
    /// M16: coalesced batches run pipelined across both GPUs with complete GPU timing, and their
    /// summed host wall time and Stage 0 / Stage 1 GPU times (`s0 + s1` is what running every
    /// sweep serially would take at least).
    #[serde(default)]
    pub coalesced_pipelined_batches: u64,
    #[serde(default)]
    pub coalesced_pipelined_wall_ms: f64,
    #[serde(default)]
    pub coalesced_pipelined_s0_ms: f64,
    #[serde(default)]
    pub coalesced_pipelined_s1_ms: f64,
    pub decode_sweeps: u64,
    pub decode_tokens_total: u64,
    /// Nano target rows reduced to token IDs on Stage 1 (excluding MTP proposals).
    #[serde(default)]
    pub nemo_greedy_rows: u64,
    #[serde(default)]
    pub nemo_sample_rows: u64,
    #[serde(default)]
    pub nemo_sample_fallbacks: u64,
    /// Packed draw parameters, including unused rows for dense neighbours.
    #[serde(default)]
    pub nemo_sample_h2d_bytes: u64,
    /// Draw token IDs and one status word, including unused rows.
    #[serde(default)]
    pub nemo_sample_d2h_bytes: u64,
    #[serde(default)]
    pub nemo_pipelined_pairs: u64,
    /// Decode groups collected through the cross-step Stage 0/Stage 1 overlap.
    #[serde(default)]
    pub nemo_cross_step_groups: u64,
    #[serde(default)]
    pub nemo_graph_captures: u64,
    /// Cumulative host recording and instantiation time across both stages.
    #[serde(default)]
    pub nemo_graph_capture_us: u64,
    #[serde(default)]
    pub nemo_graph_replays: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nemo_timings: Option<[NanoTimings; 2]>,
    /// Number of compact ID downloads, each including one status word.
    #[serde(default)]
    pub nemo_greedy_batches: u64,
    /// Greedy IDs and status, including unused IDs for dense neighbours.
    #[serde(default)]
    pub nemo_greedy_d2h_bytes: u64,
    /// Greedy rows with an explicit grammar mask, excluding unmasked neighbours.
    #[serde(default)]
    pub nemo_grammar_rows: u64,
    /// Actual H2D bytes for the packed masks, including padding for neighbours.
    #[serde(default)]
    pub nemo_grammar_h2d_bytes: u64,
    /// Dense Nano target logits downloaded, including final prefill rows.
    #[serde(default)]
    pub nemo_logits_d2h_bytes: u64,
    /// Host elapsed time in the blocking logit download, including any
    /// previously queued target work on the same stream.
    #[serde(default)]
    pub nemo_logits_wait_us: u64,
    /// Host validation and copying of dense rows after download.
    #[serde(default)]
    pub nemo_logits_host_us: u64,
    /// Compact prefill IDs sent and status plus selected logits returned.
    #[serde(default)]
    pub nemo_label_h2d_bytes: u64,
    #[serde(default)]
    pub nemo_label_d2h_bytes: u64,
    pub mixed_batch_sweeps: u64,
    pub mixed_decode_tokens: u64,
    pub mixed_prefill_tokens: u64,
    pub draft_passes: u64,
    pub warm_tap_drafts: u64,
    pub cold_tap_drafts: u64,
    pub cow_partial_copies: u64,
    pub gdn_d2h_bytes: u64,
    pub gdn_h2d_bytes: u64,
    pub kv_d2h_bytes: u64,
    pub kv_h2d_bytes: u64,
    pub stage_link_transfers: u64,
    pub quiesce_calls: u64,
    /// `SoloPw2` Stage 1(B) inputs pre-staged while Stage 1(A) ran (`prestage_decode_stage1`).
    #[serde(default)]
    pub decode_stage1_prestaged: u64,
    /// Pre-staged Stage 1(B) launches that skipped the metadata + sampler upload (A accepted fully).
    #[serde(default)]
    pub decode_stage1_prestage_used: u64,
    /// Prefill checkpoints also parked device-to-device into an idle slot, and the bytes copied.
    #[serde(default)]
    pub checkpoint_parks: u64,
    #[serde(default)]
    pub checkpoint_park_d2d_bytes: u64,
    /// M9: Stage 0 pre-step backups queued early into GPU 0's idle window (`prestage_stage0_backup`).
    #[serde(default)]
    pub s0_backup_hoists: u64,
    /// Stage 0 submits that reused a hoisted backup (one fewer 59 MB copy ahead of Stage 0).
    #[serde(default)]
    pub s0_backup_hoist_hits: u64,
    /// Hoisted backups dropped (key mismatch or a Stage 0 state / KV / backup mutation in between).
    #[serde(default)]
    pub s0_backup_hoist_drops: u64,
    /// Mock backend only: hoisted backups that differed from the live state at reuse (must stay 0).
    #[serde(default)]
    pub s0_backup_hoist_mismatches: u64,
    pub vision_loaded: bool,
    pub vision_vram_bytes: u64,
    /// Pinned host copy of the vision weights while the encoder is loaded.
    #[serde(default)]
    pub vision_resident_bytes: u64,
}

/// Abstraction over the dual-MI50 fixed `PP=2` stage execution hardware.
///
/// Implemented by `MockStageBackend` (deterministic stateful CPU oracle for local testing)
/// and future `HipStageBackend` (monolithic per-stage HIP graphs over `libvegart_kernels.a`).
pub trait StageBackend: Send + Sync {
    fn vocab_size(&self) -> usize;
    fn max_slots(&self) -> u16;
    fn l1_block_capacity(&self) -> u32;
    fn kv_block_bytes_stage(&self, stage: StageId) -> usize;
    fn idx_page_bytes(&self) -> usize;
    fn gdn_snapshot_bytes(&self) -> usize;
    fn tap_snapshot_bytes(&self) -> usize;

    /// Synchronize and quiesce all in-flight compute and copy work on both stages.
    ///
    /// MUST be invoked after any stage forward/draft failure before recycling participant
    /// slot IDs or releasing physical L1 KV block pins.
    fn quiesce(&self) -> Result<()>;

    /// Execute a coalesced multi-prompt prefill batch (`1..K` sequences sharing 1 expert sweep).
    fn execute_prefill_batch(
        &self,
        slices: &[SeqExecutionSlice],
    ) -> Result<Vec<PrefillStepOutput>>;

    /// Execute a nonempty solo slice. Return the committed prefix length relative
    /// to its start and exactly the outputs for that prefix. An early return
    /// must finish device work before the caller releases unconsumed pages.
    /// Nonempty labels request a compact final row in exactly that order.
    fn execute_prefill_until(
        &self,
        slice: &SeqExecutionSlice,
        _waiting: &dyn Fn() -> bool,
        labels: &[u32],
    ) -> Result<(usize, Vec<PrefillStepOutput>)> {
        if !labels.is_empty() {
            return Err(vegart_core::VegaError::InvalidRequest("unsupported compact row".into()));
        }
        Ok((slice.tokens.len(), self.execute_prefill_batch(std::slice::from_ref(slice))?))
    }

    /// Position-aware solo prefill interruption. Backends that support it
    /// provide the committed token count relative to the slice start.
    fn execute_prefill_until_position(
        &self,
        slice: &SeqExecutionSlice,
        waiting: &dyn Fn(usize) -> bool,
        labels: &[u32],
    ) -> Result<(usize, Vec<PrefillStepOutput>)> {
        self.execute_prefill_until(slice, &|| waiting(0), labels)
    }

    /// Execute a unified decode or speculative-verify batch across `1..N` active sequences.
    fn execute_decode_batch(&self, inputs: &[DecodeSeqInput]) -> Result<Vec<DecodeSeqOutput>>;

    /// Two independent groups, with stage 0 of the second issued while
    /// stage 1 of the first runs. Both groups finish before returning.
    fn execute_decode_pipeline(&self, inputs: &[DecodeSeqInput]) -> Result<Vec<DecodeSeqOutput>> {
        self.execute_decode_batch(inputs)
    }

    /// Execute a Sarathi-style piggybacked mixed batch combining active decode/verify slices and
    /// fair-share prefill slices inside ONE shared MoE weight sweep (`VEGA_BATCH_MIXED`).
    fn execute_mixed_batch(&self, batch: &MixedBatchInput) -> Result<MixedBatchOutput>;

    /// Draft `draft_tokens_per_slot` speculative tokens for all slots in a carrier group in 1 pass.
    fn draft_dflash2_batch(&self, req: &DraftBatchInput) -> Result<DraftBatchOutput>;

    /// Reset a slot's live GDN recurrent state and DFlash2 tap ring for a cold sequence.
    fn reset_slot(&self, slot: SlotId) -> Result<()>;

    /// Snapshot a slot's exact FP32 GDN + PLE conv state (Stage 0 + Stage 1) to host bytes.
    fn snapshot_slot_gdn(&self, slot: SlotId) -> Result<Vec<u8>>;

    /// Restore a slot's exact FP32 GDN + PLE conv state from host bytes.
    fn restore_slot_gdn(&self, slot: SlotId, data: &[u8]) -> Result<()>;

    /// Snapshot a slot's compact DFlash2 context tap ring to host bytes.
    fn snapshot_slot_taps(&self, slot: SlotId) -> Result<Vec<u8>>;

    /// Restore a slot's compact DFlash2 context tap ring from host bytes.
    fn restore_slot_taps(&self, slot: SlotId, data: &[u8]) -> Result<()>;

    /// Roll back a slot's live GDN, DFlash2 tap, and partial trailing QSA `idx_pooled` page state
    /// after speculative rejection at logical token position `last_kept_pos`.
    ///
    /// Required trait method (no silent default that could drop `tail_page` restoration!).
    fn rollback_slot_state(
        &self,
        slot: SlotId,
        gdn_bytes: &[u8],
        tap_bytes: &[u8],
        tail_page: Option<(PageId, &[Vec<u8>; 2])>,
    ) -> Result<()>;

    /// Returns `true` if `DecodeSeqOutput::post_token_*` carries full host-RAM rollback blobs
    /// (`MockStageBackend`), or `false` if rollback state stays GPU-resident via ReplaySSM
    /// (`HipStageBackend`, eliminating ~134 MiB/token host allocations during decode).
    fn uses_host_rollback_snapshots(&self) -> bool {
        true
    }

    /// Device-resident exact speculative rollback when `uses_host_rollback_snapshots()` is `false`.
    /// Restores exact GDN, PLE, QSA indexer tail/dead, trailing `idx_pooled` page, and DFlash2
    /// context ring state immediately after `tokens[last_kept_idx]`.
    fn rollback_slot_device_verify(
        &self,
        slot: SlotId,
        last_kept_idx: usize,
        kept_kv_len: usize,
        last_kept_page: PageId,
    ) -> Result<()> {
        let _ = (slot, last_kept_idx, kept_kv_len, last_kept_page);
        Err(VegaError::Internal(
            "rollback_slot_device_verify called on host-snapshot backend".into(),
        ))
    }

    /// Notify a device-resident backend that `committed_tokens` (`1..=1+k`) of a decode/verify
    /// step were accepted so it can commit their DFlash2 context taps without pollution.
    fn commit_slot_device_verify(&self, slot: SlotId, committed_tokens: usize) -> Result<()> {
        let _ = (slot, committed_tokens);
        Ok(())
    }

    /// Returns `true` if this backend executes `DecodeSeqInput::gpu_sample_rows` directly on Stage 1
    /// GPU via `vegart_gpu_sample_batch` (eliminating `1 MiB/row` logits D2H + 248K CPU scans).
    fn supports_gpu_sampling(&self) -> bool {
        false
    }

    /// Narrow capability: unmasked argmax only. This never enables stochastic
    /// proposal verification or changes how grammar masks are prepared.
    fn supports_unmasked_gpu_greedy(&self) -> bool {
        false
    }

    /// Nano-specific packed masks and target-only decode batches.
    fn supports_nano_decode_policy(&self) -> bool {
        false
    }

    /// Changes at the start of each native vision encoding, so decode energy
    /// measurements can discard overlapping encoder work.
    fn nano_vision_epoch(&self) -> Option<u64> {
        None
    }

    /// Non-blocking query while a Nano text batch owns its execution lock.
    fn nano_parallel_vision_active(&self) -> bool {
        false
    }

    /// Largest token total of a sweep holding more than one sequence for which every sequence
    /// still gets the logits it gets when executed alone. `None`: numerics never depend on sweep
    /// size. Backends whose kernels switch math paths by sweep size return the bound.
    fn shared_sweep_token_cap(&self) -> Option<usize> {
        None
    }

    /// M16 Lever 3B: prompts of `min_member_tokens..=max_member_tokens` remaining tokens that this
    /// backend prefills in shared (coalesced) sweeps with every member's logits bitwise equal to
    /// its solo prefill, up to `max_batch_tokens` per batch. `None`: only
    /// `shared_sweep_token_cap` applies.
    fn coalesced_prefill_limits(&self) -> Option<CoalescedPrefillLimits> {
        None
    }

    /// Returns `true` if this backend supports split-stage overlapped PP=2 decode execution
    /// (`submit_decode_stage0` -> `bounce_and_launch_decode_stage1` -> `collect_decode_stage1`)
    /// so Stage 0 (GPU 0) on Group B overlaps with Stage 1 (GPU 1) on Group A.
    fn supports_pipelined_decode(&self) -> bool {
        false
    }

    /// Returns `true` if `BatchPiped` may overlap two disjoint decode groups across steps through
    /// the staged methods below. Unlike `supports_pipelined_decode` this does not enable
    /// interleaved prefill or `SoloPw2`. Default: `supports_pipelined_decode`.
    fn supports_pipelined_batch_decode(&self) -> bool {
        self.supports_pipelined_decode()
    }

    /// Launch Stage 0 asynchronously for a pure-decode/verify group into `replay_bank` (`0` or `1`).
    /// When `preserve_existing_stage0_backup` is `true` (used for the `B` half of `SoloPw2`),
    /// Stage 0 preserves the slot's existing pre-`A` backup instead of overwriting it.
    fn submit_decode_stage0(
        &self,
        inputs: &[DecodeSeqInput],
        replay_bank: u8,
        preserve_existing_stage0_backup: bool,
    ) -> Result<DecodeStage0Handle> {
        let _ = (inputs, replay_bank, preserve_existing_stage0_backup);
        Err(VegaError::Internal(
            "submit_decode_stage0 called on backend without pipelined decode support".into(),
        ))
    }

    /// Wait for Stage 0 `handle` to finish, bounce hidden states + Stage 0 taps to Stage 1, and
    /// launch Stage 1 (+ fused GPU sampling when eligible) asynchronously on GPU 1.
    fn bounce_and_launch_decode_stage1(
        &self,
        handle: DecodeStage0Handle,
    ) -> Result<DecodeStage1Handle> {
        let _ = handle;
        Err(VegaError::Internal(
            "bounce_and_launch_decode_stage1 called on backend without pipelined decode support"
                .into(),
        ))
    }

    /// Pre-stage the Stage 1 inputs of the Stage 0 group `handle` (the `B` half of `SoloPw2`) while
    /// another group's Stage 1 still runs, so a later `bounce_and_launch_decode_stage1(handle)`
    /// skips them. Only inputs that do not depend on the running group's outcome may be staged
    /// (step metadata, GPU sampler parameters); slot state, rollback backups and the bounced hidden
    /// states stay untouched until that outcome is known. Staged inputs are simply overwritten if
    /// `handle` is discarded. Returns `true` when inputs were staged.
    fn prestage_decode_stage1(&self, handle: &DecodeStage0Handle) -> Result<bool> {
        let _ = handle;
        Ok(false)
    }

    /// Wait for Stage 1 `handle` to complete and return the per-sequence decode outputs.
    fn collect_decode_stage1(&self, handle: DecodeStage1Handle) -> Result<Vec<DecodeSeqOutput>> {
        let _ = handle;
        Err(VegaError::Internal(
            "collect_decode_stage1 called on backend without pipelined decode support".into(),
        ))
    }

    /// Commit or roll back a verified decode group on `replay_bank` (`0` or `1`).
    /// When `defer_stage0_rollback` is `true` (while the OTHER group is running on GPU 0), Stage 1
    /// rollbacks + DFlash2 context updates execute immediately on GPU 1 while Stage 0 rollbacks are
    /// queued to run FIFO right before the next Stage 0 launch (zero GPU 0 bubble!).
    fn finalize_decode_group_verify(
        &self,
        replay_bank: u8,
        decisions: &[SlotVerifyDecision],
        defer_stage0_rollback: bool,
    ) -> Result<()> {
        let _ = (replay_bank, decisions, defer_stage0_rollback);
        Ok(())
    }

    /// Exact Stage 0 rollback helper for `SoloPw2` (`A/B` split-window sharing one `slot_id`):
    /// restores Stage 0's pre-`A` backup and replays `bank0_n_keep` tokens from bank 0 followed by
    /// optional `bank1_n_keep` tokens from bank 1.
    #[allow(clippy::too_many_arguments)]
    fn rollback_solo_pw2_stage0(
        &self,
        slot_id: SlotId,
        bank0_n_keep: usize,
        bank1_n_keep: usize,
        bank0_start_pos: usize,
        bank1_start_pos: usize,
        page_table: &[PageId],
        wait_stage0_first: bool,
    ) -> Result<()> {
        let _ = (
            slot_id,
            bank0_n_keep,
            bank1_n_keep,
            bank0_start_pos,
            bank1_start_pos,
            page_table,
            wait_stage0_first,
        );
        Ok(())
    }

    /// Synchronously flush any deferred Stage 0 rollbacks (called before draining/reaping/prefill).
    fn flush_deferred_stage0_rollbacks(&self) -> Result<()> {
        Ok(())
    }

    /// M9: queue the Stage 0 pre-step backup of `slot` for a verify step starting at `start_pos` NOW,
    /// so GPU 0 copies it while GPU 1 runs the DFlash2 context update + draft. The next
    /// `submit_decode_stage0` reuses it only if nothing touched the slot's Stage 0 state, KV pages or
    /// backup buffers in between and the step starts at exactly `start_pos` on the same page
    /// (see `backup_hoist`). Returns whether a backup was queued. Default: no-op.
    fn prestage_stage0_backup(
        &self,
        slot_id: SlotId,
        start_pos: usize,
        page_table: &[PageId],
    ) -> Result<bool> {
        let _ = (slot_id, start_pos, page_table);
        Ok(false)
    }

    /// `SoloPw2` half-B discard: restore Stage 0 to the pre-A backup + replay A's `a_committed` kept
    /// tokens (`rollback_solo_pw2_stage0`) and apply A's verify decision `dec_a`
    /// (`finalize_decode_group_verify` on bank 0, which launches the DFlash2 context update).
    /// Backends may launch the GPU 1 context update before queueing the GPU 0 rollback; the
    /// resulting state is identical.
    #[allow(clippy::too_many_arguments)]
    fn discard_solo_pw2_b(
        &self,
        slot_id: SlotId,
        a_committed: usize,
        start_pos: usize,
        a_len: usize,
        page_table: &[PageId],
        dec_a: SlotVerifyDecision,
    ) -> Result<()> {
        self.rollback_solo_pw2_stage0(
            slot_id,
            a_committed,
            0,
            start_pos,
            start_pos + a_len,
            page_table,
            true,
        )?;
        self.finalize_decode_group_verify(0, &[dec_a], false)
    }

    /// Spill one 64-token `k8v4` + paged `idx_pooled` block from Stage 0 + Stage 1 L1 VRAM to host RAM.
    fn copy_kv_block_d2h(&self, block: BlockId) -> Result<[Vec<u8>; 2]>;

    /// Restore one 64-token `k8v4` + paged `idx_pooled` block from host RAM back into Stage 0 + Stage 1 L1 VRAM.
    fn copy_kv_block_h2d(&self, block: BlockId, stage_bytes: &[Vec<u8>; 2]) -> Result<()>;

    /// Batched scatter/gather D2H spill of multiple L1 KV blocks across both stages (overlapped dual-GPU DMA).
    fn copy_kv_blocks_d2h(&self, blocks: &[BlockId]) -> Result<Vec<[Vec<u8>; 2]>> {
        let mut out = Vec::with_capacity(blocks.len());
        for &blk in blocks {
            out.push(self.copy_kv_block_d2h(blk)?);
        }
        Ok(out)
    }

    /// Batched scatter/gather H2D restore of multiple L1 KV blocks across both stages (overlapped dual-GPU DMA).
    fn copy_kv_blocks_h2d(&self, transfers: &[(BlockId, &[Vec<u8>; 2])]) -> Result<()> {
        for &(blk, stage_bytes) in transfers {
            self.copy_kv_block_h2d(blk, stage_bytes)?;
        }
        Ok(())
    }

    /// Copy the first `valid_tokens` (`1..=63`) of `src` into `dst` across both stages (partial-block CoW fork).
    fn cow_copy_partial_block(
        &self,
        src: BlockId,
        dst: BlockId,
        valid_tokens: usize,
    ) -> Result<()>;

    /// Load elastic BF16 vision projector onto Stage 0 (`~956 MiB`). Returns bytes allocated.
    fn load_elastic_vision(&self) -> Result<u64>;

    /// Unload elastic BF16 vision projector from Stage 0 to reclaim VRAM.
    fn unload_elastic_vision(&self) -> Result<()>;

    fn is_vision_loaded(&self) -> bool;

    /// Vision tower geometry if a vision projector (`mmproj`) is configured on this backend.
    fn vision_geometry(&self) -> Option<VitGeometry> {
        None
    }

    /// Only backends with independent compute, staging and scratch may opt in.
    fn supports_parallel_vision(&self) -> bool { false }

    fn encode_image_interruptible(
        &self, prepared: &PreparedImage, _cancelled: &dyn Fn() -> bool,
    ) -> Result<EncodedImage> {
        self.encode_image(prepared)
    }

    /// Encode a preprocessed CHW FP32 image into `[nx * ny, out_dim]` FP32 embeddings on GPU 0.
    fn encode_image(&self, prepared: &PreparedImage) -> Result<EncodedImage> {
        let _ = prepared;
        Err(VegaError::InvalidRequest(
            "vision encoder is not configured on this backend".into(),
        ))
    }

    fn stats(&self) -> BackendStats;

    /// GPU-event stage timings of pipelined decode (`None` when the backend does not measure them).
    fn decode_stage_timings(&self) -> Option<DecodeStageTimings> {
        None
    }

    /// Effective DFlash2 proposal calibration (`None` when the backend has no GPU drafter).
    fn draft_calibration(&self) -> Option<DraftCalibrationStatus> {
        None
    }

    /// Lock-free monotonic `(prefill_sweeps, prefill_tokens_total)` updated per micro-chunk so
    /// `/v1/status` reports smooth live prefill speed mid-chunk without contending on GPU locks.
    fn live_prefill_counters(&self) -> Option<(u64, u64)> {
        None
    }

    /// Whether `slice` can run as a step-able pipelined prefill (`begin_pipelined_prefill`) with
    /// split-stage decode turns interleaved between its micro-chunks. The micro-chunk plan is the
    /// one `execute_prefill_batch(&[slice])` uses, so prefill numerics do not change.
    fn can_interleave_prefill(&self, slice: &SeqExecutionSlice) -> bool {
        let _ = slice;
        false
    }

    /// Validate `slice`, plan its micro-chunks, and stage its per-slice metadata. Launches nothing.
    fn begin_pipelined_prefill(&self, slice: &SeqExecutionSlice) -> Result<PipelinedPrefillHandle> {
        let _ = slice;
        Err(VegaError::Internal(
            "begin_pipelined_prefill called on backend without interleaved prefill support".into(),
        ))
    }

    /// Launch Stage 0 of the next micro-chunk (asynchronously on GPU 0, behind any decode Stage 0
    /// already queued there). `S0[k + 1]` may be launched before `S1[k]` (never further ahead).
    fn launch_pipelined_prefill_stage0(&self, handle: &mut PipelinedPrefillHandle) -> Result<()> {
        let _ = handle;
        Err(VegaError::Internal(
            "launch_pipelined_prefill_stage0 called on backend without interleaved prefill support"
                .into(),
        ))
    }

    /// Hand the oldest Stage-0-complete micro-chunk to Stage 1 and launch it (asynchronously on
    /// GPU 1, behind any decode Stage 1 already queued there). Call after the interleaved decode
    /// turn is finalized so the decode's DFlash2 context update reads its own taps.
    fn launch_pipelined_prefill_stage1(&self, handle: &mut PipelinedPrefillHandle) -> Result<()> {
        let _ = handle;
        Err(VegaError::Internal(
            "launch_pipelined_prefill_stage1 called on backend without interleaved prefill support"
                .into(),
        ))
    }

    /// Wait for the last micro-chunk, complete pending checkpoints, and return the slice output
    /// (identical to `execute_prefill_batch(&[slice])[0]`).
    fn finish_pipelined_prefill(&self, handle: PipelinedPrefillHandle) -> Result<PrefillStepOutput> {
        let _ = handle;
        Err(VegaError::Internal(
            "finish_pipelined_prefill called on backend without interleaved prefill support".into(),
        ))
    }

    /// Drain and discard an unfinished pipelined prefill (the slot's state is partial afterwards
    /// and must be reset or restored before reuse).
    fn abort_pipelined_prefill(&self, handle: PipelinedPrefillHandle) -> Result<()> {
        let _ = handle;
        Ok(())
    }

    /// Re-admit a parked idle `slot` whose live GDN + PLE + QSA-tail + tap state still equals the
    /// checkpoint it was parked at, without any GDN H2D. Clears per-slot verify bookkeeping and
    /// draft-ring state exactly like `restore_slot_gdn`. `expected_gdn` (the checkpoint's bytes)
    /// lets a backend verify or re-derive host-side slot metadata. Any `Err` makes the caller fall
    /// back to a full `restore_slot_gdn` / `restore_slot_taps`.
    fn readmit_parked_slot(&self, slot: SlotId, expected_gdn: Option<&[u8]>) -> Result<()> {
        let _ = (slot, expected_gdn);
        Err(VegaError::Internal(
            "readmit_parked_slot is not supported by this backend".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::{
        VEGA_VERIFY_STAT_ACCEPTED, VEGA_VERIFY_STAT_SIBLING_RANK2, VEGA_VERIFY_STAT_VALID,
        VegaSpecVerifyStats,
    };

    #[test]
    fn verify_stats_require_the_valid_flag() {
        let mut raw = VegaSpecVerifyStats {
            overlap_sum: 0.5,
            p_mass_q_top1: 0.25,
            p_mass_q_top2: 0.5,
            p_mass_q_top3: 0.75,
            q_top1_mass: 0.625,
            p_mass_q_support: 0.875,
            flags: VEGA_VERIFY_STAT_ACCEPTED,
            reserved: 0,
            cf_overlap: [0.375; crate::ffi::VERIFY_CF_ALTS],
        };
        // A zeroed or non-verified row never reports stats, whatever else it holds.
        assert_eq!(GpuVerifyStats::from_ffi(&VegaSpecVerifyStats::default()), None);
        assert_eq!(GpuVerifyStats::from_ffi(&raw), None);

        raw.flags = VEGA_VERIFY_STAT_VALID | VEGA_VERIFY_STAT_SIBLING_RANK2;
        let vs = GpuVerifyStats::from_ffi(&raw).unwrap();
        assert!(!vs.accepted && vs.sibling_hit_rank2 && !vs.sibling_hit_rank3);
        assert_eq!(
            (vs.overlap, vs.p_mass_q_top1, vs.p_mass_q_top2, vs.p_mass_q_top3),
            (0.5, 0.25, 0.5, 0.75)
        );
        assert_eq!((vs.q_top1_mass, vs.p_mass_q_support), (0.625, 0.875));
        assert_eq!(vs.cf_overlap, [0.375; crate::ffi::VERIFY_CF_ALTS]);
    }

    #[test]
    fn idle_drain_clips_overlap_and_reconciles_host_and_gpu_time() {
        let mut d = PrefillDrainTimings::default();
        let s = PrefillSliceTiming {
            wall_ms: 113.0, s0_ms: 60.0, s0_gap_ms: 5.0, s1_tail_ms: 10.0,
            chunks: 4, ..Default::default()
        };
        let mut t = LaneTimeline {
            setup_ms: 5.0, final_submit_ms: 100.0, deferred: 1,
            spans: vec![
                (LaneWork::Checkpoint, 2.0, 4.0),
                (LaneWork::EarlierWait, 58.0, 74.0),
                (LaneWork::Checkpoint, 74.0, 78.0),
                (LaneWork::PenultimateWait, 79.0, 96.0),
                (LaneWork::Checkpoint, 102.0, 108.0),
            ],
        };
        d.record(&s, &t);
        assert_eq!((d.slices, d.deferred_checkpoints), (1, 1));
        assert_eq!((d.earlier_wait_ms, d.penultimate_wait_ms), (4.0, 17.0));
        assert_eq!((d.checkpoint_ms, d.checkpoint_total_ms), (4.0, 12.0));
        assert_eq!((d.handoff_ms, d.finish_ms, d.residual_ms), (5.0, 3.0, 38.0));
        t.final_submit_ms = 69.0;
        d.record(&s, &t);
        assert_eq!(d.handoff_ms, 5.0);
        assert_eq!(d.residual_ms, d.setup_ms + d.earlier_wait_ms + d.penultimate_wait_ms
            + d.checkpoint_ms + d.handoff_ms + d.finish_ms);
        t.final_submit_ms = f64::NAN;
        d.record(&s, &t);
        assert_eq!(d.slices, 2);
    }

    #[test]
    fn prefill_timings_bucket_by_chunk_len_and_keep_whole_slices() {
        assert_eq!(PrefillStageTimings::bucket(1), 0);
        assert_eq!(PrefillStageTimings::bucket(128), 0);
        assert_eq!(PrefillStageTimings::bucket(256), 1);
        assert_eq!(PrefillStageTimings::bucket(1024), 4);
        assert_eq!(PrefillStageTimings::bucket(1025), 5);
        let mut t = PrefillStageTimings::default();
        t.record_s0(1024, 80.0, None);
        t.record_s0(1024, 82.0, Some(3.0));
        t.record_s1(256, 30.0, Some(f64::NAN));
        t.record_s0(512, f64::NAN, None);
        let b = t.by_chunk_len[4];
        assert_eq!((b.s0_chunks, b.s0_tokens, b.s0_ms), (2, 2048, 162.0));
        assert_eq!(b.s0_gap, TimingBucket { count: 1, sum_ms: 3.0 });
        assert_eq!(t.by_chunk_len[1].s1_chunks, 1);
        assert_eq!(t.by_chunk_len[1].s1_gap.count, 0);
        assert_eq!(t.by_chunk_len[3].s0_chunks, 0);

        let mut s = PrefillSliceTiming {
            tokens: 8192,
            chunks: 9,
            wall_ms: 794.0,
            s0_ms: 659.0,
            s1_ms: 640.0,
            s0_gap_ms: 90.0,
            s1_gap_ms: 120.0,
            s1_tail_ms: 30.0,
        };
        t.record_slice(&s);
        s.wall_ms = f64::NAN;
        t.record_slice(&s);
        assert_eq!((t.slices, t.slice_tokens, t.slice_chunks), (1, 8192, 9));
        assert_eq!((t.slice_wall_ms, t.slice_s0_ms, t.slice_s1_tail_ms), (794.0, 659.0, 30.0));
    }

    #[test]
    fn stage_timings_bucket_by_window_width() {
        let mut t = DecodeStageTimings::default();
        t.record_stage0(1, 10.0);
        t.record_stage0(8, 12.0);
        t.record_stage0(8, 14.0);
        t.record_stage1(4, 9.0);
        // Out-of-range widths and invalid samples are dropped.
        t.record_stage0(0, 1.0);
        t.record_stage0(33, 1.0);
        t.record_stage1(16, 20.0);
        t.record_stage1(4, f64::NAN);
        t.record_stage1(4, -1.0);
        t.record_dflash2_draft(3.5);
        t.record_dflash2_draft(f64::INFINITY);

        assert_eq!(t.stage0_ms_by_t[0], TimingBucket { count: 1, sum_ms: 10.0 });
        assert_eq!(t.stage0_ms_by_t[7].count, 2);
        assert_eq!(t.stage0_ms_by_t[7].mean_ms(), Some(13.0));
        assert_eq!(t.stage1_ms_by_t[3], TimingBucket { count: 1, sum_ms: 9.0 });
        assert_eq!(t.stage1_ms_by_t[15], TimingBucket { count: 1, sum_ms: 20.0 });
        assert_eq!(t.stage0_ms_by_t.iter().map(|b| b.count).sum::<u64>(), 3);
        assert_eq!((t.dflash2_draft_count, t.dflash2_draft_ms_sum), (1, 3.5));
        assert_eq!(TimingBucket::default().mean_ms(), None);
    }
}
