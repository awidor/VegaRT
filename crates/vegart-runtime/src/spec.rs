use std::collections::HashSet;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::board_energy::BoardEnergyMeter;
use crate::nano_mtp::{CostWindow, NanoCostPolicy, NanoMtpCostStats, Observation};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vegart_cache::HiCache;
use vegart_core::config::SpeculativeConfig;
use vegart_core::ids::TOKENS_PER_PAGE;
use vegart_core::sampling::{
    GrammarBitmask, SampledToken, SamplingParams, guard_no_nan_inf, verify_speculative_tokens,
};
use vegart_core::{Result, SeqId, TokenId, VegaError};
use vegart_hip::backend::{
    DecodeStage0Handle, DecodeStage1Handle, DecodeStageTimings, DraftBatchInput,
    DraftCalibrationStatus, DraftProposal, DraftSlotRequest, GpuDraftVerify, GpuSampledRow,
    SlotVerifyDecision, TimingBucket,
};
use vegart_hip::ffi::{VERIFY_CF_ALTS, VERIFY_CF_REL_TEMPS};
use vegart_hip::{DecodeSeqInput, DecodeSeqOutput, GpuRowSampleRequest, StageBackend};

/// Number of relative draft temperatures in the counterfactual verify grid.
const VERIFY_CF_TEMPS: usize = VERIFY_CF_REL_TEMPS.len();

fn cf_rel_temps() -> [f32; VERIFY_CF_TEMPS] {
    VERIFY_CF_REL_TEMPS
}

fn batch_draft_k_override() -> Option<usize> {
    static OVR: OnceLock<Option<usize>> = OnceLock::new();
    *OVR.get_or_init(|| {
        std::env::var("VEGART_BATCH_DRAFT_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
    })
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SplitOverride {
    Default,
    Adaptive,
    Fixed(usize),
}

#[derive(Copy, Clone, Debug)]
struct SpecTuningOverrides {
    solo_window_len: Option<usize>,
    solo_split_a: SplitOverride,
    solo_pw2: Option<bool>,
}

/// File identity used to skip re-parsing an unchanged `VEGART_SPEC_TUNING_FILE`.
type TuningFileStamp = (std::time::SystemTime, u64);

/// `VEGART_SPEC_TUNING_FILE` cache: the file is `stat`-ed at most every 500 ms and re-parsed only
/// when its mtime or length changes, so the per-step lookup is a clock read and a mutex.
struct SpecTuningCache {
    next_check: Instant,
    stamp: Option<TuningFileStamp>,
    value: SpecTuningOverrides,
}

fn parse_spec_tuning(text: &str, defaults: SpecTuningOverrides) -> SpecTuningOverrides {
    let mut out = defaults;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let v = v.trim();
        match k.trim() {
            "solo_window_len" => {
                out.solo_window_len = v.parse::<usize>().ok().filter(|&n| (1..=7).contains(&n));
            }
            "solo_split_a" => {
                out.solo_split_a = match v {
                    "default" => SplitOverride::Default,
                    "adaptive" => SplitOverride::Adaptive,
                    _ => v
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n >= 1)
                        .map_or(SplitOverride::Default, SplitOverride::Fixed),
                };
            }
            "solo_pw2" => {
                out.solo_pw2 = match v {
                    "0" | "false" => Some(false),
                    "1" | "true" => Some(true),
                    _ => None,
                };
            }
            _ => {}
        }
    }
    out
}

fn spec_tuning_overrides() -> SpecTuningOverrides {
    static TUNE_PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static ENV_DEFAULTS: OnceLock<SpecTuningOverrides> = OnceLock::new();
    static CACHE: std::sync::Mutex<Option<SpecTuningCache>> = std::sync::Mutex::new(None);
    let defaults = *ENV_DEFAULTS.get_or_init(|| {
        let solo_window_len = std::env::var("VEGART_SOLO_WINDOW_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&k| (1..=7).contains(&k));
        let solo_split_a = match std::env::var("VEGART_SOLO_SPLIT_A").ok().as_deref() {
            Some("adaptive") => SplitOverride::Adaptive,
            Some(v) => v
                .parse::<usize>()
                .ok()
                .filter(|&k| k >= 1)
                .map_or(SplitOverride::Default, SplitOverride::Fixed),
            None => SplitOverride::Default,
        };
        SpecTuningOverrides {
            solo_window_len,
            solo_split_a,
            solo_pw2: None,
        }
    });
    let Some(path) = TUNE_PATH
        .get_or_init(|| {
            std::env::var_os("VEGART_SPEC_TUNING_FILE")
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from)
        })
        .as_ref()
    else {
        return defaults;
    };
    let now = Instant::now();
    let mut guard = CACHE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(c) = guard.as_ref().filter(|c| now < c.next_check) {
        return c.value;
    }
    let stamp = std::fs::metadata(path)
        .ok()
        .map(|m| (m.modified().unwrap_or(std::time::UNIX_EPOCH), m.len()));
    let value = match (guard.as_ref(), stamp) {
        (Some(c), Some(s)) if c.stamp == Some(s) => c.value,
        (_, Some(_)) => std::fs::read_to_string(path)
            .map_or(defaults, |text| parse_spec_tuning(&text, defaults)),
        (_, None) => defaults,
    };
    *guard = Some(SpecTuningCache {
        next_check: now + std::time::Duration::from_millis(500),
        stamp,
        value,
    });
    value
}

/// Bookkeeping for the carrier group currently executing Stage 0 on GPU 0 while Stage 1 on GPU 1
/// executes/verifies the partner group (zero-bubble 2-group `BatchPiped` steady state).
#[derive(Debug)]
struct InFlightDecodeGroup {
    seq_ids: Vec<SeqId>,
    prepared: PreparedDecodeBatch,
    stage0_handle: DecodeStage0Handle,
}

/// One single-window decode turn split across both pipeline stages so it runs in the gaps of an
/// in-flight pipelined prefill (`PP=2` gap filling): Stage 0 queues on GPU 0 between two prefill
/// micro-chunks and Stage 1 on GPU 1 between the previous and the next one.
#[derive(Debug)]
pub(crate) struct InterleavedDecodeTurn {
    prepared: PreparedDecodeBatch,
    stage1: Option<DecodeStage1Handle>,
}

impl InterleavedDecodeTurn {
    /// Whether a decode batch was actually launched (false when no decoder was runnable).
    pub(crate) fn is_launched(&self) -> bool {
        self.stage1.is_some()
    }
}

use crate::grammar_trait::{GrammarConstraint, GrammarStatus};
use crate::sequence::{
    FinishReason, GeneratedTokenEvent, Sequence, SequenceEvent, SequencePhase, SoloWindowTier,
    SoloWindowTransition,
};

/// Strict Rust enum modeling the unified speculative execution mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecMode {
    Idle,
    /// Single active sequence with standard speculative window (`solo_pw2 = false`).
    SoloStandard { window_len: usize },
    /// Single active sequence: intra-request `A/B` adaptive split-window + bonus-fork `B`
    /// + fast GDN snapshot rollback + optional token-conditioned / rank-2 fork-B.
    SoloPw2 {
        window_len: usize,
        split_a: usize,
        split_b: usize,
        rank2_fork_b: bool,
    },
    /// `2..=N` active sequences: 2-group pipelined continuous batching with a single batched
    /// multi-slot DFlash2 draft pass per carrier group feeding `T=8..12` verify windows.
    BatchPiped {
        group_a_slots: usize,
        group_b_slots: usize,
        draft_per_slot: usize,
    },
    /// Sarathi-style piggybacked mixed batch: active decode/verify windows share a single MoE
    /// weight sweep alongside fair-share prefill slices (`VEGA_BATCH_MIXED`).
    MixedBatch {
        decode_slots: usize,
        draft_per_slot: usize,
    },
}

/// Draft depths tracked by [`SpecTelemetry`] (depth `k` = the `k`-th draft token of a window).
pub const SPEC_TELEMETRY_DEPTHS: usize = 8;
/// `SoloPw2` half-A reject positions tracked by [`SpecTelemetry::solo_pw2_a_reject_pos`].
pub const SOLO_PW2_A_REJECT_BINS: usize = 5;
/// Longest gap between two step starts still counted as one decode step period.
pub const STEP_PERIOD_MAX_MS: f64 = 250.0;

/// Decode step kinds whose start-to-start period [`SpecTelemetry`] tracks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum StepPeriodKind {
    SoloPw2,
    BatchPiped,
}

/// Device Leviathan verify stats of the GPU rows that verified drafts at one depth (only rows
/// the verification actually reached, i.e. every earlier draft of the window was accepted).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VerifyDepthStats {
    pub rows: u64,
    pub accepted: u64,
    /// Sum over rows of `sum_x min(p, q)` (the exact per-row acceptance probability).
    pub overlap_sum: f64,
    /// Sums over rows of the target `p` mass on q's rank-1 / rank-1..2 / rank-1..3 tokens.
    pub p_mass_q_top1_sum: f64,
    pub p_mass_q_top2_sum: f64,
    pub p_mass_q_top3_sum: f64,
    /// Sum over rows of the proposal `q` mass on q's rank-1 token (vs `p_mass_q_top1_sum`:
    /// larger = q over-confident at this depth, smaller = under-confident).
    #[serde(default)]
    pub q_top1_mass_sum: f64,
    /// Sum over rows of the target `p` mass on q's support (ceiling of `overlap_sum` for any
    /// reweighting of the same 16 candidates).
    #[serde(default)]
    pub p_mass_q_support_sum: f64,
    /// Sums over rows of the counterfactual `sum min(p, q')` (`cf_rel_temps`: `[2 * i]` the stored
    /// q re-tempered to `T_draft * cf_rel_temps[i]`, `[2 * i + 1]` also cut at the row's `top_p`).
    #[serde(default)]
    pub cf_overlap_sum: [f64; VERIFY_CF_ALTS],
    /// Rejected rows whose residual token was q's best / second-best non-draft candidate.
    pub sibling_hit_rank2: u64,
    pub sibling_hit_rank3: u64,
}

/// Speculative decode telemetry (`/v1/status` `spec.telemetry`). Pure observation: none of it
/// feeds back into sampling except the per-sequence window tier (which only changes how many
/// drafts are verified per step, never the target distribution).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpecTelemetry {
    /// Windows whose verification reached draft depth `k` (all drafts `< k` accepted).
    pub draft_depth_reached: [u64; SPEC_TELEMETRY_DEPTHS],
    /// Windows that accepted draft depth `k`.
    pub draft_depth_accepted: [u64; SPEC_TELEMETRY_DEPTHS],
    /// Device verify stats by draft depth (GPU Leviathan rows only).
    pub verify_by_depth: [VerifyDepthStats; SPEC_TELEMETRY_DEPTHS],
    /// Relative draft temperatures of `verify_by_depth[*].cf_overlap_sum` (constant grid).
    #[serde(default = "cf_rel_temps")]
    pub cf_rel_temps: [f32; VERIFY_CF_TEMPS],
    /// `SoloPw2` windows whose half A rejected at draft position `i` (last bin: `>= 4`).
    pub solo_pw2_a_reject_pos: [u64; SOLO_PW2_A_REJECT_BINS],
    /// `SoloPw2` half-B launches that were used (A fully accepted) or discarded.
    pub solo_pw2_b_used: u64,
    pub solo_pw2_b_wasted: u64,
    /// `SoloPw2` half-B Stage 1 inputs pre-staged while Stage 1(A) ran.
    pub solo_pw2_b_prestaged: u64,
    /// Host time from Stage 1(A) results to Stage 1(B) launched (verify A + commit A + launch B).
    pub solo_pw2_b_launch_gap: TimingBucket,
    /// Host wall time between consecutive `SoloPw2` step starts, i.e. the solo decode step period
    /// (gaps above [`STEP_PERIOD_MAX_MS`], such as idle time or a prefill in between, are skipped).
    pub solo_pw2_step_period: TimingBucket,
    /// Host wall time between consecutive `BatchPiped` group steps (same gap rule).
    pub batch_piped_step_period: TimingBucket,
    /// `SoloPw2` steps by window tier, and tier changes.
    pub solo_window_narrow_steps: u64,
    pub solo_window_wide_steps: u64,
    pub solo_window_promotions: u64,
    pub solo_window_demotions: u64,
    /// GPU-event stage timings (`stage0_ms_by_t`, `stage1_ms_by_t`, `dflash2_draft_ms_*`) from the
    /// backend, merged in by the executor.
    #[serde(flatten)]
    pub stage: DecodeStageTimings,
}

impl Default for SpecTelemetry {
    fn default() -> Self {
        Self {
            draft_depth_reached: [0; SPEC_TELEMETRY_DEPTHS],
            draft_depth_accepted: [0; SPEC_TELEMETRY_DEPTHS],
            verify_by_depth: Default::default(),
            cf_rel_temps: cf_rel_temps(),
            solo_pw2_a_reject_pos: [0; SOLO_PW2_A_REJECT_BINS],
            solo_pw2_b_used: 0,
            solo_pw2_b_wasted: 0,
            solo_pw2_b_prestaged: 0,
            solo_pw2_b_launch_gap: TimingBucket::default(),
            solo_pw2_step_period: TimingBucket::default(),
            batch_piped_step_period: TimingBucket::default(),
            solo_window_narrow_steps: 0,
            solo_window_wide_steps: 0,
            solo_window_promotions: 0,
            solo_window_demotions: 0,
            stage: DecodeStageTimings::default(),
        }
    }
}

impl SpecTelemetry {
    /// Per-depth accounting for one verified window: depth `k` is reached when every draft before
    /// it was accepted.
    fn record_window(&mut self, accepted: usize, drafted: usize) {
        let reached = drafted.min(accepted + 1);
        for n in self.draft_depth_reached.iter_mut().take(reached) {
            *n += 1;
        }
        for n in self.draft_depth_accepted.iter_mut().take(accepted.min(drafted)) {
            *n += 1;
        }
    }

    /// Aggregate the device verify stats of the first `reached` rows of `rows`, where row `i`
    /// verified the draft at depth `first_depth + i`.
    fn record_verify_rows(&mut self, rows: &[GpuSampledRow], first_depth: usize, reached: usize) {
        for (i, row) in rows.iter().take(reached).enumerate() {
            let Some(vs) = row.verify_stats else {
                continue;
            };
            let Some(d) = self.verify_by_depth.get_mut(first_depth + i) else {
                break;
            };
            d.rows += 1;
            d.accepted += u64::from(vs.accepted);
            d.overlap_sum += f64::from(vs.overlap);
            d.p_mass_q_top1_sum += f64::from(vs.p_mass_q_top1);
            d.p_mass_q_top2_sum += f64::from(vs.p_mass_q_top2);
            d.p_mass_q_top3_sum += f64::from(vs.p_mass_q_top3);
            d.q_top1_mass_sum += f64::from(vs.q_top1_mass);
            d.p_mass_q_support_sum += f64::from(vs.p_mass_q_support);
            for (s, &x) in d.cf_overlap_sum.iter_mut().zip(&vs.cf_overlap) {
                *s += f64::from(x);
            }
            d.sibling_hit_rank2 += u64::from(vs.sibling_hit_rank2);
            d.sibling_hit_rank3 += u64::from(vs.sibling_hit_rank3);
        }
    }
}

/// Telemetry counters for speculative execution, adaptive backoff, and verified grammar jump-forward.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpecStats {
    pub mode: ExecMode,
    pub solo_steps: u64,
    pub batch_steps: u64,
    /// Adaptive target-only Nano sweeps. Counted in batch_steps as well.
    #[serde(default)]
    pub nano_target_only_steps: u64,
    pub mixed_steps: u64,
    pub mode_transitions: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub rollbacks: u64,
    pub grammar_ff_tokens_accepted: u64,
    pub backoff_skips: u64,
    #[serde(default)]
    pub nano_mtp_costs: NanoMtpCostStats,
    pub token1_after_restore_drafted: u64,
    pub token1_after_restore_accepted: u64,
    pub acceptance_rate_ema: f64,
    #[serde(default)]
    pub telemetry: SpecTelemetry,
    /// Effective DFlash2 proposal calibration (from the backend; `None` without a GPU drafter).
    #[serde(default)]
    pub draft_calibration: Option<DraftCalibrationStatus>,
}

impl Default for SpecStats {
    fn default() -> Self {
        Self {
            mode: ExecMode::Idle,
            solo_steps: 0,
            batch_steps: 0,
            nano_target_only_steps: 0,
            mixed_steps: 0,
            mode_transitions: 0,
            drafted_tokens: 0,
            accepted_tokens: 0,
            rollbacks: 0,
            grammar_ff_tokens_accepted: 0,
            backoff_skips: 0,
            nano_mtp_costs: NanoMtpCostStats::default(),
            token1_after_restore_drafted: 0,
            token1_after_restore_accepted: 0,
            acceptance_rate_ema: 0.75,
            telemetry: SpecTelemetry::default(),
            draft_calibration: None,
        }
    }
}

/// `(ttft_secs_if_first_token, itl_secs_if_subsequent_token)` latency observation.
pub type LatencySample = (Option<f64>, Option<f64>);

/// Outcome of one pure-decode step so `StageExecutor` can accurately report progress and handle OOM.
#[derive(Clone, Debug, Default)]
pub struct StepDecodeOutcome {
    pub committed_tokens: usize,
    pub had_terminal_events: bool,
    pub deferred_due_to_oom: bool,
    pub deferred_indices: Vec<usize>,
    /// Latency samples observed for each emitted token.
    pub latency_samples: Vec<LatencySample>,
}

/// Prepared decode / speculative-verify carrier batch ready to execute either standalone
/// (`execute_decode_batch`) or piggybacked inside a Sarathi mixed batch (`execute_mixed_batch`).
#[derive(Debug)]
pub(crate) struct PreparedDecodeBatch {
    pub runnable_indices: Vec<usize>,
    pub inputs: Vec<DecodeSeqInput>,
    pub pre_step_pos: Vec<usize>,
    pub drafted_per_seq: Vec<Vec<TokenId>>,
    /// Per-sequence flag indicating `drafted_per_seq[i]` came from verified `llguidance` jump-forward.
    pub is_grammar_ff: Vec<bool>,
    /// Precomputed position-0 grammar mask reused during commit/verify (avoids duplicate `compute_mask`!).
    pub precomputed_mask0: Vec<Option<GrammarBitmask>>,
    pub is_speculative: bool,
    pub is_solo_spec: bool,
    pub had_terminal_events: bool,
    pub deferred_due_to_oom: bool,
    pub deferred_indices: Vec<usize>,
    cost_window: Option<CostWindow>,
}

impl PreparedDecodeBatch {
    fn empty() -> Self {
        Self {
            runnable_indices: Vec::new(),
            inputs: Vec::new(),
            pre_step_pos: Vec::new(),
            drafted_per_seq: Vec::new(),
            is_grammar_ff: Vec::new(),
            precomputed_mask0: Vec::new(),
            is_speculative: true,
            is_solo_spec: false,
            had_terminal_events: false,
            deferred_due_to_oom: false,
            deferred_indices: Vec::new(),
            cost_window: None,
        }
    }

    fn into_empty_outcome(self) -> StepDecodeOutcome {
        StepDecodeOutcome {
            committed_tokens: 0,
            had_terminal_events: self.had_terminal_events,
            deferred_due_to_oom: self.deferred_due_to_oom,
            deferred_indices: self.deferred_indices,
            latency_samples: Vec::new(),
        }
    }

    pub(crate) fn total_tokens(&self) -> usize {
        self.inputs.iter().map(|i| i.tokens.len()).sum()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.inputs.is_empty()
    }
}

/// Unified speculative decoding controller driving solo `pw=2`, batched multi-slot DFlash2,
/// per-sequence adaptive backoff, verified `llguidance` jump-forward, and Sarathi mixed verify.
#[derive(Debug)]
pub struct SpecController {
    cfg: SpeculativeConfig,
    enable_grammar_jump_forward: bool,
    mode: ExecMode,
    solo_window_len: usize,
    in_flight_decode: Option<InFlightDecodeGroup>,
    stats: SpecStats,
    /// Kind and host start time of the last decode step (step period telemetry).
    last_step_start: Option<(StepPeriodKind, Instant)>,
    nano_cost_metrics: bool,
    nano_cost_policy: NanoCostPolicy,
    nano_energy: Option<BoardEnergyMeter>,
    image_work: Option<Arc<AtomicUsize>>,
}

impl SpecController {
    pub fn new(cfg: SpeculativeConfig) -> Self {
        let solo_window_len = cfg.solo_draft_tokens;
        let high_probe_period = cfg.nemo_mtp_high_acceptance_probe_period;
        Self {
            cfg,
            enable_grammar_jump_forward: true,
            mode: ExecMode::Idle,
            solo_window_len,
            in_flight_decode: None,
            stats: SpecStats::default(),
            last_step_start: None,
            nano_cost_metrics: false,
            nano_cost_policy: NanoCostPolicy::with_high_probe_period(high_probe_period),
            nano_energy: None,
            image_work: None,
        }
    }

    /// Record the period since the previous step start of the same kind (if within
    /// [`STEP_PERIOD_MAX_MS`]) and remember this step's start.
    fn note_step_start(&mut self, kind: StepPeriodKind) {
        let now = Instant::now();
        if let Some((prev_kind, prev)) = self.last_step_start {
            let ms = now.duration_since(prev).as_secs_f64() * 1e3;
            if prev_kind == kind && ms <= STEP_PERIOD_MAX_MS {
                let t = &mut self.stats.telemetry;
                match kind {
                    StepPeriodKind::SoloPw2 => t.solo_pw2_step_period.record(ms),
                    StepPeriodKind::BatchPiped => t.batch_piped_step_period.record(ms),
                }
            }
        }
        self.last_step_start = Some((kind, now));
    }

    pub fn with_grammar_jump_forward(mut self, enabled: bool) -> Self {
        self.enable_grammar_jump_forward = enabled;
        self
    }

    pub(crate) fn with_nano_mtp_costs(mut self, enabled: bool, image_work: Arc<AtomicUsize>) -> Self {
        self.nano_cost_metrics = enabled;
        self.image_work = Some(image_work);
        if enabled && self.cfg.nemo_mtp_energy_feedback {
            self.nano_energy = BoardEnergyMeter::discover();
            self.stats.nano_mtp_costs.energy_meter_available = self.nano_energy.is_some();
        }
        self
    }

    fn no_image_work(&self) -> bool {
        self.image_work.as_ref().is_none_or(|work| work.load(Ordering::Acquire) == 0)
    }

    pub(crate) fn note_immediate_first_decode(&mut self) {
        self.stats.nano_mtp_costs.immediate_first_decodes += 1;
    }

    pub(crate) fn pause_nano_cost_energy(&mut self) {
        if let Some(meter) = &self.nano_energy {
            meter.set_active(false);
            self.nano_cost_policy.reset_energy();
        }
    }

    fn reset_nano_cost(&mut self) {
        if self.cfg.uses_nemo_mtp_costs() {
            self.nano_cost_policy.reset();
            self.pause_nano_cost_energy();
        }
    }

    pub fn mode(&self) -> ExecMode {
        self.mode
    }

    pub fn has_in_flight_decode(&self) -> bool {
        self.in_flight_decode.is_some()
    }

    /// Discard any in-flight overlapped Stage 0 decode group on engine shutdown/abort,
    /// quiescing hardware before slots or L1 pins are recycled.
    pub fn abort_in_flight_decode(&mut self, backend: &dyn StageBackend) {
        if self.in_flight_decode.take().is_some() {
            let _ = backend.quiesce();
        }
    }

    /// Drain any in-flight overlapped Stage 0 decode group (completing its Stage 1 pass,
    /// committing/rolling back verified tokens, and flushing all deferred Stage 0 rollbacks)
    /// before mode transitions, reaping, preemption, or prefill.
    pub fn drain_in_flight_decode(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
    ) -> Result<StepDecodeOutcome> {
        let Some(mut inflight) = self.in_flight_decode.take() else {
            backend.flush_deferred_stage0_rollbacks()?;
            return Ok(StepDecodeOutcome::default());
        };
        remap_prepared_indices(&inflight.seq_ids, active, &mut inflight.prepared).inspect_err(
            |_| {
                let _ = backend.quiesce();
            },
        )?;
        let bank = inflight.stage0_handle.replay_bank;
        let s1_handle = match backend.bounce_and_launch_decode_stage1(inflight.stage0_handle) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                for &idx in &inflight.prepared.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage1 launch error: {e}"));
                }
                return Err(e);
            }
        };
        let outputs = match backend.collect_decode_stage1(s1_handle) {
            Ok(out) => out,
            Err(e) => {
                let _ = backend.quiesce();
                for &idx in &inflight.prepared.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage1 collect error: {e}"));
                }
                return Err(e);
            }
        };
        if let Err(e) = validate_decode_outputs(&inflight.prepared.inputs, &outputs, backend) {
            let _ = backend.quiesce();
            for &idx in &inflight.prepared.runnable_indices {
                active[idx].emit_error(e.to_string());
            }
            return Err(e);
        }
        let outcome = self.finish_spec_group_inner(
            backend,
            hicache,
            active,
            inflight.prepared,
            &outputs,
            Some((bank, false)),
        )?;
        backend.flush_deferred_stage0_rollbacks()?;
        Ok(outcome)
    }

    pub fn stats(&self) -> SpecStats {
        let mut s = self.stats.clone();
        s.mode = self.mode;
        s
    }

    fn set_mode(&mut self, next: ExecMode) {
        let discriminant_changed =
            std::mem::discriminant(&self.mode) != std::mem::discriminant(&next);
        if discriminant_changed && self.mode != ExecMode::Idle && next != ExecMode::Idle {
            self.stats.mode_transitions += 1;
        }
        self.mode = next;
    }

    /// Effective `SoloPw2` tier of `seq`: greedy sequences and non-adaptive configs run wide.
    fn solo_window_tier(&self, seq: &Sequence) -> SoloWindowTier {
        if seq.sampling.is_greedy() || !self.cfg.solo_window.adaptive {
            SoloWindowTier::Wide
        } else {
            seq.solo_window.tier
        }
    }

    /// `(window_len, split_a)` of a `SoloPw2` tier, clamped to the configured draft bounds.
    fn solo_tier_window(&self, tier: SoloWindowTier) -> (usize, usize) {
        let sw = &self.cfg.solo_window;
        let (w, a) = match tier {
            SoloWindowTier::Narrow => (sw.narrow_window, sw.narrow_split_a),
            SoloWindowTier::Wide => (sw.wide_window, sw.wide_split_a),
        };
        let cap = self.cfg.max_draft_tokens.min(7).max(self.cfg.min_draft_tokens);
        let w = w.clamp(self.cfg.min_draft_tokens, cap).clamp(1, 7);
        (w, a.min(w.saturating_sub(1)).max(1))
    }

    fn update_pure_decode_mode(&mut self, active: &[Sequence], decoding_indices: &[usize]) {
        let next = match decoding_indices.len() {
            0 => ExecMode::Idle,
            1 => {
                let tune = spec_tuning_overrides();
                let use_pw2 = tune.solo_pw2.unwrap_or(self.cfg.solo_pw2);
                if use_pw2 {
                    let tier = self.solo_window_tier(&active[decoding_indices[0]]);
                    let (tier_w, tier_a) = self.solo_tier_window(tier);
                    let w = tune.solo_window_len.unwrap_or(tier_w).clamp(1, 7);
                    let split_a = match tune.solo_split_a {
                        SplitOverride::Default if tune.solo_window_len.is_none() => tier_a,
                        SplitOverride::Default => (w / 2).max(1),
                        SplitOverride::Adaptive => {
                            if self.stats.acceptance_rate_ema < 0.62 {
                                2.min(w.saturating_sub(1)).max(1)
                            } else {
                                (w / 2).max(1)
                            }
                        }
                        SplitOverride::Fixed(k) => k.min(w.saturating_sub(1)).max(1),
                    };
                    let split_b = w.saturating_sub(split_a);
                    ExecMode::SoloPw2 {
                        window_len: w,
                        split_a,
                        split_b,
                        // Rank-2 fork-B is not implemented: half B always continues the top-1
                        // draft path, whatever `solo_rank2_fork_b` says.
                        rank2_fork_b: false,
                    }
                } else {
                    ExecMode::SoloStandard {
                        window_len: tune
                            .solo_window_len
                            .unwrap_or(self.solo_window_len)
                            .clamp(1, 7),
                    }
                }
            }
            n => {
                // Split `n >= 2` decoders into two balanced carrier groups (`group_a`, `group_b`)
                // so Stage 0 (GPU 0) on Group B overlaps 100% with Stage 1 (GPU 1) on Group A
                // (2x concurrent GPU utilization with zero pipeline bubble!).
                let group_a_slots = n / 2;
                let group_b_slots = n - group_a_slots;
                let draft_per_slot = if let Some(ovr) = batch_draft_k_override() {
                    ovr.min(7)
                } else {
                    let target_k = match n {
                        2 => 5,
                        3..=8 => 3,
                        9..=12 => 1,
                        _ => 0,
                    };
                    self.cfg.batch_draft_tokens_per_slot.min(target_k)
                };
                ExecMode::BatchPiped {
                    group_a_slots,
                    group_b_slots,
                    draft_per_slot,
                }
            }
        };
        self.set_mode(next);
    }

    /// Prepare and launch one interleaved decode turn: every runnable, non-cancelled decoder in ONE
    /// carrier group (bank 0) with a single verify window (`SoloPw2` A/B splitting is paused while
    /// a prefill shares the pipeline). Stage 0 is queued on GPU 0 and Stage 1 is launched behind
    /// it; the caller queues the next prefill micro-chunk on GPU 0 and then calls
    /// [`Self::finish_interleaved_decode`].
    ///
    /// On a launch error the participants are failed (after a backend quiesce) and the error is
    /// returned; the caller's prefill lane survives the quiesce.
    pub(crate) fn launch_interleaved_decode(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        max_batch_tokens: usize,
    ) -> Result<InterleavedDecodeTurn> {
        if self.in_flight_decode.is_some() {
            return Err(VegaError::Internal(
                "interleaved decode turn started with an overlapped decode group in flight".into(),
            ));
        }
        let decoding_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.phase == SequencePhase::Decoding
                    && s.remaining_generation_budget() > 0
                    && !s.is_cancelled()
            })
            .map(|(i, _)| i)
            .collect();
        self.update_pure_decode_mode(active, &decoding_indices);
        if decoding_indices.is_empty() {
            return Ok(InterleavedDecodeTurn {
                prepared: PreparedDecodeBatch::empty(),
                stage1: None,
            });
        }

        let is_solo = decoding_indices.len() == 1;
        let max_draft = if !self.cfg.enabled {
            0
        } else {
            match self.mode {
                ExecMode::SoloStandard { window_len } | ExecMode::SoloPw2 { window_len, .. } => {
                    window_len.min(
                        active[decoding_indices[0]]
                            .remaining_generation_budget()
                            .saturating_sub(1),
                    )
                }
                ExecMode::BatchPiped { draft_per_slot, .. } => draft_per_slot,
                ExecMode::Idle | ExecMode::MixedBatch { .. } => 0,
            }
        };
        // One replay bank holds at most 32 tokens; every decoder's seed row is reserved first.
        let prepared = self.prepare_spec_group(
            backend,
            hicache,
            active,
            &decoding_indices,
            max_draft,
            is_solo,
            max_batch_tokens.min(32),
        )?;
        if prepared.is_empty() {
            return Ok(InterleavedDecodeTurn {
                prepared,
                stage1: None,
            });
        }

        let s0 = match backend.submit_decode_stage0(&prepared.inputs, 0, false) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                for &idx in &prepared.runnable_indices {
                    active[idx].emit_error(format!("interleaved decode stage0 error: {e}"));
                }
                return Err(e);
            }
        };
        let s1 = match backend.bounce_and_launch_decode_stage1(s0) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                for &idx in &prepared.runnable_indices {
                    active[idx].emit_error(format!("interleaved decode stage1 error: {e}"));
                }
                return Err(e);
            }
        };
        Ok(InterleavedDecodeTurn {
            prepared,
            stage1: Some(s1),
        })
    }

    /// Collect, verify, commit (or roll back BEFORE emitting) an interleaved decode turn.
    pub(crate) fn finish_interleaved_decode(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        turn: InterleavedDecodeTurn,
    ) -> Result<StepDecodeOutcome> {
        let InterleavedDecodeTurn { prepared, stage1 } = turn;
        let Some(s1) = stage1 else {
            return Ok(prepared.into_empty_outcome());
        };
        let outputs = match backend.collect_decode_stage1(s1) {
            Ok(out) => out,
            Err(e) => {
                let _ = backend.quiesce();
                for &idx in &prepared.runnable_indices {
                    active[idx].emit_error(format!("interleaved decode collect error: {e}"));
                }
                return Err(e);
            }
        };
        if let Err(e) = validate_decode_outputs(&prepared.inputs, &outputs, backend) {
            let _ = backend.quiesce();
            for &idx in &prepared.runnable_indices {
                active[idx].emit_error(e.to_string());
            }
            return Err(e);
        }
        if prepared.runnable_indices.len() >= 2 {
            self.stats.batch_steps += 1;
        } else {
            self.stats.solo_steps += 1;
        }
        self.finish_spec_group_inner(backend, hicache, active, prepared, &outputs, Some((0, false)))
    }

    /// Execute one pure-decode / speculative-verify step across all active `Decoding` sequences
    /// (zero-overhead monolithic HIP graph path with 2-group dual-MI50 overlap when `n >= 2`).
    pub fn step_decode(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        max_batch_tokens: usize,
    ) -> Result<StepDecodeOutcome> {
        let decoding_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.phase == SequencePhase::Decoding && s.remaining_generation_budget() > 0
            })
            .map(|(i, _)| i)
            .collect();

        self.update_pure_decode_mode(active, &decoding_indices);

        // If an overlapped Stage 0 group is already running on GPU 0, continue the zero-bubble
        // steady-state pipeline when another runnable group exists, or drain cleanly otherwise!
        if self.in_flight_decode.is_some() {
            // Native Nano target-only batches must not stay in the MTP pipeline.
            if !self.cfg.enabled
                || !backend.supports_pipelined_batch_decode()
                || decoding_indices.len() < 2
                || self.pause_nano_mtp(backend, decoding_indices.len())
            {
                return self.drain_in_flight_decode(backend, hicache, active);
            }
            if let ExecMode::BatchPiped { draft_per_slot, .. } = self.mode {
                self.note_step_start(StepPeriodKind::BatchPiped);
                return self.step_batch_piped_steady(
                    backend,
                    hicache,
                    active,
                    &decoding_indices,
                    draft_per_slot,
                    max_batch_tokens,
                );
            }
            return self.drain_in_flight_decode(backend, hicache, active);
        }

        if decoding_indices.is_empty() {
            self.reset_nano_cost();
            return Ok(StepDecodeOutcome::default());
        }

        // The same decoder-count policy applies with and without prefill.
        // Grammar fast-forward stays available while MTP is paused.
        let target_batch = self.pause_nano_mtp(backend, decoding_indices.len());
        if target_batch {
            self.stats.nano_target_only_steps += 1;
            self.stats.batch_steps += 1;
        }
        if !self.cfg.enabled || target_batch {
            self.reset_nano_cost();
            // Even when speculative DFlash2 is off, verified `llguidance` jump-forward still runs
            // through `prepare_spec_group(..., max_draft_per_slot = 0)` if a greedy grammar sequence
            // is present; otherwise run standard autoregressive!
            let any_greedy_grammar = self.enable_grammar_jump_forward
                && decoding_indices.iter().any(|&i| {
                    active[i].sampling.is_greedy()
                        && active[i].grammar.is_some()
                        && active[i].remaining_generation_budget() > 1
                });
            let prep = if any_greedy_grammar {
                self.prepare_spec_group(
                    backend,
                    hicache,
                    active,
                    &decoding_indices,
                    0,
                    decoding_indices.len() == 1,
                    max_batch_tokens,
                )?
            } else {
                self.prepare_autoregressive(backend, hicache, active, &decoding_indices)?
            };
            return self.exec_and_finish_decode(backend, hicache, active, prep);
        }

        match self.mode {
            ExecMode::Idle | ExecMode::MixedBatch { .. } => Ok(StepDecodeOutcome::default()),
            ExecMode::SoloStandard { window_len } => {
                self.stats.solo_steps += 1;
                let idx = decoding_indices[0];
                let draft_k = window_len
                    .min(active[idx].remaining_generation_budget().saturating_sub(1));
                let prep = self.prepare_spec_group(
                    backend,
                    hicache,
                    active,
                    &[idx],
                    draft_k,
                    true,
                    max_batch_tokens,
                )?;
                self.exec_and_finish_decode(backend, hicache, active, prep)
            }
            ExecMode::SoloPw2 {
                window_len,
                split_a,
                split_b,
                ..
            } => {
                self.stats.solo_steps += 1;
                let idx = decoding_indices[0];
                match self.solo_window_tier(&active[idx]) {
                    SoloWindowTier::Narrow => self.stats.telemetry.solo_window_narrow_steps += 1,
                    SoloWindowTier::Wide => self.stats.telemetry.solo_window_wide_steps += 1,
                }
                if backend.supports_pipelined_decode() && split_b > 0 {
                    self.note_step_start(StepPeriodKind::SoloPw2);
                    self.step_solo_pw2(
                        backend,
                        hicache,
                        active,
                        idx,
                        window_len,
                        split_a,
                        max_batch_tokens,
                    )
                } else {
                    let draft_k = window_len
                        .min(active[idx].remaining_generation_budget().saturating_sub(1));
                    let prep = self.prepare_spec_group(
                        backend,
                        hicache,
                        active,
                        &[idx],
                        draft_k,
                        true,
                        max_batch_tokens,
                    )?;
                    self.exec_and_finish_decode(backend, hicache, active, prep)
                }
            }
            ExecMode::BatchPiped {
                group_a_slots,
                draft_per_slot,
                ..
            } => {
                if backend.supports_pipelined_batch_decode() && group_a_slots > 0 && group_a_slots < decoding_indices.len() {
                    self.note_step_start(StepPeriodKind::BatchPiped);
                    return self.step_batch_piped_cold_start(
                        backend,
                        hicache,
                        active,
                        &decoding_indices,
                        group_a_slots,
                        draft_per_slot,
                        max_batch_tokens,
                    );
                }
                self.stats.batch_steps += 1;
                if self.cfg.nemo_batch_mode != 0 && backend.supports_nano_decode_policy() {
                    let prep = self.prepare_spec_group(
                        backend, hicache, active, &decoding_indices, draft_per_slot, false, max_batch_tokens,
                    )?;
                    return self.exec_and_finish_decode(backend, hicache, active, prep);
                }
                let (group_a, group_b) = decoding_indices.split_at(group_a_slots);
                let mut combined = StepDecodeOutcome::default();
                for grp in [group_a, group_b] {
                    if grp.is_empty() {
                        continue;
                    }
                    let prep = self.prepare_spec_group(
                        backend,
                        hicache,
                        active,
                        grp,
                        draft_per_slot,
                        false,
                        max_batch_tokens,
                    )?;
                    let out = self.exec_and_finish_decode(backend, hicache, active, prep)?;
                    merge_step_outcomes(&mut combined, out);
                }
                Ok(combined)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_piped_cold_start(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        decoding_indices: &[usize],
        group_a_slots: usize,
        draft_per_slot: usize,
        max_batch_tokens: usize,
    ) -> Result<StepDecodeOutcome> {
        let max_grp_toks = max_batch_tokens.min(32);
        let (group_a, group_b) = decoding_indices.split_at(group_a_slots);

        let prep_a = self.prepare_spec_group(
            backend,
            hicache,
            active,
            group_a,
            draft_per_slot,
            false,
            max_grp_toks,
        )?;
        if prep_a.is_empty() {
            let mut out = StepDecodeOutcome {
                committed_tokens: 0,
                had_terminal_events: prep_a.had_terminal_events,
                deferred_due_to_oom: prep_a.deferred_due_to_oom,
                deferred_indices: prep_a.deferred_indices,
                latency_samples: Vec::new(),
            };
            let prep_b = self.prepare_spec_group(
                backend,
                hicache,
                active,
                group_b,
                draft_per_slot,
                false,
                max_grp_toks,
            )?;
            let out_b = self.exec_and_finish_decode(backend, hicache, active, prep_b)?;
            merge_step_outcomes(&mut out, out_b);
            return Ok(out);
        }

        // 1. Launch Stage 0(A) asynchronously on GPU 0 (bank 0).
        let s0_a = match backend.submit_decode_stage0(&prep_a.inputs, 0, false) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                for &idx in &prep_a.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage0(A) error: {e}"));
                }
                return Err(e);
            }
        };

        // 2. While GPU 0 runs Stage 0(A), prepare Group B (DFlash2 draft runs on idle GPU 1!).
        let prep_b = match self.prepare_spec_group(
            backend,
            hicache,
            active,
            group_b,
            draft_per_slot,
            false,
            max_grp_toks,
        ) {
            Ok(p) => p,
            Err(e) => {
                // `prepare_spec_group` already called `quiesce()` on draft failure; finish failing A cleanly.
                let _ = backend.quiesce();
                Self::rollback_prepared_blocks(hicache, active, &prep_a);
                for &idx in &prep_a.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode prepare(B) error: {e}"));
                }
                return Err(e);
            }
        };

        // 3. Bounce A -> Stage 1 (GPU 1) asynchronously.
        let s1_a = match backend.bounce_and_launch_decode_stage1(s0_a) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                Self::rollback_prepared_blocks(hicache, active, &prep_b);
                for &idx in &prep_a.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage1(A) error: {e}"));
                }
                return Err(e);
            }
        };

        // 4. If Group B is runnable, launch Stage 0(B) immediately on idle GPU 0 (bank 1) so
        //    Stage 0(B) overlaps with Stage 1(A) + verify(A) + Stage 1 rollback(A)!
        let defer_a_s0_rb = if !prep_b.is_empty() {
            let seq_ids_b: Vec<SeqId> = prep_b.inputs.iter().map(|i| i.seq_id).collect();
            let s0_b = match backend.submit_decode_stage0(&prep_b.inputs, 1, false) {
                Ok(h) => h,
                Err(e) => {
                    let _ = backend.quiesce();
                    Self::rollback_prepared_blocks(hicache, active, &prep_b);
                    for &idx in &prep_a.runnable_indices {
                        active[idx].emit_error(format!("pipelined decode stage0(B) error: {e}"));
                    }
                    for &idx in &prep_b.runnable_indices {
                        active[idx].emit_error(format!("pipelined decode stage0(B) error: {e}"));
                    }
                    return Err(e);
                }
            };
            self.in_flight_decode = Some(InFlightDecodeGroup {
                seq_ids: seq_ids_b,
                prepared: prep_b,
                stage0_handle: s0_b,
            });
            true
        } else {
            false
        };

        // 5. Collect & verify Stage 1(A) on GPU 1 while GPU 0 runs Stage 0(B)!
        let outputs_a = match backend.collect_decode_stage1(s1_a) {
            Ok(out) => out,
            Err(e) => {
                if let Some(mut inf) = self.in_flight_decode.take() {
                    let _ = remap_prepared_indices(&inf.seq_ids, active, &mut inf.prepared);
                    Self::rollback_prepared_blocks(hicache, active, &inf.prepared);
                    for &idx in &inf.prepared.runnable_indices {
                        active[idx].emit_error(format!("pipelined decode stage1(A) error: {e}"));
                    }
                }
                let _ = backend.quiesce();
                for &idx in &prep_a.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage1(A) error: {e}"));
                }
                return Err(e);
            }
        };
        if let Err(e) = validate_decode_outputs(&prep_a.inputs, &outputs_a, backend) {
            if let Some(mut inf) = self.in_flight_decode.take() {
                let _ = remap_prepared_indices(&inf.seq_ids, active, &mut inf.prepared);
                Self::rollback_prepared_blocks(hicache, active, &inf.prepared);
                for &idx in &inf.prepared.runnable_indices {
                    active[idx].emit_error(e.to_string());
                }
            }
            let _ = backend.quiesce();
            for &idx in &prep_a.runnable_indices {
                active[idx].emit_error(e.to_string());
            }
            return Err(e);
        }

        self.stats.batch_steps += 1;
        let out_a = self.finish_spec_group_inner(
            backend,
            hicache,
            active,
            prep_a,
            &outputs_a,
            Some((0, defer_a_s0_rb)),
        )?;
        Ok(out_a)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_piped_steady(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        decoding_indices: &[usize],
        draft_per_slot: usize,
        max_batch_tokens: usize,
    ) -> Result<StepDecodeOutcome> {
        let inflight_set: HashSet<SeqId> = self
            .in_flight_decode
            .as_ref()
            .expect("steady called with in_flight_decode")
            .seq_ids
            .iter()
            .copied()
            .collect();
        let next_indices: Vec<usize> = decoding_indices
            .iter()
            .copied()
            .filter(|&i| !inflight_set.contains(&active[i].seq_id))
            .collect();
        if next_indices.is_empty() {
            return self.drain_in_flight_decode(backend, hicache, active);
        }

        let max_grp_toks = max_batch_tokens.min(32);

        // 1. OVERLAP: GPU 0 is actively executing Stage 0(in_flight) while GPU 1 is idle!
        //    Run DFlash2 drafting + L1 block reservation for `next_indices` on GPU 1 RIGHT NOW.
        let next_prep = match self.prepare_spec_group(
            backend,
            hicache,
            active,
            &next_indices,
            draft_per_slot,
            false,
            max_grp_toks,
        ) {
            Ok(p) => p,
            Err(e) => {
                if let Some(mut inf) = self.in_flight_decode.take() {
                    let _ = remap_prepared_indices(&inf.seq_ids, active, &mut inf.prepared);
                    Self::rollback_prepared_blocks(hicache, active, &inf.prepared);
                    for &idx in &inf.prepared.runnable_indices {
                        active[idx].emit_error(format!("pipelined decode prepare error: {e}"));
                    }
                }
                let _ = backend.quiesce();
                return Err(e);
            }
        };

        if next_prep.is_empty() {
            let mut drained = self.drain_in_flight_decode(backend, hicache, active)?;
            drained.had_terminal_events |= next_prep.had_terminal_events;
            drained.deferred_due_to_oom |= next_prep.deferred_due_to_oom;
            drained.deferred_indices.extend(next_prep.deferred_indices);
            return Ok(drained);
        }

        // 2. Bounce `in_flight` Stage 0 -> Stage 1 and launch Stage 1(in_flight) ASYNC on GPU 1.
        let mut inflight = self.in_flight_decode.take().expect("in_flight_decode present");
        if let Err(e) = remap_prepared_indices(&inflight.seq_ids, active, &mut inflight.prepared) {
            Self::rollback_prepared_blocks(hicache, active, &next_prep);
            let _ = backend.quiesce();
            return Err(e);
        }
        let s1_bank = inflight.stage0_handle.replay_bank;
        let next_bank = 1 - s1_bank;

        let s1_handle = match backend.bounce_and_launch_decode_stage1(inflight.stage0_handle) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                Self::rollback_prepared_blocks(hicache, active, &next_prep);
                for &idx in &inflight.prepared.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage1 launch error: {e}"));
                }
                return Err(e);
            }
        };

        // 3. Immediately submit Stage 0(next_prep) on idle GPU 0 (FIFO flushes deferred Stage 0
        //    rollbacks for `next_prep` right before launching Stage 0!).
        let next_seq_ids: Vec<SeqId> = next_prep.inputs.iter().map(|i| i.seq_id).collect();
        let next_s0_handle = match backend.submit_decode_stage0(&next_prep.inputs, next_bank, false)
        {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                Self::rollback_prepared_blocks(hicache, active, &next_prep);
                for &idx in &inflight.prepared.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage0 launch error: {e}"));
                }
                for &idx in &next_prep.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage0 launch error: {e}"));
                }
                return Err(e);
            }
        };
        self.in_flight_decode = Some(InFlightDecodeGroup {
            seq_ids: next_seq_ids,
            prepared: next_prep,
            stage0_handle: next_s0_handle,
        });

        // 4. Collect & verify Stage 1(in_flight) on GPU 1 while GPU 0 executes Stage 0(next_prep)!
        let outputs = match backend.collect_decode_stage1(s1_handle) {
            Ok(out) => out,
            Err(e) => {
                if let Some(mut inf) = self.in_flight_decode.take() {
                    let _ = remap_prepared_indices(&inf.seq_ids, active, &mut inf.prepared);
                    Self::rollback_prepared_blocks(hicache, active, &inf.prepared);
                    for &idx in &inf.prepared.runnable_indices {
                        active[idx].emit_error(format!("pipelined decode stage1 collect error: {e}"));
                    }
                }
                let _ = backend.quiesce();
                for &idx in &inflight.prepared.runnable_indices {
                    active[idx].emit_error(format!("pipelined decode stage1 collect error: {e}"));
                }
                return Err(e);
            }
        };
        if let Err(e) = validate_decode_outputs(&inflight.prepared.inputs, &outputs, backend) {
            if let Some(mut inf) = self.in_flight_decode.take() {
                let _ = remap_prepared_indices(&inf.seq_ids, active, &mut inf.prepared);
                Self::rollback_prepared_blocks(hicache, active, &inf.prepared);
                for &idx in &inf.prepared.runnable_indices {
                    active[idx].emit_error(e.to_string());
                }
            }
            let _ = backend.quiesce();
            for &idx in &inflight.prepared.runnable_indices {
                active[idx].emit_error(e.to_string());
            }
            return Err(e);
        }

        self.stats.batch_steps += 1;
        self.finish_spec_group_inner(
            backend,
            hicache,
            active,
            inflight.prepared,
            &outputs,
            Some((s1_bank, true)),
        )
    }

    /// Opt-in intra-request `SoloPw2` (`A/B` split-window) overlapped dual-MI50 decode:
    /// runs `Stage 0(A)` -> `Stage 1(A) || Stage 0(B)`, verifies `A`, and either continues to
    /// `Stage 1(B)` (if `A` accepted all drafts and `bonus_A == B[0]`) or rolls back Stage 0(B)
    /// cleanly with 100% bitwise parity.
    #[allow(clippy::too_many_arguments)]
    fn step_solo_pw2(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        idx: usize,
        window_len: usize,
        split_a: usize,
        max_batch_tokens: usize,
    ) -> Result<StepDecodeOutcome> {
        let draft_k = window_len.min(active[idx].remaining_generation_budget().saturating_sub(1));
        let mut prep = self.prepare_spec_group(
            backend,
            hicache,
            active,
            &[idx],
            draft_k,
            true,
            max_batch_tokens.min(32),
        )?;
        if prep.is_empty() {
            return Ok(StepDecodeOutcome {
                committed_tokens: 0,
                had_terminal_events: prep.had_terminal_events,
                deferred_due_to_oom: prep.deferred_due_to_oom,
                deferred_indices: prep.deferred_indices,
                latency_samples: Vec::new(),
            });
        }
        let total_drafts = prep.drafted_per_seq[0].len();
        if total_drafts < 2 {
            return self.exec_and_finish_decode(backend, hicache, active, prep);
        }

        let eff_split_a = split_a.min(total_drafts - 1).max(1);
        let a_len = 1 + eff_split_a;
        let full_in = &prep.inputs[0];
        let pos = prep.pre_step_pos[0];
        let slot_id = full_in.slot_id;
        let drafts = prep.drafted_per_seq[0].clone();
        let used_ff = prep.is_grammar_ff[0];
        let mask0_pre = prep.precomputed_mask0[0].take();

        let input_a = DecodeSeqInput {
            seq_id: full_in.seq_id,
            slot_id,
            tokens: full_in.tokens[..a_len].to_vec(),
            start_pos: pos,
            page_table: full_in.page_table.clone(),
            gpu_sample_rows: full_in.gpu_sample_rows.as_ref().map(|r| r[..a_len].to_vec()),
            mrope_delta: full_in.mrope_delta,
        };
        let input_b = DecodeSeqInput {
            seq_id: full_in.seq_id,
            slot_id,
            tokens: full_in.tokens[a_len..].to_vec(),
            start_pos: pos + a_len,
            page_table: full_in.page_table.clone(),
            gpu_sample_rows: full_in.gpu_sample_rows.as_ref().map(|r| r[a_len..].to_vec()),
            mrope_delta: full_in.mrope_delta,
        };
        let b_len = input_b.tokens.len();

        // 1. Launch Stage 0(A) (bank 0) and IMMEDIATELY pre-queue Stage 0(B) (bank 1, preserving
        //    pre-A Stage 0 backup) strictly FIFO behind Stage 0(A)'s D2H on GPU 0 while GPU 0 runs
        //    Stage 0(A)! Then wait ONLY on Stage 0(A)'s D2H event and launch Stage 1(A) on GPU 1:
        //    eliminates the ~2.5 ms CPU submission gap (`s1_cpu + s0_cpu`) between S0(A) and S0(B)!
        let s0_a = match backend.submit_decode_stage0(std::slice::from_ref(&input_a), 0, false) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                active[idx].emit_error(format!("SoloPw2 stage0(A) error: {e}"));
                return Err(e);
            }
        };
        let s0_b = match backend.submit_decode_stage0(std::slice::from_ref(&input_b), 1, true) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                active[idx].emit_error(format!("SoloPw2 stage0(B) error: {e}"));
                return Err(e);
            }
        };
        let s1_a = match backend.bounce_and_launch_decode_stage1(s0_a) {
            Ok(h) => h,
            Err(e) => {
                let _ = backend.quiesce();
                active[idx].emit_error(format!("SoloPw2 stage1(A) error: {e}"));
                return Err(e);
            }
        };
        // While GPU 1 runs Stage 1(A), pre-stage B's outcome-independent Stage 1 inputs (step
        // metadata + sampler parameters) so launching Stage 1(B) after an all-accept skips them.
        match backend.prestage_decode_stage1(&s0_b) {
            Ok(true) => self.stats.telemetry.solo_pw2_b_prestaged += 1,
            Ok(false) => {}
            Err(e) => {
                let _ = backend.quiesce();
                active[idx].emit_error(format!("SoloPw2 stage1(B) prestage error: {e}"));
                return Err(e);
            }
        }

        // 2. Collect & validate Stage 1(A) while GPU 0 executes Stage 0(B).
        let out_a_vec = match backend.collect_decode_stage1(s1_a) {
            Ok(v) => v,
            Err(e) => {
                let _ = backend.quiesce();
                active[idx].emit_error(format!("SoloPw2 stage1(A) collect error: {e}"));
                return Err(e);
            }
        };
        if let Err(e) = validate_decode_outputs(std::slice::from_ref(&input_a), &out_a_vec, backend)
        {
            let _ = backend.quiesce();
            active[idx].emit_error(e.to_string());
            return Err(e);
        }
        let out_a = &out_a_vec[0];
        let t_a_ready = Instant::now();
        let vocab_size = backend.vocab_size();

        // 3. Verify half A against `drafts[..eff_split_a]`.
        let mut outcome = StepDecodeOutcome {
            committed_tokens: 0,
            had_terminal_events: prep.had_terminal_events,
            deferred_due_to_oom: prep.deferred_due_to_oom,
            deferred_indices: std::mem::take(&mut prep.deferred_indices),
            latency_samples: Vec::new(),
        };

        let seq = &mut active[idx];
        let seq_res: Result<(usize, bool, Vec<LatencySample>)> = (|| {
            let (acc_a, comm_a) = if let Some(gpu_rows) = out_a.gpu_sampled.as_ref() {
                let (acc, comm) = verify_gpu_sampled_rows(gpu_rows, &drafts[..eff_split_a]);
                // Row `i` of A verified draft `i` (row `eff_split_a` verified `B[0]`).
                self.stats
                    .telemetry
                    .record_verify_rows(gpu_rows, 0, (acc + 1).min(a_len));
                (acc, comm)
            } else {
                let (eff_a_k, grammar_masks_a) = if let Some(g) = seq.grammar.as_ref() {
                    let (valid_d, masks) = disposable_grammar_lookahead(
                        g.as_ref(),
                        mask0_pre,
                        &drafts[..eff_split_a],
                        vocab_size,
                        &seq.eos_token_ids,
                        seq.sampling.ignore_eos,
                    )?;
                    (valid_d, Some(masks))
                } else {
                    (eff_split_a, None)
                };
                let logit_refs: Vec<&[f32]> = out_a.logits_per_token[..=eff_a_k]
                    .iter()
                    .map(Vec::as_slice)
                    .collect();
                let vr = verify_speculative_tokens(
                    &mut seq.sampler,
                    &drafts[..eff_a_k],
                    None,
                    &logit_refs,
                    &seq.sampling,
                    &seq.token_counts,
                    grammar_masks_a.as_deref(),
                )?;
                (vr.accepted_count, vr.committed_tokens)
            };

            let mut staged_a = Vec::with_capacity(comm_a.len());
            let mut terminal_a: Option<FinishReason> = None;
            for (c_i, tok_sample) in comm_a.into_iter().enumerate() {
                let is_spec = c_i < acc_a
                    || (acc_a == eff_split_a
                        && c_i == eff_split_a
                        && tok_sample.token_id == drafts[eff_split_a]);
                let (ev, fr) = stage_one_token(seq, tok_sample, is_spec)?;
                staged_a.push(ev);
                if let Some(reason) = fr {
                    terminal_a = Some(reason);
                    break;
                }
            }

            let a_committed = staged_a.len();
            let bonus_matches_b0 = acc_a == eff_split_a
                && terminal_a.is_none()
                && a_committed == a_len
                && staged_a.last().is_some_and(|ev| ev.token_id == drafts[eff_split_a]);

            if !bonus_matches_b0 {
                // Discard half B: wait for Stage 0(B) and roll back Stage 0 + (if needed) Stage 1!
                let last_kept_a = a_committed - 1;
                let kept_kv_len = pos + a_committed;
                let last_kept_pos = pos + last_kept_a;
                let pt = seq.sync_page_table().to_vec();
                let pg_a = pt
                    .get(last_kept_pos / (TOKENS_PER_PAGE as usize))
                    .copied()
                    .ok_or_else(|| {
                        VegaError::InvalidLayout(format!(
                            "SoloPw2 rollback page_table missing page for pos {last_kept_pos}"
                        ))
                    })?;

                if backend.uses_host_rollback_snapshots() {
                    backend.rollback_solo_pw2_stage0(
                        slot_id,
                        a_committed,
                        0,
                        pos,
                        pos + a_len,
                        &pt,
                        true,
                    )?;
                    // Always restore BOTH Stage 0 and Stage 1 to post-A[last_kept_a] because
                    // Stage 0(B) already advanced Stage 0 ahead of A!
                    backend.rollback_slot_state(
                        slot_id,
                        &out_a.post_token_gdn[last_kept_a],
                        &out_a.post_token_taps[last_kept_a],
                        Some((pg_a, &out_a.post_token_tail_idx[last_kept_a])),
                    )?;
                } else {
                    let dec_a = if last_kept_a < eff_split_a || a_committed < a_len {
                        SlotVerifyDecision::Rollback {
                            slot_id,
                            last_kept_idx: last_kept_a,
                            kept_kv_len,
                            last_kept_page: pg_a,
                        }
                    } else {
                        SlotVerifyDecision::Commit {
                            slot_id,
                            committed_tokens: a_committed,
                        }
                    };
                    // Stage 0 restore + replay of A's kept tokens and A's verify decision (the
                    // backend launches the GPU 1 DFlash2 context update first).
                    backend.discard_solo_pw2_b(slot_id, a_committed, pos, a_len, &pt, dec_a)?;
                }
                hicache.rollback_sequence_blocks(&mut seq.blocks, kept_kv_len)?;
                self.stats.rollbacks += 1;
                let next_pt = seq.sync_page_table();
                if terminal_a.is_none() {
                    // Queue the next step's Stage 0 pre-step backup now: GPU 0 copies it while
                    // GPU 1 runs the context update + draft (reused only on an exact key match).
                    backend.prestage_stage0_backup(slot_id, kept_kv_len, next_pt)?;
                }

                self.record_spec_telemetry(seq, acc_a, total_drafts, used_ff, true);
                let t = &mut self.stats.telemetry;
                t.solo_pw2_a_reject_pos[acc_a.min(SOLO_PW2_A_REJECT_BINS - 1)] += 1;
                t.solo_pw2_b_wasted += 1;
                self.observe_solo_window(seq, acc_a, total_drafts, window_len, used_ff);
                seq.is_first_decode_step = false;

                let mut latencies = Vec::with_capacity(staged_a.len());
                for ev in staged_a {
                    latencies.push(emit_staged_token(seq, ev));
                }
                let had_finish = if let Some(fr) = terminal_a {
                    seq.emit_finished(fr);
                    true
                } else {
                    false
                };
                return Ok((a_committed, had_finish, latencies));
            }

            // Half A accepted ALL drafts AND bonus_A == B[0]!
            // Commit A's DFlash2 taps BEFORE Stage 1(B) overwrites tap buffers.
            if !backend.uses_host_rollback_snapshots() {
                backend.finalize_decode_group_verify(
                    0,
                    &[SlotVerifyDecision::Commit {
                        slot_id,
                        committed_tokens: a_len,
                    }],
                    false,
                )?;
            }

            // Bounce & collect Stage 1(B) (Stage 0(B) was already running in parallel with Stage 1(A)!).
            let s1_b = backend.bounce_and_launch_decode_stage1(s0_b)?;
            let t = &mut self.stats.telemetry;
            t.solo_pw2_b_launch_gap
                .record(t_a_ready.elapsed().as_secs_f64() * 1e3);
            t.solo_pw2_b_used += 1;
            let out_b_vec = backend.collect_decode_stage1(s1_b)?;
            validate_decode_outputs(std::slice::from_ref(&input_b), &out_b_vec, backend)?;
            let out_b = &out_b_vec[0];

            let drafts_b = &drafts[a_len..total_drafts];
            let (acc_b, comm_b) = if let Some(gpu_rows) = out_b.gpu_sampled.as_ref() {
                let (acc, comm) = verify_gpu_sampled_rows(gpu_rows, drafts_b);
                // Row `j` of B verified draft `a_len + j`.
                self.stats
                    .telemetry
                    .record_verify_rows(gpu_rows, a_len, (acc + 1).min(gpu_rows.len()));
                (acc, comm)
            } else {
                let (eff_b_k, grammar_masks_b) = if let Some(g) = seq.grammar.as_ref() {
                    let (valid_d, masks) = disposable_grammar_lookahead(
                        g.as_ref(),
                        None,
                        drafts_b,
                        vocab_size,
                        &seq.eos_token_ids,
                        seq.sampling.ignore_eos,
                    )?;
                    (valid_d, Some(masks))
                } else {
                    (drafts_b.len(), None)
                };
                let logit_refs: Vec<&[f32]> = out_b.logits_per_token[..=eff_b_k]
                    .iter()
                    .map(Vec::as_slice)
                    .collect();
                let vr = verify_speculative_tokens(
                    &mut seq.sampler,
                    &drafts_b[..eff_b_k],
                    None,
                    &logit_refs,
                    &seq.sampling,
                    &seq.token_counts,
                    grammar_masks_b.as_deref(),
                )?;
                (vr.accepted_count, vr.committed_tokens)
            };

            let mut staged_b = Vec::with_capacity(comm_b.len());
            let mut terminal_b: Option<FinishReason> = None;
            for (c_i, tok_sample) in comm_b.into_iter().enumerate() {
                let (ev, fr) = stage_one_token(seq, tok_sample, c_i < acc_b)?;
                staged_b.push(ev);
                if let Some(reason) = fr {
                    terminal_b = Some(reason);
                    break;
                }
            }

            let b_committed = staged_b.len();
            let last_kept_b = b_committed - 1;
            let total_committed = a_committed + b_committed;
            let kept_kv_len = pos + total_committed;
            let executed_kv_len = pos + 1 + total_drafts;

            if last_kept_b < drafts_b.len() || kept_kv_len < executed_kv_len {
                let last_kept_pos = pos + a_len + last_kept_b;
                let pt = seq.sync_page_table().to_vec();
                let pg_b = pt
                    .get(last_kept_pos / (TOKENS_PER_PAGE as usize))
                    .copied()
                    .ok_or_else(|| {
                        VegaError::InvalidLayout(format!(
                            "SoloPw2 B rollback page_table missing page for pos {last_kept_pos}"
                        ))
                    })?;
                if backend.uses_host_rollback_snapshots() {
                    backend.rollback_slot_state(
                        slot_id,
                        &out_b.post_token_gdn[last_kept_b],
                        &out_b.post_token_taps[last_kept_b],
                        Some((pg_b, &out_b.post_token_tail_idx[last_kept_b])),
                    )?;
                } else {
                    backend.rollback_solo_pw2_stage0(
                        slot_id,
                        a_len,
                        b_committed,
                        pos,
                        pos + a_len,
                        &pt,
                        false,
                    )?;
                    backend.finalize_decode_group_verify(
                        1,
                        &[SlotVerifyDecision::Rollback {
                            slot_id,
                            last_kept_idx: last_kept_b,
                            kept_kv_len,
                            last_kept_page: pg_b,
                        }],
                        false,
                    )?;
                }
                hicache.rollback_sequence_blocks(&mut seq.blocks, kept_kv_len)?;
                let _ = seq.sync_page_table();
                self.stats.rollbacks += 1;
            } else if !backend.uses_host_rollback_snapshots() {
                backend.finalize_decode_group_verify(
                    1,
                    &[SlotVerifyDecision::Commit {
                        slot_id,
                        committed_tokens: b_len,
                    }],
                    false,
                )?;
            }

            if terminal_b.is_none() {
                // Hoist the next step's Stage 0 pre-step backup into GPU 0's idle window.
                let next_pt = seq.sync_page_table();
                backend.prestage_stage0_backup(slot_id, kept_kv_len, next_pt)?;
            }

            let acc_total = eff_split_a + 1 + acc_b;
            self.record_spec_telemetry(seq, acc_total, total_drafts, used_ff, true);
            self.observe_solo_window(seq, acc_total, total_drafts, window_len, used_ff);
            seq.is_first_decode_step = false;

            let mut latencies = Vec::with_capacity(total_committed);
            for ev in staged_a.into_iter().chain(staged_b) {
                latencies.push(emit_staged_token(seq, ev));
            }
            let had_finish = if let Some(fr) = terminal_b {
                seq.emit_finished(fr);
                true
            } else {
                false
            };
            Ok((total_committed, had_finish, latencies))
        })();

        match seq_res {
            Ok((n, had_finish, lats)) => {
                outcome.committed_tokens += n;
                outcome.had_terminal_events |= had_finish;
                outcome.latency_samples.extend(lats);
                Ok(outcome)
            }
            Err(e) => {
                let _ = backend.quiesce();
                active[idx].emit_error(e.to_string());
                outcome.had_terminal_events = true;
                Err(e)
            }
        }
    }

    fn record_spec_telemetry(
        &mut self,
        seq: &mut Sequence,
        accepted: usize,
        drafted: usize,
        used_ff: bool,
        is_solo_spec: bool,
    ) {
        if drafted == 0 {
            return;
        }
        if used_ff {
            self.stats.grammar_ff_tokens_accepted += accepted as u64;
        } else {
            self.stats.drafted_tokens += drafted as u64;
            self.stats.accepted_tokens += accepted as u64;
            if seq.is_first_decode_step && seq.restored_prefix_len > 0 {
                self.stats.token1_after_restore_drafted += 1;
                if accepted >= 1 {
                    self.stats.token1_after_restore_accepted += 1;
                }
            }
            let ratio = accepted as f64 / drafted as f64;
            self.stats.acceptance_rate_ema = 0.8 * self.stats.acceptance_rate_ema + 0.2 * ratio;
            self.stats.telemetry.record_window(accepted, drafted);

            seq.record_spec_acceptance(
                accepted,
                drafted,
                self.cfg.adaptive_spec_backoff,
                self.cfg.backoff_ema_threshold,
                self.cfg.backoff_probe_interval,
            );

            if is_solo_spec {
                self.adapt_solo_window(accepted, drafted);
            }
        }
    }

    fn pause_nano_mtp(&self, backend: &dyn StageBackend, decoders: usize) -> bool {
        self.cfg.enabled && backend.supports_nano_decode_policy()
            && target_only_batch(self.cfg.nemo_target_only_at, decoders)
    }

    /// Prepare (reserve 1-token seed rows first, then speculative/FF rows trimmed to
    /// `max_decode_tokens`) all active `Decoding` sequences for piggybacking inside a single
    /// Sarathi `VEGA_BATCH_MIXED` sweep.
    pub(crate) fn prepare_mixed_decode(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        max_decode_tokens: usize,
    ) -> Result<Option<PreparedDecodeBatch>> {
        let decoding_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.phase == SequencePhase::Decoding && s.remaining_generation_budget() > 0
            })
            .map(|(i, _)| i)
            .collect();

        if decoding_indices.is_empty() {
            return Ok(None);
        }

        let n = decoding_indices.len();
        let target_batch = self.pause_nano_mtp(backend, n);
        let max_draft = if !self.cfg.enabled {
            0
        } else if n == 1 {
            self.solo_window_len
                .min(active[decoding_indices[0]].remaining_generation_budget().saturating_sub(1))
        } else {
            mixed_draft_limit(n, self.cfg.batch_draft_tokens_per_slot, target_batch)
        };

        self.set_mode(ExecMode::MixedBatch {
            decode_slots: n,
            draft_per_slot: max_draft,
        });

        let prep = self.prepare_spec_group(
            backend,
            hicache,
            active,
            &decoding_indices,
            max_draft,
            n == 1,
            max_decode_tokens,
        )?;
        if target_batch && !prep.is_empty() {
            self.stats.nano_target_only_steps += 1;
        }
        Ok(Some(prep))
    }

    /// Commit and (on speculative rejection) roll back a `PreparedDecodeBatch` whose forward pass
    /// executed inside `execute_mixed_batch` (`was_mixed_sweep = true`) or decode-only fallback
    /// (`was_mixed_sweep = false`).
    pub(crate) fn finish_mixed_decode(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        prepared: PreparedDecodeBatch,
        outputs: &[DecodeSeqOutput],
        was_mixed_sweep: bool,
    ) -> Result<StepDecodeOutcome> {
        if was_mixed_sweep {
            self.stats.mixed_steps += 1;
        }
        if prepared.runnable_indices.len() >= 2 {
            self.stats.batch_steps += 1;
        } else if !prepared.runnable_indices.is_empty() {
            self.stats.solo_steps += 1;
        }
        self.finish_prepared_decode(backend, hicache, active, prepared, outputs)
    }

    /// Roll back L1 blocks tentatively provisioned during `prepare_mixed_decode` if the batch is
    /// aborted before backend execution.
    pub(crate) fn rollback_prepared_blocks(
        hicache: &mut HiCache,
        active: &mut [Sequence],
        prepared: &PreparedDecodeBatch,
    ) {
        for (&idx, &pos) in prepared
            .runnable_indices
            .iter()
            .zip(prepared.pre_step_pos.iter())
        {
            let _ = hicache.rollback_sequence_blocks(&mut active[idx].blocks, pos);
            let _ = active[idx].sync_page_table();
        }
    }

    fn exec_and_finish_decode(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        prepared: PreparedDecodeBatch,
    ) -> Result<StepDecodeOutcome> {
        if prepared.is_empty() {
            return Ok(StepDecodeOutcome {
                committed_tokens: 0,
                had_terminal_events: prepared.had_terminal_events,
                deferred_due_to_oom: prepared.deferred_due_to_oom,
                deferred_indices: prepared.deferred_indices,
                latency_samples: Vec::new(),
            });
        }
        let width = prepared.inputs.len();
        let target_only = target_only_batch(self.cfg.nemo_target_only_at, width);
        let speculative_overlap = prepared.is_speculative && width >= 2
            && prepared.drafted_per_seq.iter().any(|d| !d.is_empty())
            && !target_only
            && nano_overlap(
                self.cfg.nemo_batch_mode,
                width,
                prepared.runnable_indices.iter().map(|&i| active[i].spec_acceptance_ema),
            );
        let target_overlap = self.cfg.nemo_target_only_pipeline && target_only
            && prepared.drafted_per_seq.iter().all(|d| d.is_empty());
        let result = if backend.supports_nano_decode_policy() && (speculative_overlap || target_overlap) {
            backend.execute_decode_pipeline(&prepared.inputs)
        } else {
            backend.execute_decode_batch(&prepared.inputs)
        };
        let outputs = match result {
            Ok(out) => out,
            Err(e) => {
                // Quiesce hardware BEFORE failing participants & recycling slots/L1 pins!
                let _ = backend.quiesce();
                for &idx in &prepared.runnable_indices {
                    active[idx].emit_error(format!("decode backend error: {e}"));
                }
                return Err(e);
            }
        };
        if let Err(e) = validate_decode_outputs(&prepared.inputs, &outputs, backend) {
            let _ = backend.quiesce();
            for &idx in &prepared.runnable_indices {
                active[idx].emit_error(e.to_string());
            }
            return Err(e);
        }
        self.finish_prepared_decode(backend, hicache, active, prepared, &outputs)
    }

    fn finish_prepared_decode(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        prepared: PreparedDecodeBatch,
        outputs: &[DecodeSeqOutput],
    ) -> Result<StepDecodeOutcome> {
        if prepared.is_speculative {
            self.finish_spec_group(backend, hicache, active, prepared, outputs)
        } else {
            self.finish_autoregressive(active, prepared, outputs)
        }
    }

    fn prepare_autoregressive(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        indices: &[usize],
    ) -> Result<PreparedDecodeBatch> {
        let vocab_size = backend.vocab_size();
        let mut inputs = Vec::with_capacity(indices.len());
        let mut runnable_indices = Vec::with_capacity(indices.len());
        let mut pre_step_pos = Vec::with_capacity(indices.len());
        let mut precomputed_mask0: Vec<Option<GrammarBitmask>> = Vec::with_capacity(indices.len());
        let mut had_terminal_events = false;
        let mut deferred_due_to_oom = false;
        let mut deferred_indices = Vec::new();

        for &idx in indices {
            let seq = &mut active[idx];
            // Check grammar status & position-0 EOS policy BEFORE mutating KV/backend state!
            let pre_mask = if let Some(g) = seq.grammar.as_mut() {
                match g.status() {
                    GrammarStatus::Error(msg) => {
                        seq.emit_error(msg);
                        had_terminal_events = true;
                        continue;
                    }
                    GrammarStatus::TerminalStop => {
                        seq.emit_finished(FinishReason::GrammarStop);
                        had_terminal_events = true;
                        continue;
                    }
                    GrammarStatus::Active => {}
                }
                match g.compute_mask(vocab_size) {
                    Ok(mut m) => {
                        if !apply_eos_policy(&mut m, &seq.eos_token_ids, seq.sampling.ignore_eos) {
                            seq.emit_finished(FinishReason::GrammarStop);
                            had_terminal_events = true;
                            continue;
                        }
                        Some(m)
                    }
                    Err(e) => {
                        seq.emit_error(e.to_string());
                        had_terminal_events = true;
                        continue;
                    }
                }
            } else {
                None
            };

            let pos = seq.next_decode_pos();
            match hicache.ensure_sequence_blocks_for_append(backend, &mut seq.blocks, pos, pos + 1)
            {
                Ok(()) => {
                    let seed = seq.last_token.expect("decoding seq has seed token");
                    let pt = seq.sync_page_table().to_vec();
                    let gpu_sample_rows = if self.use_device_sampler(backend, seq) {
                        let mut rows = vec![build_gpu_row_sample_req(
                            &seq.sampling, pos as u32, pre_mask.as_ref(),
                        )];
                        if backend.supports_nano_decode_policy() && !seq.sampling.is_greedy() {
                            preview_nano_draws(seq, &mut rows);
                        }
                        Some(rows)
                    } else {
                        None
                    };
                    inputs.push(DecodeSeqInput {
                        seq_id: seq.seq_id,
                        slot_id: seq.slot_id.expect("active seq has slot"),
                        tokens: vec![seed],
                        start_pos: pos,
                        page_table: pt,
                        gpu_sample_rows,
                        mrope_delta: seq.mrope_delta(),
                    });
                    runnable_indices.push(idx);
                    pre_step_pos.push(pos);
                    precomputed_mask0.push(pre_mask);
                }
                Err(VegaError::CapacityExhausted(_)) => {
                    deferred_due_to_oom = true;
                    deferred_indices.push(idx);
                    continue;
                }
                Err(e) => {
                    seq.emit_error(e.to_string());
                    had_terminal_events = true;
                }
            }
        }

        let cost_window = (self.nano_cost_metrics && backend.supports_nano_decode_policy()
            && !runnable_indices.is_empty()).then(|| CostWindow {
                started: Instant::now(), width: runnable_indices.len(), choice: None, learn_startup: false,
                energy_start: None, vision_epoch: None,
            });
        Ok(PreparedDecodeBatch {
            runnable_indices,
            inputs,
            pre_step_pos,
            drafted_per_seq: Vec::new(),
            is_grammar_ff: Vec::new(),
            precomputed_mask0,
            is_speculative: false,
            is_solo_spec: false,
            had_terminal_events,
            deferred_due_to_oom,
            deferred_indices,
            cost_window,
        })
    }

    fn finish_autoregressive(
        &mut self,
        active: &mut [Sequence],
        prepared: PreparedDecodeBatch,
        outputs: &[DecodeSeqOutput],
    ) -> Result<StepDecodeOutcome> {
        let cost_window = prepared.cost_window;
        let mut commit_us = 0;
        let mut cost_ok = true;
        let mut outcome = StepDecodeOutcome {
            committed_tokens: 0,
            had_terminal_events: prepared.had_terminal_events,
            deferred_due_to_oom: prepared.deferred_due_to_oom,
            deferred_indices: prepared.deferred_indices,
            latency_samples: Vec::with_capacity(prepared.runnable_indices.len()),
        };

        for (g_i, ((&idx, out), mask)) in prepared
            .runnable_indices
            .iter()
            .zip(outputs.iter())
            .zip(prepared.precomputed_mask0)
            .enumerate()
        {
            let seq = &mut active[idx];
            let first_token = (cost_window.is_some() && seq.generated_tokens.len() == 1)
                .then_some(seq.first_token_at).flatten();
            let res: Result<(Option<f64>, Option<f64>, bool)> = (|| {
                let sampled = if let Some(gpu_rows) = out.gpu_sampled.as_ref() {
                    if prepared.inputs[g_i].gpu_sample_rows.as_ref().is_some_and(|r| r[0].nano_draw.is_some()) {
                        seq.sampler.next_uniform_f64();
                    }
                    SampledToken {
                        token_id: gpu_rows[0].token_id,
                        logprob: f64::from(gpu_rows[0].logprob),
                        top_logprobs: Vec::new(),
                    }
                } else {
                    let raw_logits = &out.logits_per_token[0];
                    seq.sampler.sample(
                        raw_logits,
                        &seq.sampling,
                        &seq.token_counts,
                        mask.as_ref(),
                    )?
                };
                let finalize_start = cost_window.as_ref().map(|_| Instant::now());
                let (ev, finish_reason) = stage_one_token(seq, sampled, false)?;
                let lat = emit_staged_token(seq, ev);
                if let Some(window) = cost_window.as_ref()
                    && let (Some(first), Some(emitted)) = (first_token, seq.last_token_at)
                {
                    self.stats.nano_mtp_costs.record_first_decode(window.width, first, window.started, emitted);
                }
                let stopped = if let Some(fr) = finish_reason {
                    seq.emit_finished(fr);
                    true
                } else {
                    false
                };
                seq.is_first_decode_step = false;
                if let Some(started) = finalize_start {
                    commit_us += started.elapsed().as_micros() as u64;
                }
                Ok((lat.0, lat.1, stopped))
            })();
            match res {
                Ok((ttft, itl, stopped)) => {
                    outcome.committed_tokens += 1;
                    outcome.had_terminal_events |= stopped;
                    outcome.latency_samples.push((ttft, itl));
                }
                Err(e) => {
                    cost_ok = false;
                    seq.emit_error(e.to_string());
                    outcome.had_terminal_events = true;
                }
            }
        }
        if let Some(window) = cost_window && cost_ok && outcome.committed_tokens > 0 {
            self.stats.nano_mtp_costs.record(Observation {
                width: window.width, depth: Some(0), committed: outcome.committed_tokens,
                drafted: 0, accepted: 0, wall_us: window.started.elapsed().as_micros() as u64,
                commit_us, rollback_us: 0,
            }, None, None, false);
        }
        Ok(outcome)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_spec_group(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        group: &[usize],
        max_draft_per_slot: usize,
        is_solo: bool,
        max_total_tokens: usize,
    ) -> Result<PreparedDecodeBatch> {
        let vocab_size = backend.vocab_size();

        // === PASS 1: Reserve 1-token mandatory seed rows FIRST across ALL slots ===
        // This prevents speculative draft rows of slot 0 from starving slot 1's mandatory seed row!
        let mut runnable_indices = Vec::with_capacity(group.len());
        let mut pre_step_pos = Vec::with_capacity(group.len());
        let mut precomputed_mask0: Vec<Option<GrammarBitmask>> = Vec::with_capacity(group.len());
        let mut had_terminal_events = false;
        let mut deferred_due_to_oom = false;
        let mut deferred_indices = Vec::new();

        for &idx in group {
            let seq = &mut active[idx];
            let pre_mask = if let Some(g) = seq.grammar.as_ref() {
                match g.status() {
                    GrammarStatus::Error(msg) => {
                        seq.emit_error(msg);
                        had_terminal_events = true;
                        continue;
                    }
                    GrammarStatus::TerminalStop => {
                        seq.emit_finished(FinishReason::GrammarStop);
                        had_terminal_events = true;
                        continue;
                    }
                    GrammarStatus::Active => {}
                }
                let mut probe = g.clone_box();
                match probe.compute_mask(vocab_size) {
                    Ok(mut m0) => {
                        if !apply_eos_policy(&mut m0, &seq.eos_token_ids, seq.sampling.ignore_eos) {
                            seq.emit_finished(FinishReason::GrammarStop);
                            had_terminal_events = true;
                            continue;
                        }
                        Some(m0)
                    }
                    Err(e) => {
                        seq.emit_error(e.to_string());
                        had_terminal_events = true;
                        continue;
                    }
                }
            } else {
                None
            };

            let pos = seq.next_decode_pos();
            match hicache.ensure_sequence_blocks_for_append(backend, &mut seq.blocks, pos, pos + 1)
            {
                Ok(()) => {
                    runnable_indices.push(idx);
                    pre_step_pos.push(pos);
                    precomputed_mask0.push(pre_mask);
                }
                Err(VegaError::CapacityExhausted(_)) => {
                    deferred_due_to_oom = true;
                    deferred_indices.push(idx);
                }
                Err(e) => {
                    seq.emit_error(e.to_string());
                    had_terminal_events = true;
                }
            }
        }

        if runnable_indices.is_empty() {
            self.reset_nano_cost();
            return Ok(PreparedDecodeBatch {
                runnable_indices,
                inputs: Vec::new(),
                pre_step_pos,
                drafted_per_seq: Vec::new(),
                is_grammar_ff: Vec::new(),
                precomputed_mask0,
                is_speculative: true,
                is_solo_spec: is_solo,
                had_terminal_events,
                deferred_due_to_oom,
                deferred_indices,
                cost_window: None,
            });
        }

        // Group cost can only be attributed to one uniform depth on native,
        // synchronous decode. Grammar and allocator limits keep their previous policy.
        let width = runnable_indices.len();
        let cap = max_draft_per_slot.min(3);
        let piped = backend.supports_pipelined_decode()
            || (backend.supports_pipelined_batch_decode() && matches!(self.mode, ExecMode::BatchPiped { .. }));
        let measure_cost = self.nano_cost_metrics && backend.supports_nano_decode_policy()
            && !piped && !matches!(self.mode, ExecMode::MixedBatch { .. });
        let stable_only = self.cfg.nemo_mtp_stable_group_time;
        let policy_enabled = self.cfg.nemo_mtp_cost_feedback || (stable_only && stable_time_group(self.mode, width));
        let eligible = measure_cost && policy_enabled && cap > 0
            && width == group.len() && max_total_tokens >= width * (cap + 1)
            && runnable_indices.iter().all(|&i| {
                let seq = &active[i];
                seq.grammar.is_none() && seq.remaining_generation_budget() > cap
                    && !(self.cfg.adaptive_spec_backoff && seq.spec_backed_off)
            });
        let mut startup = eligible && width < 4 && self.cfg.nemo_mtp_cost_startup_tokens > 0
            && runnable_indices.iter().any(|&i| active[i].generated_tokens.len() <= self.cfg.nemo_mtp_cost_startup_tokens);
        let other_work = !self.no_image_work() || active.iter().any(|seq| seq.phase == SequencePhase::Prefilling);
        let vision_epoch = if eligible && self.nano_energy.is_some() { backend.nano_vision_epoch() } else { None };
        let energy_possible = eligible && !startup && self.nano_energy.is_some() && vision_epoch.is_some() && !other_work;
        if let Some(meter) = &self.nano_energy {
            meter.set_active(energy_possible);
        }
        let energy_start = if energy_possible { self.nano_energy.as_ref().and_then(BoardEnergyMeter::point) } else { None };
        if energy_start.is_none() {
            self.nano_cost_policy.reset_energy();
        }
        let choice = if eligible {
            let mut group_ids: Vec<_> = runnable_indices.iter().map(|&i| active[i].seq_id).collect();
            if stable_only {
                startup = !self.nano_cost_policy.stable_group_ready(&mut group_ids, cap, other_work, startup);
            }
            if startup {
                self.nano_cost_policy.warm_start(&group_ids, cap, other_work);
                None
            } else {
                let high_acceptance = runnable_indices.iter().all(|&i| active[i].spec_acceptance_ema >= 0.85);
                let remaining = runnable_indices.iter().map(|&i| active[i].remaining_generation_budget()).min().unwrap_or(0);
                Some(self.nano_cost_policy.choose(&group_ids, cap, high_acceptance, other_work, energy_start.is_some(), remaining))
            }
        } else {
            self.reset_nano_cost();
            None
        };
        let cost_window = measure_cost.then(|| CostWindow {
            started: Instant::now(), width, choice, learn_startup: startup,
            energy_start,
            vision_epoch,
        });

        // === PASS 2: Compute verified `llguidance` jump-forward proposals OR per-slot DFlash2 widths,
        //             applying adaptive speculative backoff AND hard `max_total_tokens` trimming! ===
        let mut ff_proposals: Vec<Option<Vec<TokenId>>> = vec![None; runnable_indices.len()];
        let mut desired_k: Vec<usize> = vec![0; runnable_indices.len()];

        for (g_i, &idx) in runnable_indices.iter().enumerate() {
            let seq = &mut active[idx];
            let rem_extra = seq.remaining_generation_budget().saturating_sub(1);
            if rem_extra == 0 {
                continue;
            }

            // Try verified `llguidance` `compute_ff_tokens()` Jump-Forward in greedy mode!
            if self.enable_grammar_jump_forward && seq.sampling.is_greedy() {
                if let (Some(g), Some(m0)) =
                    (seq.grammar.as_ref(), precomputed_mask0[g_i].as_ref())
                {
                    let max_ff = self.cfg.max_draft_tokens.max(max_draft_per_slot).min(rem_extra);
                    let ff = propose_verified_grammar_ff_tokens(
                        g.as_ref(),
                        m0,
                        vocab_size,
                        &seq.eos_token_ids,
                        &seq.sampling.stop_token_ids,
                        seq.sampling.ignore_eos,
                        max_ff,
                    );
                    if !ff.is_empty() {
                        desired_k[g_i] = ff.len();
                        ff_proposals[g_i] = Some(ff);
                        continue;
                    }
                }
            }

            if max_draft_per_slot == 0 {
                continue;
            }

            // Per-sequence acceptance EMA adaptive backoff
            if self.cfg.adaptive_spec_backoff && seq.spec_backed_off {
                if seq.spec_probe_countdown > 0 {
                    seq.spec_probe_countdown -= 1;
                    self.stats.backoff_skips += 1;
                    desired_k[g_i] = 0;
                    continue;
                }
                // Periodic recovery probe with small width
                seq.spec_probe_countdown = self.cfg.backoff_probe_interval.max(1);
                desired_k[g_i] = 2.min(max_draft_per_slot).min(rem_extra);
                continue;
            }

            let cap = max_draft_per_slot.min(rem_extra);
            desired_k[g_i] = if let Some(choice) = choice {
                choice.depth
            } else if self.cfg.nemo_adaptive_mtp && backend.supports_nano_decode_policy() {
                seq.nano_feedback.begin(group.len(), seq.spec_acceptance_ema, cap)
            } else {
                cap
            };
        }

        // Enforce hard `max_total_tokens` cap by trimming speculative widths evenly across slots!
        let max_extra_budget = max_total_tokens.saturating_sub(runnable_indices.len());
        let mut total_extra: usize = desired_k.iter().sum();
        while total_extra > max_extra_budget {
            // Decrement the slot currently requesting the widest speculative window
            let Some((max_i, &v)) = desired_k
                .iter()
                .enumerate()
                .max_by_key(|&(_, &k)| k)
            else {
                break;
            };
            if v == 0 {
                break;
            }
            desired_k[max_i] -= 1;
            if let Some(ff) = ff_proposals[max_i].as_mut() {
                ff.truncate(desired_k[max_i]);
                if ff.is_empty() {
                    ff_proposals[max_i] = None;
                }
            }
            total_extra -= 1;
        }

        // Reserve extra speculative/FF blocks per slot (shrinking `k -> 0` gracefully on L1 OOM;
        // seed row `pos + 1` is ALREADY safely reserved!).
        let mut per_seq_k = vec![0usize; runnable_indices.len()];
        let mut draft_requests = Vec::with_capacity(runnable_indices.len());

        for (g_i, &idx) in runnable_indices.iter().enumerate() {
            let seq = &mut active[idx];
            let pos = pre_step_pos[g_i];
            let mut k = desired_k[g_i];
            while k > 0 {
                match hicache.ensure_sequence_blocks_for_append(
                    backend,
                    &mut seq.blocks,
                    pos + 1,
                    pos + 1 + k,
                ) {
                    Ok(()) => break,
                    Err(VegaError::CapacityExhausted(_)) => {
                        k = if k > 2 { k / 2 } else { k - 1 };
                    }
                    Err(e) => {
                        // Roll back all tentatively provisioned blocks and fail cleanly
                        for (&r_idx, &r_pos) in runnable_indices.iter().zip(pre_step_pos.iter()) {
                            let _ = hicache
                                .rollback_sequence_blocks(&mut active[r_idx].blocks, r_pos);
                            let _ = active[r_idx].sync_page_table();
                        }
                        active[idx].emit_error(e.to_string());
                        return Err(e);
                    }
                }
            }
            per_seq_k[g_i] = k;
            if let Some(ff) = ff_proposals[g_i].as_mut() {
                ff.truncate(k);
                if ff.is_empty() {
                    ff_proposals[g_i] = None;
                }
            } else if k > 0 {
                // Stochastic drafting only pays off when verify couples on `q` (Leviathan);
                // every other slot drafts greedily against an independent target sample.
                let leviathan = uses_leviathan_verify(backend, seq);
                let pt = seq.sync_page_table().to_vec();
                draft_requests.push(DraftSlotRequest {
                    seq_id: seq.seq_id,
                    slot_id: seq.slot_id.expect("active seq has slot"),
                    seed_token: seq.last_token.expect("decoding seq has seed token"),
                    next_pos: pos,
                    draft_tokens: k,
                    page_table: pt,
                    temperature: if leviathan { seq.sampling.temperature } else { 0.0 },
                    top_p: seq.sampling.top_p,
                    top_k: seq.sampling.top_k as u32,
                    philox_seed: philox_seed(&seq.sampling),
                });
            }
        }

        // === PASS 3: Batched multi-slot DFlash2 draft call for non-FF slots ===
        let mut draft_map = std::collections::HashMap::new();
        if !draft_requests.is_empty() {
            let draft_res: Result<()> = (|| {
                let input = DraftBatchInput { slots: draft_requests };
                let draft_out = backend.draft_dflash2_batch(&input)?;
                if draft_out.results.len() != input.slots.len() {
                    return Err(VegaError::Internal(format!(
                        "draft output count {} != request count {}",
                        draft_out.results.len(),
                        input.slots.len()
                    )));
                }
                for (req, res) in input.slots.iter().zip(draft_out.results) {
                    if res.seq_id != req.seq_id {
                        return Err(VegaError::Internal(format!(
                            "draft output seq_id mismatch: got {}, expected {}",
                            res.seq_id, req.seq_id
                        )));
                    }
                    let mut toks = res.draft_tokens;
                    toks.truncate(req.draft_tokens);
                    let mut proposals = res.proposals;
                    if let Some(p) = proposals.as_mut() {
                        p.truncate(toks.len());
                    }
                    draft_map.insert(req.seq_id, (toks, proposals));
                }
                Ok(())
            })();
            if let Err(e) = draft_res {
                let _ = backend.quiesce();
                for (&idx, &pos) in runnable_indices.iter().zip(pre_step_pos.iter()) {
                    let _ = hicache.rollback_sequence_blocks(&mut active[idx].blocks, pos);
                    let _ = active[idx].sync_page_table();
                    active[idx].emit_error(format!("DFlash2 draft error: {e}"));
                }
                return Err(e);
            }
        }

        // === PASS 4: Build verify inputs, trimming any unused L1 reservations if drafter
        //             returned fewer tokens than requested! ===
        let mut inputs = Vec::with_capacity(runnable_indices.len());
        let mut drafted_per_seq: Vec<Vec<TokenId>> = Vec::with_capacity(runnable_indices.len());
        let mut is_grammar_ff: Vec<bool> = Vec::with_capacity(runnable_indices.len());

        for (g_i, &idx) in runnable_indices.iter().enumerate() {
            let seq = &mut active[idx];
            let pos = pre_step_pos[g_i];
            let reserved_k = per_seq_k[g_i];

            let (mut drafts, proposals, used_ff): (Vec<TokenId>, Option<Vec<DraftProposal>>, bool) =
                if let Some(ff) = ff_proposals[g_i].take() {
                    (ff, None, true)
                } else {
                    let (mut d, mut p) = draft_map.remove(&seq.seq_id).unwrap_or_default();
                    d.truncate(reserved_k);
                    if let Some(p) = p.as_mut() {
                        p.truncate(d.len());
                    }
                    (d, p, false)
                };

            // If GPU sampling is supported and eligible for this sequence, pre-compute any
            // grammar lookahead masks now so we trim illegal draft tokens BEFORE running Stage 0/1
            // and sample directly on Stage 1 GPU without downloading `1 MiB/row` FP32 logits!
            let gpu_sample_rows = if self.use_device_sampler(backend, seq) {
                if let Some(g) = seq.grammar.as_ref() {
                    match disposable_grammar_lookahead(
                        g.as_ref(),
                        precomputed_mask0[g_i].clone(),
                        &drafts,
                        vocab_size,
                        &seq.eos_token_ids,
                        seq.sampling.ignore_eos,
                    ) {
                        Ok((eff_k, masks)) => {
                            drafts.truncate(eff_k);
                            let rows = (0..=eff_k)
                                .map(|i| {
                                    build_gpu_row_sample_req(
                                        &seq.sampling,
                                        (pos + i) as u32,
                                        masks[i].as_ref(),
                                    )
                                })
                                .collect();
                            Some(rows)
                        }
                        Err(_) => None,
                    }
                } else {
                    // Draft rows carry the proposal each draft was sampled from (exact Leviathan
                    // accept/residual on GPU); the trailing bonus row samples `p` directly.
                    let mut rows: Vec<_> = (0..=drafts.len())
                        .map(|i| {
                            let mut req =
                                build_gpu_row_sample_req(&seq.sampling, (pos + i) as u32, None);
                            req.draft = proposals.as_ref().and_then(|p| p.get(i)).map(|&proposal| {
                                GpuDraftVerify {
                                    draft_token: drafts[i],
                                    proposal,
                                }
                            });
                            req
                        })
                        .collect();
                    if backend.supports_nano_decode_policy() && !seq.sampling.is_greedy() {
                        preview_nano_draws(seq, &mut rows);
                    }
                    Some(rows)
                }
            } else {
                None
            };

            // Trim unused L1 block reservations immediately when drafter/grammar produced `< reserved_k`!
            if drafts.len() < reserved_k {
                let _ = hicache.rollback_sequence_blocks(&mut seq.blocks, pos + 1 + drafts.len());
            }

            let mut window_tokens = Vec::with_capacity(1 + drafts.len());
            window_tokens.push(seq.last_token.expect("seed token"));
            window_tokens.extend_from_slice(&drafts);

            let pt = seq.sync_page_table().to_vec();
            inputs.push(DecodeSeqInput {
                seq_id: seq.seq_id,
                slot_id: seq.slot_id.expect("slot"),
                tokens: window_tokens,
                start_pos: pos,
                page_table: pt,
                gpu_sample_rows,
                mrope_delta: seq.mrope_delta(),
            });
            drafted_per_seq.push(drafts);
            is_grammar_ff.push(used_ff);
        }

        Ok(PreparedDecodeBatch {
            runnable_indices,
            inputs,
            pre_step_pos,
            drafted_per_seq,
            is_grammar_ff,
            precomputed_mask0,
            is_speculative: true,
            is_solo_spec: is_solo,
            had_terminal_events,
            deferred_due_to_oom,
            deferred_indices,
            cost_window,
        })
    }

    fn finish_spec_group(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        prepared: PreparedDecodeBatch,
        verify_outputs: &[DecodeSeqOutput],
    ) -> Result<StepDecodeOutcome> {
        self.finish_spec_group_inner(backend, hicache, active, prepared, verify_outputs, None)
    }

    fn finish_spec_group_inner(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        mut prepared: PreparedDecodeBatch,
        verify_outputs: &[DecodeSeqOutput],
        piped_bank_defer: Option<(u8, bool)>,
    ) -> Result<StepDecodeOutcome> {
        let vocab_size = backend.vocab_size();
        let host_snaps = backend.uses_host_rollback_snapshots();
        let batch_device_finalize = !host_snaps && piped_bank_defer.is_some();
        let cost_window = prepared.cost_window.take();
        let mut commit_us = 0;
        let mut rollback_us = 0;
        let mut confirmed_drafts = 0;
        let mut cost_ok = true;

        let mut outcome = StepDecodeOutcome {
            committed_tokens: 0,
            had_terminal_events: prepared.had_terminal_events,
            deferred_due_to_oom: prepared.deferred_due_to_oom,
            deferred_indices: std::mem::take(&mut prepared.deferred_indices),
            latency_samples: Vec::new(),
        };

        struct PendingEmission {
            idx: usize,
            staged_events: Vec<GeneratedTokenEvent>,
            terminal_finish: Option<FinishReason>,
            kept_kv_len: usize,
            needs_rollback: bool,
        }

        let mut device_decisions: Vec<SlotVerifyDecision> =
            Vec::with_capacity(prepared.runnable_indices.len());
        let mut pending_emissions: Vec<PendingEmission> = Vec::new();

        for (g_i, &idx) in prepared.runnable_indices.iter().enumerate() {
            let seq = &mut active[idx];
            let first_token = (cost_window.is_some() && seq.generated_tokens.len() == 1)
                .then_some(seq.first_token_at).flatten();
            let drafts = &prepared.drafted_per_seq[g_i];
            let used_ff = prepared.is_grammar_ff[g_i];
            let mask0_pre = prepared.precomputed_mask0[g_i].take();
            let out = &verify_outputs[g_i];
            let start_pos = prepared.pre_step_pos[g_i];
            let k = drafts.len();

            let seq_res: Result<(usize, bool, Vec<LatencySample>)> = (|| {
                let (accepted, committed_tokens) = if let Some(gpu_rows) = out.gpu_sampled.as_ref()
                {
                    let (acc, comm) = verify_gpu_sampled_rows(gpu_rows, drafts);
                    if prepared.inputs[g_i].gpu_sample_rows.as_ref().is_some_and(|r| r[0].nano_draw.is_some()) {
                        for _ in &comm { seq.sampler.next_uniform_f64(); }
                    }
                    self.stats
                        .telemetry
                        .record_verify_rows(gpu_rows, 0, (acc + 1).min(gpu_rows.len()));
                    (acc, comm)
                } else {
                    let (effective_k, grammar_masks) = if let Some(g) = seq.grammar.as_ref() {
                        let (valid_drafts, masks) = disposable_grammar_lookahead(
                            g.as_ref(),
                            mask0_pre,
                            drafts,
                            vocab_size,
                            &seq.eos_token_ids,
                            seq.sampling.ignore_eos,
                        )?;
                        (valid_drafts, Some(masks))
                    } else {
                        (k, None)
                    };

                    let eff_drafts = &drafts[..effective_k];
                    let logit_refs: Vec<&[f32]> = out.logits_per_token[..=effective_k]
                        .iter()
                        .map(Vec::as_slice)
                        .collect();

                    let verify_res = verify_speculative_tokens(
                        &mut seq.sampler,
                        eff_drafts,
                        None,
                        &logit_refs,
                        &seq.sampling,
                        &seq.token_counts,
                        grammar_masks.as_deref(),
                    )?;
                    (verify_res.accepted_count, verify_res.committed_tokens)
                };

                let n_committed = committed_tokens.len();
                seq.nano_feedback.finish(k, n_committed);
                self.record_spec_telemetry(seq, accepted, k, used_ff, prepared.is_solo_spec);

                // Stage token mutations FIRST (WITHOUT publishing SSE `Token`/`Finished` yet!)
                let finalize_start = cost_window.as_ref().map(|_| Instant::now());
                let mut staged_events = Vec::with_capacity(n_committed);
                let mut terminal_finish: Option<FinishReason> = None;
                for (c_i, tok_sample) in committed_tokens.into_iter().enumerate() {
                    let is_spec = c_i < accepted;
                    let (ev, finish_reason) = stage_one_token(seq, tok_sample, is_spec)?;
                    staged_events.push(ev);
                    if let Some(fr) = finish_reason {
                        terminal_finish = Some(fr);
                        break;
                    }
                }
                let actually_committed = staged_events.len();
                seq.is_first_decode_step = false;

                // Perform ALL device & KV block rollbacks BEFORE publishing SSE events!
                let last_kept_idx = actually_committed - 1;
                let kept_kv_len = start_pos + actually_committed;
                let executed_kv_len = start_pos + 1 + k;
                let needs_rollback = last_kept_idx < k || kept_kv_len < executed_kv_len;
                let slot_id = seq.slot_id.expect("slot");

                if batch_device_finalize {
                    if needs_rollback {
                        let last_kept_pos = start_pos + last_kept_idx;
                        let pt = seq.sync_page_table();
                        let pg = pt
                            .get(last_kept_pos / (TOKENS_PER_PAGE as usize))
                            .copied()
                            .ok_or_else(|| {
                                VegaError::InvalidLayout(format!(
                                    "rollback page_table missing page for pos {last_kept_pos}"
                                ))
                            })?;
                        device_decisions.push(SlotVerifyDecision::Rollback {
                            slot_id,
                            last_kept_idx,
                            kept_kv_len,
                            last_kept_page: pg,
                        });
                        if accepted < k || n_committed != actually_committed {
                            self.stats.rollbacks += 1;
                        }
                    } else {
                        device_decisions.push(SlotVerifyDecision::Commit {
                            slot_id,
                            committed_tokens: actually_committed,
                        });
                    }
                    pending_emissions.push(PendingEmission {
                        idx,
                        staged_events,
                        terminal_finish,
                        kept_kv_len,
                        needs_rollback,
                    });
                    return Ok((0, false, Vec::new()));
                }

                if needs_rollback {
                    let last_kept_pos = start_pos + last_kept_idx;
                    let pt = seq.sync_page_table();
                    let pg = pt
                        .get(last_kept_pos / (TOKENS_PER_PAGE as usize))
                        .copied()
                        .ok_or_else(|| {
                            VegaError::InvalidLayout(format!(
                                "rollback page_table missing page for pos {last_kept_pos}"
                            ))
                        })?;
                    if host_snaps {
                        backend.rollback_slot_state(
                            slot_id,
                            &out.post_token_gdn[last_kept_idx],
                            &out.post_token_taps[last_kept_idx],
                            Some((pg, &out.post_token_tail_idx[last_kept_idx])),
                        )?;
                    } else {
                        backend.rollback_slot_device_verify(
                            slot_id,
                            last_kept_idx,
                            kept_kv_len,
                            pg,
                        )?;
                    }
                    hicache.rollback_sequence_blocks(&mut seq.blocks, kept_kv_len)?;
                    let _ = seq.sync_page_table();
                    if accepted < k || n_committed != actually_committed {
                        self.stats.rollbacks += 1;
                    }
                } else if !host_snaps {
                    backend.commit_slot_device_verify(slot_id, actually_committed)?;
                }

                // Rollback succeeded -> NOW publish staged Token and optional Finished events!
                let mut latencies = Vec::with_capacity(staged_events.len());
                for (i, ev) in staged_events.into_iter().enumerate() {
                    latencies.push(emit_staged_token(seq, ev));
                    if i == 0 && let Some(window) = cost_window.as_ref()
                        && let (Some(first), Some(emitted)) = (first_token, seq.last_token_at)
                    {
                        self.stats.nano_mtp_costs.record_first_decode(window.width, first, window.started, emitted);
                    }
                }
                let had_finish = if let Some(fr) = terminal_finish {
                    seq.emit_finished(fr);
                    true
                } else {
                    false
                };

                if let Some(started) = finalize_start {
                    let elapsed = started.elapsed().as_micros() as u64;
                    if needs_rollback { rollback_us += elapsed; } else { commit_us += elapsed; }
                    confirmed_drafts += accepted.min(actually_committed);
                }
                Ok((actually_committed, had_finish, latencies))
            })();

            match seq_res {
                Ok((n, had_finish, lats)) => {
                    outcome.committed_tokens += n;
                    outcome.had_terminal_events |= had_finish;
                    outcome.latency_samples.extend(lats);
                }
                Err(e) => {
                    cost_ok = false;
                    seq.emit_error(e.to_string());
                    outcome.had_terminal_events = true;
                }
            }
        }

        // Batched device finalize for pipelined HIP backend: ONE lock & ONE Stage 1 sync before
        // publishing any staged SSE events (strict zero-ghost-token parity invariant!).
        if batch_device_finalize && !device_decisions.is_empty() {
            let (bank, defer_stage0) = piped_bank_defer.expect("batch_device_finalize");
            if let Err(e) =
                backend.finalize_decode_group_verify(bank, &device_decisions, defer_stage0)
            {
                let _ = backend.quiesce();
                for pe in pending_emissions {
                    active[pe.idx].emit_error(format!("pipelined decode finalize error: {e}"));
                }
                outcome.had_terminal_events = true;
                return Err(e);
            }
            for PendingEmission {
                idx,
                staged_events,
                terminal_finish,
                kept_kv_len,
                needs_rollback,
            } in pending_emissions
            {
                let seq = &mut active[idx];
                if needs_rollback {
                    if let Err(e) = hicache.rollback_sequence_blocks(&mut seq.blocks, kept_kv_len) {
                        seq.emit_error(e.to_string());
                        outcome.had_terminal_events = true;
                        continue;
                    }
                    let _ = seq.sync_page_table();
                }
                let n = staged_events.len();
                for ev in staged_events {
                    outcome.latency_samples.push(emit_staged_token(seq, ev));
                }
                if let Some(fr) = terminal_finish {
                    seq.emit_finished(fr);
                    outcome.had_terminal_events = true;
                }
                outcome.committed_tokens += n;
            }
        }

        if let Some(window) = cost_window {
            // Do not attribute work from failed or incomplete verification to
            // a successful depth. Grammar jumps and mixed depths are reported separately.
            if cost_ok && outcome.committed_tokens > 0 && !batch_device_finalize {
                let depth = prepared.drafted_per_seq.first().map(Vec::len).filter(|&depth| {
                    prepared.drafted_per_seq.iter().all(|d| d.len() == depth)
                        && !prepared.is_grammar_ff.iter().any(|&ff| ff)
                });
                let wall_us = window.started.elapsed().as_micros() as u64;
                let observation = Observation {
                    width: window.width, depth, committed: outcome.committed_tokens,
                    drafted: prepared.drafted_per_seq.iter().map(Vec::len).sum(), accepted: confirmed_drafts,
                    wall_us, commit_us, rollback_us,
                };
                let energy = if self.no_image_work() && backend.nano_vision_epoch() == window.vision_epoch {
                    window.energy_start.and_then(|start| {
                        self.nano_energy.as_ref().and_then(BoardEnergyMeter::point).and_then(|end| start.delta(end))
                    })
                } else { None };
                if window.learn_startup && !outcome.deferred_due_to_oom {
                    if self.cfg.nemo_mtp_stable_group_time {
                        // Different per-request depths still represent one completed group round.
                        self.nano_cost_policy.completed_legacy_window();
                    }
                    if let Some(depth) = depth {
                        self.nano_cost_policy.observe_startup(depth, observation.committed, wall_us);
                    }
                }
                let block = window.choice.and_then(|choice| {
                    if depth == Some(choice.depth) && !outcome.deferred_due_to_oom {
                        self.nano_cost_policy.observe(choice, observation.committed, wall_us, energy)
                    } else {
                        self.nano_cost_policy.reject();
                        None
                    }
                });
                self.stats.nano_mtp_costs.record(observation, window.choice, block, window.learn_startup);
            } else if self.cfg.nemo_mtp_stable_group_time {
                self.reset_nano_cost();
            } else {
                self.nano_cost_policy.reject();
            }
            if !active.iter().any(|seq| seq.phase == SequencePhase::Decoding) {
                self.reset_nano_cost();
            }
        }
        Ok(outcome)
    }

    /// Feed one `SoloPw2` window into the sequence's adaptive tier (stochastic sequences only).
    fn observe_solo_window(
        &mut self,
        seq: &mut Sequence,
        accepted: usize,
        drafted: usize,
        window_len: usize,
        used_ff: bool,
    ) {
        if used_ff || drafted == 0 || seq.sampling.is_greedy() || !self.cfg.solo_window.adaptive {
            return;
        }
        let full_window = accepted == drafted && drafted >= window_len;
        match seq.solo_window.observe(
            &self.cfg.solo_window,
            seq.spec_acceptance_ema,
            full_window,
        ) {
            SoloWindowTransition::Promoted => self.stats.telemetry.solo_window_promotions += 1,
            SoloWindowTransition::Demoted => self.stats.telemetry.solo_window_demotions += 1,
            SoloWindowTransition::Unchanged => {}
        }
    }

    fn use_device_sampler(&self, backend: &dyn StageBackend, seq: &Sequence) -> bool {
        (self.cfg.nemo_gpu_sampling && backend.supports_nano_decode_policy()
            && seq.grammar.is_none() && nano_draw_eligible(&seq.sampling))
            || (backend.supports_gpu_sampling() && is_gpu_sample_eligible(&seq.sampling))
            || (self.cfg.nemo_gpu_greedy
                && backend.supports_unmasked_gpu_greedy()
                && (seq.grammar.is_none()
                    || (self.cfg.nemo_gpu_grammar && backend.supports_nano_decode_policy()))
                && nano_greedy_eligible(&seq.sampling))
    }

    fn adapt_solo_window(&mut self, _accepted: usize, _drafted: usize) {
        // On HBM2-bound gfx906 decode, `T=2..8` reads the same weights once (~identical latency)
        // and DFlash2 always computes all 7 draft tokens in a single block-8 pass (`~3.4 ms`).
        // Pinning solo window at `cap` (`7`) avoids truncating high-acceptance runs AND keeps a
        // single warm `T=8` monolithic HIP graph without recapture churn.
        let cap = self.cfg.max_draft_tokens.min(7).max(self.cfg.min_draft_tokens);
        self.solo_window_len = cap;
    }
}

fn verify_gpu_sampled_rows(
    gpu_rows: &[vegart_hip::backend::GpuSampledRow],
    drafts: &[TokenId],
) -> (usize, Vec<SampledToken>) {
    let k = drafts.len();
    let mut acc = 0usize;
    let mut comm = Vec::with_capacity(k + 1);
    let mut all_matched = true;
    for (i, &draft_tok) in drafts.iter().enumerate() {
        let row = gpu_rows[i];
        let tok = SampledToken {
            token_id: row.token_id,
            logprob: f64::from(row.logprob),
            top_logprobs: Vec::new(),
        };
        if row.token_id == draft_tok {
            acc += 1;
            comm.push(tok);
        } else {
            comm.push(tok);
            all_matched = false;
            break;
        }
    }
    if all_matched {
        let bonus = gpu_rows[k];
        comm.push(SampledToken {
            token_id: bonus.token_id,
            logprob: f64::from(bonus.logprob),
            top_logprobs: Vec::new(),
        });
    }
    (acc, comm)
}

fn remap_prepared_indices(
    seq_ids: &[SeqId],
    active: &[Sequence],
    prepared: &mut PreparedDecodeBatch,
) -> Result<()> {
    let mut remapped = Vec::with_capacity(seq_ids.len());
    for &sid in seq_ids {
        let idx = active
            .iter()
            .position(|s| s.seq_id == sid)
            .ok_or_else(|| {
                VegaError::Internal(format!(
                    "in-flight pipelined decode sequence {sid} missing from active queue"
                ))
            })?;
        remapped.push(idx);
    }
    prepared.runnable_indices = remapped;
    Ok(())
}

fn merge_step_outcomes(dst: &mut StepDecodeOutcome, src: StepDecodeOutcome) {
    dst.committed_tokens += src.committed_tokens;
    dst.had_terminal_events |= src.had_terminal_events;
    dst.deferred_due_to_oom |= src.deferred_due_to_oom;
    dst.deferred_indices.extend(src.deferred_indices);
    dst.latency_samples.extend(src.latency_samples);
}

/// Strictly validate EVERY decode/verify output row BEFORE committing or rolling back any slot:
/// checks output count, exact `seq_id`, row counts, exact `vocab_size`, finiteness of every logit,
/// and exact GDN, DFlash2 tap, and Stage 0/1 trailing `idx_pooled` snapshot byte sizes.
pub(crate) fn validate_decode_outputs(
    inputs: &[DecodeSeqInput],
    outputs: &[DecodeSeqOutput],
    backend: &dyn StageBackend,
) -> Result<()> {
    if outputs.len() != inputs.len() {
        return Err(VegaError::Internal(format!(
            "decode output count {} != input count {}",
            outputs.len(),
            inputs.len()
        )));
    }
    let vocab_size = backend.vocab_size();
    let gdn_bytes = backend.gdn_snapshot_bytes();
    let tap_bytes = backend.tap_snapshot_bytes();
    let idx_bytes = backend.idx_page_bytes();

    for (inp, out) in inputs.iter().zip(outputs.iter()) {
        if out.seq_id != inp.seq_id {
            return Err(VegaError::Internal(format!(
                "decode output seq_id mismatch: got {}, expected {}",
                out.seq_id, inp.seq_id
            )));
        }
        let n = inp.tokens.len();
        let host_snaps = backend.uses_host_rollback_snapshots();
        if let Some(gpu_rows) = out.gpu_sampled.as_ref() {
            if inp.gpu_sample_rows.is_none() {
                return Err(VegaError::Internal(format!(
                    "unexpected gpu_sampled output when gpu_sample_rows was None for {}",
                    inp.seq_id
                )));
            }
            if gpu_rows.len() != n {
                return Err(VegaError::Internal(format!(
                    "decode output gpu_sampled row count {} != expected {n} for {}",
                    gpu_rows.len(),
                    inp.seq_id
                )));
            }
            for (r, row) in gpu_rows.iter().enumerate() {
                if row.token_id.as_usize() >= vocab_size {
                    return Err(VegaError::Internal(format!(
                        "decode GPU-sampled token {} >= vocab_size {vocab_size} for {} row {r}",
                        row.token_id, inp.seq_id
                    )));
                }
                if !row.logprob.is_finite() {
                    return Err(VegaError::Internal(format!(
                        "decode GPU-sampled non-finite logprob for {} row {r}",
                        inp.seq_id
                    )));
                }
            }
        } else if out.logits_per_token.len() != n {
            return Err(VegaError::Internal(format!(
                "decode output logit row count {} != expected {n} for {}",
                out.logits_per_token.len(),
                inp.seq_id
            )));
        }
        if host_snaps
            && (out.post_token_gdn.len() != n
                || out.post_token_taps.len() != n
                || out.post_token_tail_idx.len() != n)
        {
            return Err(VegaError::Internal(format!(
                "decode output row count mismatch for {} (expected {n})",
                inp.seq_id
            )));
        }
        for r in 0..n {
            if out.gpu_sampled.is_none() {
                if out.logits_per_token[r].len() != vocab_size {
                    return Err(VegaError::Internal(format!(
                        "decode output logit width {} != vocab_size {vocab_size} for {} row {r}",
                        out.logits_per_token[r].len(),
                        inp.seq_id
                    )));
                }
                if guard_no_nan_inf(&out.logits_per_token[r]).is_err() {
                    return Err(VegaError::Internal(format!(
                        "decode output non-finite logit for {} row {r}",
                        inp.seq_id
                    )));
                }
            }
            if host_snaps {
                if out.post_token_gdn[r].len() != gdn_bytes {
                    return Err(VegaError::Internal(format!(
                        "decode output GDN snapshot len {} != expected {gdn_bytes} for {} row {r}",
                        out.post_token_gdn[r].len(),
                        inp.seq_id
                    )));
                }
                if out.post_token_taps[r].len() != tap_bytes {
                    return Err(VegaError::Internal(format!(
                        "decode output tap snapshot len {} != expected {tap_bytes} for {} row {r}",
                        out.post_token_taps[r].len(),
                        inp.seq_id
                    )));
                }
                if out.post_token_tail_idx[r][0].len() != idx_bytes
                    || out.post_token_tail_idx[r][1].len() != idx_bytes
                {
                    return Err(VegaError::Internal(format!(
                        "decode output tail_idx len ({}, {}) != expected {idx_bytes} for {} row {r}",
                        out.post_token_tail_idx[r][0].len(),
                        out.post_token_tail_idx[r][1].len(),
                        inp.seq_id
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Returns `true` when `params` can execute directly on Stage 1 GPU via `vegart_gpu_sample_batch`
/// with 100% parity (zero `top_logprobs`, zero penalties/logit_bias/min_p, no `ignore_eos`).
fn is_gpu_sample_eligible(params: &SamplingParams) -> bool {
    plain_device_row(params)
        && params.min_p == 0.0
        && (params.is_greedy() || params.temperature > 0.0)
}

// Greedy selection ignores probability cutoffs, including Nano's default min_p.
// A requested logprob or any modification of the row still needs the CPU path.
fn nano_greedy_eligible(params: &SamplingParams) -> bool {
    params.is_greedy() && params.logprob_token_ids.is_empty() && plain_device_row(params)
}

fn nano_draw_eligible(p: &SamplingParams) -> bool {
    !p.is_greedy() && p.logprob_token_ids.is_empty() && plain_device_row(p)
        && (0.01..=10.0).contains(&p.temperature)
        && ((2..=64).contains(&p.top_k) || (p.top_k == 0 && p.min_p > 0.0))
}

// Preview the exact ChaCha draw for each verification row. A rejected
// suffix consumes no random numbers. Dense fallback advances the real RNG
// in the CPU sampler, just as before.
fn preview_nano_draws(seq: &Sequence, rows: &mut [GpuRowSampleRequest]) {
    let mut rng = seq.sampler.clone();
    for row in rows {
        row.nano_draw = Some((rng.next_uniform_f64(), seq.sampling.min_p));
    }
}

/// A serial sub-batch is not the full set of decoding requests.
fn stable_time_group(mode: ExecMode, width: usize) -> bool {
    (2..=3).contains(&width) && matches!(mode, ExecMode::BatchPiped { group_a_slots, group_b_slots, .. }
        if group_a_slots + group_b_slots == width)
}

fn target_only_batch(threshold: usize, active_decoders: usize) -> bool {
    threshold >= 2 && active_decoders >= threshold
}

// Two decoders share a single verification sweep. With three, overlap
// only while all participants clear Nano's high-acceptance threshold.
// Keep mode 2 behavior for larger groups if the cutoff is disabled.
fn nano_overlap(mode: u8, width: usize, mut acceptance: impl Iterator<Item = f64>) -> bool {
    match (mode, width) {
        (_, 0 | 1) => false,
        (3, 2) => false,
        (3, 3) => acceptance.all(|rate| rate >= crate::sequence::NANO_HIGH_ACCEPTANCE),
        (2 | 3, _) => true,
        _ => false,
    }
}

fn mixed_draft_limit(decoders: usize, cap: usize, paused: bool) -> usize {
    if paused {
        return 0;
    }
    cap.min(match decoders {
        2 => 3,
        3 | 4 => 1,
        _ => 0,
    })
}

fn plain_device_row(params: &SamplingParams) -> bool {
    !params.logprobs
        && params.top_logprobs == 0
        && !params.ignore_eos
        && (params.repetition_penalty - 1.0).abs() <= f32::EPSILON
        && params.frequency_penalty == 0.0
        && params.presence_penalty == 0.0
        && params.logit_bias.is_empty()
        && params.allowed_token_ids.is_empty()
}

/// Philox key shared by the DFlash2 proposal walk and the GPU sampler. Requests reach here with a
/// resolved seed (`Sequence::from_request`), so the fallback only serves internally built params.
fn philox_seed(params: &SamplingParams) -> u64 {
    params
        .seed
        .unwrap_or(vegart_core::sampling::FALLBACK_SAMPLING_SEED)
}

/// `true` when this sequence's speculative rows are verified on GPU with exact Leviathan
/// acceptance against the DFlash2 proposal: stochastic, GPU-sampleable, grammar-free (grammar
/// lookahead truncation would condition the draft distribution), and inside the exact top-K
/// sampler's coverage (`1 <= top_k <= 64`, or `top_k == 0` with a `top_p` nucleus).
fn uses_leviathan_verify(backend: &dyn StageBackend, seq: &Sequence) -> bool {
    let p = &seq.sampling;
    backend.supports_gpu_sampling()
        && seq.grammar.is_none()
        && !p.is_greedy()
        && is_gpu_sample_eligible(p)
        && ((1..=64).contains(&p.top_k) || (p.top_k == 0 && p.top_p < 1.0))
}

fn build_gpu_row_sample_req(
    params: &SamplingParams,
    logical_pos: u32,
    mask: Option<&GrammarBitmask>,
) -> GpuRowSampleRequest {
    GpuRowSampleRequest {
        nano_draw: None,
        temperature: if params.is_greedy() {
            0.0
        } else {
            params.temperature
        },
        top_p: params.top_p,
        top_k: params.top_k as u32,
        philox_seed: philox_seed(params),
        logical_pos,
        grammar_mask: mask.map(|m| m.words.clone()),
        draft: None,
        compute_logprob: params.logprobs,
    }
}

/// Enforce one unified EOS policy across the sampler and grammar bitmask.
pub(crate) fn apply_eos_policy(
    mask: &mut GrammarBitmask,
    eos_ids: &[TokenId],
    ignore_eos: bool,
) -> bool {
    if ignore_eos {
        for &eos in eos_ids {
            mask.clear_token(eos);
        }
    }
    mask.any_allowed()
}

/// Propose a verified forced-token (`compute_ff_tokens`) jump-forward chain on a disposable clone.
///
/// Safety invariant (zero silent logit/probability distortion):
/// Every proposed token MUST be the **unique singleton** allowed token in the effective EOS-policy
/// mask at its step AND must not be an EOS/stop token. The target model still executes a full
/// forward pass over `[seed, ff_0, ..., ff_{m-1}]` so KV, GDN, taps, and `logprob = 0.0` are 100%
/// bitwise identical to single-token generation!
fn propose_verified_grammar_ff_tokens(
    grammar: &dyn GrammarConstraint,
    mask0: &GrammarBitmask,
    vocab_size: usize,
    eos_ids: &[TokenId],
    stop_ids: &[TokenId],
    ignore_eos: bool,
    max_ff: usize,
) -> Vec<TokenId> {
    if max_ff == 0 {
        return Vec::new();
    }
    let is_stop_tok = |tok: TokenId| {
        (!ignore_eos && eos_ids.contains(&tok)) || stop_ids.contains(&tok)
    };

    // Fast reject: position 0 must already be a strict non-stop singleton!
    let Some(first_singleton) = mask0.singleton_token() else {
        return Vec::new();
    };
    if is_stop_tok(first_singleton) {
        return Vec::new();
    }

    let mut probe = grammar.clone_box();
    let candidate_chain = probe.compute_ff_tokens();
    let mut verified = Vec::with_capacity(max_ff);

    // Always verify step-by-step against the effective EOS-policy singleton mask
    let mut cur_singleton = Some(first_singleton);
    let mut chain_idx = 0usize;

    while verified.len() < max_ff {
        let Some(tok) = cur_singleton else { break };
        if is_stop_tok(tok) {
            break;
        }
        // If `compute_ff_tokens()` returned a proposal, verify it matches the singleton;
        // if `compute_ff_tokens()` was empty (e.g. custom test matcher), singleton verification alone suffices!
        if !candidate_chain.is_empty() {
            if chain_idx >= candidate_chain.len() || candidate_chain[chain_idx] != tok {
                break;
            }
            chain_idx += 1;
        }
        if probe.accept_token(tok).is_err() || probe.status() != GrammarStatus::Active {
            break;
        }
        verified.push(tok);

        let Ok(mut next_mask) = probe.compute_mask(vocab_size) else {
            break;
        };
        if !apply_eos_policy(&mut next_mask, eos_ids, ignore_eos) {
            break;
        }
        cur_singleton = next_mask.singleton_token();
    }

    verified
}

/// Compute per-position grammar bitmasks along the valid prefix of `drafts` using an independent
/// disposable clone (`grammar.clone_box()`), reusing `precomputed_mask0` when available!
fn disposable_grammar_lookahead(
    grammar: &dyn GrammarConstraint,
    precomputed_mask0: Option<GrammarBitmask>,
    drafts: &[TokenId],
    vocab_size: usize,
    eos_ids: &[TokenId],
    ignore_eos: bool,
) -> Result<(usize, Vec<Option<GrammarBitmask>>)> {
    let mut probe = grammar.clone_box();
    let mut masks = Vec::with_capacity(drafts.len() + 1);
    let mut advanced = 0usize;

    let mask0 = match precomputed_mask0 {
        Some(m) => m,
        None => {
            let mut m = probe.compute_mask(vocab_size)?;
            if !apply_eos_policy(&mut m, eos_ids, ignore_eos) {
                return Err(VegaError::Grammar(
                    "grammar allows no non-EOS continuation at position 0".into(),
                ));
            }
            m
        }
    };
    masks.push(Some(mask0));

    for &draft_tok in drafts {
        let cur_mask = masks
            .last()
            .and_then(|m| m.as_ref())
            .expect("previous mask exists");
        if !cur_mask.is_allowed(draft_tok.as_usize()) {
            break;
        }
        if probe.accept_token(draft_tok).is_err() {
            break;
        }
        if probe.status() != GrammarStatus::Active {
            break;
        }
        let Ok(mut next_mask) = probe.compute_mask(vocab_size) else {
            break;
        };
        if !apply_eos_policy(&mut next_mask, eos_ids, ignore_eos) {
            break;
        }
        advanced += 1;
        masks.push(Some(next_mask));
    }

    debug_assert_eq!(masks.len(), advanced + 1);
    Ok((advanced, masks))
}

/// Stage one verified/sampled token onto `seq` (validating grammar acceptance and advancing
/// token history) WITHOUT sending `SequenceEvent::Token` / `Finished` yet so callers can
/// complete device & KV rollbacks BEFORE exposing events to clients!
pub(crate) fn stage_one_token(
    seq: &mut Sequence,
    sampled: SampledToken,
    speculative_accepted: bool,
) -> Result<(GeneratedTokenEvent, Option<FinishReason>)> {
    let tok = sampled.token_id;
    let position = seq.prompt_len() + seq.generated_tokens.len();

    let mut grammar_terminal_stop = false;
    if let Some(g) = seq.grammar.as_mut() {
        g.accept_token(tok)?;
        match g.status() {
            GrammarStatus::Error(msg) => return Err(VegaError::Grammar(msg)),
            GrammarStatus::TerminalStop => grammar_terminal_stop = true,
            GrammarStatus::Active => {}
        }
    }

    seq.generated_tokens.push(tok);
    *seq.token_counts.entry(tok).or_insert(0) += 1;
    seq.last_token = Some(tok);

    let ev = GeneratedTokenEvent {
        token_id: tok,
        logprob: sampled.logprob,
        top_logprobs: sampled.top_logprobs,
        position,
        speculative_accepted,
    };

    let finish_reason = if seq.is_eos(tok) {
        Some(FinishReason::Stop)
    } else if grammar_terminal_stop {
        Some(FinishReason::GrammarStop)
    } else if seq.generated_tokens.len() >= seq.sampling.max_tokens {
        Some(FinishReason::Length)
    } else {
        None
    };

    Ok((ev, finish_reason))
}

/// Emit one already-staged token event and compute `(ttft_secs, itl_secs)` for telemetry.
pub(crate) fn emit_staged_token(seq: &mut Sequence, ev: GeneratedTokenEvent) -> LatencySample {
    let now = Instant::now();
    let ttft = if seq.first_token_at.is_none() {
        seq.first_token_at = Some(now);
        Some(now.saturating_duration_since(seq.submitted_at).as_secs_f64())
    } else {
        None
    };
    let itl = seq
        .last_token_at
        .map(|prev| now.saturating_duration_since(prev).as_secs_f64());
    seq.last_token_at = Some(now);

    let _ = seq.event_tx.send(SequenceEvent::Token(ev));
    (ttft, itl)
}

/// Commit and immediately emit a single verified/sampled token onto `seq` (used after prompt
/// prefill where no speculative rollback is pending).
pub fn commit_one_token(
    seq: &mut Sequence,
    sampled: SampledToken,
    speculative_accepted: bool,
) -> Result<(bool, LatencySample)> {
    let (ev, finish_reason) = stage_one_token(seq, sampled, speculative_accepted)?;
    let lat = emit_staged_token(seq, ev);
    if let Some(fr) = finish_reason {
        seq.emit_finished(fr);
        return Ok((true, lat));
    }
    Ok((false, lat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_draws_reject_modified_logits_and_unbounded_support() {
        let mut p = SamplingParams { temperature: 1.0, top_p: 0.95, top_k: 20,
            min_p: 0.005, ..SamplingParams::default() };
        assert!(nano_draw_eligible(&p));
        p.top_k = 0;
        assert!(nano_draw_eligible(&p));
        p.min_p = 0.0;
        assert!(!nano_draw_eligible(&p));
        p.top_k = 65;
        assert!(!nano_draw_eligible(&p));
        p.top_k = 20;
        p.logprobs = true;
        assert!(!nano_draw_eligible(&p));
        p.logprobs = false;
        p.frequency_penalty = 0.1;
        assert!(!nano_draw_eligible(&p));
        p.frequency_penalty = 0.0;
        p.logprob_token_ids.push(TokenId::new(1));
        assert!(!nano_draw_eligible(&p));
    }

    #[test]
    fn nano_batch_policy_follows_current_decoder_count() {
        let flags = [1, 3, 4, 8, 3, 1].map(|n| target_only_batch(4, n));
        assert_eq!(flags, [false, false, true, true, false, false]);
        assert!(!target_only_batch(0, 8));
        assert!(!target_only_batch(1, 1));
    }

    #[test]
    fn stable_time_requires_a_whole_pair_or_triple() {
        for n in 2..=8 {
            let mode = ExecMode::BatchPiped { group_a_slots: n / 2, group_b_slots: n - n / 2, draft_per_slot: 3 };
            assert_eq!(stable_time_group(mode, n), n <= 3);
            assert!(!stable_time_group(mode, n - 1));
        }
        assert!(!stable_time_group(ExecMode::SoloStandard { window_len: 3 }, 1));
        assert!(!stable_time_group(ExecMode::MixedBatch { decode_slots: 2, draft_per_slot: 3 }, 2));
    }

    #[test]
    fn nano_auto_selects_verification_without_changing_fixed_modes() {
        let overlap = |mode, values: &[f64]| nano_overlap(mode, values.len(), values.iter().copied());
        assert!(!overlap(3, &[1.0, 1.0]));
        assert!(overlap(3, &[0.65, 0.9, 0.8]));
        assert!(!overlap(3, &[0.95, 0.64, 0.95]));
        assert!(overlap(2, &[0.2, 0.1]));
        assert!(!overlap(1, &[1.0, 1.0, 1.0]));
        assert!(!overlap(0, &[1.0, 1.0, 1.0]));
    }

    #[test]
    fn mixed_sweeps_pause_and_resume_without_counting_prefill() {
        let limits = [2, 3, 4, 8, 3, 2].map(|n| mixed_draft_limit(n, 3, target_only_batch(4, n)));
        assert_eq!(limits, [3, 1, 0, 0, 1, 3]);
        assert_eq!(mixed_draft_limit(4, 3, false), 1);
        assert_eq!(mixed_draft_limit(2, 1, false), 1);
        assert_eq!(mixed_draft_limit(2, 3, target_only_batch(2, 2)), 0);
    }

    #[test]
    fn nano_gpu_selection_only_uses_unmodified_greedy_rows() {
        let p = SamplingParams { min_p: 0.005, ..SamplingParams::greedy(64) };
        assert!(nano_greedy_eligible(&p));
        assert!(!is_gpu_sample_eligible(&p));
        assert!(nano_greedy_eligible(&SamplingParams {
            top_k: 1, temperature: 1.0, ..p.clone()
        }));
        for blocked in [
            SamplingParams { temperature: 1.0, ..p.clone() },
            SamplingParams { logprobs: true, ..p.clone() },
            SamplingParams { top_logprobs: 2, ..p.clone() },
            SamplingParams { logprob_token_ids: vec![TokenId::new(1)], ..p.clone() },
            SamplingParams { allowed_token_ids: vec![1], ..p.clone() },
            SamplingParams { repetition_penalty: 1.1, ..p.clone() },
            SamplingParams { frequency_penalty: 0.2, ..p.clone() },
            SamplingParams { presence_penalty: 0.1, ..p.clone() },
            SamplingParams { ignore_eos: true, ..p.clone() },
            SamplingParams { logit_bias: [(1, 0.5)].into(), ..p },
        ] {
            assert!(!nano_greedy_eligible(&blocked));
        }
    }
    use vegart_hip::backend::GpuVerifyStats;

    #[test]
    fn telemetry_counts_depths_and_reached_verify_rows_only() {
        let mut t = SpecTelemetry::default();
        t.record_window(2, 5); // depths 0..=2 reached, 0..=1 accepted
        t.record_window(5, 5); // full window
        t.record_window(0, 3); // rejected at depth 0
        assert_eq!(&t.draft_depth_reached[..6], &[3, 2, 2, 1, 1, 0]);
        assert_eq!(&t.draft_depth_accepted[..6], &[2, 2, 1, 1, 1, 0]);

        let row = |accepted: bool, verified: bool| GpuSampledRow {
            token_id: TokenId::new(0),
            logprob: 0.0,
            verify_stats: verified.then_some(GpuVerifyStats {
                overlap: 0.5,
                q_top1_mass: 0.75,
                p_mass_q_support: 0.875,
                cf_overlap: [0.25; VERIFY_CF_ALTS],
                accepted,
                sibling_hit_rank2: !accepted,
                ..GpuVerifyStats::default()
            }),
        };
        // B half: rows verify depths 3, 4 and a bonus row; only the first two rows were reached.
        let rows = [row(true, true), row(false, true), row(false, true), row(false, false)];
        t.record_verify_rows(&rows, 3, 2);
        assert_eq!(t.verify_by_depth[2].rows, 0);
        assert_eq!((t.verify_by_depth[3].rows, t.verify_by_depth[3].accepted), (1, 1));
        assert_eq!(
            (t.verify_by_depth[4].rows, t.verify_by_depth[4].sibling_hit_rank2),
            (1, 1)
        );
        assert_eq!(t.verify_by_depth[5].rows, 0, "unreached rows are not aggregated");
        assert!((t.verify_by_depth[3].overlap_sum - 0.5).abs() < 1e-12);
        assert!((t.verify_by_depth[3].q_top1_mass_sum - 0.75).abs() < 1e-12);
        assert!((t.verify_by_depth[4].p_mass_q_support_sum - 0.875).abs() < 1e-12);
        assert!((t.verify_by_depth[3].cf_overlap_sum[VERIFY_CF_ALTS - 1] - 0.25).abs() < 1e-12);
        assert_eq!(t.cf_rel_temps, VERIFY_CF_REL_TEMPS);
        // Rows past the tracked depths are ignored.
        t.record_verify_rows(&rows, SPEC_TELEMETRY_DEPTHS - 1, 4);
        assert_eq!(t.verify_by_depth[SPEC_TELEMETRY_DEPTHS - 1].rows, 1);
    }

    #[test]
    fn spec_stats_expose_telemetry_with_flattened_stage_timings() {
        let mut stats = SpecStats::default();
        stats.telemetry.stage.record_stage1(8, 21.5);
        stats.telemetry.stage.record_stage0(16, 30.0);
        stats.telemetry.stage.prefill.record_s0(1024, 80.0, Some(2.0));
        stats.telemetry.solo_pw2_b_used = 3;
        stats.draft_calibration = Some(DraftCalibrationStatus {
            temp_scale: 1.0,
            depth_temp_scales: vec![1.0; 8],
            draft_top_p: 1.0,
        });
        let v = serde_json::to_value(&stats).unwrap();
        let tel = &v["telemetry"];
        for key in [
            "draft_depth_reached",
            "draft_depth_accepted",
            "verify_by_depth",
            "solo_pw2_a_reject_pos",
            "solo_pw2_b_launch_gap",
            "solo_window_promotions",
            "stage0_ms_by_t",
            "stage1_ms_by_t",
            "dflash2_draft_ms_sum",
            "dflash2_draft_count",
            "prefill",
            "cf_rel_temps",
            "solo_pw2_step_period",
            "batch_piped_step_period",
        ] {
            assert!(tel.get(key).is_some(), "spec.telemetry.{key} missing: {tel}");
        }
        assert_eq!(tel["stage1_ms_by_t"][7]["count"], 1);
        assert_eq!(tel["stage0_ms_by_t"][15]["count"], 1);
        assert_eq!(tel["prefill"]["by_chunk_len"][4]["s0_chunks"], 1);
        assert_eq!(v["draft_calibration"]["draft_top_p"], 1.0);
        assert_eq!(tel["solo_pw2_b_used"], 3);
        let back: SpecStats = serde_json::from_value(v).unwrap();
        assert_eq!(back.telemetry, stats.telemetry);
        assert_eq!(back.draft_calibration, stats.draft_calibration);
    }

    #[test]
    fn step_period_counts_consecutive_steps_of_one_kind_only() {
        let mut sc = SpecController::new(SpeculativeConfig::default());
        sc.note_step_start(StepPeriodKind::SoloPw2);
        sc.note_step_start(StepPeriodKind::SoloPw2);
        sc.note_step_start(StepPeriodKind::SoloPw2);
        let t = &sc.stats().telemetry;
        assert_eq!(t.solo_pw2_step_period.count, 2);
        assert_eq!(t.batch_piped_step_period.count, 0);
        // A kind switch starts a new run: the first BatchPiped step has no period yet.
        sc.note_step_start(StepPeriodKind::BatchPiped);
        assert_eq!(sc.stats().telemetry.batch_piped_step_period.count, 0);
        sc.note_step_start(StepPeriodKind::BatchPiped);
        assert_eq!(sc.stats().telemetry.batch_piped_step_period.count, 1);
        // Gaps longer than STEP_PERIOD_MAX_MS (idle, prefill) are not periods.
        sc.last_step_start = Some((
            StepPeriodKind::BatchPiped,
            Instant::now() - std::time::Duration::from_millis(STEP_PERIOD_MAX_MS as u64 + 50),
        ));
        sc.note_step_start(StepPeriodKind::BatchPiped);
        assert_eq!(sc.stats().telemetry.batch_piped_step_period.count, 1);
    }
}
