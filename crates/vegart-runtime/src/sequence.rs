use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use vegart_cache::{CacheTier, L3RestoreTicket, PagedKvPool, PlannedCheckpoint, PreemptHandle};
use vegart_core::config::SoloWindowConfig;
use vegart_core::sampling::{SamplingParams, SequenceSampler, TokenLogprob};
use vegart_core::vision::mrope_delta_after;
use vegart_core::{
    BlockId, CheckpointId, ImageSpanEmbed, ImageSpanKey, ImageSpanMeta, NodeId, PageId,
    PrefixAtom, ReqId, SeqId, SlotId, TokenId,
};

use crate::grammar_trait::GrammarConstraint;

/// Terminal reason a sequence finished generation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    Stop,
    Length,
    StopSequence,
    GrammarStop,
    Cancelled,
}

/// One generated token streamed from `StageExecutor` to the serving layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeneratedTokenEvent {
    pub token_id: TokenId,
    pub logprob: f64,
    pub top_logprobs: Vec<TokenLogprob>,
    pub position: usize,
    pub speculative_accepted: bool,
}

/// Events streamed back to the caller of an inference request.
#[derive(Clone, Debug)]
pub enum SequenceEvent {
    Token(GeneratedTokenEvent),
    Finished {
        reason: FinishReason,
        prompt_tokens: usize,
        cached_prefix_tokens: usize,
        completion_tokens: usize,
        cache_tier: CacheTier,
        warm_taps_restored: bool,
    },
    Error(String),
}

/// External request submitted into `StageExecutor` / `VegaEngine`.
#[derive(Debug)]
pub struct InferenceRequest {
    pub req_id: ReqId,
    pub prompt_tokens: Vec<TokenId>,
    pub image_spans: Vec<ImageSpanKey>,
    /// Encoded multimodal image embeddings aligned to `image_spans` (empty for text-only).
    pub image_embeds: Vec<ImageSpanEmbed>,
    /// Exact token boundaries emitted by `minijinja` + `tokenizers` for chat/system/tool messages.
    pub message_boundaries: Vec<usize>,
    pub sampling: SamplingParams,
    pub eos_token_ids: Vec<TokenId>,
    pub grammar: Option<Box<dyn GrammarConstraint>>,
    pub has_images: bool,
    /// `true` when the chat template pre-opened `<think>` for this turn; subsequent turns strip
    /// prior thinking blocks, so caching the post-generation tip would never hit.
    pub starts_in_thinking: bool,
    pub cancel_flag: Arc<AtomicBool>,
    pub event_tx: mpsc::UnboundedSender<SequenceEvent>,
}

/// Execution phase of a unified `Sequence`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SequencePhase {
    Waiting,
    /// Waiting (no slot, no L1 blocks) while its L3 prefix is read on the background reader.
    Restoring,
    Prefilling,
    Decoding,
    Finished(FinishReason),
}

/// A sequence's pending background L3 restore (`SequencePhase::Restoring`).
#[derive(Copy, Clone, Debug)]
pub struct L3RestoreWait {
    pub ticket: L3RestoreTicket,
    /// Fork-point recommendation of the prefix match that started the restore.
    pub fork_point: Option<usize>,
    pub started_at: Instant,
}

/// Solo `pw=2` window tier of one stochastic sequence (`[speculative.solo_window]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SoloWindowTier {
    Narrow,
    Wide,
}

/// Tier change reported by [`SoloWindowState::observe`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SoloWindowTransition {
    Unchanged,
    Promoted,
    Demoted,
}

/// Per-sequence adaptive solo `pw=2` window state (hysteresis on the acceptance EMA).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SoloWindowState {
    /// Tier used while the sequence is stochastic and tiers are adaptive (greedy sequences and
    /// `adaptive = false` always run the wide tier).
    pub tier: SoloWindowTier,
    /// Solo speculative windows observed so far (gates EMA-driven transitions).
    pub spec_steps: u32,
    /// Consecutive fully accepted narrow windows.
    pub full_accept_streak: u32,
}

impl Default for SoloWindowState {
    fn default() -> Self {
        Self {
            tier: SoloWindowTier::Narrow,
            spec_steps: 0,
            full_accept_streak: 0,
        }
    }
}

impl SoloWindowState {
    /// Record one solo speculative window and apply the tier hysteresis.
    ///
    /// `full_window` is `true` when every draft of a window of the tier's full length was
    /// accepted; `ema` is the sequence's acceptance EMA after this window.
    pub fn observe(
        &mut self,
        cfg: &SoloWindowConfig,
        ema: f64,
        full_window: bool,
    ) -> SoloWindowTransition {
        self.spec_steps = self.spec_steps.saturating_add(1);
        let warmed_up = self.spec_steps >= cfg.warmup_steps;
        match self.tier {
            SoloWindowTier::Narrow => {
                self.full_accept_streak = if full_window {
                    self.full_accept_streak.saturating_add(1)
                } else {
                    0
                };
                let streak_promote = cfg.promote_full_accept_streak > 0
                    && self.full_accept_streak >= cfg.promote_full_accept_streak;
                if streak_promote || (warmed_up && ema >= cfg.promote_ema) {
                    self.tier = SoloWindowTier::Wide;
                    self.full_accept_streak = 0;
                    return SoloWindowTransition::Promoted;
                }
            }
            SoloWindowTier::Wide => {
                if warmed_up && ema < cfg.demote_ema {
                    self.tier = SoloWindowTier::Narrow;
                    self.full_accept_streak = 0;
                    return SoloWindowTransition::Demoted;
                }
            }
        }
        SoloWindowTransition::Unchanged
    }
}

/// Unified sequence state spanning `1..N` active slots (zero solo-vs-batch split!).
#[derive(Debug)]
pub struct Sequence {
    pub seq_id: SeqId,
    pub req_id: ReqId,
    pub prompt_tokens: Vec<TokenId>,
    pub atoms: Vec<PrefixAtom>,
    pub image_spans_meta: Vec<ImageSpanMeta>,
    pub image_embeds: Vec<ImageSpanEmbed>,
    pub message_boundaries: Vec<usize>,
    pub has_images: bool,
    pub starts_in_thinking: bool,

    pub sampling: SamplingParams,
    pub eos_token_ids: Vec<TokenId>,
    pub grammar: Option<Box<dyn GrammarConstraint>>,
    pub sampler: SequenceSampler,

    pub phase: SequencePhase,
    pub waiting_steps: usize,
    /// Cached `(radix_generation, lpm_usable_score)` avoiding redundant radix walks while waiting.
    pub cached_lpm_score: Option<(u64, usize)>,

    /// Assigned live execution slot (owns 1 GDN recurrent state + 1 DFlash2 ring).
    pub slot_id: Option<SlotId>,
    /// Pinned L1 CoW `BlockId`s covering `0..current_kv_len`.
    pub blocks: Vec<BlockId>,
    /// Incrementally materialized `PageId` table synced lazily from `blocks` (dirty-tail only).
    cached_block_ids: Vec<BlockId>,
    cached_page_table: Vec<PageId>,

    pub restored_prefix_len: usize,
    pub cache_tier: CacheTier,
    pub warm_taps_restored: bool,

    /// Number of prompt tokens processed through prefill so far (`restored_prefix_len..=prompt_len`).
    pub prefill_cursor: usize,
    /// Scheduled prefix lengths + checkpoint kinds to capture during prefill.
    pub planned_checkpoints: Vec<PlannedCheckpoint>,
    pub fork_point: Option<usize>,
    /// Consecutive prefill planning rounds where this prefiller received 0 tokens (anti-starvation).
    pub prefill_skips: usize,

    /// Generated tokens committed so far.
    pub generated_tokens: Vec<TokenId>,
    /// Frequency counts of generated tokens (for repetition/frequency/presence penalties).
    pub token_counts: HashMap<TokenId, u32>,
    /// Last emitted token (serves as next autoregressive / speculative seed token).
    pub last_token: Option<TokenId>,
    /// Whether the very next decode/spec step is token 1 immediately after a cache restore.
    pub is_first_decode_step: bool,

    /// Per-sequence speculative acceptance EMA & adaptive backoff state.
    pub spec_acceptance_ema: f64,
    pub spec_backed_off: bool,
    pub spec_probe_countdown: u8,
    pub(crate) nano_feedback: NanoFeedback,
    /// Per-sequence adaptive solo `pw=2` window tier.
    pub solo_window: SoloWindowState,

    /// L2-RAM zero-loss preemption handle when this sequence is suspended back to `Waiting`.
    pub preempt_handle: Option<PreemptHandle>,
    pub preempt_resume_phase: Option<SequencePhase>,
    pub preempt_count: u32,
    /// Background L3 prefix restore this `Restoring` sequence is waiting for.
    pub l3_restore: Option<L3RestoreWait>,
    /// Activation time for the first successful prefill after asynchronous L3 restore.
    pub l3_activated_at: Option<Instant>,
    /// Admit from the in-memory radix match only (a background L3 restore failed or was refused).
    pub skip_l3: bool,

    /// Radix checkpoint `(node, checkpoint)` captured from this slot's live state at the exact end
    /// of generation (cached generation tip). Set only after a successful tip insert; the slot may
    /// then be parked on reap instead of being blanked (zero-H2D re-admission).
    pub parkable_tip: Option<(NodeId, CheckpointId)>,

    /// Per-request latency timestamps for TTFT / ITL Prometheus histograms.
    pub submitted_at: Instant,
    /// From engine command submission to sequence creation by the actor.
    pub engine_queue_us: u64,
    pub first_token_at: Option<Instant>,
    pub last_token_at: Option<Instant>,

    pub cancel_flag: Arc<AtomicBool>,
    pub event_tx: mpsc::UnboundedSender<SequenceEvent>,
}

impl Sequence {
    pub fn from_request(seq_id: SeqId, mut req: InferenceRequest) -> Self {
        let atoms = PrefixAtom::build_sequence(&req.prompt_tokens, &req.image_spans);
        let image_spans_meta: Vec<ImageSpanMeta> = req.image_embeds.iter().map(|e| e.meta).collect();
        // Unseeded requests get a fresh random seed (an explicit seed is kept bit-for-bit) shared
        // by the CPU sampler and the GPU Philox streams.
        let sampler = SequenceSampler::new(Some(req.sampling.resolve_seed()));
        Self {
            seq_id,
            req_id: req.req_id,
            prompt_tokens: req.prompt_tokens,
            atoms,
            image_spans_meta,
            image_embeds: req.image_embeds,
            message_boundaries: req.message_boundaries,
            has_images: req.has_images,
            starts_in_thinking: req.starts_in_thinking,
            sampling: req.sampling,
            eos_token_ids: req.eos_token_ids,
            grammar: req.grammar,
            sampler,
            phase: SequencePhase::Waiting,
            waiting_steps: 0,
            cached_lpm_score: None,
            slot_id: None,
            blocks: Vec::new(),
            cached_block_ids: Vec::new(),
            cached_page_table: Vec::new(),
            restored_prefix_len: 0,
            cache_tier: CacheTier::Miss,
            warm_taps_restored: false,
            prefill_cursor: 0,
            planned_checkpoints: Vec::new(),
            fork_point: None,
            prefill_skips: 0,
            generated_tokens: Vec::new(),
            token_counts: HashMap::new(),
            last_token: None,
            is_first_decode_step: true,
            spec_acceptance_ema: 0.75,
            spec_backed_off: false,
            spec_probe_countdown: 0,
            nano_feedback: NanoFeedback::default(),
            solo_window: SoloWindowState::default(),
            preempt_handle: None,
            preempt_resume_phase: None,
            preempt_count: 0,
            l3_restore: None,
            l3_activated_at: None,
            skip_l3: false,
            parkable_tip: None,
            submitted_at: Instant::now(),
            engine_queue_us: 0,
            first_token_at: None,
            last_token_at: None,
            cancel_flag: req.cancel_flag,
            event_tx: req.event_tx,
        }
    }

    #[inline]
    pub fn prompt_len(&self) -> usize {
        self.prompt_tokens.len()
    }

    #[inline]
    pub fn mrope_delta(&self) -> u32 {
        mrope_delta_after(&self.image_spans_meta)
    }

    /// Logical token count currently populated in KV/GDN (`prefill_cursor + generated_tokens.len()`
    /// minus the 1 seed token waiting to be fed into the next decode step).
    #[inline]
    pub fn kv_populated_len(&self) -> usize {
        match self.phase {
            SequencePhase::Restoring => 0,
            SequencePhase::Waiting => {
                if let Some(resume) = self.preempt_resume_phase {
                    match resume {
                        SequencePhase::Prefilling => self.prefill_cursor,
                        SequencePhase::Decoding | SequencePhase::Finished(_) => {
                            self.prompt_tokens.len() + self.generated_tokens.len().saturating_sub(1)
                        }
                        SequencePhase::Waiting | SequencePhase::Restoring => 0,
                    }
                } else {
                    0
                }
            }
            SequencePhase::Prefilling => self.prefill_cursor,
            SequencePhase::Decoding | SequencePhase::Finished(_) => {
                self.prompt_tokens.len() + self.generated_tokens.len().saturating_sub(1)
            }
        }
    }

    #[inline]
    pub fn next_decode_pos(&self) -> usize {
        self.kv_populated_len()
    }

    #[inline]
    pub fn remaining_prefill_tokens(&self) -> usize {
        self.prompt_tokens.len().saturating_sub(self.prefill_cursor)
    }

    #[inline]
    pub fn remaining_generation_budget(&self) -> usize {
        self.sampling
            .max_tokens
            .saturating_sub(self.generated_tokens.len())
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire) || self.event_tx.is_closed()
    }

    #[inline]
    pub fn is_eos(&self, tok: TokenId) -> bool {
        if !self.sampling.ignore_eos && self.eos_token_ids.contains(&tok) {
            return true;
        }
        self.sampling.stop_token_ids.contains(&tok)
    }

    /// Incrementally synchronize `cached_page_table` against `self.blocks`, updating ONLY the
    /// dirty tail (typically 0 or 1 CoW/appended block instead of rebuilding all 256 KiB!).
    pub fn sync_page_table(&mut self) -> &[PageId] {
        let common = self
            .cached_block_ids
            .iter()
            .zip(self.blocks.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if common == self.cached_block_ids.len() && common == self.blocks.len() {
            return &self.cached_page_table;
        }
        self.cached_block_ids.truncate(common);
        self.cached_page_table.truncate(common * 16);
        self.cached_block_ids
            .extend_from_slice(&self.blocks[common..]);
        self.cached_page_table
            .reserve((self.blocks.len() - common) * 16);
        for &blk in &self.blocks[common..] {
            self.cached_page_table.extend(blk.pages());
        }
        &self.cached_page_table
    }

    /// Build a fresh `Vec<PageId>` snapshot from `self.blocks` (read-only helper).
    pub fn page_table(&self) -> Vec<PageId> {
        PagedKvPool::build_page_table(&self.blocks)
    }

    /// Update per-sequence speculative acceptance EMA and adaptive backoff state.
    pub fn record_spec_acceptance(
        &mut self,
        accepted: usize,
        drafted: usize,
        backoff_enabled: bool,
        threshold: f64,
        probe_interval: u8,
    ) {
        if drafted == 0 {
            return;
        }
        let ratio = accepted as f64 / drafted as f64;
        self.spec_acceptance_ema = 0.75 * self.spec_acceptance_ema + 0.25 * ratio;
        if backoff_enabled {
            if self.spec_acceptance_ema < threshold {
                self.spec_backed_off = true;
                self.spec_probe_countdown = probe_interval.max(1);
            } else {
                self.spec_backed_off = false;
                self.spec_probe_countdown = 0;
            }
        } else {
            self.spec_backed_off = false;
            self.spec_probe_countdown = 0;
        }
    }

    pub fn emit_finished(&mut self, reason: FinishReason) {
        self.phase = SequencePhase::Finished(reason);
        let _ = self.event_tx.send(SequenceEvent::Finished {
            reason,
            prompt_tokens: self.prompt_tokens.len(),
            cached_prefix_tokens: self.restored_prefix_len,
            completion_tokens: self.generated_tokens.len(),
            cache_tier: self.cache_tier,
            warm_taps_restored: self.warm_taps_restored,
        });
    }

    pub fn emit_error(&mut self, msg: String) {
        self.phase = SequencePhase::Finished(FinishReason::Cancelled);
        let _ = self.event_tx.send(SequenceEvent::Error(msg));
    }
}

pub(crate) const NANO_HIGH_ACCEPTANCE: f64 = 0.65;

/// Keep time samples local to one request and one decode width. A cheap
/// target probe establishes a baseline. Periodic probes can resume drafting
/// even after a long, unpredictable passage. Grammar jumps bypass this.
#[derive(Debug, Default)]
pub(crate) struct NanoFeedback {
    start: Option<Instant>,
    lanes: usize,
    direct: f64,
    draft: f64,
    windows: usize,
    skip: u8,
}

impl NanoFeedback {
    pub(crate) fn begin(&mut self, lanes: usize, acceptance: f64, cap: usize) -> usize {
        if self.lanes != lanes {
            *self = Self { lanes, ..Self::default() };
        }
        self.start = Some(Instant::now());
        if self.direct == 0.0 {
            return 0;
        }
        if self.windows < 3 {
            return cap;
        }
        if self.skip != 0 {
            self.skip -= 1;
            return 0;
        }
        if acceptance < 0.32 || (self.draft > self.direct * 1.10 && acceptance < NANO_HIGH_ACCEPTANCE) {
            self.skip = 5;
            return cap.min(1);
        }
        if acceptance < 0.48 && self.draft > self.direct * 0.90 {
            return cap.min(2);
        }
        cap
    }

    pub(crate) fn finish(&mut self, drafted: usize, committed: usize) {
        if let Some(t) = self.start.take() {
            let elapsed = t.elapsed().as_secs_f64() / committed.max(1) as f64;
            let avg = if drafted == 0 {
                &mut self.direct
            } else {
                self.windows += 1;
                &mut self.draft
            };
            *avg = if *avg == 0.0 { elapsed } else { 0.75 * *avg + 0.25 * elapsed };
        }
    }
}

#[test]
fn nano_feedback_is_bounded_and_recovers() {
    let mut f = NanoFeedback::default();
    assert_eq!(f.begin(1, 0.75, 3), 0);
    f.direct = 1.0;
    f.draft = 1.3;
    f.windows = 3;
    assert_eq!(f.begin(1, 0.4, 3), 1);
    for _ in 0..5 { assert_eq!(f.begin(1, 0.9, 3), 0); }
    assert_eq!(f.begin(1, 0.9, 3), 3);
    f.draft = 1.0;
    assert_eq!(f.begin(1, 0.4, 3), 2);
    assert_eq!(f.begin(1, 0.4, 1), 1);
    assert_eq!(f.begin(3, 0.9, 3), 0);
    assert_eq!(f.windows, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(state: &mut SoloWindowState, cfg: &SoloWindowConfig, steps: &[(f64, bool)]) -> Vec<SoloWindowTransition> {
        steps
            .iter()
            .map(|&(ema, full)| state.observe(cfg, ema, full))
            .collect()
    }

    fn request(seed: Option<u64>) -> InferenceRequest {
        let (event_tx, _rx) = mpsc::unbounded_channel();
        InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: vec![TokenId::new(1), TokenId::new(2)],
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams {
                temperature: 1.0,
                seed,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx,
        }
    }

    #[test]
    fn sequences_resolve_request_seeds() {
        let explicit = Sequence::from_request(SeqId(1), request(Some(42)));
        assert_eq!(explicit.sampling.seed, Some(42));
        let mut same = SequenceSampler::new(Some(42));
        let mut got = explicit.sampler.clone();
        assert_eq!(got.next_uniform_f64(), same.next_uniform_f64());

        let a = Sequence::from_request(SeqId(2), request(None));
        let b = Sequence::from_request(SeqId(3), request(None));
        let (sa, sb) = (a.sampling.seed.unwrap(), b.sampling.seed.unwrap());
        assert_ne!(sa, sb, "consecutive unseeded requests must get distinct seeds");
        // The CPU sampler uses the resolved seed (so it matches the GPU Philox key).
        let mut expect_a = SequenceSampler::new(Some(sa));
        assert_eq!(a.sampler.clone().next_uniform_f64(), expect_a.next_uniform_f64());
    }

    #[test]
    fn solo_window_ema_promotion_waits_for_warmup() {
        let cfg = SoloWindowConfig::default();
        let mut st = SoloWindowState::default();
        // The 0.75 EMA prior alone must not promote before `warmup_steps` windows.
        let early = run(&mut st, &cfg, &[(0.75, false); 5]);
        assert!(early.iter().all(|&t| t == SoloWindowTransition::Unchanged));
        assert_eq!(st.tier, SoloWindowTier::Narrow);
        assert_eq!(st.observe(&cfg, 0.48, false), SoloWindowTransition::Promoted);
        assert_eq!(st.tier, SoloWindowTier::Wide);
    }

    #[test]
    fn solo_window_hysteresis_band_holds_tier() {
        let cfg = SoloWindowConfig::default();
        let mut st = SoloWindowState {
            spec_steps: cfg.warmup_steps,
            ..SoloWindowState::default()
        };
        // Inside [demote, promote) the narrow tier stays narrow ...
        assert_eq!(st.observe(&cfg, 0.47, false), SoloWindowTransition::Unchanged);
        assert_eq!(st.observe(&cfg, 0.50, false), SoloWindowTransition::Promoted);
        // ... and the wide tier stays wide until the EMA falls below `demote_ema`.
        for ema in [0.47, 0.40, 0.38] {
            assert_eq!(st.observe(&cfg, ema, false), SoloWindowTransition::Unchanged);
        }
        assert_eq!(st.observe(&cfg, 0.379, false), SoloWindowTransition::Demoted);
        assert_eq!(st.tier, SoloWindowTier::Narrow);
        assert_eq!(st.observe(&cfg, 0.45, false), SoloWindowTransition::Unchanged);
    }

    #[test]
    fn solo_window_full_accept_streak_promotes_early() {
        let cfg = SoloWindowConfig::default();
        let mut st = SoloWindowState::default();
        // A partial window resets the streak.
        assert_eq!(st.observe(&cfg, 0.2, true), SoloWindowTransition::Unchanged);
        assert_eq!(st.observe(&cfg, 0.2, false), SoloWindowTransition::Unchanged);
        assert_eq!(st.observe(&cfg, 0.2, true), SoloWindowTransition::Unchanged);
        assert_eq!(st.observe(&cfg, 0.2, true), SoloWindowTransition::Promoted);
        assert_eq!(st.full_accept_streak, 0);

        let no_streak = SoloWindowConfig {
            promote_full_accept_streak: 0,
            ..SoloWindowConfig::default()
        };
        let mut st = SoloWindowState::default();
        let t = run(&mut st, &no_streak, &[(0.2, true); 5]);
        assert!(t.iter().all(|&t| t == SoloWindowTransition::Unchanged));
        assert_eq!(st.tier, SoloWindowTier::Narrow);
    }
}
