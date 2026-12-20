use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vegart_cache::hicache::backend_layout_fingerprint;
use vegart_cache::{
    CheckpointKind, CheckpointPolicy, HiCache, HiCacheConfig, HiCacheStats, L2RamConfig, ParkKind,
};
use vegart_core::ids::TOKENS_PER_BLOCK;
use vegart_core::{PrefixAtom, Result, RuntimeConfig, SeqId, SlotId, StageId, VegaError};
use vegart_hip::{
    BackendStats, CheckpointParkTarget, CoalescedPrefillLimits, MixedBatchInput, PipelinedPrefillHandle,
    PrefillStepOutput,
    StageBackend,
};

use crate::dpm::{DpmController, DpmDriver, DpmLevel, MockDpmDriver, SysfsDpmDriver};
use crate::grammar_trait::GrammarStatus;
use crate::prefill::{CoalescedPrefillPlanner, PrefillBatchPlan};
use crate::scheduler::LpmScheduler;
use crate::sequence::{FinishReason, InferenceRequest, SequencePhase};
use crate::spec::{
    LatencySample, SpecController, SpecStats, apply_eos_policy, commit_one_token,
    validate_decode_outputs,
};
use crate::vision_ctrl::{ElasticVisionController, VisionStatus};

/// Fixed Prometheus histogram bucket upper bounds (seconds) for TTFT and ITL latency tracking.
pub const LATENCY_HISTOGRAM_BOUNDS_SECS: [f64; 11] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

/// Lock-free / single-threaded cumulative Prometheus latency histogram snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatencyHistogram {
    /// Cumulative bucket counts matching `LATENCY_HISTOGRAM_BOUNDS_SECS`.
    pub buckets: Vec<(f64, u64)>,
    pub sum_secs: f64,
    pub count: u64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self {
            buckets: LATENCY_HISTOGRAM_BOUNDS_SECS
                .iter()
                .map(|&le| (le, 0u64))
                .collect(),
            sum_secs: 0.0,
            count: 0,
        }
    }
}

impl LatencyHistogram {
    pub fn observe(&mut self, secs: f64) {
        if !secs.is_finite() || secs < 0.0 {
            return;
        }
        self.sum_secs += secs;
        self.count += 1;
        for (le, cnt) in &mut self.buckets {
            if secs <= *le {
                *cnt += 1;
            }
        }
    }
}

/// Wall time during which one kind of work was pending. Tokens divided by it give a speed that
/// idle time cannot dilute.
#[derive(Clone, Copy, Debug, Default)]
struct BusyClock {
    /// Seconds over the intervals already closed.
    secs: f64,
    /// Start of the interval still open.
    since: Option<Instant>,
}

impl BusyClock {
    /// Account the time up to `now`, then keep running or stop.
    fn set(&mut self, running: bool, now: Instant) {
        self.secs = self.secs_at(now);
        self.since = running.then_some(now);
    }

    fn secs_at(&self, now: Instant) -> f64 {
        let open = self
            .since
            .map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f64());
        self.secs + open
    }
}

/// Busy clocks that were running when a status snapshot was taken. A snapshot can be read long
/// after it was published (one prefill sweep takes seconds), so the reader extends them.
#[derive(Clone, Copy, Debug)]
pub struct RunningBusyClocks {
    pub as_of: Instant,
    pub decode: bool,
    pub prefill: bool,
}

/// Complete operational status snapshot returned by `/v1/status` and `/metrics`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecutorStatus {
    pub model_id: String,
    pub active_sequences: usize,
    pub waiting_sequences: usize,
    pub max_active_slots: u16,
    pub total_steps: u64,
    pub total_requests_submitted: u64,
    pub total_tokens_generated: u64,
    /// Seconds during which at least one request was decoding, and during which at least one had
    /// prompt tokens left to prefill. Idle time counts toward neither.
    #[serde(default)]
    pub decode_busy_secs: f64,
    #[serde(default)]
    pub prefill_busy_secs: f64,
    #[serde(skip)]
    pub busy_running: Option<RunningBusyClocks>,
    pub effective_mixed_budget: usize,
    pub ttft_histogram: LatencyHistogram,
    pub itl_histogram: LatencyHistogram,
    pub dpm_level: DpmLevel,
    /// `PP=2` gap filling: decode turns launched between pipelined prefill micro-chunks, the
    /// tokens they committed, and the micro-chunks prefilled while decoders were active.
    #[serde(default)]
    pub interleaved_decode_steps: u64,
    #[serde(default)]
    pub interleaved_decode_tokens: u64,
    #[serde(default)]
    pub interleaved_prefill_chunks: u64,
    /// Prompt tokens prefilled through completed interleaved lanes and the wall time those lanes
    /// took (decode turns included): their ratio is the lane's prefill rate.
    #[serde(default)]
    pub interleaved_prefill_tokens: u64,
    #[serde(default)]
    pub interleaved_lane_secs: f64,
    pub vision: VisionStatus,
    pub spec: SpecStats,
    pub cache: HiCacheStats,
    pub backend: BackendStats,
}

/// Result of planning the next prefill batch.
enum PrefillPlanning {
    /// A batch is planned and its L1 blocks are reserved.
    Planned(PrefillBatchPlan),
    /// Nothing to run; `true` when planning itself made progress (reaped or failed sequences).
    Nothing(bool),
}

/// Result of trying to run the next prefill interleaved with decode turns.
enum InterleaveOutcome {
    /// The prefill ran interleaved; decoders already advanced once per micro-chunk this step.
    Ran,
    /// Interleaving did not apply and a regular decode-budget prefill ran (`did_work`).
    Declined(bool),
}

impl ExecutorStatus {
    /// Bring the busy seconds of a snapshot taken earlier up to `now`.
    pub fn extend_busy_clocks(&mut self, now: Instant) {
        if let Some(run) = &mut self.busy_running {
            let secs = now.saturating_duration_since(run.as_of).as_secs_f64();
            if run.decode {
                self.decode_busy_secs += secs;
            }
            if run.prefill {
                self.prefill_busy_secs += secs;
            }
            run.as_of = now;
        }
    }
}

/// Original end of a solo long prefill chunk interrupted for a short L3 restore.
#[derive(Debug)]
struct L3VisionResume {
    seq_id: SeqId,
    end: usize,
    steps_left: usize,
    join_pending: bool,
}

/// Core synchronous execution engine wiring `StageBackend` + `HiCache` + `LpmScheduler` +
/// `CoalescedPrefillPlanner` + unified `SpecController` + Sarathi mixed batching +
/// L2-RAM zero-loss preemption + `ElasticVisionController` + `DpmController`.
#[derive(Debug)]
pub struct StageExecutor<B: StageBackend> {
    cfg: RuntimeConfig,
    backend: Arc<B>,
    hicache: HiCache,
    scheduler: LpmScheduler,
    prefill: CoalescedPrefillPlanner,
    spec: SpecController,
    vision: ElasticVisionController,
    pub(crate) image_work: Arc<std::sync::atomic::AtomicUsize>,
    dpm: DpmController,
    effective_mixed_budget: usize,
    ttft_histogram: LatencyHistogram,
    itl_histogram: LatencyHistogram,
    total_steps: u64,
    total_requests_submitted: u64,
    total_tokens_generated: u64,
    decode_clock: BusyClock,
    prefill_clock: BusyClock,
    interleaved_decode_steps: u64,
    interleaved_decode_tokens: u64,
    interleaved_prefill_chunks: u64,
    interleaved_prefill_tokens: u64,
    interleaved_lane_secs: f64,
    /// `BackendStats::quiesce_calls` last seen: any quiesce drops every parked slot.
    seen_quiesce_calls: u64,
    pub(crate) commands: std::sync::Weak<crate::engine::CommandQueue>,
    l3_vision_resume: Option<L3VisionResume>,
    status_sink: Option<Arc<std::sync::RwLock<ExecutorStatus>>>,
}

impl<B: StageBackend> StageExecutor<B> {
    pub fn new(mut cfg: RuntimeConfig, backend: Arc<B>) -> Result<Self> {
        cfg.validate()?;
        let shared_sweep_cap = backend.shared_sweep_token_cap();
        if cfg.scheduler.mixed_batch_enabled && shared_sweep_cap.is_some() {
            // A `VEGA_BATCH_MIXED` sweep above the cap moves its decode rows onto the dense
            // prefill path, so decode logits would depend on concurrent prefill traffic.
            tracing::warn!(
                "scheduler.mixed_batch_enabled ignored: backend logits depend on sweep size; \
                 prefill and decode run as separate sweeps"
            );
            cfg.scheduler.mixed_batch_enabled = false;
        }

        let l1_blocks = cfg
            .cache
            .l1_blocks_override
            .unwrap_or_else(|| backend.l1_block_capacity())
            .min(backend.l1_block_capacity());

        // Derive L2 pinned GDN/tap/KV capacities strictly from `l2_ram_budget_bytes` (honoring overrides)!
        let gdn_plus_tap = backend.gdn_snapshot_bytes() + backend.tap_snapshot_bytes();
        let kv_both = backend.kv_block_bytes_stage(StageId::Stage0)
            + backend.kv_block_bytes_stage(StageId::Stage1);
        let (max_gdn_slots, max_kv_blocks) = cfg
            .cache
            .derived_l2_capacities(gdn_plus_tap, kv_both);

        // Bind both artifact metadata (weights/PLE/DFlash2/vision/layer_split) AND backend shapes into L3 keys!
        let artifact_fp = cfg.artifact_fingerprint();
        let layout_fingerprint = backend_layout_fingerprint(backend.as_ref(), &artifact_fp);

        let mut hicache = HiCache::new(HiCacheConfig {
            model_id: cfg.model.model_id.clone(),
            layout_fingerprint,
            l1_block_capacity: l1_blocks,
            l2: L2RamConfig {
                max_gdn_slots,
                max_tap_slots: max_gdn_slots,
                max_kv_blocks,
            },
            l3_dir: cfg.cache.l3_nvme_dir.clone(),
            l3_budget_bytes: cfg.cache.l3_nvme_budget_bytes,
            l3_io_threads: cfg.cache.l3_io_threads,
            policy: CheckpointPolicy {
                periodic_interval: cfg.cache.periodic_checkpoint_interval,
                min_spacing: cfg.cache.min_checkpoint_spacing,
                fork_point_min_hits: cfg.cache.fork_point_min_hits,
                min_message_boundary_delta: cfg.cache.min_message_boundary_tokens,
                interior_message_boundaries: cfg.cache.interior_message_boundaries,
                penultimate_min_new_tokens: cfg.cache.penultimate_message_boundary_min_tokens,
            },
            write_through_l3: cfg.cache.l3_nvme_dir.is_some(),
            l1_free_reserve_blocks: cfg.cache.l1_free_reserve_blocks.min(l1_blocks / 16),
        })?;

        hicache.configure_l3(cfg.cache.l3_shadow_budgets, cfg.cache.l3_short_min_us_per_mib);
        hicache.limit_short_admission(cfg.cache.l3_short_max_tokens);
        hicache.configure_boundary_reuse(cfg.cache.penultimate_boundary_persist_on_reuse);
        hicache.configure_l3_recheck(cfg.cache.async_l3_recheck_gain);
        hicache.configure_l3_ready_yield(cfg.scheduler.nemo_yield_l3_ready);
        let max_slots = cfg.pipeline.max_active_slots.min(backend.max_slots());
        let scheduler = LpmScheduler::new(cfg.scheduler.clone(), max_slots)
            .with_slot_parking(cfg.cache.park_idle_slots)
            .with_async_l3_restore(cfg.cache.async_l3_restore)
            .with_async_l3_min_gain(cfg.cache.async_l3_min_gain_tokens);
        // M16: dense coalesced prefill within both the backend's exact limits and the config.
        let dense = backend
            .coalesced_prefill_limits()
            .filter(|_| cfg.scheduler.coalesce_prefill_enabled)
            .map(|l| CoalescedPrefillLimits {
                min_member_tokens: l.min_member_tokens,
                max_member_tokens: l.max_member_tokens.min(cfg.scheduler.coalesce_max_member_tokens),
                max_batch_tokens: l
                    .max_batch_tokens
                    .min(cfg.scheduler.coalesce_max_batch_tokens)
                    .min(cfg.scheduler.max_batch_tokens),
            })
            .filter(|l| l.max_member_tokens >= l.min_member_tokens && l.max_batch_tokens >= l.max_member_tokens);
        let prefill =
            CoalescedPrefillPlanner::with_dense(cfg.scheduler.clone(), shared_sweep_cap, dense);
        let image_work = Arc::default();
        let spec = SpecController::new(cfg.speculative.clone())
            .with_grammar_jump_forward(cfg.scheduler.enable_grammar_jump_forward)
            .with_nano_mtp_costs(
                backend.supports_nano_decode_policy()
                    && (cfg.pipeline.nemo_timings || cfg.speculative.uses_nemo_mtp_costs()),
                Arc::clone(&image_work),
            );
        let vision = ElasticVisionController::new(
            cfg.pipeline.elastic_vision,
            cfg.pipeline.vision_idle_unload_secs,
        );
        let dpm_driver: Box<dyn DpmDriver> = if cfg!(target_os = "linux") && cfg.power.enable_dpm_hold
        {
            Box::new(SysfsDpmDriver::default_dual_mi50())
        } else {
            Box::new(MockDpmDriver::new())
        };
        let dpm = DpmController::new(
            cfg.power.enable_dpm_hold,
            cfg.power.dpm_idle_cooldown_secs,
            dpm_driver,
        );
        let effective_mixed_budget = cfg.scheduler.prefill_chunk_budget_decoding;

        Ok(Self {
            cfg,
            backend,
            hicache,
            scheduler,
            prefill,
            spec,
            vision,
            image_work,
            dpm,
            effective_mixed_budget,
            ttft_histogram: LatencyHistogram::default(),
            itl_histogram: LatencyHistogram::default(),
            total_steps: 0,
            total_requests_submitted: 0,
            total_tokens_generated: 0,
            decode_clock: BusyClock::default(),
            prefill_clock: BusyClock::default(),
            interleaved_decode_steps: 0,
            interleaved_decode_tokens: 0,
            interleaved_prefill_chunks: 0,
            interleaved_prefill_tokens: 0,
            interleaved_lane_secs: 0.0,
            seen_quiesce_calls: 0,
            commands: std::sync::Weak::new(),
            l3_vision_resume: None,
            status_sink: None,
        })
    }

    /// Attach a shared lock-free status snapshot updated right before long-running GPU prefill
    /// sweeps so HTTP `/v1/status` and `/health` stay responsive (`<1 ms`) mid-prefill.
    pub fn set_status_sink(&mut self, sink: Arc<std::sync::RwLock<ExecutorStatus>>) {
        self.status_sink = Some(sink);
    }

    pub fn publish_status_snapshot(&self) {
        if let Some(ref sink) = self.status_sink {
            if let Ok(mut guard) = sink.write() {
                *guard = self.status();
            }
        }
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    pub fn hicache(&self) -> &HiCache {
        &self.hicache
    }

    pub fn hicache_mut(&mut self) -> &mut HiCache {
        &mut self.hicache
    }

    pub fn has_work(&self) -> bool {
        self.scheduler.has_work() || self.spec.has_in_flight_decode()
    }

    /// Execution slots not held by any active sequence.
    pub fn free_slot_count(&self) -> usize {
        self.scheduler.free_slot_count()
    }

    /// Only background L3 restore reads are pending: stepping would just spin.
    pub fn idle_waiting_on_l3(&self) -> bool {
        !self.spec.has_in_flight_decode() && self.scheduler.only_waiting_on_l3_reads(&self.hicache)
    }

    fn has_reapable_active(&self) -> bool {
        self.scheduler
            .active_sequences()
            .iter()
            .any(|s| matches!(s.phase, SequencePhase::Finished(_)) || s.is_cancelled())
    }

    fn drain_in_flight_decode(&mut self) -> Result<bool> {
        if !self.spec.has_in_flight_decode() {
            return Ok(false);
        }
        let out = self.spec.drain_in_flight_decode(
            self.backend.as_ref(),
            &mut self.hicache,
            self.scheduler.active_sequences_mut(),
        )?;
        let did = out.committed_tokens > 0 || out.had_terminal_events;
        if out.committed_tokens > 0 {
            self.total_tokens_generated += out.committed_tokens as u64;
            for lat in out.latency_samples {
                self.record_latency(lat);
            }
        }
        Ok(did)
    }

    pub fn submit(&mut self, req: InferenceRequest) -> Result<SeqId> {
        self.submit_at(req, Instant::now())
    }

    pub(crate) fn submit_at(&mut self, req: InferenceRequest, enqueued_at: Instant) -> Result<SeqId> {
        if req.has_images && !self.cfg.pipeline.elastic_vision {
            return Err(VegaError::InvalidRequest(
                "multimodal image request rejected: elastic_vision is disabled".into(),
            ));
        }
        let min_blocks = req.prompt_tokens.len().div_ceil(TOKENS_PER_BLOCK as usize);
        let total_l1 = self.hicache.stats().l1_pool.total_blocks as usize;
        if self.cfg.model.nemo_path.is_some() && req.prompt_tokens.len().saturating_add(req.sampling.max_tokens) > total_l1.min(16_384) * TOKENS_PER_BLOCK as usize {
            return Err(VegaError::InvalidRequest(format!("prompt ({} tokens) plus max_tokens ({}) exceeds the {}-token context", req.prompt_tokens.len(), req.sampling.max_tokens, total_l1.min(16_384)*TOKENS_PER_BLOCK as usize)));
        }
        if min_blocks > total_l1 {
            return Err(VegaError::InvalidRequest(format!(
                "prompt length {} tokens requires at least {} L1 KV blocks, exceeding total L1 capacity ({} blocks)",
                req.prompt_tokens.len(),
                min_blocks,
                total_l1
            )));
        }
        if req.cancel_flag.load(std::sync::atomic::Ordering::Acquire) || req.event_tx.is_closed() {
            return Err(VegaError::Cancelled);
        }
        let seq_id = self.scheduler.enqueue_at(req, enqueued_at)?;
        self.total_requests_submitted += 1;
        Ok(seq_id)
    }

    /// Encode one preprocessed CHW FP32 image on Stage 0 GPU 0 with exclusive GPU 0 turn
    /// coordination (draining any in-flight Stage 0 decode first) and elastic vision loading.
    pub fn encode_image(
        &mut self,
        prepared: &vegart_core::PreparedImage,
    ) -> Result<vegart_core::EncodedImage> {
        self.prepare_image()?;
        let res = self.backend.encode_image(prepared);
        let _ = self.vision.ensure_loaded(self.backend.as_ref(), &mut self.hicache, Instant::now());
        res
    }

    pub(crate) fn prepare_image(&mut self) -> Result<()> {
        if !self.cfg.pipeline.elastic_vision {
            return Err(VegaError::InvalidRequest(
                "vision encoding rejected: elastic_vision is disabled".into(),
            ));
        }
        let _ = self.drain_in_flight_decode()?;
        let now = Instant::now();
        let _ = self.dpm.tick(true, now);
        self.vision
            .ensure_loaded(self.backend.as_ref(), &mut self.hicache, now)?;
        Ok(())
    }

    /// Cancel and reap every queued and active sequence cleanly on shutdown, flushing pending L3 writes.
    pub fn cancel_and_reap_all(&mut self) -> Result<usize> {
        self.spec.abort_in_flight_decode(self.backend.as_ref());
        let n = self.scheduler.cancel_and_reap_all(&mut self.hicache)?;
        self.hicache.flush_l3();
        Ok(n)
    }

    /// Telemetry only: run the busy clocks for the kinds of work now pending.
    fn set_busy(&mut self, decoding: bool, prefilling: bool) {
        let now = Instant::now();
        self.decode_clock.set(decoding, now);
        self.prefill_clock.set(prefilling, now);
    }

    fn record_latency(&mut self, lat: (Option<f64>, Option<f64>)) {
        if let Some(ttft) = lat.0 {
            self.ttft_histogram.observe(ttft);
        }
        if let Some(itl) = lat.1 {
            self.itl_histogram.observe(itl);
        }
    }

    /// Execute one unified scheduler tick:
    /// - **Mixed load** (prefill + decode active & `mixed_batch_enabled`): Sarathi piggybacked
    ///   mixed batch (`execute_mixed_batch`) reserving decode seed rows first, trimming speculative
    ///   widths to honor `max_batch_tokens`, and filling remaining budget with prefill slices.
    /// - **Pure decode** (no prefillers): zero-overhead monolithic HIP graph path (`SoloPw2`/`BatchPiped`).
    /// - **Pure prefill** (no decoders): full `C = 2048` coalesced prefill sweep.
    pub fn step(&mut self) -> Result<bool> {
        let continuing = self.defer_commands_for_l3_vision();
        let res = self.step_inner();
        if continuing && let Some(resume) = self.l3_vision_resume.as_mut() {
            resume.steps_left -= 1;
        }
        if !res.as_ref().is_ok_and(|did_work| *did_work) || !self.defer_commands_for_l3_vision() {
            self.l3_vision_resume = None;
        }
        if res.is_err() {
            // Any step error may leave slot state unverified: never re-admit a parked slot after it.
            self.hicache.clear_parked_slots();
        }
        self.sync_parked_slots_with_quiesce();
        if !self.has_work() {
            self.set_busy(false, false);
        }
        res
    }

    /// Drop every parked slot once the backend quiesced (error recovery) since the last check.
    fn sync_parked_slots_with_quiesce(&mut self) {
        let q = self.backend.stats().quiesce_calls;
        if q != self.seen_quiesce_calls {
            self.seen_quiesce_calls = q;
            self.hicache.clear_parked_slots();
        }
    }

    fn step_inner(&mut self) -> Result<bool> {
        let now = Instant::now();
        let mut did_work = false;

        // Non-blocking L3 housekeeping: finished write-behind jobs and background restore reads.
        self.hicache.poll_l3();

        // 1) Reap finished / client-cancelled sequences first to reclaim slots and L1 pins.
        //    Drain any in-flight overlapped Stage 0 decode group BEFORE mutating `active` slots!
        if self.has_reapable_active() && self.drain_in_flight_decode()? {
            did_work = true;
        }
        let initial_reaped = if self.has_reapable_active() || self.scheduler.waiting_len() > 0 {
            self.scheduler
                .reap_finished_and_cancelled(&mut self.hicache)?
        } else {
            0
        };
        if initial_reaped > 0 {
            did_work = true;
        }

        // 1b) Keep the L1 free reserve topped up so decode block crossings and speculative
        //     reservations allocate without spilling (each spill syncs the pipeline). Only when
        //     it ran low: one drain + one batched spill per refill instead of one per allocation.
        if self.hicache.l1_reserve_low() && self.scheduler.active_len() > 0 {
            if self.drain_in_flight_decode()? {
                did_work = true;
            }
            self.hicache.maintain_l1_reserve(self.backend.as_ref());
        }

        // 2) Power & elastic vision housekeeping
        let encoding = self.image_work.load(std::sync::atomic::Ordering::Acquire) > 0;
        let busy = self.has_work() || encoding;
        if let Err(e) = self.dpm.tick(busy, now) {
            tracing::warn!(error = %e, "DPM tick failed; continuing inference");
        }
        if self.scheduler.has_active_images() {
            if self.drain_in_flight_decode()? {
                did_work = true;
            }
            if let Err(e) =
                self.vision
                    .ensure_loaded(self.backend.as_ref(), &mut self.hicache, now)
            {
                self.scheduler
                    .fail_image_sequences(&format!("elastic vision load failed: {e}"));
                let reaped_img = self
                    .scheduler
                    .reap_finished_and_cancelled(&mut self.hicache)?;
                if reaped_img > 0 {
                    did_work = true;
                }
            }
        } else if let Err(e) = self
            .vision
            .maybe_unload_idle(self.backend.as_ref(), encoding, now)
        {
            tracing::warn!(error = %e, "elastic vision idle unload failed");
        }

        if !self.has_work() {
            return Ok(did_work);
        }

        self.total_steps += 1;

        // 3) Admit waiting requests (L2-preempted first, then LPM-ordered) into free slots.
        //    Drain any in-flight overlapped Stage 0 decode group before admitting new requests.
        //    Sequences waiting on a background L3 read need nothing until it lands: the decode
        //    pipeline keeps running undrained meanwhile.
        if self.scheduler.waiting_len() > 0
            && !self.scheduler.all_waiting_on_l3_reads(&self.hicache)
        {
            if self.drain_in_flight_decode()? {
                did_work = true;
            }
            self.hicache.maintain_l1_reserve(self.backend.as_ref());
            self.sync_parked_slots_with_quiesce();
            if self.has_reapable_active() {
                if self.cfg.scheduler.cache_generation_tips {
                    self.cache_completed_generation_tips();
                }
                if self
                    .scheduler
                    .reap_finished_and_cancelled(&mut self.hicache)?
                    > 0
                {
                    did_work = true;
                }
            }
            let admitted = self
                .scheduler
                .admit_waiting(self.backend.as_ref(), &mut self.hicache)?;
            if admitted > 0 {
                did_work = true;
            }
        }

        let has_prefilling = self
            .scheduler
            .active_sequences()
            .iter()
            .any(|s| s.phase == SequencePhase::Prefilling && s.remaining_prefill_tokens() > 0);
        let has_decoding = self
            .scheduler
            .active_sequences()
            .iter()
            .any(|s| s.phase == SequencePhase::Decoding && s.remaining_generation_budget() > 0);
        self.set_busy(has_decoding, has_prefilling);
        if !has_decoding || has_prefilling || self.image_work.load(std::sync::atomic::Ordering::Acquire) > 0 {
            self.spec.pause_nano_cost_energy();
        }

        let max_batch = self.cfg.scheduler.max_batch_tokens;

        if self.cfg.scheduler.mixed_batch_enabled && has_prefilling && has_decoding {
            if self.drain_in_flight_decode()? {
                did_work = true;
            }
            // === Branch A: Sarathi Piggybacked Mixed Batch ===
            // Compute decode cap so `decode + min_mixed_prefill <= max_batch_tokens` (while always
            // guaranteeing at least 1 seed row per active decoder).
            let active_decoders = self
                .scheduler
                .active_sequences()
                .iter()
                .filter(|s| {
                    s.phase == SequencePhase::Decoding && s.remaining_generation_budget() > 0
                })
                .count();
            let max_decode_cap = max_batch
                .saturating_sub(self.cfg.scheduler.min_mixed_prefill_tokens)
                .max(active_decoders);

            let prepared_opt = self.spec.prepare_mixed_decode(
                self.backend.as_ref(),
                &mut self.hicache,
                self.scheduler.active_sequences_mut(),
                max_decode_cap,
            )?;

            match prepared_opt {
                Some(prep) if !prep.is_empty() => {
                    // Enforce hard `max_batch_tokens` ceiling on combined `decode + prefill`!
                    let decode_toks = prep.total_tokens();
                    let prefill_cap_from_max = max_batch.saturating_sub(decode_toks);
                    let prefill_budget = self
                        .effective_mixed_budget
                        .saturating_sub(decode_toks)
                        .max(self.cfg.scheduler.min_mixed_prefill_tokens)
                        .min(prefill_cap_from_max);

                    let prefill_plan = match self.prefill.build_batch_with_budget(
                        self.backend.as_ref(),
                        &mut self.hicache,
                        self.scheduler.active_sequences_mut(),
                        prefill_budget,
                    ) {
                        Ok(mut plan) => {
                            if let Some(p) = plan.as_mut() {
                                self.assign_checkpoint_parks(p);
                            }
                            plan
                        }
                        Err(VegaError::CapacityExhausted(_)) => None,
                        Err(e) => {
                            SpecController::rollback_prepared_blocks(
                                &mut self.hicache,
                                self.scheduler.active_sequences_mut(),
                                &prep,
                            );
                            let _ = self
                                .scheduler
                                .reap_finished_and_cancelled(&mut self.hicache);
                            return Err(e);
                        }
                    };

                    if let Some(plan) = prefill_plan {
                        // Step A3: Execute ONE unified mixed MoE sweep (`VEGA_BATCH_MIXED`)!
                        did_work = true;
                        let mixed_in = MixedBatchInput {
                            decode_slices: prep.inputs.clone(),
                            prefill_slices: plan.slices.clone(),
                        };
                        let sweep_start = Instant::now();
                        self.publish_status_snapshot();
                        let mixed_out = match self.backend.execute_mixed_batch(&mixed_in) {
                            Ok(out) => out,
                            Err(e) => {
                                // Quiesce BOTH stages before failing participants & recycling pins!
                                let _ = self.backend.quiesce();
                                self.fail_mixed_participants(
                                    &prep.runnable_indices,
                                    &plan.seq_indices,
                                    &format!("mixed batch backend error: {e}"),
                                );
                                self.scheduler
                                    .reap_finished_and_cancelled(&mut self.hicache)?;
                                return Err(e);
                            }
                        };
                        self.adapt_mixed_budget_for_slo(sweep_start.elapsed().as_millis() as u64);

                        // Validate BOTH decode & prefill outputs strictly BEFORE mutating state!
                        if let Err(e) =
                            validate_decode_outputs(&prep.inputs, &mixed_out.decode_outputs, self.backend.as_ref())
                                .and_then(|()| {
                                    validate_prefill_outputs(
                                        &plan.slices,
                                        &mixed_out.prefill_outputs,
                                        self.backend.as_ref(),
                                        &[],
                                    )
                                })
                        {
                            let _ = self.backend.quiesce();
                            self.fail_mixed_participants(
                                &prep.runnable_indices,
                                &plan.seq_indices,
                                &e.to_string(),
                            );
                            self.scheduler
                                .reap_finished_and_cancelled(&mut self.hicache)?;
                            return Err(e);
                        }

                        self.commit_prefill_outputs(&plan, mixed_out.prefill_outputs, &[]);
                        let dec_out = self.spec.finish_mixed_decode(
                            self.backend.as_ref(),
                            &mut self.hicache,
                            self.scheduler.active_sequences_mut(),
                            prep,
                            &mixed_out.decode_outputs,
                            true,
                        )?;
                        self.total_tokens_generated += dec_out.committed_tokens as u64;
                        for lat in dec_out.latency_samples {
                            self.record_latency(lat);
                        }
                    } else {
                        // Decode-only fallback (under L1 pressure or zero remaining max_batch room):
                        // Pass `was_mixed_sweep = false` so `mixed_steps` is NOT falsely incremented!
                        did_work = true;
                        let outputs = match self.backend.execute_decode_batch(&prep.inputs) {
                            Ok(out) => out,
                            Err(e) => {
                                let _ = self.backend.quiesce();
                                for &idx in &prep.runnable_indices {
                                    self.scheduler.active_sequences_mut()[idx]
                                        .emit_error(format!("decode backend error: {e}"));
                                }
                                self.scheduler
                                    .reap_finished_and_cancelled(&mut self.hicache)?;
                                return Err(e);
                            }
                        };
                        if let Err(e) =
                            validate_decode_outputs(&prep.inputs, &outputs, self.backend.as_ref())
                        {
                            let _ = self.backend.quiesce();
                            for &idx in &prep.runnable_indices {
                                self.scheduler.active_sequences_mut()[idx]
                                    .emit_error(e.to_string());
                            }
                            self.scheduler
                                .reap_finished_and_cancelled(&mut self.hicache)?;
                            return Err(e);
                        }
                        let dec_out = self.spec.finish_mixed_decode(
                            self.backend.as_ref(),
                            &mut self.hicache,
                            self.scheduler.active_sequences_mut(),
                            prep,
                            &outputs,
                            false,
                        )?;
                        self.total_tokens_generated += dec_out.committed_tokens as u64;
                        for lat in dec_out.latency_samples {
                            self.record_latency(lat);
                        }
                    }
                }
                other => {
                    // Reap any grammar-stopped / cancelled decoders FIRST before deciding OOM!
                    let had_term = other.as_ref().is_some_and(|p| p.had_terminal_events);
                    let deferred_oom = other.as_ref().is_some_and(|p| p.deferred_due_to_oom);
                    let deferred_indices = other
                        .map(|p| p.deferred_indices)
                        .unwrap_or_default();
                    let reaped_now = self
                        .scheduler
                        .reap_finished_and_cancelled(&mut self.hicache)?;
                    if had_term || reaped_now > 0 {
                        did_work = true;
                    }

                    if deferred_oom && reaped_now == 0 {
                        // Still OOM after reaping: try zero-loss L2 preemption of a victim holding
                        // `> 0` exclusive L1 blocks (NEVER kills a 0-block prefiller!).
                        if self.handle_decode_oom(&deferred_indices)? {
                            did_work = true;
                        }
                    } else if !deferred_oom
                        && self.run_standalone_prefill(
                            self.cfg.scheduler.prefill_chunk_budget_idle.min(max_batch),
                        )?
                    {
                        did_work = true;
                    }
                }
            }
        } else {
            // === Branch B / C: Pure Prefill, Pure Decode, or Legacy Separate Mode ===
            let mut interleaved = false;
            if has_prefilling {
                if self.drain_in_flight_decode()? {
                    did_work = true;
                }
                if has_decoding
                    && self.cfg.scheduler.pp2_interleave_enabled
                    && self.backend.supports_pipelined_decode()
                {
                    match self.run_interleaved_prefill(max_batch)? {
                        InterleaveOutcome::Ran => {
                            did_work = true;
                            interleaved = true;
                        }
                        InterleaveOutcome::Declined(did) => did_work |= did,
                    }
                } else {
                    let budget = if has_decoding {
                        self.cfg
                            .scheduler
                            .prefill_chunk_budget_decoding
                            .min(max_batch)
                    } else {
                        self.cfg.scheduler.prefill_chunk_budget_idle
                    };
                    if self.run_standalone_prefill(budget)? {
                        did_work = true;
                    }
                }
            }

            // A standalone prefill can emit the first token while this tick's
            // initial snapshot still has no decoders. Let a small new text group
            // take one decode turn before a later actor admission/prefill tick.
            let immediate_first_decode = !interleaved && has_prefilling && !has_decoding
                && self.cfg.scheduler.nemo_first_decode_immediate
                && self.backend.supports_nano_decode_policy()
                && self.scheduler.waiting_len() == 0
                && self.image_work.load(std::sync::atomic::Ordering::Acquire) == 0
                && !self.scheduler.has_active_images()
                && {
                    let mut count = 0;
                    let only_first_text = self.scheduler.active_sequences().iter().filter(|seq| {
                        seq.phase == SequencePhase::Decoding && seq.remaining_generation_budget() > 0
                    }).all(|seq| {
                        count += 1;
                        seq.generated_tokens.len() == 1 && seq.grammar.is_none() && !seq.is_cancelled()
                    });
                    only_first_text && (1..4).contains(&count)
                };
            if immediate_first_decode {
                let still_prefilling = self.scheduler.active_sequences().iter().any(|seq| {
                    seq.phase == SequencePhase::Prefilling && seq.remaining_prefill_tokens() > 0
                });
                self.set_busy(true, still_prefilling);
            }
            // An interleaved prefill already ran one decode turn per micro-chunk this step.
            if !interleaved
                && (has_decoding || !has_prefilling || self.spec.has_in_flight_decode() || immediate_first_decode)
            {
                // When interleaving chunked prefill with active decoders, run up to
                // `decode_steps_per_prefill_chunk` decode steps per prefill chunk so active
                // streaming agents stay smooth instead of starving behind multi-thousand-token prefills.
                let decode_burst = if has_prefilling && has_decoding {
                    self.cfg.scheduler.decode_steps_per_prefill_chunk.max(1)
                } else {
                    1
                };
                for burst_i in 0..decode_burst {
                    if burst_i > 0 {
                        let still_decoding = self
                            .scheduler
                            .active_sequences()
                            .iter()
                            .any(|s| {
                                s.phase == SequencePhase::Decoding
                                    && s.remaining_generation_budget() > 0
                            });
                        if !still_decoding && !self.spec.has_in_flight_decode() {
                            break;
                        }
                    }
                    let dec_out = self.spec.step_decode(
                        self.backend.as_ref(),
                        &mut self.hicache,
                        self.scheduler.active_sequences_mut(),
                        max_batch,
                    )?;
                    if immediate_first_decode && dec_out.committed_tokens > 0 {
                        self.spec.note_immediate_first_decode();
                    }
                    if dec_out.committed_tokens > 0 || dec_out.had_terminal_events {
                        did_work = true;
                        self.total_tokens_generated += dec_out.committed_tokens as u64;
                        for lat in dec_out.latency_samples {
                            self.record_latency(lat);
                        }
                    }
                    if dec_out.deferred_due_to_oom && dec_out.committed_tokens == 0 {
                        if self.drain_in_flight_decode()? {
                            did_work = true;
                        }
                        let reaped_now = self
                            .scheduler
                            .reap_finished_and_cancelled(&mut self.hicache)?;
                        if reaped_now > 0 || self.handle_decode_oom(&dec_out.deferred_indices)? {
                            did_work = true;
                        }
                        break;
                    }
                    if dec_out.committed_tokens == 0 && !self.spec.has_in_flight_decode() {
                        break;
                    }
                }
            }
        }

        // 5) Best-effort cache completed non-thinking generation tips & reap finished sequences!
        //    Only drain an in-flight overlapped Stage 0 group when an active sequence is actually
        //    ready to reap (keeps 2-group concurrent decode running at zero pipeline bubble!).
        if self.has_reapable_active() {
            if self.drain_in_flight_decode()? {
                did_work = true;
            }
            if self.cfg.scheduler.cache_generation_tips {
                self.cache_completed_generation_tips();
            }
            let end_reaped = self
                .scheduler
                .reap_finished_and_cancelled(&mut self.hicache)?;
            if end_reaped > 0 {
                did_work = true;
            }
        } else if self.scheduler.waiting_len() > 0 {
            let end_reaped = self
                .scheduler
                .reap_finished_and_cancelled(&mut self.hicache)?;
            if end_reaped > 0 {
                did_work = true;
            }
        }

        Ok(did_work)
    }

    /// Handle L1 OOM on decoding sequences cleanly:
    /// 1) If another active sequence holds `> 0` exclusive L1 blocks and L2 preemption is enabled,
    ///    preempt THAT victim to L2 RAM (zero data loss, zero 0-block victims!).
    /// 2) Otherwise (no other active block holder exists, so the OOM decoder itself exceeds L1),
    ///    terminate the deferred OOM decoder cleanly with `CapacityExhausted` so it never spins!
    fn handle_decode_oom(&mut self, deferred_indices: &[usize]) -> Result<bool> {
        let exclude = if deferred_indices.len() == 1 {
            self.scheduler
                .active_sequences()
                .get(deferred_indices[0])
                .map(|s| s.seq_id)
        } else {
            None
        };
        if self.cfg.scheduler.l2_preemption_enabled
            && self.scheduler.preempt_best_victim_to_l2(
                self.backend.as_ref(),
                &mut self.hicache,
                exclude,
            )?
        {
            return Ok(true);
        }

        // No preemptable victim exists (e.g. solo 64-tok sequence on a 1-block pool requesting
        // token 65, or L2 RAM also full): terminate deferred OOM decoders explicitly!
        let mut failed = false;
        let active = self.scheduler.active_sequences_mut();
        for &idx in deferred_indices {
            if let Some(seq) = active.get_mut(idx) {
                if seq.phase == SequencePhase::Decoding {
                    seq.emit_error(
                        "L1 KV capacity exhausted: sequence exceeded available L1 pool capacity"
                            .into(),
                    );
                    failed = true;
                }
            }
        }
        if failed {
            self.scheduler
                .reap_finished_and_cancelled(&mut self.hicache)?;
        }
        Ok(failed)
    }

    fn adapt_mixed_budget_for_slo(&mut self, elapsed_ms: u64) {
        let Some(slo_ms) = self.cfg.scheduler.slo_target_mixed_step_ms else {
            return;
        };
        let min_b = self.cfg.scheduler.min_mixed_prefill_tokens;
        let max_b = self.cfg.scheduler.prefill_chunk_budget_decoding;
        if elapsed_ms > slo_ms {
            self.effective_mixed_budget = (self.effective_mixed_budget / 2).max(min_b);
        } else if elapsed_ms.saturating_mul(10) < slo_ms.saturating_mul(7) {
            self.effective_mixed_budget = (self.effective_mixed_budget + 64).min(max_b);
        }
    }

    fn cache_completed_generation_tips(&mut self) {
        let active = self.scheduler.active_sequences();
        let candidates: Vec<(usize, usize)> = active
            .iter()
            .enumerate()
            .filter_map(|(idx, seq)| {
                let normal_done = matches!(
                    seq.phase,
                    SequencePhase::Finished(
                        FinishReason::Stop | FinishReason::Length | FinishReason::GrammarStop
                    )
                );
                if !normal_done
                    || seq.starts_in_thinking
                    || seq.slot_id.is_none()
                    || seq.blocks.is_empty()
                {
                    return None;
                }
                let settled_len = seq.kv_populated_len();
                if settled_len <= seq.prompt_len() || settled_len < 256 {
                    return None;
                }
                Some((idx, settled_len))
            })
            .collect();

        for (idx, settled_len) in candidates {
            let seq = &self.scheduler.active_sequences()[idx];
            let slot = seq.slot_id.unwrap();
            let extra_gen = settled_len - seq.prompt_len();
            if extra_gen > seq.generated_tokens.len() {
                continue;
            }
            let mut full_atoms = Vec::with_capacity(settled_len);
            full_atoms.extend_from_slice(&seq.atoms);
            for &tok in &seq.generated_tokens[..extra_gen] {
                full_atoms.push(PrefixAtom::Token(tok));
            }
            if self.hicache.has_exact_checkpoint(&full_atoms) {
                continue;
            }
            let Ok(gdn) = self.backend.snapshot_slot_gdn(slot) else {
                continue;
            };
            let Ok(taps) = self.backend.snapshot_slot_taps(slot) else {
                continue;
            };
            // Keep completed generation tips hot in L1/L2 RAM without churning L3 NVMe on every
            // turn (prompt-end `RequestEnd` and shared `ForkPoint` checkpoints write through to L3,
            // and L2 eviction still flushes cold generation tips automatically if needed).
            let inserted = self.hicache.insert_checkpoint_with_priority(
                self.backend.as_ref(),
                &full_atoms,
                &seq.blocks,
                gdn,
                taps,
                CheckpointKind::RequestEnd,
                false,
            );
            // The slot still holds exactly the bytes just captured: let the reaper park it.
            if let Ok(node) = inserted {
                let tip = self.hicache.checkpoint_id_of(node).map(|cp| (node, cp));
                self.scheduler.active_sequences_mut()[idx].parkable_tip = tip;
            }
        }
    }

    fn l3_vision_resume_remaining(&self) -> Option<usize> {
        let resume = self.l3_vision_resume.as_ref()?;
        if resume.steps_left == 0 {
            return None;
        }
        let seq = self.scheduler.active_sequences().iter().find(|seq| {
            seq.seq_id == resume.seq_id && seq.phase == SequencePhase::Prefilling && !seq.is_cancelled()
        })?;
        let remaining = resume.end.saturating_sub(seq.prefill_cursor);
        (remaining > 0).then_some(remaining)
    }

    pub(crate) fn defer_commands_for_l3_vision(&self) -> bool {
        self.l3_vision_resume_remaining().is_some()
    }

    fn take_small_joined_resume(&mut self) -> bool {
        if self.l3_vision_resume_remaining().is_none() {
            return false;
        }
        let Some(resume) = self.l3_vision_resume.as_mut() else { return false };
        if !std::mem::take(&mut resume.join_pending) {
            return false;
        }
        let mut short_tokens = 0;
        for seq in self.scheduler.active_sequences() {
            if seq.seq_id == resume.seq_id {
                continue;
            }
            if seq.phase != SequencePhase::Prefilling || seq.has_images
                || seq.remaining_generation_budget() != 1 || seq.l3_activated_at.is_none()
            {
                return false;
            }
            short_tokens += seq.remaining_prefill_tokens();
        }
        (1..=64).contains(&short_tokens)
    }

    fn run_standalone_prefill(&mut self, token_budget: usize) -> Result<bool> {
        let token_budget = self.l3_vision_resume_remaining().map_or(token_budget, |remaining| token_budget.min(remaining));
        let joined = self.take_small_joined_resume();
        let alternate = joined.then(|| self.prefill.small_joined_resume());
        let token_budget = if joined { token_budget.min(128) } else { token_budget };
        match self.plan_prefill_with(token_budget, alternate.as_ref())? {
            PrefillPlanning::Planned(plan) => self.execute_prefill_plan(plan),
            PrefillPlanning::Nothing(did_work) => Ok(did_work),
        }
    }

    /// Plan the next prefill batch within `token_budget`, resolving L1 OOM by reaping or zero-loss
    /// L2 preemption and failing only genuinely unschedulable prefillers.
    fn plan_prefill(&mut self, token_budget: usize) -> Result<PrefillPlanning> {
        self.plan_prefill_with(token_budget, None)
    }

    fn plan_prefill_with(&mut self, token_budget: usize, alternate: Option<&CoalescedPrefillPlanner>) -> Result<PrefillPlanning> {
        // Attempt up to 2 tries when L1 OOM can be resolved cleanly via reap or zero-loss L2 preemption!
        let mut plan_opt: Option<PrefillBatchPlan> = None;
        for attempt in 0..2 {
            match alternate.unwrap_or(&self.prefill).build_batch_with_budget(
                self.backend.as_ref(),
                &mut self.hicache,
                self.scheduler.active_sequences_mut(),
                token_budget,
            ) {
                Ok(plan) => {
                    plan_opt = plan;
                    break;
                }
                Err(VegaError::CapacityExhausted(msg)) => {
                    if attempt == 0 {
                        let reaped = self
                            .scheduler
                            .reap_finished_and_cancelled(&mut self.hicache)?;
                        if reaped > 0 {
                            continue;
                        }
                        if self.cfg.scheduler.l2_preemption_enabled
                            && self.scheduler.preempt_best_victim_to_l2(
                                self.backend.as_ref(),
                                &mut self.hicache,
                                None,
                            )?
                        {
                            continue;
                        }
                    }

                    // Still OOM with no preemptable victim -> fail only genuinely unschedulable
                    // prefillers (never fail all when an active decoder will finish & free blocks!).
                    let any_decoding = self
                        .scheduler
                        .active_sequences()
                        .iter()
                        .any(|s| s.phase == SequencePhase::Decoding);
                    let total_l1 = self.hicache.stats().l1_pool.total_blocks as usize;
                    let mut failed_any = false;
                    for seq in self.scheduler.active_sequences_mut() {
                        if seq.phase == SequencePhase::Prefilling {
                            let min_needed = seq.prompt_len().div_ceil(TOKENS_PER_BLOCK as usize);
                            if min_needed > total_l1 || !any_decoding {
                                seq.emit_error(format!(
                                    "L1 KV capacity exhausted during prefill: {msg}"
                                ));
                                failed_any = true;
                            }
                        }
                    }
                    if failed_any {
                        self.scheduler
                            .reap_finished_and_cancelled(&mut self.hicache)?;
                        return Ok(PrefillPlanning::Nothing(true));
                    }
                    return Ok(PrefillPlanning::Nothing(false));
                }
                Err(e) => {
                    let _ = self
                        .scheduler
                        .reap_finished_and_cancelled(&mut self.hicache);
                    return Err(e);
                }
            }
        }

        if let Some(plan) = plan_opt.as_mut() {
            self.assign_checkpoint_parks(plan);
        }
        Ok(plan_opt.map_or(PrefillPlanning::Nothing(false), PrefillPlanning::Planned))
    }

    /// Reserve an idle slot for every slice that captures its sequence's last `MessageBoundary`
    /// checkpoint, so the backend copies that checkpoint's live slot state into it device to
    /// device (`CheckpointParkTarget`). The next chat turn re-renders the assistant turn (dropping
    /// `<think>`) and so resumes exactly at that boundary: it readmits the parked slot from L1 with
    /// no GDN H2D upload. A slice that gets no free slot simply captures without parking.
    fn assign_checkpoint_parks(&mut self, plan: &mut PrefillBatchPlan) {
        let mut reserved: Vec<SlotId> = Vec::new();
        for (&seq_idx, slice) in plan.seq_indices.iter().zip(plan.slices.iter_mut()) {
            slice.park_checkpoint = None;
            let Some(boundary) = self.scheduler.active_sequences()[seq_idx]
                .planned_checkpoints
                .iter()
                .filter(|p| p.kind == CheckpointKind::MessageBoundary)
                .map(|p| p.prefix_len)
                .max()
            else {
                continue;
            };
            if !slice.checkpoint_lengths.contains(&boundary) {
                continue;
            }
            let Some(slot) = self.scheduler.reserve_park_slot(&mut self.hicache, &reserved) else {
                continue;
            };
            reserved.push(slot);
            slice.park_checkpoint = Some(CheckpointParkTarget {
                prefix_len: boundary,
                slot,
            });
        }
    }

    /// Release the L1 reservations of a planned batch that will not run (its cursors never
    /// advanced) and restore the planner's per-sequence skip counters.
    fn unplan_prefill(&mut self, plan: &PrefillBatchPlan, skips: &HashMap<SeqId, usize>) {
        let active = self.scheduler.active_sequences_mut();
        for &idx in &plan.seq_indices {
            let seq = &mut active[idx];
            let cursor = seq.prefill_cursor;
            let _ = self.hicache.rollback_sequence_blocks(&mut seq.blocks, cursor);
            let _ = seq.sync_page_table();
        }
        for seq in active.iter_mut() {
            if let Some(&n) = skips.get(&seq.seq_id) {
                seq.prefill_skips = n;
            }
        }
    }

    /// `PP=2` gap filling: plan the next prefill with the IDLE budget (so a long prompt is cut into
    /// exactly the micro-chunks it gets when no decoder is active) and, when it is a single slice
    /// the backend can pipeline step by step, run one split-stage decode turn between consecutive
    /// micro-chunks. Anything else falls back to the regular decode-budget prefill.
    fn run_interleaved_prefill(&mut self, max_batch: usize) -> Result<InterleaveOutcome> {
        let skips: HashMap<SeqId, usize> = self
            .scheduler
            .active_sequences()
            .iter()
            .map(|s| (s.seq_id, s.prefill_skips))
            .collect();
        let plan = match self.plan_prefill(self.cfg.scheduler.prefill_chunk_budget_idle)? {
            PrefillPlanning::Planned(plan) => plan,
            PrefillPlanning::Nothing(did_work) => return Ok(InterleaveOutcome::Declined(did_work)),
        };
        let eligible =
            plan.slices.len() == 1 && self.backend.can_interleave_prefill(&plan.slices[0]);
        if !eligible {
            self.unplan_prefill(&plan, &skips);
            let budget = self
                .cfg
                .scheduler
                .prefill_chunk_budget_decoding
                .min(max_batch);
            return self
                .run_standalone_prefill(budget)
                .map(InterleaveOutcome::Declined);
        }
        self.execute_interleaved_prefill(plan, max_batch)?;
        Ok(InterleaveOutcome::Ran)
    }

    /// Drive one step-able pipelined prefill slice to completion with
    /// `interleave_decode_steps_per_chunk` decode turns between consecutive micro-chunks:
    /// `GPU 0: S0[k] -> decode S0 (xN) -> S0[k+1]` and `GPU 1: S1[k-1] -> decode S1 (xN) -> S1[k]`.
    ///
    /// `S0[k + 1]` is queued behind the last decode Stage 0 BEFORE `S1[k]` is launched, so GPU 0
    /// computes `S0[k + 1]` while GPU 1 computes `S1[k]` (one micro-chunk costs `max(S0, S1)` plus
    /// the decode turns, not `S0 + S1`). Decode tokens are verified and rolled back BEFORE they
    /// are emitted, every turn. A decode failure fails only the decoders (the prefill continues
    /// alone); a prefill failure aborts the lane, quiesces both GPUs, and fails only the
    /// prefilling sequence.
    fn execute_interleaved_prefill(&mut self, plan: PrefillBatchPlan, max_batch: usize) -> Result<()> {
        let backend = Arc::clone(&self.backend);
        let seq_idx = plan.seq_indices[0];
        let turns_per_chunk = self.cfg.scheduler.interleave_decode_steps_per_chunk.max(1);
        let lane_started = Instant::now();
        self.publish_status_snapshot();
        let mut handle = match backend.begin_pipelined_prefill(&plan.slices[0]) {
            Ok(h) => h,
            Err(e) => return Err(self.fail_interleaved_prefill(None, seq_idx, e)),
        };
        if let Err(e) = backend.launch_pipelined_prefill_stage0(&mut handle) {
            return Err(self.fail_interleaved_prefill(Some(handle), seq_idx, e));
        }

        let mut decode_err: Option<VegaError> = None;
        let mut oom_deferred: Option<Vec<usize>> = None;
        let mut cancelled = false;
        // Loop invariant: `S0[k]` is launched and `S1[k]` is not (k = `handle.stage1_launched()`).
        while !handle.all_launched() {
            if self.scheduler.active_sequences()[seq_idx].is_cancelled() {
                cancelled = true;
                break;
            }
            let mut s0_res: Option<Result<()>> = None;
            for t in 0..turns_per_chunk {
                let turn = if decode_err.is_none() {
                    match self.spec.launch_interleaved_decode(
                        backend.as_ref(),
                        &mut self.hicache,
                        self.scheduler.active_sequences_mut(),
                        max_batch,
                    ) {
                        Ok(t) => Some(t),
                        Err(e) => {
                            decode_err = Some(e);
                            None
                        }
                    }
                } else {
                    None
                };
                let launched = turn
                    .as_ref()
                    .is_some_and(crate::spec::InterleavedDecodeTurn::is_launched);
                // Queue `S0[k + 1]` on GPU 0 right behind the last decode Stage 0 of this gap,
                // before `S1[k]` is launched, so both GPUs stay busy.
                let last_turn = t + 1 == turns_per_chunk || !launched;
                if last_turn && handle.can_launch_stage0() {
                    s0_res = Some(backend.launch_pipelined_prefill_stage0(&mut handle));
                }
                if let Some(turn) = turn {
                    match self.spec.finish_interleaved_decode(
                        backend.as_ref(),
                        &mut self.hicache,
                        self.scheduler.active_sequences_mut(),
                        turn,
                    ) {
                        Ok(out) => {
                            if launched {
                                self.interleaved_decode_steps += 1;
                            }
                            self.interleaved_decode_tokens += out.committed_tokens as u64;
                            self.total_tokens_generated += out.committed_tokens as u64;
                            for lat in out.latency_samples {
                                self.record_latency(lat);
                            }
                            oom_deferred = (out.deferred_due_to_oom && out.committed_tokens == 0)
                                .then_some(out.deferred_indices);
                        }
                        Err(e) => decode_err = Some(e),
                    }
                }
                if last_turn || decode_err.is_some() || matches!(s0_res, Some(Err(_))) {
                    break;
                }
            }
            if s0_res.is_none() && handle.can_launch_stage0() {
                s0_res = Some(backend.launch_pipelined_prefill_stage0(&mut handle));
            }
            if let Some(Err(e)) = s0_res {
                return Err(self.fail_interleaved_prefill(Some(handle), seq_idx, e));
            }
            if let Err(e) = backend.launch_pipelined_prefill_stage1(&mut handle) {
                return Err(self.fail_interleaved_prefill(Some(handle), seq_idx, e));
            }
            self.interleaved_prefill_chunks += 1;
            self.publish_status_snapshot();
        }

        if cancelled {
            // Waits for the lane's queued GPU work before its blocks can be released by the reaper.
            backend.abort_pipelined_prefill(handle)?;
        } else {
            let out = match backend.finish_pipelined_prefill(handle) {
                Ok(o) => o,
                Err(e) => return Err(self.fail_interleaved_prefill(None, seq_idx, e)),
            };
            if let Err(e) =
                validate_prefill_outputs(&plan.slices, std::slice::from_ref(&out), backend.as_ref(), &[])
            {
                return Err(self.fail_interleaved_prefill(None, seq_idx, e));
            }
            self.interleaved_prefill_tokens += plan.slices[0].tokens.len() as u64;
            self.interleaved_lane_secs += lane_started.elapsed().as_secs_f64();
            self.commit_prefill_outputs(&plan, vec![out], &[]);
        }

        if let Some(e) = decode_err {
            self.scheduler
                .reap_finished_and_cancelled(&mut self.hicache)?;
            return Err(e);
        }
        if let Some(deferred) = oom_deferred {
            let reaped = self
                .scheduler
                .reap_finished_and_cancelled(&mut self.hicache)?;
            if reaped == 0 {
                self.handle_decode_oom(&deferred)?;
            }
        }
        Ok(())
    }

    /// Abort the interleaved prefill lane (if still open), quiesce both GPUs, fail the prefilling
    /// sequence, and reap it. Returns `e` for the caller to propagate.
    fn fail_interleaved_prefill(
        &mut self,
        handle: Option<PipelinedPrefillHandle>,
        seq_idx: usize,
        e: VegaError,
    ) -> VegaError {
        if let Some(h) = handle {
            let _ = self.backend.abort_pipelined_prefill(h);
        }
        let _ = self.backend.quiesce();
        self.scheduler.active_sequences_mut()[seq_idx]
            .emit_error(format!("interleaved prefill backend error: {e}"));
        let _ = self
            .scheduler
            .reap_finished_and_cancelled(&mut self.hicache);
        e
    }

    fn compact_labels(&self, plan: &PrefillBatchPlan) -> Vec<u32> {
        if self.cfg.scheduler.nemo_compact_labels && self.backend.supports_nano_decode_policy()
            && matches!(plan.slices.as_slice(), [s] if s.compute_final_logits)
        {
            let seq = &self.scheduler.active_sequences()[plan.seq_indices[0]];
            if seq.grammar.is_none() {
                return seq.sampling.compact_labels(self.backend.vocab_size());
            }
        }
        Vec::new()
    }

    fn run_prefill_plan(
        &mut self, plan: &mut PrefillBatchPlan, labels: &[u32],
    ) -> Result<Vec<PrefillStepOutput>> {
        let cfg = &self.cfg.scheduler;
        let eligible = cfg.nemo_yield_prefill && cfg.short_prefill_first && cfg.srpf_prefill_enabled
            && !cfg.mixed_batch_enabled && self.backend.supports_nano_decode_policy()
            && self.l3_vision_resume.is_none()
            && self.scheduler.active_len() == 1 && self.scheduler.free_slot_count() > 0
            && matches!(plan.slices.as_slice(), [s] if s.tokens.len() > 256 && s.image_spans.is_empty());
        let commands = eligible.then(|| self.commands.upgrade()).flatten();
        let l3_hints = if eligible && cfg.nemo_yield_l3_ready
            && self.hicache.l3_restores_inflight() > 0
            && !self.scheduler.has_active_images()
        {
            self.scheduler.short_l3_ready_hints(&self.hicache, cfg.nemo_yield_tokens)
        } else {
            Vec::new()
        };
        if commands.is_none() && l3_hints.is_empty() && labels.is_empty() {
            return self.backend.execute_prefill_batch(&plan.slices);
        }
        let slice = &plan.slices[0];
        // The extra mixed-load path is limited to already-submitted, one-token
        // text results. No other waiting work can prolong the preserved chunk.
        let vision_eligible = cfg.nemo_yield_l3_vision_mode > 0
            && self.cfg.pipeline.nemo_parallel_vision
            && l3_hints.len() == self.scheduler.waiting_len()
            && l3_hints.iter().all(|(seq, _)| seq.remaining_generation_budget() == 1);
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ReadyYield { None, Text, ActiveVision, QueuedVision }
        let arrival_gain = (eligible && cfg.nemo_yield_l3_arrival && cfg.nemo_yield_l3_ready
            && cfg.nemo_yield_cached && self.cfg.cache.async_l3_restore
            && self.scheduler.free_slot_count() > self.scheduler.restoring_len()
            && !self.scheduler.has_active_images())
            .then_some(self.cfg.cache.async_l3_min_gain_tokens);
        let checked = Cell::new(0);
        let arrival_triggered = Cell::new(false);
        let l3_triggered = Cell::new(ReadyYield::None);
        let waiting = |count| {
            if l3_hints.iter().any(|(seq, signal)| signal.is_ready() && !seq.is_cancelled()) {
                let images = self.image_work.load(std::sync::atomic::Ordering::Acquire);
                let narrow = cfg.nemo_yield_l3_vision_mode == 5;
                // Scope the opt-in to the measured one-token text workload. All
                // six active-encoder restores must already be verified, with
                // small suffixes and no more than four additional KV blocks each.
                let small_ready_batch = narrow && images > 0 && vision_eligible
                    && slice.start_pos == 0 && slice.tokens.len() == 2048
                    && l3_hints.iter().all(|(seq, signal)| {
                        signal.is_ready() && !seq.is_cancelled()
                            && seq.l3_restore.is_some_and(|wait| {
                                self.hicache.l3_short_ready_signal(wait.ticket, seq.prompt_len(), 8).is_some()
                                    && self.hicache.l3_restore_gain(wait.ticket).is_some_and(|gain| gain <= 4 * TOKENS_PER_BLOCK as usize)
                            })
                    });
                let active_allowed = vision_eligible && (!narrow || (small_ready_batch && l3_hints.len() == 6));
                let queued_allowed = vision_eligible && (!narrow || (images == 1 && small_ready_batch && matches!(l3_hints.len(), 1 | 6)));
                let kind = if images == 0 {
                    ReadyYield::Text
                } else if active_allowed && images == 1 && self.backend.nano_parallel_vision_active() {
                    if cfg.nemo_yield_l3_vision_mode != 4
                        || slice.checkpoint_lengths.contains(&(slice.start_pos + count))
                    {
                        ReadyYield::ActiveVision
                    } else {
                        ReadyYield::None
                    }
                } else if queued_allowed && cfg.nemo_yield_l3_vision_mode >= 2
                    && commands.as_ref().is_some_and(|queue| queue.only_queued_image_work(images)) {
                    ReadyYield::QueuedVision
                } else {
                    ReadyYield::None
                };
                if kind != ReadyYield::None {
                    l3_triggered.set(kind);
                    return true;
                }
            }
            commands.as_ref().is_some_and(|queue| {
                let idle_vision = || self.image_work.load(std::sync::atomic::Ordering::Acquire) == 0;
                match queue.short_waiting(
                    cfg.nemo_yield_tokens,
                    cfg.nemo_yield_cached.then_some(&self.hicache),
                    arrival_gain.filter(|_| idle_vision()),
                    &checked,
                ) {
                    Some(crate::engine::ShortArrival::Indexed) if idle_vision() => {
                        arrival_triggered.set(true);
                        true
                    }
                    Some(crate::engine::ShortArrival::Text) => true,
                    _ => false,
                }
            })
        };
        let (done, outputs) = self.backend.execute_prefill_until_position(slice, &waiting, labels)?;
        let mode = cfg.nemo_yield_l3_vision_mode;
        let join_pending = mode == 3 || (matches!(mode, 4 | 5) && l3_triggered.get() == ReadyYield::ActiveVision);
        drop(l3_hints);
        if done != slice.tokens.len() {
            let end = slice.start_pos + slice.tokens.len();
            self.shorten_prefill(plan, done)?;
            if arrival_triggered.get() {
                self.hicache.record_l3_arrival_prefill_yield();
            }
            if l3_triggered.get() != ReadyYield::None {
                self.hicache.record_l3_ready_prefill_yield();
            }
            let kind = l3_triggered.get();
            if kind == ReadyYield::QueuedVision || kind == ReadyYield::ActiveVision {
                self.hicache.record_l3_ready_vision_yield(kind == ReadyYield::QueuedVision);
            }
            if kind == ReadyYield::QueuedVision || (kind == ReadyYield::ActiveVision && join_pending) {
                self.l3_vision_resume = Some(L3VisionResume {
                    seq_id: self.scheduler.active_sequences()[plan.seq_indices[0]].seq_id,
                    end,
                    // Short responses and one text continuation typically need
                    // two steps. Bound recovery even under resource pressure.
                    steps_left: 4,
                    join_pending,
                });
            }
        }
        Ok(outputs)
    }

    fn shorten_prefill(&mut self, plan: &mut PrefillBatchPlan, done: usize) -> Result<()> {
        let [slice] = plan.slices.as_mut_slice() else {
            return Err(VegaError::Internal("expected a solo prefill".into()));
        };
        if done == 0 || done >= slice.tokens.len() {
            return Err(VegaError::Internal("invalid partial prefill length".into()));
        }
        let end = slice.start_pos + done;
        let seq = &mut self.scheduler.active_sequences_mut()[plan.seq_indices[0]];
        self.hicache.rollback_sequence_blocks(&mut seq.blocks, end)?;
        slice.page_table = seq.sync_page_table().to_vec();
        slice.tokens.truncate(done);
        slice.compute_final_logits = false;
        slice.checkpoint_lengths.retain(|&pos| pos <= end);
        slice.park_checkpoint = slice.park_checkpoint.filter(|cp| cp.prefix_len <= end);
        plan.total_tokens = done;
        Ok(())
    }

    fn execute_prefill_plan(&mut self, mut plan: PrefillBatchPlan) -> Result<bool> {
        self.publish_status_snapshot();
        let started = Instant::now();
        let labels = self.compact_labels(&plan);
        let outputs = match self.run_prefill_plan(&mut plan, &labels) {
            Ok(out) => out,
            Err(e) => {
                let _ = self.backend.quiesce();
                for &seq_idx in &plan.seq_indices {
                    self.scheduler.active_sequences_mut()[seq_idx]
                        .emit_error(format!("prefill backend error: {e}"));
                }
                self.scheduler
                    .reap_finished_and_cancelled(&mut self.hicache)?;
                return Err(e);
            }
        };

        let elapsed = started.elapsed();
        if let Err(e) = validate_prefill_outputs(&plan.slices, &outputs, self.backend.as_ref(), &labels) {
            let _ = self.backend.quiesce();
            for &seq_idx in &plan.seq_indices {
                self.scheduler.active_sequences_mut()[seq_idx].emit_error(e.to_string());
            }
            self.scheduler
                .reap_finished_and_cancelled(&mut self.hicache)?;
            return Err(e);
        }

        self.hicache.record_prefill(plan.slices.iter().map(|s| s.tokens.len()).sum(), elapsed);
        self.commit_prefill_outputs(&plan, outputs, &labels);
        Ok(true)
    }

    fn fail_mixed_participants(
        &mut self,
        decode_indices: &[usize],
        prefill_indices: &[usize],
        msg: &str,
    ) {
        let active = self.scheduler.active_sequences_mut();
        for &idx in decode_indices {
            active[idx].emit_error(msg.to_string());
        }
        for &idx in prefill_indices {
            active[idx].emit_error(msg.to_string());
        }
    }

    fn commit_prefill_outputs(
        &mut self,
        plan: &PrefillBatchPlan,
        outputs: Vec<PrefillStepOutput>,
        labels: &[u32],
    ) {
        // Advance ALL cursors first so backend state and sequence cursors stay 100% synchronized!
        for (&seq_idx, slice) in plan.seq_indices.iter().zip(plan.slices.iter()) {
            let seq = &mut self.scheduler.active_sequences_mut()[seq_idx];
            seq.prefill_cursor = slice.start_pos + slice.tokens.len();
            if let Some(activated) = seq.l3_activated_at.take() {
                self.hicache.record_l3_resumed_prefill(activated.elapsed());
            }
        }

        let vocab_size = self.backend.vocab_size();
        let mut deferred_request_end_cps: Vec<(usize, CheckpointKind)> = Vec::new();

        for (&seq_idx, out) in plan.seq_indices.iter().zip(outputs) {
            let mut emitted_lat: Option<(Option<f64>, Option<f64>)> = None;

            {
                let seq = &mut self.scheduler.active_sequences_mut()[seq_idx];

                // The last message boundary is where the next chat turn resumes: the prompt-end
                // checkpoint sits past the assistant header, which the next turn re-renders.
                let last_message_boundary = seq
                    .planned_checkpoints
                    .iter()
                    .filter(|p| p.kind == CheckpointKind::MessageBoundary)
                    .map(|p| p.prefix_len)
                    .max();
                // Insert captured interior checkpoints with exact `CheckpointKind` priority!
                for cp in out.checkpoints {
                    let priority = seq
                        .planned_checkpoints
                        .iter()
                        .find(|p| p.prefix_len == cp.prefix_len)
                        .map(|p| p.kind)
                        .unwrap_or(CheckpointKind::RequestEnd);
                    // Write through only `ForkPoint` / `RequestEnd` checkpoints and the last message
                    // boundary to L3 NVMe; earlier `MessageBoundary` and all `PeriodicGrid` checkpoints
                    // stay hot in L1/L2 RAM (flushed lazily on L2 eviction), avoiding 3-4x L3 churn
                    // on multi-turn agentic sessions while follow-up turns still resume after restart.
                    let persist_l3 =
                        matches!(priority, CheckpointKind::ForkPoint | CheckpointKind::RequestEnd)
                            || Some(cp.prefix_len) == last_message_boundary;
                    match self.hicache.insert_checkpoint_with_priority(
                        self.backend.as_ref(),
                        &seq.atoms[..cp.prefix_len],
                        &seq.blocks,
                        cp.gdn_state,
                        cp.tap_state,
                        priority,
                        persist_l3,
                    ) {
                        Ok(node) => {
                            // The backend copied this checkpoint's live slot state into the
                            // reserved idle slot: register it as an L1-parked boundary.
                            if let Some(dst) = cp.parked_slot {
                                match self.hicache.checkpoint_id_of(node) {
                                    Some(id) => {
                                        self.hicache.park_slot(
                                            dst,
                                            node,
                                            id,
                                            ParkKind::MessageBoundary,
                                        );
                                    }
                                    None => {
                                        self.hicache.invalidate_parked_slot(dst);
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            if let Some(dst) = cp.parked_slot {
                                self.hicache.invalidate_parked_slot(dst);
                            }
                            tracing::warn!(seq_id = %seq.seq_id, error = %e, "checkpoint insert skipped");
                        }
                    }
                }

                // Isolate per-sequence first-token grammar/sampling FIRST so clients receive TTFT
                // immediately before any 113 MiB `RequestEnd` GDN D2H checkpoint transfer!
                if let Some(final_logits) = out.final_logits {
                    // Release host vision embeddings now that prompt prefill is complete (keep `image_spans_meta` for decode M-RoPE).
                    seq.image_embeds.clear();
                    seq.image_embeds.shrink_to_fit();
                    let end_cp_kind = seq
                        .planned_checkpoints
                        .iter()
                        .find(|p| p.prefix_len == seq.prompt_len())
                        .map(|p| p.kind);

                    if seq.sampling.max_tokens == 0 {
                        seq.emit_finished(FinishReason::Length);
                        if let Some(kind) = end_cp_kind {
                            deferred_request_end_cps.push((seq_idx, kind));
                        }
                        continue;
                    }
                    let first_tok_res: Result<(bool, Option<LatencySample>)> = (|| {
                        let mask = match seq.grammar.as_mut() {
                            Some(g) => {
                                match g.status() {
                                    GrammarStatus::Error(msg) => {
                                        return Err(VegaError::Grammar(msg));
                                    }
                                    GrammarStatus::TerminalStop => {
                                        seq.emit_finished(FinishReason::GrammarStop);
                                        return Ok((true, None));
                                    }
                                    GrammarStatus::Active => {}
                                }
                                let mut m = g.compute_mask(vocab_size)?;
                                if !apply_eos_policy(
                                    &mut m,
                                    &seq.eos_token_ids,
                                    seq.sampling.ignore_eos,
                                ) {
                                    seq.emit_finished(FinishReason::GrammarStop);
                                    return Ok((true, None));
                                }
                                Some(m)
                            }
                            None => None,
                        };
                        let sampled = if labels.is_empty() {
                            seq.sampler.sample(
                                &final_logits, &seq.sampling, &seq.token_counts, mask.as_ref(),
                            )?
                        } else {
                            seq.sampler.sample_labels(&final_logits, labels)?
                        };
                        let (finished, lat) = commit_one_token(seq, sampled, false)?;
                        Ok((finished, Some(lat)))
                    })();
                    match first_tok_res {
                        Ok((finished, maybe_lat)) => {
                            if let Some(lat) = maybe_lat {
                                self.total_tokens_generated += 1;
                                emitted_lat = Some(lat);
                            }
                            if !finished {
                                seq.phase = SequencePhase::Decoding;
                            }
                            if let Some(kind) = end_cp_kind {
                                deferred_request_end_cps.push((seq_idx, kind));
                            }
                        }
                        Err(e) => {
                            seq.emit_error(e.to_string());
                        }
                    }
                }
            }

            if let Some(lat) = emitted_lat {
                self.record_latency(lat);
            }
        }

        // Capture deferred `RequestEnd` checkpoints AFTER emitting Token 1 (slot state on both GPUs
        // is still at exact `pos == seq.prompt_len()`, bitwise identical and zero-race!).
        for (seq_idx, kind) in deferred_request_end_cps {
            let seq = &self.scheduler.active_sequences()[seq_idx];
            if self.hicache.has_exact_checkpoint(&seq.atoms) {
                continue;
            }
            let Some(slot) = seq.slot_id else {
                continue;
            };
            let gdn = match self.backend.snapshot_slot_gdn(slot) {
                Ok(g) => g,
                Err(e) => {
                    tracing::warn!(seq_id = %seq.seq_id, error = %e, "deferred RequestEnd GDN snapshot skipped");
                    continue;
                }
            };
            let taps = match self.backend.snapshot_slot_taps(slot) {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!(seq_id = %seq.seq_id, error = %e, "deferred RequestEnd tap snapshot skipped");
                    continue;
                }
            };
            if let Err(e) = self.hicache.insert_checkpoint_with_priority(
                self.backend.as_ref(),
                &seq.atoms,
                &seq.blocks,
                gdn,
                taps,
                kind,
                true,
            ) {
                tracing::warn!(seq_id = %seq.seq_id, error = %e, "deferred RequestEnd checkpoint insert skipped");
            }
        }
    }

    /// Drive steps synchronously until all queued and active sequences finish.
    ///
    /// Returns an explicit error if work still remains after `max_steps` (never silently masks a stall!).
    pub fn run_until_idle(&mut self, max_steps: usize) -> Result<usize> {
        const L3_READ_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);
        let mut steps = 0usize;
        let mut l3_wait_started: Option<Instant> = None;
        while self.has_work() && steps < max_steps {
            self.step()?;
            // Waiting on a background L3 read is not a step: sleep until it lands.
            if self.idle_waiting_on_l3() {
                let started = *l3_wait_started.get_or_insert_with(Instant::now);
                if started.elapsed() > L3_READ_WAIT_LIMIT {
                    return Err(VegaError::Internal(
                        "run_until_idle: background L3 restore read did not finish within 60 s".into(),
                    ));
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
                continue;
            }
            l3_wait_started = None;
            steps += 1;
        }
        if self.has_work() {
            return Err(VegaError::Internal(format!(
                "run_until_idle exceeded max_steps={max_steps} with {} active and {} waiting sequences still unfinished",
                self.scheduler.active_len(),
                self.scheduler.waiting_len(),
            )));
        }
        Ok(steps)
    }

    pub fn status(&self) -> ExecutorStatus {
        let now = Instant::now();
        let (decode, prefill) = (
            self.decode_clock.since.is_some(),
            self.prefill_clock.since.is_some(),
        );
        ExecutorStatus {
            model_id: self.cfg.model.model_id.clone(),
            active_sequences: self.scheduler.active_len(),
            waiting_sequences: self.scheduler.waiting_len(),
            max_active_slots: self.scheduler.max_active_slots(),
            total_steps: self.total_steps,
            total_requests_submitted: self.total_requests_submitted,
            total_tokens_generated: self.total_tokens_generated,
            decode_busy_secs: self.decode_clock.secs_at(now),
            prefill_busy_secs: self.prefill_clock.secs_at(now),
            busy_running: (decode || prefill).then_some(RunningBusyClocks {
                as_of: now,
                decode,
                prefill,
            }),
            effective_mixed_budget: self.effective_mixed_budget,
            ttft_histogram: self.ttft_histogram.clone(),
            itl_histogram: self.itl_histogram.clone(),
            dpm_level: self.dpm.current_level(),
            interleaved_decode_steps: self.interleaved_decode_steps,
            interleaved_decode_tokens: self.interleaved_decode_tokens,
            interleaved_prefill_chunks: self.interleaved_prefill_chunks,
            interleaved_prefill_tokens: self.interleaved_prefill_tokens,
            interleaved_lane_secs: self.interleaved_lane_secs,
            vision: self.vision.status(self.backend.as_ref()),
            spec: {
                let mut spec = self.spec.stats();
                if let Some(stage) = self.backend.decode_stage_timings() {
                    spec.telemetry.stage = stage;
                }
                spec.draft_calibration = self.backend.draft_calibration();
                spec
            },
            cache: self.hicache.stats(),
            backend: self.backend.stats(),
        }
    }

    /// Strict end-to-end invariant check across `HiCache` (L1 + L2) + active `LpmScheduler` sequences.
    pub fn audit_invariants(&self) -> Result<()> {
        let active_blocks = self.scheduler.active_block_slices();
        self.hicache.audit_invariants(&active_blocks)
    }
}

/// Strictly validate EVERY prefill output BEFORE advancing cursors or persisting checkpoints:
/// - exact output count & `seq_id` order,
/// - exact `final_logits.is_some() == slice.compute_final_logits` (rejects unexpected logits on incomplete chunk!),
/// - exact dense or requested compact width and finiteness of returned logits,
/// - exact requested `checkpoint.prefix_len` subset (no out-of-range / duplicate offsets that could poison or panic!),
/// - exact GDN and tap snapshot byte sizes.
fn validate_prefill_outputs(
    slices: &[vegart_hip::SeqExecutionSlice],
    outputs: &[PrefillStepOutput],
    backend: &dyn StageBackend,
    labels: &[u32],
) -> Result<()> {
    if outputs.len() != slices.len() {
        return Err(VegaError::Internal(format!(
            "prefill output count {} != slice count {}",
            outputs.len(),
            slices.len()
        )));
    }
    let width = if labels.is_empty() { backend.vocab_size() } else { labels.len() };
    let gdn_bytes = backend.gdn_snapshot_bytes();
    let tap_bytes = backend.tap_snapshot_bytes();

    for (s, o) in slices.iter().zip(outputs.iter()) {
        if o.seq_id != s.seq_id {
            return Err(VegaError::Internal(format!(
                "prefill output seq_id mismatch: got {}, expected {}",
                o.seq_id, s.seq_id
            )));
        }
        if o.final_logits.is_some() != s.compute_final_logits {
            return Err(VegaError::Internal(format!(
                "prefill output final_logits presence ({}) != requested ({}) for {}",
                o.final_logits.is_some(),
                s.compute_final_logits,
                s.seq_id
            )));
        }
        if let Some(logits) = &o.final_logits {
            if logits.len() != width {
                return Err(VegaError::Internal(format!(
                    "prefill output logit width {} != expected {width} for {}",
                    logits.len(),
                    s.seq_id
                )));
            }
            if logits.iter().any(|v| !v.is_finite()) {
                return Err(VegaError::Internal(format!(
                    "prefill output non-finite logit for {}",
                    s.seq_id
                )));
            }
        }
        let max_valid_end = s.start_pos + s.tokens.len();
        let mut seen_cp = HashSet::with_capacity(o.checkpoints.len());
        for cp in &o.checkpoints {
            if cp.prefix_len <= s.start_pos
                || cp.prefix_len > max_valid_end
                || !s.checkpoint_lengths.contains(&cp.prefix_len)
            {
                return Err(VegaError::Internal(format!(
                    "prefill output unexpected checkpoint offset {} for {} (requested {:?})",
                    cp.prefix_len, s.seq_id, s.checkpoint_lengths
                )));
            }
            if !seen_cp.insert(cp.prefix_len) {
                return Err(VegaError::Internal(format!(
                    "prefill output duplicate checkpoint offset {} for {}",
                    cp.prefix_len, s.seq_id
                )));
            }
            if cp.gdn_state.len() != gdn_bytes {
                return Err(VegaError::Internal(format!(
                    "prefill checkpoint GDN len {} != expected {gdn_bytes} for {}",
                    cp.gdn_state.len(),
                    s.seq_id
                )));
            }
            if !cp.tap_state.is_empty() && cp.tap_state.len() != tap_bytes {
                return Err(VegaError::Internal(format!(
                    "prefill checkpoint tap len {} != expected {tap_bytes} for {}",
                    cp.tap_state.len(),
                    s.seq_id
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use tokio::sync::mpsc;
    use vegart_core::sampling::SamplingParams;
    use vegart_core::{ReqId, TokenId};
    use vegart_hip::{MockBackendConfig, MockStageBackend};

    use super::*;

    #[test]
    fn busy_clock_counts_only_while_running() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let mut c = BusyClock::default();
        c.set(false, at(500));
        c.set(true, at(1_000));
        // Readable while the interval is still open.
        assert!((c.secs_at(at(1_250)) - 0.25).abs() < 1e-9);
        c.set(true, at(1_500));
        c.set(false, at(3_000));
        assert!((c.secs_at(at(60_000)) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn interrupted_prefill_releases_suffix_and_resumes_at_exact_cursor() {
        let backend = Arc::new(MockStageBackend::new(MockBackendConfig::default()).unwrap());
        let mut exec = StageExecutor::new(RuntimeConfig::mock_test_profile(), backend.clone()).unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: (0..481).map(|i| TokenId::new(i % 64)).collect(),
            image_spans: vec![], image_embeds: vec![], message_boundaries: vec![],
            sampling: SamplingParams::greedy(4), eos_token_ids: vec![], grammar: None,
            has_images: false, starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)), event_tx: tx,
        }).unwrap();
        exec.scheduler.admit_waiting(backend.as_ref(), &mut exec.hicache).unwrap();
        let PrefillPlanning::Planned(mut plan) = exec.plan_prefill(512).unwrap() else { panic!() };
        assert_eq!(plan.total_tokens, 481);
        assert!(exec.shorten_prefill(&mut plan, 0).is_err());
        assert!(exec.shorten_prefill(&mut plan, 482).is_err());
        plan.slices[0].checkpoint_lengths = vec![128, 320];
        plan.slices[0].park_checkpoint = Some(CheckpointParkTarget {
            prefix_len: 320, slot: SlotId::new(7),
        });
        exec.shorten_prefill(&mut plan, 173).unwrap();
        assert_eq!(plan.total_tokens, 173);
        assert_eq!(plan.slices[0].checkpoint_lengths, [128]);
        assert!(plan.slices[0].park_checkpoint.is_none());
        assert!(!plan.slices[0].compute_final_logits);
        assert_eq!(plan.slices[0].page_table.len(), 3 * 16);
        exec.execute_prefill_plan(plan).unwrap();
        assert_eq!(exec.scheduler.active_sequences()[0].prefill_cursor, 173);
        let seq_id = exec.scheduler.active_sequences()[0].seq_id;
        exec.l3_vision_resume = Some(L3VisionResume { seq_id, end: 320, steps_left: 4, join_pending: false });
        assert!(exec.defer_commands_for_l3_vision());
        assert!(exec.step().unwrap());
        assert_eq!(exec.scheduler.active_sequences()[0].prefill_cursor, 320);
        assert!(!exec.defer_commands_for_l3_vision());
        assert!(exec.l3_vision_resume.is_none());
        exec.l3_vision_resume = Some(L3VisionResume { seq_id, end: 481, steps_left: 0, join_pending: false });
        assert!(!exec.defer_commands_for_l3_vision());
        exec.l3_vision_resume = None;
        let PrefillPlanning::Planned(rest) = exec.plan_prefill(512).unwrap() else { panic!() };
        assert_eq!(rest.slices[0].start_pos, 320);
        assert_eq!(rest.total_tokens, 161);
        assert!(rest.slices[0].compute_final_logits);
        exec.execute_prefill_plan(rest).unwrap();
        assert_eq!(exec.scheduler.active_sequences()[0].prefill_cursor, 481);
    }

    #[test]
    fn busy_clocks_follow_pending_work_and_stop_when_idle() {
        let backend = Arc::new(
            MockStageBackend::new(MockBackendConfig {
                vocab_size: 128,
                max_slots: 8,
                l1_block_capacity: 256,
                draft_mismatch_period: 0,
                probes: vec![],
            })
            .unwrap(),
        );
        let mut exec = StageExecutor::new(RuntimeConfig::mock_test_profile(), backend).unwrap();
        assert!(exec.status().busy_running.is_none());

        let (tx, _rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: (1..=40).map(TokenId::new).collect(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams {
                max_tokens: 64,
                temperature: 0.0,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        // Queued but not yet worked on.
        assert!(exec.status().busy_running.is_none());

        exec.step().unwrap();
        let st = exec.status();
        let run = st.busy_running.expect("prefill pending");
        assert!(run.prefill && !run.decode);
        // A reader holding this snapshot two seconds later extends only the running clock.
        let mut later = st.clone();
        later.extend_busy_clocks(run.as_of + Duration::from_secs(2));
        assert!((later.prefill_busy_secs - st.prefill_busy_secs - 2.0).abs() < 1e-9);
        assert_eq!(later.decode_busy_secs, st.decode_busy_secs);

        exec.step().unwrap();
        let run = exec.status().busy_running.expect("decode pending");
        assert!(run.decode && !run.prefill);

        exec.run_until_idle(2000).unwrap();
        let st = exec.status();
        assert!(st.busy_running.is_none());
        assert!(st.prefill_busy_secs > 0.0 && st.decode_busy_secs > 0.0);
        // Idle time adds nothing.
        let mut later = st.clone();
        later.extend_busy_clocks(Instant::now() + Duration::from_secs(3600));
        assert_eq!(
            (later.decode_busy_secs, later.prefill_busy_secs),
            (st.decode_busy_secs, st.prefill_busy_secs)
        );
    }
}
