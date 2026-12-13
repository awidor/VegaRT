//! Step-able `PP=2` pipelined prefill lane (`StageBackend::{begin, launch_*, finish,
//! abort}_pipelined_prefill`), used for gap filling beside active decoders and, since M14, for
//! every idle text-only pipelined prefill slice too.
//!
//! The micro-chunks of ONE prefill slice are launched one stage at a time, in the order
//! `S0[0], S0[1], S1[0], S0[2], S1[1], ...`, so the runtime can queue split-stage decode turns
//! between them: `GPU 0: S0[k] -> decode S0 -> S0[k+1]` and `GPU 1: S1[k-1] -> decode S1 -> S1[k]`.
//! `S0[k+1]` is queued before `S1[k]` is launched (Stage 0 runs up to one unlaunched Stage 1
//! ahead), so GPU 0 computes `S0[k+1]` while GPU 1 computes `S1[k]`, and GPU 0 never waits for the
//! host to submit Stage 1 or for `S1[k-1]` to finish. Two link / metadata / PLE / checkpoint banks
//! (`k & 1`) are enough: `S0[k+1]` reuses chunk `k-1`'s bank, whose `S1[k-1]` was launched (its H2D
//! queued first on GPU 1) and whose Stage 0 checkpoint half was collected before `S0[k+1]` can be.
//!
//! Invariants:
//! - The micro-chunk cuts come from [`plan_slice_micro_chunks`] with the SAME policy as the legacy
//!   idle path (`PipeChunkPolicy::production` + `PipeTuning`), so prefill numerics do not depend on
//!   whether decoders are active or which path runs the slice.
//! - Every host buffer the lane streams through (link hidden/taps/mailbox, step metadata, PLE rows,
//!   checkpoint halves, Stage 1 mailbox) is private to the lane and reused only after its own
//!   completion event, so decode turns queued in between never alias lane pinned memory.
//! - Shared device buffers (`meta_slab`, `hidden_io`, `ple_staging`, `stage0_tap_in`, `tap_out`,
//!   `logits_out`) are only touched on the owning stage's compute stream, so lane and decode work
//!   are ordered by the stream. Lane metadata is re-uploaded in full for every micro-chunk.
//! - A checkpoint's Stage 0 half is copied D2H on GPU 0's compute stream right behind `S0[k]` (so
//!   before `S0[k+1]` or any later Stage 0 work), its Stage 1 half on GPU 1's compute stream right
//!   behind `S1[k]`, into lane-private pinned banks the host assembles after their events; the
//!   bytes are exactly those of the synchronous legacy capture. Park D2D copies follow the
//!   snapshot copies on the same streams.
//! - The slot's PLE n-gram window (`slot_prev_tokens`) is committed only by
//!   `finish_pipelined_prefill`; an aborted lane leaves the slot to be reset or restored.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::{
    CpStageLayout, CpTarget, DFLASH2_RING_SLOTS, DecodeTelemetry, HipStageBackend, HipState, PF_EVENT_BANKS,
    PLE_HIST_BYTES, PLE_TOKEN_BYTES, PipeCpHalf, StageRuntime, StepMetaFields, build_stage0_cp_half,
    build_stage1_cp_full, park_stage_slot_d2d, queue_cp_stage_d2h, upload_slice_async,
    upload_step_meta_via,
};
use crate::backend::{
    DecodeSeqOutput, LaneTimeline, LaneWork, PipelinedPrefillHandle, PrefillCheckpointCapture, PrefillSliceTiming,
    PrefillStepOutput, SeqExecutionSlice,
};
use crate::ffi::{
    VEGA_BATCH_PREFILL, VEGA_MEMCPY_D2H, VEGA_MEMCPY_H2D, VEGA_STEP_FLAG_BATCH_INVARIANT,
    VEGA_STEP_FLAG_CAUSAL_IDX_POOLED, VEGART_FFI_ABI_VERSION, VegaDFlash2Context, VegaStageContext,
    VegaStageStepParams, check_status, vegart_dflash2_context_update, vegart_memcpy_async,
    vegart_set_device, vegart_stage0_forward, vegart_stage1_forward,
};
use crate::mem::PinnedBuf;
use crate::pipe_plan::{
    PIPELINED_PREFILL_MIN_TOKENS, PipeChunkPolicy, PipeTuning, plan_slice_micro_chunks,
};
use crate::stream::HipEvent;
use vegart_core::{Result, SlotId, StageId, VegaError};

/// HC residual streams carried per token across the stage link.
const LINK_HIDDEN_STREAMS: usize = 4;
/// DFlash2 tap rows carried per token across the stage link.
const LINK_TAP_ROWS: usize = 2;
/// Longest micro-chunk the production policy cuts (`PipeChunkPolicy::default_mb`), used to size
/// the lane buffers at startup so the first prefill does not pay their pinned allocation.
const LANE_PREALLOC_MAX_CHUNK: usize = 1024;

/// `VEGART_PREFILL_IDLE_LANE=0` runs idle pipelined prefill slices on the legacy loop
/// (`run_pipelined_prefill_slice`), which waits for `S1[k-1]` and launches `S1[k]` before
/// `S0[k+1]`. Same chunk cuts and bitwise-identical outputs; kept for A/B measurements.
pub(super) fn idle_prefill_lane_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("VEGART_PREFILL_IDLE_LANE").is_ok_and(|v| v.trim() == "0")
    })
}

/// Host wall time and summed GPU micro-chunk times of an idle lane (prefill telemetry).
struct IdleLaneTiming {
    started: Instant,
    slice: PrefillSliceTiming,
    timeline: LaneTimeline,
    /// Every micro-chunk's Stage 0 / Stage 1 time and gap was read back.
    complete: bool,
}

impl IdleLaneTiming {
    fn elapsed_ms(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1e3
    }

    fn span(&mut self, work: LaneWork, start: f64) {
        self.timeline.spans.push((work, start, self.elapsed_ms()));
    }
}

/// Host bookkeeping of the in-flight step-able pipelined prefill.
pub(super) struct HipPrefillLane {
    id: u64,
    slice: SeqExecutionSlice,
    ranges: Vec<(usize, usize)>,
    /// Absolute checkpoint prefix length ending each micro-chunk, if any.
    cp_at: Vec<Option<usize>>,
    tokens: Vec<u32>,
    page_table: Vec<u32>,
    mc_prev_start: Vec<[i32; 2]>,
    mc_prev_end: Vec<[i32; 2]>,
    final_prev: [i32; 2],
    has_ple: bool,
    send_taps: bool,
    df2_keep_from: usize,
    /// PLE rows pre-gathered into `ple[chunk & 1]`: `(chunk, bytes)`.
    ple_ready: Option<(usize, usize)>,
    /// Micro-chunk whose Stage 0 checkpoint half is queued into `cp0[chunk & 1]`, per bank.
    s0_cp_queued: [Option<usize>; 2],
    /// Micro-chunk whose Stage 1 checkpoint half is queued into `cp1`.
    s1_cp_queued: Option<usize>,
    /// May issue the next GPU 1 forward before assembling the previous host checkpoint.
    overlap_cp: bool,
    /// Stage 0 halves awaiting their Stage 1 halves, FIFO by micro-chunk.
    pending_cp: VecDeque<(usize, PipeCpHalf)>,
    checkpoints: Vec<PrefillCheckpointCapture>,
    /// Last launched Stage 1 micro-chunk whose mailbox is still unchecked: `(chunk, len)`.
    s1_unchecked: Option<(usize, usize)>,
    /// Idle lanes with prefill telemetry enabled: GPU micro-chunk times next to host wall time.
    timing: Option<IdleLaneTiming>,
}

impl HipPrefillLane {
    pub(super) fn slice(&self) -> &SeqExecutionSlice {
        &self.slice
    }

    pub(super) fn slot(&self) -> SlotId {
        self.slice.slot_id
    }

    fn chunk_needs_taps(&self, k: usize) -> bool {
        self.send_taps && self.ranges[k].1 > self.df2_keep_from
    }

    /// `(hidden_bytes, tap_bytes)` carried across the stage link for micro-chunk `k`.
    fn link_bytes(&self, k: usize, n_embd: usize) -> (usize, usize) {
        let (lo, hi) = self.ranges[k];
        let len = hi - lo;
        let f = std::mem::size_of::<f32>();
        let taps = if self.chunk_needs_taps(k) {
            len * LINK_TAP_ROWS * n_embd * f
        } else {
            0
        };
        (len * LINK_HIDDEN_STREAMS * n_embd * f, taps)
    }

    /// Idle slot the checkpoint of absolute length `cp_len` is parked into, if any.
    fn park_at(&self, cp_len: usize) -> Option<SlotId> {
        self.slice
            .park_checkpoint
            .filter(|t| t.prefix_len == cp_len)
            .map(|t| t.slot)
    }
}

/// Sizes of the lane-private pinned buffers.
#[derive(Clone, Copy, Debug)]
pub(super) struct LaneBufSizes {
    link: usize,
    ple: usize,
    meta: [usize; 2],
    vocab: usize,
    /// One stage's checkpoint half (`CpStageLayout::total_bytes`), Stage 0 / Stage 1.
    cp: [usize; 2],
}

impl LaneBufSizes {
    pub(super) fn new(st: &HipState, max_chunk: usize, vocab: usize) -> Self {
        let n_embd = st.stage0.ctx.n_embd as usize;
        Self {
            link: max_chunk * (LINK_HIDDEN_STREAMS + LINK_TAP_ROWS) * n_embd * 4 + 64,
            ple: max_chunk * PLE_TOKEN_BYTES,
            meta: [
                st.stage0.step_bufs.meta_layout.total_bytes,
                st.stage1.step_bufs.meta_layout.total_bytes,
            ],
            vocab,
            cp: [
                CpStageLayout::of(&st.stage0, StageId::Stage0).total_bytes(),
                CpStageLayout::of(&st.stage1, StageId::Stage1).total_bytes(),
            ],
        }
    }
}

/// Lane-private pinned host buffers and their completion events (allocated at startup and
/// regrown only when a longer micro-chunk needs it).
pub(super) struct PrefillLaneBuffers {
    /// Stage link payload (hidden + taps + Stage 0 mailbox) of micro-chunk `k` in `link[k & 1]`.
    pub(super) link: [PinnedBuf<u8>; 2],
    /// Stage 0: D2H of `link[i]` complete (also implies `S0` of that chunk completed).
    pub(super) link_d2h_done: [HipEvent; 2],
    /// Stage 1: H2D out of `link[i]` complete (`link[i]` reusable).
    pub(super) link_h2d_done: [HipEvent; 2],
    pub(super) link_h2d_pending: [bool; 2],
    /// Step metadata mirrors: `meta[stage][k & 1]`.
    pub(super) meta: [[PinnedBuf<u8>; 2]; 2],
    pub(super) meta_done: [[HipEvent; 2]; 2],
    pub(super) meta_pending: [[bool; 2]; 2],
    /// PLE rows of micro-chunk `k` in `ple[k & 1]`.
    pub(super) ple: [PinnedBuf<u8>; 2],
    pub(super) ple_done: [HipEvent; 2],
    pub(super) ple_pending: [bool; 2],
    /// Stage 0 checkpoint half of micro-chunk `k` in `cp0[k & 1]` (D2H behind `S0[k]`).
    pub(super) cp0: [PinnedBuf<u8>; 2],
    pub(super) cp0_done: [HipEvent; 2],
    pub(super) cp0_pending: [bool; 2],
    /// Stage 1 checkpoint half of the last checkpoint micro-chunk (D2H behind its `S1`).
    pub(super) cp1: PinnedBuf<u8>,
    pub(super) cp1_done: HipEvent,
    pub(super) cp1_pending: bool,
    /// Stage 1 mailbox of micro-chunk `k` at byte offset `(k & 1) * 4`.
    pub(super) mbox1: PinnedBuf<u8>,
    pub(super) mbox1_done: [HipEvent; 2],
    /// Final-row logits, copied right behind the last `S1` (read after `mbox1_done`).
    pub(super) logits: PinnedBuf<f32>,
}

impl PrefillLaneBuffers {
    pub(super) fn alloc(sz: LaneBufSizes) -> Result<Self> {
        let ev = |stage| HipEvent::new(stage);
        let pin = |n: usize| PinnedBuf::<u8>::alloc_zeroed(n.max(1));
        Ok(Self {
            link: [pin(sz.link)?, pin(sz.link)?],
            link_d2h_done: [ev(StageId::Stage0)?, ev(StageId::Stage0)?],
            link_h2d_done: [ev(StageId::Stage1)?, ev(StageId::Stage1)?],
            link_h2d_pending: [false; 2],
            meta: [
                [pin(sz.meta[0])?, pin(sz.meta[0])?],
                [pin(sz.meta[1])?, pin(sz.meta[1])?],
            ],
            meta_done: [
                [ev(StageId::Stage0)?, ev(StageId::Stage0)?],
                [ev(StageId::Stage1)?, ev(StageId::Stage1)?],
            ],
            meta_pending: [[false; 2]; 2],
            ple: [pin(sz.ple)?, pin(sz.ple)?],
            ple_done: [ev(StageId::Stage0)?, ev(StageId::Stage0)?],
            ple_pending: [false; 2],
            cp0: [pin(sz.cp[0])?, pin(sz.cp[0])?],
            cp0_done: [ev(StageId::Stage0)?, ev(StageId::Stage0)?],
            cp0_pending: [false; 2],
            cp1: pin(sz.cp[1])?,
            cp1_done: ev(StageId::Stage1)?,
            cp1_pending: false,
            mbox1: pin(8)?,
            mbox1_done: [ev(StageId::Stage1)?, ev(StageId::Stage1)?],
            logits: PinnedBuf::alloc_zeroed(sz.vocab.max(1))?,
        })
    }

    pub(super) fn fits(&self, sz: LaneBufSizes) -> bool {
        self.link[0].len() >= sz.link
            && self.ple[0].len() >= sz.ple
            && self.meta[0][0].len() >= sz.meta[0]
            && self.meta[1][0].len() >= sz.meta[1]
            && self.cp0[0].len() >= sz.cp[0]
            && self.cp1.len() >= sz.cp[1]
            && self.logits.len() >= sz.vocab
    }

    /// Wait for every outstanding copy out of / into lane pinned memory.
    pub(super) fn drain(&mut self) -> Result<()> {
        for i in 0..2 {
            wait_if(&mut self.link_h2d_pending[i], &self.link_h2d_done[i])?;
            wait_if(&mut self.ple_pending[i], &self.ple_done[i])?;
            wait_if(&mut self.cp0_pending[i], &self.cp0_done[i])?;
            for s in 0..2 {
                wait_if(&mut self.meta_pending[s][i], &self.meta_done[s][i])?;
            }
        }
        wait_if(&mut self.cp1_pending, &self.cp1_done)
    }
}

pub(super) fn wait_if(pending: &mut bool, ev: &HipEvent) -> Result<()> {
    if *pending {
        ev.sync()?;
        *pending = false;
    }
    Ok(())
}

impl HipStageBackend {
    /// Single text-only slices long enough for the pipelined micro-chunk path.
    pub(super) fn lane_eligible(slice: &SeqExecutionSlice) -> bool {
        slice.tokens.len() >= PIPELINED_PREFILL_MIN_TOKENS
            && slice.image_spans.is_empty()
            && slice.image_embeds.is_empty()
    }

    /// Error if `slot` belongs to the in-flight pipelined prefill (its state is mid-update).
    pub(super) fn reject_lane_slot(st: &HipState, slot: SlotId, op: &str) -> Result<()> {
        if st.prefill_lane.as_ref().is_some_and(|l| l.slot() == slot) {
            return Err(VegaError::Internal(format!(
                "{op}({slot}) called on the slot of an in-flight pipelined prefill"
            )));
        }
        Ok(())
    }

    /// Error unless no step-able pipelined prefill is in flight (monolithic sweeps would race it).
    pub(super) fn ensure_no_prefill_lane(&self, op: &str) -> Result<()> {
        let st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        if st.prefill_lane.is_some() {
            return Err(VegaError::Internal(format!(
                "{op} called while a pipelined prefill lane is in flight"
            )));
        }
        Ok(())
    }

    /// Allocate the lane buffers for the production micro-chunk size at startup.
    pub(super) fn lane_prealloc(st: &mut HipState, max_batch_tokens: usize, vocab: usize) -> Result<()> {
        let sz = LaneBufSizes::new(st, max_batch_tokens.min(LANE_PREALLOC_MAX_CHUNK), vocab);
        st.lane_bufs = Some(PrefillLaneBuffers::alloc(sz)?);
        Ok(())
    }

    /// Run one idle pipelined prefill slice through the lane: `S0[0]`, then `S0[k + 1]` before
    /// `S1[k]` for every micro-chunk, then finish. Returns `None` (nothing launched) when a
    /// decode batch or another lane is still in flight, so the caller runs the legacy loop.
    pub(super) fn lane_run_idle_slice(
        &self,
        p: &SeqExecutionSlice,
    ) -> Result<Option<(Vec<DecodeSeqOutput>, Vec<PrefillStepOutput>)>> {
        {
            let st = self
                .state
                .lock()
                .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
            let busy = st.prefill_lane.is_some()
                || st.bank_stage0_in_flight.iter().any(Option::is_some)
                || st.bank_stage1_in_flight.iter().any(Option::is_some);
            if busy {
                return Ok(None);
            }
        }
        let mut handle = self.lane_begin_mode(p, true)?;
        let launched = (|| -> Result<()> {
            self.lane_launch_stage0(&mut handle)?;
            while !handle.all_launched() {
                if handle.can_launch_stage0() {
                    self.lane_launch_stage0(&mut handle)?;
                }
                self.lane_launch_stage1(&mut handle)?;
            }
            Ok(())
        })();
        if let Err(e) = launched {
            let _ = self.lane_abort(handle);
            return Err(e);
        }
        let out = self.lane_finish(handle)?;
        Ok(Some((Vec::new(), vec![out])))
    }

    pub(super) fn lane_begin(&self, p: &SeqExecutionSlice) -> Result<PipelinedPrefillHandle> {
        self.lane_begin_mode(p, false)
    }

    /// Begin a lane; `idle` lanes (no decode turns in between) also record prefill telemetry.
    fn lane_begin_mode(&self, p: &SeqExecutionSlice, idle: bool) -> Result<PipelinedPrefillHandle> {
        let started = Instant::now();
        if !Self::lane_eligible(p) {
            return Err(VegaError::InvalidRequest(format!(
                "slice of {} tokens for {} is not eligible for pipelined prefill",
                p.tokens.len(),
                p.seq_id
            )));
        }
        let total = p.tokens.len();
        let tuning = PipeTuning::from_env();
        let policy = tuning.apply(
            PipeChunkPolicy::production(total, self.max_batch_tokens),
            self.max_batch_tokens,
        );
        let plan = plan_slice_micro_chunks(p.start_pos, total, &p.checkpoint_lengths, policy)
            .map_err(VegaError::InvalidLayout)?;
        let max_len = plan
            .ranges
            .iter()
            .map(|&(lo, hi)| hi - lo)
            .max()
            .unwrap_or(0);
        if max_len == 0 || max_len > self.max_batch_tokens {
            return Err(VegaError::InvalidLayout(format!(
                "pipelined micro-chunk of {max_len} tokens outside 1..={}",
                self.max_batch_tokens
            )));
        }
        self.validate_writable_blocks_disjoint(&[], std::slice::from_ref(p))?;

        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        if st.prefill_lane.is_some() {
            return Err(VegaError::Internal(
                "begin_pipelined_prefill: a lane is already in flight".into(),
            ));
        }
        if st.bank_stage0_in_flight.iter().any(Option::is_some)
            || st.bank_stage1_in_flight.iter().any(Option::is_some)
        {
            return Err(VegaError::Internal(
                "begin_pipelined_prefill: a decode batch is still in flight".into(),
            ));
        }
        self.validate_park_target(st, p)?;
        Self::flush_pending_stage0_rollbacks(st, true)?;
        Self::flush_pending_stage1_rollbacks(st, true)?;
        // Drain any prior async Stage 1 DFlash2 context update before the lane touches Stage 1.
        st.stage1.compute_stream.sync()?;

        let s_idx = usize::from(p.slot_id.as_u16());
        let tokens: Vec<u32> = p.tokens.iter().map(|t| t.as_u32()).collect();
        let mut prev = if p.start_pos == 0 {
            [-1, -1]
        } else {
            st.slot_prev_tokens[s_idx]
        };
        let mut mc_prev_start = Vec::with_capacity(plan.ranges.len());
        let mut mc_prev_end = Vec::with_capacity(plan.ranges.len());
        for &(lo, hi) in &plan.ranges {
            mc_prev_start.push(prev);
            for &t in &tokens[lo..hi] {
                prev = [prev[1], t as i32];
            }
            mc_prev_end.push(prev);
        }
        st.pending_verify[s_idx] = None;

        let sz = LaneBufSizes::new(st, max_len, self.vocab_size);
        if !st.lane_bufs.as_ref().is_some_and(|b| b.fits(sz)) {
            if let Some(mut old) = st.lane_bufs.take() {
                old.drain()?;
            }
            st.lane_bufs = Some(PrefillLaneBuffers::alloc(sz)?);
        }

        let id = st.next_pipe_batch_id;
        st.next_pipe_batch_id += 1;
        let timing = (idle && st.decode_telemetry.is_some()).then(|| IdleLaneTiming {
            started,
            slice: PrefillSliceTiming {
                tokens: total,
                chunks: plan.ranges.len(),
                ..PrefillSliceTiming::default()
            },
            timeline: LaneTimeline {
                spans: Vec::with_capacity(plan.ranges.len() + 2 * p.checkpoint_lengths.len()),
                ..LaneTimeline::default()
            },
            complete: true,
        });
        let mut lane = HipPrefillLane {
            id,
            slice: p.clone(),
            ranges: plan.ranges.clone(),
            cp_at: plan.checkpoint_at,
            tokens,
            page_table: p.page_table.iter().map(|pg| pg.as_u32()).collect(),
            mc_prev_start,
            mc_prev_end,
            final_prev: prev,
            has_ple: st.ple_reader.is_some() && st.stage0.step_bufs.ple_staging.is_some(),
            send_taps: st.dflash2.is_some() && st.stage1.step_bufs.stage0_tap_in.is_some(),
            df2_keep_from: total.saturating_sub(DFLASH2_RING_SLOTS),
            ple_ready: None,
            s0_cp_queued: [None, None],
            s1_cp_queued: None,
            overlap_cp: idle && !tuning.serial_cp,
            pending_cp: VecDeque::new(),
            checkpoints: Vec::new(),
            s1_unchecked: None,
            timing,
        };
        let mut bufs = st.lane_bufs.take().expect("allocated above");
        let pre = if lane.has_ple {
            Self::lane_gather_ple(st, &lane, &mut bufs, 0).map(|b| Some((0, b)))
        } else {
            Ok(None)
        };
        st.lane_bufs = Some(bufs);
        lane.ple_ready = pre?;
        st.prefill_lane = Some(lane);
        Ok(PipelinedPrefillHandle::new(
            id,
            p.seq_id,
            p.slot_id,
            plan.ranges,
        ))
    }

    /// Run `f` on the lane with id `id` and the lane buffers, temporarily taken out of the state.
    fn with_lane<R>(
        &self,
        id: u64,
        f: impl FnOnce(&Self, &mut HipState, &mut HipPrefillLane, &mut PrefillLaneBuffers) -> Result<R>,
    ) -> Result<R> {
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        if !st.prefill_lane.as_ref().is_some_and(|l| l.id == id) || st.lane_bufs.is_none() {
            return Err(VegaError::Internal(format!(
                "pipelined prefill lane {id} is not in flight"
            )));
        }
        let mut lane = st.prefill_lane.take().expect("checked above");
        let mut bufs = st.lane_bufs.take().expect("checked above");
        let res = f(self, st, &mut lane, &mut bufs);
        st.lane_bufs = Some(bufs);
        st.prefill_lane = Some(lane);
        res
    }

    pub(super) fn lane_launch_stage0(&self, handle: &mut PipelinedPrefillHandle) -> Result<()> {
        self.with_lane(handle.prefill_id(), |this, st, lane, bufs| {
            let k = handle.claim_stage0()?;
            this.lane_stage0_inner(st, lane, bufs, k)
        })
    }

    pub(super) fn lane_launch_stage1(&self, handle: &mut PipelinedPrefillHandle) -> Result<()> {
        self.with_lane(handle.prefill_id(), |this, st, lane, bufs| {
            let k = handle.claim_stage1()?;
            this.lane_stage1_inner(st, lane, bufs, k)
        })
    }

    pub(super) fn lane_finish(&self, handle: PipelinedPrefillHandle) -> Result<PrefillStepOutput> {
        if !handle.all_launched() {
            return Err(VegaError::Internal(format!(
                "finish_pipelined_prefill with {} of {} micro-chunks launched",
                handle.stage1_launched(),
                handle.num_micro_chunks()
            )));
        }
        let res = self.with_lane(handle.prefill_id(), |this, st, lane, bufs| {
            this.lane_finish_inner(st, lane, bufs)
        });
        // Success or failure, the lane is over: drain its GPU work before dropping it.
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        if st
            .prefill_lane
            .as_ref()
            .is_some_and(|l| l.id == handle.prefill_id())
        {
            st.prefill_lane = None;
            if res.is_err() {
                Self::lane_drain_streams(&mut st)?;
            }
        }
        res
    }

    pub(super) fn lane_abort(&self, handle: PipelinedPrefillHandle) -> Result<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        if !st
            .prefill_lane
            .as_ref()
            .is_some_and(|l| l.id == handle.prefill_id())
        {
            return Ok(());
        }
        st.prefill_lane = None;
        // No queued lane copy or kernel may still touch the slot or its KV blocks once the caller
        // fails the sequence and releases them.
        Self::lane_drain_streams(&mut st)
    }

    pub(super) fn lane_drain_streams(st: &mut HipState) -> Result<()> {
        let r = [
            st.stage0.compute_stream.sync(),
            st.stage0.copy_d2h_stream.sync(),
            st.stage1.copy_h2d_stream.sync(),
            st.stage1.compute_stream.sync(),
        ];
        if let Some(bufs) = st.lane_bufs.as_mut() {
            bufs.drain()?;
        }
        st.stage0_async_work_pending = false;
        st.stage0.bank_h2d_pending = [false, false];
        st.stage0.rollback_pt_pending = false;
        if r[0].is_ok() && r[3].is_ok() {
            st.park_copy_pending = [false, false];
        }
        r.into_iter().collect::<Result<Vec<()>>>().map(|_| ())
    }

    fn lane_gather_ple(
        st: &mut HipState,
        lane: &HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
        k: usize,
    ) -> Result<usize> {
        let (lo, hi) = lane.ranges[k];
        let bank = k & 1;
        wait_if(&mut bufs.ple_pending[bank], &bufs.ple_done[bank])?;
        let ple_bytes = (hi - lo) * PLE_TOKEN_BYTES;
        if let Some(ref ple_reader) = st.ple_reader {
            st.ple_offsets_scratch.clear();
            let mut prev = lane.mc_prev_start[k];
            for &t in &lane.tokens[lo..hi] {
                ple_reader.push_token_offsets(t, prev, &mut st.ple_offsets_scratch)?;
                prev = [prev[1], t as i32];
            }
            ple_reader.gather_batch_into(
                &st.ple_offsets_scratch,
                &mut bufs.ple[bank].as_mut_slice()[..ple_bytes],
            )?;
        }
        Ok(ple_bytes)
    }

    /// Upload micro-chunk `k`'s complete step metadata to `stage` (decode turns in between
    /// overwrite the shared device slab, so nothing is assumed to persist).
    fn lane_upload_meta(
        st: &mut HipState,
        lane: &HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
        stage: StageId,
        k: usize,
    ) -> Result<()> {
        let (lo, hi) = lane.ranges[k];
        let mc_len = (hi - lo) as u32;
        let is_last = k + 1 == lane.ranges.len();
        let si = usize::from(stage == StageId::Stage1);
        let mb = k & 1;
        wait_if(&mut bufs.meta_pending[si][mb], &bufs.meta_done[si][mb])?;
        let rt: &mut StageRuntime = if si == 0 {
            &mut st.stage0
        } else {
            &mut st.stage1
        };
        let fields = StepMetaFields {
            layout: rt.step_bufs.meta_layout,
            seq_offsets: &[0, mc_len],
            seq_pos: &[(lane.slice.start_pos + lo) as u32],
            slot_ids: &[lane.slice.slot_id.as_u16()],
            compute_final_logits: &[u8::from(is_last && lane.slice.compute_final_logits)],
            output_row_indices: &[mc_len.saturating_sub(1)],
            page_table: &lane.page_table,
            pt_offsets: &[0, lane.page_table.len() as u32],
            token_ids: &lane.tokens[lo..hi],
        };
        upload_step_meta_via(
            rt.stage,
            &mut rt.step_bufs.meta_slab,
            &rt.compute_stream,
            &mut bufs.meta[si][mb],
            &fields,
        )?;
        bufs.meta_done[si][mb].record(&rt.compute_stream)?;
        bufs.meta_pending[si][mb] = true;
        Ok(())
    }

    pub(super) fn lane_step_params(
        &self,
        rt: &mut StageRuntime,
        stage_id: u32,
        mc_len: u32,
        num_out_rows: u32,
        has_ple: bool,
    ) -> VegaStageStepParams {
        let (logits_ptr, logits_cap) = match rt.step_bufs.logits_out.as_mut() {
            Some(buf) => (buf.as_mut_device_ptr(), buf.len() as u64),
            None => (std::ptr::null_mut(), 0u64),
        };
        let ple_ptr = if stage_id == 0 && has_ple {
            rt.step_bufs
                .ple_staging
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_device_ptr().cast())
        } else {
            std::ptr::null()
        };
        VegaStageStepParams {
            abi_version: VEGART_FFI_ABI_VERSION,
            struct_size: std::mem::size_of::<VegaStageStepParams>() as u32,
            stage_id,
            batch_kind: VEGA_BATCH_PREFILL,
            param_block_idx: 0,
            flags: VEGA_STEP_FLAG_CAUSAL_IDX_POOLED
                | if self.batch_invariant {
                    VEGA_STEP_FLAG_BATCH_INVARIANT
                } else {
                    0
                },
            num_decode_seqs: 0,
            total_tokens: mc_len,
            num_seqs: 1,
            num_output_rows: if stage_id == 1 { num_out_rows } else { 0 },
            logits_stride: self.vocab_size as u32,
            num_checkpoints: 0,
            logits_capacity_elems: logits_cap,
            gdn_snapshot_bytes: rt.gdn_bytes_per_slot as u64,
            tap_snapshot_bytes: rt.tap_bytes_per_slot as u64,
            tail_idx_bytes: self.idx_page_bytes as u64,
            seq_offsets: rt.step_bufs.seq_offsets_ptr(),
            seq_pos: rt.step_bufs.seq_pos_ptr(),
            slot_ids: rt.step_bufs.slot_ids_ptr(),
            compute_final_logits: rt.step_bufs.compute_final_logits_ptr(),
            output_row_indices: rt.step_bufs.output_row_indices_ptr(),
            page_table: rt.step_bufs.page_table_ptr(),
            pt_offsets: rt.step_bufs.pt_offsets_ptr(),
            token_ids: rt.step_bufs.token_ids_ptr(),
            ple_staging: ple_ptr,
            hidden_io: rt.step_bufs.hidden_io.as_mut_device_ptr().cast(),
            tap_out: rt.step_bufs.tap_out.as_mut_device_ptr().cast(),
            logits_out: logits_ptr,
            checkpoint_seq_indices: std::ptr::null(),
            checkpoint_prefix_lens: std::ptr::null(),
            checkpoint_gdn_out: std::ptr::null_mut(),
            checkpoint_tap_out: std::ptr::null_mut(),
            post_token_gdn_out: std::ptr::null_mut(),
            post_token_tap_out: std::ptr::null_mut(),
            post_token_tail_idx_out: std::ptr::null_mut(),
            gdn_rollback_ring: std::ptr::null_mut(),
            gdn_ring_cursors: std::ptr::null_mut(),
            device_error_mailbox: rt.step_bufs.error_mailbox_mut_ptr(),
            vision_embd: std::ptr::null(),
            tok_vision_row: std::ptr::null(),
            tok_mrope_pos: std::ptr::null(),
            tok_idx_mrope_pos: std::ptr::null(),
            class_tokens: 0,
            num_row_segments: 0,
            row_segment_lens: std::ptr::null(),
        }
    }

    /// Queue Stage 0's half of the checkpoint ending micro-chunk `k` on GPU 0's compute stream
    /// (right behind `S0[k]` and its link D2H, before any later Stage 0 work), plus its park copy.
    fn lane_queue_s0_cp(
        &self,
        st: &mut HipState,
        lane: &mut HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
        k: usize,
        cp_len: usize,
    ) -> Result<()> {
        let bank = k & 1;
        if let Some(c) = lane.s0_cp_queued[bank] {
            return Err(VegaError::Internal(format!(
                "Stage 0 checkpoint half of micro-chunk {c} still queued when {k} reuses its bank"
            )));
        }
        let need = CpStageLayout::of(&st.stage0, StageId::Stage0).total_bytes();
        if bufs.cp0[bank].len() < need {
            return Err(VegaError::CapacityExhausted(format!(
                "lane checkpoint bank {} B < Stage 0 half {need} B",
                bufs.cp0[bank].len()
            )));
        }
        wait_if(&mut bufs.cp0_pending[bank], &bufs.cp0_done[bank])?;
        let rc_d0 = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
        check_status("vegart_set_device(lane_cp0)", rc_d0)?;
        // SAFETY: `cp0[bank]` holds `need` bytes (checked above); the host reads it only after
        // `cp0_done[bank]` (recorded below) completes and never writes it.
        let l0 = unsafe {
            queue_cp_stage_d2h(
                &st.stage0,
                StageId::Stage0,
                lane.slot(),
                bufs.cp0[bank].as_mut_ptr(),
                &st.stage0.compute_stream,
            )?
        };
        bufs.cp0_done[bank].record(&st.stage0.compute_stream)?;
        bufs.cp0_pending[bank] = true;
        lane.s0_cp_queued[bank] = Some(k);
        st.stats.gdn_d2h_bytes += l0.gdn_bytes as u64;
        if let Some(dst) = lane.park_at(cp_len) {
            park_stage_slot_d2d(st, StageId::Stage0, lane.slot(), dst)?;
            st.slot_prev_tokens[usize::from(dst.as_u16())] = lane.mc_prev_end[k];
        }
        Ok(())
    }

    /// Assemble the Stage 0 half queued for micro-chunk `k` (if any) once its D2H completed.
    fn lane_collect_s0_cp(
        &self,
        st: &mut HipState,
        lane: &mut HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
        k: usize,
    ) -> Result<()> {
        let bank = k & 1;
        if lane.s0_cp_queued[bank] != Some(k) {
            return Ok(());
        }
        let cp_len = lane.cp_at[k].ok_or_else(|| {
            VegaError::Internal(format!("micro-chunk {k} has no checkpoint to collect"))
        })?;
        let started = lane.timing.as_ref().map(IdleLaneTiming::elapsed_ms);
        wait_if(&mut bufs.cp0_pending[bank], &bufs.cp0_done[bank])?;
        let l0 = CpStageLayout::of(&st.stage0, StageId::Stage0);
        let half = build_stage0_cp_half(
            &l0,
            st.stage1.gdn_bytes_per_slot,
            st.stage0.ple_slot_hist.is_some(),
            &bufs.cp0[bank].as_slice()[..l0.total_bytes()],
            CpTarget {
                prefix_len: cp_len,
                prev_toks: lane.mc_prev_end[k],
                park: lane.park_at(cp_len),
            },
            (self.gdn_snapshot_bytes, self.tap_snapshot_bytes),
        );
        lane.s0_cp_queued[bank] = None;
        lane.pending_cp.push_back((k, half));
        if let (Some(t), Some(start)) = (&mut lane.timing, started) {
            t.span(LaneWork::Checkpoint, start);
        }
        Ok(())
    }

    /// Queue Stage 1's half of the checkpoint ending micro-chunk `k` on GPU 1's compute stream
    /// (right behind `S1[k]`, before any later Stage 1 work), plus its park copy.
    fn lane_queue_s1_cp(
        &self,
        st: &mut HipState,
        lane: &mut HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
        k: usize,
        cp_len: usize,
    ) -> Result<()> {
        if let Some(c) = lane.s1_cp_queued {
            return Err(VegaError::Internal(format!(
                "Stage 1 checkpoint half of micro-chunk {c} still queued when {k} needs the bank"
            )));
        }
        let need = CpStageLayout::of(&st.stage1, StageId::Stage1).total_bytes();
        if bufs.cp1.len() < need {
            return Err(VegaError::CapacityExhausted(format!(
                "lane checkpoint bank {} B < Stage 1 half {need} B",
                bufs.cp1.len()
            )));
        }
        wait_if(&mut bufs.cp1_pending, &bufs.cp1_done)?;
        let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(lane_cp1)", rc_d1)?;
        // SAFETY: `cp1` holds `need` bytes (checked above); the host reads it only after
        // `cp1_done` (recorded below) completes and never writes it.
        let l1 = unsafe {
            queue_cp_stage_d2h(
                &st.stage1,
                StageId::Stage1,
                lane.slot(),
                bufs.cp1.as_mut_ptr(),
                &st.stage1.compute_stream,
            )?
        };
        bufs.cp1_done.record(&st.stage1.compute_stream)?;
        bufs.cp1_pending = true;
        lane.s1_cp_queued = Some(k);
        st.stats.gdn_d2h_bytes += l1.gdn_bytes as u64;
        if let Some(dst) = lane.park_at(cp_len) {
            park_stage_slot_d2d(st, StageId::Stage1, lane.slot(), dst)?;
            st.stats.checkpoint_parks += 1;
        }
        Ok(())
    }

    /// The mailbox must always be checked before submitting the next forward.
    /// Only assembly from the private cp1 host buffer can be deferred.
    fn lane_retire_stage1(
        &self,
        st: &mut HipState,
        lane: &mut HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
    ) -> Result<()> {
        let Some((c, len)) = lane.s1_unchecked.take() else {
            return Ok(());
        };
        let wait_start = lane.timing.as_ref().map(IdleLaneTiming::elapsed_ms);
        bufs.mbox1_done[c & 1].sync()?;
        if let (Some(t), Some(start)) = (&mut lane.timing, wait_start) {
            if c + 1 < t.slice.chunks {
                let work = if c + 2 == t.slice.chunks {
                    LaneWork::PenultimateWait
                } else {
                    LaneWork::EarlierWait
                };
                t.span(work, start);
            }
        }
        let off = (c & 1) * 4;
        let m = &bufs.mbox1.as_slice()[off..off + 4];
        let mbox1 = u32::from_le_bytes([m[0], m[1], m[2], m[3]]);
        check_status("stage1_device_mailbox(lane)", mbox1 as i32)?;
        if let (Some(t), Some(tel)) = (lane.timing.as_mut(), st.decode_telemetry.as_mut()) {
            let (ms, gap) = DecodeTelemetry::pf_take(&tel.pf_s1, c);
            tel.timings.prefill.record_s1(len, ms.unwrap_or(f64::NAN), gap);
            t.slice.s1_ms += ms.unwrap_or(0.0);
            t.slice.s1_gap_ms += gap.unwrap_or(0.0);
            t.slice.s1_tail_ms = ms.unwrap_or(0.0);
            t.complete &= ms.is_some() && (c == 0 || gap.is_some());
        }
        self.live_prefill_sweeps.fetch_add(1, Ordering::Relaxed);
        self.live_prefill_tokens
            .fetch_add(len as u64, Ordering::Relaxed);
        if lane.overlap_cp && c + 1 < lane.ranges.len() {
            return Ok(());
        }
        self.lane_collect_s1_cp(st, lane, bufs, c)
    }

    fn lane_collect_s1_cp(
        &self,
        st: &HipState,
        lane: &mut HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
        c: usize,
    ) -> Result<()> {
        while lane.pending_cp.front().is_some_and(|(pc, _)| *pc <= c) {
            let (pc, half) = lane.pending_cp.pop_front().expect("checked front");
            if lane.s1_cp_queued != Some(pc) {
                return Err(VegaError::Internal(format!(
                    "prefill checkpoint of micro-chunk {pc} has no queued Stage 1 half"
                )));
            }
            let started = lane.timing.as_ref().map(IdleLaneTiming::elapsed_ms);
            wait_if(&mut bufs.cp1_pending, &bufs.cp1_done)?;
            let l0 = CpStageLayout::of(&st.stage0, StageId::Stage0);
            let l1 = CpStageLayout::of(&st.stage1, StageId::Stage1);
            let cp = build_stage1_cp_full(
                &l0,
                &l1,
                &bufs.cp1.as_slice()[..l1.total_bytes()],
                half,
                self.gdn_snapshot_bytes,
                self.tap_snapshot_bytes,
            );
            lane.s1_cp_queued = None;
            lane.checkpoints.push(cp);
            if let (Some(t), Some(start)) = (&mut lane.timing, started) {
                t.span(LaneWork::Checkpoint, start);
                if lane.overlap_cp && c + 1 < t.slice.chunks {
                    t.timeline.deferred += 1;
                }
            }
        }
        Ok(())
    }

    fn lane_stage0_inner(
        &self,
        st: &mut HipState,
        lane: &mut HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
        k: usize,
    ) -> Result<()> {
        let (lo, hi) = lane.ranges[k];
        let mc_len = hi - lo;
        let n_embd = st.stage0.ctx.n_embd as usize;

        // 1. Layer 1 PLE rows of micro-chunk `k` (pre-gathered while GPU 0 ran `S0[k - 1]`).
        if lane.has_ple {
            let ple_bytes = match lane.ple_ready.take() {
                Some((c, b)) if c == k => b,
                _ => Self::lane_gather_ple(st, lane, bufs, k)?,
            };
            if let Some(ref mut ple_dev) = st.stage0.step_bufs.ple_staging {
                upload_slice_async(
                    ple_dev,
                    &bufs.ple[k & 1].as_slice()[..ple_bytes],
                    &st.stage0.compute_stream,
                )?;
            }
            bufs.ple_done[k & 1].record(&st.stage0.compute_stream)?;
            bufs.ple_pending[k & 1] = true;
        }

        // 2. Full step metadata, then `S0[k]` on GPU 0's compute stream.
        Self::lane_upload_meta(st, lane, bufs, StageId::Stage0, k)?;
        let rc_d0 = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
        check_status("vegart_set_device(lane_s0)", rc_d0)?;
        let params0 = self.lane_step_params(&mut st.stage0, 0, mc_len as u32, 0, lane.has_ple);
        let ctx0_ptr: *const c_void = (&st.stage0.ctx as *const VegaStageContext).cast();
        let timed = lane.timing.is_some();
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| timed) {
            if k == 0 {
                if let Some(t) = &mut lane.timing {
                    t.timeline.setup_ms = t.elapsed_ms();
                }
            }
            tel.pf_s0[k % PF_EVENT_BANKS][0].record(&st.stage0.compute_stream)?;
        }
        // SAFETY: Valid Stage 0 context; every pointer in `params0` targets fixed device buffers.
        let rc0 =
            unsafe { vegart_stage0_forward(ctx0_ptr, &params0, st.stage0.compute_stream.raw()) };
        check_status("vegart_stage0_forward(lane)", rc0)?;
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| timed) {
            tel.pf_s0[k % PF_EVENT_BANKS][1].record(&st.stage0.compute_stream)?;
        }

        // 3. Stage link D2H right behind `S0[k]` (before any later Stage 0 work reuses `hidden_io`),
        //    into `link[k & 1]` once `S1[k - 2]`'s H2D finished reading it.
        let bank = k & 1;
        wait_if(&mut bufs.link_h2d_pending[bank], &bufs.link_h2d_done[bank])?;
        let (hidden_bytes, tap_bytes) = lane.link_bytes(k, n_embd);
        let mbox_off = hidden_bytes + tap_bytes;
        if mbox_off + 4 > bufs.link[bank].len() {
            return Err(VegaError::CapacityExhausted(format!(
                "lane link payload {} B exceeds buffer {} B",
                mbox_off + 4,
                bufs.link[bank].len()
            )));
        }
        let link_ptr = bufs.link[bank].as_mut_ptr();
        // SAFETY: `link[bank]` holds `mbox_off + 4` bytes (checked above) and stays alive and
        // untouched by the host until `link_d2h_done[bank]` / `link_h2d_done[bank]` complete.
        let rc_h = unsafe {
            vegart_memcpy_async(
                link_ptr.cast(),
                st.stage0.step_bufs.hidden_io.as_device_ptr().cast(),
                hidden_bytes,
                VEGA_MEMCPY_D2H,
                st.stage0.compute_stream.raw(),
            )
        };
        check_status("lane_link_d2h", rc_h)?;
        if tap_bytes > 0 {
            // SAFETY: as above; taps follow the hidden rows inside `link[bank]`.
            let rc_t = unsafe {
                vegart_memcpy_async(
                    link_ptr.add(hidden_bytes).cast(),
                    st.stage0.step_bufs.tap_out.as_device_ptr().cast(),
                    tap_bytes,
                    VEGA_MEMCPY_D2H,
                    st.stage0.compute_stream.raw(),
                )
            };
            check_status("lane_link_taps_d2h", rc_t)?;
        }
        // SAFETY: as above; the 4 B Stage 0 mailbox follows the taps.
        let rc_m = unsafe {
            vegart_memcpy_async(
                link_ptr.add(mbox_off).cast(),
                st.stage0.step_bufs.error_mailbox_ptr().cast(),
                4,
                VEGA_MEMCPY_D2H,
                st.stage0.compute_stream.raw(),
            )
        };
        check_status("lane_mbox0_d2h", rc_m)?;
        bufs.link_d2h_done[bank].record(&st.stage0.compute_stream)?;
        st.stage0_async_work_pending = true;

        // 4. Stage 0's checkpoint half (and park copy) behind the link, before `S0[k + 1]`.
        if let Some(cp_len) = lane.cp_at[k] {
            self.lane_queue_s0_cp(st, lane, bufs, k, cp_len)?;
        }

        // 5. Gather micro-chunk `k + 1`'s PLE rows on the CPU while GPU 0 computes `S0[k]`.
        if lane.has_ple && k + 1 < lane.ranges.len() {
            let b = Self::lane_gather_ple(st, lane, bufs, k + 1)?;
            lane.ple_ready = Some((k + 1, b));
        }
        Ok(())
    }

    fn lane_stage1_inner(
        &self,
        st: &mut HipState,
        lane: &mut HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
        k: usize,
    ) -> Result<()> {
        let (lo, hi) = lane.ranges[k];
        let mc_len = hi - lo;
        let is_last = k + 1 == lane.ranges.len();
        let want_logits = is_last && lane.slice.compute_final_logits;
        let n_embd = st.stage0.ctx.n_embd as usize;
        let bank = k & 1;

        // 1. Check the previous mailbox before advancing the slot. Its checkpoint
        //    D2H is already in the same stream ahead of every subsequent forward.
        self.lane_retire_stage1(st, lane, bufs)?;
        // 2. Deferred decode Stage 1 rollbacks run FIFO ahead of the prefill micro-chunk.
        Self::flush_pending_stage1_rollbacks(st, false)?;

        // 3. `S0[k]`'s link payload landed: check its Stage 0 mailbox, then H2D onto GPU 1's
        //    compute stream (ordered after every decode op queued there so far).
        bufs.link_d2h_done[bank].sync()?;
        if let (Some(t), Some(tel)) = (lane.timing.as_mut(), st.decode_telemetry.as_mut()) {
            let (ms, gap) = DecodeTelemetry::pf_take(&tel.pf_s0, k);
            tel.timings.prefill.record_s0(mc_len, ms.unwrap_or(f64::NAN), gap);
            t.slice.s0_ms += ms.unwrap_or(0.0);
            t.slice.s0_gap_ms += gap.unwrap_or(0.0);
            t.complete &= ms.is_some() && (k == 0 || gap.is_some());
        }
        let (hidden_bytes, tap_bytes) = lane.link_bytes(k, n_embd);
        let mbox_off = hidden_bytes + tap_bytes;
        let mb = &bufs.link[bank].as_slice()[mbox_off..mbox_off + 4];
        let mbox0 = u32::from_le_bytes([mb[0], mb[1], mb[2], mb[3]]);
        check_status("stage0_device_mailbox(lane)", mbox0 as i32)?;

        let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(lane_h2d)", rc_d1)?;
        let link_ptr = bufs.link[bank].as_ptr();
        // SAFETY: `link[bank]` holds the completed D2H payload; it is not rewritten before
        // `link_h2d_done[bank]` (recorded below) completes.
        let rc_h = unsafe {
            vegart_memcpy_async(
                st.stage1.step_bufs.hidden_io.as_mut_device_ptr().cast(),
                link_ptr.cast(),
                hidden_bytes,
                VEGA_MEMCPY_H2D,
                st.stage1.compute_stream.raw(),
            )
        };
        check_status("lane_link_h2d", rc_h)?;
        if tap_bytes > 0 {
            if let Some(ref mut s1_taps) = st.stage1.step_bufs.stage0_tap_in {
                // SAFETY: as above; taps follow the hidden rows inside `link[bank]`.
                let rc_t = unsafe {
                    vegart_memcpy_async(
                        s1_taps.as_mut_device_ptr().cast(),
                        link_ptr.add(hidden_bytes).cast(),
                        tap_bytes,
                        VEGA_MEMCPY_H2D,
                        st.stage1.compute_stream.raw(),
                    )
                };
                check_status("lane_link_taps_h2d", rc_t)?;
            }
        }
        bufs.link_h2d_done[bank].record(&st.stage1.compute_stream)?;
        bufs.link_h2d_pending[bank] = true;
        st.stats.stage_link_transfers += 1;

        // 4. Full metadata, `S1[k]`, and DFlash2 context for the slice's final ring-window tokens.
        Self::lane_upload_meta(st, lane, bufs, StageId::Stage1, k)?;
        let rc_d1b = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(lane_s1)", rc_d1b)?;
        let params1 = self.lane_step_params(
            &mut st.stage1,
            1,
            mc_len as u32,
            u32::from(want_logits),
            false,
        );
        let ctx1_ptr: *const c_void = (&st.stage1.ctx as *const VegaStageContext).cast();
        let timed = lane.timing.is_some();
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| timed) {
            if is_last {
                if let Some(t) = &mut lane.timing {
                    t.timeline.final_submit_ms = t.elapsed_ms();
                }
            }
            tel.pf_s1[k % PF_EVENT_BANKS][0].record(&st.stage1.compute_stream)?;
        }
        // SAFETY: Valid Stage 1 context; every pointer in `params1` targets fixed device buffers.
        let rc1 =
            unsafe { vegart_stage1_forward(ctx1_ptr, &params1, st.stage1.compute_stream.raw()) };
        check_status("vegart_stage1_forward(lane)", rc1)?;
        if lane.chunk_needs_taps(k) {
            if let (Some(df2), Some(s0_taps)) = (&st.dflash2, &st.stage1.step_bufs.stage0_tap_in) {
                let upd_lo = lo.max(lane.df2_keep_from);
                let df2_ptr: *const c_void = (&df2.ctx as *const VegaDFlash2Context).cast();
                // SAFETY: Valid DFlash2 context and Stage 1 tap buffers holding micro-chunk `k`.
                let rc_u = unsafe {
                    vegart_dflash2_context_update(
                        df2_ptr,
                        lane.slice.slot_id.as_u16(),
                        (upd_lo - lo) as u32,
                        mc_len as u32,
                        (hi - upd_lo) as u32,
                        (lane.slice.start_pos + upd_lo) as u32,
                        s0_taps.as_device_ptr(),
                        st.stage1.step_bufs.tap_out.as_device_ptr(),
                        st.stage1.compute_stream.raw(),
                    )
                };
                check_status("vegart_dflash2_context_update(lane)", rc_u)?;
            }
        }
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| timed) {
            tel.pf_s1[k % PF_EVENT_BANKS][1].record(&st.stage1.compute_stream)?;
        }

        // 5. Final-row logits and `S1[k]`'s mailbox into lane-private pinned memory right behind
        //    it, so later decode turns may freely reuse `logits_out` and the metadata slab.
        if want_logits {
            if let Some(ref logits_buf) = st.stage1.step_bufs.logits_out {
                let n = self.vocab_size.min(logits_buf.len()).min(bufs.logits.len());
                // SAFETY: `n` floats fit both buffers; `logits` is read only after `mbox1_done`.
                let rc_l = unsafe {
                    vegart_memcpy_async(
                        bufs.logits.as_mut_ptr().cast(),
                        logits_buf.as_device_ptr().cast(),
                        n * std::mem::size_of::<f32>(),
                        VEGA_MEMCPY_D2H,
                        st.stage1.compute_stream.raw(),
                    )
                };
                check_status("lane_logits_d2h", rc_l)?;
            }
        }
        let off = bank * 4;
        // SAFETY: `mbox1` holds 8 bytes; slot `bank` is reread only after `mbox1_done[bank]`.
        let rc_m = unsafe {
            vegart_memcpy_async(
                bufs.mbox1.as_mut_ptr().add(off).cast(),
                st.stage1.step_bufs.error_mailbox_ptr().cast(),
                4,
                VEGA_MEMCPY_D2H,
                st.stage1.compute_stream.raw(),
            )
        };
        check_status("lane_mbox1_d2h", rc_m)?;
        bufs.mbox1_done[bank].record(&st.stage1.compute_stream)?;
        lane.s1_unchecked = Some((k, mc_len));

        // The next forward uses device memory and the link/metadata banks, never
        // cp1. Read the prior host half only after its D2H event, and consume
        // it before queuing any new snapshot into this single pinned bank.
        if lane.overlap_cp && k > 0 {
            self.lane_collect_s1_cp(st, lane, bufs, k - 1)?;
        }

        // 6. Stage 1's checkpoint half (and park copy) behind `S1[k]`, before `S1[k + 1]`.
        if let Some(cp_len) = lane.cp_at[k] {
            self.lane_queue_s1_cp(st, lane, bufs, k, cp_len)?;
        }
        // 7. With both GPUs busy, assemble `S0[k]`'s checkpoint half (its bank is reused by
        //    `S0[k + 2]`, which cannot be queued before this call returns).
        self.lane_collect_s0_cp(st, lane, bufs, k)
    }

    fn lane_finish_inner(
        &self,
        st: &mut HipState,
        lane: &mut HipPrefillLane,
        bufs: &mut PrefillLaneBuffers,
    ) -> Result<PrefillStepOutput> {
        for k in 0..lane.ranges.len() {
            self.lane_collect_s0_cp(st, lane, bufs, k)?;
        }
        self.lane_retire_stage1(st, lane, bufs)?;
        if !lane.pending_cp.is_empty() || lane.s1_cp_queued.is_some() {
            return Err(VegaError::Internal(format!(
                "{} prefill checkpoint(s) missing their Stage 1 half",
                lane.pending_cp.len().max(usize::from(lane.s1_cp_queued.is_some()))
            )));
        }
        bufs.drain()?;

        // Copied behind the last `S1`, whose `mbox1_done` the retire above synchronized.
        let final_logits = (lane.slice.compute_final_logits
            && st.stage1.step_bufs.logits_out.is_some())
        .then(|| bufs.logits.as_slice()[..self.vocab_size].to_vec());

        // Both stages succeeded across all micro-chunks: commit the slot's PLE n-gram window only.
        let s_idx = usize::from(lane.slice.slot_id.as_u16());
        st.slot_prev_tokens[s_idx] = lane.final_prev;
        st.stats.prefill_sweeps += lane.ranges.len().max(1) as u64;
        st.stats.prefill_tokens_total += lane.slice.tokens.len() as u64;
        if let Some(mut t) = lane.timing.take().filter(|t| t.complete) {
            if let Some(tel) = st.decode_telemetry.as_mut() {
                t.slice.wall_ms = t.started.elapsed().as_secs_f64() * 1e3;
                tel.timings.prefill.record_slice(&t.slice);
                tel.timings.prefill.idle_drain.record(&t.slice, &t.timeline);
            }
        }
        Ok(PrefillStepOutput {
            seq_id: lane.slice.seq_id,
            final_logits,
            checkpoints: std::mem::take(&mut lane.checkpoints),
        })
    }

    /// Re-admit a parked idle slot without any GDN / tap upload: verify nothing is queued for it
    /// and its PLE n-gram window matches the checkpoint, then reset exactly the host-side
    /// bookkeeping a full `restore_slot_gdn` resets.
    pub(super) fn lane_readmit_parked_slot(
        &self,
        slot: SlotId,
        expected_gdn: Option<&[u8]>,
    ) -> Result<()> {
        if slot.as_u16() >= self.max_slots {
            return Err(VegaError::InvalidLayout(format!(
                "slot {slot} out of bounds"
            )));
        }
        let expected = expected_gdn.ok_or_else(|| {
            VegaError::InvalidRequest("parked slot re-admit needs the checkpoint bytes".into())
        })?;
        if expected.len() != self.gdn_snapshot_bytes {
            return Err(VegaError::InvalidLayout(format!(
                "parked checkpoint GDN len {} != {}",
                expected.len(),
                self.gdn_snapshot_bytes
            )));
        }
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        if st.prefill_lane.as_ref().is_some_and(|l| l.slot() == slot) {
            return Err(VegaError::Internal(format!(
                "parked slot {slot} is owned by the in-flight pipelined prefill"
            )));
        }
        let in_flight = st
            .bank_stage0_in_flight
            .iter()
            .flatten()
            .any(|p| p.inputs.iter().any(|d| d.slot_id == slot))
            || st
                .bank_stage1_in_flight
                .iter()
                .flatten()
                .any(|p| p.inputs.iter().any(|d| d.slot_id == slot));
        if in_flight {
            return Err(VegaError::Internal(format!(
                "parked slot {slot} has an in-flight decode batch"
            )));
        }
        Self::flush_pending_stage0_rollbacks(st, true)?;
        Self::flush_pending_stage1_rollbacks(st, true)?;
        st.stage1.compute_stream.sync()?;

        let s_idx = usize::from(slot.as_u16());
        let off = st.stage0.gdn_bytes_per_slot + st.stage1.gdn_bytes_per_slot + PLE_HIST_BYTES;
        if off + 8 <= expected.len() {
            let rd = |o: usize| {
                i32::from_le_bytes([
                    expected[o],
                    expected[o + 1],
                    expected[o + 2],
                    expected[o + 3],
                ])
            };
            let want = [rd(off), rd(off + 4)];
            if st.slot_prev_tokens[s_idx] != want {
                return Err(VegaError::Internal(format!(
                    "parked slot {slot} PLE window {:?} != checkpoint {want:?}",
                    st.slot_prev_tokens[s_idx]
                )));
            }
        }
        st.pending_verify[s_idx] = None;
        st.bank_verify[0][s_idx] = None;
        st.bank_verify[1][s_idx] = None;
        st.solo_pw2_a_meta[s_idx] = None;
        if let Some(ref mut df2) = st.dflash2 {
            df2.invalidate_slot(slot, &st.stage1.compute_stream)?;
        }
        Ok(())
    }
}
