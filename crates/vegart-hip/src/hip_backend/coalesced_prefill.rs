//! M16 Lever 3B: coalesced multi-prompt prefill (`execute_prefill_batch` with several text-only
//! slices).
//!
//! Every member keeps the micro-chunks its solo prefill runs ([`solo_prefill_chunk_plan`]: the
//! pipelined lane's plan from 128 tokens on, else one unified sweep per checkpoint cut). Round `r`
//! holds every member's chunk `r`; the round's chunks are grouped by the kernel-path signature of
//! a solo sweep of their length on both stages (`vegart_stage_prefill_class_signature`) and packed
//! into sweeps of at most [`COALESCE_DENSE_SWEEP_CAP`] / [`COALESCE_SUB_DENSE_SWEEP_CAP`] tokens.
//! A sweep of several members runs with `class_tokens` (every batch-size dependent kernel choice
//! made for the members' solo sweep size) and one row segment per member (every rocBLAS GEMM runs
//! once per member with its solo shape and Tensile solution), so each member's logits, KV, GDN /
//! PLE / tap state and checkpoints are bitwise those of prefilling it alone
//! (`test_coalesced_batch_invariance`, parity path e3).
//!
//! The sweeps run pipelined across both GPUs ([`HipStageBackend::run_coalesced_pipelined`]):
//! `S0[k + 1]` is queued on GPU 0 before `S1[k]` is launched on GPU 1, through the idle prefill
//! lane's private pinned link / metadata / PLE / checkpoint banks. A checkpoint ending a member's
//! chunk in sweep `k` has its Stage 0 half copied right behind `S0[k]` (before `S0[k + 1]` is
//! queued) and its Stage 1 half after `S1[k]` completes (before `S1[k + 1]` is queued), so the
//! bytes are those of the solo capture. `VEGART_COALESCE_PIPELINE=0` (A/B) or a decode batch in
//! flight runs every sweep as one serial `S0 -> link -> S1` unified step instead; both paths run
//! the same kernels on the same rows.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::prefill_lane::{LaneBufSizes, PrefillLaneBuffers, wait_if};
use super::{
    CpStageLayout, CpTarget, DFLASH2_RING_SLOTS, DecodeTelemetry, HipStageBackend, HipState,
    PF_EVENT_BANKS, PLE_TOKEN_BYTES, PipeCpHalf, StageRuntime, StepMetaFields,
    build_stage0_cp_half, build_stage1_cp_full, download_range_sync, park_stage_slot_d2d,
    queue_cp_stage_d2h, upload_slice_async, upload_step_meta_via,
};
use crate::backend::{
    CoalescedPrefillLimits, PrefillCheckpointCapture, PrefillStepOutput, SeqExecutionSlice,
};
use crate::ffi::{
    VEGA_BATCH_PREFILL, VEGA_MEMCPY_D2H, VEGA_MEMCPY_H2D, VegaDFlash2Context, VegaStageContext,
    VegaStageStepParams, check_status, vegart_dflash2_context_update, vegart_memcpy_async,
    vegart_set_device, vegart_stage_prefill_class_signature, vegart_stage0_forward,
    vegart_stage1_forward,
};
use crate::pipe_plan::{
    CoalescedSweep, DENSE_MIN_TOKENS, PipeTuning, SliceChunkPlan, plan_coalesced_sweeps,
    solo_prefill_chunk_plan,
};
use vegart_core::{Result, SlotId, StageId, VegaError};

/// Most tokens of one coalesced sweep of dense (`>= 64`-token) member chunks.
pub(super) const COALESCE_DENSE_SWEEP_CAP: usize = 1024;
/// Most tokens of one coalesced sweep of sub-64 member chunks (split-K QSA attention scratch).
pub(super) const COALESCE_SUB_DENSE_SWEEP_CAP: usize = 512;
/// Longest member prompt (remaining tokens) the runtime coalesces (chunks of at most 512 tokens).
const COALESCE_MAX_MEMBER_TOKENS: usize = 512;

/// `VEGART_COALESCE_PREFILL=0` turns dense (`>= 64`-token) coalescing off (live A/B); the
/// `<= 63`-token shared sweeps stay.
pub(super) fn coalesce_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| !std::env::var("VEGART_COALESCE_PREFILL").is_ok_and(|v| v.trim() == "0"))
}

/// `VEGART_COALESCE_PIPELINE=0` runs coalesced sweeps serially (`S0 -> link -> S1` per sweep)
/// instead of pipelined across both GPUs (A/B; same kernels on the same rows).
fn coalesce_pipeline_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| !std::env::var("VEGART_COALESCE_PIPELINE").is_ok_and(|v| v.trim() == "0"))
}

/// Per-member host state of a pipelined coalesced batch.
struct CoMember {
    tokens: Vec<u32>,
    page_table: Vec<u32>,
    /// PLE n-gram window before / after each of the member's micro-chunks.
    prev_start: Vec<[i32; 2]>,
    prev_end: Vec<[i32; 2]>,
    /// First slice-relative token whose DFlash2 context the solo lane updates.
    df2_keep_from: usize,
}

/// Rows of one member piece inside a coalesced sweep.
#[derive(Clone, Copy)]
struct CoPieceRows {
    member: usize,
    chunk: usize,
    /// Slice-relative token range of the member's micro-chunk.
    lo: usize,
    hi: usize,
    /// First row of the piece in the sweep.
    row0: usize,
}

/// Step metadata of one coalesced sweep (one sequence per member piece, in piece order).
struct CoSweepMeta {
    total: usize,
    seq_offsets: Vec<u32>,
    seq_pos: Vec<u32>,
    slot_ids: Vec<u16>,
    compute_final_logits: Vec<u8>,
    output_row_indices: Vec<u32>,
    page_table: Vec<u32>,
    pt_offsets: Vec<u32>,
    token_ids: Vec<u32>,
    seg_lens: Vec<u32>,
    class_tokens: u32,
    /// One entry per piece, in row order.
    pieces: Vec<CoPieceRows>,
    /// Members whose final logits this sweep computes, in output-row order.
    logit_members: Vec<usize>,
    /// `(member, chunk, absolute prefix_len)` of every checkpoint ending in this sweep.
    cps: Vec<(usize, usize, usize)>,
    needs_taps: bool,
}

impl CoSweepMeta {
    fn build(
        slices: &[SeqExecutionSlice],
        plans: &[SliceChunkPlan],
        members: &[CoMember],
        sw: &CoalescedSweep,
        send_taps: bool,
    ) -> Self {
        let mut m = Self {
            total: 0,
            seq_offsets: vec![0],
            seq_pos: Vec::new(),
            slot_ids: Vec::new(),
            compute_final_logits: Vec::new(),
            output_row_indices: Vec::new(),
            page_table: Vec::new(),
            pt_offsets: vec![0],
            token_ids: Vec::new(),
            seg_lens: Vec::new(),
            class_tokens: sw.class_tokens as u32,
            pieces: Vec::new(),
            logit_members: Vec::new(),
            cps: Vec::new(),
            needs_taps: false,
        };
        for pc in &sw.pieces {
            let (p, mem, plan) = (&slices[pc.member], &members[pc.member], &plans[pc.member]);
            let row0 = m.token_ids.len();
            m.token_ids.extend_from_slice(&mem.tokens[pc.lo..pc.hi]);
            let want = pc.chunk + 1 == plan.ranges.len() && p.compute_final_logits;
            if want {
                m.output_row_indices.push((m.token_ids.len() - 1) as u32);
                m.logit_members.push(pc.member);
            }
            m.seq_offsets.push(m.token_ids.len() as u32);
            m.seq_pos.push((p.start_pos + pc.lo) as u32);
            m.slot_ids.push(p.slot_id.as_u16());
            m.compute_final_logits.push(u8::from(want));
            m.page_table.extend_from_slice(&mem.page_table);
            m.pt_offsets.push(m.page_table.len() as u32);
            m.seg_lens.push((pc.hi - pc.lo) as u32);
            m.pieces.push(CoPieceRows {
                member: pc.member,
                chunk: pc.chunk,
                lo: pc.lo,
                hi: pc.hi,
                row0,
            });
            if let Some(cp) = plan.checkpoint_at[pc.chunk] {
                m.cps.push((pc.member, pc.chunk, cp));
            }
            m.needs_taps |= send_taps && pc.hi > mem.df2_keep_from;
        }
        m.total = m.token_ids.len();
        m
    }

    /// `(hidden_bytes, tap_bytes)` carried across the stage link.
    fn link_bytes(&self, n_embd: usize) -> (usize, usize) {
        let f = std::mem::size_of::<f32>();
        let taps = if self.needs_taps {
            self.total * 2 * n_embd * f
        } else {
            0
        };
        (self.total * 4 * n_embd * f, taps)
    }
}

impl HipStageBackend {
    pub(super) fn coalesced_limits(&self) -> Option<CoalescedPrefillLimits> {
        coalesce_prefill_enabled().then(|| CoalescedPrefillLimits {
            min_member_tokens: DENSE_MIN_TOKENS,
            max_member_tokens: COALESCE_MAX_MEMBER_TOKENS,
            max_batch_tokens: COALESCE_DENSE_SWEEP_CAP.min(self.max_batch_tokens),
        })
    }

    /// Text-only batches of several slices holding at least [`DENSE_MIN_TOKENS`] tokens run
    /// through [`Self::run_coalesced_prefill`]; `<= 63`-token shared sweeps keep their single
    /// unified sweep (already solo-equivalent).
    pub(super) fn coalesced_prefill_eligible(slices: &[SeqExecutionSlice]) -> bool {
        slices.len() > 1
            && slices.iter().map(|p| p.tokens.len()).sum::<usize>() >= DENSE_MIN_TOKENS
            && slices.iter().all(|p| {
                !p.tokens.is_empty() && p.image_spans.is_empty() && p.image_embeds.is_empty()
            })
    }

    /// `(Stage 0, Stage 1)` kernel-path signature of a solo prefill sweep of each length.
    fn prefill_class_signatures(
        &self,
        lens: impl IntoIterator<Item = usize>,
    ) -> Result<HashMap<usize, (u64, u64)>> {
        let st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let ctx0: *const c_void = (&st.stage0.ctx as *const VegaStageContext).cast();
        let ctx1: *const c_void = (&st.stage1.ctx as *const VegaStageContext).cast();
        let mut out = HashMap::new();
        for n in lens {
            if out.contains_key(&n) {
                continue;
            }
            let (mut s0, mut s1) = (0u64, 0u64);
            // SAFETY: valid stage contexts (host-side reads only) and live output locations.
            let rc0 = unsafe { vegart_stage_prefill_class_signature(ctx0, n as u32, &mut s0) };
            check_status("vegart_stage_prefill_class_signature(0)", rc0)?;
            // SAFETY: as above.
            let rc1 = unsafe { vegart_stage_prefill_class_signature(ctx1, n as u32, &mut s1) };
            check_status("vegart_stage_prefill_class_signature(1)", rc1)?;
            out.insert(n, (s0, s1));
        }
        Ok(out)
    }

    pub(super) fn run_coalesced_prefill(
        &self,
        slices: &[SeqExecutionSlice],
    ) -> Result<Vec<PrefillStepOutput>> {
        self.validate_writable_blocks_disjoint(&[], slices)?;
        let mut slots: Vec<SlotId> = Vec::with_capacity(slices.len());
        for p in slices {
            if slots.contains(&p.slot_id) {
                return Err(VegaError::InvalidLayout(format!(
                    "coalesced prefill holds slot {} twice",
                    p.slot_id
                )));
            }
            slots.push(p.slot_id);
        }
        let mut park_slots: Vec<SlotId> = Vec::new();
        for t in slices.iter().filter_map(|p| p.park_checkpoint) {
            if park_slots.contains(&t.slot) || slots.contains(&t.slot) {
                return Err(VegaError::InvalidLayout(format!(
                    "checkpoint park slot {} is written by this batch",
                    t.slot
                )));
            }
            park_slots.push(t.slot);
        }

        let tuning = PipeTuning::from_env();
        let plans: Vec<SliceChunkPlan> = slices
            .iter()
            .map(|p| {
                solo_prefill_chunk_plan(
                    p.start_pos,
                    p.tokens.len(),
                    &p.checkpoint_lengths,
                    self.max_batch_tokens,
                    tuning,
                )
                .map_err(VegaError::InvalidLayout)
            })
            .collect::<Result<_>>()?;
        let ranges: Vec<Vec<(usize, usize)>> = plans.iter().map(|p| p.ranges.clone()).collect();
        let sigs =
            self.prefill_class_signatures(ranges.iter().flatten().map(|&(lo, hi)| hi - lo))?;
        let sweeps = plan_coalesced_sweeps(
            &ranges,
            |n| sigs[&n],
            COALESCE_DENSE_SWEEP_CAP.min(self.max_batch_tokens),
            COALESCE_SUB_DENSE_SWEEP_CAP.min(self.max_batch_tokens),
        );

        let mut final_logits: Vec<Option<Vec<f32>>> = vec![None; slices.len()];
        let mut captured: Vec<BTreeMap<usize, PrefillCheckpointCapture>> =
            (0..slices.len()).map(|_| BTreeMap::new()).collect();
        let pipelined = coalesce_pipeline_enabled()
            && sweeps.len() > 1
            && self.run_coalesced_pipelined(
                slices,
                &plans,
                &sweeps,
                &mut final_logits,
                &mut captured,
            )?;
        for sw in sweeps.iter().filter(|_| !pipelined) {
            let sub: Vec<SeqExecutionSlice> = sw
                .pieces
                .iter()
                .map(|pc| {
                    let p = &slices[pc.member];
                    let plan = &plans[pc.member];
                    let cp = plan.checkpoint_at[pc.chunk];
                    SeqExecutionSlice {
                        seq_id: p.seq_id,
                        slot_id: p.slot_id,
                        tokens: p.tokens[pc.lo..pc.hi].to_vec(),
                        start_pos: p.start_pos + pc.lo,
                        page_table: p.page_table.clone(),
                        checkpoint_lengths: cp.into_iter().collect(),
                        compute_final_logits: pc.chunk + 1 == plan.ranges.len()
                            && p.compute_final_logits,
                        image_spans: Vec::new(),
                        image_embeds: Vec::new(),
                        park_checkpoint: p.park_checkpoint.filter(|t| Some(t.prefix_len) == cp),
                    }
                })
                .collect();
            let (_dec, outs) = self.run_unified_step_chunk_with(
                VEGA_BATCH_PREFILL,
                &[],
                &sub,
                Some(sw.class_tokens as u32),
            )?;
            if outs.len() != sw.pieces.len() {
                return Err(VegaError::Internal(format!(
                    "coalesced sweep returned {} outputs for {} members",
                    outs.len(),
                    sw.pieces.len()
                )));
            }
            for (pc, out) in sw.pieces.iter().zip(outs) {
                if out.final_logits.is_some() {
                    final_logits[pc.member] = out.final_logits;
                }
                for ck in out.checkpoints {
                    captured[pc.member].insert(ck.prefix_len, ck);
                }
            }
        }

        slices
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let checkpoints = p
                    .checkpoint_lengths
                    .iter()
                    .map(|&len| {
                        captured[i].remove(&len).ok_or_else(|| {
                            VegaError::Internal(format!(
                                "missing captured checkpoint prefix_len={len} for seq {}",
                                p.seq_id
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(PrefillStepOutput {
                    seq_id: p.seq_id,
                    final_logits: final_logits[i].take(),
                    checkpoints,
                })
            })
            .collect()
    }
}

/// Sweep results of a pipelined coalesced batch, filled as sweeps retire.
struct CoOutputs<'a> {
    final_logits: &'a mut [Option<Vec<f32>>],
    captured: &'a mut [BTreeMap<usize, PrefillCheckpointCapture>],
    /// GPU Stage 0 / Stage 1 times summed over the sweeps (`None` once one was unreadable);
    /// recorded only with decode telemetry enabled.
    stage_ms: Option<[f64; 2]>,
}

impl HipStageBackend {
    /// Run `sweeps` pipelined across both GPUs: `S0[0]`, then for every sweep `k` the Stage 0
    /// checkpoint halves of `k`, `S0[k + 1]`, the retire of `S1[k - 1]` (mailbox, final logits,
    /// Stage 1 checkpoint halves) and `S1[k]`. Returns `false` (nothing launched) when a lane or a
    /// decode batch is in flight; the caller then runs the sweeps serially.
    fn run_coalesced_pipelined(
        &self,
        slices: &[SeqExecutionSlice],
        plans: &[SliceChunkPlan],
        sweeps: &[CoalescedSweep],
        final_logits: &mut [Option<Vec<f32>>],
        captured: &mut [BTreeMap<usize, PrefillCheckpointCapture>],
    ) -> Result<bool> {
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        let busy = st.prefill_lane.is_some()
            || st.bank_stage0_in_flight.iter().any(Option::is_some)
            || st.bank_stage1_in_flight.iter().any(Option::is_some);
        if busy {
            return Ok(false);
        }
        for p in slices {
            self.validate_park_target(st, p)?;
        }
        Self::flush_pending_stage0_rollbacks(st, true)?;
        Self::flush_pending_stage1_rollbacks(st, true)?;
        // Drain any prior async Stage 1 DFlash2 context update before Stage 1 is touched.
        st.stage1.compute_stream.sync()?;

        let members: Vec<CoMember> = slices
            .iter()
            .zip(plans)
            .map(|(p, plan)| {
                let tokens: Vec<u32> = p.tokens.iter().map(|t| t.as_u32()).collect();
                let mut prev = if p.start_pos == 0 {
                    [-1, -1]
                } else {
                    st.slot_prev_tokens[usize::from(p.slot_id.as_u16())]
                };
                let (mut prev_start, mut prev_end) = (Vec::new(), Vec::new());
                for &(lo, hi) in &plan.ranges {
                    prev_start.push(prev);
                    for &t in &tokens[lo..hi] {
                        prev = [prev[1], t as i32];
                    }
                    prev_end.push(prev);
                }
                CoMember {
                    page_table: p.page_table.iter().map(|pg| pg.as_u32()).collect(),
                    tokens,
                    prev_start,
                    prev_end,
                    df2_keep_from: p.tokens.len().saturating_sub(DFLASH2_RING_SLOTS),
                }
            })
            .collect();
        for p in slices {
            st.pending_verify[usize::from(p.slot_id.as_u16())] = None;
        }
        let has_ple = st.ple_reader.is_some() && st.stage0.step_bufs.ple_staging.is_some();
        let send_taps = st.dflash2.is_some() && st.stage1.step_bufs.stage0_tap_in.is_some();
        let metas: Vec<CoSweepMeta> = sweeps
            .iter()
            .map(|sw| CoSweepMeta::build(slices, plans, &members, sw, send_taps))
            .collect();
        let max_len = metas.iter().map(|m| m.total).max().unwrap_or(0);
        if max_len == 0 || max_len > self.max_batch_tokens {
            return Err(VegaError::InvalidLayout(format!(
                "coalesced sweep of {max_len} tokens outside 1..={}",
                self.max_batch_tokens
            )));
        }
        let sz = LaneBufSizes::new(st, max_len, self.vocab_size);
        if !st.lane_bufs.as_ref().is_some_and(|b| b.fits(sz)) {
            if let Some(mut old) = st.lane_bufs.take() {
                old.drain()?;
            }
            st.lane_bufs = Some(PrefillLaneBuffers::alloc(sz)?);
        }
        let mut bufs = st.lane_bufs.take().expect("allocated above");
        let started = Instant::now();
        let mut out = CoOutputs {
            final_logits,
            captured,
            stage_ms: st.decode_telemetry.is_some().then_some([0.0; 2]),
        };
        let res = self.co_run(st, &mut bufs, slices, &members, &metas, has_ple, &mut out);
        st.lane_bufs = Some(bufs);
        if let Err(e) = res {
            // No queued copy or kernel may still touch the members' slots or KV blocks once the
            // caller fails them.
            let _ = Self::lane_drain_streams(st);
            return Err(e);
        }
        if let Some([s0, s1]) = out.stage_ms {
            st.stats.coalesced_pipelined_batches += 1;
            st.stats.coalesced_pipelined_wall_ms += started.elapsed().as_secs_f64() * 1e3;
            st.stats.coalesced_pipelined_s0_ms += s0;
            st.stats.coalesced_pipelined_s1_ms += s1;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn co_run(
        &self,
        st: &mut HipState,
        bufs: &mut PrefillLaneBuffers,
        slices: &[SeqExecutionSlice],
        members: &[CoMember],
        metas: &[CoSweepMeta],
        has_ple: bool,
        out: &mut CoOutputs<'_>,
    ) -> Result<()> {
        let n = metas.len();
        self.co_stage0(st, bufs, members, metas, has_ple, 0)?;
        let mut unretired: Option<(usize, Vec<(usize, PipeCpHalf)>)> = None;
        for k in 0..n {
            // Stage 0 halves of sweep `k` before `S0[k + 1]` moves any member's Stage 0 state.
            let halves = self.co_capture_s0(st, bufs, slices, members, &metas[k])?;
            if k + 1 < n {
                self.co_stage0(st, bufs, members, metas, has_ple, k + 1)?;
            }
            if let Some((j, h)) = unretired.take() {
                self.co_retire_s1(st, bufs, slices, &metas[j], j, h, out)?;
            }
            self.co_stage1(st, bufs, slices, members, &metas[k], k, out)?;
            unretired = Some((k, halves));
        }
        if let Some((j, h)) = unretired.take() {
            self.co_retire_s1(st, bufs, slices, &metas[j], j, h, out)?;
        }
        bufs.drain()?;

        // Both stages succeeded for every sweep: commit the members' PLE n-gram windows.
        for (p, mem) in slices.iter().zip(members) {
            if let Some(&prev) = mem.prev_end.last() {
                st.slot_prev_tokens[usize::from(p.slot_id.as_u16())] = prev;
            }
        }
        st.stats.prefill_sweeps += n as u64;
        st.stats.prefill_tokens_total += metas.iter().map(|m| m.total as u64).sum::<u64>();
        for m in metas.iter().filter(|m| m.slot_ids.len() > 1) {
            st.stats.coalesced_multi_prompt_sweeps += 1;
            st.stats.coalesced_multi_prompt_tokens += m.total as u64;
        }
        Ok(())
    }

    /// Step parameters of a coalesced sweep: the lane's, plus one sequence per piece and (with
    /// several pieces) the shared kernel class and one row segment per piece.
    fn co_step_params(
        &self,
        rt: &mut StageRuntime,
        stage_id: u32,
        m: &CoSweepMeta,
        has_ple: bool,
    ) -> VegaStageStepParams {
        let out_rows = m.output_row_indices.len() as u32;
        let mut p = self.lane_step_params(rt, stage_id, m.total as u32, out_rows, has_ple);
        p.num_seqs = m.slot_ids.len() as u32;
        if m.seg_lens.len() > 1 {
            p.class_tokens = m.class_tokens;
            p.num_row_segments = m.seg_lens.len() as u32;
            p.row_segment_lens = m.seg_lens.as_ptr();
        }
        p
    }

    fn co_upload_meta(
        st: &mut HipState,
        bufs: &mut PrefillLaneBuffers,
        m: &CoSweepMeta,
        stage: StageId,
        k: usize,
    ) -> Result<()> {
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
            seq_offsets: &m.seq_offsets,
            seq_pos: &m.seq_pos,
            slot_ids: &m.slot_ids,
            compute_final_logits: &m.compute_final_logits,
            output_row_indices: &m.output_row_indices,
            page_table: &m.page_table,
            pt_offsets: &m.pt_offsets,
            token_ids: &m.token_ids,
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

    /// Queue `S0[k]` and its stage-link D2H into `link[k & 1]` on GPU 0's compute stream.
    fn co_stage0(
        &self,
        st: &mut HipState,
        bufs: &mut PrefillLaneBuffers,
        members: &[CoMember],
        metas: &[CoSweepMeta],
        has_ple: bool,
        k: usize,
    ) -> Result<()> {
        let m = &metas[k];
        let bank = k & 1;
        let n_embd = st.stage0.ctx.n_embd as usize;

        // 1. Layer 1 PLE rows of every piece (each member's n-gram window at its chunk start).
        if has_ple {
            wait_if(&mut bufs.ple_pending[bank], &bufs.ple_done[bank])?;
            let ple_bytes = m.total * PLE_TOKEN_BYTES;
            if let Some(ref ple_reader) = st.ple_reader {
                st.ple_offsets_scratch.clear();
                for pc in &m.pieces {
                    let mem = &members[pc.member];
                    let mut prev = mem.prev_start[pc.chunk];
                    for &t in &mem.tokens[pc.lo..pc.hi] {
                        ple_reader.push_token_offsets(t, prev, &mut st.ple_offsets_scratch)?;
                        prev = [prev[1], t as i32];
                    }
                }
                ple_reader.gather_batch_into(
                    &st.ple_offsets_scratch,
                    &mut bufs.ple[bank].as_mut_slice()[..ple_bytes],
                )?;
            }
            if let Some(ref mut ple_dev) = st.stage0.step_bufs.ple_staging {
                upload_slice_async(
                    ple_dev,
                    &bufs.ple[bank].as_slice()[..ple_bytes],
                    &st.stage0.compute_stream,
                )?;
            }
            bufs.ple_done[bank].record(&st.stage0.compute_stream)?;
            bufs.ple_pending[bank] = true;
        }

        // 2. Full step metadata, then `S0[k]`.
        Self::co_upload_meta(st, bufs, m, StageId::Stage0, k)?;
        let rc_d0 = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
        check_status("vegart_set_device(coalesced_s0)", rc_d0)?;
        let params0 = self.co_step_params(&mut st.stage0, 0, m, has_ple);
        let ctx0_ptr: *const c_void = (&st.stage0.ctx as *const VegaStageContext).cast();
        // SAFETY: Valid Stage 0 context; every pointer in `params0` targets fixed device buffers
        // or `m.seg_lens`, which outlives the call.
        if let Some(tel) = st.decode_telemetry.as_mut() {
            tel.pf_s0[k % PF_EVENT_BANKS][0].record(&st.stage0.compute_stream)?;
        }
        let rc0 =
            unsafe { vegart_stage0_forward(ctx0_ptr, &params0, st.stage0.compute_stream.raw()) };
        check_status("vegart_stage0_forward(coalesced)", rc0)?;
        if let Some(tel) = st.decode_telemetry.as_mut() {
            tel.pf_s0[k % PF_EVENT_BANKS][1].record(&st.stage0.compute_stream)?;
        }

        // 3. Stage link D2H right behind `S0[k]` into `link[bank]` once `S1[k - 2]`'s H2D read it.
        wait_if(&mut bufs.link_h2d_pending[bank], &bufs.link_h2d_done[bank])?;
        let (hidden_bytes, tap_bytes) = m.link_bytes(n_embd);
        let mbox_off = hidden_bytes + tap_bytes;
        if mbox_off + 4 > bufs.link[bank].len() {
            return Err(VegaError::CapacityExhausted(format!(
                "coalesced link payload {} B exceeds buffer {} B",
                mbox_off + 4,
                bufs.link[bank].len()
            )));
        }
        let link_ptr = bufs.link[bank].as_mut_ptr();
        // SAFETY: `link[bank]` holds `mbox_off + 4` bytes (checked above) and is untouched by the
        // host until `link_d2h_done[bank]` / `link_h2d_done[bank]` complete.
        let rc_h = unsafe {
            vegart_memcpy_async(
                link_ptr.cast(),
                st.stage0.step_bufs.hidden_io.as_device_ptr().cast(),
                hidden_bytes,
                VEGA_MEMCPY_D2H,
                st.stage0.compute_stream.raw(),
            )
        };
        check_status("coalesced_link_d2h", rc_h)?;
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
            check_status("coalesced_link_taps_d2h", rc_t)?;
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
        check_status("coalesced_mbox0_d2h", rc_m)?;
        bufs.link_d2h_done[bank].record(&st.stage0.compute_stream)?;
        st.stage0_async_work_pending = true;
        Ok(())
    }

    /// Stage 0 halves (and park copies) of the checkpoints ending in sweep `m`, copied on GPU 0's
    /// compute stream right behind `S0` of the sweep and read back before anything else is queued.
    fn co_capture_s0(
        &self,
        st: &mut HipState,
        bufs: &mut PrefillLaneBuffers,
        slices: &[SeqExecutionSlice],
        members: &[CoMember],
        m: &CoSweepMeta,
    ) -> Result<Vec<(usize, PipeCpHalf)>> {
        let mut halves = Vec::with_capacity(m.cps.len());
        for &(mi, chunk, cp_len) in &m.cps {
            let p = &slices[mi];
            let need = CpStageLayout::of(&st.stage0, StageId::Stage0).total_bytes();
            if bufs.cp0[0].len() < need {
                return Err(VegaError::CapacityExhausted(format!(
                    "lane checkpoint bank {} B < Stage 0 half {need} B",
                    bufs.cp0[0].len()
                )));
            }
            wait_if(&mut bufs.cp0_pending[0], &bufs.cp0_done[0])?;
            let rc_d0 = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
            check_status("vegart_set_device(coalesced_cp0)", rc_d0)?;
            // SAFETY: `cp0[0]` holds `need` bytes (checked above); the host reads it only after
            // `cp0_done[0]` (recorded below) completes and never writes it.
            let l0 = unsafe {
                queue_cp_stage_d2h(
                    &st.stage0,
                    StageId::Stage0,
                    p.slot_id,
                    bufs.cp0[0].as_mut_ptr(),
                    &st.stage0.compute_stream,
                )?
            };
            bufs.cp0_done[0].record(&st.stage0.compute_stream)?;
            bufs.cp0_pending[0] = true;
            st.stats.gdn_d2h_bytes += l0.gdn_bytes as u64;
            let park = p
                .park_checkpoint
                .filter(|t| t.prefix_len == cp_len)
                .map(|t| t.slot);
            let prev_toks = members[mi].prev_end[chunk];
            if let Some(dst) = park {
                park_stage_slot_d2d(st, StageId::Stage0, p.slot_id, dst)?;
                st.slot_prev_tokens[usize::from(dst.as_u16())] = prev_toks;
            }
            wait_if(&mut bufs.cp0_pending[0], &bufs.cp0_done[0])?;
            halves.push((
                mi,
                build_stage0_cp_half(
                    &l0,
                    st.stage1.gdn_bytes_per_slot,
                    st.stage0.ple_slot_hist.is_some(),
                    &bufs.cp0[0].as_slice()[..l0.total_bytes()],
                    CpTarget {
                        prefix_len: cp_len,
                        prev_toks,
                        park,
                    },
                    (self.gdn_snapshot_bytes, self.tap_snapshot_bytes),
                ),
            ));
        }
        Ok(halves)
    }

    /// `S0[k]`'s link payload landed: H2D it on GPU 1's compute stream, then `S1[k]`, its
    /// members' DFlash2 context updates and its mailbox D2H.
    #[allow(clippy::too_many_arguments)]
    fn co_stage1(
        &self,
        st: &mut HipState,
        bufs: &mut PrefillLaneBuffers,
        slices: &[SeqExecutionSlice],
        members: &[CoMember],
        m: &CoSweepMeta,
        k: usize,
        out: &mut CoOutputs<'_>,
    ) -> Result<()> {
        let bank = k & 1;
        let n_embd = st.stage0.ctx.n_embd as usize;
        bufs.link_d2h_done[bank].sync()?;
        if let (Some(acc), Some(tel)) = (out.stage_ms.as_mut(), st.decode_telemetry.as_ref()) {
            match DecodeTelemetry::pf_take(&tel.pf_s0, k).0 {
                Some(ms) => acc[0] += ms,
                None => out.stage_ms = None,
            }
        }
        let (hidden_bytes, tap_bytes) = m.link_bytes(n_embd);
        let mbox_off = hidden_bytes + tap_bytes;
        let mb = &bufs.link[bank].as_slice()[mbox_off..mbox_off + 4];
        let mbox0 = u32::from_le_bytes([mb[0], mb[1], mb[2], mb[3]]);
        check_status("stage0_device_mailbox(coalesced)", mbox0 as i32)?;

        let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(coalesced_h2d)", rc_d1)?;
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
        check_status("coalesced_link_h2d", rc_h)?;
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
                check_status("coalesced_link_taps_h2d", rc_t)?;
            }
        }
        bufs.link_h2d_done[bank].record(&st.stage1.compute_stream)?;
        bufs.link_h2d_pending[bank] = true;
        st.stats.stage_link_transfers += 1;

        Self::co_upload_meta(st, bufs, m, StageId::Stage1, k)?;
        let rc_d1b = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(coalesced_s1)", rc_d1b)?;
        let params1 = self.co_step_params(&mut st.stage1, 1, m, false);
        let ctx1_ptr: *const c_void = (&st.stage1.ctx as *const VegaStageContext).cast();
        // SAFETY: Valid Stage 1 context; every pointer in `params1` targets fixed device buffers
        // or `m.seg_lens`, which outlives the call.
        if let Some(tel) = st.decode_telemetry.as_mut() {
            tel.pf_s1[k % PF_EVENT_BANKS][0].record(&st.stage1.compute_stream)?;
        }
        let rc1 =
            unsafe { vegart_stage1_forward(ctx1_ptr, &params1, st.stage1.compute_stream.raw()) };
        check_status("vegart_stage1_forward(coalesced)", rc1)?;
        if let Some(tel) = st.decode_telemetry.as_mut() {
            tel.pf_s1[k % PF_EVENT_BANKS][1].record(&st.stage1.compute_stream)?;
        }
        if m.needs_taps {
            if let (Some(df2), Some(s0_taps)) = (&st.dflash2, &st.stage1.step_bufs.stage0_tap_in) {
                let df2_ptr: *const c_void = (&df2.ctx as *const VegaDFlash2Context).cast();
                for &CoPieceRows {
                    member: mi,
                    lo,
                    hi,
                    row0,
                    ..
                } in &m.pieces
                {
                    let upd_lo = lo.max(members[mi].df2_keep_from);
                    if upd_lo >= hi {
                        continue;
                    }
                    // SAFETY: Valid DFlash2 context and Stage 1 tap buffers holding this sweep.
                    let rc_u = unsafe {
                        vegart_dflash2_context_update(
                            df2_ptr,
                            slices[mi].slot_id.as_u16(),
                            (row0 + upd_lo - lo) as u32,
                            m.total as u32,
                            (hi - upd_lo) as u32,
                            (slices[mi].start_pos + upd_lo) as u32,
                            s0_taps.as_device_ptr(),
                            st.stage1.step_bufs.tap_out.as_device_ptr(),
                            st.stage1.compute_stream.raw(),
                        )
                    };
                    check_status("vegart_dflash2_context_update(coalesced)", rc_u)?;
                }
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
        check_status("coalesced_mbox1_d2h", rc_m)?;
        bufs.mbox1_done[bank].record(&st.stage1.compute_stream)?;
        Ok(())
    }

    /// Retire `S1[j]` (before `S1[j + 1]` is queued): check its mailbox, read its final logits
    /// rows, and complete every checkpoint ending in sweep `j` with its Stage 1 half.
    #[allow(clippy::too_many_arguments)]
    fn co_retire_s1(
        &self,
        st: &mut HipState,
        bufs: &mut PrefillLaneBuffers,
        slices: &[SeqExecutionSlice],
        m: &CoSweepMeta,
        j: usize,
        halves: Vec<(usize, PipeCpHalf)>,
        out: &mut CoOutputs<'_>,
    ) -> Result<()> {
        bufs.mbox1_done[j & 1].sync()?;
        let off = (j & 1) * 4;
        let mb = &bufs.mbox1.as_slice()[off..off + 4];
        let mbox1 = u32::from_le_bytes([mb[0], mb[1], mb[2], mb[3]]);
        check_status("stage1_device_mailbox(coalesced)", mbox1 as i32)?;
        if let (Some(acc), Some(tel)) = (out.stage_ms.as_mut(), st.decode_telemetry.as_ref()) {
            match DecodeTelemetry::pf_take(&tel.pf_s1, j).0 {
                Some(ms) => acc[1] += ms,
                None => out.stage_ms = None,
            }
        }
        self.live_prefill_sweeps.fetch_add(1, Ordering::Relaxed);
        self.live_prefill_tokens
            .fetch_add(m.total as u64, Ordering::Relaxed);

        let rows = m.logit_members.len();
        if rows > 0 {
            let vocab = self.vocab_size;
            let elems = rows * vocab;
            let logits_buf = st.stage1.step_bufs.logits_out.as_ref().ok_or_else(|| {
                VegaError::Internal("coalesced prefill needs Stage 1 logits_out".into())
            })?;
            let use_pinned = elems <= st.logits_pinned.len();
            let src: &[f32] = if use_pinned {
                download_range_sync(
                    logits_buf,
                    0,
                    &mut st.logits_pinned.as_mut_slice()[..elems],
                    &st.stage1.copy_d2h_stream,
                )?;
                &st.logits_pinned.as_slice()[..elems]
            } else {
                st.logits_host_buf.resize(elems, 0.0f32);
                download_range_sync(
                    logits_buf,
                    0,
                    &mut st.logits_host_buf[..elems],
                    &st.stage1.copy_d2h_stream,
                )?;
                &st.logits_host_buf[..elems]
            };
            for (r, &mi) in m.logit_members.iter().enumerate() {
                out.final_logits[mi] = Some(src[r * vocab..(r + 1) * vocab].to_vec());
            }
        }

        for (mi, half) in halves {
            let p = &slices[mi];
            let cp_len = half.prefix_len;
            let need = CpStageLayout::of(&st.stage1, StageId::Stage1).total_bytes();
            if bufs.cp1.len() < need {
                return Err(VegaError::CapacityExhausted(format!(
                    "lane checkpoint bank {} B < Stage 1 half {need} B",
                    bufs.cp1.len()
                )));
            }
            wait_if(&mut bufs.cp1_pending, &bufs.cp1_done)?;
            let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
            check_status("vegart_set_device(coalesced_cp1)", rc_d1)?;
            // SAFETY: `cp1` holds `need` bytes (checked above); the host reads it only after
            // `cp1_done` (recorded below) completes and never writes it.
            let l1 = unsafe {
                queue_cp_stage_d2h(
                    &st.stage1,
                    StageId::Stage1,
                    p.slot_id,
                    bufs.cp1.as_mut_ptr(),
                    &st.stage1.compute_stream,
                )?
            };
            bufs.cp1_done.record(&st.stage1.compute_stream)?;
            bufs.cp1_pending = true;
            st.stats.gdn_d2h_bytes += l1.gdn_bytes as u64;
            if let Some(dst) = p
                .park_checkpoint
                .filter(|t| t.prefix_len == cp_len)
                .map(|t| t.slot)
            {
                park_stage_slot_d2d(st, StageId::Stage1, p.slot_id, dst)?;
                st.stats.checkpoint_parks += 1;
            }
            wait_if(&mut bufs.cp1_pending, &bufs.cp1_done)?;
            let l0 = CpStageLayout::of(&st.stage0, StageId::Stage0);
            let cp = build_stage1_cp_full(
                &l0,
                &l1,
                &bufs.cp1.as_slice()[..l1.total_bytes()],
                half,
                self.gdn_snapshot_bytes,
                self.tap_snapshot_bytes,
            );
            out.captured[mi].insert(cp.prefix_len, cp);
        }
        Ok(())
    }
}
