use vegart_cache::{HiCache, L3_RESTORE_MIN_GAIN_TOKENS, L3ReadReadySignal, L3RestoreState, ParkKind, PrefixMatchResult};
use vegart_core::config::SchedulerConfig;
use vegart_core::{Result, SeqId, SlotId, VegaError};
use vegart_hip::StageBackend;

use crate::sequence::{FinishReason, InferenceRequest, L3RestoreWait, Sequence, SequencePhase};

/// Unified Longest-Prefix-Match (LPM) continuous-batching scheduler.
///
/// Manages waiting and active `Sequence`s across `1..=max_active_slots` with zero solo-vs-batch
/// split:
/// - Preempted sequences (suspended into pinned L2 RAM snapshots) resume with top priority once
///   L1 capacity opens.
/// - Cold waiting requests are prioritized by cached `(usable_radix_prefix_match + aging)` so
///   sibling prompts run together while their KV blocks are hot in L1 VRAM.
/// - Supports zero-loss L2-RAM preemption picking the active victim that immediately frees the
///   most exclusively-owned physical L1 blocks (`> 0`).
#[derive(Debug)]
pub struct LpmScheduler {
    cfg: SchedulerConfig,
    max_active_slots: u16,
    next_seq_id: u64,
    free_slots: Vec<SlotId>,
    waiting: Vec<Sequence>,
    active: Vec<Sequence>,
    /// Park the slots of finished sequences whose generation tip was cached from them.
    park_idle_slots: bool,
    /// Read L3 prefixes on the background reader (`SequencePhase::Restoring`) instead of on
    /// admission.
    async_l3_restore: bool,
    async_l3_min_gain_tokens: usize,
}

impl LpmScheduler {
    pub fn new(cfg: SchedulerConfig, max_active_slots: u16) -> Self {
        let mut free_slots = Vec::with_capacity(max_active_slots as usize);
        for s in (0..max_active_slots).rev() {
            free_slots.push(SlotId::new(s));
        }
        Self {
            cfg,
            max_active_slots,
            next_seq_id: 1,
            free_slots,
            waiting: Vec::new(),
            active: Vec::new(),
            park_idle_slots: false,
            async_l3_restore: true,
            async_l3_min_gain_tokens: L3_RESTORE_MIN_GAIN_TOKENS,
        }
    }

    /// Enable background L3 prefix restores (`CacheConfig::async_l3_restore`).
    pub fn with_async_l3_restore(mut self, enabled: bool) -> Self {
        self.async_l3_restore = enabled;
        self
    }

    pub fn with_async_l3_min_gain(mut self, tokens: usize) -> Self {
        self.async_l3_min_gain_tokens = tokens.max(L3_RESTORE_MIN_GAIN_TOKENS);
        self
    }

    // Use a request-local copy on both normal admission and asynchronous restore.
    fn checkpoint_policy(&self, cache: &HiCache, seq: &Sequence) -> vegart_cache::CheckpointPolicy {
        let mut policy = cache.policy();
        if seq.sampling.shared_prefix_hint && policy.penultimate_min_new_tokens.is_none() {
            policy.penultimate_min_new_tokens = self.cfg.hinted_boundary_min_tokens.filter(|&min| {
                seq.message_boundaries.iter().rev().nth(1).is_some_and(|&boundary| {
                    vegart_cache::checkpoint_policy::align_mid_prefill_to_page(boundary) >= min
                })
            });
        }
        policy
    }

    /// Waiting sequences whose L3 restore is still in flight.
    pub fn restoring_len(&self) -> usize {
        self.waiting
            .iter()
            .filter(|s| s.phase == SequencePhase::Restoring)
            .count()
    }

    /// Snapshot only short text restores whose results have not yet been
    /// collected. The actor owns the queue throughout this device prefill.
    pub(crate) fn short_l3_ready_hints<'a>(
        &'a self, cache: &'a HiCache, limit: usize,
    ) -> Vec<(&'a Sequence, &'a L3ReadReadySignal)> {
        self.waiting.iter().filter_map(|seq| {
            if seq.has_images || seq.is_cancelled() {
                return None;
            }
            let wait = seq.l3_restore?;
            let signal = cache.l3_short_ready_signal(wait.ticket, seq.prompt_len(), limit)?;
            Some((seq, signal))
        }).collect()
    }

    /// `true` when every waiting sequence is blocked on a background L3 read that has not
    /// finished yet: admission has nothing to do (and must not drain the decode pipeline).
    pub fn all_waiting_on_l3_reads(&self, hicache: &HiCache) -> bool {
        !self.waiting.is_empty()
            && self.waiting.iter().all(|s| {
                s.l3_restore
                    .is_some_and(|w| hicache.l3_restore_state(w.ticket) == L3RestoreState::Pending)
            })
    }

    /// Nothing runs except background L3 reads (the engine may sleep briefly instead of spinning).
    pub fn only_waiting_on_l3_reads(&self, hicache: &HiCache) -> bool {
        self.active.is_empty() && self.all_waiting_on_l3_reads(hicache)
    }

    /// Enable zero-VRAM idle-slot GDN parking (`CacheConfig::park_idle_slots`).
    pub fn with_slot_parking(mut self, enabled: bool) -> Self {
        self.park_idle_slots = enabled;
        self
    }

    /// Take a free slot for a sequence that will overwrite its state: the topmost unparked slot,
    /// else the least recently parked one, whose parked entry is invalidated first.
    fn take_free_slot(&mut self, hicache: &mut HiCache) -> Option<SlotId> {
        let i = hicache.parked_slots().pick_free_slot(&self.free_slots)?;
        let slot = self.free_slots.remove(i);
        hicache.invalidate_parked_slot(slot);
        Some(slot)
    }

    /// Pick a free slot (not in `exclude`) to receive a device-to-device checkpoint park, by the
    /// same victim order as admissions, and drop its current parked entry (it is about to be
    /// overwritten). The slot stays in the free list: nothing is admitted while a prefill runs.
    pub fn reserve_park_slot(
        &mut self,
        hicache: &mut HiCache,
        exclude: &[SlotId],
    ) -> Option<SlotId> {
        if !self.park_idle_slots {
            return None;
        }
        let i = hicache
            .parked_slots()
            .pick_free_slot_excluding(&self.free_slots, exclude)?;
        let slot = self.free_slots[i];
        hicache.invalidate_parked_slot(slot);
        Some(slot)
    }

    /// Take `slot` out of the free list (a parked hit); `None` when it is not free.
    fn take_specific_free_slot(&mut self, slot: SlotId) -> Option<SlotId> {
        let i = self.free_slots.iter().position(|&s| s == slot)?;
        Some(self.free_slots.remove(i))
    }

    pub fn max_active_slots(&self) -> u16 {
        self.max_active_slots
    }

    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    pub fn free_slot_count(&self) -> usize {
        self.free_slots.len()
    }

    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.active.is_empty()
    }

    pub fn has_active_images(&self) -> bool {
        self.active.iter().any(|s| s.has_images) || self.waiting.iter().any(|s| s.has_images)
    }

    pub fn active_sequences(&self) -> &[Sequence] {
        &self.active
    }

    pub fn active_sequences_mut(&mut self) -> &mut [Sequence] {
        &mut self.active
    }

    pub fn enqueue(&mut self, req: InferenceRequest) -> Result<SeqId> {
        self.enqueue_at(req, std::time::Instant::now())
    }

    pub(crate) fn enqueue_at(&mut self, req: InferenceRequest, enqueued_at: std::time::Instant) -> Result<SeqId> {
        if req.prompt_tokens.is_empty() {
            return Err(VegaError::InvalidRequest(
                "prompt_tokens must contain at least 1 token".into(),
            ));
        }
        req.sampling.validate()?;
        if self.waiting.len() >= self.cfg.max_waiting_requests {
            return Err(VegaError::CapacityExhausted(format!(
                "waiting queue full ({}/{})",
                self.waiting.len(),
                self.cfg.max_waiting_requests
            )));
        }
        let seq_id = SeqId::new(self.next_seq_id);
        self.next_seq_id += 1;
        let mut seq = Sequence::from_request(seq_id, req);
        seq.engine_queue_us = seq.submitted_at.saturating_duration_since(enqueued_at).as_micros() as u64;
        self.waiting.push(seq);
        Ok(seq_id)
    }

    /// Reap cancelled or finished sequences from both waiting and active queues, immediately
    /// releasing their `SlotId`s, L1 CoW `BlockId` pins, and any suspended L2 preemption handles.
    pub fn reap_finished_and_cancelled(&mut self, hicache: &mut HiCache) -> Result<usize> {
        let mut reaped = 0usize;
        let mut first_err: Option<VegaError> = None;

        // Reap cancelled waiting sequences (discarding any L2 preemption snapshot cleanly!)
        let mut i = self.waiting.len();
        while i > 0 {
            i -= 1;
            if self.waiting[i].is_cancelled() {
                let mut seq = self.waiting.remove(i);
                if let Some(h) = seq.preempt_handle.take() {
                    hicache.discard_preempted(h);
                }
                if let Some(w) = seq.l3_restore.take() {
                    hicache.cancel_l3_restore(w.ticket);
                }
                seq.emit_finished(FinishReason::Cancelled);
                reaped += 1;
            }
        }

        // Reap finished or cancelled active sequences safely one by one
        let mut j = self.active.len();
        while j > 0 {
            j -= 1;
            let done = matches!(self.active[j].phase, SequencePhase::Finished(_));
            if done || self.active[j].is_cancelled() {
                if !done {
                    self.active[j].emit_finished(FinishReason::Cancelled);
                }
                if !self.active[j].blocks.is_empty() {
                    let blks = std::mem::take(&mut self.active[j].blocks);
                    if let Err(e) = hicache.release_sequence_blocks(&blks) {
                        self.active[j].blocks = blks;
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        continue;
                    }
                }
                let mut seq = self.active.remove(j);
                if let Some(h) = seq.preempt_handle.take() {
                    hicache.discard_preempted(h);
                }
                if let Some(slot) = seq.slot_id.take() {
                    // A slot whose live state was just captured as the cached generation tip
                    // keeps that state while free: park it for a zero-H2D follow-up turn.
                    let tip = seq.parkable_tip.take().filter(|_| {
                        self.park_idle_slots
                            && matches!(
                                seq.phase,
                                SequencePhase::Finished(
                                    FinishReason::Stop
                                        | FinishReason::Length
                                        | FinishReason::GrammarStop
                                )
                            )
                    });
                    match tip {
                        Some((node, cp)) => {
                            hicache.park_slot(slot, node, cp, ParkKind::GenerationTip);
                        }
                        None => {
                            hicache.invalidate_parked_slot(slot);
                        }
                    }
                    self.free_slots.push(slot);
                }
                reaped += 1;
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(reaped)
    }

    /// Zero-loss L2-RAM preemption: choose the active victim holding the most exclusively-owned
    /// physical L1 blocks (`> 0`, NEVER picking a 0-block sequence!), preferring unfinished
    /// `Prefilling` sequences before `Decoding` sequences (tie-break newest `seq_id` so the
    /// oldest sequence finishes first!), spill its state cleanly to L2 RAM, release its L1 pins
    /// and `SlotId`, and return it to `waiting`.
    pub fn preempt_best_victim_to_l2(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        exclude_seq_id: Option<SeqId>,
    ) -> Result<bool> {
        let victim_idx = self
            .active
            .iter()
            .enumerate()
            .filter_map(|(idx, seq)| {
                if Some(seq.seq_id) == exclude_seq_id {
                    return None;
                }
                if !matches!(
                    seq.phase,
                    SequencePhase::Prefilling | SequencePhase::Decoding
                ) {
                    return None;
                }
                let exclusive = hicache.count_exclusively_owned_l1_blocks(&seq.blocks);
                if exclusive == 0 {
                    return None;
                }
                // Higher key = preferred victim:
                // 1) Prefilling (1) before Decoding (0)
                // 2) More exclusively-owned physical L1 blocks freed immediately
                // 3) Newest `seq_id` (LIFO so oldest request finishes without thrashing!)
                let is_prefill = u8::from(seq.phase == SequencePhase::Prefilling);
                Some((idx, (is_prefill, exclusive, seq.seq_id)))
            })
            .max_by_key(|&(_, score)| score)
            .map(|(idx, _)| idx);

        let Some(v_idx) = victim_idx else {
            return Ok(false);
        };

        let slot = self.active[v_idx]
            .slot_id
            .expect("active victim owns a slot");
        let valid_len = self.active[v_idx].kv_populated_len();
        match hicache.preempt_sequence_to_l2(
            backend,
            slot,
            &self.active[v_idx].blocks,
            valid_len,
        ) {
            Ok(handle) => {
                let mut seq = self.active.remove(v_idx);
                let prev_phase = seq.phase;
                seq.blocks.clear();
                let _ = seq.sync_page_table();
                if let Some(s) = seq.slot_id.take() {
                    hicache.invalidate_parked_slot(s);
                    self.free_slots.push(s);
                }
                seq.preempt_handle = Some(handle);
                seq.preempt_resume_phase = Some(prev_phase);
                seq.preempt_count = seq.preempt_count.saturating_add(1);
                seq.phase = SequencePhase::Waiting;
                self.waiting.push(seq);
                Ok(true)
            }
            Err(VegaError::CapacityExhausted(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Fail all queued and active image sequences with `msg` (scoping vision errors to image
    /// requests so text inference continues uninterrupted).
    pub fn fail_image_sequences(&mut self, msg: &str) {
        for seq in &mut self.waiting {
            if seq.has_images {
                seq.emit_error(msg.to_string());
                seq.cancel_flag
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
        for seq in &mut self.active {
            if seq.has_images {
                seq.emit_error(msg.to_string());
            }
        }
    }

    /// Cancel and reap every waiting and active sequence cleanly on engine shutdown.
    pub fn cancel_and_reap_all(&mut self, hicache: &mut HiCache) -> Result<usize> {
        for seq in &mut self.waiting {
            seq.cancel_flag
                .store(true, std::sync::atomic::Ordering::Release);
        }
        for seq in &mut self.active {
            seq.cancel_flag
                .store(true, std::sync::atomic::Ordering::Release);
        }
        self.reap_finished_and_cancelled(hicache)
    }

    /// Admit waiting sequences (resuming L2-preempted sequences first, then LPM-ordered cold
    /// sequences with anti-starvation aging) into available execution slots.
    pub fn admit_waiting(
        &mut self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
    ) -> Result<usize> {
        if self.waiting.is_empty() || self.free_slots.is_empty() {
            for seq in &mut self.waiting {
                seq.waiting_steps += 1;
            }
            return Ok(0);
        }

        if self.park_idle_slots {
            hicache.prune_parked_slots();
        }
        let radix_gen = hicache.radix_generation();
        let aging = self.cfg.lpm_aging_tokens_per_step;

        // Priority tuple (higher is admitted first, tie-break oldest `seq_id`):
        //   tier 2 = preempted Decoding sequence
        //   tier 1 = preempted Prefilling sequence
        //   tier 0 = new waiting sequence ordered by cached `(usable_lpm + aging)`
        let mut scored: Vec<(usize, u8, usize, SeqId)> = self
            .waiting
            .iter_mut()
            .enumerate()
            .map(|(idx, seq)| {
                if seq.preempt_handle.is_some() {
                    let tier = match seq.preempt_resume_phase {
                        Some(SequencePhase::Decoding) => 2,
                        _ => 1,
                    };
                    return (idx, tier, usize::MAX, seq.seq_id);
                }
                let lpm = match seq.cached_lpm_score {
                    Some((cached_gen, cached)) if cached_gen == radix_gen => cached,
                    _ => {
                        let s = hicache.peek_lpm_score(&seq.atoms);
                        seq.cached_lpm_score = Some((radix_gen, s));
                        s
                    }
                };
                let score = lpm.saturating_add(seq.waiting_steps.saturating_mul(aging));
                (idx, 0, score, seq.seq_id)
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        let mut old: Vec<Option<Sequence>> = self.waiting.drain(..).map(Some).collect();
        for (idx, _, _, _) in scored {
            self.waiting.push(old[idx].take().unwrap());
        }

        let mut admitted = 0usize;
        let mut deferred = Vec::new();
        let queue = std::mem::take(&mut self.waiting);
        // Background reads already started: each will need one slot when it lands, so start new
        // ones only while free slots outnumber them.
        let mut restoring = queue
            .iter()
            .filter(|s| s.phase == SequencePhase::Restoring)
            .count();

        for mut seq in queue {
            if let Some(wait) = seq.l3_restore {
                match hicache.l3_restore_state(wait.ticket) {
                    L3RestoreState::Pending => {
                        deferred.push(seq);
                        continue;
                    }
                    L3RestoreState::Failed => {
                        // Miss / corrupt / evicted: admit from the radix match or cold below.
                        hicache.cancel_l3_restore(wait.ticket);
                        seq.l3_restore = None;
                        seq.skip_l3 = true;
                        seq.phase = SequencePhase::Waiting;
                        restoring = restoring.saturating_sub(1);
                    }
                    L3RestoreState::Ready => {
                        if self.free_slots.is_empty() {
                            deferred.push(seq);
                            continue;
                        }
                        let slot = self
                            .take_free_slot(hicache)
                            .expect("free_slots checked non-empty");
                        match hicache.complete_l3_restore(backend, slot, wait.ticket, &seq.atoms) {
                            Ok(Some(restored)) => {
                                restoring = restoring.saturating_sub(1);
                                seq.l3_restore = None;
                                let checkpoints = self.checkpoint_policy(hicache, &seq).plan_checkpoints_detailed(
                                    seq.prompt_len(),
                                    restored.restored_len,
                                    &seq.message_boundaries,
                                    wait.fork_point,
                                );
                                Self::activate(&mut seq, slot, restored, checkpoints, wait.fork_point);
                                seq.l3_activated_at = Some(std::time::Instant::now());
                                hicache.record_l3_request_queue(
                                    wait.started_at.saturating_duration_since(seq.submitted_at),
                                    seq.engine_queue_us,
                                );
                                self.active.push(seq);
                                admitted += 1;
                                continue;
                            }
                            Ok(None) => {
                                // Unusable data: fall through to the radix / cold path below.
                                self.free_slots.push(slot);
                                restoring = restoring.saturating_sub(1);
                                seq.l3_restore = None;
                                seq.skip_l3 = true;
                                seq.phase = SequencePhase::Waiting;
                            }
                            Err(VegaError::CapacityExhausted(_)) => {
                                self.free_slots.push(slot);
                                seq.waiting_steps += 1;
                                deferred.push(seq);
                                continue;
                            }
                            Err(e) => {
                                self.free_slots.push(slot);
                                hicache.cancel_l3_restore(wait.ticket);
                                seq.l3_restore = None;
                                seq.emit_error(e.to_string());
                                continue;
                            }
                        }
                    }
                }
            }

            if self.free_slots.is_empty() {
                seq.waiting_steps += 1;
                deferred.push(seq);
                continue;
            }

            // Resume L2-preempted sequence seamlessly with zero state loss!
            if let Some(handle) = seq.preempt_handle {
                let slot = self
                    .take_free_slot(hicache)
                    .expect("free_slots checked non-empty");
                match hicache.restore_preempted_from_l2(backend, slot, handle) {
                    Ok(blocks) => {
                        seq.slot_id = Some(slot);
                        seq.blocks = blocks;
                        let _ = seq.sync_page_table();
                        seq.preempt_handle = None;
                        seq.phase = seq
                            .preempt_resume_phase
                            .take()
                            .unwrap_or(SequencePhase::Prefilling);
                        self.active.push(seq);
                        admitted += 1;
                    }
                    Err(VegaError::CapacityExhausted(_)) => {
                        self.free_slots.push(slot);
                        seq.waiting_steps += 1;
                        deferred.push(seq);
                    }
                    Err(e) => {
                        self.free_slots.push(slot);
                        hicache.discard_preempted(handle);
                        seq.preempt_handle = None;
                        seq.emit_error(e.to_string());
                    }
                }
                continue;
            }

            // Decode-first admission guard: if L1 has zero free blocks and active decoders + at
            // least one prefiller are already competing for L1, defer piling up extra cold
            // prefillers until L1 headroom opens.
            let active_decoders = self
                .active
                .iter()
                .filter(|s| s.phase == SequencePhase::Decoding)
                .count();
            let active_prefillers = self
                .active
                .iter()
                .filter(|s| s.phase == SequencePhase::Prefilling)
                .count();
            if active_decoders > 0 && active_prefillers > 0 && hicache.l1_free_blocks() == 0 {
                seq.waiting_steps += 1;
                deferred.push(seq);
                continue;
            }

            let full_match = hicache.match_prefix(&seq.atoms, false);
            // A deeper L3 prefix worth waiting for is read in the background: the sequence waits
            // in `Restoring` (no slot, no L1 blocks) while decoders keep running. Within one block
            // of the in-memory match, restore from L1/L2 right away instead.
            if self.async_l3_restore
                && !seq.skip_l3
                && full_match.l3_gain() >= self.async_l3_min_gain_tokens
            {
                if self.free_slots.len() <= restoring {
                    // Every free slot is spoken for by a read in flight: wait for one.
                    seq.waiting_steps += 1;
                    deferred.push(seq);
                    continue;
                }
                if let Some(ticket) = hicache.begin_l3_restore(backend, &full_match) {
                    seq.l3_restore = Some(L3RestoreWait {
                        ticket,
                        fork_point: full_match.fork_point,
                        started_at: hicache.l3_restore_started_at(ticket).expect("new restore ticket"),
                    });
                    seq.phase = SequencePhase::Restoring;
                    restoring += 1;
                    deferred.push(seq);
                    continue;
                }
            }
            // Async mode never reads L3 on the engine thread: the gain was under one block, the
            // read failed earlier, or the key vanished.
            let prefix_match: PrefixMatchResult = if self.async_l3_restore || seq.skip_l3 {
                full_match.without_l3()
            } else {
                full_match
            };
            // Zero-VRAM parked hit: the free slot already holds exactly this checkpoint's state.
            let parked_slot = if self.park_idle_slots {
                hicache
                    .parked_slot_for(&prefix_match)
                    .and_then(|s| self.take_specific_free_slot(s))
            } else {
                None
            };
            let slot = match parked_slot {
                Some(s) => s,
                None => self
                    .take_free_slot(hicache)
                    .expect("free_slots checked non-empty"),
            };
            let restore_res = if parked_slot.is_some() {
                hicache.restore_prefix_parked(backend, slot, &seq.atoms, &prefix_match)
            } else {
                hicache.restore_prefix(backend, slot, &seq.atoms, &prefix_match)
            };
            match restore_res {
                Ok(restored) => {
                    let checkpoints = self.checkpoint_policy(hicache, &seq).plan_checkpoints_detailed(
                        seq.prompt_len(),
                        restored.restored_len,
                        &seq.message_boundaries,
                        prefix_match.fork_point,
                    );
                    Self::activate(&mut seq, slot, restored, checkpoints, prefix_match.fork_point);
                    self.active.push(seq);
                    admitted += 1;
                }
                Err(VegaError::CapacityExhausted(_)) => {
                    self.free_slots.push(slot);
                    seq.waiting_steps += 1;
                    deferred.push(seq);
                }
                Err(e) => {
                    self.free_slots.push(slot);
                    seq.emit_error(e.to_string());
                }
            }
        }

        self.waiting = deferred;
        Ok(admitted)
    }

    /// Wire a restored prefix into `seq` and move it to `Prefilling` on `slot`.
    fn activate(
        seq: &mut Sequence,
        slot: SlotId,
        restored: vegart_cache::RestoredPrefix,
        checkpoints: Vec<vegart_cache::PlannedCheckpoint>,
        fork_point: Option<usize>,
    ) {
        seq.slot_id = Some(slot);
        seq.blocks = restored.blocks;
        let _ = seq.sync_page_table();
        seq.restored_prefix_len = restored.restored_len;
        seq.prefill_cursor = restored.restored_len;
        seq.cache_tier = restored.tier;
        seq.warm_taps_restored = restored.warm_taps_restored;
        seq.planned_checkpoints = checkpoints;
        seq.fork_point = fork_point;
        seq.phase = SequencePhase::Prefilling;
    }

    pub fn active_block_slices(&self) -> Vec<&[vegart_core::BlockId]> {
        self.active.iter().map(|s| s.blocks.as_slice()).collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use tokio::sync::mpsc;
    use vegart_cache::{HiCacheConfig, L2RamConfig};
    use vegart_core::sampling::SamplingParams;
    use vegart_core::{ReqId, TokenId};
    use vegart_hip::{MockBackendConfig, MockStageBackend};

    use super::*;

    fn mk_req(id: u64, tokens: Vec<u32>) -> InferenceRequest {
        let (tx, _rx) = mpsc::unbounded_channel();
        InferenceRequest {
            req_id: ReqId(id),
            prompt_tokens: tokens.into_iter().map(TokenId::new).collect(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(4),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        }
    }

    #[test]
    fn short_l3_hints_exclude_long_image_cancelled_and_collected_reads() {
        let dir = tempfile::tempdir().unwrap();
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let cfg = HiCacheConfig {
            l1_block_capacity: 64,
            l3_dir: Some(dir.path().into()),
            ..HiCacheConfig::default()
        };
        let prefix: Vec<u32> = (1..=128).collect();
        let tokens: Vec<TokenId> = prefix.iter().copied().map(TokenId::new).collect();
        let atoms = vegart_core::PrefixAtom::build_sequence(&tokens, &[]);
        {
            let mut cache = HiCache::new(cfg.clone()).unwrap();
            let mut blocks = Vec::new();
            cache.ensure_sequence_blocks_for_append(&backend, &mut blocks, 0, tokens.len()).unwrap();
            cache.insert_checkpoint(
                &backend, &atoms, &blocks,
                vec![0; backend.gdn_snapshot_bytes()], vec![0; backend.tap_snapshot_bytes()],
                false, true,
            ).unwrap();
            cache.release_sequence_blocks(&blocks).unwrap();
            cache.flush_l3();
        }

        let mut cache = HiCache::new(cfg).unwrap();
        cache.configure_l3_ready_yield(true);
        cache.l3().unwrap().set_read_delay_for_tests(std::time::Duration::from_millis(50));
        let mut scheduler = LpmScheduler::new(SchedulerConfig::default(), 4);
        let mut short = prefix.clone();
        short.extend(vec![3; 8]);
        let mut long = prefix.clone();
        long.extend(vec![4; 129]);
        let (short_tx, _short_rx) = mpsc::unbounded_channel();
        let (long_tx, _long_rx) = mpsc::unbounded_channel();
        let (image_tx, _image_rx) = mpsc::unbounded_channel();
        let mut short_req = mk_req(1, short.clone());
        short_req.event_tx = short_tx;
        let short_id = scheduler.enqueue(short_req).unwrap();
        let mut long_req = mk_req(2, long);
        long_req.event_tx = long_tx;
        scheduler.enqueue(long_req).unwrap();
        let mut image = mk_req(3, short);
        image.event_tx = image_tx;
        image.has_images = true;
        scheduler.enqueue(image).unwrap();

        assert_eq!(scheduler.admit_waiting(&backend, &mut cache).unwrap(), 0);
        let hints = scheduler.short_l3_ready_hints(&cache, 128);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0.seq_id, short_id);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !hints[0].1.is_ready() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        hints[0].0.cancel_flag.store(true, std::sync::atomic::Ordering::Release);
        assert!(hints[0].0.is_cancelled());
        drop(hints);
        assert!(scheduler.short_l3_ready_hints(&cache, 128).is_empty());
        cache.poll_l3();
        assert!(scheduler.short_l3_ready_hints(&cache, 128).is_empty());
        for seq in &scheduler.waiting {
            seq.cancel_flag.store(true, std::sync::atomic::Ordering::Release);
        }
        scheduler.reap_finished_and_cancelled(&mut cache).unwrap();
        cache.audit_invariants(&[]).unwrap();
    }

    #[test]
    fn queue_timestamp_includes_actor_command_wait() {
        let mut scheduler = LpmScheduler::new(SchedulerConfig::default(), 1);
        let queued_at = std::time::Instant::now() - std::time::Duration::from_secs(2);
        scheduler.enqueue_at(mk_req(1, vec![1, 2]), queued_at).unwrap();
        let seq = &scheduler.waiting[0];
        assert!(seq.engine_queue_us >= 2_000_000);
        assert!(seq.submitted_at >= queued_at);
    }

    #[test]
    fn shared_prefix_requires_hint_long_boundary_and_long_new_suffix() {
        let mut cfg = SchedulerConfig::default();
        let mut cache_cfg = HiCacheConfig::default();
        cache_cfg.policy.interior_message_boundaries = false;
        cache_cfg.policy.min_message_boundary_delta = 24;
        let cache = HiCache::new(cache_cfg).unwrap();
        let mut seq = Sequence::from_request(SeqId(1), mk_req(1, vec![1; 2220]));
        seq.message_boundaries = vec![39, 51, 2167, 2218];
        seq.sampling.shared_prefix_hint = true;
        let off = LpmScheduler::new(cfg.clone(), 8);
        assert!(off.checkpoint_policy(&cache, &seq).penultimate_min_new_tokens.is_none());
        cfg.hinted_boundary_min_tokens = Some(1024);
        let scheduler = LpmScheduler::new(cfg, 8);
        let captures = |s: &Sequence, restored| scheduler.checkpoint_policy(&cache, s)
            .plan_checkpoints_detailed(s.prompt_len(), restored, &s.message_boundaries, None)
            .iter().any(|p| p.prefix_len == 2164);
        assert!(captures(&seq, 0));
        assert!(captures(&seq, 1196));
        assert!(!captures(&seq, 1197));
        seq.sampling.shared_prefix_hint = false;
        assert!(!captures(&seq, 0));
        seq.sampling.shared_prefix_hint = true;
        seq.message_boundaries[2] = 900;
        assert!(scheduler.checkpoint_policy(&cache, &seq).penultimate_min_new_tokens.is_none());
        assert!(cache.policy().penultimate_min_new_tokens.is_none());
    }

    #[test]
    fn lpm_scheduler_prioritizes_cached_prefix_and_ages_cold_requests() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let mut hicache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 64,
            l2: L2RamConfig::default(),
            ..HiCacheConfig::default()
        })
        .unwrap();

        // Seed radix cache with prefix 1..=80
        let shared: Vec<TokenId> = (1..=80).map(TokenId::new).collect();
        let atoms = vegart_core::PrefixAtom::build_sequence(&shared, &[]);
        let mut blks = Vec::new();
        hicache
            .ensure_sequence_blocks_for_append(&backend, &mut blks, 0, shared.len())
            .unwrap();
        hicache
            .insert_checkpoint(
                &backend,
                &atoms,
                &blks,
                vec![0; backend.gdn_snapshot_bytes()],
                vec![0; backend.tap_snapshot_bytes()],
                false,
                false,
            )
            .unwrap();
        hicache.release_sequence_blocks(&blks).unwrap();

        // Only 1 active slot -> scheduler should pick the hot-prefix request over the earlier cold one!
        let mut sched = LpmScheduler::new(SchedulerConfig::default(), 1);
        let cold_seq = sched.enqueue(mk_req(1, (200..250).collect())).unwrap();
        let mut hot_prompt: Vec<u32> = (1..=80).collect();
        hot_prompt.extend(90..100);
        let hot_seq = sched.enqueue(mk_req(2, hot_prompt)).unwrap();

        let admitted = sched.admit_waiting(&backend, &mut hicache).unwrap();
        assert_eq!(admitted, 1);
        assert_eq!(sched.active_sequences()[0].seq_id, hot_seq);
        assert_eq!(sched.active_sequences()[0].restored_prefix_len, 80);
        assert_eq!(sched.waiting_len(), 1);
        assert_ne!(sched.active_sequences()[0].seq_id, cold_seq);
    }
}
