//! Native Nano 95B-A7B backend. Physical token records contain all local
//! attention keys/values and index keys, including the draft cache on stage 1.
//! No state from a rejected token participates in a shorter causal read.
mod device;
mod timing;
mod link;
use timing::{Kind, Timer};

use crate::backend::*;
use crate::{PinnedBuf, ffi};
use device::{Stage, Tower, Transfer};
use std::sync::{Arc, Mutex, MutexGuard};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use vegart_core::sampling::guard_no_nan_inf;
use vegart_core::{
    BlockId, EncodedImage, ImageSpanEmbed, PageId, PreparedImage, Result, RuntimeConfig, SlotId,
    StageId, TokenId, VegaError, VitGeometry,
};

const BATCH: usize = 128;
const ROW_WORDS: usize = 9;
const H: usize = 3072;
const VOCAB: usize = 262_144;
const TAP: usize = H * 4;
const GDP: usize = (24 * 128 * 64 + 3 * (3072 + 9216 + 4608)) * 4;
const STATE: [usize; 2] = [17 * GDP, 15 * GDP];
const STRIDE: [usize; 2] = [4 * 660, 4 * 660 + 1156];

#[derive(Debug, Default)]
struct Batch {
    // Fixed row header followed by consecutive per-sequence page tables.
    // Page offsets are word offsets in this same upload.
    table: Vec<u32>,
    rows: usize,
    images: Vec<f32>,
    end: usize,
    outputs: u32,
    slots: u64,
    verify: bool,
}
struct Span<'a> {
    slot: SlotId,
    pos: usize,
    tokens: &'a [TokenId],
    pages: &'a [PageId],
    images: &'a [ImageSpanEmbed],
    verify: bool,
    last: bool,
    draft_steps: usize,
}
impl Batch {
    fn append(&mut self, model: &NemoBackend, span: Span<'_>) -> Result<()> {
        let first = self.rows;
        let n = span.tokens.len();
        let slot = span.slot.as_usize();
        let end = span.pos.saturating_add(n.max(span.draft_steps));
        if n == 0
            || first + n > BATCH
            || (span.verify && n > 4)
            || slot >= usize::from(model.slots)
            || self.slots & (1 << slot) != 0
            || end > model.blocks as usize * 64
            || span.pages.len() < end.div_ceil(4)
        {
            return Err(VegaError::InvalidLayout(
                "invalid NemoChonk batch, slot or context range".into(),
            ));
        }
        self.slots |= 1 << slot;
        self.verify |= span.verify;
        if self.table.is_empty() {
            self.table.reserve(BATCH * ROW_WORDS + end.div_ceil(4));
            self.table.resize(BATCH * ROW_WORDS, 0);
        }
        let page_base = self.table.len();
        for page in &span.pages[..end.div_ceil(4)] {
            if page.as_u32() >= model.blocks * 16 {
                return Err(VegaError::InvalidLayout("page outside KV pool".into()));
            }
            self.table.push(page.as_u32());
        }
        self.end = self.end.max(end);
        for (i, &token) in span.tokens.iter().enumerate() {
            if token.as_usize() >= VOCAB {
                return Err(VegaError::InvalidRequest(format!(
                    "token {token} outside Tekken vocabulary"
                )));
            }
            let pos = span.pos + i;
            let mut image = u32::MAX;
            for embed in span.images {
                let Some(index) = pos.checked_sub(embed.meta.token_offset) else {
                    continue;
                };
                if index >= embed.meta.token_len() {
                    continue;
                }
                let values = embed
                    .embeddings
                    .get(index * H..(index + 1) * H)
                    .filter(|_| embed.out_dim as usize == H)
                    .ok_or_else(|| VegaError::InvalidLayout("invalid Pixtral image row".into()))?;
                image = (self.images.len() / H) as u32;
                self.images.extend_from_slice(values);
                break;
            }
            let output = if span.verify || (span.last && i + 1 == n) {
                self.outputs += 1;
                self.outputs - 1
            } else {
                u32::MAX
            };
            // Live state is bank 0. Only non-final verify rows need a rollback bank.
            let save = if span.verify && i + 1 < n {
                (i + 1) as u32
            } else {
                0
            };
            let row = self.rows * ROW_WORDS;
            self.table[row..row + ROW_WORDS].copy_from_slice(&[
                token.as_u32(),
                pos as u32,
                slot as u32,
                first as u32,
                n as u32,
                page_base as u32,
                image,
                output,
                save,
            ]);
            self.rows += 1;
        }
        Ok(())
    }
}

/// One decode group of the cross-step pipeline. Stage 0 holds at most one
/// group. Stage 1 rows, work and logits belong to one group from its launch
/// until collection. Each group owns the verify banks of its own slots.
#[derive(Debug)]
struct Staged {
    id: u64,
    batch: Batch,
    inputs: Vec<DecodeSeqInput>,
    stage1: bool,
}

#[derive(Debug)]
struct Inner {
    // Drop copy streams before the stage buffers they reference.
    link: Option<link::Link>,
    link_min_rows: usize,
    stages: [Stage; 2],
    bounce: PinnedBuf<f32>,
    greedy: device::Greedy,
    last_vision: crate::NanoTimings,
    stats: BackendStats,
    staged: Vec<Staged>,
    next_group: u64,
    // A Stage 0 rollback copy may still be queued behind another group.
    queued_rollback: bool,
}
impl Inner {
    fn idle(&self) -> Result<()> {
        if self.staged.is_empty() {
            Ok(())
        } else {
            Err(VegaError::Internal("Nano decode group still in flight".into()))
        }
    }

    /// Restore the live state of `slot` from verify bank `bank`. Stage 1 is
    /// idle after collection. On Stage 0 the copy is ordered behind a running
    /// group of other slots and before the next Stage 0 launch.
    fn queue_rollback(&mut self, slot: SlotId, bank: usize) -> Result<()> {
        let [a, z] = &mut self.stages;
        let base = slot.as_usize() * 4;
        self.queued_rollback = true;
        a.state.copy_async(&a.stream, (base + bank) * STATE[0], base * STATE[0], STATE[0])?;
        z.state.copy(&z.stream, (base + bank) * STATE[1], base * STATE[1], STATE[1])?;
        z.taps.copy(&z.stream, (slot.as_usize() * 5 + bank) * TAP, slot.as_usize() * 5 * TAP, TAP)
    }

    fn fence_rollbacks(&mut self) -> Result<()> {
        if self.queued_rollback {
            device::select(StageId::Stage0)?;
            self.stages[0].stream.sync()?;
            self.queued_rollback = false;
        }
        Ok(())
    }

    fn forward(&mut self, b: &Batch) -> Result<()> {
        self.stages[0].upload(b)?;
        self.stages[0].target(b)?;
        self.handoff(b)
    }

    fn handoff(&mut self, b: &Batch) -> Result<()> {
        let [a, z] = &mut self.stages;
        // Both paths order reuse on the stage streams. In particular a
        // direct copy following a buffered upload waits on the same stream.
        if let Some(link) = self.link.as_mut().filter(|_| b.rows >= self.link_min_rows) {
            link.transfer(a, z, b)?;
            self.stats.nemo_buffered_transfers += 1;
        } else {
            z.upload(b)?;
            let link = &mut self.bounce.as_mut_slice()[..b.rows * H * 4];
            let bytes = std::mem::size_of_val(link);
            a.timer.measure_blocking(&a.stream, Kind::Download, bytes, || {
                a.link.get(&a.stream, 0, link)
            })?;
            z.timer.measure_blocking(&z.stream, Kind::Upload, bytes, || {
                z.link.put(&z.stream, 0, link)
            })?;
        }
        self.stats.stage_link_transfers += 1;
        z.target(b)
    }

    fn collect_rows(
        &mut self, b: &Batch, dec: &[DecodeSeqInput], decode_rows: usize, pure_decode: bool,
        decoded: &mut Vec<DecodeSeqOutput>,
    ) -> Result<std::vec::IntoIter<Vec<f32>>> {
        // Prefill keeps its original dense outputs. A stochastic Nano
        // sweep may mix compact windows and full-logprob neighbours.
        let stochastic = decode_rows > 0 && pure_decode && dec.iter()
            .flat_map(|d| d.gpu_sample_rows.iter().flatten())
            .any(|r| r.nano_draw.is_some());
        // A dense neighbour must keep its exact logits without forcing an
        // otherwise eligible greedy sequence to download its entire window.
        fn greedy_window(d: &DecodeSeqInput) -> Option<&[GpuRowSampleRequest]> {
            d.gpu_sample_rows.as_deref().filter(|requests| {
                requests.len() == d.tokens.len()
                    && requests.iter().all(|r| {
                        r.temperature == 0.0 && !r.compute_logprob && r.draft.is_none()
                    })
            })
        }
        let greedy = decode_rows > 0 && pure_decode
            && dec.iter().any(|d| greedy_window(d).is_some());

        let mut ids = Vec::new().into_iter();
        let mut draws = Vec::new();
        let mut logits = if stochastic {
            let mut requests = Vec::with_capacity(decode_rows);
            for d in dec {
                let window = d.gpu_sample_rows.as_ref().filter(|rs| {
                    rs.len() == d.tokens.len() && rs.iter().all(|r| r.grammar_mask.is_none())
                });
                requests.extend((0..d.tokens.len()).map(|i| window.map(|rs| &rs[i])));
            }
            let Inner { greedy, stages, .. } = self;
            draws = greedy.draw(&mut stages[1], &requests)?;
            self.stats.nemo_sample_h2d_bytes += 7 * 4 * decode_rows as u64;
            self.stats.nemo_sample_d2h_bytes += 4 * (decode_rows as u64 + 1);
            Vec::new().into_iter()
        } else if greedy {
            let Inner { greedy, stages, stats, .. } = self;
            let z = &mut stages[1];
            let requests: Vec<_> = dec.iter().flat_map(|d| {
                let window = greedy_window(d);
                (0..d.tokens.len()).map(move |i| window.map(|rs| &rs[i]))
            }).collect();
            let masked = requests.iter().flatten().filter(|r| r.grammar_mask.is_some()).count();
            ids = greedy.select(z, &requests)?.into_iter();
            if masked != 0 {
                stats.nemo_grammar_rows += masked as u64;
                stats.nemo_grammar_h2d_bytes += (decode_rows * (VOCAB / 8)) as u64;
            }
            stats.nemo_greedy_rows += requests.iter().flatten().count() as u64;
            stats.nemo_greedy_batches += 1;
            stats.nemo_greedy_d2h_bytes += 4 * (decode_rows as u64 + 1);
            Vec::new().into_iter()
        } else {
            self.read_logits(0, b.outputs as usize)?.into_iter()
        };

        if !dec.is_empty() {
            self.stats.decode_sweeps += 1;
            self.stats.decode_tokens_total += decode_rows as u64;
            let mut offset = 0;
            for d in dec {
                let len = d.tokens.len();
                let (dense, sampled) = if stochastic {
                    let span = &draws[offset..offset + len];
                    let eligible = d.gpu_sample_rows.as_ref().is_some_and(|rs| {
                        rs.len() == len && rs.iter().all(|r| r.grammar_mask.is_none())
                    });
                    if eligible && !span.contains(&u32::MAX) {
                        self.stats.nemo_sample_rows += len as u64;
                        let samples = span.iter().map(|&id| GpuSampledRow {
                            token_id: TokenId::new(id), logprob: 0.0, verify_stats: None,
                        }).collect();
                        (Vec::new(), Some(samples))
                    } else {
                        self.stats.nemo_sample_fallbacks += u64::from(eligible);
                        (self.read_logits(offset, len)?, None)
                    }
                } else if greedy {
                    let samples: Vec<_> = ids.by_ref().take(len).collect();
                    if greedy_window(d).is_some() {
                        (Vec::new(), Some(samples))
                    } else {
                        (self.read_logits(offset, len)?, None)
                    }
                } else {
                    (logits.by_ref().take(len).collect(), None)
                };
                offset += len;
                decoded.push(DecodeSeqOutput {
                    seq_id: d.seq_id,
                    logits_per_token: dense,
                    gpu_sampled: sampled,
                    post_token_gdn: vec![],
                    post_token_taps: vec![],
                    post_token_tail_idx: vec![],
                });
            }
        }
        Ok(logits)
    }

    fn read_logits(&mut self, start: usize, rows: usize) -> Result<Vec<Vec<f32>>> {
        let z = &self.stages[1];
        let bounce = self.bounce.as_mut_slice();
        self.stats.nemo_logits_d2h_bytes += rows as u64 * VOCAB as u64 * 4;
        // No readback on an intermediate prompt tile: overlap S1[k] with
        // S0[k+1]. Otherwise reuse the now-idle pinned link buffer for a
        // whole verification window, not a blocking copy per vocabulary row.
        let mut logits = Vec::with_capacity(rows);
        while logits.len() < rows {
            let count = (rows - logits.len()).min(bounce.len() / VOCAB);
            let data = &mut bounce[..count * VOCAB];
            let wait_started = z.timer.enabled().then(Instant::now);
            z.logits.get(&z.stream, (start + logits.len()) * VOCAB * 4, data)?;
            if let Some(t) = wait_started {
                self.stats.nemo_logits_wait_us += t.elapsed().as_micros() as u64;
            }
            let host_started = z.timer.enabled().then(Instant::now);
            guard_no_nan_inf(data)?;
            logits.extend(data.chunks_exact(VOCAB).map(<[f32]>::to_vec));
            if let Some(t) = host_started {
                self.stats.nemo_logits_host_us += t.elapsed().as_micros() as u64;
            }
        }
        Ok(logits)
    }
    fn snapshot(&mut self, slot: SlotId, tap: bool) -> Result<Vec<u8>> {
        let mut data = vec![0u8; if tap { TAP } else { STATE.iter().sum() }];
        if tap {
            let z = &self.stages[1];
            z.taps
                .get(&z.stream, slot.as_usize() * 5 * TAP, &mut data)?;
        } else {
            let [a, z] = &self.stages;
            let (left, right) = data.split_at_mut(STATE[0]);
            let base = slot.as_usize() * 4;
            device::both(
                || a.state.get(&a.stream, base * STATE[0], left),
                || z.state.get(&z.stream, base * STATE[1], right),
            )?;
            self.stats.gdn_d2h_bytes += data.len() as u64;
        }
        Ok(data)
    }
    fn restore(&mut self, slot: SlotId, tap: bool, data: &[u8]) -> Result<()> {
        if data.len() != if tap { TAP } else { STATE.iter().sum() } {
            return Err(VegaError::InvalidLayout(
                "invalid Nano checkpoint byte count".into(),
            ));
        }
        if tap {
            let z = &mut self.stages[1];
            z.taps.put(&z.stream, slot.as_usize() * 5 * TAP, data)?;
        } else {
            let [a, z] = &mut self.stages;
            let (left, right) = data.split_at(STATE[0]);
            let base = slot.as_usize() * 4;
            device::both(
                || a.state.put(&a.stream, base * STATE[0], left),
                || z.state.put(&z.stream, base * STATE[1], right),
            )?;
            self.stats.gdn_h2d_bytes += data.len() as u64;
        }
        Ok(())
    }
    fn copy_state(&mut self, src: SlotId, bank: usize, dst: SlotId) -> Result<()> {
        for (s, len) in self.stages.iter_mut().zip(STATE) {
            s.state.copy(
                &s.stream,
                (src.as_usize() * 4 + bank) * len,
                dst.as_usize() * 4 * len,
                len,
            )?;
        }
        let z = &mut self.stages[1];
        z.taps.copy(
            &z.stream,
            (src.as_usize() * 5 + bank) * TAP,
            dst.as_usize() * 5 * TAP,
            TAP,
        )
    }
}

#[derive(Debug)]
struct VisionLane {
    tower: Tower,
    stream: Option<crate::HipStream>,
    timer: Timer,
}

impl VisionLane {
    fn stream(cfg: &RuntimeConfig) -> Result<Option<crate::HipStream>> {
        cfg.pipeline.nemo_parallel_vision
            .then(|| crate::HipStream::vision(cfg.pipeline.nemo_vision_cus)).transpose()
    }
}

#[derive(Debug)]
pub struct NemoBackend {
    vision: Mutex<VisionLane>,
    vision_epoch: AtomicU64,
    slots: u16,
    blocks: u32,
    inner: Mutex<Inner>,
    cross_step: AtomicBool,
}
impl NemoBackend {
    pub fn new(cfg: &RuntimeConfig) -> Result<Self> {
        cfg.validate()?;
        let (stages, tower, blocks) = device::load(cfg)?;
        let bounce = PinnedBuf::alloc_zeroed(BATCH * 4 * H)?;
        Ok(Self {
            slots: cfg.pipeline.max_active_slots,
            blocks,
            vision_epoch: AtomicU64::default(),
            vision: Mutex::new(VisionLane {
                tower, stream: VisionLane::stream(cfg)?,
                timer: Timer::new(cfg.pipeline.nemo_timings),
            }),
            inner: Mutex::new(Inner {
                link: cfg.pipeline.nemo_async_link.then(link::Link::new).transpose()?,
                link_min_rows: cfg.pipeline.nemo_async_link_min_rows,
                stages,
                bounce,
                greedy: device::Greedy::new()?,
                last_vision: crate::NanoTimings::default(),
                stats: BackendStats::default(),
                staged: Vec::new(),
                next_group: 0,
                queued_rollback: false,
            }),
            cross_step: AtomicBool::new(cfg.speculative.nemo_cross_step_pipeline),
        })
    }
    /// Switch kernel profiles between quiescent loopback trials without
    /// reloading weights. The serving API exposes no reconfiguration route.
    pub fn set_trial_profile(&self, cfg: &RuntimeConfig) -> Result<()> {
        self.quiesce()?;
        self.cross_step.store(cfg.speculative.nemo_cross_step_pipeline, Ordering::Release);
        let mut state = self.lock();
        state.link = cfg.pipeline.nemo_async_link.then(link::Link::new).transpose()?;
        state.link_min_rows = cfg.pipeline.nemo_async_link_min_rows;
        // A fresh trial must measure the first image as a cold load.
        let mut lane = self.vision.lock().expect("vision lock");
        lane.tower.scratch = None;
        lane.tower.tiled = cfg.pipeline.nemo_tiled_vision;
        lane.tower.resident = cfg.pipeline.nemo_resident_vision;
        lane.stream = VisionLane::stream(cfg)?;
        lane.timer = Timer::new(cfg.pipeline.nemo_timings);
        state.last_vision = crate::NanoTimings::default();
        state.stats.vision_loaded = false;
        state.stats.vision_vram_bytes = 0;
        state.stats.vision_resident_bytes = 0;
        for stage in &mut state.stages {
            stage.timer = Timer::new(cfg.pipeline.nemo_timings);
            stage.profile = device::profile(&cfg.pipeline);
            stage.use_graphs = cfg.pipeline.nemo_decode_graphs;
            stage.set_async_meta(cfg.pipeline.nemo_async_meta)?;
        }
        Ok(())
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .expect("NemoChonk execution lock poisoned")
    }

    fn append_decode(&self, batch: &mut Batch, inputs: &[DecodeSeqInput]) -> Result<()> {
        for d in inputs {
            batch.append(self, Span {
                slot: d.slot_id, pos: d.start_pos, tokens: &d.tokens, pages: &d.page_table,
                images: &[], verify: true, last: true, draft_steps: 0,
            })?;
        }
        Ok(())
    }

    fn execute(
        &self,
        dec: &[DecodeSeqInput],
        prefill: &[SeqExecutionSlice],
        mut interrupt: Option<&mut dyn FnMut(usize) -> bool>,
        labels: &[u32],
    ) -> Result<MixedBatchOutput> {
        let mut state = self.lock();
        state.idle()?;
        let mut decoded = Vec::with_capacity(dec.len());
        let mut prompts: Vec<_> = prefill
            .iter()
            .map(|p| PrefillStepOutput {
                seq_id: p.seq_id,
                final_logits: None,
                checkpoints: Vec::new(),
            })
            .collect();
        let mut done = vec![0; prefill.len()];
        let mut first = true;
        let mut pending_stage1 = false;
        // A short solo prompt otherwise spends half its wall time with one
        // device idle. Give both stages work without splitting decode rows or
        // breaking coalescing for multi-prompt batches.
        let capacity = match prefill {
            [p] if dec.is_empty() && p.tokens.len() <= 2 * BATCH => {
                p.tokens.len().div_ceil(3).next_multiple_of(16).max(32)
            }
            _ => BATCH,
        };
        let mut b = Batch::default();
        loop {
            b.table.clear();
            b.images.clear();
            b.rows = 0;
            b.end = 0;
            b.outputs = 0;
            b.slots = 0;
            b.verify = false;
            if first {
                self.append_decode(&mut b, dec)?;
            }
            let decode_rows = b.rows;
            let mut members = Vec::new();
            for (j, p) in prefill.iter().enumerate() {
                if b.rows == capacity {
                    break;
                }
                let off = done[j];
                if off == p.tokens.len() {
                    continue;
                }
                let pos = p
                    .start_pos
                    .checked_add(off)
                    .ok_or_else(|| VegaError::InvalidLayout("prefill position overflow".into()))?;
                let next = p
                    .checkpoint_lengths
                    .iter()
                    .copied()
                    .filter(|&v| v > pos)
                    .min()
                    .unwrap_or(usize::MAX);
                let n = (next - pos)
                    .min(capacity - b.rows)
                    .min(p.tokens.len() - off);
                done[j] += n;
                let last = done[j] == p.tokens.len() && p.compute_final_logits;
                b.append(
                    self,
                    Span {
                        slot: p.slot_id,
                        pos,
                        tokens: &p.tokens[off..off + n],
                        pages: &p.page_table,
                        images: &p.image_embeds,
                        verify: false,
                        last,
                        draft_steps: 0,
                    },
                )?;
                members.push((j, last, next == pos + n));
            }
            if b.rows == 0 {
                break;
            }
            state.forward(&b)?;
            let mut logits = if !labels.is_empty() && b.outputs != 0 {
                let Inner { greedy, stages, stats, .. } = &mut *state;
                let row = greedy.labels(&mut stages[1], labels)?;
                stats.nemo_label_h2d_bytes += 4 * labels.len() as u64;
                stats.nemo_label_d2h_bytes += 4 * (labels.len() as u64 + 1);
                vec![row].into_iter()
            } else {
                state.collect_rows(
                    &b, if first { dec } else { &[] }, decode_rows, members.is_empty(), &mut decoded,
                )?
            };
            pending_stage1 = b.outputs == 0;
            first = false;
            if members.is_empty() {
                break;
            }
            let rows = (b.rows - decode_rows) as u64;
            state.stats.prefill_sweeps += 1;
            state.stats.prefill_tokens_total += rows;
            if members.len() > 1 {
                state.stats.coalesced_multi_prompt_sweeps += 1;
                state.stats.coalesced_multi_prompt_tokens += rows;
            }
            if decode_rows > 0 {
                state.stats.mixed_batch_sweeps += 1;
                state.stats.mixed_decode_tokens += decode_rows as u64;
                state.stats.mixed_prefill_tokens += rows;
            }
            for (j, last, capture) in members {
                let p = &prefill[j];
                if last {
                    prompts[j].final_logits = logits.next();
                }
                if capture {
                    let prefix_len = p.start_pos + done[j];
                    let parked_slot = p
                        .park_checkpoint
                        .filter(|v| v.prefix_len == prefix_len)
                        .map(|v| v.slot);
                    if let Some(slot) = parked_slot {
                        if slot.as_u16() >= self.slots || b.slots & (1 << slot.as_usize()) != 0 {
                            return Err(VegaError::InvalidLayout("invalid parking slot".into()));
                        }
                        state.copy_state(p.slot_id, 0, slot)?;
                        state.stats.checkpoint_parks += 1;
                        state.stats.checkpoint_park_d2d_bytes +=
                            (self.gdn_snapshot_bytes() + TAP) as u64;
                    }
                    prompts[j].checkpoints.push(PrefillCheckpointCapture {
                        prefix_len,
                        parked_slot,
                        gdn_state: state.snapshot(p.slot_id, false)?,
                        tap_state: state.snapshot(p.slot_id, true)?,
                    });
                }
            }
            // Only execute_prefill_until supplies a callback, always for one
            // prompt. Keep completed checkpoint captures, then drain stage 1.
            if interrupt.as_mut().is_some_and(|stop| stop(done[0])) {
                state.stats.nemo_prefill_yields += 1;
                break;
            }
        }
        if pending_stage1 {
            state.stages[1].stream.sync()?;
        }
        Ok(MixedBatchOutput {
            decode_outputs: decoded,
            prefill_outputs: prompts,
        })
    }
}

impl StageBackend for NemoBackend {
    fn supports_nano_decode_policy(&self) -> bool {
        true
    }
    fn nano_vision_epoch(&self) -> Option<u64> {
        Some(self.vision_epoch.load(Ordering::Acquire))
    }
    fn nano_parallel_vision_active(&self) -> bool {
        // While the text batch owns Inner, only the parallel encoder can own
        // the vision lane. The encoder never waits for Inner while holding it.
        matches!(self.vision.try_lock(), Err(std::sync::TryLockError::WouldBlock))
    }
    fn supports_unmasked_gpu_greedy(&self) -> bool {
        true
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn max_slots(&self) -> u16 {
        self.slots
    }
    fn l1_block_capacity(&self) -> u32 {
        self.blocks
    }
    fn kv_block_bytes_stage(&self, s: StageId) -> usize {
        STRIDE[s.index()] * 64
    }
    fn idx_page_bytes(&self) -> usize {
        0
    } // Index keys are in each token, not a pooled page tail.
    fn gdn_snapshot_bytes(&self) -> usize {
        STATE.iter().sum()
    }
    fn tap_snapshot_bytes(&self) -> usize {
        TAP
    }
    fn quiesce(&self) -> Result<()> {
        let mut state = self.lock();
        state.stats.quiesce_calls += 1;
        let [a, b] = StageId::ALL.map(|s| {
            ffi::check_status("nemo_quiesce", unsafe {
                ffi::vegart_stage_quiesce(s.device_ordinal())
            })
        });
        // The runtime abandons every staged group after a quiesce.
        state.staged.clear();
        state.queued_rollback = false;
        a.and(b)
    }
    fn execute_prefill_batch(
        &self,
        slices: &[SeqExecutionSlice],
    ) -> Result<Vec<PrefillStepOutput>> {
        Ok(self.execute(&[], slices, None, &[])?.prefill_outputs)
    }
    fn execute_prefill_until(
        &self,
        slice: &SeqExecutionSlice,
        waiting: &dyn Fn() -> bool,
        labels: &[u32],
    ) -> Result<(usize, Vec<PrefillStepOutput>)> {
        self.execute_prefill_until_position(slice, &|_| waiting(), labels)
    }
    fn execute_prefill_until_position(
        &self,
        slice: &SeqExecutionSlice,
        waiting: &dyn Fn(usize) -> bool,
        labels: &[u32],
    ) -> Result<(usize, Vec<PrefillStepOutput>)> {
        let mut completed = slice.tokens.len();
        let mut stop = |count: usize| {
            if slice.tokens.len() - count < BATCH || !waiting(count) {
                return false;
            }
            completed = count;
            true
        };
        let result = self.execute(&[], std::slice::from_ref(slice), Some(&mut stop), labels)?;
        Ok((completed, result.prefill_outputs))
    }
    fn execute_decode_batch(&self, inputs: &[DecodeSeqInput]) -> Result<Vec<DecodeSeqOutput>> {
        Ok(self.execute(inputs, &[], None, &[])?.decode_outputs)
    }
    fn execute_decode_pipeline(&self, inputs: &[DecodeSeqInput]) -> Result<Vec<DecodeSeqOutput>> {
        if inputs.len() < 2 {
            return self.execute_decode_batch(inputs);
        }
        let (left, right) = inputs.split_at(inputs.len() / 2);
        let (mut a, mut b) = (Batch::default(), Batch::default());
        self.append_decode(&mut a, left)?;
        self.append_decode(&mut b, right)?;
        if a.slots & b.slots != 0 {
            return Err(VegaError::InvalidLayout("overlapping Nano pipeline slots".into()));
        }
        let mut state = self.lock();
        state.idle()?;
        let mut outputs = Vec::with_capacity(inputs.len());
        state.forward(&a)?;
        // The link upload has completed. S0 buffers can now be reused,
        // but S1 metadata, work and logits remain owned by group A.
        state.stages[0].upload(&b)?;
        state.stages[0].target(&b)?;
        drop(state.collect_rows(&a, left, a.rows, true, &mut outputs)?);
        state.handoff(&b)?;
        drop(state.collect_rows(&b, right, b.rows, true, &mut outputs)?);
        state.stats.nemo_pipelined_pairs += 1;
        Ok(outputs)
    }

    fn supports_pipelined_batch_decode(&self) -> bool {
        self.cross_step.load(Ordering::Acquire)
    }
    fn submit_decode_stage0(
        &self,
        inputs: &[DecodeSeqInput],
        replay_bank: u8,
        _preserve_existing_stage0_backup: bool,
    ) -> Result<DecodeStage0Handle> {
        let mut batch = Batch::default();
        self.append_decode(&mut batch, inputs)?;
        let mut state = self.lock();
        if state.staged.iter().any(|g| !g.stage1 || g.batch.slots & batch.slots != 0) {
            return Err(VegaError::InvalidLayout("overlapping Nano cross-step groups".into()));
        }
        // Queued rollbacks of the previous group precede this launch on the
        // Stage 0 stream.
        state.stages[0].upload(&batch)?;
        state.stages[0].target(&batch)?;
        let id = state.next_group;
        state.next_group += 1;
        let handle = DecodeStage0Handle {
            batch_id: id,
            replay_bank,
            total_tokens: batch.rows,
            num_seqs: inputs.len(),
            any_multi_decode: inputs.iter().any(|d| d.tokens.len() > 1),
            all_decode_gpu: inputs.iter().all(|d| d.gpu_sample_rows.is_some()),
        };
        state.staged.push(Staged { id, batch, inputs: inputs.to_vec(), stage1: false });
        Ok(handle)
    }
    fn bounce_and_launch_decode_stage1(
        &self,
        handle: DecodeStage0Handle,
    ) -> Result<DecodeStage1Handle> {
        let mut state = self.lock();
        let i = state.staged.iter().position(|g| g.id == handle.batch_id && !g.stage1)
            .ok_or_else(|| VegaError::Internal("unknown Nano Stage 0 group".into()))?;
        if state.staged.iter().any(|g| g.stage1) {
            return Err(VegaError::Internal("Nano Stage 1 still owns a group".into()));
        }
        let batch = std::mem::take(&mut state.staged[i].batch);
        if let Err(e) = state.handoff(&batch) {
            state.staged.remove(i);
            return Err(e);
        }
        let group = &mut state.staged[i];
        group.batch = batch;
        group.stage1 = true;
        Ok(DecodeStage1Handle {
            batch_id: handle.batch_id,
            replay_bank: handle.replay_bank,
            total_tokens: handle.total_tokens,
            num_seqs: handle.num_seqs,
            any_multi_decode: handle.any_multi_decode,
            all_decode_gpu: handle.all_decode_gpu,
        })
    }
    fn collect_decode_stage1(&self, handle: DecodeStage1Handle) -> Result<Vec<DecodeSeqOutput>> {
        let mut state = self.lock();
        let i = state.staged.iter().position(|g| g.id == handle.batch_id && g.stage1)
            .ok_or_else(|| VegaError::Internal("unknown Nano Stage 1 group".into()))?;
        let Staged { batch, inputs, .. } = state.staged.remove(i);
        let mut outputs = Vec::with_capacity(inputs.len());
        drop(state.collect_rows(&batch, &inputs, batch.rows, true, &mut outputs)?);
        state.stats.nemo_cross_step_groups += 1;
        Ok(outputs)
    }
    fn finalize_decode_group_verify(
        &self,
        _replay_bank: u8,
        decisions: &[SlotVerifyDecision],
        _defer_stage0_rollback: bool,
    ) -> Result<()> {
        let mut rollbacks = Vec::with_capacity(decisions.len());
        for d in decisions {
            if let SlotVerifyDecision::Rollback { slot_id, last_kept_idx, .. } = d {
                if *last_kept_idx >= 3 || slot_id.as_u16() >= self.slots {
                    return Err(VegaError::InvalidLayout("MTP rollback outside verify banks".into()));
                }
                rollbacks.push((*slot_id, last_kept_idx + 1));
            }
        }
        if rollbacks.is_empty() {
            return Ok(());
        }
        let mut state = self.lock();
        let staged = state.staged.iter().fold(0, |m, g| m | g.batch.slots);
        if rollbacks.iter().any(|(slot, _)| staged & (1 << slot.as_usize()) != 0) {
            return Err(VegaError::Internal("Nano rollback for a group in flight".into()));
        }
        for (slot, bank) in rollbacks {
            state.queue_rollback(slot, bank)?;
        }
        Ok(())
    }
    fn flush_deferred_stage0_rollbacks(&self) -> Result<()> {
        self.lock().fence_rollbacks()
    }

    fn execute_mixed_batch(&self, batch: &MixedBatchInput) -> Result<MixedBatchOutput> {
        self.execute(&batch.decode_slices, &batch.prefill_slices, None, &[])
    }
    fn draft_dflash2_batch(&self, req: &DraftBatchInput) -> Result<DraftBatchOutput> {
        let mut state = self.lock();
        // Drafts may overlap a Stage 0 group, never a group owning Stage 1.
        if state.staged.iter().any(|g| g.stage1) {
            return Err(VegaError::Internal("Nano draft while Stage 1 is in flight".into()));
        }
        let mut results: Vec<_> = req
            .slots
            .iter()
            .map(|d| DraftSlotResult {
                seq_id: d.seq_id,
                draft_tokens: Vec::with_capacity(3),
                used_warm_taps: d.next_pos > 0,
                proposals: None,
            })
            .collect();
        // A descending length order makes each subsequent pass a prefix
        // of the first batch. Keep rows and pages resident on S1; the GPU
        // advances the seed and position after each independent argmax.
        let mut b = Batch::default();
        let mut indices = Vec::with_capacity(req.slots.len());
        let mut active = [0; 3];
        for steps in (1..=3).rev() {
            for (i, d) in req.slots.iter().enumerate() {
                if d.draft_tokens.min(3) != steps {
                    continue;
                }
                b.append(
                    self,
                    Span {
                        slot: d.slot_id,
                        pos: d.next_pos,
                        tokens: &[d.seed_token],
                        pages: &d.page_table,
                        images: &[],
                        verify: false,
                        last: true,
                        draft_steps: steps,
                    },
                )?;
                indices.push(i);
            }
            active[steps - 1] = indices.len();
        }
        if b.rows != 0 {
            let tokens = state.stages[1].draft(&b, active)?;
            let mut offset = 0;
            for count in active.into_iter().take_while(|&n| n != 0) {
                for (&i, &token) in indices[..count].iter().zip(&tokens[offset..offset + count]) {
                    results[i].draft_tokens.push(TokenId::new(token));
                }
                offset += count;
                state.stats.draft_passes += 1;
            }
        }
        state.stats.warm_tap_drafts += results.iter().filter(|r| r.used_warm_taps).count() as u64;
        state.stats.cold_tap_drafts += results.iter().filter(|r| !r.used_warm_taps).count() as u64;
        Ok(DraftBatchOutput { results })
    }
    fn reset_slot(&self, slot: SlotId) -> Result<()> {
        let mut state = self.lock();
        // The memset is not ordered on the stage stream.
        state.fence_rollbacks()?;
        for (s, n) in state.stages.iter_mut().zip(STATE) {
            s.state.clear(slot.as_usize() * 4 * n, n)?;
        }
        state.stages[1].taps.clear(slot.as_usize() * 5 * TAP, TAP)
    }
    fn readmit_parked_slot(&self, slot: SlotId, expected_gdn: Option<&[u8]>) -> Result<()> {
        if slot.as_u16() >= self.slots
            || expected_gdn.is_none_or(|bytes| bytes.len() != self.gdn_snapshot_bytes())
        {
            return Err(VegaError::InvalidLayout(
                "invalid parked Nano checkpoint".into(),
            ));
        }
        // HiCache owns the slot/checkpoint identity. Bank zero is the entire live
        // state, including the MTP tap; verify banks are overwritten before use.
        // Unlike Qwen there is no host-side draft ring or PLE window to rebuild.
        let state = self.lock();
        for stage in &state.stages {
            stage.stream.sync()?;
        }
        Ok(())
    }
    fn snapshot_slot_gdn(&self, slot: SlotId) -> Result<Vec<u8>> {
        self.lock().snapshot(slot, false)
    }
    fn snapshot_slot_taps(&self, slot: SlotId) -> Result<Vec<u8>> {
        self.lock().snapshot(slot, true)
    }
    fn restore_slot_gdn(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        self.lock().restore(slot, false, data)
    }
    fn restore_slot_taps(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        self.lock().restore(slot, true, data)
    }
    fn uses_host_rollback_snapshots(&self) -> bool {
        false
    }
    fn rollback_slot_device_verify(
        &self,
        slot: SlotId,
        last: usize,
        _len: usize,
        _page: PageId,
    ) -> Result<()> {
        if last >= 3 {
            return Err(VegaError::InvalidLayout(
                "MTP rollback outside verify banks".into(),
            ));
        }
        self.lock().copy_state(slot, last + 1, slot)
    }
    fn rollback_slot_state(
        &self,
        slot: SlotId,
        gdn: &[u8],
        tap: &[u8],
        tail: Option<(PageId, &[Vec<u8>; 2])>,
    ) -> Result<()> {
        if tail.is_some_and(|(_, data)| data.iter().any(|b| !b.is_empty())) {
            return Err(VegaError::InvalidLayout(
                "NemoChonk has no pooled index tail".into(),
            ));
        }
        let mut state = self.lock();
        state.restore(slot, false, gdn)?;
        state.restore(slot, true, tap)
    }
    fn copy_kv_block_d2h(&self, block: BlockId) -> Result<[Vec<u8>; 2]> {
        let mut state = self.lock();
        let mut data = STRIDE.map(|n| vec![0u8; n * 64]);
        for (s, bytes) in state.stages.iter().zip(&mut data) {
            s.kv.get(&s.stream, block.as_usize() * bytes.len(), bytes)?;
        }
        state.stats.kv_d2h_bytes += data.iter().map(|v| v.len() as u64).sum::<u64>();
        Ok(data)
    }
    fn copy_kv_block_h2d(&self, block: BlockId, data: &[Vec<u8>; 2]) -> Result<()> {
        if data.iter().zip(STRIDE).any(|(b, n)| b.len() != 64 * n) {
            return Err(VegaError::InvalidLayout("invalid Nano KV block".into()));
        }
        let mut state = self.lock();
        for (s, bytes) in state.stages.iter_mut().zip(data) {
            s.kv.put(&s.stream, block.as_usize() * bytes.len(), bytes)?;
        }
        state.stats.kv_h2d_bytes += data.iter().map(|v| v.len() as u64).sum::<u64>();
        Ok(())
    }
    fn copy_kv_blocks_d2h(&self, blocks: &[BlockId]) -> Result<Vec<[Vec<u8>; 2]>> {
        if blocks.len() < 2 {
            return blocks
                .iter()
                .map(|&id| self.copy_kv_block_d2h(id))
                .collect();
        }
        if blocks.iter().any(|id| id.as_u32() >= self.blocks) {
            return Err(VegaError::InvalidLayout(
                "Nano KV spill outside pool".into(),
            ));
        }
        let mut state = self.lock();
        let read = |s: &Stage| -> Result<Vec<Vec<u8>>> {
            let size = STRIDE[s.stream.stage().index()] * 64;
            blocks
                .iter()
                .map(|id| {
                    let mut bytes = vec![0; size];
                    s.kv.get(&s.stream, id.as_usize() * size, &mut bytes)?;
                    Ok(bytes)
                })
                .collect()
        };
        let [a, z] = &state.stages;
        let [left, right] = device::both(|| read(a), || read(z))?;
        state.stats.kv_d2h_bytes += (blocks.len() * 64 * (STRIDE[0] + STRIDE[1])) as u64;
        Ok(left.into_iter().zip(right).map(|(a, z)| [a, z]).collect())
    }
    fn copy_kv_blocks_h2d(&self, transfers: &[(BlockId, &[Vec<u8>; 2])]) -> Result<()> {
        match transfers {
            [] => return Ok(()),
            [(id, bytes)] => return self.copy_kv_block_h2d(*id, bytes),
            _ => {}
        }
        if transfers.iter().any(|(id, data)| {
            id.as_u32() >= self.blocks
                || data
                    .iter()
                    .zip(STRIDE)
                    .any(|(bytes, n)| bytes.len() != 64 * n)
        }) {
            return Err(VegaError::InvalidLayout(
                "invalid Nano KV restore batch".into(),
            ));
        }
        let mut state = self.lock();
        let write = |s: &mut Stage| -> Result<()> {
            let i = s.stream.stage().index();
            for &(id, bytes) in transfers {
                s.kv.put(&s.stream, id.as_usize() * STRIDE[i] * 64, &bytes[i])?;
            }
            Ok(())
        };
        let [a, z] = &mut state.stages;
        device::both(|| write(a), || write(z))?;
        state.stats.kv_h2d_bytes += (transfers.len() * 64 * (STRIDE[0] + STRIDE[1])) as u64;
        Ok(())
    }
    fn cow_copy_partial_block(&self, src: BlockId, dst: BlockId, valid: usize) -> Result<()> {
        if !(1..64).contains(&valid) || src == dst {
            return Err(VegaError::InvalidLayout("invalid Nano KV fork".into()));
        }
        let mut state = self.lock();
        for (s, n) in state.stages.iter_mut().zip(STRIDE) {
            s.kv.copy(
                &s.stream,
                src.as_usize() * 64 * n,
                dst.as_usize() * 64 * n,
                valid * n,
            )?;
        }
        state.stats.cow_partial_copies += 1;
        Ok(())
    }
    fn load_elastic_vision(&self) -> Result<u64> {
        let mut state = self.lock();
        let mut lane = self.vision.lock().expect("vision lock");
        let n = lane.tower.bytes;
        if lane.tower.scratch.is_none() {
            let resident = if lane.tower.resident { lane.tower.weight_bytes() } else { 0 };
            lane.tower.scratch = Some(device::VisionScratch::new(n, lane.tower.tiled, resident)?);
        }
        state.stats.vision_resident_bytes =
            lane.tower.scratch.as_ref().map_or(0, |s| s.resident_bytes() as u64);
        state.stats.vision_loaded = true;
        state.stats.vision_vram_bytes = n as u64;
        Ok(n as u64)
    }
    fn unload_elastic_vision(&self) -> Result<()> {
        let mut state = self.lock();
        self.vision.lock().expect("vision lock").tower.scratch = None;
        state.stats.vision_loaded = false;
        state.stats.vision_vram_bytes = 0;
        state.stats.vision_resident_bytes = 0;
        Ok(())
    }
    fn is_vision_loaded(&self) -> bool {
        self.lock().stats.vision_loaded
    }
    fn vision_geometry(&self) -> Option<VitGeometry> {
        Some(VitGeometry {
            layers: 30,
            width: 2048,
            heads: 16,
            head_dim: 128,
            ffn: 6144,
            patch: 14,
            merge: 2,
            image_size: 1540,
            pos_grid: 110,
            merger_hidden: 8192,
            out_dim: H as u32,
            eps: 1e-5,
            rope_theta: 10000.,
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.2613026, 0.2757771],
            patch_taps: 0,
        })
    }
    fn supports_parallel_vision(&self) -> bool {
        self.vision.lock().expect("vision lock").stream.is_some()
    }
    fn encode_image(&self, img: &PreparedImage) -> Result<EncodedImage> {
        self.encode_image_interruptible(img, &|| false)
    }
    fn encode_image_interruptible(
        &self, img: &PreparedImage, cancelled: &dyn Fn() -> bool,
    ) -> Result<EncodedImage> {
        if !(1..=55).contains(&img.nx)
            || !(1..=55).contains(&img.ny)
            || img.width != img.nx * 28
            || img.height != img.ny * 28
            || img.chw_f32.len() != (img.width * img.height * 3) as usize
        {
            return Err(VegaError::InvalidRequest("invalid Pixtral grid".into()));
        }
        let mut out = vec![0.; img.n_tokens() * H];
        // Acquire locks in the same order as load/unload. In parallel
        // mode release the text lock before entering the encoder.
        let text = self.lock();
        let mut lane = self.vision.lock().expect("vision lock");
        let VisionLane { tower, stream, timer } = &mut *lane;
        self.vision_epoch.fetch_add(1, Ordering::AcqRel);
        if let Some(stream) = stream {
            drop(text);
            timer.measure(stream, Kind::Vision, 0, || {
                tower.encode(stream, img, &mut out, Some(cancelled))
            })?;
        } else {
            let stream = &text.stages[0].stream;
            timer.measure(stream, Kind::Vision, 0, || tower.encode(stream, img, &mut out, None))?;
        }
        Ok(EncodedImage {
            nx: img.nx,
            ny: img.ny,
            out_dim: H as u32,
            hash: img.hash,
            embeddings: Arc::new(out),
        })
    }
    fn stats(&self) -> BackendStats {
        let mut state = self.lock();
        let mut stats = state.stats.clone();
        if state.stages[0].timer.enabled() {
            let mut reports = [state.stages[0].timer.snapshot(), state.stages[1].timer.snapshot()];
            if let Ok(mut lane) = self.vision.try_lock() {
                state.last_vision = lane.timer.snapshot();
            } else {
                // A concurrent encode owns the tower. Never wait here or
                // regress the last completed duration to zero.
                reports[0].pending += 1;
            }
            reports[0].vision = state.last_vision.vision;
            reports[0].pending += state.last_vision.pending;
            reports[0].skipped += state.last_vision.skipped;
            stats.nemo_timings = Some(reports);
        }
        for stage in &state.stages {
            stats.nemo_graph_captures += stage.graphs.captures();
            stats.nemo_graph_capture_us += stage.graphs.capture_us();
            stats.nemo_graph_replays += stage.graphs.hits();
        }
        stats
    }
}
