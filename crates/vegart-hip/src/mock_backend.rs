use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use vegart_core::ids::{TOKENS_PER_BLOCK, TOKENS_PER_PAGE};
use vegart_core::quant::{
    K8V4BlockLayout, dequantize_k8_row, dequantize_q4_0_row, quantize_k8_row, quantize_q4_0_row,
};
use vegart_core::vision::mrope_pos_at;
use vegart_core::{
    BlockId, EncodedImage, PageId, PreparedImage, Result, SeqId, SlotId, StageId, TokenId,
    VegaError, VitGeometry,
};

use crate::backend::{
    BackendStats, CoalescedPrefillLimits, DecodeSeqInput, DecodeSeqOutput, DecodeStage0Handle,
    DecodeStage1Handle,
    DraftBatchInput, DraftBatchOutput, DraftSlotResult, MixedBatchInput, MixedBatchOutput,
    PipelinedPrefillHandle, PrefillCheckpointCapture, PrefillStepOutput, SeqExecutionSlice,
    SlotVerifyDecision, StageBackend,
};
use crate::backup_hoist::{HoistedBackupKey, Stage0BackupHoist, backup_hw_page};
use crate::pipe_plan::{PIPELINED_PREFILL_MIN_TOKENS, PipeChunkPolicy, plan_slice_micro_chunks};
use crate::stage_link::StageLink;

const GDN_DIM: usize = 32;
const TAP_DIM: usize = 16;
const KV_ELEMS: usize = 64;
const IDX_DIM: usize = 16;
const MOCK_QSA_LAYERS_PER_STAGE: usize = 1;
const MOCK_VISION_VRAM_BYTES: u64 = 956 * 1024 * 1024;
/// `max_batch_tokens` the mock plans pipelined micro-chunks with (production default).
const MOCK_PIPE_MAX_BATCH_TOKENS: usize = 2048;

/// One pipelined prefill micro-chunk as cut by the mock (identical cuts to the HIP backend).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MockPrefillChunk {
    pub seq_id: SeqId,
    /// Absolute token positions `[lo, hi)`.
    pub lo: usize,
    pub hi: usize,
    /// `true` when executed through the step-able interleaved lane.
    pub interleaved: bool,
}

/// GPU work submitted while a step-able pipelined prefill lane is in flight, in submission order
/// (one HIP stream per stage, so this is also each GPU's execution order).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MockLaneOp {
    /// Lane Stage 0 of micro-chunk `k` queued on GPU 0.
    PrefillStage0(usize),
    /// Lane Stage 1 of micro-chunk `k` queued on GPU 1.
    PrefillStage1(usize),
    /// A decode turn's Stage 0 queued on GPU 0.
    DecodeStage0,
    /// A decode turn's Stage 1 output collected (verify and emission follow).
    DecodeCollect,
}

/// Deterministic fault injection points for error-recovery tests.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MockFault {
    /// `launch_pipelined_prefill_stage0` returns an error.
    PrefillStage0,
    /// `launch_pipelined_prefill_stage1` returns an error.
    PrefillStage1,
    /// `collect_decode_stage1` returns an error.
    DecodeCollect,
    /// `execute_prefill_batch` with more than one slice returns an error (nothing runs).
    CoalescedPrefill,
}

/// Mock step-able pipelined prefill lane (one at a time, like the HIP backend).
struct MockPrefillLane {
    id: u64,
    slice: SeqExecutionSlice,
    ranges: Vec<(usize, usize)>,
    checkpoints: Vec<PrefillCheckpointCapture>,
    final_logits: Option<Vec<f32>>,
}

/// Optional deterministic classification probe override so `vegart parity` can verify
/// sharp `> 95%` probability mass and permutation-invariant multi-option classification.
#[derive(Clone, Debug)]
pub struct MockClassificationProbe {
    /// Last `suffix.len()` tokens that identify the prompt.
    pub suffix_tokens: Vec<TokenId>,
    /// Target winning token that should receive sharp probability mass (`> 95%`).
    pub winning_token: TokenId,
    /// Logit boost applied to `winning_token`.
    pub winning_logit: f32,
}

/// Configuration for the stateful deterministic CPU `MockStageBackend`.
#[derive(Clone, Debug)]
pub struct MockBackendConfig {
    pub vocab_size: usize,
    pub max_slots: u16,
    pub l1_block_capacity: u32,
    /// Probability-calibrated drafter accuracy knob (`0` = exact target drafter -> 100% accept,
    /// `k > 0` = occasional mismatch on step `pos % k == 0` to exercise spec rollback paths!).
    pub draft_mismatch_period: usize,
    pub probes: Vec<MockClassificationProbe>,
}

impl Default for MockBackendConfig {
    fn default() -> Self {
        Self {
            vocab_size: 256,
            max_slots: 16,
            l1_block_capacity: 512,
            draft_mismatch_period: 0,
            probes: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
struct SlotState {
    gdn_s0: [f32; GDN_DIM],
    gdn_s1: [f32; GDN_DIM],
    step_count: u64,
    last_token: u32,
    taps: [f32; TAP_DIM],
    taps_warm: bool,
    /// Recent token ring (for optional probe matching without breaking pure state-based logits).
    recent_tokens: Vec<TokenId>,
}

impl Default for SlotState {
    fn default() -> Self {
        Self {
            gdn_s0: [0.0; GDN_DIM],
            gdn_s1: [0.0; GDN_DIM],
            step_count: 0,
            last_token: 0,
            taps: [0.0; TAP_DIM],
            taps_warm: false,
            recent_tokens: Vec::new(),
        }
    }
}

impl SlotState {
    const RECENT_CAP: usize = 64;
    const GDN_SERIALIZED_BYTES: usize = (GDN_DIM * 2) * 4 + 8 + 4 + 4 + Self::RECENT_CAP * 4;
    const TAP_SERIALIZED_BYTES: usize = TAP_DIM * 4 + 4;

    fn serialize_gdn(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::GDN_SERIALIZED_BYTES);
        for &v in &self.gdn_s0 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.gdn_s1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.step_count.to_le_bytes());
        out.extend_from_slice(&self.last_token.to_le_bytes());
        let len = self.recent_tokens.len().min(Self::RECENT_CAP);
        out.extend_from_slice(&(len as u32).to_le_bytes());
        let start = self.recent_tokens.len().saturating_sub(len);
        for i in 0..Self::RECENT_CAP {
            let val = if i < len {
                self.recent_tokens[start + i].as_u32()
            } else {
                0
            };
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn deserialize_gdn(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != Self::GDN_SERIALIZED_BYTES {
            return Err(VegaError::InvalidLayout(format!(
                "mock GDN snapshot len {} != expected {}",
                bytes.len(),
                Self::GDN_SERIALIZED_BYTES
            )));
        }
        let mut off = 0usize;
        for v in &mut self.gdn_s0 {
            *v = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            off += 4;
        }
        for v in &mut self.gdn_s1 {
            *v = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            off += 4;
        }
        self.step_count = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        off += 8;
        self.last_token = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        off += 4;
        let len = (u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize)
            .min(Self::RECENT_CAP);
        off += 4;
        self.recent_tokens.clear();
        self.recent_tokens.reserve(len);
        for i in 0..len {
            let b = off + i * 4;
            let t = u32::from_le_bytes(bytes[b..b + 4].try_into().unwrap());
            self.recent_tokens.push(TokenId::new(t));
        }
        Ok(())
    }

    fn serialize_taps(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::TAP_SERIALIZED_BYTES);
        for &v in &self.taps {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let warm: u32 = u32::from(self.taps_warm);
        out.extend_from_slice(&warm.to_le_bytes());
        out
    }

    fn deserialize_taps(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != Self::TAP_SERIALIZED_BYTES {
            return Err(VegaError::InvalidLayout(format!(
                "mock tap snapshot len {} != expected {}",
                bytes.len(),
                Self::TAP_SERIALIZED_BYTES
            )));
        }
        let mut off = 0usize;
        for v in &mut self.taps {
            *v = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            off += 4;
        }
        let warm = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        self.taps_warm = warm != 0;
        Ok(())
    }
}

struct MockStage0SeqData {
    input: DecodeSeqInput,
    hidden_s0: Vec<[f32; GDN_DIM]>,
    tap_s0: Vec<[f32; TAP_DIM / 2]>,
    post_gdn_s0: Vec<[f32; GDN_DIM]>,
    post_idx_s0: Vec<Vec<u8>>,
}

struct MockInner {
    layout: K8V4BlockLayout,
    /// L1 paged KV+idx_pooled blocks for Stage 0 and Stage 1.
    kv_blocks: [Vec<Vec<u8>>; 2],
    slots: Vec<SlotState>,
    stage_link: StageLink,
    vision_loaded: bool,
    stats: BackendStats,
    /// Per-probe quick lookup for controlled classification probes.
    probes: Vec<MockClassificationProbe>,
    /// Scratch map to support dynamic probe registration in tests.
    extra_probes: HashMap<Vec<u32>, (TokenId, f32)>,
    /// In-flight split-stage decode batches exercising true Stage 0 / Stage 1 overlap in tests.
    next_pipe_batch_id: u64,
    stage0_pending: HashMap<u64, Vec<MockStage0SeqData>>,
    stage1_pending: HashMap<u64, Vec<DecodeSeqOutput>>,
    /// Stage 0 batches whose Stage 1 inputs were pre-staged (`prestage_decode_stage1`).
    stage1_prestaged: std::collections::HashSet<u64>,
    /// Active step-able pipelined prefill (interleaved with split-stage decode turns).
    prefill_lane: Option<MockPrefillLane>,
    next_prefill_id: u64,
    /// Every pipelined micro-chunk cut, idle and interleaved, in execution order.
    prefill_chunk_log: Vec<MockPrefillChunk>,
    /// Armed faults: `(point, occurrences to let pass before failing)`.
    faults: Vec<(MockFault, usize)>,
    /// Submission order of lane and decode work while a lane is in flight.
    lane_op_log: Vec<MockLaneOp>,
    /// M9 hoisted Stage 0 pre-step backup bookkeeping (same tracker as `HipStageBackend`).
    s0_hoist: Stage0BackupHoist,
    /// Stage 0 state captured by `prestage_stage0_backup`: `(gdn_s0 bytes, idx_pooled page bytes)`.
    /// A Stage 0 submit that reuses the hoisted backup checks it is bit-identical to a fresh save.
    s0_hoist_snapshot: Option<(Vec<u8>, Vec<u8>)>,
    /// Reused hoisted backups that differed from a fresh save (must stay 0).
    s0_hoist_mismatches: u64,
    /// HIP-like coalescing policy (`set_coalesce_policy`): `shared_sweep_token_cap` and
    /// `coalesced_prefill_limits`. Unset, the mock coalesces anything.
    shared_sweep_cap: Option<usize>,
    coalesced_limits: Option<CoalescedPrefillLimits>,
    /// `(seq_id, tokens)` of every `execute_prefill_batch` slice, one entry per batch.
    prefill_batch_log: Vec<Vec<(SeqId, usize)>>,
}

/// Deterministic stateful CPU oracle implementing `StageBackend`.
///
/// Unlike a stub, `MockStageBackend`:
/// - Writes real quantized `k8v4` KV + paged FP32 `idx_pooled` rows into physical L1 `BlockId`s
///   indexed strictly through each sequence's `page_table` (`page_size = 4`, `64` tok/block).
/// - Evolves exact per-slot Stage 0 + Stage 1 FP32 GDN recurrent state.
/// - Relays Stage 0 hidden states and `{5, 15}` taps through a real pinned `StageLink` to Stage 1.
/// - Attends over physical paged `k8v4` blocks during every step, so ANY CoW bug, page-table
///   aliasing bug, L2/L3 restore corruption, or cross-slot contamination produces an immediate
///   numerical logit mismatch!
pub struct MockStageBackend {
    cfg: MockBackendConfig,
    nano_decode: bool,
    nano_cross_step: bool,
    inner: Mutex<MockInner>,
}

impl std::fmt::Debug for MockStageBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockStageBackend")
            .field("vocab_size", &self.cfg.vocab_size)
            .field("max_slots", &self.cfg.max_slots)
            .field("l1_block_capacity", &self.cfg.l1_block_capacity)
            .finish()
    }
}

impl MockStageBackend {
    pub fn new(cfg: MockBackendConfig) -> Result<Self> {
        if cfg.vocab_size < 4 {
            return Err(VegaError::InvalidConfig("vocab_size must be >= 4".into()));
        }
        let layout = K8V4BlockLayout::new(MOCK_QSA_LAYERS_PER_STAGE, KV_ELEMS, IDX_DIM);
        let blk_bytes = layout.total_block_bytes();
        let n_blks = cfg.l1_block_capacity as usize;
        let kv0 = vec![vec![0u8; blk_bytes]; n_blks];
        let kv1 = vec![vec![0u8; blk_bytes]; n_blks];
        let slots = vec![SlotState::default(); cfg.max_slots as usize];
        let stage_link = StageLink::new(GDN_DIM * 4 * 64, TAP_DIM * 4 * 64)?;

        Ok(Self {
            inner: Mutex::new(MockInner {
                layout,
                kv_blocks: [kv0, kv1],
                slots,
                stage_link,
                vision_loaded: false,
                stats: BackendStats::default(),
                probes: cfg.probes.clone(),
                extra_probes: HashMap::new(),
                next_pipe_batch_id: 1,
                stage0_pending: HashMap::new(),
                stage1_pending: HashMap::new(),
                stage1_prestaged: std::collections::HashSet::new(),
                prefill_lane: None,
                next_prefill_id: 1,
                prefill_chunk_log: Vec::new(),
                faults: Vec::new(),
                lane_op_log: Vec::new(),
                s0_hoist: Stage0BackupHoist::default(),
                s0_hoist_snapshot: None,
                s0_hoist_mismatches: 0,
                shared_sweep_cap: None,
                coalesced_limits: None,
                prefill_batch_log: Vec::new(),
            }),
            cfg,
            nano_decode: false,
            nano_cross_step: false,
        })
    }

    /// Drive the synchronous Nano policy with the deterministic CPU backend.
    /// Native Nano decode policy plus the cross-step `BatchPiped` overlap,
    /// still without interleaved prefill or `SoloPw2`.
    pub fn with_nano_cross_step(mut self) -> Self {
        self.nano_cross_step = true;
        self.with_nano_decode()
    }

    pub fn with_nano_decode(mut self) -> Self {
        self.nano_decode = true;
        self
    }

    /// Report the HIP backend's coalescing policy: shared sweeps of at most `shared_cap` tokens
    /// and, with `limits`, M16 coalesced batches of `64..=512`-token members.
    pub fn set_coalesce_policy(&self, shared_cap: Option<usize>, limits: Option<CoalescedPrefillLimits>) {
        let mut inner = self.inner.lock().unwrap();
        inner.shared_sweep_cap = shared_cap;
        inner.coalesced_limits = limits;
    }

    /// `(seq_id, tokens)` of every slice of every `execute_prefill_batch` so far, per batch.
    pub fn prefill_batch_log(&self) -> Vec<Vec<(SeqId, usize)>> {
        self.inner.lock().unwrap().prefill_batch_log.clone()
    }

    /// Every pipelined prefill micro-chunk executed so far (idle and interleaved).
    pub fn prefill_chunk_log(&self) -> Vec<MockPrefillChunk> {
        self.inner.lock().unwrap().prefill_chunk_log.clone()
    }

    pub fn clear_prefill_chunk_log(&self) {
        self.inner.lock().unwrap().prefill_chunk_log.clear();
    }

    /// Lane and decode submissions made while a pipelined prefill lane was in flight.
    pub fn lane_op_log(&self) -> Vec<MockLaneOp> {
        self.inner.lock().unwrap().lane_op_log.clone()
    }

    /// Fail the `(skip + 1)`-th future occurrence of `fault`.
    pub fn inject_fault(&self, fault: MockFault, skip: usize) {
        self.inner.lock().unwrap().faults.push((fault, skip));
    }

    /// Whether a step-able pipelined prefill is currently in flight.
    pub fn has_active_prefill_lane(&self) -> bool {
        self.inner.lock().unwrap().prefill_lane.is_some()
    }

    /// Drop any hoisted Stage 0 backup (mirrors `HipStageBackend::invalidate_s0_hoist`).
    fn invalidate_s0_hoist(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.s0_hoist.invalidate();
        inner.s0_hoist_snapshot = None;
    }

    /// What a Stage 0 pre-step backup of `slot` at `hw_page` would save right now.
    fn s0_backup_image(
        inner: &MockInner,
        slot: SlotId,
        hw_page: u32,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let st = inner.slots.get(slot.as_usize()).ok_or_else(|| {
            VegaError::InvalidLayout(format!("mock backup: slot {slot} out of range"))
        })?;
        let gdn: Vec<u8> = st.gdn_s0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let page = PageId(hw_page);
        let blk = page.block_id().as_usize();
        let off = inner.layout.idx_pooled_offset(0, page.sub_page() as usize);
        let idx = inner.kv_blocks[0].get(blk).ok_or_else(|| {
            VegaError::InvalidLayout(format!("mock backup: block {blk} out of range"))
        })?[off..off + inner.layout.idx_page_bytes]
            .to_vec();
        Ok((gdn, idx))
    }

    fn take_fault(inner: &mut MockInner, point: MockFault) -> bool {
        let Some(i) = inner.faults.iter().position(|&(f, _)| f == point) else {
            return false;
        };
        if inner.faults[i].1 == 0 {
            inner.faults.remove(i);
            true
        } else {
            inner.faults[i].1 -= 1;
            false
        }
    }

    fn pipelined_eligible(slice: &SeqExecutionSlice) -> bool {
        slice.tokens.len() >= PIPELINED_PREFILL_MIN_TOKENS
            && slice.image_spans.is_empty()
            && slice.image_embeds.is_empty()
    }

    fn mock_pipe_policy(total: usize) -> PipeChunkPolicy {
        PipeChunkPolicy::production(total, MOCK_PIPE_MAX_BATCH_TOKENS)
    }

    fn reject_if_lane_active(inner: &MockInner, op: &str) -> Result<()> {
        if inner.prefill_lane.is_some() {
            return Err(VegaError::Internal(format!(
                "mock {op} called while a pipelined prefill lane is in flight"
            )));
        }
        Ok(())
    }

    fn reject_if_lane_slot(inner: &MockInner, slot: SlotId, op: &str) -> Result<()> {
        if inner
            .prefill_lane
            .as_ref()
            .is_some_and(|l| l.slice.slot_id == slot)
        {
            return Err(VegaError::Internal(format!(
                "mock {op} touched slot {slot} owned by the in-flight pipelined prefill"
            )));
        }
        Ok(())
    }

    /// Register a deterministic classification probe suffix (used by `vegart parity` tests).
    pub fn register_classification_probe(
        &self,
        suffix: &[TokenId],
        winning_token: TokenId,
        winning_logit: f32,
    ) {
        let mut inner = self.inner.lock().unwrap();
        inner.extra_probes.insert(
            suffix.iter().map(|t| t.as_u32()).collect(),
            (winning_token, winning_logit),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn step_single_token(
        inner: &mut MockInner,
        vocab_size: usize,
        slot_id: SlotId,
        token: TokenId,
        pos: usize,
        rope_pos: [u32; 3],
        vision_embed: Option<&[f32]>,
        page_table: &[PageId],
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let slot_idx = slot_id.as_usize();
        if slot_idx >= inner.slots.len() {
            return Err(VegaError::InvalidRequest(format!(
                "slot {slot_id} out of bounds (max {})",
                inner.slots.len()
            )));
        }

        // Validate page_table covers pos
        let page_idx = pos / (TOKENS_PER_PAGE as usize);
        if page_idx >= page_table.len() {
            return Err(VegaError::InvalidLayout(format!(
                "page_table len {} does not cover logical pos {pos} (need page {page_idx})",
                page_table.len()
            )));
        }

        let layout = inner.layout;

        // --- Stage 0: GDN recurrence + QSA k8v4 KV write & paged attention ---
        let mut s0_state = inner.slots[slot_idx].gdn_s0;
        let emb = if let Some(vrow) = vision_embed {
            let mut out = [0.0f32; GDN_DIM];
            for (i, dst) in out.iter_mut().enumerate() {
                let v = vrow.get(i).copied().unwrap_or(0.0);
                let rp = rope_pos[i % 3] as f32 * 1e-4;
                *dst = (v + rp).tanh();
            }
            out
        } else {
            let rp_mix = (rope_pos[0] as usize)
                .wrapping_add((rope_pos[1] as usize).wrapping_mul(3))
                .wrapping_add((rope_pos[2] as usize).wrapping_mul(7));
            if rope_pos[0] as usize == pos && rope_pos[1] == rope_pos[0] && rope_pos[2] == rope_pos[0]
            {
                token_embedding(token, pos)
            } else {
                token_embedding(token, rp_mix)
            }
        };
        for i in 0..GDN_DIM {
            let mix = 0.82 * s0_state[i] + 0.18 * emb[i];
            s0_state[i] = mix.tanh();
        }

        write_kv_token(
            &mut inner.kv_blocks[0],
            &layout,
            page_table,
            pos,
            &s0_state,
            0,
        )?;
        let attn_s0 = attend_paged_kv(&inner.kv_blocks[0], &layout, page_table, pos, &s0_state)?;

        let mut hidden_s0 = [0.0f32; GDN_DIM];
        for i in 0..GDN_DIM {
            hidden_s0[i] = (0.65 * s0_state[i] + 0.35 * attn_s0[i]).tanh();
        }
        let mut tap_s0 = [0.0f32; TAP_DIM / 2];
        for i in 0..(TAP_DIM / 2) {
            tap_s0[i] = hidden_s0[i * 2];
        }

        // --- Fixed PP=2 Pinned Host-Bounce StageLink (Stage 0 -> Stage 1) ---
        let mut h_bytes = [0u8; GDN_DIM * 4];
        for (i, &v) in hidden_s0.iter().enumerate() {
            h_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut t_bytes = [0u8; (TAP_DIM / 2) * 4];
        for (i, &v) in tap_s0.iter().enumerate() {
            t_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let ticket = inner.stage_link.send_stage0_to_host(&h_bytes, &t_bytes)?;
        let (hidden_in_s1, tap_in_s1) =
            inner
                .stage_link
                .consume_host_to_stage1(ticket, |rx_h, rx_t| {
                    let mut h = [0.0f32; GDN_DIM];
                    for (i, dst) in h.iter_mut().enumerate() {
                        *dst = f32::from_le_bytes(rx_h[i * 4..(i + 1) * 4].try_into().unwrap());
                    }
                    let mut t = [0.0f32; TAP_DIM / 2];
                    for (i, dst) in t.iter_mut().enumerate() {
                        *dst = f32::from_le_bytes(rx_t[i * 4..(i + 1) * 4].try_into().unwrap());
                    }
                    Ok((h, t))
                })?;
        inner.stats.stage_link_transfers = inner.stage_link.total_transfers();

        // --- Stage 1: GDN recurrence + QSA k8v4 KV write & paged attention + DFlash2 taps ---
        let mut s1_state = inner.slots[slot_idx].gdn_s1;
        for i in 0..GDN_DIM {
            let mix = 0.78 * s1_state[i] + 0.22 * hidden_in_s1[i];
            s1_state[i] = mix.tanh();
        }
        write_kv_token(
            &mut inner.kv_blocks[1],
            &layout,
            page_table,
            pos,
            &s1_state,
            1,
        )?;
        let attn_s1 = attend_paged_kv(&inner.kv_blocks[1], &layout, page_table, pos, &s1_state)?;

        let mut final_hidden = [0.0f32; GDN_DIM];
        for i in 0..GDN_DIM {
            final_hidden[i] = (0.60 * s1_state[i] + 0.40 * attn_s1[i]).tanh();
        }

        // Update slot persistent state
        let slot = &mut inner.slots[slot_idx];
        slot.gdn_s0 = s0_state;
        slot.gdn_s1 = s1_state;
        slot.step_count = (pos as u64) + 1;
        slot.last_token = token.as_u32();
        for i in 0..(TAP_DIM / 2) {
            slot.taps[i] = tap_in_s1[i];
            slot.taps[TAP_DIM / 2 + i] = final_hidden[i * 2 + 1];
        }
        slot.taps_warm = true;
        slot.recent_tokens.push(token);
        if slot.recent_tokens.len() > 64 {
            let drain = slot.recent_tokens.len() - 64;
            slot.recent_tokens.drain(..drain);
        }

        if !compute_logits {
            return Ok(None);
        }

        let mut logits = project_logits(&final_hidden, vocab_size);

        // Apply any registered classification probe match
        let recent = &inner.slots[slot_idx].recent_tokens;
        for probe in &inner.probes {
            if !probe.suffix_tokens.is_empty() && recent.ends_with(&probe.suffix_tokens) {
                let win = probe.winning_token.as_usize();
                if win < logits.len() {
                    logits[win] += probe.winning_logit;
                }
            }
        }
        for (suffix, &(win_tok, boost)) in &inner.extra_probes {
            if !suffix.is_empty() && recent.len() >= suffix.len() {
                let tail = &recent[recent.len() - suffix.len()..];
                if tail.iter().map(|t| t.as_u32()).eq(suffix.iter().copied()) {
                    let win = win_tok.as_usize();
                    if win < logits.len() {
                        logits[win] += boost;
                    }
                }
            }
        }

        Ok(Some(logits))
    }
    fn validate_slices_pre_exec(
        inner: &MockInner,
        decode_slices: &[DecodeSeqInput],
        prefill_slices: &[SeqExecutionSlice],
    ) -> Result<()> {
        let mut seen_slots: HashSet<SlotId> = HashSet::new();
        let mut seen_seqs: HashSet<SeqId> = HashSet::new();
        let mut write_owners: HashMap<BlockId, SeqId> = HashMap::new();
        let mut read_users: HashMap<BlockId, HashSet<SeqId>> = HashMap::new();
        let n_slots = inner.slots.len();
        let n_blocks = inner.kv_blocks[0].len();

        let mut validate_one = |slot_id: SlotId,
                                seq_id: SeqId,
                                start_pos: usize,
                                n_toks: usize,
                                page_table: &[PageId]|
         -> Result<()> {
            if n_toks == 0 {
                return Err(VegaError::InvalidRequest(format!(
                    "empty token slice for seq {seq_id}"
                )));
            }
            if slot_id.as_usize() >= n_slots {
                return Err(VegaError::InvalidRequest(format!(
                    "slot {slot_id} out of bounds (max {n_slots})"
                )));
            }
            if !seen_slots.insert(slot_id) {
                return Err(VegaError::InvalidRequest(format!(
                    "duplicate slot {slot_id} in same batch (would alias GDN/tap state)"
                )));
            }
            if !seen_seqs.insert(seq_id) {
                return Err(VegaError::InvalidRequest(format!(
                    "duplicate seq_id {seq_id} in same batch"
                )));
            }
            let last_pos = start_pos
                .checked_add(n_toks - 1)
                .ok_or_else(|| VegaError::InvalidLayout("token position overflow".into()))?;
            let last_page = last_pos / (TOKENS_PER_PAGE as usize);
            if last_page >= page_table.len() {
                return Err(VegaError::InvalidLayout(format!(
                    "page_table len {} does not cover pos {last_pos} for seq {seq_id}",
                    page_table.len()
                )));
            }
            for &pg in &page_table[..=last_page] {
                if pg.block_id().as_usize() >= n_blocks {
                    return Err(VegaError::InvalidLayout(format!(
                        "page_table references out-of-bounds block {} for seq {seq_id}",
                        pg.block_id()
                    )));
                }
                read_users.entry(pg.block_id()).or_default().insert(seq_id);
            }
            // Any physical BlockId written during `[start_pos..=last_pos]` MUST be exclusively
            // owned by `seq_id` (zero concurrent write-write or write-read aliasing across slots!).
            let first_write_page = start_pos / (TOKENS_PER_PAGE as usize);
            for &pg in &page_table[first_write_page..=last_page] {
                let blk = pg.block_id();
                if let Some(&prev_owner) = write_owners.get(&blk) {
                    if prev_owner != seq_id {
                        return Err(VegaError::InvalidLayout(format!(
                            "writable physical block {blk} aliased between seq {prev_owner} and seq {seq_id}"
                        )));
                    }
                } else {
                    write_owners.insert(blk, seq_id);
                }
            }
            Ok(())
        };

        for d in decode_slices {
            validate_one(d.slot_id, d.seq_id, d.start_pos, d.tokens.len(), &d.page_table)?;
        }
        for p in prefill_slices {
            validate_one(p.slot_id, p.seq_id, p.start_pos, p.tokens.len(), &p.page_table)?;
        }
        // Checkpoint park targets: distinct in-bounds idle slots that nothing in this batch (or a
        // queued decode batch) writes, at one of the slice's own checkpoint lengths.
        let mut park_slots: HashSet<SlotId> = HashSet::new();
        for p in prefill_slices {
            let Some(t) = p.park_checkpoint else {
                continue;
            };
            let queued = inner
                .stage0_pending
                .values()
                .flatten()
                .any(|d| d.input.slot_id == t.slot);
            if t.slot.as_usize() >= n_slots
                || seen_slots.contains(&t.slot)
                || !park_slots.insert(t.slot)
                || queued
                || !p.checkpoint_lengths.contains(&t.prefix_len)
            {
                return Err(VegaError::InvalidLayout(format!(
                    "invalid checkpoint park target {t:?} for seq {}",
                    p.seq_id
                )));
            }
        }
        // Reject write-read overlap where one sequence writes into a physical block read by another.
        for (&blk, &writer) in &write_owners {
            if let Some(readers) = read_users.get(&blk) {
                if readers.iter().any(|&r| r != writer) {
                    return Err(VegaError::InvalidLayout(format!(
                        "writable physical block {blk} owned by seq {writer} is concurrently read by another sequence in the same batch"
                    )));
                }
            }
        }
        Ok(())
    }

    fn run_prefill_slices(
        inner: &mut MockInner,
        vocab_size: usize,
        slices: &[SeqExecutionSlice],
    ) -> Result<Vec<PrefillStepOutput>> {
        let mut outputs = Vec::with_capacity(slices.len());
        for slice in slices {
            let mut checkpoints = Vec::new();
            let mut final_logits = None;
            let total = slice.tokens.len();
            inner.stats.prefill_tokens_total += total as u64;

            for (i, &tok) in slice.tokens.iter().enumerate() {
                let pos = slice.start_pos + i;
                let prefix_len = pos + 1;
                let is_last = i + 1 == total;
                let need_logits = is_last && slice.compute_final_logits;

                let rpos = if slice.image_spans.is_empty() {
                    [pos as u32; 3]
                } else {
                    mrope_pos_at(pos, &slice.image_spans)
                };
                let v_embed = slice.image_embeds.iter().find_map(|sp| {
                    let len = sp.meta.token_len();
                    if pos >= sp.meta.token_offset && pos < sp.meta.token_offset + len {
                        let row = pos - sp.meta.token_offset;
                        let dim = sp.out_dim as usize;
                        let lo = row * dim;
                        sp.embeddings.get(lo..lo + dim)
                    } else {
                        None
                    }
                });
                let maybe_logits = Self::step_single_token(
                    inner,
                    vocab_size,
                    slice.slot_id,
                    tok,
                    pos,
                    rpos,
                    v_embed,
                    &slice.page_table,
                    need_logits,
                )?;
                if is_last {
                    final_logits = maybe_logits;
                }

                if slice.checkpoint_lengths.contains(&prefix_len) {
                    let slot = &inner.slots[slice.slot_id.as_usize()];
                    let gdn_state = slot.serialize_gdn();
                    let tap_state = slot.serialize_taps();
                    inner.stats.gdn_d2h_bytes += gdn_state.len() as u64;
                    // Device-to-device park: the idle slot takes the live state as of this capture.
                    let parked_slot = slice
                        .park_checkpoint
                        .filter(|t| t.prefix_len == prefix_len)
                        .map(|t| t.slot);
                    if let Some(dst) = parked_slot {
                        let state = inner.slots[slice.slot_id.as_usize()].clone();
                        inner.slots[dst.as_usize()] = state;
                        inner.stats.checkpoint_parks += 1;
                        inner.stats.checkpoint_park_d2d_bytes += gdn_state.len() as u64;
                    }
                    checkpoints.push(PrefillCheckpointCapture {
                        prefix_len,
                        gdn_state,
                        tap_state,
                        parked_slot,
                    });
                }
            }

            outputs.push(PrefillStepOutput {
                seq_id: slice.seq_id,
                final_logits,
                checkpoints,
            });
        }
        Ok(outputs)
    }

    fn run_decode_slices(
        inner: &mut MockInner,
        vocab_size: usize,
        inputs: &[DecodeSeqInput],
    ) -> Result<Vec<DecodeSeqOutput>> {
        let mut outputs = Vec::with_capacity(inputs.len());
        for inp in inputs {
            let mut logits_per_token = Vec::with_capacity(inp.tokens.len());
            let mut post_token_gdn = Vec::with_capacity(inp.tokens.len());
            let mut post_token_taps = Vec::with_capacity(inp.tokens.len());
            let mut post_token_tail_idx = Vec::with_capacity(inp.tokens.len());
            inner.stats.decode_tokens_total += inp.tokens.len() as u64;

            for (i, &tok) in inp.tokens.iter().enumerate() {
                let pos = inp.start_pos + i;
                let r = pos.saturating_sub(inp.mrope_delta as usize) as u32;
                let logits = Self::step_single_token(
                    inner,
                    vocab_size,
                    inp.slot_id,
                    tok,
                    pos,
                    [r, r, r],
                    None,
                    &inp.page_table,
                    true,
                )?
                .expect("decode always requests logits");
                let slot = &inner.slots[inp.slot_id.as_usize()];
                post_token_gdn.push(slot.serialize_gdn());
                post_token_taps.push(slot.serialize_taps());

                // Snapshot the trailing page's `idx_pooled` across Stage 0 + Stage 1 for exact
                // mid-page speculative rejection rollback!
                let page = inp.page_table[pos / (TOKENS_PER_PAGE as usize)];
                let blk = page.block_id().as_usize();
                let sub = page.sub_page() as usize;
                let idx_off = inner.layout.idx_pooled_offset(0, sub);
                let idx_len = inner.layout.idx_page_bytes;
                let s0_idx = inner.kv_blocks[0][blk][idx_off..idx_off + idx_len].to_vec();
                let s1_idx = inner.kv_blocks[1][blk][idx_off..idx_off + idx_len].to_vec();
                post_token_tail_idx.push([s0_idx, s1_idx]);

                logits_per_token.push(logits);
            }

            outputs.push(DecodeSeqOutput {
                seq_id: inp.seq_id,
                logits_per_token,
                gpu_sampled: None,
                post_token_gdn,
                post_token_taps,
                post_token_tail_idx,
            });
        }
        Ok(outputs)
    }
}

impl StageBackend for MockStageBackend {
    fn shared_sweep_token_cap(&self) -> Option<usize> {
        self.inner.lock().unwrap().shared_sweep_cap
    }

    fn coalesced_prefill_limits(&self) -> Option<CoalescedPrefillLimits> {
        self.inner.lock().unwrap().coalesced_limits
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    fn max_slots(&self) -> u16 {
        self.cfg.max_slots
    }

    fn l1_block_capacity(&self) -> u32 {
        self.cfg.l1_block_capacity
    }

    fn kv_block_bytes_stage(&self, _stage: StageId) -> usize {
        self.inner.lock().unwrap().layout.total_block_bytes()
    }

    fn idx_page_bytes(&self) -> usize {
        self.inner.lock().unwrap().layout.idx_page_bytes
    }

    fn gdn_snapshot_bytes(&self) -> usize {
        SlotState::GDN_SERIALIZED_BYTES
    }

    fn tap_snapshot_bytes(&self) -> usize {
        SlotState::TAP_SERIALIZED_BYTES
    }

    fn quiesce(&self) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        inner.stage0_pending.clear();
        inner.stage1_pending.clear();
        inner.stage1_prestaged.clear();
        inner.stats.quiesce_calls += 1;
        Ok(())
    }

    fn supports_pipelined_decode(&self) -> bool {
        !self.nano_decode
    }

    fn supports_pipelined_batch_decode(&self) -> bool {
        !self.nano_decode || self.nano_cross_step
    }

    fn supports_nano_decode_policy(&self) -> bool {
        self.nano_decode
    }

    fn submit_decode_stage0(
        &self,
        inputs: &[DecodeSeqInput],
        replay_bank: u8,
        preserve_existing_stage0_backup: bool,
    ) -> Result<DecodeStage0Handle> {
        let mut inner = self.inner.lock().unwrap();
        // A queued (hoisted) pre-step backup is reused only for the exact key; the reused copy must
        // equal what a fresh backup would save right now.
        if !preserve_existing_stage0_backup {
            for inp in inputs {
                let Some(hw_page) = backup_hw_page(inp.start_pos, &inp.page_table) else {
                    continue;
                };
                let key = HoistedBackupKey {
                    slot: inp.slot_id,
                    start_pos: inp.start_pos,
                    hw_page,
                };
                if inner.s0_hoist.take_matching(key) {
                    let fresh = Self::s0_backup_image(&inner, inp.slot_id, hw_page)?;
                    if inner.s0_hoist_snapshot.take().as_ref() != Some(&fresh) {
                        inner.s0_hoist_mismatches += 1;
                    }
                }
            }
        }
        inner.s0_hoist.invalidate();
        inner.s0_hoist_snapshot = None;
        // Validate the decode group together with any in-flight pipelined prefill slice: zero
        // shared slots and zero write/read aliasing of physical KV blocks across the two streams.
        let lane_slices: Vec<SeqExecutionSlice> = inner
            .prefill_lane
            .as_ref()
            .map(|l| vec![l.slice.clone()])
            .unwrap_or_default();
        Self::validate_slices_pre_exec(&inner, inputs, &lane_slices)?;
        if inner.prefill_lane.is_some() {
            inner.lane_op_log.push(MockLaneOp::DecodeStage0);
        }

        let layout = inner.layout;
        let idx_len = layout.idx_page_bytes;
        let mut seq_data = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0usize;

        for inp in inputs {
            let slot_idx = inp.slot_id.as_usize();
            let n = inp.tokens.len();
            total_tokens += n;
            let mut hidden_s0_vec = Vec::with_capacity(n);
            let mut tap_s0_vec = Vec::with_capacity(n);
            let mut post_gdn_s0 = Vec::with_capacity(n);
            let mut post_idx_s0 = Vec::with_capacity(n);

            for (i, &token) in inp.tokens.iter().enumerate() {
                let pos = inp.start_pos + i;
                let mut s0_state = inner.slots[slot_idx].gdn_s0;
                // Same rotary handling as `step_single_token` with `[r, r, r]` (image sequences).
                let r = pos.saturating_sub(inp.mrope_delta as usize);
                let emb = if r == pos {
                    token_embedding(token, pos)
                } else {
                    token_embedding(token, r.wrapping_mul(11))
                };
                for d in 0..GDN_DIM {
                    let mix = 0.82 * s0_state[d] + 0.18 * emb[d];
                    s0_state[d] = mix.tanh();
                }
                write_kv_token(
                    &mut inner.kv_blocks[0],
                    &layout,
                    &inp.page_table,
                    pos,
                    &s0_state,
                    0,
                )?;
                let attn_s0 =
                    attend_paged_kv(&inner.kv_blocks[0], &layout, &inp.page_table, pos, &s0_state)?;
                let mut hidden_s0 = [0.0f32; GDN_DIM];
                for d in 0..GDN_DIM {
                    hidden_s0[d] = (0.65 * s0_state[d] + 0.35 * attn_s0[d]).tanh();
                }
                let mut tap_s0 = [0.0f32; TAP_DIM / 2];
                for d in 0..(TAP_DIM / 2) {
                    tap_s0[d] = hidden_s0[d * 2];
                }
                inner.slots[slot_idx].gdn_s0 = s0_state;

                let page = inp.page_table[pos / (TOKENS_PER_PAGE as usize)];
                let blk = page.block_id().as_usize();
                let sub = page.sub_page() as usize;
                let idx_off = layout.idx_pooled_offset(0, sub);
                let s0_idx = inner.kv_blocks[0][blk][idx_off..idx_off + idx_len].to_vec();

                hidden_s0_vec.push(hidden_s0);
                tap_s0_vec.push(tap_s0);
                post_gdn_s0.push(s0_state);
                post_idx_s0.push(s0_idx);
            }
            seq_data.push(MockStage0SeqData {
                input: inp.clone(),
                hidden_s0: hidden_s0_vec,
                tap_s0: tap_s0_vec,
                post_gdn_s0,
                post_idx_s0,
            });
        }

        let batch_id = inner.next_pipe_batch_id;
        inner.next_pipe_batch_id += 1;
        inner.stage0_pending.insert(batch_id, seq_data);

        Ok(DecodeStage0Handle {
            batch_id,
            replay_bank: replay_bank & 1,
            total_tokens,
            num_seqs: inputs.len(),
            any_multi_decode: inputs.iter().any(|d| d.tokens.len() > 1),
            all_decode_gpu: false,
        })
    }

    fn bounce_and_launch_decode_stage1(
        &self,
        handle: DecodeStage0Handle,
    ) -> Result<DecodeStage1Handle> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        let pending = inner.stage0_pending.remove(&handle.batch_id).ok_or_else(|| {
            VegaError::Internal(format!(
                "mock bounce_and_launch_decode_stage1: unknown batch_id {}",
                handle.batch_id
            ))
        })?;
        if inner.stage1_prestaged.remove(&handle.batch_id) {
            inner.stats.decode_stage1_prestage_used += 1;
        }

        inner.stats.decode_sweeps += 1;
        let layout = inner.layout;
        let idx_len = layout.idx_page_bytes;
        let vocab_size = self.cfg.vocab_size;
        let mut outputs = Vec::with_capacity(pending.len());

        for seq in pending {
            let inp = &seq.input;
            let slot_idx = inp.slot_id.as_usize();
            let n = inp.tokens.len();
            inner.stats.decode_tokens_total += n as u64;

            let mut logits_per_token = Vec::with_capacity(n);
            let mut post_token_gdn = Vec::with_capacity(n);
            let mut post_token_taps = Vec::with_capacity(n);
            let mut post_token_tail_idx = Vec::with_capacity(n);

            for (i, &token) in inp.tokens.iter().enumerate() {
                let pos = inp.start_pos + i;

                // Bounce Stage 0 hidden + taps through real pinned StageLink!
                let mut h_bytes = [0u8; GDN_DIM * 4];
                for (d, &v) in seq.hidden_s0[i].iter().enumerate() {
                    h_bytes[d * 4..(d + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
                let mut t_bytes = [0u8; (TAP_DIM / 2) * 4];
                for (d, &v) in seq.tap_s0[i].iter().enumerate() {
                    t_bytes[d * 4..(d + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
                let ticket = inner.stage_link.send_stage0_to_host(&h_bytes, &t_bytes)?;
                let (hidden_in_s1, tap_in_s1) =
                    inner
                        .stage_link
                        .consume_host_to_stage1(ticket, |rx_h, rx_t| {
                            let mut h = [0.0f32; GDN_DIM];
                            for (d, dst) in h.iter_mut().enumerate() {
                                *dst = f32::from_le_bytes(rx_h[d * 4..(d + 1) * 4].try_into().unwrap());
                            }
                            let mut t = [0.0f32; TAP_DIM / 2];
                            for (d, dst) in t.iter_mut().enumerate() {
                                *dst = f32::from_le_bytes(rx_t[d * 4..(d + 1) * 4].try_into().unwrap());
                            }
                            Ok((h, t))
                        })?;
                inner.stats.stage_link_transfers = inner.stage_link.total_transfers();

                let mut s1_state = inner.slots[slot_idx].gdn_s1;
                for d in 0..GDN_DIM {
                    let mix = 0.78 * s1_state[d] + 0.22 * hidden_in_s1[d];
                    s1_state[d] = mix.tanh();
                }
                write_kv_token(
                    &mut inner.kv_blocks[1],
                    &layout,
                    &inp.page_table,
                    pos,
                    &s1_state,
                    1,
                )?;
                let attn_s1 =
                    attend_paged_kv(&inner.kv_blocks[1], &layout, &inp.page_table, pos, &s1_state)?;
                let mut final_hidden = [0.0f32; GDN_DIM];
                for d in 0..GDN_DIM {
                    final_hidden[d] = (0.60 * s1_state[d] + 0.40 * attn_s1[d]).tanh();
                }

                let slot = &mut inner.slots[slot_idx];
                slot.gdn_s1 = s1_state;
                slot.step_count = (pos as u64) + 1;
                slot.last_token = token.as_u32();
                for d in 0..(TAP_DIM / 2) {
                    slot.taps[d] = tap_in_s1[d];
                    slot.taps[TAP_DIM / 2 + d] = final_hidden[d * 2 + 1];
                }
                slot.taps_warm = true;
                slot.recent_tokens.push(token);
                if slot.recent_tokens.len() > 64 {
                    let drain = slot.recent_tokens.len() - 64;
                    slot.recent_tokens.drain(..drain);
                }

                // Assemble exact post-token GDN snapshot pairing Stage 0 state after token `i`
                // with Stage 1 state after token `i` (bitwise exact even if Stage 0 already ran ahead!).
                let mut snap_slot = slot.clone();
                snap_slot.gdn_s0 = seq.post_gdn_s0[i];
                post_token_gdn.push(snap_slot.serialize_gdn());
                post_token_taps.push(snap_slot.serialize_taps());

                let page = inp.page_table[pos / (TOKENS_PER_PAGE as usize)];
                let blk = page.block_id().as_usize();
                let sub = page.sub_page() as usize;
                let idx_off = layout.idx_pooled_offset(0, sub);
                let s1_idx = inner.kv_blocks[1][blk][idx_off..idx_off + idx_len].to_vec();
                post_token_tail_idx.push([seq.post_idx_s0[i].clone(), s1_idx]);

                let mut logits = project_logits(&final_hidden, vocab_size);
                let recent = &inner.slots[slot_idx].recent_tokens;
                for probe in &inner.probes {
                    if !probe.suffix_tokens.is_empty() && recent.ends_with(&probe.suffix_tokens) {
                        let win = probe.winning_token.as_usize();
                        if win < logits.len() {
                            logits[win] += probe.winning_logit;
                        }
                    }
                }
                for (suffix, &(win_tok, boost)) in &inner.extra_probes {
                    if !suffix.is_empty() && recent.len() >= suffix.len() {
                        let tail = &recent[recent.len() - suffix.len()..];
                        if tail.iter().map(|t| t.as_u32()).eq(suffix.iter().copied()) {
                            let win = win_tok.as_usize();
                            if win < logits.len() {
                                logits[win] += boost;
                            }
                        }
                    }
                }
                logits_per_token.push(logits);
            }

            outputs.push(DecodeSeqOutput {
                seq_id: inp.seq_id,
                logits_per_token,
                gpu_sampled: None,
                post_token_gdn,
                post_token_taps,
                post_token_tail_idx,
            });
        }

        inner.stage1_pending.insert(handle.batch_id, outputs);
        Ok(DecodeStage1Handle {
            batch_id: handle.batch_id,
            replay_bank: handle.replay_bank,
            total_tokens: handle.total_tokens,
            num_seqs: handle.num_seqs,
            any_multi_decode: handle.any_multi_decode,
            all_decode_gpu: handle.all_decode_gpu,
        })
    }

    /// Mock Stage 1 consumes no staged buffers; this only tracks the pre-stage protocol (a batch
    /// is pre-staged at most once, while its Stage 0 is pending) so runtime tests can count it.
    fn prestage_decode_stage1(&self, handle: &DecodeStage0Handle) -> Result<bool> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        if !inner.stage0_pending.contains_key(&handle.batch_id) {
            return Err(VegaError::Internal(format!(
                "mock prestage_decode_stage1: unknown batch_id {}",
                handle.batch_id
            )));
        }
        if !inner.stage1_prestaged.insert(handle.batch_id) {
            return Ok(false);
        }
        inner.stats.decode_stage1_prestaged += 1;
        Ok(true)
    }

    fn collect_decode_stage1(&self, handle: DecodeStage1Handle) -> Result<Vec<DecodeSeqOutput>> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        if Self::take_fault(&mut inner, MockFault::DecodeCollect) {
            inner.stage1_pending.remove(&handle.batch_id);
            return Err(VegaError::Internal("mock injected decode collect fault".into()));
        }
        if inner.prefill_lane.is_some() {
            inner.lane_op_log.push(MockLaneOp::DecodeCollect);
        }
        let outputs = inner.stage1_pending.remove(&handle.batch_id).ok_or_else(|| {
            VegaError::Internal(format!(
                "mock collect_decode_stage1: unknown batch_id {}",
                handle.batch_id
            ))
        })?;
        if self.nano_cross_step {
            inner.stats.nemo_cross_step_groups += 1;
        }
        Ok(outputs)
    }

    fn finalize_decode_group_verify(
        &self,
        _replay_bank: u8,
        _decisions: &[SlotVerifyDecision],
        _defer_stage0_rollback: bool,
    ) -> Result<()> {
        self.invalidate_s0_hoist();
        Ok(())
    }

    fn prestage_stage0_backup(
        &self,
        slot_id: SlotId,
        start_pos: usize,
        page_table: &[PageId],
    ) -> Result<bool> {
        let mut inner = self.inner.lock().unwrap();
        inner.s0_hoist.invalidate();
        inner.s0_hoist_snapshot = None;
        if slot_id.as_u16() >= self.cfg.max_slots {
            return Err(VegaError::InvalidLayout(format!(
                "slot {slot_id} >= max_slots {}",
                self.cfg.max_slots
            )));
        }
        let Some(hw_page) = backup_hw_page(start_pos, page_table) else {
            return Ok(false);
        };
        // Same eligibility as the HIP backend: Stage 0 idle and the slot not owned by a prefill lane.
        if !inner.stage0_pending.is_empty()
            || inner
                .prefill_lane
                .as_ref()
                .is_some_and(|l| l.slice.slot_id == slot_id)
        {
            return Ok(false);
        }
        let image = Self::s0_backup_image(&inner, slot_id, hw_page)?;
        inner.s0_hoist_snapshot = Some(image);
        inner.s0_hoist.record(HoistedBackupKey {
            slot: slot_id,
            start_pos,
            hw_page,
        });
        Ok(true)
    }

    fn rollback_solo_pw2_stage0(
        &self,
        _slot_id: SlotId,
        _bank0_n_keep: usize,
        _bank1_n_keep: usize,
        _bank0_start_pos: usize,
        _bank1_start_pos: usize,
        _page_table: &[PageId],
        _wait_stage0_first: bool,
    ) -> Result<()> {
        self.invalidate_s0_hoist();
        // On MockStageBackend, host-snapshot `rollback_slot_state` already restores both Stage 0
        // and Stage 1 GDN/tap/idx_pooled state; drop any orphaned Stage 0 pending batch cleanly.
        let mut inner = self.inner.lock().unwrap();
        inner.stage0_pending.clear();
        inner.stage1_prestaged.clear();
        Ok(())
    }

    fn execute_prefill_batch(
        &self,
        slices: &[SeqExecutionSlice],
    ) -> Result<Vec<PrefillStepOutput>> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        Self::reject_if_lane_active(&inner, "execute_prefill_batch")?;
        Self::validate_slices_pre_exec(&inner, &[], slices)?;
        if slices.len() > 1 && Self::take_fault(&mut inner, MockFault::CoalescedPrefill) {
            return Err(VegaError::Internal("mock coalesced prefill fault".into()));
        }
        inner
            .prefill_batch_log
            .push(slices.iter().map(|p| (p.seq_id, p.tokens.len())).collect());
        inner.stats.prefill_sweeps += 1;
        if slices.len() > 1 {
            inner.stats.coalesced_multi_prompt_sweeps += 1;
            inner.stats.coalesced_multi_prompt_tokens +=
                slices.iter().map(|p| p.tokens.len() as u64).sum::<u64>();
        }
        if let [slice] = slices {
            if Self::pipelined_eligible(slice) {
                let plan = plan_slice_micro_chunks(
                    slice.start_pos,
                    slice.tokens.len(),
                    &slice.checkpoint_lengths,
                    Self::mock_pipe_policy(slice.tokens.len()),
                )
                .map_err(VegaError::InvalidLayout)?;
                for &(lo, hi) in &plan.ranges {
                    inner.prefill_chunk_log.push(MockPrefillChunk {
                        seq_id: slice.seq_id,
                        lo: slice.start_pos + lo,
                        hi: slice.start_pos + hi,
                        interleaved: false,
                    });
                }
            }
        }
        Self::run_prefill_slices(&mut inner, self.cfg.vocab_size, slices)
    }

    fn execute_decode_batch(&self, inputs: &[DecodeSeqInput]) -> Result<Vec<DecodeSeqOutput>> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        Self::reject_if_lane_active(&inner, "execute_decode_batch")?;
        Self::validate_slices_pre_exec(&inner, inputs, &[])?;
        inner.stats.decode_sweeps += 1;
        Self::run_decode_slices(&mut inner, self.cfg.vocab_size, inputs)
    }

    fn execute_mixed_batch(&self, batch: &MixedBatchInput) -> Result<MixedBatchOutput> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        Self::reject_if_lane_active(&inner, "execute_mixed_batch")?;
        Self::validate_slices_pre_exec(&inner, &batch.decode_slices, &batch.prefill_slices)?;
        inner.stats.mixed_batch_sweeps += 1;
        let dec_toks: u64 = batch
            .decode_slices
            .iter()
            .map(|d| d.tokens.len() as u64)
            .sum();
        let pre_toks: u64 = batch
            .prefill_slices
            .iter()
            .map(|p| p.tokens.len() as u64)
            .sum();
        inner.stats.mixed_decode_tokens += dec_toks;
        inner.stats.mixed_prefill_tokens += pre_toks;
        if !batch.prefill_slices.is_empty() {
            inner.stats.prefill_sweeps += 1;
            if batch.prefill_slices.len() > 1 {
                inner.stats.coalesced_multi_prompt_sweeps += 1;
            }
        }
        if !batch.decode_slices.is_empty() {
            inner.stats.decode_sweeps += 1;
        }

        let decode_outputs =
            Self::run_decode_slices(&mut inner, self.cfg.vocab_size, &batch.decode_slices)?;
        let prefill_outputs =
            Self::run_prefill_slices(&mut inner, self.cfg.vocab_size, &batch.prefill_slices)?;
        Ok(MixedBatchOutput {
            decode_outputs,
            prefill_outputs,
        })
    }

    fn draft_dflash2_batch(&self, req: &DraftBatchInput) -> Result<DraftBatchOutput> {
        let mut inner = self.inner.lock().unwrap();
        inner.stats.draft_passes += 1;

        let mut results = Vec::with_capacity(req.slots.len());
        for slot_req in &req.slots {
            let slot_idx = slot_req.slot_id.as_usize();
            if slot_idx >= inner.slots.len() {
                return Err(VegaError::InvalidRequest(format!(
                    "draft slot {} out of bounds",
                    slot_req.slot_id
                )));
            }
            let used_warm_taps = inner.slots[slot_idx].taps_warm;
            if used_warm_taps {
                inner.stats.warm_tap_drafts += 1;
            } else {
                inner.stats.cold_tap_drafts += 1;
            }

            // Simulate a fast shadow rollout without mutating live KV blocks or live slot state.
            // Use an unconditional RAII Drop guard so even an early `?` error or panic ALWAYS
            // restores the slot and touched KV blocks before releasing the lock.
            struct ShadowRestoreGuard<'a> {
                inner: &'a mut MockInner,
                slot_idx: usize,
                saved_slot: Option<SlotState>,
                touched_blocks: HashMap<BlockId, [Vec<u8>; 2]>,
            }
            impl Drop for ShadowRestoreGuard<'_> {
                fn drop(&mut self) {
                    if let Some(saved) = self.saved_slot.take() {
                        self.inner.slots[self.slot_idx] = saved;
                    }
                    for (blk, [b0, b1]) in self.touched_blocks.drain() {
                        self.inner.kv_blocks[0][blk.as_usize()] = b0;
                        self.inner.kv_blocks[1][blk.as_usize()] = b1;
                    }
                }
            }

            let saved_slot = inner.slots[slot_idx].clone();
            let mut draft_tokens = Vec::with_capacity(slot_req.draft_tokens);
            let mut guard = ShadowRestoreGuard {
                inner: &mut inner,
                slot_idx,
                saved_slot: Some(saved_slot),
                touched_blocks: HashMap::new(),
            };
            let mut cur_tok = slot_req.seed_token;

            for k in 0..slot_req.draft_tokens {
                let pos = slot_req.next_pos + k;
                let page_idx = pos / (TOKENS_PER_PAGE as usize);
                if page_idx >= slot_req.page_table.len() {
                    break;
                }
                let blk = slot_req.page_table[page_idx].block_id();
                if blk.as_usize() >= guard.inner.kv_blocks[0].len() {
                    return Err(VegaError::InvalidLayout(format!(
                        "draft page_table references out-of-bounds block {blk}"
                    )));
                }
                guard.touched_blocks.entry(blk).or_insert_with(|| {
                    [
                        guard.inner.kv_blocks[0][blk.as_usize()].clone(),
                        guard.inner.kv_blocks[1][blk.as_usize()].clone(),
                    ]
                });

                let logits = Self::step_single_token(
                    guard.inner,
                    self.cfg.vocab_size,
                    slot_req.slot_id,
                    cur_tok,
                    pos,
                    [pos as u32; 3],
                    None,
                    &slot_req.page_table,
                    true,
                )?
                .unwrap();

                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (idx, &v) in logits.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best = idx;
                    }
                }

                // If cold taps (unwarmed) or configured mismatch period, perturb draft token
                // so tests verify both warm-tap high acceptance and exact rejection rollback!
                let mismatch = (!used_warm_taps && k == 0)
                    || (self.cfg.draft_mismatch_period > 0
                        && (pos + 1).is_multiple_of(self.cfg.draft_mismatch_period));
                let pred = if mismatch {
                    TokenId::new(((best + 1) % self.cfg.vocab_size) as u32)
                } else {
                    TokenId::new(best as u32)
                };
                draft_tokens.push(pred);
                cur_tok = pred;
            }
            drop(guard);

            results.push(DraftSlotResult {
                seq_id: slot_req.seq_id,
                draft_tokens,
                used_warm_taps,
                proposals: None,
            });
        }

        Ok(DraftBatchOutput { results })
    }

    fn reset_slot(&self, slot: SlotId) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        Self::reject_if_lane_slot(&inner, slot, "reset_slot")?;
        let idx = slot.as_usize();
        if idx >= inner.slots.len() {
            return Err(VegaError::InvalidRequest(format!("slot {slot} out of bounds")));
        }
        inner.slots[idx] = SlotState::default();
        Ok(())
    }

    fn snapshot_slot_gdn(&self, slot: SlotId) -> Result<Vec<u8>> {
        let mut inner = self.inner.lock().unwrap();
        Self::reject_if_lane_slot(&inner, slot, "snapshot_slot_gdn")?;
        let idx = slot.as_usize();
        if idx >= inner.slots.len() {
            return Err(VegaError::InvalidRequest(format!("slot {slot} out of bounds")));
        }
        let bytes = inner.slots[idx].serialize_gdn();
        inner.stats.gdn_d2h_bytes += bytes.len() as u64;
        Ok(bytes)
    }

    fn restore_slot_gdn(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        Self::reject_if_lane_slot(&inner, slot, "restore_slot_gdn")?;
        let idx = slot.as_usize();
        if idx >= inner.slots.len() {
            return Err(VegaError::InvalidRequest(format!("slot {slot} out of bounds")));
        }
        inner.slots[idx].deserialize_gdn(data)?;
        inner.stats.gdn_h2d_bytes += data.len() as u64;
        Ok(())
    }

    fn snapshot_slot_taps(&self, slot: SlotId) -> Result<Vec<u8>> {
        let inner = self.inner.lock().unwrap();
        let idx = slot.as_usize();
        if idx >= inner.slots.len() {
            return Err(VegaError::InvalidRequest(format!("slot {slot} out of bounds")));
        }
        Ok(inner.slots[idx].serialize_taps())
    }

    fn restore_slot_taps(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        let idx = slot.as_usize();
        if idx >= inner.slots.len() {
            return Err(VegaError::InvalidRequest(format!("slot {slot} out of bounds")));
        }
        inner.slots[idx].deserialize_taps(data)
    }

    fn rollback_slot_state(
        &self,
        slot: SlotId,
        gdn_bytes: &[u8],
        tap_bytes: &[u8],
        tail_page: Option<(PageId, &[Vec<u8>; 2])>,
    ) -> Result<()> {
        self.invalidate_s0_hoist();
        if let Some((page, stage_idx_bytes)) = tail_page {
            let mut inner = self.inner.lock().unwrap();
            let blk = page.block_id().as_usize();
            let sub = page.sub_page() as usize;
            let idx_off = inner.layout.idx_pooled_offset(0, sub);
            let idx_len = inner.layout.idx_page_bytes;
            if blk >= inner.kv_blocks[0].len() {
                return Err(VegaError::InvalidLayout(format!(
                    "rollback tail_page block {blk} out of bounds ({})",
                    inner.kv_blocks[0].len()
                )));
            }
            if stage_idx_bytes[0].len() != idx_len || stage_idx_bytes[1].len() != idx_len {
                return Err(VegaError::InvalidLayout(format!(
                    "rollback tail_page idx_pooled len mismatch: expected {idx_len} B per stage, got ({}, {})",
                    stage_idx_bytes[0].len(),
                    stage_idx_bytes[1].len()
                )));
            }
            inner.kv_blocks[0][blk][idx_off..idx_off + idx_len]
                .copy_from_slice(&stage_idx_bytes[0]);
            inner.kv_blocks[1][blk][idx_off..idx_off + idx_len]
                .copy_from_slice(&stage_idx_bytes[1]);
        }
        // Emulates the HIP device-side verify rollback: not a host-to-device GDN restore, so it
        // does not count toward `gdn_h2d_bytes` (which tracks cache-restore uploads only).
        {
            let mut inner = self.inner.lock().unwrap();
            let idx = slot.as_usize();
            if idx >= inner.slots.len() {
                return Err(VegaError::InvalidRequest(format!("slot {slot} out of bounds")));
            }
            inner.slots[idx].deserialize_gdn(gdn_bytes)?;
        }
        self.restore_slot_taps(slot, tap_bytes)
    }

    fn copy_kv_block_d2h(&self, block: BlockId) -> Result<[Vec<u8>; 2]> {
        let mut inner = self.inner.lock().unwrap();
        let idx = block.as_usize();
        if idx >= inner.kv_blocks[0].len() {
            return Err(VegaError::InvalidLayout(format!(
                "block {block} out of L1 capacity"
            )));
        }
        let b0 = inner.kv_blocks[0][idx].clone();
        let b1 = inner.kv_blocks[1][idx].clone();
        inner.stats.kv_d2h_bytes += (b0.len() + b1.len()) as u64;
        Ok([b0, b1])
    }

    fn copy_kv_block_h2d(&self, block: BlockId, stage_bytes: &[Vec<u8>; 2]) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        let idx = block.as_usize();
        let expected = inner.layout.total_block_bytes();
        if idx >= inner.kv_blocks[0].len() {
            return Err(VegaError::InvalidLayout(format!(
                "block {block} out of L1 capacity"
            )));
        }
        if stage_bytes[0].len() != expected || stage_bytes[1].len() != expected {
            return Err(VegaError::InvalidLayout(format!(
                "KV block H2D length mismatch: expected {expected} B per stage"
            )));
        }
        inner.kv_blocks[0][idx].copy_from_slice(&stage_bytes[0]);
        inner.kv_blocks[1][idx].copy_from_slice(&stage_bytes[1]);
        inner.stats.kv_h2d_bytes += (expected * 2) as u64;
        Ok(())
    }

    fn cow_copy_partial_block(
        &self,
        src: BlockId,
        dst: BlockId,
        valid_tokens: usize,
    ) -> Result<()> {
        self.invalidate_s0_hoist();
        if src == dst {
            return Ok(());
        }
        let mut inner = self.inner.lock().unwrap();
        let cap = inner.kv_blocks[0].len();
        let s = src.as_usize();
        let d = dst.as_usize();
        if s >= cap || d >= cap {
            return Err(VegaError::InvalidLayout(format!(
                "CoW copy block out of bounds: src={src}, dst={dst}, cap={cap}"
            )));
        }
        let layout = inner.layout;
        for stage_blocks in &mut inner.kv_blocks {
            let src_clone = stage_blocks[s].clone();
            layout.copy_prefix_tokens(&src_clone, &mut stage_blocks[d], valid_tokens)?;
        }
        inner.stats.cow_partial_copies += 1;
        Ok(())
    }

    fn load_elastic_vision(&self) -> Result<u64> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        inner.vision_loaded = true;
        inner.stats.vision_loaded = true;
        inner.stats.vision_vram_bytes = MOCK_VISION_VRAM_BYTES;
        Ok(MOCK_VISION_VRAM_BYTES)
    }

    fn unload_elastic_vision(&self) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        inner.vision_loaded = false;
        inner.stats.vision_loaded = false;
        inner.stats.vision_vram_bytes = 0;
        Ok(())
    }

    fn is_vision_loaded(&self) -> bool {
        self.inner.lock().unwrap().vision_loaded
    }

    fn vision_geometry(&self) -> Option<VitGeometry> {
        Some(VitGeometry::default())
    }

    fn encode_image(&self, prepared: &PreparedImage) -> Result<EncodedImage> {
        self.invalidate_s0_hoist();
        let out_dim = VitGeometry::default().out_dim;
        let n_tok = prepared.n_tokens();
        let mut emb = vec![0.0_f32; n_tok * (out_dim as usize)];
        let hb = prepared.hash.as_bytes();
        let seed = u32::from_le_bytes([hb[0], hb[1], hb[2], hb[3]]);
        for t in 0..n_tok {
            let px_sample = prepared
                .chw_f32
                .get(t % prepared.chw_f32.len().max(1))
                .copied()
                .unwrap_or(0.0);
            for d in 0..(out_dim as usize) {
                let h = splitmix32(seed ^ ((t as u32).wrapping_mul(0x9E37_79B9)) ^ (d as u32));
                emb[t * (out_dim as usize) + d] =
                    (((h as f32) / (u32::MAX as f32)) * 2.0 - 1.0) * 0.5 + px_sample * 0.1;
            }
        }
        Ok(EncodedImage {
            nx: prepared.nx,
            ny: prepared.ny,
            out_dim,
            hash: prepared.hash,
            embeddings: Arc::new(emb),
        })
    }

    fn stats(&self) -> BackendStats {
        let inner = self.inner.lock().unwrap();
        let mut s = inner.stats.clone();
        s.s0_backup_hoists = inner.s0_hoist.issued;
        s.s0_backup_hoist_hits = inner.s0_hoist.hits;
        s.s0_backup_hoist_drops = inner.s0_hoist.key_misses + inner.s0_hoist.invalidations;
        s.s0_backup_hoist_mismatches = inner.s0_hoist_mismatches;
        s
    }

    fn can_interleave_prefill(&self, slice: &SeqExecutionSlice) -> bool {
        Self::pipelined_eligible(slice)
    }

    fn begin_pipelined_prefill(&self, slice: &SeqExecutionSlice) -> Result<PipelinedPrefillHandle> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        Self::reject_if_lane_active(&inner, "begin_pipelined_prefill")?;
        if !Self::pipelined_eligible(slice) {
            return Err(VegaError::InvalidRequest(format!(
                "slice of {} tokens for seq {} is not eligible for pipelined prefill",
                slice.tokens.len(),
                slice.seq_id
            )));
        }
        Self::validate_slices_pre_exec(&inner, &[], std::slice::from_ref(slice))?;
        let busy_slot = inner
            .stage0_pending
            .values()
            .flatten()
            .any(|d| d.input.slot_id == slice.slot_id);
        if busy_slot {
            return Err(VegaError::Internal(format!(
                "pipelined prefill slot {} has an in-flight decode batch",
                slice.slot_id
            )));
        }
        let plan = plan_slice_micro_chunks(
            slice.start_pos,
            slice.tokens.len(),
            &slice.checkpoint_lengths,
            Self::mock_pipe_policy(slice.tokens.len()),
        )
        .map_err(VegaError::InvalidLayout)?;
        let id = inner.next_prefill_id;
        inner.next_prefill_id += 1;
        inner.prefill_lane = Some(MockPrefillLane {
            id,
            slice: slice.clone(),
            ranges: plan.ranges.clone(),
            checkpoints: Vec::new(),
            final_logits: None,
        });
        Ok(PipelinedPrefillHandle::new(
            id,
            slice.seq_id,
            slice.slot_id,
            plan.ranges,
        ))
    }

    fn launch_pipelined_prefill_stage0(&self, handle: &mut PipelinedPrefillHandle) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        let lane = inner
            .prefill_lane
            .as_ref()
            .filter(|l| l.id == handle.prefill_id())
            .ok_or_else(|| VegaError::Internal("mock prefill lane not active".into()))?;
        let start_pos = lane.slice.start_pos;
        let seq_id = lane.slice.seq_id;
        let k = handle.claim_stage0()?;
        let (lo, hi) = handle.micro_chunks()[k];
        if Self::take_fault(&mut inner, MockFault::PrefillStage0) {
            return Err(VegaError::Internal("mock injected prefill Stage 0 fault".into()));
        }
        inner.prefill_chunk_log.push(MockPrefillChunk {
            seq_id,
            lo: start_pos + lo,
            hi: start_pos + hi,
            interleaved: true,
        });
        inner.lane_op_log.push(MockLaneOp::PrefillStage0(k));
        Ok(())
    }

    fn launch_pipelined_prefill_stage1(&self, handle: &mut PipelinedPrefillHandle) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        if !inner
            .prefill_lane
            .as_ref()
            .is_some_and(|l| l.id == handle.prefill_id())
        {
            return Err(VegaError::Internal("mock prefill lane not active".into()));
        }
        let k = handle.claim_stage1()?;
        if Self::take_fault(&mut inner, MockFault::PrefillStage1) {
            return Err(VegaError::Internal("mock injected prefill Stage 1 fault".into()));
        }
        inner.lane_op_log.push(MockLaneOp::PrefillStage1(k));
        let mut lane = inner.prefill_lane.take().expect("checked above");
        let (lo, hi) = lane.ranges[k];
        let is_last = k + 1 == lane.ranges.len();
        let abs_lo = lane.slice.start_pos + lo;
        let abs_hi = lane.slice.start_pos + hi;
        let sub = SeqExecutionSlice {
            seq_id: lane.slice.seq_id,
            slot_id: lane.slice.slot_id,
            tokens: lane.slice.tokens[lo..hi].to_vec(),
            start_pos: abs_lo,
            page_table: lane.slice.page_table.clone(),
            checkpoint_lengths: lane
                .slice
                .checkpoint_lengths
                .iter()
                .copied()
                .filter(|&cp| cp > abs_lo && cp <= abs_hi)
                .collect(),
            compute_final_logits: is_last && lane.slice.compute_final_logits,
            image_spans: Vec::new(),
            image_embeds: Vec::new(),
            park_checkpoint: lane
                .slice
                .park_checkpoint
                .filter(|t| t.prefix_len > abs_lo && t.prefix_len <= abs_hi),
        };
        let res = Self::run_prefill_slices(&mut inner, self.cfg.vocab_size, &[sub]);
        let res = res.and_then(|mut outs| {
            outs.pop()
                .ok_or_else(|| VegaError::Internal("mock micro-chunk produced no output".into()))
        });
        match res {
            Ok(out) => {
                lane.checkpoints.extend(out.checkpoints);
                if is_last {
                    lane.final_logits = out.final_logits;
                }
                inner.stats.prefill_sweeps += 1;
                inner.prefill_lane = Some(lane);
                Ok(())
            }
            Err(e) => {
                inner.prefill_lane = Some(lane);
                Err(e)
            }
        }
    }

    fn finish_pipelined_prefill(&self, handle: PipelinedPrefillHandle) -> Result<PrefillStepOutput> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        if !inner
            .prefill_lane
            .as_ref()
            .is_some_and(|l| l.id == handle.prefill_id())
        {
            return Err(VegaError::Internal("mock prefill lane not active".into()));
        }
        if !handle.all_launched() {
            return Err(VegaError::Internal(format!(
                "finish_pipelined_prefill with {} of {} micro-chunks launched",
                handle.stage1_launched(),
                handle.num_micro_chunks()
            )));
        }
        let lane = inner.prefill_lane.take().expect("checked above");
        Ok(PrefillStepOutput {
            seq_id: lane.slice.seq_id,
            final_logits: lane.final_logits,
            checkpoints: lane.checkpoints,
        })
    }

    fn abort_pipelined_prefill(&self, handle: PipelinedPrefillHandle) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut inner = self.inner.lock().unwrap();
        if inner
            .prefill_lane
            .as_ref()
            .is_some_and(|l| l.id == handle.prefill_id())
        {
            inner.prefill_lane = None;
        }
        Ok(())
    }

    fn readmit_parked_slot(&self, slot: SlotId, expected_gdn: Option<&[u8]>) -> Result<()> {
        self.invalidate_s0_hoist();
        let inner = self.inner.lock().unwrap();
        let idx = slot.as_usize();
        if idx >= inner.slots.len() {
            return Err(VegaError::InvalidRequest(format!("slot {slot} out of bounds")));
        }
        Self::reject_if_lane_slot(&inner, slot, "readmit_parked_slot")?;
        let in_flight = inner
            .stage0_pending
            .values()
            .flatten()
            .any(|d| d.input.slot_id == slot);
        if in_flight {
            return Err(VegaError::Internal(format!(
                "parked slot {slot} has an in-flight decode batch"
            )));
        }
        // Strict oracle check: the parked slot must hold EXACTLY the checkpoint's bytes.
        let expected = expected_gdn.ok_or_else(|| {
            VegaError::Internal("mock readmit_parked_slot needs the expected GDN bytes".into())
        })?;
        if inner.slots[idx].serialize_gdn() != expected {
            return Err(VegaError::Internal(format!(
                "parked slot {slot} state diverged from its checkpoint"
            )));
        }
        Ok(())
    }
}

fn token_embedding(token: TokenId, pos: usize) -> [f32; GDN_DIM] {
    let mut out = [0.0f32; GDN_DIM];
    let t = token.as_u32().wrapping_mul(0x9E37_79B9);
    let p = (pos as u32).wrapping_mul(0x85EB_CA6B);
    for (i, dst) in out.iter_mut().enumerate() {
        let h = splitmix32(
            t ^ p.rotate_left((i as u32) & 31) ^ (i as u32).wrapping_mul(0x27D4_EB2D),
        );
        // Deterministic signed value in [-1.0, 1.0]
        *dst = ((h as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
    }
    out
}

#[inline]
fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E37_79B9);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
    x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

fn write_kv_token(
    stage_blocks: &mut [Vec<u8>],
    layout: &K8V4BlockLayout,
    page_table: &[PageId],
    pos: usize,
    state: &[f32; GDN_DIM],
    stage_salt: u32,
) -> Result<()> {
    let page = page_table[pos / (TOKENS_PER_PAGE as usize)];
    let blk = page.block_id().as_usize();
    if blk >= stage_blocks.len() {
        return Err(VegaError::InvalidLayout(format!(
            "page_table referenced out-of-range block {blk}"
        )));
    }
    let tok_in_block = pos % (TOKENS_PER_BLOCK as usize);
    let page_in_block = page.sub_page() as usize;

    // Build K (64 elems) and V (64 elems) from state
    let mut k_vec = [0.0f32; KV_ELEMS];
    let mut v_vec = [0.0f32; KV_ELEMS];
    let sign = if stage_salt == 0 { 1.0f32 } else { -1.0f32 };
    for i in 0..KV_ELEMS {
        let a = state[i % GDN_DIM];
        let b = state[(i + 7) % GDN_DIM];
        k_vec[i] = (a * 0.7 + b * 0.3 * sign).clamp(-2.0, 2.0);
        v_vec[i] = (b * 0.8 - a * 0.2 * sign).clamp(-2.0, 2.0);
    }

    let mut k8 = Vec::with_capacity(layout.k_row_bytes);
    quantize_k8_row(&k_vec, &mut k8)?;
    let mut v4 = Vec::with_capacity(layout.v_row_bytes);
    quantize_q4_0_row(&v_vec, &mut v4)?;

    let block_buf = &mut stage_blocks[blk];
    let k_off = layout.k_offset(0, tok_in_block);
    block_buf[k_off..k_off + layout.k_row_bytes].copy_from_slice(&k8);

    let v_off = layout.v_offset(0, tok_in_block);
    block_buf[v_off..v_off + layout.v_row_bytes].copy_from_slice(&v4);

    // Update paged FP32 idx_pooled row (elementwise max/avg over the 4-token page)
    let idx_off = layout.idx_pooled_offset(0, page_in_block);
    let slot_in_page = pos % (TOKENS_PER_PAGE as usize);
    for d in 0..IDX_DIM {
        let cur_val = k_vec[d * 4];
        let byte_off = idx_off + d * 4;
        let updated = if slot_in_page == 0 {
            cur_val
        } else {
            let prev = f32::from_le_bytes(block_buf[byte_off..byte_off + 4].try_into().unwrap());
            prev.max(cur_val)
        };
        block_buf[byte_off..byte_off + 4].copy_from_slice(&updated.to_le_bytes());
    }
    Ok(())
}

fn attend_paged_kv(
    stage_blocks: &[Vec<u8>],
    layout: &K8V4BlockLayout,
    page_table: &[PageId],
    pos: usize,
    query_state: &[f32; GDN_DIM],
) -> Result<[f32; GDN_DIM]> {
    // Attend over recent window + strided sparse pages via paged idx_pooled (mirrors QSA top-k!)
    // so both short and 4k+ long sequences stay fast while genuinely reading every page_table entry.
    let num_pages = (pos / (TOKENS_PER_PAGE as usize)) + 1;
    let mut selected_pages: Vec<usize> = Vec::new();

    if num_pages <= 16 {
        selected_pages.extend(0..num_pages);
    } else {
        // Score every page using paged FP32 idx_pooled directly through page_table
        let mut page_scores: Vec<(usize, f32)> = Vec::with_capacity(num_pages);
        for (p_idx, &page) in page_table.iter().enumerate().take(num_pages) {
            let blk = page.block_id().as_usize();
            let sub = page.sub_page() as usize;
            let idx_off = layout.idx_pooled_offset(0, sub);
            let buf = &stage_blocks[blk];
            let mut dot = 0.0f32;
            for (d, &q_val) in query_state.iter().enumerate().take(IDX_DIM) {
                let b = idx_off + d * 4;
                let idx_val = f32::from_le_bytes(buf[b..b + 4].try_into().unwrap());
                dot += q_val * idx_val;
            }
            page_scores.push((p_idx, dot));
        }
        // Always include the first 2 pages (sink/prefix), the latest 4 pages (local window),
        // and top-10 scored pages by paged idx_pooled!
        let mut chosen = vec![false; num_pages];
        for flag in chosen.iter_mut().take(2) {
            *flag = true;
        }
        for flag in chosen.iter_mut().skip(num_pages - 4) {
            *flag = true;
        }
        page_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(p, _) in page_scores.iter().take(10) {
            chosen[p] = true;
        }
        for (p, &flag) in chosen.iter().enumerate() {
            if flag {
                selected_pages.push(p);
            }
        }
    }

    let mut q_vec = [0.0f32; KV_ELEMS];
    for i in 0..KV_ELEMS {
        q_vec[i] = query_state[i % GDN_DIM];
    }

    let mut scores = Vec::new();
    let mut vals: Vec<Vec<f32>> = Vec::new();
    let mut k_tmp = Vec::with_capacity(KV_ELEMS);

    for p_idx in selected_pages {
        let page = page_table[p_idx];
        let blk = page.block_id().as_usize();
        let sub = page.sub_page() as usize;
        let buf = &stage_blocks[blk];

        let page_start_tok = p_idx * (TOKENS_PER_PAGE as usize);
        let page_end_tok = (page_start_tok + (TOKENS_PER_PAGE as usize)).min(pos + 1);
        for t in page_start_tok..page_end_tok {
            let tok_in_block = sub * (TOKENS_PER_PAGE as usize) + (t - page_start_tok);
            let k_off = layout.k_offset(0, tok_in_block);
            let v_off = layout.v_offset(0, tok_in_block);

            k_tmp.clear();
            dequantize_k8_row(&buf[k_off..k_off + layout.k_row_bytes], &mut k_tmp)?;
            let mut dot = 0.0f64;
            for i in 0..KV_ELEMS {
                dot += f64::from(q_vec[i]) * f64::from(k_tmp[i]);
            }
            scores.push(dot / (KV_ELEMS as f64).sqrt());

            let mut v_row = Vec::with_capacity(KV_ELEMS);
            dequantize_q4_0_row(&buf[v_off..v_off + layout.v_row_bytes], &mut v_row)?;
            vals.push(v_row);
        }
    }

    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut weights = Vec::with_capacity(scores.len());
    let mut sum_w = 0.0f64;
    for s in scores {
        let w = (s - max_s).exp();
        weights.push(w);
        sum_w += w;
    }

    let mut out = [0.0f32; GDN_DIM];
    for (w, v_row) in weights.iter().zip(vals.iter()) {
        let wn = (*w / sum_w.max(1e-12)) as f32;
        for i in 0..GDN_DIM {
            out[i] += wn * (0.5 * v_row[i] + 0.5 * v_row[i + GDN_DIM]);
        }
    }
    Ok(out)
}

fn project_logits(hidden: &[f32; GDN_DIM], vocab_size: usize) -> Vec<f32> {
    let mut logits = Vec::with_capacity(vocab_size);
    for v in 0..vocab_size {
        let base = (v as u32).wrapping_mul(0x045D_9F3B);
        let mut acc = 0.0f32;
        // Sparse 8-tap deterministic projection (fast even for large vocabs, rich distinct logits)
        for j in 0..8 {
            let h = splitmix32(base ^ (j as u32).wrapping_mul(0x9E37_79B9));
            let idx = (h as usize) % GDN_DIM;
            let w = (((h >> 8) as f32) / ((u32::MAX >> 8) as f32)) * 2.0 - 1.0;
            acc += hidden[idx] * w;
        }
        logits.push(acc * 3.0);
    }
    logits
}

#[cfg(test)]
mod tests {
    use vegart_core::SeqId;

    use super::*;

    #[test]
    fn mock_backend_divergent_continuation_after_page_aligned_checkpoint_matches_cold_bitwise() {
        let backend_a = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let backend_cold = MockStageBackend::new(MockBackendConfig::default()).unwrap();

        // Shared 76-token prefix (page-4 aligned: 19 closed pages, 12 tokens into block 1)
        let prefix: Vec<TokenId> = (0..76).map(|i| TokenId::new((i * 13 + 5) % 200)).collect();
        let mut prompt_a = prefix.clone();
        prompt_a.extend((0..74).map(|i| TokenId::new((i * 7 + 11) % 200)));

        // Completely divergent continuation after token 76!
        let mut prompt_b = prefix;
        prompt_b.extend((0..60).map(|i| TokenId::new((i * 23 + 91) % 200)));

        let pt_a: Vec<PageId> = (0u32..3).flat_map(|b| BlockId(b).pages()).collect();
        backend_a.reset_slot(SlotId(0)).unwrap();
        let out_a = backend_a
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(1),
                slot_id: SlotId(0),
                tokens: prompt_a,
                start_pos: 0,
                page_table: pt_a,
                checkpoint_lengths: vec![76],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        let cp76 = &out_a[0].checkpoints[0];
        assert_eq!(cp76.prefix_len, 76);

        // Cold reference on a completely separate backend instance!
        let cold_pt: Vec<PageId> = (0u32..3).flat_map(|b| BlockId(b).pages()).collect();
        backend_cold.reset_slot(SlotId(0)).unwrap();
        let cold_b = backend_cold
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(99),
                slot_id: SlotId(0),
                tokens: prompt_b.clone(),
                start_pos: 0,
                page_table: cold_pt,
                checkpoint_lengths: vec![],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        let cold_b_logits = cold_b[0].final_logits.as_ref().unwrap();

        // Restore checkpoint 76 onto slot 1 using CoW-copied blocks 10..13 and run divergent suffix!
        let b0_bytes = backend_a.copy_kv_block_d2h(BlockId(0)).unwrap();
        backend_a.copy_kv_block_h2d(BlockId(10), &b0_bytes).unwrap();
        backend_a
            .cow_copy_partial_block(BlockId(1), BlockId(11), 12)
            .unwrap();

        let restored_pt: Vec<PageId> = [BlockId(10), BlockId(11), BlockId(12)]
            .into_iter()
            .flat_map(BlockId::pages)
            .collect();
        backend_a.reset_slot(SlotId(1)).unwrap();
        backend_a.restore_slot_gdn(SlotId(1), &cp76.gdn_state).unwrap();
        backend_a.restore_slot_taps(SlotId(1), &cp76.tap_state).unwrap();

        let resumed_b = backend_a
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(2),
                slot_id: SlotId(1),
                tokens: prompt_b[76..].to_vec(),
                start_pos: 76,
                page_table: restored_pt,
                checkpoint_lengths: vec![],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        let resumed_b_logits = resumed_b[0].final_logits.as_ref().unwrap();

        assert_eq!(
            cold_b_logits, resumed_b_logits,
            "divergent continuation after checkpoint + CoW partial block must match cold prefill bitwise"
        );
    }
}
