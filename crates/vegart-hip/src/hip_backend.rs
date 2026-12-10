//! Production dual-MI50 (`gfx906`, fixed `PP=2`) `StageBackend` over `libvegart_kernels.a`.
//!
//! All `unsafe` FFI interactions stay strictly confined to `vegart-hip` per `AGENTS.md`:
//! - Validates `vegart_device_count() >= 2` and exact ABI v2 descriptor sizes at startup.
//! - Zero-copy maps the model `.gguf`, repacks planar `Q6_K` & SoA `Q8_0` matrices at load time,
//!   and uploads Stage 0 (`0..layer_split`) + Stage 1 (`layer_split..n_layers`) weights into
//!   stage-tagged `DeviceBuf`s (100% HBM2 resident experts, zero CPU misses / doorbells).
//! - Bounces inter-stage hidden states (`[total_tokens, 4 * 2560]` FP32) and Stage 0 DFlash2 taps
//!   through the 4-slot pinned host-RAM `StageLink` (`hipDeviceCanAccessPeer = 0` KVM safe).
//! - Enforces writable physical-block disjointness, sticky `device_error_mailbox` NaN checks,
//!   strict causal `idx_pooled`, and full dual-stage `quiesce()` on failure.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

fn profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("VEGART_PROFILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// Decide whether this decode stage launch bypasses its HIP graph so `StagePhaseTimer` inside
/// `stage_forward.cu` can time it (graph replays never enter the C++ forward). Call exactly once
/// per stage launch and reuse the answer for every graph decision of that launch.
///
/// - `VEGART_STAGE_PROFILE_ONCE=1`: bypass the first launch per `(stage, n_tok == 4 | 8 | >= 12)`
///   (the kernel's own once-mask then prints it).
/// - `VEGART_STAGE_PROFILE_EVERY=N` (with `VEGART_STAGE_PROFILE=1` so the kernel prints every
///   ungraphed launch): bypass every `N`-th launch per `(stage, n_tok)` for a sampled breakdown.
fn stage_profile_bypass_graph(stage: StageId, total_tokens: usize) -> bool {
    static MODE: OnceLock<(bool, u64)> = OnceLock::new();
    let (once, every) = *MODE.get_or_init(|| {
        let once = std::env::var("VEGART_STAGE_PROFILE_ONCE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let every = std::env::var("VEGART_STAGE_PROFILE_EVERY")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        (once, every)
    });
    let s = stage.device_ordinal() as usize;
    if every > 0 {
        static COUNTS: [[AtomicU64; 17]; 2] = [const { [const { AtomicU64::new(0) }; 17] }; 2];
        let n = COUNTS[s.min(1)][total_tokens.min(16)].fetch_add(1, Ordering::Relaxed);
        return n % every == every - 1;
    }
    if !once {
        return false;
    }
    let bucket = if total_tokens == 8 {
        0u8
    } else if total_tokens >= 12 {
        1u8
    } else if total_tokens == 4 {
        2u8
    } else {
        return false;
    };
    let bit = 1u8 << ((s as u8) * 3 + bucket);
    static SEEN: AtomicU8 = AtomicU8::new(0);
    (SEEN.fetch_or(bit, Ordering::Relaxed) & bit) == 0
}

use std::sync::Arc;

use vegart_core::dflash2_pack::{Df2pPack, parse_draft_vocab_bin};
use vegart_core::gguf::{GgufFile, GgufValue};
use vegart_core::quant::{GgmlType, K8V4BlockLayout};
use vegart_core::repack::{repack_q6_k_planar, repack_q8_0_soa};
use vegart_core::vision::mrope_pos_at;
use vegart_core::{
    BlockId, EncodedImage, LayerId, LayerKind, ModelSpec, PageId,
    PleIoMode, PreparedImage, Qwen38FlashNextSpec, Result, RuntimeConfig, SlotId, StageId, TokenId,
    VegaError, VitGeometry,
};

use crate::backend::{
    BackendStats, CoalescedPrefillLimits, DRAFT_PROPOSAL_WIDTH, DecodeSeqInput, DecodeSeqOutput,
    DecodeStage0Handle,
    DecodeStage1Handle, DecodeStageTimings, DraftBatchInput, DraftBatchOutput,
    DraftCalibrationStatus, DraftProposal, DraftSlotResult, GpuRowSampleRequest, GpuSampledRow,
    GpuVerifyStats, MixedBatchInput, MixedBatchOutput, PipelinedPrefillHandle,
    PrefillCheckpointCapture, PrefillSliceTiming, PrefillStepOutput, SeqExecutionSlice,
    SlotVerifyDecision, StageBackend,
};
use crate::backup_hoist::{HoistedBackupKey, Stage0BackupHoist, backup_hw_page};
use crate::ffi::{
    VEGA_BATCH_DECODE, VEGA_BATCH_MIXED, VEGA_BATCH_PREFILL, VEGA_DENSE_PREFILL_MIN_TOKENS,
    VEGA_MEMCPY_D2D, VEGA_MEMCPY_D2H,
    VEGA_MEMCPY_H2D, VEGA_STEP_FLAG_BATCH_INVARIANT, VEGA_STEP_FLAG_CAUSAL_IDX_POOLED,
    VEGA_STEP_FLAG_RECORD_REPLAY, VEGART_FFI_ABI_VERSION, VEGART_WEIGHTS_ABI_VERSION,
    VEGA_DF2_CAL_DEPTHS, VEGA_OK, VegaDFlash2Context, VegaDFlash2CtxUpdateItem,
    VegaDFlash2DraftDesc, VegaDFlash2LayerWeights, VegaDf2DraftCalibration,
    VegaHcWeights, VegaKvPoolDesc, VegaLayerMoeWeights, VegaLayerWeights, VegaPlanarQ6KView,
    VegaQ4TiledMat, VegaSampleDesc, VegaSoaQ80View, VegaSpecVerifyStats, VegaStageContext,
    VegaStageStepParams, VegaVisionContext, VegaVisionLayerWeights, check_status, vegart_cow_copy_partial_block,
    vegart_device_count, vegart_device_mem_info, vegart_dflash2_context_update,
    vegart_dflash2_context_update_batch,
    vegart_dflash2_draft_batch, vegart_dflash2_draft_batch_graph_body,
    vegart_dflash2_get_draft_calibration, vegart_dflash2_set_draft_calibration,
    vegart_dflash2_upload_draft_graph_args, vegart_gdn_restore_h2d, vegart_gdn_restore_h2d_range,
    vegart_gdn_snapshot_d2h,
    vegart_gpu_sample_batch_fast, vegart_kv_block_d2h, vegart_kv_block_h2d, vegart_memcpy_async,
    vegart_memset_zero, vegart_rocblas_create, vegart_rocblas_destroy, vegart_set_device,
    vegart_stage_backup_slot_state, vegart_stage_quiesce, vegart_stage_replay_rollback,
    vegart_stage0_forward, vegart_stage1_forward, vegart_vision_forward,
};
use crate::graph::{GraphCache, GraphKey};
use crate::host_map::HostFileMap;
use crate::l1_sizing::{ELASTIC_VISION_RESERVE_MIB, L1_BASE_BLOCKS, L1GpuBudget, plan_l1_auto_blocks};
use crate::mem::{DeviceBuf, PinnedBuf, PodZeroable};
use crate::pipe_plan::{
    PIPELINED_PREFILL_MIN_TOKENS, PipeChunkPolicy, PipeTuning, plan_micro_chunks,
};
use crate::stage_link::StageLink;
use crate::stream::{HipEvent, HipStream, StreamKind};

mod coalesced_prefill;
mod prefill_lane;
use prefill_lane::{HipPrefillLane, PrefillLaneBuffers, idle_prefill_lane_enabled};

const DEFAULT_SCRATCH_BYTES: usize = 640 * 1024 * 1024; // 640 MiB pre-allocated per stage (supports 262k QSA scores)
const GPU_SAMPLE_MAX_ROWS: usize = 64;
const REPLAY_MAX_TOKENS: usize = 64; // Supports up to 8 slots x 8 verify tokens (2 banks x 32 toks)
const REPLAY_BANK_CAP: usize = REPLAY_MAX_TOKENS / 2; // 32 tokens per double-buffered ReplaySSM bank
const GDN_CONV_CHANNELS: usize = 10_240;
const GDN_HV: usize = 48;
const QSA_IDX_DIM: usize = 128;
const DFLASH2_RING_SLOTS: usize = 2064;
const DFLASH2_SCRATCH_BYTES: usize = 32 * 1024 * 1024; // 32 MiB pre-allocated on Stage 1
const DFLASH2_MAX_DRAFT: usize = 7; // Block-8 DFlash2 = 1 anchor + 7 masked positions
const ROPE_MAX_POS: usize = 262_144;
const ROPE_N_ROT: usize = 64;
const DEFAULT_ROPE_THETA: f64 = 10_000_000.0;
const DEFAULT_RMS_EPS: f32 = 1e-6;

const PLE_N_HEADS: usize = 16;
const PLE_ROW_BYTES: usize = 90; // 160 elems IQ4_NL = 5 * 18 B
const PLE_TOKEN_BYTES: usize = PLE_N_HEADS * PLE_ROW_BYTES; // 1,440 B/tok
const PLE_HIST_BYTES: usize = 10_240 * 9 * std::mem::size_of::<f32>(); // 368,640 B/slot
const PLE_PREV_TOK_BYTES: usize = 2 * std::mem::size_of::<i32>(); // 8 B/slot

const DEFAULT_PLE_MULTS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
const DEFAULT_PLE_VOCAB: [u64; PLE_N_HEADS] = [
    20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069, 20_000_077,
    20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159, 20_000_161, 20_000_171,
];
const DEFAULT_PLE_OFFSET: [u64; PLE_N_HEADS] = [
    0, 20_000_003, 40_000_026, 60_000_059, 80_000_106, 100_000_165, 120_000_228, 140_000_297,
    160_000_374, 180_000_455, 200_000_548, 220_000_655, 240_000_802, 260_000_955, 280_001_114,
    300_001_275,
];
const DEFAULT_PLE_EOS_TOKEN_ID: i32 = 248_044;

/// Zero-syscall demand-paged `mmap` reader for shard 2 (`per_layer_token_embd.weight`, 28.8 GB IQ4_NL).
/// Uses read-only `MAP_SHARED` (no `mlock` — identical page-cache footprint to `pread`) plus
/// Linux `MADV_WILLNEED` batch prefetch so cold multi-token NVMe gathers run concurrently!
struct PleShardReader {
    mapped: HostFileMap,
    tensor_file_offset: u64,
    num_rows: u64,
    mult: [u64; 3],
    vocab: [u64; PLE_N_HEADS],
    offset: [u64; PLE_N_HEADS],
    eos_token_id: i32,
}

impl PleShardReader {
    fn open(ple_path: &Path, shard1: &GgufFile, ple_io: PleIoMode) -> Result<Self> {
        let header = GgufFile::parse_header_from_file(ple_path)?;
        let info = header
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or_else(|| {
                VegaError::GgufParse(format!(
                    "PLE shard '{}' missing 'per_layer_token_embd.weight'",
                    ple_path.display()
                ))
            })?;
        if info.ggml_type != vegart_core::quant::GgmlType::Iq4Nl || info.dims.len() < 2 {
            return Err(VegaError::GgufParse(format!(
                "PLE tensor has unexpected type {:?} or dims {:?}",
                info.ggml_type, info.dims
            )));
        }
        let row_bytes = info.ggml_type.tensor_bytes(info.dims[0], 1)? as usize;
        if row_bytes != PLE_ROW_BYTES {
            return Err(VegaError::GgufParse(format!(
                "PLE row_bytes={row_bytes} != expected {PLE_ROW_BYTES}"
            )));
        }

        let mut mult = DEFAULT_PLE_MULTS;
        if let Some(arr) = shard1
            .metadata
            .get("qwen4exp.ple.layer_multipliers")
            .and_then(GgufValue::as_array)
        {
            if arr.len() >= 3 {
                for (dst, item) in mult.iter_mut().zip(arr.iter()) {
                    if let Some(v) = item.as_u64() {
                        *dst = v;
                    }
                }
            }
        }
        let mut vocab = DEFAULT_PLE_VOCAB;
        if let Some(arr) = shard1
            .metadata
            .get("qwen4exp.ple.head_vocab_sizes")
            .and_then(GgufValue::as_array)
        {
            if arr.len() >= PLE_N_HEADS {
                for (dst, item) in vocab.iter_mut().zip(arr.iter()) {
                    if let Some(v) = item.as_u64() {
                        *dst = v;
                    }
                }
            }
        }
        let mut offset = DEFAULT_PLE_OFFSET;
        if let Some(arr) = shard1
            .metadata
            .get("qwen4exp.ple.head_offsets")
            .and_then(GgufValue::as_array)
        {
            if arr.len() >= PLE_N_HEADS {
                for (dst, item) in offset.iter_mut().zip(arr.iter()) {
                    if let Some(v) = item.as_u64() {
                        *dst = v;
                    }
                }
            }
        }
        let eos_token_id = shard1
            .metadata
            .get("qwen4exp.ple.eos_token_id")
            .and_then(GgufValue::as_u32)
            .map(|v| v as i32)
            .unwrap_or(DEFAULT_PLE_EOS_TOKEN_ID);

        // SAFETY: PLE shard 2 is an immutable read-only model weight file while serving.
        let try_mlock = std::env::var("VEGART_PLE_MLOCK")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let mapped = match ple_io {
            PleIoMode::Ram => unsafe { HostFileMap::open_mmap_ram_warm(ple_path, try_mlock)? },
            PleIoMode::Mmap => unsafe { HostFileMap::open_mmap_unchecked(ple_path, false)? },
        };
        Ok(Self {
            mapped,
            tensor_file_offset: info.file_offset,
            num_rows: info.dims[1],
            mult,
            vocab,
            offset,
            eos_token_id,
        })
    }

    /// Exact Qwen3.8-Flash-Next PLE n-gram row indices (`ngram_size=3, heads_per_ngram=8`).
    fn compute_rows(&self, token_id: u32, prev: [i32; 2]) -> [u64; PLE_N_HEADS] {
        let mut ctx = [0i64; 3];
        ctx[0] = i64::from(token_id);
        let mut cut = false;
        for s in 1..3 {
            let t = if cut { -1 } else { prev[2 - s] };
            cut = cut || t < 0 || t == self.eos_token_id;
            ctx[s] = if cut {
                i64::from(self.eos_token_id)
            } else {
                i64::from(t)
            };
        }

        let mut rows = [0u64; PLE_N_HEADS];
        for n in 2..=3usize {
            let mut mixed = 0u64;
            for (&c, &m) in ctx.iter().zip(self.mult.iter()).take(n) {
                mixed ^= (c as u64).wrapping_mul(m);
            }
            for g in 0..8usize {
                let h = (n - 2) * 8 + g;
                rows[h] = (mixed % self.vocab[h]) + self.offset[h];
            }
        }
        rows
    }

    /// Gather all batch PLE rows:
    /// - When RAM-warm (`--ple-io ram`), skips `madvise` syscalls and parallelizes large batches (`>= 64` toks).
    /// - When demand-paged (`--ple-io mmap`), issues async `MADV_WILLNEED` hints before zero-syscall `memcpy`.
    fn gather_batch_into(&self, offsets: &[usize], dst: &mut [u8]) -> Result<()> {
        let data = self.mapped.as_slice();
        debug_assert_eq!(dst.len(), offsets.len() * PLE_ROW_BYTES);

        #[cfg(target_os = "linux")]
        if !self.mapped.is_warmed_in_ram() && offsets.len() >= PLE_N_HEADS * 16 {
            let base = data.as_ptr() as usize;
            let page_mask = !4095usize;
            for &off in offsets {
                let addr = base + off;
                let aligned = addr & page_mask;
                let span = (addr - aligned) + PLE_ROW_BYTES;
                // SAFETY: `off + PLE_ROW_BYTES <= data.len()` was bounds-checked by caller.
                unsafe {
                    let _ = libc::madvise(aligned as *mut c_void, span, libc::MADV_WILLNEED);
                }
            }
        }

        if offsets.len() >= PLE_N_HEADS * 64 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(4);
            let rows_per_chunk = offsets.len().div_ceil(threads).max(PLE_N_HEADS * 8);
            std::thread::scope(|s| {
                for (off_chunk, dst_chunk) in offsets
                    .chunks(rows_per_chunk)
                    .zip(dst.chunks_mut(rows_per_chunk * PLE_ROW_BYTES))
                {
                    s.spawn(move || {
                        for (idx, &off) in off_chunk.iter().enumerate() {
                            let dst_slice =
                                &mut dst_chunk[idx * PLE_ROW_BYTES..(idx + 1) * PLE_ROW_BYTES];
                            dst_slice.copy_from_slice(&data[off..off + PLE_ROW_BYTES]);
                        }
                    });
                }
            });
        } else {
            for (idx, &off) in offsets.iter().enumerate() {
                let dst_slice = &mut dst[idx * PLE_ROW_BYTES..(idx + 1) * PLE_ROW_BYTES];
                dst_slice.copy_from_slice(&data[off..off + PLE_ROW_BYTES]);
            }
        }
        Ok(())
    }

    fn push_token_offsets(
        &self,
        token_id: u32,
        prev: [i32; 2],
        out: &mut Vec<usize>,
    ) -> Result<()> {
        let data_len = self.mapped.len();
        let rows = self.compute_rows(token_id, prev);
        for &row in &rows {
            if row >= self.num_rows {
                return Err(VegaError::InvalidLayout(format!(
                    "PLE hashed row {row} >= num_rows {}",
                    self.num_rows
                )));
            }
            let off = (self.tensor_file_offset + row * (PLE_ROW_BYTES as u64)) as usize;
            if off + PLE_ROW_BYTES > data_len {
                return Err(VegaError::InvalidLayout(format!(
                    "PLE offset {} out of shard bounds {}",
                    off + PLE_ROW_BYTES,
                    data_len
                )));
            }
            out.push(off);
        }
        Ok(())
    }
}

fn auto_detect_ple_path(explicit: Option<&PathBuf>, gguf_path: &Path) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.clone());
    }
    let name = gguf_path.file_name()?.to_str()?;
    if name.contains("-00001-of-00002.gguf") {
        let sibling = gguf_path.with_file_name(name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"));
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    None
}

#[inline]
const fn align64(n: usize) -> usize {
    (n + 63) & !63
}

#[inline]
const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// `VEGART_DISABLE_S0_BACKUP_HOIST=1` keeps every Stage 0 pre-step backup on the submit path.
fn s0_backup_hoist_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("VEGART_DISABLE_S0_BACKUP_HOIST")
            .ok()
            .as_deref()
            != Some("1")
    })
}

fn pipe_detail_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("VEGART_PIPE_DETAIL").ok().as_deref() == Some("1")
    })
}

/// Fixed 64-byte-aligned byte offsets inside one coalesced per-stage metadata slab so all 9
/// step-metadata arrays upload in ONE single `hipMemcpyAsync(H2D)` with invariant HIP graph pointers.
#[derive(Copy, Clone, Debug)]
struct StepMetaLayout {
    off_seq_offsets: usize,
    cap_seq_offsets: usize,
    off_seq_pos: usize,
    cap_seq_pos: usize,
    off_slot_ids: usize,
    cap_slot_ids: usize,
    off_compute_final_logits: usize,
    cap_compute_final_logits: usize,
    off_pt_offsets: usize,
    cap_pt_offsets: usize,
    off_error_mailbox: usize,
    off_output_row_indices: usize,
    cap_output_row_indices: usize,
    off_token_ids: usize,
    cap_token_ids: usize,
    off_page_table: usize,
    cap_page_table: usize,
    total_bytes: usize,
}

impl StepMetaLayout {
    fn new(max_seqs: usize, max_batch_tokens: usize, max_pt_entries: usize) -> Self {
        let mut cur = 0usize;
        let off_seq_offsets = cur;
        let cap_seq_offsets = max_seqs + 1;
        cur = align64(cur + cap_seq_offsets * std::mem::size_of::<u32>());

        let off_seq_pos = cur;
        let cap_seq_pos = max_seqs;
        cur = align64(cur + cap_seq_pos * std::mem::size_of::<u32>());

        let off_slot_ids = cur;
        let cap_slot_ids = max_seqs;
        cur = align64(cur + cap_slot_ids * std::mem::size_of::<u16>());

        let off_compute_final_logits = cur;
        let cap_compute_final_logits = max_seqs;
        cur = align64(cur + cap_compute_final_logits * std::mem::size_of::<u8>());

        let off_pt_offsets = cur;
        let cap_pt_offsets = max_seqs + 1;
        cur = align64(cur + cap_pt_offsets * std::mem::size_of::<u32>());

        let off_error_mailbox = cur;
        cur = align64(cur + std::mem::size_of::<u32>());

        let off_output_row_indices = cur;
        let cap_output_row_indices = max_batch_tokens;
        cur = align64(cur + cap_output_row_indices * std::mem::size_of::<u32>());

        let off_token_ids = cur;
        let cap_token_ids = max_batch_tokens;
        cur = align64(cur + cap_token_ids * std::mem::size_of::<u32>());

        let off_page_table = cur;
        let cap_page_table = max_pt_entries.max(4096);
        cur = align64(cur + cap_page_table * std::mem::size_of::<u32>());

        Self {
            off_seq_offsets,
            cap_seq_offsets,
            off_seq_pos,
            cap_seq_pos,
            off_slot_ids,
            cap_slot_ids,
            off_compute_final_logits,
            cap_compute_final_logits,
            off_pt_offsets,
            cap_pt_offsets,
            off_error_mailbox,
            off_output_row_indices,
            cap_output_row_indices,
            off_token_ids,
            cap_token_ids,
            off_page_table,
            cap_page_table,
            total_bytes: cur,
        }
    }
}

const GPU_SAMPLE_OFF_TEMPS: usize = 0;
const GPU_SAMPLE_OFF_TOP_PS: usize = GPU_SAMPLE_MAX_ROWS * 4;
const GPU_SAMPLE_OFF_TOP_KS: usize = GPU_SAMPLE_OFF_TOP_PS + GPU_SAMPLE_MAX_ROWS * 4;
const GPU_SAMPLE_OFF_SEEDS: usize = GPU_SAMPLE_OFF_TOP_KS + GPU_SAMPLE_MAX_ROWS * 4;
const GPU_SAMPLE_OFF_POSITIONS: usize = GPU_SAMPLE_OFF_SEEDS + GPU_SAMPLE_MAX_ROWS * 8;
const GPU_SAMPLE_OFF_DRAFT_TOKENS: usize = GPU_SAMPLE_OFF_POSITIONS + GPU_SAMPLE_MAX_ROWS * 4;
const GPU_SAMPLE_OFF_Q_TOKS: usize = GPU_SAMPLE_OFF_DRAFT_TOKENS + GPU_SAMPLE_MAX_ROWS * 4;
const GPU_SAMPLE_OFF_Q_PROBS: usize =
    GPU_SAMPLE_OFF_Q_TOKS + GPU_SAMPLE_MAX_ROWS * DRAFT_PROPOSAL_WIDTH * 4;
const GPU_SAMPLE_IN_SLAB_BYTES: usize =
    GPU_SAMPLE_OFF_Q_PROBS + GPU_SAMPLE_MAX_ROWS * DRAFT_PROPOSAL_WIDTH * 4;
/// `vegart_gpu_sample_batch_fast` scratch: 64 x 32 B partials per row, then the exact top-K
/// lists (`64 ranks x 128 blocks` FP32 values + u32 token IDs per row).
const GPU_SAMPLE_PART_SCRATCH_BYTES: usize =
    GPU_SAMPLE_MAX_ROWS * 64 * 32 + GPU_SAMPLE_MAX_ROWS * 64 * 128 * 8;
const GPU_SAMPLE_NO_DRAFT: u32 = u32::MAX;

const GPU_SAMPLE_OFF_OUT_TOKENS: usize = 0;
const GPU_SAMPLE_OFF_OUT_LOGPROBS: usize = GPU_SAMPLE_MAX_ROWS * 4;
/// Optional per-row `VegaSpecVerifyStats` (Leviathan telemetry) after the logprobs.
const GPU_SAMPLE_OFF_OUT_VSTATS: usize = GPU_SAMPLE_OFF_OUT_LOGPROBS + GPU_SAMPLE_MAX_ROWS * 4;
const GPU_SAMPLE_OUT_SLAB_BYTES: usize =
    GPU_SAMPLE_OFF_OUT_VSTATS + GPU_SAMPLE_MAX_ROWS * VegaSpecVerifyStats::BYTES;
/// Stage 1 pinned meta slab holding step metadata pre-staged by `prestage_decode_stage1`
/// (Stage 1's regular uploads always use slab 0).
const STAGE1_PRESTAGE_META_BANK: usize = 1;

/// Device-resident tensors owned by one stage (dropped cleanly on shutdown).
struct StageOwnedBuffers {
    _raw_tensors: Vec<DeviceBuf<u8>>,
    _expert_ptr_tables: Vec<DeviceBuf<u64>>,
    _planar_ql: Vec<DeviceBuf<i32>>,
    _planar_qh: Vec<DeviceBuf<i32>>,
    _planar_scales: Vec<DeviceBuf<i8>>,
    _planar_d: Vec<DeviceBuf<u16>>,
    _soa_qs: Vec<DeviceBuf<i8>>,
    _soa_d: Vec<DeviceBuf<u16>>,
    _rope_cos: DeviceBuf<f32>,
    _rope_sin: DeviceBuf<f32>,
    _layers_host: Box<[VegaLayerWeights]>,
}

/// Pre-allocated Stage 1 GPU-resident sampling buffers (`vegart_gpu_sample_batch_fast`).
/// Input params (`temps..positions`, draft tokens + proposals) and outputs (`out_tokens`,
/// `out_logprobs`) are packed into contiguous slabs so H2D is 1 transfer and D2H is 1 transfer.
struct StageGpuSampleBuffers {
    mask_words: usize,
    grammar_masks: DeviceBuf<u32>,
    in_slab: DeviceBuf<u8>,
    out_slab: DeviceBuf<u8>,
    part_scratch: DeviceBuf<u8>,
    h_grammar_masks: PinnedBuf<u32>,
    h_in_slab: PinnedBuf<u8>,
    h_out_slab: PinnedBuf<u8>,
    h_mbox: PinnedBuf<u32>,
    last_need_logprobs: bool,
    extras: GpuSampleExtras,
}

/// Leviathan verify-stats flags and the pinned slab for sampler inputs pre-staged by
/// `prestage_decode_stage1` (kept apart from `h_in_slab`, which regular uploads own).
struct GpuSampleExtras {
    h_in_slab_staged: PinnedBuf<u8>,
    /// `speculative.telemetry`: ask the sampler for verify stats on rows that carry a draft.
    verify_stats_enabled: bool,
    /// The inputs last uploaded to `in_slab` want verify stats (set by uploads, read by launches).
    next_verify_stats: bool,
    /// The last launched batch writes verify stats (read by the collect).
    last_verify_stats: bool,
}

impl GpuSampleExtras {
    fn new() -> Result<Self> {
        Ok(Self {
            h_in_slab_staged: PinnedBuf::alloc_zeroed(GPU_SAMPLE_IN_SLAB_BYTES)?,
            verify_stats_enabled: false,
            next_verify_stats: false,
            last_verify_stats: false,
        })
    }
}

/// GPU sampler inputs packed into a pinned input slab.
#[derive(Copy, Clone, Debug)]
struct GpuSamplePacked {
    any_grammar: bool,
    any_logprobs: bool,
    any_draft: bool,
    /// Bytes of the slab to upload (proposals are skipped when no row carries a draft).
    upload_len: usize,
}

/// Stage 1 inputs of a Stage 0 group pre-staged by `prestage_decode_stage1`.
#[derive(Copy, Clone, Debug)]
struct PrestagedStage1 {
    /// Bytes of `pinned_meta.meta_slab[STAGE1_PRESTAGE_META_BANK]` to upload.
    meta_bytes: usize,
    sampler: GpuSamplePacked,
}

/// Pack GPU sampling parameters, draft tokens and proposals for `reqs` into `h_in`.
fn gpu_sample_pack_inputs(h_in: &mut [u8], reqs: &[&GpuRowSampleRequest]) -> Result<GpuSamplePacked> {
    if reqs.len() > GPU_SAMPLE_MAX_ROWS {
        return Err(VegaError::CapacityExhausted(format!(
            "gpu_sample_pack_inputs n={} exceeds GPU_SAMPLE_MAX_ROWS={GPU_SAMPLE_MAX_ROWS}",
            reqs.len()
        )));
    }
    let mut any_draft = false;
    for (i, r) in reqs.iter().enumerate() {
        h_in[GPU_SAMPLE_OFF_TEMPS + i * 4..GPU_SAMPLE_OFF_TEMPS + (i + 1) * 4]
            .copy_from_slice(&r.temperature.to_le_bytes());
        h_in[GPU_SAMPLE_OFF_TOP_PS + i * 4..GPU_SAMPLE_OFF_TOP_PS + (i + 1) * 4]
            .copy_from_slice(&r.top_p.to_le_bytes());
        h_in[GPU_SAMPLE_OFF_TOP_KS + i * 4..GPU_SAMPLE_OFF_TOP_KS + (i + 1) * 4]
            .copy_from_slice(&r.top_k.to_le_bytes());
        h_in[GPU_SAMPLE_OFF_SEEDS + i * 8..GPU_SAMPLE_OFF_SEEDS + (i + 1) * 8]
            .copy_from_slice(&r.philox_seed.to_le_bytes());
        h_in[GPU_SAMPLE_OFF_POSITIONS + i * 4..GPU_SAMPLE_OFF_POSITIONS + (i + 1) * 4]
            .copy_from_slice(&r.logical_pos.to_le_bytes());
        let draft_tok = r.draft.map_or(GPU_SAMPLE_NO_DRAFT, |d| d.draft_token.as_u32());
        h_in[GPU_SAMPLE_OFF_DRAFT_TOKENS + i * 4..GPU_SAMPLE_OFF_DRAFT_TOKENS + (i + 1) * 4]
            .copy_from_slice(&draft_tok.to_le_bytes());
        if let Some(d) = r.draft {
            any_draft = true;
            for j in 0..DRAFT_PROPOSAL_WIDTH {
                let e = (i * DRAFT_PROPOSAL_WIDTH + j) * 4;
                h_in[GPU_SAMPLE_OFF_Q_TOKS + e..GPU_SAMPLE_OFF_Q_TOKS + e + 4]
                    .copy_from_slice(&d.proposal.tokens[j].to_le_bytes());
                h_in[GPU_SAMPLE_OFF_Q_PROBS + e..GPU_SAMPLE_OFF_Q_PROBS + e + 4]
                    .copy_from_slice(&d.proposal.probs[j].to_le_bytes());
            }
        }
    }
    Ok(GpuSamplePacked {
        any_grammar: reqs.iter().any(|r| r.grammar_mask.is_some()),
        any_logprobs: reqs.iter().any(|r| r.compute_logprob),
        any_draft,
        upload_len: if any_draft {
            GPU_SAMPLE_IN_SLAB_BYTES
        } else {
            GPU_SAMPLE_OFF_Q_TOKS
        },
    })
}

/// Fixed device parameter buffers for zero-malloc step launches and monolithic graph replay.
struct StageStepBuffers {
    meta_layout: StepMetaLayout,
    meta_slab: DeviceBuf<u8>,
    ple_staging: Option<DeviceBuf<u8>>,
    hidden_io: DeviceBuf<f32>,
    tap_out: DeviceBuf<f32>,
    stage0_tap_in: Option<DeviceBuf<f32>>,
    logits_out: Option<DeviceBuf<f32>>,
    gpu_sample: Option<StageGpuSampleBuffers>,
    /// Stage 0 lazy multimodal embedding slab (`[n_vision_rows * n_embd]` FP32).
    vision_embd: Option<DeviceBuf<f32>>,
    /// Stage 0 per-token vision row index (`[max_batch_tokens]`, `-1` for text tokens).
    tok_vision_row: Option<DeviceBuf<i32>>,
    /// Per-token Interleaved M-RoPE `(pos_t, pos_h, pos_w)` triples (`[max_batch_tokens * 3]`).
    tok_mrope_pos: DeviceBuf<u32>,
    /// Per-token QSA indexer page-start M-RoPE triples (`[max_batch_tokens * 3]`).
    tok_idx_mrope_pos: DeviceBuf<u32>,
}

impl StageStepBuffers {
    #[inline]
    fn seq_offsets_ptr(&self) -> *const u32 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_seq_offsets).cast() }
    }
    #[inline]
    fn seq_pos_ptr(&self) -> *const u32 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_seq_pos).cast() }
    }
    #[inline]
    fn slot_ids_ptr(&self) -> *const u16 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_slot_ids).cast() }
    }
    #[inline]
    fn compute_final_logits_ptr(&self) -> *const u8 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_compute_final_logits) }
    }
    #[inline]
    fn pt_offsets_ptr(&self) -> *const u32 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_pt_offsets).cast() }
    }
    #[inline]
    fn error_mailbox_ptr(&self) -> *const u32 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_error_mailbox).cast() }
    }
    #[inline]
    fn error_mailbox_mut_ptr(&mut self) -> *mut u32 {
        unsafe { self.meta_slab.as_mut_device_ptr().add(self.meta_layout.off_error_mailbox).cast() }
    }
    #[inline]
    fn output_row_indices_ptr(&self) -> *const u32 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_output_row_indices).cast() }
    }
    #[inline]
    fn token_ids_ptr(&self) -> *const u32 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_token_ids).cast() }
    }
    #[inline]
    fn page_table_ptr(&self) -> *const u32 {
        unsafe { self.meta_slab.as_device_ptr().add(self.meta_layout.off_page_table).cast() }
    }
}

/// Owned per-stage `rocblas_handle` (destroyed cleanly on stage drop).
struct RocblasHandle {
    stage: StageId,
    raw: *mut c_void,
}

impl RocblasHandle {
    fn new(stage: StageId) -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { vegart_rocblas_create(stage.device_ordinal(), &mut raw) };
        check_status("vegart_rocblas_create", rc)?;
        Ok(Self { stage, raw })
    }

    fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for RocblasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { vegart_rocblas_destroy(self.stage.device_ordinal(), self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Pre-allocated GPU-resident pre-step backups & ReplaySSM buffers for exact sub-ms speculative rollback.
struct StageReplayBuffers {
    gdn_backup: DeviceBuf<u8>,
    ple_hist_backup: Option<DeviceBuf<u8>>,
    qsa_tails_backup: DeviceBuf<f32>,
    qsa_dead_backup: DeviceBuf<f32>,
    tail_idx_backup: DeviceBuf<f32>,
    replay_gdn_qkv: DeviceBuf<f32>,
    replay_gdn_gate: DeviceBuf<f32>,
    replay_gdn_beta: DeviceBuf<f32>,
    replay_ple_norm: Option<DeviceBuf<f32>>,
    replay_qsa_idx_k: DeviceBuf<f32>,
    rollback_pt: DeviceBuf<u32>,
}

/// Pre-allocated pinned host mirrors of step metadata (< 160 KiB/bank/stage) packed into ONE slab
/// per replay bank so back-to-back Stage 0 A+B pre-queueing never aliases host pinned metadata.
struct PinnedStepMeta {
    meta_slab: [PinnedBuf<u8>; 2],
    rollback_pt: PinnedBuf<u32>,
}

/// Host bookkeeping for a slot with an in-flight multi-token verify pass awaiting accept/rollback.
#[derive(Clone, Debug)]
struct PendingVerifySlot {
    /// Local token offset inside its batch (`0..total_batch_tokens`), used for DFlash2 tap slicing.
    tok_lo: u32,
    /// Global ReplaySSM token offset (`replay_bank * (REPLAY_MAX_TOKENS/2) + tok_lo`).
    replay_tok_lo: u32,
    total_batch_tokens: u32,
    tokens: Vec<TokenId>,
    start_pos: usize,
    page_table: Vec<u32>,
    pre_prev_tokens: [i32; 2],
    backup_idx_page: u32,
    /// Cumulative M-RoPE delta for this sequence (`0` for text-only).
    mrope_delta: u32,
    /// Set by `rollback_solo_pw2_stage0` when Stage 0 was already rolled back for this slot.
    stage0_rolled_back: bool,
}

/// Deferred ReplaySSM rollback queued while the owning GPU is busy (Stage 0 on partner group, or
/// Stage 1 while `df2_draft` runs ahead of next Stage 0). Flushed FIFO before next stage launch!
#[derive(Clone, Debug)]
struct PendingStageRollback {
    slot_id: SlotId,
    replay_tok_lo: u32,
    n_keep: u32,
    start_pos: u32,
    mrope_delta: u32,
    page_table: Vec<u32>,
    backup_idx_page: u32,
}

/// Bookkeeping for one decode group currently running on Stage 0 (awaiting `bounce_and_launch_decode_stage1`).
struct HipStage0Pending {
    batch_id: u64,
    inputs: Vec<DecodeSeqInput>,
    seq_offsets: Vec<u32>,
    seq_pos: Vec<u32>,
    slot_ids: Vec<u16>,
    compute_final_logits: Vec<u8>,
    output_row_indices: Vec<u32>,
    page_table: Vec<u32>,
    pt_offsets: Vec<u32>,
    token_ids: Vec<u32>,
    mrope_pos: Option<Vec<u32>>,
    idx_mrope_pos: Option<Vec<u32>>,
    any_multi_decode: bool,
    all_decode_gpu: bool,
    gpu_sample_has_grammar: bool,
    gpu_sample_need_logprobs: bool,
    d2h_prequeued: bool,
    stage1_prepped: bool,
    /// Stage 1 inputs pre-staged by `prestage_decode_stage1` (uploaded at the bounce).
    stage1_prestaged: Option<PrestagedStage1>,
    t_submit: Option<Instant>,
    detail_ple_ms: f64,
    detail_bak_ms: f64,
    detail_meta_ms: f64,
    detail_s0_launch_ms: f64,
    detail_s1_prep_ms: f64,
}

/// Bookkeeping for one decode group currently running on Stage 1 (awaiting `collect_decode_stage1`).
struct HipStage1Pending {
    batch_id: u64,
    inputs: Vec<DecodeSeqInput>,
    all_decode_gpu: bool,
    deferred_mbox0_off: Option<usize>,
    t_s1_launch: Option<Instant>,
}

/// Owned Stage 1 DFlash2 5-layer Q4_0 drafter weights, per-slot KV rings, and pre-allocated workspace.
struct DFlash2Runtime {
    ctx: VegaDFlash2Context,
    _layers_host: Box<[VegaDFlash2LayerWeights]>,
    _wq_bufs: Vec<DeviceBuf<i8>>,
    _wd_bufs: Vec<DeviceBuf<u16>>,
    _raw_bufs: Vec<DeviceBuf<u8>>,
    _indexed_vocab: Option<DeviceBuf<i32>>,
    _kv_rings: DeviceBuf<u16>,
    _ring_tags: DeviceBuf<i64>,
    slot_epochs_dev: DeviceBuf<i32>,
    slot_epochs_host: Vec<i32>,
    _scratch: DeviceBuf<u8>,
    out_draft_tokens_dev: DeviceBuf<u32>,
    h_out_draft_tokens: PinnedBuf<u32>,
    out_draft_q_toks_dev: DeviceBuf<u32>,
    out_draft_q_probs_dev: DeviceBuf<f32>,
    h_out_draft_q_toks: PinnedBuf<u32>,
    h_out_draft_q_probs: PinnedBuf<f32>,
    h_graph_args: PinnedBuf<u8>,
    graph_cache: GraphCache,
}

// SAFETY: Exclusively serialized inside `HipStageBackend`'s `Mutex<HipState>`.
unsafe impl Send for DFlash2Runtime {}

impl DFlash2Runtime {
    fn load(
        pack_path: &Path,
        draft_vocab_path: Option<&Path>,
        gguf: &GgufFile,
        gguf_bytes: &[u8],
        stage1: &StageRuntime,
        max_slots: u16,
    ) -> Result<Self> {
        let stage = StageId::Stage1;
        let stream = &stage1.compute_stream;
        let rc_dev = unsafe { vegart_set_device(stage.device_ordinal()) };
        check_status("vegart_set_device(dflash2_load)", rc_dev)?;

        // SAFETY: Read-only immutable DF2P v1 drafter pack during startup load.
        let mapped = unsafe { HostFileMap::open_mmap_unchecked(pack_path, false)? };
        let pack = Df2pPack::parse(mapped.as_slice())?;
        let dc = &pack.config;
        if dc.hidden != 2560
            || dc.layers != 5
            || dc.heads != 32
            || dc.kv_heads != 8
            || dc.head_dim != 128
            || dc.inter != 7680
            || dc.rank != 256
        {
            return Err(VegaError::PackParse(format!(
                "unsupported DF2P drafter geometry: hidden={}, layers={}, heads={}, kv_heads={}, hd={}, inter={}, rank={}",
                dc.hidden, dc.layers, dc.heads, dc.kv_heads, dc.head_dim, dc.inter, dc.rank
            )));
        }

        let mut wq_bufs: Vec<DeviceBuf<i8>> = Vec::new();
        let mut wd_bufs: Vec<DeviceBuf<u16>> = Vec::new();
        let mut raw_bufs: Vec<DeviceBuf<u8>> = Vec::new();

        // Split raw GGML Q4_0 blocks (18 B = 2 B fp16 d + 16 B nibbles) into (wq, wd) device buffers.
        let mut upload_q4_split = |name: &str| -> Result<VegaQ4TiledMat> {
            let (entry, raw) = pack.tensor(name)?;
            if entry.ggml_type != vegart_core::quant::GgmlType::Q4_0 {
                return Err(VegaError::PackParse(format!(
                    "DF2P tensor '{name}' expected q4_0, got {:?}",
                    entry.ggml_type
                )));
            }
            if !raw.len().is_multiple_of(18) {
                return Err(VegaError::PackParse(format!(
                    "DF2P q4_0 tensor '{name}' byte_len {} not multiple of 18",
                    raw.len()
                )));
            }
            let n_blks = raw.len() / 18;
            let mut h_wq = vec![0i8; n_blks * 16];
            let mut h_wd = vec![0u16; n_blks];
            for b in 0..n_blks {
                let src = &raw[b * 18..(b + 1) * 18];
                h_wd[b] = u16::from_le_bytes([src[0], src[1]]);
                let dst = &mut h_wq[b * 16..(b + 1) * 16];
                for j in 0..16 {
                    dst[j] = src[2 + j] as i8;
                }
            }
            let mut d_wq = DeviceBuf::<i8>::alloc_uninit(stage, h_wq.len())?;
            let mut d_wd = DeviceBuf::<u16>::alloc_uninit(stage, h_wd.len())?;
            upload_slice_sync(&mut d_wq, &h_wq, stream)?;
            upload_slice_sync(&mut d_wd, &h_wd, stream)?;
            let mat = VegaQ4TiledMat {
                wq: d_wq.as_device_ptr(),
                wd: d_wd.as_device_ptr(),
            };
            wq_bufs.push(d_wq);
            wd_bufs.push(d_wd);
            Ok(mat)
        };

        // Upload a Stage 1 copy of target `token_embd.weight` so DFlash2 embeds directly on GPU 1.
        let emb_info = gguf
            .tensors
            .get("token_embd.weight")
            .or_else(|| gguf.tensors.get("tok_embeddings.weight"))
            .ok_or_else(|| VegaError::GgufParse("token_embd.weight missing from GGUF".into()))?;
        let emb_data = gguf.tensor_bytes(gguf_bytes, &emb_info.name)?;
        let tok_emb_w = upload_raw_tensor(stage, emb_data, stream, &mut raw_bufs)?;
        let tok_emb_quant = emb_info.ggml_type as u32;
        let tok_emb_row_bytes = emb_info.ggml_type.tensor_bytes(emb_info.dims[0], 1)? as u32;

        let mut upload_raw = |name: &str| -> Result<*const u8> {
            let (_entry, raw) = pack.tensor(name)?;
            let ptr = upload_raw_tensor(stage, raw, stream, &mut raw_bufs)?;
            Ok(ptr.cast())
        };

        // Optional indexed draft vocabulary (`draft_vocab.bin`).
        let (indexed_vocab, indexed_vocab_ids, indexed_vocab_size) = match draft_vocab_path {
            Some(vp) => {
                let bytes = std::fs::read(vp)?;
                let ids = parse_draft_vocab_bin(&bytes, stage1.ctx.vocab_size)?;
                let mut d_ids = DeviceBuf::<i32>::alloc_uninit(stage, ids.len())?;
                upload_slice_sync(&mut d_ids, &ids, stream)?;
                let ptr = d_ids.as_device_ptr();
                let len = ids.len() as u32;
                (Some(d_ids), ptr, len)
            }
            None => (None, std::ptr::null(), 0u32),
        };

        let fc_weight = upload_q4_split("fc.weight")?;
        let hidden_norm = upload_raw("hidden_norm.weight")?.cast::<f32>();
        let final_norm = upload_raw("norm.weight")?.cast::<f32>();
        let selector_proj = upload_q4_split("candidate_selector.hidden_projection.weight")?;
        let pred_codebook_q4 = upload_raw("candidate_selector.predecessor_codebook")?;
        let succ_codebook_q4 = upload_raw("candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(dc.layers as usize);
        for l in 0..dc.layers {
            let p = format!("layers.{l}");
            layers.push(VegaDFlash2LayerWeights {
                input_norm: upload_raw(&format!("{p}.input_layernorm.weight"))?.cast(),
                post_attn_norm: upload_raw(&format!("{p}.post_attention_layernorm.weight"))?.cast(),
                attn_conv_base: upload_raw(&format!("{p}.attention_conv.base_kernel"))?.cast(),
                mlp_conv_base: upload_raw(&format!("{p}.mlp_conv.base_kernel"))?.cast(),
                q_norm: upload_raw(&format!("{p}.self_attn.q_norm.weight"))?.cast(),
                k_norm: upload_raw(&format!("{p}.self_attn.k_norm.weight"))?.cast(),
                attn_conv_kp: upload_q4_split(&format!("{p}.attention_conv.kernel_projection.weight"))?,
                mlp_conv_kp: upload_q4_split(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
                q_proj: upload_q4_split(&format!("{p}.self_attn.q_proj.weight"))?,
                k_proj: upload_q4_split(&format!("{p}.self_attn.k_proj.weight"))?,
                v_proj: upload_q4_split(&format!("{p}.self_attn.v_proj.weight"))?,
                o_proj: upload_q4_split(&format!("{p}.self_attn.o_proj.weight"))?,
                gate_proj: upload_q4_split(&format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: upload_q4_split(&format!("{p}.mlp.up_proj.weight"))?,
                down_proj: upload_q4_split(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        let layers_host = layers.into_boxed_slice();
        let layers_ptr = layers_host.as_ptr();

        let ring_elems = usize::from(max_slots)
            * (dc.layers as usize)
            * 2
            * (dc.kv_heads as usize)
            * DFLASH2_RING_SLOTS
            * (dc.head_dim as usize);
        let mut kv_rings = DeviceBuf::<u16>::alloc_zeroed(stage, ring_elems)?;

        let total_tags = usize::from(max_slots) * DFLASH2_RING_SLOTS;
        let init_tags = vec![-1i64; total_tags];
        let mut ring_tags = DeviceBuf::<i64>::alloc_uninit(stage, total_tags)?;
        upload_slice_sync(&mut ring_tags, &init_tags, stream)?;

        let slot_epochs_host = vec![1i32; usize::from(max_slots)];
        let mut slot_epochs_dev = DeviceBuf::<i32>::alloc_uninit(stage, usize::from(max_slots))?;
        upload_slice_sync(&mut slot_epochs_dev, &slot_epochs_host, stream)?;

        let mut scratch = DeviceBuf::<u8>::alloc_zeroed(stage, DFLASH2_SCRATCH_BYTES)?;
        let draft_cap = usize::from(max_slots) * (DFLASH2_MAX_DRAFT + 1);
        let out_draft_tokens_dev = DeviceBuf::<u32>::alloc_zeroed(stage, draft_cap)?;
        let h_out_draft_tokens = PinnedBuf::<u32>::alloc_zeroed(draft_cap)?;
        let q_cap = draft_cap * DRAFT_PROPOSAL_WIDTH;
        let out_draft_q_toks_dev = DeviceBuf::<u32>::alloc_zeroed(stage, q_cap)?;
        let out_draft_q_probs_dev = DeviceBuf::<f32>::alloc_zeroed(stage, q_cap)?;
        let h_out_draft_q_toks = PinnedBuf::<u32>::alloc_zeroed(q_cap)?;
        let h_out_draft_q_probs = PinnedBuf::<f32>::alloc_zeroed(q_cap)?;
        let h_graph_args = PinnedBuf::<u8>::alloc_zeroed(256)?;

        let ctx = VegaDFlash2Context {
            abi_version: VEGART_WEIGHTS_ABI_VERSION,
            struct_size: std::mem::size_of::<VegaDFlash2Context>() as u32,
            n_layers: dc.layers,
            n_embd: dc.hidden,
            n_heads: dc.heads,
            n_kv_heads: dc.kv_heads,
            head_dim: dc.head_dim,
            inter_size: dc.inter,
            window: dc.window,
            conv_group: dc.conv_group,
            mask_token: dc.mask_token,
            selector_rank: dc.rank,
            vocab_size: stage1.ctx.vocab_size,
            indexed_vocab_size,
            max_slots: u32::from(max_slots),
            ring_slots: DFLASH2_RING_SLOTS as u32,
            rms_eps: dc.eps,
            rope_theta: dc.rope_theta,
            tok_emb_w,
            tok_emb_quant,
            tok_emb_row_bytes,
            target_head_q6k: stage1.ctx.lm_head_q6k,
            indexed_vocab_ids,
            fc_weight,
            hidden_norm,
            final_norm,
            layers: layers_ptr,
            selector_proj,
            pred_codebook_q4,
            succ_codebook_q4,
            kv_rings_base: kv_rings.as_mut_device_ptr().cast(),
            ring_tags: ring_tags.as_mut_device_ptr(),
            slot_epochs: slot_epochs_dev.as_mut_device_ptr(),
            scratch_base: scratch.as_mut_device_ptr().cast(),
            scratch_bytes: DFLASH2_SCRATCH_BYTES as u64,
        };

        tracing::info!(
            path = %pack_path.display(),
            layers = dc.layers,
            pack_mib = pack.total_weight_bytes() >> 20,
            ring_mib = (ring_elems * 2) >> 20,
            indexed_vocab = indexed_vocab_size,
            "loaded Stage 1 Q4_0 DFlash2 drafter"
        );

        Ok(Self {
            ctx,
            _layers_host: layers_host,
            _wq_bufs: wq_bufs,
            _wd_bufs: wd_bufs,
            _raw_bufs: raw_bufs,
            _indexed_vocab: indexed_vocab,
            _kv_rings: kv_rings,
            _ring_tags: ring_tags,
            slot_epochs_dev,
            slot_epochs_host,
            _scratch: scratch,
            out_draft_tokens_dev,
            h_out_draft_tokens,
            out_draft_q_toks_dev,
            out_draft_q_probs_dev,
            h_out_draft_q_toks,
            h_out_draft_q_probs,
            h_graph_args,
            graph_cache: GraphCache::new(),
        })
    }

    /// O(1) slot ring invalidation by bumping this slot's epoch on GPU 1.
    fn invalidate_slot(&mut self, slot: SlotId, stream: &HipStream) -> Result<()> {
        let s_idx = usize::from(slot.as_u16());
        if s_idx >= self.slot_epochs_host.len() {
            return Ok(());
        }
        self.slot_epochs_host[s_idx] = self.slot_epochs_host[s_idx].wrapping_add(1).max(1);
        upload_slice_sync(&mut self.slot_epochs_dev, &self.slot_epochs_host, stream)
    }
}

struct StageRuntime {
    stage: StageId,
    compute_stream: HipStream,
    copy_d2h_stream: HipStream,
    copy_h2d_stream: HipStream,
    link_h2d_done: HipEvent,
    bank_h2d_done: [HipEvent; 2],
    bank_h2d_pending: [bool; 2],
    bank_d2h_done: [HipEvent; 2],
    rollback_pt_done: HipEvent,
    rollback_pt_pending: bool,
    _rocblas: RocblasHandle,
    kv_pool: DeviceBuf<u8>,
    gdn_slot_states: DeviceBuf<u8>,
    ple_slot_hist: Option<DeviceBuf<u8>>,
    qsa_idx_tails: DeviceBuf<f32>,
    qsa_idx_dead: DeviceBuf<f32>,
    tap_slot_rings: DeviceBuf<u8>,
    replay: StageReplayBuffers,
    _scratch: DeviceBuf<u8>,
    step_bufs: StageStepBuffers,
    pinned_meta: PinnedStepMeta,
    _weights: StageOwnedBuffers,
    ctx: VegaStageContext,
    gdn_bytes_per_slot: usize,
    tap_bytes_per_slot: usize,
    kv_block_bytes: usize,
    qsa_layers: usize,
}

// SAFETY: Access to `StageRuntime` is strictly serialized behind `HipStageBackend`'s `Mutex`.
unsafe impl Send for StageRuntime {}

struct LoadedVisionLayer {
    _qkv_w: DeviceBuf<u16>,
    _qkv_b: DeviceBuf<f32>,
    _o_w: DeviceBuf<u16>,
    _o_b: DeviceBuf<f32>,
    _up_w: DeviceBuf<u16>,
    _up_b: DeviceBuf<f32>,
    _down_w: DeviceBuf<u16>,
    _down_b: DeviceBuf<f32>,
    _ln1_w: DeviceBuf<f32>,
    _ln1_b: DeviceBuf<f32>,
    _ln2_w: DeviceBuf<f32>,
    _ln2_b: DeviceBuf<f32>,
}

/// Elastic GPU 0 Qwen3-VL vision tower (`mmproj-*.gguf`, ~865 MiB weights + workspace).
/// Dropped completely on `unload_elastic_vision()` so idle text serving uses 0 B vision VRAM.
struct LoadedVisionModel {
    geom: VitGeometry,
    vram_bytes: u64,
    max_tokens_cap: usize,
    _patch_w: DeviceBuf<u16>,
    _patch_b: DeviceBuf<f32>,
    _pos_embd: DeviceBuf<f32>,
    _post_ln_w: DeviceBuf<f32>,
    _post_ln_b: DeviceBuf<f32>,
    _mm0_w: DeviceBuf<u16>,
    _mm0_b: DeviceBuf<f32>,
    _mm2_w: DeviceBuf<u16>,
    _mm2_b: DeviceBuf<f32>,
    _layers: Vec<LoadedVisionLayer>,
    layer_views: Box<[VegaVisionLayerWeights]>,
    patch_w_ptr: *const u16,
    patch_b_ptr: *const f32,
    pos_embd_ptr: *const f32,
    post_ln_w_ptr: *const f32,
    post_ln_b_ptr: *const f32,
    mm0_w_ptr: *const u16,
    mm0_b_ptr: *const f32,
    mm2_w_ptr: *const u16,
    mm2_b_ptr: *const f32,
    scratch: DeviceBuf<u8>,
    input_chw: DeviceBuf<f32>,
    out_embd: DeviceBuf<f32>,
}

// SAFETY: Exclusively accessed under `HipStageBackend`'s `Mutex<HipState>`.
unsafe impl Send for LoadedVisionModel {}

impl LoadedVisionModel {
    fn gguf_tensor_to_f32(gguf: &GgufFile, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| VegaError::GgufParse(format!("mmproj tensor '{name}' missing")))?;
        let raw = gguf.tensor_bytes(bytes, name)?;
        let n_elems = usize::try_from(
            info.dims
                .iter()
                .copied()
                .try_fold(1u64, u64::checked_mul)
                .ok_or_else(|| VegaError::InvalidLayout(format!("mmproj tensor '{name}' overflow")))?,
        )
        .map_err(|_| VegaError::InvalidLayout(format!("mmproj tensor '{name}' overflow")))?;
        let mut out = Vec::with_capacity(n_elems);
        match info.ggml_type {
            GgmlType::F32 => {
                for ch in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            }
            GgmlType::Bf16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
                }
            }
            GgmlType::F16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(half::f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
                }
            }
            other => {
                return Err(VegaError::InvalidLayout(format!(
                    "unsupported mmproj tensor '{name}' quant type {other:?}"
                )));
            }
        }
        Ok(out)
    }

    fn gguf_tensor_to_f16(gguf: &GgufFile, bytes: &[u8], name: &str) -> Result<Vec<u16>> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| VegaError::GgufParse(format!("mmproj tensor '{name}' missing")))?;
        let raw = gguf.tensor_bytes(bytes, name)?;
        let n_elems = usize::try_from(
            info.dims
                .iter()
                .copied()
                .try_fold(1u64, u64::checked_mul)
                .ok_or_else(|| VegaError::InvalidLayout(format!("mmproj tensor '{name}' overflow")))?,
        )
        .map_err(|_| VegaError::InvalidLayout(format!("mmproj tensor '{name}' overflow")))?;
        let mut out = Vec::with_capacity(n_elems);
        match info.ggml_type {
            GgmlType::F16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            GgmlType::Bf16 => {
                for ch in raw.chunks_exact(2) {
                    let v = half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]]))
                        .to_f32()
                        .clamp(-65504.0, 65504.0);
                    out.push(half::f16::from_f32(v).to_bits());
                }
            }
            GgmlType::F32 => {
                for ch in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]).clamp(-65504.0, 65504.0);
                    out.push(half::f16::from_f32(v).to_bits());
                }
            }
            other => {
                return Err(VegaError::InvalidLayout(format!(
                    "unsupported mmproj weight '{name}' quant type {other:?}"
                )));
            }
        }
        Ok(out)
    }

    fn scratch_bytes_for(geom: &VitGeometry, max_tokens: usize) -> usize {
        let m = max_tokens.max(1);
        let n = m * 4;
        let d = geom.width as usize;
        let f = geom.ffn as usize;
        let p = geom.patch as usize;
        let k0 = 3 * p * p;
        let half = (geom.head_dim as usize) / 2;
        let hid = geom.merger_hidden as usize;
        let align = |b: usize| (b + 255) & !255usize;
        let f16_elems = (n * k0.max(d).max(f)).max(m * (4 * d).max(hid)).max(1);
        let tmp_elems = (n * (3 * d).max(f)).max(m * hid).max(1);
        align(n * d * 4)
            + align(n * half * 4) * 2
            + align(f16_elems * 2)
            + align(tmp_elems * 4)
            + align(n * d * 4) * 3
            + 4096
    }

    fn load(path: &Path, max_tokens: usize, stream: &HipStream) -> Result<Self> {
        let t0 = Instant::now();
        // SAFETY: Read-only immutable mmproj GGUF weights file.
        let map = unsafe { HostFileMap::open_mmap_unchecked(path, false)? };
        let bytes = map.as_slice();
        let gguf = GgufFile::parse(bytes)?;
        let geom = VitGeometry::from_gguf(&gguf)?;
        let stage = StageId::Stage0;
        let vram_cell = std::cell::Cell::new(0u64);

        let up_f16 = |data: &[u16]| -> Result<DeviceBuf<u16>> {
            let mut buf = DeviceBuf::<u16>::alloc_uninit(stage, data.len())?;
            upload_slice_sync(&mut buf, data, stream)?;
            vram_cell.set(vram_cell.get() + buf.byte_len() as u64);
            Ok(buf)
        };
        let up_f32 = |data: &[f32]| -> Result<DeviceBuf<f32>> {
            let mut buf = DeviceBuf::<f32>::alloc_uninit(stage, data.len())?;
            upload_slice_sync(&mut buf, data, stream)?;
            vram_cell.set(vram_cell.get() + buf.byte_len() as u64);
            Ok(buf)
        };

        // Sum temporal patch embedding taps in FP32, then convert to FP16 for MI50 GEMM parity.
        let mut patch_w_f32 = Self::gguf_tensor_to_f32(&gguf, bytes, "v.patch_embd.weight")?;
        if geom.patch_taps == 2 {
            let w1 = Self::gguf_tensor_to_f32(&gguf, bytes, "v.patch_embd.weight.1")?;
            if w1.len() != patch_w_f32.len() {
                return Err(VegaError::InvalidLayout(
                    "v.patch_embd.weight.1 length mismatch".into(),
                ));
            }
            for (a, b) in patch_w_f32.iter_mut().zip(w1.iter()) {
                *a += *b;
            }
        }
        let patch_w_h: Vec<u16> = patch_w_f32
            .iter()
            .map(|&v| half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits())
            .collect();
        let patch_w = up_f16(&patch_w_h)?;
        let patch_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, "v.patch_embd.bias")?)?;
        let pos_embd = up_f32(&Self::gguf_tensor_to_f32(
            &gguf,
            bytes,
            "v.position_embd.weight",
        )?)?;
        let post_ln_w = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, "v.post_ln.weight")?)?;
        let post_ln_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, "v.post_ln.bias")?)?;
        let mm0_w = up_f16(&Self::gguf_tensor_to_f16(&gguf, bytes, "mm.0.weight")?)?;
        let mm0_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, "mm.0.bias")?)?;
        let mm2_w = up_f16(&Self::gguf_tensor_to_f16(&gguf, bytes, "mm.2.weight")?)?;
        let mm2_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, "mm.2.bias")?)?;

        let mut layers = Vec::with_capacity(geom.layers as usize);
        let mut layer_views = Vec::with_capacity(geom.layers as usize);
        for il in 0..geom.layers {
            let p = format!("v.blk.{il}");
            let qkv_w = up_f16(&Self::gguf_tensor_to_f16(&gguf, bytes, &format!("{p}.attn_qkv.weight"))?)?;
            let qkv_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, &format!("{p}.attn_qkv.bias"))?)?;
            let o_w = up_f16(&Self::gguf_tensor_to_f16(&gguf, bytes, &format!("{p}.attn_out.weight"))?)?;
            let o_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, &format!("{p}.attn_out.bias"))?)?;
            let up_w = up_f16(&Self::gguf_tensor_to_f16(&gguf, bytes, &format!("{p}.ffn_up.weight"))?)?;
            let up_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, &format!("{p}.ffn_up.bias"))?)?;
            let down_w = up_f16(&Self::gguf_tensor_to_f16(&gguf, bytes, &format!("{p}.ffn_down.weight"))?)?;
            let down_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, &format!("{p}.ffn_down.bias"))?)?;
            let ln1_w = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, &format!("{p}.ln1.weight"))?)?;
            let ln1_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, &format!("{p}.ln1.bias"))?)?;
            let ln2_w = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, &format!("{p}.ln2.weight"))?)?;
            let ln2_b = up_f32(&Self::gguf_tensor_to_f32(&gguf, bytes, &format!("{p}.ln2.bias"))?)?;
            layer_views.push(VegaVisionLayerWeights {
                qkv_w_f16: qkv_w.as_device_ptr(),
                qkv_b_f32: qkv_b.as_device_ptr(),
                o_w_f16: o_w.as_device_ptr(),
                o_b_f32: o_b.as_device_ptr(),
                up_w_f16: up_w.as_device_ptr(),
                up_b_f32: up_b.as_device_ptr(),
                down_w_f16: down_w.as_device_ptr(),
                down_b_f32: down_b.as_device_ptr(),
                ln1_w_f32: ln1_w.as_device_ptr(),
                ln1_b_f32: ln1_b.as_device_ptr(),
                ln2_w_f32: ln2_w.as_device_ptr(),
                ln2_b_f32: ln2_b.as_device_ptr(),
            });
            layers.push(LoadedVisionLayer {
                _qkv_w: qkv_w,
                _qkv_b: qkv_b,
                _o_w: o_w,
                _o_b: o_b,
                _up_w: up_w,
                _up_b: up_b,
                _down_w: down_w,
                _down_b: down_b,
                _ln1_w: ln1_w,
                _ln1_b: ln1_b,
                _ln2_w: ln2_w,
                _ln2_b: ln2_b,
            });
        }

        let cap = max_tokens.max(64);
        let scratch_sz = Self::scratch_bytes_for(&geom, cap);
        let scratch = DeviceBuf::<u8>::alloc_uninit(stage, scratch_sz)?;
        let input_chw = DeviceBuf::<f32>::alloc_uninit(stage, 3 * cap * (geom.patch_area() as usize))?;
        let out_embd = DeviceBuf::<f32>::alloc_uninit(stage, cap * (geom.out_dim as usize))?;
        let vram_bytes =
            vram_cell.get() + (scratch.byte_len() + input_chw.byte_len() + out_embd.byte_len()) as u64;

        let patch_w_ptr = patch_w.as_device_ptr();
        let patch_b_ptr = patch_b.as_device_ptr();
        let pos_embd_ptr = pos_embd.as_device_ptr();
        let post_ln_w_ptr = post_ln_w.as_device_ptr();
        let post_ln_b_ptr = post_ln_b.as_device_ptr();
        let mm0_w_ptr = mm0_w.as_device_ptr();
        let mm0_b_ptr = mm0_b.as_device_ptr();
        let mm2_w_ptr = mm2_w.as_device_ptr();
        let mm2_b_ptr = mm2_b.as_device_ptr();

        tracing::info!(
            path = %path.display(),
            layers = geom.layers,
            width = geom.width,
            out_dim = geom.out_dim,
            max_tokens = cap,
            vram_mib = vram_bytes >> 20,
            elapsed_ms = t0.elapsed().as_millis(),
            "loaded elastic GPU 0 Qwen3-VL vision tower"
        );

        Ok(Self {
            geom,
            vram_bytes,
            max_tokens_cap: cap,
            _patch_w: patch_w,
            _patch_b: patch_b,
            _pos_embd: pos_embd,
            _post_ln_w: post_ln_w,
            _post_ln_b: post_ln_b,
            _mm0_w: mm0_w,
            _mm0_b: mm0_b,
            _mm2_w: mm2_w,
            _mm2_b: mm2_b,
            _layers: layers,
            layer_views: layer_views.into_boxed_slice(),
            patch_w_ptr,
            patch_b_ptr,
            pos_embd_ptr,
            post_ln_w_ptr,
            post_ln_b_ptr,
            mm0_w_ptr,
            mm0_b_ptr,
            mm2_w_ptr,
            mm2_b_ptr,
            scratch,
            input_chw,
            out_embd,
        })
    }

    fn encode(
        &mut self,
        prepared: &PreparedImage,
        rocblas_handle: *mut c_void,
        stream: &HipStream,
    ) -> Result<EncodedImage> {
        let m = prepared.n_tokens();
        if m == 0 {
            return Err(VegaError::InvalidRequest("empty prepared image".into()));
        }
        if m > self.max_tokens_cap {
            let new_cap = m;
            let scratch_sz = Self::scratch_bytes_for(&self.geom, new_cap);
            let old_ws = (self.scratch.byte_len()
                + self.input_chw.byte_len()
                + self.out_embd.byte_len()) as u64;
            self.scratch = DeviceBuf::<u8>::alloc_uninit(StageId::Stage0, scratch_sz)?;
            self.input_chw = DeviceBuf::<f32>::alloc_uninit(
                StageId::Stage0,
                3 * new_cap * (self.geom.patch_area() as usize),
            )?;
            self.out_embd =
                DeviceBuf::<f32>::alloc_uninit(StageId::Stage0, new_cap * (self.geom.out_dim as usize))?;
            let new_ws = (self.scratch.byte_len()
                + self.input_chw.byte_len()
                + self.out_embd.byte_len()) as u64;
            self.vram_bytes = self.vram_bytes.saturating_sub(old_ws).saturating_add(new_ws);
            self.max_tokens_cap = new_cap;
        }

        let rc_dev = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
        check_status("vegart_set_device(vision)", rc_dev)?;
        upload_slice_sync(&mut self.input_chw, &prepared.chw_f32, stream)?;

        let ctx = VegaVisionContext {
            abi_version: VEGART_FFI_ABI_VERSION,
            struct_size: std::mem::size_of::<VegaVisionContext>() as u32,
            device_ordinal: StageId::Stage0.device_ordinal(),
            n_layers: self.geom.layers,
            width: self.geom.width,
            heads: self.geom.heads,
            head_dim: self.geom.head_dim,
            ffn: self.geom.ffn,
            patch: self.geom.patch,
            merge: self.geom.merge,
            pos_grid: self.geom.pos_grid,
            merger_hidden: self.geom.merger_hidden,
            out_dim: self.geom.out_dim,
            eps: self.geom.eps,
            rope_theta: self.geom.rope_theta,
            rocblas_handle,
            patch_w_f16: self.patch_w_ptr,
            patch_b_f32: self.patch_b_ptr,
            pos_embd_f32: self.pos_embd_ptr,
            post_ln_w_f32: self.post_ln_w_ptr,
            post_ln_b_f32: self.post_ln_b_ptr,
            mm0_w_f16: self.mm0_w_ptr,
            mm0_b_f32: self.mm0_b_ptr,
            mm2_w_f16: self.mm2_w_ptr,
            mm2_b_f32: self.mm2_b_ptr,
            layers: self.layer_views.as_ptr(),
            scratch_base: self.scratch.as_mut_device_ptr().cast(),
            scratch_bytes: self.scratch.byte_len() as u64,
        };

        let rc = unsafe {
            vegart_vision_forward(
                &ctx,
                self.input_chw.as_device_ptr(),
                prepared.width,
                prepared.height,
                self.out_embd.as_mut_device_ptr(),
                stream.raw(),
            )
        };
        check_status("vegart_vision_forward", rc)?;

        let out_elems = m * (self.geom.out_dim as usize);
        let mut host_emb = vec![0.0_f32; out_elems];
        let rc_d2h = unsafe {
            vegart_memcpy_async(
                host_emb.as_mut_ptr().cast(),
                self.out_embd.as_device_ptr().cast(),
                out_elems * std::mem::size_of::<f32>(),
                VEGA_MEMCPY_D2H,
                stream.raw(),
            )
        };
        check_status("vision_embd_d2h", rc_d2h)?;
        stream.sync()?;

        Ok(EncodedImage {
            nx: prepared.nx,
            ny: prepared.ny,
            out_dim: self.geom.out_dim,
            hash: prepared.hash,
            embeddings: Arc::new(host_emb),
        })
    }
}

/// Stage 0 half of a pipelined prefill checkpoint, completed by `pipe_finish_stage1_cp`.
pub(crate) struct PipeCpHalf {
    prefix_len: usize,
    gdn: Vec<u8>,
    tap: Vec<u8>,
    /// Idle slot this checkpoint is parked into (its Stage 0 regions are already copied).
    park: Option<SlotId>,
}

/// Device-to-device copy of slot `src`'s `per_slot`-byte region of `buf` into slot `dst`, queued on
/// `stream` (the owning stage's compute stream; the device must be current).
fn d2d_slot_region<T: PodZeroable>(
    buf: &mut DeviceBuf<T>,
    per_slot: usize,
    src: SlotId,
    dst: SlotId,
    stream: &HipStream,
    what: &'static str,
) -> Result<()> {
    if per_slot == 0 {
        return Ok(());
    }
    let (s, d) = (usize::from(src.as_u16()), usize::from(dst.as_u16()));
    let total = buf.len() * std::mem::size_of::<T>();
    if s == d || (s.max(d) + 1) * per_slot > total {
        return Err(VegaError::InvalidLayout(format!(
            "{what}: slot copy {src} -> {dst} of {per_slot} B outside a {total} B buffer"
        )));
    }
    let base = buf.as_mut_device_ptr().cast::<u8>();
    // SAFETY: both `per_slot`-byte ranges lie inside `buf` (checked above) and are disjoint
    // (`s != d`); the copy is ordered on the stage's compute stream like every slot-state writer.
    let rc = unsafe {
        vegart_memcpy_async(
            base.add(d * per_slot).cast(),
            base.add(s * per_slot).cast(),
            per_slot,
            VEGA_MEMCPY_D2D,
            stream.raw(),
        )
    };
    check_status(what, rc)
}

/// Park one stage's half of a checkpoint: copy exactly the slot regions a checkpoint snapshots
/// (Stage 0: GDN, PLE history, QSA indexer tails + dead masks, tap ring; Stage 1: GDN, QSA indexer
/// tails + dead masks, tap ring) from `src` into idle `dst` on that stage's compute stream, i.e.
/// after the micro-chunk that ended at the checkpoint and before the next one. Every later
/// slot-state access through a copy stream waits for it (`park_copy_pending`).
fn park_stage_slot_d2d(st: &mut HipState, stage: StageId, src: SlotId, dst: SlotId) -> Result<()> {
    let rt = match stage {
        StageId::Stage0 => &mut st.stage0,
        StageId::Stage1 => &mut st.stage1,
    };
    let tail_bytes = rt.qsa_layers * 3 * 128 * std::mem::size_of::<f32>();
    let dead_bytes = rt.qsa_layers * 128 * std::mem::size_of::<f32>();
    let rc_dev = unsafe { vegart_set_device(stage.device_ordinal()) };
    check_status("vegart_set_device(park_d2d)", rc_dev)?;
    let StageRuntime {
        compute_stream,
        gdn_slot_states,
        ple_slot_hist,
        qsa_idx_tails,
        qsa_idx_dead,
        tap_slot_rings,
        gdn_bytes_per_slot,
        tap_bytes_per_slot,
        ..
    } = rt;
    let mut bytes = *gdn_bytes_per_slot + tail_bytes + dead_bytes + *tap_bytes_per_slot;
    d2d_slot_region(gdn_slot_states, *gdn_bytes_per_slot, src, dst, compute_stream, "park_gdn_d2d")?;
    if let Some(ple_hist) = ple_slot_hist.as_mut() {
        d2d_slot_region(ple_hist, PLE_HIST_BYTES, src, dst, compute_stream, "park_ple_d2d")?;
        bytes += PLE_HIST_BYTES;
    }
    d2d_slot_region(qsa_idx_tails, tail_bytes, src, dst, compute_stream, "park_qtail_d2d")?;
    d2d_slot_region(qsa_idx_dead, dead_bytes, src, dst, compute_stream, "park_qdead_d2d")?;
    d2d_slot_region(tap_slot_rings, *tap_bytes_per_slot, src, dst, compute_stream, "park_tap_d2d")?;
    st.park_copy_pending[stage.index()] = true;
    if stage == StageId::Stage0 {
        st.stage0_async_work_pending = true;
    }
    st.stats.checkpoint_park_d2d_bytes += bytes as u64;
    Ok(())
}

/// Byte layout of one stage's half of a prefill checkpoint inside a host staging buffer, in D2H
/// order: GDN state, PLE conv history (Stage 0 only; the range is reserved even without PLE),
/// QSA indexer tails, QSA dead masks, DFlash2 tap ring.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CpStageLayout {
    gdn_bytes: usize,
    ple_off: Option<usize>,
    tail_off: usize,
    tail_bytes: usize,
    dead_off: usize,
    dead_bytes: usize,
    tap_off: usize,
    tap_bytes: usize,
    total: usize,
}

impl CpStageLayout {
    fn of(rt: &StageRuntime, stage: StageId) -> Self {
        let gdn_bytes = rt.gdn_bytes_per_slot;
        let tail_bytes = rt.qsa_layers * 3 * 128 * std::mem::size_of::<f32>();
        let dead_bytes = rt.qsa_layers * 128 * std::mem::size_of::<f32>();
        let mut off = gdn_bytes;
        let ple_off = if stage == StageId::Stage0 {
            let o = off;
            off += PLE_HIST_BYTES;
            Some(o)
        } else {
            None
        };
        let tail_off = off;
        off += tail_bytes;
        let dead_off = off;
        off += dead_bytes;
        let tap_off = off;
        off += rt.tap_bytes_per_slot;
        Self {
            gdn_bytes,
            ple_off,
            tail_off,
            tail_bytes,
            dead_off,
            dead_bytes,
            tap_off,
            tap_bytes: rt.tap_bytes_per_slot,
            total: off,
        }
    }

    /// Host bytes one stage's checkpoint half occupies.
    pub(crate) fn total_bytes(&self) -> usize {
        self.total
    }
}

/// Queue the D2H copies of `slot`'s checkpoint regions of one stage into `dst` (laid out as
/// [`CpStageLayout`]) on `stream`, which must be ordered after the micro-chunk ending at the
/// checkpoint and before the next micro-chunk of that stage.
///
/// # Safety
/// `dst` must point to at least `CpStageLayout::of(rt, stage).total_bytes()` writable bytes of
/// pinned host memory that the host neither reads nor writes until `stream` passes this point.
unsafe fn queue_cp_stage_d2h(
    rt: &StageRuntime,
    stage: StageId,
    slot: SlotId,
    dst: *mut u8,
    stream: &HipStream,
) -> Result<CpStageLayout> {
    let lay = CpStageLayout::of(rt, stage);
    let dev = stage.device_ordinal();
    let s = slot.as_u16();
    let what: [&'static str; 5] = if stage == StageId::Stage0 {
        ["pipe_cp_gdn_d2h(0)", "pipe_cp_ple_d2h(0)", "pipe_cp_qtail_d2h(0)", "pipe_cp_qdead_d2h(0)", "pipe_cp_tap_d2h(0)"]
    } else {
        ["pipe_cp_gdn_d2h(1)", "pipe_cp_ple_d2h(1)", "pipe_cp_qtail_d2h(1)", "pipe_cp_qdead_d2h(1)", "pipe_cp_tap_d2h(1)"]
    };
    // SAFETY (all calls): every source is the slot's region of a live per-slot device buffer of
    // the stage, every destination range lies inside `dst[..lay.total]` (caller contract).
    let rc = unsafe {
        vegart_gdn_snapshot_d2h(dev, rt.gdn_slot_states.as_device_ptr().cast(), s, dst.cast(), lay.gdn_bytes, stream.raw())
    };
    check_status(what[0], rc)?;
    if let (Some(off), Some(ple_hist)) = (lay.ple_off, rt.ple_slot_hist.as_ref()) {
        let rc = unsafe {
            vegart_gdn_snapshot_d2h(dev, ple_hist.as_device_ptr().cast(), s, dst.add(off).cast(), PLE_HIST_BYTES, stream.raw())
        };
        check_status(what[1], rc)?;
    }
    let rc = unsafe {
        vegart_gdn_snapshot_d2h(
            dev,
            rt.qsa_idx_tails.as_device_ptr().cast(),
            s,
            dst.add(lay.tail_off).cast(),
            lay.tail_bytes,
            stream.raw(),
        )
    };
    check_status(what[2], rc)?;
    let rc = unsafe {
        vegart_gdn_snapshot_d2h(
            dev,
            rt.qsa_idx_dead.as_device_ptr().cast(),
            s,
            dst.add(lay.dead_off).cast(),
            lay.dead_bytes,
            stream.raw(),
        )
    };
    check_status(what[3], rc)?;
    if lay.tap_bytes > 0 {
        let rc = unsafe {
            vegart_gdn_snapshot_d2h(
                dev,
                rt.tap_slot_rings.as_device_ptr().cast(),
                s,
                dst.add(lay.tap_off).cast(),
                lay.tap_bytes,
                stream.raw(),
            )
        };
        check_status(what[4], rc)?;
    }
    Ok(lay)
}

/// Which checkpoint a Stage 0 half belongs to: prefix length, the PLE n-gram window at that
/// prefix, and the idle slot it is parked into (if any).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CpTarget {
    pub(crate) prefix_len: usize,
    pub(crate) prev_toks: [i32; 2],
    pub(crate) park: Option<SlotId>,
}

/// Assemble Stage 0's half of a checkpoint from its staged bytes `src` (no device access).
/// `snap_bytes` is `(gdn_snapshot_bytes, tap_snapshot_bytes)` of a full checkpoint.
fn build_stage0_cp_half(
    l0: &CpStageLayout,
    b1: usize,
    has_ple: bool,
    src: &[u8],
    target: CpTarget,
    snap_bytes: (usize, usize),
) -> PipeCpHalf {
    let CpTarget {
        prefix_len,
        prev_toks,
        park,
    } = target;
    let (gdn_snap_bytes, tap_snap_bytes) = snap_bytes;
    let b0 = l0.gdn_bytes;
    let ple_off = b0 + b1;
    let prev_off = ple_off + PLE_HIST_BYTES;
    let q0_off = prev_off + PLE_PREV_TOK_BYTES;
    let mut gdn = if let Some(mut recycled) = vegart_core::buf_pool::take_recycled_buf(gdn_snap_bytes) {
        if b0 + b1 < gdn_snap_bytes {
            recycled[b0 + b1..].fill(0);
        }
        recycled
    } else {
        vec![0u8; gdn_snap_bytes]
    };
    parallel_copy_slice(&mut gdn[..b0], &src[..b0]);
    if let Some(ple_b) = l0.ple_off.filter(|_| has_ple && ple_off + PLE_HIST_BYTES <= gdn_snap_bytes) {
        gdn[ple_off..ple_off + PLE_HIST_BYTES].copy_from_slice(&src[ple_b..ple_b + PLE_HIST_BYTES]);
    }
    if prev_off + PLE_PREV_TOK_BYTES <= gdn_snap_bytes {
        gdn[prev_off..prev_off + 4].copy_from_slice(&prev_toks[0].to_le_bytes());
        gdn[prev_off + 4..prev_off + 8].copy_from_slice(&prev_toks[1].to_le_bytes());
    }
    let (tb, db) = (l0.tail_bytes, l0.dead_bytes);
    if q0_off + tb + db <= gdn_snap_bytes {
        gdn[q0_off..q0_off + tb].copy_from_slice(&src[l0.tail_off..l0.tail_off + tb]);
        gdn[q0_off + tb..q0_off + tb + db].copy_from_slice(&src[l0.dead_off..l0.dead_off + db]);
    }
    let mut tap = vegart_core::buf_pool::take_recycled_buf(tap_snap_bytes)
        .unwrap_or_else(|| vec![0u8; tap_snap_bytes]);
    let t0 = l0.tap_bytes;
    if t0 > 0 && t0 <= tap_snap_bytes {
        parallel_copy_slice(&mut tap[..t0], &src[l0.tap_off..l0.tap_off + t0]);
    }
    PipeCpHalf {
        prefix_len,
        gdn,
        tap,
        park,
    }
}

/// Complete a checkpoint with Stage 1's staged bytes `src` (no device access).
fn build_stage1_cp_full(
    l0: &CpStageLayout,
    l1: &CpStageLayout,
    src: &[u8],
    half: PipeCpHalf,
    gdn_snap_bytes: usize,
    tap_snap_bytes: usize,
) -> PrefillCheckpointCapture {
    let PipeCpHalf {
        prefix_len,
        mut gdn,
        mut tap,
        park,
    } = half;
    let (b0, b1) = (l0.gdn_bytes, l1.gdn_bytes);
    let (t0, t1) = (l0.tap_bytes, l1.tap_bytes);
    let q1_off = b0 + b1 + PLE_HIST_BYTES + PLE_PREV_TOK_BYTES + l0.tail_bytes + l0.dead_bytes;
    parallel_copy_slice(&mut gdn[b0..b0 + b1], &src[..b1]);
    let (tb, db) = (l1.tail_bytes, l1.dead_bytes);
    if q1_off + tb + db <= gdn_snap_bytes {
        gdn[q1_off..q1_off + tb].copy_from_slice(&src[l1.tail_off..l1.tail_off + tb]);
        gdn[q1_off + tb..q1_off + tb + db].copy_from_slice(&src[l1.dead_off..l1.dead_off + db]);
    }
    if t1 > 0 && t0 + t1 <= tap_snap_bytes {
        parallel_copy_slice(&mut tap[t0..t0 + t1], &src[l1.tap_off..l1.tap_off + t1]);
    }
    PrefillCheckpointCapture {
        prefix_len,
        gdn_state: gdn,
        tap_state: tap,
        parked_slot: park,
    }
}

/// Capture Stage 0's half of a prefill checkpoint for `slot` once Stage 0 finished the micro-chunk
/// ending at `prefix_len` and before it launches the next one (synchronous, via `pinned_bounce`).
/// With `park`, the same Stage 0 state is also copied device-to-device into that idle slot.
fn pipe_snapshot_stage0_cp(
    st: &mut HipState,
    slot: SlotId,
    prefix_len: usize,
    prev_toks: [i32; 2],
    gdn_snap_bytes: usize,
    tap_snap_bytes: usize,
    park: Option<SlotId>,
) -> Result<PipeCpHalf> {
    let bounce_base = st.pinned_bounce.as_mut_ptr();
    // SAFETY: `pinned_bounce` holds `max_dma >= gdn0 + PLE + tails + taps` bytes and the host
    // reads it only after the copy stream sync below.
    let l0 = unsafe {
        queue_cp_stage_d2h(&st.stage0, StageId::Stage0, slot, bounce_base, &st.stage0.copy_d2h_stream)?
    };
    st.stage0.copy_d2h_stream.sync()?;
    let half = build_stage0_cp_half(
        &l0,
        st.stage1.gdn_bytes_per_slot,
        st.stage0.ple_slot_hist.is_some(),
        st.pinned_bounce.as_slice(),
        CpTarget {
            prefix_len,
            prev_toks,
            park,
        },
        (gdn_snap_bytes, tap_snap_bytes),
    );
    st.stats.gdn_d2h_bytes += l0.gdn_bytes as u64;
    if let Some(dst) = park {
        park_stage_slot_d2d(st, StageId::Stage0, slot, dst)?;
        st.slot_prev_tokens[usize::from(dst.as_u16())] = prev_toks;
    }
    Ok(half)
}

/// Complete Stage 1's half of a pending prefill checkpoint for `slot` once Stage 1 finished that
/// same micro-chunk and before it launches the next one (synchronous, via `pinned_bounce`), and
/// park its Stage 1 state too when the Stage 0 half was parked.
fn pipe_finish_stage1_cp(
    st: &mut HipState,
    slot: SlotId,
    half: PipeCpHalf,
    gdn_snap_bytes: usize,
    tap_snap_bytes: usize,
) -> Result<PrefillCheckpointCapture> {
    let park = half.park;
    let bounce_base = st.pinned_bounce.as_mut_ptr();
    // SAFETY: as in `pipe_snapshot_stage0_cp`, for Stage 1's (smaller) half.
    let l1 = unsafe {
        queue_cp_stage_d2h(&st.stage1, StageId::Stage1, slot, bounce_base, &st.stage1.copy_d2h_stream)?
    };
    st.stage1.copy_d2h_stream.sync()?;
    let l0 = CpStageLayout::of(&st.stage0, StageId::Stage0);
    let cp = build_stage1_cp_full(&l0, &l1, st.pinned_bounce.as_slice(), half, gdn_snap_bytes, tap_snap_bytes);
    st.stats.gdn_d2h_bytes += l1.gdn_bytes as u64;
    if let Some(dst) = park {
        park_stage_slot_d2d(st, StageId::Stage1, slot, dst)?;
        st.stats.checkpoint_parks += 1;
    }
    Ok(cp)
}

struct HipState {
    stage0: StageRuntime,
    stage1: StageRuntime,
    _stage_link: StageLink,
    graph_cache: GraphCache,
    ple_reader: Option<PleShardReader>,
    ple_offsets_scratch: Vec<usize>,
    ple_pinned: [PinnedBuf<u8>; 2],
    logits_pinned: PinnedBuf<f32>,
    logits_host_buf: Vec<f32>,
    slot_prev_tokens: Vec<[i32; 2]>,
    pending_verify: Vec<Option<PendingVerifySlot>>,
    bank_verify: [Vec<Option<PendingVerifySlot>>; 2],
    solo_pw2_a_meta: Vec<Option<PendingVerifySlot>>,
    bank_stage0_in_flight: [Option<HipStage0Pending>; 2],
    bank_stage1_in_flight: [Option<HipStage1Pending>; 2],
    pending_stage0_rollbacks: Vec<PendingStageRollback>,
    pending_stage1_rollbacks: Vec<PendingStageRollback>,
    /// M9 Stage 0 pre-step backup queued early by `prestage_stage0_backup` (see `backup_hoist`).
    s0_hoist: Stage0BackupHoist,
    stage0_async_work_pending: bool,
    stage1_rollback_pt_in_flight: bool,
    /// A checkpoint park D2D copy is queued on `stage{0,1}.compute_stream` and not yet waited
    /// for; slot-state accessors that use the copy streams sync the compute stream first.
    park_copy_pending: [bool; 2],
    next_pipe_batch_id: u64,
    decode_bounce: [PinnedBuf<u8>; 2],
    dflash2: Option<DFlash2Runtime>,
    vision_model: Option<LoadedVisionModel>,
    pinned_bounce: PinnedBuf<u8>,
    /// In-flight step-able pipelined prefill (gap-filling interleave), if any.
    prefill_lane: Option<HipPrefillLane>,
    /// Lane-private pinned buffers, kept across lanes and regrown on demand.
    lane_bufs: Option<PrefillLaneBuffers>,
    stats: BackendStats,
    decode_telemetry: Option<DecodeTelemetry>,
}

/// GPU timing events of pipelined decode (`speculative.telemetry`). Each pair brackets one stage
/// launch on that stage's compute stream and is read back with a non-blocking elapsed-time query
/// only after a sync the pipeline performs anyway (or when the pair is about to be re-recorded,
/// dropping the sample if it is still pending), so telemetry never adds a host wait.
/// Event banks of the per-micro-chunk prefill telemetry ring (`DecodeTelemetry::pf_s0` / `pf_s1`).
const PF_EVENT_BANKS: usize = 4;

struct DecodeTelemetry {
    stage0: [[HipEvent; 2]; 2],
    stage1: [[HipEvent; 2]; 2],
    draft: [HipEvent; 2],
    /// Idle pipelined prefill: `[start, end]` of micro-chunk `k`'s Stage 0 / Stage 1 forward in
    /// bank `k % PF_EVENT_BANKS`, read after the syncs the micro-chunk loop already performs.
    /// Four banks: the prefill lane queues `S0[k + 1]` before it reads `S0[k]`, whose gap needs
    /// `S0[k - 1]`'s end event intact.
    pf_s0: [[HipEvent; 2]; PF_EVENT_BANKS],
    pf_s1: [[HipEvent; 2]; PF_EVENT_BANKS],
    /// `total_tokens` of the group each bank's Stage 0 / Stage 1 pair is timing.
    stage0_armed: [Option<usize>; 2],
    stage1_armed: [Option<usize>; 2],
    timings: DecodeStageTimings,
}

impl DecodeTelemetry {
    fn new(enabled: bool) -> Result<Option<Self>> {
        if !enabled {
            return Ok(None);
        }
        let pair = |stage| -> Result<[HipEvent; 2]> {
            Ok([HipEvent::new_timed(stage)?, HipEvent::new_timed(stage)?])
        };
        Ok(Some(Self {
            stage0: [pair(StageId::Stage0)?, pair(StageId::Stage0)?],
            stage1: [pair(StageId::Stage1)?, pair(StageId::Stage1)?],
            draft: pair(StageId::Stage1)?,
            pf_s0: [
                pair(StageId::Stage0)?,
                pair(StageId::Stage0)?,
                pair(StageId::Stage0)?,
                pair(StageId::Stage0)?,
            ],
            pf_s1: [
                pair(StageId::Stage1)?,
                pair(StageId::Stage1)?,
                pair(StageId::Stage1)?,
                pair(StageId::Stage1)?,
            ],
            stage0_armed: [None, None],
            stage1_armed: [None, None],
            timings: DecodeStageTimings::default(),
        }))
    }

    fn take_ms(pair: &[HipEvent; 2], armed: &mut Option<usize>) -> Option<(usize, f64)> {
        let total_tokens = armed.take()?;
        pair[1]
            .elapsed_ms_since(&pair[0])
            .map(|ms| (total_tokens, f64::from(ms)))
    }

    /// Forward ms of prefill micro-chunk `k` (bank `k % PF_EVENT_BANKS`) and, for `k >= 1`, the
    /// GPU gap since micro-chunk `k - 1` ended. Both events of `k` and the end of `k - 1` must have
    /// completed.
    fn pf_take(pairs: &[[HipEvent; 2]; PF_EVENT_BANKS], k: usize) -> (Option<f64>, Option<f64>) {
        let cur = &pairs[k % PF_EVENT_BANKS];
        let ms = cur[1].elapsed_ms_since(&cur[0]).map(f64::from);
        let gap = if k > 0 {
            cur[0]
                .elapsed_ms_since(&pairs[(k - 1) % PF_EVENT_BANKS][1])
                .map(f64::from)
        } else {
            None
        };
        (ms, gap)
    }

    fn harvest_stage0(&mut self, bank: usize) {
        if let Some((t, ms)) = Self::take_ms(&self.stage0[bank], &mut self.stage0_armed[bank]) {
            self.timings.record_stage0(t, ms);
        }
    }

    fn harvest_stage1(&mut self, bank: usize) {
        if let Some((t, ms)) = Self::take_ms(&self.stage1[bank], &mut self.stage1_armed[bank]) {
            self.timings.record_stage1(t, ms);
        }
    }
}

// SAFETY: Synchronized via `Mutex<HipState>` inside `HipStageBackend`.
unsafe impl Send for HipState {}

/// Production dual-MI50 (`gfx906`, fixed `PP=2`) `StageBackend` implementation.
pub struct HipStageBackend {
    vocab_size: usize,
    max_slots: u16,
    l1_block_capacity: u32,
    kv_block_bytes: [usize; 2],
    idx_page_bytes: usize,
    gdn_snapshot_bytes: usize,
    tap_snapshot_bytes: usize,
    max_batch_tokens: usize,
    enable_hip_graphs: bool,
    enable_decode_pipe: bool,
    batch_invariant: bool,
    vision_path: Option<std::path::PathBuf>,
    vision_geom: Option<VitGeometry>,
    vision_max_tokens: u32,
    live_prefill_sweeps: AtomicU64,
    live_prefill_tokens: AtomicU64,
    state: Mutex<HipState>,
}

// SAFETY: All interior state is exclusively synchronized by `Mutex<HipState>`.
unsafe impl Send for HipStageBackend {}
unsafe impl Sync for HipStageBackend {}

impl std::fmt::Debug for HipStageBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipStageBackend")
            .field("vocab_size", &self.vocab_size)
            .field("max_slots", &self.max_slots)
            .field("l1_block_capacity", &self.l1_block_capacity)
            .field("kv_block_bytes", &self.kv_block_bytes)
            .field("max_batch_tokens", &self.max_batch_tokens)
            .field("enable_hip_graphs", &self.enable_hip_graphs)
            .finish_non_exhaustive()
    }
}

fn upload_slice_async<T: PodZeroable>(
    dst: &mut DeviceBuf<T>,
    src: &[T],
    stream: &HipStream,
) -> Result<()> {
    if src.len() > dst.len() {
        return Err(VegaError::CapacityExhausted(format!(
            "H2D upload {} elems exceeds DeviceBuf capacity {} on {}",
            src.len(),
            dst.len(),
            dst.stage()
        )));
    }
    if src.is_empty() {
        return Ok(());
    }
    let bytes = std::mem::size_of_val(src);
    // SAFETY: Select owning GPU before issuing async H2D copy on `stream`.
    let rc_dev = unsafe { vegart_set_device(dst.stage().device_ordinal()) };
    check_status("vegart_set_device(H2D)", rc_dev)?;
    // SAFETY: Caller guarantees `src` outlives `stream` synchronization.
    let rc = unsafe {
        vegart_memcpy_async(
            dst.as_mut_device_ptr().cast(),
            src.as_ptr().cast(),
            bytes,
            VEGA_MEMCPY_H2D,
            stream.raw(),
        )
    };
    check_status("vegart_memcpy_async(H2D)", rc)
}

fn copy_pod_slice_to_bytes<T: PodZeroable>(dst: &mut [u8], off: usize, src: &[T]) -> Result<()> {
    let bytes = std::mem::size_of_val(src);
    if off.checked_add(bytes).is_none_or(|end| end > dst.len()) {
        return Err(VegaError::CapacityExhausted(format!(
            "meta slab write offset {off} + {bytes} B exceeds slab len {}",
            dst.len()
        )));
    }
    if bytes > 0 {
        // SAFETY: `T: PodZeroable` has no padding/drop invariants; `src` is valid for `bytes`.
        let src_bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), bytes) };
        dst[off..off + bytes].copy_from_slice(src_bytes);
    }
    Ok(())
}

fn upload_meta_field_pinned<T: PodZeroable>(
    rt: &mut StageRuntime,
    off: usize,
    cap_elems: usize,
    src: &[T],
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    if src.len() > cap_elems {
        return Err(VegaError::CapacityExhausted(format!(
            "meta field len {} exceeds cap {cap_elems} on {}",
            src.len(),
            rt.stage
        )));
    }
    let bytes = std::mem::size_of_val(src);
    copy_pod_slice_to_bytes(rt.pinned_meta.meta_slab[0].as_mut_slice(), off, src)?;
    let rc_dev = unsafe { vegart_set_device(rt.stage.device_ordinal()) };
    check_status("vegart_set_device(meta_field)", rc_dev)?;
    // SAFETY: `off + bytes <= meta_slab.len()` checked above.
    let rc = unsafe {
        vegart_memcpy_async(
            rt.step_bufs.meta_slab.as_mut_device_ptr().add(off).cast(),
            rt.pinned_meta.meta_slab[0].as_ptr().add(off).cast(),
            bytes,
            VEGA_MEMCPY_H2D,
            rt.compute_stream.raw(),
        )
    };
    check_status("vegart_memcpy_async(meta_field)", rc)
}

fn download_error_mailbox_sync(rt: &StageRuntime) -> Result<u32> {
    let mut raw = [0u8; 4];
    download_range_sync(
        &rt.step_bufs.meta_slab,
        rt.step_bufs.meta_layout.off_error_mailbox,
        &mut raw,
        &rt.copy_d2h_stream,
    )?;
    Ok(u32::from_le_bytes(raw))
}

#[allow(clippy::too_many_arguments)]
fn upload_step_meta_pinned_bank(
    rt: &mut StageRuntime,
    bank: usize,
    seq_offsets: &[u32],
    seq_pos: &[u32],
    slot_ids: &[u16],
    compute_final_logits: &[u8],
    output_row_indices: &[u32],
    page_table: &[u32],
    pt_offsets: &[u32],
    token_ids: &[u32],
) -> Result<()> {
    let bank_idx = bank & 1;
    let upload_bytes = pack_step_meta_pinned_bank(
        rt,
        bank_idx,
        seq_offsets,
        seq_pos,
        slot_ids,
        compute_final_logits,
        output_row_indices,
        page_table,
        pt_offsets,
        token_ids,
    )?;
    h2d_step_meta_pinned_bank(rt, bank_idx, upload_bytes)
}

/// Pack step metadata into `rt.pinned_meta.meta_slab[bank]` and return the bytes to upload.
#[allow(clippy::too_many_arguments)]
fn pack_step_meta_pinned_bank(
    rt: &mut StageRuntime,
    bank: usize,
    seq_offsets: &[u32],
    seq_pos: &[u32],
    slot_ids: &[u16],
    compute_final_logits: &[u8],
    output_row_indices: &[u32],
    page_table: &[u32],
    pt_offsets: &[u32],
    token_ids: &[u32],
) -> Result<usize> {
    let fields = StepMetaFields {
        layout: rt.step_bufs.meta_layout,
        seq_offsets,
        seq_pos,
        slot_ids,
        compute_final_logits,
        output_row_indices,
        page_table,
        pt_offsets,
        token_ids,
    };
    pack_step_meta_into(rt.stage, &mut rt.pinned_meta.meta_slab[bank & 1], &fields)
}

/// One step's metadata arrays, uploaded together into a stage's device `meta_slab`.
struct StepMetaFields<'a> {
    layout: StepMetaLayout,
    seq_offsets: &'a [u32],
    seq_pos: &'a [u32],
    slot_ids: &'a [u16],
    compute_final_logits: &'a [u8],
    output_row_indices: &'a [u32],
    page_table: &'a [u32],
    pt_offsets: &'a [u32],
    token_ids: &'a [u32],
}

/// Pack `m` into the pinned host mirror `pinned` (zeroing the error mailbox) and return the bytes
/// to upload. The caller guarantees no earlier copy still reads `pinned`.
fn pack_step_meta_into(
    stage: StageId,
    pinned: &mut PinnedBuf<u8>,
    m: &StepMetaFields<'_>,
) -> Result<usize> {
    let l = m.layout;
    let (seq_offsets, seq_pos, slot_ids, compute_final_logits) =
        (m.seq_offsets, m.seq_pos, m.slot_ids, m.compute_final_logits);
    let (output_row_indices, page_table, pt_offsets, token_ids) =
        (m.output_row_indices, m.page_table, m.pt_offsets, m.token_ids);
    if seq_offsets.len() > l.cap_seq_offsets
        || seq_pos.len() > l.cap_seq_pos
        || slot_ids.len() > l.cap_slot_ids
        || compute_final_logits.len() > l.cap_compute_final_logits
        || output_row_indices.len() > l.cap_output_row_indices
        || page_table.len() > l.cap_page_table
        || pt_offsets.len() > l.cap_pt_offsets
        || token_ids.len() > l.cap_token_ids
        || pinned.len() < l.total_bytes
    {
        return Err(VegaError::CapacityExhausted(format!(
            "step metadata exceeds pre-allocated slab capacities on {stage}"
        )));
    }
    let dst = pinned.as_mut_slice();
    copy_pod_slice_to_bytes(dst, l.off_seq_offsets, seq_offsets)?;
    copy_pod_slice_to_bytes(dst, l.off_seq_pos, seq_pos)?;
    copy_pod_slice_to_bytes(dst, l.off_slot_ids, slot_ids)?;
    copy_pod_slice_to_bytes(dst, l.off_compute_final_logits, compute_final_logits)?;
    copy_pod_slice_to_bytes(dst, l.off_pt_offsets, pt_offsets)?;
    dst[l.off_error_mailbox..l.off_error_mailbox + 4].fill(0);
    copy_pod_slice_to_bytes(dst, l.off_output_row_indices, output_row_indices)?;
    copy_pod_slice_to_bytes(dst, l.off_token_ids, token_ids)?;
    copy_pod_slice_to_bytes(dst, l.off_page_table, page_table)?;
    // `page_table` sits last so short decode steps never transfer unused tail page-table capacity.
    Ok(l.off_page_table + std::mem::size_of_val(page_table))
}

/// Upload the first `upload_bytes` of a packed pinned step-meta mirror into `meta_slab` in ONE
/// async H2D on `stream`.
fn h2d_step_meta(
    stage: StageId,
    meta_slab: &mut DeviceBuf<u8>,
    stream: &HipStream,
    pinned: &PinnedBuf<u8>,
    upload_bytes: usize,
) -> Result<()> {
    if upload_bytes > meta_slab.len() || upload_bytes > pinned.len() {
        return Err(VegaError::CapacityExhausted(format!(
            "step metadata upload of {upload_bytes} B exceeds the meta slab on {stage}"
        )));
    }
    let rc_dev = unsafe { vegart_set_device(stage.device_ordinal()) };
    check_status("vegart_set_device(step_meta)", rc_dev)?;
    // SAFETY: `upload_bytes <= min(meta_slab.len(), pinned.len())` checked above.
    let rc = unsafe {
        vegart_memcpy_async(
            meta_slab.as_mut_device_ptr().cast(),
            pinned.as_ptr().cast(),
            upload_bytes,
            VEGA_MEMCPY_H2D,
            stream.raw(),
        )
    };
    check_status("vegart_memcpy_async(step_meta_slab)", rc)
}

/// Pack `m` into `pinned` and upload all 9 fields in ONE pinned H2D on `stream`. The caller
/// guarantees no earlier copy still reads `pinned`.
fn upload_step_meta_via(
    stage: StageId,
    meta_slab: &mut DeviceBuf<u8>,
    stream: &HipStream,
    pinned: &mut PinnedBuf<u8>,
    m: &StepMetaFields<'_>,
) -> Result<()> {
    let upload_bytes = pack_step_meta_into(stage, pinned, m)?;
    h2d_step_meta(stage, meta_slab, stream, pinned, upload_bytes)
}

/// Upload `upload_bytes` of a packed `pinned_meta.meta_slab[bank]` into the device meta slab in ONE
/// pinned H2D on `rt.compute_stream`.
fn h2d_step_meta_pinned_bank(rt: &mut StageRuntime, bank: usize, upload_bytes: usize) -> Result<()> {
    let StageRuntime {
        stage,
        step_bufs,
        compute_stream,
        pinned_meta,
        ..
    } = rt;
    h2d_step_meta(
        *stage,
        &mut step_bufs.meta_slab,
        compute_stream,
        &pinned_meta.meta_slab[bank & 1],
        upload_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
fn upload_step_meta_pinned(
    rt: &mut StageRuntime,
    seq_offsets: &[u32],
    seq_pos: &[u32],
    slot_ids: &[u16],
    compute_final_logits: &[u8],
    output_row_indices: &[u32],
    page_table: &[u32],
    pt_offsets: &[u32],
    token_ids: &[u32],
) -> Result<()> {
    upload_step_meta_pinned_bank(
        rt,
        0,
        seq_offsets,
        seq_pos,
        slot_ids,
        compute_final_logits,
        output_row_indices,
        page_table,
        pt_offsets,
        token_ids,
    )
}

/// Upload one rollback `page_table` into a disjoint slice of `rt.pinned_meta.rollback_pt` and
/// `rt.replay.rollback_pt` so multiple slot rollbacks on the same stage never race on pinned RAM.
fn upload_rollback_pt_packed(
    rt: &mut StageRuntime,
    pt: &[u32],
    cursor: &mut usize,
) -> Result<*const u32> {
    if pt.is_empty() {
        return Ok(rt.replay.rollback_pt.as_device_ptr());
    }
    let cap = rt
        .replay
        .rollback_pt
        .len()
        .min(rt.pinned_meta.rollback_pt.len());
    if pt.len() > cap {
        return Err(VegaError::CapacityExhausted(format!(
            "rollback page_table len {} exceeds capacity {cap} on {}",
            pt.len(),
            rt.stage
        )));
    }
    if *cursor + pt.len() > cap {
        rt.compute_stream.sync()?;
        *cursor = 0;
    }
    let off = *cursor;
    *cursor += pt.len();
    rt.pinned_meta.rollback_pt.as_mut_slice()[off..off + pt.len()].copy_from_slice(pt);
    let rc_dev = unsafe { vegart_set_device(rt.stage.device_ordinal()) };
    check_status("vegart_set_device(rollback_pt)", rc_dev)?;
    // SAFETY: `off + pt.len() <= cap <= min(replay.rollback_pt.len(), pinned_meta.rollback_pt.len())`.
    let dst_ptr = unsafe { rt.replay.rollback_pt.as_mut_device_ptr().add(off) };
    let src_ptr = unsafe { rt.pinned_meta.rollback_pt.as_ptr().add(off) };
    let rc = unsafe {
        vegart_memcpy_async(
            dst_ptr.cast(),
            src_ptr.cast(),
            std::mem::size_of_val(pt),
            VEGA_MEMCPY_H2D,
            rt.compute_stream.raw(),
        )
    };
    check_status("vegart_memcpy_async(rollback_pt)", rc)?;
    Ok(dst_ptr as *const u32)
}

fn upload_slice_sync<T: PodZeroable>(
    dst: &mut DeviceBuf<T>,
    src: &[T],
    stream: &HipStream,
) -> Result<()> {
    upload_slice_async(dst, src, stream)?;
    if src.is_empty() {
        return Ok(());
    }
    stream.sync()
}

fn download_slice_sync<T: PodZeroable>(
    src: &DeviceBuf<T>,
    dst: &mut [T],
    stream: &HipStream,
) -> Result<()> {
    download_range_sync(src, 0, dst, stream)
}

fn download_range_sync<T: PodZeroable>(
    src: &DeviceBuf<T>,
    elem_offset: usize,
    dst: &mut [T],
    stream: &HipStream,
) -> Result<()> {
    if elem_offset
        .checked_add(dst.len())
        .is_none_or(|end| end > src.len())
    {
        return Err(VegaError::CapacityExhausted(format!(
            "D2H download offset {elem_offset} + {} elems exceeds DeviceBuf len {} on {}",
            dst.len(),
            src.len(),
            src.stage()
        )));
    }
    if dst.is_empty() {
        return Ok(());
    }
    let bytes = std::mem::size_of_val(dst);
    // SAFETY: Select owning GPU before issuing D2H copy on `stream`.
    let rc_dev = unsafe { vegart_set_device(src.stage().device_ordinal()) };
    check_status("vegart_set_device(D2H)", rc_dev)?;
    // SAFETY: `elem_offset + dst.len() <= src.len()` was validated above.
    let rc = unsafe {
        vegart_memcpy_async(
            dst.as_mut_ptr().cast(),
            src.as_device_ptr().add(elem_offset).cast(),
            bytes,
            VEGA_MEMCPY_D2H,
            stream.raw(),
        )
    };
    check_status("vegart_memcpy_async(D2H)", rc)?;
    stream.sync()
}

fn build_rope_tables(max_pos: usize, n_rot: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = n_rot / 2;
    let mut cos_tab = vec![0.0f32; max_pos * half];
    let mut sin_tab = vec![0.0f32; max_pos * half];
    let mut freqs = vec![0.0f64; half];
    for (p, freq) in freqs.iter_mut().enumerate() {
        *freq = theta.powf(-2.0 * (p as f64) / (n_rot as f64));
    }
    for pos in 0..max_pos {
        let pf = pos as f64;
        for p in 0..half {
            let ang = pf * freqs[p];
            cos_tab[pos * half + p] = ang.cos() as f32;
            sin_tab[pos * half + p] = ang.sin() as f32;
        }
    }
    (cos_tab, sin_tab)
}

fn f16_from_f32_ieee(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let rawexp = (x >> 23) & 0xFF;
    let exp = rawexp as i32 - 127 + 15;
    let mut man = x & 0x007F_FFFF;
    if rawexp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x0200 } else { 0 };
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        man |= 0x0080_0000;
        let sh = (14 - exp) as u32;
        let mut h = (man >> sh) & 0x03FF;
        let rem = man & ((1u32 << sh) - 1);
        let half = 1u32 << (sh - 1);
        if rem > half || (rem == half && (h & 1) != 0) {
            h += 1;
        }
        return sign | (h as u16);
    }
    let mut h = sign | ((exp as u16) << 10) | ((man >> 13) as u16);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    h
}

/// Saturating BF16 -> FP16 conversion (bit-identical to `dequant_bf16_vec8_to_f16_kernel`),
/// accelerated via a 128 KiB 65536-entry LUT (~0.2s for 1.3 GiB of HC weights at startup!).
fn convert_bf16_bytes_to_f16_sat(src: &[u8]) -> Result<Vec<u8>> {
    use std::sync::OnceLock;
    static LUT: OnceLock<Box<[u16; 65536]>> = OnceLock::new();
    let lut = LUT.get_or_init(|| {
        let mut t = Box::new([0u16; 65536]);
        for (b, slot) in t.iter_mut().enumerate() {
            let f = f32::from_bits((b as u32) << 16);
            let c = if f.is_nan() { f } else { f.clamp(-65504.0, 65504.0) };
            *slot = f16_from_f32_ieee(c);
        }
        t
    });
    if !src.len().is_multiple_of(2) {
        return Err(VegaError::InvalidLayout(format!(
            "BF16 tensor byte length {} not even",
            src.len()
        )));
    }
    let mut out = vec![0u8; src.len()];
    for (dst, chunk) in out.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
        let b = u16::from_le_bytes([chunk[0], chunk[1]]);
        let h = lut[usize::from(b)].to_le_bytes();
        dst[0] = h[0];
        dst[1] = h[1];
    }
    Ok(out)
}

/// Multi-threaded memcpy helper for large (>= 1 MiB) host/pinned buffers (parallelizes both
/// memory bandwidth and Linux anonymous-mmap minor page faults across up to 4 CPU cores).
/// Piece size for pipelining GDN restore host copies with their H2D DMA (see restore_slot_gdn).
const GDN_RESTORE_CHUNK: usize = 16 << 20;

fn parallel_copy_slice(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    if src.len() >= 1024 * 1024 {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(4);
        let chunk = src.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            for (d_c, s_c) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
                s.spawn(move || d_c.copy_from_slice(s_c));
            }
        });
    } else {
        dst.copy_from_slice(src);
    }
}

fn upload_raw_tensor(
    stage: StageId,
    bytes: &[u8],
    stream: &HipStream,
    owned: &mut Vec<DeviceBuf<u8>>,
) -> Result<*const c_void> {
    let mut buf = DeviceBuf::<u8>::alloc_uninit(stage, bytes.len())?;
    upload_slice_sync(&mut buf, bytes, stream)?;
    let ptr = buf.as_device_ptr().cast();
    owned.push(buf);
    Ok(ptr)
}

/// Stream an arbitrary byte slice to GPU HBM2 through double-buffered pinned host RAM
/// (avoids ROCr's slow single-threaded pageable staging lock during 52 GiB GGUF startup load).
fn upload_raw_tensor_pinned(
    stage: StageId,
    bytes: &[u8],
    stream: &HipStream,
    pins: &mut [PinnedBuf<u8>; 2],
    events: &[HipEvent; 2],
    owned: &mut Vec<DeviceBuf<u8>>,
) -> Result<*const c_void> {
    let mut buf = DeviceBuf::<u8>::alloc_uninit(stage, bytes.len())?;
    if !bytes.is_empty() {
        let chunk_cap = pins[0].len();
        let rc_dev = unsafe { vegart_set_device(stage.device_ordinal()) };
        check_status("vegart_set_device(upload_pin)", rc_dev)?;
        let mut in_use = [false; 2];
        let mut b = 0usize;
        let mut off = 0usize;
        while off < bytes.len() {
            let len = (bytes.len() - off).min(chunk_cap);
            if in_use[b] {
                events[b].sync()?;
            }
            pins[b].as_mut_slice()[..len].copy_from_slice(&bytes[off..off + len]);
            let rc = unsafe {
                vegart_memcpy_async(
                    buf.as_mut_device_ptr().add(off).cast(),
                    pins[b].as_ptr().cast(),
                    len,
                    VEGA_MEMCPY_H2D,
                    stream.raw(),
                )
            };
            check_status("vegart_memcpy_async(upload_pin)", rc)?;
            events[b].record(stream)?;
            in_use[b] = true;
            b ^= 1;
            off += len;
        }
        stream.sync()?;
    }
    let ptr = buf.as_device_ptr().cast();
    owned.push(buf);
    Ok(ptr)
}

/// Pack and stream one layer's 512 routed experts (`gate`, `up`, `down`) directly from `mmap` into
/// double-buffered 64 MiB pinned host RAM across 4 CPU threads, overlapping SSD reads + CPU pack
/// with PCIe Gen3 x16 H2D DMA (zero 900 MiB intermediate pageable buffer!).
#[allow(clippy::too_many_arguments)]
fn upload_expert_slab_pinned(
    stage: StageId,
    g_raw: &[u8],
    u_raw: &[u8],
    d_raw: &[u8],
    n_exp: usize,
    gate_exp_bytes: usize,
    down_exp_bytes: usize,
    up_off: usize,
    down_off: usize,
    blob_stride: usize,
    stream: &HipStream,
    pins: &mut [PinnedBuf<u8>; 2],
    events: &[HipEvent; 2],
    owned: &mut Vec<DeviceBuf<u8>>,
) -> Result<u64> {
    let total_exp_bytes = n_exp * blob_stride;
    let mut d_exp = DeviceBuf::<u8>::alloc_uninit(stage, total_exp_bytes)?;
    let max_exps_per_chunk = (pins[0].len() / blob_stride).max(1);
    let rc_dev = unsafe { vegart_set_device(stage.device_ordinal()) };
    check_status("vegart_set_device(upload_exp_pin)", rc_dev)?;

    let mut in_use = [false; 2];
    let mut b = 0usize;
    let mut e_lo = 0usize;
    while e_lo < n_exp {
        let e_hi = (e_lo + max_exps_per_chunk).min(n_exp);
        let count = e_hi - e_lo;
        let chunk_bytes = count * blob_stride;
        if in_use[b] {
            events[b].sync()?;
        }
        let dst = &mut pins[b].as_mut_slice()[..chunk_bytes];
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(4)
            .min(count);
        let per_thr = count.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (t_idx, sub) in dst.chunks_mut(per_thr * blob_stride).enumerate() {
                let start_e = e_lo + t_idx * per_thr;
                let sub_count = sub.len() / blob_stride;
                s.spawn(move || {
                    for local_i in 0..sub_count {
                        let e = start_e + local_i;
                        let base = local_i * blob_stride;
                        sub[base..base + gate_exp_bytes]
                            .copy_from_slice(&g_raw[e * gate_exp_bytes..(e + 1) * gate_exp_bytes]);
                        sub[base + up_off..base + up_off + gate_exp_bytes]
                            .copy_from_slice(&u_raw[e * gate_exp_bytes..(e + 1) * gate_exp_bytes]);
                        sub[base + down_off..base + down_off + down_exp_bytes]
                            .copy_from_slice(&d_raw[e * down_exp_bytes..(e + 1) * down_exp_bytes]);
                    }
                });
            }
        });
        let rc = unsafe {
            vegart_memcpy_async(
                d_exp.as_mut_device_ptr().add(e_lo * blob_stride).cast(),
                pins[b].as_ptr().cast(),
                chunk_bytes,
                VEGA_MEMCPY_H2D,
                stream.raw(),
            )
        };
        check_status("vegart_memcpy_async(upload_exp_pin)", rc)?;
        events[b].record(stream)?;
        in_use[b] = true;
        b ^= 1;
        e_lo = e_hi;
    }
    stream.sync()?;
    let ptr = d_exp.as_device_ptr() as u64;
    owned.push(d_exp);
    Ok(ptr)
}

impl HipStageBackend {
    /// Initialize the production dual-MI50 (`PP=2`) HIP backend from `RuntimeConfig`.
    ///
    /// Requires at least 2 ROCm `gfx906` devices and a valid `cfg.model.gguf_path`.
    pub fn new(cfg: &RuntimeConfig) -> Result<Self> {
        cfg.validate()?;

        let mut dev_count = 0i32;
        // SAFETY: Queries ROCm HIP device count.
        let rc = unsafe { vegart_device_count(&mut dev_count) };
        check_status("vegart_device_count", rc)?;
        if dev_count < 2 {
            return Err(VegaError::InvalidConfig(format!(
                "VegaRT fixed PP=2 HipStageBackend requires >= 2 HIP GPUs, found {dev_count}"
            )));
        }

        let gguf_path = cfg.model.gguf_path.as_ref().ok_or_else(|| {
            VegaError::InvalidConfig(
                "model.gguf_path must be set when starting production HipStageBackend".into(),
            )
        })?;
        // SAFETY: Model GGUF file is immutable read-only weight storage during server startup load.
        let mapped = unsafe { HostFileMap::open_mmap_unchecked(gguf_path, false)? }
            .with_retained_page_cache(cfg.pipeline.retain_weight_page_cache);
        mapped.advise_sequential();
        let gguf = GgufFile::parse(mapped.as_slice())?;

        let spec = Qwen38FlashNextSpec::new();
        let geom = spec.geometry();
        let split = cfg.pipeline.layer_split;
        spec.validate_split(split)?;

        let max_slots = cfg.pipeline.max_active_slots;
        let max_batch_tokens = cfg.scheduler.max_batch_tokens;
        let l1_blocks = cfg.cache.l1_blocks_override.unwrap_or(L1_BASE_BLOCKS);

        let rope_theta = gguf
            .metadata
            .get("qwen4exp.rope.freq_base")
            .and_then(GgufValue::as_f64)
            .unwrap_or(DEFAULT_ROPE_THETA);
        let rms_eps = gguf
            .metadata
            .get("qwen4exp.attention.layer_norm_rms_epsilon")
            .and_then(GgufValue::as_f64)
            .map(|v| v as f32)
            .unwrap_or(DEFAULT_RMS_EPS);

        let ple_path_opt = auto_detect_ple_path(cfg.model.ple_path.as_ref(), gguf_path);
        let has_ple_shard = ple_path_opt.is_some();
        if !has_ple_shard && gguf.tensors.contains_key("blk.1.ple_key.weight") {
            tracing::warn!(
                "model has blk.1.ple_* tensors but no PLE shard 2 found; pass --ple or set model.ple_path for exact logits parity"
            );
        }

        let (cos_host, sin_host) = build_rope_tables(ROPE_MAX_POS, ROPE_N_ROT, rope_theta);

        tracing::info!(
            rope_theta,
            rms_eps,
            layer_split = split,
            max_slots,
            l1_blocks,
            has_ple_shard,
            ple_io = ?cfg.pipeline.ple_io,
            "loading Qwen3.8-Flash-Next weights onto dual MI50 GPUs"
        );

        // Both stages load at once, one thread per GPU, each with its own transient 2 x 64 MiB
        // pinned buffers for double-buffered PCIe upload (freed after load). HIP's current device
        // is per thread and the stages share only read-only inputs, so the uploaded bytes are the
        // same as a sequential load; startup takes the slower stage's time instead of the sum.
        const LOAD_PIN_BYTES: usize = 64 * 1024 * 1024;
        let load_stage = |stage: StageId| -> Result<StageRuntime> {
            let mut load_pins = [
                PinnedBuf::<u8>::alloc_zeroed(LOAD_PIN_BYTES)?,
                PinnedBuf::<u8>::alloc_zeroed(LOAD_PIN_BYTES)?,
            ];
            Self::init_stage(
                stage,
                &spec,
                split,
                max_slots,
                max_batch_tokens,
                l1_blocks,
                rms_eps,
                has_ple_shard,
                &gguf,
                &mapped,
                &cos_host,
                &sin_host,
                &mut load_pins,
            )
        };
        let (stage0, stage1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| load_stage(StageId::Stage0));
            let h1 = s.spawn(|| load_stage(StageId::Stage1));
            let r0 = h0.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
            let r1 = h1.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
            (r0, r1)
        });
        let (mut stage0, mut stage1) = (stage0?, stage1?);
        if let Some(gs) = stage1.step_bufs.gpu_sample.as_mut() {
            gs.extras.verify_stats_enabled = cfg.speculative.telemetry;
        }
        // DFlash2 proposal calibration base (`VEGART_SPEC_TUNING_FILE` may override it live).
        let df2_cal = VegaDf2DraftCalibration {
            temp_scale: cfg.speculative.df2_temp_scale,
            depth_temp_scales: cfg.speculative.df2_depth_temp_scales_padded(),
            draft_top_p: cfg.speculative.df2_draft_top_p,
        };
        // SAFETY: Host-only setter copying a POD descriptor.
        let rc = unsafe { vegart_dflash2_set_draft_calibration(&df2_cal) };
        check_status("vegart_dflash2_set_draft_calibration", rc)?;
        // The sequential load left Stage 1's GPU current on this thread; later setup relies on it.
        let rc = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device", rc)?;

        let hidden_bounce_bytes = max_batch_tokens
            * usize::from(geom.hc_streams)
            * (geom.hidden_size as usize)
            * std::mem::size_of::<f32>();
        let tap_bounce_bytes = max_batch_tokens
            * 2
            * (geom.hidden_size as usize)
            * std::mem::size_of::<f32>();
        let stage_link = StageLink::new(hidden_bounce_bytes, tap_bounce_bytes)?;

        let gdn_snapshot_bytes =
            stage0.gdn_bytes_per_slot + stage1.gdn_bytes_per_slot + geom.ple_conv_tail_bytes as usize;
        let tap_snapshot_bytes = stage0.tap_bytes_per_slot + stage1.tap_bytes_per_slot;
        let kv_block_bytes = [stage0.kv_block_bytes, stage1.kv_block_bytes];
        let idx_page_bytes = (geom.idx_key_dim as usize) * std::mem::size_of::<f32>();

        let dflash2 = match &cfg.model.dflash2_path {
            Some(df2_path) if cfg.speculative.enabled => Some(DFlash2Runtime::load(
                df2_path,
                cfg.model.draft_vocab_path.as_deref(),
                &gguf,
                mapped.as_slice(),
                &stage1,
                max_slots,
            )?),
            _ => None,
        };

        // Release shard 1's page cache before warming PLE shard 2 unless
        // pipeline.retain_weight_page_cache keeps it for fast restarts (then this is a no-op).
        mapped.drop_page_cache();
        drop(mapped);

        let ple_reader = match ple_path_opt {
            Some(ple_path) => {
                tracing::info!(
                    path = %ple_path.display(),
                    ple_io = ?cfg.pipeline.ple_io,
                    "opening Qwen3.8-Flash-Next PLE shard 2"
                );
                Some(PleShardReader::open(&ple_path, &gguf, cfg.pipeline.ple_io)?)
            }
            None => None,
        };

        let pipe_cp_dma = stage0
            .gdn_bytes_per_slot
            .max(stage1.gdn_bytes_per_slot)
            + (geom.ple_conv_tail_bytes as usize)
            + stage0.tap_bytes_per_slot.max(stage1.tap_bytes_per_slot);
        let max_dma = gdn_snapshot_bytes
            .max(tap_snapshot_bytes)
            .max(pipe_cp_dma)
            .max(kv_block_bytes[0])
            .max(kv_block_bytes[1])
            .max(hidden_bounce_bytes + tap_bounce_bytes + 64);
        let pinned_bounce = PinnedBuf::alloc_zeroed(max_dma)?;
        let decode_bounce_bytes = REPLAY_MAX_TOKENS
            * (usize::from(geom.hc_streams) + 2)
            * (geom.hidden_size as usize)
            * std::mem::size_of::<f32>()
            + 64;
        let decode_bounce = [
            PinnedBuf::alloc_zeroed(decode_bounce_bytes)?,
            PinnedBuf::alloc_zeroed(decode_bounce_bytes)?,
        ];
        let ple_pinned = [
            PinnedBuf::alloc_zeroed(max_batch_tokens * PLE_TOKEN_BYTES)?,
            PinnedBuf::alloc_zeroed(max_batch_tokens * PLE_TOKEN_BYTES)?,
        ];
        let logits_pinned = PinnedBuf::alloc_zeroed(16 * (geom.vocab_size as usize))?;

        let batch_invariant = std::env::var("VEGA_BATCH_INVARIANT")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let enable_decode_pipe = std::env::var("VEGART_DISABLE_DECODE_PIPE")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);

        // Resolve optional elastic vision mmproj path & parse header metadata (0 B VRAM until first image).
        let vision_path = if cfg.pipeline.elastic_vision {
            cfg.model.vision_path.clone().or_else(|| {
                gguf_path.parent().and_then(|dir| {
                    std::fs::read_dir(dir).ok()?.find_map(|e| {
                        let p = e.ok()?.path();
                        let name = p.file_name()?.to_str()?;
                        if name.starts_with("mmproj") && name.ends_with(".gguf") {
                            Some(p)
                        } else {
                            None
                        }
                    })
                })
            })
        } else {
            None
        };
        let vision_geom = match &vision_path {
            Some(vp) => {
                let header = GgufFile::parse_header_from_file(vp)?;
                let g = VitGeometry::from_gguf(&header)?;
                tracing::info!(
                    path = %vp.display(),
                    layers = g.layers,
                    width = g.width,
                    out_dim = g.out_dim,
                    max_tokens = cfg.pipeline.vision_max_tokens,
                    "registered elastic vision projector (unloaded, 0 MiB VRAM until first image)"
                );
                Some(g)
            }
            None => None,
        };

        // Automatic L1 sizing: regrow the pool into the VRAM left after every other startup
        // allocation, keeping the configured headroom (plus the vision reserve on GPU 0).
        let l1_blocks = if cfg.cache.l1_blocks_override.is_none() {
            Self::auto_grow_l1(&mut stage0, &mut stage1, l1_blocks, &cfg.cache, vision_path.is_some())?
        } else {
            l1_blocks
        };

        let backend = Self {
            vocab_size: geom.vocab_size as usize,
            max_slots,
            l1_block_capacity: l1_blocks,
            kv_block_bytes,
            idx_page_bytes,
            gdn_snapshot_bytes,
            tap_snapshot_bytes,
            max_batch_tokens,
            enable_hip_graphs: cfg.pipeline.enable_hip_graphs,
            enable_decode_pipe,
            batch_invariant,
            vision_path,
            vision_geom,
            vision_max_tokens: cfg.pipeline.vision_max_tokens,
            live_prefill_sweeps: AtomicU64::new(0),
            live_prefill_tokens: AtomicU64::new(0),
            state: Mutex::new(HipState {
                stage0,
                stage1,
                _stage_link: stage_link,
                graph_cache: GraphCache::new(),
                ple_reader,
                ple_offsets_scratch: Vec::with_capacity(max_batch_tokens * PLE_N_HEADS),
                ple_pinned,
                logits_pinned,
                logits_host_buf: Vec::new(),
                slot_prev_tokens: vec![[-1i32; 2]; usize::from(max_slots)],
                pending_verify: vec![None; usize::from(max_slots)],
                bank_verify: [
                    vec![None; usize::from(max_slots)],
                    vec![None; usize::from(max_slots)],
                ],
                solo_pw2_a_meta: vec![None; usize::from(max_slots)],
                bank_stage0_in_flight: [None, None],
                bank_stage1_in_flight: [None, None],
                pending_stage0_rollbacks: Vec::new(),
                pending_stage1_rollbacks: Vec::new(),
                s0_hoist: Stage0BackupHoist::default(),
                stage0_async_work_pending: false,
                park_copy_pending: [false, false],
                stage1_rollback_pt_in_flight: false,
                next_pipe_batch_id: 1,
                decode_bounce,
                dflash2,
                vision_model: None,
                pinned_bounce,
                prefill_lane: None,
                lane_bufs: None,
                stats: BackendStats::default(),
                decode_telemetry: DecodeTelemetry::new(cfg.speculative.telemetry)?,
            }),
        };
        {
            let mut st = backend
                .state
                .lock()
                .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
            Self::lane_prealloc(&mut st, max_batch_tokens, backend.vocab_size)?;
        }
        Ok(backend)
    }

    /// Grow both stages' L1 pools to [`plan_l1_auto_blocks`]'s target (identical block count on
    /// both GPUs). Falls back to `current` blocks if the larger allocation fails. Returns the
    /// final block count.
    fn auto_grow_l1(
        stage0: &mut StageRuntime,
        stage1: &mut StageRuntime,
        current: u32,
        cache: &vegart_core::config::CacheConfig,
        vision_reserve: bool,
    ) -> Result<u32> {
        const MIB: u64 = 1024 * 1024;
        let keep = cache.l1_auto_min_free_vram_mib * MIB;
        let mut budgets = [L1GpuBudget { free_bytes: 0, block_bytes: 0, keep_free_bytes: 0 }; 2];
        for (b, rt) in budgets.iter_mut().zip([&*stage0, &*stage1]) {
            let (mut free_b, mut total_b) = (0usize, 0usize);
            // SAFETY: Both out-pointers are valid for writes for the duration of the call.
            let rc = unsafe {
                vegart_device_mem_info(rt.stage.device_ordinal(), &mut free_b, &mut total_b)
            };
            check_status("vegart_device_mem_info", rc)?;
            let vision = if vision_reserve && rt.stage == StageId::Stage0 {
                ELASTIC_VISION_RESERVE_MIB * MIB
            } else {
                0
            };
            *b = L1GpuBudget {
                free_bytes: free_b as u64,
                block_bytes: rt.kv_block_bytes as u64,
                keep_free_bytes: keep + vision,
            };
        }
        let target = plan_l1_auto_blocks(current, cache.l1_auto_max_blocks, &budgets);
        if target > current {
            let grown = Self::resize_l1_pool(stage0, target)
                .and_then(|()| Self::resize_l1_pool(stage1, target));
            if let Err(e) = grown {
                tracing::warn!(target, current, error = %e, "L1 auto-grow failed; keeping base pool");
                Self::resize_l1_pool(stage0, current)?;
                Self::resize_l1_pool(stage1, current)?;
                return Ok(current);
            }
        }
        tracing::info!(
            l1_blocks = target,
            l1_tokens = u64::from(target) * 64,
            free_mib_gpu0 = budgets[0].free_bytes / MIB,
            free_mib_gpu1 = budgets[1].free_bytes / MIB,
            keep_free_mib = cache.l1_auto_min_free_vram_mib,
            "sized L1 VRAM pool automatically"
        );
        Ok(target)
    }

    /// Replace `rt`'s (still unused) L1 pool with a zeroed one of `blocks` blocks. The old pool is
    /// freed first so the new one can reuse its VRAM.
    fn resize_l1_pool(rt: &mut StageRuntime, blocks: u32) -> Result<()> {
        if rt.ctx.kv_pool.num_blocks == blocks {
            return Ok(());
        }
        let bytes = (blocks as usize)
            .checked_mul(rt.kv_block_bytes)
            .ok_or_else(|| VegaError::InvalidLayout("L1 pool size overflow".into()))?;
        drop(std::mem::replace(&mut rt.kv_pool, DeviceBuf::<u8>::alloc_zeroed(rt.stage, 1)?));
        rt.kv_pool = DeviceBuf::<u8>::alloc_zeroed(rt.stage, bytes)?;
        rt.ctx.kv_pool.pool_base = rt.kv_pool.as_mut_device_ptr().cast();
        rt.ctx.kv_pool.num_blocks = blocks;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn init_stage(
        stage: StageId,
        spec: &Qwen38FlashNextSpec,
        layer_split: u16,
        max_slots: u16,
        max_batch_tokens: usize,
        l1_blocks: u32,
        rms_eps: f32,
        has_ple_shard: bool,
        gguf: &GgufFile,
        gguf_map: &HostFileMap,
        cos_host: &[f32],
        sin_host: &[f32],
        load_pins: &mut [PinnedBuf<u8>; 2],
    ) -> Result<StageRuntime> {
        let t_stage_load = Instant::now();
        let gguf_bytes = gguf_map.as_slice();
        let rc = unsafe { vegart_set_device(stage.device_ordinal()) };
        check_status("vegart_set_device", rc)?;

        let compute_stream = HipStream::new(stage, StreamKind::Compute)?;
        let copy_d2h_stream = HipStream::new(stage, StreamKind::CopyD2H)?;
        let copy_h2d_stream = HipStream::new(stage, StreamKind::CopyH2D)?;
        let link_h2d_done = HipEvent::new(stage)?;
        let bank_h2d_done = [HipEvent::new(stage)?, HipEvent::new(stage)?];
        let bank_d2h_done = [HipEvent::new(stage)?, HipEvent::new(stage)?];
        let rollback_pt_done = HipEvent::new(stage)?;
        let load_events = [HipEvent::new(stage)?, HipEvent::new(stage)?];
        let rocblas = RocblasHandle::new(stage)?;

        let geom = spec.geometry();
        let (gdn_layers, qsa_layers) = spec.stage_layer_counts(stage, layer_split);
        let kv_layout = K8V4BlockLayout::try_new(
            usize::from(qsa_layers),
            (geom.n_head_kv * geom.head_dim) as usize,
            geom.idx_key_dim as usize,
        )?;
        let kv_block_bytes = kv_layout.total_block_bytes();
        let kv_pool = DeviceBuf::<u8>::alloc_zeroed(stage, (l1_blocks as usize) * kv_block_bytes)?;

        let gdn_bytes_per_slot =
            usize::from(gdn_layers) * (geom.gdn_state_bytes_per_layer as usize);
        let gdn_slot_states =
            DeviceBuf::<u8>::alloc_zeroed(stage, usize::from(max_slots) * gdn_bytes_per_slot.max(256))?;

        let mut ple_slot_hist = if stage == StageId::Stage0 {
            Some(DeviceBuf::<u8>::alloc_zeroed(
                stage,
                usize::from(max_slots) * PLE_HIST_BYTES,
            )?)
        } else {
            None
        };

        let idx_dim = geom.idx_key_dim as usize;
        let qsa_idx_tails = DeviceBuf::<f32>::alloc_zeroed(
            stage,
            usize::from(max_slots) * usize::from(qsa_layers).max(1) * 3 * idx_dim,
        )?;
        let qsa_idx_dead = DeviceBuf::<f32>::alloc_zeroed(
            stage,
            usize::from(max_slots) * usize::from(qsa_layers).max(1) * idx_dim,
        )?;

        let stage_taps = spec.stage_dflash2_taps(stage, layer_split);
        let tap_bytes_per_slot = (geom.dflash2_tap_snapshot_bytes as usize) / 2;
        let tap_slot_rings = DeviceBuf::<u8>::alloc_zeroed(
            stage,
            usize::from(max_slots) * tap_bytes_per_slot.max(256),
        )?;

        let mut rope_cos = DeviceBuf::<f32>::alloc_uninit(stage, cos_host.len())?;
        let mut rope_sin = DeviceBuf::<f32>::alloc_uninit(stage, sin_host.len())?;
        upload_slice_sync(&mut rope_cos, cos_host, &compute_stream)?;
        upload_slice_sync(&mut rope_sin, sin_host, &compute_stream)?;

        let mut raw_tensors = Vec::new();
        let mut expert_ptr_tables = Vec::new();
        let mut planar_ql = Vec::new();
        let mut planar_qh = Vec::new();
        let mut planar_scales = Vec::new();
        let mut planar_d = Vec::new();
        let mut soa_qs = Vec::new();
        let mut soa_d = Vec::new();

        let try_upload = |name: &str,
                              raw_tensors: &mut Vec<DeviceBuf<u8>>,
                              load_pins: &mut [PinnedBuf<u8>; 2]|
         -> Result<Option<(*const c_void, u32)>> {
            if let Some(info) = gguf.tensors.get(name) {
                let data = gguf.tensor_bytes(gguf_bytes, name)?;
                let ptr = upload_raw_tensor_pinned(
                    stage,
                    data,
                    &compute_stream,
                    load_pins,
                    &load_events,
                    raw_tensors,
                )?;
                Ok(Some((ptr, info.ggml_type as u32)))
            } else {
                Ok(None)
            }
        };

        let require_upload = |name: &str,
                                  raw_tensors: &mut Vec<DeviceBuf<u8>>,
                                  load_pins: &mut [PinnedBuf<u8>; 2]|
         -> Result<(*const c_void, u32)> {
            try_upload(name, raw_tensors, load_pins)?.ok_or_else(|| {
                VegaError::GgufParse(format!("required tensor '{name}' missing from GGUF"))
            })
        };

        let require_upload_hc_f16 = |name: &str,
                                     raw_tensors: &mut Vec<DeviceBuf<u8>>,
                                     load_pins: &mut [PinnedBuf<u8>; 2]|
         -> Result<(*const c_void, bool)> {
            let info = gguf.tensors.get(name).ok_or_else(|| {
                VegaError::GgufParse(format!("required tensor '{name}' missing from GGUF"))
            })?;
            let data = gguf.tensor_bytes(gguf_bytes, name)?;
            if info.ggml_type == vegart_core::quant::GgmlType::Bf16 {
                let f16_bytes = convert_bf16_bytes_to_f16_sat(data)?;
                let ptr = upload_raw_tensor_pinned(
                    stage,
                    &f16_bytes,
                    &compute_stream,
                    load_pins,
                    &load_events,
                    raw_tensors,
                )?;
                Ok((ptr, true))
            } else {
                let ptr = upload_raw_tensor_pinned(
                    stage,
                    data,
                    &compute_stream,
                    load_pins,
                    &load_events,
                    raw_tensors,
                )?;
                Ok((ptr, false))
            }
        };

        let mut try_upload_soa_q8 = |name: &str| -> Result<VegaSoaQ80View> {
            if let Some(info) = gguf.tensors.get(name) {
                if info.ggml_type == vegart_core::quant::GgmlType::Q8_0 {
                    let data = gguf.tensor_bytes(gguf_bytes, name)?;
                    let soa = repack_q8_0_soa(data)?;
                    let mut d_qs = DeviceBuf::<i8>::alloc_uninit(stage, soa.qs.len())?;
                    let mut d_d = DeviceBuf::<u16>::alloc_uninit(stage, soa.d.len())?;
                    upload_slice_sync(&mut d_qs, &soa.qs, &compute_stream)?;
                    upload_slice_sync(&mut d_d, &soa.d, &compute_stream)?;
                    let view = VegaSoaQ80View {
                        qs: d_qs.as_device_ptr(),
                        d: d_d.as_device_ptr(),
                        n_in: info.dims[0] as u32,
                        n_out: info.dims.get(1).copied().unwrap_or(1) as u32,
                    };
                    soa_qs.push(d_qs);
                    soa_d.push(d_d);
                    return Ok(view);
                }
            }
            Ok(VegaSoaQ80View::default())
        };

        let mut try_upload_planar_q6k = |name: &str| -> Result<VegaPlanarQ6KView> {
            if let Some(info) = gguf.tensors.get(name) {
                if info.ggml_type == vegart_core::quant::GgmlType::Q6K {
                    let data = gguf.tensor_bytes(gguf_bytes, name)?;
                    let planar = repack_q6_k_planar(data)?;
                    let ql_i32: Vec<i32> = planar
                        .ql
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let qh_i32: Vec<i32> = planar
                        .qh
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let mut d_ql = DeviceBuf::<i32>::alloc_uninit(stage, ql_i32.len())?;
                    let mut d_qh = DeviceBuf::<i32>::alloc_uninit(stage, qh_i32.len())?;
                    let mut d_sc = DeviceBuf::<i8>::alloc_uninit(stage, planar.scales.len())?;
                    let mut d_d = DeviceBuf::<u16>::alloc_uninit(stage, planar.d.len())?;
                    upload_slice_sync(&mut d_ql, &ql_i32, &compute_stream)?;
                    upload_slice_sync(&mut d_qh, &qh_i32, &compute_stream)?;
                    upload_slice_sync(&mut d_sc, &planar.scales, &compute_stream)?;
                    upload_slice_sync(&mut d_d, &planar.d, &compute_stream)?;
                    let view = VegaPlanarQ6KView {
                        ql: d_ql.as_device_ptr(),
                        qh: d_qh.as_device_ptr(),
                        scales: d_sc.as_device_ptr(),
                        d: d_d.as_device_ptr(),
                        n_in: info.dims[0] as u32,
                        n_out: info.dims.get(1).copied().unwrap_or(1) as u32,
                    };
                    planar_ql.push(d_ql);
                    planar_qh.push(d_qh);
                    planar_scales.push(d_sc);
                    planar_d.push(d_d);
                    return Ok(view);
                }
            }
            Ok(VegaPlanarQ6KView::default())
        };

        let mut tok_emb_w = std::ptr::null();
        let mut tok_emb_quant = 0u32;
        let mut tok_emb_row_bytes = 0u32;
        if stage == StageId::Stage0 {
            let info = gguf
                .tensors
                .get("token_embd.weight")
                .or_else(|| gguf.tensors.get("tok_embeddings.weight"))
                .ok_or_else(|| VegaError::GgufParse("token_embd.weight missing from GGUF".into()))?;
            let data = gguf.tensor_bytes(gguf_bytes, &info.name)?;
            tok_emb_w = upload_raw_tensor_pinned(
                stage,
                data,
                &compute_stream,
                load_pins,
                &load_events,
                &mut raw_tensors,
            )?;
            tok_emb_quant = info.ggml_type as u32;
            tok_emb_row_bytes = info.ggml_type.tensor_bytes(info.dims[0], 1)? as u32;
        }

        let mut output_hc = VegaHcWeights::default();
        let mut lm_head_q6k = VegaPlanarQ6KView::default();
        if stage == StageId::Stage1 {
            let (wn, _) = require_upload("output_hc_norm.weight", &mut raw_tensors, load_pins)?;
            let (wd, wd_f16) =
                require_upload_hc_f16("output_hc_down.weight", &mut raw_tensors, load_pins)?;
            let (wu, wu_f16) =
                require_upload_hc_f16("output_hc_up.weight", &mut raw_tensors, load_pins)?;
            output_hc = VegaHcWeights {
                w_norm: wn.cast(),
                w_down: wd.cast(),
                w_up: wu.cast(),
                w_inject: std::ptr::null(),
                weights_are_f16: u32::from(wd_f16 && wu_f16),
                reserved: 0,
            };

            let info = gguf
                .tensors
                .get("output.weight")
                .or_else(|| gguf.tensors.get("lm_head.weight"))
                .ok_or_else(|| VegaError::GgufParse("output.weight missing from GGUF".into()))?;
            if info.ggml_type != vegart_core::quant::GgmlType::Q6K {
                return Err(VegaError::GgufParse(format!(
                    "expected Q6_K output.weight for planar LM head, got {:?}",
                    info.ggml_type
                )));
            }
            lm_head_q6k = try_upload_planar_q6k(&info.name)?;
        }

        // Build complete per-layer weight descriptors (100% resident experts + HC + PLE + QSA/GDN)
        let layer_range = spec.stage_layer_range(stage, layer_split);
        let mut layers = Vec::with_capacity(layer_range.len());
        let mut local_qsa = 0u32;
        let mut local_gdn = 0u32;
        let mut local_tap = 0u32;
        // Reusable single-layer expert read buffers so each layer reads `down`, `gate`, `up`
        // sequentially in ascending file offset order (full sequential SSD throughput + immediate
        // page-cache drop so 52 GiB GGUF never triggers kernel reclaim stalls!).
        let mut exp_g_buf: Vec<u8> = Vec::new();
        let mut exp_u_buf: Vec<u8> = Vec::new();
        let mut exp_d_buf: Vec<u8> = Vec::new();

        for l in layer_range {
            let kind = spec.layer_kind(LayerId::new(l));
            let is_qsa = u32::from(kind != LayerKind::Gdn);
            let is_tap = u32::from(stage_taps.contains(&LayerId::new(l)));
            let mut lw = VegaLayerWeights {
                layer_idx: u32::from(l),
                is_qsa,
                qsa_local_idx: if is_qsa != 0 { local_qsa } else { 0 },
                gdn_local_idx: if is_qsa == 0 { local_gdn } else { 0 },
                is_dflash2_tap: is_tap,
                tap_local_idx: if is_tap != 0 { local_tap } else { 0 },
                ..VegaLayerWeights::default()
            };

            // Hyper-connections (attention + FFN) — pre-converted saturating BF16 -> FP16 (0 B extra VRAM!)
            let (an, _) =
                require_upload(&format!("blk.{l}.hc_attn_norm.weight"), &mut raw_tensors, load_pins)?;
            let (ad, ad_f16) = require_upload_hc_f16(
                &format!("blk.{l}.hc_attn_down.weight"),
                &mut raw_tensors,
                load_pins,
            )?;
            let (au, au_f16) = require_upload_hc_f16(
                &format!("blk.{l}.hc_attn_up.weight"),
                &mut raw_tensors,
                load_pins,
            )?;
            let (ai, ai_f16) = require_upload_hc_f16(
                &format!("blk.{l}.hc_attn_inject.weight"),
                &mut raw_tensors,
                load_pins,
            )?;
            lw.attn_hc = VegaHcWeights {
                w_norm: an.cast(),
                w_down: ad.cast(),
                w_up: au.cast(),
                w_inject: ai.cast(),
                weights_are_f16: u32::from(ad_f16 && au_f16 && ai_f16),
                reserved: 0,
            };

            let (fn_, _) =
                require_upload(&format!("blk.{l}.hc_ffn_norm.weight"), &mut raw_tensors, load_pins)?;
            let (fd, fd_f16) = require_upload_hc_f16(
                &format!("blk.{l}.hc_ffn_down.weight"),
                &mut raw_tensors,
                load_pins,
            )?;
            let (fu, fu_f16) = require_upload_hc_f16(
                &format!("blk.{l}.hc_ffn_up.weight"),
                &mut raw_tensors,
                load_pins,
            )?;
            let (fi, fi_f16) = require_upload_hc_f16(
                &format!("blk.{l}.hc_ffn_inject.weight"),
                &mut raw_tensors,
                load_pins,
            )?;
            lw.moe_hc = VegaHcWeights {
                w_norm: fn_.cast(),
                w_down: fd.cast(),
                w_up: fu.cast(),
                w_inject: fi.cast(),
                weights_are_f16: u32::from(fd_f16 && fu_f16 && fi_f16),
                reserved: 0,
            };

            if is_qsa != 0 {
                local_qsa += 1;
                lw.qsa_q_q6k = try_upload_planar_q6k(&format!("blk.{l}.attn_q.weight"))?;
                if lw.qsa_q_q6k.ql.is_null() {
                    let (pq, qq) =
                        require_upload(&format!("blk.{l}.attn_q.weight"), &mut raw_tensors, load_pins)?;
                    lw.qsa_q_w = pq;
                    lw.qsa_q_quant = qq;
                } else {
                    lw.qsa_q_quant = vegart_core::quant::GgmlType::Q6K as u32;
                }
                let (pk, qk) =
                    require_upload(&format!("blk.{l}.attn_k.weight"), &mut raw_tensors, load_pins)?;
                lw.qsa_k_w = pk;
                lw.qsa_k_quant = qk;
                let (pv, qv) =
                    require_upload(&format!("blk.{l}.attn_v.weight"), &mut raw_tensors, load_pins)?;
                lw.qsa_v_w = pv;
                lw.qsa_v_quant = qv;

                lw.qsa_out_soa = try_upload_soa_q8(&format!("blk.{l}.attn_output.weight"))?;
                if lw.qsa_out_soa.qs.is_null() {
                    let (po, _) = require_upload(
                        &format!("blk.{l}.attn_output.weight"),
                        &mut raw_tensors,
                        load_pins,
                    )?;
                    lw.qsa_out_w = po;
                }
                let (piq, _) = require_upload(
                    &format!("blk.{l}.indexer.q_proj.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.qsa_idx_q_bf16 = piq.cast();
                let (pik, _) = require_upload(
                    &format!("blk.{l}.indexer.k_proj.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.qsa_idx_k_bf16 = pik.cast();
                let (qn, _) = require_upload(
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.qsa_q_norm = qn.cast();
                let (kn, _) = require_upload(
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.qsa_k_norm = kn.cast();
                let (iqn, _) = require_upload(
                    &format!("blk.{l}.indexer.q_norm.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.qsa_idx_q_norm = iqn.cast();
                let (ikn, _) = require_upload(
                    &format!("blk.{l}.indexer.k_norm.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.qsa_idx_k_norm = ikn.cast();
            } else {
                local_gdn += 1;
                lw.gdn_qkv_q6k = try_upload_planar_q6k(&format!("blk.{l}.attn_qkv.weight"))?;
                if lw.gdn_qkv_q6k.ql.is_null() {
                    let (pqkv, qqkv) =
                        require_upload(&format!("blk.{l}.attn_qkv.weight"), &mut raw_tensors, load_pins)?;
                    lw.gdn_qkv_w = pqkv;
                    lw.gdn_qkv_quant = qqkv;
                } else {
                    lw.gdn_qkv_quant = vegart_core::quant::GgmlType::Q6K as u32;
                }
                lw.gdn_gate_q6k = try_upload_planar_q6k(&format!("blk.{l}.attn_gate.weight"))?;
                if lw.gdn_gate_q6k.ql.is_null() {
                    let (pg, qg) = require_upload(
                        &format!("blk.{l}.attn_gate.weight"),
                        &mut raw_tensors,
                        load_pins,
                    )?;
                    lw.gdn_gate_w = pg;
                    lw.gdn_gate_quant = qg;
                } else {
                    lw.gdn_gate_quant = vegart_core::quant::GgmlType::Q6K as u32;
                }

                lw.gdn_out_soa = try_upload_soa_q8(&format!("blk.{l}.ssm_out.weight"))?;
                if lw.gdn_out_soa.qs.is_null() {
                    let (po, _) = require_upload(
                        &format!("blk.{l}.ssm_out.weight"),
                        &mut raw_tensors,
                        load_pins,
                    )?;
                    lw.gdn_out_w = po;
                }
                let (pa, _) = require_upload(
                    &format!("blk.{l}.ssm_alpha.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.gdn_alpha_bf16 = pa.cast();
                let (pb, _) = require_upload(
                    &format!("blk.{l}.ssm_beta.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.gdn_beta_bf16 = pb.cast();
                let (pc, _) = require_upload(
                    &format!("blk.{l}.ssm_conv1d.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.gdn_conv1d_w = pc.cast();
                let (pn, _) = require_upload(
                    &format!("blk.{l}.ssm_norm.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.gdn_ssm_norm = pn.cast();
                let (pdt, _) =
                    require_upload(&format!("blk.{l}.ssm_dt.bias"), &mut raw_tensors, load_pins)?;
                lw.gdn_dt_bias = pdt.cast();
                let (psa, _) =
                    require_upload(&format!("blk.{l}.ssm_a"), &mut raw_tensors, load_pins)?;
                lw.gdn_ssm_a = psa.cast();
            }

            // Optional Layer 1 Per-Layer Embedding (PLE) weights
            if has_ple_shard && gguf.tensors.contains_key(&format!("blk.{l}.ple_key.weight")) {
                let (pk, qk) =
                    require_upload(&format!("blk.{l}.ple_key.weight"), &mut raw_tensors, load_pins)?;
                let (pv, _) = require_upload(
                    &format!("blk.{l}.ple_value.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                let (pnk, _) = require_upload(
                    &format!("blk.{l}.ple_norm_key.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                let (pnq, _) = require_upload(
                    &format!("blk.{l}.ple_norm_query.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                let (pnc, _) = require_upload(
                    &format!("blk.{l}.ple_norm_conv.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                let (pc1, _) = require_upload(
                    &format!("blk.{l}.ple_conv1d.weight"),
                    &mut raw_tensors,
                    load_pins,
                )?;
                lw.ple_key_w = pk;
                lw.ple_key_quant = qk;
                lw.ple_val_bf16 = pv.cast();
                lw.ple_norm_key = pnk.cast();
                lw.ple_norm_query = pnq.cast();
                lw.ple_norm_conv = pnc.cast();
                lw.ple_conv1d_f16 = pc1.cast();
                lw.has_ple = 1;
            }

            // MoE Router + Shared Expert + 100%-HBM2-Resident 512 Routed Expert Blobs
            let (router_p, _) = require_upload(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                &mut raw_tensors,
                load_pins,
            )?;
            let (shg_inp_p, _) = require_upload(
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                &mut raw_tensors,
                load_pins,
            )?;
            let shg_name = format!("blk.{l}.ffn_gate_shexp.weight");
            let shexp_gate_q6k = try_upload_planar_q6k(&shg_name)?;
            let (shg_w, shg_q) = if shexp_gate_q6k.ql.is_null() {
                require_upload(&shg_name, &mut raw_tensors, load_pins)?
            } else {
                (std::ptr::null(), vegart_core::quant::GgmlType::Q6K as u32)
            };
            let shu_name = format!("blk.{l}.ffn_up_shexp.weight");
            let shexp_up_q6k = try_upload_planar_q6k(&shu_name)?;
            let (shu_w, shu_q) = if shexp_up_q6k.ql.is_null() {
                require_upload(&shu_name, &mut raw_tensors, load_pins)?
            } else {
                (std::ptr::null(), vegart_core::quant::GgmlType::Q6K as u32)
            };
            let shd_name = format!("blk.{l}.ffn_down_shexp.weight");
            let shexp_down_soa = try_upload_soa_q8(&shd_name)?;
            let (shd_w, shd_q) = if shexp_down_soa.qs.is_null() {
                require_upload(&shd_name, &mut raw_tensors, load_pins)?
            } else {
                (std::ptr::null(), vegart_core::quant::GgmlType::Q8_0 as u32)
            };

            let g_name = format!("blk.{l}.ffn_gate_exps.weight");
            let u_name = format!("blk.{l}.ffn_up_exps.weight");
            let d_name = format!("blk.{l}.ffn_down_exps.weight");
            let g_info = gguf
                .tensors
                .get(&g_name)
                .ok_or_else(|| VegaError::GgufParse(format!("missing '{g_name}'")))?;
            let u_info = gguf
                .tensors
                .get(&u_name)
                .ok_or_else(|| VegaError::GgufParse(format!("missing '{u_name}'")))?;
            let d_info = gguf
                .tensors
                .get(&d_name)
                .ok_or_else(|| VegaError::GgufParse(format!("missing '{d_name}'")))?;

            if g_info.ggml_type != u_info.ggml_type {
                return Err(VegaError::GgufParse(format!(
                    "layer {l}: ffn_gate_exps ({:?}) != ffn_up_exps ({:?})",
                    g_info.ggml_type, u_info.ggml_type
                )));
            }
            if g_info.dims.len() < 3 || d_info.dims.len() < 3 {
                return Err(VegaError::GgufParse(format!(
                    "layer {l}: expected 3D expert tensors, got {:?} / {:?}",
                    g_info.dims, d_info.dims
                )));
            }
            let n_embd_e = g_info.dims[0] as usize;
            let n_ff_e = g_info.dims[1] as usize;
            let n_exp = g_info.dims[2] as usize;
            let gu_row_bytes = g_info.ggml_type.tensor_bytes(n_embd_e as u64, 1)? as usize;
            let down_row_bytes = d_info.ggml_type.tensor_bytes(n_ff_e as u64, 1)? as usize;
            let gate_exp_bytes = n_ff_e * gu_row_bytes;
            let down_exp_bytes = n_embd_e * down_row_bytes;
            let up_off = align256(gate_exp_bytes);
            let down_off = align256(up_off + gate_exp_bytes);
            let blob_stride = align256(down_off + down_exp_bytes);

            let g_raw = gguf.tensor_bytes(gguf_bytes, &g_name)?;
            let u_raw = gguf.tensor_bytes(gguf_bytes, &u_name)?;
            let d_raw = gguf.tensor_bytes(gguf_bytes, &d_name)?;

            let map_base = gguf_bytes.as_ptr() as usize;
            let mut order = [
                (g_raw.as_ptr() as usize - map_base, 0u8),
                (u_raw.as_ptr() as usize - map_base, 1u8),
                (d_raw.as_ptr() as usize - map_base, 2u8),
            ];
            order.sort_unstable_by_key(|&(off, _)| off);
            for (off, which) in order {
                match which {
                    0 => {
                        exp_g_buf.resize(g_raw.len(), 0);
                        gguf_map.read_range_into(off, &mut exp_g_buf)?;
                    }
                    1 => {
                        exp_u_buf.resize(u_raw.len(), 0);
                        gguf_map.read_range_into(off, &mut exp_u_buf)?;
                    }
                    _ => {
                        exp_d_buf.resize(d_raw.len(), 0);
                        gguf_map.read_range_into(off, &mut exp_d_buf)?;
                    }
                }
            }

            let exp_base_ptr = upload_expert_slab_pinned(
                stage,
                &exp_g_buf,
                &exp_u_buf,
                &exp_d_buf,
                n_exp,
                gate_exp_bytes,
                down_exp_bytes,
                up_off,
                down_off,
                blob_stride,
                &compute_stream,
                load_pins,
                &load_events,
                &mut raw_tensors,
            )?;
            let host_ptrs: Vec<u64> = (0..n_exp)
                .map(|e| exp_base_ptr + (e * blob_stride) as u64)
                .collect();
            let mut d_exp_ptrs = DeviceBuf::<u64>::alloc_uninit(stage, n_exp)?;
            upload_slice_sync(&mut d_exp_ptrs, &host_ptrs, &compute_stream)?;
            let exp_ptrs_dev = d_exp_ptrs.as_device_ptr();
            expert_ptr_tables.push(d_exp_ptrs);

            if is_tap != 0 {
                local_tap += 1;
            }
            lw.moe = VegaLayerMoeWeights {
                gu_quant_type: g_info.ggml_type as u32,
                down_quant_type: d_info.ggml_type as u32,
                n_experts: n_exp as u32,
                top_k: u32::from(geom.top_k_experts),
                n_ff: n_ff_e as u32,
                gu_row_bytes: gu_row_bytes as u32,
                down_row_bytes: down_row_bytes as u32,
                reserved: 0,
                up_offset: up_off as u64,
                down_offset: down_off as u64,
                expert_ptrs: exp_ptrs_dev,
                router_bf16: router_p.cast(),
                shexp_gate_bf16: shg_inp_p.cast(),
                shexp_gate_w: shg_w,
                shexp_up_w: shu_w,
                shexp_down_w: shd_w,
                shexp_gate_quant_type: shg_q,
                shexp_up_quant_type: shu_q,
                shexp_down_quant_type: shd_q,
                reserved2: 0,
                shexp_down_soa,
                shexp_gate_q6k,
                shexp_up_q6k,
            };
            layers.push(lw);
        }

        let layers_host = layers.into_boxed_slice();
        let layers_ptr = layers_host.as_ptr();
        let n_stage_layers = layers_host.len() as u32;

        let mut scratch = DeviceBuf::<u8>::alloc_zeroed(stage, DEFAULT_SCRATCH_BYTES)?;
        let max_seqs = usize::from(max_slots).max(16);
        let max_pt_entries = max_seqs * 262_144 / 4;
        let hc_dim = usize::from(geom.hc_streams) * (geom.hidden_size as usize);

        let meta_layout = StepMetaLayout::new(max_seqs, max_batch_tokens, max_pt_entries);
        let step_bufs = StageStepBuffers {
            meta_layout,
            meta_slab: DeviceBuf::alloc_zeroed(stage, meta_layout.total_bytes)?,
            ple_staging: if stage == StageId::Stage0 && has_ple_shard {
                Some(DeviceBuf::alloc_zeroed(stage, max_batch_tokens * PLE_TOKEN_BYTES)?)
            } else {
                None
            },
            hidden_io: DeviceBuf::alloc_zeroed(stage, max_batch_tokens * hc_dim)?,
            tap_out: DeviceBuf::alloc_zeroed(stage, max_batch_tokens * 3 * (geom.hidden_size as usize))?,
            stage0_tap_in: if stage == StageId::Stage1 {
                Some(DeviceBuf::alloc_zeroed(
                    stage,
                    max_batch_tokens * 2 * (geom.hidden_size as usize),
                )?)
            } else {
                None
            },
            logits_out: if stage == StageId::Stage1 {
                // Packed output rows: allocate capacity for up to 64 logit rows per sweep
                // (never dense `[max_batch_tokens, vocab]`!).
                Some(DeviceBuf::alloc_zeroed(stage, GPU_SAMPLE_MAX_ROWS * (geom.vocab_size as usize))?)
            } else {
                None
            },
            gpu_sample: if stage == StageId::Stage1 {
                let mask_words = (geom.vocab_size as usize).div_ceil(32);
                Some(StageGpuSampleBuffers {
                    mask_words,
                    grammar_masks: DeviceBuf::alloc_zeroed(stage, GPU_SAMPLE_MAX_ROWS * mask_words)?,
                    in_slab: DeviceBuf::alloc_zeroed(stage, GPU_SAMPLE_IN_SLAB_BYTES)?,
                    out_slab: DeviceBuf::alloc_zeroed(stage, GPU_SAMPLE_OUT_SLAB_BYTES)?,
                    part_scratch: DeviceBuf::alloc_zeroed(stage, GPU_SAMPLE_PART_SCRATCH_BYTES)?,
                    h_grammar_masks: PinnedBuf::alloc_zeroed(GPU_SAMPLE_MAX_ROWS * mask_words)?,
                    h_in_slab: PinnedBuf::alloc_zeroed(GPU_SAMPLE_IN_SLAB_BYTES)?,
                    h_out_slab: PinnedBuf::alloc_zeroed(GPU_SAMPLE_OUT_SLAB_BYTES)?,
                    h_mbox: PinnedBuf::alloc_zeroed(1)?,
                    last_need_logprobs: false,
                    extras: GpuSampleExtras::new()?,
                })
            } else {
                None
            },
            vision_embd: None,
            tok_vision_row: if stage == StageId::Stage0 {
                Some(DeviceBuf::<i32>::alloc_zeroed(stage, max_batch_tokens.max(64))?)
            } else {
                None
            },
            tok_mrope_pos: DeviceBuf::<u32>::alloc_zeroed(stage, max_batch_tokens.max(64) * 3)?,
            tok_idx_mrope_pos: DeviceBuf::<u32>::alloc_zeroed(stage, max_batch_tokens.max(64) * 3)?,
        };

        let mut replay = StageReplayBuffers {
            gdn_backup: DeviceBuf::<u8>::alloc_zeroed(
                stage,
                usize::from(max_slots) * gdn_bytes_per_slot.max(256),
            )?,
            ple_hist_backup: if stage == StageId::Stage0 {
                Some(DeviceBuf::<u8>::alloc_zeroed(
                    stage,
                    usize::from(max_slots) * PLE_HIST_BYTES,
                )?)
            } else {
                None
            },
            qsa_tails_backup: DeviceBuf::<f32>::alloc_zeroed(
                stage,
                usize::from(max_slots) * usize::from(qsa_layers).max(1) * 3 * idx_dim,
            )?,
            qsa_dead_backup: DeviceBuf::<f32>::alloc_zeroed(
                stage,
                usize::from(max_slots) * usize::from(qsa_layers).max(1) * idx_dim,
            )?,
            tail_idx_backup: DeviceBuf::<f32>::alloc_zeroed(
                stage,
                usize::from(max_slots) * usize::from(qsa_layers).max(1) * idx_dim,
            )?,
            replay_gdn_qkv: DeviceBuf::<f32>::alloc_zeroed(
                stage,
                usize::from(gdn_layers).max(1) * REPLAY_MAX_TOKENS * GDN_CONV_CHANNELS,
            )?,
            replay_gdn_gate: DeviceBuf::<f32>::alloc_zeroed(
                stage,
                usize::from(gdn_layers).max(1) * REPLAY_MAX_TOKENS * GDN_HV,
            )?,
            replay_gdn_beta: DeviceBuf::<f32>::alloc_zeroed(
                stage,
                usize::from(gdn_layers).max(1) * REPLAY_MAX_TOKENS * GDN_HV,
            )?,
            replay_ple_norm: if stage == StageId::Stage0 {
                Some(DeviceBuf::<f32>::alloc_zeroed(
                    stage,
                    REPLAY_MAX_TOKENS * hc_dim,
                )?)
            } else {
                None
            },
            replay_qsa_idx_k: DeviceBuf::<f32>::alloc_zeroed(
                stage,
                usize::from(qsa_layers).max(1) * REPLAY_MAX_TOKENS * QSA_IDX_DIM,
            )?,
            rollback_pt: DeviceBuf::<u32>::alloc_zeroed(stage, max_pt_entries.max(4096))?,
        };

        let mut kv_pool = kv_pool;
        let mut gdn_slot_states = gdn_slot_states;
        let mut qsa_idx_tails = qsa_idx_tails;
        let mut qsa_idx_dead = qsa_idx_dead;
        let mut tap_slot_rings = tap_slot_rings;

        let ctx = VegaStageContext {
            abi_version: VEGART_WEIGHTS_ABI_VERSION,
            struct_size: std::mem::size_of::<VegaStageContext>() as u32,
            stage_id: stage.index() as u32,
            n_layers: n_stage_layers,
            n_embd: geom.hidden_size,
            vocab_size: geom.vocab_size,
            max_slots: u32::from(max_slots),
            max_batch_tokens: max_batch_tokens as u32,
            rms_eps,
            reserved: 0,
            layers: layers_ptr,
            kv_pool: VegaKvPoolDesc {
                pool_base: kv_pool.as_mut_device_ptr().cast(),
                num_blocks: l1_blocks,
                qsa_layers: u32::from(qsa_layers),
                k_row_bytes: kv_layout.k_row_bytes as u32,
                v_row_bytes: kv_layout.v_row_bytes as u32,
                idx_page_bytes: kv_layout.idx_page_bytes as u32,
                block_bytes: kv_block_bytes as u32,
            },
            gdn_slot_states: gdn_slot_states.as_mut_device_ptr().cast(),
            ple_slot_hist: ple_slot_hist
                .as_mut()
                .map_or(std::ptr::null_mut(), |b| b.as_mut_device_ptr().cast()),
            qsa_idx_tails: qsa_idx_tails.as_mut_device_ptr().cast(),
            qsa_idx_dead: qsa_idx_dead.as_mut_device_ptr().cast(),
            tap_slot_rings: tap_slot_rings.as_mut_device_ptr().cast(),
            tok_emb_w,
            tok_emb_quant,
            tok_emb_row_bytes,
            output_hc,
            lm_head_q6k,
            rope_cos_tab: rope_cos.as_device_ptr(),
            rope_sin_tab: rope_sin.as_device_ptr(),
            rope_max_pos: ROPE_MAX_POS as u32,
            rope_n_rot: ROPE_N_ROT as u32,
            scratch_base: scratch.as_mut_device_ptr().cast(),
            scratch_bytes: DEFAULT_SCRATCH_BYTES as u64,
            rocblas_handle: rocblas.raw(),
            replay_gdn_qkv: replay.replay_gdn_qkv.as_mut_device_ptr().cast(),
            replay_gdn_gate: replay.replay_gdn_gate.as_mut_device_ptr().cast(),
            replay_gdn_beta: replay.replay_gdn_beta.as_mut_device_ptr().cast(),
            replay_ple_norm: replay
                .replay_ple_norm
                .as_mut()
                .map_or(std::ptr::null_mut(), |b| b.as_mut_device_ptr().cast()),
            replay_qsa_idx_k: replay.replay_qsa_idx_k.as_mut_device_ptr().cast(),
            replay_max_tokens: REPLAY_MAX_TOKENS as u32,
            replay_reserved: 0,
        };

        let weights = StageOwnedBuffers {
            _raw_tensors: raw_tensors,
            _expert_ptr_tables: expert_ptr_tables,
            _planar_ql: planar_ql,
            _planar_qh: planar_qh,
            _planar_scales: planar_scales,
            _planar_d: planar_d,
            _soa_qs: soa_qs,
            _soa_d: soa_d,
            _rope_cos: rope_cos,
            _rope_sin: rope_sin,
            _layers_host: layers_host,
        };

        tracing::info!(
            stage = %stage,
            layers = n_stage_layers,
            gdn_layers,
            qsa_layers,
            "stage initialized on MI50"
        );

        let pinned_meta = PinnedStepMeta {
            meta_slab: [
                PinnedBuf::alloc_zeroed(step_bufs.meta_layout.total_bytes)?,
                PinnedBuf::alloc_zeroed(step_bufs.meta_layout.total_bytes)?,
            ],
            rollback_pt: PinnedBuf::alloc_zeroed(replay.rollback_pt.len())?,
        };

        tracing::info!(
            stage = ?stage,
            elapsed_ms = t_stage_load.elapsed().as_millis() as u64,
            "loaded stage weights onto GPU"
        );

        Ok(StageRuntime {
            stage,
            compute_stream,
            copy_d2h_stream,
            copy_h2d_stream,
            link_h2d_done,
            bank_h2d_done,
            bank_h2d_pending: [false, false],
            bank_d2h_done,
            rollback_pt_done,
            rollback_pt_pending: false,
            _rocblas: rocblas,
            kv_pool,
            gdn_slot_states,
            ple_slot_hist,
            qsa_idx_tails,
            qsa_idx_dead,
            tap_slot_rings,
            replay,
            _scratch: scratch,
            step_bufs,
            pinned_meta,
            _weights: weights,
            ctx,
            gdn_bytes_per_slot,
            tap_bytes_per_slot,
            kv_block_bytes,
            qsa_layers: usize::from(qsa_layers),
        })
    }

    fn validate_writable_blocks_disjoint(
        &self,
        decode_slices: &[DecodeSeqInput],
        prefill_slices: &[SeqExecutionSlice],
    ) -> Result<()> {
        let mut seen_slots = HashSet::new();
        let mut writable_blocks = BTreeMap::<u32, SlotId>::new();

        for d in decode_slices {
            if d.slot_id.as_u16() >= self.max_slots {
                return Err(VegaError::InvalidLayout(format!(
                    "slot {} >= max_slots {}",
                    d.slot_id, self.max_slots
                )));
            }
            if !seen_slots.insert(d.slot_id) {
                return Err(VegaError::InvalidLayout(format!(
                    "duplicate slot {} in batch",
                    d.slot_id
                )));
            }
            for offset in 0..d.tokens.len() {
                let page_idx = (d.start_pos + offset) / 4;
                let page = *d.page_table.get(page_idx).ok_or_else(|| {
                    VegaError::InvalidLayout(format!(
                        "page_table too short for pos {} on slot {}",
                        d.start_pos + offset,
                        d.slot_id
                    ))
                })?;
                let blk = page.as_u32() >> 4;
                if blk >= self.l1_block_capacity {
                    return Err(VegaError::InvalidLayout(format!(
                        "block {blk} >= l1_block_capacity {}",
                        self.l1_block_capacity
                    )));
                }
                if let Some(&other) = writable_blocks.get(&blk) {
                    if other != d.slot_id {
                        return Err(VegaError::InvalidLayout(format!(
                            "writable physical block {blk} shared between slots {other} and {}",
                            d.slot_id
                        )));
                    }
                } else {
                    writable_blocks.insert(blk, d.slot_id);
                }
            }
        }

        for p in prefill_slices {
            if p.slot_id.as_u16() >= self.max_slots {
                return Err(VegaError::InvalidLayout(format!(
                    "slot {} >= max_slots {}",
                    p.slot_id, self.max_slots
                )));
            }
            if !seen_slots.insert(p.slot_id) {
                return Err(VegaError::InvalidLayout(format!(
                    "duplicate slot {} in batch",
                    p.slot_id
                )));
            }
            for offset in 0..p.tokens.len() {
                let page_idx = (p.start_pos + offset) / 4;
                let page = *p.page_table.get(page_idx).ok_or_else(|| {
                    VegaError::InvalidLayout(format!(
                        "page_table too short for pos {} on slot {}",
                        p.start_pos + offset,
                        p.slot_id
                    ))
                })?;
                let blk = page.as_u32() >> 4;
                if blk >= self.l1_block_capacity {
                    return Err(VegaError::InvalidLayout(format!(
                        "block {blk} >= l1_block_capacity {}",
                        self.l1_block_capacity
                    )));
                }
                if let Some(&other) = writable_blocks.get(&blk) {
                    if other != p.slot_id {
                        return Err(VegaError::InvalidLayout(format!(
                            "writable physical block {blk} shared between slots {other} and {}",
                            p.slot_id
                        )));
                    }
                } else {
                    writable_blocks.insert(blk, p.slot_id);
                }
            }
        }
        Ok(())
    }

    /// Reject an unusable checkpoint park target: it must name one of the slice's checkpoint
    /// lengths and an in-bounds idle slot (not the slice's own, not the in-flight lane's, not in
    /// any in-flight decode batch).
    fn validate_park_target(&self, st: &HipState, p: &SeqExecutionSlice) -> Result<()> {
        let Some(t) = p.park_checkpoint else {
            return Ok(());
        };
        let in_flight = |slot: SlotId| {
            st.prefill_lane.as_ref().is_some_and(|l| l.slot() == slot)
                || st
                    .bank_stage0_in_flight
                    .iter()
                    .flatten()
                    .any(|b| b.inputs.iter().any(|d| d.slot_id == slot))
                || st
                    .bank_stage1_in_flight
                    .iter()
                    .flatten()
                    .any(|b| b.inputs.iter().any(|d| d.slot_id == slot))
        };
        if t.slot == p.slot_id
            || t.slot.as_u16() >= self.max_slots
            || !p.checkpoint_lengths.contains(&t.prefix_len)
            || in_flight(t.slot)
        {
            return Err(VegaError::InvalidLayout(format!(
                "invalid checkpoint park target {t:?} for {} on slot {}",
                p.seq_id, p.slot_id
            )));
        }
        Ok(())
    }

    fn run_unified_step(
        &self,
        batch_kind: u32,
        decode_slices: &[DecodeSeqInput],
        prefill_slices: &[SeqExecutionSlice],
    ) -> Result<(Vec<DecodeSeqOutput>, Vec<PrefillStepOutput>)> {
        self.validate_writable_blocks_disjoint(decode_slices, prefill_slices)?;
        // Park targets of one batch are distinct idle slots none of the batch writes.
        let mut park_slots: Vec<SlotId> = Vec::new();
        for t in prefill_slices.iter().filter_map(|p| p.park_checkpoint) {
            let used = park_slots.contains(&t.slot)
                || prefill_slices.iter().any(|p| p.slot_id == t.slot)
                || decode_slices.iter().any(|d| d.slot_id == t.slot);
            if used {
                return Err(VegaError::InvalidLayout(format!(
                    "checkpoint park slot {} is written by this batch",
                    t.slot
                )));
            }
            park_slots.push(t.slot);
        }

        if decode_slices.is_empty() && prefill_slices.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        // Validate every requested checkpoint offset falls within `(start_pos + 1)..=(start_pos + len)`.
        let mut has_interior_checkpoint = false;
        for p in prefill_slices {
            let end_pos = p.start_pos + p.tokens.len();
            for &ck in &p.checkpoint_lengths {
                if p.tokens.is_empty() || ck <= p.start_pos || ck > end_pos {
                    return Err(VegaError::InvalidLayout(format!(
                        "prefill checkpoint_len={ck} out of range ({}..={end_pos}) for seq {}",
                        p.start_pos + 1,
                        p.seq_id
                    )));
                }
                if ck < end_pos {
                    has_interior_checkpoint = true;
                }
            }
        }

        if batch_kind == VEGA_BATCH_PREFILL
            && decode_slices.is_empty()
            && prefill_slices.len() == 1
            && prefill_slices[0].tokens.len() >= PIPELINED_PREFILL_MIN_TOKENS
        {
            return self.run_pipelined_prefill_slice(&prefill_slices[0]);
        }

        if !has_interior_checkpoint {
            return self.run_unified_step_chunk(batch_kind, decode_slices, prefill_slices);
        }

        // Split prefill slices chronologically at exact interior checkpoint boundaries so every
        // GDN / PLE / QSA-tail / tap snapshot is captured when the GPU slot is AT `pos == prefix_len`!
        let mut per_seq_segments: Vec<Vec<SeqExecutionSlice>> =
            Vec::with_capacity(prefill_slices.len());
        let mut max_rounds = 0usize;
        for p in prefill_slices {
            let end_pos = p.start_pos + p.tokens.len();
            let mut cuts = BTreeSet::new();
            for &ck in &p.checkpoint_lengths {
                cuts.insert(ck);
            }
            if !p.tokens.is_empty() {
                cuts.insert(end_pos);
            }
            let ck_set: BTreeSet<usize> = p.checkpoint_lengths.iter().copied().collect();
            let mut segs = Vec::with_capacity(cuts.len());
            let mut cur_pos = p.start_pos;
            for cut in cuts {
                let rel_lo = cur_pos - p.start_pos;
                let rel_hi = cut - p.start_pos;
                let is_last = cut == end_pos;
                let seg_cks = if ck_set.contains(&cut) {
                    vec![cut]
                } else {
                    Vec::new()
                };
                segs.push(SeqExecutionSlice {
                    seq_id: p.seq_id,
                    slot_id: p.slot_id,
                    tokens: p.tokens[rel_lo..rel_hi].to_vec(),
                    start_pos: cur_pos,
                    page_table: p.page_table.clone(),
                    checkpoint_lengths: seg_cks,
                    compute_final_logits: is_last && p.compute_final_logits,
                    image_spans: p.image_spans.clone(),
                    image_embeds: p.image_embeds.clone(),
                    park_checkpoint: p.park_checkpoint.filter(|t| t.prefix_len == cut),
                });
                cur_pos = cut;
            }
            max_rounds = max_rounds.max(segs.len());
            per_seq_segments.push(segs);
        }

        let mut decode_outputs = Vec::new();
        let mut final_logits_by_seq: Vec<Option<Vec<f32>>> = vec![None; prefill_slices.len()];
        let mut captured_by_seq: Vec<BTreeMap<usize, PrefillCheckpointCapture>> =
            vec![BTreeMap::new(); prefill_slices.len()];

        for round in 0..max_rounds.max(usize::from(!decode_slices.is_empty())) {
            let mut round_indices = Vec::new();
            let mut round_prefill = Vec::new();
            for (idx, segs) in per_seq_segments.iter().enumerate() {
                if let Some(seg) = segs.get(round) {
                    round_indices.push(idx);
                    round_prefill.push(seg.clone());
                }
            }
            let round_decode: &[DecodeSeqInput] = if round == 0 { decode_slices } else { &[] };
            let round_kind = if !round_decode.is_empty() && !round_prefill.is_empty() {
                VEGA_BATCH_MIXED
            } else if !round_decode.is_empty() {
                VEGA_BATCH_DECODE
            } else {
                VEGA_BATCH_PREFILL
            };
            let (dec_out, pf_out) =
                self.run_unified_step_chunk(round_kind, round_decode, &round_prefill)?;
            if round == 0 {
                decode_outputs = dec_out;
            }
            for (orig_idx, out) in round_indices.into_iter().zip(pf_out) {
                if out.final_logits.is_some() {
                    final_logits_by_seq[orig_idx] = out.final_logits;
                }
                for ck in out.checkpoints {
                    captured_by_seq[orig_idx].insert(ck.prefix_len, ck);
                }
            }
        }

        let mut prefill_outputs = Vec::with_capacity(prefill_slices.len());
        for (idx, p) in prefill_slices.iter().enumerate() {
            let mut checkpoints = Vec::with_capacity(p.checkpoint_lengths.len());
            for &prefix_len in &p.checkpoint_lengths {
                let ck = captured_by_seq[idx].get(&prefix_len).cloned().ok_or_else(|| {
                    VegaError::Internal(format!(
                        "missing captured checkpoint prefix_len={prefix_len} for seq {}",
                        p.seq_id
                    ))
                })?;
                checkpoints.push(ck);
            }
            prefill_outputs.push(PrefillStepOutput {
                seq_id: p.seq_id,
                final_logits: final_logits_by_seq[idx].take(),
                checkpoints,
            });
        }
        Ok((decode_outputs, prefill_outputs))
    }

    fn run_unified_step_chunk(
        &self,
        batch_kind: u32,
        decode_slices: &[DecodeSeqInput],
        prefill_slices: &[SeqExecutionSlice],
    ) -> Result<(Vec<DecodeSeqOutput>, Vec<PrefillStepOutput>)> {
        self.run_unified_step_chunk_with(batch_kind, decode_slices, prefill_slices, None)
    }

    /// One unified sweep. `coalesce_class` (M16, from `run_coalesced_prefill`): the slices are
    /// solo micro-chunks of their members that share the kernel-path class of a solo sweep of
    /// that many tokens; with more than one slice the sweep runs every batch-size dependent kernel
    /// choice for it and every rocBLAS GEMM once per slice. It also keeps a single long chunk off
    /// the pipelined re-chunking path.
    fn run_unified_step_chunk_with(
        &self,
        batch_kind: u32,
        decode_slices: &[DecodeSeqInput],
        prefill_slices: &[SeqExecutionSlice],
        coalesce_class: Option<u32>,
    ) -> Result<(Vec<DecodeSeqOutput>, Vec<PrefillStepOutput>)> {
        // True PP=2 dual-MI50 pipelined prefill for single-sequence slices (`>= 128` tokens):
        // overlaps Stage 0 (GPU 0) on micro-chunk `k` with Stage 1 (GPU 1) on micro-chunk `k-1`!
        // Short suffixes (`< 128` tokens, e.g. cached prefix restore or short TTFT) stay single-chunk
        // so they pay 2x instead of 3x fixed weight-sweep latency.
        if coalesce_class.is_none()
            && batch_kind == VEGA_BATCH_PREFILL
            && decode_slices.is_empty()
            && prefill_slices.len() == 1
            && prefill_slices[0].tokens.len() >= PIPELINED_PREFILL_MIN_TOKENS
        {
            return self.run_pipelined_prefill_slice(&prefill_slices[0]);
        }

        let num_decode = decode_slices.len();
        let num_seqs = num_decode + prefill_slices.len();
        if num_seqs == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut seq_offsets = Vec::with_capacity(num_seqs + 1);
        let mut seq_pos = Vec::with_capacity(num_seqs);
        let mut slot_ids = Vec::with_capacity(num_seqs);
        let mut compute_final_logits = Vec::with_capacity(num_seqs);
        let mut output_row_indices = Vec::new();
        let mut page_table = Vec::new();
        let mut pt_offsets = Vec::with_capacity(num_seqs + 1);
        let mut token_ids = Vec::new();

        seq_offsets.push(0u32);
        pt_offsets.push(0u32);

        for d in decode_slices {
            let base = token_ids.len() as u32;
            for (i, &t) in d.tokens.iter().enumerate() {
                token_ids.push(t.as_u32());
                output_row_indices.push(base + i as u32);
            }
            seq_offsets.push(token_ids.len() as u32);
            seq_pos.push(d.start_pos as u32);
            slot_ids.push(d.slot_id.as_u16());
            compute_final_logits.push(1u8);
            page_table.extend(d.page_table.iter().map(|p| p.as_u32()));
            pt_offsets.push(page_table.len() as u32);
        }

        for p in prefill_slices {
            for &t in &p.tokens {
                token_ids.push(t.as_u32());
            }
            if p.compute_final_logits && !p.tokens.is_empty() {
                output_row_indices.push((token_ids.len() - 1) as u32);
            }
            seq_offsets.push(token_ids.len() as u32);
            seq_pos.push(p.start_pos as u32);
            slot_ids.push(p.slot_id.as_u16());
            compute_final_logits.push(u8::from(p.compute_final_logits));
            page_table.extend(p.page_table.iter().map(|pg| pg.as_u32()));
            pt_offsets.push(page_table.len() as u32);
        }

        let total_tokens = token_ids.len();
        if total_tokens > self.max_batch_tokens {
            return Err(VegaError::CapacityExhausted(format!(
                "batch total_tokens={total_tokens} exceeds max_batch_tokens={}",
                self.max_batch_tokens
            )));
        }

        let mut st_guard = self.state.lock().map_err(|_| {
            VegaError::Internal("HipStageBackend mutex poisoned".into())
        })?;
        let st = &mut *st_guard;
        for p in prefill_slices {
            self.validate_park_target(st, p)?;
        }
        Self::flush_pending_stage0_rollbacks(st, true)?;
        Self::flush_pending_stage1_rollbacks(st, true)?;
        // Drain any prior async Stage 1 DFlash2 context update before `copy_h2d_stream` writes `stage0_tap_in`.
        st.stage1.compute_stream.sync()?;

        let prof = profile_enabled();
        let t_step0 = if prof { Some(Instant::now()) } else { None };

        // Gather Layer 1 PLE raw IQ4_NL rows for every token in the batch into pinned host RAM
        // (advancing a shadow copy of `slot_prev_tokens` that commits only after both stages succeed!).
        let mut next_prev_tokens = st.slot_prev_tokens.clone();
        let has_ple_staged = if let Some(ref ple_reader) = st.ple_reader {
            st.ple_offsets_scratch.clear();
            for d in decode_slices {
                let s_idx = usize::from(d.slot_id.as_u16());
                let mut prev = if d.start_pos == 0 { [-1, -1] } else { next_prev_tokens[s_idx] };
                for &t in &d.tokens {
                    ple_reader.push_token_offsets(t.as_u32(), prev, &mut st.ple_offsets_scratch)?;
                    prev = [prev[1], t.as_u32() as i32];
                }
                next_prev_tokens[s_idx] = prev;
            }
            for p in prefill_slices {
                let s_idx = usize::from(p.slot_id.as_u16());
                let mut prev = if p.start_pos == 0 { [-1, -1] } else { next_prev_tokens[s_idx] };
                for &t in &p.tokens {
                    ple_reader.push_token_offsets(t.as_u32(), prev, &mut st.ple_offsets_scratch)?;
                    prev = [prev[1], t.as_u32() as i32];
                }
                next_prev_tokens[s_idx] = prev;
            }
            let ple_bytes = total_tokens * PLE_TOKEN_BYTES;
            ple_reader.gather_batch_into(
                &st.ple_offsets_scratch,
                &mut st.ple_pinned[0].as_mut_slice()[..ple_bytes],
            )?;
            if let Some(ref mut ple_dev) = st.stage0.step_bufs.ple_staging {
                upload_slice_async(
                    ple_dev,
                    &st.ple_pinned[0].as_slice()[..ple_bytes],
                    &st.stage0.compute_stream,
                )?;
                true
            } else {
                false
            }
        } else {
            false
        };
        let t_ple = if prof { Some(Instant::now()) } else { None };

        // Clear stale pending verify markers for every slot participating in this step, and
        // capture GPU-resident pre-step backups for any speculative verify slice (`tokens.len() > 1`).
        let decode_tokens_total: usize = decode_slices.iter().map(|d| d.tokens.len()).sum();
        let any_multi_decode = decode_slices.iter().any(|d| d.tokens.len() > 1);
        if any_multi_decode && decode_tokens_total > REPLAY_MAX_TOKENS {
            return Err(VegaError::CapacityExhausted(format!(
                "speculative decode_tokens_total={decode_tokens_total} exceeds REPLAY_MAX_TOKENS={REPLAY_MAX_TOKENS}"
            )));
        }
        for p in prefill_slices {
            st.pending_verify[usize::from(p.slot_id.as_u16())] = None;
        }
        let mut staged_verify: Vec<(usize, PendingVerifySlot)> = Vec::new();
        {
            let mut dec_tok_off = 0u32;
            for d in decode_slices {
                let s_idx = usize::from(d.slot_id.as_u16());
                st.pending_verify[s_idx] = None;
                if d.tokens.len() > 1 {
                    let start_page_idx = d.start_pos / 4;
                    let hw_page = d
                        .page_table
                        .get(start_page_idx)
                        .copied()
                        .ok_or_else(|| {
                            VegaError::InvalidLayout(format!(
                                "verify slice start_pos={} page index {} out of page_table len {}",
                                d.start_pos,
                                start_page_idx,
                                d.page_table.len()
                            ))
                        })?
                        .as_u32();
                    Self::save_or_restore_slot_backup(st, d.slot_id, hw_page, false)?;
                    staged_verify.push((
                        s_idx,
                        PendingVerifySlot {
                            tok_lo: dec_tok_off,
                            replay_tok_lo: dec_tok_off,
                            total_batch_tokens: total_tokens as u32,
                            tokens: d.tokens.clone(),
                            start_pos: d.start_pos,
                            page_table: d.page_table.iter().map(|p| p.as_u32()).collect(),
                            pre_prev_tokens: st.slot_prev_tokens[s_idx],
                            backup_idx_page: hw_page,
                            mrope_delta: d.mrope_delta,
                            stage0_rolled_back: false,
                        },
                    ));
                }
                dec_tok_off += d.tokens.len() as u32;
            }
        }

        // Multimodal vision embedding overlay + Interleaved M-RoPE upload (0 overhead on text-only!).
        let has_multimodal_pf = prefill_slices
            .iter()
            .any(|p| !p.image_spans.is_empty() || !p.image_embeds.is_empty());
        let has_mrope_dec = decode_slices.iter().any(|d| d.mrope_delta > 0);
        let use_mrope = has_multimodal_pf || has_mrope_dec;
        let mut has_vision_overlay = false;
        if use_mrope {
            let n_embd = st.stage0.ctx.n_embd as usize;
            let mut mrope_host = Vec::with_capacity(total_tokens * 3);
            let mut idx_mrope_host = Vec::with_capacity(total_tokens * 3);
            let mut vision_embd_host: Vec<f32> = Vec::new();
            let mut tok_vision_row_host = vec![-1i32; total_tokens];
            let mut tok_cursor = 0usize;

            for d in decode_slices {
                for i in 0..d.tokens.len() {
                    let pos = d.start_pos + i;
                    let r = pos.saturating_sub(d.mrope_delta as usize) as u32;
                    mrope_host.extend_from_slice(&[r, r, r]);
                    let ib = if pos == 0 { 0 } else { pos & !3 };
                    let ir = ib.saturating_sub(d.mrope_delta as usize) as u32;
                    idx_mrope_host.extend_from_slice(&[ir, ir, ir]);
                    tok_cursor += 1;
                }
            }
            for p in prefill_slices {
                let mut next_vrow = (vision_embd_host.len() / n_embd) as i32;
                let mut span_base_rows: Vec<(usize, usize, i32)> = Vec::new();
                let slice_end = p.start_pos + p.tokens.len();
                for sp in &p.image_embeds {
                    let sp_start = sp.meta.token_offset;
                    let sp_end = sp_start + sp.meta.token_len();
                    let ov_lo = sp_start.max(p.start_pos);
                    let ov_hi = sp_end.min(slice_end);
                    if ov_lo < ov_hi {
                        let base_row = next_vrow;
                        for pos in ov_lo..ov_hi {
                            let row = pos - sp_start;
                            let lo = row * n_embd;
                            if lo + n_embd <= sp.embeddings.len() {
                                vision_embd_host.extend_from_slice(&sp.embeddings[lo..lo + n_embd]);
                            } else {
                                vision_embd_host.resize(vision_embd_host.len() + n_embd, 0.0);
                            }
                            next_vrow += 1;
                        }
                        span_base_rows.push((ov_lo, ov_hi, base_row));
                    }
                }
                for i in 0..p.tokens.len() {
                    let pos = p.start_pos + i;
                    let rp = mrope_pos_at(pos, &p.image_spans);
                    mrope_host.extend_from_slice(&rp);
                    let ib = if pos == 0 { 0 } else { pos & !3 };
                    let irp = mrope_pos_at(ib, &p.image_spans);
                    idx_mrope_host.extend_from_slice(&irp);
                    for &(ov_lo, ov_hi, base_row) in &span_base_rows {
                        if pos >= ov_lo && pos < ov_hi {
                            tok_vision_row_host[tok_cursor] = base_row + (pos - ov_lo) as i32;
                            break;
                        }
                    }
                    tok_cursor += 1;
                }
            }

            if !vision_embd_host.is_empty() {
                has_vision_overlay = true;
                let need = vision_embd_host.len();
                let grow = st
                    .stage0
                    .step_bufs
                    .vision_embd
                    .as_ref()
                    .is_none_or(|b| b.len() < need);
                if grow {
                    st.stage0.step_bufs.vision_embd =
                        Some(DeviceBuf::<f32>::alloc_uninit(StageId::Stage0, need)?);
                }
                if let Some(ref mut vb) = st.stage0.step_bufs.vision_embd {
                    upload_slice_sync(vb, &vision_embd_host, &st.stage0.compute_stream)?;
                }
                if let Some(ref mut tr) = st.stage0.step_bufs.tok_vision_row {
                    upload_slice_sync(tr, &tok_vision_row_host, &st.stage0.compute_stream)?;
                }
            }
            upload_slice_sync(
                &mut st.stage0.step_bufs.tok_mrope_pos,
                &mrope_host,
                &st.stage0.compute_stream,
            )?;
            upload_slice_sync(
                &mut st.stage0.step_bufs.tok_idx_mrope_pos,
                &idx_mrope_host,
                &st.stage0.compute_stream,
            )?;
            upload_slice_sync(
                &mut st.stage1.step_bufs.tok_mrope_pos,
                &mrope_host,
                &st.stage1.compute_stream,
            )?;
            upload_slice_sync(
                &mut st.stage1.step_bufs.tok_idx_mrope_pos,
                &idx_mrope_host,
                &st.stage1.compute_stream,
            )?;
        }

        // Upload Stage 0 step metadata asynchronously via pinned host mirrors right before Stage 0 launch.
        upload_step_meta_pinned(
            &mut st.stage0,
            &seq_offsets,
            &seq_pos,
            &slot_ids,
            &compute_final_logits,
            &output_row_indices,
            &page_table,
            &pt_offsets,
            &token_ids,
        )?;
        // Mark completion of all host-pinned H2D reads (`ple_pinned[0]` + `pinned_meta[0]`) BEFORE GPU 0 compute.
        st.stage0.link_h2d_done.record(&st.stage0.compute_stream)?;

        let num_output_rows = output_row_indices.len() as u32;
        let flags = VEGA_STEP_FLAG_CAUSAL_IDX_POOLED
            | if any_multi_decode { VEGA_STEP_FLAG_RECORD_REPLAY } else { 0 }
            | if self.batch_invariant { VEGA_STEP_FLAG_BATCH_INVARIANT } else { 0 };
        // M16 coalesced sweep: one row segment per member chunk, decisions for the shared class.
        let row_segments: Vec<u32> = match coalesce_class {
            Some(c) if c > 0 && batch_kind == VEGA_BATCH_PREFILL && num_decode == 0 && prefill_slices.len() > 1 => {
                prefill_slices.iter().map(|p| p.tokens.len() as u32).collect()
            }
            _ => Vec::new(),
        };
        let class_tokens = if row_segments.is_empty() {
            0
        } else {
            coalesce_class.unwrap_or(0)
        };

        let build_params = |rt: &mut StageRuntime, stage_id: u32| -> VegaStageStepParams {
            let (logits_ptr, logits_cap) = match rt.step_bufs.logits_out.as_mut() {
                Some(buf) => (buf.as_mut_device_ptr(), buf.len() as u64),
                None => (std::ptr::null_mut(), 0u64),
            };
            let ple_ptr = if stage_id == 0 && has_ple_staged {
                rt.step_bufs
                    .ple_staging
                    .as_ref()
                    .map_or(std::ptr::null(), |b| b.as_device_ptr().cast())
            } else {
                std::ptr::null()
            };
            let (vis_emb_ptr, vis_row_ptr) = if stage_id == 0 && has_vision_overlay {
                (
                    rt.step_bufs
                        .vision_embd
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_device_ptr()),
                    rt.step_bufs
                        .tok_vision_row
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_device_ptr()),
                )
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            let (mrope_ptr, idx_mrope_ptr) = if use_mrope {
                (
                    rt.step_bufs.tok_mrope_pos.as_device_ptr(),
                    rt.step_bufs.tok_idx_mrope_pos.as_device_ptr(),
                )
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            VegaStageStepParams {
                abi_version: VEGART_FFI_ABI_VERSION,
                struct_size: std::mem::size_of::<VegaStageStepParams>() as u32,
                stage_id,
                batch_kind,
                param_block_idx: 0,
                flags,
                num_decode_seqs: num_decode as u32,
                total_tokens: total_tokens as u32,
                num_seqs: num_seqs as u32,
                num_output_rows: if stage_id == 1 { num_output_rows } else { 0 },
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
                vision_embd: vis_emb_ptr,
                tok_vision_row: vis_row_ptr,
                tok_mrope_pos: mrope_ptr,
                tok_idx_mrope_pos: idx_mrope_ptr,
                class_tokens,
                num_row_segments: row_segments.len() as u32,
                row_segment_lens: if row_segments.is_empty() {
                    std::ptr::null()
                } else {
                    row_segments.as_ptr()
                },
            }
        };

        // 1. Launch Stage 0 (monolithic graph replay for pure decode when enabled)
        let rc_d0 = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
        check_status("vegart_set_device(0)", rc_d0)?;
        let params0 = build_params(&mut st.stage0, 0);
        let ctx0_ptr: *const c_void = (&st.stage0.ctx as *const VegaStageContext).cast();
        let has_any_ck = prefill_slices.iter().any(|p| !p.checkpoint_lengths.is_empty());
        let use_graph =
            self.enable_hip_graphs && batch_kind == VEGA_BATCH_DECODE && !has_any_ck && !use_mrope;
        let graph_shape_key = ((num_seqs as u32) << 16) | (total_tokens as u32);
        let graph_replay_tag = u8::from(any_multi_decode);
        if use_graph && !stage_profile_bypass_graph(StageId::Stage0, total_tokens) {
            let key0 = GraphKey::new(StageId::Stage0, graph_shape_key, false, graph_replay_tag);
            let s0_stream = &st.stage0.compute_stream;
            st.graph_cache.replay_or_capture(key0, s0_stream, |stream| {
                // SAFETY: Valid Stage 0 context and fixed device parameter buffers.
                let rc = unsafe { vegart_stage0_forward(ctx0_ptr, &params0, stream.raw()) };
                check_status("vegart_stage0_forward", rc)
            })?;
        } else {
            // SAFETY: Valid Stage 0 context and device parameter buffers.
            let rc = unsafe { vegart_stage0_forward(ctx0_ptr, &params0, st.stage0.compute_stream.raw()) };
            check_status("vegart_stage0_forward", rc)?;
        }
        // 2. StageLink bounce: Stage 0 hidden_io (+ Stage 0 DFlash2 taps {5,15} when active)
        //    + 4-byte Stage 0 sticky error mailbox -> pre-allocated pinned host RAM -> Stage 1.
        //    For small batches (`<= 64` tokens, decode AND prefill restore/short TTFT!), queue
        //    Stage 0 D2H directly on `stage0.compute_stream` and (when Stage 1 won't capture a
        //    new HIP graph) chain Stage 1 H2D + compute + DFlash2 ctx update via cross-device
        //    `hipStreamWaitEvent` with ZERO host sync between GPU 0 and GPU 1!
        let single_stream_d2h = total_tokens <= 64;
        if !single_stream_d2h {
            st.stage0.compute_stream.sync()?;
        }
        let t_s0 = if prof && !single_stream_d2h { Some(Instant::now()) } else { None };

        let hc_elems = total_tokens * 4 * (st.stage0.ctx.n_embd as usize);
        let hidden_bytes = hc_elems * std::mem::size_of::<f32>();
        let send_taps = st.dflash2.is_some();
        let tap0_bytes = if send_taps {
            total_tokens * 2 * (st.stage0.ctx.n_embd as usize) * std::mem::size_of::<f32>()
        } else {
            0
        };
        let mbox0_off = hidden_bytes + tap0_bytes;
        let can_fuse_mbox0 = mbox0_off + 4 <= st.pinned_bounce.len();
        let s1_key = GraphKey::new(StageId::Stage1, graph_shape_key, false, graph_replay_tag);
        let s1_use_graph = use_graph && !stage_profile_bypass_graph(StageId::Stage1, total_tokens);
        let will_capture_s1 = s1_use_graph && !st.graph_cache.contains(s1_key);
        let async_s0_to_s1 = single_stream_d2h && can_fuse_mbox0 && !will_capture_s1;
        let d2h_stream = if single_stream_d2h {
            &st.stage0.compute_stream
        } else {
            &st.stage0.copy_d2h_stream
        };
        // SAFETY: Select GPU 0 and DMA `hidden_bytes` (+ optional Stage 0 taps + 4B mailbox) into pinned bounce.
        let rc_d0c = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
        check_status("vegart_set_device(stage_link_d2h)", rc_d0c)?;
        let rc = unsafe {
            vegart_memcpy_async(
                st.pinned_bounce.as_mut_ptr().cast(),
                st.stage0.step_bufs.hidden_io.as_device_ptr().cast(),
                hidden_bytes,
                VEGA_MEMCPY_D2H,
                d2h_stream.raw(),
            )
        };
        check_status("stage_link_d2h", rc)?;
        if send_taps && tap0_bytes > 0 {
            let rc_t = unsafe {
                vegart_memcpy_async(
                    st.pinned_bounce.as_mut_ptr().add(hidden_bytes).cast(),
                    st.stage0.step_bufs.tap_out.as_device_ptr().cast(),
                    tap0_bytes,
                    VEGA_MEMCPY_D2H,
                    d2h_stream.raw(),
                )
            };
            check_status("stage_link_taps_d2h", rc_t)?;
        }
        if can_fuse_mbox0 {
            let rc_m = unsafe {
                vegart_memcpy_async(
                    st.pinned_bounce.as_mut_ptr().add(mbox0_off).cast(),
                    st.stage0.step_bufs.error_mailbox_ptr().cast(),
                    4,
                    VEGA_MEMCPY_D2H,
                    d2h_stream.raw(),
                )
            };
            check_status("stage0_device_mailbox_d2h", rc_m)?;
        }
        if async_s0_to_s1 {
            st.stage0.bank_d2h_done[0].record(d2h_stream)?;
        } else {
            d2h_stream.sync()?;
            let mbox0_val = if can_fuse_mbox0 {
                let s = &st.pinned_bounce.as_slice()[mbox0_off..mbox0_off + 4];
                u32::from_le_bytes([s[0], s[1], s[2], s[3]])
            } else {
                download_error_mailbox_sync(&st.stage0)?
            };
            check_status("stage0_device_mailbox", mbox0_val as i32)?;
        }
        let t_s0 = t_s0.or_else(|| if prof { Some(Instant::now()) } else { None });
        tracing::debug!(total_tokens, num_seqs, "stage0 forward complete");

        // 3. Upload Stage 1 step metadata FIRST (runs on GPU 1 while GPU 0 runs Stage 0!),
        //    then cross-device wait on `stage0.link_d2h_done` (when async) + Stage 1 H2D + Stage 1 compute!
        upload_step_meta_pinned(
            &mut st.stage1,
            &seq_offsets,
            &seq_pos,
            &slot_ids,
            &compute_final_logits,
            &output_row_indices,
            &page_table,
            &pt_offsets,
            &token_ids,
        )?;
        {
            let rc_d1c = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
            check_status("vegart_set_device(stage_link_h2d)", rc_d1c)?;
            if async_s0_to_s1 {
                st.stage1.compute_stream.wait_event(&st.stage0.bank_d2h_done[0])?;
            }
            let bounce_ptr = st.pinned_bounce.as_ptr();
            let rc = unsafe {
                vegart_memcpy_async(
                    st.stage1.step_bufs.hidden_io.as_mut_device_ptr().cast(),
                    bounce_ptr.cast(),
                    hidden_bytes,
                    VEGA_MEMCPY_H2D,
                    st.stage1.compute_stream.raw(),
                )
            };
            check_status("stage_link_h2d", rc)?;
            if send_taps && tap0_bytes > 0 {
                if let Some(ref mut s1_taps) = st.stage1.step_bufs.stage0_tap_in {
                    let rc_t = unsafe {
                        vegart_memcpy_async(
                            s1_taps.as_mut_device_ptr().cast(),
                            bounce_ptr.add(hidden_bytes).cast(),
                            tap0_bytes,
                            VEGA_MEMCPY_H2D,
                            st.stage1.compute_stream.raw(),
                        )
                    };
                    check_status("stage_link_taps_h2d", rc_t)?;
                }
            }
        }
        st.stats.stage_link_transfers += 1;
        let t_link = if prof { Some(Instant::now()) } else { None };

        let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(1)", rc_d1)?;
        let params1 = build_params(&mut st.stage1, 1);
        let ctx1_ptr: *const c_void = (&st.stage1.ctx as *const VegaStageContext).cast();
        if s1_use_graph {
            let s1_stream = &st.stage1.compute_stream;
            st.graph_cache.replay_or_capture(s1_key, s1_stream, |stream| {
                // SAFETY: Valid Stage 1 context and fixed device parameter buffers.
                let rc = unsafe { vegart_stage1_forward(ctx1_ptr, &params1, stream.raw()) };
                check_status("vegart_stage1_forward", rc)
            })?;
        } else {
            // SAFETY: Valid Stage 1 context and device parameter buffers.
            let rc = unsafe { vegart_stage1_forward(ctx1_ptr, &params1, st.stage1.compute_stream.raw()) };
            check_status("vegart_stage1_forward", rc)?;
        }
        let all_decode_gpu = !decode_slices.is_empty()
            && decode_tokens_total <= GPU_SAMPLE_MAX_ROWS
            && decode_slices.iter().all(|d| {
                d.gpu_sample_rows
                    .as_ref()
                    .is_some_and(|r| r.len() == d.tokens.len())
            });
        // Queue DFlash2 5-layer context KV updates FIFO right behind Stage 1 BEFORE syncing so
        // Stage 1 + DFlash2 ctx update complete in ONE single GPU 1 sync (cuts 1-2 syncs/step!).
        if let (Some(df2), Some(s0_taps)) = (&st.dflash2, &st.stage1.step_bufs.stage0_tap_in) {
            let df2_ptr: *const c_void = (&df2.ctx as *const VegaDFlash2Context).cast();
            let s0_ptr = s0_taps.as_device_ptr();
            let s1_ptr = st.stage1.step_bufs.tap_out.as_device_ptr();
            let stream = st.stage1.compute_stream.raw();
            let mut tok_off = 0u32;
            for d in decode_slices {
                let len = d.tokens.len() as u32;
                if len == 1 {
                    let rc_u = unsafe {
                        vegart_dflash2_context_update(
                            df2_ptr,
                            d.slot_id.as_u16(),
                            tok_off,
                            total_tokens as u32,
                            len,
                            d.start_pos as u32,
                            s0_ptr,
                            s1_ptr,
                            stream,
                        )
                    };
                    check_status("vegart_dflash2_context_update(decode)", rc_u)?;
                }
                tok_off += len;
            }
            for p in prefill_slices {
                let len = p.tokens.len() as u32;
                if len > 0 {
                    let rc_u = unsafe {
                        vegart_dflash2_context_update(
                            df2_ptr,
                            p.slot_id.as_u16(),
                            tok_off,
                            total_tokens as u32,
                            len,
                            p.start_pos as u32,
                            s0_ptr,
                            s1_ptr,
                            stream,
                        )
                    };
                    check_status("vegart_dflash2_context_update(prefill)", rc_u)?;
                }
                tok_off += len;
            }
        }
        // When `all_decode_gpu` is true and no prefill runs here, queue `vegart_gpu_sample_batch_fast`
        // directly behind Stage 1 on `stage1.compute_stream` so everything finishes in ONE sync!
        let defer_s1_sync_to_sample = all_decode_gpu
            && prefill_slices.is_empty()
            && decode_slices.iter().all(|d| d.tokens.len() > 1);
        if !defer_s1_sync_to_sample {
            st.stage1.compute_stream.sync()?;
            if async_s0_to_s1 {
                let s = &st.pinned_bounce.as_slice()[mbox0_off..mbox0_off + 4];
                let mbox0_val = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                check_status("stage0_device_mailbox", mbox0_val as i32)?;
            }
            let mbox1 = download_error_mailbox_sync(&st.stage1)?;
            check_status("stage1_device_mailbox", mbox1 as i32)?;
        }
        let t_s1 = if prof { Some(Instant::now()) } else { None };
        let t_df2ctx = t_s1;
        tracing::debug!(total_tokens, num_seqs, num_output_rows, "stage1 forward complete");

        // 4. GPU-resident sampling (`vegart_gpu_sample_batch_fast`) for eligible decode rows ->
        //    downloads only `8 B/row` via pinned DMA in ONE stream sync!
        let mut decode_outputs = Vec::with_capacity(num_decode);
        let mut row_cursor = 0usize;

        if all_decode_gpu {
            let mut flat_reqs: Vec<&GpuRowSampleRequest> =
                Vec::with_capacity(decode_tokens_total);
            for d in decode_slices {
                if let Some(ref reqs) = d.gpu_sample_rows {
                    flat_reqs.extend(reqs.iter());
                }
            }
            let sampled_all = Self::gpu_sample_contiguous_rows(
                &mut st.stage1,
                self.vocab_size,
                0,
                &flat_reqs,
                !defer_s1_sync_to_sample,
            )?;
            if defer_s1_sync_to_sample && async_s0_to_s1 {
                let s = &st.pinned_bounce.as_slice()[mbox0_off..mbox0_off + 4];
                let mbox0_val = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                check_status("stage0_device_mailbox", mbox0_val as i32)?;
            }
            let mut off = 0usize;
            for d in decode_slices {
                let n = d.tokens.len();
                decode_outputs.push(DecodeSeqOutput {
                    seq_id: d.seq_id,
                    logits_per_token: Vec::new(),
                    gpu_sampled: Some(sampled_all[off..off + n].to_vec()),
                    post_token_gdn: Vec::new(),
                    post_token_taps: Vec::new(),
                    post_token_tail_idx: Vec::new(),
                });
                off += n;
            }
            row_cursor = decode_tokens_total;
        } else {
            for d in decode_slices {
                let n = d.tokens.len();
                let use_gpu_for_seq = n <= GPU_SAMPLE_MAX_ROWS
                    && d.gpu_sample_rows
                        .as_ref()
                        .is_some_and(|r| r.len() == n);
                if use_gpu_for_seq {
                    let reqs: Vec<&GpuRowSampleRequest> =
                        d.gpu_sample_rows.as_ref().unwrap().iter().collect();
                    let sampled = Self::gpu_sample_contiguous_rows(
                        &mut st.stage1,
                        self.vocab_size,
                        row_cursor,
                        &reqs,
                        true,
                    )?;
                    decode_outputs.push(DecodeSeqOutput {
                        seq_id: d.seq_id,
                        logits_per_token: Vec::new(),
                        gpu_sampled: Some(sampled),
                        post_token_gdn: Vec::new(),
                        post_token_taps: Vec::new(),
                        post_token_tail_idx: Vec::new(),
                    });
                    row_cursor += n;
                } else {
                    let slice_elems = n * self.vocab_size;
                    let mut logits_per_token = Vec::with_capacity(n);
                    if let Some(ref logits_buf) = st.stage1.step_bufs.logits_out {
                        let use_pinned = slice_elems <= st.logits_pinned.len();
                        if use_pinned {
                            download_range_sync(
                                logits_buf,
                                row_cursor * self.vocab_size,
                                &mut st.logits_pinned.as_mut_slice()[..slice_elems],
                                &st.stage1.copy_d2h_stream,
                            )?;
                            let src = &st.logits_pinned.as_slice()[..slice_elems];
                            for r in 0..n {
                                logits_per_token
                                    .push(src[r * self.vocab_size..(r + 1) * self.vocab_size].to_vec());
                            }
                        } else {
                            st.logits_host_buf.resize(slice_elems, 0.0f32);
                            download_range_sync(
                                logits_buf,
                                row_cursor * self.vocab_size,
                                &mut st.logits_host_buf[..slice_elems],
                                &st.stage1.copy_d2h_stream,
                            )?;
                            for r in 0..n {
                                logits_per_token.push(
                                    st.logits_host_buf
                                        [r * self.vocab_size..(r + 1) * self.vocab_size]
                                        .to_vec(),
                                );
                            }
                        }
                    }
                    decode_outputs.push(DecodeSeqOutput {
                        seq_id: d.seq_id,
                        logits_per_token,
                        gpu_sampled: None,
                        post_token_gdn: Vec::new(),
                        post_token_taps: Vec::new(),
                        post_token_tail_idx: Vec::new(),
                    });
                    row_cursor += n;
                }
            }
        }

        // Both stages (and GPU sample mailbox when deferred) succeeded: commit PLE windows & pending verify!
        st.slot_prev_tokens = next_prev_tokens;
        for (s_idx, pv) in staged_verify {
            st.pending_verify[s_idx] = Some(pv);
        }

        // Download any trailing prefill `final_logits` rows (starting at `row_cursor`).
        let prefill_logit_rows = (num_output_rows as usize).saturating_sub(row_cursor);
        let prefill_elems = prefill_logit_rows * self.vocab_size;
        let use_pinned_prefill = prefill_elems <= st.logits_pinned.len();
        if prefill_logit_rows > 0 {
            if let Some(ref logits_buf) = st.stage1.step_bufs.logits_out {
                if use_pinned_prefill {
                    download_range_sync(
                        logits_buf,
                        row_cursor * self.vocab_size,
                        &mut st.logits_pinned.as_mut_slice()[..prefill_elems],
                        &st.stage1.copy_d2h_stream,
                    )?;
                } else {
                    st.logits_host_buf.resize(prefill_elems, 0.0f32);
                    download_range_sync(
                        logits_buf,
                        row_cursor * self.vocab_size,
                        &mut st.logits_host_buf[..prefill_elems],
                        &st.stage1.copy_d2h_stream,
                    )?;
                }
            }
        }
        let t_logits = if prof { Some(Instant::now()) } else { None };
        if let (Some(t0), Some(tp), Some(ts0), Some(tl), Some(ts1), Some(tdc), Some(tlg)) =
            (t_step0, t_ple, t_s0, t_link, t_s1, t_df2ctx, t_logits)
        {
            eprintln!(
                "[VEGART_PROFILE] step kind={} n_tok={} n_seq={} out_rows={} gpu_samp={} | ple={:.2}ms s0={:.2}ms link={:.2}ms s1={:.2}ms df2_ctx={:.2}ms logits_d2h={:.2}ms total={:.2}ms",
                batch_kind,
                total_tokens,
                num_seqs,
                num_output_rows,
                u8::from(all_decode_gpu),
                (tp - t0).as_secs_f64() * 1e3,
                (ts0 - tp).as_secs_f64() * 1e3,
                (tl - ts0).as_secs_f64() * 1e3,
                (ts1 - tl).as_secs_f64() * 1e3,
                (tdc - ts1).as_secs_f64() * 1e3,
                (tlg - tdc).as_secs_f64() * 1e3,
                (tlg - t0).as_secs_f64() * 1e3,
            );
        }

        let mut pf_row = 0usize;
        let mut prefill_outputs = Vec::with_capacity(prefill_slices.len());
        for p in prefill_slices {
            let final_logits = if p.compute_final_logits && !p.tokens.is_empty() {
                let logits_src = if use_pinned_prefill {
                    &st.logits_pinned.as_slice()[..prefill_elems]
                } else {
                    &st.logits_host_buf[..prefill_elems]
                };
                let start = pf_row * self.vocab_size;
                pf_row += 1;
                Some(logits_src[start..start + self.vocab_size].to_vec())
            } else {
                None
            };
            let end_pos = p.start_pos + p.tokens.len();
            let mut checkpoints = Vec::with_capacity(p.checkpoint_lengths.len());
            for &prefix_len in &p.checkpoint_lengths {
                if prefix_len != end_pos {
                    return Err(VegaError::Internal(format!(
                        "checkpoint capture prefix_len={prefix_len} != chunk end_pos={end_pos} for seq {}",
                        p.seq_id
                    )));
                }
                let gdn_state = Self::snapshot_slot_gdn_inner(st, p.slot_id, self.gdn_snapshot_bytes)?;
                let tap_state = Self::snapshot_slot_taps_inner(st, p.slot_id, self.tap_snapshot_bytes)?;
                // Both stages finished this chunk (the snapshots above read its final state), so
                // the park copies read exactly the bytes just captured.
                let parked_slot = p
                    .park_checkpoint
                    .filter(|t| t.prefix_len == prefix_len)
                    .map(|t| t.slot);
                if let Some(dst) = parked_slot {
                    park_stage_slot_d2d(st, StageId::Stage0, p.slot_id, dst)?;
                    park_stage_slot_d2d(st, StageId::Stage1, p.slot_id, dst)?;
                    let prev = st.slot_prev_tokens[usize::from(p.slot_id.as_u16())];
                    st.slot_prev_tokens[usize::from(dst.as_u16())] = prev;
                    st.stats.checkpoint_parks += 1;
                }
                checkpoints.push(PrefillCheckpointCapture {
                    prefix_len,
                    gdn_state,
                    tap_state,
                    parked_slot,
                });
            }
            prefill_outputs.push(PrefillStepOutput {
                seq_id: p.seq_id,
                final_logits,
                checkpoints,
            });
        }

        match batch_kind {
            VEGA_BATCH_PREFILL => {
                st.stats.prefill_sweeps += 1;
                st.stats.prefill_tokens_total += total_tokens as u64;
                self.live_prefill_sweeps.fetch_add(1, Ordering::Relaxed);
                self.live_prefill_tokens
                    .fetch_add(total_tokens as u64, Ordering::Relaxed);
                if prefill_slices.len() > 1 {
                    st.stats.coalesced_multi_prompt_sweeps += 1;
                    st.stats.coalesced_multi_prompt_tokens += total_tokens as u64;
                }
            }
            VEGA_BATCH_DECODE => {
                st.stats.decode_sweeps += 1;
                st.stats.decode_tokens_total += total_tokens as u64;
            }
            _ => {
                st.stats.mixed_batch_sweeps += 1;
                st.stats.mixed_decode_tokens +=
                    decode_slices.iter().map(|s| s.tokens.len() as u64).sum::<u64>();
                st.stats.mixed_prefill_tokens +=
                    prefill_slices.iter().map(|s| s.tokens.len() as u64).sum::<u64>();
            }
        }

        Ok((decode_outputs, prefill_outputs))
    }

    /// True PP=2 dual-MI50 pipelined prefill for single-sequence chunks (`>= 256` tokens).
    ///
    /// Splits arbitrary-length slices (e.g. `4096` tokens) into strictly causal micro-chunks
    /// (adaptive `mb = 256..1024`, aligned to any requested mid-slice checkpoint boundaries) so
    /// Stage 0 (GPU 0) runs micro-chunk `k` simultaneously with Stage 1 (GPU 1) running `k - 1`,
    /// capturing mid-slice checkpoints without draining the pipeline and with zero extra VRAM.
    fn run_pipelined_prefill_slice(
        &self,
        p: &SeqExecutionSlice,
    ) -> Result<(Vec<DecodeSeqOutput>, Vec<PrefillStepOutput>)> {
        // M14: text-only slices run through the step-able lane, which queues `S0[k + 1]` before
        // launching `S1[k]` and never waits for `S1[k - 1]` first (same chunk cuts, same bytes).
        if idle_prefill_lane_enabled() && Self::lane_eligible(p) {
            if let Some(out) = self.lane_run_idle_slice(p)? {
                return Ok(out);
            }
        }
        let total_tokens = p.tokens.len();
        let policy = PipeTuning::from_env().apply(
            PipeChunkPolicy::production(total_tokens, self.max_batch_tokens),
            self.max_batch_tokens,
        );
        let mb = policy.mb;

        let end_pos = p.start_pos + total_tokens;
        let mut cp_rel: Vec<usize> = p
            .checkpoint_lengths
            .iter()
            .copied()
            .filter(|&cp| cp > p.start_pos && cp <= end_pos)
            .map(|cp| cp - p.start_pos)
            .collect();
        cp_rel.sort_unstable();
        cp_rel.dedup();
        if cp_rel.len() != p.checkpoint_lengths.len() {
            for &cp in &p.checkpoint_lengths {
                if cp <= p.start_pos || cp > end_pos {
                    return Err(VegaError::Internal(format!(
                        "checkpoint prefix_len={cp} outside slice [{}..={end_pos}] for seq {}",
                        p.start_pos, p.seq_id
                    )));
                }
            }
        }

        let ranges = plan_micro_chunks(total_tokens, &cp_rel, &policy);
        let mc_cp_len: Vec<Option<usize>> = ranges
            .iter()
            .map(|&(_, hi)| cp_rel.binary_search(&hi).ok().map(|_| p.start_pos + hi))
            .collect();
        let num_mc = ranges.len();

        let all_tokens: Vec<u32> = p.tokens.iter().map(|t| t.as_u32()).collect();
        let page_table_u32: Vec<u32> = p.page_table.iter().map(|pg| pg.as_u32()).collect();
        let pt_offsets = [0u32, page_table_u32.len() as u32];
        let slot_ids = [p.slot_id.as_u16()];
        let mut mc_seq_offsets: Vec<[u32; 2]> = Vec::with_capacity(num_mc);
        let mut mc_seq_pos: Vec<[u32; 1]> = Vec::with_capacity(num_mc);
        let mut mc_cfl: Vec<[u8; 1]> = Vec::with_capacity(num_mc);
        let mut mc_out_idx: Vec<[u32; 1]> = Vec::with_capacity(num_mc);
        for (k, &(lo, hi)) in ranges.iter().enumerate() {
            let len = (hi - lo) as u32;
            let is_last = k + 1 == num_mc;
            mc_seq_offsets.push([0u32, len]);
            mc_seq_pos.push([(p.start_pos + lo) as u32]);
            mc_cfl.push([u8::from(is_last && p.compute_final_logits)]);
            mc_out_idx.push([len.saturating_sub(1)]);
        }

        let mut st_guard = self.state.lock().map_err(|_| {
            VegaError::Internal("HipStageBackend mutex poisoned".into())
        })?;
        let st = &mut *st_guard;
        // Telemetry: host wall time of the slice next to its GPU micro-chunk events.
        let t_slice0 = Instant::now();
        let mut slice_t = PrefillSliceTiming {
            tokens: total_tokens,
            chunks: num_mc,
            ..PrefillSliceTiming::default()
        };
        let mut slice_timed = st.decode_telemetry.is_some();
        self.validate_park_target(st, p)?;
        Self::flush_pending_stage0_rollbacks(st, true)?;
        Self::flush_pending_stage1_rollbacks(st, true)?;
        // Drain any prior async Stage 1 DFlash2 context update before `copy_h2d_stream` writes `stage0_tap_in`.
        st.stage1.compute_stream.sync()?;

        let prof = profile_enabled();
        let t_step0 = if prof { Some(Instant::now()) } else { None };

        // Pre-compute the exact PLE 2-token window at the start/end of every micro-chunk (zero
        // extra pinned host RAM: PLE bytes are gathered per micro-chunk `[lo..hi]` <= `mb`!).
        let s_idx = usize::from(p.slot_id.as_u16());
        let mut next_prev_tokens = st.slot_prev_tokens.clone();
        let mut mc_prev_start: Vec<[i32; 2]> = Vec::with_capacity(num_mc);
        let mut mc_prev_end: Vec<[i32; 2]> = Vec::with_capacity(num_mc);
        {
            let mut prev = if p.start_pos == 0 { [-1, -1] } else { next_prev_tokens[s_idx] };
            for &(lo, hi) in &ranges {
                mc_prev_start.push(prev);
                for &t in &p.tokens[lo..hi] {
                    prev = [prev[1], t.as_u32() as i32];
                }
                mc_prev_end.push(prev);
            }
            next_prev_tokens[s_idx] = prev;
        }
        let has_ple_staged = st.ple_reader.is_some() && st.stage0.step_bufs.ple_staging.is_some();
        st.pending_verify[s_idx] = None;

        // Upload static per-slice metadata (`page_table`, `pt_offsets`, `slot_ids`) once to both GPUs via pinned RAM.
        for stage_rt in [&mut st.stage0, &mut st.stage1] {
            let ml = stage_rt.step_bufs.meta_layout;
            upload_meta_field_pinned(stage_rt, ml.off_page_table, ml.cap_page_table, &page_table_u32)?;
            upload_meta_field_pinned(stage_rt, ml.off_pt_offsets, ml.cap_pt_offsets, &pt_offsets)?;
            upload_meta_field_pinned(stage_rt, ml.off_slot_ids, ml.cap_slot_ids, &slot_ids)?;
        }

        let has_multimodal = !p.image_spans.is_empty() || !p.image_embeds.is_empty();
        let build_mc_params = |rt: &mut StageRuntime,
                               stage_id: u32,
                               mc_len: u32,
                               num_out_rows: u32,
                               mc_has_vision: bool|
         -> VegaStageStepParams {
            let (logits_ptr, logits_cap) = match rt.step_bufs.logits_out.as_mut() {
                Some(buf) => (buf.as_mut_device_ptr(), buf.len() as u64),
                None => (std::ptr::null_mut(), 0u64),
            };
            let ple_ptr = if stage_id == 0 && has_ple_staged {
                rt.step_bufs
                    .ple_staging
                    .as_ref()
                    .map_or(std::ptr::null(), |b| b.as_device_ptr().cast())
            } else {
                std::ptr::null()
            };
            let (vis_emb_ptr, vis_row_ptr) = if stage_id == 0 && mc_has_vision {
                (
                    rt.step_bufs
                        .vision_embd
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_device_ptr()),
                    rt.step_bufs
                        .tok_vision_row
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_device_ptr()),
                )
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            let (mrope_ptr, idx_mrope_ptr) = if has_multimodal {
                (
                    rt.step_bufs.tok_mrope_pos.as_device_ptr(),
                    rt.step_bufs.tok_idx_mrope_pos.as_device_ptr(),
                )
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            VegaStageStepParams {
                abi_version: VEGART_FFI_ABI_VERSION,
                struct_size: std::mem::size_of::<VegaStageStepParams>() as u32,
                stage_id,
                batch_kind: VEGA_BATCH_PREFILL,
                param_block_idx: 0,
                flags: VEGA_STEP_FLAG_CAUSAL_IDX_POOLED
                    | if self.batch_invariant { VEGA_STEP_FLAG_BATCH_INVARIANT } else { 0 },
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
                vision_embd: vis_emb_ptr,
                tok_vision_row: vis_row_ptr,
                tok_mrope_pos: mrope_ptr,
                tok_idx_mrope_pos: idx_mrope_ptr,
                class_tokens: 0,
                num_row_segments: 0,
                row_segment_lens: std::ptr::null(),
            }
        };

        let send_taps = st.dflash2.is_some();
        let n_embd = st.stage0.ctx.n_embd as usize;
        let mut prev_s1_active = false;
        let mut prev_s1_mc_len: usize = 0;
        let mut s1_link_h2d_pending = false;
        let gdn_snap_bytes = self.gdn_snapshot_bytes;
        let tap_snap_bytes = self.tap_snapshot_bytes;
        let mut checkpoints: Vec<PrefillCheckpointCapture> = Vec::with_capacity(cp_rel.len());
        let mut pending_cp: Option<PipeCpHalf> = None;

        // Helper: snapshot Stage 0's portion of a checkpoint right after Stage 0 finishes a boundary
        // micro-chunk (BEFORE Stage 0 launches `k+1`), using `pinned_bounce` cleanly!
        let park_at = |prefix_len: usize| {
            p.park_checkpoint
                .filter(|t| t.prefix_len == prefix_len)
                .map(|t| t.slot)
        };
        let snapshot_stage0_cp = |st: &mut HipState, prefix_len: usize, prev_toks: [i32; 2]| {
            pipe_snapshot_stage0_cp(
                st,
                p.slot_id,
                prefix_len,
                prev_toks,
                gdn_snap_bytes,
                tap_snap_bytes,
                park_at(prefix_len),
            )
        };

        // Helper: complete Stage 1's portion of a pending checkpoint right after Stage 1 finishes
        // that same micro-chunk (BEFORE Stage 1 launches the next micro-chunk)!
        let finish_stage1_cp = |st: &mut HipState, pending: PipeCpHalf| {
            pipe_finish_stage1_cp(st, p.slot_id, pending, gdn_snap_bytes, tap_snap_bytes)
        };

        let gather_ple_mc = |st: &mut HipState, mc_idx: usize, bank: usize| -> Result<usize> {
            let (mc_lo, mc_hi) = ranges[mc_idx];
            let len = mc_hi - mc_lo;
            let ple_bytes = len * PLE_TOKEN_BYTES;
            if let Some(ref ple_reader) = st.ple_reader {
                st.ple_offsets_scratch.clear();
                let mut prev = mc_prev_start[mc_idx];
                for &t in &p.tokens[mc_lo..mc_hi] {
                    ple_reader.push_token_offsets(t.as_u32(), prev, &mut st.ple_offsets_scratch)?;
                    prev = [prev[1], t.as_u32() as i32];
                }
                ple_reader.gather_batch_into(
                    &st.ple_offsets_scratch,
                    &mut st.ple_pinned[bank & 1].as_mut_slice()[..ple_bytes],
                )?;
            }
            Ok(ple_bytes)
        };

        let pipe_res: Result<()> = (|| {
            // Pre-gather micro-chunk 0's Layer 1 PLE into bank 0; every subsequent `mc[k+1]` is
            // gathered into bank `(k+1)&1` on CPU WHILE GPU 0 executes Stage 0 `mc[k]` (0 extra RAM!).
            let mut next_ple_bytes = if has_ple_staged && num_mc > 0 {
                gather_ple_mc(st, 0, 0)?
            } else {
                0
            };
            for (k, &(lo, hi)) in ranges.iter().enumerate() {
                let mc_len = hi - lo;
                let is_last = k + 1 == num_mc;
                let want_logits = is_last && p.compute_final_logits;
                let t_mc0 = if prof { Some(Instant::now()) } else { None };

                // A. Upload pre-gathered Layer 1 PLE for micro-chunk `k` from bank `k & 1` ASYNC,
                //    then launch Stage 0 `k` ASYNC on GPU 0 (overlaps with Stage 1 `k-1` on GPU 1!).
                if has_ple_staged && next_ple_bytes > 0 {
                    if let Some(ref mut ple_dev) = st.stage0.step_bufs.ple_staging {
                        upload_slice_async(
                            ple_dev,
                            &st.ple_pinned[k & 1].as_slice()[..next_ple_bytes],
                            &st.stage0.compute_stream,
                        )?;
                    }
                }
                let mut mc_mrope_host: Vec<u32> = Vec::new();
                let mut mc_idx_mrope_host: Vec<u32> = Vec::new();
                let mut mc_has_vision = false;
                if has_multimodal {
                    let mc_start_pos = p.start_pos + lo;
                    let mc_end_pos = p.start_pos + hi;
                    mc_mrope_host.reserve(mc_len * 3);
                    mc_idx_mrope_host.reserve(mc_len * 3);
                    let mut mc_vision_embd: Vec<f32> = Vec::new();
                    let mut mc_tok_vrow = vec![-1i32; mc_len];
                    let mut span_rows: Vec<(usize, usize, i32)> = Vec::new();
                    for sp in &p.image_embeds {
                        let sp_start = sp.meta.token_offset;
                        let sp_end = sp_start + sp.meta.token_len();
                        let ov_lo = sp_start.max(mc_start_pos);
                        let ov_hi = sp_end.min(mc_end_pos);
                        if ov_lo < ov_hi {
                            let base_row = (mc_vision_embd.len() / n_embd) as i32;
                            for pos in ov_lo..ov_hi {
                                let r = pos - sp_start;
                                let src_lo = r * n_embd;
                                if src_lo + n_embd <= sp.embeddings.len() {
                                    mc_vision_embd
                                        .extend_from_slice(&sp.embeddings[src_lo..src_lo + n_embd]);
                                } else {
                                    mc_vision_embd.resize(mc_vision_embd.len() + n_embd, 0.0);
                                }
                            }
                            span_rows.push((ov_lo, ov_hi, base_row));
                        }
                    }
                    for (i, vrow_slot) in mc_tok_vrow.iter_mut().enumerate().take(mc_len) {
                        let pos = mc_start_pos + i;
                        mc_mrope_host.extend_from_slice(&mrope_pos_at(pos, &p.image_spans));
                        let ib = if pos == 0 { 0 } else { pos & !3 };
                        mc_idx_mrope_host.extend_from_slice(&mrope_pos_at(ib, &p.image_spans));
                        for &(ov_lo, ov_hi, base_row) in &span_rows {
                            if pos >= ov_lo && pos < ov_hi {
                                *vrow_slot = base_row + (pos - ov_lo) as i32;
                                break;
                            }
                        }
                    }
                    if !mc_vision_embd.is_empty() {
                        mc_has_vision = true;
                        let need = mc_vision_embd.len();
                        let grow = st
                            .stage0
                            .step_bufs
                            .vision_embd
                            .as_ref()
                            .is_none_or(|b| b.len() < need);
                        if grow {
                            st.stage0.step_bufs.vision_embd =
                                Some(DeviceBuf::<f32>::alloc_uninit(StageId::Stage0, need)?);
                        }
                        if let Some(ref mut vb) = st.stage0.step_bufs.vision_embd {
                            upload_slice_sync(vb, &mc_vision_embd, &st.stage0.compute_stream)?;
                        }
                        if let Some(ref mut tr) = st.stage0.step_bufs.tok_vision_row {
                            upload_slice_sync(tr, &mc_tok_vrow, &st.stage0.compute_stream)?;
                        }
                    }
                    upload_slice_sync(
                        &mut st.stage0.step_bufs.tok_mrope_pos,
                        &mc_mrope_host,
                        &st.stage0.compute_stream,
                    )?;
                    upload_slice_sync(
                        &mut st.stage0.step_bufs.tok_idx_mrope_pos,
                        &mc_idx_mrope_host,
                        &st.stage0.compute_stream,
                    )?;
                }
                {
                    let s0 = &mut st.stage0;
                    let ml = s0.step_bufs.meta_layout;
                    upload_meta_field_pinned(s0, ml.off_seq_offsets, ml.cap_seq_offsets, &mc_seq_offsets[k])?;
                    upload_meta_field_pinned(s0, ml.off_seq_pos, ml.cap_seq_pos, &mc_seq_pos[k])?;
                    upload_meta_field_pinned(s0, ml.off_compute_final_logits, ml.cap_compute_final_logits, &mc_cfl[k])?;
                    upload_meta_field_pinned(s0, ml.off_token_ids, ml.cap_token_ids, &all_tokens[lo..hi])?;
                    upload_meta_field_pinned(s0, ml.off_error_mailbox, 1, &[0u32])?;
                }
                let rc_d0 = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
                check_status("vegart_set_device(pipe_s0)", rc_d0)?;
                let params0 = build_mc_params(&mut st.stage0, 0, mc_len as u32, 0, mc_has_vision);
                let ctx0_ptr: *const c_void = (&st.stage0.ctx as *const VegaStageContext).cast();
                if let Some(tel) = st.decode_telemetry.as_mut() {
                    tel.pf_s0[k % PF_EVENT_BANKS][0].record(&st.stage0.compute_stream)?;
                }
                let rc0 = unsafe {
                    vegart_stage0_forward(ctx0_ptr, &params0, st.stage0.compute_stream.raw())
                };
                check_status("vegart_stage0_forward(pipe)", rc0)?;
                if let Some(tel) = st.decode_telemetry.as_mut() {
                    tel.pf_s0[k % PF_EVENT_BANKS][1].record(&st.stage0.compute_stream)?;
                }
                let t_mc_s0_enq = t_mc0.map(|_| Instant::now());

                // Overlap next micro-chunk's CPU PLE gather into the alternate pinned bank `(k+1)&1`
                // while GPU 0 computes Stage 0 `mc[k]` (hides 5-10ms/chunk CPU gather behind GPU!).
                if has_ple_staged && k + 1 < num_mc {
                    next_ple_bytes = gather_ple_mc(st, k + 1, (k + 1) & 1)?;
                }

                // B. Wait for Stage 0 `mc[k]`, ensure previous Stage 1 H2D finished reading `pinned_bounce`,
                //    then kick off fused GPU 0 -> pinned D2H (`hidden_io` + optional `tap_out` + 4B `mbox0`)
                //    while GPU 1 finishes Stage 1 `mc[k-1]`!
                st.stage0.compute_stream.sync()?;
                let t_mc_s0_done = t_mc0.map(|_| Instant::now());
                if let Some(tel) = st.decode_telemetry.as_mut() {
                    let (ms, gap) = DecodeTelemetry::pf_take(&tel.pf_s0, k);
                    tel.timings
                        .prefill
                        .record_s0(mc_len, ms.unwrap_or(f64::NAN), gap);
                    slice_t.s0_ms += ms.unwrap_or(0.0);
                    slice_t.s0_gap_ms += gap.unwrap_or(0.0);
                    slice_timed &= ms.is_some() && (k == 0 || gap.is_some());
                }
                if s1_link_h2d_pending {
                    st.stage1.link_h2d_done.sync()?;
                    s1_link_h2d_pending = false;
                }

                let df2_keep_from = total_tokens.saturating_sub(DFLASH2_RING_SLOTS);
                let chunk_needs_taps = send_taps && hi > df2_keep_from;
                let hidden_bytes = mc_len * 4 * n_embd * std::mem::size_of::<f32>();
                let tap0_bytes = if chunk_needs_taps {
                    mc_len * 2 * n_embd * std::mem::size_of::<f32>()
                } else {
                    0
                };
                let mbox0_off = hidden_bytes + tap0_bytes;
                let can_fuse_mbox0 = mbox0_off + 4 <= st.pinned_bounce.len();
                let bounce_ptr = st.pinned_bounce.as_mut_ptr();
                let rc_d0c = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
                check_status("vegart_set_device(pipe_d2h)", rc_d0c)?;
                let rc_h_d2h = unsafe {
                    vegart_memcpy_async(
                        bounce_ptr.cast(),
                        st.stage0.step_bufs.hidden_io.as_device_ptr().cast(),
                        hidden_bytes,
                        VEGA_MEMCPY_D2H,
                        st.stage0.copy_d2h_stream.raw(),
                    )
                };
                check_status("pipe_link_d2h", rc_h_d2h)?;
                if chunk_needs_taps && tap0_bytes > 0 {
                    let rc_t_d2h = unsafe {
                        vegart_memcpy_async(
                            bounce_ptr.add(hidden_bytes).cast(),
                            st.stage0.step_bufs.tap_out.as_device_ptr().cast(),
                            tap0_bytes,
                            VEGA_MEMCPY_D2H,
                            st.stage0.copy_d2h_stream.raw(),
                        )
                    };
                    check_status("pipe_link_taps_d2h", rc_t_d2h)?;
                }
                if can_fuse_mbox0 {
                    let rc_m_d2h = unsafe {
                        vegart_memcpy_async(
                            bounce_ptr.add(mbox0_off).cast(),
                            st.stage0.step_bufs.error_mailbox_ptr().cast(),
                            4,
                            VEGA_MEMCPY_D2H,
                            st.stage0.copy_d2h_stream.raw(),
                        )
                    };
                    check_status("pipe_mbox0_d2h", rc_m_d2h)?;
                }

                let t_mc_s1w0 = t_mc0.map(|_| Instant::now());
                let mut t_mc_s1w = None;
                if prev_s1_active {
                    st.stage1.compute_stream.sync()?;
                    t_mc_s1w = t_mc0.map(|_| Instant::now());
                    prev_s1_active = false;
                    if let Some(tel) = st.decode_telemetry.as_mut() {
                        let (ms, gap) = DecodeTelemetry::pf_take(&tel.pf_s1, k - 1);
                        tel.timings
                            .prefill
                            .record_s1(prev_s1_mc_len, ms.unwrap_or(f64::NAN), gap);
                        slice_t.s1_ms += ms.unwrap_or(0.0);
                        slice_t.s1_gap_ms += gap.unwrap_or(0.0);
                        slice_timed &= ms.is_some() && (k == 1 || gap.is_some());
                    }
                    let mbox1 = download_error_mailbox_sync(&st.stage1)?;
                    check_status("stage1_device_mailbox(pipe)", mbox1 as i32)?;
                    self.live_prefill_sweeps.fetch_add(1, Ordering::Relaxed);
                    self.live_prefill_tokens
                        .fetch_add(prev_s1_mc_len as u64, Ordering::Relaxed);
                }
                st.stage0.copy_d2h_stream.sync()?;
                let mbox0_val = if can_fuse_mbox0 {
                    let s = &st.pinned_bounce.as_slice()[mbox0_off..mbox0_off + 4];
                    u32::from_le_bytes([s[0], s[1], s[2], s[3]])
                } else {
                    download_error_mailbox_sync(&st.stage0)?
                };
                check_status("stage0_device_mailbox(pipe)", mbox0_val as i32)?;

                // C. Issue Stage 1 H2D asynchronously and order Stage 1 compute via `link_h2d_done`
                //    (CPU does NOT stall waiting on Stage 1 H2D unless a checkpoint needs `pinned_bounce`!).
                let rc_d1c = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
                check_status("vegart_set_device(pipe_h2d)", rc_d1c)?;
                let rc_h_h2d = unsafe {
                    vegart_memcpy_async(
                        st.stage1.step_bufs.hidden_io.as_mut_device_ptr().cast(),
                        bounce_ptr.cast(),
                        hidden_bytes,
                        VEGA_MEMCPY_H2D,
                        st.stage1.copy_h2d_stream.raw(),
                    )
                };
                check_status("pipe_link_h2d", rc_h_h2d)?;
                if chunk_needs_taps && tap0_bytes > 0 {
                    if let Some(ref mut s1_taps) = st.stage1.step_bufs.stage0_tap_in {
                        let rc_t_h2d = unsafe {
                            vegart_memcpy_async(
                                s1_taps.as_mut_device_ptr().cast(),
                                bounce_ptr.add(hidden_bytes).cast(),
                                tap0_bytes,
                                VEGA_MEMCPY_H2D,
                                st.stage1.copy_h2d_stream.raw(),
                            )
                        };
                        check_status("pipe_link_taps_h2d", rc_t_h2d)?;
                    }
                }
                st.stage1.link_h2d_done.record(&st.stage1.copy_h2d_stream)?;
                st.stage1.compute_stream.wait_event(&st.stage1.link_h2d_done)?;
                s1_link_h2d_pending = true;
                st.stats.stage_link_transfers += 1;

                let t_mc_link = t_mc0.map(|_| Instant::now());
                // Zero-drain mid-slice checkpoint stitching: complete Stage 1's half of `k-1` BEFORE
                // launching Stage 1 `mc[k]`, then overlap Stage 0's `mc[k]` checkpoint D2H with Stage 1 `mc[k]`!
                if pending_cp.is_some() || mc_cp_len[k].is_some() {
                    if s1_link_h2d_pending {
                        st.stage1.link_h2d_done.sync()?;
                        s1_link_h2d_pending = false;
                    }
                    if let Some(prev_cp) = pending_cp.take() {
                        checkpoints.push(finish_stage1_cp(st, prev_cp)?);
                    }
                }

                // D. Launch Stage 1 `mc[k]` (+ DFlash2 context update) ASYNC on GPU 1, then capture
                //    Stage 0's checkpoint (if any) overlapped with GPU 1 compute before looping to `k+1`!
                {
                    let s1 = &mut st.stage1;
                    let ml = s1.step_bufs.meta_layout;
                    upload_meta_field_pinned(s1, ml.off_seq_offsets, ml.cap_seq_offsets, &mc_seq_offsets[k])?;
                    upload_meta_field_pinned(s1, ml.off_seq_pos, ml.cap_seq_pos, &mc_seq_pos[k])?;
                    upload_meta_field_pinned(s1, ml.off_compute_final_logits, ml.cap_compute_final_logits, &mc_cfl[k])?;
                    if want_logits {
                        upload_meta_field_pinned(s1, ml.off_output_row_indices, ml.cap_output_row_indices, &mc_out_idx[k])?;
                    }
                    upload_meta_field_pinned(s1, ml.off_token_ids, ml.cap_token_ids, &all_tokens[lo..hi])?;
                    upload_meta_field_pinned(s1, ml.off_error_mailbox, 1, &[0u32])?;
                }
                if has_multimodal {
                    upload_slice_sync(
                        &mut st.stage1.step_bufs.tok_mrope_pos,
                        &mc_mrope_host,
                        &st.stage1.compute_stream,
                    )?;
                    upload_slice_sync(
                        &mut st.stage1.step_bufs.tok_idx_mrope_pos,
                        &mc_idx_mrope_host,
                        &st.stage1.compute_stream,
                    )?;
                }
                let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
                check_status("vegart_set_device(pipe_s1)", rc_d1)?;
                let params1 = build_mc_params(&mut st.stage1, 1, mc_len as u32, u32::from(want_logits), false);
                let ctx1_ptr: *const c_void = (&st.stage1.ctx as *const VegaStageContext).cast();
                if let Some(tel) = st.decode_telemetry.as_mut() {
                    tel.pf_s1[k % PF_EVENT_BANKS][0].record(&st.stage1.compute_stream)?;
                }
                let rc1 = unsafe {
                    vegart_stage1_forward(ctx1_ptr, &params1, st.stage1.compute_stream.raw())
                };
                check_status("vegart_stage1_forward(pipe)", rc1)?;

                // Only populate DFlash2's 2064-slot circular KV ring for the final `<= 2064` tokens
                // of this prefill slice (earlier tokens wrap and get 100% overwritten before return!).
                if hi > df2_keep_from {
                    if let (Some(df2), Some(s0_taps)) =
                        (&st.dflash2, &st.stage1.step_bufs.stage0_tap_in)
                    {
                        let upd_lo = lo.max(df2_keep_from);
                        let upd_rel = (upd_lo - lo) as u32;
                        let upd_len = (hi - upd_lo) as u32;
                        let df2_ptr: *const c_void = (&df2.ctx as *const VegaDFlash2Context).cast();
                        let rc_u = unsafe {
                            vegart_dflash2_context_update(
                                df2_ptr,
                                p.slot_id.as_u16(),
                                upd_rel,
                                mc_len as u32,
                                upd_len,
                                (p.start_pos + upd_lo) as u32,
                                s0_taps.as_device_ptr(),
                                st.stage1.step_bufs.tap_out.as_device_ptr(),
                                st.stage1.compute_stream.raw(),
                            )
                        };
                        check_status("vegart_dflash2_context_update(pipe)", rc_u)?;
                    }
                }
                if let Some(tel) = st.decode_telemetry.as_mut() {
                    tel.pf_s1[k % PF_EVENT_BANKS][1].record(&st.stage1.compute_stream)?;
                }
                if let Some(cp_len) = mc_cp_len[k] {
                    pending_cp = Some(snapshot_stage0_cp(st, cp_len, mc_prev_end[k])?);
                }
                prev_s1_active = true;
                prev_s1_mc_len = mc_len;
                if let (Some(t0), Some(enq), Some(s0d), Some(w0), Some(lk)) =
                    (t_mc0, t_mc_s0_enq, t_mc_s0_done, t_mc_s1w0, t_mc_link)
                {
                    // GPU 0 idles from `s0_done` until the next iteration's Stage 0 launch, so
                    // `post` (+ the next `pre`) is the Stage 0 pipeline bubble for this micro-chunk.
                    let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64() * 1e3;
                    let now = Instant::now();
                    eprintln!(
                        "[VEGART_PROFILE] pipe_mc k={k} lo={lo} len={mc_len} cp={} pre={:.2}ms s0={:.2}ms s1prev_wait={:.2}ms link={:.2}ms post={:.2}ms",
                        u8::from(mc_cp_len[k].is_some()),
                        ms(t0, enq),
                        ms(t0, s0d),
                        t_mc_s1w.map_or(0.0, |w| ms(w0, w)),
                        ms(s0d, lk),
                        ms(s0d, now),
                    );
                }
            }

            // Drain final Stage 1 micro-chunk and complete any final checkpoint!
            let t_drain0 = if prof { Some(Instant::now()) } else { None };
            if prev_s1_active {
                st.stage1.compute_stream.sync()?;
                if let Some(tel) = st.decode_telemetry.as_mut() {
                    let last = num_mc - 1;
                    let (ms, gap) = DecodeTelemetry::pf_take(&tel.pf_s1, last);
                    tel.timings
                        .prefill
                        .record_s1(prev_s1_mc_len, ms.unwrap_or(f64::NAN), gap);
                    slice_t.s1_ms += ms.unwrap_or(0.0);
                    slice_t.s1_gap_ms += gap.unwrap_or(0.0);
                    slice_t.s1_tail_ms = ms.unwrap_or(0.0);
                    slice_timed &= ms.is_some() && (last == 0 || gap.is_some());
                }
                if let Some(t0) = t_drain0 {
                    eprintln!(
                        "[VEGART_PROFILE] pipe_drain len={prev_s1_mc_len} s1_tail={:.2}ms",
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                prev_s1_active = false;
                let mbox1 = download_error_mailbox_sync(&st.stage1)?;
                check_status("stage1_device_mailbox(pipe_final)", mbox1 as i32)?;
                self.live_prefill_sweeps.fetch_add(1, Ordering::Relaxed);
                self.live_prefill_tokens
                    .fetch_add(prev_s1_mc_len as u64, Ordering::Relaxed);
            }
            if s1_link_h2d_pending {
                st.stage1.link_h2d_done.sync()?;
                s1_link_h2d_pending = false;
            }
            if let Some(last_cp) = pending_cp.take() {
                checkpoints.push(finish_stage1_cp(st, last_cp)?);
            }
            Ok(())
        })();

        if let Err(e) = pipe_res {
            let _ = st.stage0.compute_stream.sync();
            let _ = st.stage0.copy_d2h_stream.sync();
            let _ = st.stage1.copy_h2d_stream.sync();
            let _ = st.stage1.compute_stream.sync();
            return Err(e);
        }

        // Both stages succeeded across all micro-chunks: commit updated PLE n-gram window (only this
        // slot's: a checkpoint parked into an idle slot already set that slot's window).
        st.slot_prev_tokens[s_idx] = next_prev_tokens[s_idx];

        let final_logits = if p.compute_final_logits {
            if let Some(ref logits_buf) = st.stage1.step_bufs.logits_out {
                let dst = &mut st.logits_pinned.as_mut_slice()[..self.vocab_size];
                download_slice_sync(logits_buf, dst, &st.stage1.copy_d2h_stream)?;
                Some(dst.to_vec())
            } else {
                None
            }
        } else {
            None
        };

        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| slice_timed) {
            slice_t.wall_ms = t_slice0.elapsed().as_secs_f64() * 1e3;
            tel.timings.prefill.record_slice(&slice_t);
        }

        if let Some(t0) = t_step0 {
            eprintln!(
                "[VEGART_PROFILE] pipe_prefill n_tok={} micro_chunks={} mb={} tail={} head={} total={:.2}ms",
                total_tokens,
                num_mc,
                mb,
                policy.tail.unwrap_or(0),
                policy.head.unwrap_or(0),
                t0.elapsed().as_secs_f64() * 1e3,
            );
        }

        st.stats.prefill_sweeps += num_mc.max(1) as u64;
        st.stats.prefill_tokens_total += total_tokens as u64;

        Ok((
            Vec::new(),
            vec![PrefillStepOutput {
                seq_id: p.seq_id,
                final_logits,
                checkpoints,
            }],
        ))
    }

    /// Pack and upload GPU sampling parameters (`temps`, `top_ps`, `top_ks`, `seeds`, `positions`,
    /// plus optional grammar bitmasks) in ONE coalesced pinned H2D BEFORE Stage 1 runs so there is
    /// ZERO SDMA <-> Compute handoff between Stage 1 and `vegart_gpu_sample_batch_fast`!
    fn gpu_sample_upload_inputs(
        stage1: &mut StageRuntime,
        vocab_size: usize,
        reqs: &[&GpuRowSampleRequest],
        reset_mailbox: bool,
    ) -> Result<(bool, bool)> {
        let n = reqs.len();
        if n == 0 {
            return Ok((false, false));
        }
        let gs = stage1.step_bufs.gpu_sample.as_mut().ok_or_else(|| {
            VegaError::Internal("Stage 1 gpu_sample buffers missing".into())
        })?;
        let packed = gpu_sample_pack_inputs(gs.h_in_slab.as_mut_slice(), reqs)?;
        let GpuSamplePacked {
            any_grammar,
            any_logprobs,
            ..
        } = packed;
        gs.h_mbox.as_mut_slice()[0] = 0;
        gs.extras.next_verify_stats = gs.extras.verify_stats_enabled && packed.any_draft;
        let stream = &stage1.compute_stream;
        // Proposals are read only for rows carrying a draft token, so skip their 8 KiB otherwise.
        upload_slice_async(
            &mut gs.in_slab,
            &gs.h_in_slab.as_slice()[..packed.upload_len],
            stream,
        )?;
        if any_grammar {
            let mask_words = gs.mask_words;
            let total_w = n * mask_words;
            let dst_all = &mut gs.h_grammar_masks.as_mut_slice()[..total_w];
            dst_all.fill(u32::MAX);
            let rem = vocab_size % 32;
            let tail_mask = if rem == 0 { u32::MAX } else { (1u32 << rem) - 1 };
            for (i, r) in reqs.iter().enumerate() {
                let dst = &mut dst_all[i * mask_words..(i + 1) * mask_words];
                if let Some(ref words) = r.grammar_mask {
                    let copy_len = words.len().min(mask_words);
                    dst[..copy_len].copy_from_slice(&words[..copy_len]);
                    if copy_len < mask_words {
                        dst[copy_len..].fill(0);
                    }
                } else if let Some(last) = dst.last_mut() {
                    *last = tail_mask;
                }
            }
            upload_slice_async(
                &mut gs.grammar_masks,
                &gs.h_grammar_masks.as_slice()[..total_w],
                stream,
            )?;
        }
        if reset_mailbox {
            let mbox_off = stage1.step_bufs.meta_layout.off_error_mailbox;
            upload_meta_field_pinned(stage1, mbox_off, 1, &[0u32])?;
        }
        Ok((any_grammar, any_logprobs))
    }

    /// Upload GPU sampler inputs pre-staged by `prestage_decode_stage1` (grammar-free rows) from
    /// the staging slab, in place of `gpu_sample_upload_inputs`.
    fn gpu_sample_upload_staged(stage1: &mut StageRuntime, packed: GpuSamplePacked) -> Result<()> {
        let gs = stage1.step_bufs.gpu_sample.as_mut().ok_or_else(|| {
            VegaError::Internal("Stage 1 gpu_sample buffers missing".into())
        })?;
        if packed.any_grammar {
            return Err(VegaError::Internal(
                "pre-staged GPU sampler inputs must not carry grammar masks".into(),
            ));
        }
        gs.h_mbox.as_mut_slice()[0] = 0;
        gs.extras.next_verify_stats = gs.extras.verify_stats_enabled && packed.any_draft;
        upload_slice_async(
            &mut gs.in_slab,
            &gs.extras.h_in_slab_staged.as_slice()[..packed.upload_len],
            &stage1.compute_stream,
        )
    }

    /// Launch `vegart_gpu_sample_batch_fast` + coalesced pinned D2H directly behind Stage 1 on
    /// `stage1.compute_stream` with ZERO intermediate H2D/SDMA calls!
    fn gpu_sample_launch_and_d2h(
        stage1: &mut StageRuntime,
        vocab_size: usize,
        row_offset: usize,
        n: usize,
        has_grammar_mask: bool,
        need_logprobs: bool,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let logits_buf = stage1.step_bufs.logits_out.as_ref().ok_or_else(|| {
            VegaError::Internal("Stage 1 logits_out buffer missing for GPU sampling".into())
        })?;
        if (row_offset + n) * vocab_size > logits_buf.len() {
            return Err(VegaError::CapacityExhausted(format!(
                "gpu_sample row_offset={row_offset} + n={n} exceeds Stage 1 logits_out capacity"
            )));
        }
        let logits_ptr = unsafe { logits_buf.as_device_ptr().add(row_offset * vocab_size) };
        let mbox_mut_ptr = stage1.step_bufs.error_mailbox_mut_ptr();
        let mbox_const_ptr = stage1.step_bufs.error_mailbox_ptr();
        let gs = stage1.step_bufs.gpu_sample.as_mut().ok_or_else(|| {
            VegaError::Internal("Stage 1 gpu_sample buffers missing".into())
        })?;
        let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(gpu_sample)", rc_d1)?;

        let in_base = gs.in_slab.as_device_ptr();
        let out_base = gs.out_slab.as_mut_device_ptr();
        let mask_ptr = if has_grammar_mask {
            gs.grammar_masks.as_device_ptr()
        } else {
            std::ptr::null()
        };
        gs.last_need_logprobs = need_logprobs;
        let out_logprobs_ptr = if need_logprobs {
            unsafe { out_base.add(GPU_SAMPLE_OFF_OUT_LOGPROBS).cast() }
        } else {
            std::ptr::null_mut()
        };
        let want_vstats = gs.extras.next_verify_stats;
        gs.extras.last_verify_stats = want_vstats;
        let out_vstats_ptr = if want_vstats {
            unsafe { out_base.add(GPU_SAMPLE_OFF_OUT_VSTATS).cast() }
        } else {
            std::ptr::null_mut()
        };
        let desc = VegaSampleDesc {
            abi_version: VEGART_FFI_ABI_VERSION,
            struct_size: std::mem::size_of::<VegaSampleDesc>() as u32,
            num_rows: n as u32,
            vocab_size: vocab_size as u32,
            logits_stride: vocab_size as u32,
            reserved: 0,
            logits: logits_ptr,
            grammar_bitmasks: mask_ptr,
            temperatures: unsafe { in_base.add(GPU_SAMPLE_OFF_TEMPS).cast() },
            top_ps: unsafe { in_base.add(GPU_SAMPLE_OFF_TOP_PS).cast() },
            top_ks: unsafe { in_base.add(GPU_SAMPLE_OFF_TOP_KS).cast() },
            philox_seeds: unsafe { in_base.add(GPU_SAMPLE_OFF_SEEDS).cast() },
            logical_positions: unsafe { in_base.add(GPU_SAMPLE_OFF_POSITIONS).cast() },
            out_tokens: unsafe { out_base.add(GPU_SAMPLE_OFF_OUT_TOKENS).cast() },
            out_token_logprobs: out_logprobs_ptr,
            device_error_mailbox: mbox_mut_ptr,
            draft_tokens: unsafe { in_base.add(GPU_SAMPLE_OFF_DRAFT_TOKENS).cast() },
            draft_q_toks: unsafe { in_base.add(GPU_SAMPLE_OFF_Q_TOKS).cast() },
            draft_q_probs: unsafe { in_base.add(GPU_SAMPLE_OFF_Q_PROBS).cast() },
            out_verify_stats: out_vstats_ptr,
        };

        let stream = &stage1.compute_stream;
        // SAFETY: All pointers inside `desc` and `part_scratch` point to live Stage 1 device buffers.
        let rc_s = unsafe {
            vegart_gpu_sample_batch_fast(
                &desc,
                gs.part_scratch.as_mut_device_ptr().cast(),
                gs.part_scratch.len(),
                stream.raw(),
            )
        };
        check_status("vegart_gpu_sample_batch_fast", rc_s)?;

        // Coalesced pinned D2H (`out_tokens` + optional `out_logprobs` + optional verify stats)
        // + 4 B `error_mailbox`.
        let out_d2h_bytes = if want_vstats {
            GPU_SAMPLE_OFF_OUT_VSTATS + n * VegaSpecVerifyStats::BYTES
        } else if need_logprobs {
            GPU_SAMPLE_OFF_OUT_VSTATS
        } else {
            GPU_SAMPLE_OFF_OUT_LOGPROBS
        };
        let rc_o = unsafe {
            vegart_memcpy_async(
                gs.h_out_slab.as_mut_ptr().cast(),
                gs.out_slab.as_device_ptr().cast(),
                out_d2h_bytes,
                VEGA_MEMCPY_D2H,
                stream.raw(),
            )
        };
        check_status("gpu_sample_out_slab_d2h", rc_o)?;
        let rc_m = unsafe {
            vegart_memcpy_async(
                gs.h_mbox.as_mut_ptr().cast(),
                mbox_const_ptr.cast(),
                std::mem::size_of::<u32>(),
                VEGA_MEMCPY_D2H,
                stream.raw(),
            )
        };
        check_status("gpu_sample_mbox_d2h", rc_m)?;
        Ok(())
    }

    /// Queue `vegart_gpu_sample_batch_fast` + pinned D2H of `tokens`/`logprobs`/`error_mailbox`
    /// asynchronously on `stage1.compute_stream` without blocking CPU.
    fn gpu_sample_contiguous_rows_launch(
        stage1: &mut StageRuntime,
        vocab_size: usize,
        row_offset: usize,
        reqs: &[&GpuRowSampleRequest],
        reset_mailbox: bool,
    ) -> Result<()> {
        let (has_grammar, need_logprobs) =
            Self::gpu_sample_upload_inputs(stage1, vocab_size, reqs, reset_mailbox)?;
        Self::gpu_sample_launch_and_d2h(
            stage1,
            vocab_size,
            row_offset,
            reqs.len(),
            has_grammar,
            need_logprobs,
        )
    }

    /// Synchronize `stage1.compute_stream`, validate the sticky device mailbox, and collect `n`
    /// GPU-sampled rows queued by `gpu_sample_contiguous_rows_launch`.
    fn gpu_sample_contiguous_rows_collect(
        stage1: &mut StageRuntime,
        n: usize,
    ) -> Result<Vec<GpuSampledRow>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        stage1.compute_stream.sync()?;
        let gs = stage1.step_bufs.gpu_sample.as_ref().ok_or_else(|| {
            VegaError::Internal("Stage 1 gpu_sample buffers missing".into())
        })?;
        let mbox = gs.h_mbox.as_slice()[0];
        check_status("gpu_sample_device_mailbox", mbox as i32)?;

        let h_out = gs.h_out_slab.as_slice();
        let need_lp = gs.last_need_logprobs;
        let want_vstats = gs.extras.last_verify_stats;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let tok = u32::from_le_bytes(
                h_out[GPU_SAMPLE_OFF_OUT_TOKENS + i * 4..GPU_SAMPLE_OFF_OUT_TOKENS + (i + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            let lp = if need_lp {
                f32::from_le_bytes(
                    h_out[GPU_SAMPLE_OFF_OUT_LOGPROBS + i * 4
                        ..GPU_SAMPLE_OFF_OUT_LOGPROBS + (i + 1) * 4]
                        .try_into()
                        .unwrap(),
                )
            } else {
                0.0f32
            };
            let verify_stats = if want_vstats {
                let off = GPU_SAMPLE_OFF_OUT_VSTATS + i * VegaSpecVerifyStats::BYTES;
                let raw = VegaSpecVerifyStats::from_le_bytes(
                    h_out[off..off + VegaSpecVerifyStats::BYTES]
                        .try_into()
                        .unwrap(),
                );
                GpuVerifyStats::from_ffi(&raw)
            } else {
                None
            };
            out.push(GpuSampledRow {
                token_id: TokenId::new(tok),
                logprob: lp,
                verify_stats,
            });
        }
        Ok(out)
    }

    /// Run 64-block/row parallel `vegart_gpu_sample_batch_fast` directly on Stage 1's device
    /// `logits_out[row_offset..]` using pinned async H2D/D2H and ONE single stream sync!
    fn gpu_sample_contiguous_rows(
        stage1: &mut StageRuntime,
        vocab_size: usize,
        row_offset: usize,
        reqs: &[&GpuRowSampleRequest],
        reset_mailbox: bool,
    ) -> Result<Vec<GpuSampledRow>> {
        Self::gpu_sample_contiguous_rows_launch(
            stage1,
            vocab_size,
            row_offset,
            reqs,
            reset_mailbox,
        )?;
        Self::gpu_sample_contiguous_rows_collect(stage1, reqs.len())
    }

    fn save_or_restore_stage_backup(
        rt: &mut StageRuntime,
        slot: SlotId,
        hw_page: u32,
        is_restore: bool,
    ) -> Result<()> {
        let s_idx = usize::from(slot.as_u16());
        let gdn_bak_ptr = unsafe {
            rt.replay
                .gdn_backup
                .as_mut_device_ptr()
                .add(s_idx * rt.gdn_bytes_per_slot)
        };
        let (ple_bak_ptr, ple_bytes) = if let (Some(_), Some(ple_bak)) =
            (rt.ple_slot_hist.as_ref(), rt.replay.ple_hist_backup.as_mut())
        {
            (
                unsafe { ple_bak.as_mut_device_ptr().add(s_idx * PLE_HIST_BYTES) },
                PLE_HIST_BYTES,
            )
        } else {
            (std::ptr::null_mut(), 0usize)
        };
        let tail_elems = rt.qsa_layers * 3 * QSA_IDX_DIM;
        let tail_bytes = tail_elems * std::mem::size_of::<f32>();
        let tails_bak_ptr = unsafe {
            rt.replay
                .qsa_tails_backup
                .as_mut_device_ptr()
                .add(s_idx * tail_elems)
        };
        let dead_elems = rt.qsa_layers * QSA_IDX_DIM;
        let dead_bytes = dead_elems * std::mem::size_of::<f32>();
        let dead_bak_ptr = unsafe {
            rt.replay
                .qsa_dead_backup
                .as_mut_device_ptr()
                .add(s_idx * dead_elems)
        };
        let idx_bak_ptr = unsafe {
            rt.replay
                .tail_idx_backup
                .as_mut_device_ptr()
                .add(s_idx * dead_elems)
        };
        let ctx_ptr: *const c_void = (&rt.ctx as *const VegaStageContext).cast();
        // SAFETY: Single fused `uint4` HBM2 compute kernel replacing 4 SDMA `hipMemcpyAsync(D2D)`
        // calls + 1 `idx_page` launch (~0.15 ms @ ~800 GB/s vs ~1.5 ms SDMA, zero engine handoffs!).
        let rc = unsafe {
            vegart_stage_backup_slot_state(
                ctx_ptr,
                slot.as_u16(),
                hw_page,
                gdn_bak_ptr.cast(),
                rt.gdn_bytes_per_slot,
                ple_bak_ptr.cast(),
                ple_bytes,
                tails_bak_ptr.cast(),
                tail_bytes,
                dead_bak_ptr.cast(),
                dead_bytes,
                idx_bak_ptr.cast(),
                i32::from(is_restore),
                rt.compute_stream.raw(),
            )
        };
        check_status("vegart_stage_backup_slot_state", rc)
    }

    fn save_or_restore_slot_backup(
        st: &mut HipState,
        slot: SlotId,
        hw_page: u32,
        is_restore: bool,
    ) -> Result<()> {
        Self::save_or_restore_stage_backup(&mut st.stage0, slot, hw_page, is_restore)?;
        Self::save_or_restore_stage_backup(&mut st.stage1, slot, hw_page, is_restore)
    }

    /// Execute any deferred Stage 0 ReplaySSM rollbacks FIFO on `stage0.compute_stream`.
    /// When `sync == false`, work stays queued asynchronously ahead of the next Stage 0 launch.
    fn flush_pending_stage0_rollbacks(st: &mut HipState, sync: bool) -> Result<()> {
        if sync && st.park_copy_pending[0] {
            // A checkpoint park copy (D2D on the compute stream) must land before any slot-state
            // access through a copy stream.
            st.stage0.compute_stream.sync()?;
            st.park_copy_pending[0] = false;
        }
        if st.pending_stage0_rollbacks.is_empty() {
            if sync
                && (st.stage0_async_work_pending
                    || st.stage0.bank_h2d_pending[0]
                    || st.stage0.bank_h2d_pending[1]
                    || st.stage0.rollback_pt_pending)
            {
                st.stage0.compute_stream.sync()?;
                st.stage0_async_work_pending = false;
                st.stage0.bank_h2d_pending = [false, false];
                st.stage0.rollback_pt_pending = false;
            }
            return Ok(());
        }
        if st.stage0.rollback_pt_pending {
            // Wait only for prior `pinned_meta.rollback_pt` H2D read completion (recorded BEFORE replay!).
            st.stage0.rollback_pt_done.sync()?;
            st.stage0.rollback_pt_pending = false;
        }
        let queued = std::mem::take(&mut st.pending_stage0_rollbacks);
        let mut pt_cursor = 0usize;
        for rb in queued {
            Self::save_or_restore_stage_backup(&mut st.stage0, rb.slot_id, rb.backup_idx_page, true)?;
            let pt_dev = upload_rollback_pt_packed(&mut st.stage0, &rb.page_table, &mut pt_cursor)?;
            let ctx_ptr: *const c_void = (&st.stage0.ctx as *const VegaStageContext).cast();
            // SAFETY: Valid Stage 0 context, slot ID, ReplaySSM bank offset, and device page table.
            let rc = unsafe {
                vegart_stage_replay_rollback(
                    ctx_ptr,
                    rb.slot_id.as_u16(),
                    rb.replay_tok_lo,
                    rb.n_keep,
                    rb.start_pos,
                    rb.mrope_delta,
                    pt_dev,
                    rb.page_table.len() as u32,
                    st.stage0.compute_stream.raw(),
                )
            };
            check_status("vegart_stage_replay_rollback(deferred_s0)", rc)?;
        }
        if sync {
            st.stage0.compute_stream.sync()?;
            st.stage0_async_work_pending = false;
            st.stage0.bank_h2d_pending = [false, false];
            st.stage0.rollback_pt_pending = false;
        } else {
            st.stage0.rollback_pt_done.record(&st.stage0.compute_stream)?;
            st.stage0.rollback_pt_pending = true;
            st.stage0_async_work_pending = true;
        }
        Ok(())
    }

    /// Execute any deferred Stage 1 ReplaySSM rollbacks FIFO on `stage1.compute_stream`
    /// (hidden behind Stage 0 compute instead of blocking `df2_draft`!).
    fn flush_pending_stage1_rollbacks(st: &mut HipState, sync: bool) -> Result<()> {
        if sync && st.park_copy_pending[1] {
            st.stage1.compute_stream.sync()?;
            st.park_copy_pending[1] = false;
        }
        if st.pending_stage1_rollbacks.is_empty() {
            if sync && st.stage1_rollback_pt_in_flight {
                st.stage1.compute_stream.sync()?;
                st.stage1_rollback_pt_in_flight = false;
            }
            return Ok(());
        }
        if st.stage1_rollback_pt_in_flight {
            // Wait only for prior `pinned_meta.rollback_pt` H2D read completion (recorded BEFORE replay!).
            st.stage1.link_h2d_done.sync()?;
            st.stage1_rollback_pt_in_flight = false;
        }
        let queued = std::mem::take(&mut st.pending_stage1_rollbacks);
        let mut pt_cursor = 0usize;
        for rb in queued {
            Self::save_or_restore_stage_backup(&mut st.stage1, rb.slot_id, rb.backup_idx_page, true)?;
            let pt_dev = upload_rollback_pt_packed(&mut st.stage1, &rb.page_table, &mut pt_cursor)?;
            let ctx_ptr: *const c_void = (&st.stage1.ctx as *const VegaStageContext).cast();
            // SAFETY: Valid Stage 1 context, slot ID, ReplaySSM bank offset, and device page table.
            let rc = unsafe {
                vegart_stage_replay_rollback(
                    ctx_ptr,
                    rb.slot_id.as_u16(),
                    rb.replay_tok_lo,
                    rb.n_keep,
                    rb.start_pos,
                    rb.mrope_delta,
                    pt_dev,
                    rb.page_table.len() as u32,
                    st.stage1.compute_stream.raw(),
                )
            };
            check_status("vegart_stage_replay_rollback(deferred_s1)", rc)?;
        }
        if sync {
            st.stage1.compute_stream.sync()?;
            st.stage1_rollback_pt_in_flight = false;
        } else {
            st.stage1.link_h2d_done.record(&st.stage1.compute_stream)?;
            st.stage1_rollback_pt_in_flight = true;
        }
        Ok(())
    }

    /// Stage 1 prep for a bounced decode group on `stage1.compute_stream`: flush deferred Stage 1
    /// rollbacks, save the pre-step Stage 1 backups, then upload step metadata + GPU sampler
    /// inputs, or just the H2D copies of inputs pre-staged by `prestage_decode_stage1`. Returns
    /// `(has_grammar_mask, need_logprobs)` for the sampler launch.
    fn prep_decode_stage1_inputs(
        st: &mut HipState,
        pending0: &HipStage0Pending,
        bank: usize,
        vocab_size: usize,
    ) -> Result<(bool, bool)> {
        Self::flush_pending_stage1_rollbacks(st, false)?;
        for d in &pending0.inputs {
            let s_idx = usize::from(d.slot_id.as_u16());
            if let Some(ref pv) = st.bank_verify[bank][s_idx] {
                let hw_page = pv.backup_idx_page;
                Self::save_or_restore_stage_backup(&mut st.stage1, d.slot_id, hw_page, false)?;
            }
        }
        if let Some(pre) = pending0.stage1_prestaged {
            h2d_step_meta_pinned_bank(&mut st.stage1, STAGE1_PRESTAGE_META_BANK, pre.meta_bytes)?;
            Self::gpu_sample_upload_staged(&mut st.stage1, pre.sampler)?;
            // Fence the staging slabs' H2D reads before the next pre-stage overwrites them.
            st.stage1.bank_h2d_done[STAGE1_PRESTAGE_META_BANK].record(&st.stage1.compute_stream)?;
            st.stage1.bank_h2d_pending[STAGE1_PRESTAGE_META_BANK] = true;
            st.stats.decode_stage1_prestage_used += 1;
            return Ok((false, pre.sampler.any_logprobs));
        }
        upload_step_meta_pinned(
            &mut st.stage1,
            &pending0.seq_offsets,
            &pending0.seq_pos,
            &pending0.slot_ids,
            &pending0.compute_final_logits,
            &pending0.output_row_indices,
            &pending0.page_table,
            &pending0.pt_offsets,
            &pending0.token_ids,
        )?;
        if !pending0.all_decode_gpu {
            return Ok((false, false));
        }
        let mut flat_reqs: Vec<&GpuRowSampleRequest> = Vec::with_capacity(pending0.token_ids.len());
        for d in &pending0.inputs {
            if let Some(ref reqs) = d.gpu_sample_rows {
                flat_reqs.extend(reqs.iter());
            }
        }
        Self::gpu_sample_upload_inputs(&mut st.stage1, vocab_size, &flat_reqs, false)
    }

    fn snapshot_slot_gdn_inner(
        st: &mut HipState,
        slot: SlotId,
        gdn_snapshot_bytes: usize,
    ) -> Result<Vec<u8>> {
        let b0 = st.stage0.gdn_bytes_per_slot;
        let b1 = st.stage1.gdn_bytes_per_slot;
        let s_idx = usize::from(slot.as_u16());
        let bounce_base = st.pinned_bounce.as_mut_ptr();

        // Queue ALL Stage 0 and Stage 1 D2H transfers asynchronously into disjoint slices of
        // `pinned_bounce` so both GPUs DMA over PCIe simultaneously (2 syncs total instead of 7!).
        let rc0 = unsafe {
            vegart_gdn_snapshot_d2h(
                StageId::Stage0.device_ordinal(),
                st.stage0.gdn_slot_states.as_device_ptr().cast(),
                slot.as_u16(),
                bounce_base.cast(),
                b0,
                st.stage0.copy_d2h_stream.raw(),
            )
        };
        check_status("vegart_gdn_snapshot_d2h(0)", rc0)?;

        let rc1 = unsafe {
            vegart_gdn_snapshot_d2h(
                StageId::Stage1.device_ordinal(),
                st.stage1.gdn_slot_states.as_device_ptr().cast(),
                slot.as_u16(),
                bounce_base.add(b0).cast(),
                b1,
                st.stage1.copy_d2h_stream.raw(),
            )
        };
        check_status("vegart_gdn_snapshot_d2h(1)", rc1)?;

        let mut tail_off = b0 + b1;
        if let Some(ref ple_hist) = st.stage0.ple_slot_hist {
            if tail_off + PLE_HIST_BYTES <= gdn_snapshot_bytes {
                let rc = unsafe {
                    vegart_gdn_snapshot_d2h(
                        StageId::Stage0.device_ordinal(),
                        ple_hist.as_device_ptr().cast(),
                        slot.as_u16(),
                        bounce_base.add(tail_off).cast(),
                        PLE_HIST_BYTES,
                        st.stage0.copy_d2h_stream.raw(),
                    )
                };
                check_status("ple_hist_snapshot_d2h", rc)?;
            }
        }
        tail_off += PLE_HIST_BYTES;

        let prev_off = tail_off;
        tail_off += PLE_PREV_TOK_BYTES;

        for rt in [&st.stage0, &st.stage1] {
            let tail_bytes = rt.qsa_layers * 3 * 128 * std::mem::size_of::<f32>();
            let dead_bytes = rt.qsa_layers * 128 * std::mem::size_of::<f32>();
            if tail_off + tail_bytes + dead_bytes <= gdn_snapshot_bytes {
                let rc_t = unsafe {
                    vegart_gdn_snapshot_d2h(
                        rt.stage.device_ordinal(),
                        rt.qsa_idx_tails.as_device_ptr().cast(),
                        slot.as_u16(),
                        bounce_base.add(tail_off).cast(),
                        tail_bytes,
                        rt.copy_d2h_stream.raw(),
                    )
                };
                check_status("qsa_idx_tails_snapshot_d2h", rc_t)?;
                tail_off += tail_bytes;

                let rc_d = unsafe {
                    vegart_gdn_snapshot_d2h(
                        rt.stage.device_ordinal(),
                        rt.qsa_idx_dead.as_device_ptr().cast(),
                        slot.as_u16(),
                        bounce_base.add(tail_off).cast(),
                        dead_bytes,
                        rt.copy_d2h_stream.raw(),
                    )
                };
                check_status("qsa_idx_dead_snapshot_d2h", rc_d)?;
                tail_off += dead_bytes;
            }
        }

        // Wait for both GPUs' parallel PCIe D2H transfers once.
        st.stage0.copy_d2h_stream.sync()?;
        st.stage1.copy_d2h_stream.sync()?;

        let bounce = st.pinned_bounce.as_mut_slice();
        if prev_off + PLE_PREV_TOK_BYTES <= gdn_snapshot_bytes {
            let prev = st.slot_prev_tokens[s_idx];
            bounce[prev_off..prev_off + 4].copy_from_slice(&prev[0].to_le_bytes());
            bounce[prev_off + 4..prev_off + 8].copy_from_slice(&prev[1].to_le_bytes());
        }
        if tail_off < gdn_snapshot_bytes {
            bounce[tail_off..gdn_snapshot_bytes].fill(0);
        }

        // Parallel 4-thread copy out of pinned bounce into recycled pre-faulted Vec (avoids
        // 28,800 Linux minor page faults + single-threaded copy latency on RequestEnd checkpoints!).
        let src = &bounce[..gdn_snapshot_bytes];
        let out = if let Some(mut recycled) = vegart_core::buf_pool::take_recycled_buf(gdn_snapshot_bytes) {
            parallel_copy_slice(&mut recycled[..gdn_snapshot_bytes], src);
            recycled
        } else {
            let mut out = Vec::<u8>::with_capacity(gdn_snapshot_bytes);
            let spare = &mut out.spare_capacity_mut()[..gdn_snapshot_bytes];
            if gdn_snapshot_bytes >= 1024 * 1024 {
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get().clamp(1, 4))
                    .unwrap_or(4);
                let chunk = gdn_snapshot_bytes.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (dst_c, src_c) in spare.chunks_mut(chunk).zip(src.chunks(chunk)) {
                        s.spawn(move || {
                            // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, disjoint non-overlapping slices.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    src_c.as_ptr(),
                                    dst_c.as_mut_ptr().cast::<u8>(),
                                    src_c.len(),
                                );
                            }
                        });
                    }
                });
            } else {
                // SAFETY: Disjoint slices of exact length `gdn_snapshot_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        spare.as_mut_ptr().cast::<u8>(),
                        gdn_snapshot_bytes,
                    );
                }
            }
            // SAFETY: Every byte in `0..gdn_snapshot_bytes` was initialized above.
            unsafe {
                out.set_len(gdn_snapshot_bytes);
            }
            out
        };

        st.stats.gdn_d2h_bytes += (b0 + b1) as u64;
        Ok(out)
    }

    fn snapshot_slot_taps_inner(
        st: &mut HipState,
        slot: SlotId,
        tap_snapshot_bytes: usize,
    ) -> Result<Vec<u8>> {
        let b0 = st.stage0.tap_bytes_per_slot;
        let b1 = st.stage1.tap_bytes_per_slot;
        let bounce_base = st.pinned_bounce.as_mut_ptr();

        let rc0 = unsafe {
            vegart_gdn_snapshot_d2h(
                StageId::Stage0.device_ordinal(),
                st.stage0.tap_slot_rings.as_device_ptr().cast(),
                slot.as_u16(),
                bounce_base.cast(),
                b0,
                st.stage0.copy_d2h_stream.raw(),
            )
        };
        check_status("tap_snapshot_d2h(0)", rc0)?;

        let rc1 = unsafe {
            vegart_gdn_snapshot_d2h(
                StageId::Stage1.device_ordinal(),
                st.stage1.tap_slot_rings.as_device_ptr().cast(),
                slot.as_u16(),
                bounce_base.add(b0).cast(),
                b1,
                st.stage1.copy_d2h_stream.raw(),
            )
        };
        check_status("tap_snapshot_d2h(1)", rc1)?;

        st.stage0.copy_d2h_stream.sync()?;
        st.stage1.copy_d2h_stream.sync()?;

        let mut out = Vec::with_capacity(tap_snapshot_bytes);
        out.extend_from_slice(&st.pinned_bounce.as_slice()[..tap_snapshot_bytes]);
        Ok(out)
    }
}

impl HipStageBackend {
    /// Drop any hoisted Stage 0 backup: called first by every entry point that can change Stage 0
    /// slot state, KV pages, or the backup buffers (see `backup_hoist`).
    fn invalidate_s0_hoist(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.s0_hoist.invalidate();
        }
    }
}

impl StageBackend for HipStageBackend {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_slots(&self) -> u16 {
        self.max_slots
    }

    fn l1_block_capacity(&self) -> u32 {
        self.l1_block_capacity
    }

    fn kv_block_bytes_stage(&self, stage: StageId) -> usize {
        self.kv_block_bytes[stage.index()]
    }

    fn idx_page_bytes(&self) -> usize {
        self.idx_page_bytes
    }

    fn gdn_snapshot_bytes(&self) -> usize {
        self.gdn_snapshot_bytes
    }

    fn tap_snapshot_bytes(&self) -> usize {
        self.tap_snapshot_bytes
    }

    fn quiesce(&self) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        // SAFETY: Synchronizes all streams on GPU 0 and GPU 1 before caller recycles pins/slots.
        let rc0 = unsafe { vegart_stage_quiesce(StageId::Stage0.device_ordinal()) };
        let rc1 = unsafe { vegart_stage_quiesce(StageId::Stage1.device_ordinal()) };
        st.bank_stage0_in_flight = [None, None];
        st.bank_stage1_in_flight = [None, None];
        for bank_v in &mut st.bank_verify {
            bank_v.fill(None);
        }
        st.solo_pw2_a_meta.fill(None);
        st.pending_verify.fill(None);
        st.pending_stage0_rollbacks.clear();
        st.pending_stage1_rollbacks.clear();
        st.stage0_async_work_pending = false;
        st.stage0.bank_h2d_pending = [false, false];
        st.stage0.rollback_pt_pending = false;
        st.stage1_rollback_pt_in_flight = false;
        st.park_copy_pending = [false, false];
        if let Some(tel) = st.decode_telemetry.as_mut() {
            tel.stage0_armed = [None, None];
            tel.stage1_armed = [None, None];
        }
        st.stats.quiesce_calls += 1;
        check_status("vegart_stage_quiesce(0)", rc0)?;
        check_status("vegart_stage_quiesce(1)", rc1)?;
        Ok(())
    }

    fn execute_prefill_batch(
        &self,
        slices: &[SeqExecutionSlice],
    ) -> Result<Vec<PrefillStepOutput>> {
        self.invalidate_s0_hoist();
        self.ensure_no_prefill_lane("execute_prefill_batch")?;
        if Self::coalesced_prefill_eligible(slices) {
            return self.run_coalesced_prefill(slices);
        }
        let (_dec, pf) = self.run_unified_step(VEGA_BATCH_PREFILL, &[], slices)?;
        Ok(pf)
    }

    fn execute_decode_batch(&self, inputs: &[DecodeSeqInput]) -> Result<Vec<DecodeSeqOutput>> {
        self.invalidate_s0_hoist();
        self.ensure_no_prefill_lane("execute_decode_batch")?;
        let (dec, _pf) = self.run_unified_step(VEGA_BATCH_DECODE, inputs, &[])?;
        Ok(dec)
    }

    fn execute_mixed_batch(&self, batch: &MixedBatchInput) -> Result<MixedBatchOutput> {
        self.invalidate_s0_hoist();
        self.ensure_no_prefill_lane("execute_mixed_batch")?;
        let (decode_outputs, prefill_outputs) = self.run_unified_step(
            VEGA_BATCH_MIXED,
            &batch.decode_slices,
            &batch.prefill_slices,
        )?;
        Ok(MixedBatchOutput {
            decode_outputs,
            prefill_outputs,
        })
    }

    fn draft_dflash2_batch(&self, req: &DraftBatchInput) -> Result<DraftBatchOutput> {
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        st.stats.draft_passes += 1;

        let Some(ref mut df2) = st.dflash2 else {
            // No DFlash2 pack attached: return empty drafts cleanly so caller falls back to target decode.
            st.stats.cold_tap_drafts += req.slots.len() as u64;
            let results = req
                .slots
                .iter()
                .map(|s| DraftSlotResult {
                    seq_id: s.seq_id,
                    draft_tokens: Vec::new(),
                    used_warm_taps: false,
                    proposals: None,
                })
                .collect();
            return Ok(DraftBatchOutput { results });
        };

        let ns = req.slots.len();
        if ns == 0 {
            return Ok(DraftBatchOutput { results: Vec::new() });
        }
        let max_draft = req
            .slots
            .iter()
            .map(|s| s.draft_tokens.min(DFLASH2_MAX_DRAFT))
            .max()
            .unwrap_or(0);
        if max_draft == 0 {
            let results = req
                .slots
                .iter()
                .map(|s| DraftSlotResult {
                    seq_id: s.seq_id,
                    draft_tokens: Vec::new(),
                    used_warm_taps: true,
                    proposals: None,
                })
                .collect();
            return Ok(DraftBatchOutput { results });
        }

        let req_counts: Vec<u32> = req
            .slots
            .iter()
            .map(|s| s.draft_tokens.min(DFLASH2_MAX_DRAFT) as u32)
            .collect();
        let slot_ids: Vec<u16> = req.slots.iter().map(|s| s.slot_id.as_u16()).collect();
        let seeds: Vec<u32> = req.slots.iter().map(|s| s.seed_token.as_u32()).collect();
        let pos: Vec<u32> = req.slots.iter().map(|s| s.next_pos as u32).collect();
        let temps: Vec<f32> = req.slots.iter().map(|s| s.temperature).collect();
        let top_ps: Vec<f32> = req.slots.iter().map(|s| s.top_p).collect();
        let top_ks: Vec<u32> = req.slots.iter().map(|s| s.top_k).collect();
        let rng_seeds: Vec<u64> = req.slots.iter().map(|s| s.philox_seed).collect();
        let any_stochastic = temps.iter().any(|&t| t > 0.0);
        let mut out_counts = vec![0u32; ns];

        let desc = VegaDFlash2DraftDesc {
            abi_version: VEGART_FFI_ABI_VERSION,
            struct_size: std::mem::size_of::<VegaDFlash2DraftDesc>() as u32,
            num_slots: ns as u32,
            max_draft_tokens_per_slot: max_draft as u32,
            draft_tokens_per_slot: req_counts.as_ptr(),
            slot_ids: slot_ids.as_ptr(),
            seed_tokens: seeds.as_ptr(),
            next_positions: pos.as_ptr(),
            rng_seeds: rng_seeds.as_ptr(),
            tap_rings: st.stage1.tap_slot_rings.as_device_ptr().cast(),
            out_draft_tokens: df2.out_draft_tokens_dev.as_mut_device_ptr(),
            out_draft_counts: out_counts.as_mut_ptr(),
            out_draft_probs: std::ptr::null_mut(),
            temperatures: temps.as_ptr(),
            top_ps: top_ps.as_ptr(),
            top_ks: top_ks.as_ptr(),
            out_draft_q_toks: df2.out_draft_q_toks_dev.as_mut_device_ptr(),
            out_draft_q_probs: df2.out_draft_q_probs_dev.as_mut_device_ptr(),
        };

        let t_df0 = if profile_enabled() { Some(Instant::now()) } else { None };
        let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(df2_draft)", rc_d1)?;
        if let Some(tel) = st.decode_telemetry.as_mut() {
            tel.draft[0].record(&st.stage1.compute_stream)?;
        }

        // Allow `VEGART_DF2_PROFILE_ONCE=1` to run ungraphed ONCE at `ns==1, draft==7, pos>=48`
        // so `Df2PhaseTimer` emits the 5-phase breakdown while every subsequent call stays graphed!
        let profile_once_bypass = {
            static ENABLED: OnceLock<bool> = OnceLock::new();
            static FIRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            let en = *ENABLED.get_or_init(|| {
                std::env::var("VEGART_DF2_PROFILE_ONCE").ok().as_deref() == Some("1")
            });
            en && ns == 1
                && max_draft == 7
                && pos.first().copied().unwrap_or(0) >= 48
                && !FIRED.swap(true, Ordering::Relaxed)
        };
        let can_graph = self.enable_hip_graphs
            && !profile_once_bypass
            && ns <= 4
            && req_counts.iter().all(|&c| c == max_draft as u32);
        let mut draft_graph_warm = true;
        if can_graph {
            let mut n_splits: u32 = 1;
            let df2_ctx_ptr: *const c_void = (&df2.ctx as *const VegaDFlash2Context).cast();
            // SAFETY: Uploads the 152 B `Df2SlotBatchArgs` (slots, anchors, sampling params)
            // asynchronously from pinned staging into the scratch header read by the graph.
            let rc_up = unsafe {
                vegart_dflash2_upload_draft_graph_args(
                    df2_ctx_ptr,
                    ns as u32,
                    slot_ids.as_ptr(),
                    seeds.as_ptr(),
                    pos.as_ptr(),
                    temps.as_ptr(),
                    top_ps.as_ptr(),
                    top_ks.as_ptr(),
                    rng_seeds.as_ptr(),
                    df2.h_graph_args.as_mut_ptr().cast(),
                    &mut n_splits,
                    st.stage1.compute_stream.raw(),
                )
            };
            check_status("vegart_dflash2_upload_draft_graph_args", rc_up)?;

            let out_ptr = df2.out_draft_tokens_dev.as_mut_device_ptr();
            let q_tok_ptr = df2.out_draft_q_toks_dev.as_mut_device_ptr();
            let q_prob_ptr = df2.out_draft_q_probs_dev.as_mut_device_ptr();
            let gkey = GraphKey::new(
                StageId::Stage1,
                ((ns as u32) << 16) | ((max_draft as u32) << 8) | n_splits,
                false,
                0,
            );
            draft_graph_warm = df2.graph_cache.contains(gkey);
            if st.prefill_lane.is_some() && !draft_graph_warm {
                // First-ever capture while a gap-filling prefill is queued on GPU 1 drains it once.
                st.stage1.compute_stream.sync()?;
            }
            let s1_stream = &st.stage1.compute_stream;
            df2.graph_cache.replay_or_capture(gkey, s1_stream, |stream| {
                // SAFETY: Pure GPU-side DFlash2 pass reading device-resident args from scratch header.
                let rc_b = unsafe {
                    vegart_dflash2_draft_batch_graph_body(
                        df2_ctx_ptr,
                        ns as u32,
                        max_draft as u32,
                        n_splits,
                        out_ptr,
                        q_tok_ptr,
                        q_prob_ptr,
                        stream.raw(),
                    )
                };
                check_status("vegart_dflash2_draft_batch_graph_body", rc_b)
            })?;
            out_counts.fill(max_draft as u32);
        } else {
            // SAFETY: Valid Stage 1 DFlash2 context, host slot metadata arrays, and pre-allocated output buf.
            let rc = unsafe {
                vegart_dflash2_draft_batch(
                    (&df2.ctx as *const VegaDFlash2Context).cast(),
                    &desc,
                    st.stage1.compute_stream.raw(),
                )
            };
            check_status("vegart_dflash2_draft_batch", rc)?;
        }

        if let Some(tel) = st.decode_telemetry.as_mut() {
            tel.draft[1].record(&st.stage1.compute_stream)?;
        }

        let n_out = ns * max_draft;
        let n_q = if any_stochastic { n_out * DRAFT_PROPOSAL_WIDTH } else { 0 };
        let use_pinned = n_out <= df2.h_out_draft_tokens.len();
        let mut h_toks_fallback = Vec::new();
        let mut h_q_toks_fallback = Vec::new();
        let mut h_q_probs_fallback = Vec::new();
        if use_pinned {
            // Queue pinned D2H directly on `stage1.compute_stream` so draft + download completes in ONE sync!
            let rc_d2h = unsafe {
                vegart_memcpy_async(
                    df2.h_out_draft_tokens.as_mut_ptr().cast(),
                    df2.out_draft_tokens_dev.as_device_ptr().cast(),
                    n_out * std::mem::size_of::<u32>(),
                    VEGA_MEMCPY_D2H,
                    st.stage1.compute_stream.raw(),
                )
            };
            check_status("vegart_memcpy_async(df2_draft_d2h)", rc_d2h)?;
            if n_q > 0 {
                let rc_qt = unsafe {
                    vegart_memcpy_async(
                        df2.h_out_draft_q_toks.as_mut_ptr().cast(),
                        df2.out_draft_q_toks_dev.as_device_ptr().cast(),
                        n_q * std::mem::size_of::<u32>(),
                        VEGA_MEMCPY_D2H,
                        st.stage1.compute_stream.raw(),
                    )
                };
                check_status("vegart_memcpy_async(df2_q_toks_d2h)", rc_qt)?;
                let rc_qp = unsafe {
                    vegart_memcpy_async(
                        df2.h_out_draft_q_probs.as_mut_ptr().cast(),
                        df2.out_draft_q_probs_dev.as_device_ptr().cast(),
                        n_q * std::mem::size_of::<f32>(),
                        VEGA_MEMCPY_D2H,
                        st.stage1.compute_stream.raw(),
                    )
                };
                check_status("vegart_memcpy_async(df2_q_probs_d2h)", rc_qp)?;
            }
            st.stage1.compute_stream.sync()?;
        } else {
            st.stage1.compute_stream.sync()?;
            h_toks_fallback.resize(n_out, 0u32);
            download_slice_sync(
                &df2.out_draft_tokens_dev,
                &mut h_toks_fallback,
                &st.stage1.copy_d2h_stream,
            )?;
            if n_q > 0 {
                h_q_toks_fallback.resize(n_q, 0u32);
                h_q_probs_fallback.resize(n_q, 0f32);
                download_slice_sync(
                    &df2.out_draft_q_toks_dev,
                    &mut h_q_toks_fallback,
                    &st.stage1.copy_d2h_stream,
                )?;
                download_slice_sync(
                    &df2.out_draft_q_probs_dev,
                    &mut h_q_probs_fallback,
                    &st.stage1.copy_d2h_stream,
                )?;
            }
        }
        // `stage1.compute_stream` was synced above, so the draft pair is complete. Graph captures
        // (first call per shape) are skipped as they include host-side instantiation.
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| draft_graph_warm) {
            if let Some(ms) = tel.draft[1].elapsed_ms_since(&tel.draft[0]) {
                tel.timings.record_dflash2_draft(f64::from(ms));
            }
        }
        let (h_toks, h_q_toks, h_q_probs): (&[u32], &[u32], &[f32]) = if use_pinned {
            (
                &df2.h_out_draft_tokens.as_slice()[..n_out],
                &df2.h_out_draft_q_toks.as_slice()[..n_q],
                &df2.h_out_draft_q_probs.as_slice()[..n_q],
            )
        } else {
            (&h_toks_fallback, &h_q_toks_fallback, &h_q_probs_fallback)
        };
        if let Some(t0) = t_df0 {
            eprintln!(
                "[VEGART_PROFILE] df2_draft slots={} max_draft={} graphed={} total={:.2}ms",
                ns,
                max_draft,
                u8::from(can_graph),
                t0.elapsed().as_secs_f64() * 1e3,
            );
        }

        st.stats.warm_tap_drafts += ns as u64;
        let results = req
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let cnt = (out_counts[i] as usize).min(s.draft_tokens).min(max_draft);
                let toks = h_toks[i * max_draft..i * max_draft + cnt]
                    .iter()
                    .map(|&t| TokenId::new(t))
                    .collect();
                let proposals = (s.temperature > 0.0).then(|| {
                    (0..cnt)
                        .map(|p| {
                            let base = (i * max_draft + p) * DRAFT_PROPOSAL_WIDTH;
                            let end = base + DRAFT_PROPOSAL_WIDTH;
                            DraftProposal {
                                tokens: h_q_toks[base..end].try_into().unwrap(),
                                probs: h_q_probs[base..end].try_into().unwrap(),
                            }
                        })
                        .collect()
                });
                DraftSlotResult {
                    seq_id: s.seq_id,
                    draft_tokens: toks,
                    used_warm_taps: true,
                    proposals,
                }
            })
            .collect();
        Ok(DraftBatchOutput { results })
    }

    fn reset_slot(&self, slot: SlotId) -> Result<()> {
        self.invalidate_s0_hoist();
        if slot.as_u16() >= self.max_slots {
            return Err(VegaError::InvalidLayout(format!(
                "slot {slot} >= max_slots {}",
                self.max_slots
            )));
        }
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        Self::reject_lane_slot(st, slot, "reset_slot")?;
        Self::flush_pending_stage0_rollbacks(st, true)?;
        Self::flush_pending_stage1_rollbacks(st, true)?;
        // Drain any prior async Stage 1 DFlash2 context update before `copy_h2d_stream` writes `stage0_tap_in`.
        st.stage1.compute_stream.sync()?;
        let s_idx = usize::from(slot.as_u16());
        st.slot_prev_tokens[s_idx] = [-1i32; 2];
        st.pending_verify[s_idx] = None;
        st.bank_verify[0][s_idx] = None;
        st.bank_verify[1][s_idx] = None;
        st.solo_pw2_a_meta[s_idx] = None;
        if let Some(ref mut df2) = st.dflash2 {
            df2.invalidate_slot(slot, &st.stage1.compute_stream)?;
        }
        if let Some(ref mut ple_hist) = st.stage0.ple_slot_hist {
            let rc_p = unsafe {
                vegart_memset_zero(
                    StageId::Stage0.device_ordinal(),
                    ple_hist.as_mut_device_ptr().add(s_idx * PLE_HIST_BYTES).cast(),
                    PLE_HIST_BYTES,
                )
            };
            check_status("vegart_memset_zero(ple_hist)", rc_p)?;
        }
        for rt in [&mut st.stage0, &mut st.stage1] {
            let gdn_off = s_idx * rt.gdn_bytes_per_slot;
            let tap_off = s_idx * rt.tap_bytes_per_slot;
            // SAFETY: Zeroes exclusively this slot's slice inside pre-allocated arenas.
            let rc1 = unsafe {
                vegart_memset_zero(
                    rt.stage.device_ordinal(),
                    rt.gdn_slot_states.as_mut_device_ptr().add(gdn_off).cast(),
                    rt.gdn_bytes_per_slot,
                )
            };
            check_status("vegart_memset_zero(gdn)", rc1)?;
            let rc2 = unsafe {
                vegart_memset_zero(
                    rt.stage.device_ordinal(),
                    rt.tap_slot_rings.as_mut_device_ptr().add(tap_off).cast(),
                    rt.tap_bytes_per_slot,
                )
            };
            check_status("vegart_memset_zero(tap)", rc2)?;
            let tail_elems = rt.qsa_layers * 3 * 128;
            let dead_elems = rt.qsa_layers * 128;
            let rc3 = unsafe {
                vegart_memset_zero(
                    rt.stage.device_ordinal(),
                    rt.qsa_idx_tails.as_mut_device_ptr().add(s_idx * tail_elems).cast(),
                    tail_elems * std::mem::size_of::<f32>(),
                )
            };
            check_status("vegart_memset_zero(idx_tails)", rc3)?;
            let rc4 = unsafe {
                vegart_memset_zero(
                    rt.stage.device_ordinal(),
                    rt.qsa_idx_dead.as_mut_device_ptr().add(s_idx * dead_elems).cast(),
                    dead_elems * std::mem::size_of::<f32>(),
                )
            };
            check_status("vegart_memset_zero(idx_dead)", rc4)?;
        }
        Ok(())
    }

    fn snapshot_slot_gdn(&self, slot: SlotId) -> Result<Vec<u8>> {
        if slot.as_u16() >= self.max_slots {
            return Err(VegaError::InvalidLayout(format!("slot {slot} out of bounds")));
        }
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        Self::reject_lane_slot(&st, slot, "snapshot_slot_gdn")?;
        Self::flush_pending_stage0_rollbacks(&mut st, true)?;
        Self::flush_pending_stage1_rollbacks(&mut st, true)?;
        Self::snapshot_slot_gdn_inner(&mut st, slot, self.gdn_snapshot_bytes)
    }

    fn restore_slot_gdn(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        self.invalidate_s0_hoist();
        if slot.as_u16() >= self.max_slots || data.len() != self.gdn_snapshot_bytes {
            return Err(VegaError::InvalidLayout(format!(
                "invalid GDN restore (slot={slot}, len={}, expected={})",
                data.len(),
                self.gdn_snapshot_bytes
            )));
        }
        let t_rg0 = if profile_enabled() { Some(Instant::now()) } else { None };
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st_ref = &mut *st;
        Self::reject_lane_slot(st_ref, slot, "restore_slot_gdn")?;
        Self::flush_pending_stage0_rollbacks(st_ref, true)?;
        Self::flush_pending_stage1_rollbacks(st_ref, true)?;
        // Drain any prior async Stage 1 DFlash2 context update before overwriting slot state.
        st_ref.stage1.compute_stream.sync()?;
        let b0 = st_ref.stage0.gdn_bytes_per_slot;
        let b1 = st_ref.stage1.gdn_bytes_per_slot;
        let s_idx = usize::from(slot.as_u16());

        // Pipeline the host copy into the pinned bounce with the H2D DMA, GDN_RESTORE_CHUNK at a
        // time: each piece's DMA overlaps the copy of the next, so only the last piece's DMA is
        // exposed (previously all of Stage 1's). Pieces are disjoint ranges of the bounce buffer.
        for stage in [StageId::Stage0, StageId::Stage1] {
            let (lo, len) = match stage {
                StageId::Stage0 => (0, b0),
                StageId::Stage1 => (b0, b1),
            };
            let mut off = 0usize;
            while off < len {
                let n = (len - off).min(GDN_RESTORE_CHUNK);
                let a = lo + off;
                parallel_copy_slice(
                    &mut st_ref.pinned_bounce.as_mut_slice()[a..a + n],
                    &data[a..a + n],
                );
                let rt = match stage {
                    StageId::Stage0 => &mut st_ref.stage0,
                    StageId::Stage1 => &mut st_ref.stage1,
                };
                let rc = unsafe {
                    vegart_gdn_restore_h2d_range(
                        stage.device_ordinal(),
                        rt.gdn_slot_states.as_mut_device_ptr().cast(),
                        slot.as_u16(),
                        len,
                        off,
                        st_ref.pinned_bounce.as_ptr().add(a).cast(),
                        n,
                        rt.copy_h2d_stream.raw(),
                    )
                };
                check_status("vegart_gdn_restore_h2d_range", rc)?;
                off += n;
            }
        }
        // The tail after the two GDN regions (PLE history, previous tokens, QSA indexer tails and
        // dead masks) is uploaded from the bounce buffer below, so it has to be staged there too:
        // otherwise those H2D copies send whatever an earlier copy (e.g. a KV promotion) left.
        let tail_lo = b0 + b1;
        if data.len() > tail_lo {
            st_ref.pinned_bounce.as_mut_slice()[tail_lo..data.len()].copy_from_slice(&data[tail_lo..]);
        }
        let t_rg_cp = t_rg0.map(|t| t.elapsed().as_secs_f64() * 1e3);
        let bounce_base = st_ref.pinned_bounce.as_ptr();

        let mut tail_off = tail_lo;
        if let Some(ref mut ple_hist) = st_ref.stage0.ple_slot_hist {
            if tail_off + PLE_HIST_BYTES <= data.len() {
                let rc = unsafe {
                    vegart_gdn_restore_h2d(
                        StageId::Stage0.device_ordinal(),
                        ple_hist.as_mut_device_ptr().cast(),
                        slot.as_u16(),
                        bounce_base.add(tail_off).cast(),
                        PLE_HIST_BYTES,
                        st_ref.stage0.copy_h2d_stream.raw(),
                    )
                };
                check_status("ple_hist_restore_h2d", rc)?;
            }
        }
        tail_off += PLE_HIST_BYTES;

        if tail_off + PLE_PREV_TOK_BYTES <= data.len() {
            let p0 = i32::from_le_bytes(data[tail_off..tail_off + 4].try_into().unwrap());
            let p1 = i32::from_le_bytes(data[tail_off + 4..tail_off + 8].try_into().unwrap());
            st_ref.slot_prev_tokens[s_idx] = [p0, p1];
        }
        tail_off += PLE_PREV_TOK_BYTES;

        for rt in [&mut st_ref.stage0, &mut st_ref.stage1] {
            let tail_bytes = rt.qsa_layers * 3 * 128 * std::mem::size_of::<f32>();
            let dead_bytes = rt.qsa_layers * 128 * std::mem::size_of::<f32>();
            if tail_off + tail_bytes + dead_bytes <= data.len() {
                let rc_t = unsafe {
                    vegart_gdn_restore_h2d(
                        rt.stage.device_ordinal(),
                        rt.qsa_idx_tails.as_mut_device_ptr().cast(),
                        slot.as_u16(),
                        bounce_base.add(tail_off).cast(),
                        tail_bytes,
                        rt.copy_h2d_stream.raw(),
                    )
                };
                check_status("qsa_idx_tails_restore_h2d", rc_t)?;
                tail_off += tail_bytes;

                let rc_d = unsafe {
                    vegart_gdn_restore_h2d(
                        rt.stage.device_ordinal(),
                        rt.qsa_idx_dead.as_mut_device_ptr().cast(),
                        slot.as_u16(),
                        bounce_base.add(tail_off).cast(),
                        dead_bytes,
                        rt.copy_h2d_stream.raw(),
                    )
                };
                check_status("qsa_idx_dead_restore_h2d", rc_d)?;
                tail_off += dead_bytes;
            }
        }

        st_ref.stage0.copy_h2d_stream.sync()?;
        st_ref.stage1.copy_h2d_stream.sync()?;

        st_ref.pending_verify[s_idx] = None;
        st_ref.bank_verify[0][s_idx] = None;
        st_ref.bank_verify[1][s_idx] = None;
        st_ref.solo_pw2_a_meta[s_idx] = None;
        if let Some(ref mut df2) = st_ref.dflash2 {
            df2.invalidate_slot(slot, &st_ref.stage1.compute_stream)?;
        }
        st_ref.stats.gdn_h2d_bytes += (b0 + b1) as u64;
        if let (Some(t0), Some(cp_ms)) = (t_rg0, t_rg_cp) {
            let tot_ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[VEGART_PROFILE] restore_gdn bytes={} memcpy={:.2}ms h2d={:.2}ms total={:.2}ms",
                data.len(),
                cp_ms,
                tot_ms - cp_ms,
                tot_ms
            );
        }
        Ok(())
    }

    fn snapshot_slot_taps(&self, slot: SlotId) -> Result<Vec<u8>> {
        if slot.as_u16() >= self.max_slots {
            return Err(VegaError::InvalidLayout(format!("slot {slot} out of bounds")));
        }
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        Self::reject_lane_slot(&st, slot, "snapshot_slot_taps")?;
        Self::flush_pending_stage0_rollbacks(&mut st, true)?;
        Self::flush_pending_stage1_rollbacks(&mut st, true)?;
        Self::snapshot_slot_taps_inner(&mut st, slot, self.tap_snapshot_bytes)
    }

    fn restore_slot_taps(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        self.invalidate_s0_hoist();
        if slot.as_u16() >= self.max_slots || data.len() != self.tap_snapshot_bytes {
            return Err(VegaError::InvalidLayout(format!(
                "invalid tap restore (slot={slot}, len={}, expected={})",
                data.len(),
                self.tap_snapshot_bytes
            )));
        }
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        Self::reject_lane_slot(&st, slot, "restore_slot_taps")?;
        Self::flush_pending_stage0_rollbacks(&mut st, true)?;
        Self::flush_pending_stage1_rollbacks(&mut st, true)?;
        let b0 = st.stage0.tap_bytes_per_slot;
        let b1 = st.stage1.tap_bytes_per_slot;

        // Copy full Stage 0 + Stage 1 tap payload into pinned bounce once, then overlap both GPUs' H2D!
        st.pinned_bounce.as_mut_slice()[..b0 + b1].copy_from_slice(&data[..b0 + b1]);
        let bounce_ptr = st.pinned_bounce.as_ptr();
        let rc0 = unsafe {
            vegart_gdn_restore_h2d(
                StageId::Stage0.device_ordinal(),
                st.stage0.tap_slot_rings.as_mut_device_ptr().cast(),
                slot.as_u16(),
                bounce_ptr.cast(),
                b0,
                st.stage0.copy_h2d_stream.raw(),
            )
        };
        check_status("tap_restore_h2d(0)", rc0)?;

        let rc1 = unsafe {
            vegart_gdn_restore_h2d(
                StageId::Stage1.device_ordinal(),
                st.stage1.tap_slot_rings.as_mut_device_ptr().cast(),
                slot.as_u16(),
                bounce_ptr.add(b0).cast(),
                b1,
                st.stage1.copy_h2d_stream.raw(),
            )
        };
        check_status("tap_restore_h2d(1)", rc1)?;

        st.stage0.copy_h2d_stream.sync()?;
        st.stage1.copy_h2d_stream.sync()?;
        Ok(())
    }

    fn rollback_slot_state(
        &self,
        slot: SlotId,
        gdn_bytes: &[u8],
        tap_bytes: &[u8],
        tail_page: Option<(PageId, &[Vec<u8>; 2])>,
    ) -> Result<()> {
        self.invalidate_s0_hoist();
        self.restore_slot_gdn(slot, gdn_bytes)?;
        self.restore_slot_taps(slot, tap_bytes)?;
        if let Some((page_id, stage_tail)) = tail_page {
            let blk = page_id.as_u32() >> 4;
            let pib = (page_id.as_u32() & 15) as usize;
            if blk >= self.l1_block_capacity {
                return Err(VegaError::InvalidLayout(format!(
                    "rollback tail_page block {blk} >= l1_block_capacity {}",
                    self.l1_block_capacity
                )));
            }
            let mut st_guard = self
                .state
                .lock()
                .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
            let st = &mut *st_guard;
            for (s_idx, rt) in [&mut st.stage0, &mut st.stage1].into_iter().enumerate() {
                let rc_d = unsafe { vegart_set_device(rt.stage.device_ordinal()) };
                check_status("vegart_set_device(rollback_tail)", rc_d)?;
                let bytes = &stage_tail[s_idx];
                if bytes.len() != self.idx_page_bytes {
                    return Err(VegaError::InvalidLayout(format!(
                        "rollback tail_page stage {s_idx} len {} != idx_page_bytes {}",
                        bytes.len(),
                        self.idx_page_bytes
                    )));
                }
                let layout = K8V4BlockLayout::try_new(
                    rt.qsa_layers,
                    512,
                    self.idx_page_bytes / std::mem::size_of::<f32>(),
                )?;
                for qsa_l in 0..rt.qsa_layers {
                    let off = (blk as usize) * layout.total_block_bytes()
                        + layout.idx_pooled_offset(qsa_l, pib);
                    // SAFETY: Writes exact `idx_page_bytes` back into trailing page on stage.
                    let rc = unsafe {
                        vegart_memcpy_async(
                            rt.kv_pool.as_mut_device_ptr().add(off).cast(),
                            bytes.as_ptr().cast(),
                            bytes.len(),
                            VEGA_MEMCPY_H2D,
                            rt.copy_h2d_stream.raw(),
                        )
                    };
                    check_status("rollback_tail_idx_h2d", rc)?;
                }
                rt.copy_h2d_stream.sync()?;
            }
        }
        Ok(())
    }

    fn uses_host_rollback_snapshots(&self) -> bool {
        false
    }

    fn commit_slot_device_verify(&self, slot: SlotId, committed_tokens: usize) -> Result<()> {
        self.invalidate_s0_hoist();
        if slot.as_u16() >= self.max_slots {
            return Err(VegaError::InvalidLayout(format!(
                "slot {slot} >= max_slots {}",
                self.max_slots
            )));
        }
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        let Some(pending) = st.pending_verify[usize::from(slot.as_u16())].take() else {
            return Ok(());
        };
        let n_keep = committed_tokens.min(pending.tokens.len());
        let t_cv0 = if profile_enabled() { Some(Instant::now()) } else { None };
        if n_keep > 0 {
            if let (Some(df2), Some(s0_taps)) =
                (&st.dflash2, &st.stage1.step_bufs.stage0_tap_in)
            {
                let rc_u = unsafe {
                    vegart_dflash2_context_update(
                        (&df2.ctx as *const VegaDFlash2Context).cast(),
                        slot.as_u16(),
                        pending.tok_lo,
                        pending.total_batch_tokens,
                        n_keep as u32,
                        pending.start_pos as u32,
                        s0_taps.as_device_ptr(),
                        st.stage1.step_bufs.tap_out.as_device_ptr(),
                        st.stage1.compute_stream.raw(),
                    )
                };
                check_status("vegart_dflash2_context_update(commit_verify)", rc_u)?;
                // Strictly FIFO on `stage1.compute_stream` (no host buffers touched -> no sync needed here!).
            }
        }
        if let Some(t0) = t_cv0 {
            eprintln!(
                "[VEGART_PROFILE] commit_verify n_keep={}/{} df2_ctx_submit={:.2}ms",
                n_keep,
                pending.tokens.len(),
                t0.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok(())
    }

    fn rollback_slot_device_verify(
        &self,
        slot: SlotId,
        last_kept_idx: usize,
        kept_kv_len: usize,
        _last_kept_page: PageId,
    ) -> Result<()> {
        self.invalidate_s0_hoist();
        if slot.as_u16() >= self.max_slots {
            return Err(VegaError::InvalidLayout(format!(
                "slot {slot} >= max_slots {}",
                self.max_slots
            )));
        }
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        Self::flush_pending_stage0_rollbacks(st, true)?;
        Self::flush_pending_stage1_rollbacks(st, true)?;
        // Drain any prior async Stage 1 DFlash2 context update before `copy_h2d_stream` writes `stage0_tap_in`.
        st.stage1.compute_stream.sync()?;
        let s_idx = usize::from(slot.as_u16());
        let pending = st.pending_verify[s_idx].take().ok_or_else(|| {
            VegaError::Internal(format!(
                "rollback_slot_device_verify called for {slot} without pending verify state"
            ))
        })?;
        let n_keep = last_kept_idx + 1;
        if n_keep == 0 || n_keep > pending.tokens.len() || pending.start_pos + n_keep != kept_kv_len
        {
            return Err(VegaError::InvalidLayout(format!(
                "invalid verify rollback for {slot}: n_keep={n_keep}, verify_len={}, start_pos={}, kept_kv_len={kept_kv_len}",
                pending.tokens.len(),
                pending.start_pos
            )));
        }

        let t_rb0 = if profile_enabled() { Some(Instant::now()) } else { None };
        // 1. Queue pre-step GDN, PLE, QSA tail/dead & idx_pooled restores asynchronously on BOTH GPUs.
        Self::save_or_restore_slot_backup(st, slot, pending.backup_idx_page, true)?;

        // 2. Queue exact accepted-prefix ReplaySSM + PLE + QSA replay asynchronously on BOTH GPUs
        //    so Stage 0 (GPU 0) and Stage 1 (GPU 1) execute concurrently!
        for rt in [&mut st.stage0, &mut st.stage1] {
            let mut pt_cursor = 0usize;
            let pt_dev = upload_rollback_pt_packed(rt, &pending.page_table, &mut pt_cursor)?;
            let ctx_ptr: *const c_void = (&rt.ctx as *const VegaStageContext).cast();
            // SAFETY: Valid Stage context, slot ID, replay buffers, and uploaded page table.
            let rc = unsafe {
                vegart_stage_replay_rollback(
                    ctx_ptr,
                    slot.as_u16(),
                    pending.replay_tok_lo,
                    n_keep as u32,
                    pending.start_pos as u32,
                    pending.mrope_delta,
                    pt_dev,
                    pending.page_table.len() as u32,
                    rt.compute_stream.raw(),
                )
            };
            check_status("vegart_stage_replay_rollback", rc)?;
        }

        // 3. Queue accepted-prefix DFlash2 context update on GPU 1 right behind Stage 1 replay
        //    (overlaps cleanly with Stage 0 replay on GPU 0!), then sync BOTH GPUs once!
        if let (Some(df2), Some(s0_taps)) =
            (&st.dflash2, &st.stage1.step_bufs.stage0_tap_in)
        {
            let rc_u = unsafe {
                vegart_dflash2_context_update(
                    (&df2.ctx as *const VegaDFlash2Context).cast(),
                    slot.as_u16(),
                    pending.tok_lo,
                    pending.total_batch_tokens,
                    n_keep as u32,
                    pending.start_pos as u32,
                    s0_taps.as_device_ptr(),
                    st.stage1.step_bufs.tap_out.as_device_ptr(),
                    st.stage1.compute_stream.raw(),
                )
            };
            check_status("vegart_dflash2_context_update(rollback_verify)", rc_u)?;
        }
        st.stage0.compute_stream.sync()?;
        st.stage1.compute_stream.sync()?;

        // 4. Reconstruct exact `slot_prev_tokens` after `pending.tokens[..n_keep]`.
        let mut prev = if pending.start_pos == 0 {
            [-1i32; 2]
        } else {
            pending.pre_prev_tokens
        };
        for &tok in &pending.tokens[..n_keep] {
            prev = [prev[1], tok.as_u32() as i32];
        }
        st.slot_prev_tokens[s_idx] = prev;

        if let Some(t0) = t_rb0 {
            eprintln!(
                "[VEGART_PROFILE] rollback n_keep={}/{} parallel_total={:.2}ms",
                n_keep,
                pending.tokens.len(),
                t0.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok(())
    }

    fn supports_gpu_sampling(&self) -> bool {
        true
    }

    fn shared_sweep_token_cap(&self) -> Option<usize> {
        Some(VEGA_DENSE_PREFILL_MIN_TOKENS - 1)
    }

    fn coalesced_prefill_limits(&self) -> Option<CoalescedPrefillLimits> {
        self.coalesced_limits()
    }

    fn supports_pipelined_decode(&self) -> bool {
        self.enable_decode_pipe
    }

    fn can_interleave_prefill(&self, slice: &SeqExecutionSlice) -> bool {
        self.enable_decode_pipe && Self::lane_eligible(slice)
    }

    fn begin_pipelined_prefill(&self, slice: &SeqExecutionSlice) -> Result<PipelinedPrefillHandle> {
        self.invalidate_s0_hoist();
        self.lane_begin(slice)
    }

    fn launch_pipelined_prefill_stage0(&self, handle: &mut PipelinedPrefillHandle) -> Result<()> {
        self.invalidate_s0_hoist();
        self.lane_launch_stage0(handle)
    }

    fn launch_pipelined_prefill_stage1(&self, handle: &mut PipelinedPrefillHandle) -> Result<()> {
        self.invalidate_s0_hoist();
        self.lane_launch_stage1(handle)
    }

    fn finish_pipelined_prefill(&self, handle: PipelinedPrefillHandle) -> Result<PrefillStepOutput> {
        self.invalidate_s0_hoist();
        self.lane_finish(handle)
    }

    fn abort_pipelined_prefill(&self, handle: PipelinedPrefillHandle) -> Result<()> {
        self.invalidate_s0_hoist();
        self.lane_abort(handle)
    }

    fn readmit_parked_slot(&self, slot: SlotId, expected_gdn: Option<&[u8]>) -> Result<()> {
        self.invalidate_s0_hoist();
        self.lane_readmit_parked_slot(slot, expected_gdn)
    }

    fn submit_decode_stage0(
        &self,
        inputs: &[DecodeSeqInput],
        replay_bank: u8,
        preserve_existing_stage0_backup: bool,
    ) -> Result<DecodeStage0Handle> {
        self.validate_writable_blocks_disjoint(inputs, &[])?;
        let num_seqs = inputs.len();
        if num_seqs == 0 {
            return Err(VegaError::InvalidLayout(
                "submit_decode_stage0 called with empty inputs".into(),
            ));
        }
        let bank = usize::from(replay_bank & 1);

        let mut seq_offsets = Vec::with_capacity(num_seqs + 1);
        let mut seq_pos = Vec::with_capacity(num_seqs);
        let mut slot_ids = Vec::with_capacity(num_seqs);
        let mut compute_final_logits = Vec::with_capacity(num_seqs);
        let mut output_row_indices = Vec::new();
        let mut page_table = Vec::new();
        let mut pt_offsets = Vec::with_capacity(num_seqs + 1);
        let mut token_ids = Vec::new();

        seq_offsets.push(0u32);
        pt_offsets.push(0u32);
        for d in inputs {
            let base = token_ids.len() as u32;
            for (i, &t) in d.tokens.iter().enumerate() {
                token_ids.push(t.as_u32());
                output_row_indices.push(base + i as u32);
            }
            seq_offsets.push(token_ids.len() as u32);
            seq_pos.push(d.start_pos as u32);
            slot_ids.push(d.slot_id.as_u16());
            compute_final_logits.push(1u8);
            page_table.extend(d.page_table.iter().map(|p| p.as_u32()));
            pt_offsets.push(page_table.len() as u32);
        }

        let total_tokens = token_ids.len();
        let any_multi_decode =
            preserve_existing_stage0_backup || inputs.iter().any(|d| d.tokens.len() > 1);
        if total_tokens > self.max_batch_tokens || total_tokens > REPLAY_MAX_TOKENS {
            return Err(VegaError::CapacityExhausted(format!(
                "pipelined decode total_tokens={total_tokens} exceeds limit"
            )));
        }
        if any_multi_decode && total_tokens > REPLAY_BANK_CAP {
            return Err(VegaError::CapacityExhausted(format!(
                "pipelined speculative decode total_tokens={total_tokens} exceeds ReplaySSM bank cap {REPLAY_BANK_CAP}"
            )));
        }
        let all_decode_gpu = total_tokens <= GPU_SAMPLE_MAX_ROWS
            && inputs.iter().all(|d| {
                d.gpu_sample_rows
                    .as_ref()
                    .is_some_and(|r| r.len() == d.tokens.len())
            });

        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        if st.bank_stage0_in_flight[bank].is_some() {
            return Err(VegaError::Internal(format!(
                "submit_decode_stage0: bank {bank} already has an in-flight Stage 0 batch"
            )));
        }
        if let Some(lane) = st.prefill_lane.as_ref() {
            if inputs.iter().any(|d| d.slot_id == lane.slot()) {
                return Err(VegaError::Internal(format!(
                    "submit_decode_stage0: slot {} belongs to the in-flight pipelined prefill",
                    lane.slot()
                )));
            }
            self.validate_writable_blocks_disjoint(inputs, std::slice::from_ref(lane.slice()))?;
        }
        let t_submit = if profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };

        // Flush any deferred Stage 0 rollbacks FIFO directly ahead of Stage 0 on `stage0.compute_stream`!
        if !st.pending_stage0_rollbacks.is_empty() {
            st.s0_hoist.invalidate();
        }
        Self::flush_pending_stage0_rollbacks(st, false)?;
        if st.stage0.bank_h2d_pending[bank] {
            // Ensure prior Stage 0 batch on THIS bank finished reading `ple_pinned[bank]` /
            // `pinned_meta.meta_slab[bank]` H2D (signaled BEFORE compute, without waiting on the other bank!).
            st.stage0.bank_h2d_done[bank].sync()?;
            st.stage0.bank_h2d_pending[bank] = false;
        }

        let detail = pipe_detail_enabled();
        let td0 = if detail { Some(Instant::now()) } else { None };
        // Gather Layer 1 PLE into bank-private pinned host RAM and queue async H2D to Stage 0.
        let mut next_prev_tokens = st.slot_prev_tokens.clone();
        let has_ple_staged = if let Some(ref ple_reader) = st.ple_reader {
            st.ple_offsets_scratch.clear();
            for d in inputs {
                let s_idx = usize::from(d.slot_id.as_u16());
                let mut prev = if d.start_pos == 0 {
                    [-1, -1]
                } else {
                    next_prev_tokens[s_idx]
                };
                for &t in &d.tokens {
                    ple_reader.push_token_offsets(t.as_u32(), prev, &mut st.ple_offsets_scratch)?;
                    prev = [prev[1], t.as_u32() as i32];
                }
                next_prev_tokens[s_idx] = prev;
            }
            let ple_bytes = total_tokens * PLE_TOKEN_BYTES;
            ple_reader.gather_batch_into(
                &st.ple_offsets_scratch,
                &mut st.ple_pinned[bank].as_mut_slice()[..ple_bytes],
            )?;
            if let Some(ref mut ple_dev) = st.stage0.step_bufs.ple_staging {
                upload_slice_async(
                    ple_dev,
                    &st.ple_pinned[bank].as_slice()[..ple_bytes],
                    &st.stage0.compute_stream,
                )?;
                true
            } else {
                false
            }
        } else {
            false
        };
        let td1 = if detail { Some(Instant::now()) } else { None };

        // Save Stage 0 pre-step backups for multi-token verify slots (unless `SoloPw2` B preserves pre-A backup!).
        let replay_bank_base = (bank * REPLAY_BANK_CAP) as u32;
        let mut staged_verify: Vec<(usize, PendingVerifySlot)> = Vec::new();
        let mut dec_tok_off = 0u32;
        for d in inputs {
            let s_idx = usize::from(d.slot_id.as_u16());
            st.bank_verify[bank][s_idx] = None;
            if d.tokens.len() > 1 || preserve_existing_stage0_backup {
                let start_page_idx = d.start_pos / 4;
                let hw_page = d
                    .page_table
                    .get(start_page_idx)
                    .copied()
                    .ok_or_else(|| {
                        VegaError::InvalidLayout(format!(
                            "pipelined verify start_pos={} page {} out of range {}",
                            d.start_pos,
                            start_page_idx,
                            d.page_table.len()
                        ))
                    })?
                    .as_u32();
                if preserve_existing_stage0_backup {
                    // Snapshot bank 0's pre-A metadata before `A` commits so `B` rejection can replay A+B on Stage 0!
                    st.solo_pw2_a_meta[s_idx] = st.bank_verify[0][s_idx].clone();
                } else if !st.s0_hoist.take_matching(HoistedBackupKey {
                    slot: d.slot_id,
                    start_pos: d.start_pos,
                    hw_page,
                }) {
                    Self::save_or_restore_stage_backup(&mut st.stage0, d.slot_id, hw_page, false)?;
                }
                staged_verify.push((
                    s_idx,
                    PendingVerifySlot {
                        tok_lo: dec_tok_off,
                        replay_tok_lo: replay_bank_base + dec_tok_off,
                        total_batch_tokens: total_tokens as u32,
                        tokens: d.tokens.clone(),
                        start_pos: d.start_pos,
                        page_table: d.page_table.iter().map(|p| p.as_u32()).collect(),
                        pre_prev_tokens: st.slot_prev_tokens[s_idx],
                        backup_idx_page: hw_page,
                        mrope_delta: d.mrope_delta,
                        stage0_rolled_back: false,
                    },
                ));
            }
            dec_tok_off += d.tokens.len() as u32;
        }
        // The Stage 0 forward below advances slot state: no queued backup may outlive this submit.
        st.s0_hoist.invalidate();
        let td2 = if detail { Some(Instant::now()) } else { None };

        let use_mrope = inputs.iter().any(|d| d.mrope_delta > 0);
        let (mrope_pos_opt, idx_mrope_pos_opt) = if use_mrope {
            let mut mrope_host = Vec::with_capacity(total_tokens * 3);
            let mut idx_mrope_host = Vec::with_capacity(total_tokens * 3);
            for d in inputs {
                for i in 0..d.tokens.len() {
                    let pos = d.start_pos + i;
                    let r = pos.saturating_sub(d.mrope_delta as usize) as u32;
                    mrope_host.extend_from_slice(&[r, r, r]);
                    let ib = if pos == 0 { 0 } else { pos & !3 };
                    let ir = ib.saturating_sub(d.mrope_delta as usize) as u32;
                    idx_mrope_host.extend_from_slice(&[ir, ir, ir]);
                }
            }
            upload_slice_sync(
                &mut st.stage0.step_bufs.tok_mrope_pos,
                &mrope_host,
                &st.stage0.compute_stream,
            )?;
            upload_slice_sync(
                &mut st.stage0.step_bufs.tok_idx_mrope_pos,
                &idx_mrope_host,
                &st.stage0.compute_stream,
            )?;
            (Some(mrope_host), Some(idx_mrope_host))
        } else {
            (None, None)
        };

        upload_step_meta_pinned_bank(
            &mut st.stage0,
            bank,
            &seq_offsets,
            &seq_pos,
            &slot_ids,
            &compute_final_logits,
            &output_row_indices,
            &page_table,
            &pt_offsets,
            &token_ids,
        )?;
        // Mark completion of all host-pinned H2D reads (`ple_pinned[bank]` + `pinned_meta[bank]`) BEFORE GPU 0 compute.
        st.stage0.bank_h2d_done[bank].record(&st.stage0.compute_stream)?;
        st.stage0.bank_h2d_pending[bank] = true;
        let td3 = if detail { Some(Instant::now()) } else { None };

        let flags = VEGA_STEP_FLAG_CAUSAL_IDX_POOLED
            | if any_multi_decode {
                VEGA_STEP_FLAG_RECORD_REPLAY
            } else {
                0
            }
            | if self.batch_invariant {
                VEGA_STEP_FLAG_BATCH_INVARIANT
            } else {
                0
            };
        let ple_ptr = if has_ple_staged {
            st.stage0
                .step_bufs
                .ple_staging
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_device_ptr().cast())
        } else {
            std::ptr::null()
        };
        let (mrope_ptr0, idx_mrope_ptr0) = if use_mrope {
            (
                st.stage0.step_bufs.tok_mrope_pos.as_device_ptr(),
                st.stage0.step_bufs.tok_idx_mrope_pos.as_device_ptr(),
            )
        } else {
            (std::ptr::null(), std::ptr::null())
        };
        let params0 = VegaStageStepParams {
            abi_version: VEGART_FFI_ABI_VERSION,
            struct_size: std::mem::size_of::<VegaStageStepParams>() as u32,
            stage_id: 0,
            batch_kind: VEGA_BATCH_DECODE,
            param_block_idx: bank as u32,
            flags,
            num_decode_seqs: num_seqs as u32,
            total_tokens: total_tokens as u32,
            num_seqs: num_seqs as u32,
            num_output_rows: 0,
            logits_stride: self.vocab_size as u32,
            num_checkpoints: 0,
            logits_capacity_elems: 0,
            gdn_snapshot_bytes: st.stage0.gdn_bytes_per_slot as u64,
            tap_snapshot_bytes: st.stage0.tap_bytes_per_slot as u64,
            tail_idx_bytes: self.idx_page_bytes as u64,
            seq_offsets: st.stage0.step_bufs.seq_offsets_ptr(),
            seq_pos: st.stage0.step_bufs.seq_pos_ptr(),
            slot_ids: st.stage0.step_bufs.slot_ids_ptr(),
            compute_final_logits: st.stage0.step_bufs.compute_final_logits_ptr(),
            output_row_indices: st.stage0.step_bufs.output_row_indices_ptr(),
            page_table: st.stage0.step_bufs.page_table_ptr(),
            pt_offsets: st.stage0.step_bufs.pt_offsets_ptr(),
            token_ids: st.stage0.step_bufs.token_ids_ptr(),
            ple_staging: ple_ptr,
            hidden_io: st.stage0.step_bufs.hidden_io.as_mut_device_ptr().cast(),
            tap_out: st.stage0.step_bufs.tap_out.as_mut_device_ptr().cast(),
            logits_out: std::ptr::null_mut(),
            checkpoint_seq_indices: std::ptr::null(),
            checkpoint_prefix_lens: std::ptr::null(),
            checkpoint_gdn_out: std::ptr::null_mut(),
            checkpoint_tap_out: std::ptr::null_mut(),
            post_token_gdn_out: std::ptr::null_mut(),
            post_token_tap_out: std::ptr::null_mut(),
            post_token_tail_idx_out: std::ptr::null_mut(),
            gdn_rollback_ring: std::ptr::null_mut(),
            gdn_ring_cursors: std::ptr::null_mut(),
            device_error_mailbox: st.stage0.step_bufs.error_mailbox_mut_ptr(),
            vision_embd: std::ptr::null(),
            tok_vision_row: std::ptr::null(),
            tok_mrope_pos: mrope_ptr0,
            tok_idx_mrope_pos: idx_mrope_ptr0,
            class_tokens: 0,
            num_row_segments: 0,
            row_segment_lens: std::ptr::null(),
        };

        let rc_d0 = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
        check_status("vegart_set_device(pipe_dec_s0)", rc_d0)?;
        let ctx0_ptr: *const c_void = (&st.stage0.ctx as *const VegaStageContext).cast();
        let graph_shape_key = ((num_seqs as u32) << 16) | (total_tokens as u32);
        let graph_replay_tag = ((bank as u8) << 1) | u8::from(any_multi_decode);
        // Telemetry: bracket steady-state Stage 0 launches (not first graph captures) with timing
        // events on GPU 0's stream.
        let timed_s0 = st.decode_telemetry.is_some()
            && (!self.enable_hip_graphs
                || use_mrope
                || stage_profile_bypass_graph(StageId::Stage0, total_tokens)
                || st.graph_cache.contains(GraphKey::new(
                    StageId::Stage0,
                    graph_shape_key,
                    false,
                    graph_replay_tag,
                )));
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| timed_s0) {
            tel.harvest_stage0(bank);
            tel.stage0[bank][0].record(&st.stage0.compute_stream)?;
        }
        if self.enable_hip_graphs
            && !use_mrope
            && !stage_profile_bypass_graph(StageId::Stage0, total_tokens)
        {
            let key0 = GraphKey::new(StageId::Stage0, graph_shape_key, false, graph_replay_tag);
            if !st.graph_cache.contains(key0)
                && (st.stage0_async_work_pending
                    || st.bank_stage0_in_flight[1 - bank].is_some()
                    || st.prefill_lane.is_some())
            {
                // First-ever graph capture for a back-to-back pre-queued bank drains the stream once.
                st.stage0.compute_stream.sync()?;
                st.stage0.bank_h2d_pending = [false, false];
                st.stage0.rollback_pt_pending = false;
                st.stage0_async_work_pending = false;
            }
            let s0_stream = &st.stage0.compute_stream;
            st.graph_cache.replay_or_capture(key0, s0_stream, |stream| {
                // SAFETY: Valid Stage 0 context and fixed device parameter buffers.
                let rc = unsafe { vegart_stage0_forward(ctx0_ptr, &params0, stream.raw()) };
                check_status("vegart_stage0_forward(pipe_dec)", rc)
            })?;
        } else {
            // SAFETY: Valid Stage 0 context and device parameter buffers.
            let rc = unsafe {
                vegart_stage0_forward(ctx0_ptr, &params0, st.stage0.compute_stream.raw())
            };
            check_status("vegart_stage0_forward(pipe_dec)", rc)?;
        }
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| timed_s0) {
            tel.stage0[bank][1].record(&st.stage0.compute_stream)?;
            tel.stage0_armed[bank] = Some(total_tokens);
        }

        // Pre-queue Stage 0 D2H (`hidden_io` + optional taps + 4B mailbox) directly behind Stage 0
        // compute on GPU 0 so D2H overlaps with partner Stage 1 work & finishes in ONE sync!
        let d2h_prequeued = if st.bank_stage1_in_flight[bank].is_none() {
            let n_embd = st.stage0.ctx.n_embd as usize;
            let hidden_bytes = total_tokens * 4 * n_embd * std::mem::size_of::<f32>();
            let send_taps = st.dflash2.is_some();
            let tap0_bytes = if send_taps {
                total_tokens * 2 * n_embd * std::mem::size_of::<f32>()
            } else {
                0
            };
            let mbox0_off = hidden_bytes + tap0_bytes;
            let bounce_ptr = st.decode_bounce[bank].as_mut_ptr();
            let rc_h = unsafe {
                vegart_memcpy_async(
                    bounce_ptr.cast(),
                    st.stage0.step_bufs.hidden_io.as_device_ptr().cast(),
                    hidden_bytes,
                    VEGA_MEMCPY_D2H,
                    st.stage0.compute_stream.raw(),
                )
            };
            check_status("pipe_dec_link_d2h(pre)", rc_h)?;
            if send_taps && tap0_bytes > 0 {
                let rc_t = unsafe {
                    vegart_memcpy_async(
                        bounce_ptr.add(hidden_bytes).cast(),
                        st.stage0.step_bufs.tap_out.as_device_ptr().cast(),
                        tap0_bytes,
                        VEGA_MEMCPY_D2H,
                        st.stage0.compute_stream.raw(),
                    )
                };
                check_status("pipe_dec_taps_d2h(pre)", rc_t)?;
            }
            let rc_m = unsafe {
                vegart_memcpy_async(
                    bounce_ptr.add(mbox0_off).cast(),
                    st.stage0.step_bufs.error_mailbox_ptr().cast(),
                    4,
                    VEGA_MEMCPY_D2H,
                    st.stage0.compute_stream.raw(),
                )
            };
            check_status("pipe_dec_mbox0_d2h(pre)", rc_m)?;
            st.stage0.bank_d2h_done[bank].record(&st.stage0.compute_stream)?;
            true
        } else {
            false
        };
        st.stage0_async_work_pending = true;
        let td4 = if detail { Some(Instant::now()) } else { None };

        // Advance host PLE window and publish bank verify metadata right after Stage 0 enqueue.
        st.slot_prev_tokens = next_prev_tokens;
        for (s_idx, pv) in staged_verify {
            st.bank_verify[bank][s_idx] = Some(pv);
        }

        // While GPU 0 executes Stage 0 (`~13 ms`), if GPU 1 has no in-flight Stage 1 batch,
        // flush any deferred Stage 1 rollback + pre-save Stage 1 backup + upload Stage 1 meta +
        // pre-upload GPU sample params completely FOR FREE (`0.00 ms` on critical path)!
        let mut gpu_sample_has_grammar = false;
        let mut gpu_sample_need_logprobs = false;
        let stage1_prepped = if st.bank_stage1_in_flight[0].is_none()
            && st.bank_stage1_in_flight[1].is_none()
            && st.bank_stage0_in_flight[0].is_none()
            && st.bank_stage0_in_flight[1].is_none()
        {
            Self::flush_pending_stage1_rollbacks(st, false)?;
            for d in inputs {
                let s_idx = usize::from(d.slot_id.as_u16());
                if let Some(ref pv) = st.bank_verify[bank][s_idx] {
                    let hw_page = pv.backup_idx_page;
                    Self::save_or_restore_stage_backup(&mut st.stage1, d.slot_id, hw_page, false)?;
                }
            }
            upload_step_meta_pinned(
                &mut st.stage1,
                &seq_offsets,
                &seq_pos,
                &slot_ids,
                &compute_final_logits,
                &output_row_indices,
                &page_table,
                &pt_offsets,
                &token_ids,
            )?;
            if all_decode_gpu {
                let mut flat_reqs: Vec<&GpuRowSampleRequest> = Vec::with_capacity(total_tokens);
                for d in inputs {
                    if let Some(ref reqs) = d.gpu_sample_rows {
                        flat_reqs.extend(reqs.iter());
                    }
                }
                let (has_g, need_lp) = Self::gpu_sample_upload_inputs(
                    &mut st.stage1,
                    self.vocab_size,
                    &flat_reqs,
                    false,
                )?;
                gpu_sample_has_grammar = has_g;
                gpu_sample_need_logprobs = need_lp;
            }
            true
        } else {
            false
        };
        let td5 = if detail { Some(Instant::now()) } else { None };
        let (detail_ple_ms, detail_bak_ms, detail_meta_ms, detail_s0_launch_ms, detail_s1_prep_ms) =
            if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) =
                (td0, td1, td2, td3, td4, td5)
            {
                (
                    b.duration_since(a).as_secs_f64() * 1e3,
                    c.duration_since(b).as_secs_f64() * 1e3,
                    d.duration_since(c).as_secs_f64() * 1e3,
                    e.duration_since(d).as_secs_f64() * 1e3,
                    f.duration_since(e).as_secs_f64() * 1e3,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };

        let batch_id = st.next_pipe_batch_id;
        st.next_pipe_batch_id += 1;
        st.bank_stage0_in_flight[bank] = Some(HipStage0Pending {
            batch_id,
            inputs: inputs.to_vec(),
            seq_offsets,
            seq_pos,
            slot_ids,
            compute_final_logits,
            output_row_indices,
            page_table,
            pt_offsets,
            token_ids,
            mrope_pos: mrope_pos_opt,
            idx_mrope_pos: idx_mrope_pos_opt,
            any_multi_decode,
            all_decode_gpu,
            gpu_sample_has_grammar,
            gpu_sample_need_logprobs,
            d2h_prequeued,
            stage1_prepped,
            stage1_prestaged: None,
            t_submit,
            detail_ple_ms,
            detail_bak_ms,
            detail_meta_ms,
            detail_s0_launch_ms,
            detail_s1_prep_ms,
        });

        Ok(DecodeStage0Handle {
            batch_id,
            replay_bank: bank as u8,
            total_tokens,
            num_seqs,
            any_multi_decode,
            all_decode_gpu,
        })
    }

    fn bounce_and_launch_decode_stage1(
        &self,
        handle: DecodeStage0Handle,
    ) -> Result<DecodeStage1Handle> {
        self.invalidate_s0_hoist();
        let bank = usize::from(handle.replay_bank & 1);
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        let pending0 = st.bank_stage0_in_flight[bank].take().ok_or_else(|| {
            VegaError::Internal(format!(
                "bounce_and_launch_decode_stage1: no Stage 0 batch in flight on bank {bank}"
            ))
        })?;
        if pending0.batch_id != handle.batch_id {
            return Err(VegaError::Internal(format!(
                "bounce_and_launch_decode_stage1: batch_id mismatch ({} != {})",
                pending0.batch_id, handle.batch_id
            )));
        }
        if st.bank_stage1_in_flight[bank].is_some() {
            return Err(VegaError::Internal(format!(
                "bounce_and_launch_decode_stage1: bank {bank} already has Stage 1 in flight"
            )));
        }

        // 1. Queue Stage 0 D2H (`hidden_io` + optional taps + 4B mailbox) directly on
        //    `stage0.compute_stream` so Stage 0 compute + D2H finishes in ONE sync (not two!).
        let total_tokens = pending0.token_ids.len();
        let num_seqs = pending0.inputs.len();
        let n_embd = st.stage0.ctx.n_embd as usize;
        let hidden_bytes = total_tokens * 4 * n_embd * std::mem::size_of::<f32>();
        let send_taps = st.dflash2.is_some();
        let tap0_bytes = if send_taps {
            total_tokens * 2 * n_embd * std::mem::size_of::<f32>()
        } else {
            0
        };
        let mbox0_off = hidden_bytes + tap0_bytes;
        let bounce_ptr = st.decode_bounce[bank].as_mut_ptr();

        let detail = pipe_detail_enabled();
        let tb0 = if detail { Some(Instant::now()) } else { None };
        let mut stage1_prepped = pending0.stage1_prepped;
        let mut gpu_sample_has_grammar = pending0.gpu_sample_has_grammar;
        let mut gpu_sample_need_logprobs = pending0.gpu_sample_need_logprobs;

        if !pending0.d2h_prequeued {
            let rc_d0c = unsafe { vegart_set_device(StageId::Stage0.device_ordinal()) };
            check_status("vegart_set_device(pipe_dec_d2h)", rc_d0c)?;
            let rc_h = unsafe {
                vegart_memcpy_async(
                    bounce_ptr.cast(),
                    st.stage0.step_bufs.hidden_io.as_device_ptr().cast(),
                    hidden_bytes,
                    VEGA_MEMCPY_D2H,
                    st.stage0.compute_stream.raw(),
                )
            };
            check_status("pipe_dec_link_d2h", rc_h)?;
            if send_taps && tap0_bytes > 0 {
                let rc_t = unsafe {
                    vegart_memcpy_async(
                        bounce_ptr.add(hidden_bytes).cast(),
                        st.stage0.step_bufs.tap_out.as_device_ptr().cast(),
                        tap0_bytes,
                        VEGA_MEMCPY_D2H,
                        st.stage0.compute_stream.raw(),
                    )
                };
                check_status("pipe_dec_taps_d2h", rc_t)?;
            }
            let rc_m = unsafe {
                vegart_memcpy_async(
                    bounce_ptr.add(mbox0_off).cast(),
                    st.stage0.step_bufs.error_mailbox_ptr().cast(),
                    4,
                    VEGA_MEMCPY_D2H,
                    st.stage0.compute_stream.raw(),
                )
            };
            check_status("pipe_dec_mbox0_d2h", rc_m)?;
            st.stage0.bank_d2h_done[bank].record(&st.stage0.compute_stream)?;
        }

        // Overlap Stage 1 deferred rollback + pre-step backup + metadata + GPU sample H2D
        // BEFORE waiting on Stage 0 so GPU 1 executes them while GPU 0 runs Stage 0!
        if !stage1_prepped
            && st.bank_stage1_in_flight[0].is_none()
            && st.bank_stage1_in_flight[1].is_none()
        {
            (gpu_sample_has_grammar, gpu_sample_need_logprobs) =
                Self::prep_decode_stage1_inputs(st, &pending0, bank, self.vocab_size)?;
            stage1_prepped = true;
        }

        let graph_shape_key = ((num_seqs as u32) << 16) | (total_tokens as u32);
        let graph_replay_tag = ((bank as u8) << 1) | u8::from(pending0.any_multi_decode);
        let key1 = GraphKey::new(StageId::Stage1, graph_shape_key, false, graph_replay_tag);
        let s1_profile_bypass = stage_profile_bypass_graph(StageId::Stage1, total_tokens);
        let s1_graph_ready =
            self.enable_hip_graphs && !s1_profile_bypass && st.graph_cache.contains(key1);
        // Zero-CPU-sync cross-device handoff: when Stage 1 is prepped and its HIP graph is cached
        // (99.9% of decode steps!), order GPU 1 directly behind GPU 0's `bank_d2h_done[bank]` via
        // `hipStreamWaitEvent` so Stage 1's `~1.25 ms` CPU `hipGraphLaunch` + next Stage 0 enqueue
        // overlap 100% with GPU 0 compute (0.00 ms inter-stage bubble on SoloPw2 & BatchPiped!).
        let can_async_handoff = stage1_prepped
            && st.bank_stage1_in_flight[0].is_none()
            && st.bank_stage1_in_flight[1].is_none()
            && s1_graph_ready;

        let deferred_mbox0_off = if can_async_handoff {
            Some(mbox0_off)
        } else {
            if pending0.d2h_prequeued {
                st.stage0.bank_d2h_done[bank].sync()?;
                st.stage0.bank_h2d_pending[bank] = false;
                if st.bank_stage0_in_flight[1 - bank].is_none()
                    && st.bank_stage1_in_flight[1 - bank].is_none()
                    && !st.stage0.rollback_pt_pending
                {
                    st.stage0_async_work_pending = false;
                }
            } else {
                st.stage0.compute_stream.sync()?;
                st.stage0.bank_h2d_pending = [false, false];
                st.stage0.rollback_pt_pending = false;
                st.stage0_async_work_pending = false;
            }
            let mbox0_slice = &st.decode_bounce[bank].as_slice()[mbox0_off..mbox0_off + 4];
            let mbox0_val = u32::from_le_bytes([
                mbox0_slice[0],
                mbox0_slice[1],
                mbox0_slice[2],
                mbox0_slice[3],
            ]);
            check_status("stage0_device_mailbox(pipe_dec)", mbox0_val as i32)?;
            None
        };
        let tb1 = if detail { Some(Instant::now()) } else { None };

        // 2. Direct pinned H2D queued on `stage1.compute_stream` (ordered in hardware behind GPU 0's
        //    `bank_d2h_done[bank]` when `can_async_handoff` is true -> zero CPU sync & zero bubble!).
        let rc_d1c = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(pipe_dec_h2d)", rc_d1c)?;
        if can_async_handoff {
            st.stage1
                .compute_stream
                .wait_event(&st.stage0.bank_d2h_done[bank])?;
        }
        let rc_h2d = unsafe {
            vegart_memcpy_async(
                st.stage1.step_bufs.hidden_io.as_mut_device_ptr().cast(),
                bounce_ptr.cast(),
                hidden_bytes,
                VEGA_MEMCPY_H2D,
                st.stage1.compute_stream.raw(),
            )
        };
        check_status("pipe_dec_link_h2d", rc_h2d)?;
        if send_taps && tap0_bytes > 0 {
            if let Some(ref mut s1_taps) = st.stage1.step_bufs.stage0_tap_in {
                let rc_th = unsafe {
                    vegart_memcpy_async(
                        s1_taps.as_mut_device_ptr().cast(),
                        bounce_ptr.add(hidden_bytes).cast(),
                        tap0_bytes,
                        VEGA_MEMCPY_H2D,
                        st.stage1.compute_stream.raw(),
                    )
                };
                check_status("pipe_dec_taps_h2d", rc_th)?;
            }
        }
        st.stats.stage_link_transfers += 1;

        // 3 & 4. Fallback Stage 1 prep if another Stage 1 bank was in flight prior to Stage 0 sync.
        if !stage1_prepped {
            (gpu_sample_has_grammar, gpu_sample_need_logprobs) =
                Self::prep_decode_stage1_inputs(st, &pending0, bank, self.vocab_size)?;
        }
        let tb2 = if detail { Some(Instant::now()) } else { None };

        let (logits_ptr, logits_cap) = match st.stage1.step_bufs.logits_out.as_mut() {
            Some(buf) => (buf.as_mut_device_ptr(), buf.len() as u64),
            None => (std::ptr::null_mut(), 0u64),
        };
        let flags = VEGA_STEP_FLAG_CAUSAL_IDX_POOLED
            | if pending0.any_multi_decode {
                VEGA_STEP_FLAG_RECORD_REPLAY
            } else {
                0
            }
            | if self.batch_invariant {
                VEGA_STEP_FLAG_BATCH_INVARIANT
            } else {
                0
            };
        let use_mrope1 = pending0.mrope_pos.is_some();
        if let (Some(mp), Some(imp)) = (&pending0.mrope_pos, &pending0.idx_mrope_pos) {
            upload_slice_sync(
                &mut st.stage1.step_bufs.tok_mrope_pos,
                mp,
                &st.stage1.compute_stream,
            )?;
            upload_slice_sync(
                &mut st.stage1.step_bufs.tok_idx_mrope_pos,
                imp,
                &st.stage1.compute_stream,
            )?;
        }
        let (mrope_ptr1, idx_mrope_ptr1) = if use_mrope1 {
            (
                st.stage1.step_bufs.tok_mrope_pos.as_device_ptr(),
                st.stage1.step_bufs.tok_idx_mrope_pos.as_device_ptr(),
            )
        } else {
            (std::ptr::null(), std::ptr::null())
        };
        let params1 = VegaStageStepParams {
            abi_version: VEGART_FFI_ABI_VERSION,
            struct_size: std::mem::size_of::<VegaStageStepParams>() as u32,
            stage_id: 1,
            batch_kind: VEGA_BATCH_DECODE,
            param_block_idx: bank as u32,
            flags,
            num_decode_seqs: num_seqs as u32,
            total_tokens: total_tokens as u32,
            num_seqs: num_seqs as u32,
            num_output_rows: pending0.output_row_indices.len() as u32,
            logits_stride: self.vocab_size as u32,
            num_checkpoints: 0,
            logits_capacity_elems: logits_cap,
            gdn_snapshot_bytes: st.stage1.gdn_bytes_per_slot as u64,
            tap_snapshot_bytes: st.stage1.tap_bytes_per_slot as u64,
            tail_idx_bytes: self.idx_page_bytes as u64,
            seq_offsets: st.stage1.step_bufs.seq_offsets_ptr(),
            seq_pos: st.stage1.step_bufs.seq_pos_ptr(),
            slot_ids: st.stage1.step_bufs.slot_ids_ptr(),
            compute_final_logits: st.stage1.step_bufs.compute_final_logits_ptr(),
            output_row_indices: st.stage1.step_bufs.output_row_indices_ptr(),
            page_table: st.stage1.step_bufs.page_table_ptr(),
            pt_offsets: st.stage1.step_bufs.pt_offsets_ptr(),
            token_ids: st.stage1.step_bufs.token_ids_ptr(),
            ple_staging: std::ptr::null(),
            hidden_io: st.stage1.step_bufs.hidden_io.as_mut_device_ptr().cast(),
            tap_out: st.stage1.step_bufs.tap_out.as_mut_device_ptr().cast(),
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
            device_error_mailbox: st.stage1.step_bufs.error_mailbox_mut_ptr(),
            vision_embd: std::ptr::null(),
            tok_vision_row: std::ptr::null(),
            tok_mrope_pos: mrope_ptr1,
            tok_idx_mrope_pos: idx_mrope_ptr1,
            class_tokens: 0,
            num_row_segments: 0,
            row_segment_lens: std::ptr::null(),
        };

        let rc_d1 = unsafe { vegart_set_device(StageId::Stage1.device_ordinal()) };
        check_status("vegart_set_device(pipe_dec_s1)", rc_d1)?;
        // Telemetry: bracket steady-state GPU-sampled Stage 1 launches (forward + DFlash2 context
        // update + fused sampling + result D2H) with timing events on GPU 1's stream.
        let timed_s1 = pending0.all_decode_gpu
            && st.decode_telemetry.is_some()
            && (!self.enable_hip_graphs
                || use_mrope1
                || s1_profile_bypass
                || st.graph_cache.contains(key1));
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| timed_s1) {
            tel.harvest_stage1(bank);
            tel.stage1[bank][0].record(&st.stage1.compute_stream)?;
        }
        let ctx1_ptr: *const c_void = (&st.stage1.ctx as *const VegaStageContext).cast();
        if self.enable_hip_graphs
            && !use_mrope1
            && !s1_profile_bypass
        {
            if st.prefill_lane.is_some() && !st.graph_cache.contains(key1) {
                // First-ever capture while a gap-filling prefill is queued on GPU 1 drains it once.
                st.stage1.compute_stream.sync()?;
            }
            let s1_stream = &st.stage1.compute_stream;
            st.graph_cache.replay_or_capture(key1, s1_stream, |stream| {
                // SAFETY: Valid Stage 1 context and fixed device parameter buffers.
                let rc = unsafe { vegart_stage1_forward(ctx1_ptr, &params1, stream.raw()) };
                check_status("vegart_stage1_forward(pipe_dec)", rc)
            })?;
        } else {
            // SAFETY: Valid Stage 1 context and device parameter buffers.
            let rc = unsafe {
                vegart_stage1_forward(ctx1_ptr, &params1, st.stage1.compute_stream.raw())
            };
            check_status("vegart_stage1_forward(pipe_dec)", rc)?;
        }

        // Queue async DFlash2 context update for any non-speculative T=1 slots right behind Stage 1.
        if let (Some(df2), Some(s0_taps)) = (&st.dflash2, &st.stage1.step_bufs.stage0_tap_in) {
            let df2_ptr: *const c_void = (&df2.ctx as *const VegaDFlash2Context).cast();
            let stream = st.stage1.compute_stream.raw();
            let mut tok_off = 0u32;
            for d in &pending0.inputs {
                let len = d.tokens.len() as u32;
                let s_idx = usize::from(d.slot_id.as_u16());
                if len == 1 && st.bank_verify[bank][s_idx].is_none() {
                    let rc_u = unsafe {
                        vegart_dflash2_context_update(
                            df2_ptr,
                            d.slot_id.as_u16(),
                            tok_off,
                            total_tokens as u32,
                            len,
                            d.start_pos as u32,
                            s0_taps.as_device_ptr(),
                            st.stage1.step_bufs.tap_out.as_device_ptr(),
                            stream,
                        )
                    };
                    check_status("vegart_dflash2_context_update(pipe_dec_t1)", rc_u)?;
                }
                tok_off += len;
            }
        }

        // Queue async fused GPU sampling right behind Stage 1 on `stage1.compute_stream`
        // (inputs were ALREADY uploaded BEFORE Stage 1 -> zero SDMA handoff between S1 & sample!).
        if pending0.all_decode_gpu {
            Self::gpu_sample_launch_and_d2h(
                &mut st.stage1,
                self.vocab_size,
                0,
                total_tokens,
                gpu_sample_has_grammar,
                gpu_sample_need_logprobs,
            )?;
        }
        if let Some(tel) = st.decode_telemetry.as_mut().filter(|_| timed_s1) {
            tel.stage1[bank][1].record(&st.stage1.compute_stream)?;
            tel.stage1_armed[bank] = Some(total_tokens);
        }

        if let (Some(b0), Some(b1), Some(b2)) = (tb0, tb1, tb2) {
            static PRINTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if bank == 0 && total_tokens == 4 && num_seqs == 1 {
                let n = PRINTED.fetch_add(1, Ordering::Relaxed);
                if (5..15).contains(&n) {
                    let b3 = Instant::now();
                    eprintln!(
                        "[VEGART_PIPE_DETAIL] ple={:.2}ms s0_bak={:.2}ms s0_meta={:.2}ms s0_cpu={:.2}ms s1_prep={:.2}ms s0_sync={:.2}ms h2d={:.2}ms s1_cpu={:.2}ms",
                        pending0.detail_ple_ms,
                        pending0.detail_bak_ms,
                        pending0.detail_meta_ms,
                        pending0.detail_s0_launch_ms,
                        pending0.detail_s1_prep_ms,
                        b1.duration_since(b0).as_secs_f64() * 1e3,
                        b2.duration_since(b1).as_secs_f64() * 1e3,
                        b3.duration_since(b2).as_secs_f64() * 1e3,
                    );
                }
            }
        }

        let t_s1_launch = if profile_enabled() {
            if let Some(ts) = pending0.t_submit {
                eprintln!(
                    "[VEGART_PROFILE] pipe_dec_s0_link bank={} n_tok={} n_seq={} s0_plus_link={:.2}ms",
                    bank,
                    total_tokens,
                    num_seqs,
                    ts.elapsed().as_secs_f64() * 1e3,
                );
            }
            Some(Instant::now())
        } else {
            None
        };

        st.bank_stage1_in_flight[bank] = Some(HipStage1Pending {
            batch_id: pending0.batch_id,
            inputs: pending0.inputs,
            all_decode_gpu: pending0.all_decode_gpu,
            deferred_mbox0_off,
            t_s1_launch,
        });

        Ok(DecodeStage1Handle {
            batch_id: handle.batch_id,
            replay_bank: handle.replay_bank,
            total_tokens,
            num_seqs,
            any_multi_decode: pending0.any_multi_decode,
            all_decode_gpu: pending0.all_decode_gpu,
        })
    }

    fn prestage_decode_stage1(&self, handle: &DecodeStage0Handle) -> Result<bool> {
        self.invalidate_s0_hoist();
        let bank = usize::from(handle.replay_bank & 1);
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        let pending0 = st.bank_stage0_in_flight[bank].as_ref().ok_or_else(|| {
            VegaError::Internal(format!(
                "prestage_decode_stage1: no Stage 0 batch in flight on bank {bank}"
            ))
        })?;
        if pending0.batch_id != handle.batch_id {
            return Err(VegaError::Internal(format!(
                "prestage_decode_stage1: batch_id mismatch ({} != {})",
                pending0.batch_id, handle.batch_id
            )));
        }
        // Only outcome-independent inputs are staged: step metadata and sampler parameters of a
        // text-only, fully GPU-sampled group without grammar masks (masks and M-RoPE positions are
        // uploaded at the bounce). Slot backups, rollbacks and the hidden-state bounce stay in
        // `bounce_and_launch_decode_stage1`, after the running group's outcome is committed.
        let eligible = !pending0.stage1_prepped
            && pending0.stage1_prestaged.is_none()
            && pending0.all_decode_gpu
            && pending0.mrope_pos.is_none()
            && pending0.inputs.iter().all(|d| {
                d.gpu_sample_rows
                    .as_ref()
                    .is_some_and(|rows| rows.iter().all(|r| r.grammar_mask.is_none()))
            });
        if !eligible {
            return Ok(false);
        }
        if st.stage1.bank_h2d_pending[STAGE1_PRESTAGE_META_BANK] {
            // The previous pre-staged launch's H2D reads of the staging slabs (normally finished:
            // its collect already synced `stage1.compute_stream`).
            st.stage1.bank_h2d_done[STAGE1_PRESTAGE_META_BANK].sync()?;
            st.stage1.bank_h2d_pending[STAGE1_PRESTAGE_META_BANK] = false;
        }
        let meta_bytes = pack_step_meta_pinned_bank(
            &mut st.stage1,
            STAGE1_PRESTAGE_META_BANK,
            &pending0.seq_offsets,
            &pending0.seq_pos,
            &pending0.slot_ids,
            &pending0.compute_final_logits,
            &pending0.output_row_indices,
            &pending0.page_table,
            &pending0.pt_offsets,
            &pending0.token_ids,
        )?;
        let gs = st.stage1.step_bufs.gpu_sample.as_mut().ok_or_else(|| {
            VegaError::Internal("Stage 1 gpu_sample buffers missing".into())
        })?;
        let flat_reqs: Vec<&GpuRowSampleRequest> = pending0
            .inputs
            .iter()
            .filter_map(|d| d.gpu_sample_rows.as_ref())
            .flatten()
            .collect();
        let sampler = gpu_sample_pack_inputs(gs.extras.h_in_slab_staged.as_mut_slice(), &flat_reqs)?;
        if let Some(p) = st.bank_stage0_in_flight[bank].as_mut() {
            p.stage1_prestaged = Some(PrestagedStage1 {
                meta_bytes,
                sampler,
            });
        }
        st.stats.decode_stage1_prestaged += 1;
        Ok(true)
    }

    fn collect_decode_stage1(&self, handle: DecodeStage1Handle) -> Result<Vec<DecodeSeqOutput>> {
        self.invalidate_s0_hoist();
        let bank = usize::from(handle.replay_bank & 1);
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        let pending1 = st.bank_stage1_in_flight[bank].take().ok_or_else(|| {
            VegaError::Internal(format!(
                "collect_decode_stage1: no Stage 1 batch in flight on bank {bank}"
            ))
        })?;
        if pending1.batch_id != handle.batch_id {
            return Err(VegaError::Internal(format!(
                "collect_decode_stage1: batch_id mismatch ({} != {})",
                pending1.batch_id, handle.batch_id
            )));
        }

        let total_tokens: usize = pending1.inputs.iter().map(|d| d.tokens.len()).sum();
        let mut decode_outputs = Vec::with_capacity(pending1.inputs.len());

        if pending1.all_decode_gpu {
            let sampled_all =
                Self::gpu_sample_contiguous_rows_collect(&mut st.stage1, total_tokens)?;
            if let Some(mbox0_off) = pending1.deferred_mbox0_off {
                let mbox0_slice = &st.decode_bounce[bank].as_slice()[mbox0_off..mbox0_off + 4];
                let mbox0_val = u32::from_le_bytes([
                    mbox0_slice[0],
                    mbox0_slice[1],
                    mbox0_slice[2],
                    mbox0_slice[3],
                ]);
                check_status("stage0_device_mailbox(pipe_dec_async)", mbox0_val as i32)?;
                st.stage0.bank_h2d_pending[bank] = false;
                if st.bank_stage0_in_flight[1 - bank].is_none()
                    && st.bank_stage1_in_flight[1 - bank].is_none()
                    && !st.stage0.rollback_pt_pending
                {
                    st.stage0_async_work_pending = false;
                }
            }
            let mut off = 0usize;
            for d in &pending1.inputs {
                let n = d.tokens.len();
                decode_outputs.push(DecodeSeqOutput {
                    seq_id: d.seq_id,
                    logits_per_token: Vec::new(),
                    gpu_sampled: Some(sampled_all[off..off + n].to_vec()),
                    post_token_gdn: Vec::new(),
                    post_token_taps: Vec::new(),
                    post_token_tail_idx: Vec::new(),
                });
                off += n;
            }
        } else {
            st.stage1.compute_stream.sync()?;
            if let Some(mbox0_off) = pending1.deferred_mbox0_off {
                let mbox0_slice = &st.decode_bounce[bank].as_slice()[mbox0_off..mbox0_off + 4];
                let mbox0_val = u32::from_le_bytes([
                    mbox0_slice[0],
                    mbox0_slice[1],
                    mbox0_slice[2],
                    mbox0_slice[3],
                ]);
                check_status("stage0_device_mailbox(pipe_dec_async)", mbox0_val as i32)?;
                st.stage0.bank_h2d_pending[bank] = false;
                if st.bank_stage0_in_flight[1 - bank].is_none()
                    && st.bank_stage1_in_flight[1 - bank].is_none()
                    && !st.stage0.rollback_pt_pending
                {
                    st.stage0_async_work_pending = false;
                }
            }
            let mbox1 = download_error_mailbox_sync(&st.stage1)?;
            check_status("stage1_device_mailbox(pipe_dec)", mbox1 as i32)?;

            let mut row_cursor = 0usize;
            for d in &pending1.inputs {
                let n = d.tokens.len();
                let use_gpu = n <= GPU_SAMPLE_MAX_ROWS
                    && d.gpu_sample_rows
                        .as_ref()
                        .is_some_and(|r| r.len() == n);
                if use_gpu {
                    let reqs: Vec<&GpuRowSampleRequest> =
                        d.gpu_sample_rows.as_ref().unwrap().iter().collect();
                    let sampled = Self::gpu_sample_contiguous_rows(
                        &mut st.stage1,
                        self.vocab_size,
                        row_cursor,
                        &reqs,
                        true,
                    )?;
                    decode_outputs.push(DecodeSeqOutput {
                        seq_id: d.seq_id,
                        logits_per_token: Vec::new(),
                        gpu_sampled: Some(sampled),
                        post_token_gdn: Vec::new(),
                        post_token_taps: Vec::new(),
                        post_token_tail_idx: Vec::new(),
                    });
                } else {
                    let slice_elems = n * self.vocab_size;
                    let mut logits_per_token = Vec::with_capacity(n);
                    if let Some(ref logits_buf) = st.stage1.step_bufs.logits_out {
                        if slice_elems <= st.logits_pinned.len() {
                            download_range_sync(
                                logits_buf,
                                row_cursor * self.vocab_size,
                                &mut st.logits_pinned.as_mut_slice()[..slice_elems],
                                &st.stage1.copy_d2h_stream,
                            )?;
                            let src = &st.logits_pinned.as_slice()[..slice_elems];
                            for r in 0..n {
                                logits_per_token.push(
                                    src[r * self.vocab_size..(r + 1) * self.vocab_size].to_vec(),
                                );
                            }
                        } else {
                            st.logits_host_buf.resize(slice_elems, 0.0f32);
                            download_range_sync(
                                logits_buf,
                                row_cursor * self.vocab_size,
                                &mut st.logits_host_buf[..slice_elems],
                                &st.stage1.copy_d2h_stream,
                            )?;
                            for r in 0..n {
                                logits_per_token.push(
                                    st.logits_host_buf
                                        [r * self.vocab_size..(r + 1) * self.vocab_size]
                                        .to_vec(),
                                );
                            }
                        }
                    }
                    decode_outputs.push(DecodeSeqOutput {
                        seq_id: d.seq_id,
                        logits_per_token,
                        gpu_sampled: None,
                        post_token_gdn: Vec::new(),
                        post_token_taps: Vec::new(),
                        post_token_tail_idx: Vec::new(),
                    });
                }
                row_cursor += n;
            }
        }

        // Both stage pairs of this bank completed before the sync above (Stage 1 ran behind Stage
        // 0's D2H), so these elapsed-time reads never wait.
        if let Some(tel) = st.decode_telemetry.as_mut() {
            tel.harvest_stage0(bank);
            tel.harvest_stage1(bank);
        }

        if let Some(t1) = pending1.t_s1_launch {
            eprintln!(
                "[VEGART_PROFILE] pipe_dec_s1_collect bank={} n_tok={} n_seq={} gpu_samp={} s1_ms={:.2}ms",
                bank,
                total_tokens,
                pending1.inputs.len(),
                u8::from(pending1.all_decode_gpu),
                t1.elapsed().as_secs_f64() * 1e3,
            );
        }

        st.stats.decode_sweeps += 1;
        st.stats.decode_tokens_total += total_tokens as u64;
        Ok(decode_outputs)
    }

    fn finalize_decode_group_verify(
        &self,
        replay_bank: u8,
        decisions: &[SlotVerifyDecision],
        defer_stage0_rollback: bool,
    ) -> Result<()> {
        self.invalidate_s0_hoist();
        if decisions.is_empty() {
            return Ok(());
        }
        let bank = usize::from(replay_bank & 1);
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;

        // Defensive guard: flush any unexpected prior deferred Stage 1 rollback before enqueueing new ones.
        if !st.pending_stage1_rollbacks.is_empty() {
            Self::flush_pending_stage1_rollbacks(st, false)?;
        }

        let mut pt_cursor_s0 = 0usize;
        let mut touched_s0 = false;
        let mut df2_ctx_items: Vec<VegaDFlash2CtxUpdateItem> = Vec::with_capacity(decisions.len());
        let mut df2_total_batch_tokens: u32 = 0;

        for &dec in decisions {
            match dec {
                SlotVerifyDecision::Commit {
                    slot_id,
                    committed_tokens,
                } => {
                    let s_idx = usize::from(slot_id.as_u16());
                    if bank == 1 && s_idx < st.solo_pw2_a_meta.len() {
                        st.solo_pw2_a_meta[s_idx] = None;
                    }
                    let Some(pending) = st.bank_verify[bank]
                        .get_mut(s_idx)
                        .and_then(Option::take)
                    else {
                        continue;
                    };
                    let n_keep = committed_tokens.min(pending.tokens.len());
                    if n_keep > 0 {
                        df2_total_batch_tokens = pending.total_batch_tokens;
                        df2_ctx_items.push(VegaDFlash2CtxUpdateItem {
                            slot_id: slot_id.as_u16(),
                            reserved: 0,
                            tok_lo: pending.tok_lo,
                            n_tok: n_keep as u32,
                            start_pos: pending.start_pos as u32,
                        });
                    }
                }
                SlotVerifyDecision::Rollback {
                    slot_id,
                    last_kept_idx,
                    kept_kv_len,
                    ..
                } => {
                    let s_idx = usize::from(slot_id.as_u16());
                    if bank == 1 && s_idx < st.solo_pw2_a_meta.len() {
                        st.solo_pw2_a_meta[s_idx] = None;
                    }
                    let pending = st.bank_verify[bank]
                        .get_mut(s_idx)
                        .and_then(Option::take)
                        .ok_or_else(|| {
                            VegaError::Internal(format!(
                                "finalize_decode_group_verify: missing bank {bank} pending verify for {slot_id}"
                            ))
                        })?;
                    let n_keep = last_kept_idx + 1;
                    if n_keep == 0
                        || n_keep > pending.tokens.len()
                        || pending.start_pos + n_keep != kept_kv_len
                    {
                        return Err(VegaError::InvalidLayout(format!(
                            "invalid pipelined verify rollback for {slot_id}: n_keep={n_keep}, len={}, start_pos={}, kept_kv_len={kept_kv_len}",
                            pending.tokens.len(),
                            pending.start_pos
                        )));
                    }

                    // 1. Defer Stage 1 rollback onto `pending_stage1_rollbacks` so `df2_ctx_update`
                    //    + `df2_draft` run IMMEDIATELY on GPU 1 (zero restore/replay ahead of draft!),
                    //    and Stage 1 rollback executes FOR FREE on GPU 1 while GPU 0 runs next Stage 0!
                    //    (DFlash2 only reads `stage0_tap_in`/`tap_out` and its own KV ring — 100% disjoint!)
                    st.pending_stage1_rollbacks.push(PendingStageRollback {
                        slot_id,
                        replay_tok_lo: pending.replay_tok_lo,
                        n_keep: n_keep as u32,
                        start_pos: pending.start_pos as u32,
                        mrope_delta: pending.mrope_delta,
                        page_table: pending.page_table.clone(),
                        backup_idx_page: pending.backup_idx_page,
                    });
                    df2_total_batch_tokens = pending.total_batch_tokens;
                    df2_ctx_items.push(VegaDFlash2CtxUpdateItem {
                        slot_id: slot_id.as_u16(),
                        reserved: 0,
                        tok_lo: pending.tok_lo,
                        n_tok: n_keep as u32,
                        start_pos: pending.start_pos as u32,
                    });

                    // 2. Stage 0 rollback (deferred onto `pending_stage0_rollbacks` when GPU 0 is busy
                    //    with the partner group, or skipped if already rolled back by `SoloPw2`!).
                    if !pending.stage0_rolled_back {
                        let mut prev = if pending.start_pos == 0 {
                            [-1i32; 2]
                        } else {
                            pending.pre_prev_tokens
                        };
                        for &tok in &pending.tokens[..n_keep] {
                            prev = [prev[1], tok.as_u32() as i32];
                        }
                        st.slot_prev_tokens[s_idx] = prev;

                        if defer_stage0_rollback {
                            st.pending_stage0_rollbacks.push(PendingStageRollback {
                                slot_id,
                                replay_tok_lo: pending.replay_tok_lo,
                                n_keep: n_keep as u32,
                                start_pos: pending.start_pos as u32,
                                mrope_delta: pending.mrope_delta,
                                page_table: pending.page_table,
                                backup_idx_page: pending.backup_idx_page,
                            });
                        } else {
                            if !touched_s0 && st.stage0.rollback_pt_pending {
                                // Wait ONLY for any earlier async Stage 0 rollback to finish reading
                                // `pinned_meta.rollback_pt` before overwriting it.
                                st.stage0.rollback_pt_done.sync()?;
                                st.stage0.rollback_pt_pending = false;
                            }
                            Self::save_or_restore_stage_backup(
                                &mut st.stage0,
                                slot_id,
                                pending.backup_idx_page,
                                true,
                            )?;
                            let pt_dev0 = upload_rollback_pt_packed(
                                &mut st.stage0,
                                &pending.page_table,
                                &mut pt_cursor_s0,
                            )?;
                            let ctx0_ptr: *const c_void =
                                (&st.stage0.ctx as *const VegaStageContext).cast();
                            let rc0 = unsafe {
                                vegart_stage_replay_rollback(
                                    ctx0_ptr,
                                    slot_id.as_u16(),
                                    pending.replay_tok_lo,
                                    n_keep as u32,
                                    pending.start_pos as u32,
                                    pending.mrope_delta,
                                    pt_dev0,
                                    pending.page_table.len() as u32,
                                    st.stage0.compute_stream.raw(),
                                )
                            };
                            check_status("vegart_stage_replay_rollback(pipe_s0)", rc0)?;
                            touched_s0 = true;
                        }
                    }
                }
            }
        }

        if touched_s0 {
            // Leave Stage 0 ReplaySSM rollback queued asynchronously on GPU 0 so it overlaps 100%
            // with GPU 1 `df2_ctx_update` + `df2_draft` (identical to `rollback_solo_pw2_stage0`).
            // Device 0 is already current from `vegart_stage_replay_rollback` above.
            st.stage0.rollback_pt_done.record(&st.stage0.compute_stream)?;
            st.stage0.rollback_pt_pending = true;
            st.stage0_async_work_pending = true;
        }

        if !df2_ctx_items.is_empty() {
            if let (Some(df2), Some(s0_taps)) = (&st.dflash2, &st.stage1.step_bufs.stage0_tap_in) {
                let rc_u = unsafe {
                    vegart_dflash2_context_update_batch(
                        (&df2.ctx as *const VegaDFlash2Context).cast(),
                        df2_ctx_items.len() as u32,
                        df2_ctx_items.as_ptr(),
                        df2_total_batch_tokens,
                        s0_taps.as_device_ptr(),
                        st.stage1.step_bufs.tap_out.as_device_ptr(),
                        st.stage1.compute_stream.raw(),
                    )
                };
                check_status("vegart_dflash2_context_update_batch(pipe)", rc_u)?;
            }
        }

        Ok(())
    }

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
        self.invalidate_s0_hoist();
        let s_idx = usize::from(slot_id.as_u16());
        if s_idx >= usize::from(self.max_slots) {
            return Err(VegaError::InvalidLayout(format!(
                "slot {slot_id} >= max_slots {}",
                self.max_slots
            )));
        }
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;

        if st.stage0.rollback_pt_pending {
            // Wait ONLY for any earlier async Stage 0 rollback to finish reading `pinned_meta.rollback_pt`
            // (WITHOUT syncing an in-flight `SoloPw2` Stage 0(B) on GPU 0!).
            st.stage0.rollback_pt_done.sync()?;
            st.stage0.rollback_pt_pending = false;
        }
        if wait_stage0_first {
            // Discard in-flight S0(B) bookkeeping without blocking CPU: Stage 0 restore + ReplaySSM
            // queues strictly FIFO behind S0(B) on `stage0.compute_stream` so Stage 1 rollback +
            // DFlash2 ctx update + next graphed DFlash2 draft overlap 100% with S0(B)'s tail!
            st.bank_stage0_in_flight[1] = None;
            st.bank_verify[1][s_idx] = None;
        }
        let a_meta = st.solo_pw2_a_meta[s_idx]
            .take()
            .or_else(|| st.bank_verify[0][s_idx].clone())
            .ok_or_else(|| {
                VegaError::Internal(format!(
                    "rollback_solo_pw2_stage0: missing bank 0 metadata for {slot_id}"
                ))
            })?;

        // Restore Stage 0's pre-A backup, then replay `bank0_n_keep` from bank 0 (+ optional `bank1_n_keep` from bank 1).
        Self::save_or_restore_stage_backup(&mut st.stage0, slot_id, a_meta.backup_idx_page, true)?;
        let pt_u32: Vec<u32> = page_table.iter().map(|p| p.as_u32()).collect();
        let mut pt_cursor = 0usize;
        let pt_dev = upload_rollback_pt_packed(&mut st.stage0, &pt_u32, &mut pt_cursor)?;
        st.stage0.rollback_pt_done.record(&st.stage0.compute_stream)?;
        st.stage0.rollback_pt_pending = true;
        let ctx0_ptr: *const c_void = (&st.stage0.ctx as *const VegaStageContext).cast();

        if bank0_n_keep > 0 {
            let rc0 = unsafe {
                vegart_stage_replay_rollback(
                    ctx0_ptr,
                    slot_id.as_u16(),
                    a_meta.replay_tok_lo,
                    bank0_n_keep as u32,
                    bank0_start_pos as u32,
                    a_meta.mrope_delta,
                    pt_dev,
                    pt_u32.len() as u32,
                    st.stage0.compute_stream.raw(),
                )
            };
            check_status("vegart_stage_replay_rollback(solo_pw2_a)", rc0)?;
        }

        let mut prev = if bank0_start_pos == 0 {
            [-1i32; 2]
        } else {
            a_meta.pre_prev_tokens
        };
        for &tok in a_meta.tokens.iter().take(bank0_n_keep) {
            prev = [prev[1], tok.as_u32() as i32];
        }

        if bank1_n_keep > 0 {
            let b_meta = st.bank_verify[1][s_idx].as_mut().ok_or_else(|| {
                VegaError::Internal(format!(
                    "rollback_solo_pw2_stage0: missing bank 1 metadata for {slot_id}"
                ))
            })?;
            let b_replay_lo = b_meta.replay_tok_lo;
            let b_mrope_delta = b_meta.mrope_delta;
            b_meta.stage0_rolled_back = true;
            for &tok in b_meta.tokens.iter().take(bank1_n_keep) {
                prev = [prev[1], tok.as_u32() as i32];
            }
            let rc1 = unsafe {
                vegart_stage_replay_rollback(
                    ctx0_ptr,
                    slot_id.as_u16(),
                    b_replay_lo,
                    bank1_n_keep as u32,
                    bank1_start_pos as u32,
                    b_mrope_delta,
                    pt_dev,
                    pt_u32.len() as u32,
                    st.stage0.compute_stream.raw(),
                )
            };
            check_status("vegart_stage_replay_rollback(solo_pw2_b)", rc1)?;
        }

        if let Some(ref mut m0) = st.bank_verify[0][s_idx] {
            m0.stage0_rolled_back = true;
        }
        st.slot_prev_tokens[s_idx] = prev;
        st.stage0_async_work_pending = true;
        Ok(())
    }

    fn prestage_stage0_backup(
        &self,
        slot_id: SlotId,
        start_pos: usize,
        page_table: &[PageId],
    ) -> Result<bool> {
        let s_idx = usize::from(slot_id.as_u16());
        if s_idx >= usize::from(self.max_slots) {
            return Err(VegaError::InvalidLayout(format!(
                "slot {slot_id} >= max_slots {}",
                self.max_slots
            )));
        }
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        st.s0_hoist.invalidate();
        if !s0_backup_hoist_enabled() {
            return Ok(false);
        }
        let Some(hw_page) = backup_hw_page(start_pos, page_table) else {
            return Ok(false);
        };
        // Only while Stage 0 is quiescent for this pipeline: no in-flight Stage 0 batch and the slot
        // is not owned by a pipelined prefill lane.
        if st.bank_stage0_in_flight.iter().any(Option::is_some)
            || st
                .prefill_lane
                .as_ref()
                .is_some_and(|l| l.slot() == slot_id)
        {
            return Ok(false);
        }
        // Deferred Stage 0 rollbacks land first (FIFO on `stage0.compute_stream`), so the copy sees the
        // exact state the next Stage 0 submit would back up.
        Self::flush_pending_stage0_rollbacks(st, false)?;
        Self::save_or_restore_stage_backup(&mut st.stage0, slot_id, hw_page, false)?;
        st.stage0_async_work_pending = true;
        st.s0_hoist.record(HoistedBackupKey {
            slot: slot_id,
            start_pos,
            hw_page,
        });
        Ok(true)
    }

    fn discard_solo_pw2_b(
        &self,
        slot_id: SlotId,
        a_committed: usize,
        start_pos: usize,
        a_len: usize,
        page_table: &[PageId],
        dec_a: SlotVerifyDecision,
    ) -> Result<()> {
        // Launch A's DFlash2 context update on GPU 1 FIRST, then queue the Stage 0 restore + replay on
        // GPU 0 (~50 host launches): the GPU 1 ctx update + next draft no longer wait behind them.
        // Bank 0's verify metadata is marked as already rolled back so finalize skips Stage 0; the
        // rollback below replays from the pre-A snapshot `solo_pw2_a_meta` taken when B was submitted.
        {
            let s_idx = usize::from(slot_id.as_u16());
            let mut st = self
                .state
                .lock()
                .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
            st.s0_hoist.invalidate();
            if s_idx >= st.solo_pw2_a_meta.len() || st.solo_pw2_a_meta[s_idx].is_none() {
                drop(st);
                // No pre-A snapshot (not a SoloPw2 A/B pair): keep the original order.
                self.rollback_solo_pw2_stage0(
                    slot_id,
                    a_committed,
                    0,
                    start_pos,
                    start_pos + a_len,
                    page_table,
                    true,
                )?;
                return self.finalize_decode_group_verify(0, &[dec_a], false);
            }
            if let Some(m0) = st.bank_verify[0][s_idx].as_mut() {
                m0.stage0_rolled_back = true;
            }
        }
        self.finalize_decode_group_verify(0, &[dec_a], false)?;
        self.rollback_solo_pw2_stage0(
            slot_id,
            a_committed,
            0,
            start_pos,
            start_pos + a_len,
            page_table,
            true,
        )
    }

    fn flush_deferred_stage0_rollbacks(&self) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        Self::flush_pending_stage0_rollbacks(&mut st_guard, true)?;
        Self::flush_pending_stage1_rollbacks(&mut st_guard, true)
    }

    fn copy_kv_block_d2h(&self, block: BlockId) -> Result<[Vec<u8>; 2]> {
        let mut res = self.copy_kv_blocks_d2h(&[block])?;
        Ok(res.pop().expect("1 block returned"))
    }

    fn copy_kv_block_h2d(&self, block: BlockId, stage_bytes: &[Vec<u8>; 2]) -> Result<()> {
        self.copy_kv_blocks_h2d(&[(block, stage_bytes)])
    }

    fn copy_kv_blocks_d2h(&self, blocks: &[BlockId]) -> Result<Vec<[Vec<u8>; 2]>> {
        if blocks.is_empty() {
            return Ok(Vec::new());
        }
        for &block in blocks {
            if block.as_u32() >= self.l1_block_capacity {
                return Err(VegaError::InvalidLayout(format!("block {block} out of bounds")));
            }
        }
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        Self::flush_pending_stage0_rollbacks(&mut st, true)?;
        Self::flush_pending_stage1_rollbacks(&mut st, true)?;
        let b0 = st.stage0.kv_block_bytes;
        let b1 = st.stage1.kv_block_bytes;
        let per_blk = b0 + b1;
        let batch_cap = (st.pinned_bounce.len() / per_blk.max(1)).max(1);
        let mut results = Vec::with_capacity(blocks.len());

        for chunk in blocks.chunks(batch_cap) {
            let bounce_ptr = st.pinned_bounce.as_mut_ptr();
            // Queue ALL Stage 0 and Stage 1 block D2H transfers asynchronously into disjoint slices
            // of `pinned_bounce`, then sync both GPUs ONCE per batch!
            for (i, &block) in chunk.iter().enumerate() {
                let off0 = i * per_blk;
                let off1 = off0 + b0;
                // SAFETY: `chunk.len() * per_blk <= pinned_bounce.len()`, disjoint slices per block/stage.
                let rc0 = unsafe {
                    vegart_kv_block_d2h(
                        StageId::Stage0.device_ordinal(),
                        st.stage0.kv_pool.as_device_ptr().cast(),
                        block.as_u32(),
                        bounce_ptr.add(off0).cast(),
                        b0,
                        st.stage0.copy_d2h_stream.raw(),
                    )
                };
                check_status("vegart_kv_block_d2h(0)", rc0)?;

                let rc1 = unsafe {
                    vegart_kv_block_d2h(
                        StageId::Stage1.device_ordinal(),
                        st.stage1.kv_pool.as_device_ptr().cast(),
                        block.as_u32(),
                        bounce_ptr.add(off1).cast(),
                        b1,
                        st.stage1.copy_d2h_stream.raw(),
                    )
                };
                check_status("vegart_kv_block_d2h(1)", rc1)?;
            }
            st.stage0.copy_d2h_stream.sync()?;
            st.stage1.copy_d2h_stream.sync()?;

            let bounce = st.pinned_bounce.as_slice();
            for i in 0..chunk.len() {
                let off0 = i * per_blk;
                let off1 = off0 + b0;
                let mut out0 = Vec::with_capacity(b0);
                out0.extend_from_slice(&bounce[off0..off0 + b0]);
                let mut out1 = Vec::with_capacity(b1);
                out1.extend_from_slice(&bounce[off1..off1 + b1]);
                results.push([out0, out1]);
            }
            st.stats.kv_d2h_bytes += (chunk.len() * per_blk) as u64;
        }
        Ok(results)
    }

    fn copy_kv_blocks_h2d(&self, transfers: &[(BlockId, &[Vec<u8>; 2])]) -> Result<()> {
        self.invalidate_s0_hoist();
        if transfers.is_empty() {
            return Ok(());
        }
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        Self::flush_pending_stage0_rollbacks(&mut st, true)?;
        Self::flush_pending_stage1_rollbacks(&mut st, true)?;
        let b0 = st.stage0.kv_block_bytes;
        let b1 = st.stage1.kv_block_bytes;
        for &(block, stage_bytes) in transfers {
            if block.as_u32() >= self.l1_block_capacity {
                return Err(VegaError::InvalidLayout(format!("block {block} out of bounds")));
            }
            if stage_bytes[0].len() != b0 || stage_bytes[1].len() != b1 {
                return Err(VegaError::InvalidLayout(
                    "KV block H2D slice lengths do not match stage block sizes".into(),
                ));
            }
        }
        let per_blk = b0 + b1;
        let batch_cap = (st.pinned_bounce.len() / per_blk.max(1)).max(1);

        for chunk in transfers.chunks(batch_cap) {
            {
                let bounce = st.pinned_bounce.as_mut_slice();
                for (i, &(_, stage_bytes)) in chunk.iter().enumerate() {
                    let off0 = i * per_blk;
                    let off1 = off0 + b0;
                    bounce[off0..off0 + b0].copy_from_slice(&stage_bytes[0]);
                    bounce[off1..off1 + b1].copy_from_slice(&stage_bytes[1]);
                }
            }
            let bounce_ptr = st.pinned_bounce.as_ptr();
            for (i, &(block, _)) in chunk.iter().enumerate() {
                let off0 = i * per_blk;
                let off1 = off0 + b0;
                // SAFETY: `chunk.len() * per_blk <= pinned_bounce.len()`, disjoint slices per block/stage.
                let rc0 = unsafe {
                    vegart_kv_block_h2d(
                        StageId::Stage0.device_ordinal(),
                        st.stage0.kv_pool.as_mut_device_ptr().cast(),
                        block.as_u32(),
                        bounce_ptr.add(off0).cast(),
                        b0,
                        st.stage0.copy_h2d_stream.raw(),
                    )
                };
                check_status("vegart_kv_block_h2d(0)", rc0)?;

                let rc1 = unsafe {
                    vegart_kv_block_h2d(
                        StageId::Stage1.device_ordinal(),
                        st.stage1.kv_pool.as_mut_device_ptr().cast(),
                        block.as_u32(),
                        bounce_ptr.add(off1).cast(),
                        b1,
                        st.stage1.copy_h2d_stream.raw(),
                    )
                };
                check_status("vegart_kv_block_h2d(1)", rc1)?;
            }
            st.stage0.copy_h2d_stream.sync()?;
            st.stage1.copy_h2d_stream.sync()?;
            st.stats.kv_h2d_bytes += (chunk.len() * per_blk) as u64;
        }
        Ok(())
    }

    fn cow_copy_partial_block(
        &self,
        src: BlockId,
        dst: BlockId,
        valid_tokens: usize,
    ) -> Result<()> {
        self.invalidate_s0_hoist();
        if src.as_u32() >= self.l1_block_capacity
            || dst.as_u32() >= self.l1_block_capacity
            || valid_tokens == 0
            || valid_tokens >= 64
        {
            return Err(VegaError::InvalidLayout(format!(
                "invalid partial CoW copy: src={src}, dst={dst}, valid_tokens={valid_tokens}"
            )));
        }
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        Self::flush_pending_stage0_rollbacks(st, true)?;
        Self::flush_pending_stage1_rollbacks(st, true)?;
        // Drain any prior async Stage 1 DFlash2 context update before `copy_h2d_stream` writes `stage0_tap_in`.
        st.stage1.compute_stream.sync()?;
        for rt in [&mut st.stage0, &mut st.stage1] {
            // SAFETY: Valid physical block IDs inside stage's contiguous KV pool.
            let rc = unsafe {
                vegart_cow_copy_partial_block(
                    rt.stage.device_ordinal(),
                    rt.kv_pool.as_mut_device_ptr().cast(),
                    src.as_u32(),
                    dst.as_u32(),
                    valid_tokens as u32,
                    rt.compute_stream.raw(),
                )
            };
            check_status("vegart_cow_copy_partial_block", rc)?;
            rt.compute_stream.sync()?;
        }
        st.stats.cow_partial_copies += 1;
        Ok(())
    }

    fn load_elastic_vision(&self) -> Result<u64> {
        self.invalidate_s0_hoist();
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        if let Some(ref vm) = st.vision_model {
            return Ok(vm.vram_bytes);
        }
        let path = self.vision_path.as_ref().ok_or_else(|| {
            VegaError::InvalidConfig("model.vision_path is not configured".into())
        })?;
        // Ensure Stage 0 compute stream is idle before allocating and uploading vision weights.
        Self::flush_pending_stage0_rollbacks(&mut st, true)?;
        st.stage0.compute_stream.sync()?;
        let vm = LoadedVisionModel::load(
            path,
            self.vision_max_tokens as usize,
            &st.stage0.copy_h2d_stream,
        )?;
        let bytes = vm.vram_bytes;
        st.vision_model = Some(vm);
        st.stats.vision_loaded = true;
        st.stats.vision_vram_bytes = bytes;
        Ok(bytes)
    }

    fn unload_elastic_vision(&self) -> Result<()> {
        self.invalidate_s0_hoist();
        let mut st = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        if st.vision_model.is_some() {
            st.stage0.compute_stream.sync()?;
            st.vision_model = None;
        }
        st.stats.vision_loaded = false;
        st.stats.vision_vram_bytes = 0;
        Ok(())
    }

    fn is_vision_loaded(&self) -> bool {
        self.state
            .lock()
            .map(|st| st.vision_model.is_some())
            .unwrap_or(false)
    }

    fn vision_geometry(&self) -> Option<VitGeometry> {
        self.vision_geom
    }

    fn encode_image(&self, prepared: &PreparedImage) -> Result<EncodedImage> {
        self.invalidate_s0_hoist();
        let mut st_guard = self
            .state
            .lock()
            .map_err(|_| VegaError::Internal("HipStageBackend mutex poisoned".into()))?;
        let st = &mut *st_guard;
        // Never overlap GPU 0 vision compute with pending Stage 0 LLM work.
        Self::flush_pending_stage0_rollbacks(st, true)?;
        st.stage0.compute_stream.sync()?;
        if st.vision_model.is_none() {
            let path = self.vision_path.as_ref().ok_or_else(|| {
                VegaError::InvalidRequest("vision encoder is not configured (--vision)".into())
            })?;
            let vm = LoadedVisionModel::load(
                path,
                self.vision_max_tokens as usize,
                &st.stage0.copy_h2d_stream,
            )?;
            st.stats.vision_loaded = true;
            st.stats.vision_vram_bytes = vm.vram_bytes;
            st.vision_model = Some(vm);
        }
        let rocblas = st.stage0._rocblas.raw();
        let vm = st.vision_model.as_mut().unwrap();
        let encoded = vm.encode(prepared, rocblas, &st.stage0.compute_stream)?;
        st.stats.vision_vram_bytes = vm.vram_bytes;
        Ok(encoded)
    }

    fn stats(&self) -> BackendStats {
        self.state
            .lock()
            .map(|st| {
                let mut s = st.stats.clone();
                s.s0_backup_hoists = st.s0_hoist.issued;
                s.s0_backup_hoist_hits = st.s0_hoist.hits;
                s.s0_backup_hoist_drops = st.s0_hoist.key_misses + st.s0_hoist.invalidations;
                s
            })
            .unwrap_or_default()
    }

    fn decode_stage_timings(&self) -> Option<DecodeStageTimings> {
        let st = self.state.lock().ok()?;
        st.decode_telemetry.as_ref().map(|t| t.timings.clone())
    }

    fn draft_calibration(&self) -> Option<DraftCalibrationStatus> {
        let mut cal = VegaDf2DraftCalibration {
            temp_scale: 1.0,
            depth_temp_scales: [1.0; VEGA_DF2_CAL_DEPTHS],
            draft_top_p: 0.0,
        };
        // SAFETY: Plain host-side read of the process-wide calibration into a local POD.
        let rc = unsafe { vegart_dflash2_get_draft_calibration(&mut cal) };
        (rc == VEGA_OK).then(|| DraftCalibrationStatus {
            temp_scale: cal.temp_scale,
            depth_temp_scales: cal.depth_temp_scales[..DFLASH2_MAX_DRAFT].to_vec(),
            draft_top_p: cal.draft_top_p,
        })
    }

    fn live_prefill_counters(&self) -> Option<(u64, u64)> {
        Some((
            self.live_prefill_sweeps.load(Ordering::Relaxed),
            self.live_prefill_tokens.load(Ordering::Relaxed),
        ))
    }
}
