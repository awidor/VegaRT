#![allow(dead_code)]

use std::ffi::c_void;

use vegart_core::{Result, VegaError};

pub const VEGART_FFI_ABI_VERSION: u32 = 5;
pub const VEGART_WEIGHTS_ABI_VERSION: u32 = 2;

/// Rust mirror of `VegaPlanarQ6KView` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaPlanarQ6KView {
    pub ql: *const i32,
    pub qh: *const i32,
    pub scales: *const i8,
    pub d: *const u16,
    pub n_in: u32,
    pub n_out: u32,
}

impl Default for VegaPlanarQ6KView {
    fn default() -> Self {
        Self {
            ql: std::ptr::null(),
            qh: std::ptr::null(),
            scales: std::ptr::null(),
            d: std::ptr::null(),
            n_in: 0,
            n_out: 0,
        }
    }
}

/// Rust mirror of `VegaSoaQ80View` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaSoaQ80View {
    pub qs: *const i8,
    pub d: *const u16,
    pub n_in: u32,
    pub n_out: u32,
}

impl Default for VegaSoaQ80View {
    fn default() -> Self {
        Self {
            qs: std::ptr::null(),
            d: std::ptr::null(),
            n_in: 0,
            n_out: 0,
        }
    }
}

/// Rust mirror of `VegaLayerMoeWeights` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaLayerMoeWeights {
    pub gu_quant_type: u32,
    pub down_quant_type: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub n_ff: u32,
    pub gu_row_bytes: u32,
    pub down_row_bytes: u32,
    pub reserved: u32,
    pub up_offset: u64,
    pub down_offset: u64,
    pub expert_ptrs: *const u64,
    pub router_bf16: *const u16,
    pub shexp_gate_bf16: *const u16,
    pub shexp_gate_w: *const c_void,
    pub shexp_up_w: *const c_void,
    pub shexp_down_w: *const c_void,
    pub shexp_gate_quant_type: u32,
    pub shexp_up_quant_type: u32,
    pub shexp_down_quant_type: u32,
    pub reserved2: u32,
    pub shexp_down_soa: VegaSoaQ80View,
    pub shexp_gate_q6k: VegaPlanarQ6KView,
    pub shexp_up_q6k: VegaPlanarQ6KView,
}

impl Default for VegaLayerMoeWeights {
    fn default() -> Self {
        Self {
            gu_quant_type: 0,
            down_quant_type: 0,
            n_experts: 0,
            top_k: 0,
            n_ff: 0,
            gu_row_bytes: 0,
            down_row_bytes: 0,
            reserved: 0,
            up_offset: 0,
            down_offset: 0,
            expert_ptrs: std::ptr::null(),
            router_bf16: std::ptr::null(),
            shexp_gate_bf16: std::ptr::null(),
            shexp_gate_w: std::ptr::null(),
            shexp_up_w: std::ptr::null(),
            shexp_down_w: std::ptr::null(),
            shexp_gate_quant_type: 0,
            shexp_up_quant_type: 0,
            shexp_down_quant_type: 0,
            reserved2: 0,
            shexp_down_soa: VegaSoaQ80View::default(),
            shexp_gate_q6k: VegaPlanarQ6KView::default(),
            shexp_up_q6k: VegaPlanarQ6KView::default(),
        }
    }
}

/// Rust mirror of `VegaHcWeights` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaHcWeights {
    pub w_norm: *const f32,
    pub w_down: *const u16,
    pub w_up: *const u16,
    pub w_inject: *const u16,
    pub weights_are_f16: u32,
    pub reserved: u32,
}

impl Default for VegaHcWeights {
    fn default() -> Self {
        Self {
            w_norm: std::ptr::null(),
            w_down: std::ptr::null(),
            w_up: std::ptr::null(),
            w_inject: std::ptr::null(),
            weights_are_f16: 0,
            reserved: 0,
        }
    }
}

/// Rust mirror of `VegaLayerWeights` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaLayerWeights {
    pub layer_idx: u32,
    pub is_qsa: u32,
    pub qsa_local_idx: u32,
    pub gdn_local_idx: u32,
    pub is_dflash2_tap: u32,
    pub tap_local_idx: u32,

    pub attn_hc: VegaHcWeights,
    pub moe_hc: VegaHcWeights,

    pub gdn_qkv_w: *const c_void,
    pub gdn_gate_w: *const c_void,
    pub gdn_out_w: *const c_void,
    pub gdn_out_soa: VegaSoaQ80View,
    pub gdn_qkv_q6k: VegaPlanarQ6KView,
    pub gdn_gate_q6k: VegaPlanarQ6KView,
    pub gdn_alpha_bf16: *const u16,
    pub gdn_beta_bf16: *const u16,
    pub gdn_dt_bias: *const f32,
    pub gdn_ssm_a: *const f32,
    pub gdn_conv1d_w: *const f32,
    pub gdn_ssm_norm: *const f32,
    pub gdn_qkv_quant: u32,
    pub gdn_gate_quant: u32,

    pub qsa_q_w: *const c_void,
    pub qsa_k_w: *const c_void,
    pub qsa_v_w: *const c_void,
    pub qsa_out_w: *const c_void,
    pub qsa_out_soa: VegaSoaQ80View,
    pub qsa_q_q6k: VegaPlanarQ6KView,
    pub qsa_idx_q_bf16: *const u16,
    pub qsa_idx_k_bf16: *const u16,
    pub qsa_q_norm: *const f32,
    pub qsa_k_norm: *const f32,
    pub qsa_idx_q_norm: *const f32,
    pub qsa_idx_k_norm: *const f32,
    pub qsa_q_quant: u32,
    pub qsa_k_quant: u32,
    pub qsa_v_quant: u32,
    pub qsa_reserved: u32,

    pub ple_key_w: *const c_void,
    pub ple_val_bf16: *const u16,
    pub ple_norm_key: *const f32,
    pub ple_norm_query: *const f32,
    pub ple_norm_conv: *const f32,
    pub ple_conv1d_f16: *const u16,
    pub ple_key_quant: u32,
    pub has_ple: u32,

    pub moe: VegaLayerMoeWeights,
}

impl Default for VegaLayerWeights {
    fn default() -> Self {
        Self {
            layer_idx: 0,
            is_qsa: 0,
            qsa_local_idx: 0,
            gdn_local_idx: 0,
            is_dflash2_tap: 0,
            tap_local_idx: 0,
            attn_hc: VegaHcWeights::default(),
            moe_hc: VegaHcWeights::default(),
            gdn_qkv_w: std::ptr::null(),
            gdn_gate_w: std::ptr::null(),
            gdn_out_w: std::ptr::null(),
            gdn_out_soa: VegaSoaQ80View::default(),
            gdn_qkv_q6k: VegaPlanarQ6KView::default(),
            gdn_gate_q6k: VegaPlanarQ6KView::default(),
            gdn_alpha_bf16: std::ptr::null(),
            gdn_beta_bf16: std::ptr::null(),
            gdn_dt_bias: std::ptr::null(),
            gdn_ssm_a: std::ptr::null(),
            gdn_conv1d_w: std::ptr::null(),
            gdn_ssm_norm: std::ptr::null(),
            gdn_qkv_quant: 0,
            gdn_gate_quant: 0,
            qsa_q_w: std::ptr::null(),
            qsa_k_w: std::ptr::null(),
            qsa_v_w: std::ptr::null(),
            qsa_out_w: std::ptr::null(),
            qsa_out_soa: VegaSoaQ80View::default(),
            qsa_q_q6k: VegaPlanarQ6KView::default(),
            qsa_idx_q_bf16: std::ptr::null(),
            qsa_idx_k_bf16: std::ptr::null(),
            qsa_q_norm: std::ptr::null(),
            qsa_k_norm: std::ptr::null(),
            qsa_idx_q_norm: std::ptr::null(),
            qsa_idx_k_norm: std::ptr::null(),
            qsa_q_quant: 0,
            qsa_k_quant: 0,
            qsa_v_quant: 0,
            qsa_reserved: 0,
            ple_key_w: std::ptr::null(),
            ple_val_bf16: std::ptr::null(),
            ple_norm_key: std::ptr::null(),
            ple_norm_query: std::ptr::null(),
            ple_norm_conv: std::ptr::null(),
            ple_conv1d_f16: std::ptr::null(),
            ple_key_quant: 0,
            has_ple: 0,
            moe: VegaLayerMoeWeights::default(),
        }
    }
}

/// Rust mirror of `VegaKvPoolDesc` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaKvPoolDesc {
    pub pool_base: *mut c_void,
    pub num_blocks: u32,
    pub qsa_layers: u32,
    pub k_row_bytes: u32,
    pub v_row_bytes: u32,
    pub idx_page_bytes: u32,
    pub block_bytes: u32,
}

/// Rust mirror of `VegaStageContext` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaStageContext {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stage_id: u32,
    pub n_layers: u32,
    pub n_embd: u32,
    pub vocab_size: u32,
    pub max_slots: u32,
    pub max_batch_tokens: u32,
    pub rms_eps: f32,
    pub reserved: u32,

    pub layers: *const VegaLayerWeights,
    pub kv_pool: VegaKvPoolDesc,

    pub gdn_slot_states: *mut c_void,
    pub ple_slot_hist: *mut c_void,
    pub qsa_idx_tails: *mut c_void,
    pub qsa_idx_dead: *mut c_void,
    pub tap_slot_rings: *mut c_void,

    pub tok_emb_w: *const c_void,
    pub tok_emb_quant: u32,
    pub tok_emb_row_bytes: u32,

    pub output_hc: VegaHcWeights,
    pub lm_head_q6k: VegaPlanarQ6KView,

    pub rope_cos_tab: *const f32,
    pub rope_sin_tab: *const f32,
    pub rope_max_pos: u32,
    pub rope_n_rot: u32,

    pub scratch_base: *mut c_void,
    pub scratch_bytes: u64,

    pub rocblas_handle: *mut c_void,

    pub replay_gdn_qkv: *mut c_void,
    pub replay_gdn_gate: *mut c_void,
    pub replay_gdn_beta: *mut c_void,
    pub replay_ple_norm: *mut c_void,
    pub replay_qsa_idx_k: *mut c_void,
    pub replay_max_tokens: u32,
    pub replay_reserved: u32,
}

/// Rust mirror of `VegaQ4TiledMat` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaQ4TiledMat {
    pub wq: *const i8,
    pub wd: *const u16,
}

impl Default for VegaQ4TiledMat {
    fn default() -> Self {
        Self {
            wq: std::ptr::null(),
            wd: std::ptr::null(),
        }
    }
}

/// Rust mirror of `VegaDFlash2LayerWeights` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaDFlash2LayerWeights {
    pub input_norm: *const f32,
    pub post_attn_norm: *const f32,
    pub attn_conv_base: *const f32,
    pub mlp_conv_base: *const f32,
    pub q_norm: *const f32,
    pub k_norm: *const f32,
    pub attn_conv_kp: VegaQ4TiledMat,
    pub mlp_conv_kp: VegaQ4TiledMat,
    pub q_proj: VegaQ4TiledMat,
    pub k_proj: VegaQ4TiledMat,
    pub v_proj: VegaQ4TiledMat,
    pub o_proj: VegaQ4TiledMat,
    pub gate_proj: VegaQ4TiledMat,
    pub up_proj: VegaQ4TiledMat,
    pub down_proj: VegaQ4TiledMat,
}

/// Rust mirror of `VegaDFlash2Context` in `kernels/include/vegart_weights.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaDFlash2Context {
    pub abi_version: u32,
    pub struct_size: u32,
    pub n_layers: u32,
    pub n_embd: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub inter_size: u32,
    pub window: u32,
    pub conv_group: u32,
    pub mask_token: u32,
    pub selector_rank: u32,
    pub vocab_size: u32,
    pub indexed_vocab_size: u32,
    pub max_slots: u32,
    pub ring_slots: u32,
    pub rms_eps: f32,
    pub rope_theta: f32,

    pub tok_emb_w: *const c_void,
    pub tok_emb_quant: u32,
    pub tok_emb_row_bytes: u32,
    pub target_head_q6k: VegaPlanarQ6KView,
    pub indexed_vocab_ids: *const i32,

    pub fc_weight: VegaQ4TiledMat,
    pub hidden_norm: *const f32,
    pub final_norm: *const f32,
    pub layers: *const VegaDFlash2LayerWeights,
    pub selector_proj: VegaQ4TiledMat,
    pub pred_codebook_q4: *const u8,
    pub succ_codebook_q4: *const u8,

    pub kv_rings_base: *mut c_void,
    pub ring_tags: *mut i64,
    pub slot_epochs: *mut i32,

    pub scratch_base: *mut c_void,
    pub scratch_bytes: u64,
}

pub type VegaStatus = i32;

pub const VEGA_OK: VegaStatus = 0;
pub const VEGA_ERR_INVALID_ARG: VegaStatus = 1;
pub const VEGA_ERR_HIP_RUNTIME: VegaStatus = 2;
pub const VEGA_ERR_OUT_OF_MEMORY: VegaStatus = 3;
pub const VEGA_ERR_UNSUPPORTED: VegaStatus = 4;
pub const VEGA_ERR_GRAPH_CAPTURE: VegaStatus = 5;
pub const VEGA_ERR_NAN_DETECTED: VegaStatus = 6;
pub const VEGA_ERR_NOT_READY: VegaStatus = 7;
pub const VEGA_ERR_ABI_MISMATCH: VegaStatus = 8;

pub const VEGA_STEP_FLAG_NONE: u32 = 0;
pub const VEGA_STEP_FLAG_BATCH_INVARIANT: u32 = 1 << 0;
pub const VEGA_STEP_FLAG_CAUSAL_IDX_POOLED: u32 = 1 << 1;
pub const VEGA_STEP_FLAG_RECORD_REPLAY: u32 = 1 << 2;

pub type VegaStreamHandle = *mut c_void;
pub type VegaEventHandle = *mut c_void;
pub type VegaGraphExecHandle = *mut c_void;

pub const VEGA_MEMCPY_H2D: i32 = 0;
pub const VEGA_MEMCPY_D2H: i32 = 1;
pub const VEGA_MEMCPY_D2D: i32 = 2;

pub const VEGA_BATCH_DECODE: u32 = 0;
pub const VEGA_BATCH_PREFILL: u32 = 1;
pub const VEGA_BATCH_MIXED: u32 = 2;
/// Mirror of `VEGA_DENSE_PREFILL_MIN_TOKENS`: non-decode sweeps at or above this size take the
/// rocBLAS dense paths, whose logits differ from the Q8_1 paths used below it.
pub const VEGA_DENSE_PREFILL_MIN_TOKENS: usize = 64;

/// Rust mirror of `VegaStageStepParams` in `kernels/include/vegart_ffi.h` (`ABI v2`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaStageStepParams {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stage_id: u32,
    pub batch_kind: u32,
    pub param_block_idx: u32,
    pub flags: u32,
    pub num_decode_seqs: u32,
    pub total_tokens: u32,
    pub num_seqs: u32,
    pub num_output_rows: u32,
    pub logits_stride: u32,
    pub num_checkpoints: u32,
    pub logits_capacity_elems: u64,
    pub gdn_snapshot_bytes: u64,
    pub tap_snapshot_bytes: u64,
    pub tail_idx_bytes: u64,

    pub seq_offsets: *const u32,
    pub seq_pos: *const u32,
    pub slot_ids: *const u16,
    pub compute_final_logits: *const u8,
    pub output_row_indices: *const u32,
    pub page_table: *const u32,
    pub pt_offsets: *const u32,
    pub token_ids: *const u32,
    pub ple_staging: *const c_void,
    pub hidden_io: *mut c_void,
    pub tap_out: *mut c_void,
    pub logits_out: *mut f32,

    pub checkpoint_seq_indices: *const u32,
    pub checkpoint_prefix_lens: *const u32,
    pub checkpoint_gdn_out: *mut c_void,
    pub checkpoint_tap_out: *mut c_void,

    pub post_token_gdn_out: *mut c_void,
    pub post_token_tap_out: *mut c_void,
    pub post_token_tail_idx_out: *mut c_void,

    pub gdn_rollback_ring: *mut c_void,
    pub gdn_ring_cursors: *mut u32,

    pub device_error_mailbox: *mut u32,

    pub vision_embd: *const f32,
    pub tok_vision_row: *const i32,
    pub tok_mrope_pos: *const u32,
    pub tok_idx_mrope_pos: *const u32,

    /// M16 coalesced prefill: make every `n_tok`-dependent kernel choice as for a solo sweep of this
    /// many tokens (`0` = `total_tokens`).
    pub class_tokens: u32,
    /// M16 coalesced prefill: one row segment per sequence (`0` / `1` = off); rocBLAS GEMMs and QSA
    /// page scoring then run once per segment.
    pub num_row_segments: u32,
    /// Host array of `num_row_segments` segment lengths summing to `total_tokens`, or null.
    pub row_segment_lens: *const u32,
}

/// Rust mirror of `VegaDFlash2DraftDesc` in `kernels/include/vegart_ffi.h` (`ABI v2`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaDFlash2CtxUpdateItem {
    pub slot_id: u16,
    pub reserved: u16,
    pub tok_lo: u32,
    pub n_tok: u32,
    pub start_pos: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaDFlash2DraftDesc {
    pub abi_version: u32,
    pub struct_size: u32,
    pub num_slots: u32,
    pub max_draft_tokens_per_slot: u32,
    pub draft_tokens_per_slot: *const u32,
    pub slot_ids: *const u16,
    pub seed_tokens: *const u32,
    pub next_positions: *const u32,
    pub rng_seeds: *const u64,
    pub tap_rings: *const c_void,
    pub out_draft_tokens: *mut u32,
    pub out_draft_counts: *mut u32,
    pub out_draft_probs: *mut f32,
    pub temperatures: *const f32,
    pub top_ps: *const f32,
    pub top_ks: *const u32,
    pub out_draft_q_toks: *mut u32,
    pub out_draft_q_probs: *mut f32,
}

/// `VegaSpecVerifyStats::flags`: the row ran exact Leviathan verification.
pub const VEGA_VERIFY_STAT_VALID: u32 = 1 << 0;
/// `VegaSpecVerifyStats::flags`: the draft was accepted.
pub const VEGA_VERIFY_STAT_ACCEPTED: u32 = 1 << 1;
/// `VegaSpecVerifyStats::flags`: rejected, and the residual token is the best q candidate other than the draft.
pub const VEGA_VERIFY_STAT_SIBLING_RANK2: u32 = 1 << 2;
/// `VegaSpecVerifyStats::flags`: rejected, and the residual token is the second-best q candidate other than the draft.
pub const VEGA_VERIFY_STAT_SIBLING_RANK3: u32 = 1 << 3;

/// Relative draft temperatures `r` of the counterfactual proposals in
/// `VegaSpecVerifyStats::cf_overlap` (`VEGA_VERIFY_CF_TEMPS`): entry `2 * i` re-tempers the stored
/// q to `T_draft * r[i]` untruncated, entry `2 * i + 1` also cuts it at the row's `top_p`.
pub const VERIFY_CF_REL_TEMPS: [f32; 8] = [0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5];
/// Number of counterfactual overlaps per verified row.
pub const VERIFY_CF_ALTS: usize = 2 * VERIFY_CF_REL_TEMPS.len();

/// Rust mirror of `VegaSpecVerifyStats` in `kernels/include/vegart_ffi.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct VegaSpecVerifyStats {
    pub overlap_sum: f32,
    pub p_mass_q_top1: f32,
    pub p_mass_q_top2: f32,
    pub p_mass_q_top3: f32,
    pub q_top1_mass: f32,
    pub p_mass_q_support: f32,
    pub flags: u32,
    pub reserved: u32,
    pub cf_overlap: [f32; VERIFY_CF_ALTS],
}

impl VegaSpecVerifyStats {
    /// Size of one record in a device output slab.
    pub const BYTES: usize = std::mem::size_of::<Self>();

    /// Decode one record from little-endian device output bytes (`gfx906` is little-endian).
    pub fn from_le_bytes(b: &[u8; Self::BYTES]) -> Self {
        let word = |o: usize| [b[o], b[o + 1], b[o + 2], b[o + 3]];
        Self {
            overlap_sum: f32::from_le_bytes(word(std::mem::offset_of!(Self, overlap_sum))),
            p_mass_q_top1: f32::from_le_bytes(word(std::mem::offset_of!(Self, p_mass_q_top1))),
            p_mass_q_top2: f32::from_le_bytes(word(std::mem::offset_of!(Self, p_mass_q_top2))),
            p_mass_q_top3: f32::from_le_bytes(word(std::mem::offset_of!(Self, p_mass_q_top3))),
            q_top1_mass: f32::from_le_bytes(word(std::mem::offset_of!(Self, q_top1_mass))),
            p_mass_q_support: f32::from_le_bytes(word(std::mem::offset_of!(Self, p_mass_q_support))),
            flags: u32::from_le_bytes(word(std::mem::offset_of!(Self, flags))),
            reserved: u32::from_le_bytes(word(std::mem::offset_of!(Self, reserved))),
            cf_overlap: std::array::from_fn(|i| {
                f32::from_le_bytes(word(std::mem::offset_of!(Self, cf_overlap) + 4 * i))
            }),
        }
    }
}

/// Number of per-depth entries in [`VegaDf2DraftCalibration`] (`VEGA_DF2_CAL_DEPTHS`).
pub const VEGA_DF2_CAL_DEPTHS: usize = 8;

/// Rust mirror of `VegaDf2DraftCalibration` in `kernels/include/vegart_ffi.h`: draft depth `i`
/// samples at `request_temp * clamp(temp_scale * depth_temp_scales[i], 0.25, 4.0)`, and
/// `draft_top_p <= 0` inherits the request `top_p` (`1.0` keeps all 16 candidates).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VegaDf2DraftCalibration {
    pub temp_scale: f32,
    pub depth_temp_scales: [f32; VEGA_DF2_CAL_DEPTHS],
    pub draft_top_p: f32,
}

/// Rust mirror of `VegaSampleDesc` in `kernels/include/vegart_ffi.h` (`ABI v4`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaSampleDesc {
    pub abi_version: u32,
    pub struct_size: u32,
    pub num_rows: u32,
    pub vocab_size: u32,
    pub logits_stride: u32,
    pub reserved: u32,
    pub logits: *const f32,
    pub grammar_bitmasks: *const u32,
    pub temperatures: *const f32,
    pub top_ps: *const f32,
    pub top_ks: *const u32,
    pub philox_seeds: *const u64,
    pub logical_positions: *const u32,
    pub out_tokens: *mut u32,
    pub out_token_logprobs: *mut f32,
    pub device_error_mailbox: *mut u32,
    pub draft_tokens: *const u32,
    pub draft_q_toks: *const u32,
    pub draft_q_probs: *const f32,
    pub out_verify_stats: *mut VegaSpecVerifyStats,
}

/// Rust mirror of `VegaVisionLayerWeights` in `kernels/include/vegart_ffi.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaVisionLayerWeights {
    pub qkv_w_f16: *const u16,
    pub qkv_b_f32: *const f32,
    pub o_w_f16: *const u16,
    pub o_b_f32: *const f32,
    pub up_w_f16: *const u16,
    pub up_b_f32: *const f32,
    pub down_w_f16: *const u16,
    pub down_b_f32: *const f32,
    pub ln1_w_f32: *const f32,
    pub ln1_b_f32: *const f32,
    pub ln2_w_f32: *const f32,
    pub ln2_b_f32: *const f32,
}

/// Rust mirror of `VegaVisionContext` in `kernels/include/vegart_ffi.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VegaVisionContext {
    pub abi_version: u32,
    pub struct_size: u32,
    pub device_ordinal: i32,
    pub n_layers: u32,
    pub width: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub ffn: u32,
    pub patch: u32,
    pub merge: u32,
    pub pos_grid: u32,
    pub merger_hidden: u32,
    pub out_dim: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub rocblas_handle: *mut c_void,
    pub patch_w_f16: *const u16,
    pub patch_b_f32: *const f32,
    pub pos_embd_f32: *const f32,
    pub post_ln_w_f32: *const f32,
    pub post_ln_b_f32: *const f32,
    pub mm0_w_f16: *const u16,
    pub mm0_b_f32: *const f32,
    pub mm2_w_f16: *const u16,
    pub mm2_b_f32: *const f32,
    pub layers: *const VegaVisionLayerWeights,
    pub scratch_base: *mut c_void,
    pub scratch_bytes: u64,
}

#[inline]
pub fn check_status(op: &'static str, code: VegaStatus) -> Result<()> {
    if code == VEGA_OK {
        Ok(())
    } else {
        Err(VegaError::Ffi { op, code })
    }
}

#[cfg(feature = "hip")]
unsafe extern "C" {
    pub fn vegart_device_count(out_count: *mut i32) -> VegaStatus;
    pub fn vegart_set_device(device_ordinal: i32) -> VegaStatus;
    pub fn vegart_stage_quiesce(device_ordinal: i32) -> VegaStatus;
    pub fn vegart_device_mem_info(
        device_ordinal: i32,
        out_free: *mut usize,
        out_total: *mut usize,
    ) -> VegaStatus;
    pub fn vegart_malloc(device_ordinal: i32, bytes: usize, out_ptr: *mut *mut c_void) -> VegaStatus;
    pub fn vegart_memset_zero(device_ordinal: i32, ptr: *mut c_void, bytes: usize) -> VegaStatus;
    pub fn vegart_free(device_ordinal: i32, ptr: *mut c_void) -> VegaStatus;
    pub fn vegart_host_malloc_pinned(bytes: usize, out_ptr: *mut *mut c_void) -> VegaStatus;
    pub fn vegart_host_free_pinned(ptr: *mut c_void) -> VegaStatus;
    pub fn vegart_memcpy_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;

    pub fn vegart_nemo_masked_stream(
        device: i32,
        cus: u32,
        out: *mut VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_stream_create(
        device_ordinal: i32,
        flags: u32,
        out_stream: *mut VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_stream_destroy(stream: VegaStreamHandle) -> VegaStatus;
    pub fn vegart_stream_sync(stream: VegaStreamHandle) -> VegaStatus;
    pub fn vegart_event_create(device_ordinal: i32, out_event: *mut VegaEventHandle) -> VegaStatus;
    pub fn vegart_event_create_timed(
        device_ordinal: i32,
        out_event: *mut VegaEventHandle,
    ) -> VegaStatus;
    pub fn vegart_event_destroy(event: VegaEventHandle) -> VegaStatus;
    pub fn vegart_event_record(event: VegaEventHandle, stream: VegaStreamHandle) -> VegaStatus;
    pub fn vegart_event_query(event: VegaEventHandle, out_complete: *mut i32) -> VegaStatus;
    pub fn vegart_event_sync(event: VegaEventHandle) -> VegaStatus;
    pub fn vegart_stream_wait_event(
        stream: VegaStreamHandle,
        event: VegaEventHandle,
    ) -> VegaStatus;
    pub fn vegart_event_elapsed_ms(
        start: VegaEventHandle,
        end: VegaEventHandle,
        out_ms: *mut f32,
    ) -> VegaStatus;

    pub fn vegart_graph_begin_capture(stream: VegaStreamHandle) -> VegaStatus;
    pub fn vegart_graph_end_capture(
        stream: VegaStreamHandle,
        out_graph: *mut VegaGraphExecHandle,
    ) -> VegaStatus;
    pub fn vegart_graph_end_capture_split(
        stream: VegaStreamHandle,
        head_nodes: u32,
        out_head: *mut VegaGraphExecHandle,
        out_tail: *mut VegaGraphExecHandle,
        out_total_nodes: *mut u32,
    ) -> VegaStatus;
    pub fn vegart_graph_launch(
        graph: VegaGraphExecHandle,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_graph_destroy(graph: VegaGraphExecHandle) -> VegaStatus;

    pub fn vegart_rocblas_create(device_ordinal: i32, out_handle: *mut *mut c_void) -> VegaStatus;
    pub fn vegart_rocblas_destroy(device_ordinal: i32, handle: *mut c_void) -> VegaStatus;

    pub fn vegart_stage0_forward(
        stage0_weights: *const c_void,
        params: *const VegaStageStepParams,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_stage1_forward(
        stage1_weights: *const c_void,
        params: *const VegaStageStepParams,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    /// M16: signature of every `n_tok`-dependent kernel choice of a solo prefill sweep of `n_tok` tokens.
    pub fn vegart_stage_prefill_class_signature(
        stage_weights: *const c_void,
        n_tok: u32,
        out_signature: *mut u64,
    ) -> VegaStatus;
    pub fn vegart_stage_save_restore_idx_page(
        stage_weights: *const c_void,
        hw_page: u32,
        backup_buf: *mut c_void,
        is_restore: i32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_stage_backup_slot_state(
        stage_weights: *const c_void,
        slot_id: u16,
        hw_page: u32,
        gdn_backup_slot: *mut c_void,
        gdn_bytes: usize,
        ple_backup_slot: *mut c_void,
        ple_bytes: usize,
        qsa_tails_backup_slot: *mut c_void,
        qsa_tails_bytes: usize,
        qsa_dead_backup_slot: *mut c_void,
        qsa_dead_bytes: usize,
        idx_page_backup_slot: *mut c_void,
        is_restore: i32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_stage_replay_rollback(
        stage_weights: *const c_void,
        slot_id: u16,
        tok_lo: u32,
        n_keep: u32,
        start_pos: u32,
        mrope_delta: u32,
        page_table_dev: *const u32,
        page_table_len: u32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_dflash2_context_update(
        dflash2_weights: *const c_void,
        slot_id: u16,
        tok_lo: u32,
        total_batch_tokens: u32,
        n_tok: u32,
        start_pos: u32,
        stage0_taps: *const f32,
        stage1_taps: *const f32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_dflash2_context_update_batch(
        dflash2_weights: *const c_void,
        num_items: u32,
        items: *const VegaDFlash2CtxUpdateItem,
        total_batch_tokens: u32,
        stage0_taps: *const f32,
        stage1_taps: *const f32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_dflash2_draft_batch(
        dflash2_weights: *const c_void,
        desc: *const VegaDFlash2DraftDesc,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_dflash2_upload_draft_graph_args(
        dflash2_weights: *const c_void,
        num_slots: u32,
        slot_ids: *const u16,
        seed_tokens: *const u32,
        next_positions: *const u32,
        temperatures: *const f32,
        top_ps: *const f32,
        top_ks: *const u32,
        rng_seeds: *const u64,
        pinned_staging_host: *mut c_void,
        out_n_splits: *mut u32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_dflash2_set_draft_calibration(cal: *const VegaDf2DraftCalibration) -> VegaStatus;
    pub fn vegart_dflash2_get_draft_calibration(out: *mut VegaDf2DraftCalibration) -> VegaStatus;
    pub fn vegart_dflash2_draft_batch_graph_body(
        dflash2_weights: *const c_void,
        num_slots: u32,
        draft_tokens_per_slot: u32,
        n_splits: u32,
        out_draft_tokens: *mut u32,
        out_draft_q_toks: *mut u32,
        out_draft_q_probs: *mut f32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_gpu_sample_batch(
        desc: *const VegaSampleDesc,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_nemo_labels(
        logits: *const f32,
        ids: *const u32,
        count: u32,
        output: *mut u32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_nemo_sample(
        desc: *const VegaSampleDesc,
        params: *const u32,
        scratch: *mut c_void,
        scratch_bytes: usize,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_gpu_sample_batch_fast(
        desc: *const VegaSampleDesc,
        scratch: *mut c_void,
        scratch_bytes: usize,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_cow_copy_partial_block(
        device_ordinal: i32,
        kv_pool_base: *mut c_void,
        src_block_id: u32,
        dst_block_id: u32,
        valid_tokens: u32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_gdn_snapshot_d2h(
        device_ordinal: i32,
        gdn_slots_base: *const c_void,
        slot_id: u16,
        host_pinned_dst: *mut c_void,
        bytes: usize,
        copy_stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_gdn_restore_h2d(
        device_ordinal: i32,
        gdn_slots_base: *mut c_void,
        slot_id: u16,
        host_pinned_src: *const c_void,
        bytes: usize,
        copy_stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_gdn_restore_h2d_range(
        device_ordinal: i32,
        gdn_slots_base: *mut c_void,
        slot_id: u16,
        slot_bytes: usize,
        offset: usize,
        host_pinned_src: *const c_void,
        bytes: usize,
        copy_stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_kv_block_d2h(
        device_ordinal: i32,
        kv_pool_base: *const c_void,
        block_id: u32,
        host_pinned_dst: *mut c_void,
        block_bytes: usize,
        copy_stream: VegaStreamHandle,
    ) -> VegaStatus;
    pub fn vegart_kv_block_h2d(
        device_ordinal: i32,
        kv_pool_base: *mut c_void,
        block_id: u32,
        host_pinned_src: *const c_void,
        block_bytes: usize,
        copy_stream: VegaStreamHandle,
    ) -> VegaStatus;

    pub fn vegart_vision_forward(
        ctx: *const VegaVisionContext,
        chw_f32_dev: *const f32,
        width_px: u32,
        height_px: u32,
        out_embd_dev: *mut f32,
        stream: VegaStreamHandle,
    ) -> VegaStatus;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn verify_stats_decode_from_device_bytes() {
        let want = VegaSpecVerifyStats {
            overlap_sum: 0.625,
            p_mass_q_top1: 0.5,
            p_mass_q_top2: 0.75,
            p_mass_q_top3: 0.875,
            q_top1_mass: 0.4375,
            p_mass_q_support: 0.9375,
            flags: VEGA_VERIFY_STAT_VALID | VEGA_VERIFY_STAT_SIBLING_RANK3,
            reserved: 0,
            cf_overlap: std::array::from_fn(|i| 0.5 + i as f32 / 64.0),
        };
        let mut bytes = [0u8; VegaSpecVerifyStats::BYTES];
        for (i, w) in [
            want.overlap_sum.to_bits(),
            want.p_mass_q_top1.to_bits(),
            want.p_mass_q_top2.to_bits(),
            want.p_mass_q_top3.to_bits(),
            want.q_top1_mass.to_bits(),
            want.p_mass_q_support.to_bits(),
            want.flags,
            want.reserved,
        ]
        .into_iter()
        .chain(want.cf_overlap.iter().map(|x| x.to_bits()))
        .enumerate()
        {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        assert_eq!(VegaSpecVerifyStats::from_le_bytes(&bytes), want);
    }

    #[test]
    fn ffi_descriptors_have_zero_hidden_padding_on_64bit() {
        let ptr_sz = size_of::<*const c_void>();
        assert_eq!(align_of::<VegaStageStepParams>(), 8);
        // ABI v5 appends `class_tokens` + `num_row_segments` (8 B) and `row_segment_lens`.
        assert_eq!(
            size_of::<VegaStageStepParams>(),
            14 * 4 + 4 * 8 + 27 * ptr_sz
        );
        assert_eq!(align_of::<VegaVisionLayerWeights>(), 8);
        assert_eq!(size_of::<VegaVisionLayerWeights>(), 12 * ptr_sz);
        assert_eq!(align_of::<VegaVisionContext>(), 8);
        // 15 x u32/i32/f32 = 60 B -> 4 B pad before first ptr -> 64 + 12 * ptr_sz + 8
        assert_eq!(size_of::<VegaVisionContext>(), 64 + 12 * ptr_sz + 8);
        assert_eq!(align_of::<VegaDFlash2CtxUpdateItem>(), 4);
        assert_eq!(size_of::<VegaDFlash2CtxUpdateItem>(), 16);
        assert_eq!(align_of::<VegaDFlash2DraftDesc>(), 8);
        assert_eq!(size_of::<VegaDFlash2DraftDesc>(), 4 * 4 + 14 * ptr_sz);
        assert_eq!(align_of::<VegaSampleDesc>(), 8);
        assert_eq!(size_of::<VegaSampleDesc>(), 6 * 4 + 14 * ptr_sz);
        assert_eq!(align_of::<VegaSpecVerifyStats>(), 4);
        assert_eq!(size_of::<VegaSpecVerifyStats>(), 32 + 4 * VERIFY_CF_ALTS);
        assert_eq!(std::mem::offset_of!(VegaSpecVerifyStats, cf_overlap), 32);
        assert_eq!(std::mem::offset_of!(VegaSpecVerifyStats, q_top1_mass), 16);
        assert_eq!(std::mem::offset_of!(VegaSpecVerifyStats, flags), 24);
        assert_eq!(align_of::<VegaDf2DraftCalibration>(), 4);
        assert_eq!(size_of::<VegaDf2DraftCalibration>(), 40);

        // Verify `vegart_weights.h` ABI v2 descriptors also have zero hidden padding on 64-bit.
        assert_eq!(align_of::<VegaPlanarQ6KView>(), 8);
        assert_eq!(size_of::<VegaPlanarQ6KView>(), 4 * ptr_sz + 2 * 4);
        assert_eq!(align_of::<VegaSoaQ80View>(), 8);
        assert_eq!(size_of::<VegaSoaQ80View>(), 2 * ptr_sz + 2 * 4);
        assert_eq!(align_of::<VegaLayerMoeWeights>(), 8);
        assert_eq!(
            size_of::<VegaLayerMoeWeights>(),
            12 * 4 + 2 * 8 + 6 * ptr_sz + size_of::<VegaSoaQ80View>() + 2 * size_of::<VegaPlanarQ6KView>()
        );
        assert_eq!(align_of::<VegaHcWeights>(), 8);
        assert_eq!(size_of::<VegaHcWeights>(), 4 * ptr_sz + 8);
        assert_eq!(align_of::<VegaLayerWeights>(), 8);
        assert_eq!(size_of::<VegaLayerWeights>(), 720);
        assert_eq!(align_of::<VegaKvPoolDesc>(), 8);
        assert_eq!(size_of::<VegaKvPoolDesc>(), ptr_sz + 6 * 4);
        assert_eq!(align_of::<VegaStageContext>(), 8);
        assert_eq!(size_of::<VegaStageContext>(), 312);
        assert_eq!(align_of::<VegaQ4TiledMat>(), 8);
        assert_eq!(size_of::<VegaQ4TiledMat>(), 16);
        assert_eq!(align_of::<VegaDFlash2LayerWeights>(), 8);
        assert_eq!(size_of::<VegaDFlash2LayerWeights>(), 192);
        assert_eq!(align_of::<VegaDFlash2Context>(), 8);
        assert_eq!(size_of::<VegaDFlash2Context>(), 248);
    }
}
