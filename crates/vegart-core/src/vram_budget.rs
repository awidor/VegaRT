use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::geometry::ModelSpec;
use crate::ids::{StageId, TOKENS_PER_BLOCK};

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * 1024 * 1024;

/// Validated usable VRAM per AMD Radeon Instinct MI50 32GB (`32,752 MiB`).
pub const MI50_USABLE_VRAM_BYTES: u64 = 32_752 * MIB;

/// Default dedicated prompt buffer per GPU (`1.16 GiB`, zero PCIe prompt loans).
pub const DEFAULT_PROMPT_BUF_BYTES_PER_GPU: u64 = 1_188 * MIB;

/// Default VRAM safety margin per GPU (`300 MiB`).
pub const DEFAULT_SAFETY_MARGIN_BYTES_PER_GPU: u64 = 300 * MIB;

/// Input parameters for computing an exact dual-MI50 VRAM and 3-tier HiCache budget.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VramBudgetInput {
    /// Usable VRAM per GPU (`32,752 MiB` on MI50 32GB).
    pub usable_vram_per_gpu: [u64; 2],
    /// Resident model weights (experts + dense + embeddings + LM head) per GPU.
    pub model_weights_per_gpu: [u64; 2],
    /// Optional FP16 dense prefill weight cache (`W16`) per GPU (`0` when direct INT8 prefill is enabled).
    pub dense_w16_cache_per_gpu: [u64; 2],
    /// DFlash2 drafter weights on Stage 1 (`~412 MiB`).
    pub dflash2_weights_stage1: u64,
    /// Dedicated prompt scratch buffer per GPU (`~1.16 GiB`).
    pub prompt_buf_per_gpu: [u64; 2],
    /// Safety margin per GPU (`300 MiB`).
    pub safety_margin_per_gpu: [u64; 2],
    /// Layer split (`layers 0..layer_split` on GPU 0, `layer_split..n_layers` on GPU 1).
    pub layer_split: u16,
    /// Concurrent active sequence slots (`4..=16`).
    pub max_active_slots: u16,
    /// Reserve `~1,000 MiB` on GPU 0 for elastic BF16 vision loading.
    pub elastic_vision_enabled: bool,
    /// L2 pinned host-RAM HiCache budget (`48..=64 GiB` default).
    pub l2_ram_budget_bytes: u64,
    /// Fraction of L2 RAM reserved for FP32 GDN + DFlash2 tap snapshots (rest holds spilled KV).
    pub l2_gdn_fraction: f64,
    /// L3 NVMe persistence budget (`200..=500 GiB` default).
    pub l3_nvme_budget_bytes: u64,
}

impl VramBudgetInput {
    /// Balanced + Elastic Vision deployment profile for dual 32 GiB MI50 GPUs.
    pub fn balanced_mi50_profile(max_active_slots: u16, include_w16_cache: bool) -> Self {
        // Calibrated against measured dual-MI50 memory usage:
        // Stage 0 (25 layers): ~26.7 GiB weights + ~1.16 GiB prompt + 1.0 GiB elastic vision + GDN + 300 MiB margin
        // Stage 1 (23 layers + LM head): ~26.4 GiB weights + ~412 MiB DFlash2 + ~1.16 GiB prompt + GDN + rings + margin
        // Leaving ~2.5 GiB/GPU with W16 (4 slots) or ~3.0 GiB/GPU without W16 (4 slots) / ~2.7 GiB/GPU (8 slots).
        let w16 = if include_w16_cache { 512 * MIB } else { 0 };
        Self {
            usable_vram_per_gpu: [MI50_USABLE_VRAM_BYTES, MI50_USABLE_VRAM_BYTES],
            model_weights_per_gpu: [27_000 * MIB, 26_960 * MIB],
            dense_w16_cache_per_gpu: [w16, w16],
            dflash2_weights_stage1: 412 * MIB,
            prompt_buf_per_gpu: [
                DEFAULT_PROMPT_BUF_BYTES_PER_GPU,
                DEFAULT_PROMPT_BUF_BYTES_PER_GPU,
            ],
            safety_margin_per_gpu: [
                DEFAULT_SAFETY_MARGIN_BYTES_PER_GPU,
                DEFAULT_SAFETY_MARGIN_BYTES_PER_GPU,
            ],
            layer_split: 25,
            max_active_slots,
            elastic_vision_enabled: true,
            l2_ram_budget_bytes: 56 * GIB,
            l2_gdn_fraction: 0.88,
            l3_nvme_budget_bytes: 300 * GIB,
        }
    }
}

/// Per-stage VRAM breakdown.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StageVramBreakdown {
    pub stage: StageId,
    pub usable_bytes: u64,
    pub weights_bytes: u64,
    pub w16_cache_bytes: u64,
    pub dflash2_weights_bytes: u64,
    pub prompt_buf_bytes: u64,
    pub gdn_slots_bytes: u64,
    pub dflash2_rings_bytes: u64,
    pub elastic_vision_bytes: u64,
    pub safety_margin_bytes: u64,
    pub fixed_total_bytes: u64,
    pub kv_pool_available_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub kv_block_bytes: u64,
    pub max_blocks_on_stage: u32,
}

/// Complete validated VRAM + 3-tier HiCache capacity plan.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VramBudgetPlan {
    pub stages: [StageVramBreakdown; 2],
    /// Unified L1 block count (`min(stage0, stage1)` so both GPUs share identical `BlockId`s).
    pub l1_kv_blocks: u32,
    /// Unique physical KV+indexer tokens resident in L1 VRAM (`l1_kv_blocks * 64`).
    pub l1_physical_tokens: u64,
    /// Physical tokens per `1 GiB` per GPU (on the constraining stage).
    pub tokens_per_gib_per_gpu: u64,
    /// Exact FP32 GDN + PLE conv snapshot bytes (both stages combined).
    pub gdn_snapshot_bytes: u64,
    /// Combined 64-token KV+indexer block bytes across both stages (for L2/L3 spill sizing).
    pub combined_kv_block_bytes: u64,
    /// Maximum FP32 GDN + tap snapshots fitting in L2 pinned host RAM.
    pub l2_gdn_snapshot_capacity: u32,
    /// Maximum spilled 64-token KV blocks fitting in L2 pinned host RAM.
    pub l2_kv_spill_blocks: u32,
    /// Total tokens represented by `l2_kv_spill_blocks`.
    pub l2_kv_spill_tokens: u64,
    /// Configured L3 NVMe persistence budget in bytes.
    pub l3_nvme_budget_bytes: u64,
}

impl VramBudgetPlan {
    /// Compute and validate the dual-MI50 VRAM and 3-tier HiCache capacity plan.
    pub fn compute(spec: &dyn ModelSpec, input: &VramBudgetInput) -> Result<Self> {
        spec.validate_split(input.layer_split)?;
        if input.max_active_slots == 0 || input.max_active_slots > 64 {
            return Err(VegaError::InvalidConfig(format!(
                "max_active_slots={} must be in 1..=64",
                input.max_active_slots
            )));
        }
        if !(0.05..=0.98).contains(&input.l2_gdn_fraction) {
            return Err(VegaError::InvalidConfig(format!(
                "l2_gdn_fraction={} must be in 0.05..=0.98",
                input.l2_gdn_fraction
            )));
        }

        let geom = spec.geometry();
        let slots = u64::from(input.max_active_slots);

        let build_stage = |stage: StageId| -> Result<StageVramBreakdown> {
            let idx = stage.index();
            let usable = input.usable_vram_per_gpu[idx];
            let weights = input.model_weights_per_gpu[idx];
            let w16 = input.dense_w16_cache_per_gpu[idx];
            let df2_w = match stage {
                StageId::Stage0 => 0,
                StageId::Stage1 => input.dflash2_weights_stage1,
            };
            let prompt_buf = input.prompt_buf_per_gpu[idx];
            let gdn_slots = spec.gdn_bytes_per_slot_stage(stage, input.layer_split) * slots;
            let df2_rings = match stage {
                StageId::Stage0 => 0,
                StageId::Stage1 => geom.dflash2_ring_bytes_per_slot * slots,
            };
            let vision = match stage {
                StageId::Stage0 if input.elastic_vision_enabled => geom.elastic_vision_vram_bytes,
                _ => 0,
            };
            let safety = input.safety_margin_per_gpu[idx];

            let fixed_total = weights
                .saturating_add(w16)
                .saturating_add(df2_w)
                .saturating_add(prompt_buf)
                .saturating_add(gdn_slots)
                .saturating_add(df2_rings)
                .saturating_add(vision)
                .saturating_add(safety);

            if fixed_total >= usable {
                return Err(VegaError::VramBudgetExceeded {
                    stage,
                    required_bytes: fixed_total,
                    available_bytes: usable,
                    detail: "100% resident weights + fixed buffers leave zero room for L1 KV pool"
                        .to_string(),
                });
            }

            let kv_avail = usable - fixed_total;
            let kv_per_tok = spec.kv_bytes_per_token_stage(stage, input.layer_split);
            let kv_blk_bytes = spec.kv_block_bytes_stage(stage, input.layer_split);
            if kv_blk_bytes == 0 {
                return Err(VegaError::InvalidConfig(format!(
                    "stage {stage} has 0 QSA/attention layers"
                )));
            }
            let max_blocks = u32::try_from(kv_avail / kv_blk_bytes).unwrap_or(u32::MAX);
            if max_blocks == 0 {
                return Err(VegaError::VramBudgetExceeded {
                    stage,
                    required_bytes: fixed_total + kv_blk_bytes,
                    available_bytes: usable,
                    detail: "insufficient remaining VRAM for even one 64-token KV block".to_string(),
                });
            }

            Ok(StageVramBreakdown {
                stage,
                usable_bytes: usable,
                weights_bytes: weights,
                w16_cache_bytes: w16,
                dflash2_weights_bytes: df2_w,
                prompt_buf_bytes: prompt_buf,
                gdn_slots_bytes: gdn_slots,
                dflash2_rings_bytes: df2_rings,
                elastic_vision_bytes: vision,
                safety_margin_bytes: safety,
                fixed_total_bytes: fixed_total,
                kv_pool_available_bytes: kv_avail,
                kv_bytes_per_token: kv_per_tok,
                kv_block_bytes: kv_blk_bytes,
                max_blocks_on_stage: max_blocks,
            })
        };

        let s0 = build_stage(StageId::Stage0)?;
        let s1 = build_stage(StageId::Stage1)?;

        let l1_kv_blocks = s0.max_blocks_on_stage.min(s1.max_blocks_on_stage);
        let l1_physical_tokens = u64::from(l1_kv_blocks) * u64::from(TOKENS_PER_BLOCK);
        let max_kv_per_tok = s0.kv_bytes_per_token.max(s1.kv_bytes_per_token);
        let tokens_per_gib_per_gpu = GIB / max_kv_per_tok;

        let gdn_snapshot_bytes = spec.total_gdn_snapshot_bytes(input.layer_split);
        let combined_kv_block_bytes = s0.kv_block_bytes + s1.kv_block_bytes;

        let gdn_and_tap_bytes = gdn_snapshot_bytes.saturating_add(geom.dflash2_tap_snapshot_bytes);
        let l2_gdn_budget = (input.l2_ram_budget_bytes as f64 * input.l2_gdn_fraction) as u64;
        let l2_kv_budget = input.l2_ram_budget_bytes.saturating_sub(l2_gdn_budget);

        let l2_gdn_snapshot_capacity =
            u32::try_from(l2_gdn_budget / gdn_and_tap_bytes.max(1)).unwrap_or(u32::MAX);
        let l2_kv_spill_blocks =
            u32::try_from(l2_kv_budget / combined_kv_block_bytes.max(1)).unwrap_or(u32::MAX);
        let l2_kv_spill_tokens = u64::from(l2_kv_spill_blocks) * u64::from(TOKENS_PER_BLOCK);

        Ok(Self {
            stages: [s0, s1],
            l1_kv_blocks,
            l1_physical_tokens,
            tokens_per_gib_per_gpu,
            gdn_snapshot_bytes,
            combined_kv_block_bytes,
            l2_gdn_snapshot_capacity,
            l2_kv_spill_blocks,
            l2_kv_spill_tokens,
            l3_nvme_budget_bytes: input.l3_nvme_budget_bytes,
        })
    }
}

impl fmt::Display for VramBudgetPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== VegaRT Dual-MI50 VRAM & 3-Tier HiCache Plan ===")?;
        for s in &self.stages {
            writeln!(
                f,
                "  {}: usable={:.1} MiB | weights={:.1} MiB | w16={:.1} MiB | df2_w={:.1} MiB | prompt={:.1} MiB | gdn={:.1} MiB | df2_rings={:.1} MiB | vision={:.1} MiB | margin={:.1} MiB | L1_KV={:.2} GiB ({} blks)",
                s.stage,
                s.usable_bytes as f64 / MIB as f64,
                s.weights_bytes as f64 / MIB as f64,
                s.w16_cache_bytes as f64 / MIB as f64,
                s.dflash2_weights_bytes as f64 / MIB as f64,
                s.prompt_buf_bytes as f64 / MIB as f64,
                s.gdn_slots_bytes as f64 / MIB as f64,
                s.dflash2_rings_bytes as f64 / MIB as f64,
                s.elastic_vision_bytes as f64 / MIB as f64,
                s.safety_margin_bytes as f64 / MIB as f64,
                s.kv_pool_available_bytes as f64 / GIB as f64,
                s.max_blocks_on_stage,
            )?;
        }
        writeln!(
            f,
            "  L1 VRAM Pool: {} blocks x 64 tok = {} unique physical tokens ({} tok/GiB/GPU)",
            self.l1_kv_blocks, self.l1_physical_tokens, self.tokens_per_gib_per_gpu
        )?;
        writeln!(
            f,
            "  L2 Host RAM:  {} exact FP32 GDN+tap snapshots ({:.2} MiB each) + {} spilled KV blocks ({} tokens)",
            self.l2_gdn_snapshot_capacity,
            self.gdn_snapshot_bytes as f64 / MIB as f64,
            self.l2_kv_spill_blocks,
            self.l2_kv_spill_tokens,
        )?;
        write!(
            f,
            "  L3 NVMe:      {:.1} GiB content-addressed persistence budget",
            self.l3_nvme_budget_bytes as f64 / GIB as f64
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Qwen38FlashNextSpec;

    #[test]
    fn balanced_profile_matches_plan_targets() {
        let spec = Qwen38FlashNextSpec::new();

        // 4 active slots + W16 cache: ~2.5 GiB/GPU -> ~474K physical tokens
        let p4_w16 = VramBudgetPlan::compute(&spec, &VramBudgetInput::balanced_mi50_profile(4, true))
            .expect("4-slot W16 profile should fit");
        assert_eq!(p4_w16.tokens_per_gib_per_gpu, 189_573);
        assert!(
            p4_w16.l1_physical_tokens >= 440_000 && p4_w16.l1_physical_tokens <= 530_000,
            "unexpected 4-slot W16 tokens: {}",
            p4_w16.l1_physical_tokens
        );
        assert!(p4_w16.l2_gdn_snapshot_capacity >= 435);

        // 4 active slots, direct INT8 prefill (no W16): ~3.0 GiB/GPU -> ~568K physical tokens
        let p4_no_w16 =
            VramBudgetPlan::compute(&spec, &VramBudgetInput::balanced_mi50_profile(4, false))
                .expect("4-slot direct INT8 profile should fit");
        assert!(p4_no_w16.l1_physical_tokens > p4_w16.l1_physical_tokens);
        assert!(p4_no_w16.l1_physical_tokens >= 530_000);

        // 8 active slots, direct INT8 prefill: ~2.7 GiB/GPU -> ~512K physical tokens
        let p8 = VramBudgetPlan::compute(&spec, &VramBudgetInput::balanced_mi50_profile(8, false))
            .expect("8-slot profile should fit");
        assert!(p8.l1_physical_tokens >= 480_000);
    }

    #[test]
    fn rejects_oom_weights() {
        let spec = Qwen38FlashNextSpec::new();
        let mut input = VramBudgetInput::balanced_mi50_profile(4, true);
        input.model_weights_per_gpu[0] = MI50_USABLE_VRAM_BYTES;
        let err = VramBudgetPlan::compute(&spec, &input).unwrap_err();
        assert!(matches!(
            err,
            VegaError::VramBudgetExceeded {
                stage: StageId::Stage0,
                ..
            }
        ));
    }
}
