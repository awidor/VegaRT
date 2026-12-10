use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::ids::{LayerId, StageId, TOKENS_PER_BLOCK, TOKENS_PER_PAGE};

/// Compile-time single KV layout (`k8v4` + paged FP32 `idx_pooled`).
///
/// Per Qwen3.8-Flash-Next QSA geometry (`n_head_kv = 2`, `head_dim = 256`, `idx_key_dim = 128`,
/// `idx_block = page_size = 4`):
/// - `K` (`INT8` + FP16 scales, 64 elems/group): `512 + 16 = 528 B` / tok / QSA layer
/// - `V` (`Q4_0`, 32 elems/block -> 16 * 18 B): `288 B` / tok / QSA layer
/// - `idx_pooled` (FP32, 128 dims per 4-token page -> 512 B / 4): `128 B` / tok / QSA layer
pub const KV_K_BYTES_PER_TOK_LAYER: u64 = 528;
pub const KV_V_BYTES_PER_TOK_LAYER: u64 = 288;
pub const IDX_POOLED_BYTES_PER_TOK_LAYER: u64 = 128;
pub const KV_TOTAL_BYTES_PER_TOK_LAYER: u64 =
    KV_K_BYTES_PER_TOK_LAYER + KV_V_BYTES_PER_TOK_LAYER + IDX_POOLED_BYTES_PER_TOK_LAYER;

/// Layer architecture family inside a hybrid or dense model trunk.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerKind {
    /// Gated DeltaNet recurrent state layer.
    Gdn,
    /// Qwen Sparse Attention layer with paged `k8v4` KV + paged FP32 `idx_pooled`.
    Qsa,
    /// Standard dense GQA attention layer (for future model extensibility).
    DenseAttn,
}

/// Complete structural geometry describing a model supported by VegaRT.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelGeometry {
    pub name: String,
    pub n_layers: u16,
    pub default_layer_split: u16,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub max_context_len: u32,

    // QSA / Attention geometry
    pub qsa_stride: u16,
    pub qsa_remainder: u16,
    pub qsa_top_k: u32,
    pub page_size: u32,
    pub idx_block: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub idx_key_dim: u32,

    // MoE & Hyper-Connections geometry
    pub n_experts: u16,
    pub top_k_experts: u16,
    pub has_shared_expert: bool,
    pub hc_streams: u16,
    pub hc_low_rank: u16,

    // Recurrent GDN state & PLE geometry
    /// Exact FP32 GDN recurrent state bytes per GDN layer per active slot (`3.117 MiB` default).
    pub gdn_state_bytes_per_layer: u64,
    /// PLE conv history & tail metadata bytes per active slot across both GPUs (`~1.0 MiB` default).
    pub ple_conv_tail_bytes: u64,
    pub ple_rows: u64,
    pub ple_row_bytes: u32,

    // DFlash2 speculative drafter geometry
    pub dflash2_layers: u16,
    pub dflash2_tap_layers: Vec<u16>,
    /// Paged/trimmed DFlash2 KV ring bytes per active slot on Stage 1 (`~20-25 MiB`).
    pub dflash2_ring_bytes_per_slot: u64,
    /// Compact DFlash2 tap cache bytes stored per radix snapshot.
    pub dflash2_tap_snapshot_bytes: u64,

    // Elastic vision geometry
    pub elastic_vision_vram_bytes: u64,
}

/// Trait implemented by concrete model specifications so future dense or hybrid GGUF
/// architectures plug into VegaRT without modifying the cache or scheduler crates.
pub trait ModelSpec: Send + Sync {
    fn geometry(&self) -> &ModelGeometry;

    fn layer_kind(&self, layer: LayerId) -> LayerKind {
        let g = self.geometry();
        if g.qsa_stride > 0 && layer.as_u16() % g.qsa_stride == g.qsa_remainder {
            LayerKind::Qsa
        } else {
            LayerKind::Gdn
        }
    }

    fn stage_of_layer(&self, layer: LayerId, layer_split: u16) -> StageId {
        if layer.as_u16() < layer_split {
            StageId::Stage0
        } else {
            StageId::Stage1
        }
    }

    fn validate_split(&self, layer_split: u16) -> Result<()> {
        let n = self.geometry().n_layers;
        if layer_split == 0 || layer_split >= n {
            return Err(VegaError::InvalidConfig(format!(
                "layer_split={layer_split} must be within 1..{n}"
            )));
        }
        Ok(())
    }

    fn stage_layer_range(&self, stage: StageId, layer_split: u16) -> std::ops::Range<u16> {
        let n = self.geometry().n_layers;
        match stage {
            StageId::Stage0 => 0..layer_split,
            StageId::Stage1 => layer_split..n,
        }
    }

    fn stage_layer_counts(&self, stage: StageId, layer_split: u16) -> (u16, u16) {
        let mut gdn = 0u16;
        let mut qsa = 0u16;
        for l in self.stage_layer_range(stage, layer_split) {
            match self.layer_kind(LayerId::new(l)) {
                LayerKind::Gdn => gdn += 1,
                LayerKind::Qsa | LayerKind::DenseAttn => qsa += 1,
            }
        }
        (gdn, qsa)
    }

    /// Bytes of `k8v4` KV + paged FP32 `idx_pooled` per token on one pipeline stage.
    fn kv_bytes_per_token_stage(&self, stage: StageId, layer_split: u16) -> u64 {
        let g = self.geometry();
        let (_gdn, qsa_layers) = self.stage_layer_counts(stage, layer_split);
        let elems = u64::from(g.n_head_kv) * u64::from(g.head_dim);
        // k8: 1 B/elem + 2 B FP16 scale per 64 elems; v4 (Q4_0): 18 B per 32 elems
        let k_bytes = elems + (elems.div_ceil(64)) * 2;
        let v_bytes = (elems.div_ceil(32)) * 18;
        // idx_pooled: idx_key_dim * 4 B (FP32) shared across idx_block tokens
        let idx_bytes = (u64::from(g.idx_key_dim) * 4) / u64::from(g.idx_block.max(1));
        u64::from(qsa_layers) * (k_bytes + v_bytes + idx_bytes)
    }

    /// Bytes of one 64-token CoW KV + paged `idx_pooled` block on one pipeline stage.
    fn kv_block_bytes_stage(&self, stage: StageId, layer_split: u16) -> u64 {
        self.kv_bytes_per_token_stage(stage, layer_split) * u64::from(TOKENS_PER_BLOCK)
    }

    /// Bytes of exact FP32 GDN recurrent state for one active slot on one pipeline stage.
    fn gdn_bytes_per_slot_stage(&self, stage: StageId, layer_split: u16) -> u64 {
        let (gdn_layers, _qsa) = self.stage_layer_counts(stage, layer_split);
        u64::from(gdn_layers) * self.geometry().gdn_state_bytes_per_layer
    }

    /// Total bytes of one complete FP32 GDN + PLE conv snapshot across both GPUs.
    fn total_gdn_snapshot_bytes(&self, layer_split: u16) -> u64 {
        self.gdn_bytes_per_slot_stage(StageId::Stage0, layer_split)
            + self.gdn_bytes_per_slot_stage(StageId::Stage1, layer_split)
            + self.geometry().ple_conv_tail_bytes
    }

    /// DFlash2 tap layers owned by the given pipeline stage.
    fn stage_dflash2_taps(&self, stage: StageId, layer_split: u16) -> Vec<LayerId> {
        let range = self.stage_layer_range(stage, layer_split);
        self.geometry()
            .dflash2_tap_layers
            .iter()
            .copied()
            .filter(|l| range.contains(l))
            .map(LayerId::new)
            .collect()
    }
}

/// Primary target model specification: `Qwen3.8-Flash-Next GSQ-RCO IQ3_S` + `DFlash2`.
#[derive(Clone, Debug)]
pub struct Qwen38FlashNextSpec {
    geometry: ModelGeometry,
}

impl Default for Qwen38FlashNextSpec {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen38FlashNextSpec {
    /// Construct the default `Qwen3.8-Flash-Next` model geometry.
    pub fn new() -> Self {
        Self {
            geometry: ModelGeometry {
                name: "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S".to_string(),
                n_layers: 48,
                default_layer_split: 25,
                vocab_size: 248_320,
                hidden_size: 2_560,
                max_context_len: 262_144,
                qsa_stride: 4,
                qsa_remainder: 3,
                qsa_top_k: 2_048,
                page_size: TOKENS_PER_PAGE,
                idx_block: TOKENS_PER_PAGE,
                n_head: 24,
                n_head_kv: 2,
                head_dim: 256,
                idx_key_dim: 128,
                n_experts: 512,
                top_k_experts: 10,
                has_shared_expert: true,
                hc_streams: 4,
                hc_low_rank: 320,
                // 3.117 MiB/layer (256-byte aligned) -> 59.23 MiB (GPU 0, 19L) + 52.99 MiB (GPU 1, 17L) = 112.22 MiB
                gdn_state_bytes_per_layer: 3_268_608,
                // ~1.0 MiB PLE conv history & tails -> 113.22 MiB total per snapshot
                ple_conv_tail_bytes: 1_048_576,
                ple_rows: 320_001_536,
                // Compact IQ4_NL PLE row staging size (bytes)
                ple_row_bytes: 144,
                dflash2_layers: 5,
                dflash2_tap_layers: vec![5, 15, 25, 35, 45],
                // Paged/trimmed DFlash2 KV ring (~24 MiB/slot)
                dflash2_ring_bytes_per_slot: 24 * 1024 * 1024,
                // Compact last-W taps for {5,15,25,35,45} stored per radix checkpoint
                dflash2_tap_snapshot_bytes: 512 * 1024,
                // BF16 vision projector (~956 MiB, reserved ~1,000 MiB headroom)
                elastic_vision_vram_bytes: 1_000 * 1024 * 1024,
            },
        }
    }

    /// Construct a custom validated geometry override (e.g., for testing or future model variants).
    pub fn from_geometry(geometry: ModelGeometry) -> Result<Self> {
        geometry.validate()?;
        Ok(Self { geometry })
    }
}

impl ModelGeometry {
    /// Validate structural invariants against VegaRT's compile-time `k8v4` + `page_size=4` contract.
    pub fn validate(&self) -> Result<()> {
        if self.n_layers == 0 {
            return Err(VegaError::InvalidConfig("n_layers must be > 0".into()));
        }
        if self.page_size != TOKENS_PER_PAGE || self.idx_block != TOKENS_PER_PAGE {
            return Err(VegaError::InvalidConfig(format!(
                "page_size={} and idx_block={} must both equal fixed hardware TOKENS_PER_PAGE={TOKENS_PER_PAGE}",
                self.page_size, self.idx_block
            )));
        }
        let kv_elems = u64::from(self.n_head_kv).saturating_mul(u64::from(self.head_dim));
        if kv_elems == 0 || !kv_elems.is_multiple_of(64) {
            return Err(VegaError::InvalidConfig(format!(
                "n_head_kv * head_dim ({kv_elems}) must be a positive multiple of 64 for k8v4 layout"
            )));
        }
        if self.idx_key_dim == 0 {
            return Err(VegaError::InvalidConfig("idx_key_dim must be > 0".into()));
        }
        Ok(())
    }
}

impl ModelSpec for Qwen38FlashNextSpec {
    fn geometry(&self) -> &ModelGeometry {
        &self.geometry
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen38_flash_next_layer_split_and_kv_math_match_plan() {
        let spec = Qwen38FlashNextSpec::new();
        let split = spec.geometry().default_layer_split;
        assert_eq!(split, 25);

        // GPU 0: layers 0..25 -> 19 GDN + 6 QSA
        assert_eq!(spec.stage_layer_counts(StageId::Stage0, split), (19, 6));
        // GPU 1: layers 25..48 -> 17 GDN + 6 QSA
        assert_eq!(spec.stage_layer_counts(StageId::Stage1, split), (17, 6));

        // Exact k8v4 + paged FP32 idx_pooled cost: 5,664 B / tok / GPU
        let kv_s0 = spec.kv_bytes_per_token_stage(StageId::Stage0, split);
        let kv_s1 = spec.kv_bytes_per_token_stage(StageId::Stage1, split);
        assert_eq!(kv_s0, 5_664);
        assert_eq!(kv_s1, 5_664);
        assert_eq!(kv_s0, 6 * KV_TOTAL_BYTES_PER_TOK_LAYER);

        // 1 GiB / 5,664 B = 189,573 tokens / GiB / GPU
        let gib: u64 = 1024 * 1024 * 1024;
        assert_eq!(gib / kv_s0, 189_573);

        // 64-token block size per GPU
        assert_eq!(spec.kv_block_bytes_stage(StageId::Stage0, split), 64 * 5_664);

        // GDN state cost: ~59.2 MiB GPU 0 + ~53.0 MiB GPU 1 = ~112.2 MiB (+1 MiB PLE = ~113.2 MiB)
        let gdn_s0 = spec.gdn_bytes_per_slot_stage(StageId::Stage0, split);
        let gdn_s1 = spec.gdn_bytes_per_slot_stage(StageId::Stage1, split);
        let total = spec.total_gdn_snapshot_bytes(split);
        let mib = 1024.0 * 1024.0;
        assert!((gdn_s0 as f64 / mib - 59.2).abs() < 0.15);
        assert!((gdn_s1 as f64 / mib - 53.0).abs() < 0.15);
        assert!((total as f64 / mib - 113.2).abs() < 0.15);

        // DFlash2 taps split across Stage 0 {5, 15} and Stage 1 {25, 35, 45}
        assert_eq!(
            spec.stage_dflash2_taps(StageId::Stage0, split),
            vec![LayerId(5), LayerId(15)]
        );
        assert_eq!(
            spec.stage_dflash2_taps(StageId::Stage1, split),
            vec![LayerId(25), LayerId(35), LayerId(45)]
        );
    }
}
