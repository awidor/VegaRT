use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::ids::{ExpertId, LayerId, StageId};

/// Exact byte size of a standard GGML `Q6_K` super-block (`256` weights).
/// Layout: `ql[128] | qh[64] | scales[16] | d[2]` = `210` bytes.
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Exact byte size of a standard GGML `Q8_0` block (`32` weights).
/// Layout: `d[2] | qs[32]` = `34` bytes.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Load-time planar `Q6_K` buffer layout for coalesced `gfx906` wave64 LM-head / draft-head reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanarQ6K {
    pub num_blocks: usize,
    /// Low 4 bits (`num_blocks * 128` bytes).
    pub ql: Vec<u8>,
    /// High 2 bits (`num_blocks * 64` bytes).
    pub qh: Vec<u8>,
    /// Per-subblock INT8 scales (`num_blocks * 16` bytes).
    pub scales: Vec<i8>,
    /// Super-block FP16 scales as raw `u16` bits (`num_blocks` elements).
    pub d: Vec<u16>,
}

/// Repack interleaved GGML `Q6_K` blocks into planar wave64-friendly arrays.
pub fn repack_q6_k_planar(src: &[u8]) -> Result<PlanarQ6K> {
    if !src.len().is_multiple_of(Q6_K_BLOCK_BYTES) {
        return Err(VegaError::InvalidLayout(format!(
            "Q6_K byte length {} is not a multiple of {Q6_K_BLOCK_BYTES}",
            src.len()
        )));
    }
    let num_blocks = src.len() / Q6_K_BLOCK_BYTES;
    let mut ql = Vec::with_capacity(num_blocks * 128);
    let mut qh = Vec::with_capacity(num_blocks * 64);
    let mut scales = Vec::with_capacity(num_blocks * 16);
    let mut d = Vec::with_capacity(num_blocks);

    for blk in src.chunks_exact(Q6_K_BLOCK_BYTES) {
        ql.extend_from_slice(&blk[0..128]);
        qh.extend_from_slice(&blk[128..192]);
        for &s in &blk[192..208] {
            scales.push(s as i8);
        }
        d.push(u16::from_le_bytes([blk[208], blk[209]]));
    }

    Ok(PlanarQ6K {
        num_blocks,
        ql,
        qh,
        scales,
        d,
    })
}

/// Inverse repack from planar `Q6_K` back to interleaved GGML `Q6_K` bytes (bitwise exact).
pub fn unpack_q6_k_planar(planar: &PlanarQ6K) -> Result<Vec<u8>> {
    let n = planar.num_blocks;
    if planar.ql.len() != n * 128
        || planar.qh.len() != n * 64
        || planar.scales.len() != n * 16
        || planar.d.len() != n
    {
        return Err(VegaError::InvalidLayout(
            "planar Q6_K array lengths are inconsistent".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(n * Q6_K_BLOCK_BYTES);
    for b in 0..n {
        out.extend_from_slice(&planar.ql[b * 128..(b + 1) * 128]);
        out.extend_from_slice(&planar.qh[b * 64..(b + 1) * 64]);
        for &s in &planar.scales[b * 16..(b + 1) * 16] {
            out.push(s as u8);
        }
        out.extend_from_slice(&planar.d[b].to_le_bytes());
    }
    Ok(out)
}

/// Load-time Structure-of-Arrays (SoA) `Q8_0` buffer layout for coalesced `gfx906` wave64 MMVQ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoaQ8_0 {
    pub num_blocks: usize,
    /// FP16 scale bits (`num_blocks` elements).
    pub d: Vec<u16>,
    /// INT8 quantized weights (`num_blocks * 32` elements).
    pub qs: Vec<i8>,
}

/// Repack interleaved GGML `Q8_0` blocks into SoA `(d, qs)` arrays.
pub fn repack_q8_0_soa(src: &[u8]) -> Result<SoaQ8_0> {
    if !src.len().is_multiple_of(Q8_0_BLOCK_BYTES) {
        return Err(VegaError::InvalidLayout(format!(
            "Q8_0 byte length {} is not a multiple of {Q8_0_BLOCK_BYTES}",
            src.len()
        )));
    }
    let num_blocks = src.len() / Q8_0_BLOCK_BYTES;
    let mut d = Vec::with_capacity(num_blocks);
    let mut qs = Vec::with_capacity(num_blocks * 32);

    for blk in src.chunks_exact(Q8_0_BLOCK_BYTES) {
        d.push(u16::from_le_bytes([blk[0], blk[1]]));
        for &q in &blk[2..34] {
            qs.push(q as i8);
        }
    }

    Ok(SoaQ8_0 { num_blocks, d, qs })
}

/// Inverse repack from SoA `Q8_0` back to interleaved GGML `Q8_0` bytes (bitwise exact).
pub fn unpack_q8_0_soa(soa: &SoaQ8_0) -> Result<Vec<u8>> {
    let n = soa.num_blocks;
    if soa.d.len() != n || soa.qs.len() != n * 32 {
        return Err(VegaError::InvalidLayout(
            "SoA Q8_0 array lengths are inconsistent".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(n * Q8_0_BLOCK_BYTES);
    for b in 0..n {
        out.extend_from_slice(&soa.d[b].to_le_bytes());
        for &q in &soa.qs[b * 32..(b + 1) * 32] {
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Device-arena offset descriptor for one resident MoE expert triple (`gate`, `up`, `down`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertArenaEntry {
    pub gate_offset: u64,
    pub up_offset: u64,
    pub down_offset: u64,
    pub gate_bytes: u32,
    pub up_bytes: u32,
    pub down_bytes: u32,
}

/// Flat `[stage_layers][n_experts]` resident expert table for one pipeline stage.
///
/// Zero streaming, zero CPU fallback: every entry is validated present at load time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentExpertTable {
    pub stage: StageId,
    pub start_layer: u16,
    pub n_stage_layers: u16,
    pub n_experts: u16,
    /// Flattened row-major array of length `n_stage_layers * n_experts`.
    pub entries: Vec<ExpertArenaEntry>,
}

impl ResidentExpertTable {
    pub fn new(stage: StageId, start_layer: u16, n_stage_layers: u16, n_experts: u16) -> Self {
        let len = usize::from(n_stage_layers) * usize::from(n_experts);
        Self {
            stage,
            start_layer,
            n_stage_layers,
            n_experts,
            entries: vec![ExpertArenaEntry::default(); len],
        }
    }

    fn flat_index(&self, layer: LayerId, expert: ExpertId) -> Result<usize> {
        let rel = layer
            .as_u16()
            .checked_sub(self.start_layer)
            .ok_or_else(|| {
                VegaError::InvalidLayout(format!(
                    "layer {layer} below stage {} start {}",
                    self.stage, self.start_layer
                ))
            })?;
        if rel >= self.n_stage_layers {
            return Err(VegaError::InvalidLayout(format!(
                "layer {layer} outside stage {} layer range {}..{}",
                self.stage,
                self.start_layer,
                self.start_layer + self.n_stage_layers
            )));
        }
        if expert.as_u16() >= self.n_experts {
            return Err(VegaError::InvalidLayout(format!(
                "expert {expert} >= n_experts {}",
                self.n_experts
            )));
        }
        Ok(usize::from(rel) * usize::from(self.n_experts) + expert.as_usize())
    }

    pub fn set(&mut self, layer: LayerId, expert: ExpertId, entry: ExpertArenaEntry) -> Result<()> {
        let idx = self.flat_index(layer, expert)?;
        self.entries[idx] = entry;
        Ok(())
    }

    pub fn get(&self, layer: LayerId, expert: ExpertId) -> Result<ExpertArenaEntry> {
        let idx = self.flat_index(layer, expert)?;
        Ok(self.entries[idx])
    }

    /// Verify 100% expert residency across all layers owned by this stage.
    pub fn validate_complete(&self) -> Result<()> {
        self.validate_complete_within_arena(u64::MAX)
    }

    /// Verify 100% expert residency AND that every expert's `[offset .. offset + bytes)` lies within `arena_bytes`.
    pub fn validate_complete_within_arena(&self, arena_bytes: u64) -> Result<()> {
        for rel in 0..self.n_stage_layers {
            for e in 0..self.n_experts {
                let idx = usize::from(rel) * usize::from(self.n_experts) + usize::from(e);
                let ent = self.entries[idx];
                if ent.gate_bytes == 0 || ent.up_bytes == 0 || ent.down_bytes == 0 {
                    return Err(VegaError::InvalidLayout(format!(
                        "missing resident expert on {} layer={} expert={e}",
                        self.stage,
                        self.start_layer + rel
                    )));
                }
                for (name, off, len) in [
                    ("gate", ent.gate_offset, u64::from(ent.gate_bytes)),
                    ("up", ent.up_offset, u64::from(ent.up_bytes)),
                    ("down", ent.down_offset, u64::from(ent.down_bytes)),
                ] {
                    let end = off.checked_add(len).ok_or_else(|| {
                        VegaError::InvalidLayout(format!(
                            "expert {name} offset overflow on {} L{} E{e}",
                            self.stage,
                            self.start_layer + rel
                        ))
                    })?;
                    if end > arena_bytes {
                        return Err(VegaError::InvalidLayout(format!(
                            "expert {name} [{off}..{end}) exceeds arena {arena_bytes} B on {} L{} E{e}",
                            self.stage,
                            self.start_layer + rel
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_q6_k_roundtrip_is_bitwise_exact() {
        let raw: Vec<u8> = (0..(Q6_K_BLOCK_BYTES * 7))
            .map(|i| ((i * 131 + 17) & 0xff) as u8)
            .collect();
        let planar = repack_q6_k_planar(&raw).unwrap();
        assert_eq!(planar.num_blocks, 7);
        let restored = unpack_q6_k_planar(&planar).unwrap();
        assert_eq!(restored, raw);
    }

    #[test]
    fn soa_q8_0_roundtrip_is_bitwise_exact() {
        let raw: Vec<u8> = (0..(Q8_0_BLOCK_BYTES * 11))
            .map(|i| ((i * 73 + 5) & 0xff) as u8)
            .collect();
        let soa = repack_q8_0_soa(&raw).unwrap();
        assert_eq!(soa.num_blocks, 11);
        let restored = unpack_q8_0_soa(&soa).unwrap();
        assert_eq!(restored, raw);
    }

    #[test]
    fn resident_expert_table_enforces_100_percent_residency() {
        let mut tbl = ResidentExpertTable::new(StageId::Stage0, 0, 2, 4);
        assert!(tbl.validate_complete().is_err());
        for l in 0..2 {
            for e in 0..4 {
                tbl.set(
                    LayerId::new(l),
                    ExpertId::new(e),
                    ExpertArenaEntry {
                        gate_offset: u64::from(l) * 1024 + u64::from(e) * 128,
                        up_offset: 10_000,
                        down_offset: 20_000,
                        gate_bytes: 110,
                        up_bytes: 110,
                        down_bytes: 110,
                    },
                )
                .unwrap();
            }
        }
        tbl.validate_complete().unwrap();
        assert_eq!(
            tbl.get(LayerId::new(1), ExpertId::new(3)).unwrap().gate_offset,
            1024 + 3 * 128
        );
    }
}
