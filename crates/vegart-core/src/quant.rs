use half::f16;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::ids::{PAGES_PER_BLOCK, TOKENS_PER_BLOCK, TOKENS_PER_PAGE};

/// GGML tensor quantization and element types supported by VegaRT's GGUF loader and repackers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    /// Custom 2-bit GGUF quant type (`QK2_0 = 64`, `18 B/block`: `fp16 d` + `16 B` packed 2-bit codes).
    Q2_0 = 42,
}

impl GgmlType {
    pub fn from_u32(raw: u32) -> Result<Self> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::Iq1M),
            30 => Ok(Self::Bf16),
            42 => Ok(Self::Q2_0),
            _ => Err(VegaError::GgufParse(format!("unsupported GGML type id {raw}"))),
        }
    }

    /// Number of logical elements per quantization block (`blck_size`).
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::F64 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::Iq4Nl => 32,
            Self::Q2_0 => 64,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Iq1M => 256,
        }
    }

    /// Exact byte size of one quantization block (`type_size`).
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::I8 => 1,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::Q2_0 => 18,
            Self::Q4_0 => 18,
            Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Iq1S => 50,
            Self::Iq1M => 56,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Q2K => 84,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Q3K => 110,
            Self::Iq4Xs => 136,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
        }
    }

    /// Compute exact byte length for a tensor with `ne0` elements in its innermost dimension
    /// and `outer_rows` rows (`ne1 * ne2 * ...`).
    pub fn tensor_bytes(self, ne0: u64, outer_rows: u64) -> Result<u64> {
        let blk = self.block_elements() as u64;
        if !ne0.is_multiple_of(blk) {
            return Err(VegaError::InvalidLayout(format!(
                "tensor innermost dim {ne0} is not divisible by {self:?} block size {blk}"
            )));
        }
        let row_bytes = (ne0 / blk)
            .checked_mul(self.block_bytes() as u64)
            .ok_or_else(|| VegaError::InvalidLayout("row byte size overflow".to_string()))?;
        row_bytes
            .checked_mul(outer_rows)
            .ok_or_else(|| VegaError::InvalidLayout("tensor byte size overflow".to_string()))
    }
}

/// Group size for `k8` INT8 KV quantization (`64` elements per FP16 scale -> `64 + 2 = 66 B/group`,
/// so `512` elements = `8 * 66 = 528 B`).
pub const K8_GROUP_SIZE: usize = 64;
pub const K8_GROUP_BYTES: usize = 66;

/// Group size for `v4` (`Q4_0`) KV quantization (`32` elements per block -> `2 + 16 = 18 B/block`,
/// so `512` elements = `16 * 18 = 288 B`).
pub const V4_GROUP_SIZE: usize = 32;
pub const V4_GROUP_BYTES: usize = 18;

/// Quantize a `K` vector (length divisible by 64) into `k8` format:
/// `[fp16 scale (2 B), int8 quants (64 B)]` repeated per 64-element group.
///
/// Rejects non-finite inputs and FP16 scale overflow (parity gate: 0 NaN/Inf).
pub fn quantize_k8_row(src: &[f32], dst: &mut Vec<u8>) -> Result<()> {
    if !src.len().is_multiple_of(K8_GROUP_SIZE) {
        return Err(VegaError::InvalidLayout(format!(
            "k8 row length {} not divisible by {K8_GROUP_SIZE}",
            src.len()
        )));
    }
    let groups = src.len() / K8_GROUP_SIZE;
    dst.reserve(groups * K8_GROUP_BYTES);
    for chunk in src.chunks_exact(K8_GROUP_SIZE) {
        let mut amax = 0.0f32;
        for &v in chunk {
            if !v.is_finite() {
                return Err(VegaError::InvalidLayout(format!(
                    "non-finite input {v} in quantize_k8_row"
                )));
            }
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let scale_f16 = f16::from_f32(scale);
        if !scale_f16.is_finite() {
            return Err(VegaError::InvalidLayout(format!(
                "FP16 scale overflow in quantize_k8_row (amax={amax})"
            )));
        }
        let d = scale_f16.to_f32();
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        dst.extend_from_slice(&scale_f16.to_le_bytes());
        for &v in chunk {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            dst.push(q as u8);
        }
    }
    Ok(())
}

/// Dequantize a `k8` byte slice back to FP32, rejecting non-finite FP16 scales.
pub fn dequantize_k8_row(src: &[u8], dst: &mut Vec<f32>) -> Result<()> {
    if !src.len().is_multiple_of(K8_GROUP_BYTES) {
        return Err(VegaError::InvalidLayout(format!(
            "k8 byte length {} not divisible by {K8_GROUP_BYTES}",
            src.len()
        )));
    }
    let groups = src.len() / K8_GROUP_BYTES;
    dst.reserve(groups * K8_GROUP_SIZE);
    for chunk in src.chunks_exact(K8_GROUP_BYTES) {
        let scale_f16 = f16::from_le_bytes([chunk[0], chunk[1]]);
        if !scale_f16.is_finite() {
            return Err(VegaError::InvalidLayout(
                "non-finite FP16 scale in dequantize_k8_row".into(),
            ));
        }
        let d = scale_f16.to_f32();
        for &b in &chunk[2..] {
            dst.push((b as i8) as f32 * d);
        }
    }
    Ok(())
}

/// Quantize a `V` vector (length divisible by 32) into `Q4_0` (`v4`) format matching GGML's
/// reference encoder (`ggml_quantize_q4_0`):
/// `[fp16 scale (2 B), 16 packed nibble bytes]` per 32 elements (low nibbles = `0..16`, high = `16..32`, offset +8).
///
/// Rejects non-finite inputs and FP16 scale overflow (parity gate: 0 NaN/Inf).
pub fn quantize_q4_0_row(src: &[f32], dst: &mut Vec<u8>) -> Result<()> {
    if !src.len().is_multiple_of(V4_GROUP_SIZE) {
        return Err(VegaError::InvalidLayout(format!(
            "q4_0 row length {} not divisible by {V4_GROUP_SIZE}",
            src.len()
        )));
    }
    let blocks = src.len() / V4_GROUP_SIZE;
    dst.reserve(blocks * V4_GROUP_BYTES);
    for chunk in src.chunks_exact(V4_GROUP_SIZE) {
        let mut amax = 0.0f32;
        let mut signed_max = 0.0f32;
        for &v in chunk {
            if !v.is_finite() {
                return Err(VegaError::InvalidLayout(format!(
                    "non-finite input {v} in quantize_q4_0_row"
                )));
            }
            if v.abs() > amax {
                amax = v.abs();
                signed_max = v;
            }
        }
        let d = signed_max / -8.0;
        let scale_f16 = f16::from_f32(d);
        if !scale_f16.is_finite() {
            return Err(VegaError::InvalidLayout(format!(
                "FP16 scale overflow in quantize_q4_0_row (amax={amax})"
            )));
        }
        // Match GGML reference: compute inverse from pre-rounded f32 `d`
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        dst.extend_from_slice(&scale_f16.to_le_bytes());
        for j in 0..16 {
            let x0 = chunk[j] * id;
            let x1 = chunk[j + 16] * id;
            let q0 = ((x0 + 8.5) as i32).clamp(0, 15) as u8;
            let q1 = ((x1 + 8.5) as i32).clamp(0, 15) as u8;
            dst.push((q0 & 0x0f) | ((q1 & 0x0f) << 4));
        }
    }
    Ok(())
}

/// Dequantize `Q4_0` (`v4`) bytes back to FP32, rejecting non-finite FP16 scales.
pub fn dequantize_q4_0_row(src: &[u8], dst: &mut Vec<f32>) -> Result<()> {
    if !src.len().is_multiple_of(V4_GROUP_BYTES) {
        return Err(VegaError::InvalidLayout(format!(
            "q4_0 byte length {} not divisible by {V4_GROUP_BYTES}",
            src.len()
        )));
    }
    let blocks = src.len() / V4_GROUP_BYTES;
    dst.reserve(blocks * V4_GROUP_SIZE);
    for chunk in src.chunks_exact(V4_GROUP_BYTES) {
        let scale_f16 = f16::from_le_bytes([chunk[0], chunk[1]]);
        if !scale_f16.is_finite() {
            return Err(VegaError::InvalidLayout(
                "non-finite FP16 scale in dequantize_q4_0_row".into(),
            ));
        }
        let d = scale_f16.to_f32();
        let mut tmp = [0.0f32; 32];
        for j in 0..16 {
            let packed = chunk[2 + j];
            let q0 = (packed & 0x0f) as i32 - 8;
            let q1 = (packed >> 4) as i32 - 8;
            tmp[j] = q0 as f32 * d;
            tmp[j + 16] = q1 as f32 * d;
        }
        dst.extend_from_slice(&tmp);
    }
    Ok(())
}

/// Exact byte layout descriptor for one 64-token (`16` pages × `4` tokens) `k8v4` + paged `idx_pooled`
/// block on one pipeline stage.
///
/// Layout per QSA layer inside a block (contiguous for single-DMA block spill/restore):
/// - `K`: `64 * k_row_bytes`
/// - `V`: `64 * v_row_bytes`
/// - `idx_pooled`: `16 * (idx_key_dim * 4)` (1 FP32 vector per 4-token page)
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct K8V4BlockLayout {
    pub qsa_layers: usize,
    pub k_row_bytes: usize,
    pub v_row_bytes: usize,
    pub idx_page_bytes: usize,
}

impl K8V4BlockLayout {
    /// Default Qwen3.8-Flash-Next per-GPU layout (`6` QSA layers, `512` KV dims, `128` idx dims).
    pub const fn qwen38_stage_default() -> Self {
        Self::new(6, 512, 128)
    }

    pub fn try_new(qsa_layers: usize, kv_elems_per_tok: usize, idx_key_dim: usize) -> Result<Self> {
        if qsa_layers == 0 || kv_elems_per_tok == 0 || idx_key_dim == 0 {
            return Err(VegaError::InvalidLayout(
                "K8V4BlockLayout dimensions must all be > 0".into(),
            ));
        }
        if !kv_elems_per_tok.is_multiple_of(K8_GROUP_SIZE) {
            return Err(VegaError::InvalidLayout(format!(
                "kv_elems_per_tok={kv_elems_per_tok} must be divisible by {K8_GROUP_SIZE}"
            )));
        }
        Ok(Self::new(qsa_layers, kv_elems_per_tok, idx_key_dim))
    }

    pub const fn new(qsa_layers: usize, kv_elems_per_tok: usize, idx_key_dim: usize) -> Self {
        assert!(qsa_layers > 0 && kv_elems_per_tok > 0 && idx_key_dim > 0);
        assert!(kv_elems_per_tok.is_multiple_of(K8_GROUP_SIZE));
        let k_row_bytes = (kv_elems_per_tok / K8_GROUP_SIZE) * K8_GROUP_BYTES;
        let v_row_bytes = (kv_elems_per_tok / V4_GROUP_SIZE) * V4_GROUP_BYTES;
        let idx_page_bytes = idx_key_dim * 4;
        Self {
            qsa_layers,
            k_row_bytes,
            v_row_bytes,
            idx_page_bytes,
        }
    }

    #[inline]
    pub const fn layer_k_bytes(&self) -> usize {
        TOKENS_PER_BLOCK as usize * self.k_row_bytes
    }

    #[inline]
    pub const fn layer_v_bytes(&self) -> usize {
        TOKENS_PER_BLOCK as usize * self.v_row_bytes
    }

    #[inline]
    pub const fn layer_idx_bytes(&self) -> usize {
        PAGES_PER_BLOCK as usize * self.idx_page_bytes
    }

    #[inline]
    pub const fn per_layer_bytes(&self) -> usize {
        self.layer_k_bytes() + self.layer_v_bytes() + self.layer_idx_bytes()
    }

    #[inline]
    pub const fn total_block_bytes(&self) -> usize {
        self.qsa_layers * self.per_layer_bytes()
    }

    /// Byte offset of token `tok_in_block` (`0..64`) K row for QSA layer `layer_idx`.
    #[inline]
    pub const fn k_offset(&self, layer_idx: usize, tok_in_block: usize) -> usize {
        layer_idx * self.per_layer_bytes() + tok_in_block * self.k_row_bytes
    }

    /// Byte offset of token `tok_in_block` (`0..64`) V row for QSA layer `layer_idx`.
    #[inline]
    pub const fn v_offset(&self, layer_idx: usize, tok_in_block: usize) -> usize {
        layer_idx * self.per_layer_bytes()
            + self.layer_k_bytes()
            + tok_in_block * self.v_row_bytes
    }

    /// Byte offset of page `page_in_block` (`0..16`, `tok_in_block / 4`) `idx_pooled` FP32 row.
    #[inline]
    pub const fn idx_pooled_offset(&self, layer_idx: usize, page_in_block: usize) -> usize {
        layer_idx * self.per_layer_bytes()
            + self.layer_k_bytes()
            + self.layer_v_bytes()
            + page_in_block * self.idx_page_bytes
    }

    /// Copy the first `valid_tokens` (`0..=64`) of K, V, and completed/partial `idx_pooled` pages
    /// from `src` into `dst` (used by partial-block CoW fork).
    pub fn copy_prefix_tokens(&self, src: &[u8], dst: &mut [u8], valid_tokens: usize) -> Result<()> {
        let total = self.total_block_bytes();
        if src.len() != total || dst.len() != total {
            return Err(VegaError::InvalidLayout(format!(
                "k8v4 block buffer mismatch: expected {total} B, got src={} dst={}",
                src.len(),
                dst.len()
            )));
        }
        if valid_tokens > TOKENS_PER_BLOCK as usize {
            return Err(VegaError::InvalidLayout(format!(
                "valid_tokens={valid_tokens} exceeds block size {TOKENS_PER_BLOCK}"
            )));
        }
        dst.fill(0);
        if valid_tokens == 0 {
            return Ok(());
        }
        let valid_pages = valid_tokens.div_ceil(TOKENS_PER_PAGE as usize);
        let k_len = valid_tokens * self.k_row_bytes;
        let v_len = valid_tokens * self.v_row_bytes;
        let idx_len = valid_pages * self.idx_page_bytes;

        for layer in 0..self.qsa_layers {
            let k_off = self.k_offset(layer, 0);
            dst[k_off..k_off + k_len].copy_from_slice(&src[k_off..k_off + k_len]);

            let v_off = self.v_offset(layer, 0);
            dst[v_off..v_off + v_len].copy_from_slice(&src[v_off..v_off + v_len]);

            let idx_off = self.idx_pooled_offset(layer, 0);
            dst[idx_off..idx_off + idx_len].copy_from_slice(&src[idx_off..idx_off + idx_len]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k8v4_default_block_layout_matches_plan_exact_bytes() {
        let layout = K8V4BlockLayout::qwen38_stage_default();
        assert_eq!(layout.k_row_bytes, 528);
        assert_eq!(layout.v_row_bytes, 288);
        assert_eq!(layout.idx_page_bytes, 512);
        assert_eq!(layout.per_layer_bytes(), 64 * (528 + 288 + 128));
        assert_eq!(layout.total_block_bytes(), 6 * 64 * 944);
        assert_eq!(layout.total_block_bytes(), 362_496);
    }

    #[test]
    fn k8_and_q4_0_quant_roundtrip_bounded_error() {
        let input: Vec<f32> = (0..512).map(|i| ((i as f32) - 256.0) * 0.015).collect();

        let mut k8_buf = Vec::new();
        quantize_k8_row(&input, &mut k8_buf).unwrap();
        assert_eq!(k8_buf.len(), 528);
        let mut k8_out = Vec::new();
        dequantize_k8_row(&k8_buf, &mut k8_out).unwrap();
        assert_eq!(k8_out.len(), 512);
        let rel_l2_k8 = rel_l2(&input, &k8_out);
        assert!(rel_l2_k8 < 0.01, "k8 rel_l2 too high: {rel_l2_k8}");

        let mut v4_buf = Vec::new();
        quantize_q4_0_row(&input, &mut v4_buf).unwrap();
        assert_eq!(v4_buf.len(), 288);
        let mut v4_out = Vec::new();
        dequantize_q4_0_row(&v4_buf, &mut v4_out).unwrap();
        assert_eq!(v4_out.len(), 512);
        let rel_l2_v4 = rel_l2(&input, &v4_out);
        assert!(rel_l2_v4 < 0.08, "q4_0 rel_l2 too high: {rel_l2_v4}");
    }

    #[test]
    fn partial_block_cow_copy_is_bitwise_exact_on_prefix_and_zero_on_tail() {
        let layout = K8V4BlockLayout::new(2, 64, 16);
        let src: Vec<u8> = (0..layout.total_block_bytes())
            .map(|i| ((i * 37 + 13) % 251) as u8)
            .collect();
        let mut dst = vec![0xAA; layout.total_block_bytes()];

        layout.copy_prefix_tokens(&src, &mut dst, 19).unwrap();

        for layer in 0..2 {
            for t in 0..64 {
                let ko = layout.k_offset(layer, t);
                let vo = layout.v_offset(layer, t);
                if t < 19 {
                    assert_eq!(&dst[ko..ko + layout.k_row_bytes], &src[ko..ko + layout.k_row_bytes]);
                    assert_eq!(&dst[vo..vo + layout.v_row_bytes], &src[vo..vo + layout.v_row_bytes]);
                } else {
                    assert!(dst[ko..ko + layout.k_row_bytes].iter().all(|&b| b == 0));
                    assert!(dst[vo..vo + layout.v_row_bytes].iter().all(|&b| b == 0));
                }
            }
            // 19 tokens -> 5 pages (0..5)
            for p in 0..16 {
                let io = layout.idx_pooled_offset(layer, p);
                if p < 5 {
                    assert_eq!(
                        &dst[io..io + layout.idx_page_bytes],
                        &src[io..io + layout.idx_page_bytes]
                    );
                } else {
                    assert!(dst[io..io + layout.idx_page_bytes].iter().all(|&b| b == 0));
                }
            }
        }
    }

    #[test]
    fn q4_0_byte_exact_fixture_and_non_finite_guards() {
        // Hand-computed GGML Q4_0 fixture:
        // 32 elements where elem[0] = -8.0 (amax=8.0, signed_max=-8.0 -> d = -8.0 / -8.0 = 1.0, id = 1.0).
        // Low half (j=0..16): x0 = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
        //   -> q0 = floor(x0 + 8.5) = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        // High half (j=16..32): all 0.0 -> q1 = 8
        let mut row = [0.0f32; 32];
        for (j, slot) in row.iter_mut().enumerate().take(16) {
            *slot = (j as f32) - 8.0;
        }
        let mut encoded = Vec::new();
        quantize_q4_0_row(&row, &mut encoded).unwrap();
        assert_eq!(encoded.len(), 18);
        // Scale 1.0 in IEEE 754 FP16 is 0x3C00 -> LE bytes [0x00, 0x3C]
        assert_eq!(&encoded[0..2], &[0x00, 0x3C]);
        for j in 0..16 {
            let expected_byte = (j as u8) | (8u8 << 4);
            assert_eq!(encoded[2 + j], expected_byte, "nibble mismatch at byte {j}");
        }
        let mut decoded = Vec::new();
        dequantize_q4_0_row(&encoded, &mut decoded).unwrap();
        assert_eq!(decoded, row);

        // Non-finite input & FP16 scale overflow must be rejected!
        let mut bad_nan = [0.0f32; 64];
        bad_nan[5] = f32::NAN;
        assert!(quantize_k8_row(&bad_nan, &mut Vec::new()).is_err());
        assert!(quantize_q4_0_row(&bad_nan[..32], &mut Vec::new()).is_err());

        let mut huge = [0.0f32; 64];
        huge[0] = 1.0e20; // overflows FP16 max (65504)
        assert!(quantize_k8_row(&huge, &mut Vec::new()).is_err());
        assert!(quantize_q4_0_row(&huge[..32], &mut Vec::new()).is_err());

        // Non-finite FP16 scale (0x7E00 NaN) in dequantizer must be rejected!
        let mut corrupt_k8 = vec![0u8; 66];
        corrupt_k8[0] = 0x00;
        corrupt_k8[1] = 0x7E;
        assert!(dequantize_k8_row(&corrupt_k8, &mut Vec::new()).is_err());
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y) as f64;
            num += d * d;
            den += (x as f64) * (x as f64);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }
}
