use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::ids::ImageHash;
use crate::quant::GgmlType;

pub const DFLASH2_MAGIC: [u8; 4] = *b"VDF2";
pub const DF2P_MAGIC: [u8; 4] = *b"DF2P";

/// Parsed `cfg <key> <value>` fields from a `DF2P` v1 DFlash2 drafter pack.
#[derive(Clone, Debug, PartialEq)]
pub struct Df2pConfig {
    pub hidden: u32,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub inter: u32,
    pub window: u32,
    pub rope_theta: f32,
    pub eps: f32,
    pub block: u32,
    pub conv_group: u32,
    pub conv_kernel: u32,
    pub mask_token: u32,
    pub rank: u32,
    pub top_k: u32,
    pub vocab: u32,
    pub tap_layers: Vec<u16>,
}

impl Default for Df2pConfig {
    fn default() -> Self {
        Self {
            hidden: 2560,
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 7680,
            window: 2048,
            rope_theta: 10_000.0,
            eps: 1e-6,
            block: 8,
            conv_group: 16,
            conv_kernel: 2,
            mask_token: 248_077,
            rank: 256,
            top_k: 16,
            vocab: 248_320,
            tap_layers: vec![5, 15, 25, 35, 45],
        }
    }
}

/// One tensor entry parsed from a `DF2P` v1 text index (`t <name> <dtype> <rows> <cols> <off> <bytes>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Df2pTensorEntry {
    pub name: String,
    pub dtype: String,
    pub ggml_type: GgmlType,
    pub rows: u64,
    pub cols: u64,
    pub offset: u64,
    pub byte_len: u64,
}

/// Zero-copy parsed `DF2P` v1 DFlash2 drafter pack (`magic="DF2P"`, `u32 version=1`, `u32 index_len`,
/// UTF-8 index lines, followed by binary tensor payload at offset `12 + index_len`).
#[derive(Clone, Debug)]
pub struct Df2pPack<'a> {
    pub config: Df2pConfig,
    pub tensors: Vec<Df2pTensorEntry>,
    data_base: usize,
    backing: &'a [u8],
}

fn parse_df2p_dtype(dtype: &str) -> Result<GgmlType> {
    match dtype {
        "f32" => Ok(GgmlType::F32),
        "f16" => Ok(GgmlType::F16),
        "bf16" => Ok(GgmlType::Bf16),
        "q4_0" => Ok(GgmlType::Q4_0),
        "q8_0" => Ok(GgmlType::Q8_0),
        "q6_k" | "q6_K" => Ok(GgmlType::Q6K),
        other => Err(VegaError::PackParse(format!(
            "unsupported DF2P tensor dtype '{other}'"
        ))),
    }
}

impl<'a> Df2pPack<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < 12 {
            return Err(VegaError::PackParse("DF2P pack truncated (< 12 bytes)".into()));
        }
        if bytes[0..4] != DF2P_MAGIC {
            return Err(VegaError::PackParse("invalid DF2P magic".into()));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != 1 {
            return Err(VegaError::PackParse(format!(
                "unsupported DF2P version {version} (expected 1)"
            )));
        }
        let index_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let data_base = 12usize
            .checked_add(index_len)
            .ok_or_else(|| VegaError::PackParse("DF2P index length overflow".into()))?;
        if data_base > bytes.len() {
            return Err(VegaError::PackParse("DF2P index out of bounds".into()));
        }

        let index_str = std::str::from_utf8(&bytes[12..data_base])
            .map_err(|e| VegaError::PackParse(format!("DF2P index not valid UTF-8: {e}")))?;

        let mut cfg = Df2pConfig::default();
        let mut tensors = Vec::new();

        for raw_line in index_str.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line == "end" {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts.first().copied() {
                Some("cfg") if parts.len() == 3 => {
                    let (k, v) = (parts[1], parts[2]);
                    let parse_u32 = |s: &str| {
                        s.parse::<u32>().map_err(|e| {
                            VegaError::PackParse(format!("DF2P cfg '{k}'='{s}' invalid u32: {e}"))
                        })
                    };
                    let parse_f32 = |s: &str| {
                        s.parse::<f32>().map_err(|e| {
                            VegaError::PackParse(format!("DF2P cfg '{k}'='{s}' invalid f32: {e}"))
                        })
                    };
                    match k {
                        "hidden" => cfg.hidden = parse_u32(v)?,
                        "layers" => cfg.layers = parse_u32(v)?,
                        "heads" => cfg.heads = parse_u32(v)?,
                        "kv_heads" => cfg.kv_heads = parse_u32(v)?,
                        "head_dim" => cfg.head_dim = parse_u32(v)?,
                        "inter" => cfg.inter = parse_u32(v)?,
                        "window" => cfg.window = parse_u32(v)?,
                        "rope_theta" => cfg.rope_theta = parse_f32(v)?,
                        "eps" => cfg.eps = parse_f32(v)?,
                        "block" => cfg.block = parse_u32(v)?,
                        "conv_group" => cfg.conv_group = parse_u32(v)?,
                        "conv_kernel" => cfg.conv_kernel = parse_u32(v)?,
                        "mask_token" => cfg.mask_token = parse_u32(v)?,
                        "rank" => cfg.rank = parse_u32(v)?,
                        "top_k" => cfg.top_k = parse_u32(v)?,
                        "vocab" => cfg.vocab = parse_u32(v)?,
                        "taps" => {
                            let mut taps = Vec::new();
                            for item in v.split(',').filter(|s| !s.is_empty()) {
                                let layer = item.parse::<u16>().map_err(|e| {
                                    VegaError::PackParse(format!("DF2P tap '{item}' invalid: {e}"))
                                })?;
                                taps.push(layer);
                            }
                            cfg.tap_layers = taps;
                        }
                        _ => {}
                    }
                }
                Some("t") if parts.len() == 7 => {
                    let name = parts[1].to_string();
                    let dtype = parts[2].to_string();
                    let ggml_type = parse_df2p_dtype(&dtype)?;
                    let parse_u64 = |idx: usize, field: &str| {
                        parts[idx].parse::<u64>().map_err(|e| {
                            VegaError::PackParse(format!(
                                "DF2P tensor '{name}' invalid {field} '{}': {e}",
                                parts[idx]
                            ))
                        })
                    };
                    let rows = parse_u64(3, "rows")?;
                    let cols = parse_u64(4, "cols")?;
                    let offset = parse_u64(5, "offset")?;
                    let byte_len = parse_u64(6, "bytes")?;
                    if rows == 0 || cols == 0 {
                        return Err(VegaError::PackParse(format!(
                            "DF2P tensor '{name}' has zero dimension ({rows}x{cols})"
                        )));
                    }
                    let expected = ggml_type.tensor_bytes(cols, rows)?;
                    if byte_len != expected {
                        return Err(VegaError::PackParse(format!(
                            "DF2P tensor '{name}' byte_len {byte_len} != expected {expected} ({dtype} {rows}x{cols})"
                        )));
                    }
                    let start = data_base
                        .checked_add(offset as usize)
                        .ok_or_else(|| VegaError::PackParse("DF2P tensor offset overflow".into()))?;
                    let end = start
                        .checked_add(byte_len as usize)
                        .ok_or_else(|| VegaError::PackParse("DF2P tensor end overflow".into()))?;
                    if end > bytes.len() {
                        return Err(VegaError::PackParse(format!(
                            "DF2P tensor '{name}' out of bounds ({end} > {})",
                            bytes.len()
                        )));
                    }
                    tensors.push(Df2pTensorEntry {
                        name,
                        dtype,
                        ggml_type,
                        rows,
                        cols,
                        offset,
                        byte_len,
                    });
                }
                _ => {
                    return Err(VegaError::PackParse(format!(
                        "unrecognized DF2P index line: '{line}'"
                    )));
                }
            }
        }

        if tensors.is_empty() {
            return Err(VegaError::PackParse("DF2P pack contains no tensors".into()));
        }
        Ok(Self {
            config: cfg,
            tensors,
            data_base,
            backing: bytes,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<(&Df2pTensorEntry, &'a [u8])> {
        let entry = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| VegaError::PackParse(format!("DF2P tensor '{name}' missing")))?;
        let start = self.data_base + entry.offset as usize;
        let end = start + entry.byte_len as usize;
        Ok((entry, &self.backing[start..end]))
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.byte_len).sum()
    }
}

/// Parse a `draft_vocab.bin` indexed target-vocab ID table (packed little-endian `i32` IDs).
pub fn parse_draft_vocab_bin(bytes: &[u8], target_vocab_size: u32) -> Result<Vec<i32>> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(VegaError::PackParse(format!(
            "draft_vocab.bin length {} must be a positive multiple of 4 bytes",
            bytes.len()
        )));
    }
    let mut ids = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let id = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if id < 0 || (id as u32) >= target_vocab_size {
            return Err(VegaError::PackParse(format!(
                "draft_vocab.bin contains out-of-range token id {id} (vocab_size={target_vocab_size})"
            )));
        }
        ids.push(id);
    }
    Ok(ids)
}

/// Descriptor of one tensor inside a DFlash2 drafter pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackTensorEntry {
    pub name: String,
    pub ggml_type: GgmlType,
    pub dims: Vec<u64>,
    pub offset: u64,
    pub byte_len: u64,
}

/// JSON metadata header embedded at the front of a `DFlash2` drafter `.pack` file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DFlash2Header {
    pub version: u32,
    pub n_draft_layers: u16,
    pub tap_layers: Vec<u16>,
    pub vocab_size: u32,
    pub indexed_head_vocab: u32,
    pub tensors: Vec<PackTensorEntry>,
}

/// Zero-copy parsed DFlash2 drafter pack (`Q4_0` 5-layer block-diffusion drafter + indexed `Q6_K` target head).
#[derive(Clone, Debug)]
pub struct DFlash2Pack<'a> {
    pub header: DFlash2Header,
    data_base: usize,
    backing: &'a [u8],
}

impl<'a> DFlash2Pack<'a> {
    /// Parse a DFlash2 `.pack` buffer:
    /// `magic[4] | header_json_len: u32 | header_json | 64-byte aligned tensor payload`.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(VegaError::PackParse("DFlash2 pack truncated".to_string()));
        }
        if bytes[0..4] != DFLASH2_MAGIC {
            return Err(VegaError::PackParse("invalid DFlash2 magic".to_string()));
        }
        let hdr_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let hdr_end = 8usize
            .checked_add(hdr_len)
            .ok_or_else(|| VegaError::PackParse("header length overflow".to_string()))?;
        if hdr_end > bytes.len() {
            return Err(VegaError::PackParse("DFlash2 header out of bounds".to_string()));
        }
        let header: DFlash2Header = serde_json::from_slice(&bytes[8..hdr_end])
            .map_err(|e| VegaError::PackParse(format!("invalid DFlash2 header JSON: {e}")))?;
        if header.version != 1 {
            return Err(VegaError::PackParse(format!(
                "unsupported DFlash2 pack version {} (expected 1)",
                header.version
            )));
        }
        let data_base = (hdr_end + 63) & !63;
        if data_base > bytes.len() {
            return Err(VegaError::PackParse(
                "DFlash2 aligned data base exceeds file size".to_string(),
            ));
        }
        for t in &header.tensors {
            if t.dims.is_empty() || t.dims.contains(&0) {
                return Err(VegaError::PackParse(format!(
                    "DFlash2 tensor '{}' has invalid dims {:?}",
                    t.name, t.dims
                )));
            }
            let mut outer = 1u64;
            for &d in &t.dims[1..] {
                outer = outer.checked_mul(d).ok_or_else(|| {
                    VegaError::PackParse(format!("DFlash2 tensor '{}' shape overflow", t.name))
                })?;
            }
            let expected_bytes = t.ggml_type.tensor_bytes(t.dims[0], outer)?;
            if t.byte_len != expected_bytes {
                return Err(VegaError::PackParse(format!(
                    "DFlash2 tensor '{}' byte_len {} != expected {expected_bytes} for {:?} {:?}",
                    t.name, t.byte_len, t.ggml_type, t.dims
                )));
            }
            let start = data_base
                .checked_add(t.offset as usize)
                .ok_or_else(|| VegaError::PackParse("tensor offset overflow".to_string()))?;
            let end = start
                .checked_add(t.byte_len as usize)
                .ok_or_else(|| VegaError::PackParse("tensor end overflow".to_string()))?;
            if end > bytes.len() {
                return Err(VegaError::PackParse(format!(
                    "DFlash2 tensor '{}' out of bounds",
                    t.name
                )));
            }
        }
        Ok(Self {
            header,
            data_base,
            backing: bytes,
        })
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.header.tensors.iter().map(|t| t.byte_len).sum()
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&'a [u8]> {
        let entry = self
            .header
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| VegaError::PackParse(format!("DFlash2 tensor '{name}' missing")))?;
        let start = self.data_base + entry.offset as usize;
        let end = start + entry.byte_len as usize;
        Ok(&self.backing[start..end])
    }
}

/// Build a DFlash2 `.pack` byte blob (used in tests and fixture generation).
pub fn build_dflash2_pack(
    n_draft_layers: u16,
    tap_layers: Vec<u16>,
    vocab_size: u32,
    indexed_head_vocab: u32,
    tensors: Vec<(String, GgmlType, Vec<u64>, Vec<u8>)>,
) -> Result<Vec<u8>> {
    let mut entries = Vec::with_capacity(tensors.len());
    let mut payload = Vec::new();
    for (name, ggml_type, dims, data) in tensors {
        let aligned_off = (payload.len() + 63) & !63;
        payload.resize(aligned_off, 0);
        let offset = payload.len() as u64;
        let byte_len = data.len() as u64;
        payload.extend_from_slice(&data);
        entries.push(PackTensorEntry {
            name,
            ggml_type,
            dims,
            offset,
            byte_len,
        });
    }
    let header = DFlash2Header {
        version: 1,
        n_draft_layers,
        tap_layers,
        vocab_size,
        indexed_head_vocab,
        tensors: entries,
    };
    let hdr_bytes = serde_json::to_vec(&header)
        .map_err(|e| VegaError::PackParse(format!("header serialize error: {e}")))?;

    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + 64 + payload.len());
    out.extend_from_slice(&DFLASH2_MAGIC);
    out.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    let data_base = (out.len() + 63) & !63;
    out.resize(data_base, 0);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Descriptor for the elastic BF16 vision projector loaded on demand onto GPU 0 (`~956 MiB`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionManifest {
    pub name: String,
    pub vram_bytes: u64,
    pub patch_size: u32,
    pub tokens_per_image_default: usize,
}

impl Default for VisionManifest {
    fn default() -> Self {
        Self {
            name: "qwen3.8-bf16-vision-projector".to_string(),
            vram_bytes: 956 * 1024 * 1024,
            patch_size: 14,
            tokens_per_image_default: 256,
        }
    }
}

/// Compute the deterministic BLAKE3 hash used in `ImageSpanKey` for multimodal prefix matching.
#[inline]
pub fn hash_image_payload(raw_image_bytes: &[u8]) -> ImageHash {
    ImageHash::from_bytes(raw_image_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_pack_roundtrip() {
        let draft_w = vec![0x33u8; 18 * 8];
        let head_w = vec![0x55u8; 210 * 2];
        let blob = build_dflash2_pack(
            5,
            vec![5, 15, 25, 35, 45],
            248_320,
            32_768,
            vec![
                ("draft.0.wq.weight".into(), GgmlType::Q4_0, vec![256], draft_w.clone()),
                ("draft.head.weight".into(), GgmlType::Q6K, vec![512], head_w.clone()),
            ],
        )
        .unwrap();

        let pack = DFlash2Pack::parse(&blob).unwrap();
        assert_eq!(pack.header.n_draft_layers, 5);
        assert_eq!(pack.header.tap_layers, vec![5, 15, 25, 35, 45]);
        assert_eq!(pack.tensor_bytes("draft.0.wq.weight").unwrap(), draft_w.as_slice());
        assert_eq!(pack.tensor_bytes("draft.head.weight").unwrap(), head_w.as_slice());
        assert_eq!(pack.total_weight_bytes(), (draft_w.len() + head_w.len()) as u64);
    }

    #[test]
    fn df2p_v1_pack_and_draft_vocab_parse_roundtrip() {
        let fc_bytes = vec![0xA5u8; 2 * 18]; // 2 rows x 32 cols q4_0 = 36 B
        let norm_bytes = vec![0x3Fu8; 32 * 4]; // 1 row x 32 cols f32 = 128 B
        let index = format!(
            "cfg hidden 2560\ncfg layers 5\ncfg taps 5,15,25,35,45\ncfg mask_token 248077\n\
             t fc.weight q4_0 2 32 0 {}\nt norm.weight f32 1 32 64 {}\nend\n",
            fc_bytes.len(),
            norm_bytes.len()
        );
        let mut blob = Vec::new();
        blob.extend_from_slice(&DF2P_MAGIC);
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&(index.len() as u32).to_le_bytes());
        blob.extend_from_slice(index.as_bytes());
        blob.extend_from_slice(&fc_bytes);
        blob.resize(12 + index.len() + 64, 0);
        blob.extend_from_slice(&norm_bytes);

        let pack = Df2pPack::parse(&blob).unwrap();
        assert_eq!(pack.config.hidden, 2560);
        assert_eq!(pack.config.layers, 5);
        assert_eq!(pack.config.tap_layers, vec![5, 15, 25, 35, 45]);
        assert_eq!(pack.config.mask_token, 248_077);
        assert_eq!(pack.tensor("fc.weight").unwrap().1, fc_bytes.as_slice());
        assert_eq!(pack.tensor("norm.weight").unwrap().1, norm_bytes.as_slice());
        assert_eq!(pack.total_weight_bytes(), (fc_bytes.len() + norm_bytes.len()) as u64);

        let mut dv_bytes = Vec::new();
        for id in [0i32, 42, 248_319] {
            dv_bytes.extend_from_slice(&id.to_le_bytes());
        }
        assert_eq!(parse_draft_vocab_bin(&dv_bytes, 248_320).unwrap(), vec![0, 42, 248_319]);
        assert!(parse_draft_vocab_bin(&dv_bytes, 100).is_err());
    }
}
