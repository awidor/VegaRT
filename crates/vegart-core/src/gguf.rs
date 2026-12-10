use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::ids::StageId;
use crate::quant::GgmlType;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// GGUF metadata value variants.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::U16(v) => Some(u32::from(v)),
            Self::U8(v) => Some(u32::from(v)),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I32(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::U32(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U8(v) => Some(u64::from(v)),
            Self::I64(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            Self::U64(v) => Some(v as f32),
            Self::I64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F64(v) => Some(v),
            Self::F32(v) => Some(f64::from(v)),
            Self::U64(v) => Some(v as f64),
            Self::U32(v) => Some(f64::from(v)),
            Self::I64(v) => Some(v as f64),
            Self::I32(v) => Some(f64::from(v)),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    fn type_tag(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }
}

/// Parsed tensor entry inside a GGUF file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Relative byte offset from the start of the aligned tensor data section.
    pub relative_offset: u64,
    /// Absolute byte offset from the start of the file.
    pub file_offset: u64,
    /// Validated byte length of the tensor payload.
    pub byte_len: u64,
}

/// Zero-copy parsed view over a GGUF v2/v3 file buffer (such as a `HostFileMap` slice).
#[derive(Clone, Debug)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
}

/// Summary of tensor byte totals partitioned across the fixed `PP=2` pipeline stages.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageWeightInventory {
    pub stage_bytes: [u64; 2],
    pub stage_tensor_counts: [usize; 2],
    pub stage_expert_bytes: [u64; 2],
    pub unmatched_bytes: u64,
    pub unmatched_tensors: Vec<String>,
    pub covered_layers: Vec<u16>,
    pub has_token_embd: bool,
    pub has_output_head: bool,
}

impl GgufFile {
    /// Parse and validate a GGUF v2/v3 header, metadata table, and tensor index from raw bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Self::parse_with_file_len(bytes, bytes.len() as u64)
    }

    /// Parse ONLY the GGUF header from a file on disk without memory-mapping multi-gigabyte
    /// tensor payloads (ideal for the 28.8 GB PLE shard `per_layer_token_embd.weight`).
    pub fn parse_header_from_file(path: &std::path::Path) -> Result<Self> {
        use std::io::Read;
        let file_len = std::fs::metadata(path)?.len();
        let mut cap = (256 * 1024usize).min(file_len as usize);
        loop {
            let mut buf = vec![0u8; cap];
            let mut f_read = std::fs::File::open(path)?;
            f_read.read_exact(&mut buf)?;
            match Self::parse_with_file_len(&buf, file_len) {
                Ok(parsed) => return Ok(parsed),
                Err(VegaError::GgufParse(msg))
                    if msg.contains("unexpected EOF") && (cap as u64) < file_len && cap < 64 * 1024 * 1024 =>
                {
                    cap = (cap * 2).min(file_len as usize).min(64 * 1024 * 1024);
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn parse_with_file_len(bytes: &[u8], file_len: u64) -> Result<Self> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(VegaError::GgufParse(format!(
                "invalid GGUF magic: {magic:?}"
            )));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(VegaError::GgufParse(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }

        let tensor_count = cur.read_u64()?;
        let kv_count = cur.read_u64()?;
        if tensor_count > 1_000_000 || kv_count > 1_000_000 {
            return Err(VegaError::GgufParse(format!(
                "implausible GGUF header counts: tensors={tensor_count}, kv={kv_count}"
            )));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(VegaError::GgufParse(format!(
                "invalid general.alignment={alignment}"
            )));
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()?;
            if n_dims == 0 || n_dims > 8 {
                return Err(VegaError::GgufParse(format!(
                    "tensor '{name}' has invalid n_dims={n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let d = cur.read_u64()?;
                if d == 0 {
                    return Err(VegaError::GgufParse(format!(
                        "tensor '{name}' has zero dimension"
                    )));
                }
                dims.push(d);
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
            let relative_offset = cur.read_u64()?;
            raw_tensors.push((name, dims, ggml_type, relative_offset));
        }

        let data_offset = align_up(cur.pos as u64, alignment);
        if data_offset > file_len {
            return Err(VegaError::GgufParse(format!(
                "data_offset {data_offset} exceeds file length {file_len}"
            )));
        }

        let mut tensors = BTreeMap::new();
        for (name, dims, ggml_type, relative_offset) in raw_tensors {
            let ne0 = dims[0];
            let mut outer = 1u64;
            for &d in &dims[1..] {
                outer = outer.checked_mul(d).ok_or_else(|| {
                    VegaError::GgufParse(format!("tensor '{name}' shape overflow"))
                })?;
            }
            let byte_len = ggml_type.tensor_bytes(ne0, outer)?;
            let file_offset = data_offset.checked_add(relative_offset).ok_or_else(|| {
                VegaError::GgufParse(format!("tensor '{name}' offset overflow"))
            })?;
            let end = file_offset.checked_add(byte_len).ok_or_else(|| {
                VegaError::GgufParse(format!("tensor '{name}' end overflow"))
            })?;
            if end > file_len {
                return Err(VegaError::GgufParse(format!(
                    "tensor '{name}' bounds [{file_offset}..{end}) exceed file length {file_len}"
                )));
            }
            if tensors
                .insert(
                    name.clone(),
                    GgufTensorInfo {
                        name,
                        dims,
                        ggml_type,
                        relative_offset,
                        file_offset,
                        byte_len,
                    },
                )
                .is_some()
            {
                return Err(VegaError::GgufParse("duplicate tensor name".to_string()));
            }
        }

        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    /// Borrow a zero-copy byte slice for the named tensor from the backing file bytes.
    pub fn tensor_bytes<'a>(&self, backing: &'a [u8], name: &str) -> Result<&'a [u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| VegaError::GgufParse(format!("tensor '{name}' not found")))?;
        let start = usize::try_from(info.file_offset)
            .map_err(|_| VegaError::GgufParse("offset exceeds usize".to_string()))?;
        let len = usize::try_from(info.byte_len)
            .map_err(|_| VegaError::GgufParse("len exceeds usize".to_string()))?;
        backing
            .get(start..start + len)
            .ok_or_else(|| VegaError::GgufParse(format!("tensor '{name}' out of bounds")))
    }

    /// Partition all tensors across fixed `PP=2` stages (`Stage0`: layers `0..layer_split` + token_embd,
    /// `Stage1`: layers `layer_split..` + output_norm + output / lm_head).
    pub fn stage_inventory(&self, layer_split: u16) -> StageWeightInventory {
        let mut inv = StageWeightInventory::default();
        let mut layers = std::collections::BTreeSet::new();
        for info in self.tensors.values() {
            if let Some(rest) = info.name.strip_prefix("blk.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(layer) = rest[..dot].parse::<u16>() {
                        layers.insert(layer);
                    }
                }
            }
            if info.name.starts_with("token_embd") || info.name.starts_with("tok_embeddings") {
                inv.has_token_embd = true;
            }
            if info.name.starts_with("output.weight") || info.name.starts_with("lm_head") {
                inv.has_output_head = true;
            }
            let assigned = classify_tensor_stage(&info.name, layer_split);
            if let Some(stage) = assigned {
                let idx = stage.index();
                inv.stage_bytes[idx] = inv.stage_bytes[idx].saturating_add(info.byte_len);
                inv.stage_tensor_counts[idx] += 1;
                if info.name.contains("exps") || info.name.contains("expert") {
                    inv.stage_expert_bytes[idx] =
                        inv.stage_expert_bytes[idx].saturating_add(info.byte_len);
                }
            } else {
                inv.unmatched_bytes = inv.unmatched_bytes.saturating_add(info.byte_len);
                inv.unmatched_tensors.push(info.name.clone());
            }
        }
        inv.covered_layers = layers.into_iter().collect();
        inv
    }
}

fn classify_tensor_stage(name: &str, layer_split: u16) -> Option<StageId> {
    if let Some(rest) = name.strip_prefix("blk.") {
        let dot = rest.find('.')?;
        let layer: u16 = rest[..dot].parse().ok()?;
        return Some(if layer < layer_split {
            StageId::Stage0
        } else {
            StageId::Stage1
        });
    }
    if name.starts_with("token_embd") || name.starts_with("tok_embeddings") {
        return Some(StageId::Stage0);
    }
    if name.starts_with("output") || name.starts_with("lm_head") {
        return Some(StageId::Stage1);
    }
    None
}

/// Deterministic in-memory GGUF v3 builder for unit tests, synthetic fixtures, and `vegart inspect`.
#[derive(Clone, Debug, Default)]
pub struct GgufBuilder {
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
    alignment: u64,
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
            alignment: GGUF_DEFAULT_ALIGNMENT,
        }
    }

    pub fn alignment(mut self, align: u64) -> Self {
        self.alignment = align;
        self
    }

    pub fn add_meta(mut self, key: impl Into<String>, value: GgufValue) -> Self {
        self.metadata.push((key.into(), value));
        self
    }

    pub fn add_tensor(
        mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) -> Result<Self> {
        let name = name.into();
        if dims.is_empty() {
            return Err(VegaError::GgufParse("tensor must have >= 1 dim".to_string()));
        }
        let outer: u64 = dims[1..].iter().copied().product();
        let expected = ggml_type.tensor_bytes(dims[0], outer)?;
        if data.len() as u64 != expected {
            return Err(VegaError::GgufParse(format!(
                "tensor '{name}' payload len {} != expected {expected}",
                data.len()
            )));
        }
        self.tensors.push((name, dims, ggml_type, data));
        Ok(self)
    }

    /// Serialize into a valid aligned GGUF v3 byte vector.
    pub fn build(self) -> Result<Vec<u8>> {
        if self.alignment == 0 || !self.alignment.is_power_of_two() {
            return Err(VegaError::GgufParse("alignment must be power of two".to_string()));
        }
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());

        let has_align = self.metadata.iter().any(|(k, _)| k == "general.alignment");
        let kv_len = self.metadata.len() + usize::from(!has_align && self.alignment != GGUF_DEFAULT_ALIGNMENT);
        out.extend_from_slice(&(kv_len as u64).to_le_bytes());

        for (k, v) in &self.metadata {
            write_string(&mut out, k);
            out.extend_from_slice(&v.type_tag().to_le_bytes());
            write_value(&mut out, v)?;
        }
        if !has_align && self.alignment != GGUF_DEFAULT_ALIGNMENT {
            write_string(&mut out, "general.alignment");
            let v = GgufValue::U32(self.alignment as u32);
            out.extend_from_slice(&v.type_tag().to_le_bytes());
            write_value(&mut out, &v)?;
        }

        // Compute relative offsets inside the tensor data block
        let mut rel_offset = 0u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (_, _, _, data) in &self.tensors {
            offsets.push(rel_offset);
            rel_offset = align_up(rel_offset + data.len() as u64, self.alignment);
        }

        for ((name, dims, ggml_type, _), rel) in self.tensors.iter().zip(offsets.iter()) {
            write_string(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(*ggml_type as u32).to_le_bytes());
            out.extend_from_slice(&rel.to_le_bytes());
        }

        let data_start = align_up(out.len() as u64, self.alignment) as usize;
        out.resize(data_start, 0);

        for ((_, _, _, data), &rel) in self.tensors.iter().zip(offsets.iter()) {
            let target = data_start + rel as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(data);
        }

        Ok(out)
    }
}

#[inline]
fn align_up(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_value(out: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::String(s) => write_string(out, s),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Array(items) => {
            let elem_tag = items.first().map(GgufValue::type_tag).unwrap_or(4);
            out.extend_from_slice(&elem_tag.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                if item.type_tag() != elem_tag {
                    return Err(VegaError::GgufParse(
                        "heterogeneous GGUF array is invalid".to_string(),
                    ));
                }
                write_value(out, item)?;
            }
        }
    }
    Ok(())
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| VegaError::GgufParse("cursor overflow".to_string()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| VegaError::GgufParse("unexpected EOF in GGUF".to_string()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| VegaError::GgufParse("string len overflow".to_string()))?;
        let raw = self.read_bytes(len)?;
        String::from_utf8(raw.to_vec())
            .map_err(|e| VegaError::GgufParse(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)
                    .map_err(|_| VegaError::GgufParse("array len overflow".to_string()))?;
                if count > 10_000_000 {
                    return Err(VegaError::GgufParse(format!(
                        "implausible GGUF array length {count}"
                    )));
                }
                let mut items = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    items.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            _ => Err(VegaError::GgufParse(format!(
                "unknown GGUF value type tag {vtype}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_builder_and_parser_roundtrip_and_stage_inventory() {
        let q8_payload = vec![0x42u8; 34 * 4]; // 128 elems
        let q6_payload = vec![0x11u8; 210 * 2]; // 512 elems
        let iq3s_payload = vec![0x77u8; 110 * 2]; // 512 elems

        let bytes = GgufBuilder::new()
            .alignment(64)
            .add_meta("general.name", GgufValue::String("qwen3.8-test".into()))
            .add_meta("qwen.block_count", GgufValue::U32(48))
            .add_meta(
                "qwen.taps",
                GgufValue::Array(vec![GgufValue::U32(5), GgufValue::U32(15)]),
            )
            .add_tensor("token_embd.weight", vec![128], GgmlType::Q8_0, q8_payload.clone())
            .unwrap()
            .add_tensor("blk.0.ffn_gate_exps.weight", vec![512], GgmlType::Iq3S, iq3s_payload.clone())
            .unwrap()
            .add_tensor("blk.25.ffn_gate_exps.weight", vec![512], GgmlType::Iq3S, iq3s_payload.clone())
            .unwrap()
            .add_tensor("output.weight", vec![512], GgmlType::Q6K, q6_payload.clone())
            .unwrap()
            .build()
            .unwrap();

        let parsed = GgufFile::parse(&bytes).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.alignment, 64);
        assert_eq!(
            parsed.metadata.get("general.name").and_then(GgufValue::as_str),
            Some("qwen3.8-test")
        );
        assert_eq!(parsed.tensor_bytes(&bytes, "token_embd.weight").unwrap(), q8_payload.as_slice());
        assert_eq!(parsed.tensor_bytes(&bytes, "output.weight").unwrap(), q6_payload.as_slice());

        let inv = parsed.stage_inventory(25);
        assert_eq!(inv.stage_tensor_counts, [2, 2]);
        assert_eq!(inv.stage_bytes[0], (q8_payload.len() + iq3s_payload.len()) as u64);
        assert_eq!(inv.stage_bytes[1], (iq3s_payload.len() + q6_payload.len()) as u64);
        assert_eq!(inv.stage_expert_bytes, [iq3s_payload.len() as u64; 2]);
        assert!(inv.unmatched_tensors.is_empty());
    }
}
