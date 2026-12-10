use rayon::prelude::*;

use crate::error::{Result, VegaError};
use crate::ids::TokenId;

pub const PLE_MAGIC: [u8; 4] = *b"VPLE";
pub const PLE_HEADER_BYTES: usize = 32;

/// Parsed header of a RAM-mapped Per-Layer Embedding (PLE) table.
///
/// Binary layout:
/// - `0..4`:   magic `"VPLE"`
/// - `4..8`:   version (`1`)
/// - `8..16`:  `num_rows: u64` (e.g. `320_001_536`)
/// - `16..20`: `row_bytes: u32` (compact `IQ4_NL` row size)
/// - `20..24`: `n_layers: u32`
/// - `24..32`: reserved (`0`)
/// - `32..`:   contiguous row data `[num_rows][row_bytes]`
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PleHeader {
    pub version: u32,
    pub num_rows: u64,
    pub row_bytes: u32,
    pub n_layers: u32,
}

/// Zero-copy view over a RAM-mapped (`mlock`ed) PLE file with parallel `rayon` row gather.
#[derive(Clone, Debug)]
pub struct PleTable<'a> {
    pub header: PleHeader,
    data: &'a [u8],
}

impl<'a> PleTable<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < PLE_HEADER_BYTES {
            return Err(VegaError::PackParse("PLE file smaller than header".to_string()));
        }
        if bytes[0..4] != PLE_MAGIC {
            return Err(VegaError::PackParse("invalid PLE magic".to_string()));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != 1 {
            return Err(VegaError::PackParse(format!(
                "unsupported PLE version {version}"
            )));
        }
        let num_rows = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let row_bytes = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let n_layers = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        if row_bytes == 0 || n_layers == 0 {
            return Err(VegaError::PackParse(
                "PLE row_bytes and n_layers must be > 0".to_string(),
            ));
        }
        let payload_bytes = num_rows
            .checked_mul(u64::from(row_bytes))
            .ok_or_else(|| VegaError::PackParse("PLE payload size overflow".to_string()))?;
        let expected_len = (PLE_HEADER_BYTES as u64)
            .checked_add(payload_bytes)
            .ok_or_else(|| VegaError::PackParse("PLE total size overflow".to_string()))?;
        if (bytes.len() as u64) < expected_len {
            return Err(VegaError::PackParse(format!(
                "PLE truncated: len {} < expected {expected_len}",
                bytes.len()
            )));
        }
        Ok(Self {
            header: PleHeader {
                version,
                num_rows,
                row_bytes,
                n_layers,
            },
            data: &bytes[PLE_HEADER_BYTES..expected_len as usize],
        })
    }

    /// Borrow a single compact row slice by row index.
    pub fn row(&self, row_idx: u64) -> Result<&'a [u8]> {
        if row_idx >= self.header.num_rows {
            return Err(VegaError::PackParse(format!(
                "PLE row {row_idx} out of bounds (num_rows={})",
                self.header.num_rows
            )));
        }
        let stride = self.header.row_bytes as usize;
        let off = usize::try_from(row_idx)
            .ok()
            .and_then(|r| r.checked_mul(stride))
            .ok_or_else(|| VegaError::PackParse("PLE row offset overflow".to_string()))?;
        Ok(&self.data[off..off + stride])
    }

    /// Gather compact `IQ4_NL` PLE rows for a batch of tokens in parallel using `rayon`,
    /// writing into a contiguous staging buffer ready for async H2D upload.
    pub fn gather_tokens(&self, tokens: &[TokenId]) -> Result<Vec<u8>> {
        let stride = self.header.row_bytes as usize;
        for &tok in tokens {
            if u64::from(tok.as_u32()) >= self.header.num_rows {
                return Err(VegaError::PackParse(format!(
                    "token {tok} out of PLE row bounds ({})",
                    self.header.num_rows
                )));
            }
        }
        let mut staging = vec![0u8; tokens.len() * stride];
        if tokens.len() < 32 {
            for (i, &tok) in tokens.iter().enumerate() {
                let src = self.row(u64::from(tok.as_u32()))?;
                staging[i * stride..(i + 1) * stride].copy_from_slice(src);
            }
        } else {
            staging
                .par_chunks_exact_mut(stride)
                .zip(tokens.par_iter())
                .for_each(|(dst_row, &tok)| {
                    let off = tok.as_usize() * stride;
                    dst_row.copy_from_slice(&self.data[off..off + stride]);
                });
        }
        Ok(staging)
    }
}

/// Build a synthetic PLE binary blob (used in tests and mock fixtures).
pub fn build_synthetic_ple(num_rows: u64, row_bytes: u32, n_layers: u32, fill: impl Fn(u64, &mut [u8])) -> Vec<u8> {
    let total = PLE_HEADER_BYTES + (num_rows as usize) * (row_bytes as usize);
    let mut buf = vec![0u8; total];
    buf[0..4].copy_from_slice(&PLE_MAGIC);
    buf[4..8].copy_from_slice(&1u32.to_le_bytes());
    buf[8..16].copy_from_slice(&num_rows.to_le_bytes());
    buf[16..20].copy_from_slice(&row_bytes.to_le_bytes());
    buf[20..24].copy_from_slice(&n_layers.to_le_bytes());
    let stride = row_bytes as usize;
    for r in 0..num_rows {
        let off = PLE_HEADER_BYTES + (r as usize) * stride;
        fill(r, &mut buf[off..off + stride]);
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_table_parallel_gather_matches_rows_bitwise() {
        let raw = build_synthetic_ple(128, 36, 48, |r, dst| {
            for (j, b) in dst.iter_mut().enumerate() {
                *b = ((r as usize * 17 + j * 3) & 0xff) as u8;
            }
        });
        let ple = PleTable::parse(&raw).unwrap();
        assert_eq!(ple.header.num_rows, 128);
        let tokens: Vec<TokenId> = (0..64).map(|i| TokenId::new((i * 7) % 128)).collect();
        let gathered = ple.gather_tokens(&tokens).unwrap();
        assert_eq!(gathered.len(), 64 * 36);
        for (i, &tok) in tokens.iter().enumerate() {
            assert_eq!(
                &gathered[i * 36..(i + 1) * 36],
                ple.row(u64::from(tok.as_u32())).unwrap()
            );
        }
    }
}
