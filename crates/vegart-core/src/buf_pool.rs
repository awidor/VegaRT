//! Lock-light recycle pool for large host-RAM snapshot buffers (`>= 1 MiB`, e.g., 118 MiB GDN
//! snapshots and 5 MiB DFlash2 tap rings) so checkpoint capture avoids repeated Linux `mmap` /
//! `munmap`, 28,800 minor page faults per snapshot, and TLB shootdowns on L2 RAM eviction.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const MIN_POOLED_BYTES: usize = 1024 * 1024;
const MAX_POOLED_PER_SIZE: usize = 6;

fn pool() -> &'static Mutex<HashMap<usize, Vec<Vec<u8>>>> {
    static POOL: OnceLock<Mutex<HashMap<usize, Vec<Vec<u8>>>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Pop a previously faulted buffer of exact length `len` from the recycle pool, or return `None`
/// if none is cached (or `len < 1 MiB`).
pub fn take_recycled_buf(len: usize) -> Option<Vec<u8>> {
    if len < MIN_POOLED_BYTES {
        return None;
    }
    let mut guard = pool().lock().ok()?;
    guard.get_mut(&len).and_then(Vec::pop)
}

/// Return a large buffer to the recycle pool for reuse by future GDN/tap checkpoints.
/// Buffers smaller than `1 MiB` or beyond the per-size cap are dropped normally.
pub fn recycle_buf(buf: Vec<u8>) {
    let len = buf.len();
    if len < MIN_POOLED_BYTES {
        return;
    }
    if let Ok(mut guard) = pool().lock() {
        let slot = guard.entry(len).or_default();
        if slot.len() < MAX_POOLED_PER_SIZE {
            slot.push(buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_buffers_are_not_pooled_and_large_buffers_roundtrip() {
        recycle_buf(vec![0u8; 4096]);
        assert!(take_recycled_buf(4096).is_none());

        let len = MIN_POOLED_BYTES + 123;
        let b = vec![42u8; len];
        let ptr = b.as_ptr();
        recycle_buf(b);
        let got = take_recycled_buf(len).expect("large buffer should recycle");
        assert_eq!(got.len(), len);
        assert_eq!(got.as_ptr(), ptr);
    }
}
