use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use vegart_core::{GdnHandle, KvSpillHandle, Result, TapHandle, VegaError};

/// Configuration for the L2 pinned host-RAM HiCache pool (`48-64 GiB` in production).
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct L2RamConfig {
    pub max_gdn_slots: usize,
    pub max_tap_slots: usize,
    pub max_kv_blocks: usize,
}

impl Default for L2RamConfig {
    fn default() -> Self {
        Self {
            max_gdn_slots: 512,
            max_tap_slots: 512,
            max_kv_blocks: 4_096,
        }
    }
}

#[derive(Clone, Debug)]
struct GdnEntry {
    bytes: Arc<Vec<u8>>,
    ref_count: u32,
    in_flight: bool,
    last_access: u64,
}

#[derive(Clone, Debug)]
struct TapEntry {
    bytes: Arc<Vec<u8>>,
    ref_count: u32,
    in_flight: bool,
    last_access: u64,
}

#[derive(Clone, Debug)]
struct KvSpillEntry {
    /// Shared so promotions and L3 write-behind jobs can hold the bytes without a copy.
    stage_bytes: Arc<[Vec<u8>; 2]>,
    valid_tokens: u8,
    ref_count: u32,
    in_flight: bool,
    last_access: u64,
}

/// Snapshot of L2 pinned host-RAM pool utilization.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct L2RamStats {
    pub gdn_used: usize,
    pub gdn_capacity: usize,
    pub gdn_bytes: u64,
    pub tap_used: usize,
    pub tap_capacity: usize,
    pub tap_bytes: u64,
    pub kv_blocks_used: usize,
    pub kv_blocks_capacity: usize,
    pub kv_bytes: u64,
}

/// L2 Host-RAM HiCache managing exact FP32 GDN+PLE snapshots, DFlash2 tap rings,
/// and spilled 64-token `k8v4` + paged `idx_pooled` blocks.
#[derive(Debug)]
pub struct L2RamPool {
    cfg: L2RamConfig,
    next_gdn_id: u64,
    next_tap_id: u64,
    next_kv_id: u64,
    tick: u64,
    gdn: HashMap<GdnHandle, GdnEntry>,
    taps: HashMap<TapHandle, TapEntry>,
    kv: HashMap<KvSpillHandle, KvSpillEntry>,
    /// Byte totals kept incrementally so `stats()` is `O(1)` on a full pool.
    gdn_bytes: u64,
    tap_bytes: u64,
    kv_bytes: u64,
}

impl L2RamPool {
    pub fn new(cfg: L2RamConfig) -> Self {
        Self {
            cfg,
            next_gdn_id: 1,
            next_tap_id: 1,
            next_kv_id: 1,
            tick: 0,
            gdn: HashMap::new(),
            taps: HashMap::new(),
            kv: HashMap::new(),
            gdn_bytes: 0,
            tap_bytes: 0,
            kv_bytes: 0,
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    // --- GDN Snapshots ---

    pub fn gdn_len(&self) -> usize {
        self.gdn.len()
    }

    pub fn gdn_capacity(&self) -> usize {
        self.cfg.max_gdn_slots
    }

    pub fn is_gdn_full(&self) -> bool {
        self.gdn.len() >= self.cfg.max_gdn_slots
    }

    pub fn insert_gdn(&mut self, bytes: Vec<u8>) -> Result<GdnHandle> {
        self.insert_gdn_arc(Arc::new(bytes))
    }

    /// Insert GDN snapshot bytes already shared with another owner (e.g. an L3 write-behind job).
    pub fn insert_gdn_arc(&mut self, bytes: Arc<Vec<u8>>) -> Result<GdnHandle> {
        if self.gdn.len() >= self.cfg.max_gdn_slots {
            return Err(VegaError::CapacityExhausted(format!(
                "L2 GDN pool full ({}/{})",
                self.gdn.len(),
                self.cfg.max_gdn_slots
            )));
        }
        let handle = GdnHandle::new(self.next_gdn_id);
        self.next_gdn_id += 1;
        let t = self.next_tick();
        self.gdn_bytes += bytes.len() as u64;
        self.gdn.insert(
            handle,
            GdnEntry {
                bytes,
                ref_count: 1,
                in_flight: false,
                last_access: t,
            },
        );
        Ok(handle)
    }

    pub fn get_gdn(&mut self, handle: GdnHandle) -> Option<&[u8]> {
        let t = self.next_tick();
        let entry = self.gdn.get_mut(&handle)?;
        entry.last_access = t;
        Some(entry.bytes.as_slice())
    }

    /// Zero-copy O(1) refcounted handle to cached GDN snapshot bytes (avoids 113 MiB clone on cache hit!).
    pub fn get_gdn_arc(&mut self, handle: GdnHandle) -> Option<Arc<Vec<u8>>> {
        let t = self.next_tick();
        let entry = self.gdn.get_mut(&handle)?;
        entry.last_access = t;
        Some(Arc::clone(&entry.bytes))
    }

    pub fn peek_gdn(&self, handle: GdnHandle) -> Option<&[u8]> {
        self.gdn.get(&handle).map(|e| e.bytes.as_slice())
    }

    /// Shared handle to GDN bytes without touching LRU state (zero-copy L3 write-behind).
    pub fn peek_gdn_arc(&self, handle: GdnHandle) -> Option<Arc<Vec<u8>>> {
        self.gdn.get(&handle).map(|e| Arc::clone(&e.bytes))
    }

    pub fn set_gdn_in_flight(&mut self, handle: GdnHandle, in_flight: bool) -> Result<()> {
        let entry = self
            .gdn
            .get_mut(&handle)
            .ok_or_else(|| VegaError::Cache(format!("unknown GDN handle {handle}")))?;
        entry.in_flight = in_flight;
        Ok(())
    }

    pub fn is_gdn_in_flight(&self, handle: GdnHandle) -> bool {
        self.gdn.get(&handle).map(|e| e.in_flight).unwrap_or(false)
    }

    pub fn retain_gdn(&mut self, handle: GdnHandle) -> Result<()> {
        let entry = self
            .gdn
            .get_mut(&handle)
            .ok_or_else(|| VegaError::Cache(format!("unknown GDN handle {handle}")))?;
        entry.ref_count += 1;
        Ok(())
    }

    pub fn release_gdn(&mut self, handle: GdnHandle) -> Result<bool> {
        let remove = {
            let entry = self
                .gdn
                .get_mut(&handle)
                .ok_or_else(|| VegaError::Cache(format!("unknown GDN handle {handle}")))?;
            if entry.in_flight && entry.ref_count == 1 {
                return Err(VegaError::Cache(format!(
                    "cannot release last ref to in-flight GDN {handle}"
                )));
            }
            entry.ref_count -= 1;
            entry.ref_count == 0
        };
        if remove {
            if let Some(entry) = self.gdn.remove(&handle) {
                self.gdn_bytes -= entry.bytes.len() as u64;
                if let Ok(buf) = Arc::try_unwrap(entry.bytes) {
                    vegart_core::buf_pool::recycle_buf(buf);
                }
            }
        }
        Ok(remove)
    }

    // --- DFlash2 Taps ---

    pub fn tap_len(&self) -> usize {
        self.taps.len()
    }

    pub fn is_tap_full(&self) -> bool {
        self.taps.len() >= self.cfg.max_tap_slots
    }

    pub fn insert_tap(&mut self, bytes: Vec<u8>) -> Result<TapHandle> {
        self.insert_tap_arc(Arc::new(bytes))
    }

    /// Insert tap bytes already shared with another owner (e.g. an L3 write-behind job).
    pub fn insert_tap_arc(&mut self, bytes: Arc<Vec<u8>>) -> Result<TapHandle> {
        if self.taps.len() >= self.cfg.max_tap_slots {
            return Err(VegaError::CapacityExhausted(format!(
                "L2 TapCache full ({}/{})",
                self.taps.len(),
                self.cfg.max_tap_slots
            )));
        }
        let handle = TapHandle::new(self.next_tap_id);
        self.next_tap_id += 1;
        let t = self.next_tick();
        self.tap_bytes += bytes.len() as u64;
        self.taps.insert(
            handle,
            TapEntry {
                bytes,
                ref_count: 1,
                in_flight: false,
                last_access: t,
            },
        );
        Ok(handle)
    }

    pub fn get_tap(&mut self, handle: TapHandle) -> Option<&[u8]> {
        let t = self.next_tick();
        let entry = self.taps.get_mut(&handle)?;
        entry.last_access = t;
        Some(entry.bytes.as_slice())
    }

    /// Zero-copy O(1) refcounted handle to cached DFlash2 tap snapshot bytes.
    pub fn get_tap_arc(&mut self, handle: TapHandle) -> Option<Arc<Vec<u8>>> {
        let t = self.next_tick();
        let entry = self.taps.get_mut(&handle)?;
        entry.last_access = t;
        Some(Arc::clone(&entry.bytes))
    }

    pub fn peek_tap(&self, handle: TapHandle) -> Option<&[u8]> {
        self.taps.get(&handle).map(|e| e.bytes.as_slice())
    }

    /// Shared handle to tap bytes without touching LRU state (zero-copy L3 write-behind).
    pub fn peek_tap_arc(&self, handle: TapHandle) -> Option<Arc<Vec<u8>>> {
        self.taps.get(&handle).map(|e| Arc::clone(&e.bytes))
    }

    pub fn retain_tap(&mut self, handle: TapHandle) -> Result<()> {
        let entry = self
            .taps
            .get_mut(&handle)
            .ok_or_else(|| VegaError::Cache(format!("unknown Tap handle {handle}")))?;
        entry.ref_count += 1;
        Ok(())
    }

    pub fn release_tap(&mut self, handle: TapHandle) -> Result<bool> {
        let remove = {
            let entry = self
                .taps
                .get_mut(&handle)
                .ok_or_else(|| VegaError::Cache(format!("unknown Tap handle {handle}")))?;
            if entry.in_flight && entry.ref_count == 1 {
                return Err(VegaError::Cache(format!(
                    "cannot release last ref to in-flight Tap {handle}"
                )));
            }
            entry.ref_count -= 1;
            entry.ref_count == 0
        };
        if remove {
            if let Some(entry) = self.taps.remove(&handle) {
                self.tap_bytes -= entry.bytes.len() as u64;
                if let Ok(buf) = Arc::try_unwrap(entry.bytes) {
                    vegart_core::buf_pool::recycle_buf(buf);
                }
            }
        }
        Ok(remove)
    }

    // --- Spilled KV Blocks ---

    pub fn kv_len(&self) -> usize {
        self.kv.len()
    }

    pub fn kv_capacity(&self) -> usize {
        self.cfg.max_kv_blocks
    }

    pub fn kv_free_slots(&self) -> usize {
        self.cfg.max_kv_blocks.saturating_sub(self.kv.len())
    }

    pub fn insert_kv_block(
        &mut self,
        stage_bytes: [Vec<u8>; 2],
        valid_tokens: u8,
    ) -> Result<KvSpillHandle> {
        self.insert_kv_block_arc(Arc::new(stage_bytes), valid_tokens)
    }

    /// Insert spilled KV block bytes already shared with another owner.
    pub fn insert_kv_block_arc(
        &mut self,
        stage_bytes: Arc<[Vec<u8>; 2]>,
        valid_tokens: u8,
    ) -> Result<KvSpillHandle> {
        if self.kv.len() >= self.cfg.max_kv_blocks {
            return Err(VegaError::CapacityExhausted(format!(
                "L2 KV spill pool full ({}/{})",
                self.kv.len(),
                self.cfg.max_kv_blocks
            )));
        }
        let handle = KvSpillHandle::new(self.next_kv_id);
        self.next_kv_id += 1;
        let t = self.next_tick();
        self.kv_bytes += (stage_bytes[0].len() + stage_bytes[1].len()) as u64;
        self.kv.insert(
            handle,
            KvSpillEntry {
                stage_bytes,
                valid_tokens,
                ref_count: 1,
                in_flight: false,
                last_access: t,
            },
        );
        Ok(handle)
    }

    pub fn get_kv_block(&mut self, handle: KvSpillHandle) -> Option<(&[Vec<u8>; 2], u8)> {
        let t = self.next_tick();
        let entry = self.kv.get_mut(&handle)?;
        entry.last_access = t;
        Some((&*entry.stage_bytes, entry.valid_tokens))
    }

    /// Zero-copy shared handle to a spilled KV block (L2 -> L1 promotion H2D source).
    pub fn get_kv_block_arc(&mut self, handle: KvSpillHandle) -> Option<(Arc<[Vec<u8>; 2]>, u8)> {
        let t = self.next_tick();
        let entry = self.kv.get_mut(&handle)?;
        entry.last_access = t;
        Some((Arc::clone(&entry.stage_bytes), entry.valid_tokens))
    }

    pub fn peek_kv_block(&self, handle: KvSpillHandle) -> Option<(&[Vec<u8>; 2], u8)> {
        self.kv
            .get(&handle)
            .map(|e| (&*e.stage_bytes, e.valid_tokens))
    }

    /// Shared handle to a spilled KV block without touching LRU state (zero-copy L3 write-behind).
    pub fn peek_kv_block_arc(&self, handle: KvSpillHandle) -> Option<(Arc<[Vec<u8>; 2]>, u8)> {
        self.kv
            .get(&handle)
            .map(|e| (Arc::clone(&e.stage_bytes), e.valid_tokens))
    }

    pub fn retain_kv_block(&mut self, handle: KvSpillHandle) -> Result<()> {
        let entry = self
            .kv
            .get_mut(&handle)
            .ok_or_else(|| VegaError::Cache(format!("unknown KV spill handle {handle}")))?;
        entry.ref_count += 1;
        Ok(())
    }

    pub fn release_kv_block(&mut self, handle: KvSpillHandle) -> Result<bool> {
        let remove = {
            let entry = self
                .kv
                .get_mut(&handle)
                .ok_or_else(|| VegaError::Cache(format!("unknown KV spill handle {handle}")))?;
            if entry.in_flight && entry.ref_count == 1 {
                return Err(VegaError::Cache(format!(
                    "cannot release last ref to in-flight KV spill {handle}"
                )));
            }
            entry.ref_count -= 1;
            entry.ref_count == 0
        };
        if remove {
            if let Some(entry) = self.kv.remove(&handle) {
                self.kv_bytes -= (entry.stage_bytes[0].len() + entry.stage_bytes[1].len()) as u64;
            }
        }
        Ok(remove)
    }

    /// `O(1)` utilization snapshot (published to `/v1/status` after every engine step).
    pub fn stats(&self) -> L2RamStats {
        L2RamStats {
            gdn_used: self.gdn.len(),
            gdn_capacity: self.cfg.max_gdn_slots,
            gdn_bytes: self.gdn_bytes,
            tap_used: self.taps.len(),
            tap_capacity: self.cfg.max_tap_slots,
            tap_bytes: self.tap_bytes,
            kv_blocks_used: self.kv.len(),
            kv_blocks_capacity: self.cfg.max_kv_blocks,
            kv_bytes: self.kv_bytes,
        }
    }

    /// Recompute the byte totals (`O(n)`, audits only) and compare with the incremental counters.
    pub fn audit_byte_counters(&self) -> Result<()> {
        let gdn: u64 = self.gdn.values().map(|e| e.bytes.len() as u64).sum();
        let tap: u64 = self.taps.values().map(|e| e.bytes.len() as u64).sum();
        let kv: u64 = self
            .kv
            .values()
            .map(|e| (e.stage_bytes[0].len() + e.stage_bytes[1].len()) as u64)
            .sum();
        if (gdn, tap, kv) != (self.gdn_bytes, self.tap_bytes, self.kv_bytes) {
            return Err(VegaError::Cache(format!(
                "L2 byte counters drifted: tracked=({}, {}, {}) actual=({gdn}, {tap}, {kv})",
                self.gdn_bytes, self.tap_bytes, self.kv_bytes
            )));
        }
        Ok(())
    }

    /// Ref-count map for L2 GDN handles (used by HiCache invariant audits).
    pub fn gdn_ref_counts(&self) -> HashMap<GdnHandle, u32> {
        self.gdn.iter().map(|(&h, e)| (h, e.ref_count)).collect()
    }

    /// Ref-count map for L2 DFlash2 tap handles (used by HiCache invariant audits).
    pub fn tap_ref_counts(&self) -> HashMap<TapHandle, u32> {
        self.taps.iter().map(|(&h, e)| (h, e.ref_count)).collect()
    }

    /// Ref-count map for L2 spilled KV handles (used by HiCache invariant audits).
    pub fn kv_ref_counts(&self) -> HashMap<KvSpillHandle, u32> {
        self.kv.iter().map(|(&h, e)| (h, e.ref_count)).collect()
    }
}
