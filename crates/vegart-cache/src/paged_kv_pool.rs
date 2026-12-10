use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use vegart_core::ids::TOKENS_PER_BLOCK;
use vegart_core::{BlockId, PageId, Result, VegaError};

#[derive(Clone, Debug, Default)]
struct BlockSlot {
    allocated: bool,
    ref_count: u32,
    /// Active sequence execution pins + in-flight async DMA transfer pins.
    pin_count: u32,
    valid_tokens: u8,
}

/// Result of preparing a block for mutation via Copy-on-Write.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CowForkOutcome {
    /// Block had `ref_count == 1` (exclusively owned) and can be appended to in place (`0` copy).
    ReusedInPlace(BlockId),
    /// Block was shared (`ref_count > 1`): caller must copy `valid_tokens` (`1..=63`) from `src` to `dst`.
    Copied {
        src: BlockId,
        dst: BlockId,
        valid_tokens: u8,
    },
}

/// Snapshot of L1 CoW paged pool utilization.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolStats {
    pub total_blocks: u32,
    pub allocated_blocks: u32,
    pub free_blocks: u32,
    pub pinned_blocks: u32,
    pub total_logical_refs: u64,
    pub cow_forks_total: u64,
}

/// 64-cell (`16` pages × `4` tokens) Copy-on-Write Paged VRAM Pool managing `BlockId`s shared
/// across Stage 0 and Stage 1 (each block owns K, V, and paged FP32 `idx_pooled`).
#[derive(Debug)]
pub struct PagedKvPool {
    slots: Vec<BlockSlot>,
    free_list: Vec<BlockId>,
    allocated_count: u32,
    cow_forks_total: u64,
    /// Sum of `ref_count` over allocated blocks (kept incrementally so `stats()` is `O(1)`).
    total_refs: u64,
    /// Allocated blocks with `pin_count > 0` (kept incrementally so `stats()` is `O(1)`).
    pinned_blocks: u32,
}

impl PagedKvPool {
    pub fn new(total_blocks: u32) -> Self {
        let mut free_list = Vec::with_capacity(total_blocks as usize);
        // Push in reverse so lowest BlockIds allocate first (deterministic & cache-friendly).
        for id in (0..total_blocks).rev() {
            free_list.push(BlockId::new(id));
        }
        Self {
            slots: vec![BlockSlot::default(); total_blocks as usize],
            free_list,
            allocated_count: 0,
            cow_forks_total: 0,
            total_refs: 0,
            pinned_blocks: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> u32 {
        self.slots.len() as u32
    }

    #[inline]
    pub fn free_count(&self) -> u32 {
        self.free_list.len() as u32
    }

    #[inline]
    pub fn allocated_count(&self) -> u32 {
        self.allocated_count
    }

    /// Allocate a fresh physical 64-token block (`ref_count = 1`, optionally pinned).
    pub fn alloc(&mut self, pinned: bool) -> Result<BlockId> {
        let id = self.free_list.pop().ok_or_else(|| {
            VegaError::CapacityExhausted(format!(
                "L1 PagedKvPool exhausted (all {} blocks allocated)",
                self.slots.len()
            ))
        })?;
        let slot = &mut self.slots[id.as_usize()];
        debug_assert!(!slot.allocated && slot.ref_count == 0 && slot.pin_count == 0);
        slot.allocated = true;
        slot.ref_count = 1;
        slot.pin_count = u32::from(pinned);
        slot.valid_tokens = 0;
        self.allocated_count += 1;
        self.total_refs += 1;
        self.pinned_blocks += u32::from(pinned);
        Ok(id)
    }

    /// Increment reference count on an allocated block (zero-copy CoW share).
    pub fn retain(&mut self, id: BlockId, pin: bool) -> Result<()> {
        let slot = self.slot_mut(id)?;
        if !slot.allocated || slot.ref_count == 0 {
            return Err(VegaError::Cache(format!(
                "attempted to retain unallocated block {id}"
            )));
        }
        let next_ref = slot
            .ref_count
            .checked_add(1)
            .ok_or_else(|| VegaError::Cache(format!("ref_count overflow on {id}")))?;
        let next_pin = if pin {
            slot.pin_count
                .checked_add(1)
                .ok_or_else(|| VegaError::Cache(format!("pin_count overflow on {id}")))?
        } else {
            slot.pin_count
        };
        let newly_pinned = slot.pin_count == 0 && next_pin > 0;
        slot.ref_count = next_ref;
        slot.pin_count = next_pin;
        self.total_refs += 1;
        self.pinned_blocks += u32::from(newly_pinned);
        Ok(())
    }

    /// Decrement reference count (and optionally pin count). Returns `true` if the block was freed.
    ///
    /// Validates pin/ref invariants BEFORE mutating state so an error never leaves a block
    /// allocated with `ref_count == 0`.
    pub fn release(&mut self, id: BlockId, unpin: bool) -> Result<bool> {
        let slot = self.slot_mut(id)?;
        if !slot.allocated || slot.ref_count == 0 {
            return Err(VegaError::Cache(format!(
                "double-free or invalid release on block {id}"
            )));
        }
        let next_pin = if unpin {
            if slot.pin_count == 0 {
                return Err(VegaError::Cache(format!(
                    "pin_count underflow on block {id}"
                )));
            }
            slot.pin_count - 1
        } else {
            slot.pin_count
        };
        let next_ref = slot.ref_count - 1;
        if next_ref == 0 && next_pin != 0 {
            return Err(VegaError::Cache(format!(
                "block {id} cannot release last ref while still pinned (remaining pin_count={next_pin})"
            )));
        }

        let unpinned_now = slot.pin_count > 0 && next_pin == 0;
        slot.pin_count = next_pin;
        slot.ref_count = next_ref;
        if next_ref == 0 {
            slot.allocated = false;
            slot.valid_tokens = 0;
        }
        self.total_refs -= 1;
        self.pinned_blocks -= u32::from(unpinned_now);
        if next_ref == 0 {
            self.allocated_count -= 1;
            self.free_list.push(id);
            return Ok(true);
        }
        Ok(false)
    }

    /// Add an execution/DMA pin without changing `ref_count` (e.g., for an `InFlightTransfer`).
    pub fn pin(&mut self, id: BlockId) -> Result<()> {
        let slot = self.slot_mut(id)?;
        if !slot.allocated {
            return Err(VegaError::Cache(format!("cannot pin free block {id}")));
        }
        let was_unpinned = slot.pin_count == 0;
        slot.pin_count = slot
            .pin_count
            .checked_add(1)
            .ok_or_else(|| VegaError::Cache(format!("pin_count overflow on {id}")))?;
        self.pinned_blocks += u32::from(was_unpinned);
        Ok(())
    }

    /// Remove an execution/DMA pin without changing `ref_count`.
    pub fn unpin(&mut self, id: BlockId) -> Result<()> {
        let slot = self.slot_mut(id)?;
        if !slot.allocated || slot.pin_count == 0 {
            return Err(VegaError::Cache(format!("cannot unpin block {id}")));
        }
        slot.pin_count -= 1;
        let unpinned_now = slot.pin_count == 0;
        self.pinned_blocks -= u32::from(unpinned_now);
        Ok(())
    }

    pub fn set_valid_tokens(&mut self, id: BlockId, valid_tokens: u8) -> Result<()> {
        if u32::from(valid_tokens) > TOKENS_PER_BLOCK {
            return Err(VegaError::InvalidLayout(format!(
                "valid_tokens={valid_tokens} > {TOKENS_PER_BLOCK}"
            )));
        }
        let slot = self.slot_mut(id)?;
        if !slot.allocated {
            return Err(VegaError::Cache(format!(
                "set_valid_tokens on unallocated block {id}"
            )));
        }
        slot.valid_tokens = valid_tokens;
        Ok(())
    }

    pub fn valid_tokens(&self, id: BlockId) -> Result<u8> {
        Ok(self.slot(id)?.valid_tokens)
    }

    pub fn ref_count(&self, id: BlockId) -> Result<u32> {
        Ok(self.slot(id)?.ref_count)
    }

    pub fn pin_count(&self, id: BlockId) -> Result<u32> {
        Ok(self.slot(id)?.pin_count)
    }

    #[inline]
    pub fn is_pinned(&self, id: BlockId) -> bool {
        self.slots
            .get(id.as_usize())
            .map(|s| s.allocated && s.pin_count > 0)
            .unwrap_or(false)
    }

    /// Transactionally prepare a block owned by an active sequence for in-place write/append.
    ///
    /// - If `ref_count == 1`, reuses the block in place (`0` copy).
    /// - If `ref_count > 1`, allocates `dst`, keeps `src` owned & pinned while running `copy_fn(src, dst, valid_tokens)`,
    ///   releases `dst` cleanly on error (leaving `src` untouched!), and transfers ownership to `dst` only on success!
    pub fn cow_fork_if_shared<F>(
        &mut self,
        id: BlockId,
        valid_tokens: u8,
        caller_holds_pin: bool,
        copy_fn: F,
    ) -> Result<CowForkOutcome>
    where
        F: FnOnce(BlockId, BlockId, u8) -> Result<()>,
    {
        if u32::from(valid_tokens) > TOKENS_PER_BLOCK {
            return Err(VegaError::InvalidLayout(format!(
                "cow_fork valid_tokens={valid_tokens} > {TOKENS_PER_BLOCK}"
            )));
        }
        let rc = self.ref_count(id)?;
        if rc == 0 {
            return Err(VegaError::Cache(format!(
                "cow_fork on unallocated block {id}"
            )));
        }
        if rc == 1 {
            return Ok(CowForkOutcome::ReusedInPlace(id));
        }

        let dst = self.alloc(caller_holds_pin)?;
        self.set_valid_tokens(dst, valid_tokens)?;
        if let Err(e) = copy_fn(id, dst, valid_tokens) {
            let _ = self.release(dst, caller_holds_pin);
            return Err(e);
        }
        let freed = self.release(id, caller_holds_pin)?;
        debug_assert!(!freed, "shared block had ref_count > 1");
        self.cow_forks_total += 1;
        Ok(CowForkOutcome::Copied {
            src: id,
            dst,
            valid_tokens,
        })
    }

    /// Expand a sequence's physical `BlockId` list into a flat hardware `PageId` table (`16` pages/block).
    pub fn build_page_table(blocks: &[BlockId]) -> Vec<PageId> {
        let mut pt = Vec::with_capacity(blocks.len() * 16);
        for &blk in blocks {
            pt.extend_from_slice(&blk.pages());
        }
        pt
    }

    /// `O(1)` utilization snapshot (published to `/v1/status` after every engine step).
    pub fn stats(&self) -> PoolStats {
        PoolStats {
            total_blocks: self.capacity(),
            allocated_blocks: self.allocated_count,
            free_blocks: self.free_count(),
            pinned_blocks: self.pinned_blocks,
            total_logical_refs: self.total_refs,
            cow_forks_total: self.cow_forks_total,
        }
    }

    /// Strict accounting audit used by fuzz tests to prove `0` refcount leaks or corruption.
    pub fn audit_invariants(&self) -> Result<()> {
        let mut seen_free = HashSet::with_capacity(self.free_list.len());
        for &id in &self.free_list {
            if !seen_free.insert(id) {
                return Err(VegaError::Cache(format!(
                    "duplicate BlockId {id} in free_list"
                )));
            }
            let s = self.slot(id)?;
            if s.allocated || s.ref_count != 0 || s.pin_count != 0 {
                return Err(VegaError::Cache(format!(
                    "free block {id} has non-zero state: alloc={} ref={} pin={}",
                    s.allocated, s.ref_count, s.pin_count
                )));
            }
        }

        let mut counted_alloc = 0u32;
        for (i, s) in self.slots.iter().enumerate() {
            let id = BlockId::new(i as u32);
            if s.allocated {
                counted_alloc += 1;
                if s.ref_count == 0 {
                    return Err(VegaError::Cache(format!(
                        "allocated block {id} has ref_count == 0"
                    )));
                }
                if seen_free.contains(&id) {
                    return Err(VegaError::Cache(format!(
                        "allocated block {id} is also in free_list"
                    )));
                }
            } else if !seen_free.contains(&id) {
                return Err(VegaError::Cache(format!(
                    "unallocated block {id} is missing from free_list"
                )));
            }
        }

        let mut counted_refs = 0u64;
        let mut counted_pinned = 0u32;
        for s in self.slots.iter().filter(|s| s.allocated) {
            counted_refs += u64::from(s.ref_count);
            counted_pinned += u32::from(s.pin_count > 0);
        }
        if counted_refs != self.total_refs || counted_pinned != self.pinned_blocks {
            return Err(VegaError::Cache(format!(
                "L1 stats counters drifted: refs tracked={} actual={counted_refs}, pinned tracked={} actual={counted_pinned}",
                self.total_refs, self.pinned_blocks
            )));
        }

        if counted_alloc != self.allocated_count {
            return Err(VegaError::Cache(format!(
                "allocated_count mismatch: tracked={} actual={counted_alloc}",
                self.allocated_count
            )));
        }
        if counted_alloc + self.free_count() != self.capacity() {
            return Err(VegaError::Cache(format!(
                "block conservation violated: alloc={counted_alloc} + free={} != cap={}",
                self.free_count(),
                self.capacity()
            )));
        }
        Ok(())
    }

    fn slot(&self, id: BlockId) -> Result<&BlockSlot> {
        self.slots
            .get(id.as_usize())
            .ok_or_else(|| VegaError::Cache(format!("BlockId {id} out of range")))
    }

    fn slot_mut(&mut self, id: BlockId) -> Result<&mut BlockSlot> {
        self.slots
            .get_mut(id.as_usize())
            .ok_or_else(|| VegaError::Cache(format!("BlockId {id} out of range")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cow_fork_only_copies_when_shared_and_conserves_blocks() {
        let mut pool = PagedKvPool::new(8);
        let b0 = pool.alloc(true).unwrap();
        pool.set_valid_tokens(b0, 20).unwrap();

        // Exclusive owner -> reused in place
        assert_eq!(
            pool.cow_fork_if_shared(b0, 20, true, |_, _, _| Ok(())).unwrap(),
            CowForkOutcome::ReusedInPlace(b0)
        );

        // Second owner retains b0 -> now shared
        pool.retain(b0, false).unwrap();
        assert_eq!(pool.ref_count(b0).unwrap(), 2);

        // Failing copy MUST leave b0 intact and free dst cleanly!
        assert!(
            pool.cow_fork_if_shared(b0, 20, true, |_, _, _| {
                Err(VegaError::Cache("injected copy failure".into()))
            })
            .is_err()
        );
        assert_eq!(pool.ref_count(b0).unwrap(), 2);
        assert_eq!(pool.pin_count(b0).unwrap(), 1);
        assert_eq!(pool.free_count(), 7);
        pool.audit_invariants().unwrap();

        let b1 = match pool
            .cow_fork_if_shared(b0, 20, true, |_, _, _| Ok(()))
            .unwrap()
        {
            CowForkOutcome::Copied {
                src,
                dst,
                valid_tokens,
            } => {
                assert_eq!(src, b0);
                assert_ne!(dst, b0);
                assert_eq!(valid_tokens, 20);
                dst
            }
            _ => panic!("expected CoW copy"),
        };

        // Releasing final ref while DMA pin still active must fail WITHOUT mutating ref_count!
        pool.pin(b1).unwrap(); // pin_count = 2
        assert!(pool.release(b1, true).is_err());
        assert_eq!(pool.ref_count(b1).unwrap(), 1);
        assert_eq!(pool.pin_count(b1).unwrap(), 2);
        pool.unpin(b1).unwrap();
        pool.audit_invariants().unwrap();

        assert_eq!(pool.ref_count(b0).unwrap(), 1);
        assert_eq!(pool.pin_count(b0).unwrap(), 0);
        assert_eq!(pool.ref_count(b1).unwrap(), 1);
        assert_eq!(pool.pin_count(b1).unwrap(), 1);

        assert!(pool.release(b0, false).unwrap());
        assert!(pool.release(b1, true).unwrap());
        assert_eq!(pool.free_count(), 8);
        pool.audit_invariants().unwrap();
    }
}
