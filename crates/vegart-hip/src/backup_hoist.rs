//! M9 hoisted Stage 0 pre-step backup bookkeeping (pure safe Rust, shared by the HIP and mock backends).
//!
//! A speculative verify step saves a pre-step backup of the slot's Stage 0 recurrent state (GDN + conv,
//! PLE history, QSA indexer tails / dead masks and the `idx_pooled` rows of the page holding `start_pos`)
//! right before its Stage 0 forward. `SoloPw2` can issue that copy early, at the end of the previous step,
//! so GPU 0 runs it while GPU 1 runs the DFlash2 context update and draft. The early copy is only valid if
//! nothing touched the slot's Stage 0 state, its backup buffer, or that page in between. The tracker
//! enforces this:
//!
//! - [`Stage0BackupHoist::record`] remembers the key `(slot, start_pos, hw_page)` of the copy just queued.
//! - Every backend entry point that can mutate Stage 0 state, KV pages, or the backup buffers calls
//!   [`Stage0BackupHoist::invalidate`] first (forwards, rollbacks, restores, resets, prefill lanes,
//!   KV H2D / CoW copies, quiesce, errors).
//! - The next Stage 0 submit calls [`Stage0BackupHoist::take_matching`]: the copy is reused only for the
//!   exact same key; any other outcome (other slot, position, page, or an invalidation) re-saves.
//!
//! The record is consumed or invalidated by every submit, so a stale copy can never be reused later.

use vegart_core::{PageId, SlotId};

/// Identity of a queued Stage 0 pre-step backup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HoistedBackupKey {
    pub slot: SlotId,
    /// First token position of the step the backup protects.
    pub start_pos: usize,
    /// Hardware page (`page_table[start_pos / 4]`) whose `idx_pooled` rows the backup holds.
    pub hw_page: u32,
}

/// Hoisted Stage 0 backup state plus counters for `/v1/status`.
#[derive(Clone, Debug, Default)]
pub struct Stage0BackupHoist {
    ready: Option<HoistedBackupKey>,
    /// Backups queued early (`prestage_stage0_backup`).
    pub issued: u64,
    /// Submits that reused a queued backup (saved one 59 MB copy on the critical path).
    pub hits: u64,
    /// Submits that found a queued backup with a different key (re-saved).
    pub key_misses: u64,
    /// Queued backups dropped because Stage 0 state may have changed.
    pub invalidations: u64,
}

impl Stage0BackupHoist {
    /// Remember a backup that was just queued for `key` (replaces any older record).
    pub fn record(&mut self, key: HoistedBackupKey) {
        if self.ready.replace(key).is_some() {
            self.invalidations += 1;
        }
        self.issued += 1;
    }

    /// Drop any queued backup (Stage 0 state, KV pages or backup buffers may change).
    pub fn invalidate(&mut self) {
        if self.ready.take().is_some() {
            self.invalidations += 1;
        }
    }

    /// Consume the queued backup. Returns `true` only if it was queued for exactly `key`.
    pub fn take_matching(&mut self, key: HoistedBackupKey) -> bool {
        match self.ready.take() {
            Some(k) if k == key => {
                self.hits += 1;
                true
            }
            Some(_) => {
                self.key_misses += 1;
                false
            }
            None => false,
        }
    }

    /// The currently queued backup, if any.
    pub fn pending(&self) -> Option<HoistedBackupKey> {
        self.ready
    }
}

/// Hardware page whose `idx_pooled` rows a Stage 0 pre-step backup at `start_pos` saves
/// (`page_table[start_pos / 4]`, the same lookup `submit_decode_stage0` performs).
pub fn backup_hw_page(start_pos: usize, page_table: &[PageId]) -> Option<u32> {
    page_table.get(start_pos / 4).map(|p| p.as_u32())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(slot: u16, start_pos: usize, hw_page: u32) -> HoistedBackupKey {
        HoistedBackupKey {
            slot: SlotId(slot),
            start_pos,
            hw_page,
        }
    }

    #[test]
    fn exact_key_is_reused_once() {
        let mut h = Stage0BackupHoist::default();
        h.record(key(0, 100, 7));
        assert!(h.take_matching(key(0, 100, 7)));
        assert!(
            !h.take_matching(key(0, 100, 7)),
            "a hoisted backup is consumed by its submit"
        );
        assert_eq!(
            (h.issued, h.hits, h.key_misses, h.invalidations),
            (1, 1, 0, 0)
        );
    }

    #[test]
    fn any_key_difference_forces_a_resave() {
        for other in [key(1, 100, 7), key(0, 101, 7), key(0, 100, 8)] {
            let mut h = Stage0BackupHoist::default();
            h.record(key(0, 100, 7));
            assert!(!h.take_matching(other));
            assert!(h.pending().is_none());
            assert_eq!(h.key_misses, 1);
        }
    }

    #[test]
    fn invalidation_drops_the_backup() {
        let mut h = Stage0BackupHoist::default();
        h.record(key(2, 64, 3));
        h.invalidate();
        assert!(!h.take_matching(key(2, 64, 3)));
        assert_eq!((h.hits, h.invalidations), (0, 1));
        h.invalidate();
        assert_eq!(h.invalidations, 1, "invalidating nothing is not counted");
    }

    #[test]
    fn re_record_replaces_the_older_backup() {
        let mut h = Stage0BackupHoist::default();
        h.record(key(0, 10, 2));
        h.record(key(0, 14, 3));
        assert!(!h.take_matching(key(0, 10, 2)));
        assert_eq!(h.invalidations, 1);
        assert_eq!(h.key_misses, 1);
    }

    #[test]
    fn hw_page_lookup_matches_submit() {
        let pt = [PageId(10), PageId(11), PageId(12)];
        assert_eq!(backup_hw_page(0, &pt), Some(10));
        assert_eq!(backup_hw_page(7, &pt), Some(11));
        assert_eq!(backup_hw_page(11, &pt), Some(12));
        assert_eq!(backup_hw_page(12, &pt), None);
    }
}
