//! Zero-VRAM idle-slot GDN parking.
//!
//! An idle slot whose live GDN + PLE + QSA-tail + DFlash2 tap state equals one radix checkpoint is
//! parked under that checkpoint's exact identity. A later admission whose usable radix prefix is
//! exactly that checkpoint is assigned the parked slot and skips the `~113 MiB` GDN + tail H2D
//! restore: the slot already holds those bytes, so only the CoW KV page table has to be wired.
//!
//! Two ways a slot gets parked:
//! - [`ParkKind::GenerationTip`]: a finished sequence's own slot, whose generation tip was just
//!   captured from it (exact continuations).
//! - [`ParkKind::MessageBoundary`]: during prefill, the prompt's last message boundary checkpoint
//!   is also copied device-to-device into an idle slot. Chat templates re-render the assistant
//!   turn (thinking stripped), so the next agent turn resumes there, not at the generation tip.
//!
//! Invariants (enforced by `HiCache` and `LpmScheduler`):
//! - An entry exists only while its slot is free and has not been written since the checkpoint
//!   with `checkpoint` was captured from it.
//! - A hit requires the exact `(NodeId, CheckpointId)` pair: a replaced, re-inserted, or evicted
//!   checkpoint never matches, even at the same node.
//! - Reusing the slot for anything else, any backend quiesce or error, and any rollback drop the
//!   entry first.

use std::collections::HashMap;

use vegart_core::{CheckpointId, NodeId, SlotId};

/// How a slot came to hold its parked checkpoint (victim order: tips go before boundaries).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ParkKind {
    /// A finished sequence's own slot at its cached generation tip.
    GenerationTip,
    /// A device-to-device copy of a prompt's last message boundary checkpoint.
    MessageBoundary,
}

/// One parked slot whose live state equals checkpoint `checkpoint` at radix node `node`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ParkedSlot {
    pub slot: SlotId,
    pub node: NodeId,
    pub checkpoint: CheckpointId,
    pub prefix_len: usize,
    pub kind: ParkKind,
    /// Logical park time (larger = more recent) for least-recently-parked victim selection.
    pub parked_at: u64,
}

/// LRU table of parked idle slots keyed by `SlotId`.
#[derive(Clone, Debug, Default)]
pub struct ParkedSlotTable {
    entries: HashMap<SlotId, ParkedSlot>,
    clock: u64,
}

impl ParkedSlotTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Park `slot` at `(node, checkpoint)`, replacing any previous entry for that slot.
    pub fn park(
        &mut self,
        slot: SlotId,
        node: NodeId,
        checkpoint: CheckpointId,
        prefix_len: usize,
        kind: ParkKind,
    ) -> Option<ParkedSlot> {
        self.clock += 1;
        self.entries.insert(
            slot,
            ParkedSlot {
                slot,
                node,
                checkpoint,
                prefix_len,
                kind,
                parked_at: self.clock,
            },
        )
    }

    pub fn get(&self, slot: SlotId) -> Option<&ParkedSlot> {
        self.entries.get(&slot)
    }

    pub fn is_parked(&self, slot: SlotId) -> bool {
        self.entries.contains_key(&slot)
    }

    /// The slot parked at exactly `(node, checkpoint)`, if any.
    pub fn find_exact(&self, node: NodeId, checkpoint: CheckpointId) -> Option<SlotId> {
        self.entries
            .values()
            .filter(|p| p.node == node && p.checkpoint == checkpoint)
            .max_by_key(|p| p.parked_at)
            .map(|p| p.slot)
    }

    /// Whether any slot is parked on a checkpoint at `node` (L2 eviction keeps those longest).
    pub fn holds_node(&self, node: NodeId) -> bool {
        self.entries.values().any(|p| p.node == node)
    }

    /// Remove and return the entry for `slot` (the slot is about to be written or reused).
    pub fn take(&mut self, slot: SlotId) -> Option<ParkedSlot> {
        self.entries.remove(&slot)
    }

    /// Drop every entry; returns how many were dropped.
    pub fn clear(&mut self) -> usize {
        let n = self.entries.len();
        self.entries.clear();
        n
    }

    /// Drop every entry for which `keep` returns `false`; returns how many were dropped.
    pub fn retain(&mut self, mut keep: impl FnMut(&ParkedSlot) -> bool) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, p| keep(p));
        before - self.entries.len()
    }

    /// Index into `free` (a LIFO stack, top = last) of the slot to overwrite: the topmost slot
    /// that is not parked, else the least recently parked generation tip, else the least recently
    /// parked message boundary (chat turns resume at boundaries, so those are worth more).
    pub fn pick_free_slot(&self, free: &[SlotId]) -> Option<usize> {
        self.pick_free_slot_excluding(free, &[])
    }

    /// [`Self::pick_free_slot`] skipping the slots in `exclude`.
    pub fn pick_free_slot_excluding(&self, free: &[SlotId], exclude: &[SlotId]) -> Option<usize> {
        let usable = |s: &SlotId| !exclude.contains(s);
        if let Some(pos) = free
            .iter()
            .rposition(|s| usable(s) && !self.entries.contains_key(s))
        {
            return Some(pos);
        }
        free.iter()
            .enumerate()
            .filter(|(_, s)| usable(s))
            .min_by_key(|(_, s)| {
                self.entries
                    .get(s)
                    .map_or((ParkKind::GenerationTip, 0), |p| (p.kind, p.parked_at))
            })
            .map(|(i, _)| i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(i: u16) -> SlotId {
        SlotId::new(i)
    }

    #[test]
    fn exact_match_requires_node_and_checkpoint_identity() {
        let mut t = ParkedSlotTable::new();
        t.park(s(3), NodeId::new(7), CheckpointId::new(11), 512, ParkKind::GenerationTip);
        assert_eq!(
            t.find_exact(NodeId::new(7), CheckpointId::new(11)),
            Some(s(3))
        );
        assert_eq!(t.find_exact(NodeId::new(7), CheckpointId::new(12)), None);
        assert_eq!(t.find_exact(NodeId::new(8), CheckpointId::new(11)), None);
        assert_eq!(t.take(s(3)).map(|p| p.prefix_len), Some(512));
        assert_eq!(t.find_exact(NodeId::new(7), CheckpointId::new(11)), None);
        assert!(t.is_empty());
    }

    #[test]
    fn free_slot_choice_prefers_unparked_then_least_recently_parked() {
        let mut t = ParkedSlotTable::new();
        let free = vec![s(0), s(1), s(2)];
        assert_eq!(t.pick_free_slot(&free), Some(2));
        t.park(s(2), NodeId::new(1), CheckpointId::new(1), 64, ParkKind::GenerationTip);
        assert_eq!(t.pick_free_slot(&free), Some(1));
        t.park(s(1), NodeId::new(2), CheckpointId::new(2), 64, ParkKind::GenerationTip);
        t.park(s(0), NodeId::new(3), CheckpointId::new(3), 64, ParkKind::GenerationTip);
        // All parked: slot 2 was parked first.
        assert_eq!(t.pick_free_slot(&free), Some(2));
        assert_eq!(t.pick_free_slot(&[]), None);
        assert_eq!(t.retain(|p| p.slot != s(2)), 1);
        assert_eq!(t.len(), 2);
        assert_eq!(t.clear(), 2);
    }

    #[test]
    fn victims_are_tips_before_message_boundaries_and_respect_exclusions() {
        let mut t = ParkedSlotTable::new();
        let free = vec![s(0), s(1), s(2), s(3)];
        t.park(s(0), NodeId::new(1), CheckpointId::new(1), 64, ParkKind::MessageBoundary);
        t.park(s(1), NodeId::new(2), CheckpointId::new(2), 64, ParkKind::GenerationTip);
        t.park(s(2), NodeId::new(3), CheckpointId::new(3), 64, ParkKind::MessageBoundary);
        // Slot 3 is unparked: always first.
        assert_eq!(t.pick_free_slot(&free), Some(3));
        assert_eq!(t.pick_free_slot_excluding(&free, &[s(3)]), Some(1));
        // The (newer) tip goes before the older boundary.
        assert_eq!(t.pick_free_slot_excluding(&free, &[s(3), s(1)]), Some(0));
        assert_eq!(t.pick_free_slot_excluding(&free, &[s(0), s(1), s(3)]), Some(2));
        assert_eq!(t.pick_free_slot_excluding(&free, &free), None);
    }
}
