use std::sync::atomic::{AtomicU64, Ordering};

use vegart_core::{Result, StageId, VegaError};

use crate::mem::PinnedBuf;
use crate::stream::{HipEvent, HipStream, StreamKind};

static NEXT_LINK_ID: AtomicU64 = AtomicU64::new(1);

/// Number of pinned host-bounce ring slots between Stage 0 and Stage 1.
///
/// 4 slots support 2 carrier groups × depth-2 async pipeline overlap without head-of-line stalls.
pub const STAGE_LINK_SLOTS: usize = 4;

/// 4-slot pinned host-RAM bounce ring between `Stage0` (GPU 0) and `Stage1` (GPU 1).
///
/// Strictly implements VegaRT's fixed `PP=2` architecture (`hipDeviceCanAccessPeer = 0` KVM):
/// tiny hidden states (`~160 KB/window`) + Stage 0 DFlash2 taps (`~80 KB/slot`) bounce through
/// 64-byte-aligned pinned host memory with zero TP, zero P2P, and zero RCCL.
///
/// Enforces exclusive slot leases bound to this link's unique `link_id` + monotonic generation
/// counters, synchronizing H2D completion before releasing the bounce slot back for reuse.
#[derive(Debug)]
pub struct StageLink {
    link_id: u64,
    hidden_slots: [PinnedBuf<u8>; STAGE_LINK_SLOTS],
    tap_slots: [PinnedBuf<u8>; STAGE_LINK_SLOTS],
    d2h_events: [HipEvent; STAGE_LINK_SLOTS],
    h2d_events: [HipEvent; STAGE_LINK_SLOTS],
    in_use: [bool; STAGE_LINK_SLOTS],
    generations: [u64; STAGE_LINK_SLOTS],
    next_generation: u64,
    d2h_stream: HipStream,
    h2d_stream: HipStream,
    active_slot: usize,
    total_hidden_bytes_transferred: u64,
    total_tap_bytes_transferred: u64,
    total_transfers: u64,
}

/// Non-copyable linear lease referencing one in-flight bounce payload bound to a specific `StageLink`.
#[derive(Debug, PartialEq, Eq)]
pub struct StageLinkTicket {
    link_id: u64,
    bounce_slot: usize,
    generation: u64,
    hidden_bytes: usize,
    tap_bytes: usize,
}

impl StageLinkTicket {
    #[inline]
    pub const fn link_id(&self) -> u64 {
        self.link_id
    }

    #[inline]
    pub const fn bounce_slot(&self) -> usize {
        self.bounce_slot
    }

    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

struct SlotReleaseGuard<'a> {
    in_use: &'a mut bool,
    h2d_event: &'a HipEvent,
    h2d_stream: &'a HipStream,
}

impl Drop for SlotReleaseGuard<'_> {
    fn drop(&mut self) {
        // Record & sync H2D completion before making this pinned bounce slot available for Stage 0 reuse,
        // even if the consumer closure returned Err or unwound via panic!
        if self.h2d_event.record(self.h2d_stream).is_ok() && self.h2d_event.sync().is_ok() {
            *self.in_use = false;
        }
    }
}

impl StageLink {
    pub fn new(max_hidden_bytes: usize, max_tap_bytes: usize) -> Result<Self> {
        if max_hidden_bytes == 0 {
            return Err(VegaError::InvalidConfig(
                "StageLink max_hidden_bytes must be > 0".into(),
            ));
        }
        let tap_cap = max_tap_bytes.max(64);
        Ok(Self {
            link_id: NEXT_LINK_ID.fetch_add(1, Ordering::Relaxed),
            hidden_slots: [
                PinnedBuf::alloc_zeroed(max_hidden_bytes)?,
                PinnedBuf::alloc_zeroed(max_hidden_bytes)?,
                PinnedBuf::alloc_zeroed(max_hidden_bytes)?,
                PinnedBuf::alloc_zeroed(max_hidden_bytes)?,
            ],
            tap_slots: [
                PinnedBuf::alloc_zeroed(tap_cap)?,
                PinnedBuf::alloc_zeroed(tap_cap)?,
                PinnedBuf::alloc_zeroed(tap_cap)?,
                PinnedBuf::alloc_zeroed(tap_cap)?,
            ],
            d2h_events: [
                HipEvent::new(StageId::Stage0)?,
                HipEvent::new(StageId::Stage0)?,
                HipEvent::new(StageId::Stage0)?,
                HipEvent::new(StageId::Stage0)?,
            ],
            h2d_events: [
                HipEvent::new(StageId::Stage1)?,
                HipEvent::new(StageId::Stage1)?,
                HipEvent::new(StageId::Stage1)?,
                HipEvent::new(StageId::Stage1)?,
            ],
            in_use: [false; STAGE_LINK_SLOTS],
            generations: [0; STAGE_LINK_SLOTS],
            next_generation: 1,
            d2h_stream: HipStream::new(StageId::Stage0, StreamKind::CopyD2H)?,
            h2d_stream: HipStream::new(StageId::Stage1, StreamKind::CopyH2D)?,
            active_slot: 0,
            total_hidden_bytes_transferred: 0,
            total_tap_bytes_transferred: 0,
            total_transfers: 0,
        })
    }

    pub const fn link_id(&self) -> u64 {
        self.link_id
    }

    /// Stage 0 pushes hidden state bytes + optional Stage 0 DFlash2 tap bytes into an available bounce slot.
    pub fn send_stage0_to_host(
        &mut self,
        hidden: &[u8],
        stage0_taps: &[u8],
    ) -> Result<StageLinkTicket> {
        let mut chosen = None;
        for offset in 0..STAGE_LINK_SLOTS {
            let idx = (self.active_slot + offset) % STAGE_LINK_SLOTS;
            if !self.in_use[idx] {
                chosen = Some(idx);
                break;
            }
        }
        let slot = chosen.ok_or_else(|| {
            VegaError::CapacityExhausted(format!(
                "StageLink ring ({STAGE_LINK_SLOTS} slots) is full; consume or release an in-flight ticket first"
            ))
        })?;

        if hidden.len() > self.hidden_slots[slot].len() {
            return Err(VegaError::CapacityExhausted(format!(
                "StageLink hidden payload {} B > capacity {} B",
                hidden.len(),
                self.hidden_slots[slot].len()
            )));
        }
        if stage0_taps.len() > self.tap_slots[slot].len() {
            return Err(VegaError::CapacityExhausted(format!(
                "StageLink tap payload {} B > capacity {} B",
                stage0_taps.len(),
                self.tap_slots[slot].len()
            )));
        }

        self.hidden_slots[slot].as_mut_slice()[..hidden.len()].copy_from_slice(hidden);
        if !stage0_taps.is_empty() {
            self.tap_slots[slot].as_mut_slice()[..stage0_taps.len()].copy_from_slice(stage0_taps);
        }
        self.d2h_events[slot].record(&self.d2h_stream)?;

        let generation = self.next_generation;
        self.next_generation += 1;
        self.in_use[slot] = true;
        self.generations[slot] = generation;
        self.active_slot = (slot + 1) % STAGE_LINK_SLOTS;

        self.total_hidden_bytes_transferred += hidden.len() as u64;
        self.total_tap_bytes_transferred += stage0_taps.len() as u64;
        self.total_transfers += 1;

        Ok(StageLinkTicket {
            link_id: self.link_id,
            bounce_slot: slot,
            generation,
            hidden_bytes: hidden.len(),
            tap_bytes: stage0_taps.len(),
        })
    }

    /// Stage 1 synchronizes on the Stage 0 D2H event, reads the bounced payload via `consumer`,
    /// and guarantees panic-safe H2D fence completion & slot release.
    pub fn consume_host_to_stage1<R>(
        &mut self,
        ticket: StageLinkTicket,
        consumer: impl FnOnce(&[u8], &[u8]) -> Result<R>,
    ) -> Result<R> {
        self.validate_ticket(&ticket)?;
        let slot = ticket.bounce_slot;

        // Synchronize host visibility of Stage 0 D2H event and order Stage 1 H2D stream
        self.d2h_events[slot].sync()?;
        self.h2d_stream.wait_event(&self.d2h_events[slot])?;

        let hidden = &self.hidden_slots[slot].as_slice()[..ticket.hidden_bytes];
        let taps = &self.tap_slots[slot].as_slice()[..ticket.tap_bytes];
        let _guard = SlotReleaseGuard {
            in_use: &mut self.in_use[slot],
            h2d_event: &self.h2d_events[slot],
            h2d_stream: &self.h2d_stream,
        };
        consumer(hidden, taps)
    }

    /// Explicitly release an unconsumed ticket (e.g. when a step is aborted before Stage 1 runs),
    /// waiting for Stage 0 D2H completion so the bounce slot is never stranded.
    pub fn release_aborted_ticket(&mut self, ticket: StageLinkTicket) -> Result<()> {
        self.validate_ticket(&ticket)?;
        let slot = ticket.bounce_slot;
        self.d2h_events[slot].sync()?;
        self.in_use[slot] = false;
        Ok(())
    }

    fn validate_ticket(&self, ticket: &StageLinkTicket) -> Result<()> {
        if ticket.link_id != self.link_id {
            return Err(VegaError::InvalidLayout(format!(
                "foreign StageLinkTicket (ticket link_id={} != link_id={})",
                ticket.link_id, self.link_id
            )));
        }
        let slot = ticket.bounce_slot;
        if slot >= STAGE_LINK_SLOTS
            || !self.in_use[slot]
            || self.generations[slot] != ticket.generation
        {
            return Err(VegaError::InvalidLayout(format!(
                "stale or invalid StageLinkTicket (slot={slot}, gen={})",
                ticket.generation
            )));
        }
        Ok(())
    }

    pub const fn total_transfers(&self) -> u64 {
        self.total_transfers
    }

    pub const fn total_hidden_bytes(&self) -> u64 {
        self.total_hidden_bytes_transferred
    }

    pub const fn total_tap_bytes(&self) -> u64 {
        self.total_tap_bytes_transferred
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_link_4slot_ring_enforces_link_binding_exclusive_leases_and_abort_release() {
        let mut link_a = StageLink::new(1024, 512).unwrap();
        let mut link_b = StageLink::new(1024, 512).unwrap();
        let h0 = vec![0x11u8; 256];
        let t0 = vec![0x22u8; 64];

        let xa0 = link_a.send_stage0_to_host(&h0, &t0).unwrap();
        let xb = link_b.send_stage0_to_host(&h0, &t0).unwrap();

        // Consuming link_b's ticket on link_a MUST fail cleanly!
        assert!(link_a.consume_host_to_stage1(xb, |_, _| Ok(())).is_err());

        // Fill all 4 ring slots on link_a; 5th send MUST fail until one is consumed or aborted!
        let xa1 = link_a.send_stage0_to_host(&h0, &t0).unwrap();
        let xa2 = link_a.send_stage0_to_host(&h0, &t0).unwrap();
        let xa3 = link_a.send_stage0_to_host(&h0, &t0).unwrap();
        assert!(link_a.send_stage0_to_host(&h0, &t0).is_err());

        // Abort xa2 -> frees its slot cleanly!
        link_a.release_aborted_ticket(xa2).unwrap();
        let xa4 = link_a.send_stage0_to_host(&h0, &t0).unwrap();

        for ticket in [xa0, xa1, xa3, xa4] {
            link_a
                .consume_host_to_stage1(ticket, |rh, rt| {
                    assert_eq!(rh, h0.as_slice());
                    assert_eq!(rt, t0.as_slice());
                    Ok(())
                })
                .unwrap();
        }
    }
}
