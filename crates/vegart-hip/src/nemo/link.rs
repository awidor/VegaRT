//! Two pinned handoff slots. Cross-device visibility is established by
//! a host wait on the D2H completion event, never through peer mappings.
use super::device::{Stage, select};
use super::timing::Kind;
use super::{BATCH, Batch, H};
use crate::{HipEvent, HipStream, PinnedBuf, StreamKind, ffi};
use vegart_core::{Result, StageId, VegaError};

#[derive(Debug)]
struct Slot {
    host: PinnedBuf<u8>,
    source: HipEvent,
    downloaded: HipEvent,
    uploaded: HipEvent,
    reader: HipEvent,
    busy: bool,
}

impl Slot {
    fn new() -> Result<Self> {
        Ok(Self {
            host: PinnedBuf::alloc_zeroed(BATCH * H * 16)?,
            source: HipEvent::new(StageId::Stage0)?,
            downloaded: HipEvent::new(StageId::Stage0)?,
            uploaded: HipEvent::new(StageId::Stage1)?,
            reader: HipEvent::new(StageId::Stage1)?,
            busy: false,
        })
    }
}

#[derive(Debug)]
pub(super) struct Link {
    down: HipStream,
    up: HipStream,
    slots: [Slot; 2],
    next: usize,
}

impl Link {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            down: HipStream::new(StageId::Stage0, StreamKind::CopyD2H)?,
            up: HipStream::new(StageId::Stage1, StreamKind::CopyH2D)?,
            slots: [Slot::new()?, Slot::new()?],
            next: 0,
        })
    }

    fn drain(&mut self) {
        for stream in [&self.down, &self.up] {
            let _ = select(stream.stage());
            let _ = stream.sync();
        }
    }

    pub(super) fn transfer(&mut self, a: &mut Stage, z: &mut Stage, b: &Batch) -> Result<()> {
        let result = self.submit(a, z, b);
        if result.is_err() { self.drain(); }
        result
    }

    fn submit(&mut self, a: &mut Stage, z: &mut Stage, b: &Batch) -> Result<()> {
        let slot = &mut self.slots[self.next];
        self.next ^= 1;
        let bytes = b.rows * H * 16;
        if bytes == 0 || bytes > slot.host.len() || bytes > a.link.len() || bytes > z.link.len() {
            return Err(VegaError::InvalidLayout("invalid Nano link span".into()));
        }
        // Never overwrite pinned memory still being read on the other GPU.
        if slot.busy {
            select(StageId::Stage1)?;
            z.timer.wait(|| slot.uploaded.sync())?;
            slot.busy = false;
        }
        select(StageId::Stage0)?;
        slot.source.record(&a.stream)?;
        self.down.wait_event(&slot.source)?;
        a.timer.measure(&self.down, Kind::Download, bytes, || {
            // SAFETY: the link owns both stream and slot. The next S0
            // write is fenced below. Errors drain both copy streams.
            ffi::check_status("link_d2h", unsafe {
                ffi::vegart_memcpy_async(slot.host.as_mut_ptr().cast(), a.link.as_device_ptr().cast(),
                    bytes, ffi::VEGA_MEMCPY_D2H, self.down.raw())
            })
        })?;
        slot.downloaded.record(&self.down)?;
        a.stream.wait_event(&slot.downloaded)?;
        z.upload(b)?;
        select(StageId::Stage0)?;
        a.timer.wait(|| slot.downloaded.sync())?;
        select(StageId::Stage1)?;
        // A synchronous metadata upload has already drained S1. With the
        // metadata ring S1 may still read the previous handoff, so the copy
        // stream must wait for that pass before replacing the buffer.
        if z.ring.is_some() {
            slot.reader.record(&z.stream)?;
            self.up.wait_event(&slot.reader)?;
        }
        z.timer.measure(&self.up, Kind::Upload, bytes, || {
            // SAFETY: H2D completes before S1 starts reading, and slot
            // reuse, cleanup and destruction all fence the source.
            ffi::check_status("link_h2d", unsafe {
                ffi::vegart_memcpy_async(z.link.as_mut_device_ptr().cast(), slot.host.as_ptr().cast(),
                    bytes, ffi::VEGA_MEMCPY_H2D, self.up.raw())
            })
        })?;
        slot.uploaded.record(&self.up)?;
        slot.busy = true;
        z.stream.wait_event(&slot.uploaded)
    }
}

impl Drop for Link {
    fn drop(&mut self) { self.drain(); }
}
