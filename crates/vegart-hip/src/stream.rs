#[cfg(not(feature = "hip"))]
use std::sync::Arc;
#[cfg(not(feature = "hip"))]
use std::sync::atomic::{AtomicBool, Ordering};

use vegart_core::{Result, StageId};

/// Role of a HIP stream within a pipeline stage.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StreamKind {
    Compute,
    CopyD2H,
    CopyH2D,
}

/// Safe RAII wrapper around a HIP stream (or mock stream under default builds).
#[derive(Debug)]
pub struct HipStream {
    stage: StageId,
    kind: StreamKind,
    #[cfg(feature = "hip")]
    raw: crate::ffi::VegaStreamHandle,
}

// SAFETY: Stream handles are synchronized explicitly via events and Rust `&mut`/channel discipline.
unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    #[cfg(feature = "hip")]
    pub(crate) fn vision(cus: u32) -> Result<Self> {
        let stage = StageId::Stage0;
        if cus == 0 { return Self::new(stage, StreamKind::Compute); }
        let mut raw = std::ptr::null_mut();
        // SAFETY: the C wrapper checks capacity and reads the mask back
        // before transferring the single owned stream to this wrapper.
        let rc = unsafe { crate::ffi::vegart_nemo_masked_stream(stage.device_ordinal(), cus, &mut raw) };
        crate::ffi::check_status("nemo_masked_stream", rc)?;
        Ok(Self { stage, kind: StreamKind::Compute, raw })
    }

    pub fn new(stage: StageId, kind: StreamKind) -> Result<Self> {
        #[cfg(feature = "hip")]
        {
            let mut raw = std::ptr::null_mut();
            let rc = unsafe { crate::ffi::vegart_stream_create(stage.device_ordinal(), 0, &mut raw) };
            crate::ffi::check_status("vegart_stream_create", rc)?;
            Ok(Self { stage, kind, raw })
        }
        #[cfg(not(feature = "hip"))]
        {
            Ok(Self { stage, kind })
        }
    }

    #[inline]
    pub const fn stage(&self) -> StageId {
        self.stage
    }

    #[inline]
    pub const fn kind(&self) -> StreamKind {
        self.kind
    }

    pub fn sync(&self) -> Result<()> {
        #[cfg(feature = "hip")]
        {
            let rc = unsafe { crate::ffi::vegart_stream_sync(self.raw) };
            crate::ffi::check_status("vegart_stream_sync", rc)
        }
        #[cfg(not(feature = "hip"))]
        {
            Ok(())
        }
    }

    pub fn wait_event(&self, event: &HipEvent) -> Result<()> {
        #[cfg(feature = "hip")]
        {
            let rc = unsafe { crate::ffi::vegart_stream_wait_event(self.raw, event.raw) };
            crate::ffi::check_status("vegart_stream_wait_event", rc)
        }
        #[cfg(not(feature = "hip"))]
        {
            event.sync()
        }
    }

    #[cfg(feature = "hip")]
    pub fn raw(&self) -> crate::ffi::VegaStreamHandle {
        self.raw
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        #[cfg(feature = "hip")]
        {
            let _ = unsafe { crate::ffi::vegart_stream_destroy(self.raw) };
        }
    }
}

/// Safe RAII wrapper around a HIP event (or deterministic atomic completion event in mock mode).
#[derive(Debug)]
pub struct HipEvent {
    stage: StageId,
    #[cfg(feature = "hip")]
    raw: crate::ffi::VegaEventHandle,
    #[cfg(not(feature = "hip"))]
    completed: Arc<AtomicBool>,
}

// SAFETY: Event handles support safe query/sync across threads.
unsafe impl Send for HipEvent {}
unsafe impl Sync for HipEvent {}

impl HipEvent {
    pub fn new(stage: StageId) -> Result<Self> {
        #[cfg(feature = "hip")]
        {
            let mut raw = std::ptr::null_mut();
            let rc = unsafe { crate::ffi::vegart_event_create(stage.device_ordinal(), &mut raw) };
            crate::ffi::check_status("vegart_event_create", rc)?;
            Ok(Self { stage, raw })
        }
        #[cfg(not(feature = "hip"))]
        {
            Ok(Self {
                stage,
                completed: Arc::new(AtomicBool::new(false)),
            })
        }
    }

    /// Create a timing-enabled event for GPU stage telemetry. Plain [`HipEvent::new`] events are
    /// created with timing disabled (cheaper cross-stream waits) and cannot report elapsed time.
    pub fn new_timed(stage: StageId) -> Result<Self> {
        #[cfg(feature = "hip")]
        {
            let mut raw = std::ptr::null_mut();
            let rc =
                unsafe { crate::ffi::vegart_event_create_timed(stage.device_ordinal(), &mut raw) };
            crate::ffi::check_status("vegart_event_create_timed", rc)?;
            Ok(Self { stage, raw })
        }
        #[cfg(not(feature = "hip"))]
        {
            Self::new(stage)
        }
    }

    /// GPU milliseconds from `start` to `self`, both timing events recorded on the same device.
    ///
    /// Never blocks: returns `None` while either event is still pending, if either event was
    /// created without timing, or on any runtime error (mock builds always return `None`).
    pub fn elapsed_ms_since(&self, start: &HipEvent) -> Option<f32> {
        #[cfg(feature = "hip")]
        {
            let mut ms = 0.0f32;
            // SAFETY: Both handles are live events owned by `self` / `start`.
            let rc = unsafe { crate::ffi::vegart_event_elapsed_ms(start.raw, self.raw, &mut ms) };
            (rc == crate::ffi::VEGA_OK && ms.is_finite() && ms >= 0.0).then_some(ms)
        }
        #[cfg(not(feature = "hip"))]
        {
            let _ = start;
            None
        }
    }

    #[inline]
    pub const fn stage(&self) -> StageId {
        self.stage
    }

    pub fn record(&self, stream: &HipStream) -> Result<()> {
        #[cfg(feature = "hip")]
        {
            let rc = unsafe { crate::ffi::vegart_event_record(self.raw, stream.raw()) };
            crate::ffi::check_status("vegart_event_record", rc)
        }
        #[cfg(not(feature = "hip"))]
        {
            let _ = stream;
            self.completed.store(true, Ordering::Release);
            Ok(())
        }
    }

    /// Create a mock event whose completion can be controlled externally (mock tests only).
    #[cfg(not(feature = "hip"))]
    pub fn new_manual(stage: StageId) -> (Self, Arc<AtomicBool>) {
        let flag = Arc::new(AtomicBool::new(false));
        (
            Self {
                stage,
                completed: Arc::clone(&flag),
            },
            flag,
        )
    }

    pub fn is_complete(&self) -> Result<bool> {
        #[cfg(feature = "hip")]
        {
            let mut done = 0i32;
            let rc = unsafe { crate::ffi::vegart_event_query(self.raw, &mut done) };
            crate::ffi::check_status("vegart_event_query", rc)?;
            Ok(done != 0)
        }
        #[cfg(not(feature = "hip"))]
        {
            Ok(self.completed.load(Ordering::Acquire))
        }
    }

    pub fn sync(&self) -> Result<()> {
        #[cfg(feature = "hip")]
        {
            let rc = unsafe { crate::ffi::vegart_event_sync(self.raw) };
            crate::ffi::check_status("vegart_event_sync", rc)
        }
        #[cfg(not(feature = "hip"))]
        {
            self.completed.store(true, Ordering::Release);
            Ok(())
        }
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        #[cfg(feature = "hip")]
        {
            let _ = unsafe { crate::ffi::vegart_event_destroy(self.raw) };
        }
    }
}

/// RAII guard token preventing eviction or reuse of a DMA buffer until its recorded HIP event completes.
///
/// Soundness invariants:
/// - Construction via [`InFlightTransfer::submit_on_stream`] creates the HIP event **before**
///   invoking the DMA submission closure, then immediately records the event on `stream` under
///   ownership of `resource`. If event recording or stream sync fails after submission, `resource`
///   is intentionally leaked (`std::mem::forget`) rather than freed while a GPU DMA engine may
///   still access it.
/// - If dropped early and `event.sync()` fails, `Drop` likewise leaks `resource`.
#[derive(Debug)]
pub struct InFlightTransfer<T> {
    resource: Option<T>,
    event: HipEvent,
    synced: bool,
}

impl<T> InFlightTransfer<T> {
    /// Pre-allocate the completion fence, run `submit_dma(&resource, stream)`, and atomically
    /// record the fence on `stream`, taking ownership of `resource` until the fence completes.
    pub fn submit_on_stream<F>(resource: T, stream: &HipStream, submit_dma: F) -> Result<Self>
    where
        F: FnOnce(&T, &HipStream) -> Result<()>,
    {
        // Pre-allocate the fence BEFORE submitting any DMA work so allocation failure cannot
        // drop a buffer that a GPU copy engine has already been handed!
        let event = HipEvent::new(stream.stage())?;
        if let Err(e) = submit_dma(&resource, stream) {
            // Conservatively synchronize stream in case partial DMA was enqueued before returning Err
            if stream.sync().is_err() {
                std::mem::forget(resource);
            }
            return Err(e);
        }
        if let Err(e) = event.record(stream) {
            if stream.sync().is_err() {
                std::mem::forget(resource);
            }
            return Err(e);
        }
        Ok(Self {
            resource: Some(resource),
            event,
            synced: false,
        })
    }

    #[cfg(all(test, not(feature = "hip")))]
    pub(crate) fn from_manual_event(resource: T, event: HipEvent) -> Self {
        Self {
            resource: Some(resource),
            event,
            synced: false,
        }
    }

    pub fn is_complete(&self) -> Result<bool> {
        if self.synced {
            return Ok(true);
        }
        self.event.is_complete()
    }

    /// Block until the recorded HIP event completes, then yield ownership of the guarded resource.
    pub fn wait(mut self) -> Result<T> {
        if !self.synced {
            self.event.sync()?;
            self.synced = true;
        }
        Ok(self.resource.take().expect("resource present until wait"))
    }

    /// Non-blocking poll: returns `Ok(Ok(resource))` if complete, or `Ok(Err(self))` if still in flight.
    pub fn try_complete(mut self) -> Result<std::result::Result<T, Self>> {
        if self.is_complete()? {
            self.synced = true;
            Ok(Ok(self.resource.take().expect("resource present")))
        } else {
            Ok(Err(self))
        }
    }
}

impl<T> Drop for InFlightTransfer<T> {
    fn drop(&mut self) {
        if !self.synced {
            match self.event.sync() {
                Ok(()) => {
                    self.synced = true;
                }
                Err(err) => {
                    tracing::error!(
                        error = %err,
                        "InFlightTransfer drop sync failed; leaking guarded DMA resource to prevent use-after-free"
                    );
                    if let Some(res) = self.resource.take() {
                        std::mem::forget(res);
                    }
                    self.synced = true;
                }
            }
        }
    }
}

#[cfg(all(test, not(feature = "hip")))]
mod tests {
    use super::*;

    #[test]
    fn in_flight_transfer_blocks_until_event_completes() {
        let (ev, flag) = HipEvent::new_manual(StageId::Stage0);
        let guard = InFlightTransfer::from_manual_event(42u32, ev);
        assert!(!guard.is_complete().unwrap());
        let guard = match guard.try_complete().unwrap() {
            Ok(_) => panic!("should still be in flight"),
            Err(g) => g,
        };
        flag.store(true, Ordering::Release);
        assert!(guard.is_complete().unwrap());
        let val = guard.wait().unwrap();
        assert_eq!(val, 42);
    }

    #[test]
    fn in_flight_transfer_submit_on_stream_completes() {
        let stream = HipStream::new(StageId::Stage0, StreamKind::CopyD2H).unwrap();
        let guard = InFlightTransfer::submit_on_stream(99u64, &stream, |res, _| {
            assert_eq!(*res, 99);
            Ok(())
        })
        .unwrap();
        assert_eq!(guard.wait().unwrap(), 99);
    }

    #[test]
    fn mock_timed_events_never_report_elapsed_time() {
        let start = HipEvent::new_timed(StageId::Stage1).unwrap();
        let end = HipEvent::new_timed(StageId::Stage1).unwrap();
        assert_eq!(end.elapsed_ms_since(&start), None);
    }
}
