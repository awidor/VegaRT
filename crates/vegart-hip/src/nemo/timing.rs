//! Optional per-device HIP event timings. Read back only completed pairs.
//! Categories are separate timelines and must never be added as wall time.
use super::device::select;
use crate::{HipEvent, HipStream, NanoTimings};
use std::collections::VecDeque;
use std::time::Instant;
use vegart_core::Result;

#[derive(Debug, Copy, Clone)]
pub(super) enum Kind {
    Prefill,
    Decode,
    Draft,
    Vision,
    Download,
    Upload,
}

#[derive(Debug)]
struct Span {
    start: HipEvent,
    end: HipEvent,
    kind: Kind,
    bytes: u64,
}

#[derive(Debug, Default)]
pub(super) struct Timer {
    enabled: bool,
    queue: VecDeque<Span>,
    spare: Vec<Span>,
    totals: NanoTimings,
}

impl Timer {
    pub(super) fn new(enabled: bool) -> Self {
        Self { enabled, ..Self::default() }
    }

    pub(super) fn enabled(&self) -> bool { self.enabled }

    pub(super) fn measure<T>(
        &mut self, stream: &HipStream, kind: Kind, bytes: usize,
        submit: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if !self.enabled {
            return submit();
        }
        let stage = stream.stage();
        select(stage)?;
        self.collect();
        if self.queue.len() >= 128 {
            self.totals.skipped += 1;
            return submit();
        }
        let mut span = match self.spare.pop() {
            Some(s) => s,
            None => Span {
                start: HipEvent::new_timed(stage)?,
                end: HipEvent::new_timed(stage)?,
                kind, bytes: 0,
            },
        };
        span.kind = kind;
        span.bytes = bytes as u64;
        span.start.record(stream)?;
        let value = submit()?;
        span.end.record(stream)?;
        self.queue.push_back(span);
        Ok(value)
    }

    pub(super) fn measure_blocking<T>(
        &mut self, stream: &HipStream, kind: Kind, bytes: usize,
        copy: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if !self.enabled { return copy(); }
        let start = Instant::now();
        let result = self.measure(stream, kind, bytes, copy);
        self.totals.host_wait_us += start.elapsed().as_micros() as u64;
        result
    }

    pub(super) fn wait<T>(&mut self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if !self.enabled { return f(); }
        let start = Instant::now();
        let value = f();
        self.totals.host_wait_us += start.elapsed().as_micros() as u64;
        value
    }

    fn collect(&mut self) {
        while let Some(s) = self.queue.front() {
            if !matches!(s.end.is_complete(), Ok(true)) { break; }
            let s = self.queue.pop_front().unwrap();
            let totals = &mut self.totals;
            if let Some(ms) = s.end.elapsed_ms_since(&s.start) {
                let bucket = match s.kind {
                    Kind::Prefill => &mut totals.prefill,
                    Kind::Decode => &mut totals.decode,
                    Kind::Draft => &mut totals.draft,
                    Kind::Vision => &mut totals.vision,
                    Kind::Download => &mut totals.link_d2h,
                    Kind::Upload => &mut totals.link_h2d,
                };
                bucket.count += 1;
                bucket.sum_ms += f64::from(ms);
                totals.link_bytes += s.bytes;
            } else {
                totals.skipped += 1;
            }
            self.spare.push(s);
        }
    }

    pub(super) fn snapshot(&mut self) -> NanoTimings {
        if let Some(span) = self.queue.front() {
            if select(span.start.stage()).is_ok() { self.collect(); }
        }
        let mut out = self.totals;
        out.pending = self.queue.len();
        out
    }
}
