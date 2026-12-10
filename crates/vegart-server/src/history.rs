//! Rolling in-memory record of engine activity behind `GET /v1/status/history`, so the monitor UI
//! keeps its charts across page reloads. History lives only as long as the server process.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::time::MissedTickBehavior;
use vegart_runtime::executor::{LATENCY_HISTOGRAM_BOUNDS_SECS, LatencyHistogram};
use vegart_runtime::{EngineHandle, EngineStatus};

/// Recorder sampling period; every stored point covers one interval.
pub const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);
/// Points kept: one hour at `SAMPLE_INTERVAL`.
pub const MAX_POINTS: usize = 3600;
/// Latency buckets per point: one per bound in `LATENCY_HISTOGRAM_BOUNDS_SECS`, then overflow.
const HIST_LEN: usize = LATENCY_HISTOGRAM_BOUNDS_SECS.len() + 1;

/// Engine activity over one interval: counter increases plus gauge readings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct HistoryPoint {
    /// Interval end, unix milliseconds.
    pub t: u64,
    /// Interval length in milliseconds.
    pub ms: u64,
    pub tokens: u64,
    /// Prompt tokens prefilled by pure-prefill and mixed-batch sweeps.
    pub prefill: u64,
    /// Milliseconds of the interval during which a request was decoding / prefilling. Token counts
    /// divided by these are speeds that idle time does not dilute.
    pub decode_ms: u64,
    pub prefill_ms: u64,
    /// Summed time between tokens: decoding time added up over the requests decoding at once.
    pub itl_ms: u64,
    pub requests: u64,
    /// Prompt cache lookups found in L1 VRAM / L2 RAM / L3 NVMe, and missed.
    pub l1: u64,
    pub l2: u64,
    pub l3: u64,
    pub miss: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Decoding requests: time-weighted mean and peak.
    pub active: f64,
    pub active_max: usize,
    /// Requests waiting for a slot: time-weighted mean and peak.
    pub waiting: f64,
    pub waiting_max: usize,
    /// Engine draft-acceptance EMA at the interval end.
    pub spec_ema: f64,
    /// Time-to-first-token / inter-token latency observations per bucket (not cumulative).
    pub ttft: [u64; HIST_LEN],
    pub itl: [u64; HIST_LEN],
}

impl HistoryPoint {
    /// Fold the next consecutive point into `self`.
    fn absorb(&mut self, next: &Self) {
        let ms = self.ms + next.ms;
        let (wa, wb, w) = (self.ms as f64, next.ms as f64, ms.max(1) as f64);
        let mean = |a: f64, b: f64| (a * wa + b * wb) / w;
        self.active = mean(self.active, next.active);
        self.waiting = mean(self.waiting, next.waiting);
        self.t = next.t;
        self.ms = ms;
        self.tokens += next.tokens;
        self.prefill += next.prefill;
        self.decode_ms += next.decode_ms;
        self.prefill_ms += next.prefill_ms;
        self.itl_ms += next.itl_ms;
        self.requests += next.requests;
        self.l1 += next.l1;
        self.l2 += next.l2;
        self.l3 += next.l3;
        self.miss += next.miss;
        self.drafted += next.drafted;
        self.accepted += next.accepted;
        self.active_max = self.active_max.max(next.active_max);
        self.waiting_max = self.waiting_max.max(next.waiting_max);
        self.spec_ema = next.spec_ema;
        for (a, b) in self.ttft.iter_mut().zip(next.ttft) {
            *a += b;
        }
        for (a, b) in self.itl.iter_mut().zip(next.itl) {
            *a += b;
        }
    }
}

/// Time span requested from `GET /v1/status/history`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub enum HistoryRange {
    #[default]
    #[serde(rename = "5m")]
    Minutes5,
    #[serde(rename = "15m")]
    Minutes15,
    #[serde(rename = "1h")]
    Hour1,
}

impl HistoryRange {
    /// Sample intervals merged into each returned point (keeps a chart at <= 600 points).
    const fn step(self) -> u64 {
        match self {
            Self::Minutes5 => 1,
            Self::Minutes15 => 2,
            Self::Hour1 => 6,
        }
    }

    const fn span_ms(self) -> u64 {
        match self {
            Self::Minutes5 => 5 * 60_000,
            Self::Minutes15 => 15 * 60_000,
            Self::Hour1 => 60 * 60_000,
        }
    }
}

/// `GET /v1/status/history` payload.
#[derive(Clone, Debug, Serialize)]
pub struct HistoryResponse {
    /// Width of each returned point in milliseconds.
    pub step_ms: u64,
    /// Upper bounds (seconds) of the `ttft` / `itl` buckets; the extra last bucket counts slower ones.
    pub bounds: &'static [f64],
    /// Oldest first.
    pub points: Vec<HistoryPoint>,
}

#[derive(Debug)]
struct Ring {
    points: VecDeque<HistoryPoint>,
    /// Points ever pushed; the oldest kept point has sequence number `recorded - points.len()`.
    recorded: u64,
}

/// Last hour of engine activity at one-second resolution, recorded whether or not anyone watches.
#[derive(Debug)]
pub struct MetricsHistory {
    ring: Mutex<Ring>,
}

impl MetricsHistory {
    fn new() -> Self {
        Self {
            ring: Mutex::new(Ring {
                points: VecDeque::with_capacity(MAX_POINTS),
                recorded: 0,
            }),
        }
    }

    /// Start recording `engine` on the current tokio runtime. Recording stops once the engine
    /// stops or the returned history is dropped.
    pub fn spawn(engine: EngineHandle) -> Arc<Self> {
        let history = Arc::new(Self::new());
        tokio::spawn(record(Arc::downgrade(&history), engine));
        history
    }

    fn lock(&self) -> MutexGuard<'_, Ring> {
        self.ring.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn push(&self, point: HistoryPoint) {
        let mut ring = self.lock();
        if ring.points.len() == MAX_POINTS {
            ring.points.pop_front();
        }
        ring.points.push_back(point);
        ring.recorded += 1;
    }

    /// Points covering `range` that end after `since` (unix ms). Merged points are aligned to fixed
    /// sequence groups and only returned once complete, so polling with `since` set to the newest
    /// point already held never returns an overlapping or later-revised point.
    pub fn query(&self, range: HistoryRange, since: Option<u64>) -> HistoryResponse {
        let step = range.step();
        let ring = self.lock();
        let mut points = Vec::new();
        if let Some(newest) = ring.points.back() {
            let cutoff = newest
                .t
                .saturating_sub(range.span_ms())
                .max(since.unwrap_or(0));
            let first_seq = ring.recorded - ring.points.len() as u64;
            // Start at the beginning of the group holding the first point past the cutoff.
            let first = ring.points.partition_point(|p| p.t <= cutoff);
            let start = first.saturating_sub(((first_seq + first as u64) % step) as usize);
            let mut group: Option<HistoryPoint> = None;
            for (seq, p) in (first_seq + start as u64..).zip(ring.points.range(start..)) {
                if seq % step == 0 {
                    group = Some(*p);
                } else if let Some(g) = &mut group {
                    g.absorb(p);
                }
                if seq % step == step - 1 {
                    // A group whose start was already trimmed never began, so it is skipped.
                    if let Some(g) = group.take().filter(|g| g.t > cutoff) {
                        points.push(g);
                    }
                }
            }
        }
        HistoryResponse {
            step_ms: step * SAMPLE_INTERVAL.as_millis() as u64,
            bounds: &LATENCY_HISTOGRAM_BOUNDS_SECS,
            points,
        }
    }
}

async fn record(history: Weak<MetricsHistory>, engine: EngineHandle) {
    let mut ticks = tokio::time::interval(SAMPLE_INTERVAL);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    ticks.tick().await;
    let Ok(st) = engine.status().await else {
        return;
    };
    let unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let mut sampler = Sampler::new(Instant::now(), unix_ms, &st);
    loop {
        ticks.tick().await;
        let Some(history) = history.upgrade() else {
            return;
        };
        let Ok(st) = engine.status().await else {
            return;
        };
        history.push(sampler.sample(Instant::now(), &st));
    }
}

/// Cumulative engine counters tracked between samples.
#[derive(Clone, Copy, Debug)]
struct Counters {
    tokens: u64,
    prefill: u64,
    decode_secs: f64,
    prefill_secs: f64,
    itl_secs: f64,
    requests: u64,
    l1: u64,
    l2: u64,
    l3: u64,
    miss: u64,
    drafted: u64,
    accepted: u64,
    ttft: [u64; HIST_LEN],
    itl: [u64; HIST_LEN],
}

impl Counters {
    fn of(st: &EngineStatus) -> Self {
        Self {
            tokens: st.total_tokens_generated,
            prefill: st.backend.prefill_tokens_total + st.backend.mixed_prefill_tokens,
            decode_secs: st.decode_busy_secs,
            prefill_secs: st.prefill_busy_secs,
            itl_secs: st.itl_histogram.sum_secs,
            requests: st.total_requests_submitted,
            l1: st.cache.l1_hits,
            l2: st.cache.l2_hits,
            l3: st.cache.l3_hits,
            miss: st.cache.misses,
            drafted: st.spec.drafted_tokens,
            accepted: st.spec.accepted_tokens,
            ttft: per_bucket(&st.ttft_histogram),
            itl: per_bucket(&st.itl_histogram),
        }
    }
}

/// Per-bucket counts of a cumulative histogram, overflow last.
fn per_bucket(h: &LatencyHistogram) -> [u64; HIST_LEN] {
    let mut out = [0; HIST_LEN];
    let mut below = 0;
    for (slot, &(_, cum)) in out.iter_mut().zip(&h.buckets) {
        *slot = cum - below;
        below = cum;
    }
    out[HIST_LEN - 1] = h.count - below;
    out
}

/// Turns successive status snapshots into history points.
#[derive(Debug)]
struct Sampler {
    origin: Instant,
    origin_unix_ms: u64,
    last: Instant,
    totals: Counters,
}

impl Sampler {
    fn new(now: Instant, unix_ms: u64, st: &EngineStatus) -> Self {
        Self {
            origin: now,
            origin_unix_ms: unix_ms,
            last: now,
            totals: Counters::of(st),
        }
    }

    /// Point covering the time since the previous sample. Timestamps advance with the monotonic
    /// clock from the wall-clock origin, so points stay ordered even if the system clock steps.
    fn sample(&mut self, now: Instant, st: &EngineStatus) -> HistoryPoint {
        let cur = Counters::of(st);
        let prev = std::mem::replace(&mut self.totals, cur);
        let ms = now.duration_since(self.last).as_millis() as u64;
        self.last = now;
        let added = |a: [u64; HIST_LEN], b: [u64; HIST_LEN]| -> [u64; HIST_LEN] {
            std::array::from_fn(|i| a[i].saturating_sub(b[i]))
        };
        // A reading taken mid-sweep is extended to the present, so the next can fall a hair short.
        let added_ms = |a: f64, b: f64| ((a - b).max(0.0) * 1e3).round() as u64;
        HistoryPoint {
            t: self.origin_unix_ms + now.duration_since(self.origin).as_millis() as u64,
            ms,
            tokens: cur.tokens.saturating_sub(prev.tokens),
            prefill: cur.prefill.saturating_sub(prev.prefill),
            decode_ms: added_ms(cur.decode_secs, prev.decode_secs),
            prefill_ms: added_ms(cur.prefill_secs, prev.prefill_secs),
            itl_ms: added_ms(cur.itl_secs, prev.itl_secs),
            requests: cur.requests.saturating_sub(prev.requests),
            l1: cur.l1.saturating_sub(prev.l1),
            l2: cur.l2.saturating_sub(prev.l2),
            l3: cur.l3.saturating_sub(prev.l3),
            miss: cur.miss.saturating_sub(prev.miss),
            drafted: cur.drafted.saturating_sub(prev.drafted),
            accepted: cur.accepted.saturating_sub(prev.accepted),
            active: st.active_sequences as f64,
            active_max: st.active_sequences,
            waiting: st.waiting_sequences as f64,
            waiting_max: st.waiting_sequences,
            spec_ema: st.spec.acceptance_rate_ema,
            ttft: added(cur.ttft, prev.ttft),
            itl: added(cur.itl, prev.itl),
        }
    }
}

#[cfg(test)]
mod tests {
    use vegart_cache::HiCacheStats;
    use vegart_hip::BackendStats;
    use vegart_runtime::{DpmLevel, SpecStats};
    use vegart_runtime::vision_ctrl::VisionStatus;

    use super::*;

    fn status() -> EngineStatus {
        EngineStatus {
            model_id: String::new(),
            active_sequences: 0,
            waiting_sequences: 0,
            max_active_slots: 8,
            total_steps: 0,
            total_requests_submitted: 0,
            total_tokens_generated: 0,
            decode_busy_secs: 0.0,
            prefill_busy_secs: 0.0,
            busy_running: None,
            effective_mixed_budget: 0,
            ttft_histogram: LatencyHistogram::default(),
            itl_histogram: LatencyHistogram::default(),
            dpm_level: DpmLevel::Auto,
            interleaved_decode_steps: 0,
            interleaved_decode_tokens: 0,
            interleaved_prefill_chunks: 0,
            interleaved_prefill_tokens: 0,
            interleaved_lane_secs: 0.0,
            vision: VisionStatus::default(),
            spec: SpecStats::default(),
            cache: HiCacheStats::default(),
            backend: BackendStats::default(),
        }
    }

    /// Point `seq` of a synthetic recording: one token per second, `active` = seq.
    fn point(seq: u64) -> HistoryPoint {
        HistoryPoint {
            t: 1_000 * (seq + 1),
            ms: 1_000,
            tokens: 1,
            prefill: 0,
            decode_ms: 500,
            prefill_ms: 0,
            itl_ms: 750,
            requests: 0,
            l1: 0,
            l2: 0,
            l3: 0,
            miss: 0,
            drafted: 0,
            accepted: 0,
            active: seq as f64,
            active_max: seq as usize,
            waiting: 0.0,
            waiting_max: 0,
            spec_ema: seq as f64,
            ttft: [0; HIST_LEN],
            itl: [0; HIST_LEN],
        }
    }

    fn recorded(n: u64) -> MetricsHistory {
        let h = MetricsHistory::new();
        for seq in 0..n {
            h.push(point(seq));
        }
        h
    }

    #[test]
    fn sample_reports_increase_over_the_interval() {
        let t0 = Instant::now();
        let mut a = status();
        a.total_tokens_generated = 100;
        a.backend.prefill_tokens_total = 1_000;
        a.ttft_histogram.observe(0.003);
        let mut sampler = Sampler::new(t0, 50_000, &a);

        let mut b = a.clone();
        b.total_tokens_generated = 160;
        b.backend.prefill_tokens_total = 1_200;
        b.backend.mixed_prefill_tokens = 300;
        b.total_requests_submitted = 2;
        b.cache.l2_hits = 1;
        b.cache.misses = 1;
        b.spec.drafted_tokens = 40;
        b.spec.accepted_tokens = 30;
        b.active_sequences = 2;
        b.waiting_sequences = 1;
        b.ttft_histogram.observe(0.003);
        b.ttft_histogram.observe(0.3);
        b.ttft_histogram.observe(60.0);
        b.itl_histogram.observe(0.02);
        b.decode_busy_secs = 0.9;
        b.prefill_busy_secs = 0.2504;
        let p = sampler.sample(t0 + Duration::from_millis(1_250), &b);

        assert_eq!((p.t, p.ms), (51_250, 1_250));
        assert_eq!((p.tokens, p.prefill, p.requests), (60, 500, 2));
        assert_eq!((p.decode_ms, p.prefill_ms, p.itl_ms), (900, 250, 20));
        assert_eq!((p.l1, p.l2, p.l3, p.miss), (0, 1, 0, 1));
        assert_eq!((p.drafted, p.accepted), (40, 30));
        assert_eq!((p.active_max, p.waiting_max), (2, 1));
        // Only the three new TTFT observations: <= 5 ms, <= 500 ms, and above the top bound.
        let mut ttft = [0; HIST_LEN];
        ttft[0] = 1;
        ttft[6] = 1;
        ttft[HIST_LEN - 1] = 1;
        assert_eq!(p.ttft, ttft);
        assert_eq!(p.itl.iter().sum::<u64>(), 1);
        assert_eq!(p.itl[2], 1);

        // Idle interval: nothing added, and a busy reading that slips back never underflows.
        b.decode_busy_secs = 0.8999;
        let q = sampler.sample(t0 + Duration::from_millis(2_250), &b);
        assert_eq!((q.t, q.ms, q.tokens, q.prefill), (52_250, 1_000, 0, 0));
        assert_eq!((q.decode_ms, q.prefill_ms, q.itl_ms), (0, 0, 0));
        assert_eq!(q.ttft, [0; HIST_LEN]);
    }

    #[test]
    fn merged_points_keep_totals_and_weight_gauges_by_time() {
        let h = MetricsHistory::new();
        let mut slow = point(0);
        slow.ms = 3_000;
        slow.active = 4.0;
        slow.ttft[1] = 2;
        let mut fast = point(1);
        fast.t = slow.t + 1_000;
        fast.active = 0.0;
        fast.active_max = 1;
        fast.ttft[1] = 1;
        fast.ttft[HIST_LEN - 1] = 5;
        h.push(slow);
        h.push(fast);

        let got = h.query(HistoryRange::Minutes15, None);
        assert_eq!(got.step_ms, 2_000);
        assert_eq!(got.points.len(), 1);
        let g = got.points[0];
        assert_eq!((g.t, g.ms, g.tokens), (fast.t, 4_000, 2));
        assert_eq!((g.decode_ms, g.prefill_ms, g.itl_ms), (1_000, 0, 1_500));
        assert!((g.active - 3.0).abs() < 1e-12);
        assert_eq!(g.active_max, 1);
        assert_eq!((g.ttft[1], g.ttft[HIST_LEN - 1]), (3, 5));
        assert_eq!(g.spec_ema, fast.spec_ema);
    }

    #[test]
    fn query_returns_only_complete_groups_after_since() {
        let h = recorded(14);
        let all = h.query(HistoryRange::Hour1, None);
        assert_eq!(all.step_ms, 6_000);
        // Seq 0..=5 and 6..=11; 12..=13 is still filling.
        let ends: Vec<u64> = all.points.iter().map(|p| p.t).collect();
        assert_eq!(ends, [6_000, 12_000]);
        assert!(all.points.iter().all(|p| p.tokens == 6 && p.ms == 6_000));

        let newer = h.query(HistoryRange::Hour1, Some(6_000));
        assert_eq!(newer.points, all.points[1..]);
        assert!(h.query(HistoryRange::Hour1, Some(12_000)).points.is_empty());

        // Completing the third group makes exactly that group appear for the same `since`.
        for seq in 14..18 {
            h.push(point(seq));
        }
        let ends: Vec<u64> = h
            .query(HistoryRange::Hour1, Some(12_000))
            .points
            .iter()
            .map(|p| p.t)
            .collect();
        assert_eq!(ends, [18_000]);
    }

    #[test]
    fn keeps_one_hour_and_each_range_covers_its_span() {
        let n = MAX_POINTS as u64 + 3;
        let h = recorded(n);
        let newest = 1_000 * n;

        let five = h.query(HistoryRange::Minutes5, None);
        assert_eq!(five.points.len(), 300);
        assert_eq!(five.points.last().unwrap().t, newest);
        assert_eq!(five.points[0].t, newest - 299_000);

        // Seq 0..=2 were dropped, so the group 0..=5 is incomplete and skipped; 3600..=3602 is
        // still filling. Groups 6..=11 through 3594..=3599 remain.
        let hour = h.query(HistoryRange::Hour1, None);
        assert_eq!(hour.points.len(), 599);
        assert_eq!(hour.points[0].t, 12_000);
        assert_eq!(hour.points.last().unwrap().t, 3_600_000);
        assert!(hour.points.iter().all(|p| p.tokens == 6));
    }
}
