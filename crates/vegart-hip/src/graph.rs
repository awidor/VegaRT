use std::collections::HashMap;

use vegart_core::{Result, StageId, VegaError};

use crate::stream::HipStream;

/// Cache key for monolithic per-stage HIP graphs (`Stage0` 25-layer pass or `Stage1` 23-layer + LM head).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphKey {
    pub stage: StageId,
    /// Batch token width `T` (e.g., `1..=12` for decode/spec verify).
    pub batch_width: u32,
    pub is_prefill: bool,
    /// Parameter block ring slot (`0..N`) so overlapped graph replays never race on step metadata.
    pub param_block_idx: u8,
}

impl GraphKey {
    #[inline]
    pub const fn new(stage: StageId, batch_width: u32, is_prefill: bool, param_block_idx: u8) -> Self {
        Self {
            stage,
            batch_width,
            is_prefill,
            param_block_idx,
        }
    }
}

/// Default number of leading nodes launched as a separate head graph (`VEGART_GRAPH_HEAD_NODES`
/// overrides, `0` keeps every graph whole).
///
/// ROCm 5.7's `hipGraphLaunch` builds the command for every node (`~0.9 us` each) before the
/// first node reaches the GPU, so a ~600-node stage graph launched onto an idle GPU starts
/// `~0.5 ms` late. Launching the first nodes as their own graph starts the GPU after those
/// while the tail is submitted behind them on the same stream (MI50, 614-node chain after 2 ms
/// idle: first node `~590 -> ~130 us` after launch, last node `0.36-0.43 ms` earlier). The two
/// graphs hold exactly the captured nodes in captured order.
pub const DEFAULT_GRAPH_HEAD_NODES: u32 = 32;

/// `VEGART_GRAPH_HEAD_NODES` (read once), else [`DEFAULT_GRAPH_HEAD_NODES`].
pub fn graph_head_nodes_from_env() -> u32 {
    static VALUE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| parse_graph_head_nodes(std::env::var("VEGART_GRAPH_HEAD_NODES").ok().as_deref()))
}

fn parse_graph_head_nodes(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_GRAPH_HEAD_NODES)
}

/// One captured monolithic per-stage graph reading dynamic step metadata (`pos`, `page_table`,
/// `slot_ids`) from fixed device parameter buffers, instantiated whole or as head + tail.
#[derive(Debug)]
pub struct MonolithicStageGraph {
    key: GraphKey,
    #[cfg(feature = "hip")]
    raw: crate::ffi::VegaGraphExecHandle,
    /// Remaining nodes after the head graph `raw` (null when the graph is whole).
    #[cfg(feature = "hip")]
    tail: crate::ffi::VegaGraphExecHandle,
    nodes: u32,
    split: bool,
    replay_count: u64,
}

// SAFETY: Replayed sequentially on the owning stage's compute stream.
unsafe impl Send for MonolithicStageGraph {}
unsafe impl Sync for MonolithicStageGraph {}

#[cfg(feature = "hip")]
struct CaptureGuard<'a> {
    stream: &'a HipStream,
    active: bool,
}

#[cfg(feature = "hip")]
impl<'a> CaptureGuard<'a> {
    fn begin(stream: &'a HipStream) -> Result<Self> {
        let rc = unsafe { crate::ffi::vegart_graph_begin_capture(stream.raw()) };
        crate::ffi::check_status("vegart_graph_begin_capture", rc)?;
        Ok(Self {
            stream,
            active: true,
        })
    }

    /// Ends capture; returns `(head, tail, total_nodes)` with a null `tail` for a whole graph.
    fn finish(
        mut self,
        head_nodes: u32,
    ) -> Result<(
        crate::ffi::VegaGraphExecHandle,
        crate::ffi::VegaGraphExecHandle,
        u32,
    )> {
        self.active = false;
        let mut head = std::ptr::null_mut();
        let mut tail = std::ptr::null_mut();
        let mut nodes = 0u32;
        // SAFETY: `stream` is in capture mode (begun by `CaptureGuard::begin`); out-pointers are valid locals.
        let rc = unsafe {
            crate::ffi::vegart_graph_end_capture_split(
                self.stream.raw(),
                head_nodes,
                &mut head,
                &mut tail,
                &mut nodes,
            )
        };
        crate::ffi::check_status("vegart_graph_end_capture_split", rc)?;
        Ok((head, tail, nodes))
    }
}

#[cfg(feature = "hip")]
impl Drop for CaptureGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let mut raw = std::ptr::null_mut();
            let _ = unsafe { crate::ffi::vegart_graph_end_capture(self.stream.raw(), &mut raw) };
            if !raw.is_null() {
                let _ = unsafe { crate::ffi::vegart_graph_destroy(raw) };
            }
        }
    }
}

impl MonolithicStageGraph {
    /// Capture a monolithic stage graph on `stream`, enforcing `stream.stage() == key.stage`.
    /// A captured chain of at least `4 * head_nodes` nodes is instantiated as head + tail
    /// (`head_nodes == 0` keeps it whole).
    pub fn capture<F>(key: GraphKey, stream: &HipStream, head_nodes: u32, record_fn: F) -> Result<Self>
    where
        F: FnOnce(&HipStream) -> Result<()>,
    {
        if stream.stage() != key.stage {
            return Err(VegaError::InvalidLayout(format!(
                "graph capture stage mismatch: key={}, stream={}",
                key.stage,
                stream.stage()
            )));
        }

        #[cfg(feature = "hip")]
        {
            let guard = CaptureGuard::begin(stream)?;
            // If `record_fn` returns `Err` or panics, `CaptureGuard::drop` ends capture
            // and destroys any partial executable so the stream is never left in capture mode.
            record_fn(stream)?;
            let (raw, tail, nodes) = guard.finish(head_nodes)?;
            let split = !tail.is_null();
            tracing::debug!(?key, nodes, split, head_nodes, "captured stage graph");
            Ok(Self {
                key,
                raw,
                tail,
                nodes,
                split,
                replay_count: 0,
            })
        }
        #[cfg(not(feature = "hip"))]
        {
            let _ = head_nodes;
            record_fn(stream)?;
            Ok(Self {
                key,
                nodes: 0,
                split: false,
                replay_count: 0,
            })
        }
    }

    /// Replay the captured graph on `stream`, enforcing `stream.stage() == self.key.stage`.
    pub fn replay(&mut self, stream: &HipStream) -> Result<()> {
        if stream.stage() != self.key.stage {
            return Err(VegaError::InvalidLayout(format!(
                "graph replay stage mismatch: key={}, stream={}",
                self.key.stage,
                stream.stage()
            )));
        }
        #[cfg(feature = "hip")]
        {
            // SAFETY: `raw` (and `tail` when split) are live executables captured on this stage's stream.
            let rc = unsafe { crate::ffi::vegart_graph_launch(self.raw, stream.raw()) };
            crate::ffi::check_status("vegart_graph_launch", rc)?;
            if !self.tail.is_null() {
                // Same stream, right behind the head: the tail's nodes run after the head's, in order.
                let rc_t = unsafe { crate::ffi::vegart_graph_launch(self.tail, stream.raw()) };
                crate::ffi::check_status("vegart_graph_launch(tail)", rc_t)?;
            }
        }
        self.replay_count += 1;
        Ok(())
    }

    #[inline]
    pub const fn key(&self) -> GraphKey {
        self.key
    }

    /// Captured node count (`0` without the `hip` feature).
    #[inline]
    pub const fn nodes(&self) -> u32 {
        self.nodes
    }

    /// Whether the graph launches as head + tail.
    #[inline]
    pub const fn is_split(&self) -> bool {
        self.split
    }

    #[inline]
    pub const fn replay_count(&self) -> u64 {
        self.replay_count
    }
}

impl Drop for MonolithicStageGraph {
    fn drop(&mut self) {
        #[cfg(feature = "hip")]
        {
            let _ = unsafe { crate::ffi::vegart_graph_destroy(self.raw) };
            if !self.tail.is_null() {
                let _ = unsafe { crate::ffi::vegart_graph_destroy(self.tail) };
            }
        }
    }
}

/// Cache of captured monolithic per-stage HIP graphs keyed by `(StageId, batch_width, is_prefill)`.
#[derive(Debug)]
pub struct GraphCache {
    graphs: HashMap<GraphKey, MonolithicStageGraph>,
    hits: u64,
    captures: u64,
    capture_us: u64,
    split_captures: u64,
    head_nodes: u32,
}

impl Default for GraphCache {
    fn default() -> Self {
        Self::with_head_nodes(DEFAULT_GRAPH_HEAD_NODES)
    }
}

impl GraphCache {
    /// Cache whose graphs split at `VEGART_GRAPH_HEAD_NODES` (default [`DEFAULT_GRAPH_HEAD_NODES`]).
    pub fn new() -> Self {
        Self::with_head_nodes(graph_head_nodes_from_env())
    }

    /// Cache whose graphs split after `head_nodes` nodes (`0` keeps every graph whole).
    pub fn with_head_nodes(head_nodes: u32) -> Self {
        Self {
            graphs: HashMap::new(),
            hits: 0,
            captures: 0,
            capture_us: 0,
            split_captures: 0,
            head_nodes,
        }
    }

    #[inline]
    pub const fn head_nodes(&self) -> u32 {
        self.head_nodes
    }

    pub fn replay_or_capture<F>(
        &mut self,
        key: GraphKey,
        stream: &HipStream,
        record_fn: F,
    ) -> Result<()>
    where
        F: FnOnce(&HipStream) -> Result<()>,
    {
        if stream.stage() != key.stage {
            return Err(VegaError::InvalidLayout(format!(
                "graph stage mismatch: key={}, stream={}",
                key.stage,
                stream.stage()
            )));
        }
        if let Some(g) = self.graphs.get_mut(&key) {
            self.hits += 1;
            return g.replay(stream);
        }
        let started = std::time::Instant::now();
        let mut graph = MonolithicStageGraph::capture(key, stream, self.head_nodes, record_fn)?;
        self.capture_us += started.elapsed().as_micros() as u64;
        self.captures += 1;
        if graph.is_split() {
            self.split_captures += 1;
        }
        graph.replay(stream)?;
        self.graphs.insert(key, graph);
        Ok(())
    }

    #[inline]
    pub fn contains(&self, key: GraphKey) -> bool {
        self.graphs.contains_key(&key)
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn captures(&self) -> u64 {
        self.captures
    }

    /// Host time for successful recording and instantiation, excluding first launch.
    pub fn capture_us(&self) -> u64 {
        self.capture_us
    }

    /// Captures instantiated as head + tail.
    #[inline]
    pub fn split_captures(&self) -> u64 {
        self.split_captures
    }

    /// Captured node count of `key`'s graph, if cached.
    pub fn nodes(&self, key: GraphKey) -> Option<u32> {
        self.graphs.get(&key).map(MonolithicStageGraph::nodes)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::StreamKind;

    #[test]
    fn graph_cache_captures_once_replays_and_rejects_wrong_stage() {
        let s0 = HipStream::new(StageId::Stage0, StreamKind::Compute).unwrap();
        let s1 = HipStream::new(StageId::Stage1, StreamKind::Compute).unwrap();
        let mut cache = GraphCache::new();
        let key = GraphKey {
            stage: StageId::Stage0,
            batch_width: 8,
            is_prefill: false,
            param_block_idx: 0,
        };
        let key_slot1 = GraphKey::new(StageId::Stage0, 8, false, 1);
        assert_ne!(key, key_slot1);
        assert!(cache.replay_or_capture(key, &s1, |_| Ok(())).is_err());

        assert_eq!(cache.capture_us(), 0);
        assert!(cache.replay_or_capture(key, &s0, |_| Err(VegaError::Internal("test".into()))).is_err());
        assert_eq!(cache.captures(), 0);
        let mut called = 0u32;
        cache
            .replay_or_capture(key, &s0, |_| {
                called += 1;
                Ok(())
            })
            .unwrap();
        let capture_us = cache.capture_us();
        cache
            .replay_or_capture(key, &s0, |_| {
                called += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(called, 1);
        assert_eq!(cache.capture_us(), capture_us);
        assert_eq!(cache.captures(), 1);
        assert_eq!(cache.hits(), 1);
    }

    #[test]
    fn graph_head_nodes_parse_and_cache_defaults() {
        assert_eq!(parse_graph_head_nodes(None), DEFAULT_GRAPH_HEAD_NODES);
        assert_eq!(parse_graph_head_nodes(Some("0")), 0);
        assert_eq!(parse_graph_head_nodes(Some(" 48 ")), 48);
        assert_eq!(parse_graph_head_nodes(Some("-3")), DEFAULT_GRAPH_HEAD_NODES);
        assert_eq!(parse_graph_head_nodes(Some("abc")), DEFAULT_GRAPH_HEAD_NODES);
        assert_eq!(GraphCache::default().head_nodes(), DEFAULT_GRAPH_HEAD_NODES);
        let cache = GraphCache::with_head_nodes(0);
        assert_eq!(cache.head_nodes(), 0);
        assert_eq!(cache.split_captures(), 0);
        assert!(cache.nodes(GraphKey::new(StageId::Stage0, 4, false, 0)).is_none());
    }
}
