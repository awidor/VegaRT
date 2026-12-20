use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use tokio::sync::{mpsc, oneshot};
use vegart_core::vision::prepare_image_bytes;
use vegart_core::{
    EncodedImage, ImageEmbeddingCache, ImageHash, PreparedImage, Result, RuntimeConfig, SeqId,
    VegaError, VitGeometry,
};
use vegart_hip::StageBackend;

use crate::executor::{ExecutorStatus, StageExecutor};
use crate::sequence::{InferenceRequest, SequenceEvent};

#[derive(Debug, serde::Serialize)]
pub struct EngineActivity {
    pub in_flight: usize,
    pub requests: u64,
    pub encoding: usize,
}

pub type EngineStatus = ExecutorStatus;

// The command owns the lease: a disconnected HTTP client must not
// make in-flight GPU work appear idle.
struct ImageLease(Arc<AtomicUsize>);

impl ImageLease {
    fn new(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(count))
    }
}

impl Drop for ImageLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

enum EngineCommand {
    Submit {
        req: Box<InferenceRequest>,
        reply: oneshot::Sender<Result<SeqId>>,
        enqueued_at: Instant,
    },
    EncodeImage {
        lease: ImageLease,
        prepared: Box<PreparedImage>,
        reply: oneshot::Sender<Result<EncodedImage>>,
    },
    SpillL1ToL2 {
        reply: oneshot::Sender<Result<usize>>,
    },
    Shutdown {
        reply: oneshot::Sender<()>,
    },
}

struct ImageJob {
    lease: ImageLease,
    prepared: Box<PreparedImage>,
    reply: oneshot::Sender<Result<EncodedImage>>,
}

/// Exactly one encoder owns the private scratch. The actor retains
/// admission, power and residency decisions. Shutdown joins the encoder
/// before acknowledging the caller or releasing the backend.
struct VisionWorker {
    tx: std::sync::mpsc::Sender<ImageJob>,
    thread: std::thread::JoinHandle<()>,
}

impl VisionWorker {
    fn spawn<B: StageBackend + 'static>(backend: Arc<B>, alive: Arc<AtomicBool>) -> Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<ImageJob>();
        let thread = std::thread::Builder::new()
            .name("vegart-vision".into())
            .spawn(move || {
                while let Ok(ImageJob { lease, prepared, reply }) = rx.recv() {
                    let cancel = || reply.is_closed() || !alive.load(Ordering::Acquire);
                    if cancel() { continue; }
                    let result = backend.encode_image_interruptible(&prepared, &cancel);
                    drop(lease);
                    let _ = reply.send(result);
                }
            })
            .map_err(|e| VegaError::Internal(format!("vision thread: {e}")))?;
        Ok(Self { tx, thread })
    }

    fn stop(self) {
        drop(self.tx);
        if self.thread.join().is_err() {
            tracing::error!("vision worker panicked");
        }
    }
}

pub(crate) struct CommandQueue {
    queue: Mutex<VecDeque<EngineCommand>>,
    cvar: Condvar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShortArrival {
    Text,
    Indexed,
}

impl CommandQueue {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            cvar: Condvar::new(),
        }
    }

    fn push(&self, cmd: EngineCommand) {
        if let Ok(mut q) = self.queue.lock() {
            q.push_back(cmd);
            self.cvar.notify_one();
        }
    }

    // The actor is the only consumer. Positions in the first 64 commands
    // stay stable until this prefill returns. Check each published key at
    // most once per slice, even on repeated misses at device boundaries.
    pub(crate) fn short_waiting(
        &self,
        limit: usize,
        cache: Option<&vegart_cache::HiCache>,
        l3_gain: Option<usize>,
        checked: &std::cell::Cell<u64>,
    ) -> Option<ShortArrival> {
        let q = self.queue.try_lock().ok()?;
        let mut probes = Vec::new();
        let mut budget = 32_768;
        let mut candidates = 0;
        let mut images = false;
        for (i, cmd) in q.iter().take(64).enumerate() {
            let EngineCommand::Submit { req, reply, .. } = cmd else { continue };
            if reply.is_closed() || req.cancel_flag.load(Ordering::Acquire) {
                continue;
            }
            if req.has_images {
                images = true;
                continue;
            }
            let n = req.prompt_tokens.len();
            if (1..=limit).contains(&n) {
                return Some(ShortArrival::Text);
            }
            if cache.is_some() && n > limit && n <= budget && candidates < 4 {
                candidates += 1;
                budget -= n;
                let bit = 1u64 << i;
                // The actor cannot change RAM prefixes or pop commands inside this slice.
                // Keep the search bounds identical even when an old miss needs no copy.
                if checked.get() & bit == 0 {
                    probes.push((bit, req.prompt_tokens.clone(), req.cancel_flag.clone()));
                }
            }
        }
        drop(q);
        let cache = cache?;
        let mut indexed = None;
        for (bit, tokens, cancel) in probes {
            let atoms = vegart_core::PrefixAtom::build_sequence(&tokens[..tokens.len()-1], &[]);
            let ram = cache.peek_lpm_score(&atoms);
            if tokens.len().saturating_sub(ram) <= limit {
                return Some(ShortArrival::Text);
            }
            if let Some(gain) = l3_gain.filter(|_| !images && indexed.is_none()) {
                checked.set(checked.get() | bit);
                if cache.peek_short_l3(&atoms, ram, limit, gain) && !cancel.load(Ordering::Acquire) {
                    indexed = Some(ShortArrival::Indexed);
                }
            }
        }
        indexed
    }

    /// At a batch boundary, determine whether every image lease still belongs
    /// to a queued command. A worker that already owns a lease is excluded.
    pub(crate) fn only_queued_image_work(&self, image_count: usize) -> bool {
        let Ok(q) = self.queue.try_lock() else { return false };
        image_count > 0 && q.len() <= 64
            && q.iter().filter(|cmd| matches!(cmd, EngineCommand::EncodeImage { .. })).count() == image_count
    }

    fn try_pop(&self) -> Option<EngineCommand> {
        self.queue.lock().ok()?.pop_front()
    }

    fn pop_timeout(&self, timeout: Duration) -> Option<EngineCommand> {
        let mut q = self.queue.lock().ok()?;
        if let Some(cmd) = q.pop_front() {
            return Some(cmd);
        }
        let (mut q, _) = self.cvar.wait_timeout(q, timeout).ok()?;
        q.pop_front()
    }
}

#[test]
fn short_waiting_is_bounded_read_only_and_ignores_cancelled_or_image_work() {
    use vegart_cache::{HiCache, HiCacheConfig};
    use vegart_core::{PrefixAtom, ReqId, TokenId};
    use vegart_hip::{MockBackendConfig, MockStageBackend};
    let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
    let mut cache = HiCache::new(HiCacheConfig {
        l1_block_capacity: 64, ..HiCacheConfig::default()
    }).unwrap();
    let prefix = vec![TokenId::new(5); 512];
    let mut blocks = Vec::new();
    cache.ensure_sequence_blocks_for_append(&backend, &mut blocks, 0, prefix.len()).unwrap();
    cache.insert_checkpoint(
        &backend, &PrefixAtom::build_sequence(&prefix, &[]), &blocks,
        vec![0; backend.gdn_snapshot_bytes()], vec![0; backend.tap_snapshot_bytes()], false, false,
    ).unwrap();
    cache.release_sequence_blocks(&blocks).unwrap();
    let queue = CommandQueue::new();
    let waiting = |limit, cache| queue.short_waiting(limit, cache, None, &std::cell::Cell::new(0)).is_some();
    for (n, image, direct, cached) in [
        (107, false, true, true), (107, true, false, false),
        (512, false, false, false), (640, false, false, true), (641, false, false, false), (640, true, false, false),
    ] {
        let (reply, rx) = oneshot::channel();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let req = InferenceRequest {
            req_id: ReqId(1), prompt_tokens: vec![TokenId::new(5); n], image_spans: vec![],
            image_embeds: vec![], message_boundaries: vec![], sampling: Default::default(),
            eos_token_ids: vec![], grammar: None, has_images: image, starts_in_thinking: false,
            cancel_flag: cancel_flag.clone(), event_tx: mpsc::unbounded_channel().0,
        };
        queue.push(EngineCommand::Submit { req: Box::new(req), reply, enqueued_at: Instant::now() });
        assert!(!waiting(64, None));
        assert_eq!(waiting(128, None), direct);
        assert_eq!(waiting(128, Some(&cache)), cached);
        let checked = std::cell::Cell::new(0);
        let _ = queue.short_waiting(128, Some(&cache), Some(64), &checked);
        assert_eq!(checked.get(), u64::from(!image && !direct && !cached));
        cancel_flag.store(true, Ordering::Release);
        assert!(!waiting(128, Some(&cache)));
        cancel_flag.store(false, Ordering::Release);
        drop(rx);
        assert!(!waiting(128, Some(&cache)));
        assert!(queue.try_pop().is_some());
    }
    assert_eq!(cache.stats().prefix_queries, 0);
}

trait LiveBackendOverlay: Send + Sync {
    fn prefill_counters(&self) -> Option<(u64, u64)>;
    fn vision_encoder_starts(&self) -> Option<u64>;
}

impl<B: StageBackend> LiveBackendOverlay for B {
    fn prefill_counters(&self) -> Option<(u64, u64)> {
        self.live_prefill_counters()
    }
    fn vision_encoder_starts(&self) -> Option<u64> {
        self.nano_vision_epoch()
    }
}

/// Async stream of events for one submitted inference request.
///
/// Dropping `SequenceStream` automatically flips the request's cancellation flag so the
/// engine immediately reclaims its `SlotId` and unpins its L1 CoW blocks!
#[derive(Debug)]
pub struct SequenceStream {
    pub seq_id: SeqId,
    rx: mpsc::UnboundedReceiver<SequenceEvent>,
    observation: Option<crate::client_stats::Observation>,
    cancel_flag: Arc<AtomicBool>,
}

impl SequenceStream {
    pub async fn next(&mut self) -> Option<SequenceEvent> {
        let event = self.rx.recv().await;
        if let (Some(obs), Some(item)) = (&mut self.observation, &event) {
            obs.observe(item);
        }
        event
    }

    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
    }
}

impl Drop for SequenceStream {
    fn drop(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
    }
}

/// Cloneable async handle to a running `VegaEngine` actor (shared safely across `axum` handlers).
#[derive(Clone)]
pub struct EngineHandle {
    cmd_queue: Arc<CommandQueue>,
    latest_status: Arc<RwLock<EngineStatus>>,
    engine_alive: Arc<AtomicBool>,
    live_overlay: Arc<dyn LiveBackendOverlay>,
    vocab_size: usize,
    model_id: String,
    model_aliases: Vec<String>,
    nemo_context: Option<usize>,
    vision_geom: Option<VitGeometry>,
    vision_min_tokens: u32,
    vision_max_tokens: u32,
    image_cache: Arc<ImageEmbeddingCache>,
    encoding: Arc<AtomicUsize>,
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineHandle")
            .field("model_id", &self.model_id)
            .field("vocab_size", &self.vocab_size)
            .field("engine_alive", &self.engine_alive.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl EngineHandle {
    fn send_cmd(&self, cmd: EngineCommand) -> Result<()> {
        if !self.engine_alive.load(Ordering::Acquire) {
            return Err(VegaError::Internal("engine loop stopped".into()));
        }
        self.cmd_queue.push(cmd);
        Ok(())
    }
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn model_aliases(&self) -> &[String] {
        &self.model_aliases
    }

    pub fn is_nemo(&self) -> bool {
        self.nemo_context.is_some()
    }

    pub fn context_length(&self) -> usize {
        self.nemo_context.unwrap_or(262_144)
    }

    pub fn has_vision(&self) -> bool {
        self.vision_geom.is_some()
    }

    pub fn vision_geometry(&self) -> Option<VitGeometry> {
        self.vision_geom
    }

    pub fn vision_token_limits(&self) -> (u32, u32) {
        (self.vision_min_tokens, self.vision_max_tokens)
    }

    /// Decode, resize, normalize, and encode raw image bytes into `[nx*ny, out_dim]` FP32 embeddings,
    /// hitting the content-addressed BLAKE3 LRU cache in O(1) for repeated multi-turn images.
    pub async fn encode_image_bytes(&self, raw_bytes: Vec<u8>) -> Result<EncodedImage> {
        let geom = self.vision_geom.ok_or_else(|| {
            VegaError::InvalidRequest(
                "vision encoder is not configured on this server (--vision)".into(),
            )
        })?;
        let min_tok = self.vision_min_tokens;
        let max_tok = self.vision_max_tokens;
        let hash = ImageHash::from_bytes(&raw_bytes);
        if let Some(hit) = self.image_cache.get(hash, min_tok, max_tok) {
            return Ok(hit);
        }
        let prepared = tokio::task::spawn_blocking(move || {
            prepare_image_bytes(&raw_bytes, &geom, min_tok, max_tok)
        })
        .await
        .map_err(|e| VegaError::Internal(format!("image preprocess task panicked: {e}")))??;

        let (tx, rx) = oneshot::channel();
        self.send_cmd(EngineCommand::EncodeImage {
            lease: ImageLease::new(&self.encoding),
            prepared: Box::new(prepared),
            reply: tx,
        })?;
        let encoded = rx
            .await
            .map_err(|_| VegaError::Internal("engine dropped encode_image reply".into()))??;
        self.image_cache.insert(min_tok, max_tok, encoded.clone());
        Ok(encoded)
    }

    /// Compute the merged vision token count `(nx * ny)` for raw image bytes WITHOUT invoking the GPU
    /// (used by Anthropic `/v1/messages/count_tokens`).
    pub fn estimate_image_tokens(&self, raw_bytes: &[u8]) -> Result<usize> {
        let geom = self.vision_geom.ok_or_else(|| {
            VegaError::InvalidRequest(
                "vision encoder is not configured on this server (--vision)".into(),
            )
        })?;
        let prepared =
            prepare_image_bytes(raw_bytes, &geom, self.vision_min_tokens, self.vision_max_tokens)?;
        Ok(prepared.n_tokens() + if self.is_nemo() { prepared.ny as usize } else { 0 })
    }

    pub async fn submit(&self, req: InferenceRequest) -> Result<SeqId> {
        let (tx, rx) = oneshot::channel();
        self.send_cmd(EngineCommand::Submit {
            req: Box::new(req),
            reply: tx,
            enqueued_at: Instant::now(),
        })?;
        rx.await
            .map_err(|_| VegaError::Internal("engine dropped submit reply".into()))?
    }

    /// Convenience helper creating the event channel + cancel flag and returning a `SequenceStream`.
    pub async fn generate(
        &self,
        req_builder: impl FnOnce(Arc<AtomicBool>, mpsc::UnboundedSender<SequenceEvent>) -> InferenceRequest,
    ) -> Result<SequenceStream> {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let req = req_builder(Arc::clone(&cancel_flag), event_tx);
        let mut observation = crate::client_stats::Observation::begin();
        let seq_id = self.submit(req).await.inspect_err(|_| {
            if let Some(obs) = &mut observation {
                obs.observe(&SequenceEvent::Error(String::new()));
            }
        })?;
        Ok(SequenceStream {
            seq_id,
            observation,
            rx: event_rx,
            cancel_flag,
        })
    }

    /// Small demand snapshot for external clock controllers.
    pub fn activity(&self) -> Result<EngineActivity> {
        if !self.engine_alive.load(Ordering::Acquire) {
            return Err(VegaError::Internal("engine loop stopped".into()));
        }
        let st = self.latest_status.read()
            .map_err(|_| VegaError::Internal("status lock poisoned".into()))?;
        Ok(EngineActivity {
            in_flight: st.active_sequences + st.waiting_sequences,
            requests: st.total_requests_submitted,
            encoding: self.encoding.load(Ordering::Acquire),
        })
    }

    /// Non-blocking live engine status read (never stalls behind long GPU prefills).
    pub async fn status(&self) -> Result<EngineStatus> {
        if !self.engine_alive.load(Ordering::Acquire) {
            return Err(VegaError::Internal("engine loop stopped".into()));
        }
        let mut st = self
            .latest_status
            .read()
            .map_err(|_| VegaError::Internal("status lock poisoned".into()))?
            .clone();
        if let Some((live_sweeps, live_tokens)) = self.live_overlay.prefill_counters() {
            st.backend.prefill_sweeps = st.backend.prefill_sweeps.max(live_sweeps);
            st.backend.prefill_tokens_total = st.backend.prefill_tokens_total.max(live_tokens);
        }
        st.vision.encoding = self.encoding.load(Ordering::Acquire);
        st.vision.encoder_starts = self.live_overlay.vision_encoder_starts();
        st.extend_busy_clocks(std::time::Instant::now());
        Ok(st)
    }

    pub async fn spill_l1_to_l2(&self) -> Result<usize> {
        let (tx, rx) = oneshot::channel();
        self.send_cmd(EngineCommand::SpillL1ToL2 { reply: tx })?;
        rx.await
            .map_err(|_| VegaError::Internal("engine dropped spill reply".into()))?
    }

    pub async fn shutdown(&self) {
        let (tx, rx) = oneshot::channel();
        if self.send_cmd(EngineCommand::Shutdown { reply: tx }).is_ok() {
            let _ = rx.await;
        }
    }

    /// Gracefully wait up to `drain_timeout` for in-flight active and waiting sequences to finish
    /// naturally, then force-cancel and reap any remaining work before shutting down the engine.
    pub async fn drain_and_shutdown(&self, drain_timeout: Duration) {
        let deadline = tokio::time::Instant::now() + drain_timeout;
        loop {
            match self.status().await {
                Ok(st) if st.active_sequences == 0 && st.waiting_sequences == 0 && st.vision.encoding == 0 => break,
                Err(_) => return,
                Ok(_) => {
                    if tokio::time::Instant::now() >= deadline {
                        tracing::warn!(
                            timeout_ms = drain_timeout.as_millis() as u64,
                            "engine drain timeout reached; cancelling remaining in-flight sequences"
                        );
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        }
        self.shutdown().await;
    }
}

/// Async runtime host driving `StageExecutor<B>` on a dedicated `tokio` task.
#[derive(Debug)]
pub struct VegaEngine {
    handle: EngineHandle,
}

impl VegaEngine {
    /// Start a new `VegaEngine` backed by `backend` on the current `tokio` runtime.
    pub fn spawn<B: StageBackend + 'static>(cfg: RuntimeConfig, backend: Arc<B>) -> Result<Self> {
        let vocab_size = backend.vocab_size();
        let model_id = cfg.model.model_id.clone();
        let model_aliases = cfg.model.model_aliases.clone();
        let nemo_context = cfg.model.nemo_path.as_ref().map(|_| {
            let blocks = backend.l1_block_capacity();
            cfg.cache.l1_blocks_override.unwrap_or(blocks).min(blocks).min(16_384) as usize * 64
        });
        let vision_geom = if cfg.pipeline.elastic_vision {
            backend.vision_geometry()
        } else {
            None
        };
        let vision_min_tokens = cfg.pipeline.vision_min_tokens;
        let vision_max_tokens = cfg.pipeline.vision_max_tokens;
        let live_overlay: Arc<dyn LiveBackendOverlay> = backend.clone();
        let parallel = cfg.pipeline.nemo_parallel_vision && backend.supports_parallel_vision();
        let mut executor = StageExecutor::new(cfg, backend)?;
        let encoding = executor.image_work.clone();
        let latest_status = Arc::new(RwLock::new(executor.status()));
        executor.set_status_sink(Arc::clone(&latest_status));
        let cmd_queue = Arc::new(CommandQueue::new());
        executor.commands = Arc::downgrade(&cmd_queue);
        let engine_alive = Arc::new(AtomicBool::new(true));

        let mut vision = parallel.then(|| {
            VisionWorker::spawn(executor.backend().clone(), engine_alive.clone())
        }).transpose()?;
        let q_worker = Arc::clone(&cmd_queue);
        let alive_worker = Arc::clone(&engine_alive);
        std::thread::Builder::new()
            .name("vegart-engine".to_string())
            .spawn(move || {
                loop {
                    const MAX_CMDS_PER_TICK: usize = 64;
                    let mut should_shutdown = false;
                    // An early L3 return may split a text command's original
                    // prefill chunk. Keep its existing command-dispatch boundary.
                    let command_budget = if executor.defer_commands_for_l3_vision() { 0 } else { MAX_CMDS_PER_TICK };
                    for _ in 0..command_budget {
                        match q_worker.try_pop() {
                            Some(cmd) => {
                                if handle_cmd(&mut executor, cmd, &alive_worker, &mut vision) {
                                    should_shutdown = true;
                                    break;
                                }
                            }
                            None => break,
                        }
                    }
                    if should_shutdown {
                        break;
                    }

                    if executor.has_work() {
                        if let Err(e) = executor.step() {
                            tracing::error!(error = %e, "StageExecutor step error");
                        }
                        executor.publish_status_snapshot();
                        // Nothing to run but background L3 reads: wait briefly for a command
                        // instead of spinning the engine thread until the read lands.
                        if executor.idle_waiting_on_l3() {
                            if let Some(cmd) = q_worker.pop_timeout(Duration::from_millis(1)) {
                                if handle_cmd(&mut executor, cmd, &alive_worker, &mut vision) {
                                    break;
                                }
                            }
                        }
                    } else if let Some(cmd) = q_worker.pop_timeout(Duration::from_millis(250)) {
                        if handle_cmd(&mut executor, cmd, &alive_worker, &mut vision) {
                            break;
                        }
                    } else {
                        let _ = executor.step();
                        executor.publish_status_snapshot();
                    }
                }
                alive_worker.store(false, Ordering::Release);
            })
            .map_err(|e| VegaError::Internal(format!("failed to spawn vegart-engine thread: {e}")))?;

        Ok(Self {
            handle: EngineHandle {
                cmd_queue,
                latest_status,
                engine_alive,
                live_overlay,
                vocab_size,
                model_id,
                model_aliases,
                nemo_context,
                vision_geom,
                vision_min_tokens,
                vision_max_tokens,
                image_cache: Arc::new(ImageEmbeddingCache::new(64)),
                encoding,
            },
        })
    }

    pub fn handle(&self) -> EngineHandle {
        self.handle.clone()
    }
}

fn handle_cmd<B: StageBackend>(
    executor: &mut StageExecutor<B>,
    cmd: EngineCommand,
    engine_alive: &AtomicBool,
    vision: &mut Option<VisionWorker>,
) -> bool {
    match cmd {
        EngineCommand::Submit { req, reply, enqueued_at } => {
            let res = executor.submit_at(*req, enqueued_at);
            executor.publish_status_snapshot();
            let _ = reply.send(res);
            false
        }
        EngineCommand::EncodeImage { prepared, reply, lease } => {
            if reply.is_closed() { return false; }
            if let Some(worker) = vision.as_ref() {
                match executor.prepare_image() {
                    Ok(()) => {
                        if let Err(e) = worker.tx.send(ImageJob { lease, prepared, reply }) {
                            let _ = e.0.reply.send(Err(VegaError::Internal("vision worker stopped".into())));
                        }
                    }
                    Err(e) => { let _ = reply.send(Err(e)); }
                }
            } else {
                let res = executor.encode_image(&prepared);
                drop(lease);
                let _ = reply.send(res);
            }
            executor.publish_status_snapshot();
            false
        }
        EngineCommand::SpillL1ToL2 { reply } => {
            let backend = Arc::clone(executor.backend());
            let res = executor.hicache_mut().spill_all_radix_l1_to_l2(backend.as_ref());
            executor.publish_status_snapshot();
            let _ = reply.send(res);
            false
        }
        EngineCommand::Shutdown { reply } => {
            engine_alive.store(false, Ordering::Release);
            if let Some(worker) = vision.take() { worker.stop(); }
            // Emit terminal cancellation events & release all slots/L1 pins BEFORE acknowledging shutdown!
            if let Err(e) = executor.cancel_and_reap_all() {
                tracing::warn!(error = %e, "cleanup error during VegaEngine shutdown");
            }
            // The process exits as soon as the reply lands, without waiting for this thread to
            // drop the L3 store: make queued write-behind checkpoints durable first.
            executor.hicache_mut().flush_l3();
            executor.publish_status_snapshot();
            let _ = reply.send(());
            true
        }
    }
}

#[test]
fn image_work_remains_visible_until_the_command_completes() {
    let count = Arc::default();
    let first = ImageLease::new(&count);
    let second = ImageLease::new(&count);
    assert_eq!(count.load(Ordering::Acquire), 2);
    drop(first);
    assert_eq!(count.load(Ordering::Acquire), 1);
    drop(second);
    assert_eq!(count.load(Ordering::Acquire), 0);
}

#[test]
fn queued_image_probe_distinguishes_worker_leases_without_reordering() {
    let queue = CommandQueue::new();
    let count = Arc::default();
    let lease = ImageLease::new(&count);
    let (reply, _rx) = oneshot::channel();
    queue.push(EngineCommand::EncodeImage {
        lease,
        prepared: Box::new(PreparedImage {
            width: 28, height: 28, nx: 1, ny: 1,
            hash: ImageHash::from_bytes(&[1]), chw_f32: vec![0.0; 28 * 28 * 3],
        }),
        reply,
    });
    assert!(queue.only_queued_image_work(1));
    let running = ImageLease::new(&count);
    assert!(!queue.only_queued_image_work(2));
    let image = queue.try_pop().unwrap();
    assert!(matches!(&image, EngineCommand::EncodeImage { .. }));
    assert!(!queue.only_queued_image_work(2));
    drop(running);
    assert!(!queue.only_queued_image_work(1));
    drop(image);
    assert_eq!(count.load(Ordering::Acquire), 0);
}

#[test]
fn vision_worker_fences_completion_disconnect_and_shutdown() {
    use vegart_hip::{MockBackendConfig, MockStageBackend};
    let backend = Arc::new(MockStageBackend::new(MockBackendConfig::default()).unwrap());
    let alive = Arc::new(AtomicBool::new(true));
    let count = Arc::new(AtomicUsize::new(0));
    let worker = VisionWorker::spawn(backend, alive.clone()).unwrap();
    let submit = |id| {
        let (reply, rx) = oneshot::channel();
        let image = PreparedImage {
            width: 28, height: 28, nx: 1, ny: 1,
            hash: ImageHash::from_bytes(&[id]), chw_f32: vec![0.0; 28 * 28 * 3],
        };
        assert!(worker.tx.send(ImageJob {
            lease: ImageLease::new(&count), prepared: Box::new(image), reply,
        }).is_ok());
        rx
    };
    drop(submit(1));
    let image = submit(2).blocking_recv().unwrap().unwrap();
    assert_eq!(image.hash, ImageHash::from_bytes(&[2]));
    assert_eq!(count.load(Ordering::Acquire), 0);
    alive.store(false, Ordering::Release);
    let stopped = submit(3);
    worker.stop();
    assert!(stopped.blocking_recv().is_err());
    assert_eq!(count.load(Ordering::Acquire), 0);
}
