mod recency;
mod shadow;
pub use shadow::ShadowStats;
pub use recency::RecencyStats;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vegart_core::{PrefixAtom, Result, VegaError};

const L3_MANIFEST_MAGIC: [u8; 8] = *b"VGL3M003";
const L3_BLOCK_MAGIC: [u8; 8] = *b"VGL3BLK3";
const L3_VERSION: u32 = 3;
/// Fixed manifest header: magic(8) + version(4) + key(32) + prefix_len(8) + num_kv_blocks(4) +
/// gdn_len(8) + tap_len(8) + full_blake3_digest(32) = 104 bytes.
const L3_HEADER_WITHOUT_HASH_BYTES: usize = 8 + 4 + 32 + 8 + 4 + 8 + 8; // 72 bytes
const L3_FIXED_HEADER_BYTES: usize = L3_HEADER_WITHOUT_HASH_BYTES + 32; // 104 bytes
/// Fixed block header: magic(8) + valid_tokens(1) + s0_len(4) + s1_len(4) + blake3_hash(32) = 49 bytes.
const L3_BLOCK_HEADER_WITHOUT_HASH_BYTES: usize = 8 + 1 + 4 + 4; // 17 bytes
const L3_BLOCK_FIXED_HEADER_BYTES: usize = L3_BLOCK_HEADER_WITHOUT_HASH_BYTES + 32; // 49 bytes
const KV_FORMAT_TAG: &[u8] = b"k8v4+paged_idx_fp32_v3";
const ASYNC_QUEUE_CAPACITY: usize = 64;
// A count bound alone can allow many GiB of writes ahead of LRU unlinks.
const MAX_PENDING_BYTES: u64 = 4 << 30;
const SPACE_RECHECK: Duration = Duration::from_secs(30);
/// Unit of parallel manifest reads.
const READ_CHUNK_BYTES: usize = 4 << 20;

fn write_reservation(entry: &L3WriteEntry) -> u64 {
    let manifest = L3_FIXED_HEADER_BYTES + entry.gdn_state.len() + entry.tap_state.len()
        + entry.kv_blocks.len() * 33;
    entry.kv_blocks.iter().fold((manifest as u64).next_multiple_of(4096), |bytes, block| {
        let stages = match block {
            L3KvBlockInput::ExistingHash { .. } => return bytes,
            L3KvBlockInput::Raw { data, .. } => &data.stage_bytes,
            L3KvBlockInput::Shared { stage_bytes, .. } => stage_bytes.as_ref(),
        };
        let size = L3_BLOCK_FIXED_HEADER_BYTES + stages[0].len() + stages[1].len();
        bytes.saturating_add((size as u64).next_multiple_of(4096))
    })
}

#[cfg(unix)]
fn available_bytes(root: &Path) -> std::io::Result<u64> {
    let fs = rustix::fs::statvfs(root)?;
    Ok(fs.f_bavail.saturating_mul(fs.f_frsize))
}

#[cfg(not(unix))]
fn available_bytes(_: &Path) -> std::io::Result<u64> {
    Ok(u64::MAX)
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Content-addressed BLAKE3 key for L3 NVMe persistence:
/// `blake3("VEGART_L3_V3" || model_id || layout_fingerprint || kv_format || prefix_atoms)`.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct L3Key(pub [u8; 32]);

impl L3Key {
    /// Compute the exact content-addressed L3 key bound to `model_id`, `layout_fingerprint`
    /// (weights/geometry/state-size fingerprint), compile-time KV format, and `prefix_atoms`.
    pub fn compute(model_id: &str, layout_fingerprint: &str, prefix_atoms: &[PrefixAtom]) -> Self {
        let mut h = Self::new_incremental_hasher(model_id, layout_fingerprint);
        for &atom in prefix_atoms {
            Self::feed_atom(&mut h, atom);
        }
        Self(*h.finalize().as_bytes())
    }

    /// Create an incremental `blake3::Hasher` seeded with `model_id`, `layout_fingerprint`, and KV format.
    pub fn new_incremental_hasher(model_id: &str, layout_fingerprint: &str) -> blake3::Hasher {
        let mut h = blake3::Hasher::new();
        h.update(b"VEGART_L3_V3\0");
        h.update(&(model_id.len() as u64).to_le_bytes());
        h.update(model_id.as_bytes());
        h.update(&(layout_fingerprint.len() as u64).to_le_bytes());
        h.update(layout_fingerprint.as_bytes());
        h.update(&(KV_FORMAT_TAG.len() as u64).to_le_bytes());
        h.update(KV_FORMAT_TAG);
        h
    }

    /// Feed a single `PrefixAtom` (text token or multimodal image token) into an incremental hasher.
    pub fn feed_atom(h: &mut blake3::Hasher, atom: PrefixAtom) {
        match atom {
            PrefixAtom::Token(t) => {
                h.update(&[0u8]);
                h.update(&t.as_u32().to_le_bytes());
            }
            PrefixAtom::ImageToken {
                token,
                image_hash,
                image_token_index,
            } => {
                h.update(&[1u8]);
                h.update(&token.as_u32().to_le_bytes());
                h.update(image_hash.as_bytes());
                h.update(&image_token_index.to_le_bytes());
            }
        }
    }

    pub fn to_hex(&self) -> String {
        bytes_to_hex(&self.0)
    }

    pub fn from_hex(hex: &str) -> Option<Self> {
        hex_to_bytes32(hex).map(Self)
    }
}

impl std::fmt::Debug for L3Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("L3Key(redacted)")
    }
}

/// Content-addressed BLAKE3 hash of one immutable 64-token KV+idx_pooled block on L3 NVMe.
pub type L3BlockHash = [u8; 32];

/// Compute the deterministic content hash of one KV+idx_pooled block (`valid_tokens` + Stage 0/1 bytes).
pub fn compute_kv_block_hash(blk: &L3KvBlockData) -> L3BlockHash {
    compute_kv_block_hash_parts(blk.valid_tokens, &blk.stage_bytes)
}

/// [`compute_kv_block_hash`] over borrowed parts (no `L3KvBlockData` needed).
pub fn compute_kv_block_hash_parts(valid_tokens: u8, stage_bytes: &[Vec<u8>; 2]) -> L3BlockHash {
    let mut h = blake3::Hasher::new();
    h.update(&L3_BLOCK_MAGIC);
    h.update(&[valid_tokens]);
    h.update(&(stage_bytes[0].len() as u32).to_le_bytes());
    h.update(&(stage_bytes[1].len() as u32).to_le_bytes());
    h.update(&stage_bytes[0]);
    h.update(&stage_bytes[1]);
    *h.finalize().as_bytes()
}

/// One 64-token KV+idx_pooled block persisted on L3 NVMe (Stage 0 + Stage 1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L3KvBlockData {
    pub valid_tokens: u8,
    pub stage_bytes: [Vec<u8>; 2],
}

/// Shared, immutable byte payload (GDN / tap snapshots move between L2 RAM, L3 write-behind jobs
/// and restores without copying `~113 MiB` per checkpoint).
pub type L3Bytes = Arc<Vec<u8>>;

/// Incremental write input for a single KV block on L3 NVMe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum L3KvBlockInput {
    /// Freshly copied KV block bytes paired with their precomputed BLAKE3 content hash.
    Raw {
        hash: L3BlockHash,
        data: L3KvBlockData,
    },
    /// Content hash of an immutable block already durable (or pending-pinned) in `L3NvmeStore`,
    /// eliminating redundant GPU D2H transfers on multi-turn prefix checkpoints.
    ExistingHash {
        valid_tokens: u8,
        hash: L3BlockHash,
    },
    /// Block bytes shared zero-copy (an L2 RAM block or a fresh D2H copy). The writer thread
    /// computes the BLAKE3 hash, so the engine thread never hashes or copies the block.
    Shared {
        valid_tokens: u8,
        stage_bytes: Arc<[Vec<u8>; 2]>,
    },
}

impl L3KvBlockInput {
    /// Content hash when it is known before the write (`None` for `Shared`, hashed by the writer).
    #[inline]
    pub fn known_hash(&self) -> Option<L3BlockHash> {
        match self {
            Self::Raw { hash, .. } | Self::ExistingHash { hash, .. } => Some(*hash),
            Self::Shared { .. } => None,
        }
    }

    #[inline]
    pub fn valid_tokens(&self) -> u8 {
        match self {
            Self::Raw { data, .. } => data.valid_tokens,
            Self::ExistingHash { valid_tokens, .. } | Self::Shared { valid_tokens, .. } => {
                *valid_tokens
            }
        }
    }
}

/// Complete prefix checkpoint persisted on L3 NVMe (GDN + DFlash2 taps + all prefix KV blocks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L3EntryData {
    pub prefix_len: usize,
    pub gdn_state: Vec<u8>,
    pub tap_state: Vec<u8>,
    pub kv_blocks: Vec<L3KvBlockData>,
}

/// Incremental prefix checkpoint write payload mixing already-persisted block hashes and newly D2H'd blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L3WriteEntry {
    pub prefix_len: usize,
    pub gdn_state: L3Bytes,
    pub tap_state: L3Bytes,
    pub kv_blocks: Vec<L3KvBlockInput>,
}

impl From<L3EntryData> for L3WriteEntry {
    fn from(entry: L3EntryData) -> Self {
        let kv_blocks = entry
            .kv_blocks
            .into_iter()
            .map(|data| {
                let hash = compute_kv_block_hash(&data);
                L3KvBlockInput::Raw { hash, data }
            })
            .collect();
        Self {
            prefix_len: entry.prefix_len,
            gdn_state: Arc::new(entry.gdn_state),
            tap_state: Arc::new(entry.tap_state),
            kv_blocks,
        }
    }
}

impl From<&L3EntryData> for L3WriteEntry {
    fn from(entry: &L3EntryData) -> Self {
        let kv_blocks = entry
            .kv_blocks
            .iter()
            .map(|data| {
                let hash = compute_kv_block_hash(data);
                L3KvBlockInput::Raw {
                    hash,
                    data: data.clone(),
                }
            })
            .collect();
        Self {
            prefix_len: entry.prefix_len,
            gdn_state: Arc::new(entry.gdn_state.clone()),
            tap_state: Arc::new(entry.tap_state.clone()),
            kv_blocks,
        }
    }
}

/// One KV block of a restored checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L3RestoredBlock {
    /// Content hash (`None` only for a `Shared` block served from a queued write-behind job, which
    /// the writer has not hashed yet).
    pub hash: Option<L3BlockHash>,
    pub valid_tokens: u8,
    /// `None` when the block was skipped because its hash is in the caller's resident skip set.
    pub data: Option<Arc<[Vec<u8>; 2]>>,
}

/// Partial checkpoint returned when caller skips already-resident KV block hashes during restore.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L3PartialEntryData {
    pub prefix_len: usize,
    pub gdn_state: L3Bytes,
    pub tap_state: L3Bytes,
    pub kv_blocks: Vec<L3RestoredBlock>,
    /// Served from a queued write-behind job's RAM copy (no disk read, no `flush_pending`).
    pub from_pending_ram: bool,
}

/// Timing of a completed background read, excluding engine-side admission.
#[derive(Clone, Copy, Debug)]
pub struct L3ReadTiming {
    pub worker_started: Instant,
    pub worker_finished: Instant,
    /// Wall time inside file reads (including page-cache reads). Parallel reads and checks
    /// share the wall time of their phase in proportion to the time spent on each.
    pub file_io: Duration,
    pub validate_decode: Duration,
    /// Logical bytes returned by file reads, not physical SSD traffic.
    pub file_bytes: u64,
}

#[derive(Default)]
struct ReadIo {
    elapsed: Duration,
    validate_decode: Duration,
    bytes: u64,
}

impl ReadIo {
    /// Attribute the wall time of a parallel phase by the threads' shares, so
    /// that the parts never exceed the elapsed time.
    fn add_phase(&mut self, wall: Duration, io: Duration, validate: Duration, bytes: u64) {
        let total = (io + validate).as_secs_f64();
        let share = if total > 0.0 { io.as_secs_f64() / total } else { 0.0 };
        let io = wall.mul_f64(share.clamp(0.0, 1.0)).min(wall);
        self.elapsed += io;
        self.validate_decode += wall - io;
        self.bytes += bytes;
    }
}

/// Read-only hint that a verified background result has reached the actor's
/// completion queue. Admission still validates the data and live resources.
#[derive(Debug, Default)]
pub struct L3ReadReadySignal(AtomicBool);

impl L3ReadReadySignal {
    pub fn is_ready(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    fn mark_ready(&self) {
        self.0.store(true, Ordering::Release);
    }
}

/// One finished background L3 read (`L3NvmeStore::submit_read`), polled with `poll_reads`.
#[derive(Debug)]
pub struct L3ReadCompletion {
    pub ticket: u64,
    pub key: L3Key,
    /// Verified checkpoint, or `None` (missing, evicted, shape mismatch or corrupt: quarantined).
    pub data: Option<L3PartialEntryData>,
    pub timing: Option<L3ReadTiming>,
}

/// Expected payload shape validated from the 104-byte L3 header BEFORE decoding or allocating body buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct L3ExpectedShape {
    pub prefix_len: usize,
    pub num_kv_blocks: usize,
    pub gdn_len: usize,
    pub tap_len: usize,
}

#[derive(Clone, Debug)]
struct L3IndexMeta {
    path: PathBuf,
    manifest_bytes: u64,
    prefix_len: usize,
    block_hashes: Arc<[L3BlockHash]>,
    last_access: u64,
    modified: u64,
}

/// Summary telemetry for block-deduplicated `VGR3` L3 NVMe persistence.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct L3Stats {
    #[serde(default)]
    pub recency: RecencyStats,
    pub entries: usize,
    pub unique_blocks: usize,
    pub bytes_used: u64,
    pub budget_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    #[serde(default)]
    pub published_bytes: u64,
    pub dedup_block_hits: u64,
    pub async_flushes_enqueued: u64,
    pub async_flushes_dropped: u64,
    #[serde(default)]
    pub async_write_failures: u64,
    #[serde(default)]
    pub space_rejections: u64,
    #[serde(default)]
    pub reserved_write_bytes: u64,
    #[serde(default)]
    pub write_backoff: bool,
    pub evictions: u64,
    pub corrupt_quarantined: u64,
    /// Reads served from a queued write-behind job's RAM copy instead of waiting for the disk.
    #[serde(default)]
    pub pending_ram_hits: u64,
    /// Background disk reads submitted / finished / failed (`submit_read`).
    #[serde(default)]
    pub async_reads_submitted: u64,
    #[serde(default)]
    pub async_reads_completed: u64,
    #[serde(default)]
    pub async_read_failures: u64,
    /// All processed background read work, including failed and discarded reads.
    #[serde(default)]
    pub reader_file_bytes: u64,
    #[serde(default)]
    pub reader_file_io_us: u64,
    #[serde(default)]
    pub reader_validate_decode_us: u64,
    #[serde(default)]
    pub reader_work_us: u64,
    /// Background reads in flight right now.
    #[serde(default)]
    pub async_reads_inflight: usize,
    /// Write-behind jobs queued right now.
    #[serde(default)]
    pub async_writes_pending: usize,
    /// File unlinks handed to the writer thread (budget eviction and block GC) and the ones that failed.
    #[serde(default)]
    pub unlinks_offloaded: u64,
    #[serde(default)]
    pub unlink_failures: u64,
}

enum AsyncWriteJob {
    Order(Vec<u8>),
    Put { key: L3Key, entry: Arc<L3WriteEntry> },
    /// Remove files (budget eviction, block GC) on the writer thread, FIFO after earlier writes.
    Unlink { paths: Vec<PathBuf> },
    /// Acknowledged once every earlier job (writes and unlinks) has finished.
    Barrier(Sender<()>),
    Shutdown,
}

enum AsyncWriteOutcome {
    Order(std::io::Result<u64>),
    Put {
        key: L3Key,
        result: Result<WrittenManifestMeta>,
    },
    UnlinkFailed,
}

enum ReadSource {
    /// Verified read of a durable manifest and its blocks.
    Disk {
        path: PathBuf,
        expected: Option<L3ExpectedShape>,
    },
    /// Queued write-behind job: GDN/taps and new blocks come from its RAM copy, blocks it only
    /// references by hash are read from disk (they are durable before the read is submitted).
    Pending { entry: Arc<L3WriteEntry> },
}

struct ReadJob {
    ticket: u64,
    key: L3Key,
    source: ReadSource,
    skip: HashSet<L3BlockHash>,
    ready_signal: Option<Arc<L3ReadReadySignal>>,
}

struct ReadOutcome {
    ticket: u64,
    key: L3Key,
    from_pending: bool,
    result: DiskReadResult,
    timing: L3ReadTiming,
}

/// A read for a key whose write-behind job still references a block that is not durable yet;
/// dispatched once the block (or the whole job) lands.
struct WaitingRead {
    ticket: u64,
    key: L3Key,
    expected: Option<L3ExpectedShape>,
    skip: HashSet<L3BlockHash>,
    ready_signal: Option<Arc<L3ReadReadySignal>>,
}

/// Result of reading and verifying one manifest + its blocks (pure I/O, no store state).
enum DiskReadResult {
    Ok {
        prefix_len: usize,
        gdn_state: L3Bytes,
        tap_state: L3Bytes,
        kv_blocks: Vec<L3RestoredBlock>,
    },
    /// Manifest file missing (evicted or removed): drop the index entry.
    Missing,
    /// Header shape does not match the expected backend shape, or the manifest is corrupt.
    Corrupt(String),
    /// A referenced block is missing or corrupt.
    CorruptBlock {
        hash: L3BlockHash,
        error: String,
    },
}

struct WrittenManifestMeta {
    modified: u64,
    path: PathBuf,
    manifest_bytes: u64,
    prefix_len: usize,
    blocks: Vec<(L3BlockHash, u64)>,
    dedup_hits: u64,
    new_block_bytes: u64,
}

/// Block-deduplicated (`VGR3`) content-addressed (`blake3`) crash-safe L3 NVMe persistence store
/// with bounded async write-behind flushing and fast startup index scan.
///
/// Layout:
/// - `blocks/<hh>/<block_hash>.blk`: immutable deduplicated 64-token KV+idx_pooled blocks (written once).
/// - `entries/<hh>/<entry_key>.vgr`: compact manifests containing GDN + taps + 33-byte block refs,
///   published atomically ONLY AFTER all referenced `.blk` files are durable on disk.
pub struct L3NvmeStore {
    root_dir: PathBuf,
    /// Reads and verifies restores. Shared with the reader thread.
    read_pool: Arc<rayon::ThreadPool>,
    budget_bytes: u64,
    bytes_used: u64,
    tick: u64,
    index: HashMap<L3Key, L3IndexMeta>,
    /// `block_hash -> (manifest_refcount, block_file_bytes)`
    block_refcounts: HashMap<L3BlockHash, (usize, u64)>,
    prefix_len_counts: HashMap<usize, usize>,
    known_prefix_lengths: BTreeSet<usize>,
    stats: L3Stats,
    recency: recency::Recency,
    shadows: Option<[shadow::Shadow; 4]>,
    /// `block_refcounts` entries with a non-zero manifest refcount (kept for `O(1)` stats).
    live_blocks: usize,
    /// `(last_access, key)` for every indexed manifest: `O(log n)` LRU budget eviction.
    lru: BTreeSet<(u64, L3Key)>,
    /// Keys currently queued for async write-behind, with the job's shared RAM copy (served
    /// directly by restores instead of waiting for the queue to drain).
    pending_async: HashMap<L3Key, Arc<L3WriteEntry>>,
    /// Per-block refcounts held by queued/in-flight async write jobs so concurrent budget
    /// eviction can NEVER unlink a `.blk` file that an in-flight job is deduplicating against.
    pending_block_pins: HashMap<L3BlockHash, usize>,
    /// Exact block hashes pinned by each in-flight async key (released upon job completion).
    pending_job_blocks: HashMap<L3Key, Vec<L3BlockHash>>,
    /// Blocks whose manifest refcount reached `0` while async writes were in flight; unlinked
    /// safely only once `pending_async` drains empty (100% race-free against worker dedup!).
    deferred_gc_blocks: HashSet<L3BlockHash>,
    /// Total disk bytes of blocks waiting in `deferred_gc_blocks`.
    deferred_gc_bytes: u64,
    retry_after: Option<Instant>,
    async_tx: Option<Sender<AsyncWriteJob>>,
    async_rx: Receiver<AsyncWriteOutcome>,
    worker_handle: Option<JoinHandle<()>>,
    /// Keys with a background read in flight: never evicted, and no block GC while any read runs.
    inflight_reads: HashMap<L3Key, usize>,
    next_read_ticket: u64,
    read_tx: Option<Sender<ReadJob>>,
    read_rx: Receiver<ReadOutcome>,
    reader_handle: Option<JoinHandle<()>>,
    waiting_reads: Vec<WaitingRead>,
    /// Reads resolved without the reader thread (miss after a failed write), returned by `poll_reads`.
    finished_reads: Vec<L3ReadCompletion>,
    /// In-flight tickets whose result is dropped on arrival.
    cancelled_reads: HashSet<u64>,
    /// Test hook: delay applied by the reader thread before each read (nanoseconds).
    read_delay_ns: Arc<AtomicU64>,
    /// Test hook: delay applied by the writer thread before each queued write (nanoseconds).
    write_delay_ns: Arc<AtomicU64>,
}

impl std::fmt::Debug for L3NvmeStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L3NvmeStore")
            .field("root_dir", &self.root_dir)
            .field("entries", &self.index.len())
            .field("unique_blocks", &self.block_refcounts.len())
            .field("bytes_used", &self.bytes_used)
            .field("pending_async", &self.pending_async.len())
            .finish()
    }
}

impl Drop for L3NvmeStore {
    fn drop(&mut self) {
        self.flush_pending();
        if let Some(tx) = self.async_tx.take() {
            let _ = tx.send(AsyncWriteJob::Shutdown);
        }
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        self.poll_async_completions();
        // Dropping the sender ends the reader loop once queued reads finish.
        self.read_tx.take();
        if let Some(handle) = self.reader_handle.take() {
            let _ = handle.join();
        }
    }
}

impl L3NvmeStore {
    /// Open or create a block-deduplicated `VGR3` L3 NVMe store directory, scanning existing
    /// `.vgr` manifests into memory, garbage-collecting orphaned `.blk` blobs, and starting
    /// the bounded background write-behind flusher thread.
    pub fn open(root_dir: impl Into<PathBuf>, budget_bytes: u64) -> Result<Self> {
        Self::open_with_threads(root_dir, budget_bytes, 1)
    }

    /// [`Self::open`] with `io_threads` workers for each of reading and writing one checkpoint.
    pub fn open_with_threads(
        root_dir: impl Into<PathBuf>,
        budget_bytes: u64,
        io_threads: usize,
    ) -> Result<Self> {
        let root_dir = root_dir.into();
        let io_threads = io_threads.max(1);
        let read_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(io_threads)
            .thread_name(|i| format!("vegart-l3-read-{i}"))
            .build()
            .map_err(|e| VegaError::Cache(format!("failed to spawn L3 read workers: {e}")))?;
        let read_pool = Arc::new(read_pool);
        fs::create_dir_all(root_dir.join("entries"))?;
        fs::create_dir_all(root_dir.join("blocks"))?;

        // Unbounded channel: the write-behind bound (`ASYNC_QUEUE_CAPACITY` queued puts) is
        // enforced by `pending_async.len()`, so unlink jobs can always queue behind earlier writes.
        let (job_tx, job_rx) = mpsc::channel::<AsyncWriteJob>();
        let (res_tx, res_rx) = mpsc::channel::<AsyncWriteOutcome>();
        let worker_root = root_dir.clone();
        let write_delay_ns = Arc::new(AtomicU64::new(0));
        let writer_delay = Arc::clone(&write_delay_ns);
        let worker_handle = thread::Builder::new()
            .name("vegart-l3-flusher".to_string())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    match job {
                        AsyncWriteJob::Order(bytes) => {
                            let _ = res_tx.send(AsyncWriteOutcome::Order(recency::save(&worker_root, bytes)));
                        }
                        AsyncWriteJob::Put { key, entry } => {
                            let delay = writer_delay.load(Ordering::Relaxed);
                            if delay > 0 {
                                thread::sleep(Duration::from_nanos(delay));
                            }
                            let result = write_vgr3_to_disk(&worker_root, key, &entry, io_threads);
                            let _ = res_tx.send(AsyncWriteOutcome::Put { key, result });
                        }
                        AsyncWriteJob::Unlink { paths } => {
                            for path in paths {
                                match fs::remove_file(&path) {
                                    Ok(()) => {}
                                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                                    Err(_) => {
                                        let _ = res_tx.send(AsyncWriteOutcome::UnlinkFailed);
                                    }
                                }
                            }
                        }
                        AsyncWriteJob::Barrier(ack) => {
                            let _ = ack.send(());
                        }
                        AsyncWriteJob::Shutdown => break,
                    }
                }
            })
            .map_err(|e| VegaError::Cache(format!("failed to spawn L3 async flusher: {e}")))?;

        let (read_job_tx, read_job_rx) = mpsc::channel::<ReadJob>();
        let (read_res_tx, read_res_rx) = mpsc::channel::<ReadOutcome>();
        let reader_root = root_dir.clone();
        let reader_pool = Arc::clone(&read_pool);
        let read_delay_ns = Arc::new(AtomicU64::new(0));
        let reader_delay = Arc::clone(&read_delay_ns);
        let reader_handle = thread::Builder::new()
            .name("vegart-l3-reader".to_string())
            .spawn(move || {
                while let Ok(job) = read_job_rx.recv() {
                    let worker_started = Instant::now();
                    let mut io = ReadIo::default();
                    let delay = reader_delay.load(Ordering::Relaxed);
                    if delay > 0 {
                        thread::sleep(Duration::from_nanos(delay));
                    }
                    let (from_pending, result) = match &job.source {
                        ReadSource::Disk { path, expected } => (
                            false,
                            reader_pool.install(|| {
                                read_entry_from_disk(&reader_root, &job.key, path, *expected, &job.skip, &mut io)
                            }),
                        ),
                        ReadSource::Pending { entry } => (
                            true,
                            reader_pool.install(|| build_partial_from_pending(&reader_root, entry, &job.skip, &mut io)),
                        ),
                    };
                    let verified = matches!(&result, DiskReadResult::Ok { .. });
                    if read_res_tx
                        .send(ReadOutcome {
                            ticket: job.ticket,
                            key: job.key,
                            from_pending,
                            result,
                            timing: L3ReadTiming {
                                worker_started,
                                worker_finished: Instant::now(),
                                file_io: io.elapsed,
                                validate_decode: io.validate_decode,
                                file_bytes: io.bytes,
                            },
                        })
                        .is_err()
                    {
                        break;
                    }
                    // Publish only after the verified outcome is available to
                    // the actor. A failed read follows the normal fallback path.
                    if verified && let Some(signal) = job.ready_signal {
                        signal.mark_ready();
                    }
                }
            })
            .map_err(|e| VegaError::Cache(format!("failed to spawn L3 async reader: {e}")))?;

        let mut store = Self {
            root_dir,
            read_pool,
            budget_bytes,
            bytes_used: 0,
            tick: 0,
            index: HashMap::new(),
            block_refcounts: HashMap::new(),
            prefix_len_counts: HashMap::new(),
            known_prefix_lengths: BTreeSet::new(),
            recency: recency::Recency::default(),
            shadows: None,
            stats: L3Stats {
                budget_bytes,
                ..L3Stats::default()
            },
            live_blocks: 0,
            lru: BTreeSet::new(),
            pending_async: HashMap::new(),
            pending_block_pins: HashMap::new(),
            pending_job_blocks: HashMap::new(),
            deferred_gc_blocks: HashSet::new(),
            deferred_gc_bytes: 0,
            retry_after: None,
            async_tx: Some(job_tx),
            async_rx: res_rx,
            worker_handle: Some(worker_handle),
            inflight_reads: HashMap::new(),
            next_read_ticket: 1,
            read_tx: Some(read_job_tx),
            read_rx: read_res_rx,
            reader_handle: Some(reader_handle),
            waiting_reads: Vec::new(),
            finished_reads: Vec::new(),
            cancelled_reads: HashSet::new(),
            read_delay_ns,
            write_delay_ns,
        };

        store.scan_startup_index()?;
        store.recover_order();
        store.enforce_budget()?;
        Ok(store)
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn known_prefix_lengths(&self) -> &BTreeSet<usize> {
        &self.known_prefix_lengths
    }

    /// Read-only admission hint. Do not poll completions, touch recency, probe
    /// the filesystem or count a hit. Only already published keys qualify.
    pub(crate) fn has_published_prefix(
        &self, model: &str, layout: &str, atoms: &[PrefixAtom], minimum: usize,
    ) -> bool {
        if minimum == 0 || minimum > atoms.len() {
            return false;
        }
        let mut lengths = self.known_prefix_lengths.range(minimum..=atoms.len());
        let Some(&first) = lengths.next() else { return false };
        let mut next = first;
        let mut hash = L3Key::new_incremental_hasher(model, layout);
        for (i, &atom) in atoms.iter().enumerate() {
            L3Key::feed_atom(&mut hash, atom);
            if i + 1 == next {
                let key = L3Key(*hash.finalize().as_bytes());
                if self.index.contains_key(&key) {
                    return true;
                }
                let Some(&length) = lengths.next() else { break };
                next = length;
            }
        }
        false
    }

    pub fn contains(&self, key: &L3Key) -> bool {
        self.index.contains_key(key) || self.pending_async.contains_key(key)
    }

    /// Returns `true` if `hash` is currently durable on disk (even if awaiting deferred GC)
    /// OR pinned by an in-flight async write-behind job that will persist it FIFO before any
    /// newly queued manifest referencing `hash`.
    pub fn has_block_available(&self, hash: &L3BlockHash) -> bool {
        self.block_refcounts.contains_key(hash) || self.pending_block_pins.contains_key(hash)
    }

    pub fn stats(&self) -> L3Stats {
        let mut s = self.stats;
        s.entries = self.index.len();
        s.unique_blocks = self.live_blocks;
        s.bytes_used = self.bytes_used;
        s.budget_bytes = self.budget_bytes;
        s.async_reads_inflight = self.reads_in_flight();
        s.async_writes_pending = self.pending_async.len();
        s.write_backoff = self.in_backoff();
        s
    }

    /// Background reads submitted and not yet returned by `poll_reads`.
    pub fn reads_in_flight(&self) -> usize {
        self.inflight_reads.values().sum::<usize>()
            + self.waiting_reads.len()
            + self.finished_reads.len()
    }

    /// Test hook: make the reader thread sleep before every read (simulates a slow NVMe).
    #[doc(hidden)]
    pub fn set_read_delay_for_tests(&self, delay: Duration) {
        self.read_delay_ns
            .store(delay.as_nanos().min(u128::from(u64::MAX)) as u64, Ordering::Relaxed);
    }

    /// Test hook: change the disk budget (enforced from the next write on).
    #[doc(hidden)]
    pub fn set_budget_for_tests(&mut self, budget_bytes: u64) {
        self.budget_bytes = budget_bytes;
        let _ = self.enforce_budget();
    }

    /// Test hook: make the writer thread sleep before every queued write (simulates a busy disk).
    #[doc(hidden)]
    pub fn set_write_delay_for_tests(&self, delay: Duration) {
        self.write_delay_ns
            .store(delay.as_nanos().min(u128::from(u64::MAX)) as u64, Ordering::Relaxed);
    }

    /// Recount every incrementally maintained counter and index (tests and debug audits).
    pub fn audit(&self) -> Result<()> {
        let live = self.block_refcounts.values().filter(|&&(rc, _)| rc > 0).count();
        if live != self.live_blocks {
            return Err(VegaError::Cache(format!(
                "L3 live block counter drifted: counted {live}, kept {}",
                self.live_blocks
            )));
        }
        if self.lru.len() != self.index.len()
            || self
                .index
                .iter()
                .any(|(k, m)| !self.lru.contains(&(m.last_access, *k)))
        {
            return Err(VegaError::Cache("L3 LRU index out of sync with the manifest index".into()));
        }
        let mut refs: HashMap<L3BlockHash, usize> = HashMap::new();
        for m in self.index.values() {
            for h in m.block_hashes.iter() {
                *refs.entry(*h).or_insert(0) += 1;
            }
        }
        for (h, &(rc, _)) in &self.block_refcounts {
            if refs.get(h).copied().unwrap_or(0) != rc {
                return Err(VegaError::Cache(format!(
                    "L3 block refcount {rc} does not match its manifests"
                )));
            }
        }
        Ok(())
    }

    /// Non-blocking drain of completed async write-behind jobs into the live index.
    pub fn poll_async_completions(&mut self) {
        while let Ok(outcome) = self.async_rx.try_recv() {
            self.apply_async_outcome(outcome);
        }
        self.maybe_drain_deferred_gc();
        self.checkpoint_order(false);
    }

    /// Block until all queued async write-behind jobs (and queued unlinks) are durable on disk
    /// and indexed. Only for shutdown, the synchronous `put_dedup` and tests: the engine never
    /// calls it on the request path.
    pub fn flush_pending(&mut self) {
        self.drain_writes();
        if self.recency.dirty {
            self.checkpoint_order(true);
            self.wait_writer_idle();
        }
    }

    fn drain_writes(&mut self) {
        self.poll_async_completions();
        while !self.pending_async.is_empty() {
            match self.async_rx.recv() {
                Ok(outcome) => self.apply_async_outcome(outcome),
                Err(_) => {
                    self.pending_async.clear();
                    self.pending_block_pins.clear();
                    self.pending_job_blocks.clear();
                    break;
                }
            }
        }
        self.maybe_drain_deferred_gc();
        self.wait_writer_idle();
    }

    /// Wait until the writer thread has finished every job queued so far (writes and unlinks).
    fn wait_writer_idle(&mut self) {
        let Some(tx) = &self.async_tx else { return };
        let (ack_tx, ack_rx) = mpsc::channel();
        if tx.send(AsyncWriteJob::Barrier(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
        while let Ok(outcome) = self.async_rx.try_recv() {
            self.apply_async_outcome(outcome);
        }
    }

    /// Wait (blocking) until `key`'s queued write-behind job has finished.
    fn wait_for_key(&mut self, key: &L3Key) {
        while self.pending_async.contains_key(key) {
            match self.async_rx.recv() {
                Ok(outcome) => self.apply_async_outcome(outcome),
                Err(_) => {
                    self.pending_async.clear();
                    self.pending_block_pins.clear();
                    self.pending_job_blocks.clear();
                    break;
                }
            }
        }
    }

    fn apply_async_outcome(&mut self, outcome: AsyncWriteOutcome) {
        match outcome {
            AsyncWriteOutcome::Order(result) => self.saved_order(result),
            AsyncWriteOutcome::Put { key, result } => self.apply_put_outcome(key, result),
            AsyncWriteOutcome::UnlinkFailed => {
                self.stats.unlink_failures += 1;
                tracing::warn!(
                    "background L3 unlink failed; the file is collected at the next startup scan"
                );
            }
        }
    }

    fn apply_put_outcome(&mut self, key: L3Key, result: Result<WrittenManifestMeta>) {
        if let Some(entry) = self.pending_async.remove(&key) {
            self.stats.reserved_write_bytes -= write_reservation(&entry);
        }
        let pinned_hashes = self.pending_job_blocks.remove(&key).unwrap_or_default();
        match result {
            Ok(meta) => {
                // Record manifest FIRST so any re-referenced deferred block transitions rc: 0 -> 1
                // BEFORE we drop `pending_block_pins` or drain deferred GC!
                self.record_written_manifest(key, meta);
            }
            Err(e) => {
                self.stats.async_write_failures += 1;
                if matches!(&e, VegaError::Io(_)) {
                    self.retry_after = Some(Instant::now() + SPACE_RECHECK);
                }
                tracing::warn!(error = %e, "async L3 write failed");
            }
        }
        for h in pinned_hashes {
            if let Some(cnt) = self.pending_block_pins.get_mut(&h) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.pending_block_pins.remove(&h);
                }
            }
        }
        self.maybe_drain_deferred_gc();
        let _ = self.enforce_budget();
        self.maybe_drain_deferred_gc();
    }

    /// Block GC must wait while any write job (which may dedup against an existing `.blk`) or any
    /// background read (which may be reading one) is in flight.
    fn block_gc_blocked(&self) -> bool {
        !self.pending_async.is_empty() || !self.inflight_reads.is_empty()
    }

    fn maybe_drain_deferred_gc(&mut self) {
        if !self.deferred_gc_blocks.is_empty() && !self.block_gc_blocked() {
            self.drain_deferred_gc_blocks();
        }
    }

    /// Find all persisted prefixes in L3 NVMe matching `atoms` (with `len > min_len`),
    /// sorted from longest to shortest, in one `O(atoms.len())` incremental BLAKE3 pass.
    pub fn find_matching_prefixes_desc(
        &mut self,
        model_id: &str,
        layout_fingerprint: &str,
        atoms: &[PrefixAtom],
        min_len: usize,
    ) -> Vec<(usize, L3Key)> {
        self.poll_async_completions();
        if min_len >= atoms.len() {
            return Vec::new();
        }
        // If any queued async write has a prefix length > min_len && <= atoms.len(), include it too.
        let mut candidate_lens: BTreeSet<usize> = self
            .known_prefix_lengths
            .range((min_len + 1)..=atoms.len())
            .copied()
            .collect();
        for entry in self.pending_async.values() {
            let plen = entry.prefix_len;
            if plen > min_len && plen <= atoms.len() {
                candidate_lens.insert(plen);
            }
        }
        if candidate_lens.is_empty() {
            return Vec::new();
        }
        let candidates: Vec<usize> = candidate_lens.into_iter().collect();

        let mut hasher = L3Key::new_incremental_hasher(model_id, layout_fingerprint);
        let mut matches = Vec::new();
        let mut next_cand_idx = 0usize;

        for (i, &atom) in atoms.iter().enumerate() {
            L3Key::feed_atom(&mut hasher, atom);
            let cur_len = i + 1;
            if cur_len == candidates[next_cand_idx] {
                let key = L3Key(*hasher.finalize().as_bytes());
                if self.index.contains_key(&key) || self.pending_async.contains_key(&key) {
                    matches.push((cur_len, key));
                }
                next_cand_idx += 1;
                if next_cand_idx >= candidates.len() {
                    break;
                }
            }
        }
        matches.reverse();
        matches
    }

    /// Find the longest persisted prefix in L3 NVMe matching `atoms` (with `len > min_len`).
    pub fn find_longest_prefix(
        &mut self,
        model_id: &str,
        layout_fingerprint: &str,
        atoms: &[PrefixAtom],
        min_len: usize,
    ) -> Option<(usize, L3Key)> {
        self.find_matching_prefixes_desc(model_id, layout_fingerprint, atoms, min_len)
            .into_iter()
            .next()
    }

    /// Enqueue a checkpoint for non-blocking background write-behind persistence on L3 NVMe.
    /// Returns `true` if queued, `false` if the bounded async queue was full (non-blocking drop).
    pub fn put_async(&mut self, key: L3Key, entry: L3EntryData) -> bool {
        self.put_async_dedup(key, L3WriteEntry::from(entry))
    }

    fn in_backoff(&self) -> bool {
        self.retry_after.is_some_and(|until| Instant::now() < until)
    }

    /// Avoid copying GPU data for a write that cannot be queued.
    pub(crate) fn accepting_writes(&self) -> bool {
        !self.in_backoff() && self.pending_async.len() < ASYNC_QUEUE_CAPACITY
            && self.stats.reserved_write_bytes < MAX_PENDING_BYTES
    }

    fn reserve_space(&mut self, size: u64) -> bool {
        if self.in_backoff() {
            self.stats.space_rejections += 1;
            return false;
        }
        let required = self.stats.reserved_write_bytes.saturating_add(size);
        if required > MAX_PENDING_BYTES && !self.pending_async.is_empty() {
            return false;
        }
        // Exclude privileged blocks. Never count queued unlinks as available space.
        let margin = (self.budget_bytes / 16).min(1 << 30);
        let free = available_bytes(&self.root_dir).unwrap_or(0);
        if free < required.saturating_add(margin) {
            self.stats.space_rejections += 1;
            self.retry_after = Some(Instant::now() + SPACE_RECHECK);
            tracing::warn!(free, required, margin, "pausing L3 writes due to low free space");
            return false;
        }
        true
    }

    /// Enqueue an incremental block-deduplicated checkpoint for non-blocking background persistence.
    ///
    /// Pins every referenced `L3BlockHash` BEFORE sending to the worker thread so concurrent
    /// budget evictions can NEVER unlink a `.blk` file needed by this or any other in-flight job.
    /// The job's payload stays shared with `pending_async`, so a restore of a queued key is
    /// served from RAM instead of waiting for the queue to drain.
    pub fn put_async_dedup(&mut self, key: L3Key, entry: L3WriteEntry) -> bool {
        self.poll_async_completions();
        if self.contains(&key) {
            return true;
        }
        // Verify every `ExistingHash` is currently backed by a durable or pending block.
        for blk in &entry.kv_blocks {
            if let L3KvBlockInput::ExistingHash { hash, .. } = blk {
                if !self.has_block_available(hash) {
                    return false;
                }
            }
        }
        let reservation = write_reservation(&entry);
        if self.pending_async.len() >= ASYNC_QUEUE_CAPACITY || !self.reserve_space(reservation) {
            self.stats.async_flushes_dropped += 1;
            return false;
        }
        let Some(tx) = &self.async_tx else {
            return false;
        };
        let entry = Arc::new(entry);
        if tx
            .send(AsyncWriteJob::Put {
                key,
                entry: Arc::clone(&entry),
            })
            .is_err()
        {
            self.stats.async_flushes_dropped += 1;
            return false;
        }
        // `Shared` blocks need no pin: no `.blk` unlink is queued while any write is pending, and
        // earlier unlinks run before this job (FIFO), so the writer sees the true file state.
        let pinned_hashes: Vec<L3BlockHash> = entry
            .kv_blocks
            .iter()
            .filter_map(L3KvBlockInput::known_hash)
            .collect();
        for &h in &pinned_hashes {
            *self.pending_block_pins.entry(h).or_insert(0) += 1;
        }
        self.pending_job_blocks.insert(key, pinned_hashes);
        self.stats.reserved_write_bytes += reservation;
        self.pending_async.insert(key, entry);
        self.stats.async_flushes_enqueued += 1;
        true
    }

    /// Synchronously & atomically persist a block-deduplicated `VGR3` checkpoint to L3 NVMe.
    pub fn put(&mut self, key: L3Key, entry: &L3EntryData) -> Result<()> {
        let write_entry = L3WriteEntry::from(entry);
        self.put_dedup(key, &write_entry)
    }

    /// Synchronously & atomically persist an incremental `VGR3` checkpoint to L3 NVMe.
    pub fn put_dedup(&mut self, key: L3Key, entry: &L3WriteEntry) -> Result<()> {
        self.drain_writes();

        // Estimate incremental disk footprint against total budget before writing
        let est_manifest = (L3_FIXED_HEADER_BYTES
            + entry.gdn_state.len()
            + entry.tap_state.len()
            + entry.kv_blocks.len() * 33) as u64;
        let est_new_blocks: u64 = entry
            .kv_blocks
            .iter()
            .map(|b| match b {
                L3KvBlockInput::Raw { data, .. } => (L3_BLOCK_FIXED_HEADER_BYTES
                    + data.stage_bytes[0].len()
                    + data.stage_bytes[1].len())
                    as u64,
                L3KvBlockInput::Shared { stage_bytes, .. } => (L3_BLOCK_FIXED_HEADER_BYTES
                    + stage_bytes[0].len()
                    + stage_bytes[1].len())
                    as u64,
                L3KvBlockInput::ExistingHash { .. } => 0u64,
            })
            .sum();
        if self.budget_bytes > 0 && est_manifest > self.budget_bytes {
            return Err(VegaError::CapacityExhausted(format!(
                "L3 manifest ({est_manifest} B) exceeds total NVMe budget ({} B)",
                self.budget_bytes
            )));
        }
        if self.budget_bytes > 0
            && est_manifest + est_new_blocks > self.budget_bytes
            && self.block_refcounts.is_empty()
        {
            return Err(VegaError::CapacityExhausted(format!(
                "L3 entry ({} B) exceeds total NVMe budget ({} B)",
                est_manifest + est_new_blocks,
                self.budget_bytes
            )));
        }

        let meta = write_vgr3_to_disk(&self.root_dir, key, entry, self.read_pool.current_num_threads())?;
        self.record_written_manifest(key, meta);
        self.enforce_budget()?;
        Ok(())
    }

    fn record_written_manifest(&mut self, key: L3Key, meta: WrittenManifestMeta) {
        if let Some(old) = self.remove_entry_from_index(&key) {
            self.release_block_refs(&old.block_hashes);
        }
        let mut block_hashes = Vec::with_capacity(meta.blocks.len());
        for (bhash, bsize) in meta.blocks {
            block_hashes.push(bhash);
            match self.block_refcounts.get_mut(&bhash) {
                Some((rc, prev_size)) => {
                    if *rc == 0 {
                        if self.deferred_gc_blocks.remove(&bhash) {
                            self.deferred_gc_bytes =
                                self.deferred_gc_bytes.saturating_sub(*prev_size);
                        }
                        self.live_blocks += 1;
                    }
                    *rc += 1;
                }
                None => {
                    self.block_refcounts.insert(bhash, (1, bsize));
                    self.bytes_used += bsize;
                    self.live_blocks += 1;
                }
            }
        }
        self.bytes_used += meta.manifest_bytes;
        self.inc_prefix_len(meta.prefix_len);
        self.insert_index(
            key,
            meta.path,
            meta.modified,
            meta.manifest_bytes,
            meta.prefix_len,
            block_hashes,
        );
        self.recency.dirty = true;
        for model in self.shadows.iter_mut().flatten() {
            model.publish(key, &self.index[&key], &self.block_refcounts, false);
        }
        self.stats.published_bytes += meta.manifest_bytes + meta.new_block_bytes;
        self.stats.writes += 1;
        self.stats.dedup_block_hits += meta.dedup_hits;
    }

    fn insert_index(
        &mut self,
        key: L3Key,
        path: PathBuf,
        modified: u64,
        manifest_bytes: u64,
        prefix_len: usize,
        block_hashes: Vec<L3BlockHash>,
    ) {
        self.tick += 1;
        let last_access = self.tick;
        if let Some(prev) = self.index.insert(
            key,
            L3IndexMeta {
                path,
                manifest_bytes,
                prefix_len,
                block_hashes: block_hashes.into(),
                last_access,
                modified,
            },
        ) {
            self.lru.remove(&(prev.last_access, key));
        }
        self.lru.insert((last_access, key));
    }

    /// Mark `key` as most recently used.
    fn touch(&mut self, key: &L3Key) {
        if let Some(meta) = self.index.get_mut(key) {
            if meta.last_access == self.tick {
                return;
            }
            self.recency.dirty = true;
            self.lru.remove(&(meta.last_access, *key));
            self.tick += 1;
            meta.last_access = self.tick;
            self.lru.insert((self.tick, *key));
        }
    }

    /// `true` when every block of the queued job that is only referenced by hash (and not in
    /// `skip`) is durable on disk, so the job can be served from RAM + disk without waiting.
    fn pending_entry_resolvable(&self, entry: &L3WriteEntry, skip: &HashSet<L3BlockHash>) -> bool {
        entry.kv_blocks.iter().all(|b| match b {
            L3KvBlockInput::ExistingHash { hash, .. } => {
                skip.contains(hash) || self.block_refcounts.contains_key(hash)
            }
            L3KvBlockInput::Raw { .. } | L3KvBlockInput::Shared { .. } => true,
        })
    }

    /// Read and cryptographically (`blake3`) verify a persisted `VGR3` L3 NVMe checkpoint,
    /// optionally skipping disk reads for any KV block whose `L3BlockHash` is in `skip_blocks`.
    ///
    /// A key still queued for write-behind is served from the job's RAM copy (no
    /// `flush_pending`); only if it references a block that is itself still queued does this
    /// wait, and then only for that key's job.
    pub fn get_checked_with_skip(
        &mut self,
        key: &L3Key,
        expected: Option<L3ExpectedShape>,
        skip_blocks: &HashSet<L3BlockHash>,
    ) -> Result<Option<L3PartialEntryData>> {
        let data = self.read_for_restore(key, expected, skip_blocks)?;
        if let Some(partial) = &data {
            self.commit_read(key, partial.from_pending_ram);
        }
        Ok(data)
    }

    pub(crate) fn read_for_restore(
        &mut self,
        key: &L3Key,
        expected: Option<L3ExpectedShape>,
        skip_blocks: &HashSet<L3BlockHash>,
    ) -> Result<Option<L3PartialEntryData>> {
        self.poll_async_completions();
        if let Some(entry) = self.pending_async.get(key).cloned() {
            if !pending_shape_matches(&entry, expected) {
                self.stats.misses += 1;
                return Ok(None);
            }
            if self.pending_entry_resolvable(&entry, skip_blocks) {
                let result = self.read_pool.install(|| {
                    build_partial_from_pending(&self.root_dir, &entry, skip_blocks, &mut ReadIo::default())
                });
                return Ok(self.finish_read(key, result, true));
            }
            self.wait_for_key(key);
        }

        let Some(path) = self.index.get(key).map(|m| m.path.clone()) else {
            self.stats.misses += 1;
            return Ok(None);
        };
        let result = self.read_pool.install(|| {
            read_entry_from_disk(&self.root_dir, key, &path, expected, skip_blocks, &mut ReadIo::default())
        });
        Ok(self.finish_read(key, result, false))
    }

    fn commit_read(&mut self, key: &L3Key, pending: bool) {
        self.touch(key);
        self.stats.hits += 1;
        self.stats.pending_ram_hits += u64::from(pending);
    }

    pub(crate) fn commit_restore(&mut self, key: &L3Key, pending: bool, gain: usize, elapsed: Duration) {
        self.commit_read(key, pending);
        if !pending {
            for model in self.shadows.iter_mut().flatten() {
                model.reuse(key, Some((gain, elapsed)));
            }
        }
    }

    pub(crate) fn track_length(&self, len: usize) -> bool {
        self.shadows.is_some() || self.known_prefix_lengths.contains(&len)
    }

    pub(crate) fn memory_hit(&mut self, key: &L3Key) {
        if self.index.contains_key(key) {
            self.touch(key);
            self.stats.recency.memory_touches += 1;
        }
        for model in self.shadows.iter_mut().flatten() {
            model.reuse(key, None);
        }
    }

    /// Verified reads are only credited once the caller accepts the result.
    fn finish_read(
        &mut self,
        key: &L3Key,
        result: DiskReadResult,
        from_pending: bool,
    ) -> Option<L3PartialEntryData> {
        match result {
            DiskReadResult::Ok {
                prefix_len,
                gdn_state,
                tap_state,
                kv_blocks,
            } => {
                Some(L3PartialEntryData {
                    prefix_len,
                    gdn_state,
                    tap_state,
                    kv_blocks,
                    from_pending_ram: from_pending,
                })
            }
            DiskReadResult::Missing => {
                if !from_pending {
                    for model in self.shadows.iter_mut().flatten() {
                        model.remove(key);
                    }
                    if let Some(old) = self.remove_entry_from_index(key) {
                        self.release_block_refs(&old.block_hashes);
                    }
                }
                self.stats.misses += 1;
                None
            }
            DiskReadResult::Corrupt(err) => {
                tracing::warn!(
                    error = %err,
                    "corrupt or mismatched VGR3 L3 manifest detected; quarantining"
                );
                if !from_pending {
                    self.quarantine(key);
                }
                self.stats.misses += 1;
                None
            }
            DiskReadResult::CorruptBlock { hash, error } => {
                tracing::warn!(
                    error = %error,
                    "missing or corrupt VGR3 L3 block detected; quarantining manifest"
                );
                if !self.block_gc_blocked() && !self.pending_block_pins.contains_key(&hash) {
                    self.queue_unlink(block_path(&self.root_dir, &hash));
                }
                if !from_pending {
                    self.quarantine(key);
                }
                self.stats.misses += 1;
                None
            }
        }
    }

    /// Start a background read of `key` on the L3 reader thread (never blocks the caller).
    /// Returns a ticket whose result `poll_reads` reports, or `None` when `key` is not in L3.
    /// Keys still queued for write-behind are served from the job's RAM copy.
    pub fn submit_read(
        &mut self,
        key: L3Key,
        expected: Option<L3ExpectedShape>,
        skip: HashSet<L3BlockHash>,
    ) -> Option<u64> {
        self.submit_read_with_signal(key, expected, skip, None)
    }

    pub(crate) fn submit_read_with_signal(
        &mut self,
        key: L3Key,
        expected: Option<L3ExpectedShape>,
        skip: HashSet<L3BlockHash>,
        ready_signal: Option<Arc<L3ReadReadySignal>>,
    ) -> Option<u64> {
        self.poll_async_completions();
        if !self.pending_async.contains_key(&key) && !self.index.contains_key(&key) {
            self.stats.misses += 1;
            return None;
        }
        let ticket = self.next_read_ticket;
        self.next_read_ticket += 1;
        self.stats.async_reads_submitted += 1;
        self.waiting_reads.push(WaitingRead {
            ticket,
            key,
            expected,
            skip,
            ready_signal,
        });
        self.dispatch_waiting_reads();
        Some(ticket)
    }

    /// Drop the result of an in-flight read (its data is freed on arrival).
    pub fn cancel_read(&mut self, ticket: u64) {
        if let Some(pos) = self.waiting_reads.iter().position(|w| w.ticket == ticket) {
            self.waiting_reads.swap_remove(pos);
            return;
        }
        if let Some(pos) = self.finished_reads.iter().position(|r| r.ticket == ticket) {
            self.finished_reads.swap_remove(pos);
            return;
        }
        self.cancelled_reads.insert(ticket);
    }

    fn dispatch_waiting_reads(&mut self) {
        if self.waiting_reads.is_empty() {
            return;
        }
        let waiting = std::mem::take(&mut self.waiting_reads);
        for w in waiting {
            if let Some(entry) = self.pending_async.get(&w.key).cloned() {
                if !pending_shape_matches(&entry, w.expected) {
                    self.stats.misses += 1;
                    self.finished_reads.push(L3ReadCompletion {
                        ticket: w.ticket,
                        key: w.key,
                        data: None,
                        timing: None,
                    });
                } else if self.pending_entry_resolvable(&entry, &w.skip) {
                    self.send_read(ReadJob {
                        ticket: w.ticket,
                        key: w.key,
                        source: ReadSource::Pending { entry },
                        skip: w.skip,
                        ready_signal: w.ready_signal,
                    });
                } else {
                    self.waiting_reads.push(w);
                }
            } else if let Some(path) = self.index.get(&w.key).map(|m| m.path.clone()) {
                self.send_read(ReadJob {
                    ticket: w.ticket,
                    key: w.key,
                    source: ReadSource::Disk {
                        path,
                        expected: w.expected,
                    },
                    skip: w.skip,
                    ready_signal: w.ready_signal,
                });
            } else {
                // The write failed or the entry was evicted while waiting.
                self.stats.misses += 1;
                self.finished_reads.push(L3ReadCompletion {
                    ticket: w.ticket,
                    key: w.key,
                    data: None,
                    timing: None,
                });
            }
        }
    }

    fn send_read(&mut self, job: ReadJob) {
        let (ticket, key) = (job.ticket, job.key);
        let sent = self.read_tx.as_ref().is_some_and(|tx| tx.send(job).is_ok());
        if sent {
            *self.inflight_reads.entry(key).or_insert(0) += 1;
        } else {
            self.stats.misses += 1;
            self.finished_reads.push(L3ReadCompletion {
                ticket,
                key,
                data: None,
                timing: None,
            });
        }
    }

    /// Non-blocking: collect finished background reads (verified data, or `None` on a miss).
    pub fn poll_reads(&mut self) -> Vec<L3ReadCompletion> {
        let out = self.poll_restore_reads();
        for r in &out {
            if let Some(data) = &r.data {
                self.commit_read(&r.key, data.from_pending_ram);
            }
        }
        out
    }

    pub(crate) fn poll_restore_reads(&mut self) -> Vec<L3ReadCompletion> {
        self.poll_async_completions();
        self.dispatch_waiting_reads();
        let mut out = std::mem::take(&mut self.finished_reads);
        while let Ok(outcome) = self.read_rx.try_recv() {
            if let Some(cnt) = self.inflight_reads.get_mut(&outcome.key) {
                *cnt -= 1;
                if *cnt == 0 {
                    self.inflight_reads.remove(&outcome.key);
                }
            }
            self.stats.reader_file_bytes += outcome.timing.file_bytes;
            self.stats.reader_file_io_us += outcome.timing.file_io.as_micros() as u64;
            self.stats.reader_validate_decode_us += outcome.timing.validate_decode.as_micros() as u64;
            self.stats.reader_work_us += (outcome.timing.worker_finished - outcome.timing.worker_started)
                .as_micros() as u64;
            let data = self.finish_read(&outcome.key, outcome.result, outcome.from_pending);
            if data.is_some() {
                self.stats.async_reads_completed += 1;
            } else {
                self.stats.async_read_failures += 1;
            }
            if self.cancelled_reads.remove(&outcome.ticket) {
                continue;
            }
            out.push(L3ReadCompletion {
                ticket: outcome.ticket,
                key: outcome.key,
                data,
                timing: Some(outcome.timing),
            });
        }
        self.maybe_drain_deferred_gc();
        out
    }

    /// Read and cryptographically (`blake3`) verify a persisted L3 NVMe checkpoint, checking both
    /// full manifest+block digests AND optional expected backend shape BEFORE allocating body buffers.
    pub fn get_checked(
        &mut self,
        key: &L3Key,
        expected: Option<L3ExpectedShape>,
    ) -> Result<Option<L3EntryData>> {
        let empty = HashSet::new();
        let Some(partial) = self.get_checked_with_skip(key, expected, &empty)? else {
            return Ok(None);
        };
        let kv_blocks = partial
            .kv_blocks
            .into_iter()
            .map(|b| {
                let data = b.data.expect("no blocks skipped");
                L3KvBlockData {
                    valid_tokens: b.valid_tokens,
                    stage_bytes: Arc::try_unwrap(data).unwrap_or_else(|a| (*a).clone()),
                }
            })
            .collect();
        Ok(Some(L3EntryData {
            prefix_len: partial.prefix_len,
            gdn_state: Arc::try_unwrap(partial.gdn_state).unwrap_or_else(|a| (*a).clone()),
            tap_state: Arc::try_unwrap(partial.tap_state).unwrap_or_else(|a| (*a).clone()),
            kv_blocks,
        }))
    }

    /// Read and cryptographically (`blake3`) verify a persisted L3 NVMe checkpoint.
    pub fn get(&mut self, key: &L3Key) -> Result<Option<L3EntryData>> {
        self.get_checked(key, None)
    }

    /// Remove a specific manifest entry (unlinking unreferenced `.blk` blobs once refcount hits 0).
    pub fn quarantine(&mut self, key: &L3Key) {
        for model in self.shadows.iter_mut().flatten() {
            model.remove(key);
        }
        let Some(path) = self.index.get(key).map(|m| m.path.clone()) else {
            return;
        };
        match fs::remove_file(&path) {
            Ok(()) => {
                if let Some(old) = self.remove_entry_from_index(key) {
                    self.release_block_refs(&old.block_hashes);
                }
                self.stats.corrupt_quarantined += 1;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if let Some(old) = self.remove_entry_from_index(key) {
                    self.release_block_refs(&old.block_hashes);
                }
                self.stats.corrupt_quarantined += 1;
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "failed to unlink corrupt L3 manifest during quarantine; preserving disk accounting"
                );
            }
        }
    }

    fn release_block_refs(&mut self, hashes: &[L3BlockHash]) {
        for &bhash in hashes {
            let zeroed_size = if let Some((rc, bsize)) = self.block_refcounts.get_mut(&bhash) {
                if *rc == 0 {
                    None
                } else {
                    *rc -= 1;
                    (*rc == 0).then_some(*bsize)
                }
            } else {
                None
            };
            let Some(bsize) = zeroed_size else { continue };
            self.live_blocks = self.live_blocks.saturating_sub(1);

            // NEVER unlink a `.blk` blob while ANY background write job is in flight (the worker
            // may concurrently deduplicate against `bpath.exists()` or an `ExistingHash` ref!)
            // or while a background read may be reading it.
            if self.block_gc_blocked() || self.pending_block_pins.contains_key(&bhash) {
                if self.deferred_gc_blocks.insert(bhash) {
                    self.deferred_gc_bytes = self.deferred_gc_bytes.saturating_add(bsize);
                }
                continue;
            }
            self.unlink_unreferenced_block(bhash);
        }
    }

    fn drain_deferred_gc_blocks(&mut self) {
        if self.block_gc_blocked() {
            return;
        }
        let candidates: Vec<L3BlockHash> = self.deferred_gc_blocks.drain().collect();
        self.deferred_gc_bytes = 0;
        for bhash in candidates {
            if self.pending_block_pins.contains_key(&bhash) {
                if let Some(&(_, bsize)) = self.block_refcounts.get(&bhash) {
                    if self.deferred_gc_blocks.insert(bhash) {
                        self.deferred_gc_bytes = self.deferred_gc_bytes.saturating_add(bsize);
                    }
                }
                continue;
            }
            let still_zero = self
                .block_refcounts
                .get(&bhash)
                .is_some_and(|&(rc, _)| rc == 0);
            if still_zero {
                self.unlink_unreferenced_block(bhash);
            }
        }
    }

    /// Drop an unreferenced block from the accounting and queue its file removal on the writer
    /// thread (FIFO after every earlier write, so no queued write can still dedup against it).
    fn unlink_unreferenced_block(&mut self, bhash: L3BlockHash) {
        if let Some((_, bsize)) = self.block_refcounts.remove(&bhash) {
            self.bytes_used = self.bytes_used.saturating_sub(bsize);
        }
        self.queue_unlink(block_path(&self.root_dir, &bhash));
    }

    fn queue_unlink(&mut self, path: PathBuf) {
        if let Some(tx) = &self.async_tx {
            match tx.send(AsyncWriteJob::Unlink { paths: vec![path] }) {
                Ok(()) => {
                    self.stats.unlinks_offloaded += 1;
                    return;
                }
                Err(mpsc::SendError(AsyncWriteJob::Unlink { paths })) => {
                    for p in paths {
                        let _ = fs::remove_file(p);
                    }
                    return;
                }
                Err(_) => return,
            }
        }
        let _ = fs::remove_file(&path);
    }

    fn scan_startup_index(&mut self) -> Result<()> {
        let blocks_root = self.root_dir.join("blocks");
        let entries_root = self.root_dir.join("entries");
        cleanup_temp_and_backup_files(&blocks_root, ".blk")?;
        cleanup_temp_and_backup_files(&entries_root, ".vgr")?;

        // 1) Index existing `.blk` file sizes on disk so manifest validation is O(1) without reading blobs
        let mut disk_blocks: HashMap<L3BlockHash, (PathBuf, u64)> = HashMap::new();
        for shard_entry in fs::read_dir(&blocks_root)? {
            let shard_path = shard_entry?.path();
            if !shard_path.is_dir() {
                continue;
            }
            for file_entry in fs::read_dir(&shard_path)? {
                let path = file_entry?.path();
                let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some(hex_stem) = fname.strip_suffix(".blk") else {
                    continue;
                };
                let Some(bhash) = hex_to_bytes32(hex_stem) else {
                    let _ = fs::remove_file(&path);
                    continue;
                };
                let size = fs::metadata(&path)?.len();
                disk_blocks.insert(bhash, (path, size));
            }
        }

        // 2) Scan all `entries/*/*.vgr` manifests (reading headers + 33-byte block ref lists only)
        for shard_entry in fs::read_dir(&entries_root)? {
            let shard_path = shard_entry?.path();
            if !shard_path.is_dir() {
                continue;
            }
            for file_entry in fs::read_dir(&shard_path)? {
                let path = file_entry?.path();
                let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some(hex_stem) = fname.strip_suffix(".vgr") else {
                    continue;
                };
                let Some(key) = L3Key::from_hex(hex_stem) else {
                    continue;
                };
                match read_manifest_startup_meta(&path, &key) {
                    Ok((prefix_len, manifest_bytes, modified, block_hashes))
                        if block_hashes.iter().all(|bh| disk_blocks.contains_key(bh)) =>
                    {
                        for &bh in &block_hashes {
                            let bsize = disk_blocks[&bh].1;
                            match self.block_refcounts.get_mut(&bh) {
                                Some((rc, _)) => *rc += 1,
                                None => {
                                    self.block_refcounts.insert(bh, (1, bsize));
                                    self.bytes_used += bsize;
                                    self.live_blocks += 1;
                                }
                            }
                        }
                        self.bytes_used += manifest_bytes;
                        self.inc_prefix_len(prefix_len);
                        self.insert_index(key, path, modified, manifest_bytes, prefix_len, block_hashes);
                    }
                    _ => {
                        let _ = fs::remove_file(&path);
                        self.stats.corrupt_quarantined += 1;
                    }
                }
            }
        }

        // 3) Garbage-collect orphaned `.blk` blobs not referenced by any surviving manifest
        for (bhash, (bpath, _)) in disk_blocks {
            if !self.block_refcounts.contains_key(&bhash) {
                let _ = fs::remove_file(&bpath);
            }
        }
        Ok(())
    }

    /// Evict least-recently-used manifests until the store fits its budget: `O(log n)` per victim
    /// (ordered LRU index), file removal on the writer thread. Keys with a background read in
    /// flight are never evicted.
    fn enforce_budget(&mut self) -> Result<()> {
        if self.budget_bytes == 0 {
            return Ok(());
        }
        while self.bytes_used.saturating_sub(self.deferred_gc_bytes) > self.budget_bytes {
            let inflight = &self.inflight_reads;
            let Some(&(ts, k)) = self.lru.iter().find(|(_, k)| !inflight.contains_key(k)) else {
                break;
            };
            let Some(path) = self.index.get(&k).map(|m| m.path.clone()) else {
                self.lru.remove(&(ts, k));
                continue;
            };
            if let Some(old) = self.remove_entry_from_index(&k) {
                self.release_block_refs(&old.block_hashes);
            }
            self.queue_unlink(path);
            self.stats.evictions += 1;
        }
        Ok(())
    }

    fn remove_entry_from_index(&mut self, key: &L3Key) -> Option<L3IndexMeta> {
        let meta = self.index.remove(key)?;
        self.recency.dirty = true;
        self.lru.remove(&(meta.last_access, *key));
        self.bytes_used = self.bytes_used.saturating_sub(meta.manifest_bytes);
        self.dec_prefix_len(meta.prefix_len);
        Some(meta)
    }

    fn inc_prefix_len(&mut self, len: usize) {
        let c = self.prefix_len_counts.entry(len).or_insert(0);
        *c += 1;
        self.known_prefix_lengths.insert(len);
    }

    fn dec_prefix_len(&mut self, len: usize) {
        if let Some(c) = self.prefix_len_counts.get_mut(&len) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                self.prefix_len_counts.remove(&len);
                self.known_prefix_lengths.remove(&len);
            }
        }
    }
}

fn manifest_path(root_dir: &Path, key: &L3Key) -> PathBuf {
    let hex = key.to_hex();
    root_dir
        .join("entries")
        .join(&hex[0..2])
        .join(format!("{hex}.vgr"))
}

fn block_path(root_dir: &Path, bhash: &L3BlockHash) -> PathBuf {
    let hex = bytes_to_hex(bhash);
    root_dir
        .join("blocks")
        .join(&hex[0..2])
        .join(format!("{hex}.blk"))
}

fn write_and_sync(f: &mut File, chunks: &[&[u8]]) -> std::io::Result<()> {
    for chunk in chunks {
        f.write_all(chunk)?;
    }
    f.sync_data()
}

fn write_file_atomic(final_path: &Path, chunks: &[&[u8]]) -> Result<()> {
    if let Some(parent) = final_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = final_path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    let mut f = File::create_new(&tmp_path)?;
    let result = write_and_sync(&mut f, chunks);
    drop(f);
    if let Err(error) = result {
        let _ = fs::remove_file(&tmp_path);
        return Err(error.into());
    }
    if let Err(rename_err) = fs::rename(&tmp_path, final_path) {
        #[cfg(windows)]
        {
            let backup = final_path.with_extension(format!("bak.{}.{seq}", std::process::id()));
            if final_path.exists() {
                fs::rename(final_path, &backup)?;
                if let Err(e2) = fs::rename(&tmp_path, final_path) {
                    let _ = fs::rename(&backup, final_path);
                    let _ = fs::remove_file(&tmp_path);
                    return Err(e2.into());
                }
                let _ = fs::remove_file(&backup);
            } else {
                let _ = fs::remove_file(&tmp_path);
                return Err(rename_err.into());
            }
        }
        #[cfg(not(windows))]
        {
            let _ = fs::remove_file(&tmp_path);
            return Err(rename_err.into());
        }
    }
    Ok(())
}

/// Write deduplicated `.blk` files first, then atomically publish the `.vgr` manifest.
fn write_vgr3_to_disk(
    root_dir: &Path,
    key: L3Key,
    entry: &L3WriteEntry,
    threads: usize,
) -> Result<WrittenManifestMeta> {
    // Only the single writer publishes files. Undo new blobs on a failed
    // transaction, never delete an existing deduplicated block.
    let mut created = Vec::new();
    let result = publish_entry(root_dir, key, entry, threads, &mut created);
    if result.is_err() {
        for path in created {
            let _ = fs::remove_file(path);
        }
    }
    result
}

fn publish_entry(
    root_dir: &Path,
    key: L3Key,
    entry: &L3WriteEntry,
    threads: usize,
    created: &mut Vec<PathBuf>,
) -> Result<WrittenManifestMeta> {
    let mut block_entries: Vec<(L3BlockHash, u64)> = Vec::with_capacity(entry.kv_blocks.len());
    let mut refs = Vec::with_capacity(entry.kv_blocks.len() * 33);

    let mut dedup_hits = 0u64;
    let mut new_block_bytes = 0u64;
    let mut fresh: Vec<FreshBlock> = Vec::new();
    for blk_in in &entry.kv_blocks {
        let (bhash, valid_tokens, stage_bytes) = match blk_in {
            L3KvBlockInput::ExistingHash { valid_tokens, hash } => {
                let blk_total_bytes = fs::metadata(block_path(root_dir, hash))
                    .map_err(|e| {
                        VegaError::Cache(format!(
                            "L3 ExistingHash block missing on disk before manifest publish: {e}"
                        ))
                    })?
                    .len();
                dedup_hits += 1;
                refs.push(*valid_tokens);
                refs.extend_from_slice(hash);
                block_entries.push((*hash, blk_total_bytes));
                continue;
            }
            L3KvBlockInput::Raw { hash, data } => (*hash, data.valid_tokens, &data.stage_bytes),
            // Hashed here on the writer thread, never on the engine thread.
            L3KvBlockInput::Shared { valid_tokens, stage_bytes } => {
                (compute_kv_block_hash_parts(*valid_tokens, stage_bytes), *valid_tokens, &**stage_bytes)
            }
        };
        let path = block_path(root_dir, &bhash);
        let bytes = (L3_BLOCK_FIXED_HEADER_BYTES + stage_bytes[0].len() + stage_bytes[1].len()) as u64;
        let existing = fs::metadata(&path).ok().map(|m| m.len());
        // An entry can repeat a block before its file exists.
        if existing == Some(bytes) || fresh.iter().any(|b| b.hash == bhash) {
            dedup_hits += 1;
        } else {
            new_block_bytes += bytes;
            fresh.push(FreshBlock { hash: bhash, path, valid_tokens, stage_bytes, replaces: existing.is_some() });
        }
        refs.push(valid_tokens);
        refs.extend_from_slice(&bhash);
        block_entries.push((bhash, bytes));
    }
    write_blocks(&fresh, threads, created)?;

    let mut hdr_prefix = Vec::with_capacity(L3_HEADER_WITHOUT_HASH_BYTES);
    hdr_prefix.extend_from_slice(&L3_MANIFEST_MAGIC);
    hdr_prefix.extend_from_slice(&L3_VERSION.to_le_bytes());
    hdr_prefix.extend_from_slice(&key.0);
    hdr_prefix.extend_from_slice(&(entry.prefix_len as u64).to_le_bytes());
    hdr_prefix.extend_from_slice(&(entry.kv_blocks.len() as u32).to_le_bytes());
    hdr_prefix.extend_from_slice(&(entry.gdn_state.len() as u64).to_le_bytes());
    hdr_prefix.extend_from_slice(&(entry.tap_state.len() as u64).to_le_bytes());
    debug_assert_eq!(hdr_prefix.len(), L3_HEADER_WITHOUT_HASH_BYTES);

    let mut hasher = blake3::Hasher::new();
    hasher.update(&hdr_prefix);
    let body: [&[u8]; 3] = [&entry.gdn_state, &entry.tap_state, &refs];
    for part in body {
        hasher.update(part);
    }
    let full_hash = *hasher.finalize().as_bytes();

    let mpath = manifest_path(root_dir, &key);
    write_file_atomic(&mpath, &[&hdr_prefix, &full_hash, body[0], body[1], body[2]])?;

    let manifest_bytes = (L3_FIXED_HEADER_BYTES + body.iter().map(|part| part.len()).sum::<usize>()) as u64;
    Ok(WrittenManifestMeta {
        modified: recency::stamp(fs::metadata(&mpath)),
        path: mpath,
        manifest_bytes,
        prefix_len: entry.prefix_len,
        blocks: block_entries,
        dedup_hits,
        new_block_bytes,
    })
}

/// A content-addressed `.blk` without a complete copy on disk.
struct FreshBlock<'a> {
    hash: L3BlockHash,
    path: PathBuf,
    valid_tokens: u8,
    stage_bytes: &'a [Vec<u8>; 2],
    /// An incomplete file exists and must not be removed on failure.
    replaces: bool,
}

/// Write and sync every block before returning. Concurrent syncs let the
/// filesystem commit several files in one journal transaction. Files published
/// before a failure are listed in `created`.
fn write_blocks(blocks: &[FreshBlock], threads: usize, created: &mut Vec<PathBuf>) -> Result<()> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let work = || {
        let mut done = Vec::new();
        while !failed.load(Ordering::Relaxed) {
            let Some(block) = blocks.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            if let Err(e) = write_block(block) {
                failed.store(true, Ordering::Relaxed);
                return (done, Err(e));
            }
            if !block.replaces {
                done.push(block.path.clone());
            }
        }
        (done, Ok(()))
    };
    let mut result = Ok(());
    let mut collect = |(done, outcome): (Vec<PathBuf>, Result<()>)| {
        created.extend(done);
        if result.is_ok() {
            result = outcome;
        }
    };
    let workers = threads.min(blocks.len());
    if workers < 2 {
        collect(work());
    } else {
        thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
            for handle in handles {
                collect(handle.join().unwrap_or_else(|_| {
                    (Vec::new(), Err(VegaError::Cache("L3 block writer panicked".into())))
                }));
            }
        });
    }
    result
}

fn write_block(block: &FreshBlock) -> Result<()> {
    let mut bhdr = Vec::with_capacity(L3_BLOCK_HEADER_WITHOUT_HASH_BYTES);
    bhdr.extend_from_slice(&L3_BLOCK_MAGIC);
    bhdr.push(block.valid_tokens);
    for stage in block.stage_bytes {
        bhdr.extend_from_slice(&(stage.len() as u32).to_le_bytes());
    }
    debug_assert_eq!(bhdr.len(), L3_BLOCK_HEADER_WITHOUT_HASH_BYTES);
    write_file_atomic(&block.path, &[&bhdr, &block.hash, &block.stage_bytes[0], &block.stage_bytes[1]])
}

fn shape_matches(hdr: &L3ExpectedShape, exp: &L3ExpectedShape) -> bool {
    hdr.prefix_len == exp.prefix_len
        && hdr.num_kv_blocks == exp.num_kv_blocks
        && hdr.gdn_len == exp.gdn_len
        && (hdr.tap_len == 0 || hdr.tap_len == exp.tap_len)
}

fn pending_shape_matches(entry: &L3WriteEntry, expected: Option<L3ExpectedShape>) -> bool {
    expected.is_none_or(|exp| {
        shape_matches(
            &L3ExpectedShape {
                prefix_len: entry.prefix_len,
                num_kv_blocks: entry.kv_blocks.len(),
                gdn_len: entry.gdn_state.len(),
                tap_len: entry.tap_state.len(),
            },
            &exp,
        )
    })
}

/// Read and verify one manifest and its non-skipped blocks (reader thread or sync path).
fn read_entry_from_disk(
    root_dir: &Path,
    key: &L3Key,
    path: &Path,
    expected: Option<L3ExpectedShape>,
    skip: &HashSet<L3BlockHash>,
    io: &mut ReadIo,
) -> DiskReadResult {
    let started = Instant::now();
    let manifest = read_manifest(path, key, expected);
    let wall = started.elapsed();
    let manifest = match manifest {
        Ok(m) => m,
        Err(ManifestError::Missing) => return DiskReadResult::Missing,
        Err(ManifestError::Corrupt(e)) => return DiskReadResult::Corrupt(e),
    };
    io.add_phase(wall, wall, Duration::ZERO, manifest.file_bytes());

    // The block references are used before the manifest digest is known. Every
    // block carries its own digest, and a bad manifest discards all of them.
    let started = Instant::now();
    let ((valid, hashing), blocks) = rayon::join(
        || {
            let started = Instant::now();
            (manifest.verify(), started.elapsed())
        },
        || {
            manifest
                .refs
                .par_chunks_exact(33)
                .map(|entry| {
                    let hash: L3BlockHash = entry[1..].try_into().unwrap();
                    restore_block(root_dir, &hash, entry[0], skip)
                })
                .collect::<Vec<_>>()
        },
    );
    let wall = started.elapsed();
    let kv_blocks = collect_blocks(blocks, wall, hashing, io);
    if !valid {
        return DiskReadResult::Corrupt("L3 manifest BLAKE3 header+body checksum mismatch".into());
    }
    match kv_blocks {
        Ok(kv_blocks) => DiskReadResult::Ok {
            prefix_len: manifest.shape.prefix_len,
            gdn_state: Arc::new(manifest.gdn),
            tap_state: Arc::new(manifest.tap),
            kv_blocks,
        },
        Err(corrupt) => corrupt,
    }
}

type BlockRead = std::result::Result<(L3RestoredBlock, BlockCost), (L3BlockHash, String)>;

#[derive(Default)]
struct BlockCost {
    io: Duration,
    validate: Duration,
    bytes: u64,
}

/// Reference a resident block or read and verify it.
fn restore_block(root_dir: &Path, hash: &L3BlockHash, valid_tokens: u8, skip: &HashSet<L3BlockHash>) -> BlockRead {
    let mut cost = BlockCost::default();
    let data = if skip.contains(hash) {
        None
    } else {
        let stage_bytes = read_and_verify_block(&block_path(root_dir, hash), hash, valid_tokens, &mut cost)
            .map_err(|e| (*hash, e.to_string()))?;
        Some(Arc::new(stage_bytes))
    };
    Ok((L3RestoredBlock { hash: Some(*hash), valid_tokens, data }, cost))
}

/// Account for one parallel block phase. The first failure in prefix order wins.
fn collect_blocks(
    blocks: Vec<BlockRead>,
    wall: Duration,
    extra_validate: Duration,
    io: &mut ReadIo,
) -> std::result::Result<Vec<L3RestoredBlock>, DiskReadResult> {
    let (mut reading, mut validating, mut bytes) = (Duration::ZERO, extra_validate, 0);
    let mut failure = None;
    let mut out = Vec::with_capacity(blocks.len());
    for block in blocks {
        match block {
            Ok((block, cost)) => {
                reading += cost.io;
                validating += cost.validate;
                bytes += cost.bytes;
                out.push(block);
            }
            Err(e) => failure = failure.or(Some(e)),
        }
    }
    io.add_phase(wall, reading, validating, bytes);
    match failure {
        None => Ok(out),
        Some((hash, error)) => Err(DiskReadResult::CorruptBlock { hash, error }),
    }
}

/// Serve a queued write-behind job: GDN/taps and new blocks are shared from RAM (writer-pending
/// `Shared` blocks are hashed here so skip sets and later dedup work), blocks referenced only by
/// hash are read and verified from disk.
fn build_partial_from_pending(
    root_dir: &Path,
    entry: &L3WriteEntry,
    skip: &HashSet<L3BlockHash>,
    io: &mut ReadIo,
) -> DiskReadResult {
    let started = Instant::now();
    let blocks: Vec<BlockRead> = entry
        .kv_blocks
        .par_iter()
        .map(|blk| match blk {
            L3KvBlockInput::Raw { hash, data } => Ok((
                L3RestoredBlock {
                    hash: Some(*hash),
                    valid_tokens: data.valid_tokens,
                    data: (!skip.contains(hash)).then(|| Arc::new(data.stage_bytes.clone())),
                },
                BlockCost::default(),
            )),
            L3KvBlockInput::Shared { valid_tokens, stage_bytes } => {
                let started = Instant::now();
                let hash = compute_kv_block_hash_parts(*valid_tokens, stage_bytes);
                Ok((
                    L3RestoredBlock {
                        hash: Some(hash),
                        valid_tokens: *valid_tokens,
                        data: (!skip.contains(&hash)).then(|| Arc::clone(stage_bytes)),
                    },
                    BlockCost { validate: started.elapsed(), ..BlockCost::default() },
                ))
            }
            L3KvBlockInput::ExistingHash { valid_tokens, hash } => restore_block(root_dir, hash, *valid_tokens, skip),
        })
        .collect();
    match collect_blocks(blocks, started.elapsed(), Duration::ZERO, io) {
        Ok(kv_blocks) => DiskReadResult::Ok {
            prefix_len: entry.prefix_len,
            gdn_state: Arc::clone(&entry.gdn_state),
            tap_state: Arc::clone(&entry.tap_state),
            kv_blocks,
        },
        Err(corrupt) => corrupt,
    }
}

fn cleanup_temp_and_backup_files(dir: &Path, suffix: &str) -> Result<()> {
    for shard_entry in fs::read_dir(dir)? {
        let shard_path = shard_entry?.path();
        if !shard_path.is_dir() {
            continue;
        }
        for file_entry in fs::read_dir(&shard_path)? {
            let path = file_entry?.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if fname.contains(".tmp.") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if let Some(stem_hex) = fname
                .split(".bak.")
                .next()
                .filter(|_| fname.contains(".bak."))
            {
                let target = shard_path.join(format!("{stem_hex}{suffix}"));
                if !target.exists() {
                    let _ = fs::rename(&path, &target);
                } else {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
    Ok(())
}

type ManifestHeader = [u8; L3_FIXED_HEADER_BYTES];

/// Read the fixed header and check magic, version and key.
fn read_manifest_header(f: &mut File, expected_key: &L3Key) -> Result<(ManifestHeader, L3ExpectedShape)> {
    let mut hdr = [0u8; L3_FIXED_HEADER_BYTES];
    f.read_exact(&mut hdr)
        .map_err(|e| VegaError::Cache(format!("L3 manifest header unreadable: {e}")))?;
    if hdr[0..8] != L3_MANIFEST_MAGIC {
        return Err(VegaError::Cache("L3 manifest bad magic".into()));
    }
    let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if version != L3_VERSION {
        return Err(VegaError::Cache(format!("L3 manifest bad version {version}")));
    }
    if hdr[12..44] != expected_key.0 {
        return Err(VegaError::Cache(
            "L3 manifest embedded key does not match filename".into(),
        ));
    }
    let shape = L3ExpectedShape {
        prefix_len: u64::from_le_bytes(hdr[44..52].try_into().unwrap()) as usize,
        num_kv_blocks: u32::from_le_bytes(hdr[52..56].try_into().unwrap()) as usize,
        gdn_len: u64::from_le_bytes(hdr[56..64].try_into().unwrap()) as usize,
        tap_len: u64::from_le_bytes(hdr[64..72].try_into().unwrap()) as usize,
    };
    Ok((hdr, shape))
}

/// Reject any manifest whose length differs from its header, before allocating its body.
fn check_manifest_length(shape: &L3ExpectedShape, file_bytes: u64) -> Result<()> {
    let total = shape
        .gdn_len
        .checked_add(shape.tap_len)
        .and_then(|v| v.checked_add(shape.num_kv_blocks.checked_mul(33)?))
        .and_then(|v| v.checked_add(L3_FIXED_HEADER_BYTES))
        .ok_or_else(|| VegaError::Cache("L3 manifest size overflow".into()))?;
    if file_bytes != total as u64 {
        return Err(VegaError::Cache("L3 manifest file length mismatch".into()));
    }
    Ok(())
}

fn read_manifest_startup_meta(
    path: &Path,
    expected_key: &L3Key,
) -> Result<(usize, u64, u64, Vec<L3BlockHash>)> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path)?;
    let metadata = f.metadata()?;
    let file_bytes = metadata.len();
    let (_, shape) = read_manifest_header(&mut f, expected_key)?;
    check_manifest_length(&shape, file_bytes)?;
    let refs_offset = (L3_FIXED_HEADER_BYTES + shape.gdn_len + shape.tap_len) as u64;
    f.seek(SeekFrom::Start(refs_offset))?;
    let mut refs_buf = vec![0u8; shape.num_kv_blocks * 33];
    f.read_exact(&mut refs_buf)?;
    let mut hashes = Vec::with_capacity(shape.num_kv_blocks);
    for chunk in refs_buf.chunks_exact(33) {
        let bh: L3BlockHash = chunk[1..33].try_into().unwrap();
        hashes.push(bh);
    }
    Ok((shape.prefix_len, file_bytes, recency::stamp(Ok(metadata)), hashes))
}

enum ManifestError {
    Missing,
    Corrupt(String),
}

/// A manifest read straight into its final buffers. Not trusted before `verify`.
struct Manifest {
    header: ManifestHeader,
    shape: L3ExpectedShape,
    gdn: Vec<u8>,
    tap: Vec<u8>,
    refs: Vec<u8>,
}

impl Manifest {
    fn file_bytes(&self) -> u64 {
        (self.header.len() + self.gdn.len() + self.tap.len() + self.refs.len()) as u64
    }

    fn verify(&self) -> bool {
        let (prefix, digest) = self.header.split_at(L3_HEADER_WITHOUT_HASH_BYTES);
        let mut h = blake3::Hasher::new();
        h.update(prefix);
        h.update_rayon(&self.gdn);
        h.update(&self.tap);
        h.update(&self.refs);
        h.finalize().as_bytes() == digest
    }
}

fn read_manifest(
    path: &Path,
    key: &L3Key,
    expected: Option<L3ExpectedShape>,
) -> std::result::Result<Manifest, ManifestError> {
    let corrupt = |e: VegaError| ManifestError::Corrupt(e.to_string());
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(ManifestError::Missing),
        Err(e) => return Err(ManifestError::Corrupt(e.to_string())),
    };
    let file_bytes = f.metadata().map_err(|e| corrupt(e.into()))?.len();
    let (header, shape) = read_manifest_header(&mut f, key).map_err(corrupt)?;
    if expected.is_some_and(|exp| !shape_matches(&shape, &exp)) {
        return Err(ManifestError::Corrupt("manifest shape mismatch".into()));
    }
    check_manifest_length(&shape, file_bytes).map_err(corrupt)?;
    let mut manifest = Manifest {
        header,
        gdn: vec![0; shape.gdn_len],
        tap: vec![0; shape.tap_len],
        refs: vec![0; shape.num_kv_blocks * 33],
        shape,
    };
    let mut offset = L3_FIXED_HEADER_BYTES as u64;
    for part in [&mut manifest.gdn, &mut manifest.tap, &mut manifest.refs] {
        part.par_chunks_mut(READ_CHUNK_BYTES)
            .enumerate()
            .try_for_each(|(i, chunk)| read_exact_at(&f, chunk, offset + (i * READ_CHUNK_BYTES) as u64))
            .map_err(|e| ManifestError::Corrupt(format!("L3 manifest unreadable: {e}")))?;
        offset += part.len() as u64;
    }
    Ok(manifest)
}

#[cfg(not(windows))]
fn read_exact_at(f: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, buf, offset)
}

#[cfg(windows)]
fn read_exact_at(f: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match f.seek_read(buf, offset)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

/// Read one block into its two stage buffers and check it against its content hash.
fn read_and_verify_block(
    path: &Path,
    expected_hash: &L3BlockHash,
    expected_valid_tokens: u8,
    cost: &mut BlockCost,
) -> Result<[Vec<u8>; 2]> {
    let started = Instant::now();
    let mut f = File::open(path)?;
    let file_bytes = f.metadata()?.len();
    let mut hdr = [0u8; L3_BLOCK_FIXED_HEADER_BYTES];
    f.read_exact(&mut hdr)
        .map_err(|e| VegaError::Cache(format!("L3 block header unreadable: {e}")))?;
    if hdr[0..8] != L3_BLOCK_MAGIC {
        return Err(VegaError::Cache("L3 block magic mismatch".into()));
    }
    if hdr[8] != expected_valid_tokens {
        return Err(VegaError::Cache("L3 block valid_tokens mismatch".into()));
    }
    if hdr[17..49] != *expected_hash {
        return Err(VegaError::Cache("L3 block embedded hash mismatch".into()));
    }
    let lengths = [9, 13].map(|i| u32::from_le_bytes(hdr[i..i + 4].try_into().unwrap()));
    let total = L3_BLOCK_FIXED_HEADER_BYTES as u64 + lengths.iter().map(|&n| u64::from(n)).sum::<u64>();
    if file_bytes != total {
        return Err(VegaError::Cache("L3 block payload size mismatch".into()));
    }
    let mut stages = lengths.map(|n| vec![0; n as usize]);
    for stage in &mut stages {
        f.read_exact(stage)?;
    }
    cost.io = started.elapsed();
    cost.bytes = total;
    let started = Instant::now();
    let hash = compute_kv_block_hash_parts(expected_valid_tokens, &stages);
    cost.validate = started.elapsed();
    if hash != *expected_hash {
        return Err(VegaError::Cache("L3 block BLAKE3 verification failed".into()));
    }
    Ok(stages)
}

fn bytes_to_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_to_bytes32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use vegart_core::TokenId;

    use super::*;

    #[test]
    fn failed_publish_releases_space_and_keeps_shared_blocks() {
        for threads in [1, 4] {
            failed_publish(threads);
        }
    }

    fn failed_publish(threads: usize) {
        let dir = tempfile::tempdir().unwrap();
        let mut store = L3NvmeStore::open_with_threads(dir.path(), 1 << 20, threads).unwrap();
        let key = L3Key([3; 32]);
        let block = L3KvBlockData { valid_tokens: 64, stage_bytes: [vec![2; 48], vec![3; 48]] };
        let mut entry = L3EntryData {
            prefix_len: 64, gdn_state: vec![1; 64], tap_state: vec![], kv_blocks: vec![block.clone()],
        };
        store.put(L3Key([4; 32]), &entry).unwrap();
        let mut second = block.clone();
        second.stage_bytes[0][0] += 1;
        entry.kv_blocks.push(second.clone());
        entry.prefix_len = 128;
        fs::create_dir_all(manifest_path(dir.path(), &key)).unwrap();
        assert!(store.put_async_dedup(key, L3WriteEntry::from(&entry)));
        assert!(store.stats().reserved_write_bytes > 0);
        store.flush_pending();
        assert_eq!(store.stats().reserved_write_bytes, 0);
        assert_eq!(store.stats().async_write_failures, 1);
        assert!(store.stats().write_backoff);
        assert!(block_path(dir.path(), &compute_kv_block_hash(&block)).is_file());
        assert!(!block_path(dir.path(), &compute_kv_block_hash(&second)).exists());
        assert!(!store.put_async_dedup(key, L3WriteEntry::from(&entry)));
        store.retry_after = None;
        assert!(!store.reserve_space(u64::MAX));
        assert!(store.stats().write_backoff);
        assert_eq!(store.stats().space_rejections, 2);
    }

    fn files(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
        let mut out = std::collections::BTreeMap::new();
        let mut dirs = vec![root.join("blocks"), root.join("entries")];
        while let Some(dir) = dirs.pop() {
            for item in fs::read_dir(dir).unwrap() {
                let path = item.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                } else {
                    out.insert(path.strip_prefix(root).unwrap().to_path_buf(), fs::read(&path).unwrap());
                }
            }
        }
        out
    }

    #[test]
    fn l3_thread_counts_publish_the_same_files_and_restore_each_other() {
        // Larger than two read chunks, with an unaligned end.
        let gdn: Vec<u8> = (0..2 * READ_CHUNK_BYTES + 777).map(|i| (i * 31 + i / 253) as u8).collect();
        let mut kv_blocks: Vec<_> = (0..37).map(|i| blk(i * 3, 64)).collect();
        kv_blocks.push(blk(6, 64)); // Repeats block 2 inside one entry.
        kv_blocks.push(blk(200, 17));
        let entry = L3EntryData { prefix_len: 38 * 64 + 17, gdn_state: gdn, tap_state: vec![9; 65], kv_blocks };
        let key = L3Key([5; 32]);
        let dirs = [1, 4].map(|threads| {
            let dir = tempfile::tempdir().unwrap();
            let mut store = L3NvmeStore::open_with_threads(dir.path(), 1 << 30, threads).unwrap();
            store.put(key, &entry).unwrap();
            let st = store.stats();
            assert_eq!((st.unique_blocks, st.dedup_block_hits, st.writes), (38, 1, 1));
            assert_eq!(st.published_bytes, st.bytes_used);
            store.audit().unwrap();
            dir
        });
        assert_eq!(files(dirs[0].path()), files(dirs[1].path()));
        for (dir, threads) in dirs.iter().zip([4, 1]) {
            let mut store = L3NvmeStore::open_with_threads(dir.path(), 1 << 30, threads).unwrap();
            assert_eq!(store.get(&key).unwrap().unwrap(), entry);
            let skip = HashSet::from([compute_kv_block_hash(&entry.kv_blocks[2])]);
            let read = store.get_checked_with_skip(&key, None, &skip).unwrap().unwrap();
            let resident: Vec<usize> = (0..39).filter(|&i| read.kv_blocks[i].data.is_none()).collect();
            assert_eq!(resident, [2, 37]);
        }
    }

    #[test]
    fn l3_parallel_restore_rejects_damage_anywhere() {
        let entry = L3EntryData {
            prefix_len: 8 * 64,
            gdn_state: vec![3; 2 * READ_CHUNK_BYTES + 5],
            tap_state: vec![4; 64],
            kv_blocks: (0..8).map(|i| blk(i, 64)).collect(),
        };
        let key = L3Key([6; 32]);
        let body = L3_FIXED_HEADER_BYTES;
        let (gdn, tap) = (entry.gdn_state.len(), entry.tap_state.len());
        let refs = body + gdn + tap;
        // Header, state, taps, a block length, a block hash, then both ends of the file.
        for damage in [44, 80, body, body + gdn - 1, body + gdn, refs, refs + 33 * 5 + 7] {
            let dir = tempfile::tempdir().unwrap();
            let mut store = L3NvmeStore::open_with_threads(dir.path(), 1 << 30, 4).unwrap();
            store.put(key, &entry).unwrap();
            let path = manifest_path(dir.path(), &key);
            let mut bytes = fs::read(&path).unwrap();
            bytes[damage] ^= 1;
            fs::write(&path, &bytes).unwrap();
            assert!(store.get(&key).unwrap().is_none(), "byte {damage}");
            assert_eq!((store.stats().corrupt_quarantined, store.stats().entries), (1, 0));
            assert!(!path.exists());
        }
        for length in [0, 40, body, refs - 1, refs + 33 * 8 + 1] {
            let dir = tempfile::tempdir().unwrap();
            let mut store = L3NvmeStore::open_with_threads(dir.path(), 1 << 30, 4).unwrap();
            store.put(key, &entry).unwrap();
            let path = manifest_path(dir.path(), &key);
            fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(length as u64).unwrap();
            assert!(store.get(&key).unwrap().is_none(), "length {length}");
            assert_eq!(store.stats().corrupt_quarantined, 1);
        }
        // Block files: empty after a crash, truncated, extended, and one flipped payload byte.
        let hash = compute_kv_block_hash(&entry.kv_blocks[5]);
        for length in [Some(0), Some(48), Some(548), Some(550), None] {
            let dir = tempfile::tempdir().unwrap();
            let mut store = L3NvmeStore::open_with_threads(dir.path(), 1 << 30, 4).unwrap();
            store.put(key, &entry).unwrap();
            let path = block_path(dir.path(), &hash);
            match length {
                Some(n) => fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(n).unwrap(),
                None => {
                    let mut bytes = fs::read(&path).unwrap();
                    bytes[60] ^= 1;
                    fs::write(&path, &bytes).unwrap();
                }
            }
            assert!(store.get(&key).unwrap().is_none(), "block {length:?}");
            assert_eq!(store.stats().corrupt_quarantined, 1);
            // A later checkpoint replaces the damaged file.
            store.put(key, &entry).unwrap();
            assert_eq!(store.get(&key).unwrap().unwrap(), entry);
        }
    }

    #[test]
    fn l3_vgr3_survives_restart_deduplicates_blocks_and_rejects_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let atoms: Vec<PrefixAtom> = (0..128).map(|i| PrefixAtom::Token(TokenId(i))).collect();
        let fp = "gdn=128;tap=64;kv0=256;kv1=256";
        let key64 = L3Key::compute("qwen-test", fp, &atoms[..64]);
        let key128 = L3Key::compute("qwen-test", fp, &atoms[..128]);
        let blk0 = L3KvBlockData {
            valid_tokens: 64,
            stage_bytes: [vec![0x56; 256], vec![0x78; 256]],
        };
        let blk1 = L3KvBlockData {
            valid_tokens: 64,
            stage_bytes: [vec![0x9A; 256], vec![0xBC; 256]],
        };
        let entry64 = L3EntryData {
            prefix_len: 64,
            gdn_state: vec![0x12; 128],
            tap_state: vec![0x34; 64],
            kv_blocks: vec![blk0.clone()],
        };
        let entry128 = L3EntryData {
            prefix_len: 128,
            gdn_state: vec![0x21; 128],
            tap_state: vec![0x43; 64],
            kv_blocks: vec![blk0.clone(), blk1],
        };

        {
            let mut store = L3NvmeStore::open(dir.path(), 10 * 1024 * 1024).unwrap();
            assert!(store.put_async(key64, entry64.clone()));
            assert!(store.put_async(key128, entry128.clone()));
            store.flush_pending();
            let st = store.stats();
            assert_eq!(st.entries, 2);
            // Block 0 shared between entry64 & entry128 MUST be deduplicated to 2 unique blocks total!
            assert_eq!(st.unique_blocks, 2);
            assert_eq!(st.dedup_block_hits, 1);
        }

        let mut reopened = L3NvmeStore::open(dir.path(), 10 * 1024 * 1024).unwrap();
        assert_eq!(reopened.stats().entries, 2);
        assert_eq!(reopened.stats().unique_blocks, 2);
        assert_eq!(
            reopened.find_longest_prefix("qwen-test", fp, &atoms, 0),
            Some((128, key128))
        );
        // Exact match min_len == atoms.len() must NOT panic!
        assert_eq!(
            reopened.find_longest_prefix("qwen-test", fp, &atoms[..64], 64),
            None
        );
        // Different fingerprint must NOT match!
        assert_eq!(
            reopened.find_longest_prefix("qwen-test", "different-fp", &atoms, 0),
            None
        );

        // Skip already-resident blk0 hash on restore
        let mut skip = HashSet::new();
        skip.insert(compute_kv_block_hash(&blk0));
        let partial = reopened
            .get_checked_with_skip(&key128, None, &skip)
            .unwrap()
            .unwrap();
        assert!(partial.kv_blocks[0].data.is_none(), "resident blk0 must be skipped");
        assert!(partial.kv_blocks[1].data.is_some(), "missing blk1 must be loaded");

        let loaded = reopened.get(&key64).unwrap().unwrap();
        assert_eq!(loaded, entry64);

        // Flip 1 byte in manifest header prefix_len -> caught by header+body BLAKE3 checksum!
        let fpath = manifest_path(dir.path(), &key64);
        let mut bytes = fs::read(&fpath).unwrap();
        bytes[44] ^= 0x01;
        fs::write(&fpath, &bytes).unwrap();

        let corrupt_res = reopened.get(&key64).unwrap();
        assert!(corrupt_res.is_none());
        assert_eq!(reopened.stats().corrupt_quarantined, 1);
        assert!(!fpath.exists());
        // Shared blk0 MUST survive quarantine of key64 because key128 still references it!
        assert_eq!(reopened.get(&key128).unwrap().unwrap(), entry128);
    }

    #[test]
    fn l3_async_flush_under_tight_budget_eviction_never_corrupts_shared_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let fp = "gdn=1024;tap=256;kv0=512;kv1=512";
        // Shared prefix blocks across 24 sequential multi-turn writes with a tight budget forcing
        // repeated evictions while background writes are actively in flight!
        let shared_blk0 = L3KvBlockData {
            valid_tokens: 64,
            stage_bytes: [vec![0xA1; 512], vec![0xB2; 512]],
        };
        let shared_blk1 = L3KvBlockData {
            valid_tokens: 64,
            stage_bytes: [vec![0xC3; 512], vec![0xD4; 512]],
        };
        let h0 = compute_kv_block_hash(&shared_blk0);
        let h1 = compute_kv_block_hash(&shared_blk1);

        // Budget fits ~3 manifests + shared blocks so turns 4..24 continually evict earlier turns
        // while new turns deduplicate against `shared_blk0` & `shared_blk1` (via both Raw & ExistingHash).
        let budget = 8 * 1024u64;
        let mut keys = Vec::new();
        {
            let mut store = L3NvmeStore::open(dir.path(), budget).unwrap();
            for turn in 0u32..24 {
                let atoms: Vec<PrefixAtom> = (0..(128 + turn + 1))
                    .map(|i| PrefixAtom::Token(TokenId(i)))
                    .collect();
                let key = L3Key::compute("qwen-agent", fp, &atoms);
                let tail_blk = L3KvBlockData {
                    valid_tokens: ((turn % 64) + 1) as u8,
                    stage_bytes: [vec![(turn & 0xFF) as u8; 512], vec![0xEE; 512]],
                };
                let tail_hash = compute_kv_block_hash(&tail_blk);
                let kv_blocks = if turn == 0 {
                    vec![
                        L3KvBlockInput::Raw {
                            hash: h0,
                            data: shared_blk0.clone(),
                        },
                        L3KvBlockInput::Raw {
                            hash: h1,
                            data: shared_blk1.clone(),
                        },
                        L3KvBlockInput::Raw {
                            hash: tail_hash,
                            data: tail_blk,
                        },
                    ]
                } else if turn % 2 == 0 {
                    vec![
                        L3KvBlockInput::ExistingHash {
                            valid_tokens: 64,
                            hash: h0,
                        },
                        L3KvBlockInput::ExistingHash {
                            valid_tokens: 64,
                            hash: h1,
                        },
                        L3KvBlockInput::Raw {
                            hash: tail_hash,
                            data: tail_blk,
                        },
                    ]
                } else {
                    vec![
                        L3KvBlockInput::Raw {
                            hash: h0,
                            data: shared_blk0.clone(),
                        },
                        L3KvBlockInput::Raw {
                            hash: h1,
                            data: shared_blk1.clone(),
                        },
                        L3KvBlockInput::Raw {
                            hash: tail_hash,
                            data: tail_blk,
                        },
                    ]
                };
                let entry = L3WriteEntry {
                    prefix_len: atoms.len(),
                    gdn_state: Arc::new(vec![(turn & 0xFF) as u8; 1024]),
                    tap_state: Arc::new(vec![0x55; 256]),
                    kv_blocks,
                };
                assert!(store.put_async_dedup(key, entry));
                keys.push(key);
                // Interleave polls to trigger concurrent `enforce_budget()` while worker is busy!
                store.poll_async_completions();
            }
            store.flush_pending();
            let st = store.stats();
            assert!(st.evictions > 0, "expected budget evictions to exercise deferred GC");
            assert_eq!(st.corrupt_quarantined, 0, "must have ZERO corrupt manifests");
            assert!(st.bytes_used <= budget, "bytes_used={} > budget={budget}", st.bytes_used);
            // Every surviving manifest MUST verify 100% cleanly!
            for &k in &keys {
                if store.contains(&k) {
                    assert!(store.get(&k).unwrap().is_some(), "surviving manifest must verify");
                }
            }
            assert_eq!(store.stats().corrupt_quarantined, 0);
        }

        // Reopen across simulated restart: ZERO corrupt manifests quarantined at startup!
        let mut reopened = L3NvmeStore::open(dir.path(), budget).unwrap();
        assert_eq!(reopened.stats().corrupt_quarantined, 0);
        assert!(reopened.stats().entries > 0);
        for &k in &keys {
            if reopened.contains(&k) {
                assert!(reopened.get(&k).unwrap().is_some());
            }
        }
        assert_eq!(reopened.stats().corrupt_quarantined, 0);
    }

    fn blk(fill: u8, valid: u8) -> L3KvBlockData {
        L3KvBlockData {
            valid_tokens: valid,
            stage_bytes: [vec![fill; 300], vec![fill.wrapping_add(1); 200]],
        }
    }

    fn key_for(n: u32, fp: &str) -> (Vec<PrefixAtom>, L3Key) {
        let atoms: Vec<PrefixAtom> = (0..n).map(|i| PrefixAtom::Token(TokenId(i))).collect();
        let key = L3Key::compute("m", fp, &atoms);
        (atoms, key)
    }

    fn wait_reads(store: &mut L3NvmeStore, n: usize) -> Vec<L3ReadCompletion> {
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        let mut out = Vec::new();
        while out.len() < n {
            out.extend(store.poll_reads());
            assert!(std::time::Instant::now() < deadline, "background reads did not finish");
            std::thread::sleep(Duration::from_millis(1));
        }
        out
    }

    /// (b) A key still queued for write-behind is served from the job's RAM copy: no
    /// `flush_pending`, no wait for the (slow) disk, and the bytes equal what was written.
    #[test]
    fn l3_pending_write_is_served_from_ram_without_flush() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = L3NvmeStore::open(dir.path(), 64 * 1024 * 1024).unwrap();
        // Every queued write waits 400 ms on the writer thread (a disk busy with fdatasync).
        store.set_write_delay_for_tests(Duration::from_millis(400));
        let (_, key_a) = key_for(128, "fp");
        let (_, key_b) = key_for(192, "fp");
        let entry_a = L3EntryData {
            prefix_len: 128,
            gdn_state: vec![7; 4096],
            tap_state: vec![9; 512],
            kv_blocks: vec![blk(1, 64), blk(2, 64)],
        };
        assert!(store.put_async(key_a, entry_a.clone()));
        // B references A's blocks by hash while A is still queued, plus one shared new block.
        let shared_blk: Arc<[Vec<u8>; 2]> = Arc::new([vec![3; 300], vec![4; 200]]);
        let entry_b = L3WriteEntry {
            prefix_len: 192,
            gdn_state: Arc::new(vec![8; 4096]),
            tap_state: Arc::new(vec![10; 512]),
            kv_blocks: vec![
                L3KvBlockInput::ExistingHash {
                    valid_tokens: 64,
                    hash: compute_kv_block_hash(&entry_a.kv_blocks[0]),
                },
                L3KvBlockInput::ExistingHash {
                    valid_tokens: 64,
                    hash: compute_kv_block_hash(&entry_a.kv_blocks[1]),
                },
                L3KvBlockInput::Shared {
                    valid_tokens: 64,
                    stage_bytes: Arc::clone(&shared_blk),
                },
            ],
        };
        assert!(store.put_async_dedup(key_b, entry_b));

        let t0 = std::time::Instant::now();
        let got = store.get(&key_a).unwrap().expect("pending key served");
        assert!(
            t0.elapsed() < Duration::from_millis(150),
            "served from RAM, not after the 400 ms write: {:?}",
            t0.elapsed()
        );
        assert_eq!(got, entry_a);
        assert_eq!(store.stats().pending_ram_hits, 1);
        assert_eq!(store.stats().async_writes_pending, 2, "nothing was flushed");

        // Async read of B: its hash-only blocks are not durable yet, so the read waits (without
        // blocking the caller) for A's write, then serves B from RAM + disk.
        let ticket = store
            .submit_read(key_b, None, HashSet::new())
            .expect("pending key accepted");
        assert!(store.poll_reads().is_empty(), "B cannot be served before A is durable");
        let done = wait_reads(&mut store, 1);
        assert_eq!(done[0].ticket, ticket);
        let b = done[0].data.as_ref().expect("B served");
        assert!(b.from_pending_ram, "B was still queued when its blocks became durable");
        assert_eq!(b.kv_blocks.len(), 3);
        assert_eq!(b.kv_blocks[0].data.as_deref(), Some(&entry_a.kv_blocks[0].stage_bytes));
        assert_eq!(b.kv_blocks[2].data.as_deref(), Some(&*shared_blk));
        assert_eq!(
            b.kv_blocks[2].hash,
            Some(compute_kv_block_hash_parts(64, &shared_blk)),
            "writer-pending Shared blocks are hashed by the reader"
        );
        assert_eq!(*b.gdn_state, vec![8; 4096]);
        store.set_write_delay_for_tests(Duration::ZERO);
        store.flush_pending();
        // Once durable, the same key reads back identically from disk.
        let from_disk = store.get(&key_b).unwrap().unwrap();
        assert_eq!(from_disk.kv_blocks[2].stage_bytes, *shared_blk);
        assert_eq!(store.stats().corrupt_quarantined, 0);
        store.audit().unwrap();
    }

    /// Background reads: verified data equals the synchronous read, skipped hashes carry no data,
    /// cancelled tickets are dropped, corrupt blocks are quarantined, and a key with a read in
    /// flight is never evicted by the budget.
    #[test]
    fn l3_background_reads_skip_cancel_quarantine_and_pin_against_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = L3NvmeStore::open(dir.path(), 0).unwrap();
        let (_, k1) = key_for(128, "fp");
        let e1 = L3EntryData {
            prefix_len: 128,
            gdn_state: vec![1; 2048],
            tap_state: vec![2; 128],
            kv_blocks: vec![blk(11, 64), blk(12, 64)],
        };
        store.put(k1, &e1).unwrap();
        let mut skip = HashSet::new();
        skip.insert(compute_kv_block_hash(&e1.kv_blocks[0]));
        store.set_read_delay_for_tests(Duration::from_millis(50));
        let signal = Arc::new(L3ReadReadySignal::default());
        assert!(!signal.is_ready());
        let t = store.submit_read_with_signal(k1, None, skip, Some(Arc::clone(&signal))).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !signal.is_ready() {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        }
        let done = store.poll_reads();
        assert_eq!(done.len(), 1);
        store.set_read_delay_for_tests(Duration::ZERO);
        assert_eq!(done[0].ticket, t);
        let p = done[0].data.as_ref().unwrap();
        assert!(!p.from_pending_ram);
        assert!(p.kv_blocks[0].data.is_none());
        assert_eq!(p.kv_blocks[1].data.as_deref(), Some(&e1.kv_blocks[1].stage_bytes));
        assert_eq!(store.stats().async_reads_completed, 1);

        // Cancel: the result is dropped on arrival and nothing stays in flight.
        store.set_read_delay_for_tests(Duration::from_millis(50));
        let t2 = store.submit_read(k1, None, HashSet::new()).unwrap();
        store.cancel_read(t2);
        std::thread::sleep(Duration::from_millis(120));
        assert!(store.poll_reads().is_empty());
        assert_eq!(store.reads_in_flight(), 0);
        store.set_read_delay_for_tests(Duration::ZERO);

        // Missing keys are refused up front.
        let (_, missing) = key_for(64, "other");
        assert!(store.submit_read(missing, None, HashSet::new()).is_none());

        // Corrupt block: the read fails cleanly and the manifest is quarantined.
        let bpath = block_path(dir.path(), &compute_kv_block_hash(&e1.kv_blocks[1]));
        let mut raw = fs::read(&bpath).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&bpath, raw).unwrap();
        let failed_signal = Arc::new(L3ReadReadySignal::default());
        store.submit_read_with_signal(k1, None, HashSet::new(), Some(Arc::clone(&failed_signal))).unwrap();
        let done = wait_reads(&mut store, 1);
        assert!(!failed_signal.is_ready());
        assert!(done[0].data.is_none());
        assert_eq!(store.stats().corrupt_quarantined, 1);
        assert!(!store.contains(&k1));
        store.flush_pending();
        store.audit().unwrap();

        // Eviction never takes a key whose read is in flight (it is the LRU victim here).
        let dir2 = tempfile::tempdir().unwrap();
        let entry_bytes = |n: u8| L3EntryData {
            prefix_len: 64,
            gdn_state: vec![n; 4096],
            tap_state: Vec::new(),
            kv_blocks: vec![blk(n, 64)],
        };
        let one = {
            let probe = tempfile::tempdir().unwrap();
            let mut st = L3NvmeStore::open(probe.path(), 0).unwrap();
            st.put(key_for(64, "a").1, &entry_bytes(1)).unwrap();
            st.stats().bytes_used
        };
        let mut store2 = L3NvmeStore::open(dir2.path(), one * 2 + one / 2).unwrap();
        let (_, ka) = key_for(64, "a");
        store2.put(ka, &entry_bytes(1)).unwrap();
        store2.set_read_delay_for_tests(Duration::from_millis(200));
        let ta = store2.submit_read(ka, None, HashSet::new()).unwrap();
        for n in 2..6u8 {
            let (_, k) = key_for(64, &format!("k{n}"));
            store2.put(k, &entry_bytes(n)).unwrap();
        }
        assert!(store2.stats().evictions >= 2, "budget evictions ran");
        assert!(store2.contains(&ka), "in-flight read key must survive eviction");
        let done = wait_reads(&mut store2, 1);
        assert_eq!(done[0].ticket, ta);
        assert!(done[0].data.is_some(), "read of the pinned key succeeds");
        assert_eq!(store2.stats().corrupt_quarantined, 0);
        store2.flush_pending();
        store2.audit().unwrap();
    }

    /// Budget eviction stays `O(log n)` per victim and every counter stays exact under churn
    /// (200+ entries, continuous evictions, unlinks on the writer thread).
    #[test]
    fn l3_lru_index_and_counters_stay_exact_under_eviction_churn() {
        let dir = tempfile::tempdir().unwrap();
        let entry = |i: u32| L3EntryData {
            prefix_len: 64,
            gdn_state: vec![(i & 0xFF) as u8; 1024],
            tap_state: vec![1; 64],
            kv_blocks: vec![blk((i % 7) as u8, 64)],
        };
        let one = {
            let probe = tempfile::tempdir().unwrap();
            let mut st = L3NvmeStore::open(probe.path(), 0).unwrap();
            st.put(key_for(64, "p").1, &entry(0)).unwrap();
            st.stats().bytes_used
        };
        let budget = one * 220;
        let mut store = L3NvmeStore::open(dir.path(), budget).unwrap();
        for i in 0..600u32 {
            let (_, k) = key_for(64, &format!("e{i}"));
            assert!(store.put_async(k, entry(i)));
            if i % 3 == 0 {
                store.poll_async_completions();
            }
            if i % 50 == 0 {
                store.flush_pending();
                store.audit().unwrap();
            }
        }
        store.flush_pending();
        store.audit().unwrap();
        let st = store.stats();
        assert!(st.entries >= 200, "entries={}", st.entries);
        assert!(st.evictions >= 250, "evictions={}", st.evictions);
        assert!(st.bytes_used <= budget);
        assert!(st.unlinks_offloaded > 0);
        assert_eq!(st.unlink_failures, 0);
        assert_eq!(st.corrupt_quarantined, 0);
        assert_eq!(st.async_flushes_dropped, 0);
        drop(store);
        let reopened = L3NvmeStore::open(dir.path(), budget).unwrap();
        assert_eq!(reopened.stats().entries, st.entries, "disk matches the accounting");
        assert_eq!(reopened.stats().corrupt_quarantined, 0);
        reopened.audit().unwrap();
    }
}
