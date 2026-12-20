use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vegart_core::ids::TOKENS_PER_BLOCK;
use vegart_core::{
    BlockId, CheckpointId, GdnHandle, KvSpillHandle, NodeId, PrefixAtom, Result, SlotId, StageId,
    TapHandle, VegaError,
};
use vegart_hip::StageBackend;

use crate::checkpoint_policy::{CheckpointKind, CheckpointPolicy};
use crate::l2_ram::{L2RamConfig, L2RamPool, L2RamStats};
use crate::l3_nvme::{
    L3BlockHash, L3Bytes, L3ExpectedShape, L3Key, L3KvBlockData, L3KvBlockInput, L3NvmeStore,
    L3PartialEntryData, L3ReadReadySignal, L3ReadTiming, L3Stats, L3WriteEntry, compute_kv_block_hash_parts,
};
use crate::paged_kv_pool::{CowForkOutcome, PagedKvPool, PoolStats};
use crate::parked_slots::{ParkKind, ParkedSlotTable};
use crate::radix_tree::{BlockLoc, GdnLoc, L3Admission, KvBlockRef, NodeCheckpoint, TapLoc, UnifiedRadixTree};

/// Opaque handle identifying a suspended sequence's pinned L2-RAM preemption snapshot.
///
/// Preempted snapshots live in a dedicated side table outside the radix tree so they are
/// strictly immune to radix eviction and never collide with shared prefix nodes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PreemptHandle(pub u64);

#[derive(Clone, Debug)]
struct PreemptedState {
    gdn: GdnHandle,
    taps: Option<TapHandle>,
    kv_blocks: Vec<(KvSpillHandle, u8)>,
}

/// Which HiCache tier served a restored prefix.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheTier {
    /// Cold uncached prefill (0 tokens restored).
    Miss,
    /// Zero-copy L1 VRAM KV/idx_pooled + L2 RAM FP32 GDN/taps (`~10-15 ms`).
    L1VramAndL2Gdn,
    /// Spilled L2 RAM KV + L2 RAM FP32 GDN/taps promoted back to L1 VRAM.
    L2RamFull,
    /// Cross-restart L3 NVMe content-addressed checkpoint promoted to L1 + L2 (`~40-90 ms`).
    L3Nvme,
    /// Parked idle slot already holding the checkpoint's exact GDN + taps: only the L1 CoW KV
    /// page table is wired (zero GDN H2D).
    L1Parked,
}

/// Configuration for the 3-Tier HiCache coordinator.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HiCacheConfig {
    pub model_id: String,
    /// Model artifact / geometry / state-layout fingerprint bound into L3 NVMe keys so changed
    /// weights or stage shapes never reuse stale NVMe checkpoints.
    pub layout_fingerprint: String,
    pub l1_block_capacity: u32,
    pub l2: L2RamConfig,
    pub l3_dir: Option<PathBuf>,
    pub l3_budget_bytes: u64,
    /// Workers for each of reading and writing one L3 checkpoint.
    #[serde(default = "one")]
    pub l3_io_threads: usize,
    pub policy: CheckpointPolicy,
    /// Automatically persist inserted checkpoints to L3 NVMe when `l3_dir` is configured.
    pub write_through_l3: bool,
    /// Free L1 blocks kept in reserve: any on-demand eviction frees this many extra blocks, and
    /// `maintain_l1_reserve` tops the pool up at drained points, so decode block crossings and
    /// speculative reservations allocate without spilling (`0` disables).
    #[serde(default)]
    pub l1_free_reserve_blocks: u32,
}

fn one() -> usize {
    1
}

impl Default for HiCacheConfig {
    fn default() -> Self {
        Self {
            model_id: "qwen3.8-flash-next".to_string(),
            layout_fingerprint: "default".to_string(),
            l1_block_capacity: 256,
            l2: L2RamConfig::default(),
            l3_dir: None,
            l3_budget_bytes: 200 * 1024 * 1024,
            l3_io_threads: 1,
            policy: CheckpointPolicy::default(),
            write_through_l3: true,
            l1_free_reserve_blocks: 0,
        }
    }
}

const TOKENS_PER_BLOCK_U8: u8 = TOKENS_PER_BLOCK as u8;

/// An L3 prefix must beat the in-memory radix match by at least this many tokens before the
/// scheduler waits for an asynchronous L3 read instead of restoring from L1/L2 right away.
pub const L3_RESTORE_MIN_GAIN_TOKENS: usize = TOKENS_PER_BLOCK as usize;

/// Background L3 prefix restore started by [`HiCache::begin_l3_restore`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct L3RestoreTicket(pub u64);

/// Progress of a background L3 prefix restore.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum L3RestoreState {
    /// The reader thread is still working (or waiting for a write it depends on).
    Pending,
    /// Verified data is in RAM: `complete_l3_restore` can admit the sequence.
    Ready,
    /// Missing, evicted or corrupt: fall back to the in-memory radix match or cold prefill.
    Failed,
}

/// A block of the matched in-memory checkpoint whose L3 hash is known, held (one extra ref)
/// while its restore is in flight so the reader can skip it.
#[derive(Copy, Clone, Debug)]
enum RestoreHold {
    L1(BlockId),
    L2(KvSpillHandle),
}

#[derive(Debug)]
struct PendingL3Restore {
    gain: usize,
    started: Instant,
    key: L3Key,
    target_len: usize,
    holds: HashMap<L3BlockHash, RestoreHold>,
    /// `None` while the read runs; `Some(None)` on a miss; `Some(Some(data))` when ready.
    result: Option<Option<L3PartialEntryData>>,
    read_timing: Option<L3ReadTiming>,
    ready_observed_at: Option<Instant>,
    ready_signal: Option<Arc<L3ReadReadySignal>>,
}

/// BLAKE3 hashes of freshly copied KV blocks, spread over a few scoped threads (a 1.5 MiB block
/// takes ~0.4 ms on one core; a 30-block turn would otherwise stall the engine thread ~12 ms).
fn hash_kv_blocks_parallel(blocks: &[(u8, [Vec<u8>; 2])]) -> Vec<L3BlockHash> {
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(8);
    if blocks.len() < 4 || threads < 2 {
        return blocks
            .iter()
            .map(|(v, b)| compute_kv_block_hash_parts(*v, b))
            .collect();
    }
    let chunk = blocks.len().div_ceil(threads);
    let mut out = vec![[0u8; 32]; blocks.len()];
    std::thread::scope(|scope| {
        for (src, dst) in blocks.chunks(chunk).zip(out.chunks_mut(chunk)) {
            scope.spawn(move || {
                for ((v, b), h) in src.iter().zip(dst.iter_mut()) {
                    *h = compute_kv_block_hash_parts(*v, b);
                }
            });
        }
    });
    out
}

/// Compute a deterministic backend layout fingerprint binding GDN, tap, vocab, and per-stage KV shapes.
pub fn backend_layout_fingerprint(backend: &dyn StageBackend, extra_tag: &str) -> String {
    format!(
        "{extra_tag}|vocab={}|gdn={}|tap={}|kv0={}|kv1={}",
        backend.vocab_size(),
        backend.gdn_snapshot_bytes(),
        backend.tap_snapshot_bytes(),
        backend.kv_block_bytes_stage(StageId::Stage0),
        backend.kv_block_bytes_stage(StageId::Stage1),
    )
}

/// Result of matching a prompt against L1/L2 in-memory radix tree + L3 NVMe index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixMatchResult {
    /// Longest prefix atoms matched in the radix tree (for LPM ordering).
    pub matched_tokens: usize,
    /// Exact prefix length that can be restored with a valid GDN state.
    pub usable_len: usize,
    /// In-memory radix node if the match came from L1/L2.
    pub radix_node: Option<NodeId>,
    /// L3 NVMe candidates (longest-first) if deeper matches were found on disk.
    pub l3_candidates: Vec<(usize, L3Key)>,
    /// Recommended fork-point offset to capture during prefill.
    pub fork_point: Option<usize>,
    /// Usable length of the in-memory radix match alone (`<= usable_len`).
    pub radix_usable_len: usize,
    /// Raw radix fork-point recommendation (before filtering against `usable_len`).
    pub radix_fork_point: Option<usize>,
}

impl PrefixMatchResult {
    /// Tokens the best L3 candidate adds over the in-memory radix match.
    pub fn l3_gain(&self) -> usize {
        self.l3_candidates
            .first()
            .map_or(0, |&(len, _)| len.saturating_sub(self.radix_usable_len))
    }

    /// The same match restricted to the in-memory radix tree (L3 candidates dropped).
    pub fn without_l3(&self) -> Self {
        Self {
            matched_tokens: self.matched_tokens,
            usable_len: self.radix_usable_len,
            radix_node: self.radix_node,
            l3_candidates: Vec::new(),
            fork_point: self.radix_fork_point.filter(|&fp| fp > self.radix_usable_len),
            radix_usable_len: self.radix_usable_len,
            radix_fork_point: self.radix_fork_point,
        }
    }
}

/// Live sequence state produced after restoring a prefix onto a slot.
#[derive(Clone, Debug)]
pub struct RestoredPrefix {
    pub restored_len: usize,
    /// Sequence-owned, pinned L1 `BlockId`s covering `0..restored_len`.
    pub blocks: Vec<BlockId>,
    pub tier: CacheTier,
    pub warm_taps_restored: bool,
}

/// Short-prefix admission and observed costs. Times are host microseconds.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ShortPrefixStats {
    pub min_us_per_mib: u64,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    pub sampled_prefill_tokens: u64,
    pub sampled_prefill_us: u64,
    pub evaluated: u64,
    pub protected: u64,
    pub deferred: u64,
    pub deferred_state_bytes: u64,
    pub second_uses: u64,
    pub promotion_enqueues: u64,
    pub promotion_errors: u64,
    pub promotion_us: u64,
    pub memory_restores: u64,
    pub disk_restores: u64,
    pub disk_restore_us: u64,
    pub disk_gain_tokens: u64,
}

impl ShortPrefixStats {
    fn defer(&mut self, kind: CheckpointKind, tokens: usize, state_bytes: usize) -> bool {
        if tokens > self.max_tokens.unwrap_or(256).min(256) {
            return false;
        }
        self.evaluated += 1;
        if !matches!(kind, CheckpointKind::RequestEnd | CheckpointKind::PeriodicGrid) {
            self.protected += 1;
            return false;
        }
        // Gross prefill time vs the non-deduplicable GDN + tap footprint.
        // Fail open until the first validated standalone prefill sample.
        if self.min_us_per_mib == 0 || self.sampled_prefill_tokens == 0 || self.sampled_prefill_us == 0 {
            return false;
        }
        let value = self.sampled_prefill_us as u128 * tokens as u128 * (1 << 20);
        let cost = (self.min_us_per_mib as u128 * state_bytes as u128)
            .saturating_mul(self.sampled_prefill_tokens as u128);
        value < cost
    }

    fn disk_restore(&mut self, len: usize, gain: usize, elapsed: std::time::Duration) {
        if len <= 256 {
            self.disk_restores += 1;
            self.disk_gain_tokens += gain as u64;
            self.disk_restore_us += elapsed.as_micros() as u64;
        }
    }
}

/// Cumulative timings and logical bytes for successful asynchronous L3 restores.
/// Timing fields are wall-clock microseconds summed across requests; they can
/// overlap across concurrent requests. Backend call times include synchronization.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct L3RestoreStats {
    pub count: u64,
    pub pending_ram: u64,
    pub restored_tokens: u64,
    /// Additional tokens compared with the RAM match at read submission.
    pub gain_tokens: u64,
    /// Additional tokens compared with the RAM match when admission actually starts.
    pub gain_at_admission_tokens: u64,
    pub engine_queue_us: u64,
    pub request_queue_us: u64,
    pub reader_queue_us: u64,
    pub file_io_us: u64,
    pub reader_validate_decode_us: u64,
    pub reader_other_us: u64,
    pub ready_wait_us: u64,
    /// From the reader finishing to the engine polling its result.
    pub ready_poll_us: u64,
    /// From the engine observing the result to successful slot admission.
    pub ready_admission_us: u64,
    pub shape_validation_us: u64,
    pub capacity_us: u64,
    pub kv_prepare_us: u64,
    pub kv_copy_us: u64,
    pub slot_reset_us: u64,
    pub gdn_copy_us: u64,
    pub tap_copy_us: u64,
    pub finalize_us: u64,
    pub total_us: u64,
    pub resumed_prefill_count: u64,
    pub resumed_prefill_complete_us: u64,
    pub file_read_bytes: u64,
    pub kv_copy_bytes: u64,
    pub gdn_copy_bytes: u64,
    pub tap_copy_bytes: u64,
}

/// Admission and promotion of additional message-boundary checkpoints.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BoundaryReuseStats {
    pub deferred: u64,
    pub deferred_state_bytes: u64,
    pub second_uses: u64,
    pub promotion_enqueues: u64,
    pub promotion_errors: u64,
    pub promotion_us: u64,
    pub evictions_before_reuse: u64,
}

/// Cumulative HiCache observability metrics exported on `/v1/status` and `/metrics`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HiCacheStats {
    #[serde(default)]
    pub l3_short: ShortPrefixStats,
    #[serde(default)]
    pub l3_boundary: BoundaryReuseStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l3_shadows: Option<Box<[crate::ShadowStats; 4]>>,
    pub l1_pool: PoolStats,
    pub l2_ram: L2RamStats,
    pub l3_nvme: Option<L3Stats>,
    #[serde(default)]
    pub l3_cold_evictions_skipped: u64,
    pub radix_nodes: usize,
    pub radix_checkpoints: usize,
    pub prefix_queries: u64,
    pub l1_hits: u64,
    pub l2_hits: u64,
    pub l3_hits: u64,
    pub misses: u64,
    pub restored_tokens_total: u64,
    pub checkpoints_inserted: u64,
    pub fork_points_captured: u64,
    pub l1_spills_to_l2: u64,
    pub l2_evictions_to_l3: u64,
    pub l2_preemptions: u64,
    pub l2_preempt_restores: u64,
    /// Admissions served by a parked idle slot (GDN + tail H2D restore skipped).
    #[serde(default)]
    pub gdn_l1_parked_hits: u64,
    /// Parked entries dropped because their slot was reused, written, or invalidated by an error.
    #[serde(default)]
    pub gdn_l1_parked_invalidations: u64,
    /// Parked slots right now.
    #[serde(default)]
    pub gdn_l1_parked_slots: usize,
    /// Message-boundary checkpoints parked device-to-device into an idle slot during prefill, and
    /// the parked hits that came from such a slot (the rest re-admitted a generation tip).
    #[serde(default)]
    pub gdn_l1_parked_message_boundaries: u64,
    #[serde(default)]
    pub gdn_l1_parked_hits_message_boundary: u64,
    /// Prefixes restored from L3 by the background reader (the engine never waited on disk).
    #[serde(default)]
    pub async_l3_restores: u64,
    #[serde(default)]
    pub l3_restore_timing: L3RestoreStats,
    #[serde(default)]
    pub async_l3_restores_started: u64,
    /// Background restores that fell back to the radix match or cold prefill (miss, corrupt,
    /// shape mismatch) and ones dropped because the client went away.
    #[serde(default)]
    pub async_l3_restore_fallbacks: u64,
    #[serde(default)]
    pub async_l3_restores_cancelled: u64,
    #[serde(default)]
    pub async_l3_redundant_reads: u64,
    #[serde(default)]
    pub async_l3_ready_prefill_yields: u64,
    /// Early returns for queued text before the normal asynchronous read starts.
    #[serde(default)]
    pub async_l3_arrival_prefill_yields: u64,
    #[serde(default)]
    pub async_l3_ready_vision_active_yields: u64,
    #[serde(default)]
    pub async_l3_ready_vision_queued_yields: u64,
    /// Background restores in flight right now.
    #[serde(default)]
    pub async_l3_restores_inflight: usize,
    /// L3 reads served from a queued write-behind job's RAM copy (no disk wait, no flush).
    #[serde(default)]
    pub l3_pending_ram_hits: u64,
    /// L1 free-block reserve target, top-ups at drained points and blocks they freed.
    #[serde(default)]
    pub l1_reserve_target: u32,
    #[serde(default)]
    pub l1_reserve_refills: u64,
    #[serde(default)]
    pub l1_reserve_refill_blocks: u64,
    /// `ensure_l1_free` calls that had to evict (on demand or for the reserve) and the spill
    /// batches (one D2H each) they issued.
    #[serde(default)]
    pub l1_evicting_calls: u64,
    #[serde(default)]
    pub l1_spill_batches: u64,
}

/// Unified 3-Tier HiCache coordinator owning L1 CoW VRAM `PagedKvPool`, `UnifiedRadixTree`,
/// L2 pinned RAM `L2RamPool`, dedicated L2 preemption snapshots, and optional L3 NVMe `L3NvmeStore`.
#[derive(Debug)]
pub struct HiCache {
    cfg: HiCacheConfig,
    l1: PagedKvPool,
    radix: UnifiedRadixTree,
    radix_generation: u64,
    l2: L2RamPool,
    l3: Option<L3NvmeStore>,
    /// Tracks already-persisted `(valid_tokens, L3BlockHash)` for immutable full (`64`-token) L1
    /// VRAM blocks so incremental multi-turn checkpoints skip redundant `1.5 MiB/block` D2H copies.
    /// Strictly invalidated on every L1 alloc, free, CoW copy, in-place append, or rollback.
    l1_l3_block_hashes: HashMap<BlockId, (u8, L3BlockHash)>,
    /// L3 content hashes of full spilled L2 KV blocks (carried over from `l1_l3_block_hashes` on
    /// spill), so L2-resident blocks can be skipped by L3 restores and referenced by hash.
    l2_kv_hashes: HashMap<KvSpillHandle, (u8, L3BlockHash)>,
    /// Background L3 restores keyed by their L3 read ticket.
    l3_restores: HashMap<u64, PendingL3Restore>,
    l3_recheck_gain: bool,
    l3_ready_yield: bool,
    persist_boundary_on_reuse: bool,
    /// `(radix_generation, free blocks)` of the last reserve top-up that could not reach the
    /// target: skipped until either changes, so a full pool is not rescanned every tick.
    reserve_stalled_at: Option<(u64, u32)>,
    preempted: HashMap<PreemptHandle, PreemptedState>,
    next_preempt_id: u64,
    /// Idle slots whose live GDN + taps equal one radix checkpoint (zero-VRAM GDN parking).
    parked: ParkedSlotTable,
    next_checkpoint_id: u64,
    stats: HiCacheStats,
}

impl HiCache {
    pub fn new(cfg: HiCacheConfig) -> Result<Self> {
        let l3 = match &cfg.l3_dir {
            Some(dir) => Some(L3NvmeStore::open_with_threads(dir, cfg.l3_budget_bytes, cfg.l3_io_threads)?),
            None => None,
        };
        let l1 = PagedKvPool::new(cfg.l1_block_capacity);
        let radix = UnifiedRadixTree::new(cfg.policy.fork_point_min_hits);
        let l2 = L2RamPool::new(cfg.l2);
        let cfg_reserve = cfg.l1_free_reserve_blocks;
        Ok(Self {
            cfg,
            l1,
            radix,
            radix_generation: 0,
            l2,
            l3,
            l1_l3_block_hashes: HashMap::new(),
            l2_kv_hashes: HashMap::new(),
            l3_restores: HashMap::new(),
            l3_recheck_gain: false,
            l3_ready_yield: false,
            persist_boundary_on_reuse: false,
            reserve_stalled_at: None,
            preempted: HashMap::new(),
            next_preempt_id: 1,
            parked: ParkedSlotTable::new(),
            next_checkpoint_id: 1,
            stats: HiCacheStats {
                l1_reserve_target: cfg_reserve,
                ..HiCacheStats::default()
            },
        })
    }

    /// Configure optional L3 analysis at engine startup, after recovering the live order.
    pub fn configure_l3(&mut self, shadow_budgets: bool, short_min_us_per_mib: u64) {
        if let Some(l3) = &mut self.l3 {
            self.stats.l3_short.min_us_per_mib = short_min_us_per_mib;
            if shadow_budgets {
                l3.enable_shadows();
            }
        }
    }

    /// Limit deferral independently of the measured cost per token.
    pub fn limit_short_admission(&mut self, max_tokens: Option<usize>) {
        self.stats.l3_short.max_tokens = max_tokens;
    }

    pub fn configure_l3_recheck(&mut self, enabled: bool) {
        self.l3_recheck_gain = enabled;
    }

    pub fn configure_boundary_reuse(&mut self, enabled: bool) {
        self.persist_boundary_on_reuse = enabled;
    }

    pub fn configure_l3_ready_yield(&mut self, enabled: bool) {
        self.l3_ready_yield = enabled;
    }

    pub fn record_l3_arrival_prefill_yield(&mut self) {
        self.stats.async_l3_arrival_prefill_yields += 1;
    }

    pub fn record_l3_ready_prefill_yield(&mut self) {
        self.stats.async_l3_ready_prefill_yields += 1;
    }

    pub fn record_l3_ready_vision_yield(&mut self, queued: bool) {
        if queued {
            self.stats.async_l3_ready_vision_queued_yields += 1;
        } else {
            self.stats.async_l3_ready_vision_active_yields += 1;
        }
    }

    pub fn record_l3_request_queue(&mut self, elapsed: std::time::Duration, engine_queue_us: u64) {
        self.stats.l3_restore_timing.engine_queue_us += engine_queue_us;
        self.stats.l3_restore_timing.request_queue_us += elapsed.as_micros() as u64;
    }

    pub fn record_l3_resumed_prefill(&mut self, elapsed: std::time::Duration) {
        self.stats.l3_restore_timing.resumed_prefill_count += 1;
        self.stats.l3_restore_timing.resumed_prefill_complete_us += elapsed.as_micros() as u64;
    }

    pub fn record_prefill(&mut self, tokens: usize, elapsed: std::time::Duration) {
        if self.l3.is_some() && tokens > 0 {
            self.stats.l3_short.sampled_prefill_tokens += tokens as u64;
            self.stats.l3_short.sampled_prefill_us += elapsed.as_micros() as u64;
        }
    }

    pub fn policy(&self) -> CheckpointPolicy {
        self.cfg.policy
    }

    /// Read-only check whether an exact restorable GDN checkpoint already exists in L1/L2 radix cache.
    pub fn has_exact_checkpoint(&self, atoms: &[PrefixAtom]) -> bool {
        !atoms.is_empty() && self.radix.peek_match_len(atoms).1 == atoms.len()
    }

    pub fn model_id(&self) -> &str {
        &self.cfg.model_id
    }

    pub fn l1_pool(&self) -> &PagedKvPool {
        &self.l1
    }

    pub fn l1_free_blocks(&self) -> u32 {
        self.l1.free_count()
    }

    pub fn radix(&self) -> &UnifiedRadixTree {
        &self.radix
    }

    pub fn radix_generation(&self) -> u64 {
        self.radix_generation
    }

    pub fn preempted_count(&self) -> usize {
        self.preempted.len()
    }

    /// Identity of the checkpoint currently stored at `node`, if any.
    pub fn checkpoint_id_of(&self, node: NodeId) -> Option<CheckpointId> {
        self.radix
            .get(node)
            .and_then(|n| n.checkpoint.as_ref())
            .map(|c| c.id)
    }

    pub fn parked_slots(&self) -> &ParkedSlotTable {
        &self.parked
    }

    /// Park free `slot`, which holds exactly the GDN + taps of `checkpoint` at `node` with nothing
    /// written to the slot since. Returns `false` (and leaves the slot unparked) when that
    /// checkpoint is no longer the one stored at `node`.
    pub fn park_slot(
        &mut self,
        slot: SlotId,
        node: NodeId,
        checkpoint: CheckpointId,
        kind: ParkKind,
    ) -> bool {
        let depth = self.radix.get(node).and_then(|n| {
            n.checkpoint
                .as_ref()
                .filter(|c| c.id == checkpoint)
                .map(|_| n.depth)
        });
        let Some(depth) = depth else {
            self.invalidate_parked_slot(slot);
            return false;
        };
        self.parked.park(slot, node, checkpoint, depth, kind);
        if kind == ParkKind::MessageBoundary {
            self.stats.gdn_l1_parked_message_boundaries += 1;
        }
        true
    }

    /// Drop the parked entry of `slot` (it is about to be written or reused).
    pub fn invalidate_parked_slot(&mut self, slot: SlotId) -> bool {
        let dropped = self.parked.take(slot).is_some();
        if dropped {
            self.stats.gdn_l1_parked_invalidations += 1;
        }
        dropped
    }

    /// Drop parked entries that can no longer hit: their checkpoint was replaced or evicted, or
    /// its GDN bytes left L2 RAM. Returns how many were dropped.
    pub fn prune_parked_slots(&mut self) -> usize {
        let radix = &self.radix;
        let n = self.parked.retain(|p| {
            radix
                .get(p.node)
                .and_then(|n| n.checkpoint.as_ref())
                .is_some_and(|c| c.id == p.checkpoint && matches!(c.gdn, GdnLoc::L2Ram(_)))
        });
        self.stats.gdn_l1_parked_invalidations += n as u64;
        n
    }

    /// Drop every parked entry (any backend quiesce or error).
    pub fn clear_parked_slots(&mut self) -> usize {
        let n = self.parked.clear();
        self.stats.gdn_l1_parked_invalidations += n as u64;
        n
    }

    /// The parked slot holding exactly the checkpoint that `restore_prefix(m)` would upload: an
    /// in-memory radix match with no deeper L3 candidate, whose checkpoint identity is unchanged
    /// since parking and whose GDN bytes are still in L2 RAM.
    pub fn parked_slot_for(&self, m: &PrefixMatchResult) -> Option<SlotId> {
        if m.usable_len == 0 || !m.l3_candidates.is_empty() {
            return None;
        }
        let node_id = m.radix_node?;
        let node = self.radix.get(node_id)?;
        if node.depth != m.usable_len {
            return None;
        }
        let cp = node.checkpoint.as_ref()?;
        if !matches!(cp.gdn, GdnLoc::L2Ram(_)) {
            return None;
        }
        self.parked.find_exact(node_id, cp.id)
    }

    /// Restore `m` onto `slot`, which `parked_slot_for(m)` returned: the slot already holds the
    /// checkpoint's GDN + taps, so only its L1 KV blocks are wired (and L2-spilled ones promoted).
    /// The parked entry is consumed; if it no longer matches, this is a plain `restore_prefix`.
    pub fn restore_prefix_parked(
        &mut self,
        backend: &dyn StageBackend,
        slot: SlotId,
        atoms: &[PrefixAtom],
        m: &PrefixMatchResult,
    ) -> Result<RestoredPrefix> {
        let expected = self.parked_slot_for(m);
        let entry = self.parked.take(slot);
        let from_boundary = entry.is_some_and(|e| e.kind == ParkKind::MessageBoundary);
        let target = match (entry, m.radix_node) {
            (Some(e), Some(node_id)) if expected == Some(slot) && e.node == node_id => self
                .radix
                .get(node_id)
                .and_then(|n| n.checkpoint.as_ref().map(|c| (n.depth, c.gdn, c.taps))),
            (Some(_), _) => {
                self.stats.gdn_l1_parked_invalidations += 1;
                None
            }
            (None, _) => None,
        };
        match (target, m.radix_node) {
            (Some((depth, GdnLoc::L2Ram(gdn_handle), taps)), Some(node_id)) => {
                let restored =
                    self.restore_l2_radix_node(backend, slot, node_id, depth, gdn_handle, taps, true, atoms)?;
                if from_boundary && restored.tier == CacheTier::L1Parked {
                    self.stats.gdn_l1_parked_hits_message_boundary += 1;
                }
                Ok(restored)
            }
            _ => self.restore_prefix(backend, slot, atoms, m),
        }
    }

    #[inline]
    fn alloc_l1_block(&mut self, pinned: bool) -> Result<BlockId> {
        let blk = self.l1.alloc(pinned)?;
        self.l1_l3_block_hashes.remove(&blk);
        Ok(blk)
    }

    #[inline]
    fn release_l1_block(&mut self, blk: BlockId, unpin: bool) -> Result<bool> {
        let freed = self.l1.release(blk, unpin)?;
        if freed {
            self.l1_l3_block_hashes.remove(&blk);
        }
        Ok(freed)
    }

    /// Release one ref of a spilled L2 KV block, forgetting its L3 hash once freed.
    fn release_l2_kv(&mut self, handle: KvSpillHandle) -> Result<bool> {
        let freed = self.l2.release_kv_block(handle)?;
        if freed {
            self.l2_kv_hashes.remove(&handle);
        }
        Ok(freed)
    }

    /// Block until all queued async L3 NVMe write-behind jobs are durable and indexed.
    pub fn flush_l3(&mut self) {
        if let Some(l3) = self.l3.as_mut() {
            l3.flush_pending();
        }
    }

    /// Count how many unique physical L1 blocks in `blocks` are exclusively owned (`ref_count == 1`),
    /// i.e., would be immediately reclaimed to the L1 free pool upon preemption.
    pub fn count_exclusively_owned_l1_blocks(&self, blocks: &[BlockId]) -> usize {
        let mut seen = HashSet::with_capacity(blocks.len());
        let mut count = 0usize;
        for &blk in blocks {
            if seen.insert(blk) && self.l1.ref_count(blk).unwrap_or(0) == 1 {
                count += 1;
            }
        }
        count
    }

    /// Fast `O(prompt_len)` read-only usable prefix length estimate for LPM scheduling priority.
    ///
    /// Returns the deepest in-memory usable GDN checkpoint length (tokens past the last GDN
    /// checkpoint must still re-run through all hybrid layers) without running full-prompt L3
    /// BLAKE3 scans on every waiting tick.
    pub fn peek_lpm_score(&self, atoms: &[PrefixAtom]) -> usize {
        let (_matched, usable) = self.radix.peek_match_len(atoms);
        usable
    }

    /// The caller excludes the final input token, just as normal admission does.
    pub fn peek_short_l3(&self, atoms: &[PrefixAtom], ram: usize, limit: usize, gain: usize) -> bool {
        let n = atoms.len() + 1;
        if limit == 0 || n.saturating_sub(ram) <= limit {
            return false;
        }
        let minimum = n.saturating_sub(limit)
            .max(ram.saturating_add(gain.max(L3_RESTORE_MIN_GAIN_TOKENS)));
        self.l3.as_ref().is_some_and(|store| store.has_published_prefix(
            &self.cfg.model_id, &self.cfg.layout_fingerprint, atoms, minimum,
        ))
    }

    /// Find the longest usable prefix match across L1/L2 radix tree AND L3 NVMe persistence.
    pub fn match_prefix(&mut self, atoms: &[PrefixAtom], allow_exact_len: bool) -> PrefixMatchResult {
        self.stats.prefix_queries += 1;
        let max_restore = if allow_exact_len {
            atoms.len()
        } else {
            atoms.len().saturating_sub(1)
        };
        if max_restore == 0 {
            return PrefixMatchResult {
                matched_tokens: 0,
                usable_len: 0,
                radix_node: None,
                l3_candidates: Vec::new(),
                fork_point: None,
                radix_usable_len: 0,
                radix_fork_point: None,
            };
        }

        let rm = self.radix.match_prefix(&atoms[..max_restore]);
        let mut usable_len = rm.usable_len;
        let radix_node = rm.usable_node;

        let l3_candidates = if let Some(l3) = self.l3.as_mut() {
            l3.find_matching_prefixes_desc(
                &self.cfg.model_id,
                &self.cfg.layout_fingerprint,
                &atoms[..max_restore],
                usable_len,
            )
        } else {
            Vec::new()
        };
        if let Some(&(best_l3_len, _)) = l3_candidates.first() {
            usable_len = best_l3_len;
        }

        PrefixMatchResult {
            matched_tokens: rm.matched_tokens.max(usable_len),
            usable_len,
            radix_node,
            l3_candidates,
            fork_point: rm.fork_point.filter(|&fp| fp > usable_len),
            radix_usable_len: rm.usable_len,
            radix_fork_point: rm.fork_point,
        }
    }

    /// Transactionally restore the matched prefix onto `slot`.
    ///
    /// Every L1/L2/L3 promotion, H2D block copy, and GDN/tap restore is staged before committing
    /// mutations to the radix tree or releasing old L2 handles; on ANY failure, all staged L1
    /// allocations/pins are rolled back cleanly so zero leaks or dangling handles can occur.
    pub fn restore_prefix(
        &mut self,
        backend: &dyn StageBackend,
        slot: SlotId,
        atoms: &[PrefixAtom],
        m: &PrefixMatchResult,
    ) -> Result<RestoredPrefix> {
        if m.usable_len == 0 {
            backend.reset_slot(slot)?;
            self.stats.misses += 1;
            return Ok(RestoredPrefix {
                restored_len: 0,
                blocks: Vec::new(),
                tier: CacheTier::Miss,
                warm_taps_restored: false,
            });
        }

        // Case 1: Try L3 NVMe candidates (longest-first); incompatible/corrupt entries fall back
        // to the next shorter L3 candidate or the in-memory radix node!
        for &(cand_len, l3_key) in &m.l3_candidates {
            if let Some(res) = self.restore_from_l3(backend, slot, atoms, cand_len, l3_key, m.radix_usable_len)? {
                self.stats.l3_hits += 1;
                self.stats.restored_tokens_total += res.restored_len as u64;
                return Ok(res);
            }
        }

        // Case 2: In-memory radix node restore (L1 CoW or transactional L2 RAM promotion)
        let Some(node_id) = m.radix_node else {
            backend.reset_slot(slot)?;
            self.stats.misses += 1;
            return Ok(RestoredPrefix {
                restored_len: 0,
                blocks: Vec::new(),
                tier: CacheTier::Miss,
                warm_taps_restored: false,
            });
        };

        let Some((node_depth, cp)) = self
            .radix
            .get(node_id)
            .and_then(|n| n.checkpoint.clone().map(|c| (n.depth, c)))
        else {
            backend.reset_slot(slot)?;
            self.stats.misses += 1;
            return Ok(RestoredPrefix {
                restored_len: 0,
                blocks: Vec::new(),
                tier: CacheTier::Miss,
                warm_taps_restored: false,
            });
        };

        if let GdnLoc::L3Nvme(l3_key) = cp.gdn {
            if let Some(res) = self.restore_from_l3(backend, slot, atoms, node_depth, l3_key, 0)? {
                self.stats.l3_hits += 1;
                self.stats.restored_tokens_total += res.restored_len as u64;
                return Ok(res);
            }
            backend.reset_slot(slot)?;
            self.stats.misses += 1;
            return Ok(RestoredPrefix {
                restored_len: 0,
                blocks: Vec::new(),
                tier: CacheTier::Miss,
                warm_taps_restored: false,
            });
        }

        let GdnLoc::L2Ram(gdn_handle) = cp.gdn else {
            unreachable!("L3 handled above");
        };
        self.restore_l2_radix_node(backend, slot, node_id, node_depth, gdn_handle, cp.taps, false, atoms)
    }

    /// Restore radix checkpoint `node_id` (GDN in L2 RAM) onto `slot`: retain its L1 KV blocks,
    /// promote L2-spilled blocks, then either upload the GDN + taps or, for a parked slot that
    /// already holds them (`parked`), only re-admit the slot without any GDN H2D.
    #[allow(clippy::too_many_arguments)]
    fn restore_l2_radix_node(
        &mut self,
        backend: &dyn StageBackend,
        slot: SlotId,
        node_id: NodeId,
        node_depth: usize,
        gdn_handle: GdnHandle,
        taps: Option<TapLoc>,
        parked: bool,
        atoms: &[PrefixAtom],
    ) -> Result<RestoredPrefix> {
        let cp = self
            .radix
            .get(node_id)
            .and_then(|n| n.checkpoint.clone())
            .ok_or_else(|| VegaError::Cache(format!("radix node {node_id} has no checkpoint")))?;
        // Fetch zero-copy Arc handles to GDN & tap bytes from L2 BEFORE touching L1 so a missing
        // handle fails cleanly (zero 113 MiB Vec clone / page-fault overhead on cache hits!).
        let gdn_bytes = self
            .l2
            .get_gdn_arc(gdn_handle)
            .ok_or_else(|| VegaError::Cache(format!("missing L2 GDN handle {gdn_handle}")))?;
        let tap_bytes = match taps {
            Some(TapLoc::L2Ram(th)) => self.l2.get_tap_arc(th),
            _ => None,
        };

        // Ensure L1 free capacity for all L2 blocks needing promotion
        let blocks_to_promote = cp
            .kv_blocks
            .iter()
            .filter(|b| matches!(b.loc, BlockLoc::L2Ram(_)))
            .count();
        if blocks_to_promote > 0 {
            self.ensure_l1_free_with_reserve(backend, blocks_to_promote, Some(node_id))?;
        }

        // Re-read checkpoint in case eviction touched anything (node_id was protected).
        let cp = self
            .radix
            .get(node_id)
            .and_then(|n| n.checkpoint.clone())
            .ok_or_else(|| VegaError::Cache("protected radix node vanished".into()))?;

        // Stage all L1 acquisitions & batched parallel H2D copies transactionally WITHOUT releasing any L2 handles yet!
        let mut seq_blocks: Vec<BlockId> = Vec::with_capacity(cp.kv_blocks.len());
        let mut staged_promotions: Vec<(usize, BlockId, KvSpillHandle, u8)> = Vec::new();
        let mut h2d_payloads: Vec<(BlockId, Arc<[Vec<u8>; 2]>)> = Vec::new();
        let mut readmitted = false;

        let stage_result: Result<()> = (|| {
            for (idx, blk_ref) in cp.kv_blocks.iter().enumerate() {
                match blk_ref.loc {
                    BlockLoc::L1Vram(blk_id) => {
                        self.l1.retain(blk_id, true)?;
                        seq_blocks.push(blk_id);
                    }
                    BlockLoc::L2Ram(spill_handle) => {
                        let (stage_bytes, _) =
                            self.l2.get_kv_block_arc(spill_handle).ok_or_else(|| {
                                VegaError::Cache(format!("missing L2 KV block {spill_handle}"))
                            })?;
                        let valid_toks = blk_ref.valid_tokens;
                        let dst_blk = self.l1.alloc(true)?;
                        self.l1_l3_block_hashes.remove(&dst_blk);
                        self.l1.set_valid_tokens(dst_blk, valid_toks)?;
                        seq_blocks.push(dst_blk);
                        staged_promotions.push((idx, dst_blk, spill_handle, valid_toks));
                        h2d_payloads.push((dst_blk, stage_bytes));
                    }
                    BlockLoc::L3Nvme { .. } => {
                        return Err(VegaError::Cache(
                            "unexpected L3 block inside in-memory L2 GDN checkpoint".into(),
                        ));
                    }
                }
            }
            if !h2d_payloads.is_empty() {
                let refs: Vec<(BlockId, &[Vec<u8>; 2])> =
                    h2d_payloads.iter().map(|(b, d)| (*b, &**d)).collect();
                backend.copy_kv_blocks_h2d(&refs)?;
            }

            // A parked slot already holds this checkpoint's exact GDN + taps: re-admit it in place.
            // Any refusal (state mismatch, unsupported backend) falls back to the full upload.
            if parked {
                match backend.readmit_parked_slot(slot, Some(gdn_bytes.as_slice())) {
                    Ok(()) => {
                        readmitted = true;
                        return Ok(());
                    }
                    Err(e) => {
                        tracing::warn!(%slot, error = %e, "parked slot re-admit refused; restoring GDN");
                    }
                }
            }
            // Restore exact FP32 GDN + warm DFlash2 taps BEFORE committing promotions!
            // Skip redundant 113 MiB `reset_slot` memset when BOTH GDN and taps overwrite 100% of slot state.
            if tap_bytes.is_none() {
                backend.reset_slot(slot)?;
            }
            backend.restore_slot_gdn(slot, &gdn_bytes)?;
            if let Some(ref tb) = tap_bytes {
                backend.restore_slot_taps(slot, tb)?;
            }
            Ok(())
        })();

        if let Err(e) = stage_result {
            // Roll back EVERY L1 retain/alloc acquired during this failed restore!
            let _ = self.release_sequence_blocks(&seq_blocks);
            return Err(e);
        }

        // Commit phase (all fallible backend operations succeeded!):
        // Publish promoted L1 blocks into radix node and release replaced L2 handles.
        let promoted_any = !staged_promotions.is_empty();
        if promoted_any {
            let mut updated_refs = cp.kv_blocks.clone();
            for (idx, dst_blk, spill_handle, valid_toks) in staged_promotions {
                self.l1.retain(dst_blk, false)?;
                if let Some(&hash) = self.l2_kv_hashes.get(&spill_handle) {
                    self.l1_l3_block_hashes.insert(dst_blk, hash);
                }
                let _ = self.release_l2_kv(spill_handle);
                updated_refs[idx] = KvBlockRef {
                    loc: BlockLoc::L1Vram(dst_blk),
                    valid_tokens: valid_toks,
                };
            }
            if let Some(node) = self.radix.get_mut(node_id) {
                if let Some(ncp) = node.checkpoint.as_mut() {
                    ncp.kv_blocks = updated_refs;
                }
            }
        }

        // Even a restored-from-disk or RAM-only checkpoint can lack a stored L3 key.
        // Match the exact restored prefix, never a speculative longer candidate.
        if let Some(l3) = &mut self.l3 {
            if node_depth <= 256 {
                self.stats.l3_short.memory_restores += 1;
            }
            let key = cp.l3_key.or_else(|| {
                if !l3.track_length(node_depth) {
                    return None;
                }
                let prefix = atoms.get(..node_depth)?;
                Some(L3Key::compute(&self.cfg.model_id, &self.cfg.layout_fingerprint, prefix))
            });
            if let Some(key) = key {
                l3.memory_hit(&key);
            }
        }
        if let Some(snapshot) = self.radix.get_mut(node_id).and_then(|n| n.checkpoint.as_mut()) {
            snapshot.l3_admission = L3Admission::Reused;
        }
        if cp.l3_admission == L3Admission::Deferred {
            self.stats.l3_short.second_uses += 1;
            let start = Instant::now();
            // The restore is committed. A failed optional write must not invalidate it.
            match self.flush_node_to_l3_if_needed(backend, node_id) {
                Ok(true) => self.stats.l3_short.promotion_enqueues += 1,
                Ok(false) => {}
                Err(_) => self.stats.l3_short.promotion_errors += 1,
            }
            self.stats.l3_short.promotion_us += start.elapsed().as_micros() as u64;
        }

        if cp.l3_admission == L3Admission::DeferredBoundary {
            self.stats.l3_boundary.second_uses += 1;
            let start = Instant::now();
            match self.flush_node_to_l3_if_needed(backend, node_id) {
                Ok(true) => self.stats.l3_boundary.promotion_enqueues += 1,
                Ok(false) => {}
                Err(_) => self.stats.l3_boundary.promotion_errors += 1,
            }
            self.stats.l3_boundary.promotion_us += start.elapsed().as_micros() as u64;
        }

        let tier = if readmitted {
            self.stats.gdn_l1_parked_hits += 1;
            CacheTier::L1Parked
        } else if promoted_any {
            self.stats.l2_hits += 1;
            CacheTier::L2RamFull
        } else {
            self.stats.l1_hits += 1;
            CacheTier::L1VramAndL2Gdn
        };
        self.stats.restored_tokens_total += node_depth as u64;

        Ok(RestoredPrefix {
            restored_len: node_depth,
            blocks: seq_blocks,
            tier,
            warm_taps_restored: tap_bytes.is_some(),
        })
    }

    // Called only after shape validation, slot restore and all block transfers succeeded.
    #[allow(clippy::too_many_arguments)]
    fn accept_l3(
        &mut self,
        backend: &dyn StageBackend,
        prefix: &[PrefixAtom],
        blocks: &[BlockId],
        partial: L3PartialEntryData,
        key: L3Key,
        gain: usize,
        elapsed: std::time::Duration,
    ) {
        if let Some(l3) = &mut self.l3 {
            l3.commit_restore(&key, partial.from_pending_ram, gain, elapsed);
            if !partial.from_pending_ram {
                self.stats.l3_short.disk_restore(prefix.len(), gain, elapsed);
            }
        }
        // Best effort. Keep the known key to avoid hashing a long prompt on every sibling.
        if let Ok(id) = self.insert_checkpoint(
            backend, prefix, blocks, partial.gdn_state, partial.tap_state, false, false,
        ) {
            if let Some(cp) = self.radix.get_mut(id).and_then(|n| n.checkpoint.as_mut()) {
                cp.l3_key = Some(key);
            }
        }
    }

    fn restore_from_l3(
        &mut self,
        backend: &dyn StageBackend,
        slot: SlotId,
        atoms: &[PrefixAtom],
        expected_len: usize,
        key: L3Key,
        resident_len: usize,
    ) -> Result<Option<RestoredPrefix>> {
        let started = Instant::now();
        let Some(l3) = self.l3.as_mut() else {
            return Ok(None);
        };
        let expected_blocks = expected_len.div_ceil(TOKENS_PER_BLOCK as usize);
        let expected_shape = L3ExpectedShape {
            prefix_len: expected_len,
            num_kv_blocks: expected_blocks,
            gdn_len: backend.gdn_snapshot_bytes(),
            tap_len: backend.tap_snapshot_bytes(),
        };
        // Header shape is validated BEFORE allocating or decoding the full L3 body!
        let empty_skip = HashSet::new();
        let Some(partial) = l3.read_for_restore(&key, Some(expected_shape), &empty_skip)? else {
            return Ok(None);
        };

        // Validate per-block byte sizes & valid_tokens against live backend BEFORE allocating L1 blocks!
        let expected_s0 = backend.kv_block_bytes_stage(StageId::Stage0);
        let expected_s1 = backend.kv_block_bytes_stage(StageId::Stage1);
        let shape_valid = partial.prefix_len == expected_len
            && partial.gdn_state.len() == expected_shape.gdn_len
            && (partial.tap_state.is_empty() || partial.tap_state.len() == expected_shape.tap_len)
            && partial.kv_blocks.len() == expected_blocks
            && partial.kv_blocks.iter().enumerate().all(|(i, b)| {
                let exp_valid = if i + 1 == expected_blocks {
                    let r = expected_len % (TOKENS_PER_BLOCK as usize);
                    if r == 0 { TOKENS_PER_BLOCK as u8 } else { r as u8 }
                } else {
                    TOKENS_PER_BLOCK as u8
                };
                b.valid_tokens == exp_valid
                    && b.data.as_ref().is_some_and(|d| {
                        d[0].len() == expected_s0 && d[1].len() == expected_s1
                    })
            });

        if !shape_valid {
            tracing::warn!(
                "L3 checkpoint shape incompatible with active backend; quarantining"
            );
            if let Some(l3) = self.l3.as_mut() {
                l3.quarantine(&key);
            }
            return Ok(None);
        }

        self.ensure_l1_free_with_reserve(backend, partial.kv_blocks.len(), None)?;
        let mut seq_blocks = Vec::with_capacity(partial.kv_blocks.len());

        let stage_res: Result<()> = (|| {
            let mut h2d_transfers = Vec::with_capacity(partial.kv_blocks.len());
            for rb in &partial.kv_blocks {
                let blk_data = rb.data.as_ref().expect("no skipped blocks");
                let blk = self.l1.alloc(true)?;
                self.l1_l3_block_hashes.remove(&blk);
                self.l1.set_valid_tokens(blk, rb.valid_tokens)?;
                seq_blocks.push(blk);
                h2d_transfers.push((blk, &**blk_data));
            }
            if !h2d_transfers.is_empty() {
                backend.copy_kv_blocks_h2d(&h2d_transfers)?;
            }
            backend.reset_slot(slot)?;
            backend.restore_slot_gdn(slot, &partial.gdn_state)?;
            if !partial.tap_state.is_empty() {
                backend.restore_slot_taps(slot, &partial.tap_state)?;
            }
            Ok(())
        })();

        if let Err(e) = stage_res {
            let _ = self.release_sequence_blocks(&seq_blocks);
            return Err(e);
        }

        // Record immutable full-block L3 hashes so subsequent turns extending this restored prefix
        // reuse these blocks with zero redundant GPU D2H!
        for (&blk, rb) in seq_blocks.iter().zip(partial.kv_blocks.iter()) {
            if let (TOKENS_PER_BLOCK_U8, Some(bhash)) = (rb.valid_tokens, rb.hash) {
                self.l1_l3_block_hashes.insert(blk, (rb.valid_tokens, bhash));
            }
        }

        let warm_taps_restored = !partial.tap_state.is_empty();

        self.accept_l3(backend, &atoms[..expected_len], &seq_blocks, partial, key,
                       expected_len.saturating_sub(resident_len), started.elapsed());

        Ok(Some(RestoredPrefix {
            restored_len: expected_len,
            blocks: seq_blocks,
            tier: CacheTier::L3Nvme,
            warm_taps_restored,
        }))
    }

    /// Ensure an active sequence owns private/writable L1 blocks covering `0..target_len` tokens.
    ///
    /// Computes exact L1 demand from real `ref_count > 1` sharing (never over-reserving a spare
    /// block for an exclusively owned partial tail!) and performs transactional CoW forks.
    pub fn ensure_sequence_blocks_for_append(
        &mut self,
        backend: &dyn StageBackend,
        blocks: &mut Vec<BlockId>,
        current_len: usize,
        target_len: usize,
    ) -> Result<()> {
        if target_len <= current_len {
            return Ok(());
        }

        let rem = current_len % (TOKENS_PER_BLOCK as usize);
        let required_total = target_len.div_ceil(TOKENS_PER_BLOCK as usize);
        let new_tail_blocks = required_total.saturating_sub(blocks.len());

        let needs_cow = rem != 0
            && blocks
                .last()
                .is_some_and(|&b| self.l1.ref_count(b).unwrap_or(0) > 1);
        let initial_demand = new_tail_blocks + usize::from(needs_cow);

        if initial_demand > 0 && (self.l1.free_count() as usize) < initial_demand {
            // Evict cold L1 blocks; note that evicting a radix node sharing `blocks.last()`
            // may reduce `ref_count` to 1, eliminating the CoW copy demand!
            let _ = self.ensure_l1_free_with_reserve(backend, initial_demand, None);
        }

        // If the trailing partial block is STILL shared only with cached radix nodes and we have
        // zero spare blocks for a CoW copy (e.g., 1-block L1 pool with a prompt-end checkpoint),
        // shed cache-only radix references to `blocks.last()` so the active sequence can append
        // in place without stalling!
        if rem != 0 {
            if let Some(&tail_blk) = blocks.last() {
                if self.l1.ref_count(tail_blk).unwrap_or(0) > 1
                    && (self.l1.free_count() as usize) < new_tail_blocks + 1
                {
                    self.shed_radix_refs_for_block(backend, tail_blk)?;
                }
            }
        }

        // Re-evaluate actual CoW need AFTER eviction & cache-ref shedding!
        let still_needs_cow = rem != 0
            && blocks
                .last()
                .is_some_and(|&b| self.l1.ref_count(b).unwrap_or(0) > 1);
        let actual_demand = new_tail_blocks + usize::from(still_needs_cow);
        if (self.l1.free_count() as usize) < actual_demand {
            self.ensure_l1_free_with_reserve(backend, actual_demand, None)?;
        }

        // Step 1: Transactionally CoW-fork shared partial trailing block BEFORE writing into its tail!
        if still_needs_cow {
            if let Some(last) = blocks.last_mut() {
                if let CowForkOutcome::Copied { dst, .. } =
                    self.l1.cow_fork_if_shared(*last, rem as u8, true, |src, dst, valid| {
                        backend.cow_copy_partial_block(src, dst, usize::from(valid))
                    })?
                {
                    self.l1_l3_block_hashes.remove(&dst);
                    *last = dst;
                }
            }
        }

        // Step 2: Allocate any new blocks needed to reach `target_len` (transactional on error)
        let mut newly_allocated = Vec::with_capacity(new_tail_blocks);
        while blocks.len() + newly_allocated.len() < required_total {
            match self.alloc_l1_block(true) {
                Ok(b) => newly_allocated.push(b),
                Err(e) => {
                    for b in newly_allocated {
                        let _ = self.release_l1_block(b, true);
                    }
                    return Err(e);
                }
            }
        }
        blocks.extend(newly_allocated);

        // Update valid_tokens metadata for exclusively-owned blocks (invalidating cached L3 hash on mutation!)
        for (i, &blk) in blocks.iter().enumerate() {
            let blk_start = i * (TOKENS_PER_BLOCK as usize);
            let valid = target_len
                .saturating_sub(blk_start)
                .min(TOKENS_PER_BLOCK as usize) as u8;
            if self.l1.ref_count(blk)? == 1 {
                if self.l1.valid_tokens(blk)? != valid {
                    self.l1_l3_block_hashes.remove(&blk);
                }
                self.l1.set_valid_tokens(blk, valid)?;
            }
        }

        Ok(())
    }

    /// Truncate/rollback an active sequence's blocks from `old_len` back to `new_len`.
    pub fn rollback_sequence_blocks(
        &mut self,
        blocks: &mut Vec<BlockId>,
        new_len: usize,
    ) -> Result<()> {
        let keep = new_len.div_ceil(TOKENS_PER_BLOCK as usize);
        while blocks.len() > keep {
            let blk = blocks.pop().unwrap();
            self.release_l1_block(blk, true)?;
        }
        if let Some(&last) = blocks.last() {
            let rem = new_len % (TOKENS_PER_BLOCK as usize);
            let valid = if rem == 0 {
                TOKENS_PER_BLOCK as u8
            } else {
                rem as u8
            };
            if self.l1.ref_count(last)? == 1 {
                self.l1_l3_block_hashes.remove(&last);
                self.l1.set_valid_tokens(last, valid)?;
            }
        }
        Ok(())
    }

    /// Release and unpin all L1 blocks owned by a completed or cancelled sequence.
    pub fn release_sequence_blocks(&mut self, blocks: &[BlockId]) -> Result<()> {
        for &blk in blocks {
            self.release_l1_block(blk, true)?;
        }
        Ok(())
    }

    /// Transactionally insert a newly captured exact prefix checkpoint (GDN + DFlash2 taps + CoW L1 KV blocks)
    /// into the `UnifiedRadixTree`, rolling back ALL staged L1/L2 acquisitions if any step fails.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_checkpoint(
        &mut self,
        backend: &dyn StageBackend,
        prefix_atoms: &[PrefixAtom],
        sequence_blocks: &[BlockId],
        gdn_state: impl Into<L3Bytes>,
        tap_state: impl Into<L3Bytes>,
        is_fork_point: bool,
        persist_to_l3: bool,
    ) -> Result<NodeId> {
        let priority = if is_fork_point {
            CheckpointKind::ForkPoint
        } else {
            CheckpointKind::RequestEnd
        };
        self.insert_checkpoint_with_priority(
            backend,
            prefix_atoms,
            sequence_blocks,
            gdn_state,
            tap_state,
            priority,
            persist_to_l3,
        )
    }

    /// Transactionally insert a checkpoint carrying an explicit `CheckpointKind` eviction priority.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_checkpoint_with_priority(
        &mut self,
        backend: &dyn StageBackend,
        prefix_atoms: &[PrefixAtom],
        sequence_blocks: &[BlockId],
        gdn_state: impl Into<L3Bytes>,
        tap_state: impl Into<L3Bytes>,
        priority: CheckpointKind,
        persist_to_l3: bool,
    ) -> Result<NodeId> {
        // Shared, never copied: the same bytes back the L2 entry and the L3 write-behind job.
        let gdn_state: L3Bytes = gdn_state.into();
        let tap_state: L3Bytes = tap_state.into();
        let is_fork_point = priority == CheckpointKind::ForkPoint;
        let prefix_len = prefix_atoms.len();
        if prefix_len == 0 {
            return Err(VegaError::Cache("empty checkpoint prefix".into()));
        }
        let needed_blocks = prefix_len.div_ceil(TOKENS_PER_BLOCK as usize);
        if sequence_blocks.len() < needed_blocks {
            return Err(VegaError::Cache(format!(
                "sequence has {} blocks, need {needed_blocks} for prefix_len={prefix_len}",
                sequence_blocks.len()
            )));
        }
        // Validate every referenced L1 block is currently allocated before staging anything!
        for &blk in &sequence_blocks[..needed_blocks] {
            if self.l1.ref_count(blk)? == 0 {
                return Err(VegaError::Cache(format!(
                    "cannot checkpoint unallocated L1 block {blk}"
                )));
            }
        }

        // Perform incremental fallible batched L3 D2H copies BEFORE modifying L1 refcounts or L2 pools!
        // Immutable full (`64`-token) prefix blocks already backed by L3 are referenced by content hash
        // (`ExistingHash`), cutting multi-turn agentic KV D2H from ~400 MB down to only newly appended blocks!
        let mut l3_already_present_key: Option<L3Key> = None;
        let mut newly_hashed_full_blocks: Vec<(BlockId, L3BlockHash)> = Vec::new();
        let state_bytes = gdn_state.len() + tap_state.len();
        let defer_l3 = self.l3.as_ref().is_some_and(|l3| {
            self.stats.l3_short.defer(priority, prefix_len, state_bytes)
                && !l3.contains(&L3Key::compute(&self.cfg.model_id, &self.cfg.layout_fingerprint, prefix_atoms))
        });
        let defer_boundary = self.persist_boundary_on_reuse
            && self.l3.is_some()
            && priority == CheckpointKind::PenultimateMessageBoundary;
        let write_through = persist_to_l3 && self.cfg.write_through_l3 && !defer_l3 && !defer_boundary;
        let l3_payload = if let Some(l3) = self.l3.as_mut().filter(|l3| write_through && l3.accepting_writes()) {
            let key = L3Key::compute(
                &self.cfg.model_id,
                &self.cfg.layout_fingerprint,
                prefix_atoms,
            );
            l3.poll_async_completions();
            if l3.contains(&key) {
                l3_already_present_key = Some(key);
                None
            } else {
                let full_toks = TOKENS_PER_BLOCK as u8;
                let mut kv_inputs: Vec<Option<L3KvBlockInput>> = vec![None; needed_blocks];
                let mut d2h_plan: Vec<(usize, BlockId, u8)> = Vec::new();
                for (i, &blk) in sequence_blocks[..needed_blocks].iter().enumerate() {
                    let valid = if i + 1 == needed_blocks {
                        let r = prefix_len % (TOKENS_PER_BLOCK as usize);
                        if r == 0 { full_toks } else { r as u8 }
                    } else {
                        full_toks
                    };
                    if valid == full_toks {
                        if let Some(&(cached_v, bhash)) = self.l1_l3_block_hashes.get(&blk) {
                            if cached_v == full_toks && l3.has_block_available(&bhash) {
                                kv_inputs[i] = Some(L3KvBlockInput::ExistingHash {
                                    valid_tokens: full_toks,
                                    hash: bhash,
                                });
                                continue;
                            }
                        }
                    }
                    d2h_plan.push((i, blk, valid));
                }

                let d2h_res: Result<Vec<[Vec<u8>; 2]>> = if d2h_plan.is_empty() {
                    Ok(Vec::new())
                } else {
                    let d2h_ids: Vec<BlockId> = d2h_plan.iter().map(|&(_, b, _)| b).collect();
                    backend.copy_kv_blocks_d2h(&d2h_ids)
                };

                match d2h_res {
                    Ok(new_stage_bytes) => {
                        let fresh: Vec<(u8, [Vec<u8>; 2])> = d2h_plan
                            .iter()
                            .map(|&(_, _, valid)| valid)
                            .zip(new_stage_bytes)
                            .collect();
                        let hashes = hash_kv_blocks_parallel(&fresh);
                        for (((slot_i, blk, valid), (_, stage_bytes)), hash) in
                            d2h_plan.into_iter().zip(fresh).zip(hashes)
                        {
                            if valid == full_toks {
                                newly_hashed_full_blocks.push((blk, hash));
                            }
                            let data = L3KvBlockData {
                                valid_tokens: valid,
                                stage_bytes,
                            };
                            kv_inputs[slot_i] = Some(L3KvBlockInput::Raw { hash, data });
                        }
                        let kv_blocks: Vec<L3KvBlockInput> =
                            kv_inputs.into_iter().map(|o| o.expect("all slots filled")).collect();
                        Some((
                            key,
                            L3WriteEntry {
                                prefix_len,
                                gdn_state: Arc::clone(&gdn_state),
                                tap_state: Arc::clone(&tap_state),
                                kv_blocks,
                            },
                        ))
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "L3 write-through incremental D2H copy skipped");
                        None
                    }
                }
            }
        } else {
            None
        };

        // Ensure L2 has room for GDN + optional tap
        self.ensure_l2_gdn_and_tap_free(backend)?;

        // Stage L2 GDN, L2 Tap, and L1 retains with explicit rollback on error!
        let gdn_handle = self.l2.insert_gdn_arc(gdn_state)?;
        let tap_loc = if !tap_state.is_empty() {
            match self.l2.insert_tap_arc(tap_state) {
                Ok(h) => Some(TapLoc::L2Ram(h)),
                Err(e) => {
                    let _ = self.l2.release_gdn(gdn_handle);
                    return Err(e);
                }
            }
        } else {
            None
        };

        let mut retained_l1 = Vec::with_capacity(needed_blocks);
        let mut kv_refs = Vec::with_capacity(needed_blocks);
        for (i, &blk) in sequence_blocks[..needed_blocks].iter().enumerate() {
            if let Err(e) = self.l1.retain(blk, false) {
                for rblk in retained_l1 {
                    let _ = self.l1.release(rblk, false);
                }
                let _ = self.l2.release_gdn(gdn_handle);
                if let Some(TapLoc::L2Ram(th)) = tap_loc {
                    let _ = self.l2.release_tap(th);
                }
                return Err(e);
            }
            retained_l1.push(blk);
            let valid = if i + 1 == needed_blocks {
                let r = prefix_len % (TOKENS_PER_BLOCK as usize);
                if r == 0 { TOKENS_PER_BLOCK as u8 } else { r as u8 }
            } else {
                TOKENS_PER_BLOCK as u8
            };
            kv_refs.push(KvBlockRef {
                loc: BlockLoc::L1Vram(blk),
                valid_tokens: valid,
            });
        }

        // Non-blocking bounded async write-behind flush to L3 NVMe (zero fsync stall on hot path!)
        let l3_key = if let Some(key) = l3_already_present_key {
            Some(key)
        } else if let (Some(l3), Some((key, entry))) = (self.l3.as_mut(), l3_payload) {
            if l3.put_async_dedup(key, entry) {
                for (blk, bhash) in newly_hashed_full_blocks {
                    self.l1_l3_block_hashes
                        .insert(blk, (TOKENS_PER_BLOCK as u8, bhash));
                }
                Some(key)
            } else {
                None
            }
        } else {
            None
        };

        let cp_id = CheckpointId::new(self.next_checkpoint_id);
        self.next_checkpoint_id += 1;
        let cp = NodeCheckpoint {
            id: cp_id,
            l3_admission: if defer_boundary {
                L3Admission::DeferredBoundary
            } else if defer_l3 {
                L3Admission::Deferred
            } else {
                L3Admission::Cold
            },
            gdn: GdnLoc::L2Ram(gdn_handle),
            taps: tap_loc,
            kv_blocks: kv_refs,
            is_fork_point,
            priority,
            l3_key,
        };

        let (node_id, prev_cp) = match self.radix.insert_checkpoint(prefix_atoms, cp) {
            Ok(res) => res,
            Err(e) => {
                for rblk in retained_l1 {
                    let _ = self.release_l1_block(rblk, false);
                }
                let _ = self.l2.release_gdn(gdn_handle);
                if let Some(TapLoc::L2Ram(th)) = tap_loc {
                    let _ = self.l2.release_tap(th);
                }
                return Err(e);
            }
        };
        if let Some(old) = prev_cp {
            self.release_checkpoint_resources(&old)?;
        }

        self.radix_generation = self.radix_generation.wrapping_add(1);
        self.stats.checkpoints_inserted += 1;
        if defer_l3 {
            self.stats.l3_short.deferred += 1;
            self.stats.l3_short.deferred_state_bytes += state_bytes as u64;
        }
        if defer_boundary {
            self.stats.l3_boundary.deferred += 1;
            self.stats.l3_boundary.deferred_state_bytes += state_bytes as u64;
        }
        if is_fork_point {
            self.stats.fork_points_captured += 1;
        }
        Ok(node_id)
    }

    /// Zero-loss L2-RAM preemption: snapshot an active sequence's live GDN, DFlash2 taps, and
    /// physical L1 KV blocks into a dedicated un-evictable L2 preemption entry, releasing all of
    /// its L1 pins immediately so higher-priority/older sequences can complete without OOM failure.
    pub fn preempt_sequence_to_l2(
        &mut self,
        backend: &dyn StageBackend,
        slot: SlotId,
        blocks: &[BlockId],
        valid_len: usize,
    ) -> Result<PreemptHandle> {
        if blocks.is_empty() {
            return Err(VegaError::InvalidRequest(
                "cannot preempt sequence holding zero L1 blocks".into(),
            ));
        }

        let gdn_bytes = backend.snapshot_slot_gdn(slot)?;
        let tap_bytes = backend.snapshot_slot_taps(slot)?;
        let raw_kv = backend.copy_kv_blocks_d2h(blocks)?;
        let kv_payloads: Vec<([Vec<u8>; 2], u8)> = raw_kv
            .into_iter()
            .enumerate()
            .map(|(i, stage_bytes)| {
                let blk_start = i * (TOKENS_PER_BLOCK as usize);
                let valid = valid_len
                    .saturating_sub(blk_start)
                    .min(TOKENS_PER_BLOCK as usize)
                    .max(1) as u8;
                (stage_bytes, valid)
            })
            .collect();

        // Make room in L2 pools by evicting cold radix cache entries if needed (never evicts other preempted entries!)
        self.ensure_l2_gdn_and_tap_free(backend)?;
        self.ensure_l2_kv_free(backend, kv_payloads.len())?;

        // Stage L2 GDN + taps + KV blocks transactionally
        let gdn_handle = self.l2.insert_gdn(gdn_bytes)?;
        let tap_handle = if !tap_bytes.is_empty() {
            match self.l2.insert_tap(tap_bytes) {
                Ok(h) => Some(h),
                Err(e) => {
                    let _ = self.l2.release_gdn(gdn_handle);
                    return Err(e);
                }
            }
        } else {
            None
        };

        let mut kv_handles = Vec::with_capacity(kv_payloads.len());
        for (stage_bytes, valid) in kv_payloads {
            match self.l2.insert_kv_block(stage_bytes, valid) {
                Ok(h) => kv_handles.push((h, valid)),
                Err(e) => {
                    for (kh, _) in kv_handles {
                        let _ = self.release_l2_kv(kh);
                    }
                    let _ = self.l2.release_gdn(gdn_handle);
                    if let Some(th) = tap_handle {
                        let _ = self.l2.release_tap(th);
                    }
                    return Err(e);
                }
            }
        }

        // Release all L1 sequence pins now that state is safely durable in L2!
        if let Err(e) = self.release_sequence_blocks(blocks) {
            for (kh, _) in kv_handles {
                let _ = self.release_l2_kv(kh);
            }
            let _ = self.l2.release_gdn(gdn_handle);
            if let Some(th) = tap_handle {
                let _ = self.l2.release_tap(th);
            }
            return Err(e);
        }

        let handle = PreemptHandle(self.next_preempt_id);
        self.next_preempt_id += 1;
        self.preempted.insert(
            handle,
            PreemptedState {
                gdn: gdn_handle,
                taps: tap_handle,
                kv_blocks: kv_handles,
            },
        );
        self.stats.l2_preemptions += 1;
        Ok(handle)
    }

    /// Transactionally restore a previously preempted sequence from L2 RAM back onto `slot` and
    /// freshly pinned L1 blocks. On `CapacityExhausted`, leaves the L2 preemption entry completely
    /// intact so the sequence can retry cleanly once L1 capacity opens.
    pub fn restore_preempted_from_l2(
        &mut self,
        backend: &dyn StageBackend,
        slot: SlotId,
        handle: PreemptHandle,
    ) -> Result<Vec<BlockId>> {
        let entry = self
            .preempted
            .get(&handle)
            .cloned()
            .ok_or_else(|| VegaError::Cache(format!("unknown PreemptHandle {handle:?}")))?;

        let gdn_bytes = self
            .l2
            .get_gdn_arc(entry.gdn)
            .ok_or_else(|| VegaError::Cache(format!("missing preempted GDN handle {}", entry.gdn)))?;
        let tap_bytes = match entry.taps {
            Some(th) => self.l2.get_tap_arc(th),
            None => None,
        };

        // Ensure L1 can accommodate every block of this preempted sequence
        self.ensure_l1_free_with_reserve(backend, entry.kv_blocks.len(), None)?;

        let mut seq_blocks = Vec::with_capacity(entry.kv_blocks.len());
        let mut h2d_payloads: Vec<(BlockId, Arc<[Vec<u8>; 2]>)> =
            Vec::with_capacity(entry.kv_blocks.len());
        let stage_res: Result<()> = (|| {
            for &(kh, valid) in &entry.kv_blocks {
                let (stage_bytes, _) = self
                    .l2
                    .get_kv_block_arc(kh)
                    .ok_or_else(|| VegaError::Cache(format!("missing preempted KV handle {kh}")))?;
                let dst = self.l1.alloc(true)?;
                self.l1_l3_block_hashes.remove(&dst);
                self.l1.set_valid_tokens(dst, valid)?;
                seq_blocks.push(dst);
                h2d_payloads.push((dst, stage_bytes));
            }
            if !h2d_payloads.is_empty() {
                let refs: Vec<(BlockId, &[Vec<u8>; 2])> =
                    h2d_payloads.iter().map(|(b, d)| (*b, &**d)).collect();
                backend.copy_kv_blocks_h2d(&refs)?;
            }
            if tap_bytes.is_none() {
                backend.reset_slot(slot)?;
            }
            backend.restore_slot_gdn(slot, &gdn_bytes)?;
            if let Some(ref tb) = tap_bytes {
                backend.restore_slot_taps(slot, tb)?;
            }
            Ok(())
        })();

        if let Err(e) = stage_res {
            let _ = self.release_sequence_blocks(&seq_blocks);
            return Err(e);
        }

        // Commit: consume preemption entry and free its temporary L2 handles immediately!
        if let Some(done) = self.preempted.remove(&handle) {
            let _ = self.l2.release_gdn(done.gdn);
            if let Some(th) = done.taps {
                let _ = self.l2.release_tap(th);
            }
            for (kh, _) in done.kv_blocks {
                let _ = self.release_l2_kv(kh);
            }
        }
        self.stats.l2_preempt_restores += 1;
        Ok(seq_blocks)
    }

    /// Discard an unused L2 preemption entry (e.g., when a suspended sequence is cancelled).
    pub fn discard_preempted(&mut self, handle: PreemptHandle) {
        if let Some(done) = self.preempted.remove(&handle) {
            let _ = self.l2.release_gdn(done.gdn);
            if let Some(th) = done.taps {
                let _ = self.l2.release_tap(th);
            }
            for (kh, _) in done.kv_blocks {
                let _ = self.release_l2_kv(kh);
            }
        }
    }

    /// Transactionally spill a set of distinct L1 blocks down to L2 RAM **once per physical block**,
    /// atomically updating EVERY radix checkpoint holding each block to share a single refcounted
    /// `BlockLoc::L2Ram(handle)` (preserving each checkpoint's `valid_tokens`) and releasing all
    /// radix L1 references so unpinned shared prefixes are immediately freed in L1 without
    /// duplicate PCIe D2H copies or duplicate L2 RAM entries!
    fn spill_l1_blocks_globally_to_l2(
        &mut self,
        backend: &dyn StageBackend,
        target_blocks: &[BlockId],
    ) -> Result<usize> {
        if target_blocks.is_empty() {
            return Ok(0);
        }
        let target_set: HashSet<BlockId> = target_blocks.iter().copied().collect();
        let mut referenced_set: HashSet<BlockId> = HashSet::with_capacity(target_set.len());
        for node in self.radix.nodes() {
            if let Some(cp) = &node.checkpoint {
                for kv_ref in &cp.kv_blocks {
                    if let BlockLoc::L1Vram(blk) = kv_ref.loc {
                        if target_set.contains(&blk) {
                            referenced_set.insert(blk);
                        }
                    }
                }
            }
        }
        let mut unique_blks: Vec<BlockId> = Vec::with_capacity(referenced_set.len());
        let mut seen: HashSet<BlockId> = HashSet::with_capacity(referenced_set.len());
        for &blk in target_blocks {
            if referenced_set.contains(&blk) && seen.insert(blk) {
                unique_blks.push(blk);
            }
        }
        if unique_blks.is_empty() {
            return Ok(0);
        }

        let valid_lens: Vec<u8> = unique_blks
            .iter()
            .map(|&blk| self.l1.valid_tokens(blk))
            .collect::<Result<Vec<u8>>>()?;
        let all_bytes = backend.copy_kv_blocks_d2h(&unique_blks)?;

        let mut staged: Vec<(BlockId, KvSpillHandle)> = Vec::with_capacity(unique_blks.len());
        for ((blk_id, valid_tokens), stage_bytes) in
            unique_blks.into_iter().zip(valid_lens).zip(all_bytes)
        {
            let handle = match self.l2.insert_kv_block(stage_bytes, valid_tokens) {
                Ok(h) => h,
                Err(e) => {
                    for (_, h) in staged {
                        let _ = self.release_l2_kv(h);
                    }
                    return Err(e);
                }
            };
            if let Some(&(TOKENS_PER_BLOCK_U8, hash)) = self.l1_l3_block_hashes.get(&blk_id) {
                self.l2_kv_hashes
                    .insert(handle, (TOKENS_PER_BLOCK_U8, hash));
            }
            staged.push((blk_id, handle));
        }
        self.stats.l1_spill_batches += 1;

        // Commit phase: replace `BlockLoc::L1Vram(blk)` -> `BlockLoc::L2Ram(handle)` across ALL
        // referencing radix nodes so each physical block is copied once and shared via L2 refcount.
        let staged_map: HashMap<BlockId, KvSpillHandle> = staged.iter().copied().collect();
        let mut assigned_counts: HashMap<BlockId, u32> = HashMap::with_capacity(staged.len());
        let mut releases: Vec<BlockId> = Vec::new();
        for node in self.radix.nodes_mut() {
            if let Some(cp) = node.checkpoint.as_mut() {
                for kv_ref in &mut cp.kv_blocks {
                    if let BlockLoc::L1Vram(blk_id) = kv_ref.loc {
                        if let Some(&handle) = staged_map.get(&blk_id) {
                            let cnt = assigned_counts.entry(blk_id).or_insert(0);
                            *cnt += 1;
                            if *cnt > 1 {
                                self.l2.retain_kv_block(handle)?;
                            }
                            kv_ref.loc = BlockLoc::L2Ram(handle);
                            releases.push(blk_id);
                        }
                    }
                }
            }
        }
        for blk_id in releases {
            self.release_l1_block(blk_id, false)?;
        }
        let mut spilled_count = 0usize;
        for &(blk_id, handle) in &staged {
            if assigned_counts.contains_key(&blk_id) {
                spilled_count += 1;
                self.stats.l1_spills_to_l2 += 1;
            } else {
                let _ = self.release_l2_kv(handle);
            }
        }
        Ok(spilled_count)
    }

    /// Spill or drop cache-only radix references holding `target_block` so an active pinned
    /// sequence that shares `target_block` with the radix cache can reclaim exclusive ownership
    /// (`ref_count == 1`) under tight L1 pressure (e.g., 1-block pool!).
    fn shed_radix_refs_for_block(
        &mut self,
        backend: &dyn StageBackend,
        target_block: BlockId,
    ) -> Result<()> {
        if self.l2.kv_free_slots() >= 1 {
            let _ = self.spill_l1_blocks_globally_to_l2(backend, &[target_block])?;
            return Ok(());
        }
        loop {
            let holder = self.radix.select_eviction_victim(|n| {
                n.checkpoint.as_ref().is_some_and(|c| {
                    c.kv_blocks
                        .iter()
                        .any(|b| b.loc == BlockLoc::L1Vram(target_block))
                })
            });
            let Some(vid) = holder else { break };
            self.flush_node_to_l3_if_needed(backend, vid)?;
            if let Some(evicted) = self.radix.take_checkpoint_and_prune(vid) {
                self.release_checkpoint_resources(&evicted)?;
                self.radix_generation = self.radix_generation.wrapping_add(1);
            }
            if self.l2.kv_free_slots() >= 1 {
                let _ = self.spill_l1_blocks_globally_to_l2(backend, &[target_block])?;
                break;
            }
        }
        Ok(())
    }

    /// Demote cold L1 blocks to L2 RAM (or evict cold leaves) until at least `needed_free` blocks
    /// are available in `PagedKvPool`.
    ///
    /// Pass 1 spills up to `deficit` exclusively-owned unpinned (`!pinned && ref_count == 1`) blocks.
    /// Pass 2 deduplicates shared unpinned L1 blocks and spills each distinct block ONCE across all
    /// referencing radix checkpoints, avoiding `N`-way PCIe D2H & L2 RAM amplification.
    pub fn ensure_l1_free(
        &mut self,
        backend: &dyn StageBackend,
        needed_free: usize,
        protect_node: Option<NodeId>,
    ) -> Result<()> {
        let protected_blocks: HashSet<BlockId> = protect_node
            .and_then(|pid| self.radix.get(pid))
            .and_then(|n| n.checkpoint.as_ref())
            .map(|c| {
                c.kv_blocks
                    .iter()
                    .filter_map(|b| match b.loc {
                        BlockLoc::L1Vram(blk) => Some(blk),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();

        if (self.l1.free_count() as usize) < needed_free {
            self.stats.l1_evicting_calls += 1;
        }
        while (self.l1.free_count() as usize) < needed_free {
            let deficit = needed_free.saturating_sub(self.l1.free_count() as usize);

            // Pass 1 (batched): gather unpinned, immediately reclaimable (`ref == 1`) L1 blocks
            // across the coldest victims, in eviction order, and spill them with ONE D2H.
            let l2_free = self.l2.kv_free_slots();
            if l2_free > 0 {
                let limit = deficit.min(l2_free);
                let l1 = &self.l1;
                let reclaimable = |blk: BlockId| !l1.is_pinned(blk) && l1.ref_count(blk).unwrap_or(0) == 1;
                let order = self.radix.eviction_order(|n| {
                    Some(n.id) != protect_node
                        && n.checkpoint.as_ref().is_some_and(|c| {
                            c.kv_blocks.iter().any(|b| match b.loc {
                                BlockLoc::L1Vram(blk) => reclaimable(blk),
                                _ => false,
                            })
                        })
                });
                let mut to_spill: Vec<BlockId> = Vec::with_capacity(limit);
                let mut seen: HashSet<BlockId> = HashSet::with_capacity(limit);
                'gather: for vid in order {
                    if let Some(cp) = self.radix.get(vid).and_then(|n| n.checkpoint.as_ref()) {
                        for b in &cp.kv_blocks {
                            if let BlockLoc::L1Vram(blk) = b.loc {
                                if reclaimable(blk) && seen.insert(blk) {
                                    to_spill.push(blk);
                                    if to_spill.len() >= limit {
                                        break 'gather;
                                    }
                                }
                            }
                        }
                    }
                }
                if !to_spill.is_empty() {
                    self.spill_l1_blocks_globally_to_l2(backend, &to_spill)?;
                    continue;
                }
            }

            // Pass 1 (L2 full): coldest victim with a reclaimable L1 block goes to L3 and is evicted.
            let pass1_victim = self.radix.select_eviction_victim(|n| {
                Some(n.id) != protect_node
                    && n.checkpoint.as_ref().is_some_and(|c| {
                        c.kv_blocks.iter().any(|b| match b.loc {
                            BlockLoc::L1Vram(blk) => {
                                !self.l1.is_pinned(blk) && self.l1.ref_count(blk).unwrap_or(0) == 1
                            }
                            _ => false,
                        })
                    })
            });

            if let Some(vid) = pass1_victim {
                self.flush_node_to_l3_if_needed(backend, vid)?;
                if let Some(evicted) = self.radix.take_checkpoint_and_prune(vid) {
                    self.release_checkpoint_resources(&evicted)?;
                    self.radix_generation = self.radix_generation.wrapping_add(1);
                }
                continue;
            }

            // Pass 2: coldest victim with an unpinned L1 block not held by `protect_node`.
            // Spill each distinct physical block ONCE globally across all referencing radix nodes!
            let pass2_victim = self.radix.select_eviction_victim(|n| {
                Some(n.id) != protect_node
                    && n.checkpoint.as_ref().is_some_and(|c| {
                        c.kv_blocks.iter().any(|b| match b.loc {
                            BlockLoc::L1Vram(blk) => {
                                !self.l1.is_pinned(blk) && !protected_blocks.contains(&blk)
                            }
                            _ => false,
                        })
                    })
            });

            let Some(vid) = pass2_victim else {
                return Err(VegaError::CapacityExhausted(format!(
                    "cannot free {needed_free} L1 KV blocks (free={}, all remaining L1 blocks pinned by active slots)",
                    self.l1.free_count()
                )));
            };

            let l2_free = self.l2.kv_free_slots();
            if l2_free > 0 {
                let limit = deficit.min(l2_free);
                let mut to_spill: Vec<BlockId> = Vec::with_capacity(limit);
                let mut seen: HashSet<BlockId> = HashSet::with_capacity(limit);
                if let Some(cp) = self.radix.get(vid).and_then(|n| n.checkpoint.as_ref()) {
                    for b in &cp.kv_blocks {
                        if to_spill.len() >= limit {
                            break;
                        }
                        if let BlockLoc::L1Vram(blk) = b.loc {
                            if !self.l1.is_pinned(blk)
                                && !protected_blocks.contains(&blk)
                                && seen.insert(blk)
                            {
                                to_spill.push(blk);
                            }
                        }
                    }
                }
                if !to_spill.is_empty() {
                    self.spill_l1_blocks_globally_to_l2(backend, &to_spill)?;
                    continue;
                }
            }
            self.flush_node_to_l3_if_needed(backend, vid)?;
            if let Some(evicted) = self.radix.take_checkpoint_and_prune(vid) {
                self.release_checkpoint_resources(&evicted)?;
                self.radix_generation = self.radix_generation.wrapping_add(1);
            }
        }
        Ok(())
    }

    /// `ensure_l1_free(needed)` that, whenever it must evict anyway, also frees the configured
    /// reserve, so the next allocations (decode block crossings, speculative reservations) do not
    /// evict again. Succeeds as long as `needed` blocks are free.
    pub fn ensure_l1_free_with_reserve(
        &mut self,
        backend: &dyn StageBackend,
        needed_free: usize,
        protect_node: Option<NodeId>,
    ) -> Result<()> {
        if (self.l1.free_count() as usize) >= needed_free {
            return Ok(());
        }
        let reserve = self.cfg.l1_free_reserve_blocks as usize;
        if reserve == 0 {
            return self.ensure_l1_free(backend, needed_free, protect_node);
        }
        match self.ensure_l1_free(backend, needed_free + reserve, protect_node) {
            Ok(()) => Ok(()),
            Err(VegaError::CapacityExhausted(_))
                if (self.l1.free_count() as usize) >= needed_free =>
            {
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// Free L1 blocks missing from the configured reserve.
    pub fn l1_reserve_deficit(&self) -> usize {
        (self.cfg.l1_free_reserve_blocks as usize).saturating_sub(self.l1.free_count() as usize)
    }

    /// `true` when the reserve dropped below half its target (worth draining the pipeline for).
    pub fn l1_reserve_low(&self) -> bool {
        let target = self.cfg.l1_free_reserve_blocks as usize;
        target > 0
            && (self.l1.free_count() as usize) < target.div_ceil(2)
            && self.reserve_stalled_at != Some((self.radix_generation, self.l1.free_count()))
    }

    /// Top the L1 free pool up to the configured reserve with batched spills (call only where the
    /// decode pipeline is drained). Returns the number of blocks freed.
    pub fn maintain_l1_reserve(&mut self, backend: &dyn StageBackend) -> usize {
        let target = self.cfg.l1_free_reserve_blocks as usize;
        let before = self.l1.free_count();
        if target == 0 || before as usize >= target {
            return 0;
        }
        if self.reserve_stalled_at == Some((self.radix_generation, before)) {
            return 0;
        }
        if let Err(e) = self.ensure_l1_free(backend, target, None) {
            if !matches!(e, VegaError::CapacityExhausted(_)) {
                tracing::warn!(error = %e, "L1 reserve top-up failed");
            }
        }
        let after = self.l1.free_count();
        self.reserve_stalled_at =
            ((after as usize) < target).then_some((self.radix_generation, after));
        let gained = after.saturating_sub(before);
        self.stats.l1_reserve_refills += 1;
        self.stats.l1_reserve_refill_blocks += u64::from(gained);
        gained as usize
    }

    fn ensure_l2_gdn_and_tap_free(&mut self, backend: &dyn StageBackend) -> Result<()> {
        while self.l2.is_gdn_full() || self.l2.is_tap_full() {
            // Tiered GDN victim: PeriodicGrid, then MessageBoundary / RequestEnd (one LRU tier,
            // parked checkpoints last), then ForkPoint.
            let (parked, l2) = (&self.parked, &self.l2);
            let victim = self.radix.select_gdn_eviction_victim(
                |id| parked.holds_node(id),
                |n| {
                    n.checkpoint.as_ref().is_some_and(|c| {
                        matches!(c.gdn, GdnLoc::L2Ram(_))
                            && !matches!(c.gdn, GdnLoc::L2Ram(h) if l2.is_gdn_in_flight(h))
                    })
                },
            );
            let Some(vid) = victim else {
                return Err(VegaError::CapacityExhausted(
                    "L2 GDN/tap pool full with no evictable checkpoints".into(),
                ));
            };
            self.flush_node_to_l3_if_needed(backend, vid)?;
            if let Some(evicted) = self.radix.take_checkpoint_and_prune(vid) {
                self.release_checkpoint_resources(&evicted)?;
                self.radix_generation = self.radix_generation.wrapping_add(1);
                self.stats.l2_evictions_to_l3 += 1;
            }
        }
        Ok(())
    }

    fn ensure_l2_kv_free(&mut self, backend: &dyn StageBackend, needed_kv: usize) -> Result<()> {
        while self.l2.kv_free_slots() < needed_kv {
            let parked = &self.parked;
            let victim = self.radix.select_gdn_eviction_victim(
                |id| parked.holds_node(id),
                |n| {
                    n.checkpoint.as_ref().is_some_and(|c| {
                        c.kv_blocks.iter().any(|b| matches!(b.loc, BlockLoc::L2Ram(_)))
                    })
                },
            );
            let Some(vid) = victim else {
                return Err(VegaError::CapacityExhausted(format!(
                    "L2 KV pool full (free={}, need={needed_kv}) with no evictable checkpoints",
                    self.l2.kv_free_slots()
                )));
            };
            self.flush_node_to_l3_if_needed(backend, vid)?;
            if let Some(evicted) = self.radix.take_checkpoint_and_prune(vid) {
                self.release_checkpoint_resources(&evicted)?;
                self.radix_generation = self.radix_generation.wrapping_add(1);
                self.stats.l2_evictions_to_l3 += 1;
            }
        }
        Ok(())
    }

    fn flush_node_to_l3_if_needed(
        &mut self,
        backend: &dyn StageBackend,
        node_id: NodeId,
    ) -> Result<bool> {
        let Some(l3_ref) = self.l3.as_ref() else {
            return Ok(false);
        };
        let Some(node) = self.radix.get(node_id) else {
            return Ok(false);
        };
        let Some(cp) = node.checkpoint.as_ref() else {
            return Ok(false);
        };
        // Radix hit_count includes probes and failed restores. Neither qualifies
        // a cold periodic checkpoint or a previously evicted key for write-back.
        let cold = cp.l3_admission == L3Admission::Cold && !cp.is_fork_point
            && (cp.priority == CheckpointKind::PeriodicGrid
                || cp.l3_key.is_some_and(|key| !l3_ref.contains(&key)));
        if cp.l3_admission == L3Admission::DeferredBoundary {
            self.stats.l3_boundary.evictions_before_reuse += 1;
            return Ok(false);
        }
        if cp.l3_admission == L3Admission::Deferred || cold {
            self.stats.l3_cold_evictions_skipped += 1;
            return Ok(false);
        }
        // Re-check whether `l3_key` is actually still indexed on disk (L3 budget eviction could have dropped it!)
        if !l3_ref.accepting_writes() {
            return Ok(false);
        }
        if let Some(existing_key) = cp.l3_key {
            if l3_ref.contains(&existing_key) {
                return Ok(false);
            }
        }
        let GdnLoc::L2Ram(gdn_h) = cp.gdn else {
            return Ok(false);
        };
        // Zero-copy: the write-behind job shares the L2 bytes (no 113 MiB copy on this thread).
        let Some(gdn_state) = self.l2.peek_gdn_arc(gdn_h) else {
            return Ok(false);
        };
        let tap_state = match cp.taps {
            Some(TapLoc::L2Ram(th)) => self.l2.peek_tap_arc(th).unwrap_or_default(),
            _ => Arc::default(),
        };
        let prefix = self.radix.reconstruct_prefix(node_id)?;
        let key = L3Key::compute(&self.cfg.model_id, &self.cfg.layout_fingerprint, &prefix);

        let full_toks = TOKENS_PER_BLOCK as u8;
        let kv_refs = cp.kv_blocks.clone();
        let mut kv_inputs: Vec<Option<L3KvBlockInput>> = vec![None; kv_refs.len()];
        let mut l1_d2h_plan: Vec<(usize, BlockId, u8)> = Vec::new();
        {
            let l3_mut = self.l3.as_mut().expect("checked is_some");
            l3_mut.poll_async_completions();
            if l3_mut.contains(&key) {
                return Ok(false);
            }
            for (i, kv_ref) in kv_refs.iter().enumerate() {
                match kv_ref.loc {
                    BlockLoc::L1Vram(blk) => {
                        if kv_ref.valid_tokens == full_toks {
                            if let Some(&(cv, bhash)) = self.l1_l3_block_hashes.get(&blk) {
                                if cv == full_toks && l3_mut.has_block_available(&bhash) {
                                    kv_inputs[i] = Some(L3KvBlockInput::ExistingHash {
                                        valid_tokens: full_toks,
                                        hash: bhash,
                                    });
                                    continue;
                                }
                            }
                        }
                        l1_d2h_plan.push((i, blk, kv_ref.valid_tokens));
                    }
                    BlockLoc::L2Ram(h) => {
                        if let Some(&(TOKENS_PER_BLOCK_U8, bhash)) = self.l2_kv_hashes.get(&h) {
                            if kv_ref.valid_tokens == full_toks && l3_mut.has_block_available(&bhash)
                            {
                                kv_inputs[i] = Some(L3KvBlockInput::ExistingHash {
                                    valid_tokens: full_toks,
                                    hash: bhash,
                                });
                                continue;
                            }
                        }
                        // Shared zero-copy with L2; hashed on the L3 writer thread.
                        match self.l2.peek_kv_block_arc(h) {
                            Some((stage_bytes, _)) => {
                                kv_inputs[i] = Some(L3KvBlockInput::Shared {
                                    valid_tokens: kv_ref.valid_tokens,
                                    stage_bytes,
                                });
                            }
                            None => return Ok(false),
                        }
                    }
                    BlockLoc::L3Nvme { .. } => return Ok(false),
                }
            }
        }

        let mut new_full_hashes: Vec<(BlockId, L3BlockHash)> = Vec::new();
        if !l1_d2h_plan.is_empty() {
            let d2h_ids: Vec<BlockId> = l1_d2h_plan.iter().map(|&(_, b, _)| b).collect();
            let all_bytes = backend.copy_kv_blocks_d2h(&d2h_ids)?;
            let fresh: Vec<(u8, [Vec<u8>; 2])> = l1_d2h_plan
                .iter()
                .map(|&(_, _, v)| v)
                .zip(all_bytes)
                .collect();
            let hashes = hash_kv_blocks_parallel(&fresh);
            for (((slot_i, blk, valid_tokens), (_, stage_bytes)), hash) in
                l1_d2h_plan.into_iter().zip(fresh).zip(hashes)
            {
                if valid_tokens == full_toks {
                    new_full_hashes.push((blk, hash));
                }
                let data = L3KvBlockData {
                    valid_tokens,
                    stage_bytes,
                };
                kv_inputs[slot_i] = Some(L3KvBlockInput::Raw { hash, data });
            }
        }
        let kv_blocks: Vec<L3KvBlockInput> =
            kv_inputs.into_iter().map(|o| o.expect("all slots filled")).collect();

        // Write-behind, like insert_checkpoint: the job owns its copies, so the evicted node's
        // L1/L2 resources can be released right away. A synchronous put_dedup here first waited
        // for every queued write and then fdatasync'ed on the engine thread, stalling prefill
        // for seconds once L2 was full and the disk was busy. A full queue drops the L3 copy.
        if let Some(l3) = self.l3.as_mut() {
            if l3.put_async_dedup(
                key,
                L3WriteEntry {
                    prefix_len: prefix.len(),
                    gdn_state,
                    tap_state,
                    kv_blocks,
                },
            ) {
                for (blk, bhash) in new_full_hashes {
                    self.l1_l3_block_hashes.insert(blk, (full_toks, bhash));
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn release_checkpoint_resources(&mut self, cp: &NodeCheckpoint) -> Result<()> {
        for kv_ref in &cp.kv_blocks {
            match kv_ref.loc {
                BlockLoc::L1Vram(blk) => {
                    self.release_l1_block(blk, false)?;
                }
                BlockLoc::L2Ram(h) => {
                    let _ = self.release_l2_kv(h);
                }
                BlockLoc::L3Nvme { .. } => {}
            }
        }
        if let GdnLoc::L2Ram(h) = cp.gdn {
            let _ = self.l2.release_gdn(h);
        }
        if let Some(TapLoc::L2Ram(h)) = cp.taps {
            let _ = self.l2.release_tap(h);
        }
        Ok(())
    }

    /// Explicitly spill ALL L1 radix checkpoints down to L2 RAM (deduplicated per physical block).
    pub fn spill_all_radix_l1_to_l2(&mut self, backend: &dyn StageBackend) -> Result<usize> {
        let mut all_blks: Vec<BlockId> = Vec::new();
        let mut seen: HashSet<BlockId> = HashSet::new();
        for node in self.radix.nodes() {
            if let Some(cp) = &node.checkpoint {
                for kv_ref in &cp.kv_blocks {
                    if let BlockLoc::L1Vram(blk) = kv_ref.loc {
                        if seen.insert(blk) {
                            all_blks.push(blk);
                        }
                    }
                }
            }
        }
        self.spill_l1_blocks_globally_to_l2(backend, &all_blks)
    }

    pub fn stats(&self) -> HiCacheStats {
        let mut s = self.stats.clone();
        s.l1_pool = self.l1.stats();
        s.l2_ram = self.l2.stats();
        s.l3_nvme = self.l3.as_ref().map(L3NvmeStore::stats);
        s.l3_shadows = self.l3.as_ref().and_then(L3NvmeStore::shadow_stats);
        s.radix_nodes = self.radix.node_count();
        s.radix_checkpoints = self.radix.checkpoint_count();
        s.gdn_l1_parked_slots = self.parked.len();
        s.async_l3_restores_inflight = self.l3_restores.len();
        s.l3_pending_ram_hits = s.l3_nvme.map_or(0, |l3| l3.pending_ram_hits);
        s
    }

    /// Strict end-to-end invariant check verifying BOTH:
    /// 1. `PagedKvPool` (L1) refcounts & pins match exact sum of radix L1 refs + `active_sequence_blocks`,
    /// 2. `L2RamPool` GDN, Tap, and spilled KV refcounts match exact sum across `UnifiedRadixTree` + `preempted`!
    pub fn audit_invariants(&self, active_sequence_blocks: &[&[BlockId]]) -> Result<()> {
        self.l1.audit_invariants()?;

        let mut expected_l1_refs: HashMap<BlockId, u32> = HashMap::new();
        let mut expected_l1_pins: HashMap<BlockId, u32> = HashMap::new();
        let mut expected_l2_gdn: HashMap<GdnHandle, u32> = HashMap::new();
        let mut expected_l2_taps: HashMap<TapHandle, u32> = HashMap::new();
        let mut expected_l2_kv: HashMap<KvSpillHandle, u32> = HashMap::new();

        for node in self.radix.nodes() {
            if let Some(cp) = &node.checkpoint {
                if let GdnLoc::L2Ram(h) = cp.gdn {
                    *expected_l2_gdn.entry(h).or_insert(0) += 1;
                }
                if let Some(TapLoc::L2Ram(h)) = cp.taps {
                    *expected_l2_taps.entry(h).or_insert(0) += 1;
                }
                for kv_ref in &cp.kv_blocks {
                    match kv_ref.loc {
                        BlockLoc::L1Vram(blk) => {
                            *expected_l1_refs.entry(blk).or_insert(0) += 1;
                        }
                        BlockLoc::L2Ram(h) => {
                            *expected_l2_kv.entry(h).or_insert(0) += 1;
                        }
                        BlockLoc::L3Nvme { .. } => {}
                    }
                }
            }
        }
        for pre in self.preempted.values() {
            *expected_l2_gdn.entry(pre.gdn).or_insert(0) += 1;
            if let Some(th) = pre.taps {
                *expected_l2_taps.entry(th).or_insert(0) += 1;
            }
            for &(kh, _) in &pre.kv_blocks {
                *expected_l2_kv.entry(kh).or_insert(0) += 1;
            }
        }
        for seq_blks in active_sequence_blocks {
            for &blk in *seq_blks {
                *expected_l1_refs.entry(blk).or_insert(0) += 1;
                *expected_l1_pins.entry(blk).or_insert(0) += 1;
            }
        }
        for r in self.l3_restores.values() {
            for hold in r.holds.values() {
                match *hold {
                    RestoreHold::L1(blk) => *expected_l1_refs.entry(blk).or_insert(0) += 1,
                    RestoreHold::L2(h) => *expected_l2_kv.entry(h).or_insert(0) += 1,
                }
            }
        }

        for raw in 0..self.l1.capacity() {
            let id = BlockId::new(raw);
            let exp_r = expected_l1_refs.get(&id).copied().unwrap_or(0);
            let exp_p = expected_l1_pins.get(&id).copied().unwrap_or(0);
            let act_r = self.l1.ref_count(id)?;
            let act_p = self.l1.pin_count(id)?;
            if act_r != exp_r || act_p != exp_p {
                return Err(VegaError::Cache(format!(
                    "HiCache L1 invariant violation on {id}: ref actual={act_r} expected={exp_r}, pin actual={act_p} expected={exp_p}"
                )));
            }
        }

        let actual_l2_gdn = self.l2.gdn_ref_counts();
        if actual_l2_gdn != expected_l2_gdn {
            return Err(VegaError::Cache(format!(
                "HiCache L2 GDN refcount mismatch: actual={actual_l2_gdn:?} expected={expected_l2_gdn:?}"
            )));
        }
        let actual_l2_taps = self.l2.tap_ref_counts();
        if actual_l2_taps != expected_l2_taps {
            return Err(VegaError::Cache(format!(
                "HiCache L2 Tap refcount mismatch: actual={actual_l2_taps:?} expected={expected_l2_taps:?}"
            )));
        }
        let actual_l2_kv = self.l2.kv_ref_counts();
        if actual_l2_kv != expected_l2_kv {
            return Err(VegaError::Cache(format!(
                "HiCache L2 KV refcount mismatch: actual={actual_l2_kv:?} expected={expected_l2_kv:?}"
            )));
        }

        for &blk in self.l1_l3_block_hashes.keys() {
            if self.l1.ref_count(blk)? == 0 {
                return Err(VegaError::Cache(format!(
                    "HiCache l1_l3_block_hashes contains freed block {blk}"
                )));
            }
        }
        for h in self.l2_kv_hashes.keys() {
            if !actual_l2_kv.contains_key(h) {
                return Err(VegaError::Cache(format!(
                    "HiCache l2_kv_hashes contains freed L2 KV block {h}"
                )));
            }
        }
        self.l2.audit_byte_counters()?;

        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // Non-blocking L3 prefix restore
    // ---------------------------------------------------------------------------------------

    /// Background L3 restores in flight.
    pub fn l3_restores_inflight(&self) -> usize {
        self.l3_restores.len()
    }

    /// The L3 store, when configured (tests and diagnostics).
    pub fn l3(&self) -> Option<&L3NvmeStore> {
        self.l3.as_ref()
    }

    /// Non-blocking per-tick L3 housekeeping: apply finished write-behind jobs (freeing their
    /// RAM) and collect finished background reads.
    pub fn poll_l3(&mut self) {
        let Some(l3) = self.l3.as_mut() else {
            return;
        };
        if self.l3_restores.is_empty() && l3.reads_in_flight() == 0 {
            l3.poll_async_completions();
            return;
        }
        for done in l3.poll_restore_reads() {
            if let Some(r) = self.l3_restores.get_mut(&done.ticket) {
                r.result = Some(done.data);
                r.read_timing = done.timing;
                r.ready_observed_at = Some(Instant::now());
            }
        }
    }

    /// Start restoring the best L3 candidate of `m` on the L3 reader thread. Full blocks of the
    /// matched in-memory checkpoint whose L3 hash is known (L1 or L2) are held and skipped by
    /// the read. Returns `None` when there is nothing to read (no L3, no candidate, key gone).
    pub fn begin_l3_restore(
        &mut self,
        backend: &dyn StageBackend,
        m: &PrefixMatchResult,
    ) -> Option<L3RestoreTicket> {
        let &(target_len, key) = m.l3_candidates.first()?;
        self.l3.as_ref()?;
        let expected = L3ExpectedShape {
            prefix_len: target_len,
            num_kv_blocks: target_len.div_ceil(TOKENS_PER_BLOCK as usize),
            gdn_len: backend.gdn_snapshot_bytes(),
            tap_len: backend.tap_snapshot_bytes(),
        };

        let mut candidates: Vec<(L3BlockHash, RestoreHold)> = Vec::new();
        if let Some(cp) = m
            .radix_node
            .and_then(|id| self.radix.get(id))
            .and_then(|n| n.checkpoint.as_ref())
        {
            for r in cp.kv_blocks.iter().filter(|r| r.valid_tokens == TOKENS_PER_BLOCK_U8) {
                match r.loc {
                    BlockLoc::L1Vram(b) => {
                        if let Some(&(TOKENS_PER_BLOCK_U8, h)) = self.l1_l3_block_hashes.get(&b) {
                            candidates.push((h, RestoreHold::L1(b)));
                        }
                    }
                    BlockLoc::L2Ram(kh) => {
                        if let Some(&(TOKENS_PER_BLOCK_U8, h)) = self.l2_kv_hashes.get(&kh) {
                            candidates.push((h, RestoreHold::L2(kh)));
                        }
                    }
                    BlockLoc::L3Nvme { .. } => {}
                }
            }
        }
        let mut holds: HashMap<L3BlockHash, RestoreHold> = HashMap::with_capacity(candidates.len());
        for (h, hold) in candidates {
            if holds.contains_key(&h) {
                continue;
            }
            let held = match hold {
                RestoreHold::L1(b) => self.l1.retain(b, false).is_ok(),
                RestoreHold::L2(kh) => self.l2.retain_kv_block(kh).is_ok(),
            };
            if held {
                holds.insert(h, hold);
            }
        }
        let skip: HashSet<L3BlockHash> = holds.keys().copied().collect();
        let started = Instant::now();
        let ready_signal = self.l3_ready_yield.then(|| Arc::new(L3ReadReadySignal::default()));
        let ticket = self.l3.as_mut().and_then(|l3| {
            l3.submit_read_with_signal(key, Some(expected), skip, ready_signal.clone())
        });
        let Some(ticket) = ticket else {
            self.release_restore_holds(holds);
            return None;
        };
        self.l3_restores.insert(
            ticket,
            PendingL3Restore {
                gain: m.l3_gain(),
                started,
                key,
                target_len,
                holds,
                result: None,
                read_timing: None,
                ready_observed_at: None,
                ready_signal,
            },
        );
        self.stats.async_l3_restores_started += 1;
        Some(L3RestoreTicket(ticket))
    }

    /// One uncollected read with a short suffix. The flag is only set by the
    /// reader after successful verification and publication of its result.
    /// A collected result cannot cause a repeated interrupt if admission stalls.
    pub fn l3_short_ready_signal(
        &self, ticket: L3RestoreTicket, prompt_len: usize, limit: usize,
    ) -> Option<&L3ReadReadySignal> {
        let restore = self.l3_restores.get(&ticket.0)?;
        let remaining = prompt_len.checked_sub(restore.target_len)?;
        if restore.result.is_some() || !(1..=limit).contains(&remaining) {
            return None;
        }
        restore.ready_signal.as_deref()
    }

    /// Initial additional tokens over the in-memory match. Recheck can reduce
    /// useful restore work before admission.
    pub fn l3_restore_gain(&self, ticket: L3RestoreTicket) -> Option<usize> {
        self.l3_restores.get(&ticket.0).map(|restore| restore.gain)
    }

    pub fn l3_restore_started_at(&self, ticket: L3RestoreTicket) -> Option<Instant> {
        self.l3_restores.get(&ticket.0).map(|r| r.started)
    }

    pub fn l3_restore_state(&self, ticket: L3RestoreTicket) -> L3RestoreState {
        match self.l3_restores.get(&ticket.0).map(|r| &r.result) {
            Some(None) => L3RestoreState::Pending,
            Some(Some(Some(_))) => L3RestoreState::Ready,
            Some(Some(None)) | None => L3RestoreState::Failed,
        }
    }

    fn release_restore_holds(&mut self, holds: HashMap<L3BlockHash, RestoreHold>) {
        for hold in holds.into_values() {
            match hold {
                RestoreHold::L1(b) => {
                    let _ = self.release_l1_block(b, false);
                }
                RestoreHold::L2(kh) => {
                    let _ = self.release_l2_kv(kh);
                }
            }
        }
    }

    /// Drop a background restore (client gone, or the caller falls back): its read result is
    /// discarded on arrival and every held block is released.
    pub fn cancel_l3_restore(&mut self, ticket: L3RestoreTicket) {
        let Some(r) = self.l3_restores.remove(&ticket.0) else {
            return;
        };
        if r.result.is_none() {
            if let Some(l3) = self.l3.as_mut() {
                l3.cancel_read(ticket.0);
            }
            self.stats.async_l3_restores_cancelled += 1;
        } else {
            self.stats.async_l3_restore_fallbacks += 1;
        }
        self.release_restore_holds(r.holds);
    }

    /// Validate a ready restore against the live backend: `Ok(n)` with the number of L1 blocks
    /// to allocate, `Err(quarantine)` when it cannot be used.
    fn validate_ready_restore(
        &self,
        backend: &dyn StageBackend,
        r: &PendingL3Restore,
        p: &L3PartialEntryData,
    ) -> std::result::Result<usize, bool> {
        let tpb = TOKENS_PER_BLOCK as usize;
        let expected_blocks = r.target_len.div_ceil(tpb);
        let shape_ok = p.prefix_len == r.target_len
            && p.gdn_state.len() == backend.gdn_snapshot_bytes()
            && (p.tap_state.is_empty() || p.tap_state.len() == backend.tap_snapshot_bytes())
            && p.kv_blocks.len() == expected_blocks;
        if !shape_ok {
            return Err(true);
        }
        let s0 = backend.kv_block_bytes_stage(StageId::Stage0);
        let s1 = backend.kv_block_bytes_stage(StageId::Stage1);
        let mut allocs = 0usize;
        for (i, b) in p.kv_blocks.iter().enumerate() {
            let exp_valid = if i + 1 == expected_blocks {
                let rem = r.target_len % tpb;
                if rem == 0 { TOKENS_PER_BLOCK_U8 } else { rem as u8 }
            } else {
                TOKENS_PER_BLOCK_U8
            };
            if b.valid_tokens != exp_valid {
                return Err(true);
            }
            match &b.data {
                Some(d) => {
                    if d[0].len() != s0 || d[1].len() != s1 {
                        return Err(true);
                    }
                    allocs += 1;
                }
                None => match b.hash.and_then(|h| r.holds.get(&h).map(|hold| (h, *hold))) {
                    Some((h, RestoreHold::L1(blk))) => {
                        if self.l1_l3_block_hashes.get(&blk) != Some(&(TOKENS_PER_BLOCK_U8, h)) {
                            return Err(false);
                        }
                    }
                    Some((h, RestoreHold::L2(kh))) => {
                        if self.l2_kv_hashes.get(&kh) != Some(&(TOKENS_PER_BLOCK_U8, h)) {
                            return Err(false);
                        }
                        allocs += 1;
                    }
                    None => return Err(false),
                },
            }
        }
        Ok(allocs)
    }

    /// Admit a `Ready` background restore onto `slot`: H2D the blocks read from L3 (and the held
    /// L2 ones), share the held L1 blocks, upload GDN + taps and re-insert the radix checkpoint.
    ///
    /// `Ok(None)`: the restore is gone or unusable (the caller falls back to the radix match or
    /// cold prefill). `Err(CapacityExhausted)`: L1 is full right now; the restore is kept and can
    /// be retried.
    pub fn complete_l3_restore(
        &mut self,
        backend: &dyn StageBackend,
        slot: SlotId,
        ticket: L3RestoreTicket,
        atoms: &[PrefixAtom],
    ) -> Result<Option<RestoredPrefix>> {
        let admission_started = Instant::now();
        let id = ticket.0;
        let verdict = match self.l3_restores.get(&id) {
            Some(r) => match &r.result {
                Some(Some(p)) => Some(self.validate_ready_restore(backend, r, p)),
                _ => None,
            },
            None => return Ok(None),
        };
        let allocs = match verdict {
            Some(Ok(n)) => n,
            Some(Err(quarantine)) => {
                let r = self.l3_restores.remove(&id).expect("checked above");
                if quarantine {
                    tracing::warn!(
                        "L3 checkpoint shape incompatible with active backend; quarantining"
                    );
                    if let Some(l3) = self.l3.as_mut() {
                        l3.quarantine(&r.key);
                    }
                }
                self.stats.async_l3_restore_fallbacks += 1;
                self.release_restore_holds(r.holds);
                return Ok(None);
            }
            None => {
                self.cancel_l3_restore(ticket);
                return Ok(None);
            }
        };
        if r_target_len_exceeds(atoms, self.l3_restores.get(&id).map(|r| r.target_len)) {
            self.cancel_l3_restore(ticket);
            return Ok(None);
        }

        let memory_len_at_admission = self.peek_lpm_score(&atoms[..atoms.len().saturating_sub(1)]);
        // The disk read is already paid for. Skip the state transfers only
        // when RAM can now restore the entire candidate (or a longer prefix).
        if self.l3_recheck_gain && self.l3_restores[&id].target_len <= memory_len_at_admission {
            self.cancel_l3_restore(ticket);
            self.stats.async_l3_redundant_reads += 1;
            return Ok(None);
        }
        let capacity_started = Instant::now();
        self.ensure_l1_free_with_reserve(backend, allocs, None)?;
        let capacity_elapsed = capacity_started.elapsed();

        let r = self.l3_restores.remove(&id).expect("checked above");
        let Some(Some(partial)) = r.result else {
            unreachable!("validated ready above");
        };
        let mut timings = L3RestoreStats::default();
        let prepare_started = Instant::now();
        let mut seq_blocks: Vec<BlockId> = Vec::with_capacity(partial.kv_blocks.len());
        let stage_res: Result<()> = (|| {
            let mut h2d: Vec<(BlockId, Arc<[Vec<u8>; 2]>)> = Vec::with_capacity(allocs);
            for b in &partial.kv_blocks {
                let source = match &b.data {
                    Some(d) => Some(Arc::clone(d)),
                    None => match b.hash.and_then(|h| r.holds.get(&h)) {
                        Some(RestoreHold::L1(blk)) => {
                            self.l1.retain(*blk, true)?;
                            seq_blocks.push(*blk);
                            None
                        }
                        Some(RestoreHold::L2(kh)) => Some(
                            self.l2
                                .get_kv_block_arc(*kh)
                                .map(|(d, _)| d)
                                .ok_or_else(|| VegaError::Cache(format!("missing L2 KV block {kh}")))?,
                        ),
                        None => {
                            return Err(VegaError::Cache("skipped L3 block without a hold".into()));
                        }
                    },
                };
                if let Some(data) = source {
                    let blk = self.l1.alloc(true)?;
                    self.l1_l3_block_hashes.remove(&blk);
                    self.l1.set_valid_tokens(blk, b.valid_tokens)?;
                    seq_blocks.push(blk);
                    h2d.push((blk, data));
                }
            }
            timings.kv_prepare_us = prepare_started.elapsed().as_micros() as u64;
            if !h2d.is_empty() {
                let refs: Vec<(BlockId, &[Vec<u8>; 2])> =
                    h2d.iter().map(|(b, d)| (*b, &**d)).collect();
                timings.kv_copy_bytes = h2d.iter()
                    .map(|(_, d)| (d[0].len() + d[1].len()) as u64)
                    .sum();
                let started = Instant::now();
                backend.copy_kv_blocks_h2d(&refs)?;
                timings.kv_copy_us = started.elapsed().as_micros() as u64;
            }
            let started = Instant::now();
            backend.reset_slot(slot)?;
            timings.slot_reset_us = started.elapsed().as_micros() as u64;
            let started = Instant::now();
            backend.restore_slot_gdn(slot, &partial.gdn_state)?;
            timings.gdn_copy_us = started.elapsed().as_micros() as u64;
            timings.gdn_copy_bytes = partial.gdn_state.len() as u64;
            if !partial.tap_state.is_empty() {
                let started = Instant::now();
                backend.restore_slot_taps(slot, &partial.tap_state)?;
                timings.tap_copy_us = started.elapsed().as_micros() as u64;
                timings.tap_copy_bytes = partial.tap_state.len() as u64;
            }
            Ok(())
        })();
        if let Err(e) = stage_res {
            let _ = self.release_sequence_blocks(&seq_blocks);
            self.release_restore_holds(r.holds);
            return Err(e);
        }

        let finalize_started = Instant::now();
        for (&blk, b) in seq_blocks.iter().zip(partial.kv_blocks.iter()) {
            if let (TOKENS_PER_BLOCK_U8, Some(h)) = (b.valid_tokens, b.hash) {
                self.l1_l3_block_hashes.insert(blk, (TOKENS_PER_BLOCK_U8, h));
            }
        }
        self.release_restore_holds(r.holds);

        let warm_taps_restored = !partial.tap_state.is_empty();
        let target_len = r.target_len;
        timings.pending_ram = u64::from(partial.from_pending_ram);
        self.accept_l3(backend, &atoms[..target_len], &seq_blocks, partial, r.key,
                       r.gain, r.started.elapsed());
        timings.count = 1;
        timings.restored_tokens = target_len as u64;
        timings.gain_tokens = r.gain as u64;
        timings.gain_at_admission_tokens = target_len.saturating_sub(memory_len_at_admission) as u64;
        timings.finalize_us = finalize_started.elapsed().as_micros() as u64;
        timings.total_us = r.started.elapsed().as_micros() as u64;
        timings.shape_validation_us = (capacity_started - admission_started).as_micros() as u64;
        timings.capacity_us = capacity_elapsed.as_micros() as u64;
        if let Some(read) = r.read_timing {
            timings.reader_queue_us = read.worker_started.saturating_duration_since(r.started).as_micros() as u64;
            timings.file_io_us = read.file_io.as_micros() as u64;
            timings.file_read_bytes = read.file_bytes;
            timings.reader_validate_decode_us = read.validate_decode.as_micros() as u64;
            timings.reader_other_us = (read.worker_finished - read.worker_started)
                .saturating_sub(read.file_io + read.validate_decode).as_micros() as u64;
            timings.ready_wait_us = admission_started.saturating_duration_since(read.worker_finished).as_micros() as u64;
            if let Some(observed) = r.ready_observed_at {
                timings.ready_poll_us = observed.saturating_duration_since(read.worker_finished).as_micros() as u64;
                timings.ready_admission_us = admission_started.saturating_duration_since(observed).as_micros() as u64;
            }
        }
        let totals = &mut self.stats.l3_restore_timing;
        totals.count += timings.count;
        totals.pending_ram += timings.pending_ram;
        totals.restored_tokens += timings.restored_tokens;
        totals.gain_tokens += timings.gain_tokens;
        totals.gain_at_admission_tokens += timings.gain_at_admission_tokens;
        totals.reader_queue_us += timings.reader_queue_us;
        totals.file_io_us += timings.file_io_us;
        totals.reader_validate_decode_us += timings.reader_validate_decode_us;
        totals.reader_other_us += timings.reader_other_us;
        totals.ready_wait_us += timings.ready_wait_us;
        totals.ready_poll_us += timings.ready_poll_us;
        totals.ready_admission_us += timings.ready_admission_us;
        totals.shape_validation_us += timings.shape_validation_us;
        totals.capacity_us += timings.capacity_us;
        totals.kv_prepare_us += timings.kv_prepare_us;
        totals.kv_copy_us += timings.kv_copy_us;
        totals.slot_reset_us += timings.slot_reset_us;
        totals.gdn_copy_us += timings.gdn_copy_us;
        totals.tap_copy_us += timings.tap_copy_us;
        totals.finalize_us += timings.finalize_us;
        totals.total_us += timings.total_us;
        totals.file_read_bytes += timings.file_read_bytes;
        totals.kv_copy_bytes += timings.kv_copy_bytes;
        totals.gdn_copy_bytes += timings.gdn_copy_bytes;
        totals.tap_copy_bytes += timings.tap_copy_bytes;
        self.stats.l3_hits += 1;
        self.stats.async_l3_restores += 1;
        self.stats.restored_tokens_total += target_len as u64;
        Ok(Some(RestoredPrefix {
            restored_len: target_len,
            blocks: seq_blocks,
            tier: CacheTier::L3Nvme,
            warm_taps_restored,
        }))
    }
}

/// `true` when a restore target no longer fits the prompt (never expected; defensive).
fn r_target_len_exceeds(atoms: &[PrefixAtom], target_len: Option<usize>) -> bool {
    target_len.is_none_or(|t| t > atoms.len())
}

#[cfg(test)]
mod l3_tests;

#[cfg(test)]
mod tests {
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use vegart_core::{ImageHash, ImageSpanKey, SeqId, TokenId};
    use vegart_hip::{MockBackendConfig, MockStageBackend, SeqExecutionSlice};

    use super::*;
    use crate::checkpoint_policy::CheckpointKind;

    /// Always runs on a COMPLETELY SEPARATE `MockStageBackend` so cold references never collide
    /// with blocks inside the HiCache under test!
    fn run_cold_logits(tokens: &[TokenId]) -> Vec<f32> {
        let cold_backend = MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 64,
            max_slots: 2,
            ..MockBackendConfig::default()
        })
        .unwrap();
        let mut cache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 64,
            ..HiCacheConfig::default()
        })
        .unwrap();
        let mut blocks = Vec::new();
        cache
            .ensure_sequence_blocks_for_append(&cold_backend, &mut blocks, 0, tokens.len())
            .unwrap();
        let pt = PagedKvPool::build_page_table(&blocks);
        cold_backend.reset_slot(SlotId(0)).unwrap();
        let out = cold_backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(999),
                slot_id: SlotId(0),
                tokens: tokens.to_vec(),
                start_pos: 0,
                page_table: pt,
                checkpoint_lengths: vec![],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        cache.release_sequence_blocks(&blocks).unwrap();
        out[0].final_logits.clone().unwrap()
    }

    #[test]
    fn single_block_exclusive_sequence_can_append_without_false_oom() {
        let backend = MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 1,
            max_slots: 1,
            ..MockBackendConfig::default()
        })
        .unwrap();
        let mut cache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 1,
            ..HiCacheConfig::default()
        })
        .unwrap();
        let mut blocks = Vec::new();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut blocks, 0, 1)
            .unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(cache.l1_free_blocks(), 0);

        // Appending token 2 into exclusively owned partial block MUST succeed with 0 free blocks!
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut blocks, 1, 2)
            .unwrap();
        assert_eq!(blocks.len(), 1);
        cache.release_sequence_blocks(&blocks).unwrap();
        cache.audit_invariants(&[]).unwrap();
    }

    #[test]
    fn three_tier_hicache_l1_l2_l3_and_fork_point_match_cold_bitwise() {
        let l3_dir = tempfile::tempdir().unwrap();
        let backend = MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 64,
            max_slots: 8,
            ..MockBackendConfig::default()
        })
        .unwrap();
        let fp = backend_layout_fingerprint(&backend, "test-v1");
        let cfg = HiCacheConfig {
            model_id: "qwen3.8-test".into(),
            layout_fingerprint: fp,
            l1_block_capacity: 48,
            l2: L2RamConfig {
                max_gdn_slots: 16,
                max_tap_slots: 16,
                max_kv_blocks: 128,
            },
            l3_dir: Some(l3_dir.path().to_path_buf()),
            l3_budget_bytes: 32 * 1024 * 1024,
            l3_io_threads: 1,
            policy: CheckpointPolicy {
                periodic_interval: 128,
                min_spacing: 16,
                fork_point_min_hits: 2,
                min_message_boundary_delta: 0,
                interior_message_boundaries: true,
                penultimate_min_new_tokens: None,
            },
            write_through_l3: true,
            l1_free_reserve_blocks: 0,
        };
        let mut cache = HiCache::new(cfg.clone()).unwrap();

        let shared: Vec<TokenId> = (1..=90).map(TokenId::new).collect();
        let mut prompt_a = shared.clone();
        prompt_a.extend((100..150).map(TokenId::new));
        let mut prompt_b = shared.clone();
        prompt_b.extend((200..240).map(TokenId::new));

        let cold_a = run_cold_logits(&prompt_a);
        let cold_b = run_cold_logits(&prompt_b);

        // 1) Prefill prompt_a cold with checkpoint at end (140)
        let atoms_a = PrefixAtom::build_sequence(&prompt_a, &[]);
        let mut blocks_a = Vec::new();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut blocks_a, 0, prompt_a.len())
            .unwrap();
        backend.reset_slot(SlotId(0)).unwrap();
        let out_a = backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(1),
                slot_id: SlotId(0),
                tokens: prompt_a.clone(),
                start_pos: 0,
                page_table: PagedKvPool::build_page_table(&blocks_a),
                checkpoint_lengths: vec![prompt_a.len()],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        assert_eq!(out_a[0].final_logits.as_ref().unwrap(), &cold_a);
        let cp_a = &out_a[0].checkpoints[0];
        cache
            .insert_checkpoint(
                &backend,
                &atoms_a,
                &blocks_a,
                cp_a.gdn_state.clone(),
                cp_a.tap_state.clone(),
                false,
                true,
            )
            .unwrap();
        cache.release_sequence_blocks(&blocks_a).unwrap();
        cache.audit_invariants(&[]).unwrap();

        // 2) prompt_b diverges mid-edge at token 90 -> ForkPoint aligned to 88 preserves ForkPoint priority!
        let atoms_b = PrefixAtom::build_sequence(&prompt_b, &[]);
        let m_b = cache.match_prefix(&atoms_b, false);
        assert_eq!(m_b.matched_tokens, 90);
        assert_eq!(m_b.fork_point, Some(90));
        let planned_b = cache
            .policy()
            .plan_checkpoints_detailed(prompt_b.len(), 0, &[], m_b.fork_point);
        assert_eq!(planned_b[0].prefix_len, 88);
        assert_eq!(planned_b[0].kind, CheckpointKind::ForkPoint);

        let mut blocks_b = Vec::new();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut blocks_b, 0, prompt_b.len())
            .unwrap();
        backend.reset_slot(SlotId(1)).unwrap();
        let out_b = backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(2),
                slot_id: SlotId(1),
                tokens: prompt_b.clone(),
                start_pos: 0,
                page_table: PagedKvPool::build_page_table(&blocks_b),
                checkpoint_lengths: planned_b.iter().map(|c| c.prefix_len).collect(),
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        assert_eq!(out_b[0].final_logits.as_ref().unwrap(), &cold_b);
        for cp in &out_b[0].checkpoints {
            let is_fork = planned_b
                .iter()
                .any(|p| p.prefix_len == cp.prefix_len && p.kind == CheckpointKind::ForkPoint);
            cache
                .insert_checkpoint(
                    &backend,
                    &atoms_b[..cp.prefix_len],
                    &blocks_b,
                    cp.gdn_state.clone(),
                    cp.tap_state.clone(),
                    is_fork,
                    true,
                )
                .unwrap();
        }
        cache.release_sequence_blocks(&blocks_b).unwrap();
        cache.audit_invariants(&[]).unwrap();
        assert_eq!(cache.stats().fork_points_captured, 1);

        // 3) Third sibling hits L1 CoW fork point at token 88
        let mut prompt_c = shared.clone();
        prompt_c.extend((5..35).map(TokenId::new));
        let cold_c = run_cold_logits(&prompt_c);
        let atoms_c = PrefixAtom::build_sequence(&prompt_c, &[]);
        let m_c = cache.match_prefix(&atoms_c, false);
        assert_eq!(m_c.usable_len, 88);

        let mut restored = cache
            .restore_prefix(&backend, SlotId(2), &atoms_c, &m_c)
            .unwrap();
        assert_eq!(restored.tier, CacheTier::L1VramAndL2Gdn);
        assert!(restored.warm_taps_restored);
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut restored.blocks, 88, prompt_c.len())
            .unwrap();
        let out_c = backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(3),
                slot_id: SlotId(2),
                tokens: prompt_c[88..].to_vec(),
                start_pos: 88,
                page_table: PagedKvPool::build_page_table(&restored.blocks),
                checkpoint_lengths: vec![],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        assert_eq!(out_c[0].final_logits.as_ref().unwrap(), &cold_c);
        cache.release_sequence_blocks(&restored.blocks).unwrap();
        cache.audit_invariants(&[]).unwrap();

        // 4) Spill ALL L1 radix blocks -> L2 RAM, verify L2 restore matches cold_c bitwise!
        let spilled = cache.spill_all_radix_l1_to_l2(&backend).unwrap();
        assert!(spilled > 0);
        let m_c2 = cache.match_prefix(&atoms_c, false);
        let mut restored_l2 = cache
            .restore_prefix(&backend, SlotId(3), &atoms_c, &m_c2)
            .unwrap();
        assert_eq!(restored_l2.tier, CacheTier::L2RamFull);
        assert!(restored_l2.warm_taps_restored);
        cache
            .ensure_sequence_blocks_for_append(
                &backend,
                &mut restored_l2.blocks,
                88,
                prompt_c.len(),
            )
            .unwrap();
        let out_c2 = backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(4),
                slot_id: SlotId(3),
                tokens: prompt_c[88..].to_vec(),
                start_pos: 88,
                page_table: PagedKvPool::build_page_table(&restored_l2.blocks),
                checkpoint_lengths: vec![],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        assert_eq!(out_c2[0].final_logits.as_ref().unwrap(), &cold_c);
        cache.release_sequence_blocks(&restored_l2.blocks).unwrap();
        cache.audit_invariants(&[]).unwrap();

        // 5) Full process restart -> fresh HiCache + fresh MockStageBackend restores from L3 NVMe!
        drop(cache);
        let backend_restarted = MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 64,
            max_slots: 8,
            ..MockBackendConfig::default()
        })
        .unwrap();
        let mut cache_restarted = HiCache::new(cfg).unwrap();
        let m_l3 = cache_restarted.match_prefix(&atoms_c, false);
        assert_eq!(m_l3.usable_len, 88);
        assert!(!m_l3.l3_candidates.is_empty());

        let mut restored_l3 = cache_restarted
            .restore_prefix(&backend_restarted, SlotId(0), &atoms_c, &m_l3)
            .unwrap();
        assert_eq!(restored_l3.tier, CacheTier::L3Nvme);
        assert!(restored_l3.warm_taps_restored);
        cache_restarted
            .ensure_sequence_blocks_for_append(
                &backend_restarted,
                &mut restored_l3.blocks,
                88,
                prompt_c.len(),
            )
            .unwrap();
        let out_l3 = backend_restarted
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(5),
                slot_id: SlotId(0),
                tokens: prompt_c[88..].to_vec(),
                start_pos: 88,
                page_table: PagedKvPool::build_page_table(&restored_l3.blocks),
                checkpoint_lengths: vec![],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        assert_eq!(out_l3[0].final_logits.as_ref().unwrap(), &cold_c);
        cache_restarted
            .release_sequence_blocks(&restored_l3.blocks)
            .unwrap();
        cache_restarted.audit_invariants(&[]).unwrap();
    }

    #[test]
    fn multimodal_image_spans_do_not_collide_in_radix_cache() {
        let backend = MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 32,
            ..MockBackendConfig::default()
        })
        .unwrap();
        let mut cache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 32,
            ..HiCacheConfig::default()
        })
        .unwrap();

        let tokens: Vec<TokenId> = (0..40).map(TokenId::new).collect();
        let atoms_img1 = PrefixAtom::build_sequence(
            &tokens,
            &[ImageSpanKey {
                token_offset: 10,
                token_len: 8,
                hash: ImageHash::from_bytes(b"cat.png"),
            }],
        );
        let atoms_img2 = PrefixAtom::build_sequence(
            &tokens,
            &[ImageSpanKey {
                token_offset: 10,
                token_len: 8,
                hash: ImageHash::from_bytes(b"dog.png"),
            }],
        );

        let mut blks = Vec::new();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut blks, 0, 30)
            .unwrap();
        cache
            .insert_checkpoint(
                &backend,
                &atoms_img1[..30],
                &blks,
                vec![1; backend.gdn_snapshot_bytes()],
                vec![2; backend.tap_snapshot_bytes()],
                false,
                false,
            )
            .unwrap();
        cache.release_sequence_blocks(&blks).unwrap();

        let m_diff = cache.match_prefix(&atoms_img2, false);
        assert_eq!(m_diff.matched_tokens, 10);
        assert_eq!(m_diff.usable_len, 0);

        let m_same = cache.match_prefix(&atoms_img1, false);
        assert_eq!(m_same.usable_len, 30);
    }

    #[test]
    fn randomized_fuzz_concurrency_eviction_cow_and_abort_zero_leaks() {
        let l3_dir = tempfile::tempdir().unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(0xF022_CACE_9060);

        let backend = MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 16,
            max_slots: 4,
            ..MockBackendConfig::default()
        })
        .unwrap();
        let cfg = HiCacheConfig {
            model_id: "fuzz-model".into(),
            layout_fingerprint: backend_layout_fingerprint(&backend, "fuzz"),
            l1_block_capacity: 16,
            l2: L2RamConfig {
                max_gdn_slots: 8,
                max_tap_slots: 8,
                max_kv_blocks: 20,
            },
            l3_dir: Some(l3_dir.path().to_path_buf()),
            l3_budget_bytes: 8 * 1024 * 1024,
            l3_io_threads: 1,
            policy: CheckpointPolicy {
                periodic_interval: 64,
                min_spacing: 16,
                fork_point_min_hits: 2,
                min_message_boundary_delta: 0,
                interior_message_boundaries: true,
                penultimate_min_new_tokens: None,
            },
            write_through_l3: true,
            l1_free_reserve_blocks: 0,
        };
        let mut cache = HiCache::new(cfg).unwrap();

        let prefixes: Vec<Vec<TokenId>> = vec![
            (1..=35).map(TokenId::new).collect(),
            (1..=77).map(TokenId::new).collect(),
            (50..=125).map(TokenId::new).collect(),
            (1..=130).map(TokenId::new).collect(),
        ];

        struct LiveSeq {
            slot: SlotId,
            atoms: Vec<PrefixAtom>,
            tokens: Vec<TokenId>,
            blocks: Vec<BlockId>,
            pos: usize,
        }

        let mut active: Vec<LiveSeq> = Vec::new();
        let mut free_slots: Vec<SlotId> = vec![SlotId(0), SlotId(1), SlotId(2), SlotId(3)];

        for step in 0..160u64 {
            let op: u8 = rng.gen_range(0..10);

            if (active.is_empty() || op < 4) && !free_slots.is_empty() {
                let slot = free_slots.pop().unwrap();
                let mut tokens = prefixes[rng.gen_range(0..prefixes.len())].clone();
                let tail_len = rng.gen_range(5..75);
                for _ in 0..tail_len {
                    tokens.push(TokenId::new(rng.gen_range(0..200)));
                }
                let atoms = PrefixAtom::build_sequence(&tokens, &[]);
                let m = cache.match_prefix(&atoms, false);

                if let Ok(mut restored) = cache.restore_prefix(&backend, slot, &atoms, &m) {
                    let target = tokens.len();
                    if cache
                        .ensure_sequence_blocks_for_append(
                            &backend,
                            &mut restored.blocks,
                            restored.restored_len,
                            target,
                        )
                        .is_ok()
                    {
                        let planned = cache.policy().plan_checkpoints_detailed(
                            target,
                            restored.restored_len,
                            &[],
                            m.fork_point,
                        );
                        let out = backend
                            .execute_prefill_batch(&[SeqExecutionSlice {
                                seq_id: SeqId(step + 1),
                                slot_id: slot,
                                tokens: tokens[restored.restored_len..].to_vec(),
                                start_pos: restored.restored_len,
                                page_table: PagedKvPool::build_page_table(&restored.blocks),
                                checkpoint_lengths: planned.iter().map(|p| p.prefix_len).collect(),
                                compute_final_logits: true,
                                image_spans: vec![],
                                image_embeds: vec![],
                                park_checkpoint: None,
                            }])
                            .unwrap();
                        for cp in &out[0].checkpoints {
                            let is_fork = planned.iter().any(|p| {
                                p.prefix_len == cp.prefix_len && p.kind == CheckpointKind::ForkPoint
                            });
                            let _ = cache.insert_checkpoint(
                                &backend,
                                &atoms[..cp.prefix_len],
                                &restored.blocks,
                                cp.gdn_state.clone(),
                                cp.tap_state.clone(),
                                is_fork,
                                true,
                            );
                        }
                        active.push(LiveSeq {
                            slot,
                            atoms,
                            tokens,
                            blocks: restored.blocks,
                            pos: target,
                        });
                    } else {
                        cache.release_sequence_blocks(&restored.blocks).unwrap();
                        free_slots.push(slot);
                    }
                } else {
                    free_slots.push(slot);
                }
            } else if op < 7 && !active.is_empty() {
                let idx = rng.gen_range(0..active.len());
                let extra = rng.gen_range(1..=10);
                let old_pos = active[idx].pos;
                let new_pos = old_pos + extra;
                let mut blks = std::mem::take(&mut active[idx].blocks);
                if cache
                    .ensure_sequence_blocks_for_append(&backend, &mut blks, old_pos, new_pos)
                    .is_ok()
                {
                    if rng.gen_bool(0.35) {
                        let accept = rng.gen_range(0..extra);
                        cache
                            .rollback_sequence_blocks(&mut blks, old_pos + accept)
                            .unwrap();
                        active[idx].pos = old_pos + accept;
                    } else {
                        for _ in 0..extra {
                            let tok = TokenId::new(rng.gen_range(0..200));
                            active[idx].tokens.push(tok);
                            active[idx].atoms.push(PrefixAtom::Token(tok));
                        }
                        active[idx].pos = new_pos;
                    }
                }
                active[idx].blocks = blks;
            } else if !active.is_empty() {
                let idx = rng.gen_range(0..active.len());
                let seq = active.swap_remove(idx);
                cache.release_sequence_blocks(&seq.blocks).unwrap();
                free_slots.push(seq.slot);
            }

            let active_refs: Vec<&[BlockId]> = active.iter().map(|s| s.blocks.as_slice()).collect();
            cache.audit_invariants(&active_refs).unwrap();
        }

        for seq in active {
            cache.release_sequence_blocks(&seq.blocks).unwrap();
        }
        cache.audit_invariants(&[]).unwrap();
        assert_eq!(cache.l1_pool().stats().pinned_blocks, 0);
    }

    #[test]
    fn incremental_l3_checkpoint_skips_redundant_d2h_for_persisted_prefix_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let backend = MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 64,
            max_slots: 2,
            ..MockBackendConfig::default()
        })
        .unwrap();
        let block_bytes = (backend.kv_block_bytes_stage(StageId::Stage0)
            + backend.kv_block_bytes_stage(StageId::Stage1)) as u64;
        let fp = backend_layout_fingerprint(&backend, "inc-dedup-test");

        let mut cache = HiCache::new(HiCacheConfig {
            model_id: "qwen-agent".into(),
            layout_fingerprint: fp.clone(),
            l1_block_capacity: 64,
            l2: L2RamConfig {
                max_gdn_slots: 16,
                max_tap_slots: 16,
                max_kv_blocks: 64,
            },
            l3_dir: Some(dir.path().to_path_buf()),
            l3_budget_bytes: 50 * 1024 * 1024,
            l3_io_threads: 1,
            policy: CheckpointPolicy::default(),
            write_through_l3: true,
            l1_free_reserve_blocks: 0,
        })
        .unwrap();

        // Turn 1: 256 tokens (4 full 64-token blocks)
        let tokens: Vec<TokenId> = (1..=320).map(TokenId::new).collect();
        let atoms: Vec<PrefixAtom> = tokens.iter().copied().map(PrefixAtom::Token).collect();
        let mut blocks = Vec::new();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut blocks, 0, 256)
            .unwrap();
        backend.reset_slot(SlotId(0)).unwrap();
        backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(1),
                slot_id: SlotId(0),
                tokens: tokens[..256].to_vec(),
                start_pos: 0,
                page_table: PagedKvPool::build_page_table(&blocks),
                checkpoint_lengths: vec![],
                compute_final_logits: false,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        let gdn1 = backend.snapshot_slot_gdn(SlotId(0)).unwrap();
        let tap1 = backend.snapshot_slot_taps(SlotId(0)).unwrap();
        cache
            .insert_checkpoint(&backend, &atoms[..256], &blocks, gdn1, tap1, false, true)
            .unwrap();
        cache.release_sequence_blocks(&blocks).unwrap();
        let d2h_after_turn1 = backend.stats().kv_d2h_bytes;
        assert_eq!(d2h_after_turn1, 4 * block_bytes, "Turn 1 should D2H all 4 new blocks");

        // Turn 2: restore Turn 1 (4 shared blocks) and append 64 new tokens (1 new block = 320 total)
        let m2 = cache.match_prefix(&atoms, false);
        assert_eq!(m2.usable_len, 256);
        let mut r2 = cache
            .restore_prefix(&backend, SlotId(0), &atoms, &m2)
            .unwrap();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut r2.blocks, 256, 320)
            .unwrap();
        let out2 = backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(2),
                slot_id: SlotId(0),
                tokens: tokens[256..320].to_vec(),
                start_pos: 256,
                page_table: PagedKvPool::build_page_table(&r2.blocks),
                checkpoint_lengths: vec![],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        let gdn2 = backend.snapshot_slot_gdn(SlotId(0)).unwrap();
        let tap2 = backend.snapshot_slot_taps(SlotId(0)).unwrap();
        cache
            .insert_checkpoint(&backend, &atoms[..320], &r2.blocks, gdn2, tap2, false, true)
            .unwrap();
        cache.release_sequence_blocks(&r2.blocks).unwrap();
        cache.flush_l3();

        let d2h_turn2_delta = backend.stats().kv_d2h_bytes - d2h_after_turn1;
        assert_eq!(
            d2h_turn2_delta, block_bytes,
            "Turn 2 MUST D2H ONLY the 1 new block (reusing 4 persisted prefix blocks by hash!)"
        );
        let l3st = cache.stats().l3_nvme.unwrap();
        assert_eq!(l3st.corrupt_quarantined, 0);
        assert_eq!(l3st.unique_blocks, 5);
        assert!(l3st.dedup_block_hits >= 4);

        // Simulate server restart: reopen L3 from disk and confirm restored 320-tok prefix matches cold logits bitwise!
        let mut cache_reopened = HiCache::new(HiCacheConfig {
            model_id: "qwen-agent".into(),
            layout_fingerprint: fp,
            l1_block_capacity: 64,
            l2: L2RamConfig {
                max_gdn_slots: 16,
                max_tap_slots: 16,
                max_kv_blocks: 64,
            },
            l3_dir: Some(dir.path().to_path_buf()),
            l3_budget_bytes: 50 * 1024 * 1024,
            l3_io_threads: 1,
            policy: CheckpointPolicy::default(),
            write_through_l3: true,
            l1_free_reserve_blocks: 0,
        })
        .unwrap();
        let mut ext_tokens = tokens.clone();
        ext_tokens.push(TokenId::new(999));
        let ext_atoms: Vec<PrefixAtom> = ext_tokens.iter().copied().map(PrefixAtom::Token).collect();
        let m3 = cache_reopened.match_prefix(&ext_atoms, false);
        assert_eq!(m3.usable_len, 320);
        let mut r3 = cache_reopened
            .restore_prefix(&backend, SlotId(1), &ext_atoms, &m3)
            .unwrap();
        assert_eq!(r3.tier, CacheTier::L3Nvme);
        cache_reopened
            .ensure_sequence_blocks_for_append(&backend, &mut r3.blocks, 320, 321)
            .unwrap();
        let out3 = backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(3),
                slot_id: SlotId(1),
                tokens: vec![TokenId::new(999)],
                start_pos: 320,
                page_table: PagedKvPool::build_page_table(&r3.blocks),
                checkpoint_lengths: vec![],
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        cache_reopened.release_sequence_blocks(&r3.blocks).unwrap();
        let cold_logits = run_cold_logits(&ext_tokens);
        assert_eq!(out3[0].final_logits.as_ref().unwrap(), &cold_logits);
        assert_eq!(out2[0].final_logits.as_ref().unwrap(), &run_cold_logits(&tokens));
    }

    #[test]
    fn shared_l1_spill_deduplicates_d2h_and_preserves_valid_tokens() {
        // 4-block L1 pool shared across 4 checkpoints (prefix lengths 32, 64, 128, 192 -> 3 shared
        // blocks + 1 extra). Requesting 2 free L1 blocks MUST spill each shared physical block ONCE
        // (zero N-way PCIe D2H / L2 duplication!) while preserving exact logits on every checkpoint.
        let backend = MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 4,
            max_slots: 2,
            ..MockBackendConfig::default()
        })
        .unwrap();
        let mut cache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 4,
            l2: L2RamConfig {
                max_gdn_slots: 16,
                max_tap_slots: 16,
                max_kv_blocks: 32,
            },
            ..HiCacheConfig::default()
        })
        .unwrap();

        let tokens: Vec<TokenId> = (0..256).map(|i| TokenId::new(10 + (i % 97))).collect();
        let atoms: Vec<PrefixAtom> = tokens.iter().copied().map(PrefixAtom::Token).collect();
        let mut blocks = Vec::new();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut blocks, 0, 256)
            .unwrap();
        assert_eq!(cache.l1_free_blocks(), 0);
        backend.reset_slot(SlotId(0)).unwrap();
        let out = backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(1),
                slot_id: SlotId(0),
                tokens: tokens.clone(),
                start_pos: 0,
                page_table: PagedKvPool::build_page_table(&blocks),
                checkpoint_lengths: vec![32, 64, 128, 192],
                compute_final_logits: false,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap();
        for cp in &out[0].checkpoints {
            cache
                .insert_checkpoint(
                    &backend,
                    &atoms[..cp.prefix_len],
                    &blocks,
                    cp.gdn_state.clone(),
                    cp.tap_state.clone(),
                    false,
                    false,
                )
                .unwrap();
        }
        cache.release_sequence_blocks(&blocks).unwrap();
        cache.audit_invariants(&[]).unwrap();
        // Block 3 was exclusive to `blocks` (released); blocks 0..3 are shared across 2..4 checkpoints!
        assert_eq!(cache.l1_free_blocks(), 1);
        let d2h_before = backend.stats().kv_d2h_bytes;

        // Free 2 more L1 blocks (need 3 free total -> deficit = 2): MUST spill ONLY 2 distinct blocks
        // across ALL 4 checkpoints (2 blocks * 2 stages), NOT 2 * 4 = 8 copies!
        cache.ensure_l1_free(&backend, 3, None).unwrap();
        cache.audit_invariants(&[]).unwrap();
        assert!(cache.l1_free_blocks() >= 3);
        let d2h_delta = backend.stats().kv_d2h_bytes - d2h_before;
        let single_blk_bytes = (backend.kv_block_bytes_stage(StageId::Stage0)
            + backend.kv_block_bytes_stage(StageId::Stage1)) as u64;
        assert_eq!(
            d2h_delta,
            2 * single_blk_bytes,
            "expected exactly 2 distinct physical blocks copied D2H, got {} bytes",
            d2h_delta
        );
        assert_eq!(cache.stats().l2_ram.kv_blocks_used, 2);

        // Restoring the 32-token partial-block checkpoint AND the 192-token checkpoint must both
        // match independent cold logits bit-for-bit!
        for &len in &[32usize, 192usize] {
            let mut probe = tokens[..len].to_vec();
            probe.push(TokenId::new(123));
            let probe_atoms: Vec<PrefixAtom> = probe.iter().copied().map(PrefixAtom::Token).collect();
            let m = cache.match_prefix(&probe_atoms, false);
            assert_eq!(m.usable_len, len);
            let mut restored = cache
                .restore_prefix(&backend, SlotId(1), &probe_atoms, &m)
                .unwrap();
            cache
                .ensure_sequence_blocks_for_append(&backend, &mut restored.blocks, len, len + 1)
                .unwrap();
            let r_out = backend
                .execute_prefill_batch(&[SeqExecutionSlice {
                    seq_id: SeqId(2),
                    slot_id: SlotId(1),
                    tokens: vec![TokenId::new(123)],
                    start_pos: len,
                    page_table: PagedKvPool::build_page_table(&restored.blocks),
                    checkpoint_lengths: vec![],
                    compute_final_logits: true,
                    image_spans: vec![],
                    image_embeds: vec![],
                    park_checkpoint: None,
                }])
                .unwrap();
            cache.release_sequence_blocks(&restored.blocks).unwrap();
            cache.audit_invariants(&[]).unwrap();
            assert_eq!(r_out[0].final_logits.as_ref().unwrap(), &run_cold_logits(&probe));
        }
    }

    pub(super) fn prefill_on(
        backend: &MockStageBackend,
        slot: SlotId,
        tokens: &[TokenId],
        start: usize,
        blocks: &[BlockId],
        checkpoints: Vec<usize>,
    ) -> vegart_hip::PrefillStepOutput {
        backend
            .execute_prefill_batch(&[SeqExecutionSlice {
                seq_id: SeqId(77),
                slot_id: slot,
                tokens: tokens[start..].to_vec(),
                start_pos: start,
                page_table: PagedKvPool::build_page_table(blocks),
                checkpoint_lengths: checkpoints,
                compute_final_logits: true,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            }])
            .unwrap()
            .remove(0)
    }

    fn wait_restore(cache: &mut HiCache, t: L3RestoreTicket) -> L3RestoreState {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            cache.poll_l3();
            let st = cache.l3_restore_state(t);
            if st != L3RestoreState::Pending {
                return st;
            }
            assert!(std::time::Instant::now() < deadline, "restore read never finished");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// (c) + (d) at the HiCache level: a background L3 restore that skips the blocks it shares
    /// with the in-memory radix match (held in L1, then in L2) is bitwise identical to cold
    /// prefill, and cancelling one mid-read releases every hold.
    #[test]
    fn async_l3_restore_with_l1_and_l2_skip_holds_matches_cold_and_cancels_cleanly() {
        let l3_dir = tempfile::tempdir().unwrap();
        let mk_backend = || {
            MockStageBackend::new(MockBackendConfig {
                l1_block_capacity: 64,
                max_slots: 4,
                ..MockBackendConfig::default()
            })
            .unwrap()
        };
        let backend = mk_backend();
        let cfg = HiCacheConfig {
            model_id: "async-restore".into(),
            layout_fingerprint: backend_layout_fingerprint(&backend, "t"),
            l1_block_capacity: 64,
            l2: L2RamConfig {
                max_gdn_slots: 16,
                max_tap_slots: 16,
                max_kv_blocks: 64,
            },
            l3_dir: Some(l3_dir.path().to_path_buf()),
            l3_budget_bytes: 64 * 1024 * 1024,
            l3_io_threads: 1,
            policy: CheckpointPolicy::default(),
            write_through_l3: true,
            l1_free_reserve_blocks: 4,
        };
        let prompt: Vec<TokenId> = (0..320).map(|i| TokenId::new(i % 113 + 1)).collect();
        let atoms = PrefixAtom::build_sequence(&prompt, &[]);
        let cold = run_cold_logits(&prompt);

        // Process 1 persists the 256-token checkpoint to L3.
        {
            let mut cache = HiCache::new(cfg.clone()).unwrap();
            let mut blocks = Vec::new();
            cache
                .ensure_sequence_blocks_for_append(&backend, &mut blocks, 0, 256)
                .unwrap();
            backend.reset_slot(SlotId(0)).unwrap();
            let out = prefill_on(&backend, SlotId(0), &prompt[..256], 0, &blocks, vec![256]);
            let cp = &out.checkpoints[0];
            cache
                .insert_checkpoint(
                    &backend,
                    &atoms[..256],
                    &blocks,
                    cp.gdn_state.clone(),
                    cp.tap_state.clone(),
                    false,
                    true,
                )
                .unwrap();
            cache.release_sequence_blocks(&blocks).unwrap();
            cache.flush_l3();
        }

        // Process 2 only has the 128-token checkpoint in memory (its two blocks hashed by the
        // write-through), so L3 is 128 tokens deeper: worth a background restore.
        let backend = mk_backend();
        let mut cache = HiCache::new(cfg).unwrap();
        let mut blocks = Vec::new();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut blocks, 0, 128)
            .unwrap();
        backend.reset_slot(SlotId(0)).unwrap();
        let out = prefill_on(&backend, SlotId(0), &prompt[..128], 0, &blocks, vec![128]);
        let cp = &out.checkpoints[0];
        cache
            .insert_checkpoint(
                &backend,
                &atoms[..128],
                &blocks,
                cp.gdn_state.clone(),
                cp.tap_state.clone(),
                false,
                true,
            )
            .unwrap();
        let radix_blocks = blocks.clone();
        cache.release_sequence_blocks(&blocks).unwrap();
        cache.flush_l3();

        let m = cache.match_prefix(&atoms, false);
        assert_eq!(m.radix_usable_len, 128);
        assert_eq!(m.l3_candidates.first().map(|c| c.0), Some(256));
        assert_eq!(m.l3_gain(), 128);
        let before = cache.stats().prefix_queries;
        assert!(cache.peek_short_l3(&atoms[..319], 128, 64, 128));
        assert!(!cache.peek_short_l3(&atoms[..319], 128, 63, 128));
        assert!(!cache.peek_short_l3(&atoms[..319], 128, 64, 129));
        assert!(!cache.peek_short_l3(&atoms[..255], 128, 64, 64));
        assert!(!cache.peek_short_l3(&atoms[..319], 193, 64, 1));
        assert!(cache.peek_short_l3(&atoms[..319], 192, 64, 1));
        assert!(!cache.peek_short_l3(&atoms[..319], 256, 64, 64));
        let mut changed = atoms[..319].to_vec();
        changed[255] = PrefixAtom::Token(TokenId::new(700));
        assert!(!cache.peek_short_l3(&changed, 128, 64, 128));
        assert_eq!(cache.stats().prefix_queries, before);
        assert_eq!(cache.l3_restores_inflight(), 0);

        // (d) Cancel mid-read: holds released, nothing leaks.
        cache.configure_l3_ready_yield(true);
        let refs_before: Vec<u32> = radix_blocks
            .iter()
            .map(|&b| cache.l1_pool().ref_count(b).unwrap())
            .collect();
        cache
            .l3()
            .unwrap()
            .set_read_delay_for_tests(std::time::Duration::from_millis(100));
        let t = cache.begin_l3_restore(&backend, &m).expect("restore started");
        assert_eq!(cache.l3_restore_state(t), L3RestoreState::Pending);
        assert!(cache.l3_short_ready_signal(t, atoms.len(), 64).is_some());
        assert!(cache.l3_short_ready_signal(t, atoms.len(), 63).is_none());
        assert!(cache.l3_restore_gain(t).is_some());
        for (&b, &r) in radix_blocks.iter().zip(&refs_before) {
            assert_eq!(cache.l1_pool().ref_count(b).unwrap(), r + 1, "skip block held");
        }
        cache.audit_invariants(&[]).unwrap();
        cache.cancel_l3_restore(t);
        assert!(cache.l3_short_ready_signal(t, atoms.len(), 64).is_none());
        assert!(cache.l3_restore_gain(t).is_none());
        for (&b, &r) in radix_blocks.iter().zip(&refs_before) {
            assert_eq!(cache.l1_pool().ref_count(b).unwrap(), r, "hold released");
        }
        cache.audit_invariants(&[]).unwrap();
        assert_eq!(cache.stats().async_l3_restores_cancelled, 1);
        std::thread::sleep(std::time::Duration::from_millis(150));
        cache.poll_l3();
        assert_eq!(cache.l3().unwrap().reads_in_flight(), 0);
        assert_eq!(cache.stats().l3_nvme.unwrap().hits, 0);
        cache.configure_l3(true, 0);
        cache
            .l3()
            .unwrap()
            .set_read_delay_for_tests(std::time::Duration::ZERO);

        // (c) L1 holds: a positive RAM gain is still worth completing after recheck.
        cache.configure_l3_recheck(true);
        let t = cache.begin_l3_restore(&backend, &m).unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while !cache.l3_short_ready_signal(t, atoms.len(), 64).unwrap().is_ready() {
            assert!(Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(cache.l3_restore_state(t), L3RestoreState::Pending);
        assert_eq!(wait_restore(&mut cache, t), L3RestoreState::Ready);
        assert!(cache.l3_short_ready_signal(t, atoms.len(), 64).is_none());
        let mut r = cache
            .complete_l3_restore(&backend, SlotId(1), t, &atoms)
            .unwrap()
            .expect("restored");
        assert_eq!(r.tier, CacheTier::L3Nvme);
        assert_eq!(r.restored_len, 256);
        assert_eq!(&r.blocks[..2], &radix_blocks[..], "held L1 blocks shared, not re-read");
        cache.audit_invariants(&[&r.blocks]).unwrap();
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut r.blocks, 256, prompt.len())
            .unwrap();
        let out = prefill_on(&backend, SlotId(1), &prompt, 256, &r.blocks, vec![]);
        assert_eq!(out.final_logits.as_ref().unwrap(), &cold, "|dlp| = 0 vs cold");
        cache.release_sequence_blocks(&r.blocks).unwrap();
        cache.audit_invariants(&[]).unwrap();

        // (c) L2 holds: spill every radix block to L2 (hashes carried over), restore again.
        cache.configure_l3_recheck(false);
        assert!(cache.spill_all_radix_l1_to_l2(&backend).unwrap() > 0);
        let mut short_atoms = atoms.clone();
        short_atoms.truncate(300);
        let m2 = cache.match_prefix(&short_atoms, false);
        // The radix now also holds the 256 checkpoint re-inserted by the restore: drop it from
        // consideration by matching against L3 only through the 128 node.
        let m2 = PrefixMatchResult {
            l3_candidates: vec![(256, L3Key::compute("async-restore", &cache.cfg.layout_fingerprint, &atoms[..256]))],
            radix_node: cache.radix.match_prefix(&atoms[..128]).usable_node,
            radix_usable_len: 128,
            ..m2
        };
        let t = cache.begin_l3_restore(&backend, &m2).unwrap();
        assert_eq!(wait_restore(&mut cache, t), L3RestoreState::Ready);
        let mut r2 = cache
            .complete_l3_restore(&backend, SlotId(2), t, &atoms)
            .unwrap()
            .expect("restored");
        cache
            .ensure_sequence_blocks_for_append(&backend, &mut r2.blocks, 256, prompt.len())
            .unwrap();
        let out = prefill_on(&backend, SlotId(2), &prompt, 256, &r2.blocks, vec![]);
        assert_eq!(out.final_logits.as_ref().unwrap(), &cold, "|dlp| = 0 vs cold (L2 holds)");
        cache.release_sequence_blocks(&r2.blocks).unwrap();
        cache.audit_invariants(&[]).unwrap();
        let st = cache.stats();
        assert_eq!(st.async_l3_restores, 2);
        let timing = &st.l3_restore_timing;
        assert_eq!(timing.count, 2);
        assert_eq!(timing.restored_tokens, 512);
        assert_eq!(timing.gain_tokens, 256);
        assert_eq!(timing.pending_ram, 0);
        assert!(timing.file_read_bytes > 0);
        assert!(timing.kv_copy_bytes > 0);
        assert_eq!(timing.gdn_copy_bytes, 2 * backend.gdn_snapshot_bytes() as u64);
        assert!(timing.total_us >= timing.file_io_us);
        assert!(st.l3_nvme.unwrap().reader_file_bytes >= timing.file_read_bytes);
        assert_eq!(timing.gain_at_admission_tokens, 128);

        assert_eq!(st.l3_nvme.unwrap().hits, 2);
        assert_eq!(st.l3_shadows.unwrap()[0].prefill_tokens_vs_radix, 256);
        assert_eq!(st.async_l3_restores_inflight, 0);
        assert_eq!(st.l3_nvme.unwrap().corrupt_quarantined, 0);

        // A concurrent sibling made the full disk prefix redundant in RAM.
        // Rechecking cancels the ready read without touching the supplied slot.
        cache.configure_l3_recheck(true);
        let ticket = cache.begin_l3_restore(&backend, &m2).unwrap();
        assert_eq!(wait_restore(&mut cache, ticket), L3RestoreState::Ready);
        assert!(cache.complete_l3_restore(&backend, SlotId(3), ticket, &atoms).unwrap().is_none());
        let stats = cache.stats();
        assert_eq!(stats.async_l3_redundant_reads, 1);
        assert_eq!(stats.async_l3_restores, 2);
        assert_eq!(stats.async_l3_restores_inflight, 0);
        assert!(stats.l3_nvme.unwrap().reader_file_bytes > timing.file_read_bytes);
        cache.audit_invariants(&[]).unwrap();
    }

    /// Part 2 micro-benchmark: a full cache (500+ radix checkpoints filling L1, L2 KV full, 200+
    /// L3 entries with budget evictions running) must keep the per-tick host cost of the decode
    /// hot path (stats publish, L3 poll, spec block reservation + rollback across block
    /// boundaries, reserve upkeep) under 50 us. Without the reserve every block crossing evicted
    /// on the spot.
    #[test]
    fn full_cache_decode_tick_host_cost_stays_under_budget() {
        fn run(reserve: u32) -> (f64, f64, HiCacheStats) {
            let l3_dir = tempfile::tempdir().unwrap();
            let branches = 510usize;
            let capacity = (4 + 2 * branches) as u32;
            let backend = MockStageBackend::new(MockBackendConfig {
                l1_block_capacity: capacity,
                max_slots: 2,
                ..MockBackendConfig::default()
            })
            .unwrap();
            let gdn = vec![3u8; backend.gdn_snapshot_bytes()];
            let tap = vec![4u8; backend.tap_snapshot_bytes()];
            let mut cache = HiCache::new(HiCacheConfig {
                model_id: "bench".into(),
                layout_fingerprint: backend_layout_fingerprint(&backend, "b"),
                l1_block_capacity: capacity,
                l2: L2RamConfig {
                    max_gdn_slots: 600,
                    max_tap_slots: 600,
                    max_kv_blocks: 64,
                },
                l3_dir: Some(l3_dir.path().to_path_buf()),
                l3_budget_bytes: 0,
                l3_io_threads: 1,
                policy: CheckpointPolicy::default(),
                write_through_l3: true,
                l1_free_reserve_blocks: reserve,
            })
            .unwrap();
            // 510 sibling prompts sharing a 4-block system prefix, 2 private blocks each.
            let shared: Vec<TokenId> = (0..256).map(|i| TokenId::new(i % 97 + 1)).collect();
            for b in 0..branches {
                let mut toks = shared.clone();
                toks.extend((0..128).map(|i| TokenId::new(1000 + (b * 128 + i) as u32)));
                let atoms = PrefixAtom::build_sequence(&toks, &[]);
                let mut blocks = Vec::new();
                // Reuse the shared prefix blocks of the first branch (CoW-shared like the radix).
                let m = cache.match_prefix(&atoms, false).without_l3();
                if m.usable_len > 0 {
                    let r = cache.restore_prefix(&backend, SlotId(0), &atoms, &m).unwrap();
                    blocks = r.blocks;
                }
                let start = blocks.len() * TOKENS_PER_BLOCK as usize;
                cache
                    .ensure_sequence_blocks_for_append(&backend, &mut blocks, start, toks.len())
                    .unwrap();
                cache
                    .insert_checkpoint(&backend, &atoms, &blocks, gdn.clone(), tap.clone(), false, true)
                    .unwrap();
                if b == 0 {
                    cache
                        .insert_checkpoint(
                            &backend,
                            &atoms[..256],
                            &blocks,
                            gdn.clone(),
                            tap.clone(),
                            false,
                            true,
                        )
                        .unwrap();
                }
                cache.release_sequence_blocks(&blocks).unwrap();
                if b % 32 == 31 {
                    // Setup only: keep the 64-job write-behind queue from dropping entries.
                    cache.flush_l3();
                }
            }
            cache.flush_l3();
            assert_eq!(cache.stats().l3_nvme.unwrap().async_flushes_dropped, 0);
            // Tight L3 budget from here on: ~half the entries fit, the rest keep evicting.
            let l3_used = cache.stats().l3_nvme.unwrap().bytes_used;
            cache.l3.as_mut().unwrap().set_budget_for_tests(l3_used / 2);
            let st = cache.stats();
            assert!(st.radix_checkpoints >= 500, "radix_checkpoints={}", st.radix_checkpoints);
            assert!(st.radix_nodes >= 500);

            // One decoding sequence on a fresh branch: spec windows of 8 reserved and rolled back
            // every tick, 3 tokens committed per tick, new checkpoints write through now and then.
            let mut toks = shared.clone();
            toks.extend((0..64).map(|i| TokenId::new(90_000 + i)));
            let atoms = PrefixAtom::build_sequence(&toks, &[]);
            let m = cache.match_prefix(&atoms, false).without_l3();
            let r = cache.restore_prefix(&backend, SlotId(1), &atoms, &m).unwrap();
            let mut blocks = r.blocks;
            let mut pos = r.restored_len;
            cache
                .ensure_sequence_blocks_for_append(&backend, &mut blocks, pos, toks.len())
                .unwrap();
            pos = toks.len();
            let mut samples = Vec::with_capacity(3000);
            for tick in 0..3000usize {
                let t0 = std::time::Instant::now();
                let _ = std::hint::black_box(cache.stats());
                cache.poll_l3();
                if cache.l1_reserve_low() {
                    cache.maintain_l1_reserve(&backend);
                }
                cache
                    .ensure_sequence_blocks_for_append(&backend, &mut blocks, pos, pos + 1 + 8)
                    .unwrap();
                cache.rollback_sequence_blocks(&mut blocks, pos + 3).unwrap();
                pos += 3;
                samples.push(t0.elapsed().as_secs_f64() * 1e6);
                if tick % 500 == 499 {
                    // A turn boundary: a new branch checkpoint writes through to L3 (evicting).
                    let mut t = shared.clone();
                    t.extend((0..64).map(|i| TokenId::new(500_000 + (tick * 64 + i) as u32)));
                    let a = PrefixAtom::build_sequence(&t, &[]);
                    let mut bl = Vec::new();
                    cache.ensure_sequence_blocks_for_append(&backend, &mut bl, 0, t.len()).unwrap();
                    cache.insert_checkpoint(&backend, &a, &bl, gdn.clone(), tap.clone(), false, true).unwrap();
                    cache.release_sequence_blocks(&bl).unwrap();
                }
            }
            cache.audit_invariants(&[&blocks]).unwrap();
            cache.release_sequence_blocks(&blocks).unwrap();
            cache.flush_l3();
            cache.l3.as_ref().unwrap().audit().unwrap();
            let mean = samples.iter().sum::<f64>() / samples.len() as f64;
            samples.sort_by(f64::total_cmp);
            let p99 = samples[samples.len() * 99 / 100];
            (mean, p99, cache.stats())
        }

        let (mean_old, p99_old, st_old) = run(0);
        let (mean, p99, st) = run(64);
        eprintln!(
            "full-cache decode tick: reserve=0 mean {mean_old:.1} us p99 {p99_old:.1} us \
             ({} evicting calls, {} spill batches); reserve=64 mean {mean:.1} us p99 {p99:.1} us \
             ({} evicting calls, {} spill batches, {} refills); L3 entries {} evictions {}",
            st_old.l1_evicting_calls,
            st_old.l1_spill_batches,
            st.l1_evicting_calls,
            st.l1_spill_batches,
            st.l1_reserve_refills,
            st.l3_nvme.unwrap().entries,
            st.l3_nvme.unwrap().evictions,
        );
        let l3 = st.l3_nvme.unwrap();
        assert!(l3.entries >= 200, "L3 entries={}", l3.entries);
        assert!(l3.evictions > 0, "L3 budget evictions must be running");
        assert_eq!(l3.corrupt_quarantined, 0);
        assert!(
            st.l1_evicting_calls * 10 < st_old.l1_evicting_calls.max(1),
            "the reserve must take evictions off the per-tick path ({} vs {})",
            st.l1_evicting_calls,
            st_old.l1_evicting_calls
        );
        // Debug builds are ~20x slower; the 50 us budget applies to release builds.
        let budget_us = if cfg!(debug_assertions) { 1000.0 } else { 50.0 };
        assert!(mean < budget_us, "mean tick {mean:.1} us >= {budget_us} us");
    }
}
