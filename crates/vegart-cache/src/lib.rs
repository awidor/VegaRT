#![forbid(unsafe_code)]

//! SGLang-grade Unified Radix Cache (URC) + 3-Tier HiCache (`L1` 64-cell CoW Paged VRAM KV
//! + paged `idx_pooled`, `L2` pinned host RAM GDN/taps/KV, `L3` `blake3` NVMe persistence).

pub mod checkpoint_policy;
pub mod hicache;
pub mod l2_ram;
pub mod l3_nvme;
pub mod paged_kv_pool;
pub mod parked_slots;
pub mod radix_tree;

pub use checkpoint_policy::{CheckpointKind, CheckpointPolicy, PlannedCheckpoint};
pub use hicache::{
    BoundaryReuseStats, CacheTier, HiCache, HiCacheConfig, HiCacheStats, L3_RESTORE_MIN_GAIN_TOKENS, L3RestoreState, L3RestoreStats,
    L3RestoreTicket, PreemptHandle, PrefixMatchResult, RestoredPrefix, ShortPrefixStats,
};
pub use l2_ram::{L2RamConfig, L2RamPool};
pub use l3_nvme::{
    L3BlockHash, L3Bytes, L3EntryData, L3Key, L3KvBlockData, L3KvBlockInput, L3NvmeStore,
    L3PartialEntryData, L3ReadCompletion, L3ReadReadySignal, L3ReadTiming, L3RestoredBlock, L3Stats, L3WriteEntry, RecencyStats, ShadowStats,
};
pub use paged_kv_pool::{CowForkOutcome, PagedKvPool, PoolStats};
pub use parked_slots::{ParkKind, ParkedSlot, ParkedSlotTable};
pub use radix_tree::{BlockLoc, KvBlockRef, RadixMatch, UnifiedRadixTree};
