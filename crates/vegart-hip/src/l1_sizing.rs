//! Startup sizing of the L1 VRAM KV pool (pure arithmetic, unit-tested without a GPU).
//!
//! With `cache.l1_blocks_override` unset, each stage first allocates [`L1_BASE_BLOCKS`]. Once every
//! other startup allocation is done, the pool is regrown to the largest block count that keeps
//! `cache.l1_auto_min_free_vram_mib` free on BOTH GPUs (plus the elastic vision reserve on GPU 0),
//! capped by `cache.l1_auto_max_blocks`. Lazily allocated buffers (HIP graphs, rocBLAS workspace,
//! vision tower) live in that headroom.

/// L1 blocks allocated at startup before automatic growth (`131,072` tokens).
pub const L1_BASE_BLOCKS: u32 = 2048;
/// Growth granularity: `64` blocks = `4,096` tokens.
pub const L1_GROWTH_QUANTUM_BLOCKS: u32 = 64;
/// VRAM kept free on GPU 0 for the elastic vision tower (`~956 MiB` weights + workspace).
pub const ELASTIC_VISION_RESERVE_MIB: u64 = 1_056;

/// One GPU's VRAM budget for L1 growth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L1GpuBudget {
    /// Free VRAM measured after every startup allocation, the current L1 pool included.
    pub free_bytes: u64,
    /// Bytes per L1 block on this GPU.
    pub block_bytes: u64,
    /// VRAM this GPU must still have free once the grown pool is allocated.
    pub keep_free_bytes: u64,
}

/// Largest L1 block count `<= max_blocks` such that every GPU keeps `keep_free_bytes` free after
/// its `current_blocks` pool is replaced by the grown one. Growth is rounded down to whole
/// [`L1_GROWTH_QUANTUM_BLOCKS`] (except when it reaches `max_blocks`) and never shrinks the pool.
#[must_use]
pub fn plan_l1_auto_blocks(current_blocks: u32, max_blocks: u32, gpus: &[L1GpuBudget]) -> u32 {
    if max_blocks <= current_blocks || gpus.is_empty() {
        return current_blocks;
    }
    let mut extra = u64::from(max_blocks - current_blocks);
    for g in gpus {
        if g.block_bytes == 0 {
            return current_blocks;
        }
        // Replacing the pool frees `current * block` and allocates `(current + extra) * block`,
        // so the free VRAM drops by exactly `extra * block`.
        extra = extra.min(g.free_bytes.saturating_sub(g.keep_free_bytes) / g.block_bytes);
    }
    let target = u64::from(current_blocks) + extra;
    let target = if target == u64::from(max_blocks) {
        target
    } else {
        let q = u64::from(L1_GROWTH_QUANTUM_BLOCKS);
        target / q * q
    };
    u32::try_from(target).map_or(current_blocks, |t| t.max(current_blocks))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    fn gpu(free_mib: u64, block_bytes: u64, keep_mib: u64) -> L1GpuBudget {
        L1GpuBudget {
            free_bytes: free_mib * MIB,
            block_bytes,
            keep_free_bytes: keep_mib * MIB,
        }
    }

    #[test]
    fn grows_to_max_when_both_gpus_have_room() {
        let bb = 900 * 1024;
        let g = [gpu(8_000, bb, 500), gpu(8_000, bb, 500)];
        assert_eq!(plan_l1_auto_blocks(2048, 4096, &g), 4096);
    }

    #[test]
    fn tighter_gpu_limits_growth_and_keeps_its_reserve() {
        let bb = MIB; // 1 MiB per block
        // GPU 0 keeps 500 + 1,056 MiB (vision): 2,000 - 1,556 = 444 extra -> 384 (whole quanta).
        let g = [
            gpu(2_000, bb, 500 + ELASTIC_VISION_RESERVE_MIB),
            gpu(9_000, bb, 500),
        ];
        let blocks = plan_l1_auto_blocks(2048, 4096, &g);
        assert_eq!(blocks, 2048 + 384);
        let used0 = u64::from(blocks - 2048) * bb;
        assert!(g[0].free_bytes - used0 >= g[0].keep_free_bytes);
    }

    #[test]
    fn never_shrinks_or_grows_without_headroom() {
        let g = [gpu(400, MIB, 500), gpu(9_000, MIB, 500)];
        assert_eq!(plan_l1_auto_blocks(2048, 4096, &g), 2048);
        assert_eq!(plan_l1_auto_blocks(2048, 1024, &g), 2048);
        assert_eq!(plan_l1_auto_blocks(2048, 2048, &g), 2048);
        assert_eq!(plan_l1_auto_blocks(2048, 4096, &[]), 2048);
        assert_eq!(plan_l1_auto_blocks(2048, 4096, &[gpu(9_000, 0, 0)]), 2048);
    }

    #[test]
    fn growth_below_one_quantum_is_dropped() {
        let g = [gpu(563, MIB, 500)]; // 63 extra blocks < 64-block quantum
        assert_eq!(plan_l1_auto_blocks(2048, 4096, &g), 2048);
        let g = [gpu(564, MIB, 500)];
        assert_eq!(plan_l1_auto_blocks(2048, 4096, &g), 2112);
    }

    #[test]
    fn reaching_max_is_not_rounded_down() {
        let g = [gpu(10_000, MIB, 500)];
        assert_eq!(plan_l1_auto_blocks(2048, 2100, &g), 2100);
    }
}
