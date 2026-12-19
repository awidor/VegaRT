//! Optional, bounded, in-memory replay of published manifests and accepted restores.
//! No token streams, payloads, secondary disk writes or exported identities.
use super::*;
use std::collections::VecDeque;

const MAX_ENTRIES: usize = 4096;
const MAX_REFS: usize = 65_536;
const GHOSTS: usize = 4096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowStats {
    pub budget_bytes: u64,
    pub truncated: bool,
    pub entries: usize,
    pub unique_blocks: usize,
    pub bytes_used: u64,
    pub deduplicated_bytes: u64,
    pub metadata_bytes_estimate: usize,
    pub initial_evictions: u64,
    pub evictions: u64,
    pub ghost_drops: u64,
    pub rewrites_after_eviction: u64,
    pub memory_reuse_after_eviction: u64,
    pub disk_reuse_after_eviction: u64,
    pub disk_hits: u64,
    pub disk_misses: u64,
    pub prefill_tokens_vs_radix: u64,
    pub observed_restore_us: u64,
    pub write_bytes: u64,
}

struct Entry {
    tick: u64,
    manifest_bytes: u64,
    hashes: Arc<[L3BlockHash]>,
}

pub(super) struct Shadow {
    stats: ShadowStats,
    tick: u64,
    entries: HashMap<L3Key, Entry>,
    order: BTreeSet<(u64, L3Key)>,
    blocks: HashMap<L3BlockHash, (usize, u64)>,
    refs: usize,
    ghosts: HashMap<L3Key, u64>,
    fifo: VecDeque<(u64, L3Key)>,
}

impl Shadow {
    fn new(budget_bytes: u64) -> Self {
        Self {
            stats: ShadowStats { budget_bytes, ..Default::default() },
            tick: 0,
            entries: HashMap::new(),
            order: BTreeSet::new(),
            blocks: HashMap::new(),
            refs: 0,
            ghosts: HashMap::new(),
            fifo: VecDeque::new(),
        }
    }

    fn snapshot(&self) -> ShadowStats {
        let mut stats = self.stats;
        stats.entries = self.entries.len();
        stats.unique_blocks = self.blocks.len();
        // Container capacities and live tree pairs. Excludes allocator overhead and shared slices.
        stats.metadata_bytes_estimate = size_of::<Self>()
            + self.entries.capacity() * size_of::<(L3Key, Entry)>()
            + self.blocks.capacity() * size_of::<(L3BlockHash, (usize, u64))>()
            + (self.order.len() + self.ghosts.capacity() + self.fifo.capacity()) * size_of::<(u64, L3Key)>();
        stats
    }

    pub(super) fn remove(&mut self, key: &L3Key) {
        if self.stats.truncated { return; }
        let Some(old) = self.entries.remove(key) else { return };
        self.order.remove(&(old.tick, *key));
        self.stats.bytes_used -= old.manifest_bytes;
        self.refs -= old.hashes.len();
        for hash in old.hashes.iter() {
            let (rc, bytes) = self.blocks.get_mut(hash).unwrap();
            *rc -= 1;
            if *rc == 0 {
                self.stats.bytes_used -= *bytes;
                self.blocks.remove(hash);
            } else {
                self.stats.deduplicated_bytes -= *bytes;
            }
        }
    }

    pub(super) fn publish(&mut self, key: L3Key, meta: &L3IndexMeta,
        sizes: &HashMap<L3BlockHash, (usize, u64)>, initial: bool) {
        if self.stats.truncated { return; }
        let replacing = self.entries.get(&key);
        let retained = self.refs - replacing.map_or(0, |e| e.hashes.len());
        if (self.entries.len() >= MAX_ENTRIES && replacing.is_none())
            || retained + meta.block_hashes.len() > MAX_REFS {
            // Freeze the comparison rather than silently biasing eviction.
            self.stats.truncated = true;
            return;
        }
        self.remove(&key);
        self.tick += 1;
        if self.ghosts.remove(&key).is_some() && !initial {
            self.stats.rewrites_after_eviction += 1;
        }
        let mut added = meta.manifest_bytes;
        self.refs += meta.block_hashes.len();
        for hash in meta.block_hashes.iter() {
            let (rc, size) = self.blocks.entry(*hash).or_insert_with(|| (0, sizes[hash].1));
            if *rc == 0 { added += *size; } else { self.stats.deduplicated_bytes += *size; }
            *rc += 1;
        }
        self.stats.bytes_used += added;
        if !initial { self.stats.write_bytes += added; }
        self.entries.insert(key, Entry {
            tick: self.tick, manifest_bytes: meta.manifest_bytes, hashes: meta.block_hashes.clone(),
        });
        self.order.insert((self.tick, key));
        while self.stats.bytes_used > self.stats.budget_bytes {
            let Some(&(stamp, victim)) = self.order.first() else { break };
            self.remove(&victim);
            if initial { self.stats.initial_evictions += 1; } else { self.stats.evictions += 1; }
            if self.fifo.len() == GHOSTS {
                let (age, stale) = self.fifo.pop_front().unwrap();
                if self.ghosts.get(&stale) == Some(&age) {
                    self.ghosts.remove(&stale);
                    self.stats.ghost_drops += 1;
                }
            }
            self.fifo.push_back((stamp, victim));
            self.ghosts.insert(victim, stamp);
        }
    }

    pub(super) fn reuse(&mut self, key: &L3Key, disk: Option<(usize, Duration)>) {
        if self.stats.truncated { return; }
        if let Some(entry) = self.entries.get_mut(key) {
            self.order.remove(&(entry.tick, *key));
            self.tick += 1;
            entry.tick = self.tick;
            self.order.insert((self.tick, *key));
            if let Some((gain, elapsed)) = disk {
                self.stats.disk_hits += 1;
                self.stats.prefill_tokens_vs_radix += gain as u64;
                self.stats.observed_restore_us += elapsed.as_micros() as u64;
            }
        } else if disk.is_some() {
            self.stats.disk_misses += 1;
            self.stats.disk_reuse_after_eviction += u64::from(self.ghosts.contains_key(key));
        } else if self.ghosts.contains_key(key) {
            self.stats.memory_reuse_after_eviction += 1;
        }
    }
}

impl L3NvmeStore {
    pub(crate) fn enable_shadows(&mut self) {
        let mut shadows = [24, 32, 48, 64].map(|gib| Shadow::new(gib << 30));
        for (_, k) in &self.lru {
            for model in &mut shadows {
                model.publish(*k, &self.index[k], &self.block_refcounts, true);
            }
        }
        self.shadows = Some(shadows);
    }

    pub(crate) fn shadow_stats(&self) -> Option<Box<[ShadowStats; 4]>> {
        self.shadows.as_ref().map(|models| Box::new(std::array::from_fn(|i| models[i].snapshot())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(i: u32) -> L3Key {
        L3Key(*blake3::hash(&i.to_le_bytes()).as_bytes())
    }

    fn meta(hashes: Vec<L3BlockHash>, manifest_bytes: u64) -> L3IndexMeta {
        L3IndexMeta {
            path: PathBuf::new(),
            manifest_bytes,
            prefix_len: 1024,
            block_hashes: hashes.into(),
            last_access: 0,
            modified: 0,
        }
    }

    #[test]
    fn bounded_replay() {
        let mut models = [24, 32, 48, 64].map(|gib| Shadow::new(gib << 30));
        let mut sizes = HashMap::new();
        // 24 MiB of state, 4 MiB of unique blocks and 4 MiB shared by all entries.
        for n in 1..=2304 {
            let hashes = (0..8).chain(n*8..n*8+8).map(|i| {
                let hash = key(i).0;
                sizes.insert(hash, (1, 512 << 10));
                hash
            }).collect();
            let entry = meta(hashes, 24 << 20);
            for model in &mut models {
                model.publish(key(n), &entry, &sizes, false);
            }
        }
        for n in (1..=2304).step_by(128) {
            for model in &mut models {
                model.reuse(&key(n), Some((768, Duration::from_millis(10))));
            }
        }
        for (model, expected) in models.iter().zip([6, 9, 13, 18]) {
            let s = model.snapshot();
            println!("{s:?}");
            assert_eq!(s.disk_hits, expected);
            assert_eq!(s.disk_reuse_after_eviction, 18 - expected);
            assert_eq!(s.prefill_tokens_vs_radix, 768 * expected);
            assert_eq!(s.observed_restore_us, 10_000 * expected);
            assert_eq!(s.write_bytes, (2304 * 28 + 4) << 20);
            assert_eq!(s.bytes_used, (s.entries as u64 * 28 + 4) << 20);
            assert_eq!(s.deduplicated_bytes, (s.entries as u64 - 1) * (4 << 20));
            assert!(s.bytes_used <= s.budget_bytes && !s.truncated);
        }
    }

    #[test]
    fn reuse_history_limits_and_invalidations() {
        let mut model = Shadow::new(21);
        let entry = meta(vec![[1;32]], 10);
        let sizes = HashMap::from([([1;32], (1, 1))]);
        for n in 1..=2 { model.publish(key(n), &entry, &sizes, true); }
        model.reuse(&key(1), None);
        model.publish(key(3), &entry, &sizes, true);
        model.reuse(&key(2), None);
        model.reuse(&key(1), Some((11, Duration::ZERO)));
        model.publish(key(2), &entry, &sizes, false);
        assert_eq!(model.stats.initial_evictions, 1);
        assert_eq!(model.stats.rewrites_after_eviction, 1);
        assert_eq!(model.stats.memory_reuse_after_eviction, 1);
        assert_eq!(model.stats.disk_hits, 1);
        assert_eq!(model.stats.write_bytes, 10);
        assert_eq!(model.stats.evictions, 1);
        model.remove(&key(1));
        model.remove(&key(2));
        assert_eq!(model.stats.bytes_used, 0);
        assert_eq!(model.stats.deduplicated_bytes, 0);
        for n in 0..5000 { model.publish(key(n), &entry, &sizes, false); }
        assert!(model.stats.ghost_drops > 0);
        assert!(model.ghosts.len() <= GHOSTS);
        model.publish(key(5000), &meta(vec![[1;32]; MAX_REFS+1], 10), &sizes, false);
        assert!(model.stats.truncated);
    }
}
