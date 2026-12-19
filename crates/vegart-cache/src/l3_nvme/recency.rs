//! Advisory order only. The VGR3 scan remains authoritative for all data and sizes.
use super::*;

const MAGIC: &[u8; 8] = b"VGLRU001";
const FILE: &str = "recency.v1";
const TEMP: &str = "recency.pending";
const LIMIT: usize = 65_536;
const RECORD: usize = 40;
const INTERVAL: Duration = Duration::from_secs(60);

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecencyStats {
    pub recovered: usize,
    pub fallback: usize,
    pub invalid_snapshots: u64,
    pub snapshots: u64,
    pub bytes_written: u64,
    pub failures: u64,
    pub memory_touches: u64,
}

pub(super) struct Recency {
    pub dirty: bool,
    queued: bool,
    last: Instant,
}

impl Default for Recency {
    fn default() -> Self {
        Self { dirty: false, queued: false, last: Instant::now() }
    }
}

pub(super) fn stamp(metadata: std::io::Result<fs::Metadata>) -> u64 {
    metadata.and_then(|m| m.modified()).ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .and_then(|d| d.as_nanos().try_into().ok()).unwrap_or_default()
}

fn load(root: &Path) -> std::io::Result<HashMap<L3Key, (u64, u64)>> {
    use std::io::ErrorKind::InvalidData;
    let path = root.join(FILE);
    if !fs::symlink_metadata(&path)?.is_file() {
        return Err(InvalidData.into());
    }
    let mut raw = Vec::new();
    let max = 40 + RECORD * LIMIT;
    File::open(path)?.take(max as u64 + 1).read_to_end(&mut raw)?;
    if raw.len() < 40 || raw.len() > max || &raw[..8] != MAGIC
        || (raw.len() - 40) % RECORD != 0 {
        return Err(InvalidData.into());
    }
    let (body, digest) = raw.split_at(raw.len() - 32);
    if blake3::hash(body).as_bytes() != digest {
        return Err(InvalidData.into());
    }
    let mut ranks = HashMap::new();
    for (i, row) in body[8..].chunks_exact(RECORD).enumerate() {
        let key = L3Key(row[..32].try_into().unwrap());
        let modified = u64::from_le_bytes(row[32..].try_into().unwrap());
        if ranks.insert(key, (modified, i as u64)).is_some() {
            return Err(InvalidData.into());
        }
    }
    Ok(ranks)
}

pub(super) fn save(root: &Path, mut bytes: Vec<u8>) -> std::io::Result<u64> {
    bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
    let tmp = root.join(TEMP);
    let mut file = File::create_new(&tmp)?;
    let result = write_and_sync(&mut file, &[&bytes]);
    drop(file);
    if let Err(e) = result.and_then(|_| fs::rename(&tmp, root.join(FILE))) {
        let _ = fs::remove_file(tmp);
        return Err(e);
    }
    #[cfg(unix)]
    File::open(root)?.sync_all()?;
    Ok(bytes.len() as u64)
}

impl L3NvmeStore {
    pub(super) fn recover_order(&mut self) {
        let _ = fs::remove_file(self.root_dir.join(TEMP));
        let ranks = load(&self.root_dir).unwrap_or_else(|e| {
            if e.kind() != std::io::ErrorKind::NotFound {
                self.stats.recency.invalid_snapshots += 1;
            }
            HashMap::new()
        });
        // Untracked older manifests (including the tail above LIMIT) are cold.
        // Entries published after the snapshot join the hot end in mtime order.
        // The writer may already have published newer files by the time the
        // snapshot rename finishes. Use recorded times, not the rename time.
        let cutoff = ranks.values().map(|(modified, _)| *modified).max().unwrap_or(0);
        let mut order = Vec::with_capacity(self.index.len());
        for (&key, meta) in &self.index {
            if let Some(&(mtime, rank)) = ranks.get(&key) {
                if mtime == meta.modified {
                    self.stats.recency.recovered += 1;
                    order.push((1, rank, key));
                    continue;
                }
            }
            self.stats.recency.fallback += 1;
            order.push((if meta.modified >= cutoff { 2 } else { 0 }, meta.modified, key));
        }
        order.sort_unstable();
        self.lru.clear();
        self.tick = 0;
        for (_, _, k) in order {
            self.tick += 1;
            self.index.get_mut(&k).unwrap().last_access = self.tick;
            self.lru.insert((self.tick, k));
        }
        self.recency.dirty = self.stats.recency.fallback > 0 || ranks.len() != self.index.len();
    }

    pub(super) fn checkpoint_order(&mut self, force: bool) {
        let state = &mut self.recency;
        if !state.dirty || state.queued || (!force && state.last.elapsed() < INTERVAL) {
            return;
        }
        state.last = Instant::now();
        let mut bytes = Vec::with_capacity(40 + RECORD * self.lru.len().min(LIMIT));
        bytes.extend_from_slice(MAGIC);
        for (_, key) in self.lru.iter().rev().take(LIMIT).rev() {
            bytes.extend_from_slice(&key.0);
            bytes.extend_from_slice(&self.index[key].modified.to_le_bytes());
        }
        if self.async_tx.as_ref().is_some_and(|tx| tx.send(AsyncWriteJob::Order(bytes)).is_ok()) {
            state.dirty = false;
            state.queued = true;
        } else {
            self.stats.recency.failures += 1;
        }
    }

    pub(super) fn saved_order(&mut self, result: std::io::Result<u64>) {
        self.recency.queued = false;
        match result {
            Ok(bytes) => {
                self.stats.recency.snapshots += 1;
                self.stats.recency.bytes_written += bytes;
            }
            Err(_) => {
                self.stats.recency.failures += 1;
                self.recency.dirty = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::FileTimes;
    use std::time::UNIX_EPOCH;

    fn add(store: &mut L3NvmeStore, n: u8) {
        store.put(L3Key([n; 32]), &L3EntryData {
            prefix_len: 64,
            gdn_state: vec![n; 128],
            tap_state: Vec::new(),
            kv_blocks: vec![L3KvBlockData { valid_tokens: 64, stage_bytes: [vec![1; 16], vec![2; 16]] }],
        }).unwrap();
    }

    fn order(st: &L3NvmeStore) -> Vec<u8> {
        st.audit().unwrap();
        st.lru.iter().map(|(_, key)| key.0[0]).collect()
    }

    #[test]
    fn exact_restart_precedes_budget_eviction_and_coalesces_writes() {
        let dir = tempfile::tempdir().unwrap();
        let mut st = L3NvmeStore::open(dir.path(), 0).unwrap();
        for n in [3, 1, 2] { add(&mut st, n); }
        for _ in 0..1000 { st.memory_hit(&L3Key([3; 32])); }
        assert_eq!(st.stats().hits, 0);
        assert_eq!(st.stats().recency.snapshots, 0);
        st.flush_pending();
        st.flush_pending();
        assert_eq!(st.stats().recency.snapshots, 1);
        assert_eq!(st.stats().recency.bytes_written, 160);
        assert!(st.get(&L3Key([1; 32])).unwrap().is_some());
        assert_eq!(order(&st), [2,3,1]);
        let budget = st.stats().bytes_used - 1;
        drop(st);
        let reopened = L3NvmeStore::open(dir.path(), budget).unwrap();
        assert_eq!(order(&reopened), [3,1]);
        assert_eq!(reopened.stats().recency.recovered, 3);
        assert_eq!(reopened.stats().evictions, 1);
    }

    #[test]
    fn crash_recovery() {
        const CHILD: &str = "VEGART_LRU_TEST_CHILD";
        if let Some(dir) = std::env::var_os(CHILD) {
            let mut st = L3NvmeStore::open(dir, 0).unwrap();
            add(&mut st, 1);
            add(&mut st, 2);
            st.memory_hit(&L3Key([1; 32]));
            st.recency.last = Instant::now() - INTERVAL;
            st.poll_async_completions();
            st.wait_writer_idle();
            assert_eq!(st.stats().recency.snapshots, 1);
            add(&mut st, 3);
            st.memory_hit(&L3Key([2; 32]));
            fs::write(st.root_dir.join(TEMP), b"torn write").unwrap();
            // Skip all store destructors, including the final order checkpoint.
            std::process::exit(0);
        }
        let dir = tempfile::tempdir().unwrap();
        let ok = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "l3_nvme::recency::tests::crash_recovery"])
            .env(CHILD, dir.path()).status().unwrap();
        assert!(ok.success());
        let mut st = L3NvmeStore::open(dir.path(), 0).unwrap();
        assert_eq!(st.stats().recency.recovered, 2);
        assert_eq!(st.stats().recency.fallback, 1);
        assert_eq!(order(&st), [2,1,3]);
        assert!(st.get(&L3Key([3; 32])).unwrap().is_some());
        assert!(!dir.path().join(TEMP).exists());
    }

    #[test]
    fn stale_missing_corrupt_metadata_and_io_errors_never_quarantine_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        let mut st = L3NvmeStore::open(dir.path(), 0).unwrap();
        for n in [3, 1, 2] { add(&mut st, n); }
        drop(st);
        let good = fs::read(&path).unwrap();
        for n in [1,2,3] {
            let p = manifest_path(dir.path(), &L3Key([n; 32]));
            let mtime = UNIX_EPOCH + Duration::from_secs(if n == 3 { 1 } else { 2 });
            File::options().write(true).open(p).unwrap()
                .set_times(FileTimes::new().set_modified(mtime)).unwrap();
        }
        let mut broken = good.clone();
        broken[12] ^= 1;
        for data in [Some(good), None, Some(broken), Some(vec![1; 8])] {
            let missing = data.is_none();
            if let Some(bytes) = data { fs::write(&path, bytes).unwrap(); }
            else { fs::remove_file(&path).unwrap(); }
            let mut st = L3NvmeStore::open(dir.path(), 0).unwrap();
            assert_eq!(order(&st), [3,1,2]);
            assert_eq!(st.stats().recency.fallback, 3);
            assert_eq!(st.stats().corrupt_quarantined, 0);
            st.flush_pending();
            if missing { assert_eq!(st.stats().recency.invalid_snapshots, 0); }
            assert_eq!(st.stats().recency.snapshots, 1);
        }
        let mut st = L3NvmeStore::open(dir.path(), 0).unwrap();
        fs::create_dir(dir.path().join(TEMP)).unwrap();
        st.memory_hit(&L3Key([1; 32]));
        st.flush_pending();
        assert_eq!(st.stats().recency.failures, 1);
        assert!(!st.stats().write_backoff);
        fs::remove_dir(dir.path().join(TEMP)).unwrap();
        st.flush_pending();
        assert_eq!(st.stats().recency.snapshots, 1);
        drop(st);
        fs::remove_file(manifest_path(dir.path(), &L3Key([2;32]))).unwrap();
        let st = L3NvmeStore::open(dir.path(), 0).unwrap();
        assert_eq!(order(&st), [3,1]);
        assert_eq!(st.stats().recency.recovered, 2);
    }
}
