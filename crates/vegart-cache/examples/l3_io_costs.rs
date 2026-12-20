//! CPU and disk cost of publishing and restoring one L3 checkpoint. Needs no GPU.
//!
//! Usage: `l3_io_costs NEW_DIR ROUNDS THREADS...`. Every sample uses its own
//! store below NEW_DIR, which must not exist yet and is removed at the end.

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use vegart_cache::{L3EntryData, L3Key, L3KvBlockData, L3NvmeStore};

/// State and block sizes of the Nano backend at a 2,048 token prefix.
const STATE: usize = 31_653_888;
const STAGES: [usize; 2] = [205_952, 205_952];
const BLOCKS: usize = 32;

fn fill(bytes: &mut [u8], mut seed: u64) {
    for chunk in bytes.chunks_mut(8) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        chunk.copy_from_slice(&seed.to_le_bytes()[..chunk.len()]);
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [root, rounds, threads @ ..] = args.as_slice() else {
        return Err("usage: l3_io_costs NEW_DIR ROUNDS THREADS...".into());
    };
    let (root, rounds) = (Path::new(root), rounds.parse::<usize>()?);
    let threads = threads.iter().map(|n| n.parse()).collect::<Result<Vec<usize>, _>>()?;
    std::fs::create_dir(root)?;
    let mut entry = L3EntryData {
        prefix_len: BLOCKS * 64,
        gdn_state: vec![0; STATE],
        tap_state: vec![0; 12_288],
        kv_blocks: vec![L3KvBlockData { valid_tokens: 64, stage_bytes: STAGES.map(|n| vec![0; n]) }; BLOCKS],
    };
    fill(&mut entry.gdn_state, 1);
    fill(&mut entry.tap_state, 2);
    for (i, block) in entry.kv_blocks.iter_mut().enumerate() {
        for (stage, bytes) in block.stage_bytes.iter_mut().enumerate() {
            fill(bytes, (3 + 2 * i + stage) as u64);
        }
    }
    let key = L3Key([7; 32]);
    let mut samples = vec![(Vec::new(), Vec::new()); threads.len()];
    for round in 0..rounds {
        let mut order: Vec<usize> = (0..threads.len()).collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for arm in order {
            let dir = root.join(format!("{round}-{arm}"));
            let mut store = L3NvmeStore::open_with_threads(&dir, 1 << 30, threads[arm])?;
            let started = Instant::now();
            store.put(key, &entry)?;
            samples[arm].0.push(started.elapsed().as_secs_f64() * 1e3);
            for _ in 0..5 {
                let started = Instant::now();
                let read = store.get_checked_with_skip(&key, None, &HashSet::new())?.ok_or("missing entry")?;
                samples[arm].1.push(started.elapsed().as_secs_f64() * 1e3);
                let same = *read.gdn_state == entry.gdn_state
                    && read.kv_blocks.iter().zip(&entry.kv_blocks).all(|(a, b)| a.data.as_deref() == Some(&b.stage_bytes));
                if !same {
                    return Err("restored bytes differ".into());
                }
            }
            drop(store);
            std::fs::remove_dir_all(&dir)?;
        }
    }
    std::fs::remove_dir(root)?;
    for (n, (write, read)) in threads.iter().zip(&mut samples) {
        println!("threads={n} publish_ms={:.1} restore_ms={:.1}", median(write), median(read));
    }
    Ok(())
}
