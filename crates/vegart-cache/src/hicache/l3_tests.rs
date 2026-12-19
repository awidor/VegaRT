use super::*;
use super::tests::prefill_on;
use std::time::Duration;
use vegart_core::TokenId;
use vegart_hip::{MockBackendConfig, MockStageBackend};

fn capture(cache: &mut HiCache, backend: &MockStageBackend, n: u32,
           kind: CheckpointKind, persist: bool) -> (NodeId, Vec<PrefixAtom>) {
    let tokens = vec![TokenId(n); 64];
    let atoms = PrefixAtom::build_sequence(&tokens, &[]);
    let mut blocks = Vec::new();
    backend.reset_slot(SlotId(0)).unwrap();
    cache.ensure_sequence_blocks_for_append(backend, &mut blocks, 0, tokens.len()).unwrap();
    let output = prefill_on(backend, SlotId(0), &tokens, 0, &blocks, vec![64]);
    let cp = &output.checkpoints[0];
    let node = cache.insert_checkpoint_with_priority(backend, &atoms, &blocks,
        cp.gdn_state.clone(), cp.tap_state.clone(), kind, persist).unwrap();
    cache.release_sequence_blocks(&blocks).unwrap();
    cache.flush_l3();
    (node, atoms)
}

#[test]
fn memory_hits_update_only_the_exact_successful_restore() {
    let dir = tempfile::tempdir().unwrap();
    let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
    let cfg = HiCacheConfig { l3_dir: Some(dir.path().into()), ..Default::default() };
    let mut cache = HiCache::new(cfg.clone()).unwrap();
    let (_, a) = capture(&mut cache, &backend, 1, CheckpointKind::RequestEnd, true);
    let (_, b) = capture(&mut cache, &backend, 2, CheckpointKind::RequestEnd, true);
    // Replace with a RAM-only snapshot, as after a restart. No cp.l3_key.
    let (node, _) = capture(&mut cache, &backend, 1, CheckpointKind::RequestEnd, false);
    let m = cache.match_prefix(&a, true);
    assert!(cache.restore_prefix(&backend, SlotId(999), &a, &m).is_err());
    assert_eq!(cache.stats().l3_nvme.unwrap().recency.memory_touches, 0);
    assert!(cache.park_slot(SlotId(0), node, cache.checkpoint_id_of(node).unwrap(), ParkKind::GenerationTip));
    let parked = cache.restore_prefix_parked(&backend, SlotId(0), &a, &m).unwrap();
    assert_eq!(parked.tier, CacheTier::L1Parked);
    cache.release_sequence_blocks(&parked.blocks).unwrap();
    let restored = cache.restore_prefix(&backend, SlotId(0), &a, &m).unwrap();
    assert_eq!(restored.tier, CacheTier::L1VramAndL2Gdn);
    cache.release_sequence_blocks(&restored.blocks).unwrap();
    cache.spill_all_radix_l1_to_l2(&backend).unwrap();
    let restored = cache.restore_prefix(&backend, SlotId(0), &a, &m).unwrap();
    assert_eq!(restored.tier, CacheTier::L2RamFull);
    cache.release_sequence_blocks(&restored.blocks).unwrap();
    let _ = cache.match_prefix(&b, true);
    let stats = cache.stats();
    let l3 = stats.l3_nvme.unwrap();
    assert_eq!((stats.l1_hits, stats.l2_hits, stats.gdn_l1_parked_hits), (1,1,1));
    assert_eq!((l3.recency.memory_touches, l3.hits, stats.l3_hits), (3,0,0));
    assert!(stats.l3_shadows.is_none());
    cache.audit_invariants(&[]).unwrap();
    drop(cache);

    let mut cache = HiCache::new(HiCacheConfig { l3_budget_bytes: l3.bytes_used - 1, ..cfg }).unwrap();
    assert_eq!(cache.match_prefix(&b, true).usable_len, 0);
    let m = cache.match_prefix(&a, true);
    assert_eq!(m.usable_len, 64);
    assert!(cache.restore_prefix(&backend, SlotId(999), &a, &m).is_err());
    assert_eq!(cache.stats().l3_nvme.unwrap().hits, 0);
    let r = cache.restore_prefix(&backend, SlotId(0), &a, &m).unwrap();
    assert_eq!(r.tier, CacheTier::L3Nvme);
    cache.release_sequence_blocks(&r.blocks).unwrap();
    let m = cache.match_prefix(&a, true);
    let r = cache.restore_prefix(&backend, SlotId(0), &a, &m).unwrap();
    cache.release_sequence_blocks(&r.blocks).unwrap();
    let stats = cache.stats().l3_nvme.unwrap();
    assert_eq!((stats.hits, stats.recency.memory_touches), (1,1));
    cache.audit_invariants(&[]).unwrap();
}

#[test]
fn short_value_threshold_and_protected_boundaries() {
    let mut stats = ShortPrefixStats { min_us_per_mib: 5000, ..Default::default() };
    let end = CheckpointKind::RequestEnd;
    assert!(!stats.defer(end, 64, 32 << 20));
    stats.sampled_prefill_tokens = 100;
    stats.sampled_prefill_us = 100_000;
    assert!(stats.defer(end, 64, 32 << 20));
    assert!(!stats.defer(end, 64, 8 << 20));
    assert!(!stats.defer(end, 160, 32 << 20));
    assert!(!stats.defer(end, 257, 256 << 20));
    assert!(!stats.defer(CheckpointKind::ForkPoint, 4, 32 << 20));
    assert!(!stats.defer(CheckpointKind::MessageBoundary, 4, 32 << 20));
    stats.sampled_prefill_us = 300_000;
    assert!(!stats.defer(end, 64, 32 << 20));
}

#[test]
fn bounded_admission_keeps_every_disk_restorable_length() {
    let mut stats = ShortPrefixStats {
        min_us_per_mib: u64::MAX,
        max_tokens: Some(L3_RESTORE_MIN_GAIN_TOKENS - 1),
        sampled_prefill_tokens: 100,
        sampled_prefill_us: 100_000,
        ..Default::default()
    };
    for n in 1..=257 {
        assert_eq!(stats.defer(CheckpointKind::RequestEnd, n, 32 << 20), n < L3_RESTORE_MIN_GAIN_TOKENS);
        assert!(!stats.defer(CheckpointKind::MessageBoundary, n, 32 << 20));
        assert!(!stats.defer(CheckpointKind::ForkPoint, n, 32 << 20));
    }
    stats.min_us_per_mib = 0;
    assert!(!stats.defer(CheckpointKind::RequestEnd, 31, 32 << 20));
}

#[test]
fn short_admission_and_shadow_replay() {
    let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
    for threshold in [0, u64::MAX] {
        let dir = tempfile::tempdir().unwrap();
        let cfg = HiCacheConfig { l3_dir: Some(dir.path().into()), ..Default::default() };
        let mut cache = HiCache::new(cfg.clone()).unwrap();
        cache.configure_l3(true, threshold);
        cache.record_prefill(64, Duration::from_millis(64));
        let (_, a) = capture(&mut cache, &backend, 1, CheckpointKind::RequestEnd, true);
        let (cold, b) = capture(&mut cache, &backend, 2, CheckpointKind::RequestEnd, true);
        capture(&mut cache, &backend, 3, CheckpointKind::ForkPoint, true);
        capture(&mut cache, &backend, 4, CheckpointKind::MessageBoundary, true);
        let m = cache.match_prefix(&b, true);
        assert!(cache.restore_prefix(&backend, SlotId(999), &b, &m).is_err());
        assert!(!cache.flush_node_to_l3_if_needed(&backend, cold).unwrap());
        let enabled = threshold > 0;
        assert_eq!(cache.stats().l3_nvme.unwrap().writes, if enabled {2} else {4});
        let m = cache.match_prefix(&a, true);
        let r = cache.restore_prefix(&backend, SlotId(0), &a, &m).unwrap();
        assert_eq!(r.tier, CacheTier::L1VramAndL2Gdn);
        let gdn = backend.snapshot_slot_gdn(SlotId(0)).unwrap();
        cache.release_sequence_blocks(&r.blocks).unwrap();
        cache.flush_l3();
        let st = cache.stats();
        assert_eq!(st.l3_short.second_uses, u64::from(enabled));
        assert_eq!(st.l3_short.promotion_enqueues, u64::from(enabled));
        let live = st.l3_nvme.unwrap();
        println!("defer={enabled}, writes={}, bytes={}, deferred_state_bytes={}",
                 live.writes, live.published_bytes, st.l3_short.deferred_state_bytes);
        assert_eq!(live.writes, if enabled {3} else {4});
        for model in st.l3_shadows.unwrap().iter() {
            assert_eq!(model.bytes_used, live.bytes_used);
            assert_eq!(model.write_bytes, live.published_bytes);
            assert_eq!(model.disk_hits, 0);
        }
        drop(cache);
        let mut cache = HiCache::new(cfg).unwrap();
        cache.configure_l3(true, threshold);
        let m = cache.match_prefix(&a, true);
        let r = cache.restore_prefix(&backend, SlotId(1), &a, &m).unwrap();
        assert_eq!(r.tier, CacheTier::L3Nvme);
        assert_eq!(backend.snapshot_slot_gdn(SlotId(1)).unwrap(), gdn);
        cache.release_sequence_blocks(&r.blocks).unwrap();
        for model in cache.stats().l3_shadows.unwrap().iter() {
            assert_eq!(model.prefill_tokens_vs_radix, 64);
            assert_eq!(model.write_bytes, 0);
        }
        assert_eq!(cache.match_prefix(&b, true).usable_len == 0, enabled);
    }
}

#[test]
fn unsuccessful_probes_do_not_turn_cold_grid_points_into_writes() {
    let dir = tempfile::tempdir().unwrap();
    let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
    let mut cache = HiCache::new(HiCacheConfig {
        l3_dir: Some(dir.path().into()),
        ..Default::default()
    }).unwrap();
    let (node, atoms) = capture(&mut cache, &backend, 1, CheckpointKind::PeriodicGrid, false);
    for _ in 0..4 {
        let m = cache.match_prefix(&atoms, true);
        assert!(cache.restore_prefix(&backend, SlotId(999), &atoms, &m).is_err());
    }
    assert!(!cache.flush_node_to_l3_if_needed(&backend, node).unwrap());
    assert_eq!(cache.stats().l3_nvme.unwrap().async_flushes_enqueued, 0);
    let m = cache.match_prefix(&atoms, true);
    let r = cache.restore_prefix(&backend, SlotId(0), &atoms, &m).unwrap();
    cache.release_sequence_blocks(&r.blocks).unwrap();
    assert!(cache.flush_node_to_l3_if_needed(&backend, node).unwrap());
    cache.flush_l3();
    assert_eq!(cache.stats().l3_nvme.unwrap().writes, 1);
}

#[test]
fn additional_boundary_only_persists_after_successful_ram_reuse() {
    let dir = tempfile::tempdir().unwrap();
    let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
    let cfg = HiCacheConfig { l3_dir: Some(dir.path().into()), ..Default::default() };
    let mut cache = HiCache::new(cfg.clone()).unwrap();
    cache.configure_boundary_reuse(true);
    let (cold, cold_atoms) = capture(&mut cache, &backend, 1, CheckpointKind::PenultimateMessageBoundary, false);
    let (_, reused_atoms) = capture(&mut cache, &backend, 2, CheckpointKind::PenultimateMessageBoundary, false);
    let (_, normal_atoms) = capture(&mut cache, &backend, 3, CheckpointKind::MessageBoundary, false);
    let m = cache.match_prefix(&cold_atoms, true);
    assert!(cache.restore_prefix(&backend, SlotId(999), &cold_atoms, &m).is_err());
    assert!(!cache.flush_node_to_l3_if_needed(&backend, cold).unwrap());
    assert_eq!(cache.stats().l3_nvme.unwrap().writes, 0);
    assert!(cache.spill_all_radix_l1_to_l2(&backend).unwrap() > 0);
    let m = cache.match_prefix(&reused_atoms, true);
    let restored = cache.restore_prefix(&backend, SlotId(0), &reused_atoms, &m).unwrap();
    assert_eq!(restored.tier, CacheTier::L2RamFull);
    let gdn = backend.snapshot_slot_gdn(SlotId(0)).unwrap();
    cache.release_sequence_blocks(&restored.blocks).unwrap();
    cache.flush_l3();
    let m = cache.match_prefix(&reused_atoms, true);
    let again = cache.restore_prefix(&backend, SlotId(0), &reused_atoms, &m).unwrap();
    cache.release_sequence_blocks(&again.blocks).unwrap();
    cache.flush_l3();
    let stats = cache.stats();
    assert_eq!(stats.l3_boundary.deferred, 2);
    assert_eq!(stats.l3_boundary.second_uses, 1);
    assert_eq!(stats.l3_boundary.promotion_enqueues, 1);
    assert_eq!(stats.l3_boundary.evictions_before_reuse, 1);
    assert_eq!(stats.l3_short.second_uses, 0);
    assert_eq!(stats.l3_nvme.unwrap().writes, 1);
    cache.audit_invariants(&[]).unwrap();
    drop(cache);

    let mut cache = HiCache::new(cfg).unwrap();
    let m = cache.match_prefix(&reused_atoms, true);
    let restored = cache.restore_prefix(&backend, SlotId(1), &reused_atoms, &m).unwrap();
    assert_eq!(restored.tier, CacheTier::L3Nvme);
    assert_eq!(backend.snapshot_slot_gdn(SlotId(1)).unwrap(), gdn);
    cache.release_sequence_blocks(&restored.blocks).unwrap();
    assert_eq!(cache.match_prefix(&cold_atoms, true).usable_len, 0);
    assert_eq!(cache.match_prefix(&normal_atoms, true).usable_len, 0);
}
