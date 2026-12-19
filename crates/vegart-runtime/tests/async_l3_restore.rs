//! Non-blocking L3 prefix restore (`SequencePhase::Restoring`) end to end on the mock backend:
//! decoders keep running while the read is in flight, the restored prompt is bitwise identical
//! to cold prefill, a client disconnect mid-read leaks nothing, and a corrupt entry falls back
//! to cold prefill with exact parity.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use vegart_cache::CacheTier;
use vegart_core::sampling::SamplingParams;
use vegart_core::{ReqId, RuntimeConfig, TokenId};
use vegart_hip::{MockBackendConfig, MockStageBackend};
use vegart_runtime::{
    FinishReason, GeneratedTokenEvent, InferenceRequest, SequenceEvent, StageExecutor,
};

struct Outcome {
    tokens: Vec<GeneratedTokenEvent>,
    finish: Option<FinishReason>,
    cached: usize,
    tier: CacheTier,
}

fn drain(rx: &mut mpsc::UnboundedReceiver<SequenceEvent>, out: &mut Outcome) {
    while let Ok(ev) = rx.try_recv() {
        match ev {
            SequenceEvent::Token(t) => out.tokens.push(t),
            SequenceEvent::Finished {
                reason,
                cached_prefix_tokens,
                cache_tier,
                ..
            } => {
                out.finish = Some(reason);
                out.cached = cached_prefix_tokens;
                out.tier = cache_tier;
            }
            SequenceEvent::Error(e) => panic!("unexpected engine error: {e}"),
        }
    }
}

fn new_outcome() -> Outcome {
    Outcome {
        tokens: Vec::new(),
        finish: None,
        cached: 0,
        tier: CacheTier::Miss,
    }
}

fn backend_cfg() -> MockBackendConfig {
    MockBackendConfig {
        vocab_size: 128,
        max_slots: 4,
        l1_block_capacity: 512,
        draft_mismatch_period: 3,
        probes: vec![],
    }
}

fn runtime_cfg(l3: Option<&Path>) -> RuntimeConfig {
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.cache.l3_nvme_dir = l3.map(Path::to_path_buf);
    cfg.cache.l3_nvme_budget_bytes = 64 * 1024 * 1024;
    cfg
}

fn sampling(max_tokens: usize) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    }
}

/// Prompt whose last message boundary (1000) is what a follow-up resumes from.
fn long_prompt() -> (Vec<TokenId>, Vec<usize>) {
    let p: Vec<TokenId> = (0..1006).map(|i| TokenId::new((i * 7 + 3) % 120 + 1)).collect();
    (p, vec![64, 1000])
}

fn request(
    id: u64,
    prompt: &[TokenId],
    boundaries: &[usize],
    sampling: SamplingParams,
) -> (
    InferenceRequest,
    mpsc::UnboundedReceiver<SequenceEvent>,
    Arc<AtomicBool>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    (
        InferenceRequest {
            req_id: ReqId(id),
            prompt_tokens: prompt.to_vec(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: boundaries.to_vec(),
            sampling,
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::clone(&cancel),
            event_tx: tx,
        },
        rx,
        cancel,
    )
}

fn run_alone(cfg: RuntimeConfig, prompt: &[TokenId], boundaries: &[usize]) -> Outcome {
    let backend = Arc::new(MockStageBackend::new(backend_cfg()).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();
    let (req, mut rx, _) = request(1, prompt, boundaries, sampling(12));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    let mut out = new_outcome();
    drain(&mut rx, &mut out);
    out
}

fn assert_parity(got: &Outcome, want: &Outcome) {
    assert_eq!(got.tokens.len(), want.tokens.len());
    for (i, (a, b)) in got.tokens.iter().zip(&want.tokens).enumerate() {
        assert_eq!(a.token_id, b.token_id, "token mismatch at {i}");
        assert_eq!(
            a.logprob.to_bits(),
            b.logprob.to_bits(),
            "|dlp| != 0 at {i}: {} vs {}",
            a.logprob,
            b.logprob
        );
        for (ta, tb) in a.top_logprobs.iter().zip(&b.top_logprobs) {
            assert_eq!(ta.token_id, tb.token_id);
            assert_eq!(ta.logprob.to_bits(), tb.logprob.to_bits());
        }
    }
}

/// Process 1: run the long prompt once so its last message boundary is persisted to L3.
fn seed_l3(dir: &Path) {
    let (p, b) = long_prompt();
    let first = run_alone(runtime_cfg(Some(dir)), &p, &b);
    assert_eq!(first.tier, CacheTier::Miss);
}

/// (a) + (c): while a 300 ms L3 read is in flight, a decoding sequence keeps producing tokens
/// on every step (no step comes close to the read time), then the restored prompt matches a
/// cold run bitwise.
#[test]
fn decoders_never_pause_while_an_l3_restore_reads_and_restore_matches_cold() {
    let dir = tempfile::tempdir().unwrap();
    let (prompt, boundaries) = long_prompt();
    let cold = run_alone(runtime_cfg(None), &prompt, &boundaries);
    seed_l3(dir.path());

    // Process 2 (restart): the reader takes 300 ms per read.
    let backend = Arc::new(MockStageBackend::new(backend_cfg()).unwrap());
    let mut exec = StageExecutor::new(runtime_cfg(Some(dir.path())), backend).unwrap();
    let read_delay = Duration::from_millis(300);
    exec.hicache()
        .l3()
        .unwrap()
        .set_read_delay_for_tests(read_delay);

    let decoder_prompt: Vec<TokenId> = (0..40).map(|i| TokenId::new(i % 50 + 60)).collect();
    let (dreq, mut drx, dcancel) = request(10, &decoder_prompt, &[], sampling(6000));
    exec.submit(dreq).unwrap();
    let mut dout = new_outcome();
    let t0 = Instant::now();
    while dout.tokens.len() < 8 {
        exec.step().unwrap();
        drain(&mut drx, &mut dout);
        assert!(t0.elapsed() < Duration::from_secs(30));
    }

    let (preq, mut prx, _) = request(11, &prompt, &boundaries, sampling(12));
    exec.submit(preq).unwrap();
    exec.step().unwrap();
    assert_eq!(
        exec.hicache().l3_restores_inflight(),
        1,
        "the L3 hit waits in Restoring"
    );
    let restore_started = Instant::now();
    let tokens_before = dout.tokens.len();
    let mut steps_during = 0usize;
    let mut max_step = Duration::ZERO;
    while exec.hicache().l3_restores_inflight() > 0 {
        let s = Instant::now();
        exec.step().unwrap();
        max_step = max_step.max(s.elapsed());
        steps_during += 1;
        drain(&mut drx, &mut dout);
        assert!(restore_started.elapsed() < Duration::from_secs(30));
    }
    let restore_wall = restore_started.elapsed();
    let decoded_during = dout.tokens.len() - tokens_before;
    eprintln!(
        "restore wall {restore_wall:?}: {steps_during} steps, {decoded_during} decoder tokens, \
         max step {max_step:?}"
    );
    assert!(restore_wall >= read_delay, "the read really took {read_delay:?}");
    assert!(decoded_during > 0, "the decoder kept generating during the read");
    assert!(steps_during > 10, "the engine kept stepping during the read");
    assert!(
        max_step < read_delay / 3,
        "no step waited on the read: max step {max_step:?}"
    );

    dcancel.store(true, Ordering::Release);
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    let mut pout = new_outcome();
    drain(&mut prx, &mut pout);
    assert_eq!(pout.tier, CacheTier::L3Nvme);
    assert_eq!(pout.cached, 1000);
    assert_parity(&pout, &cold);
    let st = exec.status().cache;
    assert_eq!(st.async_l3_restores, 1);
    assert_eq!(st.async_l3_restores_inflight, 0);
    assert_eq!(st.l3_nvme.unwrap().corrupt_quarantined, 0);
    assert_eq!(exec.free_slot_count(), 4);
}

/// (d): a client that disconnects while its prefix is still being read leaks no slot, no L1
/// block and no hold; the late read result is dropped.
#[test]
fn disconnect_during_restoring_leaks_no_blocks_or_slots() {
    let dir = tempfile::tempdir().unwrap();
    let (prompt, boundaries) = long_prompt();
    seed_l3(dir.path());

    let backend = Arc::new(MockStageBackend::new(backend_cfg()).unwrap());
    let mut exec = StageExecutor::new(runtime_cfg(Some(dir.path())), backend).unwrap();
    let free_before = exec.hicache().l1_free_blocks();
    exec.hicache()
        .l3()
        .unwrap()
        .set_read_delay_for_tests(Duration::from_millis(200));
    let (req, mut rx, cancel) = request(1, &prompt, &boundaries, sampling(12));
    exec.submit(req).unwrap();
    exec.step().unwrap();
    assert_eq!(exec.hicache().l3_restores_inflight(), 1);
    assert_eq!(exec.free_slot_count(), 4, "Restoring holds no slot");

    cancel.store(true, Ordering::Release);
    exec.step().unwrap();
    assert!(!exec.has_work(), "the cancelled sequence was reaped");
    assert_eq!(exec.hicache().l3_restores_inflight(), 0);
    let mut out = new_outcome();
    drain(&mut rx, &mut out);
    assert_eq!(out.finish, Some(FinishReason::Cancelled));

    std::thread::sleep(Duration::from_millis(300));
    exec.step().unwrap();
    assert_eq!(exec.hicache().l3().unwrap().reads_in_flight(), 0, "late result dropped");
    exec.audit_invariants().unwrap();
    assert_eq!(exec.free_slot_count(), 4);
    assert_eq!(exec.hicache().l1_free_blocks(), free_before, "zero L1 blocks leaked");
    let st = exec.status().cache;
    assert_eq!(st.async_l3_restores_cancelled, 1);
    assert_eq!(st.async_l3_restores, 0);

    // The same prompt still restores normally afterwards.
    exec.hicache()
        .l3()
        .unwrap()
        .set_read_delay_for_tests(Duration::ZERO);
    let (req, mut rx, _) = request(2, &prompt, &boundaries, sampling(12));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    let mut out = new_outcome();
    drain(&mut rx, &mut out);
    assert_eq!(out.tier, CacheTier::L3Nvme);
    exec.audit_invariants().unwrap();
}

/// A corrupt L3 entry fails the background read, is quarantined, and the request falls back to
/// cold prefill with exact parity.
#[test]
fn corrupt_l3_entry_falls_back_to_cold_with_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    let (prompt, boundaries) = long_prompt();
    let cold = run_alone(runtime_cfg(None), &prompt, &boundaries);
    seed_l3(dir.path());
    for shard in std::fs::read_dir(dir.path().join("blocks")).unwrap() {
        for f in std::fs::read_dir(shard.unwrap().path()).unwrap() {
            let path = f.unwrap().path();
            let mut raw = std::fs::read(&path).unwrap();
            let last = raw.len() - 1;
            raw[last] ^= 0x5A;
            std::fs::write(&path, raw).unwrap();
        }
    }
    let backend = Arc::new(MockStageBackend::new(backend_cfg()).unwrap());
    let mut exec = StageExecutor::new(runtime_cfg(Some(dir.path())), backend).unwrap();
    let (req, mut rx, _) = request(1, &prompt, &boundaries, sampling(12));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    let mut out = new_outcome();
    drain(&mut rx, &mut out);
    assert_eq!(out.tier, CacheTier::Miss);
    assert_parity(&out, &cold);
    let st = exec.status().cache;
    assert_eq!(st.async_l3_restore_fallbacks, 1);
    assert!(st.l3_nvme.unwrap().corrupt_quarantined >= 1);
    assert_eq!(exec.free_slot_count(), 4);
}

#[test]
fn short_prefix_second_use_survives_restart_with_exact_logprobs() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = runtime_cfg(Some(dir.path()));
    cfg.cache.l3_shadow_budgets = true;
    cfg.cache.l3_short_min_us_per_mib = u64::MAX;
    let prompt: Vec<_> = (0..160).map(|i| TokenId::new(i % 110 + 1)).collect();
    let cold = run_alone(runtime_cfg(None), &prompt, &[]);
    {
        let backend = Arc::new(MockStageBackend::new(backend_cfg()).unwrap());
        let mut exec = StageExecutor::new(cfg.clone(), backend).unwrap();
        for (i, len) in [96, 160].into_iter().enumerate() {
            let (req, mut rx, _) = request(i as u64 + 1, &prompt[..len], &[], sampling(12));
            exec.submit(req).unwrap();
            exec.run_until_idle(5000).unwrap();
            exec.audit_invariants().unwrap();
            let mut out = new_outcome();
            drain(&mut rx, &mut out);
            let st = exec.status().cache;
            if i == 0 {
                assert!(st.l3_short.deferred > 0);
                assert_eq!(st.l3_nvme.unwrap().async_flushes_enqueued, 0);
            } else {
                assert_eq!(out.cached, 96);
                assert_eq!(st.l3_short.promotion_enqueues, 1);
                assert_eq!(st.l3_shadows.unwrap()[0].disk_hits, 0);
                assert_parity(&out, &cold);
            }
        }
    }
    let warm = run_alone(cfg, &prompt, &[]);
    assert_eq!(warm.tier, CacheTier::L3Nvme);
    assert_eq!(warm.cached, 96);
    assert_parity(&warm, &cold);
}
