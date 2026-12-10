//! M9 hoisted Stage 0 pre-step backup on the mock GPU.
//!
//! `SoloPw2` queues the next step's Stage 0 pre-step backup at the end of each step (after its verify
//! and any rollback) so GPU 0 copies it while GPU 1 runs the DFlash2 context update and draft. The next
//! Stage 0 submit reuses it only on an exact `(slot, start_pos, hw_page)` match with nothing touching
//! Stage 0 in between. The mock checks every reused copy against a fresh save at submit time
//! (`s0_backup_hoist_mismatches` must stay 0), and these tests cover clean reuse at production sampling
//! settings plus the abort, interleaved-prefill and backend-error paths that must drop the queued copy.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::mpsc;
use vegart_core::sampling::SamplingParams;
use vegart_core::{ReqId, RuntimeConfig, TokenId};
use vegart_hip::{BackendStats, MockBackendConfig, MockFault, MockStageBackend, StageBackend};
use vegart_runtime::{GeneratedTokenEvent, InferenceRequest, SequenceEvent, StageExecutor};

#[derive(Default)]
struct Outcome {
    tokens: Vec<GeneratedTokenEvent>,
    finished: bool,
    error: Option<String>,
}

fn drain(rx: &mut mpsc::UnboundedReceiver<SequenceEvent>, out: &mut Outcome) {
    while let Ok(ev) = rx.try_recv() {
        match ev {
            SequenceEvent::Token(t) => out.tokens.push(t),
            SequenceEvent::Finished { .. } => out.finished = true,
            SequenceEvent::Error(e) => out.error = Some(e),
        }
    }
}

fn request(
    id: u64,
    prompt: &[TokenId],
    sampling: SamplingParams,
) -> (
    InferenceRequest,
    mpsc::UnboundedReceiver<SequenceEvent>,
    Arc<AtomicBool>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let req = InferenceRequest {
        req_id: ReqId(id),
        prompt_tokens: prompt.to_vec(),
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling,
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
        starts_in_thinking: false,
        cancel_flag: Arc::clone(&cancel),
        event_tx: tx,
    };
    (req, rx, cancel)
}

fn backend_cfg(mismatch: usize) -> MockBackendConfig {
    MockBackendConfig {
        vocab_size: 128,
        max_slots: 8,
        l1_block_capacity: 512,
        draft_mismatch_period: mismatch,
        probes: vec![],
    }
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    }
}

/// `SoloPw2` on, production-like chunking (idle budget 2,048, interleave on by default).
fn solo_cfg() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.speculative.enabled = true;
    cfg.speculative.solo_pw2 = true;
    cfg.speculative.solo_draft_tokens = 6;
    cfg.speculative.max_draft_tokens = 7;
    cfg.cache.l1_blocks_override = Some(512);
    cfg.cache.periodic_checkpoint_interval = 4096;
    cfg.scheduler.prefill_chunk_budget_idle = 2048;
    cfg.scheduler.max_batch_tokens = 2048;
    cfg
}

fn exec_with(
    cfg: RuntimeConfig,
    mismatch: usize,
) -> (StageExecutor<MockStageBackend>, Arc<MockStageBackend>) {
    let backend = Arc::new(MockStageBackend::new(backend_cfg(mismatch)).unwrap());
    let exec = StageExecutor::new(cfg, Arc::clone(&backend)).unwrap();
    (exec, backend)
}

/// Isolated cold reference: autoregressive, unchunked, nothing else running.
fn cold(prompt: &[TokenId], sampling: SamplingParams, mismatch: usize) -> Outcome {
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.speculative.enabled = false;
    let full = prompt.len().max(4096);
    cfg.cache.l1_blocks_override = Some(512);
    cfg.scheduler.prefill_chunk_budget_idle = full;
    cfg.scheduler.prefill_chunk_budget_decoding = full;
    cfg.scheduler.max_batch_tokens = full;
    let (mut exec, _) = exec_with(cfg, mismatch);
    let (req, mut rx, _) = request(1, prompt, sampling);
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    let mut out = Outcome::default();
    drain(&mut rx, &mut out);
    assert!(
        out.error.is_none(),
        "cold reference failed: {:?}",
        out.error
    );
    out
}

fn assert_parity(got: &Outcome, expected: &Outcome, what: &str) {
    assert!(
        got.error.is_none(),
        "{what}: unexpected error {:?}",
        got.error
    );
    assert_eq!(
        got.tokens.len(),
        expected.tokens.len(),
        "{what}: token count"
    );
    for (i, (a, b)) in got.tokens.iter().zip(&expected.tokens).enumerate() {
        assert_eq!(a.token_id, b.token_id, "{what}: token mismatch at {i}");
        assert!(
            (a.logprob - b.logprob).abs() < 1e-12,
            "{what}: logprob mismatch at {i}: {} vs {}",
            a.logprob,
            b.logprob
        );
    }
}

fn prompt(len: usize, salt: usize) -> Vec<TokenId> {
    (0..len)
        .map(|i| TokenId::new(((i * 11 + salt * 29 + 5) % 120) as u32))
        .collect()
}

fn hoist_summary(s: &BackendStats) -> String {
    format!(
        "hoists={} hits={} drops={} mismatches={}",
        s.s0_backup_hoists,
        s.s0_backup_hoist_hits,
        s.s0_backup_hoist_drops,
        s.s0_backup_hoist_mismatches
    )
}

/// Step until `out` has at least `n` tokens.
fn step_until_tokens(
    exec: &mut StageExecutor<MockStageBackend>,
    rx: &mut mpsc::UnboundedReceiver<SequenceEvent>,
    out: &mut Outcome,
    n: usize,
) {
    for _ in 0..500 {
        drain(rx, out);
        if out.tokens.len() >= n {
            return;
        }
        exec.step().unwrap();
    }
    panic!("decoder never reached {n} tokens");
}

#[test]
fn hoisted_backup_is_reused_bitwise_at_production_sampling() {
    // T = 1.0 / top_p 0.95 / top_k 20 with periodic draft mismatches: accepted, A-rejected and
    // B-rejected steps all queue the next backup; every reuse must equal a fresh save.
    for mismatch in [0usize, 3] {
        let sampling = SamplingParams {
            max_tokens: 80,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            seed: Some(0xC0FF_EE00 + mismatch as u64),
            logprobs: true,
            ..SamplingParams::default()
        };
        let p = prompt(70, 3);
        let (mut exec, backend) = exec_with(solo_cfg(), mismatch);
        let (req, mut rx, _) = request(1, &p, sampling);
        exec.submit(req).unwrap();
        exec.run_until_idle(5000).unwrap();
        exec.audit_invariants().unwrap();
        let mut out = Outcome::default();
        drain(&mut rx, &mut out);
        assert!(out.error.is_none() && out.finished && out.tokens.len() == 80);
        let s = backend.stats();
        eprintln!(
            "production sampling mismatch={mismatch}: {}",
            hoist_summary(&s)
        );
        assert!(exec.status().spec.solo_steps >= 4);
        assert_eq!(s.s0_backup_hoist_mismatches, 0);
        assert!(s.s0_backup_hoist_hits >= 3, "{}", hoist_summary(&s));
        assert!(s.s0_backup_hoist_hits + s.s0_backup_hoist_drops <= s.s0_backup_hoists);
    }
}

#[test]
fn hoisted_backup_is_dropped_on_abort_and_slot_reuse() {
    // Cancel mid-decode with a backup queued, then continue the same conversation (prompt = old
    // prompt + emitted tokens) so the new request lands on the same slot, position and pages: the
    // queued copy must not be reused across the abort.
    let mismatch = 3;
    let p1 = prompt(64, 5);
    let (mut exec, backend) = exec_with(solo_cfg(), mismatch);
    let (req, mut rx1, cancel) = request(1, &p1, greedy(200));
    exec.submit(req).unwrap();
    let mut out1 = Outcome::default();
    step_until_tokens(&mut exec, &mut rx1, &mut out1, 12);
    let before = backend.stats();
    assert!(
        before.s0_backup_hoist_hits >= 1,
        "{}",
        hoist_summary(&before)
    );
    cancel.store(true, Ordering::SeqCst);
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    drain(&mut rx1, &mut out1);

    let mut p2 = p1.clone();
    p2.extend(out1.tokens.iter().map(|t| t.token_id));
    let cold2 = cold(&p2, greedy(40), mismatch);
    let (req, mut rx2, _) = request(2, &p2, greedy(40));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    let mut out2 = Outcome::default();
    drain(&mut rx2, &mut out2);
    assert_parity(&out2, &cold2, "continuation after abort");

    let s = backend.stats();
    eprintln!("abort: {}", hoist_summary(&s));
    assert_eq!(s.s0_backup_hoist_mismatches, 0);
    assert!(
        s.s0_backup_hoist_drops > before.s0_backup_hoist_drops,
        "{}",
        hoist_summary(&s)
    );
    assert!(s.s0_backup_hoist_hits > before.s0_backup_hoist_hits);
}

#[test]
fn hoisted_backup_is_dropped_by_interleaved_prefill() {
    // A long prompt arrives while a `SoloPw2` decoder runs: the pipelined prefill lane touches
    // Stage 0, so a queued backup is dropped and re-saved; both streams stay bitwise cold-exact.
    let mismatch = 3;
    let dec_prompt = prompt(40, 1);
    let long = prompt(2000, 7);
    let cold_dec = cold(&dec_prompt, greedy(60), mismatch);
    let cold_long = cold(&long, greedy(8), mismatch);

    let (mut exec, backend) = exec_with(solo_cfg(), mismatch);
    let (req, mut rx, _) = request(1, &dec_prompt, greedy(60));
    exec.submit(req).unwrap();
    let mut dec = Outcome::default();
    step_until_tokens(&mut exec, &mut rx, &mut dec, 10);
    let before = backend.stats();
    let (req, mut rx_long, _) = request(2, &long, greedy(8));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    drain(&mut rx, &mut dec);
    let mut long_out = Outcome::default();
    drain(&mut rx_long, &mut long_out);
    assert_parity(&dec, &cold_dec, "decoder across interleaved prefill");
    assert_parity(&long_out, &cold_long, "interleaved long prompt");

    let s = backend.stats();
    eprintln!("interleave: {}", hoist_summary(&s));
    assert_eq!(s.s0_backup_hoist_mismatches, 0);
    assert!(
        s.s0_backup_hoist_drops > before.s0_backup_hoist_drops,
        "{}",
        hoist_summary(&s)
    );
}

#[test]
fn hoisted_backup_is_dropped_on_backend_error() {
    // A decode collect fault fails the `SoloPw2` decoder mid-stream; the engine quiesces and the
    // next request on the freed slot must be cold-exact with no stale backup reused.
    let mismatch = 3;
    let p1 = prompt(48, 2);
    let p2 = prompt(52, 9);
    let cold2 = cold(&p2, greedy(40), mismatch);
    let (mut exec, backend) = exec_with(solo_cfg(), mismatch);
    let (req, mut rx1, _) = request(1, &p1, greedy(200));
    exec.submit(req).unwrap();
    let mut out1 = Outcome::default();
    step_until_tokens(&mut exec, &mut rx1, &mut out1, 10);
    let before = backend.stats();
    backend.inject_fault(MockFault::DecodeCollect, 1);
    let mut saw_err = false;
    for _ in 0..500 {
        if !exec.has_work() {
            break;
        }
        saw_err |= exec.step().is_err();
        exec.audit_invariants().unwrap();
    }
    assert!(saw_err, "decode fault must surface as a step error");
    drain(&mut rx1, &mut out1);
    assert!(out1.error.is_some(), "decoder must be failed by the fault");

    let (req, mut rx2, _) = request(2, &p2, greedy(40));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    let mut out2 = Outcome::default();
    drain(&mut rx2, &mut out2);
    assert_parity(&out2, &cold2, "request after decode fault");

    let s = backend.stats();
    eprintln!("error: {}", hoist_summary(&s));
    assert_eq!(s.s0_backup_hoist_mismatches, 0);
    assert!(
        s.s0_backup_hoist_drops > before.s0_backup_hoist_drops,
        "{}",
        hoist_summary(&s)
    );
    assert!(s.s0_backup_hoist_hits > before.s0_backup_hoist_hits);
}
