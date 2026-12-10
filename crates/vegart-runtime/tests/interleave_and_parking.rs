//! Mock-GPU tests for `PP=2` gap-filling prefill/decode interleave and zero-VRAM idle-slot GDN
//! parking, both checked bitwise (token ids and FP64 logprobs) against isolated cold runs.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::mpsc;
use vegart_cache::CacheTier;
use vegart_core::sampling::SamplingParams;
use vegart_core::{ReqId, RuntimeConfig, TokenId};
use vegart_hip::{
    MockBackendConfig, MockFault, MockLaneOp, MockPrefillChunk, MockStageBackend, StageBackend,
};
use vegart_runtime::{
    FinishReason, GeneratedTokenEvent, InferenceRequest, SequenceEvent, StageExecutor,
};

struct Outcome {
    tokens: Vec<GeneratedTokenEvent>,
    finish: Option<FinishReason>,
    tier: CacheTier,
    cached_prefix_tokens: usize,
    error: Option<String>,
}

fn drain(rx: &mut mpsc::UnboundedReceiver<SequenceEvent>, out: &mut Outcome) {
    while let Ok(ev) = rx.try_recv() {
        match ev {
            SequenceEvent::Token(t) => out.tokens.push(t),
            SequenceEvent::Finished {
                reason,
                cache_tier,
                cached_prefix_tokens,
                ..
            } => {
                out.finish = Some(reason);
                out.tier = cache_tier;
                out.cached_prefix_tokens = cached_prefix_tokens;
            }
            SequenceEvent::Error(e) => out.error = Some(e),
        }
    }
}

fn new_outcome() -> Outcome {
    Outcome {
        tokens: Vec::new(),
        finish: None,
        tier: CacheTier::Miss,
        cached_prefix_tokens: 0,
        error: None,
    }
}

fn collect(rx: &mut mpsc::UnboundedReceiver<SequenceEvent>) -> Outcome {
    let mut out = new_outcome();
    drain(rx, &mut out);
    out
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

fn request(
    id: u64,
    prompt: &[TokenId],
    boundaries: Vec<usize>,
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
        message_boundaries: boundaries,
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

/// Production-like mock profile: idle budget 2,048 (four pipelined micro-chunks per long slice)
/// and no periodic checkpoint grid, so only the chunk policy and message boundaries cut chunks.
fn interleave_cfg() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.cache.l1_blocks_override = Some(512);
    cfg.cache.periodic_checkpoint_interval = 4096;
    cfg.scheduler.prefill_chunk_budget_idle = 2048;
    cfg.scheduler.max_batch_tokens = 2048;
    cfg
}

fn exec_with(
    cfg: RuntimeConfig,
    bcfg: MockBackendConfig,
) -> (StageExecutor<MockStageBackend>, Arc<MockStageBackend>) {
    let backend = Arc::new(MockStageBackend::new(bcfg).unwrap());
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
    let (mut exec, _) = exec_with(cfg, backend_cfg(mismatch));
    let (req, mut rx, _) = request(1, prompt, vec![], sampling);
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    let out = collect(&mut rx);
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
        assert_eq!(
            a.top_logprobs.len(),
            b.top_logprobs.len(),
            "{what}: top-k len at {i}"
        );
        for (ta, tb) in a.top_logprobs.iter().zip(&b.top_logprobs) {
            assert_eq!(ta.token_id, tb.token_id, "{what}: top-k token at {i}");
            assert!(
                (ta.logprob - tb.logprob).abs() < 1e-12,
                "{what}: top-k logprob at {i}"
            );
        }
    }
}

fn long_prompt(len: usize, salt: usize) -> Vec<TokenId> {
    (0..len)
        .map(|i| TokenId::new(((i * 19 + salt * 7 + 3) % 120) as u32))
        .collect()
}

fn short_prompt(len: usize, salt: usize) -> Vec<TokenId> {
    (0..len)
        .map(|i| TokenId::new(((i * 11 + salt * 29 + 5) % 120) as u32))
        .collect()
}

/// Step until every listed decoder has emitted its first token (all are `Decoding`).
fn step_until_decoding(
    exec: &mut StageExecutor<MockStageBackend>,
    rxs: &mut [mpsc::UnboundedReceiver<SequenceEvent>],
    outs: &mut [Outcome],
) {
    for _ in 0..100 {
        for (rx, out) in rxs.iter_mut().zip(outs.iter_mut()) {
            drain(rx, out);
        }
        if outs.iter().all(|o| !o.tokens.is_empty()) {
            return;
        }
        exec.step().unwrap();
    }
    panic!("decoders never started");
}

fn interleaved_chunks(log: &[MockPrefillChunk]) -> Vec<(usize, usize)> {
    log.iter()
        .filter(|c| c.interleaved)
        .map(|c| (c.lo, c.hi))
        .collect()
}

#[test]
fn interleave_emits_decode_tokens_every_micro_chunk_and_matches_cold() {
    let mismatch = 3;
    let dec_prompt = short_prompt(40, 1);
    let long = long_prompt(2000, 1);
    let cold_dec = cold(&dec_prompt, greedy(60), mismatch);
    let cold_long = cold(&long, greedy(8), mismatch);

    let (mut exec, backend) = exec_with(interleave_cfg(), backend_cfg(mismatch));
    let (req, rx, _) = request(1, &dec_prompt, vec![], greedy(60));
    exec.submit(req).unwrap();
    let mut rxs = vec![rx];
    let mut outs = vec![new_outcome()];
    step_until_decoding(&mut exec, &mut rxs, &mut outs);

    let (req, mut rx_long, _) = request(2, &long, vec![], greedy(8));
    exec.submit(req).unwrap();
    let mut long_out = new_outcome();
    let before = outs[0].tokens.len();
    // One step admits the long prompt and prefills its whole 2,000-token slice interleaved.
    while long_out.tokens.is_empty() {
        exec.step().unwrap();
        drain(&mut rx_long, &mut long_out);
        exec.audit_invariants().unwrap();
    }
    drain(&mut rxs[0], &mut outs[0]);

    let st = exec.status();
    let chunks = interleaved_chunks(&backend.prefill_chunk_log());
    // production(2000, 2048): head 256, mb 1024, tail 256.
    assert_eq!(
        chunks,
        vec![(0, 256), (256, 1024), (1024, 1744), (1744, 2000)]
    );
    assert_eq!(st.interleaved_prefill_chunks, chunks.len() as u64);
    // (a) The decoder advanced `interleave_decode_steps_per_chunk` times per micro-chunk while
    //     the long prompt prefilled.
    let turns = interleave_cfg().scheduler.interleave_decode_steps_per_chunk as u64;
    assert_eq!(turns, 2, "production default");
    assert_eq!(st.interleaved_decode_steps, turns * chunks.len() as u64);
    assert!(st.interleaved_decode_tokens >= turns * chunks.len() as u64);
    assert_eq!(st.interleaved_prefill_tokens, 2000);
    assert!(st.interleaved_lane_secs > 0.0);
    assert!(
        outs[0].tokens.len() - before >= chunks.len(),
        "decoder emitted {} tokens across {} micro-chunks",
        outs[0].tokens.len() - before,
        chunks.len()
    );
    assert!(!backend.has_active_prefill_lane());

    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    drain(&mut rxs[0], &mut outs[0]);
    drain(&mut rx_long, &mut long_out);
    assert_parity(&outs[0], &cold_dec, "decoder");
    assert_parity(&long_out, &cold_long, "long prompt");
    assert!(
        exec.status().spec.rollbacks > 0,
        "mismatch period 3 must exercise rollbacks"
    );
}

/// Run one interleaved 2,000-token prefill next to an active decoder with `turns` decode turns per
/// gap and return the lane's submission order.
fn lane_schedule(turns: usize) -> Vec<MockLaneOp> {
    let mismatch = 3;
    let dec_prompt = short_prompt(40, 2);
    let long = long_prompt(2000, 2);
    let cold_dec = cold(&dec_prompt, greedy(80), mismatch);
    let cold_long = cold(&long, greedy(4), mismatch);

    let mut cfg = interleave_cfg();
    cfg.scheduler.interleave_decode_steps_per_chunk = turns;
    let (mut exec, backend) = exec_with(cfg, backend_cfg(mismatch));
    let (req, rx, _) = request(1, &dec_prompt, vec![], greedy(80));
    exec.submit(req).unwrap();
    let mut rxs = vec![rx];
    let mut outs = vec![new_outcome()];
    step_until_decoding(&mut exec, &mut rxs, &mut outs);
    let (req, mut rx_long, _) = request(2, &long, vec![], greedy(4));
    exec.submit(req).unwrap();
    let mut long_out = new_outcome();
    while long_out.tokens.is_empty() {
        exec.step().unwrap();
        drain(&mut rx_long, &mut long_out);
        exec.audit_invariants().unwrap();
    }
    let ops = backend.lane_op_log();
    exec.run_until_idle(5000).unwrap();
    drain(&mut rxs[0], &mut outs[0]);
    drain(&mut rx_long, &mut long_out);
    assert_parity(&outs[0], &cold_dec, "decoder");
    assert_parity(&long_out, &cold_long, "long prompt");
    ops
}

#[test]
fn interleave_queues_next_stage0_before_stage1_so_both_gpus_overlap() {
    for turns in [1usize, 2, 3] {
        let ops = lane_schedule(turns);
        let pos = |op: MockLaneOp| {
            ops.iter()
                .position(|&o| o == op)
                .unwrap_or_else(|| panic!("turns={turns}: {op:?} missing from {ops:?}"))
        };
        let n = ops
            .iter()
            .filter(|o| matches!(o, MockLaneOp::PrefillStage0(_)))
            .count();
        assert_eq!(n, 4, "turns={turns}: four micro-chunks");
        for k in 0..n {
            let s0 = pos(MockLaneOp::PrefillStage0(k));
            let s1 = pos(MockLaneOp::PrefillStage1(k));
            assert!(s0 < s1, "turns={turns}: S0[{k}] before S1[{k}]");
            if k + 1 < n {
                // True overlap: `S0[k + 1]` is already queued on GPU 0 when `S1[k]` is launched,
                // so GPU 0 computes `S0[k + 1]` while GPU 1 computes `S1[k]`.
                let s0_next = pos(MockLaneOp::PrefillStage0(k + 1));
                assert!(
                    s0_next < s1,
                    "turns={turns}: S0[{}] must be queued before S1[{k}]: {ops:?}",
                    k + 1
                );
                // Exactly `turns` decode Stage 0s sit between `S0[k]` and `S0[k + 1]` on GPU 0, and
                // every one of them was collected (verified, emitted) before `S1[k]`.
                let between = &ops[s0 + 1..s0_next];
                let d0 = between
                    .iter()
                    .filter(|&&o| o == MockLaneOp::DecodeStage0)
                    .count();
                assert_eq!(d0, turns, "turns={turns}: decode turns in gap {k}: {ops:?}");
                let gap_lo = if k == 0 {
                    s0
                } else {
                    pos(MockLaneOp::PrefillStage1(k - 1))
                };
                let collects = ops[gap_lo + 1..s1]
                    .iter()
                    .filter(|&&o| o == MockLaneOp::DecodeCollect)
                    .count();
                assert_eq!(collects, turns, "turns={turns}: collects before S1[{k}]");
            }
            if k >= 1 {
                // Never two Stage 0 micro-chunks ahead: `S1[k - 1]` precedes `S0[k + 1]`.
                if k + 1 < n {
                    assert!(
                        pos(MockLaneOp::PrefillStage1(k - 1)) < pos(MockLaneOp::PrefillStage0(k + 1)),
                        "turns={turns}: S1[{}] before S0[{}]",
                        k - 1,
                        k + 1
                    );
                }
            }
        }
    }
}

#[test]
fn interleaved_chunk_cuts_match_idle_cuts_exactly() {
    // A message boundary and the periodic grid add checkpoint cuts the policy must honour identically.
    let long = long_prompt(3000, 2);
    let boundaries = vec![1300, 2950];
    let mut cfg = interleave_cfg();
    cfg.cache.periodic_checkpoint_interval = 1024;

    // Idle reference: the long prompt alone.
    let (mut idle, idle_backend) = exec_with(cfg.clone(), backend_cfg(0));
    let (req, mut rx_idle, _) = request(1, &long, boundaries.clone(), greedy(4));
    idle.submit(req).unwrap();
    idle.run_until_idle(5000).unwrap();
    let idle_out = collect(&mut rx_idle);
    let idle_chunks: Vec<(usize, usize)> = idle_backend
        .prefill_chunk_log()
        .iter()
        .map(|c| {
            assert!(!c.interleaved);
            (c.lo, c.hi)
        })
        .collect();
    assert!(idle_chunks.len() >= 6, "idle cuts: {idle_chunks:?}");

    // Same prompt while two decoders are active.
    let (mut exec, backend) = exec_with(cfg, backend_cfg(0));
    let mut rxs = Vec::new();
    for s in 0..2 {
        let (req, rx, _) = request(
            10 + s,
            &short_prompt(30 + s as usize, s as usize),
            vec![],
            greedy(400),
        );
        exec.submit(req).unwrap();
        rxs.push(rx);
    }
    let mut outs = vec![new_outcome(), new_outcome()];
    step_until_decoding(&mut exec, &mut rxs, &mut outs);
    backend.clear_prefill_chunk_log();
    let (req, mut rx_long, _) = request(2, &long, boundaries, greedy(4));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();

    let log = backend.prefill_chunk_log();
    assert!(
        log.iter().all(|c| c.interleaved),
        "decoders were active for every slice: {log:?}"
    );
    // (b) Identical micro-chunk cuts with and without concurrent decode.
    assert_eq!(interleaved_chunks(&log), idle_chunks);
    assert_parity(&collect(&mut rx_long), &idle_out, "long prompt vs idle");
}

#[test]
fn interleave_has_zero_cross_slot_corruption_with_rollbacks_and_cancel() {
    let mismatch = 3;
    let long = long_prompt(1900, 3);
    let dec_prompts: Vec<Vec<TokenId>> = (0..3).map(|s| short_prompt(24 + s * 9, s + 3)).collect();
    let budgets = [70usize, 90, 110];
    let colds: Vec<Outcome> = dec_prompts
        .iter()
        .zip(budgets)
        .map(|(p, n)| cold(p, greedy(n), mismatch))
        .collect();
    let cold_long = cold(&long, greedy(12), mismatch);

    let (mut exec, backend) = exec_with(interleave_cfg(), backend_cfg(mismatch));
    let mut rxs = Vec::new();
    let mut cancels = Vec::new();
    for (s, p) in dec_prompts.iter().enumerate() {
        let (req, rx, cancel) = request(s as u64 + 1, p, vec![], greedy(budgets[s]));
        exec.submit(req).unwrap();
        rxs.push(rx);
        cancels.push(cancel);
    }
    let mut outs: Vec<Outcome> = (0..3).map(|_| new_outcome()).collect();
    step_until_decoding(&mut exec, &mut rxs, &mut outs);
    let (req, mut rx_long, _) = request(9, &long, vec![], greedy(12));
    exec.submit(req).unwrap();
    // Cancel one decoder mid-run: it must stop cleanly without disturbing the others.
    for _ in 0..3 {
        exec.step().unwrap();
        exec.audit_invariants().unwrap();
    }
    cancels[2].store(true, Ordering::Release);
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();

    let st = exec.status();
    assert!(
        st.interleaved_decode_steps >= 3,
        "interleave never ran: {}",
        st.interleaved_decode_steps
    );
    assert!(st.spec.rollbacks > 0);
    assert!(!backend.has_active_prefill_lane());
    for (s, rx) in rxs.iter_mut().enumerate() {
        drain(rx, &mut outs[s]);
    }
    // (c) Every surviving stream is bitwise identical to its isolated cold run.
    assert_parity(&outs[0], &colds[0], "decoder 0");
    assert_parity(&outs[1], &colds[1], "decoder 1");
    assert_eq!(outs[2].finish, Some(FinishReason::Cancelled));
    for (i, (a, b)) in outs[2].tokens.iter().zip(&colds[2].tokens).enumerate() {
        assert_eq!(
            a.token_id, b.token_id,
            "cancelled decoder diverged before cancel at {i}"
        );
    }
    assert_parity(&collect(&mut rx_long), &cold_long, "long prompt");
}

#[test]
fn interleave_recovers_from_decode_and_prefill_faults_mid_lane() {
    let dec_prompt = short_prompt(36, 7);
    let long = long_prompt(2000, 4);
    let cold_long = cold(&long, greedy(6), 0);
    let cold_dec = cold(&dec_prompt, greedy(120), 0);

    // Decode fault on the 2nd interleaved collect: the decoder fails, the prefill completes.
    let (mut exec, backend) = exec_with(interleave_cfg(), backend_cfg(0));
    let (req, rx, _) = request(1, &dec_prompt, vec![], greedy(120));
    exec.submit(req).unwrap();
    let mut rxs = vec![rx];
    let mut outs = vec![new_outcome()];
    step_until_decoding(&mut exec, &mut rxs, &mut outs);
    let quiesces = backend.stats().quiesce_calls;
    backend.inject_fault(MockFault::DecodeCollect, 1);
    let (req, mut rx_long, _) = request(2, &long, vec![], greedy(6));
    exec.submit(req).unwrap();
    let mut saw_err = false;
    for _ in 0..200 {
        if !exec.has_work() {
            break;
        }
        saw_err |= exec.step().is_err();
        exec.audit_invariants().unwrap();
    }
    assert!(saw_err, "decode fault must surface as a step error");
    assert!(backend.stats().quiesce_calls > quiesces);
    assert!(!backend.has_active_prefill_lane());
    drain(&mut rxs[0], &mut outs[0]);
    assert!(
        outs[0].error.is_some(),
        "decoder must be failed by the decode fault"
    );
    // Tokens emitted before the fault are a prefix of the cold run (no ghost tokens).
    for (i, (a, b)) in outs[0].tokens.iter().zip(&cold_dec.tokens).enumerate() {
        assert_eq!(a.token_id, b.token_id, "pre-fault decoder token {i}");
    }
    assert_parity(
        &collect(&mut rx_long),
        &cold_long,
        "prefill after decode fault",
    );

    // Prefill Stage 1 fault on the 3rd micro-chunk: the prefill fails, the decoder carries on.
    let (mut exec, backend) = exec_with(interleave_cfg(), backend_cfg(0));
    let (req, rx, _) = request(1, &dec_prompt, vec![], greedy(120));
    exec.submit(req).unwrap();
    let mut rxs = vec![rx];
    let mut outs = vec![new_outcome()];
    step_until_decoding(&mut exec, &mut rxs, &mut outs);
    backend.inject_fault(MockFault::PrefillStage1, 2);
    let (req, mut rx_long, _) = request(2, &long, vec![], greedy(6));
    exec.submit(req).unwrap();
    let mut saw_err = false;
    for _ in 0..400 {
        if !exec.has_work() {
            break;
        }
        saw_err |= exec.step().is_err();
        exec.audit_invariants().unwrap();
    }
    assert!(saw_err, "prefill fault must surface as a step error");
    assert!(!backend.has_active_prefill_lane(), "lane must be aborted");
    let long_out = collect(&mut rx_long);
    assert!(long_out.error.is_some() && long_out.tokens.is_empty());
    drain(&mut rxs[0], &mut outs[0]);
    assert_parity(&outs[0], &cold_dec, "decoder after prefill fault");

    // A Stage 0 fault while priming, then the engine keeps serving the same prompt cleanly.
    backend.inject_fault(MockFault::PrefillStage0, 0);
    let (req, mut rx_a, _) = request(3, &dec_prompt, vec![], greedy(120));
    exec.submit(req).unwrap();
    let mut a_out = new_outcome();
    while a_out.tokens.is_empty() {
        exec.step().unwrap();
        drain(&mut rx_a, &mut a_out);
    }
    let (req, mut rx_b, _) = request(4, &long, vec![], greedy(6));
    exec.submit(req).unwrap();
    for _ in 0..400 {
        if !exec.has_work() {
            break;
        }
        let _ = exec.step();
    }
    assert!(
        collect(&mut rx_b).error.is_some(),
        "primed Stage 0 fault fails the prefill"
    );
    let (req, mut rx_c, _) = request(5, &long, vec![], greedy(6));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    assert_parity(&collect(&mut rx_c), &cold_long, "retry after Stage 0 fault");
    drain(&mut rx_a, &mut a_out);
    assert_parity(&a_out, &cold_dec, "decoder across Stage 0 fault");
}

#[test]
fn interleave_disabled_keeps_decode_budget_path() {
    let mut cfg = interleave_cfg();
    cfg.scheduler.pp2_interleave_enabled = false;
    let (mut exec, backend) = exec_with(cfg, backend_cfg(0));
    let (req, rx, _) = request(1, &short_prompt(30, 9), vec![], greedy(200));
    exec.submit(req).unwrap();
    let mut rxs = vec![rx];
    let mut outs = vec![new_outcome()];
    step_until_decoding(&mut exec, &mut rxs, &mut outs);
    let (req, mut rx_long, _) = request(2, &long_prompt(1500, 9), vec![], greedy(4));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    let st = exec.status();
    assert_eq!(st.interleaved_prefill_chunks, 0);
    assert_eq!(st.interleaved_decode_steps, 0);
    assert!(backend.prefill_chunk_log().iter().all(|c| !c.interleaved));
    assert!(collect(&mut rx_long).error.is_none());
}

// ---------------------------------------------------------------------------------------------
// Zero-VRAM idle-slot GDN parking
// ---------------------------------------------------------------------------------------------

fn parking_cfg(max_slots: u16) -> RuntimeConfig {
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.pipeline.max_active_slots = max_slots;
    cfg.cache.l1_blocks_override = Some(512);
    cfg
}

/// Run one request to completion on `exec`, returning its outcome.
fn run_turn(
    exec: &mut StageExecutor<MockStageBackend>,
    id: u64,
    prompt: &[TokenId],
    max_tokens: usize,
) -> Outcome {
    let (req, mut rx, _) = request(id, prompt, vec![], greedy(max_tokens));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    let out = collect(&mut rx);
    assert!(out.error.is_none(), "turn {id} failed: {:?}", out.error);
    out
}

fn follow_up(prompt: &[TokenId], out: &Outcome, extra: usize, salt: usize) -> Vec<TokenId> {
    let mut next = prompt.to_vec();
    next.extend(out.tokens.iter().map(|t| t.token_id));
    next.extend(short_prompt(extra, salt));
    next
}

#[test]
fn parked_slot_exact_hit_skips_gdn_upload_and_matches_cold() {
    let p1 = long_prompt(300, 11);
    let (mut exec, backend) = exec_with(parking_cfg(2), backend_cfg(3));
    let t1 = run_turn(&mut exec, 1, &p1, 24);
    assert_eq!(
        exec.hicache().parked_slots().len(),
        1,
        "finished tip slot must be parked"
    );

    let p2 = follow_up(&p1, &t1, 20, 1);
    let h2d_before = backend.stats().gdn_h2d_bytes;
    let t2 = run_turn(&mut exec, 2, &p2, 16);
    let cache = exec.status().cache;
    assert_eq!(cache.gdn_l1_parked_hits, 1);
    assert_eq!(t2.tier, CacheTier::L1Parked);
    assert_eq!(t2.cached_prefix_tokens, p1.len() + t1.tokens.len() - 1);
    assert_eq!(
        backend.stats().gdn_h2d_bytes,
        h2d_before,
        "parked hit must not upload GDN"
    );
    assert_parity(&t2, &cold(&p2, greedy(16), 3), "parked follow-up");
}

#[test]
fn parked_slot_is_evicted_on_slot_reuse() {
    let p1 = long_prompt(280, 12);
    let (mut exec, _) = exec_with(parking_cfg(1), backend_cfg(0));
    let t1 = run_turn(&mut exec, 1, &p1, 20);
    assert_eq!(exec.hicache().parked_slots().len(), 1);
    // The only slot goes to an unrelated cold request: the parked entry must be dropped first.
    run_turn(&mut exec, 2, &short_prompt(50, 4), 8);
    let invalidated = exec.status().cache.gdn_l1_parked_invalidations;
    assert!(invalidated >= 1);

    let p2 = follow_up(&p1, &t1, 12, 2);
    let t2 = run_turn(&mut exec, 3, &p2, 12);
    assert_eq!(exec.status().cache.gdn_l1_parked_hits, 0);
    assert_ne!(t2.tier, CacheTier::L1Parked);
    assert_parity(&t2, &cold(&p2, greedy(12), 0), "follow-up after slot reuse");
}

#[test]
fn parked_slot_never_serves_a_divergent_fork() {
    let p1 = long_prompt(320, 13);
    let (mut exec, _) = exec_with(parking_cfg(2), backend_cfg(0));
    let t1 = run_turn(&mut exec, 1, &p1, 24);
    assert_eq!(exec.hicache().parked_slots().len(), 1);

    // Shares the prompt and half of the generation, then diverges before the tip.
    let mut fork = p1.clone();
    fork.extend(t1.tokens[..12].iter().map(|t| t.token_id));
    fork.push(TokenId::new((t1.tokens[12].token_id.as_u32() + 1) % 120));
    fork.extend(short_prompt(16, 5));
    let t2 = run_turn(&mut exec, 2, &fork, 10);
    assert_eq!(exec.status().cache.gdn_l1_parked_hits, 0);
    assert_ne!(t2.tier, CacheTier::L1Parked);
    assert_parity(&t2, &cold(&fork, greedy(10), 0), "divergent fork");
}

#[test]
fn parked_slots_are_dropped_after_a_backend_quiesce() {
    let p1 = long_prompt(300, 14);
    let (mut exec, backend) = exec_with(parking_cfg(2), backend_cfg(0));
    let t1 = run_turn(&mut exec, 1, &p1, 20);
    assert_eq!(exec.hicache().parked_slots().len(), 1);
    // Error recovery quiesces both GPUs; no parked state may be trusted afterwards.
    backend.quiesce().unwrap();
    let p2 = follow_up(&p1, &t1, 10, 3);
    let t2 = run_turn(&mut exec, 2, &p2, 10);
    assert_eq!(exec.status().cache.gdn_l1_parked_hits, 0);
    assert_ne!(t2.tier, CacheTier::L1Parked);
    assert_parity(&t2, &cold(&p2, greedy(10), 0), "follow-up after quiesce");
}

#[test]
fn parking_disabled_never_parks() {
    let mut cfg = parking_cfg(2);
    cfg.cache.park_idle_slots = false;
    let p1 = long_prompt(300, 15);
    let (mut exec, _) = exec_with(cfg, backend_cfg(0));
    let t1 = run_turn(&mut exec, 1, &p1, 20);
    assert!(exec.hicache().parked_slots().is_empty());
    let p2 = follow_up(&p1, &t1, 10, 6);
    let t2 = run_turn(&mut exec, 2, &p2, 10);
    assert_ne!(t2.tier, CacheTier::L1Parked);
}

#[test]
fn multi_turn_agent_loop_reuses_parked_slot_every_turn() {
    let mismatch = 3;
    let (mut exec, backend) = exec_with(parking_cfg(4), backend_cfg(mismatch));
    let mut prompt = long_prompt(400, 16);
    let mut out = run_turn(&mut exec, 1, &prompt, 30);
    let h2d_after_first = backend.stats().gdn_h2d_bytes;
    for turn in 2..=5u64 {
        // Tool result appended to the full transcript, as an agent harness does.
        prompt = follow_up(&prompt, &out, 40, turn as usize);
        out = run_turn(&mut exec, turn, &prompt, 30);
        assert_eq!(
            out.tier,
            CacheTier::L1Parked,
            "turn {turn} must re-admit the parked slot"
        );
        assert_parity(&out, &cold(&prompt, greedy(30), mismatch), "agent turn");
    }
    let cache = exec.status().cache;
    assert_eq!(cache.gdn_l1_parked_hits, 4);
    assert_eq!(
        backend.stats().gdn_h2d_bytes,
        h2d_after_first,
        "zero GDN H2D across parked turns"
    );
}

// ---------------------------------------------------------------------------------------------
// MessageBoundary D2D parking (a chat turn that rewinds past `<think>`)
// ---------------------------------------------------------------------------------------------

/// Turn 1 of a chat: system + user messages end at `boundaries`, then the assistant header and
/// `<think>` open the generation. Returns `(prompt, boundaries)` (page-aligned boundaries).
fn chat_turn_one(len: usize, salt: usize) -> (Vec<TokenId>, Vec<usize>) {
    let prompt = long_prompt(len, salt);
    (prompt, vec![(len / 3) & !3, (len - 24) & !3])
}

/// Turn 2 re-renders the prior assistant message WITHOUT its `<think>` block, so it shares turn 1
/// only up to turn 1's last message boundary, then diverges.
fn chat_turn_two(
    p1: &[TokenId],
    b1: &[usize],
    extra: usize,
    salt: usize,
) -> (Vec<TokenId>, Vec<usize>) {
    let cut = *b1.last().unwrap();
    let mut p2 = p1[..cut].to_vec();
    let mut tail = short_prompt(extra, salt);
    if tail[0] == p1[cut] {
        tail[0] = TokenId::new((tail[0].as_u32() + 1) % 120);
    }
    p2.extend(tail);
    let mut b2 = b1.to_vec();
    // Page-aligned, as the checkpoint policy aligns mid-prefill boundaries down to 4 tokens.
    b2.push((cut + extra / 2) & !3);
    (p2, b2)
}

fn run_chat_turn(
    exec: &mut StageExecutor<MockStageBackend>,
    id: u64,
    prompt: &[TokenId],
    boundaries: Vec<usize>,
    max_tokens: usize,
) -> Outcome {
    let (req, mut rx, _) = request(id, prompt, boundaries, greedy(max_tokens));
    exec.submit(req).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    let out = collect(&mut rx);
    assert!(out.error.is_none(), "turn {id} failed: {:?}", out.error);
    out
}

#[test]
fn message_boundary_park_serves_a_think_rewind_turn_from_l1() {
    let mismatch = 3;
    let (p1, b1) = chat_turn_one(320, 21);
    let (mut exec, backend) = exec_with(parking_cfg(4), backend_cfg(mismatch));
    run_chat_turn(&mut exec, 1, &p1, b1.clone(), 24);
    let cache = exec.status().cache;
    assert_eq!(cache.gdn_l1_parked_message_boundaries, 1);
    assert_eq!(backend.stats().checkpoint_parks, 1);
    assert!(backend.stats().checkpoint_park_d2d_bytes > 0);
    assert_eq!(
        exec.hicache().parked_slots().len(),
        2,
        "generation tip + last message boundary"
    );

    let (p2, b2) = chat_turn_two(&p1, &b1, 60, 3);
    let h2d_before = backend.stats().gdn_h2d_bytes;
    let t2 = run_chat_turn(&mut exec, 2, &p2, b2, 16);
    let cache = exec.status().cache;
    assert_eq!(t2.tier, CacheTier::L1Parked);
    assert_eq!(t2.cached_prefix_tokens, *b1.last().unwrap());
    assert_eq!(cache.gdn_l1_parked_hits, 1);
    assert_eq!(cache.gdn_l1_parked_hits_message_boundary, 1);
    assert_eq!(
        backend.stats().gdn_h2d_bytes,
        h2d_before,
        "boundary hit must not upload GDN"
    );
    assert_parity(&t2, &cold(&p2, greedy(16), mismatch), "think-rewind turn");
}

#[test]
fn message_boundary_parks_every_turn_of_a_think_rewinding_chat() {
    let mismatch = 3;
    let (mut exec, backend) = exec_with(parking_cfg(4), backend_cfg(mismatch));
    let (mut prompt, mut bounds) = chat_turn_one(360, 22);
    run_chat_turn(&mut exec, 1, &prompt, bounds.clone(), 20);
    let h2d_after_first = backend.stats().gdn_h2d_bytes;
    for turn in 2..=4u64 {
        let (p, b) = chat_turn_two(&prompt, &bounds, 50, turn as usize);
        let out = run_chat_turn(&mut exec, turn, &p, b.clone(), 20);
        assert_eq!(out.tier, CacheTier::L1Parked, "turn {turn}");
        assert_eq!(out.cached_prefix_tokens, *bounds.last().unwrap());
        assert_parity(&out, &cold(&p, greedy(20), mismatch), "chat turn");
        (prompt, bounds) = (p, b);
    }
    let cache = exec.status().cache;
    assert_eq!(cache.gdn_l1_parked_hits_message_boundary, 3);
    assert_eq!(cache.gdn_l1_parked_message_boundaries, 4);
    assert_eq!(
        backend.stats().gdn_h2d_bytes,
        h2d_after_first,
        "zero GDN H2D across boundary hits"
    );
}

#[test]
fn message_boundary_park_happens_inside_the_interleave_lane() {
    let mismatch = 3;
    let dec_prompt = short_prompt(40, 7);
    let (p1, b1) = chat_turn_one(2000, 23);
    let cold_dec = cold(&dec_prompt, greedy(90), mismatch);

    let (mut exec, backend) = exec_with(interleave_cfg(), backend_cfg(mismatch));
    let (req, rx, _) = request(1, &dec_prompt, vec![], greedy(90));
    exec.submit(req).unwrap();
    let mut rxs = vec![rx];
    let mut outs = vec![new_outcome()];
    step_until_decoding(&mut exec, &mut rxs, &mut outs);

    let (req, mut rx_long, _) = request(2, &p1, b1.clone(), greedy(4));
    exec.submit(req).unwrap();
    let mut long_out = new_outcome();
    while long_out.tokens.is_empty() {
        exec.step().unwrap();
        drain(&mut rx_long, &mut long_out);
        exec.audit_invariants().unwrap();
    }
    assert!(
        backend.prefill_chunk_log().iter().any(|c| c.interleaved),
        "the long prompt must take the interleave lane"
    );
    assert_eq!(backend.stats().checkpoint_parks, 1);
    exec.run_until_idle(5000).unwrap();
    drain(&mut rxs[0], &mut outs[0]);
    drain(&mut rx_long, &mut long_out);
    assert_parity(&outs[0], &cold_dec, "decoder beside the parking lane");
    assert_parity(&long_out, &cold(&p1, greedy(4), mismatch), "parking prompt");

    let (p2, b2) = chat_turn_two(&p1, &b1, 80, 9);
    let h2d_before = backend.stats().gdn_h2d_bytes;
    let t2 = run_chat_turn(&mut exec, 3, &p2, b2, 12);
    assert_eq!(t2.tier, CacheTier::L1Parked);
    assert_eq!(t2.cached_prefix_tokens, *b1.last().unwrap());
    assert_eq!(exec.status().cache.gdn_l1_parked_hits_message_boundary, 1);
    assert_eq!(backend.stats().gdn_h2d_bytes, h2d_before);
    assert_parity(&t2, &cold(&p2, greedy(12), mismatch), "rewind after lane park");
}

#[test]
fn message_boundary_park_yields_its_slot_and_never_serves_stale_state() {
    let (p1, b1) = chat_turn_one(300, 24);
    // Two slots: turn 1 runs in one, its boundary parks into the other.
    let (mut exec, backend) = exec_with(parking_cfg(2), backend_cfg(0));
    let t1 = run_chat_turn(&mut exec, 1, &p1, b1.clone(), 16);
    assert_eq!(backend.stats().checkpoint_parks, 1);
    assert_eq!(exec.hicache().parked_slots().len(), 2);
    // Two unrelated cold requests at once take both slots: both parked entries must be dropped.
    let (ra, mut rxa, _) = request(2, &short_prompt(60, 8), vec![], greedy(6));
    let (rb, mut rxb, _) = request(3, &short_prompt(70, 9), vec![], greedy(6));
    exec.submit(ra).unwrap();
    exec.submit(rb).unwrap();
    exec.run_until_idle(5000).unwrap();
    exec.audit_invariants().unwrap();
    assert!(collect(&mut rxa).error.is_none());
    assert!(collect(&mut rxb).error.is_none());
    assert!(exec.status().cache.gdn_l1_parked_invalidations >= 2);

    let (p2, b2) = chat_turn_two(&p1, &b1, 40, 4);
    let t2 = run_chat_turn(&mut exec, 4, &p2, b2, 10);
    assert_ne!(t2.tier, CacheTier::L1Parked);
    assert_eq!(exec.status().cache.gdn_l1_parked_hits_message_boundary, 0);
    assert_parity(&t2, &cold(&p2, greedy(10), 0), "rewind after slot reuse");
    let _ = t1;
}

#[test]
fn message_boundary_parks_are_dropped_after_a_backend_quiesce() {
    let (p1, b1) = chat_turn_one(300, 25);
    let (mut exec, backend) = exec_with(parking_cfg(3), backend_cfg(0));
    run_chat_turn(&mut exec, 1, &p1, b1.clone(), 16);
    assert_eq!(exec.status().cache.gdn_l1_parked_message_boundaries, 1);
    backend.quiesce().unwrap();
    let (p2, b2) = chat_turn_two(&p1, &b1, 30, 5);
    let t2 = run_chat_turn(&mut exec, 2, &p2, b2, 10);
    assert_ne!(t2.tier, CacheTier::L1Parked);
    assert_eq!(exec.status().cache.gdn_l1_parked_hits, 0);
    assert_parity(&t2, &cold(&p2, greedy(10), 0), "rewind after quiesce");
}

#[test]
fn message_boundary_parking_needs_a_free_slot() {
    // A single slot: the prompt's own slot is the only one, so nothing can be parked D2D.
    let (p1, b1) = chat_turn_one(300, 26);
    let (mut exec, backend) = exec_with(parking_cfg(1), backend_cfg(0));
    run_chat_turn(&mut exec, 1, &p1, b1.clone(), 12);
    assert_eq!(backend.stats().checkpoint_parks, 0);
    assert_eq!(exec.status().cache.gdn_l1_parked_message_boundaries, 0);
    let (p2, b2) = chat_turn_two(&p1, &b1, 30, 6);
    let t2 = run_chat_turn(&mut exec, 2, &p2, b2, 10);
    assert_ne!(t2.tier, CacheTier::L1Parked);
    assert_parity(&t2, &cold(&p2, greedy(10), 0), "rewind with no spare slot");
}

/// A one-off request prompt whose first token differs from every other one-off of `k < 120`, so
/// one-offs never share a radix prefix (each leaves its own `RequestEnd` snapshot in L2).
fn one_off_prompt(len: usize, k: usize) -> Vec<TokenId> {
    (0..len)
        .map(|i| TokenId::new(((i * 13 + k * 37 + 11) % 120) as u32))
        .collect()
}

#[test]
fn message_boundary_checkpoints_survive_an_l2_gdn_pool_full_of_request_end_snapshots() {
    // Two think-rewinding chat agents share the cache with bursts of one-off requests, each of
    // which leaves a `RequestEnd` snapshot. The pool holds 12 GDN snapshots, so every burst fills
    // it. `MessageBoundary` and `RequestEnd` share one LRU tier and parked checkpoints go last,
    // so each agent's parked boundary must outlive the one-offs and serve its next turn from L1.
    let mismatch = 3;
    let mut cfg = parking_cfg(6);
    cfg.cache.l2_gdn_slots_override = Some(12);
    let (mut exec, backend) = exec_with(cfg, backend_cfg(mismatch));
    let mut agents = [chat_turn_one(320, 40), chat_turn_one(336, 41)];
    let mut id = 1u64;
    for (prompt, bounds) in &agents {
        run_chat_turn(&mut exec, id, prompt, bounds.clone(), 12);
        id += 1;
    }
    let rounds = 6usize;
    let mut one_off = 0usize;
    let mut parked_turns = 0usize;
    let mut follow_ups = 0usize;
    for round in 0..rounds {
        // A burst of one-off requests fills the L2 GDN pool with RequestEnd snapshots.
        for _ in 0..8 {
            let p = one_off_prompt(40 + one_off % 5 * 4, one_off);
            run_chat_turn(&mut exec, id, &p, vec![], 2);
            id += 1;
            one_off += 1;
        }
        assert!(exec.status().cache.l2_evictions_to_l3 > 0 || round == 0);
        for (a, (prompt, bounds)) in agents.iter_mut().enumerate() {
            let (p, b) = chat_turn_two(prompt, bounds, 48, 100 + round * 2 + a);
            let out = run_chat_turn(&mut exec, id, &p, b.clone(), 12);
            id += 1;
            follow_ups += 1;
            if out.tier == CacheTier::L1Parked {
                parked_turns += 1;
                assert_eq!(out.cached_prefix_tokens, *bounds.last().unwrap());
            }
            if round == rounds - 1 {
                assert_parity(&out, &cold(&p, greedy(12), mismatch), "agent turn after L2 churn");
            }
            (*prompt, *bounds) = (p, b);
        }
    }
    let cache = exec.status().cache;
    assert!(
        cache.l2_evictions_to_l3 >= 2 * one_off as u64 / 3,
        "the one-off bursts must actually overflow L2 GDN (evictions {})",
        cache.l2_evictions_to_l3
    );
    let rate = parked_turns as f64 / follow_ups as f64;
    assert!(
        rate >= 0.8,
        "parked boundary hit rate {rate:.2} ({parked_turns}/{follow_ups}) with L2 GDN full"
    );
    assert!(cache.gdn_l1_parked_hits_message_boundary as usize >= parked_turns);
    assert!(cache.gdn_l1_parked_hits as usize >= parked_turns);
    assert!(backend.stats().checkpoint_parks as usize >= follow_ups);
}
