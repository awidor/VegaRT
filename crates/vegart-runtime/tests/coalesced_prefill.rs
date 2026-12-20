//! Mock-GPU tests for M16 Lever 3B coalesced multi-prompt burst prefill: admission classes
//! (`<= 63`-token shared sweeps vs `64..=512`-token dense batches up to 1,024 tokens, longer
//! prompts and image prompts solo, nothing while a decoder runs), per-member bitwise parity with
//! isolated cold runs (token ids and FP64 logprobs, including follow-up turns resumed from the
//! checkpoints a coalesced batch captured), and recovery from a failed coalesced batch.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::mpsc;
use vegart_core::sampling::SamplingParams;
use vegart_core::{
    ImageHash, ImageSpanEmbed, ImageSpanKey, ImageSpanMeta, ReqId, RuntimeConfig, SeqId, TokenId,
};
use vegart_hip::{
    CoalescedPrefillLimits, MockBackendConfig, MockFault, MockStageBackend, StageBackend,
};
use vegart_runtime::{GeneratedTokenEvent, InferenceRequest, SequenceEvent, StageExecutor};

const LIMITS: CoalescedPrefillLimits = CoalescedPrefillLimits {
    min_member_tokens: 64,
    max_member_tokens: 512,
    max_batch_tokens: 1024,
};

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

fn collect(rx: &mut mpsc::UnboundedReceiver<SequenceEvent>) -> Outcome {
    let mut out = Outcome::default();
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

struct Req {
    prompt: Vec<TokenId>,
    boundaries: Vec<usize>,
    image: Option<(usize, u32, u32)>,
    sampling: SamplingParams,
}

fn text(prompt: Vec<TokenId>, boundaries: Vec<usize>, max_tokens: usize) -> Req {
    Req {
        prompt,
        boundaries,
        image: None,
        sampling: greedy(max_tokens),
    }
}

fn request(id: u64, r: &Req) -> (InferenceRequest, mpsc::UnboundedReceiver<SequenceEvent>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let (image_spans, image_embeds) = match r.image {
        Some((token_offset, nx, ny)) => {
            let hash = ImageHash([id as u8 ^ 0x5a; 32]);
            let meta = ImageSpanMeta {
                token_offset,
                nx,
                ny,
            };
            let out_dim = 8u32;
            let embeddings: Vec<f32> = (0..meta.token_len() * out_dim as usize)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                .collect();
            (
                vec![ImageSpanKey {
                    token_offset,
                    token_len: meta.token_len(),
                    hash,
                }],
                vec![ImageSpanEmbed {
                    meta,
                    out_dim,
                    hash,
                    embeddings: Arc::new(embeddings),
                }],
            )
        }
        None => (vec![], vec![]),
    };
    let req = InferenceRequest {
        req_id: ReqId(id),
        prompt_tokens: r.prompt.clone(),
        has_images: !image_spans.is_empty(),
        image_spans,
        image_embeds,
        message_boundaries: r.boundaries.clone(),
        sampling: r.sampling.clone(),
        eos_token_ids: vec![],
        grammar: None,
        starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx,
    };
    (req, rx)
}

fn backend_cfg() -> MockBackendConfig {
    MockBackendConfig {
        vocab_size: 128,
        max_slots: 8,
        l1_block_capacity: 512,
        draft_mismatch_period: 3,
        probes: vec![],
    }
}

/// Production-like profile: shared-sweep cap 63 and the M16 limits reported by the backend.
fn burst_cfg() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.cache.l1_blocks_override = Some(512);
    cfg.cache.periodic_checkpoint_interval = 4096;
    cfg.scheduler.prefill_chunk_budget_idle = 2048;
    cfg.scheduler.max_batch_tokens = 2048;
    cfg.scheduler.max_coalesced_prompts = 8;
    cfg
}

fn exec_with(
    cfg: RuntimeConfig,
    limits: Option<CoalescedPrefillLimits>,
) -> (StageExecutor<MockStageBackend>, Arc<MockStageBackend>) {
    let backend = Arc::new(MockStageBackend::new(backend_cfg()).unwrap());
    backend.set_coalesce_policy(Some(63), limits);
    let exec = StageExecutor::new(cfg, Arc::clone(&backend)).unwrap();
    (exec, backend)
}

/// Isolated cold reference: one request, unchunked, nothing else running, nothing cached.
fn cold(r: &Req) -> Outcome {
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.speculative.enabled = false;
    let full = r.prompt.len().max(4096);
    cfg.cache.l1_blocks_override = Some(512);
    cfg.scheduler.prefill_chunk_budget_idle = full;
    cfg.scheduler.prefill_chunk_budget_decoding = full;
    cfg.scheduler.max_batch_tokens = full;
    let backend = Arc::new(MockStageBackend::new(backend_cfg()).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();
    let (req, mut rx) = request(1, r);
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
    assert!(got.finished, "{what}: not finished");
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

fn prompt(len: usize, salt: usize) -> Vec<TokenId> {
    (0..len)
        .map(|i| TokenId::new(((i * 23 + salt * 31 + salt * salt + 7) % 120) as u32))
        .collect()
}

/// Submit every request at once, run to idle, and return the outcomes in request order.
fn run_burst(
    exec: &mut StageExecutor<MockStageBackend>,
    reqs: &[Req],
    first_id: u64,
) -> Vec<Outcome> {
    let mut rxs = Vec::new();
    for (i, r) in reqs.iter().enumerate() {
        let (req, rx) = request(first_id + i as u64, r);
        exec.submit(req).unwrap();
        rxs.push(rx);
    }
    exec.run_until_idle(20_000).unwrap();
    exec.audit_invariants().unwrap();
    rxs.iter_mut().map(collect).collect()
}

/// Multi-slice prefill batches holding at least 64 tokens (M16 dense batches).
fn dense_batches(log: &[Vec<(SeqId, usize)>]) -> Vec<Vec<usize>> {
    log.iter()
        .filter(|b| b.len() > 1 && b.iter().map(|s| s.1).sum::<usize>() >= 64)
        .map(|b| b.iter().map(|s| s.1).collect())
        .collect()
}

/// Every multi-slice batch is either a `<= 63`-token shared sweep of short prompts or a dense
/// batch of `64..=512`-token members of at most 1,024 tokens.
fn assert_admission_classes(log: &[Vec<(SeqId, usize)>]) {
    for b in log.iter().filter(|b| b.len() > 1) {
        let total: usize = b.iter().map(|s| s.1).sum();
        let dense = b.iter().all(|s| (64..=512).contains(&s.1));
        assert!(
            total <= 63 || (dense && total <= 1024),
            "batch mixes admission classes or exceeds its cap: {b:?}"
        );
    }
}

#[test]
fn dense_burst_coalesces_with_per_member_parity_and_reusable_checkpoints() {
    // Eight 121..128-token prompts (996 tokens; some with message boundaries) arrive together.
    let reqs: Vec<Req> = (0..8)
        .map(|i| {
            let len = 128 - i;
            let boundaries = if i % 2 == 0 { vec![len - 6] } else { vec![] };
            text(prompt(len, i), boundaries, 6)
        })
        .collect();
    let (mut exec, backend) = exec_with(burst_cfg(), Some(LIMITS));
    let outs = run_burst(&mut exec, &reqs, 1);
    for (i, (o, r)) in outs.iter().zip(&reqs).enumerate() {
        assert_parity(o, &cold(r), &format!("burst member {i}"));
    }
    let log = backend.prefill_batch_log();
    assert_admission_classes(&log);
    let dense = dense_batches(&log);
    assert!(!dense.is_empty(), "the burst must coalesce: {log:?}");
    let coalesced: usize = dense.iter().map(Vec::len).sum();
    assert_eq!(coalesced, 8, "every member joins a dense batch: {dense:?}");
    let stats = backend.stats();
    assert!(stats.coalesced_multi_prompt_sweeps >= dense.len() as u64);
    assert_eq!(
        stats.coalesced_multi_prompt_tokens,
        dense.iter().flatten().map(|&n| n as u64).sum::<u64>()
    );

    // Follow-up turns resume from the checkpoints the coalesced batches captured.
    let follow: Vec<Req> = reqs
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 0)
        .map(|(i, r)| {
            let mut p = r.prompt[..r.boundaries[0]].to_vec();
            p.extend(prompt(40, 100 + i));
            text(p, vec![], 5)
        })
        .collect();
    let hits = |e: &StageExecutor<MockStageBackend>| {
        let c = e.status().cache;
        c.l1_hits + c.l2_hits + c.l3_hits
    };
    let hits_before = hits(&exec);
    let outs = run_burst(&mut exec, &follow, 100);
    for (i, (o, r)) in outs.iter().zip(&follow).enumerate() {
        assert_parity(o, &cold(r), &format!("follow-up {i}"));
    }
    assert!(hits(&exec) > hits_before, "follow-ups must hit the cache");
}

#[test]
fn shared_prefix_members_coalesce_without_cross_slot_leakage() {
    // Same 96-token system prompt (message boundary at 96), different tails.
    let system = prompt(96, 7);
    let reqs: Vec<Req> = (0..4)
        .map(|i| {
            let mut p = system.clone();
            p.extend(prompt(40 + i * 17, 50 + i));
            text(p, vec![96], 6)
        })
        .collect();
    let (mut exec, backend) = exec_with(burst_cfg(), Some(LIMITS));
    let outs = run_burst(&mut exec, &reqs, 1);
    for (i, (o, r)) in outs.iter().zip(&reqs).enumerate() {
        assert_parity(o, &cold(r), &format!("shared-prefix member {i}"));
    }
    assert!(!dense_batches(&backend.prefill_batch_log()).is_empty());
}

#[test]
fn short_and_dense_prompts_never_share_a_batch() {
    // The short prompts finish at their first token, so the dense batch runs while idle.
    let mut reqs: Vec<Req> = (0..3).map(|i| text(prompt(20 + i, i), vec![], 1)).collect();
    reqs.extend((0..3).map(|i| text(prompt(70 + 30 * i, 10 + i), vec![], 4)));
    let (mut exec, backend) = exec_with(burst_cfg(), Some(LIMITS));
    let outs = run_burst(&mut exec, &reqs, 1);
    for (i, (o, r)) in outs.iter().zip(&reqs).enumerate() {
        assert_parity(o, &cold(r), &format!("mixed member {i}"));
    }
    let log = backend.prefill_batch_log();
    assert_admission_classes(&log);
    assert!(
        log.iter()
            .any(|b| b.len() > 1 && b.iter().map(|s| s.1).sum::<usize>() <= 63),
        "short prompts still share their sweep: {log:?}"
    );
    assert_eq!(dense_batches(&log).len(), 1, "one dense batch: {log:?}");
}

#[test]
fn prompts_over_512_tokens_and_image_prompts_stay_solo() {
    let mut reqs = vec![
        text(prompt(600, 1), vec![], 4),
        text(prompt(700, 2), vec![], 4),
        text(prompt(150, 3), vec![], 4),
        text(prompt(160, 4), vec![], 4),
    ];
    reqs.push(Req {
        prompt: prompt(170, 5),
        boundaries: vec![],
        image: Some((10, 4, 4)),
        sampling: greedy(4),
    });
    let (mut exec, backend) = exec_with(burst_cfg(), Some(LIMITS));
    let outs = run_burst(&mut exec, &reqs, 1);
    for (i, (o, r)) in outs.iter().zip(&reqs).enumerate() {
        assert_parity(o, &cold(r), &format!("solo-class member {i}"));
    }
    let log = backend.prefill_batch_log();
    assert_admission_classes(&log);
    let dense = dense_batches(&log);
    assert_eq!(
        dense,
        vec![vec![150, 160]],
        "only the two text prompts <= 512 coalesce: {log:?}"
    );
}

#[test]
fn dense_batches_respect_the_batch_cap() {
    // 6 x 300 tokens: at most three members (900 tokens) per batch.
    let reqs: Vec<Req> = (0..6)
        .map(|i| text(prompt(300, 20 + i), vec![], 3))
        .collect();
    let (mut exec, backend) = exec_with(burst_cfg(), Some(LIMITS));
    let outs = run_burst(&mut exec, &reqs, 1);
    for (i, (o, r)) in outs.iter().zip(&reqs).enumerate() {
        assert_parity(o, &cold(r), &format!("capped member {i}"));
    }
    let dense = dense_batches(&backend.prefill_batch_log());
    assert!(!dense.is_empty());
    for b in &dense {
        assert!(b.iter().sum::<usize>() <= 1024, "batch over cap: {b:?}");
    }
}

#[test]
fn no_dense_coalescing_while_a_decoder_runs_or_when_disabled() {
    // A decoder is active when the burst arrives: dense batching waits for idle.
    let decoder = text(prompt(30, 40), vec![], 300);
    let burst: Vec<Req> = (0..3)
        .map(|i| text(prompt(128 + i, 41 + i), vec![], 4))
        .collect();
    let (mut exec, backend) = exec_with(burst_cfg(), Some(LIMITS));
    let (req, mut rx_dec) = request(1, &decoder);
    exec.submit(req).unwrap();
    let mut dec_out = Outcome::default();
    while dec_out.tokens.is_empty() {
        exec.step().unwrap();
        drain(&mut rx_dec, &mut dec_out);
    }
    let mut rxs = Vec::new();
    for (i, r) in burst.iter().enumerate() {
        let (req, rx) = request(10 + i as u64, r);
        exec.submit(req).unwrap();
        rxs.push(rx);
    }
    let mut burst_outs: Vec<Outcome> = burst.iter().map(|_| Outcome::default()).collect();
    while !burst_outs.iter().all(|o| o.finished) {
        exec.step().unwrap();
        for (rx, o) in rxs.iter_mut().zip(burst_outs.iter_mut()) {
            drain(rx, o);
        }
    }
    drain(&mut rx_dec, &mut dec_out);
    assert!(!dec_out.finished, "decoder must outlive the burst");
    assert!(dense_batches(&backend.prefill_batch_log()).is_empty());
    exec.run_until_idle(20_000).unwrap();
    drain(&mut rx_dec, &mut dec_out);
    assert_parity(&dec_out, &cold(&decoder), "decoder");
    for (i, (o, r)) in burst_outs.iter().zip(&burst).enumerate() {
        assert_parity(o, &cold(r), &format!("burst-under-decode {i}"));
    }

    // `scheduler.coalesce_prefill_enabled = false` turns dense batching off.
    let mut cfg = burst_cfg();
    cfg.scheduler.coalesce_prefill_enabled = false;
    let (mut exec, backend) = exec_with(cfg, Some(LIMITS));
    let outs = run_burst(&mut exec, &burst, 1);
    for (i, (o, r)) in outs.iter().zip(&burst).enumerate() {
        assert_parity(o, &cold(r), &format!("disabled member {i}"));
    }
    assert!(dense_batches(&backend.prefill_batch_log()).is_empty());
}

#[test]
fn failed_coalesced_batch_fails_its_members_and_the_engine_recovers() {
    let burst: Vec<Req> = (0..3)
        .map(|i| text(prompt(128 + 5 * i, 60 + i), vec![], 4))
        .collect();
    let (mut exec, backend) = exec_with(burst_cfg(), Some(LIMITS));
    backend.inject_fault(MockFault::CoalescedPrefill, 0);
    let mut rxs = Vec::new();
    for (i, r) in burst.iter().enumerate() {
        let (req, rx) = request(1 + i as u64, r);
        exec.submit(req).unwrap();
        rxs.push(rx);
    }
    let mut saw_err = false;
    for _ in 0..200 {
        if !exec.has_work() {
            break;
        }
        saw_err |= exec.step().is_err();
        exec.audit_invariants().unwrap();
    }
    assert!(saw_err, "the coalesced fault must surface as a step error");
    let failed: Vec<Outcome> = rxs.iter_mut().map(collect).collect();
    assert!(
        failed
            .iter()
            .all(|o| o.error.is_some() && o.tokens.is_empty()),
        "every member of the failed batch errors without tokens"
    );
    assert_eq!(exec.status().active_sequences, 0);

    // The same burst then runs cleanly (coalesced) and matches cold.
    let outs = run_burst(&mut exec, &burst, 10);
    for (i, (o, r)) in outs.iter().zip(&burst).enumerate() {
        assert_parity(o, &cold(r), &format!("retry member {i}"));
    }
    assert!(!dense_batches(&backend.prefill_batch_log()).is_empty());
}

#[test]
fn cancelled_member_does_not_disturb_its_batch() {
    let reqs: Vec<Req> = (0..4)
        .map(|i| text(prompt(140 + i, 80 + i), vec![], 8))
        .collect();
    let (mut exec, backend) = exec_with(burst_cfg(), Some(LIMITS));
    let mut rxs = Vec::new();
    let mut cancels = Vec::new();
    for (i, r) in reqs.iter().enumerate() {
        let (req, rx) = request(1 + i as u64, r);
        cancels.push(Arc::clone(&req.cancel_flag));
        exec.submit(req).unwrap();
        rxs.push(rx);
    }
    // Cancel member 1 right after the coalesced batch ran.
    while dense_batches(&backend.prefill_batch_log()).is_empty() {
        exec.step().unwrap();
    }
    cancels[1].store(true, Ordering::Relaxed);
    exec.run_until_idle(20_000).unwrap();
    exec.audit_invariants().unwrap();
    for (i, (rx, r)) in rxs.iter_mut().zip(&reqs).enumerate() {
        if i != 1 {
            assert_parity(
                &collect(rx),
                &cold(r),
                &format!("member {i} beside a cancel"),
            );
        }
    }
}

#[test]
fn nano_cross_step_groups_keep_parity_and_still_pause_at_four() {
    let mut cfg = burst_cfg();
    cfg.configure_nemo("nemo.pack".into());
    cfg.speculative.nemo_adaptive_mtp = true;
    cfg.speculative.nemo_target_only_at = 4;
    cfg.speculative.nemo_batch_mode = 3;
    cfg.speculative.nemo_mtp_stable_group_time = true;
    cfg.speculative.nemo_cross_step_pipeline = true;
    cfg.scheduler.nemo_first_decode_immediate = true;
    cfg.scheduler.decode_steps_per_prefill_chunk = 1;
    let backend = MockStageBackend::new(backend_cfg()).unwrap().with_nano_cross_step();
    let mut exec = StageExecutor::new(cfg, Arc::new(backend)).unwrap();
    let mut streams = Vec::new();
    let mut submit = |exec: &mut StageExecutor<MockStageBackend>, count, budget| {
        for _ in 0..count {
            let id = streams.len() + 1;
            let r = text(prompt(12, 40 + id), vec![], budget);
            let (req, rx) = request(id as u64, &r);
            exec.submit(req).unwrap();
            streams.push((r, rx));
        }
    };
    submit(&mut exec, 3, 96);
    for _ in 0..12 {
        exec.step().unwrap();
    }
    let status = exec.status();
    assert!(status.backend.nemo_cross_step_groups > 0);
    // Overlapped groups have no synchronous group time to select from.
    assert_eq!(status.spec.nano_mtp_costs.policy_windows, 0);

    // A fourth decoder still pauses MTP, then the triple resumes overlapping.
    submit(&mut exec, 1, 3);
    let mut paused = false;
    for _ in 0..8 {
        exec.step().unwrap();
        paused |= exec.status().spec.nano_target_only_steps > 0;
    }
    assert!(paused);
    let resumed = exec.status().backend.nemo_cross_step_groups;
    exec.run_until_idle(512).unwrap();
    exec.audit_invariants().unwrap();
    assert!(exec.status().backend.nemo_cross_step_groups > resumed);
    for (r, mut rx) in streams {
        assert_parity(&collect(&mut rx), &cold(&r), "Nano cross-step groups");
    }
}

#[test]
fn nano_pair_requalifies_after_a_four_decoder_pause() {
    let mut cfg = burst_cfg();
    cfg.configure_nemo("nemo.pack".into());
    cfg.speculative.nemo_adaptive_mtp = true;
    cfg.speculative.nemo_target_only_at = 4;
    cfg.speculative.nemo_batch_mode = 3;
    cfg.speculative.nemo_mtp_stable_group_time = true;
    cfg.scheduler.nemo_first_decode_immediate = true;
    cfg.scheduler.decode_steps_per_prefill_chunk = 1;
    let backend = MockStageBackend::new(backend_cfg()).unwrap().with_nano_decode();
    let mut exec = StageExecutor::new(cfg, Arc::new(backend)).unwrap();
    let mut streams = Vec::new();
    let mut submit_pair = |exec: &mut StageExecutor<MockStageBackend>, budget| {
        for _ in 0..2 {
            let id = streams.len() + 1;
            let r = text(prompt(12, 30 + id), vec![], budget);
            let (req, rx) = request(id as u64, &r);
            exec.submit(req).unwrap();
            streams.push((r, rx));
        }
    };
    submit_pair(&mut exec, 128);
    for _ in 0..8 {
        exec.step().unwrap();
    }
    let stats = exec.status().spec.nano_mtp_costs;
    assert_eq!(stats.immediate_first_decodes, 1);
    assert_eq!((stats.startup_windows, stats.policy_windows), (8, 0));
    exec.step().unwrap();
    assert_eq!(exec.status().spec.nano_mtp_costs.policy_windows, 1);

    // Two short neighbours complete in exactly two target-only rounds.
    submit_pair(&mut exec, 3);
    for _ in 0..2 {
        exec.step().unwrap();
    }
    let paused = exec.status();
    assert_eq!(paused.spec.nano_target_only_steps, 2);
    assert_eq!(paused.active_sequences, 2);
    for _ in 0..8 {
        exec.step().unwrap();
    }
    let stats = exec.status().spec.nano_mtp_costs;
    assert_eq!((stats.startup_windows, stats.policy_windows), (16, 1));
    exec.step().unwrap();
    assert_eq!(exec.status().spec.nano_mtp_costs.by_width[&2].policy_windows, 2);
    exec.run_until_idle(256).unwrap();
    exec.audit_invariants().unwrap();
    for (r, mut rx) in streams {
        assert_parity(&collect(&mut rx), &cold(&r), "Nano group transition");
    }
}
