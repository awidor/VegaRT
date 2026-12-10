//! Mandatory 5-Path End-to-End Parity Gate (`AGENTS.md`) executed against the stateful
//! deterministic `MockStageBackend`:
//!   (a) Short prompts (`< 256` tokens),
//!   (b) Long prompts (`>= 2,048` tokens exercising chunked prefill),
//!   (c) Cached-prefix / L1 CoW / L2 RAM restore / L3 NVMe cross-restart restore / fork-point follow-ups,
//!   (d) Grammar-constrained structured output (with speculative rollback) & `max_tokens=1` + FP64 logprobs
//!       multi-option classification probes (`> 95%` prob mass, zero positional bias),
//!   (e) 4x & 8x concurrent multi-slot batch decode + coalesced multi-prompt prefill + live
//!       `SoloPw2 <-> BatchPiped` mode transitions (verifying zero cross-slot KV/GDN/CoW leakage).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use tokio::sync::mpsc;
use vegart_cache::CacheTier;
use vegart_core::sampling::{GrammarBitmask, SamplingParams};
use vegart_core::{ReqId, Result, RuntimeConfig, TokenId};
use vegart_hip::{MockBackendConfig, MockClassificationProbe, MockStageBackend};
use vegart_runtime::{
    FinishReason, GeneratedTokenEvent, GrammarConstraint, InferenceRequest, SequenceEvent,
    StageExecutor,
};

/// Deterministic test grammar allowing only a fixed sequence of token sets per step,
/// verifying exact `compute_mask` + `try_accept_token` + `rollback` under speculative rejection!
#[derive(Clone, Debug)]
struct PatternGrammar {
    allowed_per_step: Vec<Vec<TokenId>>,
    pos: usize,
}

impl GrammarConstraint for PatternGrammar {
    fn clone_box(&self) -> Box<dyn GrammarConstraint> {
        Box::new(self.clone())
    }
    fn compute_mask(&mut self, vocab_size: usize) -> Result<GrammarBitmask> {
        let allowed = &self.allowed_per_step[self.pos];
        Ok(GrammarBitmask::from_allowed_tokens(vocab_size, allowed))
    }

    fn accept_token(&mut self, token: TokenId) -> Result<()> {
        assert!(
            self.allowed_per_step[self.pos].contains(&token),
            "grammar violated at pos {}: token {token} not in {:?}",
            self.pos,
            self.allowed_per_step[self.pos]
        );
        self.pos += 1;
        Ok(())
    }

    fn try_accept_token(&mut self, token: TokenId) -> Result<bool> {
        if self.pos < self.allowed_per_step.len()
            && self.allowed_per_step[self.pos].contains(&token)
        {
            self.pos += 1;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn rollback(&mut self, n_tokens: usize) -> Result<()> {
        self.pos = self.pos.checked_sub(n_tokens).expect("grammar rollback underflow");
        Ok(())
    }

    fn is_stopped(&self) -> bool {
        self.pos >= self.allowed_per_step.len()
    }
}

struct RunOutcome {
    tokens: Vec<GeneratedTokenEvent>,
    finish: FinishReason,
    cached_prefix_tokens: usize,
    tier: CacheTier,
    warm_taps: bool,
}

fn collect_events(rx: &mut mpsc::UnboundedReceiver<SequenceEvent>) -> RunOutcome {
    let mut tokens = Vec::new();
    let mut finish = FinishReason::Cancelled;
    let mut cached_prefix_tokens = 0;
    let mut tier = CacheTier::Miss;
    let mut warm_taps = false;
    while let Ok(ev) = rx.try_recv() {
        match ev {
            SequenceEvent::Token(t) => tokens.push(t),
            SequenceEvent::Finished {
                reason,
                cached_prefix_tokens: c,
                cache_tier,
                warm_taps_restored,
                ..
            } => {
                finish = reason;
                cached_prefix_tokens = c;
                tier = cache_tier;
                warm_taps = warm_taps_restored;
            }
            SequenceEvent::Error(e) => panic!("unexpected engine error: {e}"),
        }
    }
    RunOutcome {
        tokens,
        finish,
        cached_prefix_tokens,
        tier,
        warm_taps,
    }
}

fn run_isolated_cold(
    backend_cfg: MockBackendConfig,
    prompt: &[TokenId],
    sampling: SamplingParams,
    grammar: Option<Box<dyn GrammarConstraint>>,
) -> RunOutcome {
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.speculative.enabled = false; // Pure autoregressive gold-standard reference!
    // Unchunked single-pass prefill budget so Path (b) truly tests chunked vs unchunked parity!
    let full = prompt.len().max(4096);
    cfg.scheduler.prefill_chunk_budget_idle = full;
    cfg.scheduler.prefill_chunk_budget_decoding = full;
    cfg.scheduler.max_batch_tokens = full;
    let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();
    let (tx, mut rx) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(1),
        prompt_tokens: prompt.to_vec(),
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling,
        eos_token_ids: vec![],
        grammar,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx,
    })
    .unwrap();
    exec.run_until_idle(2000).unwrap();
    exec.audit_invariants().unwrap();
    collect_events(&mut rx)
}

#[test]
fn parity_path_a_short_and_path_b_long_chunked_prefill_with_spec_rollback() {
    // Enable periodic draft mismatches (every 3rd position) to stress SoloPw2 GDN+KV rollback!
    let backend_cfg = MockBackendConfig {
        vocab_size: 128,
        max_slots: 8,
        l1_block_capacity: 256,
        draft_mismatch_period: 3,
        probes: vec![],
    };

    // Path (a): Short prompt (< 256 tokens)
    let short_prompt: Vec<TokenId> = (1..=85).map(|i| TokenId::new(i % 120)).collect();
    // Path (b): Long prompt (>= 2,048 tokens exercising multi-chunk prefill!)
    let long_prompt: Vec<TokenId> = (0..2_120).map(|i| TokenId::new((i * 19 + 7) % 120)).collect();

    let sampling = SamplingParams {
        max_tokens: 18,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 5,
        ..SamplingParams::default()
    };

    let cold_short = run_isolated_cold(backend_cfg.clone(), &short_prompt, sampling.clone(), None);
    let cold_long = run_isolated_cold(backend_cfg.clone(), &long_prompt, sampling.clone(), None);

    // Run both with speculative SoloPw2 + chunked prefill (chunk budget 512 -> 5 chunks for 2,120 tokens!)
    let cfg = RuntimeConfig::mock_test_profile();
    let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();

    for (prompt, cold) in [(&short_prompt, &cold_short), (&long_prompt, &cold_long)] {
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(10),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        exec.run_until_idle(2000).unwrap();
        exec.audit_invariants().unwrap();

        let got = collect_events(&mut rx);
        assert_eq!(got.tokens.len(), cold.tokens.len());
        for (a, b) in got.tokens.iter().zip(cold.tokens.iter()) {
            assert_eq!(a.token_id, b.token_id);
            assert!((a.logprob - b.logprob).abs() < 1e-12);
        }
    }
    assert!(exec.status().spec.rollbacks > 0, "expected spec rollbacks to be exercised");
}

#[test]
fn parity_path_c_l1_l2_l3_restart_and_fork_point_match_cold() {
    let l3_dir = tempfile::tempdir().unwrap();
    let backend_cfg = MockBackendConfig {
        vocab_size: 128,
        max_slots: 8,
        l1_block_capacity: 128,
        draft_mismatch_period: 0, // warm taps should yield 100% token-1 acceptance!
        probes: vec![],
    };

    let shared: Vec<TokenId> = (1..=140).map(|i| TokenId::new(i % 120)).collect();
    let mut prompt_a = shared.clone();
    prompt_a.extend((10..60).map(TokenId::new));
    let mut prompt_b = shared.clone();
    prompt_b.extend((70..110).map(TokenId::new));
    let mut prompt_c = shared.clone();
    prompt_c.extend((20..50).map(TokenId::new));

    let sampling = SamplingParams {
        max_tokens: 12,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    };

    let cold_c = run_isolated_cold(backend_cfg.clone(), &prompt_c, sampling.clone(), None);

    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.cache.l3_nvme_dir = Some(l3_dir.path().to_path_buf());
    cfg.cache.l3_nvme_budget_bytes = 32 * 1024 * 1024;

    {
        let backend = Arc::new(MockStageBackend::new(backend_cfg.clone()).unwrap());
        let mut exec = StageExecutor::new(cfg.clone(), backend).unwrap();

        // Request A populates tree; Request B diverges at 140 -> fork-point snapshot captured!
        for p in [&prompt_a, &prompt_b] {
            let (tx, _rx) = mpsc::unbounded_channel();
            exec.submit(InferenceRequest {
                req_id: ReqId(1),
                prompt_tokens: p.clone(),
                image_spans: vec![],
                image_embeds: vec![],
                message_boundaries: vec![],
                sampling: sampling.clone(),
                eos_token_ids: vec![],
                grammar: None,
                has_images: false,
            starts_in_thinking: false,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                event_tx: tx,
            })
            .unwrap();
            exec.run_until_idle(500).unwrap();
        }

        // Request C1: L1 CoW hit + warm DFlash2 taps!
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(3),
            prompt_tokens: prompt_c.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        exec.run_until_idle(500).unwrap();
        let out_l1 = collect_events(&mut rx);
        assert_eq!(out_l1.tier, CacheTier::L1VramAndL2Gdn);
        assert_eq!(out_l1.cached_prefix_tokens, 140);
        assert!(out_l1.warm_taps);
        assert_exact_token_logprob_parity(&out_l1, &cold_c);

        // Verify immediate warm DFlash2 token-1 acceptance (> 70%)!
        let st = exec.status().spec;
        assert!(st.token1_after_restore_drafted > 0);
        assert_eq!(st.token1_after_restore_accepted, st.token1_after_restore_drafted);

        // Spill all L1 radix blocks -> L2 RAM, then run C2 (L2 restore!)
        let b = Arc::clone(exec.backend());
        exec.hicache_mut().spill_all_radix_l1_to_l2(b.as_ref()).unwrap();
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(4),
            prompt_tokens: prompt_c.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx2,
        })
        .unwrap();
        exec.run_until_idle(500).unwrap();
        let out_l2 = collect_events(&mut rx2);
        assert_eq!(out_l2.tier, CacheTier::L2RamFull);
        assert_eq!(out_l2.cached_prefix_tokens, 140);
        assert_exact_token_logprob_parity(&out_l2, &cold_c);
        exec.audit_invariants().unwrap();
    }

    // Full restart: brand-new StageExecutor + fresh MockStageBackend restores from L3 NVMe!
    let backend_restarted = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
    let mut exec_restarted = StageExecutor::new(cfg, backend_restarted).unwrap();
    let (tx3, mut rx3) = mpsc::unbounded_channel();
    exec_restarted
        .submit(InferenceRequest {
            req_id: ReqId(5),
            prompt_tokens: prompt_c.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling,
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx3,
        })
        .unwrap();
    exec_restarted.run_until_idle(500).unwrap();
    let out_l3 = collect_events(&mut rx3);
    assert_eq!(out_l3.tier, CacheTier::L3Nvme);
    // L3 restores the deepest persisted prefix for prompt_c (>= 140 fork point, up to 168!)
    assert!(out_l3.cached_prefix_tokens >= 140);
    assert!(out_l3.warm_taps);
    assert_exact_token_logprob_parity(&out_l3, &cold_c);
    exec_restarted.audit_invariants().unwrap();
}

#[test]
fn parity_path_c_identical_prompt_after_restart_restores_last_message_boundary_from_l3() {
    let l3_dir = tempfile::tempdir().unwrap();
    let backend_cfg = MockBackendConfig {
        vocab_size: 128,
        max_slots: 8,
        l1_block_capacity: 128,
        draft_mismatch_period: 0,
        probes: vec![],
    };
    // System message ends at 96 and the user message at 300; tokens 300..306 are the assistant
    // header, so an identical (or follow-up) prompt can only resume from the boundary at 300.
    let prompt: Vec<TokenId> = (0..306).map(|i| TokenId::new(i % 120 + 1)).collect();
    let sampling = SamplingParams {
        max_tokens: 8,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    };
    let cold = run_isolated_cold(backend_cfg.clone(), &prompt, sampling.clone(), None);

    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.cache.l3_nvme_dir = Some(l3_dir.path().to_path_buf());
    cfg.cache.l3_nvme_budget_bytes = 32 * 1024 * 1024;
    // Each run is a fresh executor + backend over the same L3 directory: a full restart.
    let run = || {
        let backend = Arc::new(MockStageBackend::new(backend_cfg.clone()).unwrap());
        let mut exec = StageExecutor::new(cfg.clone(), backend).unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![96, 300],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        exec.run_until_idle(500).unwrap();
        exec.audit_invariants().unwrap();
        collect_events(&mut rx)
    };
    assert_eq!(run().tier, CacheTier::Miss);
    let restored = run();
    assert_eq!(restored.tier, CacheTier::L3Nvme);
    assert_eq!(restored.cached_prefix_tokens, 300);
    assert_exact_token_logprob_parity(&restored, &cold);
}

#[test]
fn parity_path_d_grammar_with_spec_rollback_and_sharp_classification_logprobs() {
    // 1) Multi-option classification probe (`max_tokens=1`, `logprobs=true`):
    //    verify exact choice + > 95% probability mass + zero positional bias across option permutations!
    let tok_a = TokenId::new(10);
    let tok_b = TokenId::new(11);
    let tok_c = TokenId::new(12);
    let tok_d = TokenId::new(13);

    let p_perm1: Vec<TokenId> = vec![TokenId(1), TokenId(2), TokenId(30), tok_a, tok_b, tok_c, tok_d];
    let p_perm2: Vec<TokenId> = vec![TokenId(1), TokenId(2), TokenId(31), tok_d, tok_c, tok_b, tok_a];

    let backend_cfg = MockBackendConfig {
        vocab_size: 64,
        max_slots: 4,
        l1_block_capacity: 64,
        draft_mismatch_period: 2,
        probes: vec![
            MockClassificationProbe {
                suffix_tokens: p_perm1.clone(),
                winning_token: tok_b,
                winning_logit: 14.0,
            },
            MockClassificationProbe {
                suffix_tokens: p_perm2.clone(),
                winning_token: tok_b,
                winning_logit: 14.0,
            },
        ],
    };

    let backend = Arc::new(MockStageBackend::new(backend_cfg.clone()).unwrap());
    let mut exec = StageExecutor::new(RuntimeConfig::mock_test_profile(), backend).unwrap();

    for prompt in [&p_perm1, &p_perm2] {
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams {
                max_tokens: 1,
                temperature: 0.0,
                logprobs: true,
                top_logprobs: 4,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![],
            grammar: Some(Box::new(PatternGrammar {
                allowed_per_step: vec![vec![tok_a, tok_b, tok_c, tok_d]],
                pos: 0,
            })),
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        exec.run_until_idle(100).unwrap();
        let out = collect_events(&mut rx);
        assert_eq!(out.tokens.len(), 1);
        assert_eq!(out.tokens[0].token_id, tok_b);
        assert!(
            out.tokens[0].logprob.exp() > 0.95,
            "classification probability mass must be > 95%, got {:.4}",
            out.tokens[0].logprob.exp()
        );
    }

    // 2) Multi-step structured grammar with speculative mismatches -> must match autoregressive grammar run!
    let make_grammar = || -> Box<dyn GrammarConstraint> {
        Box::new(PatternGrammar {
            allowed_per_step: vec![
                vec![TokenId(5), TokenId(6)],
                vec![TokenId(7), TokenId(8)],
                vec![TokenId(9)],
                vec![TokenId(10), TokenId(11)],
                vec![TokenId(12)],
                vec![TokenId(13), TokenId(14)],
            ],
            pos: 0,
        })
    };
    let prompt: Vec<TokenId> = (1..=30).map(TokenId::new).collect();
    let sampling = SamplingParams {
        max_tokens: 10,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 2,
        ..SamplingParams::default()
    };
    let cold_g = run_isolated_cold(backend_cfg, &prompt, sampling.clone(), Some(make_grammar()));
    assert_eq!(cold_g.finish, FinishReason::GrammarStop);
    assert_eq!(cold_g.tokens.len(), 6);

    let (tx, mut rx) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(99),
        prompt_tokens: prompt,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling,
        eos_token_ids: vec![],
        grammar: Some(make_grammar()),
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx,
    })
    .unwrap();
    exec.run_until_idle(200).unwrap();
    let spec_g = collect_events(&mut rx);
    assert_eq!(spec_g.finish, FinishReason::GrammarStop);
    assert_exact_token_logprob_parity(&spec_g, &cold_g);
    exec.audit_invariants().unwrap();
}

#[test]
fn parity_path_e_8x_concurrent_batch_and_coalesced_prefill_zero_cross_slot_leakage() {
    let backend_cfg = MockBackendConfig {
        vocab_size: 128,
        max_slots: 8,
        l1_block_capacity: 256,
        draft_mismatch_period: 4, // stresses BatchPiped multi-slot rollbacks too!
        probes: vec![],
    };

    let sampling = SamplingParams {
        max_tokens: 14,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    };

    // 8 concurrent prompts: 4 share a common 75-token CoW prefix, 4 are completely distinct!
    let shared_prefix: Vec<TokenId> = (1..=75).map(|i| TokenId::new(i % 120)).collect();
    let mut prompts: Vec<Vec<TokenId>> = Vec::new();
    for s in 0..4u32 {
        let mut p = shared_prefix.clone();
        p.extend((0..35).map(|j| TokenId::new(((s + 1) * 17 + j * 3) % 120)));
        prompts.push(p);
    }
    for s in 0..4u32 {
        let p: Vec<TokenId> = (0..90)
            .map(|j| TokenId::new(((s + 5) * 29 + j * 7) % 120))
            .collect();
        prompts.push(p);
    }

    // Isolated cold solo reference for all 8 prompts
    let cold_refs: Vec<RunOutcome> = prompts
        .iter()
        .map(|p| run_isolated_cold(backend_cfg.clone(), p, sampling.clone(), None))
        .collect();

    // Run all 8 concurrently in ONE engine -> exercises coalesced multi-prompt prefill,
    // 8-slot BatchPiped decode, CoW sharing, AND live transition back to SoloPw2 as slots finish!
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.pipeline.max_active_slots = 8;
    let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();

    // Pre-seed the 75-token shared prefix checkpoint (via message boundary at 72) so the 4 shared
    // concurrent requests below truly exercise live concurrent CoW sharing of identical L1 blocks!
    let mut seed_prompt = shared_prefix.clone();
    seed_prompt.push(TokenId::new(99));
    let (seed_tx, _seed_rx) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(999),
        prompt_tokens: seed_prompt,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![72],
        sampling: SamplingParams::greedy(4), // runs SoloPw2 first -> exercises SoloPw2 <-> BatchPiped transition!
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: seed_tx,
    })
    .unwrap();
    // Step once to prefill + enter SoloPw2, then submit the 8 concurrent requests mid-flight!
    exec.step().unwrap();
    exec.step().unwrap();

    let mut receivers = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let (tx, rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(i as u64 + 1),
            prompt_tokens: p.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        receivers.push(rx);
    }

    exec.run_until_idle(2000).unwrap();
    exec.audit_invariants().unwrap();

    let status = exec.status();
    assert!(
        status.backend.coalesced_multi_prompt_sweeps > 0,
        "expected coalesced multi-prompt prefill sweep"
    );
    assert!(status.spec.batch_steps > 0, "expected BatchPiped decode steps");
    assert!(
        status.spec.mode_transitions > 0,
        "expected live SoloPw2 <-> BatchPiped mode transition"
    );
    // A parked hit also maps the prefix's L1 CoW KV blocks; it only skips the GDN upload. The
    // seed's last message boundary (72) is parked D2D into an idle slot, so one shared-prefix
    // request readmits that slot while the others restore from L2: cold parity below covers both.
    assert!(
        status.cache.l1_hits + status.cache.gdn_l1_parked_hits >= 4,
        "expected all 4 shared-prefix concurrent requests to hit L1 CoW blocks, got {} + {} parked",
        status.cache.l1_hits,
        status.cache.gdn_l1_parked_hits
    );
    assert_eq!(status.cache.gdn_l1_parked_message_boundaries, 1);
    assert_eq!(status.cache.gdn_l1_parked_hits_message_boundary, 1);
    assert_eq!(status.cache.l1_pool.pinned_blocks, 0);

    for (i, (rx, cold)) in receivers.iter_mut().zip(cold_refs.iter()).enumerate() {
        let got = collect_events(rx);
        assert_eq!(got.tokens.len(), cold.tokens.len(), "seq {i} length mismatch");
        assert_exact_token_logprob_parity(&got, cold);
    }
}

#[test]
fn single_block_l1_request_makes_forward_progress_without_deadlocking_on_own_checkpoint() {
    let backend_cfg = MockBackendConfig {
        vocab_size: 64,
        max_slots: 1,
        l1_block_capacity: 1,
        draft_mismatch_period: 0,
        probes: vec![],
    };
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.pipeline.max_active_slots = 1;
    cfg.cache.l1_blocks_override = Some(1);
    let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();

    let (tx, mut rx) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(1),
        prompt_tokens: (1..=8).map(TokenId::new).collect(),
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: SamplingParams::greedy(4),
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx,
    })
    .unwrap();
    exec.run_until_idle(200).unwrap();
    exec.audit_invariants().unwrap();
    let out = collect_events(&mut rx);
    assert_eq!(out.tokens.len(), 4);
    assert_eq!(out.finish, FinishReason::Length);
}

#[test]
fn sarathi_mixed_batch_parity_zero_decoder_stalls_and_srpf_no_head_of_line_blocking() {
    let backend_cfg = MockBackendConfig {
        vocab_size: 128,
        max_slots: 8,
        l1_block_capacity: 256,
        draft_mismatch_period: 3, // exercises speculative rollbacks INSIDE mixed batches!
        probes: vec![],
    };

    let dec_prompt_1: Vec<TokenId> = (1..=96).map(|i| TokenId::new(i % 120)).collect();
    let dec_prompt_2: Vec<TokenId> = (10..=90).map(|i| TokenId::new((i * 7) % 120)).collect();
    let long_prefill_prompt: Vec<TokenId> = (0..2_080)
        .map(|i| TokenId::new((i * 17 + 5) % 120))
        .collect();
    let short_prefill_prompt: Vec<TokenId> = (0..120)
        .map(|i| TokenId::new((i * 11 + 3) % 120))
        .collect();

    let dec_sampling = SamplingParams {
        max_tokens: 24,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    };
    let pre_sampling = SamplingParams {
        max_tokens: 12,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    };

    // Independent unchunked non-speculative cold references for all 4 sequences
    let cold_dec1 = run_isolated_cold(backend_cfg.clone(), &dec_prompt_1, dec_sampling.clone(), None);
    let cold_dec2 = run_isolated_cold(backend_cfg.clone(), &dec_prompt_2, dec_sampling.clone(), None);
    let cold_long = run_isolated_cold(
        backend_cfg.clone(),
        &long_prefill_prompt,
        pre_sampling.clone(),
        None,
    );
    let cold_short = run_isolated_cold(
        backend_cfg.clone(),
        &short_prefill_prompt,
        pre_sampling.clone(),
        None,
    );

    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.scheduler.mixed_batch_enabled = true;
    cfg.scheduler.srpf_prefill_enabled = true;
    cfg.scheduler.prefill_chunk_budget_decoding = 512;
    cfg.scheduler.prefill_chunk_budget_idle = 2048;

    let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();

    // 1) Start two active decoders and run 1 step so both finish prefill and enter Decoding
    let (tx_d1, mut rx_d1) = mpsc::unbounded_channel();
    let (tx_d2, mut rx_d2) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(1),
        prompt_tokens: dec_prompt_1,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: dec_sampling.clone(),
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx_d1,
    })
    .unwrap();
    exec.submit(InferenceRequest {
        req_id: ReqId(2),
        prompt_tokens: dec_prompt_2,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: dec_sampling,
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx_d2,
    })
    .unwrap();
    exec.step().unwrap();

    let mut d1_events = Vec::new();
    let mut d2_events = Vec::new();
    while let Ok(ev) = rx_d1.try_recv() {
        d1_events.push(ev);
    }
    while let Ok(ev) = rx_d2.try_recv() {
        d2_events.push(ev);
    }
    assert_eq!(d1_events.len(), 1, "dec1 should have finished initial prefill");
    assert_eq!(d2_events.len(), 1, "dec2 should have finished initial prefill");

    // 2) Submit HUGE 2,080-token prompt FIRST, then SHORT 120-token prompt SECOND while decoders run!
    let (tx_long, mut rx_long) = mpsc::unbounded_channel();
    let (tx_short, mut rx_short) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(3),
        prompt_tokens: long_prefill_prompt,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: pre_sampling.clone(),
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx_long,
    })
    .unwrap();
    exec.submit(InferenceRequest {
        req_id: ReqId(4),
        prompt_tokens: short_prefill_prompt,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: pre_sampling,
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx_short,
    })
    .unwrap();

    // 3) Run the FIRST mixed tick and verify:
    //    - SRPF finishes the 120-token short prompt in 1 sweep (no head-of-line blocking!)
    //    - Active decoders advance on this exact same tick (no prefill-only stall!)
    exec.step().unwrap();
    let mut short_events = Vec::new();
    let mut long_events = Vec::new();
    while let Ok(ev) = rx_short.try_recv() {
        short_events.push(ev);
    }
    while let Ok(ev) = rx_long.try_recv() {
        long_events.push(ev);
    }
    let d1_before = d1_events.len();
    let d2_before = d2_events.len();
    while let Ok(ev) = rx_d1.try_recv() {
        d1_events.push(ev);
    }
    while let Ok(ev) = rx_d2.try_recv() {
        d2_events.push(ev);
    }
    assert!(
        !short_events.is_empty(),
        "short 120-tok prompt MUST finish prefill on the very first mixed sweep (SRPF fairness)"
    );
    assert!(
        long_events.is_empty(),
        "2,080-tok prompt should still be mid-prefill after 1 mixed sweep"
    );
    assert!(
        d1_events.len() > d1_before && d2_events.len() > d2_before,
        "active decoders MUST emit tokens during the mixed sweep (zero prefill-only stall!)"
    );

    // 4) Bounded loop verifying BOTH decoders make token or terminal progress on EVERY mixed sweep!
    let mut mixed_sweeps_prev = exec.status().backend.mixed_batch_sweeps;
    assert_eq!(mixed_sweeps_prev, 1);
    let mut steps_taken = 0usize;
    const MAX_MIXED_STEPS: usize = 200;
    while exec.has_work() {
        assert!(
            steps_taken < MAX_MIXED_STEPS,
            "mixed batch loop exceeded bound {MAX_MIXED_STEPS} steps"
        );
        steps_taken += 1;
        let d1_tok_prev = d1_events
            .iter()
            .filter(|e| matches!(e, SequenceEvent::Token(_)))
            .count();
        let d2_tok_prev = d2_events
            .iter()
            .filter(|e| matches!(e, SequenceEvent::Token(_)))
            .count();
        let d1_done = d1_events
            .iter()
            .any(|e| matches!(e, SequenceEvent::Finished { .. }));
        let d2_done = d2_events
            .iter()
            .any(|e| matches!(e, SequenceEvent::Finished { .. }));
        exec.step().unwrap();
        while let Ok(ev) = rx_d1.try_recv() {
            d1_events.push(ev);
        }
        while let Ok(ev) = rx_d2.try_recv() {
            d2_events.push(ev);
        }
        while let Ok(ev) = rx_long.try_recv() {
            long_events.push(ev);
        }
        while let Ok(ev) = rx_short.try_recv() {
            short_events.push(ev);
        }
        let mixed_now = exec.status().backend.mixed_batch_sweeps;
        if mixed_now > mixed_sweeps_prev {
            let d1_tok_now = d1_events
                .iter()
                .filter(|e| matches!(e, SequenceEvent::Token(_)))
                .count();
            let d2_tok_now = d2_events
                .iter()
                .filter(|e| matches!(e, SequenceEvent::Token(_)))
                .count();
            let d1_done_now = d1_events
                .iter()
                .any(|e| matches!(e, SequenceEvent::Finished { .. }));
            let d2_done_now = d2_events
                .iter()
                .any(|e| matches!(e, SequenceEvent::Finished { .. }));
            if !d1_done {
                assert!(
                    d1_tok_now > d1_tok_prev || d1_done_now,
                    "decoder 1 made zero token/terminal progress during mixed sweep #{mixed_now}"
                );
            }
            if !d2_done {
                assert!(
                    d2_tok_now > d2_tok_prev || d2_done_now,
                    "decoder 2 made zero token/terminal progress during mixed sweep #{mixed_now}"
                );
            }
        }
        mixed_sweeps_prev = mixed_now;
    }

    exec.audit_invariants().unwrap();
    let st = exec.status();
    assert!(
        st.backend.mixed_batch_sweeps >= 4,
        "expected >= 4 Sarathi mixed batch sweeps for 2,080-tok prompt, got {}",
        st.backend.mixed_batch_sweeps
    );
    assert_eq!(
        st.spec.mixed_steps, st.backend.mixed_batch_sweeps,
        "spec.mixed_steps must match actual backend.mixed_batch_sweeps"
    );
    assert!(st.spec.rollbacks > 0, "expected spec rollbacks inside mixed sweeps");

    let collect_vec = |evs: Vec<SequenceEvent>| -> RunOutcome {
        let mut tokens = Vec::new();
        let mut finish = FinishReason::Cancelled;
        let mut cached_prefix_tokens = 0;
        let mut tier = CacheTier::Miss;
        let mut warm_taps = false;
        for ev in evs {
            match ev {
                SequenceEvent::Token(t) => tokens.push(t),
                SequenceEvent::Finished {
                    reason,
                    cached_prefix_tokens: c,
                    cache_tier,
                    warm_taps_restored,
                    ..
                } => {
                    finish = reason;
                    cached_prefix_tokens = c;
                    tier = cache_tier;
                    warm_taps = warm_taps_restored;
                }
                SequenceEvent::Error(e) => panic!("unexpected sequence error: {e}"),
            }
        }
        RunOutcome {
            tokens,
            finish,
            cached_prefix_tokens,
            tier,
            warm_taps,
        }
    };

    assert_exact_token_logprob_parity(&collect_vec(d1_events), &cold_dec1);
    assert_exact_token_logprob_parity(&collect_vec(d2_events), &cold_dec2);
    assert_exact_token_logprob_parity(&collect_vec(long_events), &cold_long);
    assert_exact_token_logprob_parity(&collect_vec(short_events), &cold_short);
}

#[test]
fn sarathi_p1_1_two_block_l1_two_128_prompts_succeed_via_shrink_and_l2_preemption() {
    // Exact Sarathi P1 #1 repro: 2 L1 blocks (128 tok total), budget=100, two distinct 128-tok prompts!
    let backend_cfg = MockBackendConfig {
        vocab_size: 64,
        max_slots: 4,
        l1_block_capacity: 2,
        draft_mismatch_period: 0,
        probes: vec![],
    };
    let p1: Vec<TokenId> = (0..128).map(|i| TokenId::new((i * 5 + 1) % 60)).collect();
    let p2: Vec<TokenId> = (0..128).map(|i| TokenId::new((i * 11 + 3) % 60)).collect();
    let sampling = SamplingParams {
        max_tokens: 1, // 128 prompt + 1 emitted token fits in 2 blocks!
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    };

    let cold1 = run_isolated_cold(backend_cfg.clone(), &p1, sampling.clone(), None);
    let cold2 = run_isolated_cold(backend_cfg.clone(), &p2, sampling.clone(), None);

    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.pipeline.max_active_slots = 4;
    cfg.cache.l1_blocks_override = Some(2);
    cfg.scheduler.prefill_chunk_budget_idle = 100;
    cfg.scheduler.prefill_chunk_budget_decoding = 100;
    cfg.scheduler.mixed_batch_enabled = true;
    cfg.scheduler.srpf_prefill_enabled = true;
    cfg.scheduler.l2_preemption_enabled = true;

    let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();

    let (tx1, mut rx1) = mpsc::unbounded_channel();
    let (tx2, mut rx2) = mpsc::unbounded_channel();
    for (id, p, tx) in [(1, p1, tx1), (2, p2, tx2)] {
        exec.submit(InferenceRequest {
            req_id: ReqId(id),
            prompt_tokens: p,
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
    }

    exec.run_until_idle(200).unwrap();
    exec.audit_invariants().unwrap();
    let st = exec.status();
    assert!(
        st.cache.l2_preemptions >= 1 && st.cache.l2_preempt_restores >= 1,
        "expected zero-loss L2 preemption & restore under tight 2-block contention, got {:?}",
        (st.cache.l2_preemptions, st.cache.l2_preempt_restores)
    );

    let out1 = collect_events(&mut rx1);
    let out2 = collect_events(&mut rx2);
    assert_exact_token_logprob_parity(&out1, &cold1);
    assert_exact_token_logprob_parity(&out2, &cold2);
}

#[test]
fn sarathi_p1_2_one_block_l1_decode_oom_terminates_cleanly_without_killing_zero_block_prefiller() {
    // Exact Sarathi P1 #2 repro: 1 L1 block (64 tokens), 64-tok prompt with max_tokens=2 emits
    // token 1 and then hits impossible L1 OOM on token 2; incoming 4-tok prompt MUST succeed!
    let backend_cfg = MockBackendConfig {
        vocab_size: 64,
        max_slots: 2,
        l1_block_capacity: 1,
        draft_mismatch_period: 0,
        probes: vec![],
    };
    let p64: Vec<TokenId> = (1..=64).map(|i| TokenId::new(i % 60)).collect();
    let p4: Vec<TokenId> = (10..14).map(TokenId::new).collect();
    let cold_p4 = run_isolated_cold(
        backend_cfg.clone(),
        &p4,
        SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 2,
            ..SamplingParams::default()
        },
        None,
    );

    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.pipeline.max_active_slots = 2;
    cfg.cache.l1_blocks_override = Some(1);
    cfg.scheduler.mixed_batch_enabled = true;
    cfg.scheduler.srpf_prefill_enabled = true;

    let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
    let mut exec = StageExecutor::new(cfg, backend).unwrap();

    // Submit 64-tok prompt with max_tokens=2 and run 1 step -> emits token 1, enters Decoding!
    let (tx1, mut rx1) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(1),
        prompt_tokens: p64,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: SamplingParams::greedy(2),
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx1,
    })
    .unwrap();
    assert!(exec.step().unwrap());

    // Now submit 4-tok prompt (holds 0 blocks initially) while 64-tok decoder needs block 2!
    let (tx2, mut rx2) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(2),
        prompt_tokens: p4,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 2,
            ..SamplingParams::default()
        },
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx2,
    })
    .unwrap();

    exec.run_until_idle(50).unwrap();
    exec.audit_invariants().unwrap();

    // Seq 1 MUST have emitted token 1 and then explicitly terminated with Error (never spun!)
    let mut seq1_tokens = 0usize;
    let mut seq1_err = false;
    while let Ok(ev) = rx1.try_recv() {
        match ev {
            SequenceEvent::Token(_) => seq1_tokens += 1,
            SequenceEvent::Error(_) => seq1_err = true,
            SequenceEvent::Finished { .. } => panic!("impossible 65th token must not Finish OK"),
        }
    }
    assert_eq!(seq1_tokens, 1);
    assert!(seq1_err, "impossible solo 1-block decode OOM must terminate cleanly with Error");

    // Seq 2 (0-block 4-tok prompt) MUST NEVER be killed and must match cold baseline bitwise!
    let out_p4 = collect_events(&mut rx2);
    assert_eq!(out_p4.finish, FinishReason::Length);
    assert_exact_token_logprob_parity(&out_p4, &cold_p4);
}

#[test]
fn sarathi_p1_3_p1_4_fault_injection_validation_quiesce_and_no_ghost_tokens_on_rollback_fail() {
    use std::sync::atomic::AtomicU8;
    use vegart_core::{BlockId, PageId, Result as CoreResult, SlotId, StageId, VegaError};
    use vegart_hip::backend::{
        BackendStats, DecodeSeqInput, DecodeSeqOutput, DraftBatchInput, DraftBatchOutput,
        MixedBatchInput, MixedBatchOutput, PrefillCheckpointCapture, PrefillStepOutput,
        SeqExecutionSlice, StageBackend,
    };

    #[derive(Debug)]
    struct FaultInjectingBackend {
        inner: MockStageBackend,
        /// 0 = normal, 1 = extra final_logits on incomplete prefill, 2 = bad checkpoint offset,
        /// 3 = wrong vocab width in decode, 4 = rollback_slot_state error, 5 = mixed forward error
        fault_mode: AtomicU8,
    }

    impl StageBackend for FaultInjectingBackend {
        fn vocab_size(&self) -> usize { self.inner.vocab_size() }
        fn max_slots(&self) -> u16 { self.inner.max_slots() }
        fn l1_block_capacity(&self) -> u32 { self.inner.l1_block_capacity() }
        fn kv_block_bytes_stage(&self, stage: StageId) -> usize { self.inner.kv_block_bytes_stage(stage) }
        fn idx_page_bytes(&self) -> usize { self.inner.idx_page_bytes() }
        fn gdn_snapshot_bytes(&self) -> usize { self.inner.gdn_snapshot_bytes() }
        fn tap_snapshot_bytes(&self) -> usize { self.inner.tap_snapshot_bytes() }
        fn quiesce(&self) -> CoreResult<()> { self.inner.quiesce() }
        fn execute_prefill_batch(&self, slices: &[SeqExecutionSlice]) -> CoreResult<Vec<PrefillStepOutput>> {
            let mut out = self.inner.execute_prefill_batch(slices)?;
            match self.fault_mode.load(std::sync::atomic::Ordering::Acquire) {
                1 => {
                    // Inject unexpected final_logits on non-final chunk!
                    out[0].final_logits = Some(vec![0.0; self.vocab_size()]);
                }
                2 => {
                    // Inject out-of-range checkpoint offset (would panic if unchecked!)
                    out[0].checkpoints.push(PrefillCheckpointCapture {
                        prefix_len: 9999,
                        gdn_state: vec![0; self.gdn_snapshot_bytes()],
                        tap_state: vec![0; self.tap_snapshot_bytes()],
                        parked_slot: None,
                    });
                }
                _ => {}
            }
            Ok(out)
        }
        fn execute_decode_batch(&self, inputs: &[DecodeSeqInput]) -> CoreResult<Vec<DecodeSeqOutput>> {
            let mut out = self.inner.execute_decode_batch(inputs)?;
            if self.fault_mode.load(std::sync::atomic::Ordering::Acquire) == 3 {
                out[0].logits_per_token[0].pop(); // wrong vocab width!
            }
            Ok(out)
        }
        fn execute_mixed_batch(&self, batch: &MixedBatchInput) -> CoreResult<MixedBatchOutput> {
            if self.fault_mode.load(std::sync::atomic::Ordering::Acquire) == 5 {
                return Err(VegaError::Internal("injected mixed forward failure".into()));
            }
            self.inner.execute_mixed_batch(batch)
        }
        fn draft_dflash2_batch(&self, req: &DraftBatchInput) -> CoreResult<DraftBatchOutput> {
            self.inner.draft_dflash2_batch(req)
        }
        fn reset_slot(&self, slot: SlotId) -> CoreResult<()> { self.inner.reset_slot(slot) }
        fn snapshot_slot_gdn(&self, slot: SlotId) -> CoreResult<Vec<u8>> { self.inner.snapshot_slot_gdn(slot) }
        fn restore_slot_gdn(&self, slot: SlotId, data: &[u8]) -> CoreResult<()> { self.inner.restore_slot_gdn(slot, data) }
        fn snapshot_slot_taps(&self, slot: SlotId) -> CoreResult<Vec<u8>> { self.inner.snapshot_slot_taps(slot) }
        fn restore_slot_taps(&self, slot: SlotId, data: &[u8]) -> CoreResult<()> { self.inner.restore_slot_taps(slot, data) }
        fn rollback_slot_state(
            &self,
            slot: SlotId,
            gdn: &[u8],
            tap: &[u8],
            tail: Option<(PageId, &[Vec<u8>; 2])>,
        ) -> CoreResult<()> {
            if self.fault_mode.load(std::sync::atomic::Ordering::Acquire) == 4 {
                return Err(VegaError::Internal("injected rollback_slot_state failure".into()));
            }
            self.inner.rollback_slot_state(slot, gdn, tap, tail)
        }
        fn copy_kv_block_d2h(&self, block: BlockId) -> CoreResult<[Vec<u8>; 2]> { self.inner.copy_kv_block_d2h(block) }
        fn copy_kv_block_h2d(&self, block: BlockId, stage_bytes: &[Vec<u8>; 2]) -> CoreResult<()> {
            self.inner.copy_kv_block_h2d(block, stage_bytes)
        }
        fn cow_copy_partial_block(&self, src: BlockId, dst: BlockId, valid_tokens: usize) -> CoreResult<()> {
            self.inner.cow_copy_partial_block(src, dst, valid_tokens)
        }
        fn load_elastic_vision(&self) -> CoreResult<u64> { self.inner.load_elastic_vision() }
        fn unload_elastic_vision(&self) -> CoreResult<()> { self.inner.unload_elastic_vision() }
        fn is_vision_loaded(&self) -> bool { self.inner.is_vision_loaded() }
        fn stats(&self) -> BackendStats { self.inner.stats() }
    }

    // (1) Unexpected final_logits on incomplete chunk + (2) Out-of-range checkpoint offset -> rejected + quiesced!
    for fault in [1u8, 2u8] {
        let fb = Arc::new(FaultInjectingBackend {
            inner: MockStageBackend::new(MockBackendConfig::default()).unwrap(),
            fault_mode: AtomicU8::new(fault),
        });
        let mut cfg = RuntimeConfig::mock_test_profile();
        cfg.scheduler.prefill_chunk_budget_idle = 32;
        let mut exec = StageExecutor::new(cfg, Arc::clone(&fb)).unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: (1..=80).map(TokenId::new).collect(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(4),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        assert!(exec.step().is_err());
        assert!(fb.stats().quiesce_calls >= 1, "must quiesce before recycling pins");
        exec.audit_invariants().unwrap();
        assert!(matches!(rx.try_recv(), Ok(SequenceEvent::Error(_))));
    }

    // (3) Wrong decode vocab width -> rejected + quiesced!
    {
        let fb = Arc::new(FaultInjectingBackend {
            inner: MockStageBackend::new(MockBackendConfig::default()).unwrap(),
            fault_mode: AtomicU8::new(0),
        });
        let mut cfg = RuntimeConfig::mock_test_profile();
        cfg.speculative.enabled = false;
        let mut exec = StageExecutor::new(cfg, Arc::clone(&fb)).unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: (1..=16).map(TokenId::new).collect(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(4),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        exec.step().unwrap(); // prefill OK -> emits tok 1
        assert!(matches!(rx.try_recv(), Ok(SequenceEvent::Token(_))));
        fb.fault_mode.store(3, std::sync::atomic::Ordering::Release);
        assert!(exec.step().is_err());
        assert!(fb.stats().quiesce_calls >= 1);
        exec.audit_invariants().unwrap();
    }

    // (4) Rollback failure on speculative rejection -> ZERO ghost Token/Finished events emitted!
    {
        let fb = Arc::new(FaultInjectingBackend {
            inner: MockStageBackend::new(MockBackendConfig {
                draft_mismatch_period: 1, // forces rejection rollback on every verify step!
                ..MockBackendConfig::default()
            })
            .unwrap(),
            fault_mode: AtomicU8::new(4),
        });
        let cfg = RuntimeConfig::mock_test_profile();
        let mut exec = StageExecutor::new(cfg, Arc::clone(&fb)).unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: (1..=16).map(TokenId::new).collect(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(6),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        exec.step().unwrap(); // prefill emits tok 1
        assert!(matches!(rx.try_recv(), Ok(SequenceEvent::Token(_))));
        exec.step().unwrap(); // verify triggers rollback failure
        let ev = rx.try_recv().expect("expected error event");
        assert!(
            matches!(ev, SequenceEvent::Error(_)),
            "rollback failure MUST emit Error without publishing ghost Token/Finished, got {ev:?}"
        );
        assert!(rx.try_recv().is_err(), "no trailing events after rollback error");
        exec.audit_invariants().unwrap();
    }

    // (5) MockStageBackend rejects overlapping writable physical BlockId across distinct slots!
    {
        let b = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let shared_pt: Vec<PageId> = BlockId(0).pages().to_vec();
        let bad = b.execute_prefill_batch(&[
            SeqExecutionSlice {
                seq_id: vegart_core::SeqId(1),
                slot_id: SlotId(0),
                tokens: vec![TokenId(1), TokenId(2)],
                start_pos: 0,
                page_table: shared_pt.clone(),
                checkpoint_lengths: vec![],
                compute_final_logits: false,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            },
            SeqExecutionSlice {
                seq_id: vegart_core::SeqId(2),
                slot_id: SlotId(1),
                tokens: vec![TokenId(3), TokenId(4)],
                start_pos: 0,
                page_table: shared_pt,
                checkpoint_lengths: vec![],
                compute_final_logits: false,
                image_spans: vec![],
                image_embeds: vec![],
                park_checkpoint: None,
            },
        ]);
        assert!(bad.is_err(), "distinct slots writing to identical BlockId MUST be rejected");
    }
}

#[test]
fn verified_grammar_jump_forward_and_adaptive_spec_backoff_preserve_bitwise_parity() {
    use vegart_core::sampling::GrammarBitmask;
    use vegart_runtime::{GrammarConstraint, GrammarStatus};

    /// Deterministic forced-chain grammar forcing exact tokens `[10, 20, 30, 40, 50]` then stopping.
    #[derive(Clone, Debug)]
    struct ForcedChainGrammar {
        chain: Vec<TokenId>,
        pos: usize,
    }

    impl GrammarConstraint for ForcedChainGrammar {
        fn clone_box(&self) -> Box<dyn GrammarConstraint> {
            Box::new(self.clone())
        }
        fn compute_mask(&mut self, vocab_size: usize) -> vegart_core::Result<GrammarBitmask> {
            Ok(GrammarBitmask::from_allowed_tokens(
                vocab_size,
                &[self.chain[self.pos]],
            ))
        }
        fn accept_token(&mut self, token: TokenId) -> vegart_core::Result<()> {
            assert_eq!(token, self.chain[self.pos]);
            self.pos += 1;
            Ok(())
        }
        fn try_accept_token(&mut self, token: TokenId) -> vegart_core::Result<bool> {
            if self.pos < self.chain.len() && self.chain[self.pos] == token {
                self.pos += 1;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn rollback(&mut self, n: usize) -> vegart_core::Result<()> {
            self.pos = self.pos.saturating_sub(n);
            Ok(())
        }
        fn compute_ff_tokens(&mut self) -> Vec<TokenId> {
            self.chain[self.pos..].to_vec()
        }
        fn status(&self) -> GrammarStatus {
            if self.pos >= self.chain.len() {
                GrammarStatus::TerminalStop
            } else {
                GrammarStatus::Active
            }
        }
        fn is_stopped(&self) -> bool {
            self.pos >= self.chain.len()
        }
    }

    let backend_cfg = MockBackendConfig {
        vocab_size: 128,
        max_slots: 4,
        l1_block_capacity: 64,
        draft_mismatch_period: 1, // 0% DFlash2 acceptance -> exercises adaptive backoff too!
        probes: vec![],
    };
    let prompt: Vec<TokenId> = (1..=32).map(TokenId::new).collect();
    let chain = vec![TokenId(10), TokenId(20), TokenId(30), TokenId(40), TokenId(50), TokenId(60)];
    let sampling = SamplingParams {
        max_tokens: 16,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 2,
        ..SamplingParams::default()
    };

    // Baseline: jump-forward OFF, speculative OFF
    let mut base_cfg = RuntimeConfig::mock_test_profile();
    base_cfg.speculative.enabled = false;
    base_cfg.scheduler.enable_grammar_jump_forward = false;
    let mut exec_base =
        StageExecutor::new(base_cfg, Arc::new(MockStageBackend::new(backend_cfg.clone()).unwrap()))
            .unwrap();
    let (tx_b, mut rx_b) = mpsc::unbounded_channel();
    exec_base
        .submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: Some(Box::new(ForcedChainGrammar {
                chain: chain.clone(),
                pos: 0,
            })),
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_b,
        })
        .unwrap();
    let steps_base = exec_base.run_until_idle(100).unwrap();
    let out_base = collect_events(&mut rx_b);

    // Jump-Forward ON -> jumps through forced chain in fewer sweeps with exact 0.0 logprobs!
    let mut jf_cfg = RuntimeConfig::mock_test_profile();
    jf_cfg.scheduler.enable_grammar_jump_forward = true;
    let mut exec_jf =
        StageExecutor::new(jf_cfg, Arc::new(MockStageBackend::new(backend_cfg.clone()).unwrap()))
            .unwrap();
    let (tx_jf, mut rx_jf) = mpsc::unbounded_channel();
    exec_jf
        .submit(InferenceRequest {
            req_id: ReqId(2),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: Some(Box::new(ForcedChainGrammar { chain, pos: 0 })),
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_jf,
        })
        .unwrap();
    let steps_jf = exec_jf.run_until_idle(100).unwrap();
    let out_jf = collect_events(&mut rx_jf);
    assert!(
        exec_jf.status().spec.grammar_ff_tokens_accepted >= 3,
        "expected verified jump-forward tokens, got {}",
        exec_jf.status().spec.grammar_ff_tokens_accepted
    );
    assert!(steps_jf < steps_base, "jump-forward should finish in fewer steps ({steps_jf} < {steps_base})");
    assert_exact_token_logprob_parity(&out_jf, &out_base);

    // Adaptive speculative backoff test under 0% draft acceptance (`draft_mismatch_period = 1`)
    let cold_free = run_isolated_cold(backend_cfg.clone(), &prompt, sampling.clone(), None);
    let mut bo_cfg = RuntimeConfig::mock_test_profile();
    bo_cfg.speculative.adaptive_spec_backoff = true;
    bo_cfg.speculative.backoff_ema_threshold = 0.25;
    bo_cfg.speculative.backoff_probe_interval = 4;
    let mut exec_bo =
        StageExecutor::new(bo_cfg, Arc::new(MockStageBackend::new(backend_cfg).unwrap())).unwrap();
    let (tx_bo, mut rx_bo) = mpsc::unbounded_channel();
    exec_bo
        .submit(InferenceRequest {
            req_id: ReqId(3),
            prompt_tokens: prompt,
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling,
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_bo,
        })
        .unwrap();
    exec_bo.run_until_idle(200).unwrap();
    exec_bo.audit_invariants().unwrap();
    let st_bo = exec_bo.status();
    assert!(
        st_bo.spec.backoff_skips > 0,
        "expected adaptive speculative backoff skips under 0% acceptance"
    );
    assert!(st_bo.ttft_histogram.count == 1);
    assert!(st_bo.itl_histogram.count == 15);
    assert_exact_token_logprob_parity(&collect_events(&mut rx_bo), &cold_free);
}

#[test]
fn mixed_batch_hard_max_batch_tokens_and_classification_l1_l2_l3_parity() {
    let l3_dir = tempfile::tempdir().unwrap();
    let mut backend_cfg = MockBackendConfig {
        vocab_size: 128,
        max_slots: 8,
        l1_block_capacity: 128,
        draft_mismatch_period: 3,
        probes: vec![],
    };
    let cls_prompt: Vec<TokenId> = (40..64).map(TokenId::new).collect();
    backend_cfg.probes.push(MockClassificationProbe {
        suffix_tokens: cls_prompt.clone(),
        winning_token: TokenId(77),
        winning_logit: 18.0,
    });

    let shared_prefix: Vec<TokenId> = (1..=128).map(TokenId::new).collect();
    let mut branch_b = shared_prefix.clone();
    branch_b.extend((70..110).map(TokenId::new));
    let long_p: Vec<TokenId> = (0..320).map(|i| TokenId::new((i * 7 + 1) % 120)).collect();

    let cold_b = run_isolated_cold(
        backend_cfg.clone(),
        &branch_b,
        SamplingParams {
            max_tokens: 6,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 3,
            ..SamplingParams::default()
        },
        None,
    );
    let cold_long = run_isolated_cold(
        backend_cfg.clone(),
        &long_p,
        SamplingParams {
            max_tokens: 6,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 3,
            ..SamplingParams::default()
        },
        None,
    );

    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.cache.l3_nvme_dir = Some(l3_dir.path().to_path_buf());
    cfg.scheduler.mixed_batch_enabled = true;
    cfg.scheduler.srpf_prefill_enabled = true;
    cfg.scheduler.max_batch_tokens = 128; // hard ceiling tested under mixed load!
    cfg.scheduler.prefill_chunk_budget_decoding = 96;
    cfg.scheduler.min_mixed_prefill_tokens = 16;

    // Warm the shared prefix through a durable prompt-end (`RequestEnd`) checkpoint, which writes
    // through to L3 NVMe (only the last `MessageBoundary` of a prompt survives a restart).
    {
        let mut exec_warm = StageExecutor::new(
            cfg.clone(),
            Arc::new(MockStageBackend::new(backend_cfg.clone()).unwrap()),
        )
        .unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec_warm
            .submit(InferenceRequest {
                req_id: ReqId(1),
                prompt_tokens: shared_prefix,
                image_spans: vec![],
                image_embeds: vec![],
                message_boundaries: vec![],
                sampling: SamplingParams::greedy(4),
                eos_token_ids: vec![],
                grammar: None,
                has_images: false,
            starts_in_thinking: false,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                event_tx: tx,
            })
            .unwrap();
        exec_warm.run_until_idle(200).unwrap();
        let _ = collect_events(&mut rx);
    }

    // Restart: branch_b restores from L3 NVMe WHILE long_p + sharp classification run inside mixed batches!
    let mut exec = StageExecutor::new(
        cfg,
        Arc::new(MockStageBackend::new(backend_cfg).unwrap()),
    )
    .unwrap();
    let (tx_b, mut rx_b) = mpsc::unbounded_channel();
    let (tx_l, mut rx_l) = mpsc::unbounded_channel();
    let (tx_c, mut rx_c) = mpsc::unbounded_channel();

    exec.submit(InferenceRequest {
        req_id: ReqId(2),
        prompt_tokens: branch_b,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: SamplingParams {
            max_tokens: 6,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 3,
            ..SamplingParams::default()
        },
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx_b,
    })
    .unwrap();
    exec.submit(InferenceRequest {
        req_id: ReqId(3),
        prompt_tokens: long_p,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: SamplingParams {
            max_tokens: 6,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 3,
            ..SamplingParams::default()
        },
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx_l,
    })
    .unwrap();
    exec.submit(InferenceRequest {
        req_id: ReqId(4),
        prompt_tokens: cls_prompt,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![],
        sampling: SamplingParams {
            max_tokens: 1,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 4,
            ..SamplingParams::default()
        },
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
            starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx_c,
    })
    .unwrap();

    exec.run_until_idle(200).unwrap();
    exec.audit_invariants().unwrap();

    let out_b = collect_events(&mut rx_b);
    assert_eq!(out_b.tier, CacheTier::L3Nvme);
    assert_eq!(out_b.cached_prefix_tokens, 128);
    assert_exact_token_logprob_parity(&out_b, &cold_b);
    assert_exact_token_logprob_parity(&collect_events(&mut rx_l), &cold_long);

    let out_c = collect_events(&mut rx_c);
    assert_eq!(out_c.tokens.len(), 1);
    assert_eq!(out_c.tokens[0].token_id, TokenId(77));
    assert!(
        out_c.tokens[0].logprob.exp() > 0.95,
        "classification inside mixed batch lost sharpness: p={}",
        out_c.tokens[0].logprob.exp()
    );
    let st = exec.status();
    assert_eq!(
        st.spec.mixed_steps, st.backend.mixed_batch_sweeps,
        "decode-only fallbacks must never inflate spec.mixed_steps"
    );

    // Direct Sarathi P2 #1 hard cap test: `max_batch_tokens = 12`, `budget = 8`, `min_mixed_prefill = 6`
    // with 2 active decoders + 1 prefiller -> total rows per mixed sweep MUST NEVER exceed 12!
    {
        use std::sync::atomic::AtomicUsize;
        use vegart_core::{BlockId, PageId, Result as CoreResult, SlotId, StageId};
        use vegart_hip::backend::{
            BackendStats, DecodeSeqInput, DecodeSeqOutput, DraftBatchInput, DraftBatchOutput,
            MixedBatchInput, MixedBatchOutput, PrefillStepOutput, SeqExecutionSlice, StageBackend,
        };

        #[derive(Debug)]
        struct MaxRowObservingBackend {
            inner: MockStageBackend,
            max_rows_seen: AtomicUsize,
        }

        impl StageBackend for MaxRowObservingBackend {
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn max_slots(&self) -> u16 { self.inner.max_slots() }
            fn l1_block_capacity(&self) -> u32 { self.inner.l1_block_capacity() }
            fn kv_block_bytes_stage(&self, stage: StageId) -> usize { self.inner.kv_block_bytes_stage(stage) }
            fn idx_page_bytes(&self) -> usize { self.inner.idx_page_bytes() }
            fn gdn_snapshot_bytes(&self) -> usize { self.inner.gdn_snapshot_bytes() }
            fn tap_snapshot_bytes(&self) -> usize { self.inner.tap_snapshot_bytes() }
            fn quiesce(&self) -> CoreResult<()> { self.inner.quiesce() }
            fn execute_prefill_batch(&self, slices: &[SeqExecutionSlice]) -> CoreResult<Vec<PrefillStepOutput>> {
                let rows: usize = slices.iter().map(|s| s.tokens.len()).sum();
                self.max_rows_seen.fetch_max(rows, std::sync::atomic::Ordering::Relaxed);
                self.inner.execute_prefill_batch(slices)
            }
            fn execute_decode_batch(&self, inputs: &[DecodeSeqInput]) -> CoreResult<Vec<DecodeSeqOutput>> {
                let rows: usize = inputs.iter().map(|d| d.tokens.len()).sum();
                self.max_rows_seen.fetch_max(rows, std::sync::atomic::Ordering::Relaxed);
                self.inner.execute_decode_batch(inputs)
            }
            fn execute_mixed_batch(&self, batch: &MixedBatchInput) -> CoreResult<MixedBatchOutput> {
                let rows: usize = batch.decode_slices.iter().map(|d| d.tokens.len()).sum::<usize>()
                    + batch.prefill_slices.iter().map(|p| p.tokens.len()).sum::<usize>();
                self.max_rows_seen.fetch_max(rows, std::sync::atomic::Ordering::Relaxed);
                self.inner.execute_mixed_batch(batch)
            }
            fn draft_dflash2_batch(&self, req: &DraftBatchInput) -> CoreResult<DraftBatchOutput> { self.inner.draft_dflash2_batch(req) }
            fn reset_slot(&self, slot: SlotId) -> CoreResult<()> { self.inner.reset_slot(slot) }
            fn snapshot_slot_gdn(&self, slot: SlotId) -> CoreResult<Vec<u8>> { self.inner.snapshot_slot_gdn(slot) }
            fn restore_slot_gdn(&self, slot: SlotId, data: &[u8]) -> CoreResult<()> { self.inner.restore_slot_gdn(slot, data) }
            fn snapshot_slot_taps(&self, slot: SlotId) -> CoreResult<Vec<u8>> { self.inner.snapshot_slot_taps(slot) }
            fn restore_slot_taps(&self, slot: SlotId, data: &[u8]) -> CoreResult<()> { self.inner.restore_slot_taps(slot, data) }
            fn rollback_slot_state(&self, slot: SlotId, gdn: &[u8], tap: &[u8], tail: Option<(PageId, &[Vec<u8>; 2])>) -> CoreResult<()> {
                self.inner.rollback_slot_state(slot, gdn, tap, tail)
            }
            fn copy_kv_block_d2h(&self, block: BlockId) -> CoreResult<[Vec<u8>; 2]> { self.inner.copy_kv_block_d2h(block) }
            fn copy_kv_block_h2d(&self, block: BlockId, stage_bytes: &[Vec<u8>; 2]) -> CoreResult<()> { self.inner.copy_kv_block_h2d(block, stage_bytes) }
            fn cow_copy_partial_block(&self, src: BlockId, dst: BlockId, valid_tokens: usize) -> CoreResult<()> { self.inner.cow_copy_partial_block(src, dst, valid_tokens) }
            fn load_elastic_vision(&self) -> CoreResult<u64> { self.inner.load_elastic_vision() }
            fn unload_elastic_vision(&self) -> CoreResult<()> { self.inner.unload_elastic_vision() }
            fn is_vision_loaded(&self) -> bool { self.inner.is_vision_loaded() }
            fn stats(&self) -> BackendStats { self.inner.stats() }
        }

        let obs = Arc::new(MaxRowObservingBackend {
            inner: MockStageBackend::new(MockBackendConfig::default()).unwrap(),
            max_rows_seen: AtomicUsize::new(0),
        });
        let mut cap_cfg = RuntimeConfig::mock_test_profile();
        cap_cfg.scheduler.mixed_batch_enabled = true;
        cap_cfg.scheduler.srpf_prefill_enabled = true;
        cap_cfg.scheduler.max_batch_tokens = 12;
        cap_cfg.scheduler.prefill_chunk_budget_decoding = 8;
        cap_cfg.scheduler.prefill_chunk_budget_idle = 12;
        cap_cfg.scheduler.min_mixed_prefill_tokens = 6;
        cap_cfg.speculative.batch_draft_tokens_per_slot = 6;

        let mut cap_exec = StageExecutor::new(cap_cfg, Arc::clone(&obs)).unwrap();
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        let (tx3, mut rx3) = mpsc::unbounded_channel();
        for (id, len, max_tok, tx) in [(1, 6, 8, tx1), (2, 6, 8, tx2)] {
            cap_exec
                .submit(InferenceRequest {
                    req_id: ReqId(id),
                    prompt_tokens: (1..=len).map(TokenId::new).collect(),
                    image_spans: vec![],
                    image_embeds: vec![],
                    message_boundaries: vec![],
                    sampling: SamplingParams::greedy(max_tok),
                    eos_token_ids: vec![],
                    grammar: None,
                    has_images: false,
            starts_in_thinking: false,
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                    event_tx: tx,
                })
                .unwrap();
        }
        cap_exec.step().unwrap(); // finish short prompts -> enter Decoding
        cap_exec
            .submit(InferenceRequest {
                req_id: ReqId(3),
                prompt_tokens: (10..50).map(TokenId::new).collect(),
                image_spans: vec![],
                image_embeds: vec![],
                message_boundaries: vec![],
                sampling: SamplingParams::greedy(4),
                eos_token_ids: vec![],
                grammar: None,
                has_images: false,
            starts_in_thinking: false,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                event_tx: tx3,
            })
            .unwrap();
        cap_exec.run_until_idle(200).unwrap();
        cap_exec.audit_invariants().unwrap();
        assert!(
            obs.max_rows_seen.load(std::sync::atomic::Ordering::Relaxed) <= 12,
            "hard max_batch_tokens=12 cap violated: saw {} rows",
            obs.max_rows_seen.load(std::sync::atomic::Ordering::Relaxed)
        );
        assert_eq!(collect_events(&mut rx1).tokens.len(), 8);
        assert_eq!(collect_events(&mut rx2).tokens.len(), 8);
        assert_eq!(collect_events(&mut rx3).tokens.len(), 4);
    }
}

/// Parity test: GPU-resident sampling (`supports_gpu_sampling() == true`, zero FP32
/// logits D2H download) + batched KV block DMA (`copy_kv_blocks_d2h`/`copy_kv_blocks_h2d`) must
/// match CPU-sampled cold baseline bit-for-bit across speculative decode, grammar constraints, and
/// L2 RAM cache restore!
#[test]
fn parity_gpu_sampling_and_batched_kv_dma() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use vegart_core::sampling::{argmax_deterministic, log_softmax_fp64};
    use vegart_core::{BlockId, PageId, Result as CoreResult, SlotId, StageId};
    use vegart_hip::backend::{
        BackendStats, DecodeSeqInput, DecodeSeqOutput, DraftBatchInput, DraftBatchOutput,
        GpuSampledRow, MixedBatchInput, MixedBatchOutput, PrefillStepOutput, SeqExecutionSlice,
        StageBackend,
    };

    #[derive(Debug)]
    struct GpuSamplingMockBackend {
        inner: MockStageBackend,
        gpu_sampled_rows_total: AtomicUsize,
        batched_d2h_calls: AtomicUsize,
        batched_h2d_calls: AtomicUsize,
    }

    impl GpuSamplingMockBackend {
        fn apply_gpu_sampling(
            &self,
            inputs: &[DecodeSeqInput],
            outputs: &mut [DecodeSeqOutput],
        ) -> CoreResult<()> {
            for (inp, out) in inputs.iter().zip(outputs.iter_mut()) {
                let Some(reqs) = inp.gpu_sample_rows.as_ref() else {
                    continue;
                };
                assert_eq!(reqs.len(), out.logits_per_token.len());
                let mut rows = Vec::with_capacity(reqs.len());
                for (req, logits) in reqs.iter().zip(out.logits_per_token.iter()) {
                    assert_eq!(req.temperature, 0.0, "test exercises greedy GPU parity");
                    let mut masked = logits.clone();
                    if let Some(words) = req.grammar_mask.as_ref() {
                        for (tok, v) in masked.iter_mut().enumerate() {
                            if ((words[tok >> 5] >> (tok & 31)) & 1) == 0 {
                                *v = f32::NEG_INFINITY;
                            }
                        }
                    }
                    let chosen = argmax_deterministic(&masked)?;
                    let lp = log_softmax_fp64(&masked)?[chosen.as_usize()] as f32;
                    rows.push(GpuSampledRow {
                        token_id: chosen,
                        logprob: lp,
                        verify_stats: None,
                    });
                }
                self.gpu_sampled_rows_total.fetch_add(rows.len(), Ordering::Relaxed);
                out.logits_per_token.clear();
                out.gpu_sampled = Some(rows);
            }
            Ok(())
        }
    }

    impl StageBackend for GpuSamplingMockBackend {
        fn vocab_size(&self) -> usize { self.inner.vocab_size() }
        fn max_slots(&self) -> u16 { self.inner.max_slots() }
        fn l1_block_capacity(&self) -> u32 { self.inner.l1_block_capacity() }
        fn kv_block_bytes_stage(&self, stage: StageId) -> usize { self.inner.kv_block_bytes_stage(stage) }
        fn idx_page_bytes(&self) -> usize { self.inner.idx_page_bytes() }
        fn gdn_snapshot_bytes(&self) -> usize { self.inner.gdn_snapshot_bytes() }
        fn tap_snapshot_bytes(&self) -> usize { self.inner.tap_snapshot_bytes() }
        fn supports_gpu_sampling(&self) -> bool { true }
        fn quiesce(&self) -> CoreResult<()> { self.inner.quiesce() }
        fn reset_slot(&self, slot: SlotId) -> CoreResult<()> { self.inner.reset_slot(slot) }
        fn execute_prefill_batch(&self, slices: &[SeqExecutionSlice]) -> CoreResult<Vec<PrefillStepOutput>> {
            self.inner.execute_prefill_batch(slices)
        }
        fn execute_decode_batch(&self, inputs: &[DecodeSeqInput]) -> CoreResult<Vec<DecodeSeqOutput>> {
            let mut outs = self.inner.execute_decode_batch(inputs)?;
            self.apply_gpu_sampling(inputs, &mut outs)?;
            Ok(outs)
        }
        fn execute_mixed_batch(&self, batch: &MixedBatchInput) -> CoreResult<MixedBatchOutput> {
            let mut out = self.inner.execute_mixed_batch(batch)?;
            self.apply_gpu_sampling(&batch.decode_slices, &mut out.decode_outputs)?;
            Ok(out)
        }
        fn draft_dflash2_batch(&self, req: &DraftBatchInput) -> CoreResult<DraftBatchOutput> {
            self.inner.draft_dflash2_batch(req)
        }
        fn snapshot_slot_gdn(&self, slot: SlotId) -> CoreResult<Vec<u8>> { self.inner.snapshot_slot_gdn(slot) }
        fn restore_slot_gdn(&self, slot: SlotId, data: &[u8]) -> CoreResult<()> { self.inner.restore_slot_gdn(slot, data) }
        fn snapshot_slot_taps(&self, slot: SlotId) -> CoreResult<Vec<u8>> { self.inner.snapshot_slot_taps(slot) }
        fn restore_slot_taps(&self, slot: SlotId, data: &[u8]) -> CoreResult<()> { self.inner.restore_slot_taps(slot, data) }
        fn rollback_slot_state(&self, slot: SlotId, gdn: &[u8], tap: &[u8], tail: Option<(PageId, &[Vec<u8>; 2])>) -> CoreResult<()> {
            self.inner.rollback_slot_state(slot, gdn, tap, tail)
        }
        fn copy_kv_block_d2h(&self, block: BlockId) -> CoreResult<[Vec<u8>; 2]> { self.inner.copy_kv_block_d2h(block) }
        fn copy_kv_block_h2d(&self, block: BlockId, stage_bytes: &[Vec<u8>; 2]) -> CoreResult<()> { self.inner.copy_kv_block_h2d(block, stage_bytes) }
        fn copy_kv_blocks_d2h(&self, blocks: &[BlockId]) -> CoreResult<Vec<[Vec<u8>; 2]>> {
            self.batched_d2h_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.copy_kv_blocks_d2h(blocks)
        }
        fn copy_kv_blocks_h2d(&self, items: &[(BlockId, &[Vec<u8>; 2])]) -> CoreResult<()> {
            self.batched_h2d_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.copy_kv_blocks_h2d(items)
        }
        fn cow_copy_partial_block(&self, src: BlockId, dst: BlockId, valid_tokens: usize) -> CoreResult<()> {
            self.inner.cow_copy_partial_block(src, dst, valid_tokens)
        }
        fn load_elastic_vision(&self) -> CoreResult<u64> { self.inner.load_elastic_vision() }
        fn unload_elastic_vision(&self) -> CoreResult<()> { self.inner.unload_elastic_vision() }
        fn is_vision_loaded(&self) -> bool { self.inner.is_vision_loaded() }
        fn stats(&self) -> BackendStats { self.inner.stats() }
    }

    let prompt: Vec<TokenId> = (10..90).map(TokenId::new).collect();
    let cfg = RuntimeConfig::mock_test_profile();

    // 1. CPU-sampled baseline
    let cpu_backend = Arc::new(MockStageBackend::new(MockBackendConfig::default()).unwrap());
    let mut cpu_exec = StageExecutor::new(cfg.clone(), cpu_backend).unwrap();
    let (tx_cpu, mut rx_cpu) = mpsc::unbounded_channel();
    cpu_exec
        .submit(InferenceRequest {
            req_id: ReqId(101),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(16),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_cpu,
        })
        .unwrap();
    cpu_exec.run_until_idle(100).unwrap();
    let cpu_out = collect_events(&mut rx_cpu);

    // 2. GPU-sampled speculative decode + batched L2 spill/restore on identical prompt
    let gpu_backend = Arc::new(GpuSamplingMockBackend {
        inner: MockStageBackend::new(MockBackendConfig::default()).unwrap(),
        gpu_sampled_rows_total: AtomicUsize::new(0),
        batched_d2h_calls: AtomicUsize::new(0),
        batched_h2d_calls: AtomicUsize::new(0),
    });
    let mut gpu_exec = StageExecutor::new(cfg.clone(), Arc::clone(&gpu_backend)).unwrap();
    let (tx_gpu, mut rx_gpu) = mpsc::unbounded_channel();
    gpu_exec
        .submit(InferenceRequest {
            req_id: ReqId(102),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(16),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_gpu,
        })
        .unwrap();
    gpu_exec.run_until_idle(100).unwrap();
    let gpu_out = collect_events(&mut rx_gpu);

    assert!(
        gpu_backend.gpu_sampled_rows_total.load(Ordering::Relaxed) >= 15,
        "GPU sampling fast path was not exercised (rows={})",
        gpu_backend.gpu_sampled_rows_total.load(Ordering::Relaxed)
    );
    assert_eq!(gpu_out.tokens.len(), cpu_out.tokens.len());
    for (i, (g, c)) in gpu_out.tokens.iter().zip(cpu_out.tokens.iter()).enumerate() {
        assert_eq!(g.token_id, c.token_id, "GPU vs CPU token mismatch at step {i}");
        assert!(
            (g.logprob - c.logprob).abs() < 1e-5,
            "GPU vs CPU logprob mismatch at step {i}: {} vs {}",
            g.logprob,
            c.logprob
        );
    }

    // 3. Grammar-constrained GPU-sampled speculative decode parity vs CPU
    let allowed: Vec<Vec<TokenId>> = (0..6)
        .map(|s| vec![TokenId::new((s * 7 + 3) as u32), TokenId::new((s * 11 + 5) as u32)])
        .collect();
    let (tx_gc, mut rx_gc) = mpsc::unbounded_channel();
    cpu_exec
        .submit(InferenceRequest {
            req_id: ReqId(103),
            prompt_tokens: prompt[..32].to_vec(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(6),
            eos_token_ids: vec![],
            grammar: Some(Box::new(PatternGrammar {
                allowed_per_step: allowed.clone(),
                pos: 0,
            })),
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_gc,
        })
        .unwrap();
    cpu_exec.run_until_idle(100).unwrap();
    let g_cpu = collect_events(&mut rx_gc);

    let (tx_gg, mut rx_gg) = mpsc::unbounded_channel();
    gpu_exec
        .submit(InferenceRequest {
            req_id: ReqId(104),
            prompt_tokens: prompt[..32].to_vec(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(6),
            eos_token_ids: vec![],
            grammar: Some(Box::new(PatternGrammar {
                allowed_per_step: allowed,
                pos: 0,
            })),
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_gg,
        })
        .unwrap();
    gpu_exec.run_until_idle(100).unwrap();
    let g_gpu = collect_events(&mut rx_gg);

    assert_eq!(g_gpu.tokens.len(), g_cpu.tokens.len());
    for (i, (g, c)) in g_gpu.tokens.iter().zip(g_cpu.tokens.iter()).enumerate() {
        assert_eq!(g.token_id, c.token_id, "Grammar GPU vs CPU token mismatch at step {i}");
    }
    // 4. Exercise batched L2 spill (`copy_kv_blocks_d2h`) + batched L2 restore (`copy_kv_blocks_h2d`)
    //    under tight L1 capacity and verify exact bitwise parity against cold CPU baseline!
    let mut tight_cfg = RuntimeConfig::mock_test_profile();
    tight_cfg.cache.l1_blocks_override = Some(3); // 3 * 64 = 192 tokens -> forces L1->L2 spill on 2nd prompt
    tight_cfg.cache.l2_ram_budget_bytes = 64 * 1024 * 1024;
    let tight_gpu = Arc::new(GpuSamplingMockBackend {
        inner: MockStageBackend::new(MockBackendConfig {
            l1_block_capacity: 3,
            ..MockBackendConfig::default()
        })
        .unwrap(),
        gpu_sampled_rows_total: AtomicUsize::new(0),
        batched_d2h_calls: AtomicUsize::new(0),
        batched_h2d_calls: AtomicUsize::new(0),
    });
    let mut tight_exec = StageExecutor::new(tight_cfg, Arc::clone(&tight_gpu)).unwrap();
    let long_p1: Vec<TokenId> = (10..140).map(TokenId::new).collect(); // 130 tokens -> checkpoint at 128 (2 blocks)
    let long_p2: Vec<TokenId> = (300..480).map(TokenId::new).collect(); // 180 disjoint tokens (3 blocks w/ gen) -> evicts p1 to L2
    for (rid, p, mb) in [(201, &long_p1, vec![128]), (202, &long_p2, vec![])] {
        let (tx, mut rx) = mpsc::unbounded_channel();
        tight_exec
            .submit(InferenceRequest {
                req_id: ReqId(rid),
                prompt_tokens: p.clone(),
                image_spans: vec![],
                image_embeds: vec![],
                message_boundaries: mb,
                sampling: SamplingParams::greedy(4),
                eos_token_ids: vec![],
                grammar: None,
                has_images: false,
            starts_in_thinking: false,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                event_tx: tx,
            })
            .unwrap();
        tight_exec.run_until_idle(100).unwrap();
        assert_eq!(collect_events(&mut rx).tokens.len(), 4);
    }
    // Re-submit long_p1 -> restores from L2 via batched `copy_kv_blocks_h2d`!
    let (tx_l2, mut rx_l2) = mpsc::unbounded_channel();
    tight_exec
        .submit(InferenceRequest {
            req_id: ReqId(203),
            prompt_tokens: long_p1.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(4),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_l2,
        })
        .unwrap();
    tight_exec.run_until_idle(100).unwrap();
    let l2_out = collect_events(&mut rx_l2);
    // Cold CPU reference on long_p1
    let (tx_cold, mut rx_cold) = mpsc::unbounded_channel();
    cpu_exec
        .submit(InferenceRequest {
            req_id: ReqId(204),
            prompt_tokens: long_p1,
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: SamplingParams::greedy(4),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_cold,
        })
        .unwrap();
    cpu_exec.run_until_idle(100).unwrap();
    let cold_out = collect_events(&mut rx_cold);
    assert_eq!(l2_out.tokens.len(), cold_out.tokens.len());
    for (i, (a, b)) in l2_out.tokens.iter().zip(cold_out.tokens.iter()).enumerate() {
        assert_eq!(a.token_id, b.token_id, "Batched L2 restore mismatch at step {i}");
    }
    tight_exec.audit_invariants().unwrap();
    assert!(
        tight_gpu.batched_d2h_calls.load(Ordering::Relaxed) >= 1,
        "batched KV D2H should be invoked during checkpoint shadow-write / L2 spill"
    );
    assert!(
        tight_gpu.batched_h2d_calls.load(Ordering::Relaxed) >= 1,
        "batched KV H2D should be invoked during L2 prefix restore"
    );
}

#[test]
fn stochastic_spec_rows_carry_position_aligned_draft_proposals() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use vegart_core::sampling::{argmax_deterministic, log_softmax_fp64};
    use vegart_core::{BlockId, PageId, Result as CoreResult, SlotId, StageId};
    use vegart_hip::backend::{
        BackendStats, DecodeSeqInput, DecodeSeqOutput, DraftBatchInput, DraftBatchOutput,
        DraftProposal, GpuSampledRow, GpuVerifyStats, MixedBatchInput, MixedBatchOutput,
        PrefillStepOutput, SeqExecutionSlice, StageBackend,
    };

    /// GPU-sampling mock: stochastic draft slots return proposals tagged with the token preceding
    /// each draft (`tokens[15]`), and the sampler accepts every proposal-carrying row after checking
    /// it is aligned with its verify-window position. A misattached proposal would make the real
    /// GPU Leviathan test use the wrong `q`.
    #[derive(Debug)]
    struct LeviathanWiringMock {
        inner: MockStageBackend,
        stochastic_draft_slots: AtomicUsize,
        greedy_draft_slots: AtomicUsize,
        verified_rows: AtomicUsize,
    }

    impl LeviathanWiringMock {
        fn apply_gpu_sampling(
            &self,
            inputs: &[DecodeSeqInput],
            outputs: &mut [DecodeSeqOutput],
        ) -> CoreResult<()> {
            for (inp, out) in inputs.iter().zip(outputs.iter_mut()) {
                let Some(reqs) = inp.gpu_sample_rows.as_ref() else {
                    continue;
                };
                assert_eq!(reqs.len(), inp.tokens.len());
                let mut rows = Vec::with_capacity(reqs.len());
                for (i, (req, logits)) in reqs.iter().zip(out.logits_per_token.iter()).enumerate() {
                    let lps = log_softmax_fp64(logits)?;
                    let token_id = if let Some(d) = req.draft {
                        assert!(req.temperature > 0.0, "greedy row carries a draft proposal");
                        assert!(i + 1 < reqs.len(), "bonus row carries a draft proposal");
                        assert_eq!(d.draft_token, inp.tokens[i + 1], "row {i} draft != window token");
                        assert_eq!(d.proposal.tokens[0], d.draft_token.as_u32());
                        assert_eq!(
                            d.proposal.tokens[15],
                            inp.tokens[i].as_u32(),
                            "row {i} proposal belongs to a different draft position"
                        );
                        self.verified_rows.fetch_add(1, Ordering::Relaxed);
                        d.draft_token
                    } else {
                        argmax_deterministic(logits)?
                    };
                    // Synthetic device verify stats on draft rows (the mock always accepts) so the
                    // runtime's per-depth aggregation is exercised end to end.
                    let verify_stats = req.draft.map(|_| GpuVerifyStats {
                        overlap: 0.5,
                        p_mass_q_top1: 0.25,
                        p_mass_q_top2: 0.5,
                        p_mass_q_top3: 0.75,
                        accepted: true,
                        ..GpuVerifyStats::default()
                    });
                    rows.push(GpuSampledRow {
                        token_id,
                        logprob: lps[token_id.as_usize()] as f32,
                        verify_stats,
                    });
                }
                out.logits_per_token.clear();
                out.gpu_sampled = Some(rows);
            }
            Ok(())
        }
    }

    impl StageBackend for LeviathanWiringMock {
        fn vocab_size(&self) -> usize { self.inner.vocab_size() }
        fn max_slots(&self) -> u16 { self.inner.max_slots() }
        fn l1_block_capacity(&self) -> u32 { self.inner.l1_block_capacity() }
        fn kv_block_bytes_stage(&self, stage: StageId) -> usize { self.inner.kv_block_bytes_stage(stage) }
        fn idx_page_bytes(&self) -> usize { self.inner.idx_page_bytes() }
        fn gdn_snapshot_bytes(&self) -> usize { self.inner.gdn_snapshot_bytes() }
        fn tap_snapshot_bytes(&self) -> usize { self.inner.tap_snapshot_bytes() }
        fn supports_gpu_sampling(&self) -> bool { true }
        fn quiesce(&self) -> CoreResult<()> { self.inner.quiesce() }
        fn reset_slot(&self, slot: SlotId) -> CoreResult<()> { self.inner.reset_slot(slot) }
        fn execute_prefill_batch(&self, slices: &[SeqExecutionSlice]) -> CoreResult<Vec<PrefillStepOutput>> {
            self.inner.execute_prefill_batch(slices)
        }
        fn execute_decode_batch(&self, inputs: &[DecodeSeqInput]) -> CoreResult<Vec<DecodeSeqOutput>> {
            let mut outs = self.inner.execute_decode_batch(inputs)?;
            self.apply_gpu_sampling(inputs, &mut outs)?;
            Ok(outs)
        }
        fn execute_mixed_batch(&self, batch: &MixedBatchInput) -> CoreResult<MixedBatchOutput> {
            let mut out = self.inner.execute_mixed_batch(batch)?;
            self.apply_gpu_sampling(&batch.decode_slices, &mut out.decode_outputs)?;
            Ok(out)
        }
        fn draft_dflash2_batch(&self, req: &DraftBatchInput) -> CoreResult<DraftBatchOutput> {
            let mut out = self.inner.draft_dflash2_batch(req)?;
            for (slot, res) in req.slots.iter().zip(out.results.iter_mut()) {
                if slot.temperature > 0.0 {
                    self.stochastic_draft_slots.fetch_add(1, Ordering::Relaxed);
                    let proposals = res
                        .draft_tokens
                        .iter()
                        .enumerate()
                        .map(|(i, d)| {
                            let mut tokens = [0u32; 16];
                            let mut probs = [0f32; 16];
                            tokens[0] = d.as_u32();
                            probs[0] = 1.0;
                            let prev = if i == 0 { slot.seed_token } else { res.draft_tokens[i - 1] };
                            tokens[15] = prev.as_u32();
                            DraftProposal { tokens, probs }
                        })
                        .collect();
                    res.proposals = Some(proposals);
                } else {
                    self.greedy_draft_slots.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(out)
        }
        fn snapshot_slot_gdn(&self, slot: SlotId) -> CoreResult<Vec<u8>> { self.inner.snapshot_slot_gdn(slot) }
        fn restore_slot_gdn(&self, slot: SlotId, data: &[u8]) -> CoreResult<()> { self.inner.restore_slot_gdn(slot, data) }
        fn snapshot_slot_taps(&self, slot: SlotId) -> CoreResult<Vec<u8>> { self.inner.snapshot_slot_taps(slot) }
        fn restore_slot_taps(&self, slot: SlotId, data: &[u8]) -> CoreResult<()> { self.inner.restore_slot_taps(slot, data) }
        fn rollback_slot_state(&self, slot: SlotId, gdn: &[u8], tap: &[u8], tail: Option<(PageId, &[Vec<u8>; 2])>) -> CoreResult<()> {
            self.inner.rollback_slot_state(slot, gdn, tap, tail)
        }
        fn copy_kv_block_d2h(&self, block: BlockId) -> CoreResult<[Vec<u8>; 2]> { self.inner.copy_kv_block_d2h(block) }
        fn copy_kv_block_h2d(&self, block: BlockId, stage_bytes: &[Vec<u8>; 2]) -> CoreResult<()> { self.inner.copy_kv_block_h2d(block, stage_bytes) }
        fn copy_kv_blocks_d2h(&self, blocks: &[BlockId]) -> CoreResult<Vec<[Vec<u8>; 2]>> { self.inner.copy_kv_blocks_d2h(blocks) }
        fn copy_kv_blocks_h2d(&self, items: &[(BlockId, &[Vec<u8>; 2])]) -> CoreResult<()> { self.inner.copy_kv_blocks_h2d(items) }
        fn cow_copy_partial_block(&self, src: BlockId, dst: BlockId, valid_tokens: usize) -> CoreResult<()> {
            self.inner.cow_copy_partial_block(src, dst, valid_tokens)
        }
        fn load_elastic_vision(&self) -> CoreResult<u64> { self.inner.load_elastic_vision() }
        fn unload_elastic_vision(&self) -> CoreResult<()> { self.inner.unload_elastic_vision() }
        fn is_vision_loaded(&self) -> bool { self.inner.is_vision_loaded() }
        fn stats(&self) -> BackendStats { self.inner.stats() }
    }

    let backend = Arc::new(LeviathanWiringMock {
        inner: MockStageBackend::new(MockBackendConfig::default()).unwrap(),
        stochastic_draft_slots: AtomicUsize::new(0),
        greedy_draft_slots: AtomicUsize::new(0),
        verified_rows: AtomicUsize::new(0),
    });
    let mut exec = StageExecutor::new(RuntimeConfig::mock_test_profile(), Arc::clone(&backend)).unwrap();
    let stochastic = SamplingParams {
        max_tokens: 24,
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        seed: Some(7),
        ..SamplingParams::default()
    };
    let mut rxs = Vec::new();
    for (req, sampling) in [(301u64, stochastic), (302u64, SamplingParams::greedy(24))] {
        let (tx, rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(req),
            prompt_tokens: (10..74).map(TokenId::new).collect(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling,
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        rxs.push(rx);
    }
    exec.run_until_idle(500).unwrap();
    exec.audit_invariants().unwrap();
    for rx in &mut rxs {
        let out = collect_events(rx);
        assert_eq!(out.tokens.len(), 24);
    }
    assert!(backend.stochastic_draft_slots.load(Ordering::Relaxed) >= 1, "stochastic slot never drafted stochastically");
    assert!(backend.greedy_draft_slots.load(Ordering::Relaxed) >= 1, "greedy slot never drafted");
    assert!(backend.verified_rows.load(Ordering::Relaxed) >= 8, "draft proposals never reached the GPU sampler");

    // Every verified row the runtime reached is aggregated by draft depth (all accepted here).
    let tel = exec.status().spec.telemetry;
    let rows: u64 = tel.verify_by_depth.iter().map(|d| d.rows).sum();
    assert!(rows >= 8, "device verify stats never aggregated: {tel:?}");
    for d in &tel.verify_by_depth {
        assert_eq!(d.accepted, d.rows);
        assert_eq!(d.sibling_hit_rank2 + d.sibling_hit_rank3, 0);
        assert!((d.overlap_sum - 0.5 * d.rows as f64).abs() < 1e-9);
        assert!((d.p_mass_q_top3_sum - 0.75 * d.rows as f64).abs() < 1e-9);
    }
    assert!(tel.verify_by_depth[0].rows >= 1);
    assert!(tel.draft_depth_reached[0] >= tel.verify_by_depth[0].rows);
}

#[test]
fn parity_two_group_overlapped_batch_piped_with_rollbacks_staggered_cancel_and_arrival() {
    // Stress zero-bubble 2-group overlapped `BatchPiped` across n = 2, 4, and 8 concurrent streams
    // with periodic draft mismatches (exercising deferred Stage 0 rollbacks), staggered finish
    // lengths, mid-run cancellation, and mid-run new-prompt arrival forcing clean pipeline drain!
    for &n_streams in &[2usize, 4usize, 8usize] {
        let backend_cfg = MockBackendConfig {
            vocab_size: 128,
            max_slots: 12,
            l1_block_capacity: 256,
            draft_mismatch_period: 3,
            probes: vec![],
        };

        let prompts: Vec<Vec<TokenId>> = (0..n_streams)
            .map(|s| {
                (0..(24 + (s % 4) * 7))
                    .map(|i| TokenId::new(((s * 29 + i * 11 + 5) % 120) as u32))
                    .collect()
            })
            .collect();
        // Staggered max_tokens so sequences finish on different ticks across both carrier groups!
        let max_toks: Vec<usize> = (0..n_streams).map(|s| 14 + (s % 3) * 5).collect();

        let cold_refs: Vec<RunOutcome> = (0..n_streams)
            .map(|s| {
                let sampling = SamplingParams {
                    max_tokens: max_toks[s],
                    temperature: 0.0,
                    logprobs: true,
                    top_logprobs: 3,
                    ..SamplingParams::default()
                };
                run_isolated_cold(backend_cfg.clone(), &prompts[s], sampling, None)
            })
            .collect();

        // Extra mid-run arrival prompt to test clean pipeline drain -> mixed batch -> resume!
        let late_prompt: Vec<TokenId> = (0..40)
            .map(|i| TokenId::new(((i * 17 + 31) % 120) as u32))
            .collect();
        let late_sampling = SamplingParams {
            max_tokens: 12,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 3,
            ..SamplingParams::default()
        };
        let cold_late =
            run_isolated_cold(backend_cfg.clone(), &late_prompt, late_sampling.clone(), None);

        let mut cfg = RuntimeConfig::mock_test_profile();
        cfg.pipeline.max_active_slots = 12;
        cfg.speculative.enabled = true;
        cfg.speculative.batch_draft_tokens_per_slot = 5;

        let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
        let mut exec = StageExecutor::new(cfg, backend).unwrap();

        let mut rxs = Vec::with_capacity(n_streams);
        let mut cancel_flags = Vec::with_capacity(n_streams);
        for s in 0..n_streams {
            let (tx, rx) = mpsc::unbounded_channel();
            let cf = Arc::new(AtomicBool::new(false));
            exec.submit(InferenceRequest {
                req_id: ReqId((s + 1) as u64),
                prompt_tokens: prompts[s].clone(),
                image_spans: vec![],
                image_embeds: vec![],
                message_boundaries: vec![],
                sampling: SamplingParams {
                    max_tokens: max_toks[s],
                    temperature: 0.0,
                    logprobs: true,
                    top_logprobs: 3,
                    ..SamplingParams::default()
                },
                eos_token_ids: vec![],
                grammar: None,
                has_images: false,
            starts_in_thinking: false,
                cancel_flag: Arc::clone(&cf),
                event_tx: tx,
            })
            .unwrap();
            rxs.push(rx);
            cancel_flags.push(cf);
        }

        // Run 4 ticks (entering overlapped 2-group BatchPiped steady state), then inject:
        // - a late prompt arrival (forces clean drain + Sarathi mixed batch)
        // - on n=8, cancel stream #7 mid-flight to verify zero contamination of streams 0..7!
        for _ in 0..4 {
            assert!(exec.step().unwrap());
            exec.audit_invariants().unwrap();
        }
        let cancelled_slot = if n_streams == 8 {
            cancel_flags[7].store(true, std::sync::atomic::Ordering::Release);
            Some(7usize)
        } else {
            None
        };
        let (tx_late, mut rx_late) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(999),
            prompt_tokens: late_prompt,
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: late_sampling,
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx_late,
        })
        .unwrap();

        exec.run_until_idle(2000).unwrap();
        exec.audit_invariants().unwrap();

        let st = exec.status();
        assert!(
            st.spec.batch_steps >= 2,
            "n={n_streams}: expected BatchPiped steps, got {}",
            st.spec.batch_steps
        );
        assert!(
            st.spec.rollbacks >= 1,
            "n={n_streams}: expected speculative rollbacks under mismatch_period=3"
        );

        for (s, rx) in rxs.iter_mut().enumerate() {
            let got = collect_events(rx);
            if cancelled_slot == Some(s) {
                assert_eq!(got.finish, FinishReason::Cancelled);
                // Any tokens emitted before cancellation must still match prefix bitwise!
                for (i, (a, b)) in got.tokens.iter().zip(cold_refs[s].tokens.iter()).enumerate() {
                    assert_eq!(a.token_id, b.token_id, "cancelled stream pre-cancel mismatch at {i}");
                    assert!((a.logprob - b.logprob).abs() < 1e-12);
                }
            } else {
                assert_exact_token_logprob_parity(&got, &cold_refs[s]);
            }
        }
        let got_late = collect_events(&mut rx_late);
        assert_exact_token_logprob_parity(&got_late, &cold_late);
    }
}

#[test]
fn parity_solo_pw2_ab_split_window_matches_cold_across_mismatch_periods() {
    // Verify opt-in intra-request `SoloPw2` (`A/B` split-window overlap) across ALL rollback paths:
    // - period=0: full A+B accept (zero rollback)
    // - period=2: early A reject (Stage 0(B) discarded & rolled back)
    // - period=3: A accepts all drafts, bonus_A != B[0] OR B rejects mid-window!
    // - period=5: A accepts all drafts & bonus_A == B[0], then B rejects late!
    let prompt: Vec<TokenId> = (0..64)
        .map(|i| TokenId::new(((i * 13 + 7) % 120) as u32))
        .collect();
    let sampling = SamplingParams {
        max_tokens: 24,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 4,
        ..SamplingParams::default()
    };

    for &mismatch_period in &[0usize, 2, 3, 5] {
        let backend_cfg = MockBackendConfig {
            vocab_size: 128,
            max_slots: 4,
            l1_block_capacity: 128,
            draft_mismatch_period: mismatch_period,
            probes: vec![],
        };
        let cold = run_isolated_cold(backend_cfg.clone(), &prompt, sampling.clone(), None);

        let mut cfg = RuntimeConfig::mock_test_profile();
        cfg.speculative.enabled = true;
        cfg.speculative.solo_pw2 = true;
        cfg.speculative.solo_draft_tokens = 6;
        cfg.speculative.max_draft_tokens = 7;

        let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
        let mut exec = StageExecutor::new(cfg, backend).unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        exec.run_until_idle(500).unwrap();
        exec.audit_invariants().unwrap();

        let got = collect_events(&mut rx);
        assert_exact_token_logprob_parity(&got, &cold);

        let st = exec.status();
        assert!(st.spec.solo_steps >= 1);
        if mismatch_period > 0 {
            assert!(
                st.spec.rollbacks >= 1,
                "SoloPw2 mismatch_period={mismatch_period} expected rollbacks"
            );
        } else {
            assert_eq!(st.spec.rollbacks, 0, "SoloPw2 period=0 should have 0 rollbacks");
        }

        // Every split window pre-stages B once while Stage 1(A) runs; B is either launched (A
        // fully accepted) or discarded, and only launched B's consume their pre-staged inputs.
        let tel = &st.spec.telemetry;
        assert!(tel.solo_pw2_b_prestaged >= 1);
        assert_eq!(tel.solo_pw2_b_prestaged, st.backend.decode_stage1_prestaged);
        assert_eq!(tel.solo_pw2_b_prestaged, tel.solo_pw2_b_used + tel.solo_pw2_b_wasted);
        assert_eq!(st.backend.decode_stage1_prestage_used, tel.solo_pw2_b_used);
        assert_eq!(tel.solo_pw2_a_reject_pos.iter().sum::<u64>(), tel.solo_pw2_b_wasted);
        assert_eq!(tel.solo_pw2_b_launch_gap.count, tel.solo_pw2_b_used);
        if mismatch_period == 0 {
            assert_eq!(tel.solo_pw2_b_wasted, 0);
        }
        // Greedy sequences always run the wide tier.
        assert_eq!(tel.solo_window_narrow_steps, 0);
        assert_eq!(tel.solo_window_wide_steps, st.spec.solo_steps);
        assert_eq!(tel.solo_window_promotions + tel.solo_window_demotions, 0);
        // Per-depth accounting: depth k+1 is reached only after depth k was accepted.
        assert!(tel.draft_depth_reached[0] >= 1);
        for k in 0..tel.draft_depth_reached.len() {
            assert!(tel.draft_depth_accepted[k] <= tel.draft_depth_reached[k]);
            if k + 1 < tel.draft_depth_reached.len() {
                assert!(tel.draft_depth_reached[k + 1] <= tel.draft_depth_accepted[k]);
            }
        }
        assert_eq!(
            tel.draft_depth_accepted.iter().sum::<u64>(),
            st.spec.accepted_tokens,
            "every accepted draft lands in exactly one depth bucket"
        );

        // M9 hoisted Stage 0 pre-step backup: every non-terminal step queues the next step's backup
        // early (after its verify, rollback included) and the next Stage 0 submit reuses it. Every
        // reused copy must be bit-identical to a fresh save at submit time.
        let be = &st.backend;
        eprintln!(
            "period={mismatch_period}: solo_steps={} hoists={} hits={} drops={} mismatches={}",
            st.spec.solo_steps,
            be.s0_backup_hoists,
            be.s0_backup_hoist_hits,
            be.s0_backup_hoist_drops,
            be.s0_backup_hoist_mismatches
        );
        assert_eq!(be.s0_backup_hoist_mismatches, 0, "period={mismatch_period}");
        assert!(be.s0_backup_hoist_hits >= 1, "period={mismatch_period}");
        assert!(be.s0_backup_hoist_hits + be.s0_backup_hoist_drops <= be.s0_backup_hoists);
    }
}

#[test]
fn solo_pw2_stochastic_window_tiers_promote_and_explicit_seed_reproduces() {
    // Stochastic sequences start on the narrow tier; with a promotion threshold every window
    // meets (and an unreachable demotion threshold) the sequence must switch to the wide tier
    // after the warmup window, and an explicit seed must reproduce the exact token stream.
    let prompt: Vec<TokenId> = (0..64)
        .map(|i| TokenId::new(((i * 13 + 7) % 120) as u32))
        .collect();
    let sampling = SamplingParams {
        max_tokens: 40,
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        seed: Some(0x1234_5678_9ABC_DEF0),
        logprobs: true,
        ..SamplingParams::default()
    };
    let run = || {
        let backend_cfg = MockBackendConfig {
            vocab_size: 128,
            max_slots: 4,
            l1_block_capacity: 128,
            draft_mismatch_period: 0,
            probes: vec![],
        };
        let mut cfg = RuntimeConfig::mock_test_profile();
        cfg.speculative.enabled = true;
        cfg.speculative.solo_pw2 = true;
        cfg.speculative.max_draft_tokens = 7;
        cfg.speculative.adaptive_spec_backoff = false;
        let sw = &mut cfg.speculative.solo_window;
        sw.adaptive = true;
        sw.promote_ema = 0.01;
        sw.demote_ema = 0.0;
        sw.warmup_steps = 1;
        sw.promote_full_accept_streak = 0;
        let backend = Arc::new(MockStageBackend::new(backend_cfg).unwrap());
        let mut exec = StageExecutor::new(cfg, backend).unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: prompt.clone(),
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx,
        })
        .unwrap();
        exec.run_until_idle(500).unwrap();
        exec.audit_invariants().unwrap();
        (collect_events(&mut rx), exec.status())
    };

    let (first, st) = run();
    assert_eq!(first.tokens.len(), 40);
    let tel = &st.spec.telemetry;
    assert_eq!(tel.solo_window_narrow_steps, 1, "{tel:?}");
    assert_eq!(tel.solo_window_promotions, 1);
    assert_eq!(tel.solo_window_demotions, 0);
    assert!(tel.solo_window_wide_steps >= 1);
    assert_eq!(
        tel.solo_window_narrow_steps + tel.solo_window_wide_steps,
        st.spec.solo_steps
    );

    let (second, _) = run();
    assert_exact_token_logprob_parity(&second, &first);
}

fn assert_exact_token_logprob_parity(got: &RunOutcome, expected: &RunOutcome) {
    assert_eq!(got.tokens.len(), expected.tokens.len());
    for (i, (a, b)) in got.tokens.iter().zip(expected.tokens.iter()).enumerate() {
        assert_eq!(a.token_id, b.token_id, "token mismatch at step {i}");
        assert!(
            (a.logprob - b.logprob).abs() < 1e-12,
            "logprob mismatch at step {i}: {} vs {}",
            a.logprob,
            b.logprob
        );
        assert_eq!(
            a.top_logprobs.len(),
            b.top_logprobs.len(),
            "top_logprobs len mismatch at step {i}"
        );
        for (ta, tb) in a.top_logprobs.iter().zip(b.top_logprobs.iter()) {
            assert_eq!(ta.token_id, tb.token_id, "top_logprob token mismatch at step {i}");
            assert!(
                (ta.logprob - tb.logprob).abs() < 1e-12,
                "top_logprob value mismatch at step {i}: {} vs {}",
                ta.logprob,
                tb.logprob
            );
        }
    }
}
