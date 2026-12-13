use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use clap::Args;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use vegart_cache::CacheTier;
use vegart_core::sampling::{SamplingParams, TokenLogprob};
use vegart_core::{ReqId, Result, RuntimeConfig, TokenId, VegaError};
use vegart_hip::{MockBackendConfig, MockClassificationProbe, MockStageBackend};
use vegart_runtime::{FinishReason, InferenceRequest, SequenceEvent, StageExecutor, VegaEngine};
use vegart_server::{
    AppState, ChatTemplateEngine, LlguidanceFactory, MetricsHistory, VegaTokenizer, build_router,
};

/// Hard ceiling from `AGENTS.md`: never certify parity above `1e-3`.
const MAX_ALLOWED_PARITY_TOL: f64 = 1e-3;

#[derive(Debug, Args)]
pub(crate) struct ParityArgs {
    /// Run the live HTTP 5-path parity gate against a running OpenAI-compatible server.
    #[arg(long)]
    pub base_url: Option<String>,

    /// Known-good baseline OpenAI-compatible server URL to verify `--base-url` against.
    #[arg(long)]
    pub baseline_url: Option<String>,

    /// Path to a saved golden baseline JSON file captured from a known-good baseline server.
    #[arg(long)]
    pub baseline_file: Option<PathBuf>,

    /// Record a golden baseline JSON file from `--base-url` (validating schema, logprobs,
    /// classification sharpness, and cache hits while recording).
    #[arg(long)]
    pub record_baseline: Option<PathBuf>,

    /// Unique prefix for the cold prefill probe. Recorded with the baseline and reused on replay.
    #[arg(long, conflicts_with = "baseline_file")]
    pub long_prompt_tag: Option<String>,

    /// Optional API key for `--base-url` (and `--baseline-url` if `--baseline-api-key` is omitted).
    #[arg(long, env = "VEGART_API_KEY")]
    pub api_key: Option<String>,

    /// Optional API key specifically for `--baseline-url`.
    #[arg(long)]
    pub baseline_api_key: Option<String>,

    /// Model name to send to `--base-url`.
    #[arg(long, default_value = "qwen3.8-flash-next")]
    pub model: String,

    /// Maximum tolerated absolute logprob difference `|dp|` (must be finite and `<= 1e-3`).
    #[arg(long, default_value_t = 1e-3)]
    pub max_logprob_diff: f64,

    /// Output machine-readable JSON report.
    #[arg(long)]
    pub json: bool,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct PathCheckResult {
    pub(crate) path_id: String,
    pub(crate) description: String,
    pub(crate) passed: bool,
    pub(crate) max_logprob_diff: f64,
    pub(crate) detail: String,
    pub(crate) elapsed_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ParityReport {
    pub(crate) mode: String,
    pub(crate) all_passed: bool,
    pub(crate) checks: Vec<PathCheckResult>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LiveBaselineBundle {
    #[serde(default)]
    long_prompt_tag: Option<String>,
    short_prompt: serde_json::Value,
    long_prompt: serde_json::Value,
    cache_cold_b: serde_json::Value,
    cache_cold_c: serde_json::Value,
    structured_json: serde_json::Value,
    cls_perm_a: serde_json::Value,
    cls_perm_b: serde_json::Value,
    solo_batch_refs: Vec<serde_json::Value>,
}

pub(crate) async fn run(args: ParityArgs) -> Result<()> {
    if !args.max_logprob_diff.is_finite()
        || args.max_logprob_diff < 0.0
        || args.max_logprob_diff > MAX_ALLOWED_PARITY_TOL
    {
        return Err(VegaError::InvalidConfig(format!(
            "max_logprob_diff={} must be finite and within [0.0, {MAX_ALLOWED_PARITY_TOL}] per AGENTS.md parity gate",
            args.max_logprob_diff
        )));
    }

    let report = match &args.base_url {
        Some(url) => run_live_http_parity(url, &args).await?,
        None => run_in_process_mock_parity(&args).await?,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!("=== VegaRT 5-Path Parity Gate ({}) ===", report.mode);
        for c in &report.checks {
            let mark = if c.passed { "PASS" } else { "FAIL" };
            println!(
                "  [{mark}] Path {}: {} | max_dp={:.3e} | {:.1} ms | {}",
                c.path_id, c.description, c.max_logprob_diff, c.elapsed_ms, c.detail
            );
        }
        println!(
            "Overall Parity Gate: {}",
            if report.all_passed { "PASSED" } else { "FAILED" }
        );
    }

    if !report.all_passed {
        return Err(VegaError::Internal(
            "mandatory 5-path parity gate FAILED".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct CollectedSeq {
    tokens: Vec<(TokenId, f64, Vec<TokenLogprob>)>,
    tier: CacheTier,
    cached_prefix_tokens: usize,
    warm_taps: bool,
}

fn collect_strict(
    rx: &mut mpsc::UnboundedReceiver<SequenceEvent>,
    expected_len: Option<usize>,
) -> Result<CollectedSeq> {
    let mut tokens = Vec::new();
    let mut finished = false;
    let mut tier = CacheTier::Miss;
    let mut cached_prefix_tokens = 0usize;
    let mut warm_taps = false;

    while let Ok(ev) = rx.try_recv() {
        match ev {
            SequenceEvent::Token(t) => {
                if !t.logprob.is_finite() {
                    return Err(VegaError::Internal(format!(
                        "non-finite logprob {} at position {}",
                        t.logprob, t.position
                    )));
                }
                for tlp in &t.top_logprobs {
                    if !tlp.logprob.is_finite() || !tlp.prob.is_finite() {
                        return Err(VegaError::Internal(format!(
                            "non-finite top_logprob for token {}",
                            tlp.token_id
                        )));
                    }
                }
                tokens.push((t.token_id, t.logprob, t.top_logprobs));
            }
            SequenceEvent::Finished {
                reason,
                cache_tier,
                cached_prefix_tokens: ct,
                warm_taps_restored,
                completion_tokens,
                ..
            } => {
                if reason == FinishReason::Cancelled {
                    return Err(VegaError::Internal(
                        "parity sequence terminated with FinishReason::Cancelled".into(),
                    ));
                }
                if completion_tokens != tokens.len() {
                    return Err(VegaError::Internal(format!(
                        "reported completion_tokens ({completion_tokens}) != received token events ({})",
                        tokens.len()
                    )));
                }
                finished = true;
                tier = cache_tier;
                cached_prefix_tokens = ct;
                warm_taps = warm_taps_restored;
            }
            SequenceEvent::Error(e) => {
                return Err(VegaError::Internal(format!(
                    "parity sequence emitted error: {e}"
                )));
            }
        }
    }

    if !finished {
        return Err(VegaError::Internal(
            "parity sequence missing terminal SequenceEvent::Finished".into(),
        ));
    }
    if tokens.is_empty() {
        return Err(VegaError::Internal(
            "parity sequence produced 0 tokens".into(),
        ));
    }
    if let Some(exp) = expected_len {
        if tokens.len() != exp {
            return Err(VegaError::Internal(format!(
                "parity sequence produced {} tokens, expected {exp}",
                tokens.len()
            )));
        }
    }

    Ok(CollectedSeq {
        tokens,
        tier,
        cached_prefix_tokens,
        warm_taps,
    })
}

async fn run_in_process_mock_parity(args: &ParityArgs) -> Result<ParityReport> {
    let mut checks = Vec::new();
    let tokenizer = Arc::new(VegaTokenizer::mock_byte_bpe()?);
    let vocab = tokenizer.vocab_size();

    // Independent unchunked, non-speculative cold reference runner
    let run_cold = |bcfg: MockBackendConfig,
                    prompt: &[TokenId],
                    sampling: SamplingParams,
                    unchunked: bool|
     -> Result<CollectedSeq> {
        let mut cfg = RuntimeConfig::mock_test_profile();
        cfg.speculative.enabled = false;
        if unchunked {
            let full = prompt.len().max(4096);
            cfg.scheduler.prefill_chunk_budget_idle = full;
            cfg.scheduler.prefill_chunk_budget_decoding = full;
            cfg.scheduler.max_batch_tokens = full;
        }
        let backend = Arc::new(MockStageBackend::new(bcfg)?);
        let mut exec = StageExecutor::new(cfg, backend)?;
        let (tx, mut rx) = mpsc::unbounded_channel();
        let expected_len = sampling.max_tokens;
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: prompt.to_vec(),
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
        })?;
        exec.run_until_idle(2000)?;
        exec.audit_invariants()?;
        if unchunked && exec.status().backend.prefill_sweeps != 1 {
            return Err(VegaError::Internal(format!(
                "expected single unchunked cold prefill sweep, got {}",
                exec.status().backend.prefill_sweeps
            )));
        }
        collect_strict(&mut rx, Some(expected_len))
    };

    let base_bcfg = MockBackendConfig {
        vocab_size: vocab,
        max_slots: 8,
        l1_block_capacity: 256,
        draft_mismatch_period: 3,
        probes: vec![],
    };
    let sampling = SamplingParams {
        max_tokens: 12,
        temperature: 0.0,
        logprobs: true,
        top_logprobs: 3,
        ..SamplingParams::default()
    };

    // Path (a): Short prompt (< 256 tokens) speculative + rollback vs unchunked cold
    {
        let t0 = Instant::now();
        let prompt: Vec<TokenId> = (1..=96).map(|i| TokenId::new(i % 200)).collect();
        let cold = run_cold(base_bcfg.clone(), &prompt, sampling.clone(), true)?;
        let backend = Arc::new(MockStageBackend::new(base_bcfg.clone())?);
        let mut exec = StageExecutor::new(RuntimeConfig::mock_test_profile(), backend)?;
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(1),
            prompt_tokens: prompt,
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
        })?;
        exec.run_until_idle(1000)?;
        exec.audit_invariants()?;
        let got = collect_strict(&mut rx, Some(sampling.max_tokens))?;
        let (ok, dp) = compare_collected(&got, &cold, args.max_logprob_diff);
        let rollbacks = exec.status().spec.rollbacks;
        checks.push(PathCheckResult {
            path_id: "(a)".into(),
            description: "Short prompt (<256 tok) spec+rollback vs cold".into(),
            passed: ok && rollbacks > 0,
            max_logprob_diff: dp,
            detail: format!("{} tokens verified (rollbacks={rollbacks})", got.tokens.len()),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Path (b): Long prompt (>= 2,048 tokens) chunked prefill vs INDEPENDENT single-pass unchunked cold!
    {
        let t0 = Instant::now();
        let prompt: Vec<TokenId> = (0..2_080).map(|i| TokenId::new((i * 17 + 3) % 200)).collect();
        let cold = run_cold(base_bcfg.clone(), &prompt, sampling.clone(), true)?;
        let mut chunked_cfg = RuntimeConfig::mock_test_profile();
        chunked_cfg.scheduler.prefill_chunk_budget_idle = 512;
        chunked_cfg.scheduler.prefill_chunk_budget_decoding = 512;
        let backend = Arc::new(MockStageBackend::new(base_bcfg.clone())?);
        let mut exec = StageExecutor::new(chunked_cfg, backend)?;
        let (tx, mut rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(2),
            prompt_tokens: prompt,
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
        })?;
        exec.run_until_idle(2000)?;
        exec.audit_invariants()?;
        let got = collect_strict(&mut rx, Some(sampling.max_tokens))?;
        let chunks = exec.status().backend.prefill_sweeps;
        let (ok, dp) = compare_collected(&got, &cold, args.max_logprob_diff);
        checks.push(PathCheckResult {
            path_id: "(b)".into(),
            description: "Long prompt (>=2,048 tok) chunked prefill vs unchunked cold".into(),
            passed: ok && chunks >= 4,
            max_logprob_diff: dp,
            detail: format!(
                "2,080 prompt tok ({chunks} chunks vs 1 unchunked ref), {} decode verified",
                got.tokens.len()
            ),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Path (c): L1 CoW + L2 RAM + L3 NVMe restart — proving EXACT fork offset (140) on every tier!
    {
        let t0 = Instant::now();
        let l3_dir = tempfile::tempdir()?;
        let fork_offset = 140usize;
        let shared: Vec<TokenId> = (1..=fork_offset as u32)
            .map(|i| TokenId::new(i % 200))
            .collect();
        let mut pa = shared.clone();
        pa.extend((10..50).map(TokenId::new));
        let mut pb = shared.clone();
        pb.extend((60..100).map(TokenId::new));
        // Distinct suffixes for L1, L2, and L3 restart probes so EVERY tier restores the exact 140-token fork point!
        let mut pc_l1 = shared.clone();
        pc_l1.extend((110..145).map(TokenId::new));
        let mut pc_l2 = shared.clone();
        pc_l2.extend((150..185).map(TokenId::new));
        let mut pc_l3 = shared.clone();
        pc_l3.extend((160..195).map(TokenId::new));

        let cold_l1 = run_cold(base_bcfg.clone(), &pc_l1, sampling.clone(), true)?;
        let cold_l2 = run_cold(base_bcfg.clone(), &pc_l2, sampling.clone(), true)?;
        let cold_l3 = run_cold(base_bcfg.clone(), &pc_l3, sampling.clone(), true)?;

        let mut cfg = RuntimeConfig::mock_test_profile();
        cfg.cache.l3_nvme_dir = Some(l3_dir.path().to_path_buf());

        let mut max_dp = 0.0f64;
        let mut all_ok = true;
        {
            let backend = Arc::new(MockStageBackend::new(base_bcfg.clone())?);
            let mut exec = StageExecutor::new(cfg.clone(), backend)?;
            for (idx, p) in [&pa, &pb].iter().enumerate() {
                let (tx, mut rx) = mpsc::unbounded_channel();
                exec.submit(InferenceRequest {
                    req_id: ReqId(idx as u64 + 1),
                    prompt_tokens: (*p).clone(),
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
                })?;
                exec.run_until_idle(500)?;
                let _ = collect_strict(&mut rx, Some(sampling.max_tokens))?;
            }

            // L1 hit at exact fork point 140
            let (tx1, mut rx1) = mpsc::unbounded_channel();
            exec.submit(InferenceRequest {
                req_id: ReqId(3),
                prompt_tokens: pc_l1,
                image_spans: vec![],
                image_embeds: vec![],
                message_boundaries: vec![],
                sampling: sampling.clone(),
                eos_token_ids: vec![],
                grammar: None,
                has_images: false,
            starts_in_thinking: false,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                event_tx: tx1,
            })?;
            exec.run_until_idle(500)?;
            let got1 = collect_strict(&mut rx1, Some(sampling.max_tokens))?;
            let (ok1, dp1) = compare_collected(&got1, &cold_l1, args.max_logprob_diff);
            all_ok &= ok1
                && got1.tier == CacheTier::L1VramAndL2Gdn
                && got1.cached_prefix_tokens == fork_offset
                && got1.warm_taps;
            max_dp = max_dp.max(dp1);

            // L2 hit at exact fork point 140 after spilling all L1 blocks
            let b = Arc::clone(exec.backend());
            exec.hicache_mut().spill_all_radix_l1_to_l2(b.as_ref())?;
            let (tx2, mut rx2) = mpsc::unbounded_channel();
            exec.submit(InferenceRequest {
                req_id: ReqId(4),
                prompt_tokens: pc_l2,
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
            })?;
            exec.run_until_idle(500)?;
            let got2 = collect_strict(&mut rx2, Some(sampling.max_tokens))?;
            let (ok2, dp2) = compare_collected(&got2, &cold_l2, args.max_logprob_diff);
            all_ok &= ok2
                && got2.tier == CacheTier::L2RamFull
                && got2.cached_prefix_tokens == fork_offset
                && got2.warm_taps;
            max_dp = max_dp.max(dp2);
        }

        // L3 cross-restart restore at exact fork point 140
        let backend_r = Arc::new(MockStageBackend::new(base_bcfg.clone())?);
        let mut exec_r = StageExecutor::new(cfg, backend_r)?;
        let (tx3, mut rx3) = mpsc::unbounded_channel();
        exec_r.submit(InferenceRequest {
            req_id: ReqId(5),
            prompt_tokens: pc_l3,
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling: sampling.clone(),
            eos_token_ids: vec![],
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_tx: tx3,
        })?;
        exec_r.run_until_idle(500)?;
        exec_r.audit_invariants()?;
        let got3 = collect_strict(&mut rx3, Some(sampling.max_tokens))?;
        let (ok3, dp3) = compare_collected(&got3, &cold_l3, args.max_logprob_diff);
        all_ok &= ok3
            && got3.tier == CacheTier::L3Nvme
            && got3.cached_prefix_tokens == fork_offset
            && got3.warm_taps;
        max_dp = max_dp.max(dp3);

        checks.push(PathCheckResult {
            path_id: "(c)".into(),
            description: "L1 CoW + L2 RAM + L3 NVMe restart + exact fork-point restore".into(),
            passed: all_ok,
            max_logprob_diff: max_dp,
            detail: format!(
                "L1/L2/L3 all restored exact fork_offset={fork_offset} with warm taps vs cold"
            ),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Path (d): Real strict `llguidance` JSON schema + `max_tokens=1` sharp classification
    // varying BOTH correct label (A, B, C, D) AND option position (first, middle, last)!
    {
        let t0 = Instant::now();
        let template = Arc::new(ChatTemplateEngine::qwen_default());
        let grammar_factory = Arc::new(LlguidanceFactory::from_tokenizer(&tokenizer)?);

        let cls_cases = [
            ("Question: pick A. Options: A, B, C, D. Answer:", "A"),
            ("Question: pick A. Options: D, C, B, A. Answer:", "A"),
            ("Question: pick B. Options: A, B, C, D. Answer:", "B"),
            ("Question: pick B. Options: D, C, B, A. Answer:", "B"),
            ("Question: pick C. Options: B, A, C, D. Answer:", "C"),
            ("Question: pick D. Options: A, B, C, D. Answer:", "D"),
            ("Question: pick D. Options: D, A, B, C. Answer:", "D"),
        ];
        let mut probes = Vec::new();
        for &(prompt_str, label) in &cls_cases {
            let p_ids = tokenizer.encode(prompt_str, false)?;
            let win_tok = tokenizer.encode(label, false)?[0];
            probes.push(MockClassificationProbe {
                suffix_tokens: p_ids,
                winning_token: win_tok,
                winning_logit: 16.0,
            });
        }

        let backend = Arc::new(MockStageBackend::new(MockBackendConfig {
            vocab_size: vocab,
            max_slots: 4,
            l1_block_capacity: 128,
            draft_mismatch_period: 3,
            probes,
        })?);
        let engine = VegaEngine::spawn(RuntimeConfig::mock_test_profile(), backend)?;
        let state = AppState {
            engine: engine.handle(),
            tokenizer: Arc::clone(&tokenizer),
            template,
            grammar_factory,
            api_key: None,
            history: MetricsHistory::spawn(engine.handle()),
        };
        state.validate()?;
        let app = build_router(state, false, 8 * 1024 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Strict JSON schema via llguidance: verify exact schema keys, no extra fields, finite logprobs!
        let j_resp: serde_json::Value = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&serde_json::json!({
                "messages": [{"role": "user", "content": "Return JSON"}],
                "max_tokens": 48,
                "temperature": 0.0,
                "logprobs": true,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "verdict",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "properties": { "verdict": { "type": "string", "enum": ["pass", "fail"] } },
                            "required": ["verdict"],
                            "additionalProperties": false
                        }
                    }
                }
            }))
            .send()
            .await
            .map_err(|e| VegaError::Internal(e.to_string()))?
            .json()
            .await
            .map_err(|e| VegaError::Internal(e.to_string()))?;

        let content = j_resp["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        let finish_ok = j_resp["choices"][0]["finish_reason"].as_str() == Some("stop");
        let lps_ok = has_valid_chat_logprobs(&j_resp);
        let json_valid = finish_ok
            && lps_ok
            && validate_single_enum_json(content, "verdict", &["pass", "fail"]).is_ok();

        // Multi-label, multi-position `max_tokens=1` + `logprobs` classification probes
        let mut min_win_prob = 1.0f64;
        let mut max_alt_prob = 0.0f64;
        let mut cls_ok = true;
        for &(prompt_str, expected_label) in &cls_cases {
            let r: serde_json::Value = client
                .post(format!("{base}/v1/completions"))
                .json(&serde_json::json!({
                    "prompt": prompt_str,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": 4
                }))
                .send()
                .await
                .map_err(|e| VegaError::Internal(e.to_string()))?
                .json()
                .await
                .map_err(|e| VegaError::Internal(e.to_string()))?;
            let txt = r["choices"][0]["text"].as_str().unwrap_or("");
            let lp = r["choices"][0]["logprobs"]["token_logprobs"][0]
                .as_f64()
                .unwrap_or(f64::NAN);
            if !lp.is_finite() {
                cls_ok = false;
                continue;
            }
            let prob = lp.exp();
            min_win_prob = min_win_prob.min(prob);
            if txt != expected_label || prob <= 0.95 {
                cls_ok = false;
            }
            // Verify alternative top_logprobs are finite and strictly suppressed (< 0.05)
            if let Some(top_map) = r["choices"][0]["logprobs"]["top_logprobs"][0].as_object() {
                if top_map.len() < 2 {
                    cls_ok = false;
                }
                for (tok_s, v) in top_map {
                    let alp = v.as_f64().unwrap_or(f64::NAN);
                    if !alp.is_finite() {
                        cls_ok = false;
                    } else if tok_s != expected_label {
                        let ap = alp.exp();
                        max_alt_prob = max_alt_prob.max(ap);
                        if ap >= 0.05 {
                            cls_ok = false;
                        }
                    }
                }
            } else {
                cls_ok = false;
            }
        }

        engine.handle().shutdown().await;
        checks.push(PathCheckResult {
            path_id: "(d)".into(),
            description: "Strict llguidance JSON schema + multi-label/position classification".into(),
            passed: json_valid && cls_ok,
            max_logprob_diff: 0.0,
            detail: format!(
                "json_valid={json_valid}, cases={}, min_win_prob={min_win_prob:.4}, max_alt_prob={max_alt_prob:.5}",
                cls_cases.len()
            ),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Path (e): 8x concurrent multi-slot batch decode + coalesced multi-prompt prefill
    {
        let t0 = Instant::now();
        let shared: Vec<TokenId> = (1..=70).map(TokenId::new).collect();
        let mut prompts = Vec::new();
        for s in 0..8u32 {
            let mut p = if s < 4 { shared.clone() } else { Vec::new() };
            p.extend((0..50).map(|j| TokenId::new(((s + 1) * 23 + j * 5) % 200)));
            prompts.push(p);
        }
        let cold_refs: Vec<CollectedSeq> = prompts
            .iter()
            .map(|p| run_cold(base_bcfg.clone(), p, sampling.clone(), true))
            .collect::<Result<Vec<_>>>()?;

        let backend = Arc::new(MockStageBackend::new(base_bcfg)?);
        let mut exec = StageExecutor::new(RuntimeConfig::mock_test_profile(), backend)?;
        let mut rxs = Vec::new();
        for (i, p) in prompts.into_iter().enumerate() {
            let (tx, rx) = mpsc::unbounded_channel();
            exec.submit(InferenceRequest {
                req_id: ReqId(i as u64 + 1),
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
            })?;
            rxs.push(rx);
        }
        exec.run_until_idle(2000)?;
        exec.audit_invariants()?;

        let mut all_ok = true;
        let mut max_dp = 0.0f64;
        for (rx, cold) in rxs.iter_mut().zip(cold_refs.iter()) {
            let got = collect_strict(rx, Some(sampling.max_tokens))?;
            let (ok, dp) = compare_collected(&got, cold, args.max_logprob_diff);
            all_ok &= ok;
            max_dp = max_dp.max(dp);
        }
        let st = exec.status();
        all_ok &= st.backend.coalesced_multi_prompt_sweeps > 0 && st.spec.batch_steps > 0;
        checks.push(PathCheckResult {
            path_id: "(e)".into(),
            description: "8x concurrent batch decode + coalesced prefill isolation".into(),
            passed: all_ok,
            max_logprob_diff: max_dp,
            detail: format!(
                "coalesced_sweeps={}, batch_steps={}",
                st.backend.coalesced_multi_prompt_sweeps, st.spec.batch_steps
            ),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let all_passed = checks.iter().all(|c| c.passed);
    Ok(ParityReport {
        mode: "in-process-mock".into(),
        all_passed,
        checks,
    })
}

async fn run_live_http_parity(base_url: &str, args: &ParityArgs) -> Result<ParityReport> {
    let base = base_url.trim_end_matches('/').to_string();
    let client = reqwest::Client::new();

    // AGENTS.md P0 gate: live parity MUST verify against a known-good baseline (`--baseline-url`
    // or `--baseline-file`) unless explicitly recording a new baseline via `--record-baseline`.
    let baseline: Option<LiveBaselineBundle> = if let Some(bfile) = &args.baseline_file {
        let txt = std::fs::read_to_string(bfile)?;
        let bundle: LiveBaselineBundle = serde_json::from_str(&txt)
            .map_err(|e| VegaError::InvalidConfig(format!("invalid baseline file: {e}")))?;
        Some(bundle)
    } else if let Some(burl) = &args.baseline_url {
        let bkey = args.baseline_api_key.as_ref().or(args.api_key.as_ref());
        Some(capture_live_baseline(
            &client, burl.trim_end_matches('/'), bkey, &args.model, args.long_prompt_tag.clone(),
        ).await?)
    } else if args.record_baseline.is_some() {
        None
    } else {
        return Err(VegaError::InvalidConfig(
            "live HTTP parity gate requires a known-good baseline (`--baseline-url <URL>` or `--baseline-file <PATH>`) or `--record-baseline <PATH>` to capture one first (AGENTS.md)".into(),
        ));
    };

    let status_before = fetch_status_optional(&client, &base, args.api_key.as_ref()).await;
    let mut checks = Vec::new();

    // Standard deterministic probe payloads shared identically by baseline and candidate!
    let p_short = short_prompt_payload(&args.model);
    let long_prompt_tag = baseline.as_ref()
        .and_then(|b| b.long_prompt_tag.clone())
        .or_else(|| args.long_prompt_tag.clone());
    let p_long = long_prompt_payload(&args.model, long_prompt_tag.as_deref());
    let (p_cache_a, p_cache_b, p_cache_c) = cache_fork_payloads(&args.model);
    let p_struct = structured_schema_payload(&args.model);
    let (p_cls_a, p_cls_b) = classification_payloads(&args.model);
    let p_batch = batch_payloads(&args.model);

    // Path (a) Short prompt (< 256 tokens)
    let resp_short = {
        let t0 = Instant::now();
        let r = send_chat(&client, &base, args.api_key.as_ref(), p_short).await?;
        let pt = r["usage"]["prompt_tokens"].as_u64().unwrap_or(u64::MAX);
        let lps_ok = has_valid_chat_logprobs(&r);
        let (ok, dp, detail) = if let Some(ref base_b) = baseline {
            let (m_ok, m_dp) = compare_openai_logprobs(&r, &base_b.short_prompt, args.max_logprob_diff);
            (
                pt < 256 && lps_ok && m_ok,
                m_dp,
                format!("prompt_tokens={pt}, lps_ok={lps_ok}, match_baseline={m_ok}"),
            )
        } else {
            let txt = r["choices"][0]["message"]["content"].as_str().unwrap_or("");
            (
                pt < 256 && lps_ok && !txt.is_empty(),
                0.0,
                format!("recorded baseline: prompt_tokens={pt}, len={} chars", txt.len()),
            )
        };
        checks.push(PathCheckResult {
            path_id: "(a)".into(),
            description: "Live HTTP short prompt (<256 tok) vs baseline".into(),
            passed: ok,
            max_logprob_diff: dp,
            detail,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
        r
    };

    // Path (b) Long prompt (>= 2,048 tokens exercising chunked prefill)
    let resp_long = {
        let t0 = Instant::now();
        let pre_slices = fetch_status_optional(&client, &base, args.api_key.as_ref())
            .await
            .and_then(|s| s["backend"]["prefill_sweeps"].as_u64());
        let r = send_chat(&client, &base, args.api_key.as_ref(), p_long).await?;
        let post_slices = fetch_status_optional(&client, &base, args.api_key.as_ref())
            .await
            .and_then(|s| s["backend"]["prefill_sweeps"].as_u64());
        let chunk_delta = match (pre_slices, post_slices) {
            (Some(a), Some(b)) => Some(b.saturating_sub(a)),
            _ => None,
        };
        let chunked_ok = chunk_delta.is_none_or(|d| d >= 2);
        let pt = r["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        let lps_ok = has_valid_chat_logprobs(&r);
        let (ok, dp, detail) = if let Some(ref base_b) = baseline {
            let (m_ok, m_dp) = compare_openai_logprobs(&r, &base_b.long_prompt, args.max_logprob_diff);
            (
                pt >= 2_048 && lps_ok && chunked_ok && m_ok,
                m_dp,
                format!(
                    "prompt_tokens={pt}, lps_ok={lps_ok}, chunks={chunk_delta:?}, match_baseline={m_ok}"
                ),
            )
        } else {
            (
                pt >= 2_048 && lps_ok && chunked_ok,
                0.0,
                format!("recorded baseline: prompt_tokens={pt}, chunks={chunk_delta:?}"),
            )
        };
        checks.push(PathCheckResult {
            path_id: "(b)".into(),
            description: "Live HTTP long chunked prefill (>=2,048 tok) vs baseline".into(),
            passed: ok,
            max_logprob_diff: dp,
            detail,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
        r
    };

    // Path (c) Cached prefix + fork-point follow-up (MUST prove cached_tokens > 0 + finite logprob parity!)
    let (resp_cache_b, resp_cache_c) = {
        let t0 = Instant::now();
        let _r_a = send_chat(&client, &base, args.api_key.as_ref(), p_cache_a).await?;
        let r_b = send_chat(&client, &base, args.api_key.as_ref(), p_cache_b).await?;
        let r_c = send_chat(&client, &base, args.api_key.as_ref(), p_cache_c).await?;

        let cached_b = r_b["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        let cached_c = r_c["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        let lps_ok = has_valid_chat_logprobs(&r_b) && has_valid_chat_logprobs(&r_c);
        let hit_ok = cached_b > 0 && cached_c > 0;

        let (ok, dp, detail) = if let Some(ref base_b) = baseline {
            let (ok_b, dp_b) = compare_openai_logprobs(&r_b, &base_b.cache_cold_b, args.max_logprob_diff);
            let (ok_c, dp_c) = compare_openai_logprobs(&r_c, &base_b.cache_cold_c, args.max_logprob_diff);
            let dp = dp_b.max(dp_c);
            (
                hit_ok && lps_ok && ok_b && ok_c,
                dp,
                format!(
                    "cached_b={cached_b}, cached_c={cached_c}, fork_match={ok_b}/{ok_c}"
                ),
            )
        } else {
            (
                hit_ok && lps_ok,
                0.0,
                format!("recorded baseline: cached_b={cached_b}, cached_c={cached_c}"),
            )
        };
        checks.push(PathCheckResult {
            path_id: "(c)".into(),
            description: "Live HTTP cached prefix + fork-point follow-up vs cold baseline".into(),
            passed: ok,
            max_logprob_diff: dp,
            detail,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
        (r_b, r_c)
    };

    // Path (d) Strict JSON schema + `max_tokens=1` sharp classification (>95% mass, permutation-invariant)
    let (resp_struct, resp_cls_a, resp_cls_b) = {
        let t0 = Instant::now();
        let r_j = send_chat(&client, &base, args.api_key.as_ref(), p_struct).await?;
        let content = r_j["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        let finish_ok = r_j["choices"][0]["finish_reason"].as_str() == Some("stop");
        let j_lps_ok = has_valid_chat_logprobs(&r_j);
        let schema_ans = validate_single_enum_json(content, "answer", &["yes", "no"]).ok();
        let schema_ok = finish_ok && j_lps_ok && schema_ans.is_some();

        let r_cls_a = send_chat(&client, &base, args.api_key.as_ref(), p_cls_a).await?;
        let r_cls_b = send_chat(&client, &base, args.api_key.as_ref(), p_cls_b).await?;
        let cls_a = extract_single_token_choice(&r_cls_a);
        let cls_b = extract_single_token_choice(&r_cls_b);

        let mut ok = schema_ok;
        let mut max_dp = 0.0f64;
        let cls_detail = match (cls_a, cls_b) {
            (Some((tok_a, prob_a)), Some((tok_b, prob_b))) => {
                let sharp = prob_a > 0.95 && prob_b > 0.95 && tok_a == tok_b;
                ok &= sharp;
                format!("cls_a=({tok_a:?}, p={prob_a:.4}), cls_b=({tok_b:?}, p={prob_b:.4})")
            }
            _ => {
                ok = false;
                "missing or non-finite max_tokens=1 classification logprobs".into()
            }
        };

        if let Some(ref base_b) = baseline {
            let (j_match, j_dp) =
                compare_openai_logprobs(&r_j, &base_b.structured_json, args.max_logprob_diff);
            let (ca_match, ca_dp) =
                compare_openai_logprobs(&r_cls_a, &base_b.cls_perm_a, args.max_logprob_diff);
            let (cb_match, cb_dp) =
                compare_openai_logprobs(&r_cls_b, &base_b.cls_perm_b, args.max_logprob_diff);
            ok &= j_match && ca_match && cb_match;
            max_dp = j_dp.max(ca_dp).max(cb_dp);
        }

        checks.push(PathCheckResult {
            path_id: "(d)".into(),
            description: "Live HTTP strict JSON schema + max_tokens=1 sharp classification".into(),
            passed: ok,
            max_logprob_diff: max_dp,
            detail: format!(
                "schema_ok={schema_ok} (ans={schema_ans:?}), {cls_detail}"
            ),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
        (r_j, r_cls_a, r_cls_b)
    };

    // Path (e) 4x concurrent requests vs isolated solo baseline
    let solo_refs_recorded = {
        let t0 = Instant::now();
        let solo_refs = if let Some(ref base_b) = baseline {
            base_b.solo_batch_refs.clone()
        } else {
            let mut s = Vec::with_capacity(p_batch.len());
            for p in &p_batch {
                s.push(send_chat(&client, &base, args.api_key.as_ref(), p.clone()).await?);
            }
            s
        };

        let mut handles = Vec::new();
        for p in p_batch {
            let c = client.clone();
            let b = base.clone();
            let k = args.api_key.clone();
            handles.push(async move { send_chat(&c, &b, k.as_ref(), p).await });
        }
        let batch_res = futures_join_all(handles).await?;

        let mut all_ok = batch_res.len() == solo_refs.len();
        let mut max_dp = 0.0f64;
        for (s, b) in solo_refs.iter().zip(batch_res.iter()) {
            let (ok, dp) = compare_openai_logprobs(s, b, args.max_logprob_diff);
            all_ok &= ok;
            max_dp = max_dp.max(dp);
        }

        let status_after = fetch_status_optional(&client, &base, args.api_key.as_ref()).await;
        let batch_steps_delta = match (
            status_before.as_ref().and_then(|s| s["spec"]["batch_steps"].as_u64()),
            status_after.as_ref().and_then(|s| s["spec"]["batch_steps"].as_u64()),
        ) {
            (Some(a), Some(b)) => Some(b.saturating_sub(a)),
            _ => None,
        };

        checks.push(PathCheckResult {
            path_id: "(e)".into(),
            description: "Live HTTP 4x concurrent batch vs solo baseline isolation".into(),
            passed: all_ok,
            max_logprob_diff: max_dp,
            detail: format!(
                "4 concurrent requests verified vs solo (batch_steps_delta={batch_steps_delta:?})"
            ),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
        solo_refs
    };

    let all_passed = checks.iter().all(|c| c.passed);

    if let Some(record_path) = &args.record_baseline {
        if all_passed {
            let bundle = LiveBaselineBundle {
                long_prompt_tag,
                short_prompt: resp_short,
                long_prompt: resp_long,
                cache_cold_b: resp_cache_b,
                cache_cold_c: resp_cache_c,
                structured_json: resp_struct,
                cls_perm_a: resp_cls_a,
                cls_perm_b: resp_cls_b,
                solo_batch_refs: solo_refs_recorded,
            };
            std::fs::write(record_path, serde_json::to_vec_pretty(&bundle).unwrap())?;
        }
    }

    Ok(ParityReport {
        mode: format!("live-http({base})"),
        all_passed,
        checks,
    })
}

async fn capture_live_baseline(
    client: &reqwest::Client,
    base: &str,
    api_key: Option<&String>,
    model: &str,
    long_prompt_tag: Option<String>,
) -> Result<LiveBaselineBundle> {
    let short_prompt = send_chat(client, base, api_key, short_prompt_payload(model)).await?;
    let long_prompt = send_chat(client, base, api_key, long_prompt_payload(model, long_prompt_tag.as_deref())).await?;
    let (_, p_cache_b, p_cache_c) = cache_fork_payloads(model);
    let cache_cold_b = send_chat(client, base, api_key, p_cache_b).await?;
    let cache_cold_c = send_chat(client, base, api_key, p_cache_c).await?;
    let structured_json = send_chat(client, base, api_key, structured_schema_payload(model)).await?;
    let (p_cls_a, p_cls_b) = classification_payloads(model);
    let cls_perm_a = send_chat(client, base, api_key, p_cls_a).await?;
    let cls_perm_b = send_chat(client, base, api_key, p_cls_b).await?;
    let mut solo_batch_refs = Vec::new();
    for p in batch_payloads(model) {
        solo_batch_refs.push(send_chat(client, base, api_key, p).await?);
    }
    Ok(LiveBaselineBundle {
        long_prompt_tag,
        short_prompt,
        long_prompt,
        cache_cold_b,
        cache_cold_c,
        structured_json,
        cls_perm_a,
        cls_perm_b,
        solo_batch_refs,
    })
}

fn short_prompt_payload(model: &str) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the exact integer 42."}],
        "max_tokens": 8,
        "temperature": 0.0,
        "logprobs": true,
        "top_logprobs": 3
    })
}

fn long_prompt_payload(model: &str, tag: Option<&str>) -> serde_json::Value {
    let prefix = tag.map(|t| format!("[{t}]\n")).unwrap_or_default();
    let filler = "alpha beta gamma delta epsilon zeta eta theta ".repeat(300);
    serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": format!("{prefix}{filler}\nSummarize in one word.")}],
        "max_tokens": 8,
        "temperature": 0.0,
        "logprobs": true,
        "top_logprobs": 3
    })
}

fn cache_fork_payloads(model: &str) -> (serde_json::Value, serde_json::Value, serde_json::Value) {
    let sys = "Shared prefix parity check context. ".repeat(32);
    let mk = |q: &str| {
        serde_json::json!({
            "model": model,
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": q}
            ],
            "max_tokens": 6,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 3
        })
    };
    (
        mk("What is 2+2?"),
        mk("What is 3+3?"),
        mk("What is 4+4?"),
    )
}

fn structured_schema_payload(model: &str) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "Return JSON with key answer set to yes."}],
        "max_tokens": 32,
        "temperature": 0.0,
        "logprobs": true,
        "top_logprobs": 3,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ans",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": { "answer": { "type": "string", "enum": ["yes", "no"] } },
                    "required": ["answer"],
                    "additionalProperties": false
                }
            }
        }
    })
}

fn classification_payloads(model: &str) -> (serde_json::Value, serde_json::Value) {
    let mk = |opts: &str| {
        serde_json::json!({
            "model": model,
            "messages": [{
                "role": "user",
                "content": format!("Which letter is the second letter of the English alphabet? Reply with a single letter only. Options: {opts}")
            }],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 4
        })
    };
    (mk("A, B, C, D"), mk("D, C, B, A"))
}

fn batch_payloads(model: &str) -> Vec<serde_json::Value> {
    (0..4)
        .map(|i| {
            serde_json::json!({
                "model": model,
                "messages": [{"role": "user", "content": format!("Solo vs batch test prompt #{i}")}],
                "max_tokens": 6,
                "temperature": 0.0,
                "logprobs": true,
                "top_logprobs": 3
            })
        })
        .collect()
}

async fn send_chat(
    client: &reqwest::Client,
    base: &str,
    api_key: Option<&String>,
    payload: serde_json::Value,
) -> Result<serde_json::Value> {
    let mut req = client.post(format!("{base}/v1/chat/completions")).json(&payload);
    if let Some(key) = api_key {
        req = req.header("Authorization", format!("Bearer {key}"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| VegaError::Internal(format!("HTTP error: {e}")))?;
    if !resp.status().is_success() {
        return Err(VegaError::Internal(format!(
            "HTTP status {}: {}",
            resp.status(),
            resp.text().await.unwrap_or_default()
        )));
    }
    resp.json::<serde_json::Value>()
        .await
        .map_err(|e| VegaError::Internal(format!("JSON error: {e}")))
}

async fn fetch_status_optional(
    client: &reqwest::Client,
    base: &str,
    api_key: Option<&String>,
) -> Option<serde_json::Value> {
    let mut req = client.get(format!("{base}/v1/status"));
    if let Some(key) = api_key {
        req = req.header("Authorization", format!("Bearer {key}"));
    }
    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<serde_json::Value>().await.ok()
}

fn validate_single_enum_json(content: &str, key: &str, allowed: &[&str]) -> Result<String> {
    let val: serde_json::Value = serde_json::from_str(content)
        .map_err(|e| VegaError::Internal(format!("invalid JSON '{content}': {e}")))?;
    let obj = val
        .as_object()
        .ok_or_else(|| VegaError::Internal("structured output must be a JSON object".into()))?;
    if obj.len() != 1 {
        return Err(VegaError::Internal(format!(
            "structured output has {} keys (additionalProperties: false violated): {content}",
            obj.len()
        )));
    }
    let s = obj
        .get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| VegaError::Internal(format!("missing string key '{key}' in {content}")))?;
    if !allowed.contains(&s) {
        return Err(VegaError::Internal(format!(
            "value '{s}' not in allowed enum {allowed:?}"
        )));
    }
    Ok(s.to_string())
}

fn has_valid_chat_logprobs(resp: &serde_json::Value) -> bool {
    let Some(arr) = resp["choices"][0]["logprobs"]["content"].as_array() else {
        return false;
    };
    if arr.is_empty() {
        return false;
    }
    if let Some(comp) = resp["usage"]["completion_tokens"].as_u64() {
        if comp as usize != arr.len() {
            return false;
        }
    }
    arr.iter().all(|e| {
        e["token"].as_str().is_some()
            && e["logprob"].as_f64().is_some_and(f64::is_finite)
    })
}

fn extract_single_token_choice(resp: &serde_json::Value) -> Option<(String, f64)> {
    let arr = resp["choices"][0]["logprobs"]["content"].as_array()?;
    if arr.len() != 1 {
        return None;
    }
    let tok = arr[0]["token"].as_str()?.trim().to_string();
    let lp = arr[0]["logprob"].as_f64()?;
    if !lp.is_finite() {
        return None;
    }
    Some((tok, lp.exp()))
}

async fn futures_join_all<F>(futs: Vec<F>) -> Result<Vec<serde_json::Value>>
where
    F: std::future::Future<Output = Result<serde_json::Value>> + Send + 'static,
{
    let mut joins = Vec::with_capacity(futs.len());
    for f in futs {
        joins.push(tokio::spawn(f));
    }
    let mut out = Vec::with_capacity(joins.len());
    for j in joins {
        let r = j
            .await
            .map_err(|e| VegaError::Internal(format!("join error: {e}")))??;
        out.push(r);
    }
    Ok(out)
}

fn compare_collected(got: &CollectedSeq, expected: &CollectedSeq, tol: f64) -> (bool, f64) {
    if got.tokens.len() != expected.tokens.len() || got.tokens.is_empty() {
        return (false, f64::INFINITY);
    }
    let mut max_dp = 0.0f64;
    for (a, b) in got.tokens.iter().zip(expected.tokens.iter()) {
        if a.0 != b.0 || !a.1.is_finite() || !b.1.is_finite() {
            return (false, f64::INFINITY);
        }
        max_dp = max_dp.max((a.1 - b.1).abs());
        if a.2.len() != b.2.len() {
            return (false, f64::INFINITY);
        }
        for (ta, tb) in a.2.iter().zip(b.2.iter()) {
            if ta.token_id != tb.token_id || !ta.logprob.is_finite() || !tb.logprob.is_finite() {
                return (false, f64::INFINITY);
            }
            max_dp = max_dp.max((ta.logprob - tb.logprob).abs());
        }
    }
    (max_dp <= tol, max_dp)
}

fn compare_openai_logprobs(
    a: &serde_json::Value,
    b: &serde_json::Value,
    tol: f64,
) -> (bool, f64) {
    let (Some(ta), Some(tb)) = (
        a["choices"][0]["message"]["content"].as_str(),
        b["choices"][0]["message"]["content"].as_str(),
    ) else {
        return (false, f64::INFINITY);
    };
    if ta != tb {
        return (false, f64::INFINITY);
    }
    let (Some(la), Some(lb)) = (
        a["choices"][0]["logprobs"]["content"].as_array(),
        b["choices"][0]["logprobs"]["content"].as_array(),
    ) else {
        // NEVER pass when logprobs are missing!
        return (false, f64::INFINITY);
    };
    if la.is_empty() || la.len() != lb.len() {
        return (false, f64::INFINITY);
    }
    let mut max_dp = 0.0f64;
    for (ea, eb) in la.iter().zip(lb.iter()) {
        let (Some(tok_a), Some(tok_b)) = (ea["token"].as_str(), eb["token"].as_str()) else {
            return (false, f64::INFINITY);
        };
        if tok_a != tok_b {
            return (false, f64::INFINITY);
        }
        if let (Some(id_a), Some(id_b)) = (ea["token_id"].as_u64(), eb["token_id"].as_u64()) {
            if id_a != id_b {
                return (false, f64::INFINITY);
            }
        }
        let pa = ea["logprob"].as_f64().unwrap_or(f64::NAN);
        let pb = eb["logprob"].as_f64().unwrap_or(f64::NAN);
        if !pa.is_finite() || !pb.is_finite() {
            return (false, f64::INFINITY);
        }
        max_dp = max_dp.max((pa - pb).abs());
    }
    (max_dp <= tol, max_dp)
}

#[cfg(test)]
mod cold_prompt_tests {
    use super::*;
    #[test]
    fn tag_changes_only_the_cold_prefix() {
        let plain = long_prompt_payload("m", None);
        let tagged = long_prompt_payload("m", Some("run-42"));
        let original = plain["messages"][0]["content"].as_str().unwrap();
        assert!(original.starts_with("alpha beta gamma"));
        assert_eq!(tagged["messages"][0]["content"], format!("[run-42]\n{original}"));
    }
}
