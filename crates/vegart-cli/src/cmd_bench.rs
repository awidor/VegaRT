use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use clap::Args;
use serde::Serialize;
use tokio::sync::mpsc;
use vegart_core::sampling::SamplingParams;
use vegart_core::{ReqId, Result, RuntimeConfig, TokenId, VegaError};
use vegart_hip::{MockBackendConfig, MockStageBackend};
use vegart_runtime::{FinishReason, InferenceRequest, SequenceEvent, StageExecutor};

#[derive(Debug, Args)]
pub(crate) struct BenchArgs {
    /// Target live staging HTTP server URL (isolated `127.0.0.1` port per AGENTS.md). Omit to run in-process `--mock`.
    #[arg(long)]
    pub base_url: Option<String>,

    /// Explicitly allow benchmarking a non-loopback `--base-url` (AGENTS.md recommends isolated loopback staging).
    #[arg(long)]
    pub allow_non_local: bool,

    /// Optional API key for `--base-url`.
    #[arg(long, env = "VEGART_API_KEY")]
    pub api_key: Option<String>,

    /// Model ID for `--base-url`.
    #[arg(long, default_value = "qwen3.8-flash-next")]
    pub model: String,

    /// Concurrent request count for the batch benchmark.
    #[arg(long, default_value_t = 4)]
    pub concurrency: usize,

    /// Output tokens generated per benchmark request.
    #[arg(long, default_value_t = 32)]
    pub max_tokens: usize,

    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct BenchReport {
    pub(crate) mode: String,
    pub(crate) solo_ttft_ms: f64,
    pub(crate) solo_decode_ms: f64,
    pub(crate) solo_cold_ms: f64,
    pub(crate) solo_decode_tok_s: f64,
    pub(crate) cached_restore_ms: f64,
    pub(crate) cached_prefix_tokens: usize,
    pub(crate) batch_concurrency: usize,
    pub(crate) batch_total_ms: f64,
    pub(crate) batch_total_tok_s: f64,
    pub(crate) coalesced_prefill_sweeps: u64,
}

pub(crate) async fn run(args: BenchArgs) -> Result<()> {
    if args.concurrency == 0 || args.max_tokens == 0 {
        return Err(VegaError::InvalidConfig(
            "concurrency and max_tokens must both be >= 1".into(),
        ));
    }

    let report = match &args.base_url {
        Some(url) => {
            if !args.allow_non_local && !is_loopback_url(url) {
                return Err(VegaError::InvalidConfig(format!(
                    "refusing to benchmark non-loopback URL '{url}' without --allow-non-local (AGENTS.md requires an isolated 127.0.0.1 staging port)"
                )));
            }
            run_http_bench(url, &args).await?
        }
        None => run_mock_bench(&args)?,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!("=== VegaRT Benchmark ({}) ===", report.mode);
        println!(
            "  Solo cold ({} tok):      TTFT={:.2} ms | decode={:.2} ms ({:.1} decode tok/s) | total={:.2} ms",
            args.max_tokens,
            report.solo_ttft_ms,
            report.solo_decode_ms,
            report.solo_decode_tok_s,
            report.solo_cold_ms
        );
        println!(
            "  Cached prefix follow-up: {:.2} ms (cached_tokens={})",
            report.cached_restore_ms, report.cached_prefix_tokens
        );
        println!(
            "  {}x concurrent batch:    {:.2} ms ({:.1} total tok/s, coalesced_sweeps={})",
            report.batch_concurrency,
            report.batch_total_ms,
            report.batch_total_tok_s,
            report.coalesced_prefill_sweeps
        );
    }
    Ok(())
}

fn is_loopback_url(url: &str) -> bool {
    let stripped = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let authority = stripped.split('/').next().unwrap_or("");
    let host = if let Some(rest) = authority.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

fn run_mock_bench(args: &BenchArgs) -> Result<BenchReport> {
    let backend = Arc::new(MockStageBackend::new(MockBackendConfig {
        vocab_size: 256,
        max_slots: args.concurrency.max(4) as u16,
        l1_block_capacity: 256,
        draft_mismatch_period: 0,
        probes: vec![],
    })?);
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.pipeline.max_active_slots = args.concurrency.max(4) as u16;
    let mut exec = StageExecutor::new(cfg, backend)?;

    let shared_prefix: Vec<TokenId> = (1..=160).map(TokenId::new).collect();
    let mut prompt1 = shared_prefix.clone();
    prompt1.extend((10..40).map(TokenId::new));
    let sampling = SamplingParams::greedy(args.max_tokens);

    // 1) Solo cold — separate TTFT (prefill + first token) from steady-state decode!
    let t0 = Instant::now();
    let (tx, mut rx) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(1),
        prompt_tokens: prompt1.clone(),
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![160],
        sampling: sampling.clone(),
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
        starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx,
    })?;
    let mut ttft_at: Option<Instant> = None;
    let mut solo_toks = 0usize;
    let mut finished_ok = false;
    for _ in 0..2000 {
        let progressed = exec.step()?;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                SequenceEvent::Token(_) => {
                    solo_toks += 1;
                    if ttft_at.is_none() {
                        ttft_at = Some(Instant::now());
                    }
                }
                SequenceEvent::Finished { reason, .. } => {
                    if reason == FinishReason::Cancelled {
                        return Err(VegaError::Internal("solo bench sequence was cancelled".into()));
                    }
                    finished_ok = true;
                }
                SequenceEvent::Error(e) => return Err(VegaError::Internal(e)),
            }
        }
        if !progressed && !exec.has_work() {
            break;
        }
    }
    if !finished_ok || solo_toks == 0 {
        return Err(VegaError::Internal(format!(
            "solo mock bench failed to finish cleanly (finished={finished_ok}, toks={solo_toks})"
        )));
    }
    let solo_end = Instant::now();
    let ttft_instant = ttft_at.unwrap_or(solo_end);
    let solo_ttft_ms = ttft_instant.duration_since(t0).as_secs_f64() * 1000.0;
    let solo_cold_s = solo_end.duration_since(t0).as_secs_f64().max(1e-6);
    let solo_decode_s = solo_end.duration_since(ttft_instant).as_secs_f64().max(1e-6);
    let solo_decode_tok_s = if solo_toks > 1 {
        (solo_toks - 1) as f64 / solo_decode_s
    } else {
        solo_toks as f64 / solo_cold_s
    };

    // 2) Cached prefix follow-up — assert cache hit!
    let mut prompt2 = shared_prefix.clone();
    prompt2.extend((50..70).map(TokenId::new));
    let t1 = Instant::now();
    let (tx2, mut rx2) = mpsc::unbounded_channel();
    exec.submit(InferenceRequest {
        req_id: ReqId(2),
        prompt_tokens: prompt2,
        image_spans: vec![],
        image_embeds: vec![],
        message_boundaries: vec![160],
        sampling: SamplingParams::greedy(1),
        eos_token_ids: vec![],
        grammar: None,
        has_images: false,
        starts_in_thinking: false,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        event_tx: tx2,
    })?;
    exec.run_until_idle(500)?;
    let cached_restore_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let (_, cached_prefix_tokens) = validate_mock_stream(&mut rx2)?;
    if cached_prefix_tokens == 0 {
        return Err(VegaError::Internal(
            "cached prefix follow-up recorded cached_prefix_tokens=0 (expected cache hit)".into(),
        ));
    }

    // 3) N-way concurrent batch + coalesced burst prefill
    let t2 = Instant::now();
    let mut rxs = Vec::new();
    for i in 0..args.concurrency {
        let mut p = shared_prefix.clone();
        p.extend((0..30).map(|j| TokenId::new(((i as u32 + 3) * 19 + j) % 240)));
        let (tx, rx) = mpsc::unbounded_channel();
        exec.submit(InferenceRequest {
            req_id: ReqId(100 + i as u64),
            prompt_tokens: p,
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![160],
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
    exec.run_until_idle(4000)?;
    let batch_s = t2.elapsed().as_secs_f64().max(1e-6);
    let mut total_batch_toks = 0usize;
    for rx in &mut rxs {
        let (toks, _) = validate_mock_stream(rx)?;
        total_batch_toks += toks;
    }
    let st = exec.status();

    Ok(BenchReport {
        mode: "in-process-mock".into(),
        solo_ttft_ms,
        solo_decode_ms: solo_decode_s * 1000.0,
        solo_cold_ms: solo_cold_s * 1000.0,
        solo_decode_tok_s,
        cached_restore_ms,
        cached_prefix_tokens,
        batch_concurrency: args.concurrency,
        batch_total_ms: batch_s * 1000.0,
        batch_total_tok_s: total_batch_toks as f64 / batch_s,
        coalesced_prefill_sweeps: st.backend.coalesced_multi_prompt_sweeps,
    })
}

struct HttpBenchSample {
    completion_tokens: usize,
    cached_tokens: usize,
    ttft_s: f64,
    decode_s: f64,
    total_s: f64,
}

async fn run_http_bench(base_url: &str, args: &BenchArgs) -> Result<BenchReport> {
    let base = base_url.trim_end_matches('/').to_string();
    let client = reqwest::Client::new();
    let sys = "Shared benchmark system prompt context. ".repeat(40);

    // 1) Solo streaming request to measure TTFT and pure decode throughput separately!
    let solo = send_http_stream_bench(
        client.clone(),
        base.clone(),
        args.api_key.clone(),
        args.model.clone(),
        "Write a short paragraph about systems programming.".into(),
        args.max_tokens,
        sys.clone(),
    )
    .await?;

    // 2) Cached prefix follow-up — MUST observe cached_tokens > 0!
    let cached = send_http_nonstream_bench(
        client.clone(),
        base.clone(),
        args.api_key.clone(),
        args.model.clone(),
        "Say OK.".into(),
        1,
        sys.clone(),
    )
    .await?;
    if cached.cached_tokens == 0 {
        return Err(VegaError::Internal(
            "HTTP cached prefix follow-up reported cached_tokens=0 (no prefix cache hit verified)".into(),
        ));
    }

    // 3) N-way concurrent batch
    let t2 = Instant::now();
    let mut tasks = Vec::new();
    for i in 0..args.concurrency {
        tasks.push(tokio::spawn(send_http_nonstream_bench(
            client.clone(),
            base.clone(),
            args.api_key.clone(),
            args.model.clone(),
            format!("Concurrent benchmark prompt #{i}"),
            args.max_tokens,
            sys.clone(),
        )));
    }
    let mut total_toks = 0usize;
    for t in tasks {
        let sample = t
            .await
            .map_err(|e| VegaError::Internal(e.to_string()))??;
        total_toks += sample.completion_tokens;
    }
    let batch_s = t2.elapsed().as_secs_f64().max(1e-6);

    let solo_decode_tok_s = if solo.completion_tokens > 1 {
        (solo.completion_tokens - 1) as f64 / solo.decode_s.max(1e-6)
    } else {
        solo.completion_tokens as f64 / solo.total_s.max(1e-6)
    };

    Ok(BenchReport {
        mode: format!("live-http({base})"),
        solo_ttft_ms: solo.ttft_s * 1000.0,
        solo_decode_ms: solo.decode_s * 1000.0,
        solo_cold_ms: solo.total_s * 1000.0,
        solo_decode_tok_s,
        cached_restore_ms: cached.total_s * 1000.0,
        cached_prefix_tokens: cached.cached_tokens,
        batch_concurrency: args.concurrency,
        batch_total_ms: batch_s * 1000.0,
        batch_total_tok_s: total_toks as f64 / batch_s,
        coalesced_prefill_sweeps: 0,
    })
}

async fn send_http_stream_bench(
    client: reqwest::Client,
    base: String,
    key: Option<String>,
    model: String,
    user: String,
    max_toks: usize,
    sys: String,
) -> Result<HttpBenchSample> {
    let t0 = Instant::now();
    let mut req = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": model,
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": user}
            ],
            "max_tokens": max_toks,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        }));
    if let Some(k) = key {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| VegaError::Internal(format!("HTTP error: {e}")))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(VegaError::Internal(format!(
            "HTTP benchmark request failed with status {st}: {body}"
        )));
    }

    let mut buf = String::new();
    let mut first_token_at: Option<Instant> = None;
    let mut last_token_at: Option<Instant> = None;
    let mut usage_completion: Option<usize> = None;
    let mut usage_cached = 0usize;
    let mut seen_done = false;
    let mut chunk_count = 0usize;

    while let Some(bytes) = resp
        .chunk()
        .await
        .map_err(|e| VegaError::Internal(format!("SSE read error: {e}")))?
    {
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim().to_string();
            buf.drain(..=nl);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                seen_done = true;
                continue;
            }
            if data.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(data)
                .map_err(|e| VegaError::Internal(format!("invalid SSE JSON: {e}")))?;
            if let Some(err) = val.get("error") {
                return Err(VegaError::Internal(format!("SSE error event: {err}")));
            }
            if let Some(choices) = val["choices"].as_array() {
                if let Some(delta) = choices.first().and_then(|c| c.get("delta")) {
                    let has_tok = delta.get("content").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty())
                        || delta.get("reasoning_content").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty())
                        || delta.get("tool_calls").is_some();
                    if has_tok {
                        let now = Instant::now();
                        if first_token_at.is_none() {
                            first_token_at = Some(now);
                        }
                        last_token_at = Some(now);
                        chunk_count += 1;
                    }
                }
            }
            if let Some(usage) = val.get("usage").filter(|u| !u.is_null()) {
                if let Some(ct) = usage["completion_tokens"].as_u64() {
                    usage_completion = Some(ct as usize);
                }
                if let Some(cached) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
                    usage_cached = cached as usize;
                }
            }
        }
    }

    if !seen_done {
        return Err(VegaError::Internal(
            "SSE benchmark stream ended without [DONE] sentinel".into(),
        ));
    }
    let completion_tokens = usage_completion.or(if chunk_count > 0 { Some(chunk_count) } else { None })
        .ok_or_else(|| VegaError::Internal("SSE benchmark missing usage.completion_tokens".into()))?;
    if completion_tokens == 0 {
        return Err(VegaError::Internal(
            "SSE benchmark reported completion_tokens=0".into(),
        ));
    }
    let end = Instant::now();
    let t_first = first_token_at.unwrap_or(end);
    let t_last = last_token_at.unwrap_or(end);

    Ok(HttpBenchSample {
        completion_tokens,
        cached_tokens: usage_cached,
        ttft_s: t_first.duration_since(t0).as_secs_f64().max(1e-6),
        decode_s: t_last.duration_since(t_first).as_secs_f64().max(1e-6),
        total_s: end.duration_since(t0).as_secs_f64().max(1e-6),
    })
}

async fn send_http_nonstream_bench(
    client: reqwest::Client,
    base: String,
    key: Option<String>,
    model: String,
    user: String,
    max_toks: usize,
    sys: String,
) -> Result<HttpBenchSample> {
    let t0 = Instant::now();
    let mut req = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": model,
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": user}
            ],
            "max_tokens": max_toks,
            "temperature": 0.0
        }));
    if let Some(k) = key {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| VegaError::Internal(format!("HTTP error: {e}")))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(VegaError::Internal(format!(
            "HTTP benchmark request failed with status {st}: {body}"
        )));
    }
    let val: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| VegaError::Internal(format!("JSON error: {e}")))?;
    if let Some(err) = val.get("error") {
        return Err(VegaError::Internal(format!("API error payload: {err}")));
    }
    let completion_tokens = val["usage"]["completion_tokens"]
        .as_u64()
        .ok_or_else(|| VegaError::Internal("response missing usage.completion_tokens".into()))?
        as usize;
    if completion_tokens == 0 {
        return Err(VegaError::Internal(
            "response reported usage.completion_tokens=0".into(),
        ));
    }
    let cached_tokens = val["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0) as usize;
    let total_s = t0.elapsed().as_secs_f64().max(1e-6);
    Ok(HttpBenchSample {
        completion_tokens,
        cached_tokens,
        ttft_s: total_s,
        decode_s: total_s,
        total_s,
    })
}

fn validate_mock_stream(rx: &mut mpsc::UnboundedReceiver<SequenceEvent>) -> Result<(usize, usize)> {
    let mut tokens = 0usize;
    let mut finished = false;
    let mut cached = 0usize;
    while let Ok(ev) = rx.try_recv() {
        match ev {
            SequenceEvent::Token(_) => tokens += 1,
            SequenceEvent::Finished {
                reason,
                cached_prefix_tokens,
                ..
            } => {
                if reason == FinishReason::Cancelled {
                    return Err(VegaError::Internal("benchmark sequence was cancelled".into()));
                }
                cached = cached_prefix_tokens;
                finished = true;
            }
            SequenceEvent::Error(e) => return Err(VegaError::Internal(e)),
        }
    }
    if !finished || tokens == 0 {
        return Err(VegaError::Internal(format!(
            "benchmark sequence did not complete cleanly (finished={finished}, tokens={tokens})"
        )));
    }
    Ok((tokens, cached))
}
