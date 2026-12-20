use std::fmt::Write;

use axum::Json;
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use serde::Deserialize;
use vegart_runtime::DpmLevel;

use crate::history::HistoryRange;
use crate::router::AppState;

/// `GET /health` — verifies live responsiveness of the underlying `VegaEngine` actor.
pub async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    match state.engine.status().await {
        Ok(st) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "ok",
                "model": st.model_id,
                "model_id": st.model_id,
                "max_context": state.engine.context_length(),
                "images": state.engine.has_vision(),
                "loaded": true,
                "l3_write_backoff": st.cache.l3_nvme.is_some_and(|l3| l3.write_backoff),
                "l3_write_failures": st.cache.l3_nvme.map_or(0, |l3| l3.async_write_failures),
                "vocab_size": state.engine.vocab_size(),
                "active_sequences": st.active_sequences,
                "waiting_sequences": st.waiting_sequences,
            })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "unavailable",
                "error": e.to_string(),
            })),
        )
            .into_response(),
    }
}

const MONITOR_HTML: &str = include_str!("../../ui/monitor.html");

/// `GET /` and `GET /monitor` — embedded zero-dependency live stats dashboard.
///
/// Served outside API-key auth so browsers can render the built-in API-key prompt when auth is
/// enabled; the page itself polls `/v1/status` with `Authorization: Bearer <key>` when required.
pub async fn monitor_handler() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        MONITOR_HTML,
    )
}

/// Read actual AMD GPU DPM level from Linux sysfs when internal DPM control is disabled
/// (e.g., managed externally by a root cooldown daemon) so `/v1/status` and the monitor UI
/// display real hardware clocks.
#[cfg(target_os = "linux")]
fn read_sysfs_dpm_level() -> Option<DpmLevel> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut found_any = false;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("card") && s[4..].chars().all(|c| c.is_ascii_digit()) {
            let p = entry
                .path()
                .join("device")
                .join("power_dpm_force_performance_level");
            if let Ok(raw) = std::fs::read_to_string(&p) {
                found_any = true;
                if raw.trim().eq_ignore_ascii_case("high") {
                    return Some(DpmLevel::High);
                }
            }
        }
    }
    found_any.then_some(DpmLevel::Auto)
}

#[cfg(not(target_os = "linux"))]
fn read_sysfs_dpm_level() -> Option<DpmLevel> {
    None
}

fn effective_dpm_level(engine_level: DpmLevel) -> DpmLevel {
    if engine_level == DpmLevel::Auto {
        read_sysfs_dpm_level().unwrap_or(engine_level)
    } else {
        engine_level
    }
}

/// Demand counters without serializing the full diagnostic snapshot.
pub async fn activity_handler(State(state): State<AppState>) -> impl IntoResponse {
    match state.engine.activity() {
        Ok(activity) => Json(activity).into_response(),
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error": e.to_string()}))).into_response(),
    }
}

/// `GET /v1/status`
pub async fn status_handler(State(state): State<AppState>) -> impl IntoResponse {
    match state.engine.status().await {
        Ok(mut st) => {
            st.dpm_level = effective_dpm_level(st.dpm_level);
            let mut val = serde_json::to_value(&st).unwrap();
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "activity".to_string(),
                    serde_json::json!({
                        "in_flight": st.active_sequences + st.waiting_sequences,
                        "requests": st.total_requests_submitted,
                        "decoding": st.busy_running.is_some_and(|r| r.decode),
                        "prefilling": st.busy_running.is_some_and(|r| r.prefill),
                    }),
                );
            }
            (StatusCode::OK, Json(val)).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct HistoryQuery {
    #[serde(default)]
    pub range: HistoryRange,
    /// Only return points ending after this unix-millisecond timestamp.
    pub since: Option<u64>,
}

/// `GET /v1/status/history?range=5m|15m|1h&since=<unix ms>` — recorded engine activity for the
/// monitor charts.
pub async fn history_handler(
    State(state): State<AppState>,
    Query(q): Query<HistoryQuery>,
) -> impl IntoResponse {
    Json(state.history.query(q.range, q.since))
}

/// `GET /props` — llama.cpp-compatible server capabilities & model properties.
pub async fn props_handler(State(state): State<AppState>) -> impl IntoResponse {
    let st = match state.engine.status().await {
        Ok(st) => st,
        Err(e) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    };
    let (vis_min, vis_max) = state.engine.vision_token_limits();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "default_generation_settings": {
                "n_ctx": state.engine.context_length(),
                "params": {
                    "n_predict": -1,
                    "temperature": 1.0,
                    "top_p": if state.engine.is_nemo() { 1.0 } else { 0.95 },
                    "top_k": if state.engine.is_nemo() { 0 } else { 20 },
                    "min_p": if state.engine.is_nemo() { 0.005 } else { 0.0 }
                }
            },
            "total_slots": st.max_active_slots,
            "model_alias": st.model_id,
            "model_path": st.model_id,
            "modalities": {
                "vision": state.engine.has_vision(),
                "audio": false
            },
            "vision": {
                "enabled": state.engine.has_vision(),
                "loaded": st.vision.loaded,
                "min_tokens": vis_min,
                "max_tokens": vis_max
            },
            "chat_template": state.template.source(),
            "build_info": "vegart"
        })),
    )
        .into_response()
}

/// `GET /slots` — llama.cpp-compatible per-slot activity summary.
pub async fn slots_handler(State(state): State<AppState>) -> impl IntoResponse {
    let st = match state.engine.status().await {
        Ok(st) => st,
        Err(e) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    };
    let slots: Vec<serde_json::Value> = (0..usize::from(st.max_active_slots))
        .map(|idx| {
            serde_json::json!({
                "id": idx,
                "n_ctx": state.engine.context_length(),
                "is_processing": idx < st.active_sequences,
                "speculative": true
            })
        })
        .collect();
    (StatusCode::OK, Json(slots)).into_response()
}

/// `GET /metrics` — Prometheus text exposition format.
pub async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    let Ok(st) = state.engine.status().await else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            "# engine unavailable\n".to_string(),
        );
    };

    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "# TYPE vegart_active_sequences gauge");
    let _ = writeln!(out, "vegart_active_sequences {}", st.active_sequences);
    let _ = writeln!(out, "# TYPE vegart_waiting_sequences gauge");
    let _ = writeln!(out, "vegart_waiting_sequences {}", st.waiting_sequences);
    let _ = writeln!(out, "# TYPE vegart_tokens_generated_total counter");
    let _ = writeln!(out, "vegart_tokens_generated_total {}", st.total_tokens_generated);
    let _ = writeln!(out, "# TYPE vegart_prefill_tokens_total counter");
    let _ = writeln!(
        out,
        "vegart_prefill_tokens_total {}",
        st.backend.prefill_tokens_total + st.backend.mixed_prefill_tokens
    );
    let _ = writeln!(out, "# TYPE vegart_coalesced_multi_prompt_sweeps_total counter");
    let _ = writeln!(
        out,
        "vegart_coalesced_multi_prompt_sweeps_total {}",
        st.backend.coalesced_multi_prompt_sweeps
    );
    let _ = writeln!(out, "# TYPE vegart_coalesced_multi_prompt_tokens_total counter");
    let _ = writeln!(
        out,
        "vegart_coalesced_multi_prompt_tokens_total {}",
        st.backend.coalesced_multi_prompt_tokens
    );
    let _ = writeln!(out, "# TYPE vegart_decode_busy_seconds_total counter");
    let _ = writeln!(out, "vegart_decode_busy_seconds_total {:.3}", st.decode_busy_secs);
    let _ = writeln!(out, "# TYPE vegart_prefill_busy_seconds_total counter");
    let _ = writeln!(out, "vegart_prefill_busy_seconds_total {:.3}", st.prefill_busy_secs);
    let _ = writeln!(out, "# TYPE vegart_interleaved_decode_steps_total counter");
    let _ = writeln!(out, "vegart_interleaved_decode_steps_total {}", st.interleaved_decode_steps);
    let _ = writeln!(out, "# TYPE vegart_interleaved_prefill_chunks_total counter");
    let _ = writeln!(
        out,
        "vegart_interleaved_prefill_chunks_total {}",
        st.interleaved_prefill_chunks
    );
    let _ = writeln!(out, "# TYPE vegart_interleaved_decode_tokens_total counter");
    let _ = writeln!(out, "vegart_interleaved_decode_tokens_total {}", st.interleaved_decode_tokens);
    let _ = writeln!(out, "# TYPE vegart_interleaved_prefill_tokens_total counter");
    let _ = writeln!(
        out,
        "vegart_interleaved_prefill_tokens_total {}",
        st.interleaved_prefill_tokens
    );
    let _ = writeln!(out, "# TYPE vegart_interleaved_lane_seconds_total counter");
    let _ = writeln!(out, "vegart_interleaved_lane_seconds_total {:.3}", st.interleaved_lane_secs);
    let _ = writeln!(out, "# TYPE vegart_gdn_l1_parked_hits_total counter");
    let _ = writeln!(out, "vegart_gdn_l1_parked_hits_total {}", st.cache.gdn_l1_parked_hits);
    let _ = writeln!(out, "# TYPE vegart_hicache_l1_blocks_allocated gauge");
    let _ = writeln!(
        out,
        "vegart_hicache_l1_blocks_allocated {}",
        st.cache.l1_pool.allocated_blocks
    );
    let _ = writeln!(out, "# TYPE vegart_hicache_l1_blocks_free gauge");
    let _ = writeln!(
        out,
        "vegart_hicache_l1_blocks_free {}",
        st.cache.l1_pool.free_blocks
    );
    let _ = writeln!(out, "# TYPE vegart_hicache_l1_hits_total counter");
    let _ = writeln!(out, "vegart_hicache_l1_hits_total {}", st.cache.l1_hits);
    let _ = writeln!(out, "# TYPE vegart_hicache_l2_hits_total counter");
    let _ = writeln!(out, "vegart_hicache_l2_hits_total {}", st.cache.l2_hits);
    if let Some(l3) = st.cache.l3_nvme {
        for (name, kind, value) in [
            ("cold_evictions_skipped_total", "counter", st.cache.l3_cold_evictions_skipped),
            ("write_failures_total", "counter", l3.async_write_failures),
            ("space_rejections_total", "counter", l3.space_rejections),
            ("writes_dropped_total", "counter", l3.async_flushes_dropped),
            ("writes_total", "counter", l3.writes),
            ("write_backoff", "gauge", u64::from(l3.write_backoff)),
            ("reserved_write_bytes", "gauge", l3.reserved_write_bytes),
        ] {
            let _ = writeln!(out, "# TYPE vegart_l3_{name} {kind}");
            let _ = writeln!(out, "vegart_l3_{name} {value}");
        }
    }
    let _ = writeln!(out, "# TYPE vegart_hicache_l3_hits_total counter");
    let _ = writeln!(out, "vegart_hicache_l3_hits_total {}", st.cache.l3_hits);
    let _ = writeln!(out, "# TYPE vegart_hicache_misses_total counter");
    let _ = writeln!(out, "vegart_hicache_misses_total {}", st.cache.misses);
    let _ = writeln!(out, "# TYPE vegart_hicache_restored_tokens_total counter");
    let _ = writeln!(
        out,
        "vegart_hicache_restored_tokens_total {}",
        st.cache.restored_tokens_total
    );
    let _ = writeln!(out, "# TYPE vegart_spec_drafted_tokens_total counter");
    let _ = writeln!(out, "vegart_spec_drafted_tokens_total {}", st.spec.drafted_tokens);
    let _ = writeln!(out, "# TYPE vegart_spec_accepted_tokens_total counter");
    let _ = writeln!(out, "vegart_spec_accepted_tokens_total {}", st.spec.accepted_tokens);
    let _ = writeln!(out, "# TYPE vegart_spec_acceptance_rate_ema gauge");
    let _ = writeln!(
        out,
        "vegart_spec_acceptance_rate_ema {:.6}",
        st.spec.acceptance_rate_ema
    );
    let _ = writeln!(out, "# TYPE vegart_mixed_batch_sweeps_total counter");
    let _ = writeln!(
        out,
        "vegart_mixed_batch_sweeps_total {}",
        st.backend.mixed_batch_sweeps
    );
    let _ = writeln!(out, "# TYPE vegart_preemptions_total counter");
    let _ = writeln!(out, "vegart_preemptions_total {}", st.cache.l2_preemptions);
    let _ = writeln!(out, "# TYPE vegart_grammar_ff_tokens_total counter");
    let _ = writeln!(
        out,
        "vegart_grammar_ff_tokens_total {}",
        st.spec.grammar_ff_tokens_accepted
    );
    let _ = writeln!(out, "# TYPE vegart_spec_backoff_skips_total counter");
    let _ = writeln!(
        out,
        "vegart_spec_backoff_skips_total {}",
        st.spec.backoff_skips
    );
    for (name, value) in [
        ("vegart_hicache_async_l3_restores_total", st.cache.async_l3_restores),
        ("vegart_hicache_async_l3_restore_fallbacks_total", st.cache.async_l3_restore_fallbacks),
        ("vegart_hicache_async_l3_restores_cancelled_total", st.cache.async_l3_restores_cancelled),
        ("vegart_hicache_l3_pending_ram_hits_total", st.cache.l3_pending_ram_hits),
        ("vegart_hicache_l1_reserve_refills_total", st.cache.l1_reserve_refills),
        ("vegart_hicache_l1_evicting_calls_total", st.cache.l1_evicting_calls),
    ] {
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
    if let Some(l3) = st.cache.l3_nvme {
        let _ = writeln!(out, "# TYPE vegart_l3_unique_blocks gauge");
        let _ = writeln!(out, "vegart_l3_unique_blocks {}", l3.unique_blocks);
        let _ = writeln!(out, "# TYPE vegart_l3_dedup_block_hits_total counter");
        let _ = writeln!(out, "vegart_l3_dedup_block_hits_total {}", l3.dedup_block_hits);
    }
    write_prometheus_histogram(&mut out, "vegart_ttft_seconds", &st.ttft_histogram);
    write_prometheus_histogram(&mut out, "vegart_itl_seconds", &st.itl_histogram);
    let _ = writeln!(out, "# TYPE vegart_vision_loaded gauge");
    let _ = writeln!(out, "vegart_vision_loaded {}", u8::from(st.vision.loaded));
    let _ = writeln!(out, "# TYPE vegart_vision_vram_bytes gauge");
    let _ = writeln!(out, "vegart_vision_vram_bytes {}", st.vision.vram_bytes);
    let _ = writeln!(out, "# TYPE vegart_dpm_high gauge");
    let _ = writeln!(
        out,
        "vegart_dpm_high {}",
        u8::from(effective_dpm_level(st.dpm_level) == DpmLevel::High)
    );

    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        out,
    )
}

fn write_prometheus_histogram(
    out: &mut String,
    name: &str,
    hist: &vegart_runtime::executor::LatencyHistogram,
) {
    let _ = writeln!(out, "# TYPE {name} histogram");
    for &(le, cnt) in &hist.buckets {
        let _ = writeln!(out, "{name}_bucket{{le=\"{le}\"}} {cnt}");
    }
    let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {}", hist.count);
    let _ = writeln!(out, "{name}_sum {:.6}", hist.sum_secs);
    let _ = writeln!(out, "{name}_count {}", hist.count);
}
