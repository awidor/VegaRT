use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tower_http::cors::CorsLayer;
use vegart_core::{Result, VegaError};
use vegart_runtime::EngineHandle;

use crate::api::{anthropic, decisions, openai, responses, status};
use crate::chat_template::ChatTemplateEngine;
use crate::grammar::LlguidanceFactory;
use crate::history::MetricsHistory;
use crate::tokenizer::VegaTokenizer;

/// Shared application state injected into every `axum` handler.
#[derive(Clone, Debug)]
pub struct AppState {
    pub engine: EngineHandle,
    pub tokenizer: Arc<VegaTokenizer>,
    pub template: Arc<ChatTemplateEngine>,
    pub grammar_factory: Arc<LlguidanceFactory>,
    pub api_key: Option<String>,
    /// Last hour of engine activity behind `/v1/status/history` (see `MetricsHistory::spawn`).
    pub history: Arc<MetricsHistory>,
}

impl AppState {
    /// Validate startup invariants across tokenizer, model LM head, grammar factory, and auth config.
    pub fn validate(&self) -> Result<()> {
        let model_vocab = self.engine.vocab_size();
        self.tokenizer.validate_model_vocab(model_vocab)?;
        if self.grammar_factory.vocab_size() != model_vocab {
            return Err(VegaError::InvalidConfig(format!(
                "grammar_factory vocab_size ({}) != engine vocab_size ({model_vocab})",
                self.grammar_factory.vocab_size()
            )));
        }
        if let Some(key) = &self.api_key {
            if key.trim().is_empty() {
                return Err(VegaError::InvalidConfig(
                    "server api_key must not be blank or whitespace-only".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Construct the full OpenAI + Anthropic + operational status `axum::Router`.
pub fn build_router(state: AppState, enable_cors: bool, max_body_bytes: usize) -> Router {
    build_router_with_groups(state, enable_cors, max_body_bytes, Default::default())
}

/// Optional per-group aggregates. Only direct loopback clients can read them.
pub fn build_router_with_groups(
    state: AppState,
    enable_cors: bool,
    max_body_bytes: usize,
    peers: std::collections::BTreeMap<std::net::IpAddr, u8>,
) -> Router {
    let api_routes = Router::new()
        .route("/v1/chat/completions", post(openai::chat_completions_handler))
        .route("/v1/completions", post(openai::completions_handler))
        .route("/v1/decisions", post(decisions::decisions))
        .route("/v1/systemone", post(decisions::systemone))
        .route("/v1/responses", post(responses::responses_handler))
        .route("/v1/models", get(openai::models_handler))
        .route("/v1/models/{model_id}", get(openai::model_by_id_handler))
        .route("/models", get(openai::models_handler))
        .route("/models/{model_id}", get(openai::model_by_id_handler))
        .route("/v1/messages", post(anthropic::messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic::count_tokens_handler),
        )
        .route("/v1/status", get(status::status_handler))
        .route("/v1/status/activity", get(status::activity_handler))
        .route("/v1/status/history", get(status::history_handler))
        .route("/props", get(status::props_handler))
        .route("/slots", get(status::slots_handler))
        .layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    let mut router = Router::new()
        .route("/", get(status::monitor_handler))
        .route("/monitor", get(status::monitor_handler))
        .route("/health", get(status::health_handler))
        .route("/metrics", get(status::metrics_handler))
        .merge(api_routes)
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(state.clone());

    if !peers.is_empty() {
        let groups = Arc::new(crate::client_metrics::Groups::new(peers));
        let local = Router::new()
            .route("/metrics/clients", get(crate::client_metrics::read))
            .with_state(groups.clone())
            .layer(middleware::from_fn_with_state(state, auth_middleware));
        router = router.layer(middleware::from_fn_with_state(groups, crate::client_metrics::count))
            .merge(local);
    }

    if enable_cors {
        router = router.layer(CorsLayer::permissive());
    }
    router
}

/// Constant-time byte slice equality check (avoids timing side channels without `unsafe`).
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let len_diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    let mut diff = len_diff;
    for i in 0..max_len {
        let ab = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ab ^ bb);
    }
    diff == 0
}

/// Parse RFC 9110 `Authorization: Bearer <token>` with case-insensitive auth scheme matching.
fn extract_bearer_token(header_val: &str) -> Option<&str> {
    let trimmed = header_val.trim();
    let split_idx = trimmed.find(|c: char| c.is_ascii_whitespace())?;
    let (scheme, rest) = trimmed.split_at(split_idx);
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if token.is_empty() { None } else { Some(token) }
}

async fn auth_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(expected) = &state.api_key {
        let is_anthropic = req.uri().path().starts_with("/v1/messages");

        // Never accept blank/misconfigured keys even if an empty header is presented.
        if expected.trim().is_empty() {
            return auth_error_response(
                is_anthropic,
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "server API key is misconfigured (blank)",
            );
        }

        let expected_bytes = expected.as_bytes();
        let bearer_ok = req
            .headers()
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(extract_bearer_token)
            .is_some_and(|tok| constant_time_eq(tok.as_bytes(), expected_bytes));
        let x_api_key_ok = req
            .headers()
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty())
            .is_some_and(|tok| constant_time_eq(tok.as_bytes(), expected_bytes));

        if !(bearer_ok || x_api_key_ok) {
            return auth_error_response(
                is_anthropic,
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid or missing API key",
            );
        }
    }
    next.run(req).await
}

fn auth_error_response(
    is_anthropic: bool,
    status: StatusCode,
    err_type: &str,
    message: &str,
) -> Response {
    let body = if is_anthropic {
        serde_json::json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message
            }
        })
    } else {
        serde_json::json!({
            "error": {
                "message": message,
                "type": err_type
            }
        })
    };
    (status, Json(body)).into_response()
}
