use std::collections::HashMap;
use std::convert::Infallible;
use super::policy::{SamplingProfile, ToolPlan};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;
use vegart_core::sampling::SamplingParams;
use vegart_core::vision::MAX_IMAGE_PAYLOAD_BYTES;
use vegart_core::{ReqId, Result, TokenId, VegaError};
use vegart_runtime::{
    FinishReason, GeneratedTokenEvent, InferenceRequest, SequenceEvent, SequenceStream,
};

use crate::chat_template::{IMAGE_PLACEHOLDER, NormalizedMessage, expand_rendered_images, nemo_thinking};
use crate::grammar::GrammarSpec;
use crate::output_parser::{
    OutputDelta, StreamingOutputParser, parse_complete_output_with_tools,
};
use crate::router::AppState;
use crate::tokenizer::{TEKKEN_END_THINK, TEKKEN_THINK, Utf8StreamDecoder, VegaTokenizer};

const SSE_CHANNEL_CAPACITY: usize = 128;

#[cfg(test)]
mod thinking_schema_tests;

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn alloc_req_id() -> ReqId {
    ReqId::new(NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed))
}

pub(crate) fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrlObj },
}

#[derive(Clone, Debug, Deserialize)]
pub struct ImageUrlObj {
    pub url: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OpenAiMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type")]
pub enum ResponseFormat {
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "json_object")]
    JsonObject,
    #[serde(rename = "json_schema")]
    JsonSchema { json_schema: JsonSchemaSpec },
}

#[derive(Clone, Debug, Deserialize)]
pub struct JsonSchemaSpec {
    #[serde(default)]
    pub name: Option<String>,
    pub schema: serde_json::Value,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<OpenAiMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub(crate) sampling_profile: Option<SamplingProfile>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub logprobs: bool,
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    #[serde(default)]
    pub logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub allowed_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub stable_tools: bool,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    pub ignore_eos: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
}

#[derive(Clone, Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: PromptInput,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub logprobs: Option<usize>,
    #[serde(default)]
    pub allowed_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub ignore_eos: bool,
}

#[derive(Clone, Debug, Serialize)]
struct OpenAiLogprobEntry {
    token: String,
    token_id: u32,
    logprob: f64,
    bytes: Vec<u8>,
    top_logprobs: Vec<OpenAiTopLogprob>,
}

#[derive(Clone, Debug, Serialize)]
struct OpenAiTopLogprob {
    token: String,
    token_id: u32,
    logprob: f64,
    bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct UsageSummary {
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
}

impl UsageSummary {
    fn to_openai_json(&self) -> serde_json::Value {
        serde_json::json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": self.cached_tokens
            }
        })
    }
}

enum StreamOutcome {
    Finished {
        finish_reason: String,
        usage: UsageSummary,
    },
    Failed(String),
    Disconnected,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SchemaPhase {
    Open,
    Reasoning,
    Answer,
}

/// Both HTTP and SSE consume the same committed token IDs. Never route a
/// schema response through the markup or tool parser, even inside reasoning.
enum ChatDecoder {
    Regular(Utf8StreamDecoder),
    ThinkingSchema {
        phase: SchemaPhase,
        pending: Vec<u8>,
        nonblank: bool,
    },
}

impl ChatDecoder {
    fn new(stop_sequences: Vec<String>, thinking_schema: bool) -> Self {
        if thinking_schema {
            Self::ThinkingSchema {
                phase: SchemaPhase::Open,
                pending: Vec::new(),
                nonblank: false,
            }
        } else {
            Self::Regular(Utf8StreamDecoder::new(stop_sequences))
        }
    }

    fn in_reasoning(&self) -> bool {
        matches!(self, Self::ThinkingSchema { phase: SchemaPhase::Reasoning, .. })
    }

    fn push(&mut self, tokenizer: &VegaTokenizer, token: TokenId) -> Result<(String, bool)> {
        let (phase, pending, nonblank) = match self {
            Self::Regular(decoder) => return decoder.push(tokenizer, token),
            Self::ThinkingSchema { phase, pending, nonblank } => (phase, pending, nonblank),
        };
        let eos = tokenizer.eos_token_ids().contains(&token);
        match (*phase, token) {
            (SchemaPhase::Open, TEKKEN_THINK) => {
                *phase = SchemaPhase::Reasoning;
                return Ok((String::new(), false));
            }
            (SchemaPhase::Reasoning, TEKKEN_END_THINK) => {
                if !*nonblank || !pending.is_empty() {
                    return Err(VegaError::Internal("empty or incomplete reasoning".into()));
                }
                *phase = SchemaPhase::Answer;
                *nonblank = false;
                return Ok((String::new(), false));
            }
            (SchemaPhase::Answer, _) if eos => return Ok((String::new(), false)),
            _ if *phase == SchemaPhase::Open || eos || tokenizer.is_special_token(token) => {
                return Err(VegaError::Internal("unexpected structured output control".into()));
            }
            _ => {}
        }
        // Emit exact bytes, retaining only an incomplete UTF-8 suffix. Lossy
        // replacement could turn a constrained string into a different value.
        let bytes = tokenizer.raw_token_bytes(token)
            .ok_or_else(|| VegaError::Internal("invalid structured output token".into()))?;
        pending.extend_from_slice(bytes);
        let text = match std::str::from_utf8(pending) {
            Ok(text) => text,
            Err(e) if e.error_len().is_none() => {
                std::str::from_utf8(&pending[..e.valid_up_to()]).expect("valid UTF-8 prefix")
            }
            Err(_) => return Err(VegaError::Internal("invalid structured output UTF-8".into())),
        }.to_owned();
        pending.drain(..text.len());
        *nonblank |= !text.trim().is_empty();
        Ok((text, false))
    }

    fn flush(&mut self, tokenizer: &VegaTokenizer, reason: FinishReason) -> Result<String> {
        match self {
            Self::Regular(decoder) => decoder.flush(tokenizer),
            Self::ThinkingSchema { phase: SchemaPhase::Answer, pending, nonblank: true }
                if pending.is_empty() && matches!(reason, FinishReason::Stop | FinishReason::GrammarStop) =>
            {
                Ok(String::new())
            }
            Self::ThinkingSchema { .. } => Err(VegaError::Internal(
                "incomplete reasoning or structured answer".into(),
            )),
        }
    }
}

fn build_model_entry(state: &AppState, id: &str, alias_of: Option<&str>) -> serde_json::Value {
    let context = state.engine.context_length();
    let input_modalities = if state.engine.has_vision() {
        serde_json::json!(["text", "image"])
    } else {
        serde_json::json!(["text"])
    };
    let mut obj = serde_json::json!({
        "id": id,
        "object": "model",
        "created": unix_timestamp_secs(),
        "owned_by": "vegart",
        "status": { "value": "loaded" },
        "max_model_len": context,
        "context_length": context,
        "max_context_length": context,
        "limit": { "context": context, "output": context.saturating_sub(8) },
        "meta": {
            "n_ctx": context,
            "llamaswap": { "max_output_tokens": context.saturating_sub(8) }
        },
        "architecture": {
            "input_modalities": input_modalities,
            "output_modalities": ["text"]
        }
    });
    if let Some(primary) = alias_of {
        obj["alias_of"] = serde_json::json!(primary);
    } else if !state.engine.model_aliases().is_empty() {
        obj["aliases"] = serde_json::json!(state.engine.model_aliases());
    }
    obj
}

fn build_models_list(state: &AppState) -> Vec<serde_json::Value> {
    let primary = state.engine.model_id();
    let mut list = Vec::with_capacity(1 + state.engine.model_aliases().len());
    list.push(build_model_entry(state, primary, None));
    for alias in state.engine.model_aliases() {
        list.push(build_model_entry(state, alias, Some(primary)));
    }
    list
}

/// `GET /v1/models` and `GET /models`
pub async fn models_handler(State(state): State<AppState>) -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "object": "list",
            "data": build_models_list(&state),
        })),
    )
}

/// `GET /v1/models/{model_id}` and `GET /models/{model_id}`
pub async fn model_by_id_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
) -> Response {
    let list = build_models_list(&state);
    if let Some(item) = list.into_iter().find(|m| m.get("id").and_then(|v| v.as_str()) == Some(model_id.as_str())) {
        (StatusCode::OK, Json(item)).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "error": {
                    "message": format!("The model '{model_id}' does not exist"),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found"
                }
            })),
        )
            .into_response()
    }
}

/// `POST /v1/chat/completions`
pub async fn chat_completions_handler(
    peer: Option<axum::Extension<axum::extract::ConnectInfo<std::net::SocketAddr>>>,
    State(state): State<AppState>,
    payload: std::result::Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return api_error_response(VegaError::InvalidRequest(rej.body_text())),
    };

    let model = req
        .model
        .clone()
        .unwrap_or_else(|| state.engine.model_id().to_string());

    let mut normalized = match normalize_openai_messages(&req.messages).await {
        Ok(m) => m,
        Err(e) => return api_error_response(e),
    };

    let kw_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool());
    let effort_str = req.reasoning_effort.as_deref().or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("reasoning_effort"))
            .and_then(|v| v.as_str())
    });
    let (enable_thinking, template_effort) = resolve_thinking_and_effort(
        req.enable_thinking.or(kw_thinking),
        effort_str,
    );

    let plan = match ToolPlan::prepare(
        &state,
        req.tools,
        req.tool_choice.as_ref(),
        req.stable_tools,
        &mut normalized,
    ) {
        Ok(plan) => plan,
        Err(e) => return api_error_response(e),
    };
    let effective_tools = plan.tools;
    let tool_schema = plan.policy;

    if plan.required && !matches!(req.response_format, None | Some(ResponseFormat::Text)) {
        return api_error_response(VegaError::InvalidRequest("required tools conflict with structured text".into()));
    }
    let rendered_base = match state.template.render_and_tokenize_with_options(
        &normalized,
        effective_tools.as_deref(),
        true,
        enable_thinking,
        template_effort,
        &state.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return api_error_response(e),
    };

    let rendered = match encode_and_expand_images(&state, &normalized, rendered_base).await {
        Ok(r) => r,
        Err(e) => return api_error_response(e),
    };

    let mut sampling = match build_sampling_params(
        state.engine.is_nemo(),
        req.max_completion_tokens.or(req.max_tokens),
        req.temperature.or(req.sampling_profile.map(SamplingProfile::temperature)),
        req.top_p,
        req.top_k,
        req.min_p,
        req.repetition_penalty,
        req.frequency_penalty,
        req.presence_penalty,
        req.seed,
        req.logprobs || req.top_logprobs.is_some(),
        req.top_logprobs.unwrap_or(if req.logprobs { 1 } else { 0 }),
        req.logit_bias.as_ref(),
        req.stop.map(StopParam::into_vec).unwrap_or_default(),
        req.ignore_eos,
    ) {
        Ok(s) => s,
        Err(e) => return api_error_response(e),
    };
    if let Err(e) = apply_allowed_token_ids(&mut sampling, req.allowed_token_ids, state.engine.vocab_size()) {
        return api_error_response(e);
    }

    // A caller can signal reuse but cannot supply a token offset or cache key.
    sampling.shared_prefix_hint = peer.is_some_and(|axum::Extension(addr)| addr.0.ip().is_loopback())
        && state.engine.is_nemo()
        && !enable_thinking
        && matches!(req.response_format, None | Some(ResponseFormat::Text))
        && effective_tools.is_none()
        && matches!(normalized.as_slice(), [.., a, b] if a.role == "user" && b.role == "user")
        && req.chat_template_kwargs.as_ref()
            .and_then(|kw| kw.get("shared_prefix"))
            .and_then(|flag| flag.as_bool()) == Some(true)
        && !sampling.compact_labels(state.engine.vocab_size()).is_empty();

    let mut thinking_schema = false;
    let grammar = match req.response_format {
        None | Some(ResponseFormat::Text) => None,
        Some(ResponseFormat::JsonObject) => {
            match state.grammar_factory.create_constraint(&GrammarSpec::JsonObject) {
                Ok(g) => Some(g),
                Err(e) => return api_error_response(e),
            }
        }
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            let strict = json_schema.strict.unwrap_or(false);
            if strict && state.engine.is_nemo() {
                // Use the template's normalized mode. The ID can be an alias,
                // and an effort such as "off" can override enable_thinking.
                thinking_schema = match nemo_thinking(enable_thinking, template_effort) {
                    Ok((enabled, _)) => enabled,
                    Err(e) => return api_error_response(e),
                };
            }
            let schema = json_schema.schema;
            let constraint = if thinking_schema {
                state.grammar_factory.create_thinking_schema(schema, &state.tokenizer)
            } else {
                state.grammar_factory.create_constraint(&GrammarSpec::JsonSchema { schema, strict })
            };
            match constraint {
                Ok(g) => Some(g),
                Err(e) => return api_error_response(e),
            }
        }
    };

    let structured_output = grammar.is_some();
    if structured_output && sampling.stop_sequences.iter().any(|s| !s.is_empty()) {
        return api_error_response(VegaError::InvalidRequest(
            "stop sequences are not supported with structured response_format because they can truncate constrained JSON".into(),
        ));
    }

    let stop_sequences = sampling.stop_sequences.clone();
    let want_logprobs = sampling.logprobs;
    let eos_ids = state.tokenizer.eos_token_ids().to_vec();
    let prompt_len_est = rendered.prompt_tokens.len();
    let starts_in_thinking = rendered.starts_in_thinking;
    let req_id = alloc_req_id();

    let stream_res = state
        .engine
        .generate(|cancel_flag, event_tx| InferenceRequest {
            req_id,
            prompt_tokens: rendered.prompt_tokens,
            image_spans: rendered.image_spans,
            image_embeds: rendered.image_embeds,
            message_boundaries: rendered.message_boundaries,
            sampling,
            eos_token_ids: eos_ids,
            grammar,
            has_images: rendered.has_images,
            starts_in_thinking,
            cancel_flag,
            event_tx,
        })
        .await;

    let mut seq_stream = match stream_res {
        Ok(s) => s,
        Err(e) => return api_error_response(e),
    };

    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_timestamp_secs();

    if req.stream {
        let include_usage = req.stream_options.map(|o| o.include_usage).unwrap_or(false);
        let tokenizer = state.tokenizer.clone();
        let (sse_tx, sse_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);

        tokio::spawn(async move {
            let mut decoder = ChatDecoder::new(stop_sequences, thinking_schema);
            let mut parser = StreamingOutputParser::with_tools(starts_in_thinking, tool_schema);
            let mut sent_role = false;
            let mut emitted_tokens = 0usize;

            let outcome = loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => {
                        seq_stream.cancel();
                        break StreamOutcome::Disconnected;
                    }
                    maybe_ev = seq_stream.next() => match maybe_ev {
                        Some(ev) => ev,
                        None => break StreamOutcome::Failed("inference stream closed unexpectedly".into()),
                    }
                };

                match ev {
                    SequenceEvent::Token(tok_ev) => {
                        emitted_tokens += 1;
                        let (text_delta, hit_stop) = match decoder.push(&tokenizer, tok_ev.token_id)
                        {
                            Ok(r) => r,
                            Err(e) => {
                                seq_stream.cancel();
                                break StreamOutcome::Failed(e.to_string());
                            }
                        };
                        let lp_val = if want_logprobs {
                            Some(serde_json::json!({
                                "content": [format_logprob(&tokenizer, &tok_ev)]
                            }))
                        } else {
                            None
                        };

                        // In structured output mode, preserve constrained bytes verbatim (NEVER strip <think>/<tool_call>!).
                        let deltas = if text_delta.is_empty() {
                            Vec::new()
                        } else if decoder.in_reasoning() {
                            vec![OutputDelta::Reasoning(text_delta)]
                        } else if structured_output {
                            vec![OutputDelta::Content(text_delta)]
                        } else {
                            parser.push(&text_delta)
                        };
                        if let Some(error) = parser.failure() {
                            seq_stream.cancel();
                            break StreamOutcome::Failed(error.to_owned());
                        }
                        // `ToolCallEnd` sends nothing on this API; drop it so logprobs ride on a
                        // delta that is actually sent.
                        let deltas: Vec<OutputDelta> = deltas
                            .into_iter()
                            .filter(|d| !matches!(d, OutputDelta::ToolCallEnd { .. }))
                            .collect();

                        if deltas.is_empty() && lp_val.is_some() {
                            let mut delta_obj = if thinking_schema {
                                serde_json::json!({})
                            } else {
                                serde_json::json!({ "content": "" })
                            };
                            if !sent_role {
                                delta_obj["role"] = serde_json::json!("assistant");
                                sent_role = true;
                            }
                            let chunk = serde_json::json!({
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta_obj,
                                    "logprobs": lp_val,
                                    "finish_reason": null
                                }]
                            });
                            if sse_tx
                                .send(Ok(Event::default().data(chunk.to_string())))
                                .await
                                .is_err()
                            {
                                seq_stream.cancel();
                                break StreamOutcome::Disconnected;
                            }
                        }

                        for (d_i, d) in deltas.into_iter().enumerate() {
                            if !emit_chat_delta(
                                &sse_tx,
                                &completion_id,
                                created,
                                &model,
                                &mut sent_role,
                                d,
                                if d_i == 0 { lp_val.clone() } else { None },
                            )
                            .await
                            {
                                seq_stream.cancel();
                                break;
                            }
                        }
                        if sse_tx.is_closed() {
                            seq_stream.cancel();
                            break StreamOutcome::Disconnected;
                        }

                        if hit_stop {
                            if !structured_output {
                                for d in parser.finish() {
                                    if !emit_chat_delta(
                                        &sse_tx,
                                        &completion_id,
                                        created,
                                        &model,
                                        &mut sent_role,
                                        d,
                                        None,
                                    )
                                    .await
                                    {
                                        seq_stream.cancel();
                                        break;
                                    }
                                }
                            }
                            seq_stream.cancel();
                            let usage = drain_usage_after_stop(
                                &mut seq_stream,
                                &sse_tx,
                                prompt_len_est,
                                emitted_tokens,
                            )
                            .await;
                            break StreamOutcome::Finished {
                                finish_reason: "stop".to_string(),
                                usage,
                            };
                        }
                    }
                    SequenceEvent::Finished {
                        reason,
                        prompt_tokens,
                        cached_prefix_tokens,
                        completion_tokens,
                        ..
                    } => {
                        if reason == FinishReason::Cancelled {
                            break StreamOutcome::Failed("request cancelled by server".into());
                        }
                        match decoder.flush(&tokenizer, reason) {
                            Ok(rem) if !rem.is_empty() => {
                                let rem_deltas = if structured_output {
                                    vec![OutputDelta::Content(rem)]
                                } else {
                                    parser.push(&rem)
                                };
                                for d in rem_deltas {
                                    if !emit_chat_delta(
                                        &sse_tx,
                                        &completion_id,
                                        created,
                                        &model,
                                        &mut sent_role,
                                        d,
                                        None,
                                    )
                                    .await
                                    {
                                        break;
                                    }
                                }
                            }
                            Ok(_) => {}
                            Err(e) => break StreamOutcome::Failed(e.to_string()),
                        }
                        if !structured_output {
                            for d in parser.finish() {
                                if !emit_chat_delta(
                                    &sse_tx,
                                    &completion_id,
                                    created,
                                    &model,
                                    &mut sent_role,
                                    d,
                                    None,
                                )
                                .await
                                {
                                    break;
                                }
                            }
                        }
                        let fr = if !structured_output
                            && parser.tool_call_count() > 0
                            && reason != FinishReason::Length
                        {
                            "tool_calls".to_string()
                        } else {
                            openai_finish_reason(reason).to_string()
                        };
                        break StreamOutcome::Finished {
                            finish_reason: fr,
                            usage: UsageSummary {
                                prompt_tokens,
                                cached_tokens: cached_prefix_tokens,
                                completion_tokens,
                            },
                        };
                    }
                    SequenceEvent::Error(msg) => {
                        break StreamOutcome::Failed(msg);
                    }
                }
            };

            let outcome = match outcome {
                StreamOutcome::Finished { .. } if !structured_output => match parser.check_finish() {
                    Ok(()) => outcome,
                    Err(e) => StreamOutcome::Failed(e.to_string()),
                },
                _ => outcome,
            };
            match outcome {
                StreamOutcome::Finished {
                    finish_reason,
                    usage,
                } => {
                    let final_chunk = serde_json::json!({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }]
                    });
                    if sse_tx
                        .send(Ok(Event::default().data(final_chunk.to_string())))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    if include_usage {
                        let usage_chunk = serde_json::json!({
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [],
                            "usage": usage.to_openai_json()
                        });
                        if sse_tx
                            .send(Ok(Event::default().data(usage_chunk.to_string())))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
                StreamOutcome::Failed(msg) => {
                    let err = serde_json::json!({
                        "error": {
                            "message": msg,
                            "type": "server_error"
                        }
                    });
                    let _ = sse_tx
                        .send(Ok(Event::default().data(err.to_string())))
                        .await;
                }
                StreamOutcome::Disconnected => {}
            }
        });

        let stream = ReceiverStream::new(sse_rx);
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming JSON response
    let mut decoder = ChatDecoder::new(stop_sequences, thinking_schema);
    let mut raw_text = String::new();
    let mut reasoning = String::new();
    let mut logprob_entries = Vec::new();
    let mut finish_reason: Option<FinishReason> = None;
    let mut prompt_tokens = prompt_len_est;
    let mut cached_prefix_tokens = 0usize;
    let mut completion_tokens = 0usize;

    while let Some(ev) = seq_stream.next().await {
        match ev {
            SequenceEvent::Token(tok_ev) => {
                completion_tokens += 1;
                if want_logprobs {
                    logprob_entries.push(format_logprob(&state.tokenizer, &tok_ev));
                }
                match decoder.push(&state.tokenizer, tok_ev.token_id) {
                    Ok((delta, hit_stop)) => {
                        if decoder.in_reasoning() {
                            reasoning.push_str(&delta);
                        } else {
                            raw_text.push_str(&delta);
                        }
                        if hit_stop {
                            finish_reason = Some(FinishReason::StopSequence);
                            seq_stream.cancel();
                            let usage = drain_usage_after_stop_non_stream(
                                &mut seq_stream,
                                prompt_len_est,
                                completion_tokens,
                            )
                            .await;
                            prompt_tokens = usage.prompt_tokens;
                            cached_prefix_tokens = usage.cached_tokens;
                            completion_tokens = usage.completion_tokens;
                            break;
                        }
                    }
                    Err(e) => return api_error_response(e),
                }
            }
            SequenceEvent::Finished {
                reason,
                prompt_tokens: pt,
                cached_prefix_tokens: ct,
                completion_tokens: comp,
                ..
            } => {
                if reason == FinishReason::Cancelled {
                    return api_error_response(VegaError::Cancelled);
                }
                match decoder.flush(&state.tokenizer, reason) {
                    Ok(rem) => raw_text.push_str(&rem),
                    Err(e) => return api_error_response(e),
                }
                finish_reason = Some(reason);
                prompt_tokens = pt;
                cached_prefix_tokens = ct;
                completion_tokens = comp;
                break;
            }
            SequenceEvent::Error(msg) => return api_error_response(VegaError::Internal(msg)),
        }
    }

    let Some(finish_reason) = finish_reason else {
        return api_error_response(VegaError::Internal(
            "inference stream terminated without terminal event".into(),
        ));
    };

    let (msg, fr) = if structured_output {
        let mut msg = serde_json::json!({
            "role": "assistant",
            "content": raw_text,
        });
        if thinking_schema {
            msg["reasoning_content"] = serde_json::json!(reasoning);
        }
        (msg, openai_finish_reason(finish_reason))
    } else {
        let parsed =
            parse_complete_output_with_tools(&raw_text, starts_in_thinking, &tool_schema);
        if let Err(e) = tool_schema.validate(&parsed) {
            return api_error_response(e);
        }
        let content_val = if !parsed.tool_calls.is_empty() && parsed.content.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::json!(parsed.content)
        };
        let mut msg = serde_json::json!({
            "role": "assistant",
            "content": content_val,
        });
        if let Some(reasoning) = parsed.reasoning_content {
            msg["reasoning_content"] = serde_json::json!(reasoning);
        }
        if !parsed.tool_calls.is_empty() {
            let tcs: Vec<serde_json::Value> = parsed
                .tool_calls
                .iter()
                .map(|tc| {
                    serde_json::json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments_json,
                        }
                    })
                })
                .collect();
            msg["tool_calls"] = serde_json::Value::Array(tcs);
        }
        let fr = if !parsed.tool_calls.is_empty() && finish_reason != FinishReason::Length {
            "tool_calls"
        } else {
            openai_finish_reason(finish_reason)
        };
        (msg, fr)
    };

    let logprobs_field = if want_logprobs {
        serde_json::json!({ "content": logprob_entries })
    } else {
        serde_json::Value::Null
    };

    let usage = UsageSummary {
        prompt_tokens,
        cached_tokens: cached_prefix_tokens,
        completion_tokens,
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": msg,
                "logprobs": logprobs_field,
                "finish_reason": fr
            }],
            "usage": usage.to_openai_json()
        })),
    )
        .into_response()
}

/// `POST /v1/completions`
pub async fn completions_handler(
    State(state): State<AppState>,
    payload: std::result::Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return api_error_response(VegaError::InvalidRequest(rej.body_text())),
    };

    let model = req
        .model
        .clone()
        .unwrap_or_else(|| state.engine.model_id().to_string());

    let max_valid_vocab = state
        .tokenizer
        .vocab_size()
        .min(state.engine.vocab_size());
    let prompt_tokens = match req.prompt {
        PromptInput::Text(ref s) => match state.tokenizer.encode(s, false) {
            Ok(t) => t,
            Err(e) => return api_error_response(e),
        },
        PromptInput::Tokens(ids) => {
            if ids.is_empty() {
                return api_error_response(VegaError::InvalidRequest(
                    "prompt token list must not be empty".into(),
                ));
            }
            for &id in &ids {
                if (id as usize) >= max_valid_vocab {
                    return api_error_response(VegaError::InvalidRequest(format!(
                        "prompt token id {id} is out of range (vocab_size={max_valid_vocab})"
                    )));
                }
            }
            ids.into_iter().map(TokenId::new).collect()
        }
    };

    let want_logprobs = req.logprobs.is_some();
    let top_lp = req.logprobs.unwrap_or(0);
    let mut sampling = match build_sampling_params(
        state.engine.is_nemo(),
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.repetition_penalty,
        req.frequency_penalty,
        req.presence_penalty,
        req.seed,
        want_logprobs,
        top_lp,
        None,
        req.stop.map(StopParam::into_vec).unwrap_or_default(),
        req.ignore_eos,
    ) {
        Ok(s) => s,
        Err(e) => return api_error_response(e),
    };
    if let Err(e) = apply_allowed_token_ids(&mut sampling, req.allowed_token_ids, state.engine.vocab_size()) {
        return api_error_response(e);
    }

    let stop_sequences = sampling.stop_sequences.clone();
    let eos_ids = state.tokenizer.eos_token_ids().to_vec();
    let prompt_len_est = prompt_tokens.len();
    let req_id = alloc_req_id();

    let mut seq_stream = match state
        .engine
        .generate(|cancel_flag, event_tx| InferenceRequest {
            req_id,
            prompt_tokens,
            image_spans: vec![],
            image_embeds: vec![],
            message_boundaries: vec![],
            sampling,
            eos_token_ids: eos_ids,
            grammar: None,
            has_images: false,
            starts_in_thinking: false,
            cancel_flag,
            event_tx,
        })
        .await
    {
        Ok(s) => s,
        Err(e) => return api_error_response(e),
    };

    let completion_id = format!("cmpl-{}", Uuid::new_v4().simple());
    let created = unix_timestamp_secs();

    if req.stream {
        let tokenizer = state.tokenizer.clone();
        let (sse_tx, sse_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);

        tokio::spawn(async move {
            let mut decoder = Utf8StreamDecoder::new(stop_sequences);
            let mut text_offset = 0usize;
            let mut emitted_tokens = 0usize;

            let outcome = loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => {
                        seq_stream.cancel();
                        break StreamOutcome::Disconnected;
                    }
                    maybe_ev = seq_stream.next() => match maybe_ev {
                        Some(ev) => ev,
                        None => break StreamOutcome::Failed("inference stream closed unexpectedly".into()),
                    }
                };

                match ev {
                    SequenceEvent::Token(tok_ev) => {
                        emitted_tokens += 1;
                        let (delta, hit_stop) = match decoder.push(&tokenizer, tok_ev.token_id) {
                            Ok(r) => r,
                            Err(e) => {
                                seq_stream.cancel();
                                break StreamOutcome::Failed(e.to_string());
                            }
                        };
                        let lp_val = if want_logprobs {
                            let lp = format_logprob(&tokenizer, &tok_ev);
                            let mut top_map = serde_json::Map::new();
                            for t in lp.top_logprobs {
                                top_map.insert(t.token, serde_json::json!(t.logprob));
                            }
                            Some(serde_json::json!({
                                "tokens": [lp.token],
                                "token_logprobs": [lp.logprob],
                                "top_logprobs": [serde_json::Value::Object(top_map)],
                                "text_offset": [text_offset]
                            }))
                        } else {
                            None
                        };
                        text_offset += delta.len();

                        let chunk = serde_json::json!({
                            "id": completion_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "text": delta,
                                "logprobs": lp_val,
                                "finish_reason": null
                            }]
                        });
                        if sse_tx
                            .send(Ok(Event::default().data(chunk.to_string())))
                            .await
                            .is_err()
                        {
                            seq_stream.cancel();
                            break StreamOutcome::Disconnected;
                        }
                        if hit_stop {
                            seq_stream.cancel();
                            let usage = drain_usage_after_stop(
                                &mut seq_stream,
                                &sse_tx,
                                prompt_len_est,
                                emitted_tokens,
                            )
                            .await;
                            break StreamOutcome::Finished {
                                finish_reason: "stop".to_string(),
                                usage,
                            };
                        }
                    }
                    SequenceEvent::Finished {
                        reason,
                        prompt_tokens,
                        cached_prefix_tokens,
                        completion_tokens,
                        ..
                    } => {
                        if reason == FinishReason::Cancelled {
                            break StreamOutcome::Failed("request cancelled by server".into());
                        }
                        match decoder.flush(&tokenizer) {
                            Ok(rem) if !rem.is_empty() => {
                                let chunk = serde_json::json!({
                                    "id": completion_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model,
                                    "choices": [{ "index": 0, "text": rem, "logprobs": null, "finish_reason": null }]
                                });
                                if sse_tx
                                    .send(Ok(Event::default().data(chunk.to_string())))
                                    .await
                                    .is_err()
                                {
                                    break StreamOutcome::Disconnected;
                                }
                            }
                            Ok(_) => {}
                            Err(e) => break StreamOutcome::Failed(e.to_string()),
                        }
                        break StreamOutcome::Finished {
                            finish_reason: openai_finish_reason(reason).to_string(),
                            usage: UsageSummary {
                                prompt_tokens,
                                cached_tokens: cached_prefix_tokens,
                                completion_tokens,
                            },
                        };
                    }
                    SequenceEvent::Error(msg) => {
                        break StreamOutcome::Failed(msg);
                    }
                }
            };

            match outcome {
                StreamOutcome::Finished { finish_reason, .. } => {
                    let final_chunk = serde_json::json!({
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{ "index": 0, "text": "", "logprobs": null, "finish_reason": finish_reason }]
                    });
                    if sse_tx
                        .send(Ok(Event::default().data(final_chunk.to_string())))
                        .await
                        .is_ok()
                    {
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    }
                }
                StreamOutcome::Failed(msg) => {
                    let _ = sse_tx
                        .send(Ok(Event::default().data(
                            serde_json::json!({
                                "error": { "message": msg, "type": "server_error" }
                            })
                            .to_string(),
                        )))
                        .await;
                }
                StreamOutcome::Disconnected => {}
            }
        });

        return Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let mut decoder = Utf8StreamDecoder::new(stop_sequences);
    let mut text = String::new();
    let mut tokens_out = Vec::new();
    let mut token_logprobs = Vec::new();
    let mut top_logprobs_list = Vec::new();
    let mut text_offsets = Vec::new();
    let mut finish_reason: Option<FinishReason> = None;
    let mut prompt_tokens_cnt = prompt_len_est;
    let mut cached_tokens_cnt = 0usize;
    let mut completion_tokens_cnt = 0usize;

    while let Some(ev) = seq_stream.next().await {
        match ev {
            SequenceEvent::Token(tok_ev) => {
                completion_tokens_cnt += 1;
                let offset_before = text.len();
                if want_logprobs {
                    let lp = format_logprob(&state.tokenizer, &tok_ev);
                    tokens_out.push(lp.token);
                    token_logprobs.push(lp.logprob);
                    text_offsets.push(offset_before);
                    let mut map = serde_json::Map::new();
                    for t in lp.top_logprobs {
                        map.insert(t.token, serde_json::json!(t.logprob));
                    }
                    top_logprobs_list.push(serde_json::Value::Object(map));
                }
                match decoder.push(&state.tokenizer, tok_ev.token_id) {
                    Ok((delta, hit_stop)) => {
                        text.push_str(&delta);
                        if hit_stop {
                            finish_reason = Some(FinishReason::StopSequence);
                            seq_stream.cancel();
                            let usage = drain_usage_after_stop_non_stream(
                                &mut seq_stream,
                                prompt_len_est,
                                completion_tokens_cnt,
                            )
                            .await;
                            prompt_tokens_cnt = usage.prompt_tokens;
                            cached_tokens_cnt = usage.cached_tokens;
                            completion_tokens_cnt = usage.completion_tokens;
                            break;
                        }
                    }
                    Err(e) => return api_error_response(e),
                }
            }
            SequenceEvent::Finished {
                reason,
                prompt_tokens,
                cached_prefix_tokens,
                completion_tokens,
                ..
            } => {
                if reason == FinishReason::Cancelled {
                    return api_error_response(VegaError::Cancelled);
                }
                match decoder.flush(&state.tokenizer) {
                    Ok(rem) => text.push_str(&rem),
                    Err(e) => return api_error_response(e),
                }
                finish_reason = Some(reason);
                prompt_tokens_cnt = prompt_tokens;
                cached_tokens_cnt = cached_prefix_tokens;
                completion_tokens_cnt = completion_tokens;
                break;
            }
            SequenceEvent::Error(msg) => return api_error_response(VegaError::Internal(msg)),
        }
    }

    let Some(finish_reason) = finish_reason else {
        return api_error_response(VegaError::Internal(
            "inference stream terminated without terminal event".into(),
        ));
    };

    let logprobs_val = if want_logprobs {
        serde_json::json!({
            "tokens": tokens_out,
            "token_logprobs": token_logprobs,
            "top_logprobs": top_logprobs_list,
            "text_offset": text_offsets
        })
    } else {
        serde_json::Value::Null
    };

    let usage = UsageSummary {
        prompt_tokens: prompt_tokens_cnt,
        cached_tokens: cached_tokens_cnt,
        completion_tokens: completion_tokens_cnt,
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "logprobs": logprobs_val,
                "finish_reason": openai_finish_reason(finish_reason)
            }],
            "usage": usage.to_openai_json()
        })),
    )
        .into_response()
}

async fn drain_usage_after_stop(
    seq_stream: &mut SequenceStream,
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    fallback_prompt: usize,
    fallback_completion: usize,
) -> UsageSummary {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(250);
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        tokio::select! {
            biased;
            _ = sse_tx.closed() => break,
            _ = tokio::time::sleep(remaining) => break,
            ev = seq_stream.next() => match ev {
                Some(SequenceEvent::Finished {
                    prompt_tokens,
                    cached_prefix_tokens,
                    completion_tokens,
                    ..
                }) => {
                    return UsageSummary {
                        prompt_tokens,
                        cached_tokens: cached_prefix_tokens,
                        completion_tokens: completion_tokens.min(fallback_completion),
                    };
                }
                Some(SequenceEvent::Token(_)) => continue,
                _ => break,
            }
        }
    }
    UsageSummary {
        prompt_tokens: fallback_prompt,
        cached_tokens: 0,
        completion_tokens: fallback_completion,
    }
}

async fn drain_usage_after_stop_non_stream(
    seq_stream: &mut SequenceStream,
    fallback_prompt: usize,
    fallback_completion: usize,
) -> UsageSummary {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(250);
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        match tokio::time::timeout(remaining, seq_stream.next()).await {
            Ok(Some(SequenceEvent::Finished {
                prompt_tokens,
                cached_prefix_tokens,
                completion_tokens,
                ..
            })) => {
                return UsageSummary {
                    prompt_tokens,
                    cached_tokens: cached_prefix_tokens,
                    completion_tokens: completion_tokens.min(fallback_completion),
                };
            }
            Ok(Some(SequenceEvent::Token(_))) => continue,
            _ => break,
        }
    }
    UsageSummary {
        prompt_tokens: fallback_prompt,
        cached_tokens: 0,
        completion_tokens: fallback_completion,
    }
}

#[allow(clippy::too_many_arguments)]
async fn emit_chat_delta(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    completion_id: &str,
    created: u64,
    model: &str,
    sent_role: &mut bool,
    delta: OutputDelta,
    logprobs: Option<serde_json::Value>,
) -> bool {
    let Some(payload) = chat_delta_payload(delta) else {
        return true;
    };
    let mut delta_obj = serde_json::Map::new();
    if !*sent_role {
        delta_obj.insert("role".into(), serde_json::json!("assistant"));
        *sent_role = true;
    }
    delta_obj.extend(payload);
    let chunk = serde_json::json!({
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": serde_json::Value::Object(delta_obj),
            "logprobs": logprobs,
            "finish_reason": null
        }]
    });
    sse_tx
        .send(Ok(Event::default().data(chunk.to_string())))
        .await
        .is_ok()
}

/// `choices[0].delta` fields for one parser delta (`None`: nothing to send). Tool calls follow the
/// OpenAI streaming contract: the first chunk of a call carries `id`, `type` and `name` with empty
/// `arguments`; later chunks carry only `index` and the next `arguments` fragment.
pub(crate) fn chat_delta_payload(
    delta: OutputDelta,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let mut obj = serde_json::Map::new();
    match delta {
        OutputDelta::Content(s) => {
            obj.insert("content".into(), serde_json::json!(s));
        }
        OutputDelta::Reasoning(s) => {
            obj.insert("reasoning_content".into(), serde_json::json!(s));
        }
        OutputDelta::ToolCallStart { index, id, name } => {
            obj.insert(
                "tool_calls".into(),
                serde_json::json!([{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": "" }
                }]),
            );
        }
        OutputDelta::ToolCallArgs { index, fragment } => {
            obj.insert(
                "tool_calls".into(),
                serde_json::json!([{
                    "index": index,
                    "function": { "arguments": fragment }
                }]),
            );
        }
        OutputDelta::ToolCallEnd { .. } => return None,
    }
    Some(obj)
}

fn token_display_and_bytes(tokenizer: &VegaTokenizer, id: TokenId) -> (String, Vec<u8>) {
    if let Some(raw) = tokenizer.raw_token_bytes(id) {
        let token_str = match std::str::from_utf8(raw) {
            Ok(s) => s.to_string(),
            Err(_) => tokenizer
                .id_to_token(id)
                .unwrap_or_else(|| String::from_utf8_lossy(raw).into_owned()),
        };
        (token_str, raw.to_vec())
    } else {
        let s = tokenizer
            .decode(&[id], false)
            .unwrap_or_else(|_| format!("<tok:{}>", id.as_u32()));
        let b = s.as_bytes().to_vec();
        (s, b)
    }
}

fn format_logprob(tokenizer: &VegaTokenizer, ev: &GeneratedTokenEvent) -> OpenAiLogprobEntry {
    let (token, bytes) = token_display_and_bytes(tokenizer, ev.token_id);
    let top_logprobs = ev
        .top_logprobs
        .iter()
        .map(|tlp| {
            let (s, b) = token_display_and_bytes(tokenizer, tlp.token_id);
            OpenAiTopLogprob {
                bytes: b,
                token: s,
                token_id: tlp.token_id.as_u32(),
                logprob: tlp.logprob,
            }
        })
        .collect();
    OpenAiLogprobEntry {
        bytes,
        token,
        token_id: ev.token_id.as_u32(),
        logprob: ev.logprob,
        top_logprobs,
    }
}

pub(crate) fn resolve_thinking_and_effort(
    explicit_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> (bool, Option<&str>) {
    match (explicit_thinking, reasoning_effort) {
        (Some(false), _) => (false, None),
        (None, Some(eff)) if eff.eq_ignore_ascii_case("none") => (false, None),
        (Some(true), Some(eff)) if eff.eq_ignore_ascii_case("none") => (false, None),
        (Some(true), Some(eff)) => (true, Some(eff)),
        (Some(true), None) => (true, None),
        (None, Some(eff)) => (true, Some(eff)),
        (None, None) => (false, None),
    }
}

pub(crate) async fn encode_and_expand_images(
    state: &AppState,
    normalized: &[NormalizedMessage],
    rendered: crate::chat_template::RenderedPrompt,
) -> Result<crate::chat_template::RenderedPrompt> {
    let raw_images: Vec<Vec<u8>> = normalized
        .iter()
        .flat_map(|m| m.image_payloads.iter().cloned())
        .collect();
    if raw_images.is_empty() {
        return Ok(rendered);
    }
    let mut encoded = Vec::with_capacity(raw_images.len());
    for raw in raw_images {
        encoded.push(state.engine.encode_image_bytes(raw).await?);
    }
    expand_rendered_images(rendered, &encoded, &state.tokenizer)
}

fn parse_tool_calls_arguments(calls: Option<&[serde_json::Value]>) -> Option<Vec<serde_json::Value>> {
    let calls = calls?;
    let mut out = Vec::with_capacity(calls.len());
    for tc in calls {
        let mut cloned = tc.clone();
        if let Some(func) = cloned.get_mut("function").and_then(|f| f.as_object_mut()) {
            if let Some(arg_str) = func.get("arguments").and_then(|a| a.as_str()) {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(arg_str) {
                    if parsed.is_object() {
                        func.insert("arguments".into(), parsed);
                    }
                }
            }
        } else if let Some(obj) = cloned.as_object_mut() {
            if let Some(arg_str) = obj.get("arguments").and_then(|a| a.as_str()) {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(arg_str) {
                    if parsed.is_object() {
                        obj.insert("arguments".into(), parsed);
                    }
                }
            }
        }
        out.push(cloned);
    }
    Some(out)
}

async fn normalize_openai_messages(msgs: &[OpenAiMessage]) -> Result<Vec<NormalizedMessage>> {
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        let mut content = String::new();
        let mut image_payloads = Vec::new();
        match &m.content {
            None => {}
            Some(MessageContent::Text(s)) => content.push_str(s),
            Some(MessageContent::Parts(parts)) => {
                for p in parts {
                    match p {
                        ContentPart::Text { text } => content.push_str(text),
                        ContentPart::ImageUrl { image_url } => {
                            let bytes = resolve_image_url(&image_url.url).await?;
                            image_payloads.push(bytes);
                            content.push_str(IMAGE_PLACEHOLDER);
                        }
                    }
                }
            }
        }
        out.push(NormalizedMessage {
            role: m.role.clone(),
            content,
            tool_calls: parse_tool_calls_arguments(m.tool_calls.as_deref()),
            tool_call_id: m.tool_call_id.clone(),
            image_payloads,
        });
    }
    Ok(out)
}

pub(crate) async fn resolve_image_url(url: &str) -> Result<Vec<u8>> {
    if url.starts_with("data:") {
        return decode_strict_image_data_url(url);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| VegaError::InvalidRequest(format!("HTTP client error: {e}")))?;
        let resp = client
            .get(url)
            .send()
            .await
            .map_err(|e| VegaError::InvalidRequest(format!("failed to download image URL: {e}")))?;
        if !resp.status().is_success() {
            return Err(VegaError::InvalidRequest(format!(
                "image URL returned HTTP {}",
                resp.status()
            )));
        }
        if let Some(cl) = resp.content_length() {
            if cl as usize > MAX_IMAGE_PAYLOAD_BYTES {
                return Err(VegaError::InvalidRequest(format!(
                    "image URL content length {cl} exceeds maximum allowed size ({MAX_IMAGE_PAYLOAD_BYTES} bytes)"
                )));
            }
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| VegaError::InvalidRequest(format!("failed to read image URL body: {e}")))?;
        if bytes.is_empty() {
            return Err(VegaError::InvalidRequest(
                "downloaded image URL body is empty".into(),
            ));
        }
        if bytes.len() > MAX_IMAGE_PAYLOAD_BYTES {
            return Err(VegaError::InvalidRequest(format!(
                "downloaded image ({} bytes) exceeds maximum allowed size ({MAX_IMAGE_PAYLOAD_BYTES} bytes)",
                bytes.len()
            )));
        }
        return Ok(bytes.to_vec());
    }
    Err(VegaError::InvalidRequest(
        "image_url must be a base64 data:image/... URI or http(s):// URL".into(),
    ))
}

pub(crate) fn decode_strict_image_data_url(url: &str) -> Result<Vec<u8>> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(VegaError::InvalidRequest(
            "image_url must be a valid base64 data URI (e.g. data:image/png;base64,...)".into(),
        ));
    };
    let Some((meta, b64)) = rest.split_once(";base64,") else {
        return Err(VegaError::InvalidRequest(
            "image_url data URI must specify ';base64,' encoding".into(),
        ));
    };
    if !meta.starts_with("image/") {
        return Err(VegaError::InvalidRequest(format!(
            "unsupported image MIME type '{meta}'"
        )));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| VegaError::InvalidRequest(format!("invalid base64 image payload: {e}")))?;
    if decoded.is_empty() {
        return Err(VegaError::InvalidRequest(
            "image payload must not be empty".into(),
        ));
    }
    Ok(decoded)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sampling_params(
    nemo: bool,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    logprobs: bool,
    top_logprobs: usize,
    logit_bias: Option<&HashMap<String, f32>>,
    stop_sequences: Vec<String>,
    ignore_eos: bool,
) -> Result<SamplingParams> {
    let mut parsed_bias = HashMap::new();
    if let Some(lb) = logit_bias {
        for (k, &v) in lb {
            let id: u32 = k
                .parse()
                .map_err(|_| VegaError::InvalidRequest(format!("invalid logit_bias key '{k}'")))?;
            parsed_bias.insert(id, v);
        }
    }
    let params = SamplingParams {
        max_tokens: max_tokens.unwrap_or(8192),
        temperature: temperature.unwrap_or(1.0),
        top_p: top_p.unwrap_or(if nemo { 1.0 } else { 0.95 }),
        top_k: top_k.unwrap_or(if nemo { 0 } else { 20 }),
        min_p: min_p.unwrap_or(if nemo { 0.005 } else { 0.0 }),
        repetition_penalty: repetition_penalty.unwrap_or(1.0),
        frequency_penalty: frequency_penalty.unwrap_or(0.0),
        presence_penalty: presence_penalty.unwrap_or(0.0),
        seed,
        logprobs,
        top_logprobs,
        logprob_token_ids: Vec::new(),
        shared_prefix_hint: false,
        logit_bias: parsed_bias,
        allowed_token_ids: Vec::new(),
        stop_sequences,
        stop_token_ids: Vec::new(),
        ignore_eos,
    };
    params.validate()?;
    Ok(params)
}

fn apply_allowed_token_ids(
    sampling: &mut SamplingParams,
    allowed: Option<Vec<u32>>,
    vocab_size: usize,
) -> Result<()> {
    let Some(ids) = allowed else {
        return Ok(());
    };
    if ids.is_empty() {
        return Err(VegaError::InvalidRequest(
            "allowed_token_ids must not be empty".into(),
        ));
    }
    let mut dedup = Vec::with_capacity(ids.len());
    for id in ids {
        if (id as usize) >= vocab_size {
            return Err(VegaError::InvalidRequest(format!(
                "allowed_token_ids contains out-of-range token id {id} (vocab_size={vocab_size})"
            )));
        }
        if !dedup.contains(&id) {
            dedup.push(id);
        }
    }
    sampling.allowed_token_ids = dedup;
    sampling.validate()
}

fn openai_finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::Stop | FinishReason::StopSequence | FinishReason::GrammarStop => "stop",
        FinishReason::Cancelled => "cancelled",
    }
}

pub(crate) fn api_error_response(err: VegaError) -> Response {
    let (status, err_type) = match &err {
        VegaError::InvalidRequest(_)
        | VegaError::Grammar(_)
        | VegaError::Template(_)
        | VegaError::Tokenizer(_) => (StatusCode::BAD_REQUEST, "invalid_request_error"),
        VegaError::CapacityExhausted(_) => (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error"),
        VegaError::Cancelled => (StatusCode::SERVICE_UNAVAILABLE, "cancelled_error"),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "server_error"),
    };
    (
        status,
        Json(serde_json::json!({
            "error": {
                "message": err.to_string(),
                "type": err_type
            }
        })),
    )
        .into_response()
}
