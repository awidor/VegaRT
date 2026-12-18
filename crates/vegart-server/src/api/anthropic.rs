use std::convert::Infallible;
use super::policy::{SamplingProfile, ToolPlan};
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;
use vegart_core::VegaError;
use vegart_runtime::{FinishReason, InferenceRequest, SequenceEvent, SequenceStream};

use crate::api::openai::{
    alloc_req_id, build_sampling_params, decode_strict_image_data_url, encode_and_expand_images,
    resolve_image_url,
};
use crate::chat_template::{IMAGE_PLACEHOLDER, NormalizedMessage};
use crate::output_parser::{
    OutputDelta, StreamingOutputParser, parse_complete_output_with_tools,
};
use crate::router::AppState;
use crate::tokenizer::Utf8StreamDecoder;

const SSE_CHANNEL_CAPACITY: usize = 128;

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Clone, Debug, Deserialize)]
pub struct AnthropicTextBlock {
    pub text: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicInputBlock>),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicToolResultBlock>),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type")]
pub enum AnthropicToolResultBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image")]
    Image { source: AnthropicImageSource },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type")]
pub enum AnthropicInputBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image")]
    Image { source: AnthropicImageSource },
    #[serde(rename = "tool_result")]
    ToolResult {
        #[serde(default)]
        tool_use_id: Option<String>,
        #[serde(default)]
        content: Option<AnthropicToolResultContent>,
        #[serde(default)]
        is_error: Option<bool>,
    },
    // Historical thought blocks are never user instructions or a request to enable thinking.
    #[serde(rename = "thinking")]
    Thinking { thinking: String },
    #[serde(rename = "redacted_thinking")]
    RedactedThinking { data: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        #[serde(default)]
        id: Option<String>,
        name: String,
        #[serde(default)]
        input: serde_json::Value,
    },
}

#[derive(Clone, Debug, Deserialize)]
pub struct AnthropicImageSource {
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub media_type: Option<String>,
    #[serde(default)]
    pub data: String,
    #[serde(default)]
    pub url: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicContent,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AnthropicThinking {
    #[serde(rename = "type")]
    pub kind: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AnthropicOutputConfig {
    pub effort: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub max_tokens: usize,
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub stable_tools: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub(crate) sampling_profile: Option<SamplingProfile>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub thinking: Option<AnthropicThinking>,
    pub output_config: Option<AnthropicOutputConfig>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AnthropicCountTokensRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub stable_tools: bool,
    #[serde(default)]
    pub thinking: Option<AnthropicThinking>,
    pub output_config: Option<AnthropicOutputConfig>,
}

enum AnthStreamOutcome {
    Finished {
        stop_reason: &'static str,
        stop_sequence: Option<String>,
        output_tokens: usize,
        cached_tokens: usize,
    },
    Failed {
        err_type: &'static str,
        message: String,
    },
    Disconnected,
}

/// `POST /v1/messages` — Native Anthropic Messages API (streaming SSE + non-streaming JSON).
pub async fn messages_handler(
    State(state): State<AppState>,
    payload: std::result::Result<Json<AnthropicMessagesRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return anthropic_error_response(VegaError::InvalidRequest(rej.body_text())),
    };

    let model = req
        .model
        .clone()
        .unwrap_or_else(|| state.engine.model_id().to_string());

    let mut normalized = match normalize_anthropic_messages(req.system.as_ref(), &req.messages).await {
        Ok(m) => m,
        Err(e) => return anthropic_error_response(e),
    };

    let (enable_thinking, effort) = match resolve_anthropic_thinking(
        req.thinking.as_ref(),
        req.output_config.as_ref(),
        state.tokenizer.is_tekken(),
    ) {
        Ok(options) => options,
        Err(e) => return anthropic_error_response(e),
    };

    let converted_tools = convert_anthropic_tools(req.tools.as_deref());
    let plan = match ToolPlan::prepare(
        &state,
        converted_tools,
        req.tool_choice.as_ref(),
        req.stable_tools,
        &mut normalized,
    ) {
        Ok(plan) => plan,
        Err(e) => return anthropic_error_response(e),
    };
    let effective_tools = plan.tools;
    let tool_schema = plan.policy;

    let rendered = match state.template.render_and_tokenize_with_options(
        &normalized,
        effective_tools.as_deref(),
        true,
        enable_thinking,
        effort,
        &state.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return anthropic_error_response(e),
    };

    let rendered = match encode_and_expand_images(&state, &normalized, rendered).await {
        Ok(r) => r,
        Err(e) => return anthropic_error_response(e),
    };

    let sampling = match build_sampling_params(
        state.engine.is_nemo(),
        Some(req.max_tokens),
        req.temperature.or(req.sampling_profile.map(SamplingProfile::temperature)),
        req.top_p,
        req.top_k,
        None,
        None,
        None,
        None,
        None,
        false,
        0,
        None,
        req.stop_sequences.clone(),
        false,
    ) {
        Ok(s) => s,
        Err(e) => return anthropic_error_response(e),
    };

    let stop_sequences = sampling.stop_sequences.clone();
    let eos_ids = state.tokenizer.eos_token_ids().to_vec();
    let prompt_len_est = rendered.prompt_tokens.len();
    let starts_in_thinking = rendered.starts_in_thinking;
    let req_id = alloc_req_id();

    let mut seq_stream = match state
        .engine
        .generate(|cancel_flag, event_tx| InferenceRequest {
            req_id,
            prompt_tokens: rendered.prompt_tokens,
            image_spans: rendered.image_spans,
            image_embeds: rendered.image_embeds,
            message_boundaries: rendered.message_boundaries,
            sampling,
            eos_token_ids: eos_ids,
            grammar: None,
            has_images: rendered.has_images,
            starts_in_thinking,
            cancel_flag,
            event_tx,
        })
        .await
    {
        Ok(s) => s,
        Err(e) => return anthropic_error_response(e),
    };

    let msg_id = format!("msg_{}", Uuid::new_v4().simple());

    if req.stream {
        let tokenizer = state.tokenizer.clone();
        let (sse_tx, sse_rx) =
            mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);

        tokio::spawn(async move {
            let start_ev = serde_json::json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model,
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": prompt_len_est, "output_tokens": 0 }
                }
            });
            if sse_tx
                .send(Ok(Event::default()
                    .event("message_start")
                    .data(start_ev.to_string())))
                .await
                .is_err()
            {
                seq_stream.cancel();
                return;
            }

            let mut decoder = Utf8StreamDecoder::new(stop_sequences);
            let mut parser = StreamingOutputParser::with_tools(starts_in_thinking, tool_schema);
            let mut open_block: Option<(usize, &'static str)> = None;
            let mut next_block_idx = 0usize;
            let mut had_tool_use = false;
            let mut output_tokens = 0usize;

            let outcome = loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => {
                        seq_stream.cancel();
                        break AnthStreamOutcome::Disconnected;
                    }
                    maybe_ev = seq_stream.next() => match maybe_ev {
                        Some(ev) => ev,
                        None => break AnthStreamOutcome::Failed {
                            err_type: "api_error",
                            message: "inference stream closed unexpectedly".into(),
                        },
                    }
                };

                match ev {
                    SequenceEvent::Token(tok_ev) => {
                        output_tokens += 1;
                        let (delta, hit_stop) = match decoder.push(&tokenizer, tok_ev.token_id) {
                            Ok(r) => r,
                            Err(e) => {
                                seq_stream.cancel();
                                break AnthStreamOutcome::Failed {
                                    err_type: "api_error",
                                    message: e.to_string(),
                                };
                            }
                        };
                        if !delta.is_empty() {
                            for d in parser.push(&delta) {
                                if !emit_anthropic_delta(
                                    &sse_tx,
                                    &mut open_block,
                                    &mut next_block_idx,
                                    &mut had_tool_use,
                                    d,
                                )
                                .await
                                {
                                    seq_stream.cancel();
                                    break;
                                }
                            }
                            if let Some(error) = parser.failure() {
                                seq_stream.cancel();
                                break AnthStreamOutcome::Failed { err_type: "api_error", message: error.to_owned() };
                            }
                            if sse_tx.is_closed() {
                                seq_stream.cancel();
                                break AnthStreamOutcome::Disconnected;
                            }
                        }
                        if hit_stop {
                            for d in parser.finish() {
                                if !emit_anthropic_delta(
                                    &sse_tx,
                                    &mut open_block,
                                    &mut next_block_idx,
                                    &mut had_tool_use,
                                    d,
                                )
                                .await
                                {
                                    seq_stream.cancel();
                                    break;
                                }
                            }
                            let stop_seq = decoder.hit_stop_sequence().map(str::to_string);
                            seq_stream.cancel();
                            let (comp_toks, cached_toks) =
                                drain_anthropic_stop_usage(&mut seq_stream, &sse_tx, output_tokens)
                                    .await;
                            break AnthStreamOutcome::Finished {
                                stop_reason: "stop_sequence",
                                stop_sequence: stop_seq,
                                output_tokens: comp_toks,
                                cached_tokens: cached_toks,
                            };
                        }
                    }
                    SequenceEvent::Finished {
                        reason,
                        cached_prefix_tokens,
                        completion_tokens,
                        ..
                    } => {
                        if reason == FinishReason::Cancelled {
                            break AnthStreamOutcome::Failed {
                                err_type: "overloaded_error",
                                message: "request cancelled by server".into(),
                            };
                        }
                        match decoder.flush(&tokenizer) {
                            Ok(rem) if !rem.is_empty() => {
                                for d in parser.push(&rem) {
                                    if !emit_anthropic_delta(
                                        &sse_tx,
                                        &mut open_block,
                                        &mut next_block_idx,
                                        &mut had_tool_use,
                                        d,
                                    )
                                    .await
                                    {
                                        break;
                                    }
                                }
                            }
                            Ok(_) => {}
                            Err(e) => {
                                break AnthStreamOutcome::Failed {
                                    err_type: "api_error",
                                    message: e.to_string(),
                                };
                            }
                        }
                        for d in parser.finish() {
                            if !emit_anthropic_delta(
                                &sse_tx,
                                &mut open_block,
                                &mut next_block_idx,
                                &mut had_tool_use,
                                d,
                            )
                            .await
                            {
                                break;
                            }
                        }
                        let stop_reason = if had_tool_use && reason != FinishReason::Length {
                            "tool_use"
                        } else {
                            anthropic_stop_reason(reason)
                        };
                        break AnthStreamOutcome::Finished {
                            stop_reason,
                            stop_sequence: None,
                            output_tokens: completion_tokens,
                            cached_tokens: cached_prefix_tokens,
                        };
                    }
                    SequenceEvent::Error(msg) => {
                        break AnthStreamOutcome::Failed {
                            err_type: "api_error",
                            message: msg,
                        };
                    }
                }
            };

            let outcome = match outcome {
                AnthStreamOutcome::Finished { .. } => match parser.check_finish() {
                    Ok(()) => outcome,
                    Err(e) => AnthStreamOutcome::Failed { err_type: "api_error", message: e.to_string() },
                },
                _ => outcome,
            };
            match outcome {
                AnthStreamOutcome::Finished {
                    stop_reason,
                    stop_sequence,
                    output_tokens,
                    cached_tokens,
                } => {
                    if let Some((old_idx, _)) = open_block.take() {
                        if sse_tx
                            .send(Ok(Event::default().event("content_block_stop").data(
                                serde_json::json!({
                                    "type": "content_block_stop",
                                    "index": old_idx
                                })
                                .to_string(),
                            )))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }

                    if sse_tx
                        .send(Ok(Event::default().event("message_delta").data(
                            serde_json::json!({
                                "type": "message_delta",
                                "delta": {
                                    "stop_reason": stop_reason,
                                    "stop_sequence": stop_sequence
                                },
                                "usage": {
                                    "output_tokens": output_tokens,
                                    "cache_read_input_tokens": cached_tokens
                                }
                            })
                            .to_string(),
                        )))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    let _ = sse_tx
                        .send(Ok(Event::default()
                            .event("message_stop")
                            .data(serde_json::json!({ "type": "message_stop" }).to_string())))
                        .await;
                }
                AnthStreamOutcome::Failed { err_type, message } => {
                    // Never fall through to message_delta / message_stop on error!
                    let _ = sse_tx
                        .send(Ok(Event::default().event("error").data(
                            serde_json::json!({
                                "type": "error",
                                "error": { "type": err_type, "message": message }
                            })
                            .to_string(),
                        )))
                        .await;
                }
                AnthStreamOutcome::Disconnected => {}
            }
        });

        return Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming JSON Anthropic response
    let mut decoder = Utf8StreamDecoder::new(stop_sequences);
    let mut raw_text = String::new();
    let mut finish_reason: Option<FinishReason> = None;
    let mut prompt_tokens = prompt_len_est;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;

    while let Some(ev) = seq_stream.next().await {
        match ev {
            SequenceEvent::Token(tok_ev) => {
                completion_tokens += 1;
                match decoder.push(&state.tokenizer, tok_ev.token_id) {
                    Ok((delta, hit_stop)) => {
                        raw_text.push_str(&delta);
                        if hit_stop {
                            finish_reason = Some(FinishReason::StopSequence);
                            seq_stream.cancel();
                            let deadline =
                                tokio::time::Instant::now() + Duration::from_millis(250);
                            while let Ok(Some(ev2)) = tokio::time::timeout(
                                deadline.saturating_duration_since(tokio::time::Instant::now()),
                                seq_stream.next(),
                            )
                            .await
                            {
                                if let SequenceEvent::Finished {
                                    prompt_tokens: pt,
                                    cached_prefix_tokens: ct,
                                    completion_tokens: comp,
                                    ..
                                } = ev2
                                {
                                    prompt_tokens = pt;
                                    cached_tokens = ct;
                                    completion_tokens = comp.min(completion_tokens);
                                    break;
                                }
                            }
                            break;
                        }
                    }
                    Err(e) => return anthropic_error_response(e),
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
                    return anthropic_error_response(VegaError::Cancelled);
                }
                match decoder.flush(&state.tokenizer) {
                    Ok(rem) => raw_text.push_str(&rem),
                    Err(e) => return anthropic_error_response(e),
                }
                finish_reason = Some(reason);
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = comp;
                break;
            }
            SequenceEvent::Error(msg) => return anthropic_error_response(VegaError::Internal(msg)),
        }
    }

    let Some(finish_reason) = finish_reason else {
        return anthropic_error_response(VegaError::Internal(
            "inference stream terminated without terminal event".into(),
        ));
    };

    let parsed = parse_complete_output_with_tools(&raw_text, starts_in_thinking, &tool_schema);
    if let Err(e) = tool_schema.validate(&parsed) {
        return anthropic_error_response(e);
    }
    let mut content_blocks = Vec::new();
    if let Some(thinking) = parsed.reasoning_content {
        content_blocks.push(serde_json::json!({
            "type": "thinking",
            "thinking": thinking
        }));
    }
    if !parsed.content.is_empty() || parsed.tool_calls.is_empty() {
        content_blocks.push(serde_json::json!({
            "type": "text",
            "text": parsed.content
        }));
    }
    for tc in &parsed.tool_calls {
        let input_val: serde_json::Value =
            serde_json::from_str(&tc.arguments_json).unwrap_or(serde_json::json!({}));
        content_blocks.push(serde_json::json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input_val
        }));
    }

    let stop_reason = if !parsed.tool_calls.is_empty() && finish_reason != FinishReason::Length {
        "tool_use"
    } else {
        anthropic_stop_reason(finish_reason)
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": decoder.hit_stop_sequence(),
            "usage": {
                "input_tokens": prompt_tokens,
                "cache_read_input_tokens": cached_tokens,
                "output_tokens": completion_tokens
            }
        })),
    )
        .into_response()
}

/// `POST /v1/messages/count_tokens` — exact prompt + vision token counter without running the GPU.
pub async fn count_tokens_handler(
    State(state): State<AppState>,
    payload: std::result::Result<Json<AnthropicCountTokensRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return anthropic_error_response(VegaError::InvalidRequest(rej.body_text())),
    };
    let _ = &req.model;

    let mut normalized = match normalize_anthropic_messages(req.system.as_ref(), &req.messages).await {
        Ok(m) => m,
        Err(e) => return anthropic_error_response(e),
    };

    let (enable_thinking, effort) = match resolve_anthropic_thinking(
        req.thinking.as_ref(),
        req.output_config.as_ref(),
        state.tokenizer.is_tekken(),
    ) {
        Ok(options) => options,
        Err(e) => return anthropic_error_response(e),
    };

    let converted_tools = convert_anthropic_tools(req.tools.as_deref());
    let plan = match ToolPlan::prepare(
        &state,
        converted_tools,
        req.tool_choice.as_ref(),
        req.stable_tools,
        &mut normalized,
    ) {
        Ok(plan) => plan,
        Err(e) => return anthropic_error_response(e),
    };
    let effective_tools = plan.tools;

    let rendered = match state.template.render_and_tokenize_with_options(
        &normalized,
        effective_tools.as_deref(),
        true,
        enable_thinking,
        effort,
        &state.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return anthropic_error_response(e),
    };

    let mut total_tokens = rendered.prompt_tokens.len();
    for msg in &normalized {
        for raw in &msg.image_payloads {
            match state.engine.estimate_image_tokens(raw) {
                Ok(n_img) => {
                    // Each image placeholder currently occupies 1 `<|image_pad|>` token and
                    // expands to `n_img` pad tokens.
                    total_tokens = total_tokens.saturating_add(n_img.saturating_sub(1));
                }
                Err(e) => return anthropic_error_response(e),
            }
        }
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "input_tokens": total_tokens
        })),
    )
        .into_response()
}

fn resolve_anthropic_thinking<'a>(
    thinking: Option<&AnthropicThinking>,
    output: Option<&'a AnthropicOutputConfig>,
    tekken: bool,
) -> vegart_core::Result<(bool, Option<&'a str>)> {
    let Some(thinking) = thinking else {
        return Ok((false, None));
    };
    let kind = thinking.kind.as_str();
    if kind.eq_ignore_ascii_case("disabled") {
        Ok((false, None))
    } else if kind.eq_ignore_ascii_case("enabled") || kind.eq_ignore_ascii_case("adaptive") {
        let effort = output.filter(|_| tekken).and_then(|cfg| cfg.effort.as_deref());
        Ok((true, effort))
    } else {
        Err(VegaError::InvalidRequest("unsupported thinking type".into()))
    }
}

fn convert_anthropic_tools(tools: Option<&[serde_json::Value]>) -> Option<Vec<serde_json::Value>> {
    let tools = tools?;
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        if t.get("function").is_some() {
            out.push(t.clone());
        } else if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
            let mut func = serde_json::Map::new();
            func.insert("name".into(), serde_json::json!(name));
            if let Some(desc) = t.get("description") {
                func.insert("description".into(), desc.clone());
            }
            if let Some(schema) = t.get("input_schema").or_else(|| t.get("parameters")) {
                func.insert("parameters".into(), schema.clone());
            }
            out.push(serde_json::json!({
                "type": "function",
                "function": serde_json::Value::Object(func),
            }));
        } else {
            out.push(t.clone());
        }
    }
    Some(out)
}

async fn resolve_anthropic_image(source: &AnthropicImageSource) -> vegart_core::Result<Vec<u8>> {
    let is_url = source.kind.as_deref() == Some("url")
        || (source.data.trim().is_empty() && source.url.is_some());
    if is_url {
        let url = source.url.as_deref().ok_or_else(|| {
            VegaError::InvalidRequest("Anthropic url image source requires 'url' field".into())
        })?;
        return resolve_image_url(url).await;
    }
    if source.data.starts_with("data:") {
        return decode_strict_image_data_url(&source.data);
    }
    let media = source.media_type.as_deref().unwrap_or("image/png");
    decode_strict_image_data_url(&format!("data:{media};base64,{}", source.data))
}

async fn normalize_anthropic_messages(
    system: Option<&AnthropicSystem>,
    messages: &[AnthropicMessage],
) -> vegart_core::Result<Vec<NormalizedMessage>> {
    let mut normalized = Vec::new();
    if let Some(sys) = system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s.clone(),
            AnthropicSystem::Blocks(blocks) => blocks
                .iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if !sys_text.is_empty() {
            normalized.push(NormalizedMessage {
                role: "system".into(),
                content: sys_text,
                tool_calls: None,
                tool_call_id: None,
                image_payloads: vec![],
            });
        }
    }

    for m in messages {
        match &m.content {
            AnthropicContent::Text(s) => {
                normalized.push(NormalizedMessage {
                    role: m.role.clone(),
                    content: s.clone(),
                    tool_calls: None,
                    tool_call_id: None,
                    image_payloads: vec![],
                });
            }
            AnthropicContent::Blocks(blocks) => {
                let mut text_parts = String::new();
                let mut text_images: Vec<Vec<u8>> = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results: Vec<(Option<String>, String, Vec<Vec<u8>>)> = Vec::new();

                for b in blocks {
                    match b {
                        AnthropicInputBlock::Text { text } => text_parts.push_str(text),
                        AnthropicInputBlock::Image { source } => {
                            let bytes = resolve_anthropic_image(source).await?;
                            text_images.push(bytes);
                            text_parts.push_str(IMAGE_PLACEHOLDER);
                        }
                        AnthropicInputBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        } => {
                            let mut tr_images = Vec::new();
                            let body = match content {
                                None => String::new(),
                                Some(AnthropicToolResultContent::Text(s)) => s.clone(),
                                Some(AnthropicToolResultContent::Blocks(parts)) => {
                                    let mut acc = Vec::with_capacity(parts.len());
                                    for p in parts {
                                        match p {
                                            AnthropicToolResultBlock::Text { text } => {
                                                acc.push(text.clone());
                                            }
                                            AnthropicToolResultBlock::Image { source } => {
                                                let bytes = resolve_anthropic_image(source).await?;
                                                tr_images.push(bytes);
                                                acc.push(IMAGE_PLACEHOLDER.to_string());
                                            }
                                        }
                                    }
                                    acc.join("\n")
                                }
                            };
                            let formatted = if is_error.unwrap_or(false) {
                                format!("[tool_error] {body}")
                            } else {
                                body
                            };
                            tool_results.push((tool_use_id.clone(), formatted, tr_images));
                        }
                        AnthropicInputBlock::Thinking { .. } | AnthropicInputBlock::RedactedThinking { .. } => {
                            if m.role != "assistant" {
                                return Err(VegaError::InvalidRequest("thinking blocks require the assistant role".into()));
                            }
                        }
                        AnthropicInputBlock::ToolUse { id, name, input } => {
                            let mut obj = serde_json::json!({
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": input,
                                }
                            });
                            if let Some(tc_id) = id {
                                obj["id"] = serde_json::json!(tc_id);
                            }
                            tool_calls.push(obj);
                        }
                    }
                }

                // Emit tool_result blocks as dedicated `role: "tool"` messages preserving `tool_call_id`
                // so the Qwen3 template wraps them cleanly in `<tool_response>` turns!
                for (tc_id, result_body, tr_images) in tool_results {
                    normalized.push(NormalizedMessage {
                        role: "tool".into(),
                        content: result_body,
                        tool_calls: None,
                        tool_call_id: tc_id,
                        image_payloads: tr_images,
                    });
                }

                if !text_parts.is_empty()
                    || !text_images.is_empty()
                    || !tool_calls.is_empty()
                    || blocks.is_empty()
                {
                    normalized.push(NormalizedMessage {
                        role: m.role.clone(),
                        content: text_parts,
                        tool_calls: if tool_calls.is_empty() {
                            None
                        } else {
                            Some(tool_calls)
                        },
                        tool_call_id: None,
                        image_payloads: text_images,
                    });
                }
            }
        }
    }

    Ok(normalized)
}

async fn emit_anthropic_delta(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    open_block: &mut Option<(usize, &'static str)>,
    next_block_idx: &mut usize,
    had_tool_use: &mut bool,
    d: OutputDelta,
) -> bool {
    match d {
        OutputDelta::Reasoning(s) => {
            if !matches!(*open_block, Some((_, "thinking"))) {
                if let Some((old_idx, _)) = open_block.take() {
                    if sse_tx
                        .send(Ok(Event::default().event("content_block_stop").data(
                            serde_json::json!({ "type": "content_block_stop", "index": old_idx })
                                .to_string(),
                        )))
                        .await
                        .is_err()
                    {
                        return false;
                    }
                }
                let idx = *next_block_idx;
                *next_block_idx += 1;
                *open_block = Some((idx, "thinking"));
                if sse_tx
                    .send(Ok(Event::default().event("content_block_start").data(
                        serde_json::json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": { "type": "thinking", "thinking": "" }
                        })
                        .to_string(),
                    )))
                    .await
                    .is_err()
                {
                    return false;
                }
            }
            let idx = open_block.unwrap().0;
            sse_tx
                .send(Ok(Event::default().event("content_block_delta").data(
                    serde_json::json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "thinking_delta", "thinking": s }
                    })
                    .to_string(),
                )))
                .await
                .is_ok()
        }
        OutputDelta::Content(s) => {
            if !matches!(*open_block, Some((_, "text"))) {
                if let Some((old_idx, _)) = open_block.take() {
                    if sse_tx
                        .send(Ok(Event::default().event("content_block_stop").data(
                            serde_json::json!({ "type": "content_block_stop", "index": old_idx })
                                .to_string(),
                        )))
                        .await
                        .is_err()
                    {
                        return false;
                    }
                }
                let idx = *next_block_idx;
                *next_block_idx += 1;
                *open_block = Some((idx, "text"));
                if sse_tx
                    .send(Ok(Event::default().event("content_block_start").data(
                        serde_json::json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": { "type": "text", "text": "" }
                        })
                        .to_string(),
                    )))
                    .await
                    .is_err()
                {
                    return false;
                }
            }
            let idx = open_block.unwrap().0;
            sse_tx
                .send(Ok(Event::default().event("content_block_delta").data(
                    serde_json::json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "text_delta", "text": s }
                    })
                    .to_string(),
                )))
                .await
                .is_ok()
        }
        OutputDelta::ToolCallStart { id, name, .. } => {
            if let Some((old_idx, _)) = open_block.take() {
                if sse_tx
                    .send(Ok(Event::default().event("content_block_stop").data(
                        serde_json::json!({ "type": "content_block_stop", "index": old_idx })
                            .to_string(),
                    )))
                    .await
                    .is_err()
                {
                    return false;
                }
            }
            let idx = *next_block_idx;
            *next_block_idx += 1;
            *had_tool_use = true;
            *open_block = Some((idx, "tool_use"));

            // Anthropic streaming contract: empty `input: {}` in `content_block_start`,
            // followed by `input_json_delta` with `partial_json`, then `content_block_stop`.
            sse_tx
                .send(Ok(Event::default().event("content_block_start").data(
                    serde_json::json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": {}
                        }
                    })
                    .to_string(),
                )))
                .await
                .is_ok()
        }
        OutputDelta::ToolCallArgs { fragment, .. } => {
            let Some((idx, "tool_use")) = *open_block else {
                return true;
            };
            sse_tx
                .send(Ok(Event::default().event("content_block_delta").data(
                    serde_json::json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": fragment
                        }
                    })
                    .to_string(),
                )))
                .await
                .is_ok()
        }
        OutputDelta::ToolCallEnd { .. } => {
            let Some((idx, "tool_use")) = *open_block else {
                return true;
            };
            *open_block = None;
            sse_tx
                .send(Ok(Event::default().event("content_block_stop").data(
                    serde_json::json!({ "type": "content_block_stop", "index": idx }).to_string(),
                )))
                .await
                .is_ok()
        }
    }
}

async fn drain_anthropic_stop_usage(
    seq_stream: &mut SequenceStream,
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    fallback_output: usize,
) -> (usize, usize) {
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
                    cached_prefix_tokens,
                    completion_tokens,
                    ..
                }) => {
                    return (completion_tokens.min(fallback_output), cached_prefix_tokens);
                }
                Some(SequenceEvent::Token(_)) => continue,
                _ => break,
            }
        }
    }
    (fallback_output, 0)
}

fn anthropic_stop_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "max_tokens",
        FinishReason::StopSequence => "stop_sequence",
        FinishReason::Stop | FinishReason::GrammarStop | FinishReason::Cancelled => "end_turn",
    }
}

fn anthropic_error_response(err: VegaError) -> Response {
    let overloaded_status =
        StatusCode::from_u16(529).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
    let (status, err_type) = match &err {
        VegaError::InvalidRequest(_)
        | VegaError::Grammar(_)
        | VegaError::Template(_)
        | VegaError::Tokenizer(_) => (StatusCode::BAD_REQUEST, "invalid_request_error"),
        VegaError::CapacityExhausted(_) | VegaError::Cancelled => {
            (overloaded_status, "overloaded_error")
        }
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
    };
    (
        status,
        Json(serde_json::json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": err.to_string()
            }
        })),
    )
        .into_response()
}
