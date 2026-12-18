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
use vegart_core::{Result, VegaError};
use vegart_runtime::{FinishReason, InferenceRequest, SequenceEvent};

use crate::api::openai::{
    StopParam, alloc_req_id, api_error_response, build_sampling_params, encode_and_expand_images,
    resolve_image_url, resolve_thinking_and_effort, unix_timestamp_secs,
};
use crate::chat_template::{IMAGE_PLACEHOLDER, NormalizedMessage};
use crate::grammar::GrammarSpec;
use crate::output_parser::{
    OutputDelta, ParsedToolCall, StreamingOutputParser,
    parse_complete_output_with_tools,
};
use crate::router::AppState;
use crate::tokenizer::Utf8StreamDecoder;

const SSE_CHANNEL_CAPACITY: usize = 128;

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<serde_json::Value>),
}

#[derive(Clone, Debug, Deserialize)]
pub struct ResponsesReasoning {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ResponsesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: ResponsesInput,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub(crate) sampling_profile: Option<SamplingProfile>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub stable_tools: bool,
    #[serde(default)]
    pub text: Option<serde_json::Value>,
    #[serde(default)]
    pub ignore_eos: bool,
}

/// `POST /v1/responses` — OpenAI Responses API (streaming SSE + non-streaming JSON, text + vision + tools).
pub async fn responses_handler(
    State(state): State<AppState>,
    payload: std::result::Result<Json<ResponsesRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return api_error_response(VegaError::InvalidRequest(rej.body_text())),
    };

    let model = req
        .model
        .clone()
        .unwrap_or_else(|| state.engine.model_id().to_string());

    let mut normalized = match normalize_responses_input(req.instructions.as_deref(), &req.input).await {
        Ok(m) => m,
        Err(e) => return api_error_response(e),
    };

    let (enable_thinking, reasoning_effort) = resolve_thinking_and_effort(
        req.enable_thinking,
        req.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
    );

    let converted_tools = convert_responses_tools(req.tools.as_deref());
    let plan = match ToolPlan::prepare(
        &state,
        converted_tools,
        req.tool_choice.as_ref(),
        req.stable_tools,
        &mut normalized,
    ) {
        Ok(plan) => plan,
        Err(e) => return api_error_response(e),
    };
    let effective_tools = plan.tools;
    let tool_schema = plan.policy;

    let grammar = match parse_responses_text_grammar(req.text.as_ref(), &state) {
        Ok(g) => g,
        Err(e) => return api_error_response(e),
    };

    let structured = grammar.is_some();
    if structured && (plan.required || req.stop.is_some()) {
        return api_error_response(VegaError::InvalidRequest("required tools or stop conflict with structured text".into()));
    }
    let rendered = match state.template.render_and_tokenize_with_options(
        &normalized,
        effective_tools.as_deref(),
        true,
        enable_thinking,
        reasoning_effort,
        &state.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return api_error_response(e),
    };

    let rendered = match encode_and_expand_images(&state, &normalized, rendered).await {
        Ok(r) => r,
        Err(e) => return api_error_response(e),
    };

    let max_tokens = req.max_output_tokens.or(req.max_tokens);
    let stop_vecs = req.stop.map(StopParam::into_vec).unwrap_or_default();
    let sampling = match build_sampling_params(
        state.engine.is_nemo(),
        max_tokens,
        req.temperature.or(req.sampling_profile.map(SamplingProfile::temperature)),
        req.top_p,
        req.top_k,
        None,
        None,
        None,
        None,
        req.seed,
        false,
        0,
        None,
        stop_vecs,
        req.ignore_eos,
    ) {
        Ok(s) => s,
        Err(e) => return api_error_response(e),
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
            grammar,
            has_images: rendered.has_images,
            starts_in_thinking,
            cancel_flag,
            event_tx,
        })
        .await
    {
        Ok(s) => s,
        Err(e) => return api_error_response(e),
    };

    let resp_id = format!("resp_{}", Uuid::new_v4().simple());
    let msg_item_id = format!("msg_{}", Uuid::new_v4().simple());
    let created_at = unix_timestamp_secs();

    if req.stream {
        let tokenizer = state.tokenizer.clone();
        let (sse_tx, sse_rx) =
            mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);

        tokio::spawn(async move {
            let created_payload = serde_json::json!({
                "type": "response.created",
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": "in_progress",
                    "model": model,
                    "output": []
                }
            });
            if sse_tx
                .send(Ok(Event::default()
                    .event("response.created")
                    .data(created_payload.to_string())))
                .await
                .is_err()
            {
                seq_stream.cancel();
                return;
            }

            let mut decoder = Utf8StreamDecoder::new(stop_sequences);
            let mut parser = StreamingOutputParser::with_tools(starts_in_thinking, tool_schema);
            let mut full_text = String::new();
            let mut full_reasoning = String::new();
            let mut tool_calls = Vec::new();
            let mut started_text_item = false;
            let mut prompt_tokens = prompt_len_est;
            let mut cached_tokens = 0usize;
            let mut completion_tokens = 0usize;
            let finish_reason;

            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => {
                        seq_stream.cancel();
                        return;
                    }
                    maybe_ev = seq_stream.next() => match maybe_ev {
                        Some(ev) => ev,
                        None => {
                            let _ = sse_tx
                                .send(Ok(Event::default().event("error").data(
                                    serde_json::json!({
                                        "type": "error",
                                        "message": "inference stream closed unexpectedly"
                                    })
                                    .to_string(),
                                )))
                                .await;
                            return;
                        }
                    }
                };

                match ev {
                    SequenceEvent::Token(tok_ev) => {
                        completion_tokens += 1;
                        let (delta, hit_stop) = match decoder.push(&tokenizer, tok_ev.token_id) {
                            Ok(r) => r,
                            Err(e) => {
                                seq_stream.cancel();
                                let _ = sse_tx
                                    .send(Ok(Event::default().event("error").data(
                                        serde_json::json!({
                                            "type": "error",
                                            "message": e.to_string()
                                        })
                                        .to_string(),
                                    )))
                                    .await;
                                return;
                            }
                        };
                        if !delta.is_empty() {
                            let deltas = if structured {
                                vec![OutputDelta::Content(delta)]
                            } else {
                                parser.push(&delta)
                            };
                            for d in deltas {
                                if !emit_responses_delta(
                                    &sse_tx,
                                    &msg_item_id,
                                    &mut started_text_item,
                                    &mut full_text,
                                    &mut full_reasoning,
                                    &mut tool_calls,
                                    d,
                                )
                                .await
                                {
                                    seq_stream.cancel();
                                    return;
                                }
                            }
                        }
                        if let Some(error) = parser.failure() {
                            seq_stream.cancel();
                            let ev = serde_json::json!({"type":"error","code":"invalid_tool_call","message":error});
                            let _ = sse_tx.send(Ok(Event::default().event("error").data(ev.to_string()))).await;
                            return;
                        }
                        if hit_stop {
                            for d in parser.finish() {
                                let _ = emit_responses_delta(
                                    &sse_tx,
                                    &msg_item_id,
                                    &mut started_text_item,
                                    &mut full_text,
                                    &mut full_reasoning,
                                    &mut tool_calls,
                                    d,
                                )
                                .await;
                            }
                            finish_reason = FinishReason::StopSequence;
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
                    SequenceEvent::Finished {
                        reason,
                        prompt_tokens: pt,
                        cached_prefix_tokens: ct,
                        completion_tokens: comp,
                        ..
                    } => {
                        if let Ok(rem) = decoder.flush(&tokenizer) {
                            if !rem.is_empty() {
                                let deltas = if structured {
                                    vec![OutputDelta::Content(rem)]
                                } else {
                                    parser.push(&rem)
                                };
                                for d in deltas {
                                    let _ = emit_responses_delta(
                                        &sse_tx,
                                        &msg_item_id,
                                        &mut started_text_item,
                                        &mut full_text,
                                        &mut full_reasoning,
                                        &mut tool_calls,
                                        d,
                                    )
                                    .await;
                                }
                            }
                        }
                        for d in parser.finish() {
                            let _ = emit_responses_delta(
                                &sse_tx,
                                &msg_item_id,
                                &mut started_text_item,
                                &mut full_text,
                                &mut full_reasoning,
                                &mut tool_calls,
                                d,
                            )
                            .await;
                        }
                        finish_reason = reason;
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        completion_tokens = comp;
                        break;
                    }
                    SequenceEvent::Error(msg) => {
                        let _ = sse_tx
                            .send(Ok(Event::default().event("error").data(
                                serde_json::json!({
                                    "type": "error",
                                    "message": msg
                                })
                                .to_string(),
                            )))
                            .await;
                        return;
                    }
                }
            }

            if let Err(e) = parser.check_finish() {
                let error = serde_json::json!({"type":"error","code":"invalid_tool_call","message":e.to_string()});
                let _ = sse_tx.send(Ok(Event::default().event("error").data(error.to_string()))).await;
                return;
            }
            if started_text_item {
                let _ = sse_tx
                    .send(Ok(Event::default().event("response.output_text.done").data(
                        serde_json::json!({
                            "type": "response.output_text.done",
                            "item_id": msg_item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "text": full_text
                        })
                        .to_string(),
                    )))
                    .await;
            }

            let final_resp = build_responses_json(
                &resp_id,
                &msg_item_id,
                created_at,
                &model,
                finish_reason,
                if full_reasoning.is_empty() {
                    None
                } else {
                    Some(full_reasoning.as_str())
                },
                &full_text,
                &tool_calls,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            );
            let _ = sse_tx
                .send(Ok(Event::default().event("response.completed").data(
                    serde_json::json!({
                        "type": "response.completed",
                        "response": final_resp
                    })
                    .to_string(),
                )))
                .await;
        });

        return Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming JSON response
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
                match decoder.flush(&state.tokenizer) {
                    Ok(rem) => raw_text.push_str(&rem),
                    Err(e) => return api_error_response(e),
                }
                finish_reason = Some(reason);
                prompt_tokens = pt;
                cached_tokens = ct;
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

    let parsed = if structured {
        crate::output_parser::ParsedOutput { content: raw_text, ..Default::default() }
    } else {
        parse_complete_output_with_tools(&raw_text, starts_in_thinking, &tool_schema)
    };
    if let Err(e) = tool_schema.validate(&parsed) {
        return api_error_response(e);
    }
    let body = build_responses_json(
        &resp_id,
        &msg_item_id,
        created_at,
        &model,
        finish_reason,
        parsed.reasoning_content.as_deref(),
        &parsed.content,
        &parsed.tool_calls,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
    );
    (StatusCode::OK, Json(body)).into_response()
}

#[allow(clippy::too_many_arguments)]
fn build_responses_json(
    resp_id: &str,
    msg_item_id: &str,
    created_at: u64,
    model: &str,
    finish_reason: FinishReason,
    reasoning: Option<&str>,
    content: &str,
    tool_calls: &[ParsedToolCall],
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
) -> serde_json::Value {
    let status = match finish_reason {
        FinishReason::Length => "incomplete",
        FinishReason::Cancelled => "cancelled",
        _ => "completed",
    };

    let mut output = Vec::new();
    if let Some(r) = reasoning {
        if !r.is_empty() {
            output.push(serde_json::json!({
                "id": format!("rs_{}", Uuid::new_v4().simple()),
                "type": "reasoning",
                "status": "completed",
                "summary": [{
                    "type": "summary_text",
                    "text": r
                }]
            }));
        }
    }
    if !content.is_empty() || tool_calls.is_empty() {
        output.push(serde_json::json!({
            "id": msg_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": content,
                "annotations": []
            }]
        }));
    }
    for tc in tool_calls {
        output.push(serde_json::json!({
            "id": function_call_item_id(&tc.id),
            "type": "function_call",
            "status": "completed",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments_json
        }));
    }

    serde_json::json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model,
        "output": output,
        "output_text": content,
        "usage": {
            "input_tokens": prompt_tokens,
            "input_tokens_details": {
                "cached_tokens": cached_tokens
            },
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    })
}

async fn emit_responses_delta(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    msg_item_id: &str,
    started_text_item: &mut bool,
    full_text: &mut String,
    full_reasoning: &mut String,
    tool_calls: &mut Vec<ParsedToolCall>,
    delta: OutputDelta,
) -> bool {
    match delta {
        OutputDelta::Content(s) => {
            if !*started_text_item {
                *started_text_item = true;
                if sse_tx
                    .send(Ok(Event::default()
                        .event("response.output_item.added")
                        .data(
                            serde_json::json!({
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "item": {
                                    "id": msg_item_id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": []
                                }
                            })
                            .to_string(),
                        )))
                    .await
                    .is_err()
                {
                    return false;
                }
            }
            full_text.push_str(&s);
            sse_tx
                .send(Ok(Event::default()
                    .event("response.output_text.delta")
                    .data(
                        serde_json::json!({
                            "type": "response.output_text.delta",
                            "item_id": msg_item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": s
                        })
                        .to_string(),
                    )))
                .await
                .is_ok()
        }
        OutputDelta::Reasoning(s) => {
            full_reasoning.push_str(&s);
            sse_tx
                .send(Ok(Event::default()
                    .event("response.reasoning_summary_text.delta")
                    .data(
                        serde_json::json!({
                            "type": "response.reasoning_summary_text.delta",
                            "output_index": 0,
                            "summary_index": 0,
                            "delta": s
                        })
                        .to_string(),
                    )))
                .await
                .is_ok()
        }
        OutputDelta::ToolCallStart { index, id, name } => {
            let item_id = function_call_item_id(&id);
            let event = serde_json::json!({
                "type": "response.output_item.added",
                "output_index": function_call_output_index(index),
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": id,
                    "name": name,
                    "arguments": ""
                }
            });
            tool_calls.push(ParsedToolCall {
                id,
                name,
                arguments_json: String::new(),
            });
            sse_tx
                .send(Ok(Event::default()
                    .event("response.output_item.added")
                    .data(event.to_string())))
                .await
                .is_ok()
        }
        OutputDelta::ToolCallArgs { index, fragment } => {
            let Some(call) = tool_calls.get_mut(index) else {
                return true;
            };
            call.arguments_json.push_str(&fragment);
            let event = serde_json::json!({
                "type": "response.function_call_arguments.delta",
                "item_id": function_call_item_id(&call.id),
                "output_index": function_call_output_index(index),
                "delta": fragment
            });
            sse_tx
                .send(Ok(Event::default()
                    .event("response.function_call_arguments.delta")
                    .data(event.to_string())))
                .await
                .is_ok()
        }
        OutputDelta::ToolCallEnd { index, call } => {
            let item_id = function_call_item_id(&call.id);
            let output_index = function_call_output_index(index);
            let done = serde_json::json!({
                "type": "response.function_call_arguments.done",
                "item_id": item_id,
                "output_index": output_index,
                "arguments": call.arguments_json
            });
            let item_done = serde_json::json!({
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call.id,
                    "name": call.name,
                    "arguments": call.arguments_json
                }
            });
            match tool_calls.get_mut(index) {
                Some(slot) => *slot = call,
                None => tool_calls.push(call),
            }
            sse_tx
                .send(Ok(Event::default()
                    .event("response.function_call_arguments.done")
                    .data(done.to_string())))
                .await
                .is_ok()
                && sse_tx
                    .send(Ok(Event::default()
                        .event("response.output_item.done")
                        .data(item_done.to_string())))
                    .await
                    .is_ok()
        }
    }
}

/// Stable `function_call` item id derived from the call id, so streamed events and the final
/// `response.completed` payload name the same item.
fn function_call_item_id(call_id: &str) -> String {
    format!("fc_{}", call_id.strip_prefix("call_").unwrap_or(call_id))
}

/// Streaming `output_index` of a function call item (index 0 is the assistant message item).
fn function_call_output_index(call_index: usize) -> usize {
    1 + call_index
}

fn convert_responses_tools(tools: Option<&[serde_json::Value]>) -> Option<Vec<serde_json::Value>> {
    let tools = tools?;
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        if t.get("function").is_some() {
            out.push(t.clone());
        } else if t.get("type").and_then(|v| v.as_str()) == Some("function") {
            let mut func = serde_json::Map::new();
            if let Some(name) = t.get("name") {
                func.insert("name".into(), name.clone());
            }
            if let Some(desc) = t.get("description") {
                func.insert("description".into(), desc.clone());
            }
            if let Some(params) = t.get("parameters") {
                func.insert("parameters".into(), params.clone());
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

fn parse_responses_text_grammar(
    text_opt: Option<&serde_json::Value>,
    state: &AppState,
) -> Result<Option<Box<dyn vegart_runtime::GrammarConstraint>>> {
    let Some(format) = text_opt.and_then(|t| t.get("format")) else {
        return Ok(None);
    };
    match format.get("type").and_then(|v| v.as_str()) {
        None | Some("text") => Ok(None),
        Some("json_object") => state
            .grammar_factory
            .create_constraint(&GrammarSpec::JsonObject)
            .map(Some),
        Some("json_schema") => {
            let schema = format.get("schema").cloned().ok_or_else(|| {
                VegaError::InvalidRequest("text.format json_schema requires 'schema'".into())
            })?;
            let strict = format
                .get("strict")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            state
                .grammar_factory
                .create_constraint(&GrammarSpec::JsonSchema { schema, strict })
                .map(Some)
        }
        Some(other) => Err(VegaError::InvalidRequest(format!(
            "unsupported text.format.type '{other}'"
        ))),
    }
}

async fn normalize_responses_input(
    instructions: Option<&str>,
    input: &ResponsesInput,
) -> Result<Vec<NormalizedMessage>> {
    let mut out = Vec::new();
    if let Some(inst) = instructions {
        if !inst.is_empty() {
            out.push(NormalizedMessage {
                role: "system".into(),
                content: inst.to_string(),
                tool_calls: None,
                tool_call_id: None,
                image_payloads: vec![],
            });
        }
    }

    match input {
        ResponsesInput::Text(s) => {
            out.push(NormalizedMessage {
                role: "user".into(),
                content: s.clone(),
                tool_calls: None,
                tool_call_id: None,
                image_payloads: vec![],
            });
        }
        ResponsesInput::Items(items) => {
            for item in items {
                let item_type = item.get("type").and_then(|v| v.as_str());
                match item_type {
                    Some("function_call") => {
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        let args_val = match item.get("arguments") {
                            Some(serde_json::Value::String(s)) => {
                                serde_json::from_str::<serde_json::Value>(s)
                                    .unwrap_or_else(|_| serde_json::json!(s))
                            }
                            Some(v) => v.clone(),
                            None => serde_json::json!({}),
                        };
                        let mut tc = serde_json::json!({
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": args_val
                            }
                        });
                        if let Some(cid) = item.get("call_id").and_then(|v| v.as_str()) {
                            tc["id"] = serde_json::json!(cid);
                        }
                        out.push(NormalizedMessage {
                            role: "assistant".into(),
                            content: String::new(),
                            tool_calls: Some(vec![tc]),
                            tool_call_id: None,
                            image_payloads: vec![],
                        });
                    }
                    Some("function_call_output") => {
                        let cid = item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                        let body = match item.get("output") {
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => String::new(),
                        };
                        out.push(NormalizedMessage {
                            role: "tool".into(),
                            content: body,
                            tool_calls: None,
                            tool_call_id: cid,
                            image_payloads: vec![],
                        });
                    }
                    _ => {
                        let role = item
                            .get("role")
                            .and_then(|v| v.as_str())
                            .unwrap_or("user")
                            .to_string();
                        let mut content = String::new();
                        let mut image_payloads = Vec::new();
                        match item.get("content") {
                            Some(serde_json::Value::String(s)) => content.push_str(s),
                            Some(serde_json::Value::Array(parts)) => {
                                for p in parts {
                                    let pt = p.get("type").and_then(|v| v.as_str());
                                    match pt {
                                        Some("input_text" | "output_text" | "text") => {
                                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                                content.push_str(t);
                                            }
                                        }
                                        Some("input_image" | "image_url") => {
                                            let url = p
                                                .get("image_url")
                                                .and_then(|u| {
                                                    u.as_str().or_else(|| {
                                                        u.get("url").and_then(|v| v.as_str())
                                                    })
                                                })
                                                .ok_or_else(|| {
                                                    VegaError::InvalidRequest(
                                                        "input_image requires 'image_url'".into(),
                                                    )
                                                })?;
                                            let bytes = resolve_image_url(url).await?;
                                            image_payloads.push(bytes);
                                            content.push_str(IMAGE_PLACEHOLDER);
                                        }
                                        _ => {
                                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                                content.push_str(t);
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                        out.push(NormalizedMessage {
                            role,
                            content,
                            tool_calls: None,
                            tool_call_id: None,
                            image_payloads,
                        });
                    }
                }
            }
        }
    }

    if out.is_empty() {
        return Err(VegaError::InvalidRequest(
            "responses input produced no messages".into(),
        ));
    }
    Ok(out)
}
