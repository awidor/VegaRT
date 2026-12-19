use std::sync::Arc;

use serde_json::{Value, json};
use vegart_core::RuntimeConfig;
use vegart_hip::{MockBackendConfig, MockStageBackend};
use vegart_runtime::VegaEngine;

use super::*;
use crate::{ChatTemplateEngine, LlguidanceFactory, MetricsHistory};

const REASONING: &str = "Check π </think> <tool_call>text</tool_call>";
const ANSWER: &str = "<think>literal</think><tool_call>ignored</tool_call>";

fn request() -> Value {
    json!({
        "model": "nano",
        "messages": [{"role": "user", "content": "Choose."}],
        "temperature": 0.0, "max_tokens": 192,
        "reasoning_effort": "high",
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "result", "strict": true, "schema": {
                "type": "object", "properties": {"answer": {"const": ANSWER}},
                "required": ["answer"], "additionalProperties": false
            }
        }}
    })
}

/// Attempt an invalid answer after the native thinking turn. Only the strict
/// grammar can turn that into the required object. Each text byte is a token.
fn scripted(reasoning: &str) -> (AppState, VegaEngine) {
    let tokenizer = Arc::new(VegaTokenizer::mock_tekken());
    let backend = Arc::new(MockStageBackend::new(MockBackendConfig {
        vocab_size: tokenizer.vocab_size(),
        max_slots: 8,
        l1_block_capacity: 256,
        draft_mismatch_period: 3,
        probes: vec![],
    }).unwrap());
    let mut prefix = tokenizer.encode("[INST]Choose.[/INST]", false).unwrap();
    let output = format!("[THINK]{reasoning}[/THINK]~");
    for token in tokenizer.encode(&output, false).unwrap() {
        backend.register_classification_probe(&prefix[prefix.len().saturating_sub(64)..], token, 1000.0);
        prefix.push(token);
    }

    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.configure_nemo("mock.pack".into());
    cfg.model.model_id = "nano".into();
    cfg.model.model_aliases = vec!["alias".into()];
    let engine = VegaEngine::spawn(cfg, backend).unwrap();
    let state = AppState {
        engine: engine.handle(),
        template: Arc::new(ChatTemplateEngine::nemo()),
        grammar_factory: Arc::new(LlguidanceFactory::from_tokenizer(&tokenizer).unwrap()),
        tokenizer,
        api_key: None,
        history: MetricsHistory::spawn(engine.handle()),
    };
    (state, engine)
}

async fn run(state: &AppState, body: Value) -> (StatusCode, String) {
    let req = serde_json::from_value(body).unwrap();
    let response = chat_completions_handler(None, State(state.clone()), Ok(Json(req))).await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn thinking_schema_separates_reasoning_and_literal_json_for_http_and_sse() {
    let (state, engine) = scripted(REASONING);
    let mut req = request();
    req["logprobs"] = json!(true);
    let (status, body) = run(&state, req.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let result: Value = serde_json::from_str(&body).unwrap();
    let choice = &result["choices"][0];
    let message = &choice["message"];
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(message["reasoning_content"], REASONING);
    assert!(message.get("tool_calls").is_none());
    let content = message["content"].as_str().unwrap();
    assert_eq!(serde_json::from_str::<Value>(content).unwrap(), json!({"answer": ANSWER}));
    let logs = choice["logprobs"]["content"].as_array().unwrap();
    assert_eq!(logs[0]["token_id"], 34);
    assert_eq!(logs[REASONING.len() + 1]["token_id"], 35);
    assert_eq!(result["usage"]["completion_tokens"], logs.len());

    req["model"] = json!("alias");
    req["stream"] = json!(true);
    req["stream_options"] = json!({"include_usage": true});
    req["reasoning_effort"] = Value::Null;
    req["chat_template_kwargs"] = json!({"reasoning_effort": "medium"});
    let (status, sse) = run(&state, req).await;
    assert_eq!(status, StatusCode::OK);
    assert!(sse.contains("data: [DONE]"), "{sse}");
    let mut reasoning = String::new();
    let mut answer = String::new();
    let mut streamed_logs = Vec::new();
    let mut stopped = false;
    let mut usage = Value::Null;
    for data in sse.lines().filter_map(|line| line.strip_prefix("data: ")) {
        if data == "[DONE]" {
            break;
        }
        let chunk: Value = serde_json::from_str(data).unwrap();
        assert_eq!(chunk["model"], "alias");
        let Some(choice) = chunk["choices"].get(0) else {
            usage = chunk["usage"].clone();
            continue;
        };
        let delta = &choice["delta"];
        assert!(delta.get("tool_calls").is_none());
        if let Some(text) = delta["reasoning_content"].as_str() {
            assert!(answer.is_empty());
            reasoning.push_str(text);
        }
        answer.push_str(delta["content"].as_str().unwrap_or_default());
        if let Some(entries) = choice["logprobs"]["content"].as_array() {
            streamed_logs.extend_from_slice(entries);
        }
        stopped |= choice["finish_reason"] == "stop";
    }
    assert!(stopped);
    assert_eq!(reasoning, REASONING);
    assert_eq!(answer, content);
    assert_eq!(&streamed_logs, logs);
    assert_eq!(usage["completion_tokens"], result["usage"]["completion_tokens"]);
    engine.handle().shutdown().await;
}

#[tokio::test]
async fn thinking_schema_requires_explicit_activation_and_keeps_guards() {
    let (state, engine) = scripted(REASONING);
    for options in [
        json!({"reasoning_effort": null}),
        json!({"reasoning_effort": "off"}),
        json!({"reasoning_effort": "disabled"}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
        json!({"enable_thinking": false}),
    ] {
        let mut req = request();
        req.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
        let (status, body) = run(&state, req).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let response: Value = serde_json::from_str(&body).unwrap();
        let msg = &response["choices"][0]["message"];
        assert!(msg.get("reasoning_content").is_none());
        let content: Value = serde_json::from_str(msg["content"].as_str().unwrap()).unwrap();
        assert_eq!(content, json!({"answer": ANSWER}));
    }

    let mut req = request();
    req["stop"] = json!("}");
    assert_eq!(run(&state, req).await.0, StatusCode::BAD_REQUEST);
    let mut req = request();
    req["response_format"]["json_schema"]["schema"]["x-guidance"] = json!({});
    assert_eq!(run(&state, req).await.0, StatusCode::BAD_REQUEST);
    let mut req = request();
    req["tools"] = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]);
    req["tool_choice"] = json!("required");
    assert_eq!(run(&state, req).await.0, StatusCode::BAD_REQUEST);
    engine.handle().shutdown().await;
}

async fn assert_failed(state: &AppState, mut req: Value) {
    let (status, body) = run(state, req.clone()).await;
    assert!(status.is_server_error(), "{body}");
    let body: Value = serde_json::from_str(&body).unwrap();
    assert!(body.get("error").is_some());
    assert!(body.get("choices").is_none());
    req["stream"] = json!(true);
    let (status, sse) = run(state, req).await;
    assert_eq!(status, StatusCode::OK);
    assert!(sse.contains("\"error\""), "{sse}");
    assert!(!sse.contains("[DONE]"));
    assert!(!sse.contains("\"finish_reason\":\"stop\""));
}

#[tokio::test]
async fn thinking_schema_fails_closed_for_empty_reasoning_and_truncation_in_either_phase() {
    for (reasoning, limit) in [("  ", 192), (REASONING, 2), (REASONING, REASONING.len() + 3)] {
        let (state, engine) = scripted(reasoning);
        let mut req = request();
        req["max_tokens"] = json!(limit);
        assert_failed(&state, req).await;
        engine.handle().shutdown().await;
    }
}

#[tokio::test]
async fn thinking_schema_allowlist_cannot_bypass_the_prefix_or_complete_partial_json() {
    let (state, engine) = scripted("x");
    let x = state.tokenizer.encode("x", false).unwrap()[0].as_u32();
    let brace = state.tokenizer.encode("{", false).unwrap()[0].as_u32();
    for allowed in [
        json!([brace]),            // no [THINK]
        json!([34, x]),            // no [/THINK]
        json!([34, x, 35, brace]), // no key after {
    ] {
        let mut req = request();
        req["allowed_token_ids"] = allowed;
        req["max_tokens"] = json!(12);
        assert_failed(&state, req).await;
    }
    engine.handle().shutdown().await;
}
