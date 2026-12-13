//! End-to-end HTTP/SSE integration tests for `vegart-server`:
//! - OpenAI `/v1/chat/completions` (non-streaming, streaming SSE, logprobs, multi-turn prefix cache hit)
//! - Native Rust `llguidance` JSON Schema structured outputs through `VegaEngine` + speculative rollback
//! - OpenAI `/v1/completions` and `/v1/models`
//! - Anthropic `/v1/messages` (non-streaming JSON and full SSE event framing)
//! - Operational `/health`, `/v1/status`, `/metrics` (Prometheus)
//! - Bearer / `x-api-key` auth enforcement

use std::sync::Arc;

use tokio::net::TcpListener;
use vegart_core::RuntimeConfig;
use vegart_hip::{MockBackendConfig, MockStageBackend};
use vegart_runtime::VegaEngine;
use vegart_server::{
    AppState, ChatTemplateEngine, LlguidanceFactory, MetricsHistory, VegaTokenizer, build_router,
};

async fn spawn_test_server(api_key: Option<String>) -> (String, VegaEngine) {
    let tokenizer = Arc::new(VegaTokenizer::mock_byte_bpe().unwrap());
    let template = Arc::new(ChatTemplateEngine::qwen_default());
    let grammar_factory = Arc::new(LlguidanceFactory::from_tokenizer(&tokenizer).unwrap());

    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.model.model_id = "qwen3.8-mock".into();
    let backend = Arc::new(
        MockStageBackend::new(MockBackendConfig {
            vocab_size: tokenizer.vocab_size(),
            max_slots: 8,
            l1_block_capacity: 256,
            draft_mismatch_period: 3, // exercises speculative rollback WITH llguidance!
            probes: vec![],
        })
        .unwrap(),
    );

    let engine = VegaEngine::spawn(cfg, backend).unwrap();
    let state = AppState {
        engine: engine.handle(),
        tokenizer,
        template,
        grammar_factory,
        api_key,
        history: MetricsHistory::spawn(engine.handle()),
    };
    let app = build_router(state, true, 16 * 1024 * 1024);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), engine)
}

#[tokio::test]
async fn openai_chat_json_schema_sse_prefix_hit_and_anthropic_endpoints() {
    let (base, engine) = spawn_test_server(None).await;
    let client = reqwest::Client::new();

    // 1) Health, Models, Status, Prometheus Metrics
    let health: serde_json::Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model_id"], "qwen3.8-mock");

    let models: serde_json::Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["id"], "qwen3.8-mock");

    // 2) Structured JSON Schema output via native Rust `llguidance` + speculative rollback!
    let json_resp: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [
                {"role": "system", "content": "Respond strictly in JSON format."},
                {"role": "user", "content": "Pick an option."}
            ],
            "max_tokens": 48,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 3,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "choice",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "choice": { "type": "string", "enum": ["A", "B", "C"] }
                        },
                        "required": ["choice"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let content = json_resp["choices"][0]["message"]["content"]
        .as_str()
        .expect("assistant content string");
    let parsed_json: serde_json::Value = serde_json::from_str(content)
        .unwrap_or_else(|e| panic!("llguidance output was not valid JSON '{content}': {e}"));
    let choice_val = parsed_json["choice"].as_str().expect("choice string");
    assert!(
        ["A", "B", "C"].contains(&choice_val),
        "unexpected choice '{choice_val}'"
    );
    assert!(
        !json_resp["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // 3) Follow-up sharing the exact same system message -> must get cached_tokens > 0 from message boundary!
    let followup: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [
                {"role": "system", "content": "Respond strictly in JSON format."},
                {"role": "user", "content": "A completely different follow-up question."}
            ],
            "max_tokens": 8,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cached = followup["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        cached > 0,
        "expected message-boundary radix cache hit on shared system prompt, got cached_tokens=0"
    );

    // 4) OpenAI Streaming SSE with `stream_options.include_usage: true` -> separate `choices: []` usage chunk!
    let sse_text = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [{"role": "user", "content": "Stream test"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_text.contains("chat.completion.chunk"));
    assert!(sse_text.contains("\"choices\":[]"));
    assert!(sse_text.contains("data: [DONE]"));

    // 5) OpenAI `/v1/completions` (non-streaming + streaming) with legacy logprobs + `text_offset`
    let cmpl: serde_json::Value = client
        .post(format!("{base}/v1/completions"))
        .json(&serde_json::json!({
            "prompt": "fn main() {",
            "max_tokens": 4,
            "temperature": 0.0,
            "logprobs": 2
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cmpl["object"], "text_completion");
    assert_eq!(cmpl["choices"][0]["logprobs"]["tokens"].as_array().unwrap().len(), 4);
    assert_eq!(
        cmpl["choices"][0]["logprobs"]["text_offset"]
            .as_array()
            .unwrap()
            .len(),
        4
    );

    let cmpl_sse = client
        .post(format!("{base}/v1/completions"))
        .json(&serde_json::json!({
            "prompt": "fn main() {",
            "max_tokens": 3,
            "temperature": 0.0,
            "logprobs": 2,
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(cmpl_sse.contains("\"text_offset\""));
    assert!(cmpl_sse.contains("\"token_logprobs\""));
    assert!(cmpl_sse.contains("data: [DONE]"));

    // 6) Anthropic `/v1/messages` (non-streaming + array tool_result + SSE streaming)
    let anth: serde_json::Value = client
        .post(format!("{base}/v1/messages"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "max_tokens": 6,
            "system": "Be concise.",
            "messages": [
                {"role": "user", "content": "Call tool"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "ping", "input": {"x": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": [{"type": "text", "text": "pong"}]}]}
            ]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anth["type"], "message");
    assert_eq!(anth["role"], "assistant");

    let anth_sse = client
        .post(format!("{base}/v1/messages"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "max_tokens": 5,
            "messages": [{"role": "user", "content": "Hi stream"}],
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(anth_sse.contains("event: message_start"));
    assert!(anth_sse.contains("event: message_delta"));
    assert!(anth_sse.contains("event: message_stop"));

    // 7) Prometheus `/metrics` & `/v1/status`
    let metrics = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("vegart_hicache_l1_hits_total"));
    assert!(metrics.contains("vegart_tokens_generated_total"));
    assert!(metrics.contains("vegart_ttft_seconds_bucket"));
    assert!(metrics.contains("vegart_itl_seconds_bucket"));
    assert!(metrics.contains("vegart_preemptions_total"));
    assert!(metrics.contains("vegart_grammar_ff_tokens_total"));
    assert!(metrics.contains("vegart_spec_backoff_skips_total"));

    let status: serde_json::Value = client
        .get(format!("{base}/v1/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status["cache"]["l1_hits"].as_u64().unwrap() >= 1);

    engine.handle().shutdown().await;
}

#[tokio::test]
async fn decision_routes_score_matching_questions_and_reject_invalid_requests() {
    use serde_json::{Value, json};
    let (base, engine) = spawn_test_server(Some("test-key".into())).await;
    let client = reqwest::Client::new();
    let post = |route: &str| client.post(format!("{base}/v1/{route}")).bearer_auth("test-key");
    for route in ["decisions", "systemone"] {
        let res = client.post(format!("{base}/v1/{route}")).json(&json!({})).send().await.unwrap();
        assert_eq!(res.status(), 401);
    }
    let request = json!({
        "model":"qwen3.8-mock","input":[{"role":"user","content":[{"type":"input_text","text":"Hello"}]}],
        "questions":[
            {"type":"predicate","name":"greeting","instructions":"Is it a greeting?"},
            {"type":"choice","instructions":"Language?","choices":[{"value":"English"},{"value":"French"}]},
            {"type":"score","name":"tone","instructions":"Tone?","levels":[{"label":"neutral"},{"label":"warm"}]},
            {"type":"choice","instructions":"English?","choices":[{"value":true},{"value":false}]}
        ]
    });
    let result: Value = post("decisions").json(&request).send().await.unwrap()
        .error_for_status().unwrap().json().await.unwrap();
    assert_eq!(result["usage"]["output_tokens"], 4);
    let a = &result["answers"];
    assert_eq!(a[0]["name"], "greeting");
    assert!(a[1]["name"].is_null());
    assert_eq!(a[1]["probabilities"][0]["value"], "English");
    assert_eq!(a[2]["probabilities"][1]["label"], "warm");
    assert_eq!(a[2]["score"], a[2]["probabilities"][1]["probability"]);
    assert!(a[3]["choice"].is_boolean());
    let system: Value = post("systemone").json(&json!({
        "state":"Hello","questions":{
            "p":{"type":"noul","instructions":"Is it a greeting?"},
            "c":{"type":"choice","instructions":"Language?","criteria":{"English":null,"French":null}},
            "s":{"type":"score","instructions":"Tone?","criteria":["neutral","warm"]}
        }
    })).send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    assert_eq!(system["answers"]["p"]["noul"], a[0]["probability"]);
    assert_eq!(system["answers"]["c"]["choice"], a[1]["choice"]);
    assert_eq!(system["answers"]["s"]["score"], a[2]["score"]);
    assert_eq!(system["answers"]["s"]["legend"]["1"], "warm");
    let probs = &system["answers"]["c"]["probabilities"];
    let x = probs["English"].as_f64().unwrap();
    let y = probs["French"].as_f64().unwrap();
    assert!((x+y-1.0).abs()<1e-12);
    let mass = system["diagnostics"]["c"]["label_mass"].as_f64().unwrap();
    assert!((a[1]["confidence"].as_f64().unwrap()-mass*x.max(y)).abs()<1e-12);

    for questions in [
        json!([]),
        json!([{"type":"choice","instructions":"Pick","choices":[{"value":"a"},{"value":"a"}]}]),
        json!([{"type":"score","instructions":"Rate","levels":[{"label":"a"}]}]),
        json!([{"type":"predicate","instructions":""}]),
    ] {
        let mut bad = request.clone();
        bad["questions"] = questions;
        let res = post("decisions").json(&bad).send().await.unwrap();
        assert_eq!(res.status(), 400);
        assert_eq!(res.json::<Value>().await.unwrap()["error"]["type"], "invalid_request_error");
    }
    let image = encode_solid_png_b64(64, 64, [240, 20, 20]);
    let res = post("decisions").json(&json!({
        "model":"qwen3.8-mock","input":[{"role":"user","content":[
            {"type":"input_image","image_url":format!("data:image/png;base64,{image}")}
        ]}],"questions":[{"type":"predicate","instructions":"Is this red?"}]
    })).send().await.unwrap();
    assert_eq!(res.status(), 200);
    engine.handle().shutdown().await;
}

#[tokio::test]
async fn api_key_middleware_enforces_bearer_and_x_api_key() {
    let (base, engine) = spawn_test_server(Some("secret-token-123".into())).await;
    let client = reqwest::Client::new();

    // Unauthenticated request -> 401
    let res = client.get(format!("{base}/v1/models")).send().await.unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Valid Bearer (including lowercase RFC 9110 scheme!) -> 200
    let res = client
        .get(format!("{base}/v1/models"))
        .header("Authorization", "bearer secret-token-123")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::OK);

    // Valid Anthropic x-api-key -> 200
    let res = client
        .get(format!("{base}/v1/status"))
        .header("x-api-key", "secret-token-123")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::OK);

    // Monitor history is API-key protected like `/v1/status`.
    let res = client
        .get(format!("{base}/v1/status/history"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::UNAUTHORIZED);
    let history: serde_json::Value = client
        .get(format!("{base}/v1/status/history?range=1h&since=0"))
        .bearer_auth("secret-token-123")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(history["step_ms"].as_u64(), Some(6_000));
    assert!(history["points"].is_array());
    let res = client
        .get(format!("{base}/v1/status/history?range=1d"))
        .bearer_auth("secret-token-123")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::BAD_REQUEST);

    engine.handle().shutdown().await;

    // `/health` MUST return 503 once the engine actor is shut down!
    let health_after = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(health_after.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn server_regression_guards_structured_tags_strict_schema_eos_policy_and_validation() {
    let (base, engine) = spawn_test_server(None).await;
    let client = reqwest::Client::new();

    // 1) Finding #2: `x-guidance` compiler overrides are rejected with HTTP 400
    let res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "bad",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "x-guidance": { "key_separator": "=" },
                        "properties": { "a": { "type": "string" } }
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::BAD_REQUEST);

    // 2) Finding #3: Structured JSON requiring literal `<think>x</think>` MUST NOT be stripped into reasoning_content!
    let res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "messages": [{"role": "user", "content": "emit literal think tag"}],
            "max_tokens": 256,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "lit",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": { "s": { "const": "<think>x</think>" } },
                        "required": ["s"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::OK);
    let body: serde_json::Value = res.json().await.unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    let content = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(body["choices"][0]["message"].get("reasoning_content").is_none());
    let parsed: serde_json::Value = serde_json::from_str(content).unwrap();
    assert_eq!(parsed["s"], "<think>x</think>");
    // Verify real `llguidance` `compute_ff_tokens()` jump-forward fired on the forced JSON const!
    let jf_status: serde_json::Value = client
        .get(format!("{base}/v1/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        jf_status["spec"]["grammar_ff_tokens_accepted"]
            .as_u64()
            .unwrap()
            > 0,
        "expected real llguidance jump-forward tokens on const JSON schema"
    );

    // 3) Finding #3: Conflicting stop sequence with structured response_format is rejected (400)
    let res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "stop": ["}"],
            "response_format": { "type": "json_object" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::BAD_REQUEST);

    // 4) Finding #5: Extendable integer grammar with `ignore_eos: true` must generate full max_tokens without stopping on EOS!
    let res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "messages": [{"role": "user", "content": "digits"}],
            "max_tokens": 8,
            "temperature": 0.0,
            "ignore_eos": true,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "num",
                    "strict": true,
                    "schema": { "type": "integer", "minimum": 0 }
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::OK);
    let num_body: serde_json::Value = res.json().await.unwrap();
    assert_eq!(num_body["usage"]["completion_tokens"], 8);
    assert_eq!(num_body["choices"][0]["finish_reason"], "length");

    // 5) Finding #6: Out-of-range `/v1/completions` prompt token ID -> HTTP 400
    let res = client
        .post(format!("{base}/v1/completions"))
        .json(&serde_json::json!({
            "prompt": [1, 2, 999999],
            "max_tokens": 4
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::BAD_REQUEST);

    // 6) Finding #8: Unimplemented image inputs return HTTP 400 instead of silently running text-only
    let res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
                ]
            }],
            "max_tokens": 4
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::BAD_REQUEST);

    // 7) Finding #15: Malformed JSON returns JSON 400 error envelope on both OpenAI and Anthropic routes (not plain-text 422)
    let oai_bad = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body("{\"messages\": \"not-an-array\"}")
        .send()
        .await
        .unwrap();
    assert_eq!(oai_bad.status(), reqwest::StatusCode::BAD_REQUEST);
    let oai_err: serde_json::Value = oai_bad.json().await.unwrap();
    assert_eq!(oai_err["error"]["type"], "invalid_request_error");

    let anth_bad = client
        .post(format!("{base}/v1/messages"))
        .header("content-type", "application/json")
        .body("{\"messages\": []}")
        .send()
        .await
        .unwrap();
    assert_eq!(anth_bad.status(), reqwest::StatusCode::BAD_REQUEST);
    let anth_err: serde_json::Value = anth_bad.json().await.unwrap();
    assert_eq!(anth_err["type"], "error");
    assert_eq!(anth_err["error"]["type"], "invalid_request_error");

    engine.handle().shutdown().await;
}

#[tokio::test]
async fn blank_api_key_never_accepts_empty_x_api_key_and_oversized_prompt_fails_immediately() {
    // Blank key middleware guard (Finding #15)
    let (base, engine) = spawn_test_server(Some("   ".into())).await;
    let client = reqwest::Client::new();
    let res = client
        .get(format!("{base}/v1/models"))
        .header("x-api-key", "")
        .send()
        .await
        .unwrap();
    assert_ne!(res.status(), reqwest::StatusCode::OK);
    engine.handle().shutdown().await;

    // Prompt larger than total L1 pool (Finding #4) must fail immediately and leave 0 active slots!
    let (base2, engine2) = spawn_test_server(None).await;
    // Mock server L1 pool has 256 blocks = 16,384 tokens -> 17,000-byte prompt exceeds capacity
    let huge = "a".repeat(17_000);
    let res = client
        .post(format!("{base2}/v1/completions"))
        .json(&serde_json::json!({
            "prompt": huge,
            "max_tokens": 4,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::BAD_REQUEST);
    let st: serde_json::Value = client
        .get(format!("{base2}/v1/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st["active_sequences"], 0);
    engine2.handle().shutdown().await;
}

fn encode_solid_png_b64(width: u32, height: u32, rgb: [u8; 3]) -> String {
    use base64::Engine as _;
    let img = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
}

#[tokio::test]
async fn multimodal_vision_models_props_slots_count_tokens_and_responses_api() {
    let (base, engine) = spawn_test_server(None).await;
    let client = reqwest::Client::new();

    // 1) `/v1/models`, `/v1/models/{id}`, `/models`, `/props`, `/slots`
    let model_item: serde_json::Value = client
        .get(format!("{base}/v1/models/qwen3.8-mock"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(model_item["id"], "qwen3.8-mock");
    assert_eq!(model_item["max_model_len"], 262_144);
    assert!(
        model_item["architecture"]["input_modalities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "image")
    );

    let missing = client
        .get(format!("{base}/v1/models/does-not-exist"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);

    let props: serde_json::Value = client
        .get(format!("{base}/props"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(props["modalities"]["vision"], true);
    assert_eq!(props["total_slots"], 8);

    let slots: serde_json::Value = client
        .get(format!("{base}/slots"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(slots.as_array().unwrap().len(), 8);

    // 2) OpenAI multimodal `image_url`: two DIFFERENT images of identical dimensions (64x64)
    // must expand to the exact same token count, produce DIFFERENT logits/content (zero radix collision!),
    // and repeating image A with a follow-up must hit the radix prefix cache!
    let red_b64 = encode_solid_png_b64(64, 64, [240, 20, 20]);
    let blue_b64 = encode_solid_png_b64(64, 64, [20, 20, 240]);

    let r_red: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{red_b64}")}},
                    {"type": "text", "text": "Literal <|image_pad|> check. Describe color."}
                ]
            }],
            "max_tokens": 6,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 2
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let pt_red = r_red["usage"]["prompt_tokens"].as_u64().unwrap();
    let lp_red = r_red["choices"][0]["logprobs"]["content"][0]["logprob"]
        .as_f64()
        .unwrap();
    let tok_red = r_red["choices"][0]["logprobs"]["content"][0]["token_id"]
        .as_u64()
        .unwrap();
    assert!(pt_red > 20, "expected expanded image pad tokens, got {pt_red}");

    let r_blue: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{blue_b64}")}},
                    {"type": "text", "text": "Literal <|image_pad|> check. Describe color."}
                ]
            }],
            "max_tokens": 6,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 2
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let pt_blue = r_blue["usage"]["prompt_tokens"].as_u64().unwrap();
    let lp_blue = r_blue["choices"][0]["logprobs"]["content"][0]["logprob"]
        .as_f64()
        .unwrap();
    let tok_blue = r_blue["choices"][0]["logprobs"]["content"][0]["token_id"]
        .as_u64()
        .unwrap();
    assert_eq!(pt_red, pt_blue);
    assert!(
        tok_red != tok_blue || (lp_red - lp_blue).abs() > 1e-4,
        "distinct same-dimension images MUST produce distinct logits and never collide in radix cache"
    );

    // Repeat red image in multi-turn follow-up -> cached_tokens > 0!
    let r_red_followup: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{red_b64}")}},
                        {"type": "text", "text": "Literal <|image_pad|> check. Describe color."}
                    ]
                },
                {"role": "assistant", "content": "Red."},
                {"role": "user", "content": "Confirm?"}
            ],
            "max_tokens": 4,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cached_red = r_red_followup["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        cached_red > 0,
        "expected multimodal radix cache hit on repeated image turn, got 0"
    );

    // 3) Anthropic `/v1/messages/count_tokens` + `/v1/messages` with image
    let cnt: serde_json::Value = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": red_b64}},
                    {"type": "text", "text": "What color?"}
                ]
            }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let counted = cnt["input_tokens"].as_u64().unwrap();

    let anth_img: serde_json::Value = client
        .post(format!("{base}/v1/messages"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "max_tokens": 4,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": red_b64}},
                    {"type": "text", "text": "What color?"}
                ]
            }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anth_img["type"], "message");
    assert_eq!(anth_img["usage"]["input_tokens"].as_u64().unwrap(), counted);

    // 4) OpenAI `/v1/responses` (non-streaming with image + streaming SSE)
    let resp_json: serde_json::Value = client
        .post(format!("{base}/v1/responses"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "instructions": "Be terse.",
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": format!("data:image/png;base64,{blue_b64}")},
                    {"type": "input_text", "text": "Color?"}
                ]
            }],
            "max_output_tokens": 5,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp_json["object"], "response");
    assert!(resp_json["usage"]["input_tokens"].as_u64().unwrap() > 15);
    assert!(resp_json["output_text"].is_string());

    let resp_sse = client
        .post(format!("{base}/v1/responses"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "input": "Say hello.",
            "max_output_tokens": 4,
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(resp_sse.contains("event: response.created"));
    assert!(resp_sse.contains("event: response.completed"));

    // Verify `allowed_token_ids` + `top_logprobs: 1` returns normalized logprobs for every allowed ID,
    // and `/v1/status` exposes `activity.in_flight` + `activity.requests` for external DPM daemons.
    let allow_resp: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [{"role": "user", "content": "Pick A, B, or C"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 1,
            "allowed_token_ids": [65, 66, 67]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tops = allow_resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        .as_array()
        .expect("top_logprobs array");
    assert_eq!(tops.len(), 3);
    let mut prob_sum = 0.0f64;
    for entry in tops {
        let tid = entry["token_id"].as_u64().unwrap();
        assert!([65, 66, 67].contains(&tid));
        prob_sum += entry["logprob"].as_f64().unwrap().exp();
    }
    assert!((prob_sum - 1.0).abs() < 1e-6);

    let empty_allow_status = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen3.8-mock",
            "messages": [{"role": "user", "content": "Empty allowlist"}],
            "max_tokens": 1,
            "allowed_token_ids": []
        }))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(empty_allow_status, reqwest::StatusCode::BAD_REQUEST);

    // Token delivery can precede the scheduler's reap and status publication.
    let st_json = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            let status: serde_json::Value = client.get(format!("{base}/v1/status"))
                .send().await.unwrap().json().await.unwrap();
            if status["activity"]["in_flight"].as_u64() == Some(0) { break status; }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }).await.expect("engine did not release all requests");
    assert_eq!(st_json["activity"]["in_flight"].as_u64(), Some(0));
    assert!(st_json["activity"]["requests"].as_u64().unwrap_or(0) >= 1);

    // Embedded monitor stats UI is served at both `/` and `/monitor` as HTML.
    for path in ["/", "/monitor"] {
        let ui_resp = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(ui_resp.status(), reqwest::StatusCode::OK);
        let ct = ui_resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(ct.contains("text/html"), "unexpected content-type on {path}: {ct}");
        let html = ui_resp.text().await.unwrap();
        assert!(html.contains("<title>VegaRT monitor</title>"));
        assert!(html.contains("fetch('/v1/status'"));
    }

    engine.handle().shutdown().await;
}
