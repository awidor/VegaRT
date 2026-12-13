//! End-to-end SSE tests for incremental tool-call argument streaming on OpenAI Chat, Anthropic
//! Messages and OpenAI Responses.
//!
//! The mock model is scripted with classification probes so greedy decoding emits an exact
//! Qwen3.8 XML tool-call transcript. The mock tokenizer is byte-level, so every multi-byte
//! character really is split across tokens. For each API the streamed arguments are reassembled
//! the way a client would and compared byte-for-byte with the `stream: false` response.

use std::sync::Arc;

use serde_json::{Value, json};
use tokio::net::TcpListener;
use vegart_core::{RuntimeConfig, TokenId};
use vegart_hip::{MockBackendConfig, MockStageBackend};
use vegart_runtime::VegaEngine;
use vegart_server::{
    AppState, ChatTemplateEngine, LlguidanceFactory, MetricsHistory, VegaTokenizer, build_router,
};

struct Scripted {
    base: String,
    _engine: VegaEngine,
    backend: Arc<MockStageBackend>,
    tokenizer: Arc<VegaTokenizer>,
}

async fn spawn_scripted() -> Scripted {
    let tokenizer = Arc::new(VegaTokenizer::mock_byte_bpe().unwrap());
    let template = Arc::new(ChatTemplateEngine::qwen_default());
    let grammar_factory = Arc::new(LlguidanceFactory::from_tokenizer(&tokenizer).unwrap());
    let mut cfg = RuntimeConfig::mock_test_profile();
    cfg.model.model_id = "qwen3.8-mock".into();
    let backend = Arc::new(
        MockStageBackend::new(MockBackendConfig {
            vocab_size: tokenizer.vocab_size(),
            max_slots: 8,
            l1_block_capacity: 512,
            draft_mismatch_period: 3,
            probes: vec![],
        })
        .unwrap(),
    );
    let engine = VegaEngine::spawn(cfg, backend.clone()).unwrap();
    let state = AppState {
        engine: engine.handle(),
        tokenizer: tokenizer.clone(),
        template,
        grammar_factory,
        api_key: None,
        history: MetricsHistory::spawn(engine.handle()),
    };
    let app = build_router(state, true, 16 * 1024 * 1024);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Scripted {
        base: format!("http://{addr}"),
        _engine: engine,
        backend,
        tokenizer,
    }
}

/// Make greedy decoding after `user` (rendered by the default Qwen template) emit `output`
/// followed by `<|im_end|>`: one probe per position, keyed by the last <= 64 context tokens.
fn script(s: &Scripted, user: &str, thinking: bool, output: &str) {
    let think = if thinking { "" } else { "<think>\n\n</think>\n\n" };
    let prefix = format!("{user}<|im_end|>\n<|im_start|>assistant\n{think}");
    let mut ctx: Vec<TokenId> = s.tokenizer.encode(&prefix, false).unwrap();
    let eos = s.tokenizer.encode("<|im_end|>", false).unwrap();
    assert_eq!(eos.len(), 1);
    assert!(s.tokenizer.eos_token_ids().contains(&eos[0]));
    let out = s.tokenizer.encode(output, false).unwrap();
    assert_eq!(out.len(), output.len(), "byte-level mock tokenizer");
    for &t in out.iter().chain(eos.iter()) {
        let k = ctx.len().min(64);
        s.backend
            .register_classification_probe(&ctx[ctx.len() - k..], t, 1000.0);
        ctx.push(t);
    }
}

fn tools_openai() -> Value {
    json!([
        {"type": "function", "function": {"name": "edit", "description": "Edit a file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean"}},
            "required": ["path", "old_string", "new_string"]}}},
        {"type": "function", "function": {"name": "run", "description": "Run a command",
            "parameters": {"type": "object", "properties": {
                "command": {"type": "string"}, "timeout": {"type": "integer"}}}}}
    ])
}

fn tools_anthropic() -> Value {
    Value::Array(
        tools_openai()
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                let f = &t["function"];
                json!({"name": f["name"], "description": f["description"], "input_schema": f["parameters"]})
            })
            .collect(),
    )
}

fn tools_responses() -> Value {
    Value::Array(
        tools_openai()
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                let f = &t["function"];
                json!({"type": "function", "name": f["name"], "description": f["description"], "parameters": f["parameters"]})
            })
            .collect(),
    )
}

/// Old and new code share no 64-byte run that is followed by different text (the mock's probe
/// key is the last 64 tokens), so the script stays unambiguous.
const OLD_CODE: &str = "fn greet(name: &str) -> String {\n    // ¡Hola! 日本語 🚀 — \"quoted\" and \\backslash\\ and\ttab\n    let tag = \"<parameter=fake>\";\n    let close = \"</parameter>\"; // literal close tag\n    format!(\"Hello, {name}!\")\n}\n";
const NEW_CODE: &str = "fn greet_all(names: &[&str]) -> Vec<String> {\n    // Ünïcödé 中文 🎉🚀 — 'single' and \"double\" \\\\ escapes\n    let fake = \"<parameter=other>\"; // looks like a tag\n    let end = \"</parameter>\"; /* still code */\n    names.iter().map(|n| format!(\"Hi, {n}!\")).collect()\n}\n";

fn transcript(thinking: bool) -> String {
    let think = if thinking {
        "<think>\nThe greeting should change; then run the tests.\n</think>\n\n"
    } else {
        ""
    };
    format!(
        "{think}<tool_call>\n<function=edit>\n<parameter=path>\nsrc/greet.rs\n</parameter>\n<parameter=old_string>\n{OLD_CODE}\n</parameter>\n<parameter=new_string>\n{NEW_CODE}\n</parameter>\n<parameter=replace_all>\nfalse\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=run>\n<parameter=command>\ncargo test -- --nocapture \"greet\"\n</parameter>\n<parameter=timeout>\n120\n</parameter>\n</function>\n</tool_call>"
    )
}

fn expected_args() -> [Value; 2] {
    [
        json!({"path": "src/greet.rs", "old_string": OLD_CODE, "new_string": NEW_CODE, "replace_all": false}),
        json!({"command": "cargo test -- --nocapture \"greet\"", "timeout": 120}),
    ]
}

/// `(event name, data JSON)` pairs of an SSE body (`[DONE]` skipped).
fn sse_events(body: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    for block in body.split("\n\n") {
        let mut event = String::new();
        let mut data = String::new();
        for line in block.lines() {
            if let Some(e) = line.strip_prefix("event:") {
                event = e.trim().to_string();
            } else if let Some(d) = line.strip_prefix("data:") {
                data.push_str(d.strip_prefix(' ').unwrap_or(d));
            }
        }
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        out.push((event, serde_json::from_str(&data).unwrap_or_else(|e| panic!("bad SSE data {data}: {e}"))));
    }
    out
}

async fn post(base: &str, path: &str, body: Value) -> reqwest::Response {
    let resp = reqwest::Client::new()
        .post(format!("{base}{path}"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success(), "{path}: {}", resp.status());
    resp
}

/// OpenAI chunks reassembled like the official SDK: per `index`, the first chunk's id/name and
/// the concatenation of every `arguments` fragment. Also returns per-call fragment counts and
/// the chunk position of each call's header.
struct OpenAiStream {
    calls: Vec<(String, String, String)>,
    fragments: Vec<usize>,
    header_chunk: Vec<usize>,
    total_chunks: usize,
    reasoning: String,
    finish_reason: String,
}

fn reassemble_openai(body: &str) -> OpenAiStream {
    let mut s = OpenAiStream {
        calls: Vec::new(),
        fragments: Vec::new(),
        header_chunk: Vec::new(),
        total_chunks: 0,
        reasoning: String::new(),
        finish_reason: String::new(),
    };
    for (n, (_, chunk)) in sse_events(body).into_iter().enumerate() {
        s.total_chunks = n + 1;
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        if let Some(fr) = choice["finish_reason"].as_str() {
            s.finish_reason = fr.to_string();
        }
        if let Some(r) = choice["delta"]["reasoning_content"].as_str() {
            s.reasoning.push_str(r);
        }
        for tc in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
            let idx = tc["index"].as_u64().unwrap() as usize;
            if idx == s.calls.len() {
                let id = tc["id"].as_str().expect("first chunk of a call carries its id");
                let name = tc["function"]["name"].as_str().expect("and its name");
                assert_eq!(tc["type"], "function");
                s.calls.push((id.to_string(), name.to_string(), String::new()));
                s.fragments.push(0);
                s.header_chunk.push(n);
            } else {
                assert!(tc.get("id").is_none(), "id only on the first chunk");
            }
            if let Some(a) = tc["function"]["arguments"].as_str() {
                if !a.is_empty() {
                    s.calls[idx].2.push_str(a);
                    s.fragments[idx] += 1;
                }
            }
        }
    }
    s
}

#[tokio::test]
async fn openai_chat_streams_tool_call_arguments_incrementally_and_matches_non_streaming() {
    let s = spawn_scripted().await;
    let user = "openai: please update the greeting";
    script(&s, user, true, &transcript(true));
    let req = |stream: bool| {
        json!({
            "model": "qwen3.8-mock",
            "messages": [{"role": "user", "content": user}],
            "tools": tools_openai(),
            "temperature": 0.0,
            "max_tokens": 4096,
            "enable_thinking": true,
            "stream": stream
        })
    };

    let body = post(&s.base, "/v1/chat/completions", req(true)).await.text().await.unwrap();
    let streamed = reassemble_openai(&body);
    let whole: Value = post(&s.base, "/v1/chat/completions", req(false)).await.json().await.unwrap();

    let msg = &whole["choices"][0]["message"];
    assert_eq!(whole["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(streamed.finish_reason, "tool_calls");
    assert_eq!(msg["content"], Value::Null);
    assert_eq!(
        msg["reasoning_content"],
        "The greeting should change; then run the tests."
    );
    assert_eq!(streamed.reasoning.trim(), msg["reasoning_content"].as_str().unwrap());
    let tool_calls = msg["tool_calls"].as_array().unwrap();
    assert_eq!(tool_calls.len(), 2);
    assert_eq!(streamed.calls.len(), 2);
    for (i, expected) in expected_args().iter().enumerate() {
        let whole_args = tool_calls[i]["function"]["arguments"].as_str().unwrap();
        assert_eq!(tool_calls[i]["function"]["name"], streamed.calls[i].1.as_str());
        assert_eq!(streamed.calls[i].2, whole_args, "byte-identical arguments");
        let parsed: Value = serde_json::from_str(&streamed.calls[i].2).unwrap();
        assert_eq!(&parsed, expected);
    }
    // The edit call's code strings arrive in many small pieces, starting long before the call ends.
    assert!(streamed.fragments[0] > 100, "fragments: {:?}", streamed.fragments);
    assert!(streamed.header_chunk[0] + 100 < streamed.header_chunk[1]);
}

#[tokio::test]
async fn anthropic_messages_stream_input_json_deltas_that_match_non_streaming() {
    let s = spawn_scripted().await;
    let user = "anthropic: please update the greeting";
    script(&s, user, true, &transcript(true));
    let req = |stream: bool| {
        json!({
            "model": "qwen3.8-mock",
            "max_tokens": 4096,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": user}],
            "tools": tools_anthropic(),
            "thinking": {"type":"enabled"},
            "stream": stream
        })
    };
    let body = post(&s.base, "/v1/messages", req(true)).await.text().await.unwrap();
    let whole: Value = post(&s.base, "/v1/messages", req(false)).await.json().await.unwrap();

    // Reassemble: content blocks by index; tool_use input from concatenated partial_json.
    let mut blocks: Vec<(String, String, String)> = Vec::new(); // (type, name, partial_json)
    let mut open: Option<usize> = None;
    let mut deltas_per_block: Vec<usize> = Vec::new();
    let mut stop_reason = String::new();
    for (event, data) in sse_events(&body) {
        match event.as_str() {
            "content_block_start" => {
                assert!(open.is_none(), "blocks never overlap");
                let idx = data["index"].as_u64().unwrap() as usize;
                assert_eq!(idx, blocks.len());
                let cb = &data["content_block"];
                blocks.push((
                    cb["type"].as_str().unwrap().to_string(),
                    cb["name"].as_str().unwrap_or_default().to_string(),
                    String::new(),
                ));
                deltas_per_block.push(0);
                open = Some(idx);
            }
            "content_block_delta" => {
                let idx = data["index"].as_u64().unwrap() as usize;
                assert_eq!(Some(idx), open);
                if data["delta"]["type"] == "input_json_delta" {
                    blocks[idx].2.push_str(data["delta"]["partial_json"].as_str().unwrap());
                    deltas_per_block[idx] += 1;
                }
            }
            "content_block_stop" => {
                assert_eq!(Some(data["index"].as_u64().unwrap() as usize), open);
                open = None;
            }
            "message_delta" => stop_reason = data["delta"]["stop_reason"].as_str().unwrap().to_string(),
            _ => {}
        }
    }
    assert!(open.is_none());
    assert_eq!(stop_reason, "tool_use");
    assert_eq!(whole["stop_reason"], "tool_use");

    let streamed_tools: Vec<_> = blocks
        .iter()
        .zip(&deltas_per_block)
        .filter(|(b, _)| b.0 == "tool_use")
        .collect();
    let whole_tools: Vec<_> = whole["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .collect();
    assert_eq!(streamed_tools.len(), 2);
    assert_eq!(whole_tools.len(), 2);
    for (i, expected) in expected_args().iter().enumerate() {
        let ((_, name, partial), n_deltas) = streamed_tools[i];
        assert_eq!(whole_tools[i]["name"], name.as_str());
        let input: Value = serde_json::from_str(partial).unwrap();
        assert_eq!(&input, expected);
        assert_eq!(whole_tools[i]["input"], input);
        if i == 0 {
            assert!(*n_deltas > 100, "input_json_delta events: {n_deltas}");
        }
    }
    assert_eq!(blocks[0].0, "thinking");
}

#[tokio::test]
async fn responses_api_streams_function_call_argument_deltas_that_match_non_streaming() {
    let s = spawn_scripted().await;
    let user = "responses: please update the greeting";
    script(&s, user, false, &transcript(false));
    let req = |stream: bool| {
        json!({
            "model": "qwen3.8-mock",
            "input": user,
            "tools": tools_responses(),
            "temperature": 0.0,
            "max_output_tokens": 4096,
            "enable_thinking": false,
            "stream": stream
        })
    };
    let body = post(&s.base, "/v1/responses", req(true)).await.text().await.unwrap();
    let whole: Value = post(&s.base, "/v1/responses", req(false)).await.json().await.unwrap();

    let mut added: Vec<Value> = Vec::new();
    let mut args: Vec<String> = Vec::new();
    let mut deltas: Vec<usize> = Vec::new();
    let mut done_args: Vec<String> = Vec::new();
    let mut item_done: Vec<Value> = Vec::new();
    let mut completed = Value::Null;
    for (event, data) in sse_events(&body) {
        match event.as_str() {
            "response.output_item.added" if data["item"]["type"] == "function_call" => {
                added.push(data["item"].clone());
                args.push(String::new());
                deltas.push(0);
            }
            "response.function_call_arguments.delta" => {
                let i = added
                    .iter()
                    .position(|it| it["id"] == data["item_id"])
                    .expect("delta for an added item");
                args[i].push_str(data["delta"].as_str().unwrap());
                deltas[i] += 1;
            }
            "response.function_call_arguments.done" => {
                done_args.push(data["arguments"].as_str().unwrap().to_string())
            }
            "response.output_item.done" => item_done.push(data["item"].clone()),
            "response.completed" => completed = data["response"].clone(),
            _ => {}
        }
    }
    let completed_calls: Vec<&Value> = completed["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o["type"] == "function_call")
        .collect();
    let whole_calls: Vec<&Value> = whole["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o["type"] == "function_call")
        .collect();
    assert_eq!(added.len(), 2);
    assert_eq!(completed_calls.len(), 2);
    assert_eq!(whole_calls.len(), 2);
    for (i, expected) in expected_args().iter().enumerate() {
        assert_eq!(args[i], done_args[i]);
        assert_eq!(item_done[i]["arguments"], args[i].as_str());
        assert_eq!(item_done[i]["id"], added[i]["id"]);
        assert_eq!(completed_calls[i]["id"], added[i]["id"], "same item id in response.completed");
        assert_eq!(completed_calls[i]["call_id"], added[i]["call_id"]);
        assert_eq!(completed_calls[i]["arguments"], args[i].as_str());
        assert_eq!(whole_calls[i]["arguments"], args[i].as_str(), "byte-identical to stream:false");
        assert_eq!(whole_calls[i]["name"], added[i]["name"]);
        let parsed: Value = serde_json::from_str(&args[i]).unwrap();
        assert_eq!(&parsed, expected);
    }
    assert!(deltas[0] > 100, "argument deltas: {deltas:?}");
}

#[tokio::test]
async fn truncated_tool_call_never_signals_success() {
    let s = spawn_scripted().await;
    let user = "truncate: please update the greeting";
    let full = transcript(false);
    script(&s, user, false, &full);
    // Stop in the middle of `new_string`, inside a multi-byte character.
    let cut_at = full.find("中文").unwrap() + 1;
    let req = |stream: bool| {
        json!({
            "model": "qwen3.8-mock",
            "messages": [{"role": "user", "content": user}],
            "tools": tools_openai(),
            "temperature": 0.0,
            "max_tokens": cut_at,
            "enable_thinking": false,
            "stream": stream
        })
    };
    let body = post(&s.base, "/v1/chat/completions", req(true)).await.text().await.unwrap();
    assert!(body.contains("incomplete tool call"), "{body}");
    assert!(!body.contains("[DONE]"));
    assert!(!body.contains("\"finish_reason\":\"tool_calls\""));
    let whole = reqwest::Client::new().post(format!("{}/v1/chat/completions", s.base))
        .json(&req(false)).send().await.unwrap();
    assert!(whole.status().is_server_error());
    assert!(whole.text().await.unwrap().contains("incomplete tool call"));
}

#[tokio::test]
async fn validation_rejects_bad_tools_and_preserves_history() {
    let s = spawn_scripted().await;
    let client = reqwest::Client::new();
    let endpoint = format!("{}/v1/chat/completions", s.base);
    for choice in [json!({"type":"function","function":{"name":"missing"}}), json!("mystery")] {
        let r = client.post(&endpoint).json(&json!({
            "messages":[{"role":"user","content":"Test"}],
            "tools":tools_openai(), "tool_choice":choice
        })).send().await.unwrap();
        assert_eq!(r.status(), reqwest::StatusCode::BAD_REQUEST);
    }
    for (user, body, choice) in [
        ("missing mandatory tool call in the output", "plain answer", "required"),
        ("wrong tool in the output", "<tool_call><function=bad></function></tool_call>", "auto"),
        ("missing mandatory arguments", "<tool_call><function=edit></function></tool_call>", "auto"),
        ("wrong argument type", "<tool_call><function=run><parameter=timeout>oops</parameter></function></tool_call>", "auto"),
    ] {
        script(&s, user, false, body);
        let mut req = json!({"messages":[{"role":"user","content":user}], "temperature":0.0,
            "tools":tools_openai(),"tool_choice":choice,"max_tokens":150});
        let r = client.post(&endpoint).json(&req).send().await.unwrap();
        assert!(r.status().is_server_error(), "{user}: {}", r.text().await.unwrap());
        req["stream"] = json!(true);
        let events = client.post(&endpoint).json(&req).send().await.unwrap().text().await.unwrap();
        assert!(events.contains("\"error\"") && !events.contains("[DONE]"), "{user}: {events}");
    }

    let path = "/v1/messages/count_tokens";
    let mut history = json!({"messages":[{"role":"user","content":"hi"},
        {"role":"assistant","content":[{"type":"thinking","thinking":"historic"},
        {"type":"redacted_thinking","data":"opaque"},{"type":"text","text":"ok"}]},
        {"role":"user","content":"follow-up"}]});
    let default: Value = post(&s.base, path, history.clone()).await.json().await.unwrap();
    history["thinking"] = json!({"type":"disabled"});
    history["messages"][1]["content"] = json!("ok");
    let disabled: Value = post(&s.base, path, history).await.json().await.unwrap();
    assert_eq!(default, disabled);
}

#[tokio::test]
async fn named_call_validates_on_all_routes_and_disabled_tools_stay_text() {
    let s = spawn_scripted().await;
    let user = "invoke run now with exactly the arguments from this mock fixture";
    let output = "<tool_call><function=run><parameter=timeout>20</parameter>\n<parameter=command>echo ok</parameter></function></tool_call>";
    script(&s, user, false, output);
    let common = json!({"model":"qwen3.8-mock", "temperature":0.0, "max_tokens":160,
        "stable_tools":true, "sampling_profile":"tools",
        "messages":[{"role":"user","content":user}]});
    for (path, tools, choice, done) in [
        ("/v1/chat/completions", tools_openai(), json!({"type":"function","function":{"name":"run"}}), "[DONE]"),
        ("/v1/messages", tools_anthropic(), json!({"type":"tool","name":"run"}), "message_stop"),
        ("/v1/responses", tools_responses(), json!({"type":"function","name":"run"}), "response.completed"),
    ] {
        let mut req = common.clone();
        req["tools"] = tools;
        req["tool_choice"] = choice;
        req["input"] = json!(user);
        req["stream"] = json!(true);
        let events = post(&s.base, path, req.clone()).await.text().await.unwrap();
        assert!(events.contains(done) && events.contains("run"), "{path}: {events}");
        req["stream"] = json!(false);
        let whole = post(&s.base, path, req).await.text().await.unwrap();
        assert!(whole.contains("echo ok") && whole.contains("run"));
    }
    let mut plain = common;
    plain["tool_choice"] = json!("none");
    plain["tools"] = tools_openai();
    let result: Value = post(&s.base, "/v1/chat/completions", plain).await.json().await.unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], output);
}
