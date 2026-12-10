use std::process::Command;

use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use tokio::net::TcpListener;
use vegart_core::gguf::{GgufBuilder, GgufValue};
use vegart_core::quant::GgmlType;

fn vegart_bin() -> &'static str {
    env!("CARGO_BIN_EXE_vegart")
}

#[test]
fn cli_inspect_parses_synthetic_gguf_reports_estimate_and_guards_overflow() {
    let dir = tempfile::tempdir().unwrap();
    let gguf_path = dir.path().join("synthetic.gguf");

    let bytes = GgufBuilder::new()
        .add_meta("general.name", GgufValue::String("qwen3.8-synth".into()))
        .add_tensor("token_embd.weight", vec![128], GgmlType::Q8_0, vec![0u8; 34 * 4])
        .unwrap()
        .add_tensor(
            "blk.0.ffn_gate_exps.weight",
            vec![512],
            GgmlType::Iq3S,
            vec![0u8; 110 * 2],
        )
        .unwrap()
        .add_tensor(
            "blk.25.ffn_gate_exps.weight",
            vec![512],
            GgmlType::Iq3S,
            vec![0u8; 110 * 2],
        )
        .unwrap()
        .add_tensor("output.weight", vec![512], GgmlType::Q6K, vec![0u8; 210 * 2])
        .unwrap()
        .build()
        .unwrap();
    std::fs::write(&gguf_path, bytes).unwrap();

    let out = Command::new(vegart_bin())
        .args([
            "inspect",
            "--gguf",
            gguf_path.to_str().unwrap(),
            "--max-slots",
            "8",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "vegart inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["gguf_tensor_count"], 4);
    assert_eq!(val["residency_estimate_only"], true);
    assert_eq!(val["gguf_coverage"]["complete_model_coverage"], false);
    assert_eq!(val["vram_plan"]["tokens_per_gib_per_gpu"], 189_573);

    // `--require-complete` MUST fail on partial 4-tensor fixture!
    let incomplete = Command::new(vegart_bin())
        .args([
            "inspect",
            "--gguf",
            gguf_path.to_str().unwrap(),
            "--require-complete",
        ])
        .output()
        .unwrap();
    assert!(!incomplete.status.success());

    // Overflowing `--l2-gib` MUST return clean error (no panic!)
    let overflow = Command::new(vegart_bin())
        .args(["inspect", "--l2-gib", "18446744073709551615"])
        .output()
        .unwrap();
    assert!(!overflow.status.success());
    assert!(String::from_utf8_lossy(&overflow.stderr).contains("overflow"));
}

#[test]
fn cli_parity_mock_passes_all_five_paths_and_rejects_bad_tolerance() {
    let out = Command::new(vegart_bin())
        .args(["parity", "--json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "vegart parity failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["all_passed"], true);
    assert_eq!(val["checks"].as_array().unwrap().len(), 5);

    // Non-finite or oversized tolerance (> 1e-3) MUST be rejected!
    for bad_tol in ["NaN", "inf", "0.5", "-0.001"] {
        let bad = Command::new(vegart_bin())
            .args(["parity", "--max-logprob-diff", bad_tol])
            .output()
            .unwrap();
        assert!(
            !bad.status.success(),
            "expected tolerance '{bad_tol}' to be rejected"
        );
    }
}

#[test]
fn cli_bench_mock_runs_cleanly() {
    let out = Command::new(vegart_bin())
        .args(["bench", "--concurrency", "4", "--max-tokens", "8", "--json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "vegart bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["batch_concurrency"], 4);
    assert!(val["solo_decode_tok_s"].as_f64().unwrap() > 0.0);
    assert!(val["cached_prefix_tokens"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn cli_live_parity_rejects_degraded_fixture_and_bench_rejects_http_401() {
    // 1) Degraded loopback server returning wrong text, no logprobs, 0 cached_tokens, and extra JSON keys
    let degraded_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(serde_json::json!({
                "id": "bad",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "{\"answer\":\"no\",\"extra\":true}" },
                    "logprobs": null,
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 2100,
                    "completion_tokens": 5,
                    "total_tokens": 2105,
                    "prompt_tokens_details": { "cached_tokens": 0 }
                }
            }))
        }),
    );
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a1 = l1.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(l1, degraded_app).await;
    });

    // Without a baseline -> rejected immediately
    let no_base = tokio::process::Command::new(vegart_bin())
        .args(["parity", "--base-url", &format!("http://{a1}")])
        .output()
        .await
        .unwrap();
    assert!(!no_base.status.success());

    // Even when comparing against itself (`--baseline-url`) -> rejected for missing logprobs, 0 cached_tokens, extra JSON key!
    let self_cmp = tokio::process::Command::new(vegart_bin())
        .args([
            "parity",
            "--base-url",
            &format!("http://{a1}"),
            "--baseline-url",
            &format!("http://{a1}"),
        ])
        .output()
        .await
        .unwrap();
    assert!(
        !self_cmp.status.success(),
        "degraded loopback fixture must NEVER pass parity!"
    );

    // 2) HTTP 401 server -> `vegart bench` MUST fail with non-zero exit code!
    let unauth_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({ "error": { "message": "unauthorized" } })),
            )
        }),
    );
    let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a2 = l2.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(l2, unauth_app).await;
    });

    let bench_401 = tokio::process::Command::new(vegart_bin())
        .args([
            "bench",
            "--base-url",
            &format!("http://{a2}"),
            "--concurrency",
            "2",
            "--max-tokens",
            "4",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        !bench_401.status.success(),
        "vegart bench must fail on HTTP 401 responses!"
    );
}
