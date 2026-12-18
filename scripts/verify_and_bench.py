#!/usr/bin/env python3
"""
VegaRT GPU Verification, Parity Gate & Benchmark Harness (Dual-MI50 / gfx906).

Runs the verification sequence from AGENTS.md:
  1. Optional HIP kernel build + zero-spill audit (`0 B` scratch spill) + `ctest`
  2. Optional gfx906 Tensile rocBLAS autotuning (`tune_rocblas_gfx906`)
  3. Optional Rust `--features hip --release` build
  4. Isolated local server on `127.0.0.1:<port>` (always torn down in `finally`)
  5. 5-path live parity gate (aborts immediately on any failure):
       (a) Short prompt (< 256 tok) deterministic greedy check
       (b) Long prompt (>= 2,048 tok) chunked pipelined prefill check
       (c) Cached-prefix radix-hit parity vs cold uncached prefill
       (d) Structured-output JSON schema + max_tokens=1 logprobs classification (>95% mass)
       (e) Concurrent 4-slot & 8-slot batch decode parity vs isolated single-slot baseline
  6. Optional path (f) multi-turn agentic workload at recommended sampling defaults
     (`temperature=1.0, top_p=0.95, top_k=20`, thinking + tools, cached prefix growth past 16k),
     optional T>0 sampling-exactness probe (GPU / speculative rows vs the CPU reference sampler),
     and optional cross-restart L3 NVMe restore parity probe
  7. Throughput & latency benchmark suite + optional A/B env sweep

Use `--config` to launch with a `vegart.toml`, or `--external-url` to test an already-running server.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


BENCHMARK_TARGETS = {
    "solo_prose_256_tok_s": (">=", 56.8, "tok/s e2e (59.3 pure)"),
    "solo_code_256_tok_s": (">=", 91.8, "tok/s e2e (98.6 pure)"),
    "conc4_code_256_tok_s": (">=", 141.0, "overall tok/s e2e (146.6 pure)"),
    "conc8_code_256_tok_s": (">=", 250.0, "overall tok/s target"),
    "cold_3800_prefill_tok_s": (">=", 935.0, "tok/s"),
    "short_50_ttft_ms": ("<=", 287.0, "ms"),
    "short_300_500_prefill_tok_s": (">=", 350.0, "tok/s"),
    "cached_3800_restore_ms": ("<=", 146.0, "ms"),
}


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")


def http_json(
    base_url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> tuple[dict[str, Any], float]:
    url = f"{base_url}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return json.loads(raw), elapsed_ms


def http_stream_chat(
    base_url: str,
    payload: dict[str, Any],
    timeout: float = 300.0,
) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    url = f"{base_url}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    chunk_gaps_ms: list[float] = []
    chunk_times: list[float] = []
    # What each streamed chunk carried: "t" tool-call data (since M15 the header and then argument
    # fragments as they are generated; before M15 one complete call), "c" content, "r" reasoning.
    chunk_kinds: list[str] = []
    # A short excerpt of each chunk's payload, to tell what a long gap ended on.
    chunk_texts: list[str] = []
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if "error" in obj:
                raise RuntimeError(f"chat stream failed: {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            finish_reason = choices[0].get("finish_reason") or finish_reason
            delta = choices[0].get("delta") or {}
            c_piece = delta.get("content") or ""
            r_piece = delta.get("reasoning_content") or ""
            tc_piece = delta.get("tool_calls") or []
            if not (c_piece or r_piece or tc_piece):
                continue
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            elif t_last is not None:
                chunk_gaps_ms.append((now - t_last) * 1e3)
            t_last = now
            chunk_times.append(now)
            chunk_kinds.append("t" if tc_piece else ("c" if c_piece else "r"))
            tc_text = "".join(
                ((p.get("function") or {}).get("name") or "") + ((p.get("function") or {}).get("arguments") or "")
                for p in tc_piece
            )
            chunk_texts.append((c_piece or r_piece or tc_text)[:48])
            content.append(c_piece)
            reasoning.append(r_piece)
            # Merge tool-call deltas by index like the OpenAI SDK: the first delta of a call carries
            # id / name, later ones append `arguments` fragments.
            for piece in tc_piece:
                idx = int(piece.get("index", len(tool_calls)))
                while len(tool_calls) <= idx:
                    tool_calls.append({"id": None, "type": "function", "function": {"name": None, "arguments": ""}})
                slot = tool_calls[idx]
                if piece.get("id"):
                    slot["id"] = piece["id"]
                fn = piece.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] = fn["name"]
                slot["function"]["arguments"] += fn.get("arguments") or ""
        else:
            raise RuntimeError("chat stream closed before [DONE]")
    if finish_reason is None or not usage:
        raise RuntimeError("chat stream omitted finish reason or requested usage")
    t_end = time.perf_counter()
    ttft_ms = ((t_first or t_end) - t_start) * 1e3
    total_ms = (t_end - t_start) * 1e3
    decode_ms = max((t_end - (t_first or t_start)) * 1e3, 1e-3)
    return {
        "text": "".join(reasoning) + "".join(content),
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "decode_ms": decode_ms,
        "chunk_gaps_ms": chunk_gaps_ms,
        # Absolute `time.perf_counter()` stamps, comparable across threads of this process.
        "t_start": t_start,
        "t_first": t_first if t_first is not None else t_end,
        "chunk_times": chunk_times,
        "chunk_kinds": chunk_kinds,
        "chunk_texts": chunk_texts,
    }


def wait_server_ready(
    base_url: str, proc: subprocess.Popen[bytes] | None, timeout_s: float = 480.0
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vegart server exited prematurely with code {proc.returncode}")
        try:
            data, _ = http_json(base_url, "/health", None, timeout=5.0)
            if data.get("status") == "ok" or data:
                return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"vegart server did not become ready within {timeout_s}s")


def build_long_prompt(target_words: int, seed_tag: str) -> str:
    para = (
        f"[{seed_tag}] Distributed systems reliability depends on deterministic state machines, "
        "bounded tail latency, strict write-ahead checksums, and reproducible paging invariants "
        "across heterogeneous accelerators. Each storage block stores fixed-width quantized key "
        "and value lanes alongside pooled causal index vectors so partial prefix reuse never "
        "contaminates concurrent request slots. "
    )
    repeats = max(1, target_words // 45)
    body = "\n".join(f"Section {i}: {para}" for i in range(repeats))
    return (
        f"{body}\n\n"
        "Summarize the core invariant described above in one concise sentence without preamble."
    )


def run_five_path_parity_gate(base_url: str, model_id: str) -> None:
    print("\n=== Running Mandatory 5-Path Live Parity Gate ===", flush=True)

    # (a) Short prompt (< 256 tokens): deterministic greedy repeatability
    short_req = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with the exact integer sum of 17 + 25."}],
        "temperature": 0.0,
        "max_tokens": 24,
        "logprobs": True,
        "top_logprobs": 3,
    }
    r_a1, _ = http_json(base_url, "/v1/chat/completions", short_req)
    r_a2, _ = http_json(base_url, "/v1/chat/completions", short_req)
    txt_a1 = r_a1["choices"][0]["message"].get("content", "")
    txt_a2 = r_a2["choices"][0]["message"].get("content", "")
    if txt_a1 != txt_a2 or "42" not in txt_a1:
        raise AssertionError(f"Path (a) failed: run1={txt_a1!r}, run2={txt_a2!r}")
    print(f"[PASS] Path (a) short prompt deterministic: {txt_a1.strip()!r}", flush=True)

    # (b) Long prompt (>= 2,048 tokens) + (c) Cached-prefix radix-hit parity
    long_prompt = build_long_prompt(2200, "PARITY_LONG_B")
    long_req = {
        "model": model_id,
        "messages": [{"role": "user", "content": long_prompt}],
        "temperature": 0.0,
        "max_tokens": 32,
        "logprobs": True,
        "top_logprobs": 3,
    }
    r_cold, cold_ms = http_json(base_url, "/v1/chat/completions", long_req)
    r_hit, hit_ms = http_json(base_url, "/v1/chat/completions", long_req)
    ptoks = r_cold.get("usage", {}).get("prompt_tokens", 0)
    if ptoks < 2048:
        raise AssertionError(f"Path (b) expected >= 2048 prompt_tokens, got {ptoks}")
    c_cold = r_cold["choices"][0]["message"].get("content", "")
    c_hit = r_hit["choices"][0]["message"].get("content", "")
    if c_cold != c_hit:
        raise AssertionError(f"Path (c) cached vs cold mismatch:\n  cold={c_cold!r}\n  hit ={c_hit!r}")
    lp_cold = [t["logprob"] for t in (r_cold["choices"][0].get("logprobs") or {}).get("content", [])]
    lp_hit = [t["logprob"] for t in (r_hit["choices"][0].get("logprobs") or {}).get("content", [])]
    max_lp_diff = max((abs(a - b) for a, b in zip(lp_cold, lp_hit)), default=0.0)
    if max_lp_diff > 1e-2:
        raise AssertionError(f"Path (c) cached vs cold max logprob diff {max_lp_diff:.4e} > 1e-2")
    print(
        f"[PASS] Path (b)+(c) long ({ptoks} tok) cold={cold_ms:.0f}ms vs cached={hit_ms:.0f}ms, "
        f"exact text match, max_lp_diff={max_lp_diff:.2e}",
        flush=True,
    )

    # (d) Structured-output JSON schema + max_tokens=1 logprobs classification (>95% mass, zero positional bias)
    schema_req = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": "Return JSON with city='Paris' and country='France'."}
        ],
        "temperature": 0.0,
        "max_tokens": 48,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "geo",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "country": {"type": "string"},
                    },
                    "required": ["city", "country"],
                    "additionalProperties": False,
                },
            },
        },
    }
    r_schema, _ = http_json(base_url, "/v1/chat/completions", schema_req)
    parsed = json.loads(r_schema["choices"][0]["message"]["content"])
    if parsed.get("city") != "Paris" or parsed.get("country") != "France":
        raise AssertionError(f"Path (d) schema output mismatch: {parsed!r}")

    for perm_idx, (opt_a, opt_b, expected) in enumerate(
        [("Paris", "Tokyo", "A"), ("Tokyo", "Paris", "B")]
    ):
        cls_req = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Answer with a single capital letter (A or B) only. "
                        f"Which city is the capital of France?\nA) {opt_a}\nB) {opt_b}"
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 5,
        }
        r_cls, _ = http_json(base_url, "/v1/chat/completions", cls_req)
        tok_txt = r_cls["choices"][0]["message"].get("content", "").strip()
        lp_items = (r_cls["choices"][0].get("logprobs") or {}).get("content", [])
        prob = math.exp(lp_items[0]["logprob"]) if lp_items else 0.0
        if tok_txt != expected or prob < 0.95:
            raise AssertionError(
                f"Path (d) classification perm {perm_idx} failed: got {tok_txt!r} (p={prob:.4f}), "
                f"expected {expected!r} with p >= 0.95"
            )
    print("[PASS] Path (d) JSON schema + sharp (>95%) zero-bias classification logprobs", flush=True)

    # (e) Concurrent 4-slot & 8-slot batch decode parity vs isolated single-slot baseline
    prompts_e = [
        f"Write a short numbered list of 5 facts about prime number {p}."
        for p in [2, 3, 5, 7, 11, 13, 17, 19]
    ]
    isolated: list[str] = []
    for p in prompts_e:
        r, _ = http_json(
            base_url,
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": 48,
            },
        )
        isolated.append(r["choices"][0]["message"].get("content", ""))

    for conc in (4, 8):
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [
                ex.submit(
                    http_json,
                    base_url,
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": prompts_e[i]}],
                        "temperature": 0.0,
                        "max_tokens": 48,
                    },
                )
                for i in range(conc)
            ]
            outs = [f.result()[0]["choices"][0]["message"].get("content", "") for f in futs]
        for i in range(conc):
            if outs[i] != isolated[i]:
                raise AssertionError(
                    f"Path (e) conc={conc} slot {i} diverged from isolated baseline!\n"
                    f"  isolated={isolated[i]!r}\n  conc    ={outs[i]!r}"
                )
    print("[PASS] Path (e) 4-slot & 8-slot concurrent decode bitwise matches isolated baseline", flush=True)


# ---------------------------------------------------------------------------------------------
# Cross-binary baseline parity: identical greedy probes on the known-good binary and on the
# candidate. Probes whose prefill is cut into the same micro-chunks on both binaries must match
# token for token with per-token logprobs within lp_tol; probes chunked differently are only
# sanity-checked (see CHUNK_VARIANT_PROBES).
# ---------------------------------------------------------------------------------------------


def _baseline_agent_messages(extra_turn: bool) -> list[dict[str, Any]]:
    """Deterministic ~4k-token tool conversation with several message boundaries."""
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": f"[BASELINE_V1] {AGENT_SYSTEM_PROMPT}"},
        {"role": "user", "content": AGENT_TASK},
    ]
    calls = [
        ("read_file", {"path": "crates/blockpool/src/evict.rs"}),
        ("run_shell", {"command": "cargo test -p blockpool -- --nocapture"}),
    ]
    for i, (name, args) in enumerate(calls):
        cid = f"call_base_{i}"
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "content": synth_tool_result(name, args, i)})
    if extra_turn:
        msgs.append({"role": "user", "content": agent_followup(2)})
    return msgs


def run_baseline_probes(base_url: str, model_id: str) -> dict[str, Any]:
    print("\n=== Cross-binary baseline probes (greedy, logprobs) ===", flush=True)
    probes: dict[str, Any] = {}

    def probe(name: str, req: dict[str, Any]) -> None:
        body = {"model": model_id, "temperature": 0.0, "logprobs": True, "top_logprobs": 5, **req}
        r, ms = http_json(base_url, "/v1/chat/completions", body, timeout=900.0)
        ch = r["choices"][0]
        lps = (ch.get("logprobs") or {}).get("content", []) or []
        usage = r.get("usage", {})
        probes[name] = {
            "content": ch["message"].get("content") or "",
            "tool_calls": ch["message"].get("tool_calls") or [],
            "tokens": [t["token"] for t in lps],
            "logprobs": [t["logprob"] for t in lps],
            "top": [{c["token"]: c["logprob"] for c in (t.get("top_logprobs") or [])} for t in lps],
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        }
        print(
            f"  {name:<14} prompt={probes[name]['prompt_tokens']:>6} cached={probes[name]['cached_tokens']:>6} "
            f"gen={len(lps):>3} {ms:7.0f} ms",
            flush=True,
        )

    probe("short", {"messages": [{"role": "user", "content": "Reply with the exact integer sum of 17 + 25."}],
                    "max_tokens": 24})
    probe("long_cold", {"messages": [{"role": "user", "content": build_long_prompt(2600, "BASELINE_LONG_V1")}],
                        "max_tokens": 32})
    for i, (a, b) in enumerate([("Paris", "Tokyo"), ("Tokyo", "Paris")]):
        probe(f"cls_{i}", {
            "messages": [{"role": "user", "content": (
                "Answer with a single capital letter (A or B) only. "
                f"Which city is the capital of France?\nA) {a}\nB) {b}")}],
            "max_tokens": 1,
        })
    # Two message boundaries only (system/tool block and user turn): every checkpoint policy cuts
    # this cold prompt at the same offsets, so it has to match exactly across binaries.
    probe("agent2_cold", {"messages": [
        {"role": "system", "content": f"[BASELINE_V2] {AGENT_SYSTEM_PROMPT}"},
        {"role": "user", "content": AGENT_TASK + "\n\n" + build_long_prompt(1800, "BASELINE_AGENT2_V1")},
    ], "tools": AGENT_TOOLS, "max_tokens": 48, "enable_thinking": True})
    probe("agent_cold", {"messages": _baseline_agent_messages(False), "tools": AGENT_TOOLS,
                         "max_tokens": 64, "enable_thinking": True})
    probe("agent_cached", {"messages": _baseline_agent_messages(True), "tools": AGENT_TOOLS,
                           "max_tokens": 64, "enable_thinking": True})
    if probes["agent_cached"]["cached_tokens"] == 0:
        raise AssertionError("baseline probe agent_cached did not reuse the cached prefix")
    return probes


# Probes whose prompt has more than two message boundaries: checkpoint placement may cut them into
# different micro-chunks on the two binaries. A probe that restored a different cached prefix on the
# two binaries is chunked differently too. Different chunk cuts change FP32 rounding, and past 2,048
# tokens QSA's top-k page selection can turn that into logprob shifts of tenths, so these probes can
# only be sanity-checked across binaries; exactness is checked on the probes cut the same way.
CHUNK_VARIANT_PROBES = {"agent_cold", "agent_cached"}


def compare_baseline_probes(base: dict[str, Any], cand: dict[str, Any], lp_tol: float = 1e-2) -> dict[str, float]:
    worst = 0.0
    exact = 0
    for name, b in base.items():
        c = cand.get(name)
        if c is None:
            raise AssertionError(f"baseline probe {name!r} missing from candidate run")
        if c["prompt_tokens"] != b["prompt_tokens"]:
            raise AssertionError(f"baseline probe {name}: prompt_tokens {c['prompt_tokens']} != {b['prompt_tokens']}")
        variant = name in CHUNK_VARIANT_PROBES or c["cached_tokens"] != b["cached_tokens"]
        n = min(len(b["tokens"]), len(c["tokens"]))
        k = next((i for i in range(n) if b["tokens"][i] != c["tokens"][i]), n)
        d = max((abs(x - y) for x, y in zip(b["logprobs"][:k], c["logprobs"][:k])), default=0.0)
        tag = f"cached {b['cached_tokens']} / {c['cached_tokens']}"
        if not variant:
            if c["tokens"] != b["tokens"]:
                raise AssertionError(
                    f"baseline probe {name}: token sequences diverge at {k}: baseline={b['tokens'][k:k + 4]!r} "
                    f"candidate={c['tokens'][k:k + 4]!r} ({tag})"
                )
            if d > lp_tol:
                raise AssertionError(f"baseline probe {name}: max logprob diff {d:.3e} > {lp_tol:.0e}")
            worst = max(worst, d)
            exact += 1
            print(f"  [match] {name:<14} tokens identical, max |dlogprob| = {d:.2e} ({tag})", flush=True)
            continue
        # Chunked differently: the candidate's choice at the first divergence must be one the baseline
        # also rated plausible (its top 5), and no logprob may be NaN.
        if any(x != x for x in c["logprobs"]):
            raise AssertionError(f"baseline probe {name}: NaN logprob in candidate run")
        if k < n:
            b_top = b.get("top", [{}] * (k + 1))[k]
            ct = c["tokens"][k]
            if ct not in b_top:
                raise AssertionError(
                    f"baseline probe {name}: candidate token {ct!r} at {k} is not in the baseline's top 5 {list(b_top)} ({tag})"
                )
            print(f"  [chunk-variant] {name:<10} diverges at {k}: baseline {b['tokens'][k]!r} {b_top.get(b['tokens'][k], 0):.3f}, "
                  f"candidate {ct!r} (baseline lp {b_top[ct]:.3f}); prefix max |dlogprob| = {d:.2e} ({tag})", flush=True)
        else:
            print(f"  [chunk-variant] {name:<10} tokens identical, max |dlogprob| = {d:.2e} ({tag})", flush=True)
    if exact == 0:
        raise AssertionError("no baseline probe was cut into the same chunks on both binaries")
    print(f"[PASS] Cross-binary baseline parity: {exact} exact probes, worst |dlogprob| = {worst:.2e}", flush=True)
    return {"baseline_max_dlogprob": worst, "baseline_exact_probes": float(exact)}


# ---------------------------------------------------------------------------------------------
# Path (f): realistic multi-turn agentic workload at the model's recommended sampling defaults.
# ---------------------------------------------------------------------------------------------

AGENT_SAMPLING: dict[str, Any] = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def _tool(name: str, desc: str, props: dict[str, tuple[str, str]], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
                "required": required,
            },
        },
    }


AGENT_TOOLS = [
    _tool(
        "read_file",
        "Read a UTF-8 text file from the repository; returns numbered lines.",
        {
            "path": ("string", "Repository-relative file path."),
            "start_line": ("integer", "First line to return (1-based)."),
            "end_line": ("integer", "Last line to return (inclusive)."),
        },
        ["path"],
    ),
    _tool(
        "search_code",
        "Regex search across the repository; returns `path:line: text` matches.",
        {
            "pattern": ("string", "Rust-flavoured regular expression."),
            "glob": ("string", "Optional path glob filter, e.g. `crates/**/*.rs`."),
        },
        ["pattern"],
    ),
    _tool("list_dir", "List directory entries.", {"path": ("string", "Repository-relative directory.")}, ["path"]),
    _tool(
        "run_shell",
        "Run a shell command in the repository root; returns exit code, stdout and stderr.",
        {
            "command": ("string", "Command line to execute."),
            "timeout_s": ("integer", "Timeout in seconds (default 120)."),
        },
        ["command"],
    ),
    _tool(
        "run_tests",
        "Run `cargo test` for the workspace or a filtered subset.",
        {
            "package": ("string", "Optional cargo package name."),
            "filter": ("string", "Optional test name filter."),
        },
        [],
    ),
    _tool(
        "apply_patch",
        "Apply a unified diff to the working tree.",
        {"patch": ("string", "Unified diff with ---/+++ headers.")},
        ["patch"],
    ),
    _tool(
        "write_file",
        "Create or overwrite a file.",
        {
            "path": ("string", "Repository-relative file path."),
            "content": ("string", "Full new file contents."),
        },
        ["path", "content"],
    ),
    _tool("web_fetch", "Fetch a documentation URL as Markdown.", {"url": ("string", "Absolute https URL.")}, ["url"]),
]
AGENT_TOOL_NAMES = {t["function"]["name"] for t in AGENT_TOOLS}

AGENT_SYSTEM_PROMPT = """You are a senior Rust engineer working as an autonomous coding agent inside a
developer's repository. You have tools to read files, search code, run shell commands and tests,
and apply patches. Work like a careful engineer:

1. Investigate before editing. Read the relevant modules and reproduce failures before proposing
   a fix. Never guess file contents; read them.
2. Prefer the smallest correct change that fixes the root cause. Do not paper over symptoms with
   retries, sleeps, or broad catch-alls.
3. Keep `unsafe` out of safe crates. Preserve existing error types and naming conventions.
4. Every behavioural change needs a regression test that fails before the fix and passes after.
5. After editing, run the narrowest test command that exercises the change, then the package tests.
6. Report concrete evidence: file paths, line numbers, failing assertions, and command output.
7. Use tools whenever you need information from the repository; call several tools in one turn
   when the calls are independent.

Repository layout (abridged):
- crates/blockpool: reference-counted block pool with LRU eviction and pinning.
- crates/slot_table: per-slot block tables, copy-on-write forks, and lease tracking.
- crates/checkpoint: prefix checkpoints, radix index, and spill-to-disk persistence.
- crates/server: HTTP front end, request admission and scheduling.

Coding conventions: rustfmt defaults, clippy pedantic clean, `thiserror` error enums, `tracing`
for logs, no panics on request paths, and newtype IDs (`BlockId`, `SlotId`, `LeaseId`) instead of
raw integers across module boundaries."""

AGENT_TASK = """`cargo test -p blockpool` fails intermittently since the eviction refactor landed:
`evict_respects_pins` and `release_after_fork_keeps_refcount` flake roughly one run in five, and a
production canary logged `PoolError::DoubleFree` under concurrent slot release. Find the root cause,
fix it, add a regression test, and show the passing test run. Start by investigating."""

_VERBS = ["alloc", "release", "pin", "unpin", "evict", "touch", "reserve", "compact", "rebalance",
          "snapshot", "restore", "validate", "split", "merge"]
_NOUNS = ["block", "page", "slot", "checkpoint", "segment", "entry", "range", "lease", "extent", "chunk"]
_FIELDS = [("capacity", "usize"), ("free_list", "VecDeque<u32>"), ("ref_counts", "Vec<u32>"),
           ("generation", "u64"), ("pinned", "Vec<bool>"), ("evictions", "u64"), ("hits", "u64"),
           ("misses", "u64"), ("budget_bytes", "u64"), ("high_water", "usize"),
           ("index", "HashMap<u64, u32>"), ("lru", "VecDeque<u32>")]


def synth_rust_module(path: str, n_fns: int, seed: int) -> list[str]:
    """Deterministic, plausible Rust source used as canned tool output."""
    rng = random.Random(f"{path}:{seed}")
    mod = path.rsplit("/", 1)[-1].removesuffix(".rs")
    ty = "".join(w.capitalize() for w in re.split(r"[^A-Za-z0-9]+", mod) if w) or "Pool"
    fields = rng.sample(_FIELDS, 7)
    out = [
        f"//! `{mod}`: slot-aware {rng.choice(_NOUNS)} pool with reference counting and LRU eviction.",
        "",
        "use std::collections::{HashMap, VecDeque};",
        "",
        "use crate::error::{PoolError, Result};",
        "use crate::ids::{BlockId, SlotId};",
        "",
        "#[derive(Debug, Default)]",
        f"pub struct {ty} {{",
        *[f"    {f}: {t}," for f, t in fields],
        "}",
        "",
        f"impl {ty} {{",
    ]
    for i in range(n_fns):
        verb, noun = rng.choice(_VERBS), rng.choice(_NOUNS)
        f_a, f_b = rng.choice(fields)[0], rng.choice(fields)[0]
        name = f"{verb}_{noun}" + (f"_{i}" if rng.random() < 0.3 else "")
        limit = rng.choice([4, 8, 16, 64, 256])
        out += [
            f"    /// {verb.capitalize()} a {noun}, updating `{f_a}` and `{f_b}` bookkeeping.",
            f"    pub fn {name}(&mut self, id: BlockId, slot: SlotId) -> Result<usize> {{",
            "        let idx = id.index();",
            "        if idx >= self.capacity {",
            "            return Err(PoolError::OutOfRange { id, capacity: self.capacity });",
            "        }",
        ]
        kind = rng.randrange(4)
        if kind == 0:
            out += [
                f'        let rc = self.ref_counts.get_mut(idx).ok_or(PoolError::Corrupt("{name}"))?;',
                "        if *rc == 0 {",
                "            return Err(PoolError::DoubleFree { id, slot });",
                "        }",
                "        *rc -= 1;",
                "        if *rc == 0 {",
                "            self.free_list.push_back(idx as u32);",
                "        }",
            ]
        elif kind == 1:
            out += [
                "        let mut scanned = 0usize;",
                "        while let Some(victim) = self.lru.pop_front() {",
                "            scanned += 1;",
                "            if self.pinned.get(victim as usize).copied().unwrap_or(false) {",
                "                self.lru.push_back(victim);",
                f"                if scanned > {limit} {{",
                "                    break;",
                "                }",
                "                continue;",
                "            }",
                "            self.evictions += 1;",
                "            self.free_list.push_back(victim);",
                "            break;",
                "        }",
            ]
        elif kind == 2:
            out += [
                "        match self.index.get(&(idx as u64)) {",
                "            Some(&owner) if owner == slot.raw() => self.hits += 1,",
                "            Some(_) => {",
                "                self.misses += 1;",
                f'                tracing::debug!(?id, ?slot, "{name}: owner mismatch");',
                "            }",
                "            None => {",
                "                self.index.insert(idx as u64, slot.raw());",
                "                self.misses += 1;",
                "            }",
                "        }",
            ]
        else:
            out += [
                "        let generation = self.generation.wrapping_add(1);",
                f"        for (pos, rc) in self.ref_counts.iter_mut().enumerate().take({limit}) {{",
                "            if *rc > 0 && pos % 2 == idx % 2 {",
                "                *rc = rc.saturating_add(1);",
                "            }",
                "        }",
                "        self.generation = generation;",
            ]
        out += ["        Ok(idx)", "    }", ""]
    out.append("}")
    return out


def synth_test_log(seed: int, small: bool = False) -> str:
    rng = random.Random(f"tests:{seed}")
    n_ok, n_frames = (14, 4) if small else (62, 14)
    lines = ["   Compiling blockpool v0.4.2 (/repo/crates/blockpool)",
             "    Finished `test` profile [unoptimized + debuginfo] target(s) in 7.81s",
             "     Running unittests src/lib.rs (target/debug/deps/blockpool-3f9c2a1d7e0b4c55)", "",
             f"running {n_ok + 2} tests"]
    failing = {"evict_respects_pins", "release_after_fork_keeps_refcount"}
    names = sorted({f"{rng.choice(_VERBS)}_{rng.choice(_NOUNS)}_{rng.choice(['ok', 'roundtrip', 'bounds', 'stress', 'parity'])}"
                    for _ in range(80)})[:n_ok] + sorted(failing)
    for n in names:
        lines.append(f"test tests::{n} ... {'FAILED' if n in failing else 'ok'}")
    lines += ["", "failures:", ""]
    for n in sorted(failing):
        lines += [f"---- tests::{n} stdout ----",
                  f"thread 'tests::{n}' panicked at crates/blockpool/src/pool.rs:{rng.randrange(200, 700)}:9:",
                  "assertion `left == right` failed: refcount drifted after concurrent release",
                  f"  left: {rng.randrange(0, 3)}", f" right: {rng.randrange(1, 4)}",
                  "stack backtrace:"]
        lines += [f"  {k:2d}: blockpool::pool::BlockPool::{rng.choice(_VERBS)}_{rng.choice(_NOUNS)}"
                  f"\n             at ./src/pool.rs:{rng.randrange(40, 900)}:{rng.randrange(5, 40)}" for k in range(n_frames)]
        lines.append("")
    lines += ["failures:", *[f"    tests::{n}" for n in sorted(failing)], "",
              f"test result: FAILED. {n_ok} passed; 2 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.41s",
              "error: test failed, to rerun pass `-p blockpool --lib`"]
    return "\n".join(lines)


def synth_tool_result(name: str, args: dict[str, Any], turn: int, small: bool = False) -> str:
    """Canned tool output: ~1.5-4k tokens per call by default, ~150-1k tokens with `small`."""
    if name == "read_file":
        path = str(args.get("path") or f"crates/blockpool/src/pool_{turn}.rs")
        n_fns = 3 if small else 12
        return "\n".join(f"{i + 1:5d} | {ln}" for i, ln in enumerate(synth_rust_module(path, n_fns, turn)))
    if name == "search_code":
        pattern = str(args.get("pattern") or "evict")
        rng = random.Random(f"search:{pattern}:{turn}")
        hits = []
        for k in range(18 if small else 110):
            mod = rng.choice(["pool", "lru", "evict", "slot_table", "checkpoint", "lease", "radix", "alloc"])
            path = f"crates/blockpool/src/{mod}.rs"
            code = rng.choice([ln for ln in synth_rust_module(path, 3, k) if ln.strip()])
            hits.append(f"{path}:{rng.randrange(10, 900)}: {code.strip()}")
        return f"{len(hits)} matches for /{pattern}/\n" + "\n".join(hits)
    if name == "list_dir":
        # Recursive listing with sizes, like `find -printf` output from a mid-size workspace.
        rng = random.Random(f"ls:{args.get('path')}:{turn}")
        lines = []
        for crate in ("blockpool",) if small else ("blockpool", "slot_table", "checkpoint", "server"):
            lines += [f"crates/{crate}/Cargo.toml  {rng.randrange(400, 1400)} B", f"crates/{crate}/README.md  {rng.randrange(800, 4000)} B"]
            for sub in ("src", "tests") if small else ("src", "src/internal", "tests", "benches"):
                ents = sorted({f"{rng.choice(_NOUNS)}_{rng.choice(_VERBS)}.rs" for _ in range(9)})
                lines += [f"crates/{crate}/{sub}/{e}  {rng.randrange(900, 42000)} B" for e in ents]
        return f"{len(lines)} entries under {args.get('path') or '.'}\n" + "\n".join(lines)
    if name in ("apply_patch", "write_file"):
        return "Patch applied: 1 file changed, 14 insertions(+), 6 deletions(-)\n\n$ cargo test -p blockpool\n" + synth_test_log(turn + 100, small)
    if name == "web_fetch":
        para = ("`VecDeque::pop_front` removes the first element and returns it, or `None` if the deque is "
                "empty. Iteration order is front to back. Capacity is retained after removal; call "
                "`shrink_to_fit` to release memory. Indexing is O(1); insertion at either end is amortized O(1).")
        return "\n\n".join(f"## Section {k}\n{para}" for k in range(3 if small else 18))
    return f"$ {args.get('command') or 'cargo test -p blockpool'}\n" + synth_test_log(turn, small)


def agent_followup(turn: int, small: bool = False) -> str:
    path = f"crates/blockpool/src/pool_{turn}.rs"
    n_fns = 3 if small else 10
    body = "\n".join(f"{i + 1:5d} | {ln}" for i, ln in enumerate(synth_rust_module(path, n_fns, 500 + turn)))
    return (f"Keep going. Here is `{path}`, which the eviction refactor also touched. Check whether it "
            f"shares the refcount bug, then continue with the fix.\n\n{body}")


def looks_degenerate(text: str) -> bool:
    words = text.split()
    if len(words) < 160:
        return False
    shingles = [" ".join(words[i : i + 8]) for i in range(len(words) - 7)]
    if len(set(shingles)) / len(shingles) < 0.35:
        return True
    tail = words[-120:]
    return any(all(tail[i] == tail[i - p] for i in range(p, len(tail))) for p in range(1, 21))


_STATUS_KEYS = {
    "drafted": ("spec", "drafted_tokens"),
    "accepted": ("spec", "accepted_tokens"),
    "rollbacks": ("spec", "rollbacks"),
    "solo_steps": ("spec", "solo_steps"),
    "batch_steps": ("spec", "batch_steps"),
    "gdn_d2h_bytes": ("backend", "gdn_d2h_bytes"),
    "kv_d2h_bytes": ("backend", "kv_d2h_bytes"),
    "decode_tokens": ("backend", "decode_tokens_total"),
    "l3_writes": ("cache", "l3_nvme", "writes"),
    "l3_dedup_block_hits": ("cache", "l3_nvme", "dedup_block_hits"),
    "l3_corrupt_quarantined": ("cache", "l3_nvme", "corrupt_quarantined"),
    "l3_async_flushes_dropped": ("cache", "l3_nvme", "async_flushes_dropped"),
    "l1_hits": ("cache", "l1_hits"),
    "l2_hits": ("cache", "l2_hits"),
    "l3_hits": ("cache", "l3_hits"),
    "misses": ("cache", "misses"),
    "restored_tokens": ("cache", "restored_tokens_total"),
    "prefill_sweeps": ("backend", "prefill_sweeps"),
    "prefill_tokens_total": ("backend", "prefill_tokens_total"),
    "prefill_busy_secs": ("prefill_busy_secs",),
    "gdn_h2d_bytes": ("backend", "gdn_h2d_bytes"),
    "l1_spills_to_l2": ("cache", "l1_spills_to_l2"),
    "interleaved_decode_steps": ("interleaved_decode_steps",),
    "interleaved_decode_tokens": ("interleaved_decode_tokens",),
    "interleaved_prefill_chunks": ("interleaved_prefill_chunks",),
    "interleaved_prefill_tokens": ("interleaved_prefill_tokens",),
    "interleaved_lane_secs": ("interleaved_lane_secs",),
    "gdn_l1_parked_hits": ("cache", "gdn_l1_parked_hits"),
    "gdn_l1_parked_invalidations": ("cache", "gdn_l1_parked_invalidations"),
    "gdn_l1_parked_message_boundaries": ("cache", "gdn_l1_parked_message_boundaries"),
    "gdn_l1_parked_hits_message_boundary": ("cache", "gdn_l1_parked_hits_message_boundary"),
    "checkpoint_parks": ("backend", "checkpoint_parks"),
    "checkpoint_park_d2d_bytes": ("backend", "checkpoint_park_d2d_bytes"),
    **{
        f"drain_{field}": ("spec", "telemetry", "prefill", "idle_drain", field)
        for field in (
            "slices", "residual_ms", "setup_ms", "earlier_wait_ms", "penultimate_wait_ms",
            "checkpoint_ms", "handoff_ms", "finish_ms", "checkpoint_total_ms", "deferred_checkpoints",
        )
    },
}


def derived_counter_metrics(d: dict[str, float], prefix: str) -> dict[str, float]:
    """Ratios over a status-counter delta: micro-chunk size, prefill rate while prefilling, GDN H2D
    volume, gap-filling coverage (decode tokens per interleaved micro-chunk, lane prefill rate),
    and how often a restore found its GDN state still parked in L1 (tip or message boundary)."""
    restores = d["l1_hits"] + d["l2_hits"] + d["l3_hits"] + d["gdn_l1_parked_hits"]
    return {
        f"{prefix}_prefill_tokens_per_micro_chunk": d["prefill_tokens_total"] / d["prefill_sweeps"]
        if d["prefill_sweeps"] else 0.0,
        f"{prefix}_prefill_new_tok_s_busy": d["prefill_tokens_total"] / d["prefill_busy_secs"]
        if d["prefill_busy_secs"] > 0 else 0.0,
        f"{prefix}_gdn_h2d_mib": d["gdn_h2d_bytes"] / 2**20,
        f"{prefix}_interleaved_chunk_share": d["interleaved_prefill_chunks"] / d["prefill_sweeps"]
        if d["prefill_sweeps"] else 0.0,
        f"{prefix}_l1_parked_hit_rate": d["gdn_l1_parked_hits"] / restores if restores else 0.0,
        f"{prefix}_interleaved_decode_tokens_per_chunk": d["interleaved_decode_tokens"]
        / d["interleaved_prefill_chunks"]
        if d["interleaved_prefill_chunks"] else 0.0,
        f"{prefix}_interleaved_lane_prefill_tok_s": d["interleaved_prefill_tokens"] / d["interleaved_lane_secs"]
        if d["interleaved_lane_secs"] > 0 else 0.0,
        f"{prefix}_park_d2d_mib": d["checkpoint_park_d2d_bytes"] / 2**20,
    }


def status_counters(base_url: str) -> dict[str, float]:
    st, _ = http_json(base_url, "/v1/status", None, timeout=10.0)
    out: dict[str, float] = {}
    for key, path in _STATUS_KEYS.items():
        node: Any = st
        for part in path:
            node = node.get(part) if isinstance(node, dict) else None
        out[key] = float(node or 0)
    return out


def counter_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {k: after[k] - before[k] for k in before}


def _pctl(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(len(s) * q))]


def has_decode_timing(turn: dict[str, Any]) -> bool:
    """A complete tool call can arrive as just its header and a single arguments event."""
    times = turn["chunk_times"]
    if (turn["completion_tokens"] <= 1 or turn["decode_ms"] <= 0
            or len(times) < 2 or times[-1] <= times[0]):
        return False
    # In a tool-only turn this event pair measures transport, even if the
    # model generated hundreds of tokens before the parser released the call.
    kinds = turn["chunk_kinds"]
    return any(k != "t" for k in kinds) or len(kinds) > 2 * turn["tool_calls"]


def run_agentic_session(
    base_url: str,
    model_id: str,
    min_turns: int = 6,
    max_turns: int = 24,
    target_prompt_tokens: int = 20000,
    max_tokens: int = 1024,
    small_tools: bool = False,
    system_tag: str = "",
    task_variant: int = 0,
    seed_base: int = 7100,
    label: str = "",
) -> list[dict[str, Any]]:
    """One multi-turn agentic session; returns per-turn records (raises on any quality failure).

    `system_tag` prefixes the system prompt so separate runs share no cached prefix; `task_variant`
    changes only the task, so concurrent sessions share the system prompt and tool block.
    """
    system = f"[{system_tag}] {AGENT_SYSTEM_PROMPT}" if system_tag else AGENT_SYSTEM_PROMPT
    task = AGENT_TASK if task_variant == 0 else (
        f"{AGENT_TASK}\n\n(Ticket #{4100 + task_variant}: the canary was shard {task_variant}; "
        f"also check `crates/slot_table` lease {task_variant * 7}.)"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": task},
    ]
    tag = f"[{label}] " if label else ""
    turns: list[dict[str, Any]] = []
    for turn in range(max_turns):
        out = http_stream_chat(
            base_url,
            {
                "model": model_id,
                "messages": messages,
                "tools": AGENT_TOOLS,
                "max_tokens": max_tokens,
                "seed": seed_base + turn,
                "enable_thinking": True,
                **AGENT_SAMPLING,
            },
            timeout=900.0,
        )
        usage = out["usage"]
        ptoks = int(usage.get("prompt_tokens", 0))
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        ctoks = int(usage.get("completion_tokens", 0))
        where = f"Path (f) {tag}turn {turn}"
        if not (out["content"].strip() or out["reasoning"].strip() or out["tool_calls"]):
            raise AssertionError(f"{where}: empty assistant output")
        for part in ("reasoning", "content"):
            if looks_degenerate(out[part]):
                raise AssertionError(f"{where}: degenerate looping {part}:\n{out[part][-800:]!r}")
        calls: list[tuple[str, str, dict[str, Any], str]] = []
        for c in out["tool_calls"]:
            fn = c.get("function") or {}
            name, raw = fn.get("name"), fn.get("arguments") or "{}"
            if name not in AGENT_TOOL_NAMES:
                raise AssertionError(f"{where}: unknown tool {name!r}")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError as e:
                raise AssertionError(f"{where}: invalid tool-call JSON {raw!r}: {e}") from e
            if not isinstance(args, dict):
                raise AssertionError(f"{where}: tool-call arguments are not an object: {raw!r}")
            raw_s = raw if isinstance(raw, str) else json.dumps(raw)
            calls.append((c.get("id") or f"call_{turn}_{len(calls)}", name, args, raw_s))
        if turn > 0 and cached == 0:
            raise AssertionError(f"{where}: multi-turn prefix was not reused (cached_tokens=0)")
        turns.append(
            {
                "prompt_tokens": ptoks,
                "cached_tokens": cached,
                "completion_tokens": ctoks,
                "ttft_ms": out["ttft_ms"],
                "decode_ms": out["decode_ms"],
                "chunk_gaps_ms": out["chunk_gaps_ms"],
                "t_start": out["t_start"],
                "t_first": out["t_first"],
                "chunk_times": out["chunk_times"],
                "chunk_kinds": out["chunk_kinds"],
                "chunk_texts": out["chunk_texts"],
                "tool_calls": len(calls),
            }
        )
        speed = "n/a"
        if has_decode_timing(turns[-1]):
            speed = f"{(ctoks - 1) * 1e3 / out['decode_ms']:.1f} tok/s"
        new_toks = max(ptoks - cached, 1)
        print(
            f"  {tag}turn {turn:2d}: prompt={ptoks:6d} cached={cached:6d} new={new_toks:5d} completion={ctoks:4d} "
            f"ttft={out['ttft_ms']:7.0f}ms ({new_toks / max(out['ttft_ms'], 1e-3) * 1e3:6.0f} new tok/s) "
            f"decode={speed} finish={out['finish_reason']} tools={[n for _, n, _, _ in calls]}",
            flush=True,
        )
        assistant: dict[str, Any] = {"role": "assistant", "content": out["content"]}
        if calls:
            assistant["tool_calls"] = [
                {"id": cid, "type": "function", "function": {"name": n, "arguments": raw_s}}
                for cid, n, _, raw_s in calls
            ]
        messages.append(assistant)
        if calls:
            messages += [
                {"role": "tool", "tool_call_id": cid, "content": synth_tool_result(n, a, turn, small_tools)}
                for cid, n, a, _ in calls
            ]
        else:
            messages.append({"role": "user", "content": agent_followup(turn, small_tools)})
        if turn + 1 >= min_turns and ptoks >= target_prompt_tokens:
            break

    final_prompt = turns[-1]["prompt_tokens"]
    if final_prompt < 16384:
        raise AssertionError(f"Path (f) {tag}cached context only reached {final_prompt} tokens (< 16k)")
    if not any(t["tool_calls"] for t in turns):
        raise AssertionError(f"Path (f) {tag}the model never produced a tool call")
    return turns


def summarize_agentic_turns(turns: list[dict[str, Any]], d: dict[str, float], prefix: str) -> dict[str, float]:
    tot_ctoks = sum(t["completion_tokens"] for t in turns)
    timed = [t for t in turns if has_decode_timing(t)]
    decode_s = sum(t["decode_ms"] for t in timed) / 1e3
    decode_tokens = sum(t["completion_tokens"] - 1 for t in timed)
    rates = {
        f"{prefix}_decode_tok_s": decode_tokens / decode_s,
        f"{prefix}_itl_ms_per_token": decode_s * 1e3 / decode_tokens,
    } if timed else {}
    gaps = [g for t in timed for g in t["chunk_gaps_ms"]]
    new_toks = sum(max(t["prompt_tokens"] - t["cached_tokens"], 0) for t in turns)
    ttft_s = sum(t["ttft_ms"] for t in turns) / 1e3
    return {
        f"{prefix}_turns": float(len(turns)),
        f"{prefix}_final_prompt_tokens": float(turns[-1]["prompt_tokens"]),
        f"{prefix}_completion_tokens": float(tot_ctoks),
        f"{prefix}_timed_turns": float(len(timed)),
        f"{prefix}_timed_decode_tokens": float(decode_tokens),
        **rates,
        f"{prefix}_chunk_gap_p50_ms": _pctl(gaps, 0.5),
        f"{prefix}_chunk_gap_p95_ms": _pctl(gaps, 0.95),
        f"{prefix}_ttft_ms_mean": statistics.fmean(t["ttft_ms"] for t in turns),
        f"{prefix}_ttft_s_total": ttft_s,
        f"{prefix}_decode_s_total": decode_s,
        f"{prefix}_prefill_new_tok_s": new_toks / max(ttft_s, 1e-9),
        f"{prefix}_acceptance": d["accepted"] / d["drafted"] if d["drafted"] else 0.0,
        **derived_counter_metrics(d, prefix),
        **{f"{prefix}_delta_{k}": v for k, v in d.items()},
    }


def run_agentic_workload_gate(
    base_url: str,
    model_id: str,
    min_turns: int = 6,
    max_turns: int = 24,
    target_prompt_tokens: int = 20000,
    max_tokens: int = 1024,
    small_tools: bool = False,
    system_tag: str = "",
    prefix: str = "agentic",
) -> dict[str, float]:
    kind = "small tool outputs" if small_tools else "large tool outputs"
    print(f"\n=== Path (f): multi-turn agentic workload (T=1.0, top_p=0.95, top_k=20, thinking + tools, {kind}"
          f"{', tag ' + system_tag if system_tag else ''}) ===", flush=True)
    before = status_counters(base_url)
    turns = run_agentic_session(
        base_url, model_id, min_turns, max_turns, target_prompt_tokens, max_tokens,
        small_tools=small_tools, system_tag=system_tag,
    )
    d = counter_delta(before, status_counters(base_url))
    if d["l3_corrupt_quarantined"] > 0:
        raise AssertionError(f"Path (f) L3 quarantined {d['l3_corrupt_quarantined']:.0f} corrupt entries")
    res = summarize_agentic_turns(turns, d, prefix)
    if d["drain_slices"] > 0:
        parts = ("setup", "earlier_wait", "penultimate_wait", "checkpoint", "handoff", "finish")
        total = sum(d[f"drain_{part}_ms"] for part in parts)
        if not math.isclose(total, d["drain_residual_ms"], rel_tol=1e-6, abs_tol=0.01):
            raise AssertionError("Idle prefill timing components do not reconcile")
        print(
            f"[idle prefill] {d['drain_slices']:.0f} slices, residual {total:.1f} ms (estimated): "
            + ", ".join(f"{part}={d[f'drain_{part}_ms']:.1f}" for part in parts)
            + f"; {d['drain_deferred_checkpoints']:.0f} deferred checkpoints",
            flush=True,
        )
    timed = int(res[prefix + "_timed_turns"])
    decode = (
        f"{res[prefix + '_decode_s_total']:.1f} s at {res[prefix + '_decode_tok_s']:.1f} tok/s, "
        f"ITL {res[prefix + '_itl_ms_per_token']:.1f} ms/tok"
    ) if timed else "n/a"
    print(
        f"[PASS] Path (f) {len(turns)} turns to {turns[-1]['prompt_tokens']} prompt tokens: "
        f"TTFT total {res[prefix + '_ttft_s_total']:.1f} s ({res[prefix + '_prefill_new_tok_s']:.0f} new tok/s), "
        f"decode ({timed}/{len(turns)} timed turns) {decode}, "
        f"acceptance {res[prefix + '_acceptance']:.3f} ({d['accepted']:.0f}/{d['drafted']:.0f}), "
        f"KV D2H {d['kv_d2h_bytes'] / 2**20:.0f} MiB, GDN D2H {d['gdn_d2h_bytes'] / 2**20:.0f} MiB, "
        f"L3 writes {d['l3_writes']:.0f}, corrupt 0; "
        f"{res[prefix + '_prefill_tokens_per_micro_chunk']:.0f} tok/micro-chunk, "
        f"{res[prefix + '_prefill_new_tok_s_busy']:.0f} prefill tok/s busy, "
        f"GDN H2D {res[prefix + '_gdn_h2d_mib']:.0f} MiB, "
        f"interleaved {d['interleaved_decode_steps']:.0f} decode turns / {d['interleaved_prefill_chunks']:.0f} chunks, "
        f"{res[prefix + '_interleaved_decode_tokens_per_chunk']:.1f} decode tok/chunk, "
        f"lane prefill {res[prefix + '_interleaved_lane_prefill_tok_s']:.0f} tok/s, "
        f"L1 parked hits {d['gdn_l1_parked_hits']:.0f} ({res[prefix + '_l1_parked_hit_rate']:.2f} of restores; "
        f"{d['gdn_l1_parked_hits_message_boundary']:.0f} boundary), "
        f"boundary parks {d['checkpoint_parks']:.0f} ({res[prefix + '_park_d2d_mib']:.0f} MiB D2D), "
        f"L1->L2 spills {d['l1_spills_to_l2']:.0f}",
        flush=True,
    )
    return res


def run_concurrent_agentic(
    base_url: str,
    model_id: str,
    sessions: int,
    small_tools: bool = False,
    target_prompt_tokens: int = 20000,
    system_tag: str = "",
) -> dict[str, float]:
    """`sessions` agents at once on the GPU sampler (no logprobs), sharing the system prompt and tools.

    Reports each turn's TTFT, the other agents' streaming gaps while some agent is prefilling versus
    otherwise (p50/p99), and total completion tok/s over the wall time.
    """
    kind = "small" if small_tools else "large"
    print(f"\n=== Path (f) x{sessions}: concurrent agentic sessions ({kind} tool outputs) ===", flush=True)
    before = status_counters(base_url)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=sessions) as ex:
        futs = [
            ex.submit(
                run_agentic_session, base_url, model_id, 6, 40, target_prompt_tokens, 1024,
                small_tools, system_tag, i + 1, 7100 + 97 * i, f"s{i}",
            )
            for i in range(sessions)
        ]
        all_turns = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    d = counter_delta(before, status_counters(base_url))
    if d["l3_corrupt_quarantined"] > 0:
        raise AssertionError(f"concurrent agentic: L3 quarantined {d['l3_corrupt_quarantined']:.0f} corrupt entries")

    # Prefill windows: from request start to first streamed token of every turn of every session.
    windows = [(i, t["t_start"], t["t_first"]) for i, ts in enumerate(all_turns) for t in ts]
    during: list[float] = []
    outside: list[float] = []
    # Gaps that end in tool-call data are reported separately from token-stream gaps: before M15 the
    # server emitted a tool call only once complete, so such a gap spanned the whole call's generation.
    during_tok: list[float] = []
    during_tool: list[float] = []
    # (gap ms, session, kind, previous chunk text, chunk text, gap start relative to the other
    # agent's prefill window start in ms) for the longest gaps.
    during_detail: list[tuple[float, int, str, str, str, float]] = []
    for i, ts in enumerate(all_turns):
        for t in ts:
            ct = t["chunk_times"]
            kinds = t.get("chunk_kinds") or ["c"] * len(ct)
            texts = t.get("chunk_texts") or [""] * len(ct)
            for k, (a, b, kb) in enumerate(zip(ct, ct[1:], kinds[1:])):
                hits = [ws for j, ws, we in windows if j != i and a < we and b > ws]
                (during if hits else outside).append((b - a) * 1e3)
                if hits:
                    (during_tool if kb == "t" else during_tok).append((b - a) * 1e3)
                    during_detail.append(((b - a) * 1e3, i, kb, texts[k], texts[k + 1], (a - hits[0]) * 1e3))
    flat = [t for ts in all_turns for t in ts]
    tot_ctoks = sum(t["completion_tokens"] for t in flat)
    res = {
        "conc_sessions": float(sessions),
        "conc_wall_s": wall_s,
        "conc_total_completion_tok_s": tot_ctoks / max(wall_s, 1e-9),
        "conc_ttft_ms_mean": statistics.fmean(t["ttft_ms"] for t in flat),
        "conc_ttft_ms_p90": _pctl([t["ttft_ms"] for t in flat], 0.9),
        "conc_gap_during_prefill_p50_ms": _pctl(during, 0.5),
        "conc_gap_during_prefill_p99_ms": _pctl(during, 0.99),
        "conc_gap_during_prefill_n": float(len(during)),
        "conc_gap_during_prefill_tokens_p99_ms": _pctl(during_tok, 0.99),
        "conc_gap_during_prefill_tokens_max_ms": max(during_tok, default=0.0),
        "conc_gap_during_prefill_toolcall_n": float(len(during_tool)),
        "conc_gap_during_prefill_toolcall_max_ms": max(during_tool, default=0.0),
        "conc_gap_otherwise_p50_ms": _pctl(outside, 0.5),
        "conc_gap_otherwise_p99_ms": _pctl(outside, 0.99),
        "conc_acceptance": d["accepted"] / d["drafted"] if d["drafted"] else 0.0,
        **derived_counter_metrics(d, "conc"),
        **{f"conc_delta_{k}": v for k, v in d.items()},
    }
    print(
        f"[PASS] {sessions} concurrent sessions, {len(flat)} turns, {tot_ctoks} completion tokens in {wall_s:.1f} s "
        f"({res['conc_total_completion_tok_s']:.1f} tok/s total); TTFT mean {res['conc_ttft_ms_mean']:.0f} ms "
        f"p90 {res['conc_ttft_ms_p90']:.0f} ms; stream gaps while another agent prefills "
        f"p50 {res['conc_gap_during_prefill_p50_ms']:.0f} / p99 {res['conc_gap_during_prefill_p99_ms']:.0f} ms "
        f"(n={len(during)}; token-stream gaps p99 {res['conc_gap_during_prefill_tokens_p99_ms']:.0f} / "
        f"max {res['conc_gap_during_prefill_tokens_max_ms']:.0f} ms, {len(during_tool)} gaps ending in tool-call data "
        f"max {res['conc_gap_during_prefill_toolcall_max_ms']:.0f} ms; top gaps "
        f"{[round(x) for x in sorted(during, reverse=True)[:6]]}), otherwise p50 {res['conc_gap_otherwise_p50_ms']:.0f} / "
        f"p99 {res['conc_gap_otherwise_p99_ms']:.0f} ms; acceptance {res['conc_acceptance']:.3f}; "
        f"interleaved {d['interleaved_decode_steps']:.0f} decode turns / {d['interleaved_prefill_chunks']:.0f} chunks, "
        f"{res['conc_interleaved_decode_tokens_per_chunk']:.1f} decode tok/chunk, "
        f"lane prefill {res['conc_interleaved_lane_prefill_tok_s']:.0f} tok/s, "
        f"L1 parked hit rate {res['conc_l1_parked_hit_rate']:.2f} "
        f"({d['gdn_l1_parked_hits']:.0f} hits, {d['gdn_l1_parked_hits_message_boundary']:.0f} boundary), "
        f"boundary parks {d['checkpoint_parks']:.0f}, GDN H2D {res['conc_gdn_h2d_mib']:.0f} MiB",
        flush=True,
    )
    for g, i, kb, prev, cur, rel in sorted(during_detail, reverse=True)[:4]:
        print(f"  gap {g:.0f} ms (agent {i}, ends in {kb}, starts {rel:+.0f} ms into the other agent's TTFT): "
              f"{prev!r} -> {cur!r}", flush=True)
    return res


def run_prefill_sweep(
    base_url: str,
    model_id: str,
    tuning_file: Path,
    policies: list[str],
    word_counts: tuple[int, ...] = (500, 1000, 1500, 2300, 3800),
    reps: int = 2,
) -> dict[str, float]:
    """Cold single-message prefill TTFT per chunk policy, switched at runtime through the server's
    `VEGART_TUNING_FILE` (the server must have been started with it pointing at `tuning_file`).

    Each policy is `key=value` pairs separated by commas, e.g. `pipe_mb=512,pipe_tail=128`; an
    empty string is the production policy.
    """
    print(f"\n=== Prefill chunk-policy sweep via {tuning_file} ===", flush=True)
    results: dict[str, float] = {}
    run_id = f"{time.time_ns() % 10**9:09d}"
    try:
        for pi, pol in enumerate(policies):
            tuning_file.write_text("\n".join(p.strip() for p in pol.split(",") if p.strip()) + "\n")
            for words in word_counts:
                ttfts: list[float] = []
                ptoks = 0
                for rep in range(reps):
                    tag = f"SWEEP_{run_id}_{pi}_{words}_{rep}"
                    prompt = f"{tag}\n" + build_long_prompt(words, tag)
                    out = http_stream_chat(
                        base_url,
                        {
                            "model": model_id,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.0,
                            "max_tokens": 1,
                            "enable_thinking": False,
                        },
                    )
                    cached = int((out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                    if cached:
                        raise AssertionError(f"prefill sweep prompt {tag} hit the cache ({cached} tokens)")
                    ptoks = int(out["usage"].get("prompt_tokens", 0))
                    ttfts.append(out["ttft_ms"])
                best = min(ttfts)
                key = f"sweep[{pol or 'production'}][{ptoks}]"
                results[key + "_ttft_ms"] = best
                results[key + "_tok_s"] = ptoks / (best / 1e3)
                print(
                    f"  {pol or 'production':32s} prompt={ptoks:5d} ttft min={best:7.0f} ms "
                    f"(all {', '.join(f'{x:.0f}' for x in ttfts)}) -> {ptoks / (best / 1e3):6.0f} tok/s",
                    flush=True,
                )
    finally:
        tuning_file.write_text("")
    return results


# ---------------------------------------------------------------------------------------------
# T>0 sampling exactness probe: GPU sampler + speculative verification vs the CPU reference.
# ---------------------------------------------------------------------------------------------

PROBE_PROMPT = ("Write exactly 48 random decimal digits separated by single spaces. "
                "Output only the digits, nothing else.")


def chi2_sf(x: float, k: int) -> float:
    """Survival function of the chi-square distribution (regularized upper incomplete gamma)."""
    a, z = k / 2.0, x / 2.0
    if z <= 0.0:
        return 1.0
    log_pref = -z + a * math.log(z) - math.lgamma(a)
    if z < a + 1.0:
        term = total = 1.0 / a
        n = 1
        while abs(term) > 1e-15 * abs(total) and n < 100000:
            term *= z / (a + n)
            total += term
            n += 1
        return max(0.0, 1.0 - total * math.exp(log_pref))
    tiny = 1e-300
    b = z + 1.0 - a
    c, dd = 1.0 / tiny, 1.0 / b
    h = dd
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2.0
        dd = an * dd + b
        dd = tiny if abs(dd) < tiny else dd
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        dd = 1.0 / dd
        delta = dd * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h * math.exp(log_pref)


def two_sample_chi2(a: list[int], b: list[int]) -> tuple[float, int, float]:
    na, nb = sum(a), sum(b)
    stat, bins = 0.0, 0
    for ca, cb in zip(a, b):
        tot = ca + cb
        if tot == 0:
            continue
        bins += 1
        ea, eb = tot * na / (na + nb), tot * nb / (na + nb)
        stat += (ca - ea) ** 2 / ea + (cb - eb) ** 2 / eb
    df = max(bins - 1, 1)
    return stat, df, chi2_sf(stat, df)


def _probe_run(base_url: str, model_id: str, n: int, conc: int, mode: str) -> list[dict[str, Any]]:
    """`mode`: "ref" (`top_logprobs = 1`) and "lp" (`logprobs` only) both run the exact FP64 CPU
    sampler with greedy drafts, so they commit the same position-keyed target samples bitwise; "gpu"
    sends no logprobs, which makes the request GPU-sample eligible: stochastic DFlash2 drafts and
    Leviathan verification against the stored q, equal to the reference only in distribution."""
    def one(i: int) -> dict[str, Any]:
        req: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": PROBE_PROMPT}],
            "max_tokens": 110,
            "seed": 9000 + i,
            "enable_thinking": False,
            **AGENT_SAMPLING,
        }
        if mode != "gpu":
            req["logprobs"] = True
        if mode == "ref":
            req["top_logprobs"] = 1
        r, _ = http_json(base_url, "/v1/chat/completions", req, timeout=300.0)
        ch = r["choices"][0]
        lps = [t["logprob"] for t in (ch.get("logprobs") or {}).get("content", [])]
        return {
            "digits": [int(x) for x in re.findall(r"\d", ch["message"].get("content") or "")],
            "mean_lp": statistics.fmean(lps) if lps else 0.0,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        return list(ex.map(one, range(n)))


def _probe_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hist = [0] * 10
    repeats = pairs = 0
    per_stream: list[tuple[int, int]] = []
    for r in rows:
        ds = r["digits"]
        for x in ds:
            hist[x] += 1
        m = max(len(ds) - 1, 0)
        k = sum(1 for u, v in zip(ds, ds[1:]) if u == v)
        pairs += m
        repeats += k
        per_stream.append((k, m))
    # Adjacent repeats cluster within a stream (e.g. a sample that recites digits of pi), so the
    # repeat rate's variance is the cluster-robust ratio-estimator variance over streams.
    rate = repeats / max(pairs, 1)
    n = len(per_stream)
    rep_var = (n / max(n - 1, 1)) * sum((k - rate * m) ** 2 for k, m in per_stream) / max(pairs, 1) ** 2
    lps = [r["mean_lp"] for r in rows]
    return {"hist": hist, "repeats": repeats, "pairs": pairs, "rep_var": rep_var,
            "streams_with_repeat": sum(1 for k, _ in per_stream if k), "lp_mean": statistics.fmean(lps),
            "lp_var": statistics.variance(lps) if len(lps) > 1 else 0.0, "n": len(rows)}


def run_sampling_exactness_probe(base_url: str, model_id: str, n: int = 48) -> dict[str, float]:
    """`T>0` probe against the exact FP64 CPU sampler (`top_logprobs = 1`, independent of q).

    "lp_*" arms (`logprobs` only) take the same CPU sampler path, so their digits must match the
    reference bitwise (`chi2 = 0`). "gpu_*" arms send no logprobs: the GPU sampler verifies stochastic
    DFlash2 drafts with Leviathan against the stored q, so the committed tokens follow the target
    distribution but differ sample by sample; they are tested in distribution (digit histogram and
    repeat rate; no logprobs on this path).
    """
    print("\n=== T>0 sampling exactness probe (CPU logprobs path bitwise; GPU Leviathan path in distribution) ===",
          flush=True)
    before = status_counters(base_url)
    ref = _probe_summary(_probe_run(base_url, model_id, n, 1, "ref"))
    d_ref = counter_delta(before, status_counters(base_url))
    results: dict[str, float] = {
        "probe_ref_acceptance": d_ref["accepted"] / d_ref["drafted"] if d_ref["drafted"] else 0.0,
    }
    for label, conc, mode in (("lp_solo", 1, "lp"), ("lp_conc4", 4, "lp"),
                              ("gpu_solo", 1, "gpu"), ("gpu_conc4", 4, "gpu")):
        c0 = status_counters(base_url)
        cur = _probe_summary(_probe_run(base_url, model_id, n, conc, mode))
        d = counter_delta(c0, status_counters(base_url))
        acc = d["accepted"] / d["drafted"] if d["drafted"] else 0.0
        stat, df, p_hist = two_sample_chi2(cur["hist"], ref["hist"])
        p1, p2 = cur["repeats"] / max(cur["pairs"], 1), ref["repeats"] / max(ref["pairs"], 1)
        # Floor: one repeat's worth of binomial variance per arm, so two near-zero rates stay comparable.
        floor = 1.0 / max(cur["pairs"], 1) ** 2 + 1.0 / max(ref["pairs"], 1) ** 2
        z_rep = (p1 - p2) / math.sqrt(max(cur["rep_var"] + ref["rep_var"], floor))
        lp_txt = ""
        if mode == "lp":
            z_lp = (cur["lp_mean"] - ref["lp_mean"]) / math.sqrt(
                max(cur["lp_var"] / cur["n"] + ref["lp_var"] / ref["n"], 1e-12)
            )
            lp_txt = f"mean logprob {cur['lp_mean']:.4f} vs {ref['lp_mean']:.4f} (z={z_lp:+.2f}); "
            results[f"probe_{label}_logprob_z"] = z_lp
        print(
            f"  {label:9s}: digits={sum(cur['hist'])} hist={cur['hist']} vs ref={ref['hist']} "
            f"chi2={stat:.1f}/df{df} p={p_hist:.3g}; {lp_txt}repeat rate {p1:.4f} vs {p2:.4f} "
            f"({cur['streams_with_repeat']} vs {ref['streams_with_repeat']} streams, cluster z={z_rep:+.2f}); "
            f"acceptance {acc:.3f} ({d['accepted']:.0f}/{d['drafted']:.0f})",
            flush=True,
        )
        if mode == "lp" and cur["hist"] != ref["hist"]:
            raise AssertionError(f"T>0 sampling probe ({label}): CPU sampler path is not bitwise reproducible")
        if p_hist < 1e-3 or abs(z_rep) > 4.0 or (mode == "lp" and abs(results[f"probe_{label}_logprob_z"]) > 4.0):
            raise AssertionError(f"T>0 sampling probe ({label}) diverged from the CPU reference sampler")
        results[f"probe_{label}_chi2_p"] = p_hist
        results[f"probe_{label}_repeat_z"] = z_rep
        results[f"probe_{label}_acceptance"] = acc
    print(
        f"[PASS] T>0 probe: CPU logprobs path bitwise == reference, GPU Leviathan path matches in distribution "
        f"(acceptance GPU {results['probe_gpu_solo_acceptance']:.3f} / {results['probe_gpu_conc4_acceptance']:.3f} "
        f"vs CPU-path greedy drafts {results['probe_ref_acceptance']:.3f})",
        flush=True,
    )
    return results


def run_l3_restore_probe(base_url: str, model_id: str, state_file: Path) -> None:
    """Cross-restart L3 NVMe restore parity: record cold output, restart, compare the restored run."""
    req = {
        "model": model_id,
        "messages": [{"role": "user", "content": build_long_prompt(2600, "PARITY_L3_RESTORE")}],
        "temperature": 0.0,
        "max_tokens": 32,
        "logprobs": True,
    }
    before = status_counters(base_url)
    r, ms = http_json(base_url, "/v1/chat/completions", req)
    ch = r["choices"][0]
    content = ch["message"].get("content", "")
    lps = [t["logprob"] for t in (ch.get("logprobs") or {}).get("content", [])]
    cached = int((r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    if not state_file.exists():
        state_file.write_text(json.dumps({"content": content, "logprobs": lps}))
        print(f"[L3] recorded cold output ({ms:.0f} ms) to {state_file}; restart the server and rerun", flush=True)
        return
    rec = json.loads(state_file.read_text())
    d = counter_delta(before, status_counters(base_url))
    if d["l3_hits"] < 1 or cached == 0:
        raise AssertionError(f"L3 restore probe: expected an L3 hit after restart (l3_hits+={d['l3_hits']:.0f}, cached={cached})")
    if content != rec["content"]:
        raise AssertionError(f"L3 restore mismatch:\n  cold={rec['content']!r}\n  l3  ={content!r}")
    diff = max((abs(a - b) for a, b in zip(lps, rec["logprobs"])), default=0.0)
    if diff > 1e-2:
        raise AssertionError(f"L3 restore max logprob diff {diff:.3e} > 1e-2")
    print(f"[PASS] L3 restore after restart: cached={cached} tok, {ms:.0f} ms, exact text, max_lp_diff={diff:.2e}",
          flush=True)


def run_benchmarks(base_url: str, model_id: str) -> dict[str, float]:
    print("\n=== Running Throughput & Latency Benchmark Suite ===", flush=True)
    results: dict[str, float] = {}

    # 1. solo_prose_256
    prose_out = http_stream_chat(
        base_url,
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "Write a detailed essay on the history of oceanic navigation and cartography.",
                }
            ],
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    ctoks = prose_out["usage"].get("completion_tokens", 256)
    results["solo_prose_256_tok_s"] = ctoks / (prose_out["total_ms"] / 1e3)
    prose_pure = max(ctoks - 1, 1) / (prose_out["decode_ms"] / 1e3)
    print(
        f"  solo_prose_256 : {results['solo_prose_256_tok_s']:.1f} tok/s e2e "
        f"({prose_pure:.1f} pure, ttft={prose_out['ttft_ms']:.1f}ms, ctoks={ctoks})",
        flush=True,
    )

    # 2. solo_code_256
    code_prompt = (
        "Implement a complete Rust LRU cache with O(1) get and put using a Vec arena and HashMap, "
        "including unit tests. Output code only."
    )
    code_out = http_stream_chat(
        base_url,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": code_prompt}],
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    ctoks = code_out["usage"].get("completion_tokens", 256)
    results["solo_code_256_tok_s"] = ctoks / (code_out["total_ms"] / 1e3)
    code_pure = max(ctoks - 1, 1) / (code_out["decode_ms"] / 1e3)
    print(
        f"  solo_code_256  : {results['solo_code_256_tok_s']:.1f} tok/s e2e "
        f"({code_pure:.1f} pure, ttft={code_out['ttft_ms']:.1f}ms, ctoks={ctoks})",
        flush=True,
    )

    # 3 & 4. conc4_code_256 and conc8_code_256 (distinct prompts to avoid trivial prefix collapse)
    for conc, key in [(4, "conc4_code_256_tok_s"), (8, "conc8_code_256_tok_s")]:
        prompts = [
            f"Implement a Rust data structure #{i} (ring buffer variant {i}) with push/pop/len and unit tests."
            for i in range(conc)
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [
                ex.submit(
                    http_stream_chat,
                    base_url,
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": p}],
                        "temperature": 0.0,
                        "max_tokens": 256,
                    },
                )
                for p in prompts
            ]
            outs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        tot_toks = sum(o["usage"].get("completion_tokens", 256) for o in outs)
        results[key] = tot_toks / wall_s
        print(
            f"  {key:20s}: {results[key]:.1f} overall tok/s e2e "
            f"({results[key] / conc:.1f}/stream, wall={wall_s:.2f}s, toks={tot_toks})",
            flush=True,
        )

    # 5. short_50_ttft
    short50 = http_stream_chat(
        base_url,
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "Explain in one sentence why memory bandwidth limits autoregressive LLM decoding.",
                }
            ],
            "temperature": 0.0,
            "max_tokens": 8,
        },
    )
    results["short_50_ttft_ms"] = short50["ttft_ms"]
    print(f"  short_50_ttft  : {short50['ttft_ms']:.1f} ms", flush=True)

    # 6. short_300_500 prefill
    med_prompt = build_long_prompt(320, "BENCH_MED_400")
    med_out = http_stream_chat(
        base_url,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": med_prompt}],
            "temperature": 0.0,
            "max_tokens": 4,
        },
    )
    med_ptoks = med_out["usage"].get("prompt_tokens", 400)
    results["short_300_500_prefill_tok_s"] = med_ptoks / (med_out["ttft_ms"] / 1e3)
    print(
        f"  short_300_500  : {results['short_300_500_prefill_tok_s']:.1f} tok/s "
        f"({med_ptoks} tok in {med_out['ttft_ms']:.1f}ms)",
        flush=True,
    )

    # 7 & 8. cold_3800 prefill and cached_3800_restore
    long3800 = build_long_prompt(2950, "BENCH_COLD_3800")
    cold_out = http_stream_chat(
        base_url,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": long3800}],
            "temperature": 0.0,
            "max_tokens": 4,
        },
    )
    ptoks_3800 = cold_out["usage"].get("prompt_tokens", 3800)
    results["cold_3800_prefill_tok_s"] = ptoks_3800 / (cold_out["ttft_ms"] / 1e3)
    print(
        f"  cold_3800      : {results['cold_3800_prefill_tok_s']:.1f} tok/s "
        f"({ptoks_3800} tok in {cold_out['ttft_ms']:.1f}ms)",
        flush=True,
    )

    cached_out = http_stream_chat(
        base_url,
        {
            "model": model_id,
            "messages": [
                {"role": "user", "content": long3800},
                {"role": "assistant", "content": cold_out["text"] or "Acknowledged."},
                {"role": "user", "content": "Confirm with one word."},
            ],
            "temperature": 0.0,
            "max_tokens": 4,
        },
    )
    results["cached_3800_restore_ms"] = cached_out["ttft_ms"]
    print(f"  cached_3800    : {cached_out['ttft_ms']:.1f} ms TTFT", flush=True)

    return results


def print_summary_table(results: dict[str, float]) -> None:
    print("\n| Metric | Measured | Target | Status |")
    print("|---|---:|---:|---|")
    for k, (op, target, unit) in BENCHMARK_TARGETS.items():
        val = results.get(k, float("nan"))
        ok = (val >= target) if op == ">=" else (val <= target)
        status = "PASS" if ok else "GAP"
        print(f"| `{k}` | {val:.1f} {unit} | {op} {target:.1f} | **{status}** |")


def main() -> int:
    ap = argparse.ArgumentParser(description="VegaRT GPU verification & benchmark runner")
    ap.add_argument("--repo", type=Path, default=Path.cwd(), help="Path to VegaRT repository root")
    ap.add_argument("--config", type=Path, default=None, help="Path to vegart.toml configuration file")
    ap.add_argument(
        "--external-url",
        default=None,
        help="Test an already running server (e.g. http://127.0.0.1:18089) instead of launching one",
    )
    ap.add_argument("--gguf", type=Path, default=None, help="Path to model shard-1 GGUF (unless --config)")
    ap.add_argument("--ple", type=Path, default=None, help="Optional path to PLE shard-2 GGUF")
    ap.add_argument("--dflash2", type=Path, default=None, help="Optional path to DF2P drafter pack")
    ap.add_argument("--draft-vocab", type=Path, default=None, help="Optional path to draft_vocab.bin")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional path to tokenizer.json")
    ap.add_argument("--chat-template", type=Path, default=None, help="Optional path to chat_template.jinja")
    ap.add_argument("--max-slots", type=int, default=8, help="Max concurrent active slots")
    ap.add_argument("--layer-split", type=int, default=None, help="Optional PP=2 layer split (e.g. 24 or 25)")
    ap.add_argument("--model-id", default=None, help="Served OpenAI model id (default: first of /v1/models)")
    ap.add_argument("--port", type=int, default=18089, help="Isolated localhost staging port")
    ap.add_argument("--ple-io", choices=["ram", "mmap"], default="ram")
    ap.add_argument("--solo-pw2", action="store_true", help="Enable experimental SoloPw2 A/B overlap")
    ap.add_argument("--build", action="store_true", help="Run CMake + zero-spill + ctest + Cargo build")
    ap.add_argument("--tune-rocblas", action="store_true", help="Run tune_rocblas_gfx906 before server")
    ap.add_argument("--skip-parity", action="store_true", help="Skip 5-path parity gate (NOT recommended)")
    ap.add_argument("--skip-bench", action="store_true", help="Skip benchmark suite")
    ap.add_argument("--agentic", action="store_true", help="Run path (f) multi-turn agentic workload")
    ap.add_argument("--sampling-probe", action="store_true", help="Run the T>0 sampling exactness probe")
    ap.add_argument("--agentic-small", action="store_true", help="Run path (f) with small (300-2k token) tool outputs")
    ap.add_argument(
        "--agentic-tag", default="",
        help="Prefix the agentic system prompts (also Conc×N) so runs share no cache; reuse a tag to replay a run",
    )
    ap.add_argument(
        "--agentic-concurrency",
        default="",
        help="Comma-separated session counts for concurrent agentic runs on the GPU sampler, e.g. 2,4",
    )
    ap.add_argument(
        "--tuning-file",
        type=Path,
        default=None,
        help="Path the server reads as VEGART_TUNING_FILE (runtime chunk-policy switch for sweeps)",
    )
    ap.add_argument(
        "--prefill-sweep",
        default=None,
        help="Semicolon-separated chunk policies for a cold-prefill sweep, e.g. ';pipe_mb=256;pipe_mb=512,pipe_tail=128'",
    )
    ap.add_argument(
        "--agentic-policies",
        default=None,
        help="Semicolon-separated chunk policies; runs path (f) once per policy (needs --tuning-file)",
    )
    ap.add_argument(
        "--l3-restore-state",
        type=Path,
        default=None,
        help="Cross-restart L3 restore probe state file (first run records, run after restart compares)",
    )
    ap.add_argument("--baseline-record", type=Path, default=None,
                    help="Run the cross-binary greedy probes and save them (run on the known-good binary)")
    ap.add_argument("--baseline-compare", type=Path, default=None,
                    help="Run the cross-binary greedy probes and compare with a --baseline-record file")
    ap.add_argument("--results-json", type=Path, default=None, help="Write collected metrics as JSON")
    args = ap.parse_args()
    if not (args.external_url or args.config or args.gguf):
        ap.error("one of --gguf, --config or --external-url is required")

    repo: Path = args.repo.resolve()
    kbuild = repo / "kernels" / "build"

    if args.build:
        print("=== Step 1: HIP Kernel Build, Zero-Spill Audit & ctest ===", flush=True)
        run_cmd(["cmake", "-S", "kernels", "-B", str(kbuild), "-DCMAKE_BUILD_TYPE=Release"], cwd=repo)
        run_cmd(["cmake", "--build", str(kbuild), "-j"], cwd=repo)
        run_cmd(
            [
                sys.executable,
                "kernels/scripts/audit_zero_spill.py",
                str(kbuild / "libvegart_kernels.a"),
            ],
            cwd=repo,
        )
        run_cmd(["ctest", "--test-dir", str(kbuild), "--output-on-failure"], cwd=repo)

        if args.tune_rocblas:
            print("=== Step 2: gfx906 Tensile rocBLAS Autotune ===", flush=True)
            out_path = repo / "data" / "gfx906-rocblas-tuned.txt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            run_cmd(
                [str(kbuild / "tune_rocblas_gfx906"), "--out", str(out_path)],
                cwd=repo,
            )

        print("=== Step 3: Rust Release Build (--features hip) ===", flush=True)
        run_cmd(["cargo", "build", "--release", "--features", "hip", "--bin", "vegart"], cwd=repo)

    base_url = args.external_url.rstrip("/") if args.external_url else f"http://127.0.0.1:{args.port}"
    proc: subprocess.Popen[bytes] | None = None
    if not args.external_url:
        vegart_bin = repo / "target" / "release" / "vegart"
        if not vegart_bin.exists():
            raise FileNotFoundError(f"vegart binary not found at {vegart_bin} (pass --build)")
        cmd = [str(vegart_bin), "serve", "--bind", f"127.0.0.1:{args.port}"]
        if args.config:
            cmd += ["--config", str(args.config)]
        else:
            cmd += ["--ple-io", args.ple_io, "--max-slots", str(args.max_slots)]
        optional = [
            ("--gguf", args.gguf),
            ("--model-id", args.model_id),
            ("--ple", args.ple),
            ("--dflash2-pack", args.dflash2),
            ("--draft-vocab", args.draft_vocab),
            ("--tokenizer", args.tokenizer),
            ("--chat-template", args.chat_template),
            ("--layer-split", args.layer_split),
        ]
        cmd += [x for flag, val in optional if val is not None for x in (flag, str(val))]
        if args.solo_pw2:
            cmd += ["--solo-pw2"]
        env = os.environ.copy()
        tuned_file = repo / "data" / "gfx906-rocblas-tuned.txt"
        if tuned_file.exists() and "VEGART_ROCBLAS_TUNED_FILE" not in env:
            env["VEGART_ROCBLAS_TUNED_FILE"] = str(tuned_file)
        print(f"\n=== Launching isolated staging server on {base_url} ===", flush=True)
        proc = subprocess.Popen(cmd, cwd=str(repo), env=env)
    results: dict[str, float] = {}
    try:
        wait_server_ready(base_url, proc)
        model_id = args.model_id
        if model_id is None:
            models, _ = http_json(base_url, "/v1/models", None, timeout=10.0)
            model_id = models["data"][0]["id"]
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used")):
            tot_p = card.with_name("mem_info_vram_total")
            try:
                used_mib = int(card.read_text().strip()) / (1024 * 1024)
                tot_mib = int(tot_p.read_text().strip()) / (1024 * 1024)
                print(
                    f"[vram] {card.parent.parent.name}: {used_mib:.0f} / {tot_mib:.0f} MiB "
                    f"(free {tot_mib - used_mib:.0f} MiB)",
                    flush=True,
                )
            except OSError:
                pass
        # Baseline probes first, so both binaries see them on a cold cache.
        if args.baseline_record:
            args.baseline_record.write_text(json.dumps(run_baseline_probes(base_url, model_id)))
        if args.baseline_compare:
            base = json.loads(args.baseline_compare.read_text())
            results.update(compare_baseline_probes(base, run_baseline_probes(base_url, model_id)))
        if not args.skip_parity:
            run_five_path_parity_gate(base_url, model_id)
        if args.sampling_probe:
            results.update(run_sampling_exactness_probe(base_url, model_id))
        if args.prefill_sweep is not None:
            if args.tuning_file is None:
                raise SystemExit("--prefill-sweep needs --tuning-file")
            results.update(
                run_prefill_sweep(base_url, model_id, args.tuning_file, args.prefill_sweep.split(";"))
            )
        if args.agentic:
            results.update(run_agentic_workload_gate(base_url, model_id, system_tag=args.agentic_tag))
        if args.agentic_small:
            tag = f"{args.agentic_tag}small" if args.agentic_tag else ""
            results.update(
                run_agentic_workload_gate(
                    base_url, model_id, max_turns=40, small_tools=True, system_tag=tag, prefix="agentic_small"
                )
            )
        if args.agentic_policies is not None:
            if args.tuning_file is None:
                raise SystemExit("--agentic-policies needs --tuning-file")
            try:
                for pi, pol in enumerate(args.agentic_policies.split(";")):
                    args.tuning_file.write_text("\n".join(p.strip() for p in pol.split(",") if p.strip()) + "\n")
                    name = pol or "production"
                    res = run_agentic_workload_gate(
                        base_url, model_id, system_tag=f"POLICY{pi}_{time.time_ns() % 10**6}",
                        prefix=f"agentic[{name}]",
                    )
                    results.update(res)
            finally:
                args.tuning_file.write_text("")
        for n in [int(x) for x in args.agentic_concurrency.split(",") if x.strip()]:
            res = run_concurrent_agentic(
                base_url, model_id, n, small_tools=args.agentic_small,
                # A fixed --agentic-tag replays the same seeded sessions (A/B across bitwise-identical binaries).
                system_tag=f"{args.agentic_tag}CONC{n}" if args.agentic_tag else f"CONC{n}_{time.time_ns() % 10**6}",
            )
            results.update({k.replace("conc_", f"conc{n}_", 1): v for k, v in res.items()})
        if args.l3_restore_state:
            # Last, so the recorded entry is the most recent L3 write and survives budget eviction.
            run_l3_restore_probe(base_url, model_id, args.l3_restore_state)
        if not args.skip_bench:
            results.update(run_benchmarks(base_url, model_id))
            print_summary_table(results)
        try:
            st, _ = http_json(base_url, "/v1/status", None, timeout=10.0)
            spec = st.get("spec", {})
            backend_st = st.get("backend", {})
            l3_st = st.get("cache", {}).get("l3_nvme")
            print(
                f"\n[status] spec={json.dumps(spec)}\n[status] backend={json.dumps(backend_st)}"
                f"\n[status] l3={json.dumps(l3_st)}",
                flush=True,
            )
        except Exception as e:
            print(f"\n[status] unavailable: {e}", flush=True)
        if args.results_json:
            args.results_json.write_text(json.dumps(results, indent=2, sort_keys=True))
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
