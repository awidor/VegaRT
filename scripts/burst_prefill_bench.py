#!/usr/bin/env python3
"""Concurrent fresh-prompt burst prefill benchmark and coalescing parity probe (path e3).

Stdlib only, so it runs directly against any local server:

  solo   cold single-request TTFT per prompt size (the solo prefill cost curve)
  burst  N fresh prompts of ~S tokens submitted at once; makespan (last first token) and
         aggregate prefill new tokens/s, plus /v1/status coalescing counter deltas
  e3     record or compare greedy + logprob probes (coding, max_tokens=1 classification, JSON
         schema) for bursts of fresh prompts; `--mode solo` sends them one at a time (the
         reference), `--mode burst` all at once. Compare two runs made on different servers
         (each prompt must be fresh on both: a radix hit would compare the cache with itself).

Every measurement waits until the server has no active or waiting sequence, and reports any
request from other clients that arrived during it.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

WORDS = (
    "kernel scheduler checkpoint radix boundary page tensor latency throughput gradient vector "
    "matrix pipeline stage buffer stream device host memory cache eviction tier snapshot state "
    "token prompt decode prefill sweep bucket class solution reduction order parity drift "
    "invariant segment offset stride layout block slot sequence request response schema field "
    "value integer string boolean array object queue worker thread mutex channel signal event "
    "timer clock budget quota limit window chunk member batch burst coalesce admit reject retry"
).split()


def http_get(base: str, path: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def stream_chat(base: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    text: list[str] = []
    logprobs: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                lp = (ch.get("logprobs") or {}).get("content") or []
                if (piece or lp) and ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(delta.get("content") or "")
                logprobs.extend(lp)
    return {
        "t_start": t0,
        "ttft_ms": (ttft if ttft is not None else time.perf_counter() - t0) * 1e3,
        "total_ms": (time.perf_counter() - t0) * 1e3,
        "text": "".join(text),
        "logprobs": logprobs,
        "usage": usage,
    }


def status_counters(base: str) -> dict[str, float]:
    st = http_get(base, "/v1/status")
    out: dict[str, float] = {}
    for k, v in st.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(v)
    for sect in ("cache", "backend"):
        for k, v in (st.get(sect) or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{sect}.{k}"] = float(v)
    return out


def wait_idle(base: str, quiet_s: float = 2.0, limit_s: float = 900.0) -> None:
    t_end = time.time() + limit_s
    quiet_since = None
    while time.time() < t_end:
        st = http_get(base, "/v1/status")
        idle = st.get("active_sequences", 0) == 0 and st.get("waiting_sequences", 0) == 0
        if idle:
            quiet_since = quiet_since or time.time()
            if time.time() - quiet_since >= quiet_s:
                return
        else:
            quiet_since = None
        time.sleep(0.25)
    raise TimeoutError("server never went idle")


def filler(n_words: int, rng: random.Random) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def bench_prompt(tag: str, target_tokens: int) -> str:
    rng = random.Random(tag)
    # ~1.35 tokens per filler word plus ~20 tokens of template and instruction.
    words = max(4, int((target_tokens - 24) / 1.35))
    return f"[{tag}] {filler(words, rng)}\nSummarize the list above in one sentence."


def sampling_defaults() -> dict[str, Any]:
    return {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def run_parallel(base: str, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any] | None] = [None] * len(payloads)
    errs: list[BaseException] = []
    barrier = threading.Barrier(len(payloads))

    def worker(i: int) -> None:
        try:
            barrier.wait()
            out[i] = stream_chat(base, payloads[i])
        except BaseException as e:  # noqa: BLE001 - reported below
            errs.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(payloads))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errs:
        raise errs[0]
    return [o for o in out if o is not None]


def parse_shape(s: str) -> tuple[int, int]:
    n, size = s.lower().split("x")
    return int(n), int(size)


def cmd_solo(a: argparse.Namespace) -> dict[str, Any]:
    run = f"{time.time_ns() % 10**9:09d}"
    res: dict[str, Any] = {}
    for size in a.sizes:
        rows = []
        for rep in range(a.reps):
            wait_idle(a.base)
            before = status_counters(a.base)
            o = stream_chat(a.base, {
                "model": a.model, "max_tokens": 1, "enable_thinking": False,
                "messages": [{"role": "user", "content": bench_prompt(f"S{run}-{size}-{rep}", size)}],
                **sampling_defaults(),
            })
            after = status_counters(a.base)
            ptoks = int(o["usage"].get("prompt_tokens", 0))
            cached = int((o["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            other = after.get("total_requests_submitted", 0) - before.get("total_requests_submitted", 0) - 1
            rows.append({"prompt_tokens": ptoks, "cached": cached, "ttft_ms": o["ttft_ms"], "other_requests": other})
        best = min(r["ttft_ms"] for r in rows)
        p = rows[0]["prompt_tokens"]
        print(f"solo ~{size:5d}: prompt={p:5d} ttft min={best:7.1f} ms all=[{', '.join('%.0f' % r['ttft_ms'] for r in rows)}] "
              f"-> {p / best * 1e3:6.0f} new/s other_reqs={sum(r['other_requests'] for r in rows):.0f}", flush=True)
        res[f"solo_{size}"] = {"rows": rows, "best_ttft_ms": best, "prompt_tokens": p}
    return res


def cmd_burst(a: argparse.Namespace) -> dict[str, Any]:
    run = f"{time.time_ns() % 10**9:09d}"
    res: dict[str, Any] = {}
    for shape in a.shapes:
        n, size = parse_shape(shape)
        reps = []
        for rep in range(a.reps):
            payloads = [{
                "model": a.model, "max_tokens": 1, "enable_thinking": False,
                "messages": [{"role": "user", "content": bench_prompt(f"B{run}-{shape}-{rep}-{i}", size)}],
                **sampling_defaults(),
            } for i in range(n)]
            wait_idle(a.base)
            before = status_counters(a.base)
            t0 = time.perf_counter()
            outs = run_parallel(a.base, payloads)
            after = status_counters(a.base)
            makespan = max(o["t_start"] - t0 + o["ttft_ms"] / 1e3 for o in outs) * 1e3
            new = sum(int(o["usage"].get("prompt_tokens", 0))
                      - int((o["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)) for o in outs)
            delta = {k: after[k] - before.get(k, 0.0) for k in after
                     if "coalesc" in k or k in ("prefill_busy_secs", "total_requests_submitted")}
            other = delta.get("total_requests_submitted", 0) - n
            row = {"makespan_ms": makespan, "new_tokens": new, "new_per_s": new / makespan * 1e3,
                   "ttfts_ms": sorted(o["ttft_ms"] for o in outs), "other_requests": other, "counters": delta}
            reps.append(row)
            print(f"burst {shape:>6s} rep{rep}: new={new:5d} makespan={makespan:7.1f} ms -> {row['new_per_s']:6.0f} new/s "
                  f"ttft p50={row['ttfts_ms'][len(outs) // 2]:.0f} other_reqs={other:.0f} "
                  f"{' '.join(f'{k}={v:.0f}' for k, v in delta.items() if 'coalesc' in k)}", flush=True)
        best = min(reps, key=lambda r: r["makespan_ms"])
        res[f"burst_{shape}"] = {"reps": reps, "best_makespan_ms": best["makespan_ms"], "best_new_per_s": best["new_per_s"]}
    return res


# --- path e3: coalesced vs solo parity probes ------------------------------------------------

CLASS_OPTIONS = ["alpha", "bravo", "charlie", "delta"]
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "count": {"type": "integer"},
    },
    "required": ["verdict", "count"],
    "additionalProperties": False,
}


def e3_payloads(model: str, salt: str, n: int, size: int) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        tag = f"E3-{salt}-{n}x{size}-{i}"
        rng = random.Random(tag)
        kind = i % 3
        base = {"model": model, "temperature": 0.0, "logprobs": True, "top_logprobs": 5, "enable_thinking": False}
        if kind == 0:
            body = filler(max(4, int((size - 60) / 1.35)), rng)
            msg = (f"[{tag}] Notes: {body}\nWrite a Rust function `fn count_words(s: &str) -> usize` "
                   "that counts whitespace-separated words. Reply with code only.")
            out.append({**base, "max_tokens": 24, "messages": [{"role": "user", "content": msg}]})
        elif kind == 1:
            pick = CLASS_OPTIONS[i % len(CLASS_OPTIONS)]
            body = filler(max(4, int((size - 80) / 1.35)), rng)
            msg = (f"[{tag}] Context: {body}\nThe correct label for this record is {pick}. "
                   f"Options: {', '.join(CLASS_OPTIONS)}. Answer with exactly one option word, lowercase.")
            out.append({**base, "max_tokens": 1, "messages": [{"role": "user", "content": msg}]})
        else:
            body = filler(max(4, int((size - 70) / 1.35)), rng)
            msg = (f"[{tag}] Log: {body}\nReturn JSON with verdict 'pass' and count {rng.randint(2, 9)}.")
            out.append({**base, "max_tokens": 40, "messages": [{"role": "user", "content": msg}],
                        "response_format": {"type": "json_schema",
                                            "json_schema": {"name": "verdict", "strict": True, "schema": JSON_SCHEMA}}})
    return out


def e3_row(o: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    lps = o["logprobs"]
    return {
        "text": o["text"],
        "tokens": [t.get("token") for t in lps],
        "logprobs": [t.get("logprob") for t in lps],
        "top": [[(c.get("token"), c.get("logprob")) for c in (t.get("top_logprobs") or [])] for t in lps],
        "prompt_tokens": int(o["usage"].get("prompt_tokens", 0)),
        "cached": int((o["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        "kind": ("code", "class", "json")[int(payload["messages"][0]["content"].split("]")[0].rsplit("-", 1)[1]) % 3],
    }


def cmd_e3(a: argparse.Namespace) -> dict[str, Any]:
    res: dict[str, Any] = {"mode": a.mode, "salt": a.salt, "shapes": {}}
    for shape in a.shapes:
        n, size = parse_shape(shape)
        payloads = e3_payloads(a.model, a.salt, n, size)
        wait_idle(a.base)
        before = status_counters(a.base)
        if a.mode == "burst":
            outs = run_parallel(a.base, payloads)
        else:
            outs = [stream_chat(a.base, p) for p in payloads]
        after = status_counters(a.base)
        delta = {k: after[k] - before.get(k, 0.0) for k in after if "coalesc" in k}
        rows = [e3_row(o, p) for o, p in zip(outs, payloads)]
        cached = sum(r["cached"] for r in rows)
        res["shapes"][shape] = {"rows": rows, "counters": delta, "cached_tokens": cached}
        print(f"e3 {a.mode:5s} {shape:>6s}: prompts={[r['prompt_tokens'] for r in rows]} cached={cached} "
              f"{' '.join(f'{k}={v:.0f}' for k, v in delta.items())}", flush=True)
    if a.compare:
        ref = json.loads(Path(a.compare).read_text())
        res["compare"] = e3_compare(ref, res)
    return res


def e3_compare(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    worst = 0.0
    fails: list[str] = []
    class_mass: list[float] = []
    for shape, c in cand["shapes"].items():
        r = ref["shapes"].get(shape)
        if r is None:
            fails.append(f"{shape}: missing in reference")
            continue
        for i, (rr, cr) in enumerate(zip(r["rows"], c["rows"])):
            if rr["cached"] or cr["cached"]:
                fails.append(f"{shape}[{i}]: cached prompt (ref {rr['cached']}, cand {cr['cached']})")
            if rr["tokens"] != cr["tokens"] or rr["text"] != cr["text"]:
                fails.append(f"{shape}[{i}] {cr['kind']}: greedy mismatch {rr['text']!r} vs {cr['text']!r}")
            for a_lp, b_lp in zip(rr["logprobs"], cr["logprobs"]):
                worst = max(worst, abs(a_lp - b_lp))
            for ta, tb in zip(rr["top"], cr["top"]):
                for (tok_a, lp_a), (tok_b, lp_b) in zip(ta, tb):
                    if tok_a != tok_b:
                        fails.append(f"{shape}[{i}]: top-k order differs")
                        break
                    worst = max(worst, abs(lp_a - lp_b))
            if cr["kind"] == "class" and cr["logprobs"]:
                class_mass.append(math.exp(cr["logprobs"][0]))
            if cr["kind"] == "json":
                try:
                    json.loads(cr["text"])
                except ValueError:
                    fails.append(f"{shape}[{i}]: JSON output does not parse: {cr['text']!r}")
    out = {"max_abs_dlp": worst, "failures": fails,
           "class_min_mass": min(class_mass) if class_mass else None, "class_n": len(class_mass)}
    print(f"e3 compare: max|dlp|={worst:.3g} failures={len(fails)} class min p={out['class_min_mass']}", flush=True)
    for f in fails[:20]:
        print(f"  FAIL {f}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", type=Path, default=None, help="write results JSON here")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solo")
    s.add_argument("--sizes", type=lambda v: [int(x) for x in v.split(",")], default=[64, 128, 256, 512, 1024])
    s.add_argument("--reps", type=int, default=2)
    b = sub.add_parser("burst")
    b.add_argument("--shapes", type=lambda v: v.split(","), default=["8x128", "4x256", "4x512"])
    b.add_argument("--reps", type=int, default=2)
    e = sub.add_parser("e3")
    e.add_argument("--shapes", type=lambda v: v.split(","), default=["8x128", "4x256", "4x512"])
    e.add_argument("--mode", choices=["solo", "burst"], required=True)
    e.add_argument("--salt", required=True, help="same salt on both servers; fresh on each")
    e.add_argument("--compare", type=Path, default=None, help="reference JSON from the other server")
    a = ap.parse_args()
    if a.model is None:
        a.model = http_get(a.base, "/v1/models")["data"][0]["id"]
    res = {"solo": cmd_solo, "burst": cmd_burst, "e3": cmd_e3}[a.cmd](a)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    if a.cmd == "e3" and res.get("compare") and res["compare"]["failures"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
