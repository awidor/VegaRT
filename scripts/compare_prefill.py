#!/usr/bin/env python3
"""Compare Nano prefill policies on loopback with one model load and fresh caches."""

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
from pathlib import Path
import subprocess
import time

from verify_and_bench import http_json, http_stream_chat


@contextlib.contextmanager
def profiles(binary, config=None):
    """Only the child process controls the benchmark engine. No production URL."""
    options = ["--config", str(config)] if config else ["--mock"]
    with subprocess.Popen([str(binary), *options], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as proc:
        def send(command):
            proc.stdin.write(command + "\n")
            proc.stdin.flush()

        active_url = None

        def start(profile):
            nonlocal active_url
            send(json.dumps(profile))
            url = proc.stdout.readline().strip()
            if not url.startswith("http://127.0.0.1:") or not url.split(":")[-1].isdigit():
                raise RuntimeError(f"trial startup failed: {url!r}")
            active_url = url
            return url

        def spill():
            # The HTTP response can arrive while the actor still parks or
            # releases the slot. Never request a spill on a busy engine.
            if active_url is None:
                raise RuntimeError("no open profile")
            wait_idle(active_url)
            send("spill")
            answer = proc.stdout.readline()
            if not answer:
                raise RuntimeError("trial server stopped during L2 spill")
            return int(answer)

        try:
            yield start, spill, lambda: send("next")
        finally:
            proc.stdin.close()
            try:
                code = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            if code:
                raise RuntimeError(f"trial server exited with {code}")


def status(url):
    return http_json(url, "/v1/status", timeout=5)[0]


def body(model, text, n):
    return {"model": model, "temperature": 0, "max_tokens": n, "enable_thinking": False,
            "messages": [{"role": "user", "content": text}]}


def complete(url, request):
    result, ms = http_json(url, "/v1/chat/completions",
                           dict(request, logprobs=True, top_logprobs=5), timeout=60)
    choice = result["choices"][0]
    content = choice["message"]["content"]
    probs = (choice.get("logprobs") or {}).get("content")
    if not content or not probs or not all(len(p["top_logprobs"]) == 5 for p in probs):
        raise AssertionError("missing text or top-five logprobs")
    usage = result["usage"]
    return (content, probs, choice["finish_reason"]), {
        "ms": round(ms, 1), "tokens": usage["prompt_tokens"],
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
    }


def wait_idle(url):
    for _ in range(250):
        st = status(url)
        l3 = st["cache"]["l3_nvme"] or {}
        if not (st["active_sequences"] or st["waiting_sequences"] or st["vision"].get("encoding")
                or l3.get("async_writes_pending")
                or l3.get("async_reads_inflight") or l3.get("reserved_write_bytes")):
            break
        time.sleep(.02)
    else:
        raise AssertionError("outstanding work after trial")
    for key in ("async_write_failures", "async_read_failures", "space_rejections",
                "corrupt_quarantined", "async_flushes_dropped", "write_backoff"):
        if l3.get(key):
            raise AssertionError(f"L3 {key}={l3[key]}")
    return st


def check_cache(url, before, expected):
    st = wait_idle(url)
    if st["total_requests_submitted"] - before["total_requests_submitted"] != expected:
        raise AssertionError("unexpected request count")
    return st


def trial(url, *, mixed=True, words=1728, measure_edit=True):
    """Start an ongoing answer first for the mixed case, then a cold prompt and a short arrival."""
    before = status(url)
    model = before["model_id"]
    if before["total_requests_submitted"] or (before["cache"]["l3_nvme"] or {}).get("entries"):
        raise AssertionError("each profile requires a fresh engine and empty L3")
    lead = "Sequence for inspection:\n" + " green" * words
    tail = "\nReply with only the final code: "
    long = body(model, lead + tail + "713", 8)
    short = body(model, "What is 4 plus 5? Answer with the number alone.", 6)
    first = body(model, "List all integers from 1 through 900 separated by commas. Start at 1.", 88)

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        if mixed:
            stream = pool.submit(http_stream_chat, url, first, 60)
            deadline = time.monotonic() + 8
            while not status(url)["total_tokens_generated"]:
                if time.monotonic() > deadline or stream.done():
                    raise AssertionError("no running decoder")
                time.sleep(.005)
            # The engine counter may precede the first network chunk.
            time.sleep(.060)
        t = time.perf_counter()
        prompt = pool.submit(complete, url, long)
        time.sleep(.080)
        if prompt.done():
            raise AssertionError("cold request already finished before short arrival")
        small = http_stream_chat(url, short, 30)
        cold, cold_usage = prompt.result()
        dec = stream.result() if mixed else None
        elapsed = (time.perf_counter() - t) * 1000

    if cold_usage["cached"] or not small["content"].strip():
        raise AssertionError("cold cache or short answer check failed")
    warm, warm_usage = complete(url, long)
    fork, fork_usage = None, None
    if measure_edit:
        fork, fork_usage = complete(url, body(model, lead + tail + "824", 8))
    if cold != warm or warm_usage["cached"] < cold_usage["tokens"] - 16:
        raise AssertionError("repeated prompt changed output or lost its cached prefix")
    after = check_cache(url, before, 3 + int(mixed) + int(measure_edit))
    output = [cold, fork, small["content"], small["finish_reason"]]
    report = {"cold": cold_usage, "repeat": warm_usage, "edit": fork_usage,
              "short_ttft_ms": round(small["ttft_ms"], 1), "overlap_ms": round(elapsed, 1),
              "checkpoints": after["cache"]["checkpoints_inserted"],
              "l3_bytes": (after["cache"]["l3_nvme"] or {}).get("bytes_used")}
    if mixed:
        stamps = dec["chunk_times"]
        if len(stamps) < 3 or not (stamps[0] < t < stamps[-1]) or dec["finish_reason"] != "length":
            raise AssertionError("decode stream did not overlap prefill for the requested length")
        gaps = [1000 * (b - a) for a, b in zip(stamps, stamps[1:]) if b > t]
        output.extend([dec["content"], dec["finish_reason"]])
        report.update(max_gap_ms=round(max(gaps), 1), gaps_over_1s=sum(g > 1000 for g in gaps),
                      stream_ms=round(dec["total_ms"], 1), stream_tokens=dec["usage"]["completion_tokens"])
    report["digest"] = hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
    return report


def run(binary, config, cases, words):
    digests = {}
    with profiles(binary, config) as (start, _, next_profile):
        for profile in cases:
            for mixed in (False, True):
                url = start(profile)
                report = trial(url, mixed=mixed, words=words)
                if report["digest"] != digests.setdefault(mixed, report["digest"]):
                    raise AssertionError("profile changed text, finish reason or top-five logprobs")
                print(json.dumps(dict(profile=profile, mixed=mixed, **report)), flush=True)
                next_profile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/prefill_trials"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--words", type=int, default=1728)
    parser.add_argument("--profile", type=json.loads, action="append", required=True,
                        help='repeat JSON profiles, e.g. {"idle":2048,"decoding":512,"steps":2,"grid":2048}')
    args = parser.parse_args()
    run(args.binary, args.config, args.profile, args.words)
