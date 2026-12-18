#!/usr/bin/env python3
"""Pair exact Nano decode results across CPU/GPU greedy and fixed MTP depths."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import threading
import time

from compare_prefill import body, check_cache, profiles, status
from verify_and_bench import http_json


def generate(url, payload):
    response, _ = http_json(url, "/v1/chat/completions", payload, timeout=60)
    c = response["choices"][0]
    usage = response["usage"]
    if not c["message"]["content"] or c["message"].get("reasoning_content"):
        raise AssertionError("unexpected empty or thinking output")
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
        raise AssertionError("expected an uncached probe")
    return c["message"]["content"], c["finish_reason"], usage["completion_tokens"]


def group(url, requests, gpu, depth, stochastic=False):
    """Report wall time separately for each batch. Backend counters span multiple engines."""
    before = status(url)
    barrier = threading.Barrier(len(requests) + 1)

    def send(payload):
        barrier.wait(timeout=10)
        return generate(url, payload)

    with concurrent.futures.ThreadPoolExecutor(len(requests)) as pool:
        futures = [pool.submit(send, r) for r in requests]
        begin = time.perf_counter()
        barrier.wait(timeout=10)
        results = [f.result() for f in futures]
        ms = (time.perf_counter() - begin) * 1000
    after = check_cache(url, before, len(requests))

    def delta(section, key):
        return after[section][key] - before[section][key]

    rows = delta("backend", "nemo_greedy_rows")
    batches = delta("backend", "nemo_greedy_batches")
    dense = delta("backend", "nemo_logits_d2h_bytes")
    drafted = delta("spec", "drafted_tokens")
    accepted = delta("spec", "accepted_tokens")
    if (rows > 0) != (gpu and not stochastic):
        raise AssertionError(f"unintended sampler path: gpu={gpu}, stochastic={stochastic}, rows={rows}")
    if (depth == 0 and drafted) or (depth and not drafted):
        raise AssertionError(f"unintended MTP path: depth={depth}, drafted={drafted}")
    if rows and (not batches or dense != len(requests) * 262144 * 4):
        raise AssertionError("expected exactly one dense prefill logit row per request")
    tokens = sum(r[2] for r in results)
    return results, {
        "ms": round(ms, 2), "tokens": tokens, "tokens_per_s": round(tokens * 1000 / ms, 2),
        "gpu_rows": rows, "compact_bytes": 4 * (rows + batches), "dense_bytes": dense,
        "accepted": accepted, "drafted": drafted,
    }


def measure(url, gpu, depth):
    initial = status(url)
    if initial["total_requests_submitted"] or initial["max_active_slots"] < 4:
        raise AssertionError("need a fresh trial with at least four slots")
    model = initial["model_id"]
    tasks = {
        "prose": [body(model, "Explain in detail how migrating birds find their way across the oceans.", 56)],
        "code": [body(model, "Implement a binary search tree with insert and delete operations in Python.", 64)],
        "batch": [
            dict(body(model, f"{i}: Give a detailed numbered list of facts about the number {i}.", 28),
                 temperature=1.0, top_k=1) for i in [31, 47, 53, 89]
        ],
        "seeded": [dict(body(model, "Describe a lighthouse during a storm from the keeper's perspective.", 48),
                        temperature=1.0, top_k=20, top_p=.95, min_p=.005, seed=739)],
    }
    answers, metrics = {}, {}
    for name, requests in tasks.items():
        answers[name], metrics[name] = group(url, requests, gpu, depth, stochastic=name == "seeded")
    metrics["digest"] = hashlib.sha256(json.dumps(answers, sort_keys=True).encode()).hexdigest()
    metrics["gpu"] = gpu
    metrics["mtp"] = depth
    return metrics


def compare(start, next_profile, scheduler, cases):
    reports = []
    for gpu, depth in cases:
        trial = dict(scheduler, mtp=depth, gpu_greedy=gpu)
        url = start(trial)
        report = measure(url, gpu, depth)
        print("DECODE", json.dumps(report, separators=(",", ":")), flush=True)
        if reports and report["digest"] != reports[0]["digest"]:
            raise AssertionError("text, token count or stop reason differs across paths")
        reports.append(report)
        next_profile()
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/prefill_trials"))
    parser.add_argument("--scheduler", type=json.loads, required=True,
                        help='e.g. {"idle":2048,"decoding":256,"steps":4,"grid":1024}')
    args = parser.parse_args()
    with profiles(args.binary, args.config) as (start_trial, _, advance):
        compare(start_trial, advance, args.scheduler,
                [(False, 3), (True, 0), (True, 1), (True, 2), (True, 3)])
