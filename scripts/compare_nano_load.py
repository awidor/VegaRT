#!/usr/bin/env python3
"""Paired, loopback-only Nano trials. Emit measurements and digests, never prompt contents."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from statistics import median
import threading
import time

from compare_prefill import body, check_cache, complete, profiles, status, wait_idle
from verify_and_bench import http_json, http_stream_chat


BASE = dict(idle=2048, decoding=256, steps=4, grid=1024, target_only_at=4,
            gpu_greedy=True, gpu_grammar=True)
TASKS = (
    "Describe how a lighthouse keeper prepares for a winter storm.",
    "Implement an AVL tree with rotations in Python and explain the code.",
    "Explain ocean currents to a sailor with examples from seven seas.",
    "Write a dialogue between two engineers designing a railway bridge.",
    "Describe in detail the stages in the life of a star.",
    "Give detailed instructions for drawing a map of a garden.",
    "Implement an LRU cache with a doubly linked list in Rust.",
    "Explain how to plan a research expedition in the Arctic.",
)


def workloads(model, n, kind, tokens, seed):
    requests = []
    for i, task in enumerate(TASKS[:n]):
        if kind in ("count", "count_seeded"):
            low = 10 + i * 20
            task = (f"List the integers from {low} through 400, separated by a comma and space. "
                    f"Start at {low}, no introduction.")
        req = body(model, task, tokens)
        if kind in ("seeded", "count_seeded") or (kind == "blend" and i % 2 == 0):
            req.update(temperature=1, top_k=20, top_p=.95, min_p=.005, seed=seed + i)
        requests.append(req)
    return requests


def metrics(before, after):
    out = {}
    for section, keys in (
        ("backend", ("prefill_sweeps", "mixed_batch_sweeps", "mixed_prefill_tokens",
                     "prefill_tokens_total", "coalesced_multi_prompt_sweeps", "decode_sweeps",
                     "nemo_logits_d2h_bytes", "kv_d2h_bytes", "gdn_d2h_bytes")),
        ("spec", ("nano_target_only_steps", "accepted_tokens", "drafted_tokens")),
    ):
        for k in keys:
            out[k] = after[section][k] - before[section][k]
    l3 = after["cache"]["l3_nvme"]
    out.update({k: l3[k] for k in ("evictions", "writes", "bytes_used", "entries", "hits")})
    return out


def signature(stream):
    usage = stream["usage"]
    if not stream["content"] or stream["reasoning"] or stream["tool_calls"]:
        raise AssertionError("unexpected stream payload")
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
        raise AssertionError("expected cold stream")
    return (stream["content"], stream["finish_reason"], usage["prompt_tokens"], usage["completion_tokens"])


def stream_group(pool, url, requests):
    gate = threading.Barrier(len(requests) + 1, timeout=5)

    def send(payload):
        gate.wait()
        return http_stream_chat(url, payload, 60)

    pending = [pool.submit(send, req) for req in requests]
    gate.wait()
    return pending


def check_streams(streams, tokens):
    results = [signature(s) for s in streams]
    if any(r[1] != "length" or r[3] != tokens for r in results):
        raise AssertionError("unequal decode lengths")
    if len(set(r[0] for r in results)) != len(results):
        raise AssertionError("duplicate answers to distinct tasks")
    first = max(s["t_first"] for s in streams)
    last = min(s["chunk_times"][-1] for s in streams)
    if first >= last:
        raise AssertionError("no concurrent stream output")
    return results, round((last - first) * 1000, 2)


def check_policy(profile, n, report):
    threshold = profile["target_only_at"]
    if bool(report["nano_target_only_steps"]) != (0 < threshold <= n):
        raise AssertionError("unexpected decoder threshold path")
    if profile.get("mtp") == 0:
        if report["drafted_tokens"]:
            raise AssertionError("drafts in fixed target-only run")
    elif not (0 < threshold <= n) and not report["drafted_tokens"]:
        raise AssertionError("no speculative work below threshold")


def decode(url, before, profile, n, kind, tokens, seed):
    requests = workloads(before["model_id"], n, kind, tokens, seed)
    with ThreadPoolExecutor(n) as pool:
        streams = [f.result() for f in stream_group(pool, url, requests)]
    after = check_cache(url, before, n)
    result, overlap = check_streams(streams, tokens)
    report = metrics(before, after)
    check_policy(profile, n, report)
    wall = (max(s["t_start"] + s["total_ms"] / 1000 for s in streams)
            - min(s["t_start"] for s in streams)) * 1000
    decode_ms = sum(s["decode_ms"] for s in streams)
    report.update(wall_ms=round(wall, 2), concurrent_ms=overlap,
                  ttft_ms=round(median(s["ttft_ms"] for s in streams), 2),
                  ms_per_token=round(decode_ms / (n * (tokens - 1)), 3),
                  tokens_s=round(n * tokens * 1000 / wall, 2))
    return result, report


def overlap_trial(url, before, profile, words, tokens, seed, *, delay_ms=80, decoders=3):
    model = before["model_id"]
    streams = workloads(model, decoders, "blend", tokens, seed)
    cold = body(model, "Read this list:" + " green" * words + "\nReply only with the number 713.", 8)
    short = body(model, "What is 4 plus 5? Answer with the number alone.", 6)
    with ThreadPoolExecutor(decoders + 1) as pool:
        pending = stream_group(pool, url, streams)
        deadline = time.monotonic() + 8
        while True:
            st = status(url)
            if st["active_sequences"] == decoders and st["total_tokens_generated"] >= 4 * decoders:
                break
            if time.monotonic() >= deadline or any(f.done() for f in pending):
                raise AssertionError("missing leading streams")
            time.sleep(.005)
        begin = time.perf_counter()
        prompt = pool.submit(complete, url, cold)
        time.sleep(delay_ms / 1000)
        if prompt.done():
            raise AssertionError("missing cold prefill")
        small = http_stream_chat(url, short, 30)
        answer, usage = prompt.result()
        replies = [f.result() for f in pending]
        wall = (time.perf_counter() - begin) * 1000
    outputs, _ = check_streams(replies, tokens)
    if any(not s["t_first"] < begin < s["chunk_times"][-1] for s in replies):
        raise AssertionError("missing stream/prefill overlap")
    if usage["tokens"] < 2048 or usage["cached"] or small["content"].strip() != "9":
        raise AssertionError("unexpected short answer or cold prompt")
    report = metrics(before, check_cache(url, before, decoders + 2))
    if decoders >= 4 and not report["nano_target_only_steps"]:
        raise AssertionError("MTP pause missing")
    if bool(report["mixed_batch_sweeps"]) != profile.get("mixed", False):
        raise AssertionError("unexpected mixed sweep path")
    warm, hit = complete(url, cold)
    check_cache(url, before, decoders + 3)
    if answer != warm or hit["cached"] < usage["tokens"] - 16:
        raise AssertionError("warm prefix lost or top-five logprobs changed")
    gaps = [1000 * (b - a) for s in replies for a, b in zip(s["chunk_times"], s["chunk_times"][1:])
            if b > begin]
    report.update(wall_ms=round(wall, 2), short_ms=round(small["ttft_ms"], 2),
                  longest_gap_ms=round(max(gaps), 2), stream_ms=round(max(s["total_ms"] for s in replies), 2),
                  cold=usage, warm=hit)
    return [outputs, signature(small), answer], report


def pressure(start, advance, mib):
    profile = dict(BASE, park=False)
    if mib:
        profile["l3_mib"] = mib
    url = start(profile)
    before = status(url)
    if not before["cache"]["l3_nvme"] or before["cache"]["l3_nvme"]["entries"]:
        raise AssertionError("cache trials need a fresh private L3")
    probes = [body(before["model_id"], f"{i}:" + " gold" * 448 + f"\nOnly print {i}.", 6)
              for i in (121, 352, 573, 884)]
    results = []
    for req in probes:
        answer, usage = complete(url, req)
        if usage["cached"]:
            raise AssertionError("cache pressure probes need distinct cold prefixes")
        results.append(answer)
        wait_idle(url)
    filled = check_cache(url, before, len(probes))
    report = metrics(before, filled)
    report["budget"] = filled["cache"]["l3_nvme"]["budget_bytes"]
    if bool(report["evictions"]) != bool(mib) or report["bytes_used"] > report["budget"]:
        raise AssertionError("unexpected pressure or budget")
    advance()
    url = start(dict(profile, reopen_l3=True))
    reopened = status(url)
    if reopened["cache"]["l3_nvme"]["entries"] != report["entries"]:
        raise AssertionError("L3 index did not survive engine recreation")
    for idx, key in ((-1, "newest"), (0, "oldest")):
        answer, usage = complete(url, probes[idx])
        report[key] = usage
        if answer != results[idx] or bool(usage["cached"]) != (idx == -1 or not mib):
            raise AssertionError(f"unexpected {key} restore or changed output")
    replay = check_cache(url, reopened, 2)
    report["restores"] = replay["cache"]["l3_hits"]
    if report["restores"] != (1 if mib else 2):
        raise AssertionError("wrong number of L3 restores")
    advance()
    return results, report


def vision(url, before):
    # Unique synthetic solid JPEGs also bypass the server's embedding cache.
    import base64
    import io
    from PIL import Image

    answers = []
    times = []
    for i, color in enumerate(("red", "blue", "blue", "red")):
        if i == 2:
            deadline = time.monotonic() + 6
            while status(url)["vision"]["loaded"]:
                if time.monotonic() >= deadline:
                    raise AssertionError("vision encoder did not unload")
                time.sleep(.05)
        data = io.BytesIO()
        Image.new("RGB", (320, 240), color).save(data, format="JPEG", quality=90 + i)
        uri = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
        parts = [{"type": "text", "text": f"Test {i}. Answer one word only: red or blue?"},
                 {"type": "image_url", "image_url": {"url": uri}}]
        s = http_stream_chat(url, body(before["model_id"], parts, 8), 30)
        answers.append(signature(s))
        if s["content"].strip().lower().rstrip(".") != color or s["finish_reason"] != "stop":
            raise AssertionError("incorrect vision result")
        st = check_cache(url, before, i + 1)["vision"]
        if (st["load_count"], st["unload_count"]) != (1 + i // 2, i // 2) or not st["vram_bytes"]:
            raise AssertionError("unexpected vision lifecycle")
        times.append(round(s["ttft_ms"], 2))
    return answers, dict(cold_ms=times[::2], resident_ms=times[1::2], **st)


def policies(n, rounds):
    base = BASE
    if n == 1:
        alt = dict(BASE, mtp=0, target_only_at=0)
    else:
        alt = dict(BASE, target_only_at=2 if n < 4 else 0)
    for i in range(rounds):
        for profile in ((alt, base) if i % 2 else (base, alt)):
            yield i, profile


def digest(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def compare(start, advance, args):
    failures = []
    reference = {}

    def record(name, profile, i, output, start_time):
        answers, values = output
        value = digest(answers)
        match = reference.setdefault(name, value) == value
        print(json.dumps(dict(case=name, profile=profile, iteration=i, start=start_time, end=time.time(),
                              parity=match, digest=value, **values)), flush=True)
        if not match:
            failures.append(name)

    def test(name, profile, i, fn, *params):
        url = start(profile)
        before = status(url)
        health = http_json(url, "/health", timeout=5)[0]
        if not before["cache"]["l3_nvme"]:
            raise AssertionError("trials require a configuration with L3 enabled")
        if (before["max_active_slots"] != 8 or health["max_context"] != 1048576
                or before["total_requests_submitted"] or before["cache"]["l3_nvme"]["entries"]):
            raise AssertionError("need eight slots, full context and fresh caches")
        started = time.time()
        try:
            record(name, profile, i, fn(url, before, *params), started)
        except AssertionError as exc:
            wait_idle(url)
            failures.append(name)
            print(json.dumps(dict(case=name, profile=profile, iteration=i, parity=False,
                                  error=str(exc))), flush=True)
        advance()

    if "load" in args.suite:
        for n in range(1, 9):
            kinds = ["seeded"] if n == 1 else ["greedy", "seeded"] if n < 4 else ["blend"]
            for kind in kinds:
                for i, p in policies(n, args.rounds):
                    tokens = args.tokens if n < 4 else args.batch_tokens
                    test(f"{kind}-{n}", p, i, decode, p, n, kind, tokens, args.seed)
    if "predictable" in args.suite:
        for n, kind in ((2, "count"), (3, "count_seeded")):
            for i, p in policies(n, args.rounds):
                test(f"{kind}-{n}", p, i, decode, p, n, kind, args.tokens, args.seed)
    if "overlap" in args.suite:
        order = [BASE, dict(BASE, decoding=128, steps=2), dict(BASE, decoding=128, steps=1, mixed=True)]
        for i in range(args.rounds):
            for p in (reversed(order) if i % 2 else order):
                test("overlap", p, i, overlap_trial, p, args.words, args.stream_tokens, args.seed)
    if "vision" in args.suite:
        test("vision", dict(BASE, vision_idle_secs=2), 0, vision)
    if "cache" in args.suite:
        for mib in (None, 80):
            started = time.time()
            record("cache", {"l3_mib": mib}, 0, pressure(start, advance, mib), started)
    if failures:
        raise AssertionError(f"failed comparisons in {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/examples/prefill_trials")
    parser.add_argument("--config", required=True)
    parser.add_argument("--suite", nargs="+", choices=("load", "overlap", "cache", "vision", "predictable"),
                        default=["load", "overlap", "cache"])
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--batch-tokens", type=int, default=32)
    parser.add_argument("--stream-tokens", type=int, default=96)
    parser.add_argument("--words", type=int, default=2112)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=739)
    options = parser.parse_args()
    if options.rounds < 1 or min(options.tokens, options.batch_tokens, options.stream_tokens) < 2:
        parser.error("need positive rounds and at least two output tokens")
    with profiles(options.binary, options.config) as (open_trial, _, next_trial):
        compare(open_trial, next_trial, options)
