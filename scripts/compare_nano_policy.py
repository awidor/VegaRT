#!/usr/bin/env python3
"""Compare native Nano's load-dependent decode and masked greedy paths offline."""
import argparse
import json
import statistics
import time

from compare_nano_decode import group
from compare_prefill import body, check_cache, profiles, status
from verify_and_bench import http_json


def sample(url, enabled):
    model = status(url)["model_id"]
    solo, single = group(url, [body(model, "Explain how migrating birds navigate at night.", 36)], True, 3)
    batch = [dict(body(model, f"{i}: Give a detailed numbered list of facts about the number {i}.", 40),
                  temperature=1.0, top_k=1) for i in [31, 47, 53, 89]]
    multi, parallel = group(url, batch, True, None)
    before = status(url)
    target_steps = before["spec"]["nano_target_only_steps"]
    if bool(target_steps) != enabled:
        raise AssertionError(f"unexpected number of target-only steps: {target_steps}")
    fields = {k: {"type": "string", "enum": ["red", "green", "blue", "yellow"]} for k in "abcdefgh"}
    schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    req = body(model, "In JSON, assign colors to a through h. Repeat red, blue, green, yellow twice.", 120)
    req["response_format"] = {"type": "json_schema", "json_schema": {
        "name": "colors", "strict": True, "schema": schema}}
    begin = time.perf_counter()
    res, _ = http_json(url, "/v1/chat/completions", req, timeout=30)
    elapsed = (time.perf_counter() - begin) * 1000
    choice, = res["choices"]
    text = choice["message"]["content"]
    parsed = json.loads(text)
    if (choice["finish_reason"] != "stop" or parsed.keys() != fields.keys()
            or any(parsed[k] not in fields[k]["enum"] for k in fields)):
        raise AssertionError("invalid structured result")
    after = check_cache(url, before, 1)
    delta = {k: after["backend"][k] - before["backend"][k] for k in
             ("nemo_grammar_rows", "nemo_grammar_h2d_bytes", "nemo_logits_d2h_bytes")}
    if bool(delta["nemo_grammar_rows"]) != enabled or bool(delta["nemo_grammar_h2d_bytes"]) != enabled:
        raise AssertionError(f"unexpected grammar path: {delta}")
    return (solo, multi, text, res["usage"]["completion_tokens"]), dict(
        enabled=enabled, solo_ms=single["ms"], batch_ms=parallel["ms"], json_ms=round(elapsed, 2),
        target_steps=target_steps, **delta)


def compare(start, next_profile, scheduler, rounds=2):
    if rounds < 1:
        raise ValueError("at least one round required")
    reports = []
    baseline = None
    for i in range(rounds):
        for enabled in ((True, False) if i % 2 else (False, True)):
            url = start(dict(scheduler, gpu_greedy=True, gpu_grammar=enabled, target_only_at=4 if enabled else 0))
            result, report = sample(url, enabled)
            print("POLICY", json.dumps(report), flush=True)
            if baseline is None:
                baseline = result
            elif result != baseline:
                raise AssertionError("different tokens, text or finish reason")
            reports.append(report)
            next_profile()
    return {key: [round(statistics.median(r[key] for r in reports if r["enabled"] == x), 2)
                  for x in (False, True)]
            for key in ("solo_ms", "batch_ms", "json_ms", "nemo_logits_d2h_bytes")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--binary", default="target/release/examples/prefill_trials")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    with profiles(args.binary, args.config) as (start, _, advance):
        print(compare(start, advance, dict(idle=2048, decoding=256, steps=4, grid=1024), args.rounds))
