#!/usr/bin/env python3
"""Verify native Nano thinking with strict Chat Completions schemas. Synthetic data only."""

import argparse
import json
import urllib.error
import urllib.request

from verify_and_bench import http_json, http_stream_chat


def request(model, text, key, field):
    return {
        "model": model, "messages": [{"role": "user", "content": text}],
        "temperature": 0.0, "max_tokens": 768, "reasoning_effort": "high",
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "result", "strict": True,
            "schema": {"type": "object", "properties": {key: field},
                       "required": [key], "additionalProperties": False},
        }},
    }


def check(url, payload, expected, thinking, stream):
    if stream:
        r = http_stream_chat(url, payload, timeout=60)
        message = r
        reasoning = r["reasoning"]
        finish = r["finish_reason"]
    else:
        r, _ = http_json(url, "/v1/chat/completions", payload, timeout=60)
        c = r["choices"][0]
        message = c["message"]
        reasoning = message.get("reasoning_content") or ""
        finish = c["finish_reason"]
    answer = json.loads(message["content"])
    if finish != "stop" or answer != expected or message.get("tool_calls"):
        raise AssertionError("incorrect constrained answer or incomplete finish")
    if any(type(answer[k]) is not type(v) for k, v in expected.items()):
        raise AssertionError("unexpected JSON field type")
    if bool(reasoning.strip()) != thinking:
        raise AssertionError("incorrect thinking mode")
    print("SSE" if stream else "HTTP", "thinking", thinking,
          "answer", answer, "tokens", r["usage"]["completion_tokens"], flush=True)


def check_truncation(url, payload):
    try:
        http_json(url, "/v1/chat/completions", dict(payload, max_tokens=2), timeout=15)
    except urllib.error.HTTPError as error:
        if not (500 <= error.code < 600 and "error" in json.load(error)):
            raise
    else:
        raise AssertionError("truncated non-streaming response reported success")
    data = json.dumps(dict(payload, stream=True, max_tokens=2)).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as stream:
        lines = [line[6:].strip() for line in stream if line.startswith(b"data: ")]
    if not lines or b"[DONE]" in lines or not any("error" in json.loads(v) for v in lines):
        raise AssertionError("expected an SSE error without a success marker")
    print("Truncation rejected on both transports", flush=True)


def verify(url, *, extended=True):
    models = http_json(url, "/v1/models")[0]["data"]
    model, alias = models[0]["id"], models[-1]["id"]
    calc = request(model, "Compute 17 times 19. Return a JSON object with the integer field answer.",
                   "answer", {"type": "integer"})
    check(url, calc, {"answer": 323}, True, False)
    check(url, dict(calc, model=alias), {"answer": 323}, True, True)
    check(url, dict(calc, enable_thinking=False), {"answer": 323}, False, False)
    check_truncation(url, calc)
    if extended:
        plain = dict(calc)
        del plain["reasoning_effort"]
        check(url, plain, {"answer": 323}, False, False)
        check(url, dict(calc, model=alias, reasoning_effort="off"), {"answer": 323}, False, True)
        rules = request(alias, "Apply these rules in order: a manual hold always means review. "
                        "Otherwise, a score above 80 means accept. All other cases mean review. "
                        "Return a JSON object with the string field decision. Score 95, manual hold active.",
                        "decision", {"type": "string", "enum": ["review", "accept"]})
        check(url, rules, {"decision": "review"}, True, False)
        rules["messages"][0]["content"] = rules["messages"][0]["content"].replace(
            "manual hold active.", "no manual hold.")
        check(url, rules, {"decision": "accept"}, True, True)
    print("PASS strict Nano thinking", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Server root URL without /v1")
    verify(parser.parse_args().base_url.rstrip("/"))
