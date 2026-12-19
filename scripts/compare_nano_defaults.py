#!/usr/bin/env python3
"""Compare isolated Nano servers using the native sampling defaults and paired RNG seeds."""

import argparse
import hashlib
import json
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare_nano_load import TASKS, metrics, stream_group
from compare_prefill import check_cache, profiles, status
from verify_and_bench import AGENT_TOOLS, has_decode_timing, http_json, http_stream_chat, looks_degenerate


DEFAULTS = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
SOURCE = Path(__file__).resolve().parents[1] / "crates/vegart-cache/src"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def request(model, text, limit, seed):
    # Pair random draws across builds. Sampling filters must come from the server.
    return dict(model=model, messages=[dict(role="user", content=text)],
                max_tokens=limit, seed=seed)


def check_defaults(req):
    overrides = set(req) & (DEFAULTS.keys() | {
        "sampling_profile", "repetition_penalty", "frequency_penalty", "presence_penalty",
        "allowed_token_ids", "logit_bias", "ignore_eos", "stop",
    })
    if overrides:
        raise ValueError(f"sampling override in Nano trial: {sorted(overrides)}")


def check_server(url, reopen=False):
    params = http_json(url, "/props", timeout=5)[0]["default_generation_settings"]["params"]
    if any(params.get(k) != v for k, v in DEFAULTS.items()):
        raise AssertionError("unexpected Nano sampling defaults")
    st = status(url)
    l3 = st["cache"]["l3_nvme"]
    if (st["total_requests_submitted"] or not l3 or bool(l3["entries"]) != reopen
            or st["max_active_slots"] != 8 or st["cache"]["l1_pool"]["total_blocks"] != 16384
            or http_json(url, "/health", timeout=5)[0]["max_context"] != 1048576):
        raise AssertionError("need a fresh full-context eight-slot Nano engine and private L3")
    return st


def counters(before, after):
    data = metrics(before, after)
    for k in ("nemo_sample_rows", "nemo_sample_fallbacks", "nemo_grammar_rows",
              "kv_h2d_bytes", "gdn_h2d_bytes", "nemo_pipelined_pairs", "nemo_graph_replays"):
        data[k] = after["backend"][k] - before["backend"][k]
    for k in ("l1_hits", "l2_hits", "l3_hits", "fork_points_captured", "gdn_l1_parked_hits"):
        data[k] = after["cache"][k] - before["cache"][k]
    for k in ("prefill_busy_secs", "decode_busy_secs"):
        data[k] = round(after[k] - before[k], 6)
    if data["prefill_busy_secs"]:
        data["prefill_tok_s"] = round(data["prefill_tokens_total"] / data["prefill_busy_secs"], 2)
    if data["drafted_tokens"]:
        data["acceptance"] = round(data["accepted_tokens"] / data["drafted_tokens"], 5)
    for i, stage in enumerate(after["backend"].get("nemo_timings") or []):
        prev = before["backend"]["nemo_timings"][i]
        for k in ("prefill", "decode", "draft", "link_d2h", "link_h2d", "vision"):
            data[f"s{i}_{k}_ms"] = round(stage[k]["sum_ms"] - prev[k]["sum_ms"], 3)
    return data


def summarize(streams):
    timed = [s for s in streams if has_decode_timing(
        dict(s, completion_tokens=s["usage"]["completion_tokens"], tool_calls=len(s["tool_calls"])))]
    elapsed = sum(s["decode_ms"] for s in timed)
    tokens = sum(s["usage"]["completion_tokens"] - 1 for s in timed)
    start = min(s["t_start"] for s in streams)
    end = max(s["t_start"] + s["total_ms"] / 1000 for s in streams)
    ttft = [s["ttft_ms"] for s in streams]
    result = dict(wall_ms=round((end - start) * 1000, 3), ttft_ms=round(statistics.median(ttft), 3),
                  worst_ttft_ms=round(max(ttft), 3), timed_tokens=tokens,
                  max_gap_ms=round(max((v for s in streams for v in s["chunk_gaps_ms"]), default=0), 3))
    if tokens:
        result.update(decode_tok_s=round(1000 * tokens / elapsed, 3), itl_ms=round(elapsed / tokens, 3))
    if len(streams) > 1:
        result["batch_tok_s"] = round(1000 * sum(
            s["usage"]["completion_tokens"] for s in streams) / result["wall_ms"], 3)
    return result


def signature(response):
    # Generated tool IDs are transport metadata. Preserve argument bytes, reasoning and usage.
    usage = response["usage"]
    return (response["content"], response["reasoning"], [c["function"] for c in response["tool_calls"]],
            response["finish_reason"], usage["prompt_tokens"], usage["completion_tokens"],
            response.get("logprobs"))


def probe(url, req):
    result, ms = http_json(url, "/v1/chat/completions",
                           dict(req, logprobs=True, top_logprobs=5), timeout=180)
    choice = result["choices"][0]
    message = choice["message"]
    probs = choice["logprobs"]["content"]
    if not probs or not all(len(p["top_logprobs"]) == 5 for p in probs):
        raise AssertionError("missing top-five logprobs")
    return dict(content=message["content"], reasoning=message.get("reasoning_content") or "",
                tool_calls=message.get("tool_calls") or [], finish_reason=choice["finish_reason"],
                logprobs=probs, usage=result["usage"], total_ms=ms)


class Reference:
    def __init__(self, path=None):
        self.locked = path is not None
        self.answers = {}
        self.requests = {}
        if self.locked:
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self.check_input(row["case"], row["request_digest"])
                if not row["parity"] or not self.matches(row["case"], row["digest"], record=True):
                    raise ValueError("inconsistent reference")

    def check_input(self, case, value):
        if self.requests.setdefault(case, value) != value:
            raise ValueError(f"{case}: benchmark request changed")

    def matches(self, case, output, record=False):
        if self.locked and not record and case not in self.answers:
            raise ValueError(f"{case}: missing reference")
        return self.answers.setdefault(case, output) == output


class Trial:
    def __init__(self, url, label, expected):
        self.url = url
        self.label = label
        self.expected = expected
        self.model = status(url)["model_id"]

    def measure(self, case, requests, *, logprobs=False):
        for req in requests:
            check_defaults(req)
        input_hash = digest((requests, logprobs))
        self.expected.check_input(case, input_hash)
        before = status(self.url)
        if logprobs:
            req, = requests
            replies = [probe(self.url, req)]
            times = dict(wall_ms=round(replies[0]["total_ms"], 3))
        else:
            if len(requests) == 1:
                replies = [http_stream_chat(self.url, requests[0], timeout=300)]
            else:
                with ThreadPoolExecutor(len(requests)) as pool:
                    replies = [f.result() for f in stream_group(pool, self.url, requests)]
                if max(s["t_first"] for s in replies) >= min(s["chunk_times"][-1] for s in replies):
                    raise AssertionError("batch did not overlap")
            times = summarize(replies)
        after = check_cache(self.url, before, len(requests))
        for s in replies:
            if (not (s["content"] or s["reasoning"] or s["tool_calls"])
                    or looks_degenerate(s["content"]) or looks_degenerate(s["reasoning"])):
                raise AssertionError(f"{case}: empty or repetitive answer")
        data = counters(before, after)
        for k in ("prompt_tokens", "completion_tokens"):
            data[k] = sum(s["usage"][k] for s in replies)
        data["cached_tokens"] = sum((s["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                                    for s in replies)
        output = digest([signature(s) for s in replies])
        ok = self.expected.matches(case, output)
        print(json.dumps(dict(case=case, arm=self.label, request_digest=input_hash, digest=output,
                              parity=ok, finish=[s["finish_reason"] for s in replies],
                              content_chars=sum(len(s["content"] or "") for s in replies),
                              reasoning_chars=sum(len(s["reasoning"]) for s in replies),
                              tool_calls=sum(len(s["tool_calls"]) for s in replies), **times, **data)),
              flush=True)
        if not ok:
            raise AssertionError(f"{case}: output, logprobs, finish reason or usage changed")
        return replies, data

    def single(self, case, req, *, logprobs=False):
        replies, data = self.measure(case, [req], logprobs=logprobs)
        return replies[0], data


def short(trial, seed):
    for i, (a, b, answer) in enumerate((("Paris", "Tokyo", "A"), ("Tokyo", "Paris", "B"))):
        prompt = ("Answer with a single capital letter (A or B) only. "
                  f"Which city is the capital of France?\nA) {a}\nB) {b}")
        reply, data = trial.single(f"choice_{i}", request(trial.model, prompt, 1, seed + i), logprobs=True)
        mass = math.exp(reply["logprobs"][0]["logprob"])
        if (reply["content"].strip() != answer or not 0.95 < mass <= 1
                or data["completion_tokens"] != 1 or data["prompt_tokens"] >= 256):
            raise AssertionError(f"choice {i}: incorrect single token or mass {mass:.5f}")


def cache(trial, spill, seed):
    text = (SOURCE / "paged_kv_pool.rs").read_text()
    prompt = f"Review this Rust page allocator.\n{text}\nExplain when a block can be freed."
    req = request(trial.model, prompt, 20, seed)
    cold, data = trial.single("cold", req, logprobs=True)
    if data["cached_tokens"] or data["prompt_tokens"] < 2048 or data["prefill_sweeps"] < 2:
        raise AssertionError("expected cold, chunked prefill")
    for name in ("radix", "ram"):
        if name == "ram" and not spill():
            raise AssertionError("no L1 blocks spilled")
        hit, detail = trial.single(name, req, logprobs=True)
        if signature(cold) != signature(hit) or detail["cached_tokens"] < data["prompt_tokens"] - 16:
            raise AssertionError("prefix replay changed output or lost the prefix")
        level = "l2_hits" if name == "ram" else "l1_hits"
        if not detail[level]:
            raise AssertionError(f"expected {level}")
    sibling = request(trial.model, prompt.replace("when a block can be freed.", "how forks are shared."),
                      20, seed + 1)
    fork, edit = trial.single("fork", sibling, logprobs=True)
    if not 0 < edit["cached_tokens"] < edit["prompt_tokens"]:
        raise AssertionError("fork did not reuse a partial prefix")
    replay, detail = trial.single("fork_replay", sibling, logprobs=True)
    if signature(replay) != signature(fork) or detail["cached_tokens"] < edit["prompt_tokens"] - 16:
        raise AssertionError("fork replay changed output or lost the prefix")
    return req, cold


def structured(trial, seed):
    schema = {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
              "required": ["city", "country"], "additionalProperties": False}
    fmt = dict(type="json_schema", json_schema=dict(name="geo", strict=True, schema=schema))
    text = "Extract the city and country from the itinerary: two nights in Paris, France."
    req = dict(request(trial.model, text, 64, seed), response_format=fmt)
    reply, _ = trial.single("json", req)
    if json.loads(reply["content"]) != dict(city="Paris", country="France") or reply["finish_reason"] != "stop":
        raise AssertionError("incorrect or incomplete structured output")


def batch(trial, seed):
    requests = [request(trial.model, text, 48, seed + i) for i, text in enumerate(TASKS)]
    isolated = {}
    for width in (8, 2, 3):
        streams, data = trial.measure(f"batch_{width}", requests[:width])
        if width == 8 and not data["coalesced_multi_prompt_sweeps"]:
            raise AssertionError("missing coalesced prefill")
        if not data["decode_sweeps"] or len({s["content"] for s in streams}) != width:
            raise AssertionError("missing decode or duplicate answers")
        for i, s in enumerate(streams):
            if i not in isolated:
                solo, _ = trial.single(f"solo_{i}", requests[i])
                isolated[i] = signature(solo)
            if signature(s) != isolated[i]:
                raise AssertionError(f"slot {i} differs from single-request decoding")


def agent(trial, seed):
    files = ("radix_tree.rs", "paged_kv_pool.rs", "checkpoint_policy.rs", "l2_ram.rs")
    context = "\n".join(f"## {name}\n{(SOURCE / name).read_text()}" for name in files)
    messages = [dict(role="system", content="You review changes to a Rust inference server. Verify with tests."),
                dict(role="user", content=f"Here are the cache modules.\n{context}\n"
                     "Use run_tests on package vegart-cache before reviewing copy-on-write behavior. "
                     "Wait for the result before continuing.")]
    tools = [t for t in AGENT_TOOLS if t["function"]["name"] == "run_tests"]
    for i in range(3):
        req = dict(model=trial.model, messages=messages, tools=tools, enable_thinking=True,
                   max_tokens=4096, seed=seed + i)
        # Switching from required to auto would rewrite the system message
        # before the entire source tree. Let the model choose at every turn.
        reply, data = trial.single(f"agent_{i}", req)
        if data["prompt_tokens"] <= 16384 or (i == 0 and data["cached_tokens"]) or (
                i > 0 and data["cached_tokens"] <= 16384):
            raise AssertionError("expected a cold agent prompt followed by >16k cached tokens")
        calls = [dict(call, id=f"call_{i}_{j}") for j, call in enumerate(reply["tool_calls"])]
        if not i and (not calls or reply["finish_reason"] != "tool_calls"):
            raise AssertionError("missing or incomplete test call")
        if i and (not reply["content"].strip() or reply["finish_reason"] != "stop"):
            raise AssertionError("expected a complete answer after the tool result")
        assistant = dict(role="assistant", content=reply["content"])
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)
        for call in calls:
            fn = call["function"]
            args = json.loads(fn["arguments"])
            if (fn["name"] != "run_tests" or not isinstance(args, dict)
                    or args.get("package") != "vegart-cache"):
                raise AssertionError("unexpected tool call")
            messages.append(dict(role="tool", tool_call_id=call["id"],
                                 content="All tests passed. No failures or ignored tests."))
        if i < 2:
            followup = ("Explain the partial block copy and reference counts in 100 words.",
                        "Now suggest a regression test for a fork followed by an eviction.")[i]
            messages.append(dict(role="user", content=followup))


def vision(trial, seed):
    import base64
    import io
    from PIL import Image

    for i, color in enumerate(("red", "blue")):
        data = io.BytesIO()
        Image.new("RGB", (640, 360), color).save(data, format="JPEG")
        uri = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
        parts = [dict(type="text", text="What color is the image? Answer with only red or blue."),
                 dict(type="image_url", image_url=dict(url=uri))]
        reply, _ = trial.single(f"image_{i}", request(trial.model, parts, 8, seed + i), logprobs=True)
        if reply["content"].strip().lower().rstrip(".") != color:
            raise AssertionError("incorrect image answer")


def decode(trial, seed):
    for i, task in enumerate((TASKS[0], TASKS[6])):
        trial.single(f"decode_{i}", request(trial.model, task, 384, seed + i))


SUITES = {fn.__name__: fn for fn in (short, cache, structured, batch, agent, vision, decode)}


def run(binary, config, suites, scheduler, arms, rounds, seed, reference=None):
    expected = Reference(reference)
    with profiles(binary, config) as (start, spill, advance):
        for i in range(rounds):
            for name in suites:
                for index, flags in (reversed(list(enumerate(arms))) if i % 2 else enumerate(arms)):
                    profile = dict(scheduler, **flags)
                    if name == "cache":
                        profile["park"] = False
                    url = start(profile)
                    check_server(url)
                    trial = Trial(url, f"{i}.{index}", expected)
                    if name == "cache":
                        req, cold = cache(trial, spill, seed)
                        advance()
                        trial.url = start(dict(profile, reopen_l3=True))
                        check_server(trial.url, reopen=True)
                        disk, data = trial.single("nvme", req, logprobs=True)
                        if signature(disk) != signature(cold) or not data["l3_hits"]:
                            raise AssertionError("NVMe restore failed or changed output")
                    else:
                        SUITES[name](trial, seed)
                    advance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/prefill_trials"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="JSONL from a known-good trial")
    parser.add_argument("--suite", nargs="+", choices=SUITES, default=SUITES)
    parser.add_argument("--scheduler", required=True, type=json.loads,
                        help="Base scheduler JSON with idle, decoding and steps from the serving config")
    parser.add_argument("--arm", action="append", type=json.loads, help="Trial profile overrides")
    parser.add_argument("--rounds", default=1, type=int)
    parser.add_argument("--seed", default=7100, type=int)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("need at least one round")
    run(args.binary, args.config, args.suite, args.scheduler, args.arm or [{}], args.rounds,
        args.seed, args.reference)
