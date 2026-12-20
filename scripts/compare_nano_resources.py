#!/usr/bin/env python3
"""Measure short arrivals, L3 admission and stage transfers on private loopback profiles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

from compare_nano_defaults import check_server, counters
from compare_nano_engine import SCHEDULER
from compare_nano_hardware import power, integrate
from compare_nano_inference import graph_trial
from compare_nano_load import decode, digest, overlap_trial, signature
from compare_nano_q8 import tools
from compare_prefill import body, check_cache, complete, profiles, status
from nano_hardware import probe
from verify_and_bench import http_json, http_stream_chat


def arms(suite):
    if suite in ("cache", "dialogue", "warmchat", "raw"):
        return [(str(v), dict(short_us_per_mib=v)) for v in (0, 2000, 4000, 8000)]
    if suite == "arrival":
        return [("reference", {}), ("512", dict(idle=512)), ("1024", dict(idle=1024)),
                ("yield", dict(yield_prefill=True))]
    if suite in ("late", "burst", "control"):
        return [("reference", {}), ("yield", dict(yield_prefill=True))]
    return [("direct", {}), ("buffered", dict(async_link=True))]


def schedule(suite, rounds, capped=False, link_min_rows=1, combined=False):
    cases = {"control": ["cold", "overlap"], "link": ["cold", "solo", "three", "eight", "overlap"],
             "late": ["late-450", "late-1350"], "burst": ["burst-3", "burst-7"]}
    options = arms(suite)
    for name in cases.get(suite, [suite]):
        for i in range(rounds):
            for label, opts in (options if i % 2 == 0 else reversed(options)):
                profile = dict(SCHEDULER, short_prefill_first=True, timings=True,
                               yield_prefill=False, short_us_per_mib=0, async_link=False)
                profile.update(opts)
                if capped and profile["short_us_per_mib"]:
                    if profile["short_us_per_mib"] != 8000:
                        continue
                    profile["short_max_tokens"] = 63
                if name == "cold":
                    profile["mtp"] = 2
                if combined and profile["async_link"]:
                    profile.update(short_us_per_mib=8000, short_max_tokens=63, yield_prefill=True)
                    label = "combined"
                if profile["async_link"]:
                    profile["link_min_rows"] = link_min_rows
                yield name, i, label, profile


def process_usage():
    # The trial server is the sole child of this driver between profiles.
    pid, = Path("/proc/thread-self/children").read_text().split()
    proc = Path("/proc") / pid
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    cpu_ms = (int(fields[11]) + int(fields[12])) * 1000 / os.sysconf("SC_CLK_TCK")
    rss = int((proc / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return cpu_ms, rss


def window(cards, fn, power_interval=.05):
    with power(cards, power_interval) as samples:
        cpu, rss = process_usage()
        start = time.time()
        result = fn()
        end = time.time()
        cpu_end, rss_end = process_usage()
    return result, dict(start=start, end=end, elapsed_ms=(end-start)*1000,
                        cpu_ms=cpu_end-cpu, rss_start=rss, rss_end=rss_end,
                        joules=integrate(samples), samples=len(samples))


def report(before, after):
    data = counters(before, after)
    for k in ("nemo_prefill_yields", "stage_link_transfers"):
        data[k] = after["backend"][k] - before["backend"][k]
    data["buffered"] = (after["backend"]["nemo_buffered_transfers"]
                        - before["backend"]["nemo_buffered_transfers"])
    for i, t in enumerate(after["backend"]["nemo_timings"]):
        if t["pending"] or t["skipped"]:
            raise AssertionError("incomplete timing records")
        for k in ("link_bytes", "host_wait_us"):
            data[f"s{i}_{k}"] = t[k] - before["backend"]["nemo_timings"][i][k]
    data["generated"] = after["total_tokens_generated"] - before["total_tokens_generated"]
    data["published"] = after["cache"]["l3_nvme"]["published_bytes"]
    return data


def arrival(url, before, name):
    model = before["model_id"]
    delay = int(name.split("-")[1]) if name.startswith("late-") else 80
    n = int(name.split("-")[1]) if name.startswith("burst-") else 1
    long = body(model, "Read this list:" + " green" * 2304 + "\nReply only with the number 713.", 8)
    short = [body(model, f"What is {i+4} plus 5? Answer with the number alone.", 6) for i in range(n)]
    with ThreadPoolExecutor(n+1) as pool:
        future = pool.submit(complete, url, long)
        deadline = time.monotonic() + 5
        while not status(url)["active_sequences"]:
            if future.done() or time.monotonic() >= deadline:
                raise AssertionError("no leading prefill")
            time.sleep(.005)
        time.sleep(delay / 1000)
        if future.done():
            raise AssertionError("late submission")
        streams = list(pool.map(lambda q: http_stream_chat(url, q, 30), short))
        answer, usage = future.result()
    if usage["cached"] or usage["tokens"] < 2048:
        raise AssertionError("need a cold long prompt")
    if [x["content"].strip() for x in streams] != [str(i+9) for i in range(n)]:
        raise AssertionError("incorrect short answer")
    return [answer, list(map(signature, streams))], dict(
        long_ms=usage["ms"], short_ms=[s["ttft_ms"] for s in streams], prompt=usage["tokens"]), n+1


def raw_request(url, model, i, phase):
    # Twin prefixes per length. Only the even member gets a second use in RAM.
    length = (32, 48, 64, 80, 96, 128)[i // 2]
    tokens = [3000 + i] + [1200 + j % 17 for j in range(length - 1)]
    if phase != "cold":
        tokens += [4000 if phase == "memory" else 4001] * 8
    payload = dict(model=model, prompt=tokens, max_tokens=1, temperature=0, logprobs=5)
    result, ms = http_json(url, "/v1/completions", payload, timeout=30)
    usage = result["usage"]
    if usage["prompt_tokens"] != len(tokens) or not result["choices"][0]["logprobs"]:
        raise AssertionError("incorrect raw prefix or missing logprobs")
    return result["choices"], dict(tokens=len(tokens), ms=ms,
                                  cached=usage["prompt_tokens_details"]["cached_tokens"])


def cache_trial(start, advance, profile, cards, suite):
    # Unique first words prevent a common radix fork in the cold batch.
    tags = "Red Gold Blue Silver White Black Brown Violet Yellow Green Orange Indigo".split()
    lengths = [0, 3, 7, 11, 16, 20, 26, 34, 52, 88, 160, 272]
    url = start(profile)
    before = check_server(url)
    requests = [body(before["model_id"], tag + " green" * n + "\nReturn only 713.", 6)
                for tag, n in zip(tags, lengths)]
    outputs, phases = [], {}
    if suite in ("raw", "warmchat"):
        graph_trial(url, before, 2304, 72)
        before = status(url)
    dialogue = suite == "dialogue"
    for phase, indices in (("cold", range(12)), ("memory", [0, 3, 6, 9]),
                           ("restart", [0, 1, 3, 4, 6, 7, 9, 10])):
        if suite == "raw":
            indices = range(0, 12, 2) if phase == "memory" else range(12)
        if phase == "restart":
            advance()
            url = start(dict(profile, reopen_l3=True))
            before = check_server(url, reopen=True)
        def batch():
            usages = []
            for i in indices:
                if suite == "raw":
                    answer, usage = raw_request(url, before["model_id"], i, phase)
                    outputs.append(answer)
                    usages.append(usage)
                    continue
                req = requests[i]
                if dialogue and phase != "cold":
                    follow = "Repeat the code." if phase == "memory" else "Which number was given?"
                    req = dict(req, messages=req["messages"] + [
                        dict(role="assistant", content=outputs[i][0]), dict(role="user", content=follow)])
                answer, usage = complete(url, req)
                if phase == "cold":
                    if usage["cached"]:
                        raise AssertionError("unexpected cold reuse")
                    outputs.append(answer)
                elif dialogue:
                    outputs.append(answer)
                elif answer != outputs[i]:
                    raise AssertionError("cache changed content, logprobs or finish reason")
                usages.append(usage)
            return usages, check_cache(url, before, len(indices))
        (usage, after), costs = window(cards, batch)
        stats = after["cache"]["l3_short"]
        if (stats["promotion_errors"] or stats["min_us_per_mib"] != profile["short_us_per_mib"]
                or stats.get("max_tokens") != profile.get("short_max_tokens")):
            raise AssertionError("admission mismatch or promotion failure")
        phases[phase] = dict(usage=usage, short=stats, **costs, **report(before, after))
        before = after
    return outputs, phases


def measure(url, before, name, profile):
    if name == "cold":
        ans, data = graph_trial(url, before, 2304, 72)
        count = 1
    elif name in ("solo", "three", "eight"):
        count = dict(solo=1, three=3, eight=8)[name]
        ans, data = decode(url, before, profile, count, "blend", 72, 851)
    elif name == "tools":
        ans, data = tools(url, before)
        count = 2
    elif name == "overlap":
        ans, data = overlap_trial(url, before, profile, 2304, 80, 851)
        count = 6
    else:
        ans, data, count = arrival(url, before, name)
    after = check_cache(url, before, count)
    data.update(report(before, after))
    if not profile["async_link"] and data["buffered"]:
        raise AssertionError("unexpected buffered transfer")
    if profile["async_link"] and profile["link_min_rows"] == 1:
        if data["stage_link_transfers"] != data["buffered"]:
            raise AssertionError("expected buffering for all transfers")
    # A busy 128-token sweep can split into several device batches below the threshold.
    if name in ("tools", "cold") and profile["async_link"] and not data["buffered"]:
        raise AssertionError("missing buffered prefill")
    if "short_ms" in data and name != "overlap":
        if bool(data["nemo_prefill_yields"]) != profile["yield_prefill"]:
            raise AssertionError("unexpected prefill yield count")
    return ans, data


def run(args):
    cards = probe(args.probe)
    expected = {}
    with profiles(args.binary, args.config) as (start, _, advance):
        for suite in args.suite:
            for name, iteration, label, profile in schedule(
                    suite, args.rounds, args.capped, args.link_min_rows, args.combined):
                if suite in ("cache", "dialogue", "warmchat", "raw"):
                    answer, data = cache_trial(start, advance, profile, cards, suite)
                else:
                    url = start(profile)
                    before = check_server(url)
                    (answer, data), costs = window(cards, lambda: measure(url, before, name, profile))
                    data.update(costs)
                key = digest(answer)
                if key != expected.setdefault(name, key):
                    raise AssertionError(f"parity mismatch in {name}/{label}/{iteration}")
                print(json.dumps(dict(case=name, arm=label, iteration=iteration, digest=key, **data)), flush=True)
                advance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--capped", action="store_true", help="compare zero with 8000 limited to 63 tokens")
    parser.add_argument("--link-min-rows", type=int, default=1)
    parser.add_argument("--combined", action="store_true", help="add yield and bounded admission to link arms")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--suite", nargs="+", required=True,
                        choices=["control", "arrival", "late", "burst", "cache", "dialogue", "raw", "warmchat", "link", "overlap", "tools"],
                        help="only tools enables thinking on the two synthetic turns")
    options = parser.parse_args()
    if options.rounds < 1:
        parser.error("rounds must be positive")
    run(options)
