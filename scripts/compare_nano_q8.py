#!/usr/bin/env python3
"""Compare isolated Nano Q8 builds. Each profile starts with new cache indexes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import time
from unittest.mock import patch

from compare_nano_defaults import check_server, counters
from compare_nano_engine import SCHEDULER
from compare_nano_hardware import integrate, power
from compare_nano_inference import graph_trial
from compare_nano_load import digest, overlap_trial, signature
from compare_prefill import body, check_cache, complete, profiles, status
from nano_hardware import probe
import verify_and_bench as verify


def cases(suites):
    if "fixed" in suites:
        yield "prefill", dict(SCHEDULER, mtp=2)
        for depth in (1, 2, 3, 0):
            yield f"depth-{depth}", dict(SCHEDULER, mtp=depth)
    if "tools" in suites:
        yield "tools", dict(SCHEDULER)
    if "mixed" in suites:
        for slots in range(2, 9):
            yield f"mixed-{slots}", dict(SCHEDULER)


def stream_stats(stream):
    usage = stream["usage"]
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ms = stream["decode_ms"]
    timed = verify.has_decode_timing(dict(stream, completion_tokens=output, tool_calls=len(stream["tool_calls"])))
    return dict(prompt=prompt, cached=cached, output=output, ttft_ms=stream["ttft_ms"],
                prefill_tok_s=1000 * (prompt - cached) / stream["ttft_ms"],
                decode_tok_s=1000 * (output - 1) / ms if timed else None,
                itl_ms=ms / (output - 1) if timed else None,
                longest_chunk_gap_ms=max(stream["chunk_gaps_ms"], default=None) if timed else None,
                first_chunk_gap_ms=stream["chunk_gaps_ms"][0] if timed and stream["chunk_gaps_ms"] else None,
                steady_chunk_gap_ms=max(stream["chunk_gaps_ms"][4:], default=None) if timed else None)


def tools(url, before, detailed=False):
    responses, turns = [], []
    original = verify.http_stream_chat

    def capture(*args, **kwargs):
        initial = status(url) if detailed else None
        result = original(*args, **kwargs)
        turn = stream_stats(result)
        if detailed:
            # Wait for the actor to publish the final decode counter. L3
            # persistence may still be active and must not delay the next turn.
            expected = initial['total_tokens_generated'] + turn['output']
            deadline = time.monotonic() + 3
            finished = status(url)
            while finished['total_tokens_generated'] < expected and time.monotonic() < deadline:
                time.sleep(.005)
                finished = status(url)
            if finished['total_tokens_generated'] != expected:
                raise AssertionError('turn token counters did not settle')
            turn['counters'] = counters(initial, finished)
            for k in ('rollbacks', 'backoff_skips', 'mode_transitions'):
                turn['counters'][k] = finished['spec'][k] - initial['spec'][k]
            for k in ('draft_passes', 'cold_tap_drafts', 'warm_tap_drafts'):
                turn['counters'][k] = finished['backend'][k] - initial['backend'][k]
            def delta(after, before):
                if isinstance(after, dict):
                    return {k: delta(v, before.get(k, {} if isinstance(v, dict) else 0))
                            for k, v in after.items()}
                if isinstance(after, list):
                    return [delta(v, before[i] if isinstance(before, list) and i < len(before) else {})
                            for i, v in enumerate(after)]
                if isinstance(after, bool):
                    return after
                return after - before if isinstance(after, (int, float)) else after
            if 'nano_mtp_costs' in finished['spec']:
                turn['mtp_costs'] = delta(finished['spec']['nano_mtp_costs'], initial['spec']['nano_mtp_costs'])
            turn['interval'] = [result['t_start'], result['t_first'], result['t_start'] + result['total_ms']/1000]
        turns.append(turn)
        responses.append((result["content"], result["reasoning"], result["finish_reason"],
                          [call["function"] for call in result["tool_calls"]],
                          turns[-1]["output"], turns[-1]["prompt"], turns[-1]["cached"]))
        return result

    with patch.object(verify, "http_stream_chat", capture), redirect_stdout(io.StringIO()):
        verify.run_agentic_workload_gate(
            url, before["model_id"], min_turns=2, max_turns=2, target_prompt_tokens=16385,
            max_tokens=1024, small_tools=True, system_tag="source fixture:" + " green" * 16500)
    if len(turns) != 2 or turns[0]["cached"] or turns[1]["cached"] <= 16384:
        raise AssertionError("expected cold followed by a >16k cache hit")
    return responses, dict(turns=turns)


def two_slots(url, before):
    model = before["model_id"]
    cold = body(model, "Read this list:" + " green" * 2304 + "\nReply only with the number 713.", 8)
    short = body(model, "What is 4 plus 5? Answer with the number alone.", 6)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(complete, url, cold)
        deadline = time.monotonic() + 5
        while not status(url)["active_sequences"]:
            if future.done() or time.monotonic() > deadline:
                raise AssertionError("long request did not start")
            time.sleep(.005)
        time.sleep(.080)
        if future.done():
            raise AssertionError("long prefill finished before short arrival")
        small = verify.http_stream_chat(url, short, 30)
        answer, usage = future.result()
    if usage["cached"] or usage["tokens"] < 2048 or small["content"].strip() != "9":
        raise AssertionError("unexpected short answer or cache state")
    return [answer, signature(small)], dict(short_ms=small["ttft_ms"], cold=usage)


def measure(name, url, before, profile):
    if name == "tools":
        return tools(url, before)
    if name == "mixed-2":
        return two_slots(url, before)
    if name.startswith("mixed-"):
        return overlap_trial(url, before, profile, 2304, 80, 851, decoders=int(name[-1]) - 2)
    words = 2304 if name == "prefill" else 0
    answer, data = graph_trial(url, before, words, 72)
    if data["prompt"] != words + 37:
        raise AssertionError("different tokenizer or prompt template")
    data.update(new_tokens_per_ttft_s=1000 * data["prompt"] / data["ttft_ms"],
                decode_tok_s=71000 / data["decode_ms"])
    return answer, data


def request_count(name):
    if name in ("tools", "mixed-2"):
        return 2
    if name.startswith("mixed-"):
        # Leading decoders, long prompt, short arrival and a warm replay.
        return int(name.split("-")[1]) + 1
    return 1


def order(binaries, rounds):
    for i in range(rounds):
        for label in (list(binaries) if i % 2 == 0 else list(reversed(binaries))):
            yield i, label


def run(args):
    binaries = {"reference": args.reference}
    if args.candidate:
        binaries["candidate"] = args.candidate
    cards = probe(args.probe) if args.probe else []
    expected = {}
    for i, label in order(binaries, args.rounds):
        with profiles(binaries[label], args.config) as (start, _, advance):
            for name, profile in cases(args.suite):
                url = start(profile)
                before = check_server(url)
                with power(cards) as samples:
                    answer, data = measure(name, url, before, profile)
                after = check_cache(url, before, request_count(name))
                data.update(counters(before, after))
                stages = after["backend"]["nemo_timings"]
                if len(stages) != 2 or any(s["pending"] or s["skipped"] for s in stages):
                    raise AssertionError("incomplete GPU timing intervals")
                generated = after["total_tokens_generated"] - before["total_tokens_generated"]
                joules = integrate(samples)
                data.update(generated=generated, joules=joules,
                            joules_per_1k=1000 * joules / generated if joules and generated else None,
                            samples=len(samples))
                key = digest(answer)
                if expected.setdefault(name, key) != key:
                    raise AssertionError(f"output mismatch in {label} {name} round {i}")
                print(json.dumps(dict(arm=label, case=name, iteration=i, digest=key, **data)), flush=True)
                advance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--suite", nargs="+", choices=("fixed", "mixed", "tools"), default=["fixed"],
                        help="tools explicitly enables thinking for the two synthetic turns")
    options = parser.parse_args()
    if options.rounds < 1:
        parser.error("--rounds must be positive")
    run(options)
