#!/usr/bin/env python3
"""Measure Nano verification, mixed scheduling and graph reuse on isolated loopback engines."""
import argparse
import json
from pathlib import Path
from compare_nano_engine import SCHEDULER
from compare_nano_hardware import integrate, power
from compare_nano_load import decode, digest, metrics, overlap_trial, signature
from compare_prefill import body, check_cache, profiles, status
from nano_hardware import probe
from verify_and_bench import http_json, http_stream_chat


BASE = dict(SCHEDULER, batch_mode=2, adaptive_mtp=True, gpu_sampling=True,
            graphs=False, quads=True, timings=True, short_prefill_first=False)


def schedule(suite, rounds):
    if suite in ("pipeline", "auto"):
        modes = (2, 1 if suite == "pipeline" else 3)
        for n in (2, 3):
            for kind in ("greedy", "seeded", "blend", "count_seeded"):
                for i in range(rounds):
                    for mode in (reversed(modes) if i % 2 else modes):
                        yield (n, kind), i, dict(BASE, batch_mode=mode)
    elif suite in ("scheduler", "short"):
        for n, delay in ((3, 20), (3, 80), (3, 220), (4, 80)):
            arms = ([BASE, dict(BASE, short_prefill_first=True)] if suite == "short" else
                    [BASE, dict(BASE, steps=1, mixed=True), dict(BASE, decoding=64, steps=1)])
            for i in range(rounds):
                for profile in (reversed(arms) if i % 2 else arms):
                    yield (n, delay), i, profile
    elif suite in ("graphs", "graphs_long"):
        # The backend retains graphs across profiles. First use can include
        # capture. Later profiles start cold for KV/L2/L3 only.
        # Match output length on the two sides of the sparse threshold.
        # The long suite is separate because its cold prefills dominate wall time.
        cases = ((0, 384), (1880, 256), (2060, 384)) if suite == "graphs" else (
            (4096, 384), (16384, 384), (32768, 384))
        for words, tokens in cases:
            for i in range(rounds):
                for graphs in ((False, True) if i % 2 == 0 else (True, False)):
                    yield (words, tokens), i, dict(BASE, graphs=graphs)


def graph_trial(url, before, words, tokens):
    task = " green" * words + "\nList the integers from 1 through 900, separated by commas. Start at 1."
    stream = http_stream_chat(url, body(before["model_id"], task, tokens), 180)
    result = signature(stream)
    if result[1] != "length" or result[3] != tokens:
        raise AssertionError("incomplete graph probe")
    prompt = result[2]
    after = check_cache(url, before, 1)
    report = metrics(before, after)
    report.update(prompt=prompt, ttft_ms=round(stream["ttft_ms"], 2),
                  decode_ms=round(stream["decode_ms"], 2),
                  ms_per_token=round(stream["decode_ms"] / (tokens - 1), 3),
                  wall_ms=round(stream["total_ms"], 2))
    if words and (prompt > 2048) != (words > 2048):
        raise AssertionError("wrong side of sparse attention threshold")
    if 0 < words < 2048 and prompt + tokens <= 2048:
        raise AssertionError("no crossing of sparse attention threshold")
    if words >= 32768 and prompt <= 32768:
        raise AssertionError("sharded selector not reached")
    return result, report


def check_graph_path(enabled, data):
    captures = data["nemo_graph_captures"]
    replays = data["nemo_graph_replays"]
    capture_us = data["nemo_graph_capture_us"]
    if min(captures, replays, capture_us) < 0:
        raise AssertionError("graph counters went backwards")
    if not enabled and (captures or replays or capture_us):
        raise AssertionError("direct control used a graph")
    if enabled and not replays:
        raise AssertionError("no graph reuse during sustained decode")
    if not captures and capture_us:
        raise AssertionError("recording time without a capture")


def run(binary, config, suites, rounds, tokens=48, stream_tokens=64, seed=851, probe_binary=None):
    expected = {}
    failed = []
    cards = probe(probe_binary) if probe_binary else []
    with profiles(binary, config) as (start, _, advance):
        for suite in suites:
            for case, iteration, profile in schedule(suite, rounds):
                url = start(profile)
                before = status(url)
                if (before["total_requests_submitted"] or before["cache"]["l3_nvme"]["entries"]
                        or before["max_active_slots"] != 8
                        or http_json(url, "/health", timeout=5)[0]["max_context"] != 1048576):
                    raise AssertionError("need a cold eight-slot engine and full context")
                with power(cards) as samples:
                    if suite in ("pipeline", "auto"):
                        answer, data = decode(url, before, profile, *case, tokens, seed)
                    elif suite in ("scheduler", "short"):
                        answer, data = overlap_trial(url, before, profile, 2112, stream_tokens, seed,
                                                     decoders=case[0], delay_ms=case[1])
                    else:
                        answer, data = graph_trial(url, before, *case)
                after = status(url)
                generated = after["total_tokens_generated"] - before["total_tokens_generated"]
                joules = integrate(samples)
                data.update(generated=generated, gpu=after["backend"]["nemo_timings"],
                            joules_per_1k=round(1000 * joules / generated, 1) if joules else None)
                for k in ("nemo_pipelined_pairs", "nemo_graph_captures", "nemo_graph_replays",
                          "nemo_graph_capture_us"):
                    data[k] = after["backend"][k] - before["backend"][k]
                if suite == "pipeline" and bool(data["nemo_pipelined_pairs"]) != (profile["batch_mode"] == 2):
                    raise AssertionError("unexpected pipeline path")
                if suite == "auto" and profile["batch_mode"] == 3:
                    if case[0] == 2 and data["nemo_pipelined_pairs"]:
                        raise AssertionError("auto split a pair")
                    if case == (3, "count_seeded") and not data["nemo_pipelined_pairs"]:
                        raise AssertionError("auto never overlapped predictable triples")
                if suite in ("graphs", "graphs_long"):
                    check_graph_path(profile["graphs"], data)
                key = (suite, case[0] if suite in ("scheduler", "short") else case)
                value = digest(answer)
                ok = expected.setdefault(key, value) == value
                if not ok:
                    failed.append(key)
                print(json.dumps(dict(suite=suite, case=case, iteration=iteration, profile=profile,
                                      parity=ok, digest=value, **data)), flush=True)
                advance()
    if failed:
        raise AssertionError(f"output changed in {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/prefill_trials"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--probe", type=Path, help="bench_nemo_hardware binary for board energy sampling")
    parser.add_argument("--suite", nargs="+", choices=("pipeline", "auto", "scheduler", "short", "graphs", "graphs_long"),
                        required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--stream-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=851)
    args = parser.parse_args()
    if args.rounds < 1 or min(args.tokens, args.stream_tokens) < 2:
        parser.error("need positive rounds and at least two tokens")
    run(args.binary, args.config, args.suite, args.rounds, args.tokens, args.stream_tokens, args.seed, args.probe)
