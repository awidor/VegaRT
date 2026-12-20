#!/usr/bin/env python3
"""Alternating cold prefill trials for two or three direct Nano builds."""
import argparse
import json
from pathlib import Path
import random

from compare_nano_defaults import check_server
from compare_nano_engine import SCHEDULER
from compare_nano_load import digest, signature
from compare_nano_q8 import order, stream_stats
from compare_nano_resources import report, window
from compare_prefill import body, check_cache, profiles
from nano_hardware import probe
from verify_and_bench import http_stream_chat


def prompts():
    tail = "\nList the integers from 1 through 900, separated by commas. Start at 1."
    yield "repeat", " green" * 2304 + tail
    rng = random.Random(851)
    words = ("red brown white silver cloud stone glass rain wind north east south west "
             "bird peak river cable bridge tree house beach cat book card sky road "
             "metal map grass gate door track light night train wild gold field flat "
             "cold fast start boat small brick sun boat large garden wheel").split()
    yield "varied", "".join(" " + rng.choice(words) for _ in range(2304)) + tail


def run(args):
    binaries = {"reference": args.reference, "candidate": args.candidate}
    if args.intermediate:
        binaries["intermediate"] = args.intermediate
    cards = probe(args.probe)
    expected = {}
    for i, label in order(binaries, args.rounds):
        with profiles(binaries[label], args.config) as (start, _, advance):
            for name, text in prompts():
                url = start(dict(SCHEDULER, mtp=2))
                before = check_server(url)
                req = body(before["model_id"], text, 72)
                reply, cost = window(cards, lambda: http_stream_chat(url, req, 180), .10)
                data = report(before, check_cache(url, before, 1))
                answer = signature(reply)
                key = digest(answer)
                if (expected.setdefault(name, key) != key or answer[1] != "length"
                        or answer[2] < 2048 or answer[3] != 72 or cost["joules"] is None):
                    raise AssertionError(f"incomplete comparison in {label} {name} round {i}")
                stats = stream_stats(reply)
                stats["wall_ms"] = reply["total_ms"]
                data.update(stats)
                print(json.dumps(dict(arm=label, case=name, iteration=i, digest=key,
                                      **data, **cost), allow_nan=False), flush=True)
                advance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "reference", "candidate", "probe"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--intermediate", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    options = parser.parse_args()
    if options.rounds < 2:
        parser.error("two rounds needed to reverse the order")
    run(options)
