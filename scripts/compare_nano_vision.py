#!/usr/bin/env python3
"""Compare native Nano vision releases on a dedicated two-device loopback server."""
import argparse
import base64
import io
import json
from pathlib import Path
import time

from compare_nano_defaults import check_server, counters
from compare_nano_engine import SCHEDULER
from compare_nano_hardware import concurrent_image, integrate, power
from compare_nano_load import digest
from compare_nano_q8 import order
from compare_prefill import body, check_cache, profiles
from nano_hardware import probe
from verify_and_bench import http_json


def fixture(model, width, height):
    from PIL import Image, ImageDraw
    color = "blue" if width == 320 else "red"
    picture = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(picture)
    # Regular high-frequency marks and a contrasting corner exercise
    # nonuniform features at row, patch and matrix tile boundaries.
    for y in range(0, height, 37):
        draw.line((0, y, width - 1, y+5), fill="white", width=1)
    draw.rectangle((0, 0, width // 8, height // 8), fill="black")
    buf = io.BytesIO()
    picture.save(buf, format="JPEG", quality=92)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    req = body(model, [{"type": "text", "text": "Which color covers most of the picture? Reply only red or blue."},
                       {"type": "image_url", "image_url": {"url": url}}], 8)
    return dict(req, logprobs=True, top_logprobs=5), color


def image_result(url, payload, expected):
    result, ms = http_json(url, "/v1/chat/completions", payload, timeout=300)
    choice = result["choices"][0]
    content = choice["message"]["content"]
    if content.strip().lower().rstrip(".") != expected:
        raise AssertionError("incorrect dominant color")
    usage = result["usage"]
    probs = choice["logprobs"]["content"]
    if not probs or not all(len(p["top_logprobs"]) == 5 for p in probs):
        raise AssertionError("missing image logprobs")
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    return (content, choice["finish_reason"], probs, usage["completion_tokens"], usage["prompt_tokens"]), ms, cached


def schedule(suite):
    if suite == "large":
        return [(1540, 1540, False)]
    if suite == "concurrent":
        return [(640, 360, True), (1280, 720, True)]
    return [(320, 240, False), (640, 360, False), (1280, 720, False)]


def run(args):
    known = {}
    cards = probe(args.probe)
    binaries = dict(reference=args.reference, candidate=args.candidate)
    for iteration, arm in order(binaries, args.rounds):
        with profiles(binaries[arm], args.config) as (start, _, advance):
            for suite in args.suite:
                for width, height, concurrent in schedule(suite):
                    url = start(SCHEDULER)
                    before = check_server(url)
                    model = before["model_id"]
                    if not concurrent:
                        payload, color = fixture(model, width, height)
                    with power(cards) as samples:
                        t = time.time()
                        if concurrent:
                            result, report, count = concurrent_image(
                                url, model, width, 1.0 if width == 640 else 3.0)
                            if report["before_encoded"] < 1:
                                raise AssertionError("no concurrent text progress")
                        else:
                            result, ms, cached = image_result(url, payload, color)
                            if cached:
                                raise AssertionError("unexpected warm image")
                            report, count = dict(image_ms=ms, prompt=result[-1]), 1
                        end = time.time()
                    after = check_cache(url, before, count)
                    data = counters(before, after)
                    timing = after["backend"]["nemo_timings"]
                    if (any(s["pending"] or s["skipped"] for s in timing)
                            or timing[0]["vision"]["count"] != 1
                            or after["vision"]["encoding"] or not after["vision"]["loaded"]):
                        raise AssertionError("incomplete or missing encoder measurement")
                    if not concurrent:
                        repeat, warm_ms, reused = image_result(url, payload, color)
                        final = check_cache(url, before, 2)
                        if (repeat != result or not reused
                                or final["backend"]["nemo_timings"][0]["vision"]["count"] != 1):
                            raise AssertionError("image cache or top-five parity mismatch")
                        report.update(reused=reused, warm_ms=warm_ms)
                    key = (width, height, concurrent)
                    signature = digest(result)
                    if known.setdefault(key, signature) != signature:
                        raise AssertionError(f"vision parity mismatch at {key}, {arm}/{iteration}")
                    print(json.dumps(dict(width=width, height=height, concurrent=concurrent,
                                          arm=arm, iteration=iteration, digest=signature,
                                          joules=integrate(samples), samples=len(samples), start=t,
                                          end=end, **report, **data)), flush=True)
                    advance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "reference", "candidate", "probe"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--suite", nargs="+", choices=("image", "large", "concurrent"), default=["image"])
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    run(args)
