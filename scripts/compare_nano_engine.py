#!/usr/bin/env python3
"""Compare optional Nano execution paths against an independent loopback binary."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import time

from compare_nano_load import BASE, check_streams, digest, stream_group, workloads
from compare_prefill import body, check_cache, complete, profiles, status
from verify_and_bench import http_json


SCHEDULER = dict(BASE, decoding=128, steps=2)
OFF = dict(adaptive_mtp=False, gpu_sampling=False, batch_mode=0, quads=False,
           tiled_vision=False, graphs=False)
COUNTERS = ("nemo_sample_rows", "nemo_sample_fallbacks", "nemo_logits_d2h_bytes",
            "nemo_pipelined_pairs", "nemo_graph_captures", "nemo_graph_replays",
            "prefill_sweeps", "gdn_d2h_bytes", "kv_d2h_bytes")


def batch(url, model, name):
    n, kind, tokens = {
        "sample": (1, "seeded", 72), "open": (1, "seeded", 48),
        "pair": (2, "seeded", 48), "three": (3, "greedy", 48),
        "predict": (2, "count", 48), "blend": (8, "blend", 24),
        "greedy": (1, "greedy", 80),
    }[name]
    requests = workloads(model, n, kind, tokens, 851)
    if name == "open":
        requests[0].update(top_k=0, top_p=1.0, temperature=.8)
    with ThreadPoolExecutor(n) as pool:
        streams = [f.result() for f in stream_group(pool, url, requests)]
    result, overlap = check_streams(streams, tokens)
    wall = (max(s["t_start"] + s["total_ms"] / 1000 for s in streams)
            - min(s["t_start"] for s in streams)) * 1000
    return result, dict(ms=round(wall, 2), concurrent=overlap, tokens=tokens * n), n


def picture(url, model, size):
    from PIL import Image
    image = Image.new("RGB", size, "red")
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=92)
    uri = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    parts = [{"type": "text", "text": "Which color is this? Reply only red or blue."},
             {"type": "image_url", "image_url": {"url": uri}}]
    payload = body(model, parts, 8)
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(complete, url, payload)
        observed = False
        while not job.done():
            observed |= bool(status(url)["vision"].get("encoding"))
            time.sleep(.025)
        result, usage = job.result()
    if result[0].strip().lower().rstrip(".") != "red" or usage["cached"]:
        raise AssertionError("incorrect picture or warm input")
    return result, dict(usage, encoding=observed), 1


def compare_case(start, advance, name, profile, label, expected):
    url = start(profile)
    before = status(url)
    model = before["model_id"]
    if (before["total_requests_submitted"] or before["max_active_slots"] != 8
            or before["cache"]["l3_nvme"]["entries"]
            or http_json(url, "/health", timeout=5)[0]["max_context"] != 1048576):
        raise AssertionError("need a fresh eight-slot engine and full context")
    if name in ("cold", "varied"):
        filler = " green" * 2304 if name == "cold" else "".join(
            f"Record {i}: rail, river, tree and stone.\n" for i in range(195))
        req = body(model, filler + "\nPrint only the number 713.", 6)
        answer, report = complete(url, req)
        count = 1
        if report["cached"] or report["tokens"] < 2048:
            raise AssertionError("expected cold, chunked input")
    elif name.startswith("image"):
        answer, report, count = picture(url, model, {"image": (320, 240), "image2": (640, 360),
                                                      "image3": (1280, 720)}[name])
    else:
        answer, report, count = batch(url, model, name)
    after = check_cache(url, before, count)
    for k in COUNTERS:
        report[k] = after["backend"].get(k, 0) - before["backend"].get(k, 0)
    for k in ("drafted_tokens", "accepted_tokens", "nano_target_only_steps"):
        report[k] = after["spec"][k]
    key = digest(answer)
    ok = expected.setdefault(name, key) == key
    print(json.dumps(dict(case=name, arm=label, parity=ok, digest=key, **report)), flush=True)
    advance()
    return ok


def compare(binary, reference, config, rounds, large=False):
    expected = {}
    controls = {
        "sample": [("sampling", dict(gpu_sampling=True)), ("adaptive", dict(adaptive_mtp=True)),
                   ("both", dict(gpu_sampling=True, adaptive_mtp=True))],
        "open": [("sampling", dict(gpu_sampling=True))],
        "pair": [("sampling", dict(gpu_sampling=True)), ("combined", dict(gpu_sampling=True, batch_mode=1)),
                 ("pipeline", dict(gpu_sampling=True, batch_mode=2))],
        "three": [("combined", dict(batch_mode=1)), ("pipeline", dict(batch_mode=2))],
        "predict": [("combined", dict(batch_mode=1)), ("pipeline", dict(batch_mode=2))],
        "blend": [("sampling", dict(gpu_sampling=True))],
        "cold": [("quad", dict(quads=True))],
        "varied": [("quad", dict(quads=True))],
        "image": [("tiled", dict(tiled_vision=True))],
        "image2": [("tiled", dict(tiled_vision=True))],
        "greedy": [("adaptive", dict(adaptive_mtp=True)), ("graphs", dict(graphs=True))],
    }
    if large:
        controls["image3"] = [("tiled", dict(tiled_vision=True))]
    with profiles(reference, config) as (start, _, advance):
        for name in controls:
            compare_case(start, advance, name, SCHEDULER, "reference", expected)
    ok = True
    with profiles(binary, config) as (start, _, advance):
        for name, variants in controls.items():
            arms = [("off", {})] + variants
            for i in range(rounds):
                for label, flags in (reversed(arms) if i % 2 else arms):
                    opt = SCHEDULER | OFF | flags
                    ok &= compare_case(start, advance, name, opt, label, expected)
    if not ok:
        raise AssertionError("output, finish reason, usage or top-five logprobs changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/prefill_trials"))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("need positive rounds")
    compare(args.binary, args.reference, args.config, args.rounds, args.large)
