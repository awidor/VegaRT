#!/usr/bin/env python3
"""Measure isolated Nano streams, vision concurrency and transfer overlap."""
import argparse
import base64
import concurrent.futures
import contextlib
import io
import json
from pathlib import Path
import socket
import threading
import time
from urllib.parse import urlparse

from compare_nano_engine import SCHEDULER, batch
from compare_nano_load import digest
from compare_prefill import body, check_cache, complete, profiles, status, wait_idle
from nano_hardware import probe
from verify_and_bench import http_stream_chat


def integrate(samples):
    """Trapezoid integral of combined board power in watts over monotonic seconds."""
    if len(samples) < 2:
        return None
    return sum((p + q) * (b - a) * .5 for (a, p), (b, q) in zip(samples, samples[1:]))


@contextlib.contextmanager
def power(cards, interval=.05):
    files = []
    for c in cards:
        path = Path("/sys/bus/pci/devices") / c["pci"].lower()
        match = list(path.glob("hwmon/hwmon*/power1_input"))
        if len(match) == 1:
            files.append(match[0])
    samples = []
    if len(files) != 2:
        yield samples
        return
    stop = threading.Event()

    def sample():
        while True:
            watts = sum(int(p.read_text()) for p in files) * 1e-6
            samples.append((time.monotonic(), watts))
            if stop.is_set():
                break
            stop.wait(interval)

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        future = pool.submit(sample)
        try:
            yield samples
        finally:
            stop.set()
            future.result()


def jpeg(model, width, tag):
    from PIL import Image
    image = Image.new("RGB", (width, width * 9 // 16), "red")
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=tag)
    uri = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return body(model, [{"type": "text", "text": "Which color is this? Reply only red or blue."},
                        {"type": "image_url", "image_url": {"url": uri}}], 8)


def concurrent_image(url, model, width, duration):
    """Launch at three fixed offsets relative to the reference encoder duration."""
    payload = jpeg(model, width, 92)
    questions = [body(model, f"Return only the integer sum of {i} and 5.", 8) for i in (4, 6, 8)]
    clock = time.perf_counter

    def request(q, offset):
        time.sleep(max(0, begin + offset - clock()))
        result = http_stream_chat(url, q, 75)
        return (result["content"], result["finish_reason"], result["usage"]["completion_tokens"],
                round(result["ttft_ms"], 2), round((clock() - begin) * 1000, 2))

    def image_job():
        result, usage = complete(url, payload)
        return result, usage, clock()

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        begin = clock()
        image = pool.submit(image_job)
        deadline = begin + 10
        while not status(url)["vision"].get("encoding"):
            if image.done() or clock() >= deadline:
                raise AssertionError("image did not start")
            time.sleep(.005)
        first = clock()
        offsets = [.05, .45 * duration, .80 * duration]
        prompts = [pool.submit(request, q, t) for q, t in zip(questions, offsets)]
        while status(url)["vision"].get("encoding"):
            if clock() - begin > 75:
                raise AssertionError("image did not finish")
            time.sleep(.01)
        encoded = clock()
        answer, usage, end = image.result()
        results = [f.result() for f in prompts]
    if answer[0].strip().lower().rstrip(".") != "red" or usage["cached"]:
        raise AssertionError("incorrect or warm image")
    if [v[0].strip() for v in results] != ["9", "11", "13"]:
        raise AssertionError("incorrect short answer")
    return [answer, [r[:3] for r in results]], dict(
        image_ms=usage["ms"], encoding_ms=round((encoded - first) * 1000, 2),
        ttft_ms=[r[3] for r in results], end_ms=[r[4] for r in results],
        before_encoded=sum(r[4] < 1000 * (encoded - begin) for r in results),
        before_image=sum(r[4] < 1000 * (end - begin) for r in results)), 4


def abort(url, model):
    """Drop the client during an uncached encode. Confirm scratch reuse on a fresh image."""
    payload = json.dumps(jpeg(model, 640, 81)).encode()
    parsed = urlparse(url)
    if parsed.hostname != "127.0.0.1":
        raise ValueError("only the child loopback server is supported")
    with socket.create_connection((parsed.hostname, parsed.port), timeout=5) as conn:
        conn.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                     + f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
        until = time.monotonic() + 4
        while not status(url)["vision"]["encoding"]:
            if time.monotonic() > until:
                raise AssertionError("missing encoder lease")
            time.sleep(.005)
    start = time.monotonic()
    wait_idle(url)
    elapsed = (time.monotonic() - start) * 1000
    answer, usage = complete(url, jpeg(model, 640, 92))
    wait_idle(url)
    if answer[0].strip().lower().rstrip(".") != "red" or usage["cached"]:
        raise AssertionError("incorrect output after disconnect")
    return answer, round(elapsed, 2)


def text(url, model, name):
    if name == "prefill":
        req = body(model, "Read this:" + " green" * 2304 + " Answer only with 713.", 6)
        answer, usage = complete(url, req)
        if usage["tokens"] < 2048 or usage["cached"]:
            raise AssertionError("expected cold chunked prompt")
        return answer, usage, 1
    return batch(url, model, name)


def run(binary, reference, config, probe_binary, rounds=2, width=640):
    cards = probe(probe_binary, mask=True)
    print("DEVICES", json.dumps(cards), flush=True)
    expected = {}
    base = dict(SCHEDULER)
    with profiles(reference, config) as (start, _, advance):
        for name in ("prefill", "sample", "three", "blend", "image"):
            url = start(base)
            model = status(url)["model_id"]
            if name == "image":
                payload = jpeg(model, width, 92)
                answer, usage = complete(url, payload)
                duration = usage["ms"] / 1000
                expected["pixels"] = digest(answer)
            else:
                answer, usage, _ = text(url, model, name)
            expected[name] = digest(answer)
            print("REF", name, expected[name], json.dumps(usage), flush=True)
            wait_idle(url)
            advance()
    defaults = dict(base, timings=False, async_link=False, parallel_vision=False, vision_cus=0)
    with profiles(binary, config) as (start, _, advance):
        for name in ("prefill", "sample", "three", "blend", "image"):
            if name == "image":
                variants = [("serial", {}), ("parallel", dict(parallel_vision=True))]
                if cards[0]["mask48"] == 1:
                    variants.append(("mask48", dict(parallel_vision=True, vision_cus=48)))
            else:
                variants = [("off", {}), ("timed", dict(timings=True)),
                            ("link", dict(async_link=True)), ("link_timed", dict(async_link=True, timings=True))]
            for i in range(rounds):
                for label, opts in (reversed(variants) if i % 2 else variants):
                    p = defaults | opts
                    if name == "image":
                        p["timings"] = True
                    url = start(p)
                    before = status(url)
                    model = before["model_id"]
                    with power(cards) as samples:
                        t = time.monotonic()
                        if name == "image":
                            answer, report, count = concurrent_image(url, model, width, duration)
                            if digest(answer[0]) != expected["pixels"]:
                                raise AssertionError("picture logprobs changed")
                            expected.setdefault("concurrent", digest(answer))
                        else:
                            answer, report, count = text(url, model, name)
                        wall = time.monotonic() - t
                    after = check_cache(url, before, count)
                    key = "concurrent" if name == "image" else name
                    match = digest(answer) == expected[key]
                    if not match:
                        raise AssertionError(f"parity failure in {name}/{label}")
                    joules = integrate(samples)
                    if joules and name not in ("prefill", "image"):
                        report["joules_per_1k"] = round(joules * 1000 / report["tokens"], 1)
                    report.update(case=name, arm=label, iteration=i, parity=match,
                                  seconds=round(wall, 4), joules=joules,
                                  gpu=after["backend"].get("nemo_timings"))
                    print("HW", json.dumps(report), flush=True)
                    advance()
        url = start(dict(defaults, parallel_vision=True))
        result, ms = abort(url, status(url)["model_id"])
        if width == 640 and digest(result) != expected["pixels"]:
            raise AssertionError("post-disconnect image changed")
        print("ABORT", ms, digest(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/prefill_trials"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=Path("kernels/build/bench_nemo_hardware"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--width", type=int, default=640, choices=(640, 1280))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("need at least one round")
    run(args.binary, args.reference, args.config, args.probe, args.rounds, args.width)
