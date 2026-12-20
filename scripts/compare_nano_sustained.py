"""Measure fixed-rate synthetic arrivals against isolated, reopened Nano caches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen
import threading
import time

from compare_nano_cache_costs import prefixes, raw, delta
from compare_nano_hardware import jpeg
from compare_nano_pair import stream
from compare_nano_resources import window
from compare_prefill import body, profiles, wait_idle
from nano_hardware import probe


def trial(start, advance, cards, profile, width, count=32, interval=.12, activity_path=None, power_interval=.1):
    seeds = prefixes(448, count // 2 if count > 32 else 8)
    url = start(profile)
    model = wait_idle(url)["model_id"]
    for row in seeds:
        raw(url, model, row)
    wait_idle(url)
    advance()
    url = start(dict(profile, reopen_l3=True))
    before = wait_idle(url)
    assert before["max_active_slots"] == 8 and before["cache"]["l3_nvme"]["entries"] >= 8
    requests = []
    for i in range(count):
        if i % 8 == 0:
            requests.append(("long", body(model, f"{i}. Read:" + " blue" * 2304 + " Answer briefly: what color?", 32)))
        elif i % 8 == 4:
            requests.append(("image", jpeg(model, 480 + i * 4, 90)))
        elif i % 2:
            requests.append(("hit", seeds[i // 2 % len(seeds)] + [4500 + i]))
        else:
            requests.append(("miss", [5400 + i] + seeds[0][1:] + [6200 + i]))

    def send(kind, payload, arrival):
        if kind in ("hit", "miss"):
            r = raw(url, model, payload)
            length = 1
        else:
            r = stream(url, payload, threading.Barrier(1))
            length = r["out"]
        return dict(kind=kind, digest=r["digest"], out=length, ms=1000 * (time.monotonic() - arrival),
                    service_ms=r.get("total_ms", r.get("total")))

    def run():
        jobs = []
        begin = time.monotonic()
        with ThreadPoolExecutor(width) as pool:
            for i, (kind, payload) in enumerate(requests):
                due = begin + i * interval
                time.sleep(max(0, due - time.monotonic()))
                jobs.append(pool.submit(send, kind, payload, due))
            answers = [job.result() for job in jobs]
        return answers, wait_idle(url)
    samples = []
    done = threading.Event()

    def observe():
        while not done.is_set():
            with urlopen(url + activity_path, timeout=5) as response:
                packet = response.read()
            view = json.loads(packet)
            if "activity" in view:
                view = dict(view["activity"], encoding=view["vision"]["encoding"])
            samples.append((time.monotonic(), view["in_flight"], view["encoding"], len(packet)))
            done.wait(.25)

    with ThreadPoolExecutor(1) as observer:
        watch = observer.submit(observe) if activity_path else None
        try:
            (rows, after), costs = window(cards, run, power_interval)
        finally:
            done.set()
            if watch:
                watch.result()
    costs["activity_samples"] = samples
    assert after["total_requests_submitted"] - before["total_requests_submitted"] == len(rows)
    advance()
    return dict(rows=rows, **costs, **delta(before, after))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "binary", "hardware"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--width", type=int, nargs="+", default=list(range(1, 9)))
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--interval", type=float, default=.12)
    p.add_argument("--power-interval", type=float, default=.1)
    p.add_argument("--idle", type=int, nargs="+", default=[2048, 1024])
    p.add_argument("--activity-path", choices=["/v1/status", "/v1/status/activity"])
    p.add_argument("--rounds", type=int, default=2)
    args = p.parse_args()
    if args.rounds < 1 or args.interval < 0 or args.power_interval <= 0 or args.count < 8 or args.count % 8:
        p.error("positive rounds, nonnegative interval and a positive multiple of eight requests required")
    if min(args.width) < 1:
        p.error("worker widths must be positive")
    cards = probe(args.hardware)
    with profiles(args.binary, args.config) as (start, _, advance):
        for width in args.width:
            expected = None
            for i in range(args.rounds):
                for idle in (args.idle if i % 2 == 0 else reversed(args.idle)):
                    profile = dict(idle=idle, decoding=128, steps=2)
                    result = trial(start, advance, cards, profile, width, args.count, args.interval,
                                   args.activity_path, args.power_interval)
                    signatures = [r["digest"] for r in result["rows"]]
                    if expected is None:
                        expected = signatures
                    if signatures != expected:
                        raise AssertionError(f"outputs changed at width {width}, budget {idle}")
                    print(json.dumps(dict(width=width, iteration=i, idle=idle, **result)), flush=True)
