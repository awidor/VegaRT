"""Replay queued text on private L3 profiles with the long prefill already running."""
import argparse
import json
from pathlib import Path

from compare_nano_cache_costs import phase, prefixes
from compare_nano_engine import SCHEDULER
from compare_prefill import profiles, wait_idle
from nano_hardware import probe


def cases():
    # name, prefix, suffix, gain over RAM, requests, background
    yield "small", 448, 8, 236, 1, "text"
    yield "large", 2048, 8, 236, 1, "text"
    yield "limit", 448, 128, 236, 1, "text"
    yield "over", 448, 129, 236, 1, "text"
    yield "gain", 448, 80, 64, 1, "text"
    yield "below", 448, 80, 63, 1, "text"
    yield "miss", 2048, 8, 236, 1, "text"
    yield "idle", 448, 8, 236, 1, "none"
    yield "both", 448, 8, 236, 1, "both"
    for slots in (2, 3, 4, 5, 6, 7):
        yield "burst", 448, 8, 236, slots, "text"


def replay(start, advance, cards, case, enabled):
    name, length, suffix, gain, count, load = case
    p = dict(SCHEDULER, timings=True, yield_l3_ready=True, yield_l3_arrival=enabled)
    saved = prefixes(length, count)
    url = start(p)
    assert not wait_idle(url)["cache"]["l3_nvme"]["entries"]
    phase(url, saved, cards)
    advance()
    url = start(dict(p, reopen_l3=True))
    assert wait_idle(url)["cache"]["l3_nvme"]["entries"]
    if name == "miss":
        saved[0][-1] += 1
    phase(url, [row[:length-gain] for row in saved], cards)
    before = wait_idle(url)
    targets = [row + [4000+i]*suffix for i, row in enumerate(saved)]
    result = phase(url, targets, cards, load)
    after = wait_idle(url)
    advance()
    k = "async_l3_arrival_prefill_yields"
    arrivals = after["cache"][k] - before["cache"][k]
    if not enabled or name in ("over", "below", "miss", "idle", "both"):
        assert not arrivals, (name, arrivals)
    assert arrivals <= 1
    if name not in ("miss", "below"):
        assert result["restored_tokens"] >= length * count
    return dict(result, arrivals=arrivals)


def run(args):
    cards = probe(args.hardware)
    expected = {}
    with profiles(args.binary, args.config) as (start, _, advance):
        for case in cases():
            name, length, suffix, gain, count, load = case
            rounds = args.rounds * (2 if name in ("small", "large") else 1)
            for i in range(rounds):
                for enabled in ([False, True] if i % 2 == 0 else [True, False]):
                    r = replay(start, advance, cards, case, enabled)
                    sig = [v["digest"] for v in r["replies"] + r["background"]]
                    if expected.setdefault(case, sig) != sig:
                        raise AssertionError(f"output changed in {name} with {count} requests")
                    print(json.dumps(dict(case=name, length=length, suffix=suffix, gain=gain,
                                          count=count, load=load, enabled=enabled, iteration=i,
                                          **r)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "config", "hardware"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    run(args)
