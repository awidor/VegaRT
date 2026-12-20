"""Measure compact activity reads against the full status view on a private server."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

from compare_nano_resources import window
from compare_prefill import profiles, wait_idle, body, complete
from nano_hardware import probe


def read(url, path):
    with urlopen(url + path, timeout=4) as response:
        payload = response.read()
    return json.loads(payload), len(payload)


def fields(view):
    return dict(in_flight=view['activity']['in_flight'], encoding=view['vision']['encoding'],
                requests=view['activity']['requests'])


def measure(url, path, count, interval):
    start = time.monotonic()
    size = 0
    for i in range(count):
        time.sleep(max(0, start + i * interval - time.monotonic()))
        _, length = read(url, path)
        size += length
    return size


def main(args):
    cards = probe(args.hardware)
    with profiles(args.binary, args.config) as (start, _, advance):
        url = start(dict(idle=2048, decoding=128, steps=2))
        model = wait_idle(url)["model_id"]
        complete(url, body(model, "Only say green.", 4))
        wait_idle(url)
        paths = ["/v1/status", "/v1/status/activity"]
        for count, interval in ((32, .25), (400, 0)):
            for iteration in range(4):
                for path in (paths if iteration % 2 == 0 else reversed(paths)):
                    full, _ = read(url, paths[0])
                    small, _ = read(url, paths[1])
                    assert fields(full) == small and small["requests"] == 1
                    size, costs = window(cards, lambda: measure(url, path, count, interval),
                                         power_interval=.1)
                    report = dict(path=path, count=count, interval=interval, round=iteration,
                                  bytes=size, **costs)
                    print(json.dumps(report), flush=True)
        advance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "binary", "hardware"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
