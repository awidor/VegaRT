#!/usr/bin/env python3
"""Read diagnostic MX_OP/MX_STEP logs. Group by GPU, step mode and row count."""
from collections import Counter, defaultdict
import json
import math
import sys


def summarize(lines):
    totals = defaultdict(Counter)
    for line in lines:
        if not line.startswith(("MX_OP ", "MX_STEP ")):
            continue
        tag, gpu, mode, n, *values = line.split()
        key = int(gpu), int(mode), int(n)
        if key[0] not in (0, 1) or key[1] not in (0, 1, 2) or not 1 <= key[2] <= 128:
            raise ValueError("unexpected step")
        row = totals[key]
        if tag == "MX_STEP":
            count, elapsed = values
            if int(count) != (2 if key[1] else (30, 26)[key[0]]):
                raise ValueError("unexpected number of routed projections")
            row.update(steps=1, expected=int(count) // 2, step_us=float(elapsed))
        else:
            k, m, width, pack, compute = values
            if not all(math.isfinite(float(x)) and float(x) >= 0 for x in (pack, compute)):
                raise ValueError("invalid operation timing")
            if int(width) not in (1, 2, 4, 8):
                raise ValueError("invalid group width")
            side = {(768, 4096): "up", (4096, 768): "down"}[int(k), int(m)]
            row.update({side: 1, side + "_pack_us": float(pack), side + "_us": float(compute)})
    if not totals:
        raise ValueError("empty trace")
    for key, row in sorted(totals.items()):
        if (row["up"] != row["expected"] or row["down"] != row["expected"]
                or not math.isfinite(row["step_us"]) or row["step_us"] <= 0):
            raise ValueError("incomplete trace")
        part = sum(row[name] for name in ("up_pack_us", "down_pack_us", "up_us", "down_us"))
        yield dict(gpu=key[0], mode=key[1], rows=key[2], **row, share_pct=100 * part / row["step_us"])


if __name__ == "__main__":
    for result in summarize(sys.stdin):
        print(json.dumps(result, allow_nan=False))
