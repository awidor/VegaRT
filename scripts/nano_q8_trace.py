#!/usr/bin/env python3
"""Aggregate Q8_OP and Q8_STEP events by stage, pass and shape, in microseconds."""
from collections import Counter, defaultdict
import json
import math
import sys


def summarize(lines):
    operations = defaultdict(Counter)
    totals = defaultdict(Counter)
    for line in lines:
        if not line.startswith(("Q8_OP ", "Q8_STEP ")):
            continue
        tag, gpu, mode, n, *values = line.split()
        key = int(gpu), int(mode), int(n)
        if key[0] not in (0, 1) or key[1] not in (0, 1, 2) or not 1 <= key[2] <= 128:
            raise ValueError("unknown step")
        if tag == "Q8_STEP":
            count, elapsed = values
            if int(count) != (7 if key[1] else (106, 96)[key[0]]):
                raise ValueError("unexpected number of dense calls")
            totals[key].update(steps=1, expected=int(count), step_us=float(elapsed))
        else:
            k, m, bundle, pack, compute = values
            if not all(math.isfinite(float(x)) and float(x) >= 0 for x in (pack, compute)):
                raise ValueError("invalid operation timing")
            shape = int(k), int(m), int(bundle)
            for record in (operations[key, shape], totals[key]):
                record.update(calls=1, pack_us=float(pack), compute_us=float(compute))
    if not totals:
        raise ValueError("empty Q8 trace")
    for key, row in sorted(totals.items()):
        if (row["calls"] != row["expected"] or not math.isfinite(row["step_us"])
                or row["step_us"] <= 0):
            raise ValueError("incomplete Q8 trace")
        row["share_pct"] = 100 * (row["pack_us"] + row["compute_us"]) / row["step_us"]
        shapes = []
        for (src, (k, m, bundle)), op in sorted(operations.items()):
            if src != key:
                continue
            # One logical read of each weight and scale, not physical HBM traffic.
            us = op["compute_us"] / op["calls"]
            shapes.append(dict(k=k, m=m, bundle=bundle, **op,
                               weight_GB_s=k * m * 17 / 16 / us / 1e3 if us else None,
                               dot_TOP_s=2 * k * m * key[2] / us / 1e6 if us else None))
        yield dict(gpu=key[0], mode=key[1], rows=key[2], **row, shapes=shapes)


if __name__ == "__main__":
    for result in summarize(sys.stdin):
        print(json.dumps(result, allow_nan=False))
