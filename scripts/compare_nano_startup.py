"""Record test-only Nano decode choices on the same timeline as stream events."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from compare_nano_costs import PROFILE, arms, stream_gap_stats, wait_for_load
from compare_nano_defaults import check_server, signature
from compare_nano_load import digest, stream_group, workloads
from compare_prefill import body, check_cache, complete, profiles

# The trial binary inherits stderr. Redirect it to trace.log in the
# private trial directory so decode records can be joined to each request.
root = Path.cwd()
trace = root / 'trace.log'


def check_timeline(prefill, decode, delay, policy, enabled):
    assert policy == sum(item[2] for item in decode)
    assert bool(policy) == enabled
    expected_widths = [1, 2, 1] if delay else [1, 3]
    assert [p[2] for p in prefill] == expected_widths
    triple = [d for d in decode if d[1] == 3]
    assert len(triple) > 8
    if enabled:
        assert all(d[3] and not d[2] for d in triple[:8])
        assert triple[8][2]
        if delay == 600:
            assert any(d[1] == 2 and d[2] and d[0] < triple[0][0] for d in decode)


def trial(start, advance, name, flags, delay, repeat, kind):
    url = start(dict(PROFILE, **flags))
    before = check_server(url)
    model = before['model_id']
    queries = workloads(model, 3, kind, 128, 851)
    # Keep the executor in a single non-decoding prefill so that the initial
    # requests can arrive together before the next admission cycle.
    primer = body(model, 'Context:' + ' yellow' * 96 + '\nReply only 9.', 1)
    offset = time.time() - time.perf_counter()
    pos = trace.stat().st_size
    with ThreadPoolExecutor(4) as pool:
        block = pool.submit(complete, url, primer)
        wait_for_load(url, before, 1, 0, [block])
        streams = stream_group(pool, url, queries if delay == 0 else queries[:2])
        block.result()
        if delay:
            time.sleep(delay / 1000)
            if any(f.done() for f in streams):
                raise AssertionError('missing overlap')
            streams += stream_group(pool, url, queries[2:])
        replies = [f.result() for f in streams]
    end = check_cache(url, before, 4)
    if abs(time.time() - time.perf_counter() - offset) > .001:
        raise AssertionError('wall clock changed')
    assert all(not r['reasoning'] for r in replies)
    assert max(r['t_first'] for r in replies) < min(r['chunk_times'][-1] for r in replies)
    base = min(r['t_start'] for r in replies)

    def ms(t):
        return round((t - base) * 1000, 3)

    with trace.open() as f:
        f.seek(pos)
        events = [line.split()[1:] for line in f if line.startswith('TRACE ')]
    prefill, decode = [], []
    for event, ts, *fields in events:
        at = ms(int(ts) / 1e6 - offset)
        if event == 'P':
            prefill.append([at, ms(int(fields[0]) / 1e6 - offset), *map(int, fields[1:])])
        else:
            decode.append([at, *map(int, fields)])
    policy = end['spec']['nano_mtp_costs']['policy_windows']
    check_timeline(prefill, decode, delay, policy, flags['stable_group_time'])
    row = dict(arm=name, delay=delay, iteration=repeat, policy=policy,
               digest=digest([signature(r) for r in replies]), prefill=prefill,
               decode=decode, starts=[ms(r['t_start']) for r in replies],
               events=[[ms(t) for t in r['chunk_times']] for r in replies],
               gaps=stream_gap_stats(replies))
    print(json.dumps(row), flush=True)
    advance()
    return row['digest']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', action='store_true', help='test predictable counting triples')
    args = parser.parse_args()
    kind = 'count_seeded' if args.count else 'blend'
    delays = (0, 45) if args.count else (0, 45, 600)
    expected = None
    with profiles(root / 'diag', root / 'trial.toml') as (start, _, advance):
        for delay in delays:
            for repeat in range(4):
                opts = arms('mtp_stable_group')
                if repeat % 2:
                    opts.reverse()
                for name, flags in opts:
                    result = trial(start, advance, name, flags, delay, repeat, kind)
                    expected = expected or result
                    assert expected == result, 'different output'
