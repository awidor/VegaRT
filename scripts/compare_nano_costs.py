#!/usr/bin/env python3
"""Paired Nano inference trials with private profiles and per-card work samples."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time
from unittest.mock import patch

import verify_and_bench as verify

from compare_nano_defaults import check_server, counters, signature, summarize
from compare_nano_hardware import concurrent_image
from compare_nano_inference import graph_trial
from compare_nano_load import digest, overlap_trial, stream_group, workloads
from compare_nano_q8 import tools
from compare_nano_resources import process_usage
from compare_prefill import body, check_cache, complete, profiles
from nano_hardware import probe
from verify_and_bench import http_json, http_stream_chat

PROFILE = dict(
    idle=2048, decoding=128, steps=2, grid=1024, timings=True,
    gpu_greedy=True, gpu_grammar=True, gpu_sampling=True, adaptive_mtp=True,
    target_only_at=4, batch_mode=3, quads=True, tiled_vision=True,
    parallel_vision=True, vision_cus=0, graphs=False,
    async_link=True, link_min_rows=64, short_prefill_first=True,
    yield_prefill=True, yield_tokens=128, yield_cached=True, compact_labels=True,
    short_us_per_mib=8000, short_max_tokens=63,
)


def paths(cards):
    devices = [Path('/sys/bus/pci/devices') / c['pci'].lower() for c in cards]
    result = []
    for device in devices:
        hwmon, = device.glob('hwmon/hwmon*/power1_input')
        cap = int(hwmon.with_name('power1_cap').read_text())
        if cap != 180_000_000:
            raise AssertionError(f'expected 180 W, got {cap}')
        result.append((hwmon, device / 'gpu_busy_percent', device / 'mem_info_vram_used'))
    return result


def integral(times, values, start, end):
    # Clamp to the measured workload interval; first and last samples cover its endpoints.
    if len(times) < 2 or times[0] > start or times[-1] < end:
        return None
    area = 0.0
    for a, b, x, y in zip(times, times[1:], values, values[1:]):
        lo, hi = max(a, start), min(b, end)
        if lo < hi:
            v0 = x + (y - x) * (lo - a) / (b - a)
            v1 = x + (y - x) * (hi - a) / (b - a)
            area += (v0 + v1) * (hi - lo) / 2
    return area


@contextmanager
def sample(cards):
    files = paths(cards)
    pid, = Path("/proc/thread-self/children").read_text().split()
    proc = Path("/proc") / pid
    page = os.sysconf("SC_PAGE_SIZE")

    def io_counters():
        return {k.rstrip(":"): int(v) for k, v in (line.split() for line in (proc / "io").read_text().splitlines())}

    samples = []
    stop, ready = threading.Event(), threading.Event()
    result = {}

    def loop():
        while True:
            vals = [[int(f.read_text()) if f.exists() else None for f in card] for card in files]
            rss = int((proc / "statm").read_text().split()[1]) * page
            samples.append((time.monotonic(), vals, rss))
            ready.set()
            if stop.is_set():
                return
            stop.wait(0.05)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(loop)
        try:
            if not ready.wait(2):
                raise RuntimeError('device sampling failed')
            cpu, rss = process_usage()
            io_start = io_counters()
            start = time.monotonic()
            yield result
            end = time.monotonic()
            cpu_end, rss_end = process_usage()
            io_end = io_counters()
        finally:
            stop.set()
            future.result()
        times = [t for t, _, _ in samples]
        result.update(
            wall_ms=(end - start) * 1000, cpu_ms=cpu_end - cpu,
            rss_start=rss, rss_end=rss_end,
            rss_peak_bytes=max(rss, rss_end, *(value for _, _, value in samples)),
            samples=len(times), read_bytes=io_end['read_bytes'] - io_start['read_bytes'],
            write_bytes=io_end['write_bytes'] - io_start['write_bytes'],
        )
        for i in range(len(files)):
            powers = [values[i][0] / 1e6 for _, values, _ in samples]
            busy = [values[i][1] for _, values, _ in samples]
            vram = [values[i][2] for _, values, _ in samples]
            result[f'card{i}_joules'] = integral(times, powers, start, end)
            busy_area = integral(times, busy, start, end) if all(v is not None for v in busy) else None
            result[f'card{i}_busy_ms'] = busy_area * 10 if busy_area is not None else None
            result[f'card{i}_peak_vram_bytes'] = max(vram) if all(v is not None for v in vram) else None
    paths(cards)


def workload(url, before, case):
    if case.startswith(('blend-', 'dense-', 'count-')):
        kind, n = case.split('-')
        n = int(n)
        if not 1 <= n <= 8:
            raise ValueError('need one to eight streams')
        sampling = {'blend': 'blend', 'dense': 'greedy', 'count': 'count_seeded'}[kind]
        reqs = workloads(before['model_id'], n, sampling, 96, 851)
        if kind == 'dense':
            gate = threading.Barrier(n)
            def submit(i):
                gate.wait(timeout=5)
                if i % 2 == 0:
                    response = http_stream_chat(url, reqs[i], 60)
                    return signature(response), response['usage']['completion_tokens'], response, None
                response, elapsed = http_json(url, '/v1/chat/completions',
                                              dict(reqs[i], logprobs=True, top_logprobs=5), timeout=60)
                choice, = response['choices']
                probs = choice['logprobs']['content']
                if not probs or not all(len(p['top_logprobs']) == 5 for p in probs):
                    raise AssertionError('missing dense logprobs')
                return (choice['message']['content'], choice['finish_reason'], probs,
                        response['usage']['prompt_tokens']), response['usage']['completion_tokens'], None, elapsed
            with ThreadPoolExecutor(n) as pool:
                replies = list(pool.map(submit, range(n)))
            check_cache(url, before, n)
            if any(r[1] <= 0 for r in replies):
                raise AssertionError('empty completion')
            timing = summarize([r[2] for r in replies if r[2] is not None])
            timing['dense_ms'] = [r[3] for r in replies if r[3] is not None]
            return [r[0] for r in replies], timing
        with ThreadPoolExecutor(n) as pool:
            replies = [f.result() for f in stream_group(pool, url, reqs)]
        check_cache(url, before, n)
        if any(s['usage']['completion_tokens'] <= 0 for s in replies):
            raise AssertionError('empty completion')
        return [signature(s) for s in replies], summarize(replies)
    if case.startswith(('prose-', 'code-')):
        kind, words = case.split('-')
        task = ('Write a detailed fictional expedition log of at least 1000 words.' if kind == 'prose'
                else 'Implement a complete AVL tree with rotations, deletion, and tests in Python. Explain invariants in detail.')
        req = body(before['model_id'], 'Context:' + ' green' * int(words) + '\n' + task, 384)
        req.update(temperature=1,top_p=.95,top_k=20,min_p=.005,seed=852 if kind=='prose' else 853)
        reply = http_stream_chat(url,req,180)
        if reply['usage']['prompt_tokens'] < int(words) or reply['usage']['completion_tokens'] < 128:
            raise AssertionError('need sustained long-context decode')
        return signature(reply), summarize([reply])
    if case.startswith('long-'):
        return graph_trial(url, before, int(case.split('-')[1]), 384)
    if case == 'mixed':
        return overlap_trial(url, before, PROFILE, 2304, 96, 851, decoders=3, delay_ms=80)
    if case == 'vision':
        return concurrent_image(url, before['model_id'], 640, 1.12)[:2]
    if case == 'tools':
        with patch.dict(verify.AGENT_SAMPLING, {'reasoning_effort':'high'}):
            return tools(url, before)
    if case in ('schema','schema-dense'):
        fields = {k: {'type':'string', 'enum':['red','green','blue','yellow']} for k in 'abcdefgh'}
        req = body(before['model_id'], 'Assign colors a through h in JSON; repeat red, blue, green, yellow twice.', 120)
        req['response_format'] = {'type':'json_schema','json_schema':{'name':'colors','strict':True,'schema':{
            'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}}
        dense = None
        if case == 'schema-dense':
            neighbour = body(before['model_id'], 'List integers from 1 to 900 separated by commas.', 96)
            gate = threading.Barrier(2)
            def schema_job():
                gate.wait(timeout=5)
                return http_stream_chat(url, req, 60)
            def dense_job():
                gate.wait(timeout=5)
                return complete(url, neighbour)
            with ThreadPoolExecutor(2) as pool:
                pending = pool.submit(schema_job)
                dense, dense_stats = pool.submit(dense_job).result()
                reply = pending.result()
        else:
            reply = http_stream_chat(url, req, 60)
        parsed = json.loads(reply['content'])
        if (reply['finish_reason'] != 'stop' or parsed.keys() != fields.keys()
                or any(parsed[k] not in fields[k]['enum'] for k in fields)):
            raise AssertionError('invalid JSON')
        timing = summarize([reply])
        if dense is not None:
            timing['dense'] = dense_stats
        return (signature(reply), dense), timing
    if case == 'warm':
        req = body(before['model_id'], 'Read this list:' + ' green' * 2304 + '\nReply with only 713.', 8)
        cold, cold_stats = complete(url, req)
        check_cache(url, before, 1)
        warm, warm_stats = complete(url, req)
        if cold != warm or cold_stats['cached'] or warm_stats['cached'] < 2048:
            raise AssertionError('incorrect warm prefix reuse')
        return cold, dict(cold=cold_stats, warm=warm_stats)
    raise ValueError(case)


def trial(start, advance, cards, profile, case):
    url = start(profile)
    before = check_server(url)
    with sample(cards) as costs:
        answer, details = workload(url, before, case)
        after = check_cache(url, before, after_count(case))
    counts = counters(before, after)
    for i, stage in enumerate(after['backend']['nemo_timings']):
        if stage['pending'] or stage['skipped']:
            raise AssertionError('incomplete GPU timing')
        for k in ('host_wait_us', 'link_bytes'):
            counts[f's{i}_{k}'] = stage[k] - before['backend']['nemo_timings'][i][k]
    for k in ('nemo_greedy_rows', 'nemo_greedy_batches', 'nemo_grammar_h2d_bytes',
              'nemo_graph_captures', 'nemo_graph_capture_us', 'nemo_buffered_transfers',
              'draft_passes', 'warm_tap_drafts',
              'cold_tap_drafts', 'nemo_label_h2d_bytes', 'nemo_label_d2h_bytes', 'stage_link_transfers'):
        counts[k] = after['backend'][k] - before['backend'][k]
    for k in ('nemo_logits_wait_us', 'nemo_logits_host_us', 'nemo_greedy_d2h_bytes',
              'nemo_sample_h2d_bytes', 'nemo_sample_d2h_bytes'):
        if k in after['backend']:
            counts[k] = after['backend'][k] - before['backend'][k]
    for k in ('rollbacks','backoff_skips','mode_transitions','grammar_ff_tokens_accepted'):
        counts[k] = after['spec'][k] - before['spec'][k]
    counts['generated'] = after['total_tokens_generated'] - before['total_tokens_generated']
    counts['published_bytes'] = after['cache']['l3_nvme']['published_bytes']
    advance()
    return digest(answer), dict(details=details, **counts, **costs)


def after_count(case):
    if case.startswith(('blend-','dense-','count-')):
        return int(case.split('-')[1])
    return {'mixed':6,'vision':4,'tools':2,'schema-dense':2,'warm':2}.get(case, 1)


def arms(suite):
    if suite == 'engine':
        return [('baseline', {})]
    if suite == 'mtp':
        return [('adaptive', {}), ('cap1', {'cap':1}), ('cap2', {'cap':2}), ('target', {'mtp':0})]
    if suite == 'load_mtp':
        return [('pause4',{}), ('pause3',{'target_only_at':3}), ('pause5',{'target_only_at':5}), ('never',{'target_only_at':0})]
    if suite == 'sampling':
        return [('active',{}), ('dense',{'gpu_greedy':False,'gpu_grammar':False,'gpu_sampling':False})]
    if suite == 'balance':
        return [('auto',{}), ('combined',{'batch_mode':1}), ('overlap',{'batch_mode':2})]
    if suite == 'link':
        return [('64',{}), ('32',{'async_link':True,'link_min_rows':32}), ('direct',{'async_link':False})]
    if suite == 'graphs':
        return [('direct',{'graphs':False}), ('graphs',{'graphs':True})]
    raise ValueError(suite)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--binary',type=Path,required=True)
    cli.add_argument('--config',type=Path,required=True)
    cli.add_argument('--probe',type=Path,required=True)
    cli.add_argument('--suite',choices=('engine','mtp','link','graphs','sampling','balance','load_mtp'),required=True)
    cli.add_argument('--cases',nargs='+',required=True)
    cli.add_argument('--rounds',type=int,default=2)
    cli.add_argument('--label',default='reference')
    cli.add_argument('--reverse', action='store_true')
    cli.add_argument('--reference', type=Path, help='JSONL from a known-good engine run')
    args = cli.parse_args()
    if args.rounds < 1:
        cli.error('at least one round required')
    cards = probe(args.probe)
    expected = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            row = json.loads(line)
            if not row['parity'] or expected.setdefault(row['case'], row['digest']) != row['digest']:
                raise AssertionError('inconsistent reference digests')
    with profiles(args.binary,args.config) as (start,_,advance):
        for case in args.cases:
            if args.reference and case not in expected:
                raise AssertionError(f'missing reference case {case}')
            for iteration in range(args.rounds):
                options = arms(args.suite)
                if bool(iteration % 2) != args.reverse:
                    options.reverse()
                for name, flags in options:
                    output, data = trial(start,advance,cards,dict(PROFILE,**flags),case)
                    parity = expected.setdefault(case,output) == output
                    print(json.dumps(dict(case=case, arm=name, label=args.label, iteration=iteration,
                                          parity=parity, digest=output, **data)),flush=True)
                    if not parity:
                        raise AssertionError('output changed between profiles')

if __name__ == '__main__':
    main()
