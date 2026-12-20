#!/usr/bin/env python3
"""Paired Nano inference trials with private profiles and per-card work samples."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
import re
from pathlib import Path
import threading
import time
from unittest.mock import patch

import verify_and_bench as verify

from compare_nano_defaults import check_server, counters, signature, summarize
from compare_nano_hardware import concurrent_image, jpeg
from compare_nano_inference import graph_trial
from compare_nano_load import digest, overlap_trial, stream_group, workloads
from compare_nano_q8 import tools
from compare_nano_resources import arrival, process_usage
from compare_prefill import body, check_cache, complete, profiles, status
from nano_hardware import check_power, probe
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

# Single-token labels in the native Nano vocabulary; responses verify both.
LABELS = {'Yes': 26875, 'No': 4513}


def paths(cards, power_limit):
    check_power(cards, power_limit)
    devices = [Path('/sys/bus/pci/devices') / c['pci'].lower() for c in cards]
    result = []
    for device in devices:
        hwmon, = device.glob('hwmon/hwmon*/power1_input')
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
def sample(cards, capture_clocks=False, power_limit=160):
    files = paths(cards, power_limit)
    pid, = Path("/proc/thread-self/children").read_text().split()
    proc = Path("/proc") / pid
    page = os.sysconf("SC_PAGE_SIZE")

    def io_counters():
        return {k.rstrip(":"): int(v) for k, v in (line.split() for line in (proc / "io").read_text().splitlines())}

    samples = []
    read_errors = 0
    stop, ready = threading.Event(), threading.Event()
    result = {}

    def active_clock(path):
        try:
            match = re.search(r'(\d+)\s*mhz[^\n]*\*', path.read_text(), re.IGNORECASE)
            return int(match.group(1)) if match else None
        except OSError:
            return None

    def loop():
        nonlocal read_errors
        while True:
            try:
                vals = [[int(f.read_text()) if f.exists() else None for f in card] for card in files]
            except OSError:
                # The SMU can reject an isolated read. Retry promptly, report
                # the count, and stop if the sensors remain unavailable.
                read_errors += 1
                if read_errors > 20:
                    raise
                time.sleep(.01)
                continue
            rss = int((proc / "statm").read_text().split()[1]) * page
            clocks = [[active_clock(card[1].parent / name) for name in ('pp_dpm_sclk', 'pp_dpm_mclk')]
                      for card in files] if capture_clocks else None
            samples.append((time.monotonic(), vals, rss, clocks))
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
        times = [t for t, _, _, _ in samples]
        result.update(
            wall_ms=(end - start) * 1000, cpu_ms=cpu_end - cpu,
            rss_start=rss, rss_end=rss_end,
            rss_peak_bytes=max(rss, rss_end, *(value for _, _, value, _ in samples)),
            samples=len(times), sensor_read_errors=read_errors, power_limit_w=power_limit,
            read_bytes=io_end['read_bytes'] - io_start['read_bytes'],
            write_bytes=io_end['write_bytes'] - io_start['write_bytes'],
        )
        for i in range(len(files)):
            powers = [values[i][0] / 1e6 for _, values, _, _ in samples]
            busy = [values[i][1] for _, values, _, _ in samples]
            vram = [values[i][2] for _, values, _, _ in samples]
            result[f'card{i}_joules'] = integral(times, powers, start, end)
            busy_area = integral(times, busy, start, end) if all(v is not None for v in busy) else None
            result[f'card{i}_busy_ms'] = busy_area * 10 if busy_area is not None else None
            result[f'card{i}_peak_vram_bytes'] = max(vram) if all(v is not None for v in vram) else None
        if capture_clocks:
            turns = []
            for begin, first, end_turn in result.pop('turn_intervals', []):
                phases = {}
                for name, lo, hi in (('prefill', begin, first), ('decode', first, end_turn)):
                    phase = {}
                    for i in range(len(files)):
                        powers = [values[i][0] / 1e6 for _, values, _, _ in samples]
                        phase[f'card{i}_joules'] = integral(times, powers, lo, hi)
                        for j, clock in enumerate(('sclk', 'mclk')):
                            values = [clocks[i][j] for t, _, _, clocks in samples if lo <= t <= hi and clocks[i][j] is not None]
                            phase[f'card{i}_{clock}_mhz'] = [min(values), sum(values)/len(values), max(values)] if values else None
                    phases[name] = phase
                turns.append(phases)
            result['turn_board_energy_and_clocks'] = turns
    check_power(cards, power_limit)


def wait_for_load(url, before, active, generated, pending):
    deadline = time.monotonic() + 8
    while True:
        now = status(url)
        if (now['active_sequences'] >= active
                and now['total_tokens_generated'] >= before['total_tokens_generated'] + generated):
            return
        if time.monotonic() >= deadline or any(f.done() for f in pending):
            raise AssertionError(f'could not observe {active} active slots')
        time.sleep(.005)


def stream_gap_stats(replies):
    timing = summarize(replies)
    longest = []
    for stream in replies:
        gaps = stream['chunk_gaps_ms']
        if gaps:
            i = max(range(len(gaps)), key=gaps.__getitem__)
            longest.append(dict(gap_ms=gaps[i], chunk=i+1,
                                offset_ms=(stream['chunk_times'][i+1] - stream['t_first'])*1000))
        else:
            longest.append(None)
    timing['longest_stream_gaps'] = longest
    timing['first_stream_gaps_ms'] = [s['chunk_gaps_ms'][0] if s['chunk_gaps_ms'] else None for s in replies]
    timing['steady_stream_max_gap_ms'] = [max(s['chunk_gaps_ms'][4:], default=None) for s in replies]
    timing['stream_ttft_ms'] = [s['ttft_ms'] for s in replies]
    return timing


def stage_window(first, last, rows):
    """GPU time per target launch while the number of decode rows is constant."""
    a, b = first['backend'], last['backend']
    sweeps = b['decode_sweeps'] - a['decode_sweeps']
    tokens = b['decode_tokens_total'] - a['decode_tokens_total']
    if sweeps < 32 or tokens != sweeps * rows or b['draft_passes'] != a['draft_passes']:
        raise AssertionError(f'expected {rows} target rows per sweep, got {tokens}/{sweeps}')
    if b['prefill_sweeps'] != a['prefill_sweeps']:
        raise AssertionError('prefill inside the decode window')
    result = dict(rows=rows, sweeps=sweeps)
    for i, (old, new) in enumerate(zip(a['nemo_timings'], b['nemo_timings'])):
        count = new['decode']['count'] - old['decode']['count']
        if count < 32 or new['skipped'] != old['skipped']:
            raise AssertionError('incomplete stage timing')
        result[f's{i}_ms'] = (new['decode']['sum_ms'] - old['decode']['sum_ms']) / count
    return result


def alternating_bound(stage_ms):
    """Ideal throughput ratio of two alternating half groups to serial stages.

    Transfer, readback and host time are excluded, so a measured engine gain
    must be smaller. Values near one rule the scheduler change out.
    """
    result = {}
    for n, (s0, s1) in sorted(stage_ms.items()):
        a, b = (n + 1) // 2, n // 2
        if not b or a not in stage_ms or b not in stage_ms:
            continue
        (a0, a1), (b0, b1) = stage_ms[a], stage_ms[b]
        result[n] = (s0 + s1) / max(a0 + b0, a1 + b1, a0 + a1, b0 + b1)
    return result


def workload(url, before, case):
    if case.startswith('stages-'):
        n = int(case.split('-')[1])
        requests = workloads(before['model_id'], n, 'greedy', 192, 851)
        with ThreadPoolExecutor(n) as pool:
            pending = stream_group(pool, url, requests)
            wait_for_load(url, before, n, 24 * n, pending)
            first, begin = status(url), time.monotonic()
            wait_for_load(url, before, n, 144 * n, pending)
            last, end = status(url), time.monotonic()
            replies = [f.result() for f in pending]
        details = summarize(replies)
        details['stage_window'] = stage_window(first, last, n)
        details['stage_window']['sweep_wall_ms'] = (end - begin) * 1000 / details['stage_window']['sweeps']
        return [signature(r) for r in replies], details
    if case == 'arrival':
        answer, details, _ = arrival(url, before, 'late-450')
        return answer, details
    if case == 'decision':
        # Label queries as sent by a local decision gateway: one output token,
        # fixed IDs and a loopback hint to checkpoint the shared long state.
        state = [dict(role='system', content='Read the state and choose the best option.'),
                 dict(role='user', content='Context:' + ' green' * 2304 + '\nCustomer message: I was charged twice for my order.')]
        answers, times, cached = [], [], []
        for question in ('Does the customer report a billing issue?', 'Is this about a broken screen?'):
            result, ms = http_json(url, '/v1/chat/completions', dict(
                model=before['model_id'], max_tokens=1, temperature=0, logprobs=True, top_logprobs=1,
                allowed_token_ids=list(LABELS.values()),
                messages=state + [dict(role='user', content=question + ' Answer Yes or No.')],
                chat_template_kwargs=dict(enable_thinking=False, shared_prefix=True)), timeout=60)
            entry, = result['choices'][0]['logprobs']['content']
            if {t['token']: t['token_id'] for t in entry['top_logprobs']} != LABELS:
                raise AssertionError('unexpected label tokens')
            answers.append([entry['token'], sorted((t['token'], t['logprob']) for t in entry['top_logprobs'])])
            times.append(ms)
            cached.append(result['usage']['prompt_tokens_details']['cached_tokens'])
            check_cache(url, before, len(answers))
        if [a[0] for a in answers] != ['Yes', 'No']:
            raise AssertionError('incorrect decision')
        if cached[0] or cached[1] < 2304:
            raise AssertionError(f'missing decision prefix reuse: {cached}')
        return answers, dict(cold_ms=times[0], warm_ms=times[1], cached=cached[1])
    if case == 'stagger-3':
        requests = workloads(before['model_id'], 3, 'blend', 96, 851)
        # Admit a slightly longer first input, then submit both neighbours
        # while it is still prefilling. This reproduces the observed wait
        # without relying on simultaneous HTTP arrival ordering.
        requests[0]['messages'][-1]['content'] = 'Context:' + ' green' * 96 + '\n' + requests[0]['messages'][-1]['content']
        with ThreadPoolExecutor(3) as pool:
            first = pool.submit(http_stream_chat, url, requests[0], 60)
            deadline = time.monotonic() + 5
            while True:
                now = status(url)
                if now['total_tokens_generated'] != before['total_tokens_generated'] or first.done() or time.monotonic() >= deadline:
                    raise AssertionError('first prefill was not observed before output')
                if now['active_sequences'] == 1:
                    break
                time.sleep(.002)
            # Keep the new prompts out of the first admission pass.
            later = stream_group(pool, url, requests[1:])
            replies = [f.result() for f in [first, *later]]
        return [signature(s) for s in replies], stream_gap_stats(replies)

    if case.startswith(('blend-', 'dense-', 'count-')):
        parts = case.split('-')
        kind, n = parts[0], int(parts[-1])
        tokens = 384 if len(parts) == 3 and parts[1] == 'long' else 96
        if not 1 <= n <= 8:
            raise ValueError('need one to eight streams')
        sampling = {'blend': 'blend', 'dense': 'greedy', 'count': 'count_seeded'}[kind]
        reqs = workloads(before['model_id'], n, sampling, tokens, 851)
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
        return [signature(s) for s in replies], stream_gap_stats(replies)
    if case == 'replace-2':
        # The long request spans two distinct pairs. Check for actual stream
        # overlap on both sides; a brief solo interval between pairs is legal.
        requests = workloads(before['model_id'], 3, 'blend', 384, 851)
        requests[1]['max_tokens'] = 96
        requests[2]['max_tokens'] = 160
        with ThreadPoolExecutor(2) as pool:
            anchor, outgoing = stream_group(pool, url, requests[:2])
            old = outgoing.result()
            if anchor.done():
                raise AssertionError('anchor finished before replacement')
            at_change = status(url)['spec']['nano_mtp_costs']['policy_windows']
            new = http_stream_chat(url, requests[2], 60)
            long = anchor.result()
        for partner in (old, new):
            if max(long['t_first'], partner['t_first']) >= min(long['chunk_times'][-1], partner['chunk_times'][-1]):
                raise AssertionError('missing overlap during decoder replacement')
        replies = [long, old, new]
        details = stream_gap_stats(replies)
        details['policy_windows_at_replacement'] = at_change - before['spec']['nano_mtp_costs']['policy_windows']
        return [signature(r) for r in replies], details
    if case == 'transition':
        requests = workloads(before['model_id'], 6, 'blend', 256, 861)
        with ThreadPoolExecutor(6) as pool:
            first = pool.submit(http_stream_chat, url, requests[0], 60)
            wait_for_load(url, before, 1, 8, [first])
            middle = stream_group(pool, url, requests[1:4])
            wait_for_load(url, before, 4, 12, [first, *middle])
            last = stream_group(pool, url, requests[4:])
            wait_for_load(url, before, 6, 12, [first, *middle, *last])
            replies = [f.result() for f in [first, *middle, *last]]
        return [signature(r) for r in replies], stream_gap_stats(replies)
    if case == 'vision-decode':
        requests = workloads(before['model_id'], 2, 'blend', 384, 871)
        with ThreadPoolExecutor(4) as pool:
            decoding = stream_group(pool, url, requests)
            wait_for_load(url, before, 2, 16, decoding)
            image = pool.submit(complete, url, jpeg(before['model_id'], 640, 92))
            deadline = time.monotonic() + 10
            while not status(url)['vision']['encoding']:
                if image.done() or time.monotonic() >= deadline:
                    raise AssertionError('missing concurrent image encoding')
                time.sleep(.005)
            short = http_stream_chat(url, body(before['model_id'], 'What is 4 plus 5? Answer with the number alone.', 6), 30)
            image_answer, image_usage = image.result()
            replies = [f.result() for f in decoding]
        if image_answer[0].strip().lower().rstrip('.') != 'red' or short['content'].strip() != '9':
            raise AssertionError('incorrect concurrent image or text result')
        details = summarize(replies)
        details.update(image_ms=image_usage['ms'], short_ms=short['ttft_ms'])
        return [signature(r) for r in replies] + [image_answer, signature(short)], details
    if case == 'warm-decode':
        req = body(before['model_id'], 'Reference:' + ' green' * 2304 + '\nWrite a detailed fictional expedition report of at least 1000 words.', 384)
        req.update(temperature=1, top_p=.95, top_k=20, min_p=.005, seed=881)
        cold = http_stream_chat(url, req, 180)
        check_cache(url, before, 1)
        warm = http_stream_chat(url, req, 120)
        cached = warm['usage']['prompt_tokens_details']['cached_tokens']
        if signature(cold) != signature(warm) or cached < 2048:
            raise AssertionError('incorrect warm prefix reuse')
        return signature(cold), dict(cold=summarize([cold]), warm=summarize([warm]), cached=cached)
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
    if case == 'vision-hd':
        return concurrent_image(url, before['model_id'], 1280, 4.6)[:2]
    if case in WARM_IMAGES:
        # A first image loads the encoder. A short question follows while a
        # background weight copy may run; the measured image finds it loaded.
        width, duration = WARM_IMAGES[case]
        first, usage = complete(url, jpeg(before['model_id'], width, 81))
        if first[0].strip().lower().rstrip('.') != 'red' or usage['cached']:
            raise AssertionError('incorrect or cached first image')
        loaded = time.perf_counter()
        gap, gap_usage = complete(url, body(before['model_id'], 'Return only the integer sum of 2 and 5.', 8))
        if gap[0].strip() != '7':
            raise AssertionError('incorrect short answer')
        time.sleep(max(0, loaded + 3 - time.perf_counter()))
        resident = status(url)['backend'].get('vision_resident_bytes', 0)
        output, details = concurrent_image(url, before['model_id'], width, duration)[:2]
        return [first[0], gap[0], output], dict(details, first_image_ms=usage['ms'], gap_ms=gap_usage['ms'],
                                                resident_bytes=resident)
    if case == 'tools':
        with patch.dict(verify.AGENT_SAMPLING, {'reasoning_effort':'high'}):
            return tools(url, before, detailed=True)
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


def trial(start, advance, cards, profile, case, power_limit=160):
    url = start(profile)
    before = check_server(url)
    with sample(cards, capture_clocks=case == 'tools', power_limit=power_limit) as costs:
        answer, details = workload(url, before, case)
        if case == 'tools':
            costs['turn_intervals'] = [turn.pop('interval') for turn in details['turns']]
            # The output counters have settled at each turn boundary. Do not
            # charge unrelated asynchronous private-L3 persistence to decode.
            after = status(url)
            if after['total_requests_submitted'] - before['total_requests_submitted'] != 2:
                raise AssertionError('unexpected tool request count')
            l3 = after['cache']['l3_nvme']
            if any(l3.get(k) for k in ('async_write_failures', 'async_read_failures', 'corrupt_quarantined', 'write_backoff')):
                raise AssertionError('private L3 error')
            details['l3_pending_at_response'] = {k:l3.get(k, 0) for k in ('async_reads_inflight', 'async_writes_pending', 'reserved_write_bytes')}
        else:
            after = check_cache(url, before, after_count(case))
    counts = counters(before, after)
    for i, stage in enumerate(after['backend']['nemo_timings']):
        if stage['pending'] or stage['skipped']:
            if case != 'tools':
                raise AssertionError('incomplete GPU timing')
            counts[f's{i}_timing_pending'] = stage['pending']
            counts[f's{i}_timing_skipped'] = stage['skipped']
        for k in ('host_wait_us', 'link_bytes'):
            counts[f's{i}_{k}'] = stage[k] - before['backend']['nemo_timings'][i][k]
    for k in ('nemo_greedy_rows', 'nemo_greedy_batches', 'nemo_grammar_h2d_bytes',
              'nemo_graph_captures', 'nemo_graph_capture_us', 'nemo_buffered_transfers',
              'draft_passes', 'warm_tap_drafts',
              'cold_tap_drafts', 'nemo_label_h2d_bytes', 'nemo_label_d2h_bytes', 'stage_link_transfers'):
        counts[k] = after['backend'][k] - before['backend'][k]
    for k in ('nemo_logits_wait_us', 'nemo_logits_host_us', 'nemo_greedy_d2h_bytes',
              'nemo_sample_h2d_bytes', 'nemo_sample_d2h_bytes', 'nemo_cross_step_groups'):
        if k in after['backend']:
            counts[k] = after['backend'][k] - before['backend'][k]
    for k in ('rollbacks','backoff_skips','mode_transitions','grammar_ff_tokens_accepted'):
        counts[k] = after['spec'][k] - before['spec'][k]
    counts['generated'] = after['total_tokens_generated'] - before['total_tokens_generated']
    counts['published_bytes'] = after['cache']['l3_nvme']['published_bytes']
    if case == 'transition' and profile['target_only_at'] == 4 and not counts['nano_target_only_steps']:
        raise AssertionError('missing target-only pause during load transition')
    if costs['card0_joules'] is not None and costs['card1_joules'] is not None and counts['generated']:
        counts['board_joules_per_generated_token'] = (costs['card0_joules'] + costs['card1_joules']) / counts['generated']
    if 'nano_mtp_costs' in after['spec']:
        counts['mtp_costs'] = after['spec']['nano_mtp_costs']
        if profile.get('energy_mtp') and not counts['mtp_costs']['energy_meter_available']:
            raise AssertionError('dual-MI50 energy meter unavailable on this trial host')
    if 'stable_group_time' in profile:
        # Cross-step groups have no synchronous group time to select from.
        enabled = profile['stable_group_time'] and not profile.get('cross_step')
        check_stable_trial(enabled, case, counts['mtp_costs'], details)
    advance()
    return digest(answer), dict(details=details, **counts, **costs)


def check_stable_trial(enabled, case, costs, details):
    # Each trial starts a fresh engine. Per-width counters distinguish
    # an actual triple from a pair during its startup or tail.
    for width, stats in costs['by_width'].items():
        if stats['policy_windows'] and (not enabled or int(width) not in (2, 3)):
            raise AssertionError('time policy used outside selected group')
    if not enabled:
        return
    if case.startswith(('blend-long-', 'count-long-')):
        width = int(case.split('-')[-1])
        if width in (2, 3) and not costs['by_width'].get(str(width), {}).get('policy_windows'):
            raise AssertionError(f'no stable time selection at width {width}')
    if case == 'replace-2' and not 0 < details['policy_windows_at_replacement'] < costs['policy_windows']:
        raise AssertionError('both pairs must reach time selection')


WARM_IMAGES = {'vision-small-warm': (336, .5), 'vision-warm': (640, 1.12), 'vision-hd-warm': (1280, 4.6)}


def after_count(case):
    if case in WARM_IMAGES:
        return 6
    if case.startswith(('blend-','dense-','count-','stages-')):
        return int(case.split('-')[-1])
    return {'mixed':6,'vision':4,'vision-hd':4,'arrival':2,'decision':2,'tools':2,'schema-dense':2,'warm':2,'transition':6,'vision-decode':4,'warm-decode':2,'stagger-3':3,'replace-2':3}.get(case, 1)


def arms(suite):
    if suite == 'engine':
        return [('baseline', {})]
    if suite == 'stages':
        return [('target', {'mtp':0})]
    if suite == 'mtp':
        return [('adaptive', {}), ('cap1', {'cap':1}), ('cap2', {'cap':2}), ('target', {'mtp':0})]
    if suite == 'cost_mtp':
        return [('legacy', {'cost_mtp':False, 'energy_mtp':False}),
                ('time', {'cost_mtp':True, 'energy_mtp':False}),
                ('energy', {'cost_mtp':True, 'energy_mtp':True})]
    if suite == 'mtp_stable_group':
        common = dict(cost_mtp=False, energy_mtp=False, first_decode_immediate=True,
                      cost_startup_tokens=8, cost_high_probe_period=64)
        return [('legacy', dict(common, stable_group_time=False)),
                ('stable', dict(common, stable_group_time=True))]
    if suite == 'cost_tools':
        return arms('cost_mtp') + [('target', {'mtp':0})]
    if suite == 'mtp_startup':
        common = dict(cost_mtp=True, energy_mtp=False, first_decode_immediate=False)
        return [('legacy', {'cost_mtp':False, 'energy_mtp':False}),
                ('old', dict(common, cost_startup_tokens=0, cost_high_probe_period=16)),
                ('startup', dict(common, cost_startup_tokens=8, cost_high_probe_period=16)),
                ('protected', dict(common, cost_startup_tokens=0, cost_high_probe_period=64)),
                ('combined', dict(common, cost_startup_tokens=8, cost_high_probe_period=64))]
    if suite == 'mtp_first_decode':
        common = dict(cost_mtp=True, energy_mtp=False)
        return [('legacy', {'cost_mtp':False, 'energy_mtp':False, 'first_decode_immediate':False}),
                ('legacy_immediate', {'cost_mtp':False, 'energy_mtp':False, 'first_decode_immediate':True}),
                ('old', dict(common, cost_startup_tokens=0, cost_high_probe_period=16, first_decode_immediate=False)),
                ('combined', dict(common, cost_startup_tokens=8, cost_high_probe_period=64, first_decode_immediate=False)),
                ('immediate', dict(common, cost_startup_tokens=8, cost_high_probe_period=64, first_decode_immediate=True))]
    if suite == 'mtp_startup_tools':
        return [arm for arm in arms('mtp_first_decode') if arm[0] in ('legacy', 'legacy_immediate', 'old', 'combined', 'immediate')] + [
            ('immediate_energy', {'cost_mtp':True, 'energy_mtp':True, 'cost_startup_tokens':8, 'cost_high_probe_period':64, 'first_decode_immediate':True})]
    if suite == 'mtp_startup_energy':
        return [('old_energy', {'cost_mtp':True, 'energy_mtp':True, 'cost_startup_tokens':0, 'cost_high_probe_period':16, 'first_decode_immediate':False}),
                ('time', {'cost_mtp':True, 'energy_mtp':False, 'cost_startup_tokens':8, 'cost_high_probe_period':64, 'first_decode_immediate':True}),
                ('combined_energy', {'cost_mtp':True, 'energy_mtp':True, 'cost_startup_tokens':8, 'cost_high_probe_period':64, 'first_decode_immediate':True})]
    if suite == 'cost_load':
        return [('pause4', {'cost_mtp':False, 'energy_mtp':False}),
                ('time_no_pause', {'cost_mtp':True, 'energy_mtp':False, 'target_only_at':0}),
                ('energy_no_pause', {'cost_mtp':True, 'energy_mtp':True, 'target_only_at':0})]
    if suite == 'load_mtp':
        return [('pause4',{}), ('pause3',{'target_only_at':3}), ('pause5',{'target_only_at':5}), ('never',{'target_only_at':0})]
    if suite == 'sampling':
        return [('active',{}), ('dense',{'gpu_greedy':False,'gpu_grammar':False,'gpu_sampling':False})]
    if suite == 'balance':
        return [('auto',{}), ('combined',{'batch_mode':1}), ('overlap',{'batch_mode':2})]
    if suite == 'link':
        return [('64',{}), ('32',{'async_link':True,'link_min_rows':32}), ('direct',{'async_link':False})]
    if suite == 'meta':
        return [('sync',{'async_meta':False}), ('ring',{'async_meta':True})]
    if suite == 'prefill':
        return [('reference', {'local_tiles': False}), ('local', {'local_tiles': True})]
    if suite == 'graphs':
        return [('direct',{'graphs':False}), ('graphs',{'graphs':True})]
    raise ValueError(suite)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--binary',type=Path,required=True)
    cli.add_argument('--config',type=Path,required=True)
    cli.add_argument('--probe',type=Path,required=True)
    cli.add_argument('--suite',choices=('engine','stages','mtp','link','meta','prefill','graphs','sampling','balance','load_mtp','cost_mtp','cost_load','cost_tools','mtp_startup','mtp_startup_energy','mtp_startup_tools','mtp_first_decode','mtp_stable_group'),required=True)
    cli.add_argument('--cases',nargs='+',required=True)
    cli.add_argument('--rounds',type=int,default=2)
    cli.add_argument('--label',default='reference')
    cli.add_argument('--power-limit', type=float, default=160,
                     help='required limit per board in watts; checked, never changed')
    cli.add_argument('--reverse', action='store_true')
    cli.add_argument('--only-arm', nargs='+', help='restrict a suite to named arms')
    cli.add_argument('--arm', action='append', nargs=2, metavar=('NAME','FLAGS'),
                     help='replace the arms of the suite, FLAGS is a JSON object of profile fields')
    cli.add_argument('--tool-control', action='append', nargs=3, metavar=('LABEL','BINARY','CONFIG'),
                     help='additional prior build and profile in a single tool comparison')
    cli.add_argument('--reference', type=Path, help='JSONL from a known-good engine run')
    args = cli.parse_args()
    if args.rounds < 1:
        cli.error('at least one round required')
    if args.power_limit <= 0:
        cli.error('power limit must be positive')
    if (args.suite == 'stages') != any(c.startswith('stages-') for c in args.cases) or (
            args.suite == 'stages' and not all(c in {f'stages-{n}' for n in range(1, 9)} for c in args.cases)):
        cli.error('the stages suite requires only stages-1 through stages-8')
    cards = probe(args.probe)
    expected = {}
    stages = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            row = json.loads(line)
            if not row['parity'] or expected.setdefault(row['case'], row['digest']) != row['digest']:
                raise AssertionError('inconsistent reference digests')
    if args.tool_control:
        if args.suite != 'cost_tools' or args.cases != ['tools'] or args.rounds != 1:
            cli.error('tool controls require one cost_tools comparison')
        for name, binary, config in args.tool_control:
            with profiles(Path(binary), Path(config)) as (start, _, advance):
                output, data = trial(start, advance, cards, PROFILE, 'tools', args.power_limit)
                parity = expected.setdefault('tools', output) == output
                print(json.dumps(dict(case='tools', arm=name, label=args.label, iteration=0,
                                      parity=parity, digest=output, **data)), flush=True)
                if not parity:
                    raise AssertionError('tool control changed output')
    with profiles(args.binary,args.config) as (start,_,advance):
        for case in args.cases:
            if args.reference and case not in expected:
                raise AssertionError(f'missing reference case {case}')
            for iteration in range(args.rounds):
                options = [(name, json.loads(flags)) for name, flags in args.arm] if args.arm else arms(args.suite)
                if args.only_arm:
                    options = [arm for arm in options if arm[0] in args.only_arm]
                    if len(options) != len(set(args.only_arm)):
                        cli.error('unknown suite arm')
                if bool(iteration % 2) != args.reverse:
                    options.reverse()
                for name, flags in options:
                    output, data = trial(start,advance,cards,dict(PROFILE,**flags),case,args.power_limit)
                    parity = expected.setdefault(case,output) == output
                    print(json.dumps(dict(case=case, arm=name, label=args.label, iteration=iteration,
                                          parity=parity, digest=output, **data)),flush=True)
                    if not parity:
                        raise AssertionError('output changed between profiles')
                    if args.suite == 'stages':
                        window = data['details']['stage_window']
                        stages.setdefault(window['rows'], []).append((window['s0_ms'], window['s1_ms']))
    if stages:
        means = {n: tuple(sum(v) / len(v) for v in zip(*runs)) for n, runs in stages.items()}
        print(json.dumps(dict(summary='stages', stage_ms=means, alternating_bound=alternating_bound(means))), flush=True)

if __name__ == '__main__':
    main()
