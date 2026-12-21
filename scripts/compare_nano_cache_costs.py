#!/usr/bin/env python3
"""Measure private asynchronous L3 restores against RAM reuse and recomputation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.request

from compare_nano_defaults import counters
from compare_nano_hardware import jpeg
from compare_nano_resources import window
from compare_prefill import body, profiles, status, wait_idle
from verify_and_bench import http_stream_chat
from nano_hardware import check_power, probe


def raw(url, model, tokens):
    payload = dict(model=model, prompt=tokens, max_tokens=1, temperature=0,
                   logprobs=5, stream=True, ignore_eos=True)
    req = urllib.request.Request(url + "/v1/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    text, logprobs, finish = [], [], None
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError("completion stream returned an error")
            choice = obj["choices"][0]
            text.append(choice["text"])
            if choice["logprobs"] is not None:
                if first is None:
                    first = time.monotonic()
                logprobs.append(choice["logprobs"])
            finish = choice["finish_reason"] or finish
    if first is None or finish != "length" or len(logprobs) != 1:
        raise AssertionError("expected one token and its log probabilities")
    digest = hashlib.sha256(json.dumps(
        ["".join(text), logprobs, finish], sort_keys=True).encode()).hexdigest()
    return dict(digest=digest, ttft_ms=1000 * (first - start),
                total_ms=1000 * (time.monotonic() - start))


def chat(url, model, messages):
    payload = dict(model=model, messages=messages, temperature=0, max_tokens=1,
                   logprobs=True, top_logprobs=5, stream=True, ignore_eos=True,
                   enable_thinking=False, stream_options={"include_usage": True})
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    content, logprobs, finish, usage = [], [], None, {}
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError("chat stream returned an error")
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                content.append(delta.get("content") or "")
                probs = (choice.get("logprobs") or {}).get("content") or []
                if probs:
                    if first is None:
                        first = time.monotonic()
                    logprobs.extend(probs)
                finish = choice.get("finish_reason") or finish
    if first is None or finish != "length" or len(logprobs) != 1 or not usage:
        raise AssertionError("expected one chat token and usage")
    digest = hashlib.sha256(json.dumps(
        ["".join(content), logprobs, finish], sort_keys=True).encode()).hexdigest()
    return dict(digest=digest, ttft_ms=1000 * (first - start),
                total_ms=1000 * (time.monotonic() - start), tokens=usage["prompt_tokens"],
                cached=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))


def group(url, model, inputs):
    send = chat if isinstance(inputs[0][0], dict) else raw
    if len(inputs) == 1:
        return [send(url, model, inputs[0])]
    gate = threading.Barrier(len(inputs))
    def run(tokens):
        gate.wait(timeout=10)
        return send(url, model, tokens)
    with ThreadPoolExecutor(len(inputs)) as pool:
        return list(pool.map(run, inputs))


def delta(before, after):
    result = counters(before, after)
    for section in ("l3_restore_timing", "l3_short", "l3_boundary", "l3_nvme"):
        pre, post = before["cache"][section], after["cache"][section]
        for key, value in post.items():
            initial = pre.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and isinstance(initial, int):
                result[f"{section}.{key}"] = value - initial
    result["redundant_reads"] = after["cache"]["async_l3_redundant_reads"] - before["cache"]["async_l3_redundant_reads"]
    result["l3_ready_prefill_yields"] = after["cache"].get("async_l3_ready_prefill_yields", 0) - before["cache"].get("async_l3_ready_prefill_yields", 0)
    for suffix in ("active", "queued"):
        field = f"async_l3_ready_vision_{suffix}_yields"
        result[field] = after["cache"].get(field, 0) - before["cache"].get(field, 0)
    result["restored_tokens"] = after["cache"]["restored_tokens_total"] - before["cache"]["restored_tokens_total"]
    result["l2_ram"] = after["cache"]["l2_ram"]
    result["l1_pool"] = after["cache"]["l1_pool"]
    return result


@dataclass(frozen=True)
class BackgroundOptions:
    vision_first: bool = False
    vision_delay_ms: int = 0
    image_size: int = 1280
    warm_vision: bool = False
    text_words: int = 2304
    text_output: int = 32


def run_with_background(url, model, inputs, load, restore_first=False, options=BackgroundOptions()):
    requests = []
    if load in ("text", "both"):
        task = "Reply with 314." if options.text_output == 32 else (
            "Describe in detail practical methods to inspect and summarize this list.")
        requests.append(("text", body(model, "Read this list:" + " blue" * options.text_words
                                      + "\n" + task, options.text_output)))
    if load in ("vision", "both"):
        requests.append(("vision", jpeg(model, options.image_size, 92)))
    if not requests:
        return group(url, model, inputs), []
    with ThreadPoolExecutor(len(requests) + 1) as pool:
        futures = []
        initial_vision_starts = status(url)["vision"].get("encoder_starts")
        if options.vision_first:
            name, req = requests.pop()
            assert name == "vision"
            vision = pool.submit(http_stream_chat, url, req, 180)
            futures.append((name, vision))
            deadline = time.monotonic() + 10
            while True:
                st = status(url)
                starts = st["vision"].get("encoder_starts")
                if (st["vision"]["encoding"] and initial_vision_starts is not None
                        and starts is not None and starts > initial_vision_starts):
                    break
                if vision.done() or time.monotonic() >= deadline:
                    raise AssertionError("image encoding was not active before foreground arrival")
                time.sleep(.002)
        target = pool.submit(group, url, model, inputs) if restore_first else None
        deadline = time.monotonic() + 10
        pending_at_background = None
        if target is not None:
            while True:
                st = status(url)
                if (st["cache"]["async_l3_restores_inflight"] or st["active_sequences"]
                        or st["waiting_sequences"]):
                    pending_at_background = st["cache"]["async_l3_restores_inflight"]
                    break
                if time.monotonic() >= deadline or target.done():
                    raise AssertionError("foreground workload finished before background arrival")
                time.sleep(.002)
        for name, req in requests:
            if name == "vision" and options.vision_delay_ms:
                time.sleep(options.vision_delay_ms / 1000)
            futures.append((name, pool.submit(http_stream_chat, url, req, 180)))
        # Keep the canonical output order independent of the arrival order.
        futures.sort(key=lambda pair: pair[0])
        if target is None:
            while True:
                st = status(url)
                active = load not in ("text", "both") or st["active_sequences"] > 0
                encoding = load not in ("vision", "both") or st["vision"]["encoding"] > 0
                if active and encoding:
                    break
                if time.monotonic() >= deadline or any(f.done() for _, f in futures):
                    raise AssertionError("background workload did not overlap restore")
                time.sleep(.005)
            replies = group(url, model, inputs)
        else:
            replies = target.result()
        background = []
        for name, future in futures:
            result = future.result()
            usage = result["usage"]
            signature = [result["content"], result["reasoning"], result["finish_reason"],
                         [call["function"] for call in result["tool_calls"]],
                         usage["completion_tokens"]]
            digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
            background.append(dict(kind=name, ttft_ms=result["ttft_ms"],
                                   total_ms=result["total_ms"],
                                   tokens=usage["completion_tokens"], digest=digest,
                                   foreground_reads_pending=pending_at_background,
                                   prompt=usage["prompt_tokens"],
                                   cached=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)))
    return replies, background


def process_io():
    pid, = Path("/proc/thread-self/children").read_text().split()
    proc = Path("/proc") / pid
    io = dict(line.split(":") for line in (proc / "io").read_text().splitlines())
    return {k: int(io[k]) for k in ("read_bytes", "write_bytes", "rchar", "wchar")}


def sample_memory(cards, pid, stop, samples):
    paths = [Path("/sys/bus/pci/devices") / card["pci"].lower() for card in cards]
    page_size = os.sysconf("SC_PAGE_SIZE")
    while True:
        rss = int((Path("/proc") / pid / "statm").read_text().split()[1]) * page_size
        vram = [int((p / "mem_info_vram_used").read_text()) for p in paths]
        samples.append((rss, vram))
        if stop.is_set():
            return
        stop.wait(.05)


def phase(url, inputs, cards, load="none", restore_first=False, options=BackgroundOptions()):
    before = wait_idle(url)
    if options.warm_vision and load in ("vision", "both"):
        # Distinct, smaller fixture to load scratch without warming the measured embedding.
        http_stream_chat(url, jpeg(before["model_id"], 384, 83), 180)
        before = wait_idle(url)
    phase_start = None
    def run():
        nonlocal phase_start
        phase_start = time.time()
        replies, background = run_with_background(
            url, before["model_id"], inputs, load, restore_first, options)
        return replies, background, wait_idle(url)
    before_io = process_io()
    pid, = Path("/proc/thread-self/children").read_text().split()
    stop = threading.Event()
    memory = []
    with ThreadPoolExecutor(1) as pool:
        sampler = pool.submit(sample_memory, cards, pid, stop, memory)
        try:
            (replies, background, after), costs = window(cards, run)
        finally:
            stop.set()
            sampler.result()
    after_io = process_io()
    costs.update({f"process_{k}": value - before_io[k] for k, value in after_io.items()})
    costs["rss_peak"] = max(sample[0] for sample in memory)
    costs["vram_peak"] = [max(sample[1][i] for sample in memory) for i in range(len(cards))]
    costs["memory_samples"] = len(memory)
    if after["total_requests_submitted"] - before["total_requests_submitted"] != len(inputs) + len(background):
        raise AssertionError("wrong request count")
    costs["target_batch_tokens_per_second"] = 1000 * len(replies) / max(
        reply["total_ms"] for reply in replies)
    costs["phase_tokens_per_second"] = 1000 * (
        len(replies) + sum(reply["tokens"] for reply in background)) / costs["elapsed_ms"]
    return dict(replies=replies, background=background, phase_start_epoch=phase_start,
                **costs, **delta(before, after))


def prefixes(length, slots):
    return [[3000 + i] + [1200 + j % 17 for j in range(length - 1)]
            for i in range(slots)]


def release_private_file_pages():
    # Issue best-effort DONTNEED only for the current disposable trial
    # payloads. Do not alter the files or the global kernel page cache.
    root = Path(os.environ["TMPDIR"]).resolve(strict=True)
    candidates = [child for child in root.iterdir()
                  if child.is_dir() and not child.is_symlink()
                  and (child / "entries").is_dir() and (child / "blocks").is_dir()]
    if len(candidates) != 1:
        raise AssertionError("expected exactly one private cache below TMPDIR")
    count = 0
    for subdir in ("entries", "blocks"):
        for path in (candidates[0] / subdir).rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            if candidates[0] not in path.resolve(strict=True).parents:
                raise AssertionError("file is outside the private cache")
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                count += 1
            finally:
                os.close(fd)
    return count


def trial(start, advance, spill, cards, profile, length, gain, slots, tier, shared, load, pressure,
          cold_files, restore_first, suffix_tokens, options=BackgroundOptions()):
    base = prefixes(length, 1 if shared else slots)
    # Identical requests across arms, with distinct first tokens per slot to
    # prevent accidental cross-slot cache sharing.
    targets = [base[i % len(base)] + [4000 + i] * suffix_tokens for i in range(slots)]
    cold_url = start(profile)
    if status(cold_url)["cache"]["l3_nvme"]["entries"]:
        raise AssertionError("expected a fresh private L3")
    cold = phase(cold_url, targets, cards, load, restore_first, options)
    if not shared and load == "none" and cold["restored_tokens"]:
        raise AssertionError("cold reference unexpectedly reused a prefix")
    advance()

    url = start(profile)
    if status(url)["cache"]["l3_nvme"]["entries"]:
        raise AssertionError("expected a fresh private L3")
    prime = phase(url, base, cards)
    ram_prime = None
    filler = [[6000 + i] + [1200 + j % 19 for j in range(length - 1)]
              for i in range(pressure)]
    fill = []
    for i in range(0, pressure, slots):
        fill.append(phase(url, filler[i:i + slots], cards))
    advised = 0
    if tier == "l3":
        if cold_files:
            advised = release_private_file_pages()
        advance()
        url = start(dict(profile, reopen_l3=True))
        if length >= 64 and not status(url)["cache"]["l3_nvme"]["entries"]:
            raise AssertionError("no checkpoint survived reopen")
        if gain < length:
            # Populate RAM only to the shorter prefix after reopening L3.
            ram_prime = phase(url, [tokens[:length - gain] for tokens in base], cards)
    elif tier == "l2":
        if not spill():
            raise AssertionError("no L1 blocks spilled")
    hit = phase(url, targets, cards, load, restore_first, options)
    followup = phase(url, [base[i % len(base)] + [5000 + i] * suffix_tokens for i in range(slots)], cards)
    advance()
    if [r["digest"] for r in cold["replies"]] != [r["digest"] for r in hit["replies"]]:
        raise AssertionError("cache changed generated token or top-five logprobs")
    if [r["digest"] for r in cold["background"]] != [r["digest"] for r in hit["background"]]:
        raise AssertionError("background workload output changed")
    return dict(cold=cold, prime=prime, ram_prime=ram_prime, fill=fill, hit=hit, followup=followup, advised_files=advised)


def same_chat_trial(start, advance, spill, cards, profile, length, tier):
    messages = [dict(role="user", content="Read this list:" + " green" * length
                     + "\nReply with the number 713.")]
    url = start(profile)
    cold = phase(url, [messages], cards)
    if tier == "l3":
        advance()
        url = start(dict(profile, reopen_l3=True))
    elif tier == "l2":
        if not spill():
            raise AssertionError("no L1 blocks spilled")
    hit = phase(url, [messages], cards)
    changed = [dict(role="user", content="Read this list:" + " green" * length
                    + "\nReply with the number 719.")]
    followup = phase(url, [changed], cards)
    advance()
    if cold["replies"][0]["digest"] != hit["replies"][0]["digest"]:
        raise AssertionError("identical chat replay changed output")
    return dict(cold=cold, prime=cold, ram_prime=None, fill=[], hit=hit, followup=followup)


def dialogue_trial(start, advance, spill, cards, profile, length, tier, turn):
    # The first and last message boundaries already receive special
    # treatment. Change an interior continuation after a shared assistant
    # turn to expose the extra checkpoint and write costs.
    messages = [dict(role="system", content="Respond with the requested number.")]
    for i, word in enumerate(("gold", "blue", "green", "white")):
        messages.extend([
            dict(role="user", content=f"Example {i}:" + f" {word}" * length + "\nReply 7."),
            dict(role="assistant", content="7"),
        ])
    prime = messages + [dict(role="user", content="Reply 314.")]
    target = messages[:1+2*turn] + [dict(role="user", content="Reply 316.")]
    sibling = messages[:1+2*turn] + [dict(role="user", content="Reply 319.")]
    url = start(profile)
    cold = phase(url, [target], cards)
    advance()
    url = start(profile)
    primed = phase(url, [prime], cards)
    if tier == "l3":
        advance()
        url = start(dict(profile, reopen_l3=True))
    elif tier == "l2":
        if not spill():
            raise AssertionError("no L1 blocks spilled")
    hit = phase(url, [target], cards)
    followup = phase(url, [sibling], cards)
    advance()
    if cold["replies"][0]["digest"] != hit["replies"][0]["digest"]:
        raise AssertionError("dialogue prefix changed the output or log probabilities")
    return dict(cold=cold, prime=primed, ram_prime=None, fill=[], hit=hit, followup=followup)


def shared_state_trial(start, advance, cards, profile, length):
    state = [
        dict(role="system", content="Use the supplied facts to answer each request with a single letter."),
        dict(role="user", content="Context:" + " green" * length
             + "\nFrance has Paris as its capital. Tokyo is in Japan."),
    ]
    questions = [
        "Which is the capital of France? A: Paris. B: Tokyo. Answer A or B.",
        "Which is the capital of France? A: Tokyo. B: Paris. Answer A or B.",
        "Is Paris in France? A: Yes. B: No. Answer A or B.",
        "Rate the truth of 'Paris is the capital of France'. A: False. B: Unknown. C: True.",
        "Is Tokyo the capital of France? A: Yes. B: No. Answer A or B.",
    ]
    messages = [state + [dict(role="user", content=q)] for q in questions]
    url = start(profile)
    replies = [phase(url, [msg], cards) for msg in messages]
    advance()
    url = start(dict(profile, reopen_l3=True))
    reopened = [phase(url, [msg], cards) for msg in (messages[0], messages[-1])]
    advance()
    return dict(cold=replies[0], prime=replies[0], ram_prime=None, fill=[],
                hit=replies[1], followup=replies[2], questions=replies[:4],
                changed=replies[4], reopened=reopened)


def run(args):
    cards = probe(args.hardware)
    references = {}
    background_options = BackgroundOptions(args.vision_first, args.vision_delay_ms, args.image_size,
                                           args.warm_vision, args.text_words, args.text_output)
    with profiles(args.binary, args.config) as (start_engine, spill, advance_engine):
        def control(command):
            if args.coordinate:
                print(command, flush=True)
                if input() != "ok":
                    raise RuntimeError("external trial controller failed")

        def start(profile):
            check_power(cards, args.power_limit)
            url = start_engine(profile)
            control(f"CONTROL start {url}")
            return url

        def advance():
            control("CONTROL stop")
            advance_engine()
            check_power(cards, args.power_limit)

        for round_idx in range(args.rounds):
            lengths = args.lengths if round_idx % 2 == 0 else reversed(args.lengths)
            for length in lengths:
                slot_order = args.slots if round_idx % 2 == 0 else reversed(args.slots)
                for slots in slot_order:
                    gains = [min(n, length) for n in args.gains]
                    for gain in sorted(set(gains), reverse=bool(round_idx % 2)):
                        boundaries = [
                            {},
                            dict(penultimate_boundary_min_tokens=1024),
                            dict(penultimate_boundary_min_tokens=1024, penultimate_boundary_persist_on_reuse=True),
                            dict(interior_boundaries=True),
                        ] if args.boundary_compare else [{}]
                        options = [(tier, n, recheck, short, boundary, ready_yield, vision_mode, io_threads) for tier in args.tiers
                                   for n in (args.thresholds if tier == "l3" else [64])
                                   for recheck in ([False, True] if args.recheck and tier == "l3"
                                                   else [args.profile.get("async_l3_recheck_gain", False)])
                                   for short in ([0, 8000] if args.admission_compare else [None])
                                   for boundary in boundaries
                                   for ready_yield in ([False, True] if args.yield_l3_compare else [None])
                                   for vision_mode in (args.l3_vision_modes or [None])
                                   for io_threads in (args.io_threads or [None])]
                        if round_idx % 2:
                            options.reverse()
                        for tier, threshold, recheck, short, boundary, ready_yield, vision_mode, io_threads in options:
                            if tier != "l3" and gain != length:
                                continue
                            profile = dict(args.profile, park=tier == "parked",
                                           async_l3_min_gain_tokens=threshold,
                                           async_l3_recheck_gain=recheck)
                            if short is not None:
                                profile.update(short_us_per_mib=short, short_max_tokens=63)
                            profile.update(boundary)
                            if ready_yield is not None:
                                profile.update(yield_l3_ready=ready_yield)
                            if vision_mode is not None:
                                profile.update(yield_l3_ready=True, yield_l3_vision_mode=vision_mode)
                            if io_threads is not None:
                                profile.update(l3_io_threads=io_threads)
                            if args.shared_state:
                                if slots != 1 or gain != length:
                                    continue
                                result = shared_state_trial(start, advance, cards, profile, length)
                                digests = [item["replies"][0]["digest"] for item in
                                           result["questions"] + [result["changed"]] + result["reopened"]]
                                if references.setdefault(length, digests) != digests:
                                    raise AssertionError("shared-state replies changed across profiles")
                            elif args.same_chat:
                                if slots != 1 or gain != length:
                                    continue
                                result = same_chat_trial(start, advance, spill, cards, profile, length, tier)
                            elif args.dialogue_turn:
                                if slots != 1 or gain != length:
                                    continue
                                result = dialogue_trial(start, advance, spill, cards, profile,
                                                        length, tier, args.dialogue_turn)
                                key = (length, args.dialogue_turn)
                                digests = [result[phase]["replies"][0]["digest"] for phase in ("cold", "hit", "followup")]
                                if references.setdefault(key, digests) != digests:
                                    raise AssertionError("dialogue replies changed across profiles")
                            else:
                                result = trial(start, advance, spill, cards, profile,
                                               length, gain, slots, tier, args.shared, args.load, args.pressure,
                                               args.cold_files, args.restore_first, args.suffix_tokens, background_options)
                                if args.yield_l3_compare or args.l3_vision_modes:
                                    key = (length, gain, slots, tier, args.suffix_tokens)
                                    signatures = [
                                        (tuple(reply["digest"] for reply in result[phase]["replies"]),
                                         tuple(reply["digest"] for reply in result[phase]["background"]))
                                        for phase in ("cold", "hit", "followup")
                                    ]
                                    if references.setdefault(key, signatures) != signatures:
                                        raise AssertionError("ready-L3 yield changed foreground or background output")
                            print(json.dumps(dict(round=round_idx, length=length, gain=gain,
                                                  slots=slots, tier=tier, threshold=threshold,
                                                  shared=args.shared, recheck=recheck, load=args.load, pressure=args.pressure,
                                                  dialogue_turn=args.dialogue_turn, same_chat=args.same_chat, shared_state=args.shared_state,
                                                  cold_files=args.cold_files, restore_first=args.restore_first,
                                                  suffix_tokens=args.suffix_tokens, vision_first=args.vision_first,
                                                  vision_delay_ms=args.vision_delay_ms, image_size=args.image_size,
                                                  warm_vision=args.warm_vision, text_words=args.text_words,
                                                  text_output=args.text_output, power_limit_w=args.power_limit, profile=profile, **result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--profile", type=json.loads, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--power-limit", type=float, default=140,
                        help="required limit per board in watts; checked, never changed")
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 448, 2048])
    parser.add_argument("--gains", nargs="+", type=int, default=[64, 236, 2048])
    parser.add_argument("--slots", nargs="+", type=int, default=[1])
    parser.add_argument("--tiers", nargs="+", choices=("l1", "l2", "parked", "l3"),
                        default=["l1", "l2", "parked", "l3"])
    parser.add_argument("--thresholds", nargs="+", type=int, default=[64, 256, 1048576])
    parser.add_argument("--io-threads", nargs="+", type=int, help="Compare L3 read and write worker counts")
    parser.add_argument("--shared", action="store_true", help="Use shared-prefix concurrent siblings")
    parser.add_argument("--recheck", action="store_true", help="Compare the ready-read RAM recheck")
    parser.add_argument("--yield-l3-compare", action="store_true", help="Compare yielding to verified short L3 restores")
    parser.add_argument("--l3-vision-modes", nargs="+", type=int, choices=(0, 1, 2, 3, 4, 5),
                        help="Compare guarded, running encoder, preserved dispatch, joined, and checkpoint resume")
    parser.add_argument("--vision-first", action="store_true", help="Start vision before foreground L3 and long text")
    parser.add_argument("--vision-delay-ms", type=int, default=0, help="Delay the image after the text submission")
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--warm-vision", action="store_true", help="Warm the vision scratch with a distinct image")
    parser.add_argument("--text-words", type=int, default=2304, help="Synthetic long text input length")
    parser.add_argument("--text-output", type=int, default=32, help="Long text output budget; 32 selects the one-line answer")
    parser.add_argument("--suffix-tokens", type=int, default=8, help="New raw tokens after the disk prefix")
    parser.add_argument("--restore-first", action="store_true", help="Submit the foreground before the background workload")
    parser.add_argument("--load", choices=("none", "text", "vision", "both"), default="none")
    parser.add_argument("--pressure", type=int, default=0, help="Distinct synthetic fillers before the target replay")
    parser.add_argument("--admission-compare", action="store_true", help="Compare eager writes and the 63-token short policy")
    parser.add_argument("--cold-files", action="store_true", help="Advise away private L3 payload pages before reopen")
    parser.add_argument("--shared-state", action="store_true", help="Serial synthetic classification questions with a common state")
    parser.add_argument("--boundary-compare", action="store_true", help="Compare normal, extra, reused-persisted and all interior boundaries")
    parser.add_argument("--same-chat", action="store_true", help="Replay an identical multi-message-template chat request")
    parser.add_argument("--dialogue-turn", type=int, choices=(2, 3), help="Replay a changed interior dialogue turn")
    parser.add_argument("--coordinate", action="store_true", help="Synchronize profile start/stop with a separate controller")
    args = parser.parse_args()
    if args.power_limit <= 0:
        parser.error("power limit must be positive")
    if args.rounds < 1 or args.pressure < 0 or args.suffix_tokens < 1:
        parser.error("rounds and suffix length must be positive and pressure nonnegative")
    if any(n < 1 for n in args.lengths) or any(n < 64 for n in args.gains + args.thresholds):
        parser.error("lengths must be positive; gains and thresholds must be at least one KV block")
    if any(not 1 <= n <= 8 for n in args.slots):
        parser.error("slot counts must be between one and eight")
    if args.l3_vision_modes and args.yield_l3_compare:
        parser.error("choose one of the two L3 yield comparisons")
    if args.vision_first and (args.load != "both" or not args.restore_first or args.vision_delay_ms):
        parser.error("vision-first needs --load both --restore-first and no image delay")
    if args.vision_delay_ms < 0 or args.image_size < 384 or args.text_words < 256 or args.text_output < 1:
        parser.error("invalid image delay, image size, text length or output budget")
    if args.vision_first and any(n > 6 for n in args.slots):
        parser.error("image-first mixed trials allow at most six foreground requests")
    run(args)
