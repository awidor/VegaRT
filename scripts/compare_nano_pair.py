"""Direct paired Nano profiles on two exclusive GPUs. Emit metrics and digests only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time
import urllib.request

from compare_nano_engine import SCHEDULER
from compare_nano_hardware import integrate
from compare_nano_load import workloads
from compare_nano_resources import process_usage, report
from compare_prefill import body, profiles, wait_idle
from nano_hardware import probe


def stream(url, payload, gate):
    req = urllib.request.Request(url + "/v1/chat/completions",
        json.dumps(dict(payload, stream=True, stream_options={"include_usage": True})).encode(),
        {"Content-Type": "application/json"})
    gate.wait(timeout=10)
    begin = time.monotonic()
    marks, content, probabilities = [], [], []
    usage = finish = None
    with urllib.request.urlopen(req, timeout=90) as reply:
        for line in reply:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError("stream error")
            usage = obj.get("usage") or usage
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                assert not delta.get("reasoning_content") and not delta.get("tool_calls")
                piece = delta.get("content") or ""
                top = (choice.get("logprobs") or {}).get("content") or []
                if piece or top:
                    marks.append(time.monotonic())
                content.append(piece)
                probabilities.extend(top)
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("incomplete stream")
    end = time.monotonic()
    assert finish and usage and marks
    count = usage["completion_tokens"]
    if payload.get("logprobs"):
        assert probabilities and all(p["top_logprobs"] for p in probabilities)
    sig = json.dumps(["".join(content), probabilities, finish, count, usage["prompt_tokens"]], sort_keys=True)
    return dict(digest=hashlib.sha256(sig.encode()).hexdigest(), out=count,
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                start=begin, end=end, first=marks[0], ttft=1000*(marks[0]-begin),
                total=1000*(end-begin), gaps=[1000*(b-a) for a,b in zip(marks,marks[1:])])


def monitor(devices, stop, samples):
    files = [(next(p.glob("hwmon/hwmon*/power1_input")), p/"gpu_busy_percent", p/"mem_info_vram_used")
             for p in devices]
    while True:
        samples.append((time.monotonic(), [[int(f.read_text()) for f in group] for group in files]))
        if stop.is_set():
            return
        stop.wait(.025)


def measure(url, requests, devices):
    before = wait_idle(url)
    assert not before["total_requests_submitted"] and before["max_active_slots"] == 8
    stop, samples = threading.Event(), []
    n = len(requests)
    with ThreadPoolExecutor(n+1) as pool:
        watcher = pool.submit(monitor, devices, stop, samples)
        try:
            cpu, rss = process_usage()
            gate = threading.Barrier(n)
            result = [p.result() for p in [pool.submit(stream, url, req, gate) for req in requests]]
            after = wait_idle(url)
            cpu_end, rss_end = process_usage()
        finally:
            stop.set()
            watcher.result()
    data = report(before, after)
    data["published"] -= before["cache"]["l3_nvme"]["published_bytes"]
    duration = max(s["end"] for s in result) - min(s["start"] for s in result)
    decode = max(s["end"] for s in result) - min(s["first"] for s in result)
    gaps = [v for s in result for v in s["gaps"]]
    output = sum(s["out"] for s in result)
    joules = [integrate([(t,row[i][0]*1e-6) for t,row in samples]) for i in range(2)]
    busy = [integrate([(t,row[i][1]*.01) for t,row in samples]) for i in range(2)]
    assert len(samples) >= 2 and output > 0
    data.update(cpu=cpu_end-cpu, rss_start=rss, rss_end=rss_end,
                vram=[max(row[i][2] for _,row in samples) for i in range(2)],
                board_j=joules, busy_s=busy, j_per_output=sum(joules)/output, samples=len(samples),
                digest=[s["digest"] for s in result], ttft=statistics.median(s["ttft"] for s in result),
                worst=max(s["ttft"] for s in result), wall=1000*duration, output=output,
                cached=sum(s["cached"] for s in result), interval=statistics.mean(gaps) if gaps else None,
                itl=1000*sum(s["end"]-s["first"] for s in result)/(output-n) if output>n else None,
                decode_rate=(output-n)/decode if output>n else None, rate=output/duration,
                service_rate=(output+data["prefill_tokens_total"])/duration,
                prefill_rate=data["prefill_tokens_total"]/data["prefill_busy_secs"] if data["prefill_busy_secs"] else None)
    return data


def run(args):
    devices = [Path("/sys/bus/pci/devices")/c["pci"].lower() for c in probe(args.probe)]
    assert len(devices)==2
    arms = [("A",args.reference,args.old_config),("B",args.candidate,args.config)]
    seen = {}
    for rnd in range(args.rounds):
        for arm,binary,config in arms[::1 if rnd%2==0 else -1]:
            with profiles(binary,config) as (start,_,advance):
                for case in ["decision","long","text","mixed","l3"]:
                    for n in ([1] if case in ("decision","long") else [1,2,4,8]):
                        url=start(SCHEDULER)
                        initial=wait_idle(url)
                        model=initial["model_id"]
                        assert not initial["cache"]["l3_nvme"]["entries"]
                        requests=workloads(model,n,"greedy",96,851)
                        if case=="mixed":
                            for i in range(0,n,2):
                                requests[i].update(logprobs=True,top_logprobs=5)
                        if case=="decision":
                            requests=[dict(body(model," green"*72+" Is Paris in France? Reply Yes or No.",1),
                                           logprobs=True,top_logprobs=1,allowed_token_ids=[26875,4513])]
                        if case=="long":
                            requests=[body(model,"Context:"+" green"*2304+" Write a long essay about forestry.",96)]
                        if case=="l3":
                            req=dict(body(model," blue"*448+" Reply with the number 7.",1),
                                     logprobs=True,top_logprobs=5)
                            prime=stream(url,req,threading.Barrier(1))
                            assert wait_idle(url)["cache"]["l3_nvme"]["writes"]>0
                            advance()
                            url=start(dict(SCHEDULER,reopen_l3=True))
                            requests=[req]*n
                        data=measure(url,requests,devices)
                        if case=="l3":
                            assert data["cached"]>=448*n and data["digest"]==[prime["digest"]]*n
                        assert seen.setdefault((case,n),data["digest"])==data["digest"],(case,n,arm,rnd)
                        print(json.dumps(dict(arm=arm,case=case,n=n,rnd=rnd,**data)),flush=True)
                        advance()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","candidate","old-config","config","probe"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--rounds",type=int,default=2)
    run(parser.parse_args())
