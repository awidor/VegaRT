# VegaRT optimization results

This page records measured changes to **NemoChonk Nano 95B-A7B** on two
AMD Instinct MI50s. Start with the workload closest to yours. See the
[Qwen measurements](README.md#qwen-results) for the other backend.

| Goal | Finding on the tested hardware | Setting to evaluate |
| --- | --- | --- |
| Keep short requests responsive during prefill | Mean wait fell from 449 to 292 ms beside three streams. | [Short completed prompts first](#prefill-and-cache-reuse) |
| Reduce image latency and energy | At 1,280 × 720 the response fell from 19.38 to 6.34 s and board energy from 4.07 to 1.42 kJ. | [Tiled Nano encoder](#native-nano-vision-kernels) |
| Keep text responsive during image encoding | The first of three short questions waited 142 instead of 1,700 ms. | [Parallel vision without a CU mask](#vision-and-text-concurrency) |
| Reduce decode transfers | The 72-token sampling trial transferred 1 MiB of dense logits instead of 140 MiB. | [GPU sampling and adaptive drafts](#sampling-and-draft-depth) |
| Balance throughput and energy | Automatic verification reduced total time by 1.8% and estimated board energy per token by 6.4% across five cases. | [Batch mode 3](#verification-across-two-stages) |
| Speed up long prompts | The revised kernels reduced time for a 2,341-token input and 72-token output by 16.4%. Q8 contributed the largest saving. | [Individual contributions](#one-change-at-a-time-in-the-full-model) |
| Speed up prefill further | Activations in LDS reduced cold prefill time and board energy by 13%. | [Local tiles](#activations-in-local-memory) |
| Reduce model startup time | Overlapping weight uploads saved 0.74 s per warm start at higher board energy. | [Weight upload](#weight-upload) |
| Reduce launch and copy overhead | Graph replay, extra copy streams and cooperative launches had no consistent end-to-end advantage. | [Direct launches](#hip-graphs) and the [standard stage link](#stage-transfers-and-launches) |

These are separate experiments. Their gains cannot be added. The
[configuration defaults](crates/vegart-core/src/config.rs) leave the optional
Nano optimizations off or at zero. The settings below describe trial choices.
See [how to reproduce the trials](#reproducing-the-trials) and
[how to maintain these results](#updating-this-record).

## Measurement conventions

- Two 32 GB MI50s, `gfx906`, wave64, 60 compute units (CUs) each, **180 W per
  card**. The [native pack](README.md#nemochonk-nano-95b-a7b) has MXFP4 experts,
  Q8 projections and a multi-token prediction (MTP) head. Eight slots share
  the KV pool. The full window holds 1,048,576 tokens including output.
- Synthetic inputs, isolated loopback server and uncontested GPUs. The trial
  driver keeps weights resident and recreates the engine with empty prefix
  caches between profiles. Restore probes deliberately reuse cached data.
  Record revisions and flags when comparing builds. A later kernel or
  scheduler can change the ranking.
- Wall time includes prefill and the local HTTP round trip. For a group it
  ends with the last reply. Time to first content starts at submission of
  that request. Decode time starts at the first token. A gap between stream
  events can span multiple tokens.
- Timing tables report milliseconds unless marked otherwise. Paired trials
  generally ran twice per setting in opposite order. Small differences in
  these samples warrant repeat measurements. Energy estimates integrate
  both boards' power readings at roughly 50 ms intervals, including prompt
  processing, and exclude the rest of the system.
- The seeded text trials use temperature 1, top-p 0.95, top-k 20 and min-p
  0.005 unless specified. Mixed groups alternate seeded and greedy streams.
  Thinking is disabled for these microbenchmarks. The long tool workload
  uses thinking and tools.

## Nano baseline at 160 W per board

Reference for later changes, measured on two MI50s at 160 W per board. The
trial binary came from the same build as the engine in production use
(`f46d47f`, unchanged engine code since). Eight slots, the full one-million
context, private L3, clocks held high and thinking off except for the tool
dialogue. Each trial used a fresh engine on one model load. All repeats of a
case gave one output digest. Boards were checked before and after each trial,
and no power sensor read had to be retried. Energy is the integral of both
board sensors. Whole-system energy was not measured.

| Workload | Runs | Median result | Both boards (J) | CPU (s) |
| --- | ---: | --- | ---: | ---: |
| Cold 2.3k prompt, eight output tokens | 4 | 3,128 ms; repeat from cache 60 ms | 900 | 1.30 |
| Short question 450 ms into a solo prefill | 4 | 322 ms; long request 3,221 ms | 888 | 1.27 |
| Three streams, long prefill and short question | 4 | short 379 ms; longest stream gap 278 ms | 1,608 | 4.97 |
| Decision on a 2.3k state | 4 | cold 3,210 ms; second question 58 ms | 917 | 1.40 |
| 1280-pixel image beside three questions | 4 | encoding 4,990 ms; image answer 6,622 ms | 1,383 | 7.25 |
| One stream, 384 tokens | 4 | 82.8 tokens/s | 1,003 | 5.03 |
| Three streams, 384 tokens each | 4 | 144.5 tokens/s | 1,760 | 8.36 |
| Eight streams, 384 tokens each | 4 | 191.1 tokens/s | 2,880 | 13.69 |
| Tool dialogue, 17.7k prompt, two turns | 3 | first token 24,154 ms, then 2,148 ms | 8,413 | 12.97 |

Except for the warm request and questions beside an image, elapsed times
repeated within 2.1% of their mean. The energy row includes every request
of a case, including its cached repeat.

Raw restores ran three times per length and tier. Times are medians to the
first token.

| Prefix | Cold (ms) | RAM hit (ms) | L3 hit (ms) |
| --- | ---: | ---: | ---: |
| 448 tokens | 626 | 40 | 64 |
| 2,048 tokens | 2,619 | 44 | 73 |

The private L3 files were still in the host page cache, so the last column
is not a cold NVMe read.

**Against 180 W.** The same binary and profile had run four sustained cases
at 180 W earlier that day, twice each. Outputs were identical. The order was
not interleaved, so small differences can include drift.

| Case | Time at 180 / 160 W (ms) | Energy at 180 / 160 W (J) |
| --- | ---: | ---: |
| Three mixed streams | 7,828 / 7,991 (+2.1%) | 1,752 / 1,737 (−0.9%) |
| Three number sequences | 5,532 / 5,649 (+2.1%) | 1,408 / 1,367 (−2.9%) |
| Two mixed streams | 6,273 / 6,338 (+1.0%) | 1,415 / 1,382 (−2.3%) |
| Replaced second stream | 6,006 / 6,052 (+0.8%) | 1,317 / 1,309 (−0.6%) |

These cases mostly decode. They say nothing about the cost of the lower
limit for long prefills or images.

**Power limit series.** At `6433a9a` with the production profile, both
boards ran at 180, 170, 160, 150, 140 and 125 W, twice per limit in the
order 160 to 125 W and back, fixed high DPM. All 96 runs matched the
reference digests. Energy is the integral of both board sensors during each
workload; idle and tail power do not depend on the limit and are excluded.

| Limit per board | Energy, mean of 8 workloads | Range | Time, mean of 7 | Range | Peak junction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 180 W | +5.4 % | 0 to +7.4 % | −2.2 % | −3.5 to +0.4 % | 87 °C |
| 170 W | +3.5 % | −0.1 to +7.3 % | −0.7 % | −1.9 to +0.6 % | 83 °C |
| **160 W** | reference | | reference | | 80 °C |
| 150 W | −3.1 % | −6.3 to −1.0 % | +1.9 % | −0.3 to +3.5 % | 78 °C |
| 140 W | −5.5 % | −7.7 to −3.6 % | +3.8 % | +0.9 to +5.9 % | 75 °C |
| 125 W | −10.8 % | −13.5 to −8.7 % | +8.3 % | +2.6 to +11.7 % | 71 °C |

The workloads are those of the table above except eight streams. The cold
prompt's elapsed time was bimodal and is left out of the time mean. A single
384-token stream stayed within 1 % of its 160 W time down to 140 W and lost
2.6 % at 125 W, for 4.9 and 9.0 % less energy. The tool dialogue (+10.2 %)
and the HD image (+11.7 %) slowed most at 125 W. The second board averaged
1–14 W above each limit under load, and single one-second samples of
`power1_input` exceeded every limit.

| Limit | 17.7k prefill | Tool first token, turn 1 / 2 | Cold decision | One stream | Three streams |
| --- | ---: | ---: | ---: | ---: | ---: |
| 180 W | 877 tok/s | 20.13 / 1.86 s | 2,680 ms | 81.5 tok/s | 145.3 tok/s |
| 160 W | 843 tok/s | 20.94 / 1.94 s | 2,777 ms | 81.9 tok/s | 145.0 tok/s |
| 140 W | 800 tok/s | 22.08 / 2.05 s | 2,929 ms | 81.2 tok/s | 141.9 tok/s |
| 125 W | 758 tok/s | 23.29 / 2.15 s | 3,085 ms | 79.9 tok/s | 137.6 tok/s |

Prefill follows the core clock, which averaged 1,440, 1,366 and 1,293 MHz
at 160, 140 and 125 W. The memory clock stayed at 1,000 MHz at every
limit, and decode barely moved: one stream used 2.69 J per token at 160 W
and 2.56 J at 140 W.

**Stage time by decode width.** Target-only decode with a constant number of
rows, two runs per width, 120 or more launches per run. The final column is
the ideal throughput ratio of two half groups that alternate between the
stages. It excludes transfers, readback and host work.

| Rows | Stage 0 (ms) | Stage 1 (ms) | Sweep, host view (ms) | Alternating bound |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.46 | 6.25 | 12.11 | – |
| 2 | 6.84 | 7.97 | 15.18 | 1.18 |
| 3 | 8.42 | 9.39 | 18.21 | 1.20 |
| 4 | 9.88 | 11.32 | 21.70 | 1.33 |
| 5 | 12.43 | 16.20 | 29.13 | 1.61 |
| 6 | 13.36 | 17.04 | 30.89 | 1.62 |
| 7 | 14.39 | 18.01 | 32.95 | 1.53 |
| 8 | 15.41 | 19.01 | 34.93 | 1.52 |

Stage time is far from proportional to rows, yet alternation across steps
remains worth a trial from four rows. The fifth row adds 4.9 ms on stage 1
and 2.6 ms on stage 0. A second pass over the weights of the vocabulary head
and other four-row kernels is a plausible cause and was not isolated here.
Removing that step would also lower the bound for five to eight rows.

A direct 8 GiB read of the model pack reached 585 MB/s. At that rate the two
weight sections take about 93 s from storage, against roughly eight seconds
for the upload of a resident pack.

## Sampling and draft depth

[Greedy trials](scripts/compare_nano_decode.py) at `6373ee9` fixed the draft
depth and disabled adaptive backoff and grammar jumps. With three drafts,
the combined time for prose, code and four concurrent top-1 requests fell
from 3.46 to 2.87 s across two runs per sampler. Dense transfers fell from
328 to 6 MiB, plus 1,548 bytes for selected IDs and status. At zero drafts
the four-request case took 1,080 ms versus 1,316 ms at depth three in the
first GPU run. Prose went the other way, from 820 to 775 ms. Keep draft
depth adaptive when workloads differ.

The [policy trial](scripts/compare_nano_policy.py) at `4d04801` enabled
`nemo_target_only_at = 4` and `nemo_gpu_grammar` together. Two runs per
profile used a 256-token mixed prefill budget and four decode steps.
Median time fell from 1,685 to 1,378 ms for four 40-token requests and
from 650 to 587 ms for strict JSON. Grammar masking reduced dense
device-to-host logits from 59 to 1 MiB and uploaded 57 masks of 32 KiB.
The 1.1% single-request difference was too small to draw a conclusion.

The [load suite](scripts/compare_nano_load.py) at `06204fa` explains the
cutoff. In two runs per profile, suspending drafts saved 28–30% for four
to eight mixed streams of 32 tokens each. Suspending at two also helped
some prose, but hurt predictable continuations. For 48-token number
sequences a greedy pair rose from 1,000 to 1,235 ms and a seeded triple
from 1,777 to 1,915 ms. They accepted 69/71 and 103/107 proposals.
**Count active decoders**, including those sharing a prefill sweep.
Allow drafting again as soon as the count falls below four.

In the [engine comparison](scripts/compare_nano_engine.py) at `4bb64ca`,
each row compares a feature combination with those optional features off
in the same build. Two runs per setting used a 128-token mixed prefill
budget and two decode steps. An independent `06204fa` binary supplied
reference outputs. The 69 runs agreed on the checked outputs.

| Workload | Change | Control (ms) | Trial (ms) |
| --- | --- | ---: | ---: |
| 72 seeded tokens | GPU sampling | 1,437 | 1,192 |
| Same | Adaptive MTP | 1,437 | 1,252 |
| Same | Both | 1,437 | 1,035 |
| 48 tokens, no top-k cap | GPU sampling | 1,098 | 855 |
| Two seeded streams, 48 tokens each | GPU sampling and pipelining | 1,753 | 1,212 |
| Three greedy streams, 48 tokens each | Pipelining | 1,913 | 1,571 |
| Eight mixed streams, 24 tokens each | GPU sampling | 2,230 | 1,705 |

Use the [sampling eligibility rules](README.md#optional-native-nano-optimizations)
when interpreting transfers. Broad distributions and ambiguous numerical
boundaries can trigger CPU fallback. A request for logprobs keeps dense
logits available.

### Greedy windows alongside dense logprob requests

Reference `f2fc742` with timing-only counters, compared with the
[heterogeneous greedy reduction](crates/vegart-hip/src/nemo.rs) in this
revision. Both binaries used two gfx906 MI50s at 180 W each, fixed high
clocks, eight slots, 1,048,576 positions, 64 GiB private L3, adaptive MTP
and target-only at four decoders. Each profile began with cold prefix
caches. Outputs were paired in reference, candidate, candidate, reference
order. The dense cases alternate greedy streams without logprobs and
requests for exact top-five logprobs, with up to 96 output tokens each.
The schema case runs strict JSON and a dense request concurrently.

| Workload | Wall ms | CPU ms | Dense MiB | Host copy ms | Board J |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 streams | 2,432 / 2,242 | 2,435 / 2,235 | 188.5 / 115 | 38.6 / 22.4 | 427 / 407 |
| 4 streams | 4,013 / 3,595 | 4,215 / 3,785 | 384 / 194 | 144.1 / 36.3 | 580 / 573 |
| 8 streams | 6,615 / 5,579 | 6,880 / 5,805 | 765 / 389 | 165.8 / 65.6 | 1,032 / 989 |
| Schema and dense | 1,622 / 1,517 | 1,575 / 1,450 | 155 / 98 | 78.1 / 21.4 | 296 / 261 |

Means of two trials per arm. The eight-stream durations were 6,639 and
6,591 ms against 5,588 and 5,570 ms. Energy in the same order was 1,014
and 1,050 J against 1,071 and 907 J. The stronger repeatability is in
wall time, CPU work and bytes, with board energy variable at this load.
At four streams the worst first-content time of the plain requests was
297/298 versus 319/312 ms and the longest stream gap 70/270 versus
219/216 ms. At eight streams the corresponding measurements were
655/613 versus 595/583 ms and 129/292 versus 129/312 ms. A smaller total
runtime does not guarantee a smaller individual gap.

The eight-stream decode event totals were 1,470/1,773 ms on stages 0/1
versus 1,468/1,769 ms. The GPU reduction also consumes the prior queued
work before the remaining dense readback, so the sharp fall in the
blocking-read counter cannot be treated as pure DMA time. Validation
and host copy time is measured after the readback. The target kernels
and exact CPU probability calculations are unchanged. Stage 1 produces
an unused compact ID for each dense row to preserve original offsets.
Dense rows keep their logits, and grammar masks and token order keep
their existing semantics. Stochastic or combined prefill/decode paths
keep their existing selection rules.

All 68 measurements across 17 workloads matched their paired output
and requested probability digests. For seeded/greedy groups at widths one through eight and standalone
strict JSON, throughput was
within 1% at the medians. Short, long, warm, mixed and concurrent image
workloads used the same private cache and residency sequence per arm.
Three concurrent streams plus a cold 2,304-word input and short arrival
finished in 6.972 / 6.947 s including a warm replay. The mean short
arrival was 364 / 363 ms. Dense transfers were 8 MiB and L3 published
75.33 MiB per run in either arm. Peak VRAM at eight text streams was
30,595 / 30,797 MiB per device. With 640 × 360 image encoding the peaks
were 32,003 / 30,801 MiB. Sampled resident memory includes mapped weights.
No device reservation was added.

The single paired thinking-high tool test used temperature 1, top-p
0.95, top-k 20 and identical seeds. The second turn reused 17,656 of
19,018 prompt tokens after a 17,657-token first turn. Content, reasoning,
tool arguments, finish reasons and token counts matched. Total response
and idle-cache time was 29.916 / 29.911 s, CPU 12.75 / 12.82 s, and board
energy 9.101 / 9.002 kJ. Accepted drafts were 161/239 and 162/236.
Both downloaded 123,159,296 KV bytes and 664,731,648 state bytes and
published 186,525,449 L3 bytes. No performance gain is inferred from
this one pair.

Clippy passed with and without HIP, 247 workspace tests, all 13 GPU
parity tests and the zero-spill audit of 876 gfx906 kernels. The five
live paths passed with zero logprob difference on the long cached
request. A further 22 native-default cases matched by digest including
radix, RAM, NVMe, forks, JSON, sampled batches and images. Both decision
APIs passed probability and ordering checks. The four-seed positive-
temperature probe matched digit histograms and CPU logprobs.

Keep the greedy-window selection under the existing `nemo_gpu_greedy`
control. It reduces CPU and transfer work on heterogeneous batches.
Dense and stochastic fallback remain available. The setting defaults to
off. The additional byte counters distinguish the actual compact wire
rows from the subset of selected tokens. They were added after these
measurements, whose transfer table reports dense bytes. Reverting the revision restores
the previous whole-window policy. See the [cost driver](scripts/compare_nano_costs.py)
and [measurement instructions](README.md#nano-transfer-counters).

### Sampling location, MTP depth and decoder load

The same `f2fc742` timing build compared existing sampling controls on
fresh profiles twice per arm in opposite order. Disabling both device
selectors kept the entire verification row on the CPU. The mixed dense
reference already downloads the greedy neighbours, so it is a useful
control for the new heterogeneous path.

| Workload | Active / CPU wall ms | CPU ms | Dense MiB | Board J |
| --- | ---: | ---: | ---: | ---: |
| 4 alternating greedy and logprob streams | 3,817 / 4,039 | 4,020 / 4,240 | 384 / 384 | 589 / 598 |
| 2 seeded number sequences | 1,214 / 1,785 | 1,135 / 1,710 | 2 / 196 | 273 / 303 |
| Strict JSON | 517 / 574 | 475 / 525 | 1 / 60 | 107 / 125 |

All 12 output digests matched. The remaining dense rows include final
prefill distributions, exact top-logprob normalization, probability
modifiers and stochastic fallback. Replacing the complete CPU probability
calculation would need its own numerical parity proof.

The depth comparison uses the active adaptive profile, the same policy
capped at one or two proposals, and direct target-only decoding. All 64
runs matched by workload. Means of two runs per arm for 96 output tokens
per stream follow. Each cell gives wall ms / board J. `Blend` alternates
seeded and greedy prose or code. `Count` produces seeded numbers with
high proposal acceptance.

| Streams | Adaptive | Cap 1 | Cap 2 | Target |
| --- | ---: | ---: | ---: | ---: |
| Blend 1 | 1,268 / 269 | 1,144 / 242 | 1,237 / 258 | 1,252 / 264 |
| Blend 2 | 1,794 / 398 | 1,587 / 350 | 1,781 / 392 | 1,613 / 335 |
| Blend 3 | 2,548 / 563 | 2,202 / 492 | 2,365 / 530 | 1,999 / 423 |
| Count 1 | 772 / 179 | 936 / 208 | 818 / 186 | 1,273 / 277 |
| Count 2 | 1,218 / 266 | 1,356 / 288 | 1,339 / 295 | 1,666 / 346 |
| Count 3 | 1,606 / 387 | 1,821 / 467 | 1,738 / 429 | 2,045 / 454 |
| Blend 4 | 2,361 / 524 | 2,394 / 525 | 2,365 / 525 | 2,350 / 519 |
| Blend 8 | 3,932 / 909 | 3,888 / 907 | 3,921 / 917 | 3,927 / 905 |

For blended widths one, two and three the adaptive profile accepted
30/78, 168/272 and 216/421 proposals over both runs, with 24, 54 and 104
rollbacks. Cap one accepted 52/84, 138/190 and 170/244, with 32, 52 and
74 rollbacks. At width three direct decoding saved 21.5% wall time and
24.9% board energy. At width two cap one saved 11.5% time and 12.1%
energy, while direct saved 10.1% time and 15.8% energy. For the predictable
counts, adaptive accepted 140/144, 280/288 and 420/432. It was fastest
and used the least energy at all three widths. At width four the load
cutoff pauses proposals in every capped arm. At width eight only a few
proposals are made as the active decoder count falls at the end.

The separate load comparison changes only the pause threshold. The comparison
completed 32 measurements across four workloads and four thresholds. Means of two runs, wall ms / board J.

| Workload | Pause at 3 | Pause at 4 | Pause at 5 | No pause |
| --- | ---: | ---: | ---: | ---: |
| Count 4 | 2,460 / 532 | 2,473 / 547 | 1,997 / 509 | 1,992 / 512 |
| Count 8 | 4,096 / 949 | 4,129 / 956 | 4,149 / 962 | 3,470 / 837 |
| Blend 4 | 2,364 / 503 | 2,365 / 514 | 3,103 / 763 | 3,106 / 743 |
| Blend 8 | 3,929 / 910 | 3,903 / 907 | 3,923 / 913 | 5,255 / 1,327 |

Without the pause, four and eight counting streams accepted 556/578
and 1,102/1,124 drafts. Blended streams accepted 307/619 and 600/1,237,
with 158 and 311 rollbacks. Allowing proposals at four improved the
count case at a corresponding 31% wall-time and 48% energy cost for
blended prose. Removing the pause at eight saved 16% wall time and 12%
board energy for counts, but increased wall time by 35% and energy by
46% for blends. All outputs were identical.

Keep the general cutoff at four and the adaptive depth for now. A new
policy needs to distinguish actual proposal depth and accepted output
work. The current [feedback](crates/vegart-runtime/src/sequence.rs) times
verification until [before rollback and publication](crates/vegart-runtime/src/spec.rs).
Measure after finalization with the actual number of committed tokens,
keep separate direct and per-depth estimates for each decode width, and
probe a small draft window after a load or acceptance change. Board
power is sampled about every 50 ms, too coarse to assign reliably to an
individual decode window. Use paired workload energy to select thresholds
and to quantify exploration overhead before considering a new policy.

### Commit-inclusive MTP depth and board-energy feedback

Reference `91bfc3b`, native Nano with eight slots, 1,048,576 positions,
64 GiB private L3, active cache restore recheck, mode 3 verification,
64-row buffered handoff and a pause at four decoders. No kernel changes.
The candidate contains the previous policy, a group cost policy and an
optional energy-aware policy. All use the same binary and timing counters.
Both MI50 boards were limited to 180 W with fixed high DPM during the
paired tests. Each profile began with cold prefix caches. The order was
legacy, time, energy, then reversed. The external meter sampled board
power about every 50 ms, including prefill and the local HTTP round trip.
It excludes the host's energy. Short and long cases generate up to 96
and 384 tokens per stream. Output digests, including token counts, are
compared at the same seeds and sampling settings.

The legacy feedback ends before state rollback. The candidate measures
from proposal preparation through successful commit or rollback and event
publication, using actual confirmed tokens as the denominator. The
observed decode group holds a uniform requested depth; a changed group,
capacity constraint, grammar or competing workload restarts or bypasses
the cost comparison. This allows group energy to be measured without
assigning shared board power to individual requests. Time estimates use
separate exponentially weighted elapsed time and committed counts for
legal depths. The energy variant reads the two board sensors in a
background worker, pooled only over matching depth windows with at least
three new samples and 100 ms of measured decode work. Encoder overlap,
queued image work, prefill and stale samples discard the energy block.
For depths within 5% of the fastest observed cost, an estimated 5% energy
saving can select the alternative. Extended energy probes are limited to
these close time comparisons and at most one attempt per depth and group.

| Workload | Legacy ms / J | Time ms / J | Energy ms / J |
| --- | ---: | ---: | ---: |
| Blend 1, 96 | 1,285 / 266 | 1,305 / 277 | 1,270 / 272 |
| Blend 2, 96 each | 1,831 / 401 | 1,765 / 384 | 1,836 / 391 |
| Blend 3, 96 each | 2,553 / 576 | 2,275 / 504 | 2,292 / 505 |
| Count 1, 96 | 792 / 179 | 793 / 184 | 800 / 188 |
| Count 2, 96 each | 1,218 / 270 | 1,246 / 278 | 1,267 / 281 |
| Count 3, 96 each | 1,586 / 392 | 1,634 / 398 | 1,683 / 406 |
| Blend 1, 384 | 4,858 / 1,015 | 4,771 / 1,026 | 4,862 / 1,054 |
| Blend 2, 384 each | 7,434 / 1,674 | 6,262 / 1,399 | 6,323 / 1,422 |
| Blend 3, 384 each | 9,693 / 2,221 | 7,931 / 1,757 | 7,927 / 1,774 |
| Count 1, 384 | 2,784 / 628 | 2,834 / 653 | 2,837 / 643 |
| Count 2, 384 each | 4,278 / 999 | 4,354 / 1,012 | 4,413 / 1,014 |
| Count 3, 384 each | 5,569 / 1,427 | 5,600 / 1,463 | 5,695 / 1,443 |

Means of two trials per arm. All 72 output digests matched. For three long
blended streams the time policy saved 18.2% wall time, 11.3% process CPU
and 20.9% board energy. The individual elapsed times were 9,624/9,762 ms
against 7,946/7,916 ms and board energy 2,205/2,236 J against 1,754/1,760 J.
For two long blended streams the savings were 15.8%, 14.2% and 16.4%.
For one long stream the time policy modestly reduced wall and CPU time
but did not reduce board energy. The high-acceptance count workloads
still favoured the legacy mode, with time-policy duration around 0–3%
higher at the tested sizes. Its probes spend additional target-only or
narrow windows before returning to depth three.

For three long blended streams, the group wall cost was 8,181 / 6,621
microseconds per confirmed output (legacy / time). Actual successful
finalization cost was 4.3 / 6.6 microseconds for commit and 44.7 / 16.1
microseconds for rollback. Across two runs accepted proposals fell from
827/1,566 to 294/558, with 403 / 158 rollbacks. The saving comes mainly
from reduced draft and verification work, not from making a rollback
itself faster. For three long predictable streams the corresponding
wall cost was 4,527 / 4,573 microseconds, commit 2.0 / 2.2 and rollback
3.3 / 2.7. Depth three retained most confirmed tokens.

The energy arm actually selected a slower, lower estimated energy depth
for 12, 40 and 76 group windows in the long blended cases at widths one,
two and three. It used 72, 24 and 24 extended energy-probe windows and
measured respectively 486, 1,058 and 1,518 confirmed tokens in stable
energy blocks. The corresponding internal energy estimates were 2,627,
1,728 and 1,446 J per 1,000 confirmed decode tokens. Whole-workload energy
was 2,744, 1,852 and 1,540 J per 1,000 generated tokens, including prefill.
The estimates have different denominators. Compared with time-only,
energy feedback used 2.7%, 1.7% and 1.0% more mean board energy in these
three cases. There is no reproducible additional board-energy saving
from the extra online meter and probes in these trials.

The fixed-depth-reference suite from the same binary repeated prior
results. Two runs per arm for 96 tokens per stream, all 32 digests matched.
Cells give wall ms / board J. `Cap` limits the legacy adaptive window.

| Workload | Legacy | Cap 1 | Cap 2 | Target |
| --- | ---: | ---: | ---: | ---: |
| Blend 1 | 1,268 / 266 | 1,152 / 242 | 1,247 / 264 | 1,271 / 265 |
| Blend 3 | 2,548 / 577 | 2,221 / 483 | 2,376 / 538 | 1,996 / 425 |
| Count 1 | 777 / 181 | 948 / 214 | 821 / 189 | 1,282 / 278 |
| Count 3 | 1,595 / 403 | 1,818 / 453 | 1,762 / 436 | 2,054 / 440 |

The high-load experiment removed the decoder-count pause only for the two
new policies. It starts with a shallow probe at widths of at least four.
At 96 output tokens per stream, all 24 paired tests matched.

| Workload | Active pause at 4 ms / J | Time without pause ms / J | Energy without pause ms / J |
| --- | ---: | ---: | ---: |
| Blend 4 | 2,388 / 522 | 2,577 / 602 | 2,570 / 602 |
| Blend 8 | 3,954 / 916 | 4,220 / 982 | 4,193 / 1,001 |
| Count 4 | 2,472 / 550 | 2,026 / 521 | 2,044 / 491 |
| Count 8 | 4,147 / 957 | 3,500 / 841 | 3,564 / 869 |

The no-pause cost policy limits the regression on mixed text compared with
unrestricted legacy drafting, but still raises response time and board
energy. Four and eight predictable streams can benefit from wider drafts.
The general pause at four is retained. The energy feedback remains
optional and both new controls default to off.

#### Load transitions, prefill, vision and long responses

The complete load and transition suites retain the same synthetic work in
all arms. Means of two trials per arm, total ms / board J. The separate
long-load comparison uses the same legacy pause-four baseline as the
short-load comparison.

| Workload | Active pause at 4 | Time without pause | Energy without pause |
| --- | ---: | ---: | ---: |
| Blend 4, long | 9,251 / 2,105 | 8,725 / 2,008 | 8,793 / 2,027 |
| Blend 8, long | 12,849 / 3,004 | 13,475 / 3,242 | 13,406 / 3,215 |
| Count 4, long | 8,749 / 1,953 | 6,795 / 1,789 | 6,814 / 1,788 |
| Count 8, long | 14,228 / 3,373 | 11,476 / 2,893 | 11,472 / 2,948 |

All 24 digests matched. For the long blended group of four, the phase
with at least four actual decoders took 5,429 versus 5,704/5,666 us
per committed token. Its improved total duration comes from the time
policy below four as requests finish. It does not justify removing the
pause for general loads. For eight long counting streams the actual
high-load cost fell from 4,343 to 3,437/3,443 us per confirmed token.
The predictable group benefits from allowing proposals. General blended
streams incur extra time and energy.

| Workload | Legacy ms / J | Time ms / J | Energy ms / J |
| --- | ---: | ---: | ---: |
| Three decoders with long prefill, short arrival and warm replay | 6,996 / 1,785 | 6,704 / 1,668 | 6,693 / 1,667 |
| Staggered six-stream transition, pause at four | 8,329 / 1,928 | 8,287 / 1,911 | 8,328 / 1,900 |
| Two long decoders, image encoding and short question | 8,462 / 1,938 | 7,529 / 1,744 | 7,840 / 1,783 |
| Long cold and warm decode | 13,570 / 3,160 | 13,386 / 3,124 | 13,504 / 3,160 |
| Four-stream greedy/top-five control at the pause | 3,232 / 554 | 3,392 / 558 | 3,425 / 572 |
| Schema and top-five neighbour | 1,487 / 255 | 1,532 / 228 | 1,542 / 246 |

All 36 outputs matched. The first mixed case reduced short-question TTFT
from 359/364 to 307/301 ms with time feedback. Its KV/GDN/L3 volumes were
14.93/241.50/75.33 MiB in every arm. Concurrent vision reduced total time
11.0% and energy 10.0% in the time arm, with the same 2.36/211.31/32.56 MiB
volumes and 32,003/30,797 MiB peak VRAM on the two devices. The energy
meter excludes encoder overlap, although the external whole-workload
energy includes it. The transition case confirmed the existing
four-decoder pause. Transfers and reservations remain unchanged.

For three long blended streams, aggregate output throughput improved from
118.9 to 145.3 tokens/s. Sampled GPU busy time dropped from 4,398/5,035 to
3,327/4,266 ms, and stage target/draft events from 3,618/5,498 to
3,332/4,047 ms. Peak VRAM stayed near 30,595/30,797 MiB and GDN download
181.12 MiB. The longest first-token wait of those streams was 206/207 ms
against 240/249 ms with time feedback. The maximum inter-event gap was
60/59 versus 125/127 ms. Throughput and energy improve, with a tail-latency
trade-off. For two long blended streams the same time arm reduced worst
TTFT and maximum gap to about 147 and 44 ms in both runs. The dense
four-stream control had zero drafts and zero new policy windows. Its
first-pair timing variations therefore cannot be attributed to choosing
a different MTP depth.

#### First-turn tool decode and workload-dependent timing

A prior two-pair tool comparison of `8ecb4d0` and `91bfc3b` with DPM
`auto` produced the same tool outputs but first-turn decode fell from
77.98/72.78 to 67.28/67.82 tokens/s. The second turn was similar at
83.46/85.57 versus 83.98/83.58. The first-turn prefill took about 23.7 s
in all four runs. Total accepted/proposed counts for both turns were
173/250 and 158/229 on the earlier build, 153/225 and 158/231 on the
later build, with 200/215 and 220/215 decode sweeps. This indicates
variation in verification work but the prior samples do not locate the
individual depth decisions or the actual core clocks by turn.

One controlled six-arm comparison used the same two synthetic turns,
fixed high DPM with the 180 W cap per board, thinking high, temperature 1,
top-p 0.95 and top-k 20. Both reference binaries use their respective
serving profiles. The first turn has 17,657 input and 84 output tokens,
the second 19,018 input and 290 output tokens, with 17,656 cached tokens.
The shared-prefix hint has no role in this tool request. All six arms
produced identical content, reasoning, tool names and arguments, finish
reasons and token counts. The external meter integrates prefill and
decode separately using the recorded stream timestamps. Each cell below
is turn 1 / turn 2.

| Arm | Decode tok/s | Accepted / drafted (turn 1, 2) | Decode sweeps | Decode board J |
| --- | ---: | --- | ---: | ---: |
| `8ecb4d0` | 90.63 / 88.84 | 40/61, 121/178 | 44 / 168 | 200.3 / 712.8 |
| `91bfc3b` | 89.81 / 90.53 | 40/61, 126/180 | 44 / 163 | 192.7 / 711.5 |
| Candidate, legacy policy | 87.86 / 90.52 | 36/56, 126/180 | 48 / 163 | 203.1 / 694.6 |
| Candidate, time feedback | 84.40 / 90.04 | 34/61, 118/165 | 49 / 171 | 215.5 / 712.2 |
| Candidate, energy feedback | 87.16 / 93.15 | 37/63, 128/170 | 46 / 161 | 211.2 / 681.2 |
| Candidate, target only | 74.26 / 73.42 | 0/0, 0/0 | 83 / 289 | 231.0 / 808.6 |

At fixed high DPM the reference first turns used the same 44 sweeps and
114.2 ms of draft events. Stage 0/1 target event times were 368.1/412.9
and 369.5/415.1 ms. The previous first-turn discrepancy did not recur.
The sampled core-frequency means during first decode were 1,325/1,418
MHz versus 1,236/1,405 MHz, within the observed 925–1,725 MHz range on
both cards despite the identical forced-performance setting. Memory
clock readings were 1,000 MHz. No clock limits were raised. These samples
are not cycle counts. The prior DPM records lack comparable per-turn
frequency samples, so they cannot establish a clock-only cause.

The timing-instrumented legacy arm of the same source used four additional
first-turn sweeps and four fewer accepted proposals. The time policy
selected depth one for 62 of 83 confirmed decode tokens in the first
turn, and depth three for ten. Its actual group wall, commit and rollback
costs were 994, 0.56 and 4.30 ms compared with 956, 0.57 and 3.10 ms for
legacy. In the second turn the time policy had 3,213, 2.27 and 9.77 ms,
versus 3,196, 1.85 and 9.34 ms. The energy policy had 963/3,105 ms
of group wall cost in the two turns. These end-to-end costs show that
variation in proposals and target verification dominates the small
absolute rollback-time difference on this fixture. Direct target-only
decoding remains slower and uses more decode energy on both turns.

The code changes between the two deployed revisions concern checkpoint
selection and request metadata, with no change to the MTP controller or
kernels. The fixed-clock comparison therefore supports timing and
adaptive-depth sensitivity as a contributing mechanism. It does not
establish a cause for each earlier `auto` run. The new feedback has no
reproducible first-turn benefit in this single six-arm case. The
first tool diagnostic attempts encountered wait-idle timeouts while
private L3 writes remained pending. The completed comparison records
turn counters after publication and ends the measured interval before
later persistence. It uses the normal private-profile shutdown path.

#### Long-context and measurement-overhead controls

With 4,096 context words and 384 output tokens, two repeats per arm
produced identical digests for both seeded prose and code. Means of two
trials, wall ms / board J.

| Workload | Legacy | Time | Energy |
| --- | ---: | ---: | ---: |
| Prose | 10,564 / 2,791 | 10,656 / 2,800 | 10,659 / 2,807 |
| Code | 10,573 / 2,816 | 10,404 / 2,777 | 10,491 / 2,784 |

The long-context prose fixture did not improve with either rule. Code
showed a small time and energy reduction in both new arms.

A separate original/instrumented/instrumented/original control on the
same 384-token single-stream tasks kept the legacy policy in both arms.
For blended prose the original wall times were 4,789/4,819 ms and the
instrumented times 4,787/4,852 ms. CPU time averaged 5,145 / 5,185 ms
and board energy 1,014 / 1,025 J. For the counting stream the wall times
were 2,767/2,760 and 2,769/2,781 ms, CPU time 2,525 / 2,545 ms and board
energy 627 / 629 J. All eight digests matched. The extra cost counters
are close to neutral in these two cases. The energy policy's online
meter and longer probes are included in its full-workload measurements.

A final targeted repetition added two more trials per arm for the long
three-stream blend and the dense and grammar controls. Means, wall
ms / board J.

| Workload | Legacy | Time | Energy |
| --- | ---: | ---: | ---: |
| Blend 3, 384 | 9,615 / 2,218 | 7,894 / 1,758 | 7,800 / 1,723 |
| Dense 4, paused | 3,381 / 569 | 3,408 / 576 | 3,493 / 572 |
| Schema and dense | 1,578 / 277 | 1,472 / 260 | 1,507 / 248 |

All 18 additional digests matched. For three long blends the two new
policies reproduced the throughput and energy gains. The longer
stream gaps in both time runs and both energy runs appeared immediately
after the first content event (approximately 124–132 ms). Steady
streaming gaps were about 59–63 ms. One of the legacy repetitions also
had a 187 ms first gap. The early-period variability and predictable
stream probe costs remain candidates for improvement. At four dense
streams all six repeated runs had zero drafts and zero policy windows.
The smaller mixed-rule timing differences in those controls lie within
substantial scheduling variation. Across all four long-blend triple
trials energy feedback used about 0.5% less mean board energy than the
time policy, with individual paired differences in opposite directions.
No consistent additional energy advantage is established.

Clippy with and without HIP, 266 Rust workspace/profile tests, 42 Python
tests, all 13 GPU kernel tests and the zero-spill audit of 876 gfx906
kernels passed. Both cost-policy variants passed the five live paths
with zero long-cache logprob difference and both native decision APIs,
including four-seed positive-temperature checks. The 22 native-default
reference cases matched the 44 candidate cases by digest, covering
radix, RAM, NVMe, forks, structured and batched output and images. All
232 completed performance comparisons, including the final six-arm tool
diagnostic and the targeted repeats, matched the reference output of
their workload.

Keep both new settings opt-in with the legacy policy as the default. The
time policy is promising for sustained low-acceptance and mixed text,
including concurrent vision. Global activation needs to account for the
early output gap, small loss on some predictable requests and no first
turn tool speedup. Energy feedback has demonstrated real pooled energy
estimates and selected lower estimates on some windows, without a
consistent additional whole-workload saving over the time-only rule.
Keep the four-decoder pause. A next policy experiment should retain
short direct and wide probes, reduce unnecessary periodic probes while
high acceptance and the maximum-depth advantage persist, and avoid
large changes in depth during the first output events. Validate this
against the same predictable, mixed and two-turn tool cases before
choosing a new default.

### Startup measurements and high-acceptance probe protection

Reference `0106955` with its approved L3-ready yield for text work, two
MI50s at 180 W each, fixed high DPM, eight slots and a private 64 GiB L3.
The prior cost policy is compared on the same binary at zero startup
protection and a 16-window probe period. The new startup arm uses the
legacy per-request selection while any member of a decode group below
four decoders is within its first eight output tokens. Completed uniform
startup windows seed the real commit-inclusive timing estimates. The
protected arm extends the regular 16-window exploration interval to 64
only when all decoders have EMA acceptance of at least 0.85, the maximum
depth has at least two measured windows and it is at least 10% faster
per confirmed token than direct decode. The combined arm uses both.
At high confidence a single measured direct window from startup is
sufficient, extended energy probes are skipped, and a shrinking legal
depth at the request tail does not start a new exploration. Falling
acceptance or an eroding cost advantage ends the protected hold.

Each profile has fresh prefix caches, with workload order reversed on
alternate runs. Cells give mean whole-workload wall ms / board J and
the actual number of cost policy probe windows across two 384-token
runs. This is separate from the legacy startup windows.

| Predictable streams | Legacy | Old cost | Startup | Protected | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 stream | 2,783 / 630 | 2,851 / 646 / 32 | 2,874 / 647 / 28 | 2,809 / 630 / 12 | 2,806 / 637 / 4 |
| 2 streams | 4,249 / 994 | 4,323 / 991 / 28 | 4,347 / 1,000 / 24 | 4,279 / 996 / 16 | 4,320 / 1,002 / 6 |
| 3 streams | 5,547 / 1,434 | 5,585 / 1,439 / 28 | 5,625 / 1,488 / 24 | 5,554 / 1,417 / 16 | 5,552 / 1,443 / 6 |

Combined includes six legacy startup windows in each two-run mean.
It spent 87.5%, 78.6% and 78.6% fewer exploratory cost windows for
widths one, two and three. The corresponding protected windows were
190, 188 and 188. For short 96-token counting streams the old policy
made 12, 14 and 14 cost probes, while combined made zero and used six
legacy startup windows. For the long single counting stream the
combined duration dropped from 2,851 to 2,806 ms and CPU from 2,680 to
2,610 ms. Board energy fell from 646 to 637 J. For widths two and three
the small energy changes are near the measured spread. The predictable
continuations are now much closer to the legacy depth distribution.

For two long blended streams the combined arm took 6,168 / 1,392 J
(ms / J) against the old cost policy's 6,425 / 1,436 and legacy
7,436 / 1,665. Four additional paired triples of 384-token blended
streams took 9,665 / 2,235 (legacy), 7,900 / 1,776 (old cost),
7,958 / 1,794 (startup), 7,893 / 1,775 (protected), and
7,981 / 1,797 (combined). All 110 output digests in this first measurement
phase matched. Thus the savings on sustained blended text were retained
while the high-acceptance exploration effort was substantially reduced.

The initial output gap could not be explained by changing the MTP
warmup alone. The extra first-decode counters separate the delay from
the first emitted token to the start of proposal preparation and the
actual work to publish the next confirmed token. In the first four
triple-blend pairs mean engine wait/work was 39.8/18.8 ms (legacy),
51.6/18.4 ms (old cost) and 56.8/18.5 ms (combined). Maximum external
first gaps were 127, 130 and 137 ms. Later maximum inter-event gaps
were near 60–63 ms. Individual cases with only one coalesced prefill
sweep showed first gaps about 43–54 ms. Cases with two or three
sweeps and an earlier-completed prompt showed its first gap around
125–230 ms. The execution portion of that first decode was consistently
about 19 ms. The gap is primarily scheduling wait while additional
prompts prefill, so the first phase ended at its planned checkpoint
without spending the authorized tool comparison. Production was
restored while a separate early-decode scheduling variant was built.

#### A single immediate first decode after standalone text prefill

The separate scheduler candidate `scheduler.nemo_first_decode_immediate`
allows one decode turn after a standalone prefill when there were no
active decoders at the start of the scheduler tick and a fresh group of
one to three text decoders now has its first output token. It checks for
waiting sequences, image work, active images, grammar and cancellation.
The next actor tick continues with normal admission and prefill. The
separate option defaults to false and works with either MTP policy. The
existing L3-ready yield and decoder-count pause retain their own rules.

The controlled stagger fixture starts one slightly longer text prompt and
submits two short neighbours while it is prefilling. Up to 96 output tokens
per stream, fixed seeds, four trials per arm with reversed order. All 20
output digests matched. Each immediate arm performed exactly one early decode
per trial. Cells give mean times in ms. The first gap is for the deliberately
earlier arrival, and later TTFT is the mean of the other two requests from
their respective submission times.

| Arm | Early first gap | Later TTFT | Group wall ms | CPU ms | Board J |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy | 187.1 | 384.4 | 2,758 | 2,642 | 643 |
| Legacy + immediate | 12.4 | 395.7 | 2,681 | 2,612 | 623 |
| Old cost | 191.7 | 385.6 | 2,429 | 2,488 | 548 |
| Refined cost | 193.0 | 384.2 | 2,374 | 2,420 | 545 |
| Refined cost + immediate | 12.4 | 395.3 | 2,386 | 2,438 | 543 |

The four early first gaps under standalone legacy scheduling were
188.7/184.1/188.4/187.2 ms. With only the immediate scheduler option they
became 12.4/12.5/12.3/12.3 ms. Under refined cost feedback the four gaps
were 187.1/204.2/192.4/188.1 ms, then 12.3/12.6/12.3/12.3 ms using the
immediate scheduler. The later requests waited approximately 11 ms
longer for first content. The earliest request's TTFT was 242.3 / 239.4
ms without / with the legacy immediate option, and 240.1 / 239.1 ms
for the refined pair. The group CPU and energy remained
near the refined policy baseline. Separating the early decode from the
next admission/prefill addresses the scheduling part of the gap even
with the original MTP policy. It uses no new cache reservation.

#### Long-group and tool controls after the scheduler change

Two fresh-cache repeats of the five arms on three long blended streams
also matched by digest. Mean first gaps include all three streams, so the
ordinary simultaneous-arrival timing is more variable than the controlled
stagger fixture. Board energy and throughput include all 1,152 generated
tokens per run.

| Arm | Mean first gap / maximum ms | Later max gap ms | Wall ms / Board J |
| --- | ---: | ---: | ---: |
| Legacy | 69.1 / 126.4 | 59.3 | 9,712 / 2,242 |
| Legacy + immediate | 38.4 / 49.3 | 58.9 | 9,678 / 2,234 |
| Old cost | 63.1 / 194.3 | 59.3 | 7,852 / 1,791 |
| Refined cost | 47.9 / 53.5 | 60.0 | 7,937 / 1,779 |
| Refined cost + immediate | 40.3 / 51.9 | 59.5 | 7,940 / 1,778 |

Across the combined pair the additional early decode reduced measured
server waiting after the initial token from 29.5 to 21.8 ms on average;
actual work was 18.4/17.8 ms. Throughput and energy were effectively
unchanged. The large throughput/energy gain of the MTP cost controller
against legacy was retained. The separate immediate control addresses the
remaining scheduling pause, with no general speedup claim for the decode
kernel itself.

The high-acceptance control after adding the scheduler option compares
legacy, the old cost policy, the refined cost policy, and the refined
policy with immediate decode. Means of two repeats per arm, elapsed ms /
board J / cost-probe windows (where applicable).

| Predictable streams | Legacy | Old cost | Refined cost | Refined + immediate |
| --- | ---: | ---: | ---: | ---: |
| 2 × 384 tokens | 4,294 / 983 | 4,345 / 1,014 / 28 | 4,310 / 985 / 6 | 4,314 / 991 / 6 |
| 3 × 384 tokens | 5,582 / 1,446 | 5,611 / 1,464 / 28 | 5,584 / 1,437 / 6 | 5,591 / 1,451 / 9 |

All 16 outputs matched. The first-decode option can create a small
initial group and then a new membership, which accounts for some extra
probes on three streams. Even then the number fell from 28 to 9.
For three streams the mean first gap decreased from 74.0 ms in the old
cost arm to 38.1 ms in the combined arm (maximum 228.2 to 46.5 ms).
The corresponding board energy was close to legacy and lower than the
old cost arm in the two-run mean.

One controlled six-arm tool comparison at fixed high DPM used the same
two turns, thinking high, temperature 1, top-p 0.95 and top-k 20. The
first turn produced 84 output tokens for 17,657 input tokens, and the
second 290 after reusing 17,656 of 19,018 tokens. The six digests matched
content, reasoning, tool names and argument bytes, finish reasons and
usage. The first-gap columns are visible stream event gaps in ms.

| Arm | Decode tok/s, turns 1 / 2 | First gap ms, turns 1 / 2 | Accepted/drafted, turns 1 / 2 | Whole task ms / J |
| --- | ---: | ---: | --- | ---: |
| Legacy | 90.12 / 88.95 | 29.4 / 30.0 | 40/61, 121/178 | 29,933 / 9,005 |
| Legacy + immediate | 90.56 / 88.68 | 29.6 / 30.2 | 40/61, 121/178 | 29,974 / 9,145 |
| Old cost | 84.34 / 89.42 | 13.1 / 13.7 | 34/61, 114/155 | 30,010 / 9,142 |
| Refined cost | 86.17 / 83.69 | 29.8 / 29.9 | 35/59, 86/128 | 30,210 / 9,106 |
| Refined cost + immediate | 86.28 / 83.47 | 29.3 / 30.0 | 35/59, 86/128 | 30,218 / 9,036 |
| Refined energy + immediate | 84.45 / 96.63 | 29.6 / 30.0 | 34/61, 149/202 | 29,785 / 9,002 |

This solitary dialogue has no later competing prefill. The immediate
scheduler does not materially change its initial pause compared with
the established legacy startup. The old cost path happened to emit the
second event sooner, while its first-turn throughput was lower. The
refined time rule does not establish a general tool-decode improvement;
its second-turn rate is lower in this single comparison. The energy arm
had 44 protected windows during the second turn and higher acceptance,
but one dialog is insufficient for concluding a reproducible speed gain.

#### Mixed arrival control

In two paired repeats of a six-request workload with short intermediate
questions, mean server wait/work after the first token was 30.0/20.9 ms
with legacy, 13.7/19.6 ms with immediate decode, 38.9/20.7 ms with the
refined cost controller, and 12.8/19.9 ms with both changes. Maximum first
interval fell from 204.3 to 46.3 ms (legacy) and 189.1 to 44.3 ms (cost).
Mean total wall/CPU/board energy was 7,862/5,070 ms/1,801 J, 7,842/5,070
ms/1,774 J, 7,474/4,905 ms/1,751 J, and 7,451/4,855 ms/1,731 J,
respectively. This reinforces the scheduling cause under mixed arrivals.

| Workload | Legacy | Legacy + immediate | Refined cost | Refined + immediate |
| --- | ---: | ---: | ---: | ---: |
| Six-stream transition | 8,268 / 1,890 | 8,269 / 1,926 | 8,278 / 1,912 | 8,264 / 1,898 |
| Concurrent vision + text decode | 8,592 / 1,949 | 8,643 / 1,988 | 7,524 / 1,737 | 7,561 / 1,736 |
| Dense four-stream decode | 3,314 / 572 | 3,329 / 557 | 3,638 / 576 | 3,290 / 562 |

Cells show mean whole-task wall ms / board J, two repeats. All 32 mixed,
transition, vision and dense outputs matched. The four-stream dense fixture
had zero drafted tokens in every arm. Vision and transition timings vary
with arrivals, and do not establish an independent throughput improvement
from the early decode. The complete reference comparison matched 66
candidate cases (three arms × 22) against 22 reference cases, including
cache, structured outputs, batch and vision. All three arms passed the
five live parity paths, native decision tests and temperature-positive
sampling gate. Both HIP and non-HIP Clippy, 272 Rust tests, 43 Python
checks and the GPU parity test passed; all 876 audited kernels used zero
spill bytes. The separately repeated energy-feedback suite was omitted
at the maintenance deadline. The energy policy has one tool comparison
and the parity gate, while measured board energy of the time-policy and
scheduler arms is available throughout the paired controls above.

The early decode is independently configurable and the strongest candidate
for a deployment that prioritizes consistent streamed response. The
startup and sustained-high-acceptance changes reduce exploration when
measured cost already supports the maximum depth; retain them when using
the cost controller. Its general tool workload performance and the
incremental energy-feedback policy still warrant a separate deployment
comparison before using either as a general default.

### Repeated cost and energy feedback with immediate first decode

Native Nano at `40ce6d1`, two gfx906 MI50 boards at 180 W each, fixed
high DPM, eight shared slots, full 1,048,576-token context, private
64 GiB L3. All arms use immediate first decode, text L3 arrival and ready
yield, vision yield mode 5, mode 3 verification and the pause at four
decoders. Compare the [cost_mtp arms](scripts/compare_nano_costs.py)
with startup 8 and high-acceptance probe period 64. A uses the existing
per-request policy, B uses commit-inclusive time, C adds energy feedback.
Order ABC, BCA, CAB per case, three repeats per arm. Seeds and requests
are fixed. Each profile starts with empty caches, with reuse only within
the indicated pairs and dialogs. Times and energies are arithmetic means
per whole task unless otherwise indicated.

For measurement only, a private build logged both power readings of the
[board energy worker](crates/vegart-runtime/src/board_energy.rs) to RAM.
It continued sampling outside eligible windows at the same nominal 50 ms
period, including a measurement-only worker for A and B. Only C consumed
energy estimates, subject to the normal validity checks. This avoids
concurrent fast sensor readers. Integrate both boards by trapezoids
clipped to the request interval, including prefill and local HTTP, excluding
host power. Busy and memory sampling every 500 ms can miss short peaks.
CPU comparisons include the common sampler and cannot isolate its full
cost relative to serving without measurement. A separate uninstrumented
trial binary checked the three policies for output parity.

#### Two-turn tool calls

Use the [detailed tool fixture](scripts/compare_nano_q8.py) with thinking
high, temperature 1, top-p 0.95, top-k 20 and seeds 7100/7101. The first
turn generated 84 tokens from 17,657 input tokens. The next generated
290 from 19,018 with 17,656 cached. All nine signatures matched, including
reasoning and tool argument bytes. Decode figures cover the interval
from the first visible event through completion. Accepted/drafted and
rollbacks are totals across the three runs per arm.

| Arm | Wall ms | CPU ms | Board J | J/output token | Decode tok/s, turns 1 / 2 | Decode J, turns 1 / 2 | Accepted/drafted, turns 1 / 2 | Rollbacks 1 / 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 29,879 | 12,803 | 8,981 | 24.01 | 89.32 / 90.56 | 201 / 686 | 116/178, 378/540 | 33 / 102 |
| B | 30,218 | 13,260 | 9,213 | 24.64 | 86.34 / 83.64 | 210 / 755 | 105/177, 258/384 | 45 / 72 |
| C | 30,003 | 12,937 | 9,011 | 24.09 | 84.15 / 89.79 | 219 / 712 | 102/183, 360/513 | 51 / 126 |

Second-turn rates ranged from 90.31–90.70, 83.64–83.65 and
89.71–89.85 tok/s respectively. B reduced rollback time from 31.3 to
22.2 µs per confirmed decode token while its total decode cost rose
from 11.06 to 11.97 ms/token. C made 45 extended probe windows and 12
energy-preference selections in turn two, none in turn one. C recovered
most of B's second-turn loss. Whole-dialog energy ranged from 8,811 to
9,137 J for A and 8,957 to 9,108 J for C. The 0.3% mean difference was
smaller than the spread. The earlier single high second-turn result for
energy feedback did not repeat.

#### Longer inputs and immediate prefix reuse

Run [prose-16384 and code-8192](scripts/compare_nano_costs.py) twice
within each fresh profile, 384 output tokens each, thinking off, seeds
852/853, temperature 1, top-p 0.95, top-k 20, min-p 0.005. Every one
of the 18 pairs matched across policies and between cold and warm runs.
The second request reused 16,416/16,418 or 8,232/8,234 prompt tokens.
Cells show mean wall ms / board J / decode tok/s.

| Task | A | B | C |
| --- | ---: | ---: | ---: |
| Prose, cold | 27,133 / 8,037 / 72.17 | 27,232 / 8,159 / 70.94 | 27,125 / 8,060 / 72.32 |
| Prose, warm | 5,369 / 1,132 / 72.00 | 5,460 / 1,147 / 70.79 | 5,339 / 1,138 / 72.44 |
| Code, cold | 15,747 / 4,496 / 77.92 | 15,460 / 4,414 / 82.66 | 15,443 / 4,436 / 82.91 |
| Code, warm | 4,960 / 1,047 / 77.79 | 4,683 / 1,009 / 82.47 | 4,672 / 1,007 / 82.61 |

C's warm prose runs took 5,330–5,346 ms against A's 5,356–5,377 ms.
The small time reduction coincided with slightly higher mean energy.
For warm code B and C both reduced time and energy in all three pairs
against A. CPU fell from 5,263 to 4,863/4,860 ms. However, the mean of
the largest stream gaps rose from 29.8 to 41.4/42.3 ms. In C, 224/98
cold/warm prose windows selected a depth based on energy, compared with
0/2 on code. Most of the code benefit was already present with B. Each
fixture has a different input length and continuation task, so this
experiment does not isolate a causal length threshold.

#### Concurrent work and decision

For the [mixed workloads](scripts/compare_nano_costs.py), cells report
mean wall ms / board J / process CPU ms. Use `mixed`, `vision-decode`,
`transition`, `blend-long-3`, `count-long-3` and `blend-8` with the
fixture seeds, thinking off. All 54 signatures matched.

| Workload | A | B | C |
| --- | ---: | ---: | ---: |
| Three streams, prefill, short question and reuse | 6,975 / 1,772 / 5,010 | 6,690 / 1,708 / 4,860 | 6,702 / 1,689 / 4,863 |
| Two streams, image and short question | 8,485 / 1,984 / 9,390 | 7,479 / 1,725 / 8,563 | 7,493 / 1,737 / 8,513 |
| Transition to six streams | 8,241 / 1,895 / 8,780 | 8,251 / 1,894 / 8,813 | 8,244 / 1,906 / 8,770 |
| Three blended streams × 384 | 9,560 / 2,211 / 9,350 | 7,875 / 1,774 / 8,327 | 7,859 / 1,771 / 8,293 |
| Three predictable streams × 384 | 5,509 / 1,443 / 5,223 | 5,550 / 1,443 / 5,277 | 5,534 / 1,423 / 5,277 |
| Eight blended streams × 96 | 3,958 / 914 / 4,163 | 3,941 / 915 / 4,140 | 3,965 / 915 / 4,163 |

The largest gains were repeatable on the long blended triples. Aggregate
throughput rose from 120.5 to 146.3/146.6 tok/s and board energy fell from
1.919 to 1.540/1.537 J per generated token. The ranges were 2,194–2,231,
1,758–1,803 and 1,763–1,782 J. C selected an energy-preferred depth in
100 windows with 36 extended probes. Its incremental energy change versus
B was small and changed sign across repeats. Rollback cost fell from
41.3 to 14.7/14.7 µs per confirmed decode token. The mean largest stream
gap fell from 137 to 59/76 ms. On predictable triples, B had a single
222.5 ms gap against 54–55 ms on its other runs. C had no energy-based
depth selections on this workload despite lower average board joules.

The short question in the text mix had 363/364/364 ms mean TTFT. With
vision the image took 1,974/2,011/1,987 ms even though the entire job
finished earlier. Sampled busy times on the two devices for vision were
3.20/5.02, 3.82/3.35 and 4.10/3.58 seconds. All arms reported 255
target-only steps on the transition and 95 at eight streams. Small
differences there give no reason to change the four-decoder pause.

Keep A as default. The added energy feedback improves the second tool
turn relative to B, with no repeatable general advantage over A. The [stable-group comparison](#stable-group-time-feedback) tests time
feedback on sustained pairs and triples, including a return to per-request
selection during group changes.

#### Measurement limits and checks

Across matched tasks, KV, GDN and full-logit device-to-host bytes,
published L3 volume and process writes agreed to 0.01 MiB between arms.
For each tool dialog these were 117.45, 633.94, 2.00, 177.88 and
178.39 MiB. The largest observed power sample interval was 57.4 ms.
Mean per-run peak RSS ranged from 52.5 to 56.0 GiB including mapped
weights. Text VRAM was about 30,595/30,797 MiB and concurrent vision
32,003/30,797 MiB. The first six-stream transition after vision still
showed a 32,003 MiB peak on device 0 without encoder work. The eight
remaining transitions were at the lower level. This one observation
cannot establish a memory saving from either policy.

Both Clippy configurations, 274 Rust tests, 43 Python tests, all 13 GPU
tests and the zero-spill audit of 876 kernels passed. The initial cache
test stopped because the copied fixture lacked its source file. After
restoring the fixture layout, both candidates matched all 22 reference
cases including L3 reopen. All arms passed the five live paths, decision
checks and eight-seed sampling checks, with zero measured logprob
difference in the long/cached probe. The nine approved two-turn trials
were run once, before the fixture retry.

### Stable-group time feedback

The prototype at `e4f57e8` was based on `72729fa`. The GPU comparison at
`373c2d8` includes the `673fc24` MXFP4 changes. The kernel archive matched
the baseline byte for byte. A uses the per-request depth selection.
B changes only `[speculative].nemo_mtp_stable_group_time` to true.
The switch defaults to false. Both arms use immediate first decode, a
cutoff of four, startup protection through eight generated tokens for
every participant and a 64-window high-acceptance probe period. Keep
unrestricted cost and energy feedback off. Disable the new switch to
restore A.

B qualifies a full pair or triple after eight completed eligible decode
windows with the same sequence IDs, depth cap and competing-work flag.
The eight-window threshold is provisional. With zero to three proposals
a member normally commits 8–32 tokens during that time. This leaves long 384-token
answers room for exploration and amortization while a short-lived pair
can finish entirely on A. It is independent of request age. Membership
changes, even at constant width, restart the count and discard the old
group estimates before the next depth choice. Different scheduler order
preserves the set. Each homogeneous legacy window can seed the measured
depth. Mixed legacy depths count toward dwell only. Solo decode, partial
batches, grammar, backoff and the four-decoder pause follow their existing
paths.

#### CPU checks

On Apple silicon with Rust 1.100.1, 271 workspace tests, eight trial
profile tests and 46 Python tests passed. Clippy passed for all CPU
targets. The [executor test](crates/vegart-runtime/tests/coalesced_prefill.rs)
exercises immediate first decode, eight per-request windows, time
selection, two target-only rounds at width four, and eight fresh windows
before the original pair resumes time selection. All four mock outputs
matched isolated autoregressive references in token IDs and logprobs,
including the top three. The [policy tests](crates/vegart-runtime/src/nano_mtp.rs)
cover same-width replacement, reordering and startup. The
[driver tests](scripts/test_nano_costs.py) include a synthetic 222.5 ms
stream gap and a neighbour with a single event.

```bash
cargo test --locked --workspace
cargo test --locked -p vegart-cli --example prefill_trials
cargo clippy --locked --workspace --all-targets -- -D warnings
python3 -m unittest discover -s scripts
```

#### Isolated GPU comparison

One native Nano binary served both arms on two MI50 boards at 180 W
each, high DPM, eight shared slots and 1,048,576 tokens of context.
Each profile had fresh caches including private 64 GiB L3. Weights stayed
resident. Thinking and energy feedback were off. Build `prefill_trials`
and the hardware probe as in the [trial guide](README.md#nano-inference-trials).

```bash
python3 scripts/compare_nano_costs.py --suite mtp_stable_group \
  --binary target/release/examples/prefill_trials --config "$NANO_CONFIG" \
  --probe kernels/build/bench_nemo_hardware --rounds 4 \
  --cases blend-long-2 blend-long-3 count-long-2 count-long-3 replace-2 transition blend-long-1
```

Each case ran AB, BA, AB, BA. The [fixtures](scripts/compare_nano_load.py)
use seed 851 plus the stream index, 861 for the load transition. Free
answers alternate seeded and greedy decoding starting with seeded.
Counting is seeded throughout. Seeded settings were temperature 1,
top-k 20, top-p 0.95 and min-p 0.005. Each long stream emitted 384 tokens.
The replacement fixture submits 384 and 96 together and adds 160 after
the second stream finishes. A brief solo interval is possible. The
transition adds three neighbours and then two more to one live stream,
with a cap of 256 per request.

A single sampler used a 100 ms period. Set `stop.wait(0.1)` in
[sample](scripts/compare_nano_costs.py) to reproduce the interval. The
maximum observed interval was 103.7 ms. Board joules integrate both power traces over the workload,
including prefill, local HTTP and the cache completion check. CPU time is
for the server process. Host energy was unavailable. All 56 ordered
signatures matched within case, including text, finish reason and token
counts. Both arms generated 25,360 tokens. On the combined build 279 Rust
tests including the trial profiles, 48 Python tests, CPU and HIP Clippy
and the 880-kernel zero-spill audit passed.

Mean per run, A / B. Gap is the largest interval between consecutive
stream events in each run, averaged across the four runs.

| Case | Wall ms | CPU ms | Board 0 J | Board 1 J | Total J | Gap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Free × 2 | 7365 / 6392 | 7280.0 / 6572.5 | 631.1 / 604.7 | 1016.1 / 826.2 | 1647.2 / 1430.9 | 42.4 / 42.0 |
| Free × 3 | 9511 / 7852 | 9310.0 / 8225.0 | 931.0 / 780.8 | 1277.9 / 1017.5 | 2208.9 / 1798.3 | 101.2 / 96.2 |
| Count × 2 | 4256 / 4273 | 3877.5 / 3915.0 | 381.0 / 396.9 | 601.8 / 588.8 | 982.8 / 985.7 | 68.0 / 47.9 |
| Count × 3 | 5519 / 5522 | 5215.0 / 5227.5 | 603.4 / 560.2 | 857.9 / 862.5 | 1461.3 / 1422.7 | 73.2 / 54.1 |
| Replacement | 6180 / 6016 | 6370.0 / 6282.5 | 574.0 / 518.6 | 811.3 / 805.9 | 1385.3 / 1324.5 | 104.1 / 103.6 |
| 1 → 4 → 6 | 8232 / 8232 | 8747.5 / 8747.5 | 852.5 / 827.7 | 1053.6 / 1055.3 | 1906.1 / 1883.1 | 244.2 / 248.1 |
| Single | 4748 / 4717 | 5057.5 / 5007.5 | 418.5 / 406.4 | 597.0 / 614.3 | 1015.5 / 1020.6 | 27.5 / 27.5 |

Paired B minus A in run order. Negative values indicate savings.

| Case | Wall ms | CPU ms | Total board J |
| --- | ---: | ---: | ---: |
| Free × 2 | -994.7, -971.9, -971.7, -955.2 | -740.0, -710.0, -710.0, -670.0 | -198.6, -231.2, -224.5, -210.9 |
| Free × 3 | -1751.7, -1643.9, -1539.3, -1700.5 | -1130.0, -1040.0, -950.0, -1220.0 | -451.3, -377.3, -420.6, -393.5 |
| Count × 2 | 15.3, -16.2, 26.4, 43.8 | 10.0, 50.0, 30.0, 60.0 | 38.5, -35.2, 0.4, 8.2 |
| Count × 3 | 10.4, -1.1, -13.7, 18.2 | 0.0, -10.0, 30.0, 30.0 | -69.3, -22.6, -0.2, -62.4 |
| Replacement | -180.2, -172.9, -145.8, -159.9 | -150.0, -90.0, -40.0, -70.0 | -63.1, -79.4, -37.5, -63.2 |
| 1 → 4 → 6 | 15.8, -15.4, 2.1, -2.3 | 40.0, -30.0, 30.0, -40.0 | -58.0, -74.3, 18.5, 21.7 |
| Single | 9.0, -50.5, -81.8, 0.8 | -20.0, -20.0, -130.0, -30.0 | 16.6, -43.3, 14.9, 32.3 |

Paired medians with minimum and maximum. Each gap difference compares
the largest gap across all streams in the corresponding run.

| Case | Δ Wall ms | Δ CPU ms | Δ J | Δ Gap ms |
| --- | ---: | ---: | ---: | ---: |
| Free × 2 | -971.8 (-994.7 … -955.2) | -710.0 (-740.0 … -670.0) | -217.7 (-231.2 … -198.6) | -0.2 (-1.6 … 0.2) |
| Free × 3 | -1672.2 (-1751.7 … -1539.3) | -1085.0 (-1220.0 … -950.0) | -407.0 (-451.3 … -377.3) | 1.4 (-75.4 … 52.8) |
| Count × 2 | 20.8 (-16.2 … 43.8) | 40.0 (10.0 … 60.0) | 4.3 (-35.2 … 38.5) | -0.1 (-80.0 … -0.1) |
| Count × 3 | 4.7 (-13.7 … 18.2) | 15.0 (-10.0 … 30.0) | -42.5 (-69.3 … -0.2) | -2.0 (-72.3 … 0.2) |
| Replacement | -166.4 (-180.2 … -145.8) | -80.0 (-150.0 … -40.0) | -63.1 (-79.4 … -37.5) | -1.2 (-2.1 … 2.2) |
| 1 → 4 → 6 | -0.1 (-15.4 … 15.8) | 0.0 (-40.0 … 40.0) | -19.7 (-74.3 … 21.7) | 8.4 (-11.3 … 10.0) |
| Single | -24.9 (-81.8 … 9.0) | -25.0 (-130.0 … -20.0) | 15.8 (-43.3 … 32.3) | 0.0 (-0.2 … 0.0) |

#### Largest event gaps by stream

Streams are numbered in request order. Each cell gives the median of
four maxima (minimum … maximum), or the corresponding paired difference.
One event can contain multiple tokens. Time to first content is separate.

| Case · stream | A ms | B ms | B − A ms |
| --- | ---: | ---: | ---: |
| Free × 2 · 1 | 42.0 (41.9 … 43.9) | 41.9 (41.7 … 42.3) | -0.2 (-1.6 … 0.0) |
| Free × 2 · 2 | 41.9 (41.8 … 43.8) | 42.0 (41.7 … 42.3) | -0.2 (-1.5 … 0.4) |
| Free × 3 · 1 | 58.9 (58.7 … 108.1) | 107.0 (58.9 … 111.7) | 48.2 (-49.2 … 52.8) |
| Free × 3 · 2 | 58.7 (58.4 … 178.8) | 107.1 (58.9 … 111.5) | 26.3 (-75.4 … 52.7) |
| Free × 3 · 3 | 58.8 (58.6 … 108.2) | 59.0 (58.9 … 59.1) | 0.1 (-49.2 … 0.5) |
| Count × 2 · 1 | 47.9 (47.7 … 48.0) | 47.8 (47.7 … 48.0) | -0.1 (-0.2 … 0.3) |
| Count × 2 · 2 | 48.0 (47.7 … 128.0) | 47.8 (47.5 … 47.9) | -0.1 (-80.2 … -0.1) |
| Count × 3 · 1 | 56.0 (54.0 … 126.6) | 54.1 (53.8 … 54.3) | -2.0 (-72.3 … 0.3) |
| Count × 3 · 2 | 55.3 (53.9 … 126.6) | 53.9 (53.7 … 54.1) | -1.5 (-72.5 … 0.0) |
| Count × 3 · 3 | 54.4 (53.9 … 57.2) | 53.9 (53.8 … 54.0) | -0.5 (-3.4 … 0.0) |
| Replacement · 1 | 104.1 (101.8 … 106.7) | 103.1 (101.5 … 106.7) | -1.2 (-2.1 … 2.2) |
| Replacement · 2 | 41.7 (41.6 … 41.9) | 41.9 (41.7 … 43.8) | 0.2 (-0.3 … 2.1) |
| Replacement · 3 | 41.9 (41.7 … 41.9) | 42.0 (41.7 … 43.1) | 0.1 (-0.1 … 1.2) |
| 1 → 4 → 6 · 1 | 243.1 (239.0 … 251.6) | 250.1 (240.3 … 252.0) | 8.4 (-11.3 … 10.0) |
| 1 → 4 → 6 · 2 | 192.0 (188.7 … 192.9) | 190.0 (188.7 … 191.7) | -1.4 (-4.2 … 1.8) |
| 1 → 4 → 6 · 3 | 191.9 (188.7 … 192.9) | 190.2 (188.7 … 192.1) | -1.0 (-4.2 … 2.0) |
| 1 → 4 → 6 · 4 | 192.0 (188.7 … 192.9) | 190.0 (188.9 … 192.0) | -1.4 (-4.0 … 1.9) |
| 1 → 4 → 6 · 5 | 51.0 (48.6 … 51.3) | 49.5 (48.2 … 51.4) | -1.1 (-2.9 … 1.9) |
| 1 → 4 → 6 · 6 | 53.5 (51.3 … 54.3) | 52.0 (50.6 … 54.2) | -1.0 (-3.3 … 1.6) |
| Single · 1 | 27.5 (27.4 … 27.7) | 27.5 (27.4 … 27.6) | 0.0 (-0.2 … 0.0) |

The median maximum gap grew from 58.9 to 107.0 ms and from 58.7 to
107.1 ms on the first two free streams in triples.
Three B runs had a 103–112 ms second gap. A reached 179 ms once.
Excluding the first four gaps, the worst triple gap was 58.9 / 59.2 ms.
The mean of within-run median times to first content for free pairs and
triples was 147 / 145 and 199 / 162 ms. Arrivals varied before the
eight-window threshold. These runs cannot attribute early pauses to a
later depth choice. The prior 222.5 ms counting outlier did not recur.
Four repeats cannot exclude rare stalls.

In B, free pairs recorded 226 time selections per run, triples 311–316,
and counting groups 91. Replacement recorded 41 before and 132 after the
change in each run. Both arms paused drafting for 255 steps per load
transition. Neither single requests nor transitions used the group policy.
The largest transition gaps reached 251.6 / 252.0 ms.

#### Work and decision

All eight free-answer pairs saved time, CPU and board energy. Mean
throughput increased from 104.3 to 120.2 tokens/s for two streams and
121.1 to 146.7 for three. Mean rollbacks fell from 116 to 102 and 195
to 81.25 respectively. Replacement also saved all three resources in
every pair. Counting pairs used 10–60 ms more CPU each with mixed energy
results. Counting triples saved 0.2–69.3 J at similar duration.

Summed across the fixed suite, A / B took 183.24 / 172.01 s wall,
183.43 / 175.91 s CPU and 42.43 / 39.46 kJ. Sampled busy seconds fell
from 74.64 to 71.70 and 107.28 to 98.66 on the two devices. Stage-link
traffic per device fell from 1,461.09 to 1,405.69 MiB. GDN and dense
logit downloads remained 4,467.75 and 80 MiB per arm. KV downloads,
published L3 bytes and process disk writes were zero. Sampled VRAM peaks
were about 30,595 and 30,797 MiB and RSS peaked at 52.75 GiB in both arms.

#### Controlled arrival and activation timing

At `f46d47f` the release trial binary was byte-identical to the one
used for the 28 pairs. The separate [diagnostic patch](scripts/trials/nano-startup.patch)
records the host interval of each standalone prefill and the time of each
decode choice, its width, the policy and startup flags and the smallest
generated-token count. Apply it only to an isolated copy. Build the HIP
`prefill_trials` example there. With the normal eight-slot profile and a
private cache directory, run the [arrival driver](scripts/compare_nano_startup.py)
from an empty work directory. Its child writes the trace on standard error.
Use absolute paths and set `TMPDIR` to the private cache directory.

```bash
ln -s "$TRACED_PREFILL_TRIALS" diag
ln -s "$NANO_CONFIG" trial.toml
python3 -B "$SOURCE/scripts/compare_nano_startup.py" > arrivals.jsonl 2> trace.log
python3 -B "$SOURCE/scripts/compare_nano_startup.py" --count > counts.jsonl 2> trace.log
```

We used the same two 180 W boards, high DPM, private empty caches,
immediate first decode, sampling and seeds as the free triple above,
with 128 output tokens per stream. To queue a common first group, start
a separate 121-token prefill with a single output token. An initial
281-token setup was interrupted by the short arrivals and excluded
before comparison. The shorter input stays below the long-prefill yield
threshold. Submit all three together or submit two together and the
third 45 or 600 ms after the primer returns. Every run verified the same
ordered output. Four AB/BA pairs per row. Values are median maximum
event gaps across all streams in ms (minimum … maximum). The last
column uses intervals starting after the first time choice at width three.

| Arrival | Per request | Stable group | After activation, stable group |
| --- | ---: | ---: | ---: |
| Together | 58.6 (58.4–58.8) | 58.7 (58.7–58.7) | 58.6 (58.4–58.7) |
| Third during pair prefill | 108.1 (107.7–108.9) | 108.0 (107.8–108.1) | 58.8 (58.6–59.1) |
| Third after pair settles | 108.2 (106.8–109.4) | 108.0 (107.0–109.0) | 51.1 (50.7–51.1) |

At the 45 ms offset the third request started 45.5–45.8 ms into the
pair prefill. The second output gap in one of the first two streams was
the longest in all eight runs. The third prompt's standalone 30-token
prefill overlapped 88.9–89.9 ms of that gap, leaving 18.7–19.0 ms.
The first group-time choice followed the end of the gap by 317–326 ms.
At 600 ms, the pair had made seven time choices before the new arrival.
The long gap moved to a later event and still contained the new prefill.
The triple completed eight fresh per-request windows before switching.
These data explain the timing seen in the controlled reproduction.
Changing the eight-window guard cannot shorten that prefill. Keep the
guard and the immediate first decode.

Two extra pairs of counting triples in the uninstrumented confirmation
had maximum gaps of 129–130 ms on the candidate. We repeated the
diagnostic with `count_seeded` for the simultaneous and 45 ms arrivals,
four more pairs each. All 16 outputs matched. With simultaneous arrivals
the maximum gaps were 53.6–54.3 / 53.9–55.1 ms. The staggered runs reached
131.1–132.5 / 128.4–131.4 ms, including 109.7–113.5 ms of third-prompt
prefill. The candidate's first triple time decision followed the end of
the gap by 369–371 ms. No interval starting after that decision exceeded
59.6 ms in these controlled runs.

#### Release parity on the stable-group profile

The uninstrumented build passed all 13 GPU tests, CPU and HIP Clippy,
279 Rust tests including the trial profiles, 48 Python tests and the
880-kernel zero-spill audit. The [defaults driver](scripts/compare_nano_defaults.py)
compared the enabled profile with the original `673fc24` trial binary.
All 22 signatures matched across short, cached, structured, batch and
vision suites, including L3 reopen with 4,064 of 4,066 tokens reused.
The five live CLI paths matched a fresh target-only reference with zero
maximum logprob difference. The separate five-path probe, decision
semantics, eight-seed sampling check and two vision loads with an
intervening unload passed.

Only the isolated [two-turn synthetic tool fixture](scripts/compare_nano_q8.py)
used high thinking with a limit of 1,024 tokens per turn, temperature 1,
top-p 0.95 and top-k 20. Its output signature matched the previous
MXFP4 reference including reasoning and tool arguments. It generated
84 and 290 tokens and reused 17,656 tokens in turn two. The largest
stream gaps were 130.1 and 449.8 ms. Both turns ran with one decoder
and zero group-time choices.

#### Uninstrumented confirmation

Re-run the cost driver above with two pairs each (AB, BA) for
`blend-long-3 count-long-3 blend-long-2 replace-2`. All 16 signatures
matched the earlier seven-case comparison. Cells give the two paired
values in run order, A / B. Energy includes both boards.

| Case | Wall ms | CPU ms | Board J | Largest gap ms |
| --- | ---: | ---: | ---: | ---: |
| Free × 3 | 9572 / 7854, 9400 / 7851 | 9370 / 8210, 9250 / 8190 | 2222 / 1749, 2175 / 1754 | 59.1 / 107.0, 105.1 / 108.7 |
| Count × 3 | 5527 / 5580, 5516 / 5576 | 5260 / 5270, 5230 / 5260 | 1436 / 1419, 1423 / 1397 | 57.3 / 130.4, 54.0 / 129.3 |
| Free × 2 | 7363 / 6207, 7357 / 6388 | 7290 / 6280, 7270 / 6550 | 1686 / 1397, 1654 / 1434 | 41.9 / 101.3, 42.2 / 42.2 |
| Replacement | 6177 / 6042, 6181 / 6017 | 6350 / 6330, 6350 / 6280 | 1373 / 1307, 1397 / 1327 | 104.6 / 104.8, 102.4 / 104.3 |

Across these eight pairs, each arm generated 7,424 tokens. Wall time
fell from 57.09 to 51.51 s, process CPU from 56.37 to 52.37 s and board
energy from 13.37 to 11.79 kJ. Sampled busy seconds fell from 24.56 to
22.23 and 33.18 to 29.61 on devices 0 and 1. Rollbacks fell from 813
to 551. Counting triples took 53–60 ms longer with 17–26 J less energy.
After the first four gaps, free and counting triples peaked at
59.1 / 59.4 and 57.3 / 54.6 ms respectively. The arrival experiment
reproduced the early gaps in both arms. Uninstrumented runs alone do
not identify the cause of each individual outlier.

The sustained free-answer and replacement gains justify enabling the
option on this tested profile. The portable default stays off. Disable
`nemo_mtp_stable_group_time` to return to per-request selection.

## Verification across two stages

Mode 1 combines verification. Mode 2 overlaps two groups on separate
stages. Both share draft generation. In the 80-token trials at `d7cd558`,
seeds started at 739. Times and MTP acceptance are means of two runs.
A second series with 48 tokens and seeds starting at 851 also favored
overlap for predictable triples.

| Streams | Mode 1 (ms) | Mode 2 (ms) | Acceptance, mode 1 / 2 |
| --- | ---: | ---: | ---: |
| 2 greedy | 1,778 | 1,802 | 63% / 61% |
| 2 seeded | 1,823 | 1,825 | 61% / 64% |
| 2 mixed | 1,851 | 1,881 | 61% / 61% |
| 2 number sequences | 1,216 | 1,229 | 97% / 97% |
| 3 greedy | 2,461 | 2,503 | 54% / 54% |
| 3 seeded | 2,409 | 2,584 | 59% / 50% |
| 3 mixed | 2,468 | 2,590 | 53% / 49% |
| 3 number sequences | 1,751 | 1,619 | 97% / 97% |

[Mode 3](crates/vegart-runtime/src/spec.rs) combines pairs. It overlaps
triples only when every participating sequence has a moving acceptance
rate of at least 65%. This is a heuristic. The draft cutoff takes priority.

A separate mode 2 vs 3 comparison used the two-stream greedy and number
cases and the three-stream seeded, mixed and number cases above. Total time
fell from 9.764 to 9.613 s and from 9.826 to 9.628 s in reverse order.
Token-weighted energy fell from 2,204 to 2,063 J per 1,000 output tokens.
Both number cases took slightly longer with mode 3 (0.5% and 0.7%).
In a separate single pass comparing the complete `cd62d40` and `d7cd558`
profiles, groups of two to eight short streams took 0.1–2.8% longer.
At eight streams the median wait for first content rose from 487 to 685 ms.
Check burst latency as well as aggregate time.

## Prefill and cache reuse

With a long input of 1,599 tokens beside an 88-token stream and a short
question arriving 80 ms later, reducing the mixed prefill budget and decode
burst from 256/4 to 128/2 cut short-request wait from 1,140 to 522 ms.
The longest stream gap fell from 631 to 358 ms. Group time rose from
4,071 to 4,103 ms. These are means of two runs in opposite order.

Further reducing the budget to 64/1 proved costly. In the three-stream
test at `d7cd558` with 64 tokens per stream, a 2,142-token cold input,
an 80 ms delay and seeds from 851, group time rose from 6.37 to 6.93 s.
A combined 128-row sweep took 7.63 s. The respective short-request waits
were 598, 361 and 478 ms. Both separate and combined paths suspended
drafts with four active decoders.

**Return completed short prompts early.** When prefill and decode run
separately, [the planner](crates/vegart-runtime/src/prefill.rs) can finish
a group of short inputs totaling up to 64 tokens before starting a partial
long input. The deferred input gains priority on the next sweep. The table
isolates `scheduler.short_prefill_first` in mode 2 at 128/2 with seeds from
739 and two runs per setting. Group timing starts with the cold input.

| Streams / delay | Wait, off / on (ms) | Longest gap, off / on (ms) | Group, off / on (s) |
| --- | ---: | ---: | ---: |
| 3 / 20 ms | 290 / 134 | 360 / 318 | 6.37 / 6.22 |
| 3 / 80 ms | 595 / 443 | 386 / 322 | 6.41 / 6.29 |
| 3 / 220 ms | 461 / 299 | 359 / 319 | 6.42 / 6.27 |
| 4 / 80 ms | 500 / 346 | 353 / 297 | 6.22 / 6.09 |

Across the six three-stream pairs, mean wait fell 35% and group time fell
2.2%. Estimated energy per output token rose 1.1%, including the warm
replay. A separate 96-token comparison of the complete profiles reduced
wait from 605 to 449 ms and the longest gap from 373 to 327 ms.

**Checkpoint spacing.** In a single trial per profile with a 1,759-token
input, holding the idle budget at 2,048 and reducing the checkpoint
interval from 2,048 to 1,024 let an edited suffix reuse 1,024 tokens.
Time fell from 2,780 to 1,329 ms. Cold time rose from 2,868 to 3,035 ms.
An unchanged repeat reused 1,756 tokens in both cases. Reducing the idle
budget to 512 with the original interval pushed cold time to 3,485 ms.

**NVMe pressure.** Four checkpoints occupied 133.37 MiB. With a 24 GiB
budget, reopening with empty GPU and RAM caches restored the oldest prefix
in 134 ms. An 80 MiB budget evicted two entries and recomputing the oldest
took 897 ms. Text, finish reason and top-five logprobs matched. Size the
cache from observed reuse and evictions.

### L3 recency and admission

The `b7ecec2` baseline assigned LRU positions in directory enumeration order
and credited reads before the backend accepted them. The candidate restores
the saved order and counts actual reuse across tiers by default. The
[short-prefix threshold and budget replay](ARCHITECTURE.md#l3-recovery-and-measurement)
are independent opt-ins. See the [subsequent trials](#nano-scheduling-cache-writes-and-gpu-transfers). The VGR3 layout is unchanged.

**CPU checks.** Linux x86-64, Xeon E5-1650 v4, Rust 1.100, test profile,
temporary synthetic stores on tmpfs, no GPU or power setting involved.
One workspace run per revision, baseline first. The candidate also passed
the in-process mock parity gate with zero maximum logprob difference on
all five paths, including fork recovery, constrained output and eight
concurrent slots. One mock HTTP restart after SIGTERM recovered both records.
All four replay budgets credited the same 160 additional tokens on a suffix
edit. The [recovery tests](crates/vegart-cache/src/l3_nvme/recency.rs)
exercise abrupt process exit, a torn temporary file, missing or stale
records, corruption, write failure and restart under budget pressure.
1,000 touches of a single key among three entries and two explicit drains
produced one 160-byte order file. A crash recovered the last flushed order
plus the later manifest. Unflushed touches were lost as expected.

**Short prefixes.** One paired [mock trial](crates/vegart-cache/src/hicache/l3_tests.rs)
used fresh stores in order, first threshold zero, then a forcing threshold
(`u64::MAX` in the test). Four 64-token checkpoints included one fork, one
message boundary and two ordinary ends. One ordinary end was reused.
Writes fell from 4 to 3 and published bytes from 63,544 to 47,658. The
restored state matched exactly. A separate [greedy runtime test](crates/vegart-runtime/tests/async_l3_restore.rs)
reused 96 tokens in a 160-token input and after restart, with bitwise
identical output tokens and top-three logprobs against cold execution.
Deferral can increase transfer work on the second use and lose cold entries
at restart. The forcing threshold tests behavior only. Choose a threshold
from measured prefill cost, promotion latency and reuse on the target backend.

**Budget arithmetic.** One [deterministic metadata replay](crates/vegart-cache/src/l3_nvme/shadow.rs)
started empty and inserted 2,304 entries in order. Each had 24 MiB of
state, 4 MiB of unique blocks and 4 MiB shared by all entries. Then every
128th entry, starting at the oldest, was requested once. Each retained
entry counted 768 tokens beyond RAM and a synthetic 10 ms restore.
No sampling or payload I/O was involved.

| GiB | Entries | Evictions | Retained / 18 | Tokens beyond RAM | Shared MiB saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 877 | 1,427 | 6 | 4,608 | 3,504 |
| 32 | 1,170 | 1,134 | 9 | 6,912 | 4,676 |
| 48 | 1,755 | 549 | 13 | 9,984 | 7,016 |
| 64 | 2,304 | 0 | 18 | 13,824 | 9,212 |

Modeled writes were 64,516 MiB at every budget. The four models together
estimated about 5.1 MiB of container storage, excluding shared block lists
and allocator costs.

For a separate process measurement, build with
`cargo test --locked --config profile.test.package.vegart-cache.opt-level=3 -p vegart-cache --no-run`.
Run the emitted test executable once to warm up, then alternate
`--exact no_tests` (A) and `--exact l3_nvme::shadow::tests::bounded_replay`
(B) in ABBA ABBA order. Median wall time from process creation to exit
was 1.41 / 47.61 ms. Median Linux peak RSS from `wait4` was 3.39 / 13.02 MiB.
The difference includes the synthetic source index, hashing, test harness
and all four models. It is not the memory or latency cost of a single hit.
The access pattern deliberately favors larger stores. This test cannot
establish a capacity benefit or a latency change on a live model.

**Nano hardware check.** One reference run at `e13e801` without drafting,
then the cache candidate based on `b7ecec2` with adaptive MTP, replay on
and the short threshold at zero. Two MI50s at 180 W each, eight slots,
64 GiB per isolated scratch store, 1,024-token grid, separate prefill and
decode sweeps (2,048 idle, 128/2 mixed), graphs off. Both binaries used
the same kernels. The audit found zero scratch spill in all 868 kernels.
Use the [trial server](crates/vegart-cli/examples/prefill_trials.rs) with
[profiles](scripts/compare_prefill.py), `vegart parity --record-baseline`
and `--baseline-file` with fresh stores. All five paths matched with zero
maximum logprob difference. An eight-way mixed sampling group also matched.
Both decision APIs, strict schema output, the positive-temperature probe
and elastic vision passed.

For the cache check use `complete` from the profile helper on the same
2,140-token chat prompt with eight greedy output tokens and top-five
logprobs. Disable parking, run cold, reopen the previous store in a
fresh engine, repeat, spill L1 and repeat. Finally start a fresh profile
with parking enabled and run the prompt twice. Each warm path restored
2,136 tokens. Text, finish reason and top-five logprobs matched throughout.

| Path | Local HTTP wall time (ms) |
| --- | ---: |
| Cold | 3,005.2 |
| L3 after reopening | 205.6 |
| Radix | 152.5 |
| L2 after spilling | 154.9 |
| Parked slot | 155.7 |

The first three warm reads credited one disk hit and two memory touches.
The parked hit in the separate profile refreshed the matching entry
without a disk hit. All four models counted the same 2,136 extra tokens.
The [two-turn tool gate](scripts/verify_and_bench.py) used temperature 1,
top-p 0.95 and top-k 20 with thinking and tools. It reached 19,018 prompt
tokens with over 16k cached, 706 new prefill tokens/s, 89.4 decode tokens/s,
11.2 ms per token and 68.9% draft acceptance in the timed turns. KV and
state transfers to host were 117 and 604 MiB. Both L3 writes completed
without corruption. These single observations validate the paths. They
do not isolate replay overhead or show a benefit from a particular budget.
Keep admission changes opt-in until repeated trials quantify misses after
eviction and the cost of promoting short prefixes.

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p vegart-cache -- --nocapture
cargo test -p vegart-runtime --test async_l3_restore
cargo run -p vegart-cli -- parity
```

### Parallel L3 reads and writes

At 160 W per board a 2,048-token restore from page cache took 34.9 ms, of which
the single reader thread needed 28.5 ms: 10.0 ms in file calls and 18.4 ms for
digests and copies. `cache.l3_io_threads` now sets the workers for each
direction. Reads fill the final buffers directly, so no payload is copied
after the file call.

**Writes.** The store synced one block file after another. Dropping that sync
would let a crash leave published manifests without their blocks. Syncing
several files at once keeps the order and still shares journal commits. One
checkpoint of 33 blocks and a 32 MB manifest on ext4, medians of five runs:

| Block sync | Time (ms) | Journal commits |
| --- | --- | --- |
| One after another | 129 | 34 |
| All written first, then synced in turn | 126 | 34 |
| Eight at a time | 71 | 10 |
| None, rejected | 38 | 1 |

**Store alone.** The [cost example](crates/vegart-cache/examples/l3_io_costs.rs)
publishes and restores one Nano-sized checkpoint with 32 blocks, 45 MB in
total. Two alternating passes with eight stores each on a six-core Xeon
E5-1650 v4, files in page cache, compared with `a1497c0`:

| Build | Publish (ms) | Restore (ms) |
| --- | --- | --- |
| `a1497c0` | 156–161 | 26.7–28.1 |
| One worker | 147–149 | 25.8–26.2 |
| Four workers | 101–105 | 8.9–9.2 |

Six workers were no faster beyond the spread between passes. Files are
identical for every worker count, and either setting reads the other's files.
Tests damage or truncate the manifest header, state, taps, references and
blocks and expect a miss with quarantine each time.

**Complete requests.** `scripts/compare_nano_cache_costs.py` at `808157b`,
160 W per board, one L3 restore of a cached prefix followed by eight new
tokens. Medians of four runs, two for cold files and the load case. Digests
matched in every run.

| Case | Workers | First token (ms) | Restore (ms) | Reader work (ms) | GPU energy (J) | CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 448 tokens, page cache | 1 | 62.9 | 25.7 | 19.8 | 25.7 | 110 |
| | 4 | 50.7 | 14.2 | 8.5 | 16.0 | 115 |
| 2,048 tokens, page cache | 1 | 76.2 | 38.1 | 31.6 | 25.9 | 115 |
| | 4 | 55.9 | 18.1 | 10.2 | 24.8 | 120 |
| 2,048 tokens, files evicted | 1 | 135.1 | 96.3 | 89.8 | 28.7 | 130 |
| | 4 | 77.0 | 37.8 | 29.2 | 25.1 | 135 |
| 448 tokens beside five text streams | 1 | 685 | 1,665 | 140 | 867 | 2,105 |
| | 4 | 676 | 1,666 | 59 | 870 | 2,120 |

Publishing the checkpoint took the same time, CPU time, energy and write
volume with either setting. Under load the restore waits for the running
streams. The reader queue fell from 335 to 130 ms there without changing
the first token. Warm turns, tool dialogues and three blended streams were
unchanged at 0.2–1.8 %, since they reuse parked slots rather than L3.

**Status: one worker by default, four recommended.** The restored bytes are
checked by the same digests. Repeat the measurement with:

```bash
cargo run --release -p vegart-cache --example l3_io_costs -- NEW_DIR 8 1 4
python3 scripts/compare_nano_cache_costs.py --config "$NANO_CONFIG" \
  --binary target/release/examples/prefill_trials \
  --hardware kernels/build/bench_nemo_hardware --profile "$PROFILE" \
  --lengths 448 2048 --gains 2048 --tiers l3 --thresholds 64 \
  --io-threads 1 4 --rounds 4
```

### Pinned checkpoint copies

Checkpoints copy the 16 MiB recurrent state of each stage and their KV blocks
to the host with a synchronous copy into a fresh vector. The ignored test
`transfer_costs` in `crates/vegart-hip/src/nemo/device.rs` timed the
alternatives at 160 W, medians of 25 copies per stage:

| Copy | Stage 0 (µs) | Stage 1 (µs) |
| --- | ---: | ---: |
| State into a fresh vector | 2,763 | 2,478 |
| State into a reused vector | 2,098 | 1,752 |
| State into pinned memory | 1,191 | 1,046 |
| Pinned, then copied into a vector | 2,817 | 2,252 |
| 16 KV blocks, one copy each | 695 | 723 |
| 16 KV blocks, one pinned copy | 405 | 505 |
| 32 KV blocks, one copy each | 1,268 | 1,425 |
| 32 KV blocks, one pinned copy | 1,292 | 1,453 |

Pinned memory only pays when the cache keeps it, since the extra copy into an
owned vector costs as much as it saves. A 17.7k-token prefill takes about
21 state checkpoints, so even the full saving of 1.6 ms per checkpoint stays
below 0.5 % of the prefill. Checkpoint copies keep their current form.

### Asynchronous L3 restore costs and extra message boundaries

The reference serving build was `f2fc742`; the comparison build
incorporated `96e11e1` and the optional cache policies described in
[the architecture](ARCHITECTURE.md#l3-recovery-and-measurement).
The same two 32-GiB MI50s ran at 180 W each, with eight slots, the
1,048,576-token shared pool, 64 GiB private L3, the enabled Q8 and
vision paths, 2,048/128-token prefill budgets, 128-token cached-yield
policy, adaptive MTP, batch mode 3, and buffered links from 64 rows.
The driver used fresh private caches, explicit RAM spill/reopen and
alternating arm order. The normal demand-controlled GPU clocks
were retained. During an initial repeated-clock-reset series a
transient driver memory-clock command warning was observed after
the measured cases, without reset or page fault; both cards returned
to idle at 180 W. The chat tier cases were repeated with the
30-second hold maintained across consecutive profiles. The following
chat measurements are from that repeated series.

**Tier costs.** The [trial driver](scripts/compare_nano_cache_costs.py)
uses deterministic one-token requests with top-five log probabilities
and records client TTFT, wall-time phase totals, server CPU, sampled
board energy, peak RSS/VRAM, device-stage timings, OS read/write counts
and logical cache transfers separately. Two rounds per arm, reversed
order in the second round. The identical chat replay verified the
actual tier counters. Each request's response and log probabilities
matched its cold reference exactly.

| Reused prefix | Cold TTFT (ms) | L1 (ms) | Parked (ms) | L2 (ms) | L3 reopen (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 472 | 664–672 | 36.4 | 31.3 | 35.8 | 61.2 |
| 2,072 | 2,644–2,653 | 39.9 | 36.1 | 40.9 | 72.9 |

Cached medians in the order L1/parked/L2/L3 for 472 tokens were
14.68/13.46/14.70/23.92 J across both boards, and
90/75/95/100 ms server CPU time. The parked replay skipped the
30.19 MiB GDN upload, whereas L2/L3 also uploaded 3.14 MiB of KV
at 472 or 12.96 MiB at 2,072 tokens. A token-list-only primer
without a chat boundary did not yield an actual parked-slot hit;
the identical chat probe did.

**Gain versus recomputation.** A synthetic raw-token prefix of
448 or 2,048 tokens was persisted and the engine reopened. For
partial gains a shorter RAM checkpoint was constructed after
reopen. The target appended eight tokens to the longer prefix.
The 64, 128 and 256 minimum-gain settings were compared against
a threshold above the prompt size, with two paired rounds.
The table reports TTFT and board joules through request/cache idle.

| Full L3 prefix | Additional tokens over RAM | Restore ms / J | Recompute ms / J |
| ---: | ---: | ---: | ---: |
| 448 | 64 | 65.8 / 26.5 | 142.9 / 54.4 |
| 448 | 128 | 68.7 / 26.0 | 226.4 / 73.9 |
| 448 | 236 | 66.7 / 25.8 | 370.2 / 101.5 |
| 448 | 448 | 64.5 / 25.1 | 613.3 / 187.5 |
| 2,048 | 236 | 69.8 / 27.6 | 393.0 / 116.5 |
| 2,048 | 2,048 | 74.7 / 25.1 | 2,581.6 / 816.2 |

The restore recomputed eight tokens in each arm; the corresponding
recomputation totals were the RAM miss plus eight tokens. In the
64-token comparison, the 128- and 256-token thresholds also
recomputed 72 tokens. Keep the 64-token minimum.

Reopening the engine did not normally cause physical reads:
`/proc/PID/io` reported zero read bytes during the above hits.
The reader's wall-clock file-call time includes page-cache work.
A second experiment advised away pages from only the disposable
trial payload files using POSIX DONTNEED before reopen. Actual
process read traffic was 33,304,576 bytes in every one of four
trials with an additional gain of 236 tokens. For 448/2,048-token
full prefixes, TTFT ranged 79.4–84.6/78.2–80.2 ms and file-call
time ranged 20.3–22.2/22.2–22.8 ms. Digest verification and
payload decoding consumed 17.7–20.2/13.0–14.2 ms. The total
asynchronous restore was 43.6–48.2/40.2–41.8 ms. The same
warm-file arms measured file calls around 6.7 and 8.5 ms.
The OS counters capture process-attributed block reads; physical SSD
service time remains unmeasured.

**Concurrent work.** For a 448-token disk prefix with a 236-token
gain over RAM, compare the 64-token threshold with 256 (which
recomputes). Two paired rounds with a 2,304-word text task, a
synthetic 1,280-pixel image, or both. The labels below describe
the measured foreground TTFT and the combined board energy to
the end of all requests and cache work.

| Background / foreground | TTFT ms, restore / recompute | CPU ms | Board J |
| --- | ---: | ---: | ---: |
| Text / one | 3,072 / 3,437 | 1,280 / 1,495 | 967 / 1,060 |
| Image / one | 537 / 1,240 | 5,790 / 6,525 | 1,429 / 1,518 |
| Text + image / one | 3,445 / 4,173 | 6,930 / 8,215 | 2,396 / 2,452 |
| Text + image / six | 3,932 / 7,967 | 7,800 / 13,050 | 2,404 / 2,890 |

The one-request text case spent 496 ms in asynchronous L3 restoration,
of which 469 ms elapsed between reader completion and admission.
Filesystem calls consumed 7.5 ms. The two background requests plus
six L3 requests reached a worst TTFT of 3,945 ms; the corresponding
recomputation reached 7,987 ms. The 3,034 ms total ready wait
across six disk restorations overlaps between requests, so it
cannot be interpreted as a single elapsed restore. The image
case spent 44 ms in the restore and 437 ms through the first
resumed prefill, consistent with work sharing the GPU.

For distinct prefixes each gaining 236 tokens, all eight slot widths
were repeated in reverse order. At eight slots the restore arm used
64 new tokens, 820 ms CPU, 68 J and 12.57 MiB KV H2D across the
group. Recomputing used 1,952 new tokens, 2,520 ms CPU and 826 J.
Both wrote 244.74 MiB of new L3 data. The reader skipped resident prefix blocks per request; it uploaded about 1.57 MiB per request instead
of the full 2.75 MiB KV of a cold 448-token restore.

| Slots | Median TTFT ms, L3 / recompute | Maximum TTFT ms | Board J |
| ---: | ---: | ---: | ---: |
| 1 | 67 / 370 | 72 / 370 | 23 / 104 |
| 2 | 89 / 561 | 116 / 752 | 38 / 215 |
| 3 | 136 / 1,159 | 146 / 1,168 | 39 / 309 |
| 4 | 142 / 1,356 | 211 / 1,569 | 53 / 418 |
| 5 | 139 / 1,551 | 225 / 1,976 | 53 / 503 |
| 6 | 186 / 2,336 | 243 / 2,357 | 54 / 610 |
| 7 | 239 / 2,727 | 327 / 2,744 | 67 / 710 |
| 8 | 243 / 3,105 | 344 / 3,122 | 68 / 826 |

At eight slots the one-token batch's output rate through the last
response rose from 2.6 to 23.3 token/s. These are brief classifications,
so their rates include the prefix phase and are not sustained decode
benchmarks.

**Redundant reads.** With concurrent siblings sharing the same
448-token disk checkpoint and a 212-token RAM checkpoint, every
background read initially expected a 236-token gain. After the first
admission, RAM already contained the entire candidate. A recheck
redirected the remaining requests to ordinary RAM admission.
Two alternating rounds yielded the following aggregate KV transfers.

| Siblings | L3 / RAM hits with recheck | KV H2D MiB, original / recheck | Median TTFT ms | Board J |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1 / 1 | 3.14 / 1.57 | 93.2 / 92.5 | 37.7 / 37.5 |
| 4 | 1 / 3 | 6.29 / 1.57 | 140.4 / 145.2 | 47.4 / 46.9 |
| 8 | 1 / 7 | 12.57 / 1.57 | 224.6 / 236.8 | 69.8 / 68.5 |

The reader had already processed the duplicate payloads
(254.17 MiB across eight requests); GDN H2D remained 241.5 MiB.
Eight-request CPU time was 795/785 ms and worst TTFT was
345.8/338.5 ms. The final variant skips a result only when the
entire disk candidate is now resident in RAM; it retains any
positive remaining token gain. This avoids redundant KV allocations
and transfers while preserving the original threshold for initiating
a read. Performance is close within the tested small repeated sample;
the transfer reduction justifies the narrower optional policy.

Repeating text interference after adding the engine-command timestamp
gave 2,526–2,543 ms before the engine actor created the sequence,
0.1–0.2 ms from sequence creation to L3 submission, 7–9 ms in
filesystem calls, 463–466 ms waiting after the read, 495–496 ms
for the whole asynchronous restoration and 31–33 ms through the
first resumed prefill. The client TTFT was 3,058–3,075 ms.
The phase timings distinguish a long preceding GPU batch from
the reader's own work.

Submitting the L3 request first and the long text request once its
reader was observed pending produced the reverse ordering in four
paired cases. The engine-command queue was negligible, the
asynchronous restore lasted 2,551–2,571 ms including
2,523–2,542 ms of ready wait and only 6–8 ms of file calls.
Foreground TTFT was 2,589–2,609 ms for L3 and 372–393 ms
for recomputation; the background text completed in 3,099–3,123
versus 3,425–3,464 ms. Combined board energy was 960–1,001
versus 1,047–1,067 J. This ordering exposes the loss of short
foreground latency when a long GPU prefill starts before a
verified background state can be admitted. A future targeted
trial can examine yielding at the existing GPU batch boundary
for a ready L3 sequence with a short remaining suffix. The
global minimum remains 64 tokens.


At eight distinct prefixes the stage 0/1 prefill device times
were about 91/86 ms for disk restoration and 2,106/1,841 ms
for recomputation. Both arms showed 30,595/30,797 MiB peak
VRAM and 256,671,744 bytes process-attributed writes. Peak RSS
was 54,315–54,318 MiB during the restores versus 54,051–54,075
MiB with recomputation; the reader's temporary state buffers
add to the host footprint. In the shared-sibling recheck case
peak RSS and VRAM remained comparable across both arms.


**Constrained cache replay.** Twelve distinct 448-token fillers
were issued after the target prefix. With an artificial eight-slot
GDN pool, the target required L3 even in the RAM replay cases
(63–68 ms). With 32 GDN slots, it remained in L1 or L2
(40–43 ms); 14 slots were occupied. Fillers wrote 395.4 MiB
per arm. A private 80-MiB L3 evicted eleven entries during
filling and recomputed the displaced target after reopening
(614 ms). Each comparison was repeated twice. These pressure
profiles demonstrate the effect of retention and LRU; they
are deliberately small capacities and provide no basis for
resizing a large production cache.

**Short admission.** For raw 32-, 48-, 63-, 64- and 96-token
checkpoints the eager policy was paired with
`l3_short_min_us_per_mib = 8000` and `l3_short_max_tokens = 63`.
Two rounds, each with a RAM replay and a separate reopen arm.
For 32/48/63 tokens the first write of about 30.59 MiB was
deferred and successful RAM reuse enqueued exactly one promotion.
The cold reopen used zero disk-prefix tokens at all three lengths
for both policies, consistent with the 64-token minimum gain.
At 64 and 96 tokens the initial write and L3 reuse remained
enabled for both settings. The 63-token bound preserves
useful disk hits beginning at one whole KV block while avoiding
writes for unreused shorter states.

**Additional eligible message boundary.** A synthetic sequence of
four distinct serial classification probes used the same long state
message (2,112 filler words) and different final questions, each
producing one greedy label token. Four rounds reversed the arm order.
The actual cached token counts were 0/1,024/1,024/2,168 with
the sparse production policy and 0/2,164/2,164/2,164 with a
penultimate boundary for at least 1,024 new tokens. The latter
uses the existing page alignment, boundary spacing, fork priority,
request-end suppression and grid rules.

| Four distinct probes | Original (median) | Additional boundary + persistence on reuse |
| --- | ---: | ---: |
| Sum of response times (ms) | 6,181 | 3,350 |
| Process CPU ms | 2,445 | 1,745 |
| Board J | 1,921 | 1,029 |
| New prefill tokens | 4,642 | 2,366 |
| GDN D2H MiB | 241.5 | 211.3 |
| KV D2H MiB | 30.25 | 16.50 |
| Published L3 MiB | 197.7 | 167.1 |

The first cold probe took 2,915 vs 2,987 ms and incurred one
additional 30.19 MiB state copy. Keeping the additional boundary
only in RAM reduced the four-probe writes further (136.52 MiB).
After reopening a changed question had zero cached tokens.
The optional promotion on successful RAM reuse enqueued exactly
one write, using a median 469 us of host time. Reopening then
restored 2,216/2,164 tokens on the first/changed questions,
against 2,216/2,168 in the original profile. Two replay calls
took 215 vs 193 ms. Enabling all interior boundaries did more
state copying (nine versus seven captures for the four probes)
and also lacked the extra boundary after reopening.

All tested synthetic classification outputs and probabilities
matched across arms. This is a useful candidate for long shared
states with multiple different continuations; global use incurs
the extra state copy on isolated single requests. Both additional
boundary controls therefore default to disabled. The trial driver
includes a portable serial shared-state fixture
(`--shared-state --boundary-compare`) and changed-dialogue probes.

The narrowed zero-gain policy was repeated on two and eight sibling
slots. At eight slots the median TTFT was 249.9/211.0 ms and worst
TTFT 354.6/322.9 ms, with 800/795 ms CPU and the same 12.57/1.57
MiB KV H2D. In this demand-clock series sampled energy was
64.45/79.62 J, unlike the earlier nearly neutral comparison.
A separate two-round comparison at the same fixed high clocks
gave 67.51/67.24 J without recheck and 66.84/66.97 J with it,
median TTFT 243.6/239.5 ms, worst TTFT 344.7/332.2 ms and CPU
785/765 ms. Seven redundant state transfers were avoided in
each recheck arm. The transfer benefit is reproducible and board
energy savings are unresolved under demand clocks. Enable
`cache.async_l3_recheck_gain` where avoiding already redundant
transfers is desired; it has no effect on a positive remaining
token gain. The public default stays false.

**Portable fixture.** One additional run of the public
`--shared-state --boundary-compare` fixture reproduced the finding
with a different synthetic text. The original, penultimate-only,
reuse-persisted and all-interior arms used 4,522/2,258/2,258/2,258
new prefill tokens and took 5,980/3,150/3,156/3,159 ms in the
four responses. The original and persisted arms wrote 196.92 and
167.11 MiB and recovered 2,176/2,156 tokens across the two
reopened questions; the RAM-only arm recovered 2,176/0. Exact
response and log-probability digests matched across all four
arms. The earlier repeated serial sequence supplies the variability
and energy comparison.

**Combined validation.** Clippy passed with and without HIP,
249 workspace tests and seven trial-example tests passed, and the
static audit verified 876 gfx906 kernels at zero scratch spill.
The Nano GPU parity probe and all five live parity paths matched
the known-good reference with zero maximum log-probability
difference. Eight concurrent stochastic/greedy requests, native
decisions, structured output, the cache/parked/alias replay and
vision checks passed. The dense-4 and schema-dense cases also
matched the reference from the mixed-greedy optimization; the
combined build reported 1,900/556 compact greedy bytes alongside
194/98 MiB of dense logits.

The two-round synthetic high-thinking tool comparison used the
optional boundary and reuse controls in the combined arm. All four
two-turn signatures matched across the original and new builds.
The second turn reused 17,656 of 19,018 prompt tokens in every arm.
Its TTFT was 2,088–2,091 ms originally and 2,094–2,106 ms for the
combined candidate. No tool-workload speed advantage is established.

**Reproduction.** Build the HIP trial example and hardware probe as
described in the [benchmark instructions](README.md#nano-inference-trials).
Run in a dedicated temporary cache directory with exclusive GPUs;
the 64-GiB configuration is the common base. The shell example
uses a caller-supplied loopback test configuration.

```bash
export TMPDIR=YOUR_EMPTY_PRIVATE_CACHE_DIRECTORY
args=(--binary target/release/examples/prefill_trials --config trial.toml
      --hardware kernels/build/bench_nemo_hardware
      --profile '{"idle":2048,"decoding":128,"steps":2,"grid":1024,"timings":true}'
      --rounds 2)
python3 scripts/compare_nano_cache_costs.py "${args[@]}" --same-chat \
  --lengths 448 2048 --gains 2048 --tiers l1 l2 parked l3 --thresholds 64
python3 scripts/compare_nano_cache_costs.py "${args[@]}" \
  --lengths 448 --gains 64 128 236 448 --tiers l3 --thresholds 64 128 256 1048576
python3 scripts/compare_nano_cache_costs.py "${args[@]}" \
  --lengths 448 --gains 236 --tiers l3 --thresholds 64 256 --slots 1 2 3 4 5 6 7 8
python3 scripts/compare_nano_cache_costs.py "${args[@]}" --shared --recheck \
  --lengths 448 --gains 236 --tiers l3 --thresholds 64 --slots 2 4 8
python3 scripts/compare_nano_cache_costs.py "${args[@]}" --load text --restore-first \
  --lengths 448 2048 --gains 236 --tiers l3 --thresholds 64 256
python3 scripts/compare_nano_cache_costs.py "${args[@]}" --cold-files \
  --lengths 448 2048 --gains 236 --tiers l3 --thresholds 64
python3 scripts/compare_nano_cache_costs.py "${args[@]}" --admission-compare \
  --lengths 32 48 63 64 96 --gains 2048 --tiers l1 l3 --thresholds 64
python3 scripts/compare_nano_cache_costs.py "${args[@]}" --shared-state --boundary-compare \
  --lengths 2112 --gains 2112 --tiers l3 --thresholds 64
```

Use `--load vision` or `--load both` for image or combined work,
and `--pressure 12` with trial-only `l2_gdn_slots`, `l2_kv_blocks`
or `l3_mib` profile overrides for constrained replay. The driver
can emit profile start/stop events to an external demand-clock
controller with `--coordinate`. It writes only synthetic-result
digests and aggregate measurements. The private file-page mode
advises only the disposable trial payload paths under TMPDIR.


## Isolating the Nano changes

Seven comparisons separate weight upload from six groups of inference
changes. Paired kernel times list earlier code first and revised code
second. Negative time deltas mean faster execution.

The test used a temporary build of `e13e801`. It included both versions
of the affected routines under distinct names and selected one per trial.
The independent control used unmodified sources. The trial switches
are confined to the temporary build.

### Weight upload

The [upload path](crates/vegart-hip/src/nemo/device.rs) changed between
`d0040b9` and `df23fe9`. The control reused one 64 MiB pinned host buffer
per stage and waited for each transfer. The revision alternated two
1 MiB buffers with completion fences. Both used the same resident pack,
tokenizer, kernels and configuration. Four process starts ran in revised,
control, control, revised order. Both stages loaded concurrently.

| Elapsed time or energy | Serial, two runs | Overlapped, two runs | Change in mean |
| --- | ---: | ---: | ---: |
| Stage 0 upload (s) | 6.177 / 5.990 | 5.878 / 5.166 | −9.2% |
| Stage 1 upload (s) | 6.081 / 5.917 | 5.002 / 4.612 | −19.9% |
| Backend initialization (s) | 6.812 / 6.609 | 6.260 / 5.777 | −10.3% |
| Process start through readiness checks (s) | 11.807 / 11.750 | 11.253 / 10.832 | −6.3% |
| Estimated board energy to readiness (J) | 623 / 616 | 810 / 761 | +26.8% |

Each stage timer includes allocating and filling the staging buffers,
the embedding and trunk upload, and the final wait. The two timers
overlap. The readiness check includes starting the trial process, loading
the tokenizer, initializing the engine and reading status and health.
All four starts matched the reference reply and top-five logprobs. The
new path used 2 instead of 64 MiB of pinned staging per stage. It saved
about 0.74 s to readiness while consuming more estimated GPU energy.
Only two starts per path were measured. CPU energy and cold storage reads
are outside this comparison.

Service logs from 69 production starts across several Nano builds give the
time after process creation. The pack was normally resident in the host page
cache, so these are warm starts rather than NVMe reads.

| Milestone | Minimum (s) | Median (s) | Maximum (s) |
| --- | ---: | ---: | ---: |
| Stage 0 weights uploaded | 7.20 | 8.30 | 12.20 |
| Stage 1 weights uploaded | 7.08 | 7.92 | 11.74 |
| Shared KV pool allocated | 7.47 | 8.32 | 12.22 |
| Server listening | 9.66 | 10.73 | 14.57 |

All starts planned 16,384 KV blocks. The two stages load in parallel, so a
faster upload can save at most the roughly eight seconds before the pool.
These figures mix builds and are not a paired comparison. The
[storage read](#nano-baseline-at-160-w-per-board) bounds a start without a
resident pack.

### Individual kernels

The kernel comparison uses the dispatch rules of `df23fe9` and `e13e801`.
Each of 67 shapes ran independently on each GPU. Before timing, the
benchmark compared finite outputs bit for bit, including recurrent state
and rollback snapshots where applicable. All matched. Six paired rounds
per GPU alternated order. A warmup preceded each timed group of 6–80
repetitions. HIP events exclude input construction, allocation and
validation. Q8 and expert timings include activation packing. Expert
routing was fixed before timing. These are synthetic inputs.

The tables report mean **µs per operation** across the two cards.
Columns give the number of input rows. A dash means the shape was omitted.
Q8 and BF16 use 3,072 input columns. MXFP4 uses ten assignments per token
over a pool of 512 experts. The vocabulary projection has 262,144 outputs.

| Operation | 1 | 2 | 3 | 4 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8 9,216 × 3,072 | 40.73 / 40.45 | 66.58 / 57.35 | 75.74 / 48.05 | 80.69 / 52.17 | 383.8 / 291.8 | – | 1428.2 / 1150.2 |
| BF16 decay, 24 outputs | 3.71 / 3.72 | 10.94 / 6.01 | 11.79 / 11.51 | 12.81 / 12.81 | 18.83 / 18.83 | – | 38.47 / 38.46 |
| BF16 beta, 72 outputs | 4.08 / 4.08 | 11.48 / 6.66 | 12.63 / 12.36 | 14.10 / 14.11 | 26.67 / 26.75 | – | 72.48 / 72.49 |
| BF16 router, 512 outputs | 6.44 / 6.43 | 16.33 / 9.59 | 17.04 / 16.51 | 18.16 / 18.15 | 73.52 / 73.41 | – | 271.8 / 272.3 |
| MXFP4 up | 35.77 / 30.41 | 62.21 / 55.41 | 87.95 / 80.36 | 113.6 / 105.6 | 636.0 / 636.5 | 975.6 / 972.9 | 1766.5 / 1774.0 |
| MXFP4 down | 38.81 / 29.85 | 61.28 / 53.56 | 86.76 / 79.30 | 113.7 / 105.7 | 612.3 / 583.5 | 1106.2 / 994.8 | 1993.3 / 1844.0 |
| GDP recurrence | 6.72 / 5.97 | 9.72 / 8.22 | 12.50 / 10.51 | 15.58 / 13.49 | 89.23 / 68.46 | 182.7 / 142.4 | 365.9 / 280.6 |
| Vocabulary head | 1514.5 / 1519.4 | 2576.0 / 2000.6 | 2625.0 / 2112.1 | 2692.4 / 2695.7 | – | – | – |

- **Q8.** The specialized tiles saved 36.6% for three rows and 19.5%
  for a 128-row prefill. The one-row matrix-vector path was unchanged.
- **BF16.** Avoiding a four-row tile saved 41–45% at two rows and
  2–3% at three. The other widths used the same implementations.
- **MXFP4.** For the down projection, the single-row dispatch saved
  23.1%. Pairs at 32 rows saved 4.7%. Four-way groups at 128 rows
  saved 7.5% with 16 lanes per output row instead of 64. The up
  projection at 128 rows was effectively flat.
- **GDP.** The recurrent update uses 16 instead of 32 lanes per state
  vector. Time fell 11.1% at one row and 23.3% at 128 rows.
- **MTP verification.** The vocabulary head saved 22.3% at two rows
  and 19.5% at three. One and four rows are unchanged controls.
  This measures the projection only. The full verification window
  also runs other kernels and may reject draft tokens.

The [attention kernels](kernels/include/nemo_dsa.cuh) were timed separately.
Index scoring excludes key selection. Logits include gathering values,
with synthetic page tables and fixed causal selections. Softmax and the
final value reduction are outside these intervals. Times are in µs.

| Operation | Context end | 1 query | 4 queries | 32 queries |
| --- | ---: | ---: | ---: | ---: |
| Index | 8192 | 14.65 / 12.14 | 38.51 / 23.67 | 269.8 / 132.6 |
| Index | 32768 | 45.98 / 38.63 | 148.7 / 82.21 | 1200.7 / 552.9 |
| Logits | 128 | 9.69 / 9.72 | 12.69 / 13.33 | 61.67 / 49.27 |
| Logits | 2048 | 25.25 / 21.41 | 79.24 / 63.56 | 589.1 / 426.4 |
| Logits | 8192 | 25.61 / 21.81 | 83.41 / 68.63 | 603.5 / 456.9 |
| Logits | 32768 | 24.88 / 21.61 | 87.54 / 72.63 | 620.7 / 473.8 |

At 32 queries over 32,768 positions the new index scorer saved 53.9%.
At 32 queries over 8,192 positions logits saved 24.3%. For four queries
at 128 positions the new logits kernel was slower in all 12 paired
observations, by 5.1% on average. Retest short contexts before changing dispatch.

### One change at a time in the full model

The isolated server ran the same 2,341-token cold prompt and 72-token
greedy continuation at a fixed two-draft depth. This gives three rows
per full verification window. Use the integer-sequence fixture in
[graph_trial](scripts/compare_nano_inference.py) with 2,304 filler words,
graphs disabled, timings on, quad prefill enabled, the 2,048/128/2
scheduler and a 1,024-token checkpoint interval. Each run started with
empty prefix caches. Both stages kept the same weights throughout.

Each row below measures two comparisons. **Add** starts with all earlier
kernels and enables just that group. **Remove** starts with all revised
kernels and reverts just that group. The last column gives the change
when going from that reverted version back to the full revision. All
times include prefill, decode and local HTTP. The index and logits rows
split the attention change. Do not sum these effects.

| Group | Only this group revised (ms) | Change from all earlier | Only this group reverted (ms) | Change on restoring group |
| --- | ---: | ---: | ---: | ---: |
| Q8 | 3943.9 | −12.8% | 4358.3 | −13.2% |
| BF16 | 4514.2 | −0.2% | 3808.9 | −0.7% |
| MXFP4 | 4458.2 | −1.5% | 3864.2 | −2.1% |
| GDP | 4494.0 | −0.7% | 3818.1 | −0.9% |
| Index | 4523.6 | −0.03% | 3798.6 | −0.4% |
| Logits | 4500.8 | −0.5% | 3826.4 | −1.1% |
| Index + logits | 4491.9 | −0.7% | 3832.2 | −1.3% |
| Vocabulary | 4526.5 | +0.03% | 3807.1 | −0.6% |

The all-earlier control averaged **4,525.0 ms** and the all-revised
control **3,784.0 ms** (−16.4%). Wait for first content fell from
3,841 to 3,218 ms. Decode fell from 684 to 566 ms. All 36 long trials
matched the reference and accepted all 47 proposals. The two endpoint
profiles used an estimated 1,330 and 1,149 J per request (−13.6%),
including the final cache check. These are averages of two runs.

Q8 saved 581 ms with the other kernels held at the earlier revision
and 574 ms with them held at the later revision. MXFP4 saved 67–80 ms, GDP 31–34 ms and the two attention
changes together 33–48 ms. The smaller results depend on the surrounding
kernels. For example, the index-only result changed sign between rounds.
Only a small part of this prompt uses sparse indexing. A 54% component
gain at 32k cannot be applied to a 2,341-token request.

For the vocabulary head alone, a separate 37-token prompt generated
72 tokens at each fixed draft depth. Two runs per arm gave these mean
decode times. The head changed for two and three rows only.

| Drafts | Maximum rows | Earlier head (ms) | Revised head (ms) | Accepted / proposed per run |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 871.6 | 867.6 | 0 / 0 |
| 1 | 2 | 653.4 | 634.8 | 35 / 36 |
| 2 | 3 | 561.1 | 548.9 | 46 / 48 |
| 3 | 4 | 508.6 | 508.1 | 52 / 55 |

All 16 short outputs matched. The 22.3% and 19.5% component reductions
translated to 2.8% and 2.2% less decode time at depths one and two.
The small differences at depths zero and three provide a check on timing variability.

### Independent workload and parity checks

The same [two-turn tool workload](#two-turn-tool-workload) used adaptive
MTP. The unmodified `e13e801` control ran first. The trial build with all
earlier compute paths ran last. Each ran once. With the earlier version listed first,
first-turn input rate was 594 / 716 tokens/s, decode was
76.7 / 88.4 tokens/s, and the mean token interval was 13.0 / 11.3 ms.
Acceptance was 122/177 and 160/236 in the measured intervals. Both runs
copied 117 MiB KV and 604 MiB recurrent state to the host and recorded two
L3 writes with zero corrupt entries. Estimated board energy for the two
turns was 11.30 / 9.46 kJ. Identical replies included tool calls and
arguments. Treat this as a check of the combined result. The paired
single-change comparisons above provide the attribution.

The five live parity checks reported zero maximum logprob difference.
Eight concurrent responses matched. Radix, RAM and NVMe restores reused
588 of 590 tokens with matching answers and top-five logprobs. Both GPUs
passed the Nano parity executable. The combined test library (899 kernels)
and two test objects (259 kernels) passed the zero-spill audit.

**Decision.** Retain the revised paths. The strongest full-model evidence
is for dense Q8. Recheck the small-context logits regression and repeat
small differences on diverse prompts before introducing further switches.
The comparison did not change any serving defaults.

### How to repeat the isolation

Use separate source trees and the [trial server](crates/vegart-cli/examples/prefill_trials.rs).
The individual switches below existed only in the measurement build.
The stock prefill microbenchmark covers earlier tile choices. Repeating
these comparisons requires a test build with both dispatch paths.

1. For the loader, compare the pinned copy loop from `d0040b9` with
   `df23fe9` in [device.rs](crates/vegart-hip/src/nemo/device.rs) and
   [mem.rs](crates/vegart-hip/src/mem.rs). Keep the newer kernels in both.
   Start the stage timer after stream creation and stop after the final
   weight transfer has completed.
2. For compute, use `git diff df23fe9 e13e801 -- kernels/include`.
   Keep the same packing, weights and metadata. Bring both versions
   of the affected implementations into a temporary benchmark, renaming
   the earlier functions. Set the dispatch once per trial before
   submitting any work. The baseline uses the older implementation for
   each set bit in the table below.
3. Use a set bit for the earlier path. Run masks
   `0,126,2,123,8,111,64,95,80,127,1,125,4,119,16,63,32,47`, then reverse
   the order. The joint attention mask is 80. The control endpoints are
   127 and 0. Keep adaptive backoff and grammar jumps disabled with
   the trial server's fixed `mtp` parameter for these numeric comparisons.
   Repeat the head comparison with masks 0, 32, 32, 0 at each fixed
   depth 0–3, zero filler words and 72 output tokens.
4. Verify the [quality gates](AGENTS.md#output-quality--parity-gate).
   Compare ordered response digests and proposal counts, then examine
   stage intervals, wall time and energy. Keep synthetic kernel timings
   separate from timings for complete requests.

| Bit value | Dispatch to vary |
| ---: | --- |
| 1 | Dense Q8 tiles and matrix shape selection |
| 2 | BF16 branch of `precise` |
| 4 | Expert tiles and grouping-specific launches |
| 8 | GDP state update and its dot product |
| 16 | Sparse index scoring |
| 32 | Vocabulary branch of `precise` |
| 64 | Attention logits and value gathering |

## Nano scheduling, cache writes and GPU transfers

### Short arrivals during a solo prefill

These [resource trials](README.md#short-arrivals-and-resource-trials)
use the Nano Q8 kernels at `e340566` with the scheduler and trial
controls described below. The unmodified build matched the reference
executable byte for byte. Two dedicated 32 GiB MI50s at 180 W each,
graphs off, GPU timing on, parallel vision with no CU mask, eight slots,
1,048,576 tokens, 80 GiB RAM and 64 GiB private L3 with budget replay.
The engine and private cache start fresh per case except for explicit
reopens. Weights stay loaded across profiles. Fixed scheduler settings
are SRPF, short-prefill-first, 2,048 idle tokens and separate 128-token
prefills alternating with two decode steps when busy. Adaptive MTP
pauses at four active decoders.

Report medians across paired rounds, reversing arm order each round.
CPU ms are process user plus system time from Linux process counters.
Energy integrates both board power readings at roughly 50 ms intervals
through the final idle check. It excludes CPU, storage and other system
power. Busy seconds integrate each card's busy percentage and add the
two results to estimate device work, even when the cards overlap. Host
wait is elapsed time, not CPU use. No whole-system energy claim follows
from a board-only difference.

**Arrival test.** Submit a 31-token greedy arithmetic question 80 ms
after a cold 2,334-token request starts, with no preceding decoder.
Compare idle budgets of 2,048, 512 and 1,024 to yielding at 2,048.
The first trial let a complete short batch return before a long
neighbour only when the short prompts totalled at most 64 tokens.
Four rounds. Compare short content, finish reason and token counts,
and the long output including top-five logprobs.

| Policy | Short TTFT ms (range) | Long request ms | CPU ms | Board J | Busy s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 3,135 (3,131–3,139) | 3,268 | 1,535 | 988 | 5.01 |
| 512 | 1,375 (1,369–1,377) | 3,598 | 2,095 | 1,021 | 5.12 |
| 1,024 | 2,557 (2,553–2,559) | 3,306 | 1,555 | 987 | 5.11 |
| Yield | 260 (259–261) | 3,288 | 1,565 | 984 | 5.06 |

The long request cost about 20 ms more with yield while the short
question saved 2.88 s. A smaller fixed budget increased pipeline
refill work even when no new request needed attention. With arrivals
at 450 and 1,350 ms the means fell from 2,771 to 308 ms and 1,871
to 252 ms. For a solo 2,341/72-token control, two pairs with no
interruptions took 3,642 ms with either setting.

**Bursts.** Three or seven simultaneous short prompts exceeded the
aggregate limit. The slowest question still waited 2,815 or 2,929 ms
with the first version. Reproduce this control by using
`total_tokens <= blk_toks` in the planner's idle join check. The
revised check tests each completed member individually during idle
prefill and retains the aggregate limit during decode. A skipped
long request ages normally and leads the next sweep.

In the revised build the same two-pair burst test produced the results
below. Each short request uses 31 tokens. Submit after 80 ms unless
otherwise specified. The first pair of numbers reports the mean
slowest short TTFT per run, the second the mean long request duration.
The counter incremented once per interrupted case and never in controls.

| Short arrivals | Short TTFT ms, direct / yield | Long ms, direct / yield | CPU ms | Board J |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,132 / 260 | 3,270 / 3,285 | 1,555 / 1,570 | 981 / 983 |
| 1 at 450 ms | 2,773 / 312 | 3,281 / 3,254 | 1,535 / 1,410 | 991 / 983 |
| 1 at 1,350 ms | 1,865 / 252 | 3,269 / 3,263 | 1,530 / 1,425 | 997 / 954 |
| 3 | 3,210 / 379 | 3,373 / 3,440 | 1,715 / 1,785 | 1,022 / 1,034 |
| 7 | 3,451 / 638 | 3,655 / 3,757 | 2,125 / 2,220 | 1,086 / 1,076 |

Prefer the optional yield path for latency-sensitive service. It
keeps the normal idle budget. At eight occupied slots the long request
cost 102 ms more and the server used about 95 ms more CPU time.
The tests cover an isolated interruption. Repeated arrivals, larger
prompts with small uncached suffixes and image-prefill interruption
are outside this timing claim. A waiting text request must have at
most 64 input tokens before cache lookup to trigger a yield.

### Ready L3 restores at a Nano device-batch boundary

The serving reference was `91bfc3b`. The candidate used
`2533e7d` with MTP cost and energy feedback disabled, plus the
optional `scheduler.nemo_yield_l3_ready` control. All comparisons
used two 32-GiB MI50s at 180 W each, eight slots, the 1,048,576-token
shared context, 64 GiB private L3, the same Q8 and vision paths,
2,048/128-token prefill budgets, 128-token short-yield limit,
adaptive MTP with its four-decoder pause, and 64-row buffered
stage links. Demand clocks retained their 30-second hold across
consecutive profiles. Both arms used the same ready-read RAM
recheck.

The prior cost study found that a complete L3 read can sit in the
actor's completion queue while a long GPU prefill finishes. The
new optional per-ticket signal is published after a verified
result reaches that queue. At the existing device-batch callback,
an eligible solo long text prefill checks short pending text
restores and cancellation flags. It uses the existing partial
prefill and normal actor admission paths. The actual early
returns appear in `cache.async_l3_ready_prefill_yields`.
The option is disabled by default.

**Primary workload.** The synthetic raw foreground request
gained 236 tokens over RAM from a 448- or 2,048-token persisted
prefix, with eight new tokens left. A 2,304-word text request
arrived after the background L3 read was observed pending.
Four paired rounds per prefix size, reversing arm order each
round, with fresh private caches and verified foreground and
background output digests.

| L3 prefix | Foreground TTFT ms, off / on | Ready-to-poll ms | Background completion ms | Board J | CPU ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 448 | 2,599 / 311 | 2,537 / 249 | 3,112 / 3,183 | 971 / 978 | 1,280 / 1,465 |
| 2,048 | 2,605 / 314 | 2,540 / 249 | 3,117 / 3,183 | 971 / 976 | 1,275 / 1,465 |

Medians; the foreground ranges were 2,592–2,604 versus
310–314 ms, and 2,600–2,607 versus 313–323 ms. All eight on
cases yielded exactly once, all eight off cases zero times.
The short response arrived about 88% earlier. The long
request incurred roughly 66–71 ms (about 2%) additional wall
time, and process CPU usage rose 14–15%. The board energy
change was small. One extra prefill sweep was needed, with
identical prefill token totals and identical logical cache
transfers and writes. The stage event times remained close.
Peak RSS and VRAM were comparable.

**Boundary and classification checks.** With 128 new tokens the
two-pair TTFT median was 2,769/487 ms and background completion
3,283/3,347 ms. Exactly one ready-L3 yield occurred in both on
trials. With 129 new tokens both arms yielded zero times
(TTFT 3,324/3,323 ms). The actual serving reference produced
about 2,592–2,595 ms for the primary eight-token suffix,
consistent with the comparison build's off arm.

An additional four paired synthetic serial-decision trials
primed a shared long state using two distinct questions, reopened
the private L3 and asked a changed question. Both arms reused
2,164 of 2,197 tokens. The one-token response time was
2,653/371 ms (ranges 2,649–2,664/369–373 ms), ready-to-poll
2,516/239 ms, background completion 3,171/3,234 ms,
CPU 1,325/1,490 ms and board energy 987/990 J. All probabilities
and background output digests matched, the prefill token total
was 2,364 and the published L3 volume 75.72 MiB in both arms.

**Controls.** When the long text request arrived first, its preceding
actor work delayed submission of the L3 read in both arms. Once that
read was pending, the new option interrupted the later prefill batch
when eligible. For the 448/2,048-token prefixes TTFT changed
3,076/3,085 to 2,863/2,869 ms, and the long request completed at
3,106/3,116 versus 3,187/3,191 ms. The option only addresses
results which have already been submitted to the reader.

Eight idle cases had zero ready-L3 yields in either arm, with
TTFT medians of roughly 62–67 ms. In four cases beside only a
synthetic 1,280-pixel vision request, both arms likewise had zero
ready-L3 yields; foreground TTFT was 68/62 ms and the image
request finished in 6,251/6,248 ms. The GPU vision path and
ordinary idle admission continue to use their existing scheduling.

**Slot coverage.** For one through seven simultaneous foreground L3
requests and one long text request, two paired rounds per width gave
the following medians. All enabled arms yielded exactly once, including
the eight-slot total case. The ordered foreground and background
digests matched across arms.

| Total requests | Foreground TTFT ms, off / on | Maximum foreground TTFT ms | Background completion ms | Board J |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 2,595 / 315 | 2,598 / 318 | 3,107 / 3,178 | 964 / 984 |
| 3 | 2,619 / 327 | 2,623 / 331 | 3,146 / 3,213 | 954 / 972 |
| 4 | 2,642 / 356 | 2,647 / 365 | 3,184 / 3,260 | 972 / 1,002 |
| 5 | 2,666 / 377 | 2,675 / 386 | 3,233 / 3,291 | 973 / 995 |
| 6 | 2,689 / 398 | 2,703 / 408 | 3,258 / 3,324 | 986 / 993 |
| 7 | 2,710 / 420 | 2,723 / 432 | 3,295 / 3,366 | 968 / 993 |
| 8 | 2,731 / 444 | 2,745 / 460 | 3,336 / 3,399 | 974 / 1,016 |

At eight total requests, the short one-token batch output rate rose
from 2.55 to 15.32 token/s, while the combined rate through
cache idle changed from 2.48 to 2.44 token/s. CPU was 1,850/2,040
ms; 2,387 prefill tokens and an additional prefill sweep were
measured. Prefill device event times on stages 0/1 were
2,667/2,410 ms versus 2,672/2,419 ms. Peak RSS was about
54,358 MiB in both arms, GPU peaks 30,595/30,797 MiB.
The additional board energy at high concurrency and the extra
host work are part of the latency trade-off.

**Mixed image and text workload.** The initial unguarded candidate
also interrupted solo text prefill while a vision job was active.
That increased the long-text completion time from about 4,265 to
6,738 ms with one foreground restore, and from 4,768 to 7,467 ms
with six. The latter increased process CPU from 8,745 to 13,450 ms.
This interaction is unacceptable for shared scheduling. The final
candidate disallows this new kind of yield while an image sequence
is active or an image lease is pending or executing. The ordinary
command-arrival yield path remains independent.

The corrected build reproduced the two-pair text result: TTFT
2,589/308 ms (range 2,584–2,594/306–311), ready-to-poll
2,523/247 ms, long completion 3,103/3,168 ms, CPU
1,280/1,450 ms, board energy 963/960 J. Both enabled trials
yielded once and both disabled trials yielded zero times.


In two paired rounds at each width with both text and vision active,
all eight trials recorded zero new yields. With one foreground restore,
short TTFT was 2,661/2,660 ms, text 4,286/4,282 ms, vision
9,044/9,045 ms, CPU 7,970/7,945 ms and board energy 2,386/2,369 J.
With six restores and two background requests, the corresponding values
were 3,344/3,400, 4,823/4,777, 9,084/9,092, 8,825/8,780 ms
and 2,399/2,420 J. Foreground and background digests were exact.
The median changes are small compared with the unguarded regression.

Reproduce the paired profile on exclusive devices with the same model
and a private L3 directory. The profile explicitly enables the L3
RAM-gain recheck. Both arms share the same executable and differ in
`yield_l3_ready` only. Use `--load both` for the image control,
`--slots 1 6` for two widths, and separate runs with
`--suffix-tokens 128` and `--suffix-tokens 129` for threshold checks.

```bash
python3 scripts/compare_nano_cache_costs.py --binary "$TRIAL" \
  --config "$CONFIG" --hardware "$HARDWARE_PROBE" --restore-first \
  --profile '{"idle":2048,"decoding":128,"steps":2,"grid":1024,"timings":true,"async_l3_recheck_gain":true}' \
  --load text --yield-l3-compare --rounds 4 --lengths 448 2048 \
  --gains 236 --slots 1 --tiers l3 --thresholds 64
```


The scheduler-only correction passed workspace and HIP Clippy, 259
workspace tests and eight trial-profile tests. The unchanged HIP
kernel inventory comprised 876 audited kernels without spills. The
five live parity paths had zero logprob difference and the eight
concurrent seeded sampling responses matched exactly.

#### Ready L3 restores alongside vision work

The serving reference was `0106955`, with the candidate based on
`2b5cce2`. MTP cost and energy feedback and immediate first decode
were disabled. The two 32-GiB MI50s retained 180 W each, eight slots,
1,048,576 positions, private 64-GiB L3, 64-token minimum L3 gain,
30-second demand clock hold and identical Q8 and vision paths.
The foreground gained 236 cached tokens beyond RAM from a 448-token
synthetic prefix with eight new tokens and one output token. Background
work used a 2,304-word text prompt and a synthetic 1,280-pixel image.
Each arm reopened its own private L3. Arm order reversed each round;
foreground tokens and top-five logprobs and both background outputs
were compared across arms.

The preceding unguarded experiment increased stage-0 prefill event
sum from roughly 4.9 to 7.2 s with one restore and 5.4 to 7.6 s with
six restores. Stage 1 remained near 3.6 s. `vision.encoding` includes
queued encoder commands and actual work. The native start counter
`vision.encoder_starts`, visible through the live status overlay,
identifies when the vision worker enters its own lane.

The new trials consider only already-started L3 reads with a short
uncached suffix and one output token. One mode yields while a single
parallel encoder is already running. A second mode also yields when
every image lease is still represented by an actor-queued command.
After this latter yield, normal admission and SRPF prefill retain the
original long chunk's dispatch boundary. The actor keeps queued commands
until that cursor is reached, up to four additional steps and with
fallback on cancellation or lack of progress. A third mode tries one
joint prefill sweep of at most 128 rows when up to 64 uncached tokens
belong to successfully restored short requests. Existing cache,
capacity and admission checks remain authoritative.

Two paired screening rounds with the image command queued gave
these medians. A separate two-run current serving reference produced
2,645 ms short TTFT, 4,308 ms long text and 9,003 ms image completion.

| Mode | Short TTFT ms | Long text ms | Image ms | CPU ms | Board J |
| --- | ---: | ---: | ---: | ---: | ---: |
| guarded | 2,650 | 4,270 | 9,030 | 7,905 | 2,359 |
| preserved dispatch boundary | 309 | 3,278 | 9,391 | 6,750 | 2,381 |
| also joined short sweep | 433 | 3,337 | 9,447 | 6,810 | 2,357 |

The preserved-boundary mode reduced long text time by 977/1,007 ms
and increased image time by 379/342 ms across the two pairs. The
observed encoder start occurred around 2.73–2.75 s in the guarded arm
after 2,056 prefill tokens, and around 3.50–3.52 s after 2,339 tokens
in both candidates. Stage-0/1 prefill event times were about 4.88/3.59 s
and 4.00/3.59 s. Encoder event time fell from 4.87 to 4.58 s. Less
actual overlap explains the latency trade-off. Cache writes (113.4 MiB),
prefill sweep counts and memory peaks remained close. Each enabled
candidate yielded once for the queued-image case. The joined sweep
was slightly slower in all three request latencies in this screening.

Two paired rounds with confirmed encoder start before foreground
submission exercised the initial active-encoder-only mode. Short
TTFT was 5,341/613 ms, long text 6,682/6,900 ms with paired changes
+614/−178 ms, image 8,644/8,710 ms, CPU 12,890/12,830 ms and board
energy 2,376/2,309 J. Ready-to-poll wait changed from 4,978 to 390 ms.
This motivated the second candidate's joined sweep and original chunk
boundary protection during an already-running encoder as well.

Four additional rounds per mode and width tested the confirmed
running encoder with immediate yield and with the joined sweep plus
preserved chunk boundary. All 24 digests matched.

| Restores | Mode | Short TTFT ms | Long text ms | Image ms | CPU ms | Board J |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | guarded | 5,358 | 6,681 | 8,679 | 12,945 | 2,340 |
| 1 | immediate | 618 | 7,237 | 8,758 | 13,150 | 2,353 |
| 1 | joined | 734 | 7,247 | 8,753 | 13,130 | 2,319 |
| 6 | guarded | 5,786 | 7,309 | 8,820 | 13,390 | 2,365 |
| 6 | immediate | 1,137 | 7,324 | 8,834 | 13,540 | 2,351 |
| 6 | joined | 837 | 7,293 | 8,803 | 13,490 | 2,339 |

At eight total requests the joined sweep shortened long text by
9–23 ms in every pair and image completion by 13–30 ms. CPU increased
80–140 ms and board energy fell 11–32 J. At one restore long text
was slower by 564–588 ms in three pairs and faster by 11 ms in one.
This leaves the general active-encoder case unproven for this early
interruption point.

With immediate first decode enabled in both arms, another three paired
rounds per width tested a checkpoint-only interruption for the running
encoder. The normal prefill callback runs after the planned checkpoint
capture and before the next device batch.

| Restores | Short TTFT ms | Long text ms | Image ms | CPU ms | Board J |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,899 / 3,025 | 6,458 / 7,031 | 8,666 / 8,678 | 12,290 / 12,890 | 2,333 / 2,342 |
| 6 | 5,725 / 3,127 | 7,043 / 7,083 | 8,701 / 8,738 | 13,210 / 13,250 | 2,336 / 2,370 |

Paired long-text changes were +65/+367/+827 ms at one restore and
+389/+20/+32 ms at six. The checkpoint mode was rejected for running
vision. A supplementary queued-image pair with immediate first decode
enabled reproduced 2,670/308 ms short TTFT, 4,286/3,282 ms long text and
9,028/9,395 ms image completion. The broader queued repeat was stopped
after the complete pair to make time for the restricted-mode acceptance.

The restricted mode 5 limits the opt-in to a cold solo 2,048-token
prefill chunk, a single image lease, one output token per foreground
request, up to eight remaining tokens and four blocks of additional
gain per restore. Every foreground restore must be verified. For a queued
image command it requires one or six foreground restores and preserves
the original dispatch boundary. For an already-running image encoder it
requires six and tries the joined short sweep. All other image cases
retain the existing guard. The independent first-decode control is
explicitly enabled during the combined acceptance fixture.

```bash
python3 scripts/compare_nano_cache_costs.py --binary "$TRIAL" \
  --config "$CONFIG" --hardware "$HARDWARE_PROBE" --restore-first --load both \
  --profile '{"idle":2048,"decoding":128,"steps":2,"grid":1024,"timings":true,"async_l3_recheck_gain":true,"first_decode_immediate":true}' \
  --rounds 2 --lengths 448 --gains 236 --slots 1 6 --tiers l3 --thresholds 64 \
  --l3-vision-modes 0 5 --vision-first
```

Omit `--vision-first` for the queued-image fixture.

Two new pairs per width, with immediate first decode enabled, verified
mode 5 during a running encoder. The one-restore negative control
produced zero extra yields in both arms. With six restores the enabled
arm yielded once per trial. Median short TTFT was 5,767/835 ms,
worst 5,778/845 ms, long completion 7,089/7,077 ms, image 8,742/8,731 ms,
CPU 13,250/13,415 ms and board energy 2,354/2,334 J. Long completion
was 8–16 ms earlier in both pairs, and image completion was 4–17 ms
earlier. Stage-0 device prefill time fell by 292–388 ms. Logical writes
and sweep counts matched. All foreground and background digests matched.


Two additional paired rounds at each width with a queued image command
also passed the narrow scope checks. Values are guarded / mode 5.

| Restores | Short TTFT ms | Long text ms | Image ms | CPU ms | Board J |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,659 / 311 | 4,277 / 3,283 | 9,038 / 9,404 | 7,930 / 6,755 | 2,369 / 2,377 |
| 6 | 3,444 / 420 | 4,756 / 3,456 | 9,077 / 9,570 | 8,715 / 7,185 | 2,423 / 2,440 |

Long text improved by 986–1,002 ms and 1,289–1,313 ms in the two
respective widths. Image completion increased by 358–374 ms and
492–495 ms; host CPU fell about 15–18%, with small board energy changes.
Every enabled trial yielded once. All output digests and probabilities
matched. The restricted mode addresses the measured long-text regression
with a modest image-latency trade-off for queued encoding. Outside its
narrow admission conditions the default guard remains in effect.

The restricted mode passed workspace and HIP Clippy, workspace and
trial-profile tests and 43 Python tests. No kernel changes were made;
the unchanged 876 gfx906 kernels were audited at zero scratch spill.

The combined acceptance on the restricted mode and immediate first decode
passed all five live parity paths with zero logprob difference, eight
concurrent seeded sampling responses, structured/native decisions, L1/L2/L3
reopen, parking and vision. A paired synthetic two-turn tool dialog
with thinking matched exactly (84/290 output tokens and 0/17,656 cached
tokens). Two additional paired staggered three-stream and dense four-stream
trials matched by digest. Mean first-request pause in the staggered
case changed from 191.8 to 14.4 ms, later TTFT about 393/404 ms, wall
2,849/2,812 ms and board energy 591/587 J. Dense four-stream trials
retained zero drafted tokens. The final opt-in is the bounded mode 5;
the default remains 0. Modes 1–4 retain the experimental comparison
behavior described above.

##### Two to five verified restores during active image encoding

Starting at `673fc24`, compare guarded mode 5 with one extra eligible width per trial. All members must already have verified reads. Keep the one-image, first solo 2,048-token chunk, one output token, eight-token suffix limit, four-block gain bound and joined sweep. The first-decode and arrival options were on. Each width used two sets of four paired rounds with reversing arm order, then reversed width order for the second set. Both arms used the same executable, two exclusive 180 W MI50s, the same kernels and fresh private caches. The driver observed a native encoder start before submitting the foreground group. A 448-token disk prefix gave 236 tokens over RAM. The long prompt had 2,304 filler words, the image was 1,280 pixels wide. Foreground responses and top-five logprobs, long text and image digests matched across arms, including cold, reopened and changed-continuation cases.

| Ready reads | Median long completion, guarded / early (ms) | Paired median change (min to max), ms | Slower pairs | Short TTFT guarded / early, ms |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 6,942 / 6,990 | +37.2 (+25.8 to +516.3) | 8/8 | 5,289 / 757 |
| 3 | 6,949 / 6,994 | +34.8 (+14.8 to +510.5) | 8/8 | 5,315 / 773 |
| 4 | 6,968 / 6,999 | +27.5 (+12.3 to +539.4) | 8/8 | 5,469 / 793 |
| 5 | 6,961 / 7,007 | +57.5 (+14.0 to +518.1) | 7/7 | 5,582 / 813 |

Long completion is client-observed duration from submission to the last response. Changes are computed within each pair before taking the median. In 31/32 pairs the candidate had one active-image yield and the reference zero. One extra width-five pair had no yield in either arm and a +521.1 ms long difference. Including it gives +61.9 ms over all eight pairs. On triggered pairs host CPU increased 180–190 ms across the four medians, board energy changed by +1.6/−9.8/−5.6/+7.8 J, image completion rose by 43/41/26/34 ms and logical write volume matched.

To reproduce, build the private trial binary at `673fc24` with the [width experiment patch](scripts/trials/l3-active-widths.patch) (`git apply --unidiff-zero` in a disposable checkout). Use the same binary for both arms. Run each width in ascending and then descending order. Use private L3 storage, exclusive devices and the demand-clock hold described above.

```bash
for width in 2 3 4 5; do
  python3 scripts/compare_nano_cache_costs.py --binary "$TRIAL" --config "$CFG" \
    --hardware "$PROBE" --profile '{"idle":2048,"decoding":128,"steps":2,"grid":1024,"timings":true,"async_l3_recheck_gain":true}' \
    --restore-first --load both --rounds 4 --lengths 448 --gains 236 --slots "$width" \
    --tiers l3 --thresholds 64 --l3-vision-modes 5 "$((width+4))" --vision-first
done
```

**Planned checkpoint control.** Apply the [checkpoint-only patch](scripts/trials/l3-active-widths-checkpoint.patch) on top of the width patch, rebuild the trial program and repeat the comparison with two rounds per width. Widths five and two received two and one extra pairs respectively. All eleven candidate arms yielded exactly once during active encoding and matched the reference output digests.

| Ready reads | Median long completion, guarded / checkpoint (ms) | Paired median change (min to max), ms | Slower pairs | Short TTFT guarded / checkpoint, ms |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 6,951 / 6,503 | −464.1 (−479.8 to +28.9) | 1/3 | 5,306 / 2,566 |
| 3 | 6,722 / 6,991 | +269.0 (+27.5 to +510.5) | 2/2 | 5,110 / 3,037 |
| 4 | 6,967 / 6,995 | +27.6 (+17.5 to +37.6) | 2/2 | 5,418 / 3,056 |
| 5 | 6,950 / 6,996 | +33.6 (−448.7 to +506.7) | 3/4 | 5,572 / 3,067 |

The first two width-two pairs saved 479.8 and 464.1 ms, then the repeat lost 28.9 ms. Paired median CPU and board energy changes were −450 ms and −5.1 J. At width five the two additional pairs both slowed long text. Keep the existing mode 5 restrictions. Only the width-two checkpoint case improved median long completion, with too few observations to establish latency stability. The patches target disposable checkouts.

Both private builds passed Clippy with and without HIP, 266 workspace tests and eight trial-profile tests. The width-two checkpoint build also passed the five live parity paths with zero logprob difference, concurrent seeded sampling, decisions, cache reopen/parking, vision and the paired synthetic two-turn high-thinking tool gate. The experiment changes no GPU kernels.

### Early admission of queued text with a published L3 match

The reference is the code at `2e1af34` (documentation tip `37bd72f`).
The binary rebuilt byte for byte. The candidate runs with
`scheduler.nemo_yield_l3_arrival` off and on, reversing order each
round. Use two exclusive 32 GiB MI50s at 180 W each, automatic DPM,
eight slots, a 1,024-token grid, 80 GiB L2 and a private 64 GiB L3.
Enable asynchronous restore and the redundant-read recheck, SRPF,
short-first, cached yields, verified L3 yields, a 128-token short
limit, first decode and vision mode 5. Use separate 2,048/128
prefill budgets, two decode steps and device timing. Greedy,
thinking off, no reserved capacity. Prime each synthetic prefix,
reopen the private store and populate a shorter RAM checkpoint.
Start a long text with 2,304 filler words before submitting the
foreground. Include logprobs in foreground comparisons.

```bash
python3 scripts/compare_nano_arrivals.py --binary "$TRIAL" \
  --config "$NANO_CONFIG" --hardware "$HARDWARE_PROBE" --rounds 2
```

Four pairs each for 448 and 2,048 saved tokens with 236 tokens of
gain over RAM and eight remaining. Two pairs for each control.
The 128/129 suffix controls use 448 saved tokens. The 64/63 gain
controls use 80 remaining. Miss changes the last saved token.
Bursts include one long neighbour in the job count. The label
case adds four pairs with a different synthetic client. Two
allowlisted, related single-token questions create a shared
checkpoint. After reopening, a changed 2,197-token question
reuses 2,164 tokens while long text is already active.

Medians off / on. Times in ms, energy in joules across both
boards through idle. Short is median first token within each group,
Worst the maximum, Long the neighbouring text duration. For the
single-label response timing includes receipt of the complete
response. Queue, ready wait and file time are per completed L3
restore, zero when none were recorded. GPU prefill sums both stages.

| Case | Short | Worst | Long | CPU | J |
| --- | ---: | ---: | ---: | ---: | ---: |
| Label | 2938 / 618 | 2938 / 618 | 3273 / 3335 | 1515 / 1700 | 992 / 958 |
| 448 | 2878 / 561 | 2878 / 561 | 3217 / 3282 | 1475 / 1670 | 975 / 942 |
| 2048 | 2891 / 564 | 2891 / 564 | 3227 / 3293 | 1490 / 1665 | 985 / 961 |
| 128 left | 3059 / 737 | 3059 / 737 | 3395 / 3459 | 1555 / 1740 | 1028 / 1029 |
| 129 left | 3319 / 3320 | 3319 / 3320 | 3298 / 3298 | 1360 / 1370 | 1026 / 1036 |
| +64 | 2992 / 668 | 2992 / 668 | 3330 / 3394 | 1525 / 1695 | 1017 / 995 |
| +63 | 3359 / 3362 | 3359 / 3362 | 3400 / 3404 | 1535 / 1540 | 1012 / 1033 |
| Miss | 3494 / 3490 | 3494 / 3490 | 3535 / 3530 | 1535 / 1520 | 1078 / 1079 |
| Idle | 62 / 63 | 62 / 63 | – / – | 110 / 105 | 20 / 20 |
| Text and image | 3250 / 3372 | 3250 / 3372 | 3439 / 3572 | 6785 / 6945 | 2349 / 2368 |
| 3 jobs | 2913 / 578 | 2915 / 580 | 3263 / 3322 | 1580 / 1760 | 993 / 957 |
| 4 jobs | 2927 / 601 | 2931 / 606 | 3291 / 3357 | 1675 / 1850 | 987 / 997 |
| 5 jobs | 2950 / 625 | 2956 / 631 | 3329 / 3393 | 1745 / 1945 | 989 / 975 |
| 6 jobs | 2973 / 652 | 2981 / 660 | 3365 / 3432 | 1870 / 2055 | 1005 / 970 |
| 7 jobs | 2993 / 671 | 3004 / 681 | 3395 / 3459 | 1940 / 2120 | 1000 / 1003 |
| 8 jobs | 3016 / 692 | 3028 / 704 | 3436 / 3504 | 2020 / 2250 | 1017 / 1002 |

| Case | Queue | Ready wait | File | GPU prefill | L3 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Label | 2551 / 254 | 250 / 232 | 8.08 / 7.49 | 5088 / 5067 | 76 / 76 |
| 448 | 2553 / 259 | 257 / 238 | 7.72 / 6.47 | 5021 / 5000 | 75 / 75 |
| 2048 | 2564 / 259 | 258 / 238 | 6.8 / 6.56 | 5033 / 5013 | 75 / 75 |
| 128 left | 2560 / 260 | 258 / 240 | 6.78 / 6.39 | 5295 / 5270 | 76 / 76 |
| 129 left | 2560 / 2559 | 479 / 480 | 6.58 / 7.08 | 5288 / 5287 | 76 / 76 |
| +64 | 2560 / 258 | 261 / 241 | 6.78 / 6.74 | 5194 / 5171 | 76 / 76 |
| +63 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 5269 / 5272 | 76 / 76 |
| Miss | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 5518 / 5517 | 76 / 76 |
| Idle | 0.05 / 0.03 | 0.4 / 0.96 | 6.41 / 6.4 | 32 / 32 | 31 / 31 |
| Text and image | 2590 / 2589 | 486 / 491 | 6.5 / 6.64 | 7753 / 7868 | 113 / 113 |
| 3 jobs | 2567 / 257 | 249 / 226 | 7.3 / 7.25 | 5046 / 5023 | 106 / 106 |
| 4 jobs | 2559 / 259 | 242 / 214 | 6.14 / 6.02 | 5057 / 5034 | 137 / 137 |
| 5 jobs | 2558 / 258 | 227 / 206 | 6.49 / 6.54 | 5074 / 5055 | 167 / 167 |
| 6 jobs | 2558 / 259 | 209 / 196 | 7.07 / 6.61 | 5093 / 5071 | 198 / 198 |
| 7 jobs | 2557 / 257 | 204 / 180 | 7.2 / 7.37 | 5108 / 5086 | 228 / 228 |
| 8 jobs | 2558 / 257 | 195 / 173 | 6.23 / 6.41 | 5124 / 5103 | 259 / 259 |

For the related label read (33 tokens left), time to the single
answer fell from 2,921–2,941 to 618–619 ms. Median CPU time rose
12% and the long neighbour finished 62 ms later. Both schedules
processed 2,364 prefill tokens, transferred 43.54 MiB H2D and
136.07 MiB D2H for KV and state, and published 75.72 MiB each.
Across the two main text cases the new times were 559–562 and
563–568 ms. In each positive case one early return let the actor
start reading and a second one handled the verified state. At
eight jobs even the slowest short stream reached first output in
704 ms (median of maxima). No extra admission return occurred for
the 129-token suffix, 63-token gain, equal-length miss, idle or
image control. Output and requested logprob digests matched.
Energy is variable and does not include CPU energy.

Two additional image pairs had zero arrival returns. Long text took
5,506 and 3,597 ms off versus 3,567 and 3,439 ms on, reversing
the direction of the initial two-pair difference. Concurrent image
timings vary significantly. No speedup is attributed to the option
for this control.

Clippy with and without HIP, 274 Rust and trial tests, the 876-kernel
zero-spill audit and 13 GPU tests passed. All five parity paths had
zero maximum logprob difference. Positive-temperature sampling,
structured responses, native decisions, vision and cache restores
passed. Two reversed pairs of seeded two-turn tool dialogues with
thinking matched exactly, reusing 17,656 tokens. Acceptance was
68.0–69.2%, with 664,731,648 state and 123,159,296 KV bytes
downloaded per dialogue. First-turn decode ranged from 69.08 to
78.49 tokens/s on the reference and 71.38 to 72.76 on the candidate,
second-turn rates from 83.88 to 84.13 and 85.00 to 85.06. Inter-token
times spanned 11.76–14.48 ms. No L3 errors were observed.

Prefer the opt-in for interactive text when a short disk-backed
suffix arrives during another prefill. The CPU and long-request
costs weigh against making it the portable default. Leave it off
for throughput-oriented service until tested with sustained
arrivals. The bounded probe can miss candidates beyond the scanning
budget and cannot guarantee successful disk validation.

### Sustained mixed arrivals and activity polling

The reference was `40ce6d1` on two gfx906 32 GiB cards at 180 W each.
The candidate skips repeated copies and RAM-prefix construction for requests
already checked against the L3 index in the current solo prefill slice.
It also exposes the compact activity snapshot. The comparisons used eight
shared slots, a 1,048,576-token context limit, parallel vision, GPU timings,
a private reopened L3, and greedy inference with thinking off. Clocks were
in automatic mode. Each comparison used a private loopback server and
exclusive device memory.

The [arrival driver](scripts/compare_nano_sustained.py) submits by wall-clock
schedule even when all client workers are occupied. Its latency includes
time waiting for a worker. For the width sweep, 32 requests arrived 120 ms
apart. Each block of eight contained one long text, one distinct image,
four one-token queries with a preseeded prefix, and two one-token queries
with a new first token. Eight distinct disk prefixes were used twice.
For the longer workload, 80 requests arrived 500 ms apart with up to 24
client workers. Its 40 preseeded prefixes were each used once. Queries
with a new first token have no matching published key. They do not
increment the failed disk-read counter.

```sh
python3 scripts/compare_nano_sustained.py --config "$NANO_CONFIG" \
  --binary "$TRIAL" --hardware "$HARDWARE_PROBE" --rounds 2
python3 scripts/compare_nano_sustained.py --config "$NANO_CONFIG" \
  --binary "$TRIAL" --hardware "$HARDWARE_PROBE" --width 24 --count 80 \
  --interval .5 --idle 2048 --rounds 1 --activity-path /v1/status/activity
python3 scripts/compare_nano_activity.py --config "$NANO_CONFIG" \
  --binary "$TRIAL" --hardware "$HARDWARE_PROBE"
```

For the 80-request workload, run the reference and candidate binaries in
ABBA order. Select `/v1/status` on the reference. The width sweep uses the
reference binary with idle budgets of 2,048 and 1,024 tokens in ABBA order.
Both keep the decoding prefill budget at 128 and perform two decode steps.
Measure elapsed time through queue drain, server CPU time, and integrated
combined board power. Board energy excludes host power. Power was sampled
every 100 ms, or 50 ms for the complete eight-client run. An earlier
partial single-client run stopped on a device telemetry read error and
was excluded from the width comparison.

**Activity polling.** Four alternating pairs on the same candidate server
returned identical idle counters. With 32 reads at 250 ms intervals the
full response carried 489,344 bytes and the compact response carried
1,312 bytes, excluding HTTP headers. Median server CPU time was 20 vs
15 ms with 10 ms accounting resolution. Board energy was 271.8 vs
271.5 J over 7.75 seconds, with overlapping ranges. For 400 consecutive
reads, median server CPU was 180 vs 40 ms, wall time 434 vs 184 ms and
payload 6,116,800 vs 16,400 bytes. The continuously polling consumer thus
avoids serializing and parsing unrelated diagnostic fields. The fixed-rate
experiment did not resolve an idle board-energy saving.

**Sustained arrivals.** Each run finished all 80 requests, restored the
40 disk prefixes, processed 35,699 prefill tokens, generated 110 output
tokens, and published 2,694 MiB. KV and recurrent-state D2H traffic
was 248 and 3,290 MiB. Stage 0 spent 45.50–45.53 s on prefill plus
13.35–13.62 s on vision, stage 1 spent 35.57–35.60 s on prefill.
The per-stage intervals can overlap. The observer saw up to 24
outstanding sequences. All four runs had identical per-request signatures.

| Metric | Reference range | Candidate range |
| --- | ---: | ---: |
| Elapsed | 60.69–60.81 s | 60.76–60.98 s |
| Tasks/s | 1.316–1.318 | 1.312–1.317 |
| p95 scheduled arrival to finish | 29.15–29.90 s | 29.83–30.05 s |
| Server CPU | 54.60–55.09 s | 54.70–54.71 s |
| Board J/task | 202.15–202.76 | 202.49–202.80 |
| Board J/output token | 147.02–147.46 | 147.26–147.49 |
| Cumulative activity payload | 4.046–4.047 MB | 10.30–10.34 kB |

One read-only external hardware monitor remained active at about 1 Hz.
Busy and clock samples from three complete eight-client trials in automatic
mode put mean device utilization at 78–81% and 56–66%. Observed core
states ranged from 925 to 1,725 MHz. Idle readings after GPU release
were around 18–21 W per board at 925 MHz core / 350 MHz memory.
Whole-host energy and CPU package energy were unavailable.


**Client width sweep.** Each cell lists the 2,048 / 1,024 idle budget.
Class latencies are medians within a run, then medians across the two
runs per arm. “Warm prefix” includes eight initial disk hits and their
later in-memory reuses. The 32 request signatures agreed across all 32
runs. Each run processed 13,934 prefill tokens, generated 44 output tokens,
transferred 97.0 MiB of KV D2H and published 1,093.6 MiB to L3.

| Clients | Warm prefix s | Cold s | Image s | Long text s | Drain s | CPU s | Board J/task |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.40 / 11.23 | 11.69 / 11.51 | 12.07 / 11.85 | 10.47 / 10.33 | 24.01 / 23.67 | 13.68 / 13.32 | 198.23 / 199.65 |
| 2 | 9.51 / 10.02 | 10.22 / 10.48 | 13.40 / 14.00 | 10.96 / 11.29 | 22.86 / 23.09 | 18.00 / 21.39 | 194.15 / 195.28 |
| 3 | 11.68 / 9.26 | 10.95 / 10.12 | 14.57 / 13.55 | 11.00 / 12.50 | 23.11 / 22.90 | 19.02 / 22.88 | 193.00 / 195.21 |
| 4 | 10.75 / 9.07 | 11.68 / 9.44 | 15.12 / 13.53 | 11.61 / 14.94 | 23.02 / 23.07 | 18.86 / 24.04 | 191.16 / 193.29 |
| 5 | 10.94 / 8.80 | 12.39 / 10.17 | 14.22 / 11.29 | 13.09 / 16.83 | 23.08 / 23.49 | 19.41 / 24.39 | 191.25 / 196.11 |
| 6 | 8.71 / 6.07 | 10.21 / 8.16 | 11.89 / 9.22 | 16.60 / 19.59 | 23.53 / 23.13 | 19.87 / 23.51 | 193.31 / 195.24 |
| 7 | 8.39 / 5.09 | 11.42 / 8.12 | 13.83 / 7.32 | 14.87 / 19.87 | 23.09 / 23.31 | 19.57 / 23.19 | 192.35 / 196.81 |
| 8 | 9.26 / 4.29 | 9.70 / 6.89 | 13.09 / 8.53 | 17.65 / 20.07 | 22.97 / 23.18 | 18.82 / 22.98 | 192.11 / 195.40 |

At widths 3–8 the smaller idle budget consistently improved median latency
for primed inputs while delaying long text. At seven clients the long
text median increased by 5.00 s. At widths 2–8 server CPU work rose
18–28% and median board energy rose 0.6–2.5%. Individual energy windows
overlap. The maximum scheduled-arrival latency across these finite runs
was 21.4 s. The operating profile retains the 2,048 idle budget.

**Repeated miss cost.** A CPU-only release microbenchmark filled the
command queue with synthetic misses against an empty RAM radix. After
the initial indexed check, six alternating pairs of 2,000 later-boundary
calls compared repeating RAM work with retaining the slice mask.
Median ns/call fell from 508 to 26 (one 449-token request), 11,710 to 43
(four × 2,049), and 70,506 to 43 (four × 8,192). The largest control
ranged from 68,457 to 72,044 ns. This isolates the callback, including
the queue lock. The mixed end-to-end trials above did not resolve a
server CPU or board-energy gain from that change.

Run the fixture in a disposable checkout to access the private queue:

```sh
trial_dir=$(mktemp -d)
git archive HEAD | tar -xf - -C "$trial_dir"
cat scripts/bench_short_arrival_misses.rs >> "$trial_dir/crates/vegart-runtime/src/engine.rs"
cargo test --release --manifest-path "$trial_dir/Cargo.toml" -p vegart-runtime \
  --lib time_repeated_short_arrival_misses -- --ignored --nocapture
```

**Parity and selection.** Workspace Clippy with and without HIP, workspace
and profile tests, the 876-kernel zero-spill audit and 13 GPU tests passed.
Five end-to-end paths had zero logprob difference. Sampling, concurrent
seeded requests, structured decisions in both label orders, vision and
parked/radix/L2/reopened L3 paths passed. One synthetic two-turn
thinking/tools pair per binary matched exactly. The second turn reused
17,656 tokens, generated 290 tokens, and measured 83.7/83.9 decode tok/s
and 11.95/11.92 ms ITL. Overall speculative acceptance was 69.2/69.0%.
The binaries transferred the same 117.45 MiB KV and 633.94 MiB state
D2H in that dialogue. The within-slice skip applies to the existing
early L3 admission policy. No scheduler setting change is required.
The compact activity endpoint is available to polling clients. The
full diagnostic endpoint remains available for clients requiring it.

### Matched inference and cache comparison

[Paired replay](scripts/compare_nano_pair.py) of the combined changes.
A uses `f2fc742`, B uses `8ecb4d0` with
`cache.async_l3_recheck_gain = true`. Both use the same Nano weights,
eight slots, 80 GiB L2, 64 GiB L3, compact single-label-set reads,
128-token cached yield, adaptive MTP, batch mode 3 and automatic
clocks at 180 W per board. Neither uses request-scoped hints.
Run A/B then B/A on exclusive devices. Each arm reloads weights
and starts a fresh engine and private cache for every case.
Temperature zero, no thinking. Short binary choice, 2,304 filler
words before a longer writing task, distinct text streams with
96-token caps, then the same streams with top-five logprobs on
alternating requests starting with the first. Mixed at one slot
is the dense-only control. For L3, prime one shared chat request
with 448 filler words and reopen the store before simultaneous
one-token replays. Exclude priming and model load from the metrics.

Build the trial binary at both revisions. Use the same configuration
except for the RAM recheck in B. Run on a private GPU host with a
private NVMe temporary directory.

```bash
python3 scripts/compare_nano_pair.py --reference "$OLD_TRIAL" --candidate "$NEW_TRIAL" \
  --old-config "$OLD_CONFIG" --config "$NEW_CONFIG" --probe "$HARDWARE_PROBE" --rounds 2
```

Means of two runs per arm, A / B. First output is the median across
streams. Wall spans first submission to last response. ITL divides
summed post-first durations by remaining tokens. Prefill counts
uncached tokens per prefill busy second. Decode counts all tokens
after each stream's first over the interval from first output to last
response. Total counts all output tokens per wall second.

| Task | First ms | Wall ms | ITL ms | Prefill tok/s | Decode tok/s | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision 1 | 215 / 218 | 215 / 218 | – / – | 467 / 464 | – / – | 4.64 / 4.58 |
| Long 1 | 3057 / 3061 | 4497 / 4501 | 15.2 / 15.2 | 764 / 763 | 66.0 / 66.0 | 21.3 / 21.3 |
| Text 1 | 83.0 / 83.0 | 1374 / 1371 | 13.6 / 13.6 | 321 / 320 | 73.6 / 73.8 | 69.9 / 70.0 |
| Text 2 | 128 / 128 | 2022 / 2013 | 16.7 / 16.5 | 248 / 249 | 98.0 / 98.4 | 95.0 / 95.4 |
| Text 4 | 290 / 287 | 2538 / 2521 | 24.2 / 24.0 | 330 / 332 | 155 / 156 | 151 / 152 |
| Text 8 | 597 / 578 | 4110 / 4091 | 37.7 / 37.5 | 315 / 324 | 190 / 190 | 187 / 188 |
| Mixed 1 | 85.1 / 85.9 | 1817 / 1827 | 18.2 / 18.3 | 324 / 316 | 54.9 / 54.6 | 52.8 / 52.5 |
| Mixed 2 | 130 / 130 | 2696 / 2489 | 23.0 / 20.7 | 223 / 228 | 72.8 / 79.1 | 71.2 / 77.2 |
| Mixed 4 | 290 / 262 | 3929 / 3651 | 38.8 / 35.9 | 299 / 296 | 98.8 / 108 | 97.7 / 105 |
| Mixed 8 | 640 / 604 | 6809 / 5836 | 65.4 / 55.6 | 278 / 296 | 114 / 133 | 113 / 132 |
| L3 1 | 54.7 / 56.5 | 54.8 / 56.6 | – / – | 120 / 122 | – / – | 18.2 / 17.7 |
| L3 2 | 76.3 / 73.5 | 95.9 / 92.5 | – / – | 121 / 123 | – / – | 20.9 / 21.6 |
| L3 4 | 116 / 116 | 165 / 164 | – / – | 121 / 121 | – / – | 24.3 / 24.4 |
| L3 8 | 187 / 173 | 271 / 265 | – / – | 134 / 136 | – / – | 29.5 / 30.2 |

| Task | CPU ms | Both J | J/output token | Busy s | RSS GiB | VRAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision 1 | 220 / 225 | 60.9 / 59.4 | 60.9 / 59.4 | 0.26 / 0.25 | 52.2 / 52.2 | 30.1 / 30.1 |
| Long 1 | 2675 / 2670 | 1166 / 1157 | 12.1 / 12.1 | 6.43 / 6.42 | 52.3 / 52.3 | 30.1 / 30.1 |
| Text 1 | 1455 / 1460 | 235 / 220 | 2.45 / 2.30 | 1.34 / 1.31 | 52.3 / 52.3 | 30.1 / 30.1 |
| Text 2 | 2025 / 2005 | 386 / 378 | 2.01 / 1.97 | 1.96 / 1.93 | 52.3 / 52.3 | 30.1 / 30.1 |
| Text 4 | 2730 / 2700 | 465 / 473 | 1.21 / 1.23 | 2.42 / 2.44 | 52.3 / 52.4 | 30.1 / 30.1 |
| Text 8 | 4310 / 4290 | 844 / 845 | 1.10 / 1.10 | 3.94 / 3.97 | 52.5 / 52.6 | 30.1 / 30.1 |
| Mixed 1 | 1900 / 1915 | 248 / 247 | 2.58 / 2.58 | 1.33 / 1.34 | 52.4 / 52.5 | 30.1 / 30.1 |
| Mixed 2 | 2670 / 2475 | 391 / 394 | 2.04 / 2.05 | 1.93 / 2.02 | 52.4 / 52.4 | 30.1 / 30.1 |
| Mixed 4 | 4155 / 3875 | 518 / 526 | 1.35 / 1.37 | 2.58 / 2.52 | 52.4 / 52.5 | 30.1 / 30.1 |
| Mixed 8 | 7080 / 6090 | 954 / 916 | 1.24 / 1.19 | 3.99 / 4.01 | 52.6 / 52.6 | 30.1 / 30.1 |
| L3 1 | 90.0 / 100 | 17.4 / 14.7 | 17.4 / 14.7 | 0.02 / 0.02 | 52.4 / 52.4 | 30.1 / 30.1 |
| L3 2 | 160 / 170 | 21.8 / 23.2 | 10.9 / 11.6 | 0.05 / 0.04 | 52.5 / 52.5 | 30.1 / 30.1 |
| L3 4 | 290 / 285 | 18.6 / 19.1 | 4.65 / 4.78 | 0.09 / 0.08 | 52.5 / 52.4 | 30.1 / 30.1 |
| L3 8 | 500 / 490 | 40.6 / 32.0 | 5.08 / 4.00 | 0.19 / 0.12 | 52.7 / 52.5 | 30.1 / 30.1 |

| Task | Dense D2H | KV H2D | State H2D | KV + state D2H | L3 writes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision 1 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 31.0 / 31.0 | 31.0 / 31.0 |
| Long 1 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 105 / 105 | 44.7 / 44.7 |
| Text 1 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 30.2 / 30.2 | 0.00 / 0.00 |
| Text 2 | 2.00 / 2.00 | 0.00 / 0.00 | 0.00 / 0.00 | 60.4 / 60.4 | 0.00 / 0.00 |
| Text 4 | 4.00 / 4.00 | 0.00 / 0.00 | 0.00 / 0.00 | 121 / 121 | 0.00 / 0.00 |
| Text 8 | 8.00 / 8.00 | 0.00 / 0.00 | 0.00 / 0.00 | 242 / 242 | 0.00 / 0.00 |
| Mixed 1 | 119 / 119 | 0.00 / 0.00 | 0.00 / 0.00 | 30.2 / 30.2 | 0.00 / 0.00 |
| Mixed 2 | 247 / 135 | 0.00 / 0.00 | 0.00 / 0.00 | 60.4 / 60.4 | 0.00 / 0.00 |
| Mixed 4 | 384 / 194 | 0.00 / 0.00 | 0.00 / 0.00 | 121 / 121 | 0.00 / 0.00 |
| Mixed 8 | 767 / 389 | 0.00 / 0.00 | 0.00 / 0.00 | 242 / 242 | 0.00 / 0.00 |
| L3 1 | 1.00 / 1.00 | 3.14 / 3.14 | 30.2 / 30.2 | 30.6 / 30.6 | 30.6 / 30.6 |
| L3 2 | 2.00 / 2.00 | 6.29 / 3.14 | 60.4 / 60.4 | 30.6 / 30.6 | 30.6 / 30.6 |
| L3 4 | 4.00 / 4.00 | 12.6 / 3.14 | 121 / 121 | 30.6 / 30.6 | 30.6 / 30.6 |
| L3 8 | 8.00 / 8.00 | 25.1 / 3.14 | 242 / 242 | 30.6 / 30.6 | 30.6 / 30.6 |

| Task | GPU 0 J | GPU 1 J | GPU 0 GiB | GPU 1 GiB | Chunk ms | All tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision 1 | 33.7 / 32.9 | 27.2 / 26.4 | 29.9 / 29.9 | 30.1 / 30.1 | – / – | 464 / 458 |
| Long 1 | 582 / 582 | 584 / 575 | 29.9 / 29.9 | 30.1 / 30.1 | 15.2 / 15.2 | 539 / 539 |
| Text 1 | 101 / 105 | 134 / 115 | 29.9 / 29.9 | 30.1 / 30.1 | 13.6 / 13.6 | 91.0 / 91.2 |
| Text 2 | 153 / 152 | 233 / 226 | 29.9 / 29.9 | 30.1 / 30.1 | 16.7 / 16.5 | 125 / 125 |
| Text 4 | 213 / 214 | 253 / 260 | 29.9 / 29.9 | 30.1 / 30.1 | 24.2 / 24.0 | 198 / 199 |
| Text 8 | 381 / 395 | 463 / 450 | 29.9 / 29.9 | 30.1 / 30.1 | 37.7 / 37.5 | 244 / 245 |
| Mixed 1 | 108 / 111 | 140 / 136 | 29.9 / 29.9 | 30.1 / 30.1 | 18.2 / 18.3 | 68.8 / 68.4 |
| Mixed 2 | 167 / 160 | 225 / 233 | 29.9 / 29.9 | 30.1 / 30.1 | 23.0 / 20.7 | 93.5 / 101 |
| Mixed 4 | 236 / 238 | 283 / 289 | 29.9 / 29.9 | 30.1 / 30.1 | 38.8 / 35.9 | 128 / 138 |
| Mixed 8 | 438 / 416 | 516 / 500 | 29.9 / 29.9 | 30.1 / 30.1 | 65.4 / 55.6 | 147 / 172 |
| L3 1 | 5.90 / 5.98 | 11.5 / 8.70 | 29.9 / 29.9 | 30.1 / 30.1 | – / – | 91.2 / 88.7 |
| L3 2 | 10.2 / 10.8 | 11.7 / 12.4 | 29.9 / 29.9 | 30.1 / 30.1 | – / – | 104 / 108 |
| L3 4 | 5.78 / 6.37 | 12.8 / 12.7 | 29.9 / 29.9 | 30.1 / 30.1 | – / – | 121 / 122 |
| L3 8 | 17.2 / 16.2 | 23.4 / 15.8 | 29.9 / 29.9 | 30.1 / 30.1 | – / – | 147 / 151 |

CPU is server process time. Board energy and summed busy seconds
are integrated at about 25 ms through the idle check. Short one-token
runs have very few samples. RSS includes mapped weights at the end,
VRAM is the larger sampled peak. Transfers and published L3 volume
are MiB, state refers to GDN. Chunk intervals count content-bearing
events and can span multiple tokens. All tok/s combines uncached
prefill and output. Physical SSD writes, transient host memory peaks
and whole-system power were not measured.

All 56 groups matched on text, completion lengths, termination and
requested logprobs. Eight mixed streams improved wall time by 14.3%
(6,784–6,834 to 5,789–5,882 ms), CPU by 14.0% and energy by 4.0%
(951–957 to 908–924 J). Four mixed streams varied from 3,459 to
3,842 ms on B. At two and four mixed streams mean energy rose
slightly. Plain text and the long prompt changed little. Each L3
stream hit 468 tokens. At eight slots KV uploads fell by seven eighths
with unchanged GDN uploads. Keep the combined policy for this workload
mix. These are direct comparisons, with no additive savings assumption.

### Request-scoped prefix reuse

Reference `8ecb4d0` versus the same settings plus
`scheduler.hinted_boundary_min_tokens = 1024` and
`cache.penultimate_boundary_persist_on_reuse = true`. Leave the
global penultimate threshold unset. Hardware and automatic clocks as
in the paired comparison above. Two pairs in opposite order, fresh
isolated caches per case except for explicit reopen. Use the
[shared-state inputs](../scripts/compare_nano_cache_costs.py) as a
portable equivalent. Submit serial Chat Completions with a system
message, a user message with 2,112 repeated words and a final user
question. Enable logprobs with one greedy output token, no thinking
and an allowlist of single-token labels. Set
`chat_template_kwargs.shared_prefix` to true only for related,
distinct reads. Repeat with the first two options reversed, a binary
predicate and a three-level scale. Compare response and logprob
digests. For reopen, use the same private L3 and the first and third
questions. The exact client template affects token counts.

Mean serial group times include client work. CPU is server time.
Board joules include both devices through the idle check.

| Case | Wall ms old / new | CPU ms | Board J | New prefill tokens |
| --- | ---: | ---: | ---: | ---: |
| Single | 2,950 / 2,948 | 1,160 / 1,140 | 926 / 917 | 2,220 / 2,220 |
| Identical read reused by caller | 2,941 / 2,944 | 1,155 / 1,155 | 909 / 914 | 2,220 / 2,220 |
| Four short | 769 / 779 | 775 / 800 | 173 / 162 | 298 / 298 |
| Two long | 4,544 / 3,147 | 1,665 / 1,465 | 1,414 / 959 | 3,416 / 2,276 |
| Four long | 6,246 / 3,397 | 2,420 / 1,705 | 1,952 / 1,029 | 4,642 / 2,366 |
| Two after reopen | 203 / 213 | 300 / 260 | 42 / 40 | 33 / 37 |
| Four long with image | 6,945 / 4,030 | 3,020 / 2,330 | 1,956 / 1,050 | 4,686 / 2,378 |

Four long reads ranged from 6,243–6,248 to 3,395–3,399 ms.
Each follow-up restored 2,164 tokens and the first reuse promoted
one boundary. GDN downloads fell from 241.5 to 211.3 MiB and L3
publication from 197.7 to 167.1 MiB. No additional boundary for
single, duplicate-only or short controls. Reopen restored 2,216 and
2,164 tokens, four fewer on the second read than the reference.
All 28 groups matched including logprobs. Prefer the hint for known
fan-out with serial execution. Keep the default off for independent
traffic. Omitting the hint restores ordinary planning.

### Single-token reads and longer arrivals

The reference was `e4ea697` with the optional 64-token yield policy
enabled. On the same two 32 GiB MI50s at 180 W each, replayed the
reference settings in the candidate and alternated them with
`nemo_yield_tokens = 128`, `nemo_yield_cached = true` and
`nemo_compact_labels = true`. The [trial server](crates/vegart-cli/examples/prefill_trials.rs)
rebuilt the engine and private L3 per arm. Eight slots, SRPF, separate
2048/128 prefill budgets, two decode steps, adaptive drafts up to three,
batch mode 3, tiled parallel vision, device timings, buffered stage
link from 64 rows, graphs off. On-demand clocks with a 30 s hold.
Reversed arm order every round. All reads used temperature zero,
one output token, logprobs and no thinking.

A synthetic client asked for a capital with two options, then swapped
them. The four-read repeat case used both orders twice. The distinct
case used both orders, a binary question and a three-level scale.
Wall times include loopback HTTP and client processing. CPU ms combine
server and harness. Board joules include both devices through the reply.
Short samples have limited power resolution. Four paired rounds,
medians with ranges across rounds. Each warm round averages 12 identical
calls after one primer. CPU and energy for warm calls are per call.

| Input | Reference ms | Candidate ms | CPU ms | Board J |
| --- | ---: | ---: | ---: | ---: |
| 107 tokens cold | 269 (267–279) | 265 (261–266) | 240 / 229 | 49.8 / 48.1 |
| Warm, 3 tokens replayed | 25.6 (25.4–26.7) | 23.9 (23.3–24.8) | 31.3 / 29.6 | 5.1 / 4.2 |
| Four reads with repeats, serial | 522 (516–557) | 515 (512–519) | 534 / 519 | 105 / 106 |
| Four distinct reads, serial | 759 (753–761) | 756 (751–769) | 741 / 746 | 172 / 171 |

For two allowed IDs, counters showed 8 B H2D and 12 B D2H (including
status) in place of a 1,048,576 B dense download. Four distinct solo
rows returned 52 B. The forward still computes the full vocabulary.
Gathering reduces transfer and host normalization work. The small cold
timing differences alone are inconclusive. Native unmasked reads retain
the full distribution for absolute probability mass and argmax diagnostics.

Client-side reuse of identical validated reads within one request cut
the repeated case to 466 ms, 437 CPU ms and 96 J. Submitting all four
concurrently cost 630 ms and 115 J for repeats but took 725 ms and 145 J
for distinct questions. With a serial first read and up to three in
flight afterwards, distinct questions took 731 ms and 150 J. Two at a
time took 772 ms. Concurrent submissions can recompute shared prefixes
and coalesced rows retain dense downloads. No automatic fan-out or
cross-request result cache was added.

With 2,112 padding tokens before the same tasks (two reversed rounds),
the four serial reads took 6.22 / 6.21 s for the old / compact path.
Uncached work totalled 4,642 tokens. The first changed instructions
reused only 1,024 tokens. A later fork checkpoint let the fourth read
reuse 2,168. Parallel submission of all four took 8.05 s, 5,786
uncached tokens and 2,429 J versus 1,936 J serial. Launching three
after the first ranged from 4.74 to 7.80 s. Prefix availability at
admission matters more here than saving the logit download.
Two rounds per native route with four mixed questions gave 448 / 450 ms
for Decisions and 448 / 447 ms for System One, with four dense rows each.
A 320 × 180 image and one masked question took 1,023 / 997 ms with
overlapping ranges. A seven-question set including 104 labels and a
ten-level scale returned 528 B of status and logits versus 7 MiB.

**Arrival test.** Submit the 107-token question 80 ms after a cold
2,334-token prefill becomes active. Four rounds. The longer prompt
requested at most eight tokens with top-five logprobs. Time through the
one-token reply, long time to first content and long total time in ms.

| Limit and options | Question (range) | Long first / total | CPU ms | Board J |
| --- | ---: | ---: | ---: | ---: |
| 64 | 3,374 (3,368–3,384) | 3,472 / 3,490 | 1,858 | 1,007 |
| 128, dense | 438 (437–442) | 3,389 / 3,408 | 1,597 | 1,010 |
| 128, cached and compact | 436 (436–439) | 3,392 / 3,411 | 1,597 | 1,012 |
| 256, cached and compact | 437 (435–441) | 3,394 / 3,412 | 1,603 | 1,017 |

The latency gain comes from scheduling. The sum of both cards'
prefill, decode, draft and vision event times increased from 5.19 to
5.26 s with the 128-token policy. Board energy was close. For a
174-token arrival only the 256-token setting reduced the wait
(3,393 to 532 ms, long total 3,512 to 3,503 ms, two pairs).
A 296-token arrival waited about 3.57 s throughout. At a 450 ms offset
the 107-token case went from 3,005 to 485 ms with the 128-token policy.
With a concurrent 640 × 360 image, waits were 567 / 542 ms, image
completion 1,755 / 1,681 ms and neither run interrupted image work.

After priming a 2,220-token question, replaying the final four tokens
beside a long prefill took 2,494 / 202 ms. The neighbour took 3,118 /
3,191 ms, CPU time rose from 1,229 to 1,415 ms and board energy was
947 J in both arms. With the choices swapped, 1,196 tokens still had
to run, so there was no yield and latency stayed near 4.68 s.
Two pairs per case. Long cache probes are bounded and advisory. The
read-only check cannot see checkpoints stored only on disk.

Add one to six short arithmetic streams beside the 107-token
question and long prefill, two pairs per size. Median wait in ms with
64 / 128 (cached, compact). A pending arithmetic stream already
triggers an interruption at 64. The idle completion rule determines
whether all short requests return before the resumed long neighbour.

| Slots | Question | Slowest additional first token | Long total | CPU ms | Board J |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 3,058 / 527 | 3,055 / 523 | 3,803 / 3,546 | 2,157 / 1,820 | 1,040 / 1,019 |
| 4 | 3,081 / 589 | 3,079 / 586 | 3,840 / 3,624 | 2,195 / 1,912 | 1,076 / 1,056 |
| 5 | 3,155 / 638 | 3,153 / 636 | 4,034 / 3,685 | 2,566 / 1,958 | 1,097 / 1,054 |
| 6 | 3,179 / 707 | 3,177 / 705 | 4,080 / 3,765 | 2,616 / 2,048 | 1,059 / 1,080 |
| 7 | 3,161 / 782 | 3,159 / 779 | 4,139 / 3,857 | 2,543 / 2,156 | 1,090 / 1,088 |
| 8 | 3,192 / 836 | 3,190 / 833 | 4,175 / 3,931 | 2,602 / 2,224 | 1,123 / 1,098 |

At eight slots the question ranged from 3,191–3,194 / 830–842 ms.
The compact path correctly stayed inactive on coalesced rows. Energy
varied in both directions. No general energy saving follows from these
small samples.

**Attribution and checks.** A separate diagnostic build timed two
paired rounds. For the 107-token question beside a long prefill,
template plus tokenization took 0.52 / 0.40 ms, waiting for the
actor's submission reply 2,463 / 178 ms, then 908 / 257 ms to the
first token. That last interval includes admission, other scheduled
work, prefill and sampling. An isolated warm read spent 2.81 / 2.59 ms
matching and restoring cache state and 1.07 / 0.005 ms sampling
(24 calls per arm). The final synchronized read took 8.31 / 8.24 ms
including outstanding device work. These are nested intervals.
No isolated PCIe latency is inferred from them.

Across 202 profiles (10 reference, 176 candidate including controls,
16 diagnostic), all 24 workloads matched their answer and logprob
checks. Single-token classification exceeded 95% mass in both option
orders. Native distributions matched. Checks included 247 workspace
tests, seven trial tests, Clippy, zero spill on 876 kernels and all
13 CTests. [Kernel parity](kernels/tests/test_nemo_parity.cu) checked
bitwise gather and masked NaN/Inf rejection. The five-path gate had
zero maximum logprob difference. Sampling at positive temperature,
structured output, elastic vision, parked, radix, L2, L3 reopen and
fork-point replays passed. The two-turn [tool workload](scripts/compare_nano_q8.py)
used the recommended seeded sampling with thinking, two rounds per
binary in reverse order. Both output digests matched, with 17,656
cached tokens in turn two. Decode was 87.6–90.6 tokens/s, ITL
11.04–11.41 ms, acceptance 67.1–68.6%, 664,731,648 B state and
123,159,296 B KV downloads per run, two L3 writes and no L3 errors.

**Decision.** Retain 64, cache estimation off and compact labels off
as portable defaults. Prefer the 128-token cached and compact profile
on this hardware for interactive, masked one-token work. It bounds
each short member at half the larger trial limit and has coverage
through eight slots. Evaluate 256 separately with repeated medium
arrivals and multiple competing streams before broadening that
recommendation. Revert the three trial controls to their defaults
to recover the previous policy.

**Reproduction.** Build the [loopback trial server](README.md#short-arrivals-and-resource-trials)
and use the settings above. Run the following transfer and scheduling
probe from the repository root with `NANO_CONFIG` set. It uses synthetic
token IDs to match the request lengths. Client rendering and HTTP
wrapper costs in the tables depend on the caller. For the semantic
checks run [verify_decisions.py](scripts/verify_decisions.py) against a
separate private trial profile.

```bash
PYTHONPATH=scripts python3 - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import os, time
from compare_prefill import body, complete, profiles, status, wait_idle
from compare_nano_engine import SCHEDULER
from verify_and_bench import http_json
arms = [(64, False, False), (128, True, True), (128, False, False), (256, True, True)]
with profiles("target/release/examples/prefill_trials", os.environ["NANO_CONFIG"]) as (start, _, advance):
    for n in (107, 174, 296, 2220):
        for i in range(4 if n == 107 else 2):
            for limit, cached, compact in arms[::1 if i % 2 == 0 else -1]:
                url = start(dict(SCHEDULER, short_prefill_first=True, yield_prefill=True,
                                 yield_tokens=limit, yield_cached=cached, compact_labels=compact))
                req = dict(prompt=[1234]*n, temperature=0, max_tokens=1,
                           allowed_token_ids=[26875,4513], logprobs=1)
                def read():
                    return http_json(url, "/v1/completions", req, timeout=60)
                if n == 2220:
                    http_json(url, "/v1/completions", dict(req, prompt=req["prompt"][:-4]))
                    wait_idle(url)
                text = "Read this list:" + " green"*2304 + "\nReply only with the number 713."
                lead = body(status(url)["model_id"], text, 8)
                with ThreadPoolExecutor(1) as pool:
                    f = pool.submit(complete, url, lead)
                    deadline = time.monotonic() + 5
                    while not status(url)["active_sequences"]:
                        if f.done() or time.monotonic() >= deadline:
                            raise RuntimeError("no active prefill")
                        time.sleep(.005)
                    time.sleep(.08)
                    result, ms = read()
                    _, usage = f.result()
                stats = wait_idle(url)["backend"]
                print(n, limit, cached, compact, ms, usage["ms"], stats["nemo_prefill_yields"], result["usage"])
                advance()
PY
```

For the 2,220-token probe, inspect the reported cache hit before
interpreting the result. The primer saves a 2,216-token request-end checkpoint to model a short suffix.

### Short checkpoint admission under load

The [admission driver](scripts/compare_nano_resources.py) builds twelve
unrelated prompts, repeats four in RAM, reopens the private L3 in a new
engine and sends eight more. The replay case repeats the exact prompts.
The dialog case appends an assistant response and another user turn.
The original prompt lengths were 24, 27, 31, 35, 40, 44, 50, 59, 76,
112, 184 and 297 tokens. Use greedy sampling, up to six output tokens
and top-five logprobs. No thinking. The two paired rounds compare all
output texts, finish reasons and logprobs.

A threshold of 2,000 µs/MiB did not change admission in this cold
sequence. At 4,000 the first twelve writes fell to five, reducing
published data from 370.25 to 156.10 MiB. At 8,000 there were four
writes and 125.51 MiB. The time estimate changes with preceding work.
The value alone cannot specify a stable cutoff by length.

**Length limit.** With asynchronous L3 restore, the disk candidate
must gain at least 64 tokens over memory. A checkpoint shorter than
64 cannot meet that condition, even after restart. We compared normal
admission with 8,000 µs/MiB limited to 63 tokens, preserving eligibility
from 64 through 256 regardless of prefill speed. No changes to the
protection of fork points or message boundaries.

The raw case uses two independent token prefixes at each of 32, 48, 64,
80, 96 and 128 tokens via the completions endpoint. Extend one twin
in RAM by eight tokens, then both twins after reopening, using a distinct
suffix and a single greedy output token. Both this and warm replay
prime the estimator with the same 2,341/72 workload before timing.
The write totals below include the one 44.74 MiB primer write in those
two cases. Timing and D2H deltas exclude the primer. Each row aggregates
the cold, memory and reopened phases once, then averages two runs.

| Case | Writes | Published MiB | KV D2H MiB | CPU ms | Board J | Reused RAM / disk tokens in either arm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact replay | 16 / 8 | 492.62 / 247.88 | 9.43 / 6.29 | 3,445 / 3,165 | 853 / 855 | 108 / 288 |
| Follow-up | 24 / 10 | 737.75 / 309.46 | 12.96 / 7.46 | 4,020 / 3,440 | 953 / 929 | 108 / 288 |
| Warm replay | 17 / 9 | 537.36 / 292.62 | 9.43 / 6.29 | 3,400 / 3,160 | 870 / 879 | 108 / 288 |
| Raw extension | 31 / 23 | 964.86 / 720.12 | 14.14 / 11.00 | 3,455 / 3,205 | 681 / 700 | 448 / 736 |

The bounded policy reduced CPU work and logical writes in each
comparison. Board energy varied, including a 2.7% rise on raw extensions.
Two raw second uses enqueued promotions in about 0.65 ms total.
Both arms recovered eight disk hits. Raw request latencies summed
to 3,071 / 3,075 ms. One warm replay had an extra half second
waiting for idle after responses. The timed requests themselves summed
to 3,653 / 3,625 ms. RAM consumption still includes deferred states.
The write reduction measures synthetic reuse, not a forecast of
SSD wear or a reason to shrink any cache budget.

**Why cap the policy?** In a separate pair of reversed sweeps, raw
extensions after the long primer lost two of eight disk hits at
4,000 µs/MiB and four at 8,000 without the length cap. Restored
tokens dropped from 736 to 592 and 368, respectively. Raw board
energy averaged 704, 768 and 855 J at zero, 4,000 and 8,000. The
first raw trial stopped on a driver import error before returning
data. The corrected trial reran both orders. Prefer the 63-token
limit with 8,000 when reducing write and CPU load on this profile.
This conclusion depends on the asynchronous reader's minimum gain
and does not transfer directly to synchronous readers.

### Buffered transfers and load

The [link suite](scripts/compare_nano_resources.py) compares direct
copies with two additional pinned 6 MiB buffers and event-ordered
copy streams. Four pairs per case. Cold uses 2,341 input and 72 output
tokens, greedy with two drafts. Solo, three and eight generate 72
tokens per stream with alternating seeded and greedy requests. Seed
851 plus index, temperature 1, top-p 0.95, top-k 20. Overlap adds a
cold prompt and a short arrival to three 80-token streams. Energy
includes the subsequent warm replay, elapsed time excludes it.
Tools uses the [two-turn workload](#full-model-q8-measurements)
twice per arm, with the same 17,657-token start, 17,656 tokens
reused on turn two and thinking high only in that case.

| Workload | Elapsed ms | Copy ms | Host wait ms | CPU ms | Board J | Busy s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 3,645 / 3,632 | 19.80 / 18.01 | 888 / 869 | 1,715 / 1,700 | 1,095 / 1,074 | 5.55 / 5.48 |
| Solo | 943 / 947 | 3.45 / 1.92 | 364 / 355 | 1,025 / 1,040 | 209 / 204 | 0.88 / 0.90 |
| Three | 1,927 / 1,940 | 5.87 / 3.79 | 719 / 718 | 1,980 / 2,000 | 434 / 445 | 1.84 / 1.82 |
| Eight | 3,099 / 3,095 | 10.33 / 7.13 | 1,321 / 1,308 | 3,495 / 3,500 | 707 / 709 | 2.89 / 2.88 |
| Overlap | 5,967 / 5,957 | 26.93 / 22.52 | 2,111 / 2,081 | 4,745 / 4,735 | 1,695 / 1,692 | 7.89 / 7.97 |
| Tools | 30,010 / 29,942 | 159.82 / 145.82 | 6,627 / 6,434 | 12,870 / 12,720 | 8,958 / 9,077 | 47.20 / 46.55 |

Each cell gives direct / buffered medians. The two transfer directions
are summed for copy time. Cold improved in all four pairs, saving 7–19 ms
and 13–33 J. Three streams used more energy in three of four pairs.
Tools saved host time but increased board energy in both pairs, despite
the same accepted/proposed counts (166/241 and 161/239). Arrival times
with three streams differed by less than 1 ms at the medians. Copy
time alone does not predict service latency.

**Selective buffering.** The next build adds
`pipeline.nemo_async_link_min_rows`. Default one preserves the earlier
opt-in behaviour. The trial sets 64. Four alternating pairs per case,
fresh direct controls. The 2,341-token case buffered 18 of 44 transfers
per run. Wall time fell from 3,646 to 3,632 ms and energy from 1,090
to 1,076 J. All pairs saved 3–22 ms and 7–21 J. Median host wait
fell from 888 to 870 ms. Single-stream decode buffered nothing.
Three streams used 0–1 buffered transfers per run and eight used 1–2.
Eight-stream latency was 3,103 / 3,098 ms and energy 709 / 717 J.
The allocation still costs 12 MiB of pinned memory.

A busy 128-token prefill can split into smaller device batches.
An initial assertion requiring at least one buffered transfer stopped
the overlap test. After correcting that test, repeat all four pairs
with `--suite overlap --link-min-rows 64`. None reached the threshold
in the repeated series. Median elapsed time was 5,965 / 5,971 ms and
the longest stream gaps were 268 / 269 ms. With zero buffered transfers
these differences measure run-to-run variation.

The final long tool trial combined yielding, bounded admission and
the 64-row link. Two pairs. First output arrived after 23.742 /
23.683 s. Total elapsed time was 30.030 / 29.911 s, CPU time
12.875 / 12.705 s and board energy 9.027 / 9.127 kJ. The combined
arm buffered 149 transfers per run. Both arms published 186,525,449
bytes, transferred 123,159,296 KV and 664,731,648 state bytes and
matched the earlier ordered output digest. The different adaptive
proposal counts (323/475 accepted versus 332/482) limit attribution.
A combined comparison cannot isolate a link-only energy difference.

**Decision.** Leave buffering off by default. Consider the 64-row gate
for workloads dominated by cold prefills. Lower copy and wait times
alone do not establish lower total energy on a mixed service. Revisit
with a representative workload distribution and host power data.
Leaving the option off frees both additional buffers. Returning
`nemo_yield_prefill` to false and `l3_short_min_us_per_mib` to zero
restores the original scheduling and admission policies. The new
optional controls leave old configurations and cache formats intact.

**Checks.** Both resource builds passed workspace Clippy with and
without HIP. The revised build passed 244 workspace tests, seven
trial-server tests and the audit of 869 unchanged kernels at zero
scratch bytes. The final driver passed 36 Python tests. The Nano
device suite, five live parity paths (maximum logprob difference
zero against the unmodified build without drafting), eight-way
sampling, decision, alias, structured output, positive-temperature,
vision, parked, radix, L2 and L3 reopen checks passed with the three
options together. Tool comparisons used synthetic requests with
two turns of at most 1,024 completion tokens each. Any performance
claim is limited to the cases measured here.

### Stage overlap and selective transfer cost

The `f2fc742` timing reference retained the same 128-token mixed-load
budget and two decode steps. Two runs per arm, 96 tokens per stream.
Means of two trials, wall ms / CPU ms / board J.

| Workload | Mode 3 auto | Mode 1 combined | Mode 2 overlap |
| --- | ---: | ---: | ---: |
| 3 blended streams | 2,562 / 2,510 / 587 | 2,555 / 2,505 / 584 | 2,539 / 2,560 / 637 |
| 3 seeded number sequences | 1,599 / 1,515 / 408 | 1,711 / 1,615 / 402 | 1,599 / 1,520 / 402 |

For blended streams the automatic mode overlapped two pairs across
both runs, fixed overlap 86. Stage 0/1 prefill, target and draft event
totals rose from 1,010/1,454 to 1,156/1,585 ms with fixed overlap.
Host blocking wait fell from 955 to 787 ms. The two fixed-overlap energy
readings were 694 and 581 J, against 578 and 595 J for automatic mode.
For predictable streams auto and fixed overlap both used 48 overlaps,
and each saved 6.5% wall time and about 6% CPU compared with combined
verification. The board energy difference between the combined and
automatic modes was small and varied. Retain mode 3.

The selective transfer comparison used thresholds of 64 rows, 32 rows
and direct copies. Each case had two alternating rounds. Means of two
trials, wall ms / CPU ms / board J.

| Workload | 64 rows | 32 rows | Direct |
| --- | ---: | ---: | ---: |
| 4,096 words plus 384 tokens | 8,183 / 4,465 / 2,307 | 8,175 / 4,445 / 2,319 | 8,196 / 4,480 / 2,316 |
| Three decoders, long prefill, short arrival and warm replay | 6,989 / 5,005 / 1,780 | 6,968 / 4,990 / 1,769 | 6,969 / 4,990 / 1,770 |
| 640 × 360 image and three text requests | 2,001 / 2,195 / 411 | 2,049 / 2,265 / 417 | 1,982 / 2,210 / 414 |

At 4,096 words the two buffered thresholds used 32 and 33 transfers
per run, and the sum of the device copy times was 38.52, 38.23 and
39.78 ms. Host blocking wait was 2,012, 2,015 and 2,045 ms. Mixed
load at threshold 32 buffered 55 transfers per run compared with zero
at 64. Wall time and energy were effectively unchanged. The smaller
threshold did not help the concurrent image. All 30 verification and
transfer runs matched their output digests. Retain the 64-row threshold.

The text path puts MTP and the vocabulary head on stage 1. In a single
seeded stream its target and draft events took about 624 ms versus 488 ms
on stage 0. For eight dense streams the target event totals were about
1,773 versus 1,470 ms. With concurrent vision, the combined prefill,
decode, draft and vision event totals at the 64-row threshold were
1,870 / 471 ms on stages 0/1. Timed event categories can overlap, and
subtraction from wall time would overstate exact idle time. Sampled GPU
busy values for the eight-stream dense cases varied widely. The fixed
layer split is part of the native pack and state geometry. Moving MTP or
vision to the other device would need separate device memory, transfer
and full-context validation. The measured margin with vision remains
about 749 MiB on the first card. Retain the stage layout and the existing
parallel image worker.

## Routed MXFP4 projections

The [synthetic trial](README.md#routed-mxfp4-trials) measures the routed
branches alone on two gfx906 GPUs at 180 W each. Every token selects ten
distinct experts from pools of 16, 64 or 512. The 512-expert case also
covers 1–4, 5, 8 and 15 rows. The larger cases span 16–128 rows including
17, 37, 63, 65 and 127. Weights include both signs, exponent zero and
variable nonzero E8M0 scales. Check every finite output bit against arm 0
before timing. Check paired activation bytes and scales separately,
including zero blocks and exact rounding ties. Four alternating rounds
use four repetitions at 32 or more rows and twelve below. Packing uses
six rounds of forty. The repeated buffers favor cache reuse.

| Arm | Up projection (threads / lanes / rows per subwave) | Down projection (same units) |
| --- | --- | --- |
| 0 | Original including pack | Original including pack |
| 1 | 128 / 8 / 1 for singles, 128 / 8 / 2 otherwise | 128 / 64 / 1 singles, 256 / 32 / 1 pairs, 128 / 16 / 1 quads |
| 2 | 64 / 8 / 2 | 128 / 32 / 1 |
| 3 | 128 / 8 / 2 for singles, 128 / 8 / 1 otherwise | 256 / 16 / 1 |
| 4 | 256 / 8 / 1 | 256 / 64 / 2 |
| 5 | 128 / 8 / 4 | 64 / 16 / 1 |
| 6, grouped | Duplicate first rank in unused lanes, 128 / 8 / 2 | Same padding, 128 / 64 / 1 |
| 7–9, grouped | Eight ranks, 128 / 8 / 1, 2 or 4 | Eight ranks, 128 / 32, 16 or 64 / 1 |
| Last (6 or 10) | Selected including pack | Selected including pack |

A 16-lane padded quad down tile needed 296 B scratch and 256 VGPRs.
It was excluded before timing. The 64-lane replacement passed the audit
but duplicating work on partial tiles was costly. Eight-way reuse saved
time with concentrated routing but regressed with a wider pool. At 32
rows and 64 experts the eight-rank, four-row up tile cut elapsed time
by about 20%. At the same length and 512 experts it cost about 11%.
Retain existing pair and quad routing. Padding and eight-way grouping
below 128 rows are benchmark-only options.

Each routed assignment computes 768 × 4096 products in each direction.
At 128 rows that gives 8.05 billion nominal operations per projection
counting two per multiply-add. The up projection folds three blocks per
eight-lane partition. The quad down projection uses 16 lanes and four
accumulators per thread. The 32-lane alternative reduced VGPRs from
55 to 46, but ran slower on most quad cases. For 128 rows and the
512-expert pool the original up tile took about 2.09 ms on device 0,
roughly 3.86 TOP/s. Logical weight bytes per launched group are
1,671,168 including scales. Actual DRAM traffic depends on sharing
and cache hits. No physical HBM counters were collected.

The diagnostic pass uses 15 and 13 routed layers on the two target
stages and one per draft step on device 1. With 2,341 prompt tokens,
18 full 128-row chunks spent 951.8 of 2,533.9 ms and 873.9 of 2,297.8 ms
in both routed projections including pack (37.6% and 38.0%).
Three-row verification shares were 27.3% and 22.5%, one-row target
shares 19.5% and 16.5%, and proposal shares 4.9–5.2%. Excludes
routing, grouping, weighted combination, shared experts, dense Q8,
BF16 and vocabulary projection. Stage intervals can overlap. Diagnostic
synchronization and event overhead affect short operations especially.

For a 128-row sweep, each projection ran four alternating rounds
on each GPU. The scalar and vector down pack took 76.7 / 51.5 µs
and 75.8 / 50.9 µs respectively in the initial sweep. At one row
the vector path cost slightly more. Keep scalar packing below three
rows and for all up inputs. The up projection for pairs now uses
256 threads for one output per eight lanes. At 32 rows, 512-expert
pool, the first two sweeps measured a 9–10% reduction on each card.
Quad down uses 256 threads with 16 lanes per output. The original
128-thread choice was 0.1–2.7% slower across the 64–128 row sweep
with three pool sizes on both devices.

**Full 128-row groups.** At this exact size both projections can
benefit from eight ranks even with the wider pool. The first direction
uses four outputs per eight lanes, the second one per 16 lanes.
With 1,280 ranks the maximum number of groups is
floor((1,280 + 7 × 512) / 8) = 608. These require 4,864 integers,
within the existing space for 5,120. No change to model weights,
rank selection, scale rounding, reduction order or final scatter.

Median per projection including packing (µs), original / selected.
The deterministic 512-expert pool touches 353 experts at 128 rows
and uses 506 quads or 353 groups of eight. Thus the original up tile
had a logical weight rate of about 405 GB/s in the initial sweep.
The additional -1 case first touches all 512 and then assigns eight
more ranks to each of 96 experts. It verifies the 608-group bound.

| Pool | Up GPU 0 | Up GPU 1 | Down GPU 0 | Down GPU 1 |
| --- | ---: | ---: | ---: | ---: |
| 512 | 2,106 / 2,063 | 2,074 / 2,031 | 2,313 / 2,125 | 2,285 / 2,086 |
| 64 | 1,775 / 1,675 | 1,756 / 1,661 | 1,814 / 1,727 | 1,793 / 1,710 |
| 16 | 1,730 / 1,604 | 1,722 / 1,582 | 1,775 / 1,657 | 1,758 / 1,631 |
| -1 | 2,514 / 2,643 | 2,498 / 2,610 | 2,541 / 2,497 | 2,508 / 2,461 |

The last distribution costs 1.3–1.7% across the two projections.
Revisit distribution-sensitive dispatch if this pattern is frequent.
In the first development run a stale scale pointer in the harness
was detected on the transition from 128 to 127 rows. Repack for
each shape and use only the complete reruns.

### Full-model selection

Baseline `1923f8f`. The intermediate build changed paired packing and
pair/quad tiles only. The final candidate also used groups of eight
at exactly 128 rows. To reproduce the intermediate choice in a separate
build, keep the 4-rank route and dispatch branches for the full batch in
both `nemo_mixer.cuh` and `nemo_projection.cuh`. Use the same native pack,
two 32 GiB MI50s at 180 W each, demand clocks on auto, eight slots,
1,048,576 positions, 64 GiB private L3, 2,048/128 prefill budgets,
two decode steps, direct launches, timings, quad mode, buffered link
from 64 rows, adaptive MTP, batch mode 3 and target-only from four
decoders. Fresh cache per task. The [driver](scripts/compare_nano_mx.py)
uses greedy sampling, two drafts for the fixed comparison, four rounds
alternating baseline, final, intermediate and reverse. Each arm ran a
repeated word and a seeded list of varied words, both 2,341 input and
72 output tokens. All matched by response digest. CPU is process time,
board energy sums power samples at 100 ms intervals. No host energy.

| Mean per request | Baseline | Intermediate | Final |
| --- | ---: | ---: | ---: |
| Repeated TTFT ms | 3,086 | 3,071 | 3,018 |
| Total ms | 3,695 | 3,678 | 3,624 |
| Prefill / decode tokens/s | 759 / 116.6 | 762 / 116.9 | 776 / 117.0 |
| CPU ms / board J | 1,745 / 1,060 | 1,743 / 1,053 | 1,720 / 1,014 |
| Varied TTFT ms | 3,131 | 3,113 | 3,069 |
| Total ms | 3,741 | 3,719 | 3,678 |
| Prefill / decode tokens/s | 748 / 116.4 | 752 / 117.1 | 763 / 116.6 |
| CPU ms / board J | 1,843 / 1,044 | 1,830 / 1,012 | 1,825 / 1,053 |

Final vs baseline TTFT ranges were 3,016–3,020 vs 3,082–3,090 ms and
3,067–3,071 vs 3,130–3,134 ms. Board energy fell 4.4% on the repeated
case (1,033–1,076 to 1,011–1,018 J) and rose 0.9% on varied words
(1,037–1,047 to 1,046–1,062 J). These results depend on the prompt
and sampling interval. Decode stayed near 8.6 ms/token with 100%
draft acceptance. End RSS was 52.2–52.3 GiB. Published L3 data was
46,909,762 bytes for each request.

A second series used the [fixed, mixed and tools suites](scripts/compare_nano_q8.py)
in A/B then B/A order. Use the same board sampler with a 0.1 s interval
and the server process counters from [the resource driver](scripts/compare_nano_resources.py).
For the two-turn synthetic tool workload only, use high reasoning,
temperature 1, top-p 0.95, top-k 20 and a limit of 1,024 tokens each.
Compare the original and selected profiles with the same scheduler
and private caches. The intermediate comparison ran three fixed pairs
and two pairs each for mixed and tools. Its fixed mean TTFT went from
3,086 to 3,067 ms and energy stayed at 1,054 J. Its long tool TTFT
went from 23,713 to 23,602 ms with 8,928 to 8,778 J per dialogue.

| Case | TTFT ms | Total ms | Decode tokens/s | ms/token | Board J |
| --- | ---: | ---: | ---: | ---: | ---: |
| prefill | 3085.2 / 3013.7 | 3696.5 / 3621.0 | 116.2 / 116.9 | 8.61 / 8.55 | 1061.1 / 1037.9 |
| depth-0 | 98.5 / 97.3 | 1100.3 / 1098.7 | 70.9 / 70.9 | 14.11 / 14.10 | 155.6 / 160.3 |
| depth-1 | 99.1 / 98.2 | 789.8 / 804.3 | 102.8 / 100.6 | 9.73 / 9.95 | 124.0 / 123.5 |
| depth-2 | 98.4 / 96.9 | 697.8 / 693.5 | 118.4 / 119.0 | 8.44 / 8.40 | 107.3 / 108.0 |
| depth-3 | 98.7 / 98.4 | 641.4 / 647.5 | 130.8 / 129.3 | 7.64 / 7.73 | 93.9 / 99.9 |

| Case | Short TTFT ms | Overlap ms | Max stream gap ms | CPU ms | Board J |
| --- | ---: | ---: | ---: | ---: | ---: |
| mixed-2 | 271.5 / 262.1 | – | – | 1500 / 1465 | 933 / 965 |
| mixed-3 | 299.7 / 292.6 | 5130.9 / 5103.5 | 240.6 / 239.5 | 3660 / 3655 | 1361 / 1356 |
| mixed-4 | 339.1 / 332.2 | 5552.5 / 5523.1 | 255.6 / 256.5 | 4145 / 4120 | 1504 / 1459 |
| mixed-5 | 374.2 / 372.4 | 6078.8 / 6005.2 | 274.5 / 273.5 | 4755 / 4750 | 1598 / 1620 |
| mixed-6 | 281.5 / 278.5 | 5937.5 / 5884.9 | 250.6 / 248.7 | 4875 / 4820 | 1578 / 1554 |
| mixed-7 | 304.6 / 295.9 | 6486.7 / 6438.5 | 258.9 / 256.1 | 5505 / 5555 | 1725 / 1695 |
| mixed-8 | 309.1 / 304.9 | 6636.8 / 6579.8 | 261.0 / 258.0 | 5725 / 5710 | 1737 / 1753 |

Two-slot runs have no leading text stream. At larger widths the
overlap interval starts when submitting the long request and ends
after the last leading stream and long reply. The gap column averages
each run's longest stream gap during overlap. The short question
arrives after 80 ms. Each mean improved by 2–9 ms. Energy varied in
both directions. Peak sampled VRAM across these arms was 30.02 and
30.21 GiB including mapped buffers, sampled every 500 ms. Short peaks
may be missed. The fixed probes accepted 35/36, 46/48 and 52/55
drafts respectively for depths 1, 2 and 3 in each arm.

The long tool test matched both outputs, tool arguments and usage in
all four trials. First TTFT went from 23,721 to 23,200 ms. The second
turn reused 17,656 tokens and took 2,104 vs 2,071 ms to first output,
84.4 vs 85.3 decode tokens/s and 11.84 vs 11.72 ms/token. Whole-dialogue
draft acceptance averaged 69.0% vs 68.7%. CPU time fell from 13,190
to 12,875 ms. Board energy went from 8,917 J (8,838–8,996) to 8,757 J
(8,720–8,793).

**Decision.** Two further fixed pairs confirmed a small short-output
trade-off. Across four pairs, mean 72-token wall time at depth 1 rose
from 790.7 to 800.0 ms (one 818.1 ms sample). At depth 3 it rose from
642.7 to 647.1 ms. The latter energy estimates rose from 87.2 to 103.6 J
(76.5–94.5 vs 87.2–112.6 J, only eight samples per job). Depths 0 and
2 stayed within 1 ms. Recheck with sustained decode and denser reliable
energy samples before attributing the difference to a specific kernel.
The 2,341-token case improved from 3,695 to 3,622 ms in these four pairs.

Keep the selected dispatch for the consistent prefill gain, faster
mixed arrivals and lower long-dialogue CPU work and energy. No general
decode or energy gain is established. The default `nemo_prefill_quads`
remains false. Setting it false uses pairs for larger batches. For
an exact fallback including packing, rebuild the reference.
The full library and benchmark audits found zero scratch bytes across
880 and 95 kernels respectively. Both builds passed 274 Rust and
profile tests, both Clippy configurations, 13 GPU tests, five parity
paths with zero logprob difference, sampling, cache, image and
structured-output checks. Every matched trial retained its answer
digest. The full selected series covered 96 profiles including the
intermediate controls and additional fixed pairs.

### Compile-time MXFP4 codebook

A trial replaced the 16-byte constant MXFP4 table with four compile-time
words, following the existing IQ4_NL lookup. Both versions were built from
`8974cf9` with Clang 17 in the release configuration and their `gfx906` code
was compared. No GPU timing was run.

Only the eight `expert_tile` variants changed. In each of them the reference
already loads the whole table with one scalar load per launch and keeps it in
scalar registers, so the inner loops never read it. The trial removed that
load and its address setup, added 4 to 23 scalar moves, and left the vector
memory instructions unchanged. Total length changed by −1 to +18
instructions out of 353 to 6,706. All 880 kernels kept zero scratch spill.

**Decision: not adopted.** The expected saving in constant cache traffic does
not exist in the generated code. Revisit only if a compiler change moves the
table load into a loop.

## Dense Q8 after cache recency

The reference is `5a6831a`. The previous 574–581 ms saving compares
two older kernel sets. The measurements below isolate the remaining
cost of dense Q8 and the incremental benefit of changing this path.

The [layer sequence](kernels/include/nemo.cuh), [layout](kernels/include/nemo_layout.inc)
and [forward pass](kernels/src/nemo.cu) give the following counts per
target invocation, independent of the number of input rows. A bundle uses
one activation pack and one projection launch. The draft column is per
additional proposal pass on stage 1. Target passes already populate draft
keys and values. The vocabulary projection, embedding lookup, BF16 gates,
index projections and MXFP4 experts are outside these counts.

| Outputs per matrix | Input columns | Stage 0 | Stage 1 | Draft |
| --- | ---: | ---: | ---: | ---: |
| 3072 + 9216 + 4608 + 1536 | 3072 | 17 | 15 | 0 |
| 3072 | 1536 | 17 | 15 | 0 |
| 4096 + 256 + 256 | 3072 | 4 | 4 | 1 |
| 3072 (attention and shared expert) | 4096 | 19 | 17 | 2 |
| 12288 | 3072 | 2 | 2 | 0 |
| 3072 | 12288 | 2 | 2 | 0 |
| 768 | 3072 | 15 | 13 | 1 |
| 3072 | 768 | 15 | 13 | 1 |
| 4096 | 3072 | 15 | 13 | 1 |
| 3072 | 6144 | 0 | 1 | 1 |
| 256 + 256 | 3072 | 0 | 1 | 0 |
| **Total** | | **106** | **96** | **7** |

Counting each weight once with its FP16 scale per 32 bytes gives
1,772.25 and 1,608.09 MiB per target pass and 76.50 MiB per draft.
At 128 rows, 75.4% and 74.2% of target dot work has 3,072 columns.
Actual HBM traffic depends on tile reloads and cache reuse. In the
[trace summary](scripts/nano_q8_trace.py), weight GB/s counts one logical
read per matrix. Dot TOP/s counts two operations per live element and
excludes scaling, reduction and padded rows. Both divide by projection
time alone. The stage share includes packing. Never sum overlapping
stage intervals to infer wall time.

**Compiler screen.** Clang 17, gfx906 Wave64, release flags without fast
math. The initial benchmark object failed the zero-spill gate on 51
specializations. In particular, unrolling by two at 6,144 columns,
eight tokens, 32 lanes, two outputs and 128 threads cost 1,216 bytes.
The new three-block traversal also spilled without explicit launch
bounds. The revised version specifies 128 threads and limits the tiles to
six tokens for two outputs or four tokens for four outputs. The
sweep skips the second unroll on long tiles and at 6,144 columns. A remaining 84-byte spill at 1,536 columns
disappeared with 32 instead of 16 lanes for eight tokens. All 295 kernels
in the revised Q8 test object audited at zero bytes. No spilling variant
was timed.

| Kernel | VGPRs | Register-only waves/SIMD estimate |
| --- | ---: | ---: |
| Reference pack / four-value pack | 9 / 13 | 10 / 10 |
| Single-row matvec | 47 | 5 |
| Reference 3,072-column prefill, single / bundled | 121 / 127 | 2 / 2 |
| Three-block prefill, single / bundled | 222 / 225 | 1 / 1 |
| Reference 12-token tile at 4,096 or 12,288 columns | 59 | 4 |

The [three-block kernel](kernels/tests/nemo_q8_trials.cuh) keeps 32
lanes active across 96 blocks. For each lane it processes offsets 0 and
64 with the original FMA sequence, then adds offset 32 with separate
rounding before the subwave reduction. The higher register count limits occupancy. The four-value activation pack uses eight lanes
per scale, the same FP32 division and round-to-nearest-even, and separate
tests for zero groups and half-way values. No weight format changes.

### Stage attribution and dispatch choice

A separate instrumented reference used direct launches on both 180 W
cards. The 2,341-token cold prefill ran 18 steps of 128 rows, one of
32 and one of five on each stage. The following times include device
event overhead. The extra markers and synchronization change the
execution schedule. These shares describe the instrumented forward
passes only.

| Stage | Calls | Pack ms | Projection ms | Forward ms | Q8 share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,120 | 30.95 | 1,214.03 | 2,691.05 | 46.26% |
| 1 | 1,920 | 28.57 | 1,107.64 | 2,460.33 | 46.18% |

Across the five fixed-depth cases below, Q8 including packing accounted
for 57.7 / 47.9% of stage 0 / 1 at one target row, 53.2 / 44.0% at two,
45.6 / 38.7% at three and 46.2 / 38.2% at four. Proposal passes on stage
1 spent 12.3% in this path. For the largest bundle, one row reached
706 GB/s logical weight throughput on both devices. At 128 rows the
same projection reached 7.43 TOP/s on each, with 30.8 GB/s of unique
weights. A streaming matvec already reads weights once. The wider
workloads can reuse weights across token tiles. No HBM performance
counters were collected.

The [selected dispatch](kernels/include/nemo_projection.cuh) keeps
the one-row path and changes three independent operations.

- **Prefill.** Group consecutive output workgroups in grid x. Reuse
  their weight range across token tiles in y before advancing in z.
  Compute the original output block as `x + z * gridDim.x`. At 16 or
  more rows use 32 workgroups per stripe, 64 for 1,536 columns and 16
  for 12,288. Keep the original grid at 768 columns or if the stripe
  does not divide the block count. Neither the matrix layout nor the
  dot product changes. The 3,072-column path retains 121–127 VGPRs.
- **Pack.** At 131,072 or more input values use four FP32 values per
  lane. Smaller packs retain the scalar path. The launch control
  measured 1.69 / 1.78 µs. For one 3,072-value row the vector variant
  was about 4% slower in the initial sweep.
- **Verification.** At 4,096 columns use 64 lanes, 256 threads and
  unroll two for two through four rows. With three rows VGPR use fell
  from 186 to 97, raising the register limit from one to two waves
  per SIMD. Use this same tile at 12,288 columns for two rows. Unroll
  twice for two rows on single 3,072-column matrices. At 768 columns
  and four rows use two outputs per group of 16 lanes.

**Rejected alternatives.** At 128 rows the 96-block traversal cost
51–66% more than the reference for the largest bundle. A second
sweep tried 64, 128 and 256 threads, 16 or 32 lanes, 6–16 tokens and
1–4 outputs. Increasing the eight-token, two-output, 32-lane tile to
12 or 16 tokens cost 33% or 41% on the same bundle. Keeping the tile
and varying the grid was more effective. In two extra sweeps, vary
the stripe span through powers of two from 1 to 512, halving until
divisible. Keep scalar packing, six alternating rounds of eight
repetitions and the original tile. At 128 rows spans 32 and 64 both
saved about 11% for the largest bundle. A span of 256 lost that gain.
The wider tile and span sweeps used temporary benchmark builds.

**Selected microbenchmarks.** Six rounds alternating order, medians in
µs, stock / selected, including packing for all matrix rows. Use
`--selected` for eight repetitions per interval at 32 or more rows and
30 below. Each device matched all 12 shapes at 16 row counts, including
incomplete tiles, with finite bitwise-identical outputs. The pack test
also compared bytes and scales for 66 shapes on each GPU.

| Operation | Rows | GPU 0 | GPU 1 |
| --- | ---: | ---: | ---: |
| Pack only, 3,072 columns | 128 | 7.33 / 5.42 | 7.33 / 5.41 |
| GDP bundle | 128 | 2,199 / 1,963 | 2,170 / 1,935 |
| GDP output | 128 | 266 / 246 | 257 / 240 |
| QKV | 128 | 537 / 497 | 520 / 486 |
| 4,096 columns | 128 | 526 / 481 | 520 / 472 |
| Dense up | 128 | 1,693 / 1,511 | 1,666 / 1,487 |
| Dense down | 128 | 1,357 / 1,267 | 1,335 / 1,252 |
| Shared up | 128 | 539 / 492 | 543 / 496 |
| Draft input | 128 | 729 / 643 | 737 / 662 |
| Dense up | 2 | 77.09 / 59.88 | 76.82 / 59.51 |
| 4,096 columns | 3 | 33.24 / 29.01 | 32.97 / 29.18 |
| 768 columns | 4 | 12.82 / 11.02 | 12.84 / 11.05 |

At 128 rows the GDP bundle won 11 of 12 pairs. GPU 0 ranged from
1,883–2,217 to 1,906–1,987 µs, GPU 1 from 1,894–2,193 to
1,876–1,964 µs. The small KV bundle showed no consistent gain.
The unchanged 768-column prefill varied by less than 1% in median.

**Protocol.** Follow the [Q8 build and trial instructions](README.md#dense-q8-trials).
Run the synthetic sweep separately on both exclusive MI50s at 180 W each.
Use six alternating rounds, two warmups per arm, 6 repetitions at 32 or
more rows and 20 below, 40 for packing and 200 for the single-store launch
control. The latter measures amortized dispatch plus minimal device work.
Compare paired spreads and both devices before trying a shape-specific
dispatch in a separate full build.

For full-model timing use the unchanged reference and the selected build
without tracing, in alternating order with at least two rounds. Use the
eight-slot profile above, direct launches, GPU timings, parallel vision,
64 GiB private L3, recency tracking and shadow budgets. Start each case
cold. Use 2,341 prompt tokens and 72 output tokens, greedy with two
drafts, then 37 and 72 at depths 1, 2, 3 and 0. Repeat the two-turn
[tool workload](#two-turn-tool-workload) with a warm second turn and
adaptive MTP. For two slots submit a short question during a cold long
prefill. At three through eight add one through six concurrent seeded
and greedy streams, then replay the long prompt warm. Compare identical
outputs, cache state, acceptance, TTFT, rates, stream gaps, transfer
volume, peak memory and energy.

### Full-model Q8 measurements

Four pairs of builds without Q8 tracing ran in reference/candidate order
on even rounds starting at zero, reversed on odd rounds. Each build
ran the cold cases in the same order. Only the dense Q8 path changed.
The reference executable reproduced the original release byte for
byte. Measurements include local HTTP and the same GPU stage counters
in both builds. Tables show medians with observed minima and maxima.

| 2,341 input, 72 output, two drafts | Reference | Selected |
| --- | ---: | ---: |
| Time to first content (ms) | 3,221 [3,217–3,230] | 3,076 [3,076–3,077] |
| Prefill (tokens/s, busy time) | 729 [727–730] | 762.82 [762.54–763.34] |
| Decode (ms) | 562 [562–569] | 560 [559–562] |
| Decode (tokens/s) | 126.24 [124.72–126.36] | 126.73 [126.33–126.97] |
| Mean interval (ms/token) | 7.92 | 7.89 |
| Total (ms) | 3,786 [3,782–3,792] | 3,637 [3,636–3,639] |
| Estimated board energy (J) | 1,075 [1,068–1,119] | 1,066 [1,057–1,093] |

All four pairs improved first-content latency by 140–153 ms, or 4.5%
at the medians. Total time fell 3.9%. Each accepted 47 of 47 drafts.
Each run transferred 15,240,448 KV bytes and 94,961,664 state bytes
to the host. Integrated board power sampled at 50 ms intervals
corresponds to 14.94 / 14.81 kJ per 1,000 output tokens including
prefill. The energy ranges overlap.

| 37 input, 72 output | Decode ms, reference | Decode ms, selected | Tokens/s, ref / selected | Accepted per run |
| --- | ---: | ---: | ---: | ---: |
| No drafts | 866.75 [865.85–907.99] | 866.97 [865.35–869.24] | 81.91 / 81.89 | 0/0 |
| One draft | 636.96 [635.52–638.40] | 624.42 [619.50–626.83] | 111.47 / 113.71 | 35/36 |
| Two drafts | 549.24 [547.96–551.03] | 546.11 [544.98–548.67] | 129.27 / 130.01 | 46/48 |
| Three drafts | 510.66 [507.38–515.67] | 508.84 [507.99–512.28] | 139.04 / 139.53 | 52/55 |

The one-draft result separated cleanly. The other short decode
ranges overlap, including target-only decode. Keep adaptive MTP
and its existing load thresholds. No change to sampling or weights
is required for these results.

**Long tool dialog.** Two runs per binary in reference, selected,
selected, reference order. Temperature 1, top-p 0.95, top-k 20,
thinking high, up to 1,024 completion tokens per turn and adaptive
MTP. Each first turn used 17,657 input tokens and generated 84.
The next reused 17,656 of 19,018 and generated 290. Each dialog
wrote two private L3 entries without evictions and transferred
123,159,296 KV and 664,731,648 state bytes to the host.

| Measure | Reference, both runs | Selected, both runs |
| --- | ---: | ---: |
| First turn TTFT (s) | 24.788 / 24.787 | 23.740 / 23.721 |
| New tokens per second to first output | 712 / 712 | 744 / 744 |
| Second turn TTFT (s) | 2.183 / 2.191 | 2.094 / 2.104 |
| Decode across turns (tokens/s) | 89.10 / 89.09 | 89.95 / 89.25 |
| Mean interval (ms/token) | 11.22 / 11.22 | 11.12 / 11.20 |
| Longest stream event gap (ms) | 450 / 448 | 448 / 449 |
| Accepted / proposed | 161 of 239 / 158 of 231 | 162 of 236 / 161 of 239 |
| Board energy (kJ) | 9.47 / 9.38 | 9.05 / 9.06 |

First-turn latency fell by 1.05–1.07 s. The longer run also showed
lower measured energy in both pairs, 24.21 versus 25.07–25.31 kJ
per 1,000 output tokens. Two pairs and adaptive proposal counts
limit generalization. Stream event gaps can cover several tokens.

**Mixed traffic.** Two runs per binary in the same order. We sent the
short question 80 ms into the long request. Columns show the mean
of the two observed times in ms, reference / selected. Gap means
the longest stream gap during overlap on each run. A running stream
generates 80 tokens. At two slots there is no preceding decoder,
so the long request starts with the larger idle prefill budget.

| Requests | Short TTFT | Gap | Wall time from long submission through last stream |
| ---: | ---: | ---: | ---: |
| 2 | 3,300 / 3,146 | – | – |
| 3 | 301 / 291 | 247 / 240 | 5,177 / 5,027 |
| 4 | 339 / 325 | 262 / 253 | 5,617 / 5,428 |
| 5 | 375 / 368 | 278 / 269 | 6,125 / 5,974 |
| 6 | 284 / 271 | 255 / 248 | 5,921 / 5,777 |
| 7 | 306 / 293 | 264 / 256 | 6,456 / 6,300 |
| 8 | 309 / 299 | 266 / 257 | 6,585 / 6,442 |

The short question improved in all 14 pairs. At eight requests
it took 307.52–310.13 versus 298.89–299.67 ms. The two-request
case still waited more than three seconds. From four preceding
decoders onward no drafts ran. Energy at eight requests averaged
3.94 / 3.94 kJ per 1,000 output tokens including warm replay.
Stream contents, stop reasons and lengths matched for each case.
Memory samples left at least 2,156 / 1,954 MiB free during text
comparisons. No cache eviction or async I/O failure was observed.

**Concurrent vision.** Run the [image helper](scripts/compare_nano_hardware.py)
once per build at 1,280 × 720, with a solo reference image for offsets
and three short questions. The image finished in 19.43 / 19.35 s.
Two questions finished before encoding ended and all three before
the image response in both builds. Text TTFTs were 1.86, 1.44 and
1.71 s versus 1.80, 1.43 and 1.70 s. Results including image top-five
logprobs matched. The first card retained at least 748 MiB free.
One pair establishes functional parity only.

**Quality and fallback.** The reference passed all 13 GPU tests. After
the dispatch change the Nano kernel suite passed independently on both
cards through 1,048,576 positions. Both builds passed Clippy with and
without HIP, 240 workspace tests, seven trial-server tests and 29
Python tests. All 869 library kernels and 416 kernels across the two
benchmark objects passed the zero-spill audit for the selected build.

All five live paths matched a reference without speculative decoding,
with zero maximum logprob difference. The cache probe reused 2,136 of
2,140 tokens after a private NVMe reopen, radix lookup, L2 spill and
parked restore with identical top-five logprobs. The eight-way mixed
sampling probe, both decision routes, constrained JSON, temperature
probe and elastic vision checks passed. The tool comparison above
also checked ordered function names, arguments, reasoning, output,
termination, prompt lengths and reused tokens. All input was synthetic.

Use the selected dispatch by default. Keep the 96-block traversal
benchmark-only. The previous dispatch remains available as
`dense<N, cols, false>` for isolated comparisons. To revert the
full build, use `5a6831a` with the same pack and cache configuration.
Recheck on different hardware or compilers before transferring the
grid choice. The distribution of tile shapes, clock variation and
adaptive draft acceptance limit extrapolation to other workloads.

## Projection and attention kernels

Grouping up to four assignments per expert at 64 or more rows reduced
cold time from 3,978 to 3,881 ms for 2,329 tokens and from 4,094 to
3,994 ms for 2,364 tokens at `4bb64ca`. Each input ran twice per setting.
Both comparisons retained the order of the per-rank sum.

The [kernel benchmark](kernels/tests/bench_nemo_prefill.cu) at `d7cd558`
used two warmups and four alternating rounds of ten repetitions. Each
candidate had to produce finite, bit-identical output. The table shows
GPU 0 means in **microseconds** for the measured component. LDS is
on-chip memory shared by threads in a workgroup.

| Operation | Reference (µs) | Alternatives (µs) |
| --- | ---: | --- |
| Q8, 9,216 × 3,072, 32 rows | 362 at 8 tokens/tile | 520 at 4, 382 at 12 |
| Same matrix, 128 rows | 1,398 at 8 | 2,137 at 4, 1,397 at 12 |
| MXFP4 up, 128 rows, 512 experts | 1,765 at 128 threads | 1,894 at 64, 1,792 at 256 |
| MXFP4 down, same workload | 2,153 at 256 threads | 3,357 at 64, 2,777 at 128, **1,949 at 512**, 2,224 at 1,024 |
| Attention, 32 rows, end 128 | 103 | 126 fused, 99 shared query |
| Attention, end 2,048 | 838 | 877 / 1,045 at 4 / 2 heads, 1,379 fused, 1,154 shared query |
| Attention, end 8,192 | 836 | 874 at 8 heads per logits wave, 1,391 fused, 1,183 shared query |
| Sparse indexing, end 8,192 | 308 at 4 queries | 304 at 2 |

- **Down projection.** At 128 input rows and 512 active experts, moving
  from 256 to 512 threads saved 9.5% on GPU 0 and 9.3% on GPU 1. With
  only 64 active experts the savings across tested row counts were 2.4–3.8%.
  The complete builds (`cd62d40` vs `d7cd558`) averaged 3,873 vs 3,855 ms
  and 3,976 vs 3,969 ms on the two cold inputs above. One of four
  comparisons was 3 ms slower. Avoid projecting kernel gains onto a request.
- **Attention.** Sharing queries in 16 KiB LDS helped only the short window.
  Fusing softmax and value reduction with 8 KiB LDS lost at every length.
  A 16-head reduction spilled 92 bytes and failed the pre-timing gate.
  Keep these experiments out of the serving path.
- **Revision matters.** `e13e801` changed projection, recurrent and sparse
  kernels together. Its [quad down projection](kernels/include/nemo_projection.cuh)
  uses **128 threads, 16 lanes per row** for eight rows per block. The
  128-thread timing above used 64 lanes per row. The original matrix
  and attention results apply to the earlier kernels. See the
  [isolated comparisons](#individual-kernels) for the later revision.

## Stage transfers and launches

The [hardware trials](scripts/compare_nano_hardware.py) at `cd62d40`
used `4bb64ca` for output parity. HIP reported no peer access in either
direction on the tested pair. The text path transferred activations
through pinned host memory. Other interconnects need a fresh probe.

| Workload | Both off (ms) | GPU timings only | Extra copy streams only | Both on |
| --- | ---: | ---: | ---: | ---: |
| 2,330 input tokens | 3,856 | 3,841 | 3,839 | 3,837 |
| 1 stream, 72 output tokens | 1,035 | 1,030 | 1,030 | 1,027 |
| 3 streams, 144 total | 1,567 | 1,567 | 1,554 | 1,560 |
| 8 streams, 192 total | 1,673 | 1,668 | 1,681 | 1,713 |

Two runs per variant showed no consistent gain from `nemo_async_link`.
For the long input, device intervals for the two transfer directions
fell from 8.91/9.02 to 8.24/8.79 ms. The host wait included earlier GPU
work. At eight streams energy rose from 1,767 to 1,875 J per 1,000 output
tokens with the extra streams alone. Use `nemo_timings` for diagnosis,
check pending and skipped events and avoid adding overlapping intervals.

**Weight uploads** follow a separate path. `893f4de` introduced bounded
pinned staging of read-only weights. `df23fe9` overlapped the next host
copy with the current upload using two 1 MiB buffers per stage and a
completion fence. See the [buffer lifetime](ARCHITECTURE.md#native-nano-backend).
The [paired upload trial](#weight-upload) measures warm starts and board energy.

**Cooperative launch.** The [proposal reduction test](kernels/tests/bench_nemo_cooperative.cu)
compared two ordinary launches with one grid-synchronized kernel for
one to three rows. Ten warmups preceded 100 repetitions per measurement,
in direct, cooperative, cooperative, direct order. GPU 1 averaged
7.7–12.9 µs for direct launches and 37.8–57.2 µs for cooperative launch.
GPU 0 agreed on the ordering. IDs and metadata matched, including ties
and invalid logits. Retain the two ordinary launches.

### Queued metadata uploads

`pipeline.nemo_async_meta` copies the row and page table of each batch into
one of two pinned buffers and queues the upload on the stage stream. The
default path copies synchronously and thereby drains the stage first. The
stream keeps every table in place until the kernels reading it have finished.
The host waits only when both buffers are still queued.

The synchronous upload also protected the stage 1 handoff buffer. With the
option enabled, the [buffered link](crates/vegart-hip/src/nemo/link.rs)
therefore makes its upload stream wait for the previous stage 1 pass.

**Status: not recommended, off by default.** Revision `179cd3f` passed two HIP
tests in [device.rs](crates/vegart-hip/src/nemo/device.rs) that queue slow
readers and check that neither a table nor a handoff is replaced early. Output
was identical in 24 trials. Four runs per arm at 160 W per board showed no gain:

| Workload | Synchronous | Queued | Boards | CPU |
| --- | --- | --- | --- | --- |
| 2,332-token prompt, cold | 3,133 ms | 3,127 ms | +0.8% | 1.31 to 3.36 s |
| One stream | 82.6 tok/s | 82.1 tok/s | +1.3% | +1.9% |
| Eight streams | 191.4 tok/s | 190.9 tok/s | -0.3% | +0.3% |

Time and energy differences are within the spread between runs. The extra CPU time during
prefill is not. A likely cause is that the host now waits on events where the
synchronous copy used to block, but this was not traced.

```bash
python3 scripts/compare_nano_costs.py --config "$NANO_CONFIG" \
  --binary target/release/examples/prefill_trials \
  --probe kernels/build/bench_nemo_hardware \
  --suite meta --cases warm blend-long-1 blend-long-8 --rounds 4
```

### Activations in local memory

The regular tiles read the packed activations from global memory again for
every block of output rows. The local variants copy the activations of one
token tile, or of the eight ranks sharing an expert, into LDS once per
workgroup. The workgroup then walks several output rows and only streams
weights. Block scaling, accumulator count and reduction order are those of the
[regular kernels](kernels/include/nemo_projection.cuh).

**Compiler results (Clang 17, gfx906, wave64).** The first version kept all
LDS operands live and spilled in every shape. Three changes fixed that: a real
loop over 64-block steps, an opaque LDS index per token and a scheduling
barrier after a few tokens. The selected shapes use 0 B scratch and 80 to 100
VGPRs. Tiles of 12 or 16 tokens at 3,072 columns, 16 lanes at 1,536 columns and
16 lanes for the down projection still spilled and were dropped.

**Kernel time.** The [local tile benchmark](kernels/tests/bench_nemo_lds.cu)
compared every shape with the regular kernel bit for bit on both boards, then
ran four alternating rounds of ten launches (four for the experts). Boards at
160 W, high clocks. Change of the selected shape against the regular kernel on
GPU 0. GPU 1 agreed within six points:

| Projection | 128 rows | 64 rows | 32 rows | 16 rows |
| --- | --- | --- | --- | --- |
| Q8, GDP bundle, 18,432 outputs | -17% | -15% | -9% | -4% |
| Q8, FFN up, 12,288 outputs | -22% | -22% | -15% | +3% |
| Q8, query bundle, 4,608 outputs | -6% | -6% | -6% | +28% |
| Q8, shared up, 4,096 outputs | -20% | -11% | 0% | +39% |
| Q8, reduction, 768 outputs | +2% | +36% | +107% | +210% |
| Q8, key and value, 512 outputs | +35% | +82% | +156% | +274% |
| MXFP4 up, 512 experts | -8% | +9% | | |
| MXFP4 down, 512 experts | -10% | -2% | | |

The copy only pays off when many output rows reuse it. At 128 rows the
best shape gained at most 4% at 4,096 columns and was 29% slower at 1,536
columns. An eight-token Q8 tile gained as much on the single FFN
matrix but lost 19% on the GDP bundle.

**Selection.** `pipeline.nemo_local_tiles` covers only 3,072-column Q8
projections, from 17 rows with at least 8,192 outputs and from 64 rows with at
least 4,096 outputs, and routed experts from 96 rows with groups of eight. The
expert tiles need `nemo_prefill_quads`.

**Complete requests.** Revision `a1497c0`, two boards at 160 W each, every
trial with the digest of the [160 W baseline](#nano-baseline-at-160-w-per-board).
Medians of four runs per arm in alternating order, two for the tool dialogue,
the image and the three streams:

| Workload | Regular (ms) | Local (ms) | Time | Both boards | CPU |
| --- | --- | --- | --- | --- | --- |
| 2,332-token prompt, cold | 3,119 | 2,696 | -13.5% | -12.9% | -12% |
| Short request during that prefill | 323 | 221 | -31.8% | -13.0% | -13% |
| Tool dialogue, 17.7k tokens, first token | 24,116 | 20,979 | -13.0% | -14.1% | |
| Tool dialogue, second turn, first token | 2,145 | 1,941 | -9.5% | | |
| Label decision, cold | 3,211 | 2,784 | -13.3% | -15.3% | -13% |
| Label decision, cached prefix | 58.6 | 58.7 | +0.1% | | |
| 1,280 x 720 image, full answer | 6,669 | 6,371 | -4.5% | -4.3% | -5% |
| Short request beside streams and a prefill | 379 | 366 | -3.4% | -2.4% | -2% |
| Three streams, whole run | 8,011 | 7,939 | -0.9% | -1.6% | -1% |

Board energy and CPU time cover the whole trial, except for the tool dialogue,
where board energy covers the first prefill. The streams differ by no more
than the spread between runs. Every trial kept the full pool of 16,384 blocks.

An earlier revision (`179cd3f`) used the local tiles for every Q8 shape from 16
rows. It saved 12.1% on the cold prompt but slowed the cached decision by 8.4%
(60.4 to 65.5 ms), as the small matrices in the table above suggest.

**Status: opt-in, off by default.** Suggested for this hardware. Reproduce with:

```bash
python3 scripts/compare_nano_costs.py --config "$NANO_CONFIG" \
  --binary target/release/examples/prefill_trials \
  --probe kernels/build/bench_nemo_hardware \
  --suite prefill --cases warm arrival mixed decision --rounds 4
```

### Decode tiles

`pipeline.nemo_decode_tiles` changes two decode kernel choices without
changing any output bit. One-row Q8 projections with 3,072 columns launch one
wave per CTA instead of four. The vocabulary head uses four rows per lane
group from four tokens and eight-token passes from five, so five to eight
tokens read the 855 MB head once instead of twice. When the last eight-token
pass would hold at most four tokens, four-token passes are used instead.
[`bench_nemo_decode`](kernels/tests/bench_nemo_decode.cu) compares both
choices bit for bit before timing. Medians at 160 W, both boards agreeing
within 1 %:

| Projection | Default (µs) | Decode tiles |
| --- | ---: | ---: |
| Head, 1–3 tokens | 1,655–2,323 | −1.2 to +0.3 % |
| Head, 4 tokens | 2,872–2,941 | −5.6 % |
| Head, 5–8 tokens | 5,564–5,874 | −12.4 to −13.7 % |
| Head, 9–12 tokens | 8,445–8,820 | −5.1 to −6.5 % |
| Head, 13–16 tokens | 11,316–11,744 | −13.3 to −14.5 % |
| 768 × 3,072 Q8 row | 8.0 | −5.8 to −7.3 % |
| 4,096 and 12,288 × 3,072 Q8 rows | 21.8–54.8 | −0.4 to −1.1 % |

The one-row matvec already streams 64–75 % of the HBM peak. Two or four rows
per wave were 1–46 % slower. Eight-token head tiles with two rows per lane
group were 17–39 % slower, since every lane reloads the inputs of all tokens.

In target-only decode with a fixed number of rows, stage 1 fell from 16.15 to
15.78 ms at five rows and from 19.02 to 18.59 ms at eight. Sweeps took 1.2 and
1.6 % less time and 0.6 and 2 % less energy. One and four rows, decisions,
mixed load and three blended streams stayed within their spread. The step
from four to five rows still adds 4.5 ms to stage 1, so the head explains
only a tenth of it. All digests matched.

### Fused norm and pack

`pipeline.nemo_fused_pack` lets the mixing RMS norm before each mixer and
dense FFN also write the unpaired Q8 activations of its output for up to
16 rows. The next dense projection then skips its own pack kernel. Group
maxima are exact and the divisor and rounding match `quantize`, so outputs
are bit-identical. At `1eedfb8` with decode tiles enabled in both arms, stage
times at one, four and eight rows moved by at most 0.05 ms. Decisions, mixed
load, three blended streams and the HD image stayed within −1 to +1 % energy.
**Off by default**: removing one short launch per layer is not measurable.

### Target-only halves

`speculative.nemo_target_only_pipeline` splits target-only decode batches
into two halves that overlap across the stages within one step, as MTP
batches already do. In the six-stream transition it raised batch throughput
from 178 to 189 tokens per second and cut the group time from 8.28 to 7.79 s.
The two boards then drew 1,995 instead of 1,811 J. The mixed case was
unchanged. Overlap across consecutive steps would need each half to carry
its own position through sampling, grammar and cache bookkeeping and was not
built. **Off by default**, since the faster group costs 10 % more energy.

### Cross-step decode groups

`speculative.nemo_cross_step_pipeline` lets the Nano backend run the
`BatchPiped` cross-step overlap for two or three decoders. Stage 0 of one
group runs while the other group verifies, rolls back and drafts on Stage 1.
Stage 0 rollback copies are queued on the stage stream behind the running
group. Interleaved prefill, `SoloPw2` and the target-only cutoff keep their
paths. At `8e28d51`, every output matched the reference digests and the other
arm, two rounds each in alternating order:

| Case | Reference | Cross-step | Time | Board energy | J per token | CPU | Draft passes |
|---|---:|---:|---:|---:|---:|---:|---:|
| warm (one stream) | 3,280 ms | 3,281 ms | 0.0 % | −1.9 % | 197.1 → 193.3 | −0.9 % | 0 / 0 |
| decision (one stream) | 3,366 ms | 3,367 ms | 0.0 % | −1.5 % | 401.1 → 395.0 | −0.4 % | 0 / 0 |
| count-2 | 1,215 ms | 1,119 ms | −7.9 % | +11.9 % | 1.33 → 1.49 | −13.4 % | 72 / 144 |
| count-long-2 | 4,287 ms | 3,788 ms | −11.6 % | +7.8 % | 1.24 → 1.34 | −16.2 % | 288 / 578 |
| count-3 | 1,614 ms | 1,430 ms | −11.4 % | −0.5 % | 1.26 → 1.26 | −17.6 % | 70 / 144 |
| count-long-3 | 5,575 ms | 4,828 ms | −13.4 % | −2.4 % | 1.15 → 1.13 | −20.6 % | 288 / 580 |
| dense-2 (logprobs) | 2,315 ms | 2,158 ms | −6.8 % | +38.5 % | 2.11 → 2.92 | −6.0 % | 78 / 129 |
| replace-2 | 6,034 ms | 5,744 ms | −4.8 % | +14.9 % | 2.01 → 2.31 | −4.6 % | 168 / 339 |
| stagger-3 | 2,447 ms | 2,393 ms | −2.2 % | +18.7 % | 1.86 → 2.21 | −4.5 % | 60 / 163 |
| blend-long-3 | 7,936 ms | 8,041 ms | +1.3 % | +28.4 % | 1.51 → 1.93 | −4.8 % | 132 / 766 |
| mixed | 6,714 ms | 6,758 ms | +0.7 % | +7.1 % | 5.35 → 5.72 | +1.5 % | 86 / 186 |

Each half group streams all weights and drafts on its own, so draft passes
double. Blended streams also lose the stable group time policy, which cannot
time overlapped groups; their adaptive depth drafts six times as often for
no gain. Only three counting streams finished faster at equal energy.
**Off by default**: like the target-only halves it trades energy for time,
and most production tokens come from a single stream.

### Wide prefill sweeps

**Rejected.** `179cd3f` could run a lone prompt in sweeps of 256 rows and
returned to 128 near the end. Output stayed identical. Stage time fell, but
each stage waits for one whole sweep of the other at the start and end of a
prefill slice, so doubling the sweep doubles that gap. Without local tiles the
2,332-token prompt took 4.5% longer. With the tiles of that revision it took 2,869 instead of
2,751 ms, the short request during a prefill 315 instead of 236 ms and the
first token of the tool dialogue 22.5 instead of 21.4 s. Board energy of the
tool dialogue fell by another 2.5%, while CPU time rose by 25%. The larger
stage buffers would also cost about 71 MiB per board. The option and the
buffers were removed. Longer prefill slices were not tested.

## Native Nano vision kernels

Reference `0e9f6ed`, two gfx906 MI50s with a 180 W limit each,
Wave64, Clang 17 release build without fast math. The candidate only
changes the tiled [image encoder](kernels/src/nemo_vision.cu).
Model weights, patch grid, resize policy, attention mask, frame
selection and text scheduling are identical. These tests use fixed
high clocks, a dedicated host, a warm file cache, synthetic images
and a private loopback server. See [commands](README.md#nano-vision-trials).

### Visual attention and projections

The original online softmax visited every key with a wave of 64
lanes per query and head. At 4,784 patches each of 30 blocks spent
about 498 ms on attention alone. Keeping two or four queries in
one wave saved roughly half. Assigning consecutive workgroups to
the same head without changing memory layout could instead take
5,881 ms with one query. A head-major copy reduced this to 298 ms.
A single exponential with magnitude of the score difference looked
algebraically equivalent, but the four-patch check caught a rounding
difference. It was rejected before timing. Retain both exponentials,
the order of keys and the exact reduction tree.

The [selected kernels](kernels/include/nemo_vision_tiles.cuh) use
eight lanes per query. Each lane handles eight pairs of components
and folds the outer XOR reductions with explicit FP32 rounding.
The final three steps use subwave swizzles. Consecutive queries reuse
keys and values. The large tile uses 199 VGPRs and the smaller one
125, at most one or two waves per SIMD by register count. Measured
throughput improved despite lower occupancy. A four-lane experiment
won at 432 patches but was slower at 1,196 and 12,100. Reordering
keys and values uses existing FFN workspace. No additional KV
capacity, inter-device copies or persistent buffers are required.

Median HIP event times in ms for one attention pass on GPU 0,
including the layout conversion. GPU 1 is an isolated cross-check.
The serving encoder runs on GPU 0. Four alternating rounds after two
warmups per arm, six repeats below 513 patches, three through 2,000,
one above. The maximum uses two rounds on GPU 0. All measured arms
matched finite outputs bit for bit.

| Patches | GPU 0 reference / selected | GPU 1 reference / selected |
| ---: | ---: | ---: |
| 4 | 0.005 / unchanged | 0.005 / unchanged |
| 64 | 0.066 / 0.065 | 0.067 / 0.065 |
| 432 | 2.59 / 0.76 | 2.56 / 0.75 |
| 1,196 | 25.05 / 5.13 | 25.09 / 5.08 |
| 2,048 | 83.23 / 13.51 | 83.04 / 13.26 |
| 4,784 | 498.41 / 73.82 | 498.57 / 72.51 |
| 12,100 | 3,306.60 / 460.27 | – |

The BF16 matrix sweep compares a 64 × 64 scalar tile with
vector loads and 128 × 64, 64 × 128 and 128 × 128 alternatives.
It retains FP32 accumulation in the original order. At 4,784 rows
on GPU 0, the 2,048-column square projection fell from 6.79 to
5.78 ms, the expansion from 19.42 to 15.94 and the contraction
from 20.00 to 16.75 including residual initialization. The patch
projection fell from 1.78 to 1.33 ms. The widest square tile used
more LDS and did not win. Four alternating rounds with four repeats
up to 2,000 rows and two above. Patch tails include 588 columns.
All 875 library kernels and 73 benchmark kernels audited at zero
scratch bytes.

### Vision comparison in the full model

Two pairs in reference, candidate, candidate, reference order.
Eight slots, 1,048,576 positions, 64 GiB private L3, parallel tiled
vision, no CU mask, timings on, adaptive MTP, bounded short admission,
yielding enabled and buffered transfers from 64 rows. Each new
profile starts with an unloaded encoder and empty caches. Greedy,
thinking off, up to eight output tokens. Use the same synthetic JPEG
with contrasting details for each arm. Measure through the complete
response, then repeat warm outside the energy interval. Power samples
integrate both boards at about 50 ms intervals. CPU and the rest of
the host are excluded.

| Image | Response s, reference / candidate | Encoder s | Board J |
| --- | ---: | ---: | ---: |
| 320 × 240 | 1.029 / 1.008 | 0.664 / 0.640 | 180 / 176 |
| 640 × 360 | 2.410 / 1.774 | 1.758 / 1.120 | 496 / 357 |
| 1,280 × 720 | 19.381 / 6.345 | 17.668 / 4.633 | 4,065 / 1,420 |
| 1,540 × 1,540 | 103.264 / 23.811 | 98.984 / 19.518 | 21,393 / 5,205 |

The last row is one pair at 3,025 merged image tokens. The other
rows are means of two runs. At 1,280 × 720 the two reference times
were 19.375 and 19.387 s, the candidate 6.345 and 6.344 s. The
corresponding energies were 4.061 and 4.070 kJ versus 1.420 and
1.419 kJ. Total latency fell 67.3% and board energy 65.1%. At
320 × 240 the change was small, and one pair used more energy.
The repeated HD request reused 1,248 of 1,253 prompt tokens and took
65–68 ms on the candidate. No second encoding ran. All response
digests including top-five logprobs matched the reference.

**Concurrent text.** The same build order, independent red images, three
short arithmetic requests at fixed offsets (50, 450 and 800 ms for
640 × 360, 50, 1,350 and 2,400 ms for HD). Each run finished all three
questions before encoding ended. HD image times fell from 19.48 / 19.42
to 6.35 / 6.34 s. The slowest question per run waited 2,549 / 2,469
versus 405 / 406 ms. The earliest reference question varied widely
(123 / 1,280 ms), so not every individual question improved. The
two boards used 4.15 / 4.08 versus 1.47 / 1.48 kJ with concurrent text.
Free device memory stayed above 748 and 1,954 MiB, respectively.
The fixed image workspace remains 1,408 MiB on the first device.

**Other paths.** Clippy passed with and without HIP, 244 workspace
tests, seven example tests, 38 Python tests and the Nano device tests passed. All five
live paths matched a non-drafting reference with zero maximum logprob
difference. Alias, structured output, decisions, eight-way sampling,
positive-temperature distribution, parked state, radix, L2, L3, vision
unload and reload passed. The two-turn synthetic tool workload
(temperature 1, top-p 0.95, top-k 20, thinking high, up to 1,024
output tokens per turn) reused 17,656 tokens in the second turn.
All four ordered output digests matched, including arguments and
reasoning. Every run transferred 123,159,296 KV bytes and 664,731,648
state bytes to the host with two L3 writes. The first turn took
23.641 / 23.666 versus 23.648 / 23.635 s to first output. Accepted
drafts were 166/241 and 166/240 versus 166/241 and 157/234. No
text-only speedup is inferred.

### Separating encoder costs

To isolate the gains, use a temporary build of
[vision_forward](kernels/src/nemo_vision.cu) with independent switches
on the new matrix dispatch and head-major attention. Keep tiled layer
uploads on in every case. Read the vision section at the end of the
native pack and verify its length against the patch, 30 encoder layers
and projector layouts. Run three layers per slice, one nonblocking
stream, the normal 1,408 MiB workspace and two pinned 128 MiB buffers.
Set input float at index `j` to
`sinf(j*0.017f)*1.75f+cosf(j*0.043f)`. Time the complete encoder
including transfers in order reference, matrix only, attention only,
both, then reverse. Compare every output float bitwise and reject
non-finite results before interpreting the times.

| Padded grid | Reference ms | Matrix only | Attention only | Both |
| --- | ---: | ---: | ---: | ---: |
| 28 × 28 | 527 | 457 | 465 | 457 |
| 336 × 252 | 599 | 567 | 548 | 526 |
| 644 × 364 | 1,686 | 1,610 | 1,117 | 1,046 |
| 1,288 × 728 | 17,805 | 17,385 | 5,096 | 4,671 |

All four cases matched at every output, including 3,674,112 floats
per HD pass. One additional pair at 1,540 × 1,540 took 99.387 /
19.546 s for the encoder. All 9,292,800 output floats were bitwise
identical, with no non-finite values and zero relative L2 error. The first tiny image includes startup variability.
Transfers of the full 3,339,485,184-byte tower through a single pinned
128 MiB buffer took 561–570 ms in four serialized trials. Some of that
work already overlaps compute in the serving path. Keeping the full
tower resident would exceed the observed memory margin. Direct
peer copies were unavailable in both directions. Splitting the
encoder across two devices was not tested. That would compete with
text and require separate latency, memory and energy checks.

Keep the new kernels in the existing tiled path. Revert to the
reference revision to keep the previous tiled implementation or
disable tiled vision for the original staged path. No image resolution,
model precision or consumer policy changed. The synthetic checks
establish numerical parity and service performance on the stated
fixtures. Field image recognition accuracy was not evaluated.

### Staged slices

Interruptible encodes run in slices of three layers. Each slice creates its
copy stream and events and starts without a staged layer. Keeping both across
slices and staging the first layer of the next slice cut HD encoding from
5,039 to 4,770 ms at `4d2e298`, compared with `a1497c0`. The second of three
concurrent text questions then waited 780–1,153 ms. Across 16 later runs at
`6433a9a` without staging it waited 380–530 ms. The gap between slices no
longer left room for text. Slices stay unstaged.

The first question is no useful measure here. Depending on whether it arrives
before or after a slice starts, it waits about 120 or 420 ms. Both values
occurred with every combination of `nemo_local_tiles`, `nemo_decode_tiles`
and `l3_io_threads`, including all off.

### Resident vision weights

**Rejected.** `75e0400` kept a pinned host copy of the 3.34 GB vision weights
while the encoder was loaded. A background thread filled it after the first
complete encode, and later encodes copied each layer to the device without
the CPU copy into staging. Outputs stayed identical. With the copy in place,
the next image three seconds later encoded in 495 instead of 545 ms at
336 px, 1,004 instead of 1,166 ms at 640 px and 4,760 instead of 4,808 ms
in HD. The whole image took 1,612 instead of 1,705 ms at 640 px and was
unchanged at the other sizes. Layer compute, not the CPU copy, bounds the
encoder. The first image after loading took 8–46 % longer, since the large
pinned allocation disturbs running GPU work, and each load cost 0.7–1.7 s
more CPU time and 3.3 GB more resident memory. In production most encoder
loads serve a single image or burst. Allocating the copy at load time under
the engine lock (`8e28d51`) delayed the first image and concurrent questions
by about 0.5 s instead. The option was removed. The comparison script keeps
the `vision-small-warm`, `vision-warm` and `vision-hd-warm` cases.

## Vision and text concurrency

The tiled Pixtral path at `4bb64ca` reduced mean response time for
synthetic JPEGs from 1,417 to 912 ms at 320 × 240 and from 3,505 to
2,298 ms at 640 × 360. A separate 1,280 × 720 comparison took 24.29 vs
19.56 s. Tiling alternates two 128 MiB pinned buffers.

At `cd62d40`, three short questions arrived during a 640 × 360 image
request. The offsets were 50 ms, 45% and 80% of the standalone reference
duration. Means of two runs per setting follow.

| Image execution | Image total (ms) | Wait for first content, questions 1 / 2 / 3 (ms) | Completed before encoding ended |
| --- | ---: | ---: | ---: |
| Serial | 2,729 | 1,700 / 749 / 904 | 0 of 3 |
| Parallel, unrestricted | 2,697 | 142 / 252 / 182 | 2 of 3 |
| Parallel, 48 of 60 CUs | 2,795 | 238 / 330 / 294 | 2 of 3 |

Prefer `nemo_parallel_vision` with `nemo_vision_cus = 0` for concurrent
text. The first question waited 92% less even though encoding itself
rose from 1,571 to 1,871 ms. The mask restricted only the image stream.
A disconnected client released the encode in about 87 ms. The next image
matched the expected output and top-five logprobs. Across 38 hardware
variants the checked outputs matched their references.

A separate four-image residency probe at `06204fa` found an average
88 ms first-content penalty for loading the encoder. The encoder occupied
1,408 MiB, leaving about 749 MiB free on the first card in the trial.
Choose the idle timeout using available memory and expected reuse.

## HIP graphs

At `4d2e298` with 160 W per board, graphs replayed 1,350–1,376 times in two
warm decodes and not at all in cached decisions. Energy changed by +0.4 and
−0.3 % and CPU time rose by 2 %.

**Keep `pipeline.nemo_decode_graphs = false` as the default.** A long input alone says little
about the number of repeated decode shapes. Graphs must save enough per
replay to recover capture and instantiation costs. The initial 80-token
greedy test at `4bb64ca` saved 0.6% on average. Its second graph run was
slower. The old path stopped at 2,048 positions, where the sparse indexer
starts. A prompt above that cutoff produced zero replays on the old build.

The [extended implementation](crates/vegart-hip/src/nemo_graph.rs) at
`e51a43d` supports single-sequence target graphs through 1,048,576 positions.
It retains the 2,048-key selection limit. The following comparisons used
one build, cold prefix caches and persistent graphs. The order was off,
on, on, off. Decode time starts at first content. Captures and replays
sum both stages. A new width can trigger a capture even on the second run.

| Input / output tokens | Direct (ms) | Graphs (ms) | Captures | Replays | Host capture time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 37 / 384 | 2,610 / 2,605 | 2,643 / 2,615 | 4 / 0 | 174 / 190 | 27.45 / 0 |
| 1,917 / 256 | 1,859 / 1,850 | 1,873 / 1,855 | 4 / 0 | 112 / 128 | 18.51 / 0 |
| 2,097 / 384 | 2,808 / 2,820 | 2,829 / 2,843 | 0 / 2 | 192 / 192 | 0 / 11.18 |

All 12 replies matched by workload. Mean decode time increased by
0.8%, 0.5% and 0.8%, respectively. The middle case crossed the sparse
threshold and primed shapes for the last case. Even the 2,829 ms run
with no capture was slower than both direct controls.

### Two-turn tool workload

The first turn had 17,657 input tokens. The second reused 17,656 of
19,018 tokens. The workload used thinking, tools, temperature 1, top-p
0.95 and top-k 20. Both turns had measurable decode intervals.

| Metric | Direct, `e13e801` | Graphs, `e51a43d` |
| --- | ---: | ---: |
| First turn to first token | 24.778 s | 24.794 s |
| First-turn input tokens/s | 713 | 712 |
| Second turn to first token | 2.182 s | 2.180 s |
| Decode tokens/s across both turns | 89.0 | 85.6 |
| Mean inter-token interval | 11.2 ms | 11.7 ms |
| Accepted / drafted tokens in the measured interval | 160 / 236 | 142 / 205 |
| KV / recurrent state copied to host | 117 / 604 MiB | 117 / 604 MiB |
| L3 writes / corrupt entries | 2 / 0 | 2 / 0 |

Six captures cost 43.2 ms with 438 replays. Both runs produced identical
content, reasoning, tool calls, arguments, finish reasons and token counts.
This is one comparison across two builds. Adaptive draft length also varied.
Use the same-build table above to assess graph overhead. Before enabling
a range, repeat with multiple seeds, long prose and code, including requests
just below and above bucket boundaries and the 32,768-position selector switch.

### Matching long context and sustained decode

The `f2fc742` timing reference compared graphs off/on/on/off at fixed
high clocks, 180 W per board and cold prefix caches. Graph state was
retained across profiles. All requests produced 384 tokens. The count
workloads use 4,096 and 16,384 context words, and prose uses 4,096
context words with temperature 1, top-p 0.95, top-k 20 and seed 852.
The paired results include setup and recording in wall time.

| Workload | Direct wall ms | Graph wall ms | Direct / graph decode | Board J direct / graph |
| --- | ---: | ---: | ---: | ---: |
| 4,096 count | 8,176 / 8,198 | 8,195 / 8,185 | 2,791 / 2,799 ms | 2,312 / 2,320 |
| 16,384 count | 25,169 / 25,214 | 24,974 / 25,229 | 2,882 / 2,903 ms | 7,555 / 7,677 |
| 4,096 prose | 10,523 / 10,523 | 10,661 / 10,660 | 13.38 / 13.75 ms/token | 2,815 / 2,839 |

For the count cases mean decode time is measured from the first output,
with recording and subsequent graph use included. The 4,096-word graph
runs captured 2/0 graphs in 8.52/0 ms and replayed 182/190. At 16,384
words they captured 2/0 in 9.49/0 ms with 186/194 replays. Prose captured
4/2 graphs in 20.05/9.10 ms and replayed 692/708. Its acceptance varied
from 35/97 in each direct run to 31/93 and 27/87 with graphs. All 12
outputs matched. Even warmed count graphs showed no decode advantage.
Neither the longer input nor the long free-form output warrants a
change to the graph default. The 32,768-word threshold and the
16,384-word seeded code comparison were deferred at the maintenance
deadline. Multiple seeds and the remaining bucket-boundary costs remain
open for a future graph-specific trial.

### Quality checks

The extended graph build passed all five live parity paths with zero
maximum logprob difference. The eight-stream check, strict JSON and
four-seed sampling checks passed. Radix, RAM and NVMe restores each reused
2,136 of 2,140 tokens with matching answers and top-five logprobs.
[Replay tests](kernels/tests/test_nemo_parity.cu) selected identical key
IDs through 1,048,576 positions on both cards using repeated physical
pages. Full-model testing used shorter contexts. The spill audit reported
zero scratch bytes for all 868 library kernels and 101 kernels in the test
object. See the [quality gates](AGENTS.md#output-quality--parity-gate).

## Reproducing the trials

Use the [build instructions](README.md#build--run) and [parity gates](AGENTS.md#output-quality--parity-gate).
Run from the repository root on an isolated dual-GPU host. Set
`NANO_CONFIG` to a test TOML file with the native pack, eight slots, MTP,
elastic vision, the full KV pool, RAM and NVMe caching, and separate
prefill and decode sweeps. Set `TMPDIR` to an empty writable directory on
the test NVMe device. Image probes require Pillow. Keep weights, power
limits, clocks, sampling and cache state fixed within each comparison.

Use the revision cited in each section for historical kernel shapes.
Commands below use the current driver interfaces. Running them on a newer
revision tests the same questions with that revision's code. Record the
effective profile because the drivers inherit unspecified flags from TOML.

```bash
cargo build --release -p vegart-cli --features hip --example prefill_trials
python3 -m unittest discover -s scripts

python3 scripts/compare_nano_decode.py --config "$NANO_CONFIG" \
  --scheduler '{"idle":2048,"decoding":256,"steps":4,"grid":1024}'
python3 scripts/compare_nano_policy.py --config "$NANO_CONFIG" --rounds 2
python3 scripts/compare_nano_load.py --config "$NANO_CONFIG" \
  --suite load overlap cache vision --rounds 2 --seed 739
python3 scripts/compare_nano_load.py --config "$NANO_CONFIG" \
  --suite predictable --tokens 48 --seed 851 --rounds 2

python3 scripts/compare_nano_inference.py --config "$NANO_CONFIG" \
  --suite pipeline scheduler --rounds 2 --tokens 48 --stream-tokens 64 --seed 851
python3 scripts/compare_nano_inference.py --config "$NANO_CONFIG" \
  --suite pipeline auto short graphs --rounds 2 --tokens 80 --stream-tokens 64 \
  --seed 739 --probe kernels/build/bench_nemo_hardware
```

For the fixed-depth and cutoff trials, start with the newer optional
sampling and adaptive controls off. The `auto` suite now includes eight
workloads. To compare with the five-case total above, select the two
pair and three triple cases listed under [verification](#verification-across-two-stages).
For the checkpoint comparison, vary `idle` and `grid` with
[compare_prefill.py](README.md#comparing-nano-scheduler-settings).

For independent reference comparisons, build and retain the reference
`prefill_trials` binaries from `06204fa` and `4bb64ca`. Set `ENGINE_REF`
and `HARDWARE_REF` respectively to those executable paths. Use a config
compatible with both revisions in each pair. The [kernel trial guide](README.md#nano-inference-trials)
maps numerical arms to variants.

```bash
python3 scripts/compare_nano_engine.py --config "$NANO_CONFIG" \
  --reference "$ENGINE_REF" --rounds 2 --large
python3 scripts/compare_nano_hardware.py --config "$NANO_CONFIG" \
  --reference "$HARDWARE_REF" --rounds 2 --width 640
kernels/build/bench_nemo_cooperative
kernels/build/bench_nemo_prefill
kernels/build/test_nemo_parity
```

For the two-turn workload, merge these options into the corresponding
sections of the same test config for both binaries. The trial driver sets
the graph switch independently for each arm.

```toml
[speculative]
enabled = true
nemo_gpu_greedy = true
nemo_gpu_grammar = true
nemo_gpu_sampling = true
nemo_adaptive_mtp = true
nemo_target_only_at = 4
nemo_batch_mode = 3

[scheduler]
short_prefill_first = true

[pipeline]
nemo_prefill_quads = true
nemo_timings = true
```

Set `DIRECT_REF` to the `e13e801` trial binary and
`GRAPH_TRIAL` to the `e51a43d` trial binary. The synthetic tool responses
come from the [workload driver](scripts/verify_and_bench.py). This
example measures timing. Check output parity separately before drawing
a performance conclusion.

```bash
PYTHONPATH=scripts python3 - "$NANO_CONFIG" "$DIRECT_REF" "$GRAPH_TRIAL" <<'PY'
import sys
from compare_prefill import profiles, status, wait_idle
from verify_and_bench import run_agentic_workload_gate

config, direct, candidate = sys.argv[1:]
for binary, enabled in ((direct, False), (candidate, True)):
    with profiles(binary, config) as (start, _, advance):
        url = start(dict(idle=2048, decoding=128, steps=2, grid=1024, graphs=enabled))
        run_agentic_workload_gate(
            url, status(url)["model_id"], min_turns=2, max_turns=2,
            target_prompt_tokens=16385, max_tokens=1024, small_tools=True,
            system_tag="source fixture:" + " green" * 16500,
        )
        backend = wait_idle(url)["backend"]
        print({k: backend[k] for k in (
            "nemo_graph_captures", "nemo_graph_replays", "nemo_graph_capture_us")})
        advance()
PY
```

Use [native-default sampling trials](README.md#replaying-nano-with-its-native-sampling-defaults)
for a separate check without explicit sampling filters. Keep those
results distinct from the fixed-seed top-k comparisons above.

## Updating this record

Follow [the contribution rules](AGENTS.md#required-optimization-documentation).
Update the relevant section when a comparison, decision or implementation
changes. A useful entry names the workload and revision, shows the control
and candidate in the same units, reports parity and costs, and explains
when to use or revisit the change.
