//! Micro-chunk planning for the `PP=2` pipelined prefill
//! (`HipStageBackend::run_pipelined_prefill_slice`).
//!
//! Pure planning logic kept outside the HIP backend so it is unit-tested on every platform.
//! Chunk boundaries select GEMM shapes and the dense-vs-small kernel path, so changing the
//! production plan changes prefill numerics and needs the full parity gate.

use std::path::Path;

/// Non-decode sweeps below this many tokens leave the dense rocBLAS / WY / multiseq path
/// (`VEGA_DENSE_PREFILL_MIN_TOKENS` in `vegart_ffi.h`). Policy splits never create such chunks;
/// only checkpoint offsets can.
pub const DENSE_MIN_TOKENS: usize = 64;

/// Single-sequence prefill slices of at least this many tokens run through the `PP=2` pipelined
/// micro-chunk path (idle and interleaved alike); shorter slices run as one unified sweep.
pub const PIPELINED_PREFILL_MIN_TOKENS: usize = 128;

/// How a pipelined prefill slice is cut into micro-chunks (checkpoint offsets always end a chunk).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipeChunkPolicy {
    /// Target micro-chunk size in tokens.
    pub mb: usize,
    /// Optional cap on the slice's final micro-chunk: Stage 1 runs it alone after Stage 0 is done,
    /// so a shorter final chunk shortens the pipeline drain.
    pub tail: Option<usize>,
    /// Optional cap on the slice's first micro-chunk.
    pub head: Option<usize>,
}

impl PipeChunkPolicy {
    /// Production micro-chunk size for a slice of `total` tokens.
    ///
    /// From `768` to `1535` tokens the slice is cut into two balanced halves (`ceil(n/2)` then
    /// `floor(n/2)`): both chunks run near-identical GEMM shapes and keep a large per-expert MoE
    /// prefill batch. A fixed `512` with `192`-token head/tail caps cut that range into 3-5 uneven
    /// chunks (`1024` tokens: `192 + 320 + 320 + 192`), whose small ones fall to the narrow MoE
    /// tiles.
    pub fn default_mb(total: usize, max_batch_tokens: usize) -> usize {
        if total <= 32 {
            total.div_ceil(2)
        } else if total <= 63 {
            16
        } else if total < 768 {
            total.div_ceil(2).max(64)
        } else if total < 1536 {
            total.div_ceil(2).min(max_batch_tokens)
        } else {
            1024.min(max_batch_tokens)
        }
    }

    /// Production policy: `default_mb` chunks, plus dense-safe `256`-token head/tail caps for long
    /// slices (`>= 1536` tokens) so Stage 1 wakes earlier on chunk 0 and drains a smaller final
    /// (or pre-message-boundary) chunk while Stage 0 is idle. Shorter slices keep their balanced
    /// halves whole.
    pub fn production(total: usize, max_batch_tokens: usize) -> Self {
        let mb = Self::default_mb(total, max_batch_tokens);
        let (head, tail) = if total >= 1536 {
            (Some(256), Some(256))
        } else {
            (None, None)
        };
        Self { mb, tail, head }
    }
}

/// Split `[0, total)` into micro-chunks of at most `policy.mb` tokens. Every relative checkpoint
/// offset in `cp_rel` (sorted, deduplicated, each in `1..=total`) ends a chunk, and the chunk after
/// it starts at the checkpoint. `head` / `tail` caps split the first / last chunk only when both
/// halves keep at least `DENSE_MIN_TOKENS` tokens, so a policy never moves a chunk off the dense path.
pub fn plan_micro_chunks(total: usize, cp_rel: &[usize], policy: &PipeChunkPolicy) -> Vec<(usize, usize)> {
    let mb = policy.mb.max(1);
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut off = 0usize;
    while off < total {
        let mut hi = (off + mb).min(total);
        if let Some(&cp_r) = cp_rel.iter().find(|&&r| r > off && r < hi) {
            hi = cp_r;
        }
        ranges.push((off, hi));
        off = hi;
    }
    let is_cp = |pos: usize| cp_rel.binary_search(&pos).is_ok();

    let min_split_half = DENSE_MIN_TOKENS * 2; // Keep every policy-created chunk >= 128 tok (high-efficiency dense path)
    if let (Some(head), Some(&(lo, hi))) = (policy.head, ranges.first()) {
        let len = hi - lo;
        if len > head && head >= DENSE_MIN_TOKENS && len - head >= min_split_half {
            ranges[0] = (lo, lo + head);
            ranges.insert(1, (lo + head, hi));
        }
    }
    if let Some(tail) = policy.tail {
        if tail >= DENSE_MIN_TOKENS && !ranges.is_empty() {
            // When the final chunk is a tiny `<= 32`-token `RequestEnd` tail right after a
            // `MessageBoundary` checkpoint, Stage 1 actually drains the preceding large chunk while
            // Stage 0 finishes the tiny tail in ~15ms — split that pre-boundary drain chunk!
            let drain_idx = if ranges.len() >= 2 {
                let (last_lo, last_hi) = ranges[ranges.len() - 1];
                if last_hi - last_lo <= 32 {
                    ranges.len() - 2
                } else {
                    ranges.len() - 1
                }
            } else {
                ranges.len() - 1
            };
            let (lo, hi) = ranges[drain_idx];
            let len = hi - lo;
            if len > tail && len - tail >= min_split_half && !is_cp(hi - tail) {
                ranges[drain_idx] = (lo, hi - tail);
                ranges.insert(drain_idx + 1, (hi - tail, hi));
            }
        }
    }
    ranges
}

/// Micro-chunk plan of one pipelined prefill slice, shared by the idle and the interleaved path so
/// both cut a slice identically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceChunkPlan {
    pub policy: PipeChunkPolicy,
    /// Micro-chunk ranges `[lo, hi)` relative to the slice start.
    pub ranges: Vec<(usize, usize)>,
    /// For each micro-chunk, the absolute checkpoint prefix length it ends (if any).
    pub checkpoint_at: Vec<Option<usize>>,
}

/// Plan the micro-chunks of a slice covering absolute positions `start_pos .. start_pos + total`.
/// Every checkpoint length must lie in `start_pos + 1 ..= start_pos + total`.
pub fn plan_slice_micro_chunks(
    start_pos: usize,
    total: usize,
    checkpoint_lengths: &[usize],
    policy: PipeChunkPolicy,
) -> Result<SliceChunkPlan, String> {
    let end_pos = start_pos + total;
    if let Some(&bad) = checkpoint_lengths
        .iter()
        .find(|&&cp| cp <= start_pos || cp > end_pos)
    {
        return Err(format!(
            "checkpoint prefix_len={bad} outside slice [{}..={end_pos}]",
            start_pos + 1
        ));
    }
    let mut cp_rel: Vec<usize> = checkpoint_lengths.iter().map(|&cp| cp - start_pos).collect();
    cp_rel.sort_unstable();
    cp_rel.dedup();
    let ranges = plan_micro_chunks(total, &cp_rel, &policy);
    let checkpoint_at = ranges
        .iter()
        .map(|&(_, hi)| cp_rel.binary_search(&hi).ok().map(|_| start_pos + hi))
        .collect();
    Ok(SliceChunkPlan {
        policy,
        ranges,
        checkpoint_at,
    })
}

/// The micro-chunks a single text-only slice is prefilled in when it runs alone: the pipelined
/// lane's plan (`tuning` over `PipeChunkPolicy::production`) from `PIPELINED_PREFILL_MIN_TOKENS`
/// tokens on, else one unified sweep cut only at its checkpoint offsets
/// (`HipStageBackend::run_unified_step`). A coalesced prefill (M16) runs every member in exactly
/// these chunks, so each member's GEMM shapes and kernel paths are those of its solo prefill.
pub fn solo_prefill_chunk_plan(
    start_pos: usize,
    total: usize,
    checkpoint_lengths: &[usize],
    max_batch_tokens: usize,
    tuning: PipeTuning,
) -> Result<SliceChunkPlan, String> {
    if total >= PIPELINED_PREFILL_MIN_TOKENS {
        let policy = tuning.apply(PipeChunkPolicy::production(total, max_batch_tokens), max_batch_tokens);
        return plan_slice_micro_chunks(start_pos, total, checkpoint_lengths, policy);
    }
    // One chunk per checkpoint cut: a policy with `mb = total` never cuts anywhere else.
    let policy = PipeChunkPolicy {
        mb: total.max(1),
        tail: None,
        head: None,
    };
    plan_slice_micro_chunks(start_pos, total, checkpoint_lengths, policy)
}

/// One member chunk inside a coalesced prefill sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoalescedPiece {
    /// Index of the member (prefill slice) in the coalesced batch.
    pub member: usize,
    /// Index of the chunk in that member's `solo_prefill_chunk_plan`.
    pub chunk: usize,
    /// Chunk range `[lo, hi)` relative to the member slice start.
    pub lo: usize,
    pub hi: usize,
}

impl CoalescedPiece {
    pub fn len(&self) -> usize {
        self.hi - self.lo
    }

    pub fn is_empty(&self) -> bool {
        self.hi == self.lo
    }
}

/// One forward sweep of a coalesced prefill: pieces of distinct members whose solo sweeps make
/// the same batch-size dependent kernel choices, run with `class_tokens` (any piece's length).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoalescedSweep {
    pub pieces: Vec<CoalescedPiece>,
    pub class_tokens: usize,
}

impl CoalescedSweep {
    pub fn total_tokens(&self) -> usize {
        self.pieces.iter().map(CoalescedPiece::len).sum()
    }
}

/// Schedule the members' solo chunk plans (`ranges[m]` = member `m`'s chunks) as coalesced
/// sweeps, in execution order. Round `r` holds every member's chunk `r` (so each member's chunks
/// run in order, one per round); a round's pieces are grouped by `class_of(len)` (the kernel-path
/// signature of a solo sweep of `len` tokens, both stages) and each group is packed first-fit, in
/// member order, into sweeps of at most `dense_cap` tokens (pieces of `DENSE_MIN_TOKENS` or more)
/// or `sub_dense_cap` tokens (shorter pieces).
pub fn plan_coalesced_sweeps<K: PartialEq>(
    ranges: &[Vec<(usize, usize)>],
    mut class_of: impl FnMut(usize) -> K,
    dense_cap: usize,
    sub_dense_cap: usize,
) -> Vec<CoalescedSweep> {
    let rounds = ranges.iter().map(Vec::len).max().unwrap_or(0);
    let mut sweeps = Vec::new();
    for r in 0..rounds {
        // (class, sweeps of this class still open in this round)
        let mut groups: Vec<(K, Vec<CoalescedSweep>)> = Vec::new();
        for (member, chunks) in ranges.iter().enumerate() {
            let Some(&(lo, hi)) = chunks.get(r) else {
                continue;
            };
            let piece = CoalescedPiece { member, chunk: r, lo, hi };
            let len = piece.len();
            let cap = if len >= DENSE_MIN_TOKENS { dense_cap } else { sub_dense_cap }.max(len);
            let key = class_of(len);
            let gi = match groups.iter().position(|(k, _)| *k == key) {
                Some(i) => i,
                None => {
                    groups.push((key, Vec::new()));
                    groups.len() - 1
                }
            };
            let open = &mut groups[gi].1;
            match open.iter_mut().find(|s| s.total_tokens() + len <= cap) {
                Some(s) => s.pieces.push(piece),
                None => open.push(CoalescedSweep {
                    pieces: vec![piece],
                    class_tokens: len,
                }),
            }
        }
        for (_, g) in groups {
            sweeps.extend(g);
        }
    }
    sweeps
}

/// Staging-only tuning overrides for the pipelined prefill, re-read from the file named by
/// `VEGART_TUNING_FILE` on every pipelined prefill so one staging session can compare chunk
/// policies without reloading weights. Unset (production) means no overrides.
///
/// File format: one `key=value` per line; `#` starts a comment. Keys: `pipe_mb`, `pipe_tail`,
/// `pipe_head` (tokens; `0` clears), `pipe_serial_cp=1` (baseline host checkpoint order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeTuning {
    pub serial_cp: bool,
    pub mb: Option<usize>,
    pub tail: Option<usize>,
    pub head: Option<usize>,
}

impl PipeTuning {
    pub fn parse(text: &str) -> Self {
        let mut out = Self::default();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let Ok(n) = v.trim().parse::<usize>() else {
                continue;
            };
            let val = (n > 0).then_some(n);
            match k.trim() {
                "pipe_serial_cp" => out.serial_cp = n == 1,
                "pipe_mb" => out.mb = val,
                "pipe_tail" => out.tail = val,
                "pipe_head" => out.head = val,
                _ => {}
            }
        }
        out
    }

    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .map(|t| Self::parse(&t))
            .unwrap_or_default()
    }

    /// Overrides from `VEGART_TUNING_FILE` (if set) on top of the legacy `VEGART_PIPE_MB` variable.
    pub fn from_env() -> Self {
        let mut out = std::env::var_os("VEGART_TUNING_FILE")
            .map(|p| Self::load(Path::new(&p)))
            .unwrap_or_default();
        if out.mb.is_none() {
            out.mb = std::env::var("VEGART_PIPE_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok());
        }
        out
    }

    /// Apply the overrides to `base`; `mb` overrides outside `128..=max_batch_tokens` are ignored.
    pub fn apply(&self, base: PipeChunkPolicy, max_batch_tokens: usize) -> PipeChunkPolicy {
        PipeChunkPolicy {
            mb: self
                .mb
                .filter(|&v| (128..=max_batch_tokens).contains(&v))
                .unwrap_or(base.mb),
            tail: self.tail.or(base.tail),
            head: self.head.or(base.head),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy(total: usize, cp_rel: &[usize], mb: usize) -> Vec<(usize, usize)> {
        let mut ranges = Vec::new();
        let mut off = 0usize;
        while off < total {
            let mut hi = (off + mb).min(total);
            if let Some(&cp_r) = cp_rel.iter().find(|&&r| r > off && r < hi) {
                hi = cp_r;
            }
            ranges.push((off, hi));
            off = hi;
        }
        ranges
    }

    #[test]
    fn production_policy_covers_range_preserves_checkpoints_and_trims_bubbles() {
        for total in [128usize, 300, 767, 768, 1394, 1535, 1536, 5512, 6502] {
            for cps in [vec![], vec![total], vec![100, total], vec![640, 1300, 1390]] {
                let cps: Vec<usize> = cps.into_iter().filter(|&c| c >= 1 && c <= total).collect();
                let policy = PipeChunkPolicy::production(total, 2048);
                let cuts = plan_micro_chunks(total, &cps, &policy);
                assert_eq!(cuts.first().map(|r| r.0), Some(0));
                assert_eq!(cuts.last().map(|r| r.1), Some(total));
                assert!(cuts.iter().all(|&(lo, hi)| hi > lo && hi - lo <= policy.mb));
                assert!(cuts.windows(2).all(|w| w[0].1 == w[1].0));
                for &cp in &cps {
                    assert!(
                        cuts.iter().any(|&(_, hi)| hi == cp),
                        "checkpoint {cp} lost in {cuts:?} (total={total})"
                    );
                }
                if total < 1536 {
                    assert_eq!(cuts, legacy(total, &cps, policy.mb), "total={total} cps={cps:?}");
                }
            }
        }
        // Pre-boundary drain split: 1926 tok with MessageBoundary@1920, RequestEnd@1926 splits
        // head (0..256, 256..1024) AND pre-boundary chunk (1024..1664, 1664..1920) before (1920..1926)!
        let p = PipeChunkPolicy::production(1926, 2048);
        assert_eq!(
            plan_micro_chunks(1926, &[1920, 1926], &p),
            vec![(0, 256), (256, 1024), (1024, 1664), (1664, 1920), (1920, 1926)]
        );
    }

    #[test]
    fn medium_slices_split_into_two_balanced_chunks() {
        let cut = |total: usize| plan_micro_chunks(total, &[], &PipeChunkPolicy::production(total, 2048));
        assert_eq!(cut(768), vec![(0, 384), (384, 768)]);
        assert_eq!(cut(1024), vec![(0, 512), (512, 1024)]);
        assert_eq!(cut(1394), vec![(0, 697), (697, 1394)]);
        assert_eq!(cut(1535), vec![(0, 768), (768, 1535)]);
        for total in 768..1536 {
            let p = PipeChunkPolicy::production(total, 2048);
            assert_eq!((p.head, p.tail), (None, None), "total={total}");
            assert_eq!(cut(total), vec![(0, total.div_ceil(2)), (total.div_ceil(2), total)], "total={total}");
        }
        // The neighbours keep their policies: halves below 768, 1024-token chunks with 256-token
        // head / tail caps from 1536 on.
        assert_eq!(cut(767), vec![(0, 384), (384, 767)]);
        assert_eq!(cut(1536), vec![(0, 256), (256, 1024), (1024, 1280), (1280, 1536)]);
        assert_eq!(cut(2048), vec![(0, 256), (256, 1024), (1024, 1792), (1792, 2048)]);
        assert_eq!(
            cut(4096),
            vec![(0, 256), (256, 1024), (1024, 2048), (2048, 3072), (3072, 3840), (3840, 4096)]
        );
        // max_batch_tokens still caps the chunk.
        assert_eq!(PipeChunkPolicy::default_mb(1200, 512), 512);
        // A checkpoint inside a medium slice still ends a chunk; the halves stay unsplit otherwise.
        let p = PipeChunkPolicy::production(1024, 2048);
        assert_eq!(plan_micro_chunks(1024, &[300, 1024], &p), vec![(0, 300), (300, 812), (812, 1024)]);
        assert_eq!(plan_micro_chunks(1024, &[1018, 1024], &p), vec![(0, 512), (512, 1018), (1018, 1024)]);
    }

    #[test]
    fn tail_and_head_caps_split_only_on_the_dense_path() {
        let p = PipeChunkPolicy { mb: 512, tail: Some(128), head: Some(256) };
        assert_eq!(
            plan_micro_chunks(1394, &[], &p),
            vec![(0, 256), (256, 512), (512, 1024), (1024, 1266), (1266, 1394)]
        );
        // A final chunk already at or under the tail cap stays whole, and a split that would leave
        // a sub-128-token half is skipped.
        assert_eq!(plan_micro_chunks(1088, &[], &p).last(), Some(&(1024, 1088)));
        assert_eq!(plan_micro_chunks(1200, &[], &p).last(), Some(&(1024, 1200)));
        // A trailing message-boundary checkpoint ending the second-to-last chunk keeps its cut
        // AND trims the drain chunk before the 6-token tail!
        let cuts = plan_micro_chunks(1394, &[1388], &p);
        assert_eq!(cuts, vec![(0, 256), (256, 512), (512, 1024), (1024, 1260), (1260, 1388), (1388, 1394)]);
        assert!(cuts.iter().all(|&(lo, hi)| hi > lo));
        assert_eq!(cuts.first().map(|r| r.0), Some(0));
        assert!(cuts.windows(2).all(|w| w[0].1 == w[1].0));
    }

    #[test]
    fn slice_plan_marks_checkpoint_chunks_and_rejects_out_of_range_offsets() {
        let policy = PipeChunkPolicy::production(1926, 2048);
        let plan = plan_slice_micro_chunks(4000, 1926, &[5926, 5920, 5920], policy).unwrap();
        assert_eq!(plan.ranges, plan_micro_chunks(1926, &[1920, 1926], &policy));
        assert_eq!(plan.checkpoint_at.len(), plan.ranges.len());
        assert_eq!(plan.checkpoint_at[3], Some(5920));
        assert_eq!(plan.checkpoint_at.last().copied().flatten(), Some(5926));
        assert_eq!(plan.checkpoint_at.iter().flatten().count(), 2);
        assert!(plan_slice_micro_chunks(4000, 100, &[4000], policy).is_err());
        assert!(plan_slice_micro_chunks(4000, 100, &[4101], policy).is_err());
    }

    #[test]
    fn solo_chunk_plan_matches_the_lane_and_the_unified_checkpoint_cuts() {
        // >= 128 tokens: the lane's production plan.
        for (total, cps) in [(128usize, vec![122usize]), (256, vec![250]), (512, vec![506]), (300, vec![])] {
            let plan = solo_prefill_chunk_plan(0, total, &cps, 2048, PipeTuning::default()).unwrap();
            let lane =
                plan_slice_micro_chunks(0, total, &cps, PipeChunkPolicy::production(total, 2048)).unwrap();
            assert_eq!(plan, lane, "total={total}");
        }
        assert_eq!(
            solo_prefill_chunk_plan(0, 128, &[122], 2048, PipeTuning::default()).unwrap().ranges,
            vec![(0, 64), (64, 122), (122, 128)]
        );
        // < 128 tokens: one unified sweep per checkpoint cut, nothing else.
        let p = solo_prefill_chunk_plan(1000, 100, &[1094], 2048, PipeTuning::default()).unwrap();
        assert_eq!(p.ranges, vec![(0, 94), (94, 100)]);
        assert_eq!(p.checkpoint_at, vec![Some(1094), None]);
        let p = solo_prefill_chunk_plan(0, 127, &[], 2048, PipeTuning::default()).unwrap();
        assert_eq!(p.ranges, vec![(0, 127)]);
        // A staging pipe_mb override applies only where the lane runs.
        let t = PipeTuning { mb: Some(128), ..PipeTuning::default() };
        assert_eq!(solo_prefill_chunk_plan(0, 400, &[], 2048, t).unwrap().ranges, vec![(0, 128), (128, 256), (256, 384), (384, 400)]);
        assert_eq!(solo_prefill_chunk_plan(0, 100, &[], 2048, t).unwrap().ranges, vec![(0, 100)]);
    }

    #[test]
    fn coalesced_sweeps_keep_member_order_group_by_class_and_respect_caps() {
        // Class = which side of 64 plus whether >= 32 (a stand-in for the kernel signature).
        let class = |n: usize| (n >= 64, n >= 32);
        let plans: Vec<Vec<(usize, usize)>> = (0..8).map(|_| vec![(0, 64), (64, 122), (122, 128)]).collect();
        let sweeps = plan_coalesced_sweeps(&plans, class, 1024, 512);
        assert_eq!(sweeps.len(), 3);
        assert_eq!(sweeps[0].total_tokens(), 512);
        assert_eq!(sweeps[1].total_tokens(), 8 * 58);
        assert_eq!(sweeps[2].total_tokens(), 48);
        for (r, s) in sweeps.iter().enumerate() {
            assert_eq!(s.pieces.iter().map(|p| p.member).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
            assert!(s.pieces.iter().all(|p| p.chunk == r));
            assert_eq!(s.class_tokens, s.pieces[0].len());
        }
        // Mixed members: classes split, caps split, every member's chunks stay in order.
        let plans = vec![
            vec![(0, 256), (256, 506), (506, 512)],
            vec![(0, 40), (40, 46)],
            vec![(0, 256), (256, 506), (506, 512)],
            vec![(0, 300)],
            vec![(0, 500), (500, 600)],
        ];
        let sweeps = plan_coalesced_sweeps(&plans, class, 1024, 512);
        let mut seen: Vec<Vec<usize>> = vec![Vec::new(); plans.len()];
        for s in &sweeps {
            assert!(s.total_tokens() <= if s.class_tokens >= 64 { 1024 } else { 512 });
            let k = class(s.class_tokens);
            assert!(s.pieces.iter().all(|p| class(p.len()) == k));
            let mut members: Vec<usize> = s.pieces.iter().map(|p| p.member).collect();
            members.dedup();
            assert_eq!(members.len(), s.pieces.len(), "a member twice in one sweep");
            for p in &s.pieces {
                seen[p.member].push(p.chunk);
            }
        }
        for (m, chunks) in seen.iter().enumerate() {
            assert_eq!(*chunks, (0..plans[m].len()).collect::<Vec<_>>(), "member {m}");
        }
        // Round 0: 256 + 256 + 300 = 812 fit one dense sweep, 500 opens a second; the sub-dense 40
        // forms its own group, after the dense one (groups run in order of first appearance).
        assert_eq!(sweeps[0].pieces.iter().map(|p| p.member).collect::<Vec<_>>(), vec![0, 2, 3]);
        assert_eq!(sweeps[1].pieces.iter().map(|p| p.member).collect::<Vec<_>>(), vec![4]);
        assert_eq!(sweeps[2].pieces.iter().map(|p| p.member).collect::<Vec<_>>(), vec![1]);
        // A lone piece above a cap still runs (as its own sweep).
        let big = plan_coalesced_sweeps(&[vec![(0, 2000)]], class, 1024, 512);
        assert_eq!(big.len(), 1);
        assert_eq!(big[0].total_tokens(), 2000);
    }

    #[test]
    fn tuning_file_parses_overrides_and_clamps_mb() {
        let t = PipeTuning::parse("# staging\npipe_mb = 256\npipe_tail=128 # drain\npipe_head=0\nbogus=1\n");
        assert_eq!(t, PipeTuning { mb: Some(256), tail: Some(128), head: None, serial_cp: false });
        let base = PipeChunkPolicy::production(5000, 2048);
        assert_eq!(t.apply(base, 2048), PipeChunkPolicy { mb: 256, tail: Some(128), head: Some(256) });
        assert!(PipeTuning::parse("pipe_serial_cp=1").serial_cp);
        assert!(!PipeTuning::parse("pipe_serial_cp=0").serial_cp);
        let too_big = PipeTuning { mb: Some(4096), ..PipeTuning::default() };
        assert_eq!(too_big.apply(base, 2048).mb, base.mb);
    }
}
