use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use vegart_core::ids::TOKENS_PER_PAGE;

/// Reason & eviction priority class for a checkpoint (`PeriodicGrid` evicted first, `Preempted` never evicted).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CheckpointKind {
    PeriodicGrid,
    PenultimateMessageBoundary,
    MessageBoundary,
    RequestEnd,
    ForkPoint,
    Preempted,
}

/// One planned prefill checkpoint carrying both its page-safe prefix offset and its reason.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedCheckpoint {
    pub prefix_len: usize,
    pub kind: CheckpointKind,
}

/// Hybrid GDN + DFlash2 tap checkpoint placement planner.
///
/// Captures exact FP32 GDN + tap checkpoints at:
/// 1. Chat / system / tool-call message boundaries: by default only the last boundary of the new
///    suffix (where the next chat turn resumes) plus, on a cold prompt, the first boundary (the
///    shared system / tool block); every boundary with `interior_message_boundaries`,
/// 2. Automatic radix fork points (carrying `CheckpointKind::ForkPoint` even after page-4 alignment),
/// 3. Dense periodic grid (`1,024` or `2,048` tokens) across long prefills,
/// 4. Exact request end (every prompt length — zero `4,096`-token minimum cliff).
///
/// **Hardware `idx_pooled` Immutability Invariant:**
/// Because QSA pools `idx_block = page_size = 4` tokens into one FP32 `idx_pooled` row, any
/// **mid-prefill** checkpoint (`cp < prompt_len`) where the sequence keeps writing subsequent
/// tokens into the same physical block is aligned down to a `TOKENS_PER_PAGE = 4` boundary
/// so every page `< cp / 4` is closed and immutable. Exact request-end checkpoints (`cp == prompt_len`)
/// preserve any length (even non-multiples of 4) because CoW forks the trailing block before any
/// subsequent decode or follow-up token writes into it.
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointPolicy {
    pub periodic_interval: usize,
    pub min_spacing: usize,
    pub fork_point_min_hits: u32,
    /// Minimum token delta from `restored_len` (and between consecutive mid-prefill message
    /// boundaries, except the last boundary before `prompt_len` when `>= restored_len + delta`)
    /// required to emit a mid-prefill `MessageBoundary` checkpoint. Prevents splitting tiny
    /// prompts or short cached follow-ups into multiple full-model sweeps + 113 MiB GDN D2H copies.
    pub min_message_boundary_delta: usize,
    /// Also checkpoint message boundaries between the first and last one of the new suffix. Agentic
    /// turns only ever resume from the last boundary, and each interior boundary costs a micro-chunk
    /// split plus a 113 MiB GDN D2H copy, so this is off in production.
    pub interior_message_boundaries: bool,
    /// Optionally keep the penultimate eligible message boundary for long new
    /// suffixes, retaining the normal request-end and grid policy.
    #[serde(default)]
    pub penultimate_min_new_tokens: Option<usize>,
}

impl Default for CheckpointPolicy {
    fn default() -> Self {
        Self {
            periodic_interval: 1024,
            min_spacing: 64,
            fork_point_min_hits: 2,
            min_message_boundary_delta: 0,
            interior_message_boundaries: true,
            penultimate_min_new_tokens: None,
        }
    }
}

#[inline]
pub const fn align_mid_prefill_to_page(pos: usize) -> usize {
    let page = TOKENS_PER_PAGE as usize;
    (pos / page) * page
}

impl CheckpointPolicy {
    /// Plan detailed checkpoints (`prefix_len` + `CheckpointKind`) strictly inside `(restored_len + 1) ..= prompt_len`.
    pub fn plan_checkpoints_detailed(
        &self,
        prompt_len: usize,
        restored_len: usize,
        message_boundaries: &[usize],
        fork_point: Option<usize>,
    ) -> Vec<PlannedCheckpoint> {
        if prompt_len == 0 || restored_len >= prompt_len {
            return Vec::new();
        }

        // Priority-merged map (highest CheckpointKind wins if two reasons land on the same offset).
        let mut chosen: BTreeMap<usize, CheckpointKind> = BTreeMap::new();
        let insert_priority =
            |map: &mut BTreeMap<usize, CheckpointKind>, pos: usize, kind: CheckpointKind| {
                map.entry(pos)
                    .and_modify(|existing| {
                        if kind > *existing {
                            *existing = kind;
                        }
                    })
                    .or_insert(kind);
            };

        // 1. Exact request end (every length, never aligned away or suppressed)
        insert_priority(&mut chosen, prompt_len, CheckpointKind::RequestEnd);

        // 2. Automatic radix fork point (aligned down to page=4 if mid-prefill, preserving ForkPoint priority!).
        //    When `min_message_boundary_delta > 0`, skip tiny mid-prefill fork points closer than
        //    `min_message_boundary_delta` after `restored_len` (e.g. a 4-token `<|im_start|>user\n<|vision_start|>`
        //    chat header) so unrelated requests never waste a 113 MiB GDN snapshot + micro-chunk split!
        let min_mid_pos = restored_len.saturating_add(self.min_message_boundary_delta);
        if let Some(fp) = fork_point {
            let aligned_fp = if fp < prompt_len {
                align_mid_prefill_to_page(fp)
            } else {
                fp
            };
            let delta_ok = aligned_fp == prompt_len || aligned_fp >= min_mid_pos;
            if aligned_fp > restored_len && aligned_fp <= prompt_len && delta_ok {
                insert_priority(&mut chosen, aligned_fp, CheckpointKind::ForkPoint);
            }
        }

        // 3. Chat / system / tool-call message boundaries (aligned to page=4; skips tiny splits
        //    closer than `min_message_boundary_delta` after `restored_len` — and skips the final
        //    assistant-header boundary within 16 tokens of `prompt_len` on short suffixes `< 64`
        //    new tokens — so short prompts and cached follow-ups execute in ONE single sweep while
        //    preserving shared system prompts and long multi-turn boundaries!).
        let new_tokens = prompt_len.saturating_sub(restored_len);
        let min_mb_pos = restored_len.saturating_add(self.min_message_boundary_delta);
        let mut eligible_mbs: Vec<usize> = message_boundaries
            .iter()
            .map(|&b| align_mid_prefill_to_page(b))
            .filter(|&aligned_b| {
                if aligned_b <= restored_len || aligned_b >= prompt_len || aligned_b < min_mb_pos {
                    return false;
                }
                if self.min_message_boundary_delta > 0
                    && new_tokens < 64
                    && prompt_len.saturating_sub(aligned_b) <= 16
                {
                    return false;
                }
                true
            })
            .collect();
        eligible_mbs.sort_unstable();
        eligible_mbs.dedup();
        let mut added_penultimate = None;
        if !self.interior_message_boundaries && eligible_mbs.len() > 1 {
            // Keep the resume point (last boundary) and, on a cold prompt, the shared system/tool
            // block (first boundary) that other sessions with the same preamble can restore.
            let first = eligible_mbs[0];
            let last = eligible_mbs[eligible_mbs.len() - 1];
            let penultimate = eligible_mbs[eligible_mbs.len() - 2];
            eligible_mbs = if restored_len == 0 { vec![first, last] } else { vec![last] };
            if self.penultimate_min_new_tokens.is_some_and(|min| new_tokens >= min)
                && !eligible_mbs.contains(&penultimate)
            {
                eligible_mbs.push(penultimate);
                eligible_mbs.sort_unstable();
                added_penultimate = Some(penultimate);
            }
        }
        let last_mb = eligible_mbs.last().copied();
        let mut prev_mb: Option<usize> = None;
        for aligned_b in eligible_mbs {
            let is_last = Some(aligned_b) == last_mb;
            let spaced_ok = self.min_message_boundary_delta == 0
                || is_last
                || prev_mb
                    .is_none_or(|p| aligned_b.saturating_sub(p) >= self.min_message_boundary_delta);
            if spaced_ok {
                let kind = if Some(aligned_b) == added_penultimate {
                    CheckpointKind::PenultimateMessageBoundary
                } else {
                    CheckpointKind::MessageBoundary
                };
                insert_priority(&mut chosen, aligned_b, kind);
                prev_mb = Some(aligned_b);
            }
        }

        // 3b. In production mode (`!interior_message_boundaries && min_message_boundary_delta > 0`),
        //     suppress the redundant `RequestEnd` checkpoint when a `MessageBoundary` or `ForkPoint`
        //     already sits within `<= 16` tokens of `prompt_len` (e.g. right before the 4-8 token
        //     `<|im_start|>assistant\n<think>\n` generation header). Multi-turn agentic chats ALWAYS
        //     resume from `last_message_boundary` (persisted to L3), and exact prompt replays restore
        //     `prompt_len - 4..8` and prefill the tiny header in ~15 ms with bitwise parity — cutting
        //     multi-turn GDN D2H volume & L3 NVMe writes ~50%, doubling effective L2 GDN turn capacity,
        //     and eliminating the synchronous 40-60 ms Token-1->Token-2 stall after every prefill!
        let production_mode =
            !self.interior_message_boundaries && self.min_message_boundary_delta > 0;
        if production_mode
            && chosen.iter().any(|(&pos, &kind)| {
                pos < prompt_len
                    && prompt_len.saturating_sub(pos) <= 16
                    && matches!(
                        kind,
                        CheckpointKind::MessageBoundary | CheckpointKind::PenultimateMessageBoundary | CheckpointKind::ForkPoint
                    )
            })
        {
            chosen.remove(&prompt_len);
        }

        // 4. Dense periodic grid (subject to min_spacing against already-chosen checkpoints).
        //    In production mode (`!interior_message_boundaries && min_message_boundary_delta > 0`),
        //    require at least 512 tokens from `restored_len` and any already-chosen checkpoint so
        //    medium follow-up turns (`~1k` tokens) are never sliced into micro-chunks + extra
        //    113 MiB GDN snapshots right before `MessageBoundary` or right after `restored_len`.
        let grid_spacing = if production_mode {
            self.min_spacing.max(512)
        } else {
            self.min_spacing
        };
        if let Some(base) = restored_len.checked_div(self.periodic_interval) {
            let mut p = (base + 1) * self.periodic_interval;
            while p < prompt_len {
                let aligned_p = align_mid_prefill_to_page(p);
                if aligned_p > restored_len && aligned_p < prompt_len {
                    let close_to_restore = !self.interior_message_boundaries
                        && self.min_message_boundary_delta > 0
                        && aligned_p.saturating_sub(restored_len) < grid_spacing;
                    let too_close = close_to_restore
                        || chosen
                            .keys()
                            .any(|&existing| existing.abs_diff(aligned_p) < grid_spacing);
                    if !too_close {
                        insert_priority(&mut chosen, aligned_p, CheckpointKind::PeriodicGrid);
                    }
                }
                p += self.periodic_interval;
            }
        }

        chosen
            .into_iter()
            .map(|(prefix_len, kind)| PlannedCheckpoint { prefix_len, kind })
            .collect()
    }

    /// Convenience helper returning just the sorted checkpoint prefix lengths.
    pub fn plan_checkpoints(
        &self,
        prompt_len: usize,
        restored_len: usize,
        message_boundaries: &[usize],
        fork_point: Option<usize>,
    ) -> Vec<usize> {
        self.plan_checkpoints_detailed(prompt_len, restored_len, message_boundaries, fork_point)
            .into_iter()
            .map(|cp| cp.prefix_len)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_preserves_fork_priority_all_message_boundaries_grid_and_short_end() {
        let policy = CheckpointPolicy {
            periodic_interval: 1024,
            min_spacing: 64,
            fork_point_min_hits: 2,
            min_message_boundary_delta: 0,
            interior_message_boundaries: true,
            penultimate_min_new_tokens: None,
        };

        // Short prompt (no 4096 cliff): captures exact non-page-aligned end!
        assert_eq!(
            policy.plan_checkpoints_detailed(37, 0, &[], None),
            vec![PlannedCheckpoint {
                prefix_len: 37,
                kind: CheckpointKind::RequestEnd,
            }]
        );

        // Long prompt: preserves ALL message boundaries AND ForkPoint priority after page-4 rounding!
        let cps = policy.plan_checkpoints_detailed(2500, 0, &[120, 480, 500], Some(495));
        assert_eq!(
            cps,
            vec![
                PlannedCheckpoint { prefix_len: 120, kind: CheckpointKind::MessageBoundary },
                PlannedCheckpoint { prefix_len: 480, kind: CheckpointKind::MessageBoundary },
                PlannedCheckpoint { prefix_len: 492, kind: CheckpointKind::ForkPoint },
                PlannedCheckpoint { prefix_len: 500, kind: CheckpointKind::MessageBoundary },
                PlannedCheckpoint { prefix_len: 1024, kind: CheckpointKind::PeriodicGrid },
                PlannedCheckpoint { prefix_len: 2048, kind: CheckpointKind::PeriodicGrid },
                PlannedCheckpoint { prefix_len: 2500, kind: CheckpointKind::RequestEnd },
            ]
        );

        // Production delta suppresses tiny mid-prefill ForkPoints (e.g. 4-token chat/vision headers)
        // while still preserving meaningful shared prefixes (`>= restored_len + delta`).
        let prod_policy = CheckpointPolicy {
            periodic_interval: 2048,
            min_spacing: 64,
            fork_point_min_hits: 2,
            min_message_boundary_delta: 24,
            interior_message_boundaries: false,
            penultimate_min_new_tokens: None,
        };
        assert_eq!(
            prod_policy.plan_checkpoints_detailed(282, 0, &[], Some(4)),
            vec![PlannedCheckpoint {
                prefix_len: 282,
                kind: CheckpointKind::RequestEnd,
            }]
        );
        assert_eq!(
            prod_policy.plan_checkpoints_detailed(282, 0, &[], Some(128)),
            vec![
                PlannedCheckpoint {
                    prefix_len: 128,
                    kind: CheckpointKind::ForkPoint,
                },
                PlannedCheckpoint {
                    prefix_len: 282,
                    kind: CheckpointKind::RequestEnd,
                },
            ]
        );
    }

    #[test]
    fn production_policy_keeps_only_resume_and_shared_preamble_boundaries() {
        let policy = CheckpointPolicy {
            periodic_interval: 2048,
            min_spacing: 64,
            fork_point_min_hits: 2,
            min_message_boundary_delta: 24,
            interior_message_boundaries: false,
            penultimate_min_new_tokens: None,
        };
        let kinds = |cps: Vec<PlannedCheckpoint>| -> Vec<(usize, CheckpointKind)> {
            cps.into_iter().map(|c| (c.prefix_len, c.kind)).collect()
        };
        // Cold first turn: system/tool block end (first) and the last boundary before the assistant
        // header; the user-message boundary in between AND the redundant RequestEnd 6 tokens after
        // the resume boundary (1388) are dropped!
        assert_eq!(
            kinds(policy.plan_checkpoints_detailed(1394, 0, &[1300, 1350, 1388], None)),
            vec![
                (1300, CheckpointKind::MessageBoundary),
                (1388, CheckpointKind::MessageBoundary),
            ]
        );
        // The narrow opt-in retains the penultimate boundary without
        // restoring suppressed request-end snapshots or relaxing the grid.
        let extra = CheckpointPolicy { penultimate_min_new_tokens: Some(1024), ..policy };
        assert_eq!(
            kinds(extra.plan_checkpoints_detailed(1394, 0, &[1300, 1350, 1388], None)),
            vec![
                (1300, CheckpointKind::MessageBoundary),
                (1348, CheckpointKind::PenultimateMessageBoundary),
                (1388, CheckpointKind::MessageBoundary),
            ]
        );
        assert_eq!(
            extra.plan_checkpoints_detailed(1420, 1388, &[1414], None),
            policy.plan_checkpoints_detailed(1420, 1388, &[1414], None)
        );
        // Follow-up turn: only the resume point survives (redundant RequestEnd 8 tokens later is
        // dropped); the periodic grid and fork points stay.
        assert_eq!(
            kinds(policy.plan_checkpoints_detailed(6900, 1388, &[1392, 1600, 4000, 6500, 6894], Some(1500))),
            vec![
                (1500, CheckpointKind::ForkPoint),
                (2048, CheckpointKind::PeriodicGrid),
                (4096, CheckpointKind::PeriodicGrid),
                (6144, CheckpointKind::PeriodicGrid),
                (6892, CheckpointKind::MessageBoundary),
            ]
        );
        // With interior boundaries enabled every eligible boundary + RequestEnd is kept.
        let all = CheckpointPolicy { interior_message_boundaries: true, ..policy };
        assert_eq!(all.plan_checkpoints(6900, 1388, &[1600, 4000, 6500, 6894], None).len(), 8);

        // Long-context ~1.3k follow-up turn: PeriodicGrid at 63488 is only 188 tok before
        // MessageBoundary at 63676, so production spacing suppresses it AND redundant RequestEnd
        // 8 tokens after 63676 is suppressed -> ONE single 118 MiB GDN checkpoint for the whole turn!
        assert_eq!(
            kinds(policy.plan_checkpoints_detailed(63684, 62336, &[63678], None)),
            vec![(63676, CheckpointKind::MessageBoundary)]
        );

        // Short follow-up (< 64 new tokens) skips MessageBoundary within 16 tok of end, so
        // RequestEnd IS retained!
        assert_eq!(
            kinds(policy.plan_checkpoints_detailed(1420, 1388, &[1414], None)),
            vec![(1420, CheckpointKind::RequestEnd)]
        );
    }
}
