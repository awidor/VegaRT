use std::cmp::Reverse;
use std::collections::HashSet;

use vegart_cache::HiCache;
use vegart_core::config::SchedulerConfig;
use vegart_core::ids::TOKENS_PER_BLOCK;
use vegart_core::{PrefixAtom, Result, SeqId, VegaError};
use vegart_hip::{CoalescedPrefillLimits, SeqExecutionSlice, StageBackend};

use crate::sequence::{Sequence, SequencePhase};

/// Planned coalesced multi-prompt prefill batch sharing a single `46.8 GiB` expert sweep
/// (either standalone `C = 2048` when idle, or piggybacked inside a `VEGA_BATCH_MIXED` sweep).
#[derive(Clone, Debug)]
pub struct PrefillBatchPlan {
    /// Indices into `LpmScheduler::active_sequences_mut()`.
    pub seq_indices: Vec<usize>,
    /// Per-sequence execution slices to pass directly to `StageBackend`.
    pub slices: Vec<SeqExecutionSlice>,
    /// Total tokens packed into this single coalesced expert sweep.
    pub total_tokens: usize,
}

/// Plans coalesced multi-prompt prefill chunks (`C = 2048` when idle, or the remaining Sarathi
/// mixed-batch budget while decoding).
///
/// Independently gated via `SchedulerConfig::srpf_prefill_enabled`:
/// - When `true`: fair-share / shortest-remaining-prefill-first (SRPF) water-filling with
///   service-tracked anti-starvation (so even a 1-token quota rotates to starved/oldest requests)
///   and 64-token block alignment for non-final chunks.
/// - When `false`: deterministic FIFO greedy filling (baseline selectable for parity comparison).
///
/// Under tight L1 pressure, automatically shrinks slices to fit available L1 blocks/partial tails
/// and tries candidates beyond `max_coalesced_prompts` before reporting `CapacityExhausted`.
///
/// With a `shared_sweep_cap` (`StageBackend::shared_sweep_token_cap`), a sweep only holds more
/// than one sequence when every slice completes its prompt and the sweep total stays within the
/// cap, so coalescing never changes any sequence's logits versus prefilling it alone.
///
/// M16 Lever 3B (`dense`, from `StageBackend::coalesced_prefill_limits` and the
/// `scheduler.coalesce_*` config): while no decoder is active, a batch led by a complete
/// text-only prompt of `min_member_tokens..=max_member_tokens` remaining tokens is joined by
/// further complete text-only prompts of that range up to `max_batch_tokens`; the backend runs
/// every member in its solo micro-chunks with its solo kernel paths. Shorter prompts never share a
/// batch with such prompts (and vice versa).
#[derive(Clone, Debug)]
pub struct CoalescedPrefillPlanner {
    cfg: SchedulerConfig,
    shared_sweep_cap: Option<usize>,
    dense: Option<CoalescedPrefillLimits>,
}

impl CoalescedPrefillPlanner {
    pub fn new(cfg: SchedulerConfig, shared_sweep_cap: Option<usize>) -> Self {
        Self::with_dense(cfg, shared_sweep_cap, None)
    }

    pub fn with_dense(
        cfg: SchedulerConfig,
        shared_sweep_cap: Option<usize>,
        dense: Option<CoalescedPrefillLimits>,
    ) -> Self {
        Self {
            cfg,
            shared_sweep_cap,
            dense,
        }
    }

    /// Allow a single bounded sweep to advance the long neighbour along with
    /// complete short restores, using the ordinary capacity and SRPF planner.
    pub(crate) fn small_joined_resume(&self) -> Self {
        let mut planner = self.clone();
        planner.cfg.short_prefill_first = false;
        planner
    }

    /// The M16 dense coalescing limits in effect (`None`: off).
    pub fn dense_limits(&self) -> Option<CoalescedPrefillLimits> {
        self.dense
    }

    /// Build a coalesced prefill batch using the default idle/decoding budget from `SchedulerConfig`.
    pub fn build_batch(
        &self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
    ) -> Result<Option<PrefillBatchPlan>> {
        let any_decoding = active.iter().any(|s| s.phase == SequencePhase::Decoding);
        let token_budget = if any_decoding {
            self.cfg.prefill_chunk_budget_decoding
        } else {
            self.cfg.prefill_chunk_budget_idle
        };
        self.build_batch_with_budget(backend, hicache, active, token_budget)
    }

    /// Pack `1..=max_coalesced_prompts` active prefilling sequences into one `PrefillBatchPlan`
    /// within `token_budget`, shrinking slices to fit available L1 capacity before deferring.
    pub fn build_batch_with_budget(
        &self,
        backend: &dyn StageBackend,
        hicache: &mut HiCache,
        active: &mut [Sequence],
        token_budget: usize,
    ) -> Result<Option<PrefillBatchPlan>> {
        if token_budget == 0 {
            return Ok(None);
        }

        // 1) Gather ALL active prefilling candidates with remaining tokens > 0.
        //    Tuple: (active_idx, remaining_tokens, seq_id, prefill_skips)
        let mut all_candidates: Vec<(usize, usize, SeqId, usize)> = active
            .iter()
            .enumerate()
            .filter_map(|(idx, seq)| {
                if seq.phase != SequencePhase::Prefilling {
                    return None;
                }
                let rem = seq.remaining_prefill_tokens();
                (rem > 0).then_some((idx, rem, seq.seq_id, seq.prefill_skips))
            })
            .collect();

        if all_candidates.is_empty() {
            return Ok(None);
        }

        let max_prompts = self.cfg.max_coalesced_prompts.max(1);

        // 2) Order candidates according to `srpf_prefill_enabled` (SRPF vs FIFO baseline).
        //    Notice we keep ALL candidates in priority order (never truncating upfront!), so if
        //    an early candidate cannot fit in L1 we can seamlessly try later candidates!
        if self.cfg.srpf_prefill_enabled {
            all_candidates.sort_by_key(|&(_, rem, seq_id, _)| (rem, seq_id));

            // Anti-starvation by actual token service:
            // - Under a `shared_sweep_cap` (solo HIP sweeps), wait until a prompt has been skipped
            //   4 sweeps before overriding SRPF so shorter prompts genuinely complete first instead
            //   of ping-ponging 1:1 with long prompts. Without a cap, promote on the first skip so
            //   even a 1-token quota rotates fairly instead of starving long/old requests forever!
            // - Otherwise, if `len > max_prompts` and the oldest prefiller isn't in the first
            //   `max_prompts` (or `token_budget < max_prompts`), guarantee it a slot!
            let starve_threshold = if self.shared_sweep_cap.is_some() { 4 } else { 1 };
            if let Some((starved_pos, _)) = all_candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| c.3 >= starve_threshold)
                .min_by_key(|(_, c)| (Reverse(c.3), c.2))
            {
                let item = all_candidates.remove(starved_pos);
                all_candidates.insert(0, item);
            } else if all_candidates.len() > max_prompts {
                if let Some((oldest_pos, _)) = all_candidates
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, c)| c.2)
                {
                    if oldest_pos >= max_prompts {
                        let oldest = all_candidates.remove(oldest_pos);
                        // Keep oldest inside the initial `max_prompts` window while preserving
                        // short-first ordering for the remaining slots when `max_prompts > 1`.
                        let insert_at = max_prompts - 1;
                        all_candidates.insert(insert_at, oldest);
                    }
                }
            }
        } else {
            // Deterministic FIFO baseline (oldest `seq_id` first)
            all_candidates.sort_by_key(|&(_, _, seq_id, _)| seq_id);
        }

        // 3) Pack up to `max_prompts` runnable slices within `token_budget`, shrinking slices
        //    on tight L1 capacity before skipping to subsequent candidates!
        //    Coalesced multi-prompt sweeps stay capped at `max_batch_tokens`, whereas a single-leader
        //    sweep (either `len == 1` or `shared_sweep_cap` preventing a second prompt from joining)
        //    may stream up to `prefill_chunk_budget_idle` (e.g. 4096) through PP=2 pipelined prefill.
        let can_coalesce_multiple = all_candidates.len() > 1
            && !self
                .shared_sweep_cap
                .is_some_and(|cap| all_candidates[0].1 > cap);
        let effective_budget = if can_coalesce_multiple || self.cfg.max_batch_tokens < 512 {
            token_budget.min(self.cfg.max_batch_tokens)
        } else {
            token_budget
        };
        let mut remaining_budget = effective_budget;
        let mut seq_indices: Vec<usize> = Vec::with_capacity(max_prompts.min(all_candidates.len()));
        let mut slices = Vec::with_capacity(max_prompts.min(all_candidates.len()));
        let mut seen_batch_cps: HashSet<Vec<PrefixAtom>> = HashSet::new();
        let mut total_tokens = 0usize;
        let mut last_oom: Option<VegaError> = None;
        let blk_toks = TOKENS_PER_BLOCK as usize;
        let mut all_complete = true;
        let mut all_short = true;
        // M16: dense coalescing only while no decoder is active (decoders keep their interleaved
        // single-prompt lane), only for text-only prompts.
        let idle = !active
            .iter()
            .any(|s| s.phase == SequencePhase::Decoding && s.remaining_generation_budget() > 0);
        let dense = self.dense.filter(|_| idle && self.shared_sweep_cap.is_some());
        let dense_member = |seq: &Sequence, len: usize| {
            dense.is_some_and(|d| (d.min_member_tokens..=d.max_member_tokens).contains(&len))
                && seq.image_embeds.is_empty()
                && seq.image_spans_meta.is_empty()
        };
        let mut dense_batch = false;
        let short_first = self.cfg.short_prefill_first
            && self.cfg.srpf_prefill_enabled
            && (!idle || self.cfg.nemo_yield_prefill)
            && !self.cfg.mixed_batch_enabled
            && self.shared_sweep_cap.is_none();

        for (pos, &(idx, rem_prompt, _, _)) in all_candidates.iter().enumerate() {
            if remaining_budget == 0 || slices.len() >= max_prompts {
                break;
            }
            // During decode keep the one-block aggregate limit. With no
            // decoder, let a whole burst of individually short prompts
            // finish before appending a long neighbour. It ages normally.
            let delay_long = if idle {
                all_short && rem_prompt > (2 * blk_toks).max(self.cfg.nemo_yield_tokens)
            } else {
                total_tokens <= blk_toks && rem_prompt > remaining_budget
            };
            if short_first && all_complete && !slices.is_empty() && delay_long {
                continue;
            }
            // Joining a non-empty sweep under a cap: the whole remaining prompt must fit, every
            // slice must complete its prompt, and the total must stay within the cap; otherwise
            // the sweep would leave some member's solo numeric path. Skipped prompts accrue
            // `prefill_skips` and lead a later sweep.
            let shared_cap = if slices.is_empty() {
                None
            } else {
                self.shared_sweep_cap
            };
            if let Some(cap) = shared_cap {
                let dense_join = dense_batch
                    && dense_member(&active[idx], rem_prompt)
                    && dense.is_some_and(|d| total_tokens + rem_prompt <= d.max_batch_tokens);
                if !all_complete
                    || rem_prompt > remaining_budget
                    || (!dense_join && total_tokens + rem_prompt > cap)
                {
                    continue;
                }
            }
            let target_len = if shared_cap.is_some() {
                rem_prompt
            } else if self.cfg.srpf_prefill_enabled
                && !self.shared_sweep_cap.is_some_and(|cap| rem_prompt > cap)
            {
                // Water-fill across the remaining slots up to `max_prompts`
                let remaining_slots = (max_prompts - slices.len()).min(all_candidates.len() - pos);
                let fair_share = remaining_budget.div_ceil(remaining_slots.max(1));
                let raw = rem_prompt.min(fair_share).min(remaining_budget);
                // Block-align non-final chunks (`>= 64` tokens) to 64-token L1 block boundaries
                // to avoid fragmenting partial trailing blocks unnecessarily mid-prefill.
                if raw < rem_prompt && raw >= blk_toks {
                    let start_pos = active[idx].prefill_cursor;
                    let aligned_end = ((start_pos + raw) / blk_toks) * blk_toks;
                    if aligned_end > start_pos {
                        aligned_end - start_pos
                    } else {
                        raw
                    }
                } else {
                    raw
                }
            } else {
                // FIFO greedy fill
                rem_prompt.min(remaining_budget)
            };

            if target_len == 0 {
                continue;
            }

            let start_pos = active[idx].prefill_cursor;
            let mut chosen_len: Option<usize> = None;
            let mut try_len = target_len;

            loop {
                let end_pos = start_pos + try_len;
                match hicache.ensure_sequence_blocks_for_append(
                    backend,
                    &mut active[idx].blocks,
                    start_pos,
                    end_pos,
                ) {
                    Ok(()) => {
                        chosen_len = Some(try_len);
                        break;
                    }
                    Err(VegaError::CapacityExhausted(msg)) => {
                        last_oom = Some(VegaError::CapacityExhausted(msg));
                        if shared_cap.is_some() {
                            // A shrunk shared slice would not complete its prompt.
                            break;
                        }
                        // Shrink-to-fit: first compute the max tokens that fit into currently
                        // owned trailing partial block + currently free L1 blocks!
                        let owned_capacity = active[idx].blocks.len() * blk_toks;
                        let tail_free = owned_capacity.saturating_sub(start_pos);
                        let free_l1_toks = (hicache.l1_free_blocks() as usize) * blk_toks;
                        let max_fit_est = tail_free.saturating_add(free_l1_toks);

                        let next_len = if max_fit_est > 0 && max_fit_est < try_len {
                            max_fit_est
                        } else if tail_free > 0 && tail_free < try_len {
                            tail_free
                        } else if try_len > 1 {
                            // Step down by blocks first, then halve
                            if try_len > blk_toks {
                                (try_len - 1) / blk_toks * blk_toks
                            } else {
                                try_len / 2
                            }
                        } else {
                            0
                        };

                        if next_len == 0 || next_len >= try_len {
                            break;
                        }
                        try_len = next_len;
                    }
                    Err(e) => {
                        // Persistent non-OOM CoW / layout error: fail the offending sequence so
                        // the actor reaps it instead of retrying the same broken plan forever!
                        active[idx].emit_error(format!("prefill block planning error: {e}"));
                        for &prev_idx in &seq_indices {
                            let prev_len = active[prev_idx].prefill_cursor;
                            let _ = hicache
                                .rollback_sequence_blocks(&mut active[prev_idx].blocks, prev_len);
                        }
                        return Err(e);
                    }
                }
            }

            let Some(chunk_len) = chosen_len else {
                continue;
            };

            let seq = &mut active[idx];
            let end_pos = start_pos + chunk_len;
            let compute_final_logits = end_pos == seq.prompt_len();
            // Skip redundant interior/end GDN snapshots for prefixes already cached in HiCache
            // or already scheduled for capture by an earlier sequence in this coalesced batch!
            // When `compute_final_logits` is true, defer exact `end_pos` (`RequestEnd`) snapshot
            // to `commit_prefill_outputs` right AFTER emitting Token 1 so TTFT never blocks on
            // the 113 MiB GDN D2H copy!
            let checkpoints_in_chunk: Vec<usize> = seq
                .planned_checkpoints
                .iter()
                .map(|cp| cp.prefix_len)
                .filter(|&cp| {
                    if cp <= start_pos || cp > end_pos {
                        return false;
                    }
                    if compute_final_logits && cp == end_pos {
                        return false;
                    }
                    let prefix = &seq.atoms[..cp];
                    if hicache.has_exact_checkpoint(prefix) {
                        return false;
                    }
                    seen_batch_cps.insert(prefix.to_vec())
                })
                .collect();

            let slot_id = seq.slot_id.expect("active prefilling sequence owns a slot");
            let page_table = seq.sync_page_table().to_vec();
            let image_embeds: Vec<_> = seq
                .image_embeds
                .iter()
                .filter(|sp| {
                    let s0 = sp.meta.token_offset;
                    let s1 = s0 + sp.meta.token_len();
                    s0 < end_pos && s1 > start_pos
                })
                .cloned()
                .collect();
            slices.push(SeqExecutionSlice {
                seq_id: seq.seq_id,
                slot_id,
                tokens: seq.prompt_tokens[start_pos..end_pos].to_vec(),
                start_pos,
                page_table,
                checkpoint_lengths: checkpoints_in_chunk,
                compute_final_logits,
                image_spans: seq.image_spans_meta.clone(),
                image_embeds,
                park_checkpoint: None,
            });
            if seq_indices.is_empty() {
                dense_batch = chunk_len == rem_prompt && dense_member(&active[idx], rem_prompt);
            }
            seq_indices.push(idx);
            total_tokens += chunk_len;
            remaining_budget -= chunk_len;
            all_complete &= chunk_len == rem_prompt;
            all_short &= chunk_len <= self.cfg.nemo_yield_tokens;
        }

        // 4) Track per-sequence prefill service so starved requests rotate to the front next tick!
        if !seq_indices.is_empty() {
            for &(idx, _, _, _) in &all_candidates {
                if seq_indices.contains(&idx) {
                    active[idx].prefill_skips = 0;
                } else {
                    active[idx].prefill_skips = active[idx].prefill_skips.saturating_add(1);
                }
            }
        }

        if slices.is_empty() {
            if let Some(oom) = last_oom {
                return Err(oom);
            }
            Ok(None)
        } else {
            Ok(Some(PrefillBatchPlan {
                seq_indices,
                slices,
                total_tokens,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use tokio::sync::mpsc;
    use vegart_cache::{HiCache, HiCacheConfig, L2RamConfig};
    use vegart_core::sampling::SamplingParams;
    use vegart_core::{ReqId, SlotId, TokenId};
    use vegart_hip::{MockBackendConfig, MockStageBackend};

    use super::*;
    use crate::sequence::InferenceRequest;

    fn mk_prefill_seq(id: u64, slot: u16, prompt_len: usize) -> Sequence {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut seq = Sequence::from_request(
            SeqId::new(id),
            InferenceRequest {
                req_id: ReqId(id),
                prompt_tokens: (0..prompt_len as u32)
                    .map(|i| TokenId::new((i + 1) % 200))
                    .collect(),
                image_spans: vec![],
                image_embeds: vec![],
                message_boundaries: vec![],
                sampling: SamplingParams::greedy(4),
                eos_token_ids: vec![],
                grammar: None,
                has_images: false,
                starts_in_thinking: false,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                event_tx: tx,
            },
        );
        seq.slot_id = Some(SlotId::new(slot));
        seq.phase = SequencePhase::Prefilling;
        seq
    }

    #[test]
    fn idle_burst_checks_each_member_and_preserves_a_medium_leader() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let planner = CoalescedPrefillPlanner::new(SchedulerConfig {
            short_prefill_first: true,
            nemo_yield_prefill: true,
            ..SchedulerConfig::default()
        }, None);
        for (size, expected) in [(31, 7), (64, 7), (65, 8)] {
            let mut active = vec![mk_prefill_seq(1, 0, 512)];
            active.extend((1..=7).map(|i| mk_prefill_seq(i + 1, i as u16, size)));
            let mut cache = HiCache::new(HiCacheConfig {
                l1_block_capacity: 128, ..HiCacheConfig::default()
            }).unwrap();
            let plan = planner.build_batch_with_budget(&backend, &mut cache, &mut active, 2048)
                .unwrap().unwrap();
            assert_eq!(plan.slices.len(), expected);
            assert_eq!(active[0].prefill_skips, usize::from(size <= 64));
        }
    }

    #[test]
    fn idle_limit_applies_per_remaining_prompt_and_preserves_aging() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        for (limit, size, count) in [(64, 107, 2), (128, 128, 1), (128, 129, 2), (256, 200, 1)] {
            let mut cache = HiCache::new(HiCacheConfig {
                l1_block_capacity: 128, ..HiCacheConfig::default()
            }).unwrap();
            let planner = CoalescedPrefillPlanner::new(SchedulerConfig {
                short_prefill_first: true,
                nemo_yield_prefill: true,
                nemo_yield_tokens: limit,
                ..SchedulerConfig::default()
            }, None);
            let mut active = vec![mk_prefill_seq(1, 0, 900), mk_prefill_seq(2, 1, size)];
            let plan = planner.build_batch_with_budget(&backend, &mut cache, &mut active, 2048)
                .unwrap().unwrap();
            assert_eq!(plan.slices.len(), count);
            assert_eq!(active[0].prefill_skips, usize::from(count == 1));
        }
    }

    #[test]
    fn idle_short_batch_gets_logits_before_a_long_neighbour_even_if_both_fit() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        for (enabled, neighbour, count) in [(true, 293, 2), (false, 293, 3), (true, 128, 3)] {
            let mut cache = HiCache::new(HiCacheConfig {
                l1_block_capacity: 128, ..HiCacheConfig::default()
            }).unwrap();
            let planner = CoalescedPrefillPlanner::new(SchedulerConfig {
                short_prefill_first: true,
                nemo_yield_prefill: enabled,
                ..SchedulerConfig::default()
            }, None);
            let mut active = vec![mk_prefill_seq(1, 0, neighbour), mk_prefill_seq(2, 1, 20),
                                  mk_prefill_seq(3, 2, 44)];
            let plan = planner.build_batch_with_budget(&backend, &mut cache, &mut active, 2048)
                .unwrap().unwrap();
            assert_eq!(plan.slices.len(), count);
            if count == 2 {
                assert_eq!(active[0].prefill_skips, 1);
                let next = planner.build_batch_with_budget(&backend, &mut cache, &mut active, 2048)
                    .unwrap().unwrap();
                assert_eq!(next.seq_indices[0], 0);
            }
        }
    }

    #[test]
    fn bounded_joined_resume_keeps_short_completion_and_advances_long_neighbor() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let planner = CoalescedPrefillPlanner::new(SchedulerConfig {
            short_prefill_first: true,
            nemo_yield_prefill: true,
            ..SchedulerConfig::default()
        }, None);
        for (joined, expected) in [(false, 1), (true, 2)] {
            let mut active = vec![mk_prefill_seq(1, 0, 900), mk_prefill_seq(2, 1, 8)];
            let mut cache = HiCache::new(HiCacheConfig {
                l1_block_capacity: 128, ..HiCacheConfig::default()
            }).unwrap();
            let test_planner = if joined { planner.small_joined_resume() } else { planner.clone() };
            let plan = test_planner.build_batch_with_budget(&backend, &mut cache, &mut active, 128)
                .unwrap().unwrap();
            assert_eq!(plan.slices.len(), expected);
            assert_eq!(plan.seq_indices[0], 1);
            assert!(plan.slices[0].compute_final_logits);
            if joined {
                assert_eq!(plan.seq_indices[1], 0);
                assert!(plan.slices[1].tokens.len() >= 64 && !plan.slices[1].compute_final_logits);
            }
            assert!(plan.total_tokens <= 128);
        }
    }

    #[test]
    fn short_first_coalesces_completions_then_serves_the_skipped_long_prompt() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let mut cache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 128,
            ..HiCacheConfig::default()
        }).unwrap();
        let planner = CoalescedPrefillPlanner::new(SchedulerConfig {
            short_prefill_first: true,
            ..SchedulerConfig::default()
        }, None);
        let mut decoder = mk_prefill_seq(4, 3, 10);
        decoder.phase = SequencePhase::Decoding;
        let mut active = vec![mk_prefill_seq(1, 0, 2048), mk_prefill_seq(2, 1, 20),
                              mk_prefill_seq(3, 2, 24), decoder];
        let plan = planner.build_batch_with_budget(&backend, &mut cache, &mut active, 128)
            .unwrap().unwrap();
        assert_eq!(plan.seq_indices, [1, 2]);
        assert_eq!(plan.total_tokens, 44);
        assert_eq!(active[0].prefill_skips, 1);
        assert!(plan.slices.iter().all(|s| s.compute_final_logits));
        let next = planner.build_batch_with_budget(&backend, &mut cache, &mut active, 128)
            .unwrap().unwrap();
        assert_eq!(next.seq_indices[0], 0);
        assert_eq!(active[0].prefill_skips, 0);
    }

    #[test]
    fn fair_share_srpf_finishes_short_prompt_in_one_sweep_alongside_long_prompt() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let mut hicache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 128,
            l2: L2RamConfig::default(),
            ..HiCacheConfig::default()
        })
        .unwrap();

        let planner = CoalescedPrefillPlanner::new(
            SchedulerConfig {
                srpf_prefill_enabled: true,
                ..SchedulerConfig::default()
            },
            None,
        );
        // Seq 1 has 2,000 tokens (arrived first!), Seq 2 has 120 tokens (arrived second!).
        // With budget=480, Seq 2 finishes all 120 tokens in sweep 1 while Seq 1 gets block-aligned 320!
        let mut active = vec![mk_prefill_seq(1, 0, 2000), mk_prefill_seq(2, 1, 120)];

        let plan = planner
            .build_batch_with_budget(&backend, &mut hicache, &mut active, 480)
            .unwrap()
            .expect("non-empty plan");

        assert_eq!(plan.slices.len(), 2);
        // Short prompt comes first and finishes completely (`compute_final_logits = true`)
        assert_eq!(plan.slices[0].seq_id, SeqId::new(2));
        assert_eq!(plan.slices[0].tokens.len(), 120);
        assert!(plan.slices[0].compute_final_logits);
        // Long prompt gets block-aligned 320 tokens (5 * 64) in the same sweep
        assert_eq!(plan.slices[1].seq_id, SeqId::new(1));
        assert_eq!(plan.slices[1].tokens.len(), 320);
        assert!(!plan.slices[1].compute_final_logits);
    }

    #[test]
    fn srpf_rotates_starved_oldest_prompt_even_under_one_token_quota() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let mut hicache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 128,
            l2: L2RamConfig::default(),
            ..HiCacheConfig::default()
        })
        .unwrap();

        let cfg = SchedulerConfig {
            srpf_prefill_enabled: true,
            max_coalesced_prompts: 2,
            ..SchedulerConfig::default()
        };
        let planner = CoalescedPrefillPlanner::new(cfg, None);
        let mut active = vec![
            mk_prefill_seq(1, 0, 2000),
            mk_prefill_seq(2, 1, 100),
            mk_prefill_seq(3, 2, 110),
        ];

        // Tick 1 with 1-token quota: shortest (Seq 2) gets 1 token; Seq 1 & Seq 3 record skip=1
        let p1 = planner
            .build_batch_with_budget(&backend, &mut hicache, &mut active, 1)
            .unwrap()
            .unwrap();
        assert_eq!(p1.slices[0].seq_id, SeqId::new(2));
        active[1].prefill_cursor += 1;

        // Tick 2 with 1-token quota: oldest starved prompt (Seq 1) MUST be promoted and served!
        let p2 = planner
            .build_batch_with_budget(&backend, &mut hicache, &mut active, 1)
            .unwrap()
            .unwrap();
        assert_eq!(p2.slices[0].seq_id, SeqId::new(1));
    }

    #[test]
    fn fifo_baseline_mode_fills_oldest_prompt_first() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let mut hicache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 128,
            l2: L2RamConfig::default(),
            ..HiCacheConfig::default()
        })
        .unwrap();

        let planner = CoalescedPrefillPlanner::new(
            SchedulerConfig {
                srpf_prefill_enabled: false,
                ..SchedulerConfig::default()
            },
            None,
        );
        let mut active = vec![mk_prefill_seq(1, 0, 2000), mk_prefill_seq(2, 1, 120)];
        let plan = planner
            .build_batch_with_budget(&backend, &mut hicache, &mut active, 480)
            .unwrap()
            .unwrap();
        assert_eq!(plan.slices.len(), 1);
        assert_eq!(plan.slices[0].seq_id, SeqId::new(1));
        assert_eq!(plan.slices[0].tokens.len(), 480);
    }

    #[test]
    fn shared_sweep_cap_keeps_every_coalesced_slice_on_its_solo_path() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let mut hicache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 128,
            l2: L2RamConfig::default(),
            ..HiCacheConfig::default()
        })
        .unwrap();
        for srpf in [true, false] {
            let planner = CoalescedPrefillPlanner::new(
                SchedulerConfig {
                    srpf_prefill_enabled: srpf,
                    ..SchedulerConfig::default()
                },
                Some(63),
            );

            // Four 19-token prompts: 4 * 19 = 76 would cross the cap; only three share a sweep.
            let mut active: Vec<_> = (1..=4).map(|i| mk_prefill_seq(i, i as u16, 19)).collect();
            let plan = planner
                .build_batch_with_budget(&backend, &mut hicache, &mut active, 2048)
                .unwrap()
                .unwrap();
            assert_eq!(plan.slices.len(), 3);
            assert_eq!(plan.total_tokens, 57);
            assert!(plan.slices.iter().all(|s| s.compute_final_logits));

            // A prompt over the cap, or one only partially served, never shares its sweep.
            let mut active = vec![
                mk_prefill_seq(1, 0, 2000),
                mk_prefill_seq(2, 1, 120),
                mk_prefill_seq(3, 2, 10),
            ];
            let plan = planner
                .build_batch_with_budget(&backend, &mut hicache, &mut active, 480)
                .unwrap()
                .unwrap();
            assert_eq!(plan.slices.len(), 1, "srpf={srpf}");
            let lead = &plan.slices[0];
            if srpf {
                // Shortest first: the 10-token prompt completes; 120 > cap and 2000 is partial.
                assert_eq!((lead.seq_id, lead.tokens.len()), (SeqId::new(3), 10));
            } else {
                assert_eq!((lead.seq_id, lead.tokens.len()), (SeqId::new(1), 480));
            }
        }
    }

    #[test]
    fn srpf_under_shared_cap_finishes_short_prompt_with_full_idle_budget_and_prevents_starvation() {
        let backend = MockStageBackend::new(MockBackendConfig::default()).unwrap();
        let mut hicache = HiCache::new(HiCacheConfig {
            l1_block_capacity: 512,
            l2: L2RamConfig::default(),
            ..HiCacheConfig::default()
        })
        .unwrap();

        let planner = CoalescedPrefillPlanner::new(
            SchedulerConfig {
                srpf_prefill_enabled: true,
                max_batch_tokens: 2048,
                prefill_chunk_budget_idle: 4096,
                ..SchedulerConfig::default()
            },
            Some(63),
        );

        let mut active = vec![mk_prefill_seq(1, 0, 17000), mk_prefill_seq(2, 1, 7600)];

        // Sweep 1: shorter prompt (Seq 2) leads and uses full 4096 idle budget (NOT clamped to 2048!).
        let p1 = planner
            .build_batch_with_budget(&backend, &mut hicache, &mut active, 4096)
            .unwrap()
            .unwrap();
        assert_eq!(p1.slices.len(), 1);
        assert_eq!((p1.slices[0].seq_id, p1.slices[0].tokens.len()), (SeqId::new(2), 4096));
        active[1].prefill_cursor += 4096;
        assert_eq!(active[0].prefill_skips, 1);

        // Sweep 2: Seq 1 has only 1 skip (< 4 threshold), so Seq 2 finishes completely instead of ping-ponging!
        let p2 = planner
            .build_batch_with_budget(&backend, &mut hicache, &mut active, 4096)
            .unwrap()
            .unwrap();
        assert_eq!(p2.slices.len(), 1);
        assert_eq!((p2.slices[0].seq_id, p2.slices[0].tokens.len()), (SeqId::new(2), 3504));
        assert!(p2.slices[0].compute_final_logits);
        active[1].prefill_cursor += 3504;
        assert_eq!(active[0].prefill_skips, 2);

        // Once a long prompt has been skipped 4 times, anti-starvation promotes it ahead of shorter newcomers.
        active.push(mk_prefill_seq(3, 2, 1000));
        active[0].prefill_skips = 4;
        let p3 = planner
            .build_batch_with_budget(&backend, &mut hicache, &mut active, 4096)
            .unwrap()
            .unwrap();
        assert_eq!((p3.slices[0].seq_id, p3.slices[0].tokens.len()), (SeqId::new(1), 4096));
    }
}
