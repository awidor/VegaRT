//! Adaptive native MTP cost feedback. The whole decode group owns the time
//! and energy sample because both GPUs and verification rows are shared.
use std::collections::BTreeMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vegart_core::SeqId;

use crate::board_energy::{EnergyDelta, EnergyPoint};

const MAX_DEPTH: usize = 3;
const WARMUP_WINDOWS: usize = 2;
const PROBE_PERIOD: usize = 16;
const MIN_ENERGY_SAMPLES: u64 = 3;
const MIN_ENERGY_US: u64 = 100_000;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NanoMtpDepthCosts {
    pub windows: u64,
    pub committed_tokens: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub wall_us: u64,
    /// Successful finalization, including token staging and publication.
    pub commit_us: u64,
    /// Successful finalization of rejected windows, including KV rollback.
    pub rollback_us: u64,
    /// Board-energy estimates pooled across stable decode windows only.
    pub energy_blocks: u64,
    pub energy_tokens: u64,
    pub energy_us: u64,
    pub energy_samples: u64,
    pub energy_microjoules: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NanoMtpWidthCosts {
    pub depths: [NanoMtpDepthCosts; MAX_DEPTH + 1],
    /// A mixture of actual draft depths or verified grammar jumps.
    pub mixed: NanoMtpDepthCosts,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NanoMtpCostStats {
    pub by_width: BTreeMap<usize, NanoMtpWidthCosts>,
    pub policy_windows: u64,
    pub probe_windows: u64,
    /// Extended probes only for depths whose measured wall costs are close.
    pub energy_probe_windows: u64,
    /// A valid energy estimate selected a depth other than the fastest one.
    pub energy_preference_windows: u64,
    pub energy_meter_available: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Choice {
    pub depth: usize,
    pub probe: bool,
    pub energy_probe: bool,
    pub energy_preference: bool,
}

#[derive(Debug)]
pub(crate) struct CostWindow {
    pub started: Instant,
    pub width: usize,
    pub choice: Option<Choice>,
    pub energy_start: Option<EnergyPoint>,
    pub vision_epoch: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Estimate {
    windows: usize,
    wall_us: f64,
    committed: f64,
    energy: Option<(f64, f64)>,
    energy_probes: u8,
}

impl Estimate {
    fn us_per_token(self) -> f64 {
        self.wall_us / self.committed.max(1.0)
    }

    fn joules_per_token(self) -> Option<f64> {
        self.energy.map(|(joules, tokens)| joules / tokens)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EnergyBlock {
    pub tokens: u64,
    pub elapsed_us: u64,
    pub samples: u64,
    pub joules: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Observation {
    pub width: usize,
    pub depth: Option<usize>,
    pub committed: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub wall_us: u64,
    pub commit_us: u64,
    pub rollback_us: u64,
}

impl NanoMtpCostStats {
    pub(crate) fn record(&mut self, o: Observation, choice: Option<Choice>, energy: Option<EnergyBlock>) {
        let width = self.by_width.entry(o.width).or_default();
        let costs = match o.depth {
            Some(depth) if depth <= MAX_DEPTH => &mut width.depths[depth],
            _ => &mut width.mixed,
        };
        costs.windows += 1;
        costs.committed_tokens += o.committed as u64;
        costs.drafted_tokens += o.drafted as u64;
        costs.accepted_tokens += o.accepted as u64;
        costs.wall_us += o.wall_us;
        costs.commit_us += o.commit_us;
        costs.rollback_us += o.rollback_us;
        if let Some(choice) = choice {
            self.policy_windows += 1;
            self.probe_windows += u64::from(choice.probe);
            self.energy_probe_windows += u64::from(choice.energy_probe);
            self.energy_preference_windows += u64::from(choice.energy_preference);
        }
        if let Some(energy) = energy {
            costs.energy_blocks += 1;
            costs.energy_tokens += energy.tokens;
            costs.energy_us += energy.elapsed_us;
            costs.energy_samples += energy.samples;
            costs.energy_microjoules += (energy.joules * 1e6).round() as u64;
        }
    }
}

/// Estimates remain local to the same set of decoding requests and maximum
/// depth. A change of load starts a fresh comparison. Short exploration
/// probes establish direct and speculative costs, while periodic probes
/// track changes in acceptance during longer responses.
#[derive(Debug, Default)]
pub(crate) struct NanoCostPolicy {
    group: Vec<SeqId>,
    cap: usize,
    other_work: bool,
    estimates: [Estimate; MAX_DEPTH + 1],
    selected: usize,
    probe: bool,
    energy_probe: bool,
    energy_preference: bool,
    energy_context: bool,
    hold: usize,
    since_probe: usize,
    next_probe: usize,
    energy_block: EnergyBlock,
    energy_depth: Option<usize>,
}

impl NanoCostPolicy {
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    pub(crate) fn reset_energy(&mut self) {
        self.energy_block = EnergyBlock::default();
        self.energy_depth = None;
    }

    pub(crate) fn reject(&mut self) {
        self.hold = 0;
        self.reset_energy();
    }

    pub(crate) fn choose(
        &mut self, group: &[SeqId], cap: usize, high_acceptance: bool,
        other_work: bool, energy_possible: bool, remaining: usize,
    ) -> Choice {
        let cap = cap.min(MAX_DEPTH);
        if self.group.as_slice() != group || self.cap != cap || self.other_work != other_work {
            self.reset();
            self.group.extend_from_slice(group);
            self.cap = cap;
            self.other_work = other_work;
        }
        if self.energy_context != energy_possible {
            self.energy_context = energy_possible;
            self.hold = 0;
            self.reset_energy();
        }
        if self.hold == 0 {
            let choice = self.next_choice(high_acceptance, energy_possible, remaining);
            self.selected = choice.depth;
            self.probe = choice.probe;
            self.energy_probe = choice.energy_probe;
            self.energy_preference = choice.energy_preference;
            if choice.probe {
                self.since_probe = 0;
            }
            // Longer exploration windows can collect real board-energy
            // samples. Avoid paying that cost near the end of a request.
            self.hold = if choice.energy_probe {
                12
            } else if choice.probe {
                WARMUP_WINDOWS
            } else {
                4
            };
        }
        Choice { depth: self.selected, probe: self.probe, energy_probe: self.energy_probe,
            energy_preference: self.energy_preference }
    }

    fn next_choice(&mut self, high_acceptance: bool, use_energy: bool, remaining: usize) -> Choice {
        let probe = |depth| Choice { depth, probe: true, energy_probe: false, energy_preference: false };
        if self.estimates[0].windows < WARMUP_WINDOWS {
            return probe(0);
        }
        let first = if self.group.len() >= 4 { 1.min(self.cap) } else { self.cap };
        if self.estimates[first].windows < WARMUP_WINDOWS {
            return probe(first);
        }
        // At high load, try a shallow window before wider proposals. The
        // established cutoff remains independent of this experimental policy.
        let may_expand = self.group.len() < 4 || (high_acceptance
            && self.estimates[first].us_per_token() <= 1.05 * self.estimates[0].us_per_token());
        if may_expand && self.estimates[self.cap].windows < WARMUP_WINDOWS {
            return probe(self.cap);
        }
        // Highly predictable continuations can exploit a clearly faster
        // maximal window without probing every intermediate depth first.
        let convincing_max = high_acceptance && self.estimates[self.cap].windows > 0
            && self.estimates[self.cap].us_per_token() <= 0.90 * self.estimates[0].us_per_token();
        if may_expand && !convincing_max {
            if let Some(depth) = (1..self.cap).find(|&d| self.estimates[d].windows < WARMUP_WINDOWS) {
                return probe(depth);
            }
        }
        // Spend extra measurement windows only when the time comparison is
        // close enough that energy could change the choice. A failed or
        // undersampled extended probe is attempted only once per depth.
        if use_energy && remaining >= 128 {
            let fastest = self.fastest();
            let limit = self.estimates[fastest].us_per_token() * 1.05;
            let comparable = |arm: &Estimate| arm.windows >= WARMUP_WINDOWS && arm.us_per_token() <= limit;
            if self.estimates.iter().take(self.cap + 1).filter(|arm| comparable(arm)).count() > 1 {
                if let Some(depth) = self.estimates.iter().take(self.cap + 1).position(|arm| {
                    comparable(arm) && arm.energy.is_none() && arm.energy_probes == 0
                }) {
                    self.estimates[depth].energy_probes += 1;
                    return Choice { depth, probe: true, energy_probe: true, energy_preference: false };
                }
            }
        }
        if self.since_probe >= PROBE_PERIOD {
            let mut depth = self.next_probe % (self.cap + 1);
            if self.cap > 0 && depth == self.selected {
                depth = (depth + 1) % (self.cap + 1);
            }
            self.next_probe = (depth + 1) % (self.cap + 1);
            return probe(depth);
        }
        let (depth, energy_preference) = self.best(use_energy);
        Choice { depth, probe: false, energy_probe: false, energy_preference }
    }

    fn fastest(&self) -> usize {
        let mut fastest = 0;
        for (depth, arm) in self.estimates.iter().copied().enumerate().take(self.cap + 1).skip(1) {
            if arm.windows > 0 && arm.us_per_token() < self.estimates[fastest].us_per_token() {
                fastest = depth;
            }
        }
        fastest
    }

    fn best(&self, use_energy: bool) -> (usize, bool) {
        let fastest = self.fastest();
        let time_limit = self.estimates[fastest].us_per_token() * 1.05;
        let mut chosen = fastest;
        // A lower-energy option may be selected within 5% of the best observed
        // wall cost. Require comparable energy estimates and a 5% saving to
        // avoid switching solely on measurement noise.
        if let Some(mut best_energy) = self.estimates[fastest].joules_per_token().filter(|_| use_energy) {
            for (depth, arm) in self.estimates.iter().copied().enumerate().take(self.cap + 1) {
                if let Some(j) = arm.joules_per_token()
                    && arm.us_per_token() <= time_limit && j < best_energy * 0.95
                {
                    chosen = depth;
                    best_energy = j;
                }
            }
        }
        (chosen, chosen != fastest)
    }

    pub(crate) fn observe(
        &mut self, choice: Choice, committed: usize, elapsed_us: u64,
        energy: Option<EnergyDelta>,
    ) -> Option<EnergyBlock> {
        if choice.depth != self.selected || committed == 0 || elapsed_us == 0 {
            self.reject();
            return None;
        }
        let arm = &mut self.estimates[choice.depth];
        if arm.windows == 0 {
            arm.wall_us = elapsed_us as f64;
            arm.committed = committed as f64;
        } else {
            arm.wall_us = 0.75 * arm.wall_us + 0.25 * elapsed_us as f64;
            arm.committed = 0.75 * arm.committed + 0.25 * committed as f64;
        }
        arm.windows += 1;
        self.hold = self.hold.saturating_sub(1);
        if !choice.probe {
            self.since_probe += 1;
        }
        let Some(delta) = energy else {
            self.reset_energy();
            return None;
        };
        if self.energy_depth != Some(choice.depth) {
            self.reset_energy();
            self.energy_depth = Some(choice.depth);
        }
        let block = &mut self.energy_block;
        block.tokens += committed as u64;
        block.elapsed_us += elapsed_us;
        block.samples += delta.samples;
        block.joules += delta.joules;
        if block.elapsed_us < MIN_ENERGY_US || block.samples < MIN_ENERGY_SAMPLES {
            return None;
        }
        let block = std::mem::take(block);
        let current = block.joules / block.tokens as f64;
        if current > 0.0 && current.is_finite() {
            let estimate = &mut self.estimates[choice.depth].energy;
            let tokens = block.tokens as f64;
            *estimate = Some(estimate.map_or((block.joules, tokens), |(joules, old_tokens)| {
                (0.75 * joules + 0.25 * block.joules, 0.75 * old_tokens + 0.25 * tokens)
            }));
            Some(block)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choose(p: &mut NanoCostPolicy, high: bool) -> Choice {
        p.choose(&[SeqId(1)], 3, high, false, false, 96)
    }

    fn two(p: &mut NanoCostPolicy, choice: Choice, us: u64, confirmed: usize) {
        for _ in 0..2 {
            p.observe(choice, confirmed, us, None);
        }
    }

    #[test]
    fn probes_per_depth_and_preserves_a_fast_maximum() {
        let mut p = NanoCostPolicy::default();
        let direct = choose(&mut p, false);
        assert_eq!(direct.depth, 0);
        two(&mut p, direct, 12_000, 1);
        let max = choose(&mut p, false);
        assert_eq!(max.depth, 3);
        two(&mut p, max, 18_000, 4);
        let best = choose(&mut p, true);
        assert_eq!(best.depth, 3);
        assert!(!best.probe);
        assert_eq!(p.choose(&[SeqId(1)], 3, true, true, false, 96).depth, 0);
        assert_eq!(p.choose(&[SeqId(1), SeqId(2)], 3, true, false, false, 96).depth, 0);
    }

    #[test]
    fn poor_acceptance_compares_each_depth_and_reprobes() {
        let mut p = NanoCostPolicy::default();
        for (depth, us, confirmed) in [(0, 12_000, 1), (3, 25_000, 1), (1, 16_000, 2), (2, 20_000, 2)] {
            let choice = choose(&mut p, false);
            assert_eq!(choice.depth, depth);
            two(&mut p, choice, us, confirmed);
        }
        let choice = choose(&mut p, false);
        assert_eq!(choice.depth, 1);
        for _ in 0..16 {
            let c = choose(&mut p, false);
            assert_eq!(c.depth, 1);
            p.observe(c, 2, 16_000, None);
        }
        assert!(choose(&mut p, false).probe);
    }

    #[test]
    fn high_load_starts_with_one_proposal_and_keeps_bad_windows_shallow() {
        let mut p = NanoCostPolicy::default();
        let group = [SeqId(1), SeqId(2), SeqId(3), SeqId(4)];
        let direct = p.choose(&group, 3, false, false, false, 96);
        assert_eq!(direct.depth, 0);
        two(&mut p, direct, 20_000, 4);
        let shallow = p.choose(&group, 3, false, false, false, 96);
        assert_eq!(shallow.depth, 1);
        two(&mut p, shallow, 28_000, 4);
        let best = p.choose(&group, 3, false, false, false, 96);
        assert_eq!(best.depth, 0);
        assert!(!best.probe);
    }

    #[test]
    fn accounting_uses_confirmed_tokens_and_finalization_cost() {
        let mut stats = NanoMtpCostStats::default();
        stats.record(Observation {
            width: 3, depth: Some(2), committed: 5, drafted: 6, accepted: 2,
            wall_us: 25_000, commit_us: 400, rollback_us: 5_200,
        }, Some(Choice { depth: 2, probe: false, energy_probe: false, energy_preference: true }), None);
        let costs = &stats.by_width[&3].depths[2];
        assert_eq!((costs.committed_tokens, costs.accepted_tokens), (5, 2));
        assert_eq!((costs.commit_us, costs.rollback_us), (400, 5_200));
        assert_eq!(stats.energy_preference_windows, 1);
        assert_eq!(costs.energy_blocks, 0);
    }

    #[test]
    fn extended_energy_probes_only_when_time_is_close() {
        let mut p = NanoCostPolicy::default();
        let group = [SeqId(1)];
        let direct = p.choose(&group, 1, false, false, true, 384);
        assert!(!direct.energy_probe);
        two(&mut p, direct, 20_000, 1);
        let shallow = p.choose(&group, 1, false, false, true, 384);
        assert!(!shallow.energy_probe);
        two(&mut p, shallow, 20_500, 1);
        let energy = p.choose(&group, 1, false, false, true, 384);
        assert!(energy.energy_probe);
        assert_eq!(p.hold, 12);
    }

    #[test]
    fn energy_requires_stable_windows_and_near_neutral_time() {
        let mut p = NanoCostPolicy::default();
        let c = p.choose(&[SeqId(1)], 2, false, false, true, 384);
        for _ in 0..2 {
            assert!(p.observe(c, 2, 40_000, Some(EnergyDelta { joules: 4.0, samples: 1 })).is_none());
        }
        let block = p.observe(c, 2, 40_000, Some(EnergyDelta { joules: 4.0, samples: 1 })).unwrap();
        assert_eq!(block.tokens, 6);
        assert_eq!(p.estimates[0].joules_per_token(), Some(2.0));
        p.estimates[1] = Estimate { windows: 5, wall_us: 20_500.0, committed: 1.0, energy: Some((1.7, 1.0)), energy_probes: 0 };
        p.estimates[2] = Estimate { windows: 5, wall_us: 23_000.0, committed: 1.0, energy: Some((1.0, 1.0)), energy_probes: 0 };
        assert_eq!(p.best(false), (0, false));
        assert_eq!(p.best(true), (1, true));
        p.reset_energy();
        assert!(p.observe(c, 1, 100_000, Some(EnergyDelta { joules: 10.0, samples: 1 })).is_none());
        p.observe(c, 1, 100_000, None);
        assert!(p.observe(c, 1, 100_000, Some(EnergyDelta { joules: 10.0, samples: 1 })).is_none());
    }
}
