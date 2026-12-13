use std::collections::HashMap;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::ids::TokenId;

/// Per-request sampling and generation parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    /// Internal single-token reads. Return these entries in request order in
    /// `top_logprobs` without masking the vocabulary or changing the sampled token.
    #[serde(skip)]
    pub logprob_token_ids: Vec<TokenId>,
    pub logit_bias: HashMap<u32, f32>,
    /// Optional token-ID allowlist: masks every token outside this set to `-inf` (renormalizing
    /// `log_softmax` over the allowed set) and returns logprobs for all allowed tokens when
    /// `logprobs` is enabled.
    pub allowed_token_ids: Vec<u32>,
    pub stop_sequences: Vec<String>,
    pub stop_token_ids: Vec<TokenId>,
    pub ignore_eos: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            logprobs: false,
            top_logprobs: 0,
            logprob_token_ids: Vec::new(),
            logit_bias: HashMap::new(),
            allowed_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            stop_token_ids: Vec::new(),
            ignore_eos: false,
        }
    }
}

/// Seed used when no request seed reaches a sampler (tests and internal callers only: requests get
/// [`SamplingParams::resolve_seed`] when they become sequences).
pub const FALLBACK_SAMPLING_SEED: u64 = 0x5EED_CAFE_BEEF_9060;

/// SplitMix64 finalizer (a bijection on `u64`).
const fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A fresh 64-bit sampling seed for a request that did not set one.
///
/// SplitMix64 over a process-wide atomic counter whose start is drawn once from OS entropy:
/// consecutive calls never repeat a seed within a process, and different processes start at
/// unrelated points.
pub fn fresh_request_seed() -> u64 {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    static COUNTER: OnceLock<AtomicU64> = OnceLock::new();
    let counter = COUNTER.get_or_init(|| {
        let mut bytes = [0u8; 8];
        let start = match rand::rngs::OsRng.try_fill(&mut bytes[..]) {
            Ok(()) => u64::from_le_bytes(bytes),
            Err(_) => {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ u64::from(std::process::id()).rotate_left(32)
            }
        };
        AtomicU64::new(start)
    });
    splitmix64(counter.fetch_add(GOLDEN_GAMMA, Ordering::Relaxed))
}

impl SamplingParams {
    /// Fill in a fresh random seed when the request did not set one (an explicit seed is kept
    /// bit-for-bit) and return the seed every sampler of this request uses.
    pub fn resolve_seed(&mut self) -> u64 {
        *self.seed.get_or_insert_with(fresh_request_seed)
    }

    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            temperature: 0.0,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.temperature < 0.0 || !self.temperature.is_finite() {
            return Err(VegaError::InvalidRequest(format!(
                "temperature must be finite and >= 0, got {}",
                self.temperature
            )));
        }
        if !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err(VegaError::InvalidRequest(format!(
                "top_p must be in (0, 1], got {}",
                self.top_p
            )));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(VegaError::InvalidRequest(format!(
                "min_p must be in [0, 1], got {}",
                self.min_p
            )));
        }
        if self.repetition_penalty <= 0.0 || !self.repetition_penalty.is_finite() {
            return Err(VegaError::InvalidRequest(format!(
                "repetition_penalty must be finite and > 0, got {}",
                self.repetition_penalty
            )));
        }
        if !self.logprob_token_ids.is_empty()
            && (self.max_tokens != 1 || !self.logprobs || self.top_logprobs != 0
                || !self.allowed_token_ids.is_empty())
        {
            return Err(VegaError::InvalidRequest(
                "targeted logprobs require a single token, logprobs enabled and no top list or allowlist".into(),
            ));
        }
        if self.top_logprobs > 20 {
            return Err(VegaError::InvalidRequest(format!(
                "top_logprobs={} exceeds maximum 20",
                self.top_logprobs
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0 || self.top_k == 1
    }
}

/// Exact FP64 log-probability entry for a single token.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token_id: TokenId,
    pub logprob: f64,
    pub prob: f64,
}

/// Sampled token output accompanied by optional exact FP64 logprobs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampledToken {
    pub token_id: TokenId,
    pub logprob: f64,
    pub top_logprobs: Vec<TokenLogprob>,
}

/// Packed vocab bitmask (`1` = allowed, `0` = masked to `-inf`) produced by `llguidance` or tests.
#[derive(Clone, Debug)]
pub struct GrammarBitmask {
    pub vocab_size: usize,
    /// `ceil(vocab_size / 32)` u32 words (LSB = lowest token index in word).
    pub words: Vec<u32>,
}

impl GrammarBitmask {
    pub fn allow_all(vocab_size: usize) -> Self {
        let n_words = vocab_size.div_ceil(32);
        let mut words = vec![u32::MAX; n_words];
        let rem = vocab_size % 32;
        if rem != 0 {
            if let Some(last) = words.last_mut() {
                *last = (1u32 << rem) - 1;
            }
        }
        Self { vocab_size, words }
    }

    pub fn from_allowed_tokens(vocab_size: usize, allowed: &[TokenId]) -> Self {
        let n_words = vocab_size.div_ceil(32);
        let mut words = vec![0u32; n_words];
        for &tok in allowed {
            let idx = tok.as_usize();
            if idx < vocab_size {
                words[idx / 32] |= 1u32 << (idx % 32);
            }
        }
        Self { vocab_size, words }
    }

    #[inline]
    pub fn is_allowed(&self, token_id: usize) -> bool {
        if token_id >= self.vocab_size {
            return false;
        }
        (self.words[token_id / 32] & (1u32 << (token_id % 32))) != 0
    }

    #[inline]
    pub fn clear_token(&mut self, token: TokenId) {
        let idx = token.as_usize();
        if idx < self.vocab_size {
            self.words[idx / 32] &= !(1u32 << (idx % 32));
        }
    }

    #[inline]
    pub fn any_allowed(&self) -> bool {
        self.words.iter().any(|&w| w != 0)
    }

    /// If exact count of allowed tokens in this bitmask is `1`, return `Some(TokenId)`.
    /// Returns `None` if `0` or `>= 2` tokens are allowed.
    #[inline]
    pub fn singleton_token(&self) -> Option<TokenId> {
        let mut found: Option<u32> = None;
        for (word_idx, &w) in self.words.iter().enumerate() {
            if w == 0 {
                continue;
            }
            if w.count_ones() > 1 || found.is_some() {
                return None;
            }
            let bit = w.trailing_zeros();
            let id = (word_idx as u32) * 32 + bit;
            if (id as usize) < self.vocab_size {
                found = Some(id);
            }
        }
        found.map(TokenId::new)
    }
}

/// Check that logits contain zero NaN/Inf values; returns error if corrupted (parity gate).
pub fn guard_no_nan_inf(logits: &[f32]) -> Result<()> {
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(VegaError::Internal(format!(
                "non-finite logit {v} detected at vocab index {idx}"
            )));
        }
    }
    Ok(())
}

/// Apply repetition, frequency, presence penalties, logit biases, and optional grammar bitmask
/// to a scratch copy of logits (leaving the caller's raw logits untouched if desired).
pub fn prepare_logits(
    raw_logits: &[f32],
    params: &SamplingParams,
    token_counts: &HashMap<TokenId, u32>,
    grammar_mask: Option<&GrammarBitmask>,
) -> Result<Vec<f32>> {
    if raw_logits.is_empty() {
        return Err(VegaError::Internal("empty logits slice".to_string()));
    }
    guard_no_nan_inf(raw_logits)?;
    let mut logits = raw_logits.to_vec();

    // Repetition, frequency, and presence penalties
    if (params.repetition_penalty - 1.0).abs() > f32::EPSILON
        || params.frequency_penalty != 0.0
        || params.presence_penalty != 0.0
    {
        for (&tok, &count) in token_counts {
            if count == 0 {
                continue;
            }
            let idx = tok.as_usize();
            if idx < logits.len() {
                let mut l = logits[idx];
                if (params.repetition_penalty - 1.0).abs() > f32::EPSILON {
                    if l > 0.0 {
                        l /= params.repetition_penalty;
                    } else {
                        l *= params.repetition_penalty;
                    }
                }
                l -= params.frequency_penalty * (count as f32);
                l -= params.presence_penalty;
                logits[idx] = l;
            }
        }
    }

    // Explicit logit bias
    for (&tok_id, &bias) in &params.logit_bias {
        if !bias.is_finite() {
            return Err(VegaError::InvalidRequest(format!(
                "non-finite logit_bias {bias} for token {tok_id}"
            )));
        }
        let idx = tok_id as usize;
        if idx < logits.len() {
            logits[idx] += bias;
        }
    }

    // Re-check finiteness after penalties and logit bias (before masks introduce legitimate -inf)
    guard_no_nan_inf(&logits)?;

    // Explicit token-ID allowlist (`-inf` for all tokens outside `allowed_token_ids`)
    if !params.allowed_token_ids.is_empty() {
        let mut allowed_flags = vec![false; logits.len()];
        for &tid in &params.allowed_token_ids {
            let idx = tid as usize;
            if idx >= logits.len() {
                return Err(VegaError::InvalidRequest(format!(
                    "allowed_token_ids contains out-of-range token id {tid} (vocab_size={})",
                    logits.len()
                )));
            }
            allowed_flags[idx] = true;
        }
        for (idx, l) in logits.iter_mut().enumerate() {
            if !allowed_flags[idx] {
                *l = f32::NEG_INFINITY;
            }
        }
    }

    // Grammar mask (`-inf` for disallowed tokens)
    if let Some(mask) = grammar_mask {
        if mask.vocab_size != logits.len() || mask.words.len() < logits.len().div_ceil(32) {
            return Err(VegaError::Grammar(format!(
                "grammar bitmask shape mismatch: mask vocab={} words={}, logits len={}",
                mask.vocab_size,
                mask.words.len(),
                logits.len()
            )));
        }
        let mut any_allowed = false;
        for (idx, l) in logits.iter_mut().enumerate() {
            if mask.is_allowed(idx) && *l != f32::NEG_INFINITY {
                any_allowed = true;
            } else {
                *l = f32::NEG_INFINITY;
            }
        }
        if !any_allowed {
            return Err(VegaError::Grammar(
                "grammar bitmask disallowed every token in vocabulary".to_string(),
            ));
        }
    }

    Ok(logits)
}

/// Compute numerically stable shifted exact FP64 `log_softmax` over a logit vector
/// (supporting `-inf` masked entries and optional temperature division entirely in FP64
/// without intermediate FP32 cast overflow or catastrophic cancellation at `f32::MAX`).
pub fn log_softmax_fp64_scaled(logits: &[f32], inv_temp: f64) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(VegaError::Internal("empty logits in log_softmax_fp64".to_string()));
    }
    if !inv_temp.is_finite() || inv_temp <= 0.0 {
        return Err(VegaError::InvalidRequest(format!(
            "invalid inv_temp={inv_temp} in log_softmax_fp64_scaled"
        )));
    }
    let mut max_val = f64::NEG_INFINITY;
    for &l in logits {
        if l.is_nan() || l == f32::INFINITY {
            return Err(VegaError::Internal(format!(
                "invalid logit {l} in log_softmax_fp64"
            )));
        }
        if l == f32::NEG_INFINITY {
            continue;
        }
        let d = f64::from(l) * inv_temp;
        if !d.is_finite() {
            return Err(VegaError::Internal(format!(
                "scaled logit overflow ({l} * {inv_temp}) in log_softmax_fp64_scaled"
            )));
        }
        if d > max_val {
            max_val = d;
        }
    }
    if !max_val.is_finite() {
        return Err(VegaError::Grammar(
            "all logits are -inf in log_softmax_fp64".to_string(),
        ));
    }

    // Fully shifted log-sum-exp in FP64: `shifted_i - ln(sum(exp(shifted_j)))`
    // Preserves exact `-ln(2)` even when two equal logits are `f32::MAX`!
    let mut sum_exp = 0.0f64;
    for &l in logits {
        if l == f32::NEG_INFINITY {
            continue;
        }
        let shifted = f64::from(l) * inv_temp - max_val;
        sum_exp += shifted.exp();
    }
    let ln_sum_exp = sum_exp.ln();

    let mut out = Vec::with_capacity(logits.len());
    for &l in logits {
        if l == f32::NEG_INFINITY {
            out.push(f64::NEG_INFINITY);
        } else {
            let shifted = f64::from(l) * inv_temp - max_val;
            out.push(shifted - ln_sum_exp);
        }
    }
    Ok(out)
}

/// Compute numerically stable shifted exact FP64 `log_softmax` (unit temperature).
pub fn log_softmax_fp64(logits: &[f32]) -> Result<Vec<f64>> {
    log_softmax_fp64_scaled(logits, 1.0)
}

/// Extract top-K tokens by exact FP64 logprob (deterministic tie-break by lowest `TokenId`).
///
/// Uses `O(V + k log k)` partial selection (`select_nth_unstable_by`) instead of an `O(V log V)`
/// full sort, producing bitwise identical results to sorting the entire vocabulary.
pub fn extract_top_logprobs(logprobs: &[f64], k: usize) -> Vec<TokenLogprob> {
    if k == 0 || logprobs.is_empty() {
        return Vec::new();
    }
    let mut indexed: Vec<(usize, f64)> = logprobs
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, lp)| lp.is_finite())
        .collect();
    let cmp = |a: &(usize, f64), b: &(usize, f64)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if indexed.len() > k {
        indexed.select_nth_unstable_by(k - 1, cmp);
        indexed.truncate(k);
    }
    indexed.sort_by(cmp);
    indexed
        .into_iter()
        .map(|(idx, lp)| TokenLogprob {
            token_id: TokenId::new(idx as u32),
            logprob: lp,
            prob: lp.exp(),
        })
        .collect()
}

/// Build the normalized sampling probability distribution (in FP64) after temperature, top_k, top_p, min_p.
pub fn sampling_distribution_fp64(prepared_logits: &[f32], params: &SamplingParams) -> Result<Vec<f64>> {
    let vocab = prepared_logits.len();
    if params.is_greedy() {
        let best = argmax_deterministic(prepared_logits)?;
        let mut probs = vec![0.0f64; vocab];
        probs[best.as_usize()] = 1.0;
        return Ok(probs);
    }

    let inv_temp = 1.0 / f64::from(params.temperature);
    let lps = log_softmax_fp64_scaled(prepared_logits, inv_temp)?;

    let mut cands: Vec<(usize, f64)> = lps
        .iter()
        .enumerate()
        .filter(|(_, lp)| lp.is_finite())
        .map(|(i, &lp)| (i, lp.exp()))
        .collect();
    if cands.is_empty() {
        return Err(VegaError::Grammar(
            "no finite candidates after filtering".to_string(),
        ));
    }

    let cmp = |a: &(usize, f64), b: &(usize, f64)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };

    // Fast O(V) top_k pre-selection (exact tie-break by lowest TokenId) before sorting.
    if params.top_k > 0 && cands.len() > params.top_k {
        cands.select_nth_unstable_by(params.top_k - 1, cmp);
        cands.truncate(params.top_k);
    }

    // Fast O(V) min_p pre-filter before sorting when top_k didn't already shrink `cands`.
    if params.min_p > 0.0 {
        let max_p = cands
            .iter()
            .map(|&(_, p)| p)
            .fold(f64::NEG_INFINITY, f64::max);
        let threshold = max_p * f64::from(params.min_p);
        cands.retain(|&(_, p)| p >= threshold);
        if cands.is_empty() {
            // Defensive fallback if rounding excluded max_p
            let best = argmax_deterministic(prepared_logits)?;
            cands.push((best.as_usize(), 1.0));
        }
    }

    cands.sort_by(cmp);

    // top_p (nucleus)
    if params.top_p < 1.0 {
        let sum_all: f64 = cands.iter().map(|(_, p)| *p).sum();
        let cutoff = sum_all * f64::from(params.top_p);
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= cutoff {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }

    let norm: f64 = cands.iter().map(|(_, p)| *p).sum();
    let mut probs = vec![0.0f64; vocab];
    for (idx, p) in cands {
        probs[idx] = p / norm;
    }
    Ok(probs)
}

/// Deterministic argmax over prepared logits (breaks exact ties by lowest `TokenId`).
pub fn argmax_deterministic(logits: &[f32]) -> Result<TokenId> {
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() || v == f32::INFINITY {
            return Err(VegaError::Internal(format!(
                "non-finite logit {v} at index {idx}"
            )));
        }
        if v > best_val || (best_idx.is_none() && v.is_finite()) {
            best_val = v;
            best_idx = Some(idx);
        }
    }
    best_idx
        .map(|i| TokenId::new(i as u32))
        .ok_or_else(|| VegaError::Grammar("all logits masked to -inf".to_string()))
}

/// Deterministic per-sequence sampler state holding seeded RNG.
#[derive(Clone, Debug)]
pub struct SequenceSampler {
    rng: ChaCha8Rng,
}

impl SequenceSampler {
    pub fn new(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or(FALLBACK_SAMPLING_SEED);
        Self {
            rng: ChaCha8Rng::seed_from_u64(s),
        }
    }

    pub fn next_uniform_f64(&mut self) -> f64 {
        self.rng.r#gen::<f64>()
    }

    /// Sample one token and compute exact FP64 logprobs on the prepared logits.
    pub fn sample(
        &mut self,
        raw_logits: &[f32],
        params: &SamplingParams,
        token_counts: &HashMap<TokenId, u32>,
        grammar_mask: Option<&GrammarBitmask>,
    ) -> Result<SampledToken> {
        let prepared = prepare_logits(raw_logits, params, token_counts, grammar_mask)?;
        let logprobs = log_softmax_fp64(&prepared)?;

        let chosen = if params.is_greedy() {
            argmax_deterministic(&prepared)?
        } else {
            let probs = sampling_distribution_fp64(&prepared, params)?;
            sample_from_probs(&probs, self.next_uniform_f64())
        };

        let top_k = if params.logprobs {
            if !params.allowed_token_ids.is_empty() {
                params.allowed_token_ids.len().max(params.top_logprobs.max(1))
            } else {
                params.top_logprobs.max(1)
            }
        } else {
            0
        };
        let top_logprobs = if params.logprob_token_ids.is_empty() {
            extract_top_logprobs(&logprobs, top_k)
        } else {
            params.logprob_token_ids.iter().map(|&token_id| {
                let &logprob = logprobs.get(token_id.as_usize()).ok_or_else(|| {
                    VegaError::InvalidRequest(format!("logprob token {token_id} outside vocabulary"))
                })?;
                Ok(TokenLogprob { token_id, logprob, prob: logprob.exp() })
            }).collect::<Result<Vec<_>>>()?
        };
        Ok(SampledToken {
            token_id: chosen,
            logprob: logprobs[chosen.as_usize()],
            top_logprobs,
        })
    }
}

fn sample_from_probs(probs: &[f64], u: f64) -> TokenId {
    let mut cum = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            cum += p;
            if u < cum {
                return TokenId::new(idx as u32);
            }
        }
    }
    TokenId::new(last_nonzero as u32)
}

/// Outcome of lossless speculative verification for `K` drafted tokens against `K + 1` target logit rows.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecVerifyResult {
    /// Number of drafted tokens accepted (`0..=draft_tokens.len()`).
    pub accepted_count: usize,
    /// Exact committed tokens: the `accepted_count` accepted draft tokens PLUS 1 replacement/bonus token.
    pub committed_tokens: Vec<SampledToken>,
}

/// Exact lossless speculative decoding verification (Leviathan et al. / greedy exact match).
///
/// - `draft_tokens`: `K` candidate tokens drafted by DFlash2.
/// - `draft_probs`: Optional `K` draft probability distributions (when `None` in stochastic mode,
///   falls back to exact target sampling at position 0, i.e., lossless greedy/target equivalence).
/// - `target_logits`: `K + 1` raw target logit rows (`target_logits[i]` predicts position after `draft_tokens[..i]`).
/// - `grammar_masks`: Optional per-position grammar masks (`len == K + 1`) already advanced along the draft trajectory.
pub fn verify_speculative_tokens(
    sampler: &mut SequenceSampler,
    draft_tokens: &[TokenId],
    draft_probs: Option<&[Vec<f64>]>,
    target_logits: &[&[f32]],
    params: &SamplingParams,
    base_token_counts: &HashMap<TokenId, u32>,
    grammar_masks: Option<&[Option<GrammarBitmask>]>,
) -> Result<SpecVerifyResult> {
    let k = draft_tokens.len();
    if target_logits.len() != k + 1 {
        return Err(VegaError::Internal(format!(
            "speculative verify expected {} target logit rows, got {}",
            k + 1,
            target_logits.len()
        )));
    }
    if let Some(dp) = draft_probs {
        if dp.len() != k {
            return Err(VegaError::Internal(format!(
                "draft_probs length {} != draft_tokens length {k}",
                dp.len()
            )));
        }
    }
    if let Some(gm) = grammar_masks {
        if gm.len() != k + 1 {
            return Err(VegaError::Internal(
                "grammar_masks length mismatch in verify_speculative_tokens".to_string(),
            ));
        }
    }

    let mut counts = base_token_counts.clone();
    let mut committed = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;

    for i in 0..k {
        let mask = grammar_masks.and_then(|m| m[i].as_ref());
        let prepared = prepare_logits(target_logits[i], params, &counts, mask)?;
        let logprobs = log_softmax_fp64(&prepared)?;
        let top_k = if params.logprobs {
            if !params.allowed_token_ids.is_empty() {
                params.allowed_token_ids.len().max(params.top_logprobs.max(1))
            } else {
                params.top_logprobs.max(1)
            }
        } else {
            0
        };

        if params.is_greedy() {
            let target_tok = argmax_deterministic(&prepared)?;
            if target_tok == draft_tokens[i] {
                accepted += 1;
                *counts.entry(target_tok).or_insert(0) += 1;
                committed.push(SampledToken {
                    token_id: target_tok,
                    logprob: logprobs[target_tok.as_usize()],
                    top_logprobs: extract_top_logprobs(&logprobs, top_k),
                });
            } else {
                committed.push(SampledToken {
                    token_id: target_tok,
                    logprob: logprobs[target_tok.as_usize()],
                    top_logprobs: extract_top_logprobs(&logprobs, top_k),
                });
                return Ok(SpecVerifyResult {
                    accepted_count: accepted,
                    committed_tokens: committed,
                });
            }
        } else {
            let p_target = sampling_distribution_fp64(&prepared, params)?;
            let draft_tok = draft_tokens[i];
            if draft_tok.as_usize() >= p_target.len() {
                return Err(VegaError::Internal(format!(
                    "draft token {draft_tok} out of vocab bounds ({})",
                    p_target.len()
                )));
            }
            let q_dist = draft_probs.and_then(|dp| dp.get(i));

            if let Some(q) = q_dist {
                if q.len() != p_target.len() {
                    return Err(VegaError::Internal(format!(
                        "draft proposal distribution len {} != vocab {}",
                        q.len(),
                        p_target.len()
                    )));
                }
                let mut q_sum = 0.0f64;
                for &qv in q {
                    if !qv.is_finite() || qv < 0.0 {
                        return Err(VegaError::Internal(format!(
                            "invalid draft proposal probability {qv}"
                        )));
                    }
                    q_sum += qv;
                }
                if !(q_sum > 0.0 && (q_sum - 1.0).abs() < 1e-3) {
                    return Err(VegaError::Internal(format!(
                        "draft proposal distribution unnormalized (sum={q_sum})"
                    )));
                }
                let pt = p_target[draft_tok.as_usize()];
                let qt = q[draft_tok.as_usize()] / q_sum;
                if qt == 0.0 {
                    return Err(VegaError::Internal(format!(
                        "draft token {draft_tok} has zero proposal probability"
                    )));
                }
                let accept_prob = (pt / qt).min(1.0);
                let r = sampler.next_uniform_f64();
                if r < accept_prob {
                    accepted += 1;
                    *counts.entry(draft_tok).or_insert(0) += 1;
                    committed.push(SampledToken {
                        token_id: draft_tok,
                        logprob: logprobs[draft_tok.as_usize()],
                        top_logprobs: extract_top_logprobs(&logprobs, top_k),
                    });
                    continue;
                }
                // Rejected: sample from normalized residual max(0, p - q)
                let mut residual: Vec<f64> = p_target
                    .iter()
                    .zip(q.iter())
                    .map(|(&p, &qv)| (p - (qv / q_sum)).max(0.0))
                    .collect();
                let res_sum: f64 = residual.iter().sum();
                let replacement = if res_sum > 0.0 {
                    for x in &mut residual {
                        *x /= res_sum;
                    }
                    sample_from_probs(&residual, sampler.next_uniform_f64())
                } else {
                    sample_from_probs(&p_target, sampler.next_uniform_f64())
                };
                committed.push(SampledToken {
                    token_id: replacement,
                    logprob: logprobs[replacement.as_usize()],
                    top_logprobs: extract_top_logprobs(&logprobs, top_k),
                });
                return Ok(SpecVerifyResult {
                    accepted_count: accepted,
                    committed_tokens: committed,
                });
            } else {
                // No draft distribution provided: sample directly from exact target distribution
                let chosen = sample_from_probs(&p_target, sampler.next_uniform_f64());
                if chosen == draft_tok {
                    accepted += 1;
                    *counts.entry(chosen).or_insert(0) += 1;
                    committed.push(SampledToken {
                        token_id: chosen,
                        logprob: logprobs[chosen.as_usize()],
                        top_logprobs: extract_top_logprobs(&logprobs, top_k),
                    });
                } else {
                    committed.push(SampledToken {
                        token_id: chosen,
                        logprob: logprobs[chosen.as_usize()],
                        top_logprobs: extract_top_logprobs(&logprobs, top_k),
                    });
                    return Ok(SpecVerifyResult {
                        accepted_count: accepted,
                        committed_tokens: committed,
                    });
                }
            }
        }
    }

    // All K drafted tokens accepted -> sample bonus token from target_logits[K]
    let bonus_mask = grammar_masks.and_then(|m| m[k].as_ref());
    let bonus = sampler.sample(target_logits[k], params, &counts, bonus_mask)?;
    committed.push(bonus);

    Ok(SpecVerifyResult {
        accepted_count: accepted,
        committed_tokens: committed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_seed_is_preserved_and_missing_seeds_are_fresh() {
        let mut explicit = SamplingParams {
            seed: Some(0xDEAD_BEEF_0000_0042),
            temperature: 1.0,
            ..SamplingParams::default()
        };
        assert_eq!(explicit.resolve_seed(), 0xDEAD_BEEF_0000_0042);
        assert_eq!(explicit.seed, Some(0xDEAD_BEEF_0000_0042));
        // Resolving again never changes an already resolved seed.
        assert_eq!(explicit.resolve_seed(), 0xDEAD_BEEF_0000_0042);

        let seeds: Vec<u64> = (0..1024)
            .map(|_| {
                let mut p = SamplingParams {
                    temperature: 1.0,
                    ..SamplingParams::default()
                };
                let s = p.resolve_seed();
                assert_eq!(p.seed, Some(s));
                s
            })
            .collect();
        let distinct: std::collections::HashSet<u64> = seeds.iter().copied().collect();
        assert_eq!(distinct.len(), seeds.len());
        assert!(seeds.windows(2).all(|w| w[0] != w[1]));
        assert!(!distinct.contains(&FALLBACK_SAMPLING_SEED));
    }

    #[test]
    fn fp64_log_softmax_sums_to_one_and_handles_large_logits() {
        let logits = [1000.0f32, 1005.0, 999.0, f32::NEG_INFINITY];
        let lps = log_softmax_fp64(&logits).unwrap();
        let sum: f64 = lps.iter().map(|&lp| lp.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(lps[1].exp() > 0.99);
        assert_eq!(lps[3], f64::NEG_INFINITY);

        // Two equal f32::MAX logits must yield exact -ln(2) (no catastrophic cancellation!)
        let max_lps = log_softmax_fp64(&[f32::MAX, f32::MAX]).unwrap();
        assert!((max_lps[0] - -(2.0f64.ln())).abs() < 1e-12);
        assert!((max_lps[1] - -(2.0f64.ln())).abs() < 1e-12);
    }

    #[test]
    fn nan_guard_rejects_corrupted_logits() {
        assert!(guard_no_nan_inf(&[1.0, f32::NAN, 2.0]).is_err());
        assert!(guard_no_nan_inf(&[1.0, f32::INFINITY, 2.0]).is_err());
    }

    #[test]
    fn grammar_mask_forces_allowed_token() {
        let logits = [10.0f32, 1.0, 0.5, 0.1];
        let mask = GrammarBitmask::from_allowed_tokens(4, &[TokenId(2), TokenId(3)]);
        let mut sampler = SequenceSampler::new(Some(7));
        let params = SamplingParams {
            logprobs: true,
            top_logprobs: 2,
            ..SamplingParams::greedy(1)
        };
        let out = sampler
            .sample(&logits, &params, &HashMap::new(), Some(&mask))
            .unwrap();
        assert_eq!(out.token_id, TokenId(2));
        assert_eq!(out.top_logprobs.len(), 2);
        assert_eq!(out.top_logprobs[0].token_id, TokenId(2));
    }

    #[test]
    fn speculative_greedy_verify_partial_and_full_accept() {
        let mut sampler = SequenceSampler::new(Some(1));
        let params = SamplingParams::greedy(16);
        let counts = HashMap::new();

        // Target argmax sequence: 1, 2, 0, 3
        let r0 = [0.0f32, 5.0, 1.0, 0.0];
        let r1 = [0.0f32, 0.0, 6.0, 1.0];
        let r2 = [7.0f32, 0.0, 0.0, 1.0];
        let r3 = [0.0f32, 0.0, 0.0, 9.0];

        // Partial accept: draft [1, 2, 3] -> rejects at pos 2, emits [1, 2, 0]
        let partial = verify_speculative_tokens(
            &mut sampler,
            &[TokenId(1), TokenId(2), TokenId(3)],
            None,
            &[&r0, &r1, &r2, &r3],
            &params,
            &counts,
            None,
        )
        .unwrap();
        assert_eq!(partial.accepted_count, 2);
        let ids: Vec<TokenId> = partial.committed_tokens.iter().map(|t| t.token_id).collect();
        assert_eq!(ids, vec![TokenId(1), TokenId(2), TokenId(0)]);

        // Full accept: draft [1, 2, 0] -> accepts 3 + bonus 3 = [1, 2, 0, 3]
        let full = verify_speculative_tokens(
            &mut sampler,
            &[TokenId(1), TokenId(2), TokenId(0)],
            None,
            &[&r0, &r1, &r2, &r3],
            &params,
            &counts,
            None,
        )
        .unwrap();
        assert_eq!(full.accepted_count, 3);
        let ids: Vec<TokenId> = full.committed_tokens.iter().map(|t| t.token_id).collect();
        assert_eq!(ids, vec![TokenId(1), TokenId(2), TokenId(0), TokenId(3)]);
    }

    #[test]
    fn partial_select_top_logprobs_and_topk_minp_match_full_sort_bitwise_with_ties() {
        // Deliberately include exact ties to verify deterministic lowest-TokenId tie-breaking!
        let logits = vec![
            1.0f32, 3.0, 3.0, 2.0, 3.0, -1.0, 2.0, 0.5, 3.0, 1.5, f32::NEG_INFINITY, 2.0,
        ];
        let lps = log_softmax_fp64(&logits).unwrap();
        let top5 = extract_top_logprobs(&lps, 5);
        let top5_ids: Vec<u32> = top5.iter().map(|t| t.token_id.as_u32()).collect();
        // Ties at 3.0 are indices 1, 2, 4, 8; next tie at 2.0 starts with index 3!
        assert_eq!(top5_ids, vec![1, 2, 4, 8, 3]);

        // Verify top_k + min_p + top_p distribution exactness
        let params = SamplingParams {
            temperature: 0.8,
            top_k: 5,
            min_p: 0.1,
            top_p: 0.95,
            ..SamplingParams::default()
        };
        let probs = sampling_distribution_fp64(&logits, &params).unwrap();
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert_eq!(probs[10], 0.0);
        assert!(probs[1] > 0.0 && probs[1] == probs[2] && probs[2] == probs[4] && probs[4] == probs[8]);

        // Verify singleton_token helper
        let m1 = GrammarBitmask::from_allowed_tokens(100, &[TokenId(73)]);
        assert_eq!(m1.singleton_token(), Some(TokenId(73)));
        let m2 = GrammarBitmask::from_allowed_tokens(100, &[TokenId(73), TokenId(74)]);
        assert_eq!(m2.singleton_token(), None);
        let m0 = GrammarBitmask::from_allowed_tokens(100, &[]);
        assert_eq!(m0.singleton_token(), None);
    }

    #[test]
    fn targeted_logprobs_match_full_vocab_without_changing_greedy_output() {
        let logits = [2.0, -1200.0, 5.0, 3.0];
        let mut sampler = SequenceSampler::new(None);
        let mut params = SamplingParams {
            logprobs: true,
            top_logprobs: 4,
            ..SamplingParams::greedy(1)
        };
        let baseline = sampler.sample(&logits, &params, &HashMap::new(), None).unwrap();
        params.logprob_token_ids = vec![TokenId(1), TokenId(3)];
        assert!(params.validate().is_err());
        params.top_logprobs = 0;
        params.validate().unwrap();
        let read = sampler.sample(&logits, &params, &HashMap::new(), None).unwrap();
        assert_eq!(read.token_id, baseline.token_id);
        assert_eq!(read.logprob.to_bits(), baseline.logprob.to_bits());
        assert_eq!(read.top_logprobs[0], baseline.top_logprobs[3]);
        assert_eq!(read.top_logprobs[1], baseline.top_logprobs[1]);
        params.logprob_token_ids.push(TokenId(4));
        assert!(sampler.sample(&logits, &params, &HashMap::new(), None).is_err());
    }

    #[test]
    fn allowed_token_ids_masks_renormalizes_and_returns_all_allowed_logprobs() {
        // Token 0 has the highest raw logit (10.0), but is NOT in allowed_token_ids [1, 2, 3].
        let logits = vec![10.0f32, 2.0, 5.0, 1.0, 8.0];
        let params = SamplingParams {
            max_tokens: 1,
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 1,
            allowed_token_ids: vec![1, 2, 3],
            ..SamplingParams::default()
        };
        let mut sampler = SequenceSampler::new(Some(42));
        let out = sampler
            .sample(&logits, &params, &HashMap::new(), None)
            .unwrap();
        assert_eq!(out.token_id, TokenId(2));
        // Even though top_logprobs == 1, all 3 allowed tokens must be returned in descending order.
        assert_eq!(out.top_logprobs.len(), 3);
        let ids: Vec<u32> = out.top_logprobs.iter().map(|t| t.token_id.as_u32()).collect();
        assert_eq!(ids, vec![2, 1, 3]);
        // Probabilities strictly over the allowed set must sum to 1.0 and preserve raw logit deltas.
        let sum: f64 = out.top_logprobs.iter().map(|t| t.logprob.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(((out.top_logprobs[0].logprob - out.top_logprobs[1].logprob) - 3.0).abs() < 1e-12);
        assert!(((out.top_logprobs[0].logprob - out.top_logprobs[2].logprob) - 4.0).abs() < 1e-12);

        // Out-of-range token ID must be rejected cleanly.
        let bad_params = SamplingParams {
            allowed_token_ids: vec![1, 99],
            ..params
        };
        assert!(
            sampler
                .sample(&logits, &bad_params, &HashMap::new(), None)
                .is_err()
        );
    }
}
