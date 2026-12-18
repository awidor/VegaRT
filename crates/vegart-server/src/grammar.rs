use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use serde::{Deserialize, Serialize};
use toktrie_hf_tokenizers::ByteTokenizer;
use vegart_core::sampling::GrammarBitmask;
use vegart_core::{Result, TokenId, VegaError};
use vegart_runtime::{GrammarConstraint, GrammarStatus};

use crate::tokenizer::{TEKKEN_END_THINK, TEKKEN_THINK, VegaTokenizer};

/// Declarative structured-output constraint requested by OpenAI / Anthropic APIs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GrammarSpec {
    JsonObject,
    JsonSchema {
        schema: serde_json::Value,
        strict: bool,
    },
    Regex(String),
    Lark(String),
}

/// Shared, immutable `llguidance` `ParserFactory` initialized once per `(tokenizer, model_vocab_size)`
/// and reused across all concurrent inference requests.
pub struct LlguidanceFactory {
    factory: Arc<ParserFactory>,
    // Only pristine matchers are shared. Each generation gets an independent deep clone.
    cache: Mutex<VecDeque<(Vec<u8>, Matcher)>>,
    vocab_size: usize,
}

impl std::fmt::Debug for LlguidanceFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlguidanceFactory")
            .field("vocab_size", &self.vocab_size)
            .finish()
    }
}

impl LlguidanceFactory {
    /// Build a native Rust `llguidance` `ParserFactory` matching `tokenizer.vocab_size()`.
    pub fn from_tokenizer(tokenizer: &VegaTokenizer) -> Result<Self> {
        Self::from_tokenizer_for_vocab(tokenizer, tokenizer.vocab_size())
    }

    /// Build a native Rust `llguidance` `ParserFactory` validated against an explicit
    /// `model_vocab_size` (supporting padded LM heads `model_vocab_size >= tokenizer.vocab_size()`
    /// while rejecting smaller heads that would silently drop allowed tokens or EOS).
    pub fn from_tokenizer_for_vocab(
        tokenizer: &VegaTokenizer,
        model_vocab_size: usize,
    ) -> Result<Self> {
        tokenizer.validate_model_vocab(model_vocab_size)?;

        let mut bt = ByteTokenizer::from_json_bytes(tokenizer.tokenizer_json_bytes())
            .map_err(|e| VegaError::Grammar(format!("toktrie_hf_tokenizers init failed: {e}")))?;
        let eos_u32: Vec<u32> = tokenizer.eos_token_ids().iter().map(|t| t.as_u32()).collect();
        if !eos_u32.is_empty() {
            bt.set_eos_tokens(&eos_u32);
        }
        let tok_env = bt
            .into_tok_env(Some(model_vocab_size))
            .map_err(|e| VegaError::Grammar(format!("toktrie TokEnv build failed: {e}")))?;
        let factory = ParserFactory::new_simple(&tok_env)
            .map_err(|e| VegaError::Grammar(format!("llguidance ParserFactory init failed: {e}")))?;
        Ok(Self {
            factory: Arc::new(factory),
            cache: Mutex::default(),
            vocab_size: model_vocab_size,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Compile a request-level `GrammarSpec` into a live `LlguidanceConstraint` implementing
    /// `vegart_runtime::GrammarConstraint`.
    pub fn create_constraint(&self, spec: &GrammarSpec) -> Result<Box<dyn GrammarConstraint>> {
        Ok(Box::new(LlguidanceConstraint {
            matcher: self.matcher(spec)?,
            vocab_size: self.vocab_size,
        }))
    }

    /// Compile the strict schema before admission. Only a native Tekken turn
    /// may precede the first byte consumed by this request's JSON matcher.
    pub(crate) fn create_thinking_schema(
        &self,
        schema: serde_json::Value,
        tokenizer: &VegaTokenizer,
    ) -> Result<Box<dyn GrammarConstraint>> {
        tokenizer.validate_model_vocab(self.vocab_size)?;
        if !tokenizer.is_tekken()
            || tokenizer.token_to_id("[THINK]") != Some(TEKKEN_THINK)
            || tokenizer.token_to_id("[/THINK]") != Some(TEKKEN_END_THINK)
            || [TEKKEN_THINK, TEKKEN_END_THINK].iter().any(|&id| {
                !tokenizer.is_special_token(id) || tokenizer.eos_token_ids().contains(&id)
            })
        {
            return Err(VegaError::Tokenizer("invalid Tekken thinking controls".into()));
        }
        let answer = self.create_constraint(&GrammarSpec::JsonSchema { schema, strict: true })?;
        // Text plus [/THINK] only. Exclude tools, EOS, nested turns and padded LM-head IDs.
        let mut mask = GrammarBitmask::allow_all(tokenizer.vocab_size());
        for id in tokenizer.special_token_ids().chain(tokenizer.eos_token_ids().iter().copied()) {
            if id != TEKKEN_END_THINK {
                mask.clear_token(id);
            }
        }
        mask.vocab_size = self.vocab_size;
        mask.words.resize(self.vocab_size.div_ceil(32), 0);
        Ok(Box::new(ThinkingSchema {
            answer,
            text_mask: Arc::new(mask),
            prefix_len: 0,
            answer_len: None,
        }))
    }

    pub(crate) fn validate_arguments(
        &self, schema: &serde_json::Value, value: &serde_json::Value, tokenizer: &VegaTokenizer,
    ) -> Result<()> {
        // A JSON grammar can prescribe property order. XML tools may supply
        // the same arguments in a different order. Only reorder the validation copy.
        let mut ordered = value.clone();
        order_properties(schema, &mut ordered);
        let mut matcher = self.matcher(&GrammarSpec::JsonSchema { schema: schema.clone(), strict: true })?;
        let ids: Vec<_> = tokenizer.encode(&ordered.to_string(), false)?
            .into_iter().map(TokenId::as_u32).collect();
        if matcher.consume_tokens(&ids).is_err() || !matcher.is_accepting().unwrap_or(false) {
            return Err(VegaError::Internal("tool arguments violate the declared schema".into()));
        }
        Ok(())
    }

    fn matcher(&self, spec: &GrammarSpec) -> Result<Matcher> {
        // Value equality ignores object key order, but grammar/token parity depends on it.
        let key = serde_json::to_vec(spec).map_err(|e| VegaError::Grammar(e.to_string()))?;
        if key.len() <= 32768 {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = cache.iter().position(|(cached, _)| cached == &key) {
                let item = cache.remove(i).unwrap();
                let fresh = item.1.deep_clone();
                cache.push_front(item);
                return Ok(fresh);
            }
        }
        let (top, strict) = match spec {
            GrammarSpec::JsonObject => (
                TopLevelGrammar::from_json_schema(serde_json::json!({
                    "type": "object"
                })),
                false,
            ),
            GrammarSpec::JsonSchema { schema, strict } => {
                // Unconditionally reject `x-guidance` compiler overrides anywhere in the schema
                // (prevents custom invalid JSON separators or silent `coerce_one_of`/`lenient` weakening).
                reject_x_guidance_overrides(schema)?;
                (TopLevelGrammar::from_json_schema(schema.clone()), *strict)
            }
            GrammarSpec::Regex(pattern) => (TopLevelGrammar::from_regex(pattern), false),
            GrammarSpec::Lark(lark) => (TopLevelGrammar::from_lark(lark.clone()), false),
        };

        let parser = self
            .factory
            .create_parser(top)
            .map_err(|e| VegaError::Grammar(format!("failed to compile llguidance grammar: {e}")))?;
        let mut matcher = Matcher::new(Ok(parser));
        if matcher.is_error() || !matcher.stop_reason().is_ok() {
            return Err(VegaError::Grammar(format!(
                "llguidance matcher error: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| format!("{:?}", matcher.stop_reason()))
            )));
        }
        let warnings = matcher.grammar_warnings();
        if strict && !warnings.is_empty() {
            return Err(VegaError::Grammar(format!(
                "strict JSON schema contains unsupported or lossy constraints: {}",
                warnings.join("; ")
            )));
        }

        if key.len() <= 32768 {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.truncate(7);
            cache.push_front((key, matcher.deep_clone()));
        }
        Ok(matcher)
    }
}

fn order_properties(schema: &serde_json::Value, value: &mut serde_json::Value) {
    if let (Some(props), Some(map)) = (schema["properties"].as_object(), value.as_object_mut()) {
        let mut original = std::mem::take(map);
        for (key, sub) in props {
            if let Some(mut item) = original.remove(key) {
                order_properties(sub, &mut item);
                map.insert(key.clone(), item);
            }
        }
        map.extend(original);
    } else if let Some(items) = value.as_array_mut() {
        for item in items { order_properties(&schema["items"], item); }
    }
}

fn reject_x_guidance_overrides(value: &serde_json::Value) -> Result<()> {
    match value {
        serde_json::Value::Object(map) => {
            if map.contains_key("x-guidance") {
                return Err(VegaError::Grammar(
                    "JSON schema must not contain 'x-guidance' compiler overrides".into(),
                ));
            }
            for v in map.values() {
                reject_x_guidance_overrides(v)?;
            }
            Ok(())
        }
        serde_json::Value::Array(arr) => {
            for v in arr {
                reject_x_guidance_overrides(v)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The prefix consists of [THINK], text and [/THINK]. Counts include the control
/// tokens so rollback can cross the boundary without replaying or storing the text.
#[derive(Debug)]
struct ThinkingSchema {
    answer: Box<dyn GrammarConstraint>,
    text_mask: Arc<GrammarBitmask>,
    prefix_len: usize,
    // None until [/THINK], then the number of tokens consumed by llguidance.
    answer_len: Option<usize>,
}

impl GrammarConstraint for ThinkingSchema {
    fn clone_box(&self) -> Box<dyn GrammarConstraint> {
        Box::new(Self {
            answer: self.answer.clone_box(),
            text_mask: self.text_mask.clone(),
            prefix_len: self.prefix_len,
            answer_len: self.answer_len,
        })
    }

    fn compute_mask(&mut self, vocab_size: usize) -> Result<GrammarBitmask> {
        if vocab_size != self.text_mask.vocab_size {
            return Err(VegaError::Grammar("thinking mask vocabulary mismatch".into()));
        }
        if self.answer_len.is_some() {
            self.answer.compute_mask(vocab_size)
        } else if self.prefix_len == 0 {
            Ok(GrammarBitmask::from_allowed_tokens(vocab_size, &[TEKKEN_THINK]))
        } else {
            Ok((*self.text_mask).clone())
        }
    }

    fn accept_token(&mut self, token: TokenId) -> Result<()> {
        if let Some(len) = &mut self.answer_len {
            self.answer.accept_token(token)?;
            *len += 1;
        } else if !self.try_accept_token(token)? {
            return Err(VegaError::Grammar("unexpected token in thinking prefix".into()));
        }
        Ok(())
    }

    fn try_accept_token(&mut self, token: TokenId) -> Result<bool> {
        if let Some(len) = &mut self.answer_len {
            let accepted = self.answer.try_accept_token(token)?;
            *len += usize::from(accepted);
            return Ok(accepted);
        }
        let allowed = if self.prefix_len == 0 {
            token == TEKKEN_THINK
        } else {
            self.text_mask.is_allowed(token.as_usize())
        };
        if allowed {
            self.prefix_len += 1;
            if token == TEKKEN_END_THINK {
                self.answer_len = Some(0);
            }
        }
        Ok(allowed)
    }

    fn rollback(&mut self, n_tokens: usize) -> Result<()> {
        let answer = self.answer_len.unwrap_or(0);
        let prefix = n_tokens.saturating_sub(answer);
        if prefix > self.prefix_len {
            return Err(VegaError::Grammar("rollback before thinking prefix".into()));
        }
        self.answer.rollback(n_tokens.min(answer))?;
        if prefix > 0 {
            self.prefix_len -= prefix;
            self.answer_len = None;
        } else if let Some(len) = &mut self.answer_len {
            *len -= n_tokens;
        }
        Ok(())
    }

    fn compute_ff_tokens(&mut self) -> Vec<TokenId> {
        if self.answer_len.is_some() {
            self.answer.compute_ff_tokens()
        } else {
            Vec::new()
        }
    }

    fn status(&self) -> GrammarStatus {
        self.answer.status()
    }

    fn is_stopped(&self) -> bool {
        self.answer.is_stopped()
    }
}

/// Per-request in-process `llguidance::Matcher` implementing `vegart_runtime::GrammarConstraint`.
pub struct LlguidanceConstraint {
    matcher: Matcher,
    vocab_size: usize,
}

impl std::fmt::Debug for LlguidanceConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlguidanceConstraint")
            .field("vocab_size", &self.vocab_size)
            .field("status", &self.status())
            .finish()
    }
}

impl GrammarConstraint for LlguidanceConstraint {
    fn clone_box(&self) -> Box<dyn GrammarConstraint> {
        Box::new(Self {
            matcher: self.matcher.deep_clone(),
            vocab_size: self.vocab_size,
        })
    }

    fn compute_mask(&mut self, vocab_size: usize) -> Result<GrammarBitmask> {
        if vocab_size != self.vocab_size {
            return Err(VegaError::Grammar(format!(
                "grammar vocab_size mismatch: engine requested {vocab_size}, matcher initialized for {}",
                self.vocab_size
            )));
        }
        match self.status() {
            GrammarStatus::Error(msg) => return Err(VegaError::Grammar(msg)),
            GrammarStatus::TerminalStop => {
                return Err(VegaError::Grammar(
                    "compute_mask called after grammar reached terminal stop".into(),
                ));
            }
            GrammarStatus::Active => {}
        }

        let vob = self
            .matcher
            .compute_mask()
            .map_err(|e| VegaError::Grammar(format!("llguidance compute_mask failed: {e}")))?;
        let n_words = vocab_size.div_ceil(32);
        let src_words = vob.as_slice();
        if src_words.len() < n_words {
            return Err(VegaError::Grammar(format!(
                "llguidance mask too short ({} words < expected {n_words})",
                src_words.len()
            )));
        }
        let mut words = src_words[..n_words].to_vec();
        // Mask off trailing padding bits >= vocab_size in the final u32 word
        let rem = vocab_size % 32;
        if rem != 0 {
            if let Some(last) = words.last_mut() {
                *last &= (1u32 << rem) - 1;
            }
        }
        Ok(GrammarBitmask { vocab_size, words })
    }

    fn accept_token(&mut self, token: TokenId) -> Result<()> {
        if token.as_usize() >= self.vocab_size {
            return Err(VegaError::Grammar(format!(
                "token {token} exceeds grammar vocab_size {}",
                self.vocab_size
            )));
        }
        self.matcher
            .consume_token(token.as_u32())
            .map_err(|e| VegaError::Grammar(format!("llguidance consume_token({token}) failed: {e}")))?;
        if let GrammarStatus::Error(msg) = self.status() {
            return Err(VegaError::Grammar(msg));
        }
        Ok(())
    }

    fn try_accept_token(&mut self, token: TokenId) -> Result<bool> {
        if token.as_usize() >= self.vocab_size {
            return Ok(false);
        }
        if self.status() != GrammarStatus::Active {
            return Ok(false);
        }
        // Fast path: validate single token without materializing a full vocab bitmask!
        let n_valid = self
            .matcher
            .validate_tokens(&[token.as_u32()])
            .map_err(|e| VegaError::Grammar(format!("llguidance validate_tokens({token}) failed: {e}")))?;
        if n_valid == 0 {
            return Ok(false);
        }
        self.accept_token(token)?;
        Ok(true)
    }

    fn compute_ff_tokens(&mut self) -> Vec<TokenId> {
        if self.status() != GrammarStatus::Active {
            return Vec::new();
        }
        self.matcher
            .compute_ff_tokens()
            .into_iter()
            .filter(|&t| (t as usize) < self.vocab_size)
            .map(TokenId::new)
            .collect()
    }

    fn rollback(&mut self, n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        self.matcher
            .rollback(n_tokens)
            .map_err(|e| VegaError::Grammar(format!("llguidance rollback({n_tokens}) failed: {e}")))
    }

    fn status(&self) -> GrammarStatus {
        if self.matcher.is_error() || !self.matcher.stop_reason().is_ok() {
            let msg = self
                .matcher
                .get_error()
                .unwrap_or_else(|| format!("llguidance stopped with {:?}", self.matcher.stop_reason()));
            GrammarStatus::Error(msg)
        } else if self.matcher.is_stopped() {
            GrammarStatus::TerminalStop
        } else {
            GrammarStatus::Active
        }
    }

    fn is_stopped(&self) -> bool {
        self.matcher.is_stopped()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_schema_masks_controls_and_isolates_speculative_transitions() {
        let tok = VegaTokenizer::mock_tekken();
        let vocab = tok.vocab_size() + 40;
        let factory = LlguidanceFactory::from_tokenizer_for_vocab(&tok, vocab).unwrap();
        let schema = serde_json::json!({"type": "object"});
        let mut g = factory.create_thinking_schema(schema.clone(), &tok).unwrap();
        assert_eq!(g.compute_mask(vocab).unwrap().singleton_token(), Some(TEKKEN_THINK));
        let x = tok.encode("x", false).unwrap()[0];
        assert!(!g.try_accept_token(x).unwrap());
        g.accept_token(TEKKEN_THINK).unwrap();
        let mask = g.compute_mask(vocab).unwrap();
        assert!(mask.is_allowed(x.as_usize()));
        assert!(mask.is_allowed(TEKKEN_END_THINK.as_usize()));
        for id in [2, 9, 32, 34, tok.vocab_size(), vocab - 1] {
            assert!(!mask.is_allowed(id));
            assert!(!g.try_accept_token(TokenId::new(id as u32)).unwrap());
        }
        assert!(g.compute_ff_tokens().is_empty());
        g.accept_token(x).unwrap();
        let mut probe = g.clone_box();
        probe.accept_token(TEKKEN_END_THINK).unwrap();
        let json = probe.compute_mask(vocab).unwrap();
        assert!(!json.is_allowed(x.as_usize()));
        let brace = tok.encode("{", false).unwrap()[0];
        assert!(json.is_allowed(brace.as_usize()));
        // A draft crossed [/THINK] and opened an object before failing.
        // Discard it. The committed matcher must still accept reasoning.
        probe.accept_token(brace).unwrap();
        assert!(!probe.try_accept_token(x).unwrap());
        drop(probe);
        assert!(g.try_accept_token(x).unwrap());
        g.accept_token(TEKKEN_END_THINK).unwrap();
        assert_eq!(g.compute_mask(vocab).unwrap().words, json.words);
        g.rollback(2).unwrap();
        assert_eq!(g.compute_mask(vocab).unwrap().words, mask.words);
        g.rollback(2).unwrap();
        assert_eq!(g.compute_mask(vocab).unwrap().singleton_token(), Some(TEKKEN_THINK));
        assert!(g.rollback(1).is_err());

        // A regular request sharing the exact same cached schema starts at JSON.
        let mut regular = factory.create_constraint(&GrammarSpec::JsonSchema { schema, strict: true }).unwrap();
        assert_eq!(regular.compute_mask(vocab).unwrap().words, json.words);
    }

    #[test]
    fn cached_matchers_are_fresh_and_distinguish_order_and_strictness() {
        let tok = VegaTokenizer::mock_byte_bpe().unwrap();
        let factory = LlguidanceFactory::from_tokenizer(&tok).unwrap();
        let schema = serde_json::json!({"type":"object","properties":{
            "z":{"type":"integer"},"a":{"type":"string"}
        },"required":["z","a"],"additionalProperties":false});
        let args = serde_json::json!({"a":"ok","z":5});
        for _ in 0..2 {
            factory.validate_arguments(&schema, &args, &tok).unwrap();
            assert!(factory.validate_arguments(&schema, &serde_json::json!({"z":2}), &tok).is_err());
        }
        assert_eq!(factory.cache.lock().unwrap().len(), 1);
        let mut reversed = schema.clone();
        reversed["properties"].as_object_mut().unwrap().sort_keys();
        factory.validate_arguments(&reversed, &args, &tok).unwrap();
        factory.create_constraint(&GrammarSpec::JsonSchema {schema,strict:false}).unwrap();
        assert_eq!(factory.cache.lock().unwrap().len(), 3);
    }

    #[test]
    fn llguidance_json_schema_constrains_and_clones_cleanly() {
        let tok = VegaTokenizer::mock_byte_bpe().unwrap();
        let factory = LlguidanceFactory::from_tokenizer(&tok).unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "answer": { "type": "string", "enum": ["yes", "no"] }
            },
            "required": ["answer"],
            "additionalProperties": false
        });
        let mut g = factory
            .create_constraint(&GrammarSpec::JsonSchema {
                schema,
                strict: true,
            })
            .unwrap();

        let target_str = r#"{"answer":"yes"}"#;
        let ids = tok.encode(target_str, false).unwrap();
        assert!(!ids.is_empty());

        // Step 4 tokens, clone disposable probe and poison it with invalid token -> original MUST stay healthy!
        for &id in &ids[..4] {
            let mask = g.compute_mask(tok.vocab_size()).unwrap();
            assert!(mask.is_allowed(id.as_usize()));
            g.accept_token(id).unwrap();
        }
        let mut probe = g.clone_box();
        let _ = probe.accept_token(TokenId::new(0));
        assert!(matches!(probe.status(), GrammarStatus::Error(_)));
        assert_eq!(g.status(), GrammarStatus::Active);

        // Original finishes the valid JSON cleanly
        for &id in &ids[4..] {
            let mask = g.compute_mask(tok.vocab_size()).unwrap();
            assert!(mask.is_allowed(id.as_usize()));
            g.accept_token(id).unwrap();
        }
        assert!(matches!(
            g.status(),
            GrammarStatus::TerminalStop | GrammarStatus::Active
        ));
    }

    #[test]
    fn strict_schema_rejects_x_guidance_and_vocab_mismatch() {
        let tok = VegaTokenizer::mock_byte_bpe().unwrap();
        let factory = LlguidanceFactory::from_tokenizer(&tok).unwrap();

        // Reject x-guidance override (e.g. invalid key_separator or coerce_one_of)
        let bad_schema = serde_json::json!({
            "type": "object",
            "x-guidance": { "key_separator": "=" },
            "properties": { "a": { "type": "string" } }
        });
        assert!(
            factory
                .create_constraint(&GrammarSpec::JsonSchema {
                    schema: bad_schema,
                    strict: false,
                })
                .is_err()
        );

        // Reject smaller head vocab
        assert!(LlguidanceFactory::from_tokenizer_for_vocab(&tok, tok.vocab_size() - 1).is_err());

        // Reject runtime vocab_size mismatch in compute_mask
        let mut g = factory.create_constraint(&GrammarSpec::JsonObject).unwrap();
        assert!(g.compute_mask(tok.vocab_size() + 1).is_err());
    }
}
