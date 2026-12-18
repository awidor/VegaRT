use std::collections::HashSet;
use std::path::Path;

use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};
use toktrie::TokTrie;
use toktrie_hf_tokenizers::ByteTokenizer;
use vegart_core::{Result, TokenId, VegaError};

pub(crate) const TEKKEN_THINK: TokenId = TokenId::new(34);
pub(crate) const TEKKEN_END_THINK: TokenId = TokenId::new(35);

/// Encoded token IDs paired with their exact UTF-8 `(start_byte, end_byte)` offsets in input text.
pub type EncodedWithOffsets = (Vec<TokenId>, Vec<(usize, usize)>);

/// Native Rust HuggingFace `tokenizers` wrapper backed by `toktrie_hf_tokenizers` raw byte
/// metadata for O(1) UTF-8-safe incremental detokenization and exact logprob byte reporting.
pub struct VegaTokenizer {
    inner: Tokenizer,
    tekken: bool,
    tokenizer_json: Vec<u8>,
    vocab_size: usize,
    raw_token_bytes: Vec<Vec<u8>>,
    special_token_ids: HashSet<u32>,
    /// Subset of `special_token_ids` suppressed during detokenization (excludes semantic markup tags
    /// like `<think>`, `</think>`, `<tool_call>`, `</tool_call>` needed by `output_parser`).
    suppressed_special_token_ids: HashSet<u32>,
    eos_token_ids: Vec<TokenId>,
}

impl std::fmt::Debug for VegaTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VegaTokenizer")
            .field("vocab_size", &self.vocab_size)
            .field("eos_token_ids", &self.eos_token_ids)
            .finish()
    }
}

impl VegaTokenizer {
    /// Load a HuggingFace `tokenizer.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_json_bytes(&bytes)
    }

    /// Load a HuggingFace `tokenizer.json` from in-memory JSON bytes.
    pub fn from_json_bytes(json_bytes: &[u8]) -> Result<Self> {
        let inner = Tokenizer::from_bytes(json_bytes)
            .map_err(|e| VegaError::Tokenizer(format!("failed to parse tokenizer.json: {e}")))?;
        let vocab_size = inner.get_vocab_size(true);
        if vocab_size == 0 {
            return Err(VegaError::Tokenizer("tokenizer vocabulary is empty".into()));
        }

        let mut special_token_ids = HashSet::new();
        for (id, added) in inner.get_added_tokens_decoder() {
            if added.special {
                special_token_ids.insert(id);
            }
        }

        let mut eos_token_ids = Vec::new();
        let mut push_eos = |id: u32| {
            if (id as usize) < vocab_size {
                let tid = TokenId::new(id);
                if !eos_token_ids.contains(&tid) {
                    eos_token_ids.push(tid);
                }
            }
        };

        // Extract exact raw vocabulary bytes + special/EOS markers via `toktrie_hf_tokenizers`.
        let raw_token_bytes = match ByteTokenizer::from_json_bytes(json_bytes) {
            Ok(bt) => {
                let info = bt.tokrx_info();
                if special_token_ids.contains(&info.tok_eos) {
                    push_eos(info.tok_eos);
                }
                if let Some(eot) = info.tok_end_of_turn {
                    push_eos(eot);
                }
                let mut tbl = bt.token_bytes();
                tbl.resize_with(vocab_size, Vec::new);
                for (id, bytes) in tbl.iter_mut().enumerate() {
                    if bytes.first().copied() == Some(TokTrie::SPECIAL_TOKEN_MARKER) {
                        special_token_ids.insert(id as u32);
                        bytes.remove(0);
                    }
                }
                tbl
            }
            Err(_) => {
                // Fallback for non-ByteLevel / non-ByteFallback tokenizers
                (0..vocab_size as u32)
                    .map(|id| {
                        inner
                            .id_to_token(id)
                            .map(String::into_bytes)
                            .unwrap_or_default()
                    })
                    .collect()
            }
        };

        for special in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "</s>",
            "<|eot_id|>",
            "<|end|>",
            "<eos>",
            "<｜end▁of▁sentence｜>",
        ] {
            if let Some(id) = inner.token_to_id(special) {
                push_eos(id);
            }
        }

        let mut suppressed_special_token_ids = special_token_ids.clone();
        for preserve_tag in [
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ] {
            if let Some(id) = inner.token_to_id(preserve_tag) {
                suppressed_special_token_ids.remove(&id);
            }
        }

        let tekken = vocab_size == 262_144 && inner.token_to_id("[THINK]") == Some(34)
            && inner.token_to_id("[TOOL_CALLS]") == Some(9) && inner.token_to_id("</s>") == Some(2);
        if tekken {
            eos_token_ids = vec![TokenId::new(2)];
        }
        Ok(Self {
            tekken,
            inner,
            tokenizer_json: json_bytes.to_vec(),
            vocab_size,
            raw_token_bytes,
            special_token_ids,
            suppressed_special_token_ids,
            eos_token_ids,
        })
    }

    /// Extend the recognized EOS token IDs with explicit model-config overrides (validated in range).
    pub fn with_extra_eos_tokens(mut self, extra: &[TokenId]) -> Result<Self> {
        for &tok in extra {
            if tok.as_usize() >= self.vocab_size {
                return Err(VegaError::Tokenizer(format!(
                    "EOS token id {tok} out of range for vocab_size {}",
                    self.vocab_size
                )));
            }
            if !self.eos_token_ids.contains(&tok) {
                self.eos_token_ids.push(tok);
            }
        }
        Ok(self)
    }

    /// Validate compatibility between this tokenizer and a loaded model LM head vocabulary size.
    ///
    /// Rejects smaller heads (which would drop valid tokens/EOS) and out-of-range EOS IDs.
    /// Padded heads (`model_vocab_size >= tokenizer.vocab_size()`) are permitted when the
    /// grammar factory is also initialized with `model_vocab_size`.
    pub fn validate_model_vocab(&self, model_vocab_size: usize) -> Result<()> {
        if model_vocab_size < self.vocab_size {
            return Err(VegaError::Tokenizer(format!(
                "model head vocab_size ({model_vocab_size}) is smaller than tokenizer vocab_size ({})",
                self.vocab_size
            )));
        }
        for &eos in &self.eos_token_ids {
            if eos.as_usize() >= model_vocab_size {
                return Err(VegaError::Tokenizer(format!(
                    "EOS token id {eos} exceeds model head vocab_size ({model_vocab_size})"
                )));
            }
        }
        Ok(())
    }

    /// Build a complete, valid byte-level BPE HuggingFace tokenizer covering all 256 bytes plus
    /// Qwen ChatML special tokens (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`) so real
    /// `llguidance` + `toktrie_hf_tokenizers` JSON schema constraints work out of the box in
    /// `--mock` mode and unit/integration tests.
    pub fn mock_byte_bpe() -> Result<Self> {
        let byte_chars = gpt2_bytes_to_unicode();
        let mut vocab = Vocab::with_capacity(264);
        for b in 0u8..=255u8 {
            let ch = byte_chars[b as usize];
            vocab.insert(ch.to_string(), u32::from(b));
        }

        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .map_err(|e| VegaError::Tokenizer(format!("failed to build mock BPE: {e}")))?;

        let mut tok = Tokenizer::new(bpe);
        let byte_level = ByteLevel::new(false, true, false);
        tok.with_pre_tokenizer(Some(byte_level));
        tok.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::new(
            false, true, false,
        )));
        tok.add_special_tokens(&[
            AddedToken::from("<|endoftext|>", true),
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<|vision_start|>", true),
            AddedToken::from("<|vision_end|>", true),
            AddedToken::from("<|image_pad|>", true),
        ]);

        let json_str = tok
            .to_string(false)
            .map_err(|e| VegaError::Tokenizer(format!("serialize mock tokenizer failed: {e}")))?;
        Self::from_json_bytes(json_str.as_bytes())
    }

    /// Compact byte vocabulary with the native Tekken control IDs. Keep all
    /// text bytes (including the quote at byte 34) separate from the controls.
    #[cfg(test)]
    pub(crate) fn mock_tekken() -> Self {
        let mut vocab = Vocab::with_capacity(296);
        let mut controls = Vec::new();
        for id in 0..40 {
            let name = match id {
                2 => "</s>".into(),
                9 => "[TOOL_CALLS]".into(),
                32 => "[ARGS]".into(),
                34 => "[THINK]".into(),
                35 => "[/THINK]".into(),
                _ => format!("[CONTROL_{id}]"),
            };
            vocab.insert(name.clone(), id);
            controls.push(AddedToken::from(name, true));
        }
        for (byte, ch) in gpt2_bytes_to_unicode().into_iter().enumerate() {
            vocab.insert(ch.to_string(), 40 + byte as u32);
        }
        let bpe = BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut tok = Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
        tok.with_decoder(Some(ByteLevel::new(false, true, false)));
        tok.add_special_tokens(&controls);
        let mut tok = Self::from_json_bytes(tok.to_string(false).unwrap().as_bytes()).unwrap();
        tok.tekken = true;
        tok.eos_token_ids = vec![TokenId::new(2)];
        tok
    }

    #[inline]
    pub fn is_tekken(&self) -> bool {
        self.tekken
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn eos_token_ids(&self) -> &[TokenId] {
        &self.eos_token_ids
    }

    #[inline]
    pub fn tokenizer_json_bytes(&self) -> &[u8] {
        &self.tokenizer_json
    }

    #[inline]
    pub fn is_special_token(&self, id: TokenId) -> bool {
        self.special_token_ids.contains(&id.as_u32())
    }

    pub(crate) fn special_token_ids(&self) -> impl Iterator<Item = TokenId> + '_ {
        self.special_token_ids.iter().copied().map(TokenId::new)
    }

    #[inline]
    pub fn is_suppressed_special_token(&self, id: TokenId) -> bool {
        self.suppressed_special_token_ids.contains(&id.as_u32())
    }

    /// Return the exact raw vocabulary bytes for `id` (never lossy UTF-8 replacement bytes).
    #[inline]
    pub fn raw_token_bytes(&self, id: TokenId) -> Option<&[u8]> {
        self.raw_token_bytes.get(id.as_usize()).map(Vec::as_slice)
    }

    pub fn token_to_id(&self, token: &str) -> Option<TokenId> {
        self.inner.token_to_id(token).map(TokenId::new)
    }

    pub fn id_to_token(&self, id: TokenId) -> Option<String> {
        self.inner.id_to_token(id.as_u32())
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<TokenId>> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| VegaError::Tokenizer(format!("encode failed: {e}")))?;
        Ok(enc.get_ids().iter().copied().map(TokenId::new).collect())
    }

    /// Encode `text` and return `(token_ids, byte_offsets)` where each offset is `(start, end)`
    /// in UTF-8 bytes of `text`.
    pub fn encode_with_offsets(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<EncodedWithOffsets> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| VegaError::Tokenizer(format!("encode failed: {e}")))?;
        let ids = enc.get_ids().iter().copied().map(TokenId::new).collect();
        let offsets = enc.get_offsets().to_vec();
        Ok((ids, offsets))
    }

    pub fn decode(&self, tokens: &[TokenId], skip_special_tokens: bool) -> Result<String> {
        let ids: Vec<u32> = tokens.iter().map(|t| t.as_u32()).collect();
        self.inner
            .decode(&ids, skip_special_tokens)
            .map_err(|e| VegaError::Tokenizer(format!("decode failed: {e}")))
    }
}

/// O(1)-amortized, byte-buffered UTF-8 streaming detokenizer with exact stop-sequence tail buffering.
///
/// Operates directly on each token's exact raw vocabulary bytes rather than repeatedly decoding
/// the full token history:
/// - Immune to HuggingFace `ByteFallback` retroactive prefix replacement.
/// - Distinguishes incomplete trailing UTF-8 sequences (`error_len() == None`, held until more
///   bytes arrive) from truly invalid UTF-8 bytes (`error_len() == Some(k)`, emitted as U+FFFD)
///   and from genuine model-generated `U+FFFD` (`[0xEF, 0xBF, 0xBD]`, preserved verbatim).
/// - Buffers only the minimal suffix needed to match multi-byte stop sequences, flushing any
///   unmatched partial suffix cleanly at EOF.
#[derive(Clone, Debug)]
pub struct Utf8StreamDecoder {
    pending_bytes: Vec<u8>,
    pending_text: String,
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    hit_stop_sequence: Option<String>,
    tool_name: Option<Vec<u8>>,
    in_arguments: bool,
}

impl Utf8StreamDecoder {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let stop_sequences: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            pending_bytes: Vec::new(),
            pending_text: String::new(),
            stop_sequences,
            max_stop_len,
            hit_stop_sequence: None,
            tool_name: None,
            in_arguments: false,
        }
    }

    pub fn hit_stop_sequence(&self) -> Option<&str> {
        self.hit_stop_sequence.as_deref()
    }

    /// Push one newly generated token and return `(newly_safe_text_delta, stop_sequence_matched)`.
    pub fn push(&mut self, tokenizer: &VegaTokenizer, token: TokenId) -> Result<(String, bool)> {
        if self.hit_stop_sequence.is_some() {
            return Ok((String::new(), true));
        }
        if token.as_usize() >= tokenizer.vocab_size() {
            return Err(VegaError::Tokenizer(format!(
                "generated token id {token} exceeds tokenizer vocab_size {}",
                tokenizer.vocab_size()
            )));
        }

        // Interpret control IDs, never a lookalike literal in user-visible text.
        // Normalize to the same validated tool-call envelope as the other APIs.
        if tokenizer.tekken && matches!(token.as_u32(), 2 | 9 | 32 | 34 | 35) {
            match token.as_u32() {
                34 => self.pending_bytes.extend_from_slice(b"<think>"),
                35 => self.pending_bytes.extend_from_slice(b"</think>"),
                2 | 9 => {
                    if self.in_arguments {
                        self.pending_bytes.extend_from_slice(b"}</tool_call>");
                        self.in_arguments = false;
                    }
                    if token.as_u32() == 9 { self.tool_name = Some(Vec::new()); }
                }
                _ => {
                    let name = self.tool_name.take().filter(|n| !n.is_empty()).ok_or_else(||
                        VegaError::Tokenizer("[ARGS] without a tool name".into()))?;
                    let name = std::str::from_utf8(&name).map_err(|e| VegaError::Tokenizer(e.to_string()))?;
                    let quoted = serde_json::Value::String(name.into());
                    self.pending_bytes.extend_from_slice(format!("<tool_call>{{\"name\":{quoted},\"arguments\":").as_bytes());
                    self.in_arguments = true;
                }
            }
        } else if let Some(name) = self.tool_name.as_mut() {
            if let Some(bytes) = tokenizer.raw_token_bytes(token) { name.extend_from_slice(bytes); }
        } else if !tokenizer.is_suppressed_special_token(token) {
            if let Some(raw) = tokenizer.raw_token_bytes(token) {
                self.pending_bytes.extend_from_slice(raw);
            }
        }

        self.drain_complete_utf8();

        // Check if any stop sequence now appears inside `pending_text`
        if !self.stop_sequences.is_empty() {
            let mut earliest: Option<(usize, &str)> = None;
            for stop in &self.stop_sequences {
                if let Some(pos) = self.pending_text.find(stop.as_str()) {
                    if earliest.is_none_or(|(best_pos, _)| pos < best_pos) {
                        earliest = Some((pos, stop.as_str()));
                    }
                }
            }
            if let Some((stop_pos, stop_str)) = earliest {
                self.hit_stop_sequence = Some(stop_str.to_string());
                let delta = self.pending_text[..stop_pos].to_string();
                self.pending_text.clear();
                self.pending_bytes.clear();
                return Ok((delta, true));
            }
        }

        // Emit all complete text except any trailing prefix that could still complete a stop sequence
        let hold = if self.max_stop_len > 1 {
            longest_stop_prefix_overlap(&self.pending_text, &self.stop_sequences)
        } else {
            0
        };
        let emit_len = self.pending_text.len().saturating_sub(hold);
        let delta = if emit_len > 0 && self.pending_text.is_char_boundary(emit_len) {
            self.pending_text.drain(..emit_len).collect()
        } else {
            String::new()
        };

        Ok((delta, false))
    }

    /// Flush any remaining buffered bytes/characters at normal end-of-stream (when no stop matched).
    pub fn flush(&mut self, _tokenizer: &VegaTokenizer) -> Result<String> {
        if self.hit_stop_sequence.is_some() {
            return Ok(String::new());
        }
        if !self.pending_bytes.is_empty() {
            let lossy = String::from_utf8_lossy(&self.pending_bytes);
            self.pending_text.push_str(&lossy);
            self.pending_bytes.clear();
        }
        if self.in_arguments {
            self.pending_text.push_str("}</tool_call>");
            self.in_arguments = false;
        }
        if let Some(name) = self.tool_name.take() {
            self.pending_text.push_str("[TOOL_CALLS]");
            self.pending_text.push_str(&String::from_utf8_lossy(&name));
        }
        Ok(std::mem::take(&mut self.pending_text))
    }

    fn drain_complete_utf8(&mut self) {
        while !self.pending_bytes.is_empty() {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    self.pending_text.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                            .expect("valid UTF-8 prefix");
                        self.pending_text.push_str(valid);
                        self.pending_bytes.drain(..valid_up_to);
                        continue;
                    }
                    match err.error_len() {
                        None => {
                            // Genuine incomplete trailing UTF-8 sequence (1..3 bytes): hold for next token!
                            break;
                        }
                        Some(bad_len) => {
                            // Truly invalid UTF-8 sequence: replace with U+FFFD and continue
                            self.pending_text.push('\u{FFFD}');
                            self.pending_bytes.drain(..bad_len);
                        }
                    }
                }
            }
        }
    }
}

fn longest_stop_prefix_overlap(text: &str, stops: &[String]) -> usize {
    let mut max_overlap = 0usize;
    for stop in stops {
        let max_k = stop.len().saturating_sub(1).min(text.len());
        for k in (1..=max_k).rev() {
            if text.is_char_boundary(text.len() - k)
                && stop.is_char_boundary(k)
                && text.ends_with(&stop[..k])
            {
                max_overlap = max_overlap.max(k);
                break;
            }
        }
    }
    max_overlap
}

fn gpt2_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut present = [false; 256];
    for b in (33u8..=126u8).chain(161u8..=172u8).chain(174u8..=255u8) {
        table[b as usize] = b as char;
        present[b as usize] = true;
    }
    let mut next_cp: u32 = 256;
    for b in 0u8..=255u8 {
        if !present[b as usize] {
            table[b as usize] = char::from_u32(next_cp).unwrap();
            next_cp += 1;
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tekken_effort_aliases_share_native_tokens_without_enabling_disabled_thinking() {
        let mut tok = VegaTokenizer::mock_byte_bpe().unwrap();
        tok.tekken = true;
        let template = crate::chat_template::ChatTemplateEngine::nemo();
        let messages = serde_json::from_str::<Vec<crate::chat_template::NormalizedMessage>>(
            r#"[{"role":"user","content":"What is 6 times 7?"}]"#,
        ).unwrap();
        let render = |enabled, effort| {
            template.render_and_tokenize_with_options(&messages, None, true, enabled, effort, &tok)
        };
        let disabled = render(false, None).unwrap();
        assert!(disabled.prompt_text.ends_with("[THINK][/THINK]"));
        for (alias, native) in [
            ("minimal", "low"), ("medium", "high"), ("on", "high"), ("enabled", "high"),
            ("xhigh", "max"), ("X-High", "max"), ("extra_high", "max"),
        ] {
            let prompt = render(true, Some(alias)).unwrap();
            assert_eq!(prompt.prompt_tokens, render(true, Some(native)).unwrap().prompt_tokens);
            assert!(prompt.prompt_text.contains(&format!(r#""reasoning_effort": "{native}""#)));
            assert!(!prompt.prompt_text.ends_with("[THINK][/THINK]"));
            assert_eq!(render(false, Some(alias)).unwrap().prompt_tokens, disabled.prompt_tokens);
        }
        for off in ["none", "off", "disabled"] {
            assert_eq!(render(true, Some(off)).unwrap().prompt_tokens, disabled.prompt_tokens);
        }
        assert!(matches!(render(true, Some("typo")), Err(VegaError::InvalidRequest(_))));
    }

    #[test]
    fn tekken_tool_call_closes_on_next_call_or_eof() {
        let mut tok = VegaTokenizer::mock_byte_bpe().unwrap();
        tok.tekken = true;
        let mut dec = Utf8StreamDecoder::new(vec![]);
        let mut raw = String::new();
        for byte in b"\x22why\x23\x09read\x20{}\x09list\x20{}" {
            raw.push_str(&dec.push(&tok, TokenId(u32::from(*byte))).unwrap().0);
        }
        raw.push_str(&dec.flush(&tok).unwrap());
        let parsed = crate::output_parser::parse_complete_output(&raw);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("why"));
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[1].name, "list");
        assert!(parsed.content.is_empty());
    }

    #[test]
    fn mock_byte_bpe_roundtrips_utf8_and_buffers_stop_sequence() {
        let tok = VegaTokenizer::mock_byte_bpe().unwrap();
        assert_eq!(tok.vocab_size(), 262);
        let text = "Hello 🌍! {\"ok\": true} STOP_HERE trailing";
        let ids = tok.encode(text, false).unwrap();
        assert_eq!(tok.decode(&ids, true).unwrap(), text);

        let mut dec = Utf8StreamDecoder::new(vec!["STOP_HERE".into()]);
        let mut acc = String::new();
        let mut stopped = false;
        for id in ids {
            let (delta, hit) = dec.push(&tok, id).unwrap();
            assert!(!delta.contains('\u{FFFD}'));
            acc.push_str(&delta);
            if hit {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
        assert_eq!(acc, "Hello 🌍! {\"ok\": true} ");
    }

    #[test]
    fn stream_decoder_preserves_real_fffd_split_multibyte_stop_and_partial_stop_eof() {
        let tok = VegaTokenizer::mock_byte_bpe().unwrap();

        // 1) Real U+FFFD followed by split multibyte stop sequence "🌍END"
        let text = "literal \u{FFFD} ok 🌍END trailing";
        let ids = tok.encode(text, false).unwrap();
        let mut dec = Utf8StreamDecoder::new(vec!["🌍END".into()]);
        let mut out = String::new();
        let mut hit_stop = false;
        for id in ids {
            let (d, hit) = dec.push(&tok, id).unwrap();
            out.push_str(&d);
            if hit {
                hit_stop = true;
                break;
            }
        }
        assert!(hit_stop);
        assert_eq!(out, "literal \u{FFFD} ok ");

        // 2) Partial stop sequence at EOF MUST be flushed cleanly
        let partial_ids = tok.encode("answer 🌍EN", false).unwrap();
        let mut dec2 = Utf8StreamDecoder::new(vec!["🌍END".into()]);
        let mut out2 = String::new();
        for id in partial_ids {
            let (d, hit) = dec2.push(&tok, id).unwrap();
            assert!(!hit);
            out2.push_str(&d);
        }
        out2.push_str(&dec2.flush(&tok).unwrap());
        assert_eq!(out2, "answer 🌍EN");

        // 3) Raw token bytes for 4-byte emoji 🌍 must equal [0xF0], [0x9F], [0x8C], [0x8D]
        let emoji_ids = tok.encode("🌍", false).unwrap();
        assert_eq!(emoji_ids.len(), 4);
        let raw_concat: Vec<u8> = emoji_ids
            .iter()
            .flat_map(|&id| tok.raw_token_bytes(id).unwrap().iter().copied())
            .collect();
        assert_eq!(raw_concat, "🌍".as_bytes());
    }

    #[test]
    fn byte_fallback_tokenizer_decodes_multibyte_without_prefix_corruption() {
        // Minimal ByteFallback tokenizer JSON covering ASCII + <0x00>..<0xFF> byte tokens
        let mut vocab_map = serde_json::Map::new();
        for b in 0u8..=255u8 {
            vocab_map.insert(format!("<0x{b:02X}>"), serde_json::json!(u32::from(b)));
        }
        vocab_map.insert("▁hi".into(), serde_json::json!(256));
        vocab_map.insert("</s>".into(), serde_json::json!(257));
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{
                "id": 257,
                "content": "</s>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
                    { "type": "ByteFallback" },
                    { "type": "Fuse" }
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": vocab_map,
                "merges": []
            }
        });
        let tok = VegaTokenizer::from_json_bytes(json.to_string().as_bytes()).unwrap();
        assert_eq!(tok.eos_token_ids(), &[TokenId::new(257)]);

        // Feed " hi" + 4 raw bytes of 🌍 + incomplete byte 0xF0 at EOF
        let stream = [
            TokenId::new(256),
            TokenId::new(0xF0),
            TokenId::new(0x9F),
            TokenId::new(0x8C),
            TokenId::new(0x8D),
            TokenId::new(0xF0),
        ];
        let mut dec = Utf8StreamDecoder::new(vec!["STOP".into()]);
        let mut out = String::new();
        for id in stream {
            let (d, hit) = dec.push(&tok, id).unwrap();
            assert!(!hit);
            out.push_str(&d);
        }
        assert_eq!(out, " hi🌍");
        out.push_str(&dec.flush(&tok).unwrap());
        assert_eq!(out, " hi🌍\u{FFFD}");
    }

    #[test]
    fn stream_decoder_preserves_semantic_tool_and_think_tags_even_when_marked_special() {
        let mut vocab_map = serde_json::Map::new();
        for b in 0u8..=255u8 {
            vocab_map.insert(format!("<0x{b:02X}>"), serde_json::json!(u32::from(b)));
        }
        vocab_map.insert("<|im_end|>".into(), serde_json::json!(256));
        vocab_map.insert("<tool_call>".into(), serde_json::json!(257));
        vocab_map.insert("</tool_call>".into(), serde_json::json!(258));
        vocab_map.insert("<think>".into(), serde_json::json!(259));
        vocab_map.insert("</think>".into(), serde_json::json!(260));
        let special = |id: u32, content: &str| {
            serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        };
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                special(256, "<|im_end|>"),
                special(257, "<tool_call>"),
                special(258, "</tool_call>"),
                special(259, "<think>"),
                special(260, "</think>")
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": { "type": "ByteFallback" },
            "model": { "type": "BPE", "vocab": vocab_map, "merges": [] }
        });
        let tok = VegaTokenizer::from_json_bytes(json.to_string().as_bytes()).unwrap();
        let mut dec = Utf8StreamDecoder::new(vec![]);
        let mut out = String::new();
        for id in [
            TokenId::new(259),
            TokenId::new(b'o' as u32),
            TokenId::new(b'k' as u32),
            TokenId::new(260),
            TokenId::new(257),
            TokenId::new(b'x' as u32),
            TokenId::new(258),
            TokenId::new(256),
        ] {
            let (delta, hit) = dec.push(&tok, id).unwrap();
            assert!(!hit);
            out.push_str(&delta);
        }
        out.push_str(&dec.flush(&tok).unwrap());
        assert_eq!(out, "<think>ok</think><tool_call>x</tool_call>");
    }
}
