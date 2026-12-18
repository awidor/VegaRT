use std::path::Path;

use minijinja::value::Value;
use minijinja::{Environment, Error, ErrorKind, State, context};
use serde::{Deserialize, Serialize};
use vegart_core::dflash2_pack::hash_image_payload;
use vegart_core::{
    EncodedImage, ImageSpanEmbed, ImageSpanKey, ImageSpanMeta, Result, TokenId, VegaError,
};

use crate::tokenizer::VegaTokenizer;

/// Exact multimodal placeholder string emitted per image attachment in Qwen ChatML prompts.
pub const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
pub const VISION_START_TOKEN: &str = "<|vision_start|>";
pub const IMAGE_PAD_TOKEN: &str = "<|image_pad|>";

/// Built-in Qwen3 / Qwen3.8 ChatML Jinja2 template matching upstream Qwen3 conventions:
/// - Treats `developer` role identically to `system` and never drops subsequent system/developer turns.
/// - Unwraps OpenAI nested `tool_calls` (`{"type":"function","function":{"name":...,"arguments":...}}`)
///   into Qwen's canonical `{"name":..., "arguments":...}` JSON inside `<tool_call>...</tool_call>`.
/// - Groups consecutive `tool` role responses into a single `<|im_start|>user\n...<|im_end|>\n` turn.
/// - Supports `enable_thinking` toggle.
pub const DEFAULT_QWEN_CHAT_TEMPLATE: &str = r##"{%- if tools %}
{{- '<|im_start|>system\n' }}
{%- if messages[0].role in ['system', 'developer'] %}
{{- messages[0].content + '\n\n' }}
{%- endif %}
{{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
{%- for tool in tools %}
{{- "\n" }}
{{- tool | tojson }}
{%- endfor %}
{{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
{%- if messages[0].role in ['system', 'developer'] %}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- endif %}
{%- for message in messages %}
{%- if not (loop.first and message.role in ['system', 'developer']) %}
{%- if message.role in ['system', 'developer'] %}
{{- '<|im_start|>system\n' + message.content + '<|im_end|>\n' }}
{%- elif message.role == 'user' %}
{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
{%- elif message.role == 'assistant' %}
{{- '<|im_start|>assistant\n' + message.content }}
{%- if message.tool_calls %}
{%- for tc in message.tool_calls %}
{%- if tc.function is defined %}
{{- '\n<tool_call>\n{"name": ' + (tc.function.name | tojson) + ', "arguments": ' }}
{%- if tc.function.arguments is string %}
{{- tc.function.arguments }}
{%- else %}
{{- tc.function.arguments | tojson }}
{%- endif %}
{{- '}\n</tool_call>' }}
{%- else %}
{{- '\n<tool_call>\n' + (tc | tojson) + '\n</tool_call>' }}
{%- endif %}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif message.role == 'tool' %}
{%- if loop.first or messages[loop.index0 - 1].role != 'tool' %}
{{- '<|im_start|>user' }}
{%- endif %}
{{- '\n<tool_response>\n' + message.content + '\n</tool_response>' }}
{%- if loop.last or messages[loop.index0 + 1].role != 'tool' %}
{{- '<|im_end|>\n' }}
{%- endif %}
{%- endif %}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if not enable_thinking %}
{{- '<think>\n\n</think>\n\n' }}
{%- endif %}
{%- endif %}"##;

// Tekken v15: the MTP and target share the same control tokens. This model
// has no ChatML assistant preamble, nor a tool-call closing marker.
const NEMO_TEMPLATE: &str = r#"<s>
{%- for m in messages if m.role in ['system', 'developer'] -%}
{%- if loop.first %}[SYSTEM_PROMPT]{% else %}{{ '\n\n' }}{% endif -%}
{{- m.content -}}
{%- if loop.last %}[/SYSTEM_PROMPT]{% endif -%}
{%- endfor -%}
{%- if tools %}[AVAILABLE_TOOLS]{{ tools|tojson }}[/AVAILABLE_TOOLS]{% endif -%}
[MODEL_SETTINGS]{"reasoning_effort": "{{ reasoning_effort|default('high' if enable_thinking else 'low') }}"}[/MODEL_SETTINGS]
{%- for m in messages -%}
{%- if m.role == 'user' %}[INST]{{ m.content }}[/INST]
{%- elif m.role == 'assistant' -%}
{{- m.content -}}
{%- for call in m.tool_calls|default([]) -%}
{%- set f = call.function|default(call) -%}
[TOOL_CALLS]{{ f.name }}[ARGS]
{%- if f.arguments is string %}{{ f.arguments or '{}' }}{% else %}{{ f.arguments|default({})|tojson }}{% endif -%}
{%- endfor -%}</s>
{%- elif m.role == 'tool' %}[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]
{%- elif m.role not in ['system','developer'] %}{{ raise_exception('unsupported NemoChonk role') }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt and not enable_thinking %}[THINK][/THINK]{% endif -%}"#;

/// Normalized chat message consumed by `ChatTemplateEngine` (from either OpenAI or Anthropic APIs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NormalizedMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Validated raw image payloads attached to this message (if any), hashed via BLAKE3 for URC keys.
    #[serde(skip)]
    pub image_payloads: Vec<Vec<u8>>,
}

/// Output of rendering & tokenizing a chat conversation, including **exact token offsets of every
/// system/user/assistant/tool boundary** derived from a single full render + tokenizer offsets!
#[derive(Clone, Debug)]
pub struct RenderedPrompt {
    pub prompt_text: String,
    pub prompt_tokens: Vec<TokenId>,
    /// Exact token offsets ending each rendered turn/message in `prompt_tokens`.
    pub message_boundaries: Vec<usize>,
    /// Exact multimodal image spans keyed by BLAKE3 payload digest, aligned strictly to placeholder tokens.
    pub image_spans: Vec<ImageSpanKey>,
    /// Encoded multimodal image embeddings aligned 1:1 with expanded `image_spans`.
    pub image_embeds: Vec<ImageSpanEmbed>,
    pub has_images: bool,
    /// `true` if the rendered generation prompt ends with an unclosed `<think>` tag (e.g., upstream
    /// Qwen3.5/Qwen3.8 templates with pre-opened thinking), so output parsing starts in `InThink`.
    pub starts_in_thinking: bool,
}

/// Native Rust `minijinja` Jinja2 chat template engine with Python string/dict method compatibility
/// for upstream HuggingFace `chat_template.jinja` files.
#[derive(Clone, Debug)]
pub struct ChatTemplateEngine {
    template_source: String,
    env: Environment<'static>,
}

// Translate client effort names before rendering so aliases share identical prompt
// bytes and cache keys. In particular, low effort still enables reasoning.
pub(crate) fn nemo_thinking(enabled: bool, effort: Option<&str>) -> Result<(bool, Option<&'static str>)> {
    if !enabled {
        return Ok((false, None));
    }
    let Some(value) = effort.map(str::trim) else {
        return Ok((true, None));
    };
    let is = |name| value.eq_ignore_ascii_case(name);
    if is("none") || is("off") || is("disabled") {
        Ok((false, None))
    } else if is("low") || is("minimal") {
        Ok((true, Some("low")))
    } else if is("medium") || is("high") || is("on") || is("enabled") {
        Ok((true, Some("high")))
    } else if is("max") || is("xhigh") || is("x-high") || is("extra_high") {
        Ok((true, Some("max")))
    } else {
        Err(VegaError::InvalidRequest(
            "unsupported NemoChonk reasoning effort; use none, minimal, low, medium, high, xhigh or max".into(),
        ))
    }
}

impl Default for ChatTemplateEngine {
    fn default() -> Self {
        Self::qwen_default()
    }
}

impl ChatTemplateEngine {
    pub fn nemo() -> Self {
        Self::from_source(NEMO_TEMPLATE).expect("built-in Tekken template")
    }

    pub fn qwen_default() -> Self {
        Self::from_source(DEFAULT_QWEN_CHAT_TEMPLATE).expect("built-in ChatML template")
    }

    pub fn from_source(source: impl Into<String>) -> Result<Self> {
        let src = source.into();
        let mut env = build_pycompat_env();
        env.add_template_owned("chat", src.clone())
            .map_err(|e| VegaError::Template(format!("invalid Jinja2 chat template: {e}")))?;
        Ok(Self {
            template_source: src,
            env,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let src = std::fs::read_to_string(path)?;
        Self::from_source(src)
    }

    pub fn source(&self) -> &str {
        &self.template_source
    }

    fn render_raw(
        &self,
        messages: &[NormalizedMessage],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String> {
        let tmpl = self.env
            .get_template("chat")
            .map_err(|e| VegaError::Template(e.to_string()))?;
        match reasoning_effort {
            Some(effort) => tmpl.render(context! {
                messages => messages,
                tools => tools,
                add_generation_prompt => add_generation_prompt,
                enable_thinking => enable_thinking,
                reasoning_effort => effort,
            }),
            None => tmpl.render(context! {
                messages => messages,
                tools => tools,
                add_generation_prompt => add_generation_prompt,
                enable_thinking => enable_thinking,
            }),
        }
        .map_err(|e| VegaError::Template(format!("template render error: {e}")))
    }

    /// Render the conversation ONCE into text + tokens and derive exact message boundaries and
    /// multimodal placeholder spans directly from the single full render's tokenizer byte offsets.
    pub fn render_and_tokenize(
        &self,
        messages: &[NormalizedMessage],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        enable_thinking: bool,
        tokenizer: &VegaTokenizer,
    ) -> Result<RenderedPrompt> {
        self.render_and_tokenize_with_options(
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            None,
            tokenizer,
        )
    }

    /// Render with an optional `reasoning_effort`, normalized for the loaded model.
    pub fn render_and_tokenize_with_options(
        &self,
        messages: &[NormalizedMessage],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        tokenizer: &VegaTokenizer,
    ) -> Result<RenderedPrompt> {
        if messages.is_empty() {
            return Err(VegaError::InvalidRequest(
                "messages array must not be empty".into(),
            ));
        }

        let nemo = tokenizer.is_tekken();
        let (enable_thinking, reasoning_effort) = if nemo {
            nemo_thinking(enable_thinking, reasoning_effort)?
        } else {
            (enable_thinking, reasoning_effort)
        };
        let mut prompt_text = self.render_raw(
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
        )?;
        if nemo {
            prompt_text = prompt_text.replace(IMAGE_PLACEHOLDER, "[IMG]");
        }
        let (prompt_tokens, token_offsets) = tokenizer.encode_with_offsets(&prompt_text, false)?;

        // Derive exact turn boundaries from the SINGLE full render and its tokenizer offsets.
        let mut message_boundaries = Vec::new();
        if nemo {
            message_boundaries.extend(prompt_tokens.iter().enumerate().filter_map(|(i, t)|
                matches!(t.as_u32(), 2 | 4 | 8 | 18 | 37).then_some(i+1)));
        }
        let im_end_marker = "<|im_end|>\n";
        let mut search_from = 0usize;
        while let Some(rel) = (!nemo).then(|| prompt_text[search_from..].find(im_end_marker)).flatten() {
            let byte_end = search_from + rel + im_end_marker.len();
            if let Some(tok_idx) = byte_end_to_token_boundary(&token_offsets, byte_end) {
                if tok_idx > 0
                    && tok_idx <= prompt_tokens.len()
                    && message_boundaries.last().copied() != Some(tok_idx)
                {
                    message_boundaries.push(tok_idx);
                }
            }
            search_from = byte_end;
        }

        // Fallback for non-ChatML custom templates that don't use `<|im_end|>\n`
        if !nemo && message_boundaries.is_empty() && !prompt_text.contains("<|im_end|>") {
            for i in 0..messages.len() {
                if let Ok(prefix_text) = self.render_raw(
                    &messages[..=i],
                    tools,
                    false,
                    enable_thinking,
                    reasoning_effort,
                ) {
                    if prompt_text.starts_with(&prefix_text) {
                        if let Some(tok_idx) =
                            byte_end_to_token_boundary(&token_offsets, prefix_text.len())
                        {
                            if tok_idx > 0
                                && tok_idx <= prompt_tokens.len()
                                && message_boundaries.last().copied() != Some(tok_idx)
                            {
                                message_boundaries.push(tok_idx);
                            }
                        }
                    }
                }
            }
        }

        // Derive exact multimodal image spans strictly from actual IMAGE_PLACEHOLDER token ranges!
        let all_payloads: Vec<&[u8]> = messages
            .iter()
            .flat_map(|m| m.image_payloads.iter().map(Vec::as_slice))
            .collect();
        let mut image_spans = Vec::with_capacity(all_payloads.len());
        if !all_payloads.is_empty() {
            let mut placeholder_ranges = Vec::new();
            let mut scan = 0usize;
            let marker = if nemo { "[IMG]" } else { IMAGE_PLACEHOLDER };
            while let Some(rel) = prompt_text[scan..].find(marker) {
                let start_b = scan + rel;
                let end_b = start_b + marker.len();
                placeholder_ranges.push((start_b, end_b));
                scan = end_b;
            }
            if placeholder_ranges.len() != all_payloads.len() {
                return Err(VegaError::InvalidRequest(format!(
                    "multimodal placeholder count ({}) does not match image payload count ({})",
                    placeholder_ranges.len(),
                    all_payloads.len()
                )));
            }
            for ((start_b, end_b), payload) in placeholder_ranges.into_iter().zip(all_payloads) {
                let (tok_start, tok_len) =
                    byte_span_to_token_span(&token_offsets, start_b, end_b).ok_or_else(|| {
                        VegaError::Template(
                            "failed to align image placeholder byte range to token offsets".into(),
                        )
                    })?;
                image_spans.push(ImageSpanKey {
                    token_offset: tok_start,
                    token_len: tok_len,
                    hash: hash_image_payload(payload),
                });
            }
        }

        let starts_in_thinking = add_generation_prompt && generation_prompt_preopens_think(&prompt_text);
        let has_images = !image_spans.is_empty();
        Ok(RenderedPrompt {
            prompt_text,
            prompt_tokens,
            message_boundaries,
            image_spans,
            image_embeds: Vec::new(),
            has_images,
            starts_in_thinking,
        })
    }
}

/// Expand `<|vision_start|><|image_pad|>` placeholders into `M = nx * ny` copies of `<|image_pad|>`
/// using exact prompt-expansion & literal-`<|image_pad|>` escaping rules, adjusting all
/// `message_boundaries` and producing exact `ImageSpanKey` + `ImageSpanEmbed` entries.
pub fn expand_rendered_images(
    mut rendered: RenderedPrompt,
    encoded_images: &[EncodedImage],
    tokenizer: &VegaTokenizer,
) -> Result<RenderedPrompt> {
    if encoded_images.is_empty() {
        return Ok(rendered);
    }
    if tokenizer.is_tekken() {
        return expand_pixtral(rendered, encoded_images);
    }
    let pad_id = tokenizer.token_to_id(IMAGE_PAD_TOKEN).ok_or_else(|| {
        VegaError::Tokenizer(format!(
            "tokenizer does not define special token {IMAGE_PAD_TOKEN}"
        ))
    })?;
    let start_id = tokenizer.token_to_id(VISION_START_TOKEN).ok_or_else(|| {
        VegaError::Tokenizer(format!(
            "tokenizer does not define special token {VISION_START_TOKEN}"
        ))
    })?;
    // Literal `<|image_pad|>` re-tokenization without matching the special token itself.
    let mut literal_pad = tokenizer.encode("<", false)?;
    literal_pad.extend(tokenizer.encode("|image_pad|>", false)?);

    let old_tokens = std::mem::take(&mut rendered.prompt_tokens);
    let old_boundaries = std::mem::take(&mut rendered.message_boundaries);
    let mut new_tokens = Vec::with_capacity(
        old_tokens.len()
            + encoded_images
                .iter()
                .map(|e| e.n_tokens().saturating_sub(1))
                .sum::<usize>(),
    );
    let mut new_spans = Vec::with_capacity(encoded_images.len());
    let mut new_embeds = Vec::with_capacity(encoded_images.len());
    let mut new_boundaries = Vec::with_capacity(old_boundaries.len());
    let mut b_idx = 0usize;
    let mut img_idx = 0usize;

    for (j, &t) in old_tokens.iter().enumerate() {
        while b_idx < old_boundaries.len() && old_boundaries[b_idx] == j {
            new_boundaries.push(new_tokens.len());
            b_idx += 1;
        }
        if t == pad_id && j > 0 && old_tokens[j - 1] == start_id {
            let Some(img) = encoded_images.get(img_idx) else {
                return Err(VegaError::InvalidRequest(
                    "prompt vision placeholders exceed attached image count".into(),
                ));
            };
            let span_offset = new_tokens.len();
            let n_tok = img.n_tokens();
            new_tokens.extend(std::iter::repeat_n(pad_id, n_tok));
            new_spans.push(ImageSpanKey {
                token_offset: span_offset,
                token_len: n_tok,
                hash: img.hash,
            });
            new_embeds.push(ImageSpanEmbed {
                meta: ImageSpanMeta {
                    token_offset: span_offset,
                    nx: img.nx,
                    ny: img.ny,
                },
                out_dim: img.out_dim,
                hash: img.hash,
                embeddings: img.embeddings.clone(),
            });
            img_idx += 1;
        } else if t == pad_id {
            new_tokens.extend_from_slice(&literal_pad);
        } else {
            new_tokens.push(t);
        }
    }
    while b_idx < old_boundaries.len() {
        if old_boundaries[b_idx] == old_tokens.len() {
            new_boundaries.push(new_tokens.len());
        }
        b_idx += 1;
    }

    if img_idx != encoded_images.len() {
        return Err(VegaError::InvalidRequest(format!(
            "attached image count ({}) does not match expanded vision placeholders ({img_idx})",
            encoded_images.len()
        )));
    }

    rendered.prompt_tokens = new_tokens;
    rendered.message_boundaries = new_boundaries;
    rendered.image_spans = new_spans;
    rendered.image_embeds = new_embeds;
    rendered.has_images = !rendered.image_spans.is_empty();
    Ok(rendered)
}

// Each row is a contiguous embedding span. The row terminators are real text
// embeddings and must remain in both the token sequence and the radix key.
fn expand_pixtral(mut prompt: RenderedPrompt, images: &[EncodedImage]) -> Result<RenderedPrompt> {
    if prompt.image_spans.len() != images.len() {
        return Err(VegaError::InvalidRequest("Pixtral placeholder count mismatch".into()));
    }
    let tokens = std::mem::take(&mut prompt.prompt_tokens);
    let spans = std::mem::take(&mut prompt.image_spans);
    let mut at = 0;
    for (span, img) in spans.iter().zip(images) {
        let width = img.nx as usize;
        let row = width * img.out_dim as usize;
        if row == 0 || img.ny == 0 || img.embeddings.len() != row * img.ny as usize
            || span.token_len != 1 || tokens.get(span.token_offset) != Some(&TokenId::new(10)) {
            return Err(VegaError::InvalidLayout("invalid Pixtral image span".into()));
        }
        prompt.prompt_tokens.extend_from_slice(&tokens[at..span.token_offset]);
        at = span.token_offset + 1;
        for (y, data) in img.embeddings.chunks_exact(row).enumerate() {
            let token_offset = prompt.prompt_tokens.len();
            prompt.prompt_tokens.extend(std::iter::repeat_n(TokenId::new(10), width));
            prompt.prompt_tokens.push(TokenId::new(if y+1 == img.ny as usize { 13 } else { 12 }));
            prompt.image_spans.push(ImageSpanKey { token_offset, token_len:width, hash:img.hash });
            prompt.image_embeds.push(ImageSpanEmbed {
                meta:ImageSpanMeta { token_offset, nx:img.nx, ny:1 }, out_dim:img.out_dim,
                hash:img.hash, embeddings:std::sync::Arc::new(data.to_vec()),
            });
        }
    }
    prompt.prompt_tokens.extend_from_slice(&tokens[at..]);
    for boundary in &mut prompt.message_boundaries {
        *boundary += spans.iter().zip(images).take_while(|(s,_)| s.token_offset < *boundary)
            .map(|(_,i)| i.n_tokens()+i.ny as usize-1).sum::<usize>();
    }
    Ok(prompt)
}

/// Detect whether the final assistant generation prompt has an unclosed `<think>` tag.
fn generation_prompt_preopens_think(prompt_text: &str) -> bool {
    let tail = match prompt_text.rfind("<|im_start|>assistant") {
        Some(pos) => &prompt_text[pos..],
        None => prompt_text,
    };
    if let Some(open_pos) = tail.rfind("<think>") {
        !tail[open_pos + "<think>".len()..].contains("</think>")
    } else {
        false
    }
}

fn byte_end_to_token_boundary(offsets: &[(usize, usize)], byte_end: usize) -> Option<usize> {
    if byte_end == 0 {
        return Some(0);
    }
    // Find exact token whose end offset equals `byte_end` (preferring the last zero-len-safe match).
    for (idx, &(s, e)) in offsets.iter().enumerate() {
        if e == byte_end && s <= e {
            return Some(idx + 1);
        }
        if s >= byte_end {
            // Byte boundary fell right before token `idx`
            return Some(idx);
        }
    }
    if offsets.last().is_some_and(|&(_, e)| e == byte_end) {
        Some(offsets.len())
    } else {
        None
    }
}

fn byte_span_to_token_span(
    offsets: &[(usize, usize)],
    start_b: usize,
    end_b: usize,
) -> Option<(usize, usize)> {
    let mut first_tok = None;
    let mut last_tok = None;
    for (idx, &(s, e)) in offsets.iter().enumerate() {
        if e > start_b && s < end_b {
            if first_tok.is_none() {
                first_tok = Some(idx);
            }
            last_tok = Some(idx);
        }
    }
    match (first_tok, last_tok) {
        (Some(a), Some(b)) => Some((a, b - a + 1)),
        _ => None,
    }
}

/// Construct a MiniJinja `Environment` equipped with Python string & dict methods commonly used
/// by upstream HuggingFace `chat_template.jinja` files (`.startswith`, `.endswith`, `.strip`,
/// `.lstrip`, `.rstrip`, `.split`, `.rsplit`, `.splitlines`, `.replace`, `.lower`, `.upper`,
/// `.find`, `.count`, `.get`, `.keys`, `.values`, `.items`).
fn build_pycompat_env() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(pycompat_unknown_method);
    env.add_filter("tojson", py_tojson_filter);
    env.add_function("raise_exception", |msg: String| -> std::result::Result<Value, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });
    env
}

/// Formatter matching Python's `json.dumps(x, ensure_ascii=False)` default `separators=(", ", ": ")`
/// so tool definitions and nested objects tokenize identically to HuggingFace `chat_template`.
struct PyJsonFormatter;

impl serde_json::ser::Formatter for PyJsonFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

fn py_tojson_filter(
    value: Value,
    indent: Option<Value>,
) -> std::result::Result<Value, Error> {
    let json_val = serde_json::to_value(&value).map_err(|e| {
        Error::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}"))
    })?;
    let use_pretty = match indent {
        Some(v) if v.is_true() => true,
        Some(v) => v.as_usize().is_some_and(|n| n > 0),
        None => false,
    };
    let rendered = if use_pretty {
        serde_json::to_string_pretty(&json_val)
            .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}")))?
    } else {
        let mut buf = Vec::new();
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, PyJsonFormatter);
        serde::Serialize::serialize(&json_val, &mut ser)
            .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}")))?;
        String::from_utf8(buf)
            .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson utf8: {e}")))?
    };
    Ok(Value::from_safe_string(rendered))
}

fn pycompat_unknown_method(
    _state: &State<'_, '_>,
    value: &Value,
    method: &str,
    args: &[Value],
) -> std::result::Result<Value, Error> {
    if let Some(s) = value.as_str() {
        match method {
            "startswith" => {
                let pat = arg_str(args, 0, method)?;
                return Ok(Value::from(s.starts_with(pat)));
            }
            "endswith" => {
                let pat = arg_str(args, 0, method)?;
                return Ok(Value::from(s.ends_with(pat)));
            }
            "strip" => {
                let out = match args.first().and_then(Value::as_str) {
                    Some(chars) => s.trim_matches(|c| chars.contains(c)),
                    None => s.trim(),
                };
                return Ok(Value::from(out));
            }
            "lstrip" => {
                let out = match args.first().and_then(Value::as_str) {
                    Some(chars) => s.trim_start_matches(|c| chars.contains(c)),
                    None => s.trim_start(),
                };
                return Ok(Value::from(out));
            }
            "rstrip" => {
                let out = match args.first().and_then(Value::as_str) {
                    Some(chars) => s.trim_end_matches(|c| chars.contains(c)),
                    None => s.trim_end(),
                };
                return Ok(Value::from(out));
            }
            "split" => {
                let parts: Vec<String> = match args.first().and_then(Value::as_str) {
                    Some(sep) => {
                        if let Some(maxsplit) = args.get(1).and_then(|v| v.as_usize()) {
                            s.splitn(maxsplit.saturating_add(1), sep)
                                .map(str::to_string)
                                .collect()
                        } else {
                            s.split(sep).map(str::to_string).collect()
                        }
                    }
                    None => s.split_whitespace().map(str::to_string).collect(),
                };
                return Ok(Value::from(parts));
            }
            "rsplit" => {
                let parts: Vec<String> = match args.first().and_then(Value::as_str) {
                    Some(sep) => {
                        if let Some(maxsplit) = args.get(1).and_then(|v| v.as_usize()) {
                            let mut v: Vec<String> = s
                                .rsplitn(maxsplit.saturating_add(1), sep)
                                .map(str::to_string)
                                .collect();
                            v.reverse();
                            v
                        } else {
                            s.split(sep).map(str::to_string).collect()
                        }
                    }
                    None => s.split_whitespace().map(str::to_string).collect(),
                };
                return Ok(Value::from(parts));
            }
            "splitlines" => {
                let lines: Vec<String> = s.lines().map(str::to_string).collect();
                return Ok(Value::from(lines));
            }
            "replace" => {
                let old = arg_str(args, 0, method)?;
                let new = arg_str(args, 1, method)?;
                return Ok(Value::from(s.replace(old, new)));
            }
            "lower" => return Ok(Value::from(s.to_lowercase())),
            "upper" => return Ok(Value::from(s.to_uppercase())),
            "find" => {
                let pat = arg_str(args, 0, method)?;
                let idx: i64 = s.find(pat).map(|i| i as i64).unwrap_or(-1);
                return Ok(Value::from(idx));
            }
            "count" => {
                let pat = arg_str(args, 0, method)?;
                return Ok(Value::from(s.matches(pat).count()));
            }
            _ => {}
        }
    }

    if value.kind() == minijinja::value::ValueKind::Map {
        match method {
            "get" => {
                let key = args.first().ok_or_else(|| {
                    Error::new(ErrorKind::MissingArgument, "dict.get() requires a key")
                })?;
                let found = value.get_item(key).ok().filter(|v| !v.is_undefined());
                return Ok(found.unwrap_or_else(|| args.get(1).cloned().unwrap_or(Value::from(()))));
            }
            "keys" => {
                let keys: Vec<Value> = value
                    .try_iter()
                    .map_err(|_| Error::new(ErrorKind::InvalidOperation, "keys() failed"))?
                    .collect();
                return Ok(Value::from(keys));
            }
            "values" => {
                let mut vals = Vec::new();
                if let Ok(iter) = value.try_iter() {
                    for k in iter {
                        if let Ok(v) = value.get_item(&k) {
                            vals.push(v);
                        }
                    }
                }
                return Ok(Value::from(vals));
            }
            "items" => {
                let mut pairs = Vec::new();
                if let Ok(iter) = value.try_iter() {
                    for k in iter {
                        if let Ok(v) = value.get_item(&k) {
                            pairs.push(Value::from(vec![k, v]));
                        }
                    }
                }
                return Ok(Value::from(pairs));
            }
            _ => {}
        }
    }

    Err(Error::new(
        ErrorKind::UnknownMethod,
        format!("object has no method named {method}"),
    ))
}

fn arg_str<'a>(args: &'a [Value], idx: usize, method: &str) -> std::result::Result<&'a str, Error> {
    args.get(idx)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, format!("{method}() expects string arg {idx}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tekken_preserves_the_tool_turn_before_the_next_instruction() {
        let template = ChatTemplateEngine::nemo();
        let messages: Vec<NormalizedMessage> = serde_json::from_value(serde_json::json!([
            {"role":"system","content":"Read files."}, {"role":"user","content":"Show x"},
            {"role":"assistant","content":"","tool_calls":[{"function":{"name":"read","arguments":{"file":"x"}}}]},
            {"role":"tool","content":"abc"}, {"role":"user","content":"Again"}
        ])).unwrap();
        // Low effort still emits [THINK]. Prefill the empty turn only when reasoning is off,
        // so a one-token decision reads the answer and not a control token.
        let direct = template.render_raw(&messages, None, true, false, None).unwrap();
        assert!(direct.ends_with("[INST]Again[/INST][THINK][/THINK]"));
        let history = template.render_raw(&messages, None, false, false, None).unwrap();
        assert!(history.ends_with("[INST]Again[/INST]"));
        let prompt = template.render_raw(&messages, None, true, true, Some("max")).unwrap();
        assert_eq!(prompt, r#"<s>[SYSTEM_PROMPT]Read files.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]Show x[/INST][TOOL_CALLS]read[ARGS]{"file": "x"}</s>[TOOL_RESULTS]abc[/TOOL_RESULTS][INST]Again[/INST]"#);
    }

    #[test]
    fn pixtral_row_breaks_do_not_consume_embeddings() {
        let hash = hash_image_payload(b"image");
        let image = EncodedImage { nx:2, ny:2, out_dim:1, hash, embeddings:std::sync::Arc::new(vec![1.,2.,3.,4.]) };
        let prompt = RenderedPrompt { prompt_text:String::new(),prompt_tokens:vec![TokenId(3),TokenId(10),TokenId(4)],
            message_boundaries:vec![3],image_spans:vec![ImageSpanKey{token_offset:1,token_len:1,hash}],
            image_embeds:vec![],has_images:true,starts_in_thinking:false };
        let result=expand_pixtral(prompt,&[image]).unwrap();
        assert_eq!(result.prompt_tokens, [3,10,10,12,10,10,13,4].map(TokenId));
        assert_eq!(result.message_boundaries, [8]);
        assert_eq!(result.image_embeds[1].meta.token_offset,4);
        assert_eq!(*result.image_embeds[1].embeddings,[3.,4.]);
    }

    #[test]
    fn qwen_chat_template_handles_developer_later_system_openai_tool_unwrap_and_grouped_tools() {
        let tok = VegaTokenizer::mock_byte_bpe().unwrap();
        let engine = ChatTemplateEngine::qwen_default();
        let msgs = vec![
            NormalizedMessage {
                role: "developer".into(),
                content: "You are a coding assistant.".into(),
                tool_calls: None,
                tool_call_id: None,
                image_payloads: vec![],
            },
            NormalizedMessage {
                role: "user".into(),
                content: "Check two files.".into(),
                tool_calls: None,
                tool_call_id: None,
                image_payloads: vec![],
            },
            NormalizedMessage {
                role: "system".into(),
                content: "Mid-conversation policy update.".into(),
                tool_calls: None,
                tool_call_id: None,
                image_payloads: vec![],
            },
            NormalizedMessage {
                role: "assistant".into(),
                content: "Reading files.".into(),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"main.rs\"}"
                    }
                })]),
                tool_call_id: None,
                image_payloads: vec![],
            },
            NormalizedMessage {
                role: "tool".into(),
                content: "fn main() {}".into(),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                image_payloads: vec![],
            },
            NormalizedMessage {
                role: "tool".into(),
                content: "pub mod lib;".into(),
                tool_calls: None,
                tool_call_id: Some("call_2".into()),
                image_payloads: vec![],
            },
        ];

        let rendered = engine
            .render_and_tokenize(&msgs, None, true, false, &tok)
            .unwrap();
        // 5 rendered turns (consecutive tool results grouped into ONE user turn!)
        assert_eq!(rendered.message_boundaries.len(), 5);
        assert!(rendered.message_boundaries.windows(2).all(|w| w[0] < w[1]));
        assert!(*rendered.message_boundaries.last().unwrap() < rendered.prompt_tokens.len());
        assert!(rendered.prompt_text.contains("Mid-conversation policy update."));
        assert!(rendered.prompt_text.contains(r#"{"name": "read_file", "arguments": {"path":"main.rs"}}"#));
        assert!(!rendered.prompt_text.contains(r#""type": "function""#));
        assert_eq!(rendered.prompt_text.matches("<|im_start|>user\n").count(), 2);
        assert_eq!(rendered.prompt_text.matches("<tool_response>").count(), 2);
        assert!(!rendered.starts_in_thinking);
    }

    #[test]
    fn pycompat_methods_and_preopened_thinking_and_exact_image_placeholder_spans_work() {
        let tok = VegaTokenizer::mock_byte_bpe().unwrap();
        // Custom template using Python `.strip()` / `.startswith()` and pre-opening `<think>`
        let tmpl = r#"{%- for m in messages -%}<|im_start|>{{ m.role }}
{{ m.content.strip() }}<|im_end|>
{%- endfor -%}{%- if add_generation_prompt and enable_thinking -%}<|im_start|>assistant
<think>
{%- endif -%}"#;
        let engine = ChatTemplateEngine::from_source(tmpl).unwrap();
        let msg_text = format!("prefix text {IMAGE_PLACEHOLDER} middle {IMAGE_PLACEHOLDER} suffix");
        let msgs = vec![NormalizedMessage {
            role: "user".into(),
            content: format!("  {msg_text}  "),
            tool_calls: None,
            tool_call_id: None,
            image_payloads: vec![b"imgA".to_vec(), b"imgB".to_vec()],
        }];
        let rendered = engine
            .render_and_tokenize(&msgs, None, true, true, &tok)
            .unwrap();
        assert!(rendered.starts_in_thinking);
        assert_eq!(rendered.image_spans.len(), 2);
        // Each span must cover ONLY its exact placeholder bytes, NOT ordinary text!
        for span in &rendered.image_spans {
            let decoded = tok
                .decode(
                    &rendered.prompt_tokens[span.token_offset..span.token_offset + span.token_len],
                    false,
                )
                .unwrap();
            assert_eq!(decoded, IMAGE_PLACEHOLDER);
        }
        assert_ne!(rendered.image_spans[0].hash, rendered.image_spans[1].hash);
    }

    #[test]
    fn tojson_filter_matches_python_json_dumps_separators() {
        let tok = VegaTokenizer::mock_byte_bpe().unwrap();
        let engine = ChatTemplateEngine::qwen_default();
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "required": ["city"]}
            }
        })];
        let msgs = vec![NormalizedMessage {
            role: "user".into(),
            content: "Weather?".into(),
            tool_calls: None,
            tool_call_id: None,
            image_payloads: vec![],
        }];
        let rendered = engine
            .render_and_tokenize(&msgs, Some(&tools), true, false, &tok)
            .unwrap();
        assert!(
            rendered.prompt_text.contains(r#""type": "function""#),
            "expected Python json.dumps ', ' / ': ' spacing in tojson output, got: {}",
            rendered.prompt_text
        );
        assert!(rendered.prompt_text.contains(r#""required": ["city"]"#));
    }
}
