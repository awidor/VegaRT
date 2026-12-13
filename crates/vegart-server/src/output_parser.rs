//! Splits raw model output into reasoning, visible text and tool calls, both for complete
//! (non-streaming) responses and incrementally for SSE.
//!
//! Qwen3.5 / Qwen3.8 XML tool calls
//! (`<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`)
//! go through one schema-aware state machine ([`ToolCallMachine`]) in both modes, so the
//! arguments a streaming client concatenates are byte-identical to the non-streaming
//! `arguments` string:
//! - the call header (`id`, `name`) is emitted as soon as `<function=NAME>` closes;
//! - parameters whose tool schema says `"type": "string"` stream as JSON-escaped fragments,
//!   holding back only a possible closing `\n</parameter>` / `\n</function>`;
//! - every other parameter (non-string, nullable, untyped, unknown tool) is buffered until its
//!   closing tag and converted exactly like before (JSON literal if it parses as a non-string
//!   JSON value, otherwise a string);
//! - a `</parameter>` only closes a value when whitespace and then `<parameter=`, `</function>`
//!   or `</tool_call>` follow it, so literal tags inside code values stay text.
//!
//! JSON tool calls (`<tool_call>{"name":..,"arguments":..}</tool_call>`) are still buffered until
//! a JSON-string-aware `</tool_call>` and emitted in one piece.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use uuid::Uuid;
use crate::{LlguidanceFactory, VegaTokenizer};
use vegart_core::{Result as VegaResult, VegaError};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";

/// Tags that may follow a real `</parameter>` (after optional whitespace).
const AFTER_PARAM_CLOSE: [&str; 3] = [PARAM_OPEN, FUNCTION_CLOSE, TOOL_CALL_CLOSE];
/// Tags that may follow a real `</function>` that ends a value missing its `</parameter>`.
const AFTER_FUNCTION_CLOSE: [&str; 1] = [TOOL_CALL_CLOSE];
/// Tags that end a parameter value.
const VALUE_CLOSE_TAGS: [&str; 2] = [PARAM_CLOSE, FUNCTION_CLOSE];
/// Suffixes held back while streaming a value: a trailing `\n` is stripped before a real close.
const VALUE_HOLD_TAGS: [&str; 4] = ["\n</parameter>", PARAM_CLOSE, "\n</function>", FUNCTION_CLOSE];
/// Tags recognised between parameters.
const BODY_TAGS: [&str; 3] = [PARAM_OPEN, FUNCTION_CLOSE, TOOL_CALL_CLOSE];

/// Parsed structured tool call emitted from `<tool_call>...</tool_call>` blocks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Complete non-streaming split of raw model output into reasoning, visible text, and tool calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub incomplete: bool,
}

/// How the raw XML text of one tool parameter becomes a JSON value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// The schema only allows strings: the raw text is always a JSON string and is streamed.
    String,
    /// The schema allows only strings and `null`: buffered; a literal `null` becomes JSON `null`.
    StringOrNull,
    /// Non-string, mixed, untyped, or unknown: buffered; the raw text becomes a JSON number,
    /// bool, null, array or object when it parses as one, otherwise a string.
    Inferred,
}

/// Per-request index of tool parameter kinds, built from the tool definitions the prompt was
/// rendered with (OpenAI `{"type":"function","function":{..}}` or flat `{name, parameters |
/// input_schema}` entries).
#[derive(Clone, Debug, Default)]
pub struct ToolSchemaIndex {
    tools: HashMap<String, HashMap<String, ParamKind>>,
    checks: Option<Arc<Checks>>,
}

#[derive(Debug)]
struct Checks {
    required: bool,
    factory: Arc<LlguidanceFactory>,
    tokenizer: Arc<VegaTokenizer>,
    schemas: HashMap<String, serde_json::Value>,
}

impl ToolSchemaIndex {
    pub(crate) fn checked(
        tools: &[serde_json::Value],
        required: bool,
        factory: Arc<LlguidanceFactory>,
        tokenizer: Arc<VegaTokenizer>,
    ) -> VegaResult<Self> {
        let mut index = Self::from_tools(Some(tools));
        let mut schemas = HashMap::new();
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            let name = f["name"].as_str().filter(|n| !n.trim().is_empty())
                .ok_or_else(|| VegaError::InvalidRequest("missing tool name".into()))?;
            let schema = f.get("parameters").or_else(|| f.get("input_schema"))
                .cloned().unwrap_or_else(|| serde_json::json!({"type":"object"}));
            if schemas.insert(name.to_owned(), schema).is_some() {
                return Err(VegaError::InvalidRequest("duplicate tool name".into()));
            }
        }
        index.checks = Some(Arc::new(Checks { required, factory, tokenizer, schemas }));
        Ok(index)
    }

    fn allow_tool_markup(&self) -> bool {
        self.checks.as_ref().is_none_or(|checks| !checks.schemas.is_empty())
    }

    fn validate_call(&self, call: &ParsedToolCall) -> VegaResult<()> {
        let Some(checks) = &self.checks else { return Ok(()); };
        let schema = checks.schemas.get(&call.name)
            .ok_or_else(|| VegaError::Internal("model selected an unavailable tool".into()))?;
        let args: serde_json::Value = serde_json::from_str(&call.arguments_json)
            .map_err(|_| VegaError::Internal("invalid tool argument JSON".into()))?;
        if !args.is_object() {
            return Err(VegaError::Internal("tool arguments must be an object".into()));
        }
        checks.factory.validate_arguments(schema, &args, &checks.tokenizer)
    }

    fn check_finish(&self, count: usize, incomplete: bool) -> VegaResult<()> {
        if let Some(checks) = &self.checks {
            if incomplete && !checks.schemas.is_empty() {
                return Err(VegaError::Internal("incomplete tool call".into()));
            }
            if checks.required && count == 0 {
                return Err(VegaError::Internal("model omitted the required tool call".into()));
            }
        }
        Ok(())
    }

    pub(crate) fn validate(&self, parsed: &ParsedOutput) -> VegaResult<()> {
        self.check_finish(parsed.tool_calls.len(), parsed.incomplete)?;
        for call in &parsed.tool_calls {
            self.validate_call(call)?;
        }
        Ok(())
    }

    pub fn from_tools(tools: Option<&[serde_json::Value]>) -> Self {
        let mut index = HashMap::new();
        for tool in tools.unwrap_or_default() {
            let func = tool.get("function").unwrap_or(tool);
            let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let schema = func.get("parameters").or_else(|| func.get("input_schema"));
            let mut params = HashMap::new();
            if let Some(props) = schema
                .and_then(|s| s.get("properties"))
                .and_then(|p| p.as_object())
            {
                for (key, prop) in props {
                    params.insert(key.clone(), schema_param_kind(prop));
                }
            }
            index.insert(name.to_string(), params);
        }
        Self { tools: index, checks: None }
    }

    /// Kind of `param` of `tool`; [`ParamKind::Inferred`] when either is unknown.
    pub fn param_kind(&self, tool: &str, param: &str) -> ParamKind {
        self.tools
            .get(tool)
            .and_then(|params| params.get(param))
            .copied()
            .unwrap_or(ParamKind::Inferred)
    }
}

fn schema_param_kind(schema: &serde_json::Value) -> ParamKind {
    let mut types = SchemaTypes::default();
    if !collect_schema_types(schema, &mut types, 0) {
        return ParamKind::Inferred;
    }
    match (types.string, types.null, types.other) {
        (true, false, false) => ParamKind::String,
        (true, true, false) => ParamKind::StringOrNull,
        _ => ParamKind::Inferred,
    }
}

#[derive(Default)]
struct SchemaTypes {
    string: bool,
    null: bool,
    other: bool,
}

impl SchemaTypes {
    fn add_type_name(&mut self, name: &str) {
        match name {
            "string" => self.string = true,
            "null" => self.null = true,
            _ => self.other = true,
        }
    }

    fn add_literal(&mut self, value: &serde_json::Value) {
        match value {
            serde_json::Value::String(_) => self.string = true,
            serde_json::Value::Null => self.null = true,
            _ => self.other = true,
        }
    }
}

/// Collects the JSON types a schema allows. Returns `false` when they cannot be determined
/// (no `type`/`enum`/`const`/`anyOf`/`oneOf`, `$ref`, nesting too deep, malformed).
fn collect_schema_types(schema: &serde_json::Value, types: &mut SchemaTypes, depth: usize) -> bool {
    if depth > 4 {
        return false;
    }
    let Some(obj) = schema.as_object() else {
        return false;
    };
    if let Some(ty) = obj.get("type") {
        return match ty {
            serde_json::Value::String(name) => {
                types.add_type_name(name);
                true
            }
            serde_json::Value::Array(names) if !names.is_empty() => names.iter().all(|n| {
                n.as_str().map(|name| types.add_type_name(name)).is_some()
            }),
            _ => false,
        };
    }
    if let Some(values) = obj.get("enum").and_then(|v| v.as_array()) {
        if values.is_empty() {
            return false;
        }
        values.iter().for_each(|v| types.add_literal(v));
        return true;
    }
    if let Some(value) = obj.get("const") {
        types.add_literal(value);
        return true;
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = obj.get(key).and_then(|v| v.as_array()) {
            return !branches.is_empty()
                && branches
                    .iter()
                    .all(|b| collect_schema_types(b, types, depth + 1));
        }
    }
    false
}

/// Parse complete generated output text into `(reasoning_content, visible_content, tool_calls)`
/// starting in `Normal` state, without tool schemas.
pub fn parse_complete_output(raw: &str) -> ParsedOutput {
    parse_complete_output_with_tools(raw, false, &ToolSchemaIndex::default())
}

/// Parse complete generated output text without tool schemas, optionally starting inside an
/// already-opened `<think>` block.
pub fn parse_complete_output_with_initial_thinking(
    raw: &str,
    starts_in_thinking: bool,
) -> ParsedOutput {
    parse_complete_output_with_tools(raw, starts_in_thinking, &ToolSchemaIndex::default())
}

/// Parse complete generated output text, optionally starting inside an already-opened `<think>`
/// block (when the chat template pre-opened `<think>\n` in the generation prompt). Tool call
/// arguments are byte-identical to what [`StreamingOutputParser`] streams for the same text and
/// schemas. A tool call cut off before `</function>` / `</tool_call>` stays visible text.
pub fn parse_complete_output_with_tools(
    raw: &str,
    starts_in_thinking: bool,
    tools: &ToolSchemaIndex,
) -> ParsedOutput {
    let mut reasoning_parts = Vec::new();
    let mut visible = String::new();
    let mut tool_calls = Vec::new();
    let mut incomplete = false;

    let mut rest = raw;
    if starts_in_thinking {
        if let Some(end) = rest.find(THINK_CLOSE) {
            reasoning_parts.push(rest[..end].trim().to_string());
            rest = &rest[end + THINK_CLOSE.len()..];
        } else {
            let trimmed = rest.trim().to_string();
            return ParsedOutput {
                reasoning_content: if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed)
                },
                content: String::new(),
                tool_calls: Vec::new(),
                incomplete: false,
            };
        }
    }

    while !rest.is_empty() {
        let next_think = rest.find(THINK_OPEN);
        let next_tool = if tools.allow_tool_markup() { rest.find(TOOL_CALL_OPEN) } else { None };

        match (next_think, next_tool) {
            (Some(t_pos), Some(c_pos)) if t_pos < c_pos => {
                visible.push_str(&rest[..t_pos]);
                let after = &rest[t_pos + THINK_OPEN.len()..];
                if let Some(end) = after.find(THINK_CLOSE) {
                    reasoning_parts.push(after[..end].trim().to_string());
                    rest = &after[end + THINK_CLOSE.len()..];
                } else {
                    reasoning_parts.push(after.trim().to_string());
                    break;
                }
            }
            (_, Some(c_pos)) => {
                visible.push_str(&rest[..c_pos]);
                let after = &rest[c_pos + TOOL_CALL_OPEN.len()..];
                let mut machine = ToolCallMachine::new(tool_calls.len());
                let mut deltas = Vec::new();
                let leftover = match machine.push(after, tools, &mut deltas) {
                    Some(leftover) => Some(leftover),
                    None => match machine.finish(tools, &mut deltas) {
                        (CallFinish::Complete, leftover) => leftover,
                        _ => {
                            incomplete = true;
                            // Cut off mid-call: keep the raw text visible, as before.
                            visible.push_str(&rest[c_pos..]);
                            break;
                        }
                    },
                };
                for d in deltas {
                    match d {
                        OutputDelta::Content(s) => visible.push_str(&s),
                        OutputDelta::ToolCallEnd { call, .. } => tool_calls.push(call),
                        _ => {}
                    }
                }
                match leftover {
                    Some(left) => {
                        debug_assert!(after.ends_with(left.as_str()));
                        rest = &after[after.len() - left.len()..];
                    }
                    None => break,
                }
            }
            (Some(t_pos), None) => {
                visible.push_str(&rest[..t_pos]);
                let after = &rest[t_pos + THINK_OPEN.len()..];
                if let Some(end) = after.find(THINK_CLOSE) {
                    reasoning_parts.push(after[..end].trim().to_string());
                    rest = &after[end + THINK_CLOSE.len()..];
                } else {
                    reasoning_parts.push(after.trim().to_string());
                    break;
                }
            }
            (None, None) => {
                visible.push_str(rest);
                break;
            }
        }
    }

    let reasoning_content = if reasoning_parts.is_empty() {
        None
    } else {
        let joined = reasoning_parts.join("\n").trim().to_string();
        if joined.is_empty() {
            None
        } else {
            Some(joined)
        }
    };

    ParsedOutput {
        reasoning_content,
        content: visible.trim_start_matches('\n').to_string(),
        tool_calls,
        incomplete,
    }
}

/// Find the closing `</tool_call>` tag of a JSON tool call body, respecting JSON string literals.
fn find_tool_call_close(s: &str) -> Option<usize> {
    if s.trim_start().starts_with(FUNCTION_OPEN) {
        return s.find(TOOL_CALL_CLOSE);
    }
    let bytes = s.as_bytes();
    let close_bytes = TOOL_CALL_CLOSE.as_bytes();
    if bytes.len() < close_bytes.len() {
        return None;
    }

    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else {
            if b == b'<'
                && i + close_bytes.len() <= bytes.len()
                && &bytes[i..i + close_bytes.len()] == close_bytes
            {
                return Some(i);
            }
            if b == b'"' {
                in_string = true;
            }
        }
        i += 1;
    }
    None
}

/// Parse a JSON tool call body `{"name": .., "arguments": ..}` into `(name, arguments_json)`.
fn parse_tool_call_json(body: &str) -> Option<(String, String)> {
    let val: serde_json::Value = serde_json::from_str(body).ok()?;
    let name = val.get("name")?.as_str()?.to_string();
    let args_val = val
        .get("arguments")
        .cloned()
        .unwrap_or(serde_json::json!({}));
    let arguments_json = if let Some(s) = args_val.as_str() {
        s.to_string()
    } else {
        serde_json::to_string(&args_val).ok()?
    };
    Some((name, arguments_json))
}

fn new_call_id() -> String {
    format!("call_{}", &Uuid::new_v4().simple().to_string()[..16])
}

/// JSON string escaping without the surrounding quotes. Escaping is per character, so the
/// escaped fragments of any split of `text` concatenate to the escaping of `text`.
fn json_escape_inner(text: &str) -> String {
    serde_json::to_string(text)
        .map(|s| s[1..s.len() - 1].to_string())
        .unwrap_or_default()
}

/// JSON value text of a buffered parameter, using the same rules as before streaming existed.
fn buffered_value_json(kind: ParamKind, raw: &str) -> String {
    let value = match kind {
        ParamKind::StringOrNull if raw.trim() == "null" => serde_json::Value::Null,
        ParamKind::String | ParamKind::StringOrNull => serde_json::Value::String(raw.to_string()),
        ParamKind::Inferred => match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(
                v @ (serde_json::Value::Number(_)
                | serde_json::Value::Bool(_)
                | serde_json::Value::Null
                | serde_json::Value::Array(_)
                | serde_json::Value::Object(_)),
            ) => v,
            _ => serde_json::Value::String(raw.to_string()),
        },
    };
    serde_json::to_string(&value).unwrap_or_else(|_| "null".to_string())
}

/// Earliest occurrence of any of `tags` in `buf` as `(position, tag index)`.
fn earliest_tag(buf: &str, tags: &[&str]) -> Option<(usize, usize)> {
    tags.iter()
        .enumerate()
        .filter_map(|(i, tag)| buf.find(tag).map(|p| (p, i)))
        .min()
}

/// Position `p`, moved back over one `\n` directly before it.
fn strip_one_newline_before(buf: &str, p: usize) -> usize {
    if p > 0 && buf.as_bytes()[p - 1] == b'\n' {
        p - 1
    } else {
        p
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Lookahead {
    /// Whitespace and then one of the expected tags follow: the closing tag is real.
    Real,
    /// Something else follows: the closing tag is literal value text.
    Literal,
    /// Not enough text yet to tell.
    Undecided,
}

fn classify_lookahead(after: &str, follow: &[&str]) -> Lookahead {
    let t = after.trim_start_matches([' ', '\t', '\r', '\n']);
    if t.is_empty() {
        return Lookahead::Undecided;
    }
    let mut maybe = false;
    for tag in follow {
        if t.starts_with(tag) {
            return Lookahead::Real;
        }
        if tag.starts_with(t) {
            maybe = true;
        }
    }
    if maybe {
        Lookahead::Undecided
    } else {
        Lookahead::Literal
    }
}

/// Incremental delta emitted by `StreamingOutputParser` for SSE responses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputDelta {
    Reasoning(String),
    Content(String),
    /// A tool call header: sent as soon as the function name is known.
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// The next piece of the call's arguments JSON (concatenated in order, they form it).
    ToolCallArgs { index: usize, fragment: String },
    /// The call is complete; `call.arguments_json` is the concatenation of its fragments.
    ToolCallEnd { index: usize, call: ParsedToolCall },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ValueMode {
    /// Schema string: escaped text is emitted as it arrives.
    Stream,
    /// Converted once the value is complete.
    Buffer(ParamKind),
    /// Parameter without a name: parsed and dropped.
    Discard,
}

#[derive(Clone, Debug)]
struct ValueState {
    mode: ValueMode,
    /// Whether the optional leading `\n` after `<parameter=KEY>` has been handled.
    started: bool,
    collected: String,
}

#[derive(Clone, Debug)]
enum CallPhase {
    /// Just after `<tool_call>`: XML (`<function=`) or JSON body?
    Detect,
    /// JSON or malformed body: buffered until a JSON-string-aware `</tool_call>`.
    Buffered,
    FunctionName,
    /// Between parameters.
    Body,
    ParamName,
    Value(ValueState),
    /// After `</function>`: everything up to `</tool_call>` is ignored.
    AfterFunction,
}

enum Step {
    Wait,
    Progress,
    Closed,
}

enum ValueStep {
    Wait,
    ClosedParam,
    ClosedFunction,
}

/// How a tool call block ended at end of output.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CallFinish {
    /// No header was emitted; the raw block was returned as content.
    Raw,
    /// The header was emitted but the function never closed; the arguments were closed so they
    /// stay valid JSON.
    Truncated,
    /// `</function>` (or `</tool_call>`) was seen.
    Complete,
}

/// State machine for one `<tool_call>` block, fed the text after `<tool_call>`.
#[derive(Clone, Debug)]
struct ToolCallMachine {
    phase: CallPhase,
    /// Unconsumed text (always a suffix of `raw`).
    buf: String,
    /// Everything fed so far, for the raw-text fallbacks.
    raw: String,
    index: usize,
    id: String,
    name: String,
    started: bool,
    ended: bool,
    any_param: bool,
    args: String,
}

impl ToolCallMachine {
    fn new(index: usize) -> Self {
        Self {
            phase: CallPhase::Detect,
            buf: String::new(),
            raw: String::new(),
            index,
            id: new_call_id(),
            name: String::new(),
            started: false,
            ended: false,
            any_param: false,
            args: String::new(),
        }
    }

    /// Feed more text. Returns the text after `</tool_call>` once the block has closed.
    fn push(
        &mut self,
        text: &str,
        tools: &ToolSchemaIndex,
        out: &mut Vec<OutputDelta>,
    ) -> Option<String> {
        self.raw.push_str(text);
        self.buf.push_str(text);
        self.run(tools, out, false)
    }

    /// End of output inside the block. Returns how it ended and, if it closed after all, the
    /// text after `</tool_call>`.
    fn finish(
        &mut self,
        tools: &ToolSchemaIndex,
        out: &mut Vec<OutputDelta>,
    ) -> (CallFinish, Option<String>) {
        if let Some(leftover) = self.run(tools, out, true) {
            let how = if self.started {
                CallFinish::Complete
            } else {
                CallFinish::Raw
            };
            return (how, Some(leftover));
        }
        let how = match self.phase {
            CallPhase::Detect | CallPhase::FunctionName | CallPhase::Buffered => {
                out.push(OutputDelta::Content(format!("{TOOL_CALL_OPEN}{}", self.raw)));
                CallFinish::Raw
            }
            CallPhase::AfterFunction => CallFinish::Complete,
            CallPhase::Body | CallPhase::ParamName | CallPhase::Value(_) => {
                self.close_args(out);
                CallFinish::Truncated
            }
        };
        (how, None)
    }

    fn run(
        &mut self,
        tools: &ToolSchemaIndex,
        out: &mut Vec<OutputDelta>,
        eof: bool,
    ) -> Option<String> {
        loop {
            let step = match self.phase {
                CallPhase::Detect => self.step_detect(),
                CallPhase::Buffered => self.step_buffered(out),
                CallPhase::FunctionName => self.step_function_name(out),
                CallPhase::Body => self.step_body(out),
                CallPhase::ParamName => self.step_param_name(tools, out),
                CallPhase::Value(_) => self.step_value(out, eof),
                CallPhase::AfterFunction => self.step_after_function(),
            };
            match step {
                Step::Wait => return None,
                Step::Progress => {}
                Step::Closed => return Some(std::mem::take(&mut self.buf)),
            }
        }
    }

    fn step_detect(&mut self) -> Step {
        let trimmed = self.buf.trim_start();
        if trimmed.is_empty() {
            return Step::Wait;
        }
        if trimmed.starts_with(FUNCTION_OPEN) {
            let skip = self.buf.len() - trimmed.len() + FUNCTION_OPEN.len();
            self.buf.drain(..skip);
            self.phase = CallPhase::FunctionName;
            Step::Progress
        } else if FUNCTION_OPEN.starts_with(trimmed) {
            Step::Wait
        } else {
            self.phase = CallPhase::Buffered;
            Step::Progress
        }
    }

    fn step_buffered(&mut self, out: &mut Vec<OutputDelta>) -> Step {
        let Some(end) = find_tool_call_close(&self.buf) else {
            return Step::Wait;
        };
        let body = self.buf[..end].to_string();
        self.buf.drain(..end + TOOL_CALL_CLOSE.len());
        match parse_tool_call_json(body.trim()) {
            Some((name, arguments_json)) => {
                self.start(name, out);
                self.emit_args(&arguments_json, out);
                self.end(out);
            }
            None => out.push(OutputDelta::Content(format!(
                "{TOOL_CALL_OPEN}{body}{TOOL_CALL_CLOSE}"
            ))),
        }
        Step::Closed
    }

    fn step_function_name(&mut self, out: &mut Vec<OutputDelta>) -> Step {
        let Some(gt) = self.buf.find('>') else {
            return Step::Wait;
        };
        let name = self.buf[..gt].trim().to_string();
        if name.is_empty() {
            // Not a usable call: treat the whole block as opaque text, like a bad JSON body.
            self.buf = self.raw.clone();
            self.phase = CallPhase::Buffered;
            return Step::Progress;
        }
        self.buf.drain(..gt + 1);
        self.start(name, out);
        self.phase = CallPhase::Body;
        Step::Progress
    }

    fn step_body(&mut self, out: &mut Vec<OutputDelta>) -> Step {
        let Some((pos, which)) = earliest_tag(&self.buf, &BODY_TAGS) else {
            // Text between parameters is ignored; keep only a possible partial tag.
            let hold = partial_tag_overlap(&self.buf, &BODY_TAGS);
            let cut = self.buf.len() - hold;
            self.buf.drain(..cut);
            return Step::Wait;
        };
        self.buf.drain(..pos + BODY_TAGS[which].len());
        match BODY_TAGS[which] {
            PARAM_OPEN => {
                self.phase = CallPhase::ParamName;
                Step::Progress
            }
            FUNCTION_CLOSE => {
                self.close_args(out);
                self.phase = CallPhase::AfterFunction;
                Step::Progress
            }
            _ => {
                self.close_args(out);
                self.phase = CallPhase::AfterFunction;
                Step::Closed
            }
        }
    }

    fn step_param_name(&mut self, tools: &ToolSchemaIndex, out: &mut Vec<OutputDelta>) -> Step {
        let Some(gt) = self.buf.find('>') else {
            return Step::Wait;
        };
        let key = self.buf[..gt].trim().to_string();
        self.buf.drain(..gt + 1);
        let mode = if key.is_empty() {
            ValueMode::Discard
        } else {
            let kind = tools.param_kind(&self.name, &key);
            let mut frag = String::from(if self.any_param { "," } else { "{" });
            self.any_param = true;
            frag.push_str(&serde_json::to_string(&key).unwrap_or_default());
            frag.push(':');
            let mode = if kind == ParamKind::String {
                frag.push('"');
                ValueMode::Stream
            } else {
                ValueMode::Buffer(kind)
            };
            self.emit_args(&frag, out);
            mode
        };
        self.phase = CallPhase::Value(ValueState {
            mode,
            started: false,
            collected: String::new(),
        });
        Step::Progress
    }

    fn step_value(&mut self, out: &mut Vec<OutputDelta>, eof: bool) -> Step {
        let mut vs = match std::mem::replace(&mut self.phase, CallPhase::Body) {
            CallPhase::Value(vs) => vs,
            other => {
                self.phase = other;
                return Step::Wait;
            }
        };
        match self.advance_value(&mut vs, out, eof) {
            ValueStep::Wait => {
                self.phase = CallPhase::Value(vs);
                Step::Wait
            }
            ValueStep::ClosedParam => {
                self.finish_value(&vs, out);
                self.phase = CallPhase::Body;
                Step::Progress
            }
            ValueStep::ClosedFunction => {
                self.finish_value(&vs, out);
                self.close_args(out);
                self.phase = CallPhase::AfterFunction;
                Step::Progress
            }
        }
    }

    fn advance_value(
        &mut self,
        vs: &mut ValueState,
        out: &mut Vec<OutputDelta>,
        eof: bool,
    ) -> ValueStep {
        if !vs.started {
            if self.buf.is_empty() && !eof {
                return ValueStep::Wait;
            }
            if self.buf.starts_with('\n') {
                self.buf.drain(..1);
            }
            vs.started = true;
        }
        loop {
            let Some((p, which)) = earliest_tag(&self.buf, &VALUE_CLOSE_TAGS) else {
                if eof {
                    let text = std::mem::take(&mut self.buf);
                    self.value_text(vs, &text, out);
                    return ValueStep::ClosedParam;
                }
                let hold = partial_tag_overlap(&self.buf, &VALUE_HOLD_TAGS);
                let cut = self.buf.len() - hold;
                if cut > 0 {
                    let text: String = self.buf.drain(..cut).collect();
                    self.value_text(vs, &text, out);
                }
                return ValueStep::Wait;
            };
            let is_param_close = VALUE_CLOSE_TAGS[which] == PARAM_CLOSE;
            let after = p + VALUE_CLOSE_TAGS[which].len();
            let follow: &[&str] = if is_param_close {
                &AFTER_PARAM_CLOSE
            } else {
                &AFTER_FUNCTION_CLOSE
            };
            let mut lookahead = classify_lookahead(&self.buf[after..], follow);
            if eof && lookahead == Lookahead::Undecided {
                lookahead = Lookahead::Real;
            }
            match lookahead {
                Lookahead::Real => {
                    let end = strip_one_newline_before(&self.buf, p);
                    let text = self.buf[..end].to_string();
                    self.value_text(vs, &text, out);
                    self.buf.drain(..after);
                    return if is_param_close {
                        ValueStep::ClosedParam
                    } else {
                        ValueStep::ClosedFunction
                    };
                }
                Lookahead::Literal => {
                    let text: String = self.buf.drain(..after).collect();
                    self.value_text(vs, &text, out);
                }
                Lookahead::Undecided => {
                    let end = strip_one_newline_before(&self.buf, p);
                    let text: String = self.buf.drain(..end).collect();
                    self.value_text(vs, &text, out);
                    return ValueStep::Wait;
                }
            }
        }
    }

    fn value_text(&mut self, vs: &mut ValueState, text: &str, out: &mut Vec<OutputDelta>) {
        if text.is_empty() {
            return;
        }
        match vs.mode {
            ValueMode::Stream => self.emit_args(&json_escape_inner(text), out),
            ValueMode::Buffer(_) => vs.collected.push_str(text),
            ValueMode::Discard => {}
        }
    }

    fn finish_value(&mut self, vs: &ValueState, out: &mut Vec<OutputDelta>) {
        match vs.mode {
            ValueMode::Stream => self.emit_args("\"", out),
            ValueMode::Buffer(kind) => {
                let json = buffered_value_json(kind, &vs.collected);
                self.emit_args(&json, out);
            }
            ValueMode::Discard => {}
        }
    }

    fn step_after_function(&mut self) -> Step {
        match self.buf.find(TOOL_CALL_CLOSE) {
            Some(p) => {
                self.buf.drain(..p + TOOL_CALL_CLOSE.len());
                Step::Closed
            }
            None => {
                let hold = partial_tag_overlap(&self.buf, &[TOOL_CALL_CLOSE]);
                let cut = self.buf.len() - hold;
                self.buf.drain(..cut);
                Step::Wait
            }
        }
    }

    fn start(&mut self, name: String, out: &mut Vec<OutputDelta>) {
        self.started = true;
        self.name = name;
        out.push(OutputDelta::ToolCallStart {
            index: self.index,
            id: self.id.clone(),
            name: self.name.clone(),
        });
    }

    fn emit_args(&mut self, fragment: &str, out: &mut Vec<OutputDelta>) {
        if fragment.is_empty() {
            return;
        }
        self.args.push_str(fragment);
        out.push(OutputDelta::ToolCallArgs {
            index: self.index,
            fragment: fragment.to_string(),
        });
    }

    fn close_args(&mut self, out: &mut Vec<OutputDelta>) {
        if self.ended {
            return;
        }
        let closing = if self.any_param { "}" } else { "{}" };
        self.emit_args(closing, out);
        self.end(out);
    }

    fn end(&mut self, out: &mut Vec<OutputDelta>) {
        self.ended = true;
        out.push(OutputDelta::ToolCallEnd {
            index: self.index,
            call: ParsedToolCall {
                id: self.id.clone(),
                name: self.name.clone(),
                arguments_json: self.args.clone(),
            },
        });
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ParserState {
    Normal,
    InThink,
    InToolCall,
}

/// Incremental streaming parser separating `<think>...</think>` and `<tool_call>...</tool_call>`
/// across arbitrary chunk boundaries. XML tool calls stream incrementally (see the module docs);
/// a block cut off before its function name is known is returned as content, and one cut off
/// after the header is closed with valid JSON arguments.
#[derive(Clone, Debug)]
pub struct StreamingOutputParser {
    state: ParserState,
    buf: String,
    tools: Arc<ToolSchemaIndex>,
    call: Option<ToolCallMachine>,
    /// Calls whose header has been emitted, including one in progress.
    calls_started: usize,
    failed: Option<String>,
    tool_calls: Vec<ParsedToolCall>,
}

impl Default for StreamingOutputParser {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingOutputParser {
    pub fn new() -> Self {
        Self::with_initial_thinking(false)
    }

    pub fn with_initial_thinking(starts_in_thinking: bool) -> Self {
        Self::with_tools(starts_in_thinking, Arc::new(ToolSchemaIndex::default()))
    }

    pub fn with_tools(starts_in_thinking: bool, tools: Arc<ToolSchemaIndex>) -> Self {
        Self {
            state: if starts_in_thinking {
                ParserState::InThink
            } else {
                ParserState::Normal
            },
            buf: String::new(),
            tools,
            call: None,
            calls_started: 0,
            failed: None,
            tool_calls: Vec::new(),
        }
    }

    /// Number of tool calls whose header has been emitted so far.
    pub fn tool_call_count(&self) -> usize {
        self.calls_started
    }

    /// Tool calls completed so far, in order.
    pub fn tool_calls(&self) -> &[ParsedToolCall] {
        &self.tool_calls
    }

    pub fn push(&mut self, chunk: &str) -> Vec<OutputDelta> {
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        self.drive(&mut out);
        self.record(&out);
        if self.failed.is_some() {
            return Vec::new();
        }
        coalesce(out)
    }

    pub fn finish(&mut self) -> Vec<OutputDelta> {
        let mut out = Vec::new();
        loop {
            match self.state {
                ParserState::InThink => {
                    let rem = std::mem::take(&mut self.buf);
                    if !rem.is_empty() {
                        out.push(OutputDelta::Reasoning(rem));
                    }
                    break;
                }
                ParserState::Normal => {
                    let rem = std::mem::take(&mut self.buf);
                    if !rem.is_empty() {
                        out.push(OutputDelta::Content(rem));
                    }
                    break;
                }
                ParserState::InToolCall => {
                    let mut machine = self.call.take().unwrap_or_else(|| ToolCallMachine::new(self.calls_started));
                    let pending = std::mem::take(&mut self.buf);
                    let leftover = match machine.push(&pending, &self.tools, &mut out) {
                        Some(leftover) => Some(leftover),
                        None => {
                            let (how, left) = machine.finish(&self.tools, &mut out);
                            if how != CallFinish::Complete && self.tools.checks.as_ref().is_some_and(|c| !c.schemas.is_empty()) {
                                self.failed = Some("incomplete tool call".into());
                            }
                            left
                        },
                    };
                    self.state = ParserState::Normal;
                    if machine.started {
                        self.calls_started = machine.index + 1;
                    }
                    match leftover {
                        Some(left) => {
                            self.buf = left;
                            self.drive(&mut out);
                        }
                        None => break,
                    }
                }
            }
        }
        self.state = ParserState::Normal;
        self.record(&out);
        if self.failed.is_some() {
            return Vec::new();
        }
        coalesce(out)
    }

    pub(crate) fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    pub(crate) fn check_finish(&self) -> VegaResult<()> {
        if let Some(msg) = &self.failed {
            return Err(VegaError::Internal(msg.clone()));
        }
        self.tools.check_finish(self.tool_calls.len(), self.calls_started != self.tool_calls.len())
    }

    fn record(&mut self, out: &[OutputDelta]) {
        for d in out {
            if self.failed.is_some() { break; }
            match d {
                OutputDelta::ToolCallStart { name, .. } if self.tools.checks.as_ref().is_some_and(|c| !c.schemas.contains_key(name)) => {
                    self.failed = Some("model selected an unavailable tool".into());
                }
                OutputDelta::ToolCallEnd { call, .. } => {
                    if let Err(e) = self.tools.validate_call(call) {
                        self.failed = Some(e.to_string());
                    } else {
                        self.tool_calls.push(call.clone());
                    }
                }
                _ => {}
            }
        }
    }

    fn drive(&mut self, out: &mut Vec<OutputDelta>) {
        loop {
            match self.state {
                ParserState::Normal => {
                    let think_pos = self.buf.find(THINK_OPEN);
                    let tool_pos = if self.tools.allow_tool_markup() { self.buf.find(TOOL_CALL_OPEN) } else { None };
                    match (think_pos, tool_pos) {
                        (Some(t), Some(c)) if t < c => self.enter_think(t, out),
                        (_, Some(c)) => {
                            if c > 0 {
                                out.push(OutputDelta::Content(self.buf[..c].to_string()));
                            }
                            self.buf.drain(..c + TOOL_CALL_OPEN.len());
                            self.call = Some(ToolCallMachine::new(self.calls_started));
                            self.state = ParserState::InToolCall;
                        }
                        (Some(t), None) => self.enter_think(t, out),
                        (None, None) => {
                            let hold = partial_tag_overlap(&self.buf, &[THINK_OPEN, TOOL_CALL_OPEN]);
                            let emit_len = self.buf.len().saturating_sub(hold);
                            if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                                let text: String = self.buf.drain(..emit_len).collect();
                                out.push(OutputDelta::Content(text));
                            }
                            break;
                        }
                    }
                }
                ParserState::InThink => {
                    if let Some(end) = self.buf.find(THINK_CLOSE) {
                        if end > 0 {
                            out.push(OutputDelta::Reasoning(self.buf[..end].to_string()));
                        }
                        self.buf.drain(..end + THINK_CLOSE.len());
                        self.state = ParserState::Normal;
                    } else {
                        let hold = partial_tag_overlap(&self.buf, &[THINK_CLOSE]);
                        let emit_len = self.buf.len().saturating_sub(hold);
                        if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                            let text: String = self.buf.drain(..emit_len).collect();
                            out.push(OutputDelta::Reasoning(text));
                        }
                        break;
                    }
                }
                ParserState::InToolCall => {
                    let Some(mut machine) = self.call.take() else {
                        self.state = ParserState::Normal;
                        continue;
                    };
                    let input = std::mem::take(&mut self.buf);
                    let leftover = machine.push(&input, &self.tools, out);
                    if machine.started {
                        self.calls_started = machine.index + 1;
                    }
                    match leftover {
                        Some(left) => {
                            self.buf = left;
                            self.state = ParserState::Normal;
                        }
                        None => {
                            self.call = Some(machine);
                            break;
                        }
                    }
                }
            }
        }
    }

    fn enter_think(&mut self, t: usize, out: &mut Vec<OutputDelta>) {
        if t > 0 {
            out.push(OutputDelta::Content(self.buf[..t].to_string()));
        }
        self.buf.drain(..t + THINK_OPEN.len());
        self.state = ParserState::InThink;
    }
}

/// Merge adjacent deltas of the same kind (fewer SSE events for one token's worth of text).
fn coalesce(deltas: Vec<OutputDelta>) -> Vec<OutputDelta> {
    let mut out: Vec<OutputDelta> = Vec::with_capacity(deltas.len());
    for d in deltas {
        match (out.last_mut(), d) {
            (Some(OutputDelta::Content(prev)), OutputDelta::Content(s)) => prev.push_str(&s),
            (Some(OutputDelta::Reasoning(prev)), OutputDelta::Reasoning(s)) => prev.push_str(&s),
            (
                Some(OutputDelta::ToolCallArgs {
                    index: prev_index,
                    fragment: prev,
                }),
                OutputDelta::ToolCallArgs { index, fragment },
            ) if *prev_index == index => prev.push_str(&fragment),
            (_, d) => out.push(d),
        }
    }
    out
}

fn partial_tag_overlap(buf: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    for tag in tags {
        let max_k = tag.len().saturating_sub(1).min(buf.len());
        for k in (1..=max_k).rev() {
            if buf.is_char_boundary(buf.len() - k) && buf.ends_with(&tag[..k]) {
                best = best.max(k);
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn test_tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "edit", "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"}
                }}}}),
            json!({"type": "function", "function": {"name": "write", "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}),
            json!({"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                               "units": {"enum": ["c", "f"]},
                               "note": {"type": ["string", "null"]},
                               "tags": {"type": "array", "items": {"type": "string"}}}}}}),
            // Untyped schema: every parameter is inferred and buffered.
            json!({"type": "function", "function": {"name": "untyped", "parameters": {
                "type": "object", "properties": {"a": {}, "b": {"description": "x"}}}}}),
            // Anthropic-style flat definition.
            json!({"name": "flat", "input_schema": {"type": "object", "properties": {
                "q": {"type": "string"}, "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}),
        ]
    }

    fn index() -> Arc<ToolSchemaIndex> {
        Arc::new(ToolSchemaIndex::from_tools(Some(&test_tools())))
    }

    #[derive(Debug, Default, Clone, PartialEq)]
    struct Streamed {
        reasoning: String,
        content: String,
        /// `(id, name, concatenated fragments, End payload)`.
        calls: Vec<(String, String, String, Option<ParsedToolCall>)>,
        arg_events: usize,
    }

    fn apply(acc: &mut Streamed, deltas: Vec<OutputDelta>) {
        for d in deltas {
            match d {
                OutputDelta::Reasoning(s) => acc.reasoning.push_str(&s),
                OutputDelta::Content(s) => acc.content.push_str(&s),
                OutputDelta::ToolCallStart { index, id, name } => {
                    assert_eq!(index, acc.calls.len(), "call indices are dense and ordered");
                    acc.calls.push((id, name, String::new(), None));
                }
                OutputDelta::ToolCallArgs { index, fragment } => {
                    assert!(!fragment.is_empty());
                    let call = &mut acc.calls[index];
                    assert!(call.3.is_none(), "args after end");
                    call.2.push_str(&fragment);
                    acc.arg_events += 1;
                }
                OutputDelta::ToolCallEnd { index, call } => {
                    let entry = &mut acc.calls[index];
                    assert!(entry.3.is_none(), "double end");
                    assert_eq!(entry.0, call.id);
                    assert_eq!(entry.1, call.name);
                    assert_eq!(entry.2, call.arguments_json, "End carries the concatenated args");
                    entry.3 = Some(call);
                }
            }
        }
    }

    fn stream_pieces(pieces: &[&str], starts_in_thinking: bool, tools: Arc<ToolSchemaIndex>) -> Streamed {
        let mut p = StreamingOutputParser::with_tools(starts_in_thinking, tools);
        let mut acc = Streamed::default();
        for piece in pieces {
            let d = p.push(piece);
            apply(&mut acc, d);
        }
        let d = p.finish();
        apply(&mut acc, d);
        assert_eq!(p.tool_call_count(), acc.calls.len());
        let ended: Vec<_> = acc.calls.iter().filter_map(|c| c.3.clone()).collect();
        assert_eq!(p.tool_calls(), ended.as_slice());
        acc
    }

    /// Split `s` at char boundaries into pieces of pseudo-random byte lengths in `1..=max`.
    fn random_pieces(s: &str, seed: u64, max: usize) -> Vec<&str> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut out = Vec::new();
        let mut i = 0;
        while i < s.len() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut j = (i + 1 + (state >> 33) as usize % max).min(s.len());
            while !s.is_char_boundary(j) {
                j += 1;
            }
            out.push(&s[i..j]);
            i = j;
        }
        out
    }

    fn char_pieces(s: &str) -> Vec<&str> {
        s.char_indices().map(|(i, c)| &s[i..i + c.len_utf8()]).collect()
    }

    fn chunkings(s: &str) -> Vec<Vec<&str>> {
        let mut all = vec![vec![s], char_pieces(s)];
        for (seed, max) in [(1u64, 2usize), (2, 3), (3, 5), (4, 8), (5, 17), (6, 64)] {
            all.push(random_pieces(s, seed, max));
        }
        all
    }

    const BIG_CODE: &str = "fn main() {\n    let s = \"quote \\\" and backslash \\\\ and tab\\t\";\n\tprintln!(\"{s} {}\", '\\n');\n    // 日本語のコメント 🚀 emoji ünïcödé\n    let html = \"<div class=\\\"x\\\">a</div>\";\n    let tag = \"<parameter=fake>\"; // fake tag text\n    let close = \"</parameter>\"; // literal close, followed by a quote\n    let f = \"</function>\";\n    let t = \"</tool_call>\";\n    let ctl = \"\u{1}\u{7f}\r\n\";\n}\n";

    fn corpus() -> Vec<(&'static str, String, bool)> {
        let edit = format!(
            "<think>\nI will edit the file.\n</think>\n\n<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=old_string>\n{BIG_CODE}\n</parameter>\n<parameter=new_string>\n{}\n</parameter>\n<parameter=replace_all>\nfalse\n</parameter>\n</function>\n</tool_call>",
            BIG_CODE.replace("main", "entry")
        );
        vec![
            ("edit_big_code", edit, false),
            (
                "weather_mixed_types",
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=units>\nc\n</parameter>\n<parameter=note>\nnull\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>".into(),
                false,
            ),
            (
                "string_param_that_looks_like_json",
                "<tool_call>\n<function=write>\n<parameter=path>\n42\n</parameter>\n<parameter=content>\n{\"a\": 1, \"b\": [true, null]}\n</parameter>\n</function>\n</tool_call>".into(),
                false,
            ),
            (
                "multiple_calls_with_text_between",
                "Let me look.\n<tool_call>\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nline1\nline2\n\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=note>\nbring an umbrella\n</parameter>\n</function>\n</tool_call>\nDone.".into(),
                false,
            ),
            (
                "preopened_thinking_then_call",
                "reasoning about <tags> here\n</think>\n\n<tool_call>\n<function=flat>\n<parameter=q>\nwhat is </parameter> in XML?\n</parameter>\n<parameter=opt>\nnull\n</parameter>\n</function>\n</tool_call>".into(),
                true,
            ),
            (
                "untyped_schema",
                "<tool_call>\n<function=untyped>\n<parameter=a>\n{\"k\": [1, 2]}\n</parameter>\n<parameter=b>\nplain text\n</parameter>\n</function>\n</tool_call>".into(),
                false,
            ),
            (
                "unknown_tool",
                "<tool_call>\n<function=mystery>\n<parameter=x>\n12.5\n</parameter>\n<parameter=y>\nhello\n</parameter>\n</function>\n</tool_call>".into(),
                false,
            ),
            (
                "json_format_call",
                "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"b.txt\", \"content\": \"literal </tool_call> tag\"}}\n</tool_call>".into(),
                false,
            ),
            (
                "missing_param_close_before_function_close",
                "<tool_call>\n<function=write>\n<parameter=path>\nc.txt\n</parameter>\n<parameter=content>\nno close tag\n</function>\n</tool_call>".into(),
                false,
            ),
            (
                "missing_tool_call_close",
                "<tool_call>\n<function=write>\n<parameter=path>\nd.txt\n</parameter>\n</function>\n".into(),
                false,
            ),
            (
                "empty_and_duplicate_params",
                "<tool_call>\n<function=write>\n<parameter=>\nignored\n</parameter>\n<parameter=path>\nfirst\n</parameter>\n<parameter=path>\nsecond\n</parameter>\n</function>\n</tool_call>".into(),
                false,
            ),
            (
                "no_params_and_junk_between",
                "<tool_call>\n<function=write>\njunk text\n</function>\n</tool_call>".into(),
                false,
            ),
            (
                "empty_function_name_falls_back_to_text",
                "<tool_call>\n<function=>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>after".into(),
                false,
            ),
            (
                "value_without_leading_newline_and_crlf",
                "<tool_call><function=write><parameter=path>e.txt</parameter><parameter=content>\r\nwin\r\n</parameter></function></tool_call>".into(),
                false,
            ),
            (
                "value_with_only_newlines",
                "<tool_call>\n<function=write>\n<parameter=path>\n\n</parameter>\n<parameter=content>\n\n\n</parameter>\n</function>\n</tool_call>".into(),
                false,
            ),
        ]
    }

    fn complete_calls(raw: &str, starts_in_thinking: bool) -> ParsedOutput {
        parse_complete_output_with_tools(raw, starts_in_thinking, &index())
    }

    #[test]
    fn streamed_arguments_equal_complete_arguments_for_every_chunking() {
        for (name, raw, sit) in corpus() {
            let complete = complete_calls(&raw, sit);
            for call in &complete.tool_calls {
                let v: Value = serde_json::from_str(&call.arguments_json)
                    .unwrap_or_else(|e| panic!("{name}: invalid args {}: {e}", call.arguments_json));
                assert!(v.is_object(), "{name}");
            }
            for pieces in chunkings(&raw) {
                let s = stream_pieces(&pieces, sit, index());
                assert_eq!(s.calls.len(), complete.tool_calls.len(), "{name}: call count");
                for (streamed, whole) in s.calls.iter().zip(&complete.tool_calls) {
                    assert_eq!(streamed.1, whole.name, "{name}");
                    assert_eq!(streamed.2, whole.arguments_json, "{name}: byte-identical args");
                    assert!(streamed.3.is_some(), "{name}: every call ends");
                }
                assert_eq!(s.content.trim(), complete.content.trim(), "{name}: content");
                assert_eq!(
                    s.reasoning.trim(),
                    complete.reasoning_content.clone().unwrap_or_default().trim(),
                    "{name}: reasoning"
                );
            }
        }
    }

    #[test]
    fn complete_parser_values_match_the_schema() {
        let by_name: HashMap<_, _> = corpus().into_iter().map(|(n, r, s)| (n, (r, s))).collect();
        let args = |name: &str, call: usize| -> Value {
            let (raw, sit) = &by_name[name];
            let parsed = complete_calls(raw, *sit);
            serde_json::from_str(&parsed.tool_calls[call].arguments_json).unwrap()
        };

        let edit = args("edit_big_code", 0);
        assert_eq!(edit["path"], "src/main.rs");
        assert_eq!(edit["old_string"], BIG_CODE);
        assert_eq!(edit["new_string"], BIG_CODE.replace("main", "entry"));
        assert_eq!(edit["replace_all"], false);

        let w = args("weather_mixed_types", 0);
        assert_eq!(w, json!({"city": "Tokyo", "days": 3, "units": "c", "note": null, "tags": ["a", "b"]}));

        // Schema strings stay strings even when the text is valid JSON.
        let s = args("string_param_that_looks_like_json", 0);
        assert_eq!(s["path"], "42");
        assert_eq!(s["content"], "{\"a\": 1, \"b\": [true, null]}");

        let (raw, sit) = &by_name["multiple_calls_with_text_between"];
        let multi = complete_calls(raw, *sit);
        assert_eq!(multi.tool_calls.len(), 2);
        assert_eq!(multi.content, "Let me look.\n\n\nDone.");
        let c0: Value = serde_json::from_str(&multi.tool_calls[0].arguments_json).unwrap();
        assert_eq!(c0["content"], "line1\nline2\n");
        let c1: Value = serde_json::from_str(&multi.tool_calls[1].arguments_json).unwrap();
        assert_eq!(c1, json!({"city": "Paris", "note": "bring an umbrella"}));

        let (raw, sit) = &by_name["preopened_thinking_then_call"];
        let think = complete_calls(raw, *sit);
        assert_eq!(think.reasoning_content.as_deref(), Some("reasoning about <tags> here"));
        let q: Value = serde_json::from_str(&think.tool_calls[0].arguments_json).unwrap();
        assert_eq!(q, json!({"q": "what is </parameter> in XML?", "opt": null}));

        assert_eq!(args("untyped_schema", 0), json!({"a": {"k": [1, 2]}, "b": "plain text"}));
        assert_eq!(args("unknown_tool", 0), json!({"x": 12.5, "y": "hello"}));
        assert_eq!(
            args("json_format_call", 0),
            json!({"path": "b.txt", "content": "literal </tool_call> tag"})
        );
        assert_eq!(
            args("missing_param_close_before_function_close", 0),
            json!({"path": "c.txt", "content": "no close tag"})
        );
        assert_eq!(args("missing_tool_call_close", 0), json!({"path": "d.txt"}));
        assert_eq!(args("empty_and_duplicate_params", 0), json!({"path": "second"}));
        assert_eq!(args("no_params_and_junk_between", 0), json!({}));
        assert_eq!(
            args("value_without_leading_newline_and_crlf", 0),
            json!({"path": "e.txt", "content": "\r\nwin\r"})
        );
        assert_eq!(args("value_with_only_newlines", 0), json!({"path": "", "content": "\n"}));

        let (raw, _) = &by_name["empty_function_name_falls_back_to_text"];
        let fallback = complete_calls(raw, false);
        assert!(fallback.tool_calls.is_empty());
        assert_eq!(fallback.content, raw.as_str());
    }

    #[test]
    fn header_is_sent_at_function_name_and_string_values_stream_with_small_holdback() {
        let value = BIG_CODE.repeat(4);
        let raw = format!(
            "<tool_call>\n<function=write>\n<parameter=path>\nx.rs\n</parameter>\n<parameter=content>\n{value}\n</parameter>\n</function>\n</tool_call>"
        );
        let mut p = StreamingOutputParser::with_tools(false, index());
        let mut acc = Streamed::default();
        let header_end = raw.find("<function=write>").unwrap() + "<function=write>".len();
        let value_start = raw.find(&value).unwrap();
        let value_end = value_start + value.len();
        let mut fed = 0usize;
        for piece in char_pieces(&raw) {
            let d = p.push(piece);
            apply(&mut acc, d);
            fed += piece.len();
            if fed >= header_end {
                assert_eq!(acc.calls.len(), 1, "header right after `<function=write>`");
            } else {
                assert!(acc.calls.is_empty());
            }
            if fed > value_start && fed <= value_end {
                // Everything fed so far, minus at most a held-back `\n</parameter` prefix, is out.
                let streamed = &acc.calls[0].2;
                let prefix_json = "{\"path\":\"x.rs\",\"content\":\"";
                assert!(streamed.starts_with(prefix_json));
                let emitted: String = serde_json::from_str(&format!("\"{}\"", &streamed[prefix_json.len()..])).unwrap();
                let fed_value = &raw[value_start..fed];
                assert!(fed_value.starts_with(&emitted));
                assert!(
                    fed_value.len() - emitted.len() <= "\n</parameter".len(),
                    "held back {} bytes",
                    fed_value.len() - emitted.len()
                );
            }
        }
        apply(&mut acc, p.finish());
        assert!(acc.arg_events > value.chars().count() / 2, "value streamed in many pieces");
        let args: Value = serde_json::from_str(&acc.calls[0].2).unwrap();
        assert_eq!(args["content"], value.as_str());
    }

    #[test]
    fn non_string_and_ambiguous_values_are_buffered_until_their_close_tag() {
        let raw = "<tool_call>\n<function=get_weather>\n<parameter=days>\n12345\n</parameter>\n<parameter=note>\nnull\n</parameter>\n</function>\n</tool_call>";
        let mut p = StreamingOutputParser::with_tools(false, index());
        let mut acc = Streamed::default();
        for piece in char_pieces(raw) {
            apply(&mut acc, p.push(piece));
            let args = acc.calls.first().map(|c| c.2.as_str()).unwrap_or("");
            // A buffered value never shows up partially: "1234" without its last digit.
            assert!(!args.contains("1234") || args.contains("12345"));
            assert!(!args.contains("nul") || args.contains("null"));
        }
        apply(&mut acc, p.finish());
        let args: Value = serde_json::from_str(&acc.calls[0].2).unwrap();
        assert_eq!(args, json!({"days": 12345, "note": null}));
    }

    #[test]
    fn truncation_at_any_point_never_yields_invalid_json_or_panics() {
        for (name, raw, sit) in corpus() {
            let boundaries: Vec<usize> = (0..=raw.len()).filter(|&i| raw.is_char_boundary(i)).collect();
            let step = if raw.len() > 600 { 7 } else { 1 };
            for (n, &cut) in boundaries.iter().enumerate() {
                if n % step != 0 && cut != raw.len() {
                    continue;
                }
                let prefix = &raw[..cut];
                for pieces in [random_pieces(prefix, cut as u64, 9), vec![prefix]] {
                    let s = stream_pieces(&pieces, sit, index());
                    for call in &s.calls {
                        assert!(call.3.is_some(), "{name}@{cut}: call never ended");
                        let v: Value = serde_json::from_str(&call.2).unwrap_or_else(|e| {
                            panic!("{name}@{cut}: invalid streamed JSON {:?}: {e}", call.2)
                        });
                        assert!(v.is_object());
                    }
                }
                let complete = complete_calls(prefix, sit);
                for call in &complete.tool_calls {
                    let v: Value = serde_json::from_str(&call.arguments_json).unwrap();
                    assert!(v.is_object());
                }
            }
        }
    }

    #[test]
    fn complete_parser_keeps_calls_cut_off_mid_function_as_text() {
        let raw = "Text<tool_call>\n<function=write>\n<parameter=path>\nf.txt\n</parameter>\n<parameter=content>\npartial";
        let parsed = complete_calls(raw, false);
        assert!(parsed.tool_calls.is_empty());
        assert_eq!(parsed.content, raw);

        // Streaming already sent the header, so it closes the call with valid JSON instead.
        let s = stream_pieces(&char_pieces(raw), false, index());
        assert_eq!(s.content, "Text");
        assert_eq!(s.calls.len(), 1);
        let args: Value = serde_json::from_str(&s.calls[0].2).unwrap();
        assert_eq!(args, json!({"path": "f.txt", "content": "partial"}));

        // Cut before the function name is known: raw text, as before.
        let early = "Hi<tool_call>\n<function=wri";
        let s = stream_pieces(&char_pieces(early), false, index());
        assert!(s.calls.is_empty());
        assert_eq!(s.content, early);
        assert_eq!(complete_calls(early, false).content, early);
    }

    #[test]
    fn schema_index_classifies_parameter_kinds() {
        let idx = ToolSchemaIndex::from_tools(Some(&test_tools()));
        assert_eq!(idx.param_kind("edit", "path"), ParamKind::String);
        assert_eq!(idx.param_kind("edit", "replace_all"), ParamKind::Inferred);
        assert_eq!(idx.param_kind("get_weather", "units"), ParamKind::String);
        assert_eq!(idx.param_kind("get_weather", "note"), ParamKind::StringOrNull);
        assert_eq!(idx.param_kind("get_weather", "tags"), ParamKind::Inferred);
        assert_eq!(idx.param_kind("untyped", "a"), ParamKind::Inferred);
        assert_eq!(idx.param_kind("flat", "q"), ParamKind::String);
        assert_eq!(idx.param_kind("flat", "opt"), ParamKind::StringOrNull);
        assert_eq!(idx.param_kind("flat", "missing"), ParamKind::Inferred);
        assert_eq!(idx.param_kind("nope", "q"), ParamKind::Inferred);
        let mixed = json!({"type": ["string", "integer"]});
        assert_eq!(schema_param_kind(&mixed), ParamKind::Inferred);
        assert_eq!(schema_param_kind(&json!({"$ref": "#/defs/x"})), ParamKind::Inferred);
        assert_eq!(schema_param_kind(&json!({"const": "only"})), ParamKind::String);
    }

    #[test]
    fn streaming_and_complete_parser_split_think_text_and_tool_calls() {
        let raw = "<think>step 1</think>Answer:<tool_call>{\"name\":\"ls\",\"arguments\":{\"dir\":\".\"}}</tool_call>";
        let parsed = parse_complete_output(raw);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("step 1"));
        assert_eq!(parsed.content, "Answer:");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "ls");

        let pieces: Vec<&str> = raw
            .as_bytes()
            .chunks(2)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let s = stream_pieces(&pieces, false, Arc::new(ToolSchemaIndex::default()));
        assert_eq!(s.reasoning, "step 1");
        assert_eq!(s.content, "Answer:");
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].1, "ls");
        assert_eq!(s.calls[0].2, parsed.tool_calls[0].arguments_json);
    }

    #[test]
    fn parser_handles_preopened_think_quoted_tool_close_and_truncated_stream() {
        let raw = "deliberating...</think>\nFinal answer.";
        let parsed = parse_complete_output_with_initial_thinking(raw, true);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("deliberating..."));
        assert_eq!(parsed.content, "Final answer.");

        let s = stream_pieces(&[raw], true, Arc::new(ToolSchemaIndex::default()));
        assert!(s.calls.is_empty());
        assert_eq!(s.reasoning, "deliberating...");
        assert_eq!(s.content, "\nFinal answer.");

        // A literal `</tool_call>` inside a JSON argument string does not close the call early.
        let nested = r#"<tool_call>{"name":"write","arguments":{"body":"literal </tool_call> tag"}}</tool_call>"#;
        let parsed2 = parse_complete_output(nested);
        assert_eq!(parsed2.tool_calls.len(), 1);
        assert_eq!(parsed2.tool_calls[0].name, "write");
        assert!(parsed2.tool_calls[0].arguments_json.contains("</tool_call>"));
        let s2 = stream_pieces(&[nested], false, Arc::new(ToolSchemaIndex::default()));
        assert_eq!(s2.calls.len(), 1);
        assert!(s2.content.is_empty());

        // A truncated JSON tool call keeps its `<tool_call>` opening tag as text.
        let s3 = stream_pieces(&["<tool_call>{\"name\":\"cut"], false, Arc::new(ToolSchemaIndex::default()));
        assert!(s3.calls.is_empty());
        assert_eq!(s3.content, "<tool_call>{\"name\":\"cut");
    }

    #[test]
    fn parser_supports_qwen38_xml_tool_calls_without_schemas() {
        let raw = "<think>Check Tokyo weather.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_complete_output(raw);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Check Tokyo weather."));
        assert!(parsed.content.trim().is_empty());
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments_json, r#"{"city":"Tokyo","days":3}"#);

        let pieces: Vec<&str> = raw
            .as_bytes()
            .chunks(3)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let s = stream_pieces(&pieces, false, Arc::new(ToolSchemaIndex::default()));
        assert_eq!(s.reasoning, "Check Tokyo weather.");
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].2, parsed.tool_calls[0].arguments_json);
    }
}
