//! OpenAI Decisions and System One share a single, non-thinking next-token read per question.
use std::collections::HashSet;

use axum::Json;
use axum::extract::{State, rejection::JsonRejection};
use axum::response::{IntoResponse, Response};
use futures_util::{StreamExt, TryStreamExt, stream};
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;
use vegart_core::sampling::SamplingParams;
use vegart_core::{Result, TokenId, VegaError};
use vegart_runtime::{FinishReason, GeneratedTokenEvent, InferenceRequest, SequenceEvent};

use super::openai::{
    alloc_req_id, api_error_response, encode_and_expand_images, resolve_image_url,
    unix_timestamp_secs,
};
use crate::chat_template::{IMAGE_PLACEHOLDER, NormalizedMessage};
use crate::router::AppState;
use crate::tokenizer::VegaTokenizer;

fn invalid(msg: impl Into<String>) -> VegaError {
    VegaError::InvalidRequest(msg.into())
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Decisions {
    model: String,
    input: Value,
    questions: Vec<Question>,
    safety_identifier: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Question {
    Predicate {
        name: Option<String>,
        instructions: Value,
    },
    Choice {
        name: Option<String>,
        instructions: Value,
        choices: Vec<Choice>,
    },
    Score {
        name: Option<String>,
        instructions: Value,
        levels: Vec<Level>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Choice {
    value: Value,
    description: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Level {
    label: String,
    description: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SystemOne {
    model: Option<String>,
    state: Value,
    questions: IndexMap<String, SystemQuestion>,
    #[serde(default)]
    images: Vec<String>,
    chat_template_kwargs: Option<TemplateOptions>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TemplateOptions {
    enable_thinking: bool,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum SystemQuestion {
    Noul {
        instructions: Value,
        criteria: Option<BinaryCriteria>,
    },
    Choice {
        instructions: Value,
        criteria: IndexMap<String, Value>,
    },
    Score {
        instructions: Value,
        criteria: Vec<Value>,
    },
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct BinaryCriteria {
    #[serde(rename = "true")]
    yes: Option<Value>,
    #[serde(rename = "false")]
    no: Option<Value>,
}

#[derive(Debug, Default)]
struct Content {
    text: String,
    images: Vec<String>,
}

fn string<'a>(item: &'a Value, key: &str) -> Result<&'a str> {
    item[key]
        .as_str()
        .ok_or_else(|| invalid(format!("expected string {key}")))
}

fn describe(value: &Value) -> Result<String> {
    match value {
        Value::String(s) => Ok(s.clone()),
        Value::Object(_) | Value::Array(_) => Ok(value.to_string()),
        _ => Err(invalid("expected text, an object or an array")),
    }
}

impl Content {
    fn parts(&mut self, value: &Value, role: &str) -> Result<()> {
        if let Some(text) = value.as_str() {
            self.text.push_str(text);
            return Ok(());
        }
        let parts = value
            .as_array()
            .ok_or_else(|| invalid("expected text or content parts"))?;
        if parts.is_empty() || parts.len() > 16384 {
            return Err(invalid("expected 1 to 16384 content parts"));
        }
        for part in parts {
            if !part["prompt_cache_breakpoint"].is_null() {
                return Err(invalid("explicit cache breakpoints are unsupported"));
            }
            match string(part, "type")? {
                "input_text" if role != "assistant" => self.text.push_str(string(part, "text")?),
                "output_text" if role == "assistant" => self.text.push_str(string(part, "text")?),
                "refusal" if role == "assistant" => self.text.push_str(string(part, "refusal")?),
                "input_json" if role == "user" => {
                    let data = &part["data"];
                    if !data.is_object()
                        && !data
                            .as_array()
                            .is_some_and(|a| a.iter().all(Value::is_object))
                    {
                        return Err(invalid("input_json requires an object or array of objects"));
                    }
                    let text = data.to_string();
                    if text.len() > 262144 {
                        return Err(invalid("input_json exceeds 256 KiB"));
                    }
                    self.text.push_str(&text);
                }
                "input_image" if matches!(role, "user" | "tool") => {
                    self.images.push(string(part, "image_url")?.to_owned());
                    self.text.push_str(IMAGE_PLACEHOLDER);
                }
                _ => return Err(invalid("unsupported decision content part for this role")),
            }
        }
        Ok(())
    }

    // Keep the entire transcript as evidence inside a user turn. Never execute
    // calls or promote a message in the transcript to a live system instruction.
    fn evidence(input: &Value) -> Result<Self> {
        let mut content = Self::default();
        if let Some(s) = input.as_str() {
            content.text.push_str(s);
            return Ok(content);
        }
        let items = input
            .as_array()
            .ok_or_else(|| invalid("expected input text or messages"))?;
        let mut calls = HashSet::new();
        for item in items {
            if !content.text.is_empty() {
                content.text.push('\n');
            }
            let kind = item
                .get("type")
                .map(|_| string(item, "type"))
                .transpose()?
                .unwrap_or("message");
            match kind {
                "message" => {
                    let role = string(item, "role")?;
                    if !matches!(role, "system" | "developer" | "user" | "assistant") {
                        return Err(invalid("invalid decision message role"));
                    }
                    if items.len() > 1 || role != "user" {
                        content.text.push_str(&format!("{role}: "));
                    }
                    content.parts(&item["content"], role)?;
                }
                "function_call" | "custom_tool_call" => {
                    let id = string(item, "call_id")?;
                    if id.is_empty() || !calls.insert((kind, id)) {
                        return Err(invalid("invalid call_id"));
                    }
                    let name = string(item, "name")?;
                    let args = string(
                        item,
                        if kind == "function_call" {
                            "arguments"
                        } else {
                            "input"
                        },
                    )?;
                    content
                        .text
                        .push_str(&format!("{kind} {id} {name}: {args}"));
                }
                "function_call_output" | "custom_tool_call_output" => {
                    let id = string(item, "call_id")?;
                    if !calls.remove(&(kind.trim_end_matches("_output"), id)) {
                        return Err(invalid("tool output requires a matching call_id"));
                    }
                    content.text.push_str(&format!("{kind} {id}: "));
                    content.parts(&item["output"], "tool")?;
                }
                _ => return Err(invalid("unsupported decision input item")),
            }
        }
        Ok(content)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Predicate,
    Choice,
    Score,
}

#[derive(Debug)]
struct Read {
    name: Option<String>,
    kind: Kind,
    instructions: Content,
    values: Vec<Value>,
    options: Vec<String>,
    token_ids: Vec<TokenId>,
}

fn with_description(label: String, description: Option<String>) -> String {
    match description {
        Some(desc) if !desc.is_empty() => format!("{label} - {desc}"),
        _ => label,
    }
}

impl Read {
    fn parse(question: Question) -> Result<Self> {
        let (name, instructions, kind, values, options) = match question {
            Question::Predicate { name, instructions } => {
                (name, instructions, Kind::Predicate, vec![], vec![])
            }
            Question::Choice {
                name,
                instructions,
                choices,
            } => {
                if !(2..=255).contains(&choices.len()) {
                    return Err(invalid("expected 2 to 255 choices"));
                }
                let mut values = Vec::new();
                let mut options = Vec::new();
                for Choice { value, description } in choices {
                    if !(value.is_string() || value.is_boolean()) || values.contains(&value) {
                        return Err(invalid("choice values must be unique strings or booleans"));
                    }
                    let label = value
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| value.to_string());
                    options.push(with_description(label, description));
                    values.push(value);
                }
                (name, instructions, Kind::Choice, values, options)
            }
            Question::Score {
                name,
                instructions,
                levels,
            } => {
                let (values, options) = levels
                    .into_iter()
                    .map(|l| (json!(l.label), with_description(l.label, l.description)))
                    .unzip();
                (name, instructions, Kind::Score, values, options)
            }
        };
        let mut content = Content::default();
        content.parts(&instructions, "user")?;
        Ok(Self {
            name,
            kind,
            instructions: content,
            values,
            options,
            token_ids: vec![],
        })
    }

    fn system(name: String, question: SystemQuestion) -> Result<Self> {
        if name.trim().is_empty() {
            return Err(invalid("question keys cannot be blank"));
        }
        let (instructions, kind, values, options) = match question {
            SystemQuestion::Noul {
                instructions,
                criteria,
            } => {
                let c = criteria.unwrap_or_default();
                let options = match (c.yes.as_ref(), c.no.as_ref()) {
                    (None, None) => vec![],
                    (yes, no) => vec![
                        yes.map(describe)
                            .transpose()?
                            .unwrap_or_else(|| "True".into()),
                        no.map(describe)
                            .transpose()?
                            .unwrap_or_else(|| "False".into()),
                    ],
                };
                (instructions, Kind::Predicate, vec![], options)
            }
            SystemQuestion::Choice {
                instructions,
                criteria,
            } => {
                if !(1..=255).contains(&criteria.len()) {
                    return Err(invalid("expected 1 to 255 criteria"));
                }
                let mut values = Vec::new();
                let mut options = Vec::new();
                for (key, desc) in criteria {
                    if key.trim().is_empty() {
                        return Err(invalid("blank choice key"));
                    }
                    values.push(Value::String(key.clone()));
                    options.push(with_description(
                        key,
                        if desc.is_null() {
                            None
                        } else {
                            Some(describe(&desc)?)
                        },
                    ));
                }
                (instructions, Kind::Choice, values, options)
            }
            SystemQuestion::Score {
                instructions,
                criteria,
            } => {
                let options = criteria.iter().map(describe).collect::<Result<_>>()?;
                (instructions, Kind::Score, criteria, options)
            }
        };
        Ok(Self {
            name: Some(name),
            kind,
            instructions: Content {
                text: describe(&instructions)?,
                images: vec![],
            },
            values,
            options,
            token_ids: vec![],
        })
    }

    fn prepare(&mut self, tokenizer: &VegaTokenizer) -> Result<()> {
        if self.instructions.text.trim().is_empty() {
            return Err(invalid("empty instructions"));
        }
        if self.kind == Kind::Score && !(2..=10).contains(&self.options.len()) {
            return Err(invalid("expected 2 to 10 score levels"));
        }
        let mut labels = Vec::new();
        let mut add = |label: String| -> Result<usize> {
            let ids = tokenizer.encode(&label, false)?;
            if let [id] = ids.as_slice() {
                if !tokenizer.is_special_token(*id)
                    && tokenizer.raw_token_bytes(*id) == Some(label.as_bytes())
                {
                    labels.push(label);
                    self.token_ids.push(*id);
                }
            }
            Ok(labels.len())
        };
        match self.kind {
            Kind::Predicate => {
                if tokenizer.token_to_id("Yes").is_some() && tokenizer.token_to_id("No").is_some() {
                    add("Yes".into())?;
                    add("No".into())?;
                } else {
                    add("Y".into())?;
                    add("N".into())?;
                }
            }
            Kind::Score => {
                for i in 0..self.options.len() {
                    add(i.to_string())?;
                }
            }
            Kind::Choice => {
                let alphabet = ('A'..='Z')
                    .map(|c| c.to_string())
                    .chain(('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}"))));
                for label in alphabet {
                    if add(label)? == self.options.len() {
                        break;
                    }
                }
            }
        }
        let expected = if self.kind == Kind::Predicate {
            2
        } else {
            self.options.len()
        };
        if labels.len() != expected {
            return Err(invalid(
                "tokenizer lacks enough distinct single-token labels",
            ));
        }
        if self.kind == Kind::Predicate && self.options.is_empty() {
            // Nano overpredicts Yes when given a redundant Yes/True, No/False legend.
            // Keep explicit System One criteria and the Qwen prompt intact.
            if tokenizer.is_tekken() {
                self.instructions.text.push_str(&format!(
                    "\nAnswer with only {} or {}.",
                    labels[0], labels[1]
                ));
                return Ok(());
            }
            self.options = vec!["True".into(), "False".into()];
        }
        for (label, option) in labels.iter().zip(&self.options) {
            self.instructions
                .text
                .push_str(&format!("\n{label}) {option}"));
        }
        self.instructions.text.push_str(&format!(
            "\nReply with only the exact label ({}).",
            labels.join(", ")
        ));
        Ok(())
    }
}
struct Outcome {
    probabilities: Vec<f64>,
    best: usize,
    confidence: f64,
    label_mass: f64,
    argmax_is_label: bool,
    input: usize,
    cached: usize,
}

impl Outcome {
    fn new(
        event: GeneratedTokenEvent,
        ids: &[TokenId],
        input: usize,
        cached: usize,
    ) -> Result<Self> {
        let entries = event.top_logprobs;
        if entries.len() != ids.len()
            || entries.is_empty()
            || entries
                .iter()
                .zip(ids)
                .any(|(t, id)| t.token_id != *id || !t.logprob.is_finite())
        {
            return Err(VegaError::Internal("invalid label logprobs".into()));
        }
        let best = (0..entries.len())
            .reduce(|a, b| {
                if entries[b].logprob > entries[a].logprob {
                    b
                } else {
                    a
                }
            })
            .unwrap();
        let max = entries[best].logprob;
        // Normalize in log space even if all full-vocabulary probabilities underflow.
        let mut probabilities: Vec<_> = entries.iter().map(|t| (t.logprob - max).exp()).collect();
        let sum: f64 = probabilities.iter().sum();
        for p in &mut probabilities {
            *p /= sum;
        }
        Ok(Self {
            probabilities,
            best,
            confidence: max.exp(),
            label_mass: (max.exp() * sum).min(1.0),
            argmax_is_label: ids.contains(&event.token_id),
            input,
            cached,
        })
    }

    fn answer(&self, read: &Read, system: bool) -> Value {
        let p = &self.probabilities;
        let confidence = self.confidence;
        let name = &read.name;
        if read.kind == Kind::Predicate {
            return if system {
                json!({"type":"noul","noul":p[0],"probabilities":{"yes":p[0],"no":p[1]},"confidence":confidence})
            } else {
                json!({"type":"predicate","name":name,"probability":p[0]})
            };
        }
        let score: f64 = p.iter().enumerate().map(|(i, x)| i as f64 * x).sum();
        let choice = read.kind == Kind::Choice;
        if system {
            let mut probabilities = serde_json::Map::new();
            let mut legend = serde_json::Map::new();
            for (i, value) in read.values.iter().enumerate() {
                let key = if choice {
                    value.as_str().unwrap().to_string()
                } else {
                    legend.insert(i.to_string(), value.clone());
                    i.to_string()
                };
                probabilities.insert(key, json!(p[i]));
            }
            if choice {
                json!({"type":"choice","choice":read.values[self.best],"confidence":confidence,"probabilities":probabilities})
            } else {
                json!({"type":"score","score":score,"confidence":confidence,"probabilities":probabilities,"legend":legend})
            }
        } else {
            let probabilities: Vec<_> = read
                .values
                .iter()
                .enumerate()
                .map(|(i, value)| {
                    if choice {
                        json!({"value":value,"probability":p[i]})
                    } else {
                        json!({"value":i,"label":value,"probability":p[i]})
                    }
                })
                .collect();
            if choice {
                json!({"type":"choice","name":name,"choice":read.values[self.best],"confidence":confidence,"probabilities":probabilities})
            } else {
                json!({"type":"score","name":name,"score":score,"confidence":confidence,"probabilities":probabilities})
            }
        }
    }
}

async fn images(state: &AppState, urls: &[String]) -> Result<Vec<Vec<u8>>> {
    let mut encoded = Vec::new();
    for url in urls {
        if !state.engine.has_vision() {
            return Err(invalid("model does not support vision"));
        }
        encoded.push(resolve_image_url(url).await?);
    }
    Ok(encoded)
}

async fn evaluate(
    state: &AppState,
    prefix: &str,
    shared: &[Vec<u8>],
    read: &Read,
) -> Result<Outcome> {
    let mut image_payloads = shared.to_vec();
    image_payloads.extend(images(state, &read.instructions.images).await?);
    let messages = [NormalizedMessage {
        role: "user".into(),
        content: format!("Input:\n{prefix}\n\n{}", read.instructions.text),
        tool_calls: None,
        tool_call_id: None,
        image_payloads,
    }];
    let rendered =
        state
            .template
            .render_and_tokenize(&messages, None, true, false, &state.tokenizer)?;
    let rendered = encode_and_expand_images(state, &messages, rendered).await?;
    let sampling = SamplingParams {
        logprobs: true,
        logprob_token_ids: read.token_ids.clone(),
        ..SamplingParams::greedy(1)
    };
    let mut stream = state
        .engine
        .generate(|cancel_flag, event_tx| InferenceRequest {
            req_id: alloc_req_id(),
            prompt_tokens: rendered.prompt_tokens,
            image_spans: rendered.image_spans,
            image_embeds: rendered.image_embeds,
            message_boundaries: rendered.message_boundaries,
            sampling,
            eos_token_ids: state.tokenizer.eos_token_ids().to_vec(),
            grammar: None,
            has_images: rendered.has_images,
            starts_in_thinking: rendered.starts_in_thinking,
            cancel_flag,
            event_tx,
        })
        .await?;
    let mut event = None;
    while let Some(item) = stream.next().await {
        match item {
            SequenceEvent::Token(token) => event = Some(token),
            SequenceEvent::Error(message) => return Err(VegaError::Internal(message)),
            SequenceEvent::Finished {
                reason: FinishReason::Cancelled,
                ..
            } => return Err(VegaError::Cancelled),
            SequenceEvent::Finished {
                prompt_tokens,
                cached_prefix_tokens,
                completion_tokens: 1,
                ..
            } => {
                if let Some(token) = event {
                    return Outcome::new(
                        token,
                        &read.token_ids,
                        prompt_tokens,
                        cached_prefix_tokens,
                    );
                }
                break;
            }
            SequenceEvent::Finished { .. } => break,
        }
    }
    Err(VegaError::Internal("incomplete decision read".into()))
}

async fn run(
    state: AppState,
    model: Option<String>,
    content: Content,
    mut reads: Vec<Read>,
    system: bool,
) -> Result<Value> {
    let model = model.as_deref().unwrap_or(state.engine.model_id());
    if model != state.engine.model_id() && !state.engine.model_aliases().iter().any(|a| a == model)
    {
        return Err(invalid(format!("unknown model '{model}'")));
    }
    if !(1..=400).contains(&reads.len()) {
        return Err(invalid("expected 1 to 400 questions"));
    }
    for read in &mut reads {
        read.prepare(&state.tokenizer)?;
    }
    let shared = images(&state, &content.images).await?;
    // Bound in-flight prefills, preserve request order and cancel siblings on error.
    let outcomes: Vec<_> = stream::iter(0..reads.len())
        .map(|i| evaluate(&state, &content.text, &shared, &reads[i]))
        .buffered(4)
        .try_collect()
        .await?;
    let input: usize = outcomes.iter().map(|o| o.input).sum();
    let cached: usize = outcomes.iter().map(|o| o.cached).sum();
    let output = outcomes.len();
    let usage = json!({"input_tokens":input,"output_tokens":output,"total_tokens":input+output,
        "input_tokens_details":{"cached_tokens":cached,"cache_write_tokens":0},"output_tokens_details":{"reasoning_tokens":0}});
    if system {
        let mut answers = serde_json::Map::new();
        let mut diagnostics = serde_json::Map::new();
        for (read, out) in reads.iter().zip(&outcomes) {
            let key = read.name.as_ref().unwrap();
            answers.insert(key.clone(), out.answer(read, true));
            diagnostics.insert(
                key.clone(),
                json!({"label_mass":out.label_mass,"argmax_is_label":out.argmax_is_label}),
            );
        }
        Ok(
            json!({"model":model,"answers":answers,"usage":usage,"diagnostics":diagnostics,
            "object":"structured_decision","created":unix_timestamp_secs(),"id":format!("decision-{}",Uuid::new_v4().simple())}),
        )
    } else {
        let answers: Vec<_> = reads
            .iter()
            .zip(&outcomes)
            .map(|(r, o)| o.answer(r, false))
            .collect();
        Ok(json!({"model":model,"answers":answers,"usage":usage}))
    }
}

fn respond(result: Result<Value>) -> Response {
    match result {
        Ok(value) => Json(value).into_response(),
        Err(e) => api_error_response(e),
    }
}

pub(crate) async fn decisions(
    State(state): State<AppState>,
    payload: std::result::Result<Json<Decisions>, JsonRejection>,
) -> Response {
    respond(
        async {
            let Json(req) = payload.map_err(|e| invalid(e.body_text()))?;
            if req
                .safety_identifier
                .is_some_and(|s| s.chars().count() > 128)
            {
                return Err(invalid("safety_identifier too long"));
            }
            let content = Content::evidence(&req.input)?;
            let reads = req
                .questions
                .into_iter()
                .map(Read::parse)
                .collect::<Result<_>>()?;
            run(state, Some(req.model), content, reads, false).await
        }
        .await,
    )
}

pub(crate) async fn systemone(
    State(state): State<AppState>,
    payload: std::result::Result<Json<SystemOne>, JsonRejection>,
) -> Response {
    respond(
        async {
            let Json(req) = payload.map_err(|e| invalid(e.body_text()))?;
            if req
                .chat_template_kwargs
                .is_some_and(|opts| opts.enable_thinking)
            {
                return Err(invalid("thinking is unsupported for decision reads"));
            }
            let mut content = Content {
                text: describe(&req.state)?,
                images: req.images,
            };
            for _ in &content.images {
                content.text.push_str(IMAGE_PLACEHOLDER);
            }
            let reads = req
                .questions
                .into_iter()
                .map(|(k, q)| Read::system(k, q))
                .collect::<Result<_>>()?;
            run(state, req.model, content, reads, true).await
        }
        .await,
    )
}
