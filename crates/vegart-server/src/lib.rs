#![forbid(unsafe_code)]

//! Native Rust HTTP/SSE serving layer (`axum` + `tokio`), HuggingFace `tokenizers`,
//! `minijinja` Qwen Jinja2 chat templates with exact message-boundary offsets,
//! native Rust `llguidance` structured outputs, and OpenAI + Anthropic APIs.

pub mod api;
pub mod chat_template;
pub mod client_metrics;
pub mod grammar;
pub mod history;
pub mod output_parser;
pub mod router;
pub mod tokenizer;

pub use chat_template::{ChatTemplateEngine, NormalizedMessage, RenderedPrompt};
pub use grammar::{GrammarSpec, LlguidanceConstraint, LlguidanceFactory};
pub use history::MetricsHistory;
pub use output_parser::{
    OutputDelta, ParamKind, ParsedOutput, ParsedToolCall, StreamingOutputParser, ToolSchemaIndex,
    parse_complete_output, parse_complete_output_with_initial_thinking,
    parse_complete_output_with_tools,
};
pub use router::{AppState, build_router};
pub use tokenizer::{Utf8StreamDecoder, VegaTokenizer};
