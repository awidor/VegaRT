use thiserror::Error;

use crate::ids::StageId;

/// Unified error type across the VegaRT control plane.
#[derive(Debug, Error)]
pub enum VegaError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error(
        "VRAM budget exceeded on {stage}: required {required_bytes} B > available {available_bytes} B ({detail})"
    )]
    VramBudgetExceeded {
        stage: StageId,
        required_bytes: u64,
        available_bytes: u64,
        detail: String,
    },

    #[error("GGUF parse error: {0}")]
    GgufParse(String),

    #[error("pack format error: {0}")]
    PackParse(String),

    #[error("invalid tensor/quantization layout: {0}")]
    InvalidLayout(String),

    #[error("HIP/FFI error in {op}: status code {code}")]
    Ffi { op: &'static str, code: i32 },

    #[error("cache error: {0}")]
    Cache(String),

    #[error("grammar error: {0}")]
    Grammar(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("chat template error: {0}")]
    Template(String),

    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("capacity exhausted: {0}")]
    CapacityExhausted(String),

    #[error("request cancelled")]
    Cancelled,

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, VegaError>;
