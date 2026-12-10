#![forbid(unsafe_code)]

//! Core domain types, model geometry, exact dual-MI50 VRAM budgeting, zero-copy
//! GGUF/PLE/DFlash2 loaders, load-time weight repackers, and FP64 sampling/logprob math.

pub mod buf_pool;
pub mod config;
pub mod dflash2_pack;
pub mod error;
pub mod geometry;
pub mod gguf;
pub mod ids;
pub mod ple;
pub mod quant;
pub mod repack;
pub mod sampling;
pub mod vision;
pub mod vram_budget;

pub use config::{PleIoMode, RuntimeConfig};
pub use error::{Result, VegaError};
pub use geometry::{LayerKind, ModelGeometry, ModelSpec, Qwen38FlashNextSpec};
pub use ids::{
    BlockId, CheckpointId, ExpertId, GdnHandle, ImageHash, ImageSpanKey, KvSpillHandle, LayerId,
    NodeId, PageId, PrefixAtom, ReqId, SeqId, SlotId, StageId, TapHandle, TokenId,
};
pub use vision::{
    EncodedImage, ImageEmbeddingCache, ImageSpanEmbed, ImageSpanMeta, PreparedImage, VitGeometry,
};
pub use vram_budget::{VramBudgetInput, VramBudgetPlan};
