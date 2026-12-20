#![forbid(unsafe_code)]

//! Unified execution runtime: `StageExecutor`, `LpmScheduler`, `CoalescedPrefill`,
//! unified `SpecController` (`SoloPw2` <-> `BatchPiped`), elastic vision & DPM lifecycle,
//! and async `VegaEngine` driver.

mod board_energy;
pub mod client_stats;
mod nano_mtp;
pub mod dpm;
pub mod engine;
pub mod executor;
pub mod grammar_trait;
pub mod prefill;
pub mod scheduler;
pub mod sequence;
pub mod spec;
pub mod vision_ctrl;

pub use dpm::{DpmController, DpmDriver, DpmLevel, MockDpmDriver};
pub use engine::{EngineActivity, EngineHandle, EngineStatus, SequenceStream, VegaEngine};
pub use executor::{ExecutorStatus, StageExecutor};
pub use grammar_trait::{GrammarConstraint, GrammarStatus};
pub use prefill::{CoalescedPrefillPlanner, PrefillBatchPlan};
pub use scheduler::LpmScheduler;
pub use sequence::{
    FinishReason, GeneratedTokenEvent, InferenceRequest, Sequence, SequenceEvent, SequencePhase,
};
pub use nano_mtp::{FirstDecodeCosts, NanoMtpCostStats, NanoMtpDepthCosts, NanoMtpWidthCosts};
pub use spec::{ExecMode, SpecController, SpecStats};
pub use vision_ctrl::ElasticVisionController;
