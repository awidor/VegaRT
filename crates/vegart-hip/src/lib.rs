//! Safe Rust RAII wrappers over `kernels/include/vegart_ffi.h`, zero-copy `HostFileMap`,
//! fixed `PP=2` pinned host-bounce `StageLink`, and a stateful deterministic `MockStageBackend`.
//!
//! Per `AGENTS.md`, `vegart-hip` is the **sole crate** permitted to use `unsafe`.

pub mod backend;
pub mod backup_hoist;
pub mod ffi;
pub mod graph;
#[cfg(feature = "hip")]
pub mod hip_backend;
pub mod host_map;
pub mod l1_sizing;
pub mod mem;
pub mod mock_backend;
#[cfg(feature = "hip")]
mod nemo;
#[cfg(any(feature = "hip", test))]
mod nemo_graph;
#[cfg(feature = "hip")]
pub use nemo::NemoBackend;
pub mod pipe_plan;
pub mod stage_link;
pub mod stream;

pub use backend::{
    BackendStats, NanoTimings, DRAFT_PROPOSAL_WIDTH, DecodeSeqInput, DecodeSeqOutput, DecodeStage0Handle,
    DecodeStage1Handle, DecodeStageTimings, DraftBatchInput, DraftBatchOutput, DraftProposal,
    DraftCalibrationStatus, GpuDraftVerify, GpuRowSampleRequest, GpuSampledRow, GpuVerifyStats,
    MixedBatchInput, CheckpointParkTarget, CoalescedPrefillLimits, MixedBatchOutput,
    PipelinedPrefillHandle,
    PrefillCheckpointCapture, PrefillChunkTimings, PrefillSliceTiming, PrefillStageTimings,
    PrefillStepOutput,
    STAGE_TIMING_MAX_T, SeqExecutionSlice, SlotVerifyDecision, StageBackend, TimingBucket,
};
pub use graph::{GraphCache, GraphKey, MonolithicStageGraph};
#[cfg(feature = "hip")]
pub use hip_backend::HipStageBackend;
pub use host_map::HostFileMap;
pub use mem::{DeviceBuf, PinnedBuf, PodZeroable};
pub use mock_backend::{
    MockBackendConfig, MockClassificationProbe, MockFault, MockLaneOp, MockPrefillChunk,
    MockStageBackend,
};
pub use stage_link::{StageLink, StageLinkTicket};
pub use stream::{HipEvent, HipStream, InFlightTransfer, StreamKind};
