#![forbid(unsafe_code)]

//! Loopback-only scheduler trials. Reuse weights and the tokenizer, rebuild
//! the engine and all cache indexes between profiles. Control stays on stdin.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use serde::Deserialize;
use tokio::net::TcpListener;
use vegart_core::{Result, RuntimeConfig, VegaError};
use vegart_hip::{MockBackendConfig, MockStageBackend, StageBackend};
use vegart_runtime::VegaEngine;
use vegart_server::{
    AppState, ChatTemplateEngine, LlguidanceFactory, MetricsHistory, VegaTokenizer, build_router,
};

#[derive(Debug, Parser)]
struct Args {
    /// Native Nano configuration. The bind address and L3 path are never reused.
    #[arg(long, required_unless_present = "mock")]
    config: Option<PathBuf>,
    /// Exercise the trial lifecycle without a GPU or a model.
    #[arg(long, conflicts_with = "config")]
    mock: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    idle: usize,
    decoding: usize,
    steps: usize,
    // Use a single fused prefill + decode turn instead of separate sweeps.
    #[serde(default)]
    mixed: bool,
    short_prefill_first: Option<bool>,
    yield_prefill: Option<bool>,
    yield_tokens: Option<usize>,
    yield_cached: Option<bool>,
    yield_l3_ready: Option<bool>,
    yield_l3_arrival: Option<bool>,
    yield_l3_vision_mode: Option<u8>,
    compact_labels: Option<bool>,
    short_us_per_mib: Option<u64>,
    async_l3_min_gain_tokens: Option<usize>,
    async_l3_recheck_gain: Option<bool>,
    short_max_tokens: Option<usize>,
    l3_io_threads: Option<usize>,
    // Reopen only the immediately preceding private L3, never the configured directory.
    #[serde(default)]
    reopen_l3: bool,
    l3_mib: Option<u32>,
    l2_gdn_slots: Option<u32>,
    l2_kv_blocks: Option<u32>,
    vision_idle_secs: Option<u64>,
    // Optional for explicit L2 probes, where parked state can mask an L2 hit.
    park: Option<bool>,
    grid: Option<usize>,
    interior_boundaries: Option<bool>,
    penultimate_boundary_min_tokens: Option<usize>,
    penultimate_boundary_persist_on_reuse: Option<bool>,
    // Optional fixed draft depth for a controlled comparison. Zero runs
    // target-only decode on the same loaded backend.
    mtp: Option<usize>,
    // Maximum for production-like replay, preserving backoff and grammar settings.
    cap: Option<usize>,
    gpu_greedy: Option<bool>,
    gpu_grammar: Option<bool>,
    target_only_at: Option<usize>,
    target_pipeline: Option<bool>,
    cross_step: Option<bool>,
    adaptive_mtp: Option<bool>,
    cost_mtp: Option<bool>,
    stable_group_time: Option<bool>,
    energy_mtp: Option<bool>,
    cost_startup_tokens: Option<usize>,
    first_decode_immediate: Option<bool>,
    cost_high_probe_period: Option<usize>,
    batch_mode: Option<u8>,
    quads: Option<bool>,
    local_tiles: Option<bool>,
    decode_tiles: Option<bool>,
    fused_pack: Option<bool>,
    tiled_vision: Option<bool>,
    resident_vision: Option<bool>,
    graphs: Option<bool>,
    timings: Option<bool>,
    parallel_vision: Option<bool>,
    vision_cus: Option<u32>,
    async_link: Option<bool>,
    link_min_rows: Option<usize>,
    async_meta: Option<bool>,
    gpu_sampling: Option<bool>,
}

impl Profile {
    fn apply(&self, base: &RuntimeConfig) -> Result<RuntimeConfig> {
        let cap = base.scheduler.max_batch_tokens;
        if !(1..=cap).contains(&self.idle)
            || !(1..=self.idle).contains(&self.decoding)
            || !(1..=16).contains(&self.steps)
            || !matches!(self.grid, None | Some(1024 | 2048))
            || base.scheduler.mixed_batch_enabled
            || (self.mixed && self.steps != 1)
        {
            return Err(VegaError::InvalidConfig(
                "require separate base sweeps, steps=1 for mixed trials, 1 <= decoding <= idle <= max_batch_tokens 1..=16 steps and a grid of 1024 or 2048"
                    .into(),
            ));
        }
        let mut cfg = base.clone();
        cfg.scheduler.mixed_batch_enabled = self.mixed;
        if let Some(first) = self.short_prefill_first {
            cfg.scheduler.short_prefill_first = first;
        }
        if let Some(enabled) = self.yield_prefill {
            cfg.scheduler.nemo_yield_prefill = enabled;
        }
        if let Some(n) = self.yield_tokens {
            cfg.scheduler.nemo_yield_tokens = n;
        }
        if let Some(on) = self.yield_cached {
            cfg.scheduler.nemo_yield_cached = on;
        }
        if let Some(on) = self.yield_l3_arrival {
            cfg.scheduler.nemo_yield_l3_arrival = on;
        }
        if let Some(on) = self.yield_l3_ready {
            cfg.scheduler.nemo_yield_l3_ready = on;
        }
        if let Some(mode) = self.yield_l3_vision_mode {
            cfg.scheduler.nemo_yield_l3_vision_mode = mode;
        }
        if let Some(on) = self.compact_labels {
            cfg.scheduler.nemo_compact_labels = on;
        }
        if let Some(on) = self.async_l3_recheck_gain {
            cfg.cache.async_l3_recheck_gain = on;
        }
        if let Some(tokens) = self.async_l3_min_gain_tokens {
            cfg.cache.async_l3_min_gain_tokens = tokens;
        }
        if let Some(value) = self.short_us_per_mib {
            cfg.cache.l3_short_min_us_per_mib = value;
        }
        if let Some(limit) = self.short_max_tokens {
            cfg.cache.l3_short_max_tokens = Some(limit);
        }
        if let Some(threads) = self.l3_io_threads {
            cfg.cache.l3_io_threads = threads;
        }
        if let Some(seconds) = self.vision_idle_secs {
            if seconds == 0 || !cfg.pipeline.elastic_vision {
                return Err(VegaError::InvalidConfig("need elastic vision with positive timeout".into()));
            }
            cfg.pipeline.vision_idle_unload_secs = seconds;
        }
        if let Some(slots) = self.l2_gdn_slots {
            if slots == 0 {
                return Err(VegaError::InvalidConfig("need positive L2 GDN capacity".into()));
            }
            cfg.cache.l2_gdn_slots_override = Some(slots);
        }
        if let Some(blocks) = self.l2_kv_blocks {
            if blocks == 0 {
                return Err(VegaError::InvalidConfig("need positive L2 KV capacity".into()));
            }
            cfg.cache.l2_kv_blocks_override = Some(blocks);
        }
        if self.l3_mib.is_some() || self.reopen_l3 {
            if cfg.cache.l3_nvme_dir.is_none() || self.l3_mib == Some(0) {
                return Err(VegaError::InvalidConfig("need L3 with a positive budget".into()));
            }
            if let Some(mib) = self.l3_mib {
                cfg.cache.l3_nvme_budget_bytes = u64::from(mib) << 20;
            }
        }
        cfg.scheduler.prefill_chunk_budget_idle = self.idle;
        cfg.scheduler.prefill_chunk_budget_decoding = self.decoding;
        cfg.scheduler.decode_steps_per_prefill_chunk = self.steps;
        if let Some(grid) = self.grid {
            cfg.cache.periodic_checkpoint_interval = grid;
        }
        if let Some(on) = self.interior_boundaries {
            cfg.cache.interior_message_boundaries = on;
        }
        if let Some(tokens) = self.penultimate_boundary_min_tokens {
            cfg.cache.penultimate_message_boundary_min_tokens = Some(tokens);
        }
        if let Some(on) = self.penultimate_boundary_persist_on_reuse {
            cfg.cache.penultimate_boundary_persist_on_reuse = on;
        }
        if let Some(park) = self.park {
            cfg.cache.park_idle_slots = park;
        }
        if let Some(enabled) = self.gpu_greedy {
            cfg.speculative.nemo_gpu_greedy = enabled;
            if !enabled {
                cfg.speculative.nemo_gpu_grammar = false;
            }
        }
        if let Some(enabled) = self.gpu_grammar {
            cfg.speculative.nemo_gpu_grammar = enabled;
        }
        if let Some(threshold) = self.target_only_at {
            cfg.speculative.nemo_target_only_at = threshold;
        }
        if let Some(enabled) = self.target_pipeline {
            cfg.speculative.nemo_target_only_pipeline = enabled;
        }
        if let Some(enabled) = self.cross_step {
            cfg.speculative.nemo_cross_step_pipeline = enabled;
        }
        if let Some(enabled) = self.timings {
            cfg.pipeline.nemo_timings = enabled;
        }
        if let Some(enabled) = self.parallel_vision {
            cfg.pipeline.nemo_parallel_vision = enabled;
        }
        if let Some(cus) = self.vision_cus {
            cfg.pipeline.nemo_vision_cus = cus;
        }
        if let Some(enabled) = self.async_link {
            cfg.pipeline.nemo_async_link = enabled;
        }
        if let Some(limit) = self.link_min_rows {
            cfg.pipeline.nemo_async_link_min_rows = limit;
        }
        if let Some(enabled) = self.async_meta {
            cfg.pipeline.nemo_async_meta = enabled;
        }
        if let Some(enabled) = self.graphs {
            cfg.pipeline.nemo_decode_graphs = enabled;
        }
        if let Some(enabled) = self.tiled_vision {
            cfg.pipeline.nemo_tiled_vision = enabled;
        }
        if let Some(enabled) = self.resident_vision {
            cfg.pipeline.nemo_resident_vision = enabled;
        }
        if let Some(enabled) = self.quads {
            cfg.pipeline.nemo_prefill_quads = enabled;
        }
        if let Some(enabled) = self.local_tiles {
            cfg.pipeline.nemo_local_tiles = enabled;
        }
        if let Some(enabled) = self.decode_tiles {
            cfg.pipeline.nemo_decode_tiles = enabled;
        }
        if let Some(enabled) = self.fused_pack {
            cfg.pipeline.nemo_fused_pack = enabled;
        }
        if let Some(mode) = self.batch_mode {
            cfg.speculative.nemo_batch_mode = mode;
        }
        if let Some(enabled) = self.adaptive_mtp {
            cfg.speculative.nemo_adaptive_mtp = enabled;
        }
        if let Some(enabled) = self.cost_mtp {
            cfg.speculative.nemo_mtp_cost_feedback = enabled;
        }
        if let Some(enabled) = self.stable_group_time {
            cfg.speculative.nemo_mtp_stable_group_time = enabled;
        }
        if let Some(enabled) = self.energy_mtp {
            cfg.speculative.nemo_mtp_energy_feedback = enabled;
        }
        if let Some(n) = self.cost_startup_tokens {
            cfg.speculative.nemo_mtp_cost_startup_tokens = n;
        }
        if let Some(enabled) = self.first_decode_immediate {
            cfg.scheduler.nemo_first_decode_immediate = enabled;
        }
        if let Some(n) = self.cost_high_probe_period {
            cfg.speculative.nemo_mtp_high_acceptance_probe_period = n;
        }
        if let Some(enabled) = self.gpu_sampling {
            cfg.speculative.nemo_gpu_sampling = enabled;
        }
        if let Some(k) = self.cap {
            if self.mtp.is_some() || !(1..=3).contains(&k) || !base.speculative.enabled {
                return Err(VegaError::InvalidConfig(
                    "cap requires MTP and must be 1..=3 without a fixed-depth override".into(),
                ));
            }
            cfg.speculative.min_draft_tokens = cfg.speculative.min_draft_tokens.min(k);
            cfg.speculative.max_draft_tokens = k;
            cfg.speculative.solo_draft_tokens = k;
            cfg.speculative.batch_draft_tokens_per_slot = k;
        }
        if let Some(k) = self.mtp {
            if k > 3 || (k > 0 && !base.speculative.enabled) {
                return Err(VegaError::InvalidConfig(
                    "Nano trials need 0..=3 drafts and an MTP-capable base for nonzero depths".into(),
                ));
            }
            cfg.speculative.enabled = k != 0;
            cfg.speculative.nemo_target_only_at = 0;
            cfg.speculative.adaptive_spec_backoff = false;
            cfg.speculative.nemo_adaptive_mtp = false;
            cfg.speculative.nemo_mtp_cost_feedback = false;
            cfg.speculative.nemo_mtp_stable_group_time = false;
            cfg.speculative.nemo_mtp_energy_feedback = false;
            cfg.scheduler.enable_grammar_jump_forward = false;
            if k > 0 {
                cfg.speculative.min_draft_tokens = k;
                cfg.speculative.max_draft_tokens = k;
                cfg.speculative.solo_draft_tokens = k;
                cfg.speculative.batch_draft_tokens_per_slot = k;
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

async fn trials<B: StageBackend + 'static>(
    base: RuntimeConfig,
    backend: Arc<B>,
    tokenizer: Arc<VegaTokenizer>,
    template: ChatTemplateEngine,
    configure: fn(&B, &RuntimeConfig) -> Result<()>,
) -> Result<()> {
    let grammar_factory = Arc::new(LlguidanceFactory::from_tokenizer_for_vocab(
        &tokenizer,
        backend.vocab_size(),
    )?);
    let template = Arc::new(template);
    let mut lines = io::stdin().lock().lines();
    let mut previous_l3 = None;
    while let Some(line) = lines.next().transpose()? {
        let profile: Profile = serde_json::from_str(&line)
            .map_err(|e| VegaError::InvalidConfig(format!("profile: {e}")))?;
        let mut cfg = profile.apply(&base)?;
        if cfg.cache.l3_nvme_dir.is_some() {
            if !profile.reopen_l3 {
                previous_l3 = Some(tempfile::tempdir()?);
            }
            let scratch = previous_l3.as_ref().ok_or_else(|| {
                VegaError::InvalidConfig("no previous trial cache to reopen".into())
            })?;
            cfg.cache.l3_nvme_dir = Some(scratch.path().to_owned());
        }
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        configure(&backend, &cfg)?;
        let engine = VegaEngine::spawn(cfg.clone(), backend.clone())?;
        let handle = engine.handle();
        let state = AppState {
            engine: handle.clone(),
            tokenizer: tokenizer.clone(),
            template: template.clone(),
            grammar_factory: grammar_factory.clone(),
            api_key: cfg.server.api_key,
            history: MetricsHistory::spawn(handle.clone()),
        };
        state.validate()?;
        let app = build_router(state, false, cfg.server.max_body_bytes);
        let (stop, closed) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>())
                .with_graceful_shutdown(async { let _ = closed.await; })
                .await
        });
        println!("http://{addr}");
        io::stdout().flush()?;
        let mut command = lines.next().transpose()?;
        while command.as_deref() == Some("spill") {
            let status = handle.status().await?;
            if status.active_sequences != 0 || status.waiting_sequences != 0 {
                return Err(VegaError::InvalidRequest("spill requires idle slots".into()));
            }
            println!("{}", handle.spill_l1_to_l2().await?);
            io::stdout().flush()?;
            command = lines.next().transpose()?;
        }
        let _ = stop.send(());
        handle.drain_and_shutdown(Duration::from_secs(5)).await;
        task.await.map_err(|e| VegaError::Internal(e.to_string()))??;
        // Shutdown flushes pending L3 work and stops the actor before replying.
        backend.quiesce()?;
        match command.as_deref() {
            None => break,
            Some("next") => {}
            _ => return Err(VegaError::InvalidRequest("expected spill, next or EOF".into())),
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if args.mock {
        let cfg = RuntimeConfig::mock_test_profile();
        let tokenizer = Arc::new(VegaTokenizer::mock_byte_bpe()?);
        let backend = Arc::new(MockStageBackend::new(MockBackendConfig {
            vocab_size: tokenizer.vocab_size(),
            max_slots: cfg.pipeline.max_active_slots,
            l1_block_capacity: cfg.cache.l1_blocks_override.unwrap_or(256),
            draft_mismatch_period: 0,
            probes: vec![],
        })?);
        return trials(cfg, backend, tokenizer, ChatTemplateEngine::qwen_default(), |_, _| Ok(())).await;
    }
    #[cfg(feature = "hip")]
    {
        let cfg = RuntimeConfig::from_file(args.config.as_ref().unwrap())?;
        if cfg.model.nemo_path.is_none() || cfg.model.chat_template_path.is_some() {
            return Err(VegaError::InvalidConfig("expected the native Nano template".into()));
        }
        let path = cfg.model.tokenizer_path.as_ref().ok_or_else(|| {
            VegaError::InvalidConfig("a Tekken tokenizer is required".into())
        })?;
        let tokenizer = Arc::new(VegaTokenizer::from_file(path)?);
        if !tokenizer.is_tekken() {
            return Err(VegaError::InvalidConfig("expected Tekken".into()));
        }
        let backend = Arc::new(vegart_hip::NemoBackend::new(&cfg)?);
        trials(cfg, backend, tokenizer, ChatTemplateEngine::nemo(), vegart_hip::NemoBackend::set_trial_profile).await
    }
    #[cfg(not(feature = "hip"))]
    Err(VegaError::InvalidConfig("build with --features hip or use --mock".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> Profile {
        Profile {
            idle: 1024,
            decoding: 384,
            steps: 3,
            mixed: false,
            short_prefill_first: None,
            yield_prefill: None,
            yield_tokens: None,
            yield_cached: None,
            yield_l3_ready: None,
            yield_l3_arrival: None,
            yield_l3_vision_mode: None,
            compact_labels: None,
            short_us_per_mib: None,
            async_l3_min_gain_tokens: None,
            async_l3_recheck_gain: None,
            short_max_tokens: None,
            l3_io_threads: None,
            reopen_l3: false,
            l3_mib: None,
            l2_gdn_slots: None,
            l2_kv_blocks: None,
            vision_idle_secs: None,
            park: None,
            grid: None,
            interior_boundaries: None,
            penultimate_boundary_min_tokens: None,
            penultimate_boundary_persist_on_reuse: None,
            mtp: None,
            cap: None,
            gpu_greedy: None,
            gpu_grammar: None,
            target_only_at: None,
            target_pipeline: None,
            cross_step: None,
            adaptive_mtp: None,
            cost_mtp: None,
            stable_group_time: None,
            energy_mtp: None,
            cost_startup_tokens: None,
            first_decode_immediate: None,
            cost_high_probe_period: None,
            batch_mode: None,
            quads: None,
            local_tiles: None,
            decode_tiles: None,
            fused_pack: None,
            tiled_vision: None,
            resident_vision: None,
            graphs: None,
            timings: None,
            parallel_vision: None,
            vision_cus: None,
            async_link: None,
            link_min_rows: None,
            async_meta: None,
            gpu_sampling: None,
        }
    }

    #[test]
    fn cost_feedback_profiles_keep_the_load_cutoff() {
        let cfg = RuntimeConfig::from_toml_str("[model]\nnemo_path = 'nemo.pack'\n[speculative]\nnemo_adaptive_mtp = true\nnemo_target_only_at = 4\n").unwrap();
        let candidate = Profile { cost_mtp: Some(true), energy_mtp: Some(true), first_decode_immediate: Some(true), ..profile() };
        let tuned = candidate.apply(&cfg).unwrap();
        assert!(tuned.speculative.nemo_mtp_cost_feedback && tuned.speculative.nemo_mtp_energy_feedback);
        assert_eq!(tuned.speculative.nemo_target_only_at, 4);
        assert_eq!(tuned.speculative.nemo_mtp_cost_startup_tokens, 8);
        assert_eq!(tuned.speculative.nemo_mtp_high_acceptance_probe_period, 64);
        assert!(tuned.scheduler.nemo_first_decode_immediate);
        let stable = Profile { stable_group_time: Some(true), ..profile() };
        let group = stable.apply(&cfg).unwrap();
        assert!(group.speculative.nemo_mtp_stable_group_time);
        assert!(!group.speculative.nemo_mtp_cost_feedback && !group.speculative.nemo_mtp_energy_feedback);
        assert_eq!(group.speculative.nemo_target_only_at, 4);
        let fixed_group = Profile { mtp: Some(0), ..stable }.apply(&cfg).unwrap();
        assert!(!fixed_group.speculative.nemo_mtp_stable_group_time);
        let old = Profile { cost_startup_tokens: Some(0), cost_high_probe_period: Some(16), ..profile() }.apply(&cfg).unwrap();
        assert_eq!(old.speculative.nemo_mtp_cost_startup_tokens, 0);
        assert_eq!(old.speculative.nemo_mtp_high_acceptance_probe_period, 16);
        let fixed = Profile { mtp: Some(0), ..candidate }.apply(&cfg).unwrap();
        assert!(!fixed.speculative.nemo_mtp_cost_feedback && !fixed.speculative.nemo_mtp_energy_feedback);
    }

    #[test]
    fn auto_verification_and_short_prefill_are_trial_local() {
        let cfg = RuntimeConfig::default();
        let mut p = Profile { batch_mode: Some(3), short_prefill_first: Some(true), ..profile() };
        let trial = p.apply(&cfg).unwrap();
        assert_eq!(trial.speculative.nemo_batch_mode, 3);
        assert!(trial.scheduler.short_prefill_first);
        assert!(!cfg.scheduler.short_prefill_first);
        p.yield_prefill = Some(true);
        for n in [63, 257] {
            p.yield_tokens = Some(n);
            assert!(p.apply(&cfg).is_err());
        }
        p.yield_tokens = Some(128);
        p.yield_cached = Some(true);
        p.yield_l3_arrival = Some(true);
        assert!(p.apply(&cfg).unwrap().scheduler.nemo_yield_l3_arrival);
        assert!(!cfg.scheduler.nemo_yield_l3_arrival);
        p.yield_l3_ready = Some(true);
        p.yield_l3_vision_mode = Some(6);
        assert!(p.apply(&cfg).is_err());
        p.yield_l3_vision_mode = Some(2);
        p.compact_labels = Some(true);
        let scheduler = p.apply(&cfg).unwrap().scheduler;
        assert_eq!(scheduler.nemo_yield_tokens, 128);
        assert!(scheduler.nemo_yield_cached && scheduler.nemo_compact_labels);
        assert!(scheduler.nemo_yield_l3_ready);
        assert_eq!(scheduler.nemo_yield_l3_vision_mode, 2);
        assert_eq!(cfg.scheduler.nemo_yield_l3_vision_mode, 0);
        assert_eq!(cfg.scheduler.nemo_yield_tokens, 64);
        assert!(!cfg.scheduler.nemo_yield_cached && !cfg.scheduler.nemo_compact_labels);
        assert!(!cfg.scheduler.nemo_yield_l3_ready);
        p.short_us_per_mib = Some(4000);
        let trial = p.apply(&cfg).unwrap();
        assert!(trial.scheduler.nemo_yield_prefill);
        assert_eq!(trial.cache.l3_short_min_us_per_mib, 4000);
        assert!(!cfg.scheduler.nemo_yield_prefill);
        assert_eq!(cfg.cache.l3_short_min_us_per_mib, 0);
        p.short_max_tokens = Some(63);
        assert_eq!(p.apply(&cfg).unwrap().cache.l3_short_max_tokens, Some(63));
        for n in [0, 257] {
            p.short_max_tokens = Some(n);
            assert!(p.apply(&cfg).is_err());
        }
        p.short_max_tokens = None;
        p.async_meta = Some(true);
        assert!(p.apply(&cfg).unwrap().pipeline.nemo_async_meta && !cfg.pipeline.nemo_async_meta);
        p.link_min_rows = Some(64);
        assert_eq!(p.apply(&cfg).unwrap().pipeline.nemo_async_link_min_rows, 64);
        assert_eq!(cfg.pipeline.nemo_async_link_min_rows, 1);
        for n in [0, 129] {
            p.link_min_rows = Some(n);
            assert!(p.apply(&cfg).is_err());
        }
        p.link_min_rows = None;
        p.batch_mode = Some(4);
        assert!(p.apply(&cfg).is_err());
    }

    #[test]
    fn mixed_sweeps_and_cache_pressure_are_trial_local() {
        let mut cfg = RuntimeConfig::default();
        let mut p = Profile { mixed: true, steps: 1, ..profile() };
        assert!(p.apply(&cfg).unwrap().scheduler.mixed_batch_enabled);
        p.steps = 2;
        assert!(p.apply(&cfg).is_err());
        p.steps = 1;
        cfg.cache.l3_nvme_dir = None;
        p.reopen_l3 = true;
        assert!(p.apply(&cfg).is_err());
        cfg.cache.l3_nvme_dir = Some("unused".into());
        p.l3_mib = Some(0);
        assert!(p.apply(&cfg).is_err());
        cfg.pipeline.elastic_vision = true;
        p.l3_mib = Some(80);
        p.vision_idle_secs = Some(2);
        p.l2_gdn_slots = Some(8);
        p.l2_kv_blocks = Some(64);
        p.async_l3_min_gain_tokens = Some(236);
        p.async_l3_recheck_gain = Some(true);
        p.interior_boundaries = Some(!cfg.cache.interior_message_boundaries);
        p.penultimate_boundary_min_tokens = Some(1024);
        p.penultimate_boundary_persist_on_reuse = Some(true);
        let trial = p.apply(&cfg).unwrap();
        assert_eq!(trial.cache.l2_gdn_slots_override, Some(8));
        assert_eq!(trial.cache.l2_kv_blocks_override, Some(64));
        assert_eq!(trial.cache.async_l3_min_gain_tokens, 236);
        assert!(trial.cache.async_l3_recheck_gain);
        assert_ne!(trial.cache.interior_message_boundaries, cfg.cache.interior_message_boundaries);
        assert_eq!(trial.cache.penultimate_message_boundary_min_tokens, Some(1024));
        assert!(cfg.cache.penultimate_message_boundary_min_tokens.is_none());
        assert!(trial.cache.penultimate_boundary_persist_on_reuse);
        assert!(!cfg.cache.penultimate_boundary_persist_on_reuse);
        assert_eq!(cfg.cache.async_l3_min_gain_tokens, 64);
        assert!(!cfg.cache.async_l3_recheck_gain);
        assert_ne!(cfg.cache.l2_gdn_slots_override, Some(8));
        assert_ne!(cfg.cache.l2_kv_blocks_override, Some(64));
        assert_eq!(trial.cache.l3_nvme_budget_bytes, 80 << 20);
        assert_eq!(trial.pipeline.vision_idle_unload_secs, 2);
        assert!(!cfg.scheduler.mixed_batch_enabled);
        assert_ne!(cfg.cache.l3_nvme_budget_bytes, trial.cache.l3_nvme_budget_bytes);
        assert_ne!(cfg.pipeline.vision_idle_unload_secs, 2);
        p.vision_idle_secs = Some(0);
        assert!(p.apply(&cfg).is_err());
    }

    #[test]
    fn controlled_draft_depth_applies_to_single_and_concurrent_decode() {
        let mut cfg = RuntimeConfig::default();
        cfg.configure_nemo("nemo.pack".into());
        let mut p = profile();
        for k in 0..=3 {
            p.mtp = Some(k);
            p.gpu_greedy = Some(true);
            let fixed = p.apply(&cfg).unwrap();
            assert!(fixed.speculative.nemo_gpu_greedy);
            assert_eq!(fixed.speculative.enabled, k != 0);
            assert!(!fixed.speculative.adaptive_spec_backoff);
            assert!(!fixed.scheduler.enable_grammar_jump_forward);
            if k > 0 {
                assert_eq!(fixed.speculative.min_draft_tokens, k);
                assert_eq!(fixed.speculative.max_draft_tokens, k);
                assert_eq!(fixed.speculative.solo_draft_tokens, k);
                assert_eq!(fixed.speculative.batch_draft_tokens_per_slot, k);
            }
        }
        p.mtp = Some(4);
        assert!(p.apply(&cfg).is_err());
        cfg.speculative.enabled = false;
        p.mtp = Some(1);
        assert!(p.apply(&cfg).is_err());
        assert!(!cfg.speculative.nemo_gpu_greedy);
    }

    #[test]
    fn adaptive_threshold_and_masked_sampling_are_independent() {
        let cfg = RuntimeConfig::default();
        let mut p = Profile { target_only_at: Some(4), gpu_grammar: Some(true), ..profile() };
        assert!(p.apply(&cfg).is_err());
        p.gpu_greedy = Some(true);
        assert!(p.apply(&cfg).unwrap().speculative.nemo_gpu_grammar);
        p.target_only_at = Some(9);
        assert!(p.apply(&cfg).is_err());
        p.target_only_at = Some(1);
        assert!(p.apply(&cfg).is_err());
        p.target_only_at = Some(4);
        p.mtp = Some(3);
        assert_eq!(p.apply(&cfg).unwrap().speculative.nemo_target_only_at, 0);
    }

    #[test]
    fn replay_cap_keeps_grammar_and_backoff() {
        let mut cfg = RuntimeConfig::default();
        cfg.configure_nemo("nemo.pack".into());
        let mut p = Profile { cap: Some(1), ..profile() };
        let r = p.apply(&cfg).unwrap();
        assert_eq!(r.speculative.min_draft_tokens, 1);
        assert_eq!(r.speculative.max_draft_tokens, 1);
        assert!(r.speculative.adaptive_spec_backoff);
        assert!(r.scheduler.enable_grammar_jump_forward);
        p.mtp = Some(2);
        assert!(p.apply(&cfg).is_err());
    }

    #[test]
    fn trials_leave_the_reference_and_capacity_unchanged() {
        let cfg = RuntimeConfig::default();
        let p = profile();
        let next = p.apply(&cfg).unwrap();
        assert_eq!(next.scheduler.prefill_chunk_budget_decoding, 384);
        assert_eq!(next.scheduler.decode_steps_per_prefill_chunk, 3);
        assert_eq!(next.scheduler.prefill_chunk_budget_idle, 1024);
        assert_eq!(next.pipeline.max_active_slots, cfg.pipeline.max_active_slots);
        assert_eq!(next.cache.park_idle_slots, cfg.cache.park_idle_slots);
        assert_eq!(cfg.scheduler.prefill_chunk_budget_decoding, 512);
    }

    #[test]
    fn reject_invalid_or_ineffective_controls() {
        let mut cfg = RuntimeConfig::default();
        let mut p = Profile { idle: 256, decoding: 512, ..profile() };
        assert!(p.apply(&cfg).is_err());
        p.decoding = 0;
        assert!(p.apply(&cfg).is_err());
        p.decoding = 128;
        p.steps = 0;
        assert!(p.apply(&cfg).is_err());
        p.steps = 2;
        cfg.scheduler.mixed_batch_enabled = true;
        assert!(p.apply(&cfg).is_err());
    }
}
