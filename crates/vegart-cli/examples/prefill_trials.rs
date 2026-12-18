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
    // Optional for explicit L2 probes, where parked state can mask an L2 hit.
    park: Option<bool>,
    grid: Option<usize>,
}

impl Profile {
    fn apply(&self, base: &RuntimeConfig) -> Result<RuntimeConfig> {
        let cap = base.scheduler.max_batch_tokens;
        if !(1..=cap).contains(&self.idle)
            || !(1..=self.idle).contains(&self.decoding)
            || !(1..=16).contains(&self.steps)
            || !matches!(self.grid, None | Some(1024 | 2048))
            || base.scheduler.mixed_batch_enabled
        {
            return Err(VegaError::InvalidConfig(
                "require separate sweeps, 1 <= decoding <= idle <= max_batch_tokens 1..=16 steps and a grid of 1024 or 2048"
                    .into(),
            ));
        }
        let mut cfg = base.clone();
        cfg.scheduler.prefill_chunk_budget_idle = self.idle;
        cfg.scheduler.prefill_chunk_budget_decoding = self.decoding;
        cfg.scheduler.decode_steps_per_prefill_chunk = self.steps;
        if let Some(grid) = self.grid {
            cfg.cache.periodic_checkpoint_interval = grid;
        }
        if let Some(park) = self.park {
            cfg.cache.park_idle_slots = park;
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
) -> Result<()> {
    let grammar_factory = Arc::new(LlguidanceFactory::from_tokenizer_for_vocab(
        &tokenizer,
        backend.vocab_size(),
    )?);
    let template = Arc::new(template);
    let mut lines = io::stdin().lock().lines();
    while let Some(line) = lines.next().transpose()? {
        let profile: Profile = serde_json::from_str(&line)
            .map_err(|e| VegaError::InvalidConfig(format!("profile: {e}")))?;
        let mut cfg = profile.apply(&base)?;
        let scratch = tempfile::tempdir()?;
        if cfg.cache.l3_nvme_dir.is_some() {
            cfg.cache.l3_nvme_dir = Some(scratch.path().to_owned());
        }
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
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
            axum::serve(listener, app)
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
        return trials(cfg, backend, tokenizer, ChatTemplateEngine::qwen_default()).await;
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
        trials(cfg, backend, tokenizer, ChatTemplateEngine::nemo()).await
    }
    #[cfg(not(feature = "hip"))]
    Err(VegaError::InvalidConfig("build with --features hip or use --mock".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trials_leave_the_reference_and_capacity_unchanged() {
        let cfg = RuntimeConfig::default();
        let p = Profile { idle: 1024, decoding: 384, steps: 3, park: None, grid: None };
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
        let mut p = Profile { idle: 256, decoding: 512, steps: 2, park: None, grid: None };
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
