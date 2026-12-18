use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::Args;
use tokio::net::TcpListener;
use vegart_core::{PleIoMode, Result, RuntimeConfig};
use vegart_hip::{MockBackendConfig, MockStageBackend, StageBackend};
use vegart_runtime::VegaEngine;
use vegart_server::{
    AppState, ChatTemplateEngine, LlguidanceFactory, MetricsHistory, VegaTokenizer,
};

#[derive(Debug, Args)]
pub(crate) struct ServeArgs {
    /// Optional path to a `vegart.toml` configuration file.
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Bind address for the HTTP/SSE server (overrides config).
    #[arg(long)]
    pub bind: Option<String>,

    /// Logical model ID exposed in `/v1/models`.
    #[arg(long)]
    pub model_id: Option<String>,

    /// Additional model ID aliases exposed in `/v1/models` (repeatable).
    #[arg(long = "model-alias")]
    pub model_aliases: Vec<String>,

    /// Run using the stateful deterministic CPU `MockStageBackend` (no GPU required).
    #[arg(long)]
    pub r#mock: bool,

    /// Native Nano 95B-A7B pack produced by scripts/pack_nemo.py.
    #[arg(long, conflicts_with = "gguf")]
    pub nemo_pack: Option<PathBuf>,

    /// Path to main model `.gguf` shard 1 (overrides config).
    #[arg(long)]
    pub gguf: Option<PathBuf>,

    /// Path to PLE shard 2 `.gguf` (`per_layer_token_embd.weight`, overrides config / auto-detect).
    #[arg(long)]
    pub ple: Option<PathBuf>,

    /// Path to DFlash2 drafter `.pack` (`DF2P` v1 Q4_0 drafter, overrides config).
    #[arg(long)]
    pub dflash2_pack: Option<PathBuf>,

    /// Path to DFlash2 indexed draft vocabulary binary (`draft_vocab.bin`, overrides config).
    #[arg(long)]
    pub draft_vocab: Option<PathBuf>,

    /// Path to multimodal vision projector GGUF (`mmproj-*.gguf`, overrides config / auto-detect).
    #[arg(long)]
    pub vision: Option<PathBuf>,

    /// Disable elastic multimodal vision loading even if `mmproj-*.gguf` is present.
    #[arg(long)]
    pub no_vision: bool,

    /// Minimum merged vision tokens per image (`8` default).
    #[arg(long)]
    pub vision_min_tokens: Option<u32>,

    /// Maximum merged vision tokens per image (`1024` default).
    #[arg(long)]
    pub vision_max_tokens: Option<u32>,

    /// Idle timeout (seconds) before unloading the elastic vision projector from GPU 0 (`300` default).
    #[arg(long)]
    pub vision_idle_unload_secs: Option<u64>,

    /// Path to HuggingFace `tokenizer.json`.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,

    /// Path to Jinja2 chat template file (`.jinja`).
    #[arg(long)]
    pub chat_template: Option<PathBuf>,

    /// Optional L3 NVMe persistence cache directory.
    #[arg(long)]
    pub l3_dir: Option<PathBuf>,

    /// Maximum concurrent active slots (`1..=16`).
    #[arg(long)]
    pub max_slots: Option<u16>,

    /// Fixed `PP=2` layer split (`0..layer_split` on GPU 0, `layer_split..48` on GPU 1).
    #[arg(long, env = "VEGART_LAYER_SPLIT")]
    pub layer_split: Option<u16>,

    /// Disable speculative drafting (run pure target T=1 decode).
    #[arg(long)]
    pub no_spec: bool,

    /// Disable monolithic HIP graph capture (useful for diagnostic parity runs).
    #[arg(long)]
    pub no_graphs: bool,

    /// Enable Sarathi piggybacked mixed batching (`VEGA_BATCH_MIXED`).
    #[arg(long)]
    pub mixed_batch: bool,

    /// Enable fair-share shortest-remaining-prefill-first (SRPF) prefill scheduling.
    #[arg(long)]
    pub srpf_prefill: bool,

    /// PLE shard 2 I/O strategy (`ram` pre-faults & mlocks PLE in host RAM; `mmap` demand-pages).
    #[arg(long, env = "VEGART_PLE_IO", value_parser = ["ram", "mmap"])]
    pub ple_io: Option<String>,

    /// Enable solo intra-request A/B split-window speculative pipelining (`SoloPw2`).
    #[arg(long, env = "VEGART_SOLO_PW2")]
    pub solo_pw2: bool,

    /// Optional Bearer / `x-api-key` authentication token.
    #[arg(long, env = "VEGART_API_KEY")]
    pub api_key: Option<String>,

    /// Maximum seconds to drain in-flight requests on Ctrl-C / SIGTERM before forcing cancellation.
    #[arg(long, default_value_t = 15)]
    pub shutdown_drain_secs: u64,
}

pub(crate) async fn run(args: ServeArgs) -> Result<()> {
    let mut cfg = match &args.config {
        Some(p) => RuntimeConfig::from_file(p)?,
        None if args.r#mock => RuntimeConfig::mock_test_profile(),
        None => RuntimeConfig::default(),
    };

    if let Some(path) = args.nemo_pack {
        cfg.configure_nemo(path);
    }
    if let Some(bind) = args.bind {
        cfg.server.bind_addr = bind;
    }
    if let Some(mid) = args.model_id {
        cfg.model.model_id = mid;
    }
    if !args.model_aliases.is_empty() {
        cfg.model.model_aliases = args.model_aliases;
    }
    if let Some(gguf) = args.gguf {
        cfg.model.gguf_path = Some(gguf);
    }
    if let Some(ple) = args.ple {
        cfg.model.ple_path = Some(ple);
    }
    if let Some(df2) = args.dflash2_pack {
        cfg.model.dflash2_path = Some(df2);
    }
    if let Some(dv) = args.draft_vocab {
        cfg.model.draft_vocab_path = Some(dv);
    }
    if let Some(vis) = args.vision {
        cfg.model.vision_path = Some(vis);
        cfg.pipeline.elastic_vision = true;
    }
    if args.no_vision {
        cfg.pipeline.elastic_vision = false;
        cfg.model.vision_path = None;
    }
    if let Some(vmin) = args.vision_min_tokens {
        cfg.pipeline.vision_min_tokens = vmin;
    }
    if let Some(vmax) = args.vision_max_tokens {
        cfg.pipeline.vision_max_tokens = vmax;
    }
    if let Some(vidle) = args.vision_idle_unload_secs {
        cfg.pipeline.vision_idle_unload_secs = vidle;
    }
    if let Some(tok) = args.tokenizer {
        cfg.model.tokenizer_path = Some(tok);
    }
    if let Some(tmpl) = args.chat_template {
        cfg.model.chat_template_path = Some(tmpl);
    }
    if let Some(l3) = args.l3_dir {
        cfg.cache.l3_nvme_dir = Some(l3);
    }
    if let Some(slots) = args.max_slots {
        cfg.pipeline.max_active_slots = slots;
    }
    if let Some(ls) = args.layer_split {
        cfg.pipeline.layer_split = ls;
    }
    if args.no_spec {
        cfg.speculative.enabled = false;
    }
    if args.no_graphs {
        cfg.pipeline.enable_hip_graphs = false;
    }
    if args.mixed_batch {
        cfg.scheduler.mixed_batch_enabled = true;
    }
    if args.srpf_prefill {
        cfg.scheduler.srpf_prefill_enabled = true;
    }
    if let Some(ref mode) = args.ple_io {
        cfg.pipeline.ple_io = match mode.as_str() {
            "ram" => PleIoMode::Ram,
            _ => PleIoMode::Mmap,
        };
    }
    if args.solo_pw2 {
        cfg.speculative.solo_pw2 = true;
    }
    if let Some(key) = args.api_key {
        cfg.server.api_key = Some(key);
    }
    cfg.validate()?;

    let tokenizer = match &cfg.model.tokenizer_path {
        Some(path) => Arc::new(VegaTokenizer::from_file(path)?),
        None => Arc::new(VegaTokenizer::mock_byte_bpe()?),
    };
    if cfg.model.nemo_path.is_some() && !tokenizer.is_tekken() {
        return Err(vegart_core::VegaError::InvalidConfig("NemoChonk requires the converted Tekken v15 tokenizer".into()));
    }
    let template = match &cfg.model.chat_template_path {
        Some(path) => Arc::new(ChatTemplateEngine::from_file(path)?),
        None if cfg.model.nemo_path.is_some() => Arc::new(ChatTemplateEngine::nemo()),
        None => Arc::new(ChatTemplateEngine::qwen_default()),
    };

    let (engine, vocab_size, backend_label): (VegaEngine, usize, &'static str) = if args.r#mock {
        let l1_blocks = cfg.cache.l1_blocks_override.unwrap_or(256);
        let mock = Arc::new(MockStageBackend::new(MockBackendConfig {
            vocab_size: tokenizer.vocab_size(),
            max_slots: cfg.pipeline.max_active_slots,
            l1_block_capacity: l1_blocks,
            draft_mismatch_period: 0,
            probes: vec![],
        })?);
        let vocab = mock.vocab_size();
        (VegaEngine::spawn(cfg.clone(), mock)?, vocab, "mock")
    } else {
        #[cfg(feature = "hip")]
        {
            if cfg.model.nemo_path.is_some() {
                let hip = Arc::new(vegart_hip::NemoBackend::new(&cfg)?);
                let vocab = hip.vocab_size();
                (VegaEngine::spawn(cfg.clone(), hip)?, vocab, "nemo-gfx906")
            } else {
                let hip = Arc::new(vegart_hip::HipStageBackend::new(&cfg)?);
                let vocab = hip.vocab_size();
                (VegaEngine::spawn(cfg.clone(), hip)?, vocab, "hip-gfx906")
            }
        }
        #[cfg(not(feature = "hip"))]
        {
            return Err(vegart_core::VegaError::InvalidConfig(
                "production HIP GPU StageBackend requires building with `--features hip` against `libvegart_kernels.a` on a ROCm gfx906 host; pass `--mock` to serve locally with MockStageBackend".into(),
            ));
        }
    };

    let grammar_factory = Arc::new(LlguidanceFactory::from_tokenizer_for_vocab(
        &tokenizer,
        vocab_size,
    )?);

    let handle = engine.handle();
    let state = AppState {
        engine: handle.clone(),
        tokenizer,
        template,
        grammar_factory,
        api_key: cfg.server.api_key.clone(),
        history: MetricsHistory::spawn(handle.clone()),
    };
    state.validate()?;

    let app = vegart_server::router::build_router_with_groups(
        state, cfg.server.enable_cors, cfg.server.max_body_bytes, cfg.server.client_groups,
    );

    let listener = TcpListener::bind(&cfg.server.bind_addr).await?;
    let local_addr = listener.local_addr()?;
    tracing::info!(
        addr = %local_addr,
        model_id = %cfg.model.model_id,
        max_slots = cfg.pipeline.max_active_slots,
        backend = backend_label,
        "VegaRT server listening"
    );

    let drain_timeout = Duration::from_secs(args.shutdown_drain_secs);
    let drain_handle = handle.clone();
    let (drain_done_tx, drain_done_rx) = tokio::sync::oneshot::channel::<()>();

    // Order graceful shutdown strictly:
    //   1. Receive Ctrl-C or SIGTERM -> signal Axum FIRST so no new HTTP requests are admitted.
    //   2. Drain in-flight requests up to `drain_timeout`, then force-cancel any survivors so
    //      open SSE streams close explicitly with an error instead of hanging indefinitely.
    axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>())
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            tracing::info!(
                drain_secs = drain_timeout.as_secs(),
                "shutdown signal received; stopping HTTP admission and draining in-flight requests"
            );
            tokio::spawn(async move {
                drain_handle.drain_and_shutdown(drain_timeout).await;
                let _ = drain_done_tx.send(());
            });
        })
        .await?;

    // Ensure engine actor has completed drain/shutdown before exiting
    tokio::select! {
        _ = drain_done_rx => {}
        _ = tokio::time::sleep(drain_timeout + Duration::from_secs(2)) => {
            handle.shutdown().await;
        }
    }
    handle.shutdown().await;

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
