#![forbid(unsafe_code)]

//! Single VegaRT CLI binary (`vegart serve`, `vegart inspect`, `vegart parity`, `vegart bench`).

mod cmd_bench;
mod cmd_inspect;
mod cmd_parity;
mod cmd_serve;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "vegart",
    version,
    about = "VegaRT — Pure Rust + HIP (gfx906) LLM Inference Engine"
)]
struct Cli {
    /// Emit structured JSON logs instead of human-readable tracing output.
    #[arg(long, global = true)]
    json_logs: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Start the native Rust OpenAI + Anthropic SSE HTTP server.
    Serve(Box<cmd_serve::ServeArgs>),
    /// Inspect GGUF/PLE/DFlash2 artifacts and validate dual-MI50 100% HBM2 VRAM & HiCache budgets.
    Inspect(cmd_inspect::InspectArgs),
    /// Execute the mandatory 5-path end-to-end parity gate (in-process --mock or live HTTP).
    Parity(cmd_parity::ParityArgs),
    /// Run isolated latency & throughput benchmarks (in-process --mock or live staging HTTP).
    Bench(cmd_bench::BenchArgs),
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if cli.json_logs {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .json()
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(env_filter).init();
    }

    let result = match cli.command {
        Commands::Serve(args) => cmd_serve::run(*args).await,
        Commands::Inspect(args) => cmd_inspect::run(args),
        Commands::Parity(args) => cmd_parity::run(args).await,
        Commands::Bench(args) => cmd_bench::run(args).await,
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
