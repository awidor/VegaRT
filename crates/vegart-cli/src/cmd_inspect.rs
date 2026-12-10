use std::path::PathBuf;

use clap::Args;
use serde::Serialize;
use vegart_core::dflash2_pack::DFlash2Pack;
use vegart_core::gguf::{GgufFile, StageWeightInventory};
use vegart_core::ple::PleTable;
use vegart_core::vram_budget::{GIB, VramBudgetInput, VramBudgetPlan};
use vegart_core::{ModelSpec, Qwen38FlashNextSpec, Result, VegaError};
use vegart_hip::HostFileMap;

#[derive(Debug, Args)]
pub(crate) struct InspectArgs {
    /// Optional path to a model `.gguf` file to parse and partition across Stage 0 / Stage 1.
    #[arg(long)]
    pub gguf: Option<PathBuf>,

    /// Optional path to a `.ple` table to validate header and row dimensions.
    #[arg(long)]
    pub ple: Option<PathBuf>,

    /// Optional path to a DFlash2 `.pack` file to inspect drafter weights and tap layers.
    #[arg(long)]
    pub dflash2: Option<PathBuf>,

    /// Fixed `PP=2` layer split (`0..layer_split` on GPU 0, `layer_split..48` on GPU 1).
    #[arg(long, default_value_t = 25)]
    pub layer_split: u16,

    /// Concurrent active sequence slots (`4..=16`).
    #[arg(long, default_value_t = 8)]
    pub max_slots: u16,

    /// Include FP16 dense prefill weight cache (`W16`) instead of direct INT8 prefill.
    #[arg(long)]
    pub w16_cache: bool,

    /// Disable elastic BF16 vision headroom (`~1,000 MiB` on GPU 0).
    #[arg(long)]
    pub no_elastic_vision: bool,

    /// L2 pinned host-RAM HiCache budget in GiB (`48..=64` typical).
    #[arg(long, default_value_t = 56)]
    pub l2_gib: u64,

    /// L3 NVMe persistence budget in GiB (`200..=500` typical).
    #[arg(long, default_value_t = 300)]
    pub l3_gib: u64,

    /// Fail if the inspected GGUF does not cover all model layers, embeddings, output head, and
    /// zero unmatched tensors.
    #[arg(long)]
    pub require_complete: bool,

    /// Output machine-readable JSON instead of a human-readable summary.
    #[arg(long)]
    pub json: bool,
}

#[derive(Serialize)]
struct GgufCoverageSummary {
    total_tensors: usize,
    assigned_tensors: usize,
    unmatched_tensors: usize,
    unmatched_bytes: u64,
    expected_layers: u16,
    covered_layers: usize,
    missing_layers: usize,
    has_token_embd: bool,
    has_output_head: bool,
    complete_model_coverage: bool,
}

#[derive(Serialize)]
struct InspectReport {
    model_spec: String,
    layer_split: u16,
    residency_estimate_only: bool,
    residency_note: String,
    gguf_inventory: Option<StageWeightInventory>,
    gguf_tensor_count: Option<usize>,
    gguf_coverage: Option<GgufCoverageSummary>,
    ple_rows: Option<u64>,
    ple_row_bytes: Option<u32>,
    dflash2_weight_bytes: Option<u64>,
    dflash2_tap_layers: Option<Vec<u16>>,
    vram_plan: VramBudgetPlan,
}

pub(crate) fn run(args: InspectArgs) -> Result<()> {
    let spec = Qwen38FlashNextSpec::new();
    let expected_layers = spec.geometry().n_layers;
    if args.layer_split == 0 || args.layer_split >= expected_layers {
        return Err(VegaError::InvalidConfig(format!(
            "layer_split={} must be in 1..{}",
            args.layer_split, expected_layers
        )));
    }

    let l2_bytes = args.l2_gib.checked_mul(GIB).ok_or_else(|| {
        VegaError::InvalidConfig(format!("l2_gib={} overflows u64 bytes", args.l2_gib))
    })?;
    let l3_bytes = args.l3_gib.checked_mul(GIB).ok_or_else(|| {
        VegaError::InvalidConfig(format!("l3_gib={} overflows u64 bytes", args.l3_gib))
    })?;

    let mut input = VramBudgetInput::balanced_mi50_profile(args.max_slots, args.w16_cache);
    input.layer_split = args.layer_split;
    input.elastic_vision_enabled = !args.no_elastic_vision;
    input.l2_ram_budget_bytes = l2_bytes;
    input.l3_nvme_budget_bytes = l3_bytes;

    let mut gguf_inventory = None;
    let mut gguf_tensor_count = None;
    let mut gguf_coverage = None;
    if let Some(gguf_path) = &args.gguf {
        let map = HostFileMap::open_snapshot(gguf_path)?;
        let gguf = GgufFile::parse(map.as_slice())?;
        let inv = gguf.stage_inventory(args.layer_split);
        let covered_in_range = inv
            .covered_layers
            .iter()
            .filter(|&&l| l < expected_layers)
            .count();
        let missing_layers = usize::from(expected_layers).saturating_sub(covered_in_range);
        let complete = inv.unmatched_tensors.is_empty()
            && missing_layers == 0
            && inv.has_token_embd
            && inv.has_output_head;

        if args.require_complete && !complete {
            return Err(VegaError::GgufParse(format!(
                "GGUF '{}' failed completeness check: covered_layers={covered_in_range}/{expected_layers}, unmatched_tensors={} ({} B), has_token_embd={}, has_output_head={}",
                gguf_path.display(),
                inv.unmatched_tensors.len(),
                inv.unmatched_bytes,
                inv.has_token_embd,
                inv.has_output_head
            )));
        }

        // Conservatively include any unmatched bytes in Stage 0 estimate rather than dropping them!
        input.model_weights_per_gpu = [
            inv.stage_bytes[0].saturating_add(inv.unmatched_bytes),
            inv.stage_bytes[1],
        ];
        let assigned_tensors = inv.stage_tensor_counts[0] + inv.stage_tensor_counts[1];
        gguf_tensor_count = Some(gguf.tensors.len());
        gguf_coverage = Some(GgufCoverageSummary {
            total_tensors: gguf.tensors.len(),
            assigned_tensors,
            unmatched_tensors: inv.unmatched_tensors.len(),
            unmatched_bytes: inv.unmatched_bytes,
            expected_layers,
            covered_layers: covered_in_range,
            missing_layers,
            has_token_embd: inv.has_token_embd,
            has_output_head: inv.has_output_head,
            complete_model_coverage: complete,
        });
        gguf_inventory = Some(inv);
    }

    let mut ple_rows = None;
    let mut ple_row_bytes = None;
    if let Some(ple_path) = &args.ple {
        let map = HostFileMap::open_snapshot(ple_path)?;
        let ple = PleTable::parse(map.as_slice())?;
        ple_rows = Some(ple.header.num_rows);
        ple_row_bytes = Some(ple.header.row_bytes);
    }

    let mut dflash2_weight_bytes = None;
    let mut dflash2_tap_layers = None;
    if let Some(df2_path) = &args.dflash2 {
        let map = HostFileMap::open_snapshot(df2_path)?;
        let pack = DFlash2Pack::parse(map.as_slice())?;
        let wbytes = pack.total_weight_bytes();
        input.dflash2_weights_stage1 = wbytes;
        dflash2_weight_bytes = Some(wbytes);
        dflash2_tap_layers = Some(pack.header.tap_layers);
    }

    let vram_plan = VramBudgetPlan::compute(&spec, &input)?;
    let report = InspectReport {
        model_spec: spec.geometry().name.clone(),
        layer_split: args.layer_split,
        residency_estimate_only: true,
        residency_note: "Host-side file arithmetic estimate only; actual 100% HBM2 residency requires live device allocation on dual MI50 GPUs".into(),
        gguf_inventory,
        gguf_tensor_count,
        gguf_coverage,
        ple_rows,
        ple_row_bytes,
        dflash2_weight_bytes,
        dflash2_tap_layers,
        vram_plan,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!("Model Spec:  {}", report.model_spec);
        println!("Note:        {}", report.residency_note);
        if let Some(cov) = &report.gguf_coverage {
            println!(
                "GGUF Parsed: {} tensors (layers={}/{}, unmatched={} [{} B], complete_coverage={})",
                cov.total_tensors,
                cov.covered_layers,
                cov.expected_layers,
                cov.unmatched_tensors,
                cov.unmatched_bytes,
                cov.complete_model_coverage
            );
        }
        if let (Some(r), Some(rb)) = (report.ple_rows, report.ple_row_bytes) {
            println!("PLE Table:   {r} rows x {rb} B");
        }
        if let (Some(wb), Some(taps)) = (report.dflash2_weight_bytes, &report.dflash2_tap_layers) {
            println!("DFlash2:     {wb} B weights, tap layers {taps:?}");
        }
        println!("{}", report.vram_plan);
    }

    Ok(())
}
