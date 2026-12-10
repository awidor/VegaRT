/*
 * VegaRT Internal C++ Launcher Declarations Connecting Modular gfx906 HIP Kernels.
 *
 * All functions return explicit VegaStatus codes and NEVER throw C++ exceptions.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

#include "quant_types.cuh"
#include "vegart_ffi.h"
#include "vegart_weights.h"

namespace vegart::kernels {

/* --- elementwise.cu --- */
VegaStatus launch_rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, hipStream_t stream) noexcept;
VegaStatus launch_silu_inplace(float* x, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens, int64_t h_v, hipStream_t stream) noexcept;
VegaStatus launch_scale_inplace(float* x, int64_t n, float s, hipStream_t stream) noexcept;
VegaStatus launch_add_inplace(float* dst, const float* src, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_f32_to_f16(const float* x, uint16_t* y, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_f16_to_f32(const uint16_t* x, float* y, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_f32_to_bf16(const float* x, uint16_t* y, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_swiglu_to_f16(const float* gate, const float* up, uint16_t* y, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_swiglu_f16_to_f16(const uint16_t* gate, const uint16_t* up, uint16_t* y, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_broadcast_streams(const float* x, float* r_out, int64_t n_tokens, int n_embd, int hc, hipStream_t stream) noexcept;
VegaStatus launch_hc_mean_streams(const float* r_in, float* out, int64_t n_tokens, int n_embd, int hc, hipStream_t stream) noexcept;
VegaStatus launch_add_streams_broadcast(float* r_io, const float* residual, int64_t n_tokens, int n_embd, int hc, hipStream_t stream) noexcept;
VegaStatus launch_add_streams_weighted(float* r_io, const float* residual, const float* inject, int64_t n_tokens, int n_embd, int hc, hipStream_t stream) noexcept;
VegaStatus launch_embed_rows(uint32_t quant_type, const void* table, size_t row_bytes, const uint32_t* token_ids,
                             int n_tokens, int n_embd, float* out, hipStream_t stream) noexcept;
VegaStatus launch_gather_rows_f32(const float* src, const uint32_t* row_indices, int n_rows, int cols,
                                  float* dst, hipStream_t stream) noexcept;
VegaStatus launch_cow_copy_partial_block(void* kv_pool_base, K8V4BlockLayoutDev layout,
                                         uint32_t src_block_id, uint32_t dst_block_id,
                                         uint32_t valid_tokens, hipStream_t stream) noexcept;

/* --- quantize_act.cu --- */
VegaStatus launch_quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_quantize_q8_1(const float* x, block_q8_1* blocks, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_quantize_q8_1_f32scale(const float* x, block_q8_1* blocks, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_swiglu_quantize_q8_1(const float* gate, const float* up, block_q8_1* out, int64_t n, hipStream_t stream) noexcept;
VegaStatus launch_dequant_to_f16(uint32_t quant_type, const void* src_blocks, int64_t row_bytes,
                                 int64_t rows, int64_t cols, uint16_t* dst_f16, hipStream_t stream) noexcept;
VegaStatus launch_dequant_soa_q8_0_to_f16(const int8_t* qs, const uint16_t* d, int64_t rows, int64_t cols,
                                          uint16_t* dst_f16, hipStream_t stream) noexcept;
VegaStatus launch_dequant_planar_q6k_to_f16(const VegaPlanarQ6KView& view, uint16_t* dst_f16,
                                            hipStream_t stream) noexcept;

/* --- rope.cu --- */
void build_rope_table_host(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) noexcept;
VegaStatus launch_rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot,
                                  const float* cos_tab, const float* sin_tab, const uint32_t* pos,
                                  hipStream_t stream) noexcept;

/* --- ple.cu --- */
VegaStatus launch_ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, int ple_dim, float* out, hipStream_t stream) noexcept;
VegaStatus launch_ple_postops(const float* key_proj, const float* hidden, const float* val_proj,
                              float* hist, const float* norm_key, const float* norm_query,
                              const float* norm_conv, const uint16_t* conv1d_f16,
                              float* out_result, float* scratch, float eps, hipStream_t stream) noexcept;
VegaStatus launch_ple_postops_multiseq(uint32_t num_seqs, int n_tokens,
                                       const uint32_t* seq_offsets, const uint16_t* slot_ids,
                                       float* all_slot_hist, const float* key_proj, const float* val_proj,
                                       float* r_io, const float* norm_key, const float* norm_query,
                                       const float* norm_conv, const uint16_t* conv1d_f16,
                                       float* d_buf_a, float* d_buf_b, float* d_gate,
                                       float eps, hipStream_t stream) noexcept;
VegaStatus launch_ple_conv_replay(const uint32_t* seq_offsets, const uint16_t* slot_ids,
                                  float* all_slot_hist, const float* norm_all,
                                  const uint16_t* conv1d_f16, float* scratch_dummy,
                                  hipStream_t stream) noexcept;

/* --- mmvq.cu --- */
VegaStatus launch_mmvq_wave64(uint32_t quant_type, const void* weights, const block_q8_1* x_q8_1,
                              float* y, int n_in, int n_out, int ncols, hipStream_t stream) noexcept;
VegaStatus launch_mmvq_planar_q6k(const VegaPlanarQ6KView& view, const block_q8_1* x_q8_1,
                                  float* y, int ncols, const int32_t* row_idx, int n_out_override,
                                  hipStream_t stream) noexcept;
/* M9: `fullk8` = 512-thread `fullk<8>` (dense 5..8 columns, indexed 8 columns) instead of the tiled `sw16<8>`.
 * Bitwise identical. */
constexpr bool kM9Q6kFullk8 = true;
VegaStatus launch_mmvq_planar_q6k_impl(bool fullk8, const VegaPlanarQ6KView& view, const block_q8_1* x_q8_1,
                                       float* y, int ncols, const int32_t* row_idx, int n_out_override,
                                       hipStream_t stream) noexcept;
VegaStatus launch_mmvq_planar_q6k_pair(const VegaPlanarQ6KView& v1, const VegaPlanarQ6KView& v2,
                                       const block_q8_1* x_q8_1, float* y1, float* y2, int ncols,
                                       hipStream_t stream) noexcept;
VegaStatus launch_mmvq_soa_q80(const VegaSoaQ80View& view, const block_q8_1* x_q8_1,
                               float* y, int ncols, hipStream_t stream) noexcept;
VegaStatus launch_mmvq_soa_q80_moe_combine(const VegaSoaQ80View& view, const block_q8_1* x_q8_1,
                                           const float* expert_out, const float* weights, int top_k,
                                           const float* shared_gate, float* dst, int ncols,
                                           hipStream_t stream) noexcept;
VegaStatus launch_mmvq_q6k_pair(const void* w1, const void* w2, const block_q8_1* x_q8_1,
                                float* y1, float* y2, int n_in, int n_out, int ncols, hipStream_t stream) noexcept;

/* M10 (Wave 2A-2) dense decode MMVQ. Every M10 kernel keeps the legacy per-lane K order and per-sub-block dot
 * products, so outputs are bit-identical to the legacy launches they replace. */
/* Internal pseudo quant type for a planar `Q6_K` view inside an `MmvqM10Mat`. */
constexpr uint32_t kMmvqM10PlanarQ6K = 0x80000006u;
/* One `n_in = 2560` decode matrix: AoS `Q4_K` / `Q5_K` / `IQ4_XS` / `Q6_K` row-major blocks (`w`), or a planar
 * `Q6_K` view (`w` = ql, `qh`, `scales`, `d`). `y` is `[ncols][n_out]` FP32. `cta_begin` is filled in by the
 * launchers. AoS `Q6_K` always runs on the K-tiled kernels. */
struct MmvqM10Mat {
    const void* w;
    const void* qh;
    const int8_t* scales;
    const uint16_t* d;
    float* y;
    uint32_t quant;
    uint32_t n_out;
    uint32_t cta_begin;
    uint32_t reserved;
};
constexpr int kMmvqM10NIn = 2560;
MmvqM10Mat mmvq_m10_mat_aos(uint32_t quant_type, const void* w, int n_out, float* y) noexcept;
MmvqM10Mat mmvq_m10_mat_planar(const VegaPlanarQ6KView& view, float* y) noexcept;
/* True when `m` (with input width `n_in`) can run on the M10 multi-matrix / shared-expert kernels. */
bool mmvq_m10_mat_ok(const MmvqM10Mat& m, int n_in) noexcept;
/* 1..3 matrices sharing one `x_q8_1` (`n_in = 2560`) in ONE launch (GDN `qkv + z`, QSA `q + k + v`), `ncols <= 8`
 * per chunk. `variant`: 1 = hoisted weight ring + full-K x, 2 = K-tiled x (4 waves/SIMD), 0 = auto (hoisted for
 * 1..2-column chunks, K-tiled for 3..8); production uses `kMmvqM10MultiVariant`. */
constexpr int kMmvqM10MultiVariant = 0;
VegaStatus launch_mmvq_m10_multi_impl(int variant, const MmvqM10Mat* mats, int n_mats,
                                      const block_q8_1* x_q8_1, int ncols, hipStream_t stream) noexcept;
VegaStatus launch_mmvq_m10_multi(const MmvqM10Mat* mats, int n_mats, const block_q8_1* x_q8_1, int ncols,
                                 hipStream_t stream) noexcept;
/* Shared expert `gate + up` (`Q4_K` / `Q5_K` / `IQ4_XS` / planar `Q6_K` each, `n_in = 2560`, `n_out % 32 == 0`)
 * + SwiGLU + `Q8_1` in ONE launch: `gate.y` / `up.y` receive the raw projections (`[ncols][n_out]`, bitwise ==
 * the legacy MMVQ outputs) and `hq` the `[ncols][n_out / 32]` `Q8_1` SwiGLU (bitwise ==
 * `launch_swiglu_quantize_q8_1`). */
constexpr int kMmvqM10ShexpVariant = 0; /* same variant numbering as `launch_mmvq_m10_multi_impl` */
VegaStatus launch_mmvq_m10_shexp_impl(int variant, const MmvqM10Mat& gate, const MmvqM10Mat& up,
                                      const block_q8_1* x_q8_1, block_q8_1* hq, int ncols,
                                      hipStream_t stream) noexcept;
VegaStatus launch_mmvq_m10_shexp(const MmvqM10Mat& gate, const MmvqM10Mat& up, const block_q8_1* x_q8_1,
                                 block_q8_1* hq, int ncols, hipStream_t stream) noexcept;
/* Shared-expert down + routed combine: `variant` 0 = legacy kernel, 1 = M10 hoisted-load kernel (`n_in = 640`,
 * `top_k <= 10`; anything else falls back to legacy). Production = `kMmvqM10CombineVariant`. */
constexpr int kMmvqM10CombineVariant = 1;
VegaStatus launch_mmvq_soa_q80_moe_combine_impl(int variant, const VegaSoaQ80View& view, const block_q8_1* x_q8_1,
                                                const float* expert_out, const float* weights, int top_k,
                                                const float* shared_gate, float* dst, int ncols,
                                                hipStream_t stream) noexcept;
/* SoA `Q8_0` `n_in = 6144` (`ssm_out` / `attn_output`): `variant` -1 = legacy, 1 = 2-deep prefetch, 2 = 4-deep,
 * 0 = auto (4-deep for 1..2-column chunks, 2-deep for 3..8). Other widths fall back to legacy. */
constexpr int kMmvqM10SoaVariant = 0;
VegaStatus launch_mmvq_soa_q80_impl(int variant, const VegaSoaQ80View& view, const block_q8_1* x_q8_1,
                                    float* y, int ncols, hipStream_t stream) noexcept;

/* --- mmq_prefill.cu (M11) --- */
/* Pseudo quant types for the repacked layouts an `MmqMat` can point at. */
constexpr uint32_t kMmqPlanarQ6K = 0x80000006u; /* `w` = ql, `qh`, `scales`, `d` (VegaPlanarQ6KView) */
constexpr uint32_t kMmqSoaQ80 = 0x80000008u;    /* `w` = qs, `d` (VegaSoaQ80View) */
/* One dense prefill projection: `y[token * ldy + row] = W[row, :] . x[token, :]` (`n_in % 256 == 0` for the
 * K-quants, `% 64` for SoA `Q8_0`). */
struct MmqMat {
    const void* w;
    const void* qh;
    const int8_t* scales;
    const uint16_t* d;
    uint32_t quant;
    uint32_t n_in;
    uint32_t n_out;
    uint32_t ldy;
    /* M14: `1` = `y` is FP16 (`uint16_t*`, the saturating `launch_f32_to_f16` conversion of the FP32 result). */
    uint32_t y_f16;
};
MmqMat mmq_mat_aos(uint32_t quant_type, const void* w, int n_in, int n_out) noexcept;
MmqMat mmq_mat_planar_q6k(const VegaPlanarQ6KView& v) noexcept;
MmqMat mmq_mat_soa_q80(const VegaSoaQ80View& v) noexcept;
/* SoA `Q8_0`, planar / AoS `Q6_K`, AoS `Q4_K` / `Q5_K` / `IQ4_XS`. */
bool mmq_prefill_supported(const MmqMat& m) noexcept;
/* `VEGART_PREFILL_MMQ`: `0` = legacy dequant + rocBLAS everywhere, `m11` = the M11-M13 MMQ set (2), otherwise (1,
 * default) MMQ where it is proven faster. */
int mmq_prefill_mode() noexcept;
/* True when `bench_mmq_prefill` measured MMQ faster than dequant + rocBLAS for this matrix at `n_tok` on MI50. */
bool mmq_prefill_wins(const MmqMat& m, int n_tok) noexcept;
/* Block-major Q8_1 activations for the MMQ GEMMs: record (b, t) = token `t`'s 32-element sub-block `b`, with the
 * exact values of the decode `mmvq` `block_q8_1` (`d` / `s` = its FP16 `ds` widened to FP32). */
struct MmqAct {
    int8_t* qs;   /* [n_in / 32][ldt][32] */
    float* d;     /* [n_in / 32][ldt] */
    float* s;     /* [n_in / 32][ldt] */
    uint32_t ldt; /* token stride = n_tok rounded up to 64, + 16 (padding tokens are zero-filled) */
};
size_t mmq_act_bytes(int n_in, int n_tok) noexcept;
MmqAct mmq_act_carve(void* buf, int n_in, int n_tok) noexcept;
/* FP32 `x[t * ldx + k]` -> block-major Q8_1 (same per-element formula as `launch_quantize_q8_1`). */
VegaStatus launch_quantize_q8_1_mmq(const float* x, int64_t ldx, int n_in, int n_tok, const MmqAct& a,
                                    hipStream_t stream) noexcept;
/* M14: the same from FP16 `x` (each element widened exactly to FP32 first), for projections whose prefill input
 * is only materialized in FP16 (QSA / GDN out, shared-expert down). */
VegaStatus launch_quantize_q8_1_mmq_f16(const uint16_t* x, int64_t ldx, int n_in, int n_tok, const MmqAct& a,
                                        hipStream_t stream) noexcept;
/* `y[t * ldy + row]` FP32 (or FP16 with `m.y_f16`). Bitwise batch-invariant (fixed per-output sub-block order) and
 * bitwise identical across the 10 tile variants. */
inline constexpr int kMmqProdVariant = 6; /* M11 tile shape; M14 picks per (format, N) in `mmq_prefill_variant` */
int mmq_prefill_variant(const MmqMat& m, int n_tok) noexcept;
VegaStatus launch_mmq_prefill(const MmqMat& m, const MmqAct& x, float* y, int n_tok, hipStream_t stream) noexcept;
VegaStatus launch_mmq_prefill_variant(int variant, const MmqMat& m, const MmqAct& x, float* y, int n_tok,
                                      hipStream_t stream) noexcept;

/* --- router.cu --- */
VegaStatus launch_bf16_mmvf_wave64(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int n_in, int n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, hipStream_t stream, int n_out_aux = 1) noexcept;
VegaStatus launch_bf16_dot1_batch(const float* x, const uint16_t* w, float* y, int n_in, int n_tok,
                                  hipStream_t stream) noexcept;
VegaStatus launch_bf16_dot1_f16_batch(const uint16_t* x_f16, const uint16_t* w, float* y, int n_in, int n_tok,
                                      hipStream_t stream) noexcept;
VegaStatus launch_router_top10_wave64(const float* logits, int n_tokens, int n_expert, int k,
                                      int32_t* ids, float* weights, hipStream_t stream) noexcept;
VegaStatus launch_group_routed_experts(const int32_t* ids, int n_tokens, int top_k, int n_experts,
                                       const uint64_t* expert_ptrs, uint64_t* grp_ptr, int32_t* grp_start,
                                       int32_t* n_groups, int32_t* ent_tok, int32_t* ent_dst,
                                       hipStream_t stream) noexcept;
VegaStatus launch_router_top10_and_group(const float* logits, int n_tokens, int n_experts, int top_k,
                                         const uint64_t* expert_ptrs,
                                         int32_t* ids, float* weights,
                                         uint64_t* grp_ptr, int32_t* grp_start, int32_t* n_groups,
                                         int32_t* ent_tok, int32_t* ent_dst,
                                         hipStream_t stream) noexcept;
/* M9 router impl (`n_tokens <= 8`): 0 = legacy, 1 = DPP/readlane sorted-head top-k selection
 * (`router_top10_and_group_v2_kernel`). Bitwise identical in ids, weights and grouping. */
constexpr int kM9RouterImpl = 1;
VegaStatus launch_router_top10_and_group_impl(int impl, const float* logits, int n_tokens, int n_experts,
                                              int top_k, const uint64_t* expert_ptrs,
                                              int32_t* ids, float* weights,
                                              uint64_t* grp_ptr, int32_t* grp_start, int32_t* n_groups,
                                              int32_t* ent_tok, int32_t* ent_dst,
                                              hipStream_t stream) noexcept;
VegaStatus launch_moe_combine_weighted(const float* expert_out, const float* weights, int n_tokens,
                                       int top_k, int n_embd, const float* shared_out,
                                       const float* shared_gate, float* dst, hipStream_t stream) noexcept;
VegaStatus launch_moe_combine_weighted_shexp_f16(const float* expert_out, const float* weights, int n_tokens,
                                                 int top_k, int n_embd, const uint16_t* shared_out_f16,
                                                 const float* shared_gate, float* dst, hipStream_t stream) noexcept;

/* --- moe_decode.cu --- */
/* Lever 2A fast kernels per stage (`fast_mask` 0 = legacy kernels only; every mask is bitwise identical). */
constexpr uint32_t kMoeDecodeFastGateUp = 1u;
constexpr uint32_t kMoeDecodeFastDown = 2u;
constexpr uint32_t kMoeDecodeFastAll = kMoeDecodeFastGateUp | kMoeDecodeFastDown;
/* Production policy (`bench_moe_decode` on MI50 / clang 17, 48-layer weighted): fast gate/up at every T
 * (1.02-1.04x at T >= 2); fast Down only for single-token steps (neutral at T = 1, 0.97-0.98x at T >= 2). */
constexpr uint32_t moe_decode_fast_mask(int n_tok) noexcept {
    return kMoeDecodeFastGateUp | ((n_tok == 1) ? kMoeDecodeFastDown : 0u);
}
/* `launch_moe_decode_mode12_impl(moe_decode_fast_mask(n_tok), ...)`. */
VegaStatus launch_moe_decode_mode12(uint32_t gu_type, uint32_t down_type,
                                    const uint64_t* grp_ptr, const int32_t* grp_start,
                                    const int32_t* n_groups, const int32_t* ent_tok,
                                    const int32_t* ent_dst, const block_q8_1* xq,
                                    block_q8_1* hq_scratch, float* out,
                                    int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                    size_t up_off, size_t down_off, int n_tok, int max_groups,
                                    hipStream_t stream) noexcept;
/* Parity/bench hook with an explicit `fast_mask`. */
VegaStatus launch_moe_decode_mode12_impl(uint32_t fast_mask, uint32_t gu_type, uint32_t down_type,
                                         const uint64_t* grp_ptr, const int32_t* grp_start,
                                         const int32_t* n_groups, const int32_t* ent_tok,
                                         const int32_t* ent_dst, const block_q8_1* xq,
                                         block_q8_1* hq_scratch, float* out,
                                         int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                         size_t up_off, size_t down_off, int max_groups,
                                         hipStream_t stream) noexcept;

/* --- moe_prefill.cu --- */
VegaStatus launch_moe_prefill_small_f32scale(uint32_t gu_type, uint32_t down_type,
                                             const uint64_t* grp_ptr, const int32_t* grp_start,
                                             const int32_t* n_groups, const int32_t* ent_tok,
                                             const int32_t* ent_dst, const block_q8_1* xq_f32scale,
                                             block_q8_1* hq_scratch, float* out, int max_groups,
                                             int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                             size_t up_off, size_t down_off, hipStream_t stream) noexcept;
VegaStatus launch_moe_prefill_i8w2(uint32_t gu_type, uint32_t down_type,
                                   const uint64_t* grp_ptr, const int32_t* grp_start,
                                   const int32_t* n_groups, const int32_t* ent_tok,
                                   const int32_t* ent_dst, const block_q8_1* xq_f32scale,
                                   block_q8_1* hq_scratch, float* out,
                                   int32_t* tile_off_scratch, int total_entries, int max_groups,
                                   int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                   size_t up_off, size_t down_off, hipStream_t stream) noexcept;
/* Same as launch_moe_prefill_i8w2 with an explicit schedule: 0 = legacy i8w2, 1 = pipelined
 * i8w2p for gate/up and down, 2 = pipelined gate/up only, 3 = pipelined down only, 4 =
 * register-weight i8rw for gate/up and down, 5 = i8rw gate/up only, 6 = i8rw down only, 7 = M4
 * auto (i8rw bm 8, i8rw_lds bm 16 up to avg 24, then i8rw / i8w2 bm 32-64), 8 = i8rw_lds bm 16,
 * 9 = v3 i8rw_lds bm 32 on the expert-clustered CTA schedule, 10 = v3 auto (v3 i8rw_lds bm 16
 * from avg 9 up to below VEGART_MOE_PF_V3_MAX_AVG = 25, 11 elsewhere), 11 = 7 on the clustered
 * schedule. All schedules produce bitwise-identical outputs; launch_moe_prefill_i8w2 uses
 * moe_prefill_impl_default() (VEGART_MOE_PF_IMPL = 0-11 or "auto"; default auto = 10, 0 forces
 * legacy, 7 the M4 policy). */
VegaStatus launch_moe_prefill_i8w2_impl(int impl, uint32_t gu_type, uint32_t down_type,
                                        const uint64_t* grp_ptr, const int32_t* grp_start,
                                        const int32_t* n_groups, const int32_t* ent_tok,
                                        const int32_t* ent_dst, const block_q8_1* xq_f32scale,
                                        block_q8_1* hq_scratch, float* out,
                                        int32_t* tile_off_scratch, int total_entries, int max_groups,
                                        int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                        size_t up_off, size_t down_off, hipStream_t stream) noexcept;
int moe_prefill_impl_default() noexcept;

/* --- hc.cu --- */
struct HcStepArgs {
    const float* r_in;
    float* r_out;
    const float* bo_prev;
    const float* inj_prev;
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    float* rs;
    float* lo;
    float* inject_out;
    float* mixed;
    block_q8_1* q8_mixed;
    uint32_t* q8_cnt;
    float eps;
    int apply_prev;
    int weights_are_f16;
    uint16_t* mixed_f16 = nullptr;
    block_q8_1* q8_f32scale = nullptr;
    const uint16_t* bo_prev_f16 = nullptr;
};
VegaStatus launch_hc_step_fdot2(const HcStepArgs* args_host, int n_tok, float* xn_scratch,
                                float* part_scratch, hipStream_t stream) noexcept;
VegaStatus launch_hc_step_batch(const HcStepArgs& base, int n_tok, float* xn_scratch,
                                float* part_scratch, hipStream_t stream,
                                uint16_t* xn_f16_scratch = nullptr,
                                float* g_tmp_scratch = nullptr,
                                uint16_t* lo_f16_scratch = nullptr) noexcept;
/* M11: HC down (`320 x 10240`) as 4 per-stream `320 x 2560` FP32 GEMMs (one strided-batched rocBLAS call) into
 * `part[4][n_tok][320]`, summed in fixed order `((p0 + p1) + p2) + p3`, then SiLU(s / HC) -> lo_f32 (optional) +
 * lo_f16. M14 tunes the batched GEMM per N bucket and uses it for `n_tok <= kHcDownSplit4MaxN`, where it beats the
 * single GEMM; `VEGART_HC_DOWN_SPLIT4=0` keeps the single GEMM, `=legacy` restores M13 (`n_tok <= 160`, untuned). */
/* M14 bench_mmq_prefill full-path us (single FP16-out GEMM + SiLU vs tuned split-4): N = 64: 346 vs 105, 256: 418 vs
 * 298, 320: 477 vs 306, 512: 553 vs 406, 640: 566 vs 521, 704: 563 vs 552, 768: 576 vs 596, 1024: 744 vs 784. */
constexpr int kHcDownSplit4MaxN = 640;
bool hc_down_split4_wins(int n_tok) noexcept;
/* Single `320 x 10240` HC down GEMM (FP16 or FP32 output into `down_scratch`) + SiLU(s / HC) -> lo_f32 + lo_f16. */
VegaStatus launch_hc_down_silu_single(void* rocblas_handle, const uint16_t* w_down_f16, const uint16_t* xn_f16,
                                      void* down_scratch, bool f16_out, float* lo_f32, uint16_t* lo_f16, int n_tok,
                                      hipStream_t stream) noexcept;
VegaStatus launch_hc_down_silu_split4(void* rocblas_handle, const uint16_t* w_down_f16, const uint16_t* xn_f16,
                                      float* part, float* lo_f32, uint16_t* lo_f16, int n_tok,
                                      hipStream_t stream) noexcept;
VegaStatus launch_hc_step_prefill_rocblas(const HcStepArgs& base, int n_tok, void* rocblas_handle,
                                          void* scratch_ptr, size_t scratch_bytes,
                                          hipStream_t stream) noexcept;

/* --- qsa.cu --- */
VegaStatus launch_fwht256(const float* src, float* dst, int64_t n_rows, hipStream_t stream) noexcept;
VegaStatus launch_kv_append_k8v4_paged(void* kv_pool_base, K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                       const uint32_t* page_table, const uint32_t* token_positions,
                                       const float* k_f32, const float* v_fwht_f32, int n_tokens,
                                       hipStream_t stream) noexcept;
VegaStatus launch_qsa_indexer_append_paged(void* kv_pool_base, K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                           const uint32_t* page_table, const uint32_t* token_positions,
                                           const float* raw_idx_k, const float* gamma, float eps,
                                           float* slot_tail, float* slot_dead,
                                           const float* rope_cos, const float* rope_sin,
                                           int n_tokens, hipStream_t stream) noexcept;
VegaStatus launch_qsa_score_fdot2_paged(const void* kv_pool_base, K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                        const uint32_t* page_table, const float* q_idx,
                                        const uint32_t* query_positions, int n_queries,
                                        int max_pages, bool strict_causal, float* out_scores,
                                        hipStream_t stream) noexcept;
VegaStatus launch_qsa_score_multiseq(const void* kv_pool_base, K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                     const uint32_t* page_table, const uint32_t* pt_offsets,
                                     const uint32_t* seq_of_tok, const float* q_idx,
                                     const uint32_t* tok_positions, uint32_t num_seqs, int n_tokens,
                                     int max_pages, bool strict_causal, float* out_scores,
                                     hipStream_t stream) noexcept;
VegaStatus launch_qsa_topk_split(const float* scores, const uint32_t* query_positions,
                                 int n_queries, int max_pages, int top_k,
                                 int32_t* out_cell_ids, int32_t* out_widths,
                                 void* scratch, hipStream_t stream) noexcept;
VegaStatus launch_qsa_decode_attn_paged(const float* q, const void* kv_pool_base, K8V4BlockLayoutDev layout,
                                        uint32_t qsa_layer_idx, const uint32_t* page_table,
                                        const int32_t* cell_ids, const int32_t* widths,
                                        int n_queries, int cap, float scale, float* out_attn,
                                        void* scratch, hipStream_t stream) noexcept;
VegaStatus launch_qsa_prompt_attn_grouped_paged(const float* q, const void* kv_pool_base, K8V4BlockLayoutDev layout,
                                                uint32_t qsa_layer_idx, const uint32_t* page_table,
                                                const int32_t* cell_ids, const int32_t* widths,
                                                int n_queries, int cap, float scale, float* out_attn,
                                                hipStream_t stream) noexcept;
VegaStatus launch_qsa_flash_grouped_multiseq(const float* q, const void* kv_pool_base, K8V4BlockLayoutDev layout,
                                             uint32_t qsa_layer_idx, const uint32_t* page_table,
                                             const uint32_t* pt_offsets, const uint32_t* seq_of_tok,
                                             const uint32_t* tok_positions, const int32_t* cell_ids,
                                             const int32_t* widths, int n_tokens, int cap, float scale,
                                             float* out_attn, hipStream_t stream,
                                             bool dense_only = false) noexcept;
VegaStatus launch_qsa_gate_attn(const float* attn_in, const float* gate_logits, float* out,
                                int64_t n_elems, hipStream_t stream) noexcept;
VegaStatus launch_qsa_gate_quantize_q8_1(const float* attn_in, const float* gate_logits,
                                         block_q8_1* out_q8, int64_t n_elems, hipStream_t stream) noexcept;
VegaStatus launch_qsa_fwht256_gate_quantize_q8_1(const float* attn_in, const float* gate_logits,
                                                 block_q8_1* out_q8, int64_t n_rows, hipStream_t stream) noexcept;
VegaStatus launch_qsa_fwht256_gate_to_f16(const float* attn_in, const float* gate_logits,
                                          uint16_t* out_f16, int64_t n_rows, hipStream_t stream) noexcept;
VegaStatus launch_qsa_attn_prefill12_v3(const float* q, const float* gate_logits, const void* kv_pool_base,
                                        K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                        const uint32_t* page_table, const uint32_t* pt_offsets,
                                        const uint32_t* seq_of_tok, const int32_t* cell_ids,
                                        const int32_t* widths, int n_tokens, int cap, float scale,
                                        bool use_dot2_v, uint16_t* out_f16, hipStream_t stream,
                                        int q_variant = 1) noexcept;
/* `q_variant`: 1 (M14 default) = the wave's Q rows as SGPR operands straight from global memory + register-prefetched
 * K groups, 9 KiB LDS, 62-63 VGPRs, 4 W/SIMD; 0 = M13 (Q staged in 12 KiB LDS, 3 W/SIMD). Bitwise identical. */
VegaStatus launch_qsa_attn_splitk_fused(const float* q, const void* kv_pool_base, K8V4BlockLayoutDev layout,
                                        uint32_t qsa_layer_idx, const uint32_t* page_table,
                                        const uint32_t* pt_offsets, const uint32_t* seq_of_tok,
                                        const int32_t* cell_ids, const int32_t* widths,
                                        const float* gate_logits, int n_tokens, int cap, float scale,
                                        int n_splits, float* part_acc, float* part_m, float* part_l,
                                        block_q8_1* out_q8, hipStream_t stream) noexcept;

/* --- gdn.cu --- */
VegaStatus launch_gdn_conv_l2(float* conv_hist, const float* qkv, const float* conv_w, float* h_out,
                              int channels, int qk_heads, float eps, hipStream_t stream) noexcept;
VegaStatus launch_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                         const float* dt_bias, const float* ssm_a, float* gate, float* beta,
                         int n_embd, int h_v, hipStream_t stream) noexcept;
VegaStatus launch_gdn_ab_batch(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                               const float* dt_bias, const float* ssm_a, float* gate, float* beta,
                               int n_embd, int h_v, int n_tok, hipStream_t stream) noexcept;
/* M9: token-parallel `gdn_ab_tok_wave64_kernel<5>` (`n_embd == 2560`) for `n_tok <= impl`; 0 = legacy only.
 * Bitwise identical to the legacy per-token chain. */
constexpr int kM9GdnAbTokMax = 16;
VegaStatus launch_gdn_ab_batch_impl(int impl, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                                    const float* dt_bias, const float* ssm_a, float* gate, float* beta,
                                    int n_embd, int h_v, int n_tok, hipStream_t stream) noexcept;
/* --- dflash2.cu: M9 fused conv2 + residual + RMSNorm + Q8 xsum (fully unrolled `H = 2560`, bitwise identical) --- */
constexpr bool kM9Df2Conv2Unroll = true;
VegaStatus launch_df2_conv2_resid_norm_quant_xsum_impl(int impl, const float* x_base, const float* dyn_base,
                                                     int dyn_stride, int dyn_col_off, const float* conv_base,
                                                     float* h_base, const float* norm_w, float* xn_base,
                                                     int8_t* xq_base, float* xd_base, int16_t* xsum_base,
                                                     int rows, int H, int group, float eps, int bs,
                                                     hipStream_t stream) noexcept;
/* --- stage_forward.cu: M9 decode GDN recurrence selector ---
 * impl 0 = legacy `gdn_rec_multiseq_kernel`, 4 = `gdn_rec_dec_kernel<4>` (4 adjacent columns per lane),
 * 8 = `gdn_rec_bf_8x8_t8lds_kernel` (write_out only). All bitwise identical on `oc_all` and the state.
 * `m9_gdn_rec_impl` (MI50 bench): decode forwards (`write_out`) take `dec<4>` from 2 tokens in total (1 seq x 1
 * token ties), ReplaySSM rollback replays (`!write_out`, 1 seq) from 3 kept tokens (1-2 tokens are faster on legacy). */
constexpr int kM9GdnRecImpl = 4;
constexpr int m9_gdn_rec_impl(uint32_t n_tokens, uint32_t num_seqs, bool write_out) noexcept {
    return (write_out ? n_tokens >= 2u : n_tokens >= 3u * num_seqs) ? kM9GdnRecImpl : 0;
}
VegaStatus launch_gdn_rec_multiseq_impl(int impl, bool write_out, uint8_t* gdn_slot_states, size_t stage_gdn_bytes,
                                        uint32_t gdn_local_idx, uint32_t num_seqs, const uint32_t* seq_offsets,
                                        const uint16_t* slot_ids, const float* h_all, const float* gate_all,
                                        const float* beta_all, float* oc_all, hipStream_t stream) noexcept;
VegaStatus launch_gdn_ab_postop_f32(const float* ab_f32, const float* dt_bias, const float* ssm_a,
                                    float* gate, float* beta, int h_v, int n_tok,
                                    hipStream_t stream) noexcept;
VegaStatus launch_gdn_step_norm(float* state, const float* q, const float* k, const float* v,
                                const float* gate, const float* beta, const float* z,
                                const float* gamma, float eps, float* y, int h_k, int h_v,
                                hipStream_t stream) noexcept;
VegaStatus launch_gdn_step_split(float* state, const float* hbuf, int C, const float* gate,
                                 const float* beta, float* y_out, int h_k, int h_v, int T,
                                 const int32_t* n_keep, int t_out_begin, bool write_out,
                                 hipStream_t stream) noexcept;
VegaStatus launch_gdn_state_replay(float* state, const float* hbuf, int C, const float* gate,
                                   const float* beta, int h_k, int h_v, int T,
                                   const int32_t* n_keep, hipStream_t stream) noexcept;
VegaStatus launch_gdn_rec_quad2c(float* state, const float* hbuf, const float* gate, const float* beta,
                                 float* oc_out, int64_t T, hipStream_t stream) noexcept;
VegaStatus launch_gdn_chunked_wy_multiseq(uint8_t* gdn_slot_states, size_t stage_gdn_bytes,
                                          uint32_t gdn_local_idx, uint32_t num_seqs, int n_tok,
                                          const uint32_t* seq_offsets, const uint16_t* slot_ids,
                                          const float* h_all, const float* gate_all,
                                          const float* beta_all, float* oc_all,
                                          void* scratch_ptr, size_t scratch_bytes,
                                          hipStream_t stream) noexcept;
VegaStatus launch_gdn_out_norm_batch(const float* z, const float* gamma, float eps, float* y,
                                     int64_t rows, hipStream_t stream) noexcept;
VegaStatus launch_gdn_out_norm_to_f16(const float* z, const float* gamma, float eps,
                                      const float* y_in, uint16_t* y_f16_out,
                                      int64_t rows, hipStream_t stream) noexcept;
VegaStatus launch_gdn_out_norm_z_f16_to_f16(const uint16_t* z_f16, const float* gamma, float eps,
                                            const float* y_in, uint16_t* y_f16_out,
                                            int64_t rows, hipStream_t stream) noexcept;
VegaStatus launch_gdn_rec_bf_8x8_t8lds(uint8_t* gdn_slot_states, size_t stage_gdn_bytes,
                                       uint32_t gdn_local_idx, uint32_t num_seqs,
                                       const uint32_t* seq_offsets, const uint16_t* slot_ids,
                                       const float* h_all, const float* gate_all,
                                       const float* beta_all, float* oc_all,
                                       hipStream_t stream) noexcept;
VegaStatus launch_gdn_out_norm_to_q8_1(const float* z, const float* gamma, float eps,
                                       const float* y_in, block_q8_1* y_q8_out,
                                       int64_t rows, hipStream_t stream) noexcept;

/* --- dflash2.cu --- */
VegaStatus launch_df2_quant_rows_xsum(const float* x, int K, int ncols, int8_t* xq, float* xd,
                                      int16_t* xsum, hipStream_t stream) noexcept;
VegaStatus launch_df2_gemm_q4_xsum(const int8_t* wq_tiled, const uint16_t* wd_tiled,
                                   const int8_t* xq, const float* xd, const int16_t* xsum,
                                   float* y, int n_in, int n_out, int ncols, hipStream_t stream) noexcept;
VegaStatus launch_df2_gemm_q4_qkv(const int8_t* wq_q, const uint16_t* wd_q, float* y_q, int q_out,
                                  const int8_t* wq_k, const uint16_t* wd_k, float* y_k, int kv_out,
                                  const int8_t* wq_v, const uint16_t* wd_v, float* y_v,
                                  const int8_t* xq, const float* xd, const int16_t* xsum,
                                  int n_in, int ncols, hipStream_t stream) noexcept;
VegaStatus launch_df2_gemm_q4_gate_up_swiglu(const int8_t* wq_g, const uint16_t* wd_g,
                                             const int8_t* wq_u, const uint16_t* wd_u,
                                             const int8_t* xq, const float* xd, const int16_t* xsum,
                                             float* y_swiglu, int n_in, int n_out, int ncols,
                                             hipStream_t stream,
                                             float* tmp_gate = nullptr, float* tmp_up = nullptr) noexcept;
/* Lever 2A. Parity hook: `variant` forces the 16-row (`kDf2GemmSw16`) or 8-row (`kDf2GemmSw8`) CTA kernels for
 * `ncols <= 16` (bitwise identical by construction); `launch_df2_gemm_q4_xsum` == `kDf2GemmAuto`. */
constexpr int kDf2GemmAuto = 0;
constexpr int kDf2GemmSw16 = 1;
constexpr int kDf2GemmSw8 = 2;
VegaStatus launch_df2_gemm_q4_xsum_variant(const int8_t* wq_tiled, const uint16_t* wd_tiled,
                                           const int8_t* xq, const float* xd, const int16_t* xsum,
                                           float* y, int n_in, int n_out, int ncols, int variant,
                                           hipStream_t stream) noexcept;
/* Fused gate+up GEMM + SwiGLU + Q8-xsum quantization (bitwise == `launch_df2_gemm_q4_gate_up_swiglu` followed by
 * `launch_df2_quant_rows_xsum(y_swiglu, n_out, ...)`). Needs `df2_gate_up_swiglu_q8_supported(n_out, ncols)`;
 * `yq/yd/ysum` ([ncols, n_out], [ncols, n_out/32] x2) must not alias `xq/xd/xsum`. */
bool df2_gate_up_swiglu_q8_supported(int n_out, int ncols) noexcept;
VegaStatus launch_df2_gemm_q4_gate_up_swiglu_q8(const int8_t* wq_g, const uint16_t* wd_g,
                                                const int8_t* wq_u, const uint16_t* wd_u,
                                                const int8_t* xq, const float* xd, const int16_t* xsum,
                                                int8_t* yq, float* yd, int16_t* ysum,
                                                int n_in, int n_out, int ncols, hipStream_t stream) noexcept;
/* Q4_0 candidate selector walk (one slot), parity hook: `legacy` selects the pre-Lever-2A walk (dependent
 * pred/succ/toptok HBM loads every step) instead of the production prefetching walk. Same outputs bitwise.
 * `depth_tscale` (`VEGA_DF2_CAL_DEPTHS` floats, or NULL = all 1.0) multiplies draft row i's temperature. */
VegaStatus launch_df2_select_q4_walk(const float* hp, const float* unary, const int32_t* toptok,
                                     const uint8_t* pred_cb, const uint8_t* succ_cb, int rank, int rows,
                                     uint32_t anchor_tok, float temp, float top_p, uint32_t top_k,
                                     uint32_t pos0, uint64_t seed, uint32_t* out_tok, float* out_prob,
                                     uint32_t* out_q_tok, float* out_q_prob, bool legacy,
                                     hipStream_t stream, const float* depth_tscale = nullptr) noexcept;

/* --- gemm_rocblas.cu --- */
/* M16 coalesced prefill: one sweep packs the next solo micro-chunk of several prompts (`VegaStageStepParams::
 * class_tokens` / `row_segment_lens`). While a `PrefillRowScope` is alive on the calling host thread:
 *   - every rocBLAS GEMM over the whole sweep (`n_tok == total`) runs once per member segment with that member's
 *     solo shape, leading dimensions and solution (bitwise identical rows);
 *   - `prefill_decision_tokens(total)` returns the class size, so helpers outside `stage_forward.cu` (split-4
 *     HC down, the small-batch MoE choice) take the same branch as each member's solo sweep. */
struct PrefillRowSegments {
    const uint32_t* lens = nullptr; /* host array of segment row counts, or NULL (no GEMM splitting) */
    uint32_t count = 0u;
    int total = 0;
    int class_tokens = 0;           /* 0 = no coalesced sweep in progress */
};
const PrefillRowSegments& prefill_row_segments() noexcept;
int prefill_decision_tokens(int n_tok) noexcept;
class PrefillRowScope {
public:
    explicit PrefillRowScope(const VegaStageStepParams* params) noexcept;
    ~PrefillRowScope();
    PrefillRowScope(const PrefillRowScope&) = delete;
    PrefillRowScope& operator=(const PrefillRowScope&) = delete;

private:
    bool active_ = false;
};
VegaStatus launch_rocblas_f16_gemm(void* rocblas_handle_ptr, const uint16_t* w_f16,
                                   const uint16_t* x_f16, void* y_out, bool y_is_f16,
                                   int n_out, int n_in, int n_tok, int ldy,
                                   hipStream_t stream) noexcept;
VegaStatus launch_widen_rows_f16_inplace(float* y, int64_t rows, int64_t n_cols, int64_t ldy,
                                         hipStream_t stream) noexcept;
/* `batch` independent FP16 GEMMs with FP32 compute + FP32 output (`Y_b = X_b * W_b^T`, row-major, strided). */
VegaStatus launch_rocblas_f16_gemm_strided_batched_f32(void* rocblas_handle_ptr, const uint16_t* w_f16,
                                                       const uint16_t* x_f16, float* y_out,
                                                       int n_out, int k, int n_tok,
                                                       int lda, int64_t stride_w, int ldb, int64_t stride_x,
                                                       int ldy, int64_t stride_y, int batch,
                                                       hipStream_t stream) noexcept;

/* --- sample.cu --- */
VegaStatus launch_gpu_sample_batch(const VegaSampleDesc* desc, hipStream_t stream) noexcept;
VegaStatus launch_gpu_sample_batch_fast(const VegaSampleDesc* desc, void* scratch,
                                        size_t scratch_bytes, hipStream_t stream) noexcept;

} /* namespace vegart::kernels */
