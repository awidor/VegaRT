/*
 * VegaRT PP=2 Stage 0 & Stage 1 Forward Pass Orchestrators (gfx906 Native HIP).
 *
 * Implements the two primary `extern "C"` stage execution entry points declared in `vegart_ffi.h`:
 *   - `vegart_stage0_forward`: Embeddings + Layers 0..split (GDN/QSA + PLE + HC + MoE + taps {5,15})
 *   - `vegart_stage1_forward`: Layers split..N (GDN/QSA + PLE + HC + MoE + taps {25,35,45})
 *                               + Final RMSNorm + Packed `output_row_indices` Planar Q6_K LM Head.
 *
 * Multi-Sequence & Mixed-Batch Isolation Contract (AGENTS.md Path (e)):
 *   - Every sequence `s ∈ 0..num_seqs` uses its own `slot_id = slot_ids[s]` for GDN state, PLE
 *     conv history, QSA indexer tail/dead buffers, and tap ring, AND its own `page_table + pt_offsets[s]`.
 *   - All `total_tokens` across decode and prefill slices share ONE dense/HC/MoE weight sweep!
 *   - Zero host dereference of device metadata pointers during execution (`hipGraph` capture safe!).
 *   - Zero runtime malloc, zero C++ exceptions across FFI, strict ABI v2 validation.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>

namespace vegart::kernels {

namespace {

inline bool stage_profile_should_run(uint32_t stage, uint32_t batch_kind, int n_tok) noexcept {
    static const int mode = []() {
        const char* v = std::getenv("VEGART_STAGE_PROFILE");
        if (v != nullptr && v[0] == '1') return 2;
        const char* o = std::getenv("VEGART_STAGE_PROFILE_ONCE");
        if (o != nullptr && o[0] == '1') return 1;
        return 0;
    }();
    if (mode == 0) return false;
    if (mode == 2) return true;
    /* Once-per-bucket diagnostic profile: fires once for decode(n_tok==4), decode(n_tok==8),
     * decode(n_tok>=12), and prefill(n_tok>=512) per stage, then 0.00% overhead for all subsequent steps! */
    int bucket = -1;
    if (batch_kind == VEGA_BATCH_DECODE) {
        if (n_tok == 8) bucket = 0;
        else if (n_tok >= 12) bucket = 1;
        else if (n_tok == 4) bucket = 3;
    } else if (n_tok >= 512) {
        bucket = 2;
    }
    if (bucket < 0 || stage > 1u) return false;
    static std::atomic<uint32_t> seen_mask{0u};
    const uint32_t bit = 1u << (stage * 4u + static_cast<uint32_t>(bucket));
    return (seen_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u;
}

struct StagePhaseTimer {
    bool active = false;
    hipStream_t stream = nullptr;
    hipEvent_t ev_a = nullptr;
    hipEvent_t ev_b = nullptr;
    double ms_embed = 0.0;
    double ms_ple = 0.0;
    double ms_attn_hc = 0.0;
    double ms_attn_proj = 0.0;
    double ms_attn_core = 0.0;
    double ms_attn_out = 0.0;
    double ms_moe_hc = 0.0;
    double ms_router = 0.0;
    double ms_moe_routed = 0.0;
    double ms_moe_shared = 0.0;
    double ms_lm_head = 0.0;

    ~StagePhaseTimer() noexcept {
        if (ev_a != nullptr) { (void)hipEventDestroy(ev_a); ev_a = nullptr; }
        if (ev_b != nullptr) { (void)hipEventDestroy(ev_b); ev_b = nullptr; }
    }

    void init(hipStream_t s, uint32_t stage, uint32_t batch_kind, int n_tok) noexcept {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(s, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
            return;
        }
        if (!stage_profile_should_run(stage, batch_kind, n_tok)) return;
        stream = s;
        if (hipEventCreate(&ev_a) == hipSuccess && hipEventCreate(&ev_b) == hipSuccess) {
            active = true;
            (void)hipEventRecord(ev_a, stream);
        }
    }

    void mark(double& dst) noexcept {
        if (!active) return;
        (void)hipEventRecord(ev_b, stream);
        (void)hipEventSynchronize(ev_b);
        float elapsed = 0.0f;
        (void)hipEventElapsedTime(&elapsed, ev_a, ev_b);
        dst += static_cast<double>(elapsed);
        hipEvent_t tmp = ev_a;
        ev_a = ev_b;
        ev_b = tmp;
    }

    void dump_and_destroy(uint32_t stage, uint32_t batch_kind, int n_tok) noexcept {
        if (!active) return;
        const double tot = ms_embed + ms_ple + ms_attn_hc + ms_attn_proj + ms_attn_core + ms_attn_out
                         + ms_moe_hc + ms_router + ms_moe_routed + ms_moe_shared + ms_lm_head;
        std::fprintf(stderr,
            "[VEGART_STAGE_PROFILE] stage=%u kind=%u n_tok=%d | emb=%.2f ple=%.2f ahc=%.2f aproj=%.2f acore=%.2f aout=%.2f mhc=%.2f rtr=%.2f moe_r=%.2f moe_s=%.2f head=%.2f sum=%.2fms\n",
            stage, batch_kind, n_tok,
            ms_embed, ms_ple, ms_attn_hc, ms_attn_proj, ms_attn_core, ms_attn_out,
            ms_moe_hc, ms_router, ms_moe_routed, ms_moe_shared, ms_lm_head, tot);
        std::fflush(stderr);
        if (ev_a != nullptr) { (void)hipEventDestroy(ev_a); ev_a = nullptr; }
        if (ev_b != nullptr) { (void)hipEventDestroy(ev_b); ev_b = nullptr; }
        active = false;
    }
};

constexpr size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

/* M10 dense decode MMVQ: used for `n_tok <= 8` decode / verify batches (the speculative windows); longer mmvq
 * batches keep the legacy 16-column kernels. Every M10 launch is bitwise identical to the legacy launches. */
constexpr int kM10MaxTok = 8;

/* M13: decode / verify batches of up to 32 rows (BatchPiped groups are capped at 32 tokens) keep the routed-MoE
 * decode kernels (`moe_decode_mode12`, x_q8 fused out of the HC step) instead of switching to the prefill MoE above
 * 16 rows. The decode kernels compute every (row, token) independently of the group size, so a slot's routed-MoE
 * output is bitwise identical whether its batch has 4 or 32 rows (`bench_moe_decode`), and they take 0.72x the
 * prefill path's time at T = 8..32 on MI50 (48-layer weighted, T = 20: 32.1 vs 43.7 ms per step). */
constexpr int kMoeDecodeMaxTok = 32;

/* An `n_in = 2560` decode matrix: the planar `Q6_K` view when the layer has one, else the AoS weights. */
MmvqM10Mat m10_mat(const VegaPlanarQ6KView& planar, uint32_t quant, const void* w, int n_out, float* y) noexcept {
    return (planar.ql != nullptr) ? mmvq_m10_mat_planar(planar, y) : mmvq_m10_mat_aos(quant, w, n_out, y);
}

/* Max QSA indexer score scratch per token tile: 2^26 FP32 (256 MiB), e.g. 1,024 tokens x 65,536
 * pages (a 4,096-block L1 pool) or 2,048 tokens x 32,768 pages (2,048 blocks). */
constexpr size_t kQsaScoreTileElems = size_t(1) << 26;
static_assert(kIdxTopKCap == kIdxTopK + kTokensPerPage - 1,
              "qsa_topk_select_emit_kernel row stride must equal the qsa_cells row stride");

/* Token rows per QSA score tile for `max_pages` score columns: a multiple of 64 (the score
 * kernels' token grouping), at least 64. */
constexpr int qsa_score_tile_rows(int max_pages) noexcept {
    const size_t rows = kQsaScoreTileElems / static_cast<size_t>(max_pages > 0 ? max_pages : 1);
    const size_t rows64 = rows & ~size_t(63);
    return rows64 < 64 ? 64 : (rows64 > size_t(1) << 30 ? 1 << 30 : static_cast<int>(rows64));
}

struct ScratchArena {
    uint8_t* ptr;
    size_t used;
    size_t cap;

    template <typename T>
    T* alloc(size_t count) noexcept {
        const size_t bytes = align256(count * sizeof(T));
        if (used + bytes > cap) return nullptr;
        T* out = reinterpret_cast<T*>(ptr + used);
        used += bytes;
        return out;
    }
};

inline int64_t dense_quant_row_bytes(uint32_t quant_type, int n_in) noexcept {
    switch (quant_type) {
        case VEGA_QUANT_Q8_0:   return static_cast<int64_t>(n_in / 32) * static_cast<int64_t>(sizeof(block_q8_0));
        case VEGA_QUANT_Q4_0:   return static_cast<int64_t>(n_in / 32) * static_cast<int64_t>(sizeof(block_q4_0));
        case VEGA_QUANT_IQ4_NL: return static_cast<int64_t>(n_in / 32) * static_cast<int64_t>(sizeof(block_iq4_nl));
        case VEGA_QUANT_Q2_0:   return static_cast<int64_t>(n_in / 64) * static_cast<int64_t>(sizeof(block_q2_0));
        case VEGA_QUANT_Q4_K:   return static_cast<int64_t>(n_in / 256) * static_cast<int64_t>(sizeof(block_q4_K));
        case VEGA_QUANT_Q5_K:   return static_cast<int64_t>(n_in / 256) * static_cast<int64_t>(sizeof(block_q5_K));
        case VEGA_QUANT_Q6_K:   return static_cast<int64_t>(n_in / 256) * static_cast<int64_t>(sizeof(block_q6_K));
        case VEGA_QUANT_IQ4_XS: return static_cast<int64_t>(n_in / 256) * static_cast<int64_t>(sizeof(block_iq4_xs));
        case VEGA_QUANT_BF16:   return static_cast<int64_t>(n_in) * 2;
        default:                return 0;
    }
}

inline bool pf_f16_out_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("VEGART_PF_F16_OUT");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

/* Dequantize a quantized/BF16 weight matrix into temporary FP16 scratch and run FP32-accum
 * rocBLAS GEMM writing FP16 directly to `y_f16` (zero FP32 intermediate when caller consumes FP16). */
inline VegaStatus run_dense_rocblas_f16_to_f16(void* rocblas_handle, ScratchArena scratch_mark,
                                               uint32_t quant_type, const void* w_src,
                                               const uint16_t* x_f16, uint16_t* y_f16,
                                               int n_in, int n_out, int n_tok,
                                               hipStream_t stream) noexcept {
    const int64_t rb = dense_quant_row_bytes(quant_type, n_in);
    if (rb <= 0) return VEGA_ERR_UNSUPPORTED;
    auto* w_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_out) * n_in);
    if (w_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
    VegaStatus st = launch_dequant_to_f16(quant_type, w_src, rb, n_out, n_in, w_f16, stream);
    if (st != VEGA_OK) return st;
    return launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f16, true,
                                   n_out, n_in, n_tok, n_out, stream);
}

/* Dequantize a quantized/BF16 weight matrix into temporary FP16 scratch and run FP32-accum
 * rocBLAS GEMM (using fast HHSS `f16_out=1` + vectorized widen when `allow_f16_out` is enabled,
 * or exact FP32 output for small precision-sensitive router/indexer/gate projections). */
inline VegaStatus run_dense_rocblas_f16(void* rocblas_handle, ScratchArena scratch_mark,
                                        uint32_t quant_type, const void* w_src,
                                        const uint16_t* x_f16, float* y_f32,
                                        int n_in, int n_out, int n_tok,
                                        hipStream_t stream,
                                        bool allow_f16_out = true) noexcept {
    const int64_t rb = dense_quant_row_bytes(quant_type, n_in);
    if (rb <= 0) return VEGA_ERR_UNSUPPORTED;
    auto* w_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_out) * n_in);
    if (w_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
    VegaStatus st = launch_dequant_to_f16(quant_type, w_src, rb, n_out, n_in, w_f16, stream);
    if (st != VEGA_OK) return st;
    if (allow_f16_out && pf_f16_out_enabled()) {
        auto* y_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_tok) * n_out);
        if (y_f16 != nullptr) {
            st = launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f16, true,
                                         n_out, n_in, n_tok, n_out, stream);
            if (st != VEGA_OK) return st;
            return launch_f16_to_f32(y_f16, y_f32, static_cast<int64_t>(n_tok) * n_out, stream);
        }
    }
    return launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f32, false,
                                   n_out, n_in, n_tok, n_out, stream);
}

inline VegaStatus run_soa_q80_rocblas_f16_to_f16(void* rocblas_handle, ScratchArena scratch_mark,
                                                 const VegaSoaQ80View& view, const uint16_t* x_f16,
                                                 uint16_t* y_f16, int n_tok, hipStream_t stream) noexcept {
    const int n_in = static_cast<int>(view.n_in);
    const int n_out = static_cast<int>(view.n_out);
    auto* w_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_out) * n_in);
    if (w_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
    VegaStatus st = launch_dequant_soa_q8_0_to_f16(view.qs, view.d, n_out, n_in, w_f16, stream);
    if (st != VEGA_OK) return st;
    return launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f16, true,
                                   n_out, n_in, n_tok, n_out, stream);
}

inline VegaStatus run_soa_q80_rocblas_f16(void* rocblas_handle, ScratchArena scratch_mark,
                                          const VegaSoaQ80View& view, const uint16_t* x_f16,
                                          float* y_f32, int n_tok, hipStream_t stream,
                                          bool allow_f16_out = true) noexcept {
    const int n_in = static_cast<int>(view.n_in);
    const int n_out = static_cast<int>(view.n_out);
    auto* w_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_out) * n_in);
    if (w_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
    VegaStatus st = launch_dequant_soa_q8_0_to_f16(view.qs, view.d, n_out, n_in, w_f16, stream);
    if (st != VEGA_OK) return st;
    if (allow_f16_out && pf_f16_out_enabled()) {
        auto* y_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_tok) * n_out);
        if (y_f16 != nullptr) {
            st = launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f16, true,
                                         n_out, n_in, n_tok, n_out, stream);
            if (st != VEGA_OK) return st;
            return launch_f16_to_f32(y_f16, y_f32, static_cast<int64_t>(n_tok) * n_out, stream);
        }
    }
    return launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f32, false,
                                   n_out, n_in, n_tok, n_out, stream);
}

inline VegaStatus run_planar_q6k_rocblas_f16_to_f16(void* rocblas_handle, ScratchArena scratch_mark,
                                                    const VegaPlanarQ6KView& view, const uint16_t* x_f16,
                                                    uint16_t* y_f16, int n_tok, hipStream_t stream) noexcept {
    const int n_in = static_cast<int>(view.n_in);
    const int n_out = static_cast<int>(view.n_out);
    auto* w_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_out) * n_in);
    if (w_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
    VegaStatus st = launch_dequant_planar_q6k_to_f16(view, w_f16, stream);
    if (st != VEGA_OK) return st;
    return launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f16, true,
                                   n_out, n_in, n_tok, n_out, stream);
}

inline VegaStatus run_planar_q6k_rocblas_f16(void* rocblas_handle, ScratchArena scratch_mark,
                                             const VegaPlanarQ6KView& view, const uint16_t* x_f16,
                                             float* y_f32, int n_tok, hipStream_t stream,
                                             bool allow_f16_out = true) noexcept {
    const int n_in = static_cast<int>(view.n_in);
    const int n_out = static_cast<int>(view.n_out);
    auto* w_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_out) * n_in);
    if (w_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
    VegaStatus st = launch_dequant_planar_q6k_to_f16(view, w_f16, stream);
    if (st != VEGA_OK) return st;
    if (allow_f16_out && pf_f16_out_enabled()) {
        auto* y_f16 = scratch_mark.alloc<uint16_t>(static_cast<size_t>(n_tok) * n_out);
        if (y_f16 != nullptr) {
            st = launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f16, true,
                                         n_out, n_in, n_tok, n_out, stream);
            if (st != VEGA_OK) return st;
            return launch_f16_to_f32(y_f16, y_f32, static_cast<int64_t>(n_tok) * n_out, stream);
        }
    }
    return launch_rocblas_f16_gemm(rocblas_handle, w_f16, x_f16, y_f32, false,
                                   n_out, n_in, n_tok, n_out, stream);
}

/* M11: a dense prefill projection takes the wave64 `v_dot4` MMQ (`mmq_prefill.cu`, FP32 out, block-major Q8_1
 * activations quantized from the exact FP32 input) instead of dequant + rocBLAS when `VEGART_PREFILL_MMQ` is not
 * `0` and `bench_mmq_prefill` measured it faster for that (format, shape, n_tok) on MI50 (`mmq_prefill_wins`). */
inline MmqMat mmq_mat_of(const VegaPlanarQ6KView& planar, uint32_t quant, const void* w, int n_in,
                         int n_out) noexcept {
    return (planar.ql != nullptr) ? mmq_mat_planar_q6k(planar) : mmq_mat_aos(quant, w, n_in, n_out);
}

inline bool mmq_pick(bool rocblas_prefill, const MmqMat& m, int n_tok) noexcept {
    return rocblas_prefill && mmq_prefill_mode() != 0 && mmq_prefill_wins(m, n_tok);
}

/* M14: SoA `Q8_0` prefill projection (QSA / GDN out, shared-expert down) as MMQ from its FP16 input (quantized to
 * block-major Q8_1 after exact widening) into FP16 (`y_f16`) or FP32 `y`, when `mmq_prefill_wins`. */
inline bool soa_q80_mmq_pick(bool rocblas_prefill, const VegaSoaQ80View& view, int n_tok) noexcept {
    return view.qs != nullptr && mmq_pick(rocblas_prefill, mmq_mat_soa_q80(view), n_tok);
}

inline VegaStatus run_soa_q80_mmq_from_f16(ScratchArena scratch_mark, const VegaSoaQ80View& view,
                                           const uint16_t* x_f16, void* y, bool y_f16, int n_tok,
                                           hipStream_t stream) noexcept {
    const int n_in = static_cast<int>(view.n_in);
    MmqMat m = mmq_mat_soa_q80(view);
    m.y_f16 = y_f16 ? 1u : 0u;
    auto* buf = scratch_mark.alloc<uint8_t>(mmq_act_bytes(n_in, n_tok));
    if (buf == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
    const MmqAct act = mmq_act_carve(buf, n_in, n_tok);
    VegaStatus st = launch_quantize_q8_1_mmq_f16(x_f16, n_in, n_in, n_tok, act, stream);
    if (st != VEGA_OK) return st;
    return launch_mmq_prefill(m, act, static_cast<float*>(y), n_tok, stream);
}

inline VegaStatus mmq_quantize_into(ScratchArena& arena, const float* x, int n_in, int n_tok, MmqAct& out,
                                    hipStream_t stream) noexcept {
    auto* buf = arena.alloc<uint8_t>(mmq_act_bytes(n_in, n_tok));
    if (buf == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
    out = mmq_act_carve(buf, n_in, n_tok);
    return launch_quantize_q8_1_mmq(x, n_in, n_in, n_tok, out, stream);
}

/* Expand per-sequence `(seq_offsets, seq_pos)` into flat per-token logical positions and seq IDs. */
__global__ void __launch_bounds__(256)
build_token_meta_kernel(const uint32_t* __restrict__ seq_offsets,
                        const uint32_t* __restrict__ seq_pos,
                        uint32_t num_seqs,
                        uint32_t* __restrict__ out_positions,
                        uint32_t* __restrict__ out_seq_of_tok) {
    const uint32_t s = static_cast<uint32_t>(blockIdx.x);
    if (s >= num_seqs) return;
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];
    const uint32_t p0 = seq_pos[s];
    for (uint32_t i = static_cast<uint32_t>(threadIdx.x); lo + i < hi; i += 256u) {
        out_positions[lo + i] = p0 + i;
        out_seq_of_tok[lo + i] = s;
    }
}

/* Overlay Stage 0 vision embeddings for multimodal `<|image_pad|>` tokens (`tok_vision_row[t] >= 0`). */
__global__ void __launch_bounds__(256)
overlay_vision_embeddings_kernel(const float* __restrict__ vision_embd,
                                 const int32_t* __restrict__ tok_vision_row,
                                 float* __restrict__ hidden_f32,
                                 int n_tok, int n_embd) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tok) return;
    const int32_t row = tok_vision_row[tok];
    if (row < 0) return;
    const float* src = vision_embd + static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    float* dst = hidden_f32 + static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
    for (int d = static_cast<int>(threadIdx.x); d < n_embd; d += 256) {
        dst[d] = src[d];
    }
}

/*
 * Fused 0-LDS Wave64 QSA Q+Gate Split + Q/K/IdxQ Weighted RMSNorm + Partial NeoX / IMRoPE (`kQsaNRot = 64`):
 *   - Replaces 10 separate tiny launches (`split_qsa_q_gate` + 3x `rms_norm` + 3x `expand_head_positions`
 *     + 3x `rope_neox_apply`) with ONE 120-CTA wave64 kernel (`grid = (n_tok, 30)`, `block = 64`)!
 *   - 0 ULP bitwise exact to separate kernels (identical wave64 reduction order and NeoX rotation!).
 *   - When `tok_mrope_pos != nullptr`, applies Interleaved M-RoPE (`dimension_sections = [11, 11, 10, 0]`,
 *     axis = `pair % 3` -> 0:T, 1:H, 2:W). When `nullptr`, uses 1D `tok_positions` with 0 overhead.
 */
__global__ void __launch_bounds__(64)
qsa_prep_qki_norm_rope_kernel(const float* __restrict__ qg_f32,
                              const uint16_t* __restrict__ qg_f16,
                              float* __restrict__ q_out,
                              float* __restrict__ g_out,
                              float* __restrict__ k_io,
                              float* __restrict__ idx_q_io,
                              const float* __restrict__ w_q,
                              const float* __restrict__ w_k,
                              const float* __restrict__ w_iq,
                              const float* __restrict__ cos_tab,
                              const float* __restrict__ sin_tab,
                              const uint32_t* __restrict__ tok_positions,
                              const uint32_t* __restrict__ tok_mrope_pos,
                              float eps) {
    static_assert(kQsaHeadDim == 256 && kIdxDim == 128 && kQsaNRot == 64, "QSA fused prep geometry");
    const int tok = static_cast<int>(blockIdx.x);
    const int hh = static_cast<int>(blockIdx.y); /* 0..23=Q, 24..25=K, 26..29=IdxQ */
    const int lane = static_cast<int>(threadIdx.x); /* 0..63 */
    const int pair = lane & 31;
    const uint32_t rpos = (tok_mrope_pos != nullptr)
        ? tok_mrope_pos[static_cast<size_t>(tok) * 3u + static_cast<size_t>(pair % 3)]
        : tok_positions[tok];
    const size_t toff = static_cast<size_t>(rpos) * 32u;
    const float cs = (cos_tab != nullptr) ? cos_tab[toff + pair] : 1.0f;
    const float sn = (sin_tab != nullptr) ? sin_tab[toff + pair] : 0.0f;
    const bool do_rope = (cos_tab != nullptr && sin_tab != nullptr);

    if (hh < kQsaNHead) {
        const size_t h_idx = static_cast<size_t>(tok) * kQsaNHead + hh;
        const size_t src_base = h_idx * (2 * kQsaHeadDim);
        const size_t dst_base = h_idx * kQsaHeadDim;
        float v0, v1, v2, v3;
        if (qg_f16 != nullptr) {
            v0 = f32_from_f16(qg_f16[src_base + lane]);
            v1 = f32_from_f16(qg_f16[src_base + lane + 64]);
            v2 = f32_from_f16(qg_f16[src_base + lane + 128]);
            v3 = f32_from_f16(qg_f16[src_base + lane + 192]);
            g_out[dst_base + lane]       = f32_from_f16(qg_f16[src_base + kQsaHeadDim + lane]);
            g_out[dst_base + lane + 64]  = f32_from_f16(qg_f16[src_base + kQsaHeadDim + lane + 64]);
            g_out[dst_base + lane + 128] = f32_from_f16(qg_f16[src_base + kQsaHeadDim + lane + 128]);
            g_out[dst_base + lane + 192] = f32_from_f16(qg_f16[src_base + kQsaHeadDim + lane + 192]);
        } else {
            v0 = qg_f32[src_base + lane];
            v1 = qg_f32[src_base + lane + 64];
            v2 = qg_f32[src_base + lane + 128];
            v3 = qg_f32[src_base + lane + 192];
            g_out[dst_base + lane]       = qg_f32[src_base + kQsaHeadDim + lane];
            g_out[dst_base + lane + 64]  = qg_f32[src_base + kQsaHeadDim + lane + 64];
            g_out[dst_base + lane + 128] = qg_f32[src_base + kQsaHeadDim + lane + 128];
            g_out[dst_base + lane + 192] = qg_f32[src_base + kQsaHeadDim + lane + 192];
        }
        float acc = 0.0f;
        acc = vega_fadd_rn(acc, vega_fmul_rn(v0, v0));
        acc = vega_fadd_rn(acc, vega_fmul_rn(v1, v1));
        acc = vega_fadd_rn(acc, vega_fmul_rn(v2, v2));
        acc = vega_fadd_rn(acc, vega_fmul_rn(v3, v3));
        acc = wave64_sum(acc);
        float inv = 0.0f;
        if (lane == 0) inv = rsqrtf(acc / 256.0f + eps);
        inv = __shfl(inv, 0, 64);
        v0 = (w_q ? (v0 * w_q[lane])       : v0) * inv;
        v1 = (w_q ? (v1 * w_q[lane + 64])  : v1) * inv;
        v2 = (w_q ? (v2 * w_q[lane + 128]) : v2) * inv;
        v3 = (w_q ? (v3 * w_q[lane + 192]) : v3) * inv;
        if (do_rope) {
            const float mate = __shfl_xor(v0, 32, 64);
            v0 = (lane < 32) ? (v0 * cs - mate * sn) : (mate * sn + v0 * cs);
        }
        q_out[dst_base + lane]       = v0;
        q_out[dst_base + lane + 64]  = v1;
        q_out[dst_base + lane + 128] = v2;
        q_out[dst_base + lane + 192] = v3;
    } else if (hh < kQsaNHead + kQsaNHeadKv) {
        const int kh = hh - kQsaNHead;
        float* row = k_io + (static_cast<size_t>(tok) * kQsaNHeadKv + kh) * kQsaHeadDim;
        float v0 = row[lane];
        float v1 = row[lane + 64];
        float v2 = row[lane + 128];
        float v3 = row[lane + 192];
        float acc = 0.0f;
        acc = vega_fadd_rn(acc, vega_fmul_rn(v0, v0));
        acc = vega_fadd_rn(acc, vega_fmul_rn(v1, v1));
        acc = vega_fadd_rn(acc, vega_fmul_rn(v2, v2));
        acc = vega_fadd_rn(acc, vega_fmul_rn(v3, v3));
        acc = wave64_sum(acc);
        float inv = 0.0f;
        if (lane == 0) inv = rsqrtf(acc / 256.0f + eps);
        inv = __shfl(inv, 0, 64);
        v0 = (w_k ? (v0 * w_k[lane])       : v0) * inv;
        v1 = (w_k ? (v1 * w_k[lane + 64])  : v1) * inv;
        v2 = (w_k ? (v2 * w_k[lane + 128]) : v2) * inv;
        v3 = (w_k ? (v3 * w_k[lane + 192]) : v3) * inv;
        if (do_rope) {
            const float mate = __shfl_xor(v0, 32, 64);
            v0 = (lane < 32) ? (v0 * cs - mate * sn) : (mate * sn + v0 * cs);
        }
        row[lane]       = v0;
        row[lane + 64]  = v1;
        row[lane + 128] = v2;
        row[lane + 192] = v3;
    } else {
        const int ih = hh - (kQsaNHead + kQsaNHeadKv);
        float* row = idx_q_io + (static_cast<size_t>(tok) * kIdxQHeads + ih) * kIdxDim;
        float v0 = row[lane];
        float v1 = row[lane + 64];
        float acc = 0.0f;
        acc = vega_fadd_rn(acc, vega_fmul_rn(v0, v0));
        acc = vega_fadd_rn(acc, vega_fmul_rn(v1, v1));
        acc = wave64_sum(acc);
        float inv = 0.0f;
        if (lane == 0) inv = rsqrtf(acc / 128.0f + eps);
        inv = __shfl(inv, 0, 64);
        v0 = (w_iq ? (v0 * w_iq[lane])      : v0) * inv;
        v1 = (w_iq ? (v1 * w_iq[lane + 64]) : v1) * inv;
        if (do_rope) {
            const float mate = __shfl_xor(v0, 32, 64);
            v0 = (lane < 32) ? (v0 * cs - mate * sn) : (mate * sn + v0 * cs);
        }
        row[lane]      = v0;
        row[lane + 64] = v1;
    }
}

/* Multi-sequence device-resident fused FWHT256(V) + K8V4 paged KV append (0 ULP exact to separate
 * `fwht256_kernel` + `kv_append_k8v4_multiseq_kernel`, saves 6 launches + 6 barriers/stage + `qsa_v_rot` HBM!). */
__global__ void __launch_bounds__(512)
kv_append_k8v4_multiseq_kernel(uint8_t* __restrict__ kv_pool_base,
                               K8V4BlockLayoutDev layout,
                               uint32_t qsa_layer_idx,
                               const uint32_t* __restrict__ page_table,
                               const uint32_t* __restrict__ pt_offsets,
                               const uint32_t* __restrict__ tok_positions,
                               const uint32_t* __restrict__ seq_of_tok,
                               const float* __restrict__ k_f32,
                               const float* __restrict__ v_raw_f32,
                               int n_tokens) {
    static_assert(kKvElemsPerTok == 512 && kQsaHeadDim == 256, "Fused FWHT256 + KV append geometry");
    __shared__ float s_v[kKvElemsPerTok];
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t s = seq_of_tok[tok];
    const uint32_t pos = tok_positions[tok];
    const uint32_t hw_page = page_table[pt_offsets[s] + (pos >> 2)];
    const uint32_t slot_in_page = pos & 3u;

    /* Load raw V into LDS upfront and run exact 8-stage 256-pt butterfly FWHT per KV head. */
    s_v[tid] = v_raw_f32[static_cast<size_t>(tok) * kKvElemsPerTok + tid];
    __syncthreads();
    {
        const int vh = tid >> 8;     /* 0..1 */
        const int vi = tid & 255;    /* 0..255 */
        float* sv = s_v + vh * 256;
#pragma unroll
        for (int step = 1; step < 256; step <<= 1) {
            float a = 0.0f, b = 0.0f;
            int i0 = 0, i1 = 0;
            if (vi < 128) {
                const int blk = vi / step;
                const int idx_in = vi - blk * step;
                i0 = blk * (2 * step) + idx_in;
                i1 = i0 + step;
                a = sv[i0];
                b = sv[i1];
            }
            __syncthreads();
            if (vi < 128) {
                sv[i0] = vega_fadd_rn(a, b);
                sv[i1] = vega_fsub_rn(a, b);
            }
            __syncthreads();
        }
    }

    {
        const int grp = tid >> 6;
        const int lane = tid & 63;
        const float kv = k_f32[static_cast<size_t>(tok) * kKvElemsPerTok + tid];
        const float amax = wave64_max(fabsf(kv));
        const uint16_t d16 = f16_from_f32(amax / 127.0f);
        const float sf = f32_from_f16(d16);
        int q = 0;
        if (sf > 0.0f) {
            q = __float2int_rn(kv / sf);
            q = max(-127, min(127, q));
        }
        uint8_t* dst = kv_pool_base + layout.k_row_offset_page(hw_page, qsa_layer_idx, slot_in_page)
                     + static_cast<size_t>(grp) * kK8GroupBytes;
        if (lane == 0) {
            dst[0] = static_cast<uint8_t>(d16 & 0xFFu);
            dst[1] = static_cast<uint8_t>(d16 >> 8);
        }
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }

    {
        const int blk = tid >> 5;
        const int lane = tid & 31;
        const float vv = vega_fmul_rn(s_v[tid], 0.0625f);
        /* Exact GGML signed-max Q4_0 with deterministic tie-break (uses all 16 levels -8..+7). */
        float amax = fabsf(vv);
        float mval = vv;
        auto merge_max = [&](float oa, float ov) {
            if (oa > amax || (oa == amax && ov > mval)) {
                amax = oa;
                mval = ov;
            }
        };
        merge_max(vega_ds_swizzle_f32<0x401F>(amax), vega_ds_swizzle_f32<0x401F>(mval));
        merge_max(vega_ds_swizzle_f32<0x201F>(amax), vega_ds_swizzle_f32<0x201F>(mval));
        merge_max(vega_ds_swizzle_f32<0x101F>(amax), vega_ds_swizzle_f32<0x101F>(mval));
        merge_max(vega_ds_swizzle_f32<0x081F>(amax), vega_ds_swizzle_f32<0x081F>(mval));
        merge_max(vega_ds_swizzle_f32<0x041F>(amax), vega_ds_swizzle_f32<0x041F>(mval));
        const float d = mval / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const int qi = (d != 0.0f) ? max(0, min(15, __float2int_rz(vv * id + 8.5f))) : 8;
        const int partner_q = vega_ds_swizzle_i32<0x401F>(qi);
        uint8_t* dst = kv_pool_base + layout.v_row_offset_page(hw_page, qsa_layer_idx, slot_in_page)
                     + static_cast<size_t>(blk) * kV4GroupBytes;
        if (lane == 0) {
            const uint16_t d16 = f16_from_f32(d);
            dst[0] = static_cast<uint8_t>(d16 & 0xFFu);
            dst[1] = static_cast<uint8_t>(d16 >> 8);
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((qi & 0x0F) | ((partner_q & 0x0F) << 4));
        }
    }
}

/* Multi-sequence device-resident QSA indexer append (1 CTA per sequence `s`, isolated by `slot_ids[s]`). */
__global__ void __launch_bounds__(128)
qsa_indexer_append_multiseq_kernel(uint8_t* __restrict__ kv_pool_base,
                                   K8V4BlockLayoutDev layout,
                                   uint32_t qsa_layer_idx,
                                   uint32_t num_seqs,
                                   const uint32_t* __restrict__ seq_offsets,
                                   const uint32_t* __restrict__ tok_positions,
                                   const uint16_t* __restrict__ slot_ids,
                                   const uint32_t* __restrict__ page_table,
                                   const uint32_t* __restrict__ pt_offsets,
                                   const float* __restrict__ raw_idx_k,
                                   const float* __restrict__ gamma,
                                   float eps,
                                   float* __restrict__ all_slot_tails,
                                   float* __restrict__ all_slot_dead,
                                   const float* __restrict__ rope_cos,
                                   const float* __restrict__ rope_sin,
                                   const uint32_t* __restrict__ tok_idx_mrope_pos,
                                   uint32_t mrope_delta) {
    const uint32_t s = static_cast<uint32_t>(blockIdx.x);
    if (s >= num_seqs) return;

    __shared__ float s_vals[kIdxDim];
    __shared__ float s_wave[2];

    const int d = static_cast<int>(threadIdx.x);
    constexpr int kRotHalf = kQsaNRot / 2;
    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];
    const uint32_t* pt = page_table + pt_offsets[s];

    float* slot_tail = all_slot_tails
                     + (static_cast<size_t>(slot_id) * layout.qsa_layers + qsa_layer_idx) * (3 * kIdxDim);
    float* slot_dead = all_slot_dead
                     + (static_cast<size_t>(slot_id) * layout.qsa_layers + qsa_layer_idx) * kIdxDim;

    for (uint32_t tok = lo; tok < hi; ++tok) {
        const uint32_t pos = tok_positions[tok];
        const uint32_t sub = pos & 3u;
        const float incoming = f32_from_f16(f16_from_f32(raw_idx_k[static_cast<size_t>(tok) * kIdxDim + d]));
        if (sub < 3u) slot_tail[static_cast<size_t>(sub) * kIdxDim + d] = incoming;

        if (pos == 0u || sub == 3u) {
            float sum = (pos == 0u) ? incoming : slot_tail[d];
#pragma unroll
            for (int j = 1; j < 4; ++j) {
                const float term = (pos == 0u || j == 3) ? incoming : slot_tail[static_cast<size_t>(j) * kIdxDim + d];
                sum = vega_fadd_rn(sum, term);
            }
            const float mean = vega_fmul_rn(0.25f, sum);
            const float sq = wave64_sum(vega_fmul_rn(mean, mean));
            if ((d & 63) == 0) s_wave[d >> 6] = sq;
            __syncthreads();
            const float ss = vega_fadd_rn(s_wave[0], s_wave[1]);
            const float scale = rsqrtf(ss / static_cast<float>(kIdxDim) + eps);
            s_vals[d] = scale * mean * gamma[d];
            __syncthreads();

            float y = s_vals[d];
            if (d < kQsaNRot) {
                const uint32_t b = pos >> 2;
                const int pair = d % kRotHalf;
                const uint32_t raw_b = 4u * b;
                const uint32_t base_rpos = (pos == 0u || raw_b < mrope_delta) ? 0u : (raw_b - mrope_delta);
                const uint32_t rope_pos = (tok_idx_mrope_pos != nullptr)
                    ? tok_idx_mrope_pos[static_cast<size_t>(tok) * 3u + static_cast<size_t>(pair % 3)]
                    : base_rpos;
                const float c = rope_cos[static_cast<size_t>(rope_pos) * kRotHalf + pair];
                const float sn = rope_sin[static_cast<size_t>(rope_pos) * kRotHalf + pair];
                const float a = s_vals[pair];
                const float z = s_vals[pair + kRotHalf];
                y = (d < kRotHalf) ? (a * c - z * sn) : (a * sn + z * c);
            }
            const uint32_t hw_page = pt[pos >> 2];
            float* dst = reinterpret_cast<float*>(
                kv_pool_base + layout.idx_page_offset_page(hw_page, qsa_layer_idx));
            dst[d] = y;
            if (pos == 0u) slot_dead[d] = y;
        }
        __syncthreads();
    }
}

/* Parallel O(1) QSA indexer append across all page-completing tokens (bitwise exact to sequential!). */
__global__ void __launch_bounds__(128)
qsa_indexer_append_parallel_kernel(uint8_t* __restrict__ kv_pool_base,
                                   K8V4BlockLayoutDev layout,
                                   uint32_t qsa_layer_idx,
                                   const uint32_t* __restrict__ seq_offsets,
                                   const uint32_t* __restrict__ seq_of_tok,
                                   const uint32_t* __restrict__ tok_positions,
                                   const uint16_t* __restrict__ slot_ids,
                                   const uint32_t* __restrict__ page_table,
                                   const uint32_t* __restrict__ pt_offsets,
                                   const float* __restrict__ raw_idx_k,
                                   const float* __restrict__ gamma,
                                   float eps,
                                   const float* __restrict__ all_slot_tails,
                                   float* __restrict__ all_slot_dead,
                                   const float* __restrict__ rope_cos,
                                   const float* __restrict__ rope_sin,
                                   const uint32_t* __restrict__ tok_idx_mrope_pos) {
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pos = tok_positions[tok];
    const uint32_t sub = pos & 3u;
    if (pos != 0u && sub != 3u) return;

    __shared__ float s_vals[kIdxDim];
    __shared__ float s_wave[2];

    const int d = static_cast<int>(threadIdx.x);
    constexpr int kRotHalf = kQsaNRot / 2;
    const uint32_t s = seq_of_tok[tok];
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];
    const uint32_t rel = tok - lo;
    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    const uint32_t* pt = page_table + pt_offsets[s];
    const float* slot_tail = all_slot_tails
                           + (static_cast<size_t>(slot_id) * layout.qsa_layers + qsa_layer_idx) * (3 * kIdxDim);

    auto load_f16r = [&](uint32_t t_idx) -> float {
        return f32_from_f16(f16_from_f32(raw_idx_k[static_cast<size_t>(t_idx) * kIdxDim + d]));
    };

    const float t3 = load_f16r(tok);
    float t0, t1, t2;
    if (pos == 0u) {
        t0 = t1 = t2 = t3;
    } else {
        t2 = (rel >= 1u) ? load_f16r(tok - 1u) : slot_tail[2u * kIdxDim + d];
        t1 = (rel >= 2u) ? load_f16r(tok - 2u) : slot_tail[1u * kIdxDim + d];
        t0 = (rel >= 3u) ? load_f16r(tok - 3u) : slot_tail[d];
    }
    float sum = vega_fadd_rn(t0, t1);
    sum = vega_fadd_rn(sum, t2);
    sum = vega_fadd_rn(sum, t3);

    const float mean = vega_fmul_rn(0.25f, sum);
    const float sq = wave64_sum(vega_fmul_rn(mean, mean));
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float ss = vega_fadd_rn(s_wave[0], s_wave[1]);
    const float scale = rsqrtf(ss / static_cast<float>(kIdxDim) + eps);
    s_vals[d] = scale * mean * gamma[d];
    __syncthreads();

    float y = s_vals[d];
    if (d < kQsaNRot) {
        const uint32_t b = pos >> 2;
        const int pair = d % kRotHalf;
        const uint32_t rope_pos = (tok_idx_mrope_pos != nullptr)
            ? tok_idx_mrope_pos[static_cast<size_t>(tok) * 3u + static_cast<size_t>(pair % 3)]
            : ((pos == 0u) ? 0u : (4u * b));
        const float c = rope_cos[static_cast<size_t>(rope_pos) * kRotHalf + pair];
        const float sn = rope_sin[static_cast<size_t>(rope_pos) * kRotHalf + pair];
        const float a = s_vals[pair];
        const float z = s_vals[pair + kRotHalf];
        y = (d < kRotHalf) ? (a * c - z * sn) : (a * sn + z * c);
    }
    const uint32_t hw_page = pt[pos >> 2];
    float* dst = reinterpret_cast<float*>(
        kv_pool_base + layout.idx_page_offset_page(hw_page, qsa_layer_idx));
    /* Avoid concurrent write race on page 0 when both `pos==0` and `pos==3` are in `[lo..hi)`:
     * `pos==0` always records `slot_dead`, while `pos==3` writes the completed 4-token page 0! */
    if (pos != 0u || (tok + 3u >= hi)) {
        dst[d] = y;
    }
    if (pos == 0u) {
        float* slot_dead = all_slot_dead
                         + (static_cast<size_t>(slot_id) * layout.qsa_layers + qsa_layer_idx) * kIdxDim;
        slot_dead[d] = y;
    }
}

__global__ void __launch_bounds__(128)
qsa_indexer_tail_update_kernel(uint32_t qsa_layers,
                               uint32_t qsa_layer_idx,
                               uint32_t num_seqs,
                               const uint32_t* __restrict__ seq_offsets,
                               const uint32_t* __restrict__ tok_positions,
                               const uint16_t* __restrict__ slot_ids,
                               const float* __restrict__ raw_idx_k,
                               float* __restrict__ all_slot_tails) {
    const uint32_t s = static_cast<uint32_t>(blockIdx.x);
    if (s >= num_seqs) return;
    const int d = static_cast<int>(threadIdx.x);
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];
    if (lo >= hi) return;
    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    float* slot_tail = all_slot_tails
                     + (static_cast<size_t>(slot_id) * qsa_layers + qsa_layer_idx) * (3 * kIdxDim);
    const uint32_t t_start = (hi > lo + 4u) ? (hi - 4u) : lo;
    for (uint32_t tok = t_start; tok < hi; ++tok) {
        const uint32_t sub = tok_positions[tok] & 3u;
        if (sub < 3u) {
            slot_tail[static_cast<size_t>(sub) * kIdxDim + d] =
                f32_from_f16(f16_from_f32(raw_idx_k[static_cast<size_t>(tok) * kIdxDim + d]));
        }
    }
}

/* Multi-sequence high-occupancy templated online-softmax paged QSA attention (`kSubGqa ∈ {4, 12}`):
 *   - `kSubGqa = 4` (grid.x = 6, LDS 7.6 KiB, 5 W/SIMD): high parallelism for small `n_tok < 64`.
 *   - `kSubGqa = 12` (grid.x = 2, LDS 17.7 KiB, 3 CTAs/CU): reads & dequantizes K/V ONCE across all
 *     12 GQA query heads (3.0x less KV HBM2 bandwidth & dequant on prefill `n_tok >= 64`) while
 *     staying 0 ULP bitwise identical to `kSubGqa = 4` (identical kChunk=64, FMA order, and softmax)!
 *   - Exact IEEE FP32 Q*K scoring with bank-conflict-free striped `sq` (stride 1 across lane32 -> 0 conflicts!)
 *   - 128-bit `uint4` coalesced LDS-staged V (16 cells x 144 B = 2.25 KiB LDS, zero inner global loads)
 */
template <int kSubGqa>
__global__ void __launch_bounds__(256, (kSubGqa <= 4) ? 4 : 3)
qsa_attn_multiseq_kernel(const float* __restrict__ q,
                         const uint8_t* __restrict__ kv_pool_base,
                         K8V4BlockLayoutDev layout,
                         uint32_t qsa_layer_idx,
                         const uint32_t* __restrict__ page_table,
                         const uint32_t* __restrict__ pt_offsets,
                         const uint32_t* __restrict__ seq_of_tok,
                         const uint32_t* __restrict__ tok_positions,
                         const int32_t* __restrict__ cell_ids,
                         const int32_t* __restrict__ widths,
                         int cap,
                         float scale,
                         float* __restrict__ out_attn,
                         int sparse_only) {
    static_assert(kQsaGqa == 12 && (kQsaGqa % kSubGqa == 0) && (kSubGqa % 4 == 0),
                  "qsa_attn_multiseq_kernel requires kSubGqa dividing 12 and multiple of 4");
    constexpr int kGqaSplits = kQsaGqa / kSubGqa; /* 3 for kSubGqa=4, 1 for kSubGqa=12 */
    constexpr int kChunk = 64;
    constexpr int kVTile = 16;
    constexpr int kVHeadBytes = 144; /* 8 Q4_0 blocks x 18 B = 9 x 16 B (16-byte aligned!) */
    __shared__ __align__(16) float sq[kSubGqa][kQsaHeadDim];
    __shared__ float sp[kSubGqa][kChunk];
    __shared__ __align__(16) uint8_t sv[kVTile][kVHeadBytes];
    __shared__ float sm[kSubGqa];
    __shared__ float sl[kSubGqa];
    __shared__ float scorr[kSubGqa];
    __shared__ uint32_t shw_page[kChunk];
    __shared__ uint8_t sslot[kChunk];

    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = bx / kGqaSplits;
    const int h_sub = bx - kvh * kGqaSplits;
    const int h_base = kvh * kQsaGqa + h_sub * kSubGqa;
    const int qi = static_cast<int>(blockIdx.y);
    const int n_ids = widths[qi];
    if (sparse_only != 0 && tok_positions != nullptr) {
        const uint32_t qp = tok_positions[qi];
        if (qp < static_cast<uint32_t>(kIdxTopK) && n_ids == static_cast<int>(qp + 1u)) return;
    }
    const int t = static_cast<int>(threadIdx.x);
    const int lane32 = t & 31;
    const int warp32 = t >> 5;
    const uint32_t s = seq_of_tok[qi];
    const uint32_t* pt = page_table + pt_offsets[s];

    const float* q_row = q + (static_cast<size_t>(qi) * kQsaNHead + h_base) * kQsaHeadDim;
#pragma unroll 4
    for (int h = 0; h < kSubGqa; ++h) {
        sq[h][t] = q_row[h * kQsaHeadDim + t];
    }
    if (t < kSubGqa) {
        sm[t] = -FLT_MAX;
        sl[t] = 0.0f;
    }
    float acc[kSubGqa];
#pragma unroll
    for (int h = 0; h < kSubGqa; ++h) acc[h] = 0.0f;
    __syncthreads();

    const int v_blk_local = t >> 5; /* 0..7 */
    const int v_off = t & 31;

    for (int c0 = 0; c0 < n_ids; c0 += kChunk) {
        const int n_here = min(kChunk, n_ids - c0);
        if (t < kChunk) {
            if (t < n_here) {
                const int cell = cell_ids[static_cast<size_t>(qi) * cap + c0 + t];
                shw_page[t] = pt[cell >> 2];
                sslot[t] = static_cast<uint8_t>(cell & 3);
            } else {
                shw_page[t] = 0xFFFFFFFFu;
                sslot[t] = 0;
            }
        }
        __syncthreads();

        /* Exact FP32 coalesced bank-conflict-free K scoring (lane32 contiguous -> 0 LDS bank conflicts!) */
        for (int c = warp32; c < n_here; c += 8) {
            const uint8_t* krow = kv_pool_base
                                + layout.k_row_offset_page(shw_page[c], qsa_layer_idx, sslot[c])
                                + static_cast<size_t>(kvh * 4) * kK8GroupBytes;
            if constexpr (kSubGqa <= 4) {
                float dot[kSubGqa];
#pragma unroll
                for (int h = 0; h < kSubGqa; ++h) dot[h] = 0.0f;
#pragma nounroll
                for (int grp = 0; grp < 4; ++grp) {
                    const uint8_t* kb = krow + static_cast<size_t>(grp) * kK8GroupBytes;
                    const float ksc = f32_from_f16(static_cast<uint16_t>(kb[0] | (static_cast<uint16_t>(kb[1]) << 8)));
                    const int8_t* kqs = reinterpret_cast<const int8_t*>(kb + 2);
                    const float kv0 = static_cast<float>(kqs[lane32]) * ksc;
                    const float kv1 = static_cast<float>(kqs[32 + lane32]) * ksc;
                    const int q_off = grp * 64 + lane32;
#pragma unroll
                    for (int h = 0; h < kSubGqa; ++h) {
                        dot[h] = fmaf(sq[h][q_off],      kv0, dot[h]);
                        dot[h] = fmaf(sq[h][q_off + 32], kv1, dot[h]);
                    }
                }
#pragma unroll
                for (int h = 0; h < kSubGqa; ++h) {
                    const float dsum = subwave32_sum(dot[h]);
                    if (lane32 == 0) sp[h][c] = dsum * scale;
                }
            } else {
                float kv0[4], kv1[4];
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    const uint8_t* kb = krow + static_cast<size_t>(grp) * kK8GroupBytes;
                    const float ksc = f32_from_f16(static_cast<uint16_t>(kb[0] | (static_cast<uint16_t>(kb[1]) << 8)));
                    const int8_t* kqs = reinterpret_cast<const int8_t*>(kb + 2);
                    kv0[grp] = static_cast<float>(kqs[lane32]) * ksc;
                    kv1[grp] = static_cast<float>(kqs[32 + lane32]) * ksc;
                }

#pragma unroll 4
                for (int h = 0; h < kSubGqa; ++h) {
                    float dot = 0.0f;
                    const float* qh = sq[h];
                    dot = fmaf(qh[0 * 64 + lane32],      kv0[0], dot);
                    dot = fmaf(qh[0 * 64 + 32 + lane32], kv1[0], dot);
                    dot = fmaf(qh[1 * 64 + lane32],      kv0[1], dot);
                    dot = fmaf(qh[1 * 64 + 32 + lane32], kv1[1], dot);
                    dot = fmaf(qh[2 * 64 + lane32],      kv0[2], dot);
                    dot = fmaf(qh[2 * 64 + 32 + lane32], kv1[2], dot);
                    dot = fmaf(qh[3 * 64 + lane32],      kv0[3], dot);
                    dot = fmaf(qh[3 * 64 + 32 + lane32], kv1[3], dot);
                    dot = subwave32_sum(dot);
                    if (lane32 == 0) sp[h][c] = dot * scale;
                }
            }
        }
        __syncthreads();

        /* 4 wave64s cover kSubGqa heads in groups of 4 (1 iter for 4h, 3 iters for 12h). */
#pragma unroll
        for (int hg = 0; hg < kSubGqa / 4; ++hg) {
            const int h = hg * 4 + static_cast<int>(t >> 6);
            const int l64 = t & 63;
            const float sc = (l64 < n_here) ? sp[h][l64] : -FLT_MAX;
            const float chunk_m = wave64_max(sc);
            const float old_m = sm[h];
            const float new_m = fmaxf(old_m, chunk_m);
            const float corr = (old_m > -1e30f) ? expf(old_m - new_m) : 0.0f;
            const float w = (l64 < n_here) ? expf(sc - new_m) : 0.0f;
            const float chunk_l = wave64_sum(w);
            if (l64 < n_here) sp[h][l64] = w;
            if (l64 == 0) {
                sm[h] = new_m;
                sl[h] = fmaf(sl[h], corr, chunk_l);
                scorr[h] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < kSubGqa; ++h) acc[h] *= scorr[h];

        /* 128-bit coalesced LDS-staged V accumulation (16 cells/tile, 0 inner global loads!) */
        for (int c0_v = 0; c0_v < n_here; c0_v += kVTile) {
            const int nv = min(kVTile, n_here - c0_v);
            if (t < nv * 9) {
                const int cv = t / 9;
                const int q4 = t - cv * 9;
                const uint8_t* vrow = kv_pool_base
                                    + layout.v_row_offset_page(shw_page[c0_v + cv], qsa_layer_idx, sslot[c0_v + cv])
                                    + static_cast<size_t>(kvh) * kVHeadBytes;
                *reinterpret_cast<uint4*>(&sv[cv][q4 * 16]) = reinterpret_cast<const uint4*>(vrow)[q4];
            }
            __syncthreads();
            for (int cv = 0; cv < nv; ++cv) {
                const uint8_t* vbase = &sv[cv][v_blk_local * kV4GroupBytes];
                const float vsc = f32_from_f16(static_cast<uint16_t>(vbase[0] | (static_cast<uint16_t>(vbase[1]) << 8)));
                const uint8_t vb = vbase[2 + (v_off & 15)];
                const int nib = (v_off < 16) ? (vb & 0x0F) : (vb >> 4);
                const float v = static_cast<float>(nib - 8) * vsc;
#pragma unroll
                for (int h = 0; h < kSubGqa; ++h) acc[h] = fmaf(sp[h][c0_v + cv], v, acc[h]);
            }
            __syncthreads();
        }
    }

    float* out_row = out_attn + (static_cast<size_t>(qi) * kQsaNHead + h_base) * kQsaHeadDim;
#pragma unroll
    for (int h = 0; h < kSubGqa; ++h) {
        const float inv_l = (sl[h] > 0.0f) ? (1.0f / sl[h]) : 0.0f;
        out_row[h * kQsaHeadDim + t] = acc[h] * inv_l;
    }
}

/*
 * Zero-Shuffle 2D-Tiled QSA Prefill Attention<12> v3 (`grid = dim3(2, n_tok)`, `block = 256`,
 * `20,432 B` LDS -> 3 CTAs/CU = 3 W/SIMD, 80-81 VGPRs, 0 B spill, 1.80x faster on MI50!):
 *   - 4 waves own 3 Q heads each x all 64 KVs (`lane = 0..63`); stages 1 K8 group (`64 int8 + f16 scale`)
 *     into padded bank-free `stage.k.kq[16][65]` via 128-bit coalesced aligned load + `alignbyte`,
 *     reading `sq` via 1-cycle hardware-broadcast `ds_read_b128` -> ZERO K shuffles, ZERO barrier before softmax!
 *   - Runs online softmax in registers and pre-packs `sp.f16x2[12][32]` via 1-cycle XOR-1 swizzle.
 *   - V accumulation stages `kVTile = 32` rows and uses 4-pair `ds_read_b128` + `v_dot2_f32_f16`
 *     (`USE_DOT2_V=true`, `rel_l2 = 5.4e-5`) or 4-elem FP32 `fmaf` (`USE_DOT2_V=false`, `rel_l2 = 1.6e-7`).
 *   - Epilogue (`FUSE_POST=true`) fuses exact 8-stage FWHT256 + FP64 Sigmoid Gate + Clamped FP16
 *     in-place using `sq` LDS -> eliminates `qsa_attn` HBM2 write/read and 3 kernel launches per layer!
 */
template <bool USE_DOT2_V, bool FUSE_POST, bool Q_SGPR = false>
__global__ void __launch_bounds__(256, Q_SGPR ? 4 : 3)
qsa_attn_prefill12_v3_kernel(const float* __restrict__ q,
                             const float* __restrict__ gate_logits,
                             const uint8_t* __restrict__ kv_pool_base,
                             K8V4BlockLayoutDev layout,
                             uint32_t qsa_layer_idx,
                             const uint32_t* __restrict__ page_table,
                             const uint32_t* __restrict__ pt_offsets,
                             const uint32_t* __restrict__ seq_of_tok,
                             const int32_t* __restrict__ cell_ids,
                             const int32_t* __restrict__ widths,
                             int cap,
                             float scale,
                             float* __restrict__ out_f32,
                             uint16_t* __restrict__ out_f16) {
    constexpr int kSubGqa = 12;
    constexpr int kChunk = 64;
    constexpr int kVTile = 32;
    constexpr int kVHeadBytes = 144;
    /* `Q_SGPR` reads Q from global memory, so `sq` only backs the fused epilogue's 256-float FWHT row. */
    __shared__ __align__(16) float sq[Q_SGPR ? 1 : kSubGqa][kQsaHeadDim]; /* 12,288 B (1,024 B with `Q_SGPR`) */
    union SpStage {
        float f32[kSubGqa][kChunk];          /* 3,072 B */
        f16x2_t f16x2[kSubGqa][kChunk / 2];  /* 1,536 B */
    };
    __shared__ __align__(16) SpStage sp;
    union KvStage {
        struct {
            uint32_t kq[16][65]; /* 4,160 B (+1 bank-free pad) */
            float ksc[64];       /* 256 B */
        } k;
        __align__(16) uint8_t sv[kVTile][kVHeadBytes]; /* 4,608 B -> total LDS ~ 20.5 KiB = 3 CTAs/CU */
    };
    __shared__ KvStage stage;
    __shared__ float sm[kSubGqa];
    __shared__ float sl[kSubGqa];
    __shared__ float scorr[kSubGqa];
    __shared__ uint32_t shw_page[kChunk];
    __shared__ uint8_t sslot[kChunk];

    const int kvh = static_cast<int>(blockIdx.x);
    const int h_base = kvh * kQsaGqa;
    const int qi = static_cast<int>(blockIdx.y);
    const int n_ids = widths[qi];
    const int t = static_cast<int>(threadIdx.x);
    const int wave = t >> 6;
    const int lane = t & 63;
    const uint32_t s = seq_of_tok[qi];
    const uint32_t* pt = page_table + pt_offsets[s];

    const float* q_row = q + (static_cast<size_t>(qi) * kQsaNHead + h_base) * kQsaHeadDim;
    if constexpr (!Q_SGPR) {
#pragma unroll 4
        for (int h = 0; h < kSubGqa; ++h) {
            sq[h][t] = q_row[h * kQsaHeadDim + t];
        }
    }
    if (t < kSubGqa) {
        sm[t] = -FLT_MAX;
        sl[t] = 0.0f;
    }
    float acc[kSubGqa];
#pragma unroll
    for (int h = 0; h < kSubGqa; ++h) acc[h] = 0.0f;
    __syncthreads();

    const int kl_cv = t >> 2;  /* 0..63 */
    const int kl_q4 = t & 3;   /* 0..3 */
    const int h0 = wave * 3;
    const int v_blk_local = t >> 5;
    const int v_off = t & 31;

    for (int c0 = 0; c0 < n_ids; c0 += kChunk) {
        const int n_here = min(kChunk, n_ids - c0);
        if (t < kChunk) {
            if (t < n_here) {
                const int cell = cell_ids[static_cast<size_t>(qi) * cap + c0 + t];
                shw_page[t] = pt[cell >> 2];
                sslot[t] = static_cast<uint8_t>(cell & 3);
            } else {
                shw_page[t] = 0xFFFFFFFFu;
                sslot[t] = 0;
            }
        }
        __syncthreads();

        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f;
        const uint8_t* kl_krow = (kl_cv < n_here)
            ? (kv_pool_base + layout.k_row_offset_page(shw_page[kl_cv], qsa_layer_idx, sslot[kl_cv])
               + static_cast<size_t>(kvh * 4) * kK8GroupBytes)
            : nullptr;

        /* One 64-int8 K group of this thread's cell quarter: f16 scale + 4 words (`kb + 2` is 2-byte aligned:
         * aligned uint4 + (when mis == 2) in-bounds uint16 tail + alignbyte). `Q_SGPR` issues group `g + 1`'s
         * loads before group `g`'s dot products (register double buffer; same values, same order). */
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        uint16_t kscb = 0u;
        auto k_load = [&](int grp) {
            const uint8_t* kb = kl_krow + static_cast<size_t>(grp) * kK8GroupBytes;
            kscb = *reinterpret_cast<const uint16_t*>(kb);
            const uintptr_t p_addr = reinterpret_cast<uintptr_t>(kb + 2 + kl_q4 * 16);
            const uint32_t mis = static_cast<uint32_t>(p_addr & 3u);
            const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p_addr - mis);
            const uint4 v = *reinterpret_cast<const uint4*>(p4);
            if (mis == 0u) {
                w0 = v.x; w1 = v.y; w2 = v.z; w3 = v.w;
            } else {
                const uint32_t tail = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p4 + 4));
                w0 = __builtin_amdgcn_alignbyte(v.y, v.x, 2u);
                w1 = __builtin_amdgcn_alignbyte(v.z, v.y, 2u);
                w2 = __builtin_amdgcn_alignbyte(v.w, v.z, 2u);
                w3 = __builtin_amdgcn_alignbyte(tail, v.w, 2u);
            }
        };
        if (Q_SGPR && kl_krow != nullptr) k_load(0);

#pragma nounroll
        for (int grp = 0; grp < 4; ++grp) {
            if (kl_krow != nullptr) {
                if (!Q_SGPR) k_load(grp);
                if (kl_q4 == 0) {
                    stage.k.ksc[kl_cv] = f32_from_f16(kscb);
                }
                stage.k.kq[kl_q4 * 4 + 0][kl_cv] = w0;
                stage.k.kq[kl_q4 * 4 + 1][kl_cv] = w1;
                stage.k.kq[kl_q4 * 4 + 2][kl_cv] = w2;
                stage.k.kq[kl_q4 * 4 + 3][kl_cv] = w3;
            }
            __syncthreads();
            if (Q_SGPR && kl_krow != nullptr && grp < 3) k_load(grp + 1);

            if (lane < n_here) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                /* M14 `Q_SGPR`: the wave's 3 Q rows come straight from global memory through wave-uniform scalar
                 * loads (SGPR FMA operands) instead of 48 64-lane broadcast `ds_read_b128` per group; same FMA order. */
                const int h0u = Q_SGPR ? __builtin_amdgcn_readfirstlane(h0) : h0;
                const float4* q0_4 = Q_SGPR ? reinterpret_cast<const float4*>(q_row + (h0u + 0) * kQsaHeadDim + grp * 64)
                                            : reinterpret_cast<const float4*>(&sq[h0 + 0][grp * 64]);
                const float4* q1_4 = Q_SGPR ? reinterpret_cast<const float4*>(q_row + (h0u + 1) * kQsaHeadDim + grp * 64)
                                            : reinterpret_cast<const float4*>(&sq[h0 + 1][grp * 64]);
                const float4* q2_4 = Q_SGPR ? reinterpret_cast<const float4*>(q_row + (h0u + 2) * kQsaHeadDim + grp * 64)
                                            : reinterpret_cast<const float4*>(&sq[h0 + 2][grp * 64]);
                constexpr int kK4Unroll = Q_SGPR ? 2 : 4;
#pragma unroll kK4Unroll
                for (int k4 = 0; k4 < 16; ++k4) {
                    const uint32_t kw = stage.k.kq[k4][lane];
                    const float kf0 = static_cast<float>(static_cast<int8_t>(kw & 0xFFu));
                    const float kf1 = static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFu));
                    const float kf2 = static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFu));
                    const float kf3 = static_cast<float>(static_cast<int8_t>(kw >> 24));
                    const float4 qv0 = q0_4[k4];
                    const float4 qv1 = q1_4[k4];
                    const float4 qv2 = q2_4[k4];
                    d0 = fmaf(qv0.x, kf0, d0); d0 = fmaf(qv0.y, kf1, d0); d0 = fmaf(qv0.z, kf2, d0); d0 = fmaf(qv0.w, kf3, d0);
                    d1 = fmaf(qv1.x, kf0, d1); d1 = fmaf(qv1.y, kf1, d1); d1 = fmaf(qv1.z, kf2, d1); d1 = fmaf(qv1.w, kf3, d1);
                    d2 = fmaf(qv2.x, kf0, d2); d2 = fmaf(qv2.y, kf1, d2); d2 = fmaf(qv2.z, kf2, d2); d2 = fmaf(qv2.w, kf3, d2);
                }
                const float ksc = stage.k.ksc[lane];
                sc0 = fmaf(d0, ksc, sc0);
                sc1 = fmaf(d1, ksc, sc1);
                sc2 = fmaf(d2, ksc, sc2);
            }
            __syncthreads();
        }

        auto do_softmax = [&](int h, float sc_raw) {
            const float sc = (lane < n_here) ? (sc_raw * scale) : -FLT_MAX;
            const float chunk_m = wave64_max(sc);
            const float old_m = sm[h];
            const float new_m = fmaxf(old_m, chunk_m);
            const float corr = (old_m > -1e30f) ? expf(old_m - new_m) : 0.0f;
            const float w = (lane < n_here) ? expf(sc - new_m) : 0.0f;
            const float chunk_l = wave64_sum(w);
            if constexpr (USE_DOT2_V) {
                const float w_odd = vega_ds_swizzle_f32<0x041F>(w);
                if ((lane & 1) == 0) {
                    sp.f16x2[h][lane >> 1] = vega_pack_f16x2(w, w_odd);
                }
            } else {
                sp.f32[h][lane] = w;
            }
            if (lane == 0) {
                sm[h] = new_m;
                sl[h] = fmaf(sl[h], corr, chunk_l);
                scorr[h] = corr;
            }
        };
        do_softmax(h0 + 0, sc0);
        do_softmax(h0 + 1, sc1);
        do_softmax(h0 + 2, sc2);
        __syncthreads();

#pragma unroll
        for (int h = 0; h < kSubGqa; ++h) acc[h] *= scorr[h];

        for (int c0_v = 0; c0_v < n_here; c0_v += kVTile) {
            const int nv = min(kVTile, n_here - c0_v);
            const int total_q4 = nv * 9;
            for (int idx = t; idx < total_q4; idx += 256) {
                const int cv = idx / 9;
                const int q4 = idx - cv * 9;
                const uint8_t* vrow = kv_pool_base
                                    + layout.v_row_offset_page(shw_page[c0_v + cv], qsa_layer_idx, sslot[c0_v + cv])
                                    + static_cast<size_t>(kvh) * kVHeadBytes;
                *reinterpret_cast<uint4*>(&stage.sv[cv][q4 * 16]) = reinterpret_cast<const uint4*>(vrow)[q4];
            }
            __syncthreads();

            if constexpr (USE_DOT2_V) {
                const int p0 = c0_v >> 1;
                const int nv8 = nv & ~7;
#pragma nounroll
                for (int cv = 0; cv < nv8; cv += 8) {
                    f16x2_t v2[4];
#pragma unroll
                    for (int pr = 0; pr < 4; ++pr) {
                        const uint8_t* vb0 = &stage.sv[cv + pr * 2][v_blk_local * kV4GroupBytes];
                        const uint8_t* vb1 = &stage.sv[cv + pr * 2 + 1][v_blk_local * kV4GroupBytes];
                        const float vsc0 = f32_from_f16(*reinterpret_cast<const uint16_t*>(vb0));
                        const float vsc1 = f32_from_f16(*reinterpret_cast<const uint16_t*>(vb1));
                        const uint8_t b0 = vb0[2 + (v_off & 15)];
                        const uint8_t b1 = vb1[2 + (v_off & 15)];
                        const int n0 = (v_off < 16) ? (b0 & 0x0F) : (b0 >> 4);
                        const int n1 = (v_off < 16) ? (b1 & 0x0F) : (b1 >> 4);
                        v2[pr] = vega_pack_f16x2(static_cast<float>(n0 - 8) * vsc0,
                                                 static_cast<float>(n1 - 8) * vsc1);
                    }
                    const int p_off = p0 + (cv >> 1);
#pragma unroll
                    for (int h = 0; h < kSubGqa; ++h) {
                        const uint4 pw = *reinterpret_cast<const uint4*>(&sp.f16x2[h][p_off]);
                        acc[h] = vega_fdot2(__builtin_bit_cast(f16x2_t, pw.x), v2[0], acc[h]);
                        acc[h] = vega_fdot2(__builtin_bit_cast(f16x2_t, pw.y), v2[1], acc[h]);
                        acc[h] = vega_fdot2(__builtin_bit_cast(f16x2_t, pw.z), v2[2], acc[h]);
                        acc[h] = vega_fdot2(__builtin_bit_cast(f16x2_t, pw.w), v2[3], acc[h]);
                    }
                }
                for (int cv = nv8; cv < nv; cv += 2) {
                    const uint8_t* vb0 = &stage.sv[cv][v_blk_local * kV4GroupBytes];
                    const float vsc0 = f32_from_f16(*reinterpret_cast<const uint16_t*>(vb0));
                    const uint8_t b0 = vb0[2 + (v_off & 15)];
                    const int n0 = (v_off < 16) ? (b0 & 0x0F) : (b0 >> 4);
                    const float v0 = static_cast<float>(n0 - 8) * vsc0;
                    float v1 = 0.0f;
                    if (cv + 1 < nv) {
                        const uint8_t* vb1 = &stage.sv[cv + 1][v_blk_local * kV4GroupBytes];
                        const float vsc1 = f32_from_f16(*reinterpret_cast<const uint16_t*>(vb1));
                        const uint8_t b1 = vb1[2 + (v_off & 15)];
                        const int n1 = (v_off < 16) ? (b1 & 0x0F) : (b1 >> 4);
                        v1 = static_cast<float>(n1 - 8) * vsc1;
                    }
                    const f16x2_t v2 = vega_pack_f16x2(v0, v1);
                    const int pr = p0 + (cv >> 1);
#pragma unroll
                    for (int h = 0; h < kSubGqa; ++h) {
                        acc[h] = vega_fdot2(sp.f16x2[h][pr], v2, acc[h]);
                    }
                }
            } else {
                const int nv4 = nv & ~3;
#pragma nounroll
                for (int cv = 0; cv < nv4; cv += 4) {
                    float vf[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint8_t* vb = &stage.sv[cv + q][v_blk_local * kV4GroupBytes];
                        const float vsc = f32_from_f16(*reinterpret_cast<const uint16_t*>(vb));
                        const uint8_t b = vb[2 + (v_off & 15)];
                        const int nib = (v_off < 16) ? (b & 0x0F) : (b >> 4);
                        vf[q] = static_cast<float>(nib - 8) * vsc;
                    }
#pragma unroll
                    for (int h = 0; h < kSubGqa; ++h) {
                        const float4 pw = *reinterpret_cast<const float4*>(&sp.f32[h][c0_v + cv]);
                        acc[h] = fmaf(pw.x, vf[0], acc[h]);
                        acc[h] = fmaf(pw.y, vf[1], acc[h]);
                        acc[h] = fmaf(pw.z, vf[2], acc[h]);
                        acc[h] = fmaf(pw.w, vf[3], acc[h]);
                    }
                }
                for (int cv = nv4; cv < nv; ++cv) {
                    const uint8_t* vb = &stage.sv[cv][v_blk_local * kV4GroupBytes];
                    const float vsc = f32_from_f16(*reinterpret_cast<const uint16_t*>(vb));
                    const uint8_t b = vb[2 + (v_off & 15)];
                    const int nib = (v_off < 16) ? (b & 0x0F) : (b >> 4);
                    const float v = static_cast<float>(nib - 8) * vsc;
#pragma unroll
                    for (int h = 0; h < kSubGqa; ++h) {
                        acc[h] = fmaf(sp.f32[h][c0_v + cv], v, acc[h]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (FUSE_POST) {
        float* fw = &sq[0][0];
        const size_t base_h = (static_cast<size_t>(qi) * kQsaNHead + h_base) * kQsaHeadDim;
        for (int h = 0; h < kSubGqa; ++h) {
            const float inv_l = (sl[h] > 0.0f) ? (1.0f / sl[h]) : 0.0f;
            fw[t] = acc[h] * inv_l;
            __syncthreads();
            if (t < 128) {
#pragma unroll
                for (int step = 1; step < 256; step <<= 1) {
                    const int blk = t / step;
                    const int idx = t % step;
                    const int i0 = blk * (2 * step) + idx;
                    const int i1 = i0 + step;
                    const float a = fw[i0];
                    const float b = fw[i1];
                    __syncthreads();
                    fw[i0] = vega_fadd_rn(a, b);
                    fw[i1] = vega_fsub_rn(a, b);
                    __syncthreads();
                }
            } else {
#pragma unroll
                for (int step = 1; step < 256; step <<= 1) {
                    __syncthreads();
                    __syncthreads();
                }
            }
            const float y = vega_fmul_rn(fw[t], 0.0625f);
            const double gd = static_cast<double>(gate_logits[base_h + h * kQsaHeadDim + t]);
            const float sig = static_cast<float>(1.0 / (1.0 + exp(-gd)));
            const float v = vega_fmul_rn(y, sig);
            const float vc = isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f);
            out_f16[base_h + h * kQsaHeadDim + t] = f16_from_f32(vc);
            __syncthreads();
        }
    } else {
        float* out_row = out_f32 + (static_cast<size_t>(qi) * kQsaNHead + h_base) * kQsaHeadDim;
#pragma unroll
        for (int h = 0; h < kSubGqa; ++h) {
            const float inv_l = (sl[h] > 0.0f) ? (1.0f / sl[h]) : 0.0f;
            out_row[h * kQsaHeadDim + t] = acc[h] * inv_l;
        }
    }
}

/*
 * HIP-graph-safe Split-K Paged QSA Decode Attention (`kSubGqa = 4`, `grid = dim3(6, n_tok, n_splits)`):
 *   - Boosts CU occupancy 4x-8x on long-context decode (`pos >= 512`, `cached_3800` restore!) where
 *     unsplit `dim3(6, n_tok)` only launched 6-24 CTAs across 60 MI50 CUs.
 *   - On short prompts (`n_ids <= 64`), splits `1..n_splits-1` exit immediately (`part_l = 0`, 0 ULP exact!).
 *   - Paired with `qsa_attn_merge_fwht_gate_q8_kernel` (0 extra launches, eliminates `qsa_attn` HBM!).
 */
__global__ void __launch_bounds__(256, 4)
qsa_attn_splitk_multiseq_kernel(const float* __restrict__ q,
                                const uint8_t* __restrict__ kv_pool_base,
                                K8V4BlockLayoutDev layout,
                                uint32_t qsa_layer_idx,
                                const uint32_t* __restrict__ page_table,
                                const uint32_t* __restrict__ pt_offsets,
                                const uint32_t* __restrict__ seq_of_tok,
                                const int32_t* __restrict__ cell_ids,
                                const int32_t* __restrict__ widths,
                                int cap,
                                float scale,
                                float* __restrict__ part_acc,
                                float* __restrict__ part_m,
                                float* __restrict__ part_l) {
    constexpr int kSubGqa = 4;
    constexpr int kGqaSplits = kQsaGqa / kSubGqa; /* 3 */
    constexpr int kChunk = 64;
    constexpr int kVTile = 16;
    constexpr int kVHeadBytes = 144;
    __shared__ __align__(16) float sq[kSubGqa][kQsaHeadDim];
    __shared__ float sp[kSubGqa][kChunk];
    __shared__ __align__(16) uint8_t sv[kVTile][kVHeadBytes];
    __shared__ float sm[kSubGqa];
    __shared__ float sl[kSubGqa];
    __shared__ float scorr[kSubGqa];
    __shared__ uint32_t shw_page[kChunk];
    __shared__ uint8_t sslot[kChunk];

    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = bx / kGqaSplits;
    const int h_sub = bx - kvh * kGqaSplits;
    const int h_base = kvh * kQsaGqa + h_sub * kSubGqa;
    const int qi = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    const int n_splits = static_cast<int>(gridDim.z);
    const int t = static_cast<int>(threadIdx.x);
    const size_t ml_base = (static_cast<size_t>(qi) * n_splits + split) * kQsaNHead + h_base;

    const int n_ids = widths[qi];
    const int chunks_total = (n_ids + kChunk - 1) / kChunk;
    const int chunks_per_split = (chunks_total + n_splits - 1) / n_splits;
    const int c_begin = split * chunks_per_split * kChunk;
    const int c_end = min(n_ids, (split + 1) * chunks_per_split * kChunk);
    if (c_begin >= c_end) {
        if (t < kSubGqa) {
            part_m[ml_base + t] = -FLT_MAX;
            part_l[ml_base + t] = 0.0f;
        }
        return;
    }

    const int lane32 = t & 31;
    const int warp32 = t >> 5;
    const uint32_t s = seq_of_tok[qi];
    const uint32_t* pt = page_table + pt_offsets[s];

    const float* q_row = q + (static_cast<size_t>(qi) * kQsaNHead + h_base) * kQsaHeadDim;
#pragma unroll 4
    for (int h = 0; h < kSubGqa; ++h) {
        sq[h][t] = q_row[h * kQsaHeadDim + t];
    }
    if (t < kSubGqa) {
        sm[t] = -FLT_MAX;
        sl[t] = 0.0f;
    }
    float acc[kSubGqa];
#pragma unroll
    for (int h = 0; h < kSubGqa; ++h) acc[h] = 0.0f;
    __syncthreads();

    const int v_blk_local = t >> 5;
    const int v_off = t & 31;

    for (int c0 = c_begin; c0 < c_end; c0 += kChunk) {
        const int n_here = min(kChunk, c_end - c0);
        if (t < kChunk) {
            if (t < n_here) {
                const int cell = cell_ids[static_cast<size_t>(qi) * cap + c0 + t];
                shw_page[t] = pt[cell >> 2];
                sslot[t] = static_cast<uint8_t>(cell & 3);
            } else {
                shw_page[t] = 0xFFFFFFFFu;
                sslot[t] = 0;
            }
        }
        __syncthreads();

        for (int c = warp32; c < n_here; c += 8) {
            const uint8_t* krow = kv_pool_base
                                + layout.k_row_offset_page(shw_page[c], qsa_layer_idx, sslot[c])
                                + static_cast<size_t>(kvh * 4) * kK8GroupBytes;
            float dot[kSubGqa];
#pragma unroll
            for (int h = 0; h < kSubGqa; ++h) dot[h] = 0.0f;
#pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint8_t* kb = krow + static_cast<size_t>(grp) * kK8GroupBytes;
                const float ksc = f32_from_f16(static_cast<uint16_t>(kb[0] | (static_cast<uint16_t>(kb[1]) << 8)));
                const int8_t* kqs = reinterpret_cast<const int8_t*>(kb + 2);
                const float kv0 = static_cast<float>(kqs[lane32]) * ksc;
                const float kv1 = static_cast<float>(kqs[32 + lane32]) * ksc;
                const int q_off = grp * 64 + lane32;
#pragma unroll
                for (int h = 0; h < kSubGqa; ++h) {
                    dot[h] = fmaf(sq[h][q_off],      kv0, dot[h]);
                    dot[h] = fmaf(sq[h][q_off + 32], kv1, dot[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < kSubGqa; ++h) {
                const float dsum = subwave32_sum(dot[h]);
                if (lane32 == 0) sp[h][c] = dsum * scale;
            }
        }
        __syncthreads();

        {
            const int h = static_cast<int>(t >> 6);
            const int l64 = t & 63;
            const float sc = (l64 < n_here) ? sp[h][l64] : -FLT_MAX;
            const float chunk_m = wave64_max(sc);
            const float old_m = sm[h];
            const float new_m = fmaxf(old_m, chunk_m);
            const float corr = (old_m > -1e30f) ? expf(old_m - new_m) : 0.0f;
            const float w = (l64 < n_here) ? expf(sc - new_m) : 0.0f;
            const float chunk_l = wave64_sum(w);
            if (l64 < n_here) sp[h][l64] = w;
            if (l64 == 0) {
                sm[h] = new_m;
                sl[h] = fmaf(sl[h], corr, chunk_l);
                scorr[h] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < kSubGqa; ++h) acc[h] *= scorr[h];

        for (int c0_v = 0; c0_v < n_here; c0_v += kVTile) {
            const int nv = min(kVTile, n_here - c0_v);
            if (t < nv * 9) {
                const int cv = t / 9;
                const int q4 = t - cv * 9;
                const uint8_t* vrow = kv_pool_base
                                    + layout.v_row_offset_page(shw_page[c0_v + cv], qsa_layer_idx, sslot[c0_v + cv])
                                    + static_cast<size_t>(kvh) * kVHeadBytes;
                *reinterpret_cast<uint4*>(&sv[cv][q4 * 16]) = reinterpret_cast<const uint4*>(vrow)[q4];
            }
            __syncthreads();
            for (int cv = 0; cv < nv; ++cv) {
                const uint8_t* vbase = &sv[cv][v_blk_local * kV4GroupBytes];
                const float vsc = f32_from_f16(static_cast<uint16_t>(vbase[0] | (static_cast<uint16_t>(vbase[1]) << 8)));
                const uint8_t vb = vbase[2 + (v_off & 15)];
                const int nib = (v_off < 16) ? (vb & 0x0F) : (vb >> 4);
                const float v = static_cast<float>(nib - 8) * vsc;
#pragma unroll
                for (int h = 0; h < kSubGqa; ++h) acc[h] = fmaf(sp[h][c0_v + cv], v, acc[h]);
            }
            __syncthreads();
        }
    }

    float* acc_row = part_acc + ml_base * kQsaHeadDim;
#pragma unroll
    for (int h = 0; h < kSubGqa; ++h) {
        acc_row[h * kQsaHeadDim + t] = acc[h];
    }
    if (t < kSubGqa) {
        part_m[ml_base + t] = sm[t];
        part_l[ml_base + t] = sl[t];
    }
}

/* Fused Split-K QSA Merge + 256-pt FWHT + FP64 Sigmoid Gate + Q8_1 Quantize (`128` threads/head). */
__global__ void __launch_bounds__(128)
qsa_attn_merge_fwht_gate_q8_kernel(const float* __restrict__ part_acc,
                                   const float* __restrict__ part_m,
                                   const float* __restrict__ part_l,
                                   const float* __restrict__ gate_logits,
                                   block_q8_1* __restrict__ out_q8,
                                   int n_splits) {
    __shared__ float s[256];
    const int row = static_cast<int>(blockIdx.x);
    const int qi = row / kQsaNHead;
    const int h = row - qi * kQsaNHead;
    const int t = static_cast<int>(threadIdx.x); /* 0..127 */

    float m_all = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t ml_idx = (static_cast<size_t>(qi) * n_splits + sp) * kQsaNHead + h;
        if (part_l[ml_idx] > 0.0f) {
            m_all = fmaxf(m_all, part_m[ml_idx]);
        }
    }
    float l_all = 0.0f;
    float v0 = 0.0f;
    float v1 = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t ml_idx = (static_cast<size_t>(qi) * n_splits + sp) * kQsaNHead + h;
        const float ls = part_l[ml_idx];
        if (ls > 0.0f) {
            const float w = expf(part_m[ml_idx] - m_all);
            const float* pa = part_acc + ml_idx * kQsaHeadDim;
            l_all = fmaf(w, ls, l_all);
            v0 = fmaf(w, pa[t], v0);
            v1 = fmaf(w, pa[t + 128], v1);
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    s[t] = v0 * inv_l;
    s[t + 128] = v1 * inv_l;
    __syncthreads();

#pragma unroll
    for (int step = 1; step < 256; step <<= 1) {
        const int block = t / step;
        const int idx_in = t % step;
        const int i0 = block * (2 * step) + idx_in;
        const int i1 = i0 + step;
        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = vega_fadd_rn(a, b);
        s[i1] = vega_fsub_rn(a, b);
        __syncthreads();
    }

    constexpr float kNorm = 0.0625f;
    const int sw = t >> 5;
    const int lane = t & 31;
    const float* g_in = gate_logits + static_cast<size_t>(row) * kQsaHeadDim;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int idx = t + half * 128;
        const float fw = vega_fmul_rn(s[idx], kNorm);
        const double g = static_cast<double>(g_in[idx]);
        const float sig = static_cast<float>(1.0 / (1.0 + exp(-g)));
        const float xi = vega_fmul_rn(fw, sig);
        const float amax = subwave32_max(fabsf(xi));
        const float sum = subwave32_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const size_t ib = static_cast<size_t>(row) * 8u + static_cast<size_t>(half * 4 + sw);
        out_q8[ib].qs[lane] = q8_1_quant(xi, d, amax);
        if (lane == 0) out_q8[ib].ds = q8_1_ds(d, sum);
    }
}

/* Multi-sequence device-resident GDN conv1d + L2 norm (1 CTA per (head, seq), isolated by `slot_ids[s]`). */
__global__ void __launch_bounds__(128)
gdn_conv_l2_multiseq_kernel(uint8_t* __restrict__ gdn_slot_states,
                            size_t stage_gdn_bytes,
                            uint32_t gdn_local_idx,
                            const uint32_t* __restrict__ seq_offsets,
                            const uint16_t* __restrict__ slot_ids,
                            const float* __restrict__ qkv_all,
                            const float* __restrict__ conv_w,
                            float* __restrict__ h_all,
                            float eps) {
    __shared__ float s_wave[2][2];
    const int head = static_cast<int>(blockIdx.x); /* 0 .. kGdnConvChannels/128 - 1 (80) */
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int c = head * kGdnS + d;

    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];

    float* state_base = reinterpret_cast<float*>(
        gdn_slot_states + static_cast<size_t>(slot_id) * stage_gdn_bytes
        + static_cast<size_t>(gdn_local_idx) * kGdnBytesPerLayer);
    float* hist = state_base + kGdnStateFloatsPerLayer;

    float v0 = hist[c * 3 + 0];
    float v1 = hist[c * 3 + 1];
    float v2 = hist[c * 3 + 2];
    const float4 cw = *reinterpret_cast<const float4*>(conv_w + c * 4);

    int parity = 0;
    for (uint32_t tok = lo; tok < hi; ++tok, parity ^= 1) {
        const float x = qkv_all[static_cast<size_t>(tok) * kGdnConvChannels + c];
        float sum = vega_fmul_rn(v0, cw.x);
        sum = vega_fadd_rn(sum, vega_fmul_rn(v1, cw.y));
        sum = vega_fadd_rn(sum, vega_fmul_rn(v2, cw.z));
        sum = vega_fadd_rn(sum, vega_fmul_rn(x, cw.w));
        v0 = v1;
        v1 = v2;
        v2 = x;

        const double sd = static_cast<double>(sum);
        float y = static_cast<float>(sd / (1.0 + exp(-sd)));

        if (head < 2 * kGdnHK) {
            const float sq = wave64_sum(vega_fmul_rn(y, y));
            if ((d & 63) == 0) s_wave[parity][d >> 6] = sq;
            __syncthreads();
            const float ss = vega_fadd_rn(s_wave[parity][0], s_wave[parity][1]);
            y *= rsqrtf(ss + eps);
        }
        h_all[static_cast<size_t>(tok) * kGdnConvChannels + c] = y;
    }

    hist[c * 3 + 0] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/* Parallel O(1) 4-tap depthwise GDN conv1d + SiLU + L2 norm across all tokens (bitwise exact!).
 * `QKV_IS_F16 = true` consumes rocBLAS HHSS FP16 `qkv_all` directly (0 ULP exact to `f16_to_f32`!). */
template <bool QKV_IS_F16>
__global__ void __launch_bounds__(128)
gdn_conv_l2_parallel_kernel(const uint8_t* __restrict__ gdn_slot_states,
                            size_t stage_gdn_bytes,
                            uint32_t gdn_local_idx,
                            const uint32_t* __restrict__ seq_offsets,
                            const uint32_t* __restrict__ seq_of_tok,
                            const uint16_t* __restrict__ slot_ids,
                            const void* __restrict__ qkv_all,
                            const float* __restrict__ conv_w,
                            float* __restrict__ h_all,
                            float eps) {
    __shared__ float s_wave[2];
    const int head = static_cast<int>(blockIdx.x); /* 0 .. 79 */
    const uint32_t tok = static_cast<uint32_t>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int c = head * kGdnS + d;

    const uint32_t s = seq_of_tok[tok];
    const uint32_t lo = seq_offsets[s];
    const uint32_t rel = tok - lo;
    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    const float* state_base = reinterpret_cast<const float*>(
        gdn_slot_states + static_cast<size_t>(slot_id) * stage_gdn_bytes
        + static_cast<size_t>(gdn_local_idx) * kGdnBytesPerLayer);
    const float* hist = state_base + kGdnStateFloatsPerLayer;

    auto load_qkv = [&](uint32_t t_idx) -> float {
        const size_t off = static_cast<size_t>(t_idx) * kGdnConvChannels + c;
        if constexpr (QKV_IS_F16) {
            return f32_from_f16(reinterpret_cast<const uint16_t*>(qkv_all)[off]);
        } else {
            return reinterpret_cast<const float*>(qkv_all)[off];
        }
    };

    const float x0 = (rel >= 3u) ? load_qkv(tok - 3u) : hist[c * 3 + rel];
    const float x1 = (rel >= 2u) ? load_qkv(tok - 2u) : hist[c * 3 + rel + 1u];
    const float x2 = (rel >= 1u) ? load_qkv(tok - 1u) : hist[c * 3 + rel + 2u];
    const float x3 = load_qkv(tok);

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + c * 4);
    float sum = vega_fmul_rn(x0, cw.x);
    sum = vega_fadd_rn(sum, vega_fmul_rn(x1, cw.y));
    sum = vega_fadd_rn(sum, vega_fmul_rn(x2, cw.z));
    sum = vega_fadd_rn(sum, vega_fmul_rn(x3, cw.w));

    const double sd = static_cast<double>(sum);
    float y = static_cast<float>(sd / (1.0 + exp(-sd)));

    if (head < 2 * kGdnHK) {
        const float sq = wave64_sum(vega_fmul_rn(y, y));
        if ((d & 63) == 0) s_wave[d >> 6] = sq;
        __syncthreads();
        const float ss = vega_fadd_rn(s_wave[0], s_wave[1]);
        y *= rsqrtf(ss + eps);
    }
    h_all[static_cast<size_t>(tok) * kGdnConvChannels + c] = y;
}

template <bool QKV_IS_F16>
__global__ void __launch_bounds__(128)
gdn_conv_hist_update_kernel(uint8_t* __restrict__ gdn_slot_states,
                            size_t stage_gdn_bytes,
                            uint32_t gdn_local_idx,
                            const uint32_t* __restrict__ seq_offsets,
                            const uint16_t* __restrict__ slot_ids,
                            const void* __restrict__ qkv_all) {
    const int head = static_cast<int>(blockIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int c = head * kGdnS + d;

    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];
    const uint32_t len = hi - lo;
    if (len == 0u) return;

    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    float* state_base = reinterpret_cast<float*>(
        gdn_slot_states + static_cast<size_t>(slot_id) * stage_gdn_bytes
        + static_cast<size_t>(gdn_local_idx) * kGdnBytesPerLayer);
    float* hist = state_base + kGdnStateFloatsPerLayer;

    auto load_qkv = [&](uint32_t t_idx) -> float {
        const size_t off = static_cast<size_t>(t_idx) * kGdnConvChannels + c;
        if constexpr (QKV_IS_F16) {
            return f32_from_f16(reinterpret_cast<const uint16_t*>(qkv_all)[off]);
        } else {
            return reinterpret_cast<const float*>(qkv_all)[off];
        }
    };

    float nv0, nv1, nv2;
    if (len >= 3u) {
        nv0 = load_qkv(hi - 3u);
        nv1 = load_qkv(hi - 2u);
        nv2 = load_qkv(hi - 1u);
    } else if (len == 2u) {
        nv0 = hist[c * 3 + 2];
        nv1 = load_qkv(hi - 2u);
        nv2 = load_qkv(hi - 1u);
    } else {
        nv0 = hist[c * 3 + 1];
        nv1 = hist[c * 3 + 2];
        nv2 = load_qkv(hi - 1u);
    }
    hist[c * 3 + 0] = nv0;
    hist[c * 3 + 1] = nv1;
    hist[c * 3 + 2] = nv2;
}

/* Multi-sequence high-occupancy 4-quarter-column GDN recurrence (192 CTAs x 256 threads = 3.2 CTAs/CU,
 * double-buffered LDS eliminating 1 barrier/tok, LDS-staged V avoiding 8x redundant global reads,
 * scalar expf once/tok, `WriteOut=false` rollback specialization, 0 B spill, 0 ULP exact!). */
template <bool WriteOut>
__global__ void __launch_bounds__(256)
gdn_rec_multiseq_kernel(uint8_t* __restrict__ gdn_slot_states,
                        size_t stage_gdn_bytes,
                        uint32_t gdn_local_idx,
                        const uint32_t* __restrict__ seq_offsets,
                        const uint16_t* __restrict__ slot_ids,
                        const float* __restrict__ h_all,
                        const float* __restrict__ gate_all,
                        const float* __restrict__ beta_all,
                        float* __restrict__ oc_all) {
    constexpr int kS = kGdnS;
    constexpr int kRg = 8;
    constexpr int kRpg = kS / kRg; /* 16 */

    __shared__ __align__(16) float sk[2][kS];
    __shared__ __align__(16) float sq[2][kS];
    __shared__ float sv_col[2][32];
    __shared__ float red_kv[2][kRg][32];
    __shared__ float red_o[2][kRg][32];
    __shared__ float s_gb[2][2];

    const int head = static_cast<int>(blockIdx.x); /* 0..47 */
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    const int tx = static_cast<int>(threadIdx.x);  /* 0..31 */
    const int col_base = static_cast<int>(blockIdx.z) * 32;
    const int col = col_base + tx;
    const int rg = static_cast<int>(threadIdx.y);  /* 0..7 */
    const int tid = rg * 32 + tx;                  /* 0..255 */
    const int qh = head % kGdnHK;

    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];

    float* state = reinterpret_cast<float*>(
        gdn_slot_states + static_cast<size_t>(slot_id) * stage_gdn_bytes
        + static_cast<size_t>(gdn_local_idx) * kGdnBytesPerLayer);
    float* base = state + (static_cast<size_t>(rg * kRpg) * kGdnHV + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(kGdnHV) * kS;

    float sv[kRpg];
#pragma unroll 4
    for (int r = 0; r < kRpg; ++r) sv[r] = base[static_cast<size_t>(r) * row_stride];

    constexpr int kKOff = kGdnHK * kS;
    constexpr int kVOff = 2 * kGdnHK * kS;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    const int row0 = rg * kRpg;

    int buf = 0;
    for (uint32_t tok = lo; tok < hi; ++tok, buf ^= 1) {
        const float* ht = h_all + static_cast<size_t>(tok) * kGdnConvChannels;
        if (tid < 32) {
            if constexpr (WriteOut) {
                reinterpret_cast<float4*>(sq[buf])[tid] = reinterpret_cast<const float4*>(ht + qh * kS)[tid];
            }
        } else if (tid < 64) {
            reinterpret_cast<float4*>(sk[buf])[tid - 32] = reinterpret_cast<const float4*>(ht + kKOff + qh * kS)[tid - 32];
        } else if (tid < 96) {
            sv_col[buf][tid - 64] = ht[kVOff + head * kS + col_base + (tid - 64)];
        }
        if (tid == 0) {
            s_gb[buf][0] = expf(gate_all[static_cast<size_t>(tok) * kGdnHV + head]);
            s_gb[buf][1] = beta_all[static_cast<size_t>(tok) * kGdnHV + head];
        }
        __syncthreads();

        const float g = s_gb[buf][0];
        const float b = s_gb[buf][1];

        float kv = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRpg; ++r) kv = fmaf(sv[r], sk[buf][row0 + r], kv);
        red_kv[buf][rg][tx] = kv;
        __syncthreads();

        const float kv_col = ((red_kv[buf][0][tx] + red_kv[buf][1][tx]) + (red_kv[buf][2][tx] + red_kv[buf][3][tx]))
                           + ((red_kv[buf][4][tx] + red_kv[buf][5][tx]) + (red_kv[buf][6][tx] + red_kv[buf][7][tx]));
        const float delta = (sv_col[buf][tx] - g * kv_col) * b;

        if constexpr (WriteOut) {
            float o = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRpg; ++r) {
                const float sr = fmaf(g, sv[r], sk[buf][row0 + r] * delta);
                sv[r] = sr;
                o = fmaf(sr, sq[buf][row0 + r], o);
            }
            red_o[buf][rg][tx] = o;
            __syncthreads();

            if (rg == 0) {
                const float o_sum = ((red_o[buf][0][tx] + red_o[buf][1][tx]) + (red_o[buf][2][tx] + red_o[buf][3][tx]))
                                  + ((red_o[buf][4][tx] + red_o[buf][5][tx]) + (red_o[buf][6][tx] + red_o[buf][7][tx]));
                oc_all[static_cast<size_t>(tok) * kGdnValueDim + head * kS + col] = o_sum * inv_sqrt_s;
            }
        } else {
#pragma unroll 4
            for (int r = 0; r < kRpg; ++r) {
                sv[r] = fmaf(g, sv[r], sk[buf][row0 + r] * delta);
            }
        }
    }

#pragma unroll 4
    for (int r = 0; r < kRpg; ++r) base[static_cast<size_t>(r) * row_stride] = sv[r];
}

/*
 * Barrier-Free 1-Wave64 LDS-Tiled GDN Prefill Recurrence (`4 waves/CTA`, `8-tok` LDS tile):
 *   - Maps each wave64 as `8 row-groups (rg = lane >> 3) x 8 columns (tx = lane & 7)` so all
 *     8 row-groups of each column live in the SAME wave64 -> 3-op register shuffle reduction
 *     (ZERO inner `__syncthreads()`, 1.82x faster at T=768, 62 VGPRs, 4 W/SIMD, 0 B spill!).
 *   - Identical binary reduction tree `((0+1)+(2+3)) + ((4+5)+(6+7))` to `gdn_rec_multiseq_kernel`
 *     -> mathematically guaranteed 0 BIT DIFFS (`0.00e+00`) on BOTH `oc_all` and `gdn_slot_states`!
 */
__global__ void __launch_bounds__(256, 4)
gdn_rec_bf_8x8_t8lds_kernel(uint8_t* __restrict__ gdn_slot_states,
                            size_t stage_gdn_bytes,
                            uint32_t gdn_local_idx,
                            const uint32_t* __restrict__ seq_offsets,
                            const uint16_t* __restrict__ slot_ids,
                            const float* __restrict__ h_all,
                            const float* __restrict__ gate_all,
                            const float* __restrict__ beta_all,
                            float* __restrict__ oc_all) {
    constexpr int kS = kGdnS;
    constexpr int kRpg = 16;
    constexpr int kTT = 8;
    constexpr int kColsCta = 32; /* 4 waves * 8 cols/wave */
    constexpr int kNT = 256;

    __shared__ __align__(16) float4 s_k[kTT][32];
    __shared__ __align__(16) float4 s_q[kTT][32];
    __shared__ float s_v[kTT][kColsCta];
    __shared__ float s_g[kTT];
    __shared__ float s_b[kTT];

    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];
    if (lo >= hi) return;

    const int head = static_cast<int>(blockIdx.x); /* 0..47 */
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int tx = lane & 7;
    const int rg = lane >> 3;
    const int col_base = static_cast<int>(blockIdx.z) * kColsCta;
    const int col = col_base + wave * 8 + tx;
    const int row0 = rg * kRpg;
    const int qh = head % kGdnHK;
    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);

    float* state = reinterpret_cast<float*>(
        gdn_slot_states + static_cast<size_t>(slot_id) * stage_gdn_bytes
        + static_cast<size_t>(gdn_local_idx) * kGdnBytesPerLayer);
    float* base = state + (static_cast<size_t>(row0) * kGdnHV + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(kGdnHV) * kS;

    float sv[kRpg];
#pragma unroll 4
    for (int r = 0; r < kRpg; ++r) sv[r] = base[static_cast<size_t>(r) * row_stride];

    constexpr int kKOff = kGdnHK * kS;
    constexpr int kVOff = 2 * kGdnHK * kS;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    const int o_col = head * kS + col;

    for (uint32_t tok0 = lo; tok0 < hi; tok0 += kTT) {
        const uint32_t nt = min(static_cast<uint32_t>(kTT), hi - tok0);
        for (uint32_t idx = static_cast<uint32_t>(tid); idx < nt * 32u; idx += static_cast<uint32_t>(kNT)) {
            const uint32_t kt = idx >> 5;
            const uint32_t q4 = idx & 31u;
            const float* ht = h_all + static_cast<size_t>(tok0 + kt) * kGdnConvChannels;
            s_q[kt][q4] = reinterpret_cast<const float4*>(ht + qh * kS)[q4];
            s_k[kt][q4] = reinterpret_cast<const float4*>(ht + kKOff + qh * kS)[q4];
        }
        for (uint32_t idx = static_cast<uint32_t>(tid); idx < nt * static_cast<uint32_t>(kColsCta); idx += static_cast<uint32_t>(kNT)) {
            const uint32_t kt = idx >> 5;
            const uint32_t cc = idx & 31u;
            s_v[kt][cc] = h_all[static_cast<size_t>(tok0 + kt) * kGdnConvChannels + kVOff + head * kS + col_base + cc];
        }
        if (tid < static_cast<int>(nt)) {
            s_g[tid] = expf(gate_all[static_cast<size_t>(tok0 + tid) * kGdnHV + head]);
            s_b[tid] = beta_all[static_cast<size_t>(tok0 + tid) * kGdnHV + head];
        }
        __syncthreads();

        for (uint32_t kt = 0; kt < nt; ++kt) {
            const float4 k0 = s_k[kt][rg * 4 + 0];
            const float4 k1 = s_k[kt][rg * 4 + 1];
            const float4 k2 = s_k[kt][rg * 4 + 2];
            const float4 k3 = s_k[kt][rg * 4 + 3];
            const float4 q0 = s_q[kt][rg * 4 + 0];
            const float4 q1 = s_q[kt][rg * 4 + 1];
            const float4 q2 = s_q[kt][rg * 4 + 2];
            const float4 q3 = s_q[kt][rg * 4 + 3];
            const float v_val = s_v[kt][wave * 8 + tx];
            const float g = s_g[kt];
            const float b = s_b[kt];

            float kv = 0.0f;
            kv = fmaf(sv[0],  k0.x, kv); kv = fmaf(sv[1],  k0.y, kv); kv = fmaf(sv[2],  k0.z, kv); kv = fmaf(sv[3],  k0.w, kv);
            kv = fmaf(sv[4],  k1.x, kv); kv = fmaf(sv[5],  k1.y, kv); kv = fmaf(sv[6],  k1.z, kv); kv = fmaf(sv[7],  k1.w, kv);
            kv = fmaf(sv[8],  k2.x, kv); kv = fmaf(sv[9],  k2.y, kv); kv = fmaf(sv[10], k2.z, kv); kv = fmaf(sv[11], k2.w, kv);
            kv = fmaf(sv[12], k3.x, kv); kv = fmaf(sv[13], k3.y, kv); kv = fmaf(sv[14], k3.z, kv); kv = fmaf(sv[15], k3.w, kv);

            kv += vega_ds_swizzle_f32<0x201F>(kv);
            kv += vega_ds_swizzle_f32<0x401F>(kv);
            kv += __shfl_xor(kv, 32, 64);

            const float delta = (v_val - g * kv) * b;

            float o = 0.0f;
            sv[0]  = fmaf(g, sv[0],  k0.x * delta); o = fmaf(sv[0],  q0.x, o);
            sv[1]  = fmaf(g, sv[1],  k0.y * delta); o = fmaf(sv[1],  q0.y, o);
            sv[2]  = fmaf(g, sv[2],  k0.z * delta); o = fmaf(sv[2],  q0.z, o);
            sv[3]  = fmaf(g, sv[3],  k0.w * delta); o = fmaf(sv[3],  q0.w, o);
            sv[4]  = fmaf(g, sv[4],  k1.x * delta); o = fmaf(sv[4],  q1.x, o);
            sv[5]  = fmaf(g, sv[5],  k1.y * delta); o = fmaf(sv[5],  q1.y, o);
            sv[6]  = fmaf(g, sv[6],  k1.z * delta); o = fmaf(sv[6],  q1.z, o);
            sv[7]  = fmaf(g, sv[7],  k1.w * delta); o = fmaf(sv[7],  q1.w, o);
            sv[8]  = fmaf(g, sv[8],  k2.x * delta); o = fmaf(sv[8],  q2.x, o);
            sv[9]  = fmaf(g, sv[9],  k2.y * delta); o = fmaf(sv[9],  q2.y, o);
            sv[10] = fmaf(g, sv[10], k2.z * delta); o = fmaf(sv[10], q2.z, o);
            sv[11] = fmaf(g, sv[11], k2.w * delta); o = fmaf(sv[11], q2.w, o);
            sv[12] = fmaf(g, sv[12], k3.x * delta); o = fmaf(sv[12], q3.x, o);
            sv[13] = fmaf(g, sv[13], k3.y * delta); o = fmaf(sv[13], q3.y, o);
            sv[14] = fmaf(g, sv[14], k3.z * delta); o = fmaf(sv[14], q3.z, o);
            sv[15] = fmaf(g, sv[15], k3.w * delta); o = fmaf(sv[15], q3.w, o);

            o += vega_ds_swizzle_f32<0x201F>(o);
            o += vega_ds_swizzle_f32<0x401F>(o);
            o += __shfl_xor(o, 32, 64);

            if (rg == 0) {
                oc_all[static_cast<size_t>(tok0 + kt) * kGdnValueDim + o_col] = o * inv_sqrt_s;
            }
        }
        __syncthreads();
    }

#pragma unroll 4
    for (int r = 0; r < kRpg; ++r) base[static_cast<size_t>(r) * row_stride] = sv[r];
}

/*
 * M9 decode GDN recurrence (`gdn_rec_dec_kernel<NC, WriteOut>`, 256 threads = 4 wave64s):
 *   - Same lane map as `gdn_rec_bf_8x8_t8lds_kernel` (`rg = lane >> 3` owns rows `16 rg .. 16 rg + 15`,
 *     all 8 row groups of a column in ONE wave), but every lane owns `NC` ADJACENT columns, so each state
 *     row segment is a contiguous `8 x NC x 4 B` (NC = 4: 128 B) burst instead of 32 B -> full HBM
 *     transactions on the 6.3 MB/layer state read + write.
 *   - Per column the FP chain is the legacy one: 16-row `fmaf` chain for `kv`, xor-8/16/32 tree
 *     `((0+1)+(2+3))+((4+5)+(6+7))`, `delta = (v - g kv) b`, `sv = fmaf(g, sv, k delta)`, `o` chain,
 *     same tree, `o * rsqrt(S)` -> 0 bit diffs on `oc_all` and the state.
 *   - Up to 8 tokens staged per barrier pair (decode verify steps are <= 8 tokens -> 1 barrier).
 *   - `WriteOut = false`: ReplaySSM rollback replay (state only, no `q`/`o`).
 */
template <int NC, bool WriteOut>
__global__ void __launch_bounds__(256)
gdn_rec_dec_kernel(uint8_t* __restrict__ gdn_slot_states,
                   size_t stage_gdn_bytes,
                   uint32_t gdn_local_idx,
                   const uint32_t* __restrict__ seq_offsets,
                   const uint16_t* __restrict__ slot_ids,
                   const float* __restrict__ h_all,
                   const float* __restrict__ gate_all,
                   const float* __restrict__ beta_all,
                   float* __restrict__ oc_all) {
    static_assert(NC == 1 || NC == 2 || NC == 4, "NC must be 1, 2 or 4");
    constexpr int kS = kGdnS;
    constexpr int kRpg = 16;
    constexpr int kTT = 8;
    constexpr int kColsWave = 8 * NC;
    constexpr int kColsCta = 4 * kColsWave;
    constexpr int kNT = 256;

    __shared__ __align__(16) float4 s_k[kTT][32];
    __shared__ __align__(16) float4 s_q[WriteOut ? kTT : 1][32];
    __shared__ __align__(16) float s_v[kTT][kColsCta];
    __shared__ float s_g[kTT];
    __shared__ float s_b[kTT];

    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];
    if (lo >= hi) return;

    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int tx = lane & 7;
    const int rg = lane >> 3;
    const int col_base = static_cast<int>(blockIdx.z) * kColsCta;
    const int ccol = wave * kColsWave + tx * NC; /* column offset inside the CTA tile */
    const int col = col_base + ccol;
    const int row0 = rg * kRpg;
    const int qh = head % kGdnHK;
    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);

    float* state = reinterpret_cast<float*>(
        gdn_slot_states + static_cast<size_t>(slot_id) * stage_gdn_bytes
        + static_cast<size_t>(gdn_local_idx) * kGdnBytesPerLayer);
    float* base = state + (static_cast<size_t>(row0) * kGdnHV + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(kGdnHV) * kS;

    float sv[kRpg][NC];
#pragma unroll
    for (int r = 0; r < kRpg; ++r) {
        const float* p = base + static_cast<size_t>(r) * row_stride;
        if constexpr (NC == 4) {
            const float4 v = *reinterpret_cast<const float4*>(p);
            sv[r][0] = v.x; sv[r][1] = v.y; sv[r][2] = v.z; sv[r][3] = v.w;
        } else if constexpr (NC == 2) {
            const float2 v = *reinterpret_cast<const float2*>(p);
            sv[r][0] = v.x; sv[r][1] = v.y;
        } else {
            sv[r][0] = p[0];
        }
    }

    constexpr int kKOff = kGdnHK * kS;
    constexpr int kVOff = 2 * kGdnHK * kS;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));

    for (uint32_t tok0 = lo; tok0 < hi; tok0 += kTT) {
        const uint32_t nt = min(static_cast<uint32_t>(kTT), hi - tok0);
        for (uint32_t idx = static_cast<uint32_t>(tid); idx < nt * 32u; idx += static_cast<uint32_t>(kNT)) {
            const uint32_t kt = idx >> 5;
            const uint32_t q4 = idx & 31u;
            const float* ht = h_all + static_cast<size_t>(tok0 + kt) * kGdnConvChannels;
            if constexpr (WriteOut) s_q[kt][q4] = reinterpret_cast<const float4*>(ht + qh * kS)[q4];
            s_k[kt][q4] = reinterpret_cast<const float4*>(ht + kKOff + qh * kS)[q4];
        }
        for (uint32_t idx = static_cast<uint32_t>(tid); idx < nt * static_cast<uint32_t>(kColsCta);
             idx += static_cast<uint32_t>(kNT)) {
            const uint32_t kt = idx / static_cast<uint32_t>(kColsCta);
            const uint32_t cc = idx % static_cast<uint32_t>(kColsCta);
            s_v[kt][cc] = h_all[static_cast<size_t>(tok0 + kt) * kGdnConvChannels + kVOff + head * kS + col_base + cc];
        }
        if (tid < static_cast<int>(nt)) {
            s_g[tid] = expf(gate_all[static_cast<size_t>(tok0 + tid) * kGdnHV + head]);
            s_b[tid] = beta_all[static_cast<size_t>(tok0 + tid) * kGdnHV + head];
        }
        __syncthreads();

        for (uint32_t kt = 0; kt < nt; ++kt) {
            float kr[kRpg];
            {
                const float4 k0 = s_k[kt][rg * 4 + 0];
                const float4 k1 = s_k[kt][rg * 4 + 1];
                const float4 k2 = s_k[kt][rg * 4 + 2];
                const float4 k3 = s_k[kt][rg * 4 + 3];
                kr[0] = k0.x; kr[1] = k0.y; kr[2] = k0.z; kr[3] = k0.w;
                kr[4] = k1.x; kr[5] = k1.y; kr[6] = k1.z; kr[7] = k1.w;
                kr[8] = k2.x; kr[9] = k2.y; kr[10] = k2.z; kr[11] = k2.w;
                kr[12] = k3.x; kr[13] = k3.y; kr[14] = k3.z; kr[15] = k3.w;
            }
            const float g = s_g[kt];
            const float b = s_b[kt];

            float kv[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float a = 0.0f;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) a = fmaf(sv[r][c], kr[r], a);
                kv[c] = a;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) kv[c] += vega_ds_swizzle_f32<0x201F>(kv[c]);
#pragma unroll
            for (int c = 0; c < NC; ++c) kv[c] += vega_ds_swizzle_f32<0x401F>(kv[c]);
#pragma unroll
            for (int c = 0; c < NC; ++c) kv[c] += __shfl_xor(kv[c], 32, 64);

            float delta[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v_val = s_v[kt][ccol + c];
                delta[c] = (v_val - g * kv[c]) * b;
            }

            if constexpr (WriteOut) {
                float qr[kRpg];
                {
                    const float4 q0 = s_q[kt][rg * 4 + 0];
                    const float4 q1 = s_q[kt][rg * 4 + 1];
                    const float4 q2 = s_q[kt][rg * 4 + 2];
                    const float4 q3 = s_q[kt][rg * 4 + 3];
                    qr[0] = q0.x; qr[1] = q0.y; qr[2] = q0.z; qr[3] = q0.w;
                    qr[4] = q1.x; qr[5] = q1.y; qr[6] = q1.z; qr[7] = q1.w;
                    qr[8] = q2.x; qr[9] = q2.y; qr[10] = q2.z; qr[11] = q2.w;
                    qr[12] = q3.x; qr[13] = q3.y; qr[14] = q3.z; qr[15] = q3.w;
                }
                float o[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float a = 0.0f;
#pragma unroll
                    for (int r = 0; r < kRpg; ++r) {
                        sv[r][c] = fmaf(g, sv[r][c], kr[r] * delta[c]);
                        a = fmaf(sv[r][c], qr[r], a);
                    }
                    o[c] = a;
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) o[c] += vega_ds_swizzle_f32<0x201F>(o[c]);
#pragma unroll
                for (int c = 0; c < NC; ++c) o[c] += vega_ds_swizzle_f32<0x401F>(o[c]);
#pragma unroll
                for (int c = 0; c < NC; ++c) o[c] += __shfl_xor(o[c], 32, 64);
                if (rg == 0) {
                    float* op = oc_all + static_cast<size_t>(tok0 + kt) * kGdnValueDim + head * kS + col;
                    if constexpr (NC == 4) {
                        *reinterpret_cast<float4*>(op) =
                            make_float4(o[0] * inv_sqrt_s, o[1] * inv_sqrt_s, o[2] * inv_sqrt_s, o[3] * inv_sqrt_s);
                    } else if constexpr (NC == 2) {
                        *reinterpret_cast<float2*>(op) = make_float2(o[0] * inv_sqrt_s, o[1] * inv_sqrt_s);
                    } else {
                        op[0] = o[0] * inv_sqrt_s;
                    }
                }
            } else {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
#pragma unroll
                    for (int r = 0; r < kRpg; ++r) sv[r][c] = fmaf(g, sv[r][c], kr[r] * delta[c]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kRpg; ++r) {
        float* p = base + static_cast<size_t>(r) * row_stride;
        if constexpr (NC == 4) {
            *reinterpret_cast<float4*>(p) = make_float4(sv[r][0], sv[r][1], sv[r][2], sv[r][3]);
        } else if constexpr (NC == 2) {
            *reinterpret_cast<float2*>(p) = make_float2(sv[r][0], sv[r][1]);
        } else {
            p[0] = sv[r][0];
        }
    }
}

/* Copy strided rows `[n_rows, vocab]` into `dst[r * stride .. r * stride + vocab]` when stride > vocab. */
__global__ void __launch_bounds__(256)
scatter_strided_logits_kernel(const float* __restrict__ src, float* __restrict__ dst,
                              uint32_t n_rows, uint32_t vocab, uint32_t stride) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.y);
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (r >= n_rows || c >= vocab) return;
    dst[static_cast<size_t>(r) * stride + c] = src[static_cast<size_t>(r) * vocab + c];
}

/* Capture end-of-step checkpoint GDN state per requested checkpoint index on GPU (zero host sync). */
__global__ void __launch_bounds__(256)
copy_checkpoints_gdn_kernel(const uint8_t* __restrict__ gdn_slot_states,
                            size_t stage_gdn_bytes,
                            const uint16_t* __restrict__ slot_ids,
                            const uint32_t* __restrict__ checkpoint_seq_indices,
                            uint32_t num_checkpoints,
                            uint8_t* __restrict__ checkpoint_gdn_out) {
    const uint32_t ck = static_cast<uint32_t>(blockIdx.y);
    if (ck >= num_checkpoints) return;
    const uint32_t seq = checkpoint_seq_indices[ck];
    const uint32_t slot = static_cast<uint32_t>(slot_ids[seq]);
    const uint8_t* src = gdn_slot_states + static_cast<size_t>(slot) * stage_gdn_bytes;
    uint8_t* dst = checkpoint_gdn_out + static_cast<size_t>(ck) * stage_gdn_bytes;
    const size_t total_u4 = stage_gdn_bytes / 16u;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (size_t i = idx; i < total_u4; i += stride) {
        d4[i] = s4[i];
    }
}

/* Fused vectorized `uint4` HBM2 save/restore of ALL per-slot speculative backup buffers
 * (GDN ~59 MB + optional PLE hist 368 KB + QSA idx tails/dead + QSA idx_page) in ONE compute
 * launch — eliminates 4 SDMA `hipMemcpyAsync(D2D)` calls & Compute<->SDMA engine handoffs (~10x faster!). */
__global__ void __launch_bounds__(256, 4)
backup_slot_state_u4_kernel(uint8_t* __restrict__ gdn_live,
                            uint8_t* __restrict__ gdn_bak,
                            size_t gdn_bytes,
                            uint8_t* __restrict__ ple_live,
                            uint8_t* __restrict__ ple_bak,
                            size_t ple_bytes,
                            uint8_t* __restrict__ tails_live,
                            uint8_t* __restrict__ tails_bak,
                            size_t tails_bytes,
                            uint8_t* __restrict__ dead_live,
                            uint8_t* __restrict__ dead_bak,
                            size_t dead_bytes,
                            uint8_t* __restrict__ kv_pool_base,
                            K8V4BlockLayoutDev kv_layout,
                            uint32_t hw_page,
                            float* __restrict__ idx_bak,
                            int32_t is_restore) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;

    /* 1. GDN recurrent + conv state (~59 MB/stage): 16-byte coalesced HBM2 streaming copy. */
    if (gdn_live != nullptr && gdn_bak != nullptr && gdn_bytes > 0u) {
        uint8_t* dst = (is_restore != 0) ? gdn_live : gdn_bak;
        const uint8_t* src = (is_restore != 0) ? gdn_bak : gdn_live;
        const size_t n_u4 = gdn_bytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n_u4; i += stride) {
            d4[i] = s4[i];
        }
        const size_t tail_off = n_u4 << 4;
        if (tail_off + tid < gdn_bytes) {
            dst[tail_off + tid] = src[tail_off + tid];
        }
    }

    /* 2. Optional Stage 0 PLE conv1d history (368,640 B, 16-byte aligned). */
    if (ple_live != nullptr && ple_bak != nullptr && ple_bytes > 0u) {
        uint8_t* dst = (is_restore != 0) ? ple_live : ple_bak;
        const uint8_t* src = (is_restore != 0) ? ple_bak : ple_live;
        const size_t n_u4 = ple_bytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n_u4; i += stride) {
            d4[i] = s4[i];
        }
    }

    /* 3. QSA indexer tails & dead-mask vectors (9 KB + 3 KB, 16-byte aligned). */
    if (tails_live != nullptr && tails_bak != nullptr && tails_bytes > 0u) {
        uint8_t* dst = (is_restore != 0) ? tails_live : tails_bak;
        const uint8_t* src = (is_restore != 0) ? tails_bak : tails_live;
        const size_t n_u4 = tails_bytes >> 4;
        if (tid < n_u4) {
            reinterpret_cast<uint4*>(dst)[tid] = reinterpret_cast<const uint4*>(src)[tid];
        }
    }
    if (dead_live != nullptr && dead_bak != nullptr && dead_bytes > 0u) {
        uint8_t* dst = (is_restore != 0) ? dead_live : dead_bak;
        const uint8_t* src = (is_restore != 0) ? dead_bak : dead_live;
        const size_t n_u4 = dead_bytes >> 4;
        if (tid < n_u4) {
            reinterpret_cast<uint4*>(dst)[tid] = reinterpret_cast<const uint4*>(src)[tid];
        }
    }

    /* 4. QSA trailing page `idx_pooled` across all QSA layers on this stage. */
    if (kv_pool_base != nullptr && idx_bak != nullptr &&
        blockIdx.x < kv_layout.qsa_layers && threadIdx.x < kIdxDim) {
        const uint32_t ql = static_cast<uint32_t>(blockIdx.x);
        const int d = static_cast<int>(threadIdx.x);
        float* pool_ptr = reinterpret_cast<float*>(
            kv_pool_base + kv_layout.idx_page_offset_page(hw_page, ql));
        float* bak_ptr = idx_bak + static_cast<size_t>(ql) * kIdxDim;
        if (is_restore != 0) {
            pool_ptr[d] = bak_ptr[d];
        } else {
            bak_ptr[d] = pool_ptr[d];
        }
    }
}

/* Save or restore all QSA layers' `idx_pooled` (512 B/layer) for a single hardware page `hw_page`. */
__global__ void __launch_bounds__(128)
copy_idx_page_all_layers_kernel(uint8_t* __restrict__ kv_pool_base,
                                K8V4BlockLayoutDev layout,
                                uint32_t hw_page,
                                float* __restrict__ backup_buf,
                                int32_t is_restore) {
    const uint32_t ql = static_cast<uint32_t>(blockIdx.x);
    if (ql >= layout.qsa_layers) return;
    const int d = static_cast<int>(threadIdx.x);
    float* pool_ptr = reinterpret_cast<float*>(
        kv_pool_base + layout.idx_page_offset_page(hw_page, ql));
    float* bak_ptr = backup_buf + static_cast<size_t>(ql) * kIdxDim;
    if (is_restore != 0) {
        pool_ptr[d] = bak_ptr[d];
    } else {
        bak_ptr[d] = pool_ptr[d];
    }
}

/* Populate tiny 1-sequence replay metadata directly on GPU (zero host sync). */
__global__ void __launch_bounds__(64)
fill_replay_meta_kernel(uint32_t* __restrict__ seq_offsets,
                        uint32_t* __restrict__ seq_pos,
                        uint16_t* __restrict__ slot_ids,
                        uint32_t* __restrict__ pt_offsets,
                        uint32_t* __restrict__ tok_positions,
                        uint32_t n_keep,
                        uint32_t start_pos,
                        uint16_t slot_id,
                        uint32_t pt_len) {
    const uint32_t i = static_cast<uint32_t>(threadIdx.x);
    if (i == 0u) {
        seq_offsets[0] = 0u;
        seq_offsets[1] = n_keep;
        seq_pos[0] = start_pos;
        slot_ids[0] = slot_id;
        pt_offsets[0] = 0u;
        pt_offsets[1] = pt_len;
    }
    for (uint32_t t = i; t < n_keep; t += 64u) {
        tok_positions[t] = start_pos + t;
    }
}

VegaStatus validate_stage_args(uint32_t expected_stage,
                               const VegaStageContext* ctx,
                               const VegaStageStepParams* params) noexcept {
    if (ctx == nullptr || params == nullptr) return VEGA_ERR_INVALID_ARG;
    if (params->abi_version != VEGART_FFI_ABI_VERSION ||
        params->struct_size != sizeof(VegaStageStepParams) ||
        ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaStageContext)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (params->stage_id != expected_stage || ctx->stage_id != expected_stage) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (params->batch_kind > VEGA_BATCH_MIXED || params->num_decode_seqs > params->num_seqs) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (params->total_tokens == 0u) return VEGA_OK;
    if (params->num_seqs == 0u || params->total_tokens > ctx->max_batch_tokens ||
        params->seq_offsets == nullptr || params->seq_pos == nullptr ||
        params->slot_ids == nullptr || params->page_table == nullptr ||
        params->pt_offsets == nullptr || params->hidden_io == nullptr ||
        ctx->layers == nullptr || ctx->scratch_base == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (expected_stage == 0u && (params->token_ids == nullptr || ctx->tok_emb_w == nullptr)) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (expected_stage == 1u && params->num_output_rows > 0u) {
        if (params->output_row_indices == nullptr || params->logits_out == nullptr ||
            params->logits_stride < ctx->vocab_size) {
            return VEGA_ERR_INVALID_ARG;
        }
        const uint64_t needed = static_cast<uint64_t>(params->num_output_rows) * params->logits_stride;
        if (needed > params->logits_capacity_elems) {
            return VEGA_ERR_INVALID_ARG;
        }
    }
    if (params->num_checkpoints > 0u &&
        (params->checkpoint_seq_indices == nullptr || params->checkpoint_prefix_lens == nullptr ||
         params->checkpoint_gdn_out == nullptr)) {
        return VEGA_ERR_INVALID_ARG;
    }
    /* M16 coalesced prefill: a class no larger than the sweep, and one row segment per sequence partitioning the
     * sweep. A sub-64 class may span more than 63 rows: its row-parallel kernels (mmvq / fdot2 / BF16 mmvf / dot1)
     * give every column the same bits at any column count (`test_coalesced_batch_invariance`), split-K QSA attention
     * and the GDN / indexer kernels work per token or per sequence. */
    if (params->class_tokens != 0u &&
        (params->batch_kind != VEGA_BATCH_PREFILL || params->class_tokens > params->total_tokens)) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (params->num_row_segments > 1u) {
        if (params->batch_kind != VEGA_BATCH_PREFILL || params->row_segment_lens == nullptr ||
            params->num_row_segments != params->num_seqs) {
            return VEGA_ERR_INVALID_ARG;
        }
        uint64_t sum = 0u;
        for (uint32_t i = 0; i < params->num_row_segments; ++i) {
            if (params->row_segment_lens[i] == 0u) return VEGA_ERR_INVALID_ARG;
            sum += params->row_segment_lens[i];
        }
        if (sum != params->total_tokens) return VEGA_ERR_INVALID_ARG;
    }
    return VEGA_OK;
}

VegaStatus execute_stage_forward(uint32_t expected_stage,
                                 const VegaStageContext* ctx,
                                 const VegaStageStepParams* params,
                                 hipStream_t stream) noexcept {
    VegaStatus st = validate_stage_args(expected_stage, ctx, params);
    if (st != VEGA_OK) return st;
    if (params->total_tokens == 0u) return VEGA_OK;

    /* Ensure HIP current device matches this stage (fixed PP=2: Stage 0 = GPU 0, Stage 1 = GPU 1). */
    st = status_from_hip(hipSetDevice(static_cast<int>(expected_stage)));
    if (st != VEGA_OK) return st;

    const int n_tok = static_cast<int>(params->total_tokens);
    /* M16 coalesced prefill: every `n_tok`-dependent kernel choice below is made for a solo sweep of `cls`
     * tokens (the class every member segment shares), and rocBLAS GEMMs run per member segment. */
    const int cls = (params->class_tokens != 0u) ? static_cast<int>(params->class_tokens) : n_tok;
    const PrefillRowScope row_scope(params);
    const int n_embd = static_cast<int>(ctx->n_embd);
    const int hc_dim = kHc * n_embd;
    const int n_q8_per_tok = n_embd / 32;
    const bool strict_causal = (params->flags & VEGA_STEP_FLAG_CAUSAL_IDX_POOLED) != 0u;

    /* Count GDN layers on this stage to compute per-slot GDN stride cleanly. */
    uint32_t stage_gdn_layers = 0u;
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        if (ctx->layers[l].is_qsa == 0u) ++stage_gdn_layers;
    }
    const size_t stage_gdn_bytes = static_cast<size_t>(stage_gdn_layers) * kGdnBytesPerLayer;

    K8V4BlockLayoutDev kv_layout{};
    kv_layout.qsa_layers = ctx->kv_pool.qsa_layers;
    kv_layout.k_row_bytes = ctx->kv_pool.k_row_bytes;
    kv_layout.v_row_bytes = ctx->kv_pool.v_row_bytes;
    kv_layout.idx_page_bytes = ctx->kv_pool.idx_page_bytes;

    ScratchArena arena{reinterpret_cast<uint8_t*>(ctx->scratch_base), 0u, static_cast<size_t>(ctx->scratch_bytes)};

    /* Persistent per-step scratch buffers (live across the layer loop).
     * Zero-copy `r_io = params->hidden_io` eliminates both Stage 0 exit and Stage 1 entry
     * `hipMemcpyAsync(D2D)` nodes so monolithic HIP graphs stay 100% pure compute! */
    auto* r_io = reinterpret_cast<float*>(params->hidden_io);
    auto* x_tmp = arena.alloc<float>(static_cast<size_t>(n_tok) * n_embd);
    auto* sub_out = arena.alloc<float>(static_cast<size_t>(n_tok) * n_embd);
    auto* hc_rs = arena.alloc<float>(static_cast<size_t>(n_tok) * kHc);
    auto* hc_lo = arena.alloc<float>(static_cast<size_t>(n_tok) * kHcLr);
    auto* hc_inj_a = arena.alloc<float>(static_cast<size_t>(n_tok) * kHc);
    auto* hc_inj_f = arena.alloc<float>(static_cast<size_t>(n_tok) * kHc);
    auto* hc_xn = arena.alloc<float>(static_cast<size_t>(16) * hc_dim);
    auto* hc_xn_f16 = arena.alloc<uint16_t>(static_cast<size_t>(16) * hc_dim);
    auto* hc_part = arena.alloc<float>(static_cast<size_t>(10) * 16u * (kHcLr + kHc));
    auto* hc_g_tmp = arena.alloc<float>(static_cast<size_t>(16) * hc_dim);
    auto* hc_lo_f16 = arena.alloc<uint16_t>(static_cast<size_t>(16) * kHcLr);
    auto* x_q8 = arena.alloc<block_q8_1>(static_cast<size_t>(n_tok) * n_q8_per_tok);
    auto* x_f16 = arena.alloc<uint16_t>(static_cast<size_t>(n_tok) * n_embd);
    auto* tok_positions = arena.alloc<uint32_t>(static_cast<size_t>(n_tok));
    auto* seq_of_tok = arena.alloc<uint32_t>(static_cast<size_t>(n_tok));

    if (seq_of_tok == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

    const size_t phase_mark = arena.used;
    const int max_entries = n_tok * kTopKExperts;
    const int max_groups = min(kNExperts, max_entries);
    /* QSA indexer page cap == every page the live L1 pool can hold. A sequence's page table never
     * maps more pages than the pool, so no causal page is ever truncated out of top-k selection,
     * whatever `l1_blocks` is. The `[rows, max_pages_cap]` score scratch is bounded by token tiling
     * (`qsa_score_tile_rows`) instead of by capping pages. */
    const int pool_pages = static_cast<int>(ctx->kv_pool.num_blocks) * kPagesPerBlock;
    const int max_pages_cap = max(1, pool_pages);
    const int qsa_tile_rows = qsa_score_tile_rows(max_pages_cap);

    StagePhaseTimer ptimer;
    ptimer.init(stream, expected_stage, params->batch_kind, n_tok);

    hipLaunchKernelGGL(build_token_meta_kernel,
                       dim3(params->num_seqs),
                       dim3(256),
                       0,
                       stream,
                       params->seq_offsets, params->seq_pos, params->num_seqs,
                       tok_positions, seq_of_tok);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    if (expected_stage == 0u) {
        st = launch_embed_rows(ctx->tok_emb_quant, ctx->tok_emb_w, ctx->tok_emb_row_bytes,
                               params->token_ids, n_tok, n_embd, x_tmp, stream);
        if (st != VEGA_OK) return st;
        if (params->vision_embd != nullptr && params->tok_vision_row != nullptr) {
            hipLaunchKernelGGL(overlay_vision_embeddings_kernel,
                               dim3(static_cast<unsigned>(n_tok)), dim3(256), 0, stream,
                               params->vision_embd, params->tok_vision_row, x_tmp, n_tok, n_embd);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        }
        st = launch_broadcast_streams(x_tmp, r_io, n_tok, n_embd, kHc, stream);
        if (st != VEGA_OK) return st;
    }
    ptimer.mark(ptimer.ms_embed);

    const bool use_prefill_moe = (params->batch_kind != VEGA_BATCH_DECODE) || (n_tok > kMoeDecodeMaxTok);
    const bool use_rocblas_prefill =
        (ctx->rocblas_handle != nullptr) && (params->batch_kind != VEGA_BATCH_DECODE) &&
        (cls >= VEGA_DENSE_PREFILL_MIN_TOKENS);
    const bool use_rocblas_hc = use_rocblas_prefill && (cls >= 96);
    const bool record_replay =
        ((params->flags & VEGA_STEP_FLAG_RECORD_REPLAY) != 0u) && (ctx->replay_max_tokens > 0u);
    /* 2-bank ReplaySSM double-buffering (`param_block_idx & 1`) splits `replay_max_tokens` (64)
     * into two disjoint 32-token banks [0..31] and [32..63] with zero extra VRAM or ABI changes! */
    const uint32_t replay_bank = (params->param_block_idx & 1u);
    const uint32_t replay_half = ctx->replay_max_tokens >> 1;
    const uint32_t replay_base = (replay_bank != 0u && replay_half > 0u) ? replay_half : 0u;
    const uint32_t replay_cap = (replay_base < ctx->replay_max_tokens) ? (ctx->replay_max_tokens - replay_base) : 0u;
    const int replay_n = record_replay ? min(n_tok, static_cast<int>(replay_cap)) : 0;

    bool prev_moe_pending = false;
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        const VegaLayerWeights& lw = ctx->layers[l];

        /* Layer 1 Per-Layer Embedding (PLE): residual update applied BEFORE Layer 1 attn_hc. */
        if (lw.has_ple != 0u && params->ple_staging != nullptr && ctx->ple_slot_hist != nullptr) {
            if (prev_moe_pending) {
                st = launch_add_streams_weighted(r_io, sub_out, hc_inj_f, n_tok, n_embd, kHc, stream);
                if (st != VEGA_OK) return st;
                prev_moe_pending = false;
            }
            ScratchArena ple_arena{arena.ptr, phase_mark, arena.cap};
            auto* ple_key_proj = ple_arena.alloc<float>(static_cast<size_t>(n_tok) * hc_dim);
            auto* ple_buf_a = ple_arena.alloc<float>(static_cast<size_t>(n_tok) * hc_dim);
            const bool zc_ple_replay =
                (replay_n == n_tok && replay_n > 0 && ctx->replay_ple_norm != nullptr);
            auto* ple_buf_b = zc_ple_replay
                ? (reinterpret_cast<float*>(ctx->replay_ple_norm) + static_cast<size_t>(replay_base) * hc_dim)
                : ple_arena.alloc<float>(static_cast<size_t>(n_tok) * hc_dim);
            if (ple_buf_b == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

            st = launch_ple_iq4nl_dequant(reinterpret_cast<const uint8_t*>(params->ple_staging),
                                          static_cast<int64_t>(n_tok) * kPleNHeads, kPleHeadDim,
                                          x_tmp, stream);
            if (st != VEGA_OK) return st;

            if (use_rocblas_prefill) {
                st = launch_f32_to_f16(x_tmp, x_f16, static_cast<int64_t>(n_tok) * n_embd, stream);
                if (st != VEGA_OK) return st;
                st = run_dense_rocblas_f16(ctx->rocblas_handle, ple_arena, lw.ple_key_quant, lw.ple_key_w,
                                           x_f16, ple_key_proj, n_embd, hc_dim, n_tok, stream);
                if (st != VEGA_OK) return st;
                st = run_dense_rocblas_f16(ctx->rocblas_handle, ple_arena, VEGA_QUANT_BF16, lw.ple_val_bf16,
                                           x_f16, sub_out, n_embd, n_embd, n_tok, stream);
                if (st != VEGA_OK) return st;
            } else {
                if (lw.ple_key_quant == VEGA_QUANT_BF16) {
                    /* Fused PLE key_proj (10240) + val_proj (2560) in ONE BF16 MMVF launch (reads x_tmp once!). */
                    st = launch_bf16_mmvf_wave64(x_tmp, n_embd, reinterpret_cast<const uint16_t*>(lw.ple_key_w),
                                                 ple_key_proj, hc_dim, n_embd, hc_dim, n_tok,
                                                 lw.ple_val_bf16, sub_out, n_embd, stream, n_embd);
                    if (st != VEGA_OK) return st;
                } else {
                    st = launch_quantize_q8_1(x_tmp, x_q8, static_cast<int64_t>(n_tok) * n_embd, stream);
                    if (st != VEGA_OK) return st;
                    st = launch_mmvq_wave64(lw.ple_key_quant, lw.ple_key_w, x_q8, ple_key_proj,
                                            n_embd, hc_dim, n_tok, stream);
                    if (st != VEGA_OK) return st;
                    st = launch_bf16_mmvf_wave64(x_tmp, n_embd, lw.ple_val_bf16, sub_out, n_embd,
                                                 n_embd, n_embd, n_tok, nullptr, nullptr, 0, stream);
                    if (st != VEGA_OK) return st;
                }
            }

            st = launch_ple_postops_multiseq(params->num_seqs, n_tok,
                                             params->seq_offsets, params->slot_ids,
                                             reinterpret_cast<float*>(ctx->ple_slot_hist),
                                             ple_key_proj, sub_out, r_io,
                                             lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                                             lw.ple_conv1d_f16, ple_buf_a, ple_buf_b, hc_inj_a,
                                             ctx->rms_eps, stream);
            if (st != VEGA_OK) return st;
            if (!zc_ple_replay && replay_n > 0 && ctx->replay_ple_norm != nullptr) {
                float* dst_ple = reinterpret_cast<float*>(ctx->replay_ple_norm)
                               + static_cast<size_t>(replay_base) * hc_dim;
                st = status_from_hip(hipMemcpyAsync(
                    dst_ple, ple_buf_b,
                    static_cast<size_t>(replay_n) * hc_dim * sizeof(float),
                    hipMemcpyDeviceToDevice, stream));
                if (st != VEGA_OK) return st;
            }
            ptimer.mark(ptimer.ms_ple);
        }

        /* M11: attention-block projections on the MMQ path. Decided before the HC step, which then also writes the
         * exact FP32 `mixed` input that the block-major Q8_1 quantizer reads. */
        const bool layer_qsa = (lw.is_qsa != 0u);
        const MmqMat mmq_m_a = layer_qsa
            ? mmq_mat_of(lw.qsa_q_q6k, lw.qsa_q_quant, lw.qsa_q_w, n_embd, 2 * kQsaNHead * kQsaHeadDim)
            : mmq_mat_of(lw.gdn_qkv_q6k, lw.gdn_qkv_quant, lw.gdn_qkv_w, n_embd, kGdnConvChannels);
        const MmqMat mmq_m_b = layer_qsa
            ? mmq_mat_aos(lw.qsa_k_quant, lw.qsa_k_w, n_embd, kKvElemsPerTok)
            : mmq_mat_of(lw.gdn_gate_q6k, lw.gdn_gate_quant, lw.gdn_gate_w, n_embd, kGdnValueDim);
        const MmqMat mmq_m_c = layer_qsa ? mmq_mat_aos(lw.qsa_v_quant, lw.qsa_v_w, n_embd, kKvElemsPerTok) : MmqMat{};
        const bool mmq_a = mmq_pick(use_rocblas_prefill, mmq_m_a, cls);
        const bool mmq_b = mmq_pick(use_rocblas_prefill, mmq_m_b, cls);
        const bool mmq_c = mmq_pick(use_rocblas_prefill, mmq_m_c, cls);
        const bool mmq_in = mmq_a || mmq_b || mmq_c;

        /* Fused previous-layer MoE inject (`apply_prev`) + atomic-free `Q8_1` epilogue in decode! */
        HcStepArgs attn_hc{};
        attn_hc.r_in = r_io;
        attn_hc.r_out = r_io;
        if (prev_moe_pending) {
            attn_hc.bo_prev = sub_out;
            attn_hc.inj_prev = hc_inj_f;
            attn_hc.apply_prev = 1;
            prev_moe_pending = false;
        } else {
            attn_hc.apply_prev = 0;
        }
        attn_hc.w_norm = lw.attn_hc.w_norm;
        attn_hc.w_down = lw.attn_hc.w_down;
        attn_hc.w_up = lw.attn_hc.w_up;
        attn_hc.w_inject = lw.attn_hc.w_inject;
        attn_hc.rs = hc_rs;
        attn_hc.lo = use_rocblas_hc ? nullptr : hc_lo;
        attn_hc.inject_out = hc_inj_a;
        attn_hc.mixed = (use_rocblas_hc && !mmq_in) ? nullptr : x_tmp;
        attn_hc.q8_mixed = (!use_rocblas_prefill) ? x_q8 : nullptr;
        attn_hc.q8_cnt = nullptr;
        attn_hc.eps = ctx->rms_eps;
        attn_hc.weights_are_f16 = static_cast<int>(lw.attn_hc.weights_are_f16);
        attn_hc.mixed_f16 = use_rocblas_hc ? x_f16 : nullptr;

        if (use_rocblas_hc) {
            st = launch_hc_step_prefill_rocblas(attn_hc, n_tok, ctx->rocblas_handle,
                                                arena.ptr + phase_mark, arena.cap - phase_mark, stream);
        } else {
            st = launch_hc_step_batch(attn_hc, n_tok, hc_xn, hc_part, stream, hc_xn_f16, hc_g_tmp, hc_lo_f16);
        }
        if (st != VEGA_OK) return st;
        if (use_rocblas_prefill && !use_rocblas_hc) {
            st = launch_f32_to_f16(x_tmp, x_f16, static_cast<int64_t>(n_tok) * n_embd, stream);
            if (st != VEGA_OK) return st;
        }
        ptimer.mark(ptimer.ms_attn_hc);

        const bool attn_sub_is_f16 = use_rocblas_prefill && use_rocblas_hc && pf_f16_out_enabled();
        auto* sub_out_f16 = reinterpret_cast<uint16_t*>(sub_out);

        if (layer_qsa) {
            ScratchArena qsa_arena{arena.ptr, phase_mark, arena.cap};
            /* Keep only `qsa_y_f16` (prefill) or `qsa_y_q8` (decode) at the base of `qsa_arena` so
             * all pre-attention temporaries are reclaimed before `qsa_out` projection. */
            uint16_t* qsa_y_f16 = use_rocblas_prefill
                ? qsa_arena.alloc<uint16_t>(static_cast<size_t>(n_tok) * (kQsaNHead * kQsaHeadDim))
                : nullptr;
            block_q8_1* qsa_y_q8 = (!use_rocblas_prefill)
                ? qsa_arena.alloc<block_q8_1>(static_cast<size_t>(n_tok) * (kQsaNHead * kQsaHeadDim / 32))
                : nullptr;
            if ((use_rocblas_prefill && qsa_y_f16 == nullptr) || (!use_rocblas_prefill && qsa_y_q8 == nullptr)) {
                return VEGA_ERR_OUT_OF_MEMORY;
            }
            const size_t qsa_attn_mark = qsa_arena.used;

            {
                ScratchArena qsa_tmp{qsa_arena.ptr, qsa_attn_mark, qsa_arena.cap};
                MmqAct x_act{};
                if (mmq_in) {
                    st = mmq_quantize_into(qsa_tmp, x_tmp, n_embd, n_tok, x_act, stream);
                    if (st != VEGA_OK) return st;
                }
                const bool qsa_qg_is_f16 = use_rocblas_prefill && pf_f16_out_enabled() && !mmq_a;
                uint16_t* qsa_qg_f16 = qsa_qg_is_f16
                    ? qsa_tmp.alloc<uint16_t>(static_cast<size_t>(n_tok) * (2 * kQsaNHead * kQsaHeadDim))
                    : nullptr;
                float* qsa_qg = qsa_qg_is_f16
                    ? nullptr
                    : qsa_tmp.alloc<float>(static_cast<size_t>(n_tok) * (2 * kQsaNHead * kQsaHeadDim));
                auto* qsa_k = qsa_tmp.alloc<float>(static_cast<size_t>(n_tok) * kKvElemsPerTok);
                auto* qsa_v = qsa_tmp.alloc<float>(static_cast<size_t>(n_tok) * kKvElemsPerTok);
                auto* qsa_idx_q = qsa_tmp.alloc<float>(static_cast<size_t>(n_tok) * (kIdxQHeads * kIdxDim));
                const bool zc_idx_k = (replay_n == n_tok && replay_n > 0 && ctx->replay_qsa_idx_k != nullptr);
                float* qsa_idx_k = zc_idx_k
                    ? (reinterpret_cast<float*>(ctx->replay_qsa_idx_k)
                       + (static_cast<size_t>(lw.qsa_local_idx) * ctx->replay_max_tokens + replay_base) * kIdxDim)
                    : qsa_tmp.alloc<float>(static_cast<size_t>(n_tok) * kIdxDim);
                if (qsa_idx_k == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

                if (use_rocblas_prefill) {
                    if (mmq_a) {
                        st = launch_mmq_prefill(mmq_m_a, x_act, qsa_qg, n_tok, stream);
                    } else if (lw.qsa_q_q6k.ql != nullptr) {
                        if (qsa_qg_is_f16) {
                            st = run_planar_q6k_rocblas_f16_to_f16(ctx->rocblas_handle, qsa_tmp, lw.qsa_q_q6k,
                                                                   x_f16, qsa_qg_f16, n_tok, stream);
                        } else {
                            st = run_planar_q6k_rocblas_f16(ctx->rocblas_handle, qsa_tmp, lw.qsa_q_q6k,
                                                            x_f16, qsa_qg, n_tok, stream, false);
                        }
                    } else if (qsa_qg_is_f16) {
                        st = run_dense_rocblas_f16_to_f16(ctx->rocblas_handle, qsa_tmp, lw.qsa_q_quant, lw.qsa_q_w,
                                                          x_f16, qsa_qg_f16, n_embd, 2 * kQsaNHead * kQsaHeadDim, n_tok, stream);
                    } else {
                        st = run_dense_rocblas_f16(ctx->rocblas_handle, qsa_tmp, lw.qsa_q_quant, lw.qsa_q_w,
                                                   x_f16, qsa_qg, n_embd, 2 * kQsaNHead * kQsaHeadDim, n_tok, stream, false);
                    }
                    if (st != VEGA_OK) return st;
                    st = mmq_b ? launch_mmq_prefill(mmq_m_b, x_act, qsa_k, n_tok, stream)
                               : run_dense_rocblas_f16(ctx->rocblas_handle, qsa_tmp, lw.qsa_k_quant, lw.qsa_k_w,
                                                       x_f16, qsa_k, n_embd, kKvElemsPerTok, n_tok, stream, true);
                    if (st != VEGA_OK) return st;
                    st = mmq_c ? launch_mmq_prefill(mmq_m_c, x_act, qsa_v, n_tok, stream)
                               : run_dense_rocblas_f16(ctx->rocblas_handle, qsa_tmp, lw.qsa_v_quant, lw.qsa_v_w,
                                                       x_f16, qsa_v, n_embd, kKvElemsPerTok, n_tok, stream, true);
                    if (st != VEGA_OK) return st;
                    st = run_dense_rocblas_f16(ctx->rocblas_handle, qsa_tmp, VEGA_QUANT_BF16, lw.qsa_idx_q_bf16,
                                               x_f16, qsa_idx_q, n_embd, kIdxQHeads * kIdxDim, n_tok, stream, false);
                    if (st != VEGA_OK) return st;
                    st = run_dense_rocblas_f16(ctx->rocblas_handle, qsa_tmp, VEGA_QUANT_BF16, lw.qsa_idx_k_bf16,
                                               x_f16, qsa_idx_k, n_embd, kIdxDim, n_tok, stream, false);
                    if (st != VEGA_OK) return st;
                } else {
                    /* M10: q + k + v in ONE launch (k/v AoS, q planar when Q6_K). */
                    const MmvqM10Mat qkv_m10[3] = {
                        m10_mat(lw.qsa_q_q6k, lw.qsa_q_quant, lw.qsa_q_w, 2 * kQsaNHead * kQsaHeadDim, qsa_qg),
                        mmvq_m10_mat_aos(lw.qsa_k_quant, lw.qsa_k_w, kKvElemsPerTok, qsa_k),
                        mmvq_m10_mat_aos(lw.qsa_v_quant, lw.qsa_v_w, kKvElemsPerTok, qsa_v)};
                    const bool qsa_m10 = n_tok <= kM10MaxTok && mmvq_m10_mat_ok(qkv_m10[0], n_embd) &&
                                         mmvq_m10_mat_ok(qkv_m10[1], n_embd) && mmvq_m10_mat_ok(qkv_m10[2], n_embd);
                    if (qsa_m10) {
                        st = launch_mmvq_m10_multi(qkv_m10, 3, x_q8, n_tok, stream);
                    } else if (lw.qsa_q_q6k.ql != nullptr) {
                        st = launch_mmvq_planar_q6k(lw.qsa_q_q6k, x_q8, qsa_qg, n_tok, nullptr, 0, stream);
                    } else {
                        st = launch_mmvq_wave64(lw.qsa_q_quant, lw.qsa_q_w, x_q8, qsa_qg,
                                                n_embd, 2 * kQsaNHead * kQsaHeadDim, n_tok, stream);
                    }
                    if (st != VEGA_OK) return st;
                    if (qsa_m10) {
                        /* k / v already written */
                    } else if (lw.qsa_k_quant == VEGA_QUANT_Q6_K && lw.qsa_v_quant == VEGA_QUANT_Q6_K) {
                        st = launch_mmvq_q6k_pair(lw.qsa_k_w, lw.qsa_v_w, x_q8, qsa_k, qsa_v,
                                                  n_embd, kKvElemsPerTok, n_tok, stream);
                        if (st != VEGA_OK) return st;
                    } else {
                        st = launch_mmvq_wave64(lw.qsa_k_quant, lw.qsa_k_w, x_q8, qsa_k,
                                                n_embd, kKvElemsPerTok, n_tok, stream);
                        if (st != VEGA_OK) return st;
                        st = launch_mmvq_wave64(lw.qsa_v_quant, lw.qsa_v_w, x_q8, qsa_v,
                                                n_embd, kKvElemsPerTok, n_tok, stream);
                        if (st != VEGA_OK) return st;
                    }
                    /* Fused QSA idx_q (512 rows) + idx_k (128 rows) in ONE BF16 MMVF launch (reads x_tmp once!). */
                    st = launch_bf16_mmvf_wave64(x_tmp, n_embd, lw.qsa_idx_q_bf16, qsa_idx_q, kIdxQHeads * kIdxDim,
                                                 n_embd, kIdxQHeads * kIdxDim, n_tok,
                                                 lw.qsa_idx_k_bf16, qsa_idx_k, kIdxDim, stream, kIdxDim);
                    if (st != VEGA_OK) return st;
                }
                ptimer.mark(ptimer.ms_attn_proj);

                auto* qsa_q = qsa_tmp.alloc<float>(static_cast<size_t>(n_tok) * (kQsaNHead * kQsaHeadDim));
                auto* qsa_g = qsa_tmp.alloc<float>(static_cast<size_t>(n_tok) * (kQsaNHead * kQsaHeadDim));
                auto* qsa_cells = qsa_tmp.alloc<int32_t>(static_cast<size_t>(n_tok) * kIdxTopKCap);
                auto* qsa_widths = qsa_tmp.alloc<int32_t>(static_cast<size_t>(n_tok));
                /* One token tile of scores at a time (+63 rows: a < 64-row tail merges into the last tile). */
                const int qsa_score_rows = min(n_tok, qsa_tile_rows + 63);
                auto* qsa_scores = qsa_tmp.alloc<float>(static_cast<size_t>(qsa_score_rows) * max_pages_cap);
                if (qsa_scores == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

                /* Fused 1-launch QSA Q/Gate split + Q/K/IdxQ RMSNorm + NeoX / IMRoPE (replaces 10 launches/layer!). */
                hipLaunchKernelGGL(qsa_prep_qki_norm_rope_kernel,
                                   dim3(static_cast<unsigned>(n_tok),
                                        static_cast<unsigned>(kQsaNHead + kQsaNHeadKv + kIdxQHeads)),
                                   dim3(64), 0, stream,
                                   qsa_qg_is_f16 ? nullptr : qsa_qg,
                                   qsa_qg_is_f16 ? qsa_qg_f16 : nullptr,
                                   qsa_q, qsa_g, qsa_k, qsa_idx_q,
                                   lw.qsa_q_norm, lw.qsa_k_norm, lw.qsa_idx_q_norm,
                                   ctx->rope_cos_tab, ctx->rope_sin_tab,
                                   tok_positions, params->tok_mrope_pos, ctx->rms_eps);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;

                /* Fused FWHT256(V) + K8V4 paged KV append (eliminates qsa_v_rot HBM + 6 launches/stage!). */
                hipLaunchKernelGGL(kv_append_k8v4_multiseq_kernel,
                                   dim3(static_cast<unsigned>(n_tok)), dim3(512), 0, stream,
                                   reinterpret_cast<uint8_t*>(ctx->kv_pool.pool_base), kv_layout,
                                   lw.qsa_local_idx, params->page_table, params->pt_offsets,
                                   tok_positions, seq_of_tok, qsa_k, qsa_v, n_tok);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;

                if (ctx->rope_cos_tab != nullptr && ctx->rope_sin_tab != nullptr &&
                    ctx->qsa_idx_tails != nullptr && ctx->qsa_idx_dead != nullptr) {
                    if (!zc_idx_k && replay_n > 0 && ctx->replay_qsa_idx_k != nullptr) {
                        float* dst_ik = reinterpret_cast<float*>(ctx->replay_qsa_idx_k)
                                      + (static_cast<size_t>(lw.qsa_local_idx) * ctx->replay_max_tokens + replay_base) * kIdxDim;
                        st = status_from_hip(hipMemcpyAsync(
                            dst_ik, qsa_idx_k,
                            static_cast<size_t>(replay_n) * kIdxDim * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
                        if (st != VEGA_OK) return st;
                    }
                    if (cls >= 32) {
                        hipLaunchKernelGGL(qsa_indexer_append_parallel_kernel,
                                           dim3(static_cast<unsigned>(n_tok)), dim3(kIdxDim), 0, stream,
                                           reinterpret_cast<uint8_t*>(ctx->kv_pool.pool_base), kv_layout,
                                           lw.qsa_local_idx, params->seq_offsets, seq_of_tok,
                                           tok_positions, params->slot_ids, params->page_table, params->pt_offsets,
                                           qsa_idx_k, lw.qsa_idx_k_norm, ctx->rms_eps,
                                           reinterpret_cast<const float*>(ctx->qsa_idx_tails),
                                           reinterpret_cast<float*>(ctx->qsa_idx_dead),
                                           ctx->rope_cos_tab, ctx->rope_sin_tab, params->tok_idx_mrope_pos);
                        st = status_from_hip(hipGetLastError());
                        if (st != VEGA_OK) return st;
                        hipLaunchKernelGGL(qsa_indexer_tail_update_kernel,
                                           dim3(params->num_seqs), dim3(kIdxDim), 0, stream,
                                           kv_layout.qsa_layers, lw.qsa_local_idx, params->num_seqs,
                                           params->seq_offsets, tok_positions, params->slot_ids,
                                           qsa_idx_k, reinterpret_cast<float*>(ctx->qsa_idx_tails));
                    } else {
                        hipLaunchKernelGGL(qsa_indexer_append_multiseq_kernel,
                                           dim3(params->num_seqs), dim3(kIdxDim), 0, stream,
                                           reinterpret_cast<uint8_t*>(ctx->kv_pool.pool_base), kv_layout,
                                           lw.qsa_local_idx, params->num_seqs, params->seq_offsets,
                                           tok_positions, params->slot_ids, params->page_table, params->pt_offsets,
                                           qsa_idx_k, lw.qsa_idx_k_norm, ctx->rms_eps,
                                           reinterpret_cast<float*>(ctx->qsa_idx_tails),
                                           reinterpret_cast<float*>(ctx->qsa_idx_dead),
                                           ctx->rope_cos_tab, ctx->rope_sin_tab, params->tok_idx_mrope_pos, 0u);
                    }
                    st = status_from_hip(hipGetLastError());
                    if (st != VEGA_OK) return st;
                }

                /* Score + top-k per token tile. Every tile starts on a 64-token boundary and holds
                 * >= 64 tokens (unless the whole step does), so each launch picks the same score
                 * kernel and 64-token grouping as one untiled launch: per-token results are identical.
                 * M16: a coalesced sweep tiles and scores each member segment on its own as a
                 * single-sequence launch, exactly like that member's solo sweep (the single-sequence
                 * tiled scorer and the multi-sequence kernels differ by rel_l2 ~1e-6 on sparse rows). */
                const PrefillRowSegments& qrows = prefill_row_segments();
                const bool seg_score = qrows.count > 1u && qrows.lens != nullptr && qrows.total == n_tok;
                const uint32_t n_score_parts = seg_score ? qrows.count : 1u;
                int part_lo = 0;
                for (uint32_t part = 0; part < n_score_parts; ++part) {
                    const int part_len = seg_score ? static_cast<int>(qrows.lens[part]) : n_tok;
                    const uint32_t part_seqs = seg_score ? 1u : params->num_seqs;
                    for (int t0 = 0; t0 < part_len;) {
                        int t_len = min(qsa_tile_rows, part_len - t0);
                        if (part_len - (t0 + t_len) < 64) t_len = part_len - t0;
                        const size_t ts = static_cast<size_t>(part_lo + t0);
                        st = launch_qsa_score_multiseq(
                            ctx->kv_pool.pool_base, kv_layout, lw.qsa_local_idx,
                            params->page_table, params->pt_offsets, seq_of_tok + ts,
                            qsa_idx_q + ts * (kIdxQHeads * kIdxDim), tok_positions + ts,
                            part_seqs, t_len, max_pages_cap, strict_causal, qsa_scores, stream);
                        if (st != VEGA_OK) return st;

                        st = launch_qsa_topk_split(qsa_scores, tok_positions + ts, t_len, max_pages_cap,
                                                   kIdxTopK, qsa_cells + ts * kIdxTopKCap,
                                                   qsa_widths + ts, nullptr, stream);
                        if (st != VEGA_OK) return st;
                        t0 += t_len;
                    }
                    part_lo += part_len;
                }

                const float attn_scale = 1.0f / sqrtf(static_cast<float>(kQsaHeadDim));
                /* Default: 0-ULP bitwise-invariant `qsa_attn_multiseq_kernel<12>` for `n_tok >= 64`
                 * (reads & dequantizes K/V ONCE across all 12 GQA query heads = 3.0x less KV HBM2!),
                 * and fixed `kQsaSplits = 8` Split-K `qsa_attn_splitk_multiseq_kernel` + fused
                 * merge/FWHT/gate/Q8_1 for ALL `!use_rocblas_prefill` (`n_tok < 64` prefill & all decode!).
                 * Fixed `kQsaSplits = 8` guarantees 0-ULP bitwise batch invariance across `n_tok = 1..63`
                 * (cold prefill tail == radix-cached restore == solo/concurrent decode!) while boosting
                 * long-context CU saturation up to 8x (`48..192+` CTAs) with 0 extra kernel launches! */
                static const bool flash_qsa_enabled = []() {
                    const char* v = std::getenv("VEGART_ENABLE_FLASH_QSA");
                    return v != nullptr && v[0] == '1';
                }();
                static const bool disable_qsa_pf_v3 = []() {
                    const char* v = std::getenv("VEGART_DISABLE_QSA_PF_V3");
                    return v != nullptr && v[0] == '1';
                }();
                static const bool qsa_pf_v_f32 = []() {
                    const char* v = std::getenv("VEGART_QSA_PF_V_F32");
                    return v != nullptr && v[0] == '1';
                }();
                const bool use_splitk_qsa = (!use_rocblas_prefill);
                if (use_splitk_qsa) {
                    constexpr int kQsaSplits = 8;
                    const size_t ml_elems = static_cast<size_t>(n_tok) * kQsaSplits * kQsaNHead;
                    auto* part_acc = qsa_tmp.alloc<float>(ml_elems * kQsaHeadDim);
                    auto* part_m = qsa_tmp.alloc<float>(ml_elems);
                    auto* part_l = qsa_tmp.alloc<float>(ml_elems);
                    if (part_l == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
                    st = launch_qsa_attn_splitk_fused(
                        qsa_q, ctx->kv_pool.pool_base, kv_layout, lw.qsa_local_idx,
                        params->page_table, params->pt_offsets, seq_of_tok,
                        qsa_cells, qsa_widths, qsa_g, n_tok, kIdxTopKCap,
                        attn_scale, kQsaSplits, part_acc, part_m, part_l, qsa_y_q8, stream);
                    if (st != VEGA_OK) return st;
                } else if (!flash_qsa_enabled && !disable_qsa_pf_v3) {
                    /* Zero-shuffle 2D-tiled QSA prefill attention<12> v3 with fused FWHT256 + FP64 Gate + FP16!
                     * M14: Q rows via SGPRs + register-prefetched K groups (bitwise identical, 4 W/SIMD);
                     * `VEGART_QSA_PF_Q_SGPR=0` keeps the M13 LDS-Q kernel. */
                    static const int qsa_pf_q_variant = []() {
                        const char* v = std::getenv("VEGART_QSA_PF_Q_SGPR");
                        return (v != nullptr && v[0] == '0') ? 0 : 1;
                    }();
                    st = launch_qsa_attn_prefill12_v3(qsa_q, qsa_g, ctx->kv_pool.pool_base, kv_layout,
                                                      lw.qsa_local_idx, params->page_table, params->pt_offsets,
                                                      seq_of_tok, qsa_cells, qsa_widths, n_tok, kIdxTopKCap,
                                                      attn_scale, !qsa_pf_v_f32, qsa_y_f16, stream,
                                                      qsa_pf_q_variant);
                    if (st != VEGA_OK) return st;
                } else {
                    auto* qsa_attn = qsa_tmp.alloc<float>(static_cast<size_t>(n_tok) * (kQsaNHead * kQsaHeadDim));
                    if (qsa_attn == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
                    if (flash_qsa_enabled && params->batch_kind != VEGA_BATCH_DECODE && cls >= 32) {
                        st = launch_qsa_flash_grouped_multiseq(
                            qsa_q, ctx->kv_pool.pool_base, kv_layout, lw.qsa_local_idx,
                            params->page_table, params->pt_offsets, seq_of_tok, tok_positions,
                            qsa_cells, qsa_widths, n_tok, kIdxTopKCap, attn_scale, qsa_attn, stream, false);
                    } else if (cls >= VEGA_DENSE_PREFILL_MIN_TOKENS) {
                        hipLaunchKernelGGL(qsa_attn_multiseq_kernel<12>,
                                           dim3(kQsaNHeadKv, static_cast<unsigned>(n_tok)), dim3(256), 0, stream,
                                           qsa_q, reinterpret_cast<const uint8_t*>(ctx->kv_pool.pool_base),
                                           kv_layout, lw.qsa_local_idx, params->page_table, params->pt_offsets,
                                           seq_of_tok, tok_positions, qsa_cells, qsa_widths, kIdxTopKCap,
                                           attn_scale, qsa_attn, 0);
                        st = status_from_hip(hipGetLastError());
                    } else {
                        hipLaunchKernelGGL(qsa_attn_multiseq_kernel<4>,
                                           dim3(kQsaNHeadKv * 3u, static_cast<unsigned>(n_tok)), dim3(256), 0, stream,
                                           qsa_q, reinterpret_cast<const uint8_t*>(ctx->kv_pool.pool_base),
                                           kv_layout, lw.qsa_local_idx, params->page_table, params->pt_offsets,
                                           seq_of_tok, tok_positions, qsa_cells, qsa_widths, kIdxTopKCap,
                                           attn_scale, qsa_attn, 0);
                        st = status_from_hip(hipGetLastError());
                    }
                    if (st != VEGA_OK) return st;

                    st = launch_qsa_fwht256_gate_to_f16(qsa_attn, qsa_g, qsa_y_f16,
                                                        static_cast<int64_t>(n_tok) * kQsaNHead, stream);
                    if (st != VEGA_OK) return st;
                }
                ptimer.mark(ptimer.ms_attn_core);
            }

            ScratchArena qsa_out_arena{qsa_arena.ptr, qsa_attn_mark, qsa_arena.cap};
            if (soa_q80_mmq_pick(use_rocblas_prefill, lw.qsa_out_soa, cls)) {
                st = run_soa_q80_mmq_from_f16(qsa_out_arena, lw.qsa_out_soa, qsa_y_f16,
                                              attn_sub_is_f16 ? static_cast<void*>(sub_out_f16)
                                                              : static_cast<void*>(sub_out),
                                              attn_sub_is_f16, n_tok, stream);
                if (st != VEGA_OK) return st;
            } else if (use_rocblas_prefill) {
                if (attn_sub_is_f16) {
                    if (lw.qsa_out_soa.qs != nullptr) {
                        st = run_soa_q80_rocblas_f16_to_f16(ctx->rocblas_handle, qsa_out_arena, lw.qsa_out_soa,
                                                            qsa_y_f16, sub_out_f16, n_tok, stream);
                    } else {
                        st = run_dense_rocblas_f16_to_f16(ctx->rocblas_handle, qsa_out_arena, VEGA_QUANT_Q8_0,
                                                          lw.qsa_out_w, qsa_y_f16, sub_out_f16,
                                                          kQsaNHead * kQsaHeadDim, n_embd, n_tok, stream);
                    }
                } else {
                    if (lw.qsa_out_soa.qs != nullptr) {
                        st = run_soa_q80_rocblas_f16(ctx->rocblas_handle, qsa_out_arena, lw.qsa_out_soa,
                                                     qsa_y_f16, sub_out, n_tok, stream);
                    } else {
                        st = run_dense_rocblas_f16(ctx->rocblas_handle, qsa_out_arena, VEGA_QUANT_Q8_0, lw.qsa_out_w,
                                                   qsa_y_f16, sub_out, kQsaNHead * kQsaHeadDim, n_embd, n_tok, stream);
                    }
                }
                if (st != VEGA_OK) return st;
            } else {
                if (lw.qsa_out_soa.qs != nullptr) {
                    st = (n_tok <= kM10MaxTok)
                             ? launch_mmvq_soa_q80_impl(kMmvqM10SoaVariant, lw.qsa_out_soa, qsa_y_q8, sub_out, n_tok,
                                                        stream)
                             : launch_mmvq_soa_q80(lw.qsa_out_soa, qsa_y_q8, sub_out, n_tok, stream);
                } else {
                    st = launch_mmvq_wave64(VEGA_QUANT_Q8_0, lw.qsa_out_w, qsa_y_q8, sub_out,
                                            kQsaNHead * kQsaHeadDim, n_embd, n_tok, stream);
                }
                if (st != VEGA_OK) return st;
            }
            ptimer.mark(ptimer.ms_attn_out);
        } else {
            ScratchArena gdn_arena{arena.ptr, phase_mark, arena.cap};
            auto* gdn_y = gdn_arena.alloc<float>(static_cast<size_t>(n_tok) * kGdnValueDim);
            uint16_t* gdn_y_f16 = use_rocblas_prefill
                ? gdn_arena.alloc<uint16_t>(static_cast<size_t>(n_tok) * kGdnValueDim)
                : nullptr;
            block_q8_1* gdn_y_q8 = (!use_rocblas_prefill)
                ? gdn_arena.alloc<block_q8_1>(static_cast<size_t>(n_tok) * (kGdnValueDim / 32))
                : nullptr;
            if (gdn_y == nullptr || (use_rocblas_prefill && gdn_y_f16 == nullptr) ||
                (!use_rocblas_prefill && gdn_y_q8 == nullptr)) {
                return VEGA_ERR_OUT_OF_MEMORY;
            }
            const size_t gdn_y_mark = gdn_arena.used;

            {
                ScratchArena gdn_tmp{gdn_arena.ptr, gdn_y_mark, gdn_arena.cap};
                const bool gdn_z_is_f16 = use_rocblas_prefill && pf_f16_out_enabled() && !mmq_b;
                uint16_t* gdn_z_f16 = gdn_z_is_f16
                    ? gdn_tmp.alloc<uint16_t>(static_cast<size_t>(n_tok) * kGdnValueDim)
                    : nullptr;
                float* gdn_z = gdn_z_is_f16
                    ? nullptr
                    : gdn_tmp.alloc<float>(static_cast<size_t>(n_tok) * kGdnValueDim);
                auto* gdn_hbuf = gdn_tmp.alloc<float>(static_cast<size_t>(n_tok) * kGdnConvChannels);
                const bool zc_gdn_replay = (replay_n == n_tok && replay_n > 0 &&
                                            ctx->replay_gdn_qkv != nullptr &&
                                            ctx->replay_gdn_gate != nullptr &&
                                            ctx->replay_gdn_beta != nullptr);
                const size_t gdn_r_off = static_cast<size_t>(lw.gdn_local_idx) * ctx->replay_max_tokens + replay_base;
                float* gdn_gate = zc_gdn_replay
                    ? (reinterpret_cast<float*>(ctx->replay_gdn_gate) + gdn_r_off * kGdnHV)
                    : gdn_tmp.alloc<float>(static_cast<size_t>(n_tok) * kGdnHV);
                float* gdn_beta = zc_gdn_replay
                    ? (reinterpret_cast<float*>(ctx->replay_gdn_beta) + gdn_r_off * kGdnHV)
                    : gdn_tmp.alloc<float>(static_cast<size_t>(n_tok) * kGdnHV);
                if ((gdn_z_is_f16 ? (gdn_z_f16 == nullptr) : (gdn_z == nullptr)) ||
                    gdn_hbuf == nullptr || gdn_gate == nullptr || gdn_beta == nullptr) {
                    return VEGA_ERR_OUT_OF_MEMORY;
                }
                const size_t qkv_reclaim_mark = gdn_tmp.used;

                {
                    ScratchArena qkv_arena{gdn_tmp.ptr, qkv_reclaim_mark, gdn_tmp.cap};
                    const bool gdn_qkv_is_f16 = use_rocblas_prefill && pf_f16_out_enabled() && !zc_gdn_replay &&
                                                (replay_n == 0) && (cls >= 32) && !mmq_a;
                    uint16_t* qkv_buf_f16 = gdn_qkv_is_f16
                        ? qkv_arena.alloc<uint16_t>(static_cast<size_t>(n_tok) * kGdnConvChannels)
                        : nullptr;
                    float* qkv_buf = gdn_qkv_is_f16
                        ? nullptr
                        : (zc_gdn_replay
                               ? (reinterpret_cast<float*>(ctx->replay_gdn_qkv) + gdn_r_off * kGdnConvChannels)
                               : qkv_arena.alloc<float>(static_cast<size_t>(n_tok) * kGdnConvChannels));
                    if (gdn_qkv_is_f16 ? (qkv_buf_f16 == nullptr) : (qkv_buf == nullptr)) {
                        return VEGA_ERR_OUT_OF_MEMORY;
                    }

                    MmqAct x_act{};
                    if (mmq_in) {
                        st = mmq_quantize_into(qkv_arena, x_tmp, n_embd, n_tok, x_act, stream);
                        if (st != VEGA_OK) return st;
                    }
                    if (use_rocblas_prefill) {
                        if (mmq_a) {
                            st = launch_mmq_prefill(mmq_m_a, x_act, qkv_buf, n_tok, stream);
                        } else if (gdn_qkv_is_f16) {
                            if (lw.gdn_qkv_q6k.ql != nullptr) {
                                st = run_planar_q6k_rocblas_f16_to_f16(ctx->rocblas_handle, qkv_arena, lw.gdn_qkv_q6k,
                                                                       x_f16, qkv_buf_f16, n_tok, stream);
                            } else {
                                st = run_dense_rocblas_f16_to_f16(ctx->rocblas_handle, qkv_arena, lw.gdn_qkv_quant,
                                                                  lw.gdn_qkv_w, x_f16, qkv_buf_f16, n_embd,
                                                                  kGdnConvChannels, n_tok, stream);
                            }
                        } else {
                            if (lw.gdn_qkv_q6k.ql != nullptr) {
                                st = run_planar_q6k_rocblas_f16(ctx->rocblas_handle, qkv_arena, lw.gdn_qkv_q6k,
                                                                x_f16, qkv_buf, n_tok, stream);
                            } else {
                                st = run_dense_rocblas_f16(ctx->rocblas_handle, qkv_arena, lw.gdn_qkv_quant,
                                                           lw.gdn_qkv_w, x_f16, qkv_buf, n_embd,
                                                           kGdnConvChannels, n_tok, stream);
                            }
                        }
                        if (st != VEGA_OK) return st;
                        if (mmq_b) {
                            st = launch_mmq_prefill(mmq_m_b, x_act, gdn_z, n_tok, stream);
                        } else if (gdn_z_is_f16) {
                            if (lw.gdn_gate_q6k.ql != nullptr) {
                                st = run_planar_q6k_rocblas_f16_to_f16(ctx->rocblas_handle, qkv_arena, lw.gdn_gate_q6k,
                                                                       x_f16, gdn_z_f16, n_tok, stream);
                            } else {
                                st = run_dense_rocblas_f16_to_f16(ctx->rocblas_handle, qkv_arena, lw.gdn_gate_quant,
                                                                  lw.gdn_gate_w, x_f16, gdn_z_f16, n_embd,
                                                                  kGdnValueDim, n_tok, stream);
                            }
                        } else {
                            if (lw.gdn_gate_q6k.ql != nullptr) {
                                st = run_planar_q6k_rocblas_f16(ctx->rocblas_handle, qkv_arena, lw.gdn_gate_q6k,
                                                                x_f16, gdn_z, n_tok, stream);
                            } else {
                                st = run_dense_rocblas_f16(ctx->rocblas_handle, qkv_arena, lw.gdn_gate_quant,
                                                           lw.gdn_gate_w, x_f16, gdn_z, n_embd,
                                                           kGdnValueDim, n_tok, stream);
                            }
                        }
                        if (st != VEGA_OK) return st;
                    } else {
                        /* M10: qkv + z in ONE launch. Both-planar-Q6_K pairs keep the legacy planar pair kernel at
                         * 1..4 tokens, where it is faster. */
                        const MmvqM10Mat gdn_m10[2] = {
                            m10_mat(lw.gdn_qkv_q6k, lw.gdn_qkv_quant, lw.gdn_qkv_w, kGdnConvChannels, qkv_buf),
                            m10_mat(lw.gdn_gate_q6k, lw.gdn_gate_quant, lw.gdn_gate_w, kGdnValueDim, gdn_z)};
                        const bool both_planar = lw.gdn_qkv_q6k.ql != nullptr && lw.gdn_gate_q6k.ql != nullptr;
                        if (n_tok <= kM10MaxTok && (!both_planar || n_tok > 4) &&
                            mmvq_m10_mat_ok(gdn_m10[0], n_embd) && mmvq_m10_mat_ok(gdn_m10[1], n_embd)) {
                            st = launch_mmvq_m10_multi(gdn_m10, 2, x_q8, n_tok, stream);
                            if (st != VEGA_OK) return st;
                        } else if (both_planar) {
                            st = launch_mmvq_planar_q6k_pair(lw.gdn_qkv_q6k, lw.gdn_gate_q6k, x_q8,
                                                             qkv_buf, gdn_z, n_tok, stream);
                            if (st != VEGA_OK) return st;
                        } else {
                            if (lw.gdn_qkv_q6k.ql != nullptr) {
                                st = launch_mmvq_planar_q6k(lw.gdn_qkv_q6k, x_q8, qkv_buf, n_tok, nullptr, 0, stream);
                            } else {
                                st = launch_mmvq_wave64(lw.gdn_qkv_quant, lw.gdn_qkv_w, x_q8, qkv_buf,
                                                        n_embd, kGdnConvChannels, n_tok, stream);
                            }
                            if (st != VEGA_OK) return st;
                            if (lw.gdn_gate_q6k.ql != nullptr) {
                                st = launch_mmvq_planar_q6k(lw.gdn_gate_q6k, x_q8, gdn_z, n_tok, nullptr, 0, stream);
                            } else {
                                st = launch_mmvq_wave64(lw.gdn_gate_quant, lw.gdn_gate_w, x_q8, gdn_z,
                                                        n_embd, kGdnValueDim, n_tok, stream);
                            }
                            if (st != VEGA_OK) return st;
                        }
                    }
                    ptimer.mark(ptimer.ms_attn_proj);

                    if (use_rocblas_prefill) {
                        ScratchArena ab_arena{qkv_arena.ptr, qkv_arena.used, qkv_arena.cap};
                        auto* w_ab_f16 = ab_arena.alloc<uint16_t>(static_cast<size_t>(2 * kGdnHV) * n_embd);
                        auto* ab_f32 = ab_arena.alloc<float>(static_cast<size_t>(n_tok) * (2 * kGdnHV));
                        if (ab_f32 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
                        st = launch_dequant_to_f16(VEGA_QUANT_BF16, lw.gdn_alpha_bf16,
                                                   static_cast<int64_t>(n_embd) * 2, kGdnHV, n_embd, w_ab_f16, stream);
                        if (st != VEGA_OK) return st;
                        st = launch_dequant_to_f16(VEGA_QUANT_BF16, lw.gdn_beta_bf16,
                                                   static_cast<int64_t>(n_embd) * 2, kGdnHV, n_embd,
                                                   w_ab_f16 + static_cast<size_t>(kGdnHV) * n_embd, stream);
                        if (st != VEGA_OK) return st;
                        st = launch_rocblas_f16_gemm(ctx->rocblas_handle, w_ab_f16, x_f16, ab_f32, false,
                                                     2 * kGdnHV, n_embd, n_tok, 2 * kGdnHV, stream);
                        if (st != VEGA_OK) return st;
                        st = launch_gdn_ab_postop_f32(ab_f32, lw.gdn_dt_bias, lw.gdn_ssm_a,
                                                      gdn_gate, gdn_beta, kGdnHV, n_tok, stream);
                    } else {
                        st = launch_gdn_ab_batch(x_tmp, lw.gdn_alpha_bf16, lw.gdn_beta_bf16,
                                                 lw.gdn_dt_bias, lw.gdn_ssm_a, gdn_gate, gdn_beta,
                                                 n_embd, kGdnHV, n_tok, stream);
                    }
                    if (st != VEGA_OK) return st;

                    if (!zc_gdn_replay && replay_n > 0 && ctx->replay_gdn_qkv != nullptr &&
                        ctx->replay_gdn_gate != nullptr && ctx->replay_gdn_beta != nullptr) {
                        float* dst_qkv = reinterpret_cast<float*>(ctx->replay_gdn_qkv) + gdn_r_off * kGdnConvChannels;
                        float* dst_gate = reinterpret_cast<float*>(ctx->replay_gdn_gate) + gdn_r_off * kGdnHV;
                        float* dst_beta = reinterpret_cast<float*>(ctx->replay_gdn_beta) + gdn_r_off * kGdnHV;
                        st = status_from_hip(hipMemcpyAsync(
                            dst_qkv, qkv_buf, static_cast<size_t>(replay_n) * kGdnConvChannels * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
                        if (st != VEGA_OK) return st;
                        st = status_from_hip(hipMemcpyAsync(
                            dst_gate, gdn_gate, static_cast<size_t>(replay_n) * kGdnHV * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
                        if (st != VEGA_OK) return st;
                        st = status_from_hip(hipMemcpyAsync(
                            dst_beta, gdn_beta, static_cast<size_t>(replay_n) * kGdnHV * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
                        if (st != VEGA_OK) return st;
                    }

                    if (cls >= 32) {
                        if (gdn_qkv_is_f16) {
                            hipLaunchKernelGGL((gdn_conv_l2_parallel_kernel<true>),
                                               dim3(static_cast<unsigned>(kGdnConvChannels / kGdnS), static_cast<unsigned>(n_tok)),
                                               dim3(kGdnS), 0, stream,
                                               reinterpret_cast<const uint8_t*>(ctx->gdn_slot_states),
                                               stage_gdn_bytes, lw.gdn_local_idx, params->seq_offsets,
                                               seq_of_tok, params->slot_ids, reinterpret_cast<const void*>(qkv_buf_f16),
                                               lw.gdn_conv1d_w, gdn_hbuf, ctx->rms_eps);
                            st = status_from_hip(hipGetLastError());
                            if (st != VEGA_OK) return st;
                            hipLaunchKernelGGL((gdn_conv_hist_update_kernel<true>),
                                               dim3(static_cast<unsigned>(kGdnConvChannels / kGdnS), params->num_seqs),
                                               dim3(kGdnS), 0, stream,
                                               reinterpret_cast<uint8_t*>(ctx->gdn_slot_states),
                                               stage_gdn_bytes, lw.gdn_local_idx, params->seq_offsets,
                                               params->slot_ids, reinterpret_cast<const void*>(qkv_buf_f16));
                        } else {
                            hipLaunchKernelGGL((gdn_conv_l2_parallel_kernel<false>),
                                               dim3(static_cast<unsigned>(kGdnConvChannels / kGdnS), static_cast<unsigned>(n_tok)),
                                               dim3(kGdnS), 0, stream,
                                               reinterpret_cast<const uint8_t*>(ctx->gdn_slot_states),
                                               stage_gdn_bytes, lw.gdn_local_idx, params->seq_offsets,
                                               seq_of_tok, params->slot_ids, reinterpret_cast<const void*>(qkv_buf),
                                               lw.gdn_conv1d_w, gdn_hbuf, ctx->rms_eps);
                            st = status_from_hip(hipGetLastError());
                            if (st != VEGA_OK) return st;
                            hipLaunchKernelGGL((gdn_conv_hist_update_kernel<false>),
                                               dim3(static_cast<unsigned>(kGdnConvChannels / kGdnS), params->num_seqs),
                                               dim3(kGdnS), 0, stream,
                                               reinterpret_cast<uint8_t*>(ctx->gdn_slot_states),
                                               stage_gdn_bytes, lw.gdn_local_idx, params->seq_offsets,
                                               params->slot_ids, reinterpret_cast<const void*>(qkv_buf));
                        }
                    } else {
                        hipLaunchKernelGGL(gdn_conv_l2_multiseq_kernel,
                                           dim3(static_cast<unsigned>(kGdnConvChannels / kGdnS), params->num_seqs),
                                           dim3(kGdnS), 0, stream,
                                           reinterpret_cast<uint8_t*>(ctx->gdn_slot_states),
                                           stage_gdn_bytes, lw.gdn_local_idx, params->seq_offsets,
                                           params->slot_ids, qkv_buf, lw.gdn_conv1d_w, gdn_hbuf, ctx->rms_eps);
                    }
                    st = status_from_hip(hipGetLastError());
                    if (st != VEGA_OK) return st;
                }

                /* Default prefill recurrence: barrier-free 1-wave64 LDS-tiled `gdn_rec_bf_8x8_t8lds_kernel`
                 * (`1.255 ms/layer` at T=768 = 1.82x faster than `gdn_rec_multiseq_kernel`, 0 BIT DIFFS, 0 B spill!). */
                static const bool gdn_wy_enabled = []() {
                    const char* v = std::getenv("VEGART_ENABLE_GDN_WY");
                    return v != nullptr && v[0] == '1';
                }();
                static const bool disable_gdn_bf_pf = []() {
                    const char* v = std::getenv("VEGART_DISABLE_GDN_BF_PF");
                    return v != nullptr && v[0] == '1';
                }();
                if (gdn_wy_enabled && params->batch_kind != VEGA_BATCH_DECODE &&
                    cls >= VEGA_DENSE_PREFILL_MIN_TOKENS) {
                    st = launch_gdn_chunked_wy_multiseq(
                        reinterpret_cast<uint8_t*>(ctx->gdn_slot_states),
                        stage_gdn_bytes, lw.gdn_local_idx, params->num_seqs, n_tok,
                        params->seq_offsets, params->slot_ids, gdn_hbuf, gdn_gate, gdn_beta, gdn_y,
                        gdn_tmp.ptr + qkv_reclaim_mark, gdn_tmp.cap - qkv_reclaim_mark, stream);
                } else if (!disable_gdn_bf_pf && params->batch_kind != VEGA_BATCH_DECODE && cls >= 32) {
                    hipLaunchKernelGGL(gdn_rec_bf_8x8_t8lds_kernel,
                                       dim3(static_cast<unsigned>(kGdnHV), params->num_seqs, 4u),
                                       dim3(256), 0, stream,
                                       reinterpret_cast<uint8_t*>(ctx->gdn_slot_states),
                                       stage_gdn_bytes, lw.gdn_local_idx, params->seq_offsets,
                                       params->slot_ids, gdn_hbuf, gdn_gate, gdn_beta, gdn_y);
                    st = status_from_hip(hipGetLastError());
                } else {
                    /* Decode / short chunks: M9 `gdn_rec_dec_kernel<4>` from 2 tokens (`m9_gdn_rec_impl`), else legacy. */
                    st = launch_gdn_rec_multiseq_impl(m9_gdn_rec_impl(n_tok, params->num_seqs, true), true,
                                                      reinterpret_cast<uint8_t*>(ctx->gdn_slot_states),
                                                      stage_gdn_bytes, lw.gdn_local_idx, params->num_seqs,
                                                      params->seq_offsets, params->slot_ids, gdn_hbuf, gdn_gate,
                                                      gdn_beta, gdn_y, stream);
                }
                if (st != VEGA_OK) return st;

                if (use_rocblas_prefill) {
                    if (gdn_z_is_f16) {
                        st = launch_gdn_out_norm_z_f16_to_f16(gdn_z_f16, lw.gdn_ssm_norm, ctx->rms_eps, gdn_y,
                                                              gdn_y_f16, static_cast<int64_t>(n_tok) * kGdnHV, stream);
                    } else {
                        st = launch_gdn_out_norm_to_f16(gdn_z, lw.gdn_ssm_norm, ctx->rms_eps, gdn_y, gdn_y_f16,
                                                        static_cast<int64_t>(n_tok) * kGdnHV, stream);
                    }
                } else {
                    st = launch_gdn_out_norm_to_q8_1(gdn_z, lw.gdn_ssm_norm, ctx->rms_eps, gdn_y, gdn_y_q8,
                                                     static_cast<int64_t>(n_tok) * kGdnHV, stream);
                }
                if (st != VEGA_OK) return st;
                ptimer.mark(ptimer.ms_attn_core);
            }

            ScratchArena gdn_out_arena{gdn_arena.ptr, gdn_y_mark, gdn_arena.cap};
            if (soa_q80_mmq_pick(use_rocblas_prefill, lw.gdn_out_soa, cls)) {
                st = run_soa_q80_mmq_from_f16(gdn_out_arena, lw.gdn_out_soa, gdn_y_f16,
                                              attn_sub_is_f16 ? static_cast<void*>(sub_out_f16)
                                                              : static_cast<void*>(sub_out),
                                              attn_sub_is_f16, n_tok, stream);
                if (st != VEGA_OK) return st;
            } else if (use_rocblas_prefill) {
                if (attn_sub_is_f16) {
                    if (lw.gdn_out_soa.qs != nullptr) {
                        st = run_soa_q80_rocblas_f16_to_f16(ctx->rocblas_handle, gdn_out_arena, lw.gdn_out_soa,
                                                            gdn_y_f16, sub_out_f16, n_tok, stream);
                    } else {
                        st = run_dense_rocblas_f16_to_f16(ctx->rocblas_handle, gdn_out_arena, VEGA_QUANT_Q8_0,
                                                          lw.gdn_out_w, gdn_y_f16, sub_out_f16,
                                                          kGdnValueDim, n_embd, n_tok, stream);
                    }
                } else {
                    if (lw.gdn_out_soa.qs != nullptr) {
                        st = run_soa_q80_rocblas_f16(ctx->rocblas_handle, gdn_out_arena, lw.gdn_out_soa,
                                                     gdn_y_f16, sub_out, n_tok, stream);
                    } else {
                        st = run_dense_rocblas_f16(ctx->rocblas_handle, gdn_out_arena, VEGA_QUANT_Q8_0, lw.gdn_out_w,
                                                   gdn_y_f16, sub_out, kGdnValueDim, n_embd, n_tok, stream);
                    }
                }
                if (st != VEGA_OK) return st;
            } else {
                if (lw.gdn_out_soa.qs != nullptr) {
                    st = (n_tok <= kM10MaxTok)
                             ? launch_mmvq_soa_q80_impl(kMmvqM10SoaVariant, lw.gdn_out_soa, gdn_y_q8, sub_out, n_tok,
                                                        stream)
                             : launch_mmvq_soa_q80(lw.gdn_out_soa, gdn_y_q8, sub_out, n_tok, stream);
                } else {
                    st = launch_mmvq_wave64(VEGA_QUANT_Q8_0, lw.gdn_out_w, gdn_y_q8, sub_out,
                                            kGdnValueDim, n_embd, n_tok, stream);
                }
                if (st != VEGA_OK) return st;
            }
            ptimer.mark(ptimer.ms_attn_out);
        }

        HcStepArgs moe_hc{};
        moe_hc.r_in = r_io;
        moe_hc.r_out = r_io;
        moe_hc.bo_prev = attn_sub_is_f16 ? nullptr : sub_out;
        moe_hc.bo_prev_f16 = attn_sub_is_f16 ? sub_out_f16 : nullptr;
        moe_hc.inj_prev = hc_inj_a;
        moe_hc.w_norm = lw.moe_hc.w_norm;
        moe_hc.w_down = lw.moe_hc.w_down;
        moe_hc.w_up = lw.moe_hc.w_up;
        moe_hc.w_inject = lw.moe_hc.w_inject;
        moe_hc.rs = hc_rs;
        moe_hc.lo = use_rocblas_hc ? nullptr : hc_lo;
        moe_hc.inject_out = hc_inj_f;
        moe_hc.mixed = (use_rocblas_hc && use_prefill_moe) ? nullptr : x_tmp;
        moe_hc.q8_mixed = (!use_rocblas_prefill && !use_prefill_moe) ? x_q8 : nullptr;
        moe_hc.q8_cnt = nullptr;
        moe_hc.eps = ctx->rms_eps;
        moe_hc.apply_prev = 1;
        moe_hc.weights_are_f16 = static_cast<int>(lw.moe_hc.weights_are_f16);
        moe_hc.mixed_f16 = use_rocblas_hc ? x_f16 : nullptr;
        moe_hc.q8_f32scale = (use_rocblas_hc && use_prefill_moe) ? x_q8 : nullptr;

        if (use_rocblas_hc) {
            st = launch_hc_step_prefill_rocblas(moe_hc, n_tok, ctx->rocblas_handle,
                                                arena.ptr + phase_mark, arena.cap - phase_mark, stream);
        } else {
            st = launch_hc_step_batch(moe_hc, n_tok, hc_xn, hc_part, stream, hc_xn_f16, hc_g_tmp, hc_lo_f16);
        }
        if (st != VEGA_OK) return st;
        ptimer.mark(ptimer.ms_moe_hc);

        {
            ScratchArena moe_arena{arena.ptr, phase_mark, arena.cap};
            auto* router_logits = moe_arena.alloc<float>(static_cast<size_t>(n_tok) * kNExperts);
            auto* shexp_gate = moe_arena.alloc<float>(static_cast<size_t>(n_tok));
            auto* topk_ids = moe_arena.alloc<int32_t>(static_cast<size_t>(max_entries));
            auto* topk_w = moe_arena.alloc<float>(static_cast<size_t>(max_entries));
            auto* grp_ptr = moe_arena.alloc<uint64_t>(static_cast<size_t>(kNExperts));
            auto* grp_start = moe_arena.alloc<int32_t>(static_cast<size_t>(kNExperts + 1));
            auto* n_groups = moe_arena.alloc<int32_t>(1);
            auto* ent_tok = moe_arena.alloc<int32_t>(static_cast<size_t>(max_entries));
            auto* ent_dst = moe_arena.alloc<int32_t>(static_cast<size_t>(max_entries));
            auto* tile_off = moe_arena.alloc<int32_t>(static_cast<size_t>(kNExperts + 1));
            auto* hq_scratch = moe_arena.alloc<block_q8_1>(static_cast<size_t>(max_entries) * (kNFf / 32));
            auto* moe_out = moe_arena.alloc<float>(static_cast<size_t>(max_entries) * n_embd);
            auto* shexp_g = moe_arena.alloc<float>(static_cast<size_t>(n_tok) * kNFf);
            auto* shexp_u = moe_arena.alloc<float>(static_cast<size_t>(n_tok) * kNFf);
            auto* shexp_hq = moe_arena.alloc<block_q8_1>(static_cast<size_t>(n_tok) * (kNFf / 32));
            auto* shexp_out = moe_arena.alloc<float>(static_cast<size_t>(n_tok) * n_embd);
            if (shexp_out == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

            if (use_rocblas_prefill) {
                if (!use_rocblas_hc) {
                    st = launch_f32_to_f16(x_tmp, x_f16, static_cast<int64_t>(n_tok) * n_embd, stream);
                    if (st != VEGA_OK) return st;
                }
                st = run_dense_rocblas_f16(ctx->rocblas_handle, moe_arena, VEGA_QUANT_BF16, lw.moe.router_bf16,
                                           x_f16, router_logits, n_embd, static_cast<int>(lw.moe.n_experts),
                                           n_tok, stream, false);
                if (st != VEGA_OK) return st;
                if (lw.moe.shexp_gate_bf16 != nullptr) {
                    if (use_rocblas_hc && use_prefill_moe) {
                        st = launch_bf16_dot1_f16_batch(x_f16, lw.moe.shexp_gate_bf16, shexp_gate,
                                                        n_embd, n_tok, stream);
                    } else {
                        st = launch_bf16_dot1_batch(x_tmp, lw.moe.shexp_gate_bf16, shexp_gate,
                                                    n_embd, n_tok, stream);
                    }
                    if (st != VEGA_OK) return st;
                }
            } else {
                st = launch_bf16_mmvf_wave64(x_tmp, n_embd, lw.moe.router_bf16, router_logits, kNExperts,
                                             n_embd, static_cast<int>(lw.moe.n_experts), n_tok,
                                             lw.moe.shexp_gate_bf16, shexp_gate, 1, stream);
                if (st != VEGA_OK) return st;
            }

            st = launch_router_top10_and_group(router_logits, n_tok, static_cast<int>(lw.moe.n_experts),
                                               static_cast<int>(lw.moe.top_k), lw.moe.expert_ptrs,
                                               topk_ids, topk_w,
                                               grp_ptr, grp_start, n_groups, ent_tok, ent_dst, stream);
            if (st != VEGA_OK) return st;
            ptimer.mark(ptimer.ms_router);

            if (!use_prefill_moe) {
                /* `x_q8` was already quantized directly inside `moe_hc` (atomic-free fused Q8_1)! */
                st = launch_moe_decode_mode12(lw.moe.gu_quant_type, lw.moe.down_quant_type,
                                              grp_ptr, grp_start, n_groups, ent_tok, ent_dst,
                                              x_q8, hq_scratch, moe_out,
                                              n_embd, static_cast<int>(lw.moe.n_ff),
                                              lw.moe.gu_row_bytes, lw.moe.down_row_bytes,
                                              lw.moe.up_offset, lw.moe.down_offset,
                                              n_tok, max_groups, stream);
            } else {
                if (!use_rocblas_hc) {
                    st = launch_quantize_q8_1_f32scale(x_tmp, x_q8, static_cast<int64_t>(n_tok) * n_embd, stream);
                    if (st != VEGA_OK) return st;
                }
                st = launch_moe_prefill_i8w2(lw.moe.gu_quant_type, lw.moe.down_quant_type,
                                             grp_ptr, grp_start, n_groups, ent_tok, ent_dst,
                                             x_q8, hq_scratch, moe_out, tile_off,
                                             n_tok * static_cast<int>(lw.moe.top_k), max_groups,
                                             n_embd, static_cast<int>(lw.moe.n_ff),
                                             lw.moe.gu_row_bytes, lw.moe.down_row_bytes,
                                             lw.moe.up_offset, lw.moe.down_offset, stream);
            }
            if (st != VEGA_OK) return st;
            ptimer.mark(ptimer.ms_moe_routed);

            const float* shexp_ptr = nullptr;
            const uint16_t* shexp_f16_ptr = nullptr;
            bool moe_combined = false;
            if ((lw.moe.shexp_gate_w != nullptr || lw.moe.shexp_gate_q6k.ql != nullptr) &&
                (lw.moe.shexp_up_w != nullptr || lw.moe.shexp_up_q6k.ql != nullptr) &&
                (lw.moe.shexp_down_w != nullptr || lw.moe.shexp_down_soa.qs != nullptr)) {
                if (use_rocblas_prefill) {
                    /* `x_f16` was already converted from `x_tmp` right before the router projection above! */
                    auto* shexp_h_f16 = moe_arena.alloc<uint16_t>(static_cast<size_t>(n_tok) * lw.moe.n_ff);
                    if (shexp_h_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
                    if (pf_f16_out_enabled()) {
                        auto* shexp_g_f16 = moe_arena.alloc<uint16_t>(static_cast<size_t>(n_tok) * lw.moe.n_ff);
                        auto* shexp_u_f16 = moe_arena.alloc<uint16_t>(static_cast<size_t>(n_tok) * lw.moe.n_ff);
                        if (shexp_u_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
                        if (lw.moe.shexp_gate_q6k.ql != nullptr) {
                            st = run_planar_q6k_rocblas_f16_to_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_gate_q6k,
                                                                   x_f16, shexp_g_f16, n_tok, stream);
                        } else {
                            st = run_dense_rocblas_f16_to_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_gate_quant_type,
                                                              lw.moe.shexp_gate_w, x_f16, shexp_g_f16,
                                                              n_embd, static_cast<int>(lw.moe.n_ff), n_tok, stream);
                        }
                        if (st != VEGA_OK) return st;
                        if (lw.moe.shexp_up_q6k.ql != nullptr) {
                            st = run_planar_q6k_rocblas_f16_to_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_up_q6k,
                                                                   x_f16, shexp_u_f16, n_tok, stream);
                        } else {
                            st = run_dense_rocblas_f16_to_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_up_quant_type,
                                                              lw.moe.shexp_up_w, x_f16, shexp_u_f16,
                                                              n_embd, static_cast<int>(lw.moe.n_ff), n_tok, stream);
                        }
                        if (st != VEGA_OK) return st;
                        st = launch_swiglu_f16_to_f16(shexp_g_f16, shexp_u_f16, shexp_h_f16,
                                                      static_cast<int64_t>(n_tok) * lw.moe.n_ff, stream);
                        if (st != VEGA_OK) return st;
                        auto* shexp_out_f16 = reinterpret_cast<uint16_t*>(shexp_out);
                        if (soa_q80_mmq_pick(use_rocblas_prefill, lw.moe.shexp_down_soa, cls)) {
                            st = run_soa_q80_mmq_from_f16(moe_arena, lw.moe.shexp_down_soa, shexp_h_f16, shexp_out_f16,
                                                          true, n_tok, stream);
                        } else if (lw.moe.shexp_down_soa.qs != nullptr) {
                            st = run_soa_q80_rocblas_f16_to_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_down_soa,
                                                                shexp_h_f16, shexp_out_f16, n_tok, stream);
                        } else {
                            st = run_dense_rocblas_f16_to_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_down_quant_type,
                                                              lw.moe.shexp_down_w, shexp_h_f16, shexp_out_f16,
                                                              static_cast<int>(lw.moe.n_ff), n_embd, n_tok, stream);
                        }
                        if (st != VEGA_OK) return st;
                        shexp_f16_ptr = shexp_out_f16;
                    } else {
                        if (lw.moe.shexp_gate_q6k.ql != nullptr) {
                            st = run_planar_q6k_rocblas_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_gate_q6k,
                                                            x_f16, shexp_g, n_tok, stream, false);
                        } else {
                            st = run_dense_rocblas_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_gate_quant_type,
                                                       lw.moe.shexp_gate_w, x_f16, shexp_g,
                                                       n_embd, static_cast<int>(lw.moe.n_ff), n_tok, stream, false);
                        }
                        if (st != VEGA_OK) return st;
                        if (lw.moe.shexp_up_q6k.ql != nullptr) {
                            st = run_planar_q6k_rocblas_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_up_q6k,
                                                            x_f16, shexp_u, n_tok, stream, false);
                        } else {
                            st = run_dense_rocblas_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_up_quant_type,
                                                       lw.moe.shexp_up_w, x_f16, shexp_u,
                                                       n_embd, static_cast<int>(lw.moe.n_ff), n_tok, stream, false);
                        }
                        if (st != VEGA_OK) return st;
                        st = launch_swiglu_to_f16(shexp_g, shexp_u, shexp_h_f16,
                                                  static_cast<int64_t>(n_tok) * lw.moe.n_ff, stream);
                        if (st != VEGA_OK) return st;
                        if (soa_q80_mmq_pick(use_rocblas_prefill, lw.moe.shexp_down_soa, cls)) {
                            st = run_soa_q80_mmq_from_f16(moe_arena, lw.moe.shexp_down_soa, shexp_h_f16, shexp_out,
                                                          false, n_tok, stream);
                        } else if (lw.moe.shexp_down_soa.qs != nullptr) {
                            st = run_soa_q80_rocblas_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_down_soa,
                                                         shexp_h_f16, shexp_out, n_tok, stream);
                        } else {
                            st = run_dense_rocblas_f16(ctx->rocblas_handle, moe_arena, lw.moe.shexp_down_quant_type,
                                                       lw.moe.shexp_down_w, shexp_h_f16, shexp_out,
                                                       static_cast<int>(lw.moe.n_ff), n_embd, n_tok, stream);
                        }
                        if (st != VEGA_OK) return st;
                        shexp_ptr = shexp_out;
                    }
                } else {
                    if (use_prefill_moe) {
                        st = launch_quantize_q8_1(x_tmp, x_q8, static_cast<int64_t>(n_tok) * n_embd, stream);
                        if (st != VEGA_OK) return st;
                    }
                    /* M10: gate + up + SwiGLU + Q8_1 in ONE launch (raw projections land in shexp_g / shexp_u). */
                    const int n_ff = static_cast<int>(lw.moe.n_ff);
                    const MmvqM10Mat shexp_gate_m10 = m10_mat(lw.moe.shexp_gate_q6k, lw.moe.shexp_gate_quant_type,
                                                              lw.moe.shexp_gate_w, n_ff, shexp_g);
                    const MmvqM10Mat shexp_up_m10 = m10_mat(lw.moe.shexp_up_q6k, lw.moe.shexp_up_quant_type,
                                                            lw.moe.shexp_up_w, n_ff, shexp_u);
                    const bool shexp_m10 = n_tok <= kM10MaxTok && mmvq_m10_mat_ok(shexp_gate_m10, n_embd) &&
                                           mmvq_m10_mat_ok(shexp_up_m10, n_embd) &&
                                           shexp_gate_m10.quant != VEGA_QUANT_Q6_K &&
                                           shexp_up_m10.quant != VEGA_QUANT_Q6_K && (n_ff % 32) == 0 && n_ff <= 2048;
                    if (shexp_m10) {
                        st = launch_mmvq_m10_shexp(shexp_gate_m10, shexp_up_m10, x_q8, shexp_hq, n_tok, stream);
                        if (st != VEGA_OK) return st;
                    } else if (lw.moe.shexp_gate_q6k.ql != nullptr && lw.moe.shexp_up_q6k.ql != nullptr) {
                        st = launch_mmvq_planar_q6k_pair(lw.moe.shexp_gate_q6k, lw.moe.shexp_up_q6k, x_q8,
                                                         shexp_g, shexp_u, n_tok, stream);
                        if (st != VEGA_OK) return st;
                    } else {
                        if (lw.moe.shexp_gate_q6k.ql != nullptr) {
                            st = launch_mmvq_planar_q6k(lw.moe.shexp_gate_q6k, x_q8, shexp_g, n_tok, nullptr, 0, stream);
                        } else {
                            st = launch_mmvq_wave64(lw.moe.shexp_gate_quant_type, lw.moe.shexp_gate_w, x_q8, shexp_g,
                                                    n_embd, static_cast<int>(lw.moe.n_ff), n_tok, stream);
                        }
                        if (st != VEGA_OK) return st;
                        if (lw.moe.shexp_up_q6k.ql != nullptr) {
                            st = launch_mmvq_planar_q6k(lw.moe.shexp_up_q6k, x_q8, shexp_u, n_tok, nullptr, 0, stream);
                        } else {
                            st = launch_mmvq_wave64(lw.moe.shexp_up_quant_type, lw.moe.shexp_up_w, x_q8, shexp_u,
                                                    n_embd, static_cast<int>(lw.moe.n_ff), n_tok, stream);
                        }
                        if (st != VEGA_OK) return st;
                    }
                    if (!shexp_m10) {
                        st = launch_swiglu_quantize_q8_1(shexp_g, shexp_u, shexp_hq,
                                                         static_cast<int64_t>(n_tok) * lw.moe.n_ff, stream);
                        if (st != VEGA_OK) return st;
                    }
                    if (lw.moe.shexp_down_soa.qs != nullptr && (lw.moe.shexp_down_soa.n_in >> 5) <= 24u) {
                        st = launch_mmvq_soa_q80_moe_combine_impl(
                            (n_tok <= kM10MaxTok) ? kMmvqM10CombineVariant : 0, lw.moe.shexp_down_soa, shexp_hq,
                            moe_out, topk_w, static_cast<int>(lw.moe.top_k),
                            shexp_gate, sub_out, n_tok, stream);
                        if (st != VEGA_OK) return st;
                        moe_combined = true;
                    } else if (lw.moe.shexp_down_soa.qs != nullptr) {
                        st = launch_mmvq_soa_q80(lw.moe.shexp_down_soa, shexp_hq, shexp_out, n_tok, stream);
                    } else {
                        st = launch_mmvq_wave64(lw.moe.shexp_down_quant_type, lw.moe.shexp_down_w, shexp_hq, shexp_out,
                                                static_cast<int>(lw.moe.n_ff), n_embd, n_tok, stream);
                    }
                    if (st != VEGA_OK) return st;
                    shexp_ptr = shexp_out;
                }
            }

            if (!moe_combined) {
                if (shexp_f16_ptr != nullptr) {
                    st = launch_moe_combine_weighted_shexp_f16(moe_out, topk_w, n_tok, static_cast<int>(lw.moe.top_k),
                                                               n_embd, shexp_f16_ptr, shexp_gate, sub_out, stream);
                } else {
                    st = launch_moe_combine_weighted(moe_out, topk_w, n_tok, static_cast<int>(lw.moe.top_k),
                                                     n_embd, shexp_ptr,
                                                     (shexp_ptr != nullptr) ? shexp_gate : nullptr,
                                                     sub_out, stream);
                }
                if (st != VEGA_OK) return st;
            }
        }

        const bool can_defer_add = (l + 1u < ctx->n_layers)
                                && (lw.is_dflash2_tap == 0u)
                                && (ctx->layers[l + 1u].has_ple == 0u);
        if (can_defer_add) {
            prev_moe_pending = true;
        } else {
            st = launch_add_streams_weighted(r_io, sub_out, hc_inj_f, n_tok, n_embd, kHc, stream);
            if (st != VEGA_OK) return st;

            if (lw.is_dflash2_tap != 0u && params->tap_out != nullptr) {
                float* tap_dst = reinterpret_cast<float*>(params->tap_out)
                               + static_cast<size_t>(lw.tap_local_idx) * n_tok * n_embd;
                st = launch_hc_mean_streams(r_io, tap_dst, n_tok, n_embd, kHc, stream);
                if (st != VEGA_OK) return st;
            }
        }
        ptimer.mark(ptimer.ms_moe_shared);
    }

    /* Optional end-of-step GDN checkpoint capture (device-resident, zero host sync). */
    if (params->num_checkpoints > 0u && stage_gdn_bytes > 0u && params->checkpoint_gdn_out != nullptr) {
        hipLaunchKernelGGL(copy_checkpoints_gdn_kernel,
                           dim3(256, params->num_checkpoints),
                           dim3(256), 0, stream,
                           reinterpret_cast<const uint8_t*>(ctx->gdn_slot_states),
                           stage_gdn_bytes, params->slot_ids, params->checkpoint_seq_indices,
                           params->num_checkpoints,
                           reinterpret_cast<uint8_t*>(params->checkpoint_gdn_out));
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    }

    if (expected_stage == 0u) {
        ptimer.dump_and_destroy(expected_stage, params->batch_kind, n_tok);
        return VEGA_OK;
    }

    if (params->num_output_rows > 0u) {
        const int n_out_rows = static_cast<int>(params->num_output_rows);
        ScratchArena head_arena{arena.ptr, phase_mark, arena.cap};
        auto* r_out_rows = head_arena.alloc<float>(static_cast<size_t>(n_out_rows) * hc_dim);
        if (r_out_rows == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

        /* Gather only the requested final-logit rows from the 4-stream HC residual stack `r_io`. */
        st = launch_gather_rows_f32(r_io, params->output_row_indices, n_out_rows, hc_dim,
                                    r_out_rows, stream);
        if (st != VEGA_OK) return st;

        /* Apply `output_hc_{norm,down,up}` with atomic-free fused Q8_1 epilogue. */
        HcStepArgs out_hc{};
        out_hc.r_in = r_out_rows;
        out_hc.r_out = r_out_rows;
        out_hc.w_norm = ctx->output_hc.w_norm;
        out_hc.w_down = ctx->output_hc.w_down;
        out_hc.w_up = ctx->output_hc.w_up;
        out_hc.w_inject = nullptr;
        out_hc.rs = hc_rs;
        out_hc.lo = hc_lo;
        out_hc.inject_out = nullptr;
        out_hc.mixed = x_tmp;
        out_hc.q8_mixed = x_q8;
        out_hc.q8_cnt = nullptr;
        out_hc.eps = ctx->rms_eps;
        out_hc.apply_prev = 0;
        out_hc.weights_are_f16 = static_cast<int>(ctx->output_hc.weights_are_f16);

        st = launch_hc_step_batch(out_hc, n_out_rows, hc_xn, hc_part, stream, hc_xn_f16, hc_g_tmp, hc_lo_f16);
        if (st != VEGA_OK) return st;

        if (params->logits_stride == ctx->vocab_size) {
            st = launch_mmvq_planar_q6k(ctx->lm_head_q6k, x_q8, params->logits_out,
                                        n_out_rows, nullptr, 0, stream);
            if (st != VEGA_OK) return st;
        } else {
            auto* packed_logits = head_arena.alloc<float>(static_cast<size_t>(n_out_rows) * ctx->vocab_size);
            if (packed_logits == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
            st = launch_mmvq_planar_q6k(ctx->lm_head_q6k, x_q8, packed_logits,
                                        n_out_rows, nullptr, 0, stream);
            if (st != VEGA_OK) return st;
            hipLaunchKernelGGL(scatter_strided_logits_kernel,
                               dim3(static_cast<unsigned>((ctx->vocab_size + 255u) / 256u), params->num_output_rows),
                               dim3(256), 0, stream,
                               packed_logits, params->logits_out,
                               params->num_output_rows, ctx->vocab_size, params->logits_stride);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        }
        ptimer.mark(ptimer.ms_lm_head);
    }

    ptimer.dump_and_destroy(expected_stage, params->batch_kind, n_tok);
    return VEGA_OK;
}

} /* anonymous namespace */

VegaStatus launch_gdn_rec_multiseq_impl(int impl, bool write_out, uint8_t* gdn_slot_states, size_t stage_gdn_bytes,
                                        uint32_t gdn_local_idx, uint32_t num_seqs, const uint32_t* seq_offsets,
                                        const uint16_t* slot_ids, const float* h_all, const float* gate_all,
                                        const float* beta_all, float* oc_all, hipStream_t stream) noexcept {
    if (num_seqs == 0) return VEGA_OK;
    if (gdn_slot_states == nullptr || seq_offsets == nullptr || slot_ids == nullptr || h_all == nullptr ||
        gate_all == nullptr || beta_all == nullptr || (write_out && oc_all == nullptr)) {
        return VEGA_ERR_INVALID_ARG;
    }
    const dim3 blk(256);
#define VEGART_GDN_REC_DEC(NC_, WO_)                                                                          \
    hipLaunchKernelGGL((gdn_rec_dec_kernel<NC_, WO_>),                                                         \
                       dim3(static_cast<unsigned>(kGdnHV), num_seqs, static_cast<unsigned>(kGdnS / (32 * NC_))), \
                       blk, 0, stream, gdn_slot_states, stage_gdn_bytes, gdn_local_idx, seq_offsets, slot_ids,  \
                       h_all, gate_all, beta_all, oc_all)
    switch (impl) {
        case 4: if (write_out) VEGART_GDN_REC_DEC(4, true); else VEGART_GDN_REC_DEC(4, false); break;
        case 8:
            if (!write_out) return VEGA_ERR_INVALID_ARG;
            hipLaunchKernelGGL(gdn_rec_bf_8x8_t8lds_kernel, dim3(static_cast<unsigned>(kGdnHV), num_seqs, 4u),
                               blk, 0, stream, gdn_slot_states, stage_gdn_bytes, gdn_local_idx, seq_offsets,
                               slot_ids, h_all, gate_all, beta_all, oc_all);
            break;
        default:
            if (write_out) {
                hipLaunchKernelGGL((gdn_rec_multiseq_kernel<true>), dim3(static_cast<unsigned>(kGdnHV), num_seqs, 4u),
                                   dim3(32, 8), 0, stream, gdn_slot_states, stage_gdn_bytes, gdn_local_idx,
                                   seq_offsets, slot_ids, h_all, gate_all, beta_all, oc_all);
            } else {
                hipLaunchKernelGGL((gdn_rec_multiseq_kernel<false>), dim3(static_cast<unsigned>(kGdnHV), num_seqs, 4u),
                                   dim3(32, 8), 0, stream, gdn_slot_states, stage_gdn_bytes, gdn_local_idx,
                                   seq_offsets, slot_ids, h_all, gate_all, beta_all, nullptr);
            }
            break;
    }
#undef VEGART_GDN_REC_DEC
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_attn_splitk_fused(const float* q, const void* kv_pool_base, K8V4BlockLayoutDev layout,
                                        uint32_t qsa_layer_idx, const uint32_t* page_table,
                                        const uint32_t* pt_offsets, const uint32_t* seq_of_tok,
                                        const int32_t* cell_ids, const int32_t* widths,
                                        const float* gate_logits, int n_tokens, int cap, float scale,
                                        int n_splits, float* part_acc, float* part_m, float* part_l,
                                        block_q8_1* out_q8, hipStream_t stream) noexcept {
    if (n_tokens <= 0) return VEGA_OK;
    if (q == nullptr || kv_pool_base == nullptr || page_table == nullptr || pt_offsets == nullptr ||
        seq_of_tok == nullptr || cell_ids == nullptr || widths == nullptr || gate_logits == nullptr ||
        part_acc == nullptr || part_m == nullptr || part_l == nullptr || out_q8 == nullptr || n_splits <= 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(qsa_attn_splitk_multiseq_kernel,
                       dim3(kQsaNHeadKv * 3u, static_cast<unsigned>(n_tokens), static_cast<unsigned>(n_splits)),
                       dim3(256), 0, stream,
                       q, reinterpret_cast<const uint8_t*>(kv_pool_base),
                       layout, qsa_layer_idx, page_table, pt_offsets,
                       seq_of_tok, cell_ids, widths, cap,
                       scale, part_acc, part_m, part_l);
    VegaStatus st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;
    hipLaunchKernelGGL(qsa_attn_merge_fwht_gate_q8_kernel,
                       dim3(static_cast<unsigned>(n_tokens * kQsaNHead)),
                       dim3(128), 0, stream,
                       part_acc, part_m, part_l, gate_logits, out_q8, n_splits);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_attn_prefill12_v3(const float* q, const float* gate_logits, const void* kv_pool_base,
                                        K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                        const uint32_t* page_table, const uint32_t* pt_offsets,
                                        const uint32_t* seq_of_tok, const int32_t* cell_ids,
                                        const int32_t* widths, int n_tokens, int cap, float scale,
                                        bool use_dot2_v, uint16_t* out_f16, hipStream_t stream,
                                        int q_variant) noexcept {
    if (n_tokens <= 0) return VEGA_OK;
    if (q == nullptr || gate_logits == nullptr || kv_pool_base == nullptr || page_table == nullptr ||
        pt_offsets == nullptr || seq_of_tok == nullptr || cell_ids == nullptr || widths == nullptr ||
        out_f16 == nullptr || cap <= 0 || qsa_layer_idx >= layout.qsa_layers) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (q_variant == 1) {
        if (use_dot2_v) {
            hipLaunchKernelGGL((qsa_attn_prefill12_v3_kernel<true, true, true>),
                               dim3(kQsaNHeadKv, static_cast<unsigned>(n_tokens)), dim3(256), 0, stream,
                               q, gate_logits, reinterpret_cast<const uint8_t*>(kv_pool_base),
                               layout, qsa_layer_idx, page_table, pt_offsets,
                               seq_of_tok, cell_ids, widths, cap, scale, nullptr, out_f16);
        } else {
            hipLaunchKernelGGL((qsa_attn_prefill12_v3_kernel<false, true, true>),
                               dim3(kQsaNHeadKv, static_cast<unsigned>(n_tokens)), dim3(256), 0, stream,
                               q, gate_logits, reinterpret_cast<const uint8_t*>(kv_pool_base),
                               layout, qsa_layer_idx, page_table, pt_offsets,
                               seq_of_tok, cell_ids, widths, cap, scale, nullptr, out_f16);
        }
        return status_from_hip(hipGetLastError());
    }
    if (use_dot2_v) {
        hipLaunchKernelGGL((qsa_attn_prefill12_v3_kernel<true, true>),
                           dim3(kQsaNHeadKv, static_cast<unsigned>(n_tokens)), dim3(256), 0, stream,
                           q, gate_logits, reinterpret_cast<const uint8_t*>(kv_pool_base),
                           layout, qsa_layer_idx, page_table, pt_offsets,
                           seq_of_tok, cell_ids, widths, cap, scale, nullptr, out_f16);
    } else {
        hipLaunchKernelGGL((qsa_attn_prefill12_v3_kernel<false, true>),
                           dim3(kQsaNHeadKv, static_cast<unsigned>(n_tokens)), dim3(256), 0, stream,
                           q, gate_logits, reinterpret_cast<const uint8_t*>(kv_pool_base),
                           layout, qsa_layer_idx, page_table, pt_offsets,
                           seq_of_tok, cell_ids, widths, cap, scale, nullptr, out_f16);
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_rec_bf_8x8_t8lds(uint8_t* gdn_slot_states, size_t stage_gdn_bytes,
                                       uint32_t gdn_local_idx, uint32_t num_seqs,
                                       const uint32_t* seq_offsets, const uint16_t* slot_ids,
                                       const float* h_all, const float* gate_all,
                                       const float* beta_all, float* oc_all,
                                       hipStream_t stream) noexcept {
    if (num_seqs == 0u) return VEGA_OK;
    if (gdn_slot_states == nullptr || seq_offsets == nullptr || slot_ids == nullptr ||
        h_all == nullptr || gate_all == nullptr || beta_all == nullptr || oc_all == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(gdn_rec_bf_8x8_t8lds_kernel,
                       dim3(static_cast<unsigned>(kGdnHV), num_seqs, 4u),
                       dim3(256), 0, stream,
                       gdn_slot_states, stage_gdn_bytes, gdn_local_idx,
                       seq_offsets, slot_ids, h_all, gate_all, beta_all, oc_all);
    return status_from_hip(hipGetLastError());
}

/* M16: hash of every n_tok-dependent kernel choice `execute_stage_forward` makes on this stage for a solo
 * PREFILL sweep of `n` tokens (each predicate below mirrors one `cls` use above). Keep the two in sync: a
 * decision missing here lets the caller pack segments whose solo sweeps differ. */
uint64_t prefill_class_signature(const VegaStageContext* ctx, int n) noexcept {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](bool b) { h = (h ^ (b ? 0x9Eull : 0x31ull)) * 1099511628211ull; };
    const int n_embd = static_cast<int>(ctx->n_embd);
    const bool rb = (ctx->rocblas_handle != nullptr) && (n >= VEGA_DENSE_PREFILL_MIN_TOKENS);
    const bool rb_hc = rb && (n >= 96);
    mix(rb);
    mix(rb_hc);
    mix(rb_hc && hc_down_split4_wins(n));
    mix(n >= 32);                     /* QSA indexer append, flash QSA, GDN qkv FP16, GDN conv, GDN bf rec */
    mix(n >= VEGA_DENSE_PREFILL_MIN_TOKENS); /* QSA prefill attention kernel, GDN WY */
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        const VegaLayerWeights& lw = ctx->layers[l];
        const bool layer_qsa = (lw.is_qsa != 0u);
        const MmqMat m_a = layer_qsa
            ? mmq_mat_of(lw.qsa_q_q6k, lw.qsa_q_quant, lw.qsa_q_w, n_embd, 2 * kQsaNHead * kQsaHeadDim)
            : mmq_mat_of(lw.gdn_qkv_q6k, lw.gdn_qkv_quant, lw.gdn_qkv_w, n_embd, kGdnConvChannels);
        const MmqMat m_b = layer_qsa
            ? mmq_mat_aos(lw.qsa_k_quant, lw.qsa_k_w, n_embd, kKvElemsPerTok)
            : mmq_mat_of(lw.gdn_gate_q6k, lw.gdn_gate_quant, lw.gdn_gate_w, n_embd, kGdnValueDim);
        const MmqMat m_c = layer_qsa ? mmq_mat_aos(lw.qsa_v_quant, lw.qsa_v_w, n_embd, kKvElemsPerTok) : MmqMat{};
        mix(mmq_pick(rb, m_a, n));
        mix(mmq_pick(rb, m_b, n));
        mix(mmq_pick(rb, m_c, n));
        mix(soa_q80_mmq_pick(rb, layer_qsa ? lw.qsa_out_soa : lw.gdn_out_soa, n));
        mix(soa_q80_mmq_pick(rb, lw.moe.shexp_down_soa, n));
        /* Routed MoE: small-batch kernels vs the tiled i8w2 family (`launch_moe_prefill_i8w2_impl`). */
        const int entries = n * static_cast<int>(lw.moe.top_k > 0u ? lw.moe.top_k : kTopKExperts);
        const int groups = min(kNExperts, n * kTopKExperts);
        mix(entries <= 1280 && entries / max(1, groups) <= 2);
    }
    return h;
}

} /* namespace vegart::kernels */

extern "C" VegaStatus vegart_stage_prefill_class_signature(const void* stage_weights, uint32_t n_tok,
                                                           uint64_t* out_signature) {
    using namespace vegart::kernels;
    const auto* ctx = reinterpret_cast<const VegaStageContext*>(stage_weights);
    if (ctx == nullptr || out_signature == nullptr || n_tok == 0u || ctx->layers == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION || ctx->struct_size != sizeof(VegaStageContext)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    *out_signature = prefill_class_signature(ctx, static_cast<int>(n_tok));
    return VEGA_OK;
}

extern "C" VegaStatus vegart_stage0_forward(
    const void* stage0_weights,
    const VegaStageStepParams* params,
    VegaStreamHandle stream
) {
    return vegart::kernels::execute_stage_forward(
        0u,
        reinterpret_cast<const VegaStageContext*>(stage0_weights),
        params,
        reinterpret_cast<hipStream_t>(stream));
}

extern "C" VegaStatus vegart_stage1_forward(
    const void* stage1_weights,
    const VegaStageStepParams* params,
    VegaStreamHandle stream
) {
    return vegart::kernels::execute_stage_forward(
        1u,
        reinterpret_cast<const VegaStageContext*>(stage1_weights),
        params,
        reinterpret_cast<hipStream_t>(stream));
}

extern "C" VegaStatus vegart_stage_save_restore_idx_page(
    const void* stage_weights,
    uint32_t hw_page,
    void* backup_buf,
    int32_t is_restore,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;
    const auto* ctx = reinterpret_cast<const VegaStageContext*>(stage_weights);
    if (ctx == nullptr || backup_buf == nullptr || ctx->kv_pool.pool_base == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaStageContext)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (ctx->kv_pool.qsa_layers == 0u) return VEGA_OK;
    if ((hw_page >> 4) >= ctx->kv_pool.num_blocks) return VEGA_ERR_INVALID_ARG;
    VegaStatus st = status_from_hip(hipSetDevice(static_cast<int>(ctx->stage_id)));
    if (st != VEGA_OK) return st;

    K8V4BlockLayoutDev kv_layout{};
    kv_layout.qsa_layers = ctx->kv_pool.qsa_layers;
    kv_layout.k_row_bytes = ctx->kv_pool.k_row_bytes;
    kv_layout.v_row_bytes = ctx->kv_pool.v_row_bytes;
    kv_layout.idx_page_bytes = ctx->kv_pool.idx_page_bytes;

    hipLaunchKernelGGL(copy_idx_page_all_layers_kernel,
                       dim3(ctx->kv_pool.qsa_layers), dim3(kIdxDim), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       reinterpret_cast<uint8_t*>(ctx->kv_pool.pool_base),
                       kv_layout, hw_page, reinterpret_cast<float*>(backup_buf), is_restore);
    return status_from_hip(hipGetLastError());
}

extern "C" VegaStatus vegart_stage_backup_slot_state(
    const void* stage_weights,
    uint16_t slot_id,
    uint32_t hw_page,
    void* gdn_backup_slot,
    size_t gdn_bytes,
    void* ple_backup_slot,
    size_t ple_bytes,
    void* qsa_tails_backup_slot,
    size_t qsa_tails_bytes,
    void* qsa_dead_backup_slot,
    size_t qsa_dead_bytes,
    void* idx_page_backup_slot,
    int32_t is_restore,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;
    const auto* ctx = reinterpret_cast<const VegaStageContext*>(stage_weights);
    if (ctx == nullptr || slot_id >= ctx->max_slots) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaStageContext)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (ctx->kv_pool.qsa_layers > 0u && idx_page_backup_slot != nullptr) {
        if (ctx->kv_pool.pool_base == nullptr || (hw_page >> 4) >= ctx->kv_pool.num_blocks) {
            return VEGA_ERR_INVALID_ARG;
        }
    }
    VegaStatus st = status_from_hip(hipSetDevice(static_cast<int>(ctx->stage_id)));
    if (st != VEGA_OK) return st;

    const size_t s_idx = static_cast<size_t>(slot_id);
    uint8_t* gdn_live = (ctx->gdn_slot_states != nullptr && gdn_bytes > 0u)
        ? (reinterpret_cast<uint8_t*>(ctx->gdn_slot_states) + s_idx * gdn_bytes)
        : nullptr;
    uint8_t* ple_live = (ctx->ple_slot_hist != nullptr && ple_bytes > 0u)
        ? (reinterpret_cast<uint8_t*>(ctx->ple_slot_hist) + s_idx * ple_bytes)
        : nullptr;
    uint8_t* tails_live = (ctx->qsa_idx_tails != nullptr && qsa_tails_bytes > 0u)
        ? (reinterpret_cast<uint8_t*>(ctx->qsa_idx_tails) + s_idx * qsa_tails_bytes)
        : nullptr;
    uint8_t* dead_live = (ctx->qsa_idx_dead != nullptr && qsa_dead_bytes > 0u)
        ? (reinterpret_cast<uint8_t*>(ctx->qsa_idx_dead) + s_idx * qsa_dead_bytes)
        : nullptr;

    K8V4BlockLayoutDev kv_layout{};
    kv_layout.qsa_layers = ctx->kv_pool.qsa_layers;
    kv_layout.k_row_bytes = ctx->kv_pool.k_row_bytes;
    kv_layout.v_row_bytes = ctx->kv_pool.v_row_bytes;
    kv_layout.idx_page_bytes = ctx->kv_pool.idx_page_bytes;

    /* 240 CTAs = 4 CTAs/CU across all 60 MI50 CUs -> saturates ~800 GB/s HBM2 in ~0.15 ms! */
    const unsigned grid_x = max(240u, kv_layout.qsa_layers);
    hipLaunchKernelGGL(backup_slot_state_u4_kernel,
                       dim3(grid_x), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       gdn_live, reinterpret_cast<uint8_t*>(gdn_backup_slot), gdn_bytes,
                       ple_live, reinterpret_cast<uint8_t*>(ple_backup_slot), ple_bytes,
                       tails_live, reinterpret_cast<uint8_t*>(qsa_tails_backup_slot), qsa_tails_bytes,
                       dead_live, reinterpret_cast<uint8_t*>(qsa_dead_backup_slot), qsa_dead_bytes,
                       reinterpret_cast<uint8_t*>(ctx->kv_pool.pool_base),
                       kv_layout, hw_page,
                       reinterpret_cast<float*>(idx_page_backup_slot),
                       is_restore);
    return status_from_hip(hipGetLastError());
}

extern "C" VegaStatus vegart_stage_replay_rollback(
    const void* stage_weights,
    uint16_t slot_id,
    uint32_t tok_lo,
    uint32_t n_keep,
    uint32_t start_pos,
    uint32_t mrope_delta,
    const uint32_t* page_table_dev,
    uint32_t page_table_len,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;
    const auto* ctx = reinterpret_cast<const VegaStageContext*>(stage_weights);
    if (ctx == nullptr || ctx->layers == nullptr || ctx->scratch_base == nullptr ||
        page_table_dev == nullptr || slot_id >= ctx->max_slots) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaStageContext)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (n_keep == 0u) return VEGA_OK;
    if (ctx->replay_max_tokens == 0u || tok_lo + n_keep > ctx->replay_max_tokens) {
        return VEGA_ERR_INVALID_ARG;
    }
    VegaStatus st = status_from_hip(hipSetDevice(static_cast<int>(ctx->stage_id)));
    if (st != VEGA_OK) return st;
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);

    uint32_t stage_gdn_layers = 0u;
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        if (ctx->layers[l].is_qsa == 0u) ++stage_gdn_layers;
    }
    const size_t stage_gdn_bytes = static_cast<size_t>(stage_gdn_layers) * kGdnBytesPerLayer;

    K8V4BlockLayoutDev kv_layout{};
    kv_layout.qsa_layers = ctx->kv_pool.qsa_layers;
    kv_layout.k_row_bytes = ctx->kv_pool.k_row_bytes;
    kv_layout.v_row_bytes = ctx->kv_pool.v_row_bytes;
    kv_layout.idx_page_bytes = ctx->kv_pool.idx_page_bytes;

    ScratchArena arena{reinterpret_cast<uint8_t*>(ctx->scratch_base), 0u, static_cast<size_t>(ctx->scratch_bytes)};
    auto* d_seq_offsets = arena.alloc<uint32_t>(2);
    auto* d_seq_pos = arena.alloc<uint32_t>(1);
    auto* d_slot_ids = arena.alloc<uint16_t>(1);
    auto* d_pt_offsets = arena.alloc<uint32_t>(2);
    auto* d_tok_positions = arena.alloc<uint32_t>(n_keep);
    auto* d_hbuf_tmp = arena.alloc<float>(static_cast<size_t>(n_keep) * kGdnConvChannels);
    auto* d_out_dummy = arena.alloc<float>(static_cast<size_t>(n_keep) * kHc * ctx->n_embd);
    if (d_out_dummy == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

    hipLaunchKernelGGL(fill_replay_meta_kernel, dim3(1), dim3(64), 0, hip_stream,
                       d_seq_offsets, d_seq_pos, d_slot_ids, d_pt_offsets, d_tok_positions,
                       n_keep, start_pos, slot_id, page_table_len);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    const size_t rmax = static_cast<size_t>(ctx->replay_max_tokens);
    for (uint32_t l = 0; l < ctx->n_layers; ++l) {
        const VegaLayerWeights& lw = ctx->layers[l];
        if (lw.has_ple != 0u && ctx->ple_slot_hist != nullptr && ctx->replay_ple_norm != nullptr) {
            const float* norm_slice = reinterpret_cast<const float*>(ctx->replay_ple_norm)
                                    + static_cast<size_t>(tok_lo) * (kHc * ctx->n_embd);
            st = launch_ple_conv_replay(d_seq_offsets, d_slot_ids,
                                        reinterpret_cast<float*>(ctx->ple_slot_hist),
                                        norm_slice, lw.ple_conv1d_f16, d_out_dummy, hip_stream);
            if (st != VEGA_OK) return st;
        }
        if (lw.is_qsa != 0u) {
            if (ctx->rope_cos_tab != nullptr && ctx->rope_sin_tab != nullptr &&
                ctx->qsa_idx_tails != nullptr && ctx->qsa_idx_dead != nullptr &&
                ctx->replay_qsa_idx_k != nullptr) {
                const float* ik_slice = reinterpret_cast<const float*>(ctx->replay_qsa_idx_k)
                                      + (static_cast<size_t>(lw.qsa_local_idx) * rmax + tok_lo) * kIdxDim;
                hipLaunchKernelGGL(qsa_indexer_append_multiseq_kernel,
                                   dim3(1u), dim3(kIdxDim), 0, hip_stream,
                                   reinterpret_cast<uint8_t*>(ctx->kv_pool.pool_base), kv_layout,
                                   lw.qsa_local_idx, 1u, d_seq_offsets, d_tok_positions,
                                   d_slot_ids, page_table_dev, d_pt_offsets,
                                   ik_slice, lw.qsa_idx_k_norm, ctx->rms_eps,
                                   reinterpret_cast<float*>(ctx->qsa_idx_tails),
                                   reinterpret_cast<float*>(ctx->qsa_idx_dead),
                                   ctx->rope_cos_tab, ctx->rope_sin_tab, nullptr, mrope_delta);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;
            }
        } else {
            if (ctx->replay_gdn_qkv == nullptr || ctx->replay_gdn_gate == nullptr ||
                ctx->replay_gdn_beta == nullptr) {
                return VEGA_ERR_INVALID_ARG;
            }
            const size_t gl = static_cast<size_t>(lw.gdn_local_idx);
            const float* qkv_slice = reinterpret_cast<const float*>(ctx->replay_gdn_qkv)
                                   + (gl * rmax + tok_lo) * kGdnConvChannels;
            const float* gate_slice = reinterpret_cast<const float*>(ctx->replay_gdn_gate)
                                    + (gl * rmax + tok_lo) * kGdnHV;
            const float* beta_slice = reinterpret_cast<const float*>(ctx->replay_gdn_beta)
                                    + (gl * rmax + tok_lo) * kGdnHV;
            hipLaunchKernelGGL(gdn_conv_l2_multiseq_kernel,
                               dim3(static_cast<unsigned>(kGdnConvChannels / kGdnS), 1u),
                               dim3(kGdnS), 0, hip_stream,
                               reinterpret_cast<uint8_t*>(ctx->gdn_slot_states),
                               stage_gdn_bytes, lw.gdn_local_idx, d_seq_offsets,
                               d_slot_ids, qkv_slice, lw.gdn_conv1d_w, d_hbuf_tmp, ctx->rms_eps);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;

            st = launch_gdn_rec_multiseq_impl(m9_gdn_rec_impl(n_keep, 1u, false), false, reinterpret_cast<uint8_t*>(ctx->gdn_slot_states),
                                              stage_gdn_bytes, lw.gdn_local_idx, 1u, d_seq_offsets, d_slot_ids,
                                              d_hbuf_tmp, gate_slice, beta_slice, nullptr, hip_stream);
            if (st != VEGA_OK) return st;
        }
    }
    return VEGA_OK;
}
