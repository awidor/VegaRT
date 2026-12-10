/*
 * VegaRT Stage 1 DFlash2 5-Layer Q4_0 Block-Diffusion Speculative Drafter (gfx906 Wave64).
 *
 * Implements the complete Qwen3.8-Flash-Next DFlash2 (`DF2P` v1) drafter on GPU 1:
 *   - `vegart_dflash2_context_update`: Packs target taps `{5,15}` (Stage 0) + `{25,35,45}`
 *     (Stage 1) -> `fc.weight` (12800 -> 2560 Q4_0) -> `hidden_norm` -> 5-layer K/V projections
 *     + NeoX 128-dim RoPE (theta=10000) into per-slot epoch-tagged sliding KV rings (2064 slots).
 *   - `vegart_dflash2_draft_batch`: Runs the 8-row block-diffusion pass `[anchor, mask x 7]`
 *     across all 5 layers (grouped dynamic 2-tap conv, wave64 GQA sliding+bidirectional attention,
 *     SwiGLU Q4_0 MLP), projects rows `1..=ndraft` through Stage 1's resident planar `Q6_K` target
 *     LM head (indexed 106,299-token draft vocab), selects top-16 candidates, and walks the Q4_0
 *     predecessor/successor candidate selector sequentially from `anchor`.
 *
 *
 * Lever 2A draft-latency changes (all bitwise identical to the previous kernels, see `test_df2_lever2a_parity`):
 *   - `df2_q4_tiles`: next-tile weight prefetch in every `kTile <= 32` Q4_0 GEMM (8/16-row drafts).
 *   - `launch_df2_gemm_q4_xsum`: 8-row CTAs up to `n_out = 1024` (`conv_kp` 40 -> 80 CTAs).
 *   - `df2_gemm_q4_gate_up_swiglu_q8_kernel`: gate+up+SwiGLU+Q8-xsum in one launch for `bs <= 2` (-5 launches and
 *     the `swiglu_buf` round trip per draft, weights issued before the staging barrier).
 *   - `df2_select_q4_walk_pf_impl`: selector walk with LDS-staged candidates, next-step succ/hp prefetch and an LDS
 *     cache of the 16 candidate pred rows (no dependent global load per draft token after the first).
 *
 * Strictly zero fast-math, zero scratch spills, zero runtime malloc, zero C++ exceptions across FFI.
 */
#include "vegart_kernels_internal.cuh"
#include "vegart_sampling.cuh"
#include "wave64.cuh"

#include <sys/stat.h>

#include <atomic>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace vegart::kernels {

namespace {

constexpr int kDf2Block = 8;
constexpr int kDf2MaxDraft = 7;
constexpr int kDf2Hd = 128;
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;
constexpr int kDf2TopChunkMax = 4096;
static_assert(kDf2TopK == kVegaQCands, "DFlash2 proposal width must match VegaSampleDesc q stride");
constexpr int kDf2AttnMaxSplits = 30;   /* bs==1: 30*8=240 CTAs == 4 CTAs/CU x 60 CUs (1 full 4-W/SIMD wave!) */
constexpr int kDf2AttnMultiSplits = 8;  /* bs>1:  <=4*8=32 split-slots (fits in same 4.19 MiB scratch!) */
constexpr int kDf2AttnBufSlots = 32;    /* >= max(1*30, 4*8) */

constexpr size_t df2_align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

struct Df2Arena {
    uint8_t* ptr;
    size_t used;
    size_t cap;

    template <typename T>
    T* alloc(size_t count) noexcept {
        const size_t bytes = df2_align256(count * sizeof(T));
        if (used + bytes > cap) return nullptr;
        T* out = reinterpret_cast<T*>(ptr + used);
        used += bytes;
        return out;
    }
};

/*
 * Quantize [ncols, K] FP32 activations into 32-element blocks:
 *   xq:   [ncols, K] int8
 *   xd:   [ncols, K/32] float
 *   xsum: [ncols, K/32] int16 (exact sum of the 32 quantized int8 codes in the block)
 */
__global__ void __launch_bounds__(256)
df2_quant_rows_xsum_kernel(const float* __restrict__ x, int K, int ncols,
                           int8_t* __restrict__ xq, float* __restrict__ xd,
                           int16_t* __restrict__ xsum) {
    const int n_blks = K >> 5;
    const int sub32_global = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    const int lane32 = static_cast<int>(threadIdx.x) & 31;
    const int total_blks = ncols * n_blks;
    if (sub32_global >= total_blks) return;

    const int col = sub32_global / n_blks;
    const int b = sub32_global - col * n_blks;
    const size_t elem_idx = static_cast<size_t>(col) * K + static_cast<size_t>(b) * 32 + lane32;

    const float v = x[elem_idx];
    const float amax = subwave32_max(fabsf(v));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const int8_t q = q8_1_quant(v, d, amax);
    xq[elem_idx] = q;

    int qsum = static_cast<int>(q);
    qsum += vega_ds_swizzle_i32<0x401F>(qsum);
    qsum += vega_ds_swizzle_i32<0x201F>(qsum);
    qsum += vega_ds_swizzle_i32<0x101F>(qsum);
    qsum += vega_ds_swizzle_i32<0x081F>(qsum);
    qsum += vega_ds_swizzle_i32<0x041F>(qsum);
    if (lane32 == 0) {
        xd[sub32_global] = d;
        xsum[sub32_global] = static_cast<int16_t>(qsum);
    }
}

__device__ __forceinline__ float df2_subwarp16_sum(float v) noexcept {
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x201F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x101F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x081F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

__device__ __forceinline__ float df2_subwarp8_sum(float v) noexcept {
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x101F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x081F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

/*
 * Shared K-tile loop of the 16-lane sub-warp Q4_0 xsum GEMMs (`sw16`, `sw8`, fused `qkv`): `stage(k0, tile_len)`
 * fills the LDS activation tile, `consume(j, w4, wd)` accumulates block `j` of it. Lane `l` always consumes blocks
 * `l, l + 16, ...` of every tile in tile order, so every variant below produces bitwise identical sums.
 *   - `kTile == 64` (`NCOLS <= 4`): tile weights issued before the staging barrier (2 blocks) and after it (2 blocks).
 *   - `kTile <= 32` (`NCOLS >= 5`, every 8/16-row draft GEMM): the NEXT tile's weights are issued right after the
 *     staging barrier, so their HBM latency overlaps this tile's consume plus the next tile's x staging instead of
 *     being exposed once per tile (`down_proj` = 8 tiles, `o_proj` = 4, `qkv`/`conv_kp` = 3). `+5` VGPRs per block.
 */
template <int kTile, typename StageFn, typename ConsumeFn>
__device__ __forceinline__ void df2_q4_tiles(const int4* __restrict__ wq_row, const uint16_t* __restrict__ wd_row,
                                             bool vr, int lane, int n_blks, StageFn&& stage, ConsumeFn&& consume) {
    if constexpr (kTile == 64) {
        for (int k0 = 0; k0 < n_blks; k0 += kTile) {
            const int tile_len = min(kTile, n_blks - k0);
            stage(k0, tile_len);
            /* Pre-barrier weight prefetch: flies across s_barrier without stalling ds_write! */
            int4 wa0 = make_int4(0, 0, 0, 0), wa1 = make_int4(0, 0, 0, 0);
            uint16_t da0 = 0, da1 = 0;
            if (vr && lane < tile_len) {
                wa0 = wq_row[k0 + lane];
                da0 = wd_row[k0 + lane];
            }
            if (vr && lane + 16 < tile_len) {
                wa1 = wq_row[k0 + lane + 16];
                da1 = wd_row[k0 + lane + 16];
            }
            __syncthreads();
            if (vr) {
                int4 wb0 = make_int4(0, 0, 0, 0), wb1 = make_int4(0, 0, 0, 0);
                uint16_t db0 = 0, db1 = 0;
                if (lane + 32 < tile_len) { wb0 = wq_row[k0 + lane + 32]; db0 = wd_row[k0 + lane + 32]; }
                if (lane + 48 < tile_len) { wb1 = wq_row[k0 + lane + 48]; db1 = wd_row[k0 + lane + 48]; }
                __builtin_amdgcn_sched_barrier(0);
                if (lane < tile_len) consume(lane, wa0, da0);
                if (lane + 16 < tile_len) consume(lane + 16, wa1, da1);
                if (lane + 32 < tile_len) consume(lane + 32, wb0, db0);
                if (lane + 48 < tile_len) consume(lane + 48, wb1, db1);
            }
            __syncthreads();
        }
    } else {
        static_assert(kTile == 16 || kTile == 32, "df2_q4_tiles: kTile must be 16, 32 or 64");
        constexpr int kJ = kTile / 16;
        int4 wc[kJ];
        uint16_t dc[kJ];
#pragma unroll
        for (int jj = 0; jj < kJ; ++jj) {
            const int j = lane + 16 * jj;
            wc[jj] = make_int4(0, 0, 0, 0);
            dc[jj] = 0;
            if (vr && j < n_blks) {
                wc[jj] = wq_row[j];
                dc[jj] = wd_row[j];
            }
        }
        for (int k0 = 0; k0 < n_blks; k0 += kTile) {
            const int tile_len = min(kTile, n_blks - k0);
            stage(k0, tile_len);
            __syncthreads();
            const int k1 = k0 + kTile;
            int4 wn[kJ];
            uint16_t dn[kJ];
#pragma unroll
            for (int jj = 0; jj < kJ; ++jj) {
                const int j = lane + 16 * jj;
                wn[jj] = make_int4(0, 0, 0, 0);
                dn[jj] = 0;
                if (vr && k1 + j < n_blks) {
                    wn[jj] = wq_row[k1 + j];
                    dn[jj] = wd_row[k1 + j];
                }
            }
            if (vr) {
#pragma unroll
                for (int jj = 0; jj < kJ; ++jj) {
                    if (lane + 16 * jj < tile_len) consume(lane + 16 * jj, wc[jj], dc[jj]);
                }
            }
            __syncthreads();
#pragma unroll
            for (int jj = 0; jj < kJ; ++jj) {
                wc[jj] = wn[jj];
                dc[jj] = dn[jj];
            }
        }
    }
}

/* ---------------------------------------------------------------------------------------------
 * DFlash2 proposal (`q`) calibration (`VegaDf2DraftCalibration`): base from `[speculative]`
 * (`vegart_dflash2_set_draft_calibration`, legacy `VEGART_DF2_DRAFT_TEMP_SCALE` scales it), overridden
 * by `VEGART_SPEC_TUNING_FILE` keys. The file is `stat`-ed at most every 500 ms and re-parsed only
 * when its mtime / size / inode change, so a draft launch costs one clock read and an uncontended
 * mutex. Draft depth `i` gets the multiplier `clamp(temp_scale * depth_temp_scales[i], 0.25, 4)`.
 * ------------------------------------------------------------------------------------------- */
constexpr int kDf2CalDepths = static_cast<int>(VEGA_DF2_CAL_DEPTHS);
static_assert(kDf2CalDepths >= kDf2MaxDraft, "calibration must cover every draft depth");

inline float df2_clamp_tscale(float f) noexcept {
    if (!(f > 0.0f) || !std::isfinite(f)) return 1.0f;
    return (f < 0.25f) ? 0.25f : ((f > 4.0f) ? 4.0f : f);
}

inline VegaDf2DraftCalibration df2_cal_identity() noexcept {
    VegaDf2DraftCalibration c{};
    c.temp_scale = 1.0f;
    for (int i = 0; i < kDf2CalDepths; ++i) c.depth_temp_scales[i] = 1.0f;
    c.draft_top_p = 0.0f;
    return c;
}

/* Sanitize in place: scales into [0.25, 4] (non-finite / non-positive -> 1), top_p into {<= 0} or (0, 1]. */
inline void df2_cal_sanitize(VegaDf2DraftCalibration& c) noexcept {
    c.temp_scale = df2_clamp_tscale(c.temp_scale);
    for (int i = 0; i < kDf2CalDepths; ++i) c.depth_temp_scales[i] = df2_clamp_tscale(c.depth_temp_scales[i]);
    if (!std::isfinite(c.draft_top_p) || c.draft_top_p <= 0.0f) {
        c.draft_top_p = 0.0f;
    } else if (c.draft_top_p > 1.0f) {
        c.draft_top_p = 1.0f;
    }
}

/* Parse `key=value` lines (`#` comments) over `base`; unknown keys are ignored (shared with the
 * runtime's own spec tuning keys). `df2_depth_temp_scales` lists up to 8 comma-separated values;
 * depths it does not list stay 1.0. */
inline VegaDf2DraftCalibration df2_cal_parse_file(std::FILE* fp, const VegaDf2DraftCalibration& base) noexcept {
    VegaDf2DraftCalibration out = base;
    char line[256];
    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        if (char* hash = std::strchr(line, '#')) *hash = '\0';
        char* eq = std::strchr(line, '=');
        if (eq == nullptr) continue;
        *eq = '\0';
        char* key = line;
        while (*key == ' ' || *key == '\t') ++key;
        char* kend = eq;
        while (kend > key && (kend[-1] == ' ' || kend[-1] == '\t')) --kend;
        *kend = '\0';
        const char* val = eq + 1;
        if (std::strcmp(key, "df2_temp_scale") == 0) {
            char* end = nullptr;
            const float f = std::strtof(val, &end);
            if (end != val) out.temp_scale = f;
        } else if (std::strcmp(key, "df2_draft_top_p") == 0) {
            char* end = nullptr;
            const float f = std::strtof(val, &end);
            if (end != val) out.draft_top_p = f;
        } else if (std::strcmp(key, "df2_depth_temp_scales") == 0) {
            float d[kDf2CalDepths];
            for (int i = 0; i < kDf2CalDepths; ++i) d[i] = 1.0f;
            const char* cur = val;
            int n = 0;
            bool ok = true;
            while (n < kDf2CalDepths) {
                char* end = nullptr;
                const float f = std::strtof(cur, &end);
                if (end == cur) {
                    ok = (n > 0);
                    break;
                }
                d[n++] = f;
                while (*end == ' ' || *end == '\t') ++end;
                if (*end != ',') break;
                cur = end + 1;
            }
            if (ok) {
                for (int i = 0; i < kDf2CalDepths; ++i) out.depth_temp_scales[i] = d[i];
            }
        }
    }
    df2_cal_sanitize(out);
    return out;
}

struct Df2CalState {
    std::mutex mu;
    bool init = false;
    const char* tune_path = nullptr;
    VegaDf2DraftCalibration base{};
    VegaDf2DraftCalibration cur{};
    std::chrono::steady_clock::time_point next_check{};
    bool file_seen = false;
    struct timespec mtime {};
    off_t size = 0;
    ino_t ino = 0;
};

inline Df2CalState& df2_cal_state() noexcept {
    static Df2CalState s;
    return s;
}

/* Caller holds `s.mu`. */
inline void df2_cal_init_locked(Df2CalState& s) noexcept {
    if (s.init) return;
    s.init = true;
    const char* tp = std::getenv("VEGART_SPEC_TUNING_FILE");
    s.tune_path = (tp != nullptr && tp[0] != '\0') ? tp : nullptr;
    s.base = df2_cal_identity();
    if (const char* v = std::getenv("VEGART_DF2_DRAFT_TEMP_SCALE")) {
        char* end = nullptr;
        const float f = std::strtof(v, &end);
        if (end != v) s.base.temp_scale = f;
    }
    df2_cal_sanitize(s.base);
    s.cur = s.base;
}

/* Caller holds `s.mu`. Re-reads the tuning file when forced or when its stat identity changed. */
inline void df2_cal_refresh_locked(Df2CalState& s, bool force) noexcept {
    if (s.tune_path == nullptr) {
        s.cur = s.base;
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (!force && now < s.next_check) return;
    s.next_check = now + std::chrono::milliseconds(500);
    struct stat sb {};
    if (::stat(s.tune_path, &sb) != 0) {
        if (s.file_seen || force) {
            s.file_seen = false;
            s.cur = s.base;
        }
        return;
    }
    const bool same = s.file_seen && sb.st_mtim.tv_sec == s.mtime.tv_sec &&
                      sb.st_mtim.tv_nsec == s.mtime.tv_nsec && sb.st_size == s.size && sb.st_ino == s.ino;
    if (same && !force) return;
    if (std::FILE* fp = std::fopen(s.tune_path, "r")) {
        s.cur = df2_cal_parse_file(fp, s.base);
        std::fclose(fp);
        s.file_seen = true;
        s.mtime = sb.st_mtim;
        s.size = sb.st_size;
        s.ino = sb.st_ino;
    } else {
        s.file_seen = false;
        s.cur = s.base;
    }
}

/* Effective calibration for the next draft launch. */
inline VegaDf2DraftCalibration df2_draft_calibration() noexcept {
    Df2CalState& s = df2_cal_state();
    std::lock_guard<std::mutex> lk(s.mu);
    df2_cal_init_locked(s);
    df2_cal_refresh_locked(s, false);
    return s.cur;
}

/* Per-depth draft temperature multipliers `clamp(temp_scale * depth[i])` (index `>= kDf2MaxDraft` unused). */
inline void df2_cal_depth_multipliers(const VegaDf2DraftCalibration& c, float* out) noexcept {
    for (int i = 0; i < kDf2CalDepths; ++i) out[i] = df2_clamp_tscale(c.temp_scale * c.depth_temp_scales[i]);
}

/* Draft-side top_p for a slot whose request asks for `req_top_p`. */
inline float df2_cal_top_p(const VegaDf2DraftCalibration& c, float req_top_p) noexcept {
    return (c.draft_top_p > 0.0f) ? c.draft_top_p : req_top_p;
}

/*
 * High-occupancy 16-lane sub-warp Q4_0 tiled GEMM with precomputed `xsum`:
 *   - 16 output rows/CTA (`0%` idle lanes across `n_in ∈ {2560, 4096, 7680, 12800}`!).
 *   - Uses `kTile = 64` (`NCOLS <= 4`), `kTile = 32` (`NCOLS <= 8`), `kTile = 16` (`NCOLS > 8`)
 *     -> `<= 10.2 KiB` LDS (6 CTAs/CU!), 100% staging thread utilization, 2-4x fewer barriers, 0 ULP exact!
 */
template <int NCOLS>
__global__ void __launch_bounds__(256)
df2_gemm_q4_xsum_sw16_kernel(const int8_t* __restrict__ wq_tiled,
                             const uint16_t* __restrict__ wd_tiled,
                             const int8_t* __restrict__ xq,
                             const float* __restrict__ xd,
                             const int16_t* __restrict__ xsum,
                             float* __restrict__ y,
                             int n_in, int n_out, int ncols_actual) {
    constexpr int kTile = (NCOLS <= 4) ? 64 : ((NCOLS <= 8) ? 32 : 16);
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];
    __shared__ int s_xs[NCOLS][kTile];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;   /* 0..15 output rows */
    const int lane = tid & 15; /* 0..15 sub32 lanes */
    const int row = static_cast<int>(blockIdx.x) * 16 + sw;
    const int n_blks = n_in >> 5;
    const bool vr = (row < n_out);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    const int4* wq_row = reinterpret_cast<const int4*>(wq_tiled) + static_cast<size_t>(row) * n_blks;
    const uint16_t* wd_row = wd_tiled + static_cast<size_t>(row) * n_blks;

    auto consume = [&](int j, int4 w4, uint16_t wdh) {
        const float wd = f32_from_f16(wdh);
        const int w_lo0 = w4.x & 0x0F0F0F0F, w_hi0 = (w4.x >> 4) & 0x0F0F0F0F;
        const int w_lo1 = w4.y & 0x0F0F0F0F, w_hi1 = (w4.y >> 4) & 0x0F0F0F0F;
        const int w_lo2 = w4.z & 0x0F0F0F0F, w_hi2 = (w4.z >> 4) & 0x0F0F0F0F;
        const int w_lo3 = w4.w & 0x0F0F0F0F, w_hi3 = (w4.w >> 4) & 0x0F0F0F0F;
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const int4 x0 = s_xq0[c][j];
                const int4 x1 = s_xq1[c][j];
                int sumi = 0;
                sumi = vega_sdot4(w_lo0, x0.x, sumi);
                sumi = vega_sdot4(w_hi0, x1.x, sumi);
                sumi = vega_sdot4(w_lo1, x0.y, sumi);
                sumi = vega_sdot4(w_hi1, x1.y, sumi);
                sumi = vega_sdot4(w_lo2, x0.z, sumi);
                sumi = vega_sdot4(w_hi2, x1.z, sumi);
                sumi = vega_sdot4(w_lo3, x0.w, sumi);
                sumi = vega_sdot4(w_hi3, x1.w, sumi);
                const int centered = sumi - (s_xs[c][j] << 3);
                acc[c] = vega_fadd_rn(acc[c], static_cast<float>(centered) * (wd * s_xd[c][j]));
            }
        }
    };

    auto stage = [&](int k0, int tile_len) {
        const int total = ncols_actual * tile_len;
        if (tid < total) {
            const int c = (tile_len == kTile) ? (tid / kTile) : (tid / tile_len);
            const int b = (tile_len == kTile) ? (tid & (kTile - 1)) : (tid - c * tile_len);
            const size_t blk_g = static_cast<size_t>(c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
    };
    df2_q4_tiles<kTile>(wq_row, wd_row, vr, lane, n_blks, stage, consume);

    if (vr) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = df2_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out + row] = sum;
                }
            }
        }
    }
}

/*
 * Half-CTA (128 threads = 8 rows/CTA) 16-lane sub-warp Q4_0 tiled GEMM for small `n_out <= 512`:
 *   - Doubles CU utilization on `selector_proj` (`16 -> 32 CTAs`) with pre-barrier weight prefetch. 0 ULP exact!
 */
template <int NCOLS>
__global__ void __launch_bounds__(128)
df2_gemm_q4_xsum_sw8_kernel(const int8_t* __restrict__ wq_tiled,
                            const uint16_t* __restrict__ wd_tiled,
                            const int8_t* __restrict__ xq,
                            const float* __restrict__ xd,
                            const int16_t* __restrict__ xsum,
                            float* __restrict__ y,
                            int n_in, int n_out, int ncols_actual) {
    constexpr int kTile = (NCOLS <= 4) ? 64 : ((NCOLS <= 8) ? 32 : 16);
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];
    __shared__ int s_xs[NCOLS][kTile];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;   /* 0..7 output rows */
    const int lane = tid & 15; /* 0..15 sub32 lanes */
    const int row = static_cast<int>(blockIdx.x) * 8 + sw;
    const int n_blks = n_in >> 5;
    const bool vr = (row < n_out);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    const int4* wq_row = reinterpret_cast<const int4*>(wq_tiled) + static_cast<size_t>(row) * n_blks;
    const uint16_t* wd_row = wd_tiled + static_cast<size_t>(row) * n_blks;

    auto consume = [&](int j, int4 w4, uint16_t wdh) {
        const float wd = f32_from_f16(wdh);
        const int w_lo0 = w4.x & 0x0F0F0F0F, w_hi0 = (w4.x >> 4) & 0x0F0F0F0F;
        const int w_lo1 = w4.y & 0x0F0F0F0F, w_hi1 = (w4.y >> 4) & 0x0F0F0F0F;
        const int w_lo2 = w4.z & 0x0F0F0F0F, w_hi2 = (w4.z >> 4) & 0x0F0F0F0F;
        const int w_lo3 = w4.w & 0x0F0F0F0F, w_hi3 = (w4.w >> 4) & 0x0F0F0F0F;
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const int4 x0 = s_xq0[c][j];
                const int4 x1 = s_xq1[c][j];
                int sumi = 0;
                sumi = vega_sdot4(w_lo0, x0.x, sumi);
                sumi = vega_sdot4(w_hi0, x1.x, sumi);
                sumi = vega_sdot4(w_lo1, x0.y, sumi);
                sumi = vega_sdot4(w_hi1, x1.y, sumi);
                sumi = vega_sdot4(w_lo2, x0.z, sumi);
                sumi = vega_sdot4(w_hi2, x1.z, sumi);
                sumi = vega_sdot4(w_lo3, x0.w, sumi);
                sumi = vega_sdot4(w_hi3, x1.w, sumi);
                const int centered = sumi - (s_xs[c][j] << 3);
                acc[c] = vega_fadd_rn(acc[c], static_cast<float>(centered) * (wd * s_xd[c][j]));
            }
        }
    };

    auto stage = [&](int k0, int tile_len) {
        const int total = ncols_actual * tile_len;
        for (int idx = tid; idx < total; idx += 128) {
            const int c = (tile_len == kTile) ? (idx / kTile) : (idx / tile_len);
            const int b = (tile_len == kTile) ? (idx & (kTile - 1)) : (idx - c * tile_len);
            const size_t blk_g = static_cast<size_t>(c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
    };
    df2_q4_tiles<kTile>(wq_row, wd_row, vr, lane, n_blks, stage, consume);

    if (vr) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = df2_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out + row] = sum;
                }
            }
        }
    }
}

/*
 * Fused Q+K+V (or K+V when bq==0) Q4_0 tiled GEMM (`grid = bq + 2*bk`, 0 ULP exact):
 *   - Eliminates 2 kernel launches + 2 tail-wave barriers per DFlash2 layer (10/draft, 5/ctx update)
 *     with pre-barrier weight prefetch overlapping HBM2 across `s_barrier`!
 */
template <int NCOLS>
__global__ void __launch_bounds__(256)
df2_gemm_q4_qkv_sw16_kernel(const int8_t* __restrict__ wq_q, const uint16_t* __restrict__ wd_q,
                            float* __restrict__ y_q, int q_out, int bq,
                            const int8_t* __restrict__ wq_k, const uint16_t* __restrict__ wd_k,
                            float* __restrict__ y_k, int kv_out, int bk,
                            const int8_t* __restrict__ wq_v, const uint16_t* __restrict__ wd_v,
                            float* __restrict__ y_v,
                            const int8_t* __restrict__ xq,
                            const float* __restrict__ xd,
                            const int16_t* __restrict__ xsum,
                            int n_in, int ncols_actual) {
    constexpr int kTile = (NCOLS <= 4) ? 64 : ((NCOLS <= 8) ? 32 : 16);
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];
    __shared__ int s_xs[NCOLS][kTile];

    const int bx = static_cast<int>(blockIdx.x);
    const int8_t* wq_tiled;
    const uint16_t* wd_tiled;
    float* y;
    int n_out;
    int local_bx;
    if (bx < bq) {
        wq_tiled = wq_q; wd_tiled = wd_q; y = y_q; n_out = q_out; local_bx = bx;
    } else if (bx < bq + bk) {
        wq_tiled = wq_k; wd_tiled = wd_k; y = y_k; n_out = kv_out; local_bx = bx - bq;
    } else {
        wq_tiled = wq_v; wd_tiled = wd_v; y = y_v; n_out = kv_out; local_bx = bx - bq - bk;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = local_bx * 16 + sw;
    const int n_blks = n_in >> 5;
    const bool vr = (row < n_out);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    const int4* wq_row = reinterpret_cast<const int4*>(wq_tiled) + static_cast<size_t>(row) * n_blks;
    const uint16_t* wd_row = wd_tiled + static_cast<size_t>(row) * n_blks;

    auto consume = [&](int j, int4 w4, uint16_t wdh) {
        const float wd = f32_from_f16(wdh);
        const int w_lo0 = w4.x & 0x0F0F0F0F, w_hi0 = (w4.x >> 4) & 0x0F0F0F0F;
        const int w_lo1 = w4.y & 0x0F0F0F0F, w_hi1 = (w4.y >> 4) & 0x0F0F0F0F;
        const int w_lo2 = w4.z & 0x0F0F0F0F, w_hi2 = (w4.z >> 4) & 0x0F0F0F0F;
        const int w_lo3 = w4.w & 0x0F0F0F0F, w_hi3 = (w4.w >> 4) & 0x0F0F0F0F;
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const int4 x0 = s_xq0[c][j];
                const int4 x1 = s_xq1[c][j];
                int sumi = 0;
                sumi = vega_sdot4(w_lo0, x0.x, sumi);
                sumi = vega_sdot4(w_hi0, x1.x, sumi);
                sumi = vega_sdot4(w_lo1, x0.y, sumi);
                sumi = vega_sdot4(w_hi1, x1.y, sumi);
                sumi = vega_sdot4(w_lo2, x0.z, sumi);
                sumi = vega_sdot4(w_hi2, x1.z, sumi);
                sumi = vega_sdot4(w_lo3, x0.w, sumi);
                sumi = vega_sdot4(w_hi3, x1.w, sumi);
                const int centered = sumi - (s_xs[c][j] << 3);
                acc[c] = vega_fadd_rn(acc[c], static_cast<float>(centered) * (wd * s_xd[c][j]));
            }
        }
    };

    auto stage = [&](int k0, int tile_len) {
        const int total = ncols_actual * tile_len;
        if (tid < total) {
            const int c = (tile_len == kTile) ? (tid / kTile) : (tid / tile_len);
            const int b = (tile_len == kTile) ? (tid & (kTile - 1)) : (tid - c * tile_len);
            const size_t blk_g = static_cast<size_t>(c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
    };
    df2_q4_tiles<kTile>(wq_row, wd_row, vr, lane, n_blks, stage, consume);

    if (vr) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = df2_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out + row] = sum;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
df2_gemm_q4_qkv_sw16_wide32_kernel(const int8_t* __restrict__ wq_q, const uint16_t* __restrict__ wd_q,
                                   float* __restrict__ y_q, int q_out, int bq,
                                   const int8_t* __restrict__ wq_k, const uint16_t* __restrict__ wd_k,
                                   float* __restrict__ y_k, int kv_out, int bk,
                                   const int8_t* __restrict__ wq_v, const uint16_t* __restrict__ wd_v,
                                   float* __restrict__ y_v,
                                   const int8_t* __restrict__ xq,
                                   const float* __restrict__ xd,
                                   const int16_t* __restrict__ xsum,
                                   int n_in, int ncols_actual) {
    __shared__ __align__(16) int4 s_xq0[16][16];
    __shared__ __align__(16) int4 s_xq1[16][16];
    __shared__ float s_xd[16][16];
    __shared__ int s_xs[16][16];

    const int bx = static_cast<int>(blockIdx.x);
    const int8_t* wq_tiled;
    const uint16_t* wd_tiled;
    float* y;
    int n_out;
    int local_bx;
    if (bx < bq) {
        wq_tiled = wq_q; wd_tiled = wd_q; y = y_q; n_out = q_out; local_bx = bx;
    } else if (bx < bq + bk) {
        wq_tiled = wq_k; wd_tiled = wd_k; y = y_k; n_out = kv_out; local_bx = bx - bq;
    } else {
        wq_tiled = wq_v; wd_tiled = wd_v; y = y_v; n_out = kv_out; local_bx = bx - bq - bk;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = local_bx * 16 + sw;
    const int n_blks = n_in >> 5;

    float acc[32];
#pragma unroll
    for (int c = 0; c < 32; ++c) acc[c] = 0.0f;
    const int rem_cols = ncols_actual - 16;

    for (int k0 = 0; k0 < n_blks; k0 += 16) {
        const int tile_len = min(16, n_blks - k0);
        int w_lo0 = 0, w_hi0 = 0, w_lo1 = 0, w_hi1 = 0;
        int w_lo2 = 0, w_hi2 = 0, w_lo3 = 0, w_hi3 = 0;
        float wd = 0.0f;
        const bool valid_w = (row < n_out && lane < tile_len);
        if (valid_w) {
            const size_t w_blk = static_cast<size_t>(row) * n_blks + k0 + lane;
            const int4 w4 = reinterpret_cast<const int4*>(wq_tiled)[w_blk];
            wd = f32_from_f16(wd_tiled[w_blk]);
            w_lo0 = w4.x & 0x0F0F0F0F; w_hi0 = (w4.x >> 4) & 0x0F0F0F0F;
            w_lo1 = w4.y & 0x0F0F0F0F; w_hi1 = (w4.y >> 4) & 0x0F0F0F0F;
            w_lo2 = w4.z & 0x0F0F0F0F; w_hi2 = (w4.z >> 4) & 0x0F0F0F0F;
            w_lo3 = w4.w & 0x0F0F0F0F; w_hi3 = (w4.w >> 4) & 0x0F0F0F0F;
        }

        const int tot0 = 16 * tile_len;
        if (tid < tot0) {
            const int c = (tile_len == 16) ? (tid >> 4) : (tid / tile_len);
            const int b = (tile_len == 16) ? (tid & 15) : (tid - c * tile_len);
            const size_t blk_g = static_cast<size_t>(c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
        __syncthreads();
        if (valid_w) {
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int4 x0 = s_xq0[c][lane];
                const int4 x1 = s_xq1[c][lane];
                int sumi = 0;
                sumi = vega_sdot4(w_lo0, x0.x, sumi); sumi = vega_sdot4(w_hi0, x1.x, sumi);
                sumi = vega_sdot4(w_lo1, x0.y, sumi); sumi = vega_sdot4(w_hi1, x1.y, sumi);
                sumi = vega_sdot4(w_lo2, x0.z, sumi); sumi = vega_sdot4(w_hi2, x1.z, sumi);
                sumi = vega_sdot4(w_lo3, x0.w, sumi); sumi = vega_sdot4(w_hi3, x1.w, sumi);
                const int centered = sumi - (s_xs[c][lane] << 3);
                acc[c] = vega_fadd_rn(acc[c], static_cast<float>(centered) * (wd * s_xd[c][lane]));
            }
        }
        __syncthreads();

        const int tot1 = rem_cols * tile_len;
        if (tid < tot1) {
            const int c = (tile_len == 16) ? (tid >> 4) : (tid / tile_len);
            const int b = (tile_len == 16) ? (tid & 15) : (tid - c * tile_len);
            const size_t blk_g = static_cast<size_t>(16 + c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
        __syncthreads();
        if (valid_w) {
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c < rem_cols) {
                    const int4 x0 = s_xq0[c][lane];
                    const int4 x1 = s_xq1[c][lane];
                    int sumi = 0;
                    sumi = vega_sdot4(w_lo0, x0.x, sumi); sumi = vega_sdot4(w_hi0, x1.x, sumi);
                    sumi = vega_sdot4(w_lo1, x0.y, sumi); sumi = vega_sdot4(w_hi1, x1.y, sumi);
                    sumi = vega_sdot4(w_lo2, x0.z, sumi); sumi = vega_sdot4(w_hi2, x1.z, sumi);
                    sumi = vega_sdot4(w_lo3, x0.w, sumi); sumi = vega_sdot4(w_hi3, x1.w, sumi);
                    const int centered = sumi - (s_xs[c][lane] << 3);
                    acc[16 + c] = vega_fadd_rn(acc[16 + c], static_cast<float>(centered) * (wd * s_xd[c][lane]));
                }
            }
        }
        __syncthreads();
    }

    if (row < n_out) {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            if (c < ncols_actual) {
                const float sum = df2_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out + row] = sum;
                }
            }
        }
    }
}

/*
 * Fused Gate + Up + SwiGLU Q4_0 tiled GEMM (`NCOLS <= 16`, 0 ULP exact to 3 separate kernels!):
 *   - Stages `xq/xd/xsum` in LDS ONCE for both gate & up, eliminates `gate`/`up` intermediate HBM2
 *     writes+reads (2.5 MiB/draft), and eliminates 10 launches + 10 global barriers per draft!
 */
template <int NCOLS>
__global__ void __launch_bounds__(256, (NCOLS <= 8) ? 4 : 2)
df2_gemm_q4_gate_up_swiglu_sw16_kernel(const int8_t* __restrict__ wq_g, const uint16_t* __restrict__ wd_g,
                                       const int8_t* __restrict__ wq_u, const uint16_t* __restrict__ wd_u,
                                       const int8_t* __restrict__ xq,
                                       const float* __restrict__ xd,
                                       const int16_t* __restrict__ xsum,
                                       float* __restrict__ y_swiglu,
                                       int n_in, int n_out, int ncols_actual) {
    constexpr int kTile = (NCOLS <= 4) ? 64 : ((NCOLS <= 8) ? 32 : 16);
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];
    __shared__ int s_xs[NCOLS][kTile];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * 16 + sw;
    const int n_blks = n_in >> 5;

    float acc_g[NCOLS];
    float acc_u[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        acc_g[c] = 0.0f;
        acc_u[c] = 0.0f;
    }

    for (int k0 = 0; k0 < n_blks; k0 += kTile) {
        const int tile_len = min(kTile, n_blks - k0);
        const int total = ncols_actual * tile_len;
        if (tid < total) {
            const int c = (tile_len == kTile) ? (tid / kTile) : (tid / tile_len);
            const int b = (tile_len == kTile) ? (tid & (kTile - 1)) : (tid - c * tile_len);
            const size_t blk_g = static_cast<size_t>(c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
        __syncthreads();

        if (row < n_out) {
            for (int j = lane; j < tile_len; j += 16) {
                const size_t w_blk = static_cast<size_t>(row) * n_blks + k0 + j;
                {
                    const int4 w4_g = reinterpret_cast<const int4*>(wq_g)[w_blk];
                    const uint16_t wdh_g = wd_g[w_blk];
                    const float wd = f32_from_f16(wdh_g);
                    const int w_lo0 = w4_g.x & 0x0F0F0F0F, w_hi0 = (w4_g.x >> 4) & 0x0F0F0F0F;
                    const int w_lo1 = w4_g.y & 0x0F0F0F0F, w_hi1 = (w4_g.y >> 4) & 0x0F0F0F0F;
                    const int w_lo2 = w4_g.z & 0x0F0F0F0F, w_hi2 = (w4_g.z >> 4) & 0x0F0F0F0F;
                    const int w_lo3 = w4_g.w & 0x0F0F0F0F, w_hi3 = (w4_g.w >> 4) & 0x0F0F0F0F;
#pragma unroll
                    for (int c = 0; c < NCOLS; ++c) {
                        if (c < ncols_actual) {
                            const int4 x0 = s_xq0[c][j];
                            const int4 x1 = s_xq1[c][j];
                            int sumi = 0;
                            sumi = vega_sdot4(w_lo0, x0.x, sumi); sumi = vega_sdot4(w_hi0, x1.x, sumi);
                            sumi = vega_sdot4(w_lo1, x0.y, sumi); sumi = vega_sdot4(w_hi1, x1.y, sumi);
                            sumi = vega_sdot4(w_lo2, x0.z, sumi); sumi = vega_sdot4(w_hi2, x1.z, sumi);
                            sumi = vega_sdot4(w_lo3, x0.w, sumi); sumi = vega_sdot4(w_hi3, x1.w, sumi);
                            const int centered = sumi - (s_xs[c][j] << 3);
                            acc_g[c] = vega_fadd_rn(acc_g[c], static_cast<float>(centered) * (wd * s_xd[c][j]));
                        }
                    }
                }
                {
                    const int4 w4_u = reinterpret_cast<const int4*>(wq_u)[w_blk];
                    const uint16_t wdh_u = wd_u[w_blk];
                    const float wd = f32_from_f16(wdh_u);
                    const int w_lo0 = w4_u.x & 0x0F0F0F0F, w_hi0 = (w4_u.x >> 4) & 0x0F0F0F0F;
                    const int w_lo1 = w4_u.y & 0x0F0F0F0F, w_hi1 = (w4_u.y >> 4) & 0x0F0F0F0F;
                    const int w_lo2 = w4_u.z & 0x0F0F0F0F, w_hi2 = (w4_u.z >> 4) & 0x0F0F0F0F;
                    const int w_lo3 = w4_u.w & 0x0F0F0F0F, w_hi3 = (w4_u.w >> 4) & 0x0F0F0F0F;
#pragma unroll
                    for (int c = 0; c < NCOLS; ++c) {
                        if (c < ncols_actual) {
                            const int4 x0 = s_xq0[c][j];
                            const int4 x1 = s_xq1[c][j];
                            int sumi = 0;
                            sumi = vega_sdot4(w_lo0, x0.x, sumi); sumi = vega_sdot4(w_hi0, x1.x, sumi);
                            sumi = vega_sdot4(w_lo1, x0.y, sumi); sumi = vega_sdot4(w_hi1, x1.y, sumi);
                            sumi = vega_sdot4(w_lo2, x0.z, sumi); sumi = vega_sdot4(w_hi2, x1.z, sumi);
                            sumi = vega_sdot4(w_lo3, x0.w, sumi); sumi = vega_sdot4(w_hi3, x1.w, sumi);
                            const int centered = sumi - (s_xs[c][j] << 3);
                            acc_u[c] = vega_fadd_rn(acc_u[c], static_cast<float>(centered) * (wd * s_xd[c][j]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < n_out) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float g = df2_subwarp16_sum(acc_g[c]);
                const float u = df2_subwarp16_sum(acc_u[c]);
                if (lane == 0) {
                    y_swiglu[static_cast<size_t>(c) * n_out + row] = (g / (1.0f + expf(-g))) * u;
                }
            }
        }
    }
}

/*
 * Lever 2A fused Gate + Up + SwiGLU + Q8-xsum Q4_0 GEMM (`ncols <= 16`, `n_out % 32 == 0`), `down_proj` ready:
 *   - 512 threads = 32 output rows/CTA (one 16-lane sub-warp per row, exactly as `..._swiglu_sw16`), so each CTA owns
 *     whole 32-element quant blocks of the SwiGLU output: SwiGLU -> LDS -> wave32 amax/round/xsum -> `yq/yd/ysum`.
 *     Drops the `swiglu_buf` HBM write + read and the `df2_quant_rows_xsum` launch (5 launches/draft).
 *   - All gate+up weights of a tile are issued BEFORE the staging barrier (the `sw16` kernel loads them after it,
 *     one dependent round trip per 16 blocks); `kTile == 64` keeps 2 block pairs in flight (rolling).
 *   - Bitwise identical to `df2_gemm_q4_gate_up_swiglu_sw16_kernel` + `df2_quant_rows_xsum_kernel`: same lane/block
 *     order, same 16-lane reduction, same SwiGLU expression, same `q8_1_quant` + xsum on the same 32 values.
 *   - `yq/yd/ysum` must not alias `xq/xd/xsum` (other CTAs still stage them).
 */
template <int NCOLS>
__global__ void __launch_bounds__(512, 4)
df2_gemm_q4_gate_up_swiglu_q8_kernel(const int8_t* __restrict__ wq_g, const uint16_t* __restrict__ wd_g,
                                     const int8_t* __restrict__ wq_u, const uint16_t* __restrict__ wd_u,
                                     const int8_t* __restrict__ xq,
                                     const float* __restrict__ xd,
                                     const int16_t* __restrict__ xsum,
                                     int8_t* __restrict__ yq,
                                     float* __restrict__ yd,
                                     int16_t* __restrict__ ysum,
                                     int n_in, int n_out, int ncols_actual) {
    constexpr int kTile = (NCOLS <= 4) ? 64 : ((NCOLS <= 8) ? 32 : 16);
    constexpr int kJ = kTile / 16;
    constexpr int kLive = (kJ < 2) ? kJ : 2; /* block pairs in flight per lane */
    constexpr bool kUpEarly = (NCOLS <= 8);
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];
    __shared__ int s_xs[NCOLS][kTile];
    __shared__ float s_y[NCOLS][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;   /* 0..31 output rows */
    const int lane = tid & 15; /* 0..15 sub32 lanes */
    const int row = static_cast<int>(blockIdx.x) * 32 + sw;
    const int n_blks = n_in >> 5;

    float acc_g[NCOLS];
    float acc_u[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        acc_g[c] = 0.0f;
        acc_u[c] = 0.0f;
    }

    /* One 32-bit block index shared by the 4 weight streams (SGPR bases): `n_out * n_in / 32 < 2^31`. */
    const int4* wg4 = reinterpret_cast<const int4*>(wq_g);
    const int4* wu4 = reinterpret_cast<const int4*>(wq_u);
    const uint32_t row_blk0 = static_cast<uint32_t>(row) * static_cast<uint32_t>(n_blks);

    auto consume = [&](int j, int4 w4, uint16_t wdh, float (&acc)[NCOLS]) {
        const float wd = f32_from_f16(wdh);
        const int w_lo0 = w4.x & 0x0F0F0F0F, w_hi0 = (w4.x >> 4) & 0x0F0F0F0F;
        const int w_lo1 = w4.y & 0x0F0F0F0F, w_hi1 = (w4.y >> 4) & 0x0F0F0F0F;
        const int w_lo2 = w4.z & 0x0F0F0F0F, w_hi2 = (w4.z >> 4) & 0x0F0F0F0F;
        const int w_lo3 = w4.w & 0x0F0F0F0F, w_hi3 = (w4.w >> 4) & 0x0F0F0F0F;
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const int4 x0 = s_xq0[c][j];
                const int4 x1 = s_xq1[c][j];
                int sumi = 0;
                sumi = vega_sdot4(w_lo0, x0.x, sumi); sumi = vega_sdot4(w_hi0, x1.x, sumi);
                sumi = vega_sdot4(w_lo1, x0.y, sumi); sumi = vega_sdot4(w_hi1, x1.y, sumi);
                sumi = vega_sdot4(w_lo2, x0.z, sumi); sumi = vega_sdot4(w_hi2, x1.z, sumi);
                sumi = vega_sdot4(w_lo3, x0.w, sumi); sumi = vega_sdot4(w_hi3, x1.w, sumi);
                const int centered = sumi - (s_xs[c][j] << 3);
                acc[c] = vega_fadd_rn(acc[c], static_cast<float>(centered) * (wd * s_xd[c][j]));
            }
        }
    };

    for (int k0 = 0; k0 < n_blks; k0 += kTile) {
        const int tile_len = min(kTile, n_blks - k0);
        const int total = ncols_actual * tile_len; /* <= 256 < 512 threads */
        if (tid < total) {
            const int c = (tile_len == kTile) ? (tid / kTile) : (tid / tile_len);
            const int b = (tile_len == kTile) ? (tid & (kTile - 1)) : (tid - c * tile_len);
            const size_t blk_g = static_cast<size_t>(c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
        /* Pre-barrier gate+up weight prefetch (flies across s_barrier without stalling ds_write). With 32 accumulators
         * (`NCOLS > 8`) only the gate block is held across the barrier; its up block is issued right after it and
         * lands while the gate block is consumed (keeps `<16>` at <= 64 VGPRs, 0 B spill). */
        int4 wg[kLive], wu[kLive];
        uint16_t dg[kLive], du[kLive];
#pragma unroll
        for (int p = 0; p < kLive; ++p) {
            const int j = lane + 16 * p;
            wg[p] = make_int4(0, 0, 0, 0);
            wu[p] = make_int4(0, 0, 0, 0);
            dg[p] = 0;
            du[p] = 0;
            if (j < tile_len) {
                wg[p] = wg4[row_blk0 + static_cast<uint32_t>(k0 + j)];
                dg[p] = wd_g[row_blk0 + static_cast<uint32_t>(k0 + j)];
                if constexpr (kUpEarly) {
                    wu[p] = wu4[row_blk0 + static_cast<uint32_t>(k0 + j)];
                    du[p] = wd_u[row_blk0 + static_cast<uint32_t>(k0 + j)];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int jj = 0; jj < kJ; ++jj) {
            const int j = lane + 16 * jj;
            const int p = jj % kLive;
            if (j < tile_len) {
                if constexpr (!kUpEarly) {
                    wu[p] = wu4[row_blk0 + static_cast<uint32_t>(k0 + j)];
                    du[p] = wd_u[row_blk0 + static_cast<uint32_t>(k0 + j)];
                }
                consume(j, wg[p], dg[p], acc_g);
                consume(j, wu[p], du[p], acc_u);
            }
            if (jj + kLive < kJ) { /* rolling refill of the slot just consumed (kTile == 64 only) */
                const int jn = j + 16 * kLive;
                wg[p] = make_int4(0, 0, 0, 0);
                wu[p] = make_int4(0, 0, 0, 0);
                dg[p] = 0;
                du[p] = 0;
                if (jn < tile_len) {
                    wg[p] = wg4[row_blk0 + static_cast<uint32_t>(k0 + jn)];
                    dg[p] = wd_g[row_blk0 + static_cast<uint32_t>(k0 + jn)];
                    wu[p] = wu4[row_blk0 + static_cast<uint32_t>(k0 + jn)];
                    du[p] = wd_u[row_blk0 + static_cast<uint32_t>(k0 + jn)];
                }
            }
        }
        __syncthreads();
    }

    /* SwiGLU per (row, col) -> LDS, then one wave32 quant block per column (rows blockIdx.x*32 .. +31). */
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            const float g = df2_subwarp16_sum(acc_g[c]);
            const float u = df2_subwarp16_sum(acc_u[c]);
            if (lane == 0) {
                s_y[c][sw] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
    __syncthreads();

    const int qc = tid >> 5;   /* 0..15 column */
    const int l32 = tid & 31;  /* 0..31 element of the quant block */
    if (qc < ncols_actual) {
        const float v = s_y[qc][l32];
        const float amax = subwave32_max(fabsf(v));
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const int8_t q = q8_1_quant(v, d, amax);
        yq[static_cast<size_t>(qc) * n_out + static_cast<size_t>(blockIdx.x) * 32 + l32] = q;

        int qsum = static_cast<int>(q);
        qsum += vega_ds_swizzle_i32<0x401F>(qsum);
        qsum += vega_ds_swizzle_i32<0x201F>(qsum);
        qsum += vega_ds_swizzle_i32<0x101F>(qsum);
        qsum += vega_ds_swizzle_i32<0x081F>(qsum);
        qsum += vega_ds_swizzle_i32<0x041F>(qsum);
        if (l32 == 0) {
            const size_t blk = static_cast<size_t>(qc) * static_cast<size_t>(n_out >> 5) + blockIdx.x;
            yd[blk] = d;
            ysum[blk] = static_cast<int16_t>(qsum);
        }
    }
}

__global__ void __launch_bounds__(256)
df2_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                  float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

/*
 * Single-weight-sweep 4-slot (`ncols ∈ 17..32`) Q4_0 tiled GEMM with 2x16-col LDS staging:
 *   - Keeps LDS at `10.2 KiB` (6 CTAs/CU!) while sweeping ALL 5-layer DFlash2 Q4_0 weights ONCE
 *     across 4 concurrent slots (`32` rows) -> ~2x faster `conc=8` DFlash2 drafting, 0 ULP exact!
 */
__global__ void __launch_bounds__(256)
df2_gemm_q4_xsum_sw16_wide32_kernel(const int8_t* __restrict__ wq_tiled,
                                    const uint16_t* __restrict__ wd_tiled,
                                    const int8_t* __restrict__ xq,
                                    const float* __restrict__ xd,
                                    const int16_t* __restrict__ xsum,
                                    float* __restrict__ y,
                                    int n_in, int n_out, int ncols_actual) {
    __shared__ __align__(16) int4 s_xq0[16][16];
    __shared__ __align__(16) int4 s_xq1[16][16];
    __shared__ float s_xd[16][16];
    __shared__ int s_xs[16][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * 16 + sw;
    const int n_blks = n_in >> 5;

    float acc[32];
#pragma unroll
    for (int c = 0; c < 32; ++c) acc[c] = 0.0f;

    const int rem_cols = ncols_actual - 16;

    for (int k0 = 0; k0 < n_blks; k0 += 16) {
        const int tile_len = min(16, n_blks - k0);
        int w_lo0 = 0, w_hi0 = 0, w_lo1 = 0, w_hi1 = 0;
        int w_lo2 = 0, w_hi2 = 0, w_lo3 = 0, w_hi3 = 0;
        float wd = 0.0f;
        const bool valid_w = (row < n_out && lane < tile_len);
        if (valid_w) {
            const size_t w_blk = static_cast<size_t>(row) * n_blks + k0 + lane;
            const int4 w4 = reinterpret_cast<const int4*>(wq_tiled)[w_blk];
            wd = f32_from_f16(wd_tiled[w_blk]);
            w_lo0 = w4.x & 0x0F0F0F0F; w_hi0 = (w4.x >> 4) & 0x0F0F0F0F;
            w_lo1 = w4.y & 0x0F0F0F0F; w_hi1 = (w4.y >> 4) & 0x0F0F0F0F;
            w_lo2 = w4.z & 0x0F0F0F0F; w_hi2 = (w4.z >> 4) & 0x0F0F0F0F;
            w_lo3 = w4.w & 0x0F0F0F0F; w_hi3 = (w4.w >> 4) & 0x0F0F0F0F;
        }

        /* Pass 0: columns 0..15 (always all 16 valid since ncols_actual > 16). */
        const int tot0 = 16 * tile_len;
        if (tid < tot0) {
            const int c = (tile_len == 16) ? (tid >> 4) : (tid / tile_len);
            const int b = (tile_len == 16) ? (tid & 15) : (tid - c * tile_len);
            const size_t blk_g = static_cast<size_t>(c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
        __syncthreads();
        if (valid_w) {
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int4 x0 = s_xq0[c][lane];
                const int4 x1 = s_xq1[c][lane];
                int sumi = 0;
                sumi = vega_sdot4(w_lo0, x0.x, sumi); sumi = vega_sdot4(w_hi0, x1.x, sumi);
                sumi = vega_sdot4(w_lo1, x0.y, sumi); sumi = vega_sdot4(w_hi1, x1.y, sumi);
                sumi = vega_sdot4(w_lo2, x0.z, sumi); sumi = vega_sdot4(w_hi2, x1.z, sumi);
                sumi = vega_sdot4(w_lo3, x0.w, sumi); sumi = vega_sdot4(w_hi3, x1.w, sumi);
                const int centered = sumi - (s_xs[c][lane] << 3);
                acc[c] = vega_fadd_rn(acc[c], static_cast<float>(centered) * (wd * s_xd[c][lane]));
            }
        }
        __syncthreads();

        /* Pass 1: columns 16..ncols_actual-1 reusing the SAME unpacked w_lo/w_hi/wd in VGPRs! */
        const int tot1 = rem_cols * tile_len;
        if (tid < tot1) {
            const int c = (tile_len == 16) ? (tid >> 4) : (tid / tile_len);
            const int b = (tile_len == 16) ? (tid & 15) : (tid - c * tile_len);
            const size_t blk_g = static_cast<size_t>(16 + c) * n_blks + k0 + b;
            const int4* src4 = reinterpret_cast<const int4*>(xq + blk_g * 32);
            s_xq0[c][b] = src4[0];
            s_xq1[c][b] = src4[1];
            s_xd[c][b] = xd[blk_g];
            s_xs[c][b] = static_cast<int>(xsum[blk_g]);
        }
        __syncthreads();
        if (valid_w) {
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c < rem_cols) {
                    const int4 x0 = s_xq0[c][lane];
                    const int4 x1 = s_xq1[c][lane];
                    int sumi = 0;
                    sumi = vega_sdot4(w_lo0, x0.x, sumi); sumi = vega_sdot4(w_hi0, x1.x, sumi);
                    sumi = vega_sdot4(w_lo1, x0.y, sumi); sumi = vega_sdot4(w_hi1, x1.y, sumi);
                    sumi = vega_sdot4(w_lo2, x0.z, sumi); sumi = vega_sdot4(w_hi2, x1.z, sumi);
                    sumi = vega_sdot4(w_lo3, x0.w, sumi); sumi = vega_sdot4(w_hi3, x1.w, sumi);
                    const int centered = sumi - (s_xs[c][lane] << 3);
                    acc[16 + c] = vega_fadd_rn(acc[16 + c], static_cast<float>(centered) * (wd * s_xd[c][lane]));
                }
            }
        }
        __syncthreads();
    }

    if (row < n_out) {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            if (c < ncols_actual) {
                const float sum = df2_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out + row] = sum;
                }
            }
        }
    }
}

/* By-value POD batch descriptor for up to 4 concurrent DFlash2 draft slots (0 extra device allocs).
 * The sampling fields drive the stochastic proposal walk (temps[bi] <= 0 = greedy argmax); `top_ps`
 * are the calibrated draft-side values and `depth_tscale[i]` multiplies draft row i's temperature
 * (uploaded with every draft, so a captured graph follows live calibration changes). */
struct Df2SlotBatchArgs {
    uint16_t slot_ids[4];
    int32_t anchor_pos[4];
    uint32_t seed_tokens[4];
    float temps[4];
    float top_ps[4];
    uint32_t top_ks[4];
    uint64_t rng_seeds[4];
    float depth_tscale[kDf2CalDepths];
};

/* Per-slot drafting parameters for the candidate selector walk (temp <= 0 = greedy argmax).
 * Draft row i is keyed at logical position `pos0 + i`, matching verifier row i, and samples its
 * proposal at `temp * tscale[i]` (`tscale[i] == 1` leaves the row bitwise unchanged). */
struct Df2DraftSampling {
    float temp;
    float top_p;
    uint32_t top_k;
    uint32_t pos0;
    uint64_t seed;
    float tscale[kDf2CalDepths];
};

/* Identity per-depth multipliers (uncalibrated draft). */
inline void df2_tscale_identity(float* ts) noexcept {
    for (int i = 0; i < kDf2CalDepths; ++i) ts[i] = 1.0f;
}

/* By-value POD descriptor for batched multi-slot DFlash2 context KV updates (up to 16 tokens). */
struct Df2CtxBatchTokens {
    uint16_t slot_id[16];
    uint32_t src_tok[16];
    int32_t pos[16];
};

__global__ void __launch_bounds__(256)
df2_pack_taps_batch_kernel(const float* __restrict__ s0_taps,
                           const float* __restrict__ s1_taps,
                           Df2CtxBatchTokens tok_map,
                           uint32_t total_batch,
                           int m,
                           int n_embd,
                           float* __restrict__ out_5x) {
    const int64_t total = static_cast<int64_t>(m) * 5 * n_embd;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int64_t row_elems = static_cast<int64_t>(5) * n_embd;
    const int r = static_cast<int>(i / row_elems);
    const int rem = static_cast<int>(i - static_cast<int64_t>(r) * row_elems);
    const int tap = rem / n_embd;
    const int d = rem - tap * n_embd;
    const size_t src_tok = static_cast<size_t>(tok_map.src_tok[r]);
    if (tap < 2) {
        out_5x[i] = s0_taps[(static_cast<size_t>(tap) * total_batch + src_tok) * n_embd + d];
    } else {
        out_5x[i] = s1_taps[(static_cast<size_t>(tap - 2) * total_batch + src_tok) * n_embd + d];
    }
}

__global__ void __launch_bounds__(64)
df2_rope_table_pos_kernel(Df2CtxBatchTokens tok_map, int rows, float theta, float* __restrict__ table) {
    const int r = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    if (r >= rows) return;
    const double inv = pow(static_cast<double>(theta), -static_cast<double>(2 * i) / static_cast<double>(kDf2Hd));
    double ang = static_cast<double>(tok_map.pos[r]) * inv;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s = 0.0f, c = 1.0f;
    sincosf(static_cast<float>(ang), &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void __launch_bounds__(128)
df2_kv_ring_write_batch_kernel(const float* __restrict__ kin,
                               const float* __restrict__ vin,
                               const float* __restrict__ gk,
                               Df2CtxBatchTokens tok_map,
                               const float* __restrict__ rope_tab,
                               uint16_t* __restrict__ kv_rings_base,
                               size_t per_slot_elems,
                               size_t layer_k_off,
                               size_t per_layer_half,
                               int ring_slots,
                               int kv_heads,
                               float eps,
                               int64_t* __restrict__ ring_tags_base,
                               const int32_t* __restrict__ slot_epochs_base,
                               int write_tags) {
    __shared__ float s_wave[2];
    __shared__ float s_y[kDf2Hd];

    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); /* 0..127 */

    const float x = kin[(static_cast<size_t>(r) * kv_heads + h) * kDf2Hd + d];
    const float sq = wave64_sum(vega_fmul_rn(x, x));
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float ss = vega_fadd_rn(s_wave[0], s_wave[1]);
    const float v = x * rsqrtf(ss / static_cast<float>(kDf2Hd) + eps) * gk[d];
    s_y[d] = v;
    __syncthreads();

    const int pair = d & 63;
    const float c = rope_tab[(r * 2 + 0) * 64 + pair];
    const float sn = rope_tab[(r * 2 + 1) * 64 + pair];
    const float rot = (d < 64) ? (v * c - s_y[d + 64] * sn) : (v * c + s_y[d - 64] * sn);

    const uint16_t sid = tok_map.slot_id[r];
    const int32_t pos = tok_map.pos[r];
    const int rslot = pos % ring_slots;
    uint16_t* slot_kv = kv_rings_base + static_cast<size_t>(sid) * per_slot_elems + layer_k_off;
    const size_t at = (static_cast<size_t>(h) * ring_slots + rslot) * kDf2Hd + d;
    slot_kv[at] = f16_from_f32(fminf(fmaxf(rot, -65504.0f), 65504.0f));
    const float vv = vin[(static_cast<size_t>(r) * kv_heads + h) * kDf2Hd + d];
    slot_kv[per_layer_half + at] = f16_from_f32(fminf(fmaxf(vv, -65504.0f), 65504.0f));

    if (write_tags != 0 && h == 0 && d == 0) {
        const int64_t ep = static_cast<int64_t>(slot_epochs_base[sid]);
        ring_tags_base[static_cast<size_t>(sid) * ring_slots + rslot] =
            (ep << 32) | static_cast<int64_t>(static_cast<uint32_t>(pos));
    }
}

/* Pack Stage 0 [2, total_batch, n_embd] + Stage 1 [3, total_batch, n_embd] into [m, 5 * n_embd]. */
__global__ void __launch_bounds__(256)
df2_pack_taps_kernel(const float* __restrict__ s0_taps,
                     const float* __restrict__ s1_taps,
                     uint32_t tok_lo,
                     uint32_t total_batch,
                     int m,
                     int n_embd,
                     float* __restrict__ out_5x) {
    const int64_t total = static_cast<int64_t>(m) * 5 * n_embd;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int64_t row_elems = static_cast<int64_t>(5) * n_embd;
    const int r = static_cast<int>(i / row_elems);
    const int rem = static_cast<int>(i - static_cast<int64_t>(r) * row_elems);
    const int tap = rem / n_embd;
    const int d = rem - tap * n_embd;
    const size_t src_tok = static_cast<size_t>(tok_lo + static_cast<uint32_t>(r));
    if (tap < 2) {
        out_5x[i] = s0_taps[(static_cast<size_t>(tap) * total_batch + src_tok) * n_embd + d];
    } else {
        out_5x[i] = s1_taps[(static_cast<size_t>(tap - 2) * total_batch + src_tok) * n_embd + d];
    }
}

/* Compute exact full-128 NeoX RoPE (cos, sin) table [rows, 2, 64] for positions `pos0 + r`. */
__global__ void __launch_bounds__(64)
df2_rope_table_kernel(int32_t pos0, int rows, float theta, float* __restrict__ table) {
    const int r = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x); /* 0..63 */
    if (r >= rows) return;
    const double inv = pow(static_cast<double>(theta), -static_cast<double>(2 * i) / static_cast<double>(kDf2Hd));
    double ang = static_cast<double>(pos0 + r) * inv;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s = 0.0f, c = 1.0f;
    sincosf(static_cast<float>(ang), &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

/* Context KV ring writer: RMSNorm(K) + 128-dim RoPE + head-major FP16 ring store + epoch tag store. */
__global__ void __launch_bounds__(128)
df2_kv_ring_write_kernel(const float* __restrict__ kin,
                         const float* __restrict__ vin,
                         const float* __restrict__ gk,
                         int32_t pos0,
                         const float* __restrict__ rope_tab,
                         uint16_t* __restrict__ kring,
                         uint16_t* __restrict__ vring,
                         int ring_slots,
                         int kv_heads,
                         float eps,
                         int64_t* __restrict__ slot_tags,
                         const int32_t* __restrict__ slot_epoch_ptr) {
    __shared__ float s_wave[2];
    __shared__ float s_y[kDf2Hd];

    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); /* 0..127 */

    const float x = kin[(static_cast<size_t>(r) * kv_heads + h) * kDf2Hd + d];
    const float sq = wave64_sum(vega_fmul_rn(x, x));
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float ss = vega_fadd_rn(s_wave[0], s_wave[1]);
    const float v = x * rsqrtf(ss / static_cast<float>(kDf2Hd) + eps) * gk[d];
    s_y[d] = v;
    __syncthreads();

    const int pair = d & 63;
    const float c = rope_tab[(r * 2 + 0) * 64 + pair];
    const float sn = rope_tab[(r * 2 + 1) * 64 + pair];
    const float rot = (d < 64) ? (v * c - s_y[d + 64] * sn) : (v * c + s_y[d - 64] * sn);

    const int32_t pos = pos0 + r;
    const int rslot = pos % ring_slots;
    const size_t at = (static_cast<size_t>(h) * ring_slots + rslot) * kDf2Hd + d;
    kring[at] = f16_from_f32(fminf(fmaxf(rot, -65504.0f), 65504.0f));
    const float vv = vin[(static_cast<size_t>(r) * kv_heads + h) * kDf2Hd + d];
    vring[at] = f16_from_f32(fminf(fmaxf(vv, -65504.0f), 65504.0f));

    if (slot_tags != nullptr && h == 0 && d == 0) {
        const int64_t ep = static_cast<int64_t>(*slot_epoch_ptr);
        slot_tags[rslot] = (ep << 32) | static_cast<int64_t>(static_cast<uint32_t>(pos));
    }
}

/* Batched fill 8-row block diffusion input token IDs `[anchor, mask x 7]` for `bs` slots in 1 launch. */
__global__ void __launch_bounds__(64)
df2_fill_block_tokens_batch_kernel(Df2SlotBatchArgs batch, uint32_t mask_token, uint32_t* __restrict__ out_toks) {
    const int bi = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    if (i < kDf2Block) {
        out_toks[static_cast<size_t>(bi) * kDf2Block + i] = (i == 0) ? batch.seed_tokens[bi] : mask_token;
    }
}

/* Device-pointer variant for monolithic HIP graph capture (reads `Df2SlotBatchArgs` from scratch header). */
__global__ void __launch_bounds__(64)
df2_fill_block_tokens_batch_dev_kernel(const Df2SlotBatchArgs* __restrict__ batch,
                                       uint32_t mask_token,
                                       uint32_t* __restrict__ out_toks) {
    const int bi = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    if (i < kDf2Block) {
        out_toks[static_cast<size_t>(bi) * kDf2Block + i] = (i == 0) ? batch->seed_tokens[bi] : mask_token;
    }
}

/* Batched full-128 NeoX RoPE table `[bs, kDf2Block, 2, 64]` across `bs` slots in 1 launch. */
__global__ void __launch_bounds__(64)
df2_rope_table_batch_kernel(Df2SlotBatchArgs batch, float theta, float* __restrict__ table) {
    const int r = static_cast<int>(blockIdx.x);
    const int bi = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x); /* 0..63 */
    if (r >= kDf2Block) return;
    const double inv = pow(static_cast<double>(theta), -static_cast<double>(2 * i) / static_cast<double>(kDf2Hd));
    double ang = static_cast<double>(batch.anchor_pos[bi] + r) * inv;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s = 0.0f, c = 1.0f;
    sincosf(static_cast<float>(ang), &s, &c);
    float* tab = table + static_cast<size_t>(bi) * kDf2Block * 128;
    tab[(r * 2 + 0) * 64 + i] = c;
    tab[(r * 2 + 1) * 64 + i] = s;
}

__global__ void __launch_bounds__(64)
df2_rope_table_batch_dev_kernel(const Df2SlotBatchArgs* __restrict__ batch,
                                float theta,
                                float* __restrict__ table) {
    const int r = static_cast<int>(blockIdx.x);
    const int bi = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x); /* 0..63 */
    if (r >= kDf2Block) return;
    const double inv = pow(static_cast<double>(theta), -static_cast<double>(2 * i) / static_cast<double>(kDf2Hd));
    double ang = static_cast<double>(batch->anchor_pos[bi] + r) * inv;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s = 0.0f, c = 1.0f;
    sincosf(static_cast<float>(ang), &s, &c);
    float* tab = table + static_cast<size_t>(bi) * kDf2Block * 128;
    tab[(r * 2 + 0) * 64 + i] = c;
    tab[(r * 2 + 1) * 64 + i] = s;
}

/* Copy + weighted RMSNorm `[rows, cols]` out-of-place (`out[r,c] = rmsnorm(in[r])[c] * gamma[c]`). */
__global__ void __launch_bounds__(256)
df2_rms_norm_out_kernel(const float* __restrict__ x, const float* __restrict__ w,
                        float* __restrict__ y, int rows, int cols, float eps) {
    const int lane = static_cast<int>(threadIdx.x & 63u);
    const int row = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 6);
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * cols;
    float* yr = y + static_cast<size_t>(row) * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 64) {
        acc = vega_fadd_rn(acc, vega_fmul_rn(xr[c], xr[c]));
    }
    acc = wave64_sum(acc);
    float inv = 0.0f;
    if (lane == 0) inv = rsqrtf(acc / static_cast<float>(cols) + eps);
    inv = __shfl(inv, 0, 64);
    for (int c = lane; c < cols; c += 64) {
        yr[c] = (w ? (xr[c] * w[c]) : xr[c]) * inv;
    }
}

/*
 * 4-wave (256-thread/row) Fused RMSNorm + Q8_xsum quantization (`cols % 256 == 0`).
 * Writes both FP32 `y` (needed by conv2) AND quantized `(xq, xd, xsum)` in ONE pass!
 */
__global__ void __launch_bounds__(256)
df2_rms_norm_quant_xsum_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int8_t* __restrict__ xq,
                               float* __restrict__ xd, int16_t* __restrict__ xsum,
                               int rows, int cols, float eps) {
    __shared__ float s_wave[4];
    __shared__ float s_inv;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    if (row >= rows) return;
    const int n_blks = cols >> 5;
    const float* xr = x + static_cast<size_t>(row) * cols;
    float* yr = y + static_cast<size_t>(row) * cols;
    int8_t* xqr = xq + static_cast<size_t>(row) * cols;
    float* xdr = xd + static_cast<size_t>(row) * n_blks;
    int16_t* xsr = xsum + static_cast<size_t>(row) * n_blks;

    float acc = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float xv = xr[c];
        acc = vega_fadd_rn(acc, vega_fmul_rn(xv, xv));
    }
    const float wsum = wave64_sum(acc);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();
    if (tid == 0) {
        const float ss = vega_fadd_rn(vega_fadd_rn(s_wave[0], s_wave[1]), vega_fadd_rn(s_wave[2], s_wave[3]));
        s_inv = rsqrtf(ss / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int c0 = 0; c0 < cols; c0 += 256) {
        const int c = c0 + tid;
        const float v = (w ? (xr[c] * w[c]) : xr[c]) * inv;
        yr[c] = v;
        const float amax = subwave32_max(fabsf(v));
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const int8_t q = q8_1_quant(v, d, amax);
        xqr[c] = q;
        int qsum = static_cast<int>(q);
        qsum += vega_ds_swizzle_i32<0x401F>(qsum);
        qsum += vega_ds_swizzle_i32<0x201F>(qsum);
        qsum += vega_ds_swizzle_i32<0x101F>(qsum);
        qsum += vega_ds_swizzle_i32<0x081F>(qsum);
        qsum += vega_ds_swizzle_i32<0x041F>(qsum);
        if ((tid & 31) == 0) {
            const int blk = c >> 5;
            xdr[blk] = d;
            xsr[blk] = static_cast<int16_t>(qsum);
        }
    }
}

/*
 * Fused Post-Conv2 Residual Update + RMSNorm + Q8_xsum quantization (`grid = dim3(rows, bs), block = 256`):
 *   - Replaces `df2_conv2_batch_kernel` + `df2_rms_norm_quant_xsum_kernel` (cuts 9 launches + 9 global
 *     barriers + 9 full `h` HBM write+read round-trips per draft, 4x more threads/row!).
 */
template <int NI>
__global__ void __launch_bounds__(256)
df2_conv2_resid_norm_quant_xsum_batch_kernel(const float* __restrict__ x_base,
                                             const float* __restrict__ dyn_base,
                                             int dyn_stride,
                                             int dyn_col_off,
                                             const float* __restrict__ conv_base,
                                             float* __restrict__ h_base,
                                             const float* __restrict__ norm_w,
                                             float* __restrict__ xn_base,
                                             int8_t* __restrict__ xq_base,
                                             float* __restrict__ xd_base,
                                             int16_t* __restrict__ xsum_base,
                                             int rows, int H, int group, float eps) {
    constexpr int kMaxPerThr = 16; /* supports H up to 4096 (n_embd=2560 uses 10) */
    __shared__ float s_wave[4];
    __shared__ float s_inv;
    const int b = static_cast<int>(blockIdx.x);
    const int bi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const size_t r_off = static_cast<size_t>(bi) * rows;
    const size_t g_row = r_off + static_cast<size_t>(b);
    const int n_blks = H >> 5;
    /* M9: `NI > 0` = compile-time `H / 256` -> fully unrolled, all loads of both loops issued up front and
     * the 10 per-column quant/xsum swizzle chains interleaved; FP order per element is unchanged. */
    const int n_iters = (NI > 0) ? NI : (H >> 8);
    const int groups = H / group;
    const float* x = x_base + r_off * H;
    const float* dyn_b = dyn_base + g_row * dyn_stride + dyn_col_off;
    float* hr = h_base + g_row * H;
    float* xnr = xn_base + g_row * H;
    int8_t* xqr = xq_base + g_row * H;
    float* xdr = xd_base + g_row * n_blks;
    int16_t* xsr = xsum_base + g_row * n_blks;

    float hv[kMaxPerThr];
    float sq = 0.0f;
    if constexpr (NI > 0) {
        static_assert(NI <= kMaxPerThr, "NI exceeds kMaxPerThr");
        float a0[NI], x0[NI], a1[NI], x1[NI], hold[NI];
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int c = k * 256 + tid;
            const int g = c / group;
            a0[k] = conv_base[c] + dyn_b[g];
            x0[k] = x[static_cast<size_t>(b) * H + c];
            a1[k] = 0.0f;
            x1[k] = 0.0f;
            if (b > 0) {
                a1[k] = conv_base[H + c] + dyn_b[groups + g];
                x1[k] = x[static_cast<size_t>(b - 1) * H + c];
            }
            hold[k] = hr[c];
        }
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int c = k * 256 + tid;
            float acc = fmaf(a0[k], x0[k], 0.0f);
            if (b > 0) {
                acc = fmaf(a1[k], x1[k], acc);
            }
            const float hn = hold[k] + acc;
            hr[c] = hn;
            hv[k] = hn;
            sq = vega_fadd_rn(sq, vega_fmul_rn(hn, hn));
        }
    } else {
        for (int k = 0; k < n_iters; ++k) {
            const int c = k * 256 + tid;
            const int g = c / group;
            float acc = fmaf(conv_base[c] + dyn_b[g], x[static_cast<size_t>(b) * H + c], 0.0f);
            if (b > 0) {
                acc = fmaf(conv_base[H + c] + dyn_b[groups + g], x[static_cast<size_t>(b - 1) * H + c], acc);
            }
            const float hn = hr[c] + acc;
            hr[c] = hn;
            hv[k] = hn;
            sq = vega_fadd_rn(sq, vega_fmul_rn(hn, hn));
        }
    }
    const float wsum = wave64_sum(sq);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();
    if (tid == 0) {
        const float ss = vega_fadd_rn(vega_fadd_rn(s_wave[0], s_wave[1]), vega_fadd_rn(s_wave[2], s_wave[3]));
        s_inv = rsqrtf(ss / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    if constexpr (NI > 0) {
        float v[NI], d[NI];
        int qsum[NI];
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int c = k * 256 + tid;
            v[k] = (norm_w ? (hv[k] * norm_w[c]) : hv[k]) * inv;
            xnr[c] = v[k];
        }
        float amax[NI];
#pragma unroll
        for (int k = 0; k < NI; ++k) amax[k] = subwave32_max(fabsf(v[k]));
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int c = k * 256 + tid;
            d[k] = (amax[k] > 0.0f) ? (amax[k] / 127.0f) : 0.0f;
            const int8_t q = q8_1_quant(v[k], d[k], amax[k]);
            xqr[c] = q;
            qsum[k] = static_cast<int>(q);
        }
#pragma unroll
        for (int k = 0; k < NI; ++k) qsum[k] += vega_ds_swizzle_i32<0x401F>(qsum[k]);
#pragma unroll
        for (int k = 0; k < NI; ++k) qsum[k] += vega_ds_swizzle_i32<0x201F>(qsum[k]);
#pragma unroll
        for (int k = 0; k < NI; ++k) qsum[k] += vega_ds_swizzle_i32<0x101F>(qsum[k]);
#pragma unroll
        for (int k = 0; k < NI; ++k) qsum[k] += vega_ds_swizzle_i32<0x081F>(qsum[k]);
#pragma unroll
        for (int k = 0; k < NI; ++k) qsum[k] += vega_ds_swizzle_i32<0x041F>(qsum[k]);
        if ((tid & 31) == 0) {
#pragma unroll
            for (int k = 0; k < NI; ++k) {
                const int blk = (k * 256 + tid) >> 5;
                xdr[blk] = d[k];
                xsr[blk] = static_cast<int16_t>(qsum[k]);
            }
        }
    } else {
        for (int k = 0; k < n_iters; ++k) {
            const int c = k * 256 + tid;
            const float v = (norm_w ? (hv[k] * norm_w[c]) : hv[k]) * inv;
            xnr[c] = v;
            const float amax = subwave32_max(fabsf(v));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const int8_t q = q8_1_quant(v, d, amax);
            xqr[c] = q;
            int qsum = static_cast<int>(q);
            qsum += vega_ds_swizzle_i32<0x401F>(qsum);
            qsum += vega_ds_swizzle_i32<0x201F>(qsum);
            qsum += vega_ds_swizzle_i32<0x101F>(qsum);
            qsum += vega_ds_swizzle_i32<0x081F>(qsum);
            qsum += vega_ds_swizzle_i32<0x041F>(qsum);
            if ((tid & 31) == 0) {
                const int blk = c >> 5;
                xdr[blk] = d;
                xsr[blk] = static_cast<int16_t>(qsum);
            }
        }
    }
}

inline void launch_df2_conv2_resid_nq(bool unroll, dim3 grid, hipStream_t stream,
                                      const float* x_base, const float* dyn_base, int dyn_stride, int dyn_col_off,
                                      const float* conv_base, float* h_base, const float* norm_w, float* xn_base,
                                      int8_t* xq_base, float* xd_base, int16_t* xsum_base, int rows, int H,
                                      int group, float eps) noexcept {
    if (unroll && H == 2560) {
        hipLaunchKernelGGL((df2_conv2_resid_norm_quant_xsum_batch_kernel<10>), grid, dim3(256), 0, stream,
                           x_base, dyn_base, dyn_stride, dyn_col_off, conv_base, h_base, norm_w, xn_base, xq_base,
                           xd_base, xsum_base, rows, H, group, eps);
    } else {
        hipLaunchKernelGGL((df2_conv2_resid_norm_quant_xsum_batch_kernel<0>), grid, dim3(256), 0, stream,
                           x_base, dyn_base, dyn_stride, dyn_col_off, conv_base, h_base, norm_w, xn_base, xq_base,
                           xd_base, xsum_base, rows, H, group, eps);
    }
}

/*
 * Fused Final RMSNorm + Dual Quant (`head_q8` for target LM head + optional `(xq, xd, xsum)` for selector):
 *   - Replaces `df2_rms_norm_out` + `launch_quantize_q8_1` + `launch_df2_quant_rows_xsum` (`3 -> 1` launch,
 *     zero `fn_all` HBM write + 2x read round-trips!).
 */
__global__ void __launch_bounds__(256)
df2_final_norm_dual_quant_batch_kernel(const float* __restrict__ h_base,
                                       const float* __restrict__ norm_w,
                                       block_q8_1* __restrict__ head_q8,
                                       int8_t* __restrict__ xq_base,
                                       float* __restrict__ xd_base,
                                       int16_t* __restrict__ xsum_base,
                                       int ndraft, int H, float eps) {
    constexpr int kMaxPerThr = 16;
    __shared__ float s_wave[4];
    __shared__ float s_inv;
    const int r = static_cast<int>(blockIdx.x);   /* 0..ndraft-1 */
    const int bi = static_cast<int>(blockIdx.y);  /* 0..bs-1 */
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int lane32 = tid & 31;

    const int n_blks = H >> 5;
    const int n_iters = H >> 8;
    const float* hr = h_base + (static_cast<size_t>(bi) * kDf2Block + 1u + static_cast<size_t>(r)) * H;
    const size_t out_r = static_cast<size_t>(bi) * ndraft + static_cast<size_t>(r);
    block_q8_1* q8_row = head_q8 + out_r * n_blks;
    const bool write_sel = (xq_base != nullptr);
    int8_t* xqr = write_sel ? (xq_base + out_r * H) : nullptr;
    float* xdr = write_sel ? (xd_base + out_r * n_blks) : nullptr;
    int16_t* xsr = write_sel ? (xsum_base + out_r * n_blks) : nullptr;

    float hv[kMaxPerThr];
    float sq = 0.0f;
    for (int k = 0; k < n_iters; ++k) {
        const int c = k * 256 + tid;
        const float xv = hr[c];
        hv[k] = xv;
        sq = vega_fadd_rn(sq, vega_fmul_rn(xv, xv));
    }
    const float wsum = wave64_sum(sq);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();
    if (tid == 0) {
        const float ss = vega_fadd_rn(vega_fadd_rn(s_wave[0], s_wave[1]), vega_fadd_rn(s_wave[2], s_wave[3]));
        s_inv = rsqrtf(ss / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int k = 0; k < n_iters; ++k) {
        const int c = k * 256 + tid;
        const int blk = c >> 5;
        const float v = (norm_w ? (hv[k] * norm_w[c]) : hv[k]) * inv;
        const float amax = subwave32_max(fabsf(v));
        const float fsum = subwave32_sum(v);
        const float d_q8 = q8_1_finite(amax / 127.0f);
        q8_row[blk].qs[lane32] = q8_1_quant(v, d_q8, amax);
        if (lane32 == 0) {
            q8_row[blk].ds = q8_1_ds(d_q8, fsum);
        }
        if (write_sel) {
            const float d_x = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const int8_t qx = q8_1_quant(v, d_x, amax);
            xqr[c] = qx;
            int qsum = static_cast<int>(qx);
            qsum += vega_ds_swizzle_i32<0x401F>(qsum);
            qsum += vega_ds_swizzle_i32<0x201F>(qsum);
            qsum += vega_ds_swizzle_i32<0x101F>(qsum);
            qsum += vega_ds_swizzle_i32<0x081F>(qsum);
            qsum += vega_ds_swizzle_i32<0x041F>(qsum);
            if (lane32 == 0) {
                xdr[blk] = d_x;
                xsr[blk] = static_cast<int16_t>(qsum);
            }
        }
    }
}

/*
 * Fused Pre-Conv2 + Q8_xsum quantization (`8` 32-lane subwaves/CTA, `grid = ((rows*n_blks+7)/8, bs)`):
 *   - Eliminates writing & reading FP32 `xc` completely and cuts 10 launches + 10 global barriers/draft!
 *   - 0 ULP bitwise exact to `df2_conv2_batch_kernel(resid=nullptr)` + `df2_quant_rows_xsum_kernel`.
 */
__global__ void __launch_bounds__(256)
df2_conv2_quant_xsum_batch_kernel(const float* __restrict__ x_base,
                                  const float* __restrict__ dyn_base,
                                  int dyn_stride,
                                  int dyn_col_off,
                                  const float* __restrict__ base,
                                  int8_t* __restrict__ xq_base,
                                  float* __restrict__ xd_base,
                                  int16_t* __restrict__ xsum_base,
                                  int rows, int H, int group) {
    const int bi = static_cast<int>(blockIdx.y);
    const int n_blks = H >> 5;
    const int sub32 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    const int lane32 = static_cast<int>(threadIdx.x) & 31;
    if (sub32 >= rows * n_blks) return;

    const int b = sub32 / n_blks;
    const int blk = sub32 - b * n_blks;
    const int c = blk * 32 + lane32;

    const size_t r_off = static_cast<size_t>(bi) * rows;
    const float* x = x_base + r_off * H;
    const float* dyn = dyn_base + r_off * dyn_stride;
    const int groups = H / group;
    const int g = c / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[static_cast<size_t>(b) * dyn_stride + dyn_col_off + o * groups + g];
        acc = fmaf(k, x[static_cast<size_t>(b - o) * H + c], acc);
    }

    const size_t g_row = r_off + static_cast<size_t>(b);
    const size_t g_blk = g_row * n_blks + static_cast<size_t>(blk);
    const float amax = subwave32_max(fabsf(acc));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const int8_t q = q8_1_quant(acc, d, amax);
    xq_base[g_row * H + c] = q;
    int qsum = static_cast<int>(q);
    qsum += vega_ds_swizzle_i32<0x401F>(qsum);
    qsum += vega_ds_swizzle_i32<0x201F>(qsum);
    qsum += vega_ds_swizzle_i32<0x101F>(qsum);
    qsum += vega_ds_swizzle_i32<0x081F>(qsum);
    qsum += vega_ds_swizzle_i32<0x041F>(qsum);
    if (lane32 == 0) {
        xd_base[g_blk] = d;
        xsum_base[g_blk] = static_cast<int16_t>(qsum);
    }
}

inline int df2_choose_n_splits(uint32_t bs, int max_nkeys) noexcept {
    if (bs == 1u) {
        if (max_nkeys >= 1024) return kDf2AttnMaxSplits; /* 30 * 8 = 240 CTAs = 4.00x60 CUs! */
        if (max_nkeys >= 512)  return 15;                /* 15 * 8 = 120 CTAs = 2.00x60 CUs */
        if (max_nkeys >= 128)  return 7;                 /* 7 * 8 = 56 CTAs in 1 wave! */
        if (max_nkeys >= 32)   return 4;                 /* 4 * 8 = 32 CTAs */
        return 1;
    }
    return (max_nkeys >= 512) ? kDf2AttnMultiSplits : ((max_nkeys >= 128) ? 4 : 1);
}

struct Df2PhaseTimer {
    bool active = false;
    hipStream_t stream = nullptr;
    hipEvent_t ev_a = nullptr;
    hipEvent_t ev_b = nullptr;
    double ms_embed = 0.0;
    double ms_trunk_gemm = 0.0;
    double ms_trunk_attn = 0.0;
    double ms_lm_head = 0.0;
    double ms_topk_sel = 0.0;
    int anchor_pos = 0;
    int n_splits = 1;

    ~Df2PhaseTimer() noexcept {
        if (ev_a != nullptr) { (void)hipEventDestroy(ev_a); ev_a = nullptr; }
        if (ev_b != nullptr) { (void)hipEventDestroy(ev_b); ev_b = nullptr; }
    }

    void init(hipStream_t s, uint32_t num_slots, uint32_t total_draft_rows, int pos, int splits) noexcept {
        static const bool enabled = []() {
            const char* v = std::getenv("VEGART_DF2_PROFILE_ONCE");
            return v != nullptr && v[0] == '1';
        }();
        if (!enabled || num_slots != 1u || total_draft_rows != 7u || pos < 48) return;
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(s, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) return;
        static std::atomic<bool> fired{false};
        if (fired.exchange(true, std::memory_order_relaxed)) return;
        if (hipEventCreate(&ev_a) != hipSuccess || hipEventCreate(&ev_b) != hipSuccess) return;
        stream = s;
        anchor_pos = pos;
        n_splits = splits;
        active = true;
        (void)hipEventRecord(ev_a, stream);
    }

    void mark(double& bucket) noexcept {
        if (!active) return;
        (void)hipEventRecord(ev_b, stream);
        (void)hipEventSynchronize(ev_b);
        float dt = 0.0f;
        (void)hipEventElapsedTime(&dt, ev_a, ev_b);
        bucket += static_cast<double>(dt);
        hipEvent_t tmp = ev_a;
        ev_a = ev_b;
        ev_b = tmp;
    }

    void flush() const noexcept {
        if (!active) return;
        const double total = ms_embed + ms_trunk_gemm + ms_trunk_attn + ms_lm_head + ms_topk_sel;
        std::fprintf(stderr,
                     "[VEGART_DF2_PROFILE] slots=1 draft=7 pos=%d n_splits=%d total=%.3fms | "
                     "embed=%.3f trunk_gemm=%.3f trunk_attn=%.3f lm_head=%.3f topk_sel=%.3f\n",
                     anchor_pos, n_splits, total,
                     ms_embed, ms_trunk_gemm, ms_trunk_attn, ms_lm_head, ms_topk_sel);
    }
};

/* Batched grouped dynamic 2-tap causal convolution across `bs` slots (`blockIdx.y = bi`, 1 launch!). */
__global__ void __launch_bounds__(256)
df2_conv2_batch_kernel(const float* __restrict__ x_base,
                       const float* __restrict__ dyn_base,
                       int dyn_stride,
                       int dyn_col_off,
                       const float* __restrict__ base,
                       const float* __restrict__ resid_base,
                       float* __restrict__ out_base,
                       int rows, int H, int group) {
    const int bi = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= rows * H) return;
    const size_t r_off = static_cast<size_t>(bi) * rows;
    const float* x = x_base + r_off * H;
    const float* dyn = dyn_base + r_off * dyn_stride;
    const float* resid = (resid_base != nullptr) ? (resid_base + r_off * H) : nullptr;
    float* out = out_base + r_off * H;
    const int b = i / H;
    const int c = i - b * H;
    const int groups = H / group;
    const int g = c / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[static_cast<size_t>(b) * dyn_stride + dyn_col_off + o * groups + g];
        acc = fmaf(k, x[static_cast<size_t>(b - o) * H + c], acc);
    }
    out[i] = (resid != nullptr) ? (resid[i] + acc) : acc;
}

/* Batched per (row, head, slot) RMSNorm + full-128 NeoX RoPE (`blockIdx.z = bi`, 1 launch!). */
__global__ void __launch_bounds__(128)
df2_norm_rope_qk_batch_kernel(const float* __restrict__ q_base,
                              const float* __restrict__ k_base,
                              const float* __restrict__ gq,
                              const float* __restrict__ gk,
                              const float* __restrict__ rope_tab_base,
                              float* __restrict__ qo_base,
                              float* __restrict__ ko_base,
                              int q_heads, int kv_heads, float eps) {
    __shared__ float s_wave[2];
    __shared__ float s_y[kDf2Hd];

    const int r = static_cast<int>(blockIdx.x);
    const int hh = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x); /* 0..127 */
    const bool isq = (hh < q_heads);
    const int h = isq ? hh : (hh - q_heads);
    const int heads = isq ? q_heads : kv_heads;
    const size_t r_off = static_cast<size_t>(bi) * kDf2Block;
    const float* in = isq ? (q_base + r_off * (static_cast<size_t>(q_heads) * kDf2Hd))
                          : (k_base + r_off * (static_cast<size_t>(kv_heads) * kDf2Hd));
    const float* gamma = isq ? gq : gk;
    float* out = isq ? (qo_base + r_off * (static_cast<size_t>(q_heads) * kDf2Hd))
                     : (ko_base + r_off * (static_cast<size_t>(kv_heads) * kDf2Hd));
    const float* rope_tab = rope_tab_base + r_off * 128;

    const float x = in[(static_cast<size_t>(r) * heads + h) * kDf2Hd + d];
    const float sq = wave64_sum(vega_fmul_rn(x, x));
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float ss = vega_fadd_rn(s_wave[0], s_wave[1]);
    const float v = x * rsqrtf(ss / static_cast<float>(kDf2Hd) + eps) * gamma[d];
    s_y[d] = v;
    __syncthreads();

    const int pair = d & 63;
    const float c = rope_tab[(r * 2 + 0) * 64 + pair];
    const float sn = rope_tab[(r * 2 + 1) * 64 + pair];
    out[(static_cast<size_t>(r) * heads + h) * kDf2Hd + d] =
        (d < 64) ? (v * c - s_y[d + 64] * sn) : (v * c + s_y[d - 64] * sn);
}

/*
 * Batched Split-K Grouped-8-Row Flash-DF2 Sliding-Window + Bidirectional Attention (0 B spill!):
 *   - Grid = dim3(8 kv_heads, n_splits, bs), Block = 256 threads (4 wave64s = 4 GQA heads/kv_head).
 *   - Runs ALL `bs <= 4` slots in parallel across the 60 CUs in ONE launch!
 */

__device__ __forceinline__ void
df2_attn_splitk_batch_impl(const float* __restrict__ q_base,
                           const uint16_t* __restrict__ kv_rings_base,
                           size_t per_slot_elems,
                           size_t layer_k_off,
                           size_t per_layer_half,
                           const float* __restrict__ kblk_base,
                           const float* __restrict__ vblk_base,
                           uint16_t slot_id,
                           int s,
                           int ring_slots,
                           int window,
                           int q_heads,
                           int kv_heads,
                           const int64_t* __restrict__ ring_tags_base,
                           const int32_t* __restrict__ slot_epochs_base,
                           int8_t* __restrict__ out_xq_base,
                           float* __restrict__ out_xd_base,
                           int16_t* __restrict__ out_xsum_base,
                           float* __restrict__ part_o_base,
                           float* __restrict__ part_m_base,
                           float* __restrict__ part_l_base) {
    /* High-occupancy 8-lane sub-warp Flash-DF2 (`14.7 KiB` LDS -> 4 CTAs/CU = 16 waves/CU, <= 56 VGPRs!):
     *   - Stages `s_q[4][8][16]` once + reuses `s_kv[16][16]` for K then V (V prefetched into 4 VGPRs
     *     overlapping Phase A + B!).
     *   - Phase A computes 8 keys in parallel per wave64 via zero-conflict `ds_read_b128` + 8x `v_dot2_f32_f16`
     *     and 3x `ds_swizzle` (`0` `ds_bpermute` + `48` `ds_swizzle` vs `128` `ds_bpermute` + `640` `ds_swizzle`!).
     *   - Phase C loads 4 softmax weights at once via `float4` `ds_read_b128` (4x fewer LDS reads!). */
    constexpr int kTile = 16;
    __shared__ __align__(16) uint4 s_q[4][kDf2Block][kDf2Hd / 8];
    __shared__ __align__(16) uint4 s_kv[kTile][kDf2Hd / 8];
    __shared__ __align__(16) float s_p[4][kDf2Block][kTile];
    __shared__ float s_m[4][kDf2Block];
    __shared__ float s_l[4][kDf2Block];
    __shared__ float s_corr[4][kDf2Block];
    __shared__ int8_t s_max_row[kTile];

    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int n_splits = static_cast<int>(gridDim.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6; /* 0..3 (GQA head offset) */
    const int lane = tid & 63; /* 0..63 */
    const int gqa = q_heads / kv_heads;
    const bool wave_active = (wave < gqa);
    const int qh = kvh * gqa + wave;

    const size_t r_off = static_cast<size_t>(bi) * kDf2Block;
    const size_t q_dim = static_cast<size_t>(q_heads) * kDf2Hd;
    const size_t kv_dim = static_cast<size_t>(kv_heads) * kDf2Hd;
    const float* q = q_base + r_off * q_dim;
    const uint16_t* kring = kv_rings_base + static_cast<size_t>(slot_id) * per_slot_elems + layer_k_off;
    const int64_t* slot_tags = ring_tags_base + static_cast<size_t>(slot_id) * ring_slots;
    const int64_t ep = static_cast<int64_t>(slot_epochs_base[slot_id]) << 32;

    const int lo = (s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Block;
    const float scale = rsqrtf(static_cast<float>(kDf2Hd));

    const int per_split = (((nkeys + n_splits - 1) / n_splits) + (kTile - 1)) & ~(kTile - 1);
    const int k_begin = split * per_split;
    const int k_end = min(nkeys, k_begin + per_split);

    /* Fast exit for empty tail splits (`n_splits > 1 && k_begin >= k_end`). */
    if (n_splits > 1 && k_begin >= k_end) {
        if (wave_active && lane < kDf2Block) {
            const size_t part_ml_stride = static_cast<size_t>(n_splits) * kDf2Block * q_heads;
            const size_t slot_idx = (static_cast<size_t>(split) * kDf2Block + lane) * q_heads + qh;
            part_m_base[static_cast<size_t>(bi) * part_ml_stride + slot_idx] = -FLT_MAX;
            part_l_base[static_cast<size_t>(bi) * part_ml_stride + slot_idx] = 0.0f;
        }
        return;
    }

    float o0[kDf2Block];
    float o1[kDf2Block];
    f16x2_t* sq_wave_h2 = reinterpret_cast<f16x2_t*>(s_q[wave]);
#pragma unroll
    for (int r = 0; r < kDf2Block; ++r) {
        if (wave_active) {
            const float* qrow = q + (static_cast<size_t>(r) * q_heads + qh) * kDf2Hd;
            sq_wave_h2[r * (kDf2Hd / 2) + lane] =
                vega_pack_f16x2_sat(qrow[2 * lane] * scale, qrow[2 * lane + 1] * scale);
        } else {
            sq_wave_h2[r * (kDf2Hd / 2) + lane] = vega_pack_f16x2(0.0f, 0.0f);
        }
        o0[r] = 0.0f;
        o1[r] = 0.0f;
    }
    if (lane < kDf2Block) {
        s_m[wave][lane] = -FLT_MAX;
        s_l[wave][lane] = 0.0f;
    }
    __syncthreads();

    const int key_grp = lane >> 3; /* 0..7: 8 keys processed in parallel per wave64 */
    const int d_lane = lane & 7;   /* 0..7: each lane owns 2x uint4 = 16 FP16 dims (0 bank conflicts!) */
    const int t_load = tid >> 4;   /* 0..15 */
    const int d8_load = tid & 15;  /* 0..15 */

    for (int k0 = k_begin; k0 < k_end; k0 += kTile) {
        const int n_here = min(kTile, k_end - k0);
        const int base_rslot = (lo + k0) % ring_slots;

        if (tid < kTile) {
            if (tid < n_here) {
                const int k = k0 + tid;
                if (k < nctx) {
                    const int pos = lo + k;
                    int rslot = base_rslot + tid;
                    if (rslot >= ring_slots) rslot -= ring_slots;
                    const bool tag_ok = (slot_tags == nullptr) ||
                                        (slot_tags[rslot] == (ep | static_cast<int64_t>(static_cast<uint32_t>(pos))));
                    const int max_r = pos - s + window;
                    s_max_row[tid] = tag_ok ? static_cast<int8_t>(max(0, min(kDf2Block, max_r))) : static_cast<int8_t>(0);
                } else {
                    s_max_row[tid] = static_cast<int8_t>(kDf2Block); /* Bidirectional block tokens */
                }
            } else {
                s_max_row[tid] = 0;
            }
        }

        /* Cooperatively load K -> `s_kv` (V loaded after Phase B so zero VGPRs live across `expf`!). */
        if (t_load < n_here) {
            const int k = k0 + t_load;
            if (k < nctx) {
                int rslot = base_rslot + t_load;
                if (rslot >= ring_slots) rslot -= ring_slots;
                const size_t at = (static_cast<size_t>(kvh) * ring_slots + rslot) * kDf2Hd + d8_load * 8;
                s_kv[t_load][d8_load] = *reinterpret_cast<const uint4*>(kring + at);
            } else {
                const int bk = k - nctx;
                const size_t at = r_off * kv_dim + (static_cast<size_t>(bk) * kv_heads + kvh) * kDf2Hd + d8_load * 8;
                uint4 ku;
                {
                    const float4 p = *reinterpret_cast<const float4*>(kblk_base + at);
                    ku.x = __builtin_bit_cast(uint32_t, vega_pack_f16x2_sat(p.x, p.y));
                    ku.y = __builtin_bit_cast(uint32_t, vega_pack_f16x2_sat(p.z, p.w));
                }
                {
                    const float4 p = *reinterpret_cast<const float4*>(kblk_base + at + 4);
                    ku.z = __builtin_bit_cast(uint32_t, vega_pack_f16x2_sat(p.x, p.y));
                    ku.w = __builtin_bit_cast(uint32_t, vega_pack_f16x2_sat(p.z, p.w));
                }
                s_kv[t_load][d8_load] = ku;
            }
        }
        __syncthreads();

        if (wave_active) {
            /* Phase A: 8-lane sub-warp QK^T (8 keys in parallel per wave64, 0 ds_bpermute, 3 ds_swizzle!). */
            for (int half_t = 0; half_t < 2; ++half_t) {
                if (half_t * 8 >= n_here) break;
                const int t = half_t * 8 + key_grp;
                const int mr = (t < n_here) ? static_cast<int>(s_max_row[t]) : 0;
                const uint4 kv0 = s_kv[t][d_lane];
                const uint4 kv1 = s_kv[t][d_lane + 8];
                const f16x2_t k0 = __builtin_bit_cast(f16x2_t, kv0.x);
                const f16x2_t k1 = __builtin_bit_cast(f16x2_t, kv0.y);
                const f16x2_t k2 = __builtin_bit_cast(f16x2_t, kv0.z);
                const f16x2_t k3 = __builtin_bit_cast(f16x2_t, kv0.w);
                const f16x2_t k4 = __builtin_bit_cast(f16x2_t, kv1.x);
                const f16x2_t k5 = __builtin_bit_cast(f16x2_t, kv1.y);
                const f16x2_t k6 = __builtin_bit_cast(f16x2_t, kv1.z);
                const f16x2_t k7 = __builtin_bit_cast(f16x2_t, kv1.w);
#pragma nounroll
                for (int r = 0; r < kDf2Block; ++r) {
                    float acc = 0.0f;
                    {
                        const uint4 qv0 = s_q[wave][r][d_lane];
                        acc = vega_fdot2(__builtin_bit_cast(f16x2_t, qv0.x), k0, acc);
                        acc = vega_fdot2(__builtin_bit_cast(f16x2_t, qv0.y), k1, acc);
                        acc = vega_fdot2(__builtin_bit_cast(f16x2_t, qv0.z), k2, acc);
                        acc = vega_fdot2(__builtin_bit_cast(f16x2_t, qv0.w), k3, acc);
                    }
                    {
                        const uint4 qv1 = s_q[wave][r][d_lane + 8];
                        acc = vega_fdot2(__builtin_bit_cast(f16x2_t, qv1.x), k4, acc);
                        acc = vega_fdot2(__builtin_bit_cast(f16x2_t, qv1.y), k5, acc);
                        acc = vega_fdot2(__builtin_bit_cast(f16x2_t, qv1.z), k6, acc);
                        acc = vega_fdot2(__builtin_bit_cast(f16x2_t, qv1.w), k7, acc);
                    }
                    acc = df2_subwarp8_sum(acc);
                    if (d_lane == 0 && t < n_here) {
                        s_p[wave][r][t] = (r < mr) ? acc : -FLT_MAX;
                    }
                }
            }
            asm volatile("" ::: "memory");

            /* Phase B: Parallel 64-lane blocked softmax (4 rows x 16 keys in parallel, 2 passes = 2 expf/lane!). */
            const int sw16 = lane >> 4;
            const int t_lane = lane & 15;
#pragma nounroll
            for (int half = 0; half < 2; ++half) {
                const int r = half * 4 + sw16;
                const float sc = (t_lane < n_here) ? s_p[wave][r][t_lane] : -FLT_MAX;
                float tm = sc;
                tm = fmaxf(tm, vega_ds_swizzle_f32<0x201F>(tm));
                tm = fmaxf(tm, vega_ds_swizzle_f32<0x101F>(tm));
                tm = fmaxf(tm, vega_ds_swizzle_f32<0x081F>(tm));
                tm = fmaxf(tm, vega_ds_swizzle_f32<0x041F>(tm));
                float p = 0.0f;
                if (tm > -1e30f) {
                    const float old_m = s_m[wave][r];
                    const float new_m = fmaxf(old_m, tm);
                    p = (sc > -1e30f) ? expf(sc - new_m) : 0.0f;
                    float tl = p;
                    tl = vega_fadd_rn(tl, vega_ds_swizzle_f32<0x201F>(tl));
                    tl = vega_fadd_rn(tl, vega_ds_swizzle_f32<0x101F>(tl));
                    tl = vega_fadd_rn(tl, vega_ds_swizzle_f32<0x081F>(tl));
                    tl = vega_fadd_rn(tl, vega_ds_swizzle_f32<0x041F>(tl));
                    if (t_lane == 0) {
                        const float corr = (old_m > -1e30f)
                                               ? ((old_m < new_m) ? expf(old_m - new_m) : 1.0f)
                                               : 0.0f;
                        s_m[wave][r] = new_m;
                        s_l[wave][r] = fmaf(s_l[wave][r], corr, tl);
                        s_corr[wave][r] = corr;
                    }
                } else if (t_lane == 0) {
                    s_corr[wave][r] = 1.0f;
                }
                s_p[wave][r][t_lane] = p;
            }
        }
        /* All waves done reading K from `s_kv` -> cooperatively load V into `s_kv`. */
        __syncthreads();
        if (t_load < n_here) {
            const int k = k0 + t_load;
            if (k < nctx) {
                int rslot = base_rslot + t_load;
                if (rslot >= ring_slots) rslot -= ring_slots;
                const size_t at = (static_cast<size_t>(kvh) * ring_slots + rslot) * kDf2Hd + d8_load * 8;
                s_kv[t_load][d8_load] = *reinterpret_cast<const uint4*>(kring + per_layer_half + at);
            } else {
                const int bk = k - nctx;
                const size_t at = r_off * kv_dim + (static_cast<size_t>(bk) * kv_heads + kvh) * kDf2Hd + d8_load * 8;
                uint4 vu;
                {
                    const float4 p = *reinterpret_cast<const float4*>(vblk_base + at);
                    vu.x = __builtin_bit_cast(uint32_t, vega_pack_f16x2_sat(p.x, p.y));
                    vu.y = __builtin_bit_cast(uint32_t, vega_pack_f16x2_sat(p.z, p.w));
                }
                {
                    const float4 p = *reinterpret_cast<const float4*>(vblk_base + at + 4);
                    vu.z = __builtin_bit_cast(uint32_t, vega_pack_f16x2_sat(p.x, p.y));
                    vu.w = __builtin_bit_cast(uint32_t, vega_pack_f16x2_sat(p.z, p.w));
                }
                s_kv[t_load][d8_load] = vu;
            }
        }
        __syncthreads();

        if (wave_active) {
            /* Phase C: Rescale accumulators ONCE per tile + branchless V accumulation! */
#pragma unroll
            for (int r = 0; r < kDf2Block; ++r) {
                const float c = s_corr[wave][r];
                o0[r] *= c;
                o1[r] *= c;
            }
            const f16x2_t* sv_h2 = reinterpret_cast<const f16x2_t*>(s_kv);
            const int n_pairs = n_here >> 1;
#pragma nounroll
            for (int tp = 0; tp < n_pairs; ++tp) {
                const int t0 = tp * 2;
                const f16x2_t vh0 = sv_h2[(t0 + 0) * (kDf2Hd / 2) + lane];
                const f16x2_t vh1 = sv_h2[(t0 + 1) * (kDf2Hd / 2) + lane];
                const float a0 = static_cast<float>(vh0[0]), a1 = static_cast<float>(vh0[1]);
                const float b0 = static_cast<float>(vh1[0]), b1 = static_cast<float>(vh1[1]);
#pragma unroll
                for (int r = 0; r < kDf2Block; ++r) {
                    const float2 p2 = *reinterpret_cast<const float2*>(&s_p[wave][r][t0]);
                    o0[r] = fmaf(p2.x, a0, o0[r]);
                    o1[r] = fmaf(p2.x, a1, o1[r]);
                    o0[r] = fmaf(p2.y, b0, o0[r]);
                    o1[r] = fmaf(p2.y, b1, o1[r]);
                }
            }
            if ((n_here & 1) != 0) {
                const int t = n_here - 1;
                const f16x2_t vh = sv_h2[t * (kDf2Hd / 2) + lane];
                const float vv0 = static_cast<float>(vh[0]);
                const float vv1 = static_cast<float>(vh[1]);
#pragma unroll
                for (int r = 0; r < kDf2Block; ++r) {
                    const float p = s_p[wave][r][t];
                    o0[r] = fmaf(p, vv0, o0[r]);
                    o1[r] = fmaf(p, vv1, o1[r]);
                }
            }
        }
        __syncthreads();
    }

    if (!wave_active) return;

    const int ep_qh = static_cast<int>(blockIdx.x) * (q_heads / kv_heads) + (static_cast<int>(threadIdx.x) >> 6);
    const int d0 = 2 * lane;
    const int d1 = d0 + 1;
    if (n_splits == 1) {
        /* Fused Q8_xsum quantization directly from registers (`16` lanes x 2 floats = 1 exact 32-elem block!):
         * eliminates `ao` HBM write + read and `df2_quant_rows_xsum(ao)` launch (0 ULP bitwise exact!). */
        const int sb = lane >> 4;   /* 0..3 (four 32-elem blocks per 128-dim head) */
        const int l16 = lane & 15;  /* 0..15 */
        const size_t row_blks = static_cast<size_t>(q_heads) * 4u;
#pragma nounroll
        for (int r = 0; r < kDf2Block; ++r) {
            const float lr = s_l[wave][r];
            const float inv_l = (lr > 0.0f) ? (1.0f / lr) : 0.0f;
            const float v0 = o0[r] * inv_l;
            const float v1 = o1[r] * inv_l;
            float amax = fmaxf(fabsf(v0), fabsf(v1));
            amax = fmaxf(amax, vega_ds_swizzle_f32<0x201F>(amax));
            amax = fmaxf(amax, vega_ds_swizzle_f32<0x101F>(amax));
            amax = fmaxf(amax, vega_ds_swizzle_f32<0x081F>(amax));
            amax = fmaxf(amax, vega_ds_swizzle_f32<0x041F>(amax));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const int8_t q0 = q8_1_quant(v0, d, amax);
            const int8_t q1 = q8_1_quant(v1, d, amax);
            int qsum = static_cast<int>(q0) + static_cast<int>(q1);
            qsum += vega_ds_swizzle_i32<0x201F>(qsum);
            qsum += vega_ds_swizzle_i32<0x101F>(qsum);
            qsum += vega_ds_swizzle_i32<0x081F>(qsum);
            qsum += vega_ds_swizzle_i32<0x041F>(qsum);
            const size_t blk_g = (r_off + static_cast<size_t>(r)) * row_blks
                               + static_cast<size_t>(ep_qh) * 4u + static_cast<size_t>(sb);
            out_xq_base[blk_g * 32u + static_cast<size_t>(2 * l16)] = q0;
            out_xq_base[blk_g * 32u + static_cast<size_t>(2 * l16 + 1)] = q1;
            if (l16 == 0) {
                out_xd_base[blk_g] = d;
                out_xsum_base[blk_g] = static_cast<int16_t>(qsum);
            }
        }
    } else {
        const size_t part_ml_stride = static_cast<size_t>(n_splits) * kDf2Block * q_heads;
        float* part_o = part_o_base + static_cast<size_t>(bi) * part_ml_stride * kDf2Hd;
        float* part_m = part_m_base + static_cast<size_t>(bi) * part_ml_stride;
        float* part_l = part_l_base + static_cast<size_t>(bi) * part_ml_stride;
#pragma nounroll
        for (int r = 0; r < kDf2Block; ++r) {
            const size_t slot_idx = (static_cast<size_t>(split) * kDf2Block + r) * q_heads + ep_qh;
            float* po = part_o + slot_idx * kDf2Hd;
            po[d0] = o0[r];
            po[d1] = o1[r];
            if (lane == 0) {
                part_m[slot_idx] = s_m[wave][r];
                part_l[slot_idx] = s_l[wave][r];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
df2_attn_splitk_batch_kernel(const float* __restrict__ q_base,
                             const uint16_t* __restrict__ kv_rings_base,
                             size_t per_slot_elems,
                             size_t layer_k_off,
                             size_t per_layer_half,
                             const float* __restrict__ kblk_base,
                             const float* __restrict__ vblk_base,
                             Df2SlotBatchArgs batch,
                             int ring_slots,
                             int window,
                             int q_heads,
                             int kv_heads,
                             const int64_t* __restrict__ ring_tags_base,
                             const int32_t* __restrict__ slot_epochs_base,
                             int8_t* __restrict__ out_xq_base,
                             float* __restrict__ out_xd_base,
                             int16_t* __restrict__ out_xsum_base,
                             float* __restrict__ part_o_base,
                             float* __restrict__ part_m_base,
                             float* __restrict__ part_l_base) {
    const int bi = static_cast<int>(blockIdx.z);
    df2_attn_splitk_batch_impl(
        q_base, kv_rings_base, per_slot_elems, layer_k_off, per_layer_half,
        kblk_base, vblk_base, batch.slot_ids[bi], static_cast<int>(batch.anchor_pos[bi]),
        ring_slots, window, q_heads, kv_heads, ring_tags_base, slot_epochs_base,
        out_xq_base, out_xd_base, out_xsum_base, part_o_base, part_m_base, part_l_base);
}

__global__ void __launch_bounds__(256, 4)
df2_attn_splitk_batch_dev_kernel(const float* __restrict__ q_base,
                                 const uint16_t* __restrict__ kv_rings_base,
                                 size_t per_slot_elems,
                                 size_t layer_k_off,
                                 size_t per_layer_half,
                                 const float* __restrict__ kblk_base,
                                 const float* __restrict__ vblk_base,
                                 const Df2SlotBatchArgs* __restrict__ batch,
                                 int ring_slots,
                                 int window,
                                 int q_heads,
                                 int kv_heads,
                                 const int64_t* __restrict__ ring_tags_base,
                                 const int32_t* __restrict__ slot_epochs_base,
                                 int8_t* __restrict__ out_xq_base,
                                 float* __restrict__ out_xd_base,
                                 int16_t* __restrict__ out_xsum_base,
                                 float* __restrict__ part_o_base,
                                 float* __restrict__ part_m_base,
                                 float* __restrict__ part_l_base) {
    const int bi = static_cast<int>(blockIdx.z);
    df2_attn_splitk_batch_impl(
        q_base, kv_rings_base, per_slot_elems, layer_k_off, per_layer_half,
        kblk_base, vblk_base, batch->slot_ids[bi], static_cast<int>(batch->anchor_pos[bi]),
        ring_slots, window, q_heads, kv_heads, ring_tags_base, slot_epochs_base,
        out_xq_base, out_xd_base, out_xsum_base, part_o_base, part_m_base, part_l_base);
}

/* Fused Split-K Attention Merge + Q8_xsum Quantization (`64` threads/CTA = 2 subwave32s owning all
 * 4 contiguous 32-element blocks of 1 head): eliminates `ao` HBM round-trip & 5 launches/draft (0 ULP exact!). */
__global__ void __launch_bounds__(64)
df2_attn_merge_batch_kernel(const float* __restrict__ part_o_base,
                            const float* __restrict__ part_m_base,
                            const float* __restrict__ part_l_base,
                            int n_splits,
                            int q_heads,
                            int8_t* __restrict__ out_xq_base,
                            float* __restrict__ out_xd_base,
                            int16_t* __restrict__ out_xsum_base) {
    const int qh = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int d0 = lane;
    const int d1 = lane + 64;

    const size_t part_ml_stride = static_cast<size_t>(n_splits) * kDf2Block * q_heads;
    const float* part_o = part_o_base + static_cast<size_t>(bi) * part_ml_stride * kDf2Hd;
    const float* part_m = part_m_base + static_cast<size_t>(bi) * part_ml_stride;
    const float* part_l = part_l_base + static_cast<size_t>(bi) * part_ml_stride;

    float m_all = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (static_cast<size_t>(sp) * kDf2Block + r) * q_heads + qh;
        if (part_l[idx] > 0.0f) {
            m_all = fmaxf(m_all, part_m[idx]);
        }
    }
    float l_all = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (static_cast<size_t>(sp) * kDf2Block + r) * q_heads + qh;
        const float ls = part_l[idx];
        if (ls > 0.0f) {
            const float w = expf(part_m[idx] - m_all);
            const float* po = part_o + idx * kDf2Hd;
            l_all = fmaf(w, ls, l_all);
            o0 = fmaf(w, po[d0], o0);
            o1 = fmaf(w, po[d1], o1);
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const int sub = lane >> 5;     /* 0 or 1 */
    const int lane32 = lane & 31;  /* 0..31 */
    const size_t row_idx = static_cast<size_t>(bi) * kDf2Block + static_cast<size_t>(r);
    const size_t head_blk0 = (row_idx * static_cast<size_t>(q_heads) + static_cast<size_t>(qh)) * 4u;

    {
        const float v = o0 * inv_l;
        const float amax = subwave32_max(fabsf(v));
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const int8_t q = q8_1_quant(v, d, amax);
        int qsum = static_cast<int>(q);
        qsum += vega_ds_swizzle_i32<0x401F>(qsum);
        qsum += vega_ds_swizzle_i32<0x201F>(qsum);
        qsum += vega_ds_swizzle_i32<0x101F>(qsum);
        qsum += vega_ds_swizzle_i32<0x081F>(qsum);
        qsum += vega_ds_swizzle_i32<0x041F>(qsum);
        const size_t blk_g = head_blk0 + static_cast<size_t>(sub);
        out_xq_base[blk_g * 32u + static_cast<size_t>(lane32)] = q;
        if (lane32 == 0) {
            out_xd_base[blk_g] = d;
            out_xsum_base[blk_g] = static_cast<int16_t>(qsum);
        }
    }
    {
        const float v = o1 * inv_l;
        const float amax = subwave32_max(fabsf(v));
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const int8_t q = q8_1_quant(v, d, amax);
        int qsum = static_cast<int>(q);
        qsum += vega_ds_swizzle_i32<0x401F>(qsum);
        qsum += vega_ds_swizzle_i32<0x201F>(qsum);
        qsum += vega_ds_swizzle_i32<0x101F>(qsum);
        qsum += vega_ds_swizzle_i32<0x081F>(qsum);
        qsum += vega_ds_swizzle_i32<0x041F>(qsum);
        const size_t blk_g = head_blk0 + static_cast<size_t>(2 + sub);
        out_xq_base[blk_g * 32u + static_cast<size_t>(lane32)] = q;
        if (lane32 == 0) {
            out_xd_base[blk_g] = d;
            out_xsum_base[blk_g] = static_cast<int16_t>(qsum);
        }
    }
}

__device__ __forceinline__ bool df2_better(float va, int ia, float vb, int ib) noexcept {
    return (va > vb) || (va == vb && ia < ib);
}

/* Wave64 Top-16 Stage 1 (Register-Resident Fast Path for cs <= 2048, i.e., vocab <= 131,072):
 *   - Eliminates `vals[4096]` (`16,416 B` -> `36 B` LDS! 9 W/SIMD vs 3 CTAs/CU!) and all 16x LDS
 *     scans -> 2.4x faster (`0.096 -> 0.040 ms` on 7x106,299), 0 ULP bitwise exact! */
__global__ void __launch_bounds__(256)
df2_topk_part_reg_wave64_kernel(const float* __restrict__ logits, int n,
                                float* __restrict__ cval, int32_t* __restrict__ cidx) {
    constexpr int kMaxPerThr = 8; /* up to 2048/block -> vocab <= 131,072 (106,299 uses 7!) */
    __shared__ float wv[4];
    __shared__ int wi[4];
    __shared__ int s_win_idx;

    const int row = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs;
    const int c1 = min(c0 + cs, n);
    const int n_iters = (cs + 255) >> 8;

    float v_reg[kMaxPerThr];
#pragma unroll
    for (int it = 0; it < kMaxPerThr; ++it) {
        const int i = tid + it * 256;
        v_reg[it] = (i < cs && c0 + i < c1) ? logits[static_cast<size_t>(row) * n + c0 + i] : -FLT_MAX;
    }

    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
#pragma unroll
        for (int it = 0; it < kMaxPerThr; ++it) {
            if (it < n_iters) {
                const int i = tid + it * 256;
                const float v = v_reg[it];
                if (df2_better(v, i, bv, bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
        auto merge_pair = [&](float ov, int oi) {
            if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        };
        merge_pair(__shfl_xor(bv, 32, 64), __shfl_xor(bi, 32, 64));
        merge_pair(vega_ds_swizzle_f32<0x401F>(bv), vega_ds_swizzle_i32<0x401F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x201F>(bv), vega_ds_swizzle_i32<0x201F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x101F>(bv), vega_ds_swizzle_i32<0x101F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x081F>(bv), vega_ds_swizzle_i32<0x081F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x041F>(bv), vega_ds_swizzle_i32<0x041F>(bi));
        if (lane == 0) {
            wv[wave] = bv;
            wi[wave] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 4; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                }
            }
            const size_t o = (static_cast<size_t>(row) * kDf2TopBlocks + blk) * kDf2TopK + k;
            cval[o] = v;
            cidx[o] = (v <= -FLT_MAX * 0.5f) ? -1 : (c0 + ix);
            s_win_idx = (v > -FLT_MAX * 0.5f && ix < cs) ? ix : -1;
        }
        __syncthreads();
        const int wix = s_win_idx;
        if (wix >= 0 && (wix & 255) == tid) {
            const int slot = wix >> 8;
#pragma unroll
            for (int it = 0; it < kMaxPerThr; ++it) {
                if (it == slot) v_reg[it] = -FLT_MAX;
            }
        }
    }
}

/* Wave64 Top-16 Stage 1 (Large-Vocab LDS Fallback for cs > 2048): Grid = dim3(ndraft, kDf2TopBlocks). */
__global__ void __launch_bounds__(256)
df2_topk_part_wave64_kernel(const float* __restrict__ logits, int n,
                            float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float vals[kDf2TopChunkMax];
    __shared__ float wv[4];
    __shared__ int wi[4];

    const int row = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs;
    const int c1 = min(c0 + cs, n);

    for (int i = tid; i < cs; i += 256) {
        vals[i] = (c0 + i < c1) ? logits[static_cast<size_t>(row) * n + c0 + i] : -FLT_MAX;
    }
    __syncthreads();

    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int i = tid; i < cs; i += 256) {
            const float v = vals[i];
            if (df2_better(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
        auto merge_pair = [&](float ov, int oi) {
            if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        };
        merge_pair(__shfl_xor(bv, 32, 64), __shfl_xor(bi, 32, 64));
        merge_pair(vega_ds_swizzle_f32<0x401F>(bv), vega_ds_swizzle_i32<0x401F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x201F>(bv), vega_ds_swizzle_i32<0x201F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x101F>(bv), vega_ds_swizzle_i32<0x101F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x081F>(bv), vega_ds_swizzle_i32<0x081F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x041F>(bv), vega_ds_swizzle_i32<0x041F>(bi));
        if (lane == 0) {
            wv[wave] = bv;
            wi[wave] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 4; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                }
            }
            const size_t o = (static_cast<size_t>(row) * kDf2TopBlocks + blk) * kDf2TopK + k;
            cval[o] = v;
            cidx[o] = (v <= -FLT_MAX * 0.5f) ? -1 : (c0 + ix);
            if (v > -FLT_MAX * 0.5f && ix < cs) vals[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
}

/* Wave64 Top-16 Stage 2 (Register-Resident: 4 entries/thread -> 52 B LDS vs 8,240 B, 0 ULP exact!). */
__global__ void __launch_bounds__(256)
df2_topk_merge_wave64_kernel(const float* __restrict__ cval,
                             const int32_t* __restrict__ cidx,
                             const int32_t* __restrict__ idx_map,
                             float* __restrict__ val_out,
                             int32_t* __restrict__ tok_out) {
    constexpr int kNc = kDf2TopBlocks * kDf2TopK; /* 1024 == 4 * 256 */
    __shared__ float wv[4];
    __shared__ int wi[4];
    __shared__ int wp[4];
    __shared__ int s_win_pos;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    float sv[4];
    int si[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        sv[it] = cval[static_cast<size_t>(row) * kNc + idx];
        si[it] = cidx[static_cast<size_t>(row) * kNc + idx];
    }

    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        int bp = -1;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (si[it] >= 0 && df2_better(sv[it], si[it], bv, bi)) {
                bv = sv[it];
                bi = si[it];
                bp = tid + it * 256;
            }
        }
        auto merge_triple = [&](float ov, int oi, int op) {
            if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
        };
        merge_triple(__shfl_xor(bv, 32, 64), __shfl_xor(bi, 32, 64), __shfl_xor(bp, 32, 64));
        merge_triple(vega_ds_swizzle_f32<0x401F>(bv), vega_ds_swizzle_i32<0x401F>(bi), vega_ds_swizzle_i32<0x401F>(bp));
        merge_triple(vega_ds_swizzle_f32<0x201F>(bv), vega_ds_swizzle_i32<0x201F>(bi), vega_ds_swizzle_i32<0x201F>(bp));
        merge_triple(vega_ds_swizzle_f32<0x101F>(bv), vega_ds_swizzle_i32<0x101F>(bi), vega_ds_swizzle_i32<0x101F>(bp));
        merge_triple(vega_ds_swizzle_f32<0x081F>(bv), vega_ds_swizzle_i32<0x081F>(bi), vega_ds_swizzle_i32<0x081F>(bp));
        merge_triple(vega_ds_swizzle_f32<0x041F>(bv), vega_ds_swizzle_i32<0x041F>(bi), vega_ds_swizzle_i32<0x041F>(bp));
        if (lane == 0) {
            wv[wave] = bv;
            wi[wave] = bi;
            wp[wave] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            int p = wp[0];
            for (int w = 1; w < 4; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                    p = wp[w];
                }
            }
            s_win_pos = p;
            val_out[row * kDf2TopK + k] = v;
            tok_out[row * kDf2TopK + k] = (p >= 0) ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
        const int wp_win = s_win_pos;
        if (wp_win >= 0 && (wp_win & 255) == tid) {
            const int slot = wp_win >> 8;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                if (it == slot) si[it] = -1;
            }
        }
    }
}

__device__ __forceinline__ float df2_q4row_at(const uint8_t* row, int i) noexcept {
    const uint8_t* blk = row + static_cast<size_t>(i >> 5) * 18;
    const uint16_t dh = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
    const float d = f32_from_f16(dh);
    const int j = i & 31;
    const uint8_t byte = blk[2 + (j & 15)];
    const int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
    return static_cast<float>(q - 8) * d;
}

/* Shared parallel-16-candidate Q4_0 selector walk body (evaluates ALL 16 candidates in parallel via
 * 16 threads/candidate x 16 candidates = 256 threads -> 4x fewer sequential cold HBM2 round-trips!).
 * Greedy slots pick the argmax candidate; stochastic slots sample the proposal `q` built by
 * `vega_q16_build_and_sample` (uniforms precomputed per row before the sequential walk). When `out_q_tok` is set, every position writes its 16 candidates and
 * proposal weights (one-hot for greedy) so the verifier can run exact Leviathan acceptance. */
__device__ __forceinline__ void
df2_select_q4_walk_impl(const float* __restrict__ hp,
                        const float* __restrict__ unary,
                        const int32_t* __restrict__ toptok,
                        const uint8_t* __restrict__ pred_cb,
                        const uint8_t* __restrict__ succ_cb,
                        int rank,
                        int rows,
                        uint32_t anchor_tok,
                        Df2DraftSampling smp,
                        uint32_t* __restrict__ out_tok,
                        float* __restrict__ out_prob,
                        uint32_t* __restrict__ out_q_tok,
                        float* __restrict__ out_q_prob,
                        const float* __restrict__ ts_dev = nullptr) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ uint32_t prev;
    __shared__ int s_ord[kDf2TopK];
    __shared__ double s_w[kDf2TopK];
    __shared__ float s_q[kDf2TopK];
    __shared__ double s_u[kDf2MaxDraft];
    __shared__ float s_ts[kDf2CalDepths];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const size_t row_bytes = static_cast<size_t>(rank >> 5) * 18u; /* 144 B for rank=256 */

    if (tid == 0) {
        prev = anchor_tok;
        /* Constant indices only (no dynamically indexed copy of the by-value args); the batched
         * kernel passes the uploaded header's scales via `ts_dev` instead (read once by lane 0). */
#pragma unroll
        for (int k = 0; k < kDf2CalDepths; ++k) s_ts[k] = (ts_dev != nullptr) ? ts_dev[k] : smp.tscale[k];
    }
    /* Draft uniforms depend only on (seed, position): one lane per row, ahead of the walk. */
    if (smp.temp > 0.0f && tid < rows && tid < kDf2MaxDraft) {
        s_u[tid] = vega_philox_u01(smp.seed, smp.pos0 + static_cast<uint32_t>(tid), kVegaStreamDraft);
    }
    __syncthreads();

    for (int i = 0; i < rows; ++i) {
        if (tid < rank) {
            vp[tid] = df2_q4row_at(pred_cb + static_cast<size_t>(prev) * row_bytes, tid)
                    * hp[static_cast<size_t>(i) * rank + tid];
        }
        __syncthreads();

        if (rank == 256) {
            /* Parallel-16-candidate fast path: 16 threads/cand (8 Q4_0 blocks x 2 nibble halves). */
            const int cand = tid >> 4;   /* 0..15 */
            const int l16 = tid & 15;    /* 0..15 */
            const int blk_id = l16 >> 1; /* 0..7 */
            const int half = l16 & 1;    /* 0: low nibbles, 1: high nibbles */
            const uint32_t tok = static_cast<uint32_t>(toptok[i * kDf2TopK + cand]);
            const uint8_t* sblk = succ_cb + static_cast<size_t>(tok) * row_bytes + blk_id * 18;
            const uint16_t dh = static_cast<uint16_t>(sblk[0] | (static_cast<uint16_t>(sblk[1]) << 8));
            const float d = f32_from_f16(dh);
            const int d_base = blk_id * 32 + half * 16;
            const uint16_t* sb16 = reinterpret_cast<const uint16_t*>(sblk + 2);
            float acc = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint16_t pair = sb16[u];
                const int b0 = pair & 0xFF;
                const int b1 = pair >> 8;
                const int q0 = half ? (b0 >> 4) : (b0 & 0x0F);
                const int q1 = half ? (b1 >> 4) : (b1 & 0x0F);
                acc = fmaf(static_cast<float>(q0 - 8), vp[d_base + 2 * u], acc);
                acc = fmaf(static_cast<float>(q1 - 8), vp[d_base + 2 * u + 1], acc);
            }
            acc *= d;
            acc = df2_subwarp16_sum(acc);
            if (l16 == 0) {
                sc[cand] = unary[i * kDf2TopK + cand] + acc;
            }
        } else {
            for (int j = wave * 4; j < wave * 4 + 4; ++j) {
                const uint32_t t = static_cast<uint32_t>(toptok[i * kDf2TopK + j]);
                const uint8_t* srow = succ_cb + static_cast<size_t>(t) * row_bytes;
                float acc = 0.0f;
                for (int d = lane; d < rank; d += 64) {
                    acc = fmaf(df2_q4row_at(srow, d), vp[d], acc);
                }
                acc = wave64_sum(acc);
                if (lane == 0) {
                    sc[j] = unary[i * kDf2TopK + j] + acc;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            const bool stochastic = smp.temp > 0.0f;
            int bj = 0;
            if (stochastic) {
                bj = vega_q16_build_and_sample(sc, s_ord, s_w, s_q, smp.temp * s_ts[i], smp.top_p, smp.top_k,
                                               s_u[i]);
            } else {
                float bv = sc[0];
                for (int j = 1; j < kDf2TopK; ++j) {
                    if (sc[j] > bv) {
                        bv = sc[j];
                        bj = j;
                    }
                }
                if (out_prob != nullptr) {
                    float z = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) z += expf(sc[j] - bv);
                    out_prob[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
                }
            }
            const uint32_t chosen = static_cast<uint32_t>(toptok[i * kDf2TopK + bj]);
            out_tok[i] = chosen;
            if (stochastic && out_prob != nullptr) {
                out_prob[i] = s_q[bj];
            }
            if (out_q_tok != nullptr) {
                for (int j = 0; j < kDf2TopK; ++j) {
                    out_q_tok[i * kDf2TopK + j] = static_cast<uint32_t>(toptok[i * kDf2TopK + j]);
                    out_q_prob[i * kDf2TopK + j] = stochastic ? s_q[j] : ((j == bj) ? 1.0f : 0.0f);
                }
            }
            prev = chosen;
        }
        __syncthreads();
    }
}

/*
 * Lever 2A prefetching selector walk (`rank == 256`, `rows <= 7`, 4-byte aligned `pred_cb`), bitwise identical to
 * `df2_select_q4_walk_impl` (same per-thread products, same 16-lane reduction, same pick/sampling code):
 *   - Legacy critical path per step: `pred_cb[prev]` HBM load -> barrier -> `toptok` load -> `succ_cb[tok]` HBM load
 *     -> barrier -> pick (3 dependent global round trips x `rows`, the bulk of the 1 -> 7 token selector cost).
 *   - Here every candidate id / unary score is staged in LDS once; step `i + 1`'s succ blocks and `hp` row are issued
 *     during step `i`, and step `i`'s 16 candidate pred rows (16 x 144 B) are cached in LDS while step `i` scores,
 *     because the next `prev` is always one of them. Steps `>= 1` issue no dependent global load at all.
 */
__device__ __forceinline__ void
df2_select_q4_walk_pf_impl(const float* __restrict__ hp,
                           const float* __restrict__ unary,
                           const int32_t* __restrict__ toptok,
                           const uint8_t* __restrict__ pred_cb,
                           const uint8_t* __restrict__ succ_cb,
                           int rows,
                           uint32_t anchor_tok,
                           Df2DraftSampling smp,
                           uint32_t* __restrict__ out_tok,
                           float* __restrict__ out_prob,
                           uint32_t* __restrict__ out_q_tok,
                           float* __restrict__ out_q_prob,
                           const float* __restrict__ ts_dev = nullptr) {
    constexpr int kRank = 256;
    constexpr size_t kRowBytes = static_cast<size_t>(kRank >> 5) * 18u; /* 144 B */
    constexpr int kRowWords = static_cast<int>(kRowBytes / 4u);           /* 36 */
    __shared__ float vp[kRank];
    __shared__ float sc[kDf2TopK];
    __shared__ int s_bj;
    __shared__ int s_ord[kDf2TopK];
    __shared__ double s_w[kDf2TopK];
    __shared__ float s_q[kDf2TopK];
    __shared__ double s_u[kDf2MaxDraft];
    __shared__ float s_ts[kDf2CalDepths];
    __shared__ int32_t s_tok[kDf2MaxDraft][kDf2TopK];
    __shared__ float s_unary[kDf2MaxDraft][kDf2TopK];
    __shared__ __align__(16) uint32_t s_pred[kDf2TopK][kRowWords];

    const int tid = static_cast<int>(threadIdx.x);
    const int cand = tid >> 4;   /* 0..15 */
    const int l16 = tid & 15;    /* 0..15 */
    const int blk_id = l16 >> 1; /* 0..7 */
    const int half = l16 & 1;    /* 0: low nibbles, 1: high nibbles */
    const int d_base = blk_id * 32 + half * 16;

    /* Anchor pred row value + step-0 hp issued before the staging barrier. */
    const float pv0 = df2_q4row_at(pred_cb + static_cast<size_t>(anchor_tok) * kRowBytes, tid);
    float hp_c = hp[tid];
    if (tid < rows * kDf2TopK) {
        s_tok[tid >> 4][tid & 15] = toptok[tid];
        s_unary[tid >> 4][tid & 15] = unary[tid];
    }
    if (smp.temp > 0.0f && tid < rows) {
        s_u[tid] = vega_philox_u01(smp.seed, smp.pos0 + static_cast<uint32_t>(tid), kVegaStreamDraft);
    }
    if (tid == 0) {
        /* Constant indices only (no dynamically indexed copy of the by-value args). */
#pragma unroll
        for (int k = 0; k < kDf2CalDepths; ++k) s_ts[k] = (ts_dev != nullptr) ? ts_dev[k] : smp.tscale[k];
    }
    __syncthreads();

    auto load_succ = [&](int i, uint16_t& dh, uint16_t (&qv)[8]) {
        const uint32_t tok = static_cast<uint32_t>(s_tok[i][cand]);
        const uint8_t* sblk = succ_cb + static_cast<size_t>(tok) * kRowBytes + blk_id * 18;
        dh = static_cast<uint16_t>(sblk[0] | (static_cast<uint16_t>(sblk[1]) << 8));
        const uint16_t* sb16 = reinterpret_cast<const uint16_t*>(sblk + 2);
#pragma unroll
        for (int u = 0; u < 8; ++u) qv[u] = sb16[u];
    };
    uint16_t sd_c = 0;
    uint16_t sq_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    load_succ(0, sd_c, sq_c);

    for (int i = 0; i < rows; ++i) {
        const float pv = (i == 0) ? pv0 : df2_q4row_at(reinterpret_cast<const uint8_t*>(s_pred[s_bj]), tid);
        vp[tid] = pv * hp_c;
        __syncthreads(); /* vp ready; every read of s_pred / s_bj for this step is done */

        const bool more = (i + 1 < rows);
        uint32_t pr0 = 0u, pr1 = 0u, pr2 = 0u;
        uint16_t sd_n = 0;
        uint16_t sq_n[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float hp_n = 0.0f;
        if (more) {
            /* This step's candidate pred rows (one of them is the next `prev`), then next step's succ + hp. */
            const uint32_t* prow = reinterpret_cast<const uint32_t*>(
                pred_cb + static_cast<size_t>(static_cast<uint32_t>(s_tok[i][cand])) * kRowBytes);
            pr0 = prow[l16];
            pr1 = prow[l16 + 16];
            if (l16 < kRowWords - 32) pr2 = prow[l16 + 32];
            load_succ(i + 1, sd_n, sq_n);
            hp_n = hp[static_cast<size_t>(i + 1) * kRank + tid];
        }

        {
            const float d = f32_from_f16(sd_c);
            float acc = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint16_t pair = sq_c[u];
                const int b0 = pair & 0xFF;
                const int b1 = pair >> 8;
                const int q0 = half ? (b0 >> 4) : (b0 & 0x0F);
                const int q1 = half ? (b1 >> 4) : (b1 & 0x0F);
                acc = fmaf(static_cast<float>(q0 - 8), vp[d_base + 2 * u], acc);
                acc = fmaf(static_cast<float>(q1 - 8), vp[d_base + 2 * u + 1], acc);
            }
            acc *= d;
            acc = df2_subwarp16_sum(acc);
            if (l16 == 0) {
                sc[cand] = s_unary[i][cand] + acc;
            }
        }
        if (more) {
            s_pred[cand][l16] = pr0;
            s_pred[cand][l16 + 16] = pr1;
            if (l16 < kRowWords - 32) s_pred[cand][l16 + 32] = pr2;
        }
        __syncthreads();

        if (tid == 0) {
            const bool stochastic = smp.temp > 0.0f;
            int bj = 0;
            if (stochastic) {
                bj = vega_q16_build_and_sample(sc, s_ord, s_w, s_q, smp.temp * s_ts[i], smp.top_p, smp.top_k,
                                               s_u[i]);
            } else {
                float bv = sc[0];
                for (int j = 1; j < kDf2TopK; ++j) {
                    if (sc[j] > bv) {
                        bv = sc[j];
                        bj = j;
                    }
                }
                if (out_prob != nullptr) {
                    float z = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) z += expf(sc[j] - bv);
                    out_prob[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
                }
            }
            out_tok[i] = static_cast<uint32_t>(s_tok[i][bj]);
            if (stochastic && out_prob != nullptr) {
                out_prob[i] = s_q[bj];
            }
            if (out_q_tok != nullptr) {
                for (int j = 0; j < kDf2TopK; ++j) {
                    out_q_tok[i * kDf2TopK + j] = static_cast<uint32_t>(s_tok[i][j]);
                    out_q_prob[i * kDf2TopK + j] = stochastic ? s_q[j] : ((j == bj) ? 1.0f : 0.0f);
                }
            }
            s_bj = bj;
        }
        __syncthreads();
        sd_c = sd_n;
#pragma unroll
        for (int u = 0; u < 8; ++u) sq_c[u] = sq_n[u];
        hp_c = hp_n;
    }
}

/* Production selector dispatch: prefetching walk whenever its preconditions hold (always for real DF2P packs). */
__device__ __forceinline__ void
df2_select_q4_walk_auto(const float* __restrict__ hp,
                        const float* __restrict__ unary,
                        const int32_t* __restrict__ toptok,
                        const uint8_t* __restrict__ pred_cb,
                        const uint8_t* __restrict__ succ_cb,
                        int rank,
                        int rows,
                        uint32_t anchor_tok,
                        Df2DraftSampling smp,
                        uint32_t* __restrict__ out_tok,
                        float* __restrict__ out_prob,
                        uint32_t* __restrict__ out_q_tok,
                        float* __restrict__ out_q_prob,
                        const float* __restrict__ ts_dev = nullptr) {
    if (rank == 256 && rows <= kDf2MaxDraft && (reinterpret_cast<uintptr_t>(pred_cb) & 3u) == 0u) {
        df2_select_q4_walk_pf_impl(hp, unary, toptok, pred_cb, succ_cb, rows, anchor_tok, smp,
                                   out_tok, out_prob, out_q_tok, out_q_prob, ts_dev);
    } else {
        df2_select_q4_walk_impl(hp, unary, toptok, pred_cb, succ_cb, rank, rows, anchor_tok, smp,
                                out_tok, out_prob, out_q_tok, out_q_prob, ts_dev);
    }
}

/* Host mirror of the `df2_select_q4_walk_auto` preconditions for the single-slot selector launch. */
inline bool df2_select_pf_ok(int rank, int rows, const uint8_t* pred_cb) noexcept {
    return rank == 256 && rows <= kDf2MaxDraft && (reinterpret_cast<uintptr_t>(pred_cb) & 3u) == 0u;
}

/*
 * Wave64 Q4_0 Candidate Selector Walk:
 * 1 CTA of 256 threads (4 wave64s), rank = 256, top_k = 16.
 * Walks sequentially i = 0..rows starting from `prev = anchor_tok`.
 * Runs only the prefetching walk; the host launches the legacy kernel when `df2_select_pf_ok` fails (keeping both
 * walks in one kernel pushed it to 98 SGPRs with 2 SGPR spills on clang 17).
 */
__global__ void __launch_bounds__(256)
df2_select_q4_wave64_kernel(const float* __restrict__ hp,
                            const float* __restrict__ unary,
                            const int32_t* __restrict__ toptok,
                            const uint8_t* __restrict__ pred_cb,
                            const uint8_t* __restrict__ succ_cb,
                            int rows,
                            uint32_t anchor_tok,
                            Df2DraftSampling smp,
                            uint32_t* __restrict__ out_tok,
                            float* __restrict__ out_prob,
                            uint32_t* __restrict__ out_q_tok,
                            float* __restrict__ out_q_prob) {
    df2_select_q4_walk_pf_impl(hp, unary, toptok, pred_cb, succ_cb, rows, anchor_tok, smp,
                               out_tok, out_prob, out_q_tok, out_q_prob);
}

/* Pre-Lever-2A walk, kept only as the parity reference of `launch_df2_select_q4_walk(..., legacy = true)`. */
__global__ void __launch_bounds__(256)
df2_select_q4_wave64_legacy_kernel(const float* __restrict__ hp,
                                   const float* __restrict__ unary,
                                   const int32_t* __restrict__ toptok,
                                   const uint8_t* __restrict__ pred_cb,
                                   const uint8_t* __restrict__ succ_cb,
                                   int rank,
                                   int rows,
                                   uint32_t anchor_tok,
                                   Df2DraftSampling smp,
                                   uint32_t* __restrict__ out_tok,
                                   float* __restrict__ out_prob,
                                   uint32_t* __restrict__ out_q_tok,
                                   float* __restrict__ out_q_prob) {
    df2_select_q4_walk_impl(hp, unary, toptok, pred_cb, succ_cb, rank, rows, anchor_tok, smp,
                            out_tok, out_prob, out_q_tok, out_q_prob);
}

/* Single-slot selector launch: prefetching walk when `df2_select_pf_ok`, else the legacy walk (same outputs). */
inline void launch_df2_select_q4_slot(const float* hp, const float* unary, const int32_t* toptok,
                                      const uint8_t* pred_cb, const uint8_t* succ_cb, int rank, int rows,
                                      uint32_t anchor_tok, const Df2DraftSampling& smp, uint32_t* out_tok,
                                      float* out_prob, uint32_t* out_q_tok, float* out_q_prob, bool legacy,
                                      hipStream_t stream) noexcept {
    if (!legacy && df2_select_pf_ok(rank, rows, pred_cb)) {
        hipLaunchKernelGGL(df2_select_q4_wave64_kernel, dim3(1), dim3(256), 0, stream,
                           hp, unary, toptok, pred_cb, succ_cb, rows, anchor_tok, smp,
                           out_tok, out_prob, out_q_tok, out_q_prob);
    } else {
        hipLaunchKernelGGL(df2_select_q4_wave64_legacy_kernel, dim3(1), dim3(256), 0, stream,
                           hp, unary, toptok, pred_cb, succ_cb, rank, rows, anchor_tok, smp,
                           out_tok, out_prob, out_q_tok, out_q_prob);
    }
}

/* One-hot proposal for a deterministic draft (valid `q` for exact Leviathan verification). */
__device__ __forceinline__ void df2_write_one_hot_q(const int32_t* __restrict__ toptok_row,
                                                    uint32_t* __restrict__ q_tok_row,
                                                    float* __restrict__ q_prob_row) noexcept {
    for (int j = 0; j < kDf2TopK; ++j) {
        q_tok_row[j] = static_cast<uint32_t>(toptok_row[j]);
        q_prob_row[j] = (j == 0) ? 1.0f : 0.0f;
    }
}

/* Fallback argmax selector when candidate selector codebooks are absent (synthetic unit tests). */
__global__ void __launch_bounds__(64)
df2_pick_top0_kernel(const int32_t* __restrict__ toptok, int rows,
                     uint32_t* __restrict__ out_tok, float* __restrict__ out_prob,
                     uint32_t* __restrict__ out_q_tok, float* __restrict__ out_q_prob) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < rows) {
        out_tok[i] = static_cast<uint32_t>(toptok[i * kDf2TopK]);
        if (out_prob != nullptr) out_prob[i] = 1.0f;
        if (out_q_tok != nullptr) {
            df2_write_one_hot_q(toptok + i * kDf2TopK, out_q_tok + i * kDf2TopK, out_q_prob + i * kDf2TopK);
        }
    }
}

/* Batched graph-safe Q4_0 candidate selector walk across `bs` slots in 1 launch (`blockIdx.x = bi`). */
__global__ void __launch_bounds__(256)
df2_select_q4_wave64_batch_dev_kernel(const float* __restrict__ hp_all,
                                      const float* __restrict__ unary_all,
                                      const int32_t* __restrict__ toptok_all,
                                      const uint8_t* __restrict__ pred_cb,
                                      const uint8_t* __restrict__ succ_cb,
                                      int rank,
                                      int rows,
                                      const Df2SlotBatchArgs* __restrict__ batch,
                                      uint32_t* __restrict__ out_tok_all,
                                      uint32_t* __restrict__ out_q_tok_all,
                                      float* __restrict__ out_q_prob_all) {
    const int bi = static_cast<int>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(bi) * rows;
    Df2DraftSampling smp{};
    smp.temp = batch->temps[bi];
    smp.top_p = batch->top_ps[bi];
    smp.top_k = batch->top_ks[bi];
    smp.pos0 = static_cast<uint32_t>(batch->anchor_pos[bi]);
    smp.seed = batch->rng_seeds[bi];
    /* Per-depth scales stay in the uploaded header (read into LDS by lane 0, not held in registers). */
    df2_select_q4_walk_auto(
        hp_all + row_off * rank, unary_all + row_off * kDf2TopK, toptok_all + row_off * kDf2TopK,
        pred_cb, succ_cb, rank, rows, batch->seed_tokens[bi], smp, out_tok_all + row_off, nullptr,
        (out_q_tok_all != nullptr) ? out_q_tok_all + row_off * kDf2TopK : nullptr,
        (out_q_prob_all != nullptr) ? out_q_prob_all + row_off * kDf2TopK : nullptr, batch->depth_tscale);
}

__global__ void __launch_bounds__(64)
df2_pick_top0_batch_kernel(const int32_t* __restrict__ toptok_all, int rows,
                           uint32_t* __restrict__ out_tok_all,
                           uint32_t* __restrict__ out_q_tok_all,
                           float* __restrict__ out_q_prob_all) {
    const int bi = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    if (i < rows) {
        const size_t row_off = static_cast<size_t>(bi) * rows;
        out_tok_all[row_off + i] = static_cast<uint32_t>(toptok_all[(row_off + i) * kDf2TopK]);
        if (out_q_tok_all != nullptr) {
            const size_t q_off = (row_off + i) * kDf2TopK;
            df2_write_one_hot_q(toptok_all + q_off, out_q_tok_all + q_off, out_q_prob_all + q_off);
        }
    }
}

} /* anonymous namespace */

VegaStatus launch_df2_quant_rows_xsum(const float* x, int K, int ncols, int8_t* xq, float* xd,
                                      int16_t* xsum, hipStream_t stream) noexcept {
    if (ncols <= 0) return VEGA_OK;
    if (x == nullptr || xq == nullptr || xd == nullptr || xsum == nullptr || K <= 0 || (K & 31) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int total_blks = ncols * (K >> 5);
    const int grid = (total_blks + 7) / 8;
    hipLaunchKernelGGL(df2_quant_rows_xsum_kernel, dim3(static_cast<unsigned>(grid)), dim3(256), 0, stream,
                       x, K, ncols, xq, xd, xsum);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_df2_gemm_q4_xsum_variant(const int8_t* wq_tiled, const uint16_t* wd_tiled,
                                           const int8_t* xq, const float* xd, const int16_t* xsum,
                                           float* y, int n_in, int n_out, int ncols, int variant,
                                           hipStream_t stream) noexcept {
    if (ncols <= 0 || n_out <= 0) return VEGA_OK;
    if (wq_tiled == nullptr || wd_tiled == nullptr || xq == nullptr || xd == nullptr ||
        xsum == nullptr || y == nullptr || n_in <= 0 || (n_in & 31) != 0 ||
        variant < kDf2GemmAuto || variant > kDf2GemmSw8) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int n_blks = n_in >> 5;
    const dim3 grid16(static_cast<unsigned>((n_out + 15) / 16));
    const dim3 block16(256);
    const dim3 grid8(static_cast<unsigned>((n_out + 7) / 8));
    const dim3 block8(128);
    /* Half-CTA (8 rows) whenever 16-row CTAs would leave CUs idle (`n_out <= 1024` -> <= 64 CTAs): `conv_kp`
     * (`n_out = 640`) runs on 80 instead of 40 CUs, `selector_proj` (256) on 32. Bitwise identical per row. */
    const bool use_sw8 = (variant == kDf2GemmAuto) ? (n_out <= 1024) : (variant == kDf2GemmSw8);

    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 32) ? 32 : rem;
        const int8_t* xq_c = xq + static_cast<size_t>(col) * n_in;
        const float* xd_c = xd + static_cast<size_t>(col) * n_blks;
        const int16_t* xs_c = xsum + static_cast<size_t>(col) * n_blks;
        float* y_c = y + static_cast<size_t>(col) * n_out;
        if (use_sw8 && chunk <= 16) {
            if (chunk == 1) {
                hipLaunchKernelGGL((df2_gemm_q4_xsum_sw8_kernel<1>), grid8, block8, 0, stream,
                                   wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, 1);
            } else if (chunk == 2) {
                hipLaunchKernelGGL((df2_gemm_q4_xsum_sw8_kernel<2>), grid8, block8, 0, stream,
                                   wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, 2);
            } else if (chunk <= 4) {
                hipLaunchKernelGGL((df2_gemm_q4_xsum_sw8_kernel<4>), grid8, block8, 0, stream,
                                   wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
            } else if (chunk <= 8) {
                hipLaunchKernelGGL((df2_gemm_q4_xsum_sw8_kernel<8>), grid8, block8, 0, stream,
                                   wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
            } else if (chunk <= 12) {
                hipLaunchKernelGGL((df2_gemm_q4_xsum_sw8_kernel<12>), grid8, block8, 0, stream,
                                   wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
            } else {
                hipLaunchKernelGGL((df2_gemm_q4_xsum_sw8_kernel<16>), grid8, block8, 0, stream,
                                   wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
            }
        } else if (chunk == 1) {
            hipLaunchKernelGGL((df2_gemm_q4_xsum_sw16_kernel<1>), grid16, block16, 0, stream,
                               wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, 1);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((df2_gemm_q4_xsum_sw16_kernel<2>), grid16, block16, 0, stream,
                               wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, 2);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((df2_gemm_q4_xsum_sw16_kernel<4>), grid16, block16, 0, stream,
                               wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        } else if (chunk <= 8) {
            hipLaunchKernelGGL((df2_gemm_q4_xsum_sw16_kernel<8>), grid16, block16, 0, stream,
                               wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        } else if (chunk <= 12) {
            hipLaunchKernelGGL((df2_gemm_q4_xsum_sw16_kernel<12>), grid16, block16, 0, stream,
                               wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        } else if (chunk <= 16) {
            hipLaunchKernelGGL((df2_gemm_q4_xsum_sw16_kernel<16>), grid16, block16, 0, stream,
                               wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        } else {
            hipLaunchKernelGGL(df2_gemm_q4_xsum_sw16_wide32_kernel, grid16, block16, 0, stream,
                               wq_tiled, wd_tiled, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_df2_gemm_q4_xsum(const int8_t* wq_tiled, const uint16_t* wd_tiled,
                                   const int8_t* xq, const float* xd, const int16_t* xsum,
                                   float* y, int n_in, int n_out, int ncols, hipStream_t stream) noexcept {
    return launch_df2_gemm_q4_xsum_variant(wq_tiled, wd_tiled, xq, xd, xsum, y, n_in, n_out, ncols,
                                           kDf2GemmAuto, stream);
}

bool df2_gate_up_swiglu_q8_supported(int n_out, int ncols) noexcept {
    return ncols >= 1 && ncols <= 16 && n_out > 0 && (n_out & 31) == 0;
}

VegaStatus launch_df2_gemm_q4_gate_up_swiglu_q8(const int8_t* wq_g, const uint16_t* wd_g,
                                                const int8_t* wq_u, const uint16_t* wd_u,
                                                const int8_t* xq, const float* xd, const int16_t* xsum,
                                                int8_t* yq, float* yd, int16_t* ysum,
                                                int n_in, int n_out, int ncols, hipStream_t stream) noexcept {
    if (ncols <= 0 || n_out <= 0) return VEGA_OK;
    if (wq_g == nullptr || wd_g == nullptr || wq_u == nullptr || wd_u == nullptr ||
        xq == nullptr || xd == nullptr || xsum == nullptr || yq == nullptr || yd == nullptr || ysum == nullptr ||
        n_in <= 0 || (n_in & 31) != 0 || !df2_gate_up_swiglu_q8_supported(n_out, ncols)) {
        return VEGA_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<unsigned>(n_out / 32));
    const dim3 block(512);
    if (ncols <= 4) {
        hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_q8_kernel<4>), grid, block, 0, stream,
                           wq_g, wd_g, wq_u, wd_u, xq, xd, xsum, yq, yd, ysum, n_in, n_out, ncols);
    } else if (ncols <= 8) {
        hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_q8_kernel<8>), grid, block, 0, stream,
                           wq_g, wd_g, wq_u, wd_u, xq, xd, xsum, yq, yd, ysum, n_in, n_out, ncols);
    } else if (ncols <= 12) {
        hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_q8_kernel<12>), grid, block, 0, stream,
                           wq_g, wd_g, wq_u, wd_u, xq, xd, xsum, yq, yd, ysum, n_in, n_out, ncols);
    } else {
        hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_q8_kernel<16>), grid, block, 0, stream,
                           wq_g, wd_g, wq_u, wd_u, xq, xd, xsum, yq, yd, ysum, n_in, n_out, ncols);
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_df2_gemm_q4_qkv(const int8_t* wq_q, const uint16_t* wd_q, float* y_q, int q_out,
                                  const int8_t* wq_k, const uint16_t* wd_k, float* y_k, int kv_out,
                                  const int8_t* wq_v, const uint16_t* wd_v, float* y_v,
                                  const int8_t* xq, const float* xd, const int16_t* xsum,
                                  int n_in, int ncols, hipStream_t stream) noexcept {
    if (ncols <= 0 || kv_out <= 0) return VEGA_OK;
    if (wq_k == nullptr || wd_k == nullptr || y_k == nullptr ||
        wq_v == nullptr || wd_v == nullptr || y_v == nullptr ||
        (q_out > 0 && (wq_q == nullptr || wd_q == nullptr || y_q == nullptr)) ||
        xq == nullptr || xd == nullptr || xsum == nullptr || n_in <= 0 || (n_in & 31) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int n_blks = n_in >> 5;
    const int bq = (q_out > 0) ? ((q_out + 15) / 16) : 0;
    const int bk = (kv_out + 15) / 16;
    const dim3 grid(static_cast<unsigned>(bq + 2 * bk));
    const dim3 block(256);

    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 32) ? 32 : rem;
        const int8_t* xq_c = xq + static_cast<size_t>(col) * n_in;
        const float* xd_c = xd + static_cast<size_t>(col) * n_blks;
        const int16_t* xs_c = xsum + static_cast<size_t>(col) * n_blks;
        float* yq_c = (q_out > 0) ? (y_q + static_cast<size_t>(col) * q_out) : nullptr;
        float* yk_c = y_k + static_cast<size_t>(col) * kv_out;
        float* yv_c = y_v + static_cast<size_t>(col) * kv_out;
        if (chunk == 1) {
            hipLaunchKernelGGL((df2_gemm_q4_qkv_sw16_kernel<1>), grid, block, 0, stream,
                               wq_q, wd_q, yq_c, q_out, bq, wq_k, wd_k, yk_c, kv_out, bk,
                               wq_v, wd_v, yv_c, xq_c, xd_c, xs_c, n_in, 1);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((df2_gemm_q4_qkv_sw16_kernel<2>), grid, block, 0, stream,
                               wq_q, wd_q, yq_c, q_out, bq, wq_k, wd_k, yk_c, kv_out, bk,
                               wq_v, wd_v, yv_c, xq_c, xd_c, xs_c, n_in, 2);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((df2_gemm_q4_qkv_sw16_kernel<4>), grid, block, 0, stream,
                               wq_q, wd_q, yq_c, q_out, bq, wq_k, wd_k, yk_c, kv_out, bk,
                               wq_v, wd_v, yv_c, xq_c, xd_c, xs_c, n_in, chunk);
        } else if (chunk <= 8) {
            hipLaunchKernelGGL((df2_gemm_q4_qkv_sw16_kernel<8>), grid, block, 0, stream,
                               wq_q, wd_q, yq_c, q_out, bq, wq_k, wd_k, yk_c, kv_out, bk,
                               wq_v, wd_v, yv_c, xq_c, xd_c, xs_c, n_in, chunk);
        } else if (chunk <= 12) {
            hipLaunchKernelGGL((df2_gemm_q4_qkv_sw16_kernel<12>), grid, block, 0, stream,
                               wq_q, wd_q, yq_c, q_out, bq, wq_k, wd_k, yk_c, kv_out, bk,
                               wq_v, wd_v, yv_c, xq_c, xd_c, xs_c, n_in, chunk);
        } else if (chunk <= 16) {
            hipLaunchKernelGGL((df2_gemm_q4_qkv_sw16_kernel<16>), grid, block, 0, stream,
                               wq_q, wd_q, yq_c, q_out, bq, wq_k, wd_k, yk_c, kv_out, bk,
                               wq_v, wd_v, yv_c, xq_c, xd_c, xs_c, n_in, chunk);
        } else {
            hipLaunchKernelGGL(df2_gemm_q4_qkv_sw16_wide32_kernel, grid, block, 0, stream,
                               wq_q, wd_q, yq_c, q_out, bq, wq_k, wd_k, yk_c, kv_out, bk,
                               wq_v, wd_v, yv_c, xq_c, xd_c, xs_c, n_in, chunk);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_df2_gemm_q4_gate_up_swiglu(const int8_t* wq_g, const uint16_t* wd_g,
                                             const int8_t* wq_u, const uint16_t* wd_u,
                                             const int8_t* xq, const float* xd, const int16_t* xsum,
                                             float* y_swiglu, int n_in, int n_out, int ncols,
                                             hipStream_t stream,
                                             float* tmp_gate, float* tmp_up) noexcept {
    if (ncols <= 0 || n_out <= 0) return VEGA_OK;
    if (wq_g == nullptr || wd_g == nullptr || wq_u == nullptr || wd_u == nullptr ||
        xq == nullptr || xd == nullptr || xsum == nullptr || y_swiglu == nullptr ||
        n_in <= 0 || (n_in & 31) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    /* For ncols > 16 (conc>=4), use low-VGPR (64 VGPR, 4 W/SIMD) fused wide32 gate+up + swiglu
     * instead of a 198-VGPR 1-W/SIMD fused kernel! */
    if (ncols > 16 && tmp_gate != nullptr && tmp_up != nullptr) {
        VegaStatus st = launch_df2_gemm_q4_qkv(nullptr, nullptr, nullptr, 0,
                                               wq_g, wd_g, tmp_gate, n_out,
                                               wq_u, wd_u, tmp_up,
                                               xq, xd, xsum, n_in, ncols, stream);
        if (st != VEGA_OK) return st;
        const int64_t elems = static_cast<int64_t>(ncols) * n_out;
        hipLaunchKernelGGL(df2_swiglu_kernel,
                           dim3(static_cast<unsigned>((elems + 255) / 256)),
                           dim3(256), 0, stream, tmp_gate, tmp_up, y_swiglu, elems);
        return status_from_hip(hipGetLastError());
    }

    const int n_blks = n_in >> 5;
    const dim3 grid(static_cast<unsigned>((n_out + 15) / 16));
    const dim3 block(256);

    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 16) ? 16 : rem;
        const int8_t* xq_c = xq + static_cast<size_t>(col) * n_in;
        const float* xd_c = xd + static_cast<size_t>(col) * n_blks;
        const int16_t* xs_c = xsum + static_cast<size_t>(col) * n_blks;
        float* y_c = y_swiglu + static_cast<size_t>(col) * n_out;
        if (chunk == 1) {
            hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_sw16_kernel<1>), grid, block, 0, stream,
                               wq_g, wd_g, wq_u, wd_u, xq_c, xd_c, xs_c, y_c, n_in, n_out, 1);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_sw16_kernel<2>), grid, block, 0, stream,
                               wq_g, wd_g, wq_u, wd_u, xq_c, xd_c, xs_c, y_c, n_in, n_out, 2);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_sw16_kernel<4>), grid, block, 0, stream,
                               wq_g, wd_g, wq_u, wd_u, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        } else if (chunk <= 8) {
            hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_sw16_kernel<8>), grid, block, 0, stream,
                               wq_g, wd_g, wq_u, wd_u, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        } else if (chunk <= 12) {
            hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_sw16_kernel<12>), grid, block, 0, stream,
                               wq_g, wd_g, wq_u, wd_u, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        } else {
            hipLaunchKernelGGL((df2_gemm_q4_gate_up_swiglu_sw16_kernel<16>), grid, block, 0, stream,
                               wq_g, wd_g, wq_u, wd_u, xq_c, xd_c, xs_c, y_c, n_in, n_out, chunk);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_df2_select_q4_walk(const float* hp, const float* unary, const int32_t* toptok,
                                     const uint8_t* pred_cb, const uint8_t* succ_cb, int rank, int rows,
                                     uint32_t anchor_tok, float temp, float top_p, uint32_t top_k,
                                     uint32_t pos0, uint64_t seed, uint32_t* out_tok, float* out_prob,
                                     uint32_t* out_q_tok, float* out_q_prob, bool legacy,
                                     hipStream_t stream, const float* depth_tscale) noexcept {
    if (rows <= 0) return VEGA_OK;
    if (hp == nullptr || unary == nullptr || toptok == nullptr || pred_cb == nullptr || succ_cb == nullptr ||
        out_tok == nullptr || (out_q_tok == nullptr) != (out_q_prob == nullptr) ||
        rank <= 0 || rank > 256 || (rank & 31) != 0 || rows > kDf2MaxDraft) {
        return VEGA_ERR_INVALID_ARG;
    }
    Df2DraftSampling smp{};
    smp.temp = temp;
    smp.top_p = top_p;
    smp.top_k = top_k;
    smp.pos0 = pos0;
    smp.seed = seed;
    df2_tscale_identity(smp.tscale);
    if (depth_tscale != nullptr) {
        for (int k = 0; k < kDf2CalDepths; ++k) smp.tscale[k] = depth_tscale[k];
    }
    launch_df2_select_q4_slot(hp, unary, toptok, pred_cb, succ_cb, rank, rows, anchor_tok, smp,
                              out_tok, out_prob, out_q_tok, out_q_prob, legacy, stream);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_df2_conv2_resid_norm_quant_xsum_impl(int impl, const float* x_base, const float* dyn_base,
                                                     int dyn_stride, int dyn_col_off, const float* conv_base,
                                                     float* h_base, const float* norm_w, float* xn_base,
                                                     int8_t* xq_base, float* xd_base, int16_t* xsum_base,
                                                     int rows, int H, int group, float eps, int bs,
                                                     hipStream_t stream) noexcept {
    if (rows <= 0 || bs <= 0) return VEGA_OK;
    if (x_base == nullptr || dyn_base == nullptr || conv_base == nullptr || h_base == nullptr ||
        xn_base == nullptr || xq_base == nullptr || xd_base == nullptr || xsum_base == nullptr ||
        H <= 0 || (H & 255) != 0 || H > 4096 || group <= 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    launch_df2_conv2_resid_nq(impl != 0, dim3(static_cast<unsigned>(rows), static_cast<unsigned>(bs)), stream,
                              x_base, dyn_base, dyn_stride, dyn_col_off, conv_base, h_base, norm_w, xn_base,
                              xq_base, xd_base, xsum_base, rows, H, group, eps);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */

extern "C" VegaStatus vegart_dflash2_context_update(
    const void* dflash2_weights,
    uint16_t slot_id,
    uint32_t tok_lo,
    uint32_t total_batch_tokens,
    uint32_t n_tok,
    uint32_t start_pos,
    const float* stage0_taps,
    const float* stage1_taps,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;

    const auto* ctx = reinterpret_cast<const VegaDFlash2Context*>(dflash2_weights);
    if (ctx == nullptr) return VEGA_ERR_INVALID_ARG;
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaDFlash2Context)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (n_tok == 0u) return VEGA_OK;
    if (slot_id >= ctx->max_slots || tok_lo + n_tok > total_batch_tokens ||
        stage0_taps == nullptr || stage1_taps == nullptr ||
        ctx->layers == nullptr || ctx->kv_rings_base == nullptr ||
        ctx->ring_tags == nullptr || ctx->slot_epochs == nullptr ||
        ctx->scratch_base == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }

    VegaStatus st = status_from_hip(hipSetDevice(1));
    if (st != VEGA_OK) return st;
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);

    const int n_embd = static_cast<int>(ctx->n_embd);
    const int n_kv = static_cast<int>(ctx->n_kv_heads);
    const int hd = static_cast<int>(ctx->head_dim);
    const int ring_slots = static_cast<int>(ctx->ring_slots);
    const int kv_dim = n_kv * hd;
    const int tap_dim = 5 * n_embd;

    /* Per-slot ring offsets: [max_slots, n_layers, 2 (K,V), n_kv_heads, ring_slots, head_dim] FP16. */
    const size_t per_layer_half = static_cast<size_t>(n_kv) * ring_slots * hd;
    const size_t per_slot_elems = static_cast<size_t>(ctx->n_layers) * 2u * per_layer_half;
    uint16_t* slot_kv_base = reinterpret_cast<uint16_t*>(ctx->kv_rings_base)
                           + static_cast<size_t>(slot_id) * per_slot_elems;
    int64_t* slot_tags = ctx->ring_tags + static_cast<size_t>(slot_id) * ring_slots;
    const int32_t* slot_epoch_ptr = ctx->slot_epochs + slot_id;

    /* Process in 16-token chunks (uses 1.33 MiB of 32 MiB scratch and halves weight reads + launches!). */
    constexpr int kDf2CtxChunk = 16;
    Df2Arena arena{reinterpret_cast<uint8_t*>(ctx->scratch_base), 0u, static_cast<size_t>(ctx->scratch_bytes)};
    auto* taps_5x = arena.alloc<float>(static_cast<size_t>(kDf2CtxChunk) * tap_dim);
    auto* xq = arena.alloc<int8_t>(static_cast<size_t>(kDf2CtxChunk) * tap_dim);
    auto* xd = arena.alloc<float>(static_cast<size_t>(kDf2CtxChunk) * (tap_dim / 32));
    auto* xsum = arena.alloc<int16_t>(static_cast<size_t>(kDf2CtxChunk) * (tap_dim / 32));
    auto* fcy = arena.alloc<float>(static_cast<size_t>(kDf2CtxChunk) * n_embd);
    auto* rope_tab = arena.alloc<float>(static_cast<size_t>(kDf2CtxChunk) * 128);
    auto* kc = arena.alloc<float>(static_cast<size_t>(kDf2CtxChunk) * kv_dim);
    auto* vc = arena.alloc<float>(static_cast<size_t>(kDf2CtxChunk) * kv_dim);
    if (vc == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

    for (uint32_t off = 0u; off < n_tok; off += static_cast<uint32_t>(kDf2CtxChunk)) {
        const int m = static_cast<int>(min(static_cast<uint32_t>(kDf2CtxChunk), n_tok - off));
        const int64_t pack_total = static_cast<int64_t>(m) * tap_dim;
        hipLaunchKernelGGL(df2_pack_taps_kernel,
                           dim3(static_cast<unsigned>((pack_total + 255) / 256)), dim3(256), 0, hip_stream,
                           stage0_taps, stage1_taps, tok_lo + off, total_batch_tokens, m, n_embd, taps_5x);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        st = launch_df2_quant_rows_xsum(taps_5x, tap_dim, m, xq, xd, xsum, hip_stream);
        if (st != VEGA_OK) return st;

        st = launch_df2_gemm_q4_xsum(ctx->fc_weight.wq, ctx->fc_weight.wd, xq, xd, xsum,
                                     fcy, tap_dim, n_embd, m, hip_stream);
        if (st != VEGA_OK) return st;

        st = launch_rms_norm_weighted(fcy, ctx->hidden_norm, m, n_embd, ctx->rms_eps, hip_stream);
        if (st != VEGA_OK) return st;

        st = launch_df2_quant_rows_xsum(fcy, n_embd, m, xq, xd, xsum, hip_stream);
        if (st != VEGA_OK) return st;

        const int32_t pos0 = static_cast<int32_t>(start_pos + off);
        hipLaunchKernelGGL(df2_rope_table_kernel, dim3(static_cast<unsigned>(m)), dim3(64), 0, hip_stream,
                           pos0, m, ctx->rope_theta, rope_tab);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        for (uint32_t l = 0u; l < ctx->n_layers; ++l) {
            const VegaDFlash2LayerWeights& lw = ctx->layers[l];
            st = launch_df2_gemm_q4_qkv(nullptr, nullptr, nullptr, 0,
                                        lw.k_proj.wq, lw.k_proj.wd, kc, kv_dim,
                                        lw.v_proj.wq, lw.v_proj.wd, vc,
                                        xq, xd, xsum, n_embd, m, hip_stream);
            if (st != VEGA_OK) return st;

            uint16_t* kring = slot_kv_base + (static_cast<size_t>(l) * 2u) * per_layer_half;
            uint16_t* vring = slot_kv_base + (static_cast<size_t>(l) * 2u + 1u) * per_layer_half;
            hipLaunchKernelGGL(df2_kv_ring_write_kernel,
                               dim3(static_cast<unsigned>(m), static_cast<unsigned>(n_kv)),
                               dim3(kDf2Hd), 0, hip_stream,
                               kc, vc, lw.k_norm, pos0, rope_tab, kring, vring,
                               ring_slots, n_kv, ctx->rms_eps,
                               (l == 0u) ? slot_tags : nullptr, slot_epoch_ptr);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        }
    }
    return VEGA_OK;
}

extern "C" VegaStatus vegart_dflash2_context_update_batch(
    const void* dflash2_weights,
    uint32_t num_items,
    const VegaDFlash2CtxUpdateItem* items,
    uint32_t total_batch_tokens,
    const float* stage0_taps,
    const float* stage1_taps,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;

    const auto* ctx = reinterpret_cast<const VegaDFlash2Context*>(dflash2_weights);
    if (ctx == nullptr) return VEGA_ERR_INVALID_ARG;
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaDFlash2Context)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (num_items == 0u) return VEGA_OK;
    if (items == nullptr || stage0_taps == nullptr || stage1_taps == nullptr ||
        ctx->layers == nullptr || ctx->kv_rings_base == nullptr ||
        ctx->ring_tags == nullptr || ctx->slot_epochs == nullptr ||
        ctx->scratch_base == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }

    uint32_t total_m = 0u;
    for (uint32_t i = 0u; i < num_items; ++i) {
        if (items[i].n_tok == 0u) continue;
        if (items[i].slot_id >= ctx->max_slots ||
            items[i].tok_lo + items[i].n_tok > total_batch_tokens) {
            return VEGA_ERR_INVALID_ARG;
        }
        total_m += items[i].n_tok;
    }
    if (total_m == 0u) return VEGA_OK;

    /* Fast single-item or >16-token fallback delegates directly to `vegart_dflash2_context_update`. */
    if (num_items == 1u || total_m > 16u) {
        for (uint32_t i = 0u; i < num_items; ++i) {
            if (items[i].n_tok == 0u) continue;
            VegaStatus st = vegart_dflash2_context_update(
                dflash2_weights, items[i].slot_id, items[i].tok_lo, total_batch_tokens,
                items[i].n_tok, items[i].start_pos, stage0_taps, stage1_taps, stream);
            if (st != VEGA_OK) return st;
        }
        return VEGA_OK;
    }

    VegaStatus st = status_from_hip(hipSetDevice(1));
    if (st != VEGA_OK) return st;
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);

    Df2CtxBatchTokens tok_map{};
    int cursor = 0;
    for (uint32_t i = 0u; i < num_items; ++i) {
        for (uint32_t j = 0u; j < items[i].n_tok; ++j) {
            tok_map.slot_id[cursor] = items[i].slot_id;
            tok_map.src_tok[cursor] = items[i].tok_lo + j;
            tok_map.pos[cursor] = static_cast<int32_t>(items[i].start_pos + j);
            ++cursor;
        }
    }
    const int m = cursor;

    const int n_embd = static_cast<int>(ctx->n_embd);
    const int n_kv = static_cast<int>(ctx->n_kv_heads);
    const int hd = static_cast<int>(ctx->head_dim);
    const int ring_slots = static_cast<int>(ctx->ring_slots);
    const int kv_dim = n_kv * hd;
    const int tap_dim = 5 * n_embd;
    const size_t per_layer_half = static_cast<size_t>(n_kv) * ring_slots * hd;
    const size_t per_slot_floats = static_cast<size_t>(ctx->n_layers) * 2u * per_layer_half;

    Df2Arena arena{reinterpret_cast<uint8_t*>(ctx->scratch_base), 0u, static_cast<size_t>(ctx->scratch_bytes)};
    auto* taps_5x = arena.alloc<float>(static_cast<size_t>(m) * tap_dim);
    auto* xq = arena.alloc<int8_t>(static_cast<size_t>(m) * tap_dim);
    auto* xd = arena.alloc<float>(static_cast<size_t>(m) * (tap_dim / 32));
    auto* xsum = arena.alloc<int16_t>(static_cast<size_t>(m) * (tap_dim / 32));
    auto* fcy = arena.alloc<float>(static_cast<size_t>(m) * n_embd);
    auto* rope_tab = arena.alloc<float>(static_cast<size_t>(m) * 128);
    auto* kc = arena.alloc<float>(static_cast<size_t>(m) * kv_dim);
    auto* vc = arena.alloc<float>(static_cast<size_t>(m) * kv_dim);
    if (vc == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

    const int64_t pack_total = static_cast<int64_t>(m) * tap_dim;
    hipLaunchKernelGGL(df2_pack_taps_batch_kernel,
                       dim3(static_cast<unsigned>((pack_total + 255) / 256)), dim3(256), 0, hip_stream,
                       stage0_taps, stage1_taps, tok_map, total_batch_tokens, m, n_embd, taps_5x);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    st = launch_df2_quant_rows_xsum(taps_5x, tap_dim, m, xq, xd, xsum, hip_stream);
    if (st != VEGA_OK) return st;

    st = launch_df2_gemm_q4_xsum(ctx->fc_weight.wq, ctx->fc_weight.wd, xq, xd, xsum,
                                 fcy, tap_dim, n_embd, m, hip_stream);
    if (st != VEGA_OK) return st;

    st = launch_rms_norm_weighted(fcy, ctx->hidden_norm, m, n_embd, ctx->rms_eps, hip_stream);
    if (st != VEGA_OK) return st;

    st = launch_df2_quant_rows_xsum(fcy, n_embd, m, xq, xd, xsum, hip_stream);
    if (st != VEGA_OK) return st;

    hipLaunchKernelGGL(df2_rope_table_pos_kernel, dim3(static_cast<unsigned>(m)), dim3(64), 0, hip_stream,
                       tok_map, m, ctx->rope_theta, rope_tab);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    for (uint32_t l = 0u; l < ctx->n_layers; ++l) {
        const VegaDFlash2LayerWeights& lw = ctx->layers[l];
        st = launch_df2_gemm_q4_qkv(nullptr, nullptr, nullptr, 0,
                                    lw.k_proj.wq, lw.k_proj.wd, kc, kv_dim,
                                    lw.v_proj.wq, lw.v_proj.wd, vc,
                                    xq, xd, xsum, n_embd, m, hip_stream);
        if (st != VEGA_OK) return st;

        const size_t layer_k_off = (static_cast<size_t>(l) * 2u) * per_layer_half;
        hipLaunchKernelGGL(df2_kv_ring_write_batch_kernel,
                           dim3(static_cast<unsigned>(m), static_cast<unsigned>(n_kv)),
                           dim3(kDf2Hd), 0, hip_stream,
                           kc, vc, lw.k_norm, tok_map, rope_tab,
                           reinterpret_cast<uint16_t*>(ctx->kv_rings_base),
                           per_slot_floats, layer_k_off, per_layer_half,
                           ring_slots, n_kv, ctx->rms_eps,
                           ctx->ring_tags, ctx->slot_epochs, (l == 0u) ? 1 : 0);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    }
    return VEGA_OK;
}

extern "C" VegaStatus vegart_dflash2_draft_batch(
    const void* dflash2_weights,
    const VegaDFlash2DraftDesc* desc,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;

    if (dflash2_weights == nullptr || desc == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (desc->abi_version != VEGART_FFI_ABI_VERSION ||
        desc->struct_size != sizeof(VegaDFlash2DraftDesc)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    const auto* ctx = reinterpret_cast<const VegaDFlash2Context*>(dflash2_weights);
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaDFlash2Context)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (desc->num_slots == 0u) return VEGA_OK;
    if ((desc->out_draft_q_toks == nullptr) != (desc->out_draft_q_probs == nullptr)) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (desc->max_draft_tokens_per_slot == 0u ||
        desc->draft_tokens_per_slot == nullptr ||
        desc->slot_ids == nullptr ||
        desc->seed_tokens == nullptr ||
        desc->next_positions == nullptr ||
        desc->out_draft_tokens == nullptr ||
        desc->out_draft_counts == nullptr ||
        ctx->tok_emb_w == nullptr ||
        ctx->layers == nullptr ||
        ctx->kv_rings_base == nullptr ||
        ctx->ring_tags == nullptr ||
        ctx->slot_epochs == nullptr ||
        ctx->scratch_base == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }

    VegaStatus st = status_from_hip(hipSetDevice(1));
    if (st != VEGA_OK) return st;
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);

    const int n_embd = static_cast<int>(ctx->n_embd);
    const int n_heads = static_cast<int>(ctx->n_heads);
    const int n_kv = static_cast<int>(ctx->n_kv_heads);
    const int hd = static_cast<int>(ctx->head_dim);
    const int inter = static_cast<int>(ctx->inter_size);
    const int q_dim = n_heads * hd;
    const int kv_dim = n_kv * hd;
    const int ring_slots = static_cast<int>(ctx->ring_slots);
    const int conv_dyn_dim = 640;
    const int rank = static_cast<int>(ctx->selector_rank);
    const bool use_indexed = (ctx->indexed_vocab_ids != nullptr && ctx->indexed_vocab_size > 0u);
    const int vocab_width = use_indexed ? static_cast<int>(ctx->indexed_vocab_size)
                                        : static_cast<int>(ctx->vocab_size);

    /* Host-passed per-slot arrays (num_slots <= 64) are read cleanly on host for loop control. */
    const size_t per_layer_half = static_cast<size_t>(n_kv) * ring_slots * hd;
    const size_t per_slot_floats = static_cast<size_t>(ctx->n_layers) * 2u * per_layer_half;
    const bool use_selector = (ctx->selector_proj.wq != nullptr && ctx->pred_codebook_q4 != nullptr &&
                               ctx->succ_codebook_q4 != nullptr && rank == 256);

    uint32_t total_draft_rows = 0u;
    for (uint32_t s_i = 0u; s_i < desc->num_slots; ++s_i) {
        const uint32_t req_k = desc->draft_tokens_per_slot[s_i];
        const uint32_t nd = min(req_k, min(desc->max_draft_tokens_per_slot, static_cast<uint32_t>(kDf2MaxDraft)));
        desc->out_draft_counts[s_i] = nd;
        if (nd > 0u && desc->slot_ids[s_i] >= ctx->max_slots) return VEGA_ERR_INVALID_ARG;
        total_draft_rows += nd;
    }
    if (total_draft_rows == 0u) return VEGA_OK;

    constexpr int kSlotBatchMax = 4; /* Batch up to 4 slots (32 rows) in ONE Q4_0 trunk weight sweep! */
    constexpr int kMaxTrunkRows = kSlotBatchMax * kDf2Block; /* 32 */
    constexpr int kHeadChunk = 16;   /* Matches single-pass <16> planar Q6_K LM head! */
    Df2Arena arena{reinterpret_cast<uint8_t*>(ctx->scratch_base), 0u, static_cast<size_t>(ctx->scratch_bytes)};
    auto* d_block_toks = arena.alloc<uint32_t>(kMaxTrunkRows);
    auto* rope_tab = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * 128);
    auto* h = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* xn = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* xc = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* dyn = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * conv_dyn_dim);
    auto* q = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * q_dim);
    auto* qn = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * q_dim);
    auto* k = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * kv_dim);
    auto* v = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * kv_dim);
    auto* kblk = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * kv_dim);
    auto* ao = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * q_dim);
    auto* o = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* gate = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * inter);
    auto* up = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * inter);
    auto* swiglu_buf = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * inter);
    auto* mlp = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* xq = arena.alloc<int8_t>(static_cast<size_t>(kMaxTrunkRows) * inter);
    auto* xd = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * (inter / 32));
    auto* xsum = arena.alloc<int16_t>(static_cast<size_t>(kMaxTrunkRows) * (inter / 32));
    auto* fn_all = arena.alloc<float>(static_cast<size_t>(total_draft_rows) * n_embd);
    auto* head_q8 = arena.alloc<block_q8_1>(static_cast<size_t>(kHeadChunk) * (n_embd / 32));
    auto* logits = arena.alloc<float>(static_cast<size_t>(kHeadChunk) * vocab_width);
    auto* top_cval = arena.alloc<float>(static_cast<size_t>(kHeadChunk) * kDf2TopBlocks * kDf2TopK);
    auto* top_cidx = arena.alloc<int32_t>(static_cast<size_t>(kHeadChunk) * kDf2TopBlocks * kDf2TopK);
    auto* top_val_all = arena.alloc<float>(static_cast<size_t>(total_draft_rows) * kDf2TopK);
    auto* top_tok_all = arena.alloc<int32_t>(static_cast<size_t>(total_draft_rows) * kDf2TopK);
    auto* hsel_all = use_selector ? arena.alloc<float>(static_cast<size_t>(total_draft_rows) * rank) : nullptr;
    auto* attn_part_o = arena.alloc<float>(static_cast<size_t>(kDf2AttnBufSlots) * kDf2Block * q_dim);
    auto* attn_part_m = arena.alloc<float>(static_cast<size_t>(kDf2AttnBufSlots) * kDf2Block * n_heads);
    auto* attn_part_l = arena.alloc<float>(static_cast<size_t>(kDf2AttnBufSlots) * kDf2Block * n_heads);
    if (attn_part_l == nullptr || (use_selector && hsel_all == nullptr)) return VEGA_ERR_OUT_OF_MEMORY;

    /* Lever 2A fused MLP: `gate_up+SwiGLU+Q8` writes the `down_proj` activations into `swiglu_buf` storage (unused on
     * that path) because the GEMM still stages `xq/xd/xsum` from other CTAs. */
    auto* mlp_xq = reinterpret_cast<int8_t*>(swiglu_buf);
    auto* mlp_xd = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(swiglu_buf) +
                                            df2_align256(static_cast<size_t>(kMaxTrunkRows) * inter));
    auto* mlp_xsum = reinterpret_cast<int16_t*>(reinterpret_cast<uint8_t*>(mlp_xd) +
                                                df2_align256(static_cast<size_t>(kMaxTrunkRows) * (inter / 32) * 4u));

    /* Collect active slot indices so we batch up to 4 slots (32 rows) in ONE 5-layer Q4_0 sweep! */
    uint32_t active_slots[64];
    uint32_t n_active = 0u;
    for (uint32_t s_i = 0u; s_i < desc->num_slots && n_active < 64u; ++s_i) {
        if (desc->out_draft_counts[s_i] > 0u) active_slots[n_active++] = s_i;
    }

    /* Phase 1: Batched 5-layer block-diffusion trunk (up to 4 slots = 32 rows per weight sweep!). */
    (void)xc; (void)ao; (void)gate; (void)up;
    Df2PhaseTimer ptimer;
    uint32_t row_cursor = 0u;
    bool fused_final_dual_quant = false;
    for (uint32_t a0 = 0u; a0 < n_active; a0 += static_cast<uint32_t>(kSlotBatchMax)) {
        const uint32_t bs = min(static_cast<uint32_t>(kSlotBatchMax), n_active - a0);
        const int batch_rows = static_cast<int>(bs) * kDf2Block;
        const bool fuse_mlp_q8 = df2_gate_up_swiglu_q8_supported(inter, batch_rows); /* bs <= 2 */

        Df2SlotBatchArgs bargs{};
        int max_nkeys = kDf2Block;
        const int win_len = static_cast<int>(ctx->window);
        for (uint32_t bi = 0u; bi < bs; ++bi) {
            const uint32_t s_i = active_slots[a0 + bi];
            bargs.slot_ids[bi] = desc->slot_ids[s_i];
            bargs.anchor_pos[bi] = static_cast<int32_t>(desc->next_positions[s_i]);
            bargs.seed_tokens[bi] = desc->seed_tokens[s_i];
            const int lo_k = (bargs.anchor_pos[bi] - (win_len - 1) > 0) ? (bargs.anchor_pos[bi] - (win_len - 1)) : 0;
            const int nk = (bargs.anchor_pos[bi] - lo_k) + kDf2Block;
            if (nk > max_nkeys) max_nkeys = nk;
        }
        const int n_splits = df2_choose_n_splits(bs, max_nkeys);
        if (a0 == 0u) {
            ptimer.init(hip_stream, desc->num_slots, total_draft_rows, bargs.anchor_pos[0], n_splits);
        }

        /* 1. Build 8-row block tokens & RoPE tables for all `bs` slots in 1 batched launch each. */
        hipLaunchKernelGGL(df2_fill_block_tokens_batch_kernel, dim3(bs), dim3(64), 0, hip_stream,
                           bargs, ctx->mask_token, d_block_toks);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(df2_rope_table_batch_kernel, dim3(kDf2Block, bs), dim3(64), 0, hip_stream,
                           bargs, ctx->rope_theta, rope_tab);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        st = launch_embed_rows(ctx->tok_emb_quant, ctx->tok_emb_w, ctx->tok_emb_row_bytes,
                               d_block_toks, batch_rows, n_embd, h, hip_stream);
        if (st != VEGA_OK) return st;
        ptimer.mark(ptimer.ms_embed);

        const unsigned conv_grid = static_cast<unsigned>((kDf2Block * n_embd + 255) / 256);
        const unsigned conv_q_grid = static_cast<unsigned>(((kDf2Block * (n_embd >> 5)) + 7) / 8);
        const bool can_fuse_norm256 = ((n_embd & 255) == 0 && n_embd <= 4096);
        const unsigned norm_grid = static_cast<unsigned>((batch_rows + 3) / 4);

        /* 2. 5-layer Q4_0 DFlash2 trunk: ALL GEMMs + conv + norm/RoPE + attention batched across `bs` slots! */
        for (uint32_t l = 0u; l < ctx->n_layers; ++l) {
            const VegaDFlash2LayerWeights& lw = ctx->layers[l];

            if (l == 0u || !can_fuse_norm256) {
                if (can_fuse_norm256) {
                    hipLaunchKernelGGL(df2_rms_norm_quant_xsum_kernel, dim3(static_cast<unsigned>(batch_rows)), dim3(256),
                                       0, hip_stream, h, lw.input_norm, xn, xq, xd, xsum, batch_rows, n_embd, ctx->rms_eps);
                    st = status_from_hip(hipGetLastError());
                    if (st != VEGA_OK) return st;
                } else {
                    hipLaunchKernelGGL(df2_rms_norm_out_kernel, dim3(norm_grid), dim3(256), 0, hip_stream,
                                       h, lw.input_norm, xn, batch_rows, n_embd, ctx->rms_eps);
                    st = status_from_hip(hipGetLastError());
                    if (st != VEGA_OK) return st;
                    st = launch_df2_quant_rows_xsum(xn, n_embd, batch_rows, xq, xd, xsum, hip_stream);
                    if (st != VEGA_OK) return st;
                }
            }
            st = launch_df2_gemm_q4_xsum(lw.attn_conv_kp.wq, lw.attn_conv_kp.wd, xq, xd, xsum,
                                         dyn, n_embd, conv_dyn_dim, batch_rows, hip_stream);
            if (st != VEGA_OK) return st;

            hipLaunchKernelGGL(df2_conv2_quant_xsum_batch_kernel, dim3(conv_q_grid, bs), dim3(256), 0, hip_stream,
                               xn, dyn, conv_dyn_dim, 0, lw.attn_conv_base, xq, xd, xsum,
                               kDf2Block, n_embd, static_cast<int>(ctx->conv_group));
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;

            st = launch_df2_gemm_q4_qkv(lw.q_proj.wq, lw.q_proj.wd, q, q_dim,
                                        lw.k_proj.wq, lw.k_proj.wd, k, kv_dim,
                                        lw.v_proj.wq, lw.v_proj.wd, v,
                                        xq, xd, xsum, n_embd, batch_rows, hip_stream);
            if (st != VEGA_OK) return st;
            ptimer.mark(ptimer.ms_trunk_gemm);

            hipLaunchKernelGGL(df2_norm_rope_qk_batch_kernel,
                               dim3(kDf2Block, static_cast<unsigned>(n_heads + n_kv), bs),
                               dim3(kDf2Hd), 0, hip_stream,
                               q, k, lw.q_norm, lw.k_norm, rope_tab, qn, kblk,
                               n_heads, n_kv, ctx->rms_eps);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;

            const size_t layer_k_off = (static_cast<size_t>(l) * 2u) * per_layer_half;
            hipLaunchKernelGGL(df2_attn_splitk_batch_kernel,
                               dim3(static_cast<unsigned>(n_kv), static_cast<unsigned>(n_splits), bs),
                               dim3(256), 0, hip_stream,
                               qn, reinterpret_cast<const uint16_t*>(ctx->kv_rings_base),
                               per_slot_floats, layer_k_off, per_layer_half,
                               kblk, v, bargs, ring_slots, win_len,
                               n_heads, n_kv, ctx->ring_tags, ctx->slot_epochs,
                               xq, xd, xsum, attn_part_o, attn_part_m, attn_part_l);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
            if (n_splits > 1) {
                hipLaunchKernelGGL(df2_attn_merge_batch_kernel,
                                   dim3(static_cast<unsigned>(n_heads), kDf2Block, bs),
                                   dim3(64), 0, hip_stream,
                                   attn_part_o, attn_part_m, attn_part_l,
                                   n_splits, n_heads, xq, xd, xsum);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;
            }
            ptimer.mark(ptimer.ms_trunk_attn);

            st = launch_df2_gemm_q4_xsum(lw.o_proj.wq, lw.o_proj.wd, xq, xd, xsum,
                                         o, q_dim, n_embd, batch_rows, hip_stream);
            if (st != VEGA_OK) return st;

            if (can_fuse_norm256) {
                launch_df2_conv2_resid_nq(kM9Df2Conv2Unroll, dim3(kDf2Block, bs), hip_stream,
                                   o, dyn, conv_dyn_dim, 320, lw.attn_conv_base + 2 * n_embd,
                                   h, lw.post_attn_norm, xn, xq, xd, xsum,
                                   kDf2Block, n_embd, static_cast<int>(ctx->conv_group), ctx->rms_eps);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;
            } else {
                hipLaunchKernelGGL(df2_conv2_batch_kernel, dim3(conv_grid, bs), dim3(256), 0, hip_stream,
                                   o, dyn, conv_dyn_dim, 320, lw.attn_conv_base + 2 * n_embd, h, h,
                                   kDf2Block, n_embd, static_cast<int>(ctx->conv_group));
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;
                hipLaunchKernelGGL(df2_rms_norm_out_kernel, dim3(norm_grid), dim3(256), 0, hip_stream,
                                   h, lw.post_attn_norm, xn, batch_rows, n_embd, ctx->rms_eps);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;
                st = launch_df2_quant_rows_xsum(xn, n_embd, batch_rows, xq, xd, xsum, hip_stream);
                if (st != VEGA_OK) return st;
            }
            st = launch_df2_gemm_q4_xsum(lw.mlp_conv_kp.wq, lw.mlp_conv_kp.wd, xq, xd, xsum,
                                         dyn, n_embd, conv_dyn_dim, batch_rows, hip_stream);
            if (st != VEGA_OK) return st;

            hipLaunchKernelGGL(df2_conv2_quant_xsum_batch_kernel, dim3(conv_q_grid, bs), dim3(256), 0, hip_stream,
                               xn, dyn, conv_dyn_dim, 0, lw.mlp_conv_base, xq, xd, xsum,
                               kDf2Block, n_embd, static_cast<int>(ctx->conv_group));
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;

            if (fuse_mlp_q8) {
                st = launch_df2_gemm_q4_gate_up_swiglu_q8(lw.gate_proj.wq, lw.gate_proj.wd,
                                                          lw.up_proj.wq, lw.up_proj.wd,
                                                          xq, xd, xsum, mlp_xq, mlp_xd, mlp_xsum,
                                                          n_embd, inter, batch_rows, hip_stream);
                if (st != VEGA_OK) return st;
                st = launch_df2_gemm_q4_xsum(lw.down_proj.wq, lw.down_proj.wd, mlp_xq, mlp_xd, mlp_xsum,
                                             mlp, inter, n_embd, batch_rows, hip_stream);
                if (st != VEGA_OK) return st;
            } else {
                st = launch_df2_gemm_q4_gate_up_swiglu(lw.gate_proj.wq, lw.gate_proj.wd,
                                                       lw.up_proj.wq, lw.up_proj.wd,
                                                       xq, xd, xsum, swiglu_buf,
                                                       n_embd, inter, batch_rows, hip_stream,
                                                       gate, up);
                if (st != VEGA_OK) return st;

                st = launch_df2_quant_rows_xsum(swiglu_buf, inter, batch_rows, xq, xd, xsum, hip_stream);
                if (st != VEGA_OK) return st;
                st = launch_df2_gemm_q4_xsum(lw.down_proj.wq, lw.down_proj.wd, xq, xd, xsum,
                                             mlp, inter, n_embd, batch_rows, hip_stream);
                if (st != VEGA_OK) return st;
            }

            if (can_fuse_norm256 && (l + 1u < ctx->n_layers)) {
                launch_df2_conv2_resid_nq(kM9Df2Conv2Unroll, dim3(kDf2Block, bs), hip_stream,
                                   mlp, dyn, conv_dyn_dim, 320, lw.mlp_conv_base + 2 * n_embd,
                                   h, ctx->layers[l + 1u].input_norm, xn, xq, xd, xsum,
                                   kDf2Block, n_embd, static_cast<int>(ctx->conv_group), ctx->rms_eps);
            } else {
                hipLaunchKernelGGL(df2_conv2_batch_kernel, dim3(conv_grid, bs), dim3(256), 0, hip_stream,
                                   mlp, dyn, conv_dyn_dim, 320, lw.mlp_conv_base + 2 * n_embd, h, h,
                                   kDf2Block, n_embd, static_cast<int>(ctx->conv_group));
            }
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
            ptimer.mark(ptimer.ms_trunk_gemm);
        }

        /* 3. Final RMSNorm on draft rows 1..=ndraft per slot directly into contiguous `fn_all` (or fused dual quant!). */
        bool uniform_ndraft = (a0 == 0u && bs == n_active && total_draft_rows <= static_cast<uint32_t>(kHeadChunk) && can_fuse_norm256);
        uint32_t ndraft0 = uniform_ndraft ? desc->out_draft_counts[active_slots[0]] : 0u;
        if (uniform_ndraft) {
            for (uint32_t bi = 1u; bi < bs; ++bi) {
                if (desc->out_draft_counts[active_slots[bi]] != ndraft0) {
                    uniform_ndraft = false;
                    break;
                }
            }
        }
        if (uniform_ndraft && ndraft0 > 0u) {
            hipLaunchKernelGGL(df2_final_norm_dual_quant_batch_kernel,
                               dim3(ndraft0, bs), dim3(256), 0, hip_stream,
                               h, ctx->final_norm, head_q8,
                               use_selector ? xq : nullptr,
                               use_selector ? xd : nullptr,
                               use_selector ? xsum : nullptr,
                               static_cast<int>(ndraft0), n_embd, ctx->rms_eps);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
            row_cursor += total_draft_rows;
            fused_final_dual_quant = true;
        } else {
            for (uint32_t bi = 0u; bi < bs; ++bi) {
                const uint32_t s_i = active_slots[a0 + bi];
                const uint32_t ndraft = desc->out_draft_counts[s_i];
                const size_t r_off = static_cast<size_t>(bi) * kDf2Block;
                hipLaunchKernelGGL(df2_rms_norm_out_kernel,
                                   dim3(static_cast<unsigned>((ndraft + 3u) / 4u)), dim3(256), 0, hip_stream,
                                   h + (r_off + 1u) * n_embd, ctx->final_norm,
                                   fn_all + static_cast<size_t>(row_cursor) * n_embd,
                                   static_cast<int>(ndraft), n_embd, ctx->rms_eps);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;
                row_cursor += ndraft;
            }
        }
    }

    /* Phase 2: Batched Target Planar Q6_K LM Head + Top-16 + Selector Projection in chunks of 16 rows
     * (reads the 220 MiB target LM head ONCE across up to 16 draft rows instead of once per slot!). */
    for (uint32_t r0 = 0u; r0 < total_draft_rows; r0 += static_cast<uint32_t>(kHeadChunk)) {
        const uint32_t rc = min(static_cast<uint32_t>(kHeadChunk), total_draft_rows - r0);
        const float* fn_chunk = fn_all + static_cast<size_t>(r0) * n_embd;

        if (!fused_final_dual_quant) {
            st = launch_quantize_q8_1(fn_chunk, head_q8, static_cast<int64_t>(rc) * n_embd, hip_stream);
            if (st != VEGA_OK) return st;
        }

        st = launch_mmvq_planar_q6k(ctx->target_head_q6k, head_q8, logits, static_cast<int>(rc),
                                    use_indexed ? ctx->indexed_vocab_ids : nullptr, vocab_width, hip_stream);
        if (st != VEGA_OK) return st;
        ptimer.mark(ptimer.ms_lm_head);

        if ((vocab_width + kDf2TopBlocks - 1) / kDf2TopBlocks <= 2048) {
            hipLaunchKernelGGL(df2_topk_part_reg_wave64_kernel,
                               dim3(rc, kDf2TopBlocks), dim3(256), 0, hip_stream,
                               logits, vocab_width, top_cval, top_cidx);
        } else {
            hipLaunchKernelGGL(df2_topk_part_wave64_kernel,
                               dim3(rc, kDf2TopBlocks), dim3(256), 0, hip_stream,
                               logits, vocab_width, top_cval, top_cidx);
        }
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(df2_topk_merge_wave64_kernel,
                           dim3(rc), dim3(256), 0, hip_stream,
                           top_cval, top_cidx, use_indexed ? ctx->indexed_vocab_ids : nullptr,
                           top_val_all + static_cast<size_t>(r0) * kDf2TopK,
                           top_tok_all + static_cast<size_t>(r0) * kDf2TopK);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        if (use_selector) {
            if (!fused_final_dual_quant) {
                st = launch_df2_quant_rows_xsum(fn_chunk, n_embd, static_cast<int>(rc), xq, xd, xsum, hip_stream);
                if (st != VEGA_OK) return st;
            }
            st = launch_df2_gemm_q4_xsum(ctx->selector_proj.wq, ctx->selector_proj.wd, xq, xd, xsum,
                                         hsel_all + static_cast<size_t>(r0) * rank,
                                         n_embd, rank, static_cast<int>(rc), hip_stream);
            if (st != VEGA_OK) return st;
        }
    }

    /* Phase 3: Q4_0 Candidate Selector walk per active slot starting from its anchor token. */
    const VegaDf2DraftCalibration cal = df2_draft_calibration();
    float depth_mult[kDf2CalDepths];
    df2_cal_depth_multipliers(cal, depth_mult);
    row_cursor = 0u;
    for (uint32_t s_i = 0u; s_i < desc->num_slots; ++s_i) {
        const uint32_t ndraft = desc->out_draft_counts[s_i];
        if (ndraft == 0u) continue;

        uint32_t* slot_out_toks = desc->out_draft_tokens
                                + static_cast<size_t>(s_i) * desc->max_draft_tokens_per_slot;
        float* slot_out_probs = (desc->out_draft_probs != nullptr)
                                    ? (desc->out_draft_probs
                                       + static_cast<size_t>(s_i) * desc->max_draft_tokens_per_slot)
                                    : nullptr;
        const float* slot_top_val = top_val_all + static_cast<size_t>(row_cursor) * kDf2TopK;
        const int32_t* slot_top_tok = top_tok_all + static_cast<size_t>(row_cursor) * kDf2TopK;
        const size_t q_off = static_cast<size_t>(s_i) * desc->max_draft_tokens_per_slot * kDf2TopK;
        uint32_t* slot_q_toks = (desc->out_draft_q_toks != nullptr) ? desc->out_draft_q_toks + q_off : nullptr;
        float* slot_q_probs = (desc->out_draft_q_probs != nullptr) ? desc->out_draft_q_probs + q_off : nullptr;

        if (use_selector) {
            const float raw_temp = (desc->temperatures != nullptr) ? desc->temperatures[s_i] : 0.0f;
            Df2DraftSampling smp{};
            smp.temp = (raw_temp > 0.0f) ? raw_temp : 0.0f;
            smp.top_p = df2_cal_top_p(cal, (desc->top_ps != nullptr) ? desc->top_ps[s_i] : 1.0f);
            smp.top_k = (desc->top_ks != nullptr) ? desc->top_ks[s_i] : 0u;
            for (int k = 0; k < kDf2CalDepths; ++k) smp.tscale[k] = depth_mult[k];
            smp.pos0 = desc->next_positions[s_i];
            smp.seed = (desc->rng_seeds != nullptr) ? desc->rng_seeds[s_i] : 0ull;
            launch_df2_select_q4_slot(hsel_all + static_cast<size_t>(row_cursor) * rank,
                                      slot_top_val, slot_top_tok,
                                      ctx->pred_codebook_q4, ctx->succ_codebook_q4,
                                      rank, static_cast<int>(ndraft), desc->seed_tokens[s_i], smp,
                                      slot_out_toks, slot_out_probs, slot_q_toks, slot_q_probs,
                                      /*legacy=*/false, hip_stream);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        } else {
            hipLaunchKernelGGL(df2_pick_top0_kernel, dim3(1), dim3(64), 0, hip_stream,
                               slot_top_tok, static_cast<int>(ndraft), slot_out_toks, slot_out_probs,
                               slot_q_toks, slot_q_probs);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        }
        row_cursor += ndraft;
    }
    ptimer.mark(ptimer.ms_topk_sel);
    ptimer.flush();

    return VEGA_OK;
}

extern "C" VegaStatus vegart_dflash2_set_draft_calibration(const VegaDf2DraftCalibration* cal) {
    using namespace vegart::kernels;
    if (cal == nullptr) return VEGA_ERR_INVALID_ARG;
    Df2CalState& s = df2_cal_state();
    std::lock_guard<std::mutex> lk(s.mu);
    df2_cal_init_locked(s);
    VegaDf2DraftCalibration base = *cal;
    /* The legacy env scale still multiplies the configured scalar. */
    if (const char* v = std::getenv("VEGART_DF2_DRAFT_TEMP_SCALE")) {
        char* end = nullptr;
        const float f = std::strtof(v, &end);
        if (end != v) base.temp_scale *= df2_clamp_tscale(f);
    }
    df2_cal_sanitize(base);
    s.base = base;
    df2_cal_refresh_locked(s, /*force=*/true);
    return VEGA_OK;
}

extern "C" VegaStatus vegart_dflash2_get_draft_calibration(VegaDf2DraftCalibration* out) {
    using namespace vegart::kernels;
    if (out == nullptr) return VEGA_ERR_INVALID_ARG;
    *out = df2_draft_calibration();
    return VEGA_OK;
}

extern "C" VegaStatus vegart_dflash2_upload_draft_graph_args(
    const void* dflash2_weights,
    uint32_t num_slots,
    const uint16_t* slot_ids,
    const uint32_t* seed_tokens,
    const uint32_t* next_positions,
    const float* temperatures,
    const float* top_ps,
    const uint32_t* top_ks,
    const uint64_t* rng_seeds,
    void* pinned_staging_host,
    uint32_t* out_n_splits,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;

    static_assert(sizeof(Df2SlotBatchArgs) <= 256u, "Df2SlotBatchArgs exceeds reserved 256B header");
    if (dflash2_weights == nullptr || slot_ids == nullptr || seed_tokens == nullptr ||
        next_positions == nullptr || pinned_staging_host == nullptr || out_n_splits == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    const auto* ctx = reinterpret_cast<const VegaDFlash2Context*>(dflash2_weights);
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaDFlash2Context)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (num_slots == 0u || num_slots > 4u || ctx->scratch_base == nullptr || ctx->scratch_bytes < 256u) {
        return VEGA_ERR_INVALID_ARG;
    }

    Df2SlotBatchArgs bargs{};
    int max_nkeys = kDf2Block;
    const int win_len = static_cast<int>(ctx->window);
    const VegaDf2DraftCalibration cal = df2_draft_calibration();
    df2_cal_depth_multipliers(cal, bargs.depth_tscale);
    for (uint32_t bi = 0u; bi < num_slots; ++bi) {
        if (slot_ids[bi] >= ctx->max_slots) return VEGA_ERR_INVALID_ARG;
        bargs.slot_ids[bi] = slot_ids[bi];
        bargs.anchor_pos[bi] = static_cast<int32_t>(next_positions[bi]);
        bargs.seed_tokens[bi] = seed_tokens[bi];
        const float raw_temp = (temperatures != nullptr) ? temperatures[bi] : 0.0f;
        bargs.temps[bi] = (raw_temp > 0.0f) ? raw_temp : 0.0f;
        bargs.top_ps[bi] = df2_cal_top_p(cal, (top_ps != nullptr) ? top_ps[bi] : 1.0f);
        bargs.top_ks[bi] = (top_ks != nullptr) ? top_ks[bi] : 0u;
        bargs.rng_seeds[bi] = (rng_seeds != nullptr) ? rng_seeds[bi] : 0ull;
        const int lo_k = (bargs.anchor_pos[bi] - (win_len - 1) > 0) ? (bargs.anchor_pos[bi] - (win_len - 1)) : 0;
        const int nk = (bargs.anchor_pos[bi] - lo_k) + kDf2Block;
        if (nk > max_nkeys) max_nkeys = nk;
    }
    *out_n_splits = static_cast<uint32_t>(df2_choose_n_splits(num_slots, max_nkeys));
    std::memcpy(pinned_staging_host, &bargs, sizeof(Df2SlotBatchArgs));

    VegaStatus st = status_from_hip(hipSetDevice(1));
    if (st != VEGA_OK) return st;
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);
    return status_from_hip(hipMemcpyAsync(ctx->scratch_base, pinned_staging_host,
                                          sizeof(Df2SlotBatchArgs), hipMemcpyHostToDevice, hip_stream));
}

extern "C" VegaStatus vegart_dflash2_draft_batch_graph_body(
    const void* dflash2_weights,
    uint32_t num_slots,
    uint32_t draft_tokens_per_slot,
    uint32_t n_splits_u32,
    uint32_t* out_draft_tokens,
    uint32_t* out_draft_q_toks,
    float* out_draft_q_probs,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;

    if (dflash2_weights == nullptr || out_draft_tokens == nullptr ||
        (out_draft_q_toks == nullptr) != (out_draft_q_probs == nullptr)) {
        return VEGA_ERR_INVALID_ARG;
    }
    const auto* ctx = reinterpret_cast<const VegaDFlash2Context*>(dflash2_weights);
    if (ctx->abi_version != VEGART_WEIGHTS_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaDFlash2Context)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (num_slots == 0u || num_slots > 4u ||
        draft_tokens_per_slot == 0u || draft_tokens_per_slot > static_cast<uint32_t>(kDf2MaxDraft) ||
        n_splits_u32 == 0u || n_splits_u32 > static_cast<uint32_t>(num_slots == 1u ? kDf2AttnMaxSplits : kDf2AttnMultiSplits) ||
        ctx->tok_emb_w == nullptr || ctx->layers == nullptr || ctx->kv_rings_base == nullptr ||
        ctx->ring_tags == nullptr || ctx->slot_epochs == nullptr ||
        ctx->scratch_base == nullptr || ctx->scratch_bytes <= 256u) {
        return VEGA_ERR_INVALID_ARG;
    }

    VegaStatus st = status_from_hip(hipSetDevice(1));
    if (st != VEGA_OK) return st;
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);

    const int n_embd = static_cast<int>(ctx->n_embd);
    const int n_heads = static_cast<int>(ctx->n_heads);
    const int n_kv = static_cast<int>(ctx->n_kv_heads);
    const int hd = static_cast<int>(ctx->head_dim);
    const int inter = static_cast<int>(ctx->inter_size);
    const int q_dim = n_heads * hd;
    const int kv_dim = n_kv * hd;
    const int ring_slots = static_cast<int>(ctx->ring_slots);
    const int win_len = static_cast<int>(ctx->window);
    const int conv_dyn_dim = 640;
    const int rank = static_cast<int>(ctx->selector_rank);
    const bool use_indexed = (ctx->indexed_vocab_ids != nullptr && ctx->indexed_vocab_size > 0u);
    const int vocab_width = use_indexed ? static_cast<int>(ctx->indexed_vocab_size)
                                        : static_cast<int>(ctx->vocab_size);
    const size_t per_layer_half = static_cast<size_t>(n_kv) * ring_slots * hd;
    const size_t per_slot_floats = static_cast<size_t>(ctx->n_layers) * 2u * per_layer_half;
    const bool use_selector = (ctx->selector_proj.wq != nullptr && ctx->pred_codebook_q4 != nullptr &&
                               ctx->succ_codebook_q4 != nullptr && rank == 256);

    const uint32_t bs = num_slots;
    const uint32_t ndraft = draft_tokens_per_slot;
    const uint32_t total_draft_rows = bs * ndraft;
    const int batch_rows = static_cast<int>(bs) * kDf2Block;
    const int n_splits = static_cast<int>(n_splits_u32);
    const bool fuse_mlp_q8 = df2_gate_up_swiglu_q8_supported(inter, batch_rows); /* bs <= 2 */

    constexpr int kSlotBatchMax = 4;
    constexpr int kMaxTrunkRows = kSlotBatchMax * kDf2Block; /* 32 */
    constexpr int kHeadChunk = 16;

    const auto* d_bargs = reinterpret_cast<const Df2SlotBatchArgs*>(ctx->scratch_base);
    Df2Arena arena{reinterpret_cast<uint8_t*>(ctx->scratch_base) + 256u, 0u,
                   static_cast<size_t>(ctx->scratch_bytes) - 256u};
    auto* d_block_toks = arena.alloc<uint32_t>(kMaxTrunkRows);
    auto* rope_tab = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * 128);
    auto* h = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* xn = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* xc = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* dyn = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * conv_dyn_dim);
    auto* q = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * q_dim);
    auto* qn = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * q_dim);
    auto* k = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * kv_dim);
    auto* v = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * kv_dim);
    auto* kblk = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * kv_dim);
    auto* ao = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * q_dim);
    auto* o = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* gate = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * inter);
    auto* up = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * inter);
    auto* swiglu_buf = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * inter);
    auto* mlp = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * n_embd);
    auto* xq = arena.alloc<int8_t>(static_cast<size_t>(kMaxTrunkRows) * inter);
    auto* xd = arena.alloc<float>(static_cast<size_t>(kMaxTrunkRows) * (inter / 32));
    auto* xsum = arena.alloc<int16_t>(static_cast<size_t>(kMaxTrunkRows) * (inter / 32));
    auto* fn_all = arena.alloc<float>(static_cast<size_t>(total_draft_rows) * n_embd);
    auto* head_q8 = arena.alloc<block_q8_1>(static_cast<size_t>(kHeadChunk) * (n_embd / 32));
    auto* logits = arena.alloc<float>(static_cast<size_t>(kHeadChunk) * vocab_width);
    auto* top_cval = arena.alloc<float>(static_cast<size_t>(kHeadChunk) * kDf2TopBlocks * kDf2TopK);
    auto* top_cidx = arena.alloc<int32_t>(static_cast<size_t>(kHeadChunk) * kDf2TopBlocks * kDf2TopK);
    auto* top_val_all = arena.alloc<float>(static_cast<size_t>(total_draft_rows) * kDf2TopK);
    auto* top_tok_all = arena.alloc<int32_t>(static_cast<size_t>(total_draft_rows) * kDf2TopK);
    auto* hsel_all = use_selector ? arena.alloc<float>(static_cast<size_t>(total_draft_rows) * rank) : nullptr;
    auto* attn_part_o = arena.alloc<float>(static_cast<size_t>(kDf2AttnBufSlots) * kDf2Block * q_dim);
    auto* attn_part_m = arena.alloc<float>(static_cast<size_t>(kDf2AttnBufSlots) * kDf2Block * n_heads);
    auto* attn_part_l = arena.alloc<float>(static_cast<size_t>(kDf2AttnBufSlots) * kDf2Block * n_heads);
    if (attn_part_l == nullptr || (use_selector && hsel_all == nullptr)) return VEGA_ERR_OUT_OF_MEMORY;

    /* Lever 2A fused MLP: `gate_up+SwiGLU+Q8` writes the `down_proj` activations into `swiglu_buf` storage (unused on
     * that path) because the GEMM still stages `xq/xd/xsum` from other CTAs. */
    auto* mlp_xq = reinterpret_cast<int8_t*>(swiglu_buf);
    auto* mlp_xd = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(swiglu_buf) +
                                            df2_align256(static_cast<size_t>(kMaxTrunkRows) * inter));
    auto* mlp_xsum = reinterpret_cast<int16_t*>(reinterpret_cast<uint8_t*>(mlp_xd) +
                                                df2_align256(static_cast<size_t>(kMaxTrunkRows) * (inter / 32) * 4u));

    /* 1. Build 8-row block tokens & RoPE tables reading `d_bargs` from GPU scratch header. */
    hipLaunchKernelGGL(df2_fill_block_tokens_batch_dev_kernel, dim3(bs), dim3(64), 0, hip_stream,
                       d_bargs, ctx->mask_token, d_block_toks);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    hipLaunchKernelGGL(df2_rope_table_batch_dev_kernel, dim3(kDf2Block, bs), dim3(64), 0, hip_stream,
                       d_bargs, ctx->rope_theta, rope_tab);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    st = launch_embed_rows(ctx->tok_emb_quant, ctx->tok_emb_w, ctx->tok_emb_row_bytes,
                           d_block_toks, batch_rows, n_embd, h, hip_stream);
    if (st != VEGA_OK) return st;

    const unsigned conv_grid = static_cast<unsigned>((kDf2Block * n_embd + 255) / 256);
    const unsigned conv_q_grid = static_cast<unsigned>(((kDf2Block * (n_embd >> 5)) + 7) / 8);
    const bool can_fuse_norm256 = ((n_embd & 255) == 0 && n_embd <= 4096);
    const unsigned norm_grid = static_cast<unsigned>((batch_rows + 3) / 4);
    (void)xc; (void)ao; (void)gate; (void)up;

    /* 2. 5-layer Q4_0 DFlash2 trunk. */
    for (uint32_t l = 0u; l < ctx->n_layers; ++l) {
        const VegaDFlash2LayerWeights& lw = ctx->layers[l];

        if (l == 0u || !can_fuse_norm256) {
            if (can_fuse_norm256) {
                hipLaunchKernelGGL(df2_rms_norm_quant_xsum_kernel, dim3(static_cast<unsigned>(batch_rows)), dim3(256),
                                   0, hip_stream, h, lw.input_norm, xn, xq, xd, xsum, batch_rows, n_embd, ctx->rms_eps);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;
            } else {
                hipLaunchKernelGGL(df2_rms_norm_out_kernel, dim3(norm_grid), dim3(256), 0, hip_stream,
                                   h, lw.input_norm, xn, batch_rows, n_embd, ctx->rms_eps);
                st = status_from_hip(hipGetLastError());
                if (st != VEGA_OK) return st;
                st = launch_df2_quant_rows_xsum(xn, n_embd, batch_rows, xq, xd, xsum, hip_stream);
                if (st != VEGA_OK) return st;
            }
        }
        st = launch_df2_gemm_q4_xsum(lw.attn_conv_kp.wq, lw.attn_conv_kp.wd, xq, xd, xsum,
                                     dyn, n_embd, conv_dyn_dim, batch_rows, hip_stream);
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(df2_conv2_quant_xsum_batch_kernel, dim3(conv_q_grid, bs), dim3(256), 0, hip_stream,
                           xn, dyn, conv_dyn_dim, 0, lw.attn_conv_base, xq, xd, xsum,
                           kDf2Block, n_embd, static_cast<int>(ctx->conv_group));
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        st = launch_df2_gemm_q4_qkv(lw.q_proj.wq, lw.q_proj.wd, q, q_dim,
                                    lw.k_proj.wq, lw.k_proj.wd, k, kv_dim,
                                    lw.v_proj.wq, lw.v_proj.wd, v,
                                    xq, xd, xsum, n_embd, batch_rows, hip_stream);
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(df2_norm_rope_qk_batch_kernel,
                           dim3(kDf2Block, static_cast<unsigned>(n_heads + n_kv), bs),
                           dim3(kDf2Hd), 0, hip_stream,
                           q, k, lw.q_norm, lw.k_norm, rope_tab, qn, kblk,
                           n_heads, n_kv, ctx->rms_eps);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        const size_t layer_k_off = (static_cast<size_t>(l) * 2u) * per_layer_half;
        hipLaunchKernelGGL(df2_attn_splitk_batch_dev_kernel,
                           dim3(static_cast<unsigned>(n_kv), static_cast<unsigned>(n_splits), bs),
                           dim3(256), 0, hip_stream,
                           qn, reinterpret_cast<const uint16_t*>(ctx->kv_rings_base),
                           per_slot_floats, layer_k_off, per_layer_half,
                           kblk, v, d_bargs, ring_slots, win_len,
                           n_heads, n_kv, ctx->ring_tags, ctx->slot_epochs,
                           xq, xd, xsum, attn_part_o, attn_part_m, attn_part_l);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
        if (n_splits > 1) {
            hipLaunchKernelGGL(df2_attn_merge_batch_kernel,
                               dim3(static_cast<unsigned>(n_heads), kDf2Block, bs),
                               dim3(64), 0, hip_stream,
                               attn_part_o, attn_part_m, attn_part_l,
                               n_splits, n_heads, xq, xd, xsum);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        }

        st = launch_df2_gemm_q4_xsum(lw.o_proj.wq, lw.o_proj.wd, xq, xd, xsum,
                                     o, q_dim, n_embd, batch_rows, hip_stream);
        if (st != VEGA_OK) return st;

        if (can_fuse_norm256) {
            launch_df2_conv2_resid_nq(kM9Df2Conv2Unroll, dim3(kDf2Block, bs), hip_stream,
                               o, dyn, conv_dyn_dim, 320, lw.attn_conv_base + 2 * n_embd,
                               h, lw.post_attn_norm, xn, xq, xd, xsum,
                               kDf2Block, n_embd, static_cast<int>(ctx->conv_group), ctx->rms_eps);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        } else {
            hipLaunchKernelGGL(df2_conv2_batch_kernel, dim3(conv_grid, bs), dim3(256), 0, hip_stream,
                               o, dyn, conv_dyn_dim, 320, lw.attn_conv_base + 2 * n_embd, h, h,
                               kDf2Block, n_embd, static_cast<int>(ctx->conv_group));
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
            hipLaunchKernelGGL(df2_rms_norm_out_kernel, dim3(norm_grid), dim3(256), 0, hip_stream,
                               h, lw.post_attn_norm, xn, batch_rows, n_embd, ctx->rms_eps);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
            st = launch_df2_quant_rows_xsum(xn, n_embd, batch_rows, xq, xd, xsum, hip_stream);
            if (st != VEGA_OK) return st;
        }
        st = launch_df2_gemm_q4_xsum(lw.mlp_conv_kp.wq, lw.mlp_conv_kp.wd, xq, xd, xsum,
                                     dyn, n_embd, conv_dyn_dim, batch_rows, hip_stream);
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(df2_conv2_quant_xsum_batch_kernel, dim3(conv_q_grid, bs), dim3(256), 0, hip_stream,
                           xn, dyn, conv_dyn_dim, 0, lw.mlp_conv_base, xq, xd, xsum,
                           kDf2Block, n_embd, static_cast<int>(ctx->conv_group));
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        if (fuse_mlp_q8) {
            st = launch_df2_gemm_q4_gate_up_swiglu_q8(lw.gate_proj.wq, lw.gate_proj.wd,
                                                      lw.up_proj.wq, lw.up_proj.wd,
                                                      xq, xd, xsum, mlp_xq, mlp_xd, mlp_xsum,
                                                      n_embd, inter, batch_rows, hip_stream);
            if (st != VEGA_OK) return st;
            st = launch_df2_gemm_q4_xsum(lw.down_proj.wq, lw.down_proj.wd, mlp_xq, mlp_xd, mlp_xsum,
                                         mlp, inter, n_embd, batch_rows, hip_stream);
            if (st != VEGA_OK) return st;
        } else {
            st = launch_df2_gemm_q4_gate_up_swiglu(lw.gate_proj.wq, lw.gate_proj.wd,
                                                   lw.up_proj.wq, lw.up_proj.wd,
                                                   xq, xd, xsum, swiglu_buf,
                                                   n_embd, inter, batch_rows, hip_stream,
                                                   gate, up);
            if (st != VEGA_OK) return st;

            st = launch_df2_quant_rows_xsum(swiglu_buf, inter, batch_rows, xq, xd, xsum, hip_stream);
            if (st != VEGA_OK) return st;
            st = launch_df2_gemm_q4_xsum(lw.down_proj.wq, lw.down_proj.wd, xq, xd, xsum,
                                         mlp, inter, n_embd, batch_rows, hip_stream);
            if (st != VEGA_OK) return st;
        }

        if (can_fuse_norm256 && (l + 1u < ctx->n_layers)) {
            launch_df2_conv2_resid_nq(kM9Df2Conv2Unroll, dim3(kDf2Block, bs), hip_stream,
                               mlp, dyn, conv_dyn_dim, 320, lw.mlp_conv_base + 2 * n_embd,
                               h, ctx->layers[l + 1u].input_norm, xn, xq, xd, xsum,
                               kDf2Block, n_embd, static_cast<int>(ctx->conv_group), ctx->rms_eps);
        } else {
            hipLaunchKernelGGL(df2_conv2_batch_kernel, dim3(conv_grid, bs), dim3(256), 0, hip_stream,
                               mlp, dyn, conv_dyn_dim, 320, lw.mlp_conv_base + 2 * n_embd, h, h,
                               kDf2Block, n_embd, static_cast<int>(ctx->conv_group));
        }
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    }

    /* 3. Final RMSNorm on draft rows 1..=ndraft per slot directly into contiguous `fn_all` (or fused dual quant!). */
    const bool fused_final_dual_quant = (total_draft_rows <= static_cast<uint32_t>(kHeadChunk) && can_fuse_norm256);
    if (fused_final_dual_quant) {
        hipLaunchKernelGGL(df2_final_norm_dual_quant_batch_kernel,
                           dim3(ndraft, bs), dim3(256), 0, hip_stream,
                           h, ctx->final_norm, head_q8,
                           use_selector ? xq : nullptr,
                           use_selector ? xd : nullptr,
                           use_selector ? xsum : nullptr,
                           static_cast<int>(ndraft), n_embd, ctx->rms_eps);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    } else {
        for (uint32_t bi = 0u; bi < bs; ++bi) {
            const size_t r_off = static_cast<size_t>(bi) * kDf2Block;
            hipLaunchKernelGGL(df2_rms_norm_out_kernel,
                               dim3(static_cast<unsigned>((ndraft + 3u) / 4u)), dim3(256), 0, hip_stream,
                               h + (r_off + 1u) * n_embd, ctx->final_norm,
                               fn_all + static_cast<size_t>(bi * ndraft) * n_embd,
                               static_cast<int>(ndraft), n_embd, ctx->rms_eps);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        }
    }

    /* 4. Target Planar Q6_K LM Head + Top-16 + Selector Projection. */
    for (uint32_t r0 = 0u; r0 < total_draft_rows; r0 += static_cast<uint32_t>(kHeadChunk)) {
        const uint32_t rc = min(static_cast<uint32_t>(kHeadChunk), total_draft_rows - r0);
        const float* fn_chunk = fn_all + static_cast<size_t>(r0) * n_embd;

        if (!fused_final_dual_quant) {
            st = launch_quantize_q8_1(fn_chunk, head_q8, static_cast<int64_t>(rc) * n_embd, hip_stream);
            if (st != VEGA_OK) return st;
        }

        st = launch_mmvq_planar_q6k(ctx->target_head_q6k, head_q8, logits, static_cast<int>(rc),
                                    use_indexed ? ctx->indexed_vocab_ids : nullptr, vocab_width, hip_stream);
        if (st != VEGA_OK) return st;

        if ((vocab_width + kDf2TopBlocks - 1) / kDf2TopBlocks <= 2048) {
            hipLaunchKernelGGL(df2_topk_part_reg_wave64_kernel,
                               dim3(rc, kDf2TopBlocks), dim3(256), 0, hip_stream,
                               logits, vocab_width, top_cval, top_cidx);
        } else {
            hipLaunchKernelGGL(df2_topk_part_wave64_kernel,
                               dim3(rc, kDf2TopBlocks), dim3(256), 0, hip_stream,
                               logits, vocab_width, top_cval, top_cidx);
        }
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(df2_topk_merge_wave64_kernel,
                           dim3(rc), dim3(256), 0, hip_stream,
                           top_cval, top_cidx, use_indexed ? ctx->indexed_vocab_ids : nullptr,
                           top_val_all + static_cast<size_t>(r0) * kDf2TopK,
                           top_tok_all + static_cast<size_t>(r0) * kDf2TopK);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        if (use_selector) {
            if (!fused_final_dual_quant) {
                st = launch_df2_quant_rows_xsum(fn_chunk, n_embd, static_cast<int>(rc), xq, xd, xsum, hip_stream);
                if (st != VEGA_OK) return st;
            }
            st = launch_df2_gemm_q4_xsum(ctx->selector_proj.wq, ctx->selector_proj.wd, xq, xd, xsum,
                                         hsel_all + static_cast<size_t>(r0) * rank,
                                         n_embd, rank, static_cast<int>(rc), hip_stream);
            if (st != VEGA_OK) return st;
        }
    }

    /* 5. Single batched Q4_0 candidate selector launch across all `bs` slots. */
    if (use_selector) {
        hipLaunchKernelGGL(df2_select_q4_wave64_batch_dev_kernel, dim3(bs), dim3(256), 0, hip_stream,
                           hsel_all, top_val_all, top_tok_all,
                           ctx->pred_codebook_q4, ctx->succ_codebook_q4,
                           rank, static_cast<int>(ndraft), d_bargs, out_draft_tokens,
                           out_draft_q_toks, out_draft_q_probs);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    } else {
        hipLaunchKernelGGL(df2_pick_top0_batch_kernel, dim3(bs), dim3(64), 0, hip_stream,
                           top_tok_all, static_cast<int>(ndraft), out_draft_tokens,
                           out_draft_q_toks, out_draft_q_probs);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    }
    return VEGA_OK;
}
