/*
 * VegaRT Pure gfx906 Wave64 Prefill / Mixed-Batch MoE Kernels (`i8w2` / `i8rw`).
 *
 * Implements:
 *   - GPU-resident tile offset prefix scan (`i8_tiles_kernel`, zero host sync).
 *   - Adaptive 4-bucket `BM ∈ {8, 16, 32, 64}` wave64 int8-dot (`v_dot4_i32_i8`) tiled MoE
 *     kernel (`i8w2_wave64_kernel<QUANT, GU, BM>`) sharing weights across up to `BM` tokens per
 *     routed expert group with FP32 activation scales (matching `launch_quantize_q8_1_f32scale`).
 *   - Supports all Qwen3.8-Flash-Next quant formats: `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`,
 *     `IQ4_XS`, `IQ4_NL`, `Q2_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`.
 *
 * Zero fast-math, zero scratch spills, zero CPU expert misses.
 */
#include "vegart_kernels_internal.cuh"
#include "iq_tables.cuh"
#include "wave64.cuh"

#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

namespace vegart::kernels {

namespace {

constexpr int kI8Nt = 256;

/* launch_moe_prefill_i8w2_impl schedule ids (see the table there). */
constexpr int kMoePfImplAuto = 10;
constexpr int kMoePfImplMax = 11;
/* v3 auto runs v3 i8rw_lds bm 16 from avg 9 up to below this many routed entries per expert group
 * (M4's own bm 16 range, avg <= 24) and the M4 policy on the clustered schedule from it on
 * (VEGART_MOE_PF_V3_MAX_AVG overrides, >= 9): top-10 of 512 experts reaches avg 25 at ~1280 tokens,
 * past the 1024-token production pipe chunks. */
constexpr int kMoePfV3MaxAvg = 25;

__device__ __forceinline__ float subwarp16_sum_pf(float v) noexcept {
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x201F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x101F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x081F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

__device__ __forceinline__ float subwarp4_sum_pf(float v) noexcept {
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x081F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

__device__ __forceinline__ float subwarp2_sum_pf(float v) noexcept {
    return vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
}

__device__ __forceinline__ float load_f32_scale_from_q8_1(const block_q8_1& blk) noexcept {
    float d = 0.0f;
    __builtin_memcpy(&d, &blk.ds, sizeof(float));
    return d;
}

__device__ __forceinline__ void store_f32_scale_to_q8_1(block_q8_1& blk, float d) noexcept {
    __builtin_memcpy(&blk.ds, &d, sizeof(float));
}

/* Compute exact sum of the 32 int8 codes of an activation block (needed for Q4_K / Q5_K min terms). */
__device__ __forceinline__ int sum_i8x32(const int* xq) noexcept {
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s = vega_sdot4(xq[k], 0x01010101, s);
    }
    return s;
}

__device__ __forceinline__ void decode_k_scale_min_pf(int is, const uint8_t* scales, int& sc, int& m) noexcept {
    if (is < 4) {
        sc = static_cast<int>(scales[is] & 63u);
        m = static_cast<int>(scales[is + 4] & 63u);
    } else {
        sc = static_cast<int>((scales[is + 4] & 0x0Fu) | ((scales[is - 4] >> 6) << 4));
        m = static_cast<int>((scales[is + 4] >> 4) | ((scales[is] >> 6) << 4));
    }
}

constexpr size_t i8w2_grid_lds_bytes(int quant) noexcept {
    switch (quant) {
        case VEGA_QUANT_IQ2_S:   return 1024u * sizeof(uint64_t);        /* 8192 B */
        case VEGA_QUANT_IQ3_S:   return 512u * sizeof(uint32_t);         /* 2048 B */
        case VEGA_QUANT_IQ3_XXS: return 256u * sizeof(uint32_t) + 128u;  /* 1152 B */
        case VEGA_QUANT_IQ2_XXS: return 256u * sizeof(uint64_t) + 128u;  /* 2176 B */
        default:                 return 0u;
    }
}

/*
 * Unpack ONE 32-element sub-block `sub32` of row `row_ptr` using LDS-staged IQ codebooks into:
 *   q[8]  : 32 signed/unsigned int8 bytes (8 int32 words)
 *   m0,m1 : integer scales for elements 0..15 and 16..31
 *   base  : FP32 base scale
 *   minv  : FP32 additive per-element offset (`-dmin * m` for Q4_K/Q5_K, else 0)
 */
template <int QUANT>
__device__ __forceinline__ void unpack_sub32_i8(const uint8_t* row_ptr, int sub32,
                                                const void* lds_grid, const uint8_t* lds_signs,
                                                int (&q)[8], int& m0, int& m1,
                                                float& base, float& minv) noexcept {
    minv = 0.0f;
    if constexpr (QUANT == VEGA_QUANT_IQ3_S) {
        const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(lds_grid);
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq3_s* blk = reinterpret_cast<const block_iq3_s*>(row_ptr) + sb;
        const uint32_t q_lo = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * is, 0));
        const uint32_t q_hi = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * is, 1));
        const uint32_t qh = static_cast<uint32_t>(blk->qh[is]);
        const uint32_t sg = static_cast<uint32_t>(load_int_b2(blk->signs + 4 * is, 0));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q_lo >> (16 * l)) : (q_hi >> (16 * (l - 2)));
            const uint32_t i0 = (qw & 0xFFu) | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = ((qw >> 8) & 0xFFu) | (((qh >> (2 * l + 1)) & 1u) << 8);
            const uint32_t sb8 = (sg >> (8 * l)) & 0xFFu;
            q[2 * l]     = apply_nib_sign(static_cast<int>(grid32[i0]), sb8 & 0xFu);
            q[2 * l + 1] = apply_nib_sign(static_cast<int>(grid32[i1]), sb8 >> 4);
        }
        m0 = m1 = 1 + 2 * static_cast<int>((blk->scales[is >> 1] >> (4 * (is & 1))) & 0x0Fu);
        base = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) {
        const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(lds_grid);
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq3_xxs* blk = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + sb;
        const uint32_t q_lo = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * is, 0));
        const uint32_t q_hi = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * is, 1));
        const uint32_t aux = static_cast<uint32_t>(load_int_b2(blk->qs + 64, is));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q_lo >> (16 * l)) : (q_hi >> (16 * (l - 2)));
            const uint32_t sb8 = static_cast<uint32_t>(lds_signs[(aux >> (7 * l)) & 127u]);
            q[2 * l]     = apply_nib_sign(static_cast<int>(grid32[qw & 0xFFu]), sb8 & 0xFu);
            q[2 * l + 1] = apply_nib_sign(static_cast<int>(grid32[(qw >> 8) & 0xFFu]), sb8 >> 4);
        }
        m0 = m1 = 1 + 2 * static_cast<int>(aux >> 28);
        base = 0.25f * __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ2_S) {
        const uint64_t* grid64 = reinterpret_cast<const uint64_t*>(lds_grid);
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq2_s* blk = reinterpret_cast<const block_iq2_s*>(row_ptr) + sb;
        const uint32_t q4 = static_cast<uint32_t>(load_int_b2(blk->qs + 4 * is, 0));
        const uint32_t s4 = static_cast<uint32_t>(load_int_b2(blk->qs + 32 + 4 * is, 0));
        const uint32_t qh = static_cast<uint32_t>(blk->qh[is]);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((q4 >> (8 * l)) & 0xFFu) | (((qh >> (2 * l)) & 3u) << 8);
            const uint64_t g64 = grid64[idx];
            const uint32_t sb8 = (s4 >> (8 * l)) & 0xFFu;
            q[2 * l]     = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
            q[2 * l + 1] = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        }
        const uint32_t sc = static_cast<uint32_t>(blk->scales[is]);
        m0 = 2 * static_cast<int>(sc & 15u) + 1;
        m1 = 2 * static_cast<int>(sc >> 4) + 1;
        base = 0.125f * __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ2_XXS) {
        const uint64_t* grid64 = reinterpret_cast<const uint64_t*>(lds_grid);
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq2_xxs* blk = reinterpret_cast<const block_iq2_xxs*>(row_ptr) + sb;
        const uint32_t w0 = static_cast<uint32_t>(load_int_b2(blk->qs, 2 * is));
        const uint32_t w1 = static_cast<uint32_t>(load_int_b2(blk->qs, 2 * is + 1));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = grid64[(w0 >> (8 * l)) & 255u];
            const uint32_t sb8 = static_cast<uint32_t>(lds_signs[(w1 >> (7 * l)) & 127u]);
            q[2 * l]     = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
            q[2 * l + 1] = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        }
        m0 = m1 = static_cast<int>((w1 >> 27) | 1u);
        base = 0.125f * __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_XS) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr) + sb;
        const int2* qs2 = reinterpret_cast<const int2*>(blk->qs + 16 * is);
        const int2 q0 = qs2[0], q1 = qs2[1];
        const int2 v0 = iq4_table_lookup_gfx906(q0.x, kvalues_iq4nl);
        const int2 v1 = iq4_table_lookup_gfx906(q0.y, kvalues_iq4nl);
        const int2 v2 = iq4_table_lookup_gfx906(q1.x, kvalues_iq4nl);
        const int2 v3 = iq4_table_lookup_gfx906(q1.y, kvalues_iq4nl);
        q[0] = v0.x; q[4] = v0.y;
        q[1] = v1.x; q[5] = v1.y;
        q[2] = v2.x; q[6] = v2.y;
        q[3] = v3.x; q[7] = v3.y;
        const int ls = static_cast<int>(((blk->scales_l[is >> 1] >> (4 * (is & 1))) & 0x0Fu)
                                      | (((blk->scales_h >> (2 * is)) & 3u) << 4));
        m0 = m1 = ls - 32;
        base = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_NL) {
        const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr) + sub32;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = iq4_table_lookup_gfx906(load_int_b2(blk->qs, k), kvalues_iq4nl);
            q[k] = v.x;
            q[4 + k] = v.y;
        }
        m0 = m1 = 1;
        base = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_Q2_0) {
        const int b64 = sub32 >> 1;
        const int half = sub32 & 1;
        const block_q2_0* blk = reinterpret_cast<const block_q2_0*>(row_ptr) + b64;
        const uint32_t w0 = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * half, 0));
        const uint32_t w1 = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * half, 1));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (((h < 2) ? w0 : w1) >> (16 * (h & 1))) & 0xFFFFu;
            const uint32_t qe = vega_byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777u);
            const uint32_t qo = vega_byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777u);
            q[2 * h]     = static_cast<int>(vega_byte_perm(qe, qo, 0x5140u));
            q[2 * h + 1] = static_cast<int>(vega_byte_perm(qe, qo, 0x7362u));
        }
        m0 = m1 = 1;
        base = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_K || QUANT == VEGA_QUANT_Q5_K) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const int hi_nib = is & 1;
        if constexpr (QUANT == VEGA_QUANT_Q4_K) {
            const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + sb;
            const uint8_t* qs = blk->qs + 32 * (is >> 1);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int w = load_int_b2(qs, k);
                q[k] = (hi_nib ? (w >> 4) : w) & 0x0F0F0F0F;
            }
            int sc = 0, m = 0;
            decode_k_scale_min_pf(is, blk->scales, sc, m);
            const float2 dm = __half22float2(blk->dm);
            m0 = m1 = sc;
            base = dm.x;
            minv = -dm.y * static_cast<float>(m);
        } else {
            const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr) + sb;
            const uint8_t* qs = blk->qs + 32 * (is >> 1);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int w = load_int_b2(qs, k);
                const int lo = (hi_nib ? (w >> 4) : w) & 0x0F0F0F0F;
                const int hi = ((load_int_b2(blk->qh, k) >> is) & 0x01010101) << 4;
                q[k] = lo | hi;
            }
            int sc = 0, m = 0;
            decode_k_scale_min_pf(is, blk->scales, sc, m);
            const float2 dm = __half22float2(blk->dm);
            m0 = m1 = sc;
            base = dm.x;
            minv = -dm.y * static_cast<float>(m);
        }
    } else if constexpr (QUANT == VEGA_QUANT_Q6_K) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const int half_idx = is >> 2;
        const int k4 = is & 3;
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row_ptr) + sb;
        const uint8_t* ql = blk->ql + 64 * half_idx + 32 * (k4 & 1);
        const uint8_t* qh = blk->qh + 32 * half_idx;
        const int ql_shift = 4 * (k4 >> 1);
        const int qh_shift = 2 * k4;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lo = (load_int_b2(ql, k) >> ql_shift) & 0x0F0F0F0F;
            const int hi = ((load_int_b2(qh, k) >> qh_shift) & 0x03030303) << 4;
            q[k] = vega_sub32_bytes(lo | hi);
        }
        m0 = static_cast<int>(blk->scales[8 * half_idx + 2 * k4]);
        m1 = static_cast<int>(blk->scales[8 * half_idx + 2 * k4 + 1]);
        base = __half2float(blk->d);
    } else { /* Q8_0 */
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + sub32;
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = load_int_b2(blk->qs, k);
        m0 = m1 = 1;
        base = __half2float(blk->d);
    }
}

/* GPU exclusive prefix scan of tiles per routed expert group (zero host sync!). */
__global__ void __launch_bounds__(256)
i8_tiles_kernel(const int32_t* __restrict__ grp_start,
                const int32_t* __restrict__ n_groups,
                int bm,
                int32_t* __restrict__ tile_off) {
    __shared__ int s[256];
    const int ng = *n_groups;
    const int tid = static_cast<int>(threadIdx.x);
    const int per = (ng + 255) / 256;
    const int g0 = min(ng, tid * per);
    const int g1 = min(ng, g0 + per);
    int sum = 0;
    for (int g = g0; g < g1; ++g) {
        sum += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
    }
    s[tid] = sum;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int v = (tid >= o) ? s[tid - o] : 0;
        __syncthreads();
        s[tid] += v;
        __syncthreads();
    }
    int run = s[tid] - sum;
    for (int g = g0; g < g1; ++g) {
        tile_off[g] = run;
        run += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
    }
    if (tid == 255) tile_off[ng] = s[255];
}

/*
 * Wave64 Bank-Conflict-Free High-Occupancy `i8w2` MoE Prefill Kernel (`BM ∈ {8, 16, 32, 64}`):
 *   - 256 threads = 32 output-pair lanes × 8 token lanes (`row_l = tid & 31`, `col_l = tid >> 5`).
 *   - Unified `W_ROWS = 64, KS = 4` for BOTH `GU=true` (32 gate + 32 up rows) AND `GU=false`
 *     (64 down output rows = 2x fewer CTAs & 2x activation reuse!):
 *     - ALL 256 threads unpack `4 × 64 = 256` weight sub-blocks in parallel (zero idle half!).
 *     - ALL 256 threads stage `4 × nv` activation blocks in parallel.
 *     - Fused dual-row inner loop loads each `aq4` activation ONCE for BOTH rows (2x less LDS!).
 *   - Inner stride `[9]` on `wq` eliminates ALL 8-way LDS bank conflicts!
 *   - `__shared__ union` overlaps post-loop `out_tile[BM][33]` with loop staging (0 B spill!).
 */
template <int QUANT, bool GU, int BM>
__global__ void __launch_bounds__(kI8Nt)
i8w2_wave64_kernel(const uint64_t* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups,
                   const int32_t* __restrict__ tile_off,
                   const int32_t* __restrict__ ent_idx,
                   const block_q8_1* __restrict__ A,
                   block_q8_1* __restrict__ hq_scratch,
                   float* __restrict__ out,
                   int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off) {
    constexpr bool HAS_MIN = (QUANT == VEGA_QUANT_Q4_K || QUANT == VEGA_QUANT_Q5_K);
    constexpr bool SPLIT_SCALE = (QUANT == VEGA_QUANT_IQ2_S || QUANT == VEGA_QUANT_Q6_K);
    constexpr bool UNIT_SCALE = (QUANT == VEGA_QUANT_IQ4_NL || QUANT == VEGA_QUANT_Q2_0 || QUANT == VEGA_QUANT_Q8_0);
    constexpr int W_ROWS = 64;
    constexpr int KS = 4;          /* KS * W_ROWS == 256 -> ALL 256 threads unpack weights in parallel! */
    constexpr int REPS = BM / 8;   /* 1, 2, 4, or 8 tokens per thread */

    extern __shared__ uint8_t smem[];
    /* Coalesced weight unpack (`u_ks = tid & 3`, `u_wr = tid >> 2`) reads 4 contiguous sub-blocks
     * per row (4x fewer HBM2 cachelines!). Padding each `ks` slice by 8 ints (`stride % 32 == 8`)
     * guarantees 32/32 distinct LDS banks on BOTH coalesced write AND row-parallel read! */
    struct WqSlice {
        int q[W_ROWS][9];
        int pad[8]; /* 64*9 + 8 = 584 ints -> 584 % 32 == 8 */
    };
    union SharedStage {
        struct {
            WqSlice wq[KS];
            int wm0[KS][W_ROWS + 8];
            int wm1[KS][W_ROWS + 8];
            float wbase[KS][W_ROWS + 8];
            float wmin[KS][HAS_MIN ? (W_ROWS + 8) : 1];
            alignas(16) int aq[KS][BM][8];
            float ad[KS][BM];
            float asum[KS][HAS_MIN ? BM : 1];
        } loop;
        float out_tile[GU ? BM : 1][GU ? 33 : 1];
    };
    __shared__ SharedStage sh;
    __shared__ int s_ent[BM];

    const int ng = *n_groups;
    const int ti = static_cast<int>(blockIdx.x);
    if (ng <= 0 || ti >= tile_off[ng]) return;

    /* Binary search group `g` owning tile `ti`. */
    int lo = 0;
    int hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid;
        else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * BM;
    const int e_hi = min(grp_start[g + 1], e_lo + BM);
    const int nv = e_hi - e_lo;

    const int tid = static_cast<int>(threadIdx.x);
    const int row_l = tid & 31;  /* 0..31 */
    const int col_l = tid >> 5;  /* 0..7 */
    const int K = GU ? n_embd : n_ff;
    const int N_OUT = GU ? n_ff : n_embd;
    const int n_sub = K >> 5;
    const int row_base = static_cast<int>(blockIdx.y) * (GU ? 32 : 64);

    const void* lds_grid = nullptr;
    const uint8_t* lds_signs = nullptr;
    if constexpr (QUANT == VEGA_QUANT_IQ2_S) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        for (int i = tid; i < 1024; i += 256) sg[i] = iq2s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_S) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        for (int i = tid; i < 512; i += 256) sg[i] = iq3s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint32_t);
        sg[tid] = iq3xxs_grid[tid];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
    } else if constexpr (QUANT == VEGA_QUANT_IQ2_XXS) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint64_t);
        sg[tid] = iq2xxs_grid[tid];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
    }

    if (tid < nv) {
        s_ent[tid] = GU ? ent_idx[e_lo + tid] : (e_lo + tid);
    }
    __syncthreads();

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* w0_base = GU ? blob : (blob + up_or_down_off);
    const uint8_t* w1_base = GU ? (blob + up_or_down_off) : (blob + up_or_down_off);

    float acc_0[REPS];
    float acc_1[REPS];
#pragma unroll
    for (int r = 0; r < REPS; ++r) {
        acc_0[r] = 0.0f;
        acc_1[r] = 0.0f;
    }

    const int u_ks = tid & 3;  /* 0..3: 4 adjacent lanes read 4 contiguous sub32 blocks of SAME row! */
    const int u_wr = tid >> 2; /* 0..63 */
    const bool u_hi = (u_wr >= 32);
    const int u_r_out = GU ? (row_base + (u_wr & 31)) : (row_base + u_wr);
    const uint8_t* u_rptr = (u_r_out < N_OUT)
        ? ((u_hi ? w1_base : w0_base) + static_cast<size_t>(u_r_out) * row_bytes)
        : nullptr;

    const bool valid_row0 = (row_base + row_l) < N_OUT;
    const bool valid_row1 = GU ? valid_row0 : ((row_base + 32 + row_l) < N_OUT);

    for (int sub0 = 0; sub0 < n_sub; sub0 += KS) {
        /* 1. ALL 256 threads cooperatively decode KS * 64 = 256 weight sub-blocks (4-way coalesced!). */
        {
            const int sub32 = sub0 + u_ks;
            if (sub32 < n_sub && u_rptr != nullptr) {
                int qtmp[8];
                int m0 = 1, m1 = 1;
                float bsc = 0.0f, mv = 0.0f;
                unpack_sub32_i8<QUANT>(u_rptr, sub32, lds_grid, lds_signs, qtmp, m0, m1, bsc, mv);
#pragma unroll
                for (int k = 0; k < 8; ++k) sh.loop.wq[u_ks].q[u_wr][k] = qtmp[k];
                sh.loop.wm0[u_ks][u_wr] = m0;
                sh.loop.wm1[u_ks][u_wr] = m1;
                sh.loop.wbase[u_ks][u_wr] = bsc;
                if constexpr (HAS_MIN) sh.loop.wmin[u_ks][u_wr] = mv;
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) sh.loop.wq[u_ks].q[u_wr][k] = 0;
                sh.loop.wm0[u_ks][u_wr] = 0;
                sh.loop.wm1[u_ks][u_wr] = 0;
                sh.loop.wbase[u_ks][u_wr] = 0.0f;
                if constexpr (HAS_MIN) sh.loop.wmin[u_ks][u_wr] = 0.0f;
            }
        }

        /* 2. ALL 256 threads cooperatively stage KS * nv activation blocks in parallel! */
        {
            const int total_a = KS * nv;
            for (int idx = tid; idx < total_a; idx += 256) {
                const int ks = idx / nv;
                const int j = idx - ks * nv;
                const int sub32 = sub0 + ks;
                if (sub32 < n_sub) {
                    const block_q8_1& ab = A[static_cast<size_t>(s_ent[j]) * n_sub + sub32];
                    const int* aq = reinterpret_cast<const int*>(ab.qs);
                    int4* dst4 = reinterpret_cast<int4*>(sh.loop.aq[ks][j]);
                    dst4[0] = make_int4(aq[0], aq[1], aq[2], aq[3]);
                    dst4[1] = make_int4(aq[4], aq[5], aq[6], aq[7]);
                    const float ad = load_f32_scale_from_q8_1(ab);
                    sh.loop.ad[ks][j] = ad;
                    if constexpr (HAS_MIN) {
                        sh.loop.asum[ks][j] = ad * static_cast<float>(sum_i8x32(aq));
                    }
                }
            }
        }
        __syncthreads();

        /* 3. Fused dual-row bank-conflict-free `v_dot4_i32_i8`: reads `aq4` & `ad` ONCE for BOTH rows! */
        if (valid_row0) {
            const int r1 = row_l + 32;
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                if (sub0 + ks < n_sub) {
                    const int wg0 = sh.loop.wq[ks].q[row_l][0], wg1 = sh.loop.wq[ks].q[row_l][1];
                    const int wg2 = sh.loop.wq[ks].q[row_l][2], wg3 = sh.loop.wq[ks].q[row_l][3];
                    const int wg4 = sh.loop.wq[ks].q[row_l][4], wg5 = sh.loop.wq[ks].q[row_l][5];
                    const int wg6 = sh.loop.wq[ks].q[row_l][6], wg7 = sh.loop.wq[ks].q[row_l][7];
                    const int gm0 = sh.loop.wm0[ks][row_l], gm1 = sh.loop.wm1[ks][row_l];
                    const float gbase = sh.loop.wbase[ks][row_l];
                    const float gmin = HAS_MIN ? sh.loop.wmin[ks][row_l] : 0.0f;

                    const int wu0 = sh.loop.wq[ks].q[r1][0], wu1 = sh.loop.wq[ks].q[r1][1];
                    const int wu2 = sh.loop.wq[ks].q[r1][2], wu3 = sh.loop.wq[ks].q[r1][3];
                    const int wu4 = sh.loop.wq[ks].q[r1][4], wu5 = sh.loop.wq[ks].q[r1][5];
                    const int wu6 = sh.loop.wq[ks].q[r1][6], wu7 = sh.loop.wq[ks].q[r1][7];
                    const int um0 = sh.loop.wm0[ks][r1], um1 = sh.loop.wm1[ks][r1];
                    const float ubase = sh.loop.wbase[ks][r1];
                    const float umin = HAS_MIN ? sh.loop.wmin[ks][r1] : 0.0f;

#pragma unroll
                    for (int r = 0; r < REPS; ++r) {
                        const int j = r * 8 + col_l;
                        if (j < nv) {
                            const int4* aq4 = reinterpret_cast<const int4*>(sh.loop.aq[ks][j]);
                            const int4 a0 = aq4[0];
                            const int4 a1 = aq4[1];
                            const float ad = sh.loop.ad[ks][j];
                            int scaled0 = 0;
                            int scaled1 = 0;
                            if constexpr (SPLIT_SCALE) {
                                int g0 = 0, u0 = 0;
                                g0 = vega_sdot4(wg0, a0.x, g0); u0 = vega_sdot4(wu0, a0.x, u0);
                                g0 = vega_sdot4(wg1, a0.y, g0); u0 = vega_sdot4(wu1, a0.y, u0);
                                g0 = vega_sdot4(wg2, a0.z, g0); u0 = vega_sdot4(wu2, a0.z, u0);
                                g0 = vega_sdot4(wg3, a0.w, g0); u0 = vega_sdot4(wu3, a0.w, u0);
                                int g1 = 0, u1 = 0;
                                g1 = vega_sdot4(wg4, a1.x, g1); u1 = vega_sdot4(wu4, a1.x, u1);
                                g1 = vega_sdot4(wg5, a1.y, g1); u1 = vega_sdot4(wu5, a1.y, u1);
                                g1 = vega_sdot4(wg6, a1.z, g1); u1 = vega_sdot4(wu6, a1.z, u1);
                                g1 = vega_sdot4(wg7, a1.w, g1); u1 = vega_sdot4(wu7, a1.w, u1);
                                scaled0 = __mul24(g0, gm0) + __mul24(g1, gm1);
                                scaled1 = __mul24(u0, um0) + __mul24(u1, um1);
                            } else {
                                int sg = 0, su = 0;
                                sg = vega_sdot4(wg0, a0.x, sg); su = vega_sdot4(wu0, a0.x, su);
                                sg = vega_sdot4(wg1, a0.y, sg); su = vega_sdot4(wu1, a0.y, su);
                                sg = vega_sdot4(wg2, a0.z, sg); su = vega_sdot4(wu2, a0.z, su);
                                sg = vega_sdot4(wg3, a0.w, sg); su = vega_sdot4(wu3, a0.w, su);
                                sg = vega_sdot4(wg4, a1.x, sg); su = vega_sdot4(wu4, a1.x, su);
                                sg = vega_sdot4(wg5, a1.y, sg); su = vega_sdot4(wu5, a1.y, su);
                                sg = vega_sdot4(wg6, a1.z, sg); su = vega_sdot4(wu6, a1.z, su);
                                sg = vega_sdot4(wg7, a1.w, sg); su = vega_sdot4(wu7, a1.w, su);
                                scaled0 = UNIT_SCALE ? sg : __mul24(sg, gm0);
                                scaled1 = UNIT_SCALE ? su : __mul24(su, um0);
                            }
                            float t0 = static_cast<float>(scaled0) * (gbase * ad);
                            float t1 = static_cast<float>(scaled1) * (ubase * ad);
                            if constexpr (HAS_MIN) {
                                const float asum = sh.loop.asum[ks][j];
                                t0 = vega_fadd_rn(t0, gmin * asum);
                                t1 = vega_fadd_rn(t1, umin * asum);
                            }
                            acc_0[r] = vega_fadd_rn(acc_0[r], t0);
                            acc_1[r] = vega_fadd_rn(acc_1[r], t1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (GU) {
        /* Apply FP64-exact SiLU(gate) * up into union out_tile, then cooperatively quantize. */
#pragma unroll
        for (int r = 0; r < REPS; ++r) {
            const int j = r * 8 + col_l;
            if (j < nv) {
                const double gd = static_cast<double>(acc_0[r]);
                const float sv = static_cast<float>(gd / (1.0 + exp(-gd)));
                sh.out_tile[j][row_l] = valid_row0 ? vega_fmul_rn(sv, acc_1[r]) : 0.0f;
            }
        }
        __syncthreads();

        /* 8 sub-waves of 32 threads quantize up to BM entries into hq_scratch with FP32 scale. */
        const int sw32 = tid >> 5;
        const int lane32 = tid & 31;
        const int ff_blks = n_ff >> 5;
        for (int j = sw32; j < nv; j += 8) {
            const float v = sh.out_tile[j][lane32];
            const float amax = subwave32_max(fabsf(v));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const int8_t q = q8_1_quant(v, d, amax);
            block_q8_1* dst = hq_scratch + static_cast<size_t>(e_lo + j) * ff_blks + blockIdx.y;
            dst->qs[lane32] = q;
            if (lane32 == 0) {
                store_f32_scale_to_q8_1(*dst, d);
            }
        }
    } else {
        if (valid_row0) {
#pragma unroll
            for (int r = 0; r < REPS; ++r) {
                const int j = r * 8 + col_l;
                if (j < nv) {
                    const int dst_idx = ent_idx[e_lo + j];
                    float* dst_row = out + static_cast<size_t>(dst_idx) * n_embd + row_base + row_l;
                    *dst_row = acc_0[r];
                    if (valid_row1) {
                        dst_row[32] = acc_1[r];
                    }
                }
            }
        }
    }
}

template <int QUANT, bool GU>
VegaStatus dispatch_i8w2_bm(int bm, int max_tiles,
                            const uint64_t* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* tile_off,
                            const int32_t* ent_idx, const block_q8_1* A,
                            block_q8_1* hq_scratch, float* out,
                            int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off,
                            hipStream_t stream) noexcept {
    const int n_out = GU ? n_ff : n_embd;
    const int y_tile = GU ? 32 : 64;
    const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>((n_out + y_tile - 1) / y_tile));
    const dim3 block(kI8Nt);
    const size_t sm = i8w2_grid_lds_bytes(QUANT);
    if (bm == 8) {
        hipLaunchKernelGGL((i8w2_wave64_kernel<QUANT, GU, 8>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off);
    } else if (bm == 16) {
        hipLaunchKernelGGL((i8w2_wave64_kernel<QUANT, GU, 16>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off);
    } else if (bm == 32) {
        hipLaunchKernelGGL((i8w2_wave64_kernel<QUANT, GU, 32>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off);
    } else {
        hipLaunchKernelGGL((i8w2_wave64_kernel<QUANT, GU, 64>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off);
    }
    return status_from_hip(hipGetLastError());
}

template <bool GU>
VegaStatus dispatch_i8w2_quant(uint32_t qtype, int bm, int max_tiles,
                               const uint64_t* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* tile_off,
                               const int32_t* ent_idx, const block_q8_1* A,
                               block_q8_1* hq_scratch, float* out,
                               int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off,
                               hipStream_t stream) noexcept {
    switch (qtype) {
        case VEGA_QUANT_IQ3_S:   return dispatch_i8w2_bm<VEGA_QUANT_IQ3_S, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ3_XXS: return dispatch_i8w2_bm<VEGA_QUANT_IQ3_XXS, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ2_S:   return dispatch_i8w2_bm<VEGA_QUANT_IQ2_S, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ2_XXS: return dispatch_i8w2_bm<VEGA_QUANT_IQ2_XXS, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ4_XS:  return dispatch_i8w2_bm<VEGA_QUANT_IQ4_XS, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ4_NL:  return dispatch_i8w2_bm<VEGA_QUANT_IQ4_NL, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_Q2_0:    return dispatch_i8w2_bm<VEGA_QUANT_Q2_0, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_Q4_K:    return dispatch_i8w2_bm<VEGA_QUANT_Q4_K, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_Q5_K:    return dispatch_i8w2_bm<VEGA_QUANT_Q5_K, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_Q6_K:    return dispatch_i8w2_bm<VEGA_QUANT_Q6_K, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_Q8_0:    return dispatch_i8w2_bm<VEGA_QUANT_Q8_0, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        default:                 return VEGA_ERR_UNSUPPORTED;
    }
}

/* ============================================================================
 * Pipelined i8w2p MoE prefill (Phase 2a).
 *
 * Same CTA tile, thread mapping, LDS layout and per-output accumulation order as
 * i8w2_wave64_kernel, so results are bitwise identical. Only the schedule differs:
 * the raw weight bytes and activation blocks of K-step i+1 are loaded into registers
 * before the v_dot4 compute of step i, so HBM latency overlaps compute instead of
 * stalling every K-step. Only the quant formats the shipped packs use are specialised;
 * every other format keeps the legacy kernel.
 * ============================================================================ */

struct PfRawW {
    uint32_t w0, w1, w2, w3, w4;
};

template <int QUANT>
constexpr bool pf_supported() noexcept {
    return QUANT == VEGA_QUANT_IQ2_S || QUANT == VEGA_QUANT_IQ3_XXS || QUANT == VEGA_QUANT_IQ3_S ||
           QUANT == VEGA_QUANT_IQ4_XS || QUANT == VEGA_QUANT_IQ4_NL || QUANT == VEGA_QUANT_Q2_0;
}

__device__ __forceinline__ uint32_t half_bits(const __half& h) noexcept {
    uint16_t b = 0;
    __builtin_memcpy(&b, &h, sizeof(b));
    return static_cast<uint32_t>(b);
}

__device__ __forceinline__ float half_bits_to_float(uint32_t bits) noexcept {
    const uint16_t b = static_cast<uint16_t>(bits & 0xFFFFu);
    __half h;
    __builtin_memcpy(&h, &b, sizeof(b));
    return __half2float(h);
}

/* Global loads only: everything unpack_sub32_i8 reads from the weight row for sub32. */
template <int QUANT>
__device__ __forceinline__ PfRawW pf_load_raw(const uint8_t* row_ptr, int sub32) noexcept {
    PfRawW r{0u, 0u, 0u, 0u, 0u};
    if constexpr (QUANT == VEGA_QUANT_IQ2_S) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq2_s* blk = reinterpret_cast<const block_iq2_s*>(row_ptr) + sb;
        r.w0 = static_cast<uint32_t>(load_int_b2(blk->qs + 4 * is, 0));
        r.w1 = static_cast<uint32_t>(load_int_b2(blk->qs + 32 + 4 * is, 0));
        r.w2 = static_cast<uint32_t>(blk->qh[is]) | (static_cast<uint32_t>(blk->scales[is]) << 8);
        r.w3 = half_bits(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq3_xxs* blk = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + sb;
        r.w0 = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * is, 0));
        r.w1 = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * is, 1));
        r.w2 = static_cast<uint32_t>(load_int_b2(blk->qs + 64, is));
        r.w3 = half_bits(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_S) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq3_s* blk = reinterpret_cast<const block_iq3_s*>(row_ptr) + sb;
        r.w0 = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * is, 0));
        r.w1 = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * is, 1));
        r.w2 = static_cast<uint32_t>(load_int_b2(blk->signs + 4 * is, 0));
        const uint32_t nib = (static_cast<uint32_t>(blk->scales[is >> 1]) >> (4 * (is & 1))) & 0x0Fu;
        r.w3 = static_cast<uint32_t>(blk->qh[is]) | (nib << 8) | (half_bits(blk->d) << 16);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_XS) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr) + sb;
        const int2* qs2 = reinterpret_cast<const int2*>(blk->qs + 16 * is);
        const int2 q0 = qs2[0], q1 = qs2[1];
        r.w0 = static_cast<uint32_t>(q0.x);
        r.w1 = static_cast<uint32_t>(q0.y);
        r.w2 = static_cast<uint32_t>(q1.x);
        r.w3 = static_cast<uint32_t>(q1.y);
        const uint32_t ls = ((static_cast<uint32_t>(blk->scales_l[is >> 1]) >> (4 * (is & 1))) & 0x0Fu)
                          | (((static_cast<uint32_t>(blk->scales_h) >> (2 * is)) & 3u) << 4);
        r.w4 = ls | (half_bits(blk->d) << 16);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_NL) {
        const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr) + sub32;
        r.w0 = static_cast<uint32_t>(load_int_b2(blk->qs, 0));
        r.w1 = static_cast<uint32_t>(load_int_b2(blk->qs, 1));
        r.w2 = static_cast<uint32_t>(load_int_b2(blk->qs, 2));
        r.w3 = static_cast<uint32_t>(load_int_b2(blk->qs, 3));
        r.w4 = half_bits(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_Q2_0) {
        const int b64 = sub32 >> 1;
        const int half = sub32 & 1;
        const block_q2_0* blk = reinterpret_cast<const block_q2_0*>(row_ptr) + b64;
        r.w0 = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * half, 0));
        r.w1 = static_cast<uint32_t>(load_int_b2(blk->qs + 8 * half, 1));
        r.w2 = half_bits(blk->d);
    }
    return r;
}

/* ---- v3 codebook layout (i8rw_lds v3 only): same int8 bytes as the M4 decode, fewer LDS bank
 * collisions. ----
 *
 * Lane-replicated IQ3 codebooks: entry e of copy c is LDS dword e * REP + c, and lane L reads copy
 * L & (REP - 1). The 32 lanes of one LDS cycle then form REP groups that each gather from their own
 * 32 / REP banks, so a random codebook gather collides (32/REP)-into-(32/REP) instead of 32-into-32
 * (expected worst bank 3.5 -> 2.0 dwords at REP = 8, 2.5 at REP = 4). Both copies cost 8 KiB, the
 * size of the single IQ2_S table (whose 8 KiB x REP would cost occupancy, so it stays REP = 1). */
template <int QUANT>
constexpr int v3_grid_rep() noexcept {
    return QUANT == VEGA_QUANT_IQ3_XXS ? 8 : (QUANT == VEGA_QUANT_IQ3_S ? 4 : 1);
}

/* Dynamic LDS of the register-weight kernels: the IQ codebook (replicated under v3) + IQ3_XXS signs. */
template <int QUANT, bool V3>
constexpr size_t rw_grid_lds_bytes() noexcept {
    if constexpr (!V3) {
        return i8w2_grid_lds_bytes(QUANT);
    } else {
        constexpr size_t rep = static_cast<size_t>(v3_grid_rep<QUANT>());
        if constexpr (QUANT == VEGA_QUANT_IQ2_S) return 1024u * sizeof(uint64_t);
        else if constexpr (QUANT == VEGA_QUANT_IQ3_S) return 512u * sizeof(uint32_t) * rep;
        else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) return 256u * sizeof(uint32_t) * rep + 128u;
        else return 0u;
    }
}

/* Register/LDS-table decode of a prefetched sub-block: bit-for-bit the math of unpack_sub32_i8.
 * V3 reads the lane-replicated IQ3 codebooks (copy `rep_lane`); the decoded values are identical. */
template <int QUANT, bool V3 = false>
__device__ __forceinline__ void pf_decode_raw(const PfRawW& r, const void* lds_grid, const uint8_t* lds_signs,
                                              int (&q)[8], int& m0, int& m1, float& base,
                                              uint32_t rep_lane = 0u) noexcept {
    constexpr uint32_t REP = V3 ? static_cast<uint32_t>(v3_grid_rep<QUANT>()) : 1u;
    if constexpr (QUANT == VEGA_QUANT_IQ2_S) {
        const uint64_t* grid64 = reinterpret_cast<const uint64_t*>(lds_grid);
        const uint32_t q4 = r.w0;
        const uint32_t s4 = r.w1;
        const uint32_t qh = r.w2 & 0xFFu;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((q4 >> (8 * l)) & 0xFFu) | (((qh >> (2 * l)) & 3u) << 8);
            const uint64_t g64 = grid64[idx];
            const uint32_t sb8 = (s4 >> (8 * l)) & 0xFFu;
            q[2 * l]     = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
            q[2 * l + 1] = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        }
        const uint32_t sc = (r.w2 >> 8) & 0xFFu;
        m0 = 2 * static_cast<int>(sc & 15u) + 1;
        m1 = 2 * static_cast<int>(sc >> 4) + 1;
        base = 0.125f * half_bits_to_float(r.w3);
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) {
        const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(lds_grid);
        const uint32_t q_lo = r.w0;
        const uint32_t q_hi = r.w1;
        const uint32_t aux = r.w2;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q_lo >> (16 * l)) : (q_hi >> (16 * (l - 2)));
            const uint32_t sb8 = static_cast<uint32_t>(lds_signs[(aux >> (7 * l)) & 127u]);
            q[2 * l]     = apply_nib_sign(static_cast<int>(grid32[(qw & 0xFFu) * REP + rep_lane]), sb8 & 0xFu);
            q[2 * l + 1] = apply_nib_sign(static_cast<int>(grid32[((qw >> 8) & 0xFFu) * REP + rep_lane]), sb8 >> 4);
        }
        m0 = m1 = 1 + 2 * static_cast<int>(aux >> 28);
        base = 0.25f * half_bits_to_float(r.w3);
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_S) {
        const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(lds_grid);
        const uint32_t q_lo = r.w0;
        const uint32_t q_hi = r.w1;
        const uint32_t sg = r.w2;
        const uint32_t qh = r.w3 & 0xFFu;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q_lo >> (16 * l)) : (q_hi >> (16 * (l - 2)));
            const uint32_t i0 = (qw & 0xFFu) | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = ((qw >> 8) & 0xFFu) | (((qh >> (2 * l + 1)) & 1u) << 8);
            const uint32_t sb8 = (sg >> (8 * l)) & 0xFFu;
            q[2 * l]     = apply_nib_sign(static_cast<int>(grid32[i0 * REP + rep_lane]), sb8 & 0xFu);
            q[2 * l + 1] = apply_nib_sign(static_cast<int>(grid32[i1 * REP + rep_lane]), sb8 >> 4);
        }
        m0 = m1 = 1 + 2 * static_cast<int>((r.w3 >> 8) & 0x0Fu);
        base = half_bits_to_float(r.w3 >> 16);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_XS) {
        const int2 v0 = iq4_table_lookup_gfx906(static_cast<int>(r.w0), kvalues_iq4nl);
        const int2 v1 = iq4_table_lookup_gfx906(static_cast<int>(r.w1), kvalues_iq4nl);
        const int2 v2 = iq4_table_lookup_gfx906(static_cast<int>(r.w2), kvalues_iq4nl);
        const int2 v3 = iq4_table_lookup_gfx906(static_cast<int>(r.w3), kvalues_iq4nl);
        q[0] = v0.x; q[4] = v0.y;
        q[1] = v1.x; q[5] = v1.y;
        q[2] = v2.x; q[6] = v2.y;
        q[3] = v3.x; q[7] = v3.y;
        m0 = m1 = static_cast<int>(r.w4 & 0xFFFFu) - 32;
        base = half_bits_to_float(r.w4 >> 16);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_NL) {
        const uint32_t w[4] = {r.w0, r.w1, r.w2, r.w3};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = iq4_table_lookup_gfx906(static_cast<int>(w[k]), kvalues_iq4nl);
            q[k] = v.x;
            q[4 + k] = v.y;
        }
        m0 = m1 = 1;
        base = half_bits_to_float(r.w4);
    } else if constexpr (QUANT == VEGA_QUANT_Q2_0) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (((h < 2) ? r.w0 : r.w1) >> (16 * (h & 1))) & 0xFFFFu;
            const uint32_t qe = vega_byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777u);
            const uint32_t qo = vega_byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777u);
            q[2 * h]     = static_cast<int>(vega_byte_perm(qe, qo, 0x5140u));
            q[2 * h + 1] = static_cast<int>(vega_byte_perm(qe, qo, 0x7362u));
        }
        m0 = m1 = 1;
        base = half_bits_to_float(r.w2);
    }
}

template <int QUANT, bool GU, int BM>
__global__ void __launch_bounds__(kI8Nt)
i8w2p_wave64_kernel(const uint64_t* __restrict__ grp_ptr,
                    const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups,
                    const int32_t* __restrict__ tile_off,
                    const int32_t* __restrict__ ent_idx,
                    const block_q8_1* __restrict__ A,
                    block_q8_1* __restrict__ hq_scratch,
                    float* __restrict__ out,
                    int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off) {
    static_assert(pf_supported<QUANT>(), "i8w2p: unsupported quant");
    constexpr bool SPLIT_SCALE = (QUANT == VEGA_QUANT_IQ2_S);
    constexpr bool UNIT_SCALE = (QUANT == VEGA_QUANT_IQ4_NL || QUANT == VEGA_QUANT_Q2_0);
    constexpr int W_ROWS = 64;
    constexpr int KS = 4;
    constexpr int REPS = BM / 8;
    static_assert(KS * BM <= kI8Nt, "one activation block per thread per K-step");

    extern __shared__ uint8_t smem[];
    struct WqSlice {
        int q[W_ROWS][9];
        int pad[8];
    };
    union SharedStage {
        struct {
            WqSlice wq[KS];
            int wm0[KS][W_ROWS + 8];
            int wm1[KS][W_ROWS + 8];
            float wbase[KS][W_ROWS + 8];
            alignas(16) int aq[KS][BM][8];
            float ad[KS][BM];
        } loop;
        float out_tile[GU ? BM : 1][GU ? 33 : 1];
    };
    __shared__ SharedStage sh;
    __shared__ int s_ent[BM];

    const int ng = *n_groups;
    const int ti = static_cast<int>(blockIdx.x);
    if (ng <= 0 || ti >= tile_off[ng]) return;

    int lo = 0;
    int hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid;
        else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * BM;
    const int e_hi = min(grp_start[g + 1], e_lo + BM);
    const int nv = e_hi - e_lo;

    const int tid = static_cast<int>(threadIdx.x);
    const int row_l = tid & 31;
    const int col_l = tid >> 5;
    const int K = GU ? n_embd : n_ff;
    const int N_OUT = GU ? n_ff : n_embd;
    const int n_sub = K >> 5;
    const int row_base = static_cast<int>(blockIdx.y) * (GU ? 32 : 64);

    const void* lds_grid = nullptr;
    const uint8_t* lds_signs = nullptr;
    if constexpr (QUANT == VEGA_QUANT_IQ2_S) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        for (int i = tid; i < 1024; i += 256) sg[i] = iq2s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_S) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        for (int i = tid; i < 512; i += 256) sg[i] = iq3s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint32_t);
        sg[tid] = iq3xxs_grid[tid];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
    }

    if (tid < nv) {
        s_ent[tid] = GU ? ent_idx[e_lo + tid] : (e_lo + tid);
    }
    __syncthreads();

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* w0_base = GU ? blob : (blob + up_or_down_off);
    const uint8_t* w1_base = blob + up_or_down_off;

    float acc_0[REPS];
    float acc_1[REPS];
#pragma unroll
    for (int r = 0; r < REPS; ++r) {
        acc_0[r] = 0.0f;
        acc_1[r] = 0.0f;
    }

    const int u_ks = tid & 3;
    const int u_wr = tid >> 2;
    const bool u_hi = (u_wr >= 32);
    const int u_r_out = GU ? (row_base + (u_wr & 31)) : (row_base + u_wr);
    const uint8_t* u_rptr = (u_r_out < N_OUT)
        ? ((u_hi ? w1_base : w0_base) + static_cast<size_t>(u_r_out) * row_bytes)
        : nullptr;

    /* Activation staging role: exactly the (ks, j) the legacy loop gives thread tid. */
    const bool a_on = tid < KS * nv;
    const int a_ks = a_on ? (tid / nv) : 0;
    const int a_j = a_on ? (tid - a_ks * nv) : 0;
    const block_q8_1* a_row = a_on ? (A + static_cast<size_t>(s_ent[a_j]) * n_sub) : A;

    const bool valid_row0 = (row_base + row_l) < N_OUT;
    const bool valid_row1 = GU ? valid_row0 : ((row_base + 32 + row_l) < N_OUT);

    PfRawW rw{0u, 0u, 0u, 0u, 0u};
    int4 ra0 = make_int4(0, 0, 0, 0);
    int4 ra1 = make_int4(0, 0, 0, 0);
    float rad = 0.0f;

    /* Prologue: raw loads of K-step 0. */
    if (u_ks < n_sub && u_rptr != nullptr) rw = pf_load_raw<QUANT>(u_rptr, u_ks);
    if (a_on && a_ks < n_sub) {
        const block_q8_1& ab = a_row[a_ks];
        const int* aq = reinterpret_cast<const int*>(ab.qs);
        ra0 = make_int4(aq[0], aq[1], aq[2], aq[3]);
        ra1 = make_int4(aq[4], aq[5], aq[6], aq[7]);
        rad = load_f32_scale_from_q8_1(ab);
    }

    for (int sub0 = 0; sub0 < n_sub; sub0 += KS) {
        /* 1. Decode the prefetched K-step into LDS. */
        {
            const int sub32 = sub0 + u_ks;
            if (sub32 < n_sub && u_rptr != nullptr) {
                int qtmp[8];
                int m0 = 1, m1 = 1;
                float bsc = 0.0f;
                pf_decode_raw<QUANT>(rw, lds_grid, lds_signs, qtmp, m0, m1, bsc);
#pragma unroll
                for (int k = 0; k < 8; ++k) sh.loop.wq[u_ks].q[u_wr][k] = qtmp[k];
                sh.loop.wm0[u_ks][u_wr] = m0;
                sh.loop.wm1[u_ks][u_wr] = m1;
                sh.loop.wbase[u_ks][u_wr] = bsc;
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) sh.loop.wq[u_ks].q[u_wr][k] = 0;
                sh.loop.wm0[u_ks][u_wr] = 0;
                sh.loop.wm1[u_ks][u_wr] = 0;
                sh.loop.wbase[u_ks][u_wr] = 0.0f;
            }
            if (a_on && sub0 + a_ks < n_sub) {
                int4* dst4 = reinterpret_cast<int4*>(sh.loop.aq[a_ks][a_j]);
                dst4[0] = ra0;
                dst4[1] = ra1;
                sh.loop.ad[a_ks][a_j] = rad;
            }
        }
        __syncthreads();

        /* 2. Issue the raw loads of K-step i+1; they land while step i computes. */
        {
            const int nsub0 = sub0 + KS;
            if (nsub0 + u_ks < n_sub && u_rptr != nullptr) rw = pf_load_raw<QUANT>(u_rptr, nsub0 + u_ks);
            if (a_on && nsub0 + a_ks < n_sub) {
                const block_q8_1& ab = a_row[nsub0 + a_ks];
                const int* aq = reinterpret_cast<const int*>(ab.qs);
                ra0 = make_int4(aq[0], aq[1], aq[2], aq[3]);
                ra1 = make_int4(aq[4], aq[5], aq[6], aq[7]);
                rad = load_f32_scale_from_q8_1(ab);
            }
        }

        /* 3. v_dot4 compute: identical to i8w2_wave64_kernel step 3. */
        if (valid_row0) {
            const int r1 = row_l + 32;
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                if (sub0 + ks < n_sub) {
                    const int wg0 = sh.loop.wq[ks].q[row_l][0], wg1 = sh.loop.wq[ks].q[row_l][1];
                    const int wg2 = sh.loop.wq[ks].q[row_l][2], wg3 = sh.loop.wq[ks].q[row_l][3];
                    const int wg4 = sh.loop.wq[ks].q[row_l][4], wg5 = sh.loop.wq[ks].q[row_l][5];
                    const int wg6 = sh.loop.wq[ks].q[row_l][6], wg7 = sh.loop.wq[ks].q[row_l][7];
                    const int gm0 = sh.loop.wm0[ks][row_l], gm1 = sh.loop.wm1[ks][row_l];
                    const float gbase = sh.loop.wbase[ks][row_l];

                    const int wu0 = sh.loop.wq[ks].q[r1][0], wu1 = sh.loop.wq[ks].q[r1][1];
                    const int wu2 = sh.loop.wq[ks].q[r1][2], wu3 = sh.loop.wq[ks].q[r1][3];
                    const int wu4 = sh.loop.wq[ks].q[r1][4], wu5 = sh.loop.wq[ks].q[r1][5];
                    const int wu6 = sh.loop.wq[ks].q[r1][6], wu7 = sh.loop.wq[ks].q[r1][7];
                    const int um0 = sh.loop.wm0[ks][r1], um1 = sh.loop.wm1[ks][r1];
                    const float ubase = sh.loop.wbase[ks][r1];

#pragma unroll
                    for (int r = 0; r < REPS; ++r) {
                        const int j = r * 8 + col_l;
                        if (j < nv) {
                            const int4* aq4 = reinterpret_cast<const int4*>(sh.loop.aq[ks][j]);
                            const int4 a0 = aq4[0];
                            const int4 a1 = aq4[1];
                            const float ad = sh.loop.ad[ks][j];
                            int scaled0 = 0;
                            int scaled1 = 0;
                            if constexpr (SPLIT_SCALE) {
                                int g0 = 0, u0 = 0;
                                g0 = vega_sdot4(wg0, a0.x, g0); u0 = vega_sdot4(wu0, a0.x, u0);
                                g0 = vega_sdot4(wg1, a0.y, g0); u0 = vega_sdot4(wu1, a0.y, u0);
                                g0 = vega_sdot4(wg2, a0.z, g0); u0 = vega_sdot4(wu2, a0.z, u0);
                                g0 = vega_sdot4(wg3, a0.w, g0); u0 = vega_sdot4(wu3, a0.w, u0);
                                int g1 = 0, u1 = 0;
                                g1 = vega_sdot4(wg4, a1.x, g1); u1 = vega_sdot4(wu4, a1.x, u1);
                                g1 = vega_sdot4(wg5, a1.y, g1); u1 = vega_sdot4(wu5, a1.y, u1);
                                g1 = vega_sdot4(wg6, a1.z, g1); u1 = vega_sdot4(wu6, a1.z, u1);
                                g1 = vega_sdot4(wg7, a1.w, g1); u1 = vega_sdot4(wu7, a1.w, u1);
                                scaled0 = __mul24(g0, gm0) + __mul24(g1, gm1);
                                scaled1 = __mul24(u0, um0) + __mul24(u1, um1);
                            } else {
                                int sg = 0, su = 0;
                                sg = vega_sdot4(wg0, a0.x, sg); su = vega_sdot4(wu0, a0.x, su);
                                sg = vega_sdot4(wg1, a0.y, sg); su = vega_sdot4(wu1, a0.y, su);
                                sg = vega_sdot4(wg2, a0.z, sg); su = vega_sdot4(wu2, a0.z, su);
                                sg = vega_sdot4(wg3, a0.w, sg); su = vega_sdot4(wu3, a0.w, su);
                                sg = vega_sdot4(wg4, a1.x, sg); su = vega_sdot4(wu4, a1.x, su);
                                sg = vega_sdot4(wg5, a1.y, sg); su = vega_sdot4(wu5, a1.y, su);
                                sg = vega_sdot4(wg6, a1.z, sg); su = vega_sdot4(wu6, a1.z, su);
                                sg = vega_sdot4(wg7, a1.w, sg); su = vega_sdot4(wu7, a1.w, su);
                                scaled0 = UNIT_SCALE ? sg : __mul24(sg, gm0);
                                scaled1 = UNIT_SCALE ? su : __mul24(su, um0);
                            }
                            const float t0 = static_cast<float>(scaled0) * (gbase * ad);
                            const float t1 = static_cast<float>(scaled1) * (ubase * ad);
                            acc_0[r] = vega_fadd_rn(acc_0[r], t0);
                            acc_1[r] = vega_fadd_rn(acc_1[r], t1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (GU) {
#pragma unroll
        for (int r = 0; r < REPS; ++r) {
            const int j = r * 8 + col_l;
            if (j < nv) {
                const double gd = static_cast<double>(acc_0[r]);
                const float sv = static_cast<float>(gd / (1.0 + exp(-gd)));
                sh.out_tile[j][row_l] = valid_row0 ? vega_fmul_rn(sv, acc_1[r]) : 0.0f;
            }
        }
        __syncthreads();

        const int sw32 = tid >> 5;
        const int lane32 = tid & 31;
        const int ff_blks = n_ff >> 5;
        for (int j = sw32; j < nv; j += 8) {
            const float v = sh.out_tile[j][lane32];
            const float amax = subwave32_max(fabsf(v));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const int8_t q = q8_1_quant(v, d, amax);
            block_q8_1* dst = hq_scratch + static_cast<size_t>(e_lo + j) * ff_blks + blockIdx.y;
            dst->qs[lane32] = q;
            if (lane32 == 0) {
                store_f32_scale_to_q8_1(*dst, d);
            }
        }
    } else {
        if (valid_row0) {
#pragma unroll
            for (int r = 0; r < REPS; ++r) {
                const int j = r * 8 + col_l;
                if (j < nv) {
                    const int dst_idx = ent_idx[e_lo + j];
                    float* dst_row = out + static_cast<size_t>(dst_idx) * n_embd + row_base + row_l;
                    *dst_row = acc_0[r];
                    if (valid_row1) {
                        dst_row[32] = acc_1[r];
                    }
                }
            }
        }
    }
}

template <int QUANT, bool GU>
VegaStatus dispatch_i8w2p_bm(int bm, int max_tiles,
                             const uint64_t* grp_ptr, const int32_t* grp_start,
                             const int32_t* n_groups, const int32_t* tile_off,
                             const int32_t* ent_idx, const block_q8_1* A,
                             block_q8_1* hq_scratch, float* out,
                             int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off,
                             hipStream_t stream) noexcept {
    const int n_out = GU ? n_ff : n_embd;
    const int y_tile = GU ? 32 : 64;
    const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>((n_out + y_tile - 1) / y_tile));
    const dim3 block(kI8Nt);
    const size_t sm = i8w2_grid_lds_bytes(QUANT);
    if (bm == 8) {
        hipLaunchKernelGGL((i8w2p_wave64_kernel<QUANT, GU, 8>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off);
    } else if (bm == 16) {
        hipLaunchKernelGGL((i8w2p_wave64_kernel<QUANT, GU, 16>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off);
    } else if (bm == 32) {
        hipLaunchKernelGGL((i8w2p_wave64_kernel<QUANT, GU, 32>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off);
    } else {
        hipLaunchKernelGGL((i8w2p_wave64_kernel<QUANT, GU, 64>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off);
    }
    return status_from_hip(hipGetLastError());
}

/* VEGA_ERR_UNSUPPORTED for formats without a pipelined specialisation (caller falls back). */
template <bool GU>
VegaStatus dispatch_i8w2p_quant(uint32_t qtype, int bm, int max_tiles,
                                const uint64_t* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, const int32_t* tile_off,
                                const int32_t* ent_idx, const block_q8_1* A,
                                block_q8_1* hq_scratch, float* out,
                                int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off,
                                hipStream_t stream) noexcept {
    switch (qtype) {
        case VEGA_QUANT_IQ2_S:   return dispatch_i8w2p_bm<VEGA_QUANT_IQ2_S, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ3_XXS: return dispatch_i8w2p_bm<VEGA_QUANT_IQ3_XXS, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ3_S:   return dispatch_i8w2p_bm<VEGA_QUANT_IQ3_S, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ4_XS:  return dispatch_i8w2p_bm<VEGA_QUANT_IQ4_XS, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ4_NL:  return dispatch_i8w2p_bm<VEGA_QUANT_IQ4_NL, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_Q2_0:    return dispatch_i8w2p_bm<VEGA_QUANT_Q2_0, GU>(bm, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        default:                 return VEGA_ERR_UNSUPPORTED;
    }
}

/* ============================================================================
 * Register-weight i8rw MoE prefill (Phase 2a retile).
 *
 * i8w2 decodes a 64-row weight tile into LDS, then every (row, token) step re-reads the
 * decoded weights and the activations from LDS, with two barriers per K-step: the LDS pipe
 * bounds it, not HBM or the VALU (77-360 GB/s measured). Here each lane owns one output row
 * of the tile. It loads its row's whole superblock with dword loads, decodes each sub32 into
 * registers with pf_decode_raw (the math of unpack_sub32_i8), and multiplies it with every
 * token of the tile; the activations are wave-uniform, so they arrive through scalar loads.
 * LDS holds only the IQ grid table. Each output keeps i8w2's per-sub32 accumulation order,
 * so results are bitwise identical. Gate/up waves pair 32 gate lanes with 32 up lanes and
 * combine them with one cross-half shuffle; down waves cover 64 output rows.
 * ============================================================================ */

/* Bytes and sub32 blocks per load unit (a superblock, or two 18-byte blocks). */
template <int QUANT> struct RwUnit;
template <> struct RwUnit<VEGA_QUANT_IQ2_S>   { static constexpr int kBytes = 82;  static constexpr int kSub = 8; };
template <> struct RwUnit<VEGA_QUANT_IQ3_XXS> { static constexpr int kBytes = 98;  static constexpr int kSub = 8; };
template <> struct RwUnit<VEGA_QUANT_IQ3_S>   { static constexpr int kBytes = 110; static constexpr int kSub = 8; };
template <> struct RwUnit<VEGA_QUANT_IQ4_XS>  { static constexpr int kBytes = 136; static constexpr int kSub = 8; };
template <> struct RwUnit<VEGA_QUANT_IQ4_NL>  { static constexpr int kBytes = 36;  static constexpr int kSub = 2; };
template <> struct RwUnit<VEGA_QUANT_Q2_0>    { static constexpr int kBytes = 36;  static constexpr int kSub = 4; };

/* Byte readers over a unit normalised to start at r[0] byte 0 (offsets are compile-time). */
template <int N>
__device__ __forceinline__ uint32_t rw_u32(const uint32_t (&r)[N], int o) noexcept {
    if ((o & 3) == 0) return r[o >> 2];
    return __builtin_amdgcn_alignbyte(r[(o >> 2) + 1], r[o >> 2], static_cast<uint32_t>(o & 3));
}

template <int N>
__device__ __forceinline__ uint32_t rw_u8(const uint32_t (&r)[N], int o) noexcept {
    return (r[o >> 2] >> (8 * (o & 3))) & 0xFFu;
}

template <int N>
__device__ __forceinline__ uint32_t rw_u16(const uint32_t (&r)[N], int o) noexcept {
    return rw_u32(r, o) & 0xFFFFu;
}

/* The PfRawW of sub32 s of the unit: the same words pf_load_raw reads from global memory. */
template <int QUANT, int N>
__device__ __forceinline__ PfRawW rw_extract(const uint32_t (&r)[N], int s) noexcept {
    PfRawW w{0u, 0u, 0u, 0u, 0u};
    if constexpr (QUANT == VEGA_QUANT_IQ2_S) {
        w.w0 = rw_u32(r, 2 + 4 * s);
        w.w1 = rw_u32(r, 34 + 4 * s);
        w.w2 = rw_u8(r, 66 + s) | (rw_u8(r, 74 + s) << 8);
        w.w3 = rw_u16(r, 0);
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) {
        w.w0 = rw_u32(r, 2 + 8 * s);
        w.w1 = rw_u32(r, 6 + 8 * s);
        w.w2 = rw_u32(r, 66 + 4 * s);
        w.w3 = rw_u16(r, 0);
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_S) {
        w.w0 = rw_u32(r, 2 + 8 * s);
        w.w1 = rw_u32(r, 6 + 8 * s);
        w.w2 = rw_u32(r, 74 + 4 * s);
        const uint32_t nib = (rw_u8(r, 106 + (s >> 1)) >> (4 * (s & 1))) & 0x0Fu;
        w.w3 = rw_u8(r, 66 + s) | (nib << 8) | (rw_u16(r, 0) << 16);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_XS) {
        w.w0 = rw_u32(r, 8 + 16 * s);
        w.w1 = rw_u32(r, 12 + 16 * s);
        w.w2 = rw_u32(r, 16 + 16 * s);
        w.w3 = rw_u32(r, 20 + 16 * s);
        const uint32_t ls = ((rw_u8(r, 4 + (s >> 1)) >> (4 * (s & 1))) & 0x0Fu)
                          | (((rw_u16(r, 2) >> (2 * s)) & 3u) << 4);
        w.w4 = ls | (rw_u16(r, 0) << 16);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_NL) {
        const int b = 18 * s;
        w.w0 = rw_u32(r, b + 2);
        w.w1 = rw_u32(r, b + 6);
        w.w2 = rw_u32(r, b + 10);
        w.w3 = rw_u32(r, b + 14);
        w.w4 = rw_u16(r, b);
    } else if constexpr (QUANT == VEGA_QUANT_Q2_0) {
        const int b = 18 * (s >> 1);
        w.w0 = rw_u32(r, b + 2 + 8 * (s & 1));
        w.w1 = rw_u32(r, b + 6 + 8 * (s & 1));
        w.w2 = rw_u16(r, b);
    }
    return w;
}

/* One row's superblock fields for the v3 BM = 32 loop, which runs a superblock's 8 sub32 as 2 rolled
 * passes of 4 unrolled ones: ~21 KB of hot code instead of the ~40 KB of 8 x 32 unrolled tokens
 * (past the gfx906 instruction cache). raw<S>(hi) is rw_extract(r, 4 * hi + S) bit for bit: the
 * fields are extracted once per superblock and a pass picks its half with one v_cndmask per word,
 * where a dynamic r[] index would go to scratch and shifting the fields between passes costs ~15
 * VGPRs of loop-carried copies. IQ3_S keeps the unrolled loop (its 28 field words do not fit 3 W/SIMD
 * either way). */
template <int QUANT> struct RwHalves;

template <> struct RwHalves<VEGA_QUANT_IQ2_S> {
    uint32_t qs[8], sg[8], qh[2], sc[2], d;
    template <int N>
    __device__ __forceinline__ void load(const uint32_t (&r)[N]) noexcept {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            qs[s] = rw_u32(r, 2 + 4 * s);
            sg[s] = rw_u32(r, 34 + 4 * s);
        }
        qh[0] = rw_u32(r, 66);
        qh[1] = rw_u32(r, 70);
        sc[0] = rw_u32(r, 74);
        sc[1] = rw_u32(r, 78);
        d = rw_u16(r, 0);
    }
    template <int S>
    __device__ __forceinline__ PfRawW raw(bool hi) const noexcept {
        const uint32_t qhw = hi ? qh[1] : qh[0];
        const uint32_t scw = hi ? sc[1] : sc[0];
        return PfRawW{hi ? qs[S + 4] : qs[S], hi ? sg[S + 4] : sg[S],
                      ((qhw >> (8 * S)) & 0xFFu) | (((scw >> (8 * S)) & 0xFFu) << 8), d, 0u};
    }
};

template <> struct RwHalves<VEGA_QUANT_IQ3_XXS> {
    uint32_t qs[16], aux[8], d;
    template <int N>
    __device__ __forceinline__ void load(const uint32_t (&r)[N]) noexcept {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            qs[2 * s] = rw_u32(r, 2 + 8 * s);
            qs[2 * s + 1] = rw_u32(r, 6 + 8 * s);
            aux[s] = rw_u32(r, 66 + 4 * s);
        }
        d = rw_u16(r, 0);
    }
    template <int S>
    __device__ __forceinline__ PfRawW raw(bool hi) const noexcept {
        return PfRawW{hi ? qs[2 * S + 8] : qs[2 * S], hi ? qs[2 * S + 9] : qs[2 * S + 1],
                      hi ? aux[S + 4] : aux[S], d, 0u};
    }
};

/* One token's activation sub-block, wave-uniform (scalar loads into SGPRs). */
struct RwAct {
    int q[8];
    float d;
};

__device__ __forceinline__ RwAct rw_load_act(const uint8_t* __restrict__ a_bytes, uint32_t off) noexcept {
    const block_q8_1& ab = *reinterpret_cast<const block_q8_1*>(a_bytes + off);
    const int* aq = reinterpret_cast<const int*>(ab.qs);
    RwAct a;
#pragma unroll
    for (int k = 0; k < 8; ++k) a.q[k] = aq[k];
    a.d = load_f32_scale_from_q8_1(ab);
    return a;
}

/* Calls f(std::integral_constant<int, S>{}) for S = 0 .. N-1, in order. */
template <typename Fn, int... S>
__device__ __forceinline__ void rw_static_for_impl(Fn& f, std::integer_sequence<int, S...>) noexcept {
    (f(std::integral_constant<int, S>{}), ...);
}

template <int N, typename Fn>
__device__ __forceinline__ void rw_static_for(Fn&& f) noexcept {
    rw_static_for_impl(f, std::make_integer_sequence<int, N>{});
}

/* CTA schedules of the register-weight kernels (i8rw, i8rw_lds). Grids are (n_cx, max_tiles), where
 * column cx covers WAVES row blocks of the output.
 *
 *   kRwSchedM4 (0): blockIdx.y is the tile and blockIdx.x the column; a group's tiles are fixed
 *     BM-entry slices (the last one partial).
 *   kRwSchedCluster (1), expert-clustered: the linear CTA id walks groups in order, then columns,
 *     with the group's T tiles innermost, so the T CTAs that read the same expert weight slice launch
 *     back to back. Tiles split the group's n entries evenly (sizes floor/ceil(n / T) <= BM), so
 *     those CTAs do equal work and stream the slice together, sharing it through L2. Under M4
 *     (column fastest, then tile) the CTAs of one slice launch n_cx apart and the short last tile
 *     finishes early; rocprof measured 1.8-2.6x expert-weight over-fetch there.
 *
 * Each output's accumulation order depends only on K, so every schedule is bitwise identical. */
constexpr int kRwSchedM4 = 0;
constexpr int kRwSchedCluster = 1;

struct RwTile {
    int g;    /* routed expert group */
    int e_lo; /* first entry of the tile */
    int nv;   /* entries in the tile (1..BM) */
    int cx;   /* row-block column */
};

/* false: this CTA has no tile (grid over-provisioned by max_tiles). Values are wave-uniform. */
__device__ __forceinline__ bool rw_map_tile(int sched, int bm, int n_cx, const int32_t* __restrict__ grp_start,
                                            const int32_t* __restrict__ tile_off, int ng, RwTile& t) noexcept {
    if (ng <= 0) return false;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int n_tiles = tile_off[ng];
    if (sched == kRwSchedM4) {
        if (by >= n_tiles) return false;
        int lo = 0;
        int hi = ng - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (tile_off[mid] <= by) lo = mid;
            else hi = mid - 1;
        }
        const int g = __builtin_amdgcn_readfirstlane(lo);
        const int e_lo = grp_start[g] + (by - tile_off[g]) * bm;
        t.g = g;
        t.e_lo = e_lo;
        t.nv = min(grp_start[g + 1], e_lo + bm) - e_lo;
        t.cx = bx;
        return true;
    }
    const int lin = bx + n_cx * by;
    if (lin >= n_tiles * n_cx) return false;
    /* Last group whose first CTA is <= lin (empty groups own no CTA and are never selected). */
    int lo = 0;
    int hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] * n_cx <= lin) lo = mid;
        else hi = mid - 1;
    }
    const int g = __builtin_amdgcn_readfirstlane(lo);
    const int t0 = tile_off[g];
    const int tn = tile_off[g + 1] - t0;
    const int local = lin - t0 * n_cx;
    const int cx = local / tn;
    const int k = local - cx * tn;
    const int gs = grp_start[g];
    const int n = grp_start[g + 1] - gs;
    /* 64-bit products: k * n reaches n^2 / bm. */
    const int e_lo = gs + static_cast<int>((static_cast<int64_t>(k) * n) / tn);
    t.g = g;
    t.e_lo = e_lo;
    t.nv = gs + static_cast<int>((static_cast<int64_t>(k + 1) * n) / tn) - e_lo;
    t.cx = cx;
    return true;
}

/* Stage the IQ codebook (REP lane copies, see v3_grid_rep) and the IQ3_XXS sign table into LDS. */
template <int QUANT, int REP>
__device__ __forceinline__ void rw_stage_grid(uint8_t* smem, int tid, const void*& lds_grid,
                                              const uint8_t*& lds_signs) noexcept {
    if constexpr (QUANT == VEGA_QUANT_IQ2_S) {
        static_assert(REP == 1, "IQ2_S keeps a single 8 KiB codebook");
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        for (int i = tid; i < 1024; i += kI8Nt) sg[i] = iq2s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_S) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        for (int i = tid; i < 512 * REP; i += kI8Nt) sg[i] = iq3s_grid[i / REP];
        lds_grid = sg;
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint32_t) * static_cast<unsigned>(REP);
        for (int i = tid; i < 256 * REP; i += kI8Nt) sg[i] = iq3xxs_grid[i / REP];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
    }
}

template <int QUANT, bool GU, int BMR>
__global__ void __launch_bounds__(kI8Nt)
i8rw_wave64_kernel(const uint64_t* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups,
                   const int32_t* __restrict__ tile_off,
                   const int32_t* __restrict__ ent_idx,
                   const block_q8_1* __restrict__ A,
                   block_q8_1* __restrict__ hq_scratch,
                   float* __restrict__ out,
                   int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off, int sched) {
    static_assert(pf_supported<QUANT>(), "i8rw: unsupported quant");
    using U = RwUnit<QUANT>;
    constexpr int NW = (U::kBytes + 2 + 3) / 4; /* covers a unit starting 2 bytes into a dword */
    constexpr bool SPLIT_SCALE = (QUANT == VEGA_QUANT_IQ2_S);
    constexpr bool UNIT_SCALE = (QUANT == VEGA_QUANT_IQ4_NL || QUANT == VEGA_QUANT_Q2_0);
    constexpr int ROWS = GU ? 32 : 64; /* output rows per wave */
    constexpr int WAVES = kI8Nt / 64;

    extern __shared__ uint8_t smem[];
    const int K = GU ? n_embd : n_ff;
    const int N_OUT = GU ? n_ff : n_embd;
    const int n_sub = K >> 5;
    const int n_rb = (N_OUT + ROWS - 1) / ROWS;
    RwTile tile{0, 0, 0, 0};
    if (!rw_map_tile(sched, BMR, (n_rb + WAVES - 1) / WAVES, grp_start, tile_off, *n_groups, tile)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const void* lds_grid = nullptr;
    const uint8_t* lds_signs = nullptr;
    rw_stage_grid<QUANT, 1>(smem, tid, lds_grid, lds_signs);
    __syncthreads();

    const int wv = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int rb = tile.cx * WAVES + wv;
    if (rb >= n_rb) return;
    const int lane = tid & 63;

    const int g = tile.g;
    const int e_lo = tile.e_lo;
    const int nv = tile.nv;

    const int row = rb * ROWS + (GU ? (lane & 31) : lane);
    const bool valid = row < N_OUT;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* wbase = GU ? (blob + ((lane >= 32) ? up_or_down_off : 0u)) : (blob + up_or_down_off);
    const uint8_t* rptr = wbase + static_cast<size_t>(valid ? row : 0) * row_bytes;

    /* Byte offset of each token's activation row: lane j holds token j, clamped to the last
     * valid token so every scalar load stays in bounds. Each use reads it back with v_readlane
     * after an empty asm, so the compiler cannot keep BMR offsets live in SGPRs (with the
     * activation pipeline they overflow the 102-SGPR budget and spill to scratch). */
    const uint8_t* a_bytes = reinterpret_cast<const uint8_t*>(A);
    const uint32_t row_stride = static_cast<uint32_t>(n_sub) * static_cast<uint32_t>(sizeof(block_q8_1));
    uint32_t aoff_v = 0u;
    {
        const int jj = min(lane, nv - 1);
        aoff_v = static_cast<uint32_t>(GU ? ent_idx[e_lo + jj] : (e_lo + jj)) * row_stride;
    }

    float acc[BMR];
#pragma unroll
    for (int j = 0; j < BMR; ++j) acc[j] = 0.0f;

    /* Activations are software-pipelined one token ahead (the next sub32's first token after the
     * tile's last): with every load hoisted, 9 SGPRs per token spill for BMR >= 16. */
    RwAct cur = rw_load_act(a_bytes, __builtin_amdgcn_readlane(aoff_v, 0));
    const int n_units = n_sub / U::kSub;
    for (int u = 0; u < n_units; ++u) {
        /* Rows start dword-aligned relative to each other (row_bytes % 4 == 0, checked at launch),
         * so the unit's byte offset within its first dword is wave-uniform. */
        const uintptr_t ua = reinterpret_cast<uintptr_t>(rptr) + static_cast<uintptr_t>(u) * U::kBytes;
        const uint32_t sh = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ua & 3u));
        const uintptr_t base4 = ua - (ua & 3u);
        uint32_t r[NW];
#pragma unroll
        for (int k = 0; k + 4 <= NW - 1; k += 4) {
            const int4 v = load_int4_b2(reinterpret_cast<const void*>(base4 + static_cast<uintptr_t>(k) * 4u));
            r[k] = static_cast<uint32_t>(v.x);
            r[k + 1] = static_cast<uint32_t>(v.y);
            r[k + 2] = static_cast<uint32_t>(v.z);
            r[k + 3] = static_cast<uint32_t>(v.w);
        }
#pragma unroll
        for (int k = ((NW - 1) / 4) * 4; k < NW - 1; ++k) {
            r[k] = static_cast<uint32_t>(load_int_b2(reinterpret_cast<const void*>(base4), k));
        }
        /* The last dword is read only when it holds bytes of this unit (never past the blob). */
        r[NW - 1] = (4 * (NW - 1) < static_cast<int>(sh) + U::kBytes)
            ? static_cast<uint32_t>(load_int_b2(reinterpret_cast<const void*>(base4), NW - 1))
            : 0u;
#pragma unroll
        for (int k = 0; k < NW - 1; ++k) r[k] = __builtin_amdgcn_alignbyte(r[k + 1], r[k], sh);
        r[NW - 1] = __builtin_amdgcn_alignbyte(0u, r[NW - 1], sh);

        /* One instantiation per sub32 (compile-time s): under #pragma unroll the BMR = 32 loops of
         * the larger formats exceed the unroll threshold, s stays a runtime index and r[] moves to
         * scratch. The fold keeps sub32 order, so the accumulation order is unchanged. */
        rw_static_for<U::kSub>([&](auto s_c) __attribute__((always_inline)) {
            constexpr int s = decltype(s_c)::value;
            const PfRawW raw = rw_extract<QUANT>(r, s);
            int q[8];
            int m0 = 1, m1 = 1;
            float base = 0.0f;
            pf_decode_raw<QUANT>(raw, lds_grid, lds_signs, q, m0, m1, base);
            const int sub32 = u * U::kSub + s;
            const uint32_t sub_b = static_cast<uint32_t>(sub32) * static_cast<uint32_t>(sizeof(block_q8_1));
            const uint32_t next_b = static_cast<uint32_t>(min(sub32 + 1, n_sub - 1)) *
                                    static_cast<uint32_t>(sizeof(block_q8_1));
#pragma unroll
            for (int j = 0; j < BMR; ++j) {
                /* Opaque per token: otherwise the j < nv and j + 1 < nv masks of every token are
                 * hoisted out of the loop (4 SGPRs each) and spill. */
                int nv_j = nv;
                asm volatile("" : "+s"(nv_j));
                if (j < nv_j) {
                    asm volatile("" : "+v"(aoff_v));
                    const uint32_t o_next = __builtin_amdgcn_readlane(aoff_v, (j + 1 < BMR) ? (j + 1) : 0);
                    const uint32_t o_first = __builtin_amdgcn_readlane(aoff_v, 0);
                    const bool more = (j + 1 < BMR) && (j + 1 < nv_j);
                    const RwAct nxt = rw_load_act(a_bytes, more ? (o_next + sub_b) : (o_first + next_b));
                    const int* aq = cur.q;
                    const float ad = cur.d;
                    int scaled = 0;
                    if constexpr (SPLIT_SCALE) {
                        int s0 = 0, s1 = 0;
                        s0 = vega_sdot4(q[0], aq[0], s0);
                        s0 = vega_sdot4(q[1], aq[1], s0);
                        s0 = vega_sdot4(q[2], aq[2], s0);
                        s0 = vega_sdot4(q[3], aq[3], s0);
                        s1 = vega_sdot4(q[4], aq[4], s1);
                        s1 = vega_sdot4(q[5], aq[5], s1);
                        s1 = vega_sdot4(q[6], aq[6], s1);
                        s1 = vega_sdot4(q[7], aq[7], s1);
                        scaled = __mul24(s0, m0) + __mul24(s1, m1);
                    } else {
                        int sa = 0;
#pragma unroll
                        for (int k = 0; k < 8; ++k) sa = vega_sdot4(q[k], aq[k], sa);
                        scaled = UNIT_SCALE ? sa : __mul24(sa, m0);
                    }
                    acc[j] = vega_fadd_rn(acc[j], static_cast<float>(scaled) * (base * ad));
                    cur = nxt;
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        });
    }

    if constexpr (GU) {
        /* Lanes 0-31 hold gate rows, 32-63 the matching up rows: FP64-exact SiLU(gate) * up,
         * then quantize the 32-row block exactly as i8w2 does. */
        const int ff_blks = n_ff >> 5;
#pragma unroll
        for (int j = 0; j < BMR; ++j) {
            if (j < nv) {
                const float up_v = __shfl_down(acc[j], 32u);
                const double gd = static_cast<double>(acc[j]);
                const float sv = static_cast<float>(gd / (1.0 + exp(-gd)));
                const float v = (lane < 32 && valid) ? vega_fmul_rn(sv, up_v) : 0.0f;
                const float amax = subwave32_max(fabsf(v));
                const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const int8_t qv = q8_1_quant(v, d, amax);
                if (lane < 32) {
                    block_q8_1* dst = hq_scratch + static_cast<size_t>(e_lo + j) * ff_blks + rb;
                    dst->qs[lane] = qv;
                    if (lane == 0) store_f32_scale_to_q8_1(*dst, d);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < BMR; ++j) {
            if (j < nv && valid) {
                out[static_cast<size_t>(ent_idx[e_lo + j]) * n_embd + row] = acc[j];
            }
        }
    }
}

template <int QUANT, bool GU>
VegaStatus dispatch_i8rw_bm(int bm, int sched, int max_tiles,
                            const uint64_t* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* tile_off,
                            const int32_t* ent_idx, const block_q8_1* A,
                            block_q8_1* hq_scratch, float* out,
                            int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off,
                            hipStream_t stream) noexcept {
    using U = RwUnit<QUANT>;
    const int K = GU ? n_embd : n_ff;
    const int n_out = GU ? n_ff : n_embd;
    /* Uniform in-dword unit offset needs dword-multiple row strides and gate/up offset. */
    if ((K % (32 * U::kSub)) != 0 || (row_bytes & 3u) != 0 || (up_or_down_off & 3u) != 0 ||
        max_tiles > 65535 || bm > 32) {
        return VEGA_ERR_UNSUPPORTED;
    }
    const int rows = GU ? 32 : 64;
    const int n_rb = (n_out + rows - 1) / rows;
    const int waves = kI8Nt / 64;
    const dim3 grid(static_cast<unsigned>((n_rb + waves - 1) / waves), static_cast<unsigned>(max_tiles));
    const dim3 block(kI8Nt);
    const size_t sm = i8w2_grid_lds_bytes(QUANT);
    if (bm == 8) {
        hipLaunchKernelGGL((i8rw_wave64_kernel<QUANT, GU, 8>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off, sched);
    } else if (bm == 16) {
        hipLaunchKernelGGL((i8rw_wave64_kernel<QUANT, GU, 16>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off, sched);
    } else {
        hipLaunchKernelGGL((i8rw_wave64_kernel<QUANT, GU, 32>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off, sched);
    }
    return status_from_hip(hipGetLastError());
}

/* VEGA_ERR_UNSUPPORTED for formats or shapes without an i8rw specialisation (caller falls back). */
template <bool GU>
VegaStatus dispatch_i8rw_quant(uint32_t qtype, int bm, int sched, int max_tiles,
                               const uint64_t* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* tile_off,
                               const int32_t* ent_idx, const block_q8_1* A,
                               block_q8_1* hq_scratch, float* out,
                               int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off,
                               hipStream_t stream) noexcept {
    switch (qtype) {
        case VEGA_QUANT_IQ2_S:   return dispatch_i8rw_bm<VEGA_QUANT_IQ2_S, GU>(bm, sched, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ3_XXS: return dispatch_i8rw_bm<VEGA_QUANT_IQ3_XXS, GU>(bm, sched, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ3_S:   return dispatch_i8rw_bm<VEGA_QUANT_IQ3_S, GU>(bm, sched, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ4_XS:  return dispatch_i8rw_bm<VEGA_QUANT_IQ4_XS, GU>(bm, sched, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ4_NL:  return dispatch_i8rw_bm<VEGA_QUANT_IQ4_NL, GU>(bm, sched, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_Q2_0:    return dispatch_i8rw_bm<VEGA_QUANT_Q2_0, GU>(bm, sched, max_tiles, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        default:                 return VEGA_ERR_UNSUPPORTED;
    }
}

/* ============================================================================
 * Cooperative LDS-Activation Register-Weight `i8rw_lds` MoE Prefill (M4 BM = 16; v3 BM = 16 / 32).
 *
 * Same whole-superblock `int4` weight loads (`r[NW]`), per-sub32 decode (`pf_decode_raw`),
 * and exact per-token accumulation order as `i8rw` / `i8w2` -> 0 bit diffs!
 * Stages the tile's `U::kSub * nv` `block_q8_1` activations cooperatively across all 256
 * threads into LDS ONCE per superblock, eliminating `v_readlane` + scattered `s_load_dwordx8`
 * activation stalls across the 4 waves via 1-cycle hardware-broadcast `ds_read_b128`.
 * Pre-packed `s_apack` + deferred `a1` load keep 0 B scratch spill at 3-4 W/SIMD on all quants!
 *
 * v3 (V3 = true; impl 9 at BM = 32, impl 10 at BM = 16): at BM = 32 every decoded sub32 (the IQ
 * unpack + codebook gathers, ~60% of the BM = 16 VALU stream, and all of its LDS bank conflicts)
 * feeds 32 tokens instead of 16, so its per-token cost halves; on the MI50 the halved CTA count and
 * 2 W/SIMD still make it 17-20% slower than M4 BM = 16 at 15-20 routed entries per expert group, so
 * only the explicit schedule 9 runs it. v3 also reads lane-replicated IQ3 codebooks (see v3_grid_rep) and
 * runs one per-token-guarded loop (on the expert-clustered schedule a tile of exactly BM entries is
 * rare, and one loop keeps the unrolled body at the M4 code size). IQ2_S / IQ3_XXS at BM = 32 walk a
 * superblock as 2 rolled passes of 4 unrolled sub32 (RwHalves) to stay near the instruction cache.
 * Each lane owns one output row (gate lanes 0-31 + up lanes 32-63, or 64 down rows), so BM = 32
 * holds 32 FP32 accumulators next to the superblock's raw words (21-28 VGPRs). Production clang 17
 * gfx906, 0 B scratch: BM = 32 IQ2_S 101, IQ3_XXS 107, IQ3_S 88 VGPRs (2 W/SIMD), IQ4_NL 68, Q2_0 62
 * (3-4 W/SIMD); BM = 16 v3 46-82 VGPRs (3-5 W/SIMD). Dynamic LDS 8 KiB (IQ2_S / IQ3 codebooks) +
 * 10.1 KiB activations at BM = 32.
 *
 * The per-token epilogue (int sub-scale, cvt, base * ad, multiply, add) is already the minimum for
 * bitwise parity: hoisting d_super out of the sub32 loop changes the FP32 rounding and needs a
 * second 32-float accumulator bank, which BM = 32 cannot afford.
 * ============================================================================ */

/* Minimum waves/SIMD the register allocator must keep (VGPR cap 84 at 3, 128 at 2). v3 BM = 32 holds
 * 32 accumulators: 3 for IQ4_NL / Q2_0 (62-68 VGPRs), 2 for the IQ formats. At 3 W/SIMD clang 17
 * spills IQ3_XXS (104-108 B) and IQ2_S (56-60 B) even on the RwHalves loop, and IQ3_S (88 VGPRs
 * unrolled) never fits. -DVEGART_I8RW_LDS32_MIN_WAVES=N forces N for all BM = 32 kernels. */
#ifndef VEGART_I8RW_LDS32_MIN_WAVES
#define VEGART_I8RW_LDS32_MIN_WAVES 0
#endif
template <int QUANT, int BMR>
constexpr int i8rw_lds_min_waves() noexcept {
    if constexpr (BMR != 32) {
        return 3;
    } else if constexpr (VEGART_I8RW_LDS32_MIN_WAVES > 0) {
        return VEGART_I8RW_LDS32_MIN_WAVES;
    } else {
        return (QUANT == VEGA_QUANT_IQ4_NL || QUANT == VEGA_QUANT_Q2_0) ? 3 : 2;
    }
}

template <int QUANT, bool GU, int BMR, bool V3>
__global__ void __launch_bounds__(kI8Nt, (i8rw_lds_min_waves<QUANT, BMR>()))
i8rw_lds_wave64_kernel(const uint64_t* __restrict__ grp_ptr,
                       const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups,
                       const int32_t* __restrict__ tile_off,
                       const int32_t* __restrict__ ent_idx,
                       const block_q8_1* __restrict__ A,
                       block_q8_1* __restrict__ hq_scratch,
                       float* __restrict__ out,
                       int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off, int sched) {
    static_assert(pf_supported<QUANT>(), "i8rw_lds: unsupported quant");
    static_assert(BMR == 16 || (BMR == 32 && V3), "i8rw_lds: BMR = 16, or BMR = 32 on the v3 decode");
    using U = RwUnit<QUANT>;
    constexpr int NW = (U::kBytes + 2 + 3) / 4;
    constexpr bool SPLIT_SCALE = (QUANT == VEGA_QUANT_IQ2_S);
    constexpr bool UNIT_SCALE = (QUANT == VEGA_QUANT_IQ4_NL || QUANT == VEGA_QUANT_Q2_0);
    constexpr int ROWS = GU ? 32 : 64;
    constexpr int WAVES = kI8Nt / 64;
    constexpr int REP = V3 ? v3_grid_rep<QUANT>() : 1;
    /* s_apack = (a_s << (24 + J_BITS)) | (a_j << 24) | (ent * n_sub + a_s) */
    constexpr int J_BITS = (BMR == 32) ? 5 : 4;
    static_assert(U::kSub * BMR <= kI8Nt, "one staged activation block per thread");
    static_assert(U::kSub <= (1 << (8 - J_BITS)), "s_apack sub-block field");

    extern __shared__ uint8_t smem[];
    __shared__ __align__(16) int4 s_aq[U::kSub][BMR][2];
    __shared__ float s_ad[U::kSub][BMR];
    __shared__ int s_ent[BMR];
    __shared__ uint32_t s_apack[U::kSub * BMR];

    const int K = GU ? n_embd : n_ff;
    const int N_OUT = GU ? n_ff : n_embd;
    const int n_sub = K >> 5;
    const int n_rb = (N_OUT + ROWS - 1) / ROWS;
    RwTile tile{0, 0, 0, 0};
    if (!rw_map_tile(sched, BMR, (n_rb + WAVES - 1) / WAVES, grp_start, tile_off, *n_groups, tile)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const void* lds_grid = nullptr;
    const uint8_t* lds_signs = nullptr;
    rw_stage_grid<QUANT, REP>(smem, tid, lds_grid, lds_signs);

    const int g = __builtin_amdgcn_readfirstlane(tile.g);
    const int e_lo = __builtin_amdgcn_readfirstlane(tile.e_lo);
    const int nv = __builtin_amdgcn_readfirstlane(tile.nv);
    if (tid < nv) s_ent[tid] = GU ? ent_idx[e_lo + tid] : (e_lo + tid);
    __syncthreads();

    const int total_a = U::kSub * nv;
    if (tid < total_a) {
        const int a_s = tid / nv;
        const int a_j = tid - a_s * nv;
        const uint32_t base_blk = static_cast<uint32_t>(s_ent[a_j] * n_sub + a_s);
        s_apack[tid] = (static_cast<uint32_t>(a_s) << (24 + J_BITS)) | (static_cast<uint32_t>(a_j) << 24) | base_blk;
    }
    __syncthreads();

    const int wv = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int rb = tile.cx * WAVES + wv;
    const bool wave_active = (rb < n_rb);
    const int lane = tid & 63;
    const uint32_t rep_lane = static_cast<uint32_t>(lane) & static_cast<uint32_t>(REP - 1);

    const int row = wave_active ? (rb * ROWS + (GU ? (lane & 31) : lane)) : 0;
    const bool valid = wave_active && (row < N_OUT);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint32_t row_off = static_cast<uint32_t>(
        (GU ? ((lane >= 32) ? up_or_down_off : 0u) : up_or_down_off) +
        static_cast<size_t>(valid ? row : 0) * row_bytes);

    float acc[BMR];
#pragma unroll
    for (int j = 0; j < BMR; ++j) acc[j] = 0.0f;

    auto dot_tok = [&](const int (&q)[8], int m0, int m1, float base, int s, int j) __attribute__((always_inline)) {
        const int4 a0 = s_aq[s][j][0];
        int s0 = 0;
        s0 = vega_sdot4(q[0], a0.x, s0);
        s0 = vega_sdot4(q[1], a0.y, s0);
        s0 = vega_sdot4(q[2], a0.z, s0);
        s0 = vega_sdot4(q[3], a0.w, s0);
        asm volatile("" ::: "memory");
        const int4 a1 = s_aq[s][j][1];
        int scaled = 0;
        if constexpr (SPLIT_SCALE) {
            int s1 = 0;
            s1 = vega_sdot4(q[4], a1.x, s1);
            s1 = vega_sdot4(q[5], a1.y, s1);
            s1 = vega_sdot4(q[6], a1.z, s1);
            s1 = vega_sdot4(q[7], a1.w, s1);
            scaled = __mul24(s0, m0) + __mul24(s1, m1);
        } else {
            s0 = vega_sdot4(q[4], a1.x, s0);
            s0 = vega_sdot4(q[5], a1.y, s0);
            s0 = vega_sdot4(q[6], a1.z, s0);
            s0 = vega_sdot4(q[7], a1.w, s0);
            scaled = UNIT_SCALE ? s0 : __mul24(s0, m0);
        }
        acc[j] = vega_fadd_rn(acc[j], static_cast<float>(scaled) * (base * s_ad[s][j]));
        asm volatile("" ::: "memory");
    };

    const int n_units = n_sub / U::kSub;
    for (int u = 0; u < n_units; ++u) {
        if (tid < total_a) {
            const uint32_t pk = s_apack[tid];
            const int a_s = static_cast<int>(pk >> (24 + J_BITS));
            const int a_j = static_cast<int>((pk >> 24) & ((1u << J_BITS) - 1u));
            const uint32_t base_blk = pk & 0x00FFFFFFu;
            const block_q8_1& ab = A[static_cast<size_t>(base_blk) + static_cast<size_t>(u * U::kSub)];
            const int* aq = reinterpret_cast<const int*>(ab.qs);
            s_aq[a_s][a_j][0] = make_int4(aq[0], aq[1], aq[2], aq[3]);
            s_aq[a_s][a_j][1] = make_int4(aq[4], aq[5], aq[6], aq[7]);
            s_ad[a_s][a_j] = load_f32_scale_from_q8_1(ab);
        }

        const uintptr_t ua = reinterpret_cast<uintptr_t>(blob) + static_cast<uintptr_t>(row_off)
                           + static_cast<uintptr_t>(u) * U::kBytes;
        const uint32_t sh = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ua & 3u));
        const uintptr_t base4 = ua - (ua & 3u);
        uint32_t r[NW];
        if (wave_active) {
#pragma unroll
            for (int k = 0; k + 4 <= NW - 1; k += 4) {
                const int4 v = load_int4_b2(reinterpret_cast<const void*>(base4 + static_cast<uintptr_t>(k) * 4u));
                r[k] = static_cast<uint32_t>(v.x);
                r[k + 1] = static_cast<uint32_t>(v.y);
                r[k + 2] = static_cast<uint32_t>(v.z);
                r[k + 3] = static_cast<uint32_t>(v.w);
            }
#pragma unroll
            for (int k = ((NW - 1) / 4) * 4; k < NW - 1; ++k) {
                r[k] = static_cast<uint32_t>(load_int_b2(reinterpret_cast<const void*>(base4), k));
            }
            r[NW - 1] = (4 * (NW - 1) < static_cast<int>(sh) + U::kBytes)
                ? static_cast<uint32_t>(load_int_b2(reinterpret_cast<const void*>(base4), NW - 1))
                : 0u;
        }
        __syncthreads();

        if (wave_active) {
#pragma unroll
            for (int k = 0; k < NW - 1; ++k) r[k] = __builtin_amdgcn_alignbyte(r[k + 1], r[k], sh);
            r[NW - 1] = __builtin_amdgcn_alignbyte(0u, r[NW - 1], sh);

            /* Decode sub32 s (raw words) and run it against every token of the tile. */
            auto run_sub = [&](const PfRawW& raw, int s) __attribute__((always_inline)) {
                int q[8];
                int m0 = 1, m1 = 1;
                float base = 0.0f;
                pf_decode_raw<QUANT, V3>(raw, lds_grid, lds_signs, q, m0, m1, base, rep_lane);
                asm volatile("" ::: "memory");
                if constexpr (!V3 && QUANT != VEGA_QUANT_IQ3_S) {
                    if (nv == BMR) {
#pragma unroll
                        for (int j = 0; j < BMR; ++j) {
                            dot_tok(q, m0, m1, base, s, j);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < BMR; ++j) {
                            int nv_j = nv;
                            asm volatile("" : "+s"(nv_j));
                            if (j < nv_j) {
                                dot_tok(q, m0, m1, base, s, j);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < BMR; ++j) {
                        int nv_j = nv;
                        asm volatile("" : "+s"(nv_j));
                        if (j < nv_j) {
                            dot_tok(q, m0, m1, base, s, j);
                        }
                    }
                }
            };

            if constexpr (V3 && BMR == 32 && (QUANT == VEGA_QUANT_IQ2_S || QUANT == VEGA_QUANT_IQ3_XXS)) {
                RwHalves<QUANT> hv;
                hv.load(r);
#pragma unroll 1
                for (int h = 0; h < 2; ++h) {
                    rw_static_for<4>([&](auto s_c) __attribute__((always_inline)) {
                        constexpr int s = decltype(s_c)::value;
                        run_sub(hv.template raw<s>(h != 0), 4 * h + s);
                    });
                }
            } else {
                rw_static_for<U::kSub>([&](auto s_c) __attribute__((always_inline)) {
                    constexpr int s = decltype(s_c)::value;
                    run_sub(rw_extract<QUANT>(r, s), s);
                });
            }
        }
        __syncthreads();
    }

    if (!wave_active) return;
    if constexpr (GU) {
        const int ff_blks = n_ff >> 5;
#pragma unroll
        for (int j = 0; j < BMR; ++j) {
            if (j < nv) {
                const float up_v = __shfl_down(acc[j], 32u);
                const double gd = static_cast<double>(acc[j]);
                const float sv = static_cast<float>(gd / (1.0 + exp(-gd)));
                const float v = (lane < 32 && valid) ? vega_fmul_rn(sv, up_v) : 0.0f;
                const float amax = subwave32_max(fabsf(v));
                const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const int8_t qv = q8_1_quant(v, d, amax);
                if (lane < 32) {
                    block_q8_1* dst = hq_scratch + static_cast<size_t>(e_lo + j) * ff_blks + rb;
                    dst->qs[lane] = qv;
                    if (lane == 0) store_f32_scale_to_q8_1(*dst, d);
                }
            }
        }
    } else {
        if (valid) {
#pragma unroll
            for (int j = 0; j < BMR; ++j) {
                if (j < nv) {
                    out[static_cast<size_t>(ent_idx[e_lo + j]) * n_embd + row] = acc[j];
                }
            }
        }
    }
}

template <int QUANT, bool GU, bool V3>
VegaStatus dispatch_i8rw_lds_bm(int bm, int sched, int max_tiles, int total_entries,
                                const uint64_t* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, const int32_t* tile_off,
                                const int32_t* ent_idx, const block_q8_1* A,
                                block_q8_1* hq_scratch, float* out,
                                int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off,
                                hipStream_t stream) noexcept {
    using U = RwUnit<QUANT>;
    const int K = GU ? n_embd : n_ff;
    const int n_out = GU ? n_ff : n_embd;
    const int n_sub = K >> 5;
    const bool bm_ok = (bm == 16) || (V3 && bm == 32);
    if (!bm_ok || (K % (32 * U::kSub)) != 0 || (row_bytes & 3u) != 0 || (up_or_down_off & 3u) != 0 ||
        max_tiles > 65535 ||
        static_cast<uint64_t>(total_entries) * static_cast<uint64_t>(n_sub) + static_cast<uint64_t>(U::kSub) >= (1ull << 24)) {
        return VEGA_ERR_UNSUPPORTED;
    }
    const int rows = GU ? 32 : 64;
    const int n_rb = (n_out + rows - 1) / rows;
    const int waves = kI8Nt / 64;
    const dim3 grid(static_cast<unsigned>((n_rb + waves - 1) / waves), static_cast<unsigned>(max_tiles));
    const dim3 block(kI8Nt);
    const size_t sm = rw_grid_lds_bytes<QUANT, V3>();
    if (bm == 16) {
        hipLaunchKernelGGL((i8rw_lds_wave64_kernel<QUANT, GU, 16, V3>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off, sched);
    } else if constexpr (V3) {
        hipLaunchKernelGGL((i8rw_lds_wave64_kernel<QUANT, GU, 32, true>), grid, block, sm, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out,
                           n_embd, n_ff, row_bytes, up_or_down_off, sched);
    }
    return status_from_hip(hipGetLastError());
}

/* M4 (V3 = false): bm 16. v3: bm 16 or 32. VEGA_ERR_UNSUPPORTED for anything else (caller falls back). */
template <bool GU, bool V3>
VegaStatus dispatch_i8rw_lds_quant(uint32_t qtype, int bm, int sched, int max_tiles, int total_entries,
                                   const uint64_t* grp_ptr, const int32_t* grp_start,
                                   const int32_t* n_groups, const int32_t* tile_off,
                                   const int32_t* ent_idx, const block_q8_1* A,
                                   block_q8_1* hq_scratch, float* out,
                                   int n_embd, int n_ff, size_t row_bytes, size_t up_or_down_off,
                                   hipStream_t stream) noexcept {
    switch (qtype) {
        case VEGA_QUANT_IQ2_S:   return dispatch_i8rw_lds_bm<VEGA_QUANT_IQ2_S, GU, V3>(bm, sched, max_tiles, total_entries, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ3_XXS: return dispatch_i8rw_lds_bm<VEGA_QUANT_IQ3_XXS, GU, V3>(bm, sched, max_tiles, total_entries, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ3_S:   return dispatch_i8rw_lds_bm<VEGA_QUANT_IQ3_S, GU, V3>(bm, sched, max_tiles, total_entries, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_IQ4_NL:  return dispatch_i8rw_lds_bm<VEGA_QUANT_IQ4_NL, GU, V3>(bm, sched, max_tiles, total_entries, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        case VEGA_QUANT_Q2_0:    return dispatch_i8rw_lds_bm<VEGA_QUANT_Q2_0, GU, V3>(bm, sched, max_tiles, total_entries, grp_ptr, grp_start, n_groups, tile_off, ent_idx, A, hq_scratch, out, n_embd, n_ff, row_bytes, up_or_down_off, stream);
        default:                 return VEGA_ERR_UNSUPPORTED;
    }
}

/* ============================================================================
 * Exact FP32-Scale Small-Batch MoE Prefill Kernels (n_tok <= 128, avg <= 2).
 *
 * Eliminates the 75-87.5% idle-lane penalty of `i8w2_wave64_kernel<BM=8>` on
 * short prompts (`short_50_ttft`) and cached suffix prefills (`cached_3800_restore`,
 * `n_tok = 8`), while keeping 100% identical FP32 `block_q8_1` scales and FP64
 * SiLU (`rel_l2 < 1e-5` vs `i8w2`, zero FP16 scale precision loss, 0 B spill!).
 * ============================================================================ */

template <int QUANT>
__device__ __forceinline__ float dot_unpacked_f32scale(const int (&q)[8], int m0, int m1,
                                                       float base, float minv,
                                                       const block_q8_1& x) noexcept {
    constexpr bool HAS_MIN = (QUANT == VEGA_QUANT_Q4_K || QUANT == VEGA_QUANT_Q5_K);
    constexpr bool SPLIT_SCALE = (QUANT == VEGA_QUANT_IQ2_S || QUANT == VEGA_QUANT_Q6_K);
    constexpr bool UNIT_SCALE = (QUANT == VEGA_QUANT_IQ4_NL || QUANT == VEGA_QUANT_Q2_0 || QUANT == VEGA_QUANT_Q8_0);
    const int* xq = reinterpret_cast<const int*>(x.qs);
    const float ad = load_f32_scale_from_q8_1(x);
    int scaled = 0;
    if constexpr (SPLIT_SCALE) {
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s0 = vega_sdot4(q[k], xq[k], s0);
#pragma unroll
        for (int k = 0; k < 4; ++k) s1 = vega_sdot4(q[4 + k], xq[4 + k], s1);
        scaled = __mul24(s0, m0) + __mul24(s1, m1);
    } else {
        int s = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) s = vega_sdot4(q[k], xq[k], s);
        scaled = UNIT_SCALE ? s : __mul24(s, m0);
    }
    float term = static_cast<float>(scaled) * (base * ad);
    if constexpr (HAS_MIN) {
        term = vega_fadd_rn(term, minv * (ad * static_cast<float>(sum_i8x32(xq))));
    }
    return term;
}

template <int QUANT_GU>
__global__ void __launch_bounds__(256)
moe_prefill_small_gu16_kernel(const uint64_t* __restrict__ grp_ptr,
                              const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ n_groups,
                              const int32_t* __restrict__ ent_tok,
                              const block_q8_1* __restrict__ xq,
                              block_q8_1* __restrict__ hq_scratch,
                              int n_embd, int n_ff, size_t gu_row_bytes, size_t up_off) {
    constexpr int kTokBatch = 4;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ uint8_t smem[];
    __shared__ float s_val[kTokBatch][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;     /* 0..15 */
    const int lane = tid & 15;   /* 0..15 */
    const int n_sub = n_embd >> 5;
    const int ff_blks = n_ff >> 5;
    const int row_base = static_cast<int>(blockIdx.x) * 32;

    const void* lds_grid = nullptr;
    const uint8_t* lds_signs = nullptr;
    const size_t grid_bytes = i8w2_grid_lds_bytes(QUANT_GU);

    if constexpr (QUANT_GU == VEGA_QUANT_IQ2_S) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        for (int i = tid; i < 1024; i += 256) sg[i] = iq2s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT_GU == VEGA_QUANT_IQ3_S) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        for (int i = tid; i < 512; i += 256) sg[i] = iq3s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT_GU == VEGA_QUANT_IQ3_XXS) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint32_t);
        sg[tid] = iq3xxs_grid[tid];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
    } else if constexpr (QUANT_GU == VEGA_QUANT_IQ2_XXS) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint64_t);
        sg[tid] = iq2xxs_grid[tid];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
    }

    block_q8_1* s_x = reinterpret_cast<block_q8_1*>(smem + grid_bytes);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    if constexpr (QUANT_GU == VEGA_QUANT_IQ2_S || QUANT_GU == VEGA_QUANT_IQ3_S ||
                  QUANT_GU == VEGA_QUANT_IQ3_XXS || QUANT_GU == VEGA_QUANT_IQ2_XXS) {
        __syncthreads();
    }

    for (int e = e_lo; e < e_hi; e += kTokBatch) {
        const int nv = min(kTokBatch, e_hi - e);
        for (int k = 0; k < nv; ++k) {
            const block_q8_1* x_row = xq + static_cast<size_t>(ent_tok[e + k]) * n_sub;
            for (int b = tid; b < n_sub; b += 256) {
                s_x[k * n_sub + b] = x_row[b];
            }
        }
        __syncthreads();

#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const int row = row_base + half * 16 + sw;
            float g_sum[kTokBatch] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_sum[kTokBatch] = {0.0f, 0.0f, 0.0f, 0.0f};

            if (row < n_ff) {
                {
                    const uint8_t* g_ptr = blob + static_cast<size_t>(row) * gu_row_bytes;
                    for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
                        int q[8];
                        int m0 = 1, m1 = 1;
                        float base = 0.0f, minv = 0.0f;
                        unpack_sub32_i8<QUANT_GU>(g_ptr, sub32, lds_grid, lds_signs, q, m0, m1, base, minv);
                        g_sum[0] = vega_fadd_rn(g_sum[0], dot_unpacked_f32scale<QUANT_GU>(q, m0, m1, base, minv, s_x[sub32]));
                        if (nv >= 2) g_sum[1] = vega_fadd_rn(g_sum[1], dot_unpacked_f32scale<QUANT_GU>(q, m0, m1, base, minv, s_x[n_sub + sub32]));
                        if (nv >= 3) g_sum[2] = vega_fadd_rn(g_sum[2], dot_unpacked_f32scale<QUANT_GU>(q, m0, m1, base, minv, s_x[2 * n_sub + sub32]));
                        if (nv >= 4) g_sum[3] = vega_fadd_rn(g_sum[3], dot_unpacked_f32scale<QUANT_GU>(q, m0, m1, base, minv, s_x[3 * n_sub + sub32]));
                    }
                }
                {
                    const uint8_t* u_ptr = blob + up_off + static_cast<size_t>(row) * gu_row_bytes;
                    for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
                        int q[8];
                        int m0 = 1, m1 = 1;
                        float base = 0.0f, minv = 0.0f;
                        unpack_sub32_i8<QUANT_GU>(u_ptr, sub32, lds_grid, lds_signs, q, m0, m1, base, minv);
                        u_sum[0] = vega_fadd_rn(u_sum[0], dot_unpacked_f32scale<QUANT_GU>(q, m0, m1, base, minv, s_x[sub32]));
                        if (nv >= 2) u_sum[1] = vega_fadd_rn(u_sum[1], dot_unpacked_f32scale<QUANT_GU>(q, m0, m1, base, minv, s_x[n_sub + sub32]));
                        if (nv >= 3) u_sum[2] = vega_fadd_rn(u_sum[2], dot_unpacked_f32scale<QUANT_GU>(q, m0, m1, base, minv, s_x[2 * n_sub + sub32]));
                        if (nv >= 4) u_sum[3] = vega_fadd_rn(u_sum[3], dot_unpacked_f32scale<QUANT_GU>(q, m0, m1, base, minv, s_x[3 * n_sub + sub32]));
                    }
                }
            }

#pragma unroll
            for (int k = 0; k < kTokBatch; ++k) {
                if (k < nv) {
                    const float gs = subwarp16_sum_pf(g_sum[k]);
                    const float us = subwarp16_sum_pf(u_sum[k]);
                    if (lane == 0) {
                        const double gd = static_cast<double>(gs);
                        const float silu_g = static_cast<float>(gd / (1.0 + exp(-gd)));
                        s_val[k][half * 16 + sw] = (row < n_ff) ? vega_fmul_rn(silu_g, us) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        const int sw32 = tid >> 5;
        const int lane32 = tid & 31;
        if (sw32 < nv) {
            const float v = s_val[sw32][lane32];
            const float amax = subwave32_max(fabsf(v));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const int8_t q = q8_1_quant(v, d, amax);
            block_q8_1* dst = hq_scratch + static_cast<size_t>(e + sw32) * ff_blks + blockIdx.x;
            dst->qs[lane32] = q;
            if (lane32 == 0) {
                store_f32_scale_to_q8_1(*dst, d);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
moe_prefill_small_down_lds4_iq4nl_kernel(const uint64_t* __restrict__ grp_ptr,
                                         const int32_t* __restrict__ grp_start,
                                         const int32_t* __restrict__ n_groups,
                                         const int32_t* __restrict__ ent_dst,
                                         const block_q8_1* __restrict__ hq_scratch,
                                         float* __restrict__ out,
                                         int n_embd, int n_ff, size_t down_row_bytes, size_t down_off) {
    constexpr int kTokBatch = 4;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ block_q8_1 s_hq[];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 2;
    const int lane = tid & 3;
    const int row = static_cast<int>(blockIdx.x) * 64 + sw;
    const int ff_blks = n_ff >> 5;
    const uint8_t* down_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const uint8_t* row_ptr = (row < n_embd) ? (down_base + static_cast<size_t>(row) * down_row_bytes) : nullptr;
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    for (int e = e_lo; e < e_hi; e += kTokBatch) {
        const int nv = min(kTokBatch, e_hi - e);
        const int total_h = nv * ff_blks;
        for (int idx = tid; idx < total_h; idx += 256) {
            const int k = idx / ff_blks;
            const int b = idx - k * ff_blks;
            s_hq[idx] = hq_scratch[static_cast<size_t>(e + k) * ff_blks + b];
        }
        __syncthreads();

        float acc[kTokBatch] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row_ptr != nullptr) {
            for (int b = lane; b < ff_blks; b += 4) {
                const block_iq4_nl* wb = reinterpret_cast<const block_iq4_nl*>(row_ptr) + b;
                const float dw = __half2float(wb->d);
                int w0[4], w1[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int2 v = iq4_table_lookup_gfx906(load_int_b2(wb->qs, k), kvalues_iq4nl);
                    w0[k] = v.x;
                    w1[k] = v.y;
                }
#pragma unroll
                for (int tk = 0; tk < kTokBatch; ++tk) {
                    if (tk < nv) {
                        const block_q8_1& x = s_hq[tk * ff_blks + b];
                        const int* xq = reinterpret_cast<const int*>(x.qs);
                        const float dx = load_f32_scale_from_q8_1(x);
                        int sumi = 0;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sumi = vega_sdot4(w0[k], xq[k], sumi);
                            sumi = vega_sdot4(w1[k], xq[4 + k], sumi);
                        }
                        acc[tk] = vega_fadd_rn(acc[tk], static_cast<float>(sumi) * (dw * dx));
                    }
                }
            }
        }
#pragma unroll
        for (int tk = 0; tk < kTokBatch; ++tk) {
            if (tk < nv) {
                const float s = subwarp4_sum_pf(acc[tk]);
                if (lane == 0 && row < n_embd) {
                    out[static_cast<size_t>(ent_dst[e + tk]) * n_embd + row] = s;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
moe_prefill_small_down_lds2_q20_kernel(const uint64_t* __restrict__ grp_ptr,
                                       const int32_t* __restrict__ grp_start,
                                       const int32_t* __restrict__ n_groups,
                                       const int32_t* __restrict__ ent_dst,
                                       const block_q8_1* __restrict__ hq_scratch,
                                       float* __restrict__ out,
                                       int n_embd, int n_ff, size_t down_row_bytes, size_t down_off) {
    constexpr int kTokBatch = 4;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ block_q8_1 s_hq[];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 1;
    const int lane = tid & 1;
    const int row = static_cast<int>(blockIdx.x) * 128 + sw;
    const int ff_blks32 = n_ff >> 5;
    const int ff_blks64 = n_ff >> 6;
    const uint8_t* down_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const block_q2_0* row_ptr = (row < n_embd)
                                    ? reinterpret_cast<const block_q2_0*>(down_base + static_cast<size_t>(row) * down_row_bytes)
                                    : nullptr;
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    for (int e = e_lo; e < e_hi; e += kTokBatch) {
        const int nv = min(kTokBatch, e_hi - e);
        const int total_h = nv * ff_blks32;
        for (int idx = tid; idx < total_h; idx += 256) {
            const int k = idx / ff_blks32;
            const int b = idx - k * ff_blks32;
            s_hq[idx] = hq_scratch[static_cast<size_t>(e + k) * ff_blks32 + b];
        }
        __syncthreads();

        float acc[kTokBatch] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row_ptr != nullptr) {
            for (int b64 = lane; b64 < ff_blks64; b64 += 2) {
                const block_q2_0* wb = row_ptr + b64;
                const float dw = __half2float(wb->d);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t w0 = static_cast<uint32_t>(load_int_b2(wb->qs + 8 * half, 0));
                    const uint32_t w1 = static_cast<uint32_t>(load_int_b2(wb->qs + 8 * half, 1));
                    int q[8];
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const uint32_t c = (((h < 2) ? w0 : w1) >> (16 * (h & 1))) & 0xFFFFu;
                        const uint32_t qe = vega_byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777u);
                        const uint32_t qo = vega_byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777u);
                        q[2 * h]     = static_cast<int>(vega_byte_perm(qe, qo, 0x5140u));
                        q[2 * h + 1] = static_cast<int>(vega_byte_perm(qe, qo, 0x7362u));
                    }
#pragma unroll
                    for (int tk = 0; tk < kTokBatch; ++tk) {
                        if (tk < nv) {
                            const block_q8_1& x = s_hq[tk * ff_blks32 + 2 * b64 + half];
                            const int* xq = reinterpret_cast<const int*>(x.qs);
                            const float dx = load_f32_scale_from_q8_1(x);
                            int sumi = 0;
#pragma unroll
                            for (int k = 0; k < 8; ++k) sumi = vega_sdot4(q[k], xq[k], sumi);
                            acc[tk] = vega_fadd_rn(acc[tk], static_cast<float>(sumi) * (dw * dx));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int tk = 0; tk < kTokBatch; ++tk) {
            if (tk < nv) {
                const float s = subwarp2_sum_pf(acc[tk]);
                if (lane == 0 && row < n_embd) {
                    out[static_cast<size_t>(ent_dst[e + tk]) * n_embd + row] = s;
                }
            }
        }
        __syncthreads();
    }
}

template <int QUANT_D>
__global__ void __launch_bounds__(256)
moe_prefill_small_down_generic16_kernel(const uint64_t* __restrict__ grp_ptr,
                                        const int32_t* __restrict__ grp_start,
                                        const int32_t* __restrict__ n_groups,
                                        const int32_t* __restrict__ ent_dst,
                                        const block_q8_1* __restrict__ hq_scratch,
                                        float* __restrict__ out,
                                        int n_embd, int n_ff, size_t down_row_bytes, size_t down_off) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ uint8_t smem[];
    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * 16 + sw;
    const int ff_blks = n_ff >> 5;

    const void* lds_grid = nullptr;
    const uint8_t* lds_signs = nullptr;
    const size_t grid_bytes = i8w2_grid_lds_bytes(QUANT_D);
    if constexpr (QUANT_D == VEGA_QUANT_IQ2_S) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        for (int i = tid; i < 1024; i += 256) sg[i] = iq2s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT_D == VEGA_QUANT_IQ3_S) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        for (int i = tid; i < 512; i += 256) sg[i] = iq3s_grid[i];
        lds_grid = sg;
    } else if constexpr (QUANT_D == VEGA_QUANT_IQ3_XXS) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint32_t);
        sg[tid] = iq3xxs_grid[tid];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
    } else if constexpr (QUANT_D == VEGA_QUANT_IQ2_XXS) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint64_t);
        sg[tid] = iq2xxs_grid[tid];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
    }
    block_q8_1* s_hq = reinterpret_cast<block_q8_1*>(smem + grid_bytes);

    const uint8_t* down_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const uint8_t* row_ptr = (row < n_embd) ? (down_base + static_cast<size_t>(row) * down_row_bytes) : nullptr;
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    for (int e = e_lo; e < e_hi; ++e) {
        const block_q8_1* h_src = hq_scratch + static_cast<size_t>(e) * ff_blks;
        for (int b = tid; b < ff_blks; b += 256) {
            s_hq[b] = h_src[b];
        }
        __syncthreads();

        float acc = 0.0f;
        if (row_ptr != nullptr) {
            for (int b = lane; b < ff_blks; b += 16) {
                int q[8];
                int m0 = 1, m1 = 1;
                float base = 0.0f, minv = 0.0f;
                unpack_sub32_i8<QUANT_D>(row_ptr, b, lds_grid, lds_signs, q, m0, m1, base, minv);
                acc = vega_fadd_rn(acc, dot_unpacked_f32scale<QUANT_D>(q, m0, m1, base, minv, s_hq[b]));
            }
        }
        acc = subwarp16_sum_pf(acc);
        if (lane == 0 && row < n_embd) {
            out[static_cast<size_t>(ent_dst[e]) * n_embd + row] = acc;
        }
        __syncthreads();
    }
}

template <int QUANT_GU>
VegaStatus dispatch_small_gu(const uint64_t* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                             const int32_t* ent_tok, const block_q8_1* xq, block_q8_1* hq_scratch,
                             int n_embd, int n_ff, size_t gu_row_bytes, size_t up_off,
                             int max_groups, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>((n_ff + 31) / 32), static_cast<unsigned>(max_groups));
    const size_t lds = i8w2_grid_lds_bytes(QUANT_GU) + 4u * static_cast<size_t>(n_embd >> 5) * sizeof(block_q8_1);
    hipLaunchKernelGGL((moe_prefill_small_gu16_kernel<QUANT_GU>), grid, dim3(256), lds, stream,
                       grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch,
                       n_embd, n_ff, gu_row_bytes, up_off);
    return status_from_hip(hipGetLastError());
}

template <int QUANT_D>
VegaStatus dispatch_small_down_generic(const uint64_t* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                       const int32_t* ent_dst, const block_q8_1* hq_scratch, float* out,
                                       int n_embd, int n_ff, size_t down_row_bytes, size_t down_off,
                                       int max_groups, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
    const size_t lds = i8w2_grid_lds_bytes(QUANT_D) + static_cast<size_t>(n_ff >> 5) * sizeof(block_q8_1);
    hipLaunchKernelGGL((moe_prefill_small_down_generic16_kernel<QUANT_D>), grid, dim3(256), lds, stream,
                       grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                       n_embd, n_ff, down_row_bytes, down_off);
    return status_from_hip(hipGetLastError());
}

} /* anonymous namespace */

VegaStatus launch_moe_prefill_small_f32scale(uint32_t gu_type, uint32_t down_type,
                                             const uint64_t* grp_ptr, const int32_t* grp_start,
                                             const int32_t* n_groups, const int32_t* ent_tok,
                                             const int32_t* ent_dst, const block_q8_1* xq_f32scale,
                                             block_q8_1* hq_scratch, float* out, int max_groups,
                                             int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                             size_t up_off, size_t down_off, hipStream_t stream) noexcept {
    if (max_groups <= 0) return VEGA_OK;
    if (grp_ptr == nullptr || grp_start == nullptr || n_groups == nullptr ||
        ent_tok == nullptr || ent_dst == nullptr || xq_f32scale == nullptr ||
        hq_scratch == nullptr || out == nullptr || n_embd <= 0 || n_ff <= 0 ||
        (n_embd & 31) != 0 || (n_ff & 31) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }

    VegaStatus st = VEGA_ERR_UNSUPPORTED;
    switch (gu_type) {
        case VEGA_QUANT_IQ3_S:   st = dispatch_small_gu<VEGA_QUANT_IQ3_S>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ3_XXS: st = dispatch_small_gu<VEGA_QUANT_IQ3_XXS>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ2_S:   st = dispatch_small_gu<VEGA_QUANT_IQ2_S>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ2_XXS: st = dispatch_small_gu<VEGA_QUANT_IQ2_XXS>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ4_XS:  st = dispatch_small_gu<VEGA_QUANT_IQ4_XS>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ4_NL:  st = dispatch_small_gu<VEGA_QUANT_IQ4_NL>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q2_0:    st = dispatch_small_gu<VEGA_QUANT_Q2_0>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q4_K:    st = dispatch_small_gu<VEGA_QUANT_Q4_K>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q5_K:    st = dispatch_small_gu<VEGA_QUANT_Q5_K>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q6_K:    st = dispatch_small_gu<VEGA_QUANT_Q6_K>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q8_0:    st = dispatch_small_gu<VEGA_QUANT_Q8_0>(grp_ptr, grp_start, n_groups, ent_tok, xq_f32scale, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        default: return VEGA_ERR_UNSUPPORTED;
    }
    if (st != VEGA_OK) return st;

    const size_t lds_quad = 4u * static_cast<size_t>(n_ff >> 5) * sizeof(block_q8_1);
    switch (down_type) {
        case VEGA_QUANT_IQ4_NL: {
            const dim3 grid(static_cast<unsigned>((n_embd + 63) / 64), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL(moe_prefill_small_down_lds4_iq4nl_kernel, grid, dim3(256), lds_quad, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        case VEGA_QUANT_Q2_0: {
            if ((n_ff & 63) == 0) {
                const dim3 grid(static_cast<unsigned>((n_embd + 127) / 128), static_cast<unsigned>(max_groups));
                hipLaunchKernelGGL(moe_prefill_small_down_lds2_q20_kernel, grid, dim3(256), lds_quad, stream,
                                   grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                                   n_embd, n_ff, down_row_bytes, down_off);
                return status_from_hip(hipGetLastError());
            }
            return dispatch_small_down_generic<VEGA_QUANT_Q2_0>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        }
        case VEGA_QUANT_IQ3_S:   return dispatch_small_down_generic<VEGA_QUANT_IQ3_S>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        case VEGA_QUANT_IQ3_XXS: return dispatch_small_down_generic<VEGA_QUANT_IQ3_XXS>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        case VEGA_QUANT_IQ2_S:   return dispatch_small_down_generic<VEGA_QUANT_IQ2_S>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        case VEGA_QUANT_IQ2_XXS: return dispatch_small_down_generic<VEGA_QUANT_IQ2_XXS>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        case VEGA_QUANT_IQ4_XS:  return dispatch_small_down_generic<VEGA_QUANT_IQ4_XS>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        case VEGA_QUANT_Q4_K:    return dispatch_small_down_generic<VEGA_QUANT_Q4_K>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        case VEGA_QUANT_Q5_K:    return dispatch_small_down_generic<VEGA_QUANT_Q5_K>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        case VEGA_QUANT_Q6_K:    return dispatch_small_down_generic<VEGA_QUANT_Q6_K>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        case VEGA_QUANT_Q8_0:    return dispatch_small_down_generic<VEGA_QUANT_Q8_0>(grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out, n_embd, n_ff, down_row_bytes, down_off, max_groups, stream);
        default: return VEGA_ERR_UNSUPPORTED;
    }
}

int moe_prefill_impl_default() noexcept {
    static const int impl = []() {
        const char* v = std::getenv("VEGART_MOE_PF_IMPL");
        /* Default: auto = v3 (10), bitwise identical to legacy. Any of 0..11 forces that schedule
         * (0 legacy i8w2, 7 the M4 auto policy, 8 i8rw_lds bm 16, 9 v3 i8rw_lds bm 32). */
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) return kMoePfImplAuto;
        const int x = std::atoi(v);
        return (x >= 0 && x <= kMoePfImplMax) ? x : kMoePfImplAuto;
    }();
    return impl;
}

static int moe_prefill_v3_max_avg() noexcept {
    static const int v = []() {
        const char* e = std::getenv("VEGART_MOE_PF_V3_MAX_AVG");
        const int x = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
        return (x >= 9) ? x : kMoePfV3MaxAvg;
    }();
    return v;
}

VegaStatus launch_moe_prefill_i8w2(uint32_t gu_type, uint32_t down_type,
                                   const uint64_t* grp_ptr, const int32_t* grp_start,
                                   const int32_t* n_groups, const int32_t* ent_tok,
                                   const int32_t* ent_dst, const block_q8_1* xq_f32scale,
                                   block_q8_1* hq_scratch, float* out,
                                   int32_t* tile_off_scratch, int total_entries, int max_groups,
                                   int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                   size_t up_off, size_t down_off, hipStream_t stream) noexcept {
    return launch_moe_prefill_i8w2_impl(moe_prefill_impl_default(), gu_type, down_type, grp_ptr, grp_start,
                                        n_groups, ent_tok, ent_dst, xq_f32scale, hq_scratch, out,
                                        tile_off_scratch, total_entries, max_groups, n_embd, n_ff,
                                        gu_row_bytes, down_row_bytes, up_off, down_off, stream);
}

VegaStatus launch_moe_prefill_i8w2_impl(int impl, uint32_t gu_type, uint32_t down_type,
                                        const uint64_t* grp_ptr, const int32_t* grp_start,
                                        const int32_t* n_groups, const int32_t* ent_tok,
                                        const int32_t* ent_dst, const block_q8_1* xq_f32scale,
                                        block_q8_1* hq_scratch, float* out,
                                        int32_t* tile_off_scratch, int total_entries, int max_groups,
                                        int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                        size_t up_off, size_t down_off, hipStream_t stream) noexcept {
    if (total_entries <= 0 || max_groups <= 0) return VEGA_OK;
    if (grp_ptr == nullptr || grp_start == nullptr || n_groups == nullptr ||
        ent_tok == nullptr || ent_dst == nullptr || xq_f32scale == nullptr ||
        hq_scratch == nullptr || out == nullptr || tile_off_scratch == nullptr ||
        n_embd <= 0 || n_ff <= 0 || (n_embd & 31) != 0 || (n_ff & 31) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }

    const int avg = total_entries / max(1, max_groups);
    static const bool disable_small = []() {
        const char* v = std::getenv("VEGART_DISABLE_SMALL_MOE_PF");
        return v != nullptr && v[0] == '1';
    }();
    /* M16: a coalesced prefill sweep takes the path its members' solo sweeps (`class_tokens` each) take; the
     * small-batch kernels compute every routed entry independently of the others (in batches of 4), so they
     * serve a whole coalesced sweep bitwise identically. */
    int dec_entries = total_entries;
    int dec_groups = max_groups;
    const PrefillRowSegments& rows = prefill_row_segments();
    if (rows.class_tokens > 0 && rows.total > 0 && total_entries % rows.total == 0) {
        dec_entries = rows.class_tokens * (total_entries / rows.total);
        dec_groups = min(max_groups, dec_entries);
    }
    const int dec_avg = dec_entries / max(1, dec_groups);
    /* Exact FP32-scale small-batch fast path for short/suffix prefills (`n_tok <= 128`):
     * avoids 75-87.5% idle lanes in `i8w2<BM=8>` while keeping identical FP32 scales & FP64 SiLU! */
    if (!disable_small && dec_entries <= 1280 && dec_avg <= 2 && n_embd <= 8192 && n_ff <= 8192) {
        return launch_moe_prefill_small_f32scale(
            gu_type, down_type, grp_ptr, grp_start, n_groups, ent_tok, ent_dst, xq_f32scale,
            hq_scratch, out, max_groups, n_embd, n_ff, gu_row_bytes, down_row_bytes, up_off, down_off, stream);
    }

    /* Schedules (every one bitwise identical to legacy i8w2 = 0; formats or shapes without a
     * specialisation fall back cleanly):
     *   1 / 2 / 3  pipelined i8w2p for gate/up + down / gate/up / down
     *   4 / 5 / 6  register-weight i8rw for gate/up + down / gate/up / down
     *   7          M4 auto: i8rw at bm 8; i8rw_lds bm 16 up to avg 24 (not IQ4_XS gate/up); above,
     *              bm 32 with i8rw down (+ IQ2_S gate/up, else i8w2), and i8w2 bm 64 past avg 32
     *   8          i8rw_lds bm 16 wherever supported (M4 decode)
     *   9          v3 i8rw_lds bm 32 wherever supported, expert-clustered schedule
     *   10 (auto)  v3 i8rw_lds bm 16 for avg 9 up to below moe_prefill_v3_max_avg(), 11 elsewhere
     *              (MI50, clang 17: v3 bm 16 is 2-3% faster than M4 bm 16 at avg 10-20, while v3
     *              bm 32 is 17-20% slower than M4 bm 16 at avg 15-20, so auto never picks bm 32)
     *   11         7's kernels and tile sizes on the expert-clustered schedule (isolates that lever)
     * avg (routed entries per expert group) picks the tile size BM. */
    bool rw_gu = (impl == 4 || impl == 5 || impl == 8);
    bool rw_down = (impl == 4 || impl == 6 || impl == 8);
    bool lds_gu = (impl == 8);
    bool lds_down = (impl == 8);
    const bool pf_gu = (impl == 1 || impl == 2);
    const bool pf_down = (impl == 1 || impl == 3);
    bool v3 = false;
    int sched = kRwSchedM4;

    int bm = (avg <= 8) ? 8 : (avg <= 16 ? 16 : (avg <= 32 ? 32 : 64));
    const bool v3_band = (impl == 10) && avg > 8 && avg < moe_prefill_v3_max_avg();
    if ((impl == 7 || impl == 11 || (impl == 10 && !v3_band)) && bm <= 32) {
        /* M4: `i8rw_lds<BM=16>` (cooperative LDS activation broadcast + coalesced int4 superblock loads,
         * branchless nv==16 fast path) outperforms `i8rw<16>` by up to 8% and `bm=32` by 16-45% through
         * `n_tok = 1024` (`avg = 20 <= 24`) for IQ2_S/IQ3_XXS/IQ3_S, while IQ4_XS keeps `bm=32`. */
        if (avg <= 24 && gu_type != VEGA_QUANT_IQ4_XS) {
            bm = (avg <= 8) ? 8 : 16;
            rw_gu = true;
            rw_down = true;
            lds_gu = (bm == 16);
            lds_down = (bm == 16);
        } else {
            rw_gu = (bm <= 16) || (gu_type == VEGA_QUANT_IQ2_S);
            rw_down = true;
            lds_gu = (bm == 16);
            lds_down = (bm == 16);
        }
    }
    if (impl == 10 || impl == 11) sched = kRwSchedCluster;
    if (impl == 8) bm = 16;
    if (impl == 9) {
        bm = 32;
        rw_gu = rw_down = lds_gu = lds_down = true;
        v3 = true;
        sched = kRwSchedCluster;
    }
    if (v3_band) {
        /* IQ4_XS gate/up has no i8rw_lds decode and falls back to i8rw bm 16, as in M4. */
        bm = 16;
        rw_gu = rw_down = lds_gu = lds_down = true;
        v3 = true;
    }
    if (rw_gu || rw_down) bm = min(bm, 32);
    const bool lds_bm_ok = (bm == 16) || (v3 && bm == 32);

    /* Safe upper bound on tile count across at most `max_groups` non-empty groups summing to `total_entries`. */
    const int max_tiles = min(total_entries, (total_entries + max_groups * (bm - 1)) / bm);

    hipLaunchKernelGGL(i8_tiles_kernel, dim3(1), dim3(256), 0, stream,
                       grp_start, n_groups, bm, tile_off_scratch);
    VegaStatus st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    st = VEGA_ERR_UNSUPPORTED;
    if (lds_gu && lds_bm_ok) {
        st = v3 ? dispatch_i8rw_lds_quant<true, true>(gu_type, bm, sched, max_tiles, total_entries, grp_ptr, grp_start,
                                                      n_groups, tile_off_scratch, ent_tok, xq_f32scale, hq_scratch, out,
                                                      n_embd, n_ff, gu_row_bytes, up_off, stream)
                : dispatch_i8rw_lds_quant<true, false>(gu_type, bm, sched, max_tiles, total_entries, grp_ptr, grp_start,
                                                       n_groups, tile_off_scratch, ent_tok, xq_f32scale, hq_scratch, out,
                                                       n_embd, n_ff, gu_row_bytes, up_off, stream);
    }
    if (st == VEGA_ERR_UNSUPPORTED) {
        st = rw_gu ? dispatch_i8rw_quant<true>(gu_type, bm, sched, max_tiles, grp_ptr, grp_start, n_groups,
                                               tile_off_scratch, ent_tok, xq_f32scale, hq_scratch, out,
                                               n_embd, n_ff, gu_row_bytes, up_off, stream)
           : pf_gu ? dispatch_i8w2p_quant<true>(gu_type, bm, max_tiles, grp_ptr, grp_start, n_groups,
                                                tile_off_scratch, ent_tok, xq_f32scale, hq_scratch, out,
                                                n_embd, n_ff, gu_row_bytes, up_off, stream)
                   : VEGA_ERR_UNSUPPORTED;
    }
    if (st == VEGA_ERR_UNSUPPORTED) {
        st = dispatch_i8w2_quant<true>(gu_type, bm, max_tiles, grp_ptr, grp_start, n_groups,
                                       tile_off_scratch, ent_tok, xq_f32scale, hq_scratch, out,
                                       n_embd, n_ff, gu_row_bytes, up_off, stream);
    }
    if (st != VEGA_OK) return st;

    st = VEGA_ERR_UNSUPPORTED;
    if (lds_down && lds_bm_ok) {
        st = v3 ? dispatch_i8rw_lds_quant<false, true>(down_type, bm, sched, max_tiles, total_entries, grp_ptr, grp_start,
                                                       n_groups, tile_off_scratch, ent_dst, hq_scratch, hq_scratch, out,
                                                       n_embd, n_ff, down_row_bytes, down_off, stream)
                : dispatch_i8rw_lds_quant<false, false>(down_type, bm, sched, max_tiles, total_entries, grp_ptr, grp_start,
                                                        n_groups, tile_off_scratch, ent_dst, hq_scratch, hq_scratch, out,
                                                        n_embd, n_ff, down_row_bytes, down_off, stream);
    }
    if (st == VEGA_ERR_UNSUPPORTED) {
        st = rw_down ? dispatch_i8rw_quant<false>(down_type, bm, sched, max_tiles, grp_ptr, grp_start, n_groups,
                                                  tile_off_scratch, ent_dst, hq_scratch, hq_scratch, out,
                                                  n_embd, n_ff, down_row_bytes, down_off, stream)
           : pf_down ? dispatch_i8w2p_quant<false>(down_type, bm, max_tiles, grp_ptr, grp_start, n_groups,
                                                   tile_off_scratch, ent_dst, hq_scratch, hq_scratch, out,
                                                   n_embd, n_ff, down_row_bytes, down_off, stream)
                     : VEGA_ERR_UNSUPPORTED;
    }
    if (st == VEGA_ERR_UNSUPPORTED) {
        st = dispatch_i8w2_quant<false>(down_type, bm, max_tiles, grp_ptr, grp_start, n_groups,
                                        tile_off_scratch, ent_dst, hq_scratch, hq_scratch, out,
                                        n_embd, n_ff, down_row_bytes, down_off, stream);
    }
    return st;
}

} /* namespace vegart::kernels */
