/*
 * VegaRT Pure gfx906 Wave64 Quantized Matrix-Vector / Small-Batch (MMVQ) Kernels.
 *
 * High-occupancy sub-warp design (`0%` idle lanes across `n_in ∈ {640, 2560, 6144}`,
 * single weight sweep up to `NCOLS = 16`, 4x lower LDS -> 6-8 CTAs/CU):
 *   - 16-lane sub-warp K-tiled MMVQ (`16` output rows/CTA, `s_x[NCOLS][16]`, 4.6-9.2 KiB LDS)
 *     for `Q8_0`, `Q4_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` using `v_dot4_i32_i8`,
 *     aligned `int4` loads on 16B-aligned K-quants (`Q4_K`/`Q5_K`) & `SoA Q8_0`, and `v_perm_b32`.
 *   - 4-lane sub-warp LDS-resident `SoA Q8_0` MMVQ (`64` rows/CTA, `0%` idle lanes on `n_in=640`).
 *   - 16-lane sub-warp Planar `Q6_K` MMVQ (dense LM head + indexed DFlash2 head, `NCOLS <= 16`).
 *   - 16-lane sub-warp Fused `Q6_K` [K; V] pair MMVQ (`NCOLS <= 16`).
 *
 * Zero fast-math, zero scratch spills, wave64 native.
 */
#include "vegart_kernels_internal.cuh"
#include "iq_tables.cuh"
#include "wave64.cuh"

namespace vegart::kernels {

namespace {

constexpr int kMmvqSw16RowsPerBlock = 16; /* 256 threads = 16 sub-warps of 16 lanes */

__device__ __forceinline__ float mmvq_subwarp16_sum(float v) noexcept {
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x201F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x101F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x081F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

__device__ __forceinline__ float mmvq_subwarp4_sum(float v) noexcept {
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x081F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

__device__ __forceinline__ void decode_k_scale_min(int is, const uint8_t* scales, int& sc, int& m) noexcept {
    if (is < 4) {
        sc = static_cast<int>(scales[is] & 63u);
        m = static_cast<int>(scales[is + 4] & 63u);
    } else {
        sc = static_cast<int>((scales[is + 4] & 0x0Fu) | ((scales[is - 4] >> 6) << 4));
        m = static_cast<int>((scales[is + 4] >> 4) | ((scales[is] >> 6) << 4));
    }
}

/*
 * Unpack one 32-element quantized weight sub-block ONCE into 8 packed int8x4 words + scales,
 * so multi-column `NCOLS > 1` tiles load & dequantize weights 1x instead of NCOLS times.
 * Uses 128-bit/64-bit aligned loads on `Q4_K` (144 B), `Q5_K` (176 B), and `IQ4_XS` (136 B).
 */
template <int QUANT>
__device__ __forceinline__ void unpack_subblock32(const void* row_ptr, int sub32,
                                                  int (&w)[8], int& sc0, int& sc1,
                                                  float& dw, float& mw) noexcept {
    sc0 = 1;
    sc1 = 1;
    mw = 0.0f;
    if constexpr (QUANT == VEGA_QUANT_Q8_0) {
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + sub32;
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = load_int_b2(blk->qs, k);
        dw = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_0) {
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(row_ptr) + sub32;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int packed = load_int_b2(blk->qs, k);
            w[k]     = packed & 0x0F0F0F0F;
            w[4 + k] = (packed >> 4) & 0x0F0F0F0F;
        }
        dw = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_NL) {
        const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr) + sub32;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = iq4_table_lookup_gfx906(load_int_b2(blk->qs, k), kvalues_iq4nl);
            w[k]     = v.x;
            w[4 + k] = v.y;
        }
        dw = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_K) {
        /* sizeof(block_q4_K) == 144 B (16B aligned), qs at offset 16 -> 16B aligned int4 loads! */
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const int pair = is >> 1;
        const int hi_nib = is & 1;
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + sb;
        const int4* qs4 = reinterpret_cast<const int4*>(blk->qs + 32 * pair);
        const int4 q0 = qs4[0];
        const int4 q1 = qs4[1];
        const int sh = hi_nib ? 4 : 0;
        w[0] = (q0.x >> sh) & 0x0F0F0F0F;
        w[1] = (q0.y >> sh) & 0x0F0F0F0F;
        w[2] = (q0.z >> sh) & 0x0F0F0F0F;
        w[3] = (q0.w >> sh) & 0x0F0F0F0F;
        w[4] = (q1.x >> sh) & 0x0F0F0F0F;
        w[5] = (q1.y >> sh) & 0x0F0F0F0F;
        w[6] = (q1.z >> sh) & 0x0F0F0F0F;
        w[7] = (q1.w >> sh) & 0x0F0F0F0F;
        int sc = 0, m = 0;
        decode_k_scale_min(is, blk->scales, sc, m);
        const float2 dm = __half22float2(blk->dm);
        sc0 = sc;
        dw = dm.x;
        mw = dm.y * static_cast<float>(m);
    } else if constexpr (QUANT == VEGA_QUANT_Q5_K) {
        /* sizeof(block_q5_K) == 176 B (16B aligned), qh at offset 16 & qs at offset 48 -> 16B int4! */
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const int pair = is >> 1;
        const int hi_nib = is & 1;
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr) + sb;
        const int4* qs4 = reinterpret_cast<const int4*>(blk->qs + 32 * pair);
        const int4* qh4 = reinterpret_cast<const int4*>(blk->qh);
        const int4 q0 = qs4[0], q1 = qs4[1];
        const int4 h0 = qh4[0], h1 = qh4[1];
        const int sh = hi_nib ? 4 : 0;
        w[0] = ((q0.x >> sh) & 0x0F0F0F0F) | (((h0.x >> is) & 0x01010101) << 4);
        w[1] = ((q0.y >> sh) & 0x0F0F0F0F) | (((h0.y >> is) & 0x01010101) << 4);
        w[2] = ((q0.z >> sh) & 0x0F0F0F0F) | (((h0.z >> is) & 0x01010101) << 4);
        w[3] = ((q0.w >> sh) & 0x0F0F0F0F) | (((h0.w >> is) & 0x01010101) << 4);
        w[4] = ((q1.x >> sh) & 0x0F0F0F0F) | (((h1.x >> is) & 0x01010101) << 4);
        w[5] = ((q1.y >> sh) & 0x0F0F0F0F) | (((h1.y >> is) & 0x01010101) << 4);
        w[6] = ((q1.z >> sh) & 0x0F0F0F0F) | (((h1.z >> is) & 0x01010101) << 4);
        w[7] = ((q1.w >> sh) & 0x0F0F0F0F) | (((h1.w >> is) & 0x01010101) << 4);
        int sc = 0, m = 0;
        decode_k_scale_min(is, blk->scales, sc, m);
        const float2 dm = __half22float2(blk->dm);
        sc0 = sc;
        dw = dm.x;
        mw = dm.y * static_cast<float>(m);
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
            w[k] = vega_sub32_bytes(lo | hi);
        }
        sc0 = static_cast<int>(blk->scales[8 * half_idx + 2 * k4]);
        sc1 = static_cast<int>(blk->scales[8 * half_idx + 2 * k4 + 1]);
        dw = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_XS) {
        /* sizeof(block_iq4_xs) == 136 B (8B aligned), qs at offset 8 -> 8B aligned int2 loads! */
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr) + sb;
        const int2* qs2 = reinterpret_cast<const int2*>(blk->qs + 16 * is);
        const int2 q0 = qs2[0];
        const int2 q1 = qs2[1];
        const int2 v0 = iq4_table_lookup_gfx906(q0.x, kvalues_iq4nl);
        const int2 v1 = iq4_table_lookup_gfx906(q0.y, kvalues_iq4nl);
        const int2 v2 = iq4_table_lookup_gfx906(q1.x, kvalues_iq4nl);
        const int2 v3 = iq4_table_lookup_gfx906(q1.y, kvalues_iq4nl);
        w[0] = v0.x; w[4] = v0.y;
        w[1] = v1.x; w[5] = v1.y;
        w[2] = v2.x; w[6] = v2.y;
        w[3] = v3.x; w[7] = v3.y;
        const int ls = static_cast<int>(((blk->scales_l[is >> 1] >> (4 * (is & 1))) & 0x0Fu)
                                      | (((blk->scales_h >> (2 * is)) & 3u) << 4));
        dw = __half2float(blk->d) * static_cast<float>(ls - 32);
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = 0;
        dw = 0.0f;
    }
}

template <int QUANT>
__device__ __forceinline__ float dot_unpacked_sub32_v4(const int (&w)[8], int sc0, int sc1,
                                                       float dw, float mw,
                                                       int4 x0, int4 x1, float2 xds) noexcept {
    if constexpr (QUANT == VEGA_QUANT_Q6_K) {
        int s0 = 0, s1 = 0;
        s0 = vega_sdot4(w[0], x0.x, s0); s0 = vega_sdot4(w[1], x0.y, s0);
        s0 = vega_sdot4(w[2], x0.z, s0); s0 = vega_sdot4(w[3], x0.w, s0);
        s1 = vega_sdot4(w[4], x1.x, s1); s1 = vega_sdot4(w[5], x1.y, s1);
        s1 = vega_sdot4(w[6], x1.z, s1); s1 = vega_sdot4(w[7], x1.w, s1);
        const int scaled = __mul24(s0, sc0) + __mul24(s1, sc1);
        return static_cast<float>(scaled) * (dw * xds.x);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_0) {
        int sumi = 0;
        sumi = vega_sdot4(w[0], x0.x, sumi); sumi = vega_sdot4(w[4], x1.x, sumi);
        sumi = vega_sdot4(w[1], x0.y, sumi); sumi = vega_sdot4(w[5], x1.y, sumi);
        sumi = vega_sdot4(w[2], x0.z, sumi); sumi = vega_sdot4(w[6], x1.z, sumi);
        sumi = vega_sdot4(w[3], x0.w, sumi); sumi = vega_sdot4(w[7], x1.w, sumi);
        return dw * (xds.x * static_cast<float>(sumi) - 8.0f * xds.y);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_K || QUANT == VEGA_QUANT_Q5_K) {
        int sumi = 0;
        sumi = vega_sdot4(w[0], x0.x, sumi); sumi = vega_sdot4(w[1], x0.y, sumi);
        sumi = vega_sdot4(w[2], x0.z, sumi); sumi = vega_sdot4(w[3], x0.w, sumi);
        sumi = vega_sdot4(w[4], x1.x, sumi); sumi = vega_sdot4(w[5], x1.y, sumi);
        sumi = vega_sdot4(w[6], x1.z, sumi); sumi = vega_sdot4(w[7], x1.w, sumi);
        return dw * static_cast<float>(__mul24(sumi, sc0)) * xds.x - mw * xds.y;
    } else {
        /* Q8_0, IQ4_NL, IQ4_XS */
        int sumi = 0;
        sumi = vega_sdot4(w[0], x0.x, sumi); sumi = vega_sdot4(w[1], x0.y, sumi);
        sumi = vega_sdot4(w[2], x0.z, sumi); sumi = vega_sdot4(w[3], x0.w, sumi);
        sumi = vega_sdot4(w[4], x1.x, sumi); sumi = vega_sdot4(w[5], x1.y, sumi);
        sumi = vega_sdot4(w[6], x1.z, sumi); sumi = vega_sdot4(w[7], x1.w, sumi);
        return static_cast<float>(sumi) * (dw * xds.x);
    }
}

__device__ __forceinline__ void stage_q8_1_to_lds(const block_q8_1& src, int4& dst_q0, int4& dst_q1,
                                                  float2& dst_ds) noexcept {
    const int* sq = reinterpret_cast<const int*>(src.qs);
    dst_q0 = make_int4(sq[0], sq[1], sq[2], sq[3]);
    dst_q1 = make_int4(sq[4], sq[5], sq[6], sq[7]);
    dst_ds = __half22float2(src.ds);
}

__host__ __device__ constexpr size_t quant_row_bytes(int quant_type, int n_in) noexcept {
    switch (quant_type) {
        case VEGA_QUANT_Q8_0:   return static_cast<size_t>(n_in / 32) * sizeof(block_q8_0);
        case VEGA_QUANT_Q4_0:   return static_cast<size_t>(n_in / 32) * sizeof(block_q4_0);
        case VEGA_QUANT_IQ4_NL: return static_cast<size_t>(n_in / 32) * sizeof(block_iq4_nl);
        case VEGA_QUANT_Q4_K:   return static_cast<size_t>(n_in / 256) * sizeof(block_q4_K);
        case VEGA_QUANT_Q5_K:   return static_cast<size_t>(n_in / 256) * sizeof(block_q5_K);
        case VEGA_QUANT_Q6_K:   return static_cast<size_t>(n_in / 256) * sizeof(block_q6_K);
        case VEGA_QUANT_IQ4_XS: return static_cast<size_t>(n_in / 256) * sizeof(block_iq4_xs);
        default:                return 0;
    }
}

/*
 * High-occupancy 16-lane sub-warp K-tiled MMVQ (`16` output rows/CTA, `s_x[NCOLS][16]`):
 *   - 0% idle lanes on `n_in = 2560` (`80 = 5 * 16`) and `n_in = 6144` (`192 = 12 * 16`)!
 *   - 4.6 KiB LDS at `NCOLS=8`, 9.2 KiB LDS at `NCOLS=16` -> 6-8 CTAs/CU, 0 B scratch spill!
 *   - 4x less activation HBM2 traffic (16 rows share every `s_x` load vs 4 rows previously).
 */
template <int QUANT, int NCOLS>
__global__ void __launch_bounds__(256)
mmvq_sw16_ktiled_kernel(const uint8_t* __restrict__ weights,
                        const block_q8_1* __restrict__ x_q8_1,
                        float* __restrict__ y,
                        int n_in, int n_out, int ncols_actual, size_t row_bytes) {
    /* Split into two 16B-strided arrays so 16-lane `ds_read_b128` spans all 32 LDS banks cleanly (0 bank conflicts!). */
    __shared__ __align__(16) int4 s_xq0[NCOLS][16];
    __shared__ __align__(16) int4 s_xq1[NCOLS][16];
    __shared__ float2 s_xds[NCOLS][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;   /* 0..15 output rows */
    const int lane = tid & 15; /* 0..15 sub32 lanes */
    const int row = static_cast<int>(blockIdx.x) * kMmvqSw16RowsPerBlock + sw;
    const int n_sub = n_in >> 5;

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    const uint8_t* row_ptr = (row < n_out) ? (weights + static_cast<size_t>(row) * row_bytes) : nullptr;

    for (int k0 = 0; k0 < n_sub; k0 += 16) {
        const int tile_len = min(16, n_sub - k0);
        const int total_blks = ncols_actual * tile_len;
        if (tid < total_blks) {
            const int c = (tile_len == 16) ? (tid >> 4) : (tid / tile_len);
            const int b = (tile_len == 16) ? (tid & 15) : (tid - c * tile_len);
            stage_q8_1_to_lds(x_q8_1[static_cast<size_t>(c) * n_sub + k0 + b],
                              s_xq0[c][b], s_xq1[c][b], s_xds[c][b]);
        }
        __syncthreads();

        if (row_ptr != nullptr && lane < tile_len) {
            const int sub32 = k0 + lane;
            int w[8];
            int sc0 = 1, sc1 = 1;
            float dw = 0.0f, mw = 0.0f;
            unpack_subblock32<QUANT>(row_ptr, sub32, w, sc0, sc1, dw, mw);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (c < ncols_actual) {
                    acc[c] = vega_fadd_rn(acc[c], dot_unpacked_sub32_v4<QUANT>(
                        w, sc0, sc1, dw, mw, s_xq0[c][lane], s_xq1[c][lane], s_xds[c][lane]));
                }
            }
        }
        __syncthreads();
    }

    if (row < n_out) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = mmvq_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out + row] = sum;
                }
            }
        }
    }
}

/*
 * Zero-inner-barrier full-K Planar Q6_K 16-lane sub-warp MMVQ (`n_in <= 2560`, `NCOLS <= 8`):
 *   - Stages all `ncols_actual * n_sub` blocks ONCE (1 barrier vs 10!, 11.25 KiB LDS -> 5 CTAs/CU).
 *   - Used by `lm_head`, `qsa_q`, and `df2_head` at `T <= 4`; 0 ULP bitwise exact!
 *   - M9: `NCOLS = 8` (`THREADS = 256/512`, 22.5 KiB LDS) for `T = 5..8` (draft head / verify LM head):
 *     each lane walks `sub32 = lane, lane + 16, ...` exactly like the `kTile = 32` tiled kernel -> same
 *     `acc` order, 0 bit diffs, but 1 barrier instead of 6.
 */
template <int NCOLS, bool INDEXED, int THREADS = 256>
__global__ void __launch_bounds__(THREADS)
mmvq_planar_q6k_sw16_fullk_kernel(VegaPlanarQ6KView view,
                                  const block_q8_1* __restrict__ x_q8_1,
                                  float* __restrict__ y,
                                  int ncols_actual,
                                  const int32_t* __restrict__ row_idx,
                                  int n_out_eff) {
    __shared__ __align__(16) int4 s_xq0[NCOLS][80];
    __shared__ __align__(16) int4 s_xq1[NCOLS][80];
    __shared__ float s_xd[NCOLS][80];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int out_row = static_cast<int>(blockIdx.x) * (THREADS / 16) + sw;
    const int nb = static_cast<int>(view.n_in >> 8);
    const int n_sub = static_cast<int>(view.n_in >> 5);

    const int total_blks = ncols_actual * n_sub;
    for (int idx = tid; idx < total_blks; idx += THREADS) {
        const int c = idx / n_sub;
        const int b = idx - c * n_sub;
        const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * n_sub + b];
        const int* sq = reinterpret_cast<const int*>(xb.qs);
        s_xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
        s_xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
        s_xd[c][b] = __half2float(__low2half(xb.ds));
    }
    __syncthreads();

    const int src_row = (out_row < n_out_eff)
                            ? (INDEXED ? static_cast<int>(row_idx[out_row]) : out_row)
                            : -1;
    const bool valid_row = (src_row >= 0 && src_row < static_cast<int>(view.n_out));

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    if (valid_row) {
        const int is = lane & 7;
        const int half_idx = is >> 2;
        const int k4 = is & 3;
        const int ql_shift = 4 * (k4 >> 1);
        const int qh_shift = 2 * k4;
        const size_t ql_sub = static_cast<size_t>(16 * half_idx + 8 * (k4 & 1));
        const size_t qh_sub = static_cast<size_t>(8 * half_idx);
        const size_t sc_sub = static_cast<size_t>(8 * half_idx + 2 * k4);

        for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
            const int sb = sub32 >> 3;
            const size_t sb_idx = static_cast<size_t>(src_row) * nb + sb;
            const int4* ql4 = reinterpret_cast<const int4*>(view.ql + sb_idx * 32 + ql_sub);
            const int4* qh4 = reinterpret_cast<const int4*>(view.qh + sb_idx * 16 + qh_sub);
            const int4 ql0 = ql4[0], ql1 = ql4[1];
            const int4 qh0 = qh4[0], qh1 = qh4[1];
            const int16_t sc16 = *reinterpret_cast<const int16_t*>(view.scales + sb_idx * 16 + sc_sub);
            const int sc0 = static_cast<int>(static_cast<int8_t>(sc16 & 0xFF));
            const int sc1 = static_cast<int>(static_cast<int8_t>(sc16 >> 8));
            const float dw = f32_from_f16(view.d[sb_idx]);

            int w_vals[8];
            w_vals[0] = vega_sub32_bytes(((ql0.x >> ql_shift) & 0x0F0F0F0F) | (((qh0.x >> qh_shift) & 0x03030303) << 4));
            w_vals[1] = vega_sub32_bytes(((ql0.y >> ql_shift) & 0x0F0F0F0F) | (((qh0.y >> qh_shift) & 0x03030303) << 4));
            w_vals[2] = vega_sub32_bytes(((ql0.z >> ql_shift) & 0x0F0F0F0F) | (((qh0.z >> qh_shift) & 0x03030303) << 4));
            w_vals[3] = vega_sub32_bytes(((ql0.w >> ql_shift) & 0x0F0F0F0F) | (((qh0.w >> qh_shift) & 0x03030303) << 4));
            w_vals[4] = vega_sub32_bytes(((ql1.x >> ql_shift) & 0x0F0F0F0F) | (((qh1.x >> qh_shift) & 0x03030303) << 4));
            w_vals[5] = vega_sub32_bytes(((ql1.y >> ql_shift) & 0x0F0F0F0F) | (((qh1.y >> qh_shift) & 0x03030303) << 4));
            w_vals[6] = vega_sub32_bytes(((ql1.z >> ql_shift) & 0x0F0F0F0F) | (((qh1.z >> qh_shift) & 0x03030303) << 4));
            w_vals[7] = vega_sub32_bytes(((ql1.w >> ql_shift) & 0x0F0F0F0F) | (((qh1.w >> qh_shift) & 0x03030303) << 4));

#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (c < ncols_actual) {
                    const int4 x0 = s_xq0[c][sub32];
                    const int4 x1 = s_xq1[c][sub32];
                    int s0 = 0, s1 = 0;
                    s0 = vega_sdot4(w_vals[0], x0.x, s0); s0 = vega_sdot4(w_vals[1], x0.y, s0);
                    s0 = vega_sdot4(w_vals[2], x0.z, s0); s0 = vega_sdot4(w_vals[3], x0.w, s0);
                    s1 = vega_sdot4(w_vals[4], x1.x, s1); s1 = vega_sdot4(w_vals[5], x1.y, s1);
                    s1 = vega_sdot4(w_vals[6], x1.z, s1); s1 = vega_sdot4(w_vals[7], x1.w, s1);
                    const int scaled = __mul24(s0, sc0) + __mul24(s1, sc1);
                    acc[c] = vega_fadd_rn(acc[c], static_cast<float>(scaled) * (dw * s_xd[c][sub32]));
                }
            }
        }
    }

    if (out_row < n_out_eff) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = mmvq_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out_eff + out_row] = sum;
                }
            }
        }
    }
}

/*
 * Planar Q6_K 16-lane sub-warp MMVQ (dense LM head & indexed DFlash2 head, `NCOLS <= 16`).
 * Uses `kTile = 32` for `NCOLS <= 8` (`9.2 KiB` LDS -> 6 CTAs/CU, 100% staging, 40% fewer barriers!).
 */
template <int NCOLS, bool INDEXED>
__global__ void __launch_bounds__(256)
mmvq_planar_q6k_sw16_kernel(VegaPlanarQ6KView view,
                            const block_q8_1* __restrict__ x_q8_1,
                            float* __restrict__ y,
                            int ncols_actual,
                            const int32_t* __restrict__ row_idx,
                            int n_out_eff) {
    constexpr int kTile = (NCOLS <= 8) ? 32 : 16;
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int out_row = static_cast<int>(blockIdx.x) * kMmvqSw16RowsPerBlock + sw;
    const int nb = static_cast<int>(view.n_in >> 8);
    const int n_sub = static_cast<int>(view.n_in >> 5);

    const int src_row = (out_row < n_out_eff)
                            ? (INDEXED ? static_cast<int>(row_idx[out_row]) : out_row)
                            : -1;
    const bool valid_row = (src_row >= 0 && src_row < static_cast<int>(view.n_out));

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    const int is = lane & 7;
    const int half_idx = is >> 2;
    const int k4 = is & 3;
    const int ql_shift = 4 * (k4 >> 1);
    const int qh_shift = 2 * k4;
    const size_t ql_sub = static_cast<size_t>(16 * half_idx + 8 * (k4 & 1));
    const size_t qh_sub = static_cast<size_t>(8 * half_idx);
    const size_t sc_sub = static_cast<size_t>(8 * half_idx + 2 * k4);

    for (int k0 = 0; k0 < n_sub; k0 += kTile) {
        const int tile_len = min(kTile, n_sub - k0);
        const int total_blks = ncols_actual * tile_len;
        if (tid < total_blks) {
            const int c = (tile_len == kTile) ? (tid / kTile) : (tid / tile_len);
            const int b = (tile_len == kTile) ? (tid & (kTile - 1)) : (tid - c * tile_len);
            const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * n_sub + k0 + b];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_xd[c][b] = __half2float(__low2half(xb.ds));
        }
        __syncthreads();

        if (valid_row) {
            for (int j = lane; j < tile_len; j += 16) {
                const int sub32 = k0 + j;
                const int sb = sub32 >> 3;
                const size_t sb_idx = static_cast<size_t>(src_row) * nb + sb;
                const int4* ql4 = reinterpret_cast<const int4*>(view.ql + sb_idx * 32 + ql_sub);
                const int4* qh4 = reinterpret_cast<const int4*>(view.qh + sb_idx * 16 + qh_sub);
                const int4 ql0 = ql4[0], ql1 = ql4[1];
                const int4 qh0 = qh4[0], qh1 = qh4[1];
                const int16_t sc16 = *reinterpret_cast<const int16_t*>(view.scales + sb_idx * 16 + sc_sub);
                const int sc0 = static_cast<int>(static_cast<int8_t>(sc16 & 0xFF));
                const int sc1 = static_cast<int>(static_cast<int8_t>(sc16 >> 8));
                const float dw = f32_from_f16(view.d[sb_idx]);

                int w_vals[8];
                w_vals[0] = vega_sub32_bytes(((ql0.x >> ql_shift) & 0x0F0F0F0F) | (((qh0.x >> qh_shift) & 0x03030303) << 4));
                w_vals[1] = vega_sub32_bytes(((ql0.y >> ql_shift) & 0x0F0F0F0F) | (((qh0.y >> qh_shift) & 0x03030303) << 4));
                w_vals[2] = vega_sub32_bytes(((ql0.z >> ql_shift) & 0x0F0F0F0F) | (((qh0.z >> qh_shift) & 0x03030303) << 4));
                w_vals[3] = vega_sub32_bytes(((ql0.w >> ql_shift) & 0x0F0F0F0F) | (((qh0.w >> qh_shift) & 0x03030303) << 4));
                w_vals[4] = vega_sub32_bytes(((ql1.x >> ql_shift) & 0x0F0F0F0F) | (((qh1.x >> qh_shift) & 0x03030303) << 4));
                w_vals[5] = vega_sub32_bytes(((ql1.y >> ql_shift) & 0x0F0F0F0F) | (((qh1.y >> qh_shift) & 0x03030303) << 4));
                w_vals[6] = vega_sub32_bytes(((ql1.z >> ql_shift) & 0x0F0F0F0F) | (((qh1.z >> qh_shift) & 0x03030303) << 4));
                w_vals[7] = vega_sub32_bytes(((ql1.w >> ql_shift) & 0x0F0F0F0F) | (((qh1.w >> qh_shift) & 0x03030303) << 4));

#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    if (c < ncols_actual) {
                        const int4 x0 = s_xq0[c][j];
                        const int4 x1 = s_xq1[c][j];
                        int s0 = 0, s1 = 0;
                        s0 = vega_sdot4(w_vals[0], x0.x, s0); s0 = vega_sdot4(w_vals[1], x0.y, s0);
                        s0 = vega_sdot4(w_vals[2], x0.z, s0); s0 = vega_sdot4(w_vals[3], x0.w, s0);
                        s1 = vega_sdot4(w_vals[4], x1.x, s1); s1 = vega_sdot4(w_vals[5], x1.y, s1);
                        s1 = vega_sdot4(w_vals[6], x1.z, s1); s1 = vega_sdot4(w_vals[7], x1.w, s1);
                        const int scaled = __mul24(s0, sc0) + __mul24(s1, sc1);
                        acc[c] = vega_fadd_rn(acc[c], static_cast<float>(scaled) * (dw * s_xd[c][j]));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (out_row < n_out_eff) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = mmvq_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out_eff + out_row] = sum;
                }
            }
        }
    }
}

/*
 * Zero-inner-barrier full-K Planar Q6_K pair (`n_in <= 2560`, `NCOLS <= 4`, `THREADS ∈ {128, 256}`):
 *   - Stages all `ncols_actual * n_sub` blocks ONCE (1 barrier vs 10!, 11.25 KiB LDS).
 *   - `THREADS = 128` (8 rows/CTA -> 160 CTAs for `shexp_gate + shexp_up`, eliminating 60+20 2x imbalance!).
 *   - `THREADS = 256` (16 rows/CTA -> 1024 CTAs for `gdn_qkv + gdn_gate`).
 *   - 0 ULP bitwise exact to `mmvq_planar_q6k_pair_sw16_kernel`!
 */
template <int NCOLS, int THREADS>
__global__ void __launch_bounds__(THREADS)
mmvq_planar_q6k_pair_fullk_kernel(VegaPlanarQ6KView v1,
                                  VegaPlanarQ6KView v2,
                                  const block_q8_1* __restrict__ x_q8_1,
                                  float* __restrict__ y1,
                                  float* __restrict__ y2,
                                  int ncols_actual,
                                  int b1_blocks) {
    constexpr int kRowsPerBlk = THREADS / 16;
    __shared__ __align__(16) int4 s_xq0[NCOLS][80];
    __shared__ __align__(16) int4 s_xq1[NCOLS][80];
    __shared__ float s_xd[NCOLS][80];

    const int bx = static_cast<int>(blockIdx.x);
    const bool is_v2 = (bx >= b1_blocks);
    const VegaPlanarQ6KView view = is_v2 ? v2 : v1;
    float* y = is_v2 ? y2 : y1;
    const int local_bx = is_v2 ? (bx - b1_blocks) : bx;

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int out_row = local_bx * kRowsPerBlk + sw;
    const int n_out_eff = static_cast<int>(view.n_out);
    const int nb = static_cast<int>(view.n_in >> 8);
    const int n_sub = static_cast<int>(view.n_in >> 5);
    const bool valid_row = (out_row < n_out_eff);

    const int total_blks = ncols_actual * n_sub;
    for (int idx = tid; idx < total_blks; idx += THREADS) {
        const int c = idx / n_sub;
        const int b = idx - c * n_sub;
        const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * n_sub + b];
        const int* sq = reinterpret_cast<const int*>(xb.qs);
        s_xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
        s_xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
        s_xd[c][b] = __half2float(__low2half(xb.ds));
    }
    __syncthreads();

    if (!valid_row) return;

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    const int is = lane & 7;
    const int half_idx = is >> 2;
    const int k4 = is & 3;
    const int ql_shift = 4 * (k4 >> 1);
    const int qh_shift = 2 * k4;
    const size_t ql_sub = static_cast<size_t>(16 * half_idx + 8 * (k4 & 1));
    const size_t qh_sub = static_cast<size_t>(8 * half_idx);
    const size_t sc_sub = static_cast<size_t>(8 * half_idx + 2 * k4);

    for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
        const int sb = sub32 >> 3;
        const size_t sb_idx = static_cast<size_t>(out_row) * nb + sb;
        const int4* ql4 = reinterpret_cast<const int4*>(view.ql + sb_idx * 32 + ql_sub);
        const int4* qh4 = reinterpret_cast<const int4*>(view.qh + sb_idx * 16 + qh_sub);
        const int4 ql0 = ql4[0], ql1 = ql4[1];
        const int4 qh0 = qh4[0], qh1 = qh4[1];
        const int16_t sc16 = *reinterpret_cast<const int16_t*>(view.scales + sb_idx * 16 + sc_sub);
        const int sc0 = static_cast<int>(static_cast<int8_t>(sc16 & 0xFF));
        const int sc1 = static_cast<int>(static_cast<int8_t>(sc16 >> 8));
        const float dw = f32_from_f16(view.d[sb_idx]);

        int w_vals[8];
        w_vals[0] = vega_sub32_bytes(((ql0.x >> ql_shift) & 0x0F0F0F0F) | (((qh0.x >> qh_shift) & 0x03030303) << 4));
        w_vals[1] = vega_sub32_bytes(((ql0.y >> ql_shift) & 0x0F0F0F0F) | (((qh0.y >> qh_shift) & 0x03030303) << 4));
        w_vals[2] = vega_sub32_bytes(((ql0.z >> ql_shift) & 0x0F0F0F0F) | (((qh0.z >> qh_shift) & 0x03030303) << 4));
        w_vals[3] = vega_sub32_bytes(((ql0.w >> ql_shift) & 0x0F0F0F0F) | (((qh0.w >> qh_shift) & 0x03030303) << 4));
        w_vals[4] = vega_sub32_bytes(((ql1.x >> ql_shift) & 0x0F0F0F0F) | (((qh1.x >> qh_shift) & 0x03030303) << 4));
        w_vals[5] = vega_sub32_bytes(((ql1.y >> ql_shift) & 0x0F0F0F0F) | (((qh1.y >> qh_shift) & 0x03030303) << 4));
        w_vals[6] = vega_sub32_bytes(((ql1.z >> ql_shift) & 0x0F0F0F0F) | (((qh1.z >> qh_shift) & 0x03030303) << 4));
        w_vals[7] = vega_sub32_bytes(((ql1.w >> ql_shift) & 0x0F0F0F0F) | (((qh1.w >> qh_shift) & 0x03030303) << 4));

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const int4 x0 = s_xq0[c][sub32];
                const int4 x1 = s_xq1[c][sub32];
                int s0 = 0, s1 = 0;
                s0 = vega_sdot4(w_vals[0], x0.x, s0); s0 = vega_sdot4(w_vals[1], x0.y, s0);
                s0 = vega_sdot4(w_vals[2], x0.z, s0); s0 = vega_sdot4(w_vals[3], x0.w, s0);
                s1 = vega_sdot4(w_vals[4], x1.x, s1); s1 = vega_sdot4(w_vals[5], x1.y, s1);
                s1 = vega_sdot4(w_vals[6], x1.z, s1); s1 = vega_sdot4(w_vals[7], x1.w, s1);
                const int scaled = __mul24(s0, sc0) + __mul24(s1, sc1);
                acc[c] = vega_fadd_rn(acc[c], static_cast<float>(scaled) * (dw * s_xd[c][sub32]));
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            const float sum = mmvq_subwarp16_sum(acc[c]);
            if (lane == 0) {
                y[static_cast<size_t>(c) * n_out_eff + out_row] = sum;
            }
        }
    }
}

/*
 * Fused Dual-Matrix Planar Q6_K 16-lane sub-warp MMVQ (`gdn_qkv + gdn_gate`, `shexp_gate + shexp_up`):
 *   - Dispatches `grid = b1 + b2` CTAs in ONE launch (`blockIdx.x < b1` -> `v1/y1`, else `v2/y2`).
 *   - 0 ULP bitwise exact to two `mmvq_planar_q6k_sw16_kernel` calls, zero extra VGPRs/LDS,
 *     doubles CU utilization on `shexp` (`40 -> 80 CTAs`) and eliminates 84 launches + tail waves/step!
 */
template <int NCOLS>
__global__ void __launch_bounds__(256)
mmvq_planar_q6k_pair_sw16_kernel(VegaPlanarQ6KView v1,
                                 VegaPlanarQ6KView v2,
                                 const block_q8_1* __restrict__ x_q8_1,
                                 float* __restrict__ y1,
                                 float* __restrict__ y2,
                                 int ncols_actual,
                                 int b1_blocks) {
    constexpr int kTile = (NCOLS <= 8) ? 32 : 16;
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];

    const int bx = static_cast<int>(blockIdx.x);
    const bool is_v2 = (bx >= b1_blocks);
    const VegaPlanarQ6KView view = is_v2 ? v2 : v1;
    float* y = is_v2 ? y2 : y1;
    const int local_bx = is_v2 ? (bx - b1_blocks) : bx;

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int out_row = local_bx * kMmvqSw16RowsPerBlock + sw;
    const int n_out_eff = static_cast<int>(view.n_out);
    const int nb = static_cast<int>(view.n_in >> 8);
    const int n_sub = static_cast<int>(view.n_in >> 5);
    const bool valid_row = (out_row < n_out_eff);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    const int is = lane & 7;
    const int half_idx = is >> 2;
    const int k4 = is & 3;
    const int ql_shift = 4 * (k4 >> 1);
    const int qh_shift = 2 * k4;
    const size_t ql_sub = static_cast<size_t>(16 * half_idx + 8 * (k4 & 1));
    const size_t qh_sub = static_cast<size_t>(8 * half_idx);
    const size_t sc_sub = static_cast<size_t>(8 * half_idx + 2 * k4);

    for (int k0 = 0; k0 < n_sub; k0 += kTile) {
        const int tile_len = min(kTile, n_sub - k0);
        const int total_blks = ncols_actual * tile_len;
        if (tid < total_blks) {
            const int c = (tile_len == kTile) ? (tid / kTile) : (tid / tile_len);
            const int b = (tile_len == kTile) ? (tid & (kTile - 1)) : (tid - c * tile_len);
            const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * n_sub + k0 + b];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_xd[c][b] = __half2float(__low2half(xb.ds));
        }
        __syncthreads();

        if (valid_row) {
            for (int j = lane; j < tile_len; j += 16) {
                const int sub32 = k0 + j;
                const int sb = sub32 >> 3;
                const size_t sb_idx = static_cast<size_t>(out_row) * nb + sb;
                const int4* ql4 = reinterpret_cast<const int4*>(view.ql + sb_idx * 32 + ql_sub);
                const int4* qh4 = reinterpret_cast<const int4*>(view.qh + sb_idx * 16 + qh_sub);
                const int4 ql0 = ql4[0], ql1 = ql4[1];
                const int4 qh0 = qh4[0], qh1 = qh4[1];
                const int16_t sc16 = *reinterpret_cast<const int16_t*>(view.scales + sb_idx * 16 + sc_sub);
                const int sc0 = static_cast<int>(static_cast<int8_t>(sc16 & 0xFF));
                const int sc1 = static_cast<int>(static_cast<int8_t>(sc16 >> 8));
                const float dw = f32_from_f16(view.d[sb_idx]);

                int w_vals[8];
                w_vals[0] = vega_sub32_bytes(((ql0.x >> ql_shift) & 0x0F0F0F0F) | (((qh0.x >> qh_shift) & 0x03030303) << 4));
                w_vals[1] = vega_sub32_bytes(((ql0.y >> ql_shift) & 0x0F0F0F0F) | (((qh0.y >> qh_shift) & 0x03030303) << 4));
                w_vals[2] = vega_sub32_bytes(((ql0.z >> ql_shift) & 0x0F0F0F0F) | (((qh0.z >> qh_shift) & 0x03030303) << 4));
                w_vals[3] = vega_sub32_bytes(((ql0.w >> ql_shift) & 0x0F0F0F0F) | (((qh0.w >> qh_shift) & 0x03030303) << 4));
                w_vals[4] = vega_sub32_bytes(((ql1.x >> ql_shift) & 0x0F0F0F0F) | (((qh1.x >> qh_shift) & 0x03030303) << 4));
                w_vals[5] = vega_sub32_bytes(((ql1.y >> ql_shift) & 0x0F0F0F0F) | (((qh1.y >> qh_shift) & 0x03030303) << 4));
                w_vals[6] = vega_sub32_bytes(((ql1.z >> ql_shift) & 0x0F0F0F0F) | (((qh1.z >> qh_shift) & 0x03030303) << 4));
                w_vals[7] = vega_sub32_bytes(((ql1.w >> ql_shift) & 0x0F0F0F0F) | (((qh1.w >> qh_shift) & 0x03030303) << 4));

#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    if (c < ncols_actual) {
                        const int4 x0 = s_xq0[c][j];
                        const int4 x1 = s_xq1[c][j];
                        int s0 = 0, s1 = 0;
                        s0 = vega_sdot4(w_vals[0], x0.x, s0); s0 = vega_sdot4(w_vals[1], x0.y, s0);
                        s0 = vega_sdot4(w_vals[2], x0.z, s0); s0 = vega_sdot4(w_vals[3], x0.w, s0);
                        s1 = vega_sdot4(w_vals[4], x1.x, s1); s1 = vega_sdot4(w_vals[5], x1.y, s1);
                        s1 = vega_sdot4(w_vals[6], x1.z, s1); s1 = vega_sdot4(w_vals[7], x1.w, s1);
                        const int scaled = __mul24(s0, sc0) + __mul24(s1, sc1);
                        acc[c] = vega_fadd_rn(acc[c], static_cast<float>(scaled) * (dw * s_xd[c][j]));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = mmvq_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * n_out_eff + out_row] = sum;
                }
            }
        }
    }
}

/* Coalesced SoA Q8_0 16-lane sub-warp MMVQ (`gdn_out` / `qsa_out`, `n_in=6144`, `int4` loads).
 * Uses 4x larger K-tile (`kTile = 64`, 9 KiB LDS) for `NCOLS <= 4` -> 4x fewer barriers (6 vs 24) & 100% staging! */
template <int NCOLS>
__global__ void __launch_bounds__(256)
mmvq_soa_q80_sw16_kernel(VegaSoaQ80View view,
                         const block_q8_1* __restrict__ x_q8_1,
                         float* __restrict__ y,
                         int ncols_actual) {
    constexpr int kTile = (NCOLS <= 4) ? 64 : ((NCOLS <= 8) ? 32 : 16);
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * kMmvqSw16RowsPerBlock + sw;
    const int n_sub = static_cast<int>(view.n_in >> 5);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    for (int k0 = 0; k0 < n_sub; k0 += kTile) {
        const int tile_len = min(kTile, n_sub - k0);
        const int total_blks = ncols_actual * tile_len;
        if (tid < total_blks) {
            const int c = (tile_len == kTile) ? (tid / kTile) : (tid / tile_len);
            const int b = (tile_len == kTile) ? (tid & (kTile - 1)) : (tid - c * tile_len);
            const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * n_sub + k0 + b];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_xd[c][b] = __half2float(__low2half(xb.ds));
        }
        __syncthreads();

        if (row < static_cast<int>(view.n_out) && lane < tile_len) {
            const size_t blk0 = static_cast<size_t>(row) * n_sub + k0 + lane;
            const int4* wq0 = reinterpret_cast<const int4*>(view.qs + blk0 * 32);
            int4 cur_w0 = wq0[0], cur_w1 = wq0[1];
            uint16_t cur_d = view.d[blk0];

            for (int j = lane; j < tile_len; j += 16) {
                int4 nxt_w0 = make_int4(0, 0, 0, 0), nxt_w1 = make_int4(0, 0, 0, 0);
                uint16_t nxt_d = 0u;
                if (j + 16 < tile_len) {
                    const size_t nblk = static_cast<size_t>(row) * n_sub + k0 + j + 16;
                    const int4* nwq = reinterpret_cast<const int4*>(view.qs + nblk * 32);
                    nxt_w0 = nwq[0]; nxt_w1 = nwq[1];
                    nxt_d = view.d[nblk];
                }
                __builtin_amdgcn_sched_barrier(0);
                const float dw = f32_from_f16(cur_d);

#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    if (c < ncols_actual) {
                        const int4 x0 = s_xq0[c][j];
                        const int4 x1 = s_xq1[c][j];
                        int sumi = 0;
                        sumi = vega_sdot4(cur_w0.x, x0.x, sumi); sumi = vega_sdot4(cur_w0.y, x0.y, sumi);
                        sumi = vega_sdot4(cur_w0.z, x0.z, sumi); sumi = vega_sdot4(cur_w0.w, x0.w, sumi);
                        sumi = vega_sdot4(cur_w1.x, x1.x, sumi); sumi = vega_sdot4(cur_w1.y, x1.y, sumi);
                        sumi = vega_sdot4(cur_w1.z, x1.z, sumi); sumi = vega_sdot4(cur_w1.w, x1.w, sumi);
                        acc[c] = vega_fadd_rn(acc[c], static_cast<float>(sumi) * (dw * s_xd[c][j]));
                    }
                }
                cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_d = nxt_d;
            }
        }
        __syncthreads();
    }

    if (row < static_cast<int>(view.n_out)) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = mmvq_subwarp16_sum(acc[c]);
                if (lane == 0) {
                    y[static_cast<size_t>(c) * view.n_out + row] = sum;
                }
            }
        }
    }
}

/*
 * Zero-barrier-in-K 4-lane sub-warp SoA Q8_0 MMVQ for small `n_in <= 768` (`n_sub <= 24`,
 * notably `ffn_down_shexp` with `n_in = 640 -> n_sub = 20 = 5 * 4`):
 *   - Stages ALL `n_sub` activation blocks in LDS ONCE.
 *   - `THREADS = 64` (1 wave64 = 16 rows/CTA -> `160 CTAs` on `n_out = 2560`, eliminating 60+20 2x imbalance!)
 *     for `NCOLS <= 4`, and `THREADS = 128` (32 rows/CTA) for `NCOLS > 4`.
 */
template <int NCOLS, int THREADS>
__global__ void __launch_bounds__(THREADS)
mmvq_soa_q80_sw4_smallk_kernel(VegaSoaQ80View view,
                               const block_q8_1* __restrict__ x_q8_1,
                               float* __restrict__ y,
                               int ncols_actual) {
    constexpr int kRowsPerBlk = THREADS / 4;
    __shared__ __align__(16) int4 s_xq0[NCOLS][24];
    __shared__ __align__(16) int4 s_xq1[NCOLS][24];
    __shared__ float s_xd[NCOLS][24];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 2;
    const int lane = tid & 3;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlk + sw;
    const int n_sub = static_cast<int>(view.n_in >> 5);

    const int total_blks = ncols_actual * n_sub;
    for (int idx = tid; idx < total_blks; idx += THREADS) {
        const int c = idx / n_sub;
        const int b = idx - c * n_sub;
        const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * n_sub + b];
        const int* sq = reinterpret_cast<const int*>(xb.qs);
        s_xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
        s_xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
        s_xd[c][b] = __half2float(__low2half(xb.ds));
    }
    __syncthreads();

    if (row >= static_cast<int>(view.n_out)) return;

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    const size_t row_base = static_cast<size_t>(row) * n_sub;
    if (lane < n_sub) {
        const size_t blk0 = row_base + lane;
        const int4* wq0 = reinterpret_cast<const int4*>(view.qs + blk0 * 32);
        int4 cur_w0 = wq0[0], cur_w1 = wq0[1];
        uint16_t cur_d = view.d[blk0];

        for (int sub32 = lane; sub32 < n_sub; sub32 += 4) {
            int4 nxt_w0 = make_int4(0, 0, 0, 0), nxt_w1 = make_int4(0, 0, 0, 0);
            uint16_t nxt_d = 0u;
            if (sub32 + 4 < n_sub) {
                const size_t nblk = row_base + sub32 + 4;
                const int4* nwq = reinterpret_cast<const int4*>(view.qs + nblk * 32);
                nxt_w0 = nwq[0]; nxt_w1 = nwq[1];
                nxt_d = view.d[nblk];
            }
            __builtin_amdgcn_sched_barrier(0);
            const float dw = f32_from_f16(cur_d);

#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (c < ncols_actual) {
                    const int4 x0 = s_xq0[c][sub32];
                    const int4 x1 = s_xq1[c][sub32];
                    int sumi = 0;
                    sumi = vega_sdot4(cur_w0.x, x0.x, sumi); sumi = vega_sdot4(cur_w0.y, x0.y, sumi);
                    sumi = vega_sdot4(cur_w0.z, x0.z, sumi); sumi = vega_sdot4(cur_w0.w, x0.w, sumi);
                    sumi = vega_sdot4(cur_w1.x, x1.x, sumi); sumi = vega_sdot4(cur_w1.y, x1.y, sumi);
                    sumi = vega_sdot4(cur_w1.z, x1.z, sumi); sumi = vega_sdot4(cur_w1.w, x1.w, sumi);
                    acc[c] = vega_fadd_rn(acc[c], static_cast<float>(sumi) * (dw * s_xd[c][sub32]));
                }
            }
            cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_d = nxt_d;
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            const float sum = mmvq_subwarp4_sum(acc[c]);
            if (lane == 0) {
                y[static_cast<size_t>(c) * view.n_out + row] = sum;
            }
        }
    }
}

/*
 * Fused Shared-Expert Down SoA Q8_0 MMVQ + Weighted Routed-MoE Combine (`n_in <= 768`, 0 ULP exact!):
 *   - Reuses the exact same LDS union for activation staging and post-reduction epilogue (`0` extra LDS!).
 *   - Eliminates `shexp_out` HBM2 write+read AND cuts `24` `moe_combine_weighted` launches/stage (`-48`/step)!
 */
template <int NCOLS, int THREADS>
__global__ void __launch_bounds__(THREADS)
mmvq_soa_q80_sw4_moe_combine_kernel(VegaSoaQ80View view,
                                    const block_q8_1* __restrict__ x_q8_1,
                                    const float* __restrict__ expert_out,
                                    const float* __restrict__ weights,
                                    int top_k,
                                    const float* __restrict__ shared_gate,
                                    float* __restrict__ dst,
                                    int ncols_actual) {
    constexpr int kRowsPerBlk = THREADS / 4;
    union SmallkShmem {
        struct {
            int4 xq0[NCOLS][24];
            int4 xq1[NCOLS][24];
            float xd[NCOLS][24];
        } act;
        struct {
            float sh[NCOLS][kRowsPerBlk];
            float w[NCOLS][16];
            float gate[NCOLS];
        } ep;
    };
    __shared__ __align__(16) SmallkShmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 2;
    const int lane = tid & 3;
    const int n_out = static_cast<int>(view.n_out);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlk + sw;
    const int n_sub = static_cast<int>(view.n_in >> 5);

    const int total_blks = ncols_actual * n_sub;
    for (int idx = tid; idx < total_blks; idx += THREADS) {
        const int c = idx / n_sub;
        const int b = idx - c * n_sub;
        const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * n_sub + b];
        const int* sq = reinterpret_cast<const int*>(xb.qs);
        smem.act.xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
        smem.act.xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
        smem.act.xd[c][b] = __half2float(__low2half(xb.ds));
    }
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    if (row < n_out && lane < n_sub) {
        const size_t row_base = static_cast<size_t>(row) * n_sub;
        const size_t blk0 = row_base + lane;
        const int4* wq0 = reinterpret_cast<const int4*>(view.qs + blk0 * 32);
        int4 cur_w0 = wq0[0], cur_w1 = wq0[1];
        uint16_t cur_d = view.d[blk0];

        for (int sub32 = lane; sub32 < n_sub; sub32 += 4) {
            int4 nxt_w0 = make_int4(0, 0, 0, 0), nxt_w1 = make_int4(0, 0, 0, 0);
            uint16_t nxt_d = 0u;
            if (sub32 + 4 < n_sub) {
                const size_t nblk = row_base + sub32 + 4;
                const int4* nwq = reinterpret_cast<const int4*>(view.qs + nblk * 32);
                nxt_w0 = nwq[0]; nxt_w1 = nwq[1];
                nxt_d = view.d[nblk];
            }
            __builtin_amdgcn_sched_barrier(0);
            const float dw = f32_from_f16(cur_d);

#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (c < ncols_actual) {
                    const int4 x0 = smem.act.xq0[c][sub32];
                    const int4 x1 = smem.act.xq1[c][sub32];
                    int sumi = 0;
                    sumi = vega_sdot4(cur_w0.x, x0.x, sumi); sumi = vega_sdot4(cur_w0.y, x0.y, sumi);
                    sumi = vega_sdot4(cur_w0.z, x0.z, sumi); sumi = vega_sdot4(cur_w0.w, x0.w, sumi);
                    sumi = vega_sdot4(cur_w1.x, x1.x, sumi); sumi = vega_sdot4(cur_w1.y, x1.y, sumi);
                    sumi = vega_sdot4(cur_w1.z, x1.z, sumi); sumi = vega_sdot4(cur_w1.w, x1.w, sumi);
                    acc[c] = vega_fadd_rn(acc[c], static_cast<float>(sumi) * (dw * smem.act.xd[c][sub32]));
                }
            }
            cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_d = nxt_d;
        }
    }

    float sh_sum[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        sh_sum[c] = (c < ncols_actual) ? mmvq_subwarp4_sum(acc[c]) : 0.0f;
    }
    __syncthreads();

    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                smem.ep.sh[c][sw] = sh_sum[c];
            }
        }
    }
    if (tid < ncols_actual) {
        smem.ep.gate[tid] = (shared_gate != nullptr) ? (1.0f / (1.0f + expf(-shared_gate[tid]))) : 1.0f;
    }
    if (top_k <= 16) {
        const int total_w = ncols_actual * top_k;
        for (int idx = tid; idx < total_w; idx += THREADS) {
            const int c = idx / top_k;
            const int k = idx - c * top_k;
            smem.ep.w[c][k] = weights[idx];
        }
    }
    __syncthreads();

    const int total_out = ncols_actual * kRowsPerBlk;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerBlk;
    for (int idx = tid; idx < total_out; idx += THREADS) {
        const int c = idx / kRowsPerBlk;
        const int r = idx & (kRowsPerBlk - 1);
        const int out_row = base_row + r;
        if (out_row < n_out) {
            const float* e_c = expert_out + (static_cast<size_t>(c) * top_k) * n_out + out_row;
            float sum = 0.0f;
            if (top_k <= 16) {
                int k = 0;
                for (; k + 1 < top_k; k += 2) {
                    const float e0 = e_c[static_cast<size_t>(k) * n_out];
                    const float e1 = e_c[static_cast<size_t>(k + 1) * n_out];
                    sum = fmaf(smem.ep.w[c][k], e0, sum);
                    sum = fmaf(smem.ep.w[c][k + 1], e1, sum);
                }
                if (k < top_k) {
                    sum = fmaf(smem.ep.w[c][k], e_c[static_cast<size_t>(k) * n_out], sum);
                }
            } else {
                const float* w_c = weights + static_cast<size_t>(c) * top_k;
                for (int k = 0; k < top_k; ++k) {
                    sum = fmaf(w_c[k], e_c[static_cast<size_t>(k) * n_out], sum);
                }
            }
            sum = fmaf(smem.ep.gate[c], smem.ep.sh[c][r], sum);
            dst[static_cast<size_t>(c) * n_out + out_row] = sum;
        }
    }
}

/* Fused Q6_K pair 16-lane sub-warp MMVQ (K + V sharing one Q8_1 LDS tile load, `NCOLS <= 16`). */
template <int NCOLS>
__global__ void __launch_bounds__(256)
mmvq_q6k_pair_sw16_kernel(const uint8_t* __restrict__ w1,
                          const uint8_t* __restrict__ w2,
                          const block_q8_1* __restrict__ x_q8_1,
                          float* __restrict__ y1,
                          float* __restrict__ y2,
                          int n_in, int n_out, int ncols_actual, size_t row_bytes) {
    __shared__ __align__(16) int4 s_xq0[NCOLS][16];
    __shared__ __align__(16) int4 s_xq1[NCOLS][16];
    __shared__ float2 s_xds[NCOLS][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * kMmvqSw16RowsPerBlock + sw;
    const int n_sub = n_in >> 5;

    float acc1[NCOLS];
    float acc2[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        acc1[c] = 0.0f;
        acc2[c] = 0.0f;
    }

    const uint8_t* r1 = (row < n_out) ? (w1 + static_cast<size_t>(row) * row_bytes) : nullptr;
    const uint8_t* r2 = (row < n_out) ? (w2 + static_cast<size_t>(row) * row_bytes) : nullptr;

    for (int k0 = 0; k0 < n_sub; k0 += 16) {
        const int tile_len = min(16, n_sub - k0);
        const int total_blks = ncols_actual * tile_len;
        if (tid < total_blks) {
            const int c = (tile_len == 16) ? (tid >> 4) : (tid / tile_len);
            const int b = (tile_len == 16) ? (tid & 15) : (tid - c * tile_len);
            stage_q8_1_to_lds(x_q8_1[static_cast<size_t>(c) * n_sub + k0 + b],
                              s_xq0[c][b], s_xq1[c][b], s_xds[c][b]);
        }
        __syncthreads();

        if (r1 != nullptr && lane < tile_len) {
            const int sub32 = k0 + lane;
            int w[8];
            int sc0 = 1, sc1 = 1;
            float dw = 0.0f, mw = 0.0f;
            unpack_subblock32<VEGA_QUANT_Q6_K>(r1, sub32, w, sc0, sc1, dw, mw);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (c < ncols_actual) {
                    acc1[c] = vega_fadd_rn(acc1[c], dot_unpacked_sub32_v4<VEGA_QUANT_Q6_K>(
                        w, sc0, sc1, dw, mw, s_xq0[c][lane], s_xq1[c][lane], s_xds[c][lane]));
                }
            }
            unpack_subblock32<VEGA_QUANT_Q6_K>(r2, sub32, w, sc0, sc1, dw, mw);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (c < ncols_actual) {
                    acc2[c] = vega_fadd_rn(acc2[c], dot_unpacked_sub32_v4<VEGA_QUANT_Q6_K>(
                        w, sc0, sc1, dw, mw, s_xq0[c][lane], s_xq1[c][lane], s_xds[c][lane]));
                }
            }
        }
        __syncthreads();
    }

    if (row < n_out) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float s1 = mmvq_subwarp16_sum(acc1[c]);
                const float s2 = mmvq_subwarp16_sum(acc2[c]);
                if (lane == 0) {
                    y1[static_cast<size_t>(c) * n_out + row] = s1;
                    y2[static_cast<size_t>(c) * n_out + row] = s2;
                }
            }
        }
    }
}

template <int QUANT>
VegaStatus dispatch_mmvq_quant(const void* weights, const block_q8_1* x_q8_1, float* y,
                               int n_in, int n_out, int ncols, hipStream_t stream) noexcept {
    const size_t row_bytes = quant_row_bytes(QUANT, n_in);
    const int n_sub = n_in >> 5;
    const dim3 grid(static_cast<unsigned>((n_out + kMmvqSw16RowsPerBlock - 1) / kMmvqSw16RowsPerBlock));
    const dim3 block(256);

    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 16) ? 16 : rem;
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * n_sub;
        float* y_c = y + static_cast<size_t>(col) * n_out;
        if (chunk == 1) {
            hipLaunchKernelGGL((mmvq_sw16_ktiled_kernel<QUANT, 1>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(weights), x_c, y_c, n_in, n_out, 1, row_bytes);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((mmvq_sw16_ktiled_kernel<QUANT, 2>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(weights), x_c, y_c, n_in, n_out, 2, row_bytes);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((mmvq_sw16_ktiled_kernel<QUANT, 4>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(weights), x_c, y_c, n_in, n_out, chunk, row_bytes);
        } else if (chunk <= 8) {
            hipLaunchKernelGGL((mmvq_sw16_ktiled_kernel<QUANT, 8>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(weights), x_c, y_c, n_in, n_out, chunk, row_bytes);
        } else if (chunk <= 12) {
            hipLaunchKernelGGL((mmvq_sw16_ktiled_kernel<QUANT, 12>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(weights), x_c, y_c, n_in, n_out, chunk, row_bytes);
        } else {
            hipLaunchKernelGGL((mmvq_sw16_ktiled_kernel<QUANT, 16>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(weights), x_c, y_c, n_in, n_out, chunk, row_bytes);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}


/* =====================================================================================================
 * M10 (Wave 2A-2): dense decode MMVQ bandwidth overhaul.
 *
 * Bit-exactness contract: lane `l` of a 16-lane sub-warp accumulates `sub32 = l, l + 16, ...` in order with
 * `vega_fadd_rn`, each term computed by the legacy decode + dot code, and the row sum is the legacy
 * `mmvq_subwarp16_sum` butterfly. Only load scheduling (vectorized header loads, prefetch rings, weights issued
 * before the activation-staging barrier), launch shape and fusion differ from the legacy kernels.
 * ===================================================================================================== */

constexpr int kM10NSub = kMmvqM10NIn / 32; /* 80 sub-blocks per row */
constexpr int kM10NIter = kM10NSub / 16;   /* 5 sub-blocks per lane */
constexpr int kM10Nb = kMmvqM10NIn / 256;  /* 10 super-blocks per row */
static_assert(kM10NIter * 16 == kM10NSub, "M10 kernels assume n_in = 2560");

/* Raw (undecoded) 32-bit weight registers per lane and 32-weight sub-block. */
template <uint32_t Q> struct M10Raw;
template <> struct M10Raw<VEGA_QUANT_Q4_K> { static constexpr int R = 12; };   /* dm+scales int4, qs 2x int4 */
template <> struct M10Raw<VEGA_QUANT_Q5_K> { static constexpr int R = 20; };   /* dm+scales int4, qh 2x int4, qs 2x int4 */
template <> struct M10Raw<VEGA_QUANT_IQ4_XS> { static constexpr int R = 6; };  /* d+scales int2, qs 2x int2 */
template <> struct M10Raw<kMmvqM10PlanarQ6K> { static constexpr int R = 18; }; /* ql 2x int4, qh 2x int4, sc16, d */

/* Prefetch ring for a register budget: `S` slots, `P` sub-blocks issued ahead of the one being computed. */
template <uint32_t Q, int BUDGET>
struct M10Pipe {
    static constexpr int R = M10Raw<Q>::R;
    static constexpr int kFit = BUDGET / R;
    static constexpr int S = (kFit >= kM10NIter) ? kM10NIter : kFit;
    static constexpr int P = (S >= kM10NIter) ? kM10NIter : (S - 1);
    static_assert(S >= 2, "M10 register budget too small for this quant type");
};

template <uint32_t Q>
__device__ __forceinline__ void m10_load(const MmvqM10Mat& m, int row, int sub32, int* __restrict__ r) noexcept {
    const int sb = sub32 >> 3;
    const int is = sub32 & 7;
    if constexpr (Q == kMmvqM10PlanarQ6K) {
        const int half_idx = is >> 2;
        const int k4 = is & 3;
        const size_t sb_idx = static_cast<size_t>(row) * kM10Nb + sb;
        const int4* ql4 = reinterpret_cast<const int4*>(static_cast<const int32_t*>(m.w) + sb_idx * 32 +
                                                        (16 * half_idx + 8 * (k4 & 1)));
        const int4* qh4 = reinterpret_cast<const int4*>(static_cast<const int32_t*>(m.qh) + sb_idx * 16 +
                                                        8 * half_idx);
        const int4 a = ql4[0], b = ql4[1], c = qh4[0], d = qh4[1];
        const int16_t sc16 = *reinterpret_cast<const int16_t*>(m.scales + sb_idx * 16 + (8 * half_idx + 2 * k4));
        r[0] = a.x; r[1] = a.y; r[2] = a.z; r[3] = a.w;
        r[4] = b.x; r[5] = b.y; r[6] = b.z; r[7] = b.w;
        r[8] = c.x; r[9] = c.y; r[10] = c.z; r[11] = c.w;
        r[12] = d.x; r[13] = d.y; r[14] = d.z; r[15] = d.w;
        r[16] = static_cast<int>(sc16);
        r[17] = static_cast<int>(m.d[sb_idx]);
    } else if constexpr (Q == VEGA_QUANT_Q4_K) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(
            static_cast<const uint8_t*>(m.w) + static_cast<size_t>(row) * (kM10Nb * sizeof(block_q4_K))) + sb;
        const int4 h = *reinterpret_cast<const int4*>(blk);
        const int4* qs4 = reinterpret_cast<const int4*>(blk->qs + 32 * (is >> 1));
        const int4 q0 = qs4[0], q1 = qs4[1];
        r[0] = h.x; r[1] = h.y; r[2] = h.z; r[3] = h.w;
        r[4] = q0.x; r[5] = q0.y; r[6] = q0.z; r[7] = q0.w;
        r[8] = q1.x; r[9] = q1.y; r[10] = q1.z; r[11] = q1.w;
    } else if constexpr (Q == VEGA_QUANT_Q5_K) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(
            static_cast<const uint8_t*>(m.w) + static_cast<size_t>(row) * (kM10Nb * sizeof(block_q5_K))) + sb;
        const int4 h = *reinterpret_cast<const int4*>(blk);
        const int4* qh4 = reinterpret_cast<const int4*>(blk->qh);
        const int4* qs4 = reinterpret_cast<const int4*>(blk->qs + 32 * (is >> 1));
        const int4 h0 = qh4[0], h1 = qh4[1];
        const int4 q0 = qs4[0], q1 = qs4[1];
        r[0] = h.x; r[1] = h.y; r[2] = h.z; r[3] = h.w;
        r[4] = h0.x; r[5] = h0.y; r[6] = h0.z; r[7] = h0.w;
        r[8] = h1.x; r[9] = h1.y; r[10] = h1.z; r[11] = h1.w;
        r[12] = q0.x; r[13] = q0.y; r[14] = q0.z; r[15] = q0.w;
        r[16] = q1.x; r[17] = q1.y; r[18] = q1.z; r[19] = q1.w;
    } else if constexpr (Q == VEGA_QUANT_IQ4_XS) {
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(
            static_cast<const uint8_t*>(m.w) + static_cast<size_t>(row) * (kM10Nb * sizeof(block_iq4_xs))) + sb;
        const int2 h = *reinterpret_cast<const int2*>(blk);
        const int2* qs2 = reinterpret_cast<const int2*>(blk->qs + 16 * is);
        const int2 q0 = qs2[0], q1 = qs2[1];
        r[0] = h.x; r[1] = h.y;
        r[2] = q0.x; r[3] = q0.y; r[4] = q1.x; r[5] = q1.y;
    }
}

/* Decoded weights of one sub-block (the `unpack_subblock32` outputs / planar fullk `w_vals` + scales). */
struct M10Dec {
    int w[8];
    int sc0;
    int sc1;
    float dw;
    float mw;
};

template <uint32_t Q>
__device__ __forceinline__ void m10_decode(const int* __restrict__ r, int lane, M10Dec& o) noexcept {
    const int is = lane & 7;
    o.sc0 = 1;
    o.sc1 = 1;
    o.mw = 0.0f;
    if constexpr (Q == kMmvqM10PlanarQ6K) {
        const int k4 = is & 3;
        const int ql_shift = 4 * (k4 >> 1);
        const int qh_shift = 2 * k4;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.w[k] = vega_sub32_bytes(((r[k] >> ql_shift) & 0x0F0F0F0F) | (((r[8 + k] >> qh_shift) & 0x03030303) << 4));
        }
        o.sc0 = static_cast<int>(static_cast<int8_t>(r[16] & 0xFF));
        o.sc1 = static_cast<int>(static_cast<int8_t>(r[16] >> 8));
        o.dw = f32_from_f16(static_cast<uint16_t>(r[17]));
    } else if constexpr (Q == VEGA_QUANT_Q4_K || Q == VEGA_QUANT_Q5_K) {
        constexpr int kQ = (Q == VEGA_QUANT_Q4_K) ? 4 : 12;
        const int sh = (is & 1) ? 4 : 0;
        if constexpr (Q == VEGA_QUANT_Q4_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) o.w[k] = (r[kQ + k] >> sh) & 0x0F0F0F0F;
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o.w[k] = ((r[kQ + k] >> sh) & 0x0F0F0F0F) | (((r[4 + k] >> is) & 0x01010101) << 4);
            }
        }
        const int bs = 8 * (is & 3);
        const int by = (r[1] >> bs) & 0xFF;
        const int bz = (r[2] >> bs) & 0xFF;
        const int bw = (r[3] >> bs) & 0xFF;
        int sc = 0, mm = 0;
        if (is < 4) {
            sc = by & 63;
            mm = bz & 63;
        } else {
            sc = (bw & 0x0F) | ((by >> 6) << 4);
            mm = (bw >> 4) | ((bz >> 6) << 4);
        }
        o.sc0 = sc;
        o.dw = f32_from_f16(static_cast<uint16_t>(r[0] & 0xFFFF));
        const float dmy = f32_from_f16(static_cast<uint16_t>((r[0] >> 16) & 0xFFFF));
        o.mw = dmy * static_cast<float>(mm);
    } else {
        const int2 v0 = iq4_table_lookup_gfx906(r[2], kvalues_iq4nl);
        const int2 v1 = iq4_table_lookup_gfx906(r[3], kvalues_iq4nl);
        const int2 v2 = iq4_table_lookup_gfx906(r[4], kvalues_iq4nl);
        const int2 v3 = iq4_table_lookup_gfx906(r[5], kvalues_iq4nl);
        o.w[0] = v0.x; o.w[4] = v0.y;
        o.w[1] = v1.x; o.w[5] = v1.y;
        o.w[2] = v2.x; o.w[6] = v2.y;
        o.w[3] = v3.x; o.w[7] = v3.y;
        const int scl = (r[1] >> (8 * (is >> 1))) & 0xFF;
        const int sch = (r[0] >> 16) & 0xFFFF;
        const int ls = ((scl >> (4 * (is & 1))) & 0x0F) | (((sch >> (2 * is)) & 3) << 4);
        o.dw = f32_from_f16(static_cast<uint16_t>(r[0] & 0xFFFF)) * static_cast<float>(ls - 32);
    }
}

/* One column term of a decoded sub-block: the legacy planar-fullk / `dot_unpacked_sub32_v4` arithmetic. */
template <uint32_t Q>
__device__ __forceinline__ float m10_term(const M10Dec& o, int4 x0, int4 x1, float2 xds) noexcept {
    if constexpr (Q == kMmvqM10PlanarQ6K) {
        int s0 = 0, s1 = 0;
        s0 = vega_sdot4(o.w[0], x0.x, s0); s0 = vega_sdot4(o.w[1], x0.y, s0);
        s0 = vega_sdot4(o.w[2], x0.z, s0); s0 = vega_sdot4(o.w[3], x0.w, s0);
        s1 = vega_sdot4(o.w[4], x1.x, s1); s1 = vega_sdot4(o.w[5], x1.y, s1);
        s1 = vega_sdot4(o.w[6], x1.z, s1); s1 = vega_sdot4(o.w[7], x1.w, s1);
        const int scaled = __mul24(s0, o.sc0) + __mul24(s1, o.sc1);
        return static_cast<float>(scaled) * (o.dw * xds.x);
    } else {
        return dot_unpacked_sub32_v4<Q>(o.w, o.sc0, o.sc1, o.dw, o.mw, x0, x1, xds);
    }
}

/* Decode one sub-block exactly like `unpack_subblock32` (or the planar fullk body) and accumulate all columns. */
template <uint32_t Q, int NCOLS>
__device__ __forceinline__ void m10_dot(const int* __restrict__ r, int lane, int sub32, int ncols_actual,
                                        const int4 (&xq0)[NCOLS][kM10NSub], const int4 (&xq1)[NCOLS][kM10NSub],
                                        const float2 (&xds)[NCOLS][kM10NSub], float (&acc)[NCOLS]) noexcept {
    M10Dec dec;
    m10_decode<Q>(r, lane, dec);
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            acc[c] = vega_fadd_rn(acc[c], m10_term<Q>(dec, xq0[c][sub32], xq1[c][sub32], xds[c][sub32]));
        }
    }
}

/* Issue the first `P` sub-block loads of a row (before the activation-staging barrier). */
template <uint32_t Q, int BUDGET>
__device__ __forceinline__ void m10_issue(const MmvqM10Mat& m, int row, int lane, int (&raw)[BUDGET]) noexcept {
    using Pp = M10Pipe<Q, BUDGET>;
#pragma unroll
    for (int i = 0; i < Pp::P; ++i) m10_load<Q>(m, row, lane + 16 * i, &raw[(i % Pp::S) * Pp::R]);
}

/* Walk all 5 sub-blocks of the lane in legacy order, keeping `P` loads in flight. */
template <uint32_t Q, int BUDGET, int NCOLS>
__device__ __forceinline__ void m10_drain(const MmvqM10Mat& m, int row, int lane, int (&raw)[BUDGET],
                                          int ncols_actual,
                                          const int4 (&xq0)[NCOLS][kM10NSub], const int4 (&xq1)[NCOLS][kM10NSub],
                                          const float2 (&xds)[NCOLS][kM10NSub], float (&acc)[NCOLS]) noexcept {
    using Pp = M10Pipe<Q, BUDGET>;
#pragma unroll
    for (int i = 0; i < kM10NIter; ++i) {
        if (i + Pp::P < kM10NIter) {
            m10_load<Q>(m, row, lane + 16 * (i + Pp::P), &raw[((i + Pp::P) % Pp::S) * Pp::R]);
        }
        m10_dot<Q, NCOLS>(&raw[(i % Pp::S) * Pp::R], lane, lane + 16 * i, ncols_actual, xq0, xq1, xds, acc);
    }
}

#define M10_QUANT_SWITCH(QV, BODY)                                                              \
    switch (QV) {                                                                               \
        case VEGA_QUANT_Q4_K: { constexpr uint32_t kQ = VEGA_QUANT_Q4_K; BODY; } break;         \
        case VEGA_QUANT_Q5_K: { constexpr uint32_t kQ = VEGA_QUANT_Q5_K; BODY; } break;         \
        case VEGA_QUANT_IQ4_XS: { constexpr uint32_t kQ = VEGA_QUANT_IQ4_XS; BODY; } break;     \
        case kMmvqM10PlanarQ6K: { constexpr uint32_t kQ = kMmvqM10PlanarQ6K; BODY; } break;     \
        default: break;                                                                         \
    }

template <int NCOLS, int THREADS>
__device__ __forceinline__ void m10_stage_x(const block_q8_1* __restrict__ x_q8_1, int ncols_actual,
                                            int4 (&xq0)[NCOLS][kM10NSub], int4 (&xq1)[NCOLS][kM10NSub],
                                            float2 (&xds)[NCOLS][kM10NSub]) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int total = ncols_actual * kM10NSub;
    for (int idx = tid; idx < total; idx += THREADS) {
        const int c = idx / kM10NSub;
        const int b = idx - c * kM10NSub;
        stage_q8_1_to_lds(x_q8_1[static_cast<size_t>(c) * kM10NSub + b], xq0[c][b], xq1[c][b], xds[c][b]);
    }
}

/*
 * Multi-matrix full-K MMVQ: 1..3 matrices of any of `Q4_K` / `Q5_K` / `IQ4_XS` / planar `Q6_K` sharing one staged
 * `x_q8_1` in ONE launch (GDN `qkv + z`, QSA `q + k + v`). `THREADS / 16` rows per CTA; every CTA serves one
 * matrix (CTA-uniform quant switch). Weight loads for the first `P` sub-blocks are issued before the staging
 * barrier, the rest `P` ahead of the dot products.
 */
template <int NCOLS, int BUDGET, int THREADS>
__global__ void __launch_bounds__(THREADS)
mmvq_m10_multi_kernel(MmvqM10Mat m0, MmvqM10Mat m1, MmvqM10Mat m2, int n_mats,
                      const block_q8_1* __restrict__ x_q8_1, int ncols_actual) {
    __shared__ __align__(16) int4 s_xq0[NCOLS][kM10NSub];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kM10NSub];
    __shared__ __align__(16) float2 s_xds[NCOLS][kM10NSub];

    const int bx = static_cast<int>(blockIdx.x);
    const int mi = (n_mats > 2 && bx >= static_cast<int>(m2.cta_begin)) ? 2
                 : ((n_mats > 1 && bx >= static_cast<int>(m1.cta_begin)) ? 1 : 0);
    const MmvqM10Mat m = (mi == 0) ? m0 : ((mi == 1) ? m1 : m2);

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = (bx - static_cast<int>(m.cta_begin)) * (THREADS / 16) + sw;
    const bool valid = row < static_cast<int>(m.n_out);

    int raw[BUDGET];
    if (valid) {
        M10_QUANT_SWITCH(m.quant, (m10_issue<kQ, BUDGET>(m, row, lane, raw)))
    }
    m10_stage_x<NCOLS, THREADS>(x_q8_1, ncols_actual, s_xq0, s_xq1, s_xds);
    __syncthreads();
    if (!valid) return;

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;
    M10_QUANT_SWITCH(m.quant, (m10_drain<kQ, BUDGET, NCOLS>(m, row, lane, raw, ncols_actual,
                                                             s_xq0, s_xq1, s_xds, acc)))

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            const float sum = mmvq_subwarp16_sum(acc[c]);
            if (lane == 0) m.y[static_cast<size_t>(c) * m.n_out + row] = sum;
        }
    }
}

/*
 * K-tiled variant (3+ column chunks): iteration `i` of every lane uses exactly the 16 sub-blocks
 * `16 i .. 16 i + 15`, so `x` is staged one 16-block tile at a time into a double buffer (10 KiB LDS at
 * NCOLS = 8 instead of 25.6 KiB for full-K staging) with one barrier per tile, and the weights are loaded and
 * decoded per iteration without a prefetch ring: 58-64 VGPRs -> 4 waves/SIMD hide the latency at 3..8 columns
 * where the hoisted kernel's 2 waves/SIMD cannot. Also accepts AoS `Q6_K` (legacy `unpack_subblock32`).
 */
template <uint32_t Q, int NCOLS>
__device__ __forceinline__ void m10_kt_step(const MmvqM10Mat& m, int row, int lane, int sub32, int ncols_actual,
                                            const int4 (&xq0)[NCOLS][16], const int4 (&xq1)[NCOLS][16],
                                            const float2 (&xds)[NCOLS][16], float (&acc)[NCOLS]) noexcept {
    M10Dec dec;
    if constexpr (Q == VEGA_QUANT_Q6_K) {
        const uint8_t* row_ptr =
            static_cast<const uint8_t*>(m.w) + static_cast<size_t>(row) * (kM10Nb * sizeof(block_q6_K));
        dec.mw = 0.0f;
        unpack_subblock32<VEGA_QUANT_Q6_K>(row_ptr, sub32, dec.w, dec.sc0, dec.sc1, dec.dw, dec.mw);
    } else {
        int raw[M10Raw<Q>::R];
        m10_load<Q>(m, row, sub32, raw);
        m10_decode<Q>(raw, lane, dec);
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            if constexpr (Q == VEGA_QUANT_Q6_K) {
                acc[c] = vega_fadd_rn(acc[c], dot_unpacked_sub32_v4<VEGA_QUANT_Q6_K>(
                                                  dec.w, dec.sc0, dec.sc1, dec.dw, dec.mw, xq0[c][lane],
                                                  xq1[c][lane], xds[c][lane]));
            } else {
                acc[c] = vega_fadd_rn(acc[c], m10_term<Q>(dec, xq0[c][lane], xq1[c][lane], xds[c][lane]));
            }
        }
    }
}

/* `AOS6`: also compile the AoS `Q6_K` case (its unaligned 16-bit loads cost ~20 VGPRs, so only launches that
 * contain an AoS `Q6_K` matrix instantiate it). */
#define M10_KT_QUANT_SWITCH(AOS6, QV, BODY)                                                     \
    switch (QV) {                                                                               \
        case VEGA_QUANT_Q4_K: { constexpr uint32_t kQ = VEGA_QUANT_Q4_K; BODY; } break;         \
        case VEGA_QUANT_Q5_K: { constexpr uint32_t kQ = VEGA_QUANT_Q5_K; BODY; } break;         \
        case VEGA_QUANT_IQ4_XS: { constexpr uint32_t kQ = VEGA_QUANT_IQ4_XS; BODY; } break;     \
        case VEGA_QUANT_Q6_K:                                                                   \
            if constexpr (AOS6) { constexpr uint32_t kQ = VEGA_QUANT_Q6_K; BODY; } break;       \
        case kMmvqM10PlanarQ6K: { constexpr uint32_t kQ = kMmvqM10PlanarQ6K; BODY; } break;     \
        default: break;                                                                         \
    }

/* Stage x tile `tile` (16 sub-blocks x `ncols_actual` columns) with threads `0 .. 16 * ncols_actual - 1`. */
template <int NCOLS>
__device__ __forceinline__ void m10_kt_stage(const block_q8_1* __restrict__ x_q8_1, int ncols_actual, int tid,
                                             int tile, int4 (&xq0)[NCOLS][16], int4 (&xq1)[NCOLS][16],
                                             float2 (&xds)[NCOLS][16]) noexcept {
    if (tid < ncols_actual * 16) {
        const int c = tid >> 4;
        const int b = tid & 15;
        stage_q8_1_to_lds(x_q8_1[static_cast<size_t>(c) * kM10NSub + 16 * tile + b], xq0[c][b], xq1[c][b],
                          xds[c][b]);
    }
}

/* The K loop of the K-tiled kernels, for one CTA-uniform quant type (the barriers sit inside the caller's quant
 * switch, which every thread of the CTA takes identically). */
template <uint32_t Q, int NCOLS>
__device__ __forceinline__ void m10_kt_body(const MmvqM10Mat& m, int row, bool valid, int lane, int tid,
                                            const block_q8_1* __restrict__ x_q8_1, int ncols_actual,
                                            int4 (&xq0)[2][NCOLS][16], int4 (&xq1)[2][NCOLS][16],
                                            float2 (&xds)[2][NCOLS][16], float (&acc)[NCOLS]) noexcept {
    m10_kt_stage<NCOLS>(x_q8_1, ncols_actual, tid, 0, xq0[0], xq1[0], xds[0]);
    __syncthreads();
#pragma unroll 1
    for (int i = 0; i < kM10NIter; ++i) {
        const int buf = i & 1;
        if (i + 1 < kM10NIter) {
            m10_kt_stage<NCOLS>(x_q8_1, ncols_actual, tid, i + 1, xq0[buf ^ 1], xq1[buf ^ 1], xds[buf ^ 1]);
        }
        if (valid) m10_kt_step<Q, NCOLS>(m, row, lane, lane + 16 * i, ncols_actual, xq0[buf], xq1[buf], xds[buf], acc);
        __syncthreads();
    }
}

template <int NCOLS, bool AOS6>
__global__ void __launch_bounds__(256)
mmvq_m10_multi_kt_kernel(MmvqM10Mat m0, MmvqM10Mat m1, MmvqM10Mat m2, int n_mats,
                         const block_q8_1* __restrict__ x_q8_1, int ncols_actual) {
    __shared__ __align__(16) int4 s_xq0[2][NCOLS][16];
    __shared__ __align__(16) int4 s_xq1[2][NCOLS][16];
    __shared__ __align__(16) float2 s_xds[2][NCOLS][16];

    const int bx = static_cast<int>(blockIdx.x);
    const int mi = (n_mats > 2 && bx >= static_cast<int>(m2.cta_begin)) ? 2
                 : ((n_mats > 1 && bx >= static_cast<int>(m1.cta_begin)) ? 1 : 0);
    const MmvqM10Mat m = (mi == 0) ? m0 : ((mi == 1) ? m1 : m2);

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = (bx - static_cast<int>(m.cta_begin)) * 16 + sw;
    const bool valid = row < static_cast<int>(m.n_out);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;
    M10_KT_QUANT_SWITCH(AOS6, m.quant, (m10_kt_body<kQ, NCOLS>(m, row, valid, lane, tid, x_q8_1, ncols_actual,
                                                                 s_xq0, s_xq1, s_xds, acc)))
    if (!valid) return;
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            const float sum = mmvq_subwarp16_sum(acc[c]);
            if (lane == 0) m.y[static_cast<size_t>(c) * m.n_out + row] = sum;
        }
    }
}

/* Per-device last-arriver counters for the fused shared-expert kernel: every launch adds exactly 8 to each
 * 32-row group, so `old % 8 == 7` marks the last CTA of a group without ever resetting (zero at module load).
 * Requires the shared-expert launches on one device to be stream-ordered: VegaRT runs one compute stream per
 * stage and stage == device, so two launches never overlap. */
constexpr int kM10ShexpMaxGroups = 64;
__device__ uint32_t g_m10_shexp_group_counters[kM10ShexpMaxGroups];

/* Legacy `swiglu_quantize_q8_1_kernel` math (quantize_act.cu, `-ffp-contract=off`). */
__device__ __forceinline__ float m10_swiglu(float g, float u) noexcept {
#pragma clang fp contract(off)
    const double gd = static_cast<double>(g);
    return static_cast<float>(gd / (1.0 + exp(-gd))) * u;
}

__device__ __forceinline__ void m10_quantize_q8_1_lane(float xi, block_q8_1& blk, int lane32) noexcept {
#pragma clang fp contract(off)
    const float amax = subwave32_max(fabsf(xi));
    const float sum = subwave32_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    blk.qs[lane32] = q8_1_quant(xi, d, amax);
    if (lane32 == 0) blk.ds = q8_1_ds(d, sum);
}

/* Activation LDS of the hoisted (full-K) and K-tiled (double-buffered 16-block tiles) shared-expert kernels. */
template <int NCOLS, bool KT> struct M10ShexpLds;
template <int NCOLS> struct M10ShexpLds<NCOLS, false> {
    alignas(16) int4 xq0[NCOLS][kM10NSub];
    alignas(16) int4 xq1[NCOLS][kM10NSub];
    alignas(16) float2 xds[NCOLS][kM10NSub];
};
template <int NCOLS> struct M10ShexpLds<NCOLS, true> {
    alignas(16) int4 xq0[2][NCOLS][16];
    alignas(16) int4 xq1[2][NCOLS][16];
    alignas(16) float2 xds[2][NCOLS][16];
};

/*
 * Fused shared expert `gate + up + SwiGLU + Q8_1` (`n_in = 2560`) in ONE launch: 128-thread CTAs of 8 rows, the
 * first `n_out / 8` CTAs on `gate`, the rest on `up` (CTA-uniform matrix and quant type). Each CTA writes its raw
 * row sums to `gate.y` / `up.y` (exactly the legacy `shexp_g` / `shexp_u`); the last of the 8 CTAs (4 gate +
 * 4 up) covering a 32-row group applies the legacy SwiGLU and quantizes the group to `Q8_1` with the legacy
 * sub-wave reductions. `KT`: K-tiled x (3..8 columns), else full-K x + hoisted weight ring (1..2 columns).
 */
template <int NCOLS, bool KT>
__global__ void __launch_bounds__(128)
mmvq_m10_shexp_kernel(MmvqM10Mat g, MmvqM10Mat u, const block_q8_1* __restrict__ x_q8_1,
                      block_q8_1* __restrict__ hq, int ncols_actual) {
    __shared__ M10ShexpLds<NCOLS, KT> lds;
    __shared__ int s_last;

    const int n_out = static_cast<int>(g.n_out);
    const int n_cta = n_out >> 3;
    const int bx = static_cast<int>(blockIdx.x);
    const bool is_up = bx >= n_cta;
    const MmvqM10Mat m = is_up ? u : g;
    const int lb = is_up ? (bx - n_cta) : bx;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 15;
    const int row = lb * 8 + (tid >> 4);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;
    if constexpr (KT) {
        M10_KT_QUANT_SWITCH(false, m.quant, (m10_kt_body<kQ, NCOLS>(m, row, true, lane, tid, x_q8_1, ncols_actual,
                                                                      lds.xq0, lds.xq1, lds.xds, acc)))
    } else {
        int raw[40];
        M10_QUANT_SWITCH(m.quant, (m10_issue<kQ, 40>(m, row, lane, raw)))
        m10_stage_x<NCOLS, 128>(x_q8_1, ncols_actual, lds.xq0, lds.xq1, lds.xds);
        __syncthreads();
        M10_QUANT_SWITCH(m.quant, (m10_drain<kQ, 40, NCOLS>(m, row, lane, raw, ncols_actual,
                                                             lds.xq0, lds.xq1, lds.xds, acc)))
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            const float sum = mmvq_subwarp16_sum(acc[c]);
            if (lane == 0) m.y[static_cast<size_t>(c) * n_out + row] = sum;
        }
    }
    __threadfence();
    __syncthreads();
    const int grp = lb >> 2;
    if (tid == 0) {
        const uint32_t old = atomicAdd(&g_m10_shexp_group_counters[grp], 1u);
        s_last = ((old & 7u) == 7u) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) return;
    __threadfence();

    const int lane32 = tid & 31;
    const int n_blk = n_out >> 5;
#pragma unroll
    for (int pass = 0; pass < (NCOLS + 3) / 4; ++pass) {
        const int c = pass * 4 + (tid >> 5);
        if (c < ncols_actual) {
            const size_t idx = static_cast<size_t>(c) * n_out + grp * 32 + lane32;
            const float xi = m10_swiglu(g.y[idx], u.y[idx]);
            m10_quantize_q8_1_lane(xi, hq[static_cast<size_t>(c) * n_blk + grp], lane32);
        }
    }
}

/*
 * Fused shared-expert down (SoA `Q8_0`, `n_in = 640`) + routed-MoE combine with every weight, expert-output and
 * route-weight load issued before the activation-staging barrier (`n_sub = 20`, 5 sub-blocks per 4-lane group).
 * Same arithmetic order as `mmvq_soa_q80_sw4_moe_combine_kernel`.
 */
template <int NCOLS, int THREADS>
__global__ void __launch_bounds__(THREADS)
mmvq_m10_soa_q80_combine_kernel(VegaSoaQ80View view, const block_q8_1* __restrict__ x_q8_1,
                                const float* __restrict__ expert_out, const float* __restrict__ weights,
                                int top_k, const float* __restrict__ shared_gate, float* __restrict__ dst,
                                int ncols_actual) {
    constexpr int kRowsPerBlk = THREADS / 4;
    constexpr int kNSub = 20;
    constexpr int kIt = kNSub / 4;
    constexpr int kPairs = (NCOLS * kRowsPerBlk + THREADS - 1) / THREADS; /* (c, r) outputs per thread */
    constexpr int kMaxK = 10;
    __shared__ __align__(16) int4 s_xq0[NCOLS][kNSub];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kNSub];
    __shared__ float s_xd[NCOLS][kNSub];
    __shared__ float s_sh[NCOLS][kRowsPerBlk];
    __shared__ float s_w[NCOLS][kMaxK];
    __shared__ float s_gate[NCOLS];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 2;
    const int lane = tid & 3;
    const int n_out = static_cast<int>(view.n_out);
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerBlk;
    const int row = base_row + sw;
    const bool valid = row < n_out;

    /* 1. Weights for all 5 sub-blocks of this lane. */
    int4 w0[kIt], w1[kIt];
    uint16_t wd[kIt];
    if (valid) {
        const size_t row_base = static_cast<size_t>(row) * kNSub;
#pragma unroll
        for (int i = 0; i < kIt; ++i) {
            const size_t blk = row_base + lane + 4 * i;
            const int4* wq = reinterpret_cast<const int4*>(view.qs + blk * 32);
            w0[i] = wq[0];
            w1[i] = wq[1];
            wd[i] = view.d[blk];
        }
    }
    /* 2. Routed expert outputs for this thread's (c, r) outputs. */
    float e[kPairs][kMaxK];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        const int idx = tid + p * THREADS;
        const int c = idx / kRowsPerBlk;
        const int r = idx & (kRowsPerBlk - 1);
        const int out_row = base_row + r;
        if (c < ncols_actual && out_row < n_out) {
            const float* e_c = expert_out + (static_cast<size_t>(c) * top_k) * n_out + out_row;
#pragma unroll
            for (int k = 0; k < kMaxK; ++k) e[p][k] = (k < top_k) ? e_c[static_cast<size_t>(k) * n_out] : 0.0f;
        }
    }
    /* 3. Route weights + shared gate + activations. */
    {
        const int total_w = ncols_actual * top_k;
        for (int idx = tid; idx < total_w; idx += THREADS) {
            const int c = idx / top_k;
            const int k = idx - c * top_k;
            s_w[c][k] = weights[idx];
        }
        if (tid < ncols_actual) {
            s_gate[tid] = (shared_gate != nullptr) ? (1.0f / (1.0f + expf(-shared_gate[tid]))) : 1.0f;
        }
        const int total_blks = ncols_actual * kNSub;
        for (int idx = tid; idx < total_blks; idx += THREADS) {
            const int c = idx / kNSub;
            const int b = idx - c * kNSub;
            const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * kNSub + b];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_xd[c][b] = __half2float(__low2half(xb.ds));
        }
    }
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;
    if (valid) {
#pragma unroll
        for (int i = 0; i < kIt; ++i) {
            const int sub32 = lane + 4 * i;
            const float dw = f32_from_f16(wd[i]);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (c < ncols_actual) {
                    const int4 x0 = s_xq0[c][sub32];
                    const int4 x1 = s_xq1[c][sub32];
                    int sumi = 0;
                    sumi = vega_sdot4(w0[i].x, x0.x, sumi); sumi = vega_sdot4(w0[i].y, x0.y, sumi);
                    sumi = vega_sdot4(w0[i].z, x0.z, sumi); sumi = vega_sdot4(w0[i].w, x0.w, sumi);
                    sumi = vega_sdot4(w1[i].x, x1.x, sumi); sumi = vega_sdot4(w1[i].y, x1.y, sumi);
                    sumi = vega_sdot4(w1[i].z, x1.z, sumi); sumi = vega_sdot4(w1[i].w, x1.w, sumi);
                    acc[c] = vega_fadd_rn(acc[c], static_cast<float>(sumi) * (dw * s_xd[c][sub32]));
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (c < ncols_actual) {
            const float sum = mmvq_subwarp4_sum(acc[c]);
            if (lane == 0) s_sh[c][sw] = sum;
        }
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        const int idx = tid + p * THREADS;
        const int c = idx / kRowsPerBlk;
        const int r = idx & (kRowsPerBlk - 1);
        const int out_row = base_row + r;
        if (c < ncols_actual && out_row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < kMaxK; ++k) {
                if (k < top_k) sum = fmaf(s_w[c][k], e[p][k], sum);
            }
            sum = fmaf(s_gate[c], s_sh[c][r], sum);
            dst[static_cast<size_t>(c) * n_out + out_row] = sum;
        }
    }
}

/*
 * SoA `Q8_0` 16-lane MMVQ for `n_in = 6144` (`gdn_out` / `qsa_out`): `PF` sub-blocks of weights stay in flight
 * across the activation tiles (issued before each tile's staging barrier). Legacy K order (`sub32 = lane + 16 i`)
 * and legacy tile sizes.
 */
template <int NCOLS, int PF, int THREADS>
__global__ void __launch_bounds__(THREADS)
mmvq_m10_soa_q80_sw16_kernel(VegaSoaQ80View view, const block_q8_1* __restrict__ x_q8_1,
                             float* __restrict__ y, int ncols_actual) {
    constexpr int kNSub = 192;
    constexpr int kNIt = kNSub / 16;
    constexpr int kTile = (NCOLS <= 4) ? 64 : 32;
    constexpr int kItPerTile = kTile / 16;
    constexpr int kS = PF + 1;
    constexpr int kRows = THREADS / 16;
    __shared__ __align__(16) int4 s_xq0[NCOLS][kTile];
    __shared__ __align__(16) int4 s_xq1[NCOLS][kTile];
    __shared__ float s_xd[NCOLS][kTile];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * kRows + sw;
    const bool valid = row < static_cast<int>(view.n_out);
    const size_t row_base = static_cast<size_t>(valid ? row : 0) * kNSub;

    int4 w0[kS], w1[kS];
    uint16_t wd[kS];
    auto load = [&](int i) {
        const size_t blk = row_base + lane + 16 * i;
        const int4* wq = reinterpret_cast<const int4*>(view.qs + blk * 32);
        w0[i % kS] = wq[0];
        w1[i % kS] = wq[1];
        wd[i % kS] = view.d[blk];
    };
    if (valid) {
#pragma unroll
        for (int i = 0; i < PF; ++i) load(i);
    }

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

#pragma unroll
    for (int t = 0; t < kNSub / kTile; ++t) {
        const int k0 = t * kTile;
        const int total_blks = ncols_actual * kTile;
        for (int idx = tid; idx < total_blks; idx += THREADS) {
            const int c = idx / kTile;
            const int b = idx - c * kTile;
            const block_q8_1& xb = x_q8_1[static_cast<size_t>(c) * kNSub + k0 + b];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_xq0[c][b] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_xq1[c][b] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_xd[c][b] = __half2float(__low2half(xb.ds));
        }
        __syncthreads();
        if (valid) {
#pragma unroll
            for (int j = 0; j < kItPerTile; ++j) {
                const int i = t * kItPerTile + j;
                if (i + PF < kNIt) load(i + PF);
                const int jj = lane + 16 * j;
                const float dw = f32_from_f16(wd[i % kS]);
                const int4 cw0 = w0[i % kS];
                const int4 cw1 = w1[i % kS];
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    if (c < ncols_actual) {
                        const int4 x0 = s_xq0[c][jj];
                        const int4 x1 = s_xq1[c][jj];
                        int sumi = 0;
                        sumi = vega_sdot4(cw0.x, x0.x, sumi); sumi = vega_sdot4(cw0.y, x0.y, sumi);
                        sumi = vega_sdot4(cw0.z, x0.z, sumi); sumi = vega_sdot4(cw0.w, x0.w, sumi);
                        sumi = vega_sdot4(cw1.x, x1.x, sumi); sumi = vega_sdot4(cw1.y, x1.y, sumi);
                        sumi = vega_sdot4(cw1.z, x1.z, sumi); sumi = vega_sdot4(cw1.w, x1.w, sumi);
                        acc[c] = vega_fadd_rn(acc[c], static_cast<float>(sumi) * (dw * s_xd[c][jj]));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c < ncols_actual) {
                const float sum = mmvq_subwarp16_sum(acc[c]);
                if (lane == 0) y[static_cast<size_t>(c) * view.n_out + row] = sum;
            }
        }
    }
}

} /* anonymous namespace */

VegaStatus launch_mmvq_wave64(uint32_t quant_type, const void* weights, const block_q8_1* x_q8_1,
                              float* y, int n_in, int n_out, int ncols, hipStream_t stream) noexcept {
    if (ncols <= 0 || n_out <= 0) return VEGA_OK;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || n_in <= 0 || (n_in & 31) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    const bool needs_256 = (quant_type == VEGA_QUANT_Q4_K || quant_type == VEGA_QUANT_Q5_K ||
                            quant_type == VEGA_QUANT_Q6_K || quant_type == VEGA_QUANT_IQ4_XS);
    if (needs_256 && (n_in & 255) != 0) return VEGA_ERR_INVALID_ARG;

    switch (quant_type) {
        case VEGA_QUANT_Q8_0:   return dispatch_mmvq_quant<VEGA_QUANT_Q8_0>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        case VEGA_QUANT_Q4_0:   return dispatch_mmvq_quant<VEGA_QUANT_Q4_0>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        case VEGA_QUANT_IQ4_NL: return dispatch_mmvq_quant<VEGA_QUANT_IQ4_NL>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        case VEGA_QUANT_Q4_K:   return dispatch_mmvq_quant<VEGA_QUANT_Q4_K>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        case VEGA_QUANT_Q5_K:   return dispatch_mmvq_quant<VEGA_QUANT_Q5_K>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        case VEGA_QUANT_Q6_K:   return dispatch_mmvq_quant<VEGA_QUANT_Q6_K>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        case VEGA_QUANT_IQ4_XS: return dispatch_mmvq_quant<VEGA_QUANT_IQ4_XS>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        default:                return VEGA_ERR_UNSUPPORTED;
    }
}

VegaStatus launch_mmvq_planar_q6k(const VegaPlanarQ6KView& view, const block_q8_1* x_q8_1,
                                  float* y, int ncols, const int32_t* row_idx, int n_out_override,
                                  hipStream_t stream) noexcept {
    return launch_mmvq_planar_q6k_impl(kM9Q6kFullk8, view, x_q8_1, y, ncols, row_idx, n_out_override,
                                       stream);
}

VegaStatus launch_mmvq_planar_q6k_impl(bool fullk8, const VegaPlanarQ6KView& view, const block_q8_1* x_q8_1,
                                       float* y, int ncols, const int32_t* row_idx, int n_out_override,
                                       hipStream_t stream) noexcept {
    if (ncols <= 0) return VEGA_OK;
    if (view.ql == nullptr || view.qh == nullptr || view.scales == nullptr || view.d == nullptr ||
        x_q8_1 == nullptr || y == nullptr || view.n_in == 0 || (view.n_in & 255u) != 0u ||
        view.n_out == 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    const bool indexed = (row_idx != nullptr);
    const int n_out_eff = indexed ? n_out_override : static_cast<int>(view.n_out);
    if (n_out_eff <= 0) return VEGA_OK;

    const int n_sub = static_cast<int>(view.n_in >> 5);
    const dim3 grid(static_cast<unsigned>((n_out_eff + kMmvqSw16RowsPerBlock - 1) / kMmvqSw16RowsPerBlock));
    const dim3 block(256);
    const dim3 grid512(static_cast<unsigned>((n_out_eff + 31) / 32));

    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 16) ? 16 : rem;
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * n_sub;
        float* y_c = y + static_cast<size_t>(col) * n_out_eff;
        /* M9: 512-thread `fullk<8>` for dense 5..8-column chunks and full 8-column indexed chunks (the
         * 5..7-column indexed draft head stays on the tiled kernel, where `fullk<8>` is not faster). */
        if (fullk8 && n_sub <= 80 && chunk > 4 && chunk <= 8 && (!indexed || chunk == 8)) {
            if (indexed) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_fullk_kernel<8, true, 512>), grid512, dim3(512), 0,
                                   stream, view, x_c, y_c, chunk, row_idx, n_out_eff);
            } else {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_fullk_kernel<8, false, 512>), grid512, dim3(512), 0,
                                   stream, view, x_c, y_c, chunk, nullptr, n_out_eff);
            }
        } else if (!indexed) {
            if (n_sub <= 80 && chunk == 1) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_fullk_kernel<1, false>), grid, block, 0, stream,
                                   view, x_c, y_c, 1, nullptr, n_out_eff);
            } else if (n_sub <= 80 && chunk == 2) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_fullk_kernel<2, false>), grid, block, 0, stream,
                                   view, x_c, y_c, 2, nullptr, n_out_eff);
            } else if (n_sub <= 80 && chunk <= 4) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_fullk_kernel<4, false>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, nullptr, n_out_eff);
            } else if (chunk == 1) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<1, false>), grid, block, 0, stream,
                                   view, x_c, y_c, 1, nullptr, n_out_eff);
            } else if (chunk == 2) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<2, false>), grid, block, 0, stream,
                                   view, x_c, y_c, 2, nullptr, n_out_eff);
            } else if (chunk <= 4) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<4, false>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, nullptr, n_out_eff);
            } else if (chunk <= 8) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<8, false>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, nullptr, n_out_eff);
            } else if (chunk <= 12) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<12, false>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, nullptr, n_out_eff);
            } else {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<16, false>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, nullptr, n_out_eff);
            }
        } else {
            if (n_sub <= 80 && chunk == 1) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_fullk_kernel<1, true>), grid, block, 0, stream,
                                   view, x_c, y_c, 1, row_idx, n_out_eff);
            } else if (n_sub <= 80 && chunk == 2) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_fullk_kernel<2, true>), grid, block, 0, stream,
                                   view, x_c, y_c, 2, row_idx, n_out_eff);
            } else if (n_sub <= 80 && chunk <= 4) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_fullk_kernel<4, true>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, row_idx, n_out_eff);
            } else if (chunk == 1) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<1, true>), grid, block, 0, stream,
                                   view, x_c, y_c, 1, row_idx, n_out_eff);
            } else if (chunk == 2) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<2, true>), grid, block, 0, stream,
                                   view, x_c, y_c, 2, row_idx, n_out_eff);
            } else if (chunk <= 4) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<4, true>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, row_idx, n_out_eff);
            } else if (chunk <= 8) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<8, true>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, row_idx, n_out_eff);
            } else if (chunk <= 12) {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<12, true>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, row_idx, n_out_eff);
            } else {
                hipLaunchKernelGGL((mmvq_planar_q6k_sw16_kernel<16, true>), grid, block, 0, stream,
                                   view, x_c, y_c, chunk, row_idx, n_out_eff);
            }
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_mmvq_planar_q6k_pair(const VegaPlanarQ6KView& v1, const VegaPlanarQ6KView& v2,
                                       const block_q8_1* x_q8_1, float* y1, float* y2, int ncols,
                                       hipStream_t stream) noexcept {
    if (ncols <= 0) return VEGA_OK;
    if (v1.ql == nullptr || v1.qh == nullptr || v1.scales == nullptr || v1.d == nullptr ||
        v2.ql == nullptr || v2.qh == nullptr || v2.scales == nullptr || v2.d == nullptr ||
        x_q8_1 == nullptr || y1 == nullptr || y2 == nullptr ||
        v1.n_in == 0 || (v1.n_in & 255u) != 0u || v1.n_in != v2.n_in ||
        v1.n_out == 0 || v2.n_out == 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int n_sub = static_cast<int>(v1.n_in >> 5);
    const bool use_half_cta = (n_sub <= 80 && (v1.n_out + v2.n_out) <= 2048u);
    const int b1_16 = static_cast<int>((v1.n_out + kMmvqSw16RowsPerBlock - 1) / kMmvqSw16RowsPerBlock);
    const int b2_16 = static_cast<int>((v2.n_out + kMmvqSw16RowsPerBlock - 1) / kMmvqSw16RowsPerBlock);
    const dim3 grid16(static_cast<unsigned>(b1_16 + b2_16));
    const dim3 block256(256);
    const int b1_8 = static_cast<int>((v1.n_out + 7u) / 8u);
    const int b2_8 = static_cast<int>((v2.n_out + 7u) / 8u);
    const dim3 grid8(static_cast<unsigned>(b1_8 + b2_8));
    const dim3 block128(128);

    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 16) ? 16 : rem;
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * n_sub;
        float* y1_c = y1 + static_cast<size_t>(col) * v1.n_out;
        float* y2_c = y2 + static_cast<size_t>(col) * v2.n_out;
        if (n_sub <= 80 && chunk <= 4) {
            if (use_half_cta) {
                if (chunk == 1) {
                    hipLaunchKernelGGL((mmvq_planar_q6k_pair_fullk_kernel<1, 128>), grid8, block128, 0, stream,
                                       v1, v2, x_c, y1_c, y2_c, 1, b1_8);
                } else if (chunk == 2) {
                    hipLaunchKernelGGL((mmvq_planar_q6k_pair_fullk_kernel<2, 128>), grid8, block128, 0, stream,
                                       v1, v2, x_c, y1_c, y2_c, 2, b1_8);
                } else {
                    hipLaunchKernelGGL((mmvq_planar_q6k_pair_fullk_kernel<4, 128>), grid8, block128, 0, stream,
                                       v1, v2, x_c, y1_c, y2_c, chunk, b1_8);
                }
            } else {
                if (chunk == 1) {
                    hipLaunchKernelGGL((mmvq_planar_q6k_pair_fullk_kernel<1, 256>), grid16, block256, 0, stream,
                                       v1, v2, x_c, y1_c, y2_c, 1, b1_16);
                } else if (chunk == 2) {
                    hipLaunchKernelGGL((mmvq_planar_q6k_pair_fullk_kernel<2, 256>), grid16, block256, 0, stream,
                                       v1, v2, x_c, y1_c, y2_c, 2, b1_16);
                } else {
                    hipLaunchKernelGGL((mmvq_planar_q6k_pair_fullk_kernel<4, 256>), grid16, block256, 0, stream,
                                       v1, v2, x_c, y1_c, y2_c, chunk, b1_16);
                }
            }
        } else if (chunk == 1) {
            hipLaunchKernelGGL((mmvq_planar_q6k_pair_sw16_kernel<1>), grid16, block256, 0, stream,
                               v1, v2, x_c, y1_c, y2_c, 1, b1_16);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((mmvq_planar_q6k_pair_sw16_kernel<2>), grid16, block256, 0, stream,
                               v1, v2, x_c, y1_c, y2_c, 2, b1_16);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((mmvq_planar_q6k_pair_sw16_kernel<4>), grid16, block256, 0, stream,
                               v1, v2, x_c, y1_c, y2_c, chunk, b1_16);
        } else if (chunk <= 8) {
            hipLaunchKernelGGL((mmvq_planar_q6k_pair_sw16_kernel<8>), grid16, block256, 0, stream,
                               v1, v2, x_c, y1_c, y2_c, chunk, b1_16);
        } else if (chunk <= 12) {
            hipLaunchKernelGGL((mmvq_planar_q6k_pair_sw16_kernel<12>), grid16, block256, 0, stream,
                               v1, v2, x_c, y1_c, y2_c, chunk, b1_16);
        } else {
            hipLaunchKernelGGL((mmvq_planar_q6k_pair_sw16_kernel<16>), grid16, block256, 0, stream,
                               v1, v2, x_c, y1_c, y2_c, chunk, b1_16);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_mmvq_soa_q80(const VegaSoaQ80View& view, const block_q8_1* x_q8_1,
                               float* y, int ncols, hipStream_t stream) noexcept {
    if (ncols <= 0) return VEGA_OK;
    if (view.qs == nullptr || view.d == nullptr || x_q8_1 == nullptr || y == nullptr ||
        view.n_in == 0 || (view.n_in & 31u) != 0u || view.n_out == 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int n_sub = static_cast<int>(view.n_in >> 5);
    const dim3 block(256);

    if (n_sub <= 24) {
        const dim3 grid128(static_cast<unsigned>((view.n_out + 31u) / 32u));
        const dim3 block128(128);
        const dim3 grid64(static_cast<unsigned>((view.n_out + 15u) / 16u));
        const dim3 block64(64);
        int col = 0;
        while (col < ncols) {
            const int rem = ncols - col;
            const int chunk = (rem >= 16) ? 16 : rem;
            const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * n_sub;
            float* y_c = y + static_cast<size_t>(col) * view.n_out;
            if (chunk == 1) {
                hipLaunchKernelGGL((mmvq_soa_q80_sw4_smallk_kernel<1, 64>), grid64, block64, 0, stream, view, x_c, y_c, 1);
            } else if (chunk == 2) {
                hipLaunchKernelGGL((mmvq_soa_q80_sw4_smallk_kernel<2, 64>), grid64, block64, 0, stream, view, x_c, y_c, 2);
            } else if (chunk <= 4) {
                hipLaunchKernelGGL((mmvq_soa_q80_sw4_smallk_kernel<4, 64>), grid64, block64, 0, stream, view, x_c, y_c, chunk);
            } else if (chunk <= 8) {
                hipLaunchKernelGGL((mmvq_soa_q80_sw4_smallk_kernel<8, 128>), grid128, block128, 0, stream, view, x_c, y_c, chunk);
            } else if (chunk <= 12) {
                hipLaunchKernelGGL((mmvq_soa_q80_sw4_smallk_kernel<12, 128>), grid128, block128, 0, stream, view, x_c, y_c, chunk);
            } else {
                hipLaunchKernelGGL((mmvq_soa_q80_sw4_smallk_kernel<16, 128>), grid128, block128, 0, stream, view, x_c, y_c, chunk);
            }
            col += chunk;
        }
        return status_from_hip(hipGetLastError());
    }

    const dim3 grid(static_cast<unsigned>((view.n_out + kMmvqSw16RowsPerBlock - 1) / kMmvqSw16RowsPerBlock));
    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 16) ? 16 : rem;
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * n_sub;
        float* y_c = y + static_cast<size_t>(col) * view.n_out;
        if (chunk == 1) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw16_kernel<1>), grid, block, 0, stream, view, x_c, y_c, 1);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw16_kernel<2>), grid, block, 0, stream, view, x_c, y_c, 2);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw16_kernel<4>), grid, block, 0, stream, view, x_c, y_c, chunk);
        } else if (chunk <= 8) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw16_kernel<8>), grid, block, 0, stream, view, x_c, y_c, chunk);
        } else if (chunk <= 12) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw16_kernel<12>), grid, block, 0, stream, view, x_c, y_c, chunk);
        } else {
            hipLaunchKernelGGL((mmvq_soa_q80_sw16_kernel<16>), grid, block, 0, stream, view, x_c, y_c, chunk);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_mmvq_q6k_pair(const void* w1, const void* w2, const block_q8_1* x_q8_1,
                                float* y1, float* y2, int n_in, int n_out, int ncols,
                                hipStream_t stream) noexcept {
    if (ncols <= 0 || n_out <= 0) return VEGA_OK;
    if (w1 == nullptr || w2 == nullptr || x_q8_1 == nullptr || y1 == nullptr || y2 == nullptr ||
        n_in <= 0 || (n_in & 255) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    const size_t row_bytes = quant_row_bytes(VEGA_QUANT_Q6_K, n_in);
    const int n_sub = n_in >> 5;
    const dim3 grid(static_cast<unsigned>((n_out + kMmvqSw16RowsPerBlock - 1) / kMmvqSw16RowsPerBlock));
    const dim3 block(256);

    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 16) ? 16 : rem;
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * n_sub;
        float* y1_c = y1 + static_cast<size_t>(col) * n_out;
        float* y2_c = y2 + static_cast<size_t>(col) * n_out;
        if (chunk == 1) {
            hipLaunchKernelGGL((mmvq_q6k_pair_sw16_kernel<1>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(w1), reinterpret_cast<const uint8_t*>(w2),
                               x_c, y1_c, y2_c, n_in, n_out, 1, row_bytes);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((mmvq_q6k_pair_sw16_kernel<2>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(w1), reinterpret_cast<const uint8_t*>(w2),
                               x_c, y1_c, y2_c, n_in, n_out, 2, row_bytes);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((mmvq_q6k_pair_sw16_kernel<4>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(w1), reinterpret_cast<const uint8_t*>(w2),
                               x_c, y1_c, y2_c, n_in, n_out, chunk, row_bytes);
        } else if (chunk <= 8) {
            hipLaunchKernelGGL((mmvq_q6k_pair_sw16_kernel<8>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(w1), reinterpret_cast<const uint8_t*>(w2),
                               x_c, y1_c, y2_c, n_in, n_out, chunk, row_bytes);
        } else if (chunk <= 12) {
            hipLaunchKernelGGL((mmvq_q6k_pair_sw16_kernel<12>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(w1), reinterpret_cast<const uint8_t*>(w2),
                               x_c, y1_c, y2_c, n_in, n_out, chunk, row_bytes);
        } else {
            hipLaunchKernelGGL((mmvq_q6k_pair_sw16_kernel<16>), grid, block, 0, stream,
                               reinterpret_cast<const uint8_t*>(w1), reinterpret_cast<const uint8_t*>(w2),
                               x_c, y1_c, y2_c, n_in, n_out, chunk, row_bytes);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_mmvq_soa_q80_moe_combine(const VegaSoaQ80View& view, const block_q8_1* x_q8_1,
                                           const float* expert_out, const float* weights, int top_k,
                                           const float* shared_gate, float* dst, int ncols,
                                           hipStream_t stream) noexcept {
    if (ncols <= 0) return VEGA_OK;
    if (view.qs == nullptr || view.d == nullptr || x_q8_1 == nullptr ||
        expert_out == nullptr || weights == nullptr || dst == nullptr ||
        view.n_in == 0 || (view.n_in & 31u) != 0u || view.n_out == 0 ||
        top_k <= 0 || (view.n_in >> 5) > 24u) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int n_sub = static_cast<int>(view.n_in >> 5);
    const dim3 grid128(static_cast<unsigned>((view.n_out + 31u) / 32u));
    const dim3 block128(128);
    const dim3 grid64(static_cast<unsigned>((view.n_out + 15u) / 16u));
    const dim3 block64(64);
    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        const int chunk = (rem >= 16) ? 16 : rem;
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * n_sub;
        const float* e_c = expert_out + (static_cast<size_t>(col) * top_k) * view.n_out;
        const float* w_c = weights + static_cast<size_t>(col) * top_k;
        const float* g_c = (shared_gate != nullptr) ? (shared_gate + col) : nullptr;
        float* d_c = dst + static_cast<size_t>(col) * view.n_out;
        if (chunk == 1) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw4_moe_combine_kernel<1, 64>), grid64, block64, 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, 1);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw4_moe_combine_kernel<2, 64>), grid64, block64, 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, 2);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw4_moe_combine_kernel<4, 64>), grid64, block64, 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, chunk);
        } else if (chunk <= 8) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw4_moe_combine_kernel<8, 128>), grid128, block128, 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, chunk);
        } else if (chunk <= 12) {
            hipLaunchKernelGGL((mmvq_soa_q80_sw4_moe_combine_kernel<12, 128>), grid128, block128, 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, chunk);
        } else {
            hipLaunchKernelGGL((mmvq_soa_q80_sw4_moe_combine_kernel<16, 128>), grid128, block128, 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, chunk);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}


/* ===================================== M10 (Wave 2A-2) launchers ===================================== */

MmvqM10Mat mmvq_m10_mat_aos(uint32_t quant_type, const void* w, int n_out, float* y) noexcept {
    MmvqM10Mat m{};
    m.w = w;
    m.y = y;
    m.quant = quant_type;
    m.n_out = (n_out > 0) ? static_cast<uint32_t>(n_out) : 0u;
    return m;
}

MmvqM10Mat mmvq_m10_mat_planar(const VegaPlanarQ6KView& view, float* y) noexcept {
    MmvqM10Mat m{};
    if (view.n_in != static_cast<uint32_t>(kMmvqM10NIn)) return m; /* unsupported -> `mmvq_m10_mat_ok` = false */
    m.w = view.ql;
    m.qh = view.qh;
    m.scales = view.scales;
    m.d = view.d;
    m.y = y;
    m.quant = kMmvqM10PlanarQ6K;
    m.n_out = view.n_out;
    return m;
}

bool mmvq_m10_mat_ok(const MmvqM10Mat& m, int n_in) noexcept {
    if (n_in != kMmvqM10NIn || m.w == nullptr || m.n_out == 0u) return false;
    switch (m.quant) {
        case VEGA_QUANT_Q4_K:
        case VEGA_QUANT_Q5_K:
        case VEGA_QUANT_IQ4_XS:
        case VEGA_QUANT_Q6_K: /* AoS: K-tiled kernels only */
            return true;
        case kMmvqM10PlanarQ6K:
            return m.qh != nullptr && m.scales != nullptr && m.d != nullptr;
        default:
            return false;
    }
}

namespace {

template <int BUDGET>
void m10_multi_launch(int chunk, const MmvqM10Mat (&mm)[3], int n_mats, unsigned grid,
                      const block_q8_1* x_c, hipStream_t stream) noexcept {
    if (chunk == 1) {
        hipLaunchKernelGGL((mmvq_m10_multi_kernel<1, BUDGET, 256>), dim3(grid), dim3(256), 0, stream,
                           mm[0], mm[1], mm[2], n_mats, x_c, 1);
    } else if (chunk == 2) {
        hipLaunchKernelGGL((mmvq_m10_multi_kernel<2, BUDGET, 256>), dim3(grid), dim3(256), 0, stream,
                           mm[0], mm[1], mm[2], n_mats, x_c, 2);
    } else if (chunk <= 4) {
        hipLaunchKernelGGL((mmvq_m10_multi_kernel<4, BUDGET, 256>), dim3(grid), dim3(256), 0, stream,
                           mm[0], mm[1], mm[2], n_mats, x_c, chunk);
    } else {
        hipLaunchKernelGGL((mmvq_m10_multi_kernel<8, BUDGET, 256>), dim3(grid), dim3(256), 0, stream,
                           mm[0], mm[1], mm[2], n_mats, x_c, chunk);
    }
}

template <bool AOS6>
void m10_multi_kt_launch(int chunk, const MmvqM10Mat (&mm)[3], int n_mats, unsigned grid,
                         const block_q8_1* x_c, hipStream_t stream) noexcept {
    if (chunk == 1) {
        hipLaunchKernelGGL((mmvq_m10_multi_kt_kernel<1, AOS6>), dim3(grid), dim3(256), 0, stream,
                           mm[0], mm[1], mm[2], n_mats, x_c, 1);
    } else if (chunk == 2) {
        hipLaunchKernelGGL((mmvq_m10_multi_kt_kernel<2, AOS6>), dim3(grid), dim3(256), 0, stream,
                           mm[0], mm[1], mm[2], n_mats, x_c, 2);
    } else if (chunk <= 4) {
        hipLaunchKernelGGL((mmvq_m10_multi_kt_kernel<4, AOS6>), dim3(grid), dim3(256), 0, stream,
                           mm[0], mm[1], mm[2], n_mats, x_c, chunk);
    } else {
        hipLaunchKernelGGL((mmvq_m10_multi_kt_kernel<8, AOS6>), dim3(grid), dim3(256), 0, stream,
                           mm[0], mm[1], mm[2], n_mats, x_c, chunk);
    }
}

template <bool KT>
void m10_shexp_launch(int chunk, const MmvqM10Mat& g, const MmvqM10Mat& u, unsigned grid,
                      const block_q8_1* x_c, block_q8_1* hq_c, hipStream_t stream) noexcept {
    if (chunk == 1) {
        hipLaunchKernelGGL((mmvq_m10_shexp_kernel<1, KT>), dim3(grid), dim3(128), 0, stream, g, u, x_c, hq_c, 1);
    } else if (chunk == 2) {
        hipLaunchKernelGGL((mmvq_m10_shexp_kernel<2, KT>), dim3(grid), dim3(128), 0, stream, g, u, x_c, hq_c, 2);
    } else if (chunk <= 4) {
        hipLaunchKernelGGL((mmvq_m10_shexp_kernel<4, KT>), dim3(grid), dim3(128), 0, stream, g, u, x_c, hq_c, chunk);
    } else {
        hipLaunchKernelGGL((mmvq_m10_shexp_kernel<8, KT>), dim3(grid), dim3(128), 0, stream, g, u, x_c, hq_c, chunk);
    }
}

template <int PF, int THREADS>
void m10_soa_launch(int chunk, const VegaSoaQ80View& view, const block_q8_1* x_c, float* y_c,
                    hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>((view.n_out + (THREADS / 16) - 1) / (THREADS / 16)));
    if (chunk == 1) {
        hipLaunchKernelGGL((mmvq_m10_soa_q80_sw16_kernel<1, PF, THREADS>), grid, dim3(THREADS), 0, stream,
                           view, x_c, y_c, 1);
    } else if (chunk == 2) {
        hipLaunchKernelGGL((mmvq_m10_soa_q80_sw16_kernel<2, PF, THREADS>), grid, dim3(THREADS), 0, stream,
                           view, x_c, y_c, 2);
    } else if (chunk <= 4) {
        hipLaunchKernelGGL((mmvq_m10_soa_q80_sw16_kernel<4, PF, THREADS>), grid, dim3(THREADS), 0, stream,
                           view, x_c, y_c, chunk);
    } else {
        hipLaunchKernelGGL((mmvq_m10_soa_q80_sw16_kernel<8, PF, THREADS>), grid, dim3(THREADS), 0, stream,
                           view, x_c, y_c, chunk);
    }
}

} /* anonymous namespace */

VegaStatus launch_mmvq_m10_multi_impl(int variant, const MmvqM10Mat* mats, int n_mats,
                                      const block_q8_1* x_q8_1, int ncols, hipStream_t stream) noexcept {
    if (ncols <= 0) return VEGA_OK;
    if (mats == nullptr || n_mats < 1 || n_mats > 3 || x_q8_1 == nullptr) return VEGA_ERR_INVALID_ARG;
    MmvqM10Mat base[3] = {};
    unsigned grid = 0;
    bool aos_q6k = false;
    for (int i = 0; i < n_mats; ++i) {
        if (!mmvq_m10_mat_ok(mats[i], kMmvqM10NIn) || mats[i].y == nullptr) return VEGA_ERR_INVALID_ARG;
        base[i] = mats[i];
        base[i].cta_begin = grid;
        grid += (mats[i].n_out + 15u) / 16u;
        aos_q6k = aos_q6k || mats[i].quant == VEGA_QUANT_Q6_K;
    }
    for (int i = n_mats; i < 3; ++i) base[i] = base[0];

    int col = 0;
    while (col < ncols) {
        const int chunk = (ncols - col >= 8) ? 8 : (ncols - col);
        MmvqM10Mat mm[3];
        for (int i = 0; i < 3; ++i) {
            mm[i] = base[i];
            mm[i].y = base[i].y + static_cast<size_t>(col) * base[i].n_out;
        }
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * (kMmvqM10NIn / 32);
        /* variant 1: hoisted (full-K x); 2: K-tiled; auto: hoisted for 1..2 columns, K-tiled for 3..8. The
         * hoisted kernel has no AoS `Q6_K` path. */
        const bool hoisted = !aos_q6k && (variant == 1 || (variant != 2 && chunk <= 2));
        if (hoisted) {
            m10_multi_launch<40>(chunk, mm, n_mats, grid, x_c, stream);
        } else if (aos_q6k) {
            m10_multi_kt_launch<true>(chunk, mm, n_mats, grid, x_c, stream);
        } else {
            m10_multi_kt_launch<false>(chunk, mm, n_mats, grid, x_c, stream);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_mmvq_m10_multi(const MmvqM10Mat* mats, int n_mats, const block_q8_1* x_q8_1, int ncols,
                                 hipStream_t stream) noexcept {
    return launch_mmvq_m10_multi_impl(kMmvqM10MultiVariant, mats, n_mats, x_q8_1, ncols, stream);
}

VegaStatus launch_mmvq_m10_shexp_impl(int variant, const MmvqM10Mat& gate, const MmvqM10Mat& up,
                                      const block_q8_1* x_q8_1, block_q8_1* hq, int ncols,
                                      hipStream_t stream) noexcept {
    if (ncols <= 0) return VEGA_OK;
    if (!mmvq_m10_mat_ok(gate, kMmvqM10NIn) || !mmvq_m10_mat_ok(up, kMmvqM10NIn) || gate.n_out != up.n_out ||
        gate.quant == VEGA_QUANT_Q6_K || up.quant == VEGA_QUANT_Q6_K || /* shared-expert Q6_K is planar */
        (gate.n_out & 31u) != 0u || (gate.n_out >> 5) > static_cast<uint32_t>(kM10ShexpMaxGroups) ||
        gate.y == nullptr || up.y == nullptr || x_q8_1 == nullptr || hq == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int n_out = static_cast<int>(gate.n_out);
    const unsigned grid = static_cast<unsigned>(2 * (n_out / 8));
    int col = 0;
    while (col < ncols) {
        const int chunk = (ncols - col >= 8) ? 8 : (ncols - col);
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * (kMmvqM10NIn / 32);
        MmvqM10Mat g_c = gate;
        MmvqM10Mat u_c = up;
        g_c.y = gate.y + static_cast<size_t>(col) * n_out;
        u_c.y = up.y + static_cast<size_t>(col) * n_out;
        block_q8_1* hq_c = hq + static_cast<size_t>(col) * (n_out / 32);
        /* variant 1: hoisted (full-K x); 2: K-tiled; auto: hoisted for 1..4 columns, K-tiled for 5..8. */
        const bool hoisted = variant == 1 || (variant != 2 && chunk <= 4);
        if (hoisted) {
            m10_shexp_launch<false>(chunk, g_c, u_c, grid, x_c, hq_c, stream);
        } else {
            m10_shexp_launch<true>(chunk, g_c, u_c, grid, x_c, hq_c, stream);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_mmvq_m10_shexp(const MmvqM10Mat& gate, const MmvqM10Mat& up, const block_q8_1* x_q8_1,
                                 block_q8_1* hq, int ncols, hipStream_t stream) noexcept {
    return launch_mmvq_m10_shexp_impl(kMmvqM10ShexpVariant, gate, up, x_q8_1, hq, ncols, stream);
}

VegaStatus launch_mmvq_soa_q80_moe_combine_impl(int variant, const VegaSoaQ80View& view, const block_q8_1* x_q8_1,
                                                const float* expert_out, const float* weights, int top_k,
                                                const float* shared_gate, float* dst, int ncols,
                                                hipStream_t stream) noexcept {
    if (variant <= 0 || view.n_in != 640u || top_k <= 0 || top_k > 10) {
        return launch_mmvq_soa_q80_moe_combine(view, x_q8_1, expert_out, weights, top_k, shared_gate, dst, ncols,
                                               stream);
    }
    if (ncols <= 0) return VEGA_OK;
    if (view.qs == nullptr || view.d == nullptr || x_q8_1 == nullptr || expert_out == nullptr ||
        weights == nullptr || dst == nullptr || view.n_out == 0u) {
        return VEGA_ERR_INVALID_ARG;
    }
    constexpr int kNSub = 20;
    const dim3 grid64(static_cast<unsigned>((view.n_out + 15u) / 16u));
    const dim3 grid128(static_cast<unsigned>((view.n_out + 31u) / 32u));
    int col = 0;
    while (col < ncols) {
        const int chunk = (ncols - col >= 8) ? 8 : (ncols - col);
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * kNSub;
        const float* e_c = expert_out + (static_cast<size_t>(col) * top_k) * view.n_out;
        const float* w_c = weights + static_cast<size_t>(col) * top_k;
        const float* g_c = (shared_gate != nullptr) ? (shared_gate + col) : nullptr;
        float* d_c = dst + static_cast<size_t>(col) * view.n_out;
        if (chunk == 1) {
            hipLaunchKernelGGL((mmvq_m10_soa_q80_combine_kernel<1, 64>), grid64, dim3(64), 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, 1);
        } else if (chunk == 2) {
            hipLaunchKernelGGL((mmvq_m10_soa_q80_combine_kernel<2, 64>), grid64, dim3(64), 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, 2);
        } else if (chunk <= 4) {
            hipLaunchKernelGGL((mmvq_m10_soa_q80_combine_kernel<4, 64>), grid64, dim3(64), 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, chunk);
        } else {
            hipLaunchKernelGGL((mmvq_m10_soa_q80_combine_kernel<8, 128>), grid128, dim3(128), 0, stream,
                               view, x_c, e_c, w_c, top_k, g_c, d_c, chunk);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_mmvq_soa_q80_impl(int variant, const VegaSoaQ80View& view, const block_q8_1* x_q8_1,
                                    float* y, int ncols, hipStream_t stream) noexcept {
    if (variant < 0 || view.n_in != 6144u) return launch_mmvq_soa_q80(view, x_q8_1, y, ncols, stream);
    if (ncols <= 0) return VEGA_OK;
    if (view.qs == nullptr || view.d == nullptr || x_q8_1 == nullptr || y == nullptr || view.n_out == 0u) {
        return VEGA_ERR_INVALID_ARG;
    }
    constexpr int kNSub = 192;
    int col = 0;
    while (col < ncols) {
        const int chunk = (ncols - col >= 8) ? 8 : (ncols - col);
        const block_q8_1* x_c = x_q8_1 + static_cast<size_t>(col) * kNSub;
        float* y_c = y + static_cast<size_t>(col) * view.n_out;
        /* variant 1: 2-deep prefetch; 2: 4-deep prefetch; auto: 4-deep for 1..2 columns, 2-deep for 3..8. */
        const bool deep = variant == 2 || (variant != 1 && chunk <= 2);
        if (deep) {
            m10_soa_launch<4, 256>(chunk, view, x_c, y_c, stream);
        } else {
            m10_soa_launch<2, 256>(chunk, view, x_c, y_c, stream);
        }
        col += chunk;
    }
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */
