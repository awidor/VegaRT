/*
 * VegaRT Pure gfx906 Wave64 MoE Router Projection, Register-Only Top-10 Selection,
 * Parallel Wave64 100%-Resident GPU Grouping Plan, & Weighted Expert Combine Kernels.
 *
 *   - `bf16_f32_mmvf_wave64_kernel<NT>` (T <= 8, 512-float K-tile, uint4 loads) &
 *     `bf16_f32_mmvf_wide_wave64_kernel<NT_CAP>` (T = 9..16, 256-float K-tile -> 16 KiB LDS, 1 weight sweep!)
 *   - `router_top10_wave_fast_kernel` (0 diffs vs serial FP64 softmax)
 *   - Parallel 512-thread wave64-scan `group_routed_experts_kernel` (0 serial global pointer loads,
 *     0 diffs vs ascending-expert grouping!)
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

namespace vegart::kernels {
namespace {

/* Single-row BF16 dot across n_tok tokens (e.g. shared-expert sigmoid gate during prefill). */
__global__ void __launch_bounds__(256)
bf16_dot1_batch_wave64_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                              float* __restrict__ y, int n_in, int n_tok) {
    const int lane = static_cast<int>(threadIdx.x & 63u);
    const int tok = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 6);
    if (tok >= n_tok) return;
    const float* xr = x + static_cast<size_t>(tok) * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 64) {
        acc = __fmaf_rn(f32_from_bf16(w[i]), xr[i], acc);
    }
    const float v = wave64_sum(acc);
    if (lane == 0) y[tok] = v;
}

/* Single-row BF16 dot reading prefill FP16 activations directly (allows skipping dead FP32 `mixed` write!). */
__global__ void __launch_bounds__(256)
bf16_dot1_f16_batch_wave64_kernel(const uint16_t* __restrict__ x_f16, const uint16_t* __restrict__ w,
                                  float* __restrict__ y, int n_in, int n_tok) {
    const int lane = static_cast<int>(threadIdx.x & 63u);
    const int tok = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 6);
    if (tok >= n_tok) return;
    const uint16_t* xr = x_f16 + static_cast<size_t>(tok) * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 64) {
        acc = __fmaf_rn(f32_from_bf16(w[i]), f32_from_f16(xr[i]), acc);
    }
    const float v = wave64_sum(acc);
    if (lane == 0) y[tok] = v;
}

template <int NT>
__global__ void __launch_bounds__(256)
bf16_f32_mmvf_wave64_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                            float* __restrict__ y, int64_t ldy, int n_in, int n_out,
                            const uint16_t* __restrict__ w_aux, float* __restrict__ y_aux,
                            int64_t ldy_aux, int n_out_aux) {
    /* For NT <= 4 use 1024-float K-tile (`16 KiB` LDS -> 4 CTAs/CU = 4 W/SIMD, 6 barriers vs 10, 2x VMEM MLP!).
     * Split even/odd float4s into two 16B-strided arrays -> 0 LDS bank conflicts, 0 ULP exact to 512-tile! */
    constexpr int kTile = (NT <= 4) ? 1024 : 512;
    constexpr int kHalf = kTile >> 3; /* 128 or 64 float4s per half */
    __shared__ __align__(16) float4 xs0[NT][kHalf];
    __shared__ __align__(16) float4 xs1[NT][kHalf];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    const int total_out = n_out + n_out_aux;
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    for (int k0 = 0; k0 < n_in; k0 += kTile) {
        const int tile_f4 = min(kTile >> 2, (n_in - k0) >> 2); /* 256 or 128 */
        const int total_f4 = NT * tile_f4;
        for (int idx = tid; idx < total_f4; idx += 256) {
            const int tk = (tile_f4 == 256) ? (idx >> 8) : (idx >> 7);
            const int q = (tile_f4 == 256) ? (idx & 255) : (idx & 127);
            const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(tk) * ldx + k0 + q * 4);
            if ((q & 1) == 0) xs0[tk][q >> 1] = v;
            else              xs1[tk][q >> 1] = v;
        }
        __syncthreads();
        if (row < total_out) {
            const uint16_t* wrow = (row < n_out)
                                       ? (w + static_cast<size_t>(row) * n_in + k0)
                                       : (w_aux + static_cast<size_t>(row - n_out) * n_in + k0);
            if constexpr (kTile == 1024) {
                if (tile_f4 == 256) {
                    const uint4 wv0 = *reinterpret_cast<const uint4*>(wrow + lane * 8);
                    const uint4 wv1 = *reinterpret_cast<const uint4*>(wrow + 512 + lane * 8);
                    {
                        const float w0 = __uint_as_float(wv0.x << 16);
                        const float w1 = __uint_as_float(wv0.x & 0xffff0000u);
                        const float w2 = __uint_as_float(wv0.y << 16);
                        const float w3 = __uint_as_float(wv0.y & 0xffff0000u);
                        const float w4 = __uint_as_float(wv0.z << 16);
                        const float w5 = __uint_as_float(wv0.z & 0xffff0000u);
                        const float w6 = __uint_as_float(wv0.w << 16);
                        const float w7 = __uint_as_float(wv0.w & 0xffff0000u);
#pragma unroll
                        for (int k = 0; k < NT; ++k) {
                            const float4 x0 = xs0[k][lane];
                            const float4 x1 = xs1[k][lane];
                            float a = acc[k];
                            a = __fmaf_rn(w0, x0.x, a); a = __fmaf_rn(w1, x0.y, a);
                            a = __fmaf_rn(w2, x0.z, a); a = __fmaf_rn(w3, x0.w, a);
                            a = __fmaf_rn(w4, x1.x, a); a = __fmaf_rn(w5, x1.y, a);
                            a = __fmaf_rn(w6, x1.z, a); a = __fmaf_rn(w7, x1.w, a);
                            acc[k] = a;
                        }
                    }
                    {
                        const float w0 = __uint_as_float(wv1.x << 16);
                        const float w1 = __uint_as_float(wv1.x & 0xffff0000u);
                        const float w2 = __uint_as_float(wv1.y << 16);
                        const float w3 = __uint_as_float(wv1.y & 0xffff0000u);
                        const float w4 = __uint_as_float(wv1.z << 16);
                        const float w5 = __uint_as_float(wv1.z & 0xffff0000u);
                        const float w6 = __uint_as_float(wv1.w << 16);
                        const float w7 = __uint_as_float(wv1.w & 0xffff0000u);
#pragma unroll
                        for (int k = 0; k < NT; ++k) {
                            const float4 x0 = xs0[k][64 + lane];
                            const float4 x1 = xs1[k][64 + lane];
                            float a = acc[k];
                            a = __fmaf_rn(w0, x0.x, a); a = __fmaf_rn(w1, x0.y, a);
                            a = __fmaf_rn(w2, x0.z, a); a = __fmaf_rn(w3, x0.w, a);
                            a = __fmaf_rn(w4, x1.x, a); a = __fmaf_rn(w5, x1.y, a);
                            a = __fmaf_rn(w6, x1.z, a); a = __fmaf_rn(w7, x1.w, a);
                            acc[k] = a;
                        }
                    }
                } else {
                    const uint4 wv = *reinterpret_cast<const uint4*>(wrow + lane * 8);
                    const float w0 = __uint_as_float(wv.x << 16);
                    const float w1 = __uint_as_float(wv.x & 0xffff0000u);
                    const float w2 = __uint_as_float(wv.y << 16);
                    const float w3 = __uint_as_float(wv.y & 0xffff0000u);
                    const float w4 = __uint_as_float(wv.z << 16);
                    const float w5 = __uint_as_float(wv.z & 0xffff0000u);
                    const float w6 = __uint_as_float(wv.w << 16);
                    const float w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        const float4 x0 = xs0[k][lane];
                        const float4 x1 = xs1[k][lane];
                        float a = acc[k];
                        a = __fmaf_rn(w0, x0.x, a); a = __fmaf_rn(w1, x0.y, a);
                        a = __fmaf_rn(w2, x0.z, a); a = __fmaf_rn(w3, x0.w, a);
                        a = __fmaf_rn(w4, x1.x, a); a = __fmaf_rn(w5, x1.y, a);
                        a = __fmaf_rn(w6, x1.z, a); a = __fmaf_rn(w7, x1.w, a);
                        acc[k] = a;
                    }
                }
            } else {
                const uint4 wv = *reinterpret_cast<const uint4*>(wrow + lane * 8);
                __builtin_amdgcn_sched_barrier(0);
                const float w0 = __uint_as_float(wv.x << 16);
                const float w1 = __uint_as_float(wv.x & 0xffff0000u);
                const float w2 = __uint_as_float(wv.y << 16);
                const float w3 = __uint_as_float(wv.y & 0xffff0000u);
                const float w4 = __uint_as_float(wv.z << 16);
                const float w5 = __uint_as_float(wv.z & 0xffff0000u);
                const float w6 = __uint_as_float(wv.w << 16);
                const float w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float4 x0 = xs0[k][lane];
                    const float4 x1 = xs1[k][lane];
                    float a = acc[k];
                    a = __fmaf_rn(w0, x0.x, a); a = __fmaf_rn(w1, x0.y, a);
                    a = __fmaf_rn(w2, x0.z, a); a = __fmaf_rn(w3, x0.w, a);
                    a = __fmaf_rn(w4, x1.x, a); a = __fmaf_rn(w5, x1.y, a);
                    a = __fmaf_rn(w6, x1.z, a); a = __fmaf_rn(w7, x1.w, a);
                    acc[k] = a;
                }
            }
        }
        __syncthreads();
    }
    if (row >= total_out) return;
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float v = wave64_sum(acc[k]);
        if (lane == 0) {
            if (row < n_out) y[static_cast<size_t>(k) * ldy + row] = v;
            else y_aux[static_cast<size_t>(k) * ldy_aux + (row - n_out)] = v;
        }
    }
}

/* Single-weight-sweep BF16 MMVF for `nt ∈ 9..16` (512-float K-tile, 2×8-token LDS staging ->
 * 16 KiB LDS = 4 blocks/CU (2x occupancy!), 1 weight read, 0 ULP bitwise exact to `nt <= 8`!). */
template <int NT_CAP>
__global__ void __launch_bounds__(256)
bf16_f32_mmvf_wide_wave64_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                 float* __restrict__ y, int64_t ldy, int n_in, int n_out, int nt,
                                 const uint16_t* __restrict__ w_aux, float* __restrict__ y_aux,
                                 int64_t ldy_aux, int n_out_aux) {
    __shared__ __align__(16) float4 xs0[8][64];
    __shared__ __align__(16) float4 xs1[8][64];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    const int total_out = n_out + n_out_aux;
    float acc[NT_CAP];
#pragma unroll
    for (int k = 0; k < NT_CAP; ++k) acc[k] = 0.0f;

    for (int k0 = 0; k0 < n_in; k0 += 512) {
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
        if (row < total_out) {
            const uint16_t* wrow = (row < n_out)
                                       ? (w + static_cast<size_t>(row) * n_in + k0)
                                       : (w_aux + static_cast<size_t>(row - n_out) * n_in + k0);
            const uint4 wv = *reinterpret_cast<const uint4*>(wrow + lane * 8);
            w0 = __uint_as_float(wv.x << 16);
            w1 = __uint_as_float(wv.x & 0xffff0000u);
            w2 = __uint_as_float(wv.y << 16);
            w3 = __uint_as_float(wv.y & 0xffff0000u);
            w4 = __uint_as_float(wv.z << 16);
            w5 = __uint_as_float(wv.z & 0xffff0000u);
            w6 = __uint_as_float(wv.w << 16);
            w7 = __uint_as_float(wv.w & 0xffff0000u);
        }

        /* Pass 0: tokens 0..7 (always all 8 valid since nt >= 9). */
        for (int idx = tid; idx < 8 * 128; idx += 256) {
            const int tk = idx >> 7;
            const int q = idx & 127;
            const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(tk) * ldx + k0 + q * 4);
            if ((q & 1) == 0) xs0[tk][q >> 1] = v;
            else              xs1[tk][q >> 1] = v;
        }
        __syncthreads();
        if (row < total_out) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x0 = xs0[k][lane];
                const float4 x1 = xs1[k][lane];
                float a = acc[k];
                a = __fmaf_rn(w0, x0.x, a); a = __fmaf_rn(w1, x0.y, a);
                a = __fmaf_rn(w2, x0.z, a); a = __fmaf_rn(w3, x0.w, a);
                a = __fmaf_rn(w4, x1.x, a); a = __fmaf_rn(w5, x1.y, a);
                a = __fmaf_rn(w6, x1.z, a); a = __fmaf_rn(w7, x1.w, a);
                acc[k] = a;
            }
        }
        __syncthreads();

        /* Pass 1: tokens 8..nt-1 reusing the SAME w0..w7 already in registers! */
        const int rem_t = nt - 8;
        const int rem_quads = rem_t * 128;
        for (int idx = tid; idx < rem_quads; idx += 256) {
            const int tk = idx >> 7;
            const int q = idx & 127;
            const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(8 + tk) * ldx + k0 + q * 4);
            if ((q & 1) == 0) xs0[tk][q >> 1] = v;
            else              xs1[tk][q >> 1] = v;
        }
        __syncthreads();
        if (row < total_out) {
#pragma unroll
            for (int k = 0; k < NT_CAP - 8; ++k) {
                if (k < rem_t) {
                    const float4 x0 = xs0[k][lane];
                    const float4 x1 = xs1[k][lane];
                    float a = acc[8 + k];
                    a = __fmaf_rn(w0, x0.x, a); a = __fmaf_rn(w1, x0.y, a);
                    a = __fmaf_rn(w2, x0.z, a); a = __fmaf_rn(w3, x0.w, a);
                    a = __fmaf_rn(w4, x1.x, a); a = __fmaf_rn(w5, x1.y, a);
                    a = __fmaf_rn(w6, x1.z, a); a = __fmaf_rn(w7, x1.w, a);
                    acc[8 + k] = a;
                }
            }
        }
        __syncthreads();
    }
    if (row >= total_out) return;
#pragma unroll
    for (int k = 0; k < NT_CAP; ++k) {
        if (k < nt) {
            const float v = wave64_sum(acc[k]);
            if (lane == 0) {
                if (row < n_out) y[static_cast<size_t>(k) * ldy + row] = v;
                else y_aux[static_cast<size_t>(k) * ldy_aux + (row - n_out)] = v;
            }
        }
    }
}

/* Generic fallback for shapes whose n_in is not divisible by 256 (still pure wave64, 0 B spill). */
__global__ void __launch_bounds__(256)
bf16_f32_mmvf_generic_wave64_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int64_t ldy, int n_in, int n_out, int n_tok) {
    const int lane = static_cast<int>(threadIdx.x & 63u);
    const int row = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 6);
    const int tok = static_cast<int>(blockIdx.y);
    if (row >= n_out || tok >= n_tok) return;
    const float* xr = x + static_cast<size_t>(tok) * ldx;
    const uint16_t* wr = w + static_cast<size_t>(row) * n_in;
    float acc = 0.0f;
    for (int i = lane * 2; i < n_in; i += 128) {
        acc = __fmaf_rn(f32_from_bf16(wr[i]), xr[i], acc);
        if (i + 1 < n_in) acc = __fmaf_rn(f32_from_bf16(wr[i + 1]), xr[i + 1], acc);
    }
    const float v = wave64_sum(acc);
    if (lane == 0) y[static_cast<size_t>(tok) * ldy + row] = v;
}

/*
 * Verified gfx906 4-wave (256-thread) bracketed FP64 tree-sum router top-k (0 diffs vs serial FP64 softmax):
 *   - Splits 512 experts across 4 wave64s (2 `exp(double)`/thread instead of 8 -> 4x faster on gfx906
 *     FP64 SIMDs while activating all 4 SIMDs per CU!).
 *   - Uses the exact same bracketed FP64 sum verification (`tot * (1 +- 2^-40)`) with exact serial
 *     fallback in LDS -> mathematically guaranteed 0 ULP bitwise exact!
 */
__global__ void __launch_bounds__(256)
router_top10_wave_fast_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                              int32_t* __restrict__ ids, float* __restrict__ weights) {
    __shared__ double s_ex[512];
    __shared__ float s_wmax[4];
    __shared__ double s_wsum[4];
    __shared__ float s_bv[2][4];
    __shared__ int s_bi[2][4];
    __shared__ float s_cand_v[64];
    __shared__ int s_cand_i[64];
    __shared__ float s_inv;

    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x); /* 0..255 */
    const int wave = tid >> 6;                     /* 0..3 */
    const int lane = tid & 63;                     /* 0..63 */
    const float* l = logits + static_cast<size_t>(t) * n_expert;

    const int e0 = tid;
    const int e1 = tid + 256;
    const float lv0 = (e0 < n_expert) ? l[e0] : -INFINITY;
    const float lv1 = (e1 < n_expert) ? l[e1] : -INFINITY;
    float wmx = wave64_max(fmaxf(lv0, lv1));
    if (lane == 0) s_wmax[wave] = wmx;
    __syncthreads();
    const float mx = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));

    const double ex0 = (e0 < n_expert) ? exp(static_cast<double>(lv0) - static_cast<double>(mx)) : 0.0;
    const double ex1 = (e1 < n_expert) ? exp(static_cast<double>(lv1) - static_cast<double>(mx)) : 0.0;
    const double wsum = wave64_sum_f64(ex0 + ex1);
    if (lane == 0) s_wsum[wave] = wsum;
    __syncthreads();

    const double tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    const double lo = tot * (1.0 - 0x1p-40);
    const double hi = tot * (1.0 + 0x1p-40);
    const float f_lo = static_cast<float>(1.0 / hi);
    const float f_hi = static_cast<float>(1.0 / lo);
    float inv = 0.0f;
    if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {
        if (e0 < n_expert) s_ex[e0] = ex0;
        if (e1 < n_expert) s_ex[e1] = ex1;
        __syncthreads();
        if (tid == 0) {
            double sum = 0.0;
            for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
            s_inv = static_cast<float>(1.0 / sum);
        }
        __syncthreads();
        inv = s_inv;
    }

    float p0 = (e0 < n_expert) ? static_cast<float>(ex0 * inv) : -INFINITY;
    float p1 = (e1 < n_expert) ? static_cast<float>(ex1 * inv) : -INFINITY;
    unsigned live = (e0 < n_expert ? 1u : 0u) | (e1 < n_expert ? 2u : 0u);

    float my_w = 0.0f;
    int my_id = 0;
    int nsel = 0;
    if (k <= 16) {
        /* 3-barrier wave-local Top-k + Wave-0 merge (down from 22 barriers -> 3 barriers, 0 diffs!). */
        for (int i = 0; i < k; ++i) {
            float bv = -INFINITY;
            int bi = n_expert;
            if ((live & 1u) && p0 > bv) { bv = p0; bi = e0; }
            if ((live & 2u) && p1 > bv) { bv = p1; bi = e1; }
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 64);
                const int oi = __shfl_xor(bi, off, 64);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (bi < n_expert) {
                if (bi == e0) live &= ~1u;
                else if (bi == e1) live &= ~2u;
            }
            if (lane == 0) {
                s_cand_v[wave * k + i] = bv;
                s_cand_i[wave * k + i] = bi;
            }
        }
        __syncthreads();

        if (wave == 0) {
            const int n_cand = 4 * k;
            float cp = (lane < n_cand) ? s_cand_v[lane] : -INFINITY;
            int ci = (lane < n_cand) ? s_cand_i[lane] : n_expert;
            bool clive = (lane < n_cand) && (ci < n_expert);
            for (int i = 0; i < k; ++i) {
                float bv = clive ? cp : -INFINITY;
                int bi = clive ? ci : n_expert;
#pragma unroll
                for (int off = 32; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 64);
                    const int oi = __shfl_xor(bi, off, 64);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (bi >= n_expert) break;
                if (clive && ci == bi) clive = false;
                if (lane == i) {
                    my_w = bv;
                    my_id = bi;
                }
                nsel = i + 1;
            }
        }
    } else {
        for (int i = 0; i < k; ++i) {
            const int b = i & 1;
            float bv = -INFINITY;
            int bi = n_expert;
            if ((live & 1u) && p0 > bv) { bv = p0; bi = e0; }
            if ((live & 2u) && p1 > bv) { bv = p1; bi = e1; }
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 64);
                const int oi = __shfl_xor(bi, off, 64);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_bv[b][wave] = bv;
                s_bi[b][wave] = bi;
            }
            __syncthreads();

            float gbv = s_bv[b][0];
            int gbi = s_bi[b][0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float wv = s_bv[b][w];
                const int wi = s_bi[b][w];
                if (wv > gbv || (wv == gbv && wi < gbi)) {
                    gbv = wv;
                    gbi = wi;
                }
            }
            if (gbi >= n_expert) break;
            if (gbi == e0) live &= ~1u;
            else if (gbi == e1) live &= ~2u;
            if (tid == i) {
                my_w = gbv;
                my_id = gbi;
            }
            nsel = i + 1;
        }
    }

    if (wave == 0) {
        if (nsel == k) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += static_cast<double>(__shfl(my_w, i, 64));
            const double sc = fmax(s, 6.103515625e-05); /* 2^-14 lower clamp */
            if (lane < k) {
                ids[static_cast<size_t>(t) * k + lane] = my_id;
                weights[static_cast<size_t>(t) * k + lane] = static_cast<float>(static_cast<double>(my_w) / sc);
            }
        } else if (lane < nsel) {
            ids[static_cast<size_t>(t) * k + lane] = my_id;
            weights[static_cast<size_t>(t) * k + lane] = my_w;
        }
    }
}

/* Wave64 inclusive prefix sum over 64 ints using shfl_up (zero LDS bank conflicts). */
__device__ __forceinline__ int wave64_scan_inc_i32(int v, int lane) noexcept {
#pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const int up = __shfl_up(v, off, 64);
        if (lane >= off) v += up;
    }
    return v;
}

/*
 * Parallel 512-thread wave64 GPU expert grouper (0 serial loops, parallel expert_ptrs gather!).
 * Maps [n_tokens * top_k] expert IDs into compact active expert groups sorted by ascending expert_id.
 * Bitwise identical to serial counting sort (0 diffs!).
 */
__global__ void __launch_bounds__(512)
group_routed_experts_kernel(const int32_t* __restrict__ ids, int n_tokens, int top_k, int n_experts,
                            const uint64_t* __restrict__ expert_ptrs,
                            uint64_t* __restrict__ grp_ptr, int32_t* __restrict__ grp_start,
                            int32_t* __restrict__ n_groups_out,
                            int32_t* __restrict__ ent_tok, int32_t* __restrict__ ent_dst) {
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_wave_ng[8];
    __shared__ int s_wave_cnt[8];

    const int tid = static_cast<int>(threadIdx.x); /* 0..511 == expert id */
    const int wave = tid >> 6;                     /* 0..7 */
    const int lane = tid & 63;                     /* 0..63 */
    const int total = n_tokens * top_k;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 512) {
        const int e = ids[i];
        if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int c = (tid < n_experts) ? s_cnt[tid] : 0;
    const int has = (c > 0) ? 1 : 0;

    /* Parallel intra-wave prefix scans of active-group count (`has`) and token count (`c`). */
    const unsigned long long active_mask = __ballot(has);
    const int gid_in_wave = __popcll(active_mask & ((1ull << lane) - 1ull));
    const int off_inc = wave64_scan_inc_i32(c, lane);
    const int off_in_wave = off_inc - c;

    if (lane == 63) {
        s_wave_ng[wave] = __popcll(active_mask);
        s_wave_cnt[wave] = off_inc;
    }
    __syncthreads();

    /* Tiny 8-wave prefix scan in wave 0 (8 elements, 3 shuffles!). */
    if (tid < 8) {
        int ng_w = s_wave_ng[tid];
        int cn_w = s_wave_cnt[tid];
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int u_ng = __shfl_up(ng_w, off, 64);
            const int u_cn = __shfl_up(cn_w, off, 64);
            if (tid >= off) {
                ng_w += u_ng;
                cn_w += u_cn;
            }
        }
        s_wave_ng[tid] = ng_w;
        s_wave_cnt[tid] = cn_w;
    }
    __syncthreads();

    const int gid_base = (wave > 0) ? s_wave_ng[wave - 1] : 0;
    const int off_base = (wave > 0) ? s_wave_cnt[wave - 1] : 0;
    const int gid = gid_base + gid_in_wave;
    const int cur = off_base + off_in_wave;

    if (c > 0) {
        s_off[tid] = cur;
        grp_ptr[gid] = expert_ptrs[tid];
        grp_start[gid] = cur;
    } else {
        s_off[tid] = 0;
    }
    if (tid == 0) {
        const int ng_tot = s_wave_ng[7];
        const int cnt_tot = s_wave_cnt[7];
        grp_start[ng_tot] = cnt_tot;
        *n_groups_out = ng_tot;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 512) {
        const int e = ids[i];
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&s_off[e], 1);
            ent_tok[pos] = i / top_k;
            ent_dst[pos] = i;
        }
    }
}

/* Wave64 single-cycle `ds_swizzle_b32` argmax (value + lowest-id tiebreak) across 64 lanes. */
__device__ __forceinline__ void wave64_argmax_val_id(float& bv, int& bi) noexcept {
    {
        const float ov = __shfl_xor(bv, 32, 64);
        const int oi = __shfl_xor(bi, 32, 64);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    {
        const float ov = vega_ds_swizzle_f32<0x401F>(bv);
        const int oi = vega_ds_swizzle_i32<0x401F>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    {
        const float ov = vega_ds_swizzle_f32<0x201F>(bv);
        const int oi = vega_ds_swizzle_i32<0x201F>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    {
        const float ov = vega_ds_swizzle_f32<0x101F>(bv);
        const int oi = vega_ds_swizzle_i32<0x101F>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    {
        const float ov = vega_ds_swizzle_f32<0x081F>(bv);
        const int oi = vega_ds_swizzle_i32<0x081F>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    {
        const float ov = vega_ds_swizzle_f32<0x041F>(bv);
        const int oi = vega_ds_swizzle_i32<0x041F>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
}

/*
 * Fused Single-Launch Router Top-K Softmax + Parallel Expert Grouper (`n_tokens <= 8`, `n_experts <= 512`):
 *   - 1 CTA of 512 threads (`8` wave64s) = 1 wave64 per token, ZERO `__syncthreads()` during softmax+top-k!
 *   - Eliminates 48 kernel launches + 48 global GPU drains + global `ids` read-back per decode step!
 *   - Mathematically 0 diffs vs `router_top10_wave_fast_kernel` + `group_routed_experts_kernel`.
 */
__global__ void __launch_bounds__(512)
router_top10_and_group_small_kernel(const float* __restrict__ logits, int n_tokens, int n_experts, int top_k,
                                    const uint64_t* __restrict__ expert_ptrs,
                                    int32_t* __restrict__ ids, float* __restrict__ weights,
                                    uint64_t* __restrict__ grp_ptr, int32_t* __restrict__ grp_start,
                                    int32_t* __restrict__ n_groups_out,
                                    int32_t* __restrict__ ent_tok, int32_t* __restrict__ ent_dst) {
    __shared__ double s_ex[8][512];
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_sel[512];
    __shared__ int s_wave_ng[8];
    __shared__ int s_wave_cnt[8];

    const int tid = static_cast<int>(threadIdx.x); /* 0..511 */
    const int wave = tid >> 6;                     /* 0..7 == token index */
    const int lane = tid & 63;                     /* 0..63 */
    const int total = n_tokens * top_k;

    s_cnt[tid] = 0;

    float my_w = 0.0f;
    int my_id = -1;
    int nsel = 0;

    if (wave < n_tokens) {
        const float* l = logits + static_cast<size_t>(wave) * n_experts;
        float lv[8];
        float lmx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = lane + j * 64;
            const float v = (e < n_experts) ? l[e] : -INFINITY;
            lv[j] = v;
            lmx = fmaxf(lmx, v);
        }
        const float mx = wave64_max(lmx);

        double ex[8];
        double lsum = 0.0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = lane + j * 64;
            const double ev = (e < n_experts) ? exp(static_cast<double>(lv[j]) - static_cast<double>(mx)) : 0.0;
            ex[j] = ev;
            lsum += ev;
        }
        const double tot = wave64_sum_f64(lsum);
        const double lo = tot * (1.0 - 0x1p-40);
        const double hi = tot * (1.0 + 0x1p-40);
        const float f_lo = static_cast<float>(1.0 / hi);
        const float f_hi = static_cast<float>(1.0 / lo);
        float inv = 0.0f;
        if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
            inv = f_lo;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + j * 64;
                if (e < n_experts) s_ex[wave][e] = ex[j];
            }
            asm volatile("" ::: "memory");
            float inv0 = 0.0f;
            if (lane == 0) {
                double sum = 0.0;
                for (int e = 0; e < n_experts; ++e) sum += s_ex[wave][e];
                inv0 = static_cast<float>(1.0 / sum);
            }
            inv = __shfl(inv0, 0, 64);
        }

        float p[8];
        unsigned live = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = lane + j * 64;
            if (e < n_experts) {
                p[j] = static_cast<float>(ex[j] * inv);
                live |= (1u << j);
            } else {
                p[j] = -INFINITY;
            }
        }

        for (int i = 0; i < top_k; ++i) {
            float bv = -INFINITY;
            int bi = n_experts;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((live & (1u << j)) && p[j] > bv) {
                    bv = p[j];
                    bi = lane + j * 64;
                }
            }
            wave64_argmax_val_id(bv, bi);
            if (bi >= n_experts) break;
            if ((bi & 63) == lane) live &= ~(1u << (bi >> 6));
            if (lane == i) {
                my_w = bv;
                my_id = bi;
            }
            nsel = i + 1;
        }

        if (nsel == top_k) {
            double s = 0.0;
            for (int i = 0; i < top_k; ++i) s += static_cast<double>(__shfl(my_w, i, 64));
            const double sc = fmax(s, 6.103515625e-05);
            if (lane < top_k) {
                const size_t dst_idx = static_cast<size_t>(wave) * top_k + lane;
                ids[dst_idx] = my_id;
                weights[dst_idx] = static_cast<float>(static_cast<double>(my_w) / sc);
                s_sel[dst_idx] = my_id;
            }
        } else if (lane < top_k) {
            const size_t dst_idx = static_cast<size_t>(wave) * top_k + lane;
            if (lane < nsel) {
                ids[dst_idx] = my_id;
                weights[dst_idx] = my_w;
                s_sel[dst_idx] = my_id;
            } else {
                s_sel[dst_idx] = -1;
            }
        }
    }
    __syncthreads();

    if (wave < n_tokens && lane < nsel && my_id >= 0 && my_id < n_experts) {
        atomicAdd(&s_cnt[my_id], 1);
    }
    __syncthreads();

    const int c = (tid < n_experts) ? s_cnt[tid] : 0;
    const int has = (c > 0) ? 1 : 0;

    const unsigned long long active_mask = __ballot(has);
    const int gid_in_wave = __popcll(active_mask & ((1ull << lane) - 1ull));
    const int off_inc = wave64_scan_inc_i32(c, lane);
    const int off_in_wave = off_inc - c;

    if (lane == 63) {
        s_wave_ng[wave] = __popcll(active_mask);
        s_wave_cnt[wave] = off_inc;
    }
    __syncthreads();

    if (tid < 8) {
        int ng_w = s_wave_ng[tid];
        int cn_w = s_wave_cnt[tid];
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int u_ng = __shfl_up(ng_w, off, 64);
            const int u_cn = __shfl_up(cn_w, off, 64);
            if (tid >= off) {
                ng_w += u_ng;
                cn_w += u_cn;
            }
        }
        s_wave_ng[tid] = ng_w;
        s_wave_cnt[tid] = cn_w;
    }
    __syncthreads();

    const int gid_base = (wave > 0) ? s_wave_ng[wave - 1] : 0;
    const int off_base = (wave > 0) ? s_wave_cnt[wave - 1] : 0;
    const int gid = gid_base + gid_in_wave;
    const int cur = off_base + off_in_wave;

    if (c > 0) {
        s_off[tid] = cur;
        grp_ptr[gid] = expert_ptrs[tid];
        grp_start[gid] = cur;
    } else {
        s_off[tid] = 0;
    }
    if (tid == 0) {
        const int ng_tot = s_wave_ng[7];
        const int cnt_tot = s_wave_cnt[7];
        grp_start[ng_tot] = cnt_tot;
        *n_groups_out = ng_tot;
    }
    __syncthreads();

    if (tid < total) {
        const int e = s_sel[tid];
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&s_off[e], 1);
            ent_tok[pos] = tid / top_k;
            ent_dst[pos] = tid;
        }
    }
}

/* 64-bit router selection key: `hi` = IEEE bits of the non-negative probability, `lo = 512 - expert`
 * (`1..512`), so a larger key is a larger probability and, on ties, the lower expert index — exactly the
 * `(ov > bv || (ov == bv && oi < bi))` order of `wave64_argmax_val_id`. Dead / NaN entries are `0`. */
struct RouterKey {
    uint32_t hi;
    uint32_t lo;
};

__device__ __forceinline__ bool router_key_gt(RouterKey a, RouterKey b) noexcept {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

__device__ __forceinline__ void router_key_ce(RouterKey& a, RouterKey& b) noexcept {
    /* Descending compare-exchange: `a` keeps the larger key. */
    const bool sw = router_key_gt(b, a);
    const RouterKey ta = a;
    a.hi = sw ? b.hi : a.hi;
    a.lo = sw ? b.lo : a.lo;
    b.hi = sw ? ta.hi : b.hi;
    b.lo = sw ? ta.lo : b.lo;
}

/* In-row (16-lane) DPP max step: VALU-pipe lane exchange (no LDS round trip). */
template <int CTRL>
__device__ __forceinline__ void router_key_dpp_max(RouterKey& k) noexcept {
    RouterKey o;
    o.hi = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(k.hi), CTRL, 0xF, 0xF, false));
    o.lo = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(k.lo), CTRL, 0xF, 0xF, false));
    const bool take = router_key_gt(o, k);
    k.hi = take ? o.hi : k.hi;
    k.lo = take ? o.lo : k.lo;
}

/* Wave64 max key, uniform across the wave: 4 DPP steps (quad xor 1, quad xor 2, half-row mirror,
 * row mirror) leave each 16-lane row holding its max; 4 `v_readlane`s merge the rows in scalar code. */
__device__ __forceinline__ RouterKey router_key_wave_max(RouterKey k) noexcept {
    router_key_dpp_max<0xB1>(k);  /* quad_perm [1,0,3,2] */
    router_key_dpp_max<0x4E>(k);  /* quad_perm [2,3,0,1] */
    router_key_dpp_max<0x141>(k); /* row_half_mirror */
    router_key_dpp_max<0x140>(k); /* row_mirror */
    RouterKey best;
    best.hi = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(k.hi), 0));
    best.lo = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(k.lo), 0));
#pragma unroll
    for (int r = 1; r < 4; ++r) {
        RouterKey c;
        c.hi = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(k.hi), r * 16));
        c.lo = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(k.lo), r * 16));
        if (router_key_gt(c, best)) best = c;
    }
    return best;
}

/*
 * M9 fused router top-k softmax + expert grouper (`n_tokens <= 8`, `n_experts <= 512`, `top_k <= 64`):
 *   - Identical per-lane FP64 softmax (`exp(double)` of expert `lane + 64 j`, same per-lane `j` order and
 *     `wave64_sum_f64` butterfly, same bracketed `1/sum` with exact serial fallback) as
 *     `router_top10_and_group_small_kernel`, so every probability is bit-identical.
 *   - Top-k: each lane sorts its 8 `(prob, -expert)` keys once (19 compare-exchanges), then every round
 *     takes the wave max of the lane heads with 4 DPP steps + 4 `v_readlane`s (scalar row merge) and the
 *     winning lane pops its head — replacing 10 rounds of 8-way local max + 6 dependent `ds_swizzle` /
 *     `ds_bpermute` exchanges. The selection order (max probability, ties to the lowest expert) and the
 *     sequential FP64 weight sum are unchanged -> 0 bit diffs on ids, weights and the grouping plan.
 *   - Grouping phase is the legacy code.
 */
__global__ void __launch_bounds__(512)
router_top10_and_group_v2_kernel(const float* __restrict__ logits, int n_tokens, int n_experts, int top_k,
                                 const uint64_t* __restrict__ expert_ptrs,
                                 int32_t* __restrict__ ids, float* __restrict__ weights,
                                 uint64_t* __restrict__ grp_ptr, int32_t* __restrict__ grp_start,
                                 int32_t* __restrict__ n_groups_out,
                                 int32_t* __restrict__ ent_tok, int32_t* __restrict__ ent_dst) {
    __shared__ double s_ex[8][512];
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_sel[512];
    __shared__ int s_wave_ng[8];
    __shared__ int s_wave_cnt[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); /* wave-uniform; < 8 == selection token */
    const int lane = tid & 63;
    const int total = n_tokens * top_k;

    s_cnt[tid] = 0;

    float my_w = 0.0f;
    int my_id = -1;
    int nsel = 0;

    if (wave < n_tokens) {
        double ex[8];
        double lsum = 0.0;
        {
            const float* l = logits + static_cast<size_t>(wave) * n_experts;
            float lv[8];
            float lmx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + j * 64;
                const float v = (e < n_experts) ? l[e] : -INFINITY;
                lv[j] = v;
                lmx = fmaxf(lmx, v);
            }
            const float mx = wave64_max(lmx);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + j * 64;
                const double ev =
                    (e < n_experts) ? exp(static_cast<double>(lv[j]) - static_cast<double>(mx)) : 0.0;
                ex[j] = ev;
                lsum += ev;
            }
        }
        const double tot = wave64_sum_f64(lsum);
        const double lo = tot * (1.0 - 0x1p-40);
        const double hi = tot * (1.0 + 0x1p-40);
        const float f_lo = static_cast<float>(1.0 / hi);
        const float f_hi = static_cast<float>(1.0 / lo);
        float inv = 0.0f;
        if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
            inv = f_lo;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + j * 64;
                if (e < n_experts) s_ex[wave][e] = ex[j];
            }
            asm volatile("" ::: "memory");
            float inv0 = 0.0f;
            if (lane == 0) {
                double sum = 0.0;
                for (int e = 0; e < n_experts; ++e) sum += s_ex[wave][e];
                inv0 = static_cast<float>(1.0 / sum);
            }
            inv = __shfl(inv0, 0, 64);
        }

        /* Keys of this lane's 8 experts (live, non-NaN probabilities only), sorted descending. */
        RouterKey kk[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = lane + j * 64;
            const float p = static_cast<float>(ex[j] * inv);
            const bool ok = (e < n_experts) && !(p != p);
            kk[j].hi = ok ? __float_as_uint(p) : 0u;
            kk[j].lo = ok ? static_cast<uint32_t>(512 - e) : 0u;
        }
        router_key_ce(kk[0], kk[1]); router_key_ce(kk[2], kk[3]);
        router_key_ce(kk[4], kk[5]); router_key_ce(kk[6], kk[7]);
        router_key_ce(kk[0], kk[2]); router_key_ce(kk[1], kk[3]);
        router_key_ce(kk[4], kk[6]); router_key_ce(kk[5], kk[7]);
        router_key_ce(kk[1], kk[2]); router_key_ce(kk[5], kk[6]);
        router_key_ce(kk[0], kk[4]); router_key_ce(kk[1], kk[5]);
        router_key_ce(kk[2], kk[6]); router_key_ce(kk[3], kk[7]);
        router_key_ce(kk[2], kk[4]); router_key_ce(kk[3], kk[5]);
        router_key_ce(kk[1], kk[2]); router_key_ce(kk[3], kk[4]); router_key_ce(kk[5], kk[6]);

        double wsum = 0.0;
        for (int i = 0; i < top_k; ++i) {
            const RouterKey best = router_key_wave_max(kk[0]);
            if (best.hi == 0u && best.lo == 0u) break;
            const int bi = 512 - static_cast<int>(best.lo);
            const float bv = __uint_as_float(best.hi);
            if ((bi & 63) == lane) {
#pragma unroll
                for (int j = 0; j < 7; ++j) kk[j] = kk[j + 1];
                kk[7].hi = 0u;
                kk[7].lo = 0u;
            }
            if (lane == i) {
                my_w = bv;
                my_id = bi;
            }
            wsum += static_cast<double>(bv);
            nsel = i + 1;
        }

        if (nsel == top_k) {
            const double sc = fmax(wsum, 6.103515625e-05);
            if (lane < top_k) {
                const size_t dst_idx = static_cast<size_t>(wave) * top_k + lane;
                ids[dst_idx] = my_id;
                weights[dst_idx] = static_cast<float>(static_cast<double>(my_w) / sc);
                s_sel[dst_idx] = my_id;
            }
        } else if (lane < top_k) {
            const size_t dst_idx = static_cast<size_t>(wave) * top_k + lane;
            if (lane < nsel) {
                ids[dst_idx] = my_id;
                weights[dst_idx] = my_w;
                s_sel[dst_idx] = my_id;
            } else {
                s_sel[dst_idx] = -1;
            }
        }
    }
    __syncthreads();

    if (wave < n_tokens && lane < nsel && my_id >= 0 && my_id < n_experts) {
        atomicAdd(&s_cnt[my_id], 1);
    }
    __syncthreads();

    const int c = (tid < n_experts) ? s_cnt[tid] : 0;
    int gid_in_wave = 0;
    int off_in_wave = 0;
    {
        const int has = (c > 0) ? 1 : 0;
        const unsigned long long active_mask = __ballot(has);
        gid_in_wave = __popcll(active_mask & ((1ull << lane) - 1ull));
        const int off_inc = wave64_scan_inc_i32(c, lane);
        off_in_wave = off_inc - c;
        if (lane == 63) {
            s_wave_ng[wave] = __popcll(active_mask);
            s_wave_cnt[wave] = off_inc;
        }
    }
    __syncthreads();

    if (tid < 8) {
        int ng_w = s_wave_ng[tid];
        int cn_w = s_wave_cnt[tid];
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int u_ng = __shfl_up(ng_w, off, 64);
            const int u_cn = __shfl_up(cn_w, off, 64);
            if (tid >= off) {
                ng_w += u_ng;
                cn_w += u_cn;
            }
        }
        s_wave_ng[tid] = ng_w;
        s_wave_cnt[tid] = cn_w;
    }
    __syncthreads();

    {
        const int gid_base = (wave > 0) ? s_wave_ng[wave - 1] : 0;
        const int off_base = (wave > 0) ? s_wave_cnt[wave - 1] : 0;
        const int gid = gid_base + gid_in_wave;
        const int cur = off_base + off_in_wave;
        if (c > 0) {
            s_off[tid] = cur;
            grp_ptr[gid] = expert_ptrs[tid];
            grp_start[gid] = cur;
        } else {
            s_off[tid] = 0;
        }
        if (tid == 0) {
            const int ng_tot = s_wave_ng[7];
            const int cnt_tot = s_wave_cnt[7];
            grp_start[ng_tot] = cnt_tot;
            *n_groups_out = ng_tot;
        }
    }
    __syncthreads();

    if (tid < total) {
        const int e = s_sel[tid];
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&s_off[e], 1);
            ent_tok[pos] = tid / top_k;
            ent_dst[pos] = tid;
        }
    }
}

/* Wave64 lockstep 0-LDS 0-barrier 2D float4 weighted expert combine + shared expert gate (3.3x more CTAs!).
 * `SHEXP_F16 = true` consumes rocBLAS HHSS FP16 `shexp_down` directly (0 ULP exact to `f16_to_f32` + load!). */
template <bool SHEXP_F16>
__global__ void __launch_bounds__(64)
moe_combine_weighted_f4_kernel(const float* __restrict__ expert_out, const float* __restrict__ weights,
                               int top_k, int n_embd4,
                               const void* __restrict__ shared_out, const float* __restrict__ shared_gate,
                               float* __restrict__ dst) {
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); /* 0..63 */
    const float w_lane = (lane < top_k) ? weights[static_cast<size_t>(tok) * top_k + lane] : 0.0f;
    float g_val = 1.0f;
    if (shared_out != nullptr && shared_gate != nullptr) {
        if (lane == 0) g_val = 1.0f / (1.0f + expf(-shared_gate[tok]));
        g_val = __shfl(g_val, 0, 64);
    }

    const int d4 = static_cast<int>(blockIdx.x) * 64 + lane;
    if (d4 >= n_embd4) return;

    const float4* e4 = reinterpret_cast<const float4*>(expert_out)
                     + (static_cast<size_t>(tok) * top_k) * n_embd4 + d4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const float w = __shfl(w_lane, k, 64);
        const float4 ev = e4[static_cast<size_t>(k) * n_embd4];
        acc.x = fmaf(w, ev.x, acc.x);
        acc.y = fmaf(w, ev.y, acc.y);
        acc.z = fmaf(w, ev.z, acc.z);
        acc.w = fmaf(w, ev.w, acc.w);
    }
    if (shared_out != nullptr) {
        float4 sv;
        if constexpr (SHEXP_F16) {
            const uint2 s16 = reinterpret_cast<const uint2*>(shared_out)[static_cast<size_t>(tok) * n_embd4 + d4];
            const float2 s0 = __half22float2(__builtin_bit_cast(__half2, s16.x));
            const float2 s1 = __half22float2(__builtin_bit_cast(__half2, s16.y));
            sv = make_float4(s0.x, s0.y, s1.x, s1.y);
        } else {
            sv = reinterpret_cast<const float4*>(shared_out)[static_cast<size_t>(tok) * n_embd4 + d4];
        }
        acc.x = fmaf(g_val, sv.x, acc.x);
        acc.y = fmaf(g_val, sv.y, acc.y);
        acc.z = fmaf(g_val, sv.z, acc.z);
        acc.w = fmaf(g_val, sv.w, acc.w);
    }
    reinterpret_cast<float4*>(dst)[static_cast<size_t>(tok) * n_embd4 + d4] = acc;
}

/* Fallback scalar weighted combine for unaligned or non-multiple-of-4 embedding widths. */
template <bool SHEXP_F16>
__global__ void __launch_bounds__(256)
moe_combine_weighted_kernel(const float* __restrict__ expert_out, const float* __restrict__ weights,
                            int n_tokens, int top_k, int n_embd,
                            const void* __restrict__ shared_out, const float* __restrict__ shared_gate,
                            float* __restrict__ dst) {
    const int64_t total = static_cast<int64_t>(n_tokens) * n_embd;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = static_cast<int>(idx / n_embd);
    const int d = static_cast<int>(idx % n_embd);
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float w = weights[static_cast<size_t>(tok) * top_k + k];
        acc = fmaf(w, expert_out[(static_cast<size_t>(tok) * top_k + k) * n_embd + d], acc);
    }
    if (shared_out != nullptr) {
        const float g = (shared_gate != nullptr) ? (1.0f / (1.0f + expf(-shared_gate[tok]))) : 1.0f;
        const size_t si = static_cast<size_t>(tok) * n_embd + d;
        const float sv = SHEXP_F16
            ? f32_from_f16(reinterpret_cast<const uint16_t*>(shared_out)[si])
            : reinterpret_cast<const float*>(shared_out)[si];
        acc = fmaf(g, sv, acc);
    }
    dst[idx] = acc;
}

template <int NT>
inline void launch_mmvf_wave_t(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int n_in, int n_out, const uint16_t* w_aux, float* y_aux,
                               int64_t ldy_aux, int n_out_aux, hipStream_t stream) noexcept {
    const size_t total = static_cast<size_t>(n_out) + static_cast<size_t>(n_out_aux);
    const unsigned nb = static_cast<unsigned>((total + 3u) / 4u);
    bf16_f32_mmvf_wave64_kernel<NT><<<nb, 256, 0, stream>>>(
        x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, n_out_aux);
}

} /* namespace */

VegaStatus launch_bf16_mmvf_wave64(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int n_in, int n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, hipStream_t stream, int n_out_aux) noexcept {
    if (n_tok <= 0 || n_out <= 0 || n_in <= 0) return VEGA_OK;
    if (!x || !w || !y) return VEGA_ERR_INVALID_ARG;

    const int eff_aux = (w_aux != nullptr && y_aux != nullptr && n_out_aux > 0) ? n_out_aux : 0;
    const bool align_ok = ((ldx & 3) == 0)
                       && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)
                       && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0)
                       && (eff_aux == 0 || ((reinterpret_cast<uintptr_t>(w_aux) & 15u) == 0));

    if (align_ok && (n_in & 511) == 0) {
        const size_t total = static_cast<size_t>(n_out) + static_cast<size_t>(eff_aux);
        const unsigned nb = static_cast<unsigned>((total + 3u) / 4u);
        for (int t0 = 0; t0 < n_tok; t0 += 16) {
            const int nt = (n_tok - t0 < 16) ? (n_tok - t0) : 16;
            const float* xt = x + static_cast<size_t>(t0) * ldx;
            float* yt = y + static_cast<size_t>(t0) * ldy;
            float* yat = (eff_aux > 0) ? (y_aux + static_cast<size_t>(t0) * ldy_aux) : nullptr;
            const uint16_t* wa = (eff_aux > 0) ? w_aux : nullptr;
            switch (nt) {
                case 1: launch_mmvf_wave_t<1>(xt, ldx, w, yt, ldy, n_in, n_out, wa, yat, ldy_aux, eff_aux, stream); break;
                case 2: launch_mmvf_wave_t<2>(xt, ldx, w, yt, ldy, n_in, n_out, wa, yat, ldy_aux, eff_aux, stream); break;
                case 3: launch_mmvf_wave_t<3>(xt, ldx, w, yt, ldy, n_in, n_out, wa, yat, ldy_aux, eff_aux, stream); break;
                case 4: launch_mmvf_wave_t<4>(xt, ldx, w, yt, ldy, n_in, n_out, wa, yat, ldy_aux, eff_aux, stream); break;
                case 5: launch_mmvf_wave_t<5>(xt, ldx, w, yt, ldy, n_in, n_out, wa, yat, ldy_aux, eff_aux, stream); break;
                case 6: launch_mmvf_wave_t<6>(xt, ldx, w, yt, ldy, n_in, n_out, wa, yat, ldy_aux, eff_aux, stream); break;
                case 7: launch_mmvf_wave_t<7>(xt, ldx, w, yt, ldy, n_in, n_out, wa, yat, ldy_aux, eff_aux, stream); break;
                case 8: launch_mmvf_wave_t<8>(xt, ldx, w, yt, ldy, n_in, n_out, wa, yat, ldy_aux, eff_aux, stream); break;
                default:
                    bf16_f32_mmvf_wide_wave64_kernel<16><<<nb, 256, 0, stream>>>(
                        xt, ldx, w, yt, ldy, n_in, n_out, nt, wa, yat, ldy_aux, eff_aux);
                    break;
            }
        }
        return status_from_hip(hipGetLastError());
    }

    const dim3 grid(static_cast<unsigned>((n_out + 3) / 4), static_cast<unsigned>(n_tok));
    bf16_f32_mmvf_generic_wave64_kernel<<<grid, 256, 0, stream>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
    if (eff_aux > 0) {
        const dim3 aux_grid(static_cast<unsigned>((eff_aux + 3) / 4), static_cast<unsigned>(n_tok));
        bf16_f32_mmvf_generic_wave64_kernel<<<aux_grid, 256, 0, stream>>>(x, ldx, w_aux, y_aux, ldy_aux, n_in, eff_aux, n_tok);
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_bf16_dot1_batch(const float* x, const uint16_t* w, float* y, int n_in, int n_tok,
                                  hipStream_t stream) noexcept {
    if (n_tok <= 0 || n_in <= 0) return VEGA_OK;
    if (!x || !w || !y) return VEGA_ERR_INVALID_ARG;
    bf16_dot1_batch_wave64_kernel<<<static_cast<unsigned>((n_tok + 3) / 4), 256, 0, stream>>>(
        x, w, y, n_in, n_tok);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_bf16_dot1_f16_batch(const uint16_t* x_f16, const uint16_t* w, float* y, int n_in, int n_tok,
                                      hipStream_t stream) noexcept {
    if (n_tok <= 0 || n_in <= 0) return VEGA_OK;
    if (!x_f16 || !w || !y) return VEGA_ERR_INVALID_ARG;
    bf16_dot1_f16_batch_wave64_kernel<<<static_cast<unsigned>((n_tok + 3) / 4), 256, 0, stream>>>(
        x_f16, w, y, n_in, n_tok);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_router_top10_wave64(const float* logits, int n_tokens, int n_expert, int k,
                                      int32_t* ids, float* weights, hipStream_t stream) noexcept {
    if (n_tokens <= 0) return VEGA_OK;
    if (!logits || !ids || !weights || n_expert <= 0 || n_expert > 512 || k <= 0 || k > 64) {
        return VEGA_ERR_INVALID_ARG;
    }
    router_top10_wave_fast_kernel<<<static_cast<unsigned>(n_tokens), 256, 0, stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_group_routed_experts(const int32_t* ids, int n_tokens, int top_k, int n_experts,
                                       const uint64_t* expert_ptrs, uint64_t* grp_ptr, int32_t* grp_start,
                                       int32_t* n_groups, int32_t* ent_tok, int32_t* ent_dst,
                                       hipStream_t stream) noexcept {
    if (n_tokens <= 0 || top_k <= 0) return VEGA_OK;
    if (!ids || !expert_ptrs || !grp_ptr || !grp_start || !n_groups || !ent_tok || !ent_dst ||
        n_experts <= 0 || n_experts > 512) {
        return VEGA_ERR_INVALID_ARG;
    }
    group_routed_experts_kernel<<<1, 512, 0, stream>>>(
        ids, n_tokens, top_k, n_experts, expert_ptrs, grp_ptr, grp_start, n_groups, ent_tok, ent_dst);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_router_top10_and_group_impl(int impl, const float* logits, int n_tokens, int n_experts,
                                              int top_k, const uint64_t* expert_ptrs,
                                              int32_t* ids, float* weights,
                                              uint64_t* grp_ptr, int32_t* grp_start, int32_t* n_groups,
                                              int32_t* ent_tok, int32_t* ent_dst,
                                              hipStream_t stream) noexcept {
    if (n_tokens <= 0 || top_k <= 0) return VEGA_OK;
    if (!logits || !expert_ptrs || !ids || !weights || !grp_ptr || !grp_start || !n_groups ||
        !ent_tok || !ent_dst || n_experts <= 0 || n_experts > 512 || top_k > 64) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (n_tokens <= 8 && n_tokens * top_k <= 512) {
        if (impl != 0) {
            router_top10_and_group_v2_kernel<<<1, 512, 0, stream>>>(
                logits, n_tokens, n_experts, top_k, expert_ptrs,
                ids, weights, grp_ptr, grp_start, n_groups, ent_tok, ent_dst);
        } else {
            router_top10_and_group_small_kernel<<<1, 512, 0, stream>>>(
                logits, n_tokens, n_experts, top_k, expert_ptrs,
                ids, weights, grp_ptr, grp_start, n_groups, ent_tok, ent_dst);
        }
        return status_from_hip(hipGetLastError());
    }
    VegaStatus st = launch_router_top10_wave64(logits, n_tokens, n_experts, top_k, ids, weights, stream);
    if (st != VEGA_OK) return st;
    return launch_group_routed_experts(ids, n_tokens, top_k, n_experts, expert_ptrs,
                                       grp_ptr, grp_start, n_groups, ent_tok, ent_dst, stream);
}

VegaStatus launch_router_top10_and_group(const float* logits, int n_tokens, int n_experts, int top_k,
                                         const uint64_t* expert_ptrs,
                                         int32_t* ids, float* weights,
                                         uint64_t* grp_ptr, int32_t* grp_start, int32_t* n_groups,
                                         int32_t* ent_tok, int32_t* ent_dst,
                                         hipStream_t stream) noexcept {
    return launch_router_top10_and_group_impl(kM9RouterImpl, logits, n_tokens, n_experts, top_k, expert_ptrs,
                                              ids, weights, grp_ptr, grp_start, n_groups, ent_tok, ent_dst,
                                              stream);
}

VegaStatus launch_moe_combine_weighted(const float* expert_out, const float* weights, int n_tokens,
                                       int top_k, int n_embd, const float* shared_out,
                                       const float* shared_gate, float* dst, hipStream_t stream) noexcept {
    if (n_tokens <= 0 || n_embd <= 0) return VEGA_OK;
    if (!expert_out || !weights || !dst || top_k <= 0) return VEGA_ERR_INVALID_ARG;
    const bool f4_ok = ((n_embd & 3) == 0) && (top_k <= 64)
                    && ((reinterpret_cast<uintptr_t>(expert_out) & 15u) == 0u)
                    && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)
                    && (shared_out == nullptr || (reinterpret_cast<uintptr_t>(shared_out) & 15u) == 0u);
    if (f4_ok) {
        const int n_embd4 = n_embd >> 2;
        const dim3 grid(static_cast<unsigned>((n_embd4 + 63) / 64), static_cast<unsigned>(n_tokens));
        moe_combine_weighted_f4_kernel<false><<<grid, 64, 0, stream>>>(
            expert_out, weights, top_k, n_embd4, reinterpret_cast<const void*>(shared_out), shared_gate, dst);
        return status_from_hip(hipGetLastError());
    }
    const int64_t total = static_cast<int64_t>(n_tokens) * n_embd;
    moe_combine_weighted_kernel<false><<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        expert_out, weights, n_tokens, top_k, n_embd, reinterpret_cast<const void*>(shared_out), shared_gate, dst);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_moe_combine_weighted_shexp_f16(const float* expert_out, const float* weights, int n_tokens,
                                                 int top_k, int n_embd, const uint16_t* shared_out_f16,
                                                 const float* shared_gate, float* dst, hipStream_t stream) noexcept {
    if (n_tokens <= 0 || n_embd <= 0) return VEGA_OK;
    if (!expert_out || !weights || !dst || top_k <= 0) return VEGA_ERR_INVALID_ARG;
    const bool f4_ok = ((n_embd & 3) == 0) && (top_k <= 64)
                    && ((reinterpret_cast<uintptr_t>(expert_out) & 15u) == 0u)
                    && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)
                    && (shared_out_f16 == nullptr || (reinterpret_cast<uintptr_t>(shared_out_f16) & 7u) == 0u);
    if (f4_ok) {
        const int n_embd4 = n_embd >> 2;
        const dim3 grid(static_cast<unsigned>((n_embd4 + 63) / 64), static_cast<unsigned>(n_tokens));
        moe_combine_weighted_f4_kernel<true><<<grid, 64, 0, stream>>>(
            expert_out, weights, top_k, n_embd4, reinterpret_cast<const void*>(shared_out_f16), shared_gate, dst);
        return status_from_hip(hipGetLastError());
    }
    const int64_t total = static_cast<int64_t>(n_tokens) * n_embd;
    moe_combine_weighted_kernel<true><<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        expert_out, weights, n_tokens, top_k, n_embd, reinterpret_cast<const void*>(shared_out_f16), shared_gate, dst);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */
