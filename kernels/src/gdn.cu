/*
 * VegaRT Pure gfx906 Wave64 Gated DeltaNet (GDN) Kernels.
 *
 * Implements exact Qwen3.8-Flash-Next GDN geometry (`S=128, h_k=16, h_v=48, d_conv=4`, `qh = head % h_k`,
 * state layout `[S, h_v, S]`, sigmoid output gate):
 *   - `launch_gdn_conv_l2`: Causal conv1d (in-place history shift) + SiLU + Q/K L2 normalization.
 *   - `launch_gdn_ab`: BF16 alpha/beta projections + softplus decay gate & sigmoid beta.
 *   - `launch_gdn_step_norm`: Fused single-token decode recurrence + RMSNorm + sigmoid(z) gate.
 *   - `launch_gdn_step_split` & `launch_gdn_state_replay`: ReplaySSM speculative verify & rollback.
 *   - `launch_gdn_rec_quad2c`: Prefill multi-token register-resident recurrence (2 cols/thread).
 *   - `launch_gdn_out_norm_batch`: Batched RMSNorm + sigmoid(z) gate for prefill.
 *
 * Strictly IEEE FP32/FP64 (no fast-math / no fast approximate exp), wave64 native, zero scratch spills.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

namespace vegart::kernels {

namespace {

constexpr int kS = kGdnS;   /* 128 */
constexpr int kRg = 4;      /* 4 row groups of 32 rows each */
constexpr int kRpg = kS / kRg; /* 32 */

__device__ __forceinline__ float gdn_silu(float x) noexcept {
    const double d = static_cast<double>(x);
    return static_cast<float>(d / (1.0 + exp(-d)));
}

__device__ __forceinline__ float gdn_sigmoid(float x) noexcept {
    const double d = static_cast<double>(x);
    return static_cast<float>(1.0 / (1.0 + exp(-d)));
}

__device__ __forceinline__ float gdn_softplus(float x) noexcept {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* Causal 1D conv (width 4) + SiLU + Q/K L2 norm (1 CTA = 128 threads = 2 wave64s per head). */
__global__ void __launch_bounds__(128)
gdn_conv_l2_wave64_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                          const float* __restrict__ w, float* __restrict__ h_out,
                          int qk_heads, float eps) {
    __shared__ float s_wave[2];
    const int head = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x); /* 0..127 */
    const int c = head * kS + d;

    const float v0 = hist[c * 3 + 0];
    const float v1 = hist[c * 3 + 1];
    const float v2 = hist[c * 3 + 2];
    const float x = qkv[c];

    float sum = vega_fmul_rn(v0, w[c * 4 + 0]);
    sum = vega_fadd_rn(sum, vega_fmul_rn(v1, w[c * 4 + 1]));
    sum = vega_fadd_rn(sum, vega_fmul_rn(v2, w[c * 4 + 2]));
    sum = vega_fadd_rn(sum, vega_fmul_rn(x, w[c * 4 + 3]));

    hist[c * 3 + 0] = v1;
    hist[c * 3 + 1] = v2;
    hist[c * 3 + 2] = x;

    float y = gdn_silu(sum);

    if (head < qk_heads) {
        const float sq = wave64_sum(vega_fmul_rn(y, y));
        if ((d & 63) == 0) s_wave[d >> 6] = sq;
        __syncthreads();
        const float ss = vega_fadd_rn(s_wave[0], s_wave[1]);
        y *= rsqrtf(ss + eps);
    }
    h_out[c] = y;
}

/* Single-wave 0-LDS 0-barrier BF16 alpha/beta projection (`NT <= 4`, 96 CTAs saturating all 60 CUs,
 * reads L2-resident x directly via float4 loads, 0 ULP bitwise exact to 2-wave LDS version!). */
template <int NT>
__global__ void __launch_bounds__(64)
gdn_ab_wide1_wave64_kernel(const float* __restrict__ x,
                           const uint16_t* __restrict__ w_alpha,
                           const uint16_t* __restrict__ w_beta,
                           const float* __restrict__ dt_bias,
                           const float* __restrict__ ssm_a,
                           float* __restrict__ gate,
                           float* __restrict__ beta,
                           int n_embd, int h_v) {
    const int lane = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    if (row >= 2 * h_v) return;
    const bool is_beta = (row >= h_v);
    const int r = is_beta ? (row - h_v) : row;
    const uint16_t* wbase = (is_beta ? w_beta : w_alpha) + static_cast<size_t>(r) * n_embd;

    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    for (int k0 = 0; k0 < n_embd; k0 += 512) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wbase + k0 + lane * 8);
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
            const float4* x4 = reinterpret_cast<const float4*>(
                x + static_cast<size_t>(k) * n_embd + k0 + lane * 8);
            const float4 x0 = x4[0];
            const float4 x1 = x4[1];
            float a = acc[k];
            a = __fmaf_rn(w0, x0.x, a); a = __fmaf_rn(w1, x0.y, a);
            a = __fmaf_rn(w2, x0.z, a); a = __fmaf_rn(w3, x0.w, a);
            a = __fmaf_rn(w4, x1.x, a); a = __fmaf_rn(w5, x1.y, a);
            a = __fmaf_rn(w6, x1.z, a); a = __fmaf_rn(w7, x1.w, a);
            acc[k] = a;
        }
    }

    const float dt = is_beta ? 0.0f : dt_bias[r];
    const float sa = is_beta ? 0.0f : ssm_a[r];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float v = wave64_sum(acc[k]);
        if (lane == 0) {
            if (is_beta) {
                beta[static_cast<size_t>(k) * h_v + r] = gdn_sigmoid(v);
            } else {
                gate[static_cast<size_t>(k) * h_v + r] = gdn_softplus(v + dt) * sa;
            }
        }
    }
}

/* M9 token-parallel BF16 alpha/beta projection (`grid = (2 h_v, n_tok)`, 1 wave/CTA): every CTA runs the
 * exact per-token chain of `gdn_ab_wide1_wave64_kernel` (same lane K-slices, same 8-FMA order per 512-wide
 * K-tile, same `wave64_sum`, same epilogue) for ONE token, with all `KITER` weight + x loads issued up front
 * (no loop-carried load latency). Tokens no longer serialize inside a CTA -> 0 bit diffs, ~T x less latency. */
template <int KITER>
__global__ void __launch_bounds__(64)
gdn_ab_tok_wave64_kernel(const float* __restrict__ x,
                         const uint16_t* __restrict__ w_alpha,
                         const uint16_t* __restrict__ w_beta,
                         const float* __restrict__ dt_bias,
                         const float* __restrict__ ssm_a,
                         float* __restrict__ gate,
                         float* __restrict__ beta,
                         int h_v) {
    constexpr int kEmbd = KITER * 512;
    const int lane = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    if (row >= 2 * h_v) return;
    const bool is_beta = (row >= h_v);
    const int r = is_beta ? (row - h_v) : row;
    const uint16_t* wbase = (is_beta ? w_beta : w_alpha) + static_cast<size_t>(r) * kEmbd + lane * 8;
    const float* xb = x + static_cast<size_t>(k) * kEmbd + lane * 8;

    uint4 wv[KITER];
    float4 x0[KITER];
    float4 x1[KITER];
#pragma unroll
    for (int i = 0; i < KITER; ++i) {
        wv[i] = *reinterpret_cast<const uint4*>(wbase + i * 512);
        const float4* x4 = reinterpret_cast<const float4*>(xb + i * 512);
        x0[i] = x4[0];
        x1[i] = x4[1];
    }
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < KITER; ++i) {
        const float w0 = __uint_as_float(wv[i].x << 16);
        const float w1 = __uint_as_float(wv[i].x & 0xffff0000u);
        const float w2 = __uint_as_float(wv[i].y << 16);
        const float w3 = __uint_as_float(wv[i].y & 0xffff0000u);
        const float w4 = __uint_as_float(wv[i].z << 16);
        const float w5 = __uint_as_float(wv[i].z & 0xffff0000u);
        const float w6 = __uint_as_float(wv[i].w << 16);
        const float w7 = __uint_as_float(wv[i].w & 0xffff0000u);
        a = __fmaf_rn(w0, x0[i].x, a); a = __fmaf_rn(w1, x0[i].y, a);
        a = __fmaf_rn(w2, x0[i].z, a); a = __fmaf_rn(w3, x0[i].w, a);
        a = __fmaf_rn(w4, x1[i].x, a); a = __fmaf_rn(w5, x1[i].y, a);
        a = __fmaf_rn(w6, x1[i].z, a); a = __fmaf_rn(w7, x1[i].w, a);
    }
    const float v = wave64_sum(a);
    if (lane == 0) {
        if (is_beta) {
            beta[static_cast<size_t>(k) * h_v + r] = gdn_sigmoid(v);
        } else {
            gate[static_cast<size_t>(k) * h_v + r] = gdn_softplus(v + dt_bias[r]) * ssm_a[r];
        }
    }
}

/* Single-weight-sweep 512-float K-tile BF16 alpha/beta projection (`NT <= 8`, 2 waves/CTA -> 48 CTAs
 * saturating 80% of MI50 CUs in 1 wave, split bank-conflict-free LDS, float4 loads, 0 B spill!). */
template <int NT>
__global__ void __launch_bounds__(128)
gdn_ab_wide_wave64_kernel(const float* __restrict__ x,
                          const uint16_t* __restrict__ w_alpha,
                          const uint16_t* __restrict__ w_beta,
                          const float* __restrict__ dt_bias,
                          const float* __restrict__ ssm_a,
                          float* __restrict__ gate,
                          float* __restrict__ beta,
                          int n_embd, int h_v) {
    __shared__ __align__(16) float4 xs0[NT][64];
    __shared__ __align__(16) float4 xs1[NT][64];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int row = static_cast<int>(blockIdx.x) * 2 + wave;
    const bool valid_row = (row < 2 * h_v);
    const bool is_beta = (row >= h_v);
    const int r = is_beta ? (row - h_v) : row;

    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    for (int k0 = 0; k0 < n_embd; k0 += 512) {
        for (int idx = tid; idx < NT * 128; idx += 128) {
            const int tk = idx >> 7;
            const int q = idx & 127;
            const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(tk) * n_embd + k0 + q * 4);
            if ((q & 1) == 0) xs0[tk][q >> 1] = v;
            else              xs1[tk][q >> 1] = v;
        }
        __syncthreads();
        if (valid_row) {
            const uint16_t* wrow = (is_beta ? w_beta : w_alpha) + static_cast<size_t>(r) * n_embd + k0;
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
        __syncthreads();
    }

    if (!valid_row) return;
    const float dt = is_beta ? 0.0f : dt_bias[r];
    const float sa = is_beta ? 0.0f : ssm_a[r];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float v = wave64_sum(acc[k]);
        if (lane == 0) {
            if (is_beta) {
                beta[static_cast<size_t>(k) * h_v + r] = gdn_sigmoid(v);
            } else {
                gate[static_cast<size_t>(k) * h_v + r] = gdn_softplus(v + dt) * sa;
            }
        }
    }
}

/* Single-weight-sweep 512-float K-tile BF16 alpha/beta for `nt ∈ 9..16` with 2x8-token LDS staging
 * (`16 KiB` LDS -> 4 CTAs/CU = 2x occupancy vs 32 KiB, 1 weight read, 0 ULP exact vs `NT <= 8`!). */
template <int NT_CAP>
__global__ void __launch_bounds__(128)
gdn_ab_wide_cap_wave64_kernel(const float* __restrict__ x,
                              const uint16_t* __restrict__ w_alpha,
                              const uint16_t* __restrict__ w_beta,
                              const float* __restrict__ dt_bias,
                              const float* __restrict__ ssm_a,
                              float* __restrict__ gate,
                              float* __restrict__ beta,
                              int n_embd, int h_v, int nt) {
    __shared__ __align__(16) float4 xs0[8][64];
    __shared__ __align__(16) float4 xs1[8][64];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int row = static_cast<int>(blockIdx.x) * 2 + wave;
    const bool valid_row = (row < 2 * h_v);
    const bool is_beta = (row >= h_v);
    const int r = is_beta ? (row - h_v) : row;

    float acc[NT_CAP];
#pragma unroll
    for (int k = 0; k < NT_CAP; ++k) acc[k] = 0.0f;

    for (int k0 = 0; k0 < n_embd; k0 += 512) {
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
        if (valid_row) {
            const uint16_t* wrow = (is_beta ? w_beta : w_alpha) + static_cast<size_t>(r) * n_embd + k0;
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
        for (int idx = tid; idx < 8 * 128; idx += 128) {
            const int tk = idx >> 7;
            const int q = idx & 127;
            const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(tk) * n_embd + k0 + q * 4);
            if ((q & 1) == 0) xs0[tk][q >> 1] = v;
            else              xs1[tk][q >> 1] = v;
        }
        __syncthreads();
        if (valid_row) {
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
        for (int idx = tid; idx < rem_quads; idx += 128) {
            const int tk = idx >> 7;
            const int q = idx & 127;
            const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(8 + tk) * n_embd + k0 + q * 4);
            if ((q & 1) == 0) xs0[tk][q >> 1] = v;
            else              xs1[tk][q >> 1] = v;
        }
        __syncthreads();
        if (valid_row) {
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

    if (!valid_row) return;
    const float dt = is_beta ? 0.0f : dt_bias[r];
    const float sa = is_beta ? 0.0f : ssm_a[r];
#pragma unroll
    for (int k = 0; k < NT_CAP; ++k) {
        if (k < nt) {
            const float v = wave64_sum(acc[k]);
            if (lane == 0) {
                if (is_beta) {
                    beta[static_cast<size_t>(k) * h_v + r] = gdn_sigmoid(v);
                } else {
                    gate[static_cast<size_t>(k) * h_v + r] = gdn_softplus(v + dt) * sa;
                }
            }
        }
    }
}

/* Fallback batched BF16 alpha/beta projection for non-512-multiple or unaligned inputs. */
__global__ void __launch_bounds__(256)
gdn_ab_wave64_kernel(const float* __restrict__ x,
                     const uint16_t* __restrict__ w_alpha,
                     const uint16_t* __restrict__ w_beta,
                     const float* __restrict__ dt_bias,
                     const float* __restrict__ ssm_a,
                     float* __restrict__ gate,
                     float* __restrict__ beta,
                     int n_embd, int h_v) {
    const int wave = static_cast<int>(threadIdx.x >> 6);
    const int lane = static_cast<int>(threadIdx.x & 63);
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= 2 * h_v) return;
    const int tok = static_cast<int>(blockIdx.y);

    const bool is_beta = (row >= h_v);
    const int r = is_beta ? (row - h_v) : row;
    const uint16_t* wrow = (is_beta ? w_beta : w_alpha) + static_cast<size_t>(r) * n_embd;
    const float* xtok = x + static_cast<size_t>(tok) * n_embd;

    float acc = 0.0f;
    for (int j = lane; j < n_embd; j += 64) {
        acc = fmaf(f32_from_bf16(wrow[j]), xtok[j], acc);
    }
    acc = wave64_sum(acc);
    if (lane != 0) return;

    if (is_beta) {
        beta[static_cast<size_t>(tok) * h_v + r] = gdn_sigmoid(acc);
    } else {
        gate[static_cast<size_t>(tok) * h_v + r] = gdn_softplus(acc + dt_bias[r]) * ssm_a[r];
    }
}

/* Post-op for rocBLAS-computed [n_tok, 2 * h_v] exact FP32 alpha/beta -> exact gate & beta. */
__global__ void __launch_bounds__(256)
gdn_ab_postop_f32_kernel(const float* __restrict__ ab_f32,
                         const float* __restrict__ dt_bias,
                         const float* __restrict__ ssm_a,
                         float* __restrict__ gate,
                         float* __restrict__ beta,
                         int h_v, int n_tok) {
    const int total = n_tok * h_v;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int tok = idx / h_v;
    const int r = idx - tok * h_v;
    const size_t base = static_cast<size_t>(tok) * (2 * h_v);
    const float a = ab_f32[base + r];
    const float b = ab_f32[base + h_v + r];
    gate[idx] = gdn_softplus(a + dt_bias[r]) * ssm_a[r];
    beta[idx] = gdn_sigmoid(b);
}

/*
 * Single-token fused GDN recurrence + RMSNorm + sigmoid(z) gate.
 * Grid = h_v (48), Block = dim3(128, 4) = 512 threads (8 wave64s).
 */
__global__ void __launch_bounds__(512)
gdn_step_norm_wave64_kernel(float* __restrict__ state,
                            const float* __restrict__ q,
                            const float* __restrict__ k,
                            const float* __restrict__ v,
                            const float* __restrict__ gate,
                            const float* __restrict__ beta,
                            const float* __restrict__ z,
                            const float* __restrict__ gamma,
                            float eps,
                            float* __restrict__ y,
                            int h_k, int h_v) {
    __shared__ float sk[kS];
    __shared__ float sq[kS];
    __shared__ float red_kv[kRg][kS];
    __shared__ float red_o[kRg][kS];
    __shared__ float s_wsum[2];

    const int head = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x); /* 0..127 */
    const int rg = static_cast<int>(threadIdx.y);  /* 0..3 */
    const int tid = rg * kS + col;
    const int qh = head % h_k;

    if (tid < kS) {
        sk[tid] = k[qh * kS + tid];
        sq[tid] = q[qh * kS + tid];
    }

    float s[kRpg];
    float* base = state + (static_cast<size_t>(rg * kRpg) * h_v + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
#pragma unroll
    for (int r = 0; r < kRpg; ++r) {
        s[r] = base[static_cast<size_t>(r) * row_stride];
    }
    __syncthreads();

    const float g = expf(gate[head]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < kRpg; ++r) {
        kv = fmaf(s[r], sk[rg * kRpg + r], kv);
    }
    red_kv[rg][col] = kv;
    __syncthreads();

    const float kv_col = (red_kv[0][col] + red_kv[1][col]) + (red_kv[2][col] + red_kv[3][col]);
    const float delta = (v[head * kS + col] - g * kv_col) * beta[head];

    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < kRpg; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * kRpg + r] * delta);
        o = fmaf(s[r], sq[rg * kRpg + r], o);
        base[static_cast<size_t>(r) * row_stride] = s[r];
    }
    red_o[rg][col] = o;
    __syncthreads();

    if (rg == 0) {
        const float oc = ((red_o[0][col] + red_o[1][col]) + (red_o[2][col] + red_o[3][col])) * rsqrtf(static_cast<float>(kS));
        const float sq_sum = wave64_sum(oc * oc);
        if ((col & 63) == 0) s_wsum[col >> 6] = sq_sum;
        __syncthreads();
        const float ss = s_wsum[0] + s_wsum[1];
        const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
        const float zz = z[head * kS + col];
        y[head * kS + col] = oc * scale * gamma[col] * gdn_sigmoid(zz);
    } else {
        __syncthreads();
    }
}

/*
 * ReplaySSM multi-token recurrence kernel (`launch_gdn_step_split` & `launch_gdn_state_replay`):
 *   - Splits the 128 independent columns across 2 CTAs (`grid = dim3(h_v, 2)`, `block = dim3(64, 8)`)
 *     so all 60 CUs on MI50 stay saturated and each thread holds only 16 state floats (`0 B` spill!).
 *   - Runs up to `steps = (n_keep ? min(T, *n_keep) : T)` recurrence steps cleanly in registers.
 *   - `hbuf` layout: `[T, C]` where `q = hbuf[t*C + 0..h_k*S)`, `k = hbuf[t*C + h_k*S..2*h_k*S)`,
 *     `v = hbuf[t*C + 2*h_k*S .. 2*h_k*S + h_v*S)`.
 *   - When `write_out == true`, writes scaled raw outputs (`oc * rsqrt(S)`) for `t >= t_out_begin`
 *     into `y_out[(t - t_out_begin) * h_v * S + head * S + col]`.
 */
__global__ void __launch_bounds__(512)
gdn_step_split_wave64_kernel(float* __restrict__ state,
                             const float* __restrict__ hbuf,
                             int C,
                             const float* __restrict__ gate,
                             const float* __restrict__ beta,
                             float* __restrict__ y_out,
                             int h_k, int h_v, int T,
                             const int32_t* __restrict__ n_keep,
                             int t_out_begin,
                             int write_out) {
    constexpr int kRg8 = 8;
    constexpr int kRpg16 = kS / kRg8; /* 16 */

    __shared__ float sk[kS];
    __shared__ float sq[kS];
    __shared__ float red_kv[kRg8][64];
    __shared__ float red_o[kRg8][64];

    const int steps = (n_keep != nullptr) ? max(0, min(T, *n_keep)) : T;
    if (steps <= 0) return;

    const int head = static_cast<int>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x); /* 0..63 */
    const int col = static_cast<int>(blockIdx.y) * 64 + tx;
    const int rg = static_cast<int>(threadIdx.y); /* 0..7 */
    const int tid = rg * 64 + tx;
    const int qh = head % h_k;

    float s[kRpg16];
    float* base = state + (static_cast<size_t>(rg * kRpg16) * h_v + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
#pragma unroll
    for (int r = 0; r < kRpg16; ++r) {
        s[r] = base[static_cast<size_t>(r) * row_stride];
    }

    const int k_off = h_k * kS;
    const int v_off = 2 * h_k * kS;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    const int row0 = rg * kRpg16;

    for (int t = 0; t < steps; ++t) {
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        if (tid < kS) {
            sq[tid] = ht[qh * kS + tid];
            sk[tid] = ht[k_off + qh * kS + tid];
        }
        __syncthreads();

        const float g = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b = beta[static_cast<size_t>(t) * h_v + head];

        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kRpg16; ++r) {
            kv = fmaf(s[r], sk[row0 + r], kv);
        }
        red_kv[rg][tx] = kv;
        __syncthreads();

        const float kv_col = ((red_kv[0][tx] + red_kv[1][tx]) + (red_kv[2][tx] + red_kv[3][tx]))
                           + ((red_kv[4][tx] + red_kv[5][tx]) + (red_kv[6][tx] + red_kv[7][tx]));
        const float delta = (ht[v_off + head * kS + col] - g * kv_col) * b;

        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kRpg16; ++r) {
            const float sr = fmaf(g, s[r], sk[row0 + r] * delta);
            s[r] = sr;
            if (write_out != 0 && t >= t_out_begin) {
                o = fmaf(sr, sq[row0 + r], o);
            }
        }
        if (write_out != 0 && t >= t_out_begin) {
            red_o[rg][tx] = o;
            __syncthreads();
            if (rg == 0) {
                const float o_sum = ((red_o[0][tx] + red_o[1][tx]) + (red_o[2][tx] + red_o[3][tx]))
                                  + ((red_o[4][tx] + red_o[5][tx]) + (red_o[6][tx] + red_o[7][tx]));
                y_out[static_cast<size_t>(t - t_out_begin) * (h_v * kS) + head * kS + col] = o_sum * inv_sqrt_s;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kRpg16; ++r) {
        base[static_cast<size_t>(r) * row_stride] = s[r];
    }
}

/*
 * Prefill `quad2c` multi-token GDN recurrence (measured faster than WY16/WY32 on gfx906):
 *   - Grid = dim3(h_v, 2) = 96 CTAs across 60 MI50 CUs, Block = dim3(64, 8) = 512 threads.
 *   - Keeps the entire 128x128 head state S in registers (`float s[16]`/thread -> 0 B spill!)
 *     across all T tokens with ZERO HBM traffic for S during the loop.
 */
__global__ void __launch_bounds__(512)
gdn_rec_quad2c_wave64_kernel(float* __restrict__ state,
                             const float* __restrict__ hbuf,
                             const float* __restrict__ gate,
                             const float* __restrict__ beta,
                             float* __restrict__ oc_out,
                             int64_t T) {
    constexpr int kRg8 = 8;
    constexpr int kRpg16 = kS / kRg8; /* 16 */

    __shared__ float sk[kS];
    __shared__ float sq[kS];
    __shared__ float red_kv[kRg8][64];
    __shared__ float red_o[kRg8][64];

    const int head = static_cast<int>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x); /* 0..63 */
    const int col = static_cast<int>(blockIdx.y) * 64 + tx;
    const int rg = static_cast<int>(threadIdx.y); /* 0..7 */
    const int tid = rg * 64 + tx;
    const int qh = head % kGdnHK;

    float s[kRpg16];
    float* base = state + (static_cast<size_t>(rg * kRpg16) * kGdnHV + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(kGdnHV) * kS;
#pragma unroll
    for (int r = 0; r < kRpg16; ++r) {
        s[r] = base[static_cast<size_t>(r) * row_stride];
    }

    constexpr int kKOff = kGdnHK * kS;
    constexpr int kVOff = 2 * kGdnHK * kS;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    const int row0 = rg * kRpg16;

    for (int64_t t = 0; t < T; ++t) {
        const float* ht = hbuf + static_cast<size_t>(t) * kGdnConvChannels;
        if (tid < kS) {
            sq[tid] = ht[qh * kS + tid];
            sk[tid] = ht[kKOff + qh * kS + tid];
        }
        __syncthreads();

        const float g = expf(gate[static_cast<size_t>(t) * kGdnHV + head]);
        const float b = beta[static_cast<size_t>(t) * kGdnHV + head];

        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kRpg16; ++r) {
            kv = fmaf(s[r], sk[row0 + r], kv);
        }
        red_kv[rg][tx] = kv;
        __syncthreads();

        const float kv_col = ((red_kv[0][tx] + red_kv[1][tx]) + (red_kv[2][tx] + red_kv[3][tx]))
                           + ((red_kv[4][tx] + red_kv[5][tx]) + (red_kv[6][tx] + red_kv[7][tx]));
        const float delta = (ht[kVOff + head * kS + col] - g * kv_col) * b;

        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kRpg16; ++r) {
            const float sr = fmaf(g, s[r], sk[row0 + r] * delta);
            s[r] = sr;
            o = fmaf(sr, sq[row0 + r], o);
        }
        red_o[rg][tx] = o;
        __syncthreads();

        if (rg == 0) {
            const float o_sum = ((red_o[0][tx] + red_o[1][tx]) + (red_o[2][tx] + red_o[3][tx]))
                              + ((red_o[4][tx] + red_o[5][tx]) + (red_o[6][tx] + red_o[7][tx]));
            oc_out[static_cast<size_t>(t) * kGdnValueDim + head * kS + col] = o_sum * inv_sqrt_s;
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kRpg16; ++r) {
        base[static_cast<size_t>(r) * row_stride] = s[r];
    }
}

/* Batched RMSNorm + sigmoid(z) gate across `rows` heads of dimension `S = 128` (`rows = T * h_v`). */
__global__ void __launch_bounds__(128)
gdn_out_norm_batch_wave64_kernel(const float* __restrict__ z,
                                 const float* __restrict__ gamma,
                                 float eps,
                                 float* __restrict__ y,
                                 int64_t rows) {
    __shared__ float s_wave[2];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int d = static_cast<int>(threadIdx.x);
    const size_t idx = static_cast<size_t>(row) * kS + d;

    const float oc = y[idx];
    const float sq = wave64_sum(oc * oc);
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float ss = s_wave[0] + s_wave[1];
    const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
    y[idx] = oc * scale * gamma[d] * gdn_sigmoid(z[idx]);
}

/* Fused GDN RMSNorm + sigmoid(z) gate + clamped FP16 output (0 ULP exact to `gdn_out_norm_batch` +
 * `to_f16_kernel`, eliminates 36 launches + FP32 HBM2 round-trips per prefill chunk!).
 * `Z_IS_F16 = true` consumes rocBLAS HHSS FP16 `z_f16` directly (0 ULP exact to `f16_to_f32` + load!). */
template <bool Z_IS_F16>
__global__ void __launch_bounds__(128)
gdn_out_norm_to_f16_kernel(const void* __restrict__ z_ptr,
                           const float* __restrict__ gamma,
                           float eps,
                           const float* __restrict__ y_in,
                           uint16_t* __restrict__ y_f16_out,
                           int64_t rows) {
    __shared__ float s_wave[2];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int d = static_cast<int>(threadIdx.x);
    const size_t idx = static_cast<size_t>(row) * kS + d;

    const float oc = y_in[idx];
    const float sq = wave64_sum(oc * oc);
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float ss = s_wave[0] + s_wave[1];
    const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
    const float zv = Z_IS_F16
        ? f32_from_f16(reinterpret_cast<const uint16_t*>(z_ptr)[idx])
        : reinterpret_cast<const float*>(z_ptr)[idx];
    const float v = oc * scale * gamma[d] * gdn_sigmoid(zv);
    y_f16_out[idx] = f16_from_f32(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
}

/* Fused GDN RMSNorm + sigmoid(z) gate + direct Q8_1 quantization (4 subwaves of 32 lanes/CTA = 4 Q8_1 blocks,
 * 0 ULP exact to separate `gdn_out_norm_batch` + `quantize_q8_1`, eliminates 36 launches + HBM2 round-trips!). */
__global__ void __launch_bounds__(128)
gdn_out_norm_to_q8_1_kernel(const float* __restrict__ z,
                            const float* __restrict__ gamma,
                            float eps,
                            const float* __restrict__ y_in,
                            block_q8_1* __restrict__ y_q8_out,
                            int64_t rows) {
    __shared__ float s_wave[2];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int d = static_cast<int>(threadIdx.x);
    const size_t idx = static_cast<size_t>(row) * kS + d;

    const float oc = y_in[idx];
    const float sq = wave64_sum(oc * oc);
    if ((d & 63) == 0) s_wave[d >> 6] = sq;
    __syncthreads();
    const float ss = s_wave[0] + s_wave[1];
    const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
    const float xi = oc * scale * gamma[d] * gdn_sigmoid(z[idx]);

    const float amax = subwave32_max(fabsf(xi));
    const float sum = subwave32_sum(xi);
    const float dq = q8_1_finite(amax / 127.0f);
    const size_t ib = (static_cast<size_t>(row) << 2) + static_cast<size_t>(d >> 5);
    const int lane = d & 31;
    y_q8_out[ib].qs[lane] = q8_1_quant(xi, dq, amax);
    if (lane == 0) y_q8_out[ib].ds = q8_1_ds(dq, sum);
}

/*
 * Exact FP32/FP64 Chunked WY GDN Recurrence (CH = 16, zero approximation, zero scratch spills):
 *   1. `gdn_wy_plan_chunks_kernel`: GPU-resident chunk descriptor builder from `seq_offsets`.
 *   2. `gdn_wy_prep_kernel` (`grid = (max_chunks, 48)`, `block = 256`, ~11.8 KiB LDS -> 5 CTAs/CU):
 *        Fully parallel across ALL chunks x 48 heads. Accumulates `G_t = sum_{i<=t} max(g_i, -100)`
 *        in FP64 (eliminating catastrophic cancellation on fast-forgetting heads) and computes
 *        exact FP64 unit lower-triangular inverse `A = (I + L)^{-1}` (`cond <= (1+|L|)^16`, exact
 *        to 1e-15), then materializes `W = A(diag(beta*exp(G)) K)`, `U = A(diag(beta) V)`, and
 *        `M[t,j] = exp(G_t - G_j)(q_t . k_j)`.
 *   3. `gdn_wy_scan_kernel` (`grid = (48, num_seqs, 4)`, `block = dim3(32, 8) = 256`, ~15.4 KiB LDS):
 *        Keeps the entire 128x128 head state `S` 100% in VGPRs (`sv[16]`/thread across 4 CTAs/head)
 *        across ALL chunks of each sequence with compile-time unrolled `kTile = 8` fast-path.
 */
constexpr int kWyCh = 16;

__global__ void __launch_bounds__(64)
gdn_wy_plan_chunks_kernel(const uint32_t* __restrict__ seq_offsets,
                          uint32_t num_seqs,
                          uint32_t max_chunks,
                          uint32_t* __restrict__ seq_chunk_off,
                          uint32_t* __restrict__ chunk_lo,
                          uint32_t* __restrict__ chunk_len,
                          uint32_t* __restrict__ total_chunks) {
    if (threadIdx.x != 0) return;
    uint32_t cur = 0u;
    seq_chunk_off[0] = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const uint32_t lo = seq_offsets[s];
        const uint32_t hi = seq_offsets[s + 1];
        for (uint32_t p = lo; p < hi; p += kWyCh) {
            if (cur < max_chunks) {
                chunk_lo[cur] = p;
                chunk_len[cur] = min(static_cast<uint32_t>(kWyCh), hi - p);
                ++cur;
            }
        }
        seq_chunk_off[s + 1] = cur;
    }
    total_chunks[0] = cur;
}

__global__ void __launch_bounds__(256)
gdn_wy_prep_kernel(const uint32_t* __restrict__ chunk_lo,
                   const uint32_t* __restrict__ chunk_len,
                   const uint32_t* __restrict__ total_chunks,
                   const float* __restrict__ h_all,
                   const float* __restrict__ gate_all,
                   const float* __restrict__ beta_all,
                   float* __restrict__ W_buf,
                   float* __restrict__ U_buf,
                   float* __restrict__ M_buf,
                   float* __restrict__ g_exp_buf,
                   float* __restrict__ g_end_buf,
                   float* __restrict__ decay_end_buf) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x);
    if (c >= total_chunks[0]) return;
    const int head = static_cast<int>(blockIdx.y); /* 0..47 */
    const int qh = head % kGdnHK;
    const int tid = static_cast<int>(threadIdx.x); /* 0..255 */

    __shared__ float s_kv[kWyCh][kS + 1];
    __shared__ float s_L[kWyCh][kWyCh + 1];
    __shared__ double s_A[kWyCh][kWyCh + 1];
    __shared__ double s_gamma[kWyCh];
    __shared__ float s_beta[kWyCh];
    __shared__ float s_gexp[kWyCh];

    const uint32_t tok0 = chunk_lo[c];
    const int len = static_cast<int>(chunk_len[c]);
    const size_t ch_head = static_cast<size_t>(c) * kGdnHV + head;

    if (tid == 0) {
        double acc = 0.0;
        for (int t = 0; t < len; ++t) {
            const size_t idx = static_cast<size_t>(tok0 + t) * kGdnHV + head;
            /* Clamp below -100 (exp(-100) = 3.7e-44 == 0.0f in FP32) and accumulate in FP64
             * so fast-forgetting heads NEVER suffer catastrophic subtraction cancellation! */
            acc += fmax(static_cast<double>(gate_all[idx]), -100.0);
            s_gamma[t] = acc;
            s_beta[t] = beta_all[idx];
        }
    }
    __syncthreads();

    if (tid < len) {
        const float ge = static_cast<float>(exp(s_gamma[tid]));
        const float gend = static_cast<float>(exp(s_gamma[len - 1] - s_gamma[tid]));
        s_gexp[tid] = ge;
        g_exp_buf[ch_head * kWyCh + tid] = ge;
        g_end_buf[ch_head * kWyCh + tid] = gend;
        if (tid == len - 1) {
            decay_end_buf[ch_head] = ge;
        }
    }

    constexpr int kKOff = kGdnHK * kS;
    constexpr int kVOff = 2 * kGdnHK * kS;

    /* Load K[0..len-1, 0..127] into padded bank-conflict-free s_kv[16][129]. */
    for (int i = tid; i < len * kS; i += 256) {
        const int t = i >> 7;
        const int d = i & 127;
        s_kv[t][d] = h_all[static_cast<size_t>(tok0 + t) * kGdnConvChannels + kKOff + qh * kS + d];
    }
    __syncthreads();

    /* Compute strictly lower-triangular L[t][j] = beta_t * exp(G_t - G_j) * (k_t . k_j) and init A = I. */
    const int n2 = len * len;
    if (tid < n2) {
        const int t = tid / len;
        const int j = tid - t * len;
        float v = 0.0f;
        if (j < t) {
            float dot = 0.0f;
#pragma unroll 4
            for (int d = 0; d < kS; ++d) {
                dot = fmaf(s_kv[t][d], s_kv[j][d], dot);
            }
            v = static_cast<float>(static_cast<double>(s_beta[t]) * exp(s_gamma[t] - s_gamma[j]) * static_cast<double>(dot));
        }
        s_L[t][j] = v;
        s_A[t][j] = (t == j) ? 1.0 : 0.0;
    }
    __syncthreads();

    /* Exact FP64 unit lower-triangular inversion A = (I + L)^{-1} in wave 0 (16 lanes, exact to 1e-15). */
    if (tid < kWyCh) {
        volatile double* vA = &s_A[0][0];
        for (int t = 1; t < len; ++t) {
            if (tid < t) {
                double acc = 0.0;
                for (int m = tid; m < t; ++m) {
                    acc = fma(static_cast<double>(s_L[t][m]), vA[m * (kWyCh + 1) + tid], acc);
                }
                vA[t * (kWyCh + 1) + tid] = -acc;
            }
            wave_fence();
        }
    }
    __syncthreads();

    /* Reuse s_L to hold A_bk[t][j] = A[t][j] * beta[j] * exp(G[j]) for W = A_bk @ K. */
    if (tid < n2) {
        const int t = tid / len;
        const int j = tid - t * len;
        s_L[t][j] = (j <= t)
            ? static_cast<float>(s_A[t][j] * static_cast<double>(s_beta[j]) * exp(s_gamma[j]))
            : 0.0f;
    }
    __syncthreads();

    /* Write W[tok0 + t, head, d] = sum_{j<=t} A_bk[t][j] * K[j][d] (coalesced 128-lane stores!). */
    {
        const int d = tid & 127;
        const int tg = tid >> 7; /* 0 or 1 */
        for (int t = tg; t < len; t += 2) {
            float wv = 0.0f;
            for (int j = 0; j <= t; ++j) {
                wv = fmaf(s_L[t][j], s_kv[j][d], wv);
            }
            W_buf[(static_cast<size_t>(tok0 + t) * kGdnHV + head) * kS + d] = wv;
        }
    }

    /* Compute M[t][j] = exp(G_t - G_j) * (q_t . k_j) for j <= t while unscaled K is still in s_kv! */
    {
        const int wave = tid >> 6; /* 0..3 */
        const int lane = tid & 63; /* 0..63 */
        float* m_dst = M_buf + ch_head * (kWyCh * kWyCh);
        for (int t = wave; t < len; t += 4) {
            const float* qt = h_all + static_cast<size_t>(tok0 + t) * kGdnConvChannels + qh * kS;
            const float q0 = qt[lane];
            const float q1 = qt[lane + 64];
            const double gt = s_gamma[t];
            for (int j = 0; j <= t; ++j) {
                const float prod = fmaf(q0, s_kv[j][lane], q1 * s_kv[j][lane + 64]);
                const float dot = wave64_sum(prod);
                if (lane == 0) {
                    m_dst[t * kWyCh + j] = static_cast<float>(exp(gt - s_gamma[j]) * static_cast<double>(dot));
                }
            }
        }
    }
    __syncthreads();

    /* Load beta[j] * V[j, d] into s_kv[16][129] and compute U[tok0 + t, head, d] = sum_{j<=t} A[t][j] * (beta_j V_j). */
    for (int i = tid; i < len * kS; i += 256) {
        const int j = i >> 7;
        const int d = i & 127;
        s_kv[j][d] = s_beta[j] * h_all[static_cast<size_t>(tok0 + j) * kGdnConvChannels + kVOff + head * kS + d];
    }
    __syncthreads();

    {
        const int d = tid & 127;
        const int tg = tid >> 7;
        for (int t = tg; t < len; t += 2) {
            float uv = 0.0f;
            for (int j = 0; j <= t; ++j) {
                uv = fmaf(static_cast<float>(s_A[t][j]), s_kv[j][d], uv);
            }
            U_buf[(static_cast<size_t>(tok0 + t) * kGdnHV + head) * kS + d] = uv;
        }
    }
}

__global__ void __launch_bounds__(256)
gdn_wy_scan_kernel(uint8_t* __restrict__ gdn_slot_states,
                   size_t stage_gdn_bytes,
                   uint32_t gdn_local_idx,
                   const uint32_t* __restrict__ seq_chunk_off,
                   const uint32_t* __restrict__ chunk_lo,
                   const uint32_t* __restrict__ chunk_len,
                   const uint16_t* __restrict__ slot_ids,
                   const float* __restrict__ h_all,
                   const float* __restrict__ W_buf,
                   const float* __restrict__ U_buf,
                   const float* __restrict__ M_buf,
                   const float* __restrict__ g_exp_buf,
                   const float* __restrict__ g_end_buf,
                   const float* __restrict__ decay_end_buf,
                   float* __restrict__ oc_all) {
    constexpr int kRg8 = 8;
    constexpr int kRpg16 = kS / kRg8; /* 16 */
    constexpr int kTile = 8;

    __shared__ float s_wkq[kTile][kS + 1];
    __shared__ float s_red[kRg8][kTile][33];
    __shared__ float s_delta[kWyCh][33];
    __shared__ float s_M[kWyCh][kWyCh + 1];
    __shared__ float s_gexp[kWyCh];
    __shared__ float s_gend[kWyCh];

    const int head = static_cast<int>(blockIdx.x); /* 0..47 */
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    const int tx = static_cast<int>(threadIdx.x);  /* 0..31 */
    const int rg = static_cast<int>(threadIdx.y);  /* 0..7 */
    const int tid = rg * 32 + tx;                  /* 0..255 */
    const int col = static_cast<int>(blockIdx.z) * 32 + tx;
    const int row0 = rg * kRpg16;
    const int qh = head % kGdnHK;

    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    const uint32_t c_lo = seq_chunk_off[s];
    const uint32_t c_hi = seq_chunk_off[s + 1];
    if (c_lo >= c_hi) return;

    float* state = reinterpret_cast<float*>(
        gdn_slot_states + static_cast<size_t>(slot_id) * stage_gdn_bytes
        + static_cast<size_t>(gdn_local_idx) * kGdnBytesPerLayer);
    float* base = state + (static_cast<size_t>(row0) * kGdnHV + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(kGdnHV) * kS;

    float sv[kRpg16];
#pragma unroll
    for (int r = 0; r < kRpg16; ++r) {
        sv[r] = base[static_cast<size_t>(r) * row_stride];
    }

    constexpr int kKOff = kGdnHK * kS;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));

    for (uint32_t c = c_lo; c < c_hi; ++c) {
        const uint32_t tok0 = chunk_lo[c];
        const int len = static_cast<int>(chunk_len[c]);
        const size_t ch_head = static_cast<size_t>(c) * kGdnHV + head;
        const float* m_src = M_buf + ch_head * (kWyCh * kWyCh);

        if (tid < len * kWyCh) {
            const int t = tid >> 4;
            const int j = tid & 15;
            s_M[t][j] = (j <= t) ? m_src[tid] : 0.0f;
        }
        if (tid < len) {
            s_gexp[tid] = g_exp_buf[ch_head * kWyCh + tid];
            s_gend[tid] = g_end_buf[ch_head * kWyCh + tid];
        }
        const float decay_end = decay_end_buf[ch_head];
        __syncthreads();

        /* Phase 1: Delta[0..len-1, col] = U - W @ S (8-token tiles, compile-time unrolled fast-path). */
        for (int t0 = 0; t0 < len; t0 += kTile) {
            const int nt = min(kTile, len - t0);
            for (int i = tid; i < nt * kS; i += 256) {
                const int k = i >> 7;
                const int d = i & 127;
                s_wkq[k][d] = W_buf[(static_cast<size_t>(tok0 + t0 + k) * kGdnHV + head) * kS + d];
            }
            __syncthreads();

            float ws[kTile];
#pragma unroll
            for (int k = 0; k < kTile; ++k) ws[k] = 0.0f;
            if (nt == kTile) {
#pragma unroll
                for (int r = 0; r < kRpg16; ++r) {
                    const float svr = sv[r];
                    const int rr = row0 + r;
#pragma unroll
                    for (int k = 0; k < kTile; ++k) {
                        ws[k] = fmaf(s_wkq[k][rr], svr, ws[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < kTile; ++k) s_red[rg][k][tx] = ws[k];
            } else {
                for (int r = 0; r < kRpg16; ++r) {
                    const float svr = sv[r];
                    const int rr = row0 + r;
                    for (int k = 0; k < nt; ++k) {
                        ws[k] = fmaf(s_wkq[k][rr], svr, ws[k]);
                    }
                }
                for (int k = 0; k < nt; ++k) s_red[rg][k][tx] = ws[k];
            }
            __syncthreads();

            if (rg < nt) {
                const float sum_ws = ((s_red[0][rg][tx] + s_red[1][rg][tx]) + (s_red[2][rg][tx] + s_red[3][rg][tx]))
                                   + ((s_red[4][rg][tx] + s_red[5][rg][tx]) + (s_red[6][rg][tx] + s_red[7][rg][tx]));
                const float uv = U_buf[(static_cast<size_t>(tok0 + t0 + rg) * kGdnHV + head) * kS + col];
                s_delta[t0 + rg][tx] = uv - sum_ws;
            }
            __syncthreads();
        }

        /* Phase 2: O[0..len-1, col] = (Q_sc @ S + M @ Delta) * inv_sqrt_s (8-token tiles). */
        for (int t0 = 0; t0 < len; t0 += kTile) {
            const int nt = min(kTile, len - t0);
            for (int i = tid; i < nt * kS; i += 256) {
                const int k = i >> 7;
                const int d = i & 127;
                s_wkq[k][d] = s_gexp[t0 + k]
                            * h_all[static_cast<size_t>(tok0 + t0 + k) * kGdnConvChannels + qh * kS + d];
            }
            __syncthreads();

            float qs[kTile];
#pragma unroll
            for (int k = 0; k < kTile; ++k) qs[k] = 0.0f;
            if (nt == kTile) {
#pragma unroll
                for (int r = 0; r < kRpg16; ++r) {
                    const float svr = sv[r];
                    const int rr = row0 + r;
#pragma unroll
                    for (int k = 0; k < kTile; ++k) {
                        qs[k] = fmaf(s_wkq[k][rr], svr, qs[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < kTile; ++k) s_red[rg][k][tx] = qs[k];
            } else {
                for (int r = 0; r < kRpg16; ++r) {
                    const float svr = sv[r];
                    const int rr = row0 + r;
                    for (int k = 0; k < nt; ++k) {
                        qs[k] = fmaf(s_wkq[k][rr], svr, qs[k]);
                    }
                }
                for (int k = 0; k < nt; ++k) s_red[rg][k][tx] = qs[k];
            }
            __syncthreads();

            if (rg < nt) {
                const int t = t0 + rg;
                float o_val = ((s_red[0][rg][tx] + s_red[1][rg][tx]) + (s_red[2][rg][tx] + s_red[3][rg][tx]))
                            + ((s_red[4][rg][tx] + s_red[5][rg][tx]) + (s_red[6][rg][tx] + s_red[7][rg][tx]));
                for (int j = 0; j <= t; ++j) {
                    o_val = fmaf(s_M[t][j], s_delta[j][tx], o_val);
                }
                oc_all[(static_cast<size_t>(tok0 + t) * kGdnHV + head) * kS + col] = o_val * inv_sqrt_s;
            }
            __syncthreads();
        }

        /* Phase 3: S = decay_end * S + K_end^T @ Delta (pure outer product, zero reductions!). */
#pragma unroll
        for (int r = 0; r < kRpg16; ++r) {
            sv[r] *= decay_end;
        }
        for (int t0 = 0; t0 < len; t0 += kTile) {
            const int nt = min(kTile, len - t0);
            for (int i = tid; i < nt * kS; i += 256) {
                const int k = i >> 7;
                const int d = i & 127;
                s_wkq[k][d] = s_gend[t0 + k]
                            * h_all[static_cast<size_t>(tok0 + t0 + k) * kGdnConvChannels + kKOff + qh * kS + d];
            }
            __syncthreads();

            if (nt == kTile) {
#pragma unroll
                for (int k = 0; k < kTile; ++k) {
                    const float dk = s_delta[t0 + k][tx];
#pragma unroll
                    for (int r = 0; r < kRpg16; ++r) {
                        sv[r] = fmaf(s_wkq[k][row0 + r], dk, sv[r]);
                    }
                }
            } else {
                for (int k = 0; k < nt; ++k) {
                    const float dk = s_delta[t0 + k][tx];
#pragma unroll
                    for (int r = 0; r < kRpg16; ++r) {
                        sv[r] = fmaf(s_wkq[k][row0 + r], dk, sv[r]);
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < kRpg16; ++r) {
        base[static_cast<size_t>(r) * row_stride] = sv[r];
    }
}

} /* anonymous namespace */

VegaStatus launch_gdn_conv_l2(float* conv_hist, const float* qkv, const float* conv_w, float* h_out,
                              int channels, int qk_heads, float eps, hipStream_t stream) noexcept {
    if (channels <= 0) return VEGA_OK;
    if (conv_hist == nullptr || qkv == nullptr || conv_w == nullptr || h_out == nullptr ||
        (channels % kS) != 0 || qk_heads < 0 || qk_heads > channels / kS) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(gdn_conv_l2_wave64_kernel,
                       dim3(static_cast<unsigned>(channels / kS)),
                       dim3(kS),
                       0,
                       stream,
                       conv_hist, qkv, conv_w, h_out, qk_heads, eps);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_ab_batch_impl(int impl, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                                    const float* dt_bias, const float* ssm_a, float* gate, float* beta,
                                    int n_embd, int h_v, int n_tok, hipStream_t stream) noexcept {
    if (h_v <= 0 || n_tok <= 0) return VEGA_OK;
    if (x == nullptr || w_alpha == nullptr || w_beta == nullptr || dt_bias == nullptr ||
        ssm_a == nullptr || gate == nullptr || beta == nullptr || n_embd <= 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    const bool wide_ok = ((n_embd & 511) == 0)
                      && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(w_alpha) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(w_beta) & 15u) == 0u);
    if (wide_ok && impl > 0 && n_embd == 2560 && n_tok <= impl) {
        gdn_ab_tok_wave64_kernel<5><<<dim3(static_cast<unsigned>(2 * h_v), static_cast<unsigned>(n_tok)), 64, 0,
                                      stream>>>(x, w_alpha, w_beta, dt_bias, ssm_a, gate, beta, h_v);
        return status_from_hip(hipGetLastError());
    }
    if (wide_ok) {
        const unsigned nb = static_cast<unsigned>((2 * h_v + 1) / 2);
        const unsigned nb1 = static_cast<unsigned>(2 * h_v);
        for (int t0 = 0; t0 < n_tok; t0 += 16) {
            const int nt = (n_tok - t0 < 16) ? (n_tok - t0) : 16;
            const float* xt = x + static_cast<size_t>(t0) * n_embd;
            float* gt = gate + static_cast<size_t>(t0) * h_v;
            float* bt = beta + static_cast<size_t>(t0) * h_v;
            switch (nt) {
                case 1: gdn_ab_wide1_wave64_kernel<1><<<nb1, 64, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v); break;
                case 2: gdn_ab_wide1_wave64_kernel<2><<<nb1, 64, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v); break;
                case 3: gdn_ab_wide1_wave64_kernel<3><<<nb1, 64, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v); break;
                case 4: gdn_ab_wide1_wave64_kernel<4><<<nb1, 64, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v); break;
                case 5: gdn_ab_wide_wave64_kernel<5><<<nb, 128, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v); break;
                case 6: gdn_ab_wide_wave64_kernel<6><<<nb, 128, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v); break;
                case 7: gdn_ab_wide_wave64_kernel<7><<<nb, 128, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v); break;
                case 8: gdn_ab_wide_wave64_kernel<8><<<nb, 128, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v); break;
                default: gdn_ab_wide_cap_wave64_kernel<16><<<nb, 128, 0, stream>>>(xt, w_alpha, w_beta, dt_bias, ssm_a, gt, bt, n_embd, h_v, nt); break;
            }
        }
        return status_from_hip(hipGetLastError());
    }
    hipLaunchKernelGGL(gdn_ab_wave64_kernel,
                       dim3(static_cast<unsigned>((2 * h_v + 3) / 4), static_cast<unsigned>(n_tok)),
                       dim3(256),
                       0,
                       stream,
                       x, w_alpha, w_beta, dt_bias, ssm_a, gate, beta, n_embd, h_v);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_ab_batch(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                               const float* dt_bias, const float* ssm_a, float* gate, float* beta,
                               int n_embd, int h_v, int n_tok, hipStream_t stream) noexcept {
    return launch_gdn_ab_batch_impl(kM9GdnAbTokMax, x, w_alpha, w_beta, dt_bias, ssm_a, gate, beta, n_embd, h_v,
                                    n_tok, stream);
}

VegaStatus launch_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                         const float* dt_bias, const float* ssm_a, float* gate, float* beta,
                         int n_embd, int h_v, hipStream_t stream) noexcept {
    return launch_gdn_ab_batch(x, w_alpha, w_beta, dt_bias, ssm_a, gate, beta, n_embd, h_v, 1, stream);
}

VegaStatus launch_gdn_ab_postop_f32(const float* ab_f32, const float* dt_bias, const float* ssm_a,
                                    float* gate, float* beta, int h_v, int n_tok,
                                    hipStream_t stream) noexcept {
    if (h_v <= 0 || n_tok <= 0) return VEGA_OK;
    if (ab_f32 == nullptr || dt_bias == nullptr || ssm_a == nullptr || gate == nullptr || beta == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int total = n_tok * h_v;
    hipLaunchKernelGGL(gdn_ab_postop_f32_kernel,
                       dim3(static_cast<unsigned>((total + 255) / 256)),
                       dim3(256),
                       0,
                       stream,
                       ab_f32, dt_bias, ssm_a, gate, beta, h_v, n_tok);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_step_norm(float* state, const float* q, const float* k, const float* v,
                                const float* gate, const float* beta, const float* z,
                                const float* gamma, float eps, float* y, int h_k, int h_v,
                                hipStream_t stream) noexcept {
    if (state == nullptr || q == nullptr || k == nullptr || v == nullptr || gate == nullptr ||
        beta == nullptr || z == nullptr || gamma == nullptr || y == nullptr ||
        h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(gdn_step_norm_wave64_kernel,
                       dim3(static_cast<unsigned>(h_v)),
                       dim3(kS, kRg),
                       0,
                       stream,
                       state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_step_split(float* state, const float* hbuf, int C, const float* gate,
                                 const float* beta, float* y_out, int h_k, int h_v, int T,
                                 const int32_t* n_keep, int t_out_begin, bool write_out,
                                 hipStream_t stream) noexcept {
    if (T <= 0) return VEGA_OK;
    if (state == nullptr || hbuf == nullptr || gate == nullptr || beta == nullptr ||
        (write_out && y_out == nullptr) || h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 ||
        C < (2 * h_k + h_v) * kS) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(gdn_step_split_wave64_kernel,
                       dim3(static_cast<unsigned>(h_v), 2u),
                       dim3(64, 8),
                       0,
                       stream,
                       state, hbuf, C, gate, beta, y_out, h_k, h_v, T, n_keep,
                       t_out_begin, write_out ? 1 : 0);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_state_replay(float* state, const float* hbuf, int C, const float* gate,
                                   const float* beta, int h_k, int h_v, int T,
                                   const int32_t* n_keep, hipStream_t stream) noexcept {
    return launch_gdn_step_split(state, hbuf, C, gate, beta, nullptr, h_k, h_v, T,
                                 n_keep, 0, false, stream);
}

VegaStatus launch_gdn_rec_quad2c(float* state, const float* hbuf, const float* gate, const float* beta,
                                 float* oc_out, int64_t T, hipStream_t stream) noexcept {
    if (T <= 0) return VEGA_OK;
    if (state == nullptr || hbuf == nullptr || gate == nullptr || beta == nullptr || oc_out == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(gdn_rec_quad2c_wave64_kernel,
                       dim3(static_cast<unsigned>(kGdnHV), 2u),
                       dim3(64, 8),
                       0,
                       stream,
                       state, hbuf, gate, beta, oc_out, T);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_out_norm_batch(const float* z, const float* gamma, float eps, float* y,
                                     int64_t rows, hipStream_t stream) noexcept {
    if (rows <= 0) return VEGA_OK;
    if (z == nullptr || gamma == nullptr || y == nullptr) return VEGA_ERR_INVALID_ARG;
    hipLaunchKernelGGL(gdn_out_norm_batch_wave64_kernel,
                       dim3(static_cast<unsigned>(rows)),
                       dim3(kS),
                       0,
                       stream,
                       z, gamma, eps, y, rows);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_out_norm_to_f16(const float* z, const float* gamma, float eps,
                                      const float* y_in, uint16_t* y_f16_out,
                                      int64_t rows, hipStream_t stream) noexcept {
    if (rows <= 0) return VEGA_OK;
    if (z == nullptr || gamma == nullptr || y_in == nullptr || y_f16_out == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL((gdn_out_norm_to_f16_kernel<false>),
                       dim3(static_cast<unsigned>(rows)),
                       dim3(kS),
                       0,
                       stream,
                       reinterpret_cast<const void*>(z), gamma, eps, y_in, y_f16_out, rows);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_out_norm_z_f16_to_f16(const uint16_t* z_f16, const float* gamma, float eps,
                                            const float* y_in, uint16_t* y_f16_out,
                                            int64_t rows, hipStream_t stream) noexcept {
    if (rows <= 0) return VEGA_OK;
    if (z_f16 == nullptr || gamma == nullptr || y_in == nullptr || y_f16_out == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL((gdn_out_norm_to_f16_kernel<true>),
                       dim3(static_cast<unsigned>(rows)),
                       dim3(kS),
                       0,
                       stream,
                       reinterpret_cast<const void*>(z_f16), gamma, eps, y_in, y_f16_out, rows);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_out_norm_to_q8_1(const float* z, const float* gamma, float eps,
                                       const float* y_in, block_q8_1* y_q8_out,
                                       int64_t rows, hipStream_t stream) noexcept {
    if (rows <= 0) return VEGA_OK;
    if (z == nullptr || gamma == nullptr || y_in == nullptr || y_q8_out == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(gdn_out_norm_to_q8_1_kernel,
                       dim3(static_cast<unsigned>(rows)),
                       dim3(kS),
                       0,
                       stream,
                       z, gamma, eps, y_in, y_q8_out, rows);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_chunked_wy_multiseq(uint8_t* gdn_slot_states, size_t stage_gdn_bytes,
                                          uint32_t gdn_local_idx, uint32_t num_seqs, int n_tok,
                                          const uint32_t* seq_offsets, const uint16_t* slot_ids,
                                          const float* h_all, const float* gate_all,
                                          const float* beta_all, float* oc_all,
                                          void* scratch_ptr, size_t scratch_bytes,
                                          hipStream_t stream) noexcept {
    if (n_tok <= 0 || num_seqs == 0u) return VEGA_OK;
    if (gdn_slot_states == nullptr || seq_offsets == nullptr || slot_ids == nullptr ||
        h_all == nullptr || gate_all == nullptr || beta_all == nullptr ||
        oc_all == nullptr || scratch_ptr == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }

    const uint32_t max_chunks = static_cast<uint32_t>((n_tok + kWyCh - 1) / kWyCh) + num_seqs;
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    uint8_t* ptr = reinterpret_cast<uint8_t*>(scratch_ptr);
    size_t used = 0u;
    auto alloc_u32 = [&](size_t count) -> uint32_t* {
        const size_t bytes = align256(count * sizeof(uint32_t));
        if (used + bytes > scratch_bytes) return nullptr;
        auto* out = reinterpret_cast<uint32_t*>(ptr + used);
        used += bytes;
        return out;
    };
    auto alloc_f32 = [&](size_t count) -> float* {
        const size_t bytes = align256(count * sizeof(float));
        if (used + bytes > scratch_bytes) return nullptr;
        auto* out = reinterpret_cast<float*>(ptr + used);
        used += bytes;
        return out;
    };

    uint32_t* d_seq_chunk_off = alloc_u32(static_cast<size_t>(num_seqs) + 1u);
    uint32_t* d_chunk_lo = alloc_u32(max_chunks);
    uint32_t* d_chunk_len = alloc_u32(max_chunks);
    uint32_t* d_total_chunks = alloc_u32(1u);
    float* d_W = alloc_f32(static_cast<size_t>(n_tok) * kGdnValueDim);
    float* d_U = alloc_f32(static_cast<size_t>(n_tok) * kGdnValueDim);
    float* d_M = alloc_f32(static_cast<size_t>(max_chunks) * kGdnHV * kWyCh * kWyCh);
    float* d_g_exp = alloc_f32(static_cast<size_t>(max_chunks) * kGdnHV * kWyCh);
    float* d_g_end = alloc_f32(static_cast<size_t>(max_chunks) * kGdnHV * kWyCh);
    float* d_decay_end = alloc_f32(static_cast<size_t>(max_chunks) * kGdnHV);
    if (d_decay_end == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

    hipLaunchKernelGGL(gdn_wy_plan_chunks_kernel, dim3(1u), dim3(64u), 0, stream,
                       seq_offsets, num_seqs, max_chunks,
                       d_seq_chunk_off, d_chunk_lo, d_chunk_len, d_total_chunks);
    VegaStatus st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    hipLaunchKernelGGL(gdn_wy_prep_kernel,
                       dim3(max_chunks, static_cast<unsigned>(kGdnHV)),
                       dim3(256u), 0, stream,
                       d_chunk_lo, d_chunk_len, d_total_chunks,
                       h_all, gate_all, beta_all,
                       d_W, d_U, d_M, d_g_exp, d_g_end, d_decay_end);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    hipLaunchKernelGGL(gdn_wy_scan_kernel,
                       dim3(static_cast<unsigned>(kGdnHV), num_seqs, 4u),
                       dim3(32u, 8u), 0, stream,
                       gdn_slot_states, stage_gdn_bytes, gdn_local_idx,
                       d_seq_chunk_off, d_chunk_lo, d_chunk_len, slot_ids,
                       h_all, d_W, d_U, d_M, d_g_exp, d_g_end, d_decay_end, oc_all);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */
