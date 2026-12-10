/*
 * VegaRT Pure gfx906 Wave64 Elementwise, Norm, Stream Broadcast, Embedding Gather,
 * and Partial-Block CoW KV+Indexer Copy Kernels.
 *
 * Compiled with `-ffp-contract=off` (no fast-math) per AGENTS.md parity gate.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"
#include "iq_tables.cuh"

namespace vegart::kernels {
namespace {

constexpr int kThreads = 256;

inline unsigned grid_for(int64_t n) noexcept {
    return static_cast<unsigned>((n + kThreads - 1) / kThreads);
}

__device__ __forceinline__ float softplus_dev(float x) noexcept {
    return x > 20.0f ? x : log1pf(expf(x));
}

/* Native wave64 RMS norm: 1 wave64 per row, 4 waves/block (256 threads). */
__global__ void __launch_bounds__(256)
rms_norm_weighted_wave64_kernel(float* __restrict__ x, const float* __restrict__ w,
                                int64_t rows, int64_t cols, float eps) {
    const int lane = static_cast<int>(threadIdx.x & 63u);
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + static_cast<int64_t>(threadIdx.x >> 6);
    if (row >= rows) return;
    float* r = x + row * cols;
    float acc = 0.0f;
    for (int64_t c = lane; c < cols; c += 64) {
        acc = vega_fadd_rn(acc, vega_fmul_rn(r[c], r[c]));
    }
    acc = wave64_sum(acc);
    float inv = 0.0f;
    if (lane == 0) inv = rsqrtf(acc / static_cast<float>(cols) + eps);
    inv = __shfl(inv, 0, 64);
    for (int64_t c = lane; c < cols; c += 64) {
        r[c] = (w ? r[c] * w[c] : r[c]) * inv;
    }
}

__global__ void __launch_bounds__(256)
silu_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double v = static_cast<double>(x[i]);
    x[i] = static_cast<float>(v / (1.0 + exp(-v)));
}

__global__ void __launch_bounds__(256)
gdn_gate_kernel(const float* __restrict__ alpha, const float* __restrict__ dt,
                const float* __restrict__ ssm_a, float* __restrict__ gate, int64_t total, int64_t h_v) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t h = i % h_v;
    gate[i] = softplus_dev(alpha[i] + dt[h]) * ssm_a[h];
}

__global__ void __launch_bounds__(256)
scale_kernel(float* __restrict__ x, int64_t n, float s) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void __launch_bounds__(256)
add_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void __launch_bounds__(256)
to_f16_f4_kernel(const float4* __restrict__ x, uint2* __restrict__ y, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = x[i];
        const f16x2_t h0 = vega_pack_f16x2_sat(v.x, v.y);
        const f16x2_t h1 = vega_pack_f16x2_sat(v.z, v.w);
        y[i] = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    }
}

__global__ void __launch_bounds__(256)
to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        y[i] = f16_from_f32(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
    }
}

__global__ void __launch_bounds__(256)
f16_to_f32_f4_kernel(const uint2* __restrict__ x, float4* __restrict__ y, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const uint2 u = x[i];
        const float2 a = __half22float2(__builtin_bit_cast(__half2, u.x));
        const float2 b = __half22float2(__builtin_bit_cast(__half2, u.y));
        y[i] = make_float4(a.x, a.y, b.x, b.y);
    }
}

__global__ void __launch_bounds__(256)
f16_to_f32_kernel(const uint16_t* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = f32_from_f16(x[i]);
    }
}

__global__ void __launch_bounds__(256)
swiglu_to_f16_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                     uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const double gd = static_cast<double>(gate[i]);
        const float v = static_cast<float>(gd / (1.0 + exp(-gd))) * up[i];
        y[i] = f16_from_f32(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
    }
}

__global__ void __launch_bounds__(256)
swiglu_f16_to_f16_kernel(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                         uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const double gd = static_cast<double>(f32_from_f16(gate[i]));
        const float v = static_cast<float>(gd / (1.0 + exp(-gd))) * f32_from_f16(up[i]);
        y[i] = f16_from_f32(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
    }
}

__global__ void __launch_bounds__(256)
to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16_from_f32(x[i]);
}

__global__ void __launch_bounds__(256)
broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ r_out,
                         int64_t n_tokens, int n_embd, int hc) {
    const int64_t total = n_tokens * hc * n_embd;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t tok = i / (static_cast<int64_t>(hc) * n_embd);
    const int d = static_cast<int>(i % n_embd);
    r_out[i] = x[tok * n_embd + d];
}

__global__ void __launch_bounds__(256)
hc_mean_streams_kernel(const float* __restrict__ r_in, float* __restrict__ out,
                       int64_t n_tokens, int n_embd, int hc) {
    const int64_t total = n_tokens * n_embd;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t tok = i / n_embd;
    const int d = static_cast<int>(i % n_embd);
    const float* base = r_in + tok * (static_cast<int64_t>(hc) * n_embd) + d;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += base[static_cast<size_t>(c) * n_embd];
    out[i] = s / static_cast<float>(hc);
}

__global__ void __launch_bounds__(256)
add_streams_broadcast_kernel(float* __restrict__ r_io, const float* __restrict__ residual,
                             int64_t n_tokens, int n_embd, int hc) {
    const int64_t total = n_tokens * hc * n_embd;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t tok = i / (static_cast<int64_t>(hc) * n_embd);
    const int d = static_cast<int>(i % n_embd);
    r_io[i] += residual[tok * n_embd + d];
}

/* Vectorized division-free 2D float4 HC weighted stream inject (4x fewer residual loads, 0 ULP exact!). */
__global__ void __launch_bounds__(256)
add_streams_weighted_f4_kernel(float* __restrict__ r_io, const float* __restrict__ residual,
                               const float* __restrict__ inject, int n_embd4, int hc) {
    __shared__ float s_w[16];
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < hc) {
        s_w[tid] = 2.0f / (1.0f + expf(-inject[static_cast<size_t>(tok) * hc + tid] / static_cast<float>(hc)));
    }
    __syncthreads();

    const int d4 = static_cast<int>(blockIdx.x) * 256 + tid;
    if (d4 >= n_embd4) return;

    const float4 res = reinterpret_cast<const float4*>(residual)[static_cast<size_t>(tok) * n_embd4 + d4];
    float4* r_base = reinterpret_cast<float4*>(r_io) + (static_cast<size_t>(tok) * hc) * n_embd4 + d4;
    for (int c = 0; c < hc; ++c) {
        const float w = s_w[c];
        float4 r = r_base[static_cast<size_t>(c) * n_embd4];
        r.x = fmaf(w, res.x, r.x);
        r.y = fmaf(w, res.y, r.y);
        r.z = fmaf(w, res.z, r.z);
        r.w = fmaf(w, res.w, r.w);
        r_base[static_cast<size_t>(c) * n_embd4] = r;
    }
}

__global__ void __launch_bounds__(256)
add_streams_weighted_kernel(float* __restrict__ r_io, const float* __restrict__ residual,
                            const float* __restrict__ inject, int64_t n_tokens, int n_embd, int hc) {
    const int64_t total = n_tokens * hc * n_embd;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t tok = i / (static_cast<int64_t>(hc) * n_embd);
    const int rem = static_cast<int>(i % (static_cast<int64_t>(hc) * n_embd));
    const int c = rem / n_embd;
    const int d = rem % n_embd;
    const float w = 2.0f / (1.0f + expf(-inject[tok * hc + c] / static_cast<float>(hc)));
    r_io[i] = fmaf(w, residual[tok * n_embd + d], r_io[i]);
}

__global__ void __launch_bounds__(256)
gather_rows_f32_kernel(const float* __restrict__ src, const uint32_t* __restrict__ row_indices,
                       int n_rows, int cols, float* __restrict__ dst) {
    const int64_t total = static_cast<int64_t>(n_rows) * cols;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int r = static_cast<int>(i / cols);
    const int c = static_cast<int>(i % cols);
    const uint32_t src_row = row_indices[r];
    dst[i] = src[static_cast<size_t>(src_row) * cols + c];
}

/* Token embedding gather supporting IQ4_XS (primary Qwen3.8-Flash-Next embd), Q6_K, Q8_0, F16, BF16, F32. */
__global__ void __launch_bounds__(256)
embed_rows_kernel(uint32_t quant_type, const uint8_t* __restrict__ table, size_t row_bytes,
                  const uint32_t* __restrict__ token_ids, int n_tokens, int n_embd,
                  float* __restrict__ out) {
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= n_tokens) return;
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= n_embd) return;
    const uint8_t* row = table + static_cast<size_t>(token_ids[tok]) * row_bytes;
    float val = 0.0f;
    if (quant_type == VEGA_QUANT_IQ4_XS) {
        const int sb = d / 256;
        const int rem = d % 256;
        const int ib = rem / 32;
        const int j = rem % 32;
        const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(row) + sb;
        const float d_all = __half2float(b->d);
        const int ls = ((b->scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
                     | (((b->scales_h >> (2 * ib)) & 0x03) << 4);
        const uint8_t qbyte = b->qs[16 * ib + (j & 15)];
        const int idx = (j < 16) ? (qbyte & 0x0F) : (qbyte >> 4);
        val = d_all * static_cast<float>(ls - 32) * static_cast<float>(kvalues_iq4nl[idx]);
    } else if (quant_type == VEGA_QUANT_Q8_0) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(row) + (d / 32);
        val = __half2float(b->d) * static_cast<float>(b->qs[d & 31]);
    } else if (quant_type == VEGA_QUANT_F16) {
        val = f32_from_f16(reinterpret_cast<const uint16_t*>(row)[d]);
    } else if (quant_type == VEGA_QUANT_BF16) {
        val = f32_from_bf16(reinterpret_cast<const uint16_t*>(row)[d]);
    } else if (quant_type == VEGA_QUANT_F32) {
        val = reinterpret_cast<const float*>(row)[d];
    } else if (quant_type == VEGA_QUANT_Q6_K) {
        const block_q6_K* b = reinterpret_cast<const block_q6_K*>(row) + (d / 256);
        const int rem = d % 256;
        const int n = rem / 128;
        const int l = rem % 32;
        const int qu = (rem % 128) / 32;
        const uint8_t* ql = b->ql + 64 * n;
        const uint8_t* qh = b->qh + 32 * n;
        const int8_t* sc = b->scales + 8 * n;
        const int q = ((qu >= 2) ? (ql[l + ((qu & 1) ? 32 : 0)] >> 4) : (ql[l + ((qu & 1) ? 32 : 0)] & 0x0F))
                    | (((qh[l] >> (2 * qu)) & 3) << 4);
        val = __half2float(b->d) * static_cast<float>(sc[l / 16 + 2 * qu]) * static_cast<float>(q - 32);
    }
    out[static_cast<size_t>(tok) * n_embd + d] = val;
}

/*
 * Exact GPU partial-block CoW prefix copy matching `K8V4BlockLayout::copy_prefix_tokens` bit-for-bit:
 *   - Copies K[0..valid_tokens), V[0..valid_tokens), and idx_pooled[0..ceil(valid_tokens/4))
 *   - Zeroes every trailing byte in dst_block across all QSA layers so rejected/unwritten slots are clean.
 */
__global__ void __launch_bounds__(256)
cow_copy_partial_block_kernel(uint8_t* __restrict__ pool_base, K8V4BlockLayoutDev layout,
                              uint32_t src_block_id, uint32_t dst_block_id, uint32_t valid_tokens) {
    const uint32_t layer = blockIdx.y;
    if (layer >= layout.qsa_layers) return;

    const size_t per_layer = layout.per_layer_bytes();
    const size_t src_base = static_cast<size_t>(src_block_id) * layout.total_block_bytes()
                          + static_cast<size_t>(layer) * per_layer;
    const size_t dst_base = static_cast<size_t>(dst_block_id) * layout.total_block_bytes()
                          + static_cast<size_t>(layer) * per_layer;

    const size_t k_bytes_total = layout.layer_k_bytes();
    const size_t v_bytes_total = layout.layer_v_bytes();
    const size_t k_valid = static_cast<size_t>(valid_tokens) * layout.k_row_bytes;
    const size_t v_valid = static_cast<size_t>(valid_tokens) * layout.v_row_bytes;
    const uint32_t valid_pages = (valid_tokens + kTokensPerPage - 1u) / kTokensPerPage;
    const size_t idx_valid = static_cast<size_t>(valid_pages) * layout.idx_page_bytes;

    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t off = tid; off < per_layer; off += stride) {
        bool copy = false;
        if (off < k_bytes_total) {
            copy = (off < k_valid);
        } else if (off < k_bytes_total + v_bytes_total) {
            copy = ((off - k_bytes_total) < v_valid);
        } else {
            copy = ((off - k_bytes_total - v_bytes_total) < idx_valid);
        }
        pool_base[dst_base + off] = copy ? pool_base[src_base + off] : static_cast<uint8_t>(0);
    }
}

} /* namespace */

VegaStatus launch_rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, hipStream_t stream) noexcept {
    if (rows <= 0 || cols <= 0) return VEGA_OK;
    if (x == nullptr) return VEGA_ERR_INVALID_ARG;
    const unsigned grid = static_cast<unsigned>((rows + 3) / 4);
    rms_norm_weighted_wave64_kernel<<<grid, 256, 0, stream>>>(x, w, rows, cols, eps);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_silu_inplace(float* x, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (x == nullptr) return VEGA_ERR_INVALID_ARG;
    silu_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate,
                           int64_t n_tokens, int64_t h_v, hipStream_t stream) noexcept {
    if (n_tokens <= 0 || h_v <= 0) return VEGA_OK;
    if (!alpha || !dt || !ssm_a || !gate) return VEGA_ERR_INVALID_ARG;
    const int64_t total = n_tokens * h_v;
    gdn_gate_kernel<<<grid_for(total), kThreads, 0, stream>>>(alpha, dt, ssm_a, gate, total, h_v);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_scale_inplace(float* x, int64_t n, float s, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!x) return VEGA_ERR_INVALID_ARG;
    scale_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, n, s);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_add_inplace(float* dst, const float* src, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!dst || !src) return VEGA_ERR_INVALID_ARG;
    add_kernel<<<grid_for(n), kThreads, 0, stream>>>(dst, src, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_f32_to_f16(const float* x, uint16_t* y, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!x || !y) return VEGA_ERR_INVALID_ARG;
    if ((n & 3) == 0 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y) & 7u) == 0u)) {
        const int64_t n4 = n >> 2;
        to_f16_f4_kernel<<<grid_for(n4), kThreads, 0, stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(y), n4);
        return status_from_hip(hipGetLastError());
    }
    to_f16_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_f16_to_f32(const uint16_t* x, float* y, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!x || !y) return VEGA_ERR_INVALID_ARG;
    if ((n & 3) == 0 && ((reinterpret_cast<uintptr_t>(x) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u)) {
        const int64_t n4 = n >> 2;
        f16_to_f32_f4_kernel<<<grid_for(n4), kThreads, 0, stream>>>(
            reinterpret_cast<const uint2*>(x), reinterpret_cast<float4*>(y), n4);
        return status_from_hip(hipGetLastError());
    }
    f16_to_f32_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_f32_to_bf16(const float* x, uint16_t* y, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!x || !y) return VEGA_ERR_INVALID_ARG;
    to_bf16_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_swiglu_to_f16(const float* gate, const float* up, uint16_t* y, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!gate || !up || !y) return VEGA_ERR_INVALID_ARG;
    swiglu_to_f16_kernel<<<grid_for(n), kThreads, 0, stream>>>(gate, up, y, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_swiglu_f16_to_f16(const uint16_t* gate, const uint16_t* up, uint16_t* y, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!gate || !up || !y) return VEGA_ERR_INVALID_ARG;
    swiglu_f16_to_f16_kernel<<<grid_for(n), kThreads, 0, stream>>>(gate, up, y, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_broadcast_streams(const float* x, float* r_out, int64_t n_tokens, int n_embd, int hc, hipStream_t stream) noexcept {
    if (n_tokens <= 0 || n_embd <= 0 || hc <= 0) return VEGA_OK;
    if (!x || !r_out) return VEGA_ERR_INVALID_ARG;
    const int64_t total = n_tokens * hc * n_embd;
    broadcast_streams_kernel<<<grid_for(total), kThreads, 0, stream>>>(x, r_out, n_tokens, n_embd, hc);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_hc_mean_streams(const float* r_in, float* out, int64_t n_tokens, int n_embd, int hc, hipStream_t stream) noexcept {
    if (n_tokens <= 0 || n_embd <= 0 || hc <= 0) return VEGA_OK;
    if (!r_in || !out) return VEGA_ERR_INVALID_ARG;
    const int64_t total = n_tokens * n_embd;
    hc_mean_streams_kernel<<<grid_for(total), kThreads, 0, stream>>>(r_in, out, n_tokens, n_embd, hc);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_add_streams_broadcast(float* r_io, const float* residual, int64_t n_tokens, int n_embd, int hc, hipStream_t stream) noexcept {
    if (n_tokens <= 0 || n_embd <= 0 || hc <= 0) return VEGA_OK;
    if (!r_io || !residual) return VEGA_ERR_INVALID_ARG;
    const int64_t total = n_tokens * hc * n_embd;
    add_streams_broadcast_kernel<<<grid_for(total), kThreads, 0, stream>>>(r_io, residual, n_tokens, n_embd, hc);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_add_streams_weighted(float* r_io, const float* residual, const float* inject,
                                       int64_t n_tokens, int n_embd, int hc, hipStream_t stream) noexcept {
    if (n_tokens <= 0 || n_embd <= 0 || hc <= 0) return VEGA_OK;
    if (!r_io || !residual || !inject) return VEGA_ERR_INVALID_ARG;
    const bool f4_ok = ((n_embd & 3) == 0) && (hc <= 16)
                    && ((reinterpret_cast<uintptr_t>(r_io) & 15u) == 0u)
                    && ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u);
    if (f4_ok) {
        const int n_embd4 = n_embd >> 2;
        const dim3 grid(static_cast<unsigned>((n_embd4 + 255) / 256), static_cast<unsigned>(n_tokens));
        add_streams_weighted_f4_kernel<<<grid, 256, 0, stream>>>(r_io, residual, inject, n_embd4, hc);
        return status_from_hip(hipGetLastError());
    }
    const int64_t total = n_tokens * hc * n_embd;
    add_streams_weighted_kernel<<<grid_for(total), kThreads, 0, stream>>>(r_io, residual, inject, n_tokens, n_embd, hc);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_embed_rows(uint32_t quant_type, const void* table, size_t row_bytes, const uint32_t* token_ids,
                             int n_tokens, int n_embd, float* out, hipStream_t stream) noexcept {
    if (n_tokens <= 0 || n_embd <= 0) return VEGA_OK;
    if (!table || !token_ids || !out || row_bytes == 0) return VEGA_ERR_INVALID_ARG;
    const dim3 grid(static_cast<unsigned>((n_embd + kThreads - 1) / kThreads), static_cast<unsigned>(n_tokens));
    embed_rows_kernel<<<grid, kThreads, 0, stream>>>(
        quant_type, static_cast<const uint8_t*>(table), row_bytes, token_ids, n_tokens, n_embd, out);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gather_rows_f32(const float* src, const uint32_t* row_indices, int n_rows, int cols,
                                  float* dst, hipStream_t stream) noexcept {
    if (n_rows <= 0 || cols <= 0) return VEGA_OK;
    if (!src || !row_indices || !dst) return VEGA_ERR_INVALID_ARG;
    const int64_t total = static_cast<int64_t>(n_rows) * cols;
    gather_rows_f32_kernel<<<grid_for(total), kThreads, 0, stream>>>(src, row_indices, n_rows, cols, dst);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_cow_copy_partial_block(void* kv_pool_base, K8V4BlockLayoutDev layout,
                                         uint32_t src_block_id, uint32_t dst_block_id,
                                         uint32_t valid_tokens, hipStream_t stream) noexcept {
    if (kv_pool_base == nullptr || layout.qsa_layers == 0 || valid_tokens > kTokensPerBlock) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (src_block_id == dst_block_id) return VEGA_ERR_INVALID_ARG;
    const dim3 grid(32u, layout.qsa_layers);
    cow_copy_partial_block_kernel<<<grid, 256, 0, stream>>>(
        static_cast<uint8_t*>(kv_pool_base), layout, src_block_id, dst_block_id, valid_tokens);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */

extern "C" VegaStatus vegart_cow_copy_partial_block(int32_t device_ordinal, void* kv_pool_base,
                                                    uint32_t src_block_id, uint32_t dst_block_id,
                                                    uint32_t valid_tokens, VegaStreamHandle stream) {
    if (device_ordinal < 0 || kv_pool_base == nullptr || valid_tokens > vegart::kTokensPerBlock) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipError_t err = hipSetDevice(static_cast<int>(device_ordinal));
    if (err != hipSuccess) return vegart::status_from_hip(err);

    /* Default Qwen3.8-Flash-Next 6 QSA layers/stage k8v4 + paged idx_pooled block layout. */
    const vegart::K8V4BlockLayoutDev layout{
        6u,
        static_cast<uint32_t>(vegart::kK8RowBytes),
        static_cast<uint32_t>(vegart::kV4RowBytes),
        static_cast<uint32_t>(vegart::kIdxPageBytes)
    };
    return vegart::kernels::launch_cow_copy_partial_block(
        kv_pool_base, layout, src_block_id, dst_block_id, valid_tokens, static_cast<hipStream_t>(stream));
}
