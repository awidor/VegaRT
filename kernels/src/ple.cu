/*
 * VegaRT Pure gfx906 Per-Layer Embedding (PLE) IQ4_NL Dequant & Causal Dilated Conv Postops.
 *
 * Zero dynamic allocations inside stream/graph capture; uses caller-provided workspace.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"
#include "iq_tables.cuh"

namespace vegart::kernels {
namespace {

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ double block_sum_f64_256(double v, double* scratch) noexcept {
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x & 63u);
    const int wave = static_cast<int>(threadIdx.x >> 6);
    v = wave64_sum_f64(v);
    if (lane == 0) scratch[wave] = v;
    __syncthreads();
    if (wave == 0) {
        double w = (lane < 4) ? scratch[lane] : 0.0;
        w = wave64_sum_f64(w);
        if (lane == 0) scratch[0] = w;
    }
    __syncthreads();
    return scratch[0];
}

/* Compact IQ4_NL PLE dequantizer: 18 B per 32 elements (2 B fp16 d + 16 B split low/high nibbles). */
__global__ void __launch_bounds__(256)
ple_iq4nl_dequant_kernel(const uint8_t* __restrict__ raw, int64_t total, int ple_dim,
                         int row_bytes, float* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / ple_dim;
    const int e = static_cast<int>(i - r * ple_dim);
    const int b = e >> 5;
    const int j = e & 31;
    const uint8_t* blk = raw + r * row_bytes + b * 18;
    const float d = f32_from_f16(static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8)));
    const uint8_t q = blk[2 + (j & 15)];
    out[i] = d * static_cast<float>(kvalues_iq4nl[j < 16 ? (q & 15) : (q >> 4)]);
}

__global__ void __launch_bounds__(256)
ple_gnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                 float* __restrict__ y, int n_embd, float eps) {
    __shared__ double scratch[4];
    const int c = static_cast<int>(blockIdx.x);
    const float* xc = x + static_cast<size_t>(c) * n_embd;
    const float* wc = w + static_cast<size_t>(c) * n_embd;
    float* yc = y + static_cast<size_t>(c) * n_embd;
    double acc = 0.0;
    for (int d = static_cast<int>(threadIdx.x); d < n_embd; d += 256) {
        const float sq = xc[d] * xc[d];
        acc += static_cast<double>(sq);
    }
    const float mean = static_cast<float>(block_sum_f64_256(acc, scratch) / static_cast<double>(n_embd));
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int d = static_cast<int>(threadIdx.x); d < n_embd; d += 256) {
        yc[d] = xc[d] * scale * wc[d];
    }
}

__global__ void __launch_bounds__(256)
ple_gate_kernel(const float* __restrict__ key, const float* __restrict__ query,
                float* __restrict__ gate, int n_embd, float inv_sqrt_n) {
    __shared__ double scratch[4];
    const int c = static_cast<int>(blockIdx.x);
    const float* kc = key + static_cast<size_t>(c) * n_embd;
    const float* qc = query + static_cast<size_t>(c) * n_embd;
    double acc = 0.0;
    for (int d = static_cast<int>(threadIdx.x); d < n_embd; d += 256) {
        acc += static_cast<double>(kc[d] * qc[d]);
    }
    const float s = static_cast<float>(block_sum_f64_256(acc, scratch)) * inv_sqrt_n;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    if (threadIdx.x == 0) gate[c] = 1.0f / (1.0f + expf(-(sgn * mag)));
}

__global__ void __launch_bounds__(256)
ple_bcast_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                 float* __restrict__ gated, int n_embd, int hc) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_embd * hc) return;
    gated[i] = value[i % n_embd] * gate[i / n_embd];
}

__global__ void __launch_bounds__(256)
ple_conv_and_add3_kernel(float* __restrict__ hist, const float* __restrict__ norm,
                         const uint16_t* __restrict__ kW, const float* __restrict__ hidden,
                         const float* __restrict__ gated, float* __restrict__ out_result,
                         int hc_dim) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= hc_dim) return;
    float* col = hist + static_cast<size_t>(c) * kPleHist;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kPleConvKernel; ++k) {
        const int row = kPleHist - (kPleConvKernel - 1 - k) * kPleDil;
        const float v = (row == kPleHist) ? norm[c] : col[row];
        acc += f32_from_f16(kW[k + kPleConvKernel * c]) * v;
    }
    const float conv_v = silu_f32(acc);
    out_result[c] = hidden[c] + gated[c] + conv_v;
    /* Slide row-fastest causal history in place. */
#pragma unroll
    for (int r = 0; r + 1 < kPleHist; ++r) col[r] = col[r + 1];
    col[kPleHist - 1] = norm[c];
}

/* Fused per-stream key/query RMSNorm + PLE gate (`3 launches -> 1`, 0 HBM intermediates, 0 ULP exact!). */
__global__ void __launch_bounds__(256)
ple_gnorm2_gate_batch_kernel(const float* __restrict__ key_proj,
                             const float* __restrict__ r_io,
                             const float* __restrict__ norm_key,
                             const float* __restrict__ norm_query,
                             float* __restrict__ gate,
                             int n_embd, int hc, float eps, float inv_sqrt_n) {
    __shared__ double scratch[4];
    const int c = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const size_t base = (static_cast<size_t>(tok) * hc + c) * n_embd;
    const float* kc = key_proj + base;
    const float* qc = r_io + base;
    const float* wk = norm_key + static_cast<size_t>(c) * n_embd;
    const float* wq = norm_query + static_cast<size_t>(c) * n_embd;
    const int tid = static_cast<int>(threadIdx.x);

    double acc_k = 0.0;
    double acc_q = 0.0;
    for (int d = tid; d < n_embd; d += 256) {
        const float kv = kc[d];
        const float qv = qc[d];
        acc_k += static_cast<double>(kv * kv);
        acc_q += static_cast<double>(qv * qv);
    }
    const float mean_k = static_cast<float>(block_sum_f64_256(acc_k, scratch) / static_cast<double>(n_embd));
    const float scale_k = 1.0f / sqrtf(mean_k + eps);
    const float mean_q = static_cast<float>(block_sum_f64_256(acc_q, scratch) / static_cast<double>(n_embd));
    const float scale_q = 1.0f / sqrtf(mean_q + eps);

    double acc_dot = 0.0;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = kc[d] * scale_k * wk[d];
        const float qn = qc[d] * scale_q * wq[d];
        acc_dot += static_cast<double>(kn * qn);
    }
    const float s = static_cast<float>(block_sum_f64_256(acc_dot, scratch)) * inv_sqrt_n;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    if (tid == 0) gate[static_cast<size_t>(tok) * hc + c] = 1.0f / (1.0f + expf(-(sgn * mag)));
}

/* Fused value * gate broadcast + conv RMSNorm (`2 launches -> 1`, zero `d_gated` HBM re-read, 0 ULP exact!). */
__global__ void __launch_bounds__(256)
ple_bcast_gnorm_batch_kernel(const float* __restrict__ val_proj,
                             const float* __restrict__ gate,
                             const float* __restrict__ norm_conv,
                             float* __restrict__ gated_out,
                             float* __restrict__ norm_out,
                             int n_embd, int hc, float eps) {
    __shared__ double scratch[4];
    const int c = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const size_t base = (static_cast<size_t>(tok) * hc + c) * n_embd;
    const float* vc = val_proj + static_cast<size_t>(tok) * n_embd;
    const float* wc = norm_conv + static_cast<size_t>(c) * n_embd;
    float* go = gated_out + base;
    float* no = norm_out + base;
    const float g = gate[static_cast<size_t>(tok) * hc + c];
    const int tid = static_cast<int>(threadIdx.x);

    double acc = 0.0;
    for (int d = tid; d < n_embd; d += 256) {
        const float gv = vc[d] * g;
        go[d] = gv;
        acc += static_cast<double>(gv * gv);
    }
    const float mean = static_cast<float>(block_sum_f64_256(acc, scratch) / static_cast<double>(n_embd));
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int d = tid; d < n_embd; d += 256) {
        no[d] = (vc[d] * g) * scale * wc[d];
    }
}

/*
 * Multi-sequence device-resident chronological PLE causal dilated conv + in-place `r_io` update.
 * Grid = dim3((kHcDim + 255) / 256, num_seqs), Block = 256.
 * Keeps all 9 causal history taps in registers (9 VGPRs -> 0 B spill!).
 */
__global__ void __launch_bounds__(256)
ple_conv_add3_multiseq_kernel(float* __restrict__ all_slot_hist,
                              const uint32_t* __restrict__ seq_offsets,
                              const uint16_t* __restrict__ slot_ids,
                              const float* __restrict__ norm_all,
                              const uint16_t* __restrict__ kW,
                              float* __restrict__ r_io,
                              const float* __restrict__ gated_all,
                              int hc_dim) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= hc_dim) return;
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    const uint32_t slot_id = static_cast<uint32_t>(slot_ids[s]);
    const uint32_t lo = seq_offsets[s];
    const uint32_t hi = seq_offsets[s + 1];

    float* col = all_slot_hist
               + static_cast<size_t>(slot_id) * static_cast<size_t>(hc_dim) * kPleHist
               + static_cast<size_t>(c) * kPleHist;
    float h0 = col[0], h1 = col[1], h2 = col[2];
    float h3 = col[3], h4 = col[4], h5 = col[5];
    float h6 = col[6], h7 = col[7], h8 = col[8];

    const float w0 = f32_from_f16(kW[0 + kPleConvKernel * c]);
    const float w1 = f32_from_f16(kW[1 + kPleConvKernel * c]);
    const float w2 = f32_from_f16(kW[2 + kPleConvKernel * c]);
    const float w3 = f32_from_f16(kW[3 + kPleConvKernel * c]);

    for (uint32_t tok = lo; tok < hi; ++tok) {
        const size_t idx = static_cast<size_t>(tok) * hc_dim + c;
        const float cur = norm_all[idx];
        const float acc = w0 * h0 + w1 * h3 + w2 * h6 + w3 * cur;
        r_io[idx] = r_io[idx] + gated_all[idx] + silu_f32(acc);
        h0 = h1; h1 = h2; h2 = h3;
        h3 = h4; h4 = h5; h5 = h6;
        h6 = h7; h7 = h8; h8 = cur;
    }

    col[0] = h0; col[1] = h1; col[2] = h2;
    col[3] = h3; col[4] = h4; col[5] = h5;
    col[6] = h6; col[7] = h7; col[8] = h8;
}

} /* namespace */

VegaStatus launch_ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, int ple_dim,
                                    float* out, hipStream_t stream) noexcept {
    if (rows <= 0 || ple_dim <= 0) return VEGA_OK;
    if (!raw || !out || (ple_dim % 32) != 0) return VEGA_ERR_INVALID_ARG;
    const int row_bytes = (ple_dim / 32) * 18;
    const int64_t total = rows * ple_dim;
    ple_iq4nl_dequant_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        raw, total, ple_dim, row_bytes, out);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_ple_postops(const float* key_proj, const float* hidden, const float* val_proj,
                              float* hist, const float* norm_key, const float* norm_query,
                              const float* norm_conv, const uint16_t* conv1d_f16,
                              float* out_result, float* scratch, float eps, hipStream_t stream) noexcept {
    if (!key_proj || !hidden || !val_proj || !hist || !norm_key || !norm_query ||
        !norm_conv || !conv1d_f16 || !out_result || !scratch) {
        return VEGA_ERR_INVALID_ARG;
    }
    float* d_key = scratch;
    float* d_query = d_key + kHcDim;
    float* d_gated = d_query + kHcDim;
    float* d_norm = d_gated + kHcDim;
    float* d_gate = d_norm + kHcDim;

    ple_gnorm_kernel<<<kHc, 256, 0, stream>>>(key_proj, norm_key, d_key, kNEmbd, eps);
    ple_gnorm_kernel<<<kHc, 256, 0, stream>>>(hidden, norm_query, d_query, kNEmbd, eps);
    ple_gate_kernel<<<kHc, 256, 0, stream>>>(d_key, d_query, d_gate, kNEmbd, 1.0f / sqrtf(static_cast<float>(kNEmbd)));
    ple_bcast_kernel<<<static_cast<unsigned>((kHcDim + 255) / 256), 256, 0, stream>>>(val_proj, d_gate, d_gated, kNEmbd, kHc);
    ple_gnorm_kernel<<<kHc, 256, 0, stream>>>(d_gated, norm_conv, d_norm, kNEmbd, eps);
    ple_conv_and_add3_kernel<<<static_cast<unsigned>((kHcDim + 255) / 256), 256, 0, stream>>>(
        hist, d_norm, conv1d_f16, hidden, d_gated, out_result, kHcDim);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_ple_postops_multiseq(uint32_t num_seqs, int n_tokens,
                                       const uint32_t* seq_offsets, const uint16_t* slot_ids,
                                       float* all_slot_hist, const float* key_proj, const float* val_proj,
                                       float* r_io, const float* norm_key, const float* norm_query,
                                       const float* norm_conv, const uint16_t* conv1d_f16,
                                       float* d_buf_a, float* d_buf_b, float* d_gate,
                                       float eps, hipStream_t stream) noexcept {
    if (num_seqs == 0u || n_tokens <= 0) return VEGA_OK;
    if (!seq_offsets || !slot_ids || !all_slot_hist || !key_proj || !val_proj || !r_io ||
        !norm_key || !norm_query || !norm_conv || !conv1d_f16 || !d_buf_a || !d_buf_b || !d_gate) {
        return VEGA_ERR_INVALID_ARG;
    }

    const dim3 hc_grid(static_cast<unsigned>(kHc), static_cast<unsigned>(n_tokens));

    /* Fused key/query RMSNorm + PLE gate (`3 -> 1` launch, 0 intermediate HBM traffic, 0 ULP exact!). */
    ple_gnorm2_gate_batch_kernel<<<hc_grid, 256, 0, stream>>>(
        key_proj, r_io, norm_key, norm_query, d_gate,
        kNEmbd, kHc, eps, 1.0f / sqrtf(static_cast<float>(kNEmbd)));

    /* Fused value*gate broadcast + conv RMSNorm (`2 -> 1` launch, 0 `d_buf_a` re-read, 0 ULP exact!). */
    ple_bcast_gnorm_batch_kernel<<<hc_grid, 256, 0, stream>>>(
        val_proj, d_gate, norm_conv, d_buf_a, d_buf_b, kNEmbd, kHc, eps);

    const dim3 conv_grid(static_cast<unsigned>((kHcDim + 255) / 256), num_seqs);
    ple_conv_add3_multiseq_kernel<<<conv_grid, 256, 0, stream>>>(
        all_slot_hist, seq_offsets, slot_ids, d_buf_b, conv1d_f16, r_io, d_buf_a, kHcDim);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_ple_conv_replay(const uint32_t* seq_offsets, const uint16_t* slot_ids,
                                  float* all_slot_hist, const float* norm_all,
                                  const uint16_t* conv1d_f16, float* scratch_dummy,
                                  hipStream_t stream) noexcept {
    if (!seq_offsets || !slot_ids || !all_slot_hist || !norm_all || !conv1d_f16 || !scratch_dummy) {
        return VEGA_ERR_INVALID_ARG;
    }
    const dim3 conv_grid(static_cast<unsigned>((kHcDim + 255) / 256), 1u);
    ple_conv_add3_multiseq_kernel<<<conv_grid, 256, 0, stream>>>(
        all_slot_hist, seq_offsets, slot_ids, norm_all, conv1d_f16, scratch_dummy, scratch_dummy, kHcDim);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */
