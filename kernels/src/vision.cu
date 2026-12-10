/*
 * VegaRT Pure gfx906 Elastic Vision Tower (Qwen3-VL / `qwen3vl_merger`, 27-layer ViT + 2x2 Merger).
 *
 * Precision & Parity Design (AGENTS.md mandatory gate):
 *   - Weights stored as FP16 on GPU 0 (~865 MiB total, allocated/freed elastically on demand).
 *   - Activations clamped to [-65504, +65504] before FP16-in / FP32-accumulate rocBLAS GEMMs
 *     (10-bit FP16 mantissa matches FP32 reference to cosine > 0.9999 on all 27 blocks, avoiding
 *     BF16 7-bit mantissa drift on MI50/gfx906).
 *   - LayerNorm (FP64 mean/variance accumulation), align-corners bilinear 2D pos_emb, 2D NeoX RoPE,
 *     full bidirectional multi-head Flash-style attention, GeluTanh, biases, and residuals all run
 *     in exact FP32 with native wave64 reductions and 0 B gfx906 scratch spill.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace vegart::kernels {
namespace {

constexpr size_t vit_align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

struct VitArena {
    uint8_t* ptr;
    size_t used;
    size_t cap;

    template <typename T>
    T* alloc(size_t count) noexcept {
        const size_t bytes = vit_align256(count * sizeof(T));
        if (used + bytes > cap) return nullptr;
        T* out = reinterpret_cast<T*>(ptr + used);
        used += bytes;
        return out;
    }
};

__device__ __forceinline__ uint16_t vit_f32_to_f16_clamped(float v) noexcept {
    const float c = fminf(65504.0f, fmaxf(-65504.0f, v));
    return f16_from_f32(c);
}

__device__ __forceinline__ float vit_gelu_tanh(float x) noexcept {
    const float k = 0.79788456080286535587989211986876f;
    const float inner = k * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

/*
 * Build im2col matrix [N, 3 * P * P] in 2x2 spatial-merge token order and convert to FP16.
 * For patch t in 0..N-1 (N = pw * ph, nbx = pw / 2):
 *   b = t / 4, r = t % 4
 *   ty = 2 * (b / nbx) + (r / 2)
 *   tx = 2 * (b % nbx) + (r % 2)
 */
__global__ void __launch_bounds__(256)
vit_im2col_merge_f16_kernel(const float* __restrict__ chw,
                            uint16_t* __restrict__ out_f16,
                            int n_patches, int pw, int img_w, int img_h, int patch) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_patches) return;
    const int nbx = pw >> 1;
    const int b = t >> 2;
    const int r = t & 3;
    const int py = 2 * (b / nbx) + (r >> 1);
    const int px = 2 * (b % nbx) + (r & 1);
    const int p2 = patch * patch;
    const int k0 = 3 * p2;
    const size_t plane = static_cast<size_t>(img_w) * static_cast<size_t>(img_h);
    uint16_t* dst = out_f16 + static_cast<size_t>(t) * static_cast<size_t>(k0);

    for (int i = static_cast<int>(threadIdx.x); i < k0; i += 256) {
        const int c = i / p2;
        const int rem = i - c * p2;
        const int ky = rem / patch;
        const int kx = rem - ky * patch;
        const size_t src_idx =
            static_cast<size_t>(c) * plane +
            static_cast<size_t>(py * patch + ky) * static_cast<size_t>(img_w) +
            static_cast<size_t>(px * patch + kx);
        dst[i] = vit_f32_to_f16_clamped(chw[src_idx]);
    }
}

/*
 * Add patch_embd bias and align-corners bilinear interpolated 2D position embedding to x[N, D].
 */
__global__ void __launch_bounds__(256)
vit_patch_bias_pos_emb_kernel(float* __restrict__ x,
                              const float* __restrict__ patch_b,
                              const float* __restrict__ pos_embd,
                              int n_patches, int pw, int ph, int pos_grid, int width) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_patches) return;
    const int nbx = pw >> 1;
    const int b = t >> 2;
    const int r = t & 3;
    const int py = 2 * (b / nbx) + (r >> 1);
    const int px = 2 * (b % nbx) + (r & 1);

    float sfx = static_cast<float>(pw) / static_cast<float>(pos_grid);
    float sfy = static_cast<float>(ph) / static_cast<float>(pos_grid);
    if (pw > 1 && pos_grid > 1) sfx = static_cast<float>(pw - 1) / static_cast<float>(pos_grid - 1);
    if (ph > 1 && pos_grid > 1) sfy = static_cast<float>(ph - 1) / static_cast<float>(pos_grid - 1);

    const float fy = static_cast<float>(py) / sfy;
    const float fx = static_cast<float>(px) / sfx;
    int y0 = static_cast<int>(floorf(fy));
    int x0 = static_cast<int>(floorf(fx));
    int y1 = y0 + 1;
    int x1 = x0 + 1;
    y0 = max(0, min(y0, pos_grid - 1));
    y1 = max(0, min(y1, pos_grid - 1));
    x0 = max(0, min(x0, pos_grid - 1));
    x1 = max(0, min(x1, pos_grid - 1));
    const float dy = fmaxf(0.0f, fminf(fy - static_cast<float>(y0), 1.0f));
    const float dx = fmaxf(0.0f, fminf(fx - static_cast<float>(x0), 1.0f));
    const float w00 = (1.0f - dx) * (1.0f - dy);
    const float w01 = dx * (1.0f - dy);
    const float w10 = (1.0f - dx) * dy;
    const float w11 = dx * dy;

    const float* p00 = pos_embd + (static_cast<size_t>(y0) * pos_grid + x0) * width;
    const float* p01 = pos_embd + (static_cast<size_t>(y0) * pos_grid + x1) * width;
    const float* p10 = pos_embd + (static_cast<size_t>(y1) * pos_grid + x0) * width;
    const float* p11 = pos_embd + (static_cast<size_t>(y1) * pos_grid + x1) * width;
    float* xr = x + static_cast<size_t>(t) * width;

    for (int i = static_cast<int>(threadIdx.x); i < width; i += 256) {
        const float pe = p00[i] * w00 + p01[i] * w01 + p10[i] * w10 + p11[i] * w11;
        xr[i] = xr[i] + patch_b[i] + pe;
    }
}

/*
 * Exact LayerNorm (FP64 mean & variance accumulation matching ggml/vit_ref) with FP16 output.
 * 256 threads = 4 wave64s per row.
 */
__global__ void __launch_bounds__(256)
vit_layernorm_f16_kernel(const float* __restrict__ x,
                         const float* __restrict__ w,
                         const float* __restrict__ b,
                         uint16_t* __restrict__ out_f16,
                         int rows, int width, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const float* xr = x + static_cast<size_t>(r) * width;
    uint16_t* yr = out_f16 + static_cast<size_t>(r) * width;

    __shared__ double s_sum[4];
    __shared__ double s_var[4];

    double sum = 0.0;
    for (int i = tid; i < width; i += 256) {
        sum += static_cast<double>(xr[i]);
    }
    sum = wave64_sum_f64(sum);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    const double mean_d = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<double>(width);
    const float mean = static_cast<float>(mean_d);

    double var = 0.0;
    for (int i = tid; i < width; i += 256) {
        const double d = static_cast<double>(xr[i]) - mean_d;
        var += d * d;
    }
    var = wave64_sum_f64(var);
    if (lane == 0) s_var[wid] = var;
    __syncthreads();
    const double v_d = (s_var[0] + s_var[1] + s_var[2] + s_var[3]) / static_cast<double>(width);
    const float inv_std = static_cast<float>(1.0 / sqrt(v_d + static_cast<double>(eps)));

    for (int i = tid; i < width; i += 256) {
        const float y = (xr[i] - mean) * inv_std * w[i] + b[i];
        yr[i] = vit_f32_to_f16_clamped(y);
    }
}

/*
 * Precompute 2D Vision RoPE cos/sin tables [N, half] in FP32 matching vit_ref.cpp exactly.
 */
__global__ void __launch_bounds__(256)
vit_build_2d_rope_kernel(float* __restrict__ rcos,
                         float* __restrict__ rsin,
                         int n_patches, int pw, int half, float rope_theta) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_patches) return;
    const int j = static_cast<int>(threadIdx.x);
    if (j >= half) return;

    const int nbx = pw >> 1;
    const int b = t >> 2;
    const int r = t & 3;
    const int py = 2 * (b / nbx) + (r >> 1);
    const int px = 2 * (b % nbx) + (r & 1);
    const int quarter = half >> 1;
    const float pos = static_cast<float>((j < quarter) ? py : px);
    const int freq_idx = (j < quarter) ? j : (j - quarter);
    const float theta_scale = powf(rope_theta, -2.0f / static_cast<float>(half));
    float inv = 1.0f;
    for (int k = 0; k < freq_idx; ++k) inv *= theta_scale;
    const float ang = pos * inv;
    rcos[static_cast<size_t>(t) * half + j] = cosf(ang);
    rsin[static_cast<size_t>(t) * half + j] = sinf(ang);
}

/*
 * Fused QKV bias add + 2D Vision NeoX RoPE on Q & K + unpack from [N, 3*D] into [H, N, HD] FP32.
 * Grid = (N, H), Block = 64 (one wave64 per (token, head), handles HD <= 128 cleanly).
 */
__global__ void __launch_bounds__(64)
vit_qkv_bias_rope_unpack_kernel(const float* __restrict__ qkv_in,
                                const float* __restrict__ qkv_b,
                                const float* __restrict__ rcos,
                                const float* __restrict__ rsin,
                                float* __restrict__ q_h,
                                float* __restrict__ k_h,
                                float* __restrict__ v_h,
                                int n_patches, int width, int heads, int head_dim) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (t >= n_patches || h >= heads) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int half = head_dim >> 1;

    const size_t in_row = static_cast<size_t>(t) * (3u * static_cast<size_t>(width));
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    const size_t dst_base = (static_cast<size_t>(h) * static_cast<size_t>(n_patches) + t) * static_cast<size_t>(head_dim);

    /* Q and K rotated in pairs (lane, lane + half) for lane < half; V copied directly. */
    if (lane < half) {
        const float cs = rcos[static_cast<size_t>(t) * half + lane];
        const float sn = rsin[static_cast<size_t>(t) * half + lane];

        const size_t q0_i = h_off + lane;
        const size_t q1_i = h_off + lane + half;
        const float qa = qkv_in[in_row + q0_i] + qkv_b[q0_i];
        const float qb = qkv_in[in_row + q1_i] + qkv_b[q1_i];
        q_h[dst_base + lane]        = qa * cs - qb * sn;
        q_h[dst_base + lane + half] = qa * sn + qb * cs;

        const size_t k0_i = static_cast<size_t>(width) + h_off + lane;
        const size_t k1_i = static_cast<size_t>(width) + h_off + lane + half;
        const float ka = qkv_in[in_row + k0_i] + qkv_b[k0_i];
        const float kb = qkv_in[in_row + k1_i] + qkv_b[k1_i];
        k_h[dst_base + lane]        = ka * cs - kb * sn;
        k_h[dst_base + lane + half] = ka * sn + kb * cs;

        const size_t v0_i = 2u * static_cast<size_t>(width) + h_off + lane;
        const size_t v1_i = 2u * static_cast<size_t>(width) + h_off + lane + half;
        v_h[dst_base + lane]        = qkv_in[in_row + v0_i] + qkv_b[v0_i];
        v_h[dst_base + lane + half] = qkv_in[in_row + v1_i] + qkv_b[v1_i];
    }
}

/*
 * Full Bidirectional Tiled Flash-Style Attention for ViT (H=16, HD=72 <= 128).
 *   - Block = 256 (4 wave64s handling 4 queries per CTA, sharing BK=16 LDS K/V tile -> 4x HBM reuse).
 *   - Exact FP32 online softmax, writes clamped FP16 context [N, D] directly for O-proj GEMM.
 *   - LDS: 16 * 128 * 4 * 2 = 16,384 B (safe for any HD <= 128), ~24 VGPRs, 0 B scratch spill!
 */
constexpr int kVitAttnBk = 16;
constexpr int kVitAttnMaxHd = 128;

__global__ void __launch_bounds__(256)
vit_bidirectional_attn_f16out_kernel(const float* __restrict__ q_h,
                                     const float* __restrict__ k_h,
                                     const float* __restrict__ v_h,
                                     uint16_t* __restrict__ ctx_f16,
                                     int n_patches, int width, int heads, int head_dim,
                                     float kq_scale) {
    const int h = static_cast<int>(blockIdx.y);
    if (h >= heads) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 6;   /* 0..3 */
    const int lane = tid & 63;      /* 0..63 */
    const int qi = static_cast<int>(blockIdx.x) * 4 + wave_id;
    const bool q_valid = (qi < n_patches);

    const size_t head_stride = static_cast<size_t>(n_patches) * static_cast<size_t>(head_dim);
    const float* q_base = q_h + static_cast<size_t>(h) * head_stride;
    const float* k_base = k_h + static_cast<size_t>(h) * head_stride;
    const float* v_base = v_h + static_cast<size_t>(h) * head_stride;

    const bool d0_ok = (lane < head_dim);
    const bool d1_ok = (lane + 64 < head_dim);

    const float q0 = (q_valid && d0_ok) ? q_base[static_cast<size_t>(qi) * head_dim + lane] : 0.0f;
    const float q1 = (q_valid && d1_ok) ? q_base[static_cast<size_t>(qi) * head_dim + lane + 64] : 0.0f;

    __shared__ float s_k[kVitAttnBk * kVitAttnMaxHd];
    __shared__ float s_v[kVitAttnBk * kVitAttnMaxHd];

    float m = -FLT_MAX;
    float l = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    const int tile_elems = kVitAttnBk * head_dim;
    for (int k0 = 0; k0 < n_patches; k0 += kVitAttnBk) {
        const int nk = min(kVitAttnBk, n_patches - k0);
        const int active_elems = nk * head_dim;
        for (int idx = tid; idx < active_elems; idx += 256) {
            const int jj = idx / head_dim;
            const int dd = idx - jj * head_dim;
            const size_t src = static_cast<size_t>(k0 + jj) * head_dim + dd;
            s_k[jj * kVitAttnMaxHd + dd] = k_base[src];
            s_v[jj * kVitAttnMaxHd + dd] = v_base[src];
        }
        (void)tile_elems;
        __syncthreads();

        if (q_valid) {
            for (int jj = 0; jj < nk; ++jj) {
                const float* kj = s_k + jj * kVitAttnMaxHd;
                const float* vj = s_v + jj * kVitAttnMaxHd;
                float partial = 0.0f;
                if (d0_ok) partial = fmaf(q0, kj[lane], partial);
                if (d1_ok) partial = fmaf(q1, kj[lane + 64], partial);
                const float sc = wave64_sum(partial) * kq_scale;
                const float m_new = fmaxf(m, sc);
                const float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
                const float p = expf(sc - m_new);
                l = l * alpha + p;
                m = m_new;
                if (d0_ok) o0 = fmaf(o0, alpha, p * vj[lane]);
                if (d1_ok) o1 = fmaf(o1, alpha, p * vj[lane + 64]);
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        uint16_t* dst = ctx_f16 + static_cast<size_t>(qi) * width + static_cast<size_t>(h) * head_dim;
        if (d0_ok) dst[lane] = vit_f32_to_f16_clamped(o0 * inv_l);
        if (d1_ok) dst[lane + 64] = vit_f32_to_f16_clamped(o1 * inv_l);
    }
}

/* x[i] += tmp[i] + bias[i % D] */
__global__ void __launch_bounds__(256)
vit_add_bias_resid_f32_kernel(float* __restrict__ x,
                              const float* __restrict__ tmp,
                              const float* __restrict__ bias,
                              size_t n_elems, int dim) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n_elems) return;
    x[i] = x[i] + tmp[i] + bias[i % static_cast<size_t>(dim)];
}

/* out_f16[i] = clamp_f16(gelu_tanh(in_f32[i] + bias[i % dim])) */
__global__ void __launch_bounds__(256)
vit_add_bias_gelu_f16_kernel(const float* __restrict__ in_f32,
                             const float* __restrict__ bias,
                             uint16_t* __restrict__ out_f16,
                             size_t n_elems, int dim) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n_elems) return;
    const float v = vit_gelu_tanh(in_f32[i] + bias[i % static_cast<size_t>(dim)]);
    out_f16[i] = vit_f32_to_f16_clamped(v);
}

/* out_f32[i] += bias[i % dim] */
__global__ void __launch_bounds__(256)
vit_add_bias_inplace_f32_kernel(float* __restrict__ out_f32,
                                const float* __restrict__ bias,
                                size_t n_elems, int dim) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n_elems) return;
    out_f32[i] += bias[i % static_cast<size_t>(dim)];
}

} /* namespace */
} /* namespace vegart::kernels */

extern "C" {

VegaStatus vegart_vision_forward(
    const VegaVisionContext* ctx,
    const float* chw_f32_dev,
    uint32_t width_px,
    uint32_t height_px,
    float* out_embd_dev,
    VegaStreamHandle stream
) {
    using namespace vegart;
    using namespace vegart::kernels;
    if (ctx == nullptr || chw_f32_dev == nullptr || out_embd_dev == nullptr ||
        ctx->rocblas_handle == nullptr || ctx->layers == nullptr || ctx->scratch_base == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (ctx->abi_version != VEGART_FFI_ABI_VERSION ||
        ctx->struct_size != sizeof(VegaVisionContext)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    const int P = static_cast<int>(ctx->patch);
    const int align = static_cast<int>(ctx->patch * ctx->merge);
    if (P <= 0 || ctx->merge != 2u || align <= 0 ||
        width_px == 0u || height_px == 0u ||
        (width_px % static_cast<uint32_t>(align)) != 0u ||
        (height_px % static_cast<uint32_t>(align)) != 0u ||
        ctx->head_dim == 0u || ctx->head_dim > static_cast<uint32_t>(kVitAttnMaxHd) ||
        (ctx->head_dim & 3u) != 0u) {
        return VEGA_ERR_INVALID_ARG;
    }

    VegaStatus st = status_from_hip(hipSetDevice(ctx->device_ordinal));
    if (st != VEGA_OK) return st;
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);

    const int pw = static_cast<int>(width_px) / P;
    const int ph = static_cast<int>(height_px) / P;
    const int N = pw * ph;
    const int M = N / 4;
    const int D = static_cast<int>(ctx->width);
    const int H = static_cast<int>(ctx->heads);
    const int HD = static_cast<int>(ctx->head_dim);
    const int F = static_cast<int>(ctx->ffn);
    const int Hid = static_cast<int>(ctx->merger_hidden);
    const int O = static_cast<int>(ctx->out_dim);
    const int K0 = 3 * P * P;
    const int half = HD / 2;

    VitArena arena{reinterpret_cast<uint8_t*>(ctx->scratch_base), 0u, static_cast<size_t>(ctx->scratch_bytes)};
    auto* x_f32 = arena.alloc<float>(static_cast<size_t>(N) * D);
    auto* rcos = arena.alloc<float>(static_cast<size_t>(N) * half);
    auto* rsin = arena.alloc<float>(static_cast<size_t>(N) * half);
    const size_t f16_elems = max(
        max(static_cast<size_t>(N) * max(K0, max(D, F)), static_cast<size_t>(M) * max(4 * D, Hid)),
        size_t(1));
    const size_t tmp_elems = max(
        max(static_cast<size_t>(N) * max(3 * D, F), static_cast<size_t>(M) * Hid),
        size_t(1));
    auto* h_f16 = arena.alloc<uint16_t>(f16_elems);
    auto* tmp_f32 = arena.alloc<float>(tmp_elems);
    auto* q_h = arena.alloc<float>(static_cast<size_t>(N) * D);
    auto* k_h = arena.alloc<float>(static_cast<size_t>(N) * D);
    auto* v_h = arena.alloc<float>(static_cast<size_t>(N) * D);
    if (v_h == nullptr) return VEGA_ERR_OUT_OF_MEMORY;

    /* 1. Patch im2col in 2x2 merge order -> FP16 -> rocBLAS patch_embd GEMM -> bias + bilinear pos_emb. */
    hipLaunchKernelGGL(vit_im2col_merge_f16_kernel,
                       dim3(static_cast<unsigned>(N)), dim3(256), 0, hip_stream,
                       chw_f32_dev, h_f16, N, pw, static_cast<int>(width_px), static_cast<int>(height_px), P);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    st = launch_rocblas_f16_gemm(ctx->rocblas_handle, ctx->patch_w_f16, h_f16, x_f32, false,
                                 D, K0, N, D, hip_stream);
    if (st != VEGA_OK) return st;

    hipLaunchKernelGGL(vit_patch_bias_pos_emb_kernel,
                       dim3(static_cast<unsigned>(N)), dim3(256), 0, hip_stream,
                       x_f32, ctx->patch_b_f32, ctx->pos_embd_f32,
                       N, pw, ph, static_cast<int>(ctx->pos_grid), D);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    /* 2. Build 2D Vision RoPE tables once for all 27 layers. */
    hipLaunchKernelGGL(vit_build_2d_rope_kernel,
                       dim3(static_cast<unsigned>(N)), dim3(static_cast<unsigned>(max(64, half))), 0, hip_stream,
                       rcos, rsin, N, pw, half, ctx->rope_theta);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    /* 3. 27 ViT Transformer blocks. */
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const size_t n_x_elems = static_cast<size_t>(N) * D;
    const size_t n_up_elems = static_cast<size_t>(N) * F;
    const unsigned resid_grid = static_cast<unsigned>((n_x_elems + 255u) / 256u);
    const unsigned up_grid = static_cast<unsigned>((n_up_elems + 255u) / 256u);

    for (uint32_t il = 0u; il < ctx->n_layers; ++il) {
        const VegaVisionLayerWeights& L = ctx->layers[il];

        /* LN1 -> QKV GEMM */
        hipLaunchKernelGGL(vit_layernorm_f16_kernel,
                           dim3(static_cast<unsigned>(N)), dim3(256), 0, hip_stream,
                           x_f32, L.ln1_w_f32, L.ln1_b_f32, h_f16, N, D, ctx->eps);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        st = launch_rocblas_f16_gemm(ctx->rocblas_handle, L.qkv_w_f16, h_f16, tmp_f32, false,
                                     3 * D, D, N, 3 * D, hip_stream);
        if (st != VEGA_OK) return st;

        /* QKV bias + 2D RoPE + unpack to [H, N, HD] */
        hipLaunchKernelGGL(vit_qkv_bias_rope_unpack_kernel,
                           dim3(static_cast<unsigned>(N), static_cast<unsigned>(H)), dim3(64), 0, hip_stream,
                           tmp_f32, L.qkv_b_f32, rcos, rsin, q_h, k_h, v_h, N, D, H, HD);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        /* Bidirectional multi-head tiled attention -> FP16 context [N, D] */
        hipLaunchKernelGGL(vit_bidirectional_attn_f16out_kernel,
                           dim3(static_cast<unsigned>((N + 3) / 4), static_cast<unsigned>(H)), dim3(256), 0, hip_stream,
                           q_h, k_h, v_h, h_f16, N, D, H, HD, kq_scale);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        /* Attn output projection + bias + residual */
        st = launch_rocblas_f16_gemm(ctx->rocblas_handle, L.o_w_f16, h_f16, tmp_f32, false,
                                     D, D, N, D, hip_stream);
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(vit_add_bias_resid_f32_kernel,
                           dim3(resid_grid), dim3(256), 0, hip_stream,
                           x_f32, tmp_f32, L.o_b_f32, n_x_elems, D);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        /* LN2 -> FFN Up -> bias + GeluTanh -> FFN Down + bias + residual */
        hipLaunchKernelGGL(vit_layernorm_f16_kernel,
                           dim3(static_cast<unsigned>(N)), dim3(256), 0, hip_stream,
                           x_f32, L.ln2_w_f32, L.ln2_b_f32, h_f16, N, D, ctx->eps);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        st = launch_rocblas_f16_gemm(ctx->rocblas_handle, L.up_w_f16, h_f16, tmp_f32, false,
                                     F, D, N, F, hip_stream);
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(vit_add_bias_gelu_f16_kernel,
                           dim3(up_grid), dim3(256), 0, hip_stream,
                           tmp_f32, L.up_b_f32, h_f16, n_up_elems, F);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        st = launch_rocblas_f16_gemm(ctx->rocblas_handle, L.down_w_f16, h_f16, tmp_f32, false,
                                     D, F, N, D, hip_stream);
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(vit_add_bias_resid_f32_kernel,
                           dim3(resid_grid), dim3(256), 0, hip_stream,
                           x_f32, tmp_f32, L.down_b_f32, n_x_elems, D);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    }

    /* 4. Post-LN -> 2x2 Spatial Merger (h_f16[N, D] is ALREADY [M, 4*D] in merge order!) -> mm.0 -> GELU -> mm.2. */
    hipLaunchKernelGGL(vit_layernorm_f16_kernel,
                       dim3(static_cast<unsigned>(N)), dim3(256), 0, hip_stream,
                       x_f32, ctx->post_ln_w_f32, ctx->post_ln_b_f32, h_f16, N, D, ctx->eps);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    st = launch_rocblas_f16_gemm(ctx->rocblas_handle, ctx->mm0_w_f16, h_f16, tmp_f32, false,
                                 Hid, 4 * D, M, Hid, hip_stream);
    if (st != VEGA_OK) return st;

    const size_t n_m1_elems = static_cast<size_t>(M) * Hid;
    hipLaunchKernelGGL(vit_add_bias_gelu_f16_kernel,
                       dim3(static_cast<unsigned>((n_m1_elems + 255u) / 256u)), dim3(256), 0, hip_stream,
                       tmp_f32, ctx->mm0_b_f32, h_f16, n_m1_elems, Hid);
    st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    st = launch_rocblas_f16_gemm(ctx->rocblas_handle, ctx->mm2_w_f16, h_f16, out_embd_dev, false,
                                 O, Hid, M, O, hip_stream);
    if (st != VEGA_OK) return st;

    const size_t n_out_elems = static_cast<size_t>(M) * O;
    hipLaunchKernelGGL(vit_add_bias_inplace_f32_kernel,
                       dim3(static_cast<unsigned>((n_out_elems + 255u) / 256u)), dim3(256), 0, hip_stream,
                       out_embd_dev, ctx->mm2_b_f32, n_out_elems, O);
    return status_from_hip(hipGetLastError());
}

} /* extern "C" */
