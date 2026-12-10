/*
 * VegaRT Pure gfx906 Wave64 Activation Quantizers & Weight Dequantizers.
 *
 * Compiled with `-ffp-contract=off` (no fast-math) per AGENTS.md parity gate:
 *   - `Q8_0`: double-precision `rint(x / d32)` matching GGML bit-for-bit.
 *   - `Q8_1`: finite-safe clamped half2 `(d, sum)` + coalesced float4 `i8_quantize_v2_kernel` (FP32 scale).
 *   - `Q8_K`: exact `nearest_int_dev` magic-bias rounding (`1.5 * 2^23`) without FMA contraction.
 *   - Wide FP16 weight dequantizers + SoA `Q8_0` dequantizer for rocBLAS prefill GEMMs.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"
#include "iq_tables.cuh"

namespace vegart::kernels {
namespace {

__device__ __forceinline__ int nearest_int_dev(float fval) noexcept {
    const float val = vega_fadd_rn(fval, 12582912.0f);
    int i = 0;
    __builtin_memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

__device__ __forceinline__ void quantize_q8_0_block(const float* __restrict__ xb, uint8_t* __restrict__ out) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < kQK8_0; ++i) amax = fmaxf(amax, fabsf(xb[i]));
    if (amax == 0.0f) {
        const uint16_t zb = f16_from_f32(0.0f);
        out[0] = static_cast<uint8_t>(zb & 0xFFu);
        out[1] = static_cast<uint8_t>(zb >> 8);
        for (int i = 0; i < kQK8_0; ++i) out[2 + i] = 0;
        return;
    }
    const float d32 = amax / 127.0f;
    const uint16_t d16 = f16_from_f32(d32);
    out[0] = static_cast<uint8_t>(d16 & 0xFFu);
    out[1] = static_cast<uint8_t>(d16 >> 8);
    for (int i = 0; i < kQK8_0; ++i) {
        double q = rint(static_cast<double>(xb[i]) / static_cast<double>(d32));
        if (q > 127.0) q = 127.0;
        if (q < -128.0) q = -128.0;
        out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

__device__ __forceinline__ void quantize_q8_K_block(const float* __restrict__ xb, uint8_t* __restrict__ out) noexcept {
    float* d = reinterpret_cast<float*>(out);
    int8_t* qs = reinterpret_cast<int8_t*>(out + 4);
    int16_t* bsums = reinterpret_cast<int16_t*>(out + 4 + kQK_K);
    float maxv = 0.0f, amax = 0.0f;
    for (int j = 0; j < kQK_K; ++j) {
        const float ax = fabsf(xb[j]);
        if (ax > amax) {
            amax = ax;
            maxv = xb[j];
        }
    }
    if (amax == 0.0f) {
        *d = 0.0f;
        for (int j = 0; j < kQK_K; ++j) qs[j] = 0;
        for (int j = 0; j < kQK_K / 16; ++j) bsums[j] = 0;
        return;
    }
    const float iscale = -127.0f / maxv;
    for (int j = 0; j < kQK_K; ++j) {
        const int v = nearest_int_dev(vega_fmul_rn(iscale, xb[j]));
        qs[j] = static_cast<int8_t>(v < -128 ? -128 : (v > 127 ? 127 : v));
    }
    for (int j = 0; j < kQK_K / 16; ++j) {
        int sum = 0;
        for (int ii = 0; ii < 16; ++ii) sum += qs[j * 16 + ii];
        bsums[j] = static_cast<int16_t>(sum);
    }
    *d = 1.0f / iscale;
}

__global__ void __launch_bounds__(128)
quantize_q8_0_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks, int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    quantize_q8_0_block(x + b * kQK8_0, blocks + b * 34);
}

/* Native wave64 Q8_1 quantizer: 2 blocks per wave64 (subwave32 per 32-element block), finite-safe ds. */
__global__ void __launch_bounds__(256)
quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    const float amax = subwave32_max(fabsf(xi));
    const float sum = subwave32_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int64_t ib = i >> 5;
    const int lane = static_cast<int>(i & 31);
    y[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

/* Coalesced 4-elem/thread FP32-scale Q8_1 quantizer for i8w2 prefill MoE (20 VGPRs, 0 B spill). */
__global__ void __launch_bounds__(256)
i8_quantize_v2_kernel(const float4* __restrict__ x4, block_q8_1* __restrict__ y, int64_t n4) {
    const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    const float4 v = x4[i4];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, vega_ds_swizzle_f32<0x101F>(amax));
    amax = fmaxf(amax, vega_ds_swizzle_f32<0x081F>(amax));
    amax = fmaxf(amax, vega_ds_swizzle_f32<0x041F>(amax));
    const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    auto enc = [&](float fv) -> uint32_t {
        if (amax == 0.0f) return 0u;
        const int q = static_cast<int>(fminf(fmaxf(roundf(fv * d_inv), -127.0f), 127.0f));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    const uint32_t packed = enc(v.x) | (enc(v.y) << 8) | (enc(v.z) << 16) | (enc(v.w) << 24);
    const int64_t ib = i4 >> 3;
    const int sub = static_cast<int>(i4 & 7);
    reinterpret_cast<uint32_t*>(y[ib].qs)[sub] = packed;
    if (sub == 0) {
        const float d = (amax == 0.0f) ? 0.0f : (1.0f / d_inv);
        *reinterpret_cast<uint32_t*>(&y[ib].ds) = __float_as_uint(d);
    }
}

__global__ void __launch_bounds__(64)
quantize_q8_K_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks, int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    quantize_q8_K_block(x + b * kQK_K, blocks + b * 292);
}

__global__ void __launch_bounds__(256)
swiglu_quantize_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                            block_q8_1* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double gd = static_cast<double>(gate[i]);
    const float xi = static_cast<float>(gd / (1.0 + exp(-gd))) * up[i];
    const float amax = subwave32_max(fabsf(xi));
    const float sum = subwave32_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int64_t ib = i >> 5;
    const int lane = static_cast<int>(i & 31);
    y[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

__device__ __forceinline__ float h2f_le(const uint8_t* p) noexcept {
    return f32_from_f16(static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8)));
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/* Coalesced templated division-free 4-elem/thread (`uint2` store) FP16 weight dequantizer (0 bit diffs!).
 * `cols` is guaranteed a multiple of 32 by `launch_dequant_to_f16`, so all 4 elements `c0..c0+3` always
 * share the exact same 32-element block, 16-element half, and super-block scale (4x fewer scale decodes!). */
template <uint32_t QUANT>
__global__ void __launch_bounds__(256)
dequant_to_f16_vec4_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes,
                           int64_t rows, int64_t cols, uint16_t* __restrict__ out) {
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const int c0 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (r >= rows || c0 >= cols) return;

    const int gi = c0 >> 5;
    const int j0 = c0 & 31; /* always in {0, 4, 8, 12, 16, 20, 24, 28} */
    const uint8_t* row = blocks + r * row_bytes;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;

    if constexpr (QUANT == VEGA_QUANT_Q8_0) {
        const uint8_t* b = row + static_cast<size_t>(gi) * 34;
        const float d = h2f_le(b);
        const uint32_t qw = static_cast<uint32_t>(load_int_b2(b + 2 + j0, 0));
        v0 = static_cast<float>(static_cast<int8_t>(qw & 0xFFu)) * d;
        v1 = static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xFFu)) * d;
        v2 = static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xFFu)) * d;
        v3 = static_cast<float>(static_cast<int8_t>((qw >> 24) & 0xFFu)) * d;
    } else if constexpr (QUANT == VEGA_QUANT_Q4_0) {
        const uint8_t* b = row + static_cast<size_t>(gi) * 18;
        const float d = h2f_le(b);
        const uint32_t qw = static_cast<uint32_t>(load_int_b2(b + 2 + (j0 & 15), 0));
        const int sh = (j0 < 16) ? 0 : 4;
        v0 = static_cast<float>(static_cast<int>((qw >> (0 + sh)) & 0x0Fu) - 8) * d;
        v1 = static_cast<float>(static_cast<int>((qw >> (8 + sh)) & 0x0Fu) - 8) * d;
        v2 = static_cast<float>(static_cast<int>((qw >> (16 + sh)) & 0x0Fu) - 8) * d;
        v3 = static_cast<float>(static_cast<int>((qw >> (24 + sh)) & 0x0Fu) - 8) * d;
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_NL) {
        const uint8_t* b = row + static_cast<size_t>(gi) * 18;
        const float d = h2f_le(b);
        const uint32_t qw = static_cast<uint32_t>(load_int_b2(b + 2 + (j0 & 15), 0));
        const int sh = (j0 < 16) ? 0 : 4;
        v0 = d * static_cast<float>(kvalues_iq4nl[(qw >> (0 + sh)) & 0x0Fu]);
        v1 = d * static_cast<float>(kvalues_iq4nl[(qw >> (8 + sh)) & 0x0Fu]);
        v2 = d * static_cast<float>(kvalues_iq4nl[(qw >> (16 + sh)) & 0x0Fu]);
        v3 = d * static_cast<float>(kvalues_iq4nl[(qw >> (24 + sh)) & 0x0Fu]);
    } else if constexpr (QUANT == VEGA_QUANT_Q2_0) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 1) * 18;
        const float d = h2f_le(b);
        const int e0 = ((gi & 1) << 5) + j0;
        const uint8_t qb = b[2 + (e0 >> 2)];
        v0 = static_cast<float>(static_cast<int>((qb >> 0) & 3u) - 1) * d;
        v1 = static_cast<float>(static_cast<int>((qb >> 2) & 3u) - 1) * d;
        v2 = static_cast<float>(static_cast<int>((qb >> 4) & 3u) - 1) * d;
        v3 = static_cast<float>(static_cast<int>((qb >> 6) & 3u) - 1) * d;
    } else if constexpr (QUANT == VEGA_QUANT_Q4_K) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 144;
        const int sub = gi & 7, j64 = sub >> 1, hi = sub & 1;
        const float d = h2f_le(b), dmin = h2f_le(b + 2);
        int sc = 0, m = 0;
        scale_min_k4(sub, b + 4, sc, m);
        const float ds = d * static_cast<float>(sc);
        const float dm = dmin * static_cast<float>(m);
        const uint32_t qw = static_cast<uint32_t>(load_int_b2(b + 16 + 32 * j64 + j0, 0));
        const int sh = hi ? 4 : 0;
        v0 = ds * static_cast<float>((qw >> (0 + sh)) & 0x0Fu) - dm;
        v1 = ds * static_cast<float>((qw >> (8 + sh)) & 0x0Fu) - dm;
        v2 = ds * static_cast<float>((qw >> (16 + sh)) & 0x0Fu) - dm;
        v3 = ds * static_cast<float>((qw >> (24 + sh)) & 0x0Fu) - dm;
    } else if constexpr (QUANT == VEGA_QUANT_Q5_K) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 176;
        const int sub = gi & 7, j64 = sub >> 1, hi = sub & 1;
        const float d = h2f_le(b), dmin = h2f_le(b + 2);
        int sc = 0, m = 0;
        scale_min_k4(sub, b + 4, sc, m);
        const float ds = d * static_cast<float>(sc);
        const float dm = dmin * static_cast<float>(m);
        const uint32_t u = 1u << (2 * j64 + hi);
        const uint32_t qw = static_cast<uint32_t>(load_int_b2(b + 48 + 32 * j64 + j0, 0));
        const uint32_t qh = static_cast<uint32_t>(load_int_b2(b + 16 + j0, 0));
        const int sh = hi ? 4 : 0;
        const int n0 = static_cast<int>((qw >> (0 + sh)) & 0x0Fu) + ((((qh >> 0) & u) != 0u) ? 16 : 0);
        const int n1 = static_cast<int>((qw >> (8 + sh)) & 0x0Fu) + ((((qh >> 8) & u) != 0u) ? 16 : 0);
        const int n2 = static_cast<int>((qw >> (16 + sh)) & 0x0Fu) + ((((qh >> 16) & u) != 0u) ? 16 : 0);
        const int n3 = static_cast<int>((qw >> (24 + sh)) & 0x0Fu) + ((((qh >> 24) & u) != 0u) ? 16 : 0);
        v0 = ds * static_cast<float>(n0) - dm;
        v1 = ds * static_cast<float>(n1) - dm;
        v2 = ds * static_cast<float>(n2) - dm;
        v3 = ds * static_cast<float>(n3) - dm;
    } else if constexpr (QUANT == VEGA_QUANT_Q6_K) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 210;
        const int sub = gi & 7, n = sub >> 2, qu = sub & 3;
        const uint8_t* ql = b + 64 * n + ((qu & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float ds = h2f_le(b + 208) * static_cast<float>(sc[(j0 >> 4) + 2 * qu]);
        const uint32_t qlw = static_cast<uint32_t>(load_int_b2(ql + j0, 0));
        const uint32_t qhw = static_cast<uint32_t>(load_int_b2(qh + j0, 0));
        const int ql_sh = (qu >= 2) ? 4 : 0;
        const int qh_sh = 2 * qu;
        const int q0 = static_cast<int>(((qlw >> (0 + ql_sh)) & 0x0Fu) | ((((qhw >> (0 + qh_sh)) & 3u) << 4))) - 32;
        const int q1 = static_cast<int>(((qlw >> (8 + ql_sh)) & 0x0Fu) | ((((qhw >> (8 + qh_sh)) & 3u) << 4))) - 32;
        const int q2 = static_cast<int>(((qlw >> (16 + ql_sh)) & 0x0Fu) | ((((qhw >> (16 + qh_sh)) & 3u) << 4))) - 32;
        const int q3 = static_cast<int>(((qlw >> (24 + ql_sh)) & 0x0Fu) | ((((qhw >> (24 + qh_sh)) & 3u) << 4))) - 32;
        v0 = ds * static_cast<float>(q0);
        v1 = ds * static_cast<float>(q1);
        v2 = ds * static_cast<float>(q2);
        v3 = ds * static_cast<float>(q3);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_XS) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 136;
        const int ib = gi & 7;
        const float d = h2f_le(b);
        const uint16_t scales_h = static_cast<uint16_t>(b[2] | (static_cast<uint16_t>(b[3]) << 8));
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float ds = d * static_cast<float>(ls - 32);
        const uint32_t qw = static_cast<uint32_t>(load_int_b2(b + 8 + 16 * ib + (j0 & 15), 0));
        const int sh = (j0 < 16) ? 0 : 4;
        v0 = ds * static_cast<float>(kvalues_iq4nl[(qw >> (0 + sh)) & 0x0Fu]);
        v1 = ds * static_cast<float>(kvalues_iq4nl[(qw >> (8 + sh)) & 0x0Fu]);
        v2 = ds * static_cast<float>(kvalues_iq4nl[(qw >> (16 + sh)) & 0x0Fu]);
        v3 = ds * static_cast<float>(kvalues_iq4nl[(qw >> (24 + sh)) & 0x0Fu]);
    }

    uint2 pack;
    pack.x = static_cast<uint32_t>(f16_from_f32(v0)) | (static_cast<uint32_t>(f16_from_f32(v1)) << 16);
    pack.y = static_cast<uint32_t>(f16_from_f32(v2)) | (static_cast<uint32_t>(f16_from_f32(v3)) << 16);
    *reinterpret_cast<uint2*>(out + r * cols + c0) = pack;
}

/* Fallback 1-elem/thread FP16 dequantizer for unaligned output pointers only. */
template <uint32_t QUANT>
__global__ void __launch_bounds__(256)
dequant_to_f16_t_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes,
                        int64_t rows, int64_t cols, uint16_t* __restrict__ out) {
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r >= rows || c >= cols) return;

    const int gi = c >> 5;
    const int j = c & 31;
    const uint8_t* row = blocks + r * row_bytes;
    float val = 0.0f;

    if constexpr (QUANT == VEGA_QUANT_Q8_0) {
        const uint8_t* b = row + static_cast<size_t>(gi) * 34;
        val = static_cast<float>(static_cast<int8_t>(b[2 + j])) * h2f_le(b);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_0) {
        const uint8_t* b = row + static_cast<size_t>(gi) * 18;
        const uint8_t qb = b[2 + (j & 15)];
        const int nib = (j < 16) ? (qb & 0x0F) : (qb >> 4);
        val = static_cast<float>(nib - 8) * h2f_le(b);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_NL) {
        const uint8_t* b = row + static_cast<size_t>(gi) * 18;
        const uint8_t qb = b[2 + (j & 15)];
        const int nib = (j < 16) ? (qb & 0x0F) : (qb >> 4);
        val = h2f_le(b) * static_cast<float>(kvalues_iq4nl[nib]);
    } else if constexpr (QUANT == VEGA_QUANT_Q2_0) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 1) * 18;
        const int e = ((gi & 1) << 5) + j;
        const int q = (b[2 + (e >> 2)] >> ((e & 3) * 2)) & 3;
        val = static_cast<float>(q - 1) * h2f_le(b);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_K) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 144;
        const int sub = gi & 7, j64 = sub >> 1, hi = sub & 1;
        const float d = h2f_le(b), dmin = h2f_le(b + 2);
        int sc = 0, m = 0;
        scale_min_k4(sub, b + 4, sc, m);
        const uint8_t qb = b[16 + 32 * j64 + j];
        val = (d * static_cast<float>(sc)) * static_cast<float>(hi ? (qb >> 4) : (qb & 0x0F))
            - (dmin * static_cast<float>(m));
    } else if constexpr (QUANT == VEGA_QUANT_Q5_K) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 176;
        const int sub = gi & 7, j64 = sub >> 1, hi = sub & 1;
        const float d = h2f_le(b), dmin = h2f_le(b + 2);
        int sc = 0, m = 0;
        scale_min_k4(sub, b + 4, sc, m);
        const uint8_t u = static_cast<uint8_t>(1u << (2 * j64 + hi));
        const uint8_t qb = b[48 + 32 * j64 + j];
        const int nib = hi ? (qb >> 4) : (qb & 0x0F);
        val = (d * static_cast<float>(sc)) * static_cast<float>(nib + ((b[16 + j] & u) ? 16 : 0))
            - (dmin * static_cast<float>(m));
    } else if constexpr (QUANT == VEGA_QUANT_Q6_K) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 210;
        const int sub = gi & 7, n = sub >> 2, qu = sub & 3;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f_le(b + 208);
        int q = 0;
        if (qu == 0) q = (ql[j] & 0x0F) | (((qh[j] >> 0) & 3) << 4);
        else if (qu == 1) q = (ql[j + 32] & 0x0F) | (((qh[j] >> 2) & 3) << 4);
        else if (qu == 2) q = (ql[j] >> 4) | (((qh[j] >> 4) & 3) << 4);
        else q = (ql[j + 32] >> 4) | (((qh[j] >> 6) & 3) << 4);
        val = d * static_cast<float>(sc[(j >> 4) + 2 * qu]) * static_cast<float>(q - 32);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_XS) {
        const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 136;
        const int ib = gi & 7;
        const float d = h2f_le(b);
        const uint16_t scales_h = static_cast<uint16_t>(b[2] | (static_cast<uint16_t>(b[3]) << 8));
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        const uint8_t qb = b[8 + 16 * ib + (j & 15)];
        const int nib = (j < 16) ? (qb & 0x0F) : (qb >> 4);
        val = (d * static_cast<float>(ls - 32)) * static_cast<float>(kvalues_iq4nl[nib]);
    }
    out[r * cols + c] = f16_from_f32(val);
}

/* Vectorized 8-elem/thread (uint4) BF16 -> FP16 converter (saturating, zero 64-bit division). */
__global__ void __launch_bounds__(256)
dequant_bf16_vec8_to_f16_kernel(const uint4* __restrict__ src8, int64_t total_vec8,
                                uint4* __restrict__ dst8) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_vec8) return;
    const uint4 in = src8[idx];
    auto cvt2 = [](uint32_t pair) -> uint32_t {
        const float f0 = __uint_as_float(pair << 16);
        const float f1 = __uint_as_float(pair & 0xFFFF0000u);
        const float c0 = isnan(f0) ? f0 : fminf(fmaxf(f0, -65504.0f), 65504.0f);
        const float c1 = isnan(f1) ? f1 : fminf(fmaxf(f1, -65504.0f), 65504.0f);
        return static_cast<uint32_t>(f16_from_f32(c0)) | (static_cast<uint32_t>(f16_from_f32(c1)) << 16);
    };
    uint4 out;
    out.x = cvt2(in.x);
    out.y = cvt2(in.y);
    out.z = cvt2(in.z);
    out.w = cvt2(in.w);
    dst8[idx] = out;
}

/* Vectorized 4-elem/thread coalesced SoA Q8_0 -> FP16 dequantizer (+0.0 MiB VRAM, 4x fewer ops). */
__global__ void __launch_bounds__(256)
dequant_soa_q8_0_to_f16_kernel(const int32_t* __restrict__ qs4, const uint16_t* __restrict__ d_arr,
                               int64_t total_vec4, uint2* __restrict__ dst4) {
    const int64_t i4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i4 >= total_vec4) return;
    const float d = f32_from_f16(d_arr[i4 >> 3]);
    const int32_t q = qs4[i4];
    const float v0 = static_cast<float>(static_cast<int8_t>(q & 0xFF)) * d;
    const float v1 = static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFF)) * d;
    const float v2 = static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFF)) * d;
    const float v3 = static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFF)) * d;
    uint2 out;
    out.x = static_cast<uint32_t>(f16_from_f32(v0)) | (static_cast<uint32_t>(f16_from_f32(v1)) << 16);
    out.y = static_cast<uint32_t>(f16_from_f32(v2)) | (static_cast<uint32_t>(f16_from_f32(v3)) << 16);
    dst4[i4] = out;
}

/* Aligned 4-elem/thread Planar Q6_K -> FP16 dequantizer (2 aligned 32-bit loads vs 4 unaligned 16-bit!). */
__global__ void __launch_bounds__(256)
dequant_planar_q6k_to_f16_kernel(VegaPlanarQ6KView view, uint2* __restrict__ dst4) {
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int cols4 = static_cast<int>(view.n_in >> 2);
    if (r >= static_cast<int64_t>(view.n_out) || c4 >= cols4) return;

    const int c0 = c4 << 2;
    const int nb = static_cast<int>(view.n_in >> 8);
    const int sb = c0 >> 8;
    const int is = (c0 >> 5) & 7;
    const int half_idx = is >> 2;
    const int k4 = is & 3;
    const int j4 = (c0 & 31) >> 2; /* 0..7 */
    const size_t sb_idx = static_cast<size_t>(r) * nb + sb;

    const uint32_t qlw = static_cast<uint32_t>(view.ql[sb_idx * 32 + 16 * half_idx + 8 * (k4 & 1) + j4]);
    const uint32_t qhw = static_cast<uint32_t>(view.qh[sb_idx * 16 + 8 * half_idx + j4]);
    const int ql_sh = 4 * (k4 >> 1);
    const int qh_sh = 2 * k4;
    const float ds = f32_from_f16(view.d[sb_idx])
                   * static_cast<float>(view.scales[sb_idx * 16 + 8 * half_idx + 2 * k4 + (j4 >> 2)]);

    const int q0 = static_cast<int>(((qlw >> (0  + ql_sh)) & 0x0Fu) | (((qhw >> (0  + qh_sh)) & 3u) << 4)) - 32;
    const int q1 = static_cast<int>(((qlw >> (8  + ql_sh)) & 0x0Fu) | (((qhw >> (8  + qh_sh)) & 3u) << 4)) - 32;
    const int q2 = static_cast<int>(((qlw >> (16 + ql_sh)) & 0x0Fu) | (((qhw >> (16 + qh_sh)) & 3u) << 4)) - 32;
    const int q3 = static_cast<int>(((qlw >> (24 + ql_sh)) & 0x0Fu) | (((qhw >> (24 + qh_sh)) & 3u) << 4)) - 32;

    uint2 out;
    out.x = static_cast<uint32_t>(f16_from_f32(ds * static_cast<float>(q0)))
          | (static_cast<uint32_t>(f16_from_f32(ds * static_cast<float>(q1))) << 16);
    out.y = static_cast<uint32_t>(f16_from_f32(ds * static_cast<float>(q2)))
          | (static_cast<uint32_t>(f16_from_f32(ds * static_cast<float>(q3))) << 16);
    dst4[r * cols4 + c4] = out;
}

} /* namespace */

VegaStatus launch_quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!x || !blocks || (n % kQK8_0) != 0) return VEGA_ERR_INVALID_ARG;
    const int64_t nb = n / kQK8_0;
    quantize_q8_0_kernel<<<static_cast<unsigned>((nb + 127) / 128), 128, 0, stream>>>(x, blocks, nb);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_quantize_q8_1(const float* x, block_q8_1* blocks, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!x || !blocks || (n % kQK8_1) != 0) return VEGA_ERR_INVALID_ARG;
    quantize_q8_1_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(x, blocks, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_quantize_q8_1_f32scale(const float* x, block_q8_1* blocks, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!x || !blocks || (n % kQK8_1) != 0) return VEGA_ERR_INVALID_ARG;
    const int64_t n4 = n / 4;
    i8_quantize_v2_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x), blocks, n4);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!x || !blocks || (n % kQK_K) != 0) return VEGA_ERR_INVALID_ARG;
    const int64_t nb = n / kQK_K;
    quantize_q8_K_kernel<<<static_cast<unsigned>((nb + 63) / 64), 64, 0, stream>>>(x, blocks, nb);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_swiglu_quantize_q8_1(const float* gate, const float* up, block_q8_1* out,
                                       int64_t n, hipStream_t stream) noexcept {
    if (n <= 0) return VEGA_OK;
    if (!gate || !up || !out || (n % kQK8_1) != 0) return VEGA_ERR_INVALID_ARG;
    swiglu_quantize_q8_1_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(gate, up, out, n);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_dequant_to_f16(uint32_t quant_type, const void* src_blocks, int64_t row_bytes,
                                 int64_t rows, int64_t cols, uint16_t* dst_f16, hipStream_t stream) noexcept {
    if (rows <= 0 || cols <= 0) return VEGA_OK;
    if (!src_blocks || !dst_f16 || (cols % 32) != 0) return VEGA_ERR_INVALID_ARG;
    const auto* src = static_cast<const uint8_t*>(src_blocks);
    if (quant_type == VEGA_QUANT_BF16 && row_bytes == cols * 2 && ((rows * cols) & 7) == 0) {
        const int64_t total_vec8 = (rows * cols) >> 3;
        dequant_bf16_vec8_to_f16_kernel<<<static_cast<unsigned>((total_vec8 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(src), total_vec8, reinterpret_cast<uint4*>(dst_f16));
        return status_from_hip(hipGetLastError());
    }
    if ((reinterpret_cast<uintptr_t>(dst_f16) & 7u) == 0u) {
        const dim3 grid(static_cast<unsigned>(((cols >> 2) + 255) / 256), static_cast<unsigned>(rows));
        const dim3 block(256);
        switch (quant_type) {
            case VEGA_QUANT_Q8_0:   dequant_to_f16_vec4_kernel<VEGA_QUANT_Q8_0><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
            case VEGA_QUANT_Q4_0:   dequant_to_f16_vec4_kernel<VEGA_QUANT_Q4_0><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
            case VEGA_QUANT_IQ4_NL: dequant_to_f16_vec4_kernel<VEGA_QUANT_IQ4_NL><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
            case VEGA_QUANT_Q2_0:   dequant_to_f16_vec4_kernel<VEGA_QUANT_Q2_0><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
            case VEGA_QUANT_Q4_K:   dequant_to_f16_vec4_kernel<VEGA_QUANT_Q4_K><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
            case VEGA_QUANT_Q5_K:   dequant_to_f16_vec4_kernel<VEGA_QUANT_Q5_K><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
            case VEGA_QUANT_Q6_K:   dequant_to_f16_vec4_kernel<VEGA_QUANT_Q6_K><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
            case VEGA_QUANT_IQ4_XS: dequant_to_f16_vec4_kernel<VEGA_QUANT_IQ4_XS><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
            default:                return VEGA_ERR_UNSUPPORTED;
        }
        return status_from_hip(hipGetLastError());
    }
    const dim3 grid(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(rows));
    const dim3 block(256);
    switch (quant_type) {
        case VEGA_QUANT_Q8_0:   dequant_to_f16_t_kernel<VEGA_QUANT_Q8_0><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
        case VEGA_QUANT_Q4_0:   dequant_to_f16_t_kernel<VEGA_QUANT_Q4_0><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
        case VEGA_QUANT_IQ4_NL: dequant_to_f16_t_kernel<VEGA_QUANT_IQ4_NL><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
        case VEGA_QUANT_Q2_0:   dequant_to_f16_t_kernel<VEGA_QUANT_Q2_0><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
        case VEGA_QUANT_Q4_K:   dequant_to_f16_t_kernel<VEGA_QUANT_Q4_K><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
        case VEGA_QUANT_Q5_K:   dequant_to_f16_t_kernel<VEGA_QUANT_Q5_K><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
        case VEGA_QUANT_Q6_K:   dequant_to_f16_t_kernel<VEGA_QUANT_Q6_K><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
        case VEGA_QUANT_IQ4_XS: dequant_to_f16_t_kernel<VEGA_QUANT_IQ4_XS><<<grid, block, 0, stream>>>(src, row_bytes, rows, cols, dst_f16); break;
        default:                return VEGA_ERR_UNSUPPORTED;
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_dequant_soa_q8_0_to_f16(const int8_t* qs, const uint16_t* d, int64_t rows, int64_t cols,
                                          uint16_t* dst_f16, hipStream_t stream) noexcept {
    if (rows <= 0 || cols <= 0) return VEGA_OK;
    if (!qs || !d || !dst_f16 || (cols % 32) != 0) return VEGA_ERR_INVALID_ARG;
    const int64_t total_vec4 = (rows * cols) >> 2;
    dequant_soa_q8_0_to_f16_kernel<<<static_cast<unsigned>((total_vec4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(qs), d, total_vec4, reinterpret_cast<uint2*>(dst_f16));
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_dequant_planar_q6k_to_f16(const VegaPlanarQ6KView& view, uint16_t* dst_f16,
                                            hipStream_t stream) noexcept {
    if (view.n_out == 0u || view.n_in == 0u) return VEGA_OK;
    if (!view.ql || !view.qh || !view.scales || !view.d || !dst_f16 ||
        (view.n_in & 255u) != 0u || (reinterpret_cast<uintptr_t>(dst_f16) & 7u) != 0u) {
        return VEGA_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<unsigned>(((view.n_in >> 2) + 255u) / 256u), view.n_out);
    dequant_planar_q6k_to_f16_kernel<<<grid, 256, 0, stream>>>(view, reinterpret_cast<uint2*>(dst_f16));
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */
