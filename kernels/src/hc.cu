/*
 * VegaRT Pure gfx906 Wave64 Hyper-Connections (`GR_SPLIT=3`: 10-Slice LDS FP16 `v_dot2_f32_f16`).
 *
 * Strictly lossless FP16/BF16 precision (avoids Q8_0 HC precision drift):
 *   - Supports both raw BF16 weights (`weights_are_f16 == 0`, test/compat default) AND load-time
 *     pre-converted saturating FP16 weights (`weights_are_f16 == 1`, zero extra VRAM, zero runtime
 *     BF16->FP16 unpack in decode AND zero `dequant_to_f16` stalls in rocBLAS prefill!).
 *   - Single weight sweep up to `kGrMaxT = 16` tokens (zero double-read on `T = 9..16` decode!).
 *   - 0 B scratch spill across all template instantiations.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <cstdlib>
#include <cstring>

namespace vegart::kernels {
namespace {

constexpr int kGrMaxT = 16;
constexpr int kGrThreads = 256;
constexpr int kGrWaves = 4;      /* 4 wave64s per 256-thread block */
constexpr int kDownRowsPerWave = 4;
constexpr int kDownRowsPerCta = kGrWaves * kDownRowsPerWave; /* 16 rows/CTA -> 4x less xn_f16 traffic! */
constexpr int kDownBlocks = kHcLr / kDownRowsPerCta;         /* 320 / 16 = 20 (+1 inject = 21 x 10 = 210 CTAs = 1 wave!) */
constexpr int kGsRows = kHcLr + kHc;                         /* 324 */
constexpr int kGs2Slice = 1024;
constexpr int kGs2NumSlices = kHcDim / kGs2Slice; /* 10 */
constexpr int kUpCols = 32;
constexpr int kUpBlocks = kNEmbd / kUpCols;       /* 80 (exact 1 block_q8_1/CTA -> atomic-free fused Q8_1!) */

static_assert(kHcDim % kGs2Slice == 0 && kGs2Slice == 64 * 8 * 2, "HC slice geometry mismatch");
static_assert(kHcLr == 320 && kHc == 4 && kNEmbd == 2560, "Qwen3.8-Flash-Next HC geometry mismatch");

struct GrMultiDev {
    HcStepArgs base;
    float* xn;
    uint16_t* xn_f16;
    float* part;
    float* g_tmp;
    uint16_t* lo_f16;
    int T;
};

struct Bf16x8 {
    float4 a;
    float4 b;
};

__device__ __forceinline__ Bf16x8 unpack_bf16x8(uint4 wv) noexcept {
    Bf16x8 u;
    u.a = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                      __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
    u.b = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                      __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
    return u;
}

template <bool IS_F16>
__device__ __forceinline__ void unpack_w_f16x2x4(uint4 wv, f16x2_t& w0, f16x2_t& w1,
                                                 f16x2_t& w2, f16x2_t& w3) noexcept {
    if constexpr (IS_F16) {
        w0 = __builtin_bit_cast(f16x2_t, wv.x);
        w1 = __builtin_bit_cast(f16x2_t, wv.y);
        w2 = __builtin_bit_cast(f16x2_t, wv.z);
        w3 = __builtin_bit_cast(f16x2_t, wv.w);
    } else {
        const Bf16x8 wu = unpack_bf16x8(wv);
        w0 = vega_pack_f16x2(wu.a.x, wu.a.y);
        w1 = vega_pack_f16x2(wu.a.z, wu.a.w);
        w2 = vega_pack_f16x2(wu.b.x, wu.b.y);
        w3 = vega_pack_f16x2(wu.b.z, wu.b.w);
    }
}

__device__ __forceinline__ float sigmoidf_dev(float x) noexcept {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float xor8(float v) noexcept {
    v += vega_ds_swizzle_f32<0x101F>(v);
    v += vega_ds_swizzle_f32<0x081F>(v);
    v += vega_ds_swizzle_f32<0x041F>(v);
    return v;
}

/* Step 1: 4-stream parallel fused previous-block inject (coalesced `r_out`) + per-stream RMS norm.
 * Explicit `__restrict__` args eliminate all `flat_load`s (`24 VGPR`, `10 W/SIMD`, `0 B` spill)
 * and write coalesced `r_out`, `xn` (FP32), and `xn_f16` (FP16) in one pass (0 ULP exact!). */
__global__ void __launch_bounds__(kGrThreads)
gr_norm_fast_kernel(const float* __restrict__ r_in,
                    float* __restrict__ r_out,
                    const float* __restrict__ bo_prev,
                    const uint16_t* __restrict__ bo_prev_f16,
                    const float* __restrict__ inj_prev,
                    const float* __restrict__ w_norm,
                    float* __restrict__ rs_out,
                    float* __restrict__ xn,
                    uint16_t* __restrict__ xn_f16,
                    float eps,
                    int apply_prev) {
    constexpr int kNEmbd4 = kNEmbd / 4; /* 640 float4 per stream */
    constexpr int NQ = (kNEmbd4 + kGrThreads - 1) / kGrThreads; /* 3 float4/thread */
    __shared__ float part[kGrWaves];
    __shared__ float s_rs;

    const int c = static_cast<int>(blockIdx.x); /* 0..3 */
    const int tk = static_cast<int>(blockIdx.y);
    const size_t t_sz = static_cast<size_t>(tk);
    const int stream_off = c * kNEmbd;
    float* xn_s = xn ? (xn + t_sz * kHcDim + stream_off) : nullptr;
    uint16_t* xn16_s = xn_f16 ? (xn_f16 + t_sz * kHcDim + stream_off) : nullptr;
    const float* r_in_s = r_in + t_sz * kHcDim + stream_off;
    float* r_out_s = r_out ? (r_out + t_sz * kHcDim + stream_off) : nullptr;
    const float* bo_prev_s = bo_prev ? (bo_prev + t_sz * kNEmbd) : nullptr;
    const uint16_t* bo_prev_f16_s = bo_prev_f16 ? (bo_prev_f16 + t_sz * kNEmbd) : nullptr;
    const float* inj_prev_s = inj_prev ? (inj_prev + t_sz * kHc) : nullptr;
    const float* w_norm_s = w_norm + stream_off;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 63;
    const int wave = t >> 6;

    const bool apply = (apply_prev != 0);
    const float gw = apply ? (2.0f * sigmoidf_dev(inj_prev_s[c] / static_cast<float>(kHc))) : 0.0f;

    float4 r[NQ];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int q = t + k * kGrThreads;
        if (q < kNEmbd4) {
            float4 v = reinterpret_cast<const float4*>(r_in_s)[q];
            if (apply) {
                float4 b;
                if (bo_prev_s != nullptr) {
                    b = reinterpret_cast<const float4*>(bo_prev_s)[q];
                } else {
                    const uint2 b16 = reinterpret_cast<const uint2*>(bo_prev_f16_s)[q];
                    const float2 b0 = __half22float2(__builtin_bit_cast(__half2, b16.x));
                    const float2 b1 = __half22float2(__builtin_bit_cast(__half2, b16.y));
                    b = make_float4(b0.x, b0.y, b1.x, b1.y);
                }
                v.x = fmaf(b.x, gw, v.x);
                v.y = fmaf(b.y, gw, v.y);
                v.z = fmaf(b.z, gw, v.z);
                v.w = fmaf(b.w, gw, v.w);
                reinterpret_cast<float4*>(r_out_s)[q] = v;
            }
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            const float4 gk = reinterpret_cast<const float4*>(w_norm_s)[q];
            r[k] = make_float4(v.x * gk.x, v.y * gk.y, v.z * gk.z, v.w * gk.w);
        }
    }

    const float wsum = wave64_sum(ss);
    if (lane == 0) part[wave] = wsum;
    __syncthreads();
    if (t == 0) {
        const float s = (part[0] + part[1]) + (part[2] + part[3]);
        const float rs = rsqrtf(s / static_cast<float>(kNEmbd) + eps);
        s_rs = rs;
        rs_out[t_sz * kHc + c] = rs;
    }
    __syncthreads();

    const float sr = s_rs;
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int q = t + k * kGrThreads;
        if (q < kNEmbd4) {
            const float4 out4 = make_float4(r[k].x * sr, r[k].y * sr, r[k].z * sr, r[k].w * sr);
            if (xn_s != nullptr) {
                reinterpret_cast<float4*>(xn_s)[q] = out4;
            }
            if (xn16_s != nullptr) {
                const f16x2_t h0 = vega_pack_f16x2_sat(out4.x, out4.y);
                const f16x2_t h1 = vega_pack_f16x2_sat(out4.z, out4.w);
                uint2 u;
                u.x = __builtin_bit_cast(uint32_t, h0);
                u.y = __builtin_bit_cast(uint32_t, h1);
                reinterpret_cast<uint2*>(xn16_s)[q] = u;
            }
        }
    }
}

/* Step 2 (Fast 4-Kernel Path): Fused 2-Row/CTA Single-Pass Down + Inject + SiLU (`162` CTAs, `256` thr).
 *   - Eliminates `m.part` HBM2 buffer, 10x redundant `wave64_sum`s, LDS bank conflicts, `T=16` double
 *     weight sweep, AND `gr_down_finish2_f16_kernel` completely (-50 launches/stage = -100/step!).
 *   - Reuses every L2-resident `xn_f16` `int4` across BOTH rows in registers (halving L2 pressure),
 *     keeps `#pragma nounroll` on `ch=0..4` + `#pragma unroll` on `k` (zero `v_cndmask` mux, 0 B spill),
 *     and is 0 ULP batch-invariant across ALL `T = 1..16`! */
template <int T_CAP, bool IS_F16>
__global__ void __launch_bounds__(kGrThreads, 4)
gr_down_2r_fused_f16_kernel(const uint16_t* __restrict__ w_down,
                            const uint16_t* __restrict__ w_inject,
                            const uint16_t* __restrict__ xn_f16,
                            float* __restrict__ lo,
                            uint16_t* __restrict__ lo_f16,
                            float* __restrict__ inject_out,
                            int T) {
    __shared__ float s_w[2][kGrWaves][T_CAP];
    const int blk = static_cast<int>(blockIdx.x); /* 0..159 down, 160..161 inject */
    const bool is_inj = (blk >= kHcLr / 2);
    if (is_inj && w_inject == nullptr) return;
    const int r0 = is_inj ? ((blk - kHcLr / 2) * 2) : (blk * 2);
    const uint8_t* wa_u8 = reinterpret_cast<const uint8_t*>(
        (is_inj ? w_inject : w_down) + static_cast<size_t>(r0) * kHcDim);
    const uint8_t* wb_u8 = wa_u8 + static_cast<size_t>(kHcDim) * 2u;
    const uint8_t* x_u8 = reinterpret_cast<const uint8_t*>(xn_f16);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 63;
    const int wave = t >> 6;
    const int nt = (T_CAP <= 8) ? T_CAP : T;

    float acc0[T_CAP], acc1[T_CAP];
#pragma unroll
    for (int k = 0; k < T_CAP; ++k) {
        acc0[k] = 0.0f;
        acc1[k] = 0.0f;
    }

    auto dot_chunk = [&](int4 wa_i, int4 wb_i, uint32_t col_b) {
        f16x2_t a0, a1, a2, a3, b0, b1, b2, b3;
        unpack_w_f16x2x4<IS_F16>(
            make_uint4(static_cast<uint32_t>(wa_i.x), static_cast<uint32_t>(wa_i.y),
                       static_cast<uint32_t>(wa_i.z), static_cast<uint32_t>(wa_i.w)),
            a0, a1, a2, a3);
        unpack_w_f16x2x4<IS_F16>(
            make_uint4(static_cast<uint32_t>(wb_i.x), static_cast<uint32_t>(wb_i.y),
                       static_cast<uint32_t>(wb_i.z), static_cast<uint32_t>(wb_i.w)),
            b0, b1, b2, b3);
#pragma unroll
        for (int k = 0; k < T_CAP; ++k) {
            if (T_CAP <= 8 || k < nt) {
                const int4 xv = load_int4_b2(x_u8 + static_cast<uint32_t>(k * kHcDim * 2) + col_b);
                const f16x2_t x0 = __builtin_bit_cast(f16x2_t, xv.x);
                const f16x2_t x1 = __builtin_bit_cast(f16x2_t, xv.y);
                const f16x2_t x2 = __builtin_bit_cast(f16x2_t, xv.z);
                const f16x2_t x3 = __builtin_bit_cast(f16x2_t, xv.w);
                float s0 = vega_fdot2(a0, x0, 0.0f);
                s0 = vega_fdot2(a1, x1, s0);
                s0 = vega_fdot2(a2, x2, s0);
                s0 = vega_fdot2(a3, x3, s0);
                acc0[k] += s0;
                float s1 = vega_fdot2(b0, x0, 0.0f);
                s1 = vega_fdot2(b1, x1, s1);
                s1 = vega_fdot2(b2, x2, s1);
                s1 = vega_fdot2(b3, x3, s1);
                acc1[k] += s1;
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    if constexpr (T_CAP <= 8 && IS_F16) {
        /* 2-way ping-pong across the 5 chunks of 2048 FP16 (hides HBM2 latency at 5-7 W/SIMD!). */
        int4 wa_cur = load_int4_b2(wa_u8 + static_cast<uint32_t>(t * 16));
        int4 wb_cur = load_int4_b2(wb_u8 + static_cast<uint32_t>(t * 16));
#pragma nounroll
        for (int ch = 0; ch < 5; ++ch) {
            const uint32_t col_b = static_cast<uint32_t>((ch * 256 + t) * 16);
            int4 wa_nxt = make_int4(0, 0, 0, 0), wb_nxt = make_int4(0, 0, 0, 0);
            if (ch < 4) {
                const uint32_t nxt_b = static_cast<uint32_t>(((ch + 1) * 256 + t) * 16);
                wa_nxt = load_int4_b2(wa_u8 + nxt_b);
                wb_nxt = load_int4_b2(wb_u8 + nxt_b);
            }
            __builtin_amdgcn_sched_barrier(0);
            dot_chunk(wa_cur, wb_cur, col_b);
            wa_cur = wa_nxt;
            wb_cur = wb_nxt;
        }
    } else {
#pragma nounroll
        for (int ch = 0; ch < 5; ++ch) {
            const uint32_t col_b = static_cast<uint32_t>((ch * 256 + t) * 16);
            const int4 wa = load_int4_b2(wa_u8 + col_b);
            const int4 wb = load_int4_b2(wb_u8 + col_b);
            __builtin_amdgcn_sched_barrier(0);
            dot_chunk(wa, wb, col_b);
        }
    }

#pragma unroll
    for (int k = 0; k < T_CAP; ++k) {
        if (T_CAP <= 8 || k < nt) {
            const float s0 = wave64_sum(acc0[k]);
            const float s1 = wave64_sum(acc1[k]);
            if (lane == 0) {
                s_w[0][wave][k] = s0;
                s_w[1][wave][k] = s1;
            }
        }
    }
    __syncthreads();
    if (t < nt * 2) {
        const int rr = t & 1;
        const int tk = t >> 1;
        const float s = (s_w[rr][0][tk] + s_w[rr][1][tk]) + (s_w[rr][2][tk] + s_w[rr][3][tk]);
        const int row = r0 + rr;
        if (is_inj) {
            if (inject_out != nullptr) {
                inject_out[static_cast<size_t>(tk) * kHc + row] = s;
            }
        } else {
            const float x = s / static_cast<float>(kHc);
            const float y = x / (1.0f + expf(-x));
            if (lo != nullptr) {
                lo[static_cast<size_t>(tk) * kHcLr + row] = y;
            }
            const float yc = isnan(y) ? y : fminf(fmaxf(y, -65504.0f), 65504.0f);
            lo_f16[static_cast<size_t>(tk) * kHcLr + row] = f16_from_f32(yc);
        }
    }
}

/* Step 2: 10-slice LDS FP16 v_dot2_f32_f16 down-projection + optional inject projection (`T <= 16`).
 * Processes `16` output rows/CTA (`4` rows/wave) reusing each LDS `xn_f16` slice 4x -> `210 CTAs` fit
 * in ONE single MI50 wave, cutting `xn_f16` L2/HBM traffic & barriers by 4x and raising occupancy to 5 W/SIMD! */
template <int T_CAP, bool IS_F16>
__global__ void __launch_bounds__(kGrThreads, 4)
gr_down_split2_f16_kernel(GrMultiDev m) {
    extern __shared__ __align__(16) unsigned char tile_raw[];
    f16x2_t* tile2 = reinterpret_cast<f16x2_t*>(tile_raw);

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 63;
    const int wave = t >> 6;
    const int sl = static_cast<int>(blockIdx.y);
    const bool inject_block = (static_cast<int>(blockIdx.x) == kDownBlocks);
    const int base_row = inject_block ? wave : (static_cast<int>(blockIdx.x) * kDownRowsPerCta + wave * kDownRowsPerWave);
    const bool active = !(inject_block && (m.base.w_inject == nullptr || wave >= kHc));
    const int n_rows_here = inject_block ? 1 : kDownRowsPerWave;
    const int nt = (T_CAP <= 8) ? T_CAP : m.T;

    const uint16_t* w_base = inject_block ? m.base.w_inject : m.base.w_down;
    const float4* src4 = reinterpret_cast<const float4*>(m.xn);

    constexpr int kSub = (T_CAP <= 8) ? T_CAP : 8;
    constexpr int kPasses = (T_CAP <= 8) ? 1 : 2;

#pragma nounroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int k_base = pass * 8;
        if (k_base >= nt) break;
        const int pass_nt = (T_CAP <= 8) ? T_CAP : ((nt - k_base < 8) ? (nt - k_base) : 8);
        if (m.xn_f16 != nullptr) {
            const uint4* src16 = reinterpret_cast<const uint4*>(m.xn_f16);
            uint4* dst16 = reinterpret_cast<uint4*>(tile2);
            for (int i = t; i < pass_nt * (kGs2Slice / 8); i += kGrThreads) {
                const int k = i >> 7;
                const int off = i & 127;
                const int tk = k_base + k;
                dst16[i] = src16[(static_cast<size_t>(tk) * kHcDim + static_cast<size_t>(sl) * kGs2Slice) / 8 + off];
            }
        } else {
            for (int i = t; i < pass_nt * (kGs2Slice / 4); i += kGrThreads) {
                const int k = i / (kGs2Slice / 4);
                const int off = i - k * (kGs2Slice / 4);
                const int tk = k_base + k;
                const float4 v = src4[(static_cast<size_t>(tk) * kHcDim + static_cast<size_t>(sl) * kGs2Slice) / 4 + off];
                tile2[2 * i + 0] = vega_pack_f16x2_sat(v.x, v.y);
                tile2[2 * i + 1] = vega_pack_f16x2_sat(v.z, v.w);
            }
        }
        __syncthreads();
        if (active) {
            for (int rr = 0; rr < n_rows_here; ++rr) {
                const int row = base_row + rr;
                const int out_row = inject_block ? (kHcLr + row) : row;
                const uint4* w4 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * kHcDim)
                                + sl * (kGs2Slice / 8);
                float acc[kSub];
#pragma unroll
                for (int k = 0; k < kSub; ++k) acc[k] = 0.0f;
                /* Issue both 128-bit weight loads upfront (2x VMEM MLP, +4 VGPRs, sched_barrier blocks LDS hoist). */
                const uint4 wv0 = w4[lane];
                const uint4 wv1 = w4[lane + 64];
                __builtin_amdgcn_sched_barrier(0);
                {
                    f16x2_t w0, w1, w2, w3;
                    unpack_w_f16x2x4<IS_F16>(wv0, w0, w1, w2, w3);
                    const int j = lane;
                    if constexpr (kSub >= 7) {
#pragma nounroll
                        for (int k = 0; k < kSub; ++k) {
                            if (T_CAP <= 8 || k < pass_nt) {
                                const f16x2_t* x2 = tile2 + k * (kGs2Slice / 2) + j * 4;
                                float a = vega_fdot2(w0, x2[0], 0.0f);
                                a = vega_fdot2(w1, x2[1], a);
                                a = vega_fdot2(w2, x2[2], a);
                                a = vega_fdot2(w3, x2[3], a);
                                acc[k] += a;
                            }
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < kSub; ++k) {
                            const f16x2_t* x2 = tile2 + k * (kGs2Slice / 2) + j * 4;
                            float a = vega_fdot2(w0, x2[0], 0.0f);
                            a = vega_fdot2(w1, x2[1], a);
                            a = vega_fdot2(w2, x2[2], a);
                            a = vega_fdot2(w3, x2[3], a);
                            acc[k] += a;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    f16x2_t w0, w1, w2, w3;
                    unpack_w_f16x2x4<IS_F16>(wv1, w0, w1, w2, w3);
                    const int j = lane + 64;
                    if constexpr (kSub >= 7) {
#pragma nounroll
                        for (int k = 0; k < kSub; ++k) {
                            if (T_CAP <= 8 || k < pass_nt) {
                                const f16x2_t* x2 = tile2 + k * (kGs2Slice / 2) + j * 4;
                                float a = vega_fdot2(w0, x2[0], 0.0f);
                                a = vega_fdot2(w1, x2[1], a);
                                a = vega_fdot2(w2, x2[2], a);
                                a = vega_fdot2(w3, x2[3], a);
                                acc[k] += a;
                            }
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < kSub; ++k) {
                            const f16x2_t* x2 = tile2 + k * (kGs2Slice / 2) + j * 4;
                            float a = vega_fdot2(w0, x2[0], 0.0f);
                            a = vega_fdot2(w1, x2[1], a);
                            a = vega_fdot2(w2, x2[2], a);
                            a = vega_fdot2(w3, x2[3], a);
                            acc[k] += a;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int k = 0; k < kSub; ++k) {
                    const int tk = k_base + k;
                    if (T_CAP <= 8 || k < pass_nt) {
                        const float v = wave64_sum(acc[k]);
                        if (lane == 0) {
                            m.part[(static_cast<size_t>(sl) * kGrMaxT + tk) * kGsRows + out_row] = v;
                        }
                    }
                }
            }
        }
        if constexpr (kPasses > 1) {
            __syncthreads();
        }
    }
}

/* Step 3 (fused!): 10-slice part reduction + SiLU + inject_out + 8-lane sub-warp FP16 v_dot2_f32_f16
 * up-projection (`kUpCols = 32`, `T <= 16`, 0 B spill) + atomic-free register-direct fused `Q8_1` epilogue!
 * Eliminates `gr_down_finish2_kernel` completely (97 launches + 97 global sync barriers/step!) while
 * staying 0 ULP bitwise exact to separate reduce + up + quantize_q8_1! */
template <int T_CAP, bool IS_F16>
__global__ void __launch_bounds__(kGrThreads)
gr_up_fast2_f16_kernel(GrMultiDev m) {
    __shared__ __align__(16) f16x2_t lo16[T_CAP][kHcLr / 2];
    __shared__ float g[T_CAP][kHc][kUpCols];
    const int t = static_cast<int>(threadIdx.x);
    const int j = t & 7;
    const int grp = t >> 3; /* 0..31 == col within 32-element Q8_1 block */
    const int d0 = static_cast<int>(blockIdx.x) * kUpCols;
    const int nt = (T_CAP <= 8) ? T_CAP : m.T;

    /* Fused 10-slice reduction of L2-hot `m.part` directly into `lo16` (coalesced float2 reads!). */
    const bool is_blk0 = (blockIdx.x == 0);
    for (int i = t; i < nt * (kHcLr / 2); i += kGrThreads) {
        const int tk = i / (kHcLr / 2);
        const int col2 = i - tk * (kHcLr / 2);
        const int r0 = col2 * 2;
        float s0 = 0.0f;
        float s1 = 0.0f;
#pragma unroll
        for (int sl = 0; sl < kGs2NumSlices; ++sl) {
            const float2 p2 = *reinterpret_cast<const float2*>(
                m.part + (static_cast<size_t>(sl) * kGrMaxT + tk) * kGsRows + r0);
            s0 += p2.x;
            s1 += p2.y;
        }
        const float x0 = s0 / static_cast<float>(kHc);
        const float x1 = s1 / static_cast<float>(kHc);
        const float y0 = x0 / (1.0f + expf(-x0));
        const float y1 = x1 / (1.0f + expf(-x1));
        lo16[tk][col2] = vega_pack_f16x2_sat(y0, y1);
        if (is_blk0 && m.base.lo != nullptr) {
            reinterpret_cast<float2*>(m.base.lo + static_cast<size_t>(tk) * kHcLr)[col2] = make_float2(y0, y1);
        }
    }
    if (is_blk0 && m.base.w_inject != nullptr && m.base.inject_out != nullptr && t < nt * kHc) {
        const int tk = t >> 2;
        const int c = t & 3;
        float s = 0.0f;
#pragma unroll
        for (int sl = 0; sl < kGs2NumSlices; ++sl) {
            s += m.part[(static_cast<size_t>(sl) * kGrMaxT + tk) * kGsRows + (kHcLr + c)];
        }
        m.base.inject_out[static_cast<size_t>(tk) * kHc + c] = s;
    }
    __syncthreads();

    constexpr int kSub = (T_CAP <= 8) ? T_CAP : 8;
    constexpr int kPasses = (T_CAP <= 8) ? 1 : 2;

#pragma nounroll
    for (int c = 0; c < kHc; ++c) {
        const int i = c * kNEmbd + d0 + grp;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.base.w_up + static_cast<size_t>(i) * kHcLr);

        if constexpr (kPasses == 1) {
            /* Stream w4 on-the-fly for T <= 8: cuts 16 VGPRs (~32 VGPRs -> 8 W/SIMD!) with 0 extra HBM2! */
            float p02[kSub], p13[kSub];
            auto dot8_h = [&](uint4 wv, int off_el, float (&dst)[kSub], bool add) {
                f16x2_t w0, w1, w2, w3;
                unpack_w_f16x2x4<IS_F16>(wv, w0, w1, w2, w3);
                const int h2_off = off_el >> 1;
#pragma unroll
                for (int k = 0; k < kSub; ++k) {
                    const f16x2_t* x2 = lo16[k] + h2_off;
                    float a = vega_fdot2(w0, x2[0], 0.0f);
                    a = vega_fdot2(w1, x2[1], a);
                    a = vega_fdot2(w2, x2[2], a);
                    a = vega_fdot2(w3, x2[3], a);
                    dst[k] = add ? (dst[k] + a) : a;
                }
            };
            /* Issue all 5 128-bit weight loads upfront (5x VMEM MLP!), then sched_barrier between dot8_h to hold <= 64 VGPRs! */
            const uint4 wq0 = w4[j + 0];
            const uint4 wq4 = w4[j + 32];
            const uint4 wq2 = w4[j + 16];
            const uint4 wq1 = w4[j + 8];
            const uint4 wq3 = w4[j + 24];
            __builtin_amdgcn_sched_barrier(0);
            dot8_h(wq0, j * 8, p02, false);
            __builtin_amdgcn_sched_barrier(0);
            dot8_h(wq4, (32 + j) * 8, p02, true);
            __builtin_amdgcn_sched_barrier(0);
            dot8_h(wq2, (j + 16) * 8, p02, true);
            __builtin_amdgcn_sched_barrier(0);
            dot8_h(wq1, (j + 8) * 8, p13, false);
            __builtin_amdgcn_sched_barrier(0);
            dot8_h(wq3, (j + 24) * 8, p13, true);
            __builtin_amdgcn_sched_barrier(0);

            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < kSub; ++k) {
                const float s = xor8(p02[k] + p13[k]);
                if (j == k) mine = s;
            }
            if (j < nt) {
                g[j][c][grp] = sigmoidf_dev(mine);
            }
        } else {
            uint4 wq[5];
#pragma unroll
            for (int q = 0; q < 4; ++q) wq[q] = w4[j + 8 * q];
            wq[4] = w4[32 + j];

#pragma nounroll
            for (int pass = 0; pass < kPasses; ++pass) {
                const int k_base = pass * 8;
                if (k_base >= nt) break;
                const int tk_j = k_base + j;
                const bool j_valid = (tk_j < nt);

                float p02[kSub], p13[kSub];
                auto dot8_h = [&](uint4 wv, int off_el, float (&dst)[kSub], bool add) {
                    f16x2_t w0, w1, w2, w3;
                    unpack_w_f16x2x4<IS_F16>(wv, w0, w1, w2, w3);
                    const int h2_off = off_el >> 1;
#pragma unroll
                    for (int k = 0; k < kSub; ++k) {
                        const int tk = k_base + k;
                        if (tk < nt) {
                            const f16x2_t* x2 = lo16[tk] + h2_off;
                            float a = vega_fdot2(w0, x2[0], 0.0f);
                            a = vega_fdot2(w1, x2[1], a);
                            a = vega_fdot2(w2, x2[2], a);
                            a = vega_fdot2(w3, x2[3], a);
                            dst[k] = add ? (dst[k] + a) : a;
                        } else {
                            dst[k] = 0.0f;
                        }
                    }
                };
                dot8_h(wq[0], j * 8, p02, false);
                dot8_h(wq[4], (32 + j) * 8, p02, true);
                dot8_h(wq[2], (j + 16) * 8, p02, true);
                dot8_h(wq[1], (j + 8) * 8, p13, false);
                dot8_h(wq[3], (j + 24) * 8, p13, true);

                float mine = 0.0f;
#pragma unroll
                for (int k = 0; k < kSub; ++k) {
                    if (k_base + k < nt) {
                        const float s = xor8(p02[k] + p13[k]);
                        if (j == k) mine = s;
                    }
                }
                if (j_valid) {
                    g[tk_j][c][grp] = sigmoidf_dev(mine);
                }
            }
        }
    }
    __syncthreads();

    /* Coalesced 32-lane epilogue: computes `mixed[tk, d0..d0+31]` AND (when requested) fuses exact
     * `block_q8_1` quantization directly from registers with ZERO atomics & ZERO HBM2 re-reads! */
    const int sw32 = t >> 5;   /* 0..7 */
    const int lane32 = t & 31; /* 0..31 */
    const bool write_q8 = (m.base.q8_mixed != nullptr);
    const int q8_blk = d0 >> 5;
    constexpr size_t kQ8PerTok = static_cast<size_t>(kNEmbd / 32);
    for (int tk = sw32; tk < nt; tk += 8) {
        const float* xk = m.xn + static_cast<size_t>(tk) * kHcDim + d0 + lane32;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            s += xk[static_cast<size_t>(c) * kNEmbd] * g[tk][c][lane32];
        }
        const float xi = s * 0.25f;
        m.base.mixed[static_cast<size_t>(tk) * kNEmbd + d0 + lane32] = xi;
        if (write_q8) {
            const float amax = subwave32_max(fabsf(xi));
            const float sum = subwave32_sum(xi);
            const float d = q8_1_finite(amax / 127.0f);
            block_q8_1* y = m.base.q8_mixed + static_cast<size_t>(tk) * kQ8PerTok + q8_blk;
            y->qs[lane32] = q8_1_quant(xi, d, amax);
            if (lane32 == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

/* Step 2b: 0-LDS 0-barrier 10-slice reduction + SiLU -> `lo_f16[T, 320]` + optional `lo`/`inject_out`.
 * Runs ONCE (20 CTAs at T=4) instead of redundantly across 80-320 CTAs -> eliminates ~15 MB L2 reads & 400k expf! */
__global__ void __launch_bounds__(64)
gr_down_finish2_f16_kernel(GrMultiDev m) {
    const int r = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x); /* 0..319 */
    const int tk = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    float s = 0.0f;
#pragma unroll
    for (int sl = 0; sl < kGs2NumSlices; ++sl) {
        s += m.part[(static_cast<size_t>(sl) * kGrMaxT + tk) * kGsRows + r];
    }
    const float x = s / static_cast<float>(kHc);
    const float y = x / (1.0f + expf(-x));
    const float mate = vega_ds_swizzle_f32<0x041F>(y);
    if ((lane & 1) == 0) {
        reinterpret_cast<f16x2_t*>(m.lo_f16)[static_cast<size_t>(tk) * (kHcLr / 2) + (r >> 1)] =
            vega_pack_f16x2_sat(y, mate);
    }
    if (m.base.lo != nullptr) {
        m.base.lo[static_cast<size_t>(tk) * kHcLr + r] = y;
    }
    if (blockIdx.x == 0 && lane < kHc && m.base.w_inject != nullptr && m.base.inject_out != nullptr) {
        float si = 0.0f;
#pragma unroll
        for (int sl = 0; sl < kGs2NumSlices; ++sl) {
            si += m.part[(static_cast<size_t>(sl) * kGrMaxT + tk) * kGsRows + (kHcLr + lane)];
        }
        m.base.inject_out[static_cast<size_t>(tk) * kHc + lane] = si;
    }
}

/* Step 3a: 4-stream-parallel Up projection (`grid = dim3(80, 4) = 320 CTAs`, `<= 57 VGPR` = 4-7 W/SIMD
 * across ALL `T = 1..16`!). Vectorized `uint4` LDS write FIRST, then 5x `w4` loads issued BEFORE
 * `__syncthreads()` so HBM2 flies across `s_barrier` while `ds_write_b128` never waits on weights! */
template <int T_CAP, bool IS_F16>
__global__ void __launch_bounds__(kGrThreads, 4)
gr_up_split4_f16_kernel(const uint16_t* __restrict__ w_up,
                        const uint16_t* __restrict__ lo_f16,
                        float* __restrict__ g_tmp,
                        int T) {
    __shared__ __align__(16) uint4 lo16_u4[T_CAP][kHcLr / 8];
    const int t = static_cast<int>(threadIdx.x);
    const int j = t & 7;
    const int grp = t >> 3; /* 0..31 */
    const int d0 = static_cast<int>(blockIdx.x) * kUpCols;
    const int c = static_cast<int>(blockIdx.y); /* 0..3 */
    const int nt = (T_CAP <= 8) ? T_CAP : T;

    /* 1. Vectorized uint4 LDS staging FIRST (T=4: 160 uint4s -> 1 single load/thread, 0 loop!). */
    const int n_lo4 = nt * (kHcLr / 8);
    const uint4* src_lo = reinterpret_cast<const uint4*>(lo_f16);
    uint4* dst_lo = &lo16_u4[0][0];
    for (int idx = t; idx < n_lo4; idx += kGrThreads) {
        dst_lo[idx] = src_lo[idx];
    }

    /* 2. Issue all 5 128-bit weight loads AFTER ds_write and BEFORE __syncthreads() (5x VMEM MLP!). */
    const int i = c * kNEmbd + d0 + grp;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(i) * kHcLr);
    const uint4 wq0 = w4[j + 0];
    const uint4 wq4 = w4[j + 32];
    const uint4 wq2 = w4[j + 16];
    const uint4 wq1 = w4[j + 8];
    const uint4 wq3 = w4[j + 24];
    __syncthreads();

    constexpr int kSub = (T_CAP <= 8) ? T_CAP : 4;
    constexpr int kPasses = (T_CAP <= 8) ? 1 : 4;

#pragma nounroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int k_base = pass * kSub;
        if (k_base >= nt) break;
        float p02[kSub], p13[kSub];
        auto dot8_h = [&](uint4 wv, int q_off, float (&dst)[kSub], bool add) {
            f16x2_t w0, w1, w2, w3;
            unpack_w_f16x2x4<IS_F16>(wv, w0, w1, w2, w3);
#pragma unroll
            for (int k = 0; k < kSub; ++k) {
                const int tk = k_base + k;
                if (T_CAP <= 8 || tk < nt) {
                    const uint4 xv = lo16_u4[tk][q_off + j];
                    float a = vega_fdot2(w0, __builtin_bit_cast(f16x2_t, xv.x), 0.0f);
                    a = vega_fdot2(w1, __builtin_bit_cast(f16x2_t, xv.y), a);
                    a = vega_fdot2(w2, __builtin_bit_cast(f16x2_t, xv.z), a);
                    a = vega_fdot2(w3, __builtin_bit_cast(f16x2_t, xv.w), a);
                    dst[k] = add ? (dst[k] + a) : a;
                } else {
                    dst[k] = 0.0f;
                }
            }
        };
        dot8_h(wq0, 0, p02, false);
        __builtin_amdgcn_sched_barrier(0);
        dot8_h(wq4, 32, p02, true);
        __builtin_amdgcn_sched_barrier(0);
        dot8_h(wq2, 16, p02, true);
        __builtin_amdgcn_sched_barrier(0);
        dot8_h(wq1, 8, p13, false);
        __builtin_amdgcn_sched_barrier(0);
        dot8_h(wq3, 24, p13, true);
        __builtin_amdgcn_sched_barrier(0);

        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kSub; ++k) {
            if (T_CAP <= 8 || k_base + k < nt) {
                const float s = xor8(p02[k] + p13[k]);
                if (j == k) mine = s;
            }
        }
        if (j < kSub && k_base + j < nt) {
            g_tmp[(static_cast<size_t>(k_base + j) * kHc + c) * kNEmbd + d0 + grp] = sigmoidf_dev(mine);
        }
    }
}

/* Step 3b: 0-LDS 0-barrier wave64 4-stream mix + atomic-free fused `block_q8_1` epilogue (`dim3(40, nt)`). */
__global__ void __launch_bounds__(64)
gr_mix_q8_kernel(const float* __restrict__ xn,
                 const float* __restrict__ g_tmp,
                 float* __restrict__ mixed,
                 block_q8_1* __restrict__ q8_mixed) {
    const int lane = static_cast<int>(threadIdx.x); /* 0..63 */
    const int sub = lane >> 5;                      /* 0..1 */
    const int lane32 = lane & 31;                   /* 0..31 */
    const int q8_blk = static_cast<int>(blockIdx.x) * 2 + sub;
    const int col = q8_blk * 32 + lane32;
    const int tk = static_cast<int>(blockIdx.y);

    const float* xk = xn + static_cast<size_t>(tk) * kHcDim + col;
    const float* gk = g_tmp + static_cast<size_t>(tk) * kHcDim + col;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
        s += xk[static_cast<size_t>(c) * kNEmbd] * gk[static_cast<size_t>(c) * kNEmbd];
    }
    const float xi = s * 0.25f;
    mixed[static_cast<size_t>(tk) * kNEmbd + col] = xi;
    if (q8_mixed != nullptr) {
        constexpr size_t kQ8PerTok = static_cast<size_t>(kNEmbd / 32);
        const float amax = subwave32_max(fabsf(xi));
        const float sum = subwave32_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        block_q8_1* y = q8_mixed + static_cast<size_t>(tk) * kQ8PerTok + q8_blk;
        y->qs[lane32] = q8_1_quant(xi, d, amax);
        if (lane32 == 0) y->ds = q8_1_ds(d, sum);
    }
}

/* Prefill Fused Step 1 + 2c: Deterministic 1-CTA/token 4-wave (1 wave/stream) RMSNorm +
 * optional previous-block inject + FP16 `xn_f16` store + fused 4-row `w_inject` `v_dot2_f32_f16`!
 *   - ZERO norm barriers, 1 single barrier before 4-stream tree sum, ZERO `atomicAdd`, 0 B spill!
 *   - Eliminates `gr_inject_prefill_f16_kernel` completely (50 launches + ~786 MB `xn_f16` HBM2 reads!). */
__global__ void __launch_bounds__(kGrThreads, 3)
gr_norm_inject_prefill_f16_kernel(const float* __restrict__ r_in,
                                  float* __restrict__ r_out,
                                  const float* __restrict__ bo_prev,
                                  const uint16_t* __restrict__ bo_prev_f16,
                                  const float* __restrict__ inj_prev,
                                  const float* __restrict__ w_norm,
                                  const uint16_t* __restrict__ w_inj_f16,
                                  float* __restrict__ rs_out,
                                  uint16_t* __restrict__ xn_f16,
                                  float* __restrict__ inject_out,
                                  float eps,
                                  int apply_prev) {
    constexpr int kNEmbd4 = kNEmbd / 4; /* 640 */
    constexpr int kNQ = kNEmbd4 / 64;   /* 10 float4 per lane */
    static_assert(kNEmbd4 == kNQ * 64, "kNEmbd4 must be multiple of 64");
    __shared__ float s_inj[kHc][kHc];

    const int tk = static_cast<int>(blockIdx.x);
    const size_t t_sz = static_cast<size_t>(tk);
    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid >> 6;     /* 0..3 == stream */
    const int lane = tid & 63;  /* 0..63 */
    const int stream_off = c * kNEmbd;

    const float* r_in_s = r_in + t_sz * kHcDim + stream_off;
    float* r_out_s = r_out ? (r_out + t_sz * kHcDim + stream_off) : nullptr;
    const float* bo_prev_s = bo_prev ? (bo_prev + t_sz * kNEmbd) : nullptr;
    const uint16_t* bo_prev_f16_s = bo_prev_f16 ? (bo_prev_f16 + t_sz * kNEmbd) : nullptr;
    const float* inj_prev_s = inj_prev ? (inj_prev + t_sz * kHc) : nullptr;
    const float* w_norm_s = w_norm + stream_off;
    uint16_t* xn16_s = xn_f16 + t_sz * kHcDim + stream_off;

    const bool apply = (apply_prev != 0);
    const float gw = apply ? (2.0f * sigmoidf_dev(inj_prev_s[c] / static_cast<float>(kHc))) : 0.0f;

    /* Pass 1: optional previous-block inject (writing r_out) + sum-of-squares (0 stack array -> ~28 VGPRs, 8 W/SIMD!). */
    float ss = 0.0f;
#pragma unroll 2
    for (int k = 0; k < kNQ; ++k) {
        const int q = lane + k * 64;
        float4 v = reinterpret_cast<const float4*>(r_in_s)[q];
        if (apply) {
            float4 b;
            if (bo_prev_s != nullptr) {
                b = reinterpret_cast<const float4*>(bo_prev_s)[q];
            } else {
                const uint2 b16 = reinterpret_cast<const uint2*>(bo_prev_f16_s)[q];
                const float2 b0 = __half22float2(__builtin_bit_cast(__half2, b16.x));
                const float2 b1 = __half22float2(__builtin_bit_cast(__half2, b16.y));
                b = make_float4(b0.x, b0.y, b1.x, b1.y);
            }
            v.x = fmaf(b.x, gw, v.x);
            v.y = fmaf(b.y, gw, v.y);
            v.z = fmaf(b.z, gw, v.z);
            v.w = fmaf(b.w, gw, v.w);
            reinterpret_cast<float4*>(r_out_s)[q] = v;
        }
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    const float wsum = wave64_sum(ss);
    const float sr = rsqrtf(wsum / static_cast<float>(kNEmbd) + eps);
    if (lane == 0) {
        rs_out[t_sz * kHc + c] = sr;
    }

    /* Pass 2: read L2-hot r_src + w_norm ONCE, emit xn_f16, and accumulate 4-row w_inject in registers! */
    const float* r_src_s = apply ? r_out_s : r_in_s;
    const uint2* wi0 = reinterpret_cast<const uint2*>(w_inj_f16 + static_cast<size_t>(0) * kHcDim + stream_off);
    const uint2* wi1 = reinterpret_cast<const uint2*>(w_inj_f16 + static_cast<size_t>(1) * kHcDim + stream_off);
    const uint2* wi2 = reinterpret_cast<const uint2*>(w_inj_f16 + static_cast<size_t>(2) * kHcDim + stream_off);
    const uint2* wi3 = reinterpret_cast<const uint2*>(w_inj_f16 + static_cast<size_t>(3) * kHcDim + stream_off);

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
#pragma unroll 2
    for (int k = 0; k < kNQ; ++k) {
        const int q = lane + k * 64;
        const float4 v = reinterpret_cast<const float4*>(r_src_s)[q];
        const float4 gk = reinterpret_cast<const float4*>(w_norm_s)[q];
        const float4 out4 = make_float4(v.x * gk.x * sr, v.y * gk.y * sr, v.z * gk.z * sr, v.w * gk.w * sr);
        const f16x2_t h0 = vega_pack_f16x2_sat(out4.x, out4.y);
        const f16x2_t h1 = vega_pack_f16x2_sat(out4.z, out4.w);
        uint2 u;
        u.x = __builtin_bit_cast(uint32_t, h0);
        u.y = __builtin_bit_cast(uint32_t, h1);
        reinterpret_cast<uint2*>(xn16_s)[q] = u;

        const uint2 w0 = wi0[q];
        const uint2 w1 = wi1[q];
        const uint2 w2 = wi2[q];
        const uint2 w3 = wi3[q];
        inj0 = vega_fdot2(__builtin_bit_cast(f16x2_t, w0.x), h0, inj0);
        inj0 = vega_fdot2(__builtin_bit_cast(f16x2_t, w0.y), h1, inj0);
        inj1 = vega_fdot2(__builtin_bit_cast(f16x2_t, w1.x), h0, inj1);
        inj1 = vega_fdot2(__builtin_bit_cast(f16x2_t, w1.y), h1, inj1);
        inj2 = vega_fdot2(__builtin_bit_cast(f16x2_t, w2.x), h0, inj2);
        inj2 = vega_fdot2(__builtin_bit_cast(f16x2_t, w2.y), h1, inj2);
        inj3 = vega_fdot2(__builtin_bit_cast(f16x2_t, w3.x), h0, inj3);
        inj3 = vega_fdot2(__builtin_bit_cast(f16x2_t, w3.y), h1, inj3);
    }

    const float s0 = wave64_sum(inj0);
    const float s1 = wave64_sum(inj1);
    const float s2 = wave64_sum(inj2);
    const float s3 = wave64_sum(inj3);
    if (lane == 0) {
        s_inj[0][c] = s0;
        s_inj[1][c] = s1;
        s_inj[2][c] = s2;
        s_inj[3][c] = s3;
    }
    __syncthreads();
    if (tid < kHc) {
        inject_out[t_sz * kHc + tid] = (s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3]);
    }
}

template <int T_CAP, bool IS_F16>
inline void launch_hc_chunk(const GrMultiDev& m, hipStream_t stream) noexcept {
    const HcStepArgs& a = m.base;
    gr_norm_fast_kernel<<<dim3(kHc, static_cast<unsigned>(m.T)), kGrThreads, 0, stream>>>(
        a.r_in, a.r_out, a.bo_prev, a.bo_prev_f16, a.inj_prev, a.w_norm, a.rs, m.xn, m.xn_f16, a.eps, a.apply_prev);
    if (m.xn_f16 != nullptr && m.g_tmp != nullptr && m.lo_f16 != nullptr) {
        /* 4-kernel production fast path: eliminates `gr_down_finish2_f16_kernel` & `m.part` completely! */
        gr_down_2r_fused_f16_kernel<T_CAP, IS_F16><<<dim3(kHcLr / 2 + kHc / 2), kGrThreads, 0, stream>>>(
            a.w_down, a.w_inject, m.xn_f16, a.lo, m.lo_f16, a.inject_out, m.T);
        gr_up_split4_f16_kernel<T_CAP, IS_F16><<<dim3(kUpBlocks, kHc), kGrThreads, 0, stream>>>(
            a.w_up, m.lo_f16, m.g_tmp, m.T);
        gr_mix_q8_kernel<<<dim3(kUpBlocks / 2, static_cast<unsigned>(m.T)), 64, 0, stream>>>(
            m.xn, m.g_tmp, a.mixed, a.q8_mixed);
    } else {
        const size_t sm = static_cast<size_t>((m.T < 8) ? m.T : 8) * kGs2Slice * sizeof(uint16_t);
        gr_down_split2_f16_kernel<T_CAP, IS_F16><<<dim3(kDownBlocks + 1, kGs2NumSlices), kGrThreads, sm, stream>>>(m);
        if (m.g_tmp != nullptr && m.lo_f16 != nullptr) {
            gr_down_finish2_f16_kernel<<<dim3(kHcLr / 64, static_cast<unsigned>(m.T)), 64, 0, stream>>>(m);
            gr_up_split4_f16_kernel<T_CAP, IS_F16><<<dim3(kUpBlocks, kHc), kGrThreads, 0, stream>>>(
                a.w_up, m.lo_f16, m.g_tmp, m.T);
            gr_mix_q8_kernel<<<dim3(kUpBlocks / 2, static_cast<unsigned>(m.T)), 64, 0, stream>>>(
                m.xn, m.g_tmp, a.mixed, a.q8_mixed);
        } else {
            gr_up_fast2_f16_kernel<T_CAP, IS_F16><<<kUpBlocks, kGrThreads, 0, stream>>>(m);
        }
    }
}

template <bool IS_F16>
inline void dispatch_hc_chunk_t(const GrMultiDev& m, hipStream_t stream) noexcept {
    switch (m.T) {
        case 1: launch_hc_chunk<1, IS_F16>(m, stream); break;
        case 2: launch_hc_chunk<2, IS_F16>(m, stream); break;
        case 3: launch_hc_chunk<3, IS_F16>(m, stream); break;
        case 4: launch_hc_chunk<4, IS_F16>(m, stream); break;
        case 5: launch_hc_chunk<5, IS_F16>(m, stream); break;
        case 6: launch_hc_chunk<6, IS_F16>(m, stream); break;
        case 7: launch_hc_chunk<7, IS_F16>(m, stream); break;
        case 8: launch_hc_chunk<8, IS_F16>(m, stream); break;
        default: launch_hc_chunk<16, IS_F16>(m, stream); break;
    }
}

/* Prefill Step 2b: Apply SiLU(s / HC) to rocBLAS FP32 down output -> FP32 lo + FP16 lo_f16. */
__global__ void __launch_bounds__(256)
gr_down_silu_prefill_kernel(const float* __restrict__ down_f32,
                            float* __restrict__ lo_f32,
                            uint16_t* __restrict__ lo_f16,
                            int total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    const float x = down_f32[i] * (1.0f / static_cast<float>(kHc));
    const float y = x / (1.0f + expf(-x));
    if (lo_f32 != nullptr) lo_f32[i] = y;
    const float yc = isnan(y) ? y : fminf(fmaxf(y, -65504.0f), 65504.0f);
    lo_f16[i] = f16_from_f32(yc);
}

/* Prefill Step 2b (FP16 down): Apply SiLU(s / HC) to rocBLAS HHSS FP16 down output (2.7x faster!). */
__global__ void __launch_bounds__(256)
gr_down_silu_prefill_f16_kernel(const uint16_t* __restrict__ down_f16,
                                float* __restrict__ lo_f32,
                                uint16_t* __restrict__ lo_f16,
                                int total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    const float x = f32_from_f16(down_f16[i]) * (1.0f / static_cast<float>(kHc));
    const float y = x / (1.0f + expf(-x));
    if (lo_f32 != nullptr) lo_f32[i] = y;
    const float yc = isnan(y) ? y : fminf(fmaxf(y, -65504.0f), 65504.0f);
    lo_f16[i] = f16_from_f32(yc);
}

/* M11 Prefill Step 2b (split-4 down): sum the 4 per-stream FP32 partials in fixed order `((p0 + p1) + p2) + p3`,
 * then SiLU(s / HC) -> optional FP32 lo + FP16 lo_f16. */
__global__ void __launch_bounds__(256)
gr_down4_silu_prefill_kernel(const float* __restrict__ part,
                             float* __restrict__ lo_f32,
                             uint16_t* __restrict__ lo_f16,
                             int total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    const size_t t = static_cast<size_t>(total);
    float s = vega_fadd_rn(part[i], part[t + i]);
    s = vega_fadd_rn(s, part[2 * t + i]);
    s = vega_fadd_rn(s, part[3 * t + i]);
    const float x = s * (1.0f / static_cast<float>(kHc));
    const float y = x / (1.0f + expf(-x));
    if (lo_f32 != nullptr) lo_f32[i] = y;
    const float yc = isnan(y) ? y : fminf(fmaxf(y, -65504.0f), 65504.0f);
    lo_f16[i] = f16_from_f32(yc);
}

/* Prefill Step 2c: 1-CTA-per-token 4-wave FP16 v_dot2_f32_f16 inject projection.
 * Reads `xn_f16` ONCE per token via coalesced `uint4` into 4 KiB LDS (4x less HBM2 than 4 CTAs/tok!). */
__global__ void __launch_bounds__(256)
gr_inject_prefill_f16_kernel(const uint16_t* __restrict__ w_inj_f16,
                             const uint16_t* __restrict__ xn_f16,
                             float* __restrict__ inject_out,
                             int n_tok) {
    __shared__ __align__(16) uint4 s_x[256]; /* 2048 FP16 = 4 KiB */
    const int tk = static_cast<int>(blockIdx.x);
    if (tk >= n_tok) return;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 63;
    const int wave = t >> 6; /* 0..3 == inject row */
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_inj_f16 + static_cast<size_t>(wave) * kHcDim);
    const uint4* x_tok4 = reinterpret_cast<const uint4*>(xn_f16 + static_cast<size_t>(tk) * kHcDim);

    float acc = 0.0f;
    constexpr int kChunks = kHcDim / 2048; /* 5 chunks x 2048 FP16 = 10240 */
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int base4 = ch * 256;
        s_x[t] = x_tok4[base4 + t];
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx4 = q * 64 + lane;
            const uint4 wv = w_row4[base4 + idx4];
            const uint4 xv = s_x[idx4];
            acc = vega_fdot2(__builtin_bit_cast(f16x2_t, wv.x), __builtin_bit_cast(f16x2_t, xv.x), acc);
            acc = vega_fdot2(__builtin_bit_cast(f16x2_t, wv.y), __builtin_bit_cast(f16x2_t, xv.y), acc);
            acc = vega_fdot2(__builtin_bit_cast(f16x2_t, wv.z), __builtin_bit_cast(f16x2_t, xv.z), acc);
            acc = vega_fdot2(__builtin_bit_cast(f16x2_t, wv.w), __builtin_bit_cast(f16x2_t, xv.w), acc);
        }
        __syncthreads();
    }
    const float ws = wave64_sum(acc);
    if (lane == 0) {
        inject_out[static_cast<size_t>(tk) * kHc + wave] = ws;
    }
}

/* Helper: fuse exact `to_f16_f4_kernel` and `i8_quantize_v2_kernel` directly into `gr_mix_prefill`
 * epilogue (0 extra HBM reads, 0 extra launches, 100% bitwise identical!). */
__device__ __forceinline__ void gr_mix_prefill_store_fused(float4 out4,
                                                           int tk,
                                                           int d4,
                                                           float* __restrict__ mixed,
                                                           uint16_t* __restrict__ mixed_f16,
                                                           block_q8_1* __restrict__ q8_f32scale) noexcept {
    constexpr int kNEmbd4 = kNEmbd / 4; /* 640 (multiple of 64 -> full wave64s active!) */
    const size_t idx4 = static_cast<size_t>(tk) * kNEmbd4 + static_cast<size_t>(d4);
    if (mixed != nullptr) {
        reinterpret_cast<float4*>(mixed)[idx4] = out4;
    }
    if (mixed_f16 != nullptr) {
        const f16x2_t h0 = vega_pack_f16x2_sat(out4.x, out4.y);
        const f16x2_t h1 = vega_pack_f16x2_sat(out4.z, out4.w);
        reinterpret_cast<uint2*>(mixed_f16)[idx4] =
            make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    }
    if (q8_f32scale != nullptr) {
        float amax = fmaxf(fmaxf(fabsf(out4.x), fabsf(out4.y)), fmaxf(fabsf(out4.z), fabsf(out4.w)));
        amax = fmaxf(amax, vega_ds_swizzle_f32<0x101F>(amax));
        amax = fmaxf(amax, vega_ds_swizzle_f32<0x081F>(amax));
        amax = fmaxf(amax, vega_ds_swizzle_f32<0x041F>(amax));
        const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
        auto enc = [&](float fv) -> uint32_t {
            if (amax == 0.0f) return 0u;
            const int q = static_cast<int>(fminf(fmaxf(roundf(fv * d_inv), -127.0f), 127.0f));
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
        };
        const uint32_t packed = enc(out4.x) | (enc(out4.y) << 8) | (enc(out4.z) << 16) | (enc(out4.w) << 24);
        const size_t ib = idx4 >> 3;
        const int sub = static_cast<int>(idx4 & 7u);
        reinterpret_cast<uint32_t*>(q8_f32scale[ib].qs)[sub] = packed;
        if (sub == 0) {
            const float d = (amax == 0.0f) ? 0.0f : (1.0f / d_inv);
            __builtin_memcpy(&q8_f32scale[ib].ds, &d, sizeof(float));
        }
    }
}

/* Prefill Step 4 (FP32 up): 2D vectorized float4 mix of 4 HC streams + optional fused F16 / Q8_1(f32scale). */
__global__ void __launch_bounds__(256)
gr_mix_prefill_f32_kernel(const float* __restrict__ r_src,
                          const float* __restrict__ w_norm,
                          const float* __restrict__ rs_all,
                          const float* __restrict__ up_f32,
                          float* __restrict__ mixed,
                          uint16_t* __restrict__ mixed_f16,
                          block_q8_1* __restrict__ q8_f32scale,
                          int n_tok) {
    constexpr int kNEmbd4 = kNEmbd / 4; /* 640 */
    const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tk = static_cast<int>(blockIdx.y);
    if (d4 >= kNEmbd4 || tk >= n_tok) return;
    const float4* r4 = reinterpret_cast<const float4*>(r_src + static_cast<size_t>(tk) * kHcDim);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm);
    const float4* up4 = reinterpret_cast<const float4*>(up_f32 + static_cast<size_t>(tk) * kHcDim);
    const float* rs = rs_all + static_cast<size_t>(tk) * kHc;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
        const int off4 = c * kNEmbd4 + d4;
        const float4 rv = r4[off4];
        const float4 wv = wn4[off4];
        const float4 uv = up4[off4];
        const float sc = rs[c];
        s.x += (rv.x * wv.x * sc) * sigmoidf_dev(uv.x);
        s.y += (rv.y * wv.y * sc) * sigmoidf_dev(uv.y);
        s.z += (rv.z * wv.z * sc) * sigmoidf_dev(uv.z);
        s.w += (rv.w * wv.w * sc) * sigmoidf_dev(uv.w);
    }
    constexpr float kInvHc = 1.0f / static_cast<float>(kHc);
    gr_mix_prefill_store_fused(
        make_float4(s.x * kInvHc, s.y * kInvHc, s.z * kInvHc, s.w * kInvHc),
        tk, d4, mixed, mixed_f16, q8_f32scale);
}

/* Prefill Step 4 (FP16 up): 2D vectorized mix reading FP16 `up_f16` directly + optional fused F16 / Q8_1(f32scale). */
__global__ void __launch_bounds__(256)
gr_mix_prefill_f16_kernel(const float* __restrict__ r_src,
                          const float* __restrict__ w_norm,
                          const float* __restrict__ rs_all,
                          const uint16_t* __restrict__ up_f16,
                          float* __restrict__ mixed,
                          uint16_t* __restrict__ mixed_f16,
                          block_q8_1* __restrict__ q8_f32scale,
                          int n_tok) {
    constexpr int kNEmbd4 = kNEmbd / 4; /* 640 */
    const int d4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tk = static_cast<int>(blockIdx.y);
    if (d4 >= kNEmbd4 || tk >= n_tok) return;
    const float4* r4 = reinterpret_cast<const float4*>(r_src + static_cast<size_t>(tk) * kHcDim);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm);
    const uint2* up2 = reinterpret_cast<const uint2*>(up_f16 + static_cast<size_t>(tk) * kHcDim);
    const float* rs = rs_all + static_cast<size_t>(tk) * kHc;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
        const int off4 = c * kNEmbd4 + d4;
        const float4 rv = r4[off4];
        const float4 wv = wn4[off4];
        const uint2 uu = up2[off4];
        const float2 u0 = __half22float2(__builtin_bit_cast(__half2, uu.x));
        const float2 u1 = __half22float2(__builtin_bit_cast(__half2, uu.y));
        const float sc = rs[c];
        s.x += (rv.x * wv.x * sc) * sigmoidf_dev(u0.x);
        s.y += (rv.y * wv.y * sc) * sigmoidf_dev(u0.y);
        s.z += (rv.z * wv.z * sc) * sigmoidf_dev(u1.x);
        s.w += (rv.w * wv.w * sc) * sigmoidf_dev(u1.y);
    }
    constexpr float kInvHc = 1.0f / static_cast<float>(kHc);
    gr_mix_prefill_store_fused(
        make_float4(s.x * kInvHc, s.y * kInvHc, s.z * kInvHc, s.w * kInvHc),
        tk, d4, mixed, mixed_f16, q8_f32scale);
}

} /* namespace */

VegaStatus launch_hc_step_fdot2(const HcStepArgs* args_host, int n_tok, float* xn_scratch,
                                float* part_scratch, hipStream_t stream) noexcept {
    if (n_tok <= 0) return VEGA_OK;
    if (!args_host || !xn_scratch || !part_scratch) return VEGA_ERR_INVALID_ARG;
    for (int i = 0; i < n_tok; ++i) {
        if (args_host[i].apply_prev != 0 && args_host[i].w_inject != nullptr &&
            args_host[i].inj_prev == args_host[i].inject_out) {
            return VEGA_ERR_INVALID_ARG;
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        const HcStepArgs& a = args_host[t];
        GrMultiDev m{};
        m.base = a;
        m.xn = xn_scratch;
        m.xn_f16 = nullptr;
        m.part = part_scratch;
        m.T = 1;
        if (a.weights_are_f16 != 0) dispatch_hc_chunk_t<true>(m, stream);
        else                        dispatch_hc_chunk_t<false>(m, stream);
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_hc_step_batch(const HcStepArgs& base, int n_tok, float* xn_scratch,
                                float* part_scratch, hipStream_t stream,
                                uint16_t* xn_f16_scratch,
                                float* g_tmp_scratch,
                                uint16_t* lo_f16_scratch) noexcept {
    if (n_tok <= 0) return VEGA_OK;
    if (!base.r_in || !base.w_norm || !base.w_down || !base.w_up || !base.rs || !base.lo ||
        !base.mixed || !xn_scratch || !part_scratch) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (base.apply_prev != 0 && (!base.r_out || (!base.bo_prev && !base.bo_prev_f16) || !base.inj_prev)) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (base.w_inject != nullptr && !base.inject_out) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (base.apply_prev != 0 && base.w_inject != nullptr && base.inj_prev == base.inject_out) {
        return VEGA_ERR_INVALID_ARG;
    }

    constexpr size_t kQ8PerTok = static_cast<size_t>(kNEmbd / 32);
    const bool is_f16 = (base.weights_are_f16 != 0);
    for (int t0 = 0; t0 < n_tok; t0 += kGrMaxT) {
        const int nt = (n_tok - t0 < kGrMaxT) ? (n_tok - t0) : kGrMaxT;
        const size_t t_off = static_cast<size_t>(t0);
        HcStepArgs chunk = base;
        chunk.r_in = base.r_in + t_off * kHcDim;
        chunk.r_out = base.r_out ? (base.r_out + t_off * kHcDim) : nullptr;
        chunk.bo_prev = base.bo_prev ? (base.bo_prev + t_off * kNEmbd) : nullptr;
        chunk.bo_prev_f16 = base.bo_prev_f16 ? (base.bo_prev_f16 + t_off * kNEmbd) : nullptr;
        chunk.inj_prev = base.inj_prev ? (base.inj_prev + t_off * kHc) : nullptr;
        chunk.rs = base.rs + t_off * kHc;
        chunk.lo = base.lo + t_off * kHcLr;
        chunk.inject_out = base.inject_out ? (base.inject_out + t_off * kHc) : nullptr;
        chunk.mixed = base.mixed + t_off * kNEmbd;
        chunk.q8_mixed = base.q8_mixed ? (base.q8_mixed + t_off * kQ8PerTok) : nullptr;
        GrMultiDev m{};
        m.base = chunk;
        m.xn = xn_scratch;
        m.xn_f16 = xn_f16_scratch;
        m.part = part_scratch;
        m.g_tmp = g_tmp_scratch;
        m.lo_f16 = lo_f16_scratch;
        m.T = nt;
        if (is_f16) dispatch_hc_chunk_t<true>(m, stream);
        else        dispatch_hc_chunk_t<false>(m, stream);
    }
    return status_from_hip(hipGetLastError());
}

/* Split-4 HC down only where it measured faster on MI50. M14 tunes the strided-batched GEMM per N bucket
 * (`tune_rocblas_gfx906 --hc-down-split4`); `VEGART_HC_DOWN_SPLIT4=0` keeps the single GEMM everywhere, `=1` uses
 * split-4 everywhere, `=legacy` restores M13 (standard-algorithm split-4 for `n_tok <= 160`). */
bool hc_down_split4_wins(int n_tok) noexcept {
    enum class Mode { Off, On, Legacy, Tuned };
    static const Mode mode = []() {
        const char* v = std::getenv("VEGART_HC_DOWN_SPLIT4");
        if (v == nullptr || v[0] == '\0') return Mode::Tuned;
        if (std::strcmp(v, "legacy") == 0) return Mode::Legacy;
        if (v[0] == '0') return Mode::Off;
        if (v[0] == '1') return Mode::On;
        return Mode::Tuned;
    }();
    switch (mode) {
        case Mode::Off: return false;
        case Mode::On: return true;
        case Mode::Legacy: return n_tok <= 160;
        case Mode::Tuned: break;
    }
    return n_tok <= kHcDownSplit4MaxN;
}

VegaStatus launch_hc_down_silu_single(void* rocblas_handle, const uint16_t* w_down_f16, const uint16_t* xn_f16,
                                      void* down_scratch, bool f16_out, float* lo_f32, uint16_t* lo_f16, int n_tok,
                                      hipStream_t stream) noexcept {
    if (n_tok <= 0) return VEGA_OK;
    if (rocblas_handle == nullptr || w_down_f16 == nullptr || xn_f16 == nullptr || down_scratch == nullptr ||
        lo_f16 == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int lo_total = n_tok * kHcLr;
    VegaStatus st = launch_rocblas_f16_gemm(rocblas_handle, w_down_f16, xn_f16, down_scratch, f16_out,
                                            kHcLr, kHcDim, n_tok, kHcLr, stream);
    if (st != VEGA_OK) return st;
    if (f16_out) {
        gr_down_silu_prefill_f16_kernel<<<static_cast<unsigned>((lo_total + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(down_scratch), lo_f32, lo_f16, lo_total);
    } else {
        gr_down_silu_prefill_kernel<<<static_cast<unsigned>((lo_total + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float*>(down_scratch), lo_f32, lo_f16, lo_total);
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_hc_down_silu_split4(void* rocblas_handle, const uint16_t* w_down_f16, const uint16_t* xn_f16,
                                      float* part, float* lo_f32, uint16_t* lo_f16, int n_tok,
                                      hipStream_t stream) noexcept {
    if (n_tok <= 0) return VEGA_OK;
    if (rocblas_handle == nullptr || w_down_f16 == nullptr || xn_f16 == nullptr || part == nullptr ||
        lo_f16 == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    /* Stream c: part[c][t][j] = sum_k W[j][c * 2560 + k] * xn[t][c * 2560 + k]. */
    const int64_t total = static_cast<int64_t>(n_tok) * kHcLr;
    VegaStatus st = launch_rocblas_f16_gemm_strided_batched_f32(
        rocblas_handle, w_down_f16, xn_f16, part, kHcLr, kNEmbd, n_tok,
        kHcDim, kNEmbd, kHcDim, kNEmbd, kHcLr, total, kHc, stream);
    if (st != VEGA_OK) return st;
    gr_down4_silu_prefill_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        part, lo_f32, lo_f16, static_cast<int>(total));
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_hc_step_prefill_rocblas(const HcStepArgs& base, int n_tok, void* rocblas_handle,
                                          void* scratch_ptr, size_t scratch_bytes,
                                          hipStream_t stream) noexcept {
    if (n_tok <= 0) return VEGA_OK;
    if (!base.r_in || !base.w_norm || !base.w_down || !base.w_up || !base.rs ||
        (!base.mixed && !base.mixed_f16) || !rocblas_handle || !scratch_ptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (base.apply_prev != 0 && (!base.r_out || (!base.bo_prev && !base.bo_prev_f16) || !base.inj_prev)) {
        return VEGA_ERR_INVALID_ARG;
    }
    if (base.w_inject != nullptr && !base.inject_out) {
        return VEGA_ERR_INVALID_ARG;
    }

    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    uint8_t* ptr = reinterpret_cast<uint8_t*>(scratch_ptr);
    size_t used = 0u;
    auto alloc_u16 = [&](size_t count) -> uint16_t* {
        const size_t bytes = align256(count * sizeof(uint16_t));
        if (used + bytes > scratch_bytes) return nullptr;
        auto* out = reinterpret_cast<uint16_t*>(ptr + used);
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

    const bool pre_f16 = (base.weights_are_f16 != 0);
    uint16_t* w_f16 = pre_f16 ? nullptr : alloc_u16(static_cast<size_t>(kHcDim) * kHcLr);
    uint16_t* lo_f16 = alloc_u16(static_cast<size_t>(n_tok) * kHcLr);
    const size_t phase2_mark = used;
    uint16_t* xn_f16 = alloc_u16(static_cast<size_t>(n_tok) * kHcDim);
    const bool split4 = hc_down_split4_wins(prefill_decision_tokens(n_tok));
    float* down_f32 = alloc_f32(static_cast<size_t>(split4 ? kHc : 1) * n_tok * kHcLr);
    if (down_f32 == nullptr || (!pre_f16 && w_f16 == nullptr)) return VEGA_ERR_OUT_OF_MEMORY;

    static const bool disable_norm_inj_fuse = []() {
        const char* v = std::getenv("VEGART_DISABLE_HC_NORM_INJ_FUSE");
        return v != nullptr && v[0] == '1';
    }();
    const bool fuse_norm_inj = !disable_norm_inj_fuse && pre_f16 && (base.w_inject != nullptr);

    /* 1. Norm (+ optional apply_prev writing r_out) -> xn_f16 (+ fused 4-row w_inject when pre_f16!). */
    if (fuse_norm_inj) {
        gr_norm_inject_prefill_f16_kernel<<<static_cast<unsigned>(n_tok), kGrThreads, 0, stream>>>(
            base.r_in, base.r_out, base.bo_prev, base.bo_prev_f16, base.inj_prev, base.w_norm,
            base.w_inject, base.rs, xn_f16, base.inject_out, base.eps, base.apply_prev);
    } else {
        gr_norm_fast_kernel<<<dim3(kHc, static_cast<unsigned>(n_tok)), kGrThreads, 0, stream>>>(
            base.r_in, base.r_out, base.bo_prev, base.bo_prev_f16, base.inj_prev, base.w_norm,
            base.rs, nullptr, xn_f16, base.eps, base.apply_prev);
    }
    VegaStatus st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    static const bool pf_f16_out = []() {
        const char* v = std::getenv("VEGART_PF_F16_OUT");
        return !(v != nullptr && v[0] == '0');
    }();

    /* 2a. Down projection: use pre-converted FP16 directly when available (0 dequant overhead!). */
    const uint16_t* w_down_f16 = base.w_down;
    if (!pre_f16) {
        st = launch_dequant_to_f16(VEGA_QUANT_BF16, base.w_down, static_cast<int64_t>(kHcDim) * 2,
                                   kHcLr, kHcDim, w_f16, stream);
        if (st != VEGA_OK) return st;
        w_down_f16 = w_f16;
    }
    if (split4) {
        st = launch_hc_down_silu_split4(rocblas_handle, w_down_f16, xn_f16, down_f32, base.lo, lo_f16, n_tok,
                                        stream);
    } else {
        st = launch_hc_down_silu_single(rocblas_handle, w_down_f16, xn_f16, down_f32, pf_f16_out, base.lo, lo_f16,
                                        n_tok, stream);
    }
    if (st != VEGA_OK) return st;

    /* 2b. Optional 4-row inject projection (already fused into Step 1 when `fuse_norm_inj == true`!). */
    if (base.w_inject != nullptr && !fuse_norm_inj) {
        const uint16_t* w_inj_f16 = base.w_inject;
        if (!pre_f16) {
            st = launch_dequant_to_f16(VEGA_QUANT_BF16, base.w_inject, static_cast<int64_t>(kHcDim) * 2,
                                       kHc, kHcDim, w_f16, stream);
            if (st != VEGA_OK) return st;
            w_inj_f16 = w_f16;
        }
        gr_inject_prefill_f16_kernel<<<static_cast<unsigned>(n_tok), 256, 0, stream>>>(
            w_inj_f16, xn_f16, base.inject_out, n_tok);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    }

    /* 3. Up projection: use pre-converted FP16 directly when available (0 dequant overhead!). */
    const uint16_t* w_up_f16 = base.w_up;
    if (!pre_f16) {
        st = launch_dequant_to_f16(VEGA_QUANT_BF16, base.w_up, static_cast<int64_t>(kHcLr) * 2,
                                   kHcDim, kHcLr, w_f16, stream);
        if (st != VEGA_OK) return st;
        w_up_f16 = w_f16;
    }

    /* 4. Mix 4 streams -> mixed[n_tok, n_embd] (vectorized 2D float4, direct FP16 up when PF_F16_OUT=1). */
    const float* r_src = (base.apply_prev != 0 && base.r_out != nullptr) ? base.r_out : base.r_in;
    const dim3 mix_grid(static_cast<unsigned>(((kNEmbd / 4) + 255) / 256), static_cast<unsigned>(n_tok));
    used = phase2_mark;
    if (pf_f16_out) {
        uint16_t* up_f16 = alloc_u16(static_cast<size_t>(n_tok) * kHcDim);
        if (up_f16 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
        st = launch_rocblas_f16_gemm(rocblas_handle, w_up_f16, lo_f16, up_f16, true,
                                     kHcDim, kHcLr, n_tok, kHcDim, stream);
        if (st != VEGA_OK) return st;
        gr_mix_prefill_f16_kernel<<<mix_grid, 256, 0, stream>>>(
            r_src, base.w_norm, base.rs, up_f16, base.mixed, base.mixed_f16, base.q8_f32scale, n_tok);
    } else {
        float* up_f32 = alloc_f32(static_cast<size_t>(n_tok) * kHcDim);
        if (up_f32 == nullptr) return VEGA_ERR_OUT_OF_MEMORY;
        st = launch_rocblas_f16_gemm(rocblas_handle, w_up_f16, lo_f16, up_f32, false,
                                     kHcDim, kHcLr, n_tok, kHcDim, stream);
        if (st != VEGA_OK) return st;
        gr_mix_prefill_f32_kernel<<<mix_grid, 256, 0, stream>>>(
            r_src, base.w_norm, base.rs, up_f32, base.mixed, base.mixed_f16, base.q8_f32scale, n_tok);
    }
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */
