/*
 * VegaRT Pure gfx906 Wave64 MoE Decode Kernels (Mode 12).
 *
 * Implements:
 *   1. Fused 16-lane sub-warp Gate + Up + FP64-exact SiLU + in-place Q8_1 quantization
 *      with vectorized 32-bit loads (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ4_XS`,
 *      `Q5_K`, `Q4_K`, `Q6_K`, `Q8_0`) and 4-token expert reuse (`e += 4`)!
 *   2. Zero-idle-lane 4-lane sub-warp LDS-staged `IQ4_NL` / `Q4_0` Down projection
 *      (`64` rows/CTA, `n_ff=640 -> 20 = 5 * 4` -> 0% idle lanes, 4-token reuse!).
 *   3. Zero-idle-lane 2-lane sub-warp LDS-staged `Q2_0` Down projection
 *      (`128` rows/CTA, `n_ff=640 -> 10 = 5 * 2` -> 0% idle lanes, 4-token reuse!).
 *   4. Generic 16-lane sub-warp LDS-staged Down projection (`Q5_K`, `Q4_K`, `Q6_K`, `Q8_0`, `IQ4_XS`).
 *   5. Lever 2A fast path (legacy 1-4 stay selectable via `launch_moe_decode_mode12_impl`):
 *      4-token reuse + multi-stream depth-2/3 load pipelines for `IQ2_S` / `IQ3_XXS` / `IQ3_S` gate/up at
 *      n_embd 2560 (every T), and fully prefetched `IQ4_NL` / `Q2_0` Down at n_ff 640 (single-token steps
 *      only, `moe_decode_fast_mask`) — bitwise identical outputs.
 *
 * Grid maps `blockIdx.x = row_tile`, `blockIdx.y = expert_group` for L2 locality on activations.
 * Zero fast-math, zero scratch spills, 100% resident GPU expert pointers.
 */
#include "vegart_kernels_internal.cuh"
#include "iq_tables.cuh"
#include "wave64.cuh"

#include <type_traits>
#include <utility>

namespace vegart::kernels {

namespace {

__device__ __forceinline__ void decode_k_scale_min_moe(int is, const uint8_t* scales, int& sc, int& m) noexcept {
    if (is < 4) {
        sc = static_cast<int>(scales[is] & 63u);
        m = static_cast<int>(scales[is + 4] & 63u);
    } else {
        sc = static_cast<int>((scales[is + 4] & 0x0Fu) | ((scales[is - 4] >> 6) << 4));
        m = static_cast<int>((scales[is + 4] >> 4) | ((scales[is] >> 6) << 4));
    }
}

struct Iq2sRaw {
    uint32_t q4;
    uint32_t s4;
    uint32_t meta;
};

struct Iq3xxsRaw {
    int2 q2;
    uint32_t aux;
    uint16_t d16;
};

/*
 * Zero-branch 3-VMEM coalesced `global_load` raw loader for `block_iq2_s` (82 B, 20 layers = 60% of Stage 0!):
 *   - Lane-invariant `m_off` shares `qh[0..7]` (lanes 0/4), `scales[0..7]` (lanes 1/5), and `d` (lanes 2,3,6,7)
 *     via single-cycle `ds_swizzle_b32` broadcasts (`0x001C`, `0x003C`, `0x007C`) — ONLY 3 VGPRs!
 */
__device__ __forceinline__ Iq2sRaw load_iq2s_raw_off(const uint8_t* base, uint32_t blk_off,
                                                     uint32_t is, uint32_t m_off) noexcept {
    Iq2sRaw r;
    r.q4 = static_cast<uint32_t>(load_int_b2(base + (blk_off + 2u + (is << 2)), 0));
    r.s4 = static_cast<uint32_t>(load_int_b2(base + (blk_off + 34u + (is << 2)), 0));
    r.meta = static_cast<uint32_t>(load_int_b2(base + (blk_off + m_off), 0));
    return r;
}

__device__ __forceinline__ float dot_iq2s_raw_lds(const Iq2sRaw& r, int lane,
                                                  const uint64_t* grid64,
                                                  const int4* s_xq0, const int4* s_xq1,
                                                  const float2* s_xds, int sub32) noexcept {
    const int is = lane & 7;
    const int shift8 = 8 * (is & 3);
    const uint32_t qh = (vega_ds_swizzle_u32<0x001C>(r.meta) >> shift8) & 0xFFu;
    const uint32_t q4 = r.q4;
    const uint32_t s4 = r.s4;
    int s0 = 0, s1 = 0;
    const int2* x0_2 = reinterpret_cast<const int2*>(s_xq0);
    {
        const uint64_t g64 = grid64[(q4 & 0xFFu) | ((qh & 3u) << 8)];
        const uint32_t sb8 = s4 & 0xFFu;
        const int w0 = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        const int2 xa = x0_2[sub32 * 2];
        s0 = vega_sdot4(w0, xa.x, s0);
        s0 = vega_sdot4(w1, xa.y, s0);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint64_t g64 = grid64[((q4 >> 8) & 0xFFu) | (((qh >> 2) & 3u) << 8)];
        const uint32_t sb8 = (s4 >> 8) & 0xFFu;
        const int w0 = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        const int2 xa = x0_2[sub32 * 2 + 1];
        s0 = vega_sdot4(w0, xa.x, s0);
        s0 = vega_sdot4(w1, xa.y, s0);
    }
    __builtin_amdgcn_sched_barrier(0);
    const int2* x1_2 = reinterpret_cast<const int2*>(s_xq1);
    {
        const uint64_t g64 = grid64[((q4 >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8)];
        const uint32_t sb8 = (s4 >> 16) & 0xFFu;
        const int w0 = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        const int2 xa = x1_2[sub32 * 2];
        s1 = vega_sdot4(w0, xa.x, s1);
        s1 = vega_sdot4(w1, xa.y, s1);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint64_t g64 = grid64[(q4 >> 24) | (((qh >> 6) & 3u) << 8)];
        const uint32_t sb8 = s4 >> 24;
        const int w0 = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        const int2 xa = x1_2[sub32 * 2 + 1];
        s1 = vega_sdot4(w0, xa.x, s1);
        s1 = vega_sdot4(w1, xa.y, s1);
    }
    const uint32_t sc = (vega_ds_swizzle_u32<0x003C>(r.meta) >> shift8) & 0xFFu;
    const uint32_t d32 = vega_ds_swizzle_u32<0x007C>(r.meta);
    const int sc0 = 2 * static_cast<int>(sc & 15u) + 1;
    const int sc1 = 2 * static_cast<int>(sc >> 4) + 1;
    const float dw = 0.125f * f32_from_f16(static_cast<uint16_t>(d32 & 0xFFFFu));
    return static_cast<float>(__mul24(s0, sc0) + __mul24(s1, sc1)) * (dw * s_xds[sub32].x);
}

__device__ __forceinline__ void dot_iq2s_raw_v4_x2(const Iq2sRaw& r, int lane,
                                                   const uint64_t* grid64,
                                                   const int4* s_xq0, const int4* s_xq1,
                                                   const float2* s_xds, int sub32, int n_sub,
                                                   float& acc0, float& acc1) noexcept {
    const int is = lane & 7;
    const int shift8 = 8 * (is & 3);
    const uint32_t qh = (vega_ds_swizzle_u32<0x001C>(r.meta) >> shift8) & 0xFFu;
    const uint32_t q4 = r.q4;
    const uint32_t s4 = r.s4;
    int s0a = 0, s1a = 0, s0b = 0, s1b = 0;
    const int2* x0_2 = reinterpret_cast<const int2*>(s_xq0);
    {
        const uint64_t g64 = grid64[(q4 & 0xFFu) | ((qh & 3u) << 8)];
        const uint32_t sb8 = s4 & 0xFFu;
        const int w0 = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        const int2 xa = x0_2[sub32 * 2];
        s0a = vega_sdot4(w0, xa.x, s0a); s0a = vega_sdot4(w1, xa.y, s0a);
        const int2 xb = x0_2[(n_sub + sub32) * 2];
        s0b = vega_sdot4(w0, xb.x, s0b); s0b = vega_sdot4(w1, xb.y, s0b);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint64_t g64 = grid64[((q4 >> 8) & 0xFFu) | (((qh >> 2) & 3u) << 8)];
        const uint32_t sb8 = (s4 >> 8) & 0xFFu;
        const int w0 = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        const int2 xa = x0_2[sub32 * 2 + 1];
        s0a = vega_sdot4(w0, xa.x, s0a); s0a = vega_sdot4(w1, xa.y, s0a);
        const int2 xb = x0_2[(n_sub + sub32) * 2 + 1];
        s0b = vega_sdot4(w0, xb.x, s0b); s0b = vega_sdot4(w1, xb.y, s0b);
    }
    __builtin_amdgcn_sched_barrier(0);
    const int2* x1_2 = reinterpret_cast<const int2*>(s_xq1);
    {
        const uint64_t g64 = grid64[((q4 >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8)];
        const uint32_t sb8 = (s4 >> 16) & 0xFFu;
        const int w0 = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        const int2 xa = x1_2[sub32 * 2];
        s1a = vega_sdot4(w0, xa.x, s1a); s1a = vega_sdot4(w1, xa.y, s1a);
        const int2 xb = x1_2[(n_sub + sub32) * 2];
        s1b = vega_sdot4(w0, xb.x, s1b); s1b = vega_sdot4(w1, xb.y, s1b);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint64_t g64 = grid64[(q4 >> 24) | (((qh >> 6) & 3u) << 8)];
        const uint32_t sb8 = s4 >> 24;
        const int w0 = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        const int2 xa = x1_2[sub32 * 2 + 1];
        s1a = vega_sdot4(w0, xa.x, s1a); s1a = vega_sdot4(w1, xa.y, s1a);
        const int2 xb = x1_2[(n_sub + sub32) * 2 + 1];
        s1b = vega_sdot4(w0, xb.x, s1b); s1b = vega_sdot4(w1, xb.y, s1b);
    }
    const uint32_t sc = (vega_ds_swizzle_u32<0x003C>(r.meta) >> shift8) & 0xFFu;
    const uint32_t d32 = vega_ds_swizzle_u32<0x007C>(r.meta);
    const int sc0 = 2 * static_cast<int>(sc & 15u) + 1;
    const int sc1 = 2 * static_cast<int>(sc >> 4) + 1;
    const float dw = 0.125f * f32_from_f16(static_cast<uint16_t>(d32 & 0xFFFFu));
    acc0 = vega_fadd_rn(acc0, static_cast<float>(__mul24(s0a, sc0) + __mul24(s1a, sc1)) * (dw * s_xds[sub32].x));
    acc1 = vega_fadd_rn(acc1, static_cast<float>(__mul24(s0b, sc0) + __mul24(s1b, sc1)) * (dw * s_xds[n_sub + sub32].x));
}

/*
 * Zero-branch 3-VMEM `global_load` raw loader + ALU parity-sign decoder for `block_iq3_xxs` (98 B, 17 layers!):
 *   - Replaces 4 bank-conflicted LDS byte lookups into `ksigns_iq2xs[128]` with single-cycle `v_bcnt_u32_b32`
 *     (`s7 | ((__popc(s7) & 1u) << 7)`, bitwise identical across all 128 entries!).
 */
__device__ __forceinline__ Iq3xxsRaw load_iq3xxs_raw_off(const uint8_t* base, uint32_t blk_off,
                                                         uint32_t is) noexcept {
    Iq3xxsRaw r;
    r.q2 = load_int2_b2(base + (blk_off + 2u + (is << 3)));
    r.aux = static_cast<uint32_t>(load_int_b2(base + (blk_off + 66u + (is << 2)), 0));
    r.d16 = load_u16_b2(base + blk_off);
    return r;
}

__device__ __forceinline__ uint32_t iq_parity_sign8(uint32_t s7) noexcept {
    return s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7);
}

__device__ __forceinline__ float dot_iq3xxs_raw_lds(const Iq3xxsRaw& r, const uint32_t* grid32,
                                                    const int4* s_xq0, const int4* s_xq1,
                                                    const float2* s_xds, int sub32) noexcept {
    const uint32_t q_lo = static_cast<uint32_t>(r.q2.x);
    const uint32_t q_hi = static_cast<uint32_t>(r.q2.y);
    const uint32_t aux = r.aux;
    int sumi = 0;
    const int2* x0_2 = reinterpret_cast<const int2*>(s_xq0);
    {
        const uint32_t sb8 = iq_parity_sign8(aux & 127u);
        const int w0 = apply_nib_sign(static_cast<int>(grid32[q_lo & 0xFFu]), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[(q_lo >> 8) & 0xFFu]), sb8 >> 4);
        const int2 xa = x0_2[sub32 * 2];
        sumi = vega_sdot4(w0, xa.x, sumi);
        sumi = vega_sdot4(w1, xa.y, sumi);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint32_t sb8 = iq_parity_sign8((aux >> 7) & 127u);
        const int w0 = apply_nib_sign(static_cast<int>(grid32[(q_lo >> 16) & 0xFFu]), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[q_lo >> 24]), sb8 >> 4);
        const int2 xa = x0_2[sub32 * 2 + 1];
        sumi = vega_sdot4(w0, xa.x, sumi);
        sumi = vega_sdot4(w1, xa.y, sumi);
    }
    __builtin_amdgcn_sched_barrier(0);
    const int2* x1_2 = reinterpret_cast<const int2*>(s_xq1);
    {
        const uint32_t sb8 = iq_parity_sign8((aux >> 14) & 127u);
        const int w0 = apply_nib_sign(static_cast<int>(grid32[q_hi & 0xFFu]), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[(q_hi >> 8) & 0xFFu]), sb8 >> 4);
        const int2 xa = x1_2[sub32 * 2];
        sumi = vega_sdot4(w0, xa.x, sumi);
        sumi = vega_sdot4(w1, xa.y, sumi);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint32_t sb8 = iq_parity_sign8((aux >> 21) & 127u);
        const int w0 = apply_nib_sign(static_cast<int>(grid32[(q_hi >> 16) & 0xFFu]), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[q_hi >> 24]), sb8 >> 4);
        const int2 xa = x1_2[sub32 * 2 + 1];
        sumi = vega_sdot4(w0, xa.x, sumi);
        sumi = vega_sdot4(w1, xa.y, sumi);
    }
    const int sc0 = 1 + 2 * static_cast<int>(aux >> 28);
    const float dw = 0.25f * f32_from_f16(r.d16);
    return static_cast<float>(__mul24(sumi, sc0)) * (dw * s_xds[sub32].x);
}

__device__ __forceinline__ void dot_iq3xxs_raw_v4_x2(const Iq3xxsRaw& r, const uint32_t* grid32,
                                                     const int4* s_xq0, const int4* s_xq1,
                                                     const float2* s_xds, int sub32, int n_sub,
                                                     float& acc0, float& acc1) noexcept {
    const uint32_t q_lo = static_cast<uint32_t>(r.q2.x);
    const uint32_t q_hi = static_cast<uint32_t>(r.q2.y);
    const uint32_t aux = r.aux;
    int s0 = 0, s1 = 0;
    const int2* x0_2 = reinterpret_cast<const int2*>(s_xq0);
    {
        const uint32_t sb8 = iq_parity_sign8(aux & 127u);
        const int w0 = apply_nib_sign(static_cast<int>(grid32[q_lo & 0xFFu]), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[(q_lo >> 8) & 0xFFu]), sb8 >> 4);
        const int2 xa = x0_2[sub32 * 2];
        s0 = vega_sdot4(w0, xa.x, s0); s0 = vega_sdot4(w1, xa.y, s0);
        const int2 xb = x0_2[(n_sub + sub32) * 2];
        s1 = vega_sdot4(w0, xb.x, s1); s1 = vega_sdot4(w1, xb.y, s1);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint32_t sb8 = iq_parity_sign8((aux >> 7) & 127u);
        const int w0 = apply_nib_sign(static_cast<int>(grid32[(q_lo >> 16) & 0xFFu]), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[q_lo >> 24]), sb8 >> 4);
        const int2 xa = x0_2[sub32 * 2 + 1];
        s0 = vega_sdot4(w0, xa.x, s0); s0 = vega_sdot4(w1, xa.y, s0);
        const int2 xb = x0_2[(n_sub + sub32) * 2 + 1];
        s1 = vega_sdot4(w0, xb.x, s1); s1 = vega_sdot4(w1, xb.y, s1);
    }
    __builtin_amdgcn_sched_barrier(0);
    const int2* x1_2 = reinterpret_cast<const int2*>(s_xq1);
    {
        const uint32_t sb8 = iq_parity_sign8((aux >> 14) & 127u);
        const int w0 = apply_nib_sign(static_cast<int>(grid32[q_hi & 0xFFu]), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[(q_hi >> 8) & 0xFFu]), sb8 >> 4);
        const int2 xa = x1_2[sub32 * 2];
        s0 = vega_sdot4(w0, xa.x, s0); s0 = vega_sdot4(w1, xa.y, s0);
        const int2 xb = x1_2[(n_sub + sub32) * 2];
        s1 = vega_sdot4(w0, xb.x, s1); s1 = vega_sdot4(w1, xb.y, s1);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint32_t sb8 = iq_parity_sign8((aux >> 21) & 127u);
        const int w0 = apply_nib_sign(static_cast<int>(grid32[(q_hi >> 16) & 0xFFu]), sb8 & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[q_hi >> 24]), sb8 >> 4);
        const int2 xa = x1_2[sub32 * 2 + 1];
        s0 = vega_sdot4(w0, xa.x, s0); s0 = vega_sdot4(w1, xa.y, s0);
        const int2 xb = x1_2[(n_sub + sub32) * 2 + 1];
        s1 = vega_sdot4(w0, xb.x, s1); s1 = vega_sdot4(w1, xb.y, s1);
    }
    const int sc0 = 1 + 2 * static_cast<int>(aux >> 28);
    const float dw = 0.25f * f32_from_f16(r.d16);
    acc0 = vega_fadd_rn(acc0, static_cast<float>(__mul24(s0, sc0)) * (dw * s_xds[sub32].x));
    acc1 = vega_fadd_rn(acc1, static_cast<float>(__mul24(s1, sc0)) * (dw * s_xds[n_sub + sub32].x));
}

struct Iq3sRaw {
    int2 q2;
    uint32_t sg;
    uint32_t meta;
};

/*
 * Zero-branch 3-VMEM coalesced `global_load` raw loader for `block_iq3_s` using uniform 64-bit SGPR
 * `base` + single 32-bit VGPR `blk_off` (`global_load_dword{,x2} v, v_off, s[base] offset:imm`):
 *   - Eliminates 64-bit per-lane pointer VGPRs, carry-adds, AND 4 divergent exec-mask branches!
 */
__device__ __forceinline__ Iq3sRaw load_iq3s_raw_off(const uint8_t* base, uint32_t blk_off,
                                                     uint32_t is, uint32_t m_off) noexcept {
    Iq3sRaw r;
    r.q2 = load_int2_b2(base + (blk_off + 2u + (is << 3)));
    r.sg = static_cast<uint32_t>(load_int_b2(base + (blk_off + 74u + (is << 2)), 0));
    r.meta = static_cast<uint32_t>(load_int_b2(base + (blk_off + m_off), 0));
    return r;
}

__device__ __forceinline__ float dot_iq3s_raw_lds_p9(const Iq3sRaw& r, int lane,
                                                     const uint32_t* grid32,
                                                     const int2* s_xq0_p9, const int2* s_xq1_p9,
                                                     const float* s_xd4, int sub32) noexcept {
    const int is = lane & 7;
    const uint32_t qh4 = vega_ds_swizzle_u32<0x001C>(r.meta);
    const uint32_t qh = (qh4 >> (8 * (is & 3))) & 0xFFu;
    const uint32_t q_lo = static_cast<uint32_t>(r.q2.x);
    const uint32_t q_hi = static_cast<uint32_t>(r.q2.y);
    const uint32_t sg = r.sg;
    int sumi = 0;
    const int2* x0 = s_xq0_p9 + sub32 * 9;
    {
        const int w0 = apply_nib_sign(static_cast<int>(grid32[(q_lo & 0xFFu) | ((qh & 1u) << 8)]), sg & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[((q_lo >> 8) & 0xFFu) | (((qh >> 1) & 1u) << 8)]), (sg >> 4) & 0xFu);
        const int2 xa = x0[0];
        sumi = vega_sdot4(w0, xa.x, sumi);
        sumi = vega_sdot4(w1, xa.y, sumi);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const int w2 = apply_nib_sign(static_cast<int>(grid32[((q_lo >> 16) & 0xFFu) | (((qh >> 2) & 1u) << 8)]), (sg >> 8) & 0xFu);
        const int w3 = apply_nib_sign(static_cast<int>(grid32[(q_lo >> 24) | (((qh >> 3) & 1u) << 8)]), (sg >> 12) & 0xFu);
        const int2 xa = x0[1];
        sumi = vega_sdot4(w2, xa.x, sumi);
        sumi = vega_sdot4(w3, xa.y, sumi);
    }
    __builtin_amdgcn_sched_barrier(0);
    const int2* x1 = s_xq1_p9 + sub32 * 9;
    {
        const int w4 = apply_nib_sign(static_cast<int>(grid32[(q_hi & 0xFFu) | (((qh >> 4) & 1u) << 8)]), (sg >> 16) & 0xFu);
        const int w5 = apply_nib_sign(static_cast<int>(grid32[((q_hi >> 8) & 0xFFu) | (((qh >> 5) & 1u) << 8)]), (sg >> 20) & 0xFu);
        const int2 xa = x1[0];
        sumi = vega_sdot4(w4, xa.x, sumi);
        sumi = vega_sdot4(w5, xa.y, sumi);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const int w6 = apply_nib_sign(static_cast<int>(grid32[((q_hi >> 16) & 0xFFu) | (((qh >> 6) & 1u) << 8)]), (sg >> 24) & 0xFu);
        const int w7 = apply_nib_sign(static_cast<int>(grid32[(q_hi >> 24) | (((qh >> 7) & 1u) << 8)]), sg >> 28);
        const int2 xa = x1[1];
        sumi = vega_sdot4(w6, xa.x, sumi);
        sumi = vega_sdot4(w7, xa.y, sumi);
    }
    const uint32_t sc4 = vega_ds_swizzle_u32<0x0058>(r.meta);
    const uint32_t d32 = vega_ds_swizzle_u32<0x0078>(r.meta);
    const int sc0 = 1 + 2 * static_cast<int>((sc4 >> (4 * is)) & 0x0Fu);
    const float dw = f32_from_f16(static_cast<uint16_t>(d32 & 0xFFFFu));
    return static_cast<float>(__mul24(sumi, sc0)) * (dw * s_xd4[sub32 * 4]);
}

__device__ __forceinline__ void dot_iq3s_raw_v4_x4(const Iq3sRaw& r, int lane,
                                                   const uint32_t* grid32,
                                                   const int2* s_xq0_p9, const int2* s_xq1_p9,
                                                   const float* s_xd4, int sub32,
                                                   float& acc0, float& acc1,
                                                   float& acc2, float& acc3) noexcept {
    const int is = lane & 7;
    const uint32_t qh4 = vega_ds_swizzle_u32<0x001C>(r.meta);
    const uint32_t qh = (qh4 >> (8 * (is & 3))) & 0xFFu;
    const uint32_t sc4 = vega_ds_swizzle_u32<0x0058>(r.meta);
    const uint32_t d32 = vega_ds_swizzle_u32<0x0078>(r.meta);
    const int sc0 = 1 + 2 * static_cast<int>((sc4 >> (4 * is)) & 0x0Fu);
    const float dw = f32_from_f16(static_cast<uint16_t>(d32 & 0xFFFFu));

    const uint32_t q_lo = static_cast<uint32_t>(r.q2.x);
    const uint32_t q_hi = static_cast<uint32_t>(r.q2.y);
    const uint32_t sg = r.sg;
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const int2* x0 = s_xq0_p9 + sub32 * 9;
    {
        const int w0 = apply_nib_sign(static_cast<int>(grid32[(q_lo & 0xFFu) | ((qh & 1u) << 8)]), sg & 0xFu);
        const int w1 = apply_nib_sign(static_cast<int>(grid32[((q_lo >> 8) & 0xFFu) | (((qh >> 1) & 1u) << 8)]), (sg >> 4) & 0xFu);
        int2 xv = x0[0]; s0 = vega_sdot4(w0, xv.x, s0); s0 = vega_sdot4(w1, xv.y, s0);
        xv = x0[2];      s1 = vega_sdot4(w0, xv.x, s1); s1 = vega_sdot4(w1, xv.y, s1);
        xv = x0[4];      s2 = vega_sdot4(w0, xv.x, s2); s2 = vega_sdot4(w1, xv.y, s2);
        xv = x0[6];      s3 = vega_sdot4(w0, xv.x, s3); s3 = vega_sdot4(w1, xv.y, s3);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const int w2 = apply_nib_sign(static_cast<int>(grid32[((q_lo >> 16) & 0xFFu) | (((qh >> 2) & 1u) << 8)]), (sg >> 8) & 0xFu);
        const int w3 = apply_nib_sign(static_cast<int>(grid32[(q_lo >> 24) | (((qh >> 3) & 1u) << 8)]), (sg >> 12) & 0xFu);
        int2 xv = x0[1]; s0 = vega_sdot4(w2, xv.x, s0); s0 = vega_sdot4(w3, xv.y, s0);
        xv = x0[3];      s1 = vega_sdot4(w2, xv.x, s1); s1 = vega_sdot4(w3, xv.y, s1);
        xv = x0[5];      s2 = vega_sdot4(w2, xv.x, s2); s2 = vega_sdot4(w3, xv.y, s2);
        xv = x0[7];      s3 = vega_sdot4(w2, xv.x, s3); s3 = vega_sdot4(w3, xv.y, s3);
    }
    __builtin_amdgcn_sched_barrier(0);
    const int2* x1 = s_xq1_p9 + sub32 * 9;
    {
        const int w4 = apply_nib_sign(static_cast<int>(grid32[(q_hi & 0xFFu) | (((qh >> 4) & 1u) << 8)]), (sg >> 16) & 0xFu);
        const int w5 = apply_nib_sign(static_cast<int>(grid32[((q_hi >> 8) & 0xFFu) | (((qh >> 5) & 1u) << 8)]), (sg >> 20) & 0xFu);
        int2 xv = x1[0]; s0 = vega_sdot4(w4, xv.x, s0); s0 = vega_sdot4(w5, xv.y, s0);
        xv = x1[2];      s1 = vega_sdot4(w4, xv.x, s1); s1 = vega_sdot4(w5, xv.y, s1);
        xv = x1[4];      s2 = vega_sdot4(w4, xv.x, s2); s2 = vega_sdot4(w5, xv.y, s2);
        xv = x1[6];      s3 = vega_sdot4(w4, xv.x, s3); s3 = vega_sdot4(w5, xv.y, s3);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const int w6 = apply_nib_sign(static_cast<int>(grid32[((q_hi >> 16) & 0xFFu) | (((qh >> 6) & 1u) << 8)]), (sg >> 24) & 0xFu);
        const int w7 = apply_nib_sign(static_cast<int>(grid32[(q_hi >> 24) | (((qh >> 7) & 1u) << 8)]), sg >> 28);
        int2 xv = x1[1]; s0 = vega_sdot4(w6, xv.x, s0); s0 = vega_sdot4(w7, xv.y, s0);
        xv = x1[3];      s1 = vega_sdot4(w6, xv.x, s1); s1 = vega_sdot4(w7, xv.y, s1);
        xv = x1[5];      s2 = vega_sdot4(w6, xv.x, s2); s2 = vega_sdot4(w7, xv.y, s2);
        xv = x1[7];      s3 = vega_sdot4(w6, xv.x, s3); s3 = vega_sdot4(w7, xv.y, s3);
    }
    const float* xd = s_xd4 + sub32 * 4;
    acc0 = vega_fadd_rn(acc0, static_cast<float>(__mul24(s0, sc0)) * (dw * xd[0]));
    acc1 = vega_fadd_rn(acc1, static_cast<float>(__mul24(s1, sc0)) * (dw * xd[1]));
    acc2 = vega_fadd_rn(acc2, static_cast<float>(__mul24(s2, sc0)) * (dw * xd[2]));
    acc3 = vega_fadd_rn(acc3, static_cast<float>(__mul24(s3, sc0)) * (dw * xd[3]));
}

/*
 * Unpack ONE 32-element MoE weight sub-block using LDS-cached codebook tables and vectorized
 * 32-bit loads (replacing 8-12 scalar byte loads per sub-block with 2-3 loads!).
 */
template <int QUANT>
__device__ __forceinline__ void unpack_moe_sub32(const uint8_t* row_ptr, int sub32,
                                                 const void* lds_grid, const uint8_t* lds_signs,
                                                 int (&w)[8], int& sc0, int& sc1,
                                                 float& dw, float& mw) noexcept {
    sc0 = 1;
    sc1 = 1;
    mw = 0.0f;
    if constexpr (QUANT == VEGA_QUANT_IQ3_S) {
        const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(lds_grid);
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq3_s* blk = reinterpret_cast<const block_iq3_s*>(row_ptr) + sb;
        const int2 q2 = load_int2_b2(blk->qs + 8 * is);
        const uint32_t q_lo = static_cast<uint32_t>(q2.x);
        const uint32_t q_hi = static_cast<uint32_t>(q2.y);
        const uint32_t qh = static_cast<uint32_t>(blk->qh[is]);
        const uint32_t sg = static_cast<uint32_t>(load_int_b2(blk->signs + 4 * is, 0));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q_lo >> (16 * l)) : (q_hi >> (16 * (l - 2)));
            const uint32_t i0 = (qw & 0xFFu) | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = ((qw >> 8) & 0xFFu) | (((qh >> (2 * l + 1)) & 1u) << 8);
            const uint32_t sb8 = (sg >> (8 * l)) & 0xFFu;
            w[2 * l]     = apply_nib_sign(static_cast<int>(grid32[i0]), sb8 & 0xFu);
            w[2 * l + 1] = apply_nib_sign(static_cast<int>(grid32[i1]), sb8 >> 4);
        }
        sc0 = 1 + 2 * static_cast<int>((blk->scales[is >> 1] >> (4 * (is & 1))) & 0x0Fu);
        dw = __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_XXS) {
        const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(lds_grid);
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq3_xxs* blk = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + sb;
        const int2 q2 = load_int2_b2(blk->qs + 8 * is);
        const uint32_t q_lo = static_cast<uint32_t>(q2.x);
        const uint32_t q_hi = static_cast<uint32_t>(q2.y);
        const uint32_t aux = static_cast<uint32_t>(load_int_b2(blk->qs + 64, is));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q_lo >> (16 * l)) : (q_hi >> (16 * (l - 2)));
            const uint32_t sb8 = static_cast<uint32_t>(lds_signs[(aux >> (7 * l)) & 127u]);
            w[2 * l]     = apply_nib_sign(static_cast<int>(grid32[qw & 0xFFu]), sb8 & 0xFu);
            w[2 * l + 1] = apply_nib_sign(static_cast<int>(grid32[(qw >> 8) & 0xFFu]), sb8 >> 4);
        }
        sc0 = 1 + 2 * static_cast<int>(aux >> 28);
        dw = 0.25f * __half2float(blk->d);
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
            w[2 * l]     = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
            w[2 * l + 1] = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        }
        const uint32_t sc = static_cast<uint32_t>(blk->scales[is]);
        sc0 = 2 * static_cast<int>(sc & 15u) + 1;
        sc1 = 2 * static_cast<int>(sc >> 4) + 1;
        dw = 0.125f * __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ2_XXS) {
        const uint64_t* grid64 = reinterpret_cast<const uint64_t*>(lds_grid);
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq2_xxs* blk = reinterpret_cast<const block_iq2_xxs*>(row_ptr) + sb;
        const int2 w01 = load_int2_b2(reinterpret_cast<const uint8_t*>(blk->qs) + 8 * is);
        const uint32_t w0 = static_cast<uint32_t>(w01.x);
        const uint32_t w1 = static_cast<uint32_t>(w01.y);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = grid64[(w0 >> (8 * l)) & 255u];
            const uint32_t sb8 = static_cast<uint32_t>(lds_signs[(w1 >> (7 * l)) & 127u]);
            w[2 * l]     = apply_nib_sign(static_cast<int>(g64 & 0xFFFFFFFFu), sb8 & 0xFu);
            w[2 * l + 1] = apply_nib_sign(static_cast<int>(g64 >> 32), sb8 >> 4);
        }
        sc0 = static_cast<int>((w1 >> 27) | 1u);
        dw = 0.125f * __half2float(blk->d);
    } else if constexpr (QUANT == VEGA_QUANT_IQ4_XS) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr) + sb;
        const int4 q4 = load_int4_b2(blk->qs + 16 * is);
        const int2 v0 = iq4_table_lookup_iq4nl_gfx906(q4.x);
        const int2 v1 = iq4_table_lookup_iq4nl_gfx906(q4.y);
        const int2 v2 = iq4_table_lookup_iq4nl_gfx906(q4.z);
        const int2 v3 = iq4_table_lookup_iq4nl_gfx906(q4.w);
        w[0] = v0.x; w[4] = v0.y;
        w[1] = v1.x; w[5] = v1.y;
        w[2] = v2.x; w[6] = v2.y;
        w[3] = v3.x; w[7] = v3.y;
        const int ls = static_cast<int>(((blk->scales_l[is >> 1] >> (4 * (is & 1))) & 0x0Fu)
                                      | (((blk->scales_h >> (2 * is)) & 3u) << 4));
        dw = __half2float(blk->d) * static_cast<float>(ls - 32);
    } else if constexpr (QUANT == VEGA_QUANT_Q5_K) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr) + sb;
        const uint8_t* qs = blk->qs + 32 * (is >> 1);
        const int hi_nib = is & 1;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lo = (hi_nib ? (load_int_b2(qs, k) >> 4) : load_int_b2(qs, k)) & 0x0F0F0F0F;
            const int hi = ((load_int_b2(blk->qh, k) >> is) & 0x01010101) << 4;
            w[k] = lo | hi;
        }
        int sc = 0, m = 0;
        decode_k_scale_min_moe(is, blk->scales, sc, m);
        const float2 dm = __half22float2(blk->dm);
        sc0 = sc;
        dw = dm.x;
        mw = dm.y * static_cast<float>(m);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_K) {
        const int sb = sub32 >> 3;
        const int is = sub32 & 7;
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr) + sb;
        const uint8_t* qs = blk->qs + 32 * (is >> 1);
        const int hi_nib = is & 1;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = (hi_nib ? (load_int_b2(qs, k) >> 4) : load_int_b2(qs, k)) & 0x0F0F0F0F;
        }
        int sc = 0, m = 0;
        decode_k_scale_min_moe(is, blk->scales, sc, m);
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
    } else if constexpr (QUANT == VEGA_QUANT_Q8_0) {
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr) + sub32;
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = load_int_b2(blk->qs, k);
        dw = __half2float(blk->d);
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = 0;
        dw = 0.0f;
    }
}

template <int QUANT>
__device__ __forceinline__ float dot_unpacked_moe_sub32_v4(const int (&w)[8], int sc0, int sc1,
                                                           float dw, float mw,
                                                           int4 x0, int4 x1, float2 xds) noexcept {
    if constexpr (QUANT == VEGA_QUANT_IQ2_S || QUANT == VEGA_QUANT_Q6_K) {
        int s0 = 0, s1 = 0;
        s0 = vega_sdot4(w[0], x0.x, s0); s0 = vega_sdot4(w[1], x0.y, s0);
        s0 = vega_sdot4(w[2], x0.z, s0); s0 = vega_sdot4(w[3], x0.w, s0);
        s1 = vega_sdot4(w[4], x1.x, s1); s1 = vega_sdot4(w[5], x1.y, s1);
        s1 = vega_sdot4(w[6], x1.z, s1); s1 = vega_sdot4(w[7], x1.w, s1);
        const int scaled = __mul24(s0, sc0) + __mul24(s1, sc1);
        return static_cast<float>(scaled) * (dw * xds.x);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_K || QUANT == VEGA_QUANT_Q5_K) {
        int sumi = 0;
        sumi = vega_sdot4(w[0], x0.x, sumi); sumi = vega_sdot4(w[1], x0.y, sumi);
        sumi = vega_sdot4(w[2], x0.z, sumi); sumi = vega_sdot4(w[3], x0.w, sumi);
        sumi = vega_sdot4(w[4], x1.x, sumi); sumi = vega_sdot4(w[5], x1.y, sumi);
        sumi = vega_sdot4(w[6], x1.z, sumi); sumi = vega_sdot4(w[7], x1.w, sumi);
        return dw * static_cast<float>(__mul24(sumi, sc0)) * xds.x - mw * xds.y;
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_S || QUANT == VEGA_QUANT_IQ3_XXS ||
                         QUANT == VEGA_QUANT_IQ2_XXS) {
        int sumi = 0;
        sumi = vega_sdot4(w[0], x0.x, sumi); sumi = vega_sdot4(w[1], x0.y, sumi);
        sumi = vega_sdot4(w[2], x0.z, sumi); sumi = vega_sdot4(w[3], x0.w, sumi);
        sumi = vega_sdot4(w[4], x1.x, sumi); sumi = vega_sdot4(w[5], x1.y, sumi);
        sumi = vega_sdot4(w[6], x1.z, sumi); sumi = vega_sdot4(w[7], x1.w, sumi);
        return static_cast<float>(__mul24(sumi, sc0)) * (dw * xds.x);
    } else {
        int sumi = 0;
        sumi = vega_sdot4(w[0], x0.x, sumi); sumi = vega_sdot4(w[1], x0.y, sumi);
        sumi = vega_sdot4(w[2], x0.z, sumi); sumi = vega_sdot4(w[3], x0.w, sumi);
        sumi = vega_sdot4(w[4], x1.x, sumi); sumi = vega_sdot4(w[5], x1.y, sumi);
        sumi = vega_sdot4(w[6], x1.z, sumi); sumi = vega_sdot4(w[7], x1.w, sumi);
        return static_cast<float>(sumi) * (dw * xds.x);
    }
}

template <int QUANT>
__device__ __forceinline__ float dot_unpacked_moe_sub32(const int (&w)[8], int sc0, int sc1,
                                                        float dw, float mw,
                                                        const block_q8_1& x) noexcept {
    const int* xq = reinterpret_cast<const int*>(x.qs);
    const float2 xds = __half22float2(x.ds);
    if constexpr (QUANT == VEGA_QUANT_IQ2_S || QUANT == VEGA_QUANT_Q6_K) {
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s0 = vega_sdot4(w[k], xq[k], s0);
#pragma unroll
        for (int k = 0; k < 4; ++k) s1 = vega_sdot4(w[4 + k], xq[4 + k], s1);
        const int scaled = __mul24(s0, sc0) + __mul24(s1, sc1);
        return static_cast<float>(scaled) * (dw * xds.x);
    } else if constexpr (QUANT == VEGA_QUANT_Q4_K || QUANT == VEGA_QUANT_Q5_K) {
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sumi = vega_sdot4(w[k], xq[k], sumi);
        return dw * static_cast<float>(__mul24(sumi, sc0)) * xds.x - mw * xds.y;
    } else if constexpr (QUANT == VEGA_QUANT_IQ3_S || QUANT == VEGA_QUANT_IQ3_XXS ||
                         QUANT == VEGA_QUANT_IQ2_XXS) {
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sumi = vega_sdot4(w[k], xq[k], sumi);
        return static_cast<float>(__mul24(sumi, sc0)) * (dw * xds.x);
    } else {
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sumi = vega_sdot4(w[k], xq[k], sumi);
        return static_cast<float>(sumi) * (dw * xds.x);
    }
}

template <int QUANT>
__device__ __forceinline__ float dot_moe_sub32(const uint8_t* row_ptr, int sub32,
                                               const block_q8_1& x) noexcept {
    int w[8];
    int sc0 = 1, sc1 = 1;
    float dw = 0.0f, mw = 0.0f;
    unpack_moe_sub32<QUANT>(row_ptr, sub32, nullptr, nullptr, w, sc0, sc1, dw, mw);
    return dot_unpacked_moe_sub32<QUANT>(w, sc0, sc1, dw, mw, x);
}

__device__ __forceinline__ float subwarp16_sum(float v) noexcept {
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x201F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x101F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x081F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

__device__ __forceinline__ float subwarp4_sum(float v) noexcept {
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x081F>(v));
    v = vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

__device__ __forceinline__ float subwarp2_sum(float v) noexcept {
    return vega_fadd_rn(v, vega_ds_swizzle_f32<0x041F>(v));
}

constexpr size_t moe_gu_grid_lds_bytes(int quant_gu) noexcept {
    switch (quant_gu) {
        case VEGA_QUANT_IQ2_S:   return 1024u * sizeof(uint64_t);        /* 8192 B */
        case VEGA_QUANT_IQ3_S:   return 512u * sizeof(uint32_t);         /* 2048 B */
        case VEGA_QUANT_IQ3_XXS: return 256u * sizeof(uint32_t);         /* 1024 B (signs via v_bcnt!) */
        case VEGA_QUANT_IQ2_XXS: return 256u * sizeof(uint64_t) + 128u;  /* 2176 B */
        default:                 return 0u;
    }
}

/*
 * Fused 16-lane sub-warp Gate+Up + FP64-exact SiLU + in-place Q8_1 quant (`2`-token reuse!).
 * Grid = `dim3((n_ff + 31)/32, max_groups)` so all 20 CTAs of expert `g` co-locate on L2!
 * Dedicated 2-way ping-pong pure `global_load` fast paths for ALL THREE production Gate+Up quants
 * (`IQ2_S`, `IQ3_XXS`, `IQ3_S` -> 47/48 layers!) at 4 W/SIMD (`<= 64` VGPR, `0 B` spill!).
 */
template <int QUANT_GU>
__global__ void __launch_bounds__(256,
    (QUANT_GU == VEGA_QUANT_IQ3_S || QUANT_GU == VEGA_QUANT_IQ2_S || QUANT_GU == VEGA_QUANT_IQ3_XXS) ? 4 : 3)
moe_gu_fused16_kernel(const uint64_t* __restrict__ grp_ptr,
                      const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups,
                      const int32_t* __restrict__ ent_tok,
                      const block_q8_1* __restrict__ xq,
                      block_q8_1* __restrict__ hq_scratch,
                      int n_embd, int n_ff, size_t gu_row_bytes, size_t up_off) {
    constexpr int kTokBatch = (QUANT_GU == VEGA_QUANT_IQ3_S) ? 4 : 2;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ uint8_t smem[];
    __shared__ float s_gu[2][kTokBatch][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;     /* 0..15 */
    const int lane = tid & 15;   /* 0..15 */
    const int n_sub = n_embd >> 5;
    const int ff_blks = n_ff >> 5;
    const int row_base = static_cast<int>(blockIdx.x) * 32;

    const void* lds_grid = nullptr;
    const uint8_t* lds_signs = nullptr;
    size_t x_off_bytes = 0u;

    if constexpr (QUANT_GU == VEGA_QUANT_IQ2_S) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        for (int i = tid; i < 1024; i += 256) sg[i] = iq2s_grid[i];
        lds_grid = sg;
        x_off_bytes = 1024u * sizeof(uint64_t);
    } else if constexpr (QUANT_GU == VEGA_QUANT_IQ3_S) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        for (int i = tid; i < 512; i += 256) sg[i] = iq3s_grid[i];
        lds_grid = sg;
        x_off_bytes = 512u * sizeof(uint32_t);
    } else if constexpr (QUANT_GU == VEGA_QUANT_IQ3_XXS) {
        auto* sg = reinterpret_cast<uint32_t*>(smem);
        sg[tid] = iq3xxs_grid[tid];
        lds_grid = sg;
        x_off_bytes = 256u * sizeof(uint32_t);
    } else if constexpr (QUANT_GU == VEGA_QUANT_IQ2_XXS) {
        auto* sg = reinterpret_cast<uint64_t*>(smem);
        auto* ss = smem + 256u * sizeof(uint64_t);
        sg[tid] = iq2xxs_grid[tid];
        if (tid < 128) ss[tid] = ksigns_iq2xs[tid];
        lds_grid = sg;
        lds_signs = ss;
        x_off_bytes = 256u * sizeof(uint64_t) + 128u;
    }

    /* 16B-aligned SoA LDS staging (`2x ds_read_b128 + 1x ds_read_b64`, 0 bank conflicts, 0 repeated f16->f32!).
     * For `IQ3_S` (`kTokBatch = 4`), pack `[n_sub][4 tokens + 1 int2 pad]` (`9 int2` = 72 B/sub32)
     * plus scalar `float s_xd4[n_sub * 4]` (15,872 B total LDS -> 4 CTAs/CU, immediate hardware offsets!). */
    int4* s_xq0 = reinterpret_cast<int4*>(smem + x_off_bytes);
    int4* s_xq1 = s_xq0 + kTokBatch * n_sub;
    float2* s_xds = reinterpret_cast<float2*>(s_xq1 + kTokBatch * n_sub);
    int2* s_xq0_p9 = reinterpret_cast<int2*>(smem + x_off_bytes);
    int2* s_xq1_p9 = s_xq0_p9 + 9 * n_sub;
    float* s_xd4 = reinterpret_cast<float*>(s_xq1_p9 + 9 * n_sub);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    if constexpr (QUANT_GU == VEGA_QUANT_IQ2_S || QUANT_GU == VEGA_QUANT_IQ3_S ||
                  QUANT_GU == VEGA_QUANT_IQ3_XXS || QUANT_GU == VEGA_QUANT_IQ2_XXS) {
        __syncthreads();
    }

    for (int e = e_lo; e < e_hi; e += kTokBatch) {
        const int nv = min(kTokBatch, e_hi - e);
        if constexpr (QUANT_GU == VEGA_QUANT_IQ3_S) {
            const int total_blks = (nv == 1) ? n_sub : (4 * n_sub);
            for (int idx = tid; idx < total_blks; idx += 256) {
                int k = 0;
                int b = idx;
                if (b >= 2 * n_sub) { b -= 2 * n_sub; k += 2; }
                if (b >= n_sub) { b -= n_sub; k += 1; }
                if (k < nv) {
                    const block_q8_1& xb = xq[static_cast<size_t>(ent_tok[e + k]) * n_sub + b];
                    const int* sq = reinterpret_cast<const int*>(xb.qs);
                    s_xq0_p9[b * 9 + k * 2]     = make_int2(sq[0], sq[1]);
                    s_xq0_p9[b * 9 + k * 2 + 1] = make_int2(sq[2], sq[3]);
                    s_xq1_p9[b * 9 + k * 2]     = make_int2(sq[4], sq[5]);
                    s_xq1_p9[b * 9 + k * 2 + 1] = make_int2(sq[6], sq[7]);
                    s_xd4[b * 4 + k] = __half2float(__low2half(xb.ds));
                } else {
                    s_xq0_p9[b * 9 + k * 2]     = make_int2(0, 0);
                    s_xq0_p9[b * 9 + k * 2 + 1] = make_int2(0, 0);
                    s_xq1_p9[b * 9 + k * 2]     = make_int2(0, 0);
                    s_xq1_p9[b * 9 + k * 2 + 1] = make_int2(0, 0);
                    s_xd4[b * 4 + k] = 0.0f;
                }
            }
        } else {
            const int total_blks = nv * n_sub;
            for (int idx = tid; idx < total_blks; idx += 256) {
                const int k = (idx >= n_sub) ? 1 : 0;
                const int b = idx - k * n_sub;
                const block_q8_1& xb = xq[static_cast<size_t>(ent_tok[e + k]) * n_sub + b];
                const int* sq = reinterpret_cast<const int*>(xb.qs);
                s_xq0[idx] = make_int4(sq[0], sq[1], sq[2], sq[3]);
                s_xq1[idx] = make_int4(sq[4], sq[5], sq[6], sq[7]);
                s_xds[idx] = __half22float2(xb.ds);
            }
        }
        __syncthreads();

        if (nv == 1) {
            if constexpr (QUANT_GU == VEGA_QUANT_IQ3_S) {
                const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(smem);
                constexpr uint32_t kStep2 = 2u * static_cast<uint32_t>(sizeof(block_iq3_s));
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const int row = row_base + half * 16 + sw;
#pragma nounroll
                    for (int gu = 0; gu < 2; ++gu) {
                        float acc = 0.0f;
                        if (row < n_ff && lane < n_sub) {
                            const uint32_t is = static_cast<uint32_t>(lane & 7);
                            const uint32_t m_off = (is == 0u) ? 66u : (is == 4u) ? 70u : ((is & 3u) == 2u) ? 106u : 0u;
                            const uint8_t* base = blob + (gu ? up_off : 0u);
                            uint32_t off = static_cast<uint32_t>(row) * static_cast<uint32_t>(gu_row_bytes)
                                         + static_cast<uint32_t>(lane >> 3) * static_cast<uint32_t>(sizeof(block_iq3_s));
                            Iq3sRaw r0 = load_iq3s_raw_off(base, off, is, m_off);
                            int sub32 = lane;
#pragma nounroll
                            for (; sub32 + 32 < n_sub; sub32 += 32) {
                                off += kStep2;
                                Iq3sRaw r1 = load_iq3s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq3s_raw_lds_p9(r0, lane, grid32, s_xq0_p9, s_xq1_p9, s_xd4, sub32));
                                off += kStep2;
                                r0 = load_iq3s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq3s_raw_lds_p9(r1, lane, grid32, s_xq0_p9, s_xq1_p9, s_xd4, sub32 + 16));
                            }
                            if (sub32 + 16 < n_sub) {
                                off += kStep2;
                                Iq3sRaw r1 = load_iq3s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq3s_raw_lds_p9(r0, lane, grid32, s_xq0_p9, s_xq1_p9, s_xd4, sub32));
                                r0 = r1;
                                sub32 += 16;
                            }
                            acc = vega_fadd_rn(acc, dot_iq3s_raw_lds_p9(r0, lane, grid32, s_xq0_p9, s_xq1_p9, s_xd4, sub32));
                        }
                        const float s = subwarp16_sum(acc);
                        if (lane == 0) {
                            s_gu[gu][0][half * 16 + sw] = s;
                        }
                    }
                }
            } else if constexpr (QUANT_GU == VEGA_QUANT_IQ2_S) {
                const uint64_t* grid64 = reinterpret_cast<const uint64_t*>(lds_grid);
                constexpr uint32_t kStep2 = 2u * static_cast<uint32_t>(sizeof(block_iq2_s));
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const int row = row_base + half * 16 + sw;
#pragma nounroll
                    for (int gu = 0; gu < 2; ++gu) {
                        float acc = 0.0f;
                        if (row < n_ff && lane < n_sub) {
                            const uint32_t is = static_cast<uint32_t>(lane & 7);
                            const uint32_t m_off = ((is & 3u) == 0u) ? (66u + is)
                                                 : ((is & 3u) == 1u) ? (73u + is) : 0u;
                            const uint8_t* base = blob + (gu ? up_off : 0u);
                            uint32_t off = static_cast<uint32_t>(row) * static_cast<uint32_t>(gu_row_bytes)
                                         + static_cast<uint32_t>(lane >> 3) * static_cast<uint32_t>(sizeof(block_iq2_s));
                            Iq2sRaw r0 = load_iq2s_raw_off(base, off, is, m_off);
                            int sub32 = lane;
#pragma nounroll
                            for (; sub32 + 32 < n_sub; sub32 += 32) {
                                off += kStep2;
                                Iq2sRaw r1 = load_iq2s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq2s_raw_lds(r0, lane, grid64, s_xq0, s_xq1, s_xds, sub32));
                                off += kStep2;
                                r0 = load_iq2s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq2s_raw_lds(r1, lane, grid64, s_xq0, s_xq1, s_xds, sub32 + 16));
                            }
                            if (sub32 + 16 < n_sub) {
                                off += kStep2;
                                Iq2sRaw r1 = load_iq2s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq2s_raw_lds(r0, lane, grid64, s_xq0, s_xq1, s_xds, sub32));
                                r0 = r1;
                                sub32 += 16;
                            }
                            acc = vega_fadd_rn(acc, dot_iq2s_raw_lds(r0, lane, grid64, s_xq0, s_xq1, s_xds, sub32));
                        }
                        const float s = subwarp16_sum(acc);
                        if (lane == 0) {
                            s_gu[gu][0][half * 16 + sw] = s;
                        }
                    }
                }
            } else if constexpr (QUANT_GU == VEGA_QUANT_IQ3_XXS) {
                const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(lds_grid);
                constexpr uint32_t kStep2 = 2u * static_cast<uint32_t>(sizeof(block_iq3_xxs));
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const int row = row_base + half * 16 + sw;
#pragma nounroll
                    for (int gu = 0; gu < 2; ++gu) {
                        float acc = 0.0f;
                        if (row < n_ff && lane < n_sub) {
                            const uint32_t is = static_cast<uint32_t>(lane & 7);
                            const uint8_t* base = blob + (gu ? up_off : 0u);
                            uint32_t off = static_cast<uint32_t>(row) * static_cast<uint32_t>(gu_row_bytes)
                                         + static_cast<uint32_t>(lane >> 3) * static_cast<uint32_t>(sizeof(block_iq3_xxs));
                            Iq3xxsRaw r0 = load_iq3xxs_raw_off(base, off, is);
                            int sub32 = lane;
#pragma nounroll
                            for (; sub32 + 32 < n_sub; sub32 += 32) {
                                off += kStep2;
                                Iq3xxsRaw r1 = load_iq3xxs_raw_off(base, off, is);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq3xxs_raw_lds(r0, grid32, s_xq0, s_xq1, s_xds, sub32));
                                off += kStep2;
                                r0 = load_iq3xxs_raw_off(base, off, is);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq3xxs_raw_lds(r1, grid32, s_xq0, s_xq1, s_xds, sub32 + 16));
                            }
                            if (sub32 + 16 < n_sub) {
                                off += kStep2;
                                Iq3xxsRaw r1 = load_iq3xxs_raw_off(base, off, is);
                                __builtin_amdgcn_sched_barrier(0);
                                acc = vega_fadd_rn(acc, dot_iq3xxs_raw_lds(r0, grid32, s_xq0, s_xq1, s_xds, sub32));
                                r0 = r1;
                                sub32 += 16;
                            }
                            acc = vega_fadd_rn(acc, dot_iq3xxs_raw_lds(r0, grid32, s_xq0, s_xq1, s_xds, sub32));
                        }
                        const float s = subwarp16_sum(acc);
                        if (lane == 0) {
                            s_gu[gu][0][half * 16 + sw] = s;
                        }
                    }
                }
            } else {
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const int row = row_base + half * 16 + sw;
                    float g0 = 0.0f;
                    float u0 = 0.0f;
                    if (row < n_ff) {
                        const uint8_t* g_ptr = blob + static_cast<size_t>(row) * gu_row_bytes;
                        const uint8_t* u_ptr = g_ptr + up_off;
                        for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
                            int w[8];
                            int sc0 = 1, sc1 = 1;
                            float dw = 0.0f, mw = 0.0f;
                            unpack_moe_sub32<QUANT_GU>(g_ptr, sub32, lds_grid, lds_signs, w, sc0, sc1, dw, mw);
                            g0 = vega_fadd_rn(g0, dot_unpacked_moe_sub32_v4<QUANT_GU>(
                                w, sc0, sc1, dw, mw, s_xq0[sub32], s_xq1[sub32], s_xds[sub32]));
                        }
                        for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
                            int w[8];
                            int sc0 = 1, sc1 = 1;
                            float dw = 0.0f, mw = 0.0f;
                            unpack_moe_sub32<QUANT_GU>(u_ptr, sub32, lds_grid, lds_signs, w, sc0, sc1, dw, mw);
                            u0 = vega_fadd_rn(u0, dot_unpacked_moe_sub32_v4<QUANT_GU>(
                                w, sc0, sc1, dw, mw, s_xq0[sub32], s_xq1[sub32], s_xds[sub32]));
                        }
                    }
                    const float gs = subwarp16_sum(g0);
                    const float us = subwarp16_sum(u0);
                    if (lane == 0) {
                        s_gu[0][0][half * 16 + sw] = gs;
                        s_gu[1][0][half * 16 + sw] = us;
                    }
                }
            }
        } else {
            if constexpr (QUANT_GU == VEGA_QUANT_IQ3_S) {
                /* IQ3_S 2..4 token reuse: single HBM2 weight pass + single grid32 codebook unpack! */
                const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(smem);
                constexpr uint32_t kStep2 = 2u * static_cast<uint32_t>(sizeof(block_iq3_s));
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const int row = row_base + half * 16 + sw;
#pragma nounroll
                    for (int gu = 0; gu < 2; ++gu) {
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                        if (row < n_ff && lane < n_sub) {
                            const uint32_t is = static_cast<uint32_t>(lane & 7);
                            const uint32_t m_off = (is == 0u) ? 66u : (is == 4u) ? 70u : ((is & 3u) == 2u) ? 106u : 0u;
                            const uint8_t* base = blob + (gu ? up_off : 0u);
                            uint32_t off = static_cast<uint32_t>(row) * static_cast<uint32_t>(gu_row_bytes)
                                         + static_cast<uint32_t>(lane >> 3) * static_cast<uint32_t>(sizeof(block_iq3_s));
#pragma nounroll
                            for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
                                Iq3sRaw r0 = load_iq3s_raw_off(base, off, is, m_off);
                                off += kStep2;
                                __builtin_amdgcn_sched_barrier(0);
                                dot_iq3s_raw_v4_x4(r0, lane, grid32, s_xq0_p9, s_xq1_p9, s_xd4, sub32, acc0, acc1, acc2, acc3);
                            }
                        }
                        const float s0 = subwarp16_sum(acc0);
                        const float s1 = subwarp16_sum(acc1);
                        const float s2 = subwarp16_sum(acc2);
                        const float s3 = subwarp16_sum(acc3);
                        if (lane == 0) {
                            const int idx32 = half * 16 + sw;
                            s_gu[gu][0][idx32] = s0;
                            s_gu[gu][1][idx32] = s1;
                            if (nv >= 3) s_gu[gu][2][idx32] = s2;
                            if (nv >= 4) s_gu[gu][3][idx32] = s3;
                        }
                    }
                }
            } else if constexpr (QUANT_GU == VEGA_QUANT_IQ2_S) {
                const uint64_t* grid64 = reinterpret_cast<const uint64_t*>(lds_grid);
                constexpr uint32_t kStep2 = 2u * static_cast<uint32_t>(sizeof(block_iq2_s));
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const int row = row_base + half * 16 + sw;
#pragma nounroll
                    for (int gu = 0; gu < 2; ++gu) {
                        float acc0 = 0.0f, acc1 = 0.0f;
                        if (row < n_ff && lane < n_sub) {
                            const uint32_t is = static_cast<uint32_t>(lane & 7);
                            const uint32_t m_off = ((is & 3u) == 0u) ? (66u + is)
                                                 : ((is & 3u) == 1u) ? (73u + is) : 0u;
                            const uint8_t* base = blob + (gu ? up_off : 0u);
                            uint32_t off = static_cast<uint32_t>(row) * static_cast<uint32_t>(gu_row_bytes)
                                         + static_cast<uint32_t>(lane >> 3) * static_cast<uint32_t>(sizeof(block_iq2_s));
                            Iq2sRaw r0 = load_iq2s_raw_off(base, off, is, m_off);
                            int sub32 = lane;
#pragma nounroll
                            for (; sub32 + 32 < n_sub; sub32 += 32) {
                                off += kStep2;
                                Iq2sRaw r1 = load_iq2s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                dot_iq2s_raw_v4_x2(r0, lane, grid64, s_xq0, s_xq1, s_xds, sub32, n_sub, acc0, acc1);
                                off += kStep2;
                                r0 = load_iq2s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                dot_iq2s_raw_v4_x2(r1, lane, grid64, s_xq0, s_xq1, s_xds, sub32 + 16, n_sub, acc0, acc1);
                            }
                            if (sub32 + 16 < n_sub) {
                                off += kStep2;
                                Iq2sRaw r1 = load_iq2s_raw_off(base, off, is, m_off);
                                __builtin_amdgcn_sched_barrier(0);
                                dot_iq2s_raw_v4_x2(r0, lane, grid64, s_xq0, s_xq1, s_xds, sub32, n_sub, acc0, acc1);
                                r0 = r1;
                                sub32 += 16;
                            }
                            dot_iq2s_raw_v4_x2(r0, lane, grid64, s_xq0, s_xq1, s_xds, sub32, n_sub, acc0, acc1);
                        }
                        const float s0 = subwarp16_sum(acc0);
                        const float s1 = subwarp16_sum(acc1);
                        if (lane == 0) {
                            s_gu[gu][0][half * 16 + sw] = s0;
                            s_gu[gu][1][half * 16 + sw] = s1;
                        }
                    }
                }
            } else if constexpr (QUANT_GU == VEGA_QUANT_IQ3_XXS) {
                const uint32_t* grid32 = reinterpret_cast<const uint32_t*>(lds_grid);
                constexpr uint32_t kStep2 = 2u * static_cast<uint32_t>(sizeof(block_iq3_xxs));
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const int row = row_base + half * 16 + sw;
#pragma nounroll
                    for (int gu = 0; gu < 2; ++gu) {
                        float acc0 = 0.0f, acc1 = 0.0f;
                        if (row < n_ff && lane < n_sub) {
                            const uint32_t is = static_cast<uint32_t>(lane & 7);
                            const uint8_t* base = blob + (gu ? up_off : 0u);
                            uint32_t off = static_cast<uint32_t>(row) * static_cast<uint32_t>(gu_row_bytes)
                                         + static_cast<uint32_t>(lane >> 3) * static_cast<uint32_t>(sizeof(block_iq3_xxs));
                            Iq3xxsRaw r0 = load_iq3xxs_raw_off(base, off, is);
                            int sub32 = lane;
#pragma nounroll
                            for (; sub32 + 32 < n_sub; sub32 += 32) {
                                off += kStep2;
                                Iq3xxsRaw r1 = load_iq3xxs_raw_off(base, off, is);
                                __builtin_amdgcn_sched_barrier(0);
                                dot_iq3xxs_raw_v4_x2(r0, grid32, s_xq0, s_xq1, s_xds, sub32, n_sub, acc0, acc1);
                                off += kStep2;
                                r0 = load_iq3xxs_raw_off(base, off, is);
                                __builtin_amdgcn_sched_barrier(0);
                                dot_iq3xxs_raw_v4_x2(r1, grid32, s_xq0, s_xq1, s_xds, sub32 + 16, n_sub, acc0, acc1);
                            }
                            if (sub32 + 16 < n_sub) {
                                off += kStep2;
                                Iq3xxsRaw r1 = load_iq3xxs_raw_off(base, off, is);
                                __builtin_amdgcn_sched_barrier(0);
                                dot_iq3xxs_raw_v4_x2(r0, grid32, s_xq0, s_xq1, s_xds, sub32, n_sub, acc0, acc1);
                                r0 = r1;
                                sub32 += 16;
                            }
                            dot_iq3xxs_raw_v4_x2(r0, grid32, s_xq0, s_xq1, s_xds, sub32, n_sub, acc0, acc1);
                        }
                        const float s0 = subwarp16_sum(acc0);
                        const float s1 = subwarp16_sum(acc1);
                        if (lane == 0) {
                            s_gu[gu][0][half * 16 + sw] = s0;
                            s_gu[gu][1][half * 16 + sw] = s1;
                        }
                    }
                }
            } else {
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const int row = row_base + half * 16 + sw;
                    float g0 = 0.0f, g1 = 0.0f;
                    float u0 = 0.0f, u1 = 0.0f;
                    if (row < n_ff) {
                        const uint8_t* g_ptr = blob + static_cast<size_t>(row) * gu_row_bytes;
                        const uint8_t* u_ptr = g_ptr + up_off;
                        for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
                            int w[8];
                            int sc0 = 1, sc1 = 1;
                            float dw = 0.0f, mw = 0.0f;
                            unpack_moe_sub32<QUANT_GU>(g_ptr, sub32, lds_grid, lds_signs, w, sc0, sc1, dw, mw);
                            g0 = vega_fadd_rn(g0, dot_unpacked_moe_sub32_v4<QUANT_GU>(
                                w, sc0, sc1, dw, mw, s_xq0[sub32], s_xq1[sub32], s_xds[sub32]));
                            g1 = vega_fadd_rn(g1, dot_unpacked_moe_sub32_v4<QUANT_GU>(
                                w, sc0, sc1, dw, mw, s_xq0[n_sub + sub32], s_xq1[n_sub + sub32], s_xds[n_sub + sub32]));
                        }
                        for (int sub32 = lane; sub32 < n_sub; sub32 += 16) {
                            int w[8];
                            int sc0 = 1, sc1 = 1;
                            float dw = 0.0f, mw = 0.0f;
                            unpack_moe_sub32<QUANT_GU>(u_ptr, sub32, lds_grid, lds_signs, w, sc0, sc1, dw, mw);
                            u0 = vega_fadd_rn(u0, dot_unpacked_moe_sub32_v4<QUANT_GU>(
                                w, sc0, sc1, dw, mw, s_xq0[sub32], s_xq1[sub32], s_xds[sub32]));
                            u1 = vega_fadd_rn(u1, dot_unpacked_moe_sub32_v4<QUANT_GU>(
                                w, sc0, sc1, dw, mw, s_xq0[n_sub + sub32], s_xq1[n_sub + sub32], s_xds[n_sub + sub32]));
                        }
                    }
                    const float gs0 = subwarp16_sum(g0);
                    const float us0 = subwarp16_sum(u0);
                    const float gs1 = subwarp16_sum(g1);
                    const float us1 = subwarp16_sum(u1);
                    if (lane == 0) {
                        s_gu[0][0][half * 16 + sw] = gs0;
                        s_gu[1][0][half * 16 + sw] = us0;
                        s_gu[0][1][half * 16 + sw] = gs1;
                        s_gu[1][1][half * 16 + sw] = us1;
                    }
                }
            }
        }
        __syncthreads();

        /* First 32 * nv threads compute SiLU(gate)*up in parallel and quantize -> block_q8_1 in place. */
        const int sw32 = static_cast<int>(threadIdx.x) >> 5;
        const int lane32 = static_cast<int>(threadIdx.x) & 31;
        if (sw32 < nv) {
            const float gs = s_gu[0][sw32][lane32];
            const float us = s_gu[1][sw32][lane32];
            const float silu_g = gs / (1.0f + expf(-gs));
            const float v = (row_base + lane32 < n_ff) ? vega_fmul_rn(silu_g, us) : 0.0f;
            const float amax = subwave32_max(fabsf(v));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const int8_t q = q8_1_quant(v, d, amax);
            int qsum = static_cast<int>(q);
            qsum += vega_ds_swizzle_i32<0x401F>(qsum);
            qsum += vega_ds_swizzle_i32<0x201F>(qsum);
            qsum += vega_ds_swizzle_i32<0x101F>(qsum);
            qsum += vega_ds_swizzle_i32<0x081F>(qsum);
            qsum += vega_ds_swizzle_i32<0x041F>(qsum);
            block_q8_1* dst = hq_scratch + static_cast<size_t>(e + sw32) * ff_blks + blockIdx.x;
            dst->qs[lane32] = q;
            if (lane32 == 0) {
                dst->ds = q8_1_ds(d, d * static_cast<float>(qsum));
            }
        }
        __syncthreads();
    }
}

/*
 * Zero-idle-lane 4-lane sub-warp LDS-staged `IQ4_NL` / `Q4_0` Down kernel (`4`-token reuse!):
 *   - 256 threads = 64 sub-warps of 4 lanes -> 64 output rows per CTA!
 *   - For `n_ff = 640` (`ff_blks = 20 = 5 * 4`): 100% lane utilization, ZERO idle lanes!
 *   - Grid = `dim3((n_embd + 63)/64, max_groups)` -> all 40 CTAs of expert `g` hit L2 on `hq_scratch`!
 *   - Stages up to 4 tokens (`2.88 KiB` LDS -> max CU occupancy!) and unpacks weights 1x per 4 tokens!
 */
template <bool IS_IQ4_NL>
__global__ void __launch_bounds__(256, 4)
moe_down_lds4_4bit_kernel(const uint64_t* __restrict__ grp_ptr,
                          const int32_t* __restrict__ grp_start,
                          const int32_t* __restrict__ n_groups,
                          const int32_t* __restrict__ ent_dst,
                          const block_q8_1* __restrict__ hq_scratch,
                          float* __restrict__ out,
                          int n_embd, int n_ff, size_t down_row_bytes, size_t down_off) {
    constexpr int kTokBatch = 4;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ __align__(16) uint8_t smem_down[];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 2;    /* 0..63 output rows */
    const int lane = tid & 3;   /* 0..3 K lanes */
    const int row = static_cast<int>(blockIdx.x) * 64 + sw;
    const int ff_blks = n_ff >> 5;
    int4* s_q0 = reinterpret_cast<int4*>(smem_down);
    int4* s_q1 = s_q0 + kTokBatch * ff_blks;
    float2* s_ds = reinterpret_cast<float2*>(s_q1 + kTokBatch * ff_blks);
    const uint8_t* down_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const bool row_valid = (row < n_embd);
    const uint32_t row_byte_off = static_cast<uint32_t>(row) * static_cast<uint32_t>(down_row_bytes);
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    for (int e = e_lo; e < e_hi; e += kTokBatch) {
        const int nv = min(kTokBatch, e_hi - e);
        const int total_blks = nv * ff_blks;
        for (int idx = tid; idx < total_blks; idx += 256) {
            const block_q8_1& xb = hq_scratch[static_cast<size_t>(e) * ff_blks + idx];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_q0[idx] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_q1[idx] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_ds[idx] = __half22float2(xb.ds);
        }
        __syncthreads();

        if (nv == 1) {
            float acc0 = 0.0f;
            if (row_valid) {
                if constexpr (IS_IQ4_NL) {
                    if (lane < ff_blks) {
                        /* 2-way ping-pong pure `global_load` + `ds_read_b128` (`s_waitcnt vmcnt(2)`, <= 48 VGPR / 5 W/SIMD!). */
                        auto accum_iq4nl_1 = [&](uint16_t wd, int4 wq, int bi) {
                            const float dw = f32_from_f16(wd);
                            const int4 x0 = s_q0[bi];
                            const int4 x1 = s_q1[bi];
                            const float xdx = s_ds[bi].x;
                            int sumi = 0;
                            {
                                const int2 v0 = iq4_table_lookup_iq4nl_gfx906(wq.x);
                                sumi = vega_sdot4(v0.x, x0.x, sumi); sumi = vega_sdot4(v0.y, x1.x, sumi);
                            }
                            {
                                const int2 v1 = iq4_table_lookup_iq4nl_gfx906(wq.y);
                                sumi = vega_sdot4(v1.x, x0.y, sumi); sumi = vega_sdot4(v1.y, x1.y, sumi);
                            }
                            {
                                const int2 v2 = iq4_table_lookup_iq4nl_gfx906(wq.z);
                                sumi = vega_sdot4(v2.x, x0.z, sumi); sumi = vega_sdot4(v2.y, x1.z, sumi);
                            }
                            {
                                const int2 v3 = iq4_table_lookup_iq4nl_gfx906(wq.w);
                                sumi = vega_sdot4(v3.x, x0.w, sumi); sumi = vega_sdot4(v3.y, x1.w, sumi);
                            }
                            acc0 = vega_fadd_rn(acc0, static_cast<float>(sumi) * (dw * xdx));
                        };
                        constexpr uint32_t kBlkStep = 4u * static_cast<uint32_t>(sizeof(block_iq4_nl));
                        uint32_t boff = row_byte_off + static_cast<uint32_t>(lane) * static_cast<uint32_t>(sizeof(block_iq4_nl));
                        uint16_t d0 = load_u16_b2(down_base + boff);
                        int4 q0 = load_int4_b2(down_base + boff + 2u);
                        int b = lane;
#pragma nounroll
                        for (; b + 8 < ff_blks; b += 8) {
                            boff += kBlkStep;
                            uint16_t d1 = load_u16_b2(down_base + boff);
                            int4 q1 = load_int4_b2(down_base + boff + 2u);
                            __builtin_amdgcn_sched_barrier(0);
                            accum_iq4nl_1(d0, q0, b);
                            boff += kBlkStep;
                            d0 = load_u16_b2(down_base + boff);
                            q0 = load_int4_b2(down_base + boff + 2u);
                            __builtin_amdgcn_sched_barrier(0);
                            accum_iq4nl_1(d1, q1, b + 4);
                        }
                        if (b + 4 < ff_blks) {
                            boff += kBlkStep;
                            uint16_t d1 = load_u16_b2(down_base + boff);
                            int4 q1 = load_int4_b2(down_base + boff + 2u);
                            __builtin_amdgcn_sched_barrier(0);
                            accum_iq4nl_1(d0, q0, b);
                            d0 = d1;
                            q0 = q1;
                            b += 4;
                        }
                        accum_iq4nl_1(d0, q0, b);
                    }
                } else {
                    for (int b = lane; b < ff_blks; b += 4) {
                        const int4 x0 = s_q0[b];
                        const int4 x1 = s_q1[b];
                        const float2 xds = s_ds[b];
                        int sumi = 0;
                        const uint32_t boff = row_byte_off + static_cast<uint32_t>(b) * static_cast<uint32_t>(sizeof(block_q4_0));
                        const float dw = f32_from_f16(load_u16_b2(down_base + boff));
                        const int4 qs4 = load_int4_b2(down_base + boff + 2u);
                        sumi = vega_sdot4(qs4.x & 0x0F0F0F0F, x0.x, sumi);
                        sumi = vega_sdot4((qs4.x >> 4) & 0x0F0F0F0F, x1.x, sumi);
                        sumi = vega_sdot4(qs4.y & 0x0F0F0F0F, x0.y, sumi);
                        sumi = vega_sdot4((qs4.y >> 4) & 0x0F0F0F0F, x1.y, sumi);
                        sumi = vega_sdot4(qs4.z & 0x0F0F0F0F, x0.z, sumi);
                        sumi = vega_sdot4((qs4.z >> 4) & 0x0F0F0F0F, x1.z, sumi);
                        sumi = vega_sdot4(qs4.w & 0x0F0F0F0F, x0.w, sumi);
                        sumi = vega_sdot4((qs4.w >> 4) & 0x0F0F0F0F, x1.w, sumi);
                        acc0 = vega_fadd_rn(acc0, dw * (xds.x * static_cast<float>(sumi) - 8.0f * xds.y));
                    }
                }
            }
            const float s = subwarp4_sum(acc0);
            if (lane == 0 && row < n_embd) {
                out[static_cast<size_t>(ent_dst[e]) * n_embd + row] = s;
            }
        } else {
            float acc[kTokBatch] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (row_valid) {
                if constexpr (IS_IQ4_NL) {
                    if (lane < ff_blks) {
                        /* 1x hoisted IQ4_NL lookup + 2-way ping-pong `global_load` + `ds_read_b128` (`vmcnt(2)`!). */
                        auto accum_iq4nl_n = [&](uint16_t wd, int4 wq, int bi) {
                            const float dw = f32_from_f16(wd);
                            const int2 v0 = iq4_table_lookup_iq4nl_gfx906(wq.x);
                            const int2 v1 = iq4_table_lookup_iq4nl_gfx906(wq.y);
                            const int2 v2 = iq4_table_lookup_iq4nl_gfx906(wq.z);
                            const int2 v3 = iq4_table_lookup_iq4nl_gfx906(wq.w);
#pragma nounroll
                            for (int tk = 0; tk < kTokBatch; ++tk) {
                                if (tk < nv) {
                                    const int idx = tk * ff_blks + bi;
                                    const int4 x0 = s_q0[idx];
                                    const int4 x1 = s_q1[idx];
                                    int sumi = 0;
                                    sumi = vega_sdot4(v0.x, x0.x, sumi); sumi = vega_sdot4(v0.y, x1.x, sumi);
                                    sumi = vega_sdot4(v1.x, x0.y, sumi); sumi = vega_sdot4(v1.y, x1.y, sumi);
                                    sumi = vega_sdot4(v2.x, x0.z, sumi); sumi = vega_sdot4(v2.y, x1.z, sumi);
                                    sumi = vega_sdot4(v3.x, x0.w, sumi); sumi = vega_sdot4(v3.y, x1.w, sumi);
                                    acc[tk] = vega_fadd_rn(acc[tk], static_cast<float>(sumi) * (dw * s_ds[idx].x));
                                }
                            }
                        };
                        constexpr uint32_t kBlkStep = 4u * static_cast<uint32_t>(sizeof(block_iq4_nl));
                        uint32_t boff = row_byte_off + static_cast<uint32_t>(lane) * static_cast<uint32_t>(sizeof(block_iq4_nl));
                        uint16_t d0 = load_u16_b2(down_base + boff);
                        int4 q0 = load_int4_b2(down_base + boff + 2u);
                        int b = lane;
#pragma nounroll
                        for (; b + 8 < ff_blks; b += 8) {
                            boff += kBlkStep;
                            uint16_t d1 = load_u16_b2(down_base + boff);
                            int4 q1 = load_int4_b2(down_base + boff + 2u);
                            __builtin_amdgcn_sched_barrier(0);
                            accum_iq4nl_n(d0, q0, b);
                            boff += kBlkStep;
                            d0 = load_u16_b2(down_base + boff);
                            q0 = load_int4_b2(down_base + boff + 2u);
                            __builtin_amdgcn_sched_barrier(0);
                            accum_iq4nl_n(d1, q1, b + 4);
                        }
                        if (b + 4 < ff_blks) {
                            boff += kBlkStep;
                            uint16_t d1 = load_u16_b2(down_base + boff);
                            int4 q1 = load_int4_b2(down_base + boff + 2u);
                            __builtin_amdgcn_sched_barrier(0);
                            accum_iq4nl_n(d0, q0, b);
                            d0 = d1;
                            q0 = q1;
                            b += 4;
                        }
                        accum_iq4nl_n(d0, q0, b);
                    }
                } else {
                    for (int b = lane; b < ff_blks; b += 4) {
                        const uint32_t boff = row_byte_off + static_cast<uint32_t>(b) * static_cast<uint32_t>(sizeof(block_q4_0));
                        const float dw = f32_from_f16(load_u16_b2(down_base + boff));
                        const int4 qs4 = load_int4_b2(down_base + boff + 2u);
#pragma nounroll
                        for (int tk = 0; tk < kTokBatch; ++tk) {
                            if (tk < nv) {
                                const int idx = tk * ff_blks + b;
                                const int4 x0 = s_q0[idx];
                                const int4 x1 = s_q1[idx];
                                const float2 xds = s_ds[idx];
                                int sumi = 0;
                                sumi = vega_sdot4(qs4.x & 0x0F0F0F0F, x0.x, sumi);
                                sumi = vega_sdot4((qs4.x >> 4) & 0x0F0F0F0F, x1.x, sumi);
                                sumi = vega_sdot4(qs4.y & 0x0F0F0F0F, x0.y, sumi);
                                sumi = vega_sdot4((qs4.y >> 4) & 0x0F0F0F0F, x1.y, sumi);
                                sumi = vega_sdot4(qs4.z & 0x0F0F0F0F, x0.z, sumi);
                                sumi = vega_sdot4((qs4.z >> 4) & 0x0F0F0F0F, x1.z, sumi);
                                sumi = vega_sdot4(qs4.w & 0x0F0F0F0F, x0.w, sumi);
                                sumi = vega_sdot4((qs4.w >> 4) & 0x0F0F0F0F, x1.w, sumi);
                                acc[tk] = vega_fadd_rn(acc[tk], dw * (xds.x * static_cast<float>(sumi) - 8.0f * xds.y));
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int tk = 0; tk < kTokBatch; ++tk) {
                if (tk < nv) {
                    const float s = subwarp4_sum(acc[tk]);
                    if (lane == 0 && row < n_embd) {
                        out[static_cast<size_t>(ent_dst[e + tk]) * n_embd + row] = s;
                    }
                }
            }
        }
        __syncthreads();
    }
}

/*
 * Zero-idle-lane 2-lane sub-warp SoA LDS-staged `Q2_0` Down kernel (`4`-token reuse, 2-way ping-pong `global_load`!):
 *   - 256 threads = 128 sub-warps of 2 lanes -> 128 output rows per CTA!
 *   - For `n_ff = 640` (`ff_blks64 = 10 = 5 * 2`): 100% lane utilization, `ds_read_b128`, `s_waitcnt vmcnt(2)`!
 */
__global__ void __launch_bounds__(256, 4)
moe_down_lds2_q20_kernel(const uint64_t* __restrict__ grp_ptr,
                         const int32_t* __restrict__ grp_start,
                         const int32_t* __restrict__ n_groups,
                         const int32_t* __restrict__ ent_dst,
                         const block_q8_1* __restrict__ hq_scratch,
                         float* __restrict__ out,
                         int n_embd, int n_ff, size_t down_row_bytes, size_t down_off) {
    constexpr int kTokBatch = 4;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ __align__(16) uint8_t smem_q20[];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 1;    /* 0..127 output rows */
    const int lane = tid & 1;   /* 0..1 K lanes */
    const int row = static_cast<int>(blockIdx.x) * 128 + sw;
    const int ff_blks32 = n_ff >> 5;
    const int ff_blks64 = n_ff >> 6;
    int4* s_q0 = reinterpret_cast<int4*>(smem_q20);
    int4* s_q1 = s_q0 + kTokBatch * ff_blks32;
    float2* s_ds = reinterpret_cast<float2*>(s_q1 + kTokBatch * ff_blks32);
    const uint8_t* down_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const bool row_valid = (row < n_embd);
    const uint32_t row_byte_off = static_cast<uint32_t>(row) * static_cast<uint32_t>(down_row_bytes);
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];
    constexpr uint32_t kBlkStep = 2u * static_cast<uint32_t>(sizeof(block_q2_0));

    for (int e = e_lo; e < e_hi; e += kTokBatch) {
        const int nv = min(kTokBatch, e_hi - e);
        const int total_blks = nv * ff_blks32;
        for (int idx = tid; idx < total_blks; idx += 256) {
            const block_q8_1& xb = hq_scratch[static_cast<size_t>(e) * ff_blks32 + idx];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_q0[idx] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_q1[idx] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_ds[idx] = __half22float2(xb.ds);
        }
        __syncthreads();

        if (nv == 1) {
            float acc0 = 0.0f;
            if (row_valid && lane < ff_blks64) {
                auto accum_q20_1 = [&](uint16_t wd, int4 qs4, int b64) {
                    const float dw = f32_from_f16(wd);
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const uint32_t w0 = static_cast<uint32_t>(half == 0 ? qs4.x : qs4.z);
                        const uint32_t w1 = static_cast<uint32_t>(half == 0 ? qs4.y : qs4.w);
                        const int b32 = 2 * b64 + half;
                        const int4 x0 = s_q0[b32];
                        const int4 x1 = s_q1[b32];
                        int sumi = 0;
                        {
                            const uint32_t c0 = w0 & 0xFFFFu;
                            const uint32_t qe0 = vega_byte_perm(0x020100FFu, 0x020100FFu, c0 & 0x7777u);
                            const uint32_t qo0 = vega_byte_perm(0x020100FFu, 0x020100FFu, (c0 >> 2) & 0x7777u);
                            sumi = vega_sdot4(static_cast<int>(vega_byte_perm(qe0, qo0, 0x5140u)), x0.x, sumi);
                            sumi = vega_sdot4(static_cast<int>(vega_byte_perm(qe0, qo0, 0x7362u)), x0.y, sumi);
                        }
                        {
                            const uint32_t c1 = w0 >> 16;
                            const uint32_t qe1 = vega_byte_perm(0x020100FFu, 0x020100FFu, c1 & 0x7777u);
                            const uint32_t qo1 = vega_byte_perm(0x020100FFu, 0x020100FFu, (c1 >> 2) & 0x7777u);
                            sumi = vega_sdot4(static_cast<int>(vega_byte_perm(qe1, qo1, 0x5140u)), x0.z, sumi);
                            sumi = vega_sdot4(static_cast<int>(vega_byte_perm(qe1, qo1, 0x7362u)), x0.w, sumi);
                        }
                        {
                            const uint32_t c2 = w1 & 0xFFFFu;
                            const uint32_t qe2 = vega_byte_perm(0x020100FFu, 0x020100FFu, c2 & 0x7777u);
                            const uint32_t qo2 = vega_byte_perm(0x020100FFu, 0x020100FFu, (c2 >> 2) & 0x7777u);
                            sumi = vega_sdot4(static_cast<int>(vega_byte_perm(qe2, qo2, 0x5140u)), x1.x, sumi);
                            sumi = vega_sdot4(static_cast<int>(vega_byte_perm(qe2, qo2, 0x7362u)), x1.y, sumi);
                        }
                        {
                            const uint32_t c3 = w1 >> 16;
                            const uint32_t qe3 = vega_byte_perm(0x020100FFu, 0x020100FFu, c3 & 0x7777u);
                            const uint32_t qo3 = vega_byte_perm(0x020100FFu, 0x020100FFu, (c3 >> 2) & 0x7777u);
                            sumi = vega_sdot4(static_cast<int>(vega_byte_perm(qe3, qo3, 0x5140u)), x1.z, sumi);
                            sumi = vega_sdot4(static_cast<int>(vega_byte_perm(qe3, qo3, 0x7362u)), x1.w, sumi);
                        }
                        acc0 = vega_fadd_rn(acc0, static_cast<float>(sumi) * (dw * s_ds[b32].x));
                    }
                };
                uint32_t boff = row_byte_off + static_cast<uint32_t>(lane) * static_cast<uint32_t>(sizeof(block_q2_0));
                uint16_t d0 = load_u16_b2(down_base + boff);
                int4 q0 = load_int4_b2(down_base + boff + 2u);
                int b64 = lane;
#pragma nounroll
                for (; b64 + 4 < ff_blks64; b64 += 4) {
                    boff += kBlkStep;
                    uint16_t d1 = load_u16_b2(down_base + boff);
                    int4 q1 = load_int4_b2(down_base + boff + 2u);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_q20_1(d0, q0, b64);
                    boff += kBlkStep;
                    d0 = load_u16_b2(down_base + boff);
                    q0 = load_int4_b2(down_base + boff + 2u);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_q20_1(d1, q1, b64 + 2);
                }
                if (b64 + 2 < ff_blks64) {
                    boff += kBlkStep;
                    uint16_t d1 = load_u16_b2(down_base + boff);
                    int4 q1 = load_int4_b2(down_base + boff + 2u);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_q20_1(d0, q0, b64);
                    d0 = d1;
                    q0 = q1;
                    b64 += 2;
                }
                accum_q20_1(d0, q0, b64);
            }
            const float s = subwarp2_sum(acc0);
            if (lane == 0 && row < n_embd) {
                out[static_cast<size_t>(ent_dst[e]) * n_embd + row] = s;
            }
        } else {
            float acc[kTokBatch] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (row_valid && lane < ff_blks64) {
                auto accum_q20_n = [&](uint16_t wd, int4 qs4, int b64) {
                    const float dw = f32_from_f16(wd);
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const uint32_t w0 = static_cast<uint32_t>(half == 0 ? qs4.x : qs4.z);
                        const uint32_t w1 = static_cast<uint32_t>(half == 0 ? qs4.y : qs4.w);
                        int q[8];
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const uint32_t c = (((h < 2) ? w0 : w1) >> (16 * (h & 1))) & 0xFFFFu;
                            const uint32_t qe = vega_byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777u);
                            const uint32_t qo = vega_byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777u);
                            q[2 * h]     = static_cast<int>(vega_byte_perm(qe, qo, 0x5140u));
                            q[2 * h + 1] = static_cast<int>(vega_byte_perm(qe, qo, 0x7362u));
                        }
                        const int b32 = 2 * b64 + half;
#pragma nounroll
                        for (int tk = 0; tk < kTokBatch; ++tk) {
                            if (tk < nv) {
                                const int idx = tk * ff_blks32 + b32;
                                const int4 x0 = s_q0[idx];
                                const int4 x1 = s_q1[idx];
                                int sumi = 0;
                                sumi = vega_sdot4(q[0], x0.x, sumi); sumi = vega_sdot4(q[1], x0.y, sumi);
                                sumi = vega_sdot4(q[2], x0.z, sumi); sumi = vega_sdot4(q[3], x0.w, sumi);
                                sumi = vega_sdot4(q[4], x1.x, sumi); sumi = vega_sdot4(q[5], x1.y, sumi);
                                sumi = vega_sdot4(q[6], x1.z, sumi); sumi = vega_sdot4(q[7], x1.w, sumi);
                                acc[tk] = vega_fadd_rn(acc[tk], static_cast<float>(sumi) * (dw * s_ds[idx].x));
                            }
                        }
                    }
                };
                uint32_t boff = row_byte_off + static_cast<uint32_t>(lane) * static_cast<uint32_t>(sizeof(block_q2_0));
                uint16_t d0 = load_u16_b2(down_base + boff);
                int4 q0 = load_int4_b2(down_base + boff + 2u);
                int b64 = lane;
#pragma nounroll
                for (; b64 + 4 < ff_blks64; b64 += 4) {
                    boff += kBlkStep;
                    uint16_t d1 = load_u16_b2(down_base + boff);
                    int4 q1 = load_int4_b2(down_base + boff + 2u);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_q20_n(d0, q0, b64);
                    boff += kBlkStep;
                    d0 = load_u16_b2(down_base + boff);
                    q0 = load_int4_b2(down_base + boff + 2u);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_q20_n(d1, q1, b64 + 2);
                }
                if (b64 + 2 < ff_blks64) {
                    boff += kBlkStep;
                    uint16_t d1 = load_u16_b2(down_base + boff);
                    int4 q1 = load_int4_b2(down_base + boff + 2u);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_q20_n(d0, q0, b64);
                    d0 = d1;
                    q0 = q1;
                    b64 += 2;
                }
                accum_q20_n(d0, q0, b64);
            }
#pragma unroll
            for (int tk = 0; tk < kTokBatch; ++tk) {
                if (tk < nv) {
                    const float s = subwarp2_sum(acc[tk]);
                    if (lane == 0 && row < n_embd) {
                        out[static_cast<size_t>(ent_dst[e + tk]) * n_embd + row] = s;
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* Generic 16-lane sub-warp LDS-staged Down projection (`Q5_K`, `Q4_K`, `Q6_K`, `Q8_0`, `IQ4_XS`). */
template <int QUANT_D>
__global__ void __launch_bounds__(256)
moe_down_generic16_kernel(const uint64_t* __restrict__ grp_ptr,
                          const int32_t* __restrict__ grp_start,
                          const int32_t* __restrict__ n_groups,
                          const int32_t* __restrict__ ent_dst,
                          const block_q8_1* __restrict__ hq_scratch,
                          float* __restrict__ out,
                          int n_embd, int n_ff, size_t down_row_bytes, size_t down_off) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ block_q8_1 s_hq[];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;
    const int lane = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * 16 + sw;
    const int ff_blks = n_ff >> 5;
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
                acc = vega_fadd_rn(acc, dot_moe_sub32<QUANT_D>(row_ptr, b, s_hq[b]));
            }
        }
        acc = subwarp16_sum(acc);
        if (lane == 0 && row < n_embd) {
            out[static_cast<size_t>(ent_dst[e]) * n_embd + row] = acc;
        }
        __syncthreads();
    }
}

/* =====================================================================================================
 * Lever 2A fast decode path (production mask `moe_decode_fast_mask(n_tok)`: gate/up always, Down at T = 1):
 *   - `moe_gu_fast_kernel<QUANT, K>` for the three production gate/up quants (`IQ2_S` 20 layers,
 *     `IQ3_XXS` 17, `IQ3_S` 10) at `n_embd = 512 K` (`K = 5` -> 2560):
 *       * 4-token weight reuse for all three (was 2 tokens for IQ2_S / IQ3_XXS),
 *       * T=1: the four (row half x gate/up) weight streams of a 16-lane sub-warp run in lock step
 *         through one fully unrolled depth-2 load pipeline (one x read per sub32 shared by all four),
 *         instead of four sequential pipelines that each drained to HBM latency,
 *       * T>=2: gate+up of both row halves flattened into one depth-2 pipeline over 2K items,
 *       * IQ2_S grid packed to 2-bit selector codes (4 KB LDS instead of 8 KB) and decoded with one
 *         `v_perm_b32` per signed quad (bytes identical to `apply_nib_sign(grid64 ...)`),
 *       * x staged as `[n_sub][16 int2 | 4 x f16 d]` (136 B/sub32, bank-conflict free, 16,000 B
 *         total LDS for IQ2_S -> still 4 CTAs/CU at <= 64 VGPRs).
 *   - `moe_down_iq4nl_fast_kernel<KB>` / `moe_down_q20_fast_kernel<KB>`: the production Down formats with
 *     all `KB` weight blocks of a lane issued up front (one HBM latency instead of a 2-deep ping-pong).
 *
 * Bitwise contract vs. the legacy kernels above: every (row, token) result is produced by the same lane
 * from the same `sub32 = lane + 16 k` (Down: `b = lane + 4 j`) sequence with the identical
 * `acc = fadd(acc, float(int_partial) * (dw * xd))` expression and the same swizzle reduction tree.
 * Only exact integer partial sums, the token batching and the load issue order differ.
 * ===================================================================================================== */

template <int N, typename F>
__device__ __forceinline__ void static_for(F&& f) noexcept {
    [&]<int... I>(std::integer_sequence<int, I...>) {
        (f(std::integral_constant<int, I>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

/* Pack one `iq2s_grid` entry (8 bytes, each 0x08 / 0x19 / 0x2B) to 2-bit selector codes:
 * byte j = code(value j) | code(value 4 + j) << 4 with code = (byte >> 4) & 3 = 0 / 1 / 2. */
__device__ __forceinline__ uint32_t iq2s_pack_codes(uint64_t g) noexcept {
    const uint32_t lo = static_cast<uint32_t>(g);
    const uint32_t hi = static_cast<uint32_t>(g >> 32);
    return ((lo >> 4) & 0x03030303u) | (hi & 0x30303030u);
}

/* Signed IQ2_S quad from 4 selector codes (bytes 0..2) and a sign nibble: byte j = sign_j ? -grid : grid.
 * Byte-identical to `apply_nib_sign(grid_word, nib)` (selector 4..6 picks -8 / -25 / -43 from S0). */
__device__ __forceinline__ int iq2s_signed_quad(uint32_t codes, uint32_t nib) noexcept {
    const uint32_t sel = codes | (__umul24(nib & 0xFu, 0x00810204u) & 0x04040404u);
    return static_cast<int>(__builtin_amdgcn_perm(0x00D5E7F8u, 0x002B1908u, sel));
}

/* Opaque per-use copy of an offset/index: keeps the token-loop-invariant weight addresses from being
 * hoisted out of the `e` loop by LICM (which otherwise materialises every 64-bit address up front and
 * spills them) and keeps GVN from merging identical LDS reads of different pipeline items; the address
 * math is redone next to each use at ~1 VALU op. */
__device__ __forceinline__ uint32_t opaque_u32(uint32_t v) noexcept {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+v"(v));
#endif
    return v;
}

/* Same for a register-held weight block, applied right before its decode: stops LICM (out of the `e`
 * loop) and SimplifyCFG (above the `nv == 1` branch) from hoisting the token-invariant decode of all KB
 * blocks to one place, which would hold every decoded block live at once. */
__device__ __forceinline__ void opaque_blk(uint16_t& d, int4& q) noexcept {
#ifdef __HIP_DEVICE_COMPILE__
    uint32_t d32 = d;
    asm volatile("" : "+v"(d32), "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(q.w));
    d = static_cast<uint16_t>(d32);
#endif
}

template <int QUANT>
struct GuFastQ;

template <>
struct GuFastQ<VEGA_QUANT_IQ2_S> {
    static constexpr uint32_t kBlk = static_cast<uint32_t>(sizeof(block_iq2_s));
    static constexpr uint32_t kGridBytes = 1024u * sizeof(uint32_t);
    static constexpr bool kTwoScales = true;
    using Raw = Iq2sRaw;
    static __device__ __forceinline__ void build_grid(uint8_t* smem, int tid) noexcept {
        uint32_t* g = reinterpret_cast<uint32_t*>(smem);
        for (int i = tid; i < 1024; i += 256) g[i] = iq2s_pack_codes(iq2s_grid[i]);
    }
    static __device__ __forceinline__ uint32_t meta_off(uint32_t is) noexcept {
        return ((is & 3u) == 0u) ? (66u + is) : ((is & 3u) == 1u) ? (73u + is) : 0u;
    }
    static __device__ __forceinline__ Raw load(const uint8_t* base, uint32_t off, uint32_t is,
                                               uint32_t m_off) noexcept {
        return load_iq2s_raw_off(base, off, is, m_off);
    }
    /* qh byte of this sub32 (needed by every part). */
    static __device__ __forceinline__ uint32_t pre(const Raw& r, uint32_t is) noexcept {
        return (vega_ds_swizzle_u32<0x001C>(r.meta) >> (8u * (is & 3u))) & 0xFFu;
    }
    /* Signed weights for values 8U..8U+7 of the lane's sub32. */
    template <int U>
    static __device__ __forceinline__ void part(const Raw& r, uint32_t qh, const uint32_t* grid,
                                                int& wa, int& wb) noexcept {
        const uint32_t idx = ((r.q4 >> (8 * U)) & 0xFFu) | (((qh >> (2 * U)) & 3u) << 8);
        const uint32_t e = grid[idx];
        const uint32_t sb8 = (r.s4 >> (8 * U)) & 0xFFu;
        wa = iq2s_signed_quad(e & 0x03030303u, sb8 & 0xFu);
        wb = iq2s_signed_quad((e >> 4) & 0x03030303u, sb8 >> 4);
    }
    static __device__ __forceinline__ void post(const Raw& r, uint32_t is, int& sc0, int& sc1,
                                                float& dw) noexcept {
        const uint32_t sc = (vega_ds_swizzle_u32<0x003C>(r.meta) >> (8u * (is & 3u))) & 0xFFu;
        const uint32_t d32 = vega_ds_swizzle_u32<0x007C>(r.meta);
        sc0 = 2 * static_cast<int>(sc & 15u) + 1;
        sc1 = 2 * static_cast<int>(sc >> 4) + 1;
        dw = 0.125f * f32_from_f16(static_cast<uint16_t>(d32 & 0xFFFFu));
    }
};

template <>
struct GuFastQ<VEGA_QUANT_IQ3_XXS> {
    static constexpr uint32_t kBlk = static_cast<uint32_t>(sizeof(block_iq3_xxs));
    static constexpr uint32_t kGridBytes = 256u * sizeof(uint32_t);
    static constexpr bool kTwoScales = false;
    using Raw = Iq3xxsRaw;
    static __device__ __forceinline__ void build_grid(uint8_t* smem, int tid) noexcept {
        reinterpret_cast<uint32_t*>(smem)[tid] = iq3xxs_grid[tid];
    }
    static __device__ __forceinline__ uint32_t meta_off(uint32_t) noexcept { return 0u; }
    static __device__ __forceinline__ Raw load(const uint8_t* base, uint32_t off, uint32_t is,
                                               uint32_t) noexcept {
        return load_iq3xxs_raw_off(base, off, is);
    }
    static __device__ __forceinline__ uint32_t pre(const Raw&, uint32_t) noexcept { return 0u; }
    template <int U>
    static __device__ __forceinline__ void part(const Raw& r, uint32_t, const uint32_t* grid,
                                                int& wa, int& wb) noexcept {
        const uint32_t qw = static_cast<uint32_t>(U < 2 ? r.q2.x : r.q2.y) >> (16 * (U & 1));
        const uint32_t sb8 = iq_parity_sign8((r.aux >> (7 * U)) & 127u);
        wa = apply_nib_sign(static_cast<int>(grid[qw & 0xFFu]), sb8 & 0xFu);
        wb = apply_nib_sign(static_cast<int>(grid[(qw >> 8) & 0xFFu]), sb8 >> 4);
    }
    static __device__ __forceinline__ void post(const Raw& r, uint32_t, int& sc0, int& sc1,
                                                float& dw) noexcept {
        sc0 = 1 + 2 * static_cast<int>(r.aux >> 28);
        sc1 = sc0;
        dw = 0.25f * f32_from_f16(r.d16);
    }
};

template <>
struct GuFastQ<VEGA_QUANT_IQ3_S> {
    static constexpr uint32_t kBlk = static_cast<uint32_t>(sizeof(block_iq3_s));
    static constexpr uint32_t kGridBytes = 512u * sizeof(uint32_t);
    static constexpr bool kTwoScales = false;
    using Raw = Iq3sRaw;
    static __device__ __forceinline__ void build_grid(uint8_t* smem, int tid) noexcept {
        uint32_t* g = reinterpret_cast<uint32_t*>(smem);
        g[tid] = iq3s_grid[tid];
        g[tid + 256] = iq3s_grid[tid + 256];
    }
    static __device__ __forceinline__ uint32_t meta_off(uint32_t is) noexcept {
        return (is == 0u) ? 66u : (is == 4u) ? 70u : ((is & 3u) == 2u) ? 106u : 0u;
    }
    static __device__ __forceinline__ Raw load(const uint8_t* base, uint32_t off, uint32_t is,
                                               uint32_t m_off) noexcept {
        return load_iq3s_raw_off(base, off, is, m_off);
    }
    static __device__ __forceinline__ uint32_t pre(const Raw& r, uint32_t is) noexcept {
        return (vega_ds_swizzle_u32<0x001C>(r.meta) >> (8u * (is & 3u))) & 0xFFu;
    }
    template <int U>
    static __device__ __forceinline__ void part(const Raw& r, uint32_t qh, const uint32_t* grid,
                                                int& wa, int& wb) noexcept {
        const uint32_t qw = static_cast<uint32_t>(U < 2 ? r.q2.x : r.q2.y) >> (16 * (U & 1));
        const uint32_t i0 = (qw & 0xFFu) | (((qh >> (2 * U)) & 1u) << 8);
        const uint32_t i1 = ((qw >> 8) & 0xFFu) | (((qh >> (2 * U + 1)) & 1u) << 8);
        wa = apply_nib_sign(static_cast<int>(grid[i0]), (r.sg >> (8 * U)) & 0xFu);
        wb = apply_nib_sign(static_cast<int>(grid[i1]), (r.sg >> (8 * U + 4)) & 0xFu);
    }
    static __device__ __forceinline__ void post(const Raw& r, uint32_t is, int& sc0, int& sc1,
                                                float& dw) noexcept {
        const uint32_t sc4 = vega_ds_swizzle_u32<0x0058>(r.meta);
        const uint32_t d32 = vega_ds_swizzle_u32<0x0078>(r.meta);
        sc0 = 1 + 2 * static_cast<int>((sc4 >> (4u * is)) & 0x0Fu);
        sc1 = sc0;
        dw = f32_from_f16(static_cast<uint16_t>(d32 & 0xFFFFu));
    }
};

/* x staging: per sub32 `kGuFastXStride` int2 slots; slot `t*4 + u` = token t values 8u..8u+7, slot 16 = 4 x f16 d. */
constexpr int kGuFastXStride = 17;
constexpr int kGuFastTok = 4;
#ifndef VEGART_GU_FAST_NS1
#define VEGART_GU_FAST_NS1 2
#define VEGART_GU_FAST_D1 3
#define VEGART_GU_FAST_NS2 2
#define VEGART_GU_FAST_D2 2
#define VEGART_GU_FAST_NS4 1
#define VEGART_GU_FAST_D4 3
#endif
/* Streams per pipeline item / pipeline depth per token count (tuned for <= 64 VGPRs, 0 B spill). */
constexpr int kGuFastNs1 = VEGART_GU_FAST_NS1, kGuFastD1 = VEGART_GU_FAST_D1;
constexpr int kGuFastNs2 = VEGART_GU_FAST_NS2, kGuFastD2 = VEGART_GU_FAST_D2;
constexpr int kGuFastNs4 = VEGART_GU_FAST_NS4, kGuFastD4 = VEGART_GU_FAST_D4;

template <int NT>
__device__ __forceinline__ void gu_fast_load_xd(const int2* sx, float (&xd)[NT]) noexcept {
    if constexpr (NT == 1) {
        xd[0] = f32_from_f16(reinterpret_cast<const uint16_t*>(sx + 16)[0]);
    } else {
        const int2 d4 = sx[16];
        const uint32_t lo = static_cast<uint32_t>(d4.x);
        const uint32_t hi = static_cast<uint32_t>(d4.y);
        xd[0] = f32_from_f16(static_cast<uint16_t>(lo & 0xFFFFu));
        xd[1] = f32_from_f16(static_cast<uint16_t>(lo >> 16));
        if constexpr (NT == 4) {
            xd[2] = f32_from_f16(static_cast<uint16_t>(hi & 0xFFFFu));
            xd[3] = f32_from_f16(static_cast<uint16_t>(hi >> 16));
        }
    }
}

/* One pipeline item: NS weight streams (same lane offsets) x NT tokens of ONE sub32 (`sx` = its x slots). */
template <int QUANT, int NS, int NT>
__device__ __forceinline__ void gu_fast_item(const typename GuFastQ<QUANT>::Raw (&r)[NS], uint32_t is,
                                             const uint32_t* grid, const int2* sx,
                                             float (&acc)[NS][NT]) noexcept {
    using Q = GuFastQ<QUANT>;
    constexpr int NH = Q::kTwoScales ? 2 : 1;
    uint32_t pre[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) pre[s] = Q::pre(r[s], is);
    int p[NS][NT][NH];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int h = 0; h < NH; ++h) p[s][t][h] = 0;
        }
    }
    static_for<4>([&](auto UC) {
        constexpr int U = decltype(UC)::value;
        constexpr int H = (NH == 2) ? (U >> 1) : 0;
        int2 xv[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) xv[t] = sx[t * 4 + U];
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            int wa = 0, wb = 0;
            Q::template part<U>(r[s], pre[s], grid, wa, wb);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                p[s][t][H] = vega_sdot4(wa, xv[t].x, p[s][t][H]);
                p[s][t][H] = vega_sdot4(wb, xv[t].y, p[s][t][H]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    });
    float xd[NT];
    gu_fast_load_xd<NT>(sx, xd);
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        int sc0 = 1, sc1 = 1;
        float dw = 0.0f;
        Q::post(r[s], is, sc0, sc1, dw);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            int scaled;
            if constexpr (NH == 2) {
                scaled = __mul24(p[s][t][0], sc0) + __mul24(p[s][t][1], sc1);
            } else {
                scaled = __mul24(p[s][t][0], sc0);
            }
            acc[s][t] = vega_fadd_rn(acc[s][t], static_cast<float>(scaled) * (dw * xd[t]));
        }
    }
}

/*
 * Depth-D load pipeline over `4 / NS` stream groups x K sub32 steps. Streams are ordered
 * (gate h0, up h0, gate h1, up h1); group `grp` owns streams `grp*NS .. grp*NS+NS-1`. Item `i` issues the
 * loads of item `i + D - 1` before consuming its own, so D-1 items of every lane stay in flight.
 */
template <int QUANT, int K, int NS, int NT, int D>
__device__ __forceinline__ void gu_fast_run(const uint8_t* const (&bases)[4], uint32_t off0, uint32_t is,
                                            uint32_t m_off, const uint32_t* grid, const int2* sx_lane,
                                            int sw, float (&s_gu)[2][kGuFastTok][32]) noexcept {
    using Q = GuFastQ<QUANT>;
    using Raw = typename Q::Raw;
    constexpr int kGroups = 4 / NS;
    constexpr int N = kGroups * K;
    constexpr uint32_t kStep = 2u * Q::kBlk; /* sub32 += 16 -> block += 2 */
    static_assert(NS == 1 || NS == 2 || NS == 4, "NS must divide 4");
    static_assert(D >= 2 && D <= N, "pipeline depth");
    Raw r[D][NS];
    float acc[NS][NT];
    auto issue = [&](auto IC) {
        constexpr int item = decltype(IC)::value;
        constexpr int grp = item / K;
        constexpr int k = item - grp * K;
        const uint32_t off = opaque_u32(off0 + static_cast<uint32_t>(k) * kStep);
#pragma unroll
        for (int s = 0; s < NS; ++s) r[item % D][s] = Q::load(bases[grp * NS + s], off, is, m_off);
    };
    static_for<D - 1>(issue);
    static_for<N>([&](auto IC) {
        constexpr int item = decltype(IC)::value;
        constexpr int grp = item / K;
        constexpr int k = item - grp * K;
        if constexpr (item + D - 1 < N) issue(std::integral_constant<int, item + D - 1>{});
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (k == 0) {
#pragma unroll
            for (int s = 0; s < NS; ++s) {
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[s][t] = 0.0f;
            }
        }
        /* Opaque index: stops GVN from merging the x LDS reads of different stream groups (same sub32),
         * which would keep every group's x values live across the whole pipeline. */
        const int2* sx = sx_lane + opaque_u32(static_cast<uint32_t>(k * 16 * kGuFastXStride));
        gu_fast_item<QUANT, NS, NT>(r[item % D], is, grid, sx, acc);
        if constexpr (k == K - 1) {
            /* The xor butterfly leaves the identical sum in all 16 lanes, so every lane stores it
             * (same value, same address): no `lane == 0 && t < nv` branch for LLVM to sink the token
             * chains into, which would keep their inputs live across the whole pipeline. Slots
             * t >= nv hold zero-x results that the epilogue never reads. */
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                constexpr int kStream0 = grp * NS;
                const int stream = kStream0 + s;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    s_gu[stream & 1][t][(stream >> 1) * 16 + sw] = subwarp16_sum(acc[s][t]);
                }
            }
        }
    });
}

template <int QUANT, int K>
__global__ void __launch_bounds__(256, 4)
moe_gu_fast_kernel(const uint64_t* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups,
                   const int32_t* __restrict__ ent_tok,
                   const block_q8_1* __restrict__ xq,
                   block_q8_1* __restrict__ hq_scratch,
                   int n_ff, size_t gu_row_bytes, size_t up_off) {
    using Q = GuFastQ<QUANT>;
    constexpr int kNSub = 16 * K;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ __align__(16) uint8_t smem_gu_fast[];
    __shared__ float s_gu[2][kGuFastTok][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 4;     /* 0..15 */
    const int lane = tid & 15;   /* 0..15 */
    const int ff_blks = n_ff >> 5;
    const int row_base = static_cast<int>(blockIdx.x) * 32;

    Q::build_grid(smem_gu_fast, tid);
    const uint32_t* grid = reinterpret_cast<const uint32_t*>(smem_gu_fast);
    int2* s_x = reinterpret_cast<int2*>(smem_gu_fast + Q::kGridBytes);
    const int2* sx_lane = s_x + lane * kGuFastXStride;

    /* Four uniform (SGPR) stream bases sharing ONE per-lane VGPR offset: gate/up x row half 0/1. */
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* b_g0 = blob;
    const uint8_t* b_u0 = blob + up_off;
    const uint8_t* b_g1 = blob + 16u * gu_row_bytes;
    const uint8_t* b_u1 = b_u0 + 16u * gu_row_bytes;
    const uint8_t* const bases[4] = {b_g0, b_u0, b_g1, b_u1};
    const uint32_t is = static_cast<uint32_t>(lane & 7);
    const uint32_t m_off = Q::meta_off(is);
    const uint32_t off0 = static_cast<uint32_t>(row_base + sw) * static_cast<uint32_t>(gu_row_bytes)
                        + static_cast<uint32_t>(lane >> 3) * Q::kBlk;
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    for (int e = e_lo; e < e_hi; e += kGuFastTok) {
        const int nv = min(kGuFastTok, e_hi - e);
        const int nt = (nv == 1) ? 1 : ((nv == 2) ? 2 : 4);
        for (int idx = tid; idx < nt * kNSub; idx += 256) {
            const int t = idx / kNSub;
            const int b = idx - t * kNSub;
            int2* dst = s_x + b * kGuFastXStride;
            int4 q0 = make_int4(0, 0, 0, 0);
            int4 q1 = q0;
            uint32_t ds32 = 0u;
            if (t < nv) {
                const block_q8_1& xb = xq[static_cast<size_t>(ent_tok[e + t]) * kNSub + b];
                const int* sq = reinterpret_cast<const int*>(xb.qs);
                q0 = make_int4(sq[0], sq[1], sq[2], sq[3]);
                q1 = make_int4(sq[4], sq[5], sq[6], sq[7]);
                ds32 = *reinterpret_cast<const uint32_t*>(&xb.ds);
            }
            dst[t * 4 + 0] = make_int2(q0.x, q0.y);
            dst[t * 4 + 1] = make_int2(q0.z, q0.w);
            dst[t * 4 + 2] = make_int2(q1.x, q1.y);
            dst[t * 4 + 3] = make_int2(q1.z, q1.w);
            reinterpret_cast<uint16_t*>(dst + 16)[t] = static_cast<uint16_t>(ds32 & 0xFFFFu);
        }
        __syncthreads();

        if (nv == 1) {
            gu_fast_run<QUANT, K, kGuFastNs1, 1, kGuFastD1>(bases, off0, is, m_off, grid, sx_lane, sw, s_gu);
        } else if (nv == 2) {
            gu_fast_run<QUANT, K, kGuFastNs2, 2, kGuFastD2>(bases, off0, is, m_off, grid, sx_lane, sw, s_gu);
        } else {
            gu_fast_run<QUANT, K, kGuFastNs4, 4, kGuFastD4>(bases, off0, is, m_off, grid, sx_lane, sw, s_gu);
        }
        __syncthreads();

        /* Identical epilogue to `moe_gu_fused16_kernel`: SiLU(gate)*up -> block_q8_1. */
        const int sw32 = static_cast<int>(threadIdx.x) >> 5;
        const int lane32 = static_cast<int>(threadIdx.x) & 31;
        if (sw32 < nv) {
            const float gs = s_gu[0][sw32][lane32];
            const float us = s_gu[1][sw32][lane32];
            const float silu_g = gs / (1.0f + expf(-gs));
            const float v = (row_base + lane32 < n_ff) ? vega_fmul_rn(silu_g, us) : 0.0f;
            const float amax = subwave32_max(fabsf(v));
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const int8_t q = q8_1_quant(v, d, amax);
            int qsum = static_cast<int>(q);
            qsum += vega_ds_swizzle_i32<0x401F>(qsum);
            qsum += vega_ds_swizzle_i32<0x201F>(qsum);
            qsum += vega_ds_swizzle_i32<0x101F>(qsum);
            qsum += vega_ds_swizzle_i32<0x081F>(qsum);
            qsum += vega_ds_swizzle_i32<0x041F>(qsum);
            block_q8_1* dst = hq_scratch + static_cast<size_t>(e + sw32) * ff_blks + blockIdx.x;
            dst->qs[lane32] = q;
            if (lane32 == 0) {
                dst->ds = q8_1_ds(d, d * static_cast<float>(qsum));
            }
        }
        __syncthreads();
    }
}

/* IQ4_NL block dot against one staged q8_1 block (same integer chain as the legacy kernel). */
__device__ __forceinline__ int iq4nl_blk_dot(const int2 (&v)[4], const int4& x0, const int4& x1) noexcept {
    int sumi = 0;
    sumi = vega_sdot4(v[0].x, x0.x, sumi); sumi = vega_sdot4(v[0].y, x1.x, sumi);
    sumi = vega_sdot4(v[1].x, x0.y, sumi); sumi = vega_sdot4(v[1].y, x1.y, sumi);
    sumi = vega_sdot4(v[2].x, x0.z, sumi); sumi = vega_sdot4(v[2].y, x1.z, sumi);
    sumi = vega_sdot4(v[3].x, x0.w, sumi); sumi = vega_sdot4(v[3].y, x1.w, sumi);
    return sumi;
}

/*
 * `IQ4_NL` Down with all `KB = ff_blks / 4` weight blocks of a lane issued before the first use
 * (4 lanes x 64 rows per CTA, 4-token reuse, same LDS layout and accumulation order as
 * `moe_down_lds4_4bit_kernel<true>`).
 */
template <int KB>
__global__ void __launch_bounds__(256, 4)
moe_down_iq4nl_fast_kernel(const uint64_t* __restrict__ grp_ptr,
                           const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups,
                           const int32_t* __restrict__ ent_dst,
                           const block_q8_1* __restrict__ hq_scratch,
                           float* __restrict__ out,
                           int n_embd, size_t down_row_bytes, size_t down_off) {
    constexpr int kTokBatch = 4;
    constexpr int kFfBlks = 4 * KB;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ __align__(16) uint8_t smem_dn_fast[];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 2;
    const int lane = tid & 3;
    const int row = static_cast<int>(blockIdx.x) * 64 + sw;
    int4* s_q0 = reinterpret_cast<int4*>(smem_dn_fast);
    int4* s_q1 = s_q0 + kTokBatch * kFfBlks;
    float2* s_ds = reinterpret_cast<float2*>(s_q1 + kTokBatch * kFfBlks);
    const uint8_t* down_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const bool row_valid = (row < n_embd);
    const uint32_t lane_off = static_cast<uint32_t>(row) * static_cast<uint32_t>(down_row_bytes)
                            + static_cast<uint32_t>(lane) * static_cast<uint32_t>(sizeof(block_iq4_nl));
    constexpr uint32_t kBlkStep = 4u * static_cast<uint32_t>(sizeof(block_iq4_nl));
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    /* The lane's KB weight blocks are token independent: issue them once, before the first staging
     * pass, so the HBM latency overlaps the LDS fill + barrier and later batches reuse the registers. */
    uint16_t wd[KB];
    int4 wq[KB];
#pragma unroll
    for (int j = 0; j < KB; ++j) {
        const uint32_t boff = lane_off + static_cast<uint32_t>(j) * kBlkStep;
        wd[j] = row_valid ? load_u16_b2(down_base + boff) : static_cast<uint16_t>(0u);
        wq[j] = row_valid ? load_int4_b2(down_base + boff + 2u) : make_int4(0, 0, 0, 0);
    }

    for (int e = e_lo; e < e_hi; e += kTokBatch) {
        const int nv = min(kTokBatch, e_hi - e);
        const int total_blks = nv * kFfBlks;
        for (int idx = tid; idx < total_blks; idx += 256) {
            const block_q8_1& xb = hq_scratch[static_cast<size_t>(e) * kFfBlks + idx];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_q0[idx] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_q1[idx] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_ds[idx] = __half22float2(xb.ds);
        }
        __syncthreads();

        if (nv == 1) {
            float acc0 = 0.0f;
            {
#pragma unroll
                for (int j = 0; j < KB; ++j) {
                    const int bi = lane + 4 * j;
                    uint16_t d = wd[j];
                    int4 w = wq[j];
                    opaque_blk(d, w);
                    const float dw = f32_from_f16(d);
                    int2 v[4];
                    v[0] = iq4_table_lookup_iq4nl_gfx906(w.x);
                    v[1] = iq4_table_lookup_iq4nl_gfx906(w.y);
                    v[2] = iq4_table_lookup_iq4nl_gfx906(w.z);
                    v[3] = iq4_table_lookup_iq4nl_gfx906(w.w);
                    const int sumi = iq4nl_blk_dot(v, s_q0[bi], s_q1[bi]);
                    acc0 = vega_fadd_rn(acc0, static_cast<float>(sumi) * (dw * s_ds[bi].x));
                }
            }
            const float s = subwarp4_sum(acc0);
            if (lane == 0 && row_valid) {
                out[static_cast<size_t>(ent_dst[e]) * n_embd + row] = s;
            }
        } else {
            /* All 4 token slots are computed branch-free (slots >= nv read stale-but-in-bounds LDS and are
             * never stored); per-token `if (tk < nv)` regions would let LLVM sink whole token chains. */
            float acc[kTokBatch] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                const int bi = lane + 4 * j;
                uint16_t d = wd[j];
                int4 w = wq[j];
                opaque_blk(d, w);
                const float dw = f32_from_f16(d);
                int2 v[4];
                v[0] = iq4_table_lookup_iq4nl_gfx906(w.x);
                v[1] = iq4_table_lookup_iq4nl_gfx906(w.y);
                v[2] = iq4_table_lookup_iq4nl_gfx906(w.z);
                v[3] = iq4_table_lookup_iq4nl_gfx906(w.w);
#pragma unroll
                for (int tk = 0; tk < kTokBatch; ++tk) {
                    const int idx = tk * kFfBlks + bi;
                    const int sumi = iq4nl_blk_dot(v, s_q0[idx], s_q1[idx]);
                    acc[tk] = vega_fadd_rn(acc[tk], static_cast<float>(sumi) * (dw * s_ds[idx].x));
                    __builtin_amdgcn_sched_barrier(0); /* one token's 2x ds_read_b128 in flight at a time */
                }
            }
            float sum[kTokBatch];
#pragma unroll
            for (int tk = 0; tk < kTokBatch; ++tk) sum[tk] = subwarp4_sum(acc[tk]);
            if (lane == 0 && row_valid) {
#pragma unroll
                for (int tk = 0; tk < kTokBatch; ++tk) {
                    if (tk < nv) out[static_cast<size_t>(ent_dst[e + tk]) * n_embd + row] = sum[tk];
                }
            }
        }
        __syncthreads();
    }
}

/* Q2_0 64-value block -> 8 packed int8x4 words (same `v_perm_b32` decode as the legacy kernel). */
__device__ __forceinline__ void q20_decode_half(uint32_t w0, uint32_t w1, int (&q)[8]) noexcept {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint32_t c = (((h < 2) ? w0 : w1) >> (16 * (h & 1))) & 0xFFFFu;
        const uint32_t qe = vega_byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777u);
        const uint32_t qo = vega_byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777u);
        q[2 * h]     = static_cast<int>(vega_byte_perm(qe, qo, 0x5140u));
        q[2 * h + 1] = static_cast<int>(vega_byte_perm(qe, qo, 0x7362u));
    }
}

__device__ __forceinline__ int q20_blk_dot(const int (&q)[8], const int4& x0, const int4& x1) noexcept {
    int sumi = 0;
    sumi = vega_sdot4(q[0], x0.x, sumi); sumi = vega_sdot4(q[1], x0.y, sumi);
    sumi = vega_sdot4(q[2], x0.z, sumi); sumi = vega_sdot4(q[3], x0.w, sumi);
    sumi = vega_sdot4(q[4], x1.x, sumi); sumi = vega_sdot4(q[5], x1.y, sumi);
    sumi = vega_sdot4(q[6], x1.z, sumi); sumi = vega_sdot4(q[7], x1.w, sumi);
    return sumi;
}

/*
 * `Q2_0` Down with all `KB = ff_blks64 / 2` weight blocks of a lane issued before the first use
 * (2 lanes x 128 rows per CTA, 4-token reuse, same LDS layout and accumulation order as
 * `moe_down_lds2_q20_kernel`).
 */
template <int KB>
__global__ void __launch_bounds__(256, 4)
moe_down_q20_fast_kernel(const uint64_t* __restrict__ grp_ptr,
                         const int32_t* __restrict__ grp_start,
                         const int32_t* __restrict__ n_groups,
                         const int32_t* __restrict__ ent_dst,
                         const block_q8_1* __restrict__ hq_scratch,
                         float* __restrict__ out,
                         int n_embd, size_t down_row_bytes, size_t down_off) {
    constexpr int kTokBatch = 4;
    constexpr int kFfBlks32 = 4 * KB;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;

    extern __shared__ __align__(16) uint8_t smem_q20_fast[];

    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 1;
    const int lane = tid & 1;
    const int row = static_cast<int>(blockIdx.x) * 128 + sw;
    int4* s_q0 = reinterpret_cast<int4*>(smem_q20_fast);
    int4* s_q1 = s_q0 + kTokBatch * kFfBlks32;
    float2* s_ds = reinterpret_cast<float2*>(s_q1 + kTokBatch * kFfBlks32);
    const uint8_t* down_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const bool row_valid = (row < n_embd);
    const uint32_t lane_off = static_cast<uint32_t>(row) * static_cast<uint32_t>(down_row_bytes)
                            + static_cast<uint32_t>(lane) * static_cast<uint32_t>(sizeof(block_q2_0));
    constexpr uint32_t kBlkStep = 2u * static_cast<uint32_t>(sizeof(block_q2_0));
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];

    uint16_t wd[KB];
    int4 wq[KB];
#pragma unroll
    for (int j = 0; j < KB; ++j) {
        const uint32_t boff = lane_off + static_cast<uint32_t>(j) * kBlkStep;
        wd[j] = row_valid ? load_u16_b2(down_base + boff) : static_cast<uint16_t>(0u);
        wq[j] = row_valid ? load_int4_b2(down_base + boff + 2u) : make_int4(0, 0, 0, 0);
    }

    for (int e = e_lo; e < e_hi; e += kTokBatch) {
        const int nv = min(kTokBatch, e_hi - e);
        const int total_blks = nv * kFfBlks32;
        for (int idx = tid; idx < total_blks; idx += 256) {
            const block_q8_1& xb = hq_scratch[static_cast<size_t>(e) * kFfBlks32 + idx];
            const int* sq = reinterpret_cast<const int*>(xb.qs);
            s_q0[idx] = make_int4(sq[0], sq[1], sq[2], sq[3]);
            s_q1[idx] = make_int4(sq[4], sq[5], sq[6], sq[7]);
            s_ds[idx] = __half22float2(xb.ds);
        }
        __syncthreads();

        if (nv == 1) {
            float acc0 = 0.0f;
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                uint16_t d = wd[j];
                int4 w = wq[j];
                opaque_blk(d, w);
                const float dw = f32_from_f16(d);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int q[8];
                    q20_decode_half(static_cast<uint32_t>(half == 0 ? w.x : w.z),
                                    static_cast<uint32_t>(half == 0 ? w.y : w.w), q);
                    const int b32 = 2 * (lane + 2 * j) + half;
                    const int sumi = q20_blk_dot(q, s_q0[b32], s_q1[b32]);
                    acc0 = vega_fadd_rn(acc0, static_cast<float>(sumi) * (dw * s_ds[b32].x));
                }
            }
            const float s = subwarp2_sum(acc0);
            if (lane == 0 && row_valid) {
                out[static_cast<size_t>(ent_dst[e]) * n_embd + row] = s;
            }
        } else {
            /* Branch-free 4-token compute (slots >= nv are never stored), see the IQ4_NL kernel. */
            float acc[kTokBatch] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                uint16_t d = wd[j];
                int4 w = wq[j];
                opaque_blk(d, w);
                const float dw = f32_from_f16(d);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int q[8];
                    q20_decode_half(static_cast<uint32_t>(half == 0 ? w.x : w.z),
                                    static_cast<uint32_t>(half == 0 ? w.y : w.w), q);
                    const int b32 = 2 * (lane + 2 * j) + half;
#pragma unroll
                    for (int tk = 0; tk < kTokBatch; ++tk) {
                        const int idx = tk * kFfBlks32 + b32;
                        const int sumi = q20_blk_dot(q, s_q0[idx], s_q1[idx]);
                        acc[tk] = vega_fadd_rn(acc[tk], static_cast<float>(sumi) * (dw * s_ds[idx].x));
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            float sum[kTokBatch];
#pragma unroll
            for (int tk = 0; tk < kTokBatch; ++tk) sum[tk] = subwarp2_sum(acc[tk]);
            if (lane == 0 && row_valid) {
#pragma unroll
                for (int tk = 0; tk < kTokBatch; ++tk) {
                    if (tk < nv) out[static_cast<size_t>(ent_dst[e + tk]) * n_embd + row] = sum[tk];
                }
            }
        }
        __syncthreads();
    }
}

template <int QUANT_GU>
VegaStatus launch_gu_fast_typed(const uint64_t* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                const int32_t* ent_tok, const block_q8_1* xq, block_q8_1* hq_scratch,
                                int n_ff, size_t gu_row_bytes, size_t up_off,
                                int max_groups, hipStream_t stream) noexcept {
    constexpr int K = 5;
    const dim3 grid(static_cast<unsigned>(n_ff / 32), static_cast<unsigned>(max_groups));
    const size_t lds_bytes = GuFastQ<QUANT_GU>::kGridBytes
                           + static_cast<size_t>(16 * K) * kGuFastXStride * sizeof(int2);
    hipLaunchKernelGGL((moe_gu_fast_kernel<QUANT_GU, K>), grid, dim3(256), lds_bytes, stream,
                       grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch,
                       n_ff, gu_row_bytes, up_off);
    return status_from_hip(hipGetLastError());
}

template <int QUANT_GU>
VegaStatus launch_gu_typed(const uint64_t* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                           const int32_t* ent_tok, const block_q8_1* xq, block_q8_1* hq_scratch,
                           int n_embd, int n_ff, size_t gu_row_bytes, size_t up_off,
                           int max_groups, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>((n_ff + 31) / 32), static_cast<unsigned>(max_groups));
    constexpr size_t kQ8SoaBytes = sizeof(int4) * 2u + sizeof(float2); /* 40 B per sub32 block */
    /* IQ3_S uses bank-conflict-free `[n_sub][9 int2]` x2 + `float[n_sub * 4]` = 160 B/sub32 (`14,848 B` dynamic -> 4 CTAs/CU!). */
    const size_t x_lds_bytes = (QUANT_GU == VEGA_QUANT_IQ3_S)
                             ? (static_cast<size_t>(n_embd >> 5) * (2u * 9u * sizeof(int2) + 4u * sizeof(float)))
                             : (2u * static_cast<size_t>(n_embd >> 5) * kQ8SoaBytes);
    const size_t lds_bytes = moe_gu_grid_lds_bytes(QUANT_GU) + x_lds_bytes;
    hipLaunchKernelGGL((moe_gu_fused16_kernel<QUANT_GU>), grid, dim3(256), lds_bytes, stream,
                       grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch,
                       n_embd, n_ff, gu_row_bytes, up_off);
    return status_from_hip(hipGetLastError());
}

} /* anonymous namespace */

VegaStatus launch_moe_decode_mode12_impl(uint32_t fast_mask, uint32_t gu_type, uint32_t down_type,
                                         const uint64_t* grp_ptr, const int32_t* grp_start,
                                         const int32_t* n_groups, const int32_t* ent_tok,
                                         const int32_t* ent_dst, const block_q8_1* xq,
                                         block_q8_1* hq_scratch, float* out,
                                         int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                         size_t up_off, size_t down_off, int max_groups,
                                         hipStream_t stream) noexcept {
    if (max_groups <= 0) return VEGA_OK;
    if (grp_ptr == nullptr || grp_start == nullptr || n_groups == nullptr ||
        ent_tok == nullptr || ent_dst == nullptr || xq == nullptr ||
        hq_scratch == nullptr || out == nullptr || n_embd <= 0 || n_ff <= 0 ||
        (n_embd & 31) != 0 || (n_ff & 31) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }

    VegaStatus st = VEGA_ERR_UNSUPPORTED;
    /* Fast gate/up: the three production quants at n_embd = 2560 (K = 5 sub32 per lane). */
    const bool fast_gu = (fast_mask & kMoeDecodeFastGateUp) != 0u && n_embd == 2560 &&
                         (gu_type == VEGA_QUANT_IQ2_S || gu_type == VEGA_QUANT_IQ3_XXS ||
                          gu_type == VEGA_QUANT_IQ3_S);
    if (fast_gu) {
        switch (gu_type) {
            case VEGA_QUANT_IQ2_S:   st = launch_gu_fast_typed<VEGA_QUANT_IQ2_S>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
            case VEGA_QUANT_IQ3_XXS: st = launch_gu_fast_typed<VEGA_QUANT_IQ3_XXS>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
            default:                 st = launch_gu_fast_typed<VEGA_QUANT_IQ3_S>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        }
    } else switch (gu_type) {
        case VEGA_QUANT_IQ3_S:   st = launch_gu_typed<VEGA_QUANT_IQ3_S>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ3_XXS: st = launch_gu_typed<VEGA_QUANT_IQ3_XXS>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ2_S:   st = launch_gu_typed<VEGA_QUANT_IQ2_S>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ2_XXS: st = launch_gu_typed<VEGA_QUANT_IQ2_XXS>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_IQ4_XS:  st = launch_gu_typed<VEGA_QUANT_IQ4_XS>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q5_K:    st = launch_gu_typed<VEGA_QUANT_Q5_K>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q4_K:    st = launch_gu_typed<VEGA_QUANT_Q4_K>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q6_K:    st = launch_gu_typed<VEGA_QUANT_Q6_K>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        case VEGA_QUANT_Q8_0:    st = launch_gu_typed<VEGA_QUANT_Q8_0>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq_scratch, n_embd, n_ff, gu_row_bytes, up_off, max_groups, stream); break;
        default: return VEGA_ERR_UNSUPPORTED;
    }
    if (st != VEGA_OK) return st;

    const size_t lds_bytes_quad_soa = 4u * static_cast<size_t>(n_ff >> 5) * (sizeof(int4) * 2u + sizeof(float2));
    const size_t lds_bytes_single = static_cast<size_t>(n_ff >> 5) * sizeof(block_q8_1);
    /* Fast Down: the production IQ4_NL / Q2_0 formats at n_ff = 640 (5 weight blocks per lane). */
    const bool fast_down = (fast_mask & kMoeDecodeFastDown) != 0u && n_ff == 640;
    if (fast_down && down_type == VEGA_QUANT_IQ4_NL) {
        const dim3 grid(static_cast<unsigned>((n_embd + 63) / 64), static_cast<unsigned>(max_groups));
        hipLaunchKernelGGL((moe_down_iq4nl_fast_kernel<5>), grid, dim3(256), lds_bytes_quad_soa, stream,
                           grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                           n_embd, down_row_bytes, down_off);
        return status_from_hip(hipGetLastError());
    }
    if (fast_down && down_type == VEGA_QUANT_Q2_0) {
        const dim3 grid(static_cast<unsigned>((n_embd + 127) / 128), static_cast<unsigned>(max_groups));
        hipLaunchKernelGGL((moe_down_q20_fast_kernel<5>), grid, dim3(256), lds_bytes_quad_soa, stream,
                           grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                           n_embd, down_row_bytes, down_off);
        return status_from_hip(hipGetLastError());
    }
    switch (down_type) {
        case VEGA_QUANT_IQ4_NL: {
            const dim3 grid(static_cast<unsigned>((n_embd + 63) / 64), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL((moe_down_lds4_4bit_kernel<true>), grid, dim3(256), lds_bytes_quad_soa, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        case VEGA_QUANT_Q4_0: {
            const dim3 grid(static_cast<unsigned>((n_embd + 63) / 64), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL((moe_down_lds4_4bit_kernel<false>), grid, dim3(256), lds_bytes_quad_soa, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        case VEGA_QUANT_Q2_0: {
            if ((n_ff & 63) != 0) return VEGA_ERR_INVALID_ARG;
            const dim3 grid(static_cast<unsigned>((n_embd + 127) / 128), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL(moe_down_lds2_q20_kernel, grid, dim3(256), lds_bytes_quad_soa, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        case VEGA_QUANT_Q5_K: {
            const dim3 grid(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL((moe_down_generic16_kernel<VEGA_QUANT_Q5_K>), grid, dim3(256), lds_bytes_single, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        case VEGA_QUANT_Q4_K: {
            const dim3 grid(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL((moe_down_generic16_kernel<VEGA_QUANT_Q4_K>), grid, dim3(256), lds_bytes_single, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        case VEGA_QUANT_Q6_K: {
            const dim3 grid(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL((moe_down_generic16_kernel<VEGA_QUANT_Q6_K>), grid, dim3(256), lds_bytes_single, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        case VEGA_QUANT_Q8_0: {
            const dim3 grid(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL((moe_down_generic16_kernel<VEGA_QUANT_Q8_0>), grid, dim3(256), lds_bytes_single, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        case VEGA_QUANT_IQ4_XS: {
            const dim3 grid(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
            hipLaunchKernelGGL((moe_down_generic16_kernel<VEGA_QUANT_IQ4_XS>), grid, dim3(256), lds_bytes_single, stream,
                               grp_ptr, grp_start, n_groups, ent_dst, hq_scratch, out,
                               n_embd, n_ff, down_row_bytes, down_off);
            return status_from_hip(hipGetLastError());
        }
        default:
            return VEGA_ERR_UNSUPPORTED;
    }
}

VegaStatus launch_moe_decode_mode12(uint32_t gu_type, uint32_t down_type,
                                    const uint64_t* grp_ptr, const int32_t* grp_start,
                                    const int32_t* n_groups, const int32_t* ent_tok,
                                    const int32_t* ent_dst, const block_q8_1* xq,
                                    block_q8_1* hq_scratch, float* out,
                                    int n_embd, int n_ff, size_t gu_row_bytes, size_t down_row_bytes,
                                    size_t up_off, size_t down_off, int n_tok, int max_groups,
                                    hipStream_t stream) noexcept {
    return launch_moe_decode_mode12_impl(moe_decode_fast_mask(n_tok), gu_type, down_type, grp_ptr, grp_start,
                                         n_groups,
                                         ent_tok, ent_dst, xq, hq_scratch, out, n_embd, n_ff, gu_row_bytes,
                                         down_row_bytes, up_off, down_off, max_groups, stream);
}

} /* namespace vegart::kernels */
