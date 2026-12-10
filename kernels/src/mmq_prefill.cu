/*
 * VegaRT M11 (Wave 2B): gfx906 wave64 `v_dot4_i32_i8` dense prefill MMQ.
 *
 * Replaces `dequant_*_to_f16` + rocBLAS FP16 for the quantized dense prefill projections (`n_tok >= 64`):
 *   - Lane = one weight row. Each lane loads and decodes its row's 32-weight sub-block ONCE into 8 int8x4
 *     registers (+ FP32 scales) straight from the live VRAM layout (SoA `Q8_0`, planar or AoS `Q6_K`, AoS
 *     `Q4_K` / `Q5_K` / `IQ4_XS`) and reuses it across `TN` tokens.
 *   - Activations are Q8_1 with the exact values of the decode `mmvq` `block_q8_1`, stored block-major
 *     (`MmqAct`: sub-block-major, token-contiguous) so a wave's tokens are read with a few wide wave-uniform
 *     scalar loads and every `v_dot4_i32_i8` takes the activation as its SGPR operand: no LDS, no activation
 *     VGPRs, no barriers.
 *   - Per (row, token, sub-block) term: Q8_0 / IQ4_XS `sumi * (d_w * d_x)`; Q4_K / Q5_K
 *     `sumi * (d_w * sc * d_x) - d_min * m * s_x` (the min term is ONE FMA on the Q8_1 block sum, exactly like
 *     `mmvq`); Q6_K `(s0 * sc0 + s1 * sc1) * (d_w * d_x)`.
 *   - Every output `(row, token)` accumulates sub-blocks `0 .. n_in / 32 - 1` in order with FP32 FMA, so a
 *     token's row is bitwise identical for any `n_tok`, token offset or tile position (batch invariance).
 *
 * FP32 output `y[token * ldy + row]`. Zero fast-math, zero scratch spill, wave64 native.
 */
#include "vegart_kernels_internal.cuh"
#include "iq_tables.cuh"
#include "wave64.cuh"

#include <cstdlib>
#include <cstring>

namespace vegart::kernels {

namespace {

/*
 * Weights are consumed in PAIRS of 32-weight sub-blocks that share their packed words, so each lane issues about
 * half the (uncoalesced, one row per lane) weight loads of a per-sub-block walk:
 *   - Q4_K / Q5_K / IQ4_XS / SoA Q8_0: sub-blocks (2j, 2j + 1) (low / high nibbles of the same `qs` bytes).
 *   - Q6_K: sub-blocks (k4, k4 + 2) of one 128-weight half (same `ql` words, low / high nibble; same `qh` words).
 * Every output still accumulates every sub-block exactly once in one fixed order (independent of N and tiling).
 */
template <uint32_t Q> struct MmqRaw;
template <> struct MmqRaw<kMmqSoaQ80> { static constexpr int R = 17; };        /* qs 4x int4, d pair */
template <> struct MmqRaw<VEGA_QUANT_Q4_K> { static constexpr int R = 12; };   /* dm+scales int4, qs 2x int4 */
template <> struct MmqRaw<VEGA_QUANT_Q5_K> { static constexpr int R = 20; };   /* dm+scales, qh 2x int4, qs 2x int4 */
template <> struct MmqRaw<VEGA_QUANT_IQ4_XS> { static constexpr int R = 10; }; /* d+scales int2, qs 2x int4 */
template <> struct MmqRaw<kMmqPlanarQ6K> { static constexpr int R = 19; };     /* ql 2x int4, qh 2x int4, sc int2, d */
template <> struct MmqRaw<VEGA_QUANT_Q6_K> { static constexpr int R = 19; };   /* same, 2-byte aligned AoS loads */

/* Activation sub-block indices of pair `g`. */
template <uint32_t Q>
__device__ __forceinline__ int mmq_pair_b0(int g) noexcept {
    if constexpr (Q == kMmqPlanarQ6K || Q == VEGA_QUANT_Q6_K) {
        return (g >> 2) * 8 + ((g >> 1) & 1) * 4 + (g & 1); /* superblock, half, k4 in {0, 1} */
    } else {
        return 2 * g;
    }
}
template <uint32_t Q>
__device__ __forceinline__ int mmq_pair_b1(int g) noexcept {
    if constexpr (Q == kMmqPlanarQ6K || Q == VEGA_QUANT_Q6_K) {
        return mmq_pair_b0<Q>(g) + 2;
    } else {
        return 2 * g + 1;
    }
}

template <uint32_t Q>
__device__ __forceinline__ void mmq_load(const MmqMat& m, int row, int g, int* __restrict__ r) noexcept {
    const int n_sub = static_cast<int>(m.n_in >> 5);
    const int nb = static_cast<int>(m.n_in >> 8);
    const int sb = g >> 2; /* 4 pairs per 256-weight superblock */
    if constexpr (Q == kMmqSoaQ80) {
        const size_t blk = static_cast<size_t>(row) * n_sub + 2 * g; /* even: the d pair is 4-byte aligned */
        const int4* q4 = reinterpret_cast<const int4*>(static_cast<const int8_t*>(m.w) + blk * 32);
        const int4 a = q4[0], c = q4[1], e = q4[2], f = q4[3];
        r[0] = a.x; r[1] = a.y; r[2] = a.z; r[3] = a.w;
        r[4] = c.x; r[5] = c.y; r[6] = c.z; r[7] = c.w;
        r[8] = e.x; r[9] = e.y; r[10] = e.z; r[11] = e.w;
        r[12] = f.x; r[13] = f.y; r[14] = f.z; r[15] = f.w;
        r[16] = *reinterpret_cast<const int*>(m.d + blk);
    } else if constexpr (Q == kMmqPlanarQ6K) {
        const int half_idx = (g >> 1) & 1;
        const int k4lo = g & 1;
        const size_t sb_idx = static_cast<size_t>(row) * nb + sb;
        const int4* ql4 = reinterpret_cast<const int4*>(static_cast<const int32_t*>(m.w) + sb_idx * 32 +
                                                        (16 * half_idx + 8 * k4lo));
        const int4* qh4 = reinterpret_cast<const int4*>(static_cast<const int32_t*>(m.qh) + sb_idx * 16 +
                                                        8 * half_idx);
        const int4 a = ql4[0], c = ql4[1], e = qh4[0], f = qh4[1];
        const int2 sc = *reinterpret_cast<const int2*>(m.scales + sb_idx * 16 + 8 * half_idx);
        r[0] = a.x; r[1] = a.y; r[2] = a.z; r[3] = a.w;
        r[4] = c.x; r[5] = c.y; r[6] = c.z; r[7] = c.w;
        r[8] = e.x; r[9] = e.y; r[10] = e.z; r[11] = e.w;
        r[12] = f.x; r[13] = f.y; r[14] = f.z; r[15] = f.w;
        r[16] = sc.x; r[17] = sc.y;
        r[18] = static_cast<int>(m.d[sb_idx]);
    } else if constexpr (Q == VEGA_QUANT_Q6_K) {
        const int half_idx = (g >> 1) & 1;
        const int k4lo = g & 1;
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(
            static_cast<const uint8_t*>(m.w) + static_cast<size_t>(row) * (static_cast<size_t>(nb) * sizeof(block_q6_K))) + sb;
        const uint8_t* ql = blk->ql + 64 * half_idx + 32 * k4lo;
        const uint8_t* qh = blk->qh + 32 * half_idx;
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = load_int_b2(ql, k);
#pragma unroll
        for (int k = 0; k < 8; ++k) r[8 + k] = load_int_b2(qh, k);
        r[16] = load_int_b2(blk->scales + 8 * half_idx, 0);
        r[17] = load_int_b2(blk->scales + 8 * half_idx, 1);
        r[18] = static_cast<int>(*reinterpret_cast<const uint16_t*>(&blk->d));
    } else if constexpr (Q == VEGA_QUANT_Q4_K) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(
            static_cast<const uint8_t*>(m.w) + static_cast<size_t>(row) * (static_cast<size_t>(nb) * sizeof(block_q4_K))) + sb;
        const int4 h = *reinterpret_cast<const int4*>(blk);
        const int4* qs4 = reinterpret_cast<const int4*>(blk->qs + 32 * (g & 3));
        const int4 q0 = qs4[0], q1 = qs4[1];
        r[0] = h.x; r[1] = h.y; r[2] = h.z; r[3] = h.w;
        r[4] = q0.x; r[5] = q0.y; r[6] = q0.z; r[7] = q0.w;
        r[8] = q1.x; r[9] = q1.y; r[10] = q1.z; r[11] = q1.w;
    } else if constexpr (Q == VEGA_QUANT_Q5_K) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(
            static_cast<const uint8_t*>(m.w) + static_cast<size_t>(row) * (static_cast<size_t>(nb) * sizeof(block_q5_K))) + sb;
        const int4 h = *reinterpret_cast<const int4*>(blk);
        const int4* qh4 = reinterpret_cast<const int4*>(blk->qh);
        const int4* qs4 = reinterpret_cast<const int4*>(blk->qs + 32 * (g & 3));
        const int4 h0 = qh4[0], h1 = qh4[1];
        const int4 q0 = qs4[0], q1 = qs4[1];
        r[0] = h.x; r[1] = h.y; r[2] = h.z; r[3] = h.w;
        r[4] = h0.x; r[5] = h0.y; r[6] = h0.z; r[7] = h0.w;
        r[8] = h1.x; r[9] = h1.y; r[10] = h1.z; r[11] = h1.w;
        r[12] = q0.x; r[13] = q0.y; r[14] = q0.z; r[15] = q0.w;
        r[16] = q1.x; r[17] = q1.y; r[18] = q1.z; r[19] = q1.w;
    } else if constexpr (Q == VEGA_QUANT_IQ4_XS) {
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(
            static_cast<const uint8_t*>(m.w) + static_cast<size_t>(row) * (static_cast<size_t>(nb) * sizeof(block_iq4_xs))) + sb;
        const int2 h = *reinterpret_cast<const int2*>(blk);
        const int4* qs4 = reinterpret_cast<const int4*>(blk->qs + 32 * (g & 3));
        const int4 q0 = qs4[0], q1 = qs4[1];
        r[0] = h.x; r[1] = h.y;
        r[2] = q0.x; r[3] = q0.y; r[4] = q0.z; r[5] = q0.w;
        r[6] = q1.x; r[7] = q1.y; r[8] = q1.z; r[9] = q1.w;
    }
}

/* Decoded sub-block: 8 int8x4 weight words, FP32 scale `d` (Q4_K / Q5_K: `d * sc`; IQ4_XS: `d * (ls - 32)`),
 * FP32 min `m` (Q4_K / Q5_K: `dmin * m`), int8 16-weight scales `sc0 / sc1` (Q6_K). */
struct MmqDec {
    int w[8];
    float d;
    float m;
    int sc0;
    int sc1;
};

/* Decode sub-block `s` (0 / 1) of pair `g`. */
template <uint32_t Q>
__device__ __forceinline__ void mmq_decode(const int* __restrict__ r, int g, int s, MmqDec& o) noexcept {
    o.m = 0.0f;
    o.sc0 = 1;
    o.sc1 = 1;
    if constexpr (Q == kMmqSoaQ80) {
#pragma unroll
        for (int k = 0; k < 8; ++k) o.w[k] = r[8 * s + k];
        o.d = f32_from_f16(static_cast<uint16_t>((r[16] >> (16 * s)) & 0xFFFF));
    } else if constexpr (Q == kMmqPlanarQ6K || Q == VEGA_QUANT_Q6_K) {
        const int k4lo = g & 1;
        const int qh_shift = 2 * (k4lo + 2 * s);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.w[k] = vega_sub32_bytes(((r[k] >> (4 * s)) & 0x0F0F0F0F) | (((r[8 + k] >> qh_shift) & 0x03030303) << 4));
        }
        const int sc = r[16 + s] >> (16 * k4lo); /* bytes 2 * k4 and 2 * k4 + 1 of the half's 8 scales */
        o.sc0 = static_cast<int>(static_cast<int8_t>(sc & 0xFF));
        o.sc1 = static_cast<int>(static_cast<int8_t>((sc >> 8) & 0xFF));
        o.d = f32_from_f16(static_cast<uint16_t>(r[18] & 0xFFFF));
    } else if constexpr (Q == VEGA_QUANT_Q4_K || Q == VEGA_QUANT_Q5_K) {
        constexpr int kQ = (Q == VEGA_QUANT_Q4_K) ? 4 : 12;
        const int is = 2 * (g & 3) + s;
        if constexpr (Q == VEGA_QUANT_Q4_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) o.w[k] = (r[kQ + k] >> (4 * s)) & 0x0F0F0F0F;
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o.w[k] = ((r[kQ + k] >> (4 * s)) & 0x0F0F0F0F) | (((r[4 + k] >> is) & 0x01010101) << 4);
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
        /* `d * sc` and `dmin * m` are exact in FP32 (11-bit mantissa x 6-bit integer). */
        o.d = f32_from_f16(static_cast<uint16_t>(r[0] & 0xFFFF)) * static_cast<float>(sc);
        o.m = f32_from_f16(static_cast<uint16_t>((r[0] >> 16) & 0xFFFF)) * static_cast<float>(mm);
    } else if constexpr (Q == VEGA_QUANT_IQ4_XS) {
        const int is = 2 * (g & 3) + s;
        const int* q = r + 2 + 4 * s;
        const int2 v0 = iq4_table_lookup_gfx906(q[0], kvalues_iq4nl);
        const int2 v1 = iq4_table_lookup_gfx906(q[1], kvalues_iq4nl);
        const int2 v2 = iq4_table_lookup_gfx906(q[2], kvalues_iq4nl);
        const int2 v3 = iq4_table_lookup_gfx906(q[3], kvalues_iq4nl);
        o.w[0] = v0.x; o.w[4] = v0.y;
        o.w[1] = v1.x; o.w[5] = v1.y;
        o.w[2] = v2.x; o.w[6] = v2.y;
        o.w[3] = v3.x; o.w[7] = v3.y;
        const int scl = (r[1] >> (8 * (is >> 1))) & 0xFF;
        const int sch = (r[0] >> 16) & 0xFFFF;
        const int ls = ((scl >> (4 * (is & 1))) & 0x0F) | (((sch >> (2 * is)) & 3) << 4);
        o.d = f32_from_f16(static_cast<uint16_t>(r[0] & 0xFFFF)) * static_cast<float>(ls - 32);
    }
}

/* One (row, token, sub-block) term accumulated into `acc`. `xq[0..7]` = the token's 32 int8 activation quants,
 * `dx` / `sx` = its block scale / sum (wave-uniform -> SGPRs). */
template <uint32_t Q>
__device__ __forceinline__ float mmq_term(const MmqDec& o, const int* __restrict__ xq, float dx, float sx,
                                          float acc) noexcept {
    if constexpr (Q == kMmqPlanarQ6K || Q == VEGA_QUANT_Q6_K) {
        int s0 = 0, s1 = 0;
        s0 = vega_sdot4(o.w[0], xq[0], s0); s0 = vega_sdot4(o.w[1], xq[1], s0);
        s0 = vega_sdot4(o.w[2], xq[2], s0); s0 = vega_sdot4(o.w[3], xq[3], s0);
        s1 = vega_sdot4(o.w[4], xq[4], s1); s1 = vega_sdot4(o.w[5], xq[5], s1);
        s1 = vega_sdot4(o.w[6], xq[6], s1); s1 = vega_sdot4(o.w[7], xq[7], s1);
        const int si = __mul24(s0, o.sc0) + __mul24(s1, o.sc1);
        return fmaf(static_cast<float>(si), o.d * dx, acc);
    } else {
        int s = 0;
        s = vega_sdot4(o.w[0], xq[0], s); s = vega_sdot4(o.w[1], xq[1], s);
        s = vega_sdot4(o.w[2], xq[2], s); s = vega_sdot4(o.w[3], xq[3], s);
        s = vega_sdot4(o.w[4], xq[4], s); s = vega_sdot4(o.w[5], xq[5], s);
        s = vega_sdot4(o.w[6], xq[6], s); s = vega_sdot4(o.w[7], xq[7], s);
        float a = fmaf(static_cast<float>(s), o.d * dx, acc);
        if constexpr (Q == VEGA_QUANT_Q4_K || Q == VEGA_QUANT_Q5_K) a = fmaf(-o.m, sx, a);
        return a;
    }
}

/*
 * Grid: x = token groups of `TN * WT` tokens (fastest, so CTAs sharing a weight row group run together and hit
 * L2), y = row groups of `64 * WR` rows. Wave `(wr, wt)` of the CTA owns 64 rows x `TN` tokens.
 *
 * Activations are block-major (`MmqAct`): for sub-block `b` the `TN` tokens of a wave are contiguous, so every
 * `CH`-token chunk is a few wide scalar loads from one uniform pointer (no per-token address math). `TN` divides
 * 64 and `ldt >= n_tok` rounded up to 64, so a tail wave reads only (zero-filled) padding tokens.
 */
template <uint32_t Q, int TN, int CH, int WR, int WT, int BAR = 0, bool F16Y = false>
__global__ void __launch_bounds__(64 * WR * WT)
mmq_prefill_kernel(MmqMat m, const int8_t* __restrict__ xqs, const float* __restrict__ xd,
                   const float* __restrict__ xs, int ldt, float* __restrict__ y, int n_tok) {
    static_assert(64 % TN == 0 && TN % CH == 0, "TN must divide 64, CH must divide TN");
    constexpr bool kMin = (Q == VEGA_QUANT_Q4_K || Q == VEGA_QUANT_Q5_K);
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 6);
    const int wr = wave % WR;
    const int wt = wave / WR;
    const int n_out = static_cast<int>(m.n_out);
    const int n_pair = static_cast<int>(m.n_in >> 6);
    const int row = (static_cast<int>(blockIdx.y) * WR + wr) * 64 + lane;
    const int row_c = (row < n_out) ? row : (n_out - 1);
    const int tok0 = (static_cast<int>(blockIdx.x) * WT + wt) * TN;
    if (tok0 >= n_tok) return; /* wave-uniform; no barriers in this kernel */
    xqs += static_cast<size_t>(tok0) * 32;
    xd += tok0;
    xs += tok0;
    const size_t bstride = static_cast<size_t>(ldt);

    float acc[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.0f;

    constexpr int R = MmqRaw<Q>::R;
    int raw[R];
    mmq_load<Q>(m, row_c, 0, raw);
    for (int g = 0; g < n_pair; ++g) {
        MmqDec dec[2];
        mmq_decode<Q>(raw, g, 0, dec[0]);
        mmq_decode<Q>(raw, g, 1, dec[1]);
        if (g + 1 < n_pair) mmq_load<Q>(m, row_c, g + 1, raw);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const size_t rb = static_cast<size_t>(s ? mmq_pair_b1<Q>(g) : mmq_pair_b0<Q>(g)) * bstride;
            const int8_t* __restrict__ xq_b = xqs + rb * 32;
            const float* __restrict__ xd_b = xd + rb;
            const float* __restrict__ xs_b = xs + rb;
#pragma unroll
            for (int c = 0; c < TN; c += CH) {
                if constexpr (BAR == 1) asm volatile("" ::: "memory");
                int xq[CH][8];
                float dx[CH], sx[CH];
#pragma unroll
                for (int t = 0; t < CH; ++t) {
                    const int4* p = reinterpret_cast<const int4*>(xq_b + (c + t) * 32);
                    const int4 lo = p[0], hi = p[1];
                    xq[t][0] = lo.x; xq[t][1] = lo.y; xq[t][2] = lo.z; xq[t][3] = lo.w;
                    xq[t][4] = hi.x; xq[t][5] = hi.y; xq[t][6] = hi.z; xq[t][7] = hi.w;
                    dx[t] = xd_b[c + t];
                    sx[t] = kMin ? xs_b[c + t] : 0.0f;
                }
#pragma unroll
                for (int t = 0; t < CH; ++t) acc[c + t] = mmq_term<Q>(dec[s], xq[t], dx[t], sx[t], acc[c + t]);
            }
        }
    }

    if (row < n_out) {
        const int nv = n_tok - tok0;
        if constexpr (F16Y) {
            uint16_t* yp = reinterpret_cast<uint16_t*>(y) + static_cast<size_t>(tok0) * m.ldy + row;
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                const float v = acc[t];
                if (t < nv) yp[static_cast<size_t>(t) * m.ldy] = f16_from_f32(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
            }
        } else {
            float* yp = y + static_cast<size_t>(tok0) * m.ldy + row;
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                if (t < nv) yp[static_cast<size_t>(t) * m.ldy] = acc[t];
            }
        }
    }
}

template <uint32_t Q, int TN, int CH, int WR, int WT, int BAR = 0>
VegaStatus launch_mmq_t(const MmqMat& m, const MmqAct& x, float* y, int n_tok, hipStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>((n_tok + TN * WT - 1) / (TN * WT)),
                    static_cast<unsigned>((static_cast<int>(m.n_out) + 64 * WR - 1) / (64 * WR)));
    if (m.y_f16 != 0u) {
        /* FP16 output only where a production projection needs it (SoA `Q8_0` QSA / GDN out, shared-expert down). */
        if constexpr (Q == kMmqSoaQ80) {
            hipLaunchKernelGGL((mmq_prefill_kernel<Q, TN, CH, WR, WT, BAR, true>), grid, dim3(64 * WR * WT), 0, stream,
                               m, x.qs, x.d, x.s, static_cast<int>(x.ldt), y, n_tok);
            return status_from_hip(hipGetLastError());
        } else {
            return VEGA_ERR_UNSUPPORTED;
        }
    }
    hipLaunchKernelGGL((mmq_prefill_kernel<Q, TN, CH, WR, WT, BAR, false>), grid, dim3(64 * WR * WT), 0, stream,
                       m, x.qs, x.d, x.s, static_cast<int>(x.ldt), y, n_tok);
    return status_from_hip(hipGetLastError());
}

/* Variant table (benchmarked by `bench_mmq_prefill`). */
template <uint32_t Q>
VegaStatus launch_mmq_variant_q(int variant, const MmqMat& m, const MmqAct& x, float* y, int n_tok,
                                hipStream_t stream) noexcept {
    switch (variant) {
        case 1: return launch_mmq_t<Q, 32, 4, 4, 1>(m, x, y, n_tok, stream);
        case 2: return launch_mmq_t<Q, 32, 4, 1, 4>(m, x, y, n_tok, stream);
        case 3: return launch_mmq_t<Q, 32, 4, 2, 2>(m, x, y, n_tok, stream);
        case 4: return launch_mmq_t<Q, 16, 4, 4, 1>(m, x, y, n_tok, stream);
        case 5: return launch_mmq_t<Q, 16, 4, 1, 4>(m, x, y, n_tok, stream);
        case 6: return launch_mmq_t<Q, 16, 4, 2, 2>(m, x, y, n_tok, stream);
        case 7: return launch_mmq_t<Q, 32, 2, 1, 4>(m, x, y, n_tok, stream);
        case 8: return launch_mmq_t<Q, 16, 2, 1, 4>(m, x, y, n_tok, stream);
        /* M14: 8-token activation chunks, each opened by a compiler barrier so the next chunk's scalar loads are
         * not hoisted over this chunk's dot products (0 B spill at the 98-SGPR ceiling, unlike plain 8-token chunks). */
        case 9: return launch_mmq_t<Q, 16, 8, 2, 2, 1>(m, x, y, n_tok, stream);
        case 10: return launch_mmq_t<Q, 32, 8, 2, 2, 1>(m, x, y, n_tok, stream);
        default: return VEGA_ERR_INVALID_ARG;
    }
}

/* Same per-element math as `quantize_q8_1_kernel` (the decode `mmvq` activations: lane = element of the 32-wide
 * block, the same `subwave32` reductions), block-major output. A CTA owns 8 tokens x 8 sub-blocks (all 8 row loads
 * in flight at once): each token is one 1 KiB row segment, each sub-block one 256-byte token-contiguous record run.
 * Padding tokens are written as zeros. */
__device__ __forceinline__ float mmq_in_f32(float v) noexcept { return v; }
__device__ __forceinline__ float mmq_in_f32(uint16_t v) noexcept { return f32_from_f16(v); }

template <typename T>
__global__ void __launch_bounds__(256)
quantize_q8_1_mmq_kernel(const T* __restrict__ x, int64_t ldx, int n_sub, int n_tok, int ldt,
                         int8_t* __restrict__ qs, float* __restrict__ dd, float* __restrict__ ss) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (b >= n_sub) return; /* whole 32-lane groups */
    const int t0 = static_cast<int>(blockIdx.y) * 8;
    float xv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + i;
        xv[i] = (t < n_tok) ? mmq_in_f32(x[static_cast<int64_t>(t) * ldx + b * 32 + lane]) : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + i;
        const float xi = xv[i];
        const float amax = subwave32_max(fabsf(xi));
        const float sum = subwave32_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const size_t rec = static_cast<size_t>(b) * static_cast<size_t>(ldt) + static_cast<size_t>(t);
        qs[rec * 32 + lane] = q8_1_quant(xi, d, amax);
        if (lane == 0) {
            const half2 ds = q8_1_ds(d, sum);
            dd[rec] = __low2float(ds);
            ss[rec] = __high2float(ds);
        }
    }
}

} /* namespace */

int mmq_prefill_mode() noexcept {
    static const int mode = []() {
        const char* v = std::getenv("VEGART_PREFILL_MMQ");
        if (v != nullptr && v[0] == '0') return 0;
        if (v != nullptr && std::strcmp(v, "m11") == 0) return 2;
        return 1;
    }();
    return mode;
}

/*
 * The (format, shape, n_tok) set where `bench_mmq_prefill` measured MMQ (the `mmq_prefill_variant` tile plus its
 * activation quantize) faster than `dequant_*_to_f16` + tuned rocBLAS (`f16_out = 1`) on MI50; everything else stays
 * on rocBLAS. M11: the `2560 -> 6144 / 10240 / 12288` projections (GDN qkv, GDN z, QSA q + gate) in Q4_K to 2048
 * tokens, IQ4_XS to 1024, Q5_K to 768, planar Q6_K to 96. M14 (8-token activation chunks, tiles 9 / 10): Q5_K to 1024
 * (`1.05-1.09x` at 1024), planar Q6_K to 192 (`1.04-1.49x` at 112-192, even from 224), and the SoA Q8_0
 * `6144 -> 2560` (QSA / GDN out, `1.25-1.95x` at 64-2048) and `640 -> 2560` (shared-expert down, `1.24-2.6x`)
 * projections, timed with their FP16-input quantize. Rejected: QSA k / v and shared-expert gate / up
 * (`n_out <= 640`: 0.7-0.9x below 1024 tokens).
 */
bool mmq_prefill_wins(const MmqMat& m, int n_tok) noexcept {
    if (n_tok < 64 || !mmq_prefill_supported(m)) return false;
    const bool m11 = mmq_prefill_mode() == 2; /* `VEGART_PREFILL_MMQ=m11`: the M11-M13 set (bitwise M13 prefill) */
    if (m.quant == kMmqSoaQ80) {
        return !m11 && m.n_out == 2560u && (m.n_in == 6144u || m.n_in == 640u);
    }
    if (m.n_in != 2560u || m.n_out < 6144u) return false;
    switch (m.quant) {
        case VEGA_QUANT_Q4_K:   return n_tok <= 2048;
        case VEGA_QUANT_IQ4_XS: return n_tok <= 1024;
        case VEGA_QUANT_Q5_K:   return n_tok <= (m11 ? 768 : 1024);
        case kMmqPlanarQ6K:     return n_tok <= (m11 ? 96 : 192);
        default:                return false;
    }
}

/*
 * Production tile per (format, N). All tiles give bitwise identical outputs (fixed per-output K order), so this only
 * moves time. M14 `bench_mmq_prefill` (us, variant 6 / 9 / 10): Q4_K GDN qkv at 1024 `2900 / 2783 / 3138`, IQ4_XS
 * `3134 / 2980 / 3321`, Q5_K `3411 / 3228 / 3397`; SoA Q8_0 `6144 -> 2560` at 128 `635 / 368 / 472`, at 1024
 * `2517 / 2203 / 1580`; `640 -> 2560` at 512 `93 / 78 / 80`, at 1024 `181 / 158 / 154`; planar Q6_K stays on 6 at
 * 64 tokens (GDN qkv `269 / 299 / 328`).
 */
int mmq_prefill_variant(const MmqMat& m, int n_tok) noexcept {
    switch (m.quant) {
        case kMmqSoaQ80:    return (n_tok <= (m.n_in <= 640u ? 640 : 160)) ? 9 : 10;
        case kMmqPlanarQ6K: return (n_tok <= 64) ? kMmqProdVariant : 9;
        default:            return 9;
    }
}

bool mmq_prefill_supported(const MmqMat& m) noexcept {
    if (m.w == nullptr || m.n_out == 0u || m.n_in == 0u || (m.n_in & 63u) != 0u || m.ldy < m.n_out) return false;
    const bool k256 = (m.n_in & 255u) == 0u;
    switch (m.quant) {
        case kMmqSoaQ80:        return m.d != nullptr;
        case kMmqPlanarQ6K:     return k256 && m.qh != nullptr && m.scales != nullptr && m.d != nullptr;
        case VEGA_QUANT_Q6_K:
        case VEGA_QUANT_Q4_K:
        case VEGA_QUANT_Q5_K:
        case VEGA_QUANT_IQ4_XS: return k256;
        default:                return false;
    }
}

MmqMat mmq_mat_aos(uint32_t quant_type, const void* w, int n_in, int n_out) noexcept {
    MmqMat m{};
    m.w = w;
    m.quant = quant_type;
    m.n_in = static_cast<uint32_t>(n_in);
    m.n_out = static_cast<uint32_t>(n_out);
    m.ldy = static_cast<uint32_t>(n_out);
    return m;
}

MmqMat mmq_mat_planar_q6k(const VegaPlanarQ6KView& v) noexcept {
    MmqMat m{};
    m.w = v.ql;
    m.qh = v.qh;
    m.scales = v.scales;
    m.d = v.d;
    m.quant = kMmqPlanarQ6K;
    m.n_in = v.n_in;
    m.n_out = v.n_out;
    m.ldy = v.n_out;
    return m;
}

MmqMat mmq_mat_soa_q80(const VegaSoaQ80View& v) noexcept {
    MmqMat m{};
    m.w = v.qs;
    m.d = v.d;
    m.quant = kMmqSoaQ80;
    m.n_in = v.n_in;
    m.n_out = v.n_out;
    m.ldy = v.n_out;
    return m;
}

/* Tokens rounded up to 64 (whole wave tiles) plus 16: the sub-block stride `ldt * 32` B is then not a multiple of
 * the HBM channel interleave, so the 8 record runs a quantizer CTA writes (and the tiles concurrent MMQ waves read)
 * spread over all channels instead of camping on one. */
static uint32_t mmq_ldt(int n_tok) noexcept { return static_cast<uint32_t>(((n_tok + 63) & ~63) + 16); }
static bool mmq_ldt_ok(uint32_t ldt, int n_tok) noexcept {
    return ldt >= static_cast<uint32_t>((n_tok + 63) & ~63) && (ldt & 15u) == 0u;
}

size_t mmq_act_bytes(int n_in, int n_tok) noexcept {
    return static_cast<size_t>(n_in >> 5) * mmq_ldt(n_tok) * (32u + 2u * sizeof(float));
}

MmqAct mmq_act_carve(void* buf, int n_in, int n_tok) noexcept {
    MmqAct a{};
    const size_t recs = static_cast<size_t>(n_in >> 5) * mmq_ldt(n_tok);
    a.qs = static_cast<int8_t*>(buf);
    a.d = reinterpret_cast<float*>(a.qs + recs * 32);
    a.s = a.d + recs;
    a.ldt = mmq_ldt(n_tok);
    return a;
}

template <typename T>
static VegaStatus launch_quantize_q8_1_mmq_t(const T* x, int64_t ldx, int n_in, int n_tok, const MmqAct& a,
                                             hipStream_t stream) noexcept {
    if (n_tok <= 0) return VEGA_OK;
    if (x == nullptr || a.qs == nullptr || a.d == nullptr || a.s == nullptr || (n_in & 31) != 0 || ldx < n_in ||
        !mmq_ldt_ok(a.ldt, n_tok)) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int n_sub = n_in >> 5;
    const dim3 grid(static_cast<unsigned>((n_sub + 7) / 8), a.ldt / 8u);
    hipLaunchKernelGGL(quantize_q8_1_mmq_kernel<T>, grid, dim3(256), 0, stream, x, ldx, n_sub, n_tok,
                       static_cast<int>(a.ldt), a.qs, a.d, a.s);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_quantize_q8_1_mmq(const float* x, int64_t ldx, int n_in, int n_tok, const MmqAct& a,
                                    hipStream_t stream) noexcept {
    return launch_quantize_q8_1_mmq_t(x, ldx, n_in, n_tok, a, stream);
}

VegaStatus launch_quantize_q8_1_mmq_f16(const uint16_t* x, int64_t ldx, int n_in, int n_tok, const MmqAct& a,
                                        hipStream_t stream) noexcept {
    return launch_quantize_q8_1_mmq_t(x, ldx, n_in, n_tok, a, stream);
}

VegaStatus launch_mmq_prefill_variant(int variant, const MmqMat& m, const MmqAct& x, float* y, int n_tok,
                                      hipStream_t stream) noexcept {
    if (n_tok <= 0) return VEGA_OK;
    if (x.qs == nullptr || x.d == nullptr || x.s == nullptr || y == nullptr || !mmq_prefill_supported(m) ||
        !mmq_ldt_ok(x.ldt, n_tok)) {
        return VEGA_ERR_INVALID_ARG;
    }
    switch (m.quant) {
        case kMmqSoaQ80:        return launch_mmq_variant_q<kMmqSoaQ80>(variant, m, x, y, n_tok, stream);
        case kMmqPlanarQ6K:     return launch_mmq_variant_q<kMmqPlanarQ6K>(variant, m, x, y, n_tok, stream);
        case VEGA_QUANT_Q6_K:   return launch_mmq_variant_q<VEGA_QUANT_Q6_K>(variant, m, x, y, n_tok, stream);
        case VEGA_QUANT_Q4_K:   return launch_mmq_variant_q<VEGA_QUANT_Q4_K>(variant, m, x, y, n_tok, stream);
        case VEGA_QUANT_Q5_K:   return launch_mmq_variant_q<VEGA_QUANT_Q5_K>(variant, m, x, y, n_tok, stream);
        case VEGA_QUANT_IQ4_XS: return launch_mmq_variant_q<VEGA_QUANT_IQ4_XS>(variant, m, x, y, n_tok, stream);
        default:                return VEGA_ERR_UNSUPPORTED;
    }
}

VegaStatus launch_mmq_prefill(const MmqMat& m, const MmqAct& x, float* y, int n_tok, hipStream_t stream) noexcept {
    return launch_mmq_prefill_variant(mmq_prefill_variant(m, n_tok), m, x, y, n_tok, stream);
}

} /* namespace vegart::kernels */
