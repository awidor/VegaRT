/*
 * VegaRT shared stochastic-sampling device helpers (gfx906), used by both the GPU sampler
 * (`sample.cu`) and the DFlash2 drafter (`dflash2.cu`) so the drafter's proposal `q` and the
 * verifier's Leviathan accept/residual test read bit-identical quantities.
 *
 *   - Philox4x32-10 counter-based uniforms keyed by `(seed, logical_pos, stream)`: batch- and
 *     chunk-invariant, with disjoint streams for drafting, accepting, residual and plain sampling.
 *   - `vega_q16_build_and_sample`: temperature / top_k / top_p proposal over 16 candidate scores
 *     (FP32 weights, FP64 accumulation), stored as FP32 and sampled by inverse CDF over the stored
 *     values. The verifier normalizes the same FP32 values with `vega_q16_total` (identical
 *     summation order), so the proposal used for acceptance is exactly the distribution the draft
 *     was drawn from; the proposal's own rounding only affects acceptance rate, never exactness.
 *
 * All helpers are single-thread routines over LDS arrays (no dynamically indexed private arrays,
 * hence no scratch spill). Zero fast-math.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace vegart {

constexpr int kVegaQCands = 16;                 /* DFlash2 candidate width == `VegaSampleDesc` q stride */
constexpr uint32_t kVegaNoDraft = 0xFFFFFFFFu;  /* `draft_tokens[r]` sentinel: plain sampling row */

/* Philox stream IDs (>= 2^31, disjoint from the token-ID counters used by Gumbel-max fallback). */
constexpr uint32_t kVegaStreamSample = 0xA5000001u;   /* plain sample from target p */
constexpr uint32_t kVegaStreamAccept = 0xA5000002u;   /* Leviathan accept uniform */
constexpr uint32_t kVegaStreamResidual = 0xA5000003u; /* residual max(0, p - q) sample */
constexpr uint32_t kVegaStreamDraft = 0xA5000004u;    /* DFlash2 proposal sample from q */

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)

/* Exact Philox4x32-10 block function. */
__device__ __forceinline__ uint4 vega_philox4x32_10(uint64_t seed, uint32_t c0, uint32_t c1,
                                                     uint32_t c2, uint32_t c3) noexcept {
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
        const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return make_uint4(c0, c1, c2, c3);
}

/* 53-bit uniform in [0, 1) keyed by `(seed, logical_pos, stream)`. */
__device__ __forceinline__ double vega_philox_u01(uint64_t seed, uint32_t logical_pos,
                                                  uint32_t stream) noexcept {
    const uint4 o = vega_philox4x32_10(seed, stream, logical_pos, 0x243F6A88u, 0x85A308D3u);
    const uint64_t bits = (static_cast<uint64_t>(o.x >> 5) << 26) | static_cast<uint64_t>(o.y >> 6);
    return static_cast<double>(bits) * (1.0 / 9007199254740992.0);
}

/* Sum of the 16 FP32 proposal weights in FP64, fixed order 0..15 (shared by drafter and verifier). */
__device__ __forceinline__ double vega_q16_total(const float* q) noexcept {
    double s = 0.0;
    for (int j = 0; j < kVegaQCands; ++j) s += static_cast<double>(q[j]);
    return s;
}

/*
 * Build the drafter proposal over 16 candidate scores and sample one candidate slot with the
 * uniform `u` (`vega_philox_u01(seed, pos, kVegaStreamDraft)`, precomputed per lane by the caller
 * so the Philox rounds stay off the scalar unit inside sequential walks).
 *   sc[16]   (LDS, read)   candidate scores (logit domain)
 *   ord[16]  (LDS, scratch) rank -> candidate slot
 *   w[16]    (LDS, scratch) unnormalized weights in rank order
 *   q[16]    (LDS, write)   FP32 proposal per candidate slot (0 = excluded)
 * Ranking: score desc, slot asc. top_k caps at 16 (0 = all). top_p keeps the shortest rank prefix
 * whose cumulative mass reaches `top_p * sum` (at least 1), mirroring `sampling.rs`.
 * Returns the sampled slot; `q[slot] > 0` always holds.
 */
__device__ __forceinline__ int vega_q16_build_and_sample(const float* sc, int* ord, double* w, float* q,
                                                         float temp, float top_p, uint32_t top_k,
                                                         double u) noexcept {
    for (int j = 0; j < kVegaQCands; ++j) {
        const float vj = isfinite(sc[j]) ? sc[j] : -INFINITY;
        int rank = 0;
        for (int m = 0; m < kVegaQCands; ++m) {
            const float vm = isfinite(sc[m]) ? sc[m] : -INFINITY;
            rank += (vm > vj || (vm == vj && m < j)) ? 1 : 0;
        }
        ord[rank] = j;
        q[j] = 0.0f;
    }
    const float vmax = sc[ord[0]];
    if (!isfinite(vmax)) {
        q[ord[0]] = 1.0f;
        return ord[0];
    }
    const int kc = (top_k == 0u || top_k > static_cast<uint32_t>(kVegaQCands))
                       ? kVegaQCands
                       : static_cast<int>(top_k);
    const float inv_temp = 1.0f / temp;
    double sum_all = 0.0;
    for (int r = 0; r < kc; ++r) {
        const float v = sc[ord[r]];
        w[r] = isfinite(v) ? static_cast<double>(expf((v - vmax) * inv_temp)) : 0.0;
        sum_all += w[r];
    }
    int keep = kc;
    if (top_p < 1.0f) {
        const double cutoff = sum_all * static_cast<double>(top_p);
        double cum = 0.0;
        for (int r = 0; r < kc; ++r) {
            cum += w[r];
            if (cum >= cutoff) {
                keep = r + 1;
                break;
            }
        }
    }
    double norm = 0.0;
    for (int r = 0; r < keep; ++r) norm += w[r];
    /* w[0] == exp(0) == 1 and norm >= 1, so q[ord[0]] >= 1/16 > 0. */
    for (int r = 0; r < keep; ++r) q[ord[r]] = static_cast<float>(w[r] / norm);

    const double target = u * vega_q16_total(q);
    double cum = 0.0;
    int chosen = -1;
    int last_nz = ord[0];
    for (int j = 0; j < kVegaQCands; ++j) {
        if (q[j] > 0.0f) {
            last_nz = j;
            cum += static_cast<double>(q[j]);
            if (target < cum) {
                chosen = j;
                break;
            }
        }
    }
    return (chosen >= 0) ? chosen : last_nz;
}

#endif /* device */

} /* namespace vegart */
