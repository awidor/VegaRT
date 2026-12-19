/*
 * VegaRT GPU-Resident Batched Sampler, Grammar Bitmask Applier, FP64 Logprob Calculator,
 * Sticky NaN/Inf Mailbox Guard, and Philox4x32-10 Position-Keyed Sampler (gfx906).
 *
 * Fast path (`vegart_gpu_sample_batch_fast`):
 *   - 64 blocks/row masked argmax + FP64 `ln Z` (greedy rows finish here).
 *   - Stochastic rows with `1 <= top_k <= 64` (or `top_k == 0` whose `top_p` nucleus closes inside
 *     the top 64): 128 blocks/row exact top-K (value desc, token asc), then 1 block/row FP64
 *     temperature / top_p distribution matching `sampling.rs`, inverse-CDF sampling, and exact
 *     Leviathan verification of an attached DFlash2 draft (`p(d)/q(d)` accept, residual
 *     `max(0, p - q)` on reject).
 *   - Remaining stochastic rows fall back to the 1 block/row bisection + Gumbel-max kernel.
 *   - Optional `out_verify_stats`: per-row Leviathan telemetry (`sum min(p, q)`, target p mass on q's
 *     top-3 and on q's support, q's own top-1 mass, sibling hits on reject) computed after the decision inputs are final and written to a
 *     separate buffer, so sampled tokens, uniforms and logprobs are bitwise identical with it on or off.
 *
 * Batch-invariant and chunk-invariant: every uniform is keyed by `(philox_seed, logical_pos, stream)`.
 * Zero fast-math, zero scratch spills, zero host-side vocab copy for greedy/stochastic decode.
 */
#include "vegart_kernels_internal.cuh"
#include "vegart_sampling.cuh"
#include "wave64.cuh"

namespace vegart::kernels {

namespace {

/* Exact Philox4x32-10 counter-based PRNG returning a uniform float in [1e-7f, 1.0f - 1e-7f]. */
__device__ __forceinline__ float philox_uniform_f32(uint64_t seed, uint32_t logical_pos,
                                                    uint32_t token_id) noexcept {
    const uint32_t c0 = vega_philox4x32_10(seed, token_id, logical_pos, 0x9E3779B9u, 0xBB67AE85u).x;
    /* Map top 24 bits strictly inside (0, 1) to guarantee finite Gumbel noise `-log(-log(u))`. */
    const float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ bool grammar_token_allowed(const uint32_t* mask_row, uint32_t tok) noexcept {
    if (mask_row == nullptr) return true;
    return ((mask_row[tok >> 5] >> (tok & 31u)) & 1u) != 0u;
}

__global__ void __launch_bounds__(256)
gpu_sample_batch_wave64_kernel(VegaSampleDesc desc) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= desc.num_rows) return;

    __shared__ float s_max[4];
    __shared__ uint32_t s_idx[4];
    __shared__ double s_sum64[4];
    __shared__ uint32_t s_cnt[4];
    __shared__ int s_nan_any;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint32_t vocab = desc.vocab_size;
    const float* row = desc.logits + static_cast<size_t>(r) * desc.logits_stride;
    const uint32_t mask_words = (vocab + 31u) >> 5;
    const uint32_t* mask_row = (desc.grammar_bitmasks != nullptr)
                                   ? (desc.grammar_bitmasks + static_cast<size_t>(r) * mask_words)
                                   : nullptr;

    if (tid == 0) s_nan_any = 0;
    __syncthreads();

    /* Pass 1: NaN/Inf audit + masked argmax (lowest token ID breaks ties deterministically). */
    float best_v = -3.402823466e+38f;
    uint32_t best_i = vocab;
    int local_nan = 0;

    for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
        const float v = row[i];
        if (!isfinite(v)) {
            local_nan = 1;
            continue;
        }
        if (!grammar_token_allowed(mask_row, i)) continue;
        if (best_i == vocab || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    if (local_nan != 0) atomicOr(&s_nan_any, 1);

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 64);
        const uint32_t oi = __shfl_xor(best_i, off, 64);
        if (oi < vocab && (best_i == vocab || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_max[wave] = best_v;
        s_idx[wave] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        if (s_nan_any != 0) {
            report_device_error(desc.device_error_mailbox, VEGA_ERR_NAN_DETECTED);
        }
        float m = -3.402823466e+38f;
        uint32_t bi = vocab;
        for (int w = 0; w < 4; ++w) {
            const uint32_t wi = s_idx[w];
            if (wi < vocab && (bi == vocab || s_max[w] > m || (s_max[w] == m && wi < bi))) {
                m = s_max[w];
                bi = wi;
            }
        }
        if (bi == vocab) {
            /* All tokens masked out or non-finite: report error and fall back to token 0 cleanly. */
            report_device_error(desc.device_error_mailbox,
                                s_nan_any ? VEGA_ERR_NAN_DETECTED : VEGA_ERR_INVALID_ARG);
            bi = 0u;
            m = isfinite(row[0]) ? row[0] : 0.0f;
        }
        s_max[0] = m;
        s_idx[0] = bi;
    }
    __syncthreads();

    const float max_v = s_max[0];
    const uint32_t argmax_i = s_idx[0];
    const float temp = desc.temperatures[r];

    /* Pass 2: Shifted FP64 exact ln(Z) = ln(sum exp(v - max_v)) for exact logprobs at all magnitudes. */
    double ln_z = 0.0;
    if (desc.out_token_logprobs != nullptr) {
        double part = 0.0;
        for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
            if (!grammar_token_allowed(mask_row, i)) continue;
            const float v = row[i];
            if (isfinite(v)) {
                part += exp(static_cast<double>(v) - static_cast<double>(max_v));
            }
        }
        part = wave64_sum_f64(part);
        if (lane == 0) s_sum64[wave] = part;
        __syncthreads();
        if (tid == 0) {
            const double z = s_sum64[0] + s_sum64[1] + s_sum64[2] + s_sum64[3];
            s_sum64[0] = (z > 0.0) ? log(z) : 0.0;
        }
        __syncthreads();
        ln_z = s_sum64[0];
    }

    if (temp <= 0.0f) {
        if (tid == 0) {
            desc.out_tokens[r] = argmax_i;
            if (desc.out_token_logprobs != nullptr) {
                desc.out_token_logprobs[r] = static_cast<float>(-ln_z);
            }
        }
        return;
    }

    /* Stochastic path: determine exact threshold for optional top_k and top_p via binary search. */
    const uint32_t top_k = desc.top_ks[r];
    const float top_p = desc.top_ps[r];
    const double inv_temp = 1.0 / static_cast<double>(temp);

    float cut_k = -3.402823466e+38f;
    if (top_k > 0u && top_k < vocab) {
        float lo = max_v - 128.0f;
        float hi = max_v;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            uint32_t cnt = 0u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
                if (!grammar_token_allowed(mask_row, i)) continue;
                const float v = row[i];
                if (isfinite(v) && v >= mid) ++cnt;
            }
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) cnt += __shfl_xor(cnt, off, 64);
            if (lane == 0) s_cnt[wave] = cnt;
            __syncthreads();
            const uint32_t tot = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
            if (tot > top_k) lo = mid;
            else hi = mid;
            __syncthreads();
        }
        cut_k = hi;
    }

    float cut_p = -3.402823466e+38f;
    if (top_p > 0.0f && top_p < 1.0f) {
        /* Compute temperature-scaled Z_t once in FP64. */
        double zt_part = 0.0;
        for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
            if (!grammar_token_allowed(mask_row, i)) continue;
            const float v = row[i];
            if (isfinite(v) && v >= cut_k) {
                zt_part += exp((static_cast<double>(v) - static_cast<double>(max_v)) * inv_temp);
            }
        }
        zt_part = wave64_sum_f64(zt_part);
        if (lane == 0) s_sum64[wave] = zt_part;
        __syncthreads();
        const double z_t = s_sum64[0] + s_sum64[1] + s_sum64[2] + s_sum64[3];
        __syncthreads();

        if (z_t > 0.0) {
            const double target = static_cast<double>(top_p) * z_t;
            float lo = fmaxf(cut_k, max_v - 128.0f * temp);
            float hi = max_v;
            for (int it = 0; it < 24; ++it) {
                const float mid = 0.5f * (lo + hi);
                double mass = 0.0;
                for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
                    if (!grammar_token_allowed(mask_row, i)) continue;
                    const float v = row[i];
                    if (isfinite(v) && v >= mid) {
                        mass += exp((static_cast<double>(v) - static_cast<double>(max_v)) * inv_temp);
                    }
                }
                mass = wave64_sum_f64(mass);
                if (lane == 0) s_sum64[wave] = mass;
                __syncthreads();
                const double tot_mass = s_sum64[0] + s_sum64[1] + s_sum64[2] + s_sum64[3];
                if (tot_mass >= target) lo = mid;
                else hi = mid;
                __syncthreads();
            }
            cut_p = lo;
        }
    }

    const float threshold = fminf(fmaxf(cut_k, cut_p), max_v);
    const uint64_t seed = desc.philox_seeds[r];
    const uint32_t pos = desc.logical_positions[r];

    /* Pass 3: Position-keyed Philox4x32-10 Gumbel-max selection over eligible tokens. */
    float win_score = -3.402823466e+38f;
    uint32_t win_tok = vocab;
    for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
        if (!grammar_token_allowed(mask_row, i)) continue;
        const float v = row[i];
        if (!isfinite(v)) continue;
        if (v < threshold && i != argmax_i) continue;
        const float u = philox_uniform_f32(seed, pos, i);
        const float gumbel = -logf(-logf(u));
        const float score = static_cast<float>((static_cast<double>(v) - static_cast<double>(max_v)) * inv_temp) + gumbel;
        if (win_tok == vocab || score > win_score || (score == win_score && i < win_tok)) {
            win_score = score;
            win_tok = i;
        }
    }

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float os = __shfl_xor(win_score, off, 64);
        const uint32_t oi = __shfl_xor(win_tok, off, 64);
        if (oi < vocab && (win_tok == vocab || os > win_score || (os == win_score && oi < win_tok))) {
            win_score = os;
            win_tok = oi;
        }
    }
    if (lane == 0) {
        s_max[wave] = win_score;
        s_idx[wave] = win_tok;
    }
    __syncthreads();

    if (tid == 0) {
        float best_s = -3.402823466e+38f;
        uint32_t chosen = argmax_i;
        bool has_any = false;
        for (int w = 0; w < 4; ++w) {
            const uint32_t wi = s_idx[w];
            if (wi < vocab && (!has_any || s_max[w] > best_s || (s_max[w] == best_s && wi < chosen))) {
                best_s = s_max[w];
                chosen = wi;
                has_any = true;
            }
        }
        desc.out_tokens[r] = chosen;
        if (desc.out_token_logprobs != nullptr) {
            const float cv = row[chosen];
            desc.out_token_logprobs[r] =
                isfinite(cv)
                    ? static_cast<float>((static_cast<double>(cv) - static_cast<double>(max_v)) - ln_z)
                    : -3.402823466e+38f;
        }
    }
}

constexpr int kSampleParts = 64;
constexpr int kTopKParts = 128;        /* top-K blocks/row: ceil(248,320 / 128) = 1,940 <= 2,048 */
constexpr int kTopKMax = 64;           /* widest exact candidate set (one candidate per merge lane) */
constexpr int kTopKRegs = 8;           /* 8 x 256 = 2,048 register-resident logits per block */
constexpr int kVerifyRanks = 4;        /* q ranks kept for verify telemetry: top-3 plus one spare for d */
constexpr int kCfAlts = 2 * static_cast<int>(VEGA_VERIFY_CF_TEMPS); /* counterfactual proposals per row */
static_assert(kCfAlts <= 64, "counterfactual proposals are built one per wave-1 lane");

/* 1 / r for the counterfactual relative draft temperatures r (`VEGA_VERIFY_CF_TEMPS` grid). */
__device__ __forceinline__ double cf_inv_rel_temp(int i) noexcept {
    switch (i) {
        case 0: return 1.0 / 0.6;
        case 1: return 1.0 / 0.7;
        case 2: return 1.0 / 0.8;
        case 3: return 1.0 / 0.9;
        case 4: return 1.0;
        case 5: return 1.0 / 1.15;
        case 6: return 1.0 / 1.3;
        default: return 1.0 / 1.5;
    }
}
constexpr uint32_t kInvalidTok = 0xFFFFFFFFu;

struct alignas(16) SamplePartEntry {
    double sum64;      /* shifted FP64 sum exp(v - max) (T = 1, for logprobs) */
    double sum_t;      /* shifted FP64 sum exp((v - max) / T) (top_k == 0 nucleus coverage) */
    float max_v;
    uint32_t max_i;
    uint32_t nan_flag;
    uint32_t handled;  /* parts[r * 64].handled = 1 once the exact top-K path sampled row r */
};
static_assert(sizeof(SamplePartEntry) == 32, "SamplePartEntry size");

/* Exact top-K width for a stochastic row, or 0 when the row needs the full-vocab fallback. */
__device__ __forceinline__ int fast_stoch_width(uint32_t top_k, float top_p) noexcept {
    if (top_k >= 1u && top_k <= static_cast<uint32_t>(kTopKMax)) return static_cast<int>(top_k);
    if (top_k == 0u && top_p < 1.0f) return kTopKMax;
    return 0;
}

/* Value desc, token asc. Invalid entries carry `-inf` and never beat a finite logit. */
__device__ __forceinline__ bool topk_better(float va, uint32_t ia, float vb, uint32_t ib) noexcept {
    return (va > vb) || (va == vb && ia < ib);
}

/* Pass 1 (64 blocks/row -> saturates all 60 CUs!): masked argmax + sticky NaN audit. */
__global__ void __launch_bounds__(256)
gpu_sample_fast_max_kernel(VegaSampleDesc desc, SamplePartEntry* __restrict__ parts) {
    __shared__ float s_max[4];
    __shared__ uint32_t s_idx[4];
    __shared__ int s_nan;

    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (r >= desc.num_rows || b >= static_cast<uint32_t>(kSampleParts)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint32_t vocab = desc.vocab_size;
    const uint32_t chunk = (vocab + static_cast<uint32_t>(kSampleParts) - 1u) / static_cast<uint32_t>(kSampleParts);
    const uint32_t lo = b * chunk;
    const uint32_t hi = min(vocab, lo + chunk);
    const float* row = desc.logits + static_cast<size_t>(r) * desc.logits_stride;
    const uint32_t mask_words = (vocab + 31u) >> 5;
    const uint32_t* mask_row = (desc.grammar_bitmasks != nullptr)
                                   ? (desc.grammar_bitmasks + static_cast<size_t>(r) * mask_words)
                                   : nullptr;

    if (tid == 0) s_nan = 0;
    __syncthreads();

    float best_v = -3.402823466e+38f;
    uint32_t best_i = vocab;
    int local_nan = 0;

    for (uint32_t i = lo + static_cast<uint32_t>(tid); i < hi; i += 256u) {
        const float v = row[i];
        if (!isfinite(v)) {
            local_nan = 1;
            continue;
        }
        if (!grammar_token_allowed(mask_row, i)) continue;
        if (best_i == vocab || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    if (local_nan != 0) atomicOr(&s_nan, 1);

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 64);
        const uint32_t oi = __shfl_xor(best_i, off, 64);
        if (oi < vocab && (best_i == vocab || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_max[wave] = best_v;
        s_idx[wave] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float m = -3.402823466e+38f;
        uint32_t bi = vocab;
        for (int w = 0; w < 4; ++w) {
            const uint32_t wi = s_idx[w];
            if (wi < vocab && (bi == vocab || s_max[w] > m || (s_max[w] == m && wi < bi))) {
                m = s_max[w];
                bi = wi;
            }
        }
        SamplePartEntry& dst = parts[static_cast<size_t>(r) * kSampleParts + b];
        dst.max_v = m;
        dst.max_i = bi;
        dst.nan_flag = static_cast<uint32_t>(s_nan);
        dst.sum64 = 0.0;
        dst.sum_t = 0.0;
        dst.handled = 0u;
    }
}

/* Pass 1b (1 wave64/row): reduce 64 partials into global row max & argmax stored in parts[r * 64 + 0]. */
__global__ void __launch_bounds__(64)
gpu_sample_fast_max_merge_kernel(VegaSampleDesc desc, SamplePartEntry* __restrict__ parts) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= desc.num_rows) return;
    const int lane = static_cast<int>(threadIdx.x); /* 0..63 == partial index */
    const uint32_t vocab = desc.vocab_size;

    const SamplePartEntry e = parts[static_cast<size_t>(r) * kSampleParts + lane];
    float best_v = e.max_v;
    uint32_t best_i = e.max_i;
    const unsigned long long nan_ballot = __ballot(e.nan_flag != 0u);

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 64);
        const uint32_t oi = __shfl_xor(best_i, off, 64);
        if (oi < vocab && (best_i == vocab || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        if (nan_ballot != 0ull) {
            report_device_error(desc.device_error_mailbox, VEGA_ERR_NAN_DETECTED);
        }
        if (best_i == vocab) {
            report_device_error(desc.device_error_mailbox,
                                (nan_ballot != 0ull) ? VEGA_ERR_NAN_DETECTED : VEGA_ERR_INVALID_ARG);
            const float* row = desc.logits + static_cast<size_t>(r) * desc.logits_stride;
            best_i = 0u;
            best_v = isfinite(row[0]) ? row[0] : 0.0f;
        }
        parts[static_cast<size_t>(r) * kSampleParts].max_v = best_v;
        parts[static_cast<size_t>(r) * kSampleParts].max_i = best_i;
        if (desc.temperatures[r] <= 0.0f) {
            desc.out_tokens[r] = best_i;
            if (desc.out_token_logprobs == nullptr) {
                /* Done for greedy without logprobs. */
            }
        }
    }
}

/* Pass 2 (64 blocks/row): exact shifted FP64 exp sums across all 60 CUs: `sum64` (T = 1) for
 * logprobs, plus `sum_t` (temperature-scaled) for stochastic `top_k == 0` nucleus rows. */
__global__ void __launch_bounds__(256)
gpu_sample_fast_sum_kernel(VegaSampleDesc desc, SamplePartEntry* __restrict__ parts) {
    __shared__ double s_sum64[4];
    __shared__ double s_sum_t[4];
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (r >= desc.num_rows || b >= static_cast<uint32_t>(kSampleParts)) return;
    const float temp = desc.temperatures[r];
    const bool need_z1 = desc.out_token_logprobs != nullptr;
    const bool need_zt = temp > 0.0f && desc.top_ks[r] == 0u && desc.top_ps[r] < 1.0f;
    if (!need_z1 && !need_zt) return;
    const double inv_temp = need_zt ? 1.0 / static_cast<double>(temp) : 0.0;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint32_t vocab = desc.vocab_size;
    const uint32_t chunk = (vocab + static_cast<uint32_t>(kSampleParts) - 1u) / static_cast<uint32_t>(kSampleParts);
    const uint32_t lo = b * chunk;
    const uint32_t hi = min(vocab, lo + chunk);
    const float* row = desc.logits + static_cast<size_t>(r) * desc.logits_stride;
    const uint32_t mask_words = (vocab + 31u) >> 5;
    const uint32_t* mask_row = (desc.grammar_bitmasks != nullptr)
                                   ? (desc.grammar_bitmasks + static_cast<size_t>(r) * mask_words)
                                   : nullptr;
    const double max_d = static_cast<double>(parts[static_cast<size_t>(r) * kSampleParts].max_v);

    double part = 0.0;
    double part_t = 0.0;
    for (uint32_t i = lo + static_cast<uint32_t>(tid); i < hi; i += 256u) {
        if (!grammar_token_allowed(mask_row, i)) continue;
        const float v = row[i];
        if (isfinite(v)) {
            const double dv = static_cast<double>(v) - max_d;
            if (need_z1) part += exp(dv);
            if (need_zt) part_t += exp(dv * inv_temp);
        }
    }
    part = wave64_sum_f64(part);
    part_t = wave64_sum_f64(part_t);
    if (lane == 0) {
        s_sum64[wave] = part;
        s_sum_t[wave] = part_t;
    }
    __syncthreads();
    if (tid == 0) {
        SamplePartEntry& dst = parts[static_cast<size_t>(r) * kSampleParts + b];
        dst.sum64 = (s_sum64[0] + s_sum64[1]) + (s_sum64[2] + s_sum64[3]);
        dst.sum_t = (s_sum_t[0] + s_sum_t[1]) + (s_sum_t[2] + s_sum_t[3]);
    }
}

/* Pass 2b (1 wave64/row): finalize exact FP64 greedy logprob, or fall through for stochastic rows. */
__global__ void __launch_bounds__(64)
gpu_sample_fast_sum_merge_kernel(VegaSampleDesc desc, const SamplePartEntry* __restrict__ parts) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= desc.num_rows) return;
    if (desc.out_token_logprobs == nullptr || desc.temperatures[r] > 0.0f) return;
    const int lane = static_cast<int>(threadIdx.x);
    const double s = wave64_sum_f64(parts[static_cast<size_t>(r) * kSampleParts + lane].sum64);
    if (lane == 0) {
        const double ln_z = (s > 0.0) ? log(s) : 0.0;
        desc.out_token_logprobs[r] = static_cast<float>(-ln_z);
    }
}

/* Fused Pass 1+3 (128 blocks/row): single-pass HBM load of `logits` computing BOTH per-block
 * masked max + sticky NaN audit AND exact sorted per-block top-K with 1-thread register refill!
 * Cuts `logits` HBM bandwidth 2x vs separate max + topk passes (3x once unused FP64 logprob
 * sums are skipped) and inner-loop VGPR scans 4x while staying 100% bitwise exact. */
__global__ void __launch_bounds__(256)
gpu_sample_fast_max_topk_kernel(VegaSampleDesc desc, SamplePartEntry* __restrict__ parts,
                                float* __restrict__ top_v, uint32_t* __restrict__ top_i) {
    __shared__ float wv[4];
    __shared__ int wi[4];
    __shared__ int s_wnan[4];
    __shared__ int s_win;

    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (r >= desc.num_rows || b >= static_cast<uint32_t>(kTopKParts)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint32_t vocab = desc.vocab_size;
    const int cs = static_cast<int>((vocab + static_cast<uint32_t>(kTopKParts) - 1u) / static_cast<uint32_t>(kTopKParts));
    const uint32_t c0 = b * static_cast<uint32_t>(cs);
    const uint32_t c1 = min(vocab, c0 + static_cast<uint32_t>(cs));
    const int n_iters = (cs + 255) >> 8;
    const float* row = desc.logits + static_cast<size_t>(r) * desc.logits_stride;
    const uint32_t mask_words = (vocab + 31u) >> 5;
    const uint32_t* mask_row = (desc.grammar_bitmasks != nullptr)
                                   ? (desc.grammar_bitmasks + static_cast<size_t>(r) * mask_words)
                                   : nullptr;

    float v_reg[kTopKRegs];
    float my_bv = -INFINITY;
    int my_bi = 0x7fffffff;
    int local_nan = 0;
#pragma unroll
    for (int it = 0; it < kTopKRegs; ++it) {
        const int i = tid + it * 256;
        const uint32_t gi = c0 + static_cast<uint32_t>(i);
        float v = -INFINITY;
        if (i < cs && gi < c1) {
            const float x = row[gi];
            if (!isfinite(x)) {
                local_nan = 1;
            } else if (grammar_token_allowed(mask_row, gi)) {
                v = x;
                if (topk_better(v, static_cast<uint32_t>(i), my_bv, static_cast<uint32_t>(my_bi))) {
                    my_bv = v;
                    my_bi = i;
                }
            }
        }
        v_reg[it] = v;
    }

    const int w_nan = (__ballot(local_nan) != 0ull) ? 1 : 0;
    if (lane == 0) s_wnan[wave] = w_nan;
    __syncthreads();
    if (tid == 0) {
        const uint32_t b_nan = ((s_wnan[0] | s_wnan[1] | s_wnan[2] | s_wnan[3]) != 0) ? 1u : 0u;
        SamplePartEntry* prow = parts + static_cast<size_t>(r) * kSampleParts;
        if (b < static_cast<uint32_t>(kSampleParts)) {
            prow[b].nan_flag = b_nan;
        } else {
            prow[b - static_cast<uint32_t>(kSampleParts)].handled = b_nan;
        }
    }

    const float temp = desc.temperatures[r];
    const int kw = (temp > 0.0f) ? fast_stoch_width(desc.top_ks[r], desc.top_ps[r]) : 0;
    const int kw_eff = (kw > 0) ? kw : 1;

    const size_t obase = static_cast<size_t>(r) * kTopKMax * kTopKParts + b;
    for (int k = 0; k < kw_eff; ++k) {
        float bv = my_bv;
        int bi = my_bi;
        auto merge_pair = [&](float ov, int oi) {
            if (topk_better(ov, static_cast<uint32_t>(oi), bv, static_cast<uint32_t>(bi))) { bv = ov; bi = oi; }
        };
        merge_pair(__shfl_xor(bv, 32, 64), __shfl_xor(bi, 32, 64));
        merge_pair(vega_ds_swizzle_f32<0x401F>(bv), vega_ds_swizzle_i32<0x401F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x201F>(bv), vega_ds_swizzle_i32<0x201F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x101F>(bv), vega_ds_swizzle_i32<0x101F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x081F>(bv), vega_ds_swizzle_i32<0x081F>(bi));
        merge_pair(vega_ds_swizzle_f32<0x041F>(bv), vega_ds_swizzle_i32<0x041F>(bi));
        if (lane == 0) {
            wv[wave] = bv;
            wi[wave] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 4; ++w) {
                if (topk_better(wv[w], static_cast<uint32_t>(wi[w]), v, static_cast<uint32_t>(ix))) {
                    v = wv[w];
                    ix = wi[w];
                }
            }
            const bool valid = isfinite(v);
            top_v[obase + static_cast<size_t>(k) * kTopKParts] = valid ? v : -INFINITY;
            top_i[obase + static_cast<size_t>(k) * kTopKParts] = valid ? (c0 + static_cast<uint32_t>(ix)) : kInvalidTok;
            s_win = valid ? ix : -1;
        }
        __syncthreads();
        const int wix = s_win;
        if (wix < 0 || k + 1 == kw_eff) break;
        if ((wix & 255) == tid) {
            const int slot = wix >> 8;
            my_bv = -INFINITY;
            my_bi = 0x7fffffff;
#pragma unroll
            for (int it = 0; it < kTopKRegs; ++it) {
                if (it == slot) v_reg[it] = -INFINITY;
                if (it < n_iters) {
                    const int i = tid + it * 256;
                    if (topk_better(v_reg[it], static_cast<uint32_t>(i), my_bv, static_cast<uint32_t>(my_bi))) {
                        my_bv = v_reg[it];
                        my_bi = i;
                    }
                }
            }
        }
    }
}

/* Fused Pass 1b (2 wave64s = 128 threads/row): reduce 128 block maxes & NaN flags into parts[r*64]. */
__global__ void __launch_bounds__(128)
gpu_sample_fast_max_merge_128_kernel(VegaSampleDesc desc, SamplePartEntry* __restrict__ parts,
                                     const float* __restrict__ top_v, const uint32_t* __restrict__ top_i) {
    __shared__ float s_max[2];
    __shared__ uint32_t s_idx[2];
    __shared__ uint32_t s_nan[2];

    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= desc.num_rows) return;
    const int tid = static_cast<int>(threadIdx.x); /* 0..127 */
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const uint32_t vocab = desc.vocab_size;

    const size_t obase = static_cast<size_t>(r) * kTopKMax * kTopKParts + static_cast<size_t>(tid);
    const uint32_t raw_i = top_i[obase];
    float best_v = (raw_i == kInvalidTok) ? -3.402823466e+38f : top_v[obase];
    uint32_t best_i = (raw_i == kInvalidTok) ? vocab : raw_i;

    SamplePartEntry* prow = parts + static_cast<size_t>(r) * kSampleParts;
    const uint32_t nf = (tid < kSampleParts) ? prow[tid].nan_flag : prow[tid - kSampleParts].handled;
    const unsigned long long nan_ballot = __ballot(nf != 0u);

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 64);
        const uint32_t oi = __shfl_xor(best_i, off, 64);
        if (oi < vocab && (best_i == vocab || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_max[wave] = best_v;
        s_idx[wave] = best_i;
        s_nan[wave] = (nan_ballot != 0ull) ? 1u : 0u;
    }
    __syncthreads();

    if (tid < kSampleParts) {
        prow[tid].sum64 = 0.0;
        prow[tid].sum_t = 0.0;
        prow[tid].handled = 0u;
    }
    if (tid == 0) {
        float m = s_max[0];
        uint32_t bi = s_idx[0];
        if (s_idx[1] < vocab && (bi == vocab || s_max[1] > m || (s_max[1] == m && s_idx[1] < bi))) {
            m = s_max[1];
            bi = s_idx[1];
        }
        const bool any_nan = (s_nan[0] | s_nan[1]) != 0u;
        if (any_nan) {
            report_device_error(desc.device_error_mailbox, VEGA_ERR_NAN_DETECTED);
        }
        if (bi == vocab) {
            report_device_error(desc.device_error_mailbox,
                                any_nan ? VEGA_ERR_NAN_DETECTED : VEGA_ERR_INVALID_ARG);
            const float* row = desc.logits + static_cast<size_t>(r) * desc.logits_stride;
            bi = 0u;
            m = isfinite(row[0]) ? row[0] : 0.0f;
        }
        prow[0].max_v = m;
        prow[0].max_i = bi;
        if (desc.temperatures[r] <= 0.0f) {
            desc.out_tokens[r] = bi;
        }
    }
}

/* Inverse-CDF walk over non-negative FP64 weights; returns the last positive index if `target`
 * lands on the rounding edge, or -1 when every weight is zero. */
__device__ __forceinline__ int walk_cdf_f64(const double* w, int n, double target) noexcept {
    double cum = 0.0;
    int last = -1;
    for (int j = 0; j < n; ++j) {
        if (w[j] > 0.0) {
            last = j;
            cum += w[j];
            if (target < cum) return j;
        }
    }
    return last;
}

/* Pass 4 (1 block of 128 threads/row): merge the 128 sorted per-block lists into the exact global
 * top-K (thread b owns list b), build the FP64 temperature / top_p distribution exactly as
 * `sampling_distribution_fp64`, then either sample it (`kVegaStreamSample`) or Leviathan-verify the
 * attached draft: accept `d` iff `p(d) >= q(d)` or `u * q(d) < p(d)` (`kVegaStreamAccept`), else draw
 * from `max(0, p - q)` with `d` pinned to 0 (`kVegaStreamResidual`). Rows whose `top_k == 0`
 * nucleus does not close inside the top 64 are left unhandled for the fallback kernel.
 * With `out_verify_stats`, verified rows also get `VegaSpecVerifyStats` (phase S + end of phase C);
 * phase S only reads LDS that phases A/B finished writing and writes `s_qrank` / `s_vstat`. */
template <bool nano>
__global__ void __launch_bounds__(128)
gpu_sample_topk_merge_kernel(VegaSampleDesc desc, SamplePartEntry* __restrict__ parts,
                             const float* __restrict__ top_v, const uint32_t* __restrict__ top_i,
                             const uint32_t* nano_params) {
    __shared__ float s_v[kTopKMax];
    __shared__ uint32_t s_i[kTopKMax];
    __shared__ double s_w[kTopKMax];
    __shared__ double s_res[kTopKMax];
    __shared__ uint32_t s_qt[kVegaQCands];
    __shared__ float s_qp[kVegaQCands];
    __shared__ float s_wv[2];
    __shared__ uint32_t s_wi[2];
    __shared__ int s_wb[2];
    __shared__ double s_z[2];
    __shared__ double s_norm;
    __shared__ double s_pd;
    __shared__ int s_jd;
    __shared__ int s_keep;
    __shared__ int s_qrank[kVerifyRanks];   /* q slot at rank 0..3 (weight desc, slot asc), -1 = none */
    __shared__ double s_vstat[5];           /* overlap, p mass on q top-1 / top-2 / top-3 tokens, on supp(q) */
    __shared__ int s_qord[kVegaQCands];     /* q slot at every rank (weight desc, slot asc) */
    __shared__ double s_pq[kVegaQCands];    /* target p of each q slot's token (0 off p's support) */
    __shared__ double s_cfq[kCfAlts][kVegaQCands];
    __shared__ double s_cf[kCfAlts];

    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= desc.num_rows) return;
    const float temp = desc.temperatures[r];
    if (!(temp > 0.0f)) return;
    const uint32_t top_k = desc.top_ks[r];
    const float top_p = desc.top_ps[r];
    const int kw = fast_stoch_width(top_k, top_p);
    if (kw == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    SamplePartEntry* prow = parts + static_cast<size_t>(r) * kSampleParts;

    if (wave == 0) {
        const double z1 = wave64_sum_f64(prow[lane].sum64);
        const double zt = wave64_sum_f64(prow[lane].sum_t);
        if (lane == 0) {
            s_z[0] = z1;
            s_z[1] = zt;
        }
    }

    /* K-way merge of 128 sorted lists: one block-wide argmax per output rank. */
    const size_t lbase = static_cast<size_t>(r) * kTopKMax * kTopKParts + static_cast<size_t>(tid);
    int pk = 0;
    float hv = top_v[lbase];
    uint32_t hi = top_i[lbase];
    int n_valid = 0;
    for (int k = 0; k < kw; ++k) {
        float bv = hv;
        uint32_t bi = hi;
        int bb = tid;
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const uint32_t oi = __shfl_xor(bi, off, 64);
            const int ob = __shfl_xor(bb, off, 64);
            if (topk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bb = ob;
            }
        }
        if (lane == 0) {
            s_wv[wave] = bv;
            s_wi[wave] = bi;
            s_wb[wave] = bb;
        }
        __syncthreads();
        float v = s_wv[0];
        uint32_t ix = s_wi[0];
        int owner = s_wb[0];
        if (topk_better(s_wv[1], s_wi[1], v, ix)) {
            v = s_wv[1];
            ix = s_wi[1];
            owner = s_wb[1];
        }
        __syncthreads();
        if (ix == kInvalidTok) break;
        if (tid == 0) {
            s_v[k] = v;
            s_i[k] = ix;
        }
        if (tid == owner) {
            ++pk;
            if (pk < kw) {
                hv = top_v[lbase + static_cast<size_t>(pk) * kTopKParts];
                hi = top_i[lbase + static_cast<size_t>(pk) * kTopKParts];
            } else {
                hv = -INFINITY;
                hi = kInvalidTok;
            }
        }
        n_valid = k + 1;
    }
    __syncthreads();

    const double max_d = static_cast<double>(prow[0].max_v);
    const double inv_temp = 1.0 / static_cast<double>(temp);
    if (tid < n_valid) {
        s_w[tid] = exp((static_cast<double>(s_v[tid]) - max_d) * inv_temp);
    }
    const uint32_t d = (desc.draft_tokens != nullptr) ? desc.draft_tokens[r] : kVegaNoDraft;
    if (d != kVegaNoDraft && tid < kVegaQCands) {
        s_qt[tid] = desc.draft_q_toks[static_cast<size_t>(r) * kVegaQCands + tid];
        s_qp[tid] = desc.draft_q_probs[static_cast<size_t>(r) * kVegaQCands + tid];
    }
    __syncthreads();

    // Native Nano verifies greedy drafts using the CPU sampler's ChaCha
    // uniforms, not a second generator. The common full-vocabulary softmax
    // denominator cancels in min-p, top-p and the normalized draw. Close
    // decisions, or a min-p tail beyond 64 ranks, request dense CPU replay.
    if constexpr (nano) {
        if (tid != 0) return;
        desc.out_tokens[r] = kInvalidTok;
        if (!n_valid) return;
        const double floor = __uint_as_float(nano_params[r]);
        const bool uncapped = nano_params[desc.num_rows + r] != 0;
        const double u = __longlong_as_double(
            static_cast<unsigned long long>(nano_params[2 * desc.num_rows + r]) |
            (static_cast<unsigned long long>(nano_params[3 * desc.num_rows + r]) << 32));
        constexpr double guard = 1e-10;
        int count = 0;
        double total = 0;
        for (int j = 0; j < n_valid; ++j) {
            double w = s_w[j];
            if (floor > 0 && fabs(w - floor) < guard) return;
            if (w < floor) break;
            total += w;
            ++count;
        }
        if (!count || (uncapped && count == kTopKMax)) return;
        if (top_p < 1.f) {
            const double cutoff = total * double(top_p);
            double prefix = 0;
            for (int j = 0; j < count; ++j) {
                prefix += s_w[j];
                if (fabs(prefix - cutoff) < guard * total) return;
                if (prefix >= cutoff) {
                    count = j + 1;
                    total = prefix;
                    break;
                }
            }
        }
        // SequenceSampler walks the surviving candidates by token ID.
        for (int j = 1; j < count; ++j) {
            const unsigned id = s_i[j];
            const double w = s_w[j];
            int i = j;
            while (i > 0 && s_i[i - 1] > id) {
                s_i[i] = s_i[i - 1];
                s_w[i] = s_w[i - 1];
                --i;
            }
            s_i[i] = id;
            s_w[i] = w;
        }
        double cum = 0;
        for (int j = 0; j < count; ++j) {
            cum += s_w[j] / total;
            if (fabs(cum - u) < guard) return;
            if (u < cum) {
                desc.out_tokens[r] = s_i[j];
                return;
            }
        }
        return;
    }

    /* Phase A (1 thread): top_p nucleus + normalization, sequential FP64 in rank order. */
    if (tid == 0) {
        int keep = 0;
        double norm = 0.0;
        if (n_valid > 0) {
            double sum_all = 0.0;
            for (int j = 0; j < n_valid; ++j) sum_all += s_w[j];
            /* top_k == 0 with all 64 slots filled: the candidate pool is the whole vocabulary. */
            const bool full_vocab = (top_k == 0u && n_valid == kTopKMax);
            if (full_vocab) sum_all = s_z[1];
            keep = n_valid;
            if (top_p < 1.0f) {
                const double cutoff = sum_all * static_cast<double>(top_p);
                double cum = 0.0;
                keep = full_vocab ? 0 : n_valid; /* full-vocab nucleus not closed -> fallback */
                for (int j = 0; j < n_valid; ++j) {
                    cum += s_w[j];
                    if (cum >= cutoff) {
                        keep = j + 1;
                        break;
                    }
                }
            }
            for (int j = 0; j < keep; ++j) norm += s_w[j];
        }
        s_keep = keep;
        s_norm = norm;
        s_pd = 0.0;
        s_jd = -1;
        for (int k = 0; k < kVerifyRanks; ++k) s_qrank[k] = -1;
    }
    __syncthreads();
    const int keep = s_keep;
    if (keep == 0) return;

    /* Phase B (1 thread/candidate): p(x), q(x), residual max(0, p - q) with p(d) captured. */
    if (d != kVegaNoDraft && tid < keep) {
        const uint32_t x = s_i[tid];
        const double px = s_w[tid] / s_norm;
        const double sq = vega_q16_total(s_qp);
        double qx_raw = 0.0;
        for (int m = 0; m < kVegaQCands; ++m) {
            if (s_qt[m] == x) qx_raw += static_cast<double>(s_qp[m]);
        }
        const double qx = qx_raw / sq;
        if (x == d) {
            s_pd = px;
            s_jd = tid;
            s_res[tid] = 0.0;
        } else {
            s_res[tid] = fmax(px - qx, 0.0);
        }
    }
    __syncthreads();

    /* Phase S (telemetry, block-uniform condition): S1 ranks the q slots and looks up each slot's
     * target p on lanes 64..79 while S2 waits; then S2 reduces sum min(p, q), the p mass on q's
     * top-3 tokens and the p mass on supp(q) over wave 0 while S3 (lanes 64..79) re-tempers q into
     * the counterfactual proposals and sums min(p, q') over the q slots. All read only LDS final
     * after phase B, so phase C's inputs are untouched. */
    const bool want_stats = (desc.out_verify_stats != nullptr) && (d != kVegaNoDraft);
    if (want_stats) {
        if (tid >= 64 && tid < 64 + kVegaQCands) {
            const int m = tid - 64;
            const float wm = s_qp[m];
            int rank = 0;
            for (int n = 0; n < kVegaQCands; ++n) {
                const float wn = s_qp[n];
                rank += (wn > wm || (wn == wm && n < m)) ? 1 : 0;
            }
            if (rank < kVerifyRanks && wm > 0.0f) s_qrank[rank] = m;
            s_qord[rank] = m;
            const uint32_t tm = s_qt[m];
            double pm = 0.0;
            for (int j = 0; j < keep; ++j) {
                if (s_i[j] == tm) pm = s_w[j] / s_norm;
            }
            s_pq[m] = pm;
        }
        __syncthreads();
        if (tid >= 64 && tid < 64 + kCfAlts) {
            /* S3: counterfactual q' = q^(1/r) (exactly the drafter's softmax at T_draft * r over the
             * same scores), optionally cut to the shortest rank prefix reaching top_p. */
            const int alt = tid - 64;
            const double inv_r = cf_inv_rel_temp(alt >> 1);
            const bool cut = (alt & 1) != 0;
            const double sq = vega_q16_total(s_qp);
            double* qa = s_cfq[alt];
            double tot = 0.0;
            for (int m = 0; m < kVegaQCands; ++m) {
                const double qm = (sq > 0.0) ? static_cast<double>(s_qp[m]) / sq : 0.0;
                qa[m] = (qm > 0.0) ? exp(log(qm) * inv_r) : 0.0;
                tot += qa[m];
            }
            if (cut && top_p < 1.0f && tot > 0.0) {
                const double cutoff = tot * static_cast<double>(top_p);
                int keep_r = kVegaQCands;
                double cum = 0.0;
                for (int k = 0; k < kVegaQCands; ++k) {
                    cum += qa[s_qord[k]];
                    if (cum >= cutoff) {
                        keep_r = k + 1;
                        break;
                    }
                }
                tot = 0.0;
                for (int k = 0; k < kVegaQCands; ++k) {
                    const int sl = s_qord[k];
                    if (k >= keep_r) {
                        qa[sl] = 0.0;
                    } else {
                        tot += qa[sl];
                    }
                }
            }
            double ov_cf = 0.0;
            if (tot > 0.0) {
                /* A token repeated across slots counts once (its q' summed over its slots). */
                for (int m = 0; m < kVegaQCands; ++m) {
                    bool first = true;
                    double qx = 0.0;
                    for (int n = 0; n < kVegaQCands; ++n) {
                        if (s_qt[n] == s_qt[m]) {
                            first = first && (n >= m);
                            qx += qa[n];
                        }
                    }
                    if (first) ov_cf += fmin(s_pq[m], qx / tot);
                }
            }
            s_cf[alt] = ov_cf;
        }
        if (wave == 0) {
            double ov = 0.0;
            double pm1 = 0.0;
            double pm2 = 0.0;
            double pm3 = 0.0;
            double psup = 0.0;
            if (tid < keep) {
                const uint32_t x = s_i[tid];
                const double px = s_w[tid] / s_norm;
                const double sq = vega_q16_total(s_qp);
                double qx_raw = 0.0;
                for (int m = 0; m < kVegaQCands; ++m) {
                    if (s_qt[m] == x) qx_raw += static_cast<double>(s_qp[m]);
                }
                ov = (sq > 0.0) ? fmin(px, qx_raw / sq) : 0.0;
                psup = (qx_raw > 0.0) ? px : 0.0;
                /* A token repeated across q slots counts once, at its best rank. */
                int first = kVerifyRanks;
                for (int k = kVerifyRanks - 1; k >= 0; --k) {
                    const int sl = s_qrank[k];
                    if (sl >= 0 && s_qt[sl] == x) first = k;
                }
                pm1 = (first < 1) ? px : 0.0;
                pm2 = (first < 2) ? px : 0.0;
                pm3 = (first < 3) ? px : 0.0;
            }
            ov = wave64_sum_f64(ov);
            pm1 = wave64_sum_f64(pm1);
            pm2 = wave64_sum_f64(pm2);
            pm3 = wave64_sum_f64(pm3);
            psup = wave64_sum_f64(psup);
            if (lane == 0) {
                s_vstat[0] = ov;
                s_vstat[1] = pm1;
                s_vstat[2] = pm2;
                s_vstat[3] = pm3;
                s_vstat[4] = psup;
            }
        }
        __syncthreads(); /* s_cf (wave 1) -> phase C (thread 0) */
    }
    if (tid != 0) return;

    /* Phase C (1 thread): Leviathan accept / residual, or plain sample. */
    const uint64_t seed = desc.philox_seeds[r];
    const uint32_t pos = desc.logical_positions[r];
    int cj = -1;
    bool verified = false;
    if (d != kVegaNoDraft) {
        const double sq = vega_q16_total(s_qp);
        double qd_raw = 0.0;
        for (int m = 0; m < kVegaQCands; ++m) {
            if (s_qt[m] == d) qd_raw += static_cast<double>(s_qp[m]);
        }
        if (sq > 0.0 && isfinite(sq) && qd_raw > 0.0) {
            verified = true;
            const double qd = qd_raw / sq;
            const double pd = s_pd;
            const double ua = vega_philox_u01(seed, pos, kVegaStreamAccept);
            if (pd >= qd || ua * qd < pd) {
                cj = s_jd;
            } else {
                double res_total = 0.0;
                for (int j = 0; j < keep; ++j) res_total += s_res[j];
                cj = walk_cdf_f64(s_res, keep, vega_philox_u01(seed, pos, kVegaStreamResidual) * res_total);
                if (cj < 0) {
                    /* Unreachable in exact arithmetic (reject implies residual mass >= q(d) - p(d) > 0);
                     * on a rounding-degenerate residual pick the best non-draft candidate. */
                    cj = 0;
                    for (int j = 0; j < keep; ++j) {
                        if (s_i[j] != d) {
                            cj = j;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (!verified) {
        cj = walk_cdf_f64(s_w, keep, vega_philox_u01(seed, pos, kVegaStreamSample) * s_norm);
    }

    desc.out_tokens[r] = s_i[cj];
    if (desc.out_token_logprobs != nullptr) {
        const double z1 = s_z[0];
        const double ln_z = (z1 > 0.0) ? log(z1) : 0.0;
        desc.out_token_logprobs[r] = static_cast<float>((static_cast<double>(s_v[cj]) - max_d) - ln_z);
    }
    if (want_stats) {
        VegaSpecVerifyStats vs{};
        if (verified) {
            const uint32_t x = s_i[cj];
            uint32_t flags = VEGA_VERIFY_STAT_VALID;
            if (x == d) {
                flags |= VEGA_VERIFY_STAT_ACCEPTED;
            } else {
                /* Siblings: the best and second-best q candidates whose token is neither d nor a
                 * token already ranked higher. */
                int sib = 0;
                for (int k = 0; k < kVerifyRanks && sib < 2; ++k) {
                    const int sl = s_qrank[k];
                    if (sl < 0) break;
                    const uint32_t t = s_qt[sl];
                    bool repeat = (t == d);
                    for (int j = 0; j < k; ++j) repeat = repeat || (s_qt[s_qrank[j]] == t);
                    if (repeat) continue;
                    if (t == x) flags |= (sib == 0) ? VEGA_VERIFY_STAT_SIBLING_RANK2 : VEGA_VERIFY_STAT_SIBLING_RANK3;
                    ++sib;
                }
            }
            vs.overlap_sum = static_cast<float>(s_vstat[0]);
            vs.p_mass_q_top1 = static_cast<float>(s_vstat[1]);
            vs.p_mass_q_top2 = static_cast<float>(s_vstat[2]);
            vs.p_mass_q_top3 = static_cast<float>(s_vstat[3]);
            vs.p_mass_q_support = static_cast<float>(s_vstat[4]);
            /* q mass on q's rank-1 token (every slot holding that token), over the FP64 q sum. */
            const double sq_all = vega_q16_total(s_qp);
            const int top_slot = s_qrank[0];
            double q1_raw = 0.0;
            if (top_slot >= 0) {
                for (int m = 0; m < kVegaQCands; ++m) {
                    if (s_qt[m] == s_qt[top_slot]) q1_raw += static_cast<double>(s_qp[m]);
                }
            }
            vs.q_top1_mass = (sq_all > 0.0) ? static_cast<float>(q1_raw / sq_all) : 0.0f;
#pragma unroll
            for (int a = 0; a < kCfAlts; ++a) vs.cf_overlap[a] = static_cast<float>(s_cf[a]);
            vs.flags = flags;
        }
        desc.out_verify_stats[r] = vs;
    }
    prow[0].handled = 1u;
}

/* Fallback pass for stochastic rows the exact top-K path did not handle (greedy rows and handled
 * rows exit immediately). */
__global__ void __launch_bounds__(256)
gpu_sample_stochastic_only_kernel(VegaSampleDesc desc, const SamplePartEntry* __restrict__ parts) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= desc.num_rows) return;
    if (desc.temperatures[r] <= 0.0f) return;
    if (parts[static_cast<size_t>(r) * kSampleParts].handled != 0u) return;

    __shared__ float s_max[4];
    __shared__ uint32_t s_idx[4];
    __shared__ double s_sum64[4];
    __shared__ uint32_t s_cnt[4];
    __shared__ int s_nan_any;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint32_t vocab = desc.vocab_size;
    const float* row = desc.logits + static_cast<size_t>(r) * desc.logits_stride;
    const uint32_t mask_words = (vocab + 31u) >> 5;
    const uint32_t* mask_row = (desc.grammar_bitmasks != nullptr)
                                   ? (desc.grammar_bitmasks + static_cast<size_t>(r) * mask_words)
                                   : nullptr;

    if (tid == 0) s_nan_any = 0;
    __syncthreads();

    float best_v = -3.402823466e+38f;
    uint32_t best_i = vocab;
    int local_nan = 0;
    for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
        const float v = row[i];
        if (!isfinite(v)) { local_nan = 1; continue; }
        if (!grammar_token_allowed(mask_row, i)) continue;
        if (best_i == vocab || v > best_v || (v == best_v && i < best_i)) {
            best_v = v; best_i = i;
        }
    }
    if (local_nan != 0) atomicOr(&s_nan_any, 1);
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 64);
        const uint32_t oi = __shfl_xor(best_i, off, 64);
        if (oi < vocab && (best_i == vocab || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov; best_i = oi;
        }
    }
    if (lane == 0) { s_max[wave] = best_v; s_idx[wave] = best_i; }
    __syncthreads();
    if (tid == 0) {
        if (s_nan_any != 0) report_device_error(desc.device_error_mailbox, VEGA_ERR_NAN_DETECTED);
        float m = -3.402823466e+38f;
        uint32_t bi = vocab;
        for (int w = 0; w < 4; ++w) {
            const uint32_t wi = s_idx[w];
            if (wi < vocab && (bi == vocab || s_max[w] > m || (s_max[w] == m && wi < bi))) {
                m = s_max[w]; bi = wi;
            }
        }
        if (bi == vocab) {
            report_device_error(desc.device_error_mailbox, s_nan_any ? VEGA_ERR_NAN_DETECTED : VEGA_ERR_INVALID_ARG);
            bi = 0u; m = isfinite(row[0]) ? row[0] : 0.0f;
        }
        s_max[0] = m; s_idx[0] = bi;
    }
    __syncthreads();

    const float max_v = s_max[0];
    const uint32_t argmax_i = s_idx[0];
    const float temp = desc.temperatures[r];

    double ln_z = 0.0;
    if (desc.out_token_logprobs != nullptr) {
        double part = 0.0;
        for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
            if (!grammar_token_allowed(mask_row, i)) continue;
            const float v = row[i];
            if (isfinite(v)) part += exp(static_cast<double>(v) - static_cast<double>(max_v));
        }
        part = wave64_sum_f64(part);
        if (lane == 0) s_sum64[wave] = part;
        __syncthreads();
        if (tid == 0) {
            const double z = s_sum64[0] + s_sum64[1] + s_sum64[2] + s_sum64[3];
            s_sum64[0] = (z > 0.0) ? log(z) : 0.0;
        }
        __syncthreads();
        ln_z = s_sum64[0];
    }

    const uint32_t top_k = desc.top_ks[r];
    const float top_p = desc.top_ps[r];
    const double inv_temp = 1.0 / static_cast<double>(temp);

    float cut_k = -3.402823466e+38f;
    if (top_k > 0u && top_k < vocab) {
        float lo = max_v - 128.0f, hi = max_v;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            uint32_t cnt = 0u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
                if (!grammar_token_allowed(mask_row, i)) continue;
                const float v = row[i];
                if (isfinite(v) && v >= mid) ++cnt;
            }
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) cnt += __shfl_xor(cnt, off, 64);
            if (lane == 0) s_cnt[wave] = cnt;
            __syncthreads();
            const uint32_t tot = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
            if (tot > top_k) lo = mid; else hi = mid;
            __syncthreads();
        }
        cut_k = hi;
    }

    float cut_p = -3.402823466e+38f;
    if (top_p > 0.0f && top_p < 1.0f) {
        double zt_part = 0.0;
        for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
            if (!grammar_token_allowed(mask_row, i)) continue;
            const float v = row[i];
            if (isfinite(v) && v >= cut_k) {
                zt_part += exp((static_cast<double>(v) - static_cast<double>(max_v)) * inv_temp);
            }
        }
        zt_part = wave64_sum_f64(zt_part);
        if (lane == 0) s_sum64[wave] = zt_part;
        __syncthreads();
        const double z_t = s_sum64[0] + s_sum64[1] + s_sum64[2] + s_sum64[3];
        __syncthreads();
        if (z_t > 0.0) {
            const double target = static_cast<double>(top_p) * z_t;
            float lo = fmaxf(cut_k, max_v - 128.0f * temp), hi = max_v;
            for (int it = 0; it < 24; ++it) {
                const float mid = 0.5f * (lo + hi);
                double mass = 0.0;
                for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
                    if (!grammar_token_allowed(mask_row, i)) continue;
                    const float v = row[i];
                    if (isfinite(v) && v >= mid) {
                        mass += exp((static_cast<double>(v) - static_cast<double>(max_v)) * inv_temp);
                    }
                }
                mass = wave64_sum_f64(mass);
                if (lane == 0) s_sum64[wave] = mass;
                __syncthreads();
                const double tot_mass = s_sum64[0] + s_sum64[1] + s_sum64[2] + s_sum64[3];
                if (tot_mass >= target) lo = mid; else hi = mid;
                __syncthreads();
            }
            cut_p = lo;
        }
    }

    const float threshold = fminf(fmaxf(cut_k, cut_p), max_v);
    const uint64_t seed = desc.philox_seeds[r];
    const uint32_t pos = desc.logical_positions[r];

    float win_score = -3.402823466e+38f;
    uint32_t win_tok = vocab;
    for (uint32_t i = static_cast<uint32_t>(tid); i < vocab; i += 256u) {
        if (!grammar_token_allowed(mask_row, i)) continue;
        const float v = row[i];
        if (!isfinite(v)) continue;
        if (v < threshold && i != argmax_i) continue;
        const float u = philox_uniform_f32(seed, pos, i);
        const float gumbel = -logf(-logf(u));
        const float score = static_cast<float>((static_cast<double>(v) - static_cast<double>(max_v)) * inv_temp) + gumbel;
        if (win_tok == vocab || score > win_score || (score == win_score && i < win_tok)) {
            win_score = score; win_tok = i;
        }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float os = __shfl_xor(win_score, off, 64);
        const uint32_t oi = __shfl_xor(win_tok, off, 64);
        if (oi < vocab && (win_tok == vocab || os > win_score || (os == win_score && oi < win_tok))) {
            win_score = os; win_tok = oi;
        }
    }
    if (lane == 0) { s_max[wave] = win_score; s_idx[wave] = win_tok; }
    __syncthreads();
    if (tid == 0) {
        float best_s = -3.402823466e+38f;
        uint32_t chosen = argmax_i;
        bool has_any = false;
        for (int w = 0; w < 4; ++w) {
            const uint32_t wi = s_idx[w];
            if (wi < vocab && (!has_any || s_max[w] > best_s || (s_max[w] == best_s && wi < chosen))) {
                best_s = s_max[w]; chosen = wi; has_any = true;
            }
        }
        desc.out_tokens[r] = chosen;
        if (desc.out_token_logprobs != nullptr) {
            const float cv = row[chosen];
            desc.out_token_logprobs[r] = isfinite(cv)
                ? static_cast<float>((static_cast<double>(cv) - static_cast<double>(max_v)) - ln_z)
                : -3.402823466e+38f;
        }
    }
}

} /* anonymous namespace */

/* Rows the exact top-K path does not Leviathan-verify must not expose stale stats: clear them all
 * ahead of the sampler kernels on the same stream. */
static VegaStatus clear_verify_stats(const VegaSampleDesc* desc, hipStream_t stream) noexcept {
    if (desc->out_verify_stats == nullptr) return VEGA_OK;
    return status_from_hip(hipMemsetAsync(desc->out_verify_stats, 0,
                                          static_cast<size_t>(desc->num_rows) * sizeof(VegaSpecVerifyStats),
                                          stream));
}

VegaStatus launch_gpu_sample_batch(const VegaSampleDesc* desc, hipStream_t stream) noexcept {
    if (desc == nullptr) return VEGA_ERR_INVALID_ARG;
    if (desc->abi_version != VEGART_FFI_ABI_VERSION ||
        desc->struct_size != sizeof(VegaSampleDesc)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (desc->num_rows == 0u) return VEGA_OK;
    if (desc->vocab_size == 0u ||
        desc->logits_stride < desc->vocab_size ||
        desc->reserved != 0u ||
        desc->logits == nullptr ||
        desc->temperatures == nullptr ||
        desc->top_ps == nullptr ||
        desc->top_ks == nullptr ||
        desc->philox_seeds == nullptr ||
        desc->logical_positions == nullptr ||
        desc->out_tokens == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    const VegaStatus st_clear = clear_verify_stats(desc, stream);
    if (st_clear != VEGA_OK) return st_clear;

    hipLaunchKernelGGL(gpu_sample_batch_wave64_kernel,
                       dim3(desc->num_rows),
                       dim3(256),
                       0,
                       stream,
                       *desc);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_gpu_sample_batch_fast(const VegaSampleDesc* desc, void* scratch,
                                        size_t scratch_bytes, hipStream_t stream) noexcept {
    if (desc == nullptr) return VEGA_ERR_INVALID_ARG;
    if (desc->abi_version != VEGART_FFI_ABI_VERSION ||
        desc->struct_size != sizeof(VegaSampleDesc)) {
        return VEGA_ERR_ABI_MISMATCH;
    }
    if (desc->num_rows == 0u) return VEGA_OK;
    if (desc->draft_tokens != nullptr && (desc->draft_q_toks == nullptr || desc->draft_q_probs == nullptr)) {
        return VEGA_ERR_INVALID_ARG;
    }
    const size_t needed = static_cast<size_t>(desc->num_rows) * kSampleParts * sizeof(SamplePartEntry);
    if (scratch == nullptr || scratch_bytes < needed || desc->vocab_size < 1024u) {
        return launch_gpu_sample_batch(desc, stream);
    }
    if (desc->logits_stride < desc->vocab_size ||
        desc->reserved != 0u ||
        desc->logits == nullptr ||
        desc->temperatures == nullptr ||
        desc->top_ps == nullptr ||
        desc->top_ks == nullptr ||
        desc->philox_seeds == nullptr ||
        desc->logical_positions == nullptr ||
        desc->out_tokens == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }

    /* Exact top-K scratch: `[rows * 64 * 128]` FP32 values + u32 token IDs after the 256 B-aligned parts. */
    const size_t topk_off = (needed + 255u) & ~static_cast<size_t>(255u);
    const size_t topk_elems = static_cast<size_t>(desc->num_rows) * kTopKMax * kTopKParts;
    const uint32_t topk_cs = (desc->vocab_size + static_cast<uint32_t>(kTopKParts) - 1u) / static_cast<uint32_t>(kTopKParts);
    const bool fast_stoch = topk_cs <= static_cast<uint32_t>(kTopKRegs * 256) &&
                            scratch_bytes >= topk_off + topk_elems * (sizeof(float) + sizeof(uint32_t));

    auto* parts = reinterpret_cast<SamplePartEntry*>(scratch);
    VegaStatus st = clear_verify_stats(desc, stream);
    if (st != VEGA_OK) return st;
    if (fast_stoch) {
        auto* top_v = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + topk_off);
        auto* top_i = reinterpret_cast<uint32_t*>(top_v + topk_elems);
        hipLaunchKernelGGL(gpu_sample_fast_max_topk_kernel,
                           dim3(desc->num_rows, static_cast<unsigned>(kTopKParts)),
                           dim3(256), 0, stream, *desc, parts, top_v, top_i);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(gpu_sample_fast_max_merge_128_kernel,
                           dim3(desc->num_rows), dim3(128), 0, stream, *desc, parts, top_v, top_i);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(gpu_sample_fast_sum_kernel,
                           dim3(desc->num_rows, static_cast<unsigned>(kSampleParts)),
                           dim3(256), 0, stream, *desc, parts);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        if (desc->out_token_logprobs != nullptr) {
            hipLaunchKernelGGL(gpu_sample_fast_sum_merge_kernel,
                               dim3(desc->num_rows), dim3(64), 0, stream, *desc, parts);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        }

        hipLaunchKernelGGL(gpu_sample_topk_merge_kernel<false>,
                           dim3(desc->num_rows), dim3(128), 0, stream, *desc, parts, top_v, top_i, nullptr);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;
    } else {
        hipLaunchKernelGGL(gpu_sample_fast_max_kernel,
                           dim3(desc->num_rows, static_cast<unsigned>(kSampleParts)),
                           dim3(256), 0, stream, *desc, parts);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        hipLaunchKernelGGL(gpu_sample_fast_max_merge_kernel,
                           dim3(desc->num_rows), dim3(64), 0, stream, *desc, parts);
        st = status_from_hip(hipGetLastError());
        if (st != VEGA_OK) return st;

        if (desc->out_token_logprobs != nullptr) {
            hipLaunchKernelGGL(gpu_sample_fast_sum_kernel,
                               dim3(desc->num_rows, static_cast<unsigned>(kSampleParts)),
                               dim3(256), 0, stream, *desc, parts);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;

            hipLaunchKernelGGL(gpu_sample_fast_sum_merge_kernel,
                               dim3(desc->num_rows), dim3(64), 0, stream, *desc, parts);
            st = status_from_hip(hipGetLastError());
            if (st != VEGA_OK) return st;
        }
    }

    hipLaunchKernelGGL(gpu_sample_stochastic_only_kernel,
                       dim3(desc->num_rows), dim3(256), 0, stream, *desc, parts);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */

extern "C" VegaStatus vegart_gpu_sample_batch(
    const VegaSampleDesc* desc,
    VegaStreamHandle stream
) {
    return vegart::kernels::launch_gpu_sample_batch(desc, reinterpret_cast<hipStream_t>(stream));
}

extern "C" VegaStatus vegart_gpu_sample_batch_fast(
    const VegaSampleDesc* desc,
    void* scratch,
    size_t scratch_bytes,
    VegaStreamHandle stream
) {
    return vegart::kernels::launch_gpu_sample_batch_fast(
        desc, scratch, scratch_bytes, reinterpret_cast<hipStream_t>(stream));
}

// params consists of four device planes: min_p as float bits, uncapped
// flag, and low/high words of the previewed double-precision uniform.
namespace {
__global__ void nano_labels(const float* logits, const uint32_t* ids, uint32_t count,
                            uint32_t* output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    bool bad = false;
    for (unsigned j = i; j < 262144; j += gridDim.x * blockDim.x)
        bad |= !isfinite(logits[j]);
    if (i < count) {
        const unsigned id = ids[i];
        if (id < 262144)
            output[1 + i] = __float_as_uint(logits[id]);
        else
            bad = true;
    }
    if (bad) atomicOr(output, 1u);
}
}

extern "C" VegaStatus vegart_nemo_labels(
    const float* logits, const uint32_t* ids, uint32_t count,
    uint32_t* output, VegaStreamHandle stream
) {
    if (!logits || !ids || !output || !count || count > 128) return VEGA_ERR_INVALID_ARG;
    nano_labels<<<256, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(logits, ids, count, output);
    return vegart::status_from_hip(hipGetLastError());
}

extern "C" VegaStatus vegart_nemo_sample(
    const VegaSampleDesc* desc, const uint32_t* params,
    void* scratch, size_t scratch_bytes, VegaStreamHandle stream
) {
    using namespace vegart::kernels;
    if (!desc || !params || !scratch || desc->abi_version != VEGART_FFI_ABI_VERSION ||
        desc->struct_size != sizeof(VegaSampleDesc) || !desc->num_rows || desc->num_rows > 128 ||
        desc->vocab_size != 262144 || desc->logits_stride != desc->vocab_size ||
        !desc->logits || !desc->temperatures || !desc->top_ks || !desc->top_ps ||
        !desc->out_tokens || !desc->device_error_mailbox || desc->draft_tokens ||
        desc->out_token_logprobs || desc->out_verify_stats)
        return VEGA_ERR_INVALID_ARG;
    auto s = reinterpret_cast<hipStream_t>(stream);
    const auto rows = desc->num_rows;
    const size_t off = rows * kSampleParts * sizeof(SamplePartEntry);
    const size_t elems = rows * kTopKMax * kTopKParts;
    if (scratch_bytes < off + elems * 8) return VEGA_ERR_INVALID_ARG;
    auto* parts = static_cast<SamplePartEntry*>(scratch);
    auto* v = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + off);
    auto* ids = reinterpret_cast<uint32_t*>(v + elems);
    gpu_sample_fast_max_topk_kernel<<<dim3(rows, kTopKParts), 256, 0, s>>>(*desc, parts, v, ids);
    if (hipGetLastError() != hipSuccess) return VEGA_ERR_HIP_RUNTIME;
    gpu_sample_fast_max_merge_128_kernel<<<rows, 128, 0, s>>>(*desc, parts, v, ids);
    if (hipGetLastError() != hipSuccess) return VEGA_ERR_HIP_RUNTIME;
    gpu_sample_topk_merge_kernel<true><<<rows, 128, 0, s>>>(*desc, parts, v, ids, params);
    return vegart::status_from_hip(hipGetLastError());
}
