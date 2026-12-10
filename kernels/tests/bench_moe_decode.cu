/*
 * VegaRT gfx906 routed-MoE decode (mode 12) microbenchmark and fast-path parity check.
 *
 * Builds 512 routed experts at the shipped shapes (n_embd 2560, n_ff 640, top-10) for every gate/up x down
 * pairing the packs use (gate/up IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS, down IQ4_NL / Q2_0), routes T decode
 * tokens three ways and runs `launch_moe_decode_mode12_impl` with every `fast_mask`:
 *   indep  - independent Zipf-skewed top-10 per token (mostly nv = 1 groups, the T = 1 decode case)
 *   shared - every token picks the same top-10 (nv = T per group: verify / multi-token reuse)
 *   pool   - top-10 out of a 14-expert pool (mixed nv = 1..T per group, odd nv, nv > 4 batches)
 * Every mask must match mask 0 (legacy kernels) bit for bit, in hq_scratch (gate/up + SiLU + Q8_1)
 * and in out (down), at T = 1..32 (M13 runs decode batches of up to 32 rows through these kernels).
 *
 * M13 batch invariance: at T = 17, 20, 24, 28 and 32 every token's 10 routed outputs from the T-token launch must
 * equal, bit for bit, the outputs of the same token launched alone (T = 1, production mask), for all three
 * routings: a slot's logits must not depend on how many rows share its decode batch.
 *
 * M13 decode vs prefill (timing mode): the production decode launch vs what decode batches above 16 rows ran
 * before M13 (`launch_quantize_q8_1_f32scale` + `launch_moe_prefill_i8w2`), 48-layer weighted, T = 8..32.
 *
 *   bench_moe_decode               parity + timing table (legacy vs fast gate/up, down, both) and the
 *                                  production `moe_decode_fast_mask(T)` policy in the weighted summary
 *   bench_moe_decode --parity-only parity only (ctest)
 *
 * Timing numbers are only meaningful on an otherwise idle GPU (stop the live service first).
 */
#include "vegart_kernels_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using vegart::block_q8_1;

#define CHECK_HIP(expr)                                                                         \
    do {                                                                                        \
        hipError_t _e = (expr);                                                                 \
        if (_e != hipSuccess) {                                                                 \
            std::fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_VEGA(expr)                                                                        \
    do {                                                                                        \
        VegaStatus _s = (expr);                                                                 \
        if (_s != VEGA_OK) {                                                                    \
            std::fprintf(stderr, "VegaStatus error %d at %s:%d\n", _s, __FILE__, __LINE__);     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

constexpr int kEmbd = 2560;
constexpr int kFf = 640;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kTemplates = 8;
constexpr int kPool = 14;

/* fast_mask values: 0 = legacy (reference), 1 = fast gate/up, 2 = fast down, 3 = both (production default). */
constexpr int kMasks = 4;
constexpr uint32_t kMaskIds[kMasks] = {0u, vegart::kernels::kMoeDecodeFastGateUp,
                                       vegart::kernels::kMoeDecodeFastDown, vegart::kernels::kMoeDecodeFastAll};
constexpr const char* kMaskNames[kMasks] = {"legacy", "fast-gu", "fast-dn", "fast"};

struct QuantInfo {
    uint32_t type;
    const char* name;
    int block_elems;
    int block_bytes;
};

constexpr QuantInfo kIQ2_S{VEGA_QUANT_IQ2_S, "IQ2_S", 256, 82};
constexpr QuantInfo kIQ3_XXS{VEGA_QUANT_IQ3_XXS, "IQ3_XXS", 256, 98};
constexpr QuantInfo kIQ3_S{VEGA_QUANT_IQ3_S, "IQ3_S", 256, 110};
constexpr QuantInfo kIQ4_XS{VEGA_QUANT_IQ4_XS, "IQ4_XS", 256, 136};
constexpr QuantInfo kIQ4_NL{VEGA_QUANT_IQ4_NL, "IQ4_NL", 32, 18};
constexpr QuantInfo kQ2_0{VEGA_QUANT_Q2_0, "Q2_0", 64, 18};

size_t row_bytes(const QuantInfo& q, int k) {
    return static_cast<size_t>(k / q.block_elems) * static_cast<size_t>(q.block_bytes);
}

size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

/* Random codes with a sane FP16 block scale at offset 0 of every block (all six formats keep d there). */
void fill_rows(uint8_t* dst, int rows, size_t rb, const QuantInfo& q, std::mt19937_64& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.004f, 0.03f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + static_cast<size_t>(r) * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = static_cast<uint8_t>(byte(rng));
        const size_t nblk = rb / static_cast<size_t>(q.block_bytes);
        for (size_t b = 0; b < nblk; ++b) {
            const __half h = __float2half(scale(rng));
            std::memcpy(row + b * static_cast<size_t>(q.block_bytes), &h, sizeof(h));
        }
    }
}

struct Pairing {
    QuantInfo gu;
    QuantInfo down;
    int layers; /* shipped layers using roughly this pairing (for the weighted estimate) */
};

struct Experts {
    uint8_t* d_blobs = nullptr;
    uint64_t* d_ptrs = nullptr;
    size_t gu_rb = 0, dn_rb = 0, up_off = 0, dn_off = 0, stride = 0;
    size_t gu_bytes_per_expert = 0, dn_bytes_per_expert = 0;
};

Experts make_experts(const Pairing& p, uint64_t seed) {
    Experts ex;
    ex.gu_rb = row_bytes(p.gu, kEmbd);
    ex.dn_rb = row_bytes(p.down, kFf);
    ex.up_off = align256(static_cast<size_t>(kFf) * ex.gu_rb);
    ex.dn_off = align256(ex.up_off + static_cast<size_t>(kFf) * ex.gu_rb);
    ex.stride = align256(ex.dn_off + static_cast<size_t>(kEmbd) * ex.dn_rb);
    ex.gu_bytes_per_expert = 2u * kFf * ex.gu_rb;
    ex.dn_bytes_per_expert = static_cast<size_t>(kEmbd) * ex.dn_rb;
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> tmpl(static_cast<size_t>(kTemplates) * ex.stride, 0u);
    for (int t = 0; t < kTemplates; ++t) {
        uint8_t* b = tmpl.data() + static_cast<size_t>(t) * ex.stride;
        fill_rows(b, kFf, ex.gu_rb, p.gu, rng);
        fill_rows(b + ex.up_off, kFf, ex.gu_rb, p.gu, rng);
        fill_rows(b + ex.dn_off, kEmbd, ex.dn_rb, p.down, rng);
    }
    CHECK_HIP(hipMalloc(&ex.d_blobs, static_cast<size_t>(kExperts) * ex.stride));
    for (int e = 0; e < kExperts; ++e) {
        CHECK_HIP(hipMemcpy(ex.d_blobs + static_cast<size_t>(e) * ex.stride,
                            tmpl.data() + static_cast<size_t>(e % kTemplates) * ex.stride, ex.stride,
                            hipMemcpyHostToDevice));
    }
    std::vector<uint64_t> h_ptrs(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        h_ptrs[e] = reinterpret_cast<uint64_t>(ex.d_blobs + static_cast<size_t>(e) * ex.stride);
    }
    CHECK_HIP(hipMalloc(&ex.d_ptrs, kExperts * sizeof(uint64_t)));
    CHECK_HIP(hipMemcpy(ex.d_ptrs, h_ptrs.data(), kExperts * sizeof(uint64_t), hipMemcpyHostToDevice));
    return ex;
}

void free_experts(Experts& ex) {
    CHECK_HIP(hipFree(ex.d_ptrs));
    CHECK_HIP(hipFree(ex.d_blobs));
    ex = Experts{};
}

enum class Routing { kIndep, kShared, kPool };
constexpr const char* kRoutingNames[] = {"indep", "shared", "pool"};

/* Top-10 distinct experts per token. */
std::vector<int32_t> route(int n_tok, Routing mode, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int> perm(kExperts);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> ids(static_cast<size_t>(n_tok) * kTopK);
    if (mode == Routing::kShared) {
        for (int t = 0; t < n_tok; ++t) {
            for (int k = 0; k < kTopK; ++k) ids[static_cast<size_t>(t) * kTopK + k] = perm[k];
        }
        return ids;
    }
    if (mode == Routing::kPool) {
        std::vector<int> pool(perm.begin(), perm.begin() + kPool);
        for (int t = 0; t < n_tok; ++t) {
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int k = 0; k < kTopK; ++k) ids[static_cast<size_t>(t) * kTopK + k] = pool[k];
        }
        return ids;
    }
    std::vector<double> logw(kExperts);
    for (int r = 0; r < kExperts; ++r) logw[perm[r]] = -0.6 * std::log(static_cast<double>(r + 1));
    std::uniform_real_distribution<double> u(1e-12, 1.0);
    std::vector<std::pair<double, int>> sc(kExperts);
    for (int t = 0; t < n_tok; ++t) {
        for (int e = 0; e < kExperts; ++e) sc[e] = {logw[e] - std::log(-std::log(u(rng))), e};
        std::partial_sort(sc.begin(), sc.begin() + kTopK, sc.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < kTopK; ++k) ids[static_cast<size_t>(t) * kTopK + k] = sc[k].second;
    }
    return ids;
}

struct CaseResult {
    double ms[kMasks] = {};
    int groups = 0;
    bool parity_ok = true;
};

CaseResult run_case(const Pairing& p, const Experts& ex, int n_tok, Routing mode, bool timing,
                    hipStream_t stream) {
    const int entries = n_tok * kTopK;
    const int max_groups = std::min(kExperts, entries); /* as in stage_forward's decode call */
    const std::vector<int32_t> h_ids = route(n_tok, mode, 1000u + 17u * static_cast<uint64_t>(n_tok) +
                                                          static_cast<uint64_t>(mode));
    std::vector<float> h_x(static_cast<size_t>(n_tok) * kEmbd);
    {
        std::mt19937_64 rng(77u + static_cast<uint64_t>(n_tok));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (auto& v : h_x) v = nd(rng);
    }
    int32_t *d_ids = nullptr, *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr;
    uint64_t* d_gp = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    block_q8_1 *d_xq = nullptr, *d_hq = nullptr;
    const size_t hq_n = static_cast<size_t>(entries) * (kFf / 32);
    const size_t out_n = static_cast<size_t>(entries) * kEmbd;
    CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * 4));
    CHECK_HIP(hipMalloc(&d_gp, kExperts * 8));
    CHECK_HIP(hipMalloc(&d_gs, (kExperts + 1) * 4));
    CHECK_HIP(hipMalloc(&d_ng, 4));
    CHECK_HIP(hipMalloc(&d_et, entries * 4));
    CHECK_HIP(hipMalloc(&d_ed, entries * 4));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * 4));
    CHECK_HIP(hipMalloc(&d_xq, static_cast<size_t>(n_tok) * (kEmbd / 32) * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_hq, hq_n * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_out, out_n * 4));
    CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_group_routed_experts(d_ids, n_tok, kTopK, kExperts, ex.d_ptrs, d_gp, d_gs,
                                                            d_ng, d_et, d_ed, stream));
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xq, static_cast<int64_t>(n_tok) * kEmbd, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    CaseResult res;
    CHECK_HIP(hipMemcpy(&res.groups, d_ng, 4, hipMemcpyDeviceToHost));

    auto launch = [&](int m) {
        CHECK_VEGA(vegart::kernels::launch_moe_decode_mode12_impl(
            kMaskIds[m], p.gu.type, p.down.type, d_gp, d_gs, d_ng, d_et, d_ed, d_xq, d_hq, d_out, kEmbd, kFf,
            ex.gu_rb, ex.dn_rb, ex.up_off, ex.dn_off, max_groups, stream));
    };

    std::vector<uint8_t> ref_hq(hq_n * sizeof(block_q8_1)), ref_out(out_n * 4);
    std::vector<uint8_t> got_hq(ref_hq.size()), got_out(ref_out.size());
    for (int m = 0; m < kMasks; ++m) {
        CHECK_HIP(hipMemsetAsync(d_hq, 0xA5, ref_hq.size(), stream));
        CHECK_HIP(hipMemsetAsync(d_out, 0xA5, ref_out.size(), stream));
        launch(m);
        CHECK_HIP(hipStreamSynchronize(stream));
        auto& hq = (m == 0) ? ref_hq : got_hq;
        auto& out = (m == 0) ? ref_out : got_out;
        CHECK_HIP(hipMemcpy(hq.data(), d_hq, hq.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(out.data(), d_out, out.size(), hipMemcpyDeviceToHost));
        if (m == 0) {
            /* The legacy reference must cover every entry: no 0xA5 fill left, no non-finite output. */
            size_t bad = 0;
            for (size_t i = 0; i < out_n; ++i) {
                uint32_t bits;
                float v;
                std::memcpy(&bits, &out[i * 4], 4);
                std::memcpy(&v, &bits, 4);
                bad += (bits == 0xA5A5A5A5u || !std::isfinite(v)) ? 1u : 0u;
            }
            if (bad != 0) {
                std::fprintf(stderr, "FAIL: %s+%s T=%d %s legacy output has %zu unwritten/non-finite values\n",
                             p.gu.name, p.down.name, n_tok, kRoutingNames[static_cast<int>(mode)], bad);
                res.parity_ok = false;
            }
        } else if (std::memcmp(hq.data(), ref_hq.data(), hq.size()) != 0 ||
                   std::memcmp(out.data(), ref_out.data(), out.size()) != 0) {
            size_t diff_hq = 0, diff_out = 0;
            for (size_t i = 0; i < hq.size(); ++i) diff_hq += (hq[i] != ref_hq[i]);
            for (size_t i = 0; i < out.size(); i += 4) diff_out += (std::memcmp(&out[i], &ref_out[i], 4) != 0);
            std::fprintf(stderr, "FAIL: %s+%s T=%d %s mask=%s differs from legacy: hq bytes %zu, out floats %zu\n",
                         p.gu.name, p.down.name, n_tok, kRoutingNames[static_cast<int>(mode)], kMaskNames[m],
                         diff_hq, diff_out);
            res.parity_ok = false;
        }
    }

    if (timing) {
        hipEvent_t a, b;
        CHECK_HIP(hipEventCreate(&a));
        CHECK_HIP(hipEventCreate(&b));
        constexpr int kWarm = 5;
        constexpr int kIters = 50;
        for (int m = 0; m < kMasks; ++m) {
            for (int i = 0; i < kWarm; ++i) launch(m);
            CHECK_HIP(hipEventRecord(a, stream));
            for (int i = 0; i < kIters; ++i) launch(m);
            CHECK_HIP(hipEventRecord(b, stream));
            CHECK_HIP(hipEventSynchronize(b));
            float ms = 0.0f;
            CHECK_HIP(hipEventElapsedTime(&ms, a, b));
            res.ms[m] = static_cast<double>(ms) / kIters;
        }
        CHECK_HIP(hipEventDestroy(a));
        CHECK_HIP(hipEventDestroy(b));
    }

    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_hq));
    CHECK_HIP(hipFree(d_xq));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_ed));
    CHECK_HIP(hipFree(d_et));
    CHECK_HIP(hipFree(d_ng));
    CHECK_HIP(hipFree(d_gs));
    CHECK_HIP(hipFree(d_gp));
    CHECK_HIP(hipFree(d_ids));
    return res;
}


/* Shared routing + activations for one T (deterministic in T and mode, as in run_case). */
struct CaseInputs {
    std::vector<int32_t> ids;
    std::vector<float> x;
};

CaseInputs case_inputs(int n_tok, Routing mode) {
    CaseInputs in;
    in.ids = route(n_tok, mode, 1000u + 17u * static_cast<uint64_t>(n_tok) + static_cast<uint64_t>(mode));
    in.x.resize(static_cast<size_t>(n_tok) * kEmbd);
    std::mt19937_64 rng(77u + static_cast<uint64_t>(n_tok));
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& v : in.x) v = nd(rng);
    return in;
}

/* Production decode launch (`moe_decode_fast_mask(n_tok)`) for `n_tok` tokens; returns out[n_tok * 10][kEmbd]
 * in (token, k) order (ent_dst = token * top_k + k). */
std::vector<float> decode_out(const Pairing& p, const Experts& ex, const int32_t* ids, const float* x, int n_tok,
                              hipStream_t stream) {
    const int entries = n_tok * kTopK;
    const int max_groups = std::min(kExperts, entries);
    int32_t *d_ids = nullptr, *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr;
    uint64_t* d_gp = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    block_q8_1 *d_xq = nullptr, *d_hq = nullptr;
    CHECK_HIP(hipMalloc(&d_ids, static_cast<size_t>(entries) * 4));
    CHECK_HIP(hipMalloc(&d_gp, kExperts * 8));
    CHECK_HIP(hipMalloc(&d_gs, (kExperts + 1) * 4));
    CHECK_HIP(hipMalloc(&d_ng, 4));
    CHECK_HIP(hipMalloc(&d_et, static_cast<size_t>(entries) * 4));
    CHECK_HIP(hipMalloc(&d_ed, static_cast<size_t>(entries) * 4));
    CHECK_HIP(hipMalloc(&d_x, static_cast<size_t>(n_tok) * kEmbd * 4));
    CHECK_HIP(hipMalloc(&d_xq, static_cast<size_t>(n_tok) * (kEmbd / 32) * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_hq, static_cast<size_t>(entries) * (kFf / 32) * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_out, static_cast<size_t>(entries) * kEmbd * 4));
    CHECK_HIP(hipMemcpy(d_ids, ids, static_cast<size_t>(entries) * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, x, static_cast<size_t>(n_tok) * kEmbd * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemsetAsync(d_out, 0xA5, static_cast<size_t>(entries) * kEmbd * 4, stream));
    CHECK_VEGA(vegart::kernels::launch_group_routed_experts(d_ids, n_tok, kTopK, kExperts, ex.d_ptrs, d_gp, d_gs,
                                                            d_ng, d_et, d_ed, stream));
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xq, static_cast<int64_t>(n_tok) * kEmbd, stream));
    CHECK_VEGA(vegart::kernels::launch_moe_decode_mode12(p.gu.type, p.down.type, d_gp, d_gs, d_ng, d_et, d_ed, d_xq,
                                                         d_hq, d_out, kEmbd, kFf, ex.gu_rb, ex.dn_rb, ex.up_off,
                                                         ex.dn_off, n_tok, max_groups, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> out(static_cast<size_t>(entries) * kEmbd);
    CHECK_HIP(hipMemcpy(out.data(), d_out, out.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_hq));
    CHECK_HIP(hipFree(d_xq));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_ed));
    CHECK_HIP(hipFree(d_et));
    CHECK_HIP(hipFree(d_ng));
    CHECK_HIP(hipFree(d_gs));
    CHECK_HIP(hipFree(d_gp));
    CHECK_HIP(hipFree(d_ids));
    return out;
}

/* Every token of a T-token decode launch vs the same token launched alone: 0 bit diffs required. */
bool batch_invariance_case(const Pairing& p, const Experts& ex, int n_tok, Routing mode, hipStream_t stream) {
    const CaseInputs in = case_inputs(n_tok, mode);
    const std::vector<float> full = decode_out(p, ex, in.ids.data(), in.x.data(), n_tok, stream);
    size_t diffs = 0;
    for (int t = 0; t < n_tok; ++t) {
        const std::vector<float> one = decode_out(p, ex, in.ids.data() + static_cast<size_t>(t) * kTopK,
                                                  in.x.data() + static_cast<size_t>(t) * kEmbd, 1, stream);
        const float* row = full.data() + static_cast<size_t>(t) * kTopK * kEmbd;
        if (std::memcmp(row, one.data(), one.size() * sizeof(float)) != 0) {
            for (size_t i = 0; i < one.size(); ++i) diffs += (std::memcmp(&row[i], &one[i], 4) != 0);
        }
    }
    if (diffs != 0) {
        std::fprintf(stderr, "FAIL: %s+%s T=%d %s: %zu output floats differ from the same tokens decoded alone\n",
                     p.gu.name, p.down.name, n_tok, kRoutingNames[static_cast<int>(mode)], diffs);
        return false;
    }
    return true;
}

/* Production decode launch vs the pre-M13 prefill path for a T-token decode batch (indep routing), in ms. */
void decode_vs_prefill_ms(const Pairing& p, const Experts& ex, int n_tok, hipStream_t stream, double* ms_dec,
                          double* ms_pf) {
    const CaseInputs in = case_inputs(n_tok, Routing::kIndep);
    const int entries = n_tok * kTopK;
    const int max_groups = std::min(kExperts, entries);
    int32_t *d_ids = nullptr, *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr, *d_to = nullptr;
    uint64_t* d_gp = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    block_q8_1 *d_xq = nullptr, *d_xqf = nullptr, *d_hq = nullptr;
    CHECK_HIP(hipMalloc(&d_ids, static_cast<size_t>(entries) * 4));
    CHECK_HIP(hipMalloc(&d_gp, kExperts * 8));
    CHECK_HIP(hipMalloc(&d_gs, (kExperts + 1) * 4));
    CHECK_HIP(hipMalloc(&d_ng, 4));
    CHECK_HIP(hipMalloc(&d_et, static_cast<size_t>(entries) * 4));
    CHECK_HIP(hipMalloc(&d_ed, static_cast<size_t>(entries) * 4));
    CHECK_HIP(hipMalloc(&d_to, (kExperts + 1) * 4));
    CHECK_HIP(hipMalloc(&d_x, static_cast<size_t>(n_tok) * kEmbd * 4));
    CHECK_HIP(hipMalloc(&d_xq, static_cast<size_t>(n_tok) * (kEmbd / 32) * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_xqf, static_cast<size_t>(n_tok) * (kEmbd / 32) * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_hq, static_cast<size_t>(entries) * (kFf / 32) * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_out, static_cast<size_t>(entries) * kEmbd * 4));
    CHECK_HIP(hipMemcpy(d_ids, in.ids.data(), static_cast<size_t>(entries) * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, in.x.data(), in.x.size() * 4, hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_group_routed_experts(d_ids, n_tok, kTopK, kExperts, ex.d_ptrs, d_gp, d_gs,
                                                            d_ng, d_et, d_ed, stream));
    /* Decode: x_q8 comes fused out of the HC step in production, so only the MoE launch is timed. */
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xq, static_cast<int64_t>(n_tok) * kEmbd, stream));
    auto dec = [&] {
        CHECK_VEGA(vegart::kernels::launch_moe_decode_mode12(p.gu.type, p.down.type, d_gp, d_gs, d_ng, d_et, d_ed,
                                                             d_xq, d_hq, d_out, kEmbd, kFf, ex.gu_rb, ex.dn_rb,
                                                             ex.up_off, ex.dn_off, n_tok, max_groups, stream));
    };
    /* Pre-M13 decode above 16 rows: f32-scale Q8_1 quantize + routed-MoE prefill (default schedule). */
    auto pf = [&] {
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_f32scale(d_x, d_xqf, static_cast<int64_t>(n_tok) * kEmbd,
                                                                  stream));
        CHECK_VEGA(vegart::kernels::launch_moe_prefill_i8w2(p.gu.type, p.down.type, d_gp, d_gs, d_ng, d_et, d_ed,
                                                            d_xqf, d_hq, d_out, d_to, entries, max_groups, kEmbd,
                                                            kFf, ex.gu_rb, ex.dn_rb, ex.up_off, ex.dn_off, stream));
    };
    hipEvent_t a, b;
    CHECK_HIP(hipEventCreate(&a));
    CHECK_HIP(hipEventCreate(&b));
    constexpr int kWarm = 5;
    constexpr int kIters = 40;
    for (int which = 0; which < 2; ++which) {
        auto run = [&] { if (which == 0) dec(); else pf(); };
        for (int i = 0; i < kWarm; ++i) run();
        CHECK_HIP(hipEventRecord(a, stream));
        for (int i = 0; i < kIters; ++i) run();
        CHECK_HIP(hipEventRecord(b, stream));
        CHECK_HIP(hipEventSynchronize(b));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, a, b));
        (which == 0 ? *ms_dec : *ms_pf) = static_cast<double>(ms) / kIters;
    }
    CHECK_HIP(hipEventDestroy(a));
    CHECK_HIP(hipEventDestroy(b));
    for (void* ptr : {static_cast<void*>(d_out), static_cast<void*>(d_hq), static_cast<void*>(d_xqf),
                      static_cast<void*>(d_xq), static_cast<void*>(d_x), static_cast<void*>(d_to),
                      static_cast<void*>(d_ed), static_cast<void*>(d_et), static_cast<void*>(d_ng),
                      static_cast<void*>(d_gs), static_cast<void*>(d_gp), static_cast<void*>(d_ids)}) {
        CHECK_HIP(hipFree(ptr));
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity-only") == 0) parity_only = true;
    }
    hipStream_t stream;
    CHECK_HIP(hipStreamCreate(&stream));

    /* Layer counts of the shipped pack: gate/up IQ2_S 20, IQ3_XXS 17, IQ3_S 10, IQ4_XS 1;
     * down IQ4_NL 39, Q2_0 9 (Q2_0 down assigned to the IQ2_S layers for the weighted sum).
     * The extra Q2_0 pairings only widen parity coverage (weight 0). */
    const Pairing pairings[] = {
        {kIQ2_S, kIQ4_NL, 11},
        {kIQ2_S, kQ2_0, 9},
        {kIQ3_XXS, kIQ4_NL, 17},
        {kIQ3_S, kIQ4_NL, 10},
        {kIQ4_XS, kIQ4_NL, 1},
        {kIQ3_XXS, kQ2_0, 0},
        {kIQ3_S, kQ2_0, 0},
    };
    const std::vector<int> toks{1, 2, 3, 4, 5, 8, 12, 16, 17, 20, 24, 28, 32};
    const std::vector<int> inv_toks{17, 20, 24, 28, 32};
    const std::vector<int> cliff_toks{8, 12, 16, 17, 20, 24, 28, 32};
    std::vector<double> w_dec(cliff_toks.size(), 0.0), w_pf(cliff_toks.size(), 0.0);
    int inv_cases = 0;
    const Routing routings[] = {Routing::kIndep, Routing::kShared, Routing::kPool};

    bool ok = true;
    std::vector<double> weighted(toks.size() * kMasks, 0.0);
    int weight_layers = 0;
    if (!parity_only) {
        std::printf("%-8s %-7s %3s %-6s %4s |", "gate/up", "down", "T", "route", "grp");
        for (int m = 0; m < kMasks; ++m) std::printf(" %9s", kMaskNames[m]);
        std::printf(" | %7s | %9s %9s\n", "speedup", "GB/s leg", "GB/s fast");
    }
    for (const Pairing& p : pairings) {
        Experts ex = make_experts(p, 42u + p.gu.type * 131u + p.down.type);
        for (size_t ti = 0; ti < toks.size(); ++ti) {
            for (Routing mode : routings) {
                if (toks[ti] == 1 && mode != Routing::kIndep) continue; /* identical to indep at T = 1 */
                const CaseResult r = run_case(p, ex, toks[ti], mode, !parity_only, stream);
                ok = ok && r.parity_ok;
                if (!parity_only) {
                    const double bytes = static_cast<double>(r.groups) *
                                         static_cast<double>(ex.gu_bytes_per_expert + ex.dn_bytes_per_expert);
                    std::printf("%-8s %-7s %3d %-6s %4d |", p.gu.name, p.down.name, toks[ti],
                                kRoutingNames[static_cast<int>(mode)], r.groups);
                    for (int m = 0; m < kMasks; ++m) std::printf(" %7.1fus", r.ms[m] * 1e3);
                    std::printf(" | %6.2fx | %9.0f %9.0f%s\n", r.ms[0] / r.ms[kMasks - 1], bytes / (r.ms[0] * 1e6),
                                bytes / (r.ms[kMasks - 1] * 1e6), r.parity_ok ? "" : "  PARITY FAIL");
                    if (mode == Routing::kIndep) {
                        for (int m = 0; m < kMasks; ++m) weighted[ti * kMasks + m] += p.layers * r.ms[m];
                    }
                }
            }
        }
        for (int t : inv_toks) {
            for (Routing mode : routings) {
                ok = batch_invariance_case(p, ex, t, mode, stream) && ok;
                ++inv_cases;
            }
        }
        if (!parity_only && p.layers > 0) {
            for (size_t ci = 0; ci < cliff_toks.size(); ++ci) {
                double md = 0.0, mp = 0.0;
                decode_vs_prefill_ms(p, ex, cliff_toks[ci], stream, &md, &mp);
                w_dec[ci] += p.layers * md;
                w_pf[ci] += p.layers * mp;
            }
        }
        if (!parity_only) weight_layers += p.layers;
        free_experts(ex);
    }
    std::printf("M13 batch invariance: %d cases (T = 17/20/24/28/32 x 3 routings x %zu pairings) %s\n", inv_cases,
                sizeof(pairings) / sizeof(pairings[0]), ok ? "bitwise equal to per-token T = 1" : "FAILED");
    if (!parity_only) {
        std::printf("\nWeighted over %d routed-MoE layers, indep routing (per decode step of T tokens):\n",
                    weight_layers);
        for (size_t ti = 0; ti < toks.size(); ++ti) {
            const double* w = &weighted[ti * kMasks];
            std::printf("  T=%d legacy %7.3f ms", toks[ti], w[0]);
            for (int m = 1; m < kMasks; ++m) std::printf(" | %s %7.3f ms (%.3fx)", kMaskNames[m], w[m], w[0] / w[m]);
            const uint32_t pm = vegart::kernels::moe_decode_fast_mask(toks[ti]); /* == index into kMaskIds */
            std::printf(" | policy(%s) %7.3f ms (%.3fx)\n", kMaskNames[pm], w[pm], w[0] / w[pm]);
        }
        std::printf("\nM13 routed MoE per decode step of T rows, weighted over %d layers, indep routing:\n"
                    "  decode = production mode 12 launch; pre-M13 (T > 16) = f32-scale Q8_1 + moe_prefill_i8w2\n",
                    weight_layers);
        for (size_t ci = 0; ci < cliff_toks.size(); ++ci) {
            std::printf("  T=%2d decode %7.3f ms | prefill path %7.3f ms | decode/prefill %.3f\n", cliff_toks[ci],
                        w_dec[ci], w_pf[ci], w_dec[ci] / w_pf[ci]);
        }
    }
    CHECK_HIP(hipStreamDestroy(stream));
    if (!ok) {
        std::fprintf(stderr, "FAIL: MoE decode fast paths are not bitwise identical to the legacy kernels\n");
        return 1;
    }
    std::printf("[PASS] MoE decode fast paths bitwise identical to legacy (all pairings, T, routings, masks)\n");
    return 0;
}
