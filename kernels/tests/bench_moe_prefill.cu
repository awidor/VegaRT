/*
 * VegaRT gfx906 routed-MoE prefill microbenchmark and schedule parity check.
 *
 * Builds 512 routed experts at the shipped shapes (n_embd 2560, n_ff 640, top-10) in each
 * gate/up + down format pairing the packs use, routes n_tok tokens with a skewed (Zipf-like)
 * expert popularity, and runs launch_moe_prefill_i8w2_impl schedules on the same inputs. Every
 * schedule must match schedule 0 (legacy i8w2) bit for bit, in hq_scratch and in out.
 *
 *   bench_moe_prefill                       parity + timing table, all schedules
 *   bench_moe_prefill --parity-only         parity only (ctest)
 *   bench_moe_prefill --impls 7,9,10        only these schedule ids (legacy 0 always runs first)
 *   bench_moe_prefill --toks 512,1024       only these token counts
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
/* launch_moe_prefill_i8w2_impl schedule ids timed against legacy (0); see the table there. Columns
 * are labelled "<id>:<name>". */
struct ImplInfo {
    int id;
    const char* name;
};
constexpr ImplInfo kAllImpls[] = {
    {0, "legacy"},  {1, "pipe"},    {4, "rw"},      {5, "rw-gu"},   {6, "rw-dn"},  {7, "m4-auto"},
    {8, "rw-lds"},  {9, "v3-bm32"}, {10, "v3-auto"}, {11, "m4-clus"},
};
constexpr int kMaxImpls = static_cast<int>(sizeof(kAllImpls) / sizeof(kAllImpls[0]));

/* Schedules of this run; [0] is always legacy. */
struct ImplSet {
    ImplInfo v[kMaxImpls];
    int n = 0;
};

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
    int layers; /* how many shipped layers use roughly this pairing (for the weighted estimate) */
};

struct Experts {
    uint8_t* d_blobs = nullptr;
    uint64_t* d_ptrs = nullptr;
    size_t gu_rb = 0, dn_rb = 0, up_off = 0, dn_off = 0, stride = 0;
    size_t weight_bytes_per_expert = 0;
};

Experts make_experts(const Pairing& p, uint64_t seed) {
    Experts ex;
    ex.gu_rb = row_bytes(p.gu, kEmbd);
    ex.dn_rb = row_bytes(p.down, kFf);
    ex.up_off = align256(static_cast<size_t>(kFf) * ex.gu_rb);
    ex.dn_off = align256(ex.up_off + static_cast<size_t>(kFf) * ex.gu_rb);
    ex.stride = align256(ex.dn_off + static_cast<size_t>(kEmbd) * ex.dn_rb);
    ex.weight_bytes_per_expert = 2u * kFf * ex.gu_rb + static_cast<size_t>(kEmbd) * ex.dn_rb;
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

/* Top-10 distinct experts per token, Gumbel-perturbed log-popularity with Zipf exponent skew. */
std::vector<int32_t> route(int n_tok, double skew, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int> perm(kExperts);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<double> logw(kExperts);
    for (int r = 0; r < kExperts; ++r) logw[perm[r]] = -skew * std::log(static_cast<double>(r + 1));
    std::uniform_real_distribution<double> u(1e-12, 1.0);
    std::vector<int32_t> ids(static_cast<size_t>(n_tok) * kTopK);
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
    double ms[kMaxImpls] = {};
    int bm = 0;
    int groups = 0;
    bool parity_ok = true;
};

CaseResult run_case(const Pairing& p, const Experts& ex, const ImplSet& impls, int n_tok, double skew,
                    bool timing, hipStream_t stream) {
    const int entries = n_tok * kTopK;
    const int max_groups = std::min(kExperts, entries);
    const std::vector<int32_t> h_ids = route(n_tok, skew, 1000u + static_cast<uint64_t>(n_tok));
    std::vector<float> h_x(static_cast<size_t>(n_tok) * kEmbd);
    {
        std::mt19937_64 rng(77u + static_cast<uint64_t>(n_tok));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (auto& v : h_x) v = nd(rng);
    }
    int32_t *d_ids = nullptr, *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr, *d_to = nullptr;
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
    CHECK_HIP(hipMalloc(&d_to, (kExperts + 1) * 4));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * 4));
    CHECK_HIP(hipMalloc(&d_xq, static_cast<size_t>(n_tok) * (kEmbd / 32) * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_hq, hq_n * sizeof(block_q8_1)));
    CHECK_HIP(hipMalloc(&d_out, out_n * 4));
    CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_group_routed_experts(d_ids, n_tok, kTopK, kExperts, ex.d_ptrs, d_gp, d_gs,
                                                            d_ng, d_et, d_ed, stream));
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_f32scale(d_x, d_xq, static_cast<int64_t>(n_tok) * kEmbd, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    CaseResult res;
    CHECK_HIP(hipMemcpy(&res.groups, d_ng, 4, hipMemcpyDeviceToHost));
    const int avg = entries / std::max(1, max_groups);
    res.bm = (avg <= 8) ? 8 : (avg <= 16 ? 16 : (avg <= 32 ? 32 : 64));

    auto launch = [&](int impl) {
        CHECK_VEGA(vegart::kernels::launch_moe_prefill_i8w2_impl(
            impls.v[impl].id, p.gu.type, p.down.type, d_gp, d_gs, d_ng, d_et, d_ed, d_xq, d_hq, d_out, d_to, entries,
            max_groups, kEmbd, kFf, ex.gu_rb, ex.dn_rb, ex.up_off, ex.dn_off, stream));
    };

    std::vector<uint8_t> ref_hq(hq_n * sizeof(block_q8_1)), ref_out(out_n * 4);
    std::vector<uint8_t> got_hq(ref_hq.size()), got_out(ref_out.size());
    for (int impl = 0; impl < impls.n; ++impl) {
        CHECK_HIP(hipMemsetAsync(d_hq, 0xA5, ref_hq.size(), stream));
        CHECK_HIP(hipMemsetAsync(d_out, 0xA5, ref_out.size(), stream));
        launch(impl);
        CHECK_HIP(hipStreamSynchronize(stream));
        auto& hq = (impl == 0) ? ref_hq : got_hq;
        auto& out = (impl == 0) ? ref_out : got_out;
        CHECK_HIP(hipMemcpy(hq.data(), d_hq, hq.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(out.data(), d_out, out.size(), hipMemcpyDeviceToHost));
        if (impl == 0) {
            const float* o = reinterpret_cast<const float*>(out.data());
            size_t bad = 0;
            for (size_t i = 0; i < out_n; ++i) bad += std::isfinite(o[i]) ? 0u : 1u;
            if (bad != 0) {
                std::fprintf(stderr, "FAIL: %s+%s n_tok=%d legacy output has %zu non-finite values\n",
                             p.gu.name, p.down.name, n_tok, bad);
                res.parity_ok = false;
            }
        } else if (std::memcmp(hq.data(), ref_hq.data(), hq.size()) != 0 ||
                   std::memcmp(out.data(), ref_out.data(), out.size()) != 0) {
            size_t diff_hq = 0, diff_out = 0;
            for (size_t i = 0; i < hq.size(); ++i) diff_hq += (hq[i] != ref_hq[i]);
            for (size_t i = 0; i < out.size(); i += 4) diff_out += (std::memcmp(&out[i], &ref_out[i], 4) != 0);
            std::fprintf(stderr, "FAIL: %s+%s n_tok=%d skew=%.2f impl=%d (%s) differs from legacy: hq bytes %zu, out floats %zu\n",
                         p.gu.name, p.down.name, n_tok, skew, impls.v[impl].id, impls.v[impl].name, diff_hq, diff_out);
            res.parity_ok = false;
        }
    }

    if (timing) {
        hipEvent_t a, b;
        CHECK_HIP(hipEventCreate(&a));
        CHECK_HIP(hipEventCreate(&b));
        constexpr int kWarm = 3;
        constexpr int kIters = 20;
        for (int impl = 0; impl < impls.n; ++impl) {
            for (int i = 0; i < kWarm; ++i) launch(impl);
            CHECK_HIP(hipEventRecord(a, stream));
            for (int i = 0; i < kIters; ++i) launch(impl);
            CHECK_HIP(hipEventRecord(b, stream));
            CHECK_HIP(hipEventSynchronize(b));
            float ms = 0.0f;
            CHECK_HIP(hipEventElapsedTime(&ms, a, b));
            res.ms[impl] = static_cast<double>(ms) / kIters;
        }
        CHECK_HIP(hipEventDestroy(a));
        CHECK_HIP(hipEventDestroy(b));
    }

    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_hq));
    CHECK_HIP(hipFree(d_xq));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_to));
    CHECK_HIP(hipFree(d_ed));
    CHECK_HIP(hipFree(d_et));
    CHECK_HIP(hipFree(d_ng));
    CHECK_HIP(hipFree(d_gs));
    CHECK_HIP(hipFree(d_gp));
    CHECK_HIP(hipFree(d_ids));
    return res;
}

/* Comma-separated non-negative integers; false on anything else. */
bool parse_int_list(const char* s, std::vector<int>& out) {
    out.clear();
    std::string cur;
    for (const char* c = s;; ++c) {
        if (*c == ',' || *c == '\0') {
            if (cur.empty()) return false;
            out.push_back(std::atoi(cur.c_str()));
            cur.clear();
            if (*c == '\0') break;
        } else if (*c >= '0' && *c <= '9') {
            cur.push_back(*c);
        } else {
            return false;
        }
    }
    return !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    bool parity_only = false;
    std::vector<int> want_impls;
    std::vector<int> want_toks;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity-only") == 0) {
            parity_only = true;
        } else if (std::strcmp(argv[i], "--impls") == 0 && i + 1 < argc && parse_int_list(argv[i + 1], want_impls)) {
            ++i;
        } else if (std::strcmp(argv[i], "--toks") == 0 && i + 1 < argc && parse_int_list(argv[i + 1], want_toks)) {
            ++i;
        } else {
            std::fprintf(stderr, "usage: %s [--parity-only] [--impls ID,ID,...] [--toks N,N,...]\n", argv[0]);
            return 2;
        }
    }
    ImplSet impls;
    for (const ImplInfo& info : kAllImpls) {
        const bool wanted = info.id == 0 || want_impls.empty() ||
                            std::find(want_impls.begin(), want_impls.end(), info.id) != want_impls.end();
        if (wanted) impls.v[impls.n++] = info;
    }
    for (int id : want_impls) {
        const bool known = std::any_of(std::begin(kAllImpls), std::end(kAllImpls),
                                       [id](const ImplInfo& info) { return info.id == id; });
        if (!known) {
            std::fprintf(stderr, "unknown schedule id %d\n", id);
            return 2;
        }
    }
    for (int t : want_toks) {
        if (t < 1 || t > 8192) {
            std::fprintf(stderr, "n_tok %d out of range 1..8192\n", t);
            return 2;
        }
    }
    hipStream_t stream;
    CHECK_HIP(hipStreamCreate(&stream));

    /* Layer counts of the shipped pack: gate/up IQ2_S 20, IQ3_XXS 17, IQ3_S 10, IQ4_XS 1;
     * down IQ4_NL 39, Q2_0 9 (Q2_0 down assigned to the IQ2_S layers for the weighted sum). */
    const Pairing pairings[] = {
        {kIQ2_S, kIQ4_NL, 11},
        {kIQ2_S, kQ2_0, 9},
        {kIQ3_XXS, kIQ4_NL, 17},
        {kIQ3_S, kIQ4_NL, 10},
        {kIQ4_XS, kIQ4_NL, 1},
    };
    /* avg routed entries per expert (top-10 of 512): 128 -> 2 (small path), 256 -> 5 (bm 8),
     * 512 -> 10, 768 -> 15 and 1024 -> 20 (bm 16 under M4 and v3 auto; the bm column prints the
     * nominal size). 768..1535-token slices prefill as two halves of 384..768 tokens, longer ones as
     * 1024-token chunks (pipe_plan.rs). */
    const std::vector<int> toks = want_toks.empty() ? std::vector<int>{128, 256, 512, 768, 1024} : want_toks;
    const std::vector<double> skews = parity_only ? std::vector<double>{0.0, 0.8} : std::vector<double>{0.6};

    bool ok = true;
    std::vector<double> weighted(toks.size() * kMaxImpls, 0.0);
    int weight_layers = 0;
    if (!parity_only) {
        std::printf("%-8s %-7s %5s %4s %4s |", "gate/up", "down", "n_tok", "bm", "grp");
        for (int i = 0; i < impls.n; ++i) std::printf(" %2d:%-7s", impls.v[i].id, impls.v[i].name);
        std::printf(" |");
        for (int i = 1; i < impls.n; ++i) std::printf(" x%-6d", impls.v[i].id);
        std::printf(" | %7s\n", "GB/s");
    }
    for (const Pairing& p : pairings) {
        Experts ex = make_experts(p, 42u + p.gu.type * 131u + p.down.type);
        for (size_t ti = 0; ti < toks.size(); ++ti) {
            for (double skew : skews) {
                const CaseResult r = run_case(p, ex, impls, toks[ti], skew, !parity_only, stream);
                ok = ok && r.parity_ok;
                if (!parity_only) {
                    const double gbs = static_cast<double>(r.groups) * ex.weight_bytes_per_expert / (r.ms[0] * 1e6);
                    std::printf("%-8s %-7s %5d %4d %4d |", p.gu.name, p.down.name, toks[ti], r.bm, r.groups);
                    for (int i = 0; i < impls.n; ++i) std::printf(" %8.3fms", r.ms[i]);
                    std::printf(" |");
                    for (int i = 1; i < impls.n; ++i) std::printf(" %6.2fx", r.ms[0] / r.ms[i]);
                    std::printf(" | %7.0f%s\n", gbs, r.parity_ok ? "" : "  PARITY FAIL");
                    for (int impl = 0; impl < impls.n; ++impl) weighted[ti * kMaxImpls + impl] += p.layers * r.ms[impl];
                }
            }
        }
        if (!parity_only) weight_layers += p.layers;
        free_experts(ex);
    }
    if (!parity_only) {
        std::printf("\nWeighted over %d routed-MoE layers (per forward of n_tok tokens):\n", weight_layers);
        for (size_t ti = 0; ti < toks.size(); ++ti) {
            const double* w = &weighted[ti * kMaxImpls];
            std::printf("  n_tok=%5d 0:legacy %8.2f ms", toks[ti], w[0]);
            for (int i = 1; i < impls.n; ++i) {
                std::printf(" | %d:%s %8.2f ms (%.3fx)", impls.v[i].id, impls.v[i].name, w[i], w[0] / w[i]);
            }
            std::printf("\n");
        }
    }
    CHECK_HIP(hipStreamDestroy(stream));
    if (!ok) {
        std::fprintf(stderr, "FAIL: MoE prefill schedules are not bitwise identical\n");
        return 1;
    }
    std::printf("[PASS] MoE prefill schedules bitwise identical to legacy i8w2 (all pairings)\n");
    return 0;
}
