/*
 * VegaRT M10 (Wave 2A-2) dense decode MMVQ: bitwise parity (every M10 kernel vs the legacy launches it replaces)
 * + MI50 timing.
 *
 *   multi   - `launch_mmvq_m10_multi_impl` (GDN `qkv + z`, QSA `q + k + v`, any mix of Q4_K / Q5_K / IQ4_XS /
 *             planar Q6_K) vs legacy `launch_mmvq_wave64` / `launch_mmvq_planar_q6k(_pair)` / AoS
 *             `launch_mmvq_q6k_pair` (QSA k/v), T = 1..12.
 *   shexp   - `launch_mmvq_m10_shexp_impl` (gate + up + SwiGLU + Q8_1) vs legacy 2x MMVQ (or the planar pair)
 *             + `launch_swiglu_quantize_q8_1`, all 16 type pairs, T = 1..12, repeated launches (counter wrap).
 *   combine - `launch_mmvq_soa_q80_moe_combine_impl` M10 vs legacy (shexp down + routed combine), T = 1..12.
 *   soa     - `launch_mmvq_soa_q80_impl` M10 variants vs legacy (`n_in = 6144` SoA Q8_0), T = 1..12.
 *
 *   bench_mmvq_decode               parity + timing table
 *   bench_mmvq_decode --parity-only parity only (ctest)
 *   bench_mmvq_decode --only=shexp  one family
 *
 * Timing runs graph-captured launches over rotating weight copies (every call streams cold HBM, as in the
 * production decode graph). Numbers are only meaningful on an otherwise idle GPU.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using vegart::block_q8_1;
using namespace vegart::kernels;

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

int g_failures = 0;
int g_checks = 0;

constexpr int kNIn = 2560;
constexpr int kNb = kNIn / 256;
constexpr int kNSub = kNIn / 32;

template <class T>
T* dmalloc(size_t n) {
    T* p = nullptr;
    CHECK_HIP(hipMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}

template <class T>
void h2d(T* d, const std::vector<T>& h) {
    CHECK_HIP(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    CHECK_HIP(hipDeviceSynchronize());
}

template <class T>
std::vector<T> d2h(const T* d, size_t n) {
    std::vector<T> h(n);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

void expect_bytes(const void* a, const void* b, size_t n, const std::string& what) {
    ++g_checks;
    if (std::memcmp(a, b, n) != 0) {
        size_t first = 0;
        const auto* pa = static_cast<const uint8_t*>(a);
        const auto* pb = static_cast<const uint8_t*>(b);
        while (first < n && pa[first] == pb[first]) ++first;
        std::fprintf(stderr, "FAIL: %s (first differing byte %zu of %zu)\n", what.c_str(), first, n);
        ++g_failures;
    }
}

double time_graph_us(hipStream_t s, int reps, int iters, const std::function<void(int)>& launch) {
    launch(0);
    CHECK_HIP(hipStreamSynchronize(s));
    hipGraph_t g = nullptr;
    hipGraphExec_t ge = nullptr;
    CHECK_HIP(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int i = 0; i < reps; ++i) launch(i);
    CHECK_HIP(hipStreamEndCapture(s, &g));
    CHECK_HIP(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CHECK_HIP(hipGraphLaunch(ge, s));
    CHECK_HIP(hipStreamSynchronize(s));
    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));
    /* best of 3 timed batches (filters out a rare interfering burst) */
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        CHECK_HIP(hipEventRecord(e0, s));
        for (int it = 0; it < iters; ++it) CHECK_HIP(hipGraphLaunch(ge, s));
        CHECK_HIP(hipEventRecord(e1, s));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        best = std::min(best, 1000.0 * static_cast<double>(ms) / static_cast<double>(reps * iters));
    }
    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipGraphExecDestroy(ge));
    CHECK_HIP(hipGraphDestroy(g));
    return best;
}

/* ------------------------------------------------------------------------------------------------ weights */

size_t block_bytes(uint32_t q) {
    switch (q) {
        case VEGA_QUANT_Q4_K: return sizeof(vegart::block_q4_K);
        case VEGA_QUANT_Q5_K: return sizeof(vegart::block_q5_K);
        case VEGA_QUANT_IQ4_XS: return sizeof(vegart::block_iq4_xs);
        case VEGA_QUANT_Q6_K: return sizeof(vegart::block_q6_K);
        default: return 0;
    }
}

const char* qname(uint32_t q) {
    switch (q) {
        case VEGA_QUANT_Q4_K: return "Q4_K";
        case VEGA_QUANT_Q5_K: return "Q5_K";
        case VEGA_QUANT_IQ4_XS: return "IQ4XS";
        case VEGA_QUANT_Q6_K: return "Q6_K";
        default: return "?";
    }
}

uint16_t rand_half(std::mt19937& rng, float lo, float hi, bool allow_neg) {
    std::uniform_real_distribution<float> u(lo, hi);
    float v = u(rng);
    if (allow_neg && (rng() & 1u)) v = -v;
    return vegart::f16_from_f32(v);
}

/* Random AoS blocks (`n_in = 2560`) with finite FP16 scales. */
std::vector<uint8_t> gen_aos(uint32_t q, int n_out, uint32_t seed) {
    const size_t bb = block_bytes(q);
    std::vector<uint8_t> w(static_cast<size_t>(n_out) * kNb * bb);
    std::mt19937 rng(seed);
    for (auto& b : w) b = static_cast<uint8_t>(rng());
    for (size_t blk = 0; blk < static_cast<size_t>(n_out) * kNb; ++blk) {
        uint8_t* p = w.data() + blk * bb;
        if (q == VEGA_QUANT_Q6_K) {
            const uint16_t d = rand_half(rng, 0.0005f, 0.004f, true);
            std::memcpy(p + 208, &d, 2);
        } else if (q == VEGA_QUANT_IQ4_XS) {
            const uint16_t d = rand_half(rng, 0.0005f, 0.003f, true);
            std::memcpy(p, &d, 2);
        } else {
            const uint16_t d = rand_half(rng, 0.0005f, 0.004f, true);
            const uint16_t m = rand_half(rng, 0.0002f, 0.002f, true);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &m, 2);
        }
    }
    return w;
}

struct DevMat {
    uint32_t quant = 0; /* VEGA_QUANT_* (Q6_K = planar + AoS copies) */
    int n_out = 0;
    uint8_t* aos = nullptr;
    VegaPlanarQ6KView planar{};
    size_t bytes = 0;

    void free_all() {
        if (aos) CHECK_HIP(hipFree(aos));
        if (planar.ql) {
            CHECK_HIP(hipFree(const_cast<int32_t*>(planar.ql)));
            CHECK_HIP(hipFree(const_cast<int32_t*>(planar.qh)));
            CHECK_HIP(hipFree(const_cast<int8_t*>(planar.scales)));
            CHECK_HIP(hipFree(const_cast<uint16_t*>(planar.d)));
        }
        aos = nullptr;
        planar = VegaPlanarQ6KView{};
    }
};

DevMat make_mat(uint32_t q, int n_out, uint32_t seed) {
    DevMat m;
    m.quant = q;
    m.n_out = n_out;
    const std::vector<uint8_t> w = gen_aos(q, n_out, seed);
    m.bytes = w.size();
    m.aos = dmalloc<uint8_t>(w.size());
    h2d(m.aos, w);
    if (q == VEGA_QUANT_Q6_K) {
        const size_t nblk = static_cast<size_t>(n_out) * kNb;
        std::vector<uint8_t> ql(nblk * 128), qh(nblk * 64);
        std::vector<int8_t> sc(nblk * 16);
        std::vector<uint16_t> d(nblk);
        for (size_t b = 0; b < nblk; ++b) {
            const uint8_t* p = w.data() + b * 210;
            std::memcpy(ql.data() + b * 128, p, 128);
            std::memcpy(qh.data() + b * 64, p + 128, 64);
            std::memcpy(sc.data() + b * 16, p + 192, 16);
            std::memcpy(&d[b], p + 208, 2);
        }
        auto* dql = dmalloc<uint8_t>(ql.size());
        auto* dqh = dmalloc<uint8_t>(qh.size());
        auto* dsc = dmalloc<int8_t>(sc.size());
        auto* dd = dmalloc<uint16_t>(d.size());
        h2d(dql, ql);
        h2d(dqh, qh);
        h2d(dsc, sc);
        h2d(dd, d);
        m.planar = VegaPlanarQ6KView{reinterpret_cast<const int32_t*>(dql), reinterpret_cast<const int32_t*>(dqh),
                                     dsc, dd, static_cast<uint32_t>(kNIn), static_cast<uint32_t>(n_out)};
    }
    return m;
}

/* Legacy single-matrix decode launch as production dispatches it (`planar_q6k` for the planar-repacked Q6_K). */
void legacy_one(const DevMat& m, const block_q8_1* x, float* y, int ncols, hipStream_t s) {
    if (m.quant == VEGA_QUANT_Q6_K) {
        CHECK_VEGA(launch_mmvq_planar_q6k(m.planar, x, y, ncols, nullptr, 0, s));
    } else {
        CHECK_VEGA(launch_mmvq_wave64(m.quant, m.aos, x, y, kNIn, m.n_out, ncols, s));
    }
}

/* Legacy GDN `qkv + z` (planar pair when both are Q6_K). */
void legacy_pair(const DevMat& a, const DevMat& b, const block_q8_1* x, float* ya, float* yb, int ncols,
                 hipStream_t s) {
    if (a.quant == VEGA_QUANT_Q6_K && b.quant == VEGA_QUANT_Q6_K) {
        CHECK_VEGA(launch_mmvq_planar_q6k_pair(a.planar, b.planar, x, ya, yb, ncols, s));
    } else {
        legacy_one(a, x, ya, ncols, s);
        legacy_one(b, x, yb, ncols, s);
    }
}

/* Legacy QSA k/v: AoS Q6_K pair when both are Q6_K, else two `launch_mmvq_wave64`. */
void legacy_kv(const DevMat& k, const DevMat& v, const block_q8_1* x, float* yk, float* yv, int ncols,
               hipStream_t s) {
    if (k.quant == VEGA_QUANT_Q6_K && v.quant == VEGA_QUANT_Q6_K) {
        CHECK_VEGA(launch_mmvq_q6k_pair(k.aos, v.aos, x, yk, yv, kNIn, k.n_out, ncols, s));
    } else {
        CHECK_VEGA(launch_mmvq_wave64(k.quant, k.aos, x, yk, kNIn, k.n_out, ncols, s));
        CHECK_VEGA(launch_mmvq_wave64(v.quant, v.aos, x, yv, kNIn, v.n_out, ncols, s));
    }
}

MmvqM10Mat m10_of(const DevMat& m, float* y) {
    return (m.quant == VEGA_QUANT_Q6_K) ? mmvq_m10_mat_planar(m.planar, y)
                                        : mmvq_m10_mat_aos(m.quant, m.aos, m.n_out, y);
}

/* Like `m10_of`, but `Q6_K` stays AoS (production QSA k/v; K-tiled kernels only). */
MmvqM10Mat m10_of_aos(const DevMat& m, float* y) { return mmvq_m10_mat_aos(m.quant, m.aos, m.n_out, y); }

/* Activations: mixed magnitudes, some all-zero blocks, quantized with the production Q8_1 quantizer. */
block_q8_1* make_x(int ncols, int n_in, uint32_t seed, hipStream_t s) {
    std::vector<float> hx(static_cast<size_t>(ncols) * n_in);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < hx.size(); ++i) {
        const size_t blk = i / 32;
        if (blk % 37 == 5) {
            hx[i] = 0.0f;
        } else if (blk % 29 == 3) {
            hx[i] = 40.0f * nd(rng);
        } else {
            hx[i] = nd(rng);
        }
    }
    float* dx = dmalloc<float>(hx.size());
    h2d(dx, hx);
    auto* xq = dmalloc<block_q8_1>(hx.size() / 32);
    CHECK_VEGA(launch_quantize_q8_1(dx, xq, static_cast<int64_t>(hx.size()), s));
    CHECK_HIP(hipStreamSynchronize(s));
    CHECK_HIP(hipFree(dx));
    return xq;
}

const uint32_t kTypes[4] = {VEGA_QUANT_Q4_K, VEGA_QUANT_Q5_K, VEGA_QUANT_IQ4_XS, VEGA_QUANT_Q6_K};
const int kParityCols[] = {1, 2, 3, 4, 5, 7, 8, 12};
const int kTimeCols[] = {1, 2, 4, 6, 8};
/* multi / shexp variants: 1 = full-K x + hoisted weight ring, 2 = K-tiled double-buffered x, 0 = auto */
const int kMultiParityVariants[] = {0, 1, 2};
const int kMultiTimeVariants[] = {1, 2, 0};
constexpr int kNMultiTime = 3;
constexpr int kMaxCols = 12;

/* ------------------------------------------------------------------------------------------------ multi */

void parity_multi(hipStream_t s) {
    block_q8_1* x = make_x(kMaxCols, kNIn, 7u, s);
    /* GDN-like pairs with tail CTAs (n_out not a multiple of 16) */
    for (uint32_t qa : kTypes) {
        for (uint32_t qb : kTypes) {
            DevMat a = make_mat(qa, 520, 11u + qa);
            DevMat b = make_mat(qb, 136, 97u + qb);
            float* ya0 = dmalloc<float>(kMaxCols * a.n_out);
            float* yb0 = dmalloc<float>(kMaxCols * b.n_out);
            float* ya1 = dmalloc<float>(kMaxCols * a.n_out);
            float* yb1 = dmalloc<float>(kMaxCols * b.n_out);
            for (int nc : kParityCols) {
                legacy_pair(a, b, x, ya0, yb0, nc, s);
                for (int v : kMultiParityVariants) {
                    CHECK_HIP(hipMemsetAsync(ya1, 0xCD, sizeof(float) * kMaxCols * a.n_out, s));
                    CHECK_HIP(hipMemsetAsync(yb1, 0xCD, sizeof(float) * kMaxCols * b.n_out, s));
                    const MmvqM10Mat mats[2] = {m10_of(a, ya1), m10_of(b, yb1)};
                    CHECK_VEGA(launch_mmvq_m10_multi_impl(v, mats, 2, x, nc, s));
                    const auto ra = d2h(ya0, static_cast<size_t>(nc) * a.n_out);
                    const auto ga = d2h(ya1, static_cast<size_t>(nc) * a.n_out);
                    const auto rb = d2h(yb0, static_cast<size_t>(nc) * b.n_out);
                    const auto gb = d2h(yb1, static_cast<size_t>(nc) * b.n_out);
                    char what[128];
                    std::snprintf(what, sizeof(what), "multi %s+%s v%d T=%d", qname(qa), qname(qb), v, nc);
                    expect_bytes(ra.data(), ga.data(), ra.size() * 4, std::string(what) + " [0]");
                    expect_bytes(rb.data(), gb.data(), rb.size() * 4, std::string(what) + " [1]");
                }
            }
            CHECK_HIP(hipFree(ya0)); CHECK_HIP(hipFree(yb0)); CHECK_HIP(hipFree(ya1)); CHECK_HIP(hipFree(yb1));
            a.free_all();
            b.free_all();
        }
    }
    /* QSA-like q + k + v: k/v legacy reads AoS Q6_K (`launch_mmvq_q6k_pair`), M10 reads the planar repack. */
    const uint32_t kv_pairs[3][2] = {{VEGA_QUANT_Q6_K, VEGA_QUANT_Q6_K},
                                     {VEGA_QUANT_IQ4_XS, VEGA_QUANT_Q6_K},
                                     {VEGA_QUANT_Q6_K, VEGA_QUANT_Q5_K}};
    for (uint32_t qq : kTypes) {
        for (const auto& kv : kv_pairs) {
            DevMat q = make_mat(qq, 392, 5u + qq);
            DevMat k = make_mat(kv[0], 64, 17u + kv[0]);
            DevMat v = make_mat(kv[1], 64, 23u + kv[1]);
            float* y0[3] = {dmalloc<float>(kMaxCols * q.n_out), dmalloc<float>(kMaxCols * 64),
                            dmalloc<float>(kMaxCols * 64)};
            float* y1[3] = {dmalloc<float>(kMaxCols * q.n_out), dmalloc<float>(kMaxCols * 64),
                            dmalloc<float>(kMaxCols * 64)};
            for (int nc : kParityCols) {
                legacy_one(q, x, y0[0], nc, s);
                legacy_kv(k, v, x, y0[1], y0[2], nc, s);
                const int outs[3] = {q.n_out, 64, 64};
                for (int var : kMultiParityVariants) {
                    for (int i = 0; i < 3; ++i) {
                        CHECK_HIP(hipMemsetAsync(y1[i], 0xCD, sizeof(float) * kMaxCols * outs[i], s));
                    }
                    const MmvqM10Mat mats[3] = {m10_of(q, y1[0]), m10_of(k, y1[1]), m10_of(v, y1[2])};
                    CHECK_VEGA(launch_mmvq_m10_multi_impl(var, mats, 3, x, nc, s));
                    for (int i = 0; i < 3; ++i) {
                        const auto r = d2h(y0[i], static_cast<size_t>(nc) * outs[i]);
                        const auto g = d2h(y1[i], static_cast<size_t>(nc) * outs[i]);
                        char what[128];
                        std::snprintf(what, sizeof(what), "multi qkv q=%s k=%s v=%s v%d T=%d [%d]", qname(qq),
                                      qname(kv[0]), qname(kv[1]), var, nc, i);
                        expect_bytes(r.data(), g.data(), r.size() * 4, what);
                    }
                }
                for (int var : {0, 2}) { /* production layout: AoS k/v (Q6_K stays AoS) */
                    for (int i = 0; i < 3; ++i) {
                        CHECK_HIP(hipMemsetAsync(y1[i], 0xCD, sizeof(float) * kMaxCols * outs[i], s));
                    }
                    const MmvqM10Mat mats[3] = {m10_of(q, y1[0]), m10_of_aos(k, y1[1]), m10_of_aos(v, y1[2])};
                    CHECK_VEGA(launch_mmvq_m10_multi_impl(var, mats, 3, x, nc, s));
                    for (int i = 0; i < 3; ++i) {
                        const auto r = d2h(y0[i], static_cast<size_t>(nc) * outs[i]);
                        const auto g = d2h(y1[i], static_cast<size_t>(nc) * outs[i]);
                        char what[128];
                        std::snprintf(what, sizeof(what), "multi qkv q=%s k=%s v=%s aos-kv v%d T=%d [%d]",
                                      qname(qq), qname(kv[0]), qname(kv[1]), var, nc, i);
                        expect_bytes(r.data(), g.data(), r.size() * 4, what);
                    }
                }
            }
            for (int i = 0; i < 3; ++i) {
                CHECK_HIP(hipFree(y0[i]));
                CHECK_HIP(hipFree(y1[i]));
            }
            q.free_all();
            k.free_all();
            v.free_all();
        }
    }
    CHECK_HIP(hipFree(x));
}

int copies_for(size_t bytes_per_set) {
    const size_t target = 96ull << 20; /* > 20x the 4 MiB L2 */
    return static_cast<int>(std::clamp<size_t>((target + bytes_per_set - 1) / bytes_per_set, 2, 24));
}

void time_multi_pairs(hipStream_t s) {
    std::printf("\n== GDN qkv (10240) + z (6144), n_in 2560: legacy vs M10 multi (us / GB/s) ==\n");
    std::printf("  %-14s T  %18s %18s %18s %18s\n", "qkv+z", "legacy", "v1 hoist", "v2 kt",
                "v0 auto");
    const uint32_t combos[][2] = {
        {VEGA_QUANT_Q6_K, VEGA_QUANT_Q6_K},  {VEGA_QUANT_Q6_K, VEGA_QUANT_Q4_K},
        {VEGA_QUANT_Q6_K, VEGA_QUANT_IQ4_XS}, {VEGA_QUANT_Q6_K, VEGA_QUANT_Q5_K},
        {VEGA_QUANT_Q5_K, VEGA_QUANT_Q6_K},  {VEGA_QUANT_Q5_K, VEGA_QUANT_IQ4_XS},
        {VEGA_QUANT_Q5_K, VEGA_QUANT_Q5_K},  {VEGA_QUANT_Q4_K, VEGA_QUANT_Q4_K},
        {VEGA_QUANT_IQ4_XS, VEGA_QUANT_Q6_K},
    };
    block_q8_1* x = make_x(8, kNIn, 3u, s);
    float* ya = dmalloc<float>(8 * 10240);
    float* yb = dmalloc<float>(8 * 6144);
    for (const auto& cb : combos) {
        const size_t set_bytes = static_cast<size_t>(10240) * kNb * block_bytes(cb[0]) +
                                 static_cast<size_t>(6144) * kNb * block_bytes(cb[1]);
        const int nc_copies = std::min(copies_for(set_bytes), 4);
        std::vector<DevMat> A, B;
        for (int i = 0; i < nc_copies; ++i) {
            A.push_back(make_mat(cb[0], 10240, 100u + i));
            B.push_back(make_mat(cb[1], 6144, 200u + i));
        }
        for (int nc : kTimeCols) {
            double us[1 + kNMultiTime];
            us[0] = time_graph_us(s, nc_copies * 4, 10, [&](int i) {
                legacy_pair(A[i % nc_copies], B[i % nc_copies], x, ya, yb, nc, s);
            });
            for (int vi = 0; vi < kNMultiTime; ++vi) {
                const int v = kMultiTimeVariants[vi];
                us[1 + vi] = time_graph_us(s, nc_copies * 4, 10, [&](int i) {
                    const MmvqM10Mat mats[2] = {m10_of(A[i % nc_copies], ya), m10_of(B[i % nc_copies], yb)};
                    CHECK_VEGA(launch_mmvq_m10_multi_impl(v, mats, 2, x, nc, s));
                });
            }
            char nm[32];
            std::snprintf(nm, sizeof(nm), "%s+%s", qname(cb[0]), qname(cb[1]));
            std::printf("  %-14s %d ", nm, nc);
            for (double u : us) std::printf(" %8.2f %6.0fGB/s", u, set_bytes / (u * 1e3));
            std::printf("\n");
        }
        for (auto& m : A) m.free_all();
        for (auto& m : B) m.free_all();
    }
    CHECK_HIP(hipFree(ya));
    CHECK_HIP(hipFree(yb));
    CHECK_HIP(hipFree(x));
}

void time_multi_qkv(hipStream_t s) {
    std::printf("\n== QSA q (12288) + k (512) + v (512): legacy (q + k/v) vs M10 multi (3 mats) ==\n");
    std::printf("  %-20s T  %18s %18s %18s %18s %18s\n", "q/k/v", "legacy", "v1 hoist", "v2 kt",
                "v0 auto", "v0 auto aos-kv");
    const uint32_t combos[][3] = {
        {VEGA_QUANT_IQ4_XS, VEGA_QUANT_Q6_K, VEGA_QUANT_Q6_K},
        {VEGA_QUANT_Q5_K, VEGA_QUANT_Q6_K, VEGA_QUANT_Q5_K},
        {VEGA_QUANT_Q6_K, VEGA_QUANT_Q6_K, VEGA_QUANT_Q6_K},
        {VEGA_QUANT_IQ4_XS, VEGA_QUANT_IQ4_XS, VEGA_QUANT_Q6_K},
    };
    block_q8_1* x = make_x(8, kNIn, 4u, s);
    float* y[3] = {dmalloc<float>(8 * 12288), dmalloc<float>(8 * 512), dmalloc<float>(8 * 512)};
    for (const auto& cb : combos) {
        const size_t set_bytes = static_cast<size_t>(12288) * kNb * block_bytes(cb[0]) +
                                 static_cast<size_t>(512) * kNb * (block_bytes(cb[1]) + block_bytes(cb[2]));
        const int nc_copies = std::min(copies_for(set_bytes), 4);
        std::vector<DevMat> Q, K, V;
        for (int i = 0; i < nc_copies; ++i) {
            Q.push_back(make_mat(cb[0], 12288, 300u + i));
            K.push_back(make_mat(cb[1], 512, 400u + i));
            V.push_back(make_mat(cb[2], 512, 500u + i));
        }
        for (int nc : kTimeCols) {
            double us[2 + kNMultiTime];
            us[0] = time_graph_us(s, nc_copies * 4, 10, [&](int i) {
                const int c = i % nc_copies;
                legacy_one(Q[c], x, y[0], nc, s);
                legacy_kv(K[c], V[c], x, y[1], y[2], nc, s);
            });
            for (int vi = 0; vi < kNMultiTime; ++vi) {
                const int v = kMultiTimeVariants[vi];
                us[1 + vi] = time_graph_us(s, nc_copies * 4, 10, [&](int i) {
                    const int c = i % nc_copies;
                    const MmvqM10Mat mats[3] = {m10_of(Q[c], y[0]), m10_of(K[c], y[1]), m10_of(V[c], y[2])};
                    CHECK_VEGA(launch_mmvq_m10_multi_impl(v, mats, 3, x, nc, s));
                });
            }
            us[1 + kNMultiTime] = time_graph_us(s, nc_copies * 4, 10, [&](int i) {
                const int c = i % nc_copies;
                const MmvqM10Mat mats[3] = {m10_of(Q[c], y[0]), m10_of_aos(K[c], y[1]), m10_of_aos(V[c], y[2])};
                CHECK_VEGA(launch_mmvq_m10_multi_impl(0, mats, 3, x, nc, s));
            });
            char nm[40];
            std::snprintf(nm, sizeof(nm), "%s/%s/%s", qname(cb[0]), qname(cb[1]), qname(cb[2]));
            std::printf("  %-20s %d ", nm, nc);
            for (double u : us) std::printf(" %8.2f %6.0fGB/s", u, set_bytes / (u * 1e3));
            std::printf("\n");
        }
        for (auto& m : Q) m.free_all();
        for (auto& m : K) m.free_all();
        for (auto& m : V) m.free_all();
    }
    /* k + v alone (legacy AoS pair / 2 launches vs one M10 launch over the planar repack) */
    std::printf("  -- k/v alone (512 + 512) --\n");
    const uint32_t kv[][2] = {{VEGA_QUANT_Q6_K, VEGA_QUANT_Q6_K}, {VEGA_QUANT_IQ4_XS, VEGA_QUANT_Q6_K},
                              {VEGA_QUANT_Q6_K, VEGA_QUANT_Q5_K}};
    for (const auto& cb : kv) {
        const size_t set_bytes = static_cast<size_t>(512) * kNb * (block_bytes(cb[0]) + block_bytes(cb[1]));
        const int nc_copies = copies_for(set_bytes);
        std::vector<DevMat> K, V;
        for (int i = 0; i < nc_copies; ++i) {
            K.push_back(make_mat(cb[0], 512, 600u + i));
            V.push_back(make_mat(cb[1], 512, 700u + i));
        }
        for (int nc : kTimeCols) {
            double us[2];
            us[0] = time_graph_us(s, nc_copies, 20, [&](int i) {
                legacy_kv(K[i % nc_copies], V[i % nc_copies], x, y[1], y[2], nc, s);
            });
            us[1] = time_graph_us(s, nc_copies, 20, [&](int i) {
                const MmvqM10Mat mats[2] = {m10_of(K[i % nc_copies], y[1]), m10_of(V[i % nc_copies], y[2])};
                CHECK_VEGA(launch_mmvq_m10_multi(mats, 2, x, nc, s));
            });
            char nm[40];
            std::snprintf(nm, sizeof(nm), "k=%s v=%s", qname(cb[0]), qname(cb[1]));
            std::printf("  %-20s %d ", nm, nc);
            for (double u : us) std::printf(" %8.2f %6.0fGB/s", u, set_bytes / (u * 1e3));
            std::printf("\n");
        }
        for (auto& m : K) m.free_all();
        for (auto& m : V) m.free_all();
    }
    for (auto* p : y) CHECK_HIP(hipFree(p));
    CHECK_HIP(hipFree(x));
}

/* ------------------------------------------------------------------------------------------------ shexp */

constexpr int kNFf = 640;

void legacy_shexp(const DevMat& g, const DevMat& u, const block_q8_1* x, float* yg, float* yu, block_q8_1* hq,
                  int ncols, hipStream_t s) {
    legacy_pair(g, u, x, yg, yu, ncols, s);
    CHECK_VEGA(launch_swiglu_quantize_q8_1(yg, yu, hq, static_cast<int64_t>(ncols) * kNFf, s));
}

void parity_shexp(hipStream_t s) {
    block_q8_1* x = make_x(kMaxCols, kNIn, 9u, s);
    float* yg = dmalloc<float>(kMaxCols * kNFf);
    float* yu = dmalloc<float>(kMaxCols * kNFf);
    float* h = dmalloc<float>(kMaxCols * kNFf);
    float* h2 = dmalloc<float>(kMaxCols * kNFf);
    auto* hq0 = dmalloc<block_q8_1>(kMaxCols * kNFf / 32);
    auto* hq1 = dmalloc<block_q8_1>(kMaxCols * kNFf / 32);
    for (uint32_t qg : kTypes) {
        for (uint32_t qu : kTypes) {
            DevMat g = make_mat(qg, kNFf, 31u + qg);
            DevMat u = make_mat(qu, kNFf, 57u + qu);
            for (int nc : kParityCols) {
                legacy_shexp(g, u, x, yg, yu, hq0, nc, s);
                const auto ref = d2h(hq0, static_cast<size_t>(nc) * kNFf / 32);
                const auto ref_g = d2h(yg, static_cast<size_t>(nc) * kNFf);
                const auto ref_u = d2h(yu, static_cast<size_t>(nc) * kNFf);
                for (int v : kMultiParityVariants) {
                    for (int rep = 0; rep < 2; ++rep) { /* repeated launches: counters wrap mod 8 */
                        CHECK_HIP(hipMemsetAsync(hq1, 0xCD, sizeof(block_q8_1) * kMaxCols * kNFf / 32, s));
                        CHECK_HIP(hipMemsetAsync(h, 0xCD, sizeof(float) * kMaxCols * kNFf, s));
                        CHECK_HIP(hipMemsetAsync(h2, 0xCD, sizeof(float) * kMaxCols * kNFf, s));
                        CHECK_VEGA(launch_mmvq_m10_shexp_impl(v, m10_of(g, h), m10_of(u, h2), x, hq1, nc, s));
                        const auto got = d2h(hq1, ref.size());
                        const auto got_g = d2h(h, ref_g.size());
                        const auto got_u = d2h(h2, ref_u.size());
                        char what[96];
                        std::snprintf(what, sizeof(what), "shexp %s+%s v%d T=%d rep%d", qname(qg), qname(qu), v,
                                      nc, rep);
                        expect_bytes(ref.data(), got.data(), ref.size() * sizeof(block_q8_1), what);
                        expect_bytes(ref_g.data(), got_g.data(), ref_g.size() * 4, std::string(what) + " gate");
                        expect_bytes(ref_u.data(), got_u.data(), ref_u.size() * 4, std::string(what) + " up");
                    }
                }
            }
            g.free_all();
            u.free_all();
        }
    }
    /* Inside a graph, many launches back to back (graph replay must keep the counters consistent). */
    {
        DevMat g = make_mat(VEGA_QUANT_Q4_K, kNFf, 1u);
        DevMat u = make_mat(VEGA_QUANT_IQ4_XS, kNFf, 2u);
        legacy_shexp(g, u, x, yg, yu, hq0, 4, s);
        const auto ref = d2h(hq0, 4 * kNFf / 32);
        (void)time_graph_us(s, 7, 3, [&](int) {
            CHECK_VEGA(launch_mmvq_m10_shexp(m10_of(g, h), m10_of(u, h2), x, hq1, 4, s));
        });
        const auto got = d2h(hq1, ref.size());
        expect_bytes(ref.data(), got.data(), ref.size() * sizeof(block_q8_1), "shexp graph replay");
        g.free_all();
        u.free_all();
    }
    CHECK_HIP(hipFree(yg)); CHECK_HIP(hipFree(yu)); CHECK_HIP(hipFree(h)); CHECK_HIP(hipFree(h2));
    CHECK_HIP(hipFree(hq0)); CHECK_HIP(hipFree(hq1)); CHECK_HIP(hipFree(x));
}

void time_shexp(hipStream_t s) {
    std::printf("\n== shexp gate+up (640x2560 each) + SwiGLU->Q8_1: legacy (2-3 launches) vs M10 fused ==\n");
    std::printf("  %-14s T  %18s %18s %18s %18s\n", "gate+up", "legacy", "v1 hoist", "v2 kt", "v0 auto");
    const uint32_t combos[][2] = {
        {VEGA_QUANT_Q4_K, VEGA_QUANT_IQ4_XS}, {VEGA_QUANT_IQ4_XS, VEGA_QUANT_Q4_K},
        {VEGA_QUANT_Q4_K, VEGA_QUANT_Q4_K},   {VEGA_QUANT_Q5_K, VEGA_QUANT_Q5_K},
        {VEGA_QUANT_Q6_K, VEGA_QUANT_Q6_K},   {VEGA_QUANT_Q6_K, VEGA_QUANT_IQ4_XS},
        {VEGA_QUANT_IQ4_XS, VEGA_QUANT_Q6_K}, {VEGA_QUANT_Q4_K, VEGA_QUANT_Q5_K},
    };
    block_q8_1* x = make_x(8, kNIn, 5u, s);
    float* yg = dmalloc<float>(8 * kNFf);
    float* yu = dmalloc<float>(8 * kNFf);
    float* h = dmalloc<float>(8 * kNFf);
    auto* hq = dmalloc<block_q8_1>(8 * kNFf / 32);
    for (const auto& cb : combos) {
        const size_t set_bytes = static_cast<size_t>(kNFf) * kNb * (block_bytes(cb[0]) + block_bytes(cb[1]));
        const int nc_copies = copies_for(set_bytes);
        std::vector<DevMat> G, U;
        for (int i = 0; i < nc_copies; ++i) {
            G.push_back(make_mat(cb[0], kNFf, 800u + i));
            U.push_back(make_mat(cb[1], kNFf, 900u + i));
        }
        for (int nc : kTimeCols) {
            double us[1 + kNMultiTime];
            us[0] = time_graph_us(s, nc_copies, 20, [&](int i) {
                legacy_shexp(G[i % nc_copies], U[i % nc_copies], x, yg, yu, hq, nc, s);
            });
            for (int vi = 0; vi < kNMultiTime; ++vi) {
                const int v = kMultiTimeVariants[vi];
                us[1 + vi] = time_graph_us(s, nc_copies, 20, [&](int i) {
                    CHECK_VEGA(launch_mmvq_m10_shexp_impl(v, m10_of(G[i % nc_copies], yg),
                                                          m10_of(U[i % nc_copies], yu), x, hq, nc, s));
                });
            }
            char nm[32];
            std::snprintf(nm, sizeof(nm), "%s+%s", qname(cb[0]), qname(cb[1]));
            std::printf("  %-14s %d ", nm, nc);
            for (double u : us) std::printf(" %8.2f %6.0fGB/s", u, set_bytes / (u * 1e3));
            std::printf("\n");
        }
        for (auto& m : G) m.free_all();
        for (auto& m : U) m.free_all();
    }
    CHECK_HIP(hipFree(yg)); CHECK_HIP(hipFree(yu)); CHECK_HIP(hipFree(h)); CHECK_HIP(hipFree(hq));
    CHECK_HIP(hipFree(x));
}

/* ------------------------------------------------------------------------------------------------ combine */

struct SoaMat {
    VegaSoaQ80View view{};
    size_t bytes = 0;
    void free_all() {
        if (view.qs) {
            CHECK_HIP(hipFree(const_cast<int8_t*>(view.qs)));
            CHECK_HIP(hipFree(const_cast<uint16_t*>(view.d)));
        }
        view = VegaSoaQ80View{};
    }
};

SoaMat make_soa(int n_in, int n_out, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nblk = static_cast<size_t>(n_out) * (n_in / 32);
    std::vector<int8_t> qs(nblk * 32);
    std::vector<uint16_t> d(nblk);
    for (auto& q : qs) q = static_cast<int8_t>(rng());
    for (auto& v : d) v = rand_half(rng, 0.0002f, 0.002f, true);
    auto* dqs = dmalloc<int8_t>(qs.size());
    auto* dd = dmalloc<uint16_t>(d.size());
    h2d(dqs, qs);
    h2d(dd, d);
    SoaMat m;
    m.view = VegaSoaQ80View{dqs, dd, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out)};
    m.bytes = qs.size() + d.size() * 2;
    return m;
}

constexpr int kTopK = 10;
constexpr int kEmbd = 2560;

void parity_combine(hipStream_t s) {
    SoaMat m = make_soa(kNFf, kEmbd, 77u);
    block_q8_1* xq = make_x(kMaxCols, kNFf, 13u, s);
    std::mt19937 rng(5u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> e(static_cast<size_t>(kMaxCols) * kTopK * kEmbd), w(kMaxCols * kTopK), gt(kMaxCols);
    for (auto& v : e) v = nd(rng);
    for (auto& v : w) v = std::fabs(nd(rng)) * 0.1f;
    for (auto& v : gt) v = 3.0f * nd(rng);
    float* de = dmalloc<float>(e.size());
    float* dw = dmalloc<float>(w.size());
    float* dg = dmalloc<float>(gt.size());
    h2d(de, e);
    h2d(dw, w);
    h2d(dg, gt);
    float* d0 = dmalloc<float>(kMaxCols * kEmbd);
    float* d1 = dmalloc<float>(kMaxCols * kEmbd);
    for (int with_gate = 0; with_gate < 2; ++with_gate) {
        for (int nc : kParityCols) {
            const float* g = with_gate ? dg : nullptr;
            CHECK_VEGA(launch_mmvq_soa_q80_moe_combine(m.view, xq, de, dw, kTopK, g, d0, nc, s));
            CHECK_HIP(hipMemsetAsync(d1, 0xCD, sizeof(float) * kMaxCols * kEmbd, s));
            CHECK_VEGA(launch_mmvq_soa_q80_moe_combine_impl(1, m.view, xq, de, dw, kTopK, g, d1, nc, s));
            const auto r = d2h(d0, static_cast<size_t>(nc) * kEmbd);
            const auto gg = d2h(d1, r.size());
            char what[64];
            std::snprintf(what, sizeof(what), "combine gate=%d T=%d", with_gate, nc);
            expect_bytes(r.data(), gg.data(), r.size() * 4, what);
        }
    }
    CHECK_HIP(hipFree(de)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dg));
    CHECK_HIP(hipFree(d0)); CHECK_HIP(hipFree(d1)); CHECK_HIP(hipFree(xq));
    m.free_all();
}

void time_combine(hipStream_t s) {
    std::printf("\n== shexp down (SoA Q8_0 2560x640) + routed combine (top-10): legacy vs M10 ==\n");
    const SoaMat probe = SoaMat{};
    (void)probe;
    const size_t set_bytes = static_cast<size_t>(kEmbd) * (kNFf / 32) * 34;
    const int nc_copies = copies_for(set_bytes);
    std::vector<SoaMat> M;
    for (int i = 0; i < nc_copies; ++i) M.push_back(make_soa(kNFf, kEmbd, 1000u + i));
    block_q8_1* xq = make_x(8, kNFf, 15u, s);
    float* de = dmalloc<float>(static_cast<size_t>(8) * kTopK * kEmbd);
    CHECK_HIP(hipMemset(de, 0, sizeof(float) * 8 * kTopK * kEmbd));
    float* dw = dmalloc<float>(8 * kTopK);
    CHECK_HIP(hipMemset(dw, 0, sizeof(float) * 8 * kTopK));
    float* dg = dmalloc<float>(8);
    CHECK_HIP(hipMemset(dg, 0, sizeof(float) * 8));
    float* dst = dmalloc<float>(8 * kEmbd);
    for (int nc : kTimeCols) {
        double us[2];
        for (int v = 0; v < 2; ++v) {
            us[v] = time_graph_us(s, nc_copies, 20, [&](int i) {
                CHECK_VEGA(launch_mmvq_soa_q80_moe_combine_impl(v, M[i % nc_copies].view, xq, de, dw, kTopK, dg,
                                                                dst, nc, s));
            });
        }
        const double moved = set_bytes + static_cast<double>(nc) * kTopK * kEmbd * 4;
        std::printf("  down+combine T=%d  legacy %8.2f us (%5.0f GB/s)   m10 %8.2f us (%5.0f GB/s)\n", nc, us[0],
                    moved / (us[0] * 1e3), us[1], moved / (us[1] * 1e3));
    }
    for (auto& m : M) m.free_all();
    CHECK_HIP(hipFree(xq)); CHECK_HIP(hipFree(de)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dg));
    CHECK_HIP(hipFree(dst));
}

/* ------------------------------------------------------------------------------------------------ soa */

void parity_soa(hipStream_t s) {
    for (int n_out : {2560, 2552}) {
        SoaMat m = make_soa(6144, n_out, 91u);
        block_q8_1* xq = make_x(kMaxCols, 6144, 17u, s);
        float* y0 = dmalloc<float>(kMaxCols * n_out);
        float* y1 = dmalloc<float>(kMaxCols * n_out);
        for (int nc : kParityCols) {
            CHECK_VEGA(launch_mmvq_soa_q80(m.view, xq, y0, nc, s));
            const auto r = d2h(y0, static_cast<size_t>(nc) * n_out);
            for (int v : {0, 1, 2}) {
                CHECK_HIP(hipMemsetAsync(y1, 0xCD, sizeof(float) * kMaxCols * n_out, s));
                CHECK_VEGA(launch_mmvq_soa_q80_impl(v, m.view, xq, y1, nc, s));
                const auto g = d2h(y1, r.size());
                char what[64];
                std::snprintf(what, sizeof(what), "soa n_out=%d v%d T=%d", n_out, v, nc);
                expect_bytes(r.data(), g.data(), r.size() * 4, what);
            }
        }
        CHECK_HIP(hipFree(y0)); CHECK_HIP(hipFree(y1)); CHECK_HIP(hipFree(xq));
        m.free_all();
    }
}

void time_soa(hipStream_t s) {
    std::printf("\n== SoA Q8_0 2560x6144 (ssm_out / attn_output): legacy vs M10 variants (us / GB/s) ==\n");
    std::printf("     T  %16s %16s %16s %16s\n", "legacy", "v1 pf2/256", "v2 pf4/256", "v0 auto");
    const size_t set_bytes = static_cast<size_t>(2560) * 192 * 34;
    const int nc_copies = copies_for(set_bytes);
    std::vector<SoaMat> M;
    for (int i = 0; i < nc_copies; ++i) M.push_back(make_soa(6144, 2560, 2000u + i));
    block_q8_1* xq = make_x(8, 6144, 19u, s);
    float* y = dmalloc<float>(8 * 2560);
    for (int nc : kTimeCols) {
        std::printf("     %d ", nc);
        for (int v : {-1, 1, 2, 0}) {
            const double us = time_graph_us(s, nc_copies, 10, [&](int i) {
                CHECK_VEGA(launch_mmvq_soa_q80_impl(v, M[i % nc_copies].view, xq, y, nc, s));
            });
            std::printf(" %7.2f %5.0fGB/s", us, set_bytes / (us * 1e3));
        }
        std::printf("\n");
    }
    for (auto& m : M) m.free_all();
    CHECK_HIP(hipFree(xq)); CHECK_HIP(hipFree(y));
}

} /* namespace */

int main(int argc, char** argv) {
    bool parity_only = false;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--parity-only") parity_only = true;
        else if (a.rfind("--only=", 0) == 0) only = a.substr(7);
    }
    CHECK_HIP(hipSetDevice(0));
    hipStream_t s;
    CHECK_HIP(hipStreamCreate(&s));
    auto want = [&](const char* n) { return only.empty() || only.find(n) != std::string::npos; };
    if (want("multi")) parity_multi(s);
    if (want("shexp")) parity_shexp(s);
    if (want("combine")) parity_combine(s);
    if (want("soa")) parity_soa(s);
    std::printf("bench_mmvq_decode: %d parity checks, %d failure(s)\n", g_checks, g_failures);
    if (!parity_only && g_failures == 0) {
        if (want("shexp")) time_shexp(s);
        if (want("combine")) time_combine(s);
        if (want("multi")) time_multi_pairs(s);
        if (want("qkv")) time_multi_qkv(s);
        if (want("soa")) time_soa(s);
    }
    CHECK_HIP(hipStreamDestroy(s));
    if (g_failures != 0) {
        std::fprintf(stderr, "bench_mmvq_decode: %d parity failure(s)\n", g_failures);
        return 1;
    }
    std::printf("bench_mmvq_decode: all M10 parity checks passed (0 bit diffs)\n");
    return 0;
}
