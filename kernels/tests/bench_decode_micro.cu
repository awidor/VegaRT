/*
 * VegaRT M9 decode micro-kernels: bitwise parity (every M9 variant vs the legacy kernel) + MI50 timing.
 *
 *   router  - `launch_router_top10_and_group_impl` 0 (legacy) vs 1 (DPP sorted heads), T = 1..16, random /
 *             heavily tied / all-tied / -inf / NaN logits; ids, weights and grouping plan (entries inside one
 *             expert group compared as a set: they are scattered with LDS atomics).
 *   gdn_ab  - `launch_gdn_ab_batch_impl` 0 (legacy) vs token-parallel, T = 1..16.
 *   gdn_rec - `launch_gdn_rec_multiseq_impl` 0 (legacy) vs 4 (dec<4>) vs 8 (bf_8x8), WriteOut on/off,
 *             T = 1..16 over 1-3 sequences (state AND `oc_all`).
 *   df2     - `launch_df2_conv2_resid_norm_quant_xsum_impl` 0 vs 1 (unrolled), bs = 1..2 (h, xn, xq, xd, xsum).
 *   q6k     - `launch_mmvq_planar_q6k_impl` tiled sw16<8> vs M9 dispatch (512-thread fullk<8>), 5..8 columns,
 *             indexed + dense.
 *   sync    - launch -> return of a 200 us kernel: `hipStreamSynchronize` vs `hipEventQuery` spin vs
 *             `hipEventSynchronize` (see `bench_host_sync` for the split into launch and completion latency).
 *
 *   bench_decode_micro               parity + timing table
 *   bench_decode_micro --parity-only parity only (ctest)
 *
 * Timing numbers are only meaningful on an otherwise idle GPU (stop the live service first). Weights / states
 * rotate over several copies so every timed call streams cold HBM like the production decode graph.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <utility>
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

int g_failures = 0;

void fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
}

template <class T>
T* dmalloc(size_t n) {
    T* p = nullptr;
    CHECK_HIP(hipMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}

template <class T>
void h2d(T* d, const std::vector<T>& h) {
    CHECK_HIP(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    CHECK_HIP(hipDeviceSynchronize()); /* H2D from pageable memory may still be in flight on return */
}

template <class T>
std::vector<T> d2h(const T* d, size_t n) {
    std::vector<T> h(n);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

bool bytes_eq(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

/* Time `reps` launches captured in one HIP graph (production decode runs inside graphs). Returns us/launch. */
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
    CHECK_HIP(hipEventRecord(e0, s));
    for (int it = 0; it < iters; ++it) CHECK_HIP(hipGraphLaunch(ge, s));
    CHECK_HIP(hipEventRecord(e1, s));
    CHECK_HIP(hipEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipGraphExecDestroy(ge));
    CHECK_HIP(hipGraphDestroy(g));
    return 1000.0 * static_cast<double>(ms) / static_cast<double>(reps * iters);
}

/* ------------------------------------------------------------------------------------------------ router */

bool group_entries_eq(const std::vector<int32_t>& gs, size_t ng, const std::vector<int32_t>& et_a,
                      const std::vector<int32_t>& ed_a, const std::vector<int32_t>& et_b,
                      const std::vector<int32_t>& ed_b) {
    if (et_a.size() != et_b.size() || ed_a.size() != ed_b.size()) return false;
    for (size_t g = 0; g < ng; ++g) {
        const size_t lo = static_cast<size_t>(std::max(0, gs[g]));
        const size_t hi = std::min(static_cast<size_t>(std::max(0, gs[g + 1])), et_a.size());
        std::vector<std::pair<int32_t, int32_t>> a, b;
        for (size_t i = lo; i < hi; ++i) {
            a.emplace_back(ed_a[i], et_a[i]);
            b.emplace_back(ed_b[i], et_b[i]);
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a != b) return false;
    }
    return true;
}

void bench_router(hipStream_t s, bool timing) {
    constexpr int kTopK = 10;
    constexpr int kMaxT = 16;
    std::mt19937 rng(1234);
    for (int n_exp : {512, 256}) {
        std::vector<uint64_t> h_ptrs(n_exp);
        for (int e = 0; e < n_exp; ++e) h_ptrs[e] = 0x1000ull * static_cast<uint64_t>(e + 1);
        uint64_t* d_ptrs = dmalloc<uint64_t>(n_exp);
        h2d(d_ptrs, h_ptrs);
        float* d_logits = dmalloc<float>(kMaxT * n_exp);
        const size_t n_ent = static_cast<size_t>(kMaxT) * kTopK;
        int32_t* d_ids[2];
        float* d_w[2];
        uint64_t* d_gp[2];
        int32_t* d_gs[2];
        int32_t* d_ng[2];
        int32_t* d_et[2];
        int32_t* d_ed[2];
        for (int v = 0; v < 2; ++v) {
            d_ids[v] = dmalloc<int32_t>(n_ent);
            d_w[v] = dmalloc<float>(n_ent);
            d_gp[v] = dmalloc<uint64_t>(n_ent + 1);
            d_gs[v] = dmalloc<int32_t>(n_ent + 1);
            d_ng[v] = dmalloc<int32_t>(1);
            d_et[v] = dmalloc<int32_t>(n_ent);
            d_ed[v] = dmalloc<int32_t>(n_ent);
        }
        const char* kinds[] = {"random", "tied-0.5", "all-equal", "neg-inf", "nan-row", "tiny-spread"};
        for (int kind = 0; kind < 6; ++kind) {
            std::vector<float> h(kMaxT * n_exp);
            std::normal_distribution<float> nd(0.0f, 2.0f);
            for (int t = 0; t < kMaxT; ++t) {
                for (int e = 0; e < n_exp; ++e) {
                    float v = nd(rng);
                    if (kind == 1) v = std::round(v * 2.0f) * 0.5f;
                    if (kind == 2) v = 0.25f;
                    if (kind == 3) v = (e % 7 == 0) ? v : -INFINITY;
                    if (kind == 4) v = (t == 1 && e == 3) ? std::numeric_limits<float>::quiet_NaN() : v;
                    if (kind == 5) v = 1.0f + static_cast<float>((e * 7) % 5) * 1e-7f;
                    h[static_cast<size_t>(t) * n_exp + e] = v;
                }
            }
            h2d(d_logits, h);
            for (int T = 1; T <= kMaxT; ++T) {
                const size_t ne = static_cast<size_t>(T) * kTopK;
                for (int v = 0; v < 2; ++v) {
                    CHECK_HIP(hipMemsetAsync(d_ids[v], 0xAB, n_ent * 4, s));
                    CHECK_HIP(hipMemsetAsync(d_w[v], 0xAB, n_ent * 4, s));
                    CHECK_HIP(hipMemsetAsync(d_gp[v], 0xAB, (n_ent + 1) * 8, s));
                    CHECK_HIP(hipMemsetAsync(d_gs[v], 0xAB, (n_ent + 1) * 4, s));
                    CHECK_HIP(hipMemsetAsync(d_et[v], 0xAB, n_ent * 4, s));
                    CHECK_HIP(hipMemsetAsync(d_ed[v], 0xAB, n_ent * 4, s));
                    CHECK_VEGA(vegart::kernels::launch_router_top10_and_group_impl(
                        v, d_logits, T, n_exp, kTopK, d_ptrs, d_ids[v], d_w[v], d_gp[v], d_gs[v], d_ng[v],
                        d_et[v], d_ed[v], s));
                }
                CHECK_HIP(hipStreamSynchronize(s));
                const auto ng0 = d2h(d_ng[0], 1);
                const size_t ng = static_cast<size_t>(std::max(0, ng0[0]));
                const auto ids0 = d2h(d_ids[0], ne);
                const auto w0 = d2h(d_w[0], ne);
                const auto gp0 = d2h(d_gp[0], ng);
                const auto gs0 = d2h(d_gs[0], ng + 1);
                const int n_used = (ng > 0) ? std::max(0, d2h(d_gs[0], ng + 1)[ng]) : 0;
                const auto et0 = d2h(d_et[0], static_cast<size_t>(n_used));
                const auto ed0 = d2h(d_ed[0], static_cast<size_t>(n_used));
                for (int v = 1; v < 2; ++v) {
                    bool ok = d2h(d_ng[v], 1)[0] == ng0[0];
                    ok = ok && bytes_eq(d2h(d_ids[v], ne).data(), ids0.data(), ne * 4);
                    ok = ok && bytes_eq(d2h(d_w[v], ne).data(), w0.data(), ne * 4);
                    ok = ok && bytes_eq(d2h(d_gp[v], ng).data(), gp0.data(), ng * 8);
                    ok = ok && bytes_eq(d2h(d_gs[v], ng + 1).data(), gs0.data(), (ng + 1) * 4);
                    /* Entries inside one expert group are scattered with LDS atomics (pre-existing, order-free
                     * for the consumers), so compare each group as a sorted set of (dst, tok) pairs. */
                    ok = ok && group_entries_eq(gs0, ng, et0, ed0, d2h(d_et[v], n_used), d2h(d_ed[v], n_used));
                    if (!ok) {
                        char msg[160];
                        std::snprintf(msg, sizeof(msg), "router impl %d != legacy (n_exp=%d kind=%s T=%d)", v, n_exp,
                                      kinds[kind], T);
                        fail(msg);
                    }
                }
            }
        }
        std::printf("[parity] router impl 1 vs legacy: n_exp=%d, 6 logit kinds x T=1..16 checked\n", n_exp);
        if (timing && n_exp == 512) {
            std::vector<float> h(kMaxT * n_exp);
            std::normal_distribution<float> nd(0.0f, 2.0f);
            for (auto& x : h) x = nd(rng);
            h2d(d_logits, h);
            std::printf("  router (us/call, graph of 48)   T:   legacy    v1(dpp)\n");
            for (int T : {1, 2, 4, 8}) {
                double us[2];
                for (int v = 0; v < 2; ++v) {
                    us[v] = time_graph_us(s, 48, 50, [&](int) {
                        CHECK_VEGA(vegart::kernels::launch_router_top10_and_group_impl(
                            v, d_logits, T, n_exp, kTopK, d_ptrs, d_ids[v], d_w[v], d_gp[v], d_gs[v], d_ng[v],
                            d_et[v], d_ed[v], s));
                    });
                }
                std::printf("  router                         %2d: %8.2f  %8.2f\n", T, us[0], us[1]);
            }
        }
        for (int v = 0; v < 2; ++v) {
            CHECK_HIP(hipFree(d_ids[v])); CHECK_HIP(hipFree(d_w[v])); CHECK_HIP(hipFree(d_gp[v]));
            CHECK_HIP(hipFree(d_gs[v])); CHECK_HIP(hipFree(d_ng[v])); CHECK_HIP(hipFree(d_et[v]));
            CHECK_HIP(hipFree(d_ed[v]));
        }
        CHECK_HIP(hipFree(d_logits));
        CHECK_HIP(hipFree(d_ptrs));
    }
}

/* ------------------------------------------------------------------------------------------------ gdn ab */

void bench_gdn_ab(hipStream_t s, bool timing) {
    constexpr int kEmbd = 2560, kHv = 48, kMaxT = 16, kCopies = 32;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx(kMaxT * kEmbd), hdt(kHv), hsa(kHv);
    for (auto& v : hx) v = nd(rng);
    for (int i = 0; i < kHv; ++i) { hdt[i] = 0.3f * nd(rng); hsa[i] = -std::fabs(nd(rng)); }
    const size_t wsz = static_cast<size_t>(kHv) * kEmbd;
    std::vector<uint16_t> hw(2 * wsz * kCopies);
    for (auto& w : hw) w = vegart::bf16_from_f32(0.05f * nd(rng));
    float* dx = dmalloc<float>(hx.size());
    float* ddt = dmalloc<float>(kHv);
    float* dsa = dmalloc<float>(kHv);
    uint16_t* dw = dmalloc<uint16_t>(hw.size());
    h2d(dx, hx); h2d(ddt, hdt); h2d(dsa, hsa); h2d(dw, hw);
    float* dg[2] = {dmalloc<float>(kMaxT * kHv), dmalloc<float>(kMaxT * kHv)};
    float* db[2] = {dmalloc<float>(kMaxT * kHv), dmalloc<float>(kMaxT * kHv)};
    for (int T = 1; T <= kMaxT; ++T) {
        for (int v = 0; v < 2; ++v) {
            CHECK_VEGA(vegart::kernels::launch_gdn_ab_batch_impl(v == 0 ? 0 : 16, dx, dw, dw + wsz, ddt, dsa, dg[v],
                                                                 db[v], kEmbd, kHv, T, s));
        }
        CHECK_HIP(hipStreamSynchronize(s));
        const size_t n = static_cast<size_t>(T) * kHv;
        if (!bytes_eq(d2h(dg[0], n).data(), d2h(dg[1], n).data(), n * 4) ||
            !bytes_eq(d2h(db[0], n).data(), d2h(db[1], n).data(), n * 4)) {
            char msg[96];
            std::snprintf(msg, sizeof(msg), "gdn_ab token-parallel != legacy at T=%d", T);
            fail(msg);
        }
    }
    std::printf("[parity] gdn_ab token-parallel vs legacy: T=1..16 checked\n");
    if (timing) {
        std::printf("  gdn_ab (us/call, 32 cold weight copies)  T:   legacy    tok\n");
        for (int T : {1, 2, 4, 8}) {
            double us[2];
            for (int v = 0; v < 2; ++v) {
                us[v] = time_graph_us(s, 64, 30, [&](int i) {
                    const uint16_t* w = dw + static_cast<size_t>(i % kCopies) * 2 * wsz;
                    CHECK_VEGA(vegart::kernels::launch_gdn_ab_batch_impl(v == 0 ? 0 : 16, dx, w, w + wsz, ddt, dsa,
                                                                         dg[v], db[v], kEmbd, kHv, T, s));
                });
            }
            std::printf("  gdn_ab                                  %2d: %8.2f  %8.2f\n", T, us[0], us[1]);
        }
    }
    for (int v = 0; v < 2; ++v) { CHECK_HIP(hipFree(dg[v])); CHECK_HIP(hipFree(db[v])); }
    CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dsa)); CHECK_HIP(hipFree(ddt)); CHECK_HIP(hipFree(dx));
}

/* ------------------------------------------------------------------------------------------------ gdn rec */

void bench_gdn_rec(hipStream_t s, bool timing) {
    using namespace vegart;
    constexpr int kLayers = 16; /* rotate over 16 cold layer states (52 MB) */
    constexpr int kMaxTok = 24;
    const size_t stage_bytes = static_cast<size_t>(kLayers) * kGdnBytesPerLayer;
    constexpr int kSlots = 3;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.05f, 0.95f);
    const size_t st_floats = stage_bytes / 4 * kSlots;
    std::vector<float> h_state(st_floats);
    for (auto& v : h_state) v = 0.2f * nd(rng);
    std::vector<float> h_h(static_cast<size_t>(kMaxTok) * kGdnConvChannels);
    for (auto& v : h_h) v = 0.3f * nd(rng);
    std::vector<float> h_g(static_cast<size_t>(kMaxTok) * kGdnHV), h_b(static_cast<size_t>(kMaxTok) * kGdnHV);
    for (auto& v : h_g) v = -std::fabs(0.5f * nd(rng));
    for (auto& v : h_b) v = ud(rng);
    uint8_t* d_state0 = dmalloc<uint8_t>(stage_bytes * kSlots);
    uint8_t* d_state = dmalloc<uint8_t>(stage_bytes * kSlots);
    CHECK_HIP(hipMemcpy(d_state0, h_state.data(), stage_bytes * kSlots, hipMemcpyHostToDevice));
    CHECK_HIP(hipDeviceSynchronize());
    float* d_h = dmalloc<float>(h_h.size());
    float* d_g = dmalloc<float>(h_g.size());
    float* d_b = dmalloc<float>(h_b.size());
    h2d(d_h, h_h); h2d(d_g, h_g); h2d(d_b, h_b);
    float* d_o = dmalloc<float>(static_cast<size_t>(kMaxTok) * kGdnValueDim);
    uint32_t* d_off = dmalloc<uint32_t>(4);
    uint16_t* d_slots = dmalloc<uint16_t>(3);
    const std::vector<uint16_t> h_slots = {2, 0, 1};
    h2d(d_slots, h_slots);

    struct Case { std::vector<uint32_t> off; };
    std::vector<Case> cases;
    for (uint32_t T = 1; T <= 16; ++T) cases.push_back({{0u, T}});
    cases.push_back({{0u, 4u, 8u}});
    cases.push_back({{0u, 3u, 3u, 11u}});
    cases.push_back({{0u, 9u, 17u, 24u}});
    const int impls[] = {0, 4, 8};
    for (const auto& c : cases) {
        const uint32_t ns = static_cast<uint32_t>(c.off.size() - 1);
        const uint32_t ntok = c.off.back();
        h2d(d_off, c.off);
        for (int wo = 1; wo >= 0; --wo) {
            std::vector<uint8_t> ref_state;
            std::vector<float> ref_o;
            for (int impl : impls) {
                if (impl == 8 && wo == 0) continue;
                CHECK_HIP(hipMemcpyAsync(d_state, d_state0, stage_bytes * kSlots, hipMemcpyDeviceToDevice, s));
                CHECK_HIP(hipMemsetAsync(d_o, 0, static_cast<size_t>(kMaxTok) * kGdnValueDim * 4, s));
                CHECK_VEGA(vegart::kernels::launch_gdn_rec_multiseq_impl(
                    impl, wo != 0, d_state, stage_bytes, 5u, ns, d_off, d_slots, d_h, d_g, d_b,
                    wo ? d_o : nullptr, s));
                CHECK_HIP(hipStreamSynchronize(s));
                auto st = d2h(d_state, stage_bytes * kSlots);
                auto o = d2h(d_o, static_cast<size_t>(ntok) * kGdnValueDim);
                if (impl == 0) {
                    ref_state = std::move(st);
                    ref_o = std::move(o);
                } else if (ref_state != st || !bytes_eq(ref_o.data(), o.data(), ref_o.size() * 4)) {
                    char msg[128];
                    std::snprintf(msg, sizeof(msg), "gdn_rec impl %d != legacy (ns=%u ntok=%u write_out=%d)", impl,
                                  ns, ntok, wo);
                    fail(msg);
                }
            }
        }
    }
    std::printf("[parity] gdn_rec impl 4 (dec<4>) / 8 (bf8x8) vs legacy: T=1..16 + 3 multi-seq cases, state + oc_all\n");
    if (timing) {
        CHECK_HIP(hipMemcpyAsync(d_state, d_state0, stage_bytes * kSlots, hipMemcpyDeviceToDevice, s));
        CHECK_HIP(hipStreamSynchronize(s));
        std::printf("  gdn_rec (us/call, 16 cold layers) nsxT:   legacy    dec4   bf8x8 | replay: legacy   dec4\n");
        const std::pair<uint32_t, uint32_t> runs[] = {{1u, 1u}, {1u, 2u}, {1u, 3u}, {1u, 4u},
                                                      {1u, 8u}, {2u, 1u}, {2u, 4u}};
        for (const auto& run : runs) {
            const uint32_t ns = run.first;
            const uint32_t T = run.second;
            std::vector<uint32_t> off = {0u};
            for (uint32_t q = 0; q < ns; ++q) off.push_back(off.back() + T);
            h2d(d_off, off);
            double us[3], ur[2] = {0.0, 0.0};
            for (int k = 0; k < 3; ++k) {
                us[k] = time_graph_us(s, 32, 20, [&](int i) {
                    CHECK_VEGA(vegart::kernels::launch_gdn_rec_multiseq_impl(
                        impls[k], true, d_state, stage_bytes, static_cast<uint32_t>(i % kLayers), ns, d_off, d_slots,
                        d_h, d_g, d_b, d_o, s));
                });
            }
            if (ns == 1) {
                const int rimpl[2] = {0, 4};
                for (int k = 0; k < 2; ++k) {
                    ur[k] = time_graph_us(s, 32, 20, [&](int i) {
                        CHECK_VEGA(vegart::kernels::launch_gdn_rec_multiseq_impl(
                            rimpl[k], false, d_state, stage_bytes, static_cast<uint32_t>(i % kLayers), 1u, d_off,
                            d_slots, d_h, d_g, d_b, nullptr, s));
                    });
                }
            }
            std::printf("  gdn_rec                       %ux%-2u: %8.2f %7.2f %7.2f |         %7.2f %6.2f\n", ns, T,
                        us[0], us[1], us[2], ur[0], ur[1]);
        }
    }
    CHECK_HIP(hipFree(d_slots)); CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_o));
    CHECK_HIP(hipFree(d_b)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_h));
    CHECK_HIP(hipFree(d_state)); CHECK_HIP(hipFree(d_state0));
}

/* ------------------------------------------------------------------------------------------------ df2 conv2 */

void bench_df2_conv2(hipStream_t s, bool timing) {
    constexpr int kH = 2560, kRows = 8, kGroup = 16, kDynStride = 640, kDynOff = 320, kMaxBs = 2;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t nrow = static_cast<size_t>(kRows) * kMaxBs;
    std::vector<float> hx(nrow * kH), hdyn(nrow * kDynStride), hconv(2 * kH), hh(nrow * kH), hnw(kH);
    for (auto& v : hx) v = nd(rng);
    for (auto& v : hdyn) v = 0.2f * nd(rng);
    for (auto& v : hconv) v = 0.3f * nd(rng);
    for (auto& v : hh) v = nd(rng);
    for (auto& v : hnw) v = 1.0f + 0.1f * nd(rng);
    hh[17] = 0.0f;
    float* dx = dmalloc<float>(hx.size());
    float* ddyn = dmalloc<float>(hdyn.size());
    float* dconv = dmalloc<float>(hconv.size());
    float* dh = dmalloc<float>(hh.size());
    float* dnw = dmalloc<float>(hnw.size());
    h2d(dx, hx); h2d(ddyn, hdyn); h2d(dconv, hconv); h2d(dnw, hnw);
    float* dxn = dmalloc<float>(nrow * kH);
    int8_t* dxq = dmalloc<int8_t>(nrow * kH);
    float* dxd = dmalloc<float>(nrow * kH / 32);
    int16_t* dxs = dmalloc<int16_t>(nrow * kH / 32);
    for (int bs = 1; bs <= kMaxBs; ++bs) {
        for (int with_norm = 0; with_norm < 2; ++with_norm) {
            std::vector<float> rh, rxn, rxd;
            std::vector<int8_t> rxq;
            std::vector<int16_t> rxs;
            for (int impl : {0, 1}) {
                h2d(dh, hh);
                CHECK_VEGA(vegart::kernels::launch_df2_conv2_resid_norm_quant_xsum_impl(
                    impl, dx, ddyn, kDynStride, kDynOff, dconv, dh, with_norm ? dnw : nullptr, dxn, dxq, dxd, dxs,
                    kRows, kH, kGroup, 1e-6f, bs, s));
                CHECK_HIP(hipStreamSynchronize(s));
                const size_t n = static_cast<size_t>(bs) * kRows * kH;
                auto h = d2h(dh, n);
                auto xn = d2h(dxn, n);
                auto xq = d2h(dxq, n);
                auto xd = d2h(dxd, n / 32);
                auto xs = d2h(dxs, n / 32);
                if (impl == 0) {
                    rh = h; rxn = xn; rxq = xq; rxd = xd; rxs = xs;
                } else if (!bytes_eq(h.data(), rh.data(), n * 4) || !bytes_eq(xn.data(), rxn.data(), n * 4) ||
                           xq != rxq || !bytes_eq(xd.data(), rxd.data(), xd.size() * 4) || xs != rxs) {
                    char msg[96];
                    std::snprintf(msg, sizeof(msg), "df2 conv2_resid unrolled != legacy (bs=%d norm=%d)", bs,
                                  with_norm);
                    fail(msg);
                }
            }
        }
    }
    std::printf("[parity] df2 conv2_resid_norm_quant_xsum unrolled vs legacy: bs=1..2 x norm on/off\n");
    if (timing) {
        h2d(dh, hh);
        double us[2];
        for (int impl : {0, 1}) {
            us[impl] = time_graph_us(s, 18, 50, [&](int) {
                CHECK_VEGA(vegart::kernels::launch_df2_conv2_resid_norm_quant_xsum_impl(
                    impl, dx, ddyn, kDynStride, kDynOff, dconv, dh, dnw, dxn, dxq, dxd, dxs, kRows, kH, kGroup,
                    1e-6f, 1, s));
            });
        }
        std::printf("  df2 conv2_resid (us/call, bs=1):  legacy %7.2f   unrolled %7.2f\n", us[0], us[1]);
    }
    CHECK_HIP(hipFree(dxs)); CHECK_HIP(hipFree(dxd)); CHECK_HIP(hipFree(dxq)); CHECK_HIP(hipFree(dxn));
    CHECK_HIP(hipFree(dnw)); CHECK_HIP(hipFree(dh)); CHECK_HIP(hipFree(dconv)); CHECK_HIP(hipFree(ddyn));
    CHECK_HIP(hipFree(dx));
}

/* ------------------------------------------------------------------------------------------------ q6k */

void bench_q6k(hipStream_t s, bool timing) {
    constexpr uint32_t kIn = 2560;
    constexpr uint32_t kVocab = 248320;
    constexpr int kIdx = 106000;
    const uint32_t nb = kIn / 256;
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> ub(0, 255);
    const size_t n_sb = static_cast<size_t>(kVocab) * nb;
    std::vector<uint8_t> h_ql(n_sb * 128), h_qh(n_sb * 64);
    std::vector<int8_t> h_sc(n_sb * 16);
    std::vector<uint16_t> h_d(n_sb);
    for (auto& v : h_ql) v = static_cast<uint8_t>(ub(rng));
    for (auto& v : h_qh) v = static_cast<uint8_t>(ub(rng));
    for (auto& v : h_sc) v = static_cast<int8_t>(ub(rng) - 128);
    std::uniform_real_distribution<float> ud(1e-4f, 2e-3f);
    for (auto& v : h_d) v = vegart::f16_from_f32(ud(rng));
    uint8_t* d_ql = dmalloc<uint8_t>(h_ql.size());
    uint8_t* d_qh = dmalloc<uint8_t>(h_qh.size());
    int8_t* d_sc = dmalloc<int8_t>(h_sc.size());
    uint16_t* d_d = dmalloc<uint16_t>(h_d.size());
    h2d(d_ql, h_ql); h2d(d_qh, h_qh); h2d(d_sc, h_sc); h2d(d_d, h_d);
    VegaPlanarQ6KView view{};
    view.ql = reinterpret_cast<const int32_t*>(d_ql);
    view.qh = reinterpret_cast<const int32_t*>(d_qh);
    view.scales = d_sc;
    view.d = d_d;
    view.n_in = kIn;
    view.n_out = kVocab;
    std::vector<int32_t> h_idx(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) h_idx[i] = static_cast<int32_t>(i);
    std::shuffle(h_idx.begin(), h_idx.end(), rng);
    h_idx.resize(kIdx);
    std::sort(h_idx.begin(), h_idx.end());
    int32_t* d_idx = dmalloc<int32_t>(kIdx);
    h2d(d_idx, h_idx);
    constexpr int kMaxCols = 8;
    std::vector<block_q8_1> h_x(static_cast<size_t>(kMaxCols) * (kIn / 32));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& b : h_x) {
        for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(ub(rng) - 128);
        const uint16_t dh = vegart::f16_from_f32(ud(rng) * 10.0f);
        const uint16_t sh = vegart::f16_from_f32(nd(rng));
        uint32_t packed = static_cast<uint32_t>(dh) | (static_cast<uint32_t>(sh) << 16);
        std::memcpy(&b.ds, &packed, 4);
    }
    block_q8_1* d_x = dmalloc<block_q8_1>(h_x.size());
    h2d(d_x, h_x);
    float* d_y[2];
    for (int v = 0; v < 2; ++v) d_y[v] = dmalloc<float>(static_cast<size_t>(kMaxCols) * kVocab);
    struct Shape { const char* name; uint32_t n_out; bool indexed; };
    const Shape shapes[] = {{"draft-head idx", kVocab, true}, {"lm-head dense", kVocab, false},
                            {"gdn-qkv dense", 10240, false}, {"shexp dense", 1024, false}};
    for (const auto& sh : shapes) {
        VegaPlanarQ6KView vv = view;
        vv.n_out = sh.n_out;
        const int n_eff = sh.indexed ? kIdx : static_cast<int>(sh.n_out);
        for (int nc = 5; nc <= 8; ++nc) {
            for (int v = 0; v < 2; ++v) {
                CHECK_VEGA(vegart::kernels::launch_mmvq_planar_q6k_impl(v != 0, vv, d_x, d_y[v], nc,
                                                                        sh.indexed ? d_idx : nullptr, n_eff, s));
            }
            CHECK_HIP(hipStreamSynchronize(s));
            const size_t n = static_cast<size_t>(nc) * n_eff;
            if (!bytes_eq(d2h(d_y[1], n).data(), d2h(d_y[0], n).data(), n * 4)) {
                char msg[128];
                std::snprintf(msg, sizeof(msg), "q6k fullk<8> != legacy (%s, ncols=%d)", sh.name, nc);
                fail(msg);
            }
        }
    }
    std::printf("[parity] planar q6k fullk<8> (512 thr) vs tiled sw16<8>: 4 shapes x ncols 5..8\n");
    if (timing) {
        std::printf("  planar q6k (us/call)                ncols:   legacy    M9\n");
        for (const auto& sh : shapes) {
            VegaPlanarQ6KView vv = view;
            vv.n_out = sh.n_out;
            const int n_eff = sh.indexed ? kIdx : static_cast<int>(sh.n_out);
            for (int nc = 5; nc <= 8; ++nc) {
                double us[2];
                for (int v = 0; v < 2; ++v) {
                    us[v] = time_graph_us(s, 4, 20, [&](int) {
                        CHECK_VEGA(vegart::kernels::launch_mmvq_planar_q6k_impl(
                            v != 0, vv, d_x, d_y[v], nc, sh.indexed ? d_idx : nullptr, n_eff, s));
                    });
                }
                std::printf("  q6k %-16s                  %d: %8.2f  %8.2f\n", sh.name, nc, us[0], us[1]);
            }
        }
    }
    for (int v = 0; v < 2; ++v) CHECK_HIP(hipFree(d_y[v]));
    CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_idx)); CHECK_HIP(hipFree(d_d)); CHECK_HIP(hipFree(d_sc));
    CHECK_HIP(hipFree(d_qh)); CHECK_HIP(hipFree(d_ql));
}

/* ------------------------------------------------------------------------------------------------ sync */

__global__ void spin_kernel(uint64_t cycles) {
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    while (__builtin_amdgcn_s_memrealtime() - t0 < cycles) {
        __builtin_amdgcn_s_sleep(1);
    }
}

void bench_sync(hipStream_t s) {
    /* s_memrealtime ticks at 25 MHz on these MI50s -> 5,000 ticks = 200 us. (M9 assumed 100 MHz, so its
     * "200 us" kernel ran 800 us and the ~810 us it reported was the kernel itself; `bench_host_sync` splits
     * the round trip: ~5 us launch -> start, 4-10 us completion -> host return, for every wait method.) */
    constexpr uint64_t kTicks = 5000;
    hipEvent_t ev;
    CHECK_HIP(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    auto now = [] { return std::chrono::steady_clock::now(); };
    std::vector<double> t_sync, t_spin, t_evsync;
    for (int i = 0; i < 200; ++i) {
        const auto a = now();
        hipLaunchKernelGGL(spin_kernel, dim3(1), dim3(64), 0, s, kTicks);
        CHECK_HIP(hipStreamSynchronize(s));
        t_sync.push_back(std::chrono::duration<double, std::micro>(now() - a).count());

        const auto b = now();
        hipLaunchKernelGGL(spin_kernel, dim3(1), dim3(64), 0, s, kTicks);
        CHECK_HIP(hipEventRecord(ev, s));
        while (hipEventQuery(ev) == hipErrorNotReady) {
        }
        t_spin.push_back(std::chrono::duration<double, std::micro>(now() - b).count());

        const auto c = now();
        hipLaunchKernelGGL(spin_kernel, dim3(1), dim3(64), 0, s, kTicks);
        CHECK_HIP(hipEventRecord(ev, s));
        CHECK_HIP(hipEventSynchronize(ev));
        t_evsync.push_back(std::chrono::duration<double, std::micro>(now() - c).count());
    }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto p90 = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() * 9 / 10];
    };
    std::printf("  sync wake-up after a 200 us kernel (launch -> return, median / p90 us):\n");
    std::printf("    hipStreamSynchronize %8.1f / %8.1f\n", med(t_sync), p90(t_sync));
    std::printf("    hipEventSynchronize  %8.1f / %8.1f\n", med(t_evsync), p90(t_evsync));
    std::printf("    hipEventQuery spin   %8.1f / %8.1f\n", med(t_spin), p90(t_spin));
    CHECK_HIP(hipEventDestroy(ev));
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
    const bool timing = !parity_only;
    CHECK_HIP(hipSetDevice(0));
    hipStream_t s;
    /* Blocking stream: ordered with the null-stream hipMemcpy/hipMemset helpers (a non-blocking stream races
     * with them: D2D copies and memsets return before they complete). */
    CHECK_HIP(hipStreamCreate(&s));
    auto want = [&](const char* n) { return only.empty() || only.find(n) != std::string::npos; };
    if (want("router")) bench_router(s, timing);
    if (want("gdn_ab")) bench_gdn_ab(s, timing);
    if (want("gdn_rec")) bench_gdn_rec(s, timing);
    if (want("df2")) bench_df2_conv2(s, timing);
    if (want("q6k")) bench_q6k(s, timing);
    if (timing && want("sync")) bench_sync(s);
    CHECK_HIP(hipStreamDestroy(s));
    if (g_failures != 0) {
        std::fprintf(stderr, "bench_decode_micro: %d parity failure(s)\n", g_failures);
        return 1;
    }
    std::printf("bench_decode_micro: all M9 parity checks passed (0 bit diffs)\n");
    return 0;
}
