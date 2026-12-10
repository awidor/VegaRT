/*
 * VegaRT M11 (Wave 2B) dense prefill MMQ + split-4 HC_down: parity + MI50 timing.
 *
 *   parity  - `launch_mmq_prefill` for SoA Q8_0, planar + AoS Q6_K, Q5_K, Q4_K, IQ4_XS:
 *               1. vs decode `mmvq` on the same Q8_1 input: rel_l2 < 1e-6, 0 NaN/Inf;
 *               2. vs an FP64 reference (exact host dequant x original FP32 activations): rel_l2 < 1e-2;
 *               3. batch invariance: every token row of MMQ(N) for N = 64, 65, 191, 256, 512 and a 37-token offset
 *                  run is BITWISE identical to the same token of MMQ(N = 1024).
 *             HC_down split-4 vs the single FP32 GEMM: rel_l2 < 1e-5, bitwise repeatable over poisoned buffers.
 *   timing  - MMQ variants vs `dequant_*_to_f16` + tuned rocBLAS (`f16_out = 1`, the production path) over the
 *             production dense shapes at N = 64 .. 1024; HC_down single (production) vs split-4.
 *
 *   bench_mmq_prefill                parity + timing (best of the 8 tile variants)
 *   bench_mmq_prefill --parity-only  parity only (ctest)
 *   bench_mmq_prefill --bench-only --prod [--only=<shape>] [--n=64,96,..] [--verbose]
 *                                    timing of the production tile only (`mmq_prefill_variant`)
 *
 * Timing is only meaningful on an otherwise idle GPU.
 */
#include "vegart_kernels_internal.cuh"
#include "iq_tables.cuh"
#include "wave64.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using vegart::block_q8_1;
using namespace vegart::kernels;

#define CHECK_HIP(expr)                                                                                    \
    do {                                                                                                   \
        hipError_t _e = (expr);                                                                            \
        if (_e != hipSuccess) {                                                                            \
            std::fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e));   \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

#define CHECK_VEGA(expr)                                                                                   \
    do {                                                                                                   \
        VegaStatus _s = (expr);                                                                            \
        if (_s != VEGA_OK) {                                                                               \
            std::fprintf(stderr, "VegaStatus error %d at %s:%d\n", static_cast<int>(_s), __FILE__, __LINE__); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL: %s\n", what);
    }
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
}

template <class T>
std::vector<T> d2h(const T* d, size_t n) {
    std::vector<T> h(n);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

uint16_t h16(float f) { return vegart::f16_from_f32(f); }
/* Host copy of `kvalues_iq4nl` (the HIP table is `__device__`). */
constexpr int8_t kIq4nlHost[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
double f16d(uint16_t h) { return static_cast<double>(vegart::f32_from_f16(h)); }

/* ------------------------------------------------------------------------------------------------------------
 * Random weights in every live layout + exact FP64 host dequant.
 * ------------------------------------------------------------------------------------------------------------ */
enum class Fmt { SoaQ80, PlanarQ6K, AosQ6K, Q5K, Q4K, IQ4XS };

const char* fmt_name(Fmt f) {
    switch (f) {
        case Fmt::SoaQ80: return "Q8_0 SoA";
        case Fmt::PlanarQ6K: return "Q6_K planar";
        case Fmt::AosQ6K: return "Q6_K AoS";
        case Fmt::Q5K: return "Q5_K";
        case Fmt::Q4K: return "Q4_K";
        case Fmt::IQ4XS: return "IQ4_XS";
    }
    return "?";
}

struct HostW {
    Fmt fmt;
    int n_out = 0, n_in = 0;
    std::vector<uint8_t> aos;     /* AoS blocks (Q6_K / Q5_K / Q4_K / IQ4_XS) */
    std::vector<int8_t> soa_qs;   /* SoA Q8_0 */
    std::vector<uint16_t> soa_d;
    std::vector<uint8_t> pl_ql, pl_qh;  /* planar Q6_K */
    std::vector<int8_t> pl_sc;
    std::vector<uint16_t> pl_d;
};

struct DevW {
    void* aos = nullptr;
    int8_t* soa_qs = nullptr;
    uint16_t* soa_d = nullptr;
    int32_t* pl_ql = nullptr;
    int32_t* pl_qh = nullptr;
    int8_t* pl_sc = nullptr;
    uint16_t* pl_d = nullptr;
    MmqMat mat{};
    VegaPlanarQ6KView planar{};
    VegaSoaQ80View soa{};
    uint32_t aos_quant = 0;
    int64_t aos_row_bytes = 0;
};

size_t aos_block_bytes(Fmt f) {
    switch (f) {
        case Fmt::AosQ6K: case Fmt::PlanarQ6K: return sizeof(vegart::block_q6_K);
        case Fmt::Q5K: return sizeof(vegart::block_q5_K);
        case Fmt::Q4K: return sizeof(vegart::block_q4_K);
        case Fmt::IQ4XS: return sizeof(vegart::block_iq4_xs);
        default: return 0;
    }
}

HostW make_weights(Fmt fmt, int n_out, int n_in, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> dsc(0.0004f, 0.0016f);
    HostW w;
    w.fmt = fmt;
    w.n_out = n_out;
    w.n_in = n_in;
    const size_t nb = static_cast<size_t>(n_out) * (n_in / 256);
    if (fmt == Fmt::SoaQ80) {
        const size_t nblk = static_cast<size_t>(n_out) * (n_in / 32);
        w.soa_qs.resize(nblk * 32);
        w.soa_d.resize(nblk);
        std::uniform_int_distribution<int> q(-127, 127);
        for (auto& v : w.soa_qs) v = static_cast<int8_t>(q(rng));
        for (auto& v : w.soa_d) v = h16(dsc(rng) * 4.0f);
        return w;
    }
    const size_t bb = aos_block_bytes(fmt);
    w.aos.resize(nb * bb);
    for (auto& v : w.aos) v = static_cast<uint8_t>(byte(rng));
    for (size_t i = 0; i < nb; ++i) {
        uint8_t* b = w.aos.data() + i * bb;
        if (fmt == Fmt::AosQ6K || fmt == Fmt::PlanarQ6K) {
            const uint16_t d = h16(dsc(rng) * 0.25f);
            std::memcpy(b + 208, &d, 2);
        } else if (fmt == Fmt::Q5K || fmt == Fmt::Q4K) {
            const uint16_t d = h16(dsc(rng)), dm = h16(dsc(rng));
            std::memcpy(b, &d, 2);
            std::memcpy(b + 2, &dm, 2);
        } else {
            const uint16_t d = h16(dsc(rng) * 0.5f);
            std::memcpy(b, &d, 2);
        }
    }
    if (fmt == Fmt::PlanarQ6K) {
        w.pl_ql.resize(nb * 128);
        w.pl_qh.resize(nb * 64);
        w.pl_sc.resize(nb * 16);
        w.pl_d.resize(nb);
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t* b = w.aos.data() + i * bb;
            std::memcpy(&w.pl_ql[i * 128], b, 128);
            std::memcpy(&w.pl_qh[i * 64], b + 128, 64);
            std::memcpy(&w.pl_sc[i * 16], b + 192, 16);
            std::memcpy(&w.pl_d[i], b + 208, 2);
        }
    }
    return w;
}

void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/* Exact dequant of row `r` into `out[n_in]` (FP64). */
void dequant_row(const HostW& w, int r, double* out) {
    const int n_in = w.n_in;
    if (w.fmt == Fmt::SoaQ80) {
        const int nsub = n_in / 32;
        for (int b = 0; b < nsub; ++b) {
            const size_t blk = static_cast<size_t>(r) * nsub + b;
            const double d = f16d(w.soa_d[blk]);
            for (int l = 0; l < 32; ++l) out[b * 32 + l] = d * w.soa_qs[blk * 32 + l];
        }
        return;
    }
    const int nb = n_in / 256;
    const size_t bb = aos_block_bytes(w.fmt);
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t* b = w.aos.data() + (static_cast<size_t>(r) * nb + sb) * bb;
        double* o = out + sb * 256;
        if (w.fmt == Fmt::AosQ6K || w.fmt == Fmt::PlanarQ6K) {
            const uint8_t* ql = b;
            const uint8_t* qh = b + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
            uint16_t dh;
            std::memcpy(&dh, b + 208, 2);
            const double d = f16d(dh);
            for (int is = 0; is < 8; ++is) {
                const int half = is >> 2, k4 = is & 3;
                for (int l = 0; l < 32; ++l) {
                    const int lo = (ql[64 * half + 32 * (k4 & 1) + l] >> (4 * (k4 >> 1))) & 0xF;
                    const int hi = (qh[32 * half + l] >> (2 * k4)) & 3;
                    const int q = (lo | (hi << 4)) - 32;
                    o[is * 32 + l] = d * sc[8 * half + 2 * k4 + (l >= 16 ? 1 : 0)] * q;
                }
            }
        } else if (w.fmt == Fmt::Q4K || w.fmt == Fmt::Q5K) {
            uint16_t dh, mh;
            std::memcpy(&dh, b, 2);
            std::memcpy(&mh, b + 2, 2);
            const double d = f16d(dh), dmin = f16d(mh);
            const uint8_t* scales = b + 4;
            const uint8_t* qh = (w.fmt == Fmt::Q5K) ? b + 16 : nullptr;
            const uint8_t* qs = (w.fmt == Fmt::Q5K) ? b + 48 : b + 16;
            for (int is = 0; is < 8; ++is) {
                int sc, m;
                scale_min_k4(is, scales, sc, m);
                for (int l = 0; l < 32; ++l) {
                    const uint8_t byte = qs[32 * (is >> 1) + l];
                    int q = (is & 1) ? (byte >> 4) : (byte & 0xF);
                    if (qh) q |= ((qh[l] >> is) & 1) << 4;
                    o[is * 32 + l] = d * sc * q - dmin * m;
                }
            }
        } else {
            uint16_t dh, sch;
            std::memcpy(&dh, b, 2);
            std::memcpy(&sch, b + 2, 2);
            const uint8_t* scl = b + 4;
            const uint8_t* qs = b + 8;
            const double d = f16d(dh);
            for (int is = 0; is < 8; ++is) {
                const int ls = ((scl[is / 2] >> (4 * (is % 2))) & 0xF) | (((sch >> (2 * is)) & 3) << 4);
                const double dl = d * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = qs[16 * is + j];
                    o[is * 32 + j] = dl * kIq4nlHost[byte & 0xF];
                    o[is * 32 + 16 + j] = dl * kIq4nlHost[byte >> 4];
                }
            }
        }
    }
}

DevW upload(const HostW& w) {
    DevW d;
    if (w.fmt == Fmt::SoaQ80) {
        d.soa_qs = dmalloc<int8_t>(w.soa_qs.size());
        d.soa_d = dmalloc<uint16_t>(w.soa_d.size());
        h2d(d.soa_qs, w.soa_qs);
        h2d(d.soa_d, w.soa_d);
        d.soa = VegaSoaQ80View{d.soa_qs, d.soa_d, static_cast<uint32_t>(w.n_in), static_cast<uint32_t>(w.n_out)};
        d.mat = mmq_mat_soa_q80(d.soa);
        return d;
    }
    if (w.fmt == Fmt::PlanarQ6K) {
        d.pl_ql = reinterpret_cast<int32_t*>(dmalloc<uint8_t>(w.pl_ql.size()));
        d.pl_qh = reinterpret_cast<int32_t*>(dmalloc<uint8_t>(w.pl_qh.size()));
        d.pl_sc = dmalloc<int8_t>(w.pl_sc.size());
        d.pl_d = dmalloc<uint16_t>(w.pl_d.size());
        h2d(reinterpret_cast<uint8_t*>(d.pl_ql), w.pl_ql);
        h2d(reinterpret_cast<uint8_t*>(d.pl_qh), w.pl_qh);
        h2d(d.pl_sc, w.pl_sc);
        h2d(d.pl_d, w.pl_d);
        d.planar = VegaPlanarQ6KView{d.pl_ql, d.pl_qh, d.pl_sc, d.pl_d, static_cast<uint32_t>(w.n_in),
                                     static_cast<uint32_t>(w.n_out)};
        d.mat = mmq_mat_planar_q6k(d.planar);
        return d;
    }
    uint8_t* p = dmalloc<uint8_t>(w.aos.size());
    h2d(p, w.aos);
    d.aos = p;
    d.aos_quant = (w.fmt == Fmt::AosQ6K) ? VEGA_QUANT_Q6_K
                : (w.fmt == Fmt::Q5K)    ? VEGA_QUANT_Q5_K
                : (w.fmt == Fmt::Q4K)    ? VEGA_QUANT_Q4_K
                                         : VEGA_QUANT_IQ4_XS;
    d.aos_row_bytes = static_cast<int64_t>(w.n_in / 256) * static_cast<int64_t>(aos_block_bytes(w.fmt));
    d.mat = mmq_mat_aos(d.aos_quant, d.aos, w.n_in, w.n_out);
    return d;
}

void free_dev(DevW& d) {
    for (void* p : {static_cast<void*>(d.aos), static_cast<void*>(d.soa_qs), static_cast<void*>(d.soa_d),
                    static_cast<void*>(d.pl_ql), static_cast<void*>(d.pl_qh), static_cast<void*>(d.pl_sc),
                    static_cast<void*>(d.pl_d)}) {
        if (p) CHECK_HIP(hipFree(p));
    }
    d = DevW{};
}

VegaStatus run_mmvq(const DevW& d, const HostW& w, const block_q8_1* x, float* y, int n_tok, hipStream_t s) {
    if (w.fmt == Fmt::SoaQ80) return launch_mmvq_soa_q80(d.soa, x, y, n_tok, s);
    if (w.fmt == Fmt::PlanarQ6K) return launch_mmvq_planar_q6k(d.planar, x, y, n_tok, nullptr, 0, s);
    return launch_mmvq_wave64(d.aos_quant, d.aos, x, y, w.n_in, w.n_out, n_tok, s);
}

VegaStatus run_dequant(const DevW& d, const HostW& w, uint16_t* w16, hipStream_t s) {
    if (w.fmt == Fmt::SoaQ80) return launch_dequant_soa_q8_0_to_f16(d.soa_qs, d.soa_d, w.n_out, w.n_in, w16, s);
    if (w.fmt == Fmt::PlanarQ6K) return launch_dequant_planar_q6k_to_f16(d.planar, w16, s);
    return launch_dequant_to_f16(d.aos_quant, d.aos, d.aos_row_bytes, w.n_out, w.n_in, w16, s);
}

/* ------------------------------------------------------------------------------------------------------------ */
struct Acts {
    int n_tok = 0, n_in = 0;
    std::vector<float> h;
    float* f32 = nullptr;
    uint16_t* f16 = nullptr;
    block_q8_1* q8 = nullptr;
    void* bm_buf = nullptr;
    vegart::kernels::MmqAct bm{};
};

/* `outliers`: every 97th element x12, like real activation outlier channels. */
Acts make_acts(int n_tok, int n_in, uint32_t seed, hipStream_t s, bool outliers = true) {
    Acts a;
    a.n_tok = n_tok;
    a.n_in = n_in;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    a.h.resize(static_cast<size_t>(n_tok) * n_in);
    for (size_t i = 0; i < a.h.size(); ++i) {
        float v = nd(rng);
        if (outliers && (i % 97) == 5) v *= 12.0f;
        a.h[i] = v;
    }
    a.f32 = dmalloc<float>(a.h.size());
    a.f16 = dmalloc<uint16_t>(a.h.size());
    a.q8 = dmalloc<block_q8_1>(a.h.size() / 32);
    h2d(a.f32, a.h);
    CHECK_VEGA(launch_quantize_q8_1(a.f32, a.q8, static_cast<int64_t>(a.h.size()), s));
    a.bm_buf = dmalloc<uint8_t>(vegart::kernels::mmq_act_bytes(n_in, n_tok));
    a.bm = vegart::kernels::mmq_act_carve(a.bm_buf, n_in, n_tok);
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_mmq(a.f32, n_in, n_in, n_tok, a.bm, s));
    CHECK_VEGA(launch_f32_to_f16(a.f32, a.f16, static_cast<int64_t>(a.h.size()), s));
    CHECK_HIP(hipStreamSynchronize(s));
    return a;
}

void free_acts(Acts& a) {
    CHECK_HIP(hipFree(a.f32));
    CHECK_HIP(hipFree(a.f16));
    CHECK_HIP(hipFree(a.q8));
    CHECK_HIP(hipFree(a.bm_buf));
    a = Acts{};
}

double rel_l2(const std::vector<float>& a, const std::vector<double>& ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

double rel_l2_f(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

size_t count_nonfinite(const std::vector<float>& a) {
    size_t n = 0;
    for (float v : a) n += std::isfinite(v) ? 0 : 1;
    return n;
}

int g_variant = vegart::kernels::kMmqProdVariant; /* variant under parity test */
std::vector<int> g_variants = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; /* variants timed by `bench_all` */
bool g_prod = false; /* time only the production variant */
bool g_verbose = false;

/* ------------------------------------------------------------------------------------------------------------
 * Parity
 * ------------------------------------------------------------------------------------------------------------ */
void parity_one(Fmt fmt, int n_out, int n_in, hipStream_t s) {
    std::printf("[parity] %-12s %5d x %5d\n", fmt_name(fmt), n_out, n_in);
    const HostW hw = make_weights(fmt, n_out, n_in, 1234u + static_cast<uint32_t>(fmt) * 77u + n_out);
    DevW dw = upload(hw);
    constexpr int kN = 1024;
    Acts a = make_acts(kN, n_in, 99u + n_in, s);
    const size_t ny = static_cast<size_t>(kN) * n_out;
    float* y = dmalloc<float>(ny);
    float* y2 = dmalloc<float>(ny);

    /* 1. vs mmvq (N = 256, the same Q8_1 input). */
    {
        constexpr int kNm = 256;
        CHECK_VEGA(launch_mmq_prefill_variant(g_variant, dw.mat, a.bm, y, kNm, s));
        CHECK_VEGA(run_mmvq(dw, hw, a.q8, y2, kNm, s));
        const auto m = d2h(y, static_cast<size_t>(kNm) * n_out);
        const auto r = d2h(y2, static_cast<size_t>(kNm) * n_out);
        const double e = rel_l2_f(m, r);
        float maxd = 0.0f;
        for (size_t i = 0; i < m.size(); ++i) maxd = std::max(maxd, std::fabs(m[i] - r[i]));
        std::printf("    vs mmvq       rel_l2 = %.3e  max|d| = %.3e  nonfinite = %zu\n", e, maxd,
                    count_nonfinite(m));
        check(e < 1e-6, "MMQ vs mmvq rel_l2 < 1e-6");
        check(count_nonfinite(m) == 0, "MMQ outputs finite");
    }
    /* 2. vs FP64 reference (first 64 tokens x first 256 rows): Gaussian activations (absolute bound, the Q8_1
     *    activation quantization error) and outlier activations (MMQ error == mmvq error). */
    for (const bool outl : {false, true}) {
        constexpr int kNr = 64;
        const int rr = std::min(n_out, 256);
        Acts g = make_acts(kNr, n_in, 7u + n_in, s, outl);
        CHECK_VEGA(launch_mmq_prefill_variant(g_variant, dw.mat, g.bm, y, kNr, s));
        CHECK_VEGA(run_mmvq(dw, hw, g.q8, y2, kNr, s));
        const auto m = d2h(y, static_cast<size_t>(kNr) * n_out);
        const auto mv = d2h(y2, static_cast<size_t>(kNr) * n_out);
        std::vector<double> wrow(n_in);
        std::vector<double> ref(static_cast<size_t>(kNr) * rr);
        std::vector<float> got(static_cast<size_t>(kNr) * rr), gotv(static_cast<size_t>(kNr) * rr);
        for (int r = 0; r < rr; ++r) {
            dequant_row(hw, r, wrow.data());
            for (int t = 0; t < kNr; ++t) {
                const float* xr = &g.h[static_cast<size_t>(t) * n_in];
                double acc = 0.0;
                for (int k = 0; k < n_in; ++k) acc += wrow[k] * xr[k];
                ref[static_cast<size_t>(t) * rr + r] = acc;
                got[static_cast<size_t>(t) * rr + r] = m[static_cast<size_t>(t) * n_out + r];
                gotv[static_cast<size_t>(t) * rr + r] = mv[static_cast<size_t>(t) * n_out + r];
            }
        }
        const double e = rel_l2(got, ref, got.size());
        const double ev = rel_l2(gotv, ref, gotv.size());
        std::printf("    vs FP64 ref   rel_l2 = %.3e  (mmvq %.3e, %s activations)\n", e, ev,
                    outl ? "outlier" : "Gaussian");
        if (!outl) check(e < 1e-2, "MMQ vs FP64 reference rel_l2 < 1e-2 (Gaussian activations)");
        check(std::fabs(e - ev) <= 1e-3 * ev + 1e-7, "MMQ FP64 error == mmvq FP64 error");
        free_acts(g);
    }
    /* 3. batch invariance: N = 1024 reference vs N = 64 / 65 / 191 / 256 / 512 and a 37-token offset run. */
    {
        CHECK_HIP(hipMemsetAsync(y, 0xFF, ny * sizeof(float), s));
        CHECK_VEGA(launch_mmq_prefill_variant(g_variant, dw.mat, a.bm, y, kN, s));
        const auto full = d2h(y, ny);
        check(count_nonfinite(full) == 0, "MMQ(N=1024) outputs finite");
        for (int n : {64, 65, 191, 256, 512}) {
            CHECK_HIP(hipMemsetAsync(y2, 0x7F, ny * sizeof(float), s));
            CHECK_VEGA(launch_mmq_prefill_variant(g_variant, dw.mat, a.bm, y2, n, s));
            const auto part = d2h(y2, static_cast<size_t>(n) * n_out);
            const bool same = std::memcmp(part.data(), full.data(), part.size() * sizeof(float)) == 0;
            std::printf("    batch invariance N=%4d vs N=1024: %s\n", n, same ? "bitwise identical" : "DIFFERS");
            check(same, "batch invariance (prefix N)");
        }
        {
            /* Tokens 37 .. 336 quantized and multiplied on their own (different tile positions). */
            constexpr int kOff = 37, kNo = 300;
            Acts o;
            o.bm_buf = dmalloc<uint8_t>(vegart::kernels::mmq_act_bytes(n_in, kNo));
            o.bm = vegart::kernels::mmq_act_carve(o.bm_buf, n_in, kNo);
            CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_mmq(a.f32 + static_cast<size_t>(kOff) * n_in, n_in, n_in,
                                                                 kNo, o.bm, s));
            CHECK_HIP(hipMemsetAsync(y2, 0x7F, ny * sizeof(float), s));
            CHECK_VEGA(launch_mmq_prefill_variant(g_variant, dw.mat, o.bm, y2, kNo, s));
            const auto part = d2h(y2, static_cast<size_t>(kNo) * n_out);
            const bool same = std::memcmp(part.data(), full.data() + static_cast<size_t>(kOff) * n_out,
                                          part.size() * sizeof(float)) == 0;
            std::printf("    batch invariance offset 37, N=300 vs N=1024: %s\n", same ? "bitwise identical" : "DIFFERS");
            check(same, "batch invariance (token offset)");
            CHECK_HIP(hipFree(o.bm_buf));
        }
        /* Other variants must agree bitwise too (fixed K order is independent of the tile shape). */
        for (int v = 1; v <= 10; ++v) {
            CHECK_HIP(hipMemsetAsync(y2, 0x7F, ny * sizeof(float), s));
            CHECK_VEGA(launch_mmq_prefill_variant(v, dw.mat, a.bm, y2, kN, s));
            const auto o = d2h(y2, ny);
            const bool same = std::memcmp(o.data(), full.data(), ny * sizeof(float)) == 0;
            if (!same) std::printf("    variant %d DIFFERS from variant %d\n", v, g_variant);
            check(same, "tile-shape invariance across variants");
        }
        /* M14 production dispatch (`launch_mmq_prefill` picks the tile per format and N) == the same rows. */
        for (int n : {64, 96, 160, 192, 640, 1024}) {
            CHECK_HIP(hipMemsetAsync(y2, 0x7F, ny * sizeof(float), s));
            CHECK_VEGA(launch_mmq_prefill(dw.mat, a.bm, y2, n, s));
            const auto o = d2h(y2, static_cast<size_t>(n) * n_out);
            check(std::memcmp(o.data(), full.data(), o.size() * sizeof(float)) == 0,
                  "production tile dispatch bitwise == reference variant");
        }
        /* M14: FP16-input quantize == FP32 quantize of the exactly widened FP16 values (bitwise records). */
        {
            std::vector<uint16_t> h16v(static_cast<size_t>(kN) * n_in);
            CHECK_HIP(hipMemcpy(h16v.data(), a.f16, h16v.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
            std::vector<float> wide(h16v.size());
            for (size_t i = 0; i < wide.size(); ++i) wide[i] = vegart::f32_from_f16(h16v[i]);
            float* dwide = dmalloc<float>(wide.size());
            h2d(dwide, wide);
            const size_t qb = vegart::kernels::mmq_act_bytes(n_in, kN);
            void* b1 = dmalloc<uint8_t>(qb);
            void* b2 = dmalloc<uint8_t>(qb);
            CHECK_HIP(hipMemsetAsync(b1, 0x5A, qb, s));
            CHECK_HIP(hipMemsetAsync(b2, 0xA5, qb, s));
            const auto q1 = vegart::kernels::mmq_act_carve(b1, n_in, kN);
            const auto q2 = vegart::kernels::mmq_act_carve(b2, n_in, kN);
            CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_mmq(dwide, n_in, n_in, kN, q1, s));
            CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_mmq_f16(a.f16, n_in, n_in, kN, q2, s));
            const auto r1 = d2h(static_cast<uint8_t*>(b1), qb), r2 = d2h(static_cast<uint8_t*>(b2), qb);
            const bool same = std::memcmp(r1.data(), r2.data(), qb) == 0;
            std::printf("    FP16-input quantize vs FP32 quantize of widened FP16: %s\n",
                        same ? "bitwise identical" : "DIFFERS");
            check(same, "FP16-input Q8_1 quantize bitwise == FP32 path on widened values");
            CHECK_HIP(hipFree(dwide));
            CHECK_HIP(hipFree(b1));
            CHECK_HIP(hipFree(b2));
        }
        /* M14: FP16 output (SoA Q8_0 only) == FP32 output through the saturating `launch_f32_to_f16`. */
        if (fmt == Fmt::SoaQ80) {
            uint16_t* yh = dmalloc<uint16_t>(ny);
            uint16_t* yr = dmalloc<uint16_t>(ny);
            CHECK_VEGA(launch_f32_to_f16(y, yr, static_cast<int64_t>(ny), s));
            for (int v : {6, 9, 10, 0}) {
                vegart::kernels::MmqMat mh = dw.mat;
                mh.y_f16 = 1u;
                CHECK_HIP(hipMemsetAsync(yh, 0x7F, ny * sizeof(uint16_t), s));
                if (v == 0) {
                    CHECK_VEGA(launch_mmq_prefill(mh, a.bm, reinterpret_cast<float*>(yh), kN, s));
                } else {
                    CHECK_VEGA(launch_mmq_prefill_variant(v, mh, a.bm, reinterpret_cast<float*>(yh), kN, s));
                }
                const auto o1 = d2h(yh, ny), o2 = d2h(yr, ny);
                const bool same = std::memcmp(o1.data(), o2.data(), ny * sizeof(uint16_t)) == 0;
                if (!same || g_verbose) {
                    std::printf("    FP16 output (variant %d) vs FP32 + f32_to_f16: %s\n", v,
                                same ? "bitwise identical" : "DIFFERS");
                }
                check(same, "MMQ FP16 output bitwise == FP32 output + launch_f32_to_f16");
            }
            CHECK_HIP(hipFree(yh));
            CHECK_HIP(hipFree(yr));
        }
    }
    CHECK_HIP(hipFree(y));
    CHECK_HIP(hipFree(y2));
    free_acts(a);
    free_dev(dw);
}

void parity_hc_down(void* handle, hipStream_t s) {
    /* M14: every tuned split-4 bucket edge and odd N inside each bucket (64 / 128 / 256 / 512 / 768 / 1024). */
    const int ns[] = {1, 61, 64, 97, 128, 157, 256, 300, 509, 512, 700, 768, 961, 1024};
    std::printf("[parity] HC_down split-4 (320 x 10240), tuned strided-batched, N = 1..1024\n");
    constexpr int kN = 1024;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hw(static_cast<size_t>(vegart::kHcLr) * vegart::kHcDim);
    std::vector<uint16_t> hx(static_cast<size_t>(kN) * vegart::kHcDim);
    for (auto& v : hw) v = h16(nd(rng) * 0.02f);
    for (auto& v : hx) v = h16(nd(rng));
    uint16_t* w = dmalloc<uint16_t>(hw.size());
    uint16_t* x = dmalloc<uint16_t>(hx.size());
    h2d(w, hw);
    h2d(x, hx);
    const size_t total_max = static_cast<size_t>(kN) * vegart::kHcLr;
    float* single = dmalloc<float>(total_max);
    float* part = dmalloc<float>(4 * total_max);
    float* lo_a = dmalloc<float>(total_max);
    float* lo_b = dmalloc<float>(total_max);
    uint16_t* lo16 = dmalloc<uint16_t>(total_max);
    double worst = 0.0;
    for (const int n : ns) {
        const size_t total = static_cast<size_t>(n) * vegart::kHcLr;
        CHECK_VEGA(launch_rocblas_f16_gemm(handle, w, x, single, false, vegart::kHcLr, vegart::kHcDim, n,
                                           vegart::kHcLr, s));
        CHECK_HIP(hipMemsetAsync(part, 0xFF, 4 * total * sizeof(float), s));
        CHECK_VEGA(launch_hc_down_silu_split4(handle, w, x, part, lo_a, lo16, n, s));
        const auto p = d2h(part, 4 * total);
        const auto ref = d2h(single, total);
        std::vector<float> sum(total);
        for (size_t i = 0; i < total; ++i) sum[i] = ((p[i] + p[total + i]) + p[2 * total + i]) + p[3 * total + i];
        const double e = rel_l2_f(sum, ref);
        worst = std::max(worst, e);
        CHECK_HIP(hipMemsetAsync(part, 0x7F, 4 * total * sizeof(float), s));
        CHECK_HIP(hipMemsetAsync(lo_b, 0x7F, total * sizeof(float), s));
        CHECK_VEGA(launch_hc_down_silu_split4(handle, w, x, part, lo_b, lo16, n, s));
        const auto a1 = d2h(lo_a, total), a2 = d2h(lo_b, total);
        const bool same = std::memcmp(a1.data(), a2.data(), total * sizeof(float)) == 0;
        if (g_verbose || e >= 1e-5 || !same || count_nonfinite(a1) != 0) {
            std::printf("    N = %4d: split-4 sum vs single FP32 GEMM rel_l2 = %.3e, repeat %s, nonfinite = %zu\n", n, e,
                        same ? "bitwise identical" : "DIFFERS", count_nonfinite(a1));
        }
        check(e < 1e-5, "HC_down split-4 rel_l2 < 1e-5");
        check(same, "HC_down split-4 deterministic over poisoned buffers");
        check(count_nonfinite(a1) == 0, "HC_down split-4 finite");
    }
    std::printf("    worst split-4 sum vs single FP32 GEMM rel_l2 = %.3e over %zu N\n", worst, sizeof(ns) / sizeof(ns[0]));
    for (void* q : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(single), static_cast<void*>(part),
                    static_cast<void*>(lo_a), static_cast<void*>(lo_b), static_cast<void*>(lo16)}) {
        CHECK_HIP(hipFree(q));
    }
}

/* ------------------------------------------------------------------------------------------------------------
 * Timing
 * ------------------------------------------------------------------------------------------------------------ */
template <class F>
float time_us(F&& f, hipStream_t s, int warm = 3, int reps = 15) {
    for (int i = 0; i < warm; ++i) f();
    hipEvent_t a, b;
    CHECK_HIP(hipEventCreate(&a));
    CHECK_HIP(hipEventCreate(&b));
    CHECK_HIP(hipEventRecord(a, s));
    for (int i = 0; i < reps; ++i) f();
    CHECK_HIP(hipEventRecord(b, s));
    CHECK_HIP(hipEventSynchronize(b));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, a, b));
    CHECK_HIP(hipEventDestroy(a));
    CHECK_HIP(hipEventDestroy(b));
    return ms * 1000.0f / static_cast<float>(reps);
}

struct Shape {
    const char* name;
    int n_out, n_in;
    std::vector<Fmt> fmts;
};

void bench_all(void* handle, hipStream_t s, const std::vector<int>& ns, const std::string& only) {
    const std::vector<Shape> shapes = {
        {"ssm_out/qsa_out", 2560, 6144, {Fmt::SoaQ80}},
        {"shexp_down", 2560, 640, {Fmt::SoaQ80}},
        {"attn_qkv", 10240, 2560, {Fmt::PlanarQ6K, Fmt::Q5K, Fmt::Q4K, Fmt::IQ4XS}},
        {"attn_gate(z)", 6144, 2560, {Fmt::PlanarQ6K, Fmt::Q5K, Fmt::Q4K, Fmt::IQ4XS}},
        {"qsa q+gate", 12288, 2560, {Fmt::PlanarQ6K, Fmt::Q5K, Fmt::Q4K, Fmt::IQ4XS}},
        {"shexp gate/up", 640, 2560, {Fmt::PlanarQ6K, Fmt::Q5K, Fmt::Q4K, Fmt::IQ4XS}},
        {"qsa k/v", 512, 2560, {Fmt::AosQ6K, Fmt::Q5K, Fmt::IQ4XS}},
    };
    std::printf("\n%-15s %-12s %5s | %9s %7s %3s %7s | %9s %9s %7s | %7s %s\n", "shape", "format", "N", "MMQ us", "TOPS",
                "v", "quant", "deq us", "rocBLAS", "TFLOPS", "speedup", "dispatch");
    for (const Shape& sh : shapes) {
        if (!only.empty() && std::string(sh.name).find(only) == std::string::npos) continue;
        for (Fmt fmt : sh.fmts) {
            const HostW hw = make_weights(fmt, sh.n_out, sh.n_in, 4242u + static_cast<uint32_t>(fmt));
            DevW dw = upload(hw);
            const int nmax = *std::max_element(ns.begin(), ns.end());
            Acts a = make_acts(nmax, sh.n_in, 5u, s);
            float* y = dmalloc<float>(static_cast<size_t>(nmax) * sh.n_out);
            uint16_t* y16 = dmalloc<uint16_t>(static_cast<size_t>(nmax) * sh.n_out);
            uint16_t* w16 = dmalloc<uint16_t>(static_cast<size_t>(sh.n_out) * sh.n_in);
            for (int n : ns) {
                const double flops = 2.0 * sh.n_out * static_cast<double>(sh.n_in) * n;
                float best = 1e30f;
                int bv = 0;
                bool first = true;
                for (int v : g_variants) {
                    if (g_prod && v != vegart::kernels::mmq_prefill_variant(dw.mat, n)) continue;
                    const float t = time_us([&] { CHECK_VEGA(launch_mmq_prefill_variant(v, dw.mat, a.bm, y, n, s)); }, s);
                    if (g_verbose) std::printf("%s%d=%.0f", first ? "    [variant=us] " : " ", v, t);
                    first = false;
                    if (t < best) {
                        best = t;
                        bv = v;
                    }
                }
                if (g_verbose) std::printf("\n");
                void* qbuf = dmalloc<uint8_t>(vegart::kernels::mmq_act_bytes(sh.n_in, n));
                const vegart::kernels::MmqAct qa = vegart::kernels::mmq_act_carve(qbuf, sh.n_in, n);
                const float tq = time_us([&] {
                    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_mmq(a.f32, sh.n_in, sh.n_in, n, qa, s));
                }, s);
                CHECK_HIP(hipFree(qbuf));
                const float tdq = time_us([&] { CHECK_VEGA(run_dequant(dw, hw, w16, s)); }, s);
                const float tgm = time_us([&] {
                    CHECK_VEGA(launch_rocblas_f16_gemm(handle, w16, a.f16, y16, true, sh.n_out, sh.n_in, n, sh.n_out, s));
                }, s);
                std::printf("%-15s %-12s %5d | %9.1f %7.2f %3d %7.1f | %9.1f %9.1f %7.2f | %6.2fx  %s\n", sh.name,
                            fmt_name(fmt), n, best, flops / best * 1e-6, bv, tq, tdq, tgm, flops / tgm * 1e-6,
                            (tdq + tgm) / best, vegart::kernels::mmq_prefill_wins(dw.mat, n) ? "MMQ" : "rocBLAS");
            }
            CHECK_HIP(hipFree(y));
            CHECK_HIP(hipFree(y16));
            CHECK_HIP(hipFree(w16));
            free_acts(a);
            free_dev(dw);
        }
    }
}

void bench_hc_down(void* handle, hipStream_t s, const std::vector<int>& ns) {
    /* Full prefill paths: single GEMM (FP16 out, production `pf_f16_out`) + SiLU vs tuned split-4 + fixed-order sum. */
    const int nmax = *std::max_element(ns.begin(), ns.end());
    std::vector<uint16_t> hw(static_cast<size_t>(vegart::kHcLr) * vegart::kHcDim, h16(0.01f));
    std::vector<uint16_t> hx(static_cast<size_t>(nmax) * vegart::kHcDim, h16(0.5f));
    uint16_t* w = dmalloc<uint16_t>(hw.size());
    uint16_t* x = dmalloc<uint16_t>(hx.size());
    h2d(w, hw);
    h2d(x, hx);
    const size_t total = static_cast<size_t>(nmax) * vegart::kHcLr;
    float* part = dmalloc<float>(4 * total);
    float* lo = dmalloc<float>(total);
    uint16_t* lo16 = dmalloc<uint16_t>(total);
    std::printf("\n%-22s %5s | %10s %10s | %6s %s\n", "HC_down+SiLU (320x10240)", "N", "single us", "split-4 us",
                "speedup", "dispatch");
    for (int n : ns) {
        const float t1 = time_us([&] {
            CHECK_VEGA(launch_hc_down_silu_single(handle, w, x, part, true, nullptr, lo16, n, s));
        }, s, 5, 30);
        const float t4 = time_us([&] { CHECK_VEGA(launch_hc_down_silu_split4(handle, w, x, part, nullptr, lo16, n, s)); },
                                 s, 5, 30);
        std::printf("%-22s %5d | %10.1f %10.1f | %5.2fx  %s\n", "", n, t1, t4, t1 / t4,
                    vegart::kernels::hc_down_split4_wins(n) ? "split-4" : "single");
    }
    for (void* q : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(part), static_cast<void*>(lo),
                    static_cast<void*>(lo16)}) {
        CHECK_HIP(hipFree(q));
    }
}

} /* namespace */

int main(int argc, char** argv) {
    bool parity_only = false, bench_only = false;
    std::string only;
    std::vector<int> ns = {64, 128, 256, 512, 768, 1024};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--parity-only") parity_only = true;
        else if (a == "--bench-only") bench_only = true;
        else if (a.rfind("--only=", 0) == 0) only = a.substr(7);
        else if (a == "--verbose") g_verbose = true;
        else if (a == "--prod") g_prod = true;
        else if (a.rfind("--variant=", 0) == 0) g_variant = std::atoi(a.c_str() + 10);
        else if (a.rfind("--variants=", 0) == 0) {
            g_variants.clear();
            std::string v = a.substr(11);
            size_t p = 0;
            while (p < v.size()) {
                const size_t q = v.find(',', p);
                g_variants.push_back(std::atoi(v.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
        else if (a.rfind("--n=", 0) == 0) {
            ns.clear();
            std::string v = a.substr(4);
            size_t p = 0;
            while (p < v.size()) {
                const size_t q = v.find(',', p);
                ns.push_back(std::atoi(v.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
    }
    CHECK_HIP(hipSetDevice(0));
    hipStream_t s;
    CHECK_HIP(hipStreamCreate(&s));
    void* handle = nullptr;
    CHECK_VEGA(vegart_rocblas_create(0, &handle));

    if (!bench_only) {
        parity_one(Fmt::SoaQ80, 2560, 6144, s);
        parity_one(Fmt::SoaQ80, 2560, 640, s);
        parity_one(Fmt::PlanarQ6K, 640, 2560, s);
        parity_one(Fmt::AosQ6K, 512, 2560, s);
        parity_one(Fmt::Q5K, 640, 2560, s);
        parity_one(Fmt::Q4K, 640, 2560, s);
        parity_one(Fmt::IQ4XS, 640, 2560, s);
        parity_one(Fmt::PlanarQ6K, 10240, 2560, s);
        parity_hc_down(handle, s);
        std::printf("\n[parity] %d / %d checks passed\n", g_checks - g_failures, g_checks);
    }
    if (!parity_only) {
        bench_all(handle, s, ns, only);
        if (only.empty() || only == "hc") bench_hc_down(handle, s, ns);
    }
    CHECK_VEGA(vegart_rocblas_destroy(0, handle));
    CHECK_HIP(hipStreamDestroy(s));
    return g_failures == 0 ? 0 : 1;
}
