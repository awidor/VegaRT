/*
 * VegaRT M16 coalesced multi-prompt prefill batch invariance (ctest `test_coalesced_batch_invariance`).
 *
 * A coalesced prefill sweep packs member prompts [A || B || ...] into one stage forward. Each member's rows must be
 * bitwise identical to that member's own solo sweep. The forward runs every batch-size dependent kernel decision
 * on the members' shared class (`class_tokens`) and every rocBLAS GEMM once per member segment
 * (`PrefillRowScope`), so this test checks, for N = 64 .. 512 members packed into 512 / 1024-row sweeps:
 *
 *   1. rocBLAS FP16 GEMMs at every production prefill shape (tuned N buckets <= 256 / <= 512 / > 512, FP16 and
 *      FP32 output, padded ldy): coalesced rows == solo rows, 0 bit diffs. One plain merged GEMM (no scope) is
 *      reported for information: it changes the N bucket and Tensile solution, which is why the scope exists.
 *   2. HC down (320 x 10240): split-4 (strided-batched, tuned per N bucket 64 .. 1024) and single GEMM + SiLU,
 *      lo_f32 / lo_f16 rows == solo; the split-4 decision follows the class (`prefill_decision_tokens`).
 *   3. MMQ prefill (SoA Q8_0, planar / AoS Q6_K, Q5_K, Q4_K, IQ4_XS; production tile dispatch at the sweep N) on
 *      the packed activations == solo rows, FP32 and FP16 output.
 *   4. Routed MoE prefill: the small-batch path (class <= 128 tokens) over a packed sweep of up to 1024 tokens and
 *      the tiled i8w2 auto schedule (class > 128), per routed entry out == solo.
 *
 * The full stage forward (QSA / GDN / per-segment QSA page scoring, checkpoints, logits) is covered on the real
 * model by the e3 coalesced-burst parity probes (`scripts/burst_prefill_bench.py e3`).
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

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
using vegart::kernels::MmqAct;
using vegart::kernels::MmqMat;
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

/* Member segment sets: every member is a solo prefill sweep of 64 .. 512 tokens, every sweep 512 or 1024 rows. */
const std::vector<std::vector<int>> kSegmentSets = {
    {128, 128, 128, 128}, {256, 256, 256, 256}, {512, 512}, {97, 415}, {65, 191, 256, 512}, {300, 212}, {64, 64},
};

std::string seg_name(const std::vector<int>& segs) {
    std::string s = "[";
    for (size_t i = 0; i < segs.size(); ++i) s += (i ? "|" : "") + std::to_string(segs[i]);
    return s + "]";
}

/* Scope for one coalesced sweep: members `segs`, class = the first member (all members share the class). */
struct SweepScope {
    std::vector<uint32_t> lens;
    VegaStageStepParams params{};
    explicit SweepScope(const std::vector<int>& segs, int class_tokens) {
        for (int s : segs) lens.push_back(static_cast<uint32_t>(s));
        params.total_tokens = static_cast<uint32_t>(std::accumulate(segs.begin(), segs.end(), 0));
        params.class_tokens = static_cast<uint32_t>(class_tokens);
        params.num_row_segments = static_cast<uint32_t>(lens.size());
        params.row_segment_lens = lens.data();
    }
};

/* Byte-compare `rows` rows of `row_bytes` at row stride `stride_a` / `stride_b`. */
bool rows_equal(const uint8_t* a, size_t stride_a, const uint8_t* b, size_t stride_b, int rows, size_t row_bytes) {
    for (int r = 0; r < rows; ++r) {
        if (std::memcmp(a + static_cast<size_t>(r) * stride_a, b + static_cast<size_t>(r) * stride_b, row_bytes) != 0) {
            return false;
        }
    }
    return true;
}

/* ------------------------------------------------------------------------------------------------------------
 * 1. rocBLAS FP16 GEMMs.
 * ------------------------------------------------------------------------------------------------------------ */
struct GemmShape {
    int n_out, n_in;
    bool f16_out;
    int ldy_pad; /* extra output columns (fused / wider destination buffers) */
};

void test_rocblas(void* handle, hipStream_t s) {
    /* Every (M, K, out) the prefill forward runs through `launch_rocblas_f16_gemm` (tuned table rows plus the
     * standard-algorithm shapes). */
    const std::vector<GemmShape> shapes = {
        {12288, 2560, true, 0}, {12288, 2560, false, 0}, {10240, 2560, true, 0}, {10240, 2560, false, 0},
        {6144, 2560, true, 0},  {6144, 2560, false, 64}, {2560, 6144, true, 0},  {2560, 6144, false, 0},
        {10240, 320, true, 0},  {10240, 320, false, 0},  {320, 10240, true, 0},  {320, 10240, false, 0},
        {512, 2560, true, 0},   {512, 2560, false, 0},   {640, 2560, true, 0},   {640, 2560, false, 0},
        {2560, 640, true, 0},   {2560, 640, false, 0},   {2560, 2560, true, 0},  {128, 2560, true, 0},
        {128, 2560, false, 0},  {96, 2560, true, 0},     {96, 2560, false, 0},   {1536, 2560, true, 32},
    };
    constexpr int kMaxN = 1024;
    std::printf("[rocBLAS] %zu GEMM shapes x %zu segment sets: coalesced (per-segment scope) vs solo\n", shapes.size(),
                kSegmentSets.size());
    int merged_diff = 0, merged_total = 0;
    for (const auto& sh : shapes) {
        std::mt19937 rng(static_cast<uint32_t>(sh.n_out * 31 + sh.n_in));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint16_t> hw(static_cast<size_t>(sh.n_out) * sh.n_in);
        std::vector<uint16_t> hx(static_cast<size_t>(kMaxN) * sh.n_in);
        const float ws = 1.0f / std::sqrt(static_cast<float>(sh.n_in));
        for (auto& v : hw) v = h16(nd(rng) * ws);
        for (auto& v : hx) v = h16(nd(rng));
        uint16_t* w = dmalloc<uint16_t>(hw.size());
        uint16_t* x = dmalloc<uint16_t>(hx.size());
        h2d(w, hw);
        h2d(x, hx);
        const int ldy = sh.n_out + sh.ldy_pad;
        const size_t esz = sh.f16_out ? 2u : 4u;
        const size_t ybytes = static_cast<size_t>(kMaxN) * ldy * esz;
        uint8_t* yc = dmalloc<uint8_t>(ybytes);
        uint8_t* ys = dmalloc<uint8_t>(ybytes);
        uint8_t* ym = dmalloc<uint8_t>(ybytes);
        uint16_t* xs = dmalloc<uint16_t>(static_cast<size_t>(512) * sh.n_in);
        bool shape_ok = true;
        for (const auto& segs : kSegmentSets) {
            const int total = std::accumulate(segs.begin(), segs.end(), 0);
            CHECK_HIP(hipMemsetAsync(yc, 0xA5, ybytes, s));
            {
                SweepScope sc(segs, segs[0]);
                vegart::kernels::PrefillRowScope scope(&sc.params);
                CHECK_VEGA(vegart::kernels::launch_rocblas_f16_gemm(handle, w, x, yc, sh.f16_out, sh.n_out, sh.n_in,
                                                                    total, ldy, s));
            }
            CHECK_HIP(hipMemsetAsync(ym, 0xA5, ybytes, s));
            CHECK_VEGA(vegart::kernels::launch_rocblas_f16_gemm(handle, w, x, ym, sh.f16_out, sh.n_out, sh.n_in, total,
                                                                ldy, s));
            const auto hc = d2h(yc, static_cast<size_t>(total) * ldy * esz);
            const auto hm = d2h(ym, static_cast<size_t>(total) * ldy * esz);
            int lo = 0;
            for (int len : segs) {
                /* Solo: the member's rows alone at offset 0, exactly as its own sweep runs them. */
                CHECK_HIP(hipMemcpyAsync(xs, x + static_cast<size_t>(lo) * sh.n_in,
                                         static_cast<size_t>(len) * sh.n_in * 2u, hipMemcpyDeviceToDevice, s));
                CHECK_HIP(hipMemsetAsync(ys, 0x5A, ybytes, s));
                CHECK_VEGA(vegart::kernels::launch_rocblas_f16_gemm(handle, w, xs, ys, sh.f16_out, sh.n_out, sh.n_in,
                                                                    len, ldy, s));
                const auto hs = d2h(ys, static_cast<size_t>(len) * ldy * esz);
                const size_t row = static_cast<size_t>(ldy) * esz;
                const bool same = rows_equal(hc.data() + static_cast<size_t>(lo) * row, row, hs.data(), row, len,
                                             static_cast<size_t>(sh.n_out) * esz);
                const bool msame = rows_equal(hm.data() + static_cast<size_t>(lo) * row, row, hs.data(), row, len,
                                              static_cast<size_t>(sh.n_out) * esz);
                ++merged_total;
                merged_diff += msame ? 0 : 1;
                if (!same) {
                    std::printf("    %5d x %5d %s ldy %d %s member %d (rows %d..%d) DIFFERS from solo\n", sh.n_out,
                                sh.n_in, sh.f16_out ? "f16" : "f32", ldy, seg_name(segs).c_str(), len, lo, lo + len);
                    shape_ok = false;
                }
                check(same, "rocBLAS coalesced member rows bitwise == solo");
                lo += len;
            }
        }
        std::printf("    %5d x %5d %s ldy %5d: %s\n", sh.n_out, sh.n_in, sh.f16_out ? "f16" : "f32", ldy,
                    shape_ok ? "all members bitwise identical" : "DIFFERS");
        for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(yc), static_cast<void*>(ys),
                        static_cast<void*>(ym), static_cast<void*>(xs)}) {
            CHECK_HIP(hipFree(p));
        }
    }
    std::printf("    (info) plain merged GEMM without the scope: %d / %d member blocks differ from solo\n", merged_diff,
                merged_total);
}

/* ------------------------------------------------------------------------------------------------------------
 * 2. HC down: split-4 strided-batched and single GEMM + SiLU.
 * ------------------------------------------------------------------------------------------------------------ */
void test_hc_down(void* handle, hipStream_t s) {
    constexpr int kMaxN = 1024;
    const int lr = vegart::kHcLr, dim = vegart::kHcDim;
    std::printf("[HC down] %d x %d split-4 + single, coalesced vs solo\n", lr, dim);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hw(static_cast<size_t>(lr) * dim), hx(static_cast<size_t>(kMaxN) * dim);
    for (auto& v : hw) v = h16(nd(rng) * 0.02f);
    for (auto& v : hx) v = h16(nd(rng));
    uint16_t* w = dmalloc<uint16_t>(hw.size());
    uint16_t* x = dmalloc<uint16_t>(hx.size());
    uint16_t* xs = dmalloc<uint16_t>(hx.size());
    h2d(w, hw);
    h2d(x, hx);
    const size_t tot = static_cast<size_t>(kMaxN) * lr;
    float* part = dmalloc<float>(4 * tot);
    float* down = dmalloc<float>(tot);
    float* lo_c = dmalloc<float>(tot);
    float* lo_s = dmalloc<float>(tot);
    uint16_t* l16_c = dmalloc<uint16_t>(tot);
    uint16_t* l16_s = dmalloc<uint16_t>(tot);
    bool ok_split = true, ok_single = true;
    for (const auto& segs : kSegmentSets) {
        const int total = std::accumulate(segs.begin(), segs.end(), 0);
        for (int mode = 0; mode < 3; ++mode) { /* 0 split-4, 1 single FP32 out, 2 single FP16 out */
            CHECK_HIP(hipMemsetAsync(lo_c, 0xA5, tot * 4, s));
            CHECK_HIP(hipMemsetAsync(l16_c, 0xA5, tot * 2, s));
            {
                SweepScope sc(segs, segs[0]);
                vegart::kernels::PrefillRowScope scope(&sc.params);
                if (mode == 0) {
                    CHECK_VEGA(vegart::kernels::launch_hc_down_silu_split4(handle, w, x, part, lo_c, l16_c, total, s));
                } else {
                    CHECK_VEGA(vegart::kernels::launch_hc_down_silu_single(handle, w, x, down, mode == 2, lo_c, l16_c,
                                                                           total, s));
                }
            }
            const auto c32 = d2h(lo_c, static_cast<size_t>(total) * lr);
            const auto c16 = d2h(l16_c, static_cast<size_t>(total) * lr);
            int lo = 0;
            for (int len : segs) {
                CHECK_HIP(hipMemcpyAsync(xs, x + static_cast<size_t>(lo) * dim, static_cast<size_t>(len) * dim * 2u,
                                         hipMemcpyDeviceToDevice, s));
                CHECK_HIP(hipMemsetAsync(lo_s, 0x5A, tot * 4, s));
                CHECK_HIP(hipMemsetAsync(l16_s, 0x5A, tot * 2, s));
                if (mode == 0) {
                    CHECK_VEGA(vegart::kernels::launch_hc_down_silu_split4(handle, w, xs, part, lo_s, l16_s, len, s));
                } else {
                    CHECK_VEGA(vegart::kernels::launch_hc_down_silu_single(handle, w, xs, down, mode == 2, lo_s, l16_s,
                                                                           len, s));
                }
                const auto s32 = d2h(lo_s, static_cast<size_t>(len) * lr);
                const auto s16 = d2h(l16_s, static_cast<size_t>(len) * lr);
                const bool same =
                    std::memcmp(c32.data() + static_cast<size_t>(lo) * lr, s32.data(), s32.size() * 4) == 0 &&
                    std::memcmp(c16.data() + static_cast<size_t>(lo) * lr, s16.data(), s16.size() * 2) == 0;
                if (!same) {
                    std::printf("    %s %s member %d DIFFERS from solo\n", mode == 0 ? "split-4" : "single",
                                seg_name(segs).c_str(), len);
                }
                (mode == 0 ? ok_split : ok_single) &= same;
                check(same, "HC down coalesced member rows bitwise == solo");
                lo += len;
            }
        }
    }
    std::printf("    split-4: %s; single FP32 / FP16 out: %s\n", ok_split ? "all members bitwise identical" : "DIFFERS",
                ok_single ? "all members bitwise identical" : "DIFFERS");
    /* The split-4 / single choice follows the class: a 1024-row sweep of 128-token members takes split-4 like its
     * members' solo sweeps, a 1024-row sweep of 512-token members too, and 2 x 384 members (768 > 640 rows) too. */
    for (const auto& segs : std::vector<std::vector<int>>{{128, 128, 128, 128, 128, 128, 128, 128}, {512, 512}, {384, 384}}) {
        const int total = std::accumulate(segs.begin(), segs.end(), 0);
        SweepScope sc(segs, segs[0]);
        vegart::kernels::PrefillRowScope scope(&sc.params);
        const int dec = vegart::kernels::prefill_decision_tokens(total);
        const bool ok = dec == segs[0] &&
                        vegart::kernels::hc_down_split4_wins(dec) == vegart::kernels::hc_down_split4_wins(segs[0]);
        std::printf("    decision %s (%d rows): class %d -> split-4 %s (plain %d rows: %s)\n", seg_name(segs).c_str(), total,
                    dec, vegart::kernels::hc_down_split4_wins(dec) ? "yes" : "no", total,
                    vegart::kernels::hc_down_split4_wins(total) ? "yes" : "no");
        check(ok, "HC down split-4 decision follows the member class");
    }
    check(vegart::kernels::prefill_decision_tokens(1024) == 1024, "no scope: decision tokens == n_tok");
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(xs), static_cast<void*>(part),
                    static_cast<void*>(down), static_cast<void*>(lo_c), static_cast<void*>(lo_s),
                    static_cast<void*>(l16_c), static_cast<void*>(l16_s)}) {
        CHECK_HIP(hipFree(p));
    }
}

/* ------------------------------------------------------------------------------------------------------------
 * 3. MMQ prefill.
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

size_t aos_block_bytes(Fmt f) {
    switch (f) {
        case Fmt::AosQ6K: case Fmt::PlanarQ6K: return sizeof(vegart::block_q6_K);
        case Fmt::Q5K: return sizeof(vegart::block_q5_K);
        case Fmt::Q4K: return sizeof(vegart::block_q4_K);
        case Fmt::IQ4XS: return sizeof(vegart::block_iq4_xs);
        default: return 0;
    }
}

struct DevW {
    std::vector<void*> allocs;
    MmqMat mat{};
};

/* Random weights of `fmt` with sane block scales (same construction as bench_mmq_prefill). */
DevW make_mmq_weights(Fmt fmt, int n_out, int n_in, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> dsc(0.0004f, 0.0016f);
    DevW d;
    if (fmt == Fmt::SoaQ80) {
        const size_t nblk = static_cast<size_t>(n_out) * (n_in / 32);
        std::vector<int8_t> qs(nblk * 32);
        std::vector<uint16_t> dd(nblk);
        std::uniform_int_distribution<int> q(-127, 127);
        for (auto& v : qs) v = static_cast<int8_t>(q(rng));
        for (auto& v : dd) v = h16(dsc(rng) * 4.0f);
        int8_t* dqs = dmalloc<int8_t>(qs.size());
        uint16_t* ddd = dmalloc<uint16_t>(dd.size());
        h2d(dqs, qs);
        h2d(ddd, dd);
        d.allocs = {dqs, ddd};
        d.mat = vegart::kernels::mmq_mat_soa_q80(
            VegaSoaQ80View{dqs, ddd, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out)});
        return d;
    }
    const size_t nb = static_cast<size_t>(n_out) * (n_in / 256);
    const size_t bb = aos_block_bytes(fmt);
    std::vector<uint8_t> aos(nb * bb);
    for (auto& v : aos) v = static_cast<uint8_t>(byte(rng));
    for (size_t i = 0; i < nb; ++i) {
        uint8_t* b = aos.data() + i * bb;
        if (fmt == Fmt::AosQ6K || fmt == Fmt::PlanarQ6K) {
            const uint16_t dh = h16(dsc(rng) * 0.25f);
            std::memcpy(b + 208, &dh, 2);
        } else if (fmt == Fmt::Q5K || fmt == Fmt::Q4K) {
            const uint16_t dh = h16(dsc(rng)), dm = h16(dsc(rng));
            std::memcpy(b, &dh, 2);
            std::memcpy(b + 2, &dm, 2);
        } else {
            const uint16_t dh = h16(dsc(rng) * 0.5f);
            std::memcpy(b, &dh, 2);
        }
    }
    if (fmt == Fmt::PlanarQ6K) {
        std::vector<uint8_t> ql(nb * 128), qh(nb * 64);
        std::vector<int8_t> sc(nb * 16);
        std::vector<uint16_t> dd(nb);
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t* b = aos.data() + i * bb;
            std::memcpy(&ql[i * 128], b, 128);
            std::memcpy(&qh[i * 64], b + 128, 64);
            std::memcpy(&sc[i * 16], b + 192, 16);
            std::memcpy(&dd[i], b + 208, 2);
        }
        uint8_t* dql = dmalloc<uint8_t>(ql.size());
        uint8_t* dqh = dmalloc<uint8_t>(qh.size());
        int8_t* dsc8 = dmalloc<int8_t>(sc.size());
        uint16_t* ddd = dmalloc<uint16_t>(dd.size());
        h2d(dql, ql);
        h2d(dqh, qh);
        h2d(dsc8, sc);
        h2d(ddd, dd);
        d.allocs = {dql, dqh, dsc8, ddd};
        d.mat = vegart::kernels::mmq_mat_planar_q6k(VegaPlanarQ6KView{
            reinterpret_cast<int32_t*>(dql), reinterpret_cast<int32_t*>(dqh), dsc8, ddd, static_cast<uint32_t>(n_in),
            static_cast<uint32_t>(n_out)});
        return d;
    }
    uint8_t* p = dmalloc<uint8_t>(aos.size());
    h2d(p, aos);
    d.allocs = {p};
    const uint32_t quant = (fmt == Fmt::AosQ6K) ? VEGA_QUANT_Q6_K
                         : (fmt == Fmt::Q5K)    ? VEGA_QUANT_Q5_K
                         : (fmt == Fmt::Q4K)    ? VEGA_QUANT_Q4_K
                                                : VEGA_QUANT_IQ4_XS;
    d.mat = vegart::kernels::mmq_mat_aos(quant, p, n_in, n_out);
    return d;
}

void test_mmq(hipStream_t s) {
    constexpr int kMaxN = 1024;
    std::printf("[MMQ] production tile dispatch, packed sweep vs solo member (FP32 and FP16 out)\n");
    struct Case { Fmt fmt; int n_out, n_in; };
    const std::vector<Case> cases = {
        {Fmt::SoaQ80, 2560, 6144}, {Fmt::PlanarQ6K, 1024, 2560}, {Fmt::AosQ6K, 1024, 2560},
        {Fmt::Q5K, 1024, 2560},    {Fmt::Q4K, 1024, 2560},       {Fmt::IQ4XS, 1024, 2560},
    };
    for (const auto& c : cases) {
        DevW dw = make_mmq_weights(c.fmt, c.n_out, c.n_in, 1234u + static_cast<uint32_t>(c.fmt));
        std::mt19937 rng(99u + static_cast<uint32_t>(c.fmt));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx(static_cast<size_t>(kMaxN) * c.n_in);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = nd(rng) * ((i % 97) == 5 ? 12.0f : 1.0f);
        float* x = dmalloc<float>(hx.size());
        h2d(x, hx);
        void* qc = dmalloc<uint8_t>(vegart::kernels::mmq_act_bytes(c.n_in, kMaxN));
        void* qs = dmalloc<uint8_t>(vegart::kernels::mmq_act_bytes(c.n_in, 512));
        const size_t ny = static_cast<size_t>(kMaxN) * c.n_out;
        float* yc = dmalloc<float>(ny);
        float* ys = dmalloc<float>(ny);
        bool ok = true;
        for (int f16 = 0; f16 < (c.fmt == Fmt::SoaQ80 ? 2 : 1); ++f16) {
            MmqMat m = dw.mat;
            m.y_f16 = static_cast<uint32_t>(f16);
            const size_t esz = f16 ? 2u : 4u;
            for (const auto& segs : kSegmentSets) {
                const int total = std::accumulate(segs.begin(), segs.end(), 0);
                const MmqAct ac = vegart::kernels::mmq_act_carve(qc, c.n_in, total);
                CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_mmq(x, c.n_in, c.n_in, total, ac, s));
                CHECK_HIP(hipMemsetAsync(yc, 0xA5, ny * 4, s));
                {
                    SweepScope sc(segs, segs[0]);
                    vegart::kernels::PrefillRowScope scope(&sc.params);
                    CHECK_VEGA(vegart::kernels::launch_mmq_prefill(m, ac, yc, total, s));
                }
                const auto hc = d2h(reinterpret_cast<uint8_t*>(yc), static_cast<size_t>(total) * c.n_out * esz);
                int lo = 0;
                for (int len : segs) {
                    const MmqAct as = vegart::kernels::mmq_act_carve(qs, c.n_in, len);
                    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_mmq(x + static_cast<size_t>(lo) * c.n_in, c.n_in,
                                                                         c.n_in, len, as, s));
                    CHECK_HIP(hipMemsetAsync(ys, 0x5A, ny * 4, s));
                    CHECK_VEGA(vegart::kernels::launch_mmq_prefill(m, as, ys, len, s));
                    const auto hs = d2h(reinterpret_cast<uint8_t*>(ys), static_cast<size_t>(len) * c.n_out * esz);
                    const bool same = std::memcmp(hc.data() + static_cast<size_t>(lo) * c.n_out * esz, hs.data(),
                                                  hs.size()) == 0;
                    if (!same) {
                        std::printf("    %s %s %s member %d DIFFERS from solo\n", fmt_name(c.fmt), f16 ? "f16" : "f32",
                                    seg_name(segs).c_str(), len);
                    }
                    ok = ok && same;
                    check(same, "MMQ coalesced member rows bitwise == solo");
                    lo += len;
                }
            }
        }
        std::printf("    %-12s %5d x %5d: %s\n", fmt_name(c.fmt), c.n_out, c.n_in,
                    ok ? "all members bitwise identical" : "DIFFERS");
        for (void* p : dw.allocs) CHECK_HIP(hipFree(p));
        for (void* p : {static_cast<void*>(x), qc, qs, static_cast<void*>(yc), static_cast<void*>(ys)}) {
            CHECK_HIP(hipFree(p));
        }
    }
}

/* ------------------------------------------------------------------------------------------------------------
 * 4. Routed MoE prefill (small-batch path and tiled i8w2 auto schedule).
 * ------------------------------------------------------------------------------------------------------------ */
constexpr int kEmbd = 2560;
constexpr int kFf = 640;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kTemplates = 8;

struct Experts {
    uint8_t* d_blobs = nullptr;
    uint64_t* d_ptrs = nullptr;
    size_t gu_rb = 0, dn_rb = 0, up_off = 0, dn_off = 0;
};

size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

/* IQ3_S gate/up + IQ4_XS down (both 256-element superblocks with the FP16 scale at offset 0). Only kTemplates
 * distinct expert blobs; the 512 expert pointers cycle through them. */
Experts make_experts(uint64_t seed) {
    constexpr int kGuBlock = 110, kDnBlock = 136;
    Experts ex;
    ex.gu_rb = static_cast<size_t>(kEmbd / 256) * kGuBlock;
    ex.dn_rb = static_cast<size_t>(kFf / 256) * kDnBlock;
    ex.up_off = align256(static_cast<size_t>(kFf) * ex.gu_rb);
    ex.dn_off = align256(ex.up_off + static_cast<size_t>(kFf) * ex.gu_rb);
    const size_t stride = align256(ex.dn_off + static_cast<size_t>(kEmbd) * ex.dn_rb);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.004f, 0.03f);
    std::vector<uint8_t> blobs(static_cast<size_t>(kTemplates) * stride, 0u);
    auto fill = [&](uint8_t* dst, int rows, size_t rb, int bbytes) {
        for (int r = 0; r < rows; ++r) {
            uint8_t* row = dst + static_cast<size_t>(r) * rb;
            for (size_t i = 0; i < rb; ++i) row[i] = static_cast<uint8_t>(byte(rng));
            for (size_t b = 0; b < rb / static_cast<size_t>(bbytes); ++b) {
                const uint16_t h = h16(scale(rng));
                std::memcpy(row + b * static_cast<size_t>(bbytes), &h, 2);
            }
        }
    };
    for (int t = 0; t < kTemplates; ++t) {
        uint8_t* b = blobs.data() + static_cast<size_t>(t) * stride;
        fill(b, kFf, ex.gu_rb, kGuBlock);
        fill(b + ex.up_off, kFf, ex.gu_rb, kGuBlock);
        fill(b + ex.dn_off, kEmbd, ex.dn_rb, kDnBlock);
    }
    ex.d_blobs = dmalloc<uint8_t>(blobs.size());
    h2d(ex.d_blobs, blobs);
    std::vector<uint64_t> ptrs(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        ptrs[e] = reinterpret_cast<uint64_t>(ex.d_blobs + static_cast<size_t>(e % kTemplates) * stride);
    }
    ex.d_ptrs = dmalloc<uint64_t>(kExperts);
    h2d(ex.d_ptrs, ptrs);
    return ex;
}

/* Top-10 distinct experts per token with a mild Zipf skew. */
std::vector<int32_t> route(int n_tok, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> logw(kExperts);
    for (int e = 0; e < kExperts; ++e) logw[e] = -0.6 * std::log(static_cast<double>((e * 131) % kExperts + 1));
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

struct MoeOut {
    std::vector<float> out; /* per routed entry: kEmbd */
};

/* Runs the production MoE prefill on `n_tok` tokens (`ids`, `xf` rows), optionally inside a coalesced scope. */
MoeOut run_moe(const Experts& ex, const int32_t* ids, const float* xf, int n_tok, const SweepScope* scope,
               hipStream_t s) {
    const int entries = n_tok * kTopK;
    const int max_groups = std::min(kExperts, entries);
    int32_t* d_ids = dmalloc<int32_t>(static_cast<size_t>(entries));
    int32_t* d_gs = dmalloc<int32_t>(kExperts + 1);
    int32_t* d_ng = dmalloc<int32_t>(1);
    int32_t* d_et = dmalloc<int32_t>(static_cast<size_t>(entries));
    int32_t* d_ed = dmalloc<int32_t>(static_cast<size_t>(entries));
    int32_t* d_to = dmalloc<int32_t>(kExperts + 1);
    uint64_t* d_gp = dmalloc<uint64_t>(kExperts);
    float* d_x = dmalloc<float>(static_cast<size_t>(n_tok) * kEmbd);
    block_q8_1* d_xq = dmalloc<block_q8_1>(static_cast<size_t>(n_tok) * (kEmbd / 32));
    const size_t hq_n = static_cast<size_t>(entries) * (kFf / 32);
    block_q8_1* d_hq = dmalloc<block_q8_1>(hq_n);
    float* d_out = dmalloc<float>(static_cast<size_t>(entries) * kEmbd);
    CHECK_HIP(hipMemcpy(d_ids, ids, static_cast<size_t>(entries) * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, xf, static_cast<size_t>(n_tok) * kEmbd * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemsetAsync(d_hq, 0xA5, hq_n * sizeof(block_q8_1), s));
    CHECK_HIP(hipMemsetAsync(d_out, 0xA5, static_cast<size_t>(entries) * kEmbd * 4, s));
    CHECK_VEGA(vegart::kernels::launch_group_routed_experts(d_ids, n_tok, kTopK, kExperts, ex.d_ptrs, d_gp, d_gs, d_ng,
                                                            d_et, d_ed, s));
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_f32scale(d_x, d_xq, static_cast<int64_t>(n_tok) * kEmbd, s));
    {
        vegart::kernels::PrefillRowScope row_scope(scope ? &scope->params : nullptr);
        CHECK_VEGA(vegart::kernels::launch_moe_prefill_i8w2_impl(
            vegart::kernels::moe_prefill_impl_default(), VEGA_QUANT_IQ3_S, VEGA_QUANT_IQ4_XS, d_gp, d_gs, d_ng, d_et,
            d_ed, d_xq, d_hq, d_out, d_to, entries, max_groups, kEmbd, kFf, ex.gu_rb, ex.dn_rb, ex.up_off, ex.dn_off,
            s));
    }
    MoeOut r;
    r.out = d2h(d_out, static_cast<size_t>(entries) * kEmbd);
    for (void* p : {static_cast<void*>(d_ids), static_cast<void*>(d_gs), static_cast<void*>(d_ng),
                    static_cast<void*>(d_et), static_cast<void*>(d_ed), static_cast<void*>(d_to),
                    static_cast<void*>(d_gp), static_cast<void*>(d_x), static_cast<void*>(d_xq),
                    static_cast<void*>(d_hq), static_cast<void*>(d_out)}) {
        CHECK_HIP(hipFree(p));
    }
    return r;
}

void test_moe(hipStream_t s) {
    std::printf("[MoE] routed prefill (IQ3_S gate/up + IQ4_XS down, schedule %d), per-entry coalesced vs solo\n",
                vegart::kernels::moe_prefill_impl_default());
    Experts ex = make_experts(42u);
    /* Small-batch class (<= 128-token members, up to 8 x 128 = 1024 rows) and tiled class (129 .. 512). */
    const std::vector<std::vector<int>> sets = {
        {64, 100}, {128, 128, 128, 128, 128, 128, 128, 128}, {80, 96, 112, 70}, {200, 312}, {256, 256, 512}, {129, 383},
    };
    for (const auto& segs : sets) {
        const int total = std::accumulate(segs.begin(), segs.end(), 0);
        std::vector<int32_t> ids;
        std::vector<float> xf;
        std::mt19937_64 rng(7u + static_cast<uint64_t>(total));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < segs.size(); ++i) {
            const auto r = route(segs[i], 1000u + i * 17u + static_cast<uint64_t>(segs[i]));
            ids.insert(ids.end(), r.begin(), r.end());
        }
        xf.resize(static_cast<size_t>(total) * kEmbd);
        for (auto& v : xf) v = nd(rng);
        const SweepScope sc(segs, segs[0]);
        const MoeOut co = run_moe(ex, ids.data(), xf.data(), total, &sc, s);
        const MoeOut plain = run_moe(ex, ids.data(), xf.data(), total, nullptr, s);
        bool ok = true;
        bool plain_ok = true;
        int lo = 0;
        for (int len : segs) {
            const MoeOut so = run_moe(ex, ids.data() + static_cast<size_t>(lo) * kTopK,
                                      xf.data() + static_cast<size_t>(lo) * kEmbd, len, nullptr, s);
            const size_t e0 = static_cast<size_t>(lo) * kTopK, ne = static_cast<size_t>(len) * kTopK;
            /* `out` is written per routed entry through `ent_dst` (= token * top_k + k); `hq_scratch` is in
             * expert-group order, which depends on the whole sweep's routing, so it is not compared. */
            const bool same = std::memcmp(co.out.data() + e0 * kEmbd, so.out.data(), ne * kEmbd * 4) == 0;
            plain_ok = plain_ok && std::memcmp(plain.out.data() + e0 * kEmbd, so.out.data(), ne * kEmbd * 4) == 0;
            if (!same) std::printf("    %s member %d DIFFERS from solo\n", seg_name(segs).c_str(), len);
            ok = ok && same;
            check(same, "MoE coalesced member entries bitwise == solo");
            lo += len;
        }
        std::printf("    %-34s %4d rows (class %3d, %s): %s; plain merged %s\n", seg_name(segs).c_str(), total, segs[0],
                    segs[0] <= 128 ? "small" : "tiled", ok ? "bitwise identical" : "DIFFERS",
                    plain_ok ? "identical" : "differs");
    }
    CHECK_HIP(hipFree(ex.d_ptrs));
    CHECK_HIP(hipFree(ex.d_blobs));
}

/* ------------------------------------------------------------------------------------------------------------
 * 5. Sub-64 class (mmvq / fdot2 path): row-parallel launchers whose column chunking (16 / 12 / 8 / 4 / 2 / 1) depends
 *    on the sweep size. A packed sweep of sub-64 members (e.g. 8 x 58-token second halves, 8 x 6-token tails after a
 *    MessageBoundary cut) must give every column the bits its solo sweep gives it.
 * ------------------------------------------------------------------------------------------------------------ */
const std::vector<std::vector<int>> kSub64Sets = {
    {58, 58, 58, 58, 58, 58, 58, 58}, {6, 6, 6, 6, 6, 6, 6, 6}, {40, 63, 33}, {1, 2, 3, 5, 8, 13, 7}, {9, 17, 25},
    {63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63},
};

/* Runs `launch(x_rows_offset, y_rows_offset, ncols)` for the packed sweep and for every member alone (inputs copied to
 * offset 0 by the launcher lambda through `col0`), then compares `y_row_bytes` per output row. */
template <class Launch>
bool sub64_case(const char* name, size_t y_row_bytes, Launch&& launch, std::vector<uint8_t> (*fetch)(int, size_t),
                size_t /*unused*/ = 0) {
    bool ok = true;
    for (const auto& segs : kSub64Sets) {
        const int total = std::accumulate(segs.begin(), segs.end(), 0);
        launch(/*col0=*/0, total, /*solo=*/false);
        const auto merged = fetch(total, y_row_bytes);
        int lo = 0;
        for (int len : segs) {
            launch(lo, len, /*solo=*/true);
            const auto solo = fetch(len, y_row_bytes);
            const bool same = std::memcmp(merged.data() + static_cast<size_t>(lo) * y_row_bytes, solo.data(),
                                          static_cast<size_t>(len) * y_row_bytes) == 0;
            if (!same) std::printf("    %s %s member %d (cols %d..%d) DIFFERS from solo\n", name, seg_name(segs).c_str(), len, lo, lo + len);
            ok = ok && same;
            check(same, "sub-64 coalesced member columns bitwise == solo");
            lo += len;
        }
    }
    std::printf("    %-34s %s\n", name, ok ? "all members bitwise identical" : "DIFFERS");
    return ok;
}

uint8_t* g_sub64_y = nullptr; /* output buffer read back by `fetch_sub64` */
std::vector<uint8_t> fetch_sub64(int rows, size_t row_bytes) {
    return d2h(g_sub64_y, static_cast<size_t>(rows) * row_bytes);
}

void test_sub64(hipStream_t s) {
    std::printf("[sub-64] mmvq / BF16 mmvf / dot1 / HC fdot2 column chunking, packed sweep vs solo member\n");
    constexpr int kMaxCols = 1024;
    constexpr int kIn = 2560;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx(static_cast<size_t>(kMaxCols) * 6144);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = nd(rng) * ((i % 97) == 5 ? 12.0f : 1.0f);
    float* x = dmalloc<float>(hx.size());
    h2d(x, hx);
    /* Q8_1 activations for K = 640 / 2560 / 6144 (row-major per token). */
    auto quant = [&](int k) {
        block_q8_1* q = dmalloc<block_q8_1>(static_cast<size_t>(kMaxCols) * (k / 32));
        float* tmp = dmalloc<float>(static_cast<size_t>(kMaxCols) * k);
        CHECK_HIP(hipMemcpy(tmp, x, static_cast<size_t>(kMaxCols) * k * 4, hipMemcpyDeviceToDevice));
        CHECK_VEGA(launch_quantize_q8_1(tmp, q, static_cast<int64_t>(kMaxCols) * k, s));
        CHECK_HIP(hipStreamSynchronize(s));
        CHECK_HIP(hipFree(tmp));
        return q;
    };
    block_q8_1* q640 = quant(640);
    block_q8_1* q2560 = quant(2560);
    block_q8_1* q6144 = quant(6144);
    block_q8_1* qsolo = dmalloc<block_q8_1>(static_cast<size_t>(kMaxCols) * (6144 / 32));
    g_sub64_y = dmalloc<uint8_t>(static_cast<size_t>(kMaxCols) * 12288 * 4);
    float* y = reinterpret_cast<float*>(g_sub64_y);
    /* Copies member columns [col0, col0 + n) of `q` (K = k) to `qsolo` and returns it, or returns `q` for the sweep. */
    auto cols = [&](const block_q8_1* q, int k, int col0, int n, bool solo) -> const block_q8_1* {
        if (!solo) return q;
        const size_t per = static_cast<size_t>(k / 32);
        CHECK_HIP(hipMemcpyAsync(qsolo, q + static_cast<size_t>(col0) * per, static_cast<size_t>(n) * per * sizeof(block_q8_1),
                                 hipMemcpyDeviceToDevice, s));
        return qsolo;
    };

    /* (a) AoS mmvq (`launch_mmvq_wave64`) for the shipped dense formats. */
    for (Fmt f : {Fmt::AosQ6K, Fmt::Q5K, Fmt::Q4K, Fmt::IQ4XS}) {
        constexpr int kOut = 1024;
        DevW dw = make_mmq_weights(f, kOut, kIn, 77u + static_cast<uint32_t>(f));
        const uint32_t qt = (f == Fmt::AosQ6K) ? VEGA_QUANT_Q6_K : (f == Fmt::Q5K) ? VEGA_QUANT_Q5_K
                          : (f == Fmt::Q4K) ? VEGA_QUANT_Q4_K : VEGA_QUANT_IQ4_XS;
        std::string name = std::string("mmvq_wave64 ") + fmt_name(f);
        sub64_case(name.c_str(), kOut * 4u, [&](int col0, int n, bool solo) {
            CHECK_HIP(hipMemsetAsync(y, 0xA5, static_cast<size_t>(n) * kOut * 4, s));
            CHECK_VEGA(launch_mmvq_wave64(qt, dw.allocs[0], cols(q2560, kIn, col0, n, solo), y, kIn, kOut, n, s));
        }, fetch_sub64);
        for (void* p : dw.allocs) CHECK_HIP(hipFree(p));
    }
    /* Q8_0 AoS (34-byte blocks, FP16 scale first). */
    {
        constexpr int kOut = 1024;
        std::vector<uint8_t> hw(static_cast<size_t>(kOut) * (kIn / 32) * 34);
        std::mt19937 r8(3);
        std::uniform_int_distribution<int> b(0, 255);
        for (auto& v : hw) v = static_cast<uint8_t>(b(r8));
        for (size_t blk = 0; blk < hw.size() / 34; ++blk) {
            const uint16_t d = h16(0.001f + 0.0001f * static_cast<float>(blk % 7));
            std::memcpy(&hw[blk * 34], &d, 2);
        }
        uint8_t* w = dmalloc<uint8_t>(hw.size());
        h2d(w, hw);
        sub64_case("mmvq_wave64 Q8_0", kOut * 4u, [&](int col0, int n, bool solo) {
            CHECK_HIP(hipMemsetAsync(y, 0xA5, static_cast<size_t>(n) * kOut * 4, s));
            CHECK_VEGA(launch_mmvq_wave64(VEGA_QUANT_Q8_0, w, cols(q2560, kIn, col0, n, solo), y, kIn, kOut, n, s));
        }, fetch_sub64);
        CHECK_HIP(hipFree(w));
    }
    /* (b) planar Q6_K and SoA Q8_0 (small-K and large-K kernels), SoA moe-combine (variant 0). */
    {
        DevW pl = make_mmq_weights(Fmt::PlanarQ6K, 10240, kIn, 91u);
        VegaPlanarQ6KView v{};
        v.ql = reinterpret_cast<int32_t*>(pl.allocs[0]);
        v.qh = reinterpret_cast<int32_t*>(pl.allocs[1]);
        v.scales = static_cast<int8_t*>(pl.allocs[2]);
        v.d = static_cast<uint16_t*>(pl.allocs[3]);
        v.n_in = kIn;
        v.n_out = 10240;
        sub64_case("mmvq_planar_q6k 10240 x 2560", 10240u * 4u, [&](int col0, int n, bool solo) {
            CHECK_HIP(hipMemsetAsync(y, 0xA5, static_cast<size_t>(n) * 10240 * 4, s));
            CHECK_VEGA(launch_mmvq_planar_q6k(v, cols(q2560, kIn, col0, n, solo), y, n, nullptr, 0, s));
        }, fetch_sub64);
        for (void* p : pl.allocs) CHECK_HIP(hipFree(p));
    }
    for (int k : {640, 6144}) {
        DevW so = make_mmq_weights(Fmt::SoaQ80, 2560, k, 93u + static_cast<uint32_t>(k));
        const VegaSoaQ80View v{static_cast<int8_t*>(so.allocs[0]), static_cast<uint16_t*>(so.allocs[1]),
                               static_cast<uint32_t>(k), 2560u};
        block_q8_1* qk = (k == 640) ? q640 : q6144;
        const std::string name = "mmvq_soa_q80 2560 x " + std::to_string(k);
        sub64_case(name.c_str(), 2560u * 4u, [&](int col0, int n, bool solo) {
            CHECK_HIP(hipMemsetAsync(y, 0xA5, static_cast<size_t>(n) * 2560 * 4, s));
            CHECK_VEGA(launch_mmvq_soa_q80(v, cols(qk, k, col0, n, solo), y, n, s));
        }, fetch_sub64);
        if (k == 640) {
            /* shexp down + routed-expert combine: dst[t] = gate[t] * W x[t] + sum_k w[t, k] * expert_out[t * 10 + k]. */
            std::vector<float> heo(static_cast<size_t>(kMaxCols) * 10 * 2560), hwk(static_cast<size_t>(kMaxCols) * 10),
                hg(kMaxCols);
            for (auto& e : heo) e = nd(rng);
            for (auto& e : hwk) e = std::fabs(nd(rng)) * 0.1f;
            for (auto& e : hg) e = nd(rng);
            float* eo = dmalloc<float>(heo.size());
            float* wk = dmalloc<float>(hwk.size());
            float* g = dmalloc<float>(hg.size());
            h2d(eo, heo);
            h2d(wk, hwk);
            h2d(g, hg);
            sub64_case("mmvq_soa_q80_moe_combine 2560 x 640", 2560u * 4u, [&](int col0, int n, bool solo) {
                CHECK_HIP(hipMemsetAsync(y, 0xA5, static_cast<size_t>(n) * 2560 * 4, s));
                const size_t o = solo ? static_cast<size_t>(col0) : 0u;
                CHECK_VEGA(launch_mmvq_soa_q80_moe_combine_impl(0, v, cols(qk, k, col0, n, solo), eo + o * 10 * 2560,
                                                                wk + o * 10, 10, g + o, y, n, s));
            }, fetch_sub64);
            CHECK_HIP(hipFree(eo));
            CHECK_HIP(hipFree(wk));
            CHECK_HIP(hipFree(g));
        }
        for (void* p : so.allocs) CHECK_HIP(hipFree(p));
    }
    /* (c) BF16 router / indexer-query mmvf (with and without the aux shared-gate row) and the dot1 batches. */
    {
        constexpr int kROut = 512;
        std::vector<uint16_t> hw(static_cast<size_t>(kROut) * kIn), ha(kIn);
        for (auto& v : hw) v = vegart::bf16_from_f32(nd(rng) * 0.02f);
        for (auto& v : ha) v = vegart::bf16_from_f32(nd(rng) * 0.02f);
        uint16_t* w = dmalloc<uint16_t>(hw.size());
        uint16_t* a = dmalloc<uint16_t>(ha.size());
        h2d(w, hw);
        h2d(a, ha);
        float* ya = dmalloc<float>(kMaxCols);
        uint16_t* x16 = dmalloc<uint16_t>(static_cast<size_t>(kMaxCols) * kIn);
        CHECK_VEGA(launch_f32_to_f16(x, x16, static_cast<int64_t>(kMaxCols) * kIn, s));
        for (int aux = 0; aux < 2; ++aux) {
            sub64_case(aux ? "bf16_mmvf 512 x 2560 + aux row" : "bf16_mmvf 512 x 2560", kROut * 4u,
                       [&](int col0, int n, bool solo) {
                CHECK_HIP(hipMemsetAsync(y, 0xA5, static_cast<size_t>(n) * kROut * 4, s));
                const float* xc = x + (solo ? static_cast<size_t>(col0) * kIn : 0u);
                CHECK_VEGA(launch_bf16_mmvf_wave64(xc, kIn, w, y, kROut, kIn, kROut, n, aux ? a : nullptr,
                                                   aux ? ya : nullptr, 1, s));
            }, fetch_sub64);
        }
        sub64_case("bf16_dot1_batch 2560", 4u, [&](int col0, int n, bool solo) {
            CHECK_HIP(hipMemsetAsync(y, 0xA5, static_cast<size_t>(n) * 4, s));
            CHECK_VEGA(launch_bf16_dot1_batch(x + (solo ? static_cast<size_t>(col0) * kIn : 0u), a, y, kIn, n, s));
        }, fetch_sub64);
        sub64_case("bf16_dot1_f16_batch 2560", 4u, [&](int col0, int n, bool solo) {
            CHECK_HIP(hipMemsetAsync(y, 0xA5, static_cast<size_t>(n) * 4, s));
            CHECK_VEGA(launch_bf16_dot1_f16_batch(x16 + (solo ? static_cast<size_t>(col0) * kIn : 0u), a, y, kIn, n, s));
        }, fetch_sub64);
        for (void* p : {static_cast<void*>(w), static_cast<void*>(a), static_cast<void*>(ya), static_cast<void*>(x16)}) {
            CHECK_HIP(hipFree(p));
        }
    }
    /* (d) HC step fdot2 batch (production 4-kernel fast path + fused Q8_1 of `mixed`), in place on `r`. */
    {
        const int hd = vegart::kHcDim, lr = vegart::kHcLr;
        std::vector<float> hr(static_cast<size_t>(kMaxCols) * hd), hwn(hd);
        std::vector<uint16_t> hwd(static_cast<size_t>(lr) * hd), hwu(static_cast<size_t>(hd) * lr), hwi(4 * hd);
        for (auto& v : hr) v = nd(rng) * 0.8f;
        for (auto& v : hwn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : hwd) v = h16(nd(rng) * 0.05f);
        for (auto& v : hwu) v = h16(nd(rng) * 0.05f);
        for (auto& v : hwi) v = h16(nd(rng) * 0.05f);
        float* r0 = dmalloc<float>(hr.size());
        float* r = dmalloc<float>(hr.size());
        float* wn = dmalloc<float>(hd);
        uint16_t* wd = dmalloc<uint16_t>(hwd.size());
        uint16_t* wu = dmalloc<uint16_t>(hwu.size());
        uint16_t* wi = dmalloc<uint16_t>(hwi.size());
        h2d(r0, hr);
        h2d(wn, hwn);
        h2d(wd, hwd);
        h2d(wu, hwu);
        h2d(wi, hwi);
        float* rs = dmalloc<float>(static_cast<size_t>(kMaxCols) * 4);
        float* lo = dmalloc<float>(static_cast<size_t>(kMaxCols) * lr);
        float* inj = dmalloc<float>(static_cast<size_t>(kMaxCols) * 4);
        float* mixed = dmalloc<float>(static_cast<size_t>(kMaxCols) * kIn);
        block_q8_1* q8m = dmalloc<block_q8_1>(static_cast<size_t>(kMaxCols) * (kIn / 32));
        float* xn = dmalloc<float>(16 * static_cast<size_t>(hd));
        uint16_t* xn16 = dmalloc<uint16_t>(16 * static_cast<size_t>(hd));
        float* part = dmalloc<float>(10 * 16 * static_cast<size_t>(lr + 4));
        float* gtmp = dmalloc<float>(16 * static_cast<size_t>(hd));
        uint16_t* lo16 = dmalloc<uint16_t>(16 * static_cast<size_t>(lr));
        /* Output row: r (hd floats) | rs (4) | lo (lr) | inject (4) | mixed (kIn) | q8 (kIn / 32 blocks). */
        const size_t row = (static_cast<size_t>(hd) + 4 + lr + 4 + kIn) * 4 + (kIn / 32) * sizeof(block_q8_1);
        std::vector<uint8_t> packed;
        auto run = [&](int col0, int n, bool solo) {
            const size_t o = solo ? static_cast<size_t>(col0) : 0u;
            CHECK_HIP(hipMemcpyAsync(r, r0 + o * hd, static_cast<size_t>(n) * hd * 4, hipMemcpyDeviceToDevice, s));
            vegart::kernels::HcStepArgs a{};
            a.r_in = r; a.r_out = r; a.w_norm = wn; a.w_down = wd; a.w_up = wu; a.w_inject = wi;
            a.rs = rs; a.lo = lo; a.inject_out = inj; a.mixed = mixed; a.q8_mixed = q8m;
            a.eps = 1e-6f; a.apply_prev = 0; a.weights_are_f16 = 1;
            CHECK_VEGA(vegart::kernels::launch_hc_step_batch(a, n, xn, part, s, xn16, gtmp, lo16));
            const auto hr_ = d2h(r, static_cast<size_t>(n) * hd);
            const auto hrs = d2h(rs, static_cast<size_t>(n) * 4);
            const auto hlo = d2h(lo, static_cast<size_t>(n) * lr);
            const auto hin = d2h(inj, static_cast<size_t>(n) * 4);
            const auto hmx = d2h(mixed, static_cast<size_t>(n) * kIn);
            const auto hq = d2h(reinterpret_cast<uint8_t*>(q8m), static_cast<size_t>(n) * (kIn / 32) * sizeof(block_q8_1));
            packed.assign(static_cast<size_t>(n) * row, 0u);
            for (int t = 0; t < n; ++t) {
                uint8_t* p = packed.data() + static_cast<size_t>(t) * row;
                auto put = [&](const void* src, size_t bytes) { std::memcpy(p, src, bytes); p += bytes; };
                put(hr_.data() + static_cast<size_t>(t) * hd, static_cast<size_t>(hd) * 4);
                put(hrs.data() + static_cast<size_t>(t) * 4, 16);
                put(hlo.data() + static_cast<size_t>(t) * lr, static_cast<size_t>(lr) * 4);
                put(hin.data() + static_cast<size_t>(t) * 4, 16);
                put(hmx.data() + static_cast<size_t>(t) * kIn, static_cast<size_t>(kIn) * 4);
                put(hq.data() + static_cast<size_t>(t) * (kIn / 32) * sizeof(block_q8_1), (kIn / 32) * sizeof(block_q8_1));
            }
        };
        static std::vector<uint8_t>* g_packed = nullptr;
        g_packed = &packed;
        sub64_case("hc_step_batch fdot2 (fast path + q8)", row, run,
                   [](int, size_t) { return *g_packed; });
        for (void* p : {static_cast<void*>(r0), static_cast<void*>(r), static_cast<void*>(wn), static_cast<void*>(wd),
                        static_cast<void*>(wu), static_cast<void*>(wi), static_cast<void*>(rs), static_cast<void*>(lo),
                        static_cast<void*>(inj), static_cast<void*>(mixed), static_cast<void*>(q8m), static_cast<void*>(xn),
                        static_cast<void*>(xn16), static_cast<void*>(part), static_cast<void*>(gtmp),
                        static_cast<void*>(lo16)}) {
            CHECK_HIP(hipFree(p));
        }
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(q640), static_cast<void*>(q2560), static_cast<void*>(q6144),
                    static_cast<void*>(qsolo), static_cast<void*>(g_sub64_y)}) {
        CHECK_HIP(hipFree(p));
    }
}

} /* namespace */

int main() {
    int dev = 0;
    if (const char* d = std::getenv("VEGART_TEST_DEVICE")) dev = std::atoi(d);
    CHECK_HIP(hipSetDevice(dev));
    hipStream_t s;
    CHECK_HIP(hipStreamCreate(&s));
    void* handle = nullptr;
    CHECK_VEGA(vegart_rocblas_create(dev, &handle));
    test_rocblas(handle, s);
    test_hc_down(handle, s);
    test_mmq(s);
    test_moe(s);
    test_sub64(s);
    CHECK_HIP(hipStreamSynchronize(s));
    CHECK_VEGA(vegart_rocblas_destroy(dev, handle));
    CHECK_HIP(hipStreamDestroy(s));
    std::printf("test_coalesced_batch_invariance: %d / %d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
