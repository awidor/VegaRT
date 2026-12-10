/*
 * VegaRT M14 `qsa_attn_prefill12_v3` microbenchmark + bitwise A/B (`launch_qsa_attn_prefill12_v3` q_variant 0 / 1).
 *
 *   bench_qsa_prefill                 time both variants at 1,024 queries x 2,048 top-K cells (8k context) and a
 *                                     causal 1,024-token chunk, then compare outputs bitwise
 *   bench_qsa_prefill --parity-only   bitwise A/B only
 *
 * Timing is only meaningful on an otherwise idle GPU.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vegart;
using namespace vegart::kernels;

#define CHECK_HIP(x)                                                                            \
    do {                                                                                        \
        hipError_t e_ = (x);                                                                    \
        if (e_ != hipSuccess) {                                                                 \
            std::fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                       \
        }                                                                                       \
    } while (0)
#define CHECK_VEGA(x)                                                                           \
    do {                                                                                        \
        VegaStatus s_ = (x);                                                                    \
        if (s_ != VEGA_OK) {                                                                    \
            std::fprintf(stderr, "VEGA %d at %s:%d\n", static_cast<int>(s_), __FILE__, __LINE__); \
            std::exit(2);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

struct Case {
    const char* name;
    int n_q;
    int ctx;    /* cells in the KV pool */
    bool topk;  /* true: 2,048 random cells per query; false: causal widths pos + 1 */
};

template <typename T>
T* dmalloc(size_t n) {
    T* p = nullptr;
    CHECK_HIP(hipMalloc(&p, n * sizeof(T)));
    return p;
}

int run_case(const Case& c, bool parity_only, hipStream_t s) {
    const int cap = kIdxTopKCap;
    const int pages = (c.ctx + 3) / 4;
    K8V4BlockLayoutDev layout{1u, kK8RowBytes, kV4RowBytes, kIdxPageBytes};
    const int blocks = (pages + 15) / 16 + 1;
    std::mt19937 rng(1234u + static_cast<uint32_t>(c.ctx));
    std::vector<uint8_t> h_kv(static_cast<size_t>(blocks) * layout.total_block_bytes());
    for (auto& b : h_kv) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::uniform_real_distribution<float> usc(0.004f, 0.012f), vscd(0.02f, 0.05f);
    for (int p = 0; p < pages; ++p) {
        for (int sl = 0; sl < 4; ++sl) {
            uint8_t* kr = h_kv.data() + layout.k_row_offset_page(p, 0, sl);
            for (int g = 0; g < 8; ++g) {
                const uint16_t k = f16_from_f32(usc(rng));
                std::memcpy(kr + g * kK8GroupBytes, &k, 2);
            }
            uint8_t* vr = h_kv.data() + layout.v_row_offset_page(p, 0, sl);
            for (int g = 0; g < 16; ++g) {
                const uint16_t v = f16_from_f32(vscd(rng));
                std::memcpy(vr + g * kV4GroupBytes, &v, 2);
            }
        }
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_q(static_cast<size_t>(c.n_q) * kQsaNHead * kQsaHeadDim), h_g(h_q.size());
    for (auto& v : h_q) v = nd(rng) * 0.5f;
    for (auto& v : h_g) v = nd(rng);
    std::vector<uint32_t> h_pt(pages), h_pt_off{0u, static_cast<uint32_t>(pages)}, h_seq(c.n_q, 0u);
    for (int p = 0; p < pages; ++p) h_pt[p] = static_cast<uint32_t>(p);
    std::vector<int32_t> h_cells(static_cast<size_t>(c.n_q) * cap, 0), h_w(c.n_q);
    std::vector<int32_t> all(c.ctx);
    for (int i = 0; i < c.ctx; ++i) all[i] = i;
    long long cells_total = 0;
    for (int qi = 0; qi < c.n_q; ++qi) {
        if (c.topk) {
            std::shuffle(all.begin(), all.end(), rng);
            std::vector<int32_t> sel(all.begin(), all.begin() + 2048);
            std::sort(sel.begin(), sel.end());
            h_w[qi] = 2048;
            std::copy(sel.begin(), sel.end(), h_cells.begin() + static_cast<size_t>(qi) * cap);
        } else {
            const int w = std::min(cap, qi + 1);
            h_w[qi] = w;
            for (int j = 0; j < w; ++j) h_cells[static_cast<size_t>(qi) * cap + j] = j;
        }
        cells_total += h_w[qi];
    }
    uint8_t* d_kv = dmalloc<uint8_t>(h_kv.size());
    float* d_q = dmalloc<float>(h_q.size());
    float* d_g = dmalloc<float>(h_g.size());
    uint16_t* d_o0 = dmalloc<uint16_t>(h_q.size());
    uint16_t* d_o1 = dmalloc<uint16_t>(h_q.size());
    uint32_t* d_pt = dmalloc<uint32_t>(h_pt.size());
    uint32_t* d_pt_off = dmalloc<uint32_t>(2);
    uint32_t* d_seq = dmalloc<uint32_t>(c.n_q);
    int32_t* d_cells = dmalloc<int32_t>(h_cells.size());
    int32_t* d_w = dmalloc<int32_t>(c.n_q);
    CHECK_HIP(hipMemcpy(d_kv, h_kv.data(), h_kv.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_g, h_g.data(), h_g.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pt_off, h_pt_off.data(), 8, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_seq, h_seq.data(), c.n_q * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_cells, h_cells.data(), h_cells.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, h_w.data(), c.n_q * 4, hipMemcpyHostToDevice));
    const float scale = 1.0f / std::sqrt(static_cast<float>(kQsaHeadDim));
    int fails = 0;
    for (const bool dot2 : {true, false}) {
        auto run = [&](int v, uint16_t* out) {
            CHECK_VEGA(launch_qsa_attn_prefill12_v3(d_q, d_g, d_kv, layout, 0u, d_pt, d_pt_off, d_seq, d_cells, d_w,
                                                    c.n_q, cap, scale, dot2, out, s, v));
        };
        CHECK_HIP(hipMemsetAsync(d_o0, 0x7F, h_q.size() * 2, s));
        CHECK_HIP(hipMemsetAsync(d_o1, 0xFF, h_q.size() * 2, s));
        run(0, d_o0);
        run(1, d_o1);
        CHECK_HIP(hipStreamSynchronize(s));
        std::vector<uint16_t> a(h_q.size()), b(h_q.size());
        CHECK_HIP(hipMemcpy(a.data(), d_o0, a.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(b.data(), d_o1, b.size() * 2, hipMemcpyDeviceToHost));
        size_t diffs = 0, nonfinite = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            diffs += (a[i] != b[i]);
            nonfinite += !std::isfinite(f32_from_f16(b[i]));
        }
        std::printf("[%s] %-22s V %-4s: Q via SGPR vs LDS: %zu / %zu bit diffs, %zu nonfinite\n",
                    diffs == 0 && nonfinite == 0 ? "PASS" : "FAIL", c.name, dot2 ? "dot2" : "f32", diffs, a.size(),
                    nonfinite);
        fails += (diffs != 0 || nonfinite != 0);
        if (!parity_only) {
            for (int v : {0, 1}) {
                for (int i = 0; i < 2; ++i) run(v, d_o0);
                hipEvent_t e0, e1;
                CHECK_HIP(hipEventCreate(&e0));
                CHECK_HIP(hipEventCreate(&e1));
                constexpr int kReps = 5;
                CHECK_HIP(hipEventRecord(e0, s));
                for (int i = 0; i < kReps; ++i) run(v, d_o0);
                CHECK_HIP(hipEventRecord(e1, s));
                CHECK_HIP(hipEventSynchronize(e1));
                float ms = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
                ms /= kReps;
                const double flop = static_cast<double>(cells_total) * kQsaNHead * kQsaHeadDim * 4.0;
                std::printf("    %-22s V %-4s q_variant %d: %8.3f ms  (%.2f TFLOPS, %lld cells)\n", c.name,
                            dot2 ? "dot2" : "f32", v, ms, flop / ms * 1e-9, cells_total);
                CHECK_HIP(hipEventDestroy(e0));
                CHECK_HIP(hipEventDestroy(e1));
            }
        }
    }
    for (void* p : {static_cast<void*>(d_kv), static_cast<void*>(d_q), static_cast<void*>(d_g), static_cast<void*>(d_o0),
                    static_cast<void*>(d_o1), static_cast<void*>(d_pt), static_cast<void*>(d_pt_off),
                    static_cast<void*>(d_seq), static_cast<void*>(d_cells), static_cast<void*>(d_w)}) {
        CHECK_HIP(hipFree(p));
    }
    return fails;
}

} /* namespace */

int main(int argc, char** argv) {
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--parity-only") parity_only = true;
    }
    CHECK_HIP(hipSetDevice(0));
    hipStream_t s;
    CHECK_HIP(hipStreamCreate(&s));
    int fails = 0;
    const std::vector<Case> cases = parity_only
        ? std::vector<Case>{{"top-K 2048 of 4k", 96, 4096, true}, {"causal 0..300", 301, 512, false}}
        : std::vector<Case>{{"top-K 2048 of 8k", 1024, 8192, true}, {"causal 0..1023", 1024, 1024, false},
                            {"causal 0..2047", 2048, 2048, false}};
    for (const Case& c : cases) fails += run_case(c, parity_only, s);
    CHECK_HIP(hipStreamDestroy(s));
    std::printf("%s: %d failing comparisons\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
