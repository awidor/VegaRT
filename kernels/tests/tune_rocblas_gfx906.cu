/*
 * VegaRT Standalone gfx906 (MI50) rocBLAS Tensile Solution Autotuner & Parity Auditor.
 *
 * Sweeps all Qwen3.8-Flash-Next prefill FP16-in / FP32-compute GEMM shapes across
 * N buckets {256, 512, 1024} for BOTH FP32 output (`f16_out = 0`) AND FP16 output (`f16_out = 1`).
 *
 * Mandatory Parity Gate (AGENTS.md):
 *   Every candidate solution index MUST pass ALL 4 checks before being accepted:
 *     1. Poison-buffer check (C filled with quiet NaN prior to beta=0 GEMM -> 0 NaNs).
 *     2. Bitwise determinism across 2 consecutive launches (`0` bit diffs -> rejects atomic split-K).
 *     3. Strict accuracy against FP32 `rocblas_gemm_algo_standard`
 *        (`rel_l2 < 1e-6` / `5e-7` for `f16_out=0`; `rel_l2 < 1e-3` for `f16_out=1`).
 *     4. Unaligned odd-N check (`N - 3` and `65`) passing poison + determinism + accuracy gate.
 *
 * M14 `--hc-down-split4`: tunes the strided-batched split-4 HC_down GEMM (`batch = 4`, `M = 320`, `K = 2560`,
 * `lda = ldb = 10240`, `stride_a = stride_b = 2560`) at N in {64, 128, 256, 512, 768, 1024} with the same poison,
 * 2-launch bitwise determinism and odd-N gates, `rel_l2 < 1e-5` per FP32 partial vs the standard algorithm and
 * `rel_l2 < 1e-5` for the fixed-order sum `((p0 + p1) + p2) + p3` vs the single FP32 `320 x 10240` GEMM. Writes
 * `b4 m n_bucket k 0 solution_index` lines (ignored by pre-M14 parsers).
 *
 * Usage:
 *   ./build/tune_rocblas_gfx906 --out data/gfx906-rocblas-tuned.txt
 *   ./build/tune_rocblas_gfx906 --hc-down-split4 --out /tmp/split4.txt
 */
#define ROCBLAS_BETA_FEATURES_API 1
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include "wave64.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK_HIP(expr)                                                                             \
    do {                                                                                            \
        hipError_t _e = (expr);                                                                     \
        if (_e != hipSuccess) {                                                                     \
            std::fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

#define CHECK_RB(expr)                                                                              \
    do {                                                                                            \
        rocblas_status _s = (expr);                                                                 \
        if (_s != rocblas_status_success) {                                                         \
            std::fprintf(stderr, "rocBLAS error %d at %s:%d\n", static_cast<int>(_s), __FILE__, __LINE__); \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

struct ShapeSpec {
    const char* name;
    int m;
    int n_bucket;
    int k;
    double max_rel_l2;
};

double compute_rel_l2(const std::vector<float>& got, const std::vector<float>& ref, bool& has_nonfinite) {
    has_nonfinite = false;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            has_nonfinite = true;
            return 1e9;
        }
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / (den + 1e-30));
}

bool audit_solution(rocblas_handle handle, hipStream_t stream,
                    const uint16_t* d_a, const uint16_t* d_b,
                    void* d_c1, void* d_c2,
                    const std::vector<float>& h_nan_f32,
                    const std::vector<uint16_t>& h_nan_f16,
                    int m, int n, int k, bool f16_out, int32_t sol_idx,
                    const std::vector<float>& ref_out,
                    double max_rel_l2,
                    double* out_err) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const size_t elems = static_cast<size_t>(m) * n;
    const rocblas_datatype c_type = f16_out ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    const size_t elem_bytes = f16_out ? sizeof(uint16_t) : sizeof(float);
    const size_t bytes = elems * elem_bytes;
    const void* poison = f16_out ? static_cast<const void*>(h_nan_f16.data())
                                 : static_cast<const void*>(h_nan_f32.data());

    CHECK_HIP(hipMemcpyAsync(d_c1, poison, bytes, hipMemcpyHostToDevice, stream));
    CHECK_HIP(hipMemcpyAsync(d_c2, poison, bytes, hipMemcpyHostToDevice, stream));

    rocblas_status s1 = rocblas_gemm_ex(
        handle, rocblas_operation_transpose, rocblas_operation_none,
        m, n, k, &alpha,
        d_a, rocblas_datatype_f16_r, k,
        d_b, rocblas_datatype_f16_r, k,
        &beta,
        d_c1, c_type, m,
        d_c1, c_type, m,
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol_idx, 0);
    if (s1 != rocblas_status_success) return false;

    rocblas_status s2 = rocblas_gemm_ex(
        handle, rocblas_operation_transpose, rocblas_operation_none,
        m, n, k, &alpha,
        d_a, rocblas_datatype_f16_r, k,
        d_b, rocblas_datatype_f16_r, k,
        &beta,
        d_c2, c_type, m,
        d_c2, c_type, m,
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol_idx, 0);
    if (s2 != rocblas_status_success) return false;
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> h1_f32(elems);
    if (f16_out) {
        std::vector<uint16_t> h1(elems), h2(elems);
        CHECK_HIP(hipMemcpy(h1.data(), d_c1, bytes, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h2.data(), d_c2, bytes, hipMemcpyDeviceToHost));
        if (std::memcmp(h1.data(), h2.data(), bytes) != 0) {
            return false; /* non-deterministic */
        }
        for (size_t i = 0; i < elems; ++i) {
            h1_f32[i] = vegart::f32_from_f16(h1[i]);
        }
    } else {
        std::vector<float> h2(elems);
        CHECK_HIP(hipMemcpy(h1_f32.data(), d_c1, bytes, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h2.data(), d_c2, bytes, hipMemcpyDeviceToHost));
        if (std::memcmp(h1_f32.data(), h2.data(), bytes) != 0) {
            return false; /* non-deterministic (e.g. atomic split-K) */
        }
    }
    bool nonfinite = false;
    const double err = compute_rel_l2(h1_f32, ref_out, nonfinite);
    if (nonfinite || err > max_rel_l2) return false;
    if (out_err != nullptr) *out_err = err;
    return true;
}

float benchmark_solution_ms(rocblas_handle handle, hipStream_t stream,
                            const uint16_t* d_a, const uint16_t* d_b, void* d_c,
                            int m, int n, int k, bool f16_out, rocblas_gemm_algo algo, int32_t sol_idx,
                            int warmup, int iters) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const rocblas_datatype c_type = f16_out ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    for (int i = 0; i < warmup; ++i) {
        rocblas_status st = rocblas_gemm_ex(
            handle, rocblas_operation_transpose, rocblas_operation_none,
            m, n, k, &alpha,
            d_a, rocblas_datatype_f16_r, k,
            d_b, rocblas_datatype_f16_r, k,
            &beta,
            d_c, c_type, m,
            d_c, c_type, m,
            rocblas_datatype_f32_r, algo, sol_idx, 0);
        if (st != rocblas_status_success) return 1e9f;
    }
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_HIP(hipEventCreate(&ev0));
    CHECK_HIP(hipEventCreate(&ev1));
    CHECK_HIP(hipEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) {
        CHECK_RB(rocblas_gemm_ex(
            handle, rocblas_operation_transpose, rocblas_operation_none,
            m, n, k, &alpha,
            d_a, rocblas_datatype_f16_r, k,
            d_b, rocblas_datatype_f16_r, k,
            &beta,
            d_c, c_type, m,
            d_c, c_type, m,
            rocblas_datatype_f32_r, algo, sol_idx, 0));
    }
    CHECK_HIP(hipEventRecord(ev1, stream));
    CHECK_HIP(hipEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, ev0, ev1));
    CHECK_HIP(hipEventDestroy(ev1));
    CHECK_HIP(hipEventDestroy(ev0));
    return ms / static_cast<float>(iters);
}

/* ---- M14: split-4 HC_down strided-batched GEMM (batch 4 x (320, N, 2560), FP32 output) ---- */
constexpr int kS4M = 320;
constexpr int kS4K = 2560;
constexpr int kS4Ld = 10240;
constexpr int kS4Batch = 4;

rocblas_status s4_gemm(rocblas_handle handle, const uint16_t* d_w, const uint16_t* d_x, float* d_c, int n,
                       rocblas_gemm_algo algo, int32_t sol) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const rocblas_stride sc = static_cast<rocblas_stride>(kS4M) * n;
    return rocblas_gemm_strided_batched_ex(
        handle, rocblas_operation_transpose, rocblas_operation_none, kS4M, n, kS4K, &alpha,
        d_w, rocblas_datatype_f16_r, kS4Ld, kS4K,
        d_x, rocblas_datatype_f16_r, kS4Ld, kS4K,
        &beta,
        d_c, rocblas_datatype_f32_r, kS4M, sc,
        d_c, rocblas_datatype_f32_r, kS4M, sc,
        kS4Batch, rocblas_datatype_f32_r, algo, sol, 0);
}

float s4_time_ms(rocblas_handle handle, hipStream_t stream, const uint16_t* d_w, const uint16_t* d_x, float* d_c,
                 int n, rocblas_gemm_algo algo, int32_t sol, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        if (s4_gemm(handle, d_w, d_x, d_c, n, algo, sol) != rocblas_status_success) return 1e9f;
    }
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_HIP(hipEventCreate(&ev0));
    CHECK_HIP(hipEventCreate(&ev1));
    CHECK_HIP(hipEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) CHECK_RB(s4_gemm(handle, d_w, d_x, d_c, n, algo, sol));
    CHECK_HIP(hipEventRecord(ev1, stream));
    CHECK_HIP(hipEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, ev0, ev1));
    CHECK_HIP(hipEventDestroy(ev1));
    CHECK_HIP(hipEventDestroy(ev0));
    return ms / static_cast<float>(iters);
}

/* Poison both outputs, run twice, require bitwise-equal finite partials within `rel_l2 < 1e-5` of the standard
 * algorithm and a fixed-order 4-way sum within `rel_l2 < 1e-5` of the single FP32 GEMM. */
bool s4_audit(rocblas_handle handle, hipStream_t stream, const uint16_t* d_w, const uint16_t* d_x, float* d_c1,
              float* d_c2, int n, int32_t sol, const std::vector<float>& ref_parts,
              const std::vector<float>& ref_single, double* err_part, double* err_sum, const char** why) {
    const size_t elems = static_cast<size_t>(kS4Batch) * kS4M * n;
    CHECK_HIP(hipMemsetAsync(d_c1, 0xFF, elems * sizeof(float), stream));
    CHECK_HIP(hipMemsetAsync(d_c2, 0x7F, elems * sizeof(float), stream));
    if (s4_gemm(handle, d_w, d_x, d_c1, n, rocblas_gemm_algo_solution_index, sol) != rocblas_status_success ||
        s4_gemm(handle, d_w, d_x, d_c2, n, rocblas_gemm_algo_solution_index, sol) != rocblas_status_success) {
        *why = "unsupported N";
        return false;
    }
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> h1(elems), h2(elems);
    CHECK_HIP(hipMemcpy(h1.data(), d_c1, elems * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h2.data(), d_c2, elems * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(h1.data(), h2.data(), elems * sizeof(float)) != 0) {
        *why = "nondeterministic/poison";
        return false;
    }
    bool nonfinite = false;
    const double ep = compute_rel_l2(h1, ref_parts, nonfinite);
    if (err_part != nullptr) *err_part = std::max(*err_part, ep);
    if (nonfinite || ep >= 1e-5) {
        *why = nonfinite ? "nonfinite" : "part rel_l2";
        return false;
    }
    const size_t t = static_cast<size_t>(kS4M) * n;
    std::vector<float> sum(t);
    for (size_t i = 0; i < t; ++i) sum[i] = ((h1[i] + h1[t + i]) + h1[2 * t + i]) + h1[3 * t + i];
    const double es = compute_rel_l2(sum, ref_single, nonfinite);
    if (err_sum != nullptr) *err_sum = std::max(*err_sum, es);
    if (nonfinite || es >= 1e-5) {
        *why = "sum rel_l2";
        return false;
    }
    return true;
}

int tune_hc_down_split4(rocblas_handle handle, hipStream_t stream, const std::string& out_path, bool verbose) {
    const std::vector<int> buckets = {64, 128, 256, 512, 768, 1024};
    const int n_max = buckets.back();
    std::vector<uint16_t> h_w(static_cast<size_t>(kS4M) * kS4Ld), h_x(static_cast<size_t>(n_max) * kS4Ld);
    /* Random normal data like `bench_mmq_prefill --parity-only` (W ~ N(0, 0.02^2), xn ~ N(0, 1)): periodic patterns
     * cancel inside each 2560-long partial and inflate order-dependent rel_l2. */
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : h_w) v = vegart::f16_from_f32(nd(rng) * 0.02f);
    for (auto& v : h_x) v = vegart::f16_from_f32(nd(rng));
    uint16_t *d_w = nullptr, *d_x = nullptr;
    float *d_c1 = nullptr, *d_c2 = nullptr;
    const size_t c_elems = static_cast<size_t>(kS4Batch) * kS4M * n_max;
    CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_c1, c_elems * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_c2, c_elems * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    auto ref_parts = [&](int n) {
        CHECK_RB(s4_gemm(handle, d_w, d_x, d_c1, n, rocblas_gemm_algo_standard, 0));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> out(static_cast<size_t>(kS4Batch) * kS4M * n);
        CHECK_HIP(hipMemcpy(out.data(), d_c1, out.size() * sizeof(float), hipMemcpyDeviceToHost));
        return out;
    };
    auto ref_single = [&](int n) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        CHECK_RB(rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none, kS4M, n, kS4Ld, &alpha,
                                 d_w, rocblas_datatype_f16_r, kS4Ld, d_x, rocblas_datatype_f16_r, kS4Ld, &beta,
                                 d_c1, rocblas_datatype_f32_r, kS4M, d_c1, rocblas_datatype_f32_r, kS4M,
                                 rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> out(static_cast<size_t>(kS4M) * n);
        CHECK_HIP(hipMemcpy(out.data(), d_c1, out.size() * sizeof(float), hipMemcpyDeviceToHost));
        return out;
    };

    struct Row { int n; int32_t sol; float std_ms; float best_ms; double ep; double es; };
    std::vector<Row> rows;
    int prev = 0;
    for (int nb : buckets) {
        /* Audit at the bucket edge, N - 3 and the first N of the bucket (all N the bucket can serve). */
        const std::vector<int> audit_ns = {nb, std::max(1, nb - 3), prev + 1};
        std::vector<std::vector<float>> rp, rs;
        for (int n : audit_ns) {
            rp.push_back(ref_parts(n));
            rs.push_back(ref_single(n));
        }
        const float std_ms = s4_time_ms(handle, stream, d_w, d_x, d_c1, nb, rocblas_gemm_algo_standard, 0, 3, 20);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const rocblas_stride sc = static_cast<rocblas_stride>(kS4M) * nb;
        rocblas_int cnt = 0;
        CHECK_RB(rocblas_gemm_strided_batched_ex_get_solutions(
            handle, rocblas_operation_transpose, rocblas_operation_none, kS4M, nb, kS4K, &alpha,
            d_w, rocblas_datatype_f16_r, kS4Ld, kS4K, d_x, rocblas_datatype_f16_r, kS4Ld, kS4K, &beta,
            d_c1, rocblas_datatype_f32_r, kS4M, sc, d_c1, rocblas_datatype_f32_r, kS4M, sc, kS4Batch,
            rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0, nullptr, &cnt));
        std::vector<rocblas_int> sols(static_cast<size_t>(cnt));
        if (cnt > 0) {
            CHECK_RB(rocblas_gemm_strided_batched_ex_get_solutions(
                handle, rocblas_operation_transpose, rocblas_operation_none, kS4M, nb, kS4K, &alpha,
                d_w, rocblas_datatype_f16_r, kS4Ld, kS4K, d_x, rocblas_datatype_f16_r, kS4Ld, kS4K, &beta,
                d_c1, rocblas_datatype_f32_r, kS4M, sc, d_c1, rocblas_datatype_f32_r, kS4M, sc, kS4Batch,
                rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0, sols.data(), &cnt));
        }
        std::vector<std::pair<float, int32_t>> ranked;
        for (int32_t sol : sols) {
            if (sol <= 0) continue;
            const float ms = s4_time_ms(handle, stream, d_w, d_x, d_c1, nb, rocblas_gemm_algo_solution_index, sol, 1, 3);
            if (ms < std_ms * 1.05f) ranked.emplace_back(ms, sol);
        }
        std::sort(ranked.begin(), ranked.end());
        int32_t best_sol = 0;
        float best_ms = std_ms;
        double best_ep = 0.0, best_es = 0.0;
        int audited = 0, rejected = 0;
        if (verbose) {
            std::printf("  N=%d: %zu candidates under 1.05x std; fastest:", nb, ranked.size());
            for (size_t j = 0; j < std::min<size_t>(ranked.size(), 8); ++j) {
                std::printf(" %d=%.1fus", ranked[j].second, ranked[j].first * 1e3f);
            }
            std::printf("\n");
        }
        for (const auto& cand : ranked) {
            double ep = 0.0, es = 0.0;
            bool ok = true;
            const char* why = "";
            int bad_n = 0;
            for (size_t j = 0; j < audit_ns.size() && ok; ++j) {
                ok = s4_audit(handle, stream, d_w, d_x, d_c1, d_c2, audit_ns[j], cand.second, rp[j], rs[j], &ep, &es,
                              &why);
                if (!ok) bad_n = audit_ns[j];
            }
            if (!ok) {
                if (verbose && rejected < 12) {
                    std::printf("    reject sol=%4d (%7.1f us): %s at N=%d (part %.2e, sum %.2e)\n", cand.second,
                                cand.first * 1e3f, why, bad_n, ep, es);
                }
                ++rejected;
                continue;
            }
            const float fine = s4_time_ms(handle, stream, d_w, d_x, d_c1, nb, rocblas_gemm_algo_solution_index,
                                          cand.second, 3, 20);
            if (fine < best_ms * 0.995f) {
                best_sol = cand.second;
                best_ms = fine;
                best_ep = ep;
                best_es = es;
            }
            if (++audited >= 8) break;
        }
        std::printf("hc_down_s4  B=4 M=%d N=%4d K=%d | std=%7.1f us | best=%7.1f us (sol=%4d, %.2fx, part_err=%.2e "
                    "sum_err=%.2e) [%d cands, %d rejected]\n",
                    kS4M, nb, kS4K, std_ms * 1e3f, best_ms * 1e3f, best_sol, std_ms / std::max(1e-6f, best_ms), best_ep,
                    best_es, static_cast<int>(sols.size()), rejected);
        std::fflush(stdout);
        if (best_sol > 0) rows.push_back(Row{nb, best_sol, std_ms, best_ms, best_ep, best_es});
        prev = nb;
    }
    FILE* fp = std::fopen(out_path.c_str(), "w");
    if (fp == nullptr) {
        std::fprintf(stderr, "ERROR: cannot open %s for writing\n", out_path.c_str());
        return 1;
    }
    std::fprintf(fp, "# split-4 HC_down strided-batched (batch 4): b4 m n_bucket k f16_out solution_index\n");
    for (const auto& r : rows) std::fprintf(fp, "b4 %d %d %d 0 %d\n", kS4M, r.n, kS4K, r.sol);
    std::fclose(fp);
    std::printf("Wrote %zu verified split-4 entries to %s\n", rows.size(), out_path.c_str());
    CHECK_HIP(hipFree(d_c2));
    CHECK_HIP(hipFree(d_c1));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_w));
    return 0;
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    std::string out_path = "data/gfx906-rocblas-tuned.txt";
    int device_id = 0;
    bool split4 = false;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--hc-down-split4") == 0) {
            split4 = true;
        } else if (std::strcmp(argv[i], "--verbose") == 0) {
            verbose = true;
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_id = std::atoi(argv[++i]);
        }
    }

    CHECK_HIP(hipSetDevice(device_id));
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));
    rocblas_handle handle = nullptr;
    CHECK_RB(rocblas_create_handle(&handle));
    CHECK_RB(rocblas_set_stream(handle, stream));
    if (split4) {
        const int rc = tune_hc_down_split4(handle, stream, out_path, verbose);
        CHECK_RB(rocblas_destroy_handle(handle));
        CHECK_HIP(hipStreamDestroy(stream));
        return rc;
    }

    /* All 12 distinct Qwen3.8-Flash-Next dense prefill GEMM shapes across N in {256, 512, 1024}. */
    const std::vector<ShapeSpec> shapes = {
        {"qsa_q",       12288,  256,  2560, 1e-6},
        {"gdn_qkv",     10240,  256,  2560, 1e-6},
        {"gdn_gate",     6144,  256,  2560, 1e-6},
        {"attn_out",     2560,  256,  6144, 1e-6},
        {"hc_up",       10240,  256,   320, 1e-6},
        {"hc_down",       320,  256, 10240, 5e-7},
        {"router_kv",     512,  256,  2560, 1e-6},
        {"shexp_gu",      640,  256,  2560, 1e-6},
        {"shexp_down",   2560,  256,   640, 1e-6},
        {"ple_val",      2560,  256,  2560, 1e-6},
        {"qsa_idx_k",     128,  256,  2560, 1e-6},
        {"gdn_ab",         96,  256,  2560, 1e-6},

        {"qsa_q",       12288,  512,  2560, 1e-6},
        {"gdn_qkv",     10240,  512,  2560, 1e-6},
        {"gdn_gate",     6144,  512,  2560, 1e-6},
        {"attn_out",     2560,  512,  6144, 1e-6},
        {"hc_up",       10240,  512,   320, 1e-6},
        {"hc_down",       320,  512, 10240, 5e-7},
        {"router_kv",     512,  512,  2560, 1e-6},
        {"shexp_gu",      640,  512,  2560, 1e-6},
        {"shexp_down",   2560,  512,   640, 1e-6},
        {"ple_val",      2560,  512,  2560, 1e-6},
        {"qsa_idx_k",     128,  512,  2560, 1e-6},
        {"gdn_ab",         96,  512,  2560, 1e-6},

        {"qsa_q",       12288, 1024,  2560, 1e-6},
        {"gdn_qkv",     10240, 1024,  2560, 1e-6},
        {"gdn_gate",     6144, 1024,  2560, 1e-6},
        {"attn_out",     2560, 1024,  6144, 1e-6},
        {"hc_up",       10240, 1024,   320, 1e-6},
        {"hc_down",       320, 1024, 10240, 5e-7},
        {"router_kv",     512, 1024,  2560, 1e-6},
        {"shexp_gu",      640, 1024,  2560, 1e-6},
        {"shexp_down",   2560, 1024,   640, 1e-6},
        {"ple_val",      2560, 1024,  2560, 1e-6},
        {"qsa_idx_k",     128, 1024,  2560, 1e-6},
        {"gdn_ab",         96, 1024,  2560, 1e-6},
    };

    const size_t max_a = 12288ull * 2560ull; /* 31.4M f16 = 62.9 MB (also >= 320 * 10240, 2560 * 6144) */
    const size_t max_b = 1024ull * 10240ull; /* 10.5M f16 = 21.0 MB */
    const size_t max_c = 12288ull * 1024ull; /* 12.6M f32 = 50.3 MB */

    std::vector<uint16_t> h_a(max_a), h_b(max_b);
    for (size_t i = 0; i < max_a; ++i) {
        h_a[i] = vegart::f16_from_f32(std::sin(static_cast<double>(i % 4099) * 0.037) * 0.5f);
    }
    for (size_t i = 0; i < max_b; ++i) {
        h_b[i] = vegart::f16_from_f32(std::cos(static_cast<double>(i % 3571) * 0.053) * 0.5f);
    }
    std::vector<float> h_nan_f32(max_c, std::numeric_limits<float>::quiet_NaN());
    std::vector<uint16_t> h_nan_f16(max_c, 0x7E00u); /* quiet NaN in IEEE FP16 */

    uint16_t *d_a = nullptr, *d_b = nullptr;
    float *d_c1 = nullptr, *d_c2 = nullptr;
    CHECK_HIP(hipMalloc(&d_a, max_a * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_b, max_b * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_c1, max_c * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_c2, max_c * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_a, h_a.data(), max_a * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_b, h_b.data(), max_b * sizeof(uint16_t), hipMemcpyHostToDevice));

    struct TunedResult {
        ShapeSpec spec;
        int f16_out;
        int32_t sol;
        float std_ms;
        float best_ms;
        double err;
    };
    std::vector<TunedResult> results;

    for (const auto& sp : shapes) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const int n_odd1 = sp.n_bucket - 3;
        const int n_odd2 = 65;

        /* Compute exact FP32 reference outputs for full N, N-3, and 65 using standard algorithm. */
        auto run_ref = [&](int n_cur) {
            std::vector<float> out(static_cast<size_t>(sp.m) * n_cur);
            CHECK_RB(rocblas_gemm_ex(
                handle, rocblas_operation_transpose, rocblas_operation_none,
                sp.m, n_cur, sp.k, &alpha,
                d_a, rocblas_datatype_f16_r, sp.k,
                d_b, rocblas_datatype_f16_r, sp.k,
                &beta,
                d_c1, rocblas_datatype_f32_r, sp.m,
                d_c1, rocblas_datatype_f32_r, sp.m,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            CHECK_HIP(hipStreamSynchronize(stream));
            CHECK_HIP(hipMemcpy(out.data(), d_c1, out.size() * sizeof(float), hipMemcpyDeviceToHost));
            return out;
        };
        const std::vector<float> ref_full = run_ref(sp.n_bucket);
        const std::vector<float> ref_odd1 = run_ref(n_odd1);
        const std::vector<float> ref_odd2 = run_ref(n_odd2);

        for (int f16_mode = 0; f16_mode <= 1; ++f16_mode) {
            const bool f16_out = (f16_mode != 0);
            const rocblas_datatype c_type = f16_out ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
            const double err_gate = f16_out ? 1e-3 : sp.max_rel_l2;

            const float std_ms = benchmark_solution_ms(
                handle, stream, d_a, d_b, d_c1, sp.m, sp.n_bucket, sp.k, f16_out,
                rocblas_gemm_algo_standard, 0, 3, 10);

            rocblas_int sol_count = 0;
            CHECK_RB(rocblas_gemm_ex_get_solutions(
                handle, rocblas_operation_transpose, rocblas_operation_none,
                sp.m, sp.n_bucket, sp.k, &alpha,
                d_a, rocblas_datatype_f16_r, sp.k,
                d_b, rocblas_datatype_f16_r, sp.k,
                &beta,
                d_c1, c_type, sp.m,
                d_c1, c_type, sp.m,
                rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0,
                nullptr, &sol_count));

            std::vector<rocblas_int> sols(static_cast<size_t>(sol_count));
            if (sol_count > 0) {
                CHECK_RB(rocblas_gemm_ex_get_solutions(
                    handle, rocblas_operation_transpose, rocblas_operation_none,
                    sp.m, sp.n_bucket, sp.k, &alpha,
                    d_a, rocblas_datatype_f16_r, sp.k,
                    d_b, rocblas_datatype_f16_r, sp.k,
                    &beta,
                    d_c1, c_type, sp.m,
                    d_c1, c_type, sp.m,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0,
                    sols.data(), &sol_count));
            }

            /* Quick timing pass over all valid solutions, then strict 4-gate audit on top candidates. */
            std::vector<std::pair<float, int32_t>> ranked;
            ranked.reserve(sols.size());
            for (int32_t sol : sols) {
                if (sol <= 0) continue;
                const float ms = benchmark_solution_ms(
                    handle, stream, d_a, d_b, d_c1, sp.m, sp.n_bucket, sp.k, f16_out,
                    rocblas_gemm_algo_solution_index, sol, 1, 3);
                if (ms < std_ms * 1.05f) {
                    ranked.emplace_back(ms, sol);
                }
            }
            std::sort(ranked.begin(), ranked.end());

            int32_t best_sol = 0;
            float best_ms = std_ms;
            double best_err = 0.0;
            int audited_ok = 0;
            for (const auto& cand : ranked) {
                const int32_t sol = cand.second;
                double e_full = 1.0, e_o1 = 1.0, e_o2 = 1.0;
                if (!audit_solution(handle, stream, d_a, d_b, d_c1, d_c2, h_nan_f32, h_nan_f16,
                                    sp.m, sp.n_bucket, sp.k, f16_out, sol, ref_full, err_gate, &e_full)) {
                    continue;
                }
                if (!audit_solution(handle, stream, d_a, d_b, d_c1, d_c2, h_nan_f32, h_nan_f16,
                                    sp.m, n_odd1, sp.k, f16_out, sol, ref_odd1, err_gate, &e_o1)) {
                    continue;
                }
                if (!audit_solution(handle, stream, d_a, d_b, d_c1, d_c2, h_nan_f32, h_nan_f16,
                                    sp.m, n_odd2, sp.k, f16_out, sol, ref_odd2, err_gate, &e_o2)) {
                    continue;
                }
                const float fine_ms = benchmark_solution_ms(
                    handle, stream, d_a, d_b, d_c1, sp.m, sp.n_bucket, sp.k, f16_out,
                    rocblas_gemm_algo_solution_index, sol, 3, 10);
                if (fine_ms < best_ms * 0.995f) {
                    best_sol = sol;
                    best_ms = fine_ms;
                    best_err = std::max(e_full, std::max(e_o1, e_o2));
                }
                if (++audited_ok >= 5) break;
            }

            std::printf("%-11s M=%5d N=%4d K=%5d f16=%d | std=%6.3f ms | best=%6.3f ms (sol=%4d, %.2fx, max_err=%.2e) [%d cands]\n",
                        sp.name, sp.m, sp.n_bucket, sp.k, f16_mode, std_ms, best_ms, best_sol,
                        std_ms / std::max(1e-6f, best_ms), best_err, static_cast<int>(sols.size()));
            std::fflush(stdout);
            if (best_sol > 0) {
                results.push_back(TunedResult{sp, f16_mode, best_sol, std_ms, best_ms, best_err});
            }
        }
    }

    FILE* fp = std::fopen(out_path.c_str(), "w");
    if (fp == nullptr) {
        std::fprintf(stderr, "ERROR: cannot open %s for writing\n", out_path.c_str());
        return 1;
    }
    std::fprintf(fp, "# Auto-tuned rocBLAS Tensile solutions for AMD gfx906 (Vega 20 / MI50)\n");
    std::fprintf(fp, "# FP16 inputs (A/B), FP32 compute, f16_out in {0=FP32, 1=FP16}, opA=T, opB=N.\n");
    std::fprintf(fp, "# Every entry passed poison-buffer, bitwise-determinism, unaligned-N, and strict rel_l2 audit.\n");
    std::fprintf(fp, "# Format: m n_bucket k f16_out solution_index\n");
    for (const auto& r : results) {
        std::fprintf(fp, "%d %d %d %d %d\n", r.spec.m, r.spec.n_bucket, r.spec.k, r.f16_out, r.sol);
    }
    std::fclose(fp);
    std::printf("Wrote %zu verified tuned shapes to %s\n", results.size(), out_path.c_str());

    CHECK_HIP(hipFree(d_c2));
    CHECK_HIP(hipFree(d_c1));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_a));
    CHECK_RB(rocblas_destroy_handle(handle));
    CHECK_HIP(hipStreamDestroy(stream));
    return 0;
}
