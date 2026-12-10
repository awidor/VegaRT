/*
 * VegaRT Tuned rocBLAS FP16-in / FP32-compute Dense GEMM Wrapper for Prefill (gfx906).
 *
 * Uses `rocblas_gemm_ex` with FP16 A/B, optional FP16 output (`PF_F16_OUT=1`), and mandatory
 * FP32 compute (`rocblas_datatype_f32_r`), plus in-place right-to-left FP16 -> FP32 widening.
 * Tuned Tensile solution indices are recorded in `data/gfx906-rocblas-tuned.txt`.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <rocblas/rocblas.h>

namespace vegart::kernels {

namespace {

struct GemmShapeKey {
    int m;
    int n_bucket;
    int k;
    int f16_out;
    bool operator==(const GemmShapeKey& o) const noexcept {
        return m == o.m && n_bucket == o.n_bucket && k == o.k && f16_out == o.f16_out;
    }
};

struct GemmShapeHash {
    size_t operator()(const GemmShapeKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.m) * 2654435761u;
        h ^= static_cast<size_t>(k.n_bucket) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.k) * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.f16_out);
        return h;
    }
};

inline int quantize_n_bucket(int n_tok) noexcept {
    if (n_tok <= 256) return 256;
    if (n_tok <= 512) return 512;
    return 1024;
}

/* M14: finer N buckets for the strided-batched split-4 HC_down GEMM (`tune_rocblas_gfx906 --hc-down-split4`). */
inline int quantize_batched_n_bucket(int n_tok) noexcept {
    if (n_tok <= 64) return 64;
    if (n_tok <= 128) return 128;
    if (n_tok <= 256) return 256;
    if (n_tok <= 512) return 512;
    if (n_tok <= 768) return 768;
    return 1024;
}

inline uint64_t batched_key(int m, int n_bucket, int k, int batch) noexcept {
    return (static_cast<uint64_t>(static_cast<uint16_t>(m)) << 48) |
           (static_cast<uint64_t>(static_cast<uint16_t>(n_bucket)) << 32) |
           (static_cast<uint64_t>(static_cast<uint16_t>(k)) << 16) | static_cast<uint64_t>(static_cast<uint16_t>(batch));
}

bool rocblas_tuned_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("VEGART_DISABLE_ROCBLAS_TUNED");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

const char* rocblas_tuned_file_path() noexcept {
    const char* path = std::getenv("VEGART_ROCBLAS_TUNED_FILE");
    return (path == nullptr || path[0] == '\0') ? "data/gfx906-rocblas-tuned.txt" : path;
}

/* Strided-batched FP32-output solutions, keyed by (m, n_bucket, k, batch). Every built-in entry passed the poison,
 * 2-launch bitwise determinism, odd-N (bucket edge, edge - 3, previous edge + 1) and `rel_l2 < 1e-5` (per partial and
 * fixed-order 4-way sum vs the single FP32 GEMM) audit on gfx906 / rocBLAS 5.5.1. `b<batch> m n_bucket k 0 sol`
 * lines in the tuned file override them. */
const std::unordered_map<uint64_t, int32_t>& tuned_batched_table() noexcept {
    static const std::unordered_map<uint64_t, int32_t> table = []() {
        std::unordered_map<uint64_t, int32_t> m;
        if (rocblas_tuned_disabled()) return m;
        struct BuiltinEntry { int m, n_bucket, k, batch, sol; };
        static constexpr BuiltinEntry kBuiltin[] = {
            {320,   64, 2560, 4, 2171}, {320,  128, 2560, 4, 2172}, {320,  256, 2560, 4, 2113},
            {320,  512, 2560, 4, 2133}, {320,  768, 2560, 4, 2133}, {320, 1024, 2560, 4, 2134},
        };
        for (const auto& e : kBuiltin) m[batched_key(e.m, e.n_bucket, e.k, e.batch)] = e.sol;
        FILE* f = std::fopen(rocblas_tuned_file_path(), "r");
        if (f != nullptr) {
            char line[256];
            while (std::fgets(line, sizeof(line), f) != nullptr) {
                int b = 0, mm = 0, nn = 0, kk = 0, f16o = 0, sol = 0;
                if (line[0] == 'b' && std::sscanf(line, "b%d %d %d %d %d %d", &b, &mm, &nn, &kk, &f16o, &sol) == 6 &&
                    f16o == 0 && sol > 0) {
                    m[batched_key(mm, nn, kk, b)] = sol;
                }
            }
            std::fclose(f);
        }
        return m;
    }();
    return table;
}

const std::unordered_map<GemmShapeKey, int32_t, GemmShapeHash>& tuned_rocblas_table() noexcept {
    static const std::unordered_map<GemmShapeKey, int32_t, GemmShapeHash> table = []() {
        std::unordered_map<GemmShapeKey, int32_t, GemmShapeHash> m;
        if (rocblas_tuned_disabled()) {
            return m;
        }
        /* Built-in poison/determinism/odd-N audited gfx906 Tensile solution table for BOTH
         * `f16_out=0` (FP32 output, rel_l2 < 1e-6) AND `f16_out=1` (FP16 output, rel_l2 < 1e-3,
         * up to 2.7x faster on gfx906!). Overridable via `VEGART_ROCBLAS_TUNED_FILE` or
         * `data/gfx906-rocblas-tuned.txt`. */
        struct BuiltinEntry { int m, n_bucket, k, f16_out, sol; };
        static constexpr BuiltinEntry kBuiltin[] = {
            /* N_bucket = 256 */
            {12288,  256,  2560, 0, 2133}, {12288,  256,  2560, 1, 2351},
            {10240,  256,  2560, 0, 2133}, {10240,  256,  2560, 1, 2351},
            { 6144,  256,  2560, 0, 2131}, { 6144,  256,  2560, 1, 2353},
            { 2560,  256,  6144, 0, 2133}, { 2560,  256,  6144, 1, 2264},
            {10240,  256,   320, 0, 2117}, {10240,  256,   320, 1, 2274},
            {  320,  256, 10240, 1, 2217},
            {  512,  256,  2560, 0, 2127}, {  512,  256,  2560, 1, 2265},
            {  640,  256,  2560, 0, 2127}, {  640,  256,  2560, 1, 2265},
            { 2560,  256,   640, 0, 2133}, { 2560,  256,   640, 1, 2261},
            { 2560,  256,  2560, 1, 2265},
            {  128,  256,  2560, 1, 2219},
            {   96,  256,  2560, 0, 2167}, {   96,  256,  2560, 1, 2217},
            /* N_bucket = 512 */
            {12288,  512,  2560, 0, 2134}, {12288,  512,  2560, 1, 2278},
            {10240,  512,  2560, 0, 2134}, {10240,  512,  2560, 1, 2352},
            { 6144,  512,  2560, 0, 2131}, { 6144,  512,  2560, 1, 2351},
            { 2560,  512,  6144, 0, 2134}, { 2560,  512,  6144, 1, 2354},
            {10240,  512,   320, 1, 2352},
            {  320,  512, 10240, 1, 2264},
            {  512,  512,  2560, 0, 2128}, {  512,  512,  2560, 1, 2270},
            {  640,  512,  2560, 0, 2159}, {  640,  512,  2560, 1, 2264},
            { 2560,  512,   640, 1, 2274},
            { 2560,  512,  2560, 1, 2274},
            {  128,  512,  2560, 0, 2129}, {  128,  512,  2560, 1, 2219},
            {   96,  512,  2560, 0, 2171}, {   96,  512,  2560, 1, 2219},
            /* N_bucket = 1024 */
            {12288, 1024,  2560, 0, 2134}, {12288, 1024,  2560, 1, 2352},
            {10240, 1024,  2560, 0, 2133}, {10240, 1024,  2560, 1, 2351},
            { 6144, 1024,  2560, 0, 2135}, { 6144, 1024,  2560, 1, 2352},
            { 2560, 1024,  6144, 0, 2117}, { 2560, 1024,  6144, 1, 2279},
            {10240, 1024,   320, 1, 2354},
            {  320, 1024, 10240, 1, 2264},
            {  512, 1024,  2560, 0, 2125}, {  512, 1024,  2560, 1, 2264},
            {  640, 1024,  2560, 1, 2261},
            { 2560, 1024,   640, 1, 2354},
            { 2560, 1024,  2560, 1, 2353},
            {  128, 1024,  2560, 1, 2264},
            {   96, 1024,  2560, 0, 2127},
        };
        for (const auto& e : kBuiltin) {
            m[GemmShapeKey{e.m, e.n_bucket, e.k, e.f16_out}] = e.sol;
        }
        FILE* f = std::fopen(rocblas_tuned_file_path(), "r");
        if (f != nullptr) {
            char line[256];
            while (std::fgets(line, sizeof(line), f) != nullptr) {
                if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
                int mm = 0, nn = 0, kk = 0, f16o = 0, sol = 0;
                if (std::sscanf(line, "%d %d %d %d %d", &mm, &nn, &kk, &f16o, &sol) == 5 && sol > 0) {
                    m[GemmShapeKey{mm, nn, kk, f16o}] = sol;
                }
            }
            std::fclose(f);
        }
        return m;
    }();
    return table;
}

/*
 * Widen each row `[0..n_cols)` of `y` from FP16 (packed in the lower half of row `r`)
 * to FP32 in-place without aliasing by marching from high column index down to 0 per CTA.
 */
__global__ void __launch_bounds__(256)
widen_rows_f16_inplace_kernel(float* __restrict__ y, int64_t rows, int64_t n_cols, int64_t ldy) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    float* dst = y + row * ldy;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(dst);

    /* Process in 256-element chunks from the right edge so writes never overwrite unread FP16 inputs. */
    const int tid = static_cast<int>(threadIdx.x);
    for (int64_t base = ((n_cols - 1) / 256) * 256; base >= 0; base -= 256) {
        const int64_t c = base + tid;
        float val = 0.0f;
        if (c < n_cols) {
            val = f32_from_f16(src[c]);
        }
        __syncthreads();
        if (c < n_cols) {
            dst[c] = val;
        }
        __syncthreads();
    }
}

} /* anonymous namespace */

namespace {

/* M16: the token row segments of the coalesced prefill sweep the calling thread is enqueuing. */
thread_local PrefillRowSegments g_prefill_rows{};

VegaStatus rocblas_f16_gemm_one(void* rocblas_handle_ptr, const uint16_t* w_f16,
                                const uint16_t* x_f16, void* y_out, bool y_is_f16,
                                int n_out, int n_in, int n_tok, int ldy,
                                hipStream_t stream) noexcept {
    if (n_tok <= 0 || n_out <= 0) return VEGA_OK;
    if (rocblas_handle_ptr == nullptr || w_f16 == nullptr || x_f16 == nullptr ||
        y_out == nullptr || n_in <= 0 || ldy < n_out) {
        return VEGA_ERR_INVALID_ARG;
    }

    auto handle = reinterpret_cast<rocblas_handle>(rocblas_handle_ptr);
    rocblas_status st = rocblas_set_stream(handle, stream);
    if (st != rocblas_status_success) return VEGA_ERR_HIP_RUNTIME;

    /*
     * Row-major: Y[n_tok, n_out] = X[n_tok, n_in] * W[n_out, n_in]^T
     * Col-major view: Y^T[n_out, n_tok] = W^T[n_in, n_out]^T * X^T[n_in, n_tok]
     *   opA = T, A = w_f16 (lda = n_in)
     *   opB = N, B = x_f16 (ldb = n_in)
     *   C/D = y_out (ldc = ldy)
     * Mandatory FP32 accumulation (`rocblas_datatype_f32_r`) for strict parity.
     */
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const rocblas_datatype out_type = y_is_f16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;

    const auto& tbl = tuned_rocblas_table();
    const GemmShapeKey key{n_out, quantize_n_bucket(n_tok), n_in, y_is_f16 ? 1 : 0};
    const auto it = tbl.find(key);
    if (it != tbl.end() && it->second > 0) {
        st = rocblas_gemm_ex(handle,
                             rocblas_operation_transpose,
                             rocblas_operation_none,
                             n_out,
                             n_tok,
                             n_in,
                             &alpha,
                             w_f16,
                             rocblas_datatype_f16_r,
                             n_in,
                             x_f16,
                             rocblas_datatype_f16_r,
                             n_in,
                             &beta,
                             y_out,
                             out_type,
                             ldy,
                             y_out,
                             out_type,
                             ldy,
                             rocblas_datatype_f32_r,
                             rocblas_gemm_algo_solution_index,
                             it->second,
                             0);
        if (st == rocblas_status_success) {
            return VEGA_OK;
        }
    }

    st = rocblas_gemm_ex(handle,
                         rocblas_operation_transpose,
                         rocblas_operation_none,
                         n_out,
                         n_tok,
                         n_in,
                         &alpha,
                         w_f16,
                         rocblas_datatype_f16_r,
                         n_in,
                         x_f16,
                         rocblas_datatype_f16_r,
                         n_in,
                         &beta,
                         y_out,
                         out_type,
                         ldy,
                         y_out,
                         out_type,
                         ldy,
                         rocblas_datatype_f32_r,
                         rocblas_gemm_algo_standard,
                         0,
                         0);
    return (st == rocblas_status_success) ? VEGA_OK : VEGA_ERR_HIP_RUNTIME;
}

VegaStatus rocblas_f16_gemm_strided_batched_f32_one(void* rocblas_handle_ptr, const uint16_t* w_f16,
                                                    const uint16_t* x_f16, float* y_out,
                                                    int n_out, int k, int n_tok,
                                                    int lda, int64_t stride_w, int ldb, int64_t stride_x,
                                                    int ldy, int64_t stride_y, int batch,
                                                    hipStream_t stream) noexcept {
    if (n_tok <= 0 || n_out <= 0 || batch <= 0) return VEGA_OK;
    if (rocblas_handle_ptr == nullptr || w_f16 == nullptr || x_f16 == nullptr || y_out == nullptr ||
        k <= 0 || lda < k || ldb < k || ldy < n_out) {
        return VEGA_ERR_INVALID_ARG;
    }
    auto handle = reinterpret_cast<rocblas_handle>(rocblas_handle_ptr);
    rocblas_status st = rocblas_set_stream(handle, stream);
    if (st != rocblas_status_success) return VEGA_ERR_HIP_RUNTIME;
    /* Same row-major mapping as `launch_rocblas_f16_gemm`, per batch `b`:
     * Y_b[n_tok, n_out] = X_b[n_tok, k] * W_b[n_out, k]^T, FP32 compute and FP32 output. */
    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto run = [&](rocblas_gemm_algo algo, int32_t sol) {
        return rocblas_gemm_strided_batched_ex(handle,
                                               rocblas_operation_transpose,
                                               rocblas_operation_none,
                                               n_out, n_tok, k,
                                               &alpha,
                                               w_f16, rocblas_datatype_f16_r, lda, stride_w,
                                               x_f16, rocblas_datatype_f16_r, ldb, stride_x,
                                               &beta,
                                               y_out, rocblas_datatype_f32_r, ldy, stride_y,
                                               y_out, rocblas_datatype_f32_r, ldy, stride_y,
                                               batch,
                                               rocblas_datatype_f32_r,
                                               algo, sol, 0);
    };
    /* M14: tuned Tensile solution per (m, n_bucket, k, batch); `VEGART_HC_DOWN_SPLIT4=legacy` keeps the M13
     * standard-algorithm launch (bitwise M13 split-4 output). */
    static const bool legacy = []() {
        const char* v = std::getenv("VEGART_HC_DOWN_SPLIT4");
        return v != nullptr && std::strcmp(v, "legacy") == 0;
    }();
    if (!legacy) {
        const auto& tbl = tuned_batched_table();
        const auto it = tbl.find(batched_key(n_out, quantize_batched_n_bucket(n_tok), k, batch));
        if (it != tbl.end() && it->second > 0 && run(rocblas_gemm_algo_solution_index, it->second) ==
                                                     rocblas_status_success) {
            return VEGA_OK;
        }
    }
    st = run(rocblas_gemm_algo_standard, 0);
    return (st == rocblas_status_success) ? VEGA_OK : VEGA_ERR_HIP_RUNTIME;
}

/* Whether an `n_tok`-row GEMM is the whole coalesced sweep, so it runs once per member segment. */
bool split_by_prefill_rows(int n_tok) noexcept {
    return g_prefill_rows.count > 1u && g_prefill_rows.lens != nullptr && n_tok == g_prefill_rows.total;
}

} /* anonymous namespace */

const PrefillRowSegments& prefill_row_segments() noexcept {
    return g_prefill_rows;
}

int prefill_decision_tokens(int n_tok) noexcept {
    return (g_prefill_rows.class_tokens > 0 && n_tok == g_prefill_rows.total) ? g_prefill_rows.class_tokens
                                                                               : n_tok;
}

PrefillRowScope::PrefillRowScope(const VegaStageStepParams* params) noexcept {
    if (params == nullptr || (params->class_tokens == 0u && params->num_row_segments <= 1u)) return;
    PrefillRowSegments seg{};
    seg.total = static_cast<int>(params->total_tokens);
    seg.class_tokens = static_cast<int>(params->class_tokens);
    if (params->num_row_segments > 1u) {
        seg.lens = params->row_segment_lens;
        seg.count = params->num_row_segments;
    }
    g_prefill_rows = seg;
    active_ = true;
}

PrefillRowScope::~PrefillRowScope() {
    if (active_) g_prefill_rows = PrefillRowSegments{};
}

/* Row-major Y[n_tok, n_out] = X[n_tok, n_in] * W[n_out, n_in]^T. Inside a coalesced prefill sweep
 * (`PrefillRowScope`), a GEMM over the whole sweep runs once per member segment with exactly the shape
 * (M, N = segment rows, K), leading dimensions and tuned / standard solution of that member's solo sweep,
 * so each member's rows are bitwise identical to its solo run (`test_coalesced_batch_invariance`). */
VegaStatus launch_rocblas_f16_gemm(void* rocblas_handle_ptr, const uint16_t* w_f16,
                                   const uint16_t* x_f16, void* y_out, bool y_is_f16,
                                   int n_out, int n_in, int n_tok, int ldy,
                                   hipStream_t stream) noexcept {
    if (!split_by_prefill_rows(n_tok)) {
        return rocblas_f16_gemm_one(rocblas_handle_ptr, w_f16, x_f16, y_out, y_is_f16, n_out, n_in, n_tok, ldy,
                                    stream);
    }
    const size_t y_elem = y_is_f16 ? sizeof(uint16_t) : sizeof(float);
    size_t lo = 0u;
    for (uint32_t i = 0; i < g_prefill_rows.count; ++i) {
        const int len = static_cast<int>(g_prefill_rows.lens[i]);
        if (len <= 0) return VEGA_ERR_INVALID_ARG;
        VegaStatus st = rocblas_f16_gemm_one(
            rocblas_handle_ptr, w_f16, x_f16 + lo * static_cast<size_t>(n_in),
            static_cast<uint8_t*>(y_out) + lo * static_cast<size_t>(ldy) * y_elem, y_is_f16,
            n_out, n_in, len, ldy, stream);
        if (st != VEGA_OK) return st;
        lo += static_cast<size_t>(len);
    }
    return VEGA_OK;
}

/* Per segment like `launch_rocblas_f16_gemm`: token `t` of batch `b` reads `x + b * stride_x + t * ldb` and writes
 * `y + b * stride_y + t * ldy`, so a segment offsets both base pointers by its first row and keeps the strides. */
VegaStatus launch_rocblas_f16_gemm_strided_batched_f32(void* rocblas_handle_ptr, const uint16_t* w_f16,
                                                       const uint16_t* x_f16, float* y_out,
                                                       int n_out, int k, int n_tok,
                                                       int lda, int64_t stride_w, int ldb, int64_t stride_x,
                                                       int ldy, int64_t stride_y, int batch,
                                                       hipStream_t stream) noexcept {
    if (!split_by_prefill_rows(n_tok)) {
        return rocblas_f16_gemm_strided_batched_f32_one(rocblas_handle_ptr, w_f16, x_f16, y_out, n_out, k, n_tok,
                                                        lda, stride_w, ldb, stride_x, ldy, stride_y, batch,
                                                        stream);
    }
    size_t lo = 0u;
    for (uint32_t i = 0; i < g_prefill_rows.count; ++i) {
        const int len = static_cast<int>(g_prefill_rows.lens[i]);
        if (len <= 0) return VEGA_ERR_INVALID_ARG;
        VegaStatus st = rocblas_f16_gemm_strided_batched_f32_one(
            rocblas_handle_ptr, w_f16, x_f16 + lo * static_cast<size_t>(ldb), y_out + lo * static_cast<size_t>(ldy),
            n_out, k, len, lda, stride_w, ldb, stride_x, ldy, stride_y, batch, stream);
        if (st != VEGA_OK) return st;
        lo += static_cast<size_t>(len);
    }
    return VEGA_OK;
}

VegaStatus launch_widen_rows_f16_inplace(float* y, int64_t rows, int64_t n_cols, int64_t ldy,
                                         hipStream_t stream) noexcept {
    if (rows <= 0 || n_cols <= 0) return VEGA_OK;
    if (y == nullptr || ldy < n_cols) return VEGA_ERR_INVALID_ARG;
    hipLaunchKernelGGL(widen_rows_f16_inplace_kernel,
                       dim3(static_cast<unsigned>(rows)),
                       dim3(256),
                       0,
                       stream,
                       y, rows, n_cols, ldy);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */

extern "C" {

VegaStatus vegart_rocblas_create(int32_t device_ordinal, void** out_handle) {
    if (device_ordinal < 0 || out_handle == nullptr) return VEGA_ERR_INVALID_ARG;
    *out_handle = nullptr;
    VegaStatus st = vegart::status_from_hip(hipSetDevice(static_cast<int>(device_ordinal)));
    if (st != VEGA_OK) return st;
    rocblas_handle handle = nullptr;
    rocblas_status rst = rocblas_create_handle(&handle);
    if (rst != rocblas_status_success || handle == nullptr) return VEGA_ERR_HIP_RUNTIME;
    /* Pre-load rocBLAS Tensile code objects once per GPU so neither GPU 0 nor GPU 1 stalls on first prefill. */
    static std::mutex s_init_mu;
    static uint32_t s_init_mask = 0u;
    if (device_ordinal < 32) {
        std::lock_guard<std::mutex> lock(s_init_mu);
        const uint32_t bit = 1u << static_cast<uint32_t>(device_ordinal);
        if ((s_init_mask & bit) == 0u) {
            rocblas_initialize();
            s_init_mask |= bit;
        }
    }
    *out_handle = reinterpret_cast<void*>(handle);
    return VEGA_OK;
}

VegaStatus vegart_rocblas_destroy(int32_t device_ordinal, void* handle_ptr) {
    if (handle_ptr == nullptr) return VEGA_OK;
    if (device_ordinal >= 0) {
        (void) hipSetDevice(static_cast<int>(device_ordinal));
    }
    rocblas_status rst = rocblas_destroy_handle(reinterpret_cast<rocblas_handle>(handle_ptr));
    return (rst == rocblas_status_success) ? VEGA_OK : VEGA_ERR_HIP_RUNTIME;
}

} /* extern "C" */
