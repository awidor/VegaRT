/*
 * Standalone gfx906 Vision Tower Parity Test (FP64 CPU Reference vs vegart_vision_forward).
 *
 * Verifies:
 *   - 2x2 merge-order im2col + patch_embd GEMM + align-corners bilinear 2D pos_embd
 *   - Exact FP64-accum LayerNorm, 2D Vision NeoX RoPE (HD=72!), tiled bidirectional Flash attention
 *   - GeluTanh FFN + post_ln + 2x2 spatial merger (mm.0 -> GELU -> mm.2)
 *   - Strictly bounded error (rel_l2 < 1e-3, cosine > 0.9999, 0 NaN/Inf)
 */
#include "vegart_ffi.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static uint16_t f32_to_f16_host(float v) {
    __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

static float f16_to_f32_host(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

static double gelu_tanh_f64(double x) {
    const double k = 0.79788456080286535587989211986876;
    return 0.5 * x * (1.0 + std::tanh(k * x * (1.0 + 0.044715 * x * x)));
}

static void ln_f64(const std::vector<double>& x, const std::vector<float>& w,
                   const std::vector<float>& b, int rows, int D, double eps,
                   std::vector<double>& out) {
    out.resize(static_cast<size_t>(rows) * D);
    for (int r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (int i = 0; i < D; ++i) mean += x[static_cast<size_t>(r) * D + i];
        mean /= D;
        double var = 0.0;
        for (int i = 0; i < D; ++i) {
            double d = x[static_cast<size_t>(r) * D + i] - mean;
            var += d * d;
        }
        double inv = 1.0 / std::sqrt(var / D + eps);
        for (int i = 0; i < D; ++i) {
            out[static_cast<size_t>(r) * D + i] =
                (x[static_cast<size_t>(r) * D + i] - mean) * inv * static_cast<double>(w[i])
                + static_cast<double>(b[i]);
        }
    }
}

static void gemm_f64(const std::vector<double>& A, const std::vector<uint16_t>& W_f16,
                     const std::vector<float>& bias, int M, int K, int N,
                     std::vector<double>& C) {
    C.assign(static_cast<size_t>(M) * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = bias.empty() ? 0.0 : static_cast<double>(bias[n]);
            for (int k = 0; k < K; ++k) {
                acc += A[static_cast<size_t>(m) * K + k] *
                       static_cast<double>(f16_to_f32_host(W_f16[static_cast<size_t>(n) * K + k]));
            }
            C[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

struct Lcg {
    uint64_t s = 0x123456789abcdef0ull;
    float next(float scale) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        int32_t v = static_cast<int32_t>((s >> 33) & 0x7fffffffu);
        return (static_cast<float>(v) / 2147483647.0f - 0.5f) * 2.0f * scale;
    }
};

struct DevAlloc {
    void* ptr = nullptr;
    ~DevAlloc() {
        if (ptr != nullptr) (void)vegart_free(0, ptr);
    }
};

template <typename T>
static bool upload_vec(const std::vector<T>& v, DevAlloc& dst) {
    size_t bytes = v.size() * sizeof(T);
    if (vegart_malloc(0, bytes, &dst.ptr) != VEGA_OK) return false;
    return hipMemcpy(dst.ptr, v.data(), bytes, hipMemcpyHostToDevice) == hipSuccess;
}

} /* namespace */

int main() {
    int32_t n_dev = 0;
    if (vegart_device_count(&n_dev) != VEGA_OK || n_dev <= 0) {
        std::fprintf(stderr, "No HIP device available\n");
        return 1;
    }

    /* Use real Qwen3-VL head_dim=72 (non-power-of-2 > 64!) to test both wave64 lanes cleanly! */
    const int n_layers = 2;
    const int heads = 4;
    const int head_dim = 72;
    const int D = heads * head_dim; /* 288 */
    const int F = 512;
    const int P = 16;
    const int merge = 2;
    const int pos_grid = 6;
    const int merger_hidden = 4 * D; /* 1152 */
    const int out_dim = 320;
    const float eps = 1e-6f;
    const float rope_theta = 10000.0f;

    /* Image 128x96 -> pw=8, ph=6, N=48 patches, nx=4, ny=3, M=12 merged tokens. */
    const int img_w = 128;
    const int img_h = 96;
    const int pw = img_w / P;
    const int ph = img_h / P;
    const int N = pw * ph;
    const int M = N / 4;
    const int K0 = 3 * P * P;

    Lcg rng;
    auto mk_f16 = [&](size_t n, float sc) {
        std::vector<uint16_t> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_host(rng.next(sc));
        return out;
    };
    auto mk_f32 = [&](size_t n, float sc, float off = 0.0f) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = rng.next(sc) + off;
        return out;
    };

    auto chw = mk_f32(static_cast<size_t>(3) * img_w * img_h, 1.0f);
    auto patch_w = mk_f16(static_cast<size_t>(D) * K0, 0.05f);
    auto patch_b = mk_f32(D, 0.05f);
    auto pos_embd = mk_f32(static_cast<size_t>(pos_grid) * pos_grid * D, 0.1f);
    auto post_ln_w = mk_f32(D, 0.2f, 1.0f);
    auto post_ln_b = mk_f32(D, 0.05f);
    auto mm0_w = mk_f16(static_cast<size_t>(merger_hidden) * (4 * D), 0.03f);
    auto mm0_b = mk_f32(merger_hidden, 0.05f);
    auto mm2_w = mk_f16(static_cast<size_t>(out_dim) * merger_hidden, 0.03f);
    auto mm2_b = mk_f32(out_dim, 0.05f);

    struct HostLayer {
        std::vector<uint16_t> qkv_w, o_w, up_w, down_w;
        std::vector<float> qkv_b, o_b, up_b, down_b, ln1_w, ln1_b, ln2_w, ln2_b;
    };
    std::vector<HostLayer> hlayers(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        hlayers[il].qkv_w = mk_f16(static_cast<size_t>(3 * D) * D, 0.04f);
        hlayers[il].qkv_b = mk_f32(3 * D, 0.05f);
        hlayers[il].o_w = mk_f16(static_cast<size_t>(D) * D, 0.04f);
        hlayers[il].o_b = mk_f32(D, 0.05f);
        hlayers[il].up_w = mk_f16(static_cast<size_t>(F) * D, 0.04f);
        hlayers[il].up_b = mk_f32(F, 0.05f);
        hlayers[il].down_w = mk_f16(static_cast<size_t>(D) * F, 0.04f);
        hlayers[il].down_b = mk_f32(D, 0.05f);
        hlayers[il].ln1_w = mk_f32(D, 0.2f, 1.0f);
        hlayers[il].ln1_b = mk_f32(D, 0.05f);
        hlayers[il].ln2_w = mk_f32(D, 0.2f, 1.0f);
        hlayers[il].ln2_b = mk_f32(D, 0.05f);
    }

    /* --- FP64 Reference Forward --- */
    std::vector<int> ty(N), tx(N);
    const int nbx = pw / 2;
    for (int t = 0; t < N; ++t) {
        int b = t / 4, r = t % 4;
        ty[t] = 2 * (b / nbx) + r / 2;
        tx[t] = 2 * (b % nbx) + r % 2;
    }
    std::vector<double> A(static_cast<size_t>(N) * K0);
    const size_t plane = static_cast<size_t>(img_w) * img_h;
    for (int t = 0; t < N; ++t) {
        for (int c = 0; c < 3; ++c)
            for (int ky = 0; ky < P; ++ky)
                for (int kx = 0; kx < P; ++kx)
                    A[static_cast<size_t>(t) * K0 + c * P * P + ky * P + kx] =
                        chw[c * plane + static_cast<size_t>(ty[t] * P + ky) * img_w + tx[t] * P + kx];
    }
    std::vector<double> x;
    gemm_f64(A, patch_w, patch_b, N, K0, D, x);
    {
        float sfx = static_cast<float>(pw - 1) / static_cast<float>(pos_grid - 1);
        float sfy = static_cast<float>(ph - 1) / static_cast<float>(pos_grid - 1);
        for (int t = 0; t < N; ++t) {
            float fy = static_cast<float>(ty[t]) / sfy;
            float fx = static_cast<float>(tx[t]) / sfx;
            int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, pos_grid - 1);
            int y1 = std::clamp(y0 + 1, 0, pos_grid - 1);
            int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, pos_grid - 1);
            int x1 = std::clamp(x0 + 1, 0, pos_grid - 1);
            double dy = std::clamp(static_cast<double>(fy - y0), 0.0, 1.0);
            double dx = std::clamp(static_cast<double>(fx - x0), 0.0, 1.0);
            for (int i = 0; i < D; ++i) {
                double a = pos_embd[(static_cast<size_t>(y0) * pos_grid + x0) * D + i];
                double b = pos_embd[(static_cast<size_t>(y0) * pos_grid + x1) * D + i];
                double c = pos_embd[(static_cast<size_t>(y1) * pos_grid + x0) * D + i];
                double d = pos_embd[(static_cast<size_t>(y1) * pos_grid + x1) * D + i];
                x[static_cast<size_t>(t) * D + i] +=
                    a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + c * (1 - dx) * dy + d * dx * dy;
            }
        }
    }
    const int half = head_dim / 2;
    const int quarter = head_dim / 4;
    std::vector<double> rcos(static_cast<size_t>(N) * half), rsin(static_cast<size_t>(N) * half);
    const double th_sc = std::pow(static_cast<double>(rope_theta), -2.0 / static_cast<double>(half));
    for (int t = 0; t < N; ++t) {
        for (int j = 0; j < half; ++j) {
            double pos = static_cast<double>(j < quarter ? ty[t] : tx[t]);
            double inv = std::pow(th_sc, static_cast<double>(j % quarter));
            rcos[static_cast<size_t>(t) * half + j] = std::cos(pos * inv);
            rsin[static_cast<size_t>(t) * half + j] = std::sin(pos * inv);
        }
    }
    const double kq_scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    for (int il = 0; il < n_layers; ++il) {
        const auto& L = hlayers[il];
        std::vector<double> h, qkv, ctx(static_cast<size_t>(N) * D, 0.0), tmp, up;
        ln_f64(x, L.ln1_w, L.ln1_b, N, D, eps, h);
        gemm_f64(h, L.qkv_w, L.qkv_b, N, D, 3 * D, qkv);
        for (int t = 0; t < N; ++t) {
            for (int part = 0; part < 2; ++part) {
                for (int hh = 0; hh < heads; ++hh) {
                    double* v = &qkv[static_cast<size_t>(t) * 3 * D + part * D + hh * head_dim];
                    for (int j = 0; j < half; ++j) {
                        double a = v[j], b = v[j + half];
                        double c = rcos[static_cast<size_t>(t) * half + j];
                        double s = rsin[static_cast<size_t>(t) * half + j];
                        v[j] = a * c - b * s;
                        v[j + half] = a * s + b * c;
                    }
                }
            }
        }
        for (int hh = 0; hh < heads; ++hh) {
            for (int qi = 0; qi < N; ++qi) {
                std::vector<double> sc(N);
                double mx = -1e300;
                for (int kj = 0; kj < N; ++kj) {
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += qkv[static_cast<size_t>(qi) * 3 * D + hh * head_dim + d] *
                               qkv[static_cast<size_t>(kj) * 3 * D + D + hh * head_dim + d];
                    }
                    sc[kj] = dot * kq_scale;
                    mx = std::max(mx, sc[kj]);
                }
                double den = 0.0;
                for (int kj = 0; kj < N; ++kj) { sc[kj] = std::exp(sc[kj] - mx); den += sc[kj]; }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int kj = 0; kj < N; ++kj) {
                        acc += (sc[kj] / den) * qkv[static_cast<size_t>(kj) * 3 * D + 2 * D + hh * head_dim + d];
                    }
                    ctx[static_cast<size_t>(qi) * D + hh * head_dim + d] = acc;
                }
            }
        }
        gemm_f64(ctx, L.o_w, L.o_b, N, D, D, tmp);
        for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];
        ln_f64(x, L.ln2_w, L.ln2_b, N, D, eps, h);
        gemm_f64(h, L.up_w, L.up_b, N, D, F, up);
        for (double& v : up) v = gelu_tanh_f64(v);
        gemm_f64(up, L.down_w, L.down_b, N, F, D, tmp);
        for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];
    }
    std::vector<double> h_post, m1, ref_out;
    ln_f64(x, post_ln_w, post_ln_b, N, D, eps, h_post);
    gemm_f64(h_post, mm0_w, mm0_b, M, 4 * D, merger_hidden, m1);
    for (double& v : m1) v = gelu_tanh_f64(v);
    gemm_f64(m1, mm2_w, mm2_b, M, merger_hidden, out_dim, ref_out);

    /* --- GPU Forward via vegart_vision_forward --- */
    void* rb = nullptr;
    VegaStreamHandle stream = nullptr;
    if (vegart_rocblas_create(0, &rb) != VEGA_OK || vegart_stream_create(0, 0, &stream) != VEGA_OK) {
        std::fprintf(stderr, "Failed to init rocBLAS/stream\n");
        return 1;
    }

    DevAlloc d_chw, d_patch_w, d_patch_b, d_pos, d_post_w, d_post_b, d_mm0_w, d_mm0_b, d_mm2_w, d_mm2_b, d_out, d_scratch;
    if (!upload_vec(chw, d_chw) || !upload_vec(patch_w, d_patch_w) || !upload_vec(patch_b, d_patch_b) ||
        !upload_vec(pos_embd, d_pos) || !upload_vec(post_ln_w, d_post_w) || !upload_vec(post_ln_b, d_post_b) ||
        !upload_vec(mm0_w, d_mm0_w) || !upload_vec(mm0_b, d_mm0_b) || !upload_vec(mm2_w, d_mm2_w) ||
        !upload_vec(mm2_b, d_mm2_b)) {
        std::fprintf(stderr, "Failed to upload vision weights\n");
        return 1;
    }
    if (vegart_malloc(0, static_cast<size_t>(M) * out_dim * sizeof(float), &d_out.ptr) != VEGA_OK ||
        vegart_malloc(0, 32u * 1024u * 1024u, &d_scratch.ptr) != VEGA_OK) {
        std::fprintf(stderr, "Failed to allocate output/scratch\n");
        return 1;
    }

    std::vector<DevAlloc> layer_allocs(static_cast<size_t>(n_layers) * 12);
    std::vector<VegaVisionLayerWeights> dlayers(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        size_t b = static_cast<size_t>(il) * 12;
        bool ok = upload_vec(hlayers[il].qkv_w, layer_allocs[b + 0]) &&
                  upload_vec(hlayers[il].qkv_b, layer_allocs[b + 1]) &&
                  upload_vec(hlayers[il].o_w, layer_allocs[b + 2]) &&
                  upload_vec(hlayers[il].o_b, layer_allocs[b + 3]) &&
                  upload_vec(hlayers[il].up_w, layer_allocs[b + 4]) &&
                  upload_vec(hlayers[il].up_b, layer_allocs[b + 5]) &&
                  upload_vec(hlayers[il].down_w, layer_allocs[b + 6]) &&
                  upload_vec(hlayers[il].down_b, layer_allocs[b + 7]) &&
                  upload_vec(hlayers[il].ln1_w, layer_allocs[b + 8]) &&
                  upload_vec(hlayers[il].ln1_b, layer_allocs[b + 9]) &&
                  upload_vec(hlayers[il].ln2_w, layer_allocs[b + 10]) &&
                  upload_vec(hlayers[il].ln2_b, layer_allocs[b + 11]);
        if (!ok) return 1;
        dlayers[il] = VegaVisionLayerWeights{
            static_cast<const uint16_t*>(layer_allocs[b + 0].ptr),
            static_cast<const float*>(layer_allocs[b + 1].ptr),
            static_cast<const uint16_t*>(layer_allocs[b + 2].ptr),
            static_cast<const float*>(layer_allocs[b + 3].ptr),
            static_cast<const uint16_t*>(layer_allocs[b + 4].ptr),
            static_cast<const float*>(layer_allocs[b + 5].ptr),
            static_cast<const uint16_t*>(layer_allocs[b + 6].ptr),
            static_cast<const float*>(layer_allocs[b + 7].ptr),
            static_cast<const float*>(layer_allocs[b + 8].ptr),
            static_cast<const float*>(layer_allocs[b + 9].ptr),
            static_cast<const float*>(layer_allocs[b + 10].ptr),
            static_cast<const float*>(layer_allocs[b + 11].ptr),
        };
    }

    VegaVisionContext vctx{};
    vctx.abi_version = VEGART_FFI_ABI_VERSION;
    vctx.struct_size = sizeof(VegaVisionContext);
    vctx.device_ordinal = 0;
    vctx.n_layers = n_layers;
    vctx.width = D;
    vctx.heads = heads;
    vctx.head_dim = head_dim;
    vctx.ffn = F;
    vctx.patch = P;
    vctx.merge = merge;
    vctx.pos_grid = pos_grid;
    vctx.merger_hidden = merger_hidden;
    vctx.out_dim = out_dim;
    vctx.eps = eps;
    vctx.rope_theta = rope_theta;
    vctx.rocblas_handle = rb;
    vctx.patch_w_f16 = static_cast<const uint16_t*>(d_patch_w.ptr);
    vctx.patch_b_f32 = static_cast<const float*>(d_patch_b.ptr);
    vctx.pos_embd_f32 = static_cast<const float*>(d_pos.ptr);
    vctx.post_ln_w_f32 = static_cast<const float*>(d_post_w.ptr);
    vctx.post_ln_b_f32 = static_cast<const float*>(d_post_b.ptr);
    vctx.mm0_w_f16 = static_cast<const uint16_t*>(d_mm0_w.ptr);
    vctx.mm0_b_f32 = static_cast<const float*>(d_mm0_b.ptr);
    vctx.mm2_w_f16 = static_cast<const uint16_t*>(d_mm2_w.ptr);
    vctx.mm2_b_f32 = static_cast<const float*>(d_mm2_b.ptr);
    vctx.layers = dlayers.data();
    vctx.scratch_base = d_scratch.ptr;
    vctx.scratch_bytes = 32u * 1024u * 1024u;

    VegaStatus st = vegart_vision_forward(&vctx, static_cast<const float*>(d_chw.ptr),
                                          img_w, img_h, static_cast<float*>(d_out.ptr), stream);
    if (st != VEGA_OK || vegart_stream_sync(stream) != VEGA_OK) {
        std::fprintf(stderr, "vegart_vision_forward failed: st=%d\n", st);
        return 1;
    }

    std::vector<float> gpu_out(static_cast<size_t>(M) * out_dim);
    if (hipMemcpy(gpu_out.data(), d_out.ptr, gpu_out.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return 1;
    }

    /* Repeat determinism audit across 8 runs to catch any LDS/wavefront race conditions. */
    std::vector<float> gpu_repeat(gpu_out.size());
    size_t total_repeat_diffs = 0;
    for (int rep = 0; rep < 8; ++rep) {
        if (vegart_vision_forward(&vctx, static_cast<const float*>(d_chw.ptr),
                                  img_w, img_h, static_cast<float*>(d_out.ptr), stream) != VEGA_OK ||
            vegart_stream_sync(stream) != VEGA_OK ||
            hipMemcpy(gpu_repeat.data(), d_out.ptr, gpu_repeat.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            std::fprintf(stderr, "Repeat vision run %d failed\n", rep);
            return 1;
        }
        for (size_t i = 0; i < gpu_out.size(); ++i) {
            if (std::memcmp(&gpu_out[i], &gpu_repeat[i], sizeof(float)) != 0) {
                ++total_repeat_diffs;
            }
        }
    }

    double err2 = 0.0, ref2 = 0.0, dot = 0.0, g2 = 0.0;
    int n_nan = 0;
    for (size_t i = 0; i < gpu_out.size(); ++i) {
        if (!std::isfinite(gpu_out[i])) { ++n_nan; continue; }
        double g = static_cast<double>(gpu_out[i]);
        double r = ref_out[i];
        double d = g - r;
        err2 += d * d;
        ref2 += r * r;
        g2 += g * g;
        dot += g * r;
    }
    double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
    double cos = dot / std::sqrt(std::max(g2 * ref2, 1e-30));
    std::printf("[test_vision_parity] M=%d out_dim=%d rel_l2=%.3e cosine=%.7f nan=%d repeat_diffs=%zu\n",
                M, out_dim, rel_l2, cos, n_nan, total_repeat_diffs);

    /* Full Qwen3-VL width (D=1152 = 4*256+128 wave-asymmetric width, N=1040 patches, 4 layers)
     * 10x bitwise determinism stress test (specifically catches wave-skewed LDS hazards!). */
    {
        const int big_layers = 4;
        const int big_heads = 16;
        const int big_hd = 72;
        const int big_D = big_heads * big_hd; /* 1152 */
        const int big_F = 1536;
        const int big_w = 640;
        const int big_h = 416; /* N=1040 patches, M=260 merged tokens */
        const int big_M = (big_w / P) * (big_h / P) / 4;
        const int big_hid = 4 * big_D;
        const int big_out_dim = 512;
        const int big_pg = 48;

        auto b_chw = mk_f32(static_cast<size_t>(3) * big_w * big_h, 1.0f);
        auto b_pw = mk_f16(static_cast<size_t>(big_D) * K0, 0.04f);
        auto b_pb = mk_f32(big_D, 0.05f);
        auto b_pos = mk_f32(static_cast<size_t>(big_pg) * big_pg * big_D, 0.05f);
        auto b_plw = mk_f32(big_D, 0.2f, 1.0f);
        auto b_plb = mk_f32(big_D, 0.05f);
        auto b_m0w = mk_f16(static_cast<size_t>(big_hid) * (4 * big_D), 0.02f);
        auto b_m0b = mk_f32(big_hid, 0.05f);
        auto b_m2w = mk_f16(static_cast<size_t>(big_out_dim) * big_hid, 0.02f);
        auto b_m2b = mk_f32(big_out_dim, 0.05f);

        DevAlloc db_chw, db_pw, db_pb, db_pos, db_plw, db_plb, db_m0w, db_m0b, db_m2w, db_m2b, db_out, db_scr;
        if (!upload_vec(b_chw, db_chw) || !upload_vec(b_pw, db_pw) || !upload_vec(b_pb, db_pb) ||
            !upload_vec(b_pos, db_pos) || !upload_vec(b_plw, db_plw) || !upload_vec(b_plb, db_plb) ||
            !upload_vec(b_m0w, db_m0w) || !upload_vec(b_m0b, db_m0b) || !upload_vec(b_m2w, db_m2w) ||
            !upload_vec(b_m2b, db_m2b)) {
            return 1;
        }
        const size_t big_scr_bytes = 96u * 1024u * 1024u;
        if (vegart_malloc(0, static_cast<size_t>(big_M) * big_out_dim * sizeof(float), &db_out.ptr) != VEGA_OK ||
            vegart_malloc(0, big_scr_bytes, &db_scr.ptr) != VEGA_OK) {
            return 1;
        }
        std::vector<DevAlloc> bl_allocs(static_cast<size_t>(big_layers) * 12);
        std::vector<VegaVisionLayerWeights> bl_views(big_layers);
        for (int il = 0; il < big_layers; ++il) {
            size_t b = static_cast<size_t>(il) * 12;
            bool ok = upload_vec(mk_f16(static_cast<size_t>(3 * big_D) * big_D, 0.03f), bl_allocs[b + 0]) &&
                      upload_vec(mk_f32(3 * big_D, 0.05f), bl_allocs[b + 1]) &&
                      upload_vec(mk_f16(static_cast<size_t>(big_D) * big_D, 0.03f), bl_allocs[b + 2]) &&
                      upload_vec(mk_f32(big_D, 0.05f), bl_allocs[b + 3]) &&
                      upload_vec(mk_f16(static_cast<size_t>(big_F) * big_D, 0.03f), bl_allocs[b + 4]) &&
                      upload_vec(mk_f32(big_F, 0.05f), bl_allocs[b + 5]) &&
                      upload_vec(mk_f16(static_cast<size_t>(big_D) * big_F, 0.03f), bl_allocs[b + 6]) &&
                      upload_vec(mk_f32(big_D, 0.05f), bl_allocs[b + 7]) &&
                      upload_vec(mk_f32(big_D, 0.2f, 1.0f), bl_allocs[b + 8]) &&
                      upload_vec(mk_f32(big_D, 0.05f), bl_allocs[b + 9]) &&
                      upload_vec(mk_f32(big_D, 0.2f, 1.0f), bl_allocs[b + 10]) &&
                      upload_vec(mk_f32(big_D, 0.05f), bl_allocs[b + 11]);
            if (!ok) return 1;
            bl_views[il] = VegaVisionLayerWeights{
                static_cast<const uint16_t*>(bl_allocs[b + 0].ptr),
                static_cast<const float*>(bl_allocs[b + 1].ptr),
                static_cast<const uint16_t*>(bl_allocs[b + 2].ptr),
                static_cast<const float*>(bl_allocs[b + 3].ptr),
                static_cast<const uint16_t*>(bl_allocs[b + 4].ptr),
                static_cast<const float*>(bl_allocs[b + 5].ptr),
                static_cast<const uint16_t*>(bl_allocs[b + 6].ptr),
                static_cast<const float*>(bl_allocs[b + 7].ptr),
                static_cast<const float*>(bl_allocs[b + 8].ptr),
                static_cast<const float*>(bl_allocs[b + 9].ptr),
                static_cast<const float*>(bl_allocs[b + 10].ptr),
                static_cast<const float*>(bl_allocs[b + 11].ptr),
            };
        }
        VegaVisionContext bctx = vctx;
        bctx.n_layers = big_layers;
        bctx.width = big_D;
        bctx.heads = big_heads;
        bctx.head_dim = big_hd;
        bctx.ffn = big_F;
        bctx.pos_grid = big_pg;
        bctx.merger_hidden = big_hid;
        bctx.out_dim = big_out_dim;
        bctx.patch_w_f16 = static_cast<const uint16_t*>(db_pw.ptr);
        bctx.patch_b_f32 = static_cast<const float*>(db_pb.ptr);
        bctx.pos_embd_f32 = static_cast<const float*>(db_pos.ptr);
        bctx.post_ln_w_f32 = static_cast<const float*>(db_plw.ptr);
        bctx.post_ln_b_f32 = static_cast<const float*>(db_plb.ptr);
        bctx.mm0_w_f16 = static_cast<const uint16_t*>(db_m0w.ptr);
        bctx.mm0_b_f32 = static_cast<const float*>(db_m0b.ptr);
        bctx.mm2_w_f16 = static_cast<const uint16_t*>(db_m2w.ptr);
        bctx.mm2_b_f32 = static_cast<const float*>(db_m2b.ptr);
        bctx.layers = bl_views.data();
        bctx.scratch_base = db_scr.ptr;
        bctx.scratch_bytes = big_scr_bytes;

        std::vector<float> big_ref(static_cast<size_t>(big_M) * big_out_dim);
        std::vector<float> big_cur(big_ref.size());
        size_t big_diffs = 0;
        for (int rep = 0; rep < 10; ++rep) {
            if (vegart_vision_forward(&bctx, static_cast<const float*>(db_chw.ptr),
                                      big_w, big_h, static_cast<float*>(db_out.ptr), stream) != VEGA_OK ||
                vegart_stream_sync(stream) != VEGA_OK ||
                hipMemcpy(big_cur.data(), db_out.ptr, big_cur.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                std::fprintf(stderr, "Big-width determinism run %d failed\n", rep);
                return 1;
            }
            if (rep == 0) {
                big_ref = big_cur;
            } else {
                for (size_t i = 0; i < big_ref.size(); ++i) {
                    if (std::memcmp(&big_ref[i], &big_cur[i], sizeof(float)) != 0) ++big_diffs;
                }
            }
        }
        std::printf("[test_vision_parity] D=1152 N=1040 10x determinism diffs=%zu / %zu\n",
                    big_diffs, big_ref.size() * 9);
        total_repeat_diffs += big_diffs;
    }

    (void)vegart_stream_destroy(stream);
    (void)vegart_rocblas_destroy(0, rb);

    if (n_nan != 0 || rel_l2 >= 1e-3 || cos < 0.9999 || total_repeat_diffs != 0) {
        std::fprintf(stderr, "FAIL: vision parity gate violated!\n");
        return 1;
    }
    std::printf("PASS: test_vision_parity\n");
    return 0;
}
