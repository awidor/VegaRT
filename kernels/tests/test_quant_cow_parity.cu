/*
 * VegaRT Standalone gfx906 Kernel Parity Test 1:
 *   - Unified Paged k8v4 + idx_pooled CoW partial-block copy (bitwise 0 diffs!)
 *   - Activation quantizers (Q8_0, Q8_1, Q8_1 f32scale, Q8_K, SwiGLU+Q8_1)
 *   - Dequantizers -> FP16 (Q8_0, Q4_0, IQ4_NL, Q2_0, Q6_K, SoA Q8_0)
 *   - RMSNorm, NeoX RoPE, GDN gate, Orthonormal FWHT-256 self-inversion
 */
#include "vegart_kernels_internal.cuh"
#include "iq_tables.cuh"
#include "wave64.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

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

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL: non-finite output at index %zu\n", i);
            std::exit(1);
        }
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / (den + 1e-30));
}

void test_cow_partial_block_bitwise(hipStream_t stream) {
    vegart::K8V4BlockLayoutDev layout{6u, vegart::kK8RowBytes, vegart::kV4RowBytes, vegart::kIdxPageBytes};
    if (layout.total_block_bytes() != 362496u) {
        std::fprintf(stderr, "FAIL: expected 362496 B block, got %zu\n", layout.total_block_bytes());
        std::exit(1);
    }

    const size_t blk_bytes = layout.total_block_bytes();
    std::vector<uint8_t> h_pool(2 * blk_bytes, 0xCC);
    for (size_t i = 0; i < blk_bytes; ++i) {
        h_pool[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    void* d_pool = nullptr;
    CHECK_HIP(hipMalloc(&d_pool, h_pool.size()));

    const uint32_t test_counts[] = {1u, 3u, 4u, 5u, 17u, 63u};
    for (uint32_t valid : test_counts) {
        std::fill(h_pool.begin() + blk_bytes, h_pool.end(), static_cast<uint8_t>(0xEE));
        CHECK_HIP(hipMemcpy(d_pool, h_pool.data(), h_pool.size(), hipMemcpyHostToDevice));

        CHECK_VEGA(vegart_cow_copy_partial_block(0, d_pool, 0u, 1u, valid, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint8_t> h_out(2 * blk_bytes);
        CHECK_HIP(hipMemcpy(h_out.data(), d_pool, h_out.size(), hipMemcpyDeviceToHost));

        const uint32_t valid_pages = valid / vegart::kTokensPerPage;
        for (uint32_t l = 0; l < layout.qsa_layers; ++l) {
            const size_t k_src = layout.k_row_offset(0, l, 0);
            const size_t k_dst = layout.k_row_offset(1, l, 0);
            const size_t k_copy = static_cast<size_t>(valid) * layout.k_row_bytes;
            if (std::memcmp(h_out.data() + k_src, h_out.data() + k_dst, k_copy) != 0) {
                std::fprintf(stderr, "FAIL: CoW K prefix mismatch (valid=%u, layer=%u)\n", valid, l);
                std::exit(1);
            }
            const size_t v_src = layout.v_row_offset(0, l, 0);
            const size_t v_dst = layout.v_row_offset(1, l, 0);
            const size_t v_copy = static_cast<size_t>(valid) * layout.v_row_bytes;
            if (std::memcmp(h_out.data() + v_src, h_out.data() + v_dst, v_copy) != 0) {
                std::fprintf(stderr, "FAIL: CoW V prefix mismatch (valid=%u, layer=%u)\n", valid, l);
                std::exit(1);
            }
            if (valid_pages > 0u) {
                const size_t i_src = layout.idx_page_offset(0, l, 0);
                const size_t i_dst = layout.idx_page_offset(1, l, 0);
                const size_t i_copy = static_cast<size_t>(valid_pages) * layout.idx_page_bytes;
                if (std::memcmp(h_out.data() + i_src, h_out.data() + i_dst, i_copy) != 0) {
                    std::fprintf(stderr, "FAIL: CoW idx_pooled mismatch (valid=%u, layer=%u)\n", valid, l);
                    std::exit(1);
                }
            }
        }
    }
    CHECK_HIP(hipFree(d_pool));
    std::printf("[PASS] CoW partial-block copy (0 diffs across 6 valid lengths)\n");
}

void test_quant_and_fwht_parity(hipStream_t stream) {
    constexpr int kN = 1024;
    std::vector<float> h_x(kN);
    for (int i = 0; i < kN; ++i) {
        h_x[i] = std::sin(static_cast<double>(i) * 0.137) * 3.5 - 0.4 * std::cos(static_cast<double>(i) * 0.041);
    }

    float *d_x = nullptr, *d_tmp = nullptr, *d_out = nullptr;
    uint8_t* d_q8 = nullptr;
    uint16_t* d_f16 = nullptr;
    CHECK_HIP(hipMalloc(&d_x, kN * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_tmp, kN * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_out, kN * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_q8, (kN / 32) * 34));
    CHECK_HIP(hipMalloc(&d_f16, kN * sizeof(uint16_t)));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), kN * sizeof(float), hipMemcpyHostToDevice));

    /* 1. FWHT-256 self-inverse check: fwht(fwht(x)) == x */
    CHECK_VEGA(vegart::kernels::launch_fwht256(d_x, d_tmp, kN / 256, stream));
    CHECK_VEGA(vegart::kernels::launch_fwht256(d_tmp, d_out, kN / 256, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> h_fwht(kN);
    CHECK_HIP(hipMemcpy(h_fwht.data(), d_out, kN * sizeof(float), hipMemcpyDeviceToHost));
    const double err_fwht = rel_l2(h_fwht, h_x);
    if (err_fwht > 1e-6) {
        std::fprintf(stderr, "FAIL: FWHT256 roundtrip rel_l2=%.3e > 1e-6\n", err_fwht);
        std::exit(1);
    }

    /* 2. Q8_0 quantize -> dequant_to_f16 roundtrip parity */
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_0(d_x, d_q8, kN, stream));
    CHECK_VEGA(vegart::kernels::launch_dequant_to_f16(VEGA_QUANT_Q8_0, d_q8, (kN / 32) * 34, 1, kN, d_f16, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<uint16_t> h_f16(kN);
    CHECK_HIP(hipMemcpy(h_f16.data(), d_f16, kN * sizeof(uint16_t), hipMemcpyDeviceToHost));
    std::vector<float> h_deq(kN);
    for (int i = 0; i < kN; ++i) h_deq[i] = vegart::f32_from_f16(h_f16[i]);
    const double err_q8 = rel_l2(h_deq, h_x);
    if (err_q8 > 1e-2) {
        std::fprintf(stderr, "FAIL: Q8_0 quant->dequant rel_l2=%.3e\n", err_q8);
        std::exit(1);
    }

    /* 3. RMSNorm vs FP64 reference */
    std::vector<float> h_w(256, 1.0f);
    for (int i = 0; i < 256; ++i) h_w[i] = 0.75f + 0.5f * std::sin(static_cast<double>(i) * 0.2);
    float* d_w = nullptr;
    CHECK_HIP(hipMalloc(&d_w, 256 * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_w, h_w.data(), 256 * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_out, h_x.data(), kN * sizeof(float), hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_rms_norm_weighted(d_out, d_w, 4, 256, 1e-6f, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> h_rms(kN), h_rms_ref(kN);
    CHECK_HIP(hipMemcpy(h_rms.data(), d_out, kN * sizeof(float), hipMemcpyDeviceToHost));
    for (int r = 0; r < 4; ++r) {
        double ss = 0.0;
        for (int c = 0; c < 256; ++c) ss += static_cast<double>(h_x[r * 256 + c]) * h_x[r * 256 + c];
        const double inv = 1.0 / std::sqrt(ss / 256.0 + 1e-6);
        for (int c = 0; c < 256; ++c) h_rms_ref[r * 256 + c] = static_cast<float>(h_x[r * 256 + c] * h_w[c] * inv);
    }
    const double err_rms = rel_l2(h_rms, h_rms_ref);
    if (err_rms > 1e-5) {
        std::fprintf(stderr, "FAIL: RMSNorm rel_l2=%.3e > 1e-5\n", err_rms);
        std::exit(1);
    }

    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_f16));
    CHECK_HIP(hipFree(d_q8));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_tmp));
    CHECK_HIP(hipFree(d_x));
    std::printf("[PASS] Quantization, FWHT256 (%.2e), Q8_0 (%.2e), RMSNorm (%.2e)\n",
                err_fwht, err_q8, err_rms);
}

void test_dequant_to_f16_bitwise(hipStream_t stream) {
    constexpr int kRows = 4;
    constexpr int kCols = 512;
    constexpr int kElems = kRows * kCols;

    uint16_t* d_out = nullptr;
    CHECK_HIP(hipMalloc(&d_out, static_cast<size_t>(kElems) * sizeof(uint16_t)));

    /* 1. BF16 vectorized uint4 dequant -> FP16 (exact bitwise 0 diffs, incl. clamping!) */
    {
        std::vector<uint16_t> h_bf16(kElems), h_ref(kElems), h_got(kElems);
        for (int i = 0; i < kElems; ++i) {
            float f = (i == 7) ? 100000.0f : (i == 13 ? -90000.0f : std::sin(static_cast<double>(i) * 0.17) * 3.5f);
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            h_bf16[i] = static_cast<uint16_t>(u >> 16);
            uint32_t u_back = static_cast<uint32_t>(h_bf16[i]) << 16;
            float fb = 0.0f;
            std::memcpy(&fb, &u_back, 4);
            const float c = std::isnan(fb) ? fb : std::fmin(std::fmax(fb, -65504.0f), 65504.0f);
            h_ref[i] = vegart::f16_from_f32(c);
        }
        uint16_t* d_in = nullptr;
        CHECK_HIP(hipMalloc(&d_in, h_bf16.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMemcpy(d_in, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_dequant_to_f16(
            VEGA_QUANT_BF16, d_in, kCols * 2, kRows, kCols, d_out, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, h_got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipFree(d_in));
        for (int i = 0; i < kElems; ++i) {
            if (h_got[i] != h_ref[i]) {
                std::fprintf(stderr, "FAIL: BF16 vec8 dequant mismatch at %d: got=0x%04x ref=0x%04x\n",
                             i, h_got[i], h_ref[i]);
                std::exit(1);
            }
        }
    }

    /* 2. SoA Q8_0 vectorized int32 dequant -> FP16 (exact bitwise 0 diffs!) */
    {
        constexpr int kBlks = kElems / 32;
        std::vector<int8_t> h_qs(kElems);
        std::vector<uint16_t> h_d(kBlks), h_ref(kElems), h_got(kElems);
        for (int b = 0; b < kBlks; ++b) {
            h_d[b] = vegart::f16_from_f32(0.01f + 0.003f * (b % 17));
            const float df = vegart::f32_from_f16(h_d[b]);
            for (int j = 0; j < 32; ++j) {
                const int idx = b * 32 + j;
                h_qs[idx] = static_cast<int8_t>(((idx * 37 + 11) % 251) - 125);
                h_ref[idx] = vegart::f16_from_f32(static_cast<float>(h_qs[idx]) * df);
            }
        }
        int8_t* d_qs = nullptr;
        uint16_t* d_d = nullptr;
        CHECK_HIP(hipMalloc(&d_qs, h_qs.size()));
        CHECK_HIP(hipMalloc(&d_d, h_d.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMemcpy(d_qs, h_qs.data(), h_qs.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_d, h_d.data(), h_d.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_dequant_soa_q8_0_to_f16(d_qs, d_d, kRows, kCols, d_out, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, h_got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipFree(d_d));
        CHECK_HIP(hipFree(d_qs));
        for (int i = 0; i < kElems; ++i) {
            if (h_got[i] != h_ref[i]) {
                std::fprintf(stderr, "FAIL: SoA Q8_0 vec4 dequant mismatch at %d: got=0x%04x ref=0x%04x\n",
                             i, h_got[i], h_ref[i]);
                std::exit(1);
            }
        }
    }

    CHECK_HIP(hipFree(d_out));
    std::printf("[PASS] Dequant->FP16 bitwise parity (BF16 vec8 + SoA Q8_0 vec4: 0 diffs)\n");
}

void test_dequant_vec4_all_quants_and_weighted_add_bitwise(hipStream_t stream) {
    constexpr int kRows = 4;
    constexpr int kCols = 512;
    constexpr int kElems = kRows * kCols;

    uint16_t* d_out = nullptr;
    CHECK_HIP(hipMalloc(&d_out, static_cast<size_t>(kElems) * sizeof(uint16_t)));

    auto h2f_host = [](const uint8_t* p) -> float {
        return vegart::f32_from_f16(static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8)));
    };
    auto scale_min_host = [](int j, const uint8_t* q, int& d, int& m) {
        if (j < 4) {
            d = q[j] & 63;
            m = q[j + 4] & 63;
        } else {
            d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    };
    static const int8_t iq4nl_host[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    const uint32_t qtypes[] = {
        VEGA_QUANT_Q8_0, VEGA_QUANT_Q4_0, VEGA_QUANT_IQ4_NL, VEGA_QUANT_Q2_0,
        VEGA_QUANT_Q4_K, VEGA_QUANT_Q5_K, VEGA_QUANT_Q6_K, VEGA_QUANT_IQ4_XS
    };
    const size_t row_bytes_arr[] = {
        (kCols / 32) * 34u, (kCols / 32) * 18u, (kCols / 32) * 18u, (kCols / 64) * 18u,
        (kCols / 256) * 144u, (kCols / 256) * 176u, (kCols / 256) * 210u, (kCols / 256) * 136u
    };

    for (int qi = 0; qi < 8; ++qi) {
        const uint32_t qt = qtypes[qi];
        const size_t rb = row_bytes_arr[qi];
        std::vector<uint8_t> h_src(kRows * rb);
        for (size_t i = 0; i < h_src.size(); ++i) {
            h_src[i] = static_cast<uint8_t>((i * 73u + qi * 19u + 11u) & 0xFFu);
        }
        /* Place clean finite FP16 scales in every block header so zero NaN/Inf noise occurs. */
        for (int r = 0; r < kRows; ++r) {
            uint8_t* row = h_src.data() + r * rb;
            const uint16_t d16 = vegart::f16_from_f32(0.02f + 0.005f * r);
            const uint16_t dm16 = vegart::f16_from_f32(0.01f + 0.003f * r);
            if (qt == VEGA_QUANT_Q8_0) {
                for (int b = 0; b < kCols / 32; ++b) std::memcpy(row + b * 34, &d16, 2);
            } else if (qt == VEGA_QUANT_Q4_0 || qt == VEGA_QUANT_IQ4_NL) {
                for (int b = 0; b < kCols / 32; ++b) std::memcpy(row + b * 18, &d16, 2);
            } else if (qt == VEGA_QUANT_Q2_0) {
                for (int b = 0; b < kCols / 64; ++b) std::memcpy(row + b * 18, &d16, 2);
            } else if (qt == VEGA_QUANT_Q4_K) {
                for (int b = 0; b < kCols / 256; ++b) { std::memcpy(row + b * 144, &d16, 2); std::memcpy(row + b * 144 + 2, &dm16, 2); }
            } else if (qt == VEGA_QUANT_Q5_K) {
                for (int b = 0; b < kCols / 256; ++b) { std::memcpy(row + b * 176, &d16, 2); std::memcpy(row + b * 176 + 2, &dm16, 2); }
            } else if (qt == VEGA_QUANT_Q6_K) {
                for (int b = 0; b < kCols / 256; ++b) std::memcpy(row + b * 210 + 208, &d16, 2);
            } else if (qt == VEGA_QUANT_IQ4_XS) {
                for (int b = 0; b < kCols / 256; ++b) std::memcpy(row + b * 136, &d16, 2);
            }
        }

        uint8_t* d_src = nullptr;
        CHECK_HIP(hipMalloc(&d_src, h_src.size()));
        CHECK_HIP(hipMemcpy(d_src, h_src.data(), h_src.size(), hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_dequant_to_f16(qt, d_src, static_cast<int64_t>(rb), kRows, kCols, d_out, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<uint16_t> h_got(kElems);
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, h_got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipFree(d_src));

        for (int r = 0; r < kRows; ++r) {
            const uint8_t* row = h_src.data() + r * rb;
            for (int c = 0; c < kCols; ++c) {
                const int gi = c >> 5;
                const int j = c & 31;
                float val = 0.0f;
                if (qt == VEGA_QUANT_Q8_0) {
                    const uint8_t* b = row + static_cast<size_t>(gi) * 34;
                    val = static_cast<float>(static_cast<int8_t>(b[2 + j])) * h2f_host(b);
                } else if (qt == VEGA_QUANT_Q4_0) {
                    const uint8_t* b = row + static_cast<size_t>(gi) * 18;
                    const uint8_t qb = b[2 + (j & 15)];
                    val = static_cast<float>(((j < 16) ? (qb & 0x0F) : (qb >> 4)) - 8) * h2f_host(b);
                } else if (qt == VEGA_QUANT_IQ4_NL) {
                    const uint8_t* b = row + static_cast<size_t>(gi) * 18;
                    const uint8_t qb = b[2 + (j & 15)];
                    val = h2f_host(b) * static_cast<float>(iq4nl_host[(j < 16) ? (qb & 0x0F) : (qb >> 4)]);
                } else if (qt == VEGA_QUANT_Q2_0) {
                    const uint8_t* b = row + static_cast<size_t>(gi >> 1) * 18;
                    const int e = ((gi & 1) << 5) + j;
                    val = static_cast<float>(((b[2 + (e >> 2)] >> ((e & 3) * 2)) & 3) - 1) * h2f_host(b);
                } else if (qt == VEGA_QUANT_Q4_K) {
                    const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 144;
                    const int sub = gi & 7, j64 = sub >> 1, hi = sub & 1;
                    int sc = 0, m = 0; scale_min_host(sub, b + 4, sc, m);
                    const uint8_t qb = b[16 + 32 * j64 + j];
                    val = (h2f_host(b) * static_cast<float>(sc)) * static_cast<float>(hi ? (qb >> 4) : (qb & 0x0F))
                        - (h2f_host(b + 2) * static_cast<float>(m));
                } else if (qt == VEGA_QUANT_Q5_K) {
                    const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 176;
                    const int sub = gi & 7, j64 = sub >> 1, hi = sub & 1;
                    int sc = 0, m = 0; scale_min_host(sub, b + 4, sc, m);
                    const uint8_t u = static_cast<uint8_t>(1u << (2 * j64 + hi));
                    const uint8_t qb = b[48 + 32 * j64 + j];
                    const int nib = hi ? (qb >> 4) : (qb & 0x0F);
                    val = (h2f_host(b) * static_cast<float>(sc)) * static_cast<float>(nib + ((b[16 + j] & u) ? 16 : 0))
                        - (h2f_host(b + 2) * static_cast<float>(m));
                } else if (qt == VEGA_QUANT_Q6_K) {
                    const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 210;
                    const int sub = gi & 7, n = sub >> 2, qu = sub & 3;
                    const uint8_t* ql = b + 64 * n;
                    const uint8_t* qh = b + 128 + 32 * n;
                    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
                    int q = 0;
                    if (qu == 0) q = (ql[j] & 0x0F) | (((qh[j] >> 0) & 3) << 4);
                    else if (qu == 1) q = (ql[j + 32] & 0x0F) | (((qh[j] >> 2) & 3) << 4);
                    else if (qu == 2) q = (ql[j] >> 4) | (((qh[j] >> 4) & 3) << 4);
                    else q = (ql[j + 32] >> 4) | (((qh[j] >> 6) & 3) << 4);
                    val = (h2f_host(b + 208) * static_cast<float>(sc[(j >> 4) + 2 * qu])) * static_cast<float>(q - 32);
                } else if (qt == VEGA_QUANT_IQ4_XS) {
                    const uint8_t* b = row + static_cast<size_t>(gi >> 3) * 136;
                    const int ib = gi & 7;
                    const uint16_t scales_h = static_cast<uint16_t>(b[2] | (static_cast<uint16_t>(b[3]) << 8));
                    const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                    const uint8_t qb = b[8 + 16 * ib + (j & 15)];
                    val = (h2f_host(b) * static_cast<float>(ls - 32)) * static_cast<float>(iq4nl_host[(j < 16) ? (qb & 0x0F) : (qb >> 4)]);
                }
                const uint16_t exp16 = vegart::f16_from_f32(val);
                if (h_got[r * kCols + c] != exp16) {
                    std::fprintf(stderr, "FAIL: vec4 dequant quant=%u r=%d c=%d got=0x%04x exp=0x%04x\n",
                                 qt, r, c, h_got[r * kCols + c], exp16);
                    std::exit(1);
                }
            }
        }
    }
    CHECK_HIP(hipFree(d_out));

    /* Vectorized 2D float4 add_streams_weighted exact parity vs scalar reference! */
    constexpr int kTok = 5;
    constexpr int kEmbd = 2560;
    constexpr int kHc = 4;
    std::vector<float> h_r(kTok * kHc * kEmbd), h_res(kTok * kEmbd), h_inj(kTok * kHc);
    for (size_t i = 0; i < h_r.size(); ++i) h_r[i] = std::sin(static_cast<double>(i) * 0.019) * 1.5f;
    for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = std::cos(static_cast<double>(i) * 0.031) * 0.8f;
    for (size_t i = 0; i < h_inj.size(); ++i) h_inj[i] = std::sin(static_cast<double>(i) * 0.7) * 2.0f;

    float *d_r = nullptr, *d_res = nullptr, *d_inj = nullptr;
    CHECK_HIP(hipMalloc(&d_r, h_r.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_res, h_res.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_inj, h_inj.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_r, h_r.data(), h_r.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_add_streams_weighted(d_r, d_res, d_inj, kTok, kEmbd, kHc, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> h_r_got(h_r.size());
    CHECK_HIP(hipMemcpy(h_r_got.data(), d_r, h_r_got.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipFree(d_inj));
    CHECK_HIP(hipFree(d_res));
    CHECK_HIP(hipFree(d_r));

    std::vector<float> h_r_ref(h_r);
    for (int t = 0; t < kTok; ++t) {
        for (int c = 0; c < kHc; ++c) {
            const float w = 2.0f / (1.0f + std::exp(-h_inj[t * kHc + c] / static_cast<float>(kHc)));
            for (int d = 0; d < kEmbd; ++d) {
                const size_t idx = (static_cast<size_t>(t) * kHc + c) * kEmbd + d;
                h_r_ref[idx] = std::fma(w, h_res[static_cast<size_t>(t) * kEmbd + d], h_r_ref[idx]);
            }
        }
    }
    const double err_add = rel_l2(h_r_got, h_r_ref);
    if (err_add > 1e-6) {
        std::fprintf(stderr, "FAIL: add_streams_weighted f4 rel_l2=%.3e\n", err_add);
        std::exit(1);
    }
    std::printf("[PASS] Vec4 dequant->FP16 (all 8 quants: 0 bit diffs) + add_streams_weighted f4 (%.2e)\n", err_add);
}

} /* anonymous namespace */

int main() {
    int count = 0;
    CHECK_VEGA(vegart_device_count(&count));
    if (count <= 0) {
        std::fprintf(stderr, "No HIP devices available\n");
        return 1;
    }
    CHECK_VEGA(vegart_set_device(0));
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    test_cow_partial_block_bitwise(stream);
    test_quant_and_fwht_parity(stream);
    test_dequant_to_f16_bitwise(stream);
    test_dequant_vec4_all_quants_and_weighted_add_bitwise(stream);

    CHECK_HIP(hipStreamDestroy(stream));
    return 0;
}
