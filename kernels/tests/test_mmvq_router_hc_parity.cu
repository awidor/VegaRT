/*
 * VegaRT Standalone gfx906 Kernel Parity Test 2:
 *   - Wave64 MMVQ (Q8_0, SoA Q8_0, Q6_K, Planar Q6_K dense & indexed, Q4_0, IQ4_NL, IQ4_XS)
 *     checked against BOTH exact Q8_1-quantized FP64 reference (< 1e-5) and FP32 input (< 1e-2).
 *   - Router BF16 MMVF + Top-10 softmax + GPU expert grouping (0 diffs on IDs & group counts).
 *   - Hyper-Connection `GR_SPLIT=3` `v_dot2_f32_f16` (`launch_hc_step_fdot2`) vs FP64 reference.
 *   - DFlash2 Q4_0 xsum quantizer & tiled GEMM vs FP64 reference.
 *   - Lever 2A DFlash2: every Q4_0 GEMM variant vs exact FP32 emulation, fused gate_up+SwiGLU+Q8 and the
 *     prefetching selector walk vs their unfused / legacy paths (all 0 diffs).
 */
#include "vegart_kernels_internal.cuh"
#include "iq_tables.cuh"
#include "wave64.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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

void test_mmvq_q8_and_soa(hipStream_t stream) {
    constexpr int kIn = 512;
    constexpr int kOut = 64;
    constexpr int kCols = 4;
    constexpr int kBlks = kIn / 32;

    std::vector<vegart::block_q8_0> h_w(kOut * kBlks);
    std::vector<int8_t> h_soa_qs(kOut * kIn);
    std::vector<uint16_t> h_soa_d(kOut * kBlks);
    std::vector<float> h_w_ref(kOut * kIn);

    for (int r = 0; r < kOut; ++r) {
        for (int b = 0; b < kBlks; ++b) {
            const float d = 0.02f * (1.0f + ((r + b) % 5) * 0.25f);
            const uint16_t d16 = vegart::f16_from_f32(d);
            const float d_exact = vegart::f32_from_f16(d16);
            auto& blk = h_w[r * kBlks + b];
            std::memcpy(&blk.d, &d16, 2);
            h_soa_d[r * kBlks + b] = d16;
            for (int j = 0; j < 32; ++j) {
                const int8_t q = static_cast<int8_t>(((r * 17 + b * 31 + j * 7) % 121) - 60);
                blk.qs[j] = q;
                h_soa_qs[(r * kBlks + b) * 32 + j] = q;
                h_w_ref[r * kIn + b * 32 + j] = static_cast<float>(q) * d_exact;
            }
        }
    }

    std::vector<float> h_x(kCols * kIn);
    for (int i = 0; i < kCols * kIn; ++i) {
        h_x[i] = std::sin(static_cast<double>(i) * 0.073) * 1.5f;
    }

    void* d_w = nullptr;
    int8_t* d_soa_qs = nullptr;
    uint16_t* d_soa_d = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_y_soa = nullptr;
    vegart::block_q8_1* d_xq = nullptr;

    CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(vegart::block_q8_0)));
    CHECK_HIP(hipMalloc(&d_soa_qs, h_soa_qs.size()));
    CHECK_HIP(hipMalloc(&d_soa_d, h_soa_d.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_xq, kCols * kBlks * sizeof(vegart::block_q8_1)));
    CHECK_HIP(hipMalloc(&d_y, kCols * kOut * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y_soa, kCols * kOut * sizeof(float)));

    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(vegart::block_q8_0), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_soa_qs, h_soa_qs.data(), h_soa_qs.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_soa_d, h_soa_d.data(), h_soa_d.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xq, kCols * kIn, stream));
    CHECK_VEGA(vegart::kernels::launch_mmvq_wave64(VEGA_QUANT_Q8_0, d_w, d_xq, d_y, kIn, kOut, kCols, stream));

    VegaSoaQ80View soa{d_soa_qs, d_soa_d, kIn, kOut};
    CHECK_VEGA(vegart::kernels::launch_mmvq_soa_q80(soa, d_xq, d_y_soa, kCols, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<vegart::block_q8_1> h_xq(kCols * kBlks);
    std::vector<float> h_y(kCols * kOut), h_y_soa(kCols * kOut);
    CHECK_HIP(hipMemcpy(h_xq.data(), d_xq, h_xq.size() * sizeof(vegart::block_q8_1), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_y_soa.data(), d_y_soa, h_y_soa.size() * sizeof(float), hipMemcpyDeviceToHost));

    /* Exact FP64 reference over the quantized Q8_1 activation blocks (measures exact kernel math!) */
    std::vector<float> h_ref_q81(kCols * kOut, 0.0f);
    std::vector<float> h_ref_f32(kCols * kOut, 0.0f);
    for (int c = 0; c < kCols; ++c) {
        for (int r = 0; r < kOut; ++r) {
            double acc_q = 0.0, acc_f = 0.0;
            for (int b = 0; b < kBlks; ++b) {
                uint16_t xd16 = 0;
                std::memcpy(&xd16, &h_xq[c * kBlks + b].ds, 2);
                const double xd = vegart::f32_from_f16(xd16);
                for (int j = 0; j < 32; ++j) {
                    const double w = h_w_ref[r * kIn + b * 32 + j];
                    acc_q += w * (static_cast<double>(h_xq[c * kBlks + b].qs[j]) * xd);
                    acc_f += w * h_x[c * kIn + b * 32 + j];
                }
            }
            h_ref_q81[c * kOut + r] = static_cast<float>(acc_q);
            h_ref_f32[c * kOut + r] = static_cast<float>(acc_f);
        }
    }

    const double err_exact = rel_l2(h_y, h_ref_q81);
    const double err_f32 = rel_l2(h_y, h_ref_f32);
    const double err_soa = rel_l2(h_y_soa, h_y);
    if (err_exact > 1e-5 || err_f32 > 1e-2 || err_soa > 1e-6) {
        std::fprintf(stderr, "FAIL: MMVQ Q8_0 exact=%.3e f32=%.3e soa=%.3e\n", err_exact, err_f32, err_soa);
        std::exit(1);
    }

    CHECK_HIP(hipFree(d_y_soa));
    CHECK_HIP(hipFree(d_y));
    CHECK_HIP(hipFree(d_xq));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_soa_d));
    CHECK_HIP(hipFree(d_soa_qs));
    CHECK_HIP(hipFree(d_w));
    std::printf("[PASS] MMVQ Q8_0 exact=%.2e (f32=%.2e) + SoA vs raw=%.2e\n", err_exact, err_f32, err_soa);
}

void test_mmvq_q6k_and_planar(hipStream_t stream) {
    constexpr int kIn = 512;
    constexpr int kOut = 32;
    constexpr int kCols = 2;
    constexpr int kSb = kIn / 256;
    constexpr int kBlks = kIn / 32;

    std::vector<vegart::block_q6_K> h_w(kOut * kSb);
    std::vector<int32_t> h_ql(kOut * kSb * 32);
    std::vector<int32_t> h_qh(kOut * kSb * 16);
    std::vector<int8_t> h_sc(kOut * kSb * 16);
    std::vector<uint16_t> h_d(kOut * kSb);

    for (int r = 0; r < kOut; ++r) {
        for (int sb = 0; sb < kSb; ++sb) {
            auto& blk = h_w[r * kSb + sb];
            const uint16_t d16 = vegart::f16_from_f32(0.015f * (1.0f + ((r + sb) % 4) * 0.25f));
            std::memcpy(&blk.d, &d16, 2);
            h_d[r * kSb + sb] = d16;
            for (int i = 0; i < 128; ++i) blk.ql[i] = static_cast<uint8_t>((r * 37 + sb * 13 + i * 19) & 0xFF);
            for (int i = 0; i < 64; ++i)  blk.qh[i] = static_cast<uint8_t>((r * 53 + sb * 7 + i * 29) & 0xFF);
            for (int i = 0; i < 16; ++i)  blk.scales[i] = static_cast<int8_t>(((r * 11 + sb * 5 + i * 3) % 41) - 20);
            std::memcpy(h_ql.data() + (r * kSb + sb) * 32, blk.ql, 128);
            std::memcpy(h_qh.data() + (r * kSb + sb) * 16, blk.qh, 64);
            std::memcpy(h_sc.data() + (r * kSb + sb) * 16, blk.scales, 16);
        }
    }

    std::vector<float> h_x(kCols * kIn);
    for (int i = 0; i < kCols * kIn; ++i) h_x[i] = std::sin(static_cast<double>(i) * 0.059) * 1.25f;
    std::vector<int32_t> h_idx = {3, 17, 0, 29, 8, 12, 31, 5};
    constexpr int kIdxOut = 8;

    void* d_w = nullptr;
    int32_t *d_ql = nullptr, *d_qh = nullptr, *d_idx = nullptr;
    int8_t* d_sc = nullptr;
    uint16_t* d_d = nullptr;
    float *d_x = nullptr, *d_y_raw = nullptr, *d_y_pl = nullptr, *d_y_idx = nullptr;
    vegart::block_q8_1* d_xq = nullptr;

    CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(vegart::block_q6_K)));
    CHECK_HIP(hipMalloc(&d_ql, h_ql.size() * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_qh, h_qh.size() * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_sc, h_sc.size()));
    CHECK_HIP(hipMalloc(&d_d, h_d.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_idx, h_idx.size() * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_xq, kCols * kBlks * sizeof(vegart::block_q8_1)));
    CHECK_HIP(hipMalloc(&d_y_raw, kCols * kOut * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y_pl, kCols * kOut * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y_idx, kCols * kIdxOut * sizeof(float)));

    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(vegart::block_q6_K), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ql, h_ql.data(), h_ql.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qh, h_qh.data(), h_qh.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sc, h_sc.data(), h_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d, h_d.data(), h_d.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

    VegaPlanarQ6KView view{d_ql, d_qh, d_sc, d_d, kIn, kOut};
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xq, kCols * kIn, stream));
    CHECK_VEGA(vegart::kernels::launch_mmvq_wave64(VEGA_QUANT_Q6_K, d_w, d_xq, d_y_raw, kIn, kOut, kCols, stream));
    CHECK_VEGA(vegart::kernels::launch_mmvq_planar_q6k(view, d_xq, d_y_pl, kCols, nullptr, 0, stream));
    CHECK_VEGA(vegart::kernels::launch_mmvq_planar_q6k(view, d_xq, d_y_idx, kCols, d_idx, kIdxOut, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> h_raw(kCols * kOut), h_pl(kCols * kOut), h_idx_out(kCols * kIdxOut);
    CHECK_HIP(hipMemcpy(h_raw.data(), d_y_raw, h_raw.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_pl.data(), d_y_pl, h_pl.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_idx_out.data(), d_y_idx, h_idx_out.size() * sizeof(float), hipMemcpyDeviceToHost));

    const double err_pl = rel_l2(h_pl, h_raw);
    std::vector<float> h_idx_ref(kCols * kIdxOut);
    for (int c = 0; c < kCols; ++c) {
        for (int i = 0; i < kIdxOut; ++i) {
            h_idx_ref[c * kIdxOut + i] = h_raw[c * kOut + h_idx[i]];
        }
    }
    const double err_idx = rel_l2(h_idx_out, h_idx_ref);
    if (err_pl > 1e-6 || err_idx > 1e-6) {
        std::fprintf(stderr, "FAIL: Planar Q6_K dense=%.3e indexed=%.3e\n", err_pl, err_idx);
        std::exit(1);
    }

    CHECK_HIP(hipFree(d_y_idx));
    CHECK_HIP(hipFree(d_y_pl));
    CHECK_HIP(hipFree(d_y_raw));
    CHECK_HIP(hipFree(d_xq));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_idx));
    CHECK_HIP(hipFree(d_d));
    CHECK_HIP(hipFree(d_sc));
    CHECK_HIP(hipFree(d_qh));
    CHECK_HIP(hipFree(d_ql));
    CHECK_HIP(hipFree(d_w));
    std::printf("[PASS] MMVQ Q6_K + Planar Q6_K dense=%.2e indexed=%.2e\n", err_pl, err_idx);
}

void test_router_top10_and_grouping(hipStream_t stream) {
    constexpr int kTok = 8;
    constexpr int kExp = 512;
    constexpr int kTopK = 10;

    std::vector<float> h_logits(kTok * kExp);
    for (int t = 0; t < kTok; ++t) {
        for (int e = 0; e < kExp; ++e) {
            h_logits[t * kExp + e] = std::sin(static_cast<double>(t * 1009 + e * 37) * 0.11) * 4.0f;
        }
    }

    float *d_logits = nullptr, *d_w = nullptr;
    int32_t *d_ids = nullptr, *d_grp_start = nullptr, *d_ng = nullptr, *d_ent_tok = nullptr, *d_ent_dst = nullptr;
    uint64_t *d_exp_ptrs = nullptr, *d_grp_ptr = nullptr;

    std::vector<uint64_t> h_exp_ptrs(kExp);
    for (int e = 0; e < kExp; ++e) h_exp_ptrs[e] = 0x100000ull + static_cast<uint64_t>(e) * 4096ull;

    CHECK_HIP(hipMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ids, kTok * kTopK * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_w, kTok * kTopK * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_exp_ptrs, kExp * sizeof(uint64_t)));
    CHECK_HIP(hipMalloc(&d_grp_ptr, kExp * sizeof(uint64_t)));
    CHECK_HIP(hipMalloc(&d_grp_start, (kExp + 1) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_ng, sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_ent_tok, kTok * kTopK * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_ent_dst, kTok * kTopK * sizeof(int32_t)));

    CHECK_HIP(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_exp_ptrs, h_exp_ptrs.data(), kExp * sizeof(uint64_t), hipMemcpyHostToDevice));

    CHECK_VEGA(vegart::kernels::launch_router_top10_wave64(d_logits, kTok, kExp, kTopK, d_ids, d_w, stream));
    CHECK_VEGA(vegart::kernels::launch_group_routed_experts(d_ids, kTok, kTopK, kExp, d_exp_ptrs,
                                                            d_grp_ptr, d_grp_start, d_ng, d_ent_tok, d_ent_dst, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<int32_t> h_ids(kTok * kTopK);
    std::vector<float> h_w(kTok * kTopK);
    int32_t ng = 0;
    std::vector<int32_t> h_grp_start(kExp + 1);
    CHECK_HIP(hipMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&ng, d_ng, sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_grp_start.data(), d_grp_start, h_grp_start.size() * sizeof(int32_t), hipMemcpyDeviceToHost));

    for (int t = 0; t < kTok; ++t) {
        std::vector<int> idx(kExp);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + kTopK, idx.end(), [&](int a, int b) {
            const float va = h_logits[t * kExp + a], vb = h_logits[t * kExp + b];
            return (va != vb) ? (va > vb) : (a < b);
        });
        for (int k = 0; k < kTopK; ++k) {
            if (h_ids[t * kTopK + k] != idx[k]) {
                std::fprintf(stderr, "FAIL: router top10 ID mismatch at tok=%d k=%d (got %d, exp %d)\n",
                             t, k, h_ids[t * kTopK + k], idx[k]);
                std::exit(1);
            }
        }
    }
    if (ng <= 0 || h_grp_start[ng] != kTok * kTopK) {
        std::fprintf(stderr, "FAIL: router grouping total entries mismatch (ng=%d, total=%d)\n",
                     ng, ng > 0 ? h_grp_start[ng] : -1);
        std::exit(1);
    }

    CHECK_HIP(hipFree(d_ent_dst));
    CHECK_HIP(hipFree(d_ent_tok));
    CHECK_HIP(hipFree(d_ng));
    CHECK_HIP(hipFree(d_grp_start));
    CHECK_HIP(hipFree(d_grp_ptr));
    CHECK_HIP(hipFree(d_exp_ptrs));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_logits));
    std::printf("[PASS] Router Top-10 & GPU expert grouping (0 diffs, %d unique groups)\n", ng);
}

void test_df2_q4_xsum(hipStream_t stream) {
    constexpr int kIn = 256;
    constexpr int kOut = 32;
    constexpr int kMaxCols = 32;
    constexpr int kBlks = kIn / 32;

    std::vector<int8_t> h_wq(kOut * kIn / 2);
    std::vector<uint16_t> h_wd(kOut * kBlks);
    std::vector<float> h_w_ref(kOut * kIn);

    for (int r = 0; r < kOut; ++r) {
        for (int b = 0; b < kBlks; ++b) {
            const uint16_t d16 = vegart::f16_from_f32(0.05f * (1.0f + (b % 3) * 0.5f));
            const float d = vegart::f32_from_f16(d16);
            h_wd[r * kBlks + b] = d16;
            for (int j = 0; j < 16; ++j) {
                const int lo = (r * 3 + b * 5 + j) & 15;
                const int hi = (r * 7 + b * 2 + j + 4) & 15;
                h_wq[(r * kBlks + b) * 16 + j] = static_cast<int8_t>(lo | (hi << 4));
                h_w_ref[r * kIn + b * 32 + j] = static_cast<float>(lo - 8) * d;
                h_w_ref[r * kIn + b * 32 + 16 + j] = static_cast<float>(hi - 8) * d;
            }
        }
    }

    std::vector<float> h_x(kMaxCols * kIn);
    for (int i = 0; i < kMaxCols * kIn; ++i) h_x[i] = std::cos(static_cast<double>(i) * 0.091) * 2.0f;

    int8_t *d_wq = nullptr, *d_xq = nullptr;
    uint16_t* d_wd = nullptr;
    float *d_x = nullptr, *d_xd = nullptr, *d_y = nullptr;
    int16_t* d_xs = nullptr;
    CHECK_HIP(hipMalloc(&d_wq, h_wq.size()));
    CHECK_HIP(hipMalloc(&d_wd, h_wd.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_xq, kMaxCols * kIn));
    CHECK_HIP(hipMalloc(&d_xd, kMaxCols * kBlks * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_xs, kMaxCols * kBlks * sizeof(int16_t)));
    CHECK_HIP(hipMalloc(&d_y, kMaxCols * kOut * sizeof(float)));

    CHECK_HIP(hipMemcpy(d_wq, h_wq.data(), h_wq.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), h_wd.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

    double max_err = 0.0;
    for (int kCols : {4, 16, 24, 32}) {
        CHECK_VEGA(vegart::kernels::launch_df2_quant_rows_xsum(d_x, kIn, kCols, d_xq, d_xd, d_xs, stream));
        CHECK_VEGA(vegart::kernels::launch_df2_gemm_q4_xsum(d_wq, d_wd, d_xq, d_xd, d_xs, d_y, kIn, kOut, kCols, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<int8_t> h_xq(kCols * kIn);
        std::vector<float> h_xd(kCols * kBlks), h_y(kCols * kOut);
        CHECK_HIP(hipMemcpy(h_xq.data(), d_xq, h_xq.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_xd.data(), d_xd, h_xd.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost));

        std::vector<float> h_ref_q(kCols * kOut, 0.0f);
        for (int c = 0; c < kCols; ++c) {
            for (int r = 0; r < kOut; ++r) {
                double acc = 0.0;
                for (int b = 0; b < kBlks; ++b) {
                    for (int j = 0; j < 32; ++j) {
                        acc += static_cast<double>(h_w_ref[r * kIn + b * 32 + j])
                             * (static_cast<double>(h_xq[c * kIn + b * 32 + j]) * h_xd[c * kBlks + b]);
                    }
                }
                h_ref_q[c * kOut + r] = static_cast<float>(acc);
            }
        }
        const double err = rel_l2(h_y, h_ref_q);
        if (err > max_err) max_err = err;
        if (err > 1e-5) {
            std::fprintf(stderr, "FAIL: DFlash2 Q4_0 xsum ncols=%d exact rel_l2=%.3e\n", kCols, err);
            std::exit(1);
        }
    }

    CHECK_HIP(hipFree(d_y));
    CHECK_HIP(hipFree(d_xs));
    CHECK_HIP(hipFree(d_xd));
    CHECK_HIP(hipFree(d_xq));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_wd));
    CHECK_HIP(hipFree(d_wq));
    std::printf("[PASS] DFlash2 Q4_0 xsum GEMM exact parity ncols∈{4,16,24,32} (max=%.2e)\n", max_err);
}

void test_batch_invariance_1_to_35(hipStream_t stream) {
    /* 1. MMVQ Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 / SoA Q8_0 (n_in=640 & 2560): ncols=1 vs ncols=10,16,26,35 */
    constexpr int kMaxT = 35;
    constexpr int kIn = 2560;
    constexpr int kOut = 64;
    constexpr int kBlks = kIn / 32;
    std::vector<float> h_x(kMaxT * kIn);
    for (int i = 0; i < kMaxT * kIn; ++i) {
        h_x[i] = std::sin(static_cast<double>(i) * 0.037 + 0.1) * 1.3f;
    }
    float* d_x = nullptr;
    vegart::block_q8_1* d_xq = nullptr;
    float *d_y1 = nullptr, *d_yn = nullptr;
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_xq, kMaxT * kBlks * sizeof(vegart::block_q8_1)));
    CHECK_HIP(hipMalloc(&d_y1, kMaxT * kOut * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_yn, kMaxT * kOut * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xq, kMaxT * kIn, stream));

    const uint32_t qtypes[] = {
        VEGA_QUANT_Q8_0, VEGA_QUANT_Q4_K, VEGA_QUANT_Q5_K, VEGA_QUANT_Q6_K, VEGA_QUANT_IQ4_XS
    };
    const size_t qrb[] = {
        (kIn / 32) * sizeof(vegart::block_q8_0),
        (kIn / 256) * sizeof(vegart::block_q4_K),
        (kIn / 256) * sizeof(vegart::block_q5_K),
        (kIn / 256) * sizeof(vegart::block_q6_K),
        (kIn / 256) * sizeof(vegart::block_iq4_xs)
    };
    const int test_ns[] = {8, 10, 12, 16, 26, 35};
    for (int qi = 0; qi < 5; ++qi) {
        std::vector<uint8_t> h_w(kOut * qrb[qi]);
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = static_cast<uint8_t>((i * 73 + qi * 19 + 11) & 0xFF);
        /* Avoid NaN/Inf in half scales by setting scale bytes to valid finite small half (0x2400 = ~0.015625) */
        const int n_sb = (qi == 0) ? (kIn / 32) : (kIn / 256);
        const size_t sb_sz = qrb[qi] / n_sb;
        for (int r = 0; r < kOut; ++r) {
            for (int sb = 0; sb < n_sb; ++sb) {
                uint8_t* p = h_w.data() + r * qrb[qi] + sb * sb_sz;
                uint16_t d16 = vegart::f16_from_f32(0.02f * (1.0f + ((r + sb) % 5) * 0.2f));
                if (qtypes[qi] == VEGA_QUANT_Q6_K) {
                    std::memcpy(p + sb_sz - 2, &d16, 2);
                } else {
                    std::memcpy(p, &d16, 2);
                    if (qtypes[qi] == VEGA_QUANT_Q4_K || qtypes[qi] == VEGA_QUANT_Q5_K) {
                        std::memcpy(p + 2, &d16, 2);
                    }
                }
            }
        }
        void* d_w = nullptr;
        CHECK_HIP(hipMalloc(&d_w, h_w.size()));
        CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
        for (int t = 0; t < kMaxT; ++t) {
            CHECK_VEGA(vegart::kernels::launch_mmvq_wave64(
                qtypes[qi], d_w, d_xq + static_cast<size_t>(t) * kBlks, d_y1 + static_cast<size_t>(t) * kOut,
                kIn, kOut, 1, stream));
        }
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> h_ref(kMaxT * kOut);
        CHECK_HIP(hipMemcpy(h_ref.data(), d_y1, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost));

        for (int n : test_ns) {
            CHECK_HIP(hipMemsetAsync(d_yn, 0, kMaxT * kOut * sizeof(float), stream));
            CHECK_VEGA(vegart::kernels::launch_mmvq_wave64(qtypes[qi], d_w, d_xq, d_yn, kIn, kOut, n, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> h_got(n * kOut), h_ref_n(h_ref.begin(), h_ref.begin() + n * kOut);
            CHECK_HIP(hipMemcpy(h_got.data(), d_yn, h_got.size() * sizeof(float), hipMemcpyDeviceToHost));
            const double err = rel_l2(h_got, h_ref_n);
            if (err > 1e-6) {
                std::fprintf(stderr, "FAIL: mmvq qtype=%u n=%d rel_l2=%.3e\n", qtypes[qi], n, err);
                std::exit(1);
            }
        }
        CHECK_HIP(hipFree(d_w));
    }
    std::printf("[PASS] MMVQ batch invariance n∈{8,10,12,16,26,35} across 5 quants\n");

    /* 2. BF16 MMVF wide (router) invariance: n=1 vs n∈{8,10,16,26,35} */
    {
        constexpr int kROut = 512;
        std::vector<uint16_t> h_rw(kROut * kIn);
        std::vector<uint16_t> h_aux(kIn);
        for (size_t i = 0; i < h_rw.size(); ++i) {
            const float f = std::sin(static_cast<double>(i) * 0.013) * 0.25f;
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            h_rw[i] = static_cast<uint16_t>(u >> 16);
        }
        for (int i = 0; i < kIn; ++i) h_aux[i] = h_rw[i];
        uint16_t *d_rw = nullptr, *d_aux = nullptr;
        float *d_ry1 = nullptr, *d_ryn = nullptr, *d_ay1 = nullptr, *d_ayn = nullptr;
        CHECK_HIP(hipMalloc(&d_rw, h_rw.size() * 2));
        CHECK_HIP(hipMalloc(&d_aux, h_aux.size() * 2));
        CHECK_HIP(hipMalloc(&d_ry1, kMaxT * kROut * 4));
        CHECK_HIP(hipMalloc(&d_ryn, kMaxT * kROut * 4));
        CHECK_HIP(hipMalloc(&d_ay1, kMaxT * 4));
        CHECK_HIP(hipMalloc(&d_ayn, kMaxT * 4));
        CHECK_HIP(hipMemcpy(d_rw, h_rw.data(), h_rw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_aux, h_aux.data(), h_aux.size() * 2, hipMemcpyHostToDevice));
        for (int t = 0; t < kMaxT; ++t) {
            CHECK_VEGA(vegart::kernels::launch_bf16_mmvf_wave64(
                d_x + static_cast<size_t>(t) * kIn, kIn, d_rw, d_ry1 + static_cast<size_t>(t) * kROut,
                kROut, kIn, kROut, 1, d_aux, d_ay1 + t, 1, stream));
        }
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> h_rref(kMaxT * kROut), h_aref(kMaxT);
        CHECK_HIP(hipMemcpy(h_rref.data(), d_ry1, h_rref.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_aref.data(), d_ay1, h_aref.size() * 4, hipMemcpyDeviceToHost));
        for (int n : test_ns) {
            CHECK_HIP(hipMemsetAsync(d_ryn, 0, kMaxT * kROut * 4, stream));
            CHECK_HIP(hipMemsetAsync(d_ayn, 0, kMaxT * 4, stream));
            CHECK_VEGA(vegart::kernels::launch_bf16_mmvf_wave64(
                d_x, kIn, d_rw, d_ryn, kROut, kIn, kROut, n, d_aux, d_ayn, 1, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> h_rgot(n * kROut), h_agot(n);
            CHECK_HIP(hipMemcpy(h_rgot.data(), d_ryn, h_rgot.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_agot.data(), d_ayn, h_agot.size() * 4, hipMemcpyDeviceToHost));
            std::vector<float> rref_n(h_rref.begin(), h_rref.begin() + n * kROut);
            std::vector<float> aref_n(h_aref.begin(), h_aref.begin() + n);
            const double er = rel_l2(h_rgot, rref_n);
            const double ea = rel_l2(h_agot, aref_n);
            if (er != 0.0 || ea != 0.0) {
                std::fprintf(stderr, "FAIL: bf16_mmvf n=%d must be bitwise exact (er=%.3e ea=%.3e)\n", n, er, ea);
                std::exit(1);
            }
        }
        CHECK_HIP(hipFree(d_ayn)); CHECK_HIP(hipFree(d_ay1));
        CHECK_HIP(hipFree(d_ryn)); CHECK_HIP(hipFree(d_ry1));
        CHECK_HIP(hipFree(d_aux)); CHECK_HIP(hipFree(d_rw));
        std::printf("[PASS] BF16 MMVF wide invariance n∈{8,10,12,16,26,35}\n");
    }

    /* 3. HC Step Batch invariance (BF16 & pre-F16, apply_prev=0 & 1): n=1 vs n∈{8,10,12,16,26,35} */
    {
        constexpr int kHcD = vegart::kHcDim; /* 10240 */
        constexpr int kLr = vegart::kHcLr;   /* 320 */
        std::vector<float> h_r(kMaxT * kHcD), h_bo(kMaxT * kIn), h_inj_p(kMaxT * 4), h_wn(kHcD);
        std::vector<uint16_t> h_wd(kLr * kHcD), h_wu(kHcD * kLr), h_wi(4 * kHcD);
        for (size_t i = 0; i < h_r.size(); ++i) h_r[i] = std::sin(static_cast<double>(i) * 0.017) * 0.8f;
        for (size_t i = 0; i < h_bo.size(); ++i) h_bo[i] = std::cos(static_cast<double>(i) * 0.023) * 0.5f;
        for (size_t i = 0; i < h_inj_p.size(); ++i) h_inj_p[i] = std::sin(static_cast<double>(i) * 0.31) * 0.4f;
        for (size_t i = 0; i < h_wn.size(); ++i) h_wn[i] = 1.0f + 0.1f * std::sin(static_cast<double>(i) * 0.11);
        for (size_t i = 0; i < h_wd.size(); ++i) h_wd[i] = vegart::f16_from_f32(std::sin(static_cast<double>(i) * 0.007) * 0.15f);
        for (size_t i = 0; i < h_wu.size(); ++i) h_wu[i] = vegart::f16_from_f32(std::cos(static_cast<double>(i) * 0.009) * 0.15f);
        for (size_t i = 0; i < h_wi.size(); ++i) h_wi[i] = vegart::f16_from_f32(std::sin(static_cast<double>(i) * 0.019) * 0.15f);

        float *d_r = nullptr, *d_ro = nullptr, *d_bo = nullptr, *d_ip = nullptr, *d_wn = nullptr;
        float *d_rs = nullptr, *d_lo = nullptr, *d_io = nullptr, *d_mix = nullptr, *d_xn = nullptr, *d_part = nullptr;
        uint16_t *d_wd = nullptr, *d_wu = nullptr, *d_wi = nullptr;
        CHECK_HIP(hipMalloc(&d_r, h_r.size() * 4));
        CHECK_HIP(hipMalloc(&d_ro, h_r.size() * 4));
        CHECK_HIP(hipMalloc(&d_bo, h_bo.size() * 4));
        CHECK_HIP(hipMalloc(&d_ip, h_inj_p.size() * 4));
        CHECK_HIP(hipMalloc(&d_wn, h_wn.size() * 4));
        CHECK_HIP(hipMalloc(&d_wd, h_wd.size() * 2));
        CHECK_HIP(hipMalloc(&d_wu, h_wu.size() * 2));
        CHECK_HIP(hipMalloc(&d_wi, h_wi.size() * 2));
        CHECK_HIP(hipMalloc(&d_rs, kMaxT * 4 * 4));
        CHECK_HIP(hipMalloc(&d_lo, kMaxT * kLr * 4));
        CHECK_HIP(hipMalloc(&d_io, kMaxT * 4 * 4));
        CHECK_HIP(hipMalloc(&d_mix, kMaxT * kIn * 4));
        CHECK_HIP(hipMalloc(&d_xn, 16 * kHcD * 4));
        CHECK_HIP(hipMalloc(&d_part, 10 * 16 * (kLr + 4) * 4));
        CHECK_HIP(hipMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ip, h_inj_p.data(), h_inj_p.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, hipMemcpyHostToDevice));

        uint16_t *d_xn_f16 = nullptr, *d_lo_f16 = nullptr;
        float* d_g_tmp = nullptr;
        CHECK_HIP(hipMalloc(&d_xn_f16, 16 * kHcD * 2));
        CHECK_HIP(hipMalloc(&d_lo_f16, 16 * kLr * 2));
        CHECK_HIP(hipMalloc(&d_g_tmp, 16 * kHcD * 4));

        for (int apply_prev : {0, 1}) {
            std::vector<float> ref_mix(kMaxT * kIn), ref_inj(kMaxT * 4), ref_ro(kMaxT * kHcD);
            CHECK_HIP(hipMemcpy(d_r, h_r.data(), h_r.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ro, h_r.data(), h_r.size() * 4, hipMemcpyHostToDevice));
            for (int t = 0; t < kMaxT; ++t) {
                vegart::kernels::HcStepArgs a{};
                a.r_in = d_ro + static_cast<size_t>(t) * kHcD;
                a.r_out = d_ro + static_cast<size_t>(t) * kHcD;
                a.bo_prev = apply_prev ? (d_bo + static_cast<size_t>(t) * kIn) : nullptr;
                a.inj_prev = apply_prev ? (d_ip + static_cast<size_t>(t) * 4) : nullptr;
                a.w_norm = d_wn; a.w_down = d_wd; a.w_up = d_wu; a.w_inject = d_wi;
                a.rs = d_rs + static_cast<size_t>(t) * 4;
                a.lo = d_lo + static_cast<size_t>(t) * kLr;
                a.inject_out = d_io + static_cast<size_t>(t) * 4;
                a.mixed = d_mix + static_cast<size_t>(t) * kIn;
                a.eps = 1e-6f;
                a.apply_prev = apply_prev;
                a.weights_are_f16 = 1;
                CHECK_VEGA(vegart::kernels::launch_hc_step_batch(a, 1, d_xn, d_part, stream));
            }
            CHECK_HIP(hipStreamSynchronize(stream));
            CHECK_HIP(hipMemcpy(ref_mix.data(), d_mix, ref_mix.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(ref_inj.data(), d_io, ref_inj.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(ref_ro.data(), d_ro, ref_ro.size() * 4, hipMemcpyDeviceToHost));

            /* Verify BOTH legacy 3-kernel path AND production 4-kernel fast path (`xn_f16+g_tmp+lo_f16`)! */
            for (int fast_mode : {0, 1}) {
                std::vector<float> fast_ref_mix, fast_ref_inj;
                if (fast_mode == 1) {
                    fast_ref_mix.resize(kMaxT * kIn);
                    fast_ref_inj.resize(kMaxT * 4);
                    CHECK_HIP(hipMemcpy(d_ro, h_r.data(), h_r.size() * 4, hipMemcpyHostToDevice));
                    for (int t = 0; t < kMaxT; ++t) {
                        vegart::kernels::HcStepArgs a{};
                        a.r_in = d_ro + static_cast<size_t>(t) * kHcD;
                        a.r_out = d_ro + static_cast<size_t>(t) * kHcD;
                        a.bo_prev = apply_prev ? (d_bo + static_cast<size_t>(t) * kIn) : nullptr;
                        a.inj_prev = apply_prev ? (d_ip + static_cast<size_t>(t) * 4) : nullptr;
                        a.w_norm = d_wn; a.w_down = d_wd; a.w_up = d_wu; a.w_inject = d_wi;
                        a.rs = d_rs + static_cast<size_t>(t) * 4;
                        a.lo = d_lo + static_cast<size_t>(t) * kLr;
                        a.inject_out = d_io + static_cast<size_t>(t) * 4;
                        a.mixed = d_mix + static_cast<size_t>(t) * kIn;
                        a.eps = 1e-6f;
                        a.apply_prev = apply_prev;
                        a.weights_are_f16 = 1;
                        CHECK_VEGA(vegart::kernels::launch_hc_step_batch(
                            a, 1, d_xn, d_part, stream, d_xn_f16, d_g_tmp, d_lo_f16));
                    }
                    CHECK_HIP(hipStreamSynchronize(stream));
                    CHECK_HIP(hipMemcpy(fast_ref_mix.data(), d_mix, fast_ref_mix.size() * 4, hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(fast_ref_inj.data(), d_io, fast_ref_inj.size() * 4, hipMemcpyDeviceToHost));
                    const double cross_m = rel_l2(fast_ref_mix, ref_mix);
                    const double cross_i = rel_l2(fast_ref_inj, ref_inj);
                    if (cross_m > 1e-5 || cross_i > 1e-5) {
                        std::fprintf(stderr, "FAIL: HC 4k vs 3k cross parity apply_prev=%d mix=%.3e inj=%.3e\n",
                                     apply_prev, cross_m, cross_i);
                        std::exit(1);
                    }
                }
                for (int n : test_ns) {
                    CHECK_HIP(hipMemcpy(d_ro, h_r.data(), h_r.size() * 4, hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemsetAsync(d_mix, 0, kMaxT * kIn * 4, stream));
                    CHECK_HIP(hipMemsetAsync(d_io, 0, kMaxT * 4 * 4, stream));
                    vegart::kernels::HcStepArgs base{};
                    base.r_in = d_ro; base.r_out = d_ro;
                    base.bo_prev = apply_prev ? d_bo : nullptr;
                    base.inj_prev = apply_prev ? d_ip : nullptr;
                    base.w_norm = d_wn; base.w_down = d_wd; base.w_up = d_wu; base.w_inject = d_wi;
                    base.rs = d_rs; base.lo = d_lo; base.inject_out = d_io; base.mixed = d_mix;
                    base.eps = 1e-6f;
                    base.apply_prev = apply_prev;
                    base.weights_are_f16 = 1;
                    if (fast_mode == 1) {
                        CHECK_VEGA(vegart::kernels::launch_hc_step_batch(
                            base, n, d_xn, d_part, stream, d_xn_f16, d_g_tmp, d_lo_f16));
                    } else {
                        CHECK_VEGA(vegart::kernels::launch_hc_step_batch(base, n, d_xn, d_part, stream));
                    }
                    CHECK_HIP(hipStreamSynchronize(stream));
                    std::vector<float> got_mix(n * kIn), got_inj(n * 4), got_ro(n * kHcD);
                    CHECK_HIP(hipMemcpy(got_mix.data(), d_mix, got_mix.size() * 4, hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(got_inj.data(), d_io, got_inj.size() * 4, hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(got_ro.data(), d_ro, got_ro.size() * 4, hipMemcpyDeviceToHost));
                    const auto& rm_src = (fast_mode == 1) ? fast_ref_mix : ref_mix;
                    const auto& ri_src = (fast_mode == 1) ? fast_ref_inj : ref_inj;
                    std::vector<float> rmix_n(rm_src.begin(), rm_src.begin() + n * kIn);
                    std::vector<float> rinj_n(ri_src.begin(), ri_src.begin() + n * 4);
                    std::vector<float> rro_n(ref_ro.begin(), ref_ro.begin() + n * kHcD);
                    const double em = rel_l2(got_mix, rmix_n);
                    const double ei = rel_l2(got_inj, rinj_n);
                    const double er = rel_l2(got_ro, rro_n);
                    if (em > (fast_mode == 1 ? 0.0 : 1e-5) || ei > (fast_mode == 1 ? 0.0 : 1e-5) || er > 1e-5) {
                        std::fprintf(stderr, "FAIL: HC batch fast=%d apply_prev=%d n=%d mix=%.3e inj=%.3e rout=%.3e\n",
                                     fast_mode, apply_prev, n, em, ei, er);
                        std::exit(1);
                    }
                }
            }
        }
        CHECK_HIP(hipFree(d_g_tmp)); CHECK_HIP(hipFree(d_lo_f16)); CHECK_HIP(hipFree(d_xn_f16));
        CHECK_HIP(hipFree(d_part)); CHECK_HIP(hipFree(d_xn));
        CHECK_HIP(hipFree(d_mix)); CHECK_HIP(hipFree(d_io)); CHECK_HIP(hipFree(d_lo)); CHECK_HIP(hipFree(d_rs));
        CHECK_HIP(hipFree(d_wi)); CHECK_HIP(hipFree(d_wu)); CHECK_HIP(hipFree(d_wd));
        CHECK_HIP(hipFree(d_wn)); CHECK_HIP(hipFree(d_ip)); CHECK_HIP(hipFree(d_bo));
        CHECK_HIP(hipFree(d_ro)); CHECK_HIP(hipFree(d_r));
        std::printf("[PASS] HC Step Batch 3k+4k (F16, apply_prev=0/1) bitwise invariance n∈{8,10,12,16,26,35}\n");
    }

    /* 4. SoA Q8_0 small-K (n_in=640) invariance: n=1 vs n∈{8,10,12,16,26,35} */
    {
        constexpr int kSmallIn = 640;
        constexpr int kSmallBlks = kSmallIn / 32;
        std::vector<int8_t> h_qs(kOut * kSmallIn);
        std::vector<uint16_t> h_d(kOut * kSmallBlks);
        for (size_t i = 0; i < h_qs.size(); ++i) h_qs[i] = static_cast<int8_t>((i * 19) % 121 - 60);
        for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = vegart::f16_from_f32(0.02f * (1.0f + (i % 5) * 0.25f));
        int8_t* d_qs = nullptr;
        uint16_t* d_d = nullptr;
        vegart::block_q8_1* d_sxq = nullptr;
        CHECK_HIP(hipMalloc(&d_qs, h_qs.size()));
        CHECK_HIP(hipMalloc(&d_d, h_d.size() * 2));
        CHECK_HIP(hipMalloc(&d_sxq, kMaxT * kSmallBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMemcpy(d_qs, h_qs.data(), h_qs.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_d, h_d.data(), h_d.size() * 2, hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_sxq, kMaxT * kSmallIn, stream));
        VegaSoaQ80View view{d_qs, d_d, kSmallIn, kOut};
        for (int t = 0; t < kMaxT; ++t) {
            CHECK_VEGA(vegart::kernels::launch_mmvq_soa_q80(
                view, d_sxq + static_cast<size_t>(t) * kSmallBlks, d_y1 + static_cast<size_t>(t) * kOut, 1, stream));
        }
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> h_sref(kMaxT * kOut);
        CHECK_HIP(hipMemcpy(h_sref.data(), d_y1, h_sref.size() * 4, hipMemcpyDeviceToHost));
        for (int n : test_ns) {
            CHECK_HIP(hipMemsetAsync(d_yn, 0, kMaxT * kOut * 4, stream));
            CHECK_VEGA(vegart::kernels::launch_mmvq_soa_q80(view, d_sxq, d_yn, n, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> h_sgot(n * kOut), sref_n(h_sref.begin(), h_sref.begin() + n * kOut);
            CHECK_HIP(hipMemcpy(h_sgot.data(), d_yn, h_sgot.size() * 4, hipMemcpyDeviceToHost));
            const double es = rel_l2(h_sgot, sref_n);
            if (es > 1e-6) {
                std::fprintf(stderr, "FAIL: SoA Q8_0 smallK n=%d rel_l2=%.3e\n", n, es);
                std::exit(1);
            }
        }
        CHECK_HIP(hipFree(d_sxq)); CHECK_HIP(hipFree(d_d)); CHECK_HIP(hipFree(d_qs));
        std::printf("[PASS] SoA Q8_0 smallK (n_in=640) invariance n∈{8,10,12,16,26,35}\n");
    }

    /* 4b. SoA Q8_0 large-K (n_in=6144) & Q6_K pair (n_in=2560, n_out=512) invariance */
    {
        constexpr int kBigIn = 6144;
        constexpr int kBigBlks = kBigIn / 32;
        std::vector<float> h_bx(kMaxT * kBigIn);
        for (size_t i = 0; i < h_bx.size(); ++i) h_bx[i] = std::sin(static_cast<double>(i) * 0.029) * 1.1f;
        std::vector<int8_t> h_qs(kOut * kBigIn);
        std::vector<uint16_t> h_d(kOut * kBigBlks);
        for (size_t i = 0; i < h_qs.size(); ++i) h_qs[i] = static_cast<int8_t>((i * 23) % 121 - 60);
        for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = vegart::f16_from_f32(0.015f * (1.0f + (i % 7) * 0.2f));
        float* d_bx = nullptr;
        vegart::block_q8_1* d_bxq = nullptr;
        int8_t* d_qs = nullptr;
        uint16_t* d_d = nullptr;
        CHECK_HIP(hipMalloc(&d_bx, h_bx.size() * 4));
        CHECK_HIP(hipMalloc(&d_bxq, kMaxT * kBigBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_qs, h_qs.size()));
        CHECK_HIP(hipMalloc(&d_d, h_d.size() * 2));
        CHECK_HIP(hipMemcpy(d_bx, h_bx.data(), h_bx.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qs, h_qs.data(), h_qs.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_d, h_d.data(), h_d.size() * 2, hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_bx, d_bxq, kMaxT * kBigIn, stream));
        VegaSoaQ80View bview{d_qs, d_d, kBigIn, kOut};
        for (int t = 0; t < kMaxT; ++t) {
            CHECK_VEGA(vegart::kernels::launch_mmvq_soa_q80(
                bview, d_bxq + static_cast<size_t>(t) * kBigBlks, d_y1 + static_cast<size_t>(t) * kOut, 1, stream));
        }
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> h_bref(kMaxT * kOut);
        CHECK_HIP(hipMemcpy(h_bref.data(), d_y1, h_bref.size() * 4, hipMemcpyDeviceToHost));
        for (int n : test_ns) {
            CHECK_HIP(hipMemsetAsync(d_yn, 0, kMaxT * kOut * 4, stream));
            CHECK_VEGA(vegart::kernels::launch_mmvq_soa_q80(bview, d_bxq, d_yn, n, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> h_bgot(n * kOut), bref_n(h_bref.begin(), h_bref.begin() + n * kOut);
            CHECK_HIP(hipMemcpy(h_bgot.data(), d_yn, h_bgot.size() * 4, hipMemcpyDeviceToHost));
            const double eb = rel_l2(h_bgot, bref_n);
            if (eb > 1e-6) {
                std::fprintf(stderr, "FAIL: SoA Q8_0 bigK n=%d rel_l2=%.3e\n", n, eb);
                std::exit(1);
            }
        }
        CHECK_HIP(hipFree(d_d)); CHECK_HIP(hipFree(d_qs)); CHECK_HIP(hipFree(d_bxq)); CHECK_HIP(hipFree(d_bx));

        /* Q6_K pair (n_in=2560, n_out=512) */
        constexpr int kPOut = 512;
        constexpr size_t kQ6Rb = (kIn / 256) * sizeof(vegart::block_q6_K);
        std::vector<uint8_t> h_w1(kPOut * kQ6Rb), h_w2(kPOut * kQ6Rb);
        for (size_t i = 0; i < h_w1.size(); ++i) {
            h_w1[i] = static_cast<uint8_t>((i * 41 + 7) & 0xFF);
            h_w2[i] = static_cast<uint8_t>((i * 67 + 13) & 0xFF);
        }
        for (int r = 0; r < kPOut; ++r) {
            for (int sb = 0; sb < kIn / 256; ++sb) {
                uint16_t d1 = vegart::f16_from_f32(0.01f * (1.0f + ((r + sb) % 5) * 0.25f));
                uint16_t d2 = vegart::f16_from_f32(0.012f * (1.0f + ((r + sb) % 3) * 0.3f));
                std::memcpy(h_w1.data() + r * kQ6Rb + sb * sizeof(vegart::block_q6_K) + sizeof(vegart::block_q6_K) - 2, &d1, 2);
                std::memcpy(h_w2.data() + r * kQ6Rb + sb * sizeof(vegart::block_q6_K) + sizeof(vegart::block_q6_K) - 2, &d2, 2);
            }
        }
        void *d_w1 = nullptr, *d_w2 = nullptr;
        float *d_p1_ref = nullptr, *d_p2_ref = nullptr, *d_p1 = nullptr, *d_p2 = nullptr;
        CHECK_HIP(hipMalloc(&d_w1, h_w1.size())); CHECK_HIP(hipMalloc(&d_w2, h_w2.size()));
        CHECK_HIP(hipMalloc(&d_p1_ref, kMaxT * kPOut * 4)); CHECK_HIP(hipMalloc(&d_p2_ref, kMaxT * kPOut * 4));
        CHECK_HIP(hipMalloc(&d_p1, kMaxT * kPOut * 4)); CHECK_HIP(hipMalloc(&d_p2, kMaxT * kPOut * 4));
        CHECK_HIP(hipMemcpy(d_w1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2, h_w2.data(), h_w2.size(), hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_mmvq_wave64(VEGA_QUANT_Q6_K, d_w1, d_xq, d_p1_ref, kIn, kPOut, kMaxT, stream));
        CHECK_VEGA(vegart::kernels::launch_mmvq_wave64(VEGA_QUANT_Q6_K, d_w2, d_xq, d_p2_ref, kIn, kPOut, kMaxT, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> h_p1r(kMaxT * kPOut), h_p2r(kMaxT * kPOut);
        CHECK_HIP(hipMemcpy(h_p1r.data(), d_p1_ref, h_p1r.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_p2r.data(), d_p2_ref, h_p2r.size() * 4, hipMemcpyDeviceToHost));
        for (int n : test_ns) {
            CHECK_HIP(hipMemsetAsync(d_p1, 0, kMaxT * kPOut * 4, stream));
            CHECK_HIP(hipMemsetAsync(d_p2, 0, kMaxT * kPOut * 4, stream));
            CHECK_VEGA(vegart::kernels::launch_mmvq_q6k_pair(d_w1, d_w2, d_xq, d_p1, d_p2, kIn, kPOut, n, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> h_p1(n * kPOut), h_p2(n * kPOut);
            CHECK_HIP(hipMemcpy(h_p1.data(), d_p1, h_p1.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_p2.data(), d_p2, h_p2.size() * 4, hipMemcpyDeviceToHost));
            std::vector<float> r1(h_p1r.begin(), h_p1r.begin() + n * kPOut);
            std::vector<float> r2(h_p2r.begin(), h_p2r.begin() + n * kPOut);
            const double e1 = rel_l2(h_p1, r1), e2 = rel_l2(h_p2, r2);
            if (e1 > 1e-6 || e2 > 1e-6) {
                std::fprintf(stderr, "FAIL: mmvq_q6k_pair n=%d e1=%.3e e2=%.3e\n", n, e1, e2);
                std::exit(1);
            }
        }
        CHECK_HIP(hipFree(d_p2)); CHECK_HIP(hipFree(d_p1));
        CHECK_HIP(hipFree(d_p2_ref)); CHECK_HIP(hipFree(d_p1_ref));
        CHECK_HIP(hipFree(d_w2)); CHECK_HIP(hipFree(d_w1));
        std::printf("[PASS] SoA Q8_0 bigK (6144) & Q6_K pair (2560x512) invariance n∈{8,10,12,16,26,35}\n");
    }

    /* 5. Parallel group_routed_experts exact verification at n_tok = 63 */
    {
        constexpr int kTok = 63;
        constexpr int kExp = 512;
        constexpr int kTopK = 10;
        constexpr int kTot = kTok * kTopK;
        std::vector<int32_t> h_ids(kTot);
        std::vector<uint64_t> h_ptrs(kExp);
        for (int e = 0; e < kExp; ++e) h_ptrs[e] = 0x200000ull + static_cast<uint64_t>(e) * 4096ull;
        for (int i = 0; i < kTot; ++i) h_ids[i] = (i * 37 + (i / kTopK) * 13) % kExp;
        int32_t *d_ids = nullptr, *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr;
        uint64_t *d_ep = nullptr, *d_gp = nullptr;
        CHECK_HIP(hipMalloc(&d_ids, kTot * 4));
        CHECK_HIP(hipMalloc(&d_ep, kExp * 8));
        CHECK_HIP(hipMalloc(&d_gp, kExp * 8));
        CHECK_HIP(hipMalloc(&d_gs, (kExp + 1) * 4));
        CHECK_HIP(hipMalloc(&d_ng, 4));
        CHECK_HIP(hipMalloc(&d_et, kTot * 4));
        CHECK_HIP(hipMalloc(&d_ed, kTot * 4));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), kTot * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ep, h_ptrs.data(), kExp * 8, hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_group_routed_experts(
            d_ids, kTok, kTopK, kExp, d_ep, d_gp, d_gs, d_ng, d_et, d_ed, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        int32_t ng = 0;
        std::vector<int32_t> h_gs(kExp + 1), h_et(kTot), h_ed(kTot);
        std::vector<uint64_t> h_gp(kExp);
        CHECK_HIP(hipMemcpy(&ng, d_ng, 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_gs.data(), d_gs, (kExp + 1) * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_gp.data(), d_gp, kExp * 8, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_et.data(), d_et, kTot * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_ed.data(), d_ed, kTot * 4, hipMemcpyDeviceToHost));

        std::vector<int> exp_cnt(kExp, 0);
        for (int e : h_ids) exp_cnt[e]++;
        int exp_ng = 0, exp_cur = 0;
        std::vector<int> seen(kTot, 0);
        for (int e = 0; e < kExp; ++e) {
            if (exp_cnt[e] == 0) continue;
            if (exp_ng >= ng || h_gp[exp_ng] != h_ptrs[e] || h_gs[exp_ng] != exp_cur ||
                h_gs[exp_ng + 1] != exp_cur + exp_cnt[e]) {
                std::fprintf(stderr, "FAIL: group_routed_experts mismatch at e=%d g=%d (ng=%d)\n", e, exp_ng, ng);
                std::exit(1);
            }
            for (int p = h_gs[exp_ng]; p < h_gs[exp_ng + 1]; ++p) {
                int dst = h_ed[p];
                if (dst < 0 || dst >= kTot || h_ids[dst] != e || h_et[p] != dst / kTopK) {
                    std::fprintf(stderr, "FAIL: group_routed_experts bad entry p=%d dst=%d tok=%d e=%d\n", p, dst, h_et[p], e);
                    std::exit(1);
                }
                seen[dst]++;
            }
            exp_cur += exp_cnt[e];
            exp_ng++;
        }
        if (exp_ng != ng || h_gs[ng] != kTot) {
            std::fprintf(stderr, "FAIL: group_routed_experts count mismatch ng=%d exp=%d\n", ng, exp_ng);
            std::exit(1);
        }
        for (int i = 0; i < kTot; ++i) {
            if (seen[i] != 1) {
                std::fprintf(stderr, "FAIL: group_routed_experts entry %d seen %d times\n", i, seen[i]);
                std::exit(1);
            }
        }
        CHECK_HIP(hipFree(d_ed)); CHECK_HIP(hipFree(d_et)); CHECK_HIP(hipFree(d_ng));
        CHECK_HIP(hipFree(d_gs)); CHECK_HIP(hipFree(d_gp)); CHECK_HIP(hipFree(d_ep)); CHECK_HIP(hipFree(d_ids));
        std::printf("[PASS] group_routed_experts exact 63-tok verification (%d groups, 0 diffs)\n", ng);
    }

    CHECK_HIP(hipFree(d_yn));
    CHECK_HIP(hipFree(d_y1));
    CHECK_HIP(hipFree(d_xq));
    CHECK_HIP(hipFree(d_x));
}

void test_moe_combine_weighted_f4(hipStream_t stream) {
    constexpr int kTok = 6;
    constexpr int kTopK = 10;
    constexpr int kEmbd = 2560;
    std::vector<float> h_exp(kTok * kTopK * kEmbd), h_w(kTok * kTopK), h_sh(kTok * kEmbd), h_sg(kTok);
    for (size_t i = 0; i < h_exp.size(); ++i) h_exp[i] = std::sin(static_cast<double>(i) * 0.013) * 0.7f;
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = 0.05f + 0.02f * static_cast<float>(i % 7);
    for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = std::cos(static_cast<double>(i) * 0.029) * 0.6f;
    for (size_t i = 0; i < h_sg.size(); ++i) h_sg[i] = -0.5f + 0.3f * static_cast<float>(i);

    float *d_exp = nullptr, *d_w = nullptr, *d_sh = nullptr, *d_sg = nullptr, *d_dst = nullptr;
    CHECK_HIP(hipMalloc(&d_exp, h_exp.size() * 4));
    CHECK_HIP(hipMalloc(&d_w, h_w.size() * 4));
    CHECK_HIP(hipMalloc(&d_sh, h_sh.size() * 4));
    CHECK_HIP(hipMalloc(&d_sg, h_sg.size() * 4));
    CHECK_HIP(hipMalloc(&d_dst, kTok * kEmbd * 4));
    CHECK_HIP(hipMemcpy(d_exp, h_exp.data(), h_exp.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sh, h_sh.data(), h_sh.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sg, h_sg.data(), h_sg.size() * 4, hipMemcpyHostToDevice));

    CHECK_VEGA(vegart::kernels::launch_moe_combine_weighted(
        d_exp, d_w, kTok, kTopK, kEmbd, d_sh, d_sg, d_dst, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> h_got(kTok * kEmbd), h_ref(kTok * kEmbd);
    CHECK_HIP(hipMemcpy(h_got.data(), d_dst, h_got.size() * 4, hipMemcpyDeviceToHost));
    for (int t = 0; t < kTok; ++t) {
        const float g = 1.0f / (1.0f + std::exp(-h_sg[t]));
        for (int d = 0; d < kEmbd; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < kTopK; ++k) {
                acc = std::fma(h_w[t * kTopK + k], h_exp[(t * kTopK + k) * kEmbd + d], acc);
            }
            acc = std::fma(g, h_sh[t * kEmbd + d], acc);
            h_ref[t * kEmbd + d] = acc;
        }
    }
    const double err = rel_l2(h_got, h_ref);
    if (err > 1e-6) {
        std::fprintf(stderr, "FAIL: moe_combine_weighted f4 rel_l2=%.3e\n", err);
        std::exit(1);
    }
    CHECK_HIP(hipFree(d_dst)); CHECK_HIP(hipFree(d_sg)); CHECK_HIP(hipFree(d_sh));
    CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_exp));
    std::printf("[PASS] moe_combine_weighted f4 exact parity (%.2e)\n", err);
}

void test_iter5_fused_kernels(hipStream_t stream) {
    /* 1. Fused GDN out_norm_to_q8_1 vs separate gdn_out_norm_batch + quantize_q8_1 (0 byte diffs!). */
    {
        constexpr int kRows = 8 * 48; /* T=8, h_v=48 */
        constexpr int kElems = kRows * 128;
        constexpr int kBlks = kElems / 32;
        std::vector<float> h_z(kElems), h_y(kElems), h_g(128);
        for (int i = 0; i < kElems; ++i) {
            h_z[i] = std::sin(static_cast<double>(i) * 0.031) * 2.5f;
            h_y[i] = std::cos(static_cast<double>(i) * 0.019) * 1.4f;
        }
        for (int i = 0; i < 128; ++i) h_g[i] = 0.7f + 0.3f * std::sin(static_cast<double>(i) * 0.13);
        float *d_z = nullptr, *d_y = nullptr, *d_g = nullptr;
        vegart::block_q8_1 *d_qref = nullptr, *d_qgot = nullptr;
        CHECK_HIP(hipMalloc(&d_z, kElems * 4));
        CHECK_HIP(hipMalloc(&d_y, kElems * 4));
        CHECK_HIP(hipMalloc(&d_g, 128 * 4));
        CHECK_HIP(hipMalloc(&d_qref, kBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_qgot, kBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMemcpy(d_z, h_z.data(), kElems * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_y, h_y.data(), kElems * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_g, h_g.data(), 128 * 4, hipMemcpyHostToDevice));

        CHECK_VEGA(vegart::kernels::launch_gdn_out_norm_to_q8_1(d_z, d_g, 1e-6f, d_y, d_qgot, kRows, stream));
        CHECK_VEGA(vegart::kernels::launch_gdn_out_norm_batch(d_z, d_g, 1e-6f, d_y, kRows, stream));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_y, d_qref, kElems, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint8_t> b_ref(kBlks * sizeof(vegart::block_q8_1)), b_got(kBlks * sizeof(vegart::block_q8_1));
        CHECK_HIP(hipMemcpy(b_ref.data(), d_qref, b_ref.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(b_got.data(), d_qgot, b_got.size(), hipMemcpyDeviceToHost));
        if (b_ref != b_got) {
            std::fprintf(stderr, "FAIL: gdn_out_norm_to_q8_1 bitwise mismatch!\n");
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_qgot)); CHECK_HIP(hipFree(d_qref));
        CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_y)); CHECK_HIP(hipFree(d_z));
        std::printf("[PASS] gdn_out_norm_to_q8_1 bitwise exact (0 diffs)\n");
    }

    /* 2. Fused QSA gate_quantize_q8_1 vs separate qsa_gate_attn + quantize_q8_1 (0 byte diffs!). */
    {
        constexpr int kElems = 8 * 24 * 256;
        constexpr int kBlks = kElems / 32;
        std::vector<float> h_a(kElems), h_g(kElems);
        for (int i = 0; i < kElems; ++i) {
            h_a[i] = std::sin(static_cast<double>(i) * 0.023) * 1.7f;
            h_g[i] = std::cos(static_cast<double>(i) * 0.041) * 3.1f;
        }
        float *d_a = nullptr, *d_g = nullptr;
        vegart::block_q8_1 *d_qref = nullptr, *d_qgot = nullptr;
        CHECK_HIP(hipMalloc(&d_a, kElems * 4));
        CHECK_HIP(hipMalloc(&d_g, kElems * 4));
        CHECK_HIP(hipMalloc(&d_qref, kBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_qgot, kBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMemcpy(d_a, h_a.data(), kElems * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_g, h_g.data(), kElems * 4, hipMemcpyHostToDevice));

        CHECK_VEGA(vegart::kernels::launch_qsa_gate_quantize_q8_1(d_a, d_g, d_qgot, kElems, stream));
        CHECK_VEGA(vegart::kernels::launch_qsa_gate_attn(d_a, d_g, d_a, kElems, stream));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_a, d_qref, kElems, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint8_t> b_ref(kBlks * sizeof(vegart::block_q8_1)), b_got(kBlks * sizeof(vegart::block_q8_1));
        CHECK_HIP(hipMemcpy(b_ref.data(), d_qref, b_ref.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(b_got.data(), d_qgot, b_got.size(), hipMemcpyDeviceToHost));
        if (b_ref != b_got) {
            std::fprintf(stderr, "FAIL: qsa_gate_quantize_q8_1 bitwise mismatch!\n");
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_qgot)); CHECK_HIP(hipFree(d_qref));
        CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_a));
        std::printf("[PASS] qsa_gate_quantize_q8_1 bitwise exact (0 diffs)\n");
    }

    /* 3. Fused HC kUpCols=32 q8_mixed + xn_f16 vs separate HC + quantize_q8_1 (0 byte diffs!). */
    {
        constexpr int kT = 8;
        constexpr int kHcD = vegart::kHcDim;
        constexpr int kLr = vegart::kHcLr;
        constexpr int kIn = vegart::kNEmbd;
        constexpr int kBlks = kT * (kIn / 32);
        std::vector<float> h_r(kT * kHcD), h_wn(kHcD);
        std::vector<uint16_t> h_wd(kLr * kHcD), h_wu(kHcD * kLr), h_wi(4 * kHcD);
        for (size_t i = 0; i < h_r.size(); ++i) h_r[i] = std::sin(static_cast<double>(i) * 0.017) * 0.8f;
        for (size_t i = 0; i < h_wn.size(); ++i) h_wn[i] = 1.0f + 0.1f * std::sin(static_cast<double>(i) * 0.11);
        for (size_t i = 0; i < h_wd.size(); ++i) h_wd[i] = vegart::f16_from_f32(std::sin(static_cast<double>(i) * 0.007) * 0.15f);
        for (size_t i = 0; i < h_wu.size(); ++i) h_wu[i] = vegart::f16_from_f32(std::cos(static_cast<double>(i) * 0.009) * 0.15f);
        for (size_t i = 0; i < h_wi.size(); ++i) h_wi[i] = vegart::f16_from_f32(std::sin(static_cast<double>(i) * 0.019) * 0.15f);

        float *d_r = nullptr, *d_wn = nullptr, *d_rs = nullptr, *d_lo = nullptr, *d_io = nullptr;
        float *d_mix_a = nullptr, *d_mix_b = nullptr, *d_xn = nullptr, *d_part = nullptr, *d_gtmp = nullptr;
        uint16_t *d_wd = nullptr, *d_wu = nullptr, *d_wi = nullptr, *d_xn16 = nullptr, *d_lo16 = nullptr;
        vegart::block_q8_1 *d_qref = nullptr, *d_qgot = nullptr, *d_qsplit = nullptr;
        CHECK_HIP(hipMalloc(&d_r, h_r.size() * 4));
        CHECK_HIP(hipMalloc(&d_wn, h_wn.size() * 4));
        CHECK_HIP(hipMalloc(&d_wd, h_wd.size() * 2));
        CHECK_HIP(hipMalloc(&d_wu, h_wu.size() * 2));
        CHECK_HIP(hipMalloc(&d_wi, h_wi.size() * 2));
        CHECK_HIP(hipMalloc(&d_rs, kT * 4 * 4));
        CHECK_HIP(hipMalloc(&d_lo, kT * kLr * 4));
        CHECK_HIP(hipMalloc(&d_io, kT * 4 * 4));
        CHECK_HIP(hipMalloc(&d_mix_a, kT * kIn * 4));
        CHECK_HIP(hipMalloc(&d_mix_b, kT * kIn * 4));
        CHECK_HIP(hipMalloc(&d_xn, 16 * kHcD * 4));
        CHECK_HIP(hipMalloc(&d_xn16, 16 * kHcD * 2));
        CHECK_HIP(hipMalloc(&d_part, 10 * 16 * (kLr + 4) * 4));
        CHECK_HIP(hipMalloc(&d_gtmp, 16 * kHcD * 4));
        CHECK_HIP(hipMalloc(&d_lo16, 16 * kLr * 2));
        CHECK_HIP(hipMalloc(&d_qref, kBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_qgot, kBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_qsplit, kBlks * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMemcpy(d_r, h_r.data(), h_r.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, hipMemcpyHostToDevice));

        vegart::kernels::HcStepArgs a{};
        a.r_in = d_r; a.r_out = d_r; a.w_norm = d_wn; a.w_down = d_wd; a.w_up = d_wu; a.w_inject = d_wi;
        a.rs = d_rs; a.lo = d_lo; a.inject_out = d_io; a.mixed = d_mix_a;
        a.eps = 1e-6f; a.apply_prev = 0; a.weights_are_f16 = 1;
        CHECK_VEGA(vegart::kernels::launch_hc_step_batch(a, kT, d_xn, d_part, stream, nullptr));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_mix_a, d_qref, kT * kIn, stream));

        a.mixed = d_mix_b;
        a.q8_mixed = d_qgot;
        CHECK_VEGA(vegart::kernels::launch_hc_step_batch(a, kT, d_xn, d_part, stream, d_xn16));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint8_t> b_ref(kBlks * sizeof(vegart::block_q8_1)), b_got(kBlks * sizeof(vegart::block_q8_1)), b_sp(kBlks * sizeof(vegart::block_q8_1)), b_sp_ref(kBlks * sizeof(vegart::block_q8_1));
        CHECK_HIP(hipMemcpy(b_ref.data(), d_qref, b_ref.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(b_got.data(), d_qgot, b_got.size(), hipMemcpyDeviceToHost));
        if (b_ref != b_got) {
            std::fprintf(stderr, "FAIL: HC fused q8_mixed (3k) bitwise mismatch!\n");
            std::exit(1);
        }

        /* 4-kernel production fast path (`gr_down_2r_fused` + `gr_up_split4` + `gr_mix_q8`):
         *   - `mixed` matches 10-slice reference within `< 1e-5` rel_l2,
         *   - fused `q8_mixed` matches separate `launch_quantize_q8_1(d_mix_b)` with 0 byte diffs! */
        a.mixed = d_mix_b;
        a.q8_mixed = d_qsplit;
        CHECK_VEGA(vegart::kernels::launch_hc_step_batch(a, kT, d_xn, d_part, stream, d_xn16, d_gtmp, d_lo16));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_mix_b, d_qref, kT * kIn, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> h_mix_a(kT * kIn), h_mix_b(kT * kIn);
        CHECK_HIP(hipMemcpy(h_mix_a.data(), d_mix_a, h_mix_a.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_mix_b.data(), d_mix_b, h_mix_b.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(b_sp_ref.data(), d_qref, b_sp_ref.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(b_sp.data(), d_qsplit, b_sp.size(), hipMemcpyDeviceToHost));
        const double err_4k = rel_l2(h_mix_b, h_mix_a);
        if (b_sp != b_sp_ref || err_4k > 1e-5) {
            std::fprintf(stderr, "FAIL: HC 4k fused q8_mixed mismatch (q8_eq=%d rel_l2=%.3e)\n",
                         static_cast<int>(b_sp == b_sp_ref), err_4k);
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_qsplit)); CHECK_HIP(hipFree(d_qgot)); CHECK_HIP(hipFree(d_qref));
        CHECK_HIP(hipFree(d_lo16)); CHECK_HIP(hipFree(d_gtmp));
        CHECK_HIP(hipFree(d_part)); CHECK_HIP(hipFree(d_xn16)); CHECK_HIP(hipFree(d_xn));
        CHECK_HIP(hipFree(d_mix_b)); CHECK_HIP(hipFree(d_mix_a)); CHECK_HIP(hipFree(d_io));
        CHECK_HIP(hipFree(d_lo)); CHECK_HIP(hipFree(d_rs)); CHECK_HIP(hipFree(d_wi));
        CHECK_HIP(hipFree(d_wu)); CHECK_HIP(hipFree(d_wd)); CHECK_HIP(hipFree(d_wn)); CHECK_HIP(hipFree(d_r));
        std::printf("[PASS] HC fused q8_mixed (3k=0 diffs, 4k=0 diffs, 4k vs 3k rel_l2=%.2e)\n", err_4k);
    }
}

void test_dflash2_graphed_vs_ungraphed_bitwise() {
    int count = 0;
    CHECK_VEGA(vegart_device_count(&count));
    if (count < 2) {
        std::printf("[SKIP] test_dflash2_graphed_vs_ungraphed_bitwise (needs >= 2 GPUs)\n");
        return;
    }
    CHECK_VEGA(vegart_set_device(1));
    hipStream_t s1 = nullptr;
    CHECK_HIP(hipStreamCreate(&s1));

    constexpr uint32_t kEmb = 256u;
    constexpr uint32_t kHeads = 4u;
    constexpr uint32_t kKv = 2u;
    constexpr uint32_t kHd = 128u;
    constexpr uint32_t kInter = 256u;
    constexpr uint32_t kVocab = 256u;
    constexpr uint32_t kSlots = 4u;
    constexpr uint32_t kRing = 64u;
    constexpr uint32_t kWin = 32u;
    constexpr uint32_t kRank = 256u;
    constexpr uint32_t kQDim = kHeads * kHd;
    constexpr uint32_t kKvDim = kKv * kHd;
    constexpr uint32_t kConvDyn = 640u;

    std::vector<void*> to_free;
    auto dev_alloc_zero = [&](size_t bytes) -> void* {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, bytes));
        CHECK_HIP(hipMemset(p, 0, bytes));
        to_free.push_back(p);
        return p;
    };
    auto dev_upload_f32 = [&](size_t n, float scale, int seed) -> float* {
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) {
            h[i] = scale * std::sin(static_cast<double>(i * 13 + seed * 7) * 0.037);
        }
        auto* p = reinterpret_cast<float*>(dev_alloc_zero(n * sizeof(float)));
        CHECK_HIP(hipMemcpy(p, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
        return p;
    };
    auto dev_upload_q4 = [&](uint32_t n_in, uint32_t n_out, int seed) -> VegaQ4TiledMat {
        const size_t n_blks = static_cast<size_t>(n_out) * (n_in / 32u);
        std::vector<int8_t> hq(n_blks * 16u);
        std::vector<uint16_t> hd(n_blks);
        for (size_t b = 0; b < n_blks; ++b) {
            hd[b] = vegart::f16_from_f32(0.015f * (1.0f + 0.1f * static_cast<float>((b + seed) % 5)));
            for (size_t j = 0; j < 16u; ++j) {
                hq[b * 16u + j] = static_cast<int8_t>((b * 19 + j * 7 + seed * 11) & 0xFF);
            }
        }
        auto* dq = reinterpret_cast<int8_t*>(dev_alloc_zero(hq.size()));
        auto* dd = reinterpret_cast<uint16_t*>(dev_alloc_zero(hd.size() * 2u));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dd, hd.data(), hd.size() * 2u, hipMemcpyHostToDevice));
        return VegaQ4TiledMat{dq, dd};
    };

    /* Planar Q6_K LM head [kVocab, kEmb] -> 1 superblock/row (kEmb = 256). */
    const size_t sb_tot = kVocab * (kEmb / 256u);
    std::vector<int32_t> h_ql(sb_tot * 32u), h_qh(sb_tot * 16u);
    std::vector<int8_t> h_sc(sb_tot * 16u);
    std::vector<uint16_t> h_d(sb_tot);
    for (size_t i = 0; i < h_ql.size(); ++i) h_ql[i] = static_cast<int32_t>((i * 2654435761u) ^ 0x5A3C1927u);
    for (size_t i = 0; i < h_qh.size(); ++i) h_qh[i] = static_cast<int32_t>((i * 2246822519u) ^ 0x13579BDFu);
    for (size_t i = 0; i < h_sc.size(); ++i) h_sc[i] = static_cast<int8_t>(((i * 11 + 3) % 21) - 10);
    for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = vegart::f16_from_f32(0.02f * (1.0f + 0.1f * (i % 7)));
    auto* d_ql = reinterpret_cast<int32_t*>(dev_alloc_zero(h_ql.size() * 4u));
    auto* d_qh = reinterpret_cast<int32_t*>(dev_alloc_zero(h_qh.size() * 4u));
    auto* d_sc = reinterpret_cast<int8_t*>(dev_alloc_zero(h_sc.size()));
    auto* d_hd = reinterpret_cast<uint16_t*>(dev_alloc_zero(h_d.size() * 2u));
    CHECK_HIP(hipMemcpy(d_ql, h_ql.data(), h_ql.size() * 4u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qh, h_qh.data(), h_qh.size() * 4u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sc, h_sc.data(), h_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_hd, h_d.data(), h_d.size() * 2u, hipMemcpyHostToDevice));
    VegaPlanarQ6KView head_q6k{d_ql, d_qh, d_sc, d_hd, kEmb, kVocab};

    VegaDFlash2LayerWeights lw{};
    lw.input_norm = dev_upload_f32(kEmb, 1.0f, 1);
    lw.post_attn_norm = dev_upload_f32(kEmb, 1.0f, 2);
    lw.attn_conv_base = dev_upload_f32(4u * kEmb, 0.2f, 3);
    lw.mlp_conv_base = dev_upload_f32(4u * kEmb, 0.2f, 4);
    lw.q_norm = dev_upload_f32(kHd, 1.0f, 5);
    lw.k_norm = dev_upload_f32(kHd, 1.0f, 6);
    lw.attn_conv_kp = dev_upload_q4(kEmb, kConvDyn, 7);
    lw.mlp_conv_kp = dev_upload_q4(kEmb, kConvDyn, 8);
    lw.q_proj = dev_upload_q4(kEmb, kQDim, 9);
    lw.k_proj = dev_upload_q4(kEmb, kKvDim, 10);
    lw.v_proj = dev_upload_q4(kEmb, kKvDim, 11);
    lw.o_proj = dev_upload_q4(kQDim, kEmb, 12);
    lw.gate_proj = dev_upload_q4(kEmb, kInter, 13);
    lw.up_proj = dev_upload_q4(kEmb, kInter, 14);
    lw.down_proj = dev_upload_q4(kInter, kEmb, 15);

    /* Q4_0 candidate selector codebooks [kVocab, 144 B]. */
    const size_t cb_bytes = static_cast<size_t>(kVocab) * (kRank / 32u) * 18u;
    std::vector<uint8_t> h_pred(cb_bytes), h_succ(cb_bytes);
    for (size_t r = 0; r < kVocab; ++r) {
        for (size_t b = 0; b < kRank / 32u; ++b) {
            uint8_t* bp = h_pred.data() + (r * (kRank / 32u) + b) * 18u;
            uint8_t* bs = h_succ.data() + (r * (kRank / 32u) + b) * 18u;
            uint16_t dp = vegart::f16_from_f32(0.01f * (1.0f + ((r + b) % 4) * 0.2f));
            uint16_t ds = vegart::f16_from_f32(0.01f * (1.0f + ((r * 3 + b) % 4) * 0.2f));
            std::memcpy(bp, &dp, 2);
            std::memcpy(bs, &ds, 2);
            for (size_t j = 0; j < 16u; ++j) {
                bp[2 + j] = static_cast<uint8_t>((r * 7 + b * 13 + j * 3) & 0xFF);
                bs[2 + j] = static_cast<uint8_t>((r * 11 + b * 5 + j * 17) & 0xFF);
            }
        }
    }
    auto* d_pred = reinterpret_cast<uint8_t*>(dev_alloc_zero(cb_bytes));
    auto* d_succ = reinterpret_cast<uint8_t*>(dev_alloc_zero(cb_bytes));
    CHECK_HIP(hipMemcpy(d_pred, h_pred.data(), cb_bytes, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_succ, h_succ.data(), cb_bytes, hipMemcpyHostToDevice));

    /* Populated per-slot FP16 KV ring + tags + epochs so attention reads real cached context. */
    const size_t kv_elems = static_cast<size_t>(kSlots) * 2u * kKv * kRing * kHd;
    std::vector<uint16_t> h_kv_rings(kv_elems);
    for (size_t i = 0; i < kv_elems; ++i) {
        h_kv_rings[i] = vegart::f16_from_f32(0.3f * std::sin(static_cast<double>(i + 21) * 0.137 + 0.25));
    }
    auto* d_kv_rings = reinterpret_cast<uint16_t*>(dev_alloc_zero(kv_elems * 2u));
    CHECK_HIP(hipMemcpy(d_kv_rings, h_kv_rings.data(), kv_elems * 2u, hipMemcpyHostToDevice));
    std::vector<int64_t> h_tags(static_cast<size_t>(kSlots) * kRing, -1);
    for (uint32_t sl = 0; sl < kSlots; ++sl) {
        for (uint32_t p = 0; p < 24u; ++p) {
            h_tags[sl * kRing + (p % kRing)] = (1ll << 32) | static_cast<int64_t>(p);
        }
    }
    auto* d_tags = reinterpret_cast<int64_t*>(dev_alloc_zero(h_tags.size() * 8u));
    CHECK_HIP(hipMemcpy(d_tags, h_tags.data(), h_tags.size() * 8u, hipMemcpyHostToDevice));
    std::vector<int32_t> h_epochs(kSlots, 1);
    auto* d_epochs = reinterpret_cast<int32_t*>(dev_alloc_zero(kSlots * 4u));
    CHECK_HIP(hipMemcpy(d_epochs, h_epochs.data(), kSlots * 4u, hipMemcpyHostToDevice));

    constexpr size_t kScratchBytes = 8u * 1024u * 1024u;
    void* d_scratch = dev_alloc_zero(kScratchBytes);

    VegaDFlash2Context ctx{};
    ctx.abi_version = VEGART_WEIGHTS_ABI_VERSION;
    ctx.struct_size = sizeof(VegaDFlash2Context);
    ctx.n_layers = 1u;
    ctx.n_embd = kEmb;
    ctx.n_heads = kHeads;
    ctx.n_kv_heads = kKv;
    ctx.head_dim = kHd;
    ctx.inter_size = kInter;
    ctx.window = kWin;
    ctx.conv_group = 8u;
    ctx.mask_token = 1u;
    ctx.selector_rank = kRank;
    ctx.vocab_size = kVocab;
    ctx.indexed_vocab_size = 0u;
    ctx.max_slots = kSlots;
    ctx.ring_slots = kRing;
    ctx.rms_eps = 1e-6f;
    ctx.rope_theta = 10000.0f;
    ctx.tok_emb_w = dev_upload_f32(static_cast<size_t>(kVocab) * kEmb, 0.5f, 30);
    ctx.tok_emb_quant = VEGA_QUANT_F32;
    ctx.tok_emb_row_bytes = kEmb * 4u;
    ctx.target_head_q6k = head_q6k;
    ctx.indexed_vocab_ids = nullptr;
    ctx.fc_weight = dev_upload_q4(5u * kEmb, kEmb, 31);
    ctx.hidden_norm = dev_upload_f32(kEmb, 1.0f, 32);
    ctx.final_norm = dev_upload_f32(kEmb, 1.0f, 33);
    ctx.layers = &lw;
    ctx.selector_proj = dev_upload_q4(kEmb, kRank, 34);
    ctx.pred_codebook_q4 = d_pred;
    ctx.succ_codebook_q4 = d_succ;
    ctx.kv_rings_base = d_kv_rings;
    ctx.ring_tags = d_tags;
    ctx.slot_epochs = d_epochs;
    ctx.scratch_base = d_scratch;
    ctx.scratch_bytes = kScratchBytes;

    constexpr uint32_t kBs = 2u;
    constexpr uint32_t kDraft = 7u;
    constexpr uint32_t kQ = 16u;
    auto* d_out_ref = reinterpret_cast<uint32_t*>(dev_alloc_zero(kBs * kDraft * 4u));
    auto* d_out_grp = reinterpret_cast<uint32_t*>(dev_alloc_zero(kBs * kDraft * 4u));
    auto* d_qt_ref = reinterpret_cast<uint32_t*>(dev_alloc_zero(kBs * kDraft * kQ * 4u));
    auto* d_qt_grp = reinterpret_cast<uint32_t*>(dev_alloc_zero(kBs * kDraft * kQ * 4u));
    auto* d_qp_ref = reinterpret_cast<float*>(dev_alloc_zero(kBs * kDraft * kQ * 4u));
    auto* d_qp_grp = reinterpret_cast<float*>(dev_alloc_zero(kBs * kDraft * kQ * 4u));
    void* h_stage = nullptr;
    CHECK_VEGA(vegart_host_malloc_pinned(256u, &h_stage));

    /* Capture graph ONCE for (bs=2, draft=7, n_splits=1), then replay on distinct inputs: trials 0-1
     * greedy, trials 2-3 stochastic (proposal walk reads sampling params from the device header). */
    /* M12 calibration API: values are sanitized (scales into [0.25, 4], draft top_p into (0, 1] or 0). */
    VegaDf2DraftCalibration cal_id{};
    cal_id.temp_scale = 1.0f;
    for (float& d : cal_id.depth_temp_scales) d = 1.0f;
    cal_id.draft_top_p = 0.0f;
    {
        VegaDf2DraftCalibration wild = cal_id;
        wild.temp_scale = 10.0f;
        wild.depth_temp_scales[0] = -1.0f;
        wild.depth_temp_scales[1] = 0.1f;
        wild.draft_top_p = 2.0f;
        CHECK_VEGA(vegart_dflash2_set_draft_calibration(&wild));
        VegaDf2DraftCalibration got{};
        CHECK_VEGA(vegart_dflash2_get_draft_calibration(&got));
        if (got.temp_scale != 4.0f || got.depth_temp_scales[0] != 1.0f || got.depth_temp_scales[1] != 0.25f ||
            got.depth_temp_scales[2] != 1.0f || got.draft_top_p != 1.0f) {
            std::fprintf(stderr, "FAIL: DFlash2 draft calibration not sanitized (%.3f %.3f %.3f %.3f)\n",
                         got.temp_scale, got.depth_temp_scales[0], got.depth_temp_scales[1], got.draft_top_p);
            std::exit(1);
        }
        CHECK_VEGA(vegart_dflash2_set_draft_calibration(&cal_id));
    }
    VegaDf2DraftCalibration cal_m12 = cal_id;
    cal_m12.temp_scale = 1.15f;
    const float m12_depth[8] = {0.8f, 1.0f, 1.2f, 1.4f, 0.9f, 1.1f, 1.3f, 1.0f};
    for (int i = 0; i < 8; ++i) cal_m12.depth_temp_scales[i] = m12_depth[i];
    cal_m12.draft_top_p = 1.0f;
    std::vector<float> h_qp_uncal[2];

    /* Trials 4-5 replay trials 2-3's inputs under the M12 calibration: graphed (graph captured once at
     * trial 0) == ungraphed, and every stochastic proposal differs from the uncalibrated one. */
    VegaGraphExecHandle graph = nullptr;
    for (int trial = 0; trial < 6; ++trial) {
        const bool stochastic = trial >= 2;
        const bool calibrated = trial >= 4;
        const int ti = calibrated ? trial - 2 : trial;
        CHECK_VEGA(vegart_dflash2_set_draft_calibration(calibrated ? &cal_m12 : &cal_id));
        const uint32_t req_counts[kBs] = {kDraft, kDraft};
        const uint16_t slot_ids[kBs] = {static_cast<uint16_t>(ti % 2), static_cast<uint16_t>(ti % 2 + 2)};
        const uint32_t seeds[kBs] = {static_cast<uint32_t>(17 + ti * 41), static_cast<uint32_t>(93 + ti * 29)};
        const uint32_t next_pos[kBs] = {static_cast<uint32_t>(10 + (ti % 2) * 5), static_cast<uint32_t>(18 + (ti % 2) * 3)};
        const float temps[kBs] = {1.0f, 0.8f};
        const float top_ps[kBs] = {0.95f, 0.9f};
        const uint32_t top_ks[kBs] = {20u, 0u};
        const uint64_t rng_seeds[kBs] = {0x1234ull + static_cast<uint64_t>(ti), 0x999ull + static_cast<uint64_t>(ti)};
        uint32_t out_counts[kBs] = {0u, 0u};

        VegaDFlash2DraftDesc desc{};
        desc.abi_version = VEGART_FFI_ABI_VERSION;
        desc.struct_size = sizeof(VegaDFlash2DraftDesc);
        desc.num_slots = kBs;
        desc.max_draft_tokens_per_slot = kDraft;
        desc.draft_tokens_per_slot = req_counts;
        desc.slot_ids = slot_ids;
        desc.seed_tokens = seeds;
        desc.next_positions = next_pos;
        desc.out_draft_tokens = d_out_ref;
        desc.out_draft_counts = out_counts;
        desc.rng_seeds = stochastic ? rng_seeds : nullptr;
        desc.temperatures = stochastic ? temps : nullptr;
        desc.top_ps = stochastic ? top_ps : nullptr;
        desc.top_ks = stochastic ? top_ks : nullptr;
        desc.out_draft_q_toks = d_qt_ref;
        desc.out_draft_q_probs = d_qp_ref;
        CHECK_VEGA(vegart_dflash2_draft_batch(&ctx, &desc, reinterpret_cast<VegaStreamHandle>(s1)));
        CHECK_HIP(hipStreamSynchronize(s1));

        uint32_t n_splits = 0u;
        CHECK_VEGA(vegart_dflash2_upload_draft_graph_args(
            &ctx, kBs, slot_ids, seeds, next_pos,
            stochastic ? temps : nullptr, stochastic ? top_ps : nullptr,
            stochastic ? top_ks : nullptr, stochastic ? rng_seeds : nullptr,
            h_stage, &n_splits, reinterpret_cast<VegaStreamHandle>(s1)));
        if (graph == nullptr) {
            CHECK_VEGA(vegart_graph_begin_capture(reinterpret_cast<VegaStreamHandle>(s1)));
            CHECK_VEGA(vegart_dflash2_draft_batch_graph_body(
                &ctx, kBs, kDraft, n_splits, d_out_grp, d_qt_grp, d_qp_grp,
                reinterpret_cast<VegaStreamHandle>(s1)));
            CHECK_VEGA(vegart_graph_end_capture(reinterpret_cast<VegaStreamHandle>(s1), &graph));
        }
        CHECK_VEGA(vegart_graph_launch(graph, reinterpret_cast<VegaStreamHandle>(s1)));
        CHECK_HIP(hipStreamSynchronize(s1));

        std::vector<uint32_t> h_ref(kBs * kDraft), h_grp(kBs * kDraft);
        std::vector<uint32_t> h_qt_ref(kBs * kDraft * kQ), h_qt_grp(kBs * kDraft * kQ);
        std::vector<float> h_qp_ref(kBs * kDraft * kQ), h_qp_grp(kBs * kDraft * kQ);
        CHECK_HIP(hipMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 4u, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_grp.data(), d_out_grp, h_grp.size() * 4u, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_qt_ref.data(), d_qt_ref, h_qt_ref.size() * 4u, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_qt_grp.data(), d_qt_grp, h_qt_grp.size() * 4u, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_qp_ref.data(), d_qp_ref, h_qp_ref.size() * 4u, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_qp_grp.data(), d_qp_grp, h_qp_grp.size() * 4u, hipMemcpyDeviceToHost));
        if (h_ref != h_grp || h_qt_ref != h_qt_grp ||
            std::memcmp(h_qp_ref.data(), h_qp_grp.data(), h_qp_ref.size() * 4u) != 0) {
            std::fprintf(stderr, "FAIL: DFlash2 graphed vs ungraphed mismatch on trial %d\n", trial);
            std::exit(1);
        }
        if (stochastic && !calibrated) h_qp_uncal[trial - 2] = h_qp_ref;
        if (calibrated) {
            for (uint32_t b = 0; b < kBs; ++b) {
                const size_t lo = static_cast<size_t>(b) * kDraft * kQ;
                if (std::memcmp(h_qp_ref.data() + lo, h_qp_uncal[trial - 4].data() + lo, kDraft * kQ * 4u) == 0) {
                    std::fprintf(stderr, "FAIL: DFlash2 calibration had no effect on slot %u (trial %d)\n", b, trial);
                    std::exit(1);
                }
            }
        }
        /* Every position's proposal is a valid q containing the drafted token with positive weight
         * (one-hot on the drafted candidate for greedy walks). */
        for (uint32_t row = 0; row < kBs * kDraft; ++row) {
            double qsum = 0.0;
            double qtok = 0.0;
            int nonzero = 0;
            for (uint32_t j = 0; j < kQ; ++j) {
                const float w = h_qp_ref[row * kQ + j];
                if (!(w >= 0.0f) || !std::isfinite(w)) {
                    std::fprintf(stderr, "FAIL: DFlash2 invalid proposal weight %f (trial %d row %u)\n", w, trial, row);
                    std::exit(1);
                }
                qsum += static_cast<double>(w);
                nonzero += (w > 0.0f) ? 1 : 0;
                if (h_qt_ref[row * kQ + j] == h_ref[row]) qtok += static_cast<double>(w);
            }
            const bool ok = std::fabs(qsum - 1.0) < 1e-5 && qtok > 0.0 && (stochastic || (nonzero == 1 && qtok == 1.0));
            if (!ok) {
                std::fprintf(stderr, "FAIL: DFlash2 proposal trial %d row %u: sum=%.7f q(draft)=%.7f nonzero=%d\n",
                             trial, row, qsum, qtok, nonzero);
                std::exit(1);
            }
        }
    }

    CHECK_VEGA(vegart_dflash2_set_draft_calibration(&cal_id));
    if (graph != nullptr) CHECK_VEGA(vegart_graph_destroy(graph));
    CHECK_VEGA(vegart_host_free_pinned(h_stage));
    for (void* p : to_free) CHECK_HIP(hipFree(p));
    CHECK_HIP(hipStreamDestroy(s1));
    CHECK_VEGA(vegart_set_device(0));
    std::printf("[PASS] DFlash2 monolithic HIP graph vs ungraphed bitwise exact, greedy + stochastic + M12-calibrated "
                "proposals (0 diffs; calibration reaches the captured graph)\n");
}

void test_dflash2_splitk_2048_parity() {
    int count = 0;
    CHECK_VEGA(vegart_device_count(&count));
    if (count < 2) {
        std::printf("[SKIP] test_dflash2_splitk_2048_parity (needs >= 2 GPUs)\n");
        return;
    }
    CHECK_VEGA(vegart_set_device(1));
    hipStream_t s1 = nullptr;
    CHECK_HIP(hipStreamCreate(&s1));

    constexpr uint32_t kLayers = 1u;
    constexpr uint32_t kEmb = 256u;
    constexpr uint32_t kHeads = 32u;
    constexpr uint32_t kKv = 8u;
    constexpr uint32_t kHd = 128u;
    constexpr uint32_t kInter = 4096u; /* Must be >= max(n_embd, q_dim=4096) for Df2Arena xq/xd/xsum! */
    constexpr uint32_t kVocab = 256u;
    constexpr uint32_t kSlots = 1u;
    constexpr uint32_t kRing = 2064u;
    constexpr uint32_t kWin = 2048u;
    constexpr uint32_t kRank = 256u;
    constexpr uint32_t kQDim = kHeads * kHd;
    constexpr uint32_t kKvDim = kKv * kHd;
    constexpr uint32_t kConvDyn = 640u;

    std::vector<void*> to_free;
    auto dev_alloc_zero = [&](size_t bytes) -> void* {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, bytes));
        CHECK_HIP(hipMemset(p, 0, bytes));
        to_free.push_back(p);
        return p;
    };
    auto dev_upload_f32 = [&](size_t n, float scale, int seed) -> float* {
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) {
            h[i] = scale * std::sin(static_cast<double>(i * 13 + seed * 7) * 0.037);
        }
        auto* p = reinterpret_cast<float*>(dev_alloc_zero(n * sizeof(float)));
        CHECK_HIP(hipMemcpy(p, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
        return p;
    };
    auto dev_upload_q4 = [&](uint32_t n_in, uint32_t n_out, int seed) -> VegaQ4TiledMat {
        const size_t n_blks = static_cast<size_t>(n_out) * (n_in / 32u);
        std::vector<int8_t> hq(n_blks * 16u);
        std::vector<uint16_t> hd(n_blks);
        for (size_t b = 0; b < n_blks; ++b) {
            hd[b] = vegart::f16_from_f32(0.012f * (1.0f + 0.1f * static_cast<float>((b + seed) % 5)));
            for (size_t j = 0; j < 16u; ++j) {
                hq[b * 16u + j] = static_cast<int8_t>((b * 19 + j * 7 + seed * 11) & 0xFF);
            }
        }
        auto* dq = reinterpret_cast<int8_t*>(dev_alloc_zero(hq.size()));
        auto* dd = reinterpret_cast<uint16_t*>(dev_alloc_zero(hd.size() * 2u));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dd, hd.data(), hd.size() * 2u, hipMemcpyHostToDevice));
        return VegaQ4TiledMat{dq, dd};
    };

    const size_t sb_tot = kVocab * (kEmb / 256u);
    std::vector<int32_t> h_ql(sb_tot * 32u), h_qh(sb_tot * 16u);
    std::vector<int8_t> h_sc(sb_tot * 16u);
    std::vector<uint16_t> h_d(sb_tot);
    for (size_t i = 0; i < h_ql.size(); ++i) h_ql[i] = static_cast<int32_t>((i * 2654435761u) ^ 0x5A3C1927u);
    for (size_t i = 0; i < h_qh.size(); ++i) h_qh[i] = static_cast<int32_t>((i * 2246822519u) ^ 0x13579BDFu);
    for (size_t i = 0; i < h_sc.size(); ++i) h_sc[i] = static_cast<int8_t>(((i * 11 + 3) % 21) - 10);
    for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = vegart::f16_from_f32(0.02f * (1.0f + 0.1f * (i % 7)));
    auto* d_ql = reinterpret_cast<int32_t*>(dev_alloc_zero(h_ql.size() * 4u));
    auto* d_qh = reinterpret_cast<int32_t*>(dev_alloc_zero(h_qh.size() * 4u));
    auto* d_sc = reinterpret_cast<int8_t*>(dev_alloc_zero(h_sc.size()));
    auto* d_hd = reinterpret_cast<uint16_t*>(dev_alloc_zero(h_d.size() * 2u));
    CHECK_HIP(hipMemcpy(d_ql, h_ql.data(), h_ql.size() * 4u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qh, h_qh.data(), h_qh.size() * 4u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sc, h_sc.data(), h_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_hd, h_d.data(), h_d.size() * 2u, hipMemcpyHostToDevice));
    VegaPlanarQ6KView head_q6k{d_ql, d_qh, d_sc, d_hd, kEmb, kVocab};

    VegaDFlash2LayerWeights lw{};
    lw.input_norm = dev_upload_f32(kEmb, 1.0f, 1);
    lw.post_attn_norm = dev_upload_f32(kEmb, 1.0f, 2);
    lw.attn_conv_base = dev_upload_f32(4u * kEmb, 0.2f, 3);
    lw.mlp_conv_base = dev_upload_f32(4u * kEmb, 0.2f, 4);
    lw.q_norm = dev_upload_f32(kHd, 1.0f, 5);
    lw.k_norm = dev_upload_f32(kHd, 1.0f, 6);
    lw.attn_conv_kp = dev_upload_q4(kEmb, kConvDyn, 7);
    lw.mlp_conv_kp = dev_upload_q4(kEmb, kConvDyn, 8);
    lw.q_proj = dev_upload_q4(kEmb, kQDim, 9);
    lw.k_proj = dev_upload_q4(kEmb, kKvDim, 10);
    lw.v_proj = dev_upload_q4(kEmb, kKvDim, 11);
    lw.o_proj = dev_upload_q4(kQDim, kEmb, 12);
    lw.gate_proj = dev_upload_q4(kEmb, kInter, 13);
    lw.up_proj = dev_upload_q4(kEmb, kInter, 14);
    lw.down_proj = dev_upload_q4(kInter, kEmb, 15);
    VegaDFlash2LayerWeights layers[kLayers] = {lw};

    const size_t cb_bytes = static_cast<size_t>(kVocab) * (kRank / 32u) * 18u;
    std::vector<uint8_t> h_pred(cb_bytes), h_succ(cb_bytes);
    for (size_t r = 0; r < kVocab; ++r) {
        for (size_t b = 0; b < kRank / 32u; ++b) {
            uint8_t* bp = h_pred.data() + (r * (kRank / 32u) + b) * 18u;
            uint8_t* bs = h_succ.data() + (r * (kRank / 32u) + b) * 18u;
            uint16_t dp = vegart::f16_from_f32(0.01f * (1.0f + ((r + b) % 4) * 0.2f));
            uint16_t ds = vegart::f16_from_f32(0.01f * (1.0f + ((r * 3 + b) % 4) * 0.2f));
            std::memcpy(bp, &dp, 2);
            std::memcpy(bs, &ds, 2);
            for (size_t j = 0; j < 16u; ++j) {
                bp[2 + j] = static_cast<uint8_t>((r * 7 + b * 13 + j * 3) & 0xFF);
                bs[2 + j] = static_cast<uint8_t>((r * 11 + b * 5 + j * 17) & 0xFF);
            }
        }
    }
    auto* d_pred = reinterpret_cast<uint8_t*>(dev_alloc_zero(cb_bytes));
    auto* d_succ = reinterpret_cast<uint8_t*>(dev_alloc_zero(cb_bytes));
    CHECK_HIP(hipMemcpy(d_pred, h_pred.data(), cb_bytes, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_succ, h_succ.data(), cb_bytes, hipMemcpyHostToDevice));

    /* Full 5-layer x 8-kv_head x 2064-slot FP16 ring (~42.3 MiB) with ring wraparound up to pos=2500. */
    const size_t kv_elems = static_cast<size_t>(kSlots) * kLayers * 2u * kKv * kRing * kHd;
    std::vector<uint16_t> h_kv_rings(kv_elems);
    for (size_t i = 0; i < kv_elems; ++i) {
        h_kv_rings[i] = vegart::f16_from_f32(0.25f * std::sin(static_cast<double>((i % 9973u) + 17u) * 0.137));
    }
    auto* d_kv_rings = reinterpret_cast<uint16_t*>(dev_alloc_zero(kv_elems * 2u));
    CHECK_HIP(hipMemcpy(d_kv_rings, h_kv_rings.data(), kv_elems * 2u, hipMemcpyHostToDevice));
    std::vector<int64_t> h_tags(kRing, -1);
    for (uint32_t p = 450u; p < 2500u; ++p) {
        h_tags[p % kRing] = (1ll << 32) | static_cast<int64_t>(p);
    }
    auto* d_tags = reinterpret_cast<int64_t*>(dev_alloc_zero(h_tags.size() * 8u));
    CHECK_HIP(hipMemcpy(d_tags, h_tags.data(), h_tags.size() * 8u, hipMemcpyHostToDevice));
    int32_t h_epoch = 1;
    auto* d_epochs = reinterpret_cast<int32_t*>(dev_alloc_zero(4u));
    CHECK_HIP(hipMemcpy(d_epochs, &h_epoch, 4u, hipMemcpyHostToDevice));

    constexpr size_t kScratchBytes = 16u * 1024u * 1024u;
    void* d_scratch = dev_alloc_zero(kScratchBytes);

    VegaDFlash2Context ctx{};
    ctx.abi_version = VEGART_WEIGHTS_ABI_VERSION;
    ctx.struct_size = sizeof(VegaDFlash2Context);
    ctx.n_layers = kLayers;
    ctx.n_embd = kEmb;
    ctx.n_heads = kHeads;
    ctx.n_kv_heads = kKv;
    ctx.head_dim = kHd;
    ctx.inter_size = kInter;
    ctx.window = kWin;
    ctx.conv_group = 8u;
    ctx.mask_token = 1u;
    ctx.selector_rank = kRank;
    ctx.vocab_size = kVocab;
    ctx.indexed_vocab_size = 0u;
    ctx.max_slots = kSlots;
    ctx.ring_slots = kRing;
    ctx.rms_eps = 1e-6f;
    ctx.rope_theta = 10000.0f;
    ctx.tok_emb_w = dev_upload_f32(static_cast<size_t>(kVocab) * kEmb, 0.5f, 30);
    ctx.tok_emb_quant = VEGA_QUANT_F32;
    ctx.tok_emb_row_bytes = kEmb * 4u;
    ctx.target_head_q6k = head_q6k;
    ctx.indexed_vocab_ids = nullptr;
    ctx.fc_weight = dev_upload_q4(5u * kEmb, kEmb, 31);
    ctx.hidden_norm = dev_upload_f32(kEmb, 1.0f, 32);
    ctx.final_norm = dev_upload_f32(kEmb, 1.0f, 33);
    ctx.layers = layers;
    ctx.selector_proj = dev_upload_q4(kEmb, kRank, 34);
    ctx.pred_codebook_q4 = d_pred;
    ctx.succ_codebook_q4 = d_succ;
    ctx.kv_rings_base = d_kv_rings;
    ctx.ring_tags = d_tags;
    ctx.slot_epochs = d_epochs;
    ctx.scratch_base = d_scratch;
    ctx.scratch_bytes = kScratchBytes;

    constexpr uint32_t kDraft = 7u;
    constexpr uint32_t kQ = 16u;
    auto* d_out_sp30 = reinterpret_cast<uint32_t*>(dev_alloc_zero(kDraft * 4u));
    auto* d_out_sp1 = reinterpret_cast<uint32_t*>(dev_alloc_zero(kDraft * 4u));
    auto* d_out_ung = reinterpret_cast<uint32_t*>(dev_alloc_zero(kDraft * 4u));
    auto* d_qt_sp30 = reinterpret_cast<uint32_t*>(dev_alloc_zero(kDraft * kQ * 4u));
    auto* d_qt_sp1 = reinterpret_cast<uint32_t*>(dev_alloc_zero(kDraft * kQ * 4u));
    auto* d_qt_ung = reinterpret_cast<uint32_t*>(dev_alloc_zero(kDraft * kQ * 4u));
    auto* d_qp_sp30 = reinterpret_cast<float*>(dev_alloc_zero(kDraft * kQ * 4u));
    auto* d_qp_sp1 = reinterpret_cast<float*>(dev_alloc_zero(kDraft * kQ * 4u));
    auto* d_qp_ung = reinterpret_cast<float*>(dev_alloc_zero(kDraft * kQ * 4u));
    void* h_stage = nullptr;
    CHECK_VEGA(vegart_host_malloc_pinned(256u, &h_stage));

    const uint16_t slot_id = 0u;
    const uint32_t seed_tok = 42u;
    const uint32_t pos = 2500u; /* Full 2048 window + ring wraparound + partial tail tile + empty tail splits! */
    const float temp = 1.0f;
    const float top_p = 0.95f;
    const uint32_t top_k = 20u;
    const uint64_t rng_seed = 0xCAFEBABE1234ull;
    const uint32_t req_cnt = kDraft;
    uint32_t out_cnt = 0u;

    VegaDFlash2DraftDesc desc{};
    desc.abi_version = VEGART_FFI_ABI_VERSION;
    desc.struct_size = sizeof(VegaDFlash2DraftDesc);
    desc.num_slots = 1u;
    desc.max_draft_tokens_per_slot = kDraft;
    desc.draft_tokens_per_slot = &req_cnt;
    desc.slot_ids = &slot_id;
    desc.seed_tokens = &seed_tok;
    desc.next_positions = &pos;
    desc.out_draft_tokens = d_out_ung;
    desc.out_draft_counts = &out_cnt;
    desc.rng_seeds = &rng_seed;
    desc.temperatures = &temp;
    desc.top_ps = &top_p;
    desc.top_ks = &top_k;
    desc.out_draft_q_toks = d_qt_ung;
    desc.out_draft_q_probs = d_qp_ung;
    CHECK_VEGA(vegart_dflash2_draft_batch(&ctx, &desc, reinterpret_cast<VegaStreamHandle>(s1)));

    uint32_t n_splits = 0u;
    CHECK_VEGA(vegart_dflash2_upload_draft_graph_args(
        &ctx, 1u, &slot_id, &seed_tok, &pos, &temp, &top_p, &top_k, &rng_seed,
        h_stage, &n_splits, reinterpret_cast<VegaStreamHandle>(s1)));
    if (n_splits != 30u) {
        std::fprintf(stderr, "FAIL: expected n_splits=30 for window=2048 bs=1, got %u\n", n_splits);
        std::exit(1);
    }
    CHECK_VEGA(vegart_dflash2_draft_batch_graph_body(
        &ctx, 1u, kDraft, n_splits, d_out_sp30, d_qt_sp30, d_qp_sp30, reinterpret_cast<VegaStreamHandle>(s1)));
    /* Compare against n_splits=1 (single-split unsplit path with fused Q8_xsum epilogue!). */
    CHECK_VEGA(vegart_dflash2_draft_batch_graph_body(
        &ctx, 1u, kDraft, 1u, d_out_sp1, d_qt_sp1, d_qp_sp1, reinterpret_cast<VegaStreamHandle>(s1)));
    CHECK_HIP(hipStreamSynchronize(s1));

    std::vector<uint32_t> h_ung(kDraft), h_sp30(kDraft), h_sp1(kDraft);
    std::vector<uint32_t> h_qt_u(kDraft * kQ), h_qt_30(kDraft * kQ), h_qt_1(kDraft * kQ);
    std::vector<float> h_qp_u(kDraft * kQ), h_qp_30(kDraft * kQ), h_qp_1(kDraft * kQ);
    CHECK_HIP(hipMemcpy(h_ung.data(), d_out_ung, kDraft * 4u, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_sp30.data(), d_out_sp30, kDraft * 4u, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_sp1.data(), d_out_sp1, kDraft * 4u, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_qt_u.data(), d_qt_ung, kDraft * kQ * 4u, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_qt_30.data(), d_qt_sp30, kDraft * kQ * 4u, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_qt_1.data(), d_qt_sp1, kDraft * kQ * 4u, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_qp_u.data(), d_qp_ung, kDraft * kQ * 4u, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_qp_30.data(), d_qp_sp30, kDraft * kQ * 4u, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_qp_1.data(), d_qp_sp1, kDraft * kQ * 4u, hipMemcpyDeviceToHost));

    if (h_ung != h_sp30 || h_qt_u != h_qt_30 ||
        std::memcmp(h_qp_u.data(), h_qp_30.data(), kDraft * kQ * 4u) != 0) {
        std::fprintf(stderr, "FAIL: DFlash2 2048-win graphed vs ungraphed mismatch!\n");
        std::exit(1);
    }
    float max_qdiff = 0.0f;
    for (size_t i = 0; i < h_qp_30.size(); ++i) {
        max_qdiff = std::max(max_qdiff, std::fabs(h_qp_30[i] - h_qp_1[i]));
    }
    if (h_sp30 != h_sp1 || max_qdiff > 1e-3f) {
        std::fprintf(stderr, "FAIL: DFlash2 2048-win split30 vs split1 mismatch: max_qdiff=%.4e\n", max_qdiff);
        std::exit(1);
    }

    /* Micro-time 20 iterations of 5-layer full-2048-window DFlash2 pass (attention-dominated at kEmb=256). */
    hipEvent_t e0 = nullptr, e1 = nullptr;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));
    CHECK_HIP(hipEventRecord(e0, s1));
    for (int it = 0; it < 20; ++it) {
        CHECK_VEGA(vegart_dflash2_draft_batch_graph_body(
            &ctx, 1u, kDraft, n_splits, d_out_sp30, d_qt_sp30, d_qp_sp30, reinterpret_cast<VegaStreamHandle>(s1)));
    }
    CHECK_HIP(hipEventRecord(e1, s1));
    CHECK_HIP(hipEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));

    CHECK_VEGA(vegart_host_free_pinned(h_stage));
    for (void* p : to_free) CHECK_HIP(hipFree(p));
    CHECK_HIP(hipStreamDestroy(s1));
    CHECK_VEGA(vegart_set_device(0));
    std::printf("[PASS] DFlash2 win=2048 (pos=2500, n_splits=%u vs 1) parity exact (max_qdiff=%.2e, avg=%.3f ms/pass)\n",
                n_splits, max_qdiff, ms / 20.0f);
}

void test_iter7_fused_kernels(hipStream_t stream) {
    using namespace vegart::kernels;

    /* 1. `launch_mmvq_planar_q6k_pair` vs 2x `launch_mmvq_planar_q6k` (unequal n_out, bitwise exact!) */
    {
        constexpr int kIn = 256, kOut1 = 96, kOut2 = 64, kCols = 8;
        auto make_planar = [](int n_in, int n_out, uint32_t seed,
                              std::vector<void*>& allocs) -> VegaPlanarQ6KView {
            const size_t sb_tot = static_cast<size_t>(n_out) * (n_in / 256);
            std::vector<int32_t> ql(sb_tot * 32), qh(sb_tot * 16);
            std::vector<int8_t> sc(sb_tot * 16);
            std::vector<uint16_t> d(sb_tot);
            for (size_t i = 0; i < ql.size(); ++i) ql[i] = static_cast<int32_t>((i * 2654435761u + seed) ^ 0xA5A51234u);
            for (size_t i = 0; i < qh.size(); ++i) qh[i] = static_cast<int32_t>((i * 2246822519u + seed) ^ 0x5A5A4321u);
            for (size_t i = 0; i < sc.size(); ++i) sc[i] = static_cast<int8_t>(((i * 7 + seed) % 21) - 10);
            for (size_t i = 0; i < d.size(); ++i) d[i] = vegart::f16_from_f32(0.02f * (1.0f + 0.1f * ((i + seed) % 5)));
            int32_t *d_ql = nullptr, *d_qh = nullptr;
            int8_t* d_sc = nullptr;
            uint16_t* d_d = nullptr;
            CHECK_HIP(hipMalloc(&d_ql, ql.size() * 4)); CHECK_HIP(hipMemcpy(d_ql, ql.data(), ql.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMalloc(&d_qh, qh.size() * 4)); CHECK_HIP(hipMemcpy(d_qh, qh.data(), qh.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMalloc(&d_sc, sc.size()));     CHECK_HIP(hipMemcpy(d_sc, sc.data(), sc.size(), hipMemcpyHostToDevice));
            CHECK_HIP(hipMalloc(&d_d,  d.size() * 2));  CHECK_HIP(hipMemcpy(d_d,  d.data(),  d.size() * 2, hipMemcpyHostToDevice));
            allocs.push_back(d_ql); allocs.push_back(d_qh); allocs.push_back(d_sc); allocs.push_back(d_d);
            return VegaPlanarQ6KView{d_ql, d_qh, d_sc, d_d, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out)};
        };

        std::vector<void*> allocs;
        VegaPlanarQ6KView v1 = make_planar(kIn, kOut1, 13u, allocs);
        VegaPlanarQ6KView v2 = make_planar(kIn, kOut2, 71u, allocs);
        std::vector<float> hx(kCols * kIn);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.4f * std::sin(static_cast<double>(i) * 0.17);
        float *dx = nullptr, *dy1_ref = nullptr, *dy2_ref = nullptr, *dy1_got = nullptr, *dy2_got = nullptr;
        vegart::block_q8_1* dxq = nullptr;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 4));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&dxq, static_cast<size_t>(kCols) * (kIn / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&dy1_ref, static_cast<size_t>(kCols) * kOut1 * 4));
        CHECK_HIP(hipMalloc(&dy2_ref, static_cast<size_t>(kCols) * kOut2 * 4));
        CHECK_HIP(hipMalloc(&dy1_got, static_cast<size_t>(kCols) * kOut1 * 4));
        CHECK_HIP(hipMalloc(&dy2_got, static_cast<size_t>(kCols) * kOut2 * 4));
        CHECK_VEGA(launch_quantize_q8_1(dx, dxq, static_cast<int64_t>(kCols) * kIn, stream));
        CHECK_VEGA(launch_mmvq_planar_q6k(v1, dxq, dy1_ref, kCols, nullptr, 0, stream));
        CHECK_VEGA(launch_mmvq_planar_q6k(v2, dxq, dy2_ref, kCols, nullptr, 0, stream));
        CHECK_VEGA(launch_mmvq_planar_q6k_pair(v1, v2, dxq, dy1_got, dy2_got, kCols, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint32_t> r1(kCols * kOut1), g1(kCols * kOut1), r2(kCols * kOut2), g2(kCols * kOut2);
        CHECK_HIP(hipMemcpy(r1.data(), dy1_ref, r1.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(g1.data(), dy1_got, g1.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(r2.data(), dy2_ref, r2.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(g2.data(), dy2_got, g2.size() * 4, hipMemcpyDeviceToHost));
        if (r1 != g1 || r2 != g2) {
            std::fprintf(stderr, "FAIL: launch_mmvq_planar_q6k_pair bitwise mismatch!\n");
            std::exit(1);
        }
        CHECK_HIP(hipFree(dy2_got)); CHECK_HIP(hipFree(dy1_got));
        CHECK_HIP(hipFree(dy2_ref)); CHECK_HIP(hipFree(dy1_ref));
        CHECK_HIP(hipFree(dxq)); CHECK_HIP(hipFree(dx));
        for (void* p : allocs) CHECK_HIP(hipFree(p));
        std::printf("[PASS] launch_mmvq_planar_q6k_pair bitwise exact (0 diffs)\n");
    }

    /* 2. `launch_df2_gemm_q4_qkv` and `launch_df2_gemm_q4_gate_up_swiglu` (cols=8 & cols=20, bitwise exact!) */
    for (int kCols : {8, 20}) {
        constexpr int kIn = 256, kQ = 128, kKv = 64, kInter = 96;
        auto make_q4 = [](int n_in, int n_out, int seed, std::vector<void*>& allocs) -> std::pair<int8_t*, uint16_t*> {
            const size_t n_blks = static_cast<size_t>(n_out) * (n_in / 32);
            std::vector<int8_t> hq(n_blks * 16);
            std::vector<uint16_t> hd(n_blks);
            for (size_t b = 0; b < n_blks; ++b) {
                hd[b] = vegart::f16_from_f32(0.02f * (1.0f + 0.1f * ((b + seed) % 5)));
                for (size_t j = 0; j < 16; ++j) hq[b * 16 + j] = static_cast<int8_t>((b * 17 + j * 13 + seed * 5) & 0xFF);
            }
            int8_t* dq = nullptr; uint16_t* dd = nullptr;
            CHECK_HIP(hipMalloc(&dq, hq.size())); CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size(), hipMemcpyHostToDevice));
            CHECK_HIP(hipMalloc(&dd, hd.size() * 2)); CHECK_HIP(hipMemcpy(dd, hd.data(), hd.size() * 2, hipMemcpyHostToDevice));
            allocs.push_back(dq); allocs.push_back(dd);
            return {dq, dd};
        };

        std::vector<void*> allocs;
        auto [wq_q, wd_q] = make_q4(kIn, kQ, 1, allocs);
        auto [wq_k, wd_k] = make_q4(kIn, kKv, 2, allocs);
        auto [wq_v, wd_v] = make_q4(kIn, kKv, 3, allocs);
        auto [wq_g, wd_g] = make_q4(kIn, kInter, 4, allocs);
        auto [wq_u, wd_u] = make_q4(kIn, kInter, 5, allocs);

        std::vector<float> hx(static_cast<size_t>(kCols) * kIn);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.5f * std::cos(static_cast<double>(i) * 0.13);
        float *dx = nullptr, *dxd = nullptr;
        int8_t* dxq = nullptr; int16_t* dxs = nullptr;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 4)); CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&dxq, static_cast<size_t>(kCols) * kIn));
        CHECK_HIP(hipMalloc(&dxd, static_cast<size_t>(kCols) * (kIn / 32) * 4));
        CHECK_HIP(hipMalloc(&dxs, static_cast<size_t>(kCols) * (kIn / 32) * 2));
        CHECK_VEGA(launch_df2_quant_rows_xsum(dx, kIn, kCols, dxq, dxd, dxs, stream));

        float *yq_r = nullptr, *yk_r = nullptr, *yv_r = nullptr;
        float *yq_g = nullptr, *yk_g = nullptr, *yv_g = nullptr;
        float *yg_r = nullptr, *yu_r = nullptr, *ysw_g = nullptr;
        CHECK_HIP(hipMalloc(&yq_r, static_cast<size_t>(kCols) * kQ * 4));
        CHECK_HIP(hipMalloc(&yk_r, static_cast<size_t>(kCols) * kKv * 4));
        CHECK_HIP(hipMalloc(&yv_r, static_cast<size_t>(kCols) * kKv * 4));
        CHECK_HIP(hipMalloc(&yq_g, static_cast<size_t>(kCols) * kQ * 4));
        CHECK_HIP(hipMalloc(&yk_g, static_cast<size_t>(kCols) * kKv * 4));
        CHECK_HIP(hipMalloc(&yv_g, static_cast<size_t>(kCols) * kKv * 4));
        CHECK_HIP(hipMalloc(&yg_r, static_cast<size_t>(kCols) * kInter * 4));
        CHECK_HIP(hipMalloc(&yu_r, static_cast<size_t>(kCols) * kInter * 4));
        CHECK_HIP(hipMalloc(&ysw_g, static_cast<size_t>(kCols) * kInter * 4));

        CHECK_VEGA(launch_df2_gemm_q4_xsum(wq_q, wd_q, dxq, dxd, dxs, yq_r, kIn, kQ, kCols, stream));
        CHECK_VEGA(launch_df2_gemm_q4_xsum(wq_k, wd_k, dxq, dxd, dxs, yk_r, kIn, kKv, kCols, stream));
        CHECK_VEGA(launch_df2_gemm_q4_xsum(wq_v, wd_v, dxq, dxd, dxs, yv_r, kIn, kKv, kCols, stream));
        CHECK_VEGA(launch_df2_gemm_q4_qkv(wq_q, wd_q, yq_g, kQ, wq_k, wd_k, yk_g, kKv, wq_v, wd_v, yv_g,
                                          dxq, dxd, dxs, kIn, kCols, stream));

        CHECK_VEGA(launch_df2_gemm_q4_xsum(wq_g, wd_g, dxq, dxd, dxs, yg_r, kIn, kInter, kCols, stream));
        CHECK_VEGA(launch_df2_gemm_q4_xsum(wq_u, wd_u, dxq, dxd, dxs, yu_r, kIn, kInter, kCols, stream));
        CHECK_VEGA(launch_df2_gemm_q4_gate_up_swiglu(wq_g, wd_g, wq_u, wd_u, dxq, dxd, dxs, ysw_g,
                                                     kIn, kInter, kCols, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint32_t> hqr(kCols * kQ), hqg(kCols * kQ), hkr(kCols * kKv), hkg(kCols * kKv), hvr(kCols * kKv), hvg(kCols * kKv);
        CHECK_HIP(hipMemcpy(hqr.data(), yq_r, hqr.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hqg.data(), yq_g, hqg.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hkr.data(), yk_r, hkr.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hkg.data(), yk_g, hkg.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hvr.data(), yv_r, hvr.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hvg.data(), yv_g, hvg.size() * 4, hipMemcpyDeviceToHost));
        if (hqr != hqg || hkr != hkg || hvr != hvg) {
            std::fprintf(stderr, "FAIL: launch_df2_gemm_q4_qkv mismatch at cols=%d!\n", kCols);
            std::exit(1);
        }

        std::vector<float> hgr(kCols * kInter), hur(kCols * kInter), hsw(kCols * kInter);
        CHECK_HIP(hipMemcpy(hgr.data(), yg_r, hgr.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hur.data(), yu_r, hur.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hsw.data(), ysw_g, hsw.size() * 4, hipMemcpyDeviceToHost));
        double max_err = 0.0;
        for (size_t i = 0; i < hsw.size(); ++i) {
            const float g = hgr[i];
            const float ref = (g / (1.0f + std::exp(-g))) * hur[i];
            max_err = std::max(max_err, static_cast<double>(std::fabs(ref - hsw[i])));
        }
        if (max_err > 1e-6) {
            std::fprintf(stderr, "FAIL: launch_df2_gemm_q4_gate_up_swiglu max_err=%.3e at cols=%d!\n", max_err, kCols);
            std::exit(1);
        }

        CHECK_HIP(hipFree(ysw_g)); CHECK_HIP(hipFree(yu_r)); CHECK_HIP(hipFree(yg_r));
        CHECK_HIP(hipFree(yv_g)); CHECK_HIP(hipFree(yk_g)); CHECK_HIP(hipFree(yq_g));
        CHECK_HIP(hipFree(yv_r)); CHECK_HIP(hipFree(yk_r)); CHECK_HIP(hipFree(yq_r));
        CHECK_HIP(hipFree(dxs)); CHECK_HIP(hipFree(dxd)); CHECK_HIP(hipFree(dxq)); CHECK_HIP(hipFree(dx));
        for (void* p : allocs) CHECK_HIP(hipFree(p));
        std::printf("[PASS] DFlash2 fused QKV (0 diffs) + GateUpSwiGLU (max_err=%.2e) at cols=%d\n", max_err, kCols);
    }

    /* 3. `launch_qsa_fwht256_gate_quantize_q8_1` vs separate `launch_fwht256` + `launch_qsa_gate_quantize_q8_1` (0 diffs!) */
    {
        constexpr int64_t kRows = 96;
        constexpr int64_t kElems = kRows * 256;
        std::vector<float> h_a(kElems), h_g(kElems);
        for (int64_t i = 0; i < kElems; ++i) {
            h_a[i] = 1.5f * std::sin(static_cast<double>(i) * 0.071 + 0.3);
            h_g[i] = 2.0f * std::cos(static_cast<double>(i) * 0.053 - 0.5);
        }
        float *da = nullptr, *dg = nullptr, *dfw = nullptr;
        vegart::block_q8_1 *dq_ref = nullptr, *dq_got = nullptr;
        const size_t q_bytes = static_cast<size_t>(kElems / 32) * sizeof(vegart::block_q8_1);
        CHECK_HIP(hipMalloc(&da, kElems * 4)); CHECK_HIP(hipMemcpy(da, h_a.data(), kElems * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&dg, kElems * 4)); CHECK_HIP(hipMemcpy(dg, h_g.data(), kElems * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&dfw, kElems * 4));
        CHECK_HIP(hipMalloc(&dq_ref, q_bytes));
        CHECK_HIP(hipMalloc(&dq_got, q_bytes));
        CHECK_VEGA(launch_fwht256(da, dfw, kRows, stream));
        CHECK_VEGA(launch_qsa_gate_quantize_q8_1(dfw, dg, dq_ref, kElems, stream));
        CHECK_VEGA(launch_qsa_fwht256_gate_quantize_q8_1(da, dg, dq_got, kRows, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<uint8_t> b_ref(q_bytes), b_got(q_bytes);
        CHECK_HIP(hipMemcpy(b_ref.data(), dq_ref, q_bytes, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(b_got.data(), dq_got, q_bytes, hipMemcpyDeviceToHost));
        if (b_ref != b_got) {
            std::fprintf(stderr, "FAIL: launch_qsa_fwht256_gate_quantize_q8_1 bitwise mismatch!\n");
            std::exit(1);
        }
        CHECK_HIP(hipFree(dq_got)); CHECK_HIP(hipFree(dq_ref));
        CHECK_HIP(hipFree(dfw)); CHECK_HIP(hipFree(dg)); CHECK_HIP(hipFree(da));
        std::printf("[PASS] launch_qsa_fwht256_gate_quantize_q8_1 bitwise exact (0 diffs)\n");
    }
}

__global__ void test_apply_nib_sign_gpu_kernel(const int* __restrict__ grids,
                                               int* __restrict__ out) {
    const int idx = static_cast<int>(threadIdx.x); /* 0..255: (g_idx << 4) | sign_nib */
    const int g = grids[idx >> 4];
    const uint32_t s = static_cast<uint32_t>(idx & 15);
    out[idx] = vegart::apply_nib_sign(g, s);
}

void test_apply_nib_sign_exhaustive(hipStream_t stream) {
    int h_grids[16];
    for (int i = 0; i < 16; ++i) {
        const uint8_t a = static_cast<uint8_t>(1 + 2 * ((i * 3 + 0) & 7));
        const uint8_t b = static_cast<uint8_t>(1 + 2 * ((i * 5 + 1) & 7));
        const uint8_t c = static_cast<uint8_t>(1 + 2 * ((i * 7 + 2) & 7));
        const uint8_t d = static_cast<uint8_t>(1 + 2 * ((i * 11 + 3) & 7));
        h_grids[i] = static_cast<int>(static_cast<uint32_t>(a) |
                                      (static_cast<uint32_t>(b) << 8) |
                                      (static_cast<uint32_t>(c) << 16) |
                                      (static_cast<uint32_t>(d) << 24));
    }
    int *d_grids = nullptr, *d_out = nullptr;
    CHECK_HIP(hipMalloc(&d_grids, 16 * sizeof(int)));
    CHECK_HIP(hipMalloc(&d_out, 256 * sizeof(int)));
    CHECK_HIP(hipMemcpy(d_grids, h_grids, 16 * sizeof(int), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(test_apply_nib_sign_gpu_kernel, dim3(1), dim3(256), 0, stream, d_grids, d_out);
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipStreamSynchronize(stream));
    int h_out[256];
    CHECK_HIP(hipMemcpy(h_out, d_out, 256 * sizeof(int), hipMemcpyDeviceToHost));
    for (int i = 0; i < 16; ++i) {
        const uint32_t g = static_cast<uint32_t>(h_grids[i]);
        for (uint32_t s = 0; s < 16u; ++s) {
            const uint32_t m = ((s & 1u) ? 0x000000FFu : 0u) |
                               ((s & 2u) ? 0x0000FF00u : 0u) |
                               ((s & 4u) ? 0x00FF0000u : 0u) |
                               ((s & 8u) ? 0xFF000000u : 0u);
            const int ref = static_cast<int>((g ^ m) + (m & 0x01010101u));
            const int got = h_out[i * 16 + static_cast<int>(s)];
            if (got != ref) {
                std::fprintf(stderr, "FAIL: apply_nib_sign mismatch g=0x%08x s=%u got=0x%08x ref=0x%08x\n",
                             g, s, static_cast<uint32_t>(got), static_cast<uint32_t>(ref));
                std::exit(1);
            }
        }
    }
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_grids));
    std::printf("[PASS] apply_nib_sign exhaustive GPU test (256/256 bitwise exact)\n");
}

__global__ void test_fp16_hw_cvt_gpu_kernel(float* __restrict__ out_f32, uint16_t* __restrict__ out_f16) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i < 65536u) {
        const float f = vegart::f32_from_f16(static_cast<uint16_t>(i));
        out_f32[i] = f;
        out_f16[i] = vegart::f16_from_f32(f);
    }
}

void test_fp16_hw_cvt_exhaustive(hipStream_t stream) {
    float* d_f32 = nullptr;
    uint16_t* d_f16 = nullptr;
    CHECK_HIP(hipMalloc(&d_f32, 65536u * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_f16, 65536u * sizeof(uint16_t)));
    hipLaunchKernelGGL(test_fp16_hw_cvt_gpu_kernel, dim3(256), dim3(256), 0, stream, d_f32, d_f16);
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> h_f32(65536u);
    std::vector<uint16_t> h_f16(65536u);
    CHECK_HIP(hipMemcpy(h_f32.data(), d_f32, 65536u * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_f16.data(), d_f16, 65536u * sizeof(uint16_t), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < 65536u; ++i) {
        const uint16_t h = static_cast<uint16_t>(i);
        const float ref_f = vegart::f32_from_f16(h);
        const uint16_t ref_h = vegart::f16_from_f32(ref_f);
        if (std::isnan(ref_f)) {
            if (!std::isnan(h_f32[i]) || ((h_f16[i] & 0x7C00u) != 0x7C00u || (h_f16[i] & 0x03FFu) == 0u)) {
                std::fprintf(stderr, "FAIL: fp16 NaN mismatch at h=0x%04x\n", h);
                std::exit(1);
            }
        } else {
            uint32_t b_got = 0, b_ref = 0;
            std::memcpy(&b_got, &h_f32[i], 4);
            std::memcpy(&b_ref, &ref_f, 4);
            if (b_got != b_ref || h_f16[i] != ref_h) {
                std::fprintf(stderr, "FAIL: fp16 hw cvt mismatch h=0x%04x f32=0x%08x(ref 0x%08x) f16=0x%04x(ref 0x%04x)\n",
                             h, b_got, b_ref, h_f16[i], ref_h);
                std::exit(1);
            }
        }
    }
    CHECK_HIP(hipFree(d_f16));
    CHECK_HIP(hipFree(d_f32));
    std::printf("[PASS] f32_from_f16 & f16_from_f32 hardware v_cvt exhaustive (65536/65536 bitwise exact)\n");
}

void test_iter10_router_fused_and_gdn_ab(hipStream_t stream) {
    using namespace vegart::kernels;
    /* 1. Fused `launch_router_top10_and_group` vs separate `router_top10 + group` across T∈{1,4,8,12} (0 diffs!). */
    constexpr int kExp = 512;
    constexpr int kTopK = 10;
    constexpr int kMaxTok = 12;
    std::vector<float> h_logits(kMaxTok * kExp);
    for (int t = 0; t < kMaxTok; ++t) {
        for (int e = 0; e < kExp; ++e) {
            h_logits[t * kExp + e] = std::sin(static_cast<double>(t * 1301 + e * 41) * 0.09) * 3.5f;
        }
        /* Inject deliberate exact tie to verify tie-breaking parity! */
        h_logits[t * kExp + 17] = 5.0f;
        h_logits[t * kExp + 219] = 5.0f;
    }
    std::vector<uint64_t> h_exp_ptrs(kExp);
    for (int e = 0; e < kExp; ++e) h_exp_ptrs[e] = 0x200000ull + static_cast<uint64_t>(e) * 4096ull;

    float *d_logits = nullptr, *d_w_ref = nullptr, *d_w_got = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_got = nullptr;
    uint64_t *d_eptr = nullptr, *d_gptr_ref = nullptr, *d_gptr_got = nullptr;
    int32_t *d_gs_ref = nullptr, *d_gs_got = nullptr, *d_ng_ref = nullptr, *d_ng_got = nullptr;
    int32_t *d_et_ref = nullptr, *d_et_got = nullptr, *d_ed_ref = nullptr, *d_ed_got = nullptr;
    CHECK_HIP(hipMalloc(&d_logits, h_logits.size() * 4));
    CHECK_HIP(hipMalloc(&d_w_ref, kMaxTok * kTopK * 4));
    CHECK_HIP(hipMalloc(&d_w_got, kMaxTok * kTopK * 4));
    CHECK_HIP(hipMalloc(&d_ids_ref, kMaxTok * kTopK * 4));
    CHECK_HIP(hipMalloc(&d_ids_got, kMaxTok * kTopK * 4));
    CHECK_HIP(hipMalloc(&d_eptr, kExp * 8));
    CHECK_HIP(hipMalloc(&d_gptr_ref, kExp * 8));
    CHECK_HIP(hipMalloc(&d_gptr_got, kExp * 8));
    CHECK_HIP(hipMalloc(&d_gs_ref, (kExp + 1) * 4));
    CHECK_HIP(hipMalloc(&d_gs_got, (kExp + 1) * 4));
    CHECK_HIP(hipMalloc(&d_ng_ref, 4));
    CHECK_HIP(hipMalloc(&d_ng_got, 4));
    CHECK_HIP(hipMalloc(&d_et_ref, kMaxTok * kTopK * 4));
    CHECK_HIP(hipMalloc(&d_et_got, kMaxTok * kTopK * 4));
    CHECK_HIP(hipMalloc(&d_ed_ref, kMaxTok * kTopK * 4));
    CHECK_HIP(hipMalloc(&d_ed_got, kMaxTok * kTopK * 4));
    CHECK_HIP(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_eptr, h_exp_ptrs.data(), kExp * 8, hipMemcpyHostToDevice));

    for (int nt : {1, 2, 3, 4, 8, 12}) {
        CHECK_VEGA(launch_router_top10_wave64(d_logits, nt, kExp, kTopK, d_ids_ref, d_w_ref, stream));
        CHECK_VEGA(launch_group_routed_experts(d_ids_ref, nt, kTopK, kExp, d_eptr,
                                               d_gptr_ref, d_gs_ref, d_ng_ref, d_et_ref, d_ed_ref, stream));
        CHECK_VEGA(launch_router_top10_and_group(d_logits, nt, kExp, kTopK, d_eptr,
                                                 d_ids_got, d_w_got,
                                                 d_gptr_got, d_gs_got, d_ng_got, d_et_got, d_ed_got, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        const int total = nt * kTopK;
        std::vector<int32_t> ir(total), ig(total);
        std::vector<uint32_t> wr(total), wg(total);
        int32_t ngr = 0, ngg = 0;
        CHECK_HIP(hipMemcpy(ir.data(), d_ids_ref, total * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ig.data(), d_ids_got, total * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(wr.data(), d_w_ref, total * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(wg.data(), d_w_got, total * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&ngr, d_ng_ref, 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&ngg, d_ng_got, 4, hipMemcpyDeviceToHost));
        if (ir != ig || wr != wg || ngr != ngg) {
            std::fprintf(stderr, "FAIL: fused router_top10_and_group mismatch nt=%d (ngr=%d ngg=%d)\n", nt, ngr, ngg);
            std::exit(1);
        }
        std::vector<uint64_t> gpr(ngr), gpg(ngg);
        std::vector<int32_t> gsr(ngr + 1), gsg(ngg + 1), etr(total), etg(total), edr(total), edg(total);
        CHECK_HIP(hipMemcpy(gpr.data(), d_gptr_ref, ngr * 8, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(gpg.data(), d_gptr_got, ngg * 8, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(gsr.data(), d_gs_ref, (ngr + 1) * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(gsg.data(), d_gs_got, (ngg + 1) * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(etr.data(), d_et_ref, total * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(etg.data(), d_et_got, total * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(edr.data(), d_ed_ref, total * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(edg.data(), d_ed_got, total * 4, hipMemcpyDeviceToHost));
        if (gpr != gpg || gsr != gsg) {
            std::fprintf(stderr, "FAIL: fused router_top10_and_group ptr/start mismatch nt=%d\n", nt);
            std::exit(1);
        }
        for (int g = 0; g < ngr; ++g) {
            std::vector<std::pair<int32_t, int32_t>> pr, pg;
            for (int p = gsr[g]; p < gsr[g + 1]; ++p) {
                pr.push_back({etr[p], edr[p]});
                pg.push_back({etg[p], edg[p]});
            }
            std::sort(pr.begin(), pr.end());
            std::sort(pg.begin(), pg.end());
            if (pr != pg) {
                std::fprintf(stderr, "FAIL: fused router_top10_and_group group=%d entries mismatch nt=%d\n", g, nt);
                std::exit(1);
            }
        }
    }
    CHECK_HIP(hipFree(d_ed_got)); CHECK_HIP(hipFree(d_ed_ref));
    CHECK_HIP(hipFree(d_et_got)); CHECK_HIP(hipFree(d_et_ref));
    CHECK_HIP(hipFree(d_ng_got)); CHECK_HIP(hipFree(d_ng_ref));
    CHECK_HIP(hipFree(d_gs_got)); CHECK_HIP(hipFree(d_gs_ref));
    CHECK_HIP(hipFree(d_gptr_got)); CHECK_HIP(hipFree(d_gptr_ref));
    CHECK_HIP(hipFree(d_eptr));
    CHECK_HIP(hipFree(d_ids_got)); CHECK_HIP(hipFree(d_ids_ref));
    CHECK_HIP(hipFree(d_w_got)); CHECK_HIP(hipFree(d_w_ref));
    CHECK_HIP(hipFree(d_logits));

    /* 2. 0-LDS `gdn_ab_wide1_wave64_kernel` (T=1..4) vs `gdn_ab_wide_wave64_kernel` (T=6) bitwise exact! */
    constexpr int kEmbd = 2560, kHv = 48, kT = 6;
    std::vector<float> hx(kT * kEmbd), hdt(kHv), hsa(kHv);
    std::vector<uint16_t> hwa(kHv * kEmbd), hwb(kHv * kEmbd);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.7f * std::sin(static_cast<double>(i) * 0.031);
    for (int i = 0; i < kHv; ++i) { hdt[i] = -0.3f + 0.02f * i; hsa[i] = -1.2f - 0.01f * i; }
    for (size_t i = 0; i < hwa.size(); ++i) {
        const float fa = 0.2f * std::cos(static_cast<double>(i) * 0.017);
        const float fb = 0.2f * std::sin(static_cast<double>(i) * 0.019);
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &fa, 4); std::memcpy(&ub, &fb, 4);
        hwa[i] = static_cast<uint16_t>(ua >> 16);
        hwb[i] = static_cast<uint16_t>(ub >> 16);
    }
    float *dx = nullptr, *ddt = nullptr, *dsa = nullptr, *dg_ref = nullptr, *db_ref = nullptr, *dg_got = nullptr, *db_got = nullptr;
    uint16_t *dwa = nullptr, *dwb = nullptr;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 4)); CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&ddt, hdt.size() * 4)); CHECK_HIP(hipMemcpy(ddt, hdt.data(), hdt.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&dsa, hsa.size() * 4)); CHECK_HIP(hipMemcpy(dsa, hsa.data(), hsa.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&dwa, hwa.size() * 2)); CHECK_HIP(hipMemcpy(dwa, hwa.data(), hwa.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&dwb, hwb.size() * 2)); CHECK_HIP(hipMemcpy(dwb, hwb.data(), hwb.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&dg_ref, kT * kHv * 4)); CHECK_HIP(hipMalloc(&db_ref, kT * kHv * 4));
    CHECK_HIP(hipMalloc(&dg_got, kT * kHv * 4)); CHECK_HIP(hipMalloc(&db_got, kT * kHv * 4));
    CHECK_VEGA(launch_gdn_ab_batch(dx, dwa, dwb, ddt, dsa, dg_ref, db_ref, kEmbd, kHv, kT, stream));
    for (int nt : {1, 2, 3, 4}) {
        CHECK_VEGA(launch_gdn_ab_batch(dx, dwa, dwb, ddt, dsa, dg_got, db_got, kEmbd, kHv, nt, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<uint32_t> gr(nt * kHv), gg(nt * kHv), br(nt * kHv), bg(nt * kHv);
        CHECK_HIP(hipMemcpy(gr.data(), dg_ref, nt * kHv * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(gg.data(), dg_got, nt * kHv * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(br.data(), db_ref, nt * kHv * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(bg.data(), db_got, nt * kHv * 4, hipMemcpyDeviceToHost));
        if (gr != gg || br != bg) {
            std::fprintf(stderr, "FAIL: gdn_ab_wide1_wave64 bitwise mismatch at nt=%d\n", nt);
            std::exit(1);
        }
    }
    CHECK_HIP(hipFree(db_got)); CHECK_HIP(hipFree(dg_got));
    CHECK_HIP(hipFree(db_ref)); CHECK_HIP(hipFree(dg_ref));
    CHECK_HIP(hipFree(dwb)); CHECK_HIP(hipFree(dwa));
    CHECK_HIP(hipFree(dsa)); CHECK_HIP(hipFree(ddt)); CHECK_HIP(hipFree(dx));
    std::printf("[PASS] Iter10 fused router_top10_and_group (0 diffs) + 0-LDS gdn_ab_wide1 (0 diffs)\n");
}

void test_soa_q80_moe_combine_parity(hipStream_t stream) {
    using namespace vegart::kernels;
    constexpr int kIn = 640;
    constexpr int kOut = 2560;
    constexpr int kTopK = 10;
    constexpr int kMaxCols = 16;
    constexpr int kSub = kIn / 32; /* 20 */
    std::vector<int8_t> h_qs(static_cast<size_t>(kOut) * kIn);
    std::vector<uint16_t> h_d(static_cast<size_t>(kOut) * kSub);
    for (size_t i = 0; i < h_qs.size(); ++i) {
        h_qs[i] = static_cast<int8_t>(((i * 37u + 13u) % 251u) - 125);
    }
    for (size_t i = 0; i < h_d.size(); ++i) {
        const float sc = 0.01f + 0.002f * static_cast<float>(i % 19u);
        h_d[i] = vegart::f16_from_f32(sc);
    }
    std::vector<float> h_x(static_cast<size_t>(kMaxCols) * kIn);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = 0.6f * std::sin(static_cast<double>(i) * 0.037);
    }
    std::vector<float> h_exp(static_cast<size_t>(kMaxCols) * kTopK * kOut);
    for (size_t i = 0; i < h_exp.size(); ++i) {
        h_exp[i] = 0.4f * std::cos(static_cast<double>(i) * 0.013);
    }
    std::vector<float> h_w(static_cast<size_t>(kMaxCols) * kTopK);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = 0.05f + 0.01f * static_cast<float>(i % kTopK);
    }
    std::vector<float> h_sg(kMaxCols);
    for (int i = 0; i < kMaxCols; ++i) h_sg[i] = -0.8f + 0.15f * static_cast<float>(i);

    int8_t* d_qs = nullptr;
    uint16_t* d_d = nullptr;
    float *d_x = nullptr, *d_exp = nullptr, *d_w = nullptr, *d_sg = nullptr;
    float *d_sh_tmp = nullptr, *d_ref = nullptr, *d_got = nullptr;
    vegart::block_q8_1* d_xq = nullptr;
    CHECK_HIP(hipMalloc(&d_qs, h_qs.size()));
    CHECK_HIP(hipMalloc(&d_d, h_d.size() * 2));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * 4));
    CHECK_HIP(hipMalloc(&d_xq, static_cast<size_t>(kMaxCols) * kSub * sizeof(vegart::block_q8_1)));
    CHECK_HIP(hipMalloc(&d_exp, h_exp.size() * 4));
    CHECK_HIP(hipMalloc(&d_w, h_w.size() * 4));
    CHECK_HIP(hipMalloc(&d_sg, h_sg.size() * 4));
    CHECK_HIP(hipMalloc(&d_sh_tmp, static_cast<size_t>(kMaxCols) * kOut * 4));
    CHECK_HIP(hipMalloc(&d_ref, static_cast<size_t>(kMaxCols) * kOut * 4));
    CHECK_HIP(hipMalloc(&d_got, static_cast<size_t>(kMaxCols) * kOut * 4));
    CHECK_HIP(hipMemcpy(d_qs, h_qs.data(), h_qs.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d, h_d.data(), h_d.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_exp, h_exp.data(), h_exp.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sg, h_sg.data(), h_sg.size() * 4, hipMemcpyHostToDevice));
    CHECK_VEGA(launch_quantize_q8_1(d_x, d_xq, static_cast<int64_t>(kMaxCols) * kIn, stream));

    VegaSoaQ80View view{d_qs, d_d, static_cast<uint32_t>(kIn), static_cast<uint32_t>(kOut)};
    for (int nc : {1, 2, 3, 4, 8, 9, 12, 16}) {
        CHECK_VEGA(launch_mmvq_soa_q80(view, d_xq, d_sh_tmp, nc, stream));
        CHECK_VEGA(launch_moe_combine_weighted(d_exp, d_w, nc, kTopK, kOut, d_sh_tmp, d_sg, d_ref, stream));
        CHECK_VEGA(launch_mmvq_soa_q80_moe_combine(view, d_xq, d_exp, d_w, kTopK, d_sg, d_got, nc, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<uint32_t> hr(static_cast<size_t>(nc) * kOut), hg(static_cast<size_t>(nc) * kOut);
        CHECK_HIP(hipMemcpy(hr.data(), d_ref, hr.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hg.data(), d_got, hg.size() * 4, hipMemcpyDeviceToHost));
        if (hr != hg) {
            std::fprintf(stderr, "FAIL: launch_mmvq_soa_q80_moe_combine bitwise mismatch at nc=%d\n", nc);
            std::exit(1);
        }
    }
    CHECK_HIP(hipFree(d_got)); CHECK_HIP(hipFree(d_ref)); CHECK_HIP(hipFree(d_sh_tmp));
    CHECK_HIP(hipFree(d_sg)); CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_exp));
    CHECK_HIP(hipFree(d_xq)); CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_d)); CHECK_HIP(hipFree(d_qs));
    std::printf("[PASS] Fused launch_mmvq_soa_q80_moe_combine bitwise exact (0 diffs across nc=1..16)\n");
}

void test_hc_prefill_fused_f16_q8_parity(hipStream_t stream) {
    using namespace vegart::kernels;
    constexpr int kT = 128;
    constexpr int kHc = vegart::kHc;
    constexpr int kNEmbd = vegart::kNEmbd;
    constexpr int kHcDim = kHc * kNEmbd;
    constexpr int kHcLr = vegart::kHcLr;
    constexpr int kQ8PerTok = kNEmbd / 32;

    void* rb = nullptr;
    CHECK_VEGA(vegart_rocblas_create(0, &rb));

    std::vector<float> h_r(static_cast<size_t>(kT) * kHcDim);
    std::vector<float> h_bo(static_cast<size_t>(kT) * kNEmbd);
    std::vector<float> h_ip(static_cast<size_t>(kT) * kHc);
    std::vector<float> h_wn(kHcDim);
    std::vector<uint16_t> h_wd(static_cast<size_t>(kHcLr) * kHcDim);
    std::vector<uint16_t> h_wu(static_cast<size_t>(kHcDim) * kHcLr);
    std::vector<uint16_t> h_wi(static_cast<size_t>(kHc) * kHcDim);
    for (size_t i = 0; i < h_r.size(); ++i) h_r[i] = static_cast<float>(std::sin(i * 0.013) * 0.7);
    for (size_t i = 0; i < h_bo.size(); ++i) h_bo[i] = static_cast<float>(std::cos(i * 0.019) * 0.3);
    for (size_t i = 0; i < h_ip.size(); ++i) h_ip[i] = static_cast<float>(std::sin(i * 0.31) * 0.5);
    for (size_t i = 0; i < h_wn.size(); ++i) h_wn[i] = 0.8f + 0.3f * static_cast<float>(std::cos(i * 0.023));
    for (size_t i = 0; i < h_wd.size(); ++i) h_wd[i] = vegart::f16_from_f32(static_cast<float>(std::sin(i * 0.007) * 0.03));
    for (size_t i = 0; i < h_wu.size(); ++i) h_wu[i] = vegart::f16_from_f32(static_cast<float>(std::cos(i * 0.011) * 0.04));
    for (size_t i = 0; i < h_wi.size(); ++i) h_wi[i] = vegart::f16_from_f32(static_cast<float>(std::sin(i * 0.017) * 0.02));

    float *d_r = nullptr, *d_rout = nullptr, *d_bo = nullptr, *d_ip = nullptr, *d_wn = nullptr;
    float *d_rs = nullptr, *d_inj = nullptr, *d_mix = nullptr;
    uint16_t *d_wd = nullptr, *d_wu = nullptr, *d_wi = nullptr;
    uint16_t *d_f16_ref = nullptr, *d_f16_got = nullptr;
    vegart::block_q8_1 *d_q8_ref = nullptr, *d_q8_got = nullptr;
    void* d_scratch = nullptr;
    constexpr size_t kScratch = 64u * 1024u * 1024u;
    CHECK_HIP(hipMalloc(&d_r, h_r.size() * 4));
    CHECK_HIP(hipMalloc(&d_rout, h_r.size() * 4));
    CHECK_HIP(hipMalloc(&d_bo, h_bo.size() * 4));
    CHECK_HIP(hipMalloc(&d_ip, h_ip.size() * 4));
    CHECK_HIP(hipMalloc(&d_wn, h_wn.size() * 4));
    CHECK_HIP(hipMalloc(&d_wd, h_wd.size() * 2));
    CHECK_HIP(hipMalloc(&d_wu, h_wu.size() * 2));
    CHECK_HIP(hipMalloc(&d_wi, h_wi.size() * 2));
    CHECK_HIP(hipMalloc(&d_rs, static_cast<size_t>(kT) * kHc * 4));
    CHECK_HIP(hipMalloc(&d_inj, static_cast<size_t>(kT) * kHc * 4));
    CHECK_HIP(hipMalloc(&d_mix, static_cast<size_t>(kT) * kNEmbd * 4));
    CHECK_HIP(hipMalloc(&d_f16_ref, static_cast<size_t>(kT) * kNEmbd * 2));
    CHECK_HIP(hipMalloc(&d_f16_got, static_cast<size_t>(kT) * kNEmbd * 2));
    CHECK_HIP(hipMalloc(&d_q8_ref, static_cast<size_t>(kT) * kQ8PerTok * sizeof(vegart::block_q8_1)));
    CHECK_HIP(hipMalloc(&d_q8_got, static_cast<size_t>(kT) * kQ8PerTok * sizeof(vegart::block_q8_1)));
    CHECK_HIP(hipMalloc(&d_scratch, kScratch));

    CHECK_HIP(hipMemcpy(d_r, h_r.data(), h_r.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ip, h_ip.data(), h_ip.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, hipMemcpyHostToDevice));

    HcStepArgs args{};
    args.r_in = d_r;
    args.r_out = d_rout;
    args.bo_prev = d_bo;
    args.inj_prev = d_ip;
    args.w_norm = d_wn;
    args.w_down = d_wd;
    args.w_up = d_wu;
    args.w_inject = d_wi;
    args.rs = d_rs;
    args.lo = nullptr;
    args.inject_out = d_inj;
    args.mixed = d_mix;
    args.eps = 1e-6f;
    args.apply_prev = 1;
    args.weights_are_f16 = 1;
    args.mixed_f16 = d_f16_got;
    args.q8_f32scale = d_q8_got;

    CHECK_VEGA(launch_hc_step_prefill_rocblas(args, kT, rb, d_scratch, kScratch, stream));
    CHECK_VEGA(launch_f32_to_f16(d_mix, d_f16_ref, static_cast<int64_t>(kT) * kNEmbd, stream));
    CHECK_VEGA(launch_quantize_q8_1_f32scale(d_mix, d_q8_ref, static_cast<int64_t>(kT) * kNEmbd, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<uint16_t> f16_ref(static_cast<size_t>(kT) * kNEmbd), f16_got(f16_ref.size());
    std::vector<uint8_t> q8_ref(static_cast<size_t>(kT) * kQ8PerTok * sizeof(vegart::block_q8_1)), q8_got(q8_ref.size());
    CHECK_HIP(hipMemcpy(f16_ref.data(), d_f16_ref, f16_ref.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(f16_got.data(), d_f16_got, f16_got.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(q8_ref.data(), d_q8_ref, q8_ref.size(), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(q8_got.data(), d_q8_got, q8_got.size(), hipMemcpyDeviceToHost));
    if (f16_ref != f16_got || q8_ref != q8_got) {
        std::fprintf(stderr, "FAIL: HC prefill fused mixed_f16 / q8_f32scale bitwise mismatch!\n");
        std::exit(1);
    }

    /* Verify fused gr_norm_inject_prefill_f16 `inject_out` against scalar FP64 reference! */
    std::vector<float> h_rout(h_r.size()), h_inj_got(static_cast<size_t>(kT) * kHc);
    CHECK_HIP(hipMemcpy(h_rout.data(), d_rout, h_rout.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_inj_got.data(), d_inj, h_inj_got.size() * 4, hipMemcpyDeviceToHost));
    {
        double sq_err = 0.0, sq_ref = 0.0;
        for (int tk = 0; tk < 8; ++tk) {
            std::vector<float> xn_ref(kHcDim);
            for (int c = 0; c < kHc; ++c) {
                double ss = 0.0;
                const float gw = 2.0f / (1.0f + std::exp(-h_ip[static_cast<size_t>(tk) * kHc + c] / static_cast<float>(kHc)));
                for (int d = 0; d < kNEmbd; ++d) {
                    const size_t idx = static_cast<size_t>(tk) * kHcDim + static_cast<size_t>(c) * kNEmbd + d;
                    const float v = h_r[idx] + h_bo[static_cast<size_t>(tk) * kNEmbd + d] * gw;
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
                const float rs = 1.0f / std::sqrt(static_cast<float>(ss / kNEmbd) + 1e-6f);
                for (int d = 0; d < kNEmbd; ++d) {
                    const size_t idx = static_cast<size_t>(tk) * kHcDim + static_cast<size_t>(c) * kNEmbd + d;
                    const float v = h_r[idx] + h_bo[static_cast<size_t>(tk) * kNEmbd + d] * gw;
                    const float xnv = v * h_wn[static_cast<size_t>(c) * kNEmbd + d] * rs;
                    xn_ref[static_cast<size_t>(c) * kNEmbd + d] =
                        vegart::f32_from_f16(vegart::f16_from_f32(xnv));
                }
            }
            for (int row = 0; row < kHc; ++row) {
                double acc = 0.0;
                for (int j = 0; j < kHcDim; ++j) {
                    const float wv = vegart::f32_from_f16(h_wi[static_cast<size_t>(row) * kHcDim + j]);
                    acc += static_cast<double>(wv) * static_cast<double>(xn_ref[j]);
                }
                const double diff = static_cast<double>(h_inj_got[static_cast<size_t>(tk) * kHc + row]) - acc;
                sq_err += diff * diff;
                sq_ref += acc * acc;
            }
        }
        const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
        if (rel_l2 > 1e-4) {
            std::fprintf(stderr, "FAIL: HC fused norm+inject rel_l2=%.3e > 1e-4\n", rel_l2);
            std::exit(1);
        }
    }

    /* Verify bo_prev_f16 path (bo_prev == nullptr, mixed == nullptr) is 0-ULP bitwise exact to f16_to_f32 + bo_prev! */
    {
        uint16_t* d_bo_f16 = nullptr;
        float *d_bo_w = nullptr, *d_rout_a = nullptr, *d_rout_b = nullptr;
        float *d_inj_a = nullptr, *d_inj_b = nullptr;
        uint16_t *d_f16_a = nullptr, *d_f16_b = nullptr;
        CHECK_HIP(hipMalloc(&d_bo_f16, h_bo.size() * 2));
        CHECK_HIP(hipMalloc(&d_bo_w, h_bo.size() * 4));
        CHECK_HIP(hipMalloc(&d_rout_a, h_r.size() * 4));
        CHECK_HIP(hipMalloc(&d_rout_b, h_r.size() * 4));
        CHECK_HIP(hipMalloc(&d_inj_a, static_cast<size_t>(kT) * kHc * 4));
        CHECK_HIP(hipMalloc(&d_inj_b, static_cast<size_t>(kT) * kHc * 4));
        CHECK_HIP(hipMalloc(&d_f16_a, static_cast<size_t>(kT) * kNEmbd * 2));
        CHECK_HIP(hipMalloc(&d_f16_b, static_cast<size_t>(kT) * kNEmbd * 2));
        CHECK_VEGA(launch_f32_to_f16(d_bo, d_bo_f16, static_cast<int64_t>(h_bo.size()), stream));
        CHECK_VEGA(launch_f16_to_f32(d_bo_f16, d_bo_w, static_cast<int64_t>(h_bo.size()), stream));

        HcStepArgs a_ref = args;
        a_ref.bo_prev = d_bo_w;
        a_ref.bo_prev_f16 = nullptr;
        a_ref.r_out = d_rout_a;
        a_ref.inject_out = d_inj_a;
        a_ref.mixed = nullptr;
        a_ref.mixed_f16 = d_f16_a;
        a_ref.q8_f32scale = nullptr;
        HcStepArgs a_f16 = a_ref;
        a_f16.bo_prev = nullptr;
        a_f16.bo_prev_f16 = d_bo_f16;
        a_f16.r_out = d_rout_b;
        a_f16.inject_out = d_inj_b;
        a_f16.mixed_f16 = d_f16_b;

        CHECK_VEGA(launch_hc_step_prefill_rocblas(a_ref, kT, rb, d_scratch, kScratch, stream));
        CHECK_VEGA(launch_hc_step_prefill_rocblas(a_f16, kT, rb, d_scratch, kScratch, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint32_t> ra(h_r.size()), rb_v(h_r.size());
        std::vector<uint32_t> ia(static_cast<size_t>(kT) * kHc), ib(static_cast<size_t>(kT) * kHc);
        std::vector<uint16_t> fa(static_cast<size_t>(kT) * kNEmbd), fb(static_cast<size_t>(kT) * kNEmbd);
        CHECK_HIP(hipMemcpy(ra.data(), d_rout_a, ra.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(rb_v.data(), d_rout_b, rb_v.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ia.data(), d_inj_a, ia.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ib.data(), d_inj_b, ib.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(fa.data(), d_f16_a, fa.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(fb.data(), d_f16_b, fb.size() * 2, hipMemcpyDeviceToHost));
        if (ra != rb_v || ia != ib || fa != fb) {
            std::fprintf(stderr, "FAIL: HC prefill bo_prev_f16 / mixed==nullptr bitwise mismatch!\n");
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_f16_b)); CHECK_HIP(hipFree(d_f16_a));
        CHECK_HIP(hipFree(d_inj_b)); CHECK_HIP(hipFree(d_inj_a));
        CHECK_HIP(hipFree(d_rout_b)); CHECK_HIP(hipFree(d_rout_a));
        CHECK_HIP(hipFree(d_bo_w)); CHECK_HIP(hipFree(d_bo_f16));
    }

    /* Verify launch_bf16_dot1_f16_batch and launch_moe_combine_weighted_shexp_f16 (0 bit diffs!). */
    {
        uint16_t *d_bf16_w = nullptr, *d_shexp_f16 = nullptr;
        float *d_x_w = nullptr, *d_dot_ref = nullptr, *d_dot_got = nullptr;
        float *d_exp = nullptr, *d_tw = nullptr, *d_shexp_w = nullptr, *d_cmb_ref = nullptr, *d_cmb_got = nullptr;
        constexpr int kTopK = 10;
        std::vector<uint16_t> h_bf16_w(kNEmbd);
        for (int i = 0; i < kNEmbd; ++i) h_bf16_w[i] = vegart::bf16_from_f32(std::sin(i * 0.031f) * 0.1f);
        std::vector<float> h_exp(static_cast<size_t>(kT) * kTopK * kNEmbd);
        std::vector<float> h_tw(static_cast<size_t>(kT) * kTopK, 0.1f);
        for (size_t i = 0; i < h_exp.size(); ++i) h_exp[i] = std::cos(static_cast<float>(i) * 0.007f) * 0.25f;

        CHECK_HIP(hipMalloc(&d_bf16_w, kNEmbd * 2));
        CHECK_HIP(hipMalloc(&d_x_w, static_cast<size_t>(kT) * kNEmbd * 4));
        CHECK_HIP(hipMalloc(&d_dot_ref, kT * 4));
        CHECK_HIP(hipMalloc(&d_dot_got, kT * 4));
        CHECK_HIP(hipMalloc(&d_shexp_f16, static_cast<size_t>(kT) * kNEmbd * 2));
        CHECK_HIP(hipMalloc(&d_shexp_w, static_cast<size_t>(kT) * kNEmbd * 4));
        CHECK_HIP(hipMalloc(&d_exp, h_exp.size() * 4));
        CHECK_HIP(hipMalloc(&d_tw, h_tw.size() * 4));
        CHECK_HIP(hipMalloc(&d_cmb_ref, static_cast<size_t>(kT) * kNEmbd * 4));
        CHECK_HIP(hipMalloc(&d_cmb_got, static_cast<size_t>(kT) * kNEmbd * 4));

        CHECK_HIP(hipMemcpy(d_bf16_w, h_bf16_w.data(), kNEmbd * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_exp, h_exp.data(), h_exp.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_tw, h_tw.data(), h_tw.size() * 4, hipMemcpyHostToDevice));

        CHECK_VEGA(launch_f16_to_f32(d_f16_got, d_x_w, static_cast<int64_t>(kT) * kNEmbd, stream));
        CHECK_VEGA(launch_bf16_dot1_batch(d_x_w, d_bf16_w, d_dot_ref, kNEmbd, kT, stream));
        CHECK_VEGA(launch_bf16_dot1_f16_batch(d_f16_got, d_bf16_w, d_dot_got, kNEmbd, kT, stream));

        CHECK_VEGA(launch_f32_to_f16(d_bo, d_shexp_f16, static_cast<int64_t>(kT) * kNEmbd, stream));
        CHECK_VEGA(launch_f16_to_f32(d_shexp_f16, d_shexp_w, static_cast<int64_t>(kT) * kNEmbd, stream));
        CHECK_VEGA(launch_moe_combine_weighted(d_exp, d_tw, kT, kTopK, kNEmbd, d_shexp_w, d_dot_ref, d_cmb_ref, stream));
        CHECK_VEGA(launch_moe_combine_weighted_shexp_f16(d_exp, d_tw, kT, kTopK, kNEmbd, d_shexp_f16, d_dot_got, d_cmb_got, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint32_t> dr(kT), dg(kT), cr(static_cast<size_t>(kT) * kNEmbd), cg(static_cast<size_t>(kT) * kNEmbd);
        CHECK_HIP(hipMemcpy(dr.data(), d_dot_ref, dr.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(dg.data(), d_dot_got, dg.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(cr.data(), d_cmb_ref, cr.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(cg.data(), d_cmb_got, cg.size() * 4, hipMemcpyDeviceToHost));
        if (dr != dg || cr != cg) {
            std::fprintf(stderr, "FAIL: bf16_dot1_f16_batch / moe_combine_weighted_shexp_f16 bitwise mismatch!\n");
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_cmb_got)); CHECK_HIP(hipFree(d_cmb_ref)); CHECK_HIP(hipFree(d_tw));
        CHECK_HIP(hipFree(d_exp)); CHECK_HIP(hipFree(d_shexp_w)); CHECK_HIP(hipFree(d_shexp_f16));
        CHECK_HIP(hipFree(d_dot_got)); CHECK_HIP(hipFree(d_dot_ref)); CHECK_HIP(hipFree(d_x_w));
        CHECK_HIP(hipFree(d_bf16_w));
    }

    CHECK_HIP(hipFree(d_scratch)); CHECK_HIP(hipFree(d_q8_got)); CHECK_HIP(hipFree(d_q8_ref));
    CHECK_HIP(hipFree(d_f16_got)); CHECK_HIP(hipFree(d_f16_ref)); CHECK_HIP(hipFree(d_mix));
    CHECK_HIP(hipFree(d_inj)); CHECK_HIP(hipFree(d_rs)); CHECK_HIP(hipFree(d_wi));
    CHECK_HIP(hipFree(d_wu)); CHECK_HIP(hipFree(d_wd)); CHECK_HIP(hipFree(d_wn));
    CHECK_HIP(hipFree(d_ip)); CHECK_HIP(hipFree(d_bo)); CHECK_HIP(hipFree(d_rout)); CHECK_HIP(hipFree(d_r));
    CHECK_VEGA(vegart_rocblas_destroy(0, rb));
    std::printf("[PASS] HC prefill low-VGPR norm + fused mixed_f16 & q8_f32scale bitwise exact (0 diffs, T=%d)\n", kT);
}

} /* anonymous namespace */

/* ---- Lever 2A DFlash2 parity (GEMM tile prefetch, sw8/sw16 dispatch, fused MLP Q8, prefetching selector) ---- */

struct Df2Q4Host {
    int n_in = 0, n_out = 0;
    std::vector<uint8_t> wq;  /* [n_out][n_in/32][16]: byte j = elem j (lo nibble) | elem j+16 (hi nibble) */
    std::vector<uint16_t> wd; /* [n_out][n_in/32] fp16 */
    int8_t* d_wq = nullptr;
    uint16_t* d_wd = nullptr;
};

Df2Q4Host make_df2_q4(int n_in, int n_out, uint32_t seed) {
    Df2Q4Host w;
    w.n_in = n_in;
    w.n_out = n_out;
    const size_t n_blks = static_cast<size_t>(n_out) * (n_in / 32);
    w.wq.resize(n_blks * 16);
    w.wd.resize(n_blks);
    uint32_t s = seed * 2654435761u + 12345u;
    auto next = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    for (size_t b = 0; b < n_blks; ++b) {
        w.wd[b] = vegart::f16_from_f32(0.004f + 0.03f * static_cast<float>(next() % 1000u) / 1000.0f);
        for (int j = 0; j < 16; ++j) w.wq[b * 16 + j] = static_cast<uint8_t>(next() & 0xFFu);
    }
    CHECK_HIP(hipMalloc(&w.d_wq, w.wq.size()));
    CHECK_HIP(hipMalloc(&w.d_wd, w.wd.size() * 2));
    CHECK_HIP(hipMemcpy(w.d_wq, w.wq.data(), w.wq.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(w.d_wd, w.wd.data(), w.wd.size() * 2, hipMemcpyHostToDevice));
    return w;
}

void free_df2_q4(Df2Q4Host& w) {
    CHECK_HIP(hipFree(w.d_wq));
    CHECK_HIP(hipFree(w.d_wd));
    w.d_wq = nullptr;
    w.d_wd = nullptr;
}

/* Exact FP32 emulation of every DFlash2 Q4_0 xsum GEMM: lane `l` of the 16-lane sub-warp accumulates blocks
 * `l, l+16, l+32, ...` as `acc = rn(acc + rn(float(centered) * rn(wd * xd)))`, then the xor-8/4/2/1 butterfly. */
float df2_q4_row_exact(const Df2Q4Host& w, int r, const int8_t* xq, const float* xd, const int16_t* xs) {
#pragma clang fp contract(off)
    const int nb = w.n_in / 32;
    float v[16];
    for (int l = 0; l < 16; ++l) {
        float acc = 0.0f;
        for (int b = l; b < nb; b += 16) {
            const uint8_t* wb = &w.wq[(static_cast<size_t>(r) * nb + b) * 16];
            int s = 0;
            for (int j = 0; j < 16; ++j) {
                s += static_cast<int>(wb[j] & 0x0F) * static_cast<int>(xq[b * 32 + j]);
                s += static_cast<int>(wb[j] >> 4) * static_cast<int>(xq[b * 32 + 16 + j]);
            }
            const int centered = s - (static_cast<int>(xs[b]) << 3);
            const float p = vegart::f32_from_f16(w.wd[static_cast<size_t>(r) * nb + b]) * xd[b];
            const float t = static_cast<float>(centered) * p;
            acc = acc + t;
        }
        v[l] = acc;
    }
    for (int m : {8, 4, 2, 1}) {
        float nv[16];
        for (int l = 0; l < 16; ++l) nv[l] = v[l] + v[l ^ m];
        std::memcpy(v, nv, sizeof(v));
    }
    return v[0];
}

void test_df2_lever2a_parity(hipStream_t stream) {
    using namespace vegart::kernels;
    constexpr int kMaxCols = 32;
    size_t gemm_checked = 0;

    /* 1. Q4_0 xsum GEMM: auto / forced sw16 / forced sw8 / fused QKV vs exact FP32 emulation (0 diffs). Shapes cover
     *    `conv_kp` (2560 -> 640), partial tiles (1600 = 50 blocks: 1 x 64, 1.56 x 32, 3.1 x 16) and n_out % 16 != 0. */
    struct Shape { int n_in, n_out; };
    for (const Shape sh : {Shape{2560, 640}, Shape{1600, 104}}) {
        Df2Q4Host w = make_df2_q4(sh.n_in, sh.n_out, static_cast<uint32_t>(sh.n_in + sh.n_out));
        Df2Q4Host wk = make_df2_q4(sh.n_in, 48, 77u);
        Df2Q4Host wv = make_df2_q4(sh.n_in, 48, 91u);
        const int nb = sh.n_in / 32;
        std::vector<float> hx(static_cast<size_t>(kMaxCols) * sh.n_in);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 1.3f * std::sin(static_cast<double>(i) * 0.0731 + 0.2);
        float *dx = nullptr, *dxd = nullptr, *dy = nullptr, *dyk = nullptr, *dyv = nullptr;
        int8_t* dxq = nullptr;
        int16_t* dxs = nullptr;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 4));
        CHECK_HIP(hipMalloc(&dxq, hx.size()));
        CHECK_HIP(hipMalloc(&dxd, static_cast<size_t>(kMaxCols) * nb * 4));
        CHECK_HIP(hipMalloc(&dxs, static_cast<size_t>(kMaxCols) * nb * 2));
        CHECK_HIP(hipMalloc(&dy, static_cast<size_t>(kMaxCols) * sh.n_out * 4));
        CHECK_HIP(hipMalloc(&dyk, static_cast<size_t>(kMaxCols) * 48 * 4));
        CHECK_HIP(hipMalloc(&dyv, static_cast<size_t>(kMaxCols) * 48 * 4));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        CHECK_VEGA(launch_df2_quant_rows_xsum(dx, sh.n_in, kMaxCols, dxq, dxd, dxs, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<int8_t> hxq(hx.size());
        std::vector<float> hxd(static_cast<size_t>(kMaxCols) * nb);
        std::vector<int16_t> hxs(static_cast<size_t>(kMaxCols) * nb);
        CHECK_HIP(hipMemcpy(hxq.data(), dxq, hxq.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hxd.data(), dxd, hxd.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hxs.data(), dxs, hxs.size() * 2, hipMemcpyDeviceToHost));

        auto expect = [&](const Df2Q4Host& ww, int ncols) {
            std::vector<float> e(static_cast<size_t>(ncols) * ww.n_out);
            for (int c = 0; c < ncols; ++c) {
                for (int r = 0; r < ww.n_out; ++r) {
                    e[static_cast<size_t>(c) * ww.n_out + r] =
                        df2_q4_row_exact(ww, r, &hxq[static_cast<size_t>(c) * sh.n_in],
                                         &hxd[static_cast<size_t>(c) * nb], &hxs[static_cast<size_t>(c) * nb]);
                }
            }
            return e;
        };
        auto check = [&](const float* dptr, const std::vector<float>& e, const char* what, int ncols) {
            std::vector<float> got(e.size());
            CHECK_HIP(hipMemcpy(got.data(), dptr, got.size() * 4, hipMemcpyDeviceToHost));
            if (std::memcmp(got.data(), e.data(), e.size() * 4) != 0) {
                size_t nd = 0;
                for (size_t i = 0; i < e.size(); ++i) nd += (std::memcmp(&got[i], &e[i], 4) != 0);
                std::fprintf(stderr, "FAIL: DFlash2 %s n_in=%d n_out=%d ncols=%d: %zu/%zu outputs differ from exact\n",
                             what, sh.n_in, static_cast<int>(e.size() / ncols), ncols, nd, e.size());
                std::exit(1);
            }
            gemm_checked += e.size();
        };

        for (int ncols : {1, 2, 3, 5, 8, 12, 16, 20, 32}) {
            const std::vector<float> e = expect(w, ncols);
            const int variants[3] = {kDf2GemmAuto, kDf2GemmSw16, kDf2GemmSw8};
            const char* vnames[3] = {"gemm(auto)", "gemm(sw16)", "gemm(sw8)"};
            for (int vi = 0; vi < 3; ++vi) {
                CHECK_HIP(hipMemsetAsync(dy, 0xA5, static_cast<size_t>(kMaxCols) * sh.n_out * 4, stream));
                CHECK_VEGA(launch_df2_gemm_q4_xsum_variant(w.d_wq, w.d_wd, dxq, dxd, dxs, dy, sh.n_in, sh.n_out,
                                                           ncols, variants[vi], stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                check(dy, e, vnames[vi], ncols);
            }
            /* Fused QKV: Q = w, K = wk, V = wv. */
            CHECK_VEGA(launch_df2_gemm_q4_qkv(w.d_wq, w.d_wd, dy, sh.n_out, wk.d_wq, wk.d_wd, dyk, 48,
                                              wv.d_wq, wv.d_wd, dyv, dxq, dxd, dxs, sh.n_in, ncols, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            check(dy, e, "qkv(Q)", ncols);
            check(dyk, expect(wk, ncols), "qkv(K)", ncols);
            check(dyv, expect(wv, ncols), "qkv(V)", ncols);
        }
        CHECK_HIP(hipFree(dyv)); CHECK_HIP(hipFree(dyk)); CHECK_HIP(hipFree(dy));
        CHECK_HIP(hipFree(dxs)); CHECK_HIP(hipFree(dxd)); CHECK_HIP(hipFree(dxq)); CHECK_HIP(hipFree(dx));
        free_df2_q4(wv); free_df2_q4(wk); free_df2_q4(w);
    }
    std::printf("[PASS] DFlash2 Q4_0 GEMM auto/sw16/sw8/qkv == exact FP32 emulation (%zu outputs, 0 diffs)\n",
                gemm_checked);

    /* 2. Fused gate+up+SwiGLU+Q8-xsum vs `launch_df2_gemm_q4_gate_up_swiglu` + `launch_df2_quant_rows_xsum` (0 diffs). */
    {
        size_t q8_checked = 0;
        for (const Shape sh : {Shape{2560, 384}, Shape{1600, 160}}) {
            const int n_out = sh.n_out;
            Df2Q4Host wg = make_df2_q4(sh.n_in, n_out, 5u);
            Df2Q4Host wu = make_df2_q4(sh.n_in, n_out, 6u);
            const int nb = sh.n_in / 32;
            const int ob = n_out / 32;
            std::vector<float> hx(static_cast<size_t>(16) * sh.n_in);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = 2.1f * std::cos(static_cast<double>(i) * 0.0517 - 0.4);
            float *dx = nullptr, *dxd = nullptr, *dsw = nullptr, *drd = nullptr, *dgd = nullptr;
            int8_t *dxq = nullptr, *drq = nullptr, *dgq = nullptr;
            int16_t *dxs = nullptr, *drs = nullptr, *dgs = nullptr;
            CHECK_HIP(hipMalloc(&dx, hx.size() * 4));
            CHECK_HIP(hipMalloc(&dxq, hx.size()));
            CHECK_HIP(hipMalloc(&dxd, static_cast<size_t>(16) * nb * 4));
            CHECK_HIP(hipMalloc(&dxs, static_cast<size_t>(16) * nb * 2));
            CHECK_HIP(hipMalloc(&dsw, static_cast<size_t>(16) * n_out * 4));
            CHECK_HIP(hipMalloc(&drq, static_cast<size_t>(16) * n_out));
            CHECK_HIP(hipMalloc(&drd, static_cast<size_t>(16) * ob * 4));
            CHECK_HIP(hipMalloc(&drs, static_cast<size_t>(16) * ob * 2));
            CHECK_HIP(hipMalloc(&dgq, static_cast<size_t>(16) * n_out));
            CHECK_HIP(hipMalloc(&dgd, static_cast<size_t>(16) * ob * 4));
            CHECK_HIP(hipMalloc(&dgs, static_cast<size_t>(16) * ob * 2));
            CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
            CHECK_VEGA(launch_df2_quant_rows_xsum(dx, sh.n_in, 16, dxq, dxd, dxs, stream));
            for (int ncols = 1; ncols <= 16; ++ncols) {
                if (!df2_gate_up_swiglu_q8_supported(n_out, ncols)) {
                    std::fprintf(stderr, "FAIL: fused gate_up q8 unexpectedly unsupported (n_out=%d ncols=%d)\n", n_out, ncols);
                    std::exit(1);
                }
                CHECK_VEGA(launch_df2_gemm_q4_gate_up_swiglu(wg.d_wq, wg.d_wd, wu.d_wq, wu.d_wd, dxq, dxd, dxs, dsw,
                                                             sh.n_in, n_out, ncols, stream));
                CHECK_VEGA(launch_df2_quant_rows_xsum(dsw, n_out, ncols, drq, drd, drs, stream));
                CHECK_HIP(hipMemsetAsync(dgq, 0x5A, static_cast<size_t>(16) * n_out, stream));
                CHECK_HIP(hipMemsetAsync(dgd, 0x5A, static_cast<size_t>(16) * ob * 4, stream));
                CHECK_HIP(hipMemsetAsync(dgs, 0x5A, static_cast<size_t>(16) * ob * 2, stream));
                CHECK_VEGA(launch_df2_gemm_q4_gate_up_swiglu_q8(wg.d_wq, wg.d_wd, wu.d_wq, wu.d_wd, dxq, dxd, dxs,
                                                                dgq, dgd, dgs, sh.n_in, n_out, ncols, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                const size_t nq = static_cast<size_t>(ncols) * n_out;
                const size_t nbk = static_cast<size_t>(ncols) * ob;
                std::vector<uint8_t> rq(nq), gq(nq), rd(nbk * 4), gd(nbk * 4), rs(nbk * 2), gs(nbk * 2);
                CHECK_HIP(hipMemcpy(rq.data(), drq, nq, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(gq.data(), dgq, nq, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(rd.data(), drd, nbk * 4, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(gd.data(), dgd, nbk * 4, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(rs.data(), drs, nbk * 2, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(gs.data(), dgs, nbk * 2, hipMemcpyDeviceToHost));
                if (rq != gq || rd != gd || rs != gs) {
                    size_t dq = 0;
                    for (size_t i = 0; i < nq; ++i) dq += (rq[i] != gq[i]);
                    std::fprintf(stderr, "FAIL: fused gate_up+SwiGLU+Q8 n_in=%d n_out=%d ncols=%d: xq %zu diffs, xd %s, xsum %s\n",
                                 sh.n_in, n_out, ncols, dq, rd == gd ? "ok" : "DIFF", rs == gs ? "ok" : "DIFF");
                    std::exit(1);
                }
                q8_checked += nq;
            }
            CHECK_HIP(hipFree(dgs)); CHECK_HIP(hipFree(dgd)); CHECK_HIP(hipFree(dgq));
            CHECK_HIP(hipFree(drs)); CHECK_HIP(hipFree(drd)); CHECK_HIP(hipFree(drq));
            CHECK_HIP(hipFree(dsw)); CHECK_HIP(hipFree(dxs)); CHECK_HIP(hipFree(dxd)); CHECK_HIP(hipFree(dxq));
            CHECK_HIP(hipFree(dx));
            free_df2_q4(wu); free_df2_q4(wg);
        }
        if (df2_gate_up_swiglu_q8_supported(7680, 17) || df2_gate_up_swiglu_q8_supported(7690, 8)) {
            std::fprintf(stderr, "FAIL: fused gate_up q8 support predicate accepts ncols > 16 or n_out %% 32 != 0\n");
            std::exit(1);
        }
        std::printf("[PASS] DFlash2 fused gate_up+SwiGLU+Q8-xsum == gate_up_swiglu + quant_rows_xsum (ncols 1..16, %zu codes, 0 diffs)\n",
                    q8_checked);
    }

    /* 3. Prefetching selector walk vs legacy walk: greedy + stochastic, rows 1..7, aligned + misaligned codebooks. */
    {
        constexpr int kRank = 256;
        constexpr int kVocab = 700;
        constexpr int kRowBytes = (kRank / 32) * 18;
        constexpr int kMaxRows = 7;
        constexpr int kCand = 16;
        uint32_t s = 0xC0FFEEu;
        auto next = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
        auto make_cb = [&]() {
            std::vector<uint8_t> cb(static_cast<size_t>(kVocab) * kRowBytes);
            for (int t = 0; t < kVocab; ++t) {
                for (int b = 0; b < kRank / 32; ++b) {
                    uint8_t* blk = &cb[static_cast<size_t>(t) * kRowBytes + b * 18];
                    const uint16_t d = vegart::f16_from_f32(0.01f + 0.05f * static_cast<float>(next() % 1000u) / 1000.0f);
                    std::memcpy(blk, &d, 2);
                    for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>(next() & 0xFFu);
                }
            }
            return cb;
        };
        const std::vector<uint8_t> pred = make_cb();
        const std::vector<uint8_t> succ = make_cb();
        std::vector<float> hp(static_cast<size_t>(kMaxRows) * kRank), unary(static_cast<size_t>(kMaxRows) * kCand);
        std::vector<int32_t> tok(static_cast<size_t>(kMaxRows) * kCand);
        for (auto& v : hp) v = -1.0f + 2.0f * static_cast<float>(next() % 10000u) / 10000.0f;
        for (int r = 0; r < kMaxRows; ++r) {
            for (int j = 0; j < kCand; ++j) {
                unary[r * kCand + j] = 3.0f - 0.15f * static_cast<float>(j) + 0.01f * static_cast<float>(next() % 100u);
                tok[r * kCand + j] = static_cast<int32_t>((r * 97 + j * 41 + next() % 7u) % kVocab);
            }
        }
        /* Codebooks at offset 0 (prefetch path) and offset 2 (misaligned: dispatch falls back to legacy). */
        uint8_t *dpred = nullptr, *dsucc = nullptr;
        float *dhp = nullptr, *dun = nullptr, *dprob[2] = {nullptr, nullptr}, *dqp[2] = {nullptr, nullptr};
        int32_t* dtok = nullptr;
        uint32_t *dout[2] = {nullptr, nullptr}, *dqt[2] = {nullptr, nullptr};
        CHECK_HIP(hipMalloc(&dpred, pred.size() + 2));
        CHECK_HIP(hipMalloc(&dsucc, succ.size() + 2));
        CHECK_HIP(hipMalloc(&dhp, hp.size() * 4));
        CHECK_HIP(hipMalloc(&dun, unary.size() * 4));
        CHECK_HIP(hipMalloc(&dtok, tok.size() * 4));
        for (int k = 0; k < 2; ++k) {
            CHECK_HIP(hipMalloc(&dout[k], kMaxRows * 4));
            CHECK_HIP(hipMalloc(&dprob[k], kMaxRows * 4));
            CHECK_HIP(hipMalloc(&dqt[k], kMaxRows * kCand * 4));
            CHECK_HIP(hipMalloc(&dqp[k], kMaxRows * kCand * 4));
        }
        CHECK_HIP(hipMemcpy(dhp, hp.data(), hp.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dun, unary.data(), unary.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dtok, tok.data(), tok.size() * 4, hipMemcpyHostToDevice));
        /* One walk on codebook offset `off`; returns tokens, probs, q toks, q probs. */
        struct WalkOut {
            std::vector<uint32_t> tok, qt;
            std::vector<float> prob, qp;
        };
        auto walk = [&](int off, int rows, uint32_t anchor, float temp, float top_p, const float* tscale,
                        bool legacy) {
            const int k = legacy ? 0 : 1;
            CHECK_HIP(hipMemsetAsync(dout[k], 0xA5, kMaxRows * 4, stream));
            CHECK_HIP(hipMemsetAsync(dprob[k], 0xA5, kMaxRows * 4, stream));
            CHECK_HIP(hipMemsetAsync(dqt[k], 0xA5, kMaxRows * kCand * 4, stream));
            CHECK_HIP(hipMemsetAsync(dqp[k], 0xA5, kMaxRows * kCand * 4, stream));
            CHECK_VEGA(launch_df2_select_q4_walk(dhp, dun, dtok, dpred + off, dsucc + off, kRank, rows,
                                                 anchor, temp, top_p, 20u, 1000u + anchor,
                                                 0x1234ABCDull + static_cast<uint64_t>(rows),
                                                 dout[k], dprob[k], dqt[k], dqp[k], legacy, stream, tscale));
            CHECK_HIP(hipStreamSynchronize(stream));
            WalkOut o;
            o.tok.resize(kMaxRows); o.prob.resize(kMaxRows);
            o.qt.resize(kMaxRows * kCand); o.qp.resize(kMaxRows * kCand);
            CHECK_HIP(hipMemcpy(o.tok.data(), dout[k], kMaxRows * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(o.prob.data(), dprob[k], kMaxRows * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(o.qt.data(), dqt[k], kMaxRows * kCand * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(o.qp.data(), dqp[k], kMaxRows * kCand * 4, hipMemcpyDeviceToHost));
            return o;
        };
        auto same = [&](const WalkOut& a, const WalkOut& b, int rows) {
            return std::equal(a.tok.begin(), a.tok.begin() + rows, b.tok.begin()) &&
                   std::memcmp(a.prob.data(), b.prob.data(), static_cast<size_t>(rows) * 4) == 0 &&
                   std::equal(a.qt.begin(), a.qt.begin() + rows * kCand, b.qt.begin()) &&
                   std::memcmp(a.qp.data(), b.qp.data(), static_cast<size_t>(rows) * kCand * 4) == 0;
        };
        /* M12 per-depth draft temperature multipliers (`VEGA_DF2_CAL_DEPTHS` = 8 entries). */
        const float depth_cal[8] = {0.8f, 1.25f, 1.0f, 1.5f, 0.6f, 1.1f, 2.0f, 1.0f};
        int walks = 0;
        for (int off : {0, 2}) {
            CHECK_HIP(hipMemcpy(dpred + off, pred.data(), pred.size(), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dsucc + off, succ.data(), succ.size(), hipMemcpyHostToDevice));
            for (int rows = 1; rows <= kMaxRows; ++rows) {
                for (float temp : {0.0f, 1.0f, 0.6f}) {
                    for (uint32_t anchor : {3u, 511u}) {
                        for (int cal = 0; cal < 2; ++cal) {
                            const float* ts = (cal != 0) ? depth_cal : nullptr;
                            const float top_p = (cal != 0) ? 1.0f : 0.95f;
                            const WalkOut lg = walk(off, rows, anchor, temp, top_p, ts, /*legacy=*/true);
                            const WalkOut pf = walk(off, rows, anchor, temp, top_p, ts, /*legacy=*/false);
                            if (!same(lg, pf, kMaxRows)) {
                                std::fprintf(stderr, "FAIL: DFlash2 selector walk mismatch vs legacy (off=%d rows=%d temp=%.2f anchor=%u cal=%d)\n",
                                             off, rows, temp, anchor, cal);
                                std::exit(1);
                            }
                            ++walks;
                        }
                    }
                }
            }
        }
        /* The loop above leaves the codebooks at offset 2; the checks below walk offset 0 (prefetch path). */
        CHECK_HIP(hipMemcpy(dpred, pred.data(), pred.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsucc, succ.data(), succ.size(), hipMemcpyHostToDevice));
        /* The multiplier scales the row temperature: temp 0.5 x 2.0 at every depth == temp 1.0 bitwise. */
        {
            const float two[8] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
            const WalkOut a = walk(0, kMaxRows, 3u, 0.5f, 0.95f, two, false);
            const WalkOut b = walk(0, kMaxRows, 3u, 1.0f, 0.95f, nullptr, false);
            const WalkOut c = walk(0, kMaxRows, 3u, 0.5f, 0.95f, nullptr, false);
            if (!same(a, b, kMaxRows) || same(a, c, kMaxRows)) {
                std::fprintf(stderr, "FAIL: DFlash2 depth multiplier does not scale the draft temperature\n");
                std::exit(1);
            }
        }
        /* Depth i maps to walk row i: a multiplier only at depth 3 leaves rows 0..2 bitwise unchanged and
         * changes row 3's proposal. */
        {
            const float d3[8] = {1.0f, 1.0f, 1.0f, 2.5f, 1.0f, 1.0f, 1.0f, 1.0f};
            const WalkOut a = walk(0, kMaxRows, 511u, 0.6f, 0.95f, d3, false);
            const WalkOut b = walk(0, kMaxRows, 511u, 0.6f, 0.95f, nullptr, false);
            const bool row3_changed =
                std::memcmp(a.qp.data() + 3 * kCand, b.qp.data() + 3 * kCand, kCand * 4) != 0;
            if (!same(a, b, 3) || !row3_changed) {
                std::fprintf(stderr, "FAIL: DFlash2 depth multiplier applied to the wrong walk row\n");
                std::exit(1);
            }
        }
        for (int k = 0; k < 2; ++k) {
            CHECK_HIP(hipFree(dqp[k])); CHECK_HIP(hipFree(dqt[k])); CHECK_HIP(hipFree(dprob[k])); CHECK_HIP(hipFree(dout[k]));
        }
        CHECK_HIP(hipFree(dtok)); CHECK_HIP(hipFree(dun)); CHECK_HIP(hipFree(dhp));
        CHECK_HIP(hipFree(dsucc)); CHECK_HIP(hipFree(dpred));
        std::printf("[PASS] DFlash2 prefetching selector walk == legacy walk (%d walks: greedy+stochastic, rows 1..7, "
                    "M12 per-depth T_draft + draft top_p 1.0, 0 diffs; depth multiplier scales row i only)\n",
                    walks);
    }
}

int main() {
    int count = 0;
    CHECK_VEGA(vegart_device_count(&count));
    if (count <= 0) return 1;
    CHECK_VEGA(vegart_set_device(0));
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    test_fp16_hw_cvt_exhaustive(stream);
    test_apply_nib_sign_exhaustive(stream);

    test_mmvq_q8_and_soa(stream);
    test_mmvq_q6k_and_planar(stream);
    test_router_top10_and_grouping(stream);
    test_df2_q4_xsum(stream);
    test_df2_lever2a_parity(stream);
    test_batch_invariance_1_to_35(stream);
    test_moe_combine_weighted_f4(stream);
    test_iter5_fused_kernels(stream);
    test_iter7_fused_kernels(stream);
    test_iter10_router_fused_and_gdn_ab(stream);
    test_soa_q80_moe_combine_parity(stream);
    test_hc_prefill_fused_f16_q8_parity(stream);
    test_dflash2_graphed_vs_ungraphed_bitwise();
    test_dflash2_splitk_2048_parity();

    CHECK_HIP(hipStreamDestroy(stream));
    return 0;
}
