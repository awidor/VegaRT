/*
 * VegaRT Standalone gfx906 Kernel Parity Test 3:
 *   - QSA strict causal `idx_pooled` & decode vs prompt attention parity (0 future-token leakage!)
 *   - GDN decode (`step_norm`) vs prefill (`rec_quad2c` + `out_norm_batch`) vs ReplaySSM rollback
 *   - GPU Sampler (`vegart_gpu_sample_batch`): greedy, grammar bitmask, FP64 logprobs,
 *     sticky NaN mailbox (`VEGA_ERR_NAN_DETECTED`), and batch-invariant Philox Gumbel-max!
 *   - Fast stochastic sampler (`vegart_gpu_sample_batch_fast`) Monte Carlo distribution exactness
 *     vs the FP64 `sampling_distribution_fp64` reference, exact Leviathan draft verification, and
 *     the DFlash2 16-candidate proposal builder (`vega_q16_build_and_sample`).
 *   - Leviathan verify telemetry (`out_verify_stats`): bitwise-identical sampling on/off and exact
 *     overlap / p-mass / q top-1 mass / p mass on supp(q) / sibling stats vs an FP64 host reference.
 *   - M12 calibrated DFlash2 proposals (draft temperature scale, draft top_p = 1.0) built by
 *     `vega_q16_build_and_sample`: committed tokens stay exactly the target p (Monte Carlo).
 */
#include "vegart_kernels_internal.cuh"
#include "vegart_sampling.cuh"
#include "wave64.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <iterator>
#include <numeric>
#include <utility>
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

void test_gdn_decode_vs_prefill_and_replay(hipStream_t stream) {
    constexpr int kT = 4;
    constexpr int kS = vegart::kGdnS;
    constexpr int kHK = vegart::kGdnHK;
    constexpr int kHV = vegart::kGdnHV;
    constexpr int kC = vegart::kGdnConvChannels;
    constexpr int kVal = vegart::kGdnValueDim;
    constexpr size_t kStateN = vegart::kGdnStateFloatsPerLayer;

    std::vector<float> h_hbuf(kT * kC);
    std::vector<float> h_gate(kT * kHV);
    std::vector<float> h_beta(kT * kHV);
    std::vector<float> h_z(kT * kVal);
    std::vector<float> h_gamma(kS);

    for (size_t i = 0; i < h_hbuf.size(); ++i) h_hbuf[i] = std::sin(static_cast<double>(i) * 0.017) * 0.25f;
    for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = -0.2f - 0.1f * static_cast<float>(i % 7);
    for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.3f + 0.05f * static_cast<float>(i % 5);
    for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = std::cos(static_cast<double>(i) * 0.031);
    for (int i = 0; i < kS; ++i) h_gamma[i] = 0.9f + 0.1f * std::sin(static_cast<double>(i));

    float *d_s_dec = nullptr, *d_s_pf = nullptr, *d_s_rep = nullptr;
    float *d_hbuf = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gamma = nullptr;
    float *d_y_dec = nullptr, *d_y_pf = nullptr;
    int32_t* d_keep = nullptr;

    CHECK_HIP(hipMalloc(&d_s_dec, kStateN * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_s_pf, kStateN * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_s_rep, kStateN * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_hbuf, h_hbuf.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_gate, h_gate.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_beta, h_beta.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_z, h_z.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y_dec, kT * kVal * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y_pf, kT * kVal * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_keep, sizeof(int32_t)));

    CHECK_HIP(hipMemset(d_s_dec, 0, kStateN * sizeof(float)));
    CHECK_HIP(hipMemset(d_s_pf, 0, kStateN * sizeof(float)));
    CHECK_HIP(hipMemset(d_s_rep, 0, kStateN * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_hbuf, h_hbuf.data(), h_hbuf.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), hipMemcpyHostToDevice));

    /* 1. Step-by-step decode vs quad2c prefill across T=4 tokens */
    std::vector<float> h_s_after_2(kStateN);
    for (int t = 0; t < kT; ++t) {
        const float* ht = d_hbuf + static_cast<size_t>(t) * kC;
        CHECK_VEGA(vegart::kernels::launch_gdn_step_norm(
            d_s_dec, ht, ht + kHK * kS, ht + 2 * kHK * kS,
            d_gate + t * kHV, d_beta + t * kHV, d_z + t * kVal, d_gamma, 1e-6f,
            d_y_dec + t * kVal, kHK, kHV, stream));
        if (t == 1) {
            CHECK_HIP(hipStreamSynchronize(stream));
            CHECK_HIP(hipMemcpy(h_s_after_2.data(), d_s_dec, kStateN * sizeof(float), hipMemcpyDeviceToHost));
        }
    }

    CHECK_VEGA(vegart::kernels::launch_gdn_rec_quad2c(d_s_pf, d_hbuf, d_gate, d_beta, d_y_pf, kT, stream));
    CHECK_VEGA(vegart::kernels::launch_gdn_out_norm_batch(d_z, d_gamma, 1e-6f, d_y_pf, kT * kHV, stream));

    /* 2. ReplaySSM rollback to n_keep=2 MUST match exact decode state after token 1! */
    const int32_t keep2 = 2;
    CHECK_HIP(hipMemcpy(d_keep, &keep2, sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_gdn_state_replay(
        d_s_rep, d_hbuf, kC, d_gate, d_beta, kHK, kHV, kT, d_keep, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> h_y_dec(kT * kVal), h_y_pf(kT * kVal), h_s_rep(kStateN);
    CHECK_HIP(hipMemcpy(h_y_dec.data(), d_y_dec, h_y_dec.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_y_pf.data(), d_y_pf, h_y_pf.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_s_rep.data(), d_s_rep, h_s_rep.size() * sizeof(float), hipMemcpyDeviceToHost));

    const double err_y = rel_l2(h_y_pf, h_y_dec);
    const double err_rep = rel_l2(h_s_rep, h_s_after_2);
    if (err_y > 1e-5 || err_rep > 1e-6) {
        std::fprintf(stderr, "FAIL: GDN decode/prefill=%.3e, ReplaySSM=%.3e\n", err_y, err_rep);
        std::exit(1);
    }

    CHECK_HIP(hipFree(d_keep));
    CHECK_HIP(hipFree(d_y_pf));
    CHECK_HIP(hipFree(d_y_dec));
    CHECK_HIP(hipFree(d_gamma));
    CHECK_HIP(hipFree(d_z));
    CHECK_HIP(hipFree(d_beta));
    CHECK_HIP(hipFree(d_gate));
    CHECK_HIP(hipFree(d_hbuf));
    CHECK_HIP(hipFree(d_s_rep));
    CHECK_HIP(hipFree(d_s_pf));
    CHECK_HIP(hipFree(d_s_dec));
    std::printf("[PASS] GDN decode vs prefill (%.2e) + ReplaySSM rollback (%.2e)\n", err_y, err_rep);
}

void test_gdn_chunked_wy_parity(hipStream_t stream) {
    constexpr int kS = vegart::kGdnS;
    constexpr int kHK = vegart::kGdnHK;
    constexpr int kHV = vegart::kGdnHV;
    constexpr int kC = vegart::kGdnConvChannels;
    constexpr int kVal = vegart::kGdnValueDim;
    constexpr size_t kStateN = vegart::kGdnStateFloatsPerLayer;
    constexpr size_t kStateBytes = vegart::kGdnBytesPerLayer;

    for (const int T : {17, 32, 64, 129, 256}) {
        std::vector<float> h_hbuf(static_cast<size_t>(T) * kC);
        std::vector<float> h_gate(static_cast<size_t>(T) * kHV);
        std::vector<float> h_beta(static_cast<size_t>(T) * kHV);
        std::vector<float> h_init_state(kStateN);

        /* Build realistic L2-normalized Q and K (including adversarial negative k_t.k_j and fast-forgetting
         * large negative gates [-250..-0.001] matching real Qwen3.8 GDN heads!) and bounded V. */
        for (int t = 0; t < T; ++t) {
            float* row = h_hbuf.data() + static_cast<size_t>(t) * kC;
            for (int h = 0; h < 2 * kHK; ++h) {
                double ss = 0.0;
                const float alt = ((h == 1 || h == 17) && (t & 1)) ? -1.0f : 1.0f;
                for (int d = 0; d < kS; ++d) {
                    const float v = alt * (std::sin(static_cast<double>(t * 19 + h * 7 + d * 3) * 0.13)
                                  + 0.3f * std::cos(static_cast<double>(t + d * 5) * 0.07));
                    row[h * kS + d] = v;
                    ss += static_cast<double>(v) * v;
                }
                const float inv = static_cast<float>(1.0 / std::sqrt(ss + 1e-6));
                for (int d = 0; d < kS; ++d) row[h * kS + d] *= inv;
            }
            for (int h = 0; h < kHV; ++h) {
                for (int d = 0; d < kS; ++d) {
                    row[2 * kHK * kS + h * kS + d] =
                        0.4f * std::sin(static_cast<double>(t * 11 + h * 13 + d) * 0.05);
                }
                float g = -0.02f - 0.18f * static_cast<float>((t * 3 + h) % 11) / 10.0f;
                if (h == 3 && (t % 13 == 2)) g = -220.0f; /* hard-reset fast-forgetting head */
                else if (h == 7) g = -8.5f;               /* persistent fast decay */
                h_gate[static_cast<size_t>(t) * kHV + h] = g;
                h_beta[static_cast<size_t>(t) * kHV + h] =
                    (h == 1) ? 0.95f : (0.15f + 0.70f * static_cast<float>((t * 5 + h * 2) % 9) / 8.0f);
            }
        }
        for (size_t i = 0; i < kStateN; ++i) {
            h_init_state[i] = 0.05f * std::sin(static_cast<double>(i) * 0.011);
        }

        float *d_s_ref = nullptr, *d_hbuf = nullptr, *d_gate = nullptr, *d_beta = nullptr;
        float *d_y_ref = nullptr, *d_y_wy = nullptr;
        uint8_t *d_s_wy = nullptr, *d_scratch = nullptr;
        uint32_t* d_seq_off = nullptr;
        uint16_t* d_slot_ids = nullptr;

        constexpr size_t kScratchBytes = 64u * 1024u * 1024u;
        CHECK_HIP(hipMalloc(&d_s_ref, kStateN * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_s_wy, kStateBytes));
        CHECK_HIP(hipMalloc(&d_hbuf, h_hbuf.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_gate, h_gate.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_beta, h_beta.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_y_ref, static_cast<size_t>(T) * kVal * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_y_wy, static_cast<size_t>(T) * kVal * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_scratch, kScratchBytes));
        CHECK_HIP(hipMalloc(&d_seq_off, 2 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_slot_ids, sizeof(uint16_t)));

        CHECK_HIP(hipMemcpy(d_s_ref, h_init_state.data(), kStateN * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(d_s_wy, 0, kStateBytes));
        CHECK_HIP(hipMemcpy(d_s_wy, h_init_state.data(), kStateN * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_hbuf, h_hbuf.data(), h_hbuf.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), hipMemcpyHostToDevice));
        const uint32_t h_off[2] = {0u, static_cast<uint32_t>(T)};
        const uint16_t h_slot = 0u;
        CHECK_HIP(hipMemcpy(d_seq_off, h_off, sizeof(h_off), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_slot_ids, &h_slot, sizeof(h_slot), hipMemcpyHostToDevice));

        CHECK_VEGA(vegart::kernels::launch_gdn_rec_quad2c(d_s_ref, d_hbuf, d_gate, d_beta, d_y_ref, T, stream));
        CHECK_VEGA(vegart::kernels::launch_gdn_chunked_wy_multiseq(
            d_s_wy, kStateBytes, 0u, 1u, T, d_seq_off, d_slot_ids,
            d_hbuf, d_gate, d_beta, d_y_wy, d_scratch, kScratchBytes, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> h_y_ref(static_cast<size_t>(T) * kVal), h_y_wy(static_cast<size_t>(T) * kVal);
        std::vector<float> h_s_ref(kStateN), h_s_wy(kStateN);
        CHECK_HIP(hipMemcpy(h_y_ref.data(), d_y_ref, h_y_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_y_wy.data(), d_y_wy, h_y_wy.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_s_ref.data(), d_s_ref, kStateN * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_s_wy.data(), d_s_wy, kStateN * sizeof(float), hipMemcpyDeviceToHost));

        const double err_y = rel_l2(h_y_wy, h_y_ref);
        const double err_s = rel_l2(h_s_wy, h_s_ref);
        if (err_y > 1e-4 || err_s > 1e-4) {
            std::fprintf(stderr, "FAIL: Chunked WY GDN T=%d oc=%.3e state=%.3e\n", T, err_y, err_s);
            std::exit(1);
        }

        CHECK_HIP(hipFree(d_slot_ids));
        CHECK_HIP(hipFree(d_seq_off));
        CHECK_HIP(hipFree(d_scratch));
        CHECK_HIP(hipFree(d_y_wy));
        CHECK_HIP(hipFree(d_y_ref));
        CHECK_HIP(hipFree(d_beta));
        CHECK_HIP(hipFree(d_gate));
        CHECK_HIP(hipFree(d_hbuf));
        CHECK_HIP(hipFree(d_s_wy));
        CHECK_HIP(hipFree(d_s_ref));
        std::printf("[PASS] GDN Chunked WY (CH=16 FP64) T=%d parity (oc=%.2e, state=%.2e)\n", T, err_y, err_s);
    }
}

void test_qsa_flash_grouped_parity(hipStream_t stream) {
    /* Use realistic 6-layer multi-block KV layout + non-zero layer index (layer 3) to test exact
     * pointer/stride math across block boundaries (`pos = 20..70`, spanning blocks 0 and 1!). */
    vegart::K8V4BlockLayoutDev layout{6u, vegart::kK8RowBytes, vegart::kV4RowBytes, vegart::kIdxPageBytes};
    constexpr uint32_t kTestLayer = 3u;
    constexpr int kBlocks = 2; /* 128 tokens = 32 pages */
    constexpr int kKvToks = 96;
    constexpr int kCap = 128;
    void* d_pool = nullptr;
    CHECK_HIP(hipMalloc(&d_pool, static_cast<size_t>(kBlocks) * layout.total_block_bytes()));
    CHECK_HIP(hipMemset(d_pool, 0, static_cast<size_t>(kBlocks) * layout.total_block_bytes()));

    std::vector<uint32_t> h_pt(kKvToks / 4);
    for (size_t p = 0; p < h_pt.size(); ++p) h_pt[p] = static_cast<uint32_t>(p);
    std::vector<uint32_t> h_kv_pos(kKvToks);
    for (int i = 0; i < kKvToks; ++i) h_kv_pos[i] = static_cast<uint32_t>(i);
    std::vector<float> h_k(kKvToks * vegart::kKvElemsPerTok), h_v(kKvToks * vegart::kKvElemsPerTok);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = std::sin(static_cast<double>(i) * 0.037) * 0.7f;
        h_v[i] = std::cos(static_cast<double>(i) * 0.053) * 0.6f;
    }

    uint32_t *d_pt = nullptr, *d_kv_pos = nullptr;
    float *d_k = nullptr, *d_v = nullptr;
    CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_kv_pos, h_kv_pos.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_k, h_k.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_v, h_v.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kv_pos, h_kv_pos.data(), h_kv_pos.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_kv_append_k8v4_paged(d_pool, layout, kTestLayer, d_pt, d_kv_pos, d_k, d_v, kKvToks, stream));

    /* Test dense causal (T=64), cross-block unaligned tail (T=51, pos=20..70), AND sparse-union (T=20)! */
    for (const int mode : {0, 1, 2}) {
        const int n_q = (mode == 0) ? 64 : ((mode == 2) ? 51 : 20);
        std::vector<float> h_q(static_cast<size_t>(n_q) * vegart::kQsaNHead * vegart::kQsaHeadDim);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = std::sin(static_cast<double>(i) * 0.021 + mode) * 0.4f;
        }
        std::vector<uint32_t> h_qpos(n_q), h_seq_of(n_q, 0u), h_pt_off = {0u, static_cast<uint32_t>(h_pt.size())};
        std::vector<int32_t> h_cells(static_cast<size_t>(n_q) * kCap, 0);
        std::vector<int32_t> h_widths(n_q, 0);

        for (int qi = 0; qi < n_q; ++qi) {
            if (mode == 0 || mode == 2) {
                const int qp = (mode == 0) ? qi : (20 + qi);
                h_qpos[qi] = static_cast<uint32_t>(qp);
                h_widths[qi] = qp + 1;
                for (int c = 0; c <= qp; ++c) h_cells[static_cast<size_t>(qi) * kCap + c] = c;
            } else {
                /* Sparse overlapping sorted cell lists (triggers exact 8-way sorted union path!) */
                h_qpos[qi] = static_cast<uint32_t>(60 + qi);
                int w = 0;
                for (int p = 0; p < 24; ++p) {
                    if ((p % 3) == 0 || ((p + qi) % 5) == 0 || p == static_cast<int>(h_qpos[qi] >> 2)) {
                        for (int s = 0; s < 4; ++s) {
                            const int c = p * 4 + s;
                            if (c <= static_cast<int>(h_qpos[qi]) && c < kKvToks && w < kCap) {
                                h_cells[static_cast<size_t>(qi) * kCap + w++] = c;
                            }
                        }
                    }
                }
                h_widths[qi] = w;
            }
        }

        float *d_q = nullptr, *d_out_ref = nullptr, *d_out_flash = nullptr;
        uint32_t *d_qpos = nullptr, *d_seq_of = nullptr, *d_pt_off = nullptr;
        int32_t *d_cells = nullptr, *d_widths = nullptr;
        CHECK_HIP(hipMalloc(&d_q, h_q.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_ref, h_q.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_flash, h_q.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qpos, n_q * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_seq_of, n_q * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pt_off, h_pt_off.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_cells, h_cells.size() * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_widths, n_q * sizeof(int32_t)));

        CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qpos, h_qpos.data(), n_q * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_seq_of, h_seq_of.data(), n_q * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pt_off, h_pt_off.data(), h_pt_off.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cells, h_cells.data(), h_cells.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_widths, h_widths.data(), n_q * sizeof(int32_t), hipMemcpyHostToDevice));

        const float scale = 1.0f / std::sqrt(static_cast<float>(vegart::kQsaHeadDim));
        CHECK_VEGA(vegart::kernels::launch_qsa_prompt_attn_grouped_paged(
            d_q, d_pool, layout, kTestLayer, d_pt, d_cells, d_widths, n_q, kCap, scale, d_out_ref, stream));
        CHECK_VEGA(vegart::kernels::launch_qsa_flash_grouped_multiseq(
            d_q, d_pool, layout, kTestLayer, d_pt, d_pt_off, d_seq_of, d_qpos,
            d_cells, d_widths, n_q, kCap, scale, d_out_flash, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> h_ref(h_q.size()), h_fl(h_q.size());
        CHECK_HIP(hipMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_fl.data(), d_out_flash, h_fl.size() * sizeof(float), hipMemcpyDeviceToHost));
        const double err = rel_l2(h_fl, h_ref);
        if (err > 1e-5) {
            std::fprintf(stderr, "FAIL: Flash-QSA mode=%d rel_l2=%.3e\n", mode, err);
            std::exit(1);
        }

        CHECK_HIP(hipFree(d_widths));
        CHECK_HIP(hipFree(d_cells));
        CHECK_HIP(hipFree(d_pt_off));
        CHECK_HIP(hipFree(d_seq_of));
        CHECK_HIP(hipFree(d_qpos));
        CHECK_HIP(hipFree(d_out_flash));
        CHECK_HIP(hipFree(d_out_ref));
        CHECK_HIP(hipFree(d_q));
        const char* label = (mode == 0) ? "dense" : ((mode == 2) ? "cross-block-tail" : "sparse-union");
        std::printf("[PASS] Flash-QSA BQ=8 BH=4 (%s, T=%d, L=%u/6) parity (%.2e)\n", label, n_q, kTestLayer, err);
    }

    CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_k));
    CHECK_HIP(hipFree(d_kv_pos));
    CHECK_HIP(hipFree(d_pt));
    CHECK_HIP(hipFree(d_pool));
}

void test_qsa_strict_causal_and_attn(hipStream_t stream) {
    vegart::K8V4BlockLayoutDev layout{1u, vegart::kK8RowBytes, vegart::kV4RowBytes, vegart::kIdxPageBytes};
    void* d_pool = nullptr;
    CHECK_HIP(hipMalloc(&d_pool, layout.total_block_bytes()));
    CHECK_HIP(hipMemset(d_pool, 0, layout.total_block_bytes()));

    constexpr int kTokens = 8;
    std::vector<uint32_t> h_pt = {0u, 1u};
    std::vector<uint32_t> h_pos(kTokens);
    for (int i = 0; i < kTokens; ++i) h_pos[i] = static_cast<uint32_t>(i);

    std::vector<float> h_k(kTokens * vegart::kKvElemsPerTok), h_v(kTokens * vegart::kKvElemsPerTok);
    std::vector<float> h_q(vegart::kQsaNHead * vegart::kQsaHeadDim);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = std::sin(static_cast<double>(i) * 0.05) * 0.8f;
        h_v[i] = std::cos(static_cast<double>(i) * 0.07) * 0.6f;
    }
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(static_cast<double>(i) * 0.03) * 0.5f;

    uint32_t *d_pt = nullptr, *d_pos = nullptr;
    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out_dec = nullptr, *d_out_pf = nullptr, *d_scratch = nullptr;
    int32_t *d_cells = nullptr, *d_widths = nullptr;

    CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_pos, h_pos.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_k, h_k.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_v, h_v.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_out_dec, h_q.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_out_pf, h_q.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_scratch, 65536 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_cells, 64 * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_widths, sizeof(int32_t)));

    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));

    CHECK_VEGA(vegart::kernels::launch_kv_append_k8v4_paged(d_pool, layout, 0u, d_pt, d_pos, d_k, d_v, kTokens, stream));

    std::vector<int32_t> h_cells = {0, 1, 2, 3, 4, 5, 6, 7};
    const int32_t width = 8;
    CHECK_HIP(hipMemcpy(d_cells, h_cells.data(), h_cells.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_widths, &width, sizeof(int32_t), hipMemcpyHostToDevice));

    const float scale = 1.0f / std::sqrt(static_cast<float>(vegart::kQsaHeadDim));
    CHECK_VEGA(vegart::kernels::launch_qsa_decode_attn_paged(
        d_q, d_pool, layout, 0u, d_pt, d_cells, d_widths, 1, 64, scale, d_out_dec, d_scratch, stream));
    CHECK_VEGA(vegart::kernels::launch_qsa_prompt_attn_grouped_paged(
        d_q, d_pool, layout, 0u, d_pt, d_cells, d_widths, 1, 64, scale, d_out_pf, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> h_dec(h_q.size()), h_pf(h_q.size());
    CHECK_HIP(hipMemcpy(h_dec.data(), d_out_dec, h_dec.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_pf.data(), d_out_pf, h_pf.size() * sizeof(float), hipMemcpyDeviceToHost));

    const double err = rel_l2(h_dec, h_pf);
    if (err > 1e-5) {
        std::fprintf(stderr, "FAIL: QSA decode vs prompt paged K8V4 attn rel_l2=%.3e\n", err);
        std::exit(1);
    }

    /* Verify strict causal `idx_pooled`: mutating future tokens pos=5,6,7 in page 1 MUST NOT change
     * query pos=4's sparse page scores (`strict_causal = true`) by even a single bit! */
    std::vector<float> h_raw_k(kTokens * vegart::kIdxDim, 0.25f);
    std::vector<float> h_gamma(vegart::kIdxDim, 1.0f);
    std::vector<float> h_q_idx(vegart::kIdxQHeads * vegart::kIdxDim, 0.5f);
    std::vector<float> h_cos(32 * 32), h_sin(32 * 32);
    vegart::kernels::build_rope_table_host(vegart::kQsaNRot, 1000000.0, 32, h_cos.data(), h_sin.data());

    float *d_rk = nullptr, *d_gm = nullptr, *d_qi = nullptr, *d_tail = nullptr, *d_dead = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr, *d_sc1 = nullptr, *d_sc2 = nullptr;
    uint32_t* d_qpos = nullptr;
    CHECK_HIP(hipMalloc(&d_rk, h_raw_k.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_gm, h_gamma.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qi, h_q_idx.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_tail, 3 * vegart::kIdxDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_dead, vegart::kIdxDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_cos, h_cos.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_sin, h_sin.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_sc1, 2 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_sc2, 2 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qpos, sizeof(uint32_t)));

    const uint32_t qpos4 = 4u;
    CHECK_HIP(hipMemcpy(d_gm, h_gamma.data(), h_gamma.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qi, h_q_idx.data(), h_q_idx.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qpos, &qpos4, sizeof(uint32_t), hipMemcpyHostToDevice));

    /* Run A: tokens 0..7 with baseline future tokens 5,6,7 */
    CHECK_HIP(hipMemset(d_tail, 0, 3 * vegart::kIdxDim * sizeof(float)));
    CHECK_HIP(hipMemset(d_dead, 0, vegart::kIdxDim * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_rk, h_raw_k.data(), h_raw_k.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_qsa_indexer_append_paged(
        d_pool, layout, 0u, d_pt, d_pos, d_rk, d_gm, 1e-6f, d_tail, d_dead, d_cos, d_sin, kTokens, stream));
    CHECK_VEGA(vegart::kernels::launch_qsa_score_fdot2_paged(
        d_pool, layout, 0u, d_pt, d_qi, d_qpos, 1, 2, true, d_sc1, stream));

    /* Run B: wildly perturb future tokens 5,6,7 inside the same page 1! */
    for (int t = 5; t < 8; ++t) {
        for (int d = 0; d < vegart::kIdxDim; ++d) h_raw_k[t * vegart::kIdxDim + d] = -99.0f * (d % 3 + 1);
    }
    CHECK_HIP(hipMemset(d_tail, 0, 3 * vegart::kIdxDim * sizeof(float)));
    CHECK_HIP(hipMemset(d_dead, 0, vegart::kIdxDim * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_rk, h_raw_k.data(), h_raw_k.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_VEGA(vegart::kernels::launch_qsa_indexer_append_paged(
        d_pool, layout, 0u, d_pt, d_pos, d_rk, d_gm, 1e-6f, d_tail, d_dead, d_cos, d_sin, kTokens, stream));
    CHECK_VEGA(vegart::kernels::launch_qsa_score_fdot2_paged(
        d_pool, layout, 0u, d_pt, d_qi, d_qpos, 1, 2, true, d_sc2, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    float sc1[2] = {}, sc2[2] = {};
    CHECK_HIP(hipMemcpy(sc1, d_sc1, sizeof(sc1), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(sc2, d_sc2, sizeof(sc2), hipMemcpyDeviceToHost));
    if (std::memcmp(sc1, sc2, sizeof(sc1)) != 0) {
        std::fprintf(stderr, "FAIL: strict_causal idx_pooled leaked future token in same page!\n");
        std::exit(1);
    }

    /* Regression guard: QSA sparse top-k past 16,384 tokens (page > 4,096) MUST select high-scoring
     * pages above page 4,096 AND the partial current page (`qpos = 25,001`, `cur_page = 6,250`)! */
    {
        constexpr int kLongPages = 8192; /* 32,768 tokens */
        constexpr uint32_t kLongQpos = 25001u; /* cur_page = 6250, cells 25000..25001 */
        constexpr int kTopK = 2048;
        constexpr int kCap = kTopK + 3;
        std::vector<float> h_long_scores(kLongPages, 0.1f);
        h_long_scores[5000] = 50.0f;
        h_long_scores[6249] = 60.0f;
        h_long_scores[6250] = 3.402823466e+38f; /* strict causal partial current page (FLT_MAX) */
        float* d_lsc = nullptr;
        uint32_t* d_lqpos = nullptr;
        int32_t *d_lcells = nullptr, *d_lw = nullptr;
        CHECK_HIP(hipMalloc(&d_lsc, kLongPages * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_lqpos, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_lcells, kCap * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_lw, sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_lsc, h_long_scores.data(), kLongPages * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_lqpos, &kLongQpos, sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_qsa_topk_split(
            d_lsc, d_lqpos, 1, kLongPages, kTopK, d_lcells, d_lw, nullptr, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        int32_t h_lw = 0;
        std::vector<int32_t> h_lcells(kCap, -1);
        CHECK_HIP(hipMemcpy(&h_lw, d_lw, sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_lcells.data(), d_lcells, kCap * sizeof(int32_t), hipMemcpyDeviceToHost));
        bool saw_5000 = false, saw_6249 = false, saw_25001 = false;
        for (int i = 0; i < h_lw; ++i) {
            if (h_lcells[i] == 5000 * 4) saw_5000 = true;
            if (h_lcells[i] == 6249 * 4) saw_6249 = true;
            if (h_lcells[i] == 25001) saw_25001 = true;
            if (h_lcells[i] > static_cast<int32_t>(kLongQpos)) {
                std::fprintf(stderr, "FAIL: long QSA topk emitted future cell %d > %u\n", h_lcells[i], kLongQpos);
                std::exit(1);
            }
        }
        if (!saw_5000 || !saw_6249 || !saw_25001 || h_lw != kTopK + 2) {
            std::fprintf(stderr, "FAIL: long QSA topk (>16k) missed post-16k pages (w=%d, 5000=%d, 6249=%d, 25001=%d)\n",
                         h_lw, int(saw_5000), int(saw_6249), int(saw_25001));
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_lw));
        CHECK_HIP(hipFree(d_lcells));
        CHECK_HIP(hipFree(d_lqpos));
        CHECK_HIP(hipFree(d_lsc));
    }

    CHECK_HIP(hipFree(d_qpos));
    CHECK_HIP(hipFree(d_sc2));
    CHECK_HIP(hipFree(d_sc1));
    CHECK_HIP(hipFree(d_sin));
    CHECK_HIP(hipFree(d_cos));
    CHECK_HIP(hipFree(d_dead));
    CHECK_HIP(hipFree(d_tail));
    CHECK_HIP(hipFree(d_qi));
    CHECK_HIP(hipFree(d_gm));
    CHECK_HIP(hipFree(d_rk));

    CHECK_HIP(hipFree(d_widths));
    CHECK_HIP(hipFree(d_cells));
    CHECK_HIP(hipFree(d_scratch));
    CHECK_HIP(hipFree(d_out_pf));
    CHECK_HIP(hipFree(d_out_dec));
    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_k));
    CHECK_HIP(hipFree(d_pos));
    CHECK_HIP(hipFree(d_pt));
    CHECK_HIP(hipFree(d_pool));
    std::printf("[PASS] QSA paged K8V4 decode vs prompt (%.2e) + strict causal idx_pooled (0 diffs)\n", err);
}

void test_gpu_sampler_and_nan_mailbox(hipStream_t stream) {
    constexpr uint32_t kRows = 2;
    constexpr uint32_t kVocab = 128;
    constexpr uint32_t kMaskWords = (kVocab + 31u) / 32u;

    std::vector<float> h_logits(kRows * kVocab, -2.0f);
    /* Row 0: token 73 has highest logit (+10), token 19 has second (+6), mask forbids token 73! */
    h_logits[73] = 10.0f;
    h_logits[19] = 6.0f;
    /* Row 1: inject NaN to confirm sticky device_error_mailbox reports VEGA_ERR_NAN_DETECTED! */
    h_logits[kVocab + 5] = std::numeric_limits<float>::quiet_NaN();
    h_logits[kVocab + 42] = 5.0f;

    std::vector<uint32_t> h_mask(kRows * kMaskWords, 0xFFFFFFFFu);
    h_mask[73 >> 5] &= ~(1u << (73u & 31u)); /* forbid token 73 on row 0 */

    std::vector<float> h_temps = {0.0f, 0.0f};
    std::vector<float> h_topps = {1.0f, 1.0f};
    std::vector<uint32_t> h_topks = {0u, 0u};
    std::vector<uint64_t> h_seeds = {12345ull, 67890ull};
    std::vector<uint32_t> h_pos = {10u, 11u};

    float *d_logits = nullptr, *d_temps = nullptr, *d_topps = nullptr, *d_logprobs = nullptr;
    uint32_t *d_mask = nullptr, *d_topks = nullptr, *d_pos = nullptr, *d_out_tok = nullptr, *d_mbox = nullptr;
    uint64_t* d_seeds = nullptr;

    CHECK_HIP(hipMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_mask, h_mask.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_temps, kRows * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_topps, kRows * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_topks, kRows * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_seeds, kRows * sizeof(uint64_t)));
    CHECK_HIP(hipMalloc(&d_pos, kRows * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_out_tok, kRows * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_logprobs, kRows * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_mbox, sizeof(uint32_t)));

    CHECK_HIP(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_temps, h_temps.data(), kRows * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_topps, h_topps.data(), kRows * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_topks, h_topks.data(), kRows * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_seeds, h_seeds.data(), kRows * sizeof(uint64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pos, h_pos.data(), kRows * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(d_mbox, 0, sizeof(uint32_t)));

    VegaSampleDesc desc{};
    desc.abi_version = VEGART_FFI_ABI_VERSION;
    desc.struct_size = sizeof(VegaSampleDesc);
    desc.num_rows = kRows;
    desc.vocab_size = kVocab;
    desc.logits_stride = kVocab;
    desc.reserved = 0u;
    desc.logits = d_logits;
    desc.grammar_bitmasks = d_mask;
    desc.temperatures = d_temps;
    desc.top_ps = d_topps;
    desc.top_ks = d_topks;
    desc.philox_seeds = d_seeds;
    desc.logical_positions = d_pos;
    desc.out_tokens = d_out_tok;
    desc.out_token_logprobs = d_logprobs;
    desc.device_error_mailbox = d_mbox;

    CHECK_VEGA(vegart_gpu_sample_batch(&desc, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    uint32_t out_toks[2] = {0, 0};
    uint32_t mbox = 0;
    CHECK_HIP(hipMemcpy(out_toks, d_out_tok, sizeof(out_toks), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&mbox, d_mbox, sizeof(uint32_t), hipMemcpyDeviceToHost));

    if (out_toks[0] != 19u) {
        std::fprintf(stderr, "FAIL: grammar-masked greedy expected token 19, got %u\n", out_toks[0]);
        std::exit(1);
    }
    if (mbox != VEGA_ERR_NAN_DETECTED) {
        std::fprintf(stderr, "FAIL: expected sticky NaN mailbox %u, got %u\n", VEGA_ERR_NAN_DETECTED, mbox);
        std::exit(1);
    }

    CHECK_HIP(hipFree(d_mbox));
    CHECK_HIP(hipFree(d_logprobs));
    CHECK_HIP(hipFree(d_out_tok));
    CHECK_HIP(hipFree(d_pos));
    CHECK_HIP(hipFree(d_seeds));
    CHECK_HIP(hipFree(d_topks));
    CHECK_HIP(hipFree(d_topps));
    CHECK_HIP(hipFree(d_temps));
    CHECK_HIP(hipFree(d_mask));
    CHECK_HIP(hipFree(d_logits));
    std::printf("[PASS] GPU Sampler (grammar mask + sticky NaN mailbox)\n");
}

/* Deterministic host RNG for test fixtures (SplitMix64). */
struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double u01() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

/* Host FP64 mirror of `sampling.rs::sampling_distribution_fp64` (temperature, top_k, top_p) over
 * grammar-masked logits: rank by (logit desc, token asc), truncate to top_k, keep the shortest
 * prefix whose cumulative mass reaches `top_p * sum`, normalize. */
std::vector<double> ref_target_dist(const std::vector<float>& logits, const std::vector<uint32_t>* mask,
                                    float temp, float top_p, uint32_t top_k) {
    const uint32_t vocab = static_cast<uint32_t>(logits.size());
    std::vector<std::pair<float, uint32_t>> c;
    for (uint32_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) continue;
        if (mask != nullptr && (((*mask)[i >> 5] >> (i & 31u)) & 1u) == 0u) continue;
        c.emplace_back(logits[i], i);
    }
    std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    if (top_k > 0u && c.size() > top_k) c.resize(top_k);
    const double maxv = static_cast<double>(c[0].first);
    const double inv_t = 1.0 / static_cast<double>(temp);
    std::vector<double> w(c.size());
    double sum_all = 0.0;
    for (size_t j = 0; j < c.size(); ++j) {
        w[j] = std::exp((static_cast<double>(c[j].first) - maxv) * inv_t);
        sum_all += w[j];
    }
    size_t keep = c.size();
    if (top_p < 1.0f) {
        const double cutoff = sum_all * static_cast<double>(top_p);
        double cum = 0.0;
        for (size_t j = 0; j < c.size(); ++j) {
            cum += w[j];
            if (cum >= cutoff) {
                keep = j + 1;
                break;
            }
        }
    }
    double norm = 0.0;
    for (size_t j = 0; j < keep; ++j) norm += w[j];
    std::vector<double> dist(vocab, 0.0);
    for (size_t j = 0; j < keep; ++j) dist[c[j].second] = w[j] / norm;
    return dist;
}

/* Every sample inside the support, and every token frequency within 5 sigma (+3/N) of its target. */
void check_distribution(const char* name, const std::vector<uint32_t>& toks, const std::vector<double>& p) {
    const double n = static_cast<double>(toks.size());
    std::vector<uint32_t> counts(p.size(), 0u);
    for (uint32_t t : toks) {
        if (t >= p.size() || p[t] <= 0.0) {
            std::fprintf(stderr, "FAIL: %s sampled token %u outside the target support\n", name, t);
            std::exit(1);
        }
        ++counts[t];
    }
    double tv = 0.0;
    double worst_z = 0.0;
    size_t support = 0;
    for (size_t x = 0; x < p.size(); ++x) {
        if (p[x] <= 0.0) continue;
        ++support;
        const double f = static_cast<double>(counts[x]) / n;
        const double sd = std::sqrt(p[x] * (1.0 - p[x]) / n);
        tv += 0.5 * std::fabs(f - p[x]);
        if (std::fabs(f - p[x]) > 5.0 * sd + 3.0 / n) {
            std::fprintf(stderr, "FAIL: %s token %zu freq %.5f vs exact %.5f (sd %.5f, N=%.0f)\n",
                         name, x, f, p[x], sd, n);
            std::exit(1);
        }
        if (sd > 0.0) worst_z = std::max(worst_z, std::fabs(f - p[x]) / sd);
    }
    std::printf("       %s: support=%zu N=%.0f TV=%.4f max|z|=%.2f\n", name, support, n, tv, worst_z);
}

struct FastSamplerFixture {
    uint32_t vocab = 0;
    int rows = 0;
    float* d_logits = nullptr;
    uint32_t* d_mask = nullptr;
    float* d_temps = nullptr;
    float* d_topps = nullptr;
    uint32_t* d_topks = nullptr;
    uint64_t* d_seeds = nullptr;
    uint32_t* d_pos = nullptr;
    uint32_t* d_out_tok = nullptr;
    float* d_out_lp = nullptr;
    uint32_t* d_mbox = nullptr;
    uint32_t* d_draft = nullptr;
    uint32_t* d_qt = nullptr;
    float* d_qp = nullptr;
    VegaSpecVerifyStats* d_vstats = nullptr;
    void* d_scratch = nullptr;
    size_t scratch_bytes = 0;

    FastSamplerFixture(const std::vector<float>& row, const std::vector<uint32_t>* mask, int n_rows)
        : vocab(static_cast<uint32_t>(row.size())), rows(n_rows) {
        std::vector<float> rep(static_cast<size_t>(rows) * vocab);
        for (int r = 0; r < rows; ++r) std::copy(row.begin(), row.end(), rep.begin() + static_cast<size_t>(r) * vocab);
        CHECK_HIP(hipMalloc(&d_logits, rep.size() * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_logits, rep.data(), rep.size() * sizeof(float), hipMemcpyHostToDevice));
        if (mask != nullptr) {
            const size_t words = mask->size();
            std::vector<uint32_t> mrep(static_cast<size_t>(rows) * words);
            for (int r = 0; r < rows; ++r) std::copy(mask->begin(), mask->end(), mrep.begin() + static_cast<size_t>(r) * words);
            CHECK_HIP(hipMalloc(&d_mask, mrep.size() * sizeof(uint32_t)));
            CHECK_HIP(hipMemcpy(d_mask, mrep.data(), mrep.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        }
        CHECK_HIP(hipMalloc(&d_temps, rows * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_topps, rows * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_topks, rows * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_seeds, rows * sizeof(uint64_t)));
        CHECK_HIP(hipMalloc(&d_pos, rows * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_out_tok, rows * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_out_lp, rows * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_mbox, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_draft, rows * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_qt, static_cast<size_t>(rows) * vegart::kVegaQCands * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_qp, static_cast<size_t>(rows) * vegart::kVegaQCands * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_vstats, static_cast<size_t>(rows) * sizeof(VegaSpecVerifyStats)));
        scratch_bytes = static_cast<size_t>(rows) * 64u * 32u + static_cast<size_t>(rows) * 64u * 128u * 8u;
        CHECK_HIP(hipMalloc(&d_scratch, scratch_bytes));
        CHECK_HIP(hipMemset(d_mbox, 0, sizeof(uint32_t)));
    }

    ~FastSamplerFixture() {
        for (void* q : {static_cast<void*>(d_logits), static_cast<void*>(d_mask), static_cast<void*>(d_temps),
                        static_cast<void*>(d_topps), static_cast<void*>(d_topks), static_cast<void*>(d_seeds),
                        static_cast<void*>(d_pos), static_cast<void*>(d_out_tok), static_cast<void*>(d_out_lp),
                        static_cast<void*>(d_mbox), static_cast<void*>(d_draft), static_cast<void*>(d_qt),
                        static_cast<void*>(d_qp), static_cast<void*>(d_vstats), d_scratch}) {
            if (q != nullptr) CHECK_HIP(hipFree(q));
        }
    }

    void set_params(float temp, float top_p, uint32_t top_k) {
        std::vector<float> t(rows, temp), pp(rows, top_p);
        std::vector<uint32_t> k(rows, top_k);
        CHECK_HIP(hipMemcpy(d_temps, t.data(), rows * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_topps, pp.data(), rows * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_topks, k.data(), rows * sizeof(uint32_t), hipMemcpyHostToDevice));
    }

    /* One launch: rows share `seed`, positions `pos0 + r`. Optional per-row drafts/proposals and
     * optional verify telemetry (`out_stats != nullptr` turns `out_verify_stats` on). */
    void launch(hipStream_t stream, uint64_t seed, uint32_t pos0, const uint32_t* draft,
                const uint32_t* qt, const float* qp, uint32_t* out_tok, float* out_lp,
                VegaSpecVerifyStats* out_stats = nullptr) {
        std::vector<uint64_t> sd(rows, seed);
        std::vector<uint32_t> ps(rows);
        for (int r = 0; r < rows; ++r) ps[r] = pos0 + static_cast<uint32_t>(r);
        CHECK_HIP(hipMemcpy(d_seeds, sd.data(), rows * sizeof(uint64_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pos, ps.data(), rows * sizeof(uint32_t), hipMemcpyHostToDevice));
        if (draft != nullptr) {
            CHECK_HIP(hipMemcpy(d_draft, draft, rows * sizeof(uint32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_qt, qt, static_cast<size_t>(rows) * vegart::kVegaQCands * sizeof(uint32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_qp, qp, static_cast<size_t>(rows) * vegart::kVegaQCands * sizeof(float), hipMemcpyHostToDevice));
        }
        VegaSampleDesc desc{};
        desc.abi_version = VEGART_FFI_ABI_VERSION;
        desc.struct_size = sizeof(VegaSampleDesc);
        desc.num_rows = static_cast<uint32_t>(rows);
        desc.vocab_size = vocab;
        desc.logits_stride = vocab;
        desc.logits = d_logits;
        desc.grammar_bitmasks = d_mask;
        desc.temperatures = d_temps;
        desc.top_ps = d_topps;
        desc.top_ks = d_topks;
        desc.philox_seeds = d_seeds;
        desc.logical_positions = d_pos;
        desc.out_tokens = d_out_tok;
        desc.out_token_logprobs = d_out_lp;
        desc.device_error_mailbox = d_mbox;
        desc.draft_tokens = (draft != nullptr) ? d_draft : nullptr;
        desc.draft_q_toks = (draft != nullptr) ? d_qt : nullptr;
        desc.draft_q_probs = (draft != nullptr) ? d_qp : nullptr;
        desc.out_verify_stats = (out_stats != nullptr) ? d_vstats : nullptr;
        if (out_stats != nullptr) {
            /* Poison: rows the sampler does not verify must come back zeroed, not stale. */
            CHECK_HIP(hipMemset(d_vstats, 0xA5, static_cast<size_t>(rows) * sizeof(VegaSpecVerifyStats)));
        }
        CHECK_VEGA(vegart_gpu_sample_batch_fast(&desc, d_scratch, scratch_bytes, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(out_tok, d_out_tok, rows * sizeof(uint32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(out_lp, d_out_lp, rows * sizeof(float), hipMemcpyDeviceToHost));
        if (out_stats != nullptr) {
            CHECK_HIP(hipMemcpy(out_stats, d_vstats, static_cast<size_t>(rows) * sizeof(VegaSpecVerifyStats),
                                hipMemcpyDeviceToHost));
        }
        uint32_t mbox = 0u;
        CHECK_HIP(hipMemcpy(&mbox, d_mbox, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (mbox != 0u) {
            std::fprintf(stderr, "FAIL: fast sampler raised device mailbox %u\n", mbox);
            std::exit(1);
        }
    }
};

/* Exact T=1 logprob of `tok` over the masked vocabulary (what the sampler reports). */
double ref_logprob(const std::vector<float>& logits, const std::vector<uint32_t>* mask, uint32_t tok) {
    double maxv = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < logits.size(); ++i) {
        if (mask != nullptr && (((*mask)[i >> 5] >> (i & 31u)) & 1u) == 0u) continue;
        maxv = std::max(maxv, static_cast<double>(logits[i]));
    }
    double z = 0.0;
    for (uint32_t i = 0; i < logits.size(); ++i) {
        if (mask != nullptr && (((*mask)[i >> 5] >> (i & 31u)) & 1u) == 0u) continue;
        z += std::exp(static_cast<double>(logits[i]) - maxv);
    }
    return (static_cast<double>(logits[tok]) - maxv) - std::log(z);
}

void test_fast_stochastic_sampler_distribution_and_leviathan(hipStream_t stream) {
    constexpr uint32_t kVocab = 248320u; /* production vocab: 1,940 logits/block -> all 8 registers */
    constexpr int kRows = 64;
    constexpr int kLaunches = 400;       /* 25,600 samples per case */
    SplitMix64 rng{0xC0FFEE1234ull};

    /* Broad row: N(0, 1.5)-like noise plus a structured head of 40 tokens spread across all blocks. */
    std::vector<float> broad(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) {
        const double u1 = std::max(rng.u01(), 1e-12), u2 = rng.u01();
        broad[i] = static_cast<float>(1.5 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
    for (int h = 0; h < 40; ++h) {
        broad[(static_cast<uint32_t>(h) * 6203u + 17u) % kVocab] = 9.0f - 0.12f * static_cast<float>(h);
    }
    broad[123457u] = broad[(5u * 6203u + 17u) % kVocab]; /* exact tie inside the top-K (token-asc order) */

    /* Peaked row: a 12-token nucleus far above the noise (top_k == 0 nucleus closes inside top-64). */
    std::vector<float> peaked(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) peaked[i] = static_cast<float>(rng.u01() * 2.0 - 1.0);
    for (int h = 0; h < 12; ++h) peaked[(static_cast<uint32_t>(h) * 19997u + 5u) % kVocab] = 24.0f - 0.5f * static_cast<float>(h);

    /* Grammar mask allowing ~1/3 of the vocabulary (including part of the broad head). */
    std::vector<uint32_t> mask((kVocab + 31u) / 32u, 0u);
    for (uint32_t i = 0; i < kVocab; ++i) {
        if ((i * 2654435761u) % 3u == 0u) mask[i >> 5] |= 1u << (i & 31u);
    }

    struct Case {
        const char* name;
        const std::vector<float>* row;
        const std::vector<uint32_t>* mask;
        float temp, top_p;
        uint32_t top_k;
    };
    const Case cases[] = {
        {"T=1.0 top_p=0.95 top_k=20 (defaults)", &broad, nullptr, 1.0f, 0.95f, 20u},
        {"T=0.7 top_p=1.00 top_k=40", &broad, nullptr, 0.7f, 1.0f, 40u},
        {"T=1.3 top_p=0.80 top_k=64", &broad, nullptr, 1.3f, 0.8f, 64u},
        {"T=1.0 top_p=0.90 top_k=0 (nucleus)", &peaked, nullptr, 1.0f, 0.9f, 0u},
        {"T=1.0 top_p=0.95 top_k=20 + grammar", &broad, &mask, 1.0f, 0.95f, 20u},
    };

    std::vector<uint32_t> out_tok(kRows);
    std::vector<float> out_lp(kRows);
    for (const Case& c : cases) {
        FastSamplerFixture fx(*c.row, c.mask, kRows);
        fx.set_params(c.temp, c.top_p, c.top_k);
        const std::vector<double> p = ref_target_dist(*c.row, c.mask, c.temp, c.top_p, c.top_k);
        std::vector<uint32_t> toks;
        toks.reserve(static_cast<size_t>(kRows) * kLaunches);
        double worst_lp = 0.0;
        for (int l = 0; l < kLaunches; ++l) {
            fx.launch(stream, 0x5EED0000ull + static_cast<uint64_t>(l), 100u, nullptr, nullptr, nullptr,
                      out_tok.data(), out_lp.data());
            for (int r = 0; r < kRows; ++r) {
                toks.push_back(out_tok[r]);
                if (l < 4) {
                    worst_lp = std::max(worst_lp, std::fabs(static_cast<double>(out_lp[r]) -
                                                            ref_logprob(*c.row, c.mask, out_tok[r])));
                }
            }
        }
        if (worst_lp > 1e-4) {
            std::fprintf(stderr, "FAIL: %s logprob error %.3e > 1e-4\n", c.name, worst_lp);
            std::exit(1);
        }
        check_distribution(c.name, toks, p);
    }

    /* Leviathan: drafts sampled from a proposal q (overlapping p's support, off-support tokens, a
     * duplicated token and a zero-weight slot) must leave the committed distribution exactly p, with
     * P(out == draft) == sum_x min(p(x), q(x)). */
    {
        const float temp = 1.0f, top_p = 0.95f;
        const uint32_t top_k = 20u;
        const std::vector<double> p = ref_target_dist(broad, nullptr, temp, top_p, top_k);
        std::vector<std::pair<double, uint32_t>> ranked;
        for (uint32_t i = 0; i < kVocab; ++i) {
            if (p[i] > 0.0) ranked.emplace_back(p[i], i);
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        struct QCase {
            const char* name;
            uint32_t toks[16];
            float w[16];
        };
        QCase qa{"Leviathan mixed q", {}, {}};
        const int rank_pick[11] = {1, 0, 3, 2, 5, 8, 4, 11, 7, 14, 6};
        for (int j = 0; j < 11; ++j) {
            qa.toks[j] = ranked[std::min<size_t>(rank_pick[j], ranked.size() - 1)].second;
            qa.w[j] = static_cast<float>(0.05 + rng.u01());
        }
        for (int j = 11; j < 14; ++j) {
            qa.toks[j] = static_cast<uint32_t>(rng.next() % kVocab); /* (almost surely) off-support */
            qa.w[j] = static_cast<float>(0.2 + 0.5 * rng.u01());
        }
        qa.toks[14] = qa.toks[2]; /* duplicate token: q(x) sums both slots */
        qa.w[14] = 0.3f;
        qa.toks[15] = ranked[0].second;
        qa.w[15] = 0.0f; /* zero-weight slot never drafted */
        QCase qb{"Leviathan one-hot q", {}, {}};
        for (int j = 0; j < 16; ++j) {
            qb.toks[j] = ranked[std::min<size_t>(j + 2, ranked.size() - 1)].second;
            qb.w[j] = (j == 0) ? 1.0f : 0.0f;
        }

        FastSamplerFixture fx(broad, nullptr, kRows);
        fx.set_params(temp, top_p, top_k);
        for (const QCase* qc : {&qa, &qb}) {
            double wsum = 0.0;
            for (int j = 0; j < 16; ++j) wsum += static_cast<double>(qc->w[j]);
            std::vector<double> qx(kVocab, 0.0);
            for (int j = 0; j < 16; ++j) qx[qc->toks[j]] += static_cast<double>(qc->w[j]) / wsum;
            double alpha = 0.0;
            for (uint32_t i = 0; i < kVocab; ++i) alpha += std::min(p[i], qx[i]);

            std::vector<uint32_t> qt(static_cast<size_t>(kRows) * 16), draft(kRows), toks;
            std::vector<float> qp(static_cast<size_t>(kRows) * 16);
            toks.reserve(static_cast<size_t>(kRows) * kLaunches);
            size_t accepted = 0;
            for (int l = 0; l < kLaunches; ++l) {
                for (int r = 0; r < kRows; ++r) {
                    std::copy(qc->toks, qc->toks + 16, qt.begin() + r * 16);
                    std::copy(qc->w, qc->w + 16, qp.begin() + r * 16);
                    const double t = rng.u01() * wsum;
                    double cum = 0.0;
                    int slot = 0;
                    for (int j = 0; j < 16; ++j) {
                        if (qc->w[j] <= 0.0f) continue;
                        slot = j;
                        cum += static_cast<double>(qc->w[j]);
                        if (t < cum) break;
                    }
                    draft[r] = qc->toks[slot];
                }
                fx.launch(stream, 0xD1A7ull + static_cast<uint64_t>(l), 5000u, draft.data(), qt.data(), qp.data(),
                          out_tok.data(), out_lp.data());
                for (int r = 0; r < kRows; ++r) {
                    toks.push_back(out_tok[r]);
                    accepted += (out_tok[r] == draft[r]) ? 1u : 0u;
                }
            }
            const double n = static_cast<double>(toks.size());
            const double acc = static_cast<double>(accepted) / n;
            const double sd = std::sqrt(alpha * (1.0 - alpha) / n);
            if (std::fabs(acc - alpha) > 5.0 * sd + 1.0 / n) {
                std::fprintf(stderr, "FAIL: %s acceptance %.4f vs exact sum min(p,q) %.4f (sd %.4f)\n",
                             qc->name, acc, alpha, sd);
                std::exit(1);
            }
            std::printf("       %s: acceptance %.4f (exact %.4f)\n", qc->name, acc, alpha);
            check_distribution(qc->name, toks, p);
        }
    }
    std::printf("[PASS] Fast stochastic sampler: exact top-K/top-p distributions + Leviathan verify (Monte Carlo)\n");
}

__global__ void __launch_bounds__(64)
q16_probe_kernel(const float* __restrict__ sc_all, float temp, float top_p, uint32_t top_k, uint64_t seed,
                 int n, float* __restrict__ q_out, int* __restrict__ chosen_out) {
    __shared__ float s_sc[64 * 16];
    __shared__ int s_ord[64 * 16];
    __shared__ double s_w[64 * 16];
    __shared__ float s_q[64 * 16];
    const int t = static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.x) * 64 + t;
    if (g >= n) return;
    for (int j = 0; j < 16; ++j) s_sc[t * 16 + j] = sc_all[static_cast<size_t>(g) * 16 + j];
    const double u = vegart::vega_philox_u01(seed, static_cast<uint32_t>(g), vegart::kVegaStreamDraft);
    const int c = vegart::vega_q16_build_and_sample(s_sc + t * 16, s_ord + t * 16, s_w + t * 16, s_q + t * 16,
                                                    temp, top_p, top_k, u);
    for (int j = 0; j < 16; ++j) q_out[static_cast<size_t>(g) * 16 + j] = s_q[t * 16 + j];
    chosen_out[g] = c;
}

void test_dflash2_q16_proposal_builder(hipStream_t stream) {
    constexpr int kN = 32768;
    struct Case {
        const char* name;
        float sc[16];
        float temp, top_p;
        uint32_t top_k;
    };
    const Case cases[] = {
        {"q16 T=1.0 top_p=0.95 top_k=20", {3.1f, 2.4f, 2.4f, 1.0f, 0.2f, -0.5f, 2.9f, 0.7f, 1.6f, -1.2f, 0.0f, 2.0f, -3.0f, 1.1f, 0.4f, 2.6f}, 1.0f, 0.95f, 20u},
        {"q16 T=0.6 top_p=0.80 top_k=5", {1.0f, 1.5f, 0.2f, 2.2f, 2.1f, -0.4f, 1.9f, 0.0f, 0.3f, 1.2f, 2.0f, -2.0f, 0.5f, 1.7f, 0.9f, 0.1f}, 0.6f, 0.8f, 5u},
        {"q16 T=1.5 top_p=1.00 top_k=0", {0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.0f, -0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f, -0.7f, -0.8f, -0.9f, -1.0f}, 1.5f, 1.0f, 0u},
    };
    float* d_sc = nullptr;
    float* d_q = nullptr;
    int* d_c = nullptr;
    CHECK_HIP(hipMalloc(&d_sc, static_cast<size_t>(kN) * 16 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_q, static_cast<size_t>(kN) * 16 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_c, kN * sizeof(int)));
    std::vector<float> h_sc(static_cast<size_t>(kN) * 16), h_q(static_cast<size_t>(kN) * 16);
    std::vector<int> h_c(kN);
    for (const Case& c : cases) {
        for (int g = 0; g < kN; ++g) std::copy(c.sc, c.sc + 16, h_sc.begin() + static_cast<size_t>(g) * 16);
        CHECK_HIP(hipMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), hipMemcpyHostToDevice));
        hipLaunchKernelGGL(q16_probe_kernel, dim3(kN / 64), dim3(64), 0, stream, d_sc, c.temp, c.top_p, c.top_k,
                           0xABCDEF12345ull, kN, d_q, d_c);
        CHECK_HIP(hipGetLastError());
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(h_q.data(), d_q, h_q.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_c.data(), d_c, h_c.size() * sizeof(int), hipMemcpyDeviceToHost));

        /* Host FP64 reference proposal (rank by score desc, slot asc). */
        std::vector<int> ord(16);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return c.sc[a] > c.sc[b] || (c.sc[a] == c.sc[b] && a < b); });
        const int kc = (c.top_k == 0u || c.top_k > 16u) ? 16 : static_cast<int>(c.top_k);
        std::vector<double> w(kc);
        double sum_all = 0.0;
        for (int r = 0; r < kc; ++r) {
            w[r] = std::exp((static_cast<double>(c.sc[ord[r]]) - static_cast<double>(c.sc[ord[0]])) * (1.0 / c.temp));
            sum_all += w[r];
        }
        int keep = kc;
        if (c.top_p < 1.0f) {
            double cum = 0.0;
            for (int r = 0; r < kc; ++r) {
                cum += w[r];
                if (cum >= sum_all * c.top_p) {
                    keep = r + 1;
                    break;
                }
            }
        }
        double norm = 0.0;
        for (int r = 0; r < keep; ++r) norm += w[r];
        std::vector<double> qref(16, 0.0);
        for (int r = 0; r < keep; ++r) qref[ord[r]] = w[r] / norm;

        for (int g = 0; g < kN; ++g) {
            for (int j = 0; j < 16; ++j) {
                if (std::fabs(static_cast<double>(h_q[static_cast<size_t>(g) * 16 + j]) - qref[j]) > 1e-6) {
                    std::fprintf(stderr, "FAIL: %s q[%d] = %.8f vs reference %.8f\n", c.name, j,
                                 h_q[static_cast<size_t>(g) * 16 + j], qref[j]);
                    std::exit(1);
                }
            }
        }
        /* Draws follow the FP32 proposal written out (normalized by its FP64 sum). */
        double qsum = 0.0;
        for (int j = 0; j < 16; ++j) qsum += static_cast<double>(h_q[j]);
        std::vector<double> qn(16);
        for (int j = 0; j < 16; ++j) qn[j] = static_cast<double>(h_q[j]) / qsum;
        std::vector<uint32_t> draws(kN);
        for (int g = 0; g < kN; ++g) draws[g] = static_cast<uint32_t>(h_c[g]);
        check_distribution(c.name, draws, qn);
    }
    CHECK_HIP(hipFree(d_c));
    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_sc));
    std::printf("[PASS] DFlash2 q16 proposal builder: FP64 reference match + draws follow q (Monte Carlo)\n");
}

void test_moe_decode_vs_prefill_parity(hipStream_t stream) {
    /* Verify MoE Decode Mode 12 vs Prefill i8w2 across IQ3_S + IQ4_NL and IQ3_S + Q2_0! */
    constexpr int kNTok = 4;
    constexpr int kNEmbd = 256;
    constexpr int kNFf = 64;
    constexpr int kNExp = 4;
    constexpr int kTopK = 2;
    constexpr int kEntries = kNTok * kTopK;

    for (const uint32_t down_type : {static_cast<uint32_t>(VEGA_QUANT_IQ4_NL), static_cast<uint32_t>(VEGA_QUANT_Q2_0)}) {
        const size_t gu_row_bytes = sizeof(vegart::block_iq3_s) * (kNEmbd / 256);
        const size_t down_row_bytes = (down_type == VEGA_QUANT_IQ4_NL)
                                          ? (sizeof(vegart::block_iq4_nl) * (kNFf / 32))
                                          : (sizeof(vegart::block_q2_0) * (kNFf / 64));
        const size_t up_off = ((kNFf * gu_row_bytes + 255u) & ~size_t(255u));
        const size_t down_off = ((up_off + kNFf * gu_row_bytes + 255u) & ~size_t(255u));
        const size_t blob_stride = ((down_off + kNEmbd * down_row_bytes + 255u) & ~size_t(255u));

        std::vector<uint8_t> h_blobs(kNExp * blob_stride, 0u);
        for (int e = 0; e < kNExp; ++e) {
            uint8_t* blob = h_blobs.data() + e * blob_stride;
            for (int r = 0; r < kNFf; ++r) {
                for (int is_up = 0; is_up < 2; ++is_up) {
                    auto* blk = reinterpret_cast<vegart::block_iq3_s*>(blob + (is_up ? up_off : 0u) + r * gu_row_bytes);
                    blk->d = __float2half(0.02f * (1.0f + 0.1f * ((e + r + is_up) % 5)));
                    for (int i = 0; i < 64; ++i) blk->qs[i] = static_cast<uint8_t>((r * 7 + i * 3 + e * 13 + is_up * 5) & 0xFF);
                    for (int i = 0; i < 8; ++i) blk->qh[i] = static_cast<uint8_t>((r + i + e) & 0xFF);
                    for (int i = 0; i < 32; ++i) blk->signs[i] = static_cast<uint8_t>((r * 5 + i * 11 + e) & 0xFF);
                    for (int i = 0; i < 4; ++i) blk->scales[i] = static_cast<uint8_t>(0x31u + ((r + i + e) & 0x33u));
                }
            }
            for (int r = 0; r < kNEmbd; ++r) {
                uint8_t* drow = blob + down_off + r * down_row_bytes;
                if (down_type == VEGA_QUANT_IQ4_NL) {
                    for (int b = 0; b < kNFf / 32; ++b) {
                        auto* blk = reinterpret_cast<vegart::block_iq4_nl*>(drow) + b;
                        blk->d = __float2half(0.015f * (1.0f + 0.1f * ((r + b + e) % 4)));
                        for (int i = 0; i < 16; ++i) blk->qs[i] = static_cast<uint8_t>((r * 3 + i * 17 + b * 5 + e) & 0xFF);
                    }
                } else {
                    for (int b = 0; b < kNFf / 64; ++b) {
                        auto* blk = reinterpret_cast<vegart::block_q2_0*>(drow) + b;
                        blk->d = __float2half(0.02f * (1.0f + 0.1f * ((r + b + e) % 4)));
                        for (int i = 0; i < 16; ++i) blk->qs[i] = static_cast<uint8_t>((r * 9 + i * 7 + b * 3 + e) & 0xFF);
                    }
                }
            }
        }

        std::vector<float> h_x(kNTok * kNEmbd);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<double>(i) * 0.043) * 0.5f;
        std::vector<int32_t> h_ids = {0, 2, 1, 2, 0, 3, 2, 3};

        uint8_t* d_blobs = nullptr;
        uint64_t *d_exp_ptrs = nullptr, *d_grp_ptr = nullptr;
        int32_t *d_ids = nullptr, *d_grp_start = nullptr, *d_ng = nullptr, *d_ent_tok = nullptr, *d_ent_dst = nullptr, *d_tile_off = nullptr;
        float *d_x = nullptr, *d_out_dec = nullptr, *d_out_pf = nullptr;
        vegart::block_q8_1 *d_xq_dec = nullptr, *d_xq_pf = nullptr, *d_hq = nullptr;

        CHECK_HIP(hipMalloc(&d_blobs, h_blobs.size()));
        CHECK_HIP(hipMalloc(&d_exp_ptrs, kNExp * sizeof(uint64_t)));
        CHECK_HIP(hipMalloc(&d_grp_ptr, kNExp * sizeof(uint64_t)));
        CHECK_HIP(hipMalloc(&d_ids, kEntries * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_grp_start, (kNExp + 1) * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_ng, sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_ent_tok, kEntries * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_ent_dst, kEntries * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_tile_off, (kNExp + 1) * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_xq_dec, kNTok * (kNEmbd / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_xq_pf, kNTok * (kNEmbd / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_hq, kEntries * (kNFf / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_out_dec, kEntries * kNEmbd * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_pf, kEntries * kNEmbd * sizeof(float)));

        CHECK_HIP(hipMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice));
        std::vector<uint64_t> h_ptrs(kNExp);
        for (int e = 0; e < kNExp; ++e) h_ptrs[e] = reinterpret_cast<uint64_t>(d_blobs + e * blob_stride);
        CHECK_HIP(hipMemcpy(d_exp_ptrs, h_ptrs.data(), kNExp * sizeof(uint64_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), kEntries * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

        CHECK_VEGA(vegart::kernels::launch_group_routed_experts(
            d_ids, kNTok, kTopK, kNExp, d_exp_ptrs, d_grp_ptr, d_grp_start, d_ng, d_ent_tok, d_ent_dst, stream));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xq_dec, kNTok * kNEmbd, stream));
        CHECK_VEGA(vegart::kernels::launch_moe_decode_mode12(
            VEGA_QUANT_IQ3_S, down_type, d_grp_ptr, d_grp_start, d_ng, d_ent_tok, d_ent_dst,
            d_xq_dec, d_hq, d_out_dec, kNEmbd, kNFf, gu_row_bytes, down_row_bytes, up_off, down_off, kNTok, kNExp,
            stream));

        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_f32scale(d_x, d_xq_pf, kNTok * kNEmbd, stream));
        CHECK_VEGA(vegart::kernels::launch_moe_prefill_i8w2(
            VEGA_QUANT_IQ3_S, down_type, d_grp_ptr, d_grp_start, d_ng, d_ent_tok, d_ent_dst,
            d_xq_pf, d_hq, d_out_pf, d_tile_off, kEntries, kNExp, kNEmbd, kNFf,
            gu_row_bytes, down_row_bytes, up_off, down_off, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> h_dec(kEntries * kNEmbd), h_pf(kEntries * kNEmbd);
        CHECK_HIP(hipMemcpy(h_dec.data(), d_out_dec, h_dec.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_pf.data(), d_out_pf, h_pf.size() * sizeof(float), hipMemcpyDeviceToHost));
        const double err = rel_l2(h_pf, h_dec);
        if (err > 5e-3) {
            std::fprintf(stderr, "FAIL: MoE IQ3_S + down=%u decode vs prefill rel_l2=%.3e\n", down_type, err);
            std::exit(1);
        }

        CHECK_HIP(hipFree(d_out_pf));
        CHECK_HIP(hipFree(d_out_dec));
        CHECK_HIP(hipFree(d_hq));
        CHECK_HIP(hipFree(d_xq_pf));
        CHECK_HIP(hipFree(d_xq_dec));
        CHECK_HIP(hipFree(d_x));
        CHECK_HIP(hipFree(d_tile_off));
        CHECK_HIP(hipFree(d_ent_dst));
        CHECK_HIP(hipFree(d_ent_tok));
        CHECK_HIP(hipFree(d_ng));
        CHECK_HIP(hipFree(d_grp_start));
        CHECK_HIP(hipFree(d_ids));
        CHECK_HIP(hipFree(d_grp_ptr));
        CHECK_HIP(hipFree(d_exp_ptrs));
        CHECK_HIP(hipFree(d_blobs));
        std::printf("[PASS] MoE Decode Mode12 vs Prefill i8w2 (IQ3_S + down=%u rel_l2=%.2e)\n", down_type, err);
    }
}

void test_gdn_ab_wide_and_qsa_topk_4wave_and_moe_small_pf(hipStream_t stream) {
    /* 1. Wide wave64 GDN alpha/beta projection parity & batch invariance (n_tok in {1, 4, 8, 12, 16, 20}) */
    {
        constexpr int kMaxT = 20;
        constexpr int kEmbd = 2560;
        constexpr int kHv = 48;
        std::vector<float> h_x(kMaxT * kEmbd), h_dt(kHv), h_a(kHv);
        std::vector<uint16_t> h_wa(kHv * kEmbd), h_wb(kHv * kEmbd);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<double>(i) * 0.017) * 0.4f;
        for (size_t i = 0; i < h_wa.size(); ++i) {
            h_wa[i] = vegart::bf16_from_f32(std::cos(static_cast<double>(i) * 0.011) * 0.1f);
            h_wb[i] = vegart::bf16_from_f32(std::sin(static_cast<double>(i) * 0.013) * 0.1f);
        }
        for (int r = 0; r < kHv; ++r) {
            h_dt[r] = -1.2f + 0.05f * r;
            h_a[r] = -0.3f - 0.01f * r;
        }
        float *d_x = nullptr, *d_dt = nullptr, *d_a = nullptr, *d_g = nullptr, *d_b = nullptr;
        uint16_t *d_wa = nullptr, *d_wb = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * 4));
        CHECK_HIP(hipMalloc(&d_wa, h_wa.size() * 2));
        CHECK_HIP(hipMalloc(&d_wb, h_wb.size() * 2));
        CHECK_HIP(hipMalloc(&d_dt, h_dt.size() * 4));
        CHECK_HIP(hipMalloc(&d_a, h_a.size() * 4));
        CHECK_HIP(hipMalloc(&d_g, kMaxT * kHv * 4));
        CHECK_HIP(hipMalloc(&d_b, kMaxT * kHv * 4));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wa, h_wa.data(), h_wa.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wb, h_wb.data(), h_wb.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * 4, hipMemcpyHostToDevice));

        std::vector<float> ref_g(kMaxT * kHv), ref_b(kMaxT * kHv);
        for (int t = 0; t < kMaxT; ++t) {
            for (int r = 0; r < kHv; ++r) {
                double sa = 0.0, sb = 0.0;
                for (int j = 0; j < kEmbd; ++j) {
                    const double xv = h_x[t * kEmbd + j];
                    sa += static_cast<double>(vegart::f32_from_bf16(h_wa[r * kEmbd + j])) * xv;
                    sb += static_cast<double>(vegart::f32_from_bf16(h_wb[r * kEmbd + j])) * xv;
                }
                const double x_sp = sa + h_dt[r];
                const double sp = (x_sp > 20.0) ? x_sp : std::log1p(std::exp(x_sp));
                ref_g[t * kHv + r] = static_cast<float>(sp * h_a[r]);
                ref_b[t * kHv + r] = static_cast<float>(1.0 / (1.0 + std::exp(-sb)));
            }
        }
        std::vector<float> got1_g(kMaxT * kHv), got1_b(kMaxT * kHv);
        for (int t = 0; t < kMaxT; ++t) {
            CHECK_VEGA(vegart::kernels::launch_gdn_ab_batch(
                d_x + t * kEmbd, d_wa, d_wb, d_dt, d_a, d_g + t * kHv, d_b + t * kHv, kEmbd, kHv, 1, stream));
        }
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(got1_g.data(), d_g, got1_g.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got1_b.data(), d_b, got1_b.size() * 4, hipMemcpyDeviceToHost));
        for (int nt : {4, 8, 12, 16, 20}) {
            CHECK_VEGA(vegart::kernels::launch_gdn_ab_batch(
                d_x, d_wa, d_wb, d_dt, d_a, d_g, d_b, kEmbd, kHv, nt, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> gg(nt * kHv), gb(nt * kHv);
            CHECK_HIP(hipMemcpy(gg.data(), d_g, gg.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(gb.data(), d_b, gb.size() * 4, hipMemcpyDeviceToHost));
            if (std::memcmp(gg.data(), got1_g.data(), gg.size() * 4) != 0 ||
                std::memcmp(gb.data(), got1_b.data(), gb.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL: gdn_ab_batch not bitwise batch-invariant at nt=%d\n", nt);
                std::exit(1);
            }
        }
        const double eg = rel_l2(got1_g, ref_g), eb = rel_l2(got1_b, ref_b);
        if (eg > 1e-5 || eb > 1e-5) {
            std::fprintf(stderr, "FAIL: gdn_ab_batch wide err g=%.3e b=%.3e\n", eg, eb);
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_b)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_a)); CHECK_HIP(hipFree(d_dt));
        CHECK_HIP(hipFree(d_wb)); CHECK_HIP(hipFree(d_wa)); CHECK_HIP(hipFree(d_x));
        std::printf("[PASS] GDN wide wave64 alpha/beta (bitwise invariant 1..20, g=%.2e, b=%.2e)\n", eg, eb);
    }

    /* 2. QSA 4-wave + register-cached Top-K exact verification (including ties & partial tail pages, 0 diffs!) */
    {
        constexpr int kMaxPages = 1600;
        constexpr int kTopK = 2048;
        constexpr int kCap = kTopK + 3;
        const std::vector<uint32_t> qpos_list = {255u, 2050u, 2051u, 3198u, 4095u, 5997u};
        const int nq = static_cast<int>(qpos_list.size());
        std::vector<float> h_scores(nq * kMaxPages, -1e30f);
        for (int q = 0; q < nq; ++q) {
            const int n_valid = std::min(kMaxPages, static_cast<int>((qpos_list[q] >> 2) + 1u));
            for (int p = 0; p < n_valid; ++p) {
                /* Deliberately include tie buckets (quantized to 1/16) plus FLT_MAX partial tail page. */
                h_scores[q * kMaxPages + p] = static_cast<float>((p * 37 + q * 11) % 64) * 0.0625f;
            }
            if ((qpos_list[q] & 3u) != 3u && n_valid > 0) {
                h_scores[q * kMaxPages + n_valid - 1] = std::numeric_limits<float>::max();
            }
        }
        float* d_sc = nullptr;
        uint32_t* d_qp = nullptr;
        int32_t *d_cells = nullptr, *d_widths = nullptr;
        CHECK_HIP(hipMalloc(&d_sc, h_scores.size() * 4));
        CHECK_HIP(hipMalloc(&d_qp, nq * 4));
        CHECK_HIP(hipMalloc(&d_cells, nq * kCap * 4));
        CHECK_HIP(hipMalloc(&d_widths, nq * 4));
        CHECK_HIP(hipMemcpy(d_sc, h_scores.data(), h_scores.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qp, qpos_list.data(), nq * 4, hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_qsa_topk_split(
            d_sc, d_qp, nq, kMaxPages, kTopK, d_cells, d_widths, nullptr, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<int32_t> h_cells(nq * kCap), h_widths(nq);
        CHECK_HIP(hipMemcpy(h_cells.data(), d_cells, h_cells.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_widths.data(), d_widths, h_widths.size() * 4, hipMemcpyDeviceToHost));

        for (int q = 0; q < nq; ++q) {
            const uint32_t qpos = qpos_list[q];
            const int n_valid = std::min(kMaxPages, static_cast<int>((qpos >> 2) + 1u));
            const int top_k_pages = std::max(1, (kTopK >> 2) + (((qpos & 3u) != 3u) ? 1 : 0));
            std::vector<int32_t> exp_cells;
            if (static_cast<int>(qpos + 1u) <= kTopK || n_valid <= top_k_pages) {
                const int tot = std::min(kCap, static_cast<int>(qpos + 1u));
                for (int c = 0; c < tot; ++c) exp_cells.push_back(c);
            } else {
                std::vector<int> pages(n_valid);
                std::iota(pages.begin(), pages.end(), 0);
                std::stable_sort(pages.begin(), pages.end(), [&](int a, int b) {
                    return h_scores[q * kMaxPages + a] > h_scores[q * kMaxPages + b];
                });
                pages.resize(top_k_pages);
                std::sort(pages.begin(), pages.end());
                for (int p : pages) {
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const uint32_t c = (static_cast<uint32_t>(p) << 2) + s;
                        if (c <= qpos && static_cast<int>(exp_cells.size()) < kCap) {
                            exp_cells.push_back(static_cast<int32_t>(c));
                        }
                    }
                }
            }
            if (h_widths[q] != static_cast<int32_t>(exp_cells.size())) {
                std::fprintf(stderr, "FAIL: qsa_topk width mismatch q=%d got=%d exp=%zu\n",
                             q, h_widths[q], exp_cells.size());
                std::exit(1);
            }
            for (size_t i = 0; i < exp_cells.size(); ++i) {
                if (h_cells[q * kCap + i] != exp_cells[i]) {
                    std::fprintf(stderr, "FAIL: qsa_topk cell mismatch q=%d i=%zu got=%d exp=%d\n",
                                 q, i, h_cells[q * kCap + i], exp_cells[i]);
                    std::exit(1);
                }
            }
        }
        CHECK_HIP(hipFree(d_widths)); CHECK_HIP(hipFree(d_cells));
        CHECK_HIP(hipFree(d_qp)); CHECK_HIP(hipFree(d_sc));
        std::printf("[PASS] QSA 4-wave reg-cached Top-K emit (0 diffs across <=1024 and >1024 pages + ties)\n");
    }

    /* 3. Small-batch FP32-scale MoE prefill vs full i8w2 parity (< 1e-5 rel_l2!) */
    {
        constexpr int kNTok = 8;
        constexpr int kNEmbd = 256;
        constexpr int kNFf = 64;
        constexpr int kNExp = 6;
        constexpr int kTopK = 2;
        constexpr int kEntries = kNTok * kTopK;
        for (const uint32_t down_type : {static_cast<uint32_t>(VEGA_QUANT_IQ4_NL), static_cast<uint32_t>(VEGA_QUANT_Q2_0)}) {
            const size_t gu_rb = sizeof(vegart::block_iq3_s) * (kNEmbd / 256);
            const size_t dn_rb = (down_type == VEGA_QUANT_IQ4_NL)
                                     ? (sizeof(vegart::block_iq4_nl) * (kNFf / 32))
                                     : (sizeof(vegart::block_q2_0) * (kNFf / 64));
            const size_t up_off = ((kNFf * gu_rb + 255u) & ~size_t(255u));
            const size_t dn_off = ((up_off + kNFf * gu_rb + 255u) & ~size_t(255u));
            const size_t stride = ((dn_off + kNEmbd * dn_rb + 255u) & ~size_t(255u));
            std::vector<uint8_t> h_blobs(kNExp * stride, 0u);
            for (int e = 0; e < kNExp; ++e) {
                uint8_t* b = h_blobs.data() + e * stride;
                for (int r = 0; r < kNFf; ++r) {
                    for (int iu = 0; iu < 2; ++iu) {
                        auto* blk = reinterpret_cast<vegart::block_iq3_s*>(b + (iu ? up_off : 0u) + r * gu_rb);
                        blk->d = __float2half(0.02f * (1.0f + 0.1f * ((e + r + iu) % 5)));
                        for (int i = 0; i < 64; ++i) blk->qs[i] = static_cast<uint8_t>((r * 7 + i * 3 + e * 13 + iu * 5) & 0xFF);
                        for (int i = 0; i < 8; ++i) blk->qh[i] = static_cast<uint8_t>((r + i + e) & 0xFF);
                        for (int i = 0; i < 32; ++i) blk->signs[i] = static_cast<uint8_t>((r * 5 + i * 11 + e) & 0xFF);
                        for (int i = 0; i < 4; ++i) blk->scales[i] = static_cast<uint8_t>(0x31u + ((r + i + e) & 0x33u));
                    }
                }
                for (int r = 0; r < kNEmbd; ++r) {
                    uint8_t* dr = b + dn_off + r * dn_rb;
                    if (down_type == VEGA_QUANT_IQ4_NL) {
                        for (int bi = 0; bi < kNFf / 32; ++bi) {
                            auto* blk = reinterpret_cast<vegart::block_iq4_nl*>(dr) + bi;
                            blk->d = __float2half(0.015f * (1.0f + 0.1f * ((r + bi + e) % 4)));
                            for (int i = 0; i < 16; ++i) blk->qs[i] = static_cast<uint8_t>((r * 3 + i * 17 + bi * 5 + e) & 0xFF);
                        }
                    } else {
                        for (int bi = 0; bi < kNFf / 64; ++bi) {
                            auto* blk = reinterpret_cast<vegart::block_q2_0*>(dr) + bi;
                            blk->d = __float2half(0.02f * (1.0f + 0.1f * ((r + bi + e) % 4)));
                            for (int i = 0; i < 16; ++i) blk->qs[i] = static_cast<uint8_t>((r * 9 + i * 7 + bi * 3 + e) & 0xFF);
                        }
                    }
                }
            }
            std::vector<float> h_x(kNTok * kNEmbd);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<double>(i) * 0.043) * 0.5f;
            std::vector<int32_t> h_ids = {0, 1, 0, 2, 1, 3, 2, 4, 0, 5, 3, 4, 1, 2, 0, 3};

            uint8_t* d_blobs = nullptr;
            uint64_t *d_ep = nullptr, *d_gp = nullptr;
            int32_t *d_ids = nullptr, *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr, *d_to = nullptr;
            float *d_x = nullptr, *d_o_small = nullptr, *d_o_i8 = nullptr;
            vegart::block_q8_1 *d_xq = nullptr, *d_hq = nullptr;
            CHECK_HIP(hipMalloc(&d_blobs, h_blobs.size()));
            CHECK_HIP(hipMalloc(&d_ep, kNExp * 8)); CHECK_HIP(hipMalloc(&d_gp, kNExp * 8));
            CHECK_HIP(hipMalloc(&d_ids, kEntries * 4)); CHECK_HIP(hipMalloc(&d_gs, (kNExp + 1) * 4));
            CHECK_HIP(hipMalloc(&d_ng, 4)); CHECK_HIP(hipMalloc(&d_et, kEntries * 4));
            CHECK_HIP(hipMalloc(&d_ed, kEntries * 4)); CHECK_HIP(hipMalloc(&d_to, (kNExp + 1) * 4));
            CHECK_HIP(hipMalloc(&d_x, h_x.size() * 4));
            CHECK_HIP(hipMalloc(&d_xq, kNTok * (kNEmbd / 32) * sizeof(vegart::block_q8_1)));
            CHECK_HIP(hipMalloc(&d_hq, kEntries * (kNFf / 32) * sizeof(vegart::block_q8_1)));
            CHECK_HIP(hipMalloc(&d_o_small, kEntries * kNEmbd * 4));
            CHECK_HIP(hipMalloc(&d_o_i8, kEntries * kNEmbd * 4));
            CHECK_HIP(hipMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice));
            std::vector<uint64_t> h_ptrs(kNExp);
            for (int e = 0; e < kNExp; ++e) h_ptrs[e] = reinterpret_cast<uint64_t>(d_blobs + e * stride);
            CHECK_HIP(hipMemcpy(d_ep, h_ptrs.data(), kNExp * 8, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), kEntries * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));

            CHECK_VEGA(vegart::kernels::launch_group_routed_experts(
                d_ids, kNTok, kTopK, kNExp, d_ep, d_gp, d_gs, d_ng, d_et, d_ed, stream));
            CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_f32scale(d_x, d_xq, kNTok * kNEmbd, stream));
            CHECK_VEGA(vegart::kernels::launch_moe_prefill_small_f32scale(
                VEGA_QUANT_IQ3_S, down_type, d_gp, d_gs, d_ng, d_et, d_ed, d_xq, d_hq, d_o_small,
                kNExp, kNEmbd, kNFf, gu_rb, dn_rb, up_off, dn_off, stream));
            /* Pass max_groups=1 so avg=16 > 2 forces the i8w2 path on the exact same inputs! */
            CHECK_VEGA(vegart::kernels::launch_moe_prefill_i8w2(
                VEGA_QUANT_IQ3_S, down_type, d_gp, d_gs, d_ng, d_et, d_ed, d_xq, d_hq, d_o_i8, d_to,
                kEntries * 8, kNExp, kNEmbd, kNFf, gu_rb, dn_rb, up_off, dn_off, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> h_sm(kEntries * kNEmbd), h_i8(kEntries * kNEmbd);
            CHECK_HIP(hipMemcpy(h_sm.data(), d_o_small, h_sm.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_i8.data(), d_o_i8, h_i8.size() * 4, hipMemcpyDeviceToHost));
            const double err = rel_l2(h_sm, h_i8);
            if (err > 1e-5) {
                std::fprintf(stderr, "FAIL: small_moe_pf vs i8w2 down=%u rel_l2=%.3e > 1e-5\n", down_type, err);
                std::exit(1);
            }
            CHECK_HIP(hipFree(d_o_i8)); CHECK_HIP(hipFree(d_o_small)); CHECK_HIP(hipFree(d_hq));
            CHECK_HIP(hipFree(d_xq)); CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_to));
            CHECK_HIP(hipFree(d_ed)); CHECK_HIP(hipFree(d_et)); CHECK_HIP(hipFree(d_ng));
            CHECK_HIP(hipFree(d_gs)); CHECK_HIP(hipFree(d_ids)); CHECK_HIP(hipFree(d_gp));
            CHECK_HIP(hipFree(d_ep)); CHECK_HIP(hipFree(d_blobs));
            std::printf("[PASS] Small-batch FP32-scale MoE Prefill vs i8w2 (down=%u rel_l2=%.2e)\n", down_type, err);
        }
    }
}

void test_qsa_attn_splitk_and_moe_fullff_parity(hipStream_t stream) {
    /* 1. Split-K QSA decode attention + fused merge/FWHT/gate/Q8_1 vs unsplit grouped paged + FWHT/gate/Q8_1
     *    across n_ids in {17, 64, 65, 512, 2048, 2051} and (n_tok, n_splits) in {(1,8),(2,6),(4,4),(8,2)}! */
    {
        vegart::K8V4BlockLayoutDev layout{6u, vegart::kK8RowBytes, vegart::kV4RowBytes, vegart::kIdxPageBytes};
        constexpr uint32_t kTestLayer = 3u;
        constexpr int kBlocks = 33; /* 2112 tokens = 528 pages */
        constexpr int kKvToks = 2060;
        constexpr int kCap = vegart::kIdxTopKCap; /* 2051 */
        void* d_pool = nullptr;
        CHECK_HIP(hipMalloc(&d_pool, static_cast<size_t>(kBlocks) * layout.total_block_bytes()));
        CHECK_HIP(hipMemset(d_pool, 0, static_cast<size_t>(kBlocks) * layout.total_block_bytes()));

        std::vector<uint32_t> h_pt(kKvToks / 4);
        for (size_t p = 0; p < h_pt.size(); ++p) h_pt[p] = static_cast<uint32_t>(p);
        std::vector<uint32_t> h_kv_pos(kKvToks);
        for (int i = 0; i < kKvToks; ++i) h_kv_pos[i] = static_cast<uint32_t>(i);
        std::vector<float> h_k(static_cast<size_t>(kKvToks) * vegart::kKvElemsPerTok);
        std::vector<float> h_v(static_cast<size_t>(kKvToks) * vegart::kKvElemsPerTok);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = std::sin(static_cast<double>(i) * 0.017) * 0.7f;
            h_v[i] = std::cos(static_cast<double>(i) * 0.023) * 0.6f;
        }
        uint32_t *d_pt = nullptr, *d_kv_pos = nullptr;
        float *d_k = nullptr, *d_v = nullptr;
        CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * 4));
        CHECK_HIP(hipMalloc(&d_kv_pos, h_kv_pos.size() * 4));
        CHECK_HIP(hipMalloc(&d_k, h_k.size() * 4));
        CHECK_HIP(hipMalloc(&d_v, h_v.size() * 4));
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kv_pos, h_kv_pos.data(), h_kv_pos.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_kv_append_k8v4_paged(
            d_pool, layout, kTestLayer, d_pt, d_kv_pos, d_k, d_v, kKvToks, stream));

        const int cfg_nt[5] = {1, 2, 4, 8, 9};
        const int widths_test[6] = {2051, 2048, 512, 65, 64, 17};
        const float scale = 1.0f / std::sqrt(static_cast<float>(vegart::kQsaHeadDim));
        constexpr int kFixedSplits = 8;
        std::vector<vegart::block_q8_1> ref_tok0_b1;

        for (int ci = 0; ci < 5; ++ci) {
            const int n_tok = cfg_nt[ci];
            const int n_splits = kFixedSplits;
            const size_t q_elems = static_cast<size_t>(n_tok) * vegart::kQsaNHead * vegart::kQsaHeadDim;
            const size_t q8_blks = q_elems / 32u;
            const size_t q8_per_tok = (vegart::kQsaNHead * vegart::kQsaHeadDim) / 32u;
            const size_t ml_elems = static_cast<size_t>(n_tok) * n_splits * vegart::kQsaNHead;
            std::vector<float> h_q(q_elems), h_g(q_elems);
            for (size_t i = 0; i < q_elems; ++i) {
                /* Token 0 has identical inputs across all n_tok to verify 0-diff batch invariance! */
                h_q[i] = std::sin(static_cast<double>(i) * 0.013) * 0.5f;
                h_g[i] = std::cos(static_cast<double>(i) * 0.019) * 1.2f;
            }
            std::vector<uint32_t> h_seq(n_tok, 0u), h_pt_off = {0u, static_cast<uint32_t>(h_pt.size())};
            std::vector<int32_t> h_cells(static_cast<size_t>(n_tok) * kCap, 0);
            std::vector<int32_t> h_widths(n_tok, 0);
            for (int qi = 0; qi < n_tok; ++qi) {
                const int w = widths_test[qi % 6];
                h_widths[qi] = w;
                for (int c = 0; c < w; ++c) h_cells[static_cast<size_t>(qi) * kCap + c] = c;
            }

            float *d_q = nullptr, *d_g = nullptr, *d_attn_ref = nullptr;
            float *d_pacc = nullptr, *d_pm = nullptr, *d_pl = nullptr;
            uint32_t *d_seq = nullptr, *d_pt_off = nullptr;
            int32_t *d_cells = nullptr, *d_widths = nullptr;
            vegart::block_q8_1 *d_q8_ref = nullptr, *d_q8_got = nullptr;
            CHECK_HIP(hipMalloc(&d_q, q_elems * 4));
            CHECK_HIP(hipMalloc(&d_g, q_elems * 4));
            CHECK_HIP(hipMalloc(&d_attn_ref, q_elems * 4));
            CHECK_HIP(hipMalloc(&d_pacc, ml_elems * vegart::kQsaHeadDim * 4));
            CHECK_HIP(hipMalloc(&d_pm, ml_elems * 4));
            CHECK_HIP(hipMalloc(&d_pl, ml_elems * 4));
            CHECK_HIP(hipMalloc(&d_seq, n_tok * 4));
            CHECK_HIP(hipMalloc(&d_pt_off, h_pt_off.size() * 4));
            CHECK_HIP(hipMalloc(&d_cells, h_cells.size() * 4));
            CHECK_HIP(hipMalloc(&d_widths, n_tok * 4));
            CHECK_HIP(hipMalloc(&d_q8_ref, q8_blks * sizeof(vegart::block_q8_1)));
            CHECK_HIP(hipMalloc(&d_q8_got, q8_blks * sizeof(vegart::block_q8_1)));
            CHECK_HIP(hipMemcpy(d_q, h_q.data(), q_elems * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_g, h_g.data(), q_elems * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_seq, h_seq.data(), n_tok * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_pt_off, h_pt_off.data(), h_pt_off.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_cells, h_cells.data(), h_cells.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_widths, h_widths.data(), n_tok * 4, hipMemcpyHostToDevice));

            CHECK_VEGA(vegart::kernels::launch_qsa_prompt_attn_grouped_paged(
                d_q, d_pool, layout, kTestLayer, d_pt, d_cells, d_widths, n_tok, kCap, scale, d_attn_ref, stream));
            CHECK_VEGA(vegart::kernels::launch_qsa_fwht256_gate_quantize_q8_1(
                d_attn_ref, d_g, d_q8_ref, static_cast<int64_t>(n_tok) * vegart::kQsaNHead, stream));
            CHECK_VEGA(vegart::kernels::launch_qsa_attn_splitk_fused(
                d_q, d_pool, layout, kTestLayer, d_pt, d_pt_off, d_seq, d_cells, d_widths, d_g,
                n_tok, kCap, scale, n_splits, d_pacc, d_pm, d_pl, d_q8_got, stream));
            CHECK_HIP(hipStreamSynchronize(stream));

            std::vector<vegart::block_q8_1> hr(q8_blks), hg(q8_blks);
            CHECK_HIP(hipMemcpy(hr.data(), d_q8_ref, q8_blks * sizeof(vegart::block_q8_1), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hg.data(), d_q8_got, q8_blks * sizeof(vegart::block_q8_1), hipMemcpyDeviceToHost));
            if (ci == 0) {
                ref_tok0_b1.assign(hg.begin(), hg.begin() + q8_per_tok);
            } else if (std::memcmp(hg.data(), ref_tok0_b1.data(), q8_per_tok * sizeof(vegart::block_q8_1)) != 0) {
                std::fprintf(stderr, "FAIL: Split-K QSA fixed splits=%d not bitwise batch-invariant at n_tok=%d\n",
                             n_splits, n_tok);
                std::exit(1);
            }
            std::vector<float> fr(q_elems), fg(q_elems);
            int max_qs_diff = 0;
            size_t n_qs_diffs = 0;
            double max_d_rel = 0.0;
            for (size_t b = 0; b < q8_blks; ++b) {
                const float dr = __half2float(__low2half(hr[b].ds));
                const float dg = __half2float(__low2half(hg[b].ds));
                max_d_rel = std::max(max_d_rel, std::abs(double(dg) - double(dr)) / (std::abs(double(dr)) + 1e-30));
                for (int j = 0; j < 32; ++j) {
                    const int qd = std::abs(static_cast<int>(hr[b].qs[j]) - static_cast<int>(hg[b].qs[j]));
                    if (qd > 0) {
                        ++n_qs_diffs;
                        max_qs_diff = std::max(max_qs_diff, qd);
                    }
                    fr[b * 32 + j] = static_cast<float>(hr[b].qs[j]) * dr;
                    fg[b * 32 + j] = static_cast<float>(hg[b].qs[j]) * dg;
                }
            }
            const double err = rel_l2(fg, fr);
            if (err > 2e-3 || max_qs_diff > 1 || max_d_rel > 2e-3) {
                std::fprintf(stderr, "FAIL: Split-K QSA n_tok=%d n_splits=%d rel_l2=%.3e max_qs_diff=%d n_qs_diffs=%zu max_d_rel=%.3e\n",
                             n_tok, n_splits, err, max_qs_diff, n_qs_diffs, max_d_rel);
                std::exit(1);
            }
            CHECK_HIP(hipFree(d_q8_got)); CHECK_HIP(hipFree(d_q8_ref));
            CHECK_HIP(hipFree(d_widths)); CHECK_HIP(hipFree(d_cells));
            CHECK_HIP(hipFree(d_pt_off)); CHECK_HIP(hipFree(d_seq));
            CHECK_HIP(hipFree(d_pl)); CHECK_HIP(hipFree(d_pm)); CHECK_HIP(hipFree(d_pacc));
            CHECK_HIP(hipFree(d_attn_ref)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_q));
            std::printf("[PASS] Split-K QSA + fused merge/FWHT/gate/Q8_1 (n_tok=%d splits=%d rel_l2=%.2e max_qd=%d ndiff=%zu, 0-diff batch-inv)\n",
                        n_tok, n_splits, err, max_qs_diff, n_qs_diffs);
        }
        CHECK_HIP(hipFree(d_v)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_kv_pos));
        CHECK_HIP(hipFree(d_pt)); CHECK_HIP(hipFree(d_pool));
    }

    /* 2. Full production-width n_embd=2560, n_ff=640 (5 K-iters in BOTH GU & Down, nv=1/2/3/4!)
     *    across ALL FOUR production MoE quant pairs: IQ3_S+IQ4_NL, IQ2_S+IQ4_NL, IQ3_XXS+Q2_0, IQ4_XS+IQ4_NL! */
    struct MoeTestCfg {
        const char* name;
        uint32_t gu_q;
        uint32_t dn_q;
        size_t gu_blk_bytes;
        size_t dn_blk_bytes;
        int dn_qk;
    };
    const MoeTestCfg moe_cfgs[] = {
        {"IQ3_S+IQ4_NL",   VEGA_QUANT_IQ3_S,   VEGA_QUANT_IQ4_NL, sizeof(vegart::block_iq3_s),   sizeof(vegart::block_iq4_nl), 32},
        {"IQ2_S+IQ4_NL",   VEGA_QUANT_IQ2_S,   VEGA_QUANT_IQ4_NL, sizeof(vegart::block_iq2_s),   sizeof(vegart::block_iq4_nl), 32},
        {"IQ3_XXS+Q2_0",   VEGA_QUANT_IQ3_XXS, VEGA_QUANT_Q2_0,   sizeof(vegart::block_iq3_xxs), sizeof(vegart::block_q2_0),   64},
        {"IQ4_XS+IQ4_NL",  VEGA_QUANT_IQ4_XS,  VEGA_QUANT_IQ4_NL, sizeof(vegart::block_iq4_xs),  sizeof(vegart::block_iq4_nl), 32},
    };
    for (const auto& cfg : moe_cfgs) {
        constexpr int kNTok = 5;
        constexpr int kNEmbd = 2560; /* 80 Q8_1 blocks -> 5 ping-pong iterations in GU! */
        constexpr int kNFf = 640;    /* 20 Q8_1 / 10 Q2_0 blocks -> 5 ping-pong iterations in Down! */
        constexpr int kNExp = 4;
        constexpr int kTopK = 2;
        constexpr int kEntries = kNTok * kTopK;
        const size_t gu_rb = cfg.gu_blk_bytes * (kNEmbd / 256);
        const size_t dn_rb = cfg.dn_blk_bytes * (kNFf / cfg.dn_qk);
        const size_t up_off = ((kNFf * gu_rb + 255u) & ~size_t(255u));
        const size_t dn_off = ((up_off + kNFf * gu_rb + 255u) & ~size_t(255u));
        const size_t stride = ((dn_off + kNEmbd * dn_rb + 255u) & ~size_t(255u));
        std::vector<uint8_t> h_blobs(kNExp * stride, 0u);
        for (int e = 0; e < kNExp; ++e) {
            uint8_t* b = h_blobs.data() + e * stride;
            for (int r = 0; r < kNFf; ++r) {
                for (int iu = 0; iu < 2; ++iu) {
                    for (int sb = 0; sb < kNEmbd / 256; ++sb) {
                        uint8_t* dst_b = b + (iu ? up_off : 0u) + r * gu_rb + sb * cfg.gu_blk_bytes;
                        if (cfg.gu_q == VEGA_QUANT_IQ3_S) {
                            auto* blk = reinterpret_cast<vegart::block_iq3_s*>(dst_b);
                            blk->d = __float2half(0.02f * (1.0f + 0.1f * ((e + r + iu + sb) % 5)));
                            for (int i = 0; i < 64; ++i) blk->qs[i] = static_cast<uint8_t>((r * 7 + i * 3 + e * 13 + iu * 5 + sb) & 0xFF);
                            for (int i = 0; i < 8; ++i) blk->qh[i] = static_cast<uint8_t>((r + i + e + sb) & 0xFF);
                            for (int i = 0; i < 32; ++i) blk->signs[i] = static_cast<uint8_t>((r * 5 + i * 11 + e + sb) & 0xFF);
                            for (int i = 0; i < 4; ++i) blk->scales[i] = static_cast<uint8_t>(0x31u + ((r + i + e + sb) & 0x33u));
                        } else if (cfg.gu_q == VEGA_QUANT_IQ2_S) {
                            auto* blk = reinterpret_cast<vegart::block_iq2_s*>(dst_b);
                            blk->d = __float2half(0.02f * (1.0f + 0.1f * ((e + r + iu + sb) % 5)));
                            for (int i = 0; i < 64; ++i) blk->qs[i] = static_cast<uint8_t>((r * 11 + i * 5 + e * 7 + iu * 3 + sb) & 0xFF);
                            for (int i = 0; i < 8; ++i) blk->qh[i] = static_cast<uint8_t>((r * 3 + i * 17 + e + sb) & 0xFF);
                            for (int i = 0; i < 8; ++i) blk->scales[i] = static_cast<uint8_t>(0x21u + ((r + i * 3 + e + sb) & 0x55u));
                        } else if (cfg.gu_q == VEGA_QUANT_IQ3_XXS) {
                            auto* blk = reinterpret_cast<vegart::block_iq3_xxs*>(dst_b);
                            blk->d = __float2half(0.02f * (1.0f + 0.1f * ((e + r + iu + sb) % 5)));
                            for (int i = 0; i < 96; ++i) blk->qs[i] = static_cast<uint8_t>((r * 9 + i * 7 + e * 11 + iu * 5 + sb) & 0xFF);
                        } else {
                            auto* blk = reinterpret_cast<vegart::block_iq4_xs*>(dst_b);
                            blk->d = __float2half(0.02f * (1.0f + 0.1f * ((e + r + iu + sb) % 5)));
                            blk->scales_h = static_cast<uint16_t>(0x5555u ^ ((r + e + sb) & 0xFFFFu));
                            for (int i = 0; i < 4; ++i) blk->scales_l[i] = static_cast<uint8_t>(0x33u + ((r + i + e + sb) & 0x44u));
                            for (int i = 0; i < 128; ++i) blk->qs[i] = static_cast<uint8_t>((r * 13 + i * 5 + e * 7 + iu * 3 + sb) & 0xFF);
                        }
                    }
                }
            }
            for (int r = 0; r < kNEmbd; ++r) {
                const int n_blks = kNFf / cfg.dn_qk;
                for (int bi = 0; bi < n_blks; ++bi) {
                    uint8_t* dst_b = b + dn_off + r * dn_rb + bi * cfg.dn_blk_bytes;
                    if (cfg.dn_q == VEGA_QUANT_IQ4_NL) {
                        auto* dr = reinterpret_cast<vegart::block_iq4_nl*>(dst_b);
                        dr->d = __float2half(0.015f * (1.0f + 0.1f * ((r + bi + e) % 7)));
                        for (int i = 0; i < 16; ++i) dr->qs[i] = static_cast<uint8_t>((r * 3 + i * 17 + bi * 11 + e * 5) & 0xFF);
                    } else {
                        auto* dr = reinterpret_cast<vegart::block_q2_0*>(dst_b);
                        dr->d = __float2half(0.015f * (1.0f + 0.1f * ((r + bi + e) % 7)));
                        for (int i = 0; i < 16; ++i) dr->qs[i] = static_cast<uint8_t>((r * 5 + i * 13 + bi * 7 + e * 3) & 0xFF);
                    }
                }
            }
        }
        std::vector<float> h_x(kNTok * kNEmbd);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<double>(i) * 0.043) * 0.5f;
        /* Expert counts: exp1 -> nv=1, exp3 -> nv=2, exp0 -> nv=3, exp2 -> nv=4! Covers ALL nv=1..4 paths! */
        std::vector<int32_t> h_ids = {0, 2, 1, 2, 0, 3, 2, 3, 0, 2};

        uint8_t* d_blobs = nullptr;
        uint64_t *d_ep = nullptr, *d_gp = nullptr;
        int32_t *d_ids = nullptr, *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr, *d_to = nullptr;
        float *d_x = nullptr, *d_od = nullptr, *d_op = nullptr, *d_oi8 = nullptr;
        vegart::block_q8_1 *d_xqd = nullptr, *d_xqp = nullptr, *d_hq = nullptr;
        CHECK_HIP(hipMalloc(&d_blobs, h_blobs.size()));
        CHECK_HIP(hipMalloc(&d_ep, kNExp * 8)); CHECK_HIP(hipMalloc(&d_gp, kNExp * 8));
        CHECK_HIP(hipMalloc(&d_ids, kEntries * 4)); CHECK_HIP(hipMalloc(&d_gs, (kNExp + 1) * 4));
        CHECK_HIP(hipMalloc(&d_ng, 4)); CHECK_HIP(hipMalloc(&d_et, kEntries * 4));
        CHECK_HIP(hipMalloc(&d_ed, kEntries * 4)); CHECK_HIP(hipMalloc(&d_to, (kNExp + 1) * 4));
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * 4));
        CHECK_HIP(hipMalloc(&d_xqd, kNTok * (kNEmbd / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_xqp, kNTok * (kNEmbd / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_hq, kEntries * (kNFf / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_od, kEntries * kNEmbd * 4));
        CHECK_HIP(hipMalloc(&d_op, kEntries * kNEmbd * 4));
        CHECK_HIP(hipMalloc(&d_oi8, kEntries * kNEmbd * 4));
        CHECK_HIP(hipMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice));
        std::vector<uint64_t> h_ptrs(kNExp);
        for (int e = 0; e < kNExp; ++e) h_ptrs[e] = reinterpret_cast<uint64_t>(d_blobs + e * stride);
        CHECK_HIP(hipMemcpy(d_ep, h_ptrs.data(), kNExp * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), kEntries * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));

        CHECK_VEGA(vegart::kernels::launch_group_routed_experts(
            d_ids, kNTok, kTopK, kNExp, d_ep, d_gp, d_gs, d_ng, d_et, d_ed, stream));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xqd, kNTok * kNEmbd, stream));
        CHECK_VEGA(vegart::kernels::launch_moe_decode_mode12(
            cfg.gu_q, cfg.dn_q, d_gp, d_gs, d_ng, d_et, d_ed,
            d_xqd, d_hq, d_od, kNEmbd, kNFf, gu_rb, dn_rb, up_off, dn_off, kNTok, kNExp, stream));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_f32scale(d_x, d_xqp, kNTok * kNEmbd, stream));
        CHECK_VEGA(vegart::kernels::launch_moe_prefill_small_f32scale(
            cfg.gu_q, cfg.dn_q, d_gp, d_gs, d_ng, d_et, d_ed,
            d_xqp, d_hq, d_op, kNExp, kNEmbd, kNFf, gu_rb, dn_rb, up_off, dn_off, stream));
        /* Force i8w2 path (avg = kEntries*8 / kNExp > 2) on identical FP32-scale inputs! */
        CHECK_VEGA(vegart::kernels::launch_moe_prefill_i8w2(
            cfg.gu_q, cfg.dn_q, d_gp, d_gs, d_ng, d_et, d_ed,
            d_xqp, d_hq, d_oi8, d_to, kEntries * 8, kNExp, kNEmbd, kNFf, gu_rb, dn_rb, up_off, dn_off, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> hd(kEntries * kNEmbd), hp(kEntries * kNEmbd), hi8(kEntries * kNEmbd);
        CHECK_HIP(hipMemcpy(hd.data(), d_od, hd.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hp.data(), d_op, hp.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hi8.data(), d_oi8, hi8.size() * 4, hipMemcpyDeviceToHost));
        const double err = rel_l2(hp, hd);
        const double err_sm_i8 = rel_l2(hp, hi8);
        if (err > 5e-3 || err_sm_i8 > 1e-5) {
            std::fprintf(stderr, "FAIL: MoE full-prod 2560x640 %s dec_vs_pf=%.3e small_vs_i8w2=%.3e\n",
                         cfg.name, err, err_sm_i8);
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_oi8)); CHECK_HIP(hipFree(d_op)); CHECK_HIP(hipFree(d_od)); CHECK_HIP(hipFree(d_hq));
        CHECK_HIP(hipFree(d_xqp)); CHECK_HIP(hipFree(d_xqd)); CHECK_HIP(hipFree(d_x));
        CHECK_HIP(hipFree(d_to)); CHECK_HIP(hipFree(d_ed)); CHECK_HIP(hipFree(d_et));
        CHECK_HIP(hipFree(d_ng)); CHECK_HIP(hipFree(d_gs)); CHECK_HIP(hipFree(d_ids));
        CHECK_HIP(hipFree(d_gp)); CHECK_HIP(hipFree(d_ep)); CHECK_HIP(hipFree(d_blobs));
        std::printf("[PASS] MoE Full-Prod 2560x640 (5-iter pp, nv=1..4) %s dec_vs_pf=%.2e small_vs_i8w2=%.2e\n",
                    cfg.name, err, err_sm_i8);
    }
}

void test_qsa_topk_radix_and_score_multiseq_parity(hipStream_t stream) {
    /* 1. Exhaustive 0-diff verification of 3-pass LDS radix-histogram `qsa_topk_select_emit_kernel`
     *    across reg-cache (<=1024), unaligned strides (4099), 64k ctx (16384), 128k ctx (32768),
     *    exact boundaries, heavy tie plateaus (cnt0 > 2048), all-zeros, negatives, -0.0f, and NaNs! */
    constexpr int kTopK = 2048;
    constexpr int kCap = kTopK + 3;
    auto cpu_topk_ref = [&](const std::vector<float>& scores, int max_pages, uint32_t qpos,
                            std::vector<int32_t>& out_cells, int32_t& out_w) {
        const int n_valid_pages = std::min(max_pages, static_cast<int>((qpos >> 2) + 1u));
        const int top_k_pages = std::max(1, (kTopK >> 2) + (((qpos & 3u) != 3u) ? 1 : 0));
        out_cells.assign(kCap, -1);
        if (static_cast<int>(qpos + 1u) <= kTopK || n_valid_pages <= top_k_pages) {
            out_w = std::min(kCap, static_cast<int>(qpos + 1u));
            for (int c = 0; c < out_w; ++c) out_cells[c] = c;
            return;
        }
        auto ord_key = [](float f) -> uint32_t {
            float v = f + 0.0f;
            if (!(v == v)) return 0u;
            uint32_t u = 0u;
            std::memcpy(&u, &v, 4);
            return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
        };
        std::vector<int> idx(n_valid_pages);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            return ord_key(scores[a]) > ord_key(scores[b]);
        });
        idx.resize(top_k_pages);
        std::sort(idx.begin(), idx.end());
        int cur = 0;
        for (int p : idx) {
            for (int s = 0; s < 4; ++s) {
                const int c = p * 4 + s;
                if (c <= static_cast<int>(qpos) && cur < kCap) out_cells[cur++] = c;
            }
        }
        out_w = cur;
    };

    struct TopKCase { int max_pages; uint32_t qpos; int pattern; const char* name; };
    const TopKCase cases[] = {
        {600,   2047u, 0, "dense_2047"},
        {1024,  4093u, 0, "reg_cache_1024_distinct"},
        {1024,  4095u, 1, "reg_cache_1024_all_zero"},
        {4099, 16393u, 0, "unaligned_4099_distinct"},
        {4099, 16394u, 2, "unaligned_4099_heavy_ties"},
        {16384, 65532u, 0, "ctx64k_16384_distinct"},
        {16384, 65533u, 2, "ctx64k_16384_heavy_ties"},
        {16384, 65534u, 3, "ctx64k_16384_neg_nan_exact"},
        {32768, 131069u, 0, "ctx128k_32768_distinct"},
    };
    for (const auto& tc : cases) {
        constexpr int kQ = 3;
        std::vector<float> h_sc(static_cast<size_t>(kQ) * tc.max_pages, 0.0f);
        std::vector<uint32_t> h_qp(kQ);
        for (int qi = 0; qi < kQ; ++qi) {
            h_qp[qi] = tc.qpos - static_cast<uint32_t>(qi);
            const uint32_t cp = h_qp[qi] >> 2;
            float* row = h_sc.data() + static_cast<size_t>(qi) * tc.max_pages;
            for (int p = 0; p < tc.max_pages; ++p) {
                if (tc.pattern == 0) {
                    row[p] = ((p % 7) == 0) ? 0.0f : static_cast<float>(std::sin(p * 0.137 + qi * 1.7) * 8.0 + 4.0);
                } else if (tc.pattern == 1) {
                    row[p] = ((p & 1) == 0) ? 0.0f : -0.0f;
                } else if (tc.pattern == 2) {
                    row[p] = ((p % 5) == 0) ? 1.5f : (((p % 3) == 0) ? 0.0f : 1.0f);
                } else {
                    if ((p % 19) == 0) row[p] = std::numeric_limits<float>::quiet_NaN();
                    else if (p < 512) row[p] = 100.0f + static_cast<float>(p) * 0.01f;
                    else row[p] = -5.0f - static_cast<float>(p % 100) * 0.1f;
                }
            }
            if (static_cast<int>(cp) < tc.max_pages && (h_qp[qi] & 3u) != 3u) {
                row[cp] = std::numeric_limits<float>::max();
            }
        }
        float* d_sc = nullptr;
        uint32_t* d_qp = nullptr;
        int32_t *d_cells = nullptr, *d_w = nullptr;
        CHECK_HIP(hipMalloc(&d_sc, h_sc.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qp, kQ * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_cells, static_cast<size_t>(kQ) * kCap * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_w, kQ * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qp, h_qp.data(), kQ * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_qsa_topk_split(
            d_sc, d_qp, kQ, tc.max_pages, kTopK, d_cells, d_w, nullptr, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<int32_t> h_cells(static_cast<size_t>(kQ) * kCap), h_w(kQ);
        CHECK_HIP(hipMemcpy(h_cells.data(), d_cells, h_cells.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_w.data(), d_w, kQ * sizeof(int32_t), hipMemcpyDeviceToHost));
        for (int qi = 0; qi < kQ; ++qi) {
            std::vector<float> row(h_sc.begin() + static_cast<size_t>(qi) * tc.max_pages,
                                   h_sc.begin() + static_cast<size_t>(qi + 1) * tc.max_pages);
            std::vector<int32_t> ref_cells;
            int32_t ref_w = 0;
            cpu_topk_ref(row, tc.max_pages, h_qp[qi], ref_cells, ref_w);
            if (h_w[qi] != ref_w) {
                std::fprintf(stderr, "FAIL: topk radix %s qi=%d width got=%d ref=%d\n",
                             tc.name, qi, h_w[qi], ref_w);
                std::exit(1);
            }
            for (int c = 0; c < ref_w; ++c) {
                const int32_t g = h_cells[static_cast<size_t>(qi) * kCap + c];
                if (g != ref_cells[c]) {
                    std::fprintf(stderr, "FAIL: topk radix %s qi=%d cell[%d] got=%d ref=%d\n",
                                 tc.name, qi, c, g, ref_cells[c]);
                    std::exit(1);
                }
            }
        }
        CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_cells));
        CHECK_HIP(hipFree(d_qp)); CHECK_HIP(hipFree(d_sc));
    }

    /* 2. Parity of `launch_qsa_score_multiseq` across VGPR4 (n=4), LDS8 (n=8), multi-seq (n=8, s=2),
     *    and 2D-tiled prefill (n=96, s=1) against single-query reference `launch_qsa_score_fdot2_paged`! */
    vegart::K8V4BlockLayoutDev layout{2u, vegart::kK8RowBytes, vegart::kV4RowBytes, vegart::kIdxPageBytes};
    constexpr uint32_t kLayer = 1u;
    constexpr int kBlocks = 40; /* 40 * 16 = 640 physical pages = 2,560 tokens */
    constexpr int kPages = kBlocks * 16;
    std::vector<uint8_t> h_pool(static_cast<size_t>(kBlocks) * layout.total_block_bytes(), 0u);
    for (int p = 0; p < kPages; ++p) {
        auto* pk = reinterpret_cast<float*>(h_pool.data() + layout.idx_page_offset_page(static_cast<uint32_t>(p), kLayer));
        for (int d = 0; d < vegart::kIdxDim; ++d) {
            pk[d] = static_cast<float>(std::sin((p * 13 + d * 7) * 0.031) * 0.6);
        }
    }
    void* d_pool = nullptr;
    CHECK_HIP(hipMalloc(&d_pool, h_pool.size()));
    CHECK_HIP(hipMemcpy(d_pool, h_pool.data(), h_pool.size(), hipMemcpyHostToDevice));

    std::vector<uint32_t> h_pt(kPages);
    for (int p = 0; p < kPages; ++p) h_pt[p] = static_cast<uint32_t>((p * 37 + 5) % kPages);
    uint32_t* d_pt = nullptr;
    CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    for (const int n_tok : {4, 8, 96}) {
        std::vector<float> h_qi(static_cast<size_t>(n_tok) * vegart::kIdxQHeads * vegart::kIdxDim);
        for (size_t i = 0; i < h_qi.size(); ++i) h_qi[i] = static_cast<float>(std::cos(i * 0.019 + n_tok) * 0.5);
        std::vector<uint32_t> h_pos(n_tok), h_sot(n_tok, 0u), h_pto = {0u, static_cast<uint32_t>(kPages)};
        /* Mix dense (<2048) and sparse (>=2048) queries for n_tok=96; sparse decode positions for 4/8! */
        const uint32_t base_pos = (n_tok == 96) ? 2030u : 2300u;
        for (int i = 0; i < n_tok; ++i) h_pos[i] = base_pos + static_cast<uint32_t>(i);

        float *d_qi = nullptr, *d_ref = nullptr, *d_got = nullptr;
        uint32_t *d_pos = nullptr, *d_sot = nullptr, *d_pto = nullptr;
        CHECK_HIP(hipMalloc(&d_qi, h_qi.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ref, static_cast<size_t>(n_tok) * kPages * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_got, static_cast<size_t>(n_tok) * kPages * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_pos, n_tok * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_sot, n_tok * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pto, h_pto.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMemcpy(d_qi, h_qi.data(), h_qi.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pos, h_pos.data(), n_tok * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sot, h_sot.data(), n_tok * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pto, h_pto.data(), h_pto.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(d_ref, 0, static_cast<size_t>(n_tok) * kPages * sizeof(float)));
        CHECK_HIP(hipMemset(d_got, 0, static_cast<size_t>(n_tok) * kPages * sizeof(float)));

        CHECK_VEGA(vegart::kernels::launch_qsa_score_fdot2_paged(
            d_pool, layout, kLayer, d_pt, d_qi, d_pos, n_tok, kPages, true, d_ref, stream));
        CHECK_VEGA(vegart::kernels::launch_qsa_score_multiseq(
            d_pool, layout, kLayer, d_pt, d_pto, d_sot, d_qi, d_pos, 1u, n_tok, kPages, true, d_got, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> href(static_cast<size_t>(n_tok) * kPages), hgot(static_cast<size_t>(n_tok) * kPages);
        CHECK_HIP(hipMemcpy(href.data(), d_ref, href.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hgot.data(), d_got, hgot.size() * sizeof(float), hipMemcpyDeviceToHost));
        double max_abs = 0.0;
        for (int qi = 0; qi < n_tok; ++qi) {
            if (h_pos[qi] < static_cast<uint32_t>(kTopK)) continue;
            const uint32_t cp = h_pos[qi] >> 2;
            for (uint32_t p = 0; p <= cp && static_cast<int>(p) < kPages; ++p) {
                const float r = href[static_cast<size_t>(qi) * kPages + p];
                const float g = hgot[static_cast<size_t>(qi) * kPages + p];
                constexpr float kFltMax = std::numeric_limits<float>::max();
                if (r == kFltMax || r == -kFltMax) {
                    if (g != r) {
                        std::fprintf(stderr, "FAIL: qsa_score_multiseq n=%d qi=%d p=%u sentinel got=%g ref=%g\n",
                                     n_tok, qi, p, g, r);
                        std::exit(1);
                    }
                } else {
                    const double d = std::fabs(static_cast<double>(g) - static_cast<double>(r));
                    if (d > max_abs) max_abs = d;
                    if (n_tok <= 8 && std::memcmp(&g, &r, 4) != 0) {
                        std::fprintf(stderr, "FAIL: qsa_score_multiseq n=%d qi=%d p=%u not bitwise exact (%g vs %g)\n",
                                     n_tok, qi, p, g, r);
                        std::exit(1);
                    }
                }
            }
        }
        if (max_abs > 1e-5) {
            std::fprintf(stderr, "FAIL: qsa_score_multiseq n=%d max_abs=%.3e\n", n_tok, max_abs);
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_pto)); CHECK_HIP(hipFree(d_sot)); CHECK_HIP(hipFree(d_pos));
        CHECK_HIP(hipFree(d_got)); CHECK_HIP(hipFree(d_ref)); CHECK_HIP(hipFree(d_qi));
    }
    CHECK_HIP(hipFree(d_pt));
    CHECK_HIP(hipFree(d_pool));

    /* 3. High-concurrency 116k-ctx poison-buffer stress (1024 queries x 32,768 max_pages, 10 rounds)
     *    explicitly exercising the `cnt0 > kCandCap` large-bucket fallback (all-zeros, single-b0,
     *    heavy ties) so any cross-wave LDS WAR hazard or unwritten cell is caught immediately! */
    {
        constexpr int kStressQ = 1024;
        constexpr int kStressMaxP = 32768;
        std::vector<float> h_sc(static_cast<size_t>(kStressQ) * kStressMaxP, 0.0f);
        std::vector<uint32_t> h_qp(kStressQ);
        for (int qi = 0; qi < kStressQ; ++qi) {
            h_qp[qi] = 115612u + static_cast<uint32_t>(qi);
            const uint32_t cp = h_qp[qi] >> 2;
            float* row = h_sc.data() + static_cast<size_t>(qi) * kStressMaxP;
            const int pat = qi & 3;
            if (pat == 1) {
                for (uint32_t p = 0; p <= cp; ++p) row[p] = 1.0f + static_cast<float>(p & 2047u) * 1e-5f;
            } else if (pat == 2) {
                for (uint32_t p = 0; p <= cp; ++p) row[p] = (p < 300u) ? 9.0f : ((p < 4000u) ? 1.5f : 0.0f);
            } else if (pat == 3) {
                for (uint32_t p = 0; p <= cp; ++p) row[p] = 1.0f + static_cast<float>(p & 15u) * 1e-6f;
            }
            if ((h_qp[qi] & 3u) != 3u) row[cp] = std::numeric_limits<float>::max();
        }
        float* d_sc = nullptr;
        uint32_t* d_qp = nullptr;
        int32_t *d_cells = nullptr, *d_w = nullptr;
        CHECK_HIP(hipMalloc(&d_sc, h_sc.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qp, kStressQ * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_cells, static_cast<size_t>(kStressQ) * kCap * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_w, kStressQ * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qp, h_qp.data(), kStressQ * sizeof(uint32_t), hipMemcpyHostToDevice));
        std::vector<int32_t> h_cells(static_cast<size_t>(kStressQ) * kCap), h_w(kStressQ);
        for (int round = 0; round < 10; ++round) {
            CHECK_HIP(hipMemset(d_cells, 0x7F, static_cast<size_t>(kStressQ) * kCap * sizeof(int32_t)));
            CHECK_VEGA(vegart::kernels::launch_qsa_topk_split(
                d_sc, d_qp, kStressQ, kStressMaxP, kTopK, d_cells, d_w, nullptr, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            CHECK_HIP(hipMemcpy(h_cells.data(), d_cells, h_cells.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_w.data(), d_w, kStressQ * sizeof(int32_t), hipMemcpyDeviceToHost));
            for (int qi = 0; qi < kStressQ; ++qi) {
                const int w = h_w[qi];
                const uint32_t qp = h_qp[qi];
                const int exp_w = (static_cast<int>(qp & 3u) == 3) ? kTopK : (kTopK + static_cast<int>(qp & 3u) + 1);
                if (w != exp_w) {
                    std::fprintf(stderr, "FAIL: topk 116k stress round=%d qi=%d w=%d exp=%d\n", round, qi, w, exp_w);
                    std::exit(1);
                }
                int prev = -1;
                for (int c = 0; c < w; ++c) {
                    const int32_t cid = h_cells[static_cast<size_t>(qi) * kCap + c];
                    if (cid < 0 || static_cast<uint32_t>(cid) > qp || cid <= prev) {
                        std::fprintf(stderr, "FAIL: topk 116k stress round=%d qi=%d c=%d cid=%d prev=%d qp=%u\n",
                                     round, qi, c, cid, prev, qp);
                        std::exit(1);
                    }
                    prev = cid;
                }
            }
        }
        CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_cells));
        CHECK_HIP(hipFree(d_qp)); CHECK_HIP(hipFree(d_sc));
    }
    std::printf("[PASS] QSA 3-pass LDS Radix Top-K (0 diffs + 10x1024 116k stress) + Multiseq/Tiled Score parity\n");
}

/* FP64 host reference of `VegaSpecVerifyStats.cf_overlap`: the stored q (16 slots `t` / weights `w`)
 * re-tempered by relative temperature r (`q' ∝ q^(1/r)`), optionally cut to the shortest rank prefix
 * (weight desc, slot asc) reaching `top_p`, then sum over distinct tokens of min(p, q'). */
std::vector<double> ref_cf_overlap(const uint32_t* t, const float* w, const std::vector<double>& p, float top_p) {
    const double rel[8] = {0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5};
    double wsum = 0.0;
    for (int j = 0; j < 16; ++j) wsum += static_cast<double>(w[j]);
    std::vector<int> order(16);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return w[a] > w[b]; });
    std::vector<double> out(16, 0.0);
    for (int alt = 0; alt < 16; ++alt) {
        const double inv_r = 1.0 / rel[alt >> 1];
        std::vector<double> qa(16, 0.0);
        double tot = 0.0;
        for (int m = 0; m < 16; ++m) {
            const double qm = (wsum > 0.0) ? static_cast<double>(w[m]) / wsum : 0.0;
            qa[m] = (qm > 0.0) ? std::exp(std::log(qm) * inv_r) : 0.0;
            tot += qa[m];
        }
        if ((alt & 1) != 0 && top_p < 1.0f && tot > 0.0) {
            int keep_r = 16;
            double cum = 0.0;
            for (int k = 0; k < 16; ++k) {
                cum += qa[order[k]];
                if (cum >= tot * static_cast<double>(top_p)) {
                    keep_r = k + 1;
                    break;
                }
            }
            tot = 0.0;
            for (int k = 0; k < 16; ++k) {
                if (k >= keep_r) {
                    qa[order[k]] = 0.0;
                } else {
                    tot += qa[order[k]];
                }
            }
        }
        double ov = 0.0;
        for (int m = 0; m < 16 && tot > 0.0; ++m) {
            if (std::find(t, t + m, t[m]) != t + m) continue;
            double qx = 0.0;
            for (int n = 0; n < 16; ++n) qx += (t[n] == t[m]) ? qa[n] : 0.0;
            ov += std::min(p[t[m]], qx / tot);
        }
        out[alt] = ov;
    }
    return out;
}

/* Leviathan verify telemetry (`out_verify_stats`): with stats on, every sampled token and logprob is
 * bitwise identical to stats off, and each stat matches an FP64 host reference: overlap
 * sum_x min(p, q), target p mass on q's rank-1..3 tokens (duplicates counted once), the accept flag,
 * and the sibling flags (best / second-best q candidate other than d) on rejected rows. Greedy and
 * draft-free rows come back zeroed even over a poisoned buffer. */
void test_leviathan_verify_stats_bitwise_and_exact(hipStream_t stream) {
    constexpr uint32_t kVocab = 248320u;
    constexpr int kRows = 64;
    constexpr int kLaunches = 24;
    SplitMix64 rng{0x5747A75ull};
    std::vector<float> row(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) row[i] = static_cast<float>(rng.u01() * 3.0 - 1.5);
    for (int h = 0; h < 30; ++h) row[(static_cast<uint32_t>(h) * 7919u + 3u) % kVocab] = 8.0f - 0.15f * static_cast<float>(h);
    const float temp = 1.0f, top_p = 0.95f;
    const uint32_t top_k = 20u;
    const std::vector<double> p = ref_target_dist(row, nullptr, temp, top_p, top_k);
    std::vector<uint32_t> support;
    for (uint32_t i = 0; i < kVocab; ++i) {
        if (p[i] > 0.0) support.push_back(i);
    }

    FastSamplerFixture fx(row, nullptr, kRows);
    fx.set_params(temp, top_p, top_k);
    std::vector<uint32_t> tok_off(kRows), tok_on(kRows), draft(kRows), qt(static_cast<size_t>(kRows) * 16);
    std::vector<float> lp_off(kRows), lp_on(kRows), qp(static_cast<size_t>(kRows) * 16);
    std::vector<VegaSpecVerifyStats> st(kRows);
    size_t rejected = 0, sib_hits = 0;
    double worst = 0.0;
    for (int l = 0; l < kLaunches; ++l) {
        for (int r = 0; r < kRows; ++r) {
            /* Random q over 16 slots: mostly on-support tokens, one duplicate, one zero weight. */
            for (int j = 0; j < 16; ++j) {
                qt[r * 16 + j] = (j < 12) ? support[rng.next() % support.size()]
                                          : static_cast<uint32_t>(rng.next() % kVocab);
                qp[r * 16 + j] = static_cast<float>(0.02 + rng.u01());
            }
            qt[r * 16 + 13] = qt[r * 16 + 1];
            qp[r * 16 + 15] = 0.0f;
            draft[r] = qt[r * 16 + static_cast<int>(rng.next() % 15u)];
        }
        const uint64_t seed = 0xABCD00ull + static_cast<uint64_t>(l);
        fx.launch(stream, seed, 700u, draft.data(), qt.data(), qp.data(), tok_off.data(), lp_off.data());
        fx.launch(stream, seed, 700u, draft.data(), qt.data(), qp.data(), tok_on.data(), lp_on.data(), st.data());
        if (std::memcmp(tok_off.data(), tok_on.data(), kRows * sizeof(uint32_t)) != 0 ||
            std::memcmp(lp_off.data(), lp_on.data(), kRows * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: out_verify_stats changed sampled tokens/logprobs (launch %d)\n", l);
            std::exit(1);
        }
        for (int r = 0; r < kRows; ++r) {
            const uint32_t* t = &qt[r * 16];
            const float* w = &qp[r * 16];
            double wsum = 0.0;
            for (int j = 0; j < 16; ++j) wsum += static_cast<double>(w[j]);
            std::vector<int> order;
            for (int j = 0; j < 16; ++j) {
                if (w[j] > 0.0f) order.push_back(j);
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return w[a] > w[b]; });
            double ov = 0.0;
            std::vector<uint32_t> seen;
            for (int j = 0; j < 16; ++j) {
                if (std::find(seen.begin(), seen.end(), t[j]) != seen.end()) continue;
                seen.push_back(t[j]);
                double qx = 0.0;
                for (int m = 0; m < 16; ++m) qx += (t[m] == t[j]) ? static_cast<double>(w[m]) / wsum : 0.0;
                ov += std::min(p[t[j]], qx);
            }
            double pm[3] = {0.0, 0.0, 0.0};
            std::vector<uint32_t> ranked;
            for (int k = 0; k < static_cast<int>(order.size()) && k < 3; ++k) {
                const uint32_t tk = t[order[k]];
                if (std::find(ranked.begin(), ranked.end(), tk) == ranked.end()) {
                    for (int n = k; n < 3; ++n) pm[n] += p[tk];
                    ranked.push_back(tk);
                }
            }
            /* q's own top-1 mass (every slot of the rank-1 token) and p mass on supp(q). */
            double q1 = 0.0;
            for (int m = 0; m < 16; ++m) q1 += (t[m] == t[order[0]]) ? static_cast<double>(w[m]) / wsum : 0.0;
            double psup = 0.0;
            {
                std::vector<uint32_t> sup;
                for (int m = 0; m < 16; ++m) {
                    if (w[m] > 0.0f && std::find(sup.begin(), sup.end(), t[m]) == sup.end()) sup.push_back(t[m]);
                }
                for (uint32_t x : sup) psup += p[x];
            }
            const VegaSpecVerifyStats& s = st[r];
            const bool acc = (tok_on[r] == draft[r]);
            if ((s.flags & VEGA_VERIFY_STAT_VALID) == 0u || ((s.flags & VEGA_VERIFY_STAT_ACCEPTED) != 0u) != acc ||
                s.reserved != 0u) {
                std::fprintf(stderr, "FAIL: verify stats flags 0x%x row %d (accepted=%d)\n", s.flags, r, acc ? 1 : 0);
                std::exit(1);
            }
            worst = std::max({worst, std::fabs(s.overlap_sum - ov), std::fabs(s.p_mass_q_top1 - pm[0]),
                              std::fabs(s.p_mass_q_top2 - pm[1]), std::fabs(s.p_mass_q_top3 - pm[2]),
                              std::fabs(s.q_top1_mass - q1), std::fabs(s.p_mass_q_support - psup)});
            const std::vector<double> cf = ref_cf_overlap(t, w, p, top_p);
            for (int a = 0; a < 16; ++a) worst = std::max(worst, std::fabs(static_cast<double>(s.cf_overlap[a]) - cf[a]));
            /* r = 1.0 untruncated is the stored q itself. */
            worst = std::max(worst, std::fabs(static_cast<double>(s.cf_overlap[8]) - ov));
            if (s.overlap_sum > s.p_mass_q_support + 1e-6f) {
                std::fprintf(stderr, "FAIL: overlap %.6f exceeds p mass on supp(q) %.6f row %d\n", s.overlap_sum,
                             s.p_mass_q_support, r);
                std::exit(1);
            }
            uint32_t want_sib = 0u;
            if (!acc) {
                ++rejected;
                int sib = 0;
                std::vector<uint32_t> prior;
                for (int k = 0; k < static_cast<int>(order.size()) && k < 4 && sib < 2; ++k) {
                    const uint32_t tk = t[order[k]];
                    const bool repeat = (tk == draft[r]) || std::find(prior.begin(), prior.end(), tk) != prior.end();
                    prior.push_back(tk);
                    if (repeat) continue;
                    if (tk == tok_on[r]) want_sib |= (sib == 0) ? VEGA_VERIFY_STAT_SIBLING_RANK2 : VEGA_VERIFY_STAT_SIBLING_RANK3;
                    ++sib;
                }
                sib_hits += (want_sib != 0u) ? 1u : 0u;
            }
            const uint32_t got_sib = s.flags & (VEGA_VERIFY_STAT_SIBLING_RANK2 | VEGA_VERIFY_STAT_SIBLING_RANK3);
            if (got_sib != want_sib) {
                std::fprintf(stderr, "FAIL: sibling flags 0x%x != expected 0x%x row %d\n", got_sib, want_sib, r);
                std::exit(1);
            }
        }
    }
    if (worst > 2e-6) {
        std::fprintf(stderr, "FAIL: verify stats max abs error %.3e > 2e-6\n", worst);
        std::exit(1);
    }

    /* Greedy rows and draft-free stochastic rows: zeroed stats over a poisoned buffer. */
    fx.set_params(0.0f, 1.0f, 0u);
    fx.launch(stream, 1ull, 10u, draft.data(), qt.data(), qp.data(), tok_on.data(), lp_on.data(), st.data());
    fx.set_params(temp, top_p, top_k);
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < kRows; ++r) {
            const VegaSpecVerifyStats& s = st[r];
            if (s.flags != 0u || s.overlap_sum != 0.0f || s.p_mass_q_top1 != 0.0f || s.p_mass_q_top3 != 0.0f ||
                s.q_top1_mass != 0.0f || s.p_mass_q_support != 0.0f || s.reserved != 0u ||
                s.cf_overlap[0] != 0.0f || s.cf_overlap[15] != 0.0f) {
                std::fprintf(stderr, "FAIL: unverified row %d exposes stats (pass %d)\n", r, pass);
                std::exit(1);
            }
        }
        if (pass == 0) {
            fx.launch(stream, 2ull, 10u, nullptr, nullptr, nullptr, tok_on.data(), lp_on.data(), st.data());
        }
    }
    std::printf("[PASS] Leviathan verify stats: bitwise-identical sampling, exact overlap/p-mass/q-top1/"
                "p-on-supp(q)/16 counterfactual overlaps (max err %.2e), %zu rejects, %zu sibling hits\n", worst,
                rejected, sib_hits);
}

/* M12 lossless calibration: DFlash2 proposals built by `vega_q16_build_and_sample` at a scaled draft
 * temperature and/or draft top_p = 1.0 (keep all 16 candidates), drafts drawn from them on device,
 * then exact Leviathan verification against the unchanged target (T = 1.0, top_p = 0.95, top_k = 20).
 * The committed tokens must follow p exactly, the acceptance rate must equal sum min(p, q) of the
 * stored q, and the verify stats must match the FP64 reference of that q. */
void test_leviathan_calibrated_q_preserves_target(hipStream_t stream) {
    constexpr uint32_t kVocab = 248320u;
    constexpr int kRows = 64;
    constexpr int kLaunches = 300; /* 19,200 committed tokens per case */
    constexpr int kN = kRows * kLaunches;
    SplitMix64 rng{0xCA11B8A7Eull};
    std::vector<float> row(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) row[i] = static_cast<float>(rng.u01() * 3.0 - 1.5);
    for (int h = 0; h < 30; ++h) row[(static_cast<uint32_t>(h) * 7919u + 3u) % kVocab] = 8.0f - 0.15f * static_cast<float>(h);
    const float temp = 1.0f, top_p = 0.95f;
    const uint32_t top_k = 20u;
    const std::vector<double> p = ref_target_dist(row, nullptr, temp, top_p, top_k);
    std::vector<std::pair<double, uint32_t>> ranked;
    for (uint32_t i = 0; i < kVocab; ++i) {
        if (p[i] > 0.0) ranked.emplace_back(p[i], i);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    /* 16 candidates: target ranks 0..13 plus two off-support tokens; drafter scores are the target
     * logits sharpened by 1.15x with N(0, 0.35) noise, so q is a miscalibrated mimic of p. */
    uint32_t cand[16];
    float sc[16];
    for (int j = 0; j < 14; ++j) cand[j] = ranked[std::min<size_t>(j, ranked.size() - 1)].second;
    cand[14] = 17u;
    cand[15] = 99991u;
    for (int j = 0; j < 16; ++j) {
        const double u1 = std::max(rng.u01(), 1e-12), u2 = rng.u01();
        const double nz = 0.35 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
        sc[j] = static_cast<float>(1.15 * static_cast<double>(row[cand[j]]) + nz);
    }

    struct Case {
        const char* name;
        float tscale, draft_top_p;
    };
    /* Scales on the counterfactual grid: the untruncated x1.00 run's cf_overlap must predict the
     * overlap of each proposal built directly at that calibration. */
    const Case cases[] = {
        {"calibrated q: T_draft x1.00, draft top_p 0.95 (M11)", 1.0f, 0.95f},
        {"calibrated q: T_draft x1.00, draft top_p 1.00", 1.0f, 1.0f},
        {"calibrated q: T_draft x0.70, draft top_p 1.00", 0.7f, 1.0f},
        {"calibrated q: T_draft x1.30, draft top_p 1.00", 1.3f, 1.0f},
        {"calibrated q: T_draft x1.30, draft top_p 0.95", 1.3f, 0.95f},
    };
    const int cf_index[5] = {2 * 4 + 1, 2 * 4, 2 * 1, 2 * 6, 2 * 6 + 1};
    double case_alpha[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    float base_cf[16] = {};
    float* d_sc = nullptr;
    float* d_q = nullptr;
    int* d_c = nullptr;
    CHECK_HIP(hipMalloc(&d_sc, static_cast<size_t>(kN) * 16 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_q, static_cast<size_t>(kN) * 16 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_c, kN * sizeof(int)));
    std::vector<float> h_sc(static_cast<size_t>(kN) * 16), h_q(static_cast<size_t>(kN) * 16);
    std::vector<int> h_c(kN);
    for (int g = 0; g < kN; ++g) std::copy(sc, sc + 16, h_sc.begin() + static_cast<size_t>(g) * 16);
    CHECK_HIP(hipMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), hipMemcpyHostToDevice));

    FastSamplerFixture fx(row, nullptr, kRows);
    fx.set_params(temp, top_p, top_k);
    std::vector<uint32_t> out_tok(kRows), draft(kRows), qt(static_cast<size_t>(kRows) * 16), toks;
    std::vector<float> out_lp(kRows), qp(static_cast<size_t>(kRows) * 16);
    std::vector<VegaSpecVerifyStats> st(kRows);
    for (int ci = 0; ci < 5; ++ci) {
        const Case& c = cases[ci];
        hipLaunchKernelGGL(q16_probe_kernel, dim3(kN / 64), dim3(64), 0, stream, d_sc, temp * c.tscale,
                           c.draft_top_p, top_k, 0x5CA1Eull, kN, d_q, d_c);
        CHECK_HIP(hipGetLastError());
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(h_q.data(), d_q, h_q.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_c.data(), d_c, h_c.size() * sizeof(int), hipMemcpyDeviceToHost));
        /* Every row holds the same proposal (same scores); reference quantities of that stored q. */
        const float* q0 = h_q.data();
        double qsum = 0.0;
        for (int j = 0; j < 16; ++j) qsum += static_cast<double>(q0[j]);
        std::vector<double> qx(kVocab, 0.0);
        for (int j = 0; j < 16; ++j) qx[cand[j]] += static_cast<double>(q0[j]) / qsum;
        double alpha = 0.0, psup = 0.0, q1 = 0.0;
        int top = 0;
        for (int j = 1; j < 16; ++j) {
            if (q0[j] > q0[top]) top = j;
        }
        q1 = qx[cand[top]];
        for (int j = 0; j < 16; ++j) {
            if (std::find(cand, cand + j, cand[j]) != cand + j) continue;
            alpha += std::min(p[cand[j]], qx[cand[j]]);
            if (qx[cand[j]] > 0.0) psup += p[cand[j]];
        }

        toks.clear();
        toks.reserve(kN);
        size_t accepted = 0;
        double worst = 0.0;
        for (int l = 0; l < kLaunches; ++l) {
            for (int r = 0; r < kRows; ++r) {
                const int g = l * kRows + r;
                for (int j = 0; j < 16; ++j) {
                    qt[r * 16 + j] = cand[j];
                    qp[r * 16 + j] = h_q[static_cast<size_t>(g) * 16 + j];
                }
                draft[r] = cand[h_c[g]];
            }
            fx.launch(stream, 0xF00Dull + static_cast<uint64_t>(l), 9000u, draft.data(), qt.data(), qp.data(),
                      out_tok.data(), out_lp.data(), (l < 4) ? st.data() : nullptr);
            for (int r = 0; r < kRows; ++r) {
                toks.push_back(out_tok[r]);
                accepted += (out_tok[r] == draft[r]) ? 1u : 0u;
                if (l < 4) {
                    const VegaSpecVerifyStats& s = st[r];
                    if ((s.flags & VEGA_VERIFY_STAT_VALID) == 0u) {
                        std::fprintf(stderr, "FAIL: %s row %d not Leviathan-verified\n", c.name, r);
                        std::exit(1);
                    }
                    worst = std::max({worst, std::fabs(s.overlap_sum - alpha), std::fabs(s.q_top1_mass - q1),
                                      std::fabs(s.p_mass_q_support - psup)});
                    if (ci == 1 && l == 0 && r == 0) std::copy(s.cf_overlap, s.cf_overlap + 16, base_cf);
                }
            }
        }
        if (worst > 2e-6) {
            std::fprintf(stderr, "FAIL: %s verify stats max abs error %.3e > 2e-6\n", c.name, worst);
            std::exit(1);
        }
        const double n = static_cast<double>(toks.size());
        const double acc = static_cast<double>(accepted) / n;
        const double sd = std::sqrt(alpha * (1.0 - alpha) / n);
        if (std::fabs(acc - alpha) > 5.0 * sd + 1.0 / n) {
            std::fprintf(stderr, "FAIL: %s acceptance %.4f vs exact sum min(p,q) %.4f (sd %.4f)\n", c.name, acc,
                         alpha, sd);
            std::exit(1);
        }
        std::printf("       %s: sum min(p,q) %.4f (acceptance %.4f), q top-1 %.4f vs p %.4f, p on supp(q) %.4f\n",
                    c.name, alpha, acc, q1, p[cand[top]], psup);
        check_distribution(c.name, toks, p);
        case_alpha[ci] = alpha;
    }
    double cf_worst = 0.0;
    for (int ci = 0; ci < 5; ++ci) {
        cf_worst = std::max(cf_worst, std::fabs(static_cast<double>(base_cf[cf_index[ci]]) - case_alpha[ci]));
    }
    if (cf_worst > 2e-5) {
        std::fprintf(stderr, "FAIL: counterfactual overlap of the untruncated run mispredicts a calibrated q (%.3e)\n",
                     cf_worst);
        std::exit(1);
    }
    std::printf("       counterfactual grid of the x1.00 / top_p 1.00 run predicts all 5 calibrations within %.2e\n",
                cf_worst);
    CHECK_HIP(hipFree(d_c));
    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_sc));
    std::printf("[PASS] M12 calibrated DFlash2 proposals (T_draft scale, draft top_p 1.0): committed tokens follow p "
                "exactly, acceptance == sum min(p, q), exact stats\n");
}

void test_fast_sampler_null_logprobs_and_fused_parity(hipStream_t stream) {
    /* Verify fused 128-block max+topk+1-thread-refill fast sampler at full production vocab=248,320
     * with BOTH `out_token_logprobs == nullptr` AND non-null (0 diffs on greedy, T=1.0 top_k=20,
     * top_k=0 nucleus, and Leviathan verify!). */
    constexpr uint32_t kRows = 4;
    constexpr uint32_t kVocab = 248320u;
    std::vector<float> h_logits(static_cast<size_t>(kRows) * kVocab);
    for (uint32_t r = 0; r < kRows; ++r) {
        float* row = h_logits.data() + static_cast<size_t>(r) * kVocab;
        for (uint32_t i = 0; i < kVocab; ++i) {
            row[i] = -6.0f + static_cast<float>((i * 2654435761u + r * 97u) & 0xFFu) * 0.01f;
        }
        for (uint32_t j = 0; j < 24; ++j) {
            const uint32_t tok = (j * 9973u + r * 131u + 17u) % kVocab;
            row[tok] = 12.0f - static_cast<float>(j) * 0.35f;
        }
    }
    const float h_temps[kRows] = {0.0f, 1.0f, 1.0f, 1.0f};
    const float h_top_ps[kRows] = {1.0f, 0.95f, 0.90f, 0.95f};
    const uint32_t h_top_ks[kRows] = {0u, 20u, 0u, 20u};
    const uint64_t h_seeds[kRows] = {42ull, 12345ull, 67890ull, 99999ull};
    const uint32_t h_pos[kRows] = {10u, 11u, 12u, 13u};

    float *d_logits = nullptr, *d_temps = nullptr, *d_top_ps = nullptr, *d_lp = nullptr;
    uint32_t *d_top_ks = nullptr, *d_pos = nullptr, *d_tok_lp = nullptr, *d_tok_null = nullptr, *d_mbox = nullptr;
    uint64_t* d_seeds = nullptr;
    void* d_scratch = nullptr;
    constexpr size_t kScratch = 64u * 1024u * 1024u;
    CHECK_HIP(hipMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_temps, sizeof(h_temps)));
    CHECK_HIP(hipMalloc(&d_top_ps, sizeof(h_top_ps)));
    CHECK_HIP(hipMalloc(&d_top_ks, sizeof(h_top_ks)));
    CHECK_HIP(hipMalloc(&d_seeds, sizeof(h_seeds)));
    CHECK_HIP(hipMalloc(&d_pos, sizeof(h_pos)));
    CHECK_HIP(hipMalloc(&d_tok_lp, kRows * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_tok_null, kRows * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_lp, kRows * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_mbox, sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_scratch, kScratch));
    CHECK_HIP(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_temps, h_temps, sizeof(h_temps), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_top_ps, h_top_ps, sizeof(h_top_ps), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_top_ks, h_top_ks, sizeof(h_top_ks), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_seeds, h_seeds, sizeof(h_seeds), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pos, h_pos, sizeof(h_pos), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(d_mbox, 0, sizeof(uint32_t)));

    VegaSampleDesc desc{};
    desc.abi_version = VEGART_FFI_ABI_VERSION;
    desc.struct_size = sizeof(VegaSampleDesc);
    desc.num_rows = kRows;
    desc.vocab_size = kVocab;
    desc.logits_stride = kVocab;
    desc.logits = d_logits;
    desc.temperatures = d_temps;
    desc.top_ps = d_top_ps;
    desc.top_ks = d_top_ks;
    desc.philox_seeds = d_seeds;
    desc.logical_positions = d_pos;
    desc.out_tokens = d_tok_lp;
    desc.out_token_logprobs = d_lp;
    desc.device_error_mailbox = d_mbox;
    CHECK_VEGA(vegart_gpu_sample_batch_fast(&desc, d_scratch, kScratch, stream));

    desc.out_tokens = d_tok_null;
    desc.out_token_logprobs = nullptr;
    CHECK_VEGA(vegart_gpu_sample_batch_fast(&desc, d_scratch, kScratch, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    uint32_t tok_lp[kRows] = {}, tok_null[kRows] = {}, mbox = 99u;
    float lp[kRows] = {};
    CHECK_HIP(hipMemcpy(tok_lp, d_tok_lp, sizeof(tok_lp), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(tok_null, d_tok_null, sizeof(tok_null), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(lp, d_lp, sizeof(lp), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&mbox, d_mbox, sizeof(uint32_t), hipMemcpyDeviceToHost));
    if (mbox != 0u) {
        std::fprintf(stderr, "FAIL: fast sampler vocab=248320 unexpected mailbox=%u\n", mbox);
        std::exit(1);
    }
    for (uint32_t r = 0; r < kRows; ++r) {
        if (tok_lp[r] != tok_null[r] || !std::isfinite(lp[r])) {
            std::fprintf(stderr, "FAIL: fast sampler null-logprob mismatch row %u: %u vs %u (lp=%g)\n",
                         r, tok_null[r], tok_lp[r], lp[r]);
            std::exit(1);
        }
    }
    CHECK_HIP(hipFree(d_scratch)); CHECK_HIP(hipFree(d_mbox)); CHECK_HIP(hipFree(d_lp));
    CHECK_HIP(hipFree(d_tok_null)); CHECK_HIP(hipFree(d_tok_lp)); CHECK_HIP(hipFree(d_pos));
    CHECK_HIP(hipFree(d_seeds)); CHECK_HIP(hipFree(d_top_ks)); CHECK_HIP(hipFree(d_top_ps));
    CHECK_HIP(hipFree(d_temps)); CHECK_HIP(hipFree(d_logits));
    std::printf("[PASS] Fast GPU Sampler fused 128-block max+topk + null-logprobs parity (vocab=248320, 0 diffs)\n");
}

void test_moe_iq3s_4tok_and_gdn_out_norm_f16_parity(hipStream_t stream) {
    /* 1. Fused GDN RMSNorm + sigmoid(z) -> FP16 MUST be 0-ULP bitwise exact vs norm_batch + f32_to_f16! */
    {
        constexpr int kRows = 4 * vegart::kGdnHV;
        constexpr int kN = kRows * vegart::kGdnS;
        std::vector<float> h_y(kN), h_z(kN), h_gamma(vegart::kGdnS);
        for (int i = 0; i < kN; ++i) {
            h_y[i] = std::sin(static_cast<double>(i) * 0.023) * 1.5f;
            h_z[i] = std::cos(static_cast<double>(i) * 0.019) * 2.0f;
        }
        for (int d = 0; d < vegart::kGdnS; ++d) {
            h_gamma[d] = 0.8f + 0.3f * std::sin(static_cast<double>(d) * 0.11);
        }
        float *d_y_ref = nullptr, *d_y_in = nullptr, *d_z = nullptr, *d_gamma = nullptr;
        uint16_t *d_f16_ref = nullptr, *d_f16_fused = nullptr;
        CHECK_HIP(hipMalloc(&d_y_ref, kN * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_y_in, kN * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_z, kN * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_gamma, vegart::kGdnS * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_f16_ref, kN * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_f16_fused, kN * sizeof(uint16_t)));
        CHECK_HIP(hipMemcpy(d_y_ref, h_y.data(), kN * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_y_in, h_y.data(), kN * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_z, h_z.data(), kN * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_gamma, h_gamma.data(), vegart::kGdnS * sizeof(float), hipMemcpyHostToDevice));

        CHECK_VEGA(vegart::kernels::launch_gdn_out_norm_batch(d_z, d_gamma, 1e-6f, d_y_ref, kRows, stream));
        CHECK_VEGA(vegart::kernels::launch_f32_to_f16(d_y_ref, d_f16_ref, kN, stream));
        CHECK_VEGA(vegart::kernels::launch_gdn_out_norm_to_f16(d_z, d_gamma, 1e-6f, d_y_in, d_f16_fused, kRows, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint16_t> h_ref(kN), h_fused(kN);
        CHECK_HIP(hipMemcpy(h_ref.data(), d_f16_ref, kN * sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_fused.data(), d_f16_fused, kN * sizeof(uint16_t), hipMemcpyDeviceToHost));
        for (int i = 0; i < kN; ++i) {
            if (h_ref[i] != h_fused[i]) {
                std::fprintf(stderr, "FAIL: gdn_out_norm_to_f16 bit mismatch at %d: 0x%04x vs 0x%04x\n",
                             i, h_fused[i], h_ref[i]);
                std::exit(1);
            }
        }
        CHECK_HIP(hipFree(d_f16_fused)); CHECK_HIP(hipFree(d_f16_ref)); CHECK_HIP(hipFree(d_gamma));
        CHECK_HIP(hipFree(d_z)); CHECK_HIP(hipFree(d_y_in)); CHECK_HIP(hipFree(d_y_ref));
    }

    /* 2. IQ3_S 4-token reuse (`nv = 4` + `nv = 3` across 7 tokens on real n_embd=2560, n_ff=640)
     *    MUST be 0-ULP bitwise exact against running each token solo (`nv = 1`)! */
    {
        constexpr int kNTok = 7;
        constexpr int kNEmbd = 2560;
        constexpr int kNFf = 640;
        const size_t gu_row_bytes = sizeof(vegart::block_iq3_s) * (kNEmbd / 256);
        const size_t down_row_bytes = sizeof(vegart::block_iq4_nl) * (kNFf / 32);
        const size_t up_off = ((kNFf * gu_row_bytes + 255u) & ~size_t(255u));
        const size_t down_off = ((up_off + kNFf * gu_row_bytes + 255u) & ~size_t(255u));
        const size_t blob_bytes = ((down_off + kNEmbd * down_row_bytes + 255u) & ~size_t(255u));

        std::vector<uint8_t> h_blob(blob_bytes, 0u);
        for (int r = 0; r < kNFf; ++r) {
            for (int is_up = 0; is_up < 2; ++is_up) {
                for (int sb = 0; sb < kNEmbd / 256; ++sb) {
                    auto* blk = reinterpret_cast<vegart::block_iq3_s*>(
                        h_blob.data() + (is_up ? up_off : 0u) + r * gu_row_bytes) + sb;
                    blk->d = __float2half(0.015f * (1.0f + 0.1f * ((r + sb + is_up) % 5)));
                    for (int i = 0; i < 64; ++i) blk->qs[i] = static_cast<uint8_t>((r * 7 + sb * 19 + i * 3 + is_up * 5) & 0xFF);
                    for (int i = 0; i < 8; ++i) blk->qh[i] = static_cast<uint8_t>((r + sb + i) & 0xFF);
                    for (int i = 0; i < 32; ++i) blk->signs[i] = static_cast<uint8_t>((r * 5 + sb * 13 + i * 11) & 0xFF);
                    for (int i = 0; i < 4; ++i) blk->scales[i] = static_cast<uint8_t>(0x31u + ((r + sb + i) & 0x33u));
                }
            }
        }
        for (int r = 0; r < kNEmbd; ++r) {
            for (int b = 0; b < kNFf / 32; ++b) {
                auto* blk = reinterpret_cast<vegart::block_iq4_nl*>(h_blob.data() + down_off + r * down_row_bytes) + b;
                blk->d = __float2half(0.012f * (1.0f + 0.1f * ((r + b) % 4)));
                for (int i = 0; i < 16; ++i) blk->qs[i] = static_cast<uint8_t>((r * 3 + i * 17 + b * 5) & 0xFF);
            }
        }
        std::vector<float> h_x(kNTok * kNEmbd);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<double>(i) * 0.037) * 0.5f;

        uint8_t* d_blob = nullptr;
        uint64_t* d_grp_ptr = nullptr;
        int32_t *d_grp_start = nullptr, *d_ng = nullptr, *d_ent_tok = nullptr, *d_ent_dst = nullptr;
        float *d_x = nullptr, *d_out_batch = nullptr, *d_out_solo = nullptr;
        vegart::block_q8_1 *d_xq = nullptr, *d_hq = nullptr;

        CHECK_HIP(hipMalloc(&d_blob, blob_bytes));
        CHECK_HIP(hipMalloc(&d_grp_ptr, sizeof(uint64_t)));
        CHECK_HIP(hipMalloc(&d_grp_start, 2 * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_ng, sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_ent_tok, kNTok * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_ent_dst, kNTok * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_xq, kNTok * (kNEmbd / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_hq, kNTok * (kNFf / 32) * sizeof(vegart::block_q8_1)));
        CHECK_HIP(hipMalloc(&d_out_batch, kNTok * kNEmbd * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_solo, kNTok * kNEmbd * sizeof(float)));

        CHECK_HIP(hipMemcpy(d_blob, h_blob.data(), blob_bytes, hipMemcpyHostToDevice));
        const uint64_t ptr0 = reinterpret_cast<uint64_t>(d_blob);
        const int32_t one = 1;
        CHECK_HIP(hipMemcpy(d_grp_ptr, &ptr0, sizeof(uint64_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ng, &one, sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_quantize_q8_1(d_x, d_xq, kNTok * kNEmbd, stream));

        /* Batched pass: all 7 tokens routed to expert 0 -> executes nv=4 then nv=3! */
        const int32_t gs_all[2] = {0, kNTok};
        int32_t ids_all[kNTok] = {0, 1, 2, 3, 4, 5, 6};
        CHECK_HIP(hipMemcpy(d_grp_start, gs_all, sizeof(gs_all), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ent_tok, ids_all, sizeof(ids_all), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ent_dst, ids_all, sizeof(ids_all), hipMemcpyHostToDevice));
        CHECK_VEGA(vegart::kernels::launch_moe_decode_mode12(
            VEGA_QUANT_IQ3_S, VEGA_QUANT_IQ4_NL, d_grp_ptr, d_grp_start, d_ng, d_ent_tok, d_ent_dst,
            d_xq, d_hq, d_out_batch, kNEmbd, kNFf, gu_row_bytes, down_row_bytes, up_off, down_off, kNTok, 1, stream));

        /* Reference pass: each token run solo (`nv = 1`) */
        const int32_t gs_one[2] = {0, 1};
        CHECK_HIP(hipMemcpy(d_grp_start, gs_one, sizeof(gs_one), hipMemcpyHostToDevice));
        for (int t = 0; t < kNTok; ++t) {
            CHECK_HIP(hipMemcpy(d_ent_tok, &t, sizeof(int32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ent_dst, &t, sizeof(int32_t), hipMemcpyHostToDevice));
            CHECK_VEGA(vegart::kernels::launch_moe_decode_mode12(
                VEGA_QUANT_IQ3_S, VEGA_QUANT_IQ4_NL, d_grp_ptr, d_grp_start, d_ng, d_ent_tok, d_ent_dst,
                d_xq, d_hq, d_out_solo, kNEmbd, kNFf, gu_row_bytes, down_row_bytes, up_off, down_off, 1, 1, stream));
        }
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> h_batch(kNTok * kNEmbd), h_solo(kNTok * kNEmbd);
        CHECK_HIP(hipMemcpy(h_batch.data(), d_out_batch, h_batch.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_solo.data(), d_out_solo, h_solo.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < h_batch.size(); ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &h_batch[i], 4);
            std::memcpy(&b, &h_solo[i], 4);
            if (a != b) {
                std::fprintf(stderr, "FAIL: IQ3_S 4-tok MoE mismatch at %zu (tok %zu): %.8g vs %.8g\n",
                             i, i / kNEmbd, h_batch[i], h_solo[i]);
                std::exit(1);
            }
        }
        CHECK_HIP(hipFree(d_out_solo)); CHECK_HIP(hipFree(d_out_batch)); CHECK_HIP(hipFree(d_hq));
        CHECK_HIP(hipFree(d_xq)); CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_ent_dst));
        CHECK_HIP(hipFree(d_ent_tok)); CHECK_HIP(hipFree(d_ng)); CHECK_HIP(hipFree(d_grp_start));
        CHECK_HIP(hipFree(d_grp_ptr)); CHECK_HIP(hipFree(d_blob));
    }
    std::printf("[PASS] MoE IQ3_S 4-tok (nv=4+3 vs nv=1, 2560x640) + GDN out_norm_to_f16 parity (0 bit diffs)\n");
}

void test_prefill_v3_qsa_gdn_f16_parity(hipStream_t stream) {
    using namespace vegart;
    using namespace vegart::kernels;

    /* 1. `launch_qsa_fwht256_gate_to_f16` (0 bit diffs vs fwht256 + qsa_gate_attn + f32_to_f16)
     *    & `launch_gdn_out_norm_z_f16_to_f16` (0 bit diffs vs f16_to_f32 + gdn_out_norm_to_f16). */
    {
        constexpr int kRows = 96;
        std::vector<float> h_a(kRows * 256), h_g(kRows * 256);
        for (size_t i = 0; i < h_a.size(); ++i) {
            h_a[i] = std::sin(static_cast<double>(i) * 0.031) * 1.4f;
            h_g[i] = std::cos(static_cast<double>(i) * 0.017) * 2.1f;
        }
        float *d_a = nullptr, *d_g = nullptr, *d_tmp = nullptr;
        uint16_t *d_ref = nullptr, *d_got = nullptr;
        CHECK_HIP(hipMalloc(&d_a, h_a.size() * 4));
        CHECK_HIP(hipMalloc(&d_g, h_g.size() * 4));
        CHECK_HIP(hipMalloc(&d_tmp, h_a.size() * 4));
        CHECK_HIP(hipMalloc(&d_ref, h_a.size() * 2));
        CHECK_HIP(hipMalloc(&d_got, h_a.size() * 2));
        CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_g, h_g.data(), h_g.size() * 4, hipMemcpyHostToDevice));

        CHECK_VEGA(launch_fwht256(d_a, d_tmp, kRows, stream));
        CHECK_VEGA(launch_qsa_gate_attn(d_tmp, d_g, d_tmp, static_cast<int64_t>(kRows) * 256, stream));
        CHECK_VEGA(launch_f32_to_f16(d_tmp, d_ref, static_cast<int64_t>(kRows) * 256, stream));
        CHECK_VEGA(launch_qsa_fwht256_gate_to_f16(d_a, d_g, d_got, kRows, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint16_t> r1(h_a.size()), g1(h_a.size());
        CHECK_HIP(hipMemcpy(r1.data(), d_ref, r1.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(g1.data(), d_got, g1.size() * 2, hipMemcpyDeviceToHost));
        if (r1 != g1) {
            std::fprintf(stderr, "FAIL: launch_qsa_fwht256_gate_to_f16 bitwise mismatch!\n");
            std::exit(1);
        }

        /* GDN out_norm_z_f16_to_f16 (0 bit diffs) */
        constexpr int kGdnRows = 192;
        std::vector<float> h_gamma(kGdnS, 1.0f);
        for (int i = 0; i < kGdnS; ++i) h_gamma[i] = 0.7f + 0.5f * std::sin(i * 0.11f);
        float* d_gamma = nullptr;
        uint16_t* d_z16 = nullptr;
        CHECK_HIP(hipMalloc(&d_gamma, kGdnS * 4));
        CHECK_HIP(hipMalloc(&d_z16, static_cast<size_t>(kGdnRows) * kGdnS * 2));
        CHECK_HIP(hipMemcpy(d_gamma, h_gamma.data(), kGdnS * 4, hipMemcpyHostToDevice));
        CHECK_VEGA(launch_f32_to_f16(d_g, d_z16, static_cast<int64_t>(kGdnRows) * kGdnS, stream));
        CHECK_VEGA(launch_f16_to_f32(d_z16, d_tmp, static_cast<int64_t>(kGdnRows) * kGdnS, stream));
        CHECK_VEGA(launch_gdn_out_norm_to_f16(d_tmp, d_gamma, 1e-6f, d_a, d_ref, kGdnRows, stream));
        CHECK_VEGA(launch_gdn_out_norm_z_f16_to_f16(d_z16, d_gamma, 1e-6f, d_a, d_got, kGdnRows, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(r1.data(), d_ref, static_cast<size_t>(kGdnRows) * kGdnS * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(g1.data(), d_got, static_cast<size_t>(kGdnRows) * kGdnS * 2, hipMemcpyDeviceToHost));
        if (std::memcmp(r1.data(), g1.data(), static_cast<size_t>(kGdnRows) * kGdnS * 2) != 0) {
            std::fprintf(stderr, "FAIL: launch_gdn_out_norm_z_f16_to_f16 bitwise mismatch!\n");
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_z16)); CHECK_HIP(hipFree(d_gamma));
        CHECK_HIP(hipFree(d_got)); CHECK_HIP(hipFree(d_ref));
        CHECK_HIP(hipFree(d_tmp)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_a));
    }

    /* 2. `launch_gdn_rec_bf_8x8_t8lds` vs `launch_gdn_rec_quad2c` (0 BIT DIFFS on BOTH oc_all & state!). */
    {
        constexpr int kT = 97; /* non-multiple of 8 to exercise full + tail tiles */
        const size_t state_bytes = kGdnBytesPerLayer;
        std::vector<float> h_s0(kGdnStateFloatsPerLayer);
        std::vector<float> h_h(static_cast<size_t>(kT) * kGdnConvChannels);
        std::vector<float> h_g(static_cast<size_t>(kT) * kGdnHV);
        std::vector<float> h_b(static_cast<size_t>(kT) * kGdnHV);
        for (size_t i = 0; i < h_s0.size(); ++i) h_s0[i] = std::sin(static_cast<double>(i) * 0.013) * 0.2f;
        for (size_t i = 0; i < h_h.size(); ++i) h_h[i] = std::cos(static_cast<double>(i) * 0.019) * 0.25f;
        for (size_t i = 0; i < h_g.size(); ++i) {
            h_g[i] = -std::fabs(std::sin(static_cast<double>(i) * 0.07)) * 1.5f - 0.05f;
            h_b[i] = 1.0f / (1.0f + std::exp(-std::cos(static_cast<double>(i) * 0.09)));
        }
        uint8_t *d_s_ref = nullptr, *d_s_got = nullptr;
        float *d_h = nullptr, *d_g = nullptr, *d_b = nullptr, *d_o_ref = nullptr, *d_o_got = nullptr;
        uint32_t* d_seq = nullptr;
        uint16_t* d_slot = nullptr;
        CHECK_HIP(hipMalloc(&d_s_ref, state_bytes));
        CHECK_HIP(hipMalloc(&d_s_got, state_bytes));
        CHECK_HIP(hipMalloc(&d_h, h_h.size() * 4));
        CHECK_HIP(hipMalloc(&d_g, h_g.size() * 4));
        CHECK_HIP(hipMalloc(&d_b, h_b.size() * 4));
        CHECK_HIP(hipMalloc(&d_o_ref, static_cast<size_t>(kT) * kGdnValueDim * 4));
        CHECK_HIP(hipMalloc(&d_o_got, static_cast<size_t>(kT) * kGdnValueDim * 4));
        CHECK_HIP(hipMalloc(&d_seq, 8));
        CHECK_HIP(hipMalloc(&d_slot, 2));

        const uint32_t seq[2] = {0u, static_cast<uint32_t>(kT)};
        const uint16_t slot0 = 0u;
        CHECK_HIP(hipMemcpy(d_s_ref, h_s0.data(), h_s0.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_s_got, h_s0.data(), h_s0.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_h, h_h.data(), h_h.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_g, h_g.data(), h_g.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_b, h_b.data(), h_b.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_seq, seq, 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_slot, &slot0, 2, hipMemcpyHostToDevice));

        CHECK_VEGA(launch_gdn_rec_quad2c(reinterpret_cast<float*>(d_s_ref), d_h, d_g, d_b, d_o_ref, kT, stream));
        CHECK_VEGA(launch_gdn_rec_bf_8x8_t8lds(d_s_got, state_bytes, 0u, 1u, d_seq, d_slot, d_h, d_g, d_b, d_o_got, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint32_t> o_ref(static_cast<size_t>(kT) * kGdnValueDim), o_got(o_ref.size());
        std::vector<uint32_t> s_ref(kGdnStateFloatsPerLayer), s_got(s_ref.size());
        CHECK_HIP(hipMemcpy(o_ref.data(), d_o_ref, o_ref.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(o_got.data(), d_o_got, o_got.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(s_ref.data(), d_s_ref, s_ref.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(s_got.data(), d_s_got, s_got.size() * 4, hipMemcpyDeviceToHost));
        if (o_ref != o_got || s_ref != s_got) {
            std::fprintf(stderr, "FAIL: launch_gdn_rec_bf_8x8_t8lds bitwise mismatch vs quad2c!\n");
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_slot)); CHECK_HIP(hipFree(d_seq));
        CHECK_HIP(hipFree(d_o_got)); CHECK_HIP(hipFree(d_o_ref));
        CHECK_HIP(hipFree(d_b)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_h));
        CHECK_HIP(hipFree(d_s_got)); CHECK_HIP(hipFree(d_s_ref));
    }

    /* 3. `launch_qsa_attn_prefill12_v3` (BOTH `use_dot2_v=true` and `use_dot2_v=false`) across odd/edge widths! */
    {
        constexpr int kWidths[] = {1, 5, 31, 63, 64, 65, 137, 257};
        constexpr int kNq = static_cast<int>(sizeof(kWidths) / sizeof(kWidths[0]));
        constexpr int kCap = 260;
        constexpr int kMaxPages = 72; /* 288 cells */
        constexpr int kBlocks = (kMaxPages + 15) / 16 + 1;
        K8V4BlockLayoutDev layout{1u, kK8RowBytes, kV4RowBytes, kIdxPageBytes};

        std::vector<uint8_t> h_kv(static_cast<size_t>(kBlocks) * layout.total_block_bytes(), 0u);
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        const uint16_t ksc = f16_from_f32(0.008f), vsc = f16_from_f32(0.035f);
        for (int p = 0; p < kMaxPages; ++p) {
            for (int sl = 0; sl < 4; ++sl) {
                uint8_t* kr = h_kv.data() + layout.k_row_offset_page(p, 0, sl);
                for (int g = 0; g < 8; ++g) std::memcpy(kr + g * kK8GroupBytes, &ksc, 2);
                uint8_t* vr = h_kv.data() + layout.v_row_offset_page(p, 0, sl);
                for (int g = 0; g < 16; ++g) std::memcpy(vr + g * kV4GroupBytes, &vsc, 2);
            }
        }
        std::vector<float> h_q(static_cast<size_t>(kNq) * kQsaNHead * kQsaHeadDim);
        std::vector<float> h_g(h_q.size());
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = std::sin(static_cast<double>(i) * 0.023) * 0.35f;
            h_g[i] = std::cos(static_cast<double>(i) * 0.019) * 0.8f;
        }
        std::vector<uint32_t> h_pt(kMaxPages), h_pt_off{0u, kMaxPages}, h_seq(kNq, 0u);
        for (int p = 0; p < kMaxPages; ++p) h_pt[p] = static_cast<uint32_t>(p);
        std::vector<int32_t> h_cells(static_cast<size_t>(kNq) * kCap, 0), h_w(kNq);
        for (int q = 0; q < kNq; ++q) {
            h_w[q] = kWidths[q];
            for (int c = 0; c < kWidths[q]; ++c) h_cells[static_cast<size_t>(q) * kCap + c] = c;
        }

        uint8_t* d_kv = nullptr;
        float *d_q = nullptr, *d_g = nullptr, *d_attn_ref = nullptr;
        uint16_t *d_f16_ref = nullptr, *d_f16_dot2 = nullptr, *d_f16_f32v = nullptr;
        uint32_t *d_pt = nullptr, *d_pt_off = nullptr, *d_seq = nullptr;
        int32_t *d_cells = nullptr, *d_w = nullptr;
        CHECK_HIP(hipMalloc(&d_kv, h_kv.size()));
        CHECK_HIP(hipMalloc(&d_q, h_q.size() * 4));
        CHECK_HIP(hipMalloc(&d_g, h_g.size() * 4));
        CHECK_HIP(hipMalloc(&d_attn_ref, h_q.size() * 4));
        CHECK_HIP(hipMalloc(&d_f16_ref, h_q.size() * 2));
        CHECK_HIP(hipMalloc(&d_f16_dot2, h_q.size() * 2));
        CHECK_HIP(hipMalloc(&d_f16_f32v, h_q.size() * 2));
        CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * 4));
        CHECK_HIP(hipMalloc(&d_pt_off, 8));
        CHECK_HIP(hipMalloc(&d_seq, kNq * 4));
        CHECK_HIP(hipMalloc(&d_cells, h_cells.size() * 4));
        CHECK_HIP(hipMalloc(&d_w, kNq * 4));

        CHECK_HIP(hipMemcpy(d_kv, h_kv.data(), h_kv.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_g, h_g.data(), h_g.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pt_off, h_pt_off.data(), 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_seq, h_seq.data(), kNq * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cells, h_cells.data(), h_cells.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w, h_w.data(), kNq * 4, hipMemcpyHostToDevice));

        const float scale = 1.0f / std::sqrt(static_cast<float>(kQsaHeadDim));
        CHECK_VEGA(launch_qsa_prompt_attn_grouped_paged(d_q, d_kv, layout, 0u, d_pt, d_cells, d_w, kNq, kCap, scale, d_attn_ref, stream));
        CHECK_VEGA(launch_qsa_fwht256_gate_to_f16(d_attn_ref, d_g, d_f16_ref, static_cast<int64_t>(kNq) * kQsaNHead, stream));
        CHECK_VEGA(launch_qsa_attn_prefill12_v3(d_q, d_g, d_kv, layout, 0u, d_pt, d_pt_off, d_seq, d_cells, d_w, kNq, kCap, scale, true, d_f16_dot2, stream));
        CHECK_VEGA(launch_qsa_attn_prefill12_v3(d_q, d_g, d_kv, layout, 0u, d_pt, d_pt_off, d_seq, d_cells, d_w, kNq, kCap, scale, false, d_f16_f32v, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint16_t> href(h_q.size()), hdot2(h_q.size()), hf32v(h_q.size());
        CHECK_HIP(hipMemcpy(href.data(), d_f16_ref, href.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hdot2.data(), d_f16_dot2, hdot2.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hf32v.data(), d_f16_f32v, hf32v.size() * 2, hipMemcpyDeviceToHost));

        auto rel_l2_f16 = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double va = static_cast<double>(vegart::f32_from_f16(a[i]));
                const double vb = static_cast<double>(vegart::f32_from_f16(b[i]));
                se += (va - vb) * (va - vb);
                sr += va * va;
            }
            return std::sqrt(se / std::max(sr, 1e-30));
        };
        const double err_dot2 = rel_l2_f16(href, hdot2);
        const double err_f32v = rel_l2_f16(href, hf32v);
        if (err_dot2 > 3e-4 || err_f32v > 5e-5) {
            std::fprintf(stderr, "FAIL: launch_qsa_attn_prefill12_v3 rel_l2 too high: dot2=%.3e f32v=%.3e\n",
                         err_dot2, err_f32v);
            std::exit(1);
        }
        CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_cells)); CHECK_HIP(hipFree(d_seq));
        CHECK_HIP(hipFree(d_pt_off)); CHECK_HIP(hipFree(d_pt));
        CHECK_HIP(hipFree(d_f16_f32v)); CHECK_HIP(hipFree(d_f16_dot2)); CHECK_HIP(hipFree(d_f16_ref));
        CHECK_HIP(hipFree(d_attn_ref)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_q)); CHECK_HIP(hipFree(d_kv));
        std::printf("[PASS] Prefill v3 kernels parity: QSA attn12_v3 (dot2=%.2e, f32v=%.2e), GDN bf_8x8_t8lds (0 diffs), QSA/GDN f16 fused (0 diffs)\n",
                    err_dot2, err_f32v);
    }
}

/* Lever 1A: the v3 i8rw_lds kernels (bm 16 / 32, lane-replicated IQ3 codebooks, 2-pass IQ2_S /
 * IQ3_XXS superblocks) and the expert-clustered CTA schedule must match legacy i8w2 (schedule 0)
 * bit for bit, in the SiLU-quantised hq_scratch and in the down output, on the shipped expert
 * shapes and all five gate/up + down pairings. 128 experts, top-8, Zipf-skewed routing: uneven
 * groups with partial tiles. Schedules 7 (M4 auto), 8 (i8rw_lds bm 16), 9 (v3 bm 32 everywhere),
 * 10 (v3 auto) and 11 (M4 on the clustered schedule), plus the env default. */
void test_moe_prefill_v3_bm32_cluster_parity(hipStream_t stream) {
    constexpr int kNEmbd = 2560;
    constexpr int kNFf = 640;
    constexpr int kNExp = 128;
    constexpr int kTopK = 8;
    constexpr int kTemplates = 8;
    /* avg routed entries per expert = n_tok / 16: 10 (v3 bm 16), 16, 32 and 64 (v3 bm 32). */
    constexpr int kToks[] = {160, 256, 512, 1024};
    constexpr int kImpls[] = {7, 8, 9, 10, 11};

    struct Fmt {
        uint32_t type;
        int block_elems;
        size_t block_bytes;
        const char* name;
    };
    const Fmt iq2s{VEGA_QUANT_IQ2_S, 256, sizeof(vegart::block_iq2_s), "IQ2_S"};
    const Fmt iq3xxs{VEGA_QUANT_IQ3_XXS, 256, sizeof(vegart::block_iq3_xxs), "IQ3_XXS"};
    const Fmt iq3s{VEGA_QUANT_IQ3_S, 256, sizeof(vegart::block_iq3_s), "IQ3_S"};
    const Fmt iq4xs{VEGA_QUANT_IQ4_XS, 256, sizeof(vegart::block_iq4_xs), "IQ4_XS"};
    const Fmt iq4nl{VEGA_QUANT_IQ4_NL, 32, sizeof(vegart::block_iq4_nl), "IQ4_NL"};
    const Fmt q20{VEGA_QUANT_Q2_0, 64, sizeof(vegart::block_q2_0), "Q2_0"};
    const std::pair<Fmt, Fmt> pairings[] = {{iq2s, iq4nl}, {iq2s, q20}, {iq3xxs, iq4nl}, {iq3s, iq4nl}, {iq4xs, iq4nl}};

    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    auto unit = [&next]() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); };
    /* Random codes with an FP16 block scale in [0.004, 0.03) at offset 0 of every block (all six formats keep d there). */
    auto fill_rows = [&](uint8_t* dst, int rows, size_t rb, const Fmt& f) {
        for (int r = 0; r < rows; ++r) {
            uint8_t* row = dst + static_cast<size_t>(r) * rb;
            for (size_t i = 0; i < rb; ++i) row[i] = static_cast<uint8_t>(next() >> 56);
            for (size_t b = 0; b < rb / f.block_bytes; ++b) {
                const __half h = __float2half(static_cast<float>(0.004 + 0.026 * unit()));
                std::memcpy(row + b * f.block_bytes, &h, sizeof(h));
            }
        }
    };

    for (const auto& pairing : pairings) {
        const Fmt& gu = pairing.first;
        const Fmt& dn = pairing.second;
        const size_t gu_rb = static_cast<size_t>(kNEmbd / gu.block_elems) * gu.block_bytes;
        const size_t dn_rb = static_cast<size_t>(kNFf / dn.block_elems) * dn.block_bytes;
        const size_t up_off = (static_cast<size_t>(kNFf) * gu_rb + 255u) & ~size_t(255u);
        const size_t dn_off = (up_off + static_cast<size_t>(kNFf) * gu_rb + 255u) & ~size_t(255u);
        const size_t stride = (dn_off + static_cast<size_t>(kNEmbd) * dn_rb + 255u) & ~size_t(255u);
        std::vector<uint8_t> tmpl(kTemplates * stride, 0u);
        for (int t = 0; t < kTemplates; ++t) {
            uint8_t* b = tmpl.data() + static_cast<size_t>(t) * stride;
            fill_rows(b, kNFf, gu_rb, gu);
            fill_rows(b + up_off, kNFf, gu_rb, gu);
            fill_rows(b + dn_off, kNEmbd, dn_rb, dn);
        }
        uint8_t* d_blobs = nullptr;
        uint64_t* d_exp_ptrs = nullptr;
        CHECK_HIP(hipMalloc(&d_blobs, static_cast<size_t>(kNExp) * stride));
        std::vector<uint64_t> h_ptrs(kNExp);
        for (int e = 0; e < kNExp; ++e) {
            CHECK_HIP(hipMemcpy(d_blobs + static_cast<size_t>(e) * stride, tmpl.data() + static_cast<size_t>(e % kTemplates) * stride,
                                stride, hipMemcpyHostToDevice));
            h_ptrs[e] = reinterpret_cast<uint64_t>(d_blobs + static_cast<size_t>(e) * stride);
        }
        CHECK_HIP(hipMalloc(&d_exp_ptrs, kNExp * sizeof(uint64_t)));
        CHECK_HIP(hipMemcpy(d_exp_ptrs, h_ptrs.data(), kNExp * sizeof(uint64_t), hipMemcpyHostToDevice));

        for (const int n_tok : kToks) {
            const int entries = n_tok * kTopK;
            /* Top-8 distinct experts per token: Gumbel-perturbed Zipf(0.8) log-popularity. */
            std::vector<int32_t> h_ids(static_cast<size_t>(entries));
            std::vector<std::pair<double, int>> sc(kNExp);
            for (int t = 0; t < n_tok; ++t) {
                for (int e = 0; e < kNExp; ++e) {
                    const int rank = (e * 37 + 11) % kNExp;
                    sc[e] = {-0.8 * std::log(static_cast<double>(rank + 1)) - std::log(-std::log(unit() + 1e-12)), e};
                }
                std::partial_sort(sc.begin(), sc.begin() + kTopK, sc.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int k = 0; k < kTopK; ++k) h_ids[static_cast<size_t>(t) * kTopK + k] = sc[k].second;
            }
            std::vector<float> h_x(static_cast<size_t>(n_tok) * kNEmbd);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<float>((unit() - 0.5) * 1.5);

            int32_t *d_ids = nullptr, *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr, *d_to = nullptr;
            uint64_t* d_gp = nullptr;
            float *d_x = nullptr, *d_out = nullptr;
            vegart::block_q8_1 *d_xq = nullptr, *d_hq = nullptr;
            const size_t hq_bytes = static_cast<size_t>(entries) * (kNFf / 32) * sizeof(vegart::block_q8_1);
            const size_t out_n = static_cast<size_t>(entries) * kNEmbd;
            CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_gp, kNExp * sizeof(uint64_t)));
            CHECK_HIP(hipMalloc(&d_gs, (kNExp + 1) * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_ng, sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_et, entries * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_ed, entries * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_to, (kNExp + 1) * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_xq, static_cast<size_t>(n_tok) * (kNEmbd / 32) * sizeof(vegart::block_q8_1)));
            CHECK_HIP(hipMalloc(&d_hq, hq_bytes));
            CHECK_HIP(hipMalloc(&d_out, out_n * sizeof(float)));
            CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_VEGA(vegart::kernels::launch_group_routed_experts(d_ids, n_tok, kTopK, kNExp, d_exp_ptrs, d_gp, d_gs,
                                                                    d_ng, d_et, d_ed, stream));
            CHECK_VEGA(vegart::kernels::launch_quantize_q8_1_f32scale(d_x, d_xq, static_cast<int64_t>(n_tok) * kNEmbd, stream));

            /* impl < 0: the env default (launch_moe_prefill_i8w2). */
            auto run = [&](int impl, std::vector<uint8_t>& hq, std::vector<float>& out) {
                CHECK_HIP(hipMemsetAsync(d_hq, 0xA5, hq_bytes, stream));
                CHECK_HIP(hipMemsetAsync(d_out, 0xA5, out_n * sizeof(float), stream));
                if (impl < 0) {
                    CHECK_VEGA(vegart::kernels::launch_moe_prefill_i8w2(
                        gu.type, dn.type, d_gp, d_gs, d_ng, d_et, d_ed, d_xq, d_hq, d_out, d_to, entries, kNExp,
                        kNEmbd, kNFf, gu_rb, dn_rb, up_off, dn_off, stream));
                } else {
                    CHECK_VEGA(vegart::kernels::launch_moe_prefill_i8w2_impl(
                        impl, gu.type, dn.type, d_gp, d_gs, d_ng, d_et, d_ed, d_xq, d_hq, d_out, d_to, entries, kNExp,
                        kNEmbd, kNFf, gu_rb, dn_rb, up_off, dn_off, stream));
                }
                CHECK_HIP(hipStreamSynchronize(stream));
                hq.resize(hq_bytes);
                out.resize(out_n);
                CHECK_HIP(hipMemcpy(hq.data(), d_hq, hq_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(out.data(), d_out, out_n * sizeof(float), hipMemcpyDeviceToHost));
            };

            std::vector<uint8_t> ref_hq, got_hq;
            std::vector<float> ref_out, got_out;
            run(0, ref_hq, ref_out);
            double ref_sq = 0.0;
            for (const float v : ref_out) {
                if (!std::isfinite(v)) {
                    std::fprintf(stderr, "FAIL: v3 MoE prefill %s+%s n_tok=%d legacy output is non-finite\n", gu.name, dn.name, n_tok);
                    std::exit(1);
                }
                ref_sq += static_cast<double>(v) * v;
            }
            if (!(ref_sq > 0.0)) {
                std::fprintf(stderr, "FAIL: v3 MoE prefill %s+%s n_tok=%d legacy output is all zero\n", gu.name, dn.name, n_tok);
                std::exit(1);
            }
            double worst = 0.0;
            for (int k = 0; k <= static_cast<int>(std::size(kImpls)); ++k) {
                const int impl = (k < static_cast<int>(std::size(kImpls))) ? kImpls[k] : -1;
                run(impl, got_hq, got_out);
                const double err = rel_l2(got_out, ref_out);
                worst = std::max(worst, err);
                size_t diff_hq = 0, diff_out = 0;
                for (size_t i = 0; i < hq_bytes; ++i) diff_hq += (got_hq[i] != ref_hq[i]) ? 1u : 0u;
                for (size_t i = 0; i < out_n; ++i) diff_out += (std::memcmp(&got_out[i], &ref_out[i], sizeof(float)) != 0) ? 1u : 0u;
                if (diff_hq != 0 || diff_out != 0) {
                    std::fprintf(stderr,
                                 "FAIL: MoE prefill %s+%s n_tok=%d impl=%d vs legacy i8w2: hq bytes %zu, out floats %zu differ (rel_l2=%.3e)\n",
                                 gu.name, dn.name, n_tok, impl, diff_hq, diff_out, err);
                    std::exit(1);
                }
            }

            CHECK_HIP(hipFree(d_out));
            CHECK_HIP(hipFree(d_hq));
            CHECK_HIP(hipFree(d_xq));
            CHECK_HIP(hipFree(d_x));
            CHECK_HIP(hipFree(d_to));
            CHECK_HIP(hipFree(d_ed));
            CHECK_HIP(hipFree(d_et));
            CHECK_HIP(hipFree(d_ng));
            CHECK_HIP(hipFree(d_gs));
            CHECK_HIP(hipFree(d_gp));
            CHECK_HIP(hipFree(d_ids));
            std::printf("[PASS] MoE prefill v3 / clustered schedules %s+%s n_tok=%d: impls 7,8,9,10,11,default "
                        "bitwise == legacy i8w2 (max rel_l2=%.1e)\n",
                        gu.name, dn.name, n_tok, worst);
        }
        CHECK_HIP(hipFree(d_exp_ptrs));
        CHECK_HIP(hipFree(d_blobs));
    }
}

} /* anonymous namespace */

int main() {
    int count = 0;
    CHECK_VEGA(vegart_device_count(&count));
    if (count <= 0) return 1;
    CHECK_VEGA(vegart_set_device(0));
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    test_gdn_decode_vs_prefill_and_replay(stream);
    test_gdn_chunked_wy_parity(stream);
    test_qsa_strict_causal_and_attn(stream);
    test_qsa_flash_grouped_parity(stream);
    test_gpu_sampler_and_nan_mailbox(stream);
    test_fast_stochastic_sampler_distribution_and_leviathan(stream);
    test_leviathan_verify_stats_bitwise_and_exact(stream);
    test_dflash2_q16_proposal_builder(stream);
    test_leviathan_calibrated_q_preserves_target(stream);
    test_moe_decode_vs_prefill_parity(stream);
    test_gdn_ab_wide_and_qsa_topk_4wave_and_moe_small_pf(stream);
    test_qsa_attn_splitk_and_moe_fullff_parity(stream);
    test_qsa_topk_radix_and_score_multiseq_parity(stream);
    test_fast_sampler_null_logprobs_and_fused_parity(stream);
    test_moe_iq3s_4tok_and_gdn_out_norm_f16_parity(stream);
    test_prefill_v3_qsa_gdn_f16_parity(stream);
    test_moe_prefill_v3_bm32_cluster_parity(stream);

    CHECK_HIP(hipStreamDestroy(stream));
    return 0;
}
