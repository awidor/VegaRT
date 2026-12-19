#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include "nemo_dsa.cuh"

namespace {
using namespace nemo;
void check(hipError_t code) {
    if (code != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(code));
        std::exit(1);
    }
}
void require(bool ok, const char *label) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", label);
        std::exit(1);
    }
}
template <class T> struct Array {
    std::vector<T> host;
    T *gpu = nullptr;
    explicit Array(size_t n) : host(n) { check(hipMalloc(&gpu, n * sizeof(T))); }
    ~Array() { (void)hipFree(gpu); }
    void push() { check(hipMemcpy(gpu, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice)); }
    void pull() { check(hipMemcpy(host.data(), gpu, host.size() * sizeof(T), hipMemcpyDeviceToHost)); }
};
void labels() {
    Array<float> row(262144);
    Array<unsigned> ids(128), out(129);
    for (unsigned i = 0; i < row.host.size(); ++i) row.host[i] = float(i) - 1024.f;
    for (unsigned i = 0; i < 128; ++i) ids.host[i] = 262143 - i * 1987;
    ids.host[1] = 0;
    auto run = [&](unsigned count) {
        out.host[0] = 0;
        row.push();
        ids.push();
        out.push();
        require(vegart_nemo_labels(row.gpu, ids.gpu, count, out.gpu, nullptr) == 0, "labels");
        out.pull();
        return out.host[0];
    };
    for (unsigned n : {1, 2, 9, 104, 128}) {
        require(run(n) == 0, "finite labels");
        for (unsigned i = 0; i < n; ++i)
            require(!std::memcmp(&row.host[ids.host[i]], &out.host[1 + i], 4), "label bits");
    }
    for (float x : {NAN, INFINITY, -INFINITY}) {
        row.host[222222] = x;
        require(run(2) != 0, "masked invalid logit");
    }
    row.host[222222] = 0;
    ids.host[1] = 262144;
    require(run(2) != 0, "invalid label");
    std::puts("PASS Nano label bits and finite guard");
}
void selection() {
    Array<Row> rows(1);
    Array<unsigned> ids(TOP);
    Array<float> scores(WINDOW), scratch(2 + WINDOW / RADIX_CHUNK * 256);
    for (int i = 0; i < WINDOW; ++i)
        scores.host[i] = float((i * 37) % 509 - 200);
    scores.host.back() = 1000.f;
    scores.push();
    for (int n : {2049, 2050, 16391, 32768, 32769, WINDOW}) {
        rows.host[0].pos = n - 1;
        rows.push();
        for (int layer : {0, 4}) {
            int begin = layer == 4;
            if (n - begin <= TOP)
                continue;
            select_keys(nullptr, rows.gpu, 1, begin, scores.gpu, n, ids.gpu, scratch.gpu);
            ids.pull();
            std::vector<unsigned> ref(n - begin);
            std::iota(ref.begin(), ref.end(), begin);
            std::partial_sort(ref.begin(), ref.begin() + TOP, ref.end(), [&](unsigned a, unsigned b) {
                float x = scores.host[a], y = scores.host[b];
                return x == y ? a < b : x > y;
            });
            ref.resize(TOP);
            std::sort(ref.begin(), ref.end());
            require(ref == ids.host, "causal stable sparse top-2048");
        }
    }
}
// Compare the native sparse indexer and both selectors at the true pitch
// against graph replay at the padded pitch. A small repeated physical page
// set keeps this test independent of model weights and KV pool size.
void sparse_graphs() {
    constexpr int width = 4, physical = 68;
    Array<Row> rows(width);
    Array<unsigned> pages(WINDOW / 4), ids(width * TOP);
    Array<uint8_t> cache(physical * KV_BYTES);
    Array<float> q(width * 512), weights(width * 4), scores(width * WINDOW),
        scratch(width * (2 + WINDOW / RADIX_CHUNK * 256));
    for (int i = 0; i < WINDOW / 4; ++i)
        pages.host[i] = (i * 13 + 7) % (physical / 4);
    for (int i = 0; i < physical; ++i) {
        auto *key = cache.host.data() + i * KV_BYTES + 528;
        for (int j = 0; j < 128; ++j)
            key[j] = (i * 19 + 7 * j) % 80;
        float scale = 0.125f;
        std::memcpy(key + 128, &scale, sizeof(scale));
    }
    for (int i = 0; i < width * 512; ++i)
        q.host[i] = float((i * 17) % 71 - 23) / 128.f;
    std::fill(weights.host.begin(), weights.host.end(), 0.25f);
    pages.push();
    cache.push();
    q.push();
    weights.push();
    Step p{};
    p.meta = rows.gpu;
    p.pages = pages.gpu;
    p.kv = cache.gpu;
    p.stride = KV_BYTES;
    p.sequences = 1;
    hipStream_t stream{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (int n : {1, width}) {
        p.rows = n;
        auto launch = [&](int pitch) {
            if (n == 1)
                index_scores<1><<<pitch / 4, 128, 0, stream>>>(p, 0, q.gpu, weights.gpu, 0, n, scores.gpu, pitch);
            else
                index_scores<4><<<pitch / 4, 128, 0, stream>>>(p, 0, q.gpu, weights.gpu, 0, n, scores.gpu, pitch);
            select_keys(stream, rows.gpu, n, 0, scores.gpu, pitch, ids.gpu, scratch.gpu);
        };
        for (int limit : {4096, 32768, 65536, WINDOW}) {
            VegaGraphExecHandle graph = nullptr;
            require(vegart_graph_begin_capture(stream) == VEGA_OK, "begin sparse graph");
            launch(limit);
            require(vegart_graph_end_capture(stream, &graph) == VEGA_OK, "end sparse graph");
            for (int end : {limit, limit / 2 + 1, limit - 3}) {
                for (int i = 0; i < n; ++i) {
                    rows.host[i].pos = end - n + i;
                    rows.host[i].count = n;
                }
                rows.push();
                auto reset = [&](int value) {
                    check(hipMemsetAsync(ids.gpu, 0xff, n * TOP * sizeof(unsigned), stream));
                    check(hipMemsetAsync(scores.gpu, value, n * limit * sizeof(float), stream));
                };
                reset(0);
                launch((end + 63) & ~63);
                check(hipStreamSynchronize(stream));
                ids.pull();
                std::vector<unsigned> ref(ids.host.begin(), ids.host.begin() + n * TOP);
                reset(0x7f); // Large positive padding must never win the selection.
                require(vegart_graph_launch(graph, stream) == VEGA_OK, "launch sparse graph");
                check(hipStreamSynchronize(stream));
                ids.pull();
                require(std::equal(ref.begin(), ref.end(), ids.host.begin()), "padded graph changed sparse IDs");
                for (int i = 0; i < n; ++i) {
                    unsigned last = ids.host[(i + 1) * TOP - 1];
                    require(rows.host[i].pos < TOP ? last == UINT32_MAX : last <= rows.host[i].pos,
                            "sparse graph crossed causal boundary");
                }
            }
            require(vegart_graph_destroy(graph) == VEGA_OK, "destroy sparse graph");
        }
    }
    check(hipStreamDestroy(stream));
    std::puts("PASS sparse index graph replay through 1048576 positions");
}
void routing() {
    Array<float> scores(512), bias(512), weights(10);
    Array<int> ids(10);
    for (int i = 0; i < 512; ++i) {
        scores.host[i] = float(i % 7) - 3;
        bias.host[i] = (i == 0 ? 2 : 0);
    }
    scores.push();
    bias.push();
    route<<<1, 64>>>(ids.gpu, weights.gpu, scores.gpu, bias.gpu);
    ids.pull();
    weights.pull();
    for (int i = 0; i < 10; ++i) {
        require(ids.host[i] == (i == 0 ? 0 : 6 + (i - 1) * 7), "router tie/bias order");
        double lo = 1. / (1. + std::exp(3.)), hi = 1. - lo;
        require(std::abs(weights.host[i] - 3.16 * (i ? hi : lo) / (lo + 9 * hi)) < 1e-6,
                "unbiased route weights");
    }
}
void expert() {
    constexpr int n = 768, m = 32;
    Array<uint8_t> w(512 * m * n / 2 + 512 * m * n / 32);
    Array<int> ids(1);
    Array<float> x(n), out(m), temp(n);
    ids.host[0] = 511;
    ids.push();
    std::fill(w.host.begin() + 512 * m * n / 2, w.host.end(), 127);
    for (int i = 0; i < n; ++i)
        x.host[i] = i % 32 == 0 ? 127.f : float(i % 37 - 18);
    for (int j = 0; j < m * n / 2; ++j)
        w.host[511 * m * n / 2 + j] = uint8_t(13 * j + 7);
    w.push();
    x.push();
    Act a = pack(nullptr, temp.gpu, x.gpu, n, true);
    expert_tile<true, false, 128>
        <<<1, 128>>>(out.gpu, Matrix{w.gpu, m, n, Mx}, a, ids.gpu, nullptr, nullptr, false);
    out.pull();
    constexpr int lut[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int j = 0; j < m; ++j) {
        float dot = 0;
        for (int i = 0; i < n; ++i) {
            int q = w.host[(511 * m + j) * n / 2 + i / 2];
            dot += x.host[i] * .5f * lut[(q >> (4 * (i & 1))) & 15];
        }
        require(out.host[j] == dot, "MXFP4 nibble ordering, scale and dot4");
    }
}
// A single ulp in the RMS scale can cross the next activation quantizer's
// midpoint. Compare to the original, serial 64-strided FMA chain, in place.
__global__ void reference_rms(float *x, int width) {
    x += blockIdx.x * width;
    int l = threadIdx.x;
    float ss = 0;
    for (int j = l; j < width; j += 64)
        ss = fmaf(x[j], x[j], ss);
    float scale = rsqrtf(wave64_sum(ss) / width + 1e-5f);
    for (int j = l; j < width; j += 64)
        x[j] *= scale;
}
void rms_rounding() {
    constexpr int width = 768;
    Array<float> x(BATCH * width), ref(BATCH * width), gain(width);
    for (unsigned i = 0; i < x.host.size(); ++i) {
        unsigned u = i * 37;
        u = (u ^ (u >> 16)) * 0x85ebca6bu;
        u = (u ^ (u >> 13)) * 0xc2b2ae35u;
        x.host[i] = float(int(u ^ (u >> 16))) * 0x1p-31f;
    }
    ref.host = x.host;
    std::fill(gain.host.begin(), gain.host.end(), 1.f);
    x.push();
    ref.push();
    gain.push();
    reference_rms<<<BATCH, 64>>>(ref.gpu, width);
    norm(nullptr, BATCH, x.gpu, x.gpu, {reinterpret_cast<const uint8_t *>(gain.gpu), 1, width, Float});
    ref.pull();
    x.pull();
    require(x.host == ref.host, "RMS scale changed before activation quantization");
}
// Compare the register-folded reductions to the full-wave tree, including
// the last partial tile and the transition between matvec and verification.
void projection_tiles() {
    constexpr int n = 129, rows = 32;
    for (int cols : {768, 1536, H, 4096, 6144, 12288}) {
        Array<uint8_t> weights(rows * cols * 17 / 16);
        Array<float> x(n * cols), ref(n * rows), tiled(n * rows), temp(n * cols);
        for (int i = 0; i < rows * cols; ++i)
            weights.host[i] = uint8_t(i * 71 + i / 217);
        for (int i = 0; i < rows * cols / 32; ++i) {
            uint16_t scale = 0x1600 + (i % 1024);
            std::memcpy(weights.host.data() + rows * cols + i * 2, &scale, sizeof(scale));
        }
        for (int i = 0; i < n * cols; ++i)
            x.host[i] = float((i * 43) % 521 - 260) / 179.f;
        weights.push();
        x.push();
        Matrix w{weights.gpu, rows, cols, Q8};
        for (bool exact : {false, true}) {
            if (exact && cols != H)
                continue;
            auto run = [&](float *out, int start, int count) {
                if (exact)
                    precise(nullptr, count, out + start * rows, w, x.gpu + start * cols);
                else
                    linear(nullptr, count, out + start * rows, w, x.gpu + start * cols, temp.gpu);
            };
            for (int t = 0; t < n; ++t)
                run(ref.gpu, t, 1);
            ref.pull();
            for (int chunk : {2, 3, 4, 7, 17, 48, 128}) {
                check(hipMemset(tiled.gpu, 0xff, n * rows * sizeof(float)));
                for (int t = 0; t < n; t += chunk)
                    run(tiled.gpu, t, std::min(n - t, chunk));
                tiled.pull();
                require(!std::memcmp(tiled.host.data(), ref.host.data(), n * rows * sizeof(float)),
                        "ragged projection changed reduction order");
            }
        }
    }
    for (int width : {24, 72, 512}) {
        Array<uint16_t> weights(width * H);
        Array<float> x(4 * H), ref(4 * width), result(4 * width);
        for (int i = 0; i < width * H; ++i)
            weights.host[i] = (i % 2 << 15) | (0x3800 + (i * 71 + i / 217) % 2048);
        for (int i = 0; i < 4 * H; ++i)
            x.host[i] = float((i * 11) % 309 - 154) / 131.f;
        x.push();
        weights.push();
        Matrix w{reinterpret_cast<uint8_t *>(weights.gpu), width, H, Bf16};
        precise(nullptr, 4, ref.gpu, w, x.gpu);
        ref.pull();
        for (int count : {1, 2, 3}) {
            check(hipMemset(result.gpu, 0xff, count * width * sizeof(float)));
            precise(nullptr, count, result.gpu, w, x.gpu);
            result.pull();
            require(!std::memcmp(result.host.data(), ref.host.data(), count * width * sizeof(float)),
                    "short BF16 verification changed gate or router values");
        }
    }
}
// Cross both the sparse threshold and a sequence boundary inside the
// eight-query tile. Disjoint page tables make stale key reuse observable.
void sparse_subwaves() {
    constexpr int n = 11, pitch = TOP + 64, stride = 4 * KV_BYTES + DRAFT_BYTES;
    Array<Row> rows(n);
    Array<unsigned> pages(2 * pitch / 4), ids(n * TOP);
    Array<uint8_t> kv(2 * pitch * stride);
    Array<float> q(n * 4096), weights(n * 4), index(n * pitch);
    for (int t = 0; t < n; ++t) {
        Row &r = rows.host[t];
        r.first = t < 5 ? 0 : 5;
        r.count = t < 5 ? 5 : n - 5;
        r.pages = t < 5 ? 0 : pitch / 4;
        r.pos = t < 5 ? TOP - 3 + t : TOP + 15 + t;
        for (int i = 0; i < TOP; ++i)
            ids.host[t * TOP + i] = unsigned(i * (r.pos + 1) / TOP);
    }
    std::iota(pages.host.rbegin(), pages.host.rend(), 0);
    for (int i = 0; i < 2 * pitch; ++i) {
        auto *ptr = kv.host.data() + i * stride;
        for (int j = 0; j < stride; ++j)
            ptr[j] = ((j * 17 + i * 31 + i / 17) % 113) | (((i + j) & 1) << 7);
        for (int off : {512, 516, 520, 524, 656, stride - 4}) {
            float scale = std::ldexp(1.f, (i + off) % 8 - 7);
            std::memcpy(ptr + off, &scale, sizeof(scale));
        }
    }
    for (int i = 0; i < n * 4096; ++i)
        q.host[i] = float((i * 53) % 1709 - 854) / 277.f;
    for (int i = 0; i < n * 4; ++i)
        weights.host[i] = float(i % 11 - 5) / 7.f;
    rows.push();
    pages.push();
    ids.push();
    kv.push();
    q.push();
    weights.push();
    Step p{};
    p.meta = rows.gpu;
    p.pages = pages.gpu;
    p.kv = kv.gpu;
    p.stride = stride;
    p.max_end = pitch;
    p.rows = n;
    p.sequences = 2;
    for (int layer : {0, 4}) {
        auto run = [&]<int queries, int lanes>() {
            check(hipMemset(index.gpu, 0xff, n * pitch * sizeof(float)));
            dim3 grid(pitch / (128 / lanes), (n + queries - 1) / queries);
            index_scores<queries, lanes><<<grid, 128>>>(p, layer, q.gpu, weights.gpu, 0, n, index.gpu, pitch);
            index.pull();
        };
        run.template operator()<1, 64>();
        auto ref = index.host;
        for (int t = 0; t < n; ++t) {
            int last = rows.host[t].pos, begin = layer == 4;
            for (int pos = 0; pos < pitch; ++pos) {
                bool live = last + 1 - begin > TOP && pos >= begin && pos <= last;
                require(std::isfinite(ref[t * pitch + pos]) == live, "sparse causal range");
            }
        }
        auto check_index = [&] {
            require(!std::memcmp(index.host.data(), ref.data(), ref.size() * sizeof(float)),
                    "sparse index crossed a causal or slot boundary");
        };
        run.template operator()<1, 32>();
        check_index();
        run.template operator()<4, 32>();
        check_index();
        run.template operator()<8, 16>();
        check_index();
    }
    Array<float> scores(n * 16 * TOP), values(n * TOP * 256);
    auto run = [&]<int heads, int lanes, int threads>() {
        check(hipMemset(scores.gpu, 0xff, scores.host.size() * sizeof(float)));
        check(hipMemset(values.gpu, 0xff, values.host.size() * sizeof(float)));
        dim3 grid(TOP / (threads / lanes), 16 / heads, n);
        attention_logits<false, heads, lanes, threads>
            <<<grid, threads>>>(p, 0, ids.gpu, q.gpu, scores.gpu, values.gpu);
        scores.pull();
        values.pull();
    };
    run.template operator()<16, 64, 64>();
    auto reference = scores.host, gathered = values.host;
    auto compare = [&] {
        require(!std::memcmp(reference.data(), scores.host.data(), reference.size() * sizeof(float)),
                "FP8 attention logit bits");
        require(!std::memcmp(gathered.data(), values.host.data(), gathered.size() * sizeof(float)),
                "FP8 attention value gather");
    };
    run.template operator()<8, 32, 128>();
    compare();
    run.template operator()<16, 32, 128>();
    compare();
}
template<bool up> void paired_experts() {
    constexpr int n = 17, count = n * 10, rows = 32, cols = up ? 768 : 4096;
    constexpr int elements = (up ? n : count) * cols;
    Array<uint8_t> w(512 * rows * cols / 32 * 17);
    Array<float> x(elements), ref(count * rows), out(count * rows), temp(elements);
    Array<int> ids(count), size(1);
    Array<Pair> pairs(count);
    for (int i = 0; i < elements; ++i)
        x.host[i] = float((i * 23) % 997 - 498) * .001f;
    for (int i = 0; i < count; ++i)
        ids.host[i] = 511 - (i * 7) % 31;
    int plane = 512 * rows * cols / 2;
    for (int i = 0; i < plane; ++i)
        w.host[i] = uint8_t(i * 17 + i / 23);
    std::fill(w.host.begin() + plane, w.host.end(), 121);
    w.push();
    x.push();
    ids.push();
    Matrix weights{w.gpu, rows, cols, Mx};
    experts(nullptr, count, ref.gpu, weights, x.gpu, temp.gpu, ids.gpu, nullptr, nullptr, up);
    group_routes<2><<<1, 256>>>(pairs.gpu, size.gpu, ids.gpu, count);
    experts(nullptr, count, out.gpu, weights, x.gpu, temp.gpu, ids.gpu, pairs.gpu, size.gpu, up);
    ref.pull();
    out.pull();
    require(out.host == ref.host, "odd expert groups or rank scatter changed activations");
    group_routes<4><<<1, 256>>>(pairs.gpu, size.gpu, ids.gpu, count);
    check(hipMemset(out.gpu, 0xff, count * rows * sizeof(float)));
    experts(nullptr, count, out.gpu, weights, x.gpu, temp.gpu, ids.gpu, pairs.gpu, size.gpu, up, true);
    out.pull();
    require(out.host == ref.host, "quad rank scatter changed activations");
}
void nano_draws() {
    constexpr unsigned n = 6;
    Array<float> logits(n * VOCAB), temps(n), tops(n);
    Array<unsigned> ks(n), params(n * 4), ids(n), mailbox(1);
    Array<uint8_t> scratch(n * (64 * 32 + 64 * 128 * 8));
    std::fill(logits.host.begin(), logits.host.end(), -30.f);
    for (unsigned r = 0; r < n; ++r) {
        auto *v = logits.host.data() + r * VOCAB;
        v[7] = 0.f;
        v[200000] = (r == 1 || r == 2) ? 1.f : 0.f;
        double u = r == 3 ? .5 : .15;
        uint64_t bits;
        std::memcpy(&bits, &u, sizeof(bits));
        params.host[2 * n + r] = unsigned(bits);
        params.host[3 * n + r] = unsigned(bits >> 32);
        temps.host[r] = r == 5 ? 0.f : 1.f;
        tops.host[r] = r == 2 ? .6f : 1.f;
        ks.host[r] = r == 4 ? 64 : 2;
    }
    // A broad unbounded distribution must never be silently truncated.
    std::fill_n(logits.host.data() + 4 * VOCAB, 100, 0.f);
    params.host[n + 4] = 1;
    float min_p = .005f;
    std::memcpy(&params.host[4], &min_p, sizeof(float));
    logits.push(); temps.push(); tops.push(); ks.push(); params.push(); mailbox.push();
    VegaSampleDesc desc{};
    desc.abi_version = VEGART_FFI_ABI_VERSION;
    desc.struct_size = sizeof(desc);
    desc.num_rows = n;
    desc.vocab_size = desc.logits_stride = VOCAB;
    desc.logits = logits.gpu;
    desc.temperatures = temps.gpu;
    desc.top_ps = tops.gpu;
    desc.top_ks = ks.gpu;
    desc.out_tokens = ids.gpu;
    desc.device_error_mailbox = mailbox.gpu;
    auto sample = [&]() {
        require(vegart_nemo_sample(&desc, params.gpu, scratch.gpu, scratch.host.size(), nullptr) == VEGA_OK,
                "Nano draw launch");
        ids.pull(); mailbox.pull();
    };
    sample();
    require(mailbox.host[0] == 0 &&
            ids.host == std::vector<unsigned>{7, 7, 200000, UINT32_MAX, UINT32_MAX, 7},
            "Nano CDF order, top-p, ties, boundary fallback or greedy neighbour");
    logits.host.back() = NAN;
    logits.push();
    sample();
    require(mailbox.host[0] != 0, "Nano stochastic sampler missed invalid losing logit");
}
void draft_reduction() {
    constexpr unsigned n = 5;
    Array<Row> rows(n);
    Array<float> logits(n * VOCAB), work(2 * n * PROPOSAL_GROUPS);
    Array<unsigned> tokens(n);
    std::fill(logits.host.begin(), logits.host.end(), -1.f);
    logits.host[1025] = logits.host[7] = 2.f;
    logits.host[2 * VOCAB - 1] = 3.f;
    logits.host[2 * VOCAB + 63] = -0.f;
    logits.host[2 * VOCAB + 64] = 0.f;
    logits.host[3 * VOCAB + 127] = -INFINITY;
    logits.host[4 * VOCAB + 255] = NAN;
    for (unsigned i = 0; i < n; ++i)
        rows.host[i].pos = i * 4 + 3;
    logits.push();
    rows.push();
    Step p{};
    p.rows = n;
    p.meta = rows.gpu;
    p.logits = logits.gpu;
    p.work = work.gpu;
    p.draft_tokens = tokens.gpu;
    propose(nullptr, p);
    tokens.pull();
    rows.pull();
    require(tokens.host == std::vector<unsigned>{7, VOCAB - 1, 63, UINT32_MAX, UINT32_MAX},
            "MTP tie order or non-finite audit");
    for (unsigned i = 0; i < 3; ++i)
        require(rows.host[i].token == tokens.host[i] && rows.host[i].pos == i * 4 + 4,
                "MTP next seed across page boundary");
}
void recurrence_and_rollback() {
    Array<Row> rows(3);
    Array<float> state(2 * 17 * GDP_STATE), q(3 * H), k(3 * 9216), v(3 * 4608), beta(3 * 72), decay(3 * 24),
        gate(3 * 1536), params(24), out(3 * 1536);
    for (int i = 0; i < 3; ++i) {
        rows.host[i].count = 3;
        rows.host[i].save = (i == 0);
    }
    for (size_t i = 0; i < q.host.size(); ++i)
        q.host[i] = float(int(i % 17) - 8) * .015f;
    for (size_t i = 0; i < k.host.size(); ++i)
        k.host[i] = float(int(i % 13) - 6) * .02f;
    for (size_t i = 0; i < v.host.size(); ++i)
        v.host[i] = float(int(i % 23) - 11) * .1f;
    std::fill(gate.host.begin(), gate.host.end(), 1.f);
    rows.push();
    state.push();
    q.push();
    k.push();
    v.push();
    beta.push();
    decay.push();
    gate.push();
    params.push();
    Step p{};
    p.state = state.gpu;
    p.meta = rows.gpu;
    p.rows = 3;
    p.sequences = 1;
    prepare_recurrence<<<3, 64>>>(nullptr, 0, beta.gpu, decay.gpu, params.gpu, params.gpu);
    recurrence<32><<<768, 64>>>(p, 0, out.gpu, q.gpu, k.gpu, v.gpu, beta.gpu, decay.gpu, gate.gpu);
    out.pull();
    state.pull();
    auto expected = out.host;
    auto banks = state.host;
    std::fill(state.host.begin(), state.host.end(), 0.f);
    state.push();
    check(hipMemset(out.gpu, 0xff, out.host.size() * sizeof(float)));
    recurrence<16><<<384, 64>>>(p, 0, out.gpu, q.gpu, k.gpu, v.gpu, beta.gpu, decay.gpu, gate.gpu);
    out.pull();
    state.pull();
    require(!std::memcmp(expected.data(), out.host.data(), expected.size() * sizeof(float)),
            "GDP output bits across lane counts");
    require(!std::memcmp(banks.data(), state.host.data(), banks.size() * sizeof(float)),
            "GDP live and rollback state bits across lane counts");
    double diff = 0, norm2 = 0;
    for (int j = 0; j < 1536; ++j) {
        double z[128] = {};
        for (int t = 0; t < 3; ++t) {
            int h = t * 24 + j / 64;
            for (double &x : z)
                x *= .5;
            for (int r = 0; r < 3; ++r) {
                int u = h * 3 + r;
                double d = v.host[u * 64 + j % 64];
                for (int i = 0; i < 128; ++i)
                    d -= k.host[u * 128 + i] * z[i];
                for (int i = 0; i < 128; ++i)
                    z[i] += .5 * d * k.host[u * 128 + i];
            }
            double dot = 0;
            for (int i = 0; i < 128; ++i) {
                dot += q.host[h * 128 + i] * z[i];
                if (t == 0)
                    require(std::abs(z[i] - state.host[17 * GDP_STATE + j * 128 + i]) < 1e-5,
                            "GDP rollback bank");
            }
            double ref = dot / std::sqrt(128.) / (1. + std::exp(-1.));
            double e = out.host[t * 1536 + j] - ref;
            diff += e * e;
            norm2 += ref * ref;
        }
    }
    std::printf("GDP rel_l2=%.9g\n", std::sqrt(diff / norm2));
    require(std::sqrt(diff / norm2) < 1e-3, "GDP triple update");
}
} // namespace
int main() {
    check(hipSetDevice(0));
    labels();
    selection();
    sparse_graphs();
    routing();
    expert();
    rms_rounding();
    projection_tiles();
    sparse_subwaves();
    paired_experts<true>();
    paired_experts<false>();
    nano_draws();
    draft_reduction();
    recurrence_and_rollback();
    std::puts("PASS Nano selection (through 1048576), routing, RMS, tiled projections, MXFP4, MTP and GDP");
}
