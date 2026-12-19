// Shape-matched, synthetic Nano microbenchmarks. No model or cache files.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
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

template<class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(&p, n * sizeof(T))); }
    Buffer(const Buffer &) = delete;
    ~Buffer() { (void)hipFree(p); }
    void put(const std::vector<T> &src) {
        check(hipMemcpy(p, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    }
};

std::vector<float> signal(int n) {
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i)
        x[i] = (int((unsigned(i) * 235137u + 193u) % 4093) - 2046) / 8192.f;
    return x;
}

// Every variant writes the entire live output, checked before timing.
// Counterbalance the order and exclude the two warm-ups per arm.
template<class F> void compare(const char *op, int rows, int end, int arms, float *out, int count, F launch) {
    hipEvent_t first, last;
    check(hipEventCreate(&first));
    check(hipEventCreate(&last));
    std::vector<float> ref(count), actual(count);
    for (int i = 0; i < arms; ++i) {
        check(hipMemset(out, 0xff, count * sizeof(float)));
        launch(i);
        check(hipGetLastError());
        check(hipMemcpy(actual.data(), out, count * sizeof(float), hipMemcpyDeviceToHost));
        if (!i) ref = actual;
        for (int j = 0; j < count; ++j) {
            if (!std::isfinite(actual[j]) || std::memcmp(&actual[j], &ref[j], sizeof(float))) {
                std::fprintf(stderr, "FAIL %s arm=%d index=%d ref=%g got=%g\n", op, i, j, ref[j], actual[j]);
                std::exit(1);
            }
        }
        launch(i);
    }
    constexpr int repetitions = 10;
    for (int round = 0; round < 4; ++round) {
        for (int j = 0; j < arms; ++j) {
            int arm = round % 2 ? arms - 1 - j : j;
            check(hipEventRecord(first));
            for (int i = 0; i < repetitions; ++i)
                launch(arm);
            check(hipEventRecord(last));
            check(hipEventSynchronize(last));
            check(hipGetLastError());
            float ms = 0;
            check(hipEventElapsedTime(&ms, first, last));
            std::printf("PREFILL %s %d %d %d %d %.3f\n", op, rows, end, arm, round, ms * 1000 / repetitions);
        }
    }
    check(hipEventDestroy(last));
    check(hipEventDestroy(first));
}

void matrix(int n) {
    constexpr int rows = 9216, cols = H;
    Buffer<uint8_t> weights(rows * cols * 17 / 16);
    std::vector<uint8_t> bytes(rows * cols * 17 / 16);
    for (int i = 0; i < rows * cols; ++i)
        bytes[i] = (i * 43u + i / 13) & 255;
    for (size_t i = rows * cols; i < bytes.size(); i += 2)
        bytes[i + 1] = 0x20;
    weights.put(bytes);
    Buffer<float> x(n * cols), work(n * cols), out(n * rows);
    x.put(signal(n * cols));
    auto a = pack(nullptr, work.p, x.p, n * cols, false);
    Bundle<1> b{{{out.p, {weights.p, rows, cols, Q8}}}};
    compare("Q8", n, 0, 3, out.p, n * rows, [&](int arm) {
        auto run = [&]<int tokens>() {
            dense_tile<tokens, 64><<<dim3(rows / 8, (n + tokens - 1) / tokens), 256>>>(b, a, n, false);
        };
        if (arm == 0) run.template operator()<8>();
        if (arm == 1) run.template operator()<4>();
        if (arm == 2) run.template operator()<12>();
    });
}

template<bool up> void expert(int n, int active) {
    constexpr int cols = up ? 768 : 4096, rows = up ? 4096 : 768;
    constexpr size_t plane = size_t(512) * cols * rows / 2;
    Buffer<uint8_t> w(plane + plane / 16);
    // Populate active experts, varying both nibbles and keeping E8M0 scales finite.
    std::vector<uint8_t> one(cols * rows / 2);
    for (size_t j = 0; j < one.size(); ++j) one[j] = (j * 73 + j / 17) & 255;
    for (int i = 0; i < active; ++i) {
        one[0] = uint8_t(i);
        check(hipMemcpy(w.p + i * one.size(), one.data(), one.size(), hipMemcpyHostToDevice));
    }
    check(hipMemset(w.p + plane, 122, plane / 16));
    int count = n * 10, elements = (up ? n : count) * cols;
    Buffer<int> ids(count), size(1);
    Buffer<Pair> groups(count);
    std::vector<int> route(count);
    for (int i = 0; i < count; ++i) route[i] = (i * 73 + i / 10 * 6) % active;
    ids.put(route);
    group_routes<4><<<1, 256>>>(groups.p, size.p, ids.p, count);
    Buffer<float> x(elements), work(elements), out(count * rows);
    x.put(signal(elements));
    auto a = pack(nullptr, work.p, x.p, elements, true);
    Matrix m{w.p, rows, cols, Mx};
    compare(up ? "MX-up" : "MX-down", n, active, up ? 3 : 5, out.p, count * rows, [&](int arm) {
        auto run = [&]<int threads>() {
            constexpr int per = up ? threads / 4 : threads / 64;
            int jobs = std::min(count, (count + 3 * 512) / 4);
            expert_tile<up, true, threads, 4><<<dim3(rows / per, jobs), threads>>>(
                out.p, m, a, ids.p, groups.p, size.p, up);
        };
        if (arm == 0) run.template operator()<up ? 128 : 256>();
        if (arm == 1) run.template operator()<64>();
        if (arm == 2) run.template operator()<up ? 256 : 128>();
        if constexpr (!up) {
            if (arm == 3) run.template operator()<512>();
            if (arm == 4) run.template operator()<1024>();
        }
    });
}

// Fuse one softmax and its value reduction. Wave 0 follows the reference
// max/sum order, all four waves read the same normalized weights from LDS.
__global__ void fused(Step p, const float *values, const float *scores, float *y) {
    __shared__ float probabilities[TOP];
    int h = blockIdx.x, t = h / 16, l = threadIdx.x, n = valid(p.meta[t], 0);
    if (l < 64) {
        float v[TOP / 64], hi = -INFINITY, sum = 0;
#pragma unroll
        for (int j = 0; j < TOP / 64; ++j) {
            int i = j * 64 + l;
            v[j] = i < n ? scores[h * TOP + i] : -INFINITY;
            hi = fmaxf(hi, v[j]);
        }
        hi = wave64_max(hi);
#pragma unroll
        for (int j = 0; j < TOP / 64; ++j) {
            v[j] = expf(v[j] - hi);
            sum += v[j];
        }
        sum = wave64_sum(sum);
#pragma unroll
        for (int j = 0; j < TOP / 64; ++j)
            probabilities[j * 64 + l] = v[j] / sum;
    }
    __syncthreads();
    float acc = 0;
#pragma unroll 16
    for (int j = 0; j < n; ++j)
        acc = fmaf(probabilities[j], values[(t * TOP + j) * 256 + l], acc);
    y[h * 256 + l] = acc;
}

// Four waves share a query via 16 KiB LDS. Keep one wave per key and the
// same four FMAs and wave reduction. No lane exits before the barrier.
__global__ void shared_logits(Step p, const unsigned *ids, const float *q, float *scores, float *values) {
    __shared__ float query[4096];
    int t = blockIdx.y, i = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64;
    Row r = p.meta[t];
    if (int(blockIdx.x * 4) >= valid(r, 0)) return;
    for (int j = threadIdx.x; j < 4096; j += 256) query[j] = q[t * 4096 + j];
    __syncthreads();
    if (i >= valid(r, 0)) return;
    auto *src = selected(p, r, 0, t, i, ids);
    float key[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int b = l + 64 * j;
        key[j] = kv(src, b, false);
        values[(t * TOP + i) * 256 + b] = kv(src, 256 + b, false);
    }
#pragma unroll
    for (int h = 0; h < 16; ++h) {
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            dot = fmaf(query[h * 256 + l + 64 * j], key[j], dot);
        dot = wave64_sum(dot);
        if (!l) scores[(t * 16 + h) * TOP + i] = dot * (1.f / 16.f);
    }
}

void attention(int end) {
    constexpr int n = 32; // One complete production tile of gathered values.
    Buffer<float> q(n * 4096), scores(n * 16 * TOP), values(n * TOP * 256), y(n * 4096);
    Buffer<uint8_t> cache(end * KV_BYTES);
    Buffer<Row> rows(n);
    Buffer<unsigned> pages(end / 4), ids(n * TOP);
    std::vector<uint8_t> bytes(end * KV_BYTES);
    std::vector<Row> meta(n);
    std::vector<unsigned> selected_ids(n * TOP), page(end / 4);
    std::iota(page.begin(), page.end(), 0);
    for (int i = 0; i < end; ++i) {
        auto dst = bytes.data() + i * KV_BYTES;
        for (int j = 0; j < KV_BYTES; ++j) dst[j] = ((j * 17 + i * 7) % 83) | ((i + j) % 2 << 7);
        float scale = 0.125f;
        for (int j : {512, 516, 520, 524, 656}) std::memcpy(dst + j, &scale, sizeof(scale));
    }
    for (int t = 0; t < n; ++t) {
        meta[t].pos = end - n + t;
        meta[t].count = n;
        for (int i = 0; i < TOP; ++i) selected_ids[t * TOP + i] = (i * 13 + t) % (meta[t].pos + 1);
    }
    rows.put(meta);
    pages.put(page);
    ids.put(selected_ids);
    cache.put(bytes);
    q.put(signal(n * 4096));
    Step p{};
    p.meta = rows.p;
    p.kv = cache.p;
    p.pages = pages.p;
    p.stride = KV_BYTES;
    p.max_end = end;
    p.rows = n;
    if (end > TOP) {
        Buffer<float> weights(n * 4), index(n * end);
        weights.put(signal(n * 4));
        compare("index", n, end, 2, index.p, n * end, [&](int arm) {
            // Discarded causal suffix is zero in either case.
            check(hipMemsetAsync(index.p, 0, n * end * sizeof(float), nullptr));
            if (!arm)
                index_scores<4><<<dim3(end / 4, n / 4), 128>>>(p, 0, q.p, weights.p, 0, n, index.p, end);
            else
                index_scores<2><<<dim3(end / 4, n / 2), 128>>>(p, 0, q.p, weights.p, 0, n, index.p, end);
        });
    }
    auto logits = [&](int arm) {
        int keys = std::min(TOP, end);
        if (arm == 2)
            shared_logits<<<dim3((keys + 3) / 4, n), 256>>>(p, ids.p, q.p, scores.p, values.p);
        else if (!arm)
            attention_logits<false, 16><<<dim3(keys, 1, n), 64>>>(p, 0, ids.p, q.p, scores.p, values.p);
        else
            attention_logits<false, 8><<<dim3(keys, 2, n), 64>>>(p, 0, ids.p, q.p, scores.p, values.p);
    };
    compare("logits", n, end, 3, scores.p, n * 16 * TOP, [&](int arm) {
        check(hipMemsetAsync(scores.p, 0, n * 16 * TOP * sizeof(float), nullptr));
        logits(arm);
    });
    compare("attention", n, end, 6, y.p, n * 4096, [&](int arm) {
        logits(arm == 5 ? 2 : int(arm == 4));
        if (arm == 3) {
            fused<<<n * 16, 256>>>(p, values.p, scores.p, y.p);
            return;
        }
        softmax<<<n * 16, 64>>>(p, 0, scores.p);
        if (arm == 1) attend<4><<<n * 4, 256>>>(p, 0, values.p, scores.p, y.p);
        else if (arm == 2) attend<2><<<n * 8, 256>>>(p, 0, values.p, scores.p, y.p);
        else attend<8><<<n * 2, 256>>>(p, 0, values.p, scores.p, y.p);
    });
}
} // namespace

int main() {
    for (int n : {32, 128}) matrix(n);
    for (int active : {512, 64}) {
        for (int n : {64, 128}) {
            expert<true>(n, active);
            expert<false>(n, active);
        }
    }
    for (int end : {128, 2048, 8192}) attention(end);
    std::puts("PREFILL PASS");
}
