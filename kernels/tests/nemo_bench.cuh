#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include "nemo_projection.cuh"

namespace {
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
template<class F> void compare(const char *op, int rows, int end, int arms, float *out, int count,
                               F launch, int rounds = 4, int repetitions = 10) {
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
    for (int round = 0; round < rounds; ++round) {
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

} // namespace
