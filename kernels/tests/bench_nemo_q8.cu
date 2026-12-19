// Synthetic Nano Q8 dispatch sweep. One process per device, no weights on disk.
#include "nemo_bench.cuh"
#include "nemo_q8_trials.cuh"
#include <array>

namespace {
using namespace nemo;
bool selected_only = false;

__global__ void empty(float *marker) { *marker = 0.f; }

void packing(int n, int k) {
    int count = n * k;
    Buffer<float> x(count), work(count), ref(count);
    auto values = signal(count);
    std::fill_n(values.begin(), 32, 0.f);
    // Exact half-way values with scale one, including negative ties.
    for (int i = 32; i < 64; ++i)
        values[i] = i == 32 ? 127.f : i - 48.5f;
    x.put(values);
    pack(nullptr, ref.p, x.p, count, false);
    vector_pack(nullptr, work.p, x.p, count);
    std::vector<uint8_t> expected(count + count / 8), actual(expected.size());
    check(hipMemcpy(expected.data(), ref.p, expected.size(), hipMemcpyDeviceToHost));
    check(hipMemcpy(actual.data(), work.p, actual.size(), hipMemcpyDeviceToHost));
    if (expected != actual) {
        std::fprintf(stderr, "pack mismatch: n=%d k=%d\n", n, k);
        std::exit(1);
    }
    compare("pack", n, k, 2, work.p + count / 4, count / 32, [&](int arm) {
        if (arm) vector_pack(nullptr, work.p, x.p, count);
        else pack(nullptr, work.p, x.p, count, false);
    }, 6, 40);
}

template<int K, int N = 1>
void sweep(const char *name, std::array<int, N> sizes, bool activate = false) {
    int rows = std::accumulate(sizes.begin(), sizes.end(), 0);
    Buffer<uint8_t> weights(rows * K * 17 / 16);
    std::vector<uint8_t> bytes(rows * K * 17 / 16);
    size_t off = 0;
    for (int width : sizes) {
        size_t end = off + width * K;
        for (; off < end; ++off)
            bytes[off] = (off * 43u + off / 13) & 255;
        end += width * K / 16;
        for (; off < end; off += 2) {
            bytes[off] = off % 251;
            bytes[off + 1] = 0x18 + (off / 2) % 31;
        }
    }
    weights.put(bytes);
    Buffer<float> x(BATCH * K), work(BATCH * K), out(BATCH * rows);
    x.put(signal(BATCH * K));
    for (int n : {128, 127, 64, 48, 37, 32, 16, 13, 9, 8, 7, 5, 2, 3, 4, 1}) {
        Cursor c{weights.p};
        Bundle<N> b{};
        int offset = 0;
        for (int i = 0; i < N; ++i) {
            b.ops[i] = {out.p + offset, c.take(Q8, sizes[i], K)};
            offset += sizes[i] * n;
        }
        if (selected_only) compare(name, n, K, 2, out.p, n * rows, [&](int arm) {
            if (arm)
                dense<N, K == 6144 ? 0 : K>(nullptr, n, x.p, work.p, b, activate);
            else
                trials::trial<K>(0, nullptr, n, x.p, work.p, b, activate);
        }, 6, n >= 32 ? 8 : 30);
        if (selected_only) continue;
        int arms = K == H ? 7 : 5;
        if (n > 4) arms += 2;
        compare(name, n, K, arms, out.p, n * rows, [&](int arm) {
            // Non-H shapes skip the two 96-block specializations.
            int id = K != H && arm >= 5 ? arm + 2 : arm;
            trials::trial<K>(id, nullptr, n, x.p, work.p, b, activate);
        }, 6, n >= 32 ? 6 : 20);
    }
}
} // namespace

int main(int argc, char **argv) {
    selected_only = argc == 2 && !std::strcmp(argv[1], "--selected");
    if (argc != 1 && !selected_only) return 2;
    Buffer<float> marker(1);
    check(hipMemset(marker.p, 0, sizeof(float)));
    compare("launch", 0, 0, 1, marker.p, 1, [&](int) { empty<<<1, 64>>>(marker.p); }, 6, 200);
    for (int k : {768, 1536, 3072, 4096, 6144, 12288})
        for (int n : {128, 127, 64, 37, 32, 9, 5, 4, 3, 2, 1})
            packing(n, k);
    sweep<H, 4>("gdp", {3072, 9216, 4608, 1536});
    sweep<1536>("gdp-out", {H});
    sweep<H, 3>("qkv", {4096, 256, 256});
    sweep<4096>("down", {H});
    sweep<H>("ffn-up", {12288}, true);
    sweep<12288>("ffn-down", {H});
    sweep<H>("reduce", {768});
    sweep<768>("expand", {H});
    sweep<H>("shared-up", {4096}, true);
    sweep<6144>("draft", {H});
    sweep<H, 2>("kv", {256, 256});
    sweep<H>("single-k", {9216});
    std::puts("Q8 PASS");
}
