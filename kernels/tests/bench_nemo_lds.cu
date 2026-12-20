// Synthetic Nano Q8 sweep with activations in LDS. Run one device per process.
#include "nemo_bench.cuh"
#include <array>

namespace {
using namespace nemo;
constexpr int ROWS = 256;

template <int K, int N = 1>
void sweep(const char *name, std::array<int, N> sizes, bool activate = false) {
    int rows = std::accumulate(sizes.begin(), sizes.end(), 0);
    size_t total = size_t(rows) * K * 17 / 16;
    Buffer<uint8_t> weights(total);
    std::vector<uint8_t> bytes(total);
    size_t off = 0;
    for (int width : sizes) {
        size_t end = off + size_t(width) * K;
        for (; off < end; ++off)
            bytes[off] = (off * 43u + off / 13) & 255;
        end += size_t(width) * K / 16;
        for (; off < end; off += 2) {
            bytes[off] = off % 251;
            bytes[off + 1] = 0x18 + (off / 2) % 31;
        }
    }
    weights.put(bytes);
    Buffer<float> x(ROWS * K), work(ROWS * K), out(size_t(ROWS) * rows);
    x.put(signal(ROWS * K));
    for (int n : {256, 128, 127, 64, 48, 37, 32, 17, 16}) {
        Cursor c{weights.p};
        Bundle<N> b{};
        size_t offset = 0;
        for (int i = 0; i < N; ++i) {
            b.ops[i] = {out.p + offset, c.take(Q8, sizes[i], K)};
            offset += size_t(sizes[i]) * n;
        }
        auto shared = [&]<int T, int L, int B, int R, int S>() {
            int count = n * K;
            Act a = count >= 131072 ? vector_pack(nullptr, work.p, x.p, count)
                                    : pack(nullptr, work.p, x.p, count, false);
            if (rows % (B / L * R * S)) std::exit(3);
            launch_shared<T, L, K, B, R, S>(nullptr, n, a, b, rows, activate);
        };
        constexpr int arms = K == H ? 7 : K == 4096 ? 5 : 3;
        compare(name, n, K, arms, out.p, n * rows, [&](int arm) {
            if (arm == 0) dense<N, K>(nullptr, n, x.p, work.p, b, activate);
            if constexpr (K == H) {
                if (arm == 1) shared.template operator()<8, 32, 256, 2, 8>();
                if (arm == 2) shared.template operator()<8, 32, 256, 2, 16>();
                if (arm == 3) shared.template operator()<8, 32, 256, 1, 16>();
                if (arm == 4) shared.template operator()<4, 32, 128, 4, 16>();
                if (arm == 5) shared.template operator()<4, 32, 256, 2, 16>();
                if (arm == 6) shared.template operator()<4, 32, 256, 4, 8>();
            } else if constexpr (K == 4096) {
                if (arm == 1) shared.template operator()<6, 64, 256, 2, 16>();
                if (arm == 2) shared.template operator()<12, 64, 512, 2, 16>();
                if (arm == 3) shared.template operator()<4, 64, 256, 4, 16>();
                if (arm == 4) shared.template operator()<12, 64, 512, 1, 16>();
            } else {
                if (arm == 1) shared.template operator()<8, 64, 256, 2, 16>();
                if (arm == 2) shared.template operator()<16, 64, 512, 2, 16>();
            }
        }, 6, n >= 64 ? 6 : 12);
    }
}

// As in bench_nemo_mx: all nibbles, exponent zero and several nonzero scales.
__global__ void init_weights(unsigned *data, int plane) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned x = unsigned(i) * 2654435761u;
    data[i] = x ^ (x >> 13);
    if (i < plane / 4)
        reinterpret_cast<uint8_t *>(data + plane)[i] = i % 53 ? 115 + x % 13 : 0;
}

// Reference times include packing and the current four- or eight-rank choice.
template <bool up> void routed() {
    constexpr int cols = up ? 768 : 4096, rows = up ? 4096 : 768;
    constexpr int plane = 512 * rows * (cols / 2), limit = BATCH;
    Buffer<uint8_t> weights(plane + plane / 16);
    init_weights<<<plane / 1024, 256>>>(reinterpret_cast<unsigned *>(weights.p), plane / 4);
    Matrix m{weights.p, rows, cols, Mx};
    Buffer<int> ids(limit * 10), size(1), wide_size(1);
    Buffer<Pair> pairs(limit * 10);
    Buffer<Routes<8>> wide(limit * 10);
    int elements = (up ? limit : limit * 10) * cols;
    Buffer<float> x(elements), work(elements), out(size_t(limit) * 10 * rows);
    x.put(signal(elements));
    for (int n : {256, 192, 128, 127, 96, 64}) {
        if (n > limit) continue;
        int count = n * 10, used = (up ? n : count) * cols;
        for (int active : {512, 64}) {
            std::vector<int> route(count);
            for (int i = 0; i < count; ++i)
                route[i] = ((i / 10 * 79 + i % 10 * 73) % active * 53 + 511) % 512;
            ids.put(route);
            group_routes<4><<<1, 256>>>(pairs.p, size.p, ids.p, count);
            group_routes<8><<<1, 256>>>(wide.p, wide_size.p, ids.p, count);
            int jobs = wide_jobs(count);
            auto shared = [&]<int B, int L, int R, int S>() {
                constexpr int per = B / L * R * S;
                static_assert(rows % per == 0);
                Act a = up ? pack(nullptr, work.p, x.p, used, true) : mx_pack(nullptr, work.p, x.p, used);
                expert_shared<up, B, L, R, S>
                    <<<dim3(rows / per, jobs), B>>>(out.p, m, a, ids.p, wide.p, wide_size.p, up);
            };
            compare(up ? "mx-up" : "mx-down", n, active, up ? 5 : 4, out.p, count * rows, [&](int arm) {
                if (arm == 0) {
                    bool full = n >= 128;
                    experts(nullptr, count, out.p, m, x.p, work.p, ids.p,
                            full ? reinterpret_cast<Pair *>(wide.p) : pairs.p, full ? wide_size.p : size.p, up, true, full);
                }
                if constexpr (up) {
                    if (arm == 1) shared.template operator()<128, 8, 4, 4>();
                    if (arm == 2) shared.template operator()<256, 8, 4, 4>();
                    if (arm == 3) shared.template operator()<256, 8, 2, 8>();
                    if (arm == 4) shared.template operator()<256, 8, 4, 8>();
                } else {
                    if (arm == 1) shared.template operator()<512, 64, 2, 8>();
                    if (arm == 2) shared.template operator()<512, 32, 1, 8>();
                    if (arm == 3) shared.template operator()<512, 64, 1, 16>();
                }
            }, 4, 4);
        }
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2 || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) return 2;
    check(hipSetDevice(std::atoi(argv[1])));
    sweep<H, 4>("gdp", {3072, 9216, 4608, 1536});
    sweep<H, 3>("qkv", {4096, 256, 256});
    sweep<H>("ffn-up", {12288}, true);
    sweep<H>("shared-up", {4096}, true);
    sweep<H>("reduce", {768});
    sweep<H, 2>("kv", {256, 256});
    sweep<4096>("down", {H});
    sweep<1536>("gdp-out", {H});
    routed<true>();
    routed<false>();
    std::puts("LDS PASS");
}
