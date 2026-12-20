// Synthetic Nano routed experts. Run one device per invocation.
#include "nemo_bench.cuh"

namespace {
using namespace nemo;

void packing(int n, int k) {
    int count = n * k;
    Buffer<float> x(count), work(count), ref(count);
    auto values = signal(count);
    std::fill_n(values.begin(), 32, 0.f);
    for (int i = 32; i < 64; ++i)
        values[i] = i == 32 ? 127.f : i - 48.5f;
    x.put(values);
    pack(nullptr, ref.p, x.p, count, true);
    mx_pack(nullptr, work.p, x.p, count);
    std::vector<uint8_t> expected(count + count / 8), actual(expected.size());
    check(hipMemcpy(expected.data(), ref.p, expected.size(), hipMemcpyDeviceToHost));
    check(hipMemcpy(actual.data(), work.p, actual.size(), hipMemcpyDeviceToHost));
    if (expected != actual) {
        std::fprintf(stderr, "paired pack mismatch n=%d k=%d\n", n, k);
        std::exit(1);
    }
    compare("mx-pack", n, k, 2, work.p + count / 4, count / 32, [&](int arm) {
        if (arm) mx_pack(nullptr, work.p, x.p, count);
        else pack(nullptr, work.p, x.p, count, true);
    }, 6, 40);
}

// Initialize each expert differently. Exercise all nibbles, exponent 0
// and several nonzero scales without overflowing the squared ReLU.
__global__ void init_weights(unsigned *data, int plane) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned x = unsigned(i) * 2654435761u;
    data[i] = x ^ (x >> 13);
    if (i < plane / 4)
        reinterpret_cast<uint8_t *>(data + plane)[i] = i % 53 ? 115 + x % 13 : 0;
}

template<bool up> void sweep() {
    constexpr int cols = up ? 768 : 4096, rows = up ? 4096 : 768;
    constexpr int plane = 512 * rows * (cols / 2);
    Buffer<uint8_t> weights(plane + plane / 16);
    init_weights<<<plane / 1024, 256>>>(reinterpret_cast<unsigned *>(weights.p), plane / 4);
    Matrix m{weights.p, rows, cols, Mx};
    Buffer<int> ids(BATCH * 10), size(1);
    Buffer<Pair> pairs(BATCH * 10);
    Buffer<Routes<8>> wide(wide_jobs(BATCH * 10));
    Buffer<int> wide_size(1);
    int elements = (up ? BATCH : BATCH * 10) * cols;
    Buffer<float> x(elements), work(elements), out(BATCH * 10 * rows);
    x.put(signal(elements));
    for (int n : {256, 128, 127, 96, 65, 64, 63, 37, 32, 17, 16, 15, 8, 5, 4, 3, 2, 1}) {
        int count = n * 10;
        // The scale plane starts immediately after this shape's packed bytes.
        auto a = pack(nullptr, work.p, x.p, (up ? n : count) * cols, true);
        for (int active : {512, 64, 16, -1}) {
            if (active == -1 && n < 128) continue;
            if (n < 16 && active != 512) continue;
            std::vector<int> route(count);
            for (int i = 0; i < count; ++i)
                // One rank per expert plus eight more for some of them
                // reaches the bound on groups of eight.
                route[i] = active == -1 ? (i < 512 ? i : (i - 512) % ((count - 512) / 8))
                                       : ((i / 10 * 79 + i % 10 * 73) % active * 53 + 511) % 512;
            ids.put(route);
            auto bench = [&]<int width>() {
                constexpr bool grouped = width > 1;
                int jobs = std::min(count, (count + (width - 1) * 512) / width);
                if constexpr (grouped)
                    group_routes<width><<<1, 256>>>(pairs.p, size.p, ids.p, count);
                auto run = [&]<int threads, int lanes, int tile>() {
                    constexpr int per = threads / lanes * tile;
                    static_assert(rows % per == 0);
                    expert_tile<up, grouped, threads, width, lanes, tile>
                        <<<dim3(rows / per, jobs), threads>>>(out.p, m, a, ids.p, pairs.p, size.p, up);
                };
                if constexpr (grouped)
                    group_routes<8><<<1, 256>>>(wide.p, wide_size.p, ids.p, count);
                if (active == -1) {
                    int jobs_used = 0;
                    check(hipMemcpy(&jobs_used, wide_size.p, sizeof(int), hipMemcpyDeviceToHost));
                    if (jobs_used != wide_jobs(count)) std::exit(1);
                }
                compare(up ? "mx-up" : "mx-down", n, active, grouped ? 11 : 7, out.p, count * rows, [&](int arm) {
                    if (arm == 0)
                        experts<false>(nullptr, count, out.p, m, x.p, work.p, ids.p,
                                       grouped ? pairs.p : nullptr, size.p, up, width == 4);
                    if (arm == (grouped ? 10 : 6)) {
                        bool full = width == 4 && n >= 128;
                        const Pair *routes = full ? reinterpret_cast<Pair *>(wide.p) : pairs.p;
                        experts(nullptr, count, out.p, m, x.p, work.p, ids.p,
                                grouped ? routes : nullptr, full ? wide_size.p : size.p, up, width == 4, full);
                    }
                    if constexpr (grouped) {
                        if (arm == 6) {
                            constexpr int lanes = up ? 8 : 64;
                            constexpr int tile = up ? 2 : 1;
                            expert_tile<up, true, 128, width, lanes, tile, true>
                                <<<dim3(rows / (128 / lanes * tile), jobs), 128>>>(
                                    out.p, m, a, ids.p, pairs.p, size.p, up);
                        }
                        auto eight = [&]<int lanes, int tile>() {
                            int limit = std::min(count, (count + 7 * 512) / 8);
                            expert_tile<up, true, 128, 8, lanes, tile>
                                <<<dim3(rows / (128 / lanes * tile), limit), 128>>>(
                                    out.p, m, a, ids.p, wide.p, wide_size.p, up);
                        };
                        if (arm == 7) eight.template operator()<up ? 8 : 32, 1>();
                        if (arm == 8) eight.template operator()<up ? 8 : 16, up ? 2 : 1>();
                        if (arm == 9) eight.template operator()<up ? 8 : 64, up ? 4 : 1>();
                    }
                    // Arm 1 is the original compute kernel alone.
                    if constexpr (up) {
                        if (arm == 1) run.template operator()<128, 8, grouped ? 2 : 1>();
                        if (arm == 2) run.template operator()<64, 8, 2>();
                        if (arm == 3) run.template operator()<128, 8, grouped ? 1 : 2>();
                        if (arm == 4) run.template operator()<256, 8, 1>();
                        if (arm == 5) run.template operator()<128, 8, 4>();
                    } else {
                        if (arm == 1) run.template operator()<width == 2 ? 256 : 128, 64 / width, 1>();
                        if (arm == 2) run.template operator()<128, 32, 1>();
                        if (arm == 3) run.template operator()<256, 16, 1>();
                        if (arm == 4) run.template operator()<256, 64, 2>();
                        if (arm == 5) run.template operator()<64, 16, 1>();
                    }
                }, 4, n >= 32 ? 4 : 12);
            };
            if (n >= 64) bench.template operator()<4>();
            else if (n >= 16) bench.template operator()<2>();
            else bench.template operator()<1>();
        }
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2 || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) return 2;
    check(hipSetDevice(std::atoi(argv[1])));
    for (int n : {1, 2, 3, 4, 8, 16, 32, 64, 127, 128, 256}) {
        packing(n, 768);
        packing(n, 40960);
    }
    sweep<true>();
    sweep<false>();
    check(hipDeviceSynchronize());
}
