// Decode projections: one-row Q8 matvec and the vocabulary head for one to
// sixteen rows, with and without `decode_tiles`. Both choices must match bit
// for bit before timing. Usage: bench_nemo_decode DEVICE.
#include "nemo_bench.cuh"

namespace {
using namespace nemo;

std::vector<uint8_t> q8_bytes(size_t rows, int cols) {
    size_t q = rows * cols;
    std::vector<uint8_t> bytes(q + q / 16);
    for (size_t i = 0; i < q; ++i)
        bytes[i] = (i * 43u + i / 13) & 255;
    for (size_t i = q; i < bytes.size(); i += 2) {
        bytes[i] = i % 251;
        bytes[i + 1] = 0x18 + (i / 2) % 31;
    }
    return bytes;
}

template <int cols> void matvecs(const char *name, int rows, bool activate) {
    Buffer<uint8_t> weights(size_t(rows) * cols * 17 / 16);
    weights.put(q8_bytes(rows, cols));
    Matrix m{weights.p, rows, cols, Q8};
    Buffer<float> x(cols), work(cols), out(rows);
    x.put(signal(cols));
    compare(name, 1, cols, 2, out.p, rows, [&](int arm) {
        decode_tiles = arm;
        dense<1, cols>(nullptr, 1, x.p, work.p, {{{out.p, m}}}, activate);
        decode_tiles = false;
    }, 6, 40);
}

void head() {
    constexpr int rows = VOCAB;
    Buffer<uint8_t> weights(size_t(rows) * H * 17 / 16);
    weights.put(q8_bytes(rows, H));
    Matrix m{weights.p, rows, H, Q8};
    Buffer<float> x(16 * H), out(16 * size_t(rows));
    x.put(signal(16 * H));
    for (int n = 1; n <= 16; ++n) {
        compare("head", n, H, 2, out.p, n * rows, [&](int arm) {
            decode_tiles = arm;
            precise(nullptr, n, out.p, m, x.p);
            decode_tiles = false;
        }, 4, 10);
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2 || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) return 2;
    check(hipSetDevice(std::atoi(argv[1])));
    matvecs<H>("ffn-up", 12288, true);
    matvecs<H>("shared-up", 4096, true);
    matvecs<H>("reduce", 768, false);
    matvecs<4096>("down", H, false);
    matvecs<12288>("dense-down", H, false);
    head();
    check(hipDeviceSynchronize());
    std::puts("DECODE PASS");
}
