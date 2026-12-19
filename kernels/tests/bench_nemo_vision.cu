// Standalone device trials with finite synthetic inputs. Include the
// reference kernels directly so the measured control has the same flags.
#include "nemo_bench.cuh"
#include "../src/nemo_vision.cu"
#include "nemo_vision_tiles.cuh"

namespace {
using namespace nemo;

void attention(int n, bool large) {
    int count = n * V;
    Buffer<float> q(count), k(count), v(count), out(count);
    auto values = signal(count);
    for (float &x : values) x = std::sin(x*91.23f)*1.272125f;
    q.put(values);
    std::reverse(values.begin(), values.end());
    k.put(values);
    for (float &x : values) x = std::cos(x*73.9813f);
    v.put(values);
    Buffer<float> temp(count * 2);
    auto pairs = [](float *p) { return reinterpret_cast<float2 *>(p); };
    compare("vision-attn", n, V, large ? 3 : 6, out.p, count, [&](int arm) {
        auto run = [&]<int keys, int queries>() {
            constexpr int per = 8 * queries;
            head_major<<<16*n,64>>>(pairs(temp.p), pairs(k.p), pairs(v.p), n);
            attention_fold<keys, queries><<<dim3((n+per-1)/per,16),64>>>(
                pairs(out.p), pairs(q.p), pairs(temp.p), pairs(temp.p+count), n);
        };
        switch (arm) {
        case 0:
            visual_attention<<<n*16, 64>>>(pairs(out.p), pairs(q.p), pairs(k.p), pairs(v.p), n);
            break;
        case 1: run.template operator()<1, 2>(); break;
        case 2: run.template operator()<2, 3>(); break;
        case 3: run.template operator()<1, 1>(); break;
        case 4: run.template operator()<2, 2>(); break;
        case 5: run.template operator()<1, 4>(); break;
        }
    }, large ? 2 : 4, n > 2000 ? 1 : n > 512 ? 3 : 6);
}

void matrix(int m, int n, int k, bool residual = false) {
    Buffer<float> input(m*k), output(m*n);
    Buffer<uint16_t> weight(n*k);
    std::vector<uint16_t> bits(n*k);
    for (unsigned i = 0; i < bits.size(); ++i)
        bits[i] = uint16_t(0x3980 + (i*31u + i/11) % 1536 + ((i*29u + i/17) & 0x8000));
    weight.put(bits);
    input.put(signal(m*k));
    compare(residual ? "vision-residual" : n == 6144 ? "vision-up" : n == 3072 ? "vision-adapter" : "vision-mm",
            m, k, 7, output.p, m*n, [&](int arm) {
        if (residual)
            check(hipMemsetAsync(output.p, 0x3c, m*n*sizeof(float), nullptr));
        auto run = [&]<int R, int C, bool vec>() {
            dim3 grid(n/(16*C), (m+16*R-1)/(16*R));
            vision_mm<R,C,vec><<<grid, dim3(16,16)>>>(output.p, input.p, weight.p, m, n, k, residual);
        };
        switch (arm) {
        case 0:
            mm_tile<<<dim3(n/64, (m+63)/64), dim3(16,16)>>>(
                output.p, input.p, weight.p, m, n, k, residual);
            break;
        case 1: run.template operator()<4,4,true>(); break;
        case 2: run.template operator()<8,4,false>(); break;
        case 3: run.template operator()<4,8,false>(); break;
        case 4: run.template operator()<8,4,true>(); break;
        case 5: run.template operator()<4,8,true>(); break;
        case 6: run.template operator()<8,8,true>(); break;
        }
    }, 4, m > 2000 ? 2 : 4);
}
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--large")) {
        attention(12100, true);
    } else if (argc == 1) {
        for (int n : {4, 64, 432, 1196, 2048, 4784}) {
            attention(n, false);
            matrix(n, V, V);
            matrix(n, 6144, V);
            matrix(n, V, 6144, true);
        }
        matrix(4784, V, 588);
        matrix(1196, V, 8192);
        matrix(1196, H, V);
        matrix(1196, H, H);
    } else {
        return 2;
    }
    std::puts("VISION PASS");
}
