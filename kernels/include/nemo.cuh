#pragma once
#include "wave64.cuh"

namespace nemo {
using vegart::iq4_table_lookup_gfx906;
using vegart::subwave32_max;
using vegart::vega_sdot4;
using vegart::wave64_max;
using vegart::wave64_sum;
constexpr int H = 3072, VOCAB = 262144, BATCH = 256, TOP = 2048, WINDOW = 1048576;
constexpr int GDP_STATE = 24 * 64 * 128 + 3 * (3072 + 9216 + 4608);
constexpr int TILE = 16, KV_BYTES = 660, DRAFT_BYTES = 1156;
constexpr size_t WORK = (size_t(BATCH) * 131072 + TILE * WINDOW) * sizeof(float);
// Vision streams one encoder layer at a time, independently of the prompt cache.
constexpr size_t VISION_WORK = 1408ull << 20;
constexpr char PATTERN[] = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
using Step = VegaNemoStep;
using Row = VegaNemoRow;
using Stream = hipStream_t;

enum Format { Float, Bf16, Q8, Mx };
struct Matrix {
    const uint8_t *data;
    int rows, cols;
    Format format;
    const float *f() const { return reinterpret_cast<const float *>(data); }
};
struct Cursor {
    const uint8_t *base;
    size_t off = 0;
    Matrix take(Format kind, int rows, int cols) {
        Matrix w{base ? base + off : nullptr, rows, cols, kind};
        size_t n = size_t(rows) * cols;
        size_t bytes = kind == Float  ? n * 4
                       : kind == Bf16 ? n * 2
                       : kind == Q8   ? n + n / 16
                                      : (n / 2 + n / 32) * 512;
        off += (bytes + 255) & ~size_t(255);
        return w;
    }
};
#define GROUP(name)                                                                                          \
    struct name {                                                                                            \
        Cursor &cursor;
#define W(field, key, type, out, in) Matrix field = cursor.take(type, out, in);
#define END()                                                                                                \
    }                                                                                                        \
    ;
#include "nemo_layout.inc"
#undef END
#undef W
#undef GROUP

// Decoded from the profile word of vegart_nemo_forward_profile.
struct Profile {
    bool quad = false;
    int dense = 0, experts = 0; // LDS tile levels, zero keeps the regular tiles
    Profile() = default;
    explicit Profile(uint32_t v) : quad(v & 1), dense((v >> 4) & 3), experts((v >> 6) & 3) {}
};
struct Scratch {
    float *p;
    int n;
    Profile profile = {};
    float *take(int cols) {
        auto *q = p;
        p += size_t(n) * cols;
        return q;
    }
};

__device__ inline unsigned ordered(float s) {
    unsigned x = __float_as_uint(s == 0.f ? 0.f : s);
    return x ^ ((x >> 31) ? ~0u : 0x80000000u);
}
__device__ inline float bf16(uint16_t x) { return __uint_as_float(unsigned(x) << 16); }
__device__ inline uint16_t round_bf16(float x) {
    unsigned u = __float_as_uint(x);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float silu(float x) { return x * sigmoid(x); }
__device__ inline float relu2(float x) {
    float y = 16.f * tanhf(fmaxf(0.f, x) * (1.f / 16));
    return y * y;
}

// Stage a whole row in LDS. One wave still performs the 64-strided
// reduction in exactly the original order; all waves load and write.
// Keep the runtime divisor: folding it to a reciprocal changes rounding.
template <int width, int threads, bool mix, bool centered>
static __global__ void __launch_bounds__(threads, 1)
    normalize(float *dst, const float *src, const float *gain, int d, const float *bias, const float *read,
              int out_stride) {
    int row = blockIdx.x, l = threadIdx.x;
    src += row * width * (mix ? 3 : 1);
    dst += row * out_stride;
    float a = 1.f, b = 0.f, c = 0.f;
    if constexpr (mix) {
        a = sigmoid(read[0]);
        b = sigmoid(read[1]);
        c = sigmoid(read[2]);
    }
    __shared__ float vals[width], scale, mean;
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
        int i = l + j * threads;
        vals[i] = mix ? a * src[i] + b * src[width + i] + c * src[2 * width + i] : src[i];
    }
    __syncthreads();
    if (l < 64) {
        float mu = 0.f;
        if constexpr (centered) {
#pragma unroll
            for (int i = 0; i < width; i += 64)
                mu += vals[i + l];
            mu = wave64_sum(mu) / d;
            if (!l)
                mean = mu;
        }
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < width; i += 64) {
            float v = vals[i + l] - mu;
            // Pin which square is fused even when clang unrolls the first two iterations.
            ss = fmaf(v, v, ss);
        }
        float inv = rsqrtf(wave64_sum(ss) / d + (centered ? 1e-6f : 1e-5f));
        if (!l)
            scale = inv;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
        int i = l + j * threads;
        dst[i] = (vals[i] - (centered ? mean : 0.f)) * scale * gain[i] + (centered ? bias[i] : 0.f);
    }
}
inline void norm(Stream s, int n, float *dst, const float *x, Matrix gain, const float *bias = nullptr,
                 const float *read = nullptr, int stride = 0) {
    auto launch = [&]<int width, int threads, bool mix, bool centered>() {
        static_assert(width % threads == 0);
        normalize<width, threads, mix, centered>
            <<<n, threads, 0, s>>>(dst, x, gain.f(), gain.cols, bias, read, stride ? stride : gain.cols);
    };
    if (gain.cols == 128)
        launch.template operator()<128, 128, false, true>();
    else if (gain.cols == 768)
        launch.template operator()<768, 256, false, false>();
    else if (gain.cols == 2048)
        launch.template operator()<2048, 512, false, false>();
    else if (read)
        launch.template operator()<H, 1024, true, false>();
    else if (bias)
        launch.template operator()<H, 1024, false, true>();
    else
        launch.template operator()<H, 1024, false, false>();
}
} // namespace nemo
