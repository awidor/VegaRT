#include "nemo.cuh"
#include <cstring>

namespace nemo {
constexpr int V = 2048;
// One BF16 layer staging area and reusable feature planes. Even at 110x110
// patches the tower never evicts tokens from the shared text cache.
constexpr size_t LAYER_BYTES = 128ull << 20;
static_assert(LAYER_BYTES + size_t(110 * 110) * V * 8 * sizeof(float) <= VISION_WORK);
__global__ void im2col(float *patches, const float *img, int width, int height) {
    int i = blockIdx.x * 256 + threadIdx.x, t = i / 588, j = i % 588;
    if (t >= (width / 14) * (height / 14))
        return;
    int x = (t % (width / 14)) * 14 + j % 14, y = (t / (width / 14)) * 14 + (j % 196) / 14;
    patches[i] = img[(j / 196 * height + y) * width + x];
}
__global__ void mm(float *dst, const float *x, const uint16_t *w, int m, int n, int k, bool residual) {
    __shared__ float a[16][16], b[16][17];
    int u = threadIdx.x, v = threadIdx.y, row = blockIdx.y * 16 + v, col = blockIdx.x * 16 + u;
    float sum = 0;
    for (int j = 0; j < k; j += 16) {
        a[v][u] = (row < m && j + u < k) ? x[row * k + j + u] : 0.f;
        b[v][u] = j + u < k ? bf16(w[(blockIdx.x * 16 + v) * k + j + u]) : 0.f;
        __syncthreads();
#pragma unroll
        for (int z = 0; z < 16; ++z)
            sum += a[v][z] * b[u][z];
        __syncthreads();
    }
    if (row < m)
        dst[row * n + col] = residual ? dst[row * n + col] + sum : sum;
}
inline void dense(Stream s, int n, float *y, const float *x, Matrix w, bool residual = false) {
    mm<<<dim3(w.rows / 16, (n + 15) / 16), dim3(16, 16), 0, s>>>(
        y, x, reinterpret_cast<const uint16_t *>(w.data), n, w.rows, w.cols, residual);
}
__global__ void rotate(float2 *q, float2 *k, int cols) {
    int idx = blockIdx.x * 64 + threadIdx.x, t = blockIdx.x / 16, l = threadIdx.x;
    int axis = l / 32, pos = axis ? t % cols : t / cols;
    float a = pos * powf(10000.f, -float(2 * (l % 32) + axis) / 64.f);
    float c = cosf(a), s = sinf(a);
    float2 x = q[idx], y = k[idx];
    q[idx] = make_float2(x.x * c - x.y * s, x.y * c + x.x * s);
    k[idx] = make_float2(y.x * c - y.y * s, y.y * c + y.x * s);
}
// Bidirectional, unmasked attention; an online softmax avoids an n*n matrix.
__global__ void visual_attention(float2 *out, const float2 *q, const float2 *k, const float2 *v, int n) {
    int idx = blockIdx.x * 64 + threadIdx.x, lane = idx % (V / 2);
    float2 a = q[idx];
    float hi = -INFINITY, den = 0, x = 0, y = 0;
    for (int i = 0; i < n; ++i) {
        float2 b = k[i * (V / 2) + lane], c = v[i * (V / 2) + lane];
        float d = wave64_sum(a.x * b.x + a.y * b.y) * 0.08838834764831845f;
        float next = fmaxf(hi, d), f = expf(hi - next), g = expf(d - next);
        x = x * f + c.x * g;
        y = y * f + c.y * g;
        den = den * f + g;
        hi = next;
    }
    out[idx] = make_float2(x / den, y / den);
}
__global__ void activate(float *gate, const float *up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float x = gate[i];
    gate[i] = up ? silu(x) * up[i] : .5f * x * (1.f + tanhf(.7978845608028654f * (x + .044715f * x * x * x)));
}
__global__ void merge(float *dst, const float *src, int cols) {
    int i = blockIdx.x * 256 + threadIdx.x, t = i / (4 * V);
    int x = (t % (cols / 2)) * 2 + (i & 1), y = (t / (cols / 2)) * 2 + ((i >> 1) & 1);
    dst[i] = src[(y * cols + x) * V + (i / 4) % V];
}
} // namespace nemo

extern "C" VegaStatus vegart_nemo_vision_staged(const uint8_t *weights, uint8_t *staging, size_t staging_bytes,
                                                void *scratch, const float *pixels, uint32_t width,
                                                uint32_t height, float *output, VegaStreamHandle stream) {
    using namespace nemo;
    if (!weights || !staging || staging_bytes < LAYER_BYTES || !pixels || !scratch || !output ||
        !width || !height || width % 28 || height % 28 || width > 1540 || height > 1540)
        return VEGA_ERR_INVALID_ARG;
    auto s = reinterpret_cast<Stream>(stream);
    int n = (width / 14) * (height / 14);
    auto *base = static_cast<uint8_t *>(scratch);
    float *x = reinterpret_cast<float *>(base + LAYER_BYTES), *tmp = x + n * V, *q = tmp + n * V;
    float *k = q + n * V, *v = k + n * V, *mid = v + n * V;
    auto upload = [&](size_t len) {
        if (len > LAYER_BYTES)
            return false;
        // The pack is mapped read-only. Overlap the CPU copy with the previous
        // layer's compute, then fence H2D before this host layer is reused.
        std::memcpy(staging, weights, len);
        if (hipMemcpyAsync(base, staging, len, hipMemcpyHostToDevice, s) != hipSuccess ||
            hipStreamSynchronize(s) != hipSuccess)
            return false;
        weights += len;
        return true;
    };
    Cursor c{base};
    Patch patch{c};
    if (!upload(c.off) ||
        hipMemcpyAsync(q, pixels, width * height * 3 * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess)
        return VEGA_ERR_HIP_RUNTIME;
    im2col<<<(n * 588 + 255) / 256, 256, 0, s>>>(tmp, q, width, height);
    dense(s, n, x, tmp, patch.conv);
    norm(s, n, x, x, patch.norm);
    for (int i = 0; i < 30; ++i) {
        Cursor layer{base};
        VisionBlock w{layer};
        if (!upload(layer.off))
            return VEGA_ERR_HIP_RUNTIME;
        norm(s, n, tmp, x, w.norm);
        dense(s, n, q, tmp, w.q);
        dense(s, n, k, tmp, w.k);
        dense(s, n, v, tmp, w.v);
        rotate<<<n * 16, 64, 0, s>>>(reinterpret_cast<float2 *>(q), reinterpret_cast<float2 *>(k),
                                     width / 14);
        visual_attention<<<n * 16, 64, 0, s>>>(reinterpret_cast<float2 *>(tmp), reinterpret_cast<float2 *>(q),
                                               reinterpret_cast<float2 *>(k), reinterpret_cast<float2 *>(v),
                                               n);
        dense(s, n, x, tmp, w.o, true);
        norm(s, n, tmp, x, w.ffn);
        dense(s, n, q, tmp, w.gate);
        dense(s, n, mid, tmp, w.up);
        activate<<<n * 6144 / 256, 256, 0, s>>>(q, mid);
        dense(s, n, x, q, w.down, true);
    }
    Cursor final{base};
    Projector proj{final};
    if (!upload(final.off))
        return VEGA_ERR_HIP_RUNTIME;
    norm(s, n, tmp, x, proj.norm);
    merge<<<n * V / 256, 256, 0, s>>>(q, tmp, width / 14);
    dense(s, n / 4, x, q, proj.merge);
    dense(s, n / 4, tmp, x, proj.in);
    activate<<<n / 4 * H / 256, 256, 0, s>>>(tmp, nullptr);
    dense(s, n / 4, x, tmp, proj.out);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(output, x, n / 4 * H * sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess)
        return VEGA_ERR_HIP_RUNTIME;
    return hipStreamSynchronize(s) == hipSuccess ? VEGA_OK : VEGA_ERR_HIP_RUNTIME;
}
