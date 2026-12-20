#include "nemo_vision_tiles.cuh"
#include <cstring>

namespace nemo {
constexpr int V = 2048;
// One BF16 layer staging area and reusable feature planes. Even at 110x110
// patches the tower never evicts tokens from the shared text cache.
constexpr size_t LAYER_BYTES = 128ull << 20;
static_assert(2 * LAYER_BYTES + size_t(110 * 110) * V * 8 * sizeof(float) <= VISION_WORK);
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
// A 16x16 workgroup computes 64x64 outputs. Each lane accumulates
// 4x4 independent outputs in exactly the original K order. A padded
// shared-memory pitch separates adjacent rows on gfx906.
__global__ void __launch_bounds__(256)
mm_tile(float *dst, const float *x, const uint16_t *w, int m, int n, int k, bool residual) {
    __shared__ float a[16][65], b[16][65];
    const int u = threadIdx.x, v = threadIdx.y;
    const int r0 = blockIdx.y * 64, c0 = blockIdx.x * 64;
    float sum[4][4] = {};
    for (int j = 0; j < k; j += 16) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            int i = v + 16 * t, row = r0 + i;
            a[u][i] = row < m && j + u < k ? x[row * k + j + u] : 0.f;
            b[u][i] = j + u < k ? bf16(w[(c0 + i) * k + j + u]) : 0.f;
        }
        __syncthreads();
#pragma unroll 4
        for (int z = 0; z < 16; ++z) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int l = 0; l < 4; ++l)
                    sum[i][l] += a[z][v + 16 * i] * b[z][u + 16 * l];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + v + i * 16;
        if (row >= m) break;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            int index = row * n + c0 + u + 16 * l;
            dst[index] = residual ? dst[index] + sum[i][l] : sum[i][l];
        }
    }
}

// CPU staging, H2D and the preceding layer can overlap. A slot may be
// overwritten only once both its host and device readers are done.
struct LayerUpload {
    LayerUpload() = default;
    LayerUpload(const LayerUpload &) = delete;
    LayerUpload &operator=(const LayerUpload &) = delete;
    hipStream_t copy = nullptr;
    hipEvent_t ready[2]{}, consumed[2]{};
    bool init() {
        if (hipStreamCreateWithFlags(&copy, hipStreamNonBlocking) != hipSuccess) return false;
        for (int i = 0; i < 2; ++i) {
            if (hipEventCreateWithFlags(&ready[i], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&consumed[i], hipEventDisableTiming) != hipSuccess)
                return false;
        }
        return true;
    }
    ~LayerUpload() {
        if (copy) {
            (void)hipStreamSynchronize(copy);
            (void)hipStreamDestroy(copy);
        }
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) (void)hipEventDestroy(ready[i]);
            if (consumed[i]) (void)hipEventDestroy(consumed[i]);
        }
    }
};
// Interruptible encodes run in slices of a few layers. Keep the copy stream
// and events across the slices of one image and stage the first layer of
// the next slice while the current one finishes.
struct SliceUpload {
    LayerUpload transfer;
    const uint8_t *weights = nullptr;
    uint32_t next = 0;
    int step = 0;
    bool staged = false;
};
inline void dense(bool tiled, Stream s, int n, float *y, const float *x, Matrix w, bool residual = false) {
    if (tiled && w.rows % 128 == 0 && w.cols % 4 == 0) {
        auto launch = [&]<int R, int C>() {
            dim3 grid(w.rows / (16 * C), (n + 16 * R - 1) / (16 * R));
            vision_mm<R, C, true><<<grid, dim3(16, 16), 0, s>>>(
                y, x, reinterpret_cast<const uint16_t *>(w.data), n, w.rows, w.cols, residual);
        };
        if (n < 384 || w.cols == 6144)
            launch.template operator()<4, 4>();
        else if (w.cols == 588 || w.cols == H)
            launch.template operator()<4, 8>();
        else
            launch.template operator()<8, 4>();
        return;
    }
    if (tiled && w.rows % 64 == 0) {
        mm_tile<<<dim3(w.rows / 64, (n + 63) / 64), dim3(16, 16), 0, s>>>(
            y, x, reinterpret_cast<const uint16_t *>(w.data), n, w.rows, w.cols, residual);
        return;
    }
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

static VegaStatus vision_forward(bool tiled, const uint8_t *weights, uint8_t *staging, size_t staging_bytes,
                                                void *scratch, const float *pixels, uint32_t width,
                                                uint32_t height, float *output, VegaStreamHandle stream,
                                                uint32_t begin = 0, uint32_t end = 30,
                                                nemo::SliceUpload *slices = nullptr) {
    using namespace nemo;
    if (begin >= end || end > 30) return VEGA_ERR_INVALID_ARG;
    const size_t buffers = tiled ? 2 : 1;
    if (!weights || !staging || staging_bytes < buffers * LAYER_BYTES || !pixels || !scratch || !output ||
        !width || !height || width % 28 || height % 28 || width > 1540 || height > 1540)
        return VEGA_ERR_INVALID_ARG;
    auto s = reinterpret_cast<Stream>(stream);
    int n = (width / 14) * (height / 14);
    auto *base = static_cast<uint8_t *>(scratch);
    float *x = reinterpret_cast<float *>(base + buffers * LAYER_BYTES), *tmp = x + n * V, *q = tmp + n * V;
    float *k = q + n * V, *v = k + n * V, *mid = v + n * V;
    LayerUpload local;
    LayerUpload &transfer = slices ? slices->transfer : local;
    if (tiled && !transfer.copy && !transfer.init()) return VEGA_ERR_HIP_RUNTIME;
    // The previous slice synchronized `s` after its staged copy, so a stale
    // stage needs no wait. Only the same image and layer may reuse it.
    const uint8_t *base_weights = weights;
    bool staged = slices && tiled && slices->staged && begin && slices->next == begin &&
                  slices->weights == base_weights;
    int step = staged ? slices->step : 0;
    if (slices)
        slices->staged = false;
    auto buffer = [&]() { return base + ((tiled ? step : 0) & 1) * LAYER_BYTES; };
    auto upload = [&](size_t len) {
        if (len > LAYER_BYTES) return false;
        if (staged) {
            staged = false;
            weights += len;
            ++step;
            return true;
        }
        int idx = tiled ? (step & 1) : 0;
        uint8_t *host = staging + idx * LAYER_BYTES;
        if (tiled) {
            if (step && hipEventRecord(transfer.consumed[idx ^ 1], s) != hipSuccess) return false;
            if (step >= 2 && (hipEventSynchronize(transfer.ready[idx]) != hipSuccess ||
                hipStreamWaitEvent(transfer.copy, transfer.consumed[idx], 0) != hipSuccess)) return false;
        }
        std::memcpy(host, weights, len);
        if (hipMemcpyAsync(buffer(), host, len, hipMemcpyHostToDevice, tiled ? transfer.copy : s) != hipSuccess)
            return false;
        if (tiled) {
            if (hipEventRecord(transfer.ready[idx], transfer.copy) != hipSuccess ||
                hipStreamWaitEvent(s, transfer.ready[idx], 0) != hipSuccess) return false;
        } else if (hipStreamSynchronize(s) != hipSuccess) return false;
        weights += len;
        ++step;
        return true;
    };
    Cursor c{base};
    Patch patch{c};
    if (begin == 0) {
        if (!upload(c.off) ||
            hipMemcpyAsync(q, pixels, width * height * 3 * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess)
            return VEGA_ERR_HIP_RUNTIME;
        im2col<<<(n * 588 + 255) / 256, 256, 0, s>>>(tmp, q, width, height);
        dense(tiled, s, n, x, tmp, patch.conv);
        norm(s, n, x, x, patch.norm);
    } else {
        // Only x survives a slice. Both upload slots are idle on entry.
        Cursor layout{nullptr};
        (void)VisionBlock{layout};
        weights += c.off + begin * layout.off;
    }
    for (uint32_t i = begin; i < end; ++i) {
        Cursor layer{buffer()};
        VisionBlock w{layer};
        if (!upload(layer.off))
            return VEGA_ERR_HIP_RUNTIME;
        norm(s, n, tmp, x, w.norm);
        dense(tiled, s, n, q, tmp, w.q);
        dense(tiled, s, n, k, tmp, w.k);
        dense(tiled, s, n, v, tmp, w.v);
        rotate<<<n * 16, 64, 0, s>>>(reinterpret_cast<float2 *>(q), reinterpret_cast<float2 *>(k),
                                     width / 14);
        auto *dst = reinterpret_cast<float2 *>(tmp);
        auto *queries = reinterpret_cast<float2 *>(q);
        auto *keys = reinterpret_cast<float2 *>(k);
        auto *values = reinterpret_cast<float2 *>(v);
        if (tiled && n >= 64) {
            // Patch grids have even width and height. Both streams are
            // packed into 2*n*V floats within the 3*n*V FFN scratch.
            auto *packed = reinterpret_cast<float2 *>(mid);
            head_major<<<n * 16, 64, 0, s>>>(packed, keys, values, n);
            auto launch = [&]<int K, int Q>() {
                constexpr int per = 8 * Q;
                attention_fold<K, Q><<<dim3((n + per - 1) / per, 16), 64, 0, s>>>(
                    dst, queries, packed, packed + n * (V / 2), n);
            };
            if (n >= 2048)
                launch.template operator()<2, 3>();
            else
                launch.template operator()<1, 2>();
        } else {
            visual_attention<<<n * 16, 64, 0, s>>>(dst, queries, keys, values, n);
        }
        dense(tiled, s, n, x, tmp, w.o, true);
        norm(s, n, tmp, x, w.ffn);
        dense(tiled, s, n, q, tmp, w.gate);
        dense(tiled, s, n, mid, tmp, w.up);
        activate<<<n * 6144 / 256, 256, 0, s>>>(q, mid);
        dense(tiled, s, n, x, q, w.down, true);
    }
    if (end < 30) {
        if (slices && tiled) {
            Cursor layout{nullptr};
            (void)VisionBlock{layout};
            int at = step;
            if (!upload(layout.off))
                return VEGA_ERR_HIP_RUNTIME;
            // The handles stay in place; LayerUpload must never be copied.
            slices->weights = base_weights;
            slices->next = end;
            slices->step = at;
            slices->staged = true;
        }
        if (hipGetLastError() != hipSuccess || hipStreamSynchronize(s) != hipSuccess) {
            if (slices)
                slices->staged = false;
            return VEGA_ERR_HIP_RUNTIME;
        }
        return VEGA_OK;
    }
    Cursor final{buffer()};
    Projector proj{final};
    if (!upload(final.off))
        return VEGA_ERR_HIP_RUNTIME;
    norm(s, n, tmp, x, proj.norm);
    merge<<<n * V / 256, 256, 0, s>>>(q, tmp, width / 14);
    dense(tiled, s, n / 4, x, q, proj.merge);
    dense(tiled, s, n / 4, tmp, x, proj.in);
    activate<<<n / 4 * H / 256, 256, 0, s>>>(tmp, nullptr);
    dense(tiled, s, n / 4, x, tmp, proj.out);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(output, x, n / 4 * H * sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess)
        return VEGA_ERR_HIP_RUNTIME;
    return hipStreamSynchronize(s) == hipSuccess ? VEGA_OK : VEGA_ERR_HIP_RUNTIME;
}

extern "C" VegaStatus vegart_nemo_vision_staged(const uint8_t *weights, uint8_t *staging, size_t staging_bytes,
                                               void *scratch, const float *pixels, uint32_t width,
                                               uint32_t height, float *output, VegaStreamHandle stream) {
    return vision_forward(false, weights, staging, staging_bytes, scratch, pixels, width, height, output, stream);
}

extern "C" VegaStatus vegart_nemo_vision_tiled(const uint8_t *weights, uint8_t *staging, size_t staging_bytes,
                                               void *scratch, const float *pixels, uint32_t width,
                                               uint32_t height, float *output, VegaStreamHandle stream) {
    return vision_forward(true, weights, staging, staging_bytes, scratch, pixels, width, height, output, stream);
}

extern "C" VegaStatus vegart_nemo_vision_slice(const uint8_t *weights, uint8_t *staging, size_t staging_bytes,
                                               void *scratch, const float *pixels, uint32_t width,
                                               uint32_t height, float *output, VegaStreamHandle stream,
                                               uint32_t begin, uint32_t end) {
    // One image encodes on one thread under the tower lock.
    static thread_local nemo::SliceUpload slices;
    return vision_forward(true, weights, staging, staging_bytes, scratch, pixels, width, height,
                          output, stream, begin, end, &slices);
}
