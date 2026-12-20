#pragma once
#include "nemo_projection.cuh"

namespace nemo {
// Keep each lane's eight candidates in registers. The second reduction
// breaks ties by expert number, not by the lane that owns the expert.
__device__ __forceinline__ int lowest(int x) {
    x = min(x, __shfl_xor(x, 32));
    x = min(x, vegart::vega_ds_swizzle_i32<0x401F>(x));
    x = min(x, vegart::vega_ds_swizzle_i32<0x201F>(x));
    x = min(x, vegart::vega_ds_swizzle_i32<0x101F>(x));
    x = min(x, vegart::vega_ds_swizzle_i32<0x081F>(x));
    return min(x, vegart::vega_ds_swizzle_i32<0x041F>(x));
}
__global__ void __launch_bounds__(64, 1) route(int *ids, float *weights, const float *x, const float *bias) {
    int l = threadIdx.x, t = blockIdx.x;
    x += t * 512;
    ids += t * 10;
    weights += t * 10;
    __shared__ float probs[512];
    float k[8], ws[10];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = l + j * 64;
        float f = sigmoid(x[i]);
        probs[i] = f;
        k[j] = f + bias[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        float best = -INFINITY;
        int index = l;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (k[j] > best) {
                best = k[j];
                index = l + j * 64;
            }
        }
        float high = wave64_max(best);
        int winner = lowest(best == high ? index : 512);
        float w = probs[winner];
        sum += w;
        ws[i] = w;
        if (l == i)
            ids[i] = winner;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (l + j * 64 == winner)
                k[j] = -INFINITY;
    }
    if (!l) {
#pragma unroll
        for (int i = 0; i < 10; ++i)
            weights[i] = ws[i] * (3.16f / sum);
    }
}
__global__ void combine(float *out, const float *x, const float *weights) {
    int i = blockDim.x * blockIdx.x + threadIdx.x, t = i / 768;
    float sum = 0;
    for (int k = 0; k < 10; ++k)
        sum += weights[t * 10 + k] * x[(t * 10 + k) * 768 + i % 768];
    out[i] = sum;
}
__global__ void add(float *a, const float *b) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    a[i] += b[i];
}
inline void moe(Stream s, Scratch a, const Moe &w, const float *x, const float *shortcut, float *out, bool quad = false) {
    int n = a.n;
    auto *logits = a.take(512), *latent = a.take(768), *weights = a.take(10);
    auto *ids = reinterpret_cast<int *>(a.take(10));
    float *mid = a.take(40960), *down = a.take(7680), *temp = a.take(12288);
    int lds = a.profile.dense;
    // Eight ranks per group pay off from 128 rows, with LDS tiles from 64.
    bool wide = quad && n >= (a.profile.experts ? 64 : 128);
    linear(s, n, logits, w.gate, shortcut, temp);
    route<<<n, 64, 0, s>>>(ids, weights, logits, w.bias.f());
    Pair *pairs = nullptr;
    int *size = nullptr;
    if (n >= 16) {
        // Groups of eight need at most 10 n + 7 * 512 ranks.
        pairs = reinterpret_cast<Pair *>(a.take(wide ? 80 : 40));
        size = reinterpret_cast<int *>(a.p);
        if (wide)
            group_routes<8><<<1, 256, 0, s>>>(reinterpret_cast<Routes<8> *>(pairs), size, ids, n * 10);
        else if (quad)
            group_routes<4><<<1, 256, 0, s>>>(pairs, size, ids, n * 10);
        else
            group_routes<2><<<1, 256, 0, s>>>(pairs, size, ids, n * 10);
    }
    linear(s, n, latent, w.reduce, shortcut, temp, false, lds);
    experts(s, n * 10, mid, w.w1, latent, temp, ids, pairs, size, true, quad, wide, a.profile.experts);
    experts(s, n * 10, down, w.w2, mid, temp, ids, pairs, size, false, quad, wide, a.profile.experts);
    combine<<<n * 3, 256, 0, s>>>(latent, down, weights);
    norm(s, n, latent, latent, w.norm);
    linear(s, n, out, w.expand, latent, temp);
    linear(s, n, mid, w.up, x, temp, true, lds);
    linear(s, n, down, w.down, mid, temp, false, lds);
    add<<<n * H / 256, 256, 0, s>>>(out, down);
}

// The first row owns each sequence. Keep the three newest *unactivated*
// projections and the non-square FP32 [head,value,key] state in one slot blob.
__device__ inline Row sequence(Step p) {
    // Launch once per sequence rather than launching a full state update
    // for every prompt token and discarding all but the first.
    unsigned start = 0;
    if (p.rows == p.sequences)
        start = blockIdx.y;
    else
        for (unsigned i = 0; i < blockIdx.y; ++i)
            start += p.meta[start].count;
    return p.meta[start];
}
__global__ void convolve(Step p, int layer, float *q, float *k, float *v, const float *qw, const float *kw,
                         const float *vw) {
    Row r = sequence(p);
    int channel = blockIdx.x * 256 + threadIdx.x;
    bool query = channel < H, key = channel < H + 9216;
    int j = channel - (query ? 0 : key ? H : H + 9216);
    int width = query ? H : key ? 9216 : 4608;
    float *x = query ? q : key ? k : v;
    const float *w = query ? qw : key ? kw : vw;
    int stride = (p.stage ? 15 : 17) * GDP_STATE;
    float *tail = p.state + (r.slot * 4 * stride + layer * GDP_STATE + 24 * 64 * 128 + 3 * channel);
    float a = tail[0], b = tail[1], c = tail[2];
    const float4 f = reinterpret_cast<const float4 *>(w)[j];
    for (unsigned i = r.first; i < r.first + r.count; ++i) {
        float d = x[i * width + j];
        x[i * width + j] = silu(a * f.x + b * f.y + c * f.z + d * f.w);
        a = b;
        b = c;
        c = d;
        unsigned save = p.meta[i].save;
        if (save) {
            float *t = tail + save * stride;
            t[0] = a;
            t[1] = b;
            t[2] = c;
        }
    }
    tail[0] = a;
    tail[1] = b;
    tail[2] = c;
}
// Normalize consecutive 128-wide q/k heads. The final wave per token
// prepares its decay and three update gates once, not once per value.
__global__ void prepare_recurrence(float *qk, int heads, float *beta, float *decay, const float *a_log,
                                   const float *bias) {
    int t = blockIdx.x, l = threadIdx.x;
    if (t < heads) {
        int i = t * 128 + l;
        float a = qk[i], b = qk[i + 64];
        float scale = rsqrtf(wave64_sum(a * a + b * b) + 1e-6f);
        qk[i] = a * scale;
        qk[i + 64] = b * scale;
        return;
    }
    t -= heads;
    for (int j = l; j < 72; j += 64)
        beta[t * 72 + j] = sigmoid(beta[t * 72 + j]);
    if (l < 24) {
        int i = t * 24 + l;
        float d = decay[i] + bias[l];
        decay[i] = expf(-expf(a_log[l]) * (fmaxf(d, 0.f) + log1pf(expf(-fabsf(d)))));
    }
}
// Four values per wave on gfx906. Each lane keeps its original pair of
// products. Fold XOR-32 and XOR-16 locally before the subwave reduction.
template <int lanes>
__device__ __forceinline__ float state_dot(const float (&state)[128 / lanes],
                                           const float (&key)[128 / lanes]) {
    static_assert(lanes == 16 || lanes == 32);
    constexpr int stride = 32 / lanes;
    float partial[stride];
#pragma unroll
    for (int i = 0; i < stride; ++i) {
        float a = state[i] * key[i] + state[i + 2 * stride] * key[i + 2 * stride];
        float b = state[i + stride] * key[i + stride] + state[i + 3 * stride] * key[i + 3 * stride];
        partial[i] = vegart::vega_fadd_rn(a, b);
    }
    if constexpr (stride == 2)
        partial[0] = vegart::vega_fadd_rn(partial[0], partial[1]);
    return reduce<lanes>(partial[0]);
}
template <int lanes>
__global__ void recurrence(Step p, int layer, float *out, const float *__restrict__ q,
                           const float *__restrict__ k, const float *__restrict__ v,
                           const float *__restrict__ beta, const float *__restrict__ decay,
                           const float *__restrict__ gate) {
    Row r = sequence(p);
    constexpr int parts = 128 / lanes;
    int l = threadIdx.x % lanes, j = blockIdx.x * (64 / lanes) + threadIdx.x / lanes, h = j / 64;
    int stride = (p.stage ? 15 : 17) * GDP_STATE;
    float *state = p.state + r.slot * 4 * stride + layer * GDP_STATE + j * 128 + l;
    float s[parts];
#pragma unroll
    for (int b = 0; b < parts; ++b)
        s[b] = state[b * lanes];
    for (unsigned i = r.first; i < r.first + r.count; ++i) {
        int head = i * 24 + h;
#pragma unroll
        for (int b = 0; b < parts; ++b)
            s[b] *= decay[head];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            int u = head * 3 + m;
            float key[parts];
#pragma unroll
            for (int b = 0; b < parts; ++b)
                key[b] = k[u * 128 + l + b * lanes];
            float delta = beta[u] * (v[u * 64 + (j & 63)] - state_dot<lanes>(s, key));
#pragma unroll
            for (int b = 0; b < parts; ++b)
                s[b] += delta * key[b];
        }
        float query[parts];
#pragma unroll
        for (int b = 0; b < parts; ++b)
            query[b] = q[head * 128 + l + b * lanes];
        float y = state_dot<lanes>(s, query);
        if (!l)
            out[i * 1536 + j] = y * 0.08838834764831845f * silu(gate[i * 1536 + j]);
        unsigned save = p.meta[i].save;
        if (save) {
#pragma unroll
            for (int b = 0; b < parts; ++b)
                state[save * stride + b * lanes] = s[b];
        }
    }
#pragma unroll
    for (int b = 0; b < parts; ++b)
        state[b * lanes] = s[b];
}
__global__ void gate_norm(float *x, const float *w) {
    int i = blockIdx.x * 64 + threadIdx.x;
    float v = x[i];
    x[i] = v * rsqrtf(wave64_sum(v * v) / 64.f + 1e-5f) * w[i % 1536];
}
inline void gdp(Stream s, const Step &p, Scratch a, const Gdp &w, int layer, const float *x, float *out) {
    int n = a.n;
    float *q = a.take(H), *k = a.take(9216), *v = a.take(4608), *gate = a.take(1536);
    float *beta = a.take(72), *decay = a.take(24), *y = a.take(1536), *temp = a.take(H);
    dense<4>(s, n, x, temp, {{{q, w.q}, {k, w.k}, {v, w.v}, {gate, w.gate}}}, false, a.profile.dense);
    precise(s, n, beta, w.beta, x);
    precise(s, n, decay, w.decay, x);
    convolve<<<dim3((H + 9216 + 4608) / 256, p.sequences), 256, 0, s>>>(p, layer, q, k, v, w.qconv.f(),
                                                                        w.kconv.f(), w.vconv.f());
    int heads = n * (24 + 72);
    prepare_recurrence<<<heads + n, 64, 0, s>>>(q, heads, beta, decay, w.a.f(), w.bias.f());
    recurrence<16><<<dim3(384, p.sequences), 64, 0, s>>>(p, layer, y, q, k, v, beta, decay, gate);
    gate_norm<<<n * 24, 64, 0, s>>>(y, w.gain.f());
    linear(s, n, out, w.o, y, temp, false, a.profile.dense);
}
} // namespace nemo
