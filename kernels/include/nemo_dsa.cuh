#pragma once
#include "nemo_mixer.cuh"
#include "nemo_select.cuh"

namespace nemo {
// E4M3FN, round-to-nearest-even including the transition out of subnormals.
__device__ inline uint8_t encode8(float x) {
    float a = fminf(fabsf(x), 448.f);
    unsigned u = __float_as_uint(a);
    unsigned q =
        a < 0x1p-6f ? unsigned(rintf(a * 512.f)) : ((u + 0x7ffff + ((u >> 20) & 1)) >> 20) - (120 << 3);
    return uint8_t(q | ((__float_as_uint(x) >> 24) & 128));
}
__device__ inline float decode8(uint8_t q) {
    unsigned a = q & 127;
    float v = a < 8 ? a * (1.f / 512.f) : __uint_as_float((a + (120 << 3)) << 20);
    return (q & 128) ? -v : v;
}
__device__ inline float power_scale(float amax) {
    return __uint_as_float((__float_as_uint(amax / 448.f) + 0x7fffff) & 0x7f800000);
}
__device__ inline uint8_t *cache_row(Step p, Row r, unsigned pos, int layer) {
    unsigned physical = p.pages[r.pages + (pos >> 2)] * 4 + (pos & 3);
    return p.kv + size_t(physical) * p.stride + layer * KV_BYTES;
}
__global__ void store_cache(Step p, int layer, const float *k, const float *v, const float *ik) {
    int t = blockIdx.y, part = blockIdx.x, l = threadIdx.x;
    Row r = p.meta[t];
    bool draft = layer == 4;
    uint8_t *dst = cache_row(p, r, r.pos, layer);
    const float *x = part == 4 ? ik + t * 128 : (part < 2 ? k : v) + t * 256 + (part & 1) * 128;
    float a = x[l], b = x[l + 64];
    if (draft && part != 4) {
        auto *d = reinterpret_cast<uint16_t *>(dst) + part * 128;
        d[l] = round_bf16(a);
        d[l + 64] = round_bf16(b);
        return;
    }
    float scale = power_scale(fmaxf(part == 4 ? 1e-10f : 0.f, wave64_max(fmaxf(fabsf(a), fabsf(b)))));
    float inv = scale == 0.f ? 0.f : 1.f / scale;
    uint8_t *d = dst + (part == 4 ? (draft ? 1024 : 528) : part * 128);
    d[l] = encode8(a * inv);
    d[l + 64] = encode8(b * inv);
    if (!l)
        *reinterpret_cast<float *>(part == 4 ? d + 128 : dst + 512 + part * 4) = scale;
}
__global__ void round_queries(float *q) {
    auto *x = q + blockIdx.x * 128 + threadIdx.x;
    float a = x[0], b = x[64];
    float scale = power_scale(fmaxf(1e-10f, wave64_max(fmaxf(fabsf(a), fabsf(b)))));
    float inv = scale == 0.f ? 0.f : 1.f / scale;
    x[0] = decode8(encode8(a * inv)) * scale;
    x[64] = decode8(encode8(b * inv)) * scale;
}
// A subwave owns one key. Reuse it for adjacent queries only within
// the same sequence, and check causality before reading its page.
template <int queries, int lanes = 32>
__global__ void __launch_bounds__(128, 1)
    index_scores(Step p, int layer, const float *__restrict__ q, const float *__restrict__ weights,
                 int first, int count, float *__restrict__ scores, int pitch) {
    constexpr int parts = 64 / lanes;
    int t = blockIdx.y * queries, lane = threadIdx.x % lanes;
    unsigned pos = blockIdx.x * (128 / lanes) + threadIdx.x / lanes;
    unsigned begin = layer == 4;
    if (pos < begin)
        return;
    float k[2 * parts] = {}, scale = 0;
    unsigned owner = UINT32_MAX;
#pragma unroll
    for (int i = 0; i < queries; ++i) {
        if (t + i >= count)
            return;
        int row = first + t + i;
        Row r = p.meta[row];
        if (r.pos + 1 - begin <= TOP || pos > r.pos)
            continue;
        if (owner != r.first) {
            owner = r.first;
            auto *ptr = cache_row(p, r, pos, layer) + (layer == 4 ? 1024 : 528);
#pragma unroll
            for (int j = 0; j < 2 * parts; ++j)
                k[j] = decode8(ptr[lane + j * lanes]);
            scale = *reinterpret_cast<const float *>(ptr + 128);
        }
        float value = 0;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float *x = q + (row * 4 + h) * 128 + lane;
            float dot[parts];
#pragma unroll
            for (int j = 0; j < parts; ++j)
                dot[j] = k[j] * x[j * lanes] + k[j + parts] * x[64 + j * lanes];
            value += fmaxf(0.f, folded_sum<lanes>(dot)) * weights[row * 4 + h];
        }
        if (!lane)
            scores[(t + i) * pitch + pos] = value * scale;
    }
}
__device__ inline int valid(Row r, int layer) { return min(TOP, int(r.pos) + 1 - int(layer == 4)); }
__device__ inline const uint8_t *selected(Step p, Row r, int layer, int t, int i, const unsigned *ids) {
    int begin = layer == 4;
    unsigned pos = int(r.pos) + 1 - begin > TOP ? ids[t * TOP + i] : begin + i;
    return cache_row(p, r, pos, layer);
}
__device__ inline float kv(const uint8_t *ptr, int j, bool draft) {
    if (draft)
        return bf16(reinterpret_cast<const uint16_t *>(ptr)[j]);
    return decode8(ptr[j]) * reinterpret_cast<const float *>(ptr + 512)[j / 128];
}
// Resolve a selected page once per group of heads. Gather each value
// exactly once, keeping the serial attention FMA chain unchanged.
template <bool draft, int heads, int lanes = 64, int threads = 64>
__global__ void __launch_bounds__(threads, 1)
    attention_logits(Step p, int layer, const unsigned *ids, const float *__restrict__ q,
                     float *__restrict__ scores, float *__restrict__ values) {
    constexpr int parts = 64 / lanes;
    int t = blockIdx.z, head = t * 16 + blockIdx.y * heads;
    int i = blockIdx.x * (threads / lanes) + threadIdx.x / lanes, l = threadIdx.x % lanes;
    Row r = p.meta[t];
    if (i >= valid(r, layer))
        return;
    auto *src = selected(p, r, layer, t, i, ids);
    float key[4 * parts];
#pragma unroll
    for (int j = 0; j < 4 * parts; ++j) {
        int b = l + lanes * j;
        key[j] = kv(src, b, draft);
        if (!blockIdx.y)
            values[(t * TOP + i) * 256 + b] = kv(src, 256 + b, draft);
    }
#pragma unroll
    for (int h = 0; h < heads; ++h) {
        float dot[parts] = {};
#pragma unroll
        for (int j = 0; j < 4 * parts; ++j)
            dot[j % parts] = fmaf(q[(head + h) * 256 + l + lanes * j], key[j], dot[j % parts]);
        float v = folded_sum<lanes>(dot);
        if (!l)
            scores[(head + h) * TOP + i] = v * (1.f / 16.f);
    }
}
__global__ void __launch_bounds__(64, 1) softmax(Step p, int layer, float *scores) {
    int n = valid(p.meta[blockIdx.x / 16], layer), l = threadIdx.x;
    if (!n)
        return;
    auto *x = scores + blockIdx.x * TOP;
    float v[TOP / 64], hi = -INFINITY;
#pragma unroll
    for (int j = 0; j < TOP / 64; ++j) {
        int i = j * 64 + l;
        v[j] = i < n ? x[i] : -INFINITY;
        hi = fmaxf(hi, v[j]);
    }
    hi = wave64_max(hi);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < TOP / 64; ++j) {
        v[j] = expf(v[j] - hi);
        sum += v[j];
    }
    sum = wave64_sum(sum);
#pragma unroll
    for (int j = 0; j < TOP / 64; ++j) {
        int i = j * 64 + l;
        if (i < n)
            x[i] = v[j] / sum;
    }
}
template <int heads>
__global__ void __launch_bounds__(256, 1) attend(Step p, int layer, const float *__restrict__ values,
                                                 const float *__restrict__ scores, float *__restrict__ y) {
    int head = blockIdx.x * heads, t = head / 16, l = threadIdx.x;
    int n = valid(p.meta[t], layer), j = 0;
    float sum[heads] = {};
    values += t * TOP * 256 + l;
    scores += head * TOP;
    // Unroll the loads, not the reduction: one accumulator per head, in
    // increasing position order even for a partly filled final tile.
    for (; j + 16 <= n; j += 16) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = values[(j + i) * 256];
#pragma unroll
            for (int h = 0; h < heads; ++h)
                sum[h] = fmaf(scores[h * TOP + j + i], v, sum[h]);
        }
    }
    for (; j < n; ++j) {
        float v = values[j * 256];
#pragma unroll
        for (int h = 0; h < heads; ++h)
            sum[h] = fmaf(scores[h * TOP + j], v, sum[h]);
    }
#pragma unroll
    for (int h = 0; h < heads; ++h)
        y[(head + h) * 256 + l] = sum[h];
}
inline void dsa(Stream s, const Step &p, Scratch a, const Dsa &w, int layer, const float *x, float *out) {
    int n = a.n;
    float *q = a.take(4096), *k = a.take(256), *v = a.take(256), *ik = a.take(128), *temp = a.take(2048);
    if (out)
        dense<3>(s, n, x, temp, {{{q, w.q}, {k, w.k}, {v, w.v}}}, false, a.profile.dense);
    else
        dense<2>(s, n, x, temp, {{{k, w.k}, {v, w.v}}}, false, a.profile.dense);
    precise(s, n, ik, w.ik, x);
    norm(s, n, ik, ik, w.kgain, w.kbias.f());
    store_cache<<<dim3(5, n), 64, 0, s>>>(p, layer, k, v, ik);
    if (!out)
        return; // target prefill populates MTP keys without running the drafter
    auto *ids = reinterpret_cast<unsigned *>(a.take(TOP));
    // The second half of WORK is shared by the index scores and gathered
    // values. Compact pitches let normal prompts use the entire batch.
    float *tile = p.work + BATCH * 131072;
    int begin = layer == 4;
    if (p.max_end > TOP + unsigned(begin)) {
        float *normalized = a.take(H), *iq = a.take(512), *iw = a.take(4);
        norm(s, n, normalized, x, w.qgain, w.qbias.f());
        precise(s, n, iq, w.iq, normalized);
        precise(s, n, iw, w.iw, x);
        round_queries<<<n * 4, 64, 0, s>>>(iq);
        int pitch = (p.max_end + 63) & ~63u;
        int capacity = TILE * WINDOW / pitch;
        for (int first = 0; first < n; first += capacity) {
            int m = std::min(n - first, capacity);
            if (m == 1)
                index_scores<1><<<pitch / 4, 128, 0, s>>>(p, layer, iq, iw, first, m, tile, pitch);
            else if (m >= 8)
                index_scores<8, 16>
                    <<<dim3(pitch / 8, (m + 7) / 8), 128, 0, s>>>(p, layer, iq, iw, first, m, tile, pitch);
            else
                index_scores<4>
                    <<<dim3(pitch / 4, (m + 3) / 4), 128, 0, s>>>(p, layer, iq, iw, first, m, tile, pitch);
            select_keys(s, p.meta + first, m, begin, tile, pitch, ids + first * TOP, a.p);
        }
    }
    float *scores = a.take(16 * TOP), *y = a.take(4096);
    constexpr int per_tile = TILE * WINDOW / (TOP * 256);
    for (int first = 0; first < n; first += per_tile) {
        int m = std::min(n - first, per_tile);
        Step chunk = p;
        chunk.meta += first;
        auto logits = [&]<bool draft, int heads, int lanes, int threads>() {
            constexpr int per_cta = threads / lanes;
            int keys = std::min(unsigned(TOP), p.max_end);
            dim3 grid((keys + per_cta - 1) / per_cta, 16 / heads, m);
            attention_logits<draft, heads, lanes, threads>
                <<<grid, threads, 0, s>>>(chunk, layer, ids + first * TOP, q + first * 4096, scores, tile);
        };
        if (layer == 4)
            logits.template operator()<true, 8, 64, 64>();
        else if (m == 1 && p.max_end <= 512)
            logits.template operator()<false, 8, 64, 64>();
        else if (m <= 4)
            logits.template operator()<false, 8, 32, 128>();
        else
            logits.template operator()<false, 16, 32, 128>();
        softmax<<<m * 16, 64, 0, s>>>(chunk, layer, scores);
        float *dest = y + first * 4096;
        if (m <= 2)
            attend<1><<<m * 16, 256, 0, s>>>(chunk, layer, tile, scores, dest);
        else if (m <= 8)
            attend<2><<<m * 8, 256, 0, s>>>(chunk, layer, tile, scores, dest);
        else
            attend<8><<<m * 2, 256, 0, s>>>(chunk, layer, tile, scores, dest);
    }
    linear(s, n, out, w.o, y, temp, false, a.profile.dense);
}
} // namespace nemo
