#include <algorithm>
#include "nemo_dsa.cuh"

namespace nemo {
__global__ void embed(Step p) {
    int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    Row r = p.meta[t];
    size_t i = size_t(r.token) * H + j;
    auto *d = reinterpret_cast<const __half *>(p.embedding + size_t(VOCAB) * H);
    float x = r.image != UINT32_MAX
                  ? p.images[r.image * H + j]
                  : __half2float(d[i / 32]) * reinterpret_cast<const int8_t *>(p.embedding)[i];
    p.link[p.rows * 3 * H + t * H + j] = x;
    if (!p.mode)
        for (int k = 0; k < 3; ++k)
            p.link[(t * 3 + k) * H + j] = x;
}
__global__ void update(float *streams, const float *x, const float *write, const float *retain) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int row = i / H, j = i % H;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float &v = streams[(row * 3 + k) * H + j];
        v = (1.f - .1f * sigmoid(-retain[k])) * v + 2.f * sigmoid(write[k]) * x[i];
    }
}
__global__ void previous(Step p, const float *target, float *prev) {
    int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    Row r = p.meta[t];
    const float *x =
        t > int(r.first) ? target + (t - 1) * H : p.taps + (r.slot * 5 + (p.mode == 2 ? 4 : 0)) * H;
    prev[t * H + j] = x[j];
}
__global__ void publish(Step p, const float *x, float *gathered) {
    int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    Row r = p.meta[t];
    float v = x[t * H + j];
    if (r.logits != UINT32_MAX)
        gathered[r.logits * H + j] = v;
    // Speculative draft taps never overwrite the committed target tap.
    if (r.save)
        p.taps[(r.slot * 5 + r.save) * H + j] = v;
    if (t + 1 == int(r.first + r.count))
        p.taps[(r.slot * 5 + (p.mode ? 4 : 0)) * H + j] = v;
}
inline void write(Stream s, int n, float *streams, const float *x, const Connection &w) {
    update<<<n * H / 256, 256, 0, s>>>(streams, x, w.write.f(), w.retain.f());
}

// Iterate the exact same layout for sizing and launching. A GDP without a
// following E/- is a standalone mixer, not a layer with a missing FFN.
template <bool run> size_t walk(Step p, Stream s, bool quad = false, bool local = false) {
    int n = p.rows, g = 0, d = 0;
    Cursor c{p.weights};
    if constexpr (run) {
        if (!p.stage || p.mode)
            embed<<<dim3(H / 256, n), 256, 0, s>>>(p);
    }
    Scratch a{p.work, n, local};
    float *x = a.take(H), *y = a.take(H), *shortcut = a.take(H);
    float *packed = fused_pack && n <= 16 ? a.take(H / 4 + H / 32) : nullptr;
    auto mixed_norm = [&](const Matrix &gain, const float *read) {
        if (packed && gain.cols == H)
            norm_packed(s, n, x, p.link, gain, read, packed);
        else
            norm(s, n, x, p.link, gain, nullptr, read);
    };
    for (int i = p.stage ? 38 : 0; i < (p.stage ? 72 : 38); ++i) {
        if (PATTERN[i] != '*' && PATTERN[i] != 'M')
            continue;
        Connection conn{c};
        Norm before{c};
        if constexpr (run)
            if (!p.mode)
                mixed_norm(before.gain, conn.read.f());
        if (PATTERN[i] == 'M') {
            Gdp w{c};
            if constexpr (run)
                if (!p.mode)
                    gdp(s, p, a, w, g++, x, y);
        } else {
            Dsa w{c};
            if constexpr (run)
                if (!p.mode)
                    dsa(s, p, a, w, d++, x, y);
        }
        char kind = PATTERN[i + 1];
        if (kind != '-' && kind != 'E') {
            if constexpr (run)
                if (!p.mode)
                    write(s, n, p.link, y, conn);
            continue;
        }
        Connection ffn{c};
        Norm after{c};
        if (kind == 'E') {
            Shortcut pre{c};
            Moe w{c};
            if constexpr (run)
                if (!p.mode) {
                    norm(s, n, shortcut, p.link, w.gain, nullptr, pre.read.f());
                    write(s, n, p.link, y, conn);
                    norm(s, n, x, p.link, after.gain, nullptr, ffn.read.f());
                    moe(s, a, w, x, shortcut, y, quad && n >= 64);
                }
        } else {
            Dense w{c};
            if constexpr (run)
                if (!p.mode) {
                    write(s, n, p.link, y, conn);
                    mixed_norm(after.gain, ffn.read.f());
                    Scratch b = a;
                    float *mid = b.take(12288), *temp = b.take(4096);
                    linear(s, n, mid, w.up, x, temp, true, local);
                    linear(s, n, y, w.down, mid, temp);
                }
        }
        if constexpr (run)
            if (!p.mode)
                write(s, n, p.link, y, ffn);
    }
    if (!p.stage)
        return c.off;
    Head head{c};
    Mtp draft{c};
    Dsa attn{c};
    Moe experts{c};
    if constexpr (run) {
        float *target = a.take(H), *prev = a.take(H), *pair = a.take(2 * H), *residual = a.take(H);
        if (!p.mode)
            norm(s, n, target, p.link, head.norm, nullptr, head.read.f());
        // Cache at logical i: [embed(token[i]), target[i-1]]. Draft rows use
        // the same positions and are overwritten, causally, during verification.
        previous<<<dim3(H / 256, n), 256, 0, s>>>(p, target, prev);
        norm(s, n, pair, p.link + n * 3 * H, draft.e, nullptr, nullptr, 2 * H);
        norm(s, n, pair + H, prev, draft.h, nullptr, nullptr, 2 * H);
        linear(s, n, residual, draft.proj, pair, a.p);
        norm(s, n, x, residual, draft.attn);
        dsa(s, p, a, attn, 4, x, p.mode ? y : nullptr);
        if (p.mode) {
            norm(s, n, shortcut, residual, experts.gain);
            add<<<n * H / 256, 256, 0, s>>>(residual, y);
            norm(s, n, x, residual, draft.ffn);
            moe(s, a, experts, x, shortcut, y);
            add<<<n * H / 256, 256, 0, s>>>(residual, y);
            norm(s, n, target, residual, draft.norm);
        }
        publish<<<dim3(H / 256, n), 256, 0, s>>>(p, target, x);
        if (p.outputs)
            precise(s, p.outputs, p.logits, head.out, x);
        if (p.mode)
            propose(s, p);
    }
    return c.off;
}
} // namespace nemo

extern "C" VegaStatus vegart_nemo_sizes(uint64_t sizes[6]) {
    using namespace nemo;
    if (!sizes)
        return VEGA_ERR_INVALID_ARG;
    Cursor embed_weights{nullptr}, vision{nullptr};
    (void)Embedding{embed_weights};
    (void)Patch{vision};
    for (int i = 0; i < 30; ++i)
        (void)VisionBlock{vision};
    (void)Projector{vision};
    Step p{};
    sizes[0] = embed_weights.off;
    sizes[1] = walk<false>(p, nullptr);
    p.stage = 1;
    sizes[2] = walk<false>(p, nullptr);
    sizes[3] = vision.off;
    sizes[4] = WORK;
    sizes[5] = VISION_WORK;
    return VEGA_OK;
}
extern "C" VegaStatus vegart_nemo_forward(const VegaNemoStep *p, VegaStreamHandle stream) {
    return vegart_nemo_forward_profile(p, 0, stream);
}
extern "C" VegaStatus vegart_nemo_forward_profile(const VegaNemoStep *p, uint32_t profile, VegaStreamHandle stream) {
    using namespace nemo;
    if (!p || p->stage > 1 || !p->rows || p->rows > BATCH || !p->sequences || p->sequences > p->rows ||
        p->mode > 2 || p->max_end > WINDOW || p->outputs > p->rows || !p->link || !p->work || !p->weights ||
        !p->meta || !p->kv || !p->pages || !p->state || (p->stage ? !p->taps : !p->embedding) ||
        (p->outputs && !p->logits) || p->stride != 4 * KV_BYTES + p->stage * DRAFT_BYTES)
        return VEGA_ERR_INVALID_ARG;
    if (p->mode && (!p->stage || !p->embedding || !p->draft_tokens || p->outputs != p->rows))
        return VEGA_ERR_INVALID_ARG;
#if defined(VEGART_NEMO_Q8_TRACE) || defined(VEGART_NEMO_MX_TRACE)
    trace::StepTrace step(*p, reinterpret_cast<Stream>(stream));
#endif
    decode_tiles = profile & 4;
    fused_pack = profile & 8;
    walk<true>(*p, reinterpret_cast<Stream>(stream), profile & 1, profile & 2);
    decode_tiles = fused_pack = false;
    drop_prepacked();
    return hipGetLastError() == hipSuccess ? VEGA_OK : VEGA_ERR_HIP_RUNTIME;
}
